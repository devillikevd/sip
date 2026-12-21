"""Unified evaluation script for HybridMIRNet and baselines.

Reports PSNR, SSIM, LPIPS (AlexNet), DeltaE76, and brightness error on:
  - val35 (LOL_split/val)
  - eval15 (LOL/eval15)
  - LOL-v2 Real (deduplicated against our485 by MD5: GT-deduped and strict Input+GT-deduped)
  - LOL-v2 Synthetic (100)

Computes BOTH protocols:
  1. standard: direct prediction in [0, 1] vs GT
  2. gt_mean : luminance GT-mean scaling (SNR-Net / Retinexformer protocol):
               pred_scaled = clip(pred * (mean(gray(gt)) / mean(gray(pred))), 0, 1)
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

from dataset import _list_image_files
from models.hybrid_mirnet import build_ablation_model


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def md5_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def md5_set(directory: str) -> set[str]:
    if not os.path.isdir(directory):
        return set()
    return {md5_file(p) for p in _list_image_files(directory)}


def load_rgb_np(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def apply_gt_mean(pred_np: np.ndarray, gt_np: np.ndarray) -> np.ndarray:
    mean_pred = float(rgb_to_gray(pred_np).mean())
    mean_gt = float(rgb_to_gray(gt_np).mean())
    if mean_pred < 1e-8:
        return pred_np
    return np.clip(pred_np * (mean_gt / mean_pred), 0.0, 1.0).astype(np.float32)


def compute_metrics(
    pred_np: np.ndarray,
    gt_np: np.ndarray,
    lpips_fn,
    device: torch.device,
) -> dict[str, float]:
    psnr = float(compare_psnr(gt_np, pred_np, data_range=1.0))
    ssim = float(compare_ssim(gt_np, pred_np, data_range=1.0, channel_axis=2))
    de76 = float(np.sqrt(np.sum((rgb2lab(pred_np) - rgb2lab(gt_np)) ** 2, axis=-1)).mean())
    bright_err = float(rgb_to_gray(pred_np).mean() - rgb_to_gray(gt_np).mean())
    pred_t = torch.from_numpy(pred_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    gt_t = torch.from_numpy(gt_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        lp = float(lpips_fn(pred_t * 2.0 - 1.0, gt_t * 2.0 - 1.0).item())
    return {
        "psnr": psnr,
        "ssim": ssim,
        "lpips": lp,
        "de76": de76,
        "bright_err": bright_err,
        "abs_bright_err": abs(bright_err),
    }


def tta_forward(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    preds = []
    for k in range(4):
        if k == 0:
            xt = x
        elif k == 1:
            xt = torch.flip(x, dims=[3])
        elif k == 2:
            xt = torch.flip(x, dims=[2])
        else:
            xt = torch.flip(x, dims=[2, 3])
        out = model(xt).clamp(0.0, 1.0)
        if k == 1:
            out = torch.flip(out, dims=[3])
        elif k == 2:
            out = torch.flip(out, dims=[2])
        elif k == 3:
            out = torch.flip(out, dims=[2, 3])
        preds.append(out)
    return torch.stack(preds, dim=0).mean(dim=0)


def load_model_from_spec(
    cfg: str, ckpt_path: str, device: torch.device, use_ema: bool = False
) -> torch.nn.Module:
    full_path = ckpt_path if os.path.isabs(ckpt_path) else os.path.join(ROOT, ckpt_path)
    ckpt = torch.load(full_path, map_location=device, weights_only=False)
    model_kwargs = {}
    if isinstance(ckpt, dict) and isinstance(ckpt.get("args"), dict):
        cargs = ckpt["args"]
        if cfg.upper() in ("D", "F", "G", "L_MIR", "L_RST"):
            if "use_illum_attn" in cargs:
                model_kwargs["use_illum_attn"] = bool(cargs["use_illum_attn"])
            if "use_snr_prior" in cargs:
                model_kwargs["use_snr_prior"] = bool(cargs["use_snr_prior"])
            if "color_space" in cargs:
                model_kwargs["color_space"] = str(cargs["color_space"])
    if use_ema and isinstance(ckpt, dict) and ckpt.get("ema_state_dict") is not None:
        state = ckpt["ema_state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    if cfg.upper() == "L_RST" and isinstance(state, dict) and any(k.startswith("dmef.") for k in state):
        model_kwargs["use_dmef"] = True
    model = build_ablation_model(cfg, **model_kwargs).to(device).eval()
    model.load_state_dict(state)
    return model


def build_datasets(exclude_our485_md5: bool = True) -> dict[str, list[tuple[str, str]]]:
    our485_gt_md5 = md5_set(os.path.join(ROOT, "data/LOL/our485/high")) if exclude_our485_md5 else set()
    our485_low_md5 = md5_set(os.path.join(ROOT, "data/LOL/our485/low")) if exclude_our485_md5 else set()

    def pair_list(low_rel: str, high_rel: str) -> list[tuple[str, str]] | None:
        low_dir = os.path.join(ROOT, low_rel)
        high_dir = os.path.join(ROOT, high_rel)
        if not (os.path.isdir(low_dir) and os.path.isdir(high_dir)):
            return None
        lows = _list_image_files(low_dir)
        highs = _list_image_files(high_dir)
        assert len(lows) == len(highs), f"Count mismatch in {low_rel} vs {high_rel}"
        return list(zip(lows, highs))

    datasets = {}
    for k, (lr, hr) in [
        ("val35", ("data/LOL_split/val/low", "data/LOL_split/val/high")),
        ("eval15", ("data/LOL/eval15/low", "data/LOL/eval15/high")),
        ("lolv2_syn", ("data/LOLv2/Synthetic/Test/Input", "data/LOLv2/Synthetic/Test/GT")),
    ]:
        p = pair_list(lr, hr)
        if p is not None:
            datasets[k] = p

    v2_real_pairs = pair_list("data/LOLv2/Real_captured/Test/Input", "data/LOLv2/Real_captured/Test/GT")
    if v2_real_pairs is not None:
        if exclude_our485_md5:
            v2_gt_dedup = [(lp, hp) for lp, hp in v2_real_pairs if md5_file(hp) not in our485_gt_md5]
            v2_strict_dedup = [
                (lp, hp)
                for lp, hp in v2_real_pairs
                if md5_file(hp) not in our485_gt_md5 and md5_file(lp) not in our485_low_md5
            ]
            datasets["lolv2_real_gt_dedup"] = v2_gt_dedup
            datasets["lolv2_real_strict_dedup"] = v2_strict_dedup
        else:
            datasets["lolv2_real_100"] = v2_real_pairs

    return datasets


def evaluate_pairs(
    model: torch.nn.Module | None,
    pairs: list[tuple[str, str]],
    device: torch.device,
    lpips_fn,
    use_tta: bool = False,
    use_amp: bool = True,
) -> dict:
    std_rows = []
    gtm_rows = []
    amp_ok = use_amp and device.type == "cuda"

    with torch.no_grad():
        for lp, hp in pairs:
            low_np = load_rgb_np(lp)
            gt_np = load_rgb_np(hp)
            if model is None:
                pred_np = low_np
            else:
                x = torch.from_numpy(low_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=amp_ok):
                    pred_t = tta_forward(model, x) if use_tta else model(x).clamp(0.0, 1.0)
                pred_np = pred_t.squeeze(0).float().permute(1, 2, 0).cpu().numpy()
                pred_np = np.clip(pred_np, 0.0, 1.0)

            m_std = compute_metrics(pred_np, gt_np, lpips_fn, device)
            m_std["image"] = os.path.basename(lp)
            std_rows.append(m_std)

            pred_gtm = apply_gt_mean(pred_np, gt_np)
            m_gtm = compute_metrics(pred_gtm, gt_np, lpips_fn, device)
            m_gtm["image"] = os.path.basename(lp)
            gtm_rows.append(m_gtm)

    def summarize(rows):
        keys = ("psnr", "ssim", "lpips", "de76", "bright_err", "abs_bright_err")
        return {k: float(np.mean([r[k] for r in rows])) for k in keys}

    return {
        "n_images": len(pairs),
        "standard": summarize(std_rows),
        "gt_mean": summarize(gtm_rows),
        "per_image_standard": std_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Unified evaluation (standard + GT-mean)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "Raw_Input:RAW:none",
            "Config_A_20ep:A:experiments/config_A/checkpoints/best_model.pth",
            "Clean_B_130ep:B:experiments/clean_B_130ep/checkpoints/best_model.pth",
            "Clean_D_130ep:D:experiments/clean_D_130ep/checkpoints/best_model.pth",
        ],
        help="List of label:config:ckpt_path specs (use RAW:none for raw input)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val35", "eval15", "lolv2_real_gt_dedup", "lolv2_real_strict_dedup", "lolv2_syn"],
    )
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--out_prefix", default="results/phase0_baseline")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    all_datasets = build_datasets(exclude_our485_md5=True)
    selected_splits = [s for s in args.splits if s in all_datasets]

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "device": str(device),
        "tta": args.tta,
        "use_ema": args.use_ema,
        "models": {},
    }

    csv_rows = []
    for spec in args.models:
        label, cfg, ckpt = spec.split(":", 2)
        print(f"\n=== Evaluating {label} (cfg={cfg}, ckpt={ckpt}) ===", flush=True)
        if cfg.upper() == "RAW":
            model = None
        else:
            model = load_model_from_spec(cfg, ckpt, device, use_ema=args.use_ema)

        results["models"][label] = {"config": cfg, "checkpoint": ckpt, "splits": {}}
        for sname in selected_splits:
            res = evaluate_pairs(model, all_datasets[sname], device, lpips_fn, use_tta=args.tta)
            results["models"][label]["splits"][sname] = res
            for proto in ("standard", "gt_mean"):
                m = res[proto]
                print(
                    f"  [{sname} ({res['n_images']}) | {proto:8s}] "
                    f"PSNR={m['psnr']:.2f}  SSIM={m['ssim']:.4f}  LPIPS={m['lpips']:.4f}  "
                    f"dE76={m['de76']:.2f}  bErr={m['bright_err']:+.4f} (|b|={m['abs_bright_err']:.4f})",
                    flush=True,
                )
                csv_rows.append({
                    "model": label,
                    "config": cfg,
                    "split": sname,
                    "n_images": res["n_images"],
                    "protocol": proto,
                    "psnr": round(m["psnr"], 4),
                    "ssim": round(m["ssim"], 4),
                    "lpips": round(m["lpips"], 4),
                    "de76": round(m["de76"], 4),
                    "bright_err": round(m["bright_err"], 5),
                    "abs_bright_err": round(m["abs_bright_err"], 5),
                })

        if model is not None:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out_dir = os.path.dirname(os.path.join(ROOT, args.out_prefix))
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(ROOT, f"{args.out_prefix}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = os.path.join(ROOT, f"{args.out_prefix}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model", "config", "split", "n_images", "protocol",
                "psnr", "ssim", "lpips", "de76", "bright_err", "abs_bright_err",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    md_path = os.path.join(ROOT, f"{args.out_prefix}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Unified Evaluation Report (`git:{results['git_commit']}`)\n\n")
        f.write("| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |\n")
        f.write("|---|---|---|---:|---:|---:|---:|---:|---:|\n")
        for r in csv_rows:
            f.write(
                f"| {r['model']} | {r['split']} ({r['n_images']}) | {r['protocol']} | "
                f"{r['psnr']:.2f} | {r['ssim']:.4f} | {r['lpips']:.4f} | {r['de76']:.2f} | "
                f"{r['bright_err']:+.4f} | {r['abs_bright_err']:.4f} |\n"
            )

    print(f"\nSaved: {json_path}, {csv_path}, {md_path}")


if __name__ == "__main__":
    main()

