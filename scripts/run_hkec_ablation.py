"""Controlled 3-seed zero-leakage ablation for Histogram-Key Exposure Calibrator (HK-EC).

Evaluates two strictly zero-leakage benchmarks:
  1. LOL-v2 Synthetic: L_RST_Syn384_EMA (Ep80) -> 850 train / 50 val (seed 42) -> 100 unseen test.
  2. LOL-v1:           L_RST_Day3_EMA          -> 450 train / 35 val (seed 42) -> 15 unseen eval15.

Reports mean ± std across seeds {42, 123, 456}, |BrightErr|, GT-Mean ceiling,
constant scalar-gain sanity baseline, and paired Wilcoxon p-values.
"""

from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

from models.hkec import HistKeyExposureCalibrator, extract_exposure_key
from scripts.evaluate_unified import apply_gt_mean, load_model_from_spec, load_rgb_np


def psnr_np(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred - gt) ** 2))
    return 100.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))


def abs_be_np(pred: np.ndarray, gt: np.ndarray) -> float:
    yp = 0.299 * pred[..., 0] + 0.587 * pred[..., 1] + 0.114 * pred[..., 2]
    yg = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
    return float(abs(yp.mean() - yg.mean()))


def cache_split(model, pairs: list[tuple[str, str]], device: torch.device, down_size: int = 192):
    """Run backbone once per image and store compact keys + downsampled u8 arrays for training."""
    in_keys, pred_keys = [], []
    preds_lr, gts_lr = [], []
    full_items = []
    with torch.no_grad():
        for lp, hp in pairs:
            in_np = load_rgb_np(lp)
            gt_np = load_rgb_np(hp)
            x = torch.from_numpy(in_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            _, _, h0, w0 = x.shape
            ph, pw = (8 - h0 % 8) % 8, (8 - w0 % 8) % 8
            xi = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p = model(xi)[:, :, :h0, :w0].float().clamp(0.0, 1.0)
            p_np = p.squeeze(0).cpu().numpy().transpose(1, 2, 0)

            in_k = extract_exposure_key(x).squeeze(0).cpu()
            pr_k = extract_exposure_key(p).squeeze(0).cpu()
            in_keys.append(in_k)
            pred_keys.append(pr_k)

            # Compact downsampled tensors for fast MLP optimization
            g_t = torch.from_numpy(gt_np.transpose(2, 0, 1)).unsqueeze(0)
            p_lr = F.interpolate(p.cpu(), size=(down_size, down_size), mode="area").squeeze(0)
            g_lr = F.interpolate(g_t, size=(down_size, down_size), mode="area").squeeze(0)
            preds_lr.append((p_lr * 255.0).round().clamp(0, 255).to(torch.uint8))
            gts_lr.append((g_lr * 255.0).round().clamp(0, 255).to(torch.uint8))
            full_items.append((in_np, p_np, gt_np))
            del x, xi, p
    return {
        "in_keys": torch.stack(in_keys),
        "pred_keys": torch.stack(pred_keys),
        "preds_lr": torch.stack(preds_lr),
        "gts_lr": torch.stack(gts_lr),
        "full": full_items,
    }


def eval_base(cache: dict) -> dict:
    ps, bes, gps = [], [], []
    for _, p, g in cache["full"]:
        ps.append(psnr_np(p, g))
        bes.append(abs_be_np(p, g))
        gps.append(psnr_np(apply_gt_mean(p, g), g))
    return {"psnrs": ps, "psnr": float(np.mean(ps)), "abs_be": float(np.mean(bes)), "gt_mean_psnr": float(np.mean(gps))}


def fit_scalar_gain(tr_cache: dict) -> float:
    num, den = 0.0, 0.0
    for _, p, g in tr_cache["full"]:
        num += float(np.sum(p * g))
        den += float(np.sum(p * p))
    return float(np.clip(num / max(1e-8, den), 0.75, 1.30))


def eval_scalar_gain(cache: dict, alpha: float) -> dict:
    ps, bes = [], []
    for _, p, g in cache["full"]:
        o = np.clip(p * alpha, 0.0, 1.0)
        ps.append(psnr_np(o, g))
        bes.append(abs_be_np(o, g))
    return {"psnrs": ps, "psnr": float(np.mean(ps)), "abs_be": float(np.mean(bes))}


def eval_hkec(model: HistKeyExposureCalibrator, cache: dict, device: torch.device) -> dict:
    model.eval()
    ps, bes = [], []
    with torch.no_grad():
        g_rgb, gamma, bias = model.predict_params(cache["in_keys"].to(device), cache["pred_keys"].to(device))
        g_np = g_rgb.cpu().numpy()
        gm_np = gamma.cpu().numpy()
        b_np = bias.cpu().numpy()
    for i, (_, p, g) in enumerate(cache["full"]):
        o = np.clip(g_np[i][None, None, :] * np.power(np.clip(p, 1e-5, 1.0), gm_np[i][0]) + b_np[i][0], 0.0, 1.0)
        ps.append(psnr_np(o, g))
        bes.append(abs_be_np(o, g))
    return {"psnrs": ps, "psnr": float(np.mean(ps)), "abs_be": float(np.mean(bes))}


def train_one_seed(
    tr_cache: dict,
    va_cache: dict,
    seed: int,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    wd: float = 1e-2,
    use_jitter: bool = False,
) -> tuple[HistKeyExposureCalibrator, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = HistKeyExposureCalibrator(dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n = tr_cache["in_keys"].shape[0]
    best_va = eval_hkec(model, va_cache, device)["psnr"]
    best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            ik = tr_cache["in_keys"][idx].to(device)
            pk = tr_cache["pred_keys"][idx].to(device)
            pr = tr_cache["preds_lr"][idx].to(device).float() / 255.0
            gt = tr_cache["gts_lr"][idx].to(device).float() / 255.0

            if use_jitter:
                # Simulate realistic unseen exposure variance so HK-EC learns calibration even from well-fit train preds
                jf = torch.empty((pr.shape[0], 1, 1, 1), device=device).uniform_(0.84, 1.18)
                pr = (pr * jf).clamp(0.0, 1.0)
                pk = extract_exposure_key(pr)

            g_rgb, gamma, bias = model.predict_params(ik, pk)
            out = model.apply_tone(pr, g_rgb, gamma, bias)
            diff = out - gt
            charb = torch.sqrt(diff * diff + 1e-6).mean()
            yo = (0.299 * out[:, 0] + 0.587 * out[:, 1] + 0.114 * out[:, 2]).mean(dim=(1, 2))
            yg = (0.299 * gt[:, 0] + 0.587 * gt[:, 1] + 0.114 * gt[:, 2]).mean(dim=(1, 2))
            exp_loss = (yo - yg).abs().mean()
            # Mild prior toward identity to guard against overfitting
            reg = 0.01 * ((g_rgb - 1.0).pow(2).mean() + (gamma - 1.0).pow(2).mean() + bias.pow(2).mean())
            loss = charb + 0.15 * exp_loss + reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        va_psnr = eval_hkec(model, va_cache, device)["psnr"]
        if va_psnr > best_va:
            best_va = va_psnr
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    return model, best_va


def run_benchmark(
    name: str,
    ckpt: str,
    use_ema: bool,
    tr_pairs: list[tuple[str, str]],
    va_pairs: list[tuple[str, str]],
    te_pairs: list[tuple[str, str]],
    device: torch.device,
) -> dict:
    print(f"\n=== {name} (train={len(tr_pairs)}, val={len(va_pairs)}, test={len(te_pairs)}) ===", flush=True)
    backbone = load_model_from_spec("L_RST", ckpt, device, use_ema=use_ema)
    tr_c = cache_split(backbone, tr_pairs, device)
    va_c = cache_split(backbone, va_pairs, device)
    te_c = cache_split(backbone, te_pairs, device)
    del backbone
    torch.cuda.empty_cache()

    base_va, base_te = eval_base(va_c), eval_base(te_c)
    alpha = fit_scalar_gain(tr_c)
    sg_va, sg_te = eval_scalar_gain(va_c, alpha), eval_scalar_gain(te_c, alpha)
    print(f"  [Base      ] val={base_va['psnr']:.3f} (|BE|={base_va['abs_be']:.4f}) | test={base_te['psnr']:.3f} (|BE|={base_te['abs_be']:.4f}, GT-Mean={base_te['gt_mean_psnr']:.3f})", flush=True)
    print(f"  [ScalarGain] alpha={alpha:.4f} | val={sg_va['psnr']:.3f} (|BE|={sg_va['abs_be']:.4f}) | test={sg_te['psnr']:.3f} (|BE|={sg_te['abs_be']:.4f})", flush=True)

    res = {
        "n_train": len(tr_pairs),
        "n_val": len(va_pairs),
        "n_test": len(te_pairs),
        "base": {k: v for k, v in base_te.items() if k != "psnrs"},
        "base_val_psnr": base_va["psnr"],
        "scalar_gain": {"alpha": alpha, "val_psnr": sg_va["psnr"], "test_psnr": sg_te["psnr"], "test_abs_be": sg_te["abs_be"]},
        "hkec": {},
    }
    n_params = sum(p.numel() for p in HistKeyExposureCalibrator().parameters())
    res["hkec_params"] = n_params
    print(f"  HK-EC params: {n_params:,}", flush=True)

    for tag, jitter in [("no_jitter", False), ("with_jitter", True)]:
        va_ps, te_ps, te_bes, te_lists = [], [], [], []
        for seed in (42, 123, 456):
            m, bva = train_one_seed(tr_c, va_c, seed, device, use_jitter=jitter)
            te_r = eval_hkec(m, te_c, device)
            va_ps.append(bva)
            te_ps.append(te_r["psnr"])
            te_bes.append(te_r["abs_be"])
            te_lists.append(te_r["psnrs"])
        mean_te_per_img = np.mean(te_lists, axis=0)
        diffs = mean_te_per_img - np.array(base_te["psnrs"])
        p_val = float(wilcoxon(diffs).pvalue) if np.any(np.abs(diffs) > 1e-9) else 1.0
        print(
            f"  [HK-EC {tag:11s}] val={np.mean(va_ps):.3f}±{np.std(va_ps, ddof=1):.3f} | "
            f"test={np.mean(te_ps):.3f}±{np.std(te_ps, ddof=1):.3f} (|BE|={np.mean(te_bes):.4f}, Δ={np.mean(te_ps)-base_te['psnr']:+.3f} dB, p={p_val:.4f})",
            flush=True,
        )
        res["hkec"][tag] = {
            "val_mean": float(np.mean(va_ps)),
            "val_std": float(np.std(va_ps, ddof=1)),
            "test_mean": float(np.mean(te_ps)),
            "test_std": float(np.std(te_ps, ddof=1)),
            "test_abs_be": float(np.mean(te_bes)),
            "delta_test_psnr": float(np.mean(te_ps) - base_te["psnr"]),
            "wilcoxon_p": p_val,
        }
    return res


def list_pairs(low_dir: str, high_dir: str) -> list[tuple[str, str]]:
    lfs = sorted(f for f in os.listdir(low_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    hfs = sorted(f for f in os.listdir(high_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    assert len(lfs) == len(hfs), f"Count mismatch: {len(lfs)} vs {len(hfs)} in {low_dir}"
    return [(os.path.join(low_dir, lf), os.path.join(high_dir, hf)) for lf, hf in zip(lfs, hfs)]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. LOL-v2 Synthetic exact 850 / 50 (seed 42) -> 100 unseen test
    syn_tr_l = os.path.join(ROOT, "data/LOLv2/Synthetic/Train/Input")
    syn_tr_h = os.path.join(ROOT, "data/LOLv2/Synthetic/Train/GT")
    syn_fns = sorted(os.listdir(syn_tr_l))
    syn_val_set = set(random.Random(42).sample(syn_fns, 50))
    syn_tr = [(os.path.join(syn_tr_l, f), os.path.join(syn_tr_h, f)) for f in syn_fns if f not in syn_val_set]
    syn_va = [(os.path.join(syn_tr_l, f), os.path.join(syn_tr_h, f)) for f in syn_fns if f in syn_val_set]
    syn_te = list_pairs(os.path.join(ROOT, "data/LOLv2/Synthetic/Test/Input"), os.path.join(ROOT, "data/LOLv2/Synthetic/Test/GT"))

    # 2. LOL-v1 exact 450 / 35 (seed 42) -> 15 unseen eval15
    lol_tr = list_pairs(os.path.join(ROOT, "data/LOL_split/train/low"), os.path.join(ROOT, "data/LOL_split/train/high"))
    lol_va = list_pairs(os.path.join(ROOT, "data/LOL_split/val/low"), os.path.join(ROOT, "data/LOL_split/val/high"))
    lol_te = list_pairs(os.path.join(ROOT, "data/LOL/eval15/low"), os.path.join(ROOT, "data/LOL/eval15/high"))

    out = {
        "lolv2_syn": run_benchmark(
            "LOL-v2 Syn (L_RST_Syn384_EMA)",
            os.path.join(ROOT, "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_ema_model.pth"),
            True,
            syn_tr, syn_va, syn_te, device,
        ),
        "lol_v1": run_benchmark(
            "LOL-v1 (L_RST_Day3_EMA)",
            os.path.join(ROOT, "experiments/kaggle_outputs_lrst_day3/sip1/experiments/kaggle_lrst_day3_256/checkpoints/best_ema_model.pth"),
            True,
            lol_tr, lol_va, lol_te, device,
        ),
    }

    p = os.path.join(ROOT, "Results/hkec_ablation.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {p}", flush=True)


if __name__ == "__main__":
    main()

