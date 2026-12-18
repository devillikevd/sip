"""Evaluate 8x D4 TTA and L_RST + L_MIR ensemble without touching test-set selection."""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips
import numpy as np
import torch

from evaluate_unified import (
    apply_gt_mean,
    build_datasets,
    compute_metrics,
    load_model_from_spec,
    load_rgb_np,
)


def tta8_forward(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    preds = []
    for flip in (False, True):
        xf = torch.flip(x, dims=[3]) if flip else x
        for r in range(4):
            xr = torch.rot90(xf, k=r, dims=[2, 3]) if r else xf
            out = model(xr).clamp(0.0, 1.0)
            if r:
                out = torch.rot90(out, k=(4 - r) % 4, dims=[2, 3])
            if flip:
                out = torch.flip(out, dims=[3])
            preds.append(out)
    return torch.stack(preds, dim=0).mean(dim=0)


def eval_split(models_and_weights, pairs, lpips_fn, device):
    std_rows, gtm_rows = [], []
    with torch.no_grad():
        for lp, hp in pairs:
            in_np = load_rgb_np(lp)
            gt_np = load_rgb_np(hp)
            x = torch.from_numpy(in_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            acc = None
            for model, w in models_and_weights:
                p = tta8_forward(model, x)
                acc = p * w if acc is None else (acc + p * w)
            pred_np = acc.squeeze(0).clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
            std_rows.append(compute_metrics(pred_np, gt_np, lpips_fn, device))
            gtm_rows.append(compute_metrics(apply_gt_mean(pred_np, gt_np), gt_np, lpips_fn, device))

    def agg(rows):
        keys = rows[0].keys()
        return {k: float(np.mean([r[k] for r in rows])) for k in keys}

    return {"standard": agg(std_rows), "gt_mean": agg(gtm_rows)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    datasets = build_datasets(exclude_our485_md5=True)

    syn_raw = load_model_from_spec(
        "L_RST",
        "experiments/kaggle_outputs_lrst_lolv2syn/sip1/experiments/kaggle_lrst_lolv2syn/checkpoints/best_model.pth",
        device,
        use_ema=False,
    )
    day3_raw = load_model_from_spec(
        "L_RST",
        "experiments/kaggle_outputs_lrst_day3/sip1/experiments/kaggle_lrst_day3_256/checkpoints/best_model.pth",
        device,
        use_ema=False,
    )
    day3_ema = load_model_from_spec(
        "L_RST",
        "experiments/kaggle_outputs_lrst_day3/sip1/experiments/kaggle_lrst_day3_256/checkpoints/best_ema_model.pth",
        device,
        use_ema=True,
    )

    lmir_ckpt = "experiments/kaggle_outputs_day2/sip1/experiments/kaggle_lmir_day2_384/checkpoints/best_ema_model.pth"
    lmir_ema = load_model_from_spec("L_MIR", lmir_ckpt, device, use_ema=True)

    results = {}
    runs = [
        ("L_RST_Syn_Raw_8TTA", [(syn_raw, 1.0)], ["lolv2_syn"]),
        ("L_RST_Day3_EMA_8TTA", [(day3_ema, 1.0)], ["lolv2_real_gt_dedup", "lolv2_real_strict_dedup", "eval15"]),
        ("Ensemble_LRST_LMIR_8TTA", [(day3_raw, 0.45), (day3_ema, 0.35), (lmir_ema, 0.20)], ["eval15", "lolv2_real_gt_dedup"]),
    ]

    md_lines = [
        "# 8x D4 TTA & Specialist Ensemble Evaluation",
        "",
        "| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ |",
        "|---|---|---|---:|---:|---:|---:|",
    ]

    for name, mw, splits in runs:
        results[name] = {}
        for sp in splits:
            pairs = datasets[sp]
            res = eval_split(mw, pairs, lpips_fn, device)
            results[name][sp] = res
            for proto in ("standard", "gt_mean"):
                m = res[proto]
                print(f"[{name} | {sp} ({len(pairs)}) | {proto}] PSNR={m['psnr']:.2f} SSIM={m['ssim']:.4f} LPIPS={m['lpips']:.4f} dE76={m['de76']:.2f}")
                md_lines.append(
                    f"| {name} | {sp} ({len(pairs)}) | {proto} | {m['psnr']:.2f} | {m['ssim']:.4f} | {m['lpips']:.4f} | {m['de76']:.2f} |"
                )

    with open(os.path.join(ROOT, "Results/eval_8tta_ensemble.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ROOT, "Results/eval_8tta_ensemble.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print("Saved Results/eval_8tta_ensemble.json and .md")


if __name__ == "__main__":
    main()
