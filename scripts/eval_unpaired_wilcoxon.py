"""Objective per-image paired Wilcoxon statistical audit across N=128 unpaired scenes.

Replaces subjective placeholders with reproducible, non-fabricated statistics comparing:
  - Raw_Input
  - Retinexformer_LOLv1 (official ICCV 2023 checkpoint)
  - DCDM_BFR_0.08 + AutoDeblock + EdgeCrisp (Ours, default app.py)
  - Full600_Soup + AutoDeblock + EdgeCrisp (Ours)

Reports per-image win rates and two-sided Wilcoxon signed-rank p-values on:
  1. CLIP-IQA (higher is better)
  2. BRISQUE (lower is better)
  3. Highlight clipping fraction (max RGB > 0.99, lower is better)
Also reports the exact 16-scene subset in Results/human_study_key.json (clearly
marked as automated objective metrics, NOT human votes).
"""

from __future__ import annotations

import glob
import json
import os
import sys

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import piq
import torch
from scipy.stats import wilcoxon

from isp_finish import adaptive_isp_finish
from scripts.eval_official_sota import load_retinexformer
from scripts.eval_unpaired import load_img_tensor
from scripts.evaluate_unified import load_model_from_spec


def infer_pad8(model, in_np: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(in_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    _, _, h0, w0 = x.shape
    ph = (8 - h0 % 8) % 8
    pw = (8 - w0 % 8) % 8
    xi = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        pr = model(xi)[:, :, :h0, :w0].float().clamp(0.0, 1.0)
    return pr.squeeze(0).cpu().numpy().transpose(1, 2, 0)


def score_img(arr: np.ndarray, clip_iqa, device: torch.device) -> dict[str, float]:
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device).float().clamp(0.0, 1.0)
    with torch.no_grad():
        br = float(piq.brisque(t, data_range=1.0).item())
        ci = float(clip_iqa(t).item())
    clip99 = float((np.max(arr, axis=2) > 0.99).mean())
    return {"brisque": br, "clip_iqa": ci, "clip99": clip99}


def compare_pair(rows: list[dict], ours_k: str, ref_k: str, metric: str, higher_better: bool) -> dict:
    a = np.array([r[ours_k][metric] for r in rows], dtype=np.float64)
    b = np.array([r[ref_k][metric] for r in rows], dtype=np.float64)
    diff = a - b if higher_better else b - a
    wins = int((diff > 0).sum())
    ties = int((diff == 0).sum())
    losses = int((diff < 0).sum())
    nonzero = diff[diff != 0]
    p_val = float(wilcoxon(nonzero, alternative="two-sided").pvalue) if len(nonzero) >= 1 else 1.0
    return {
        "n": len(rows),
        "ours_mean": round(float(a.mean()), 4),
        "ref_mean": round(float(b.mean()), 4),
        "mean_delta_ours_minus_ref": round(float((a - b).mean()), 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / max(1, len(rows)), 2),
        "wilcoxon_p_two_sided": p_val,
    }


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_iqa = piq.CLIPIQA().to(dev).eval()

    bench_dirs = [
        ("LIME", "data/benchmarks/LIME"),
        ("DICM", "data/benchmarks/DICM_69"),
        ("MEF", "data/benchmarks/MEF"),
        ("NPE", "data/benchmarks/NPE"),
        ("VV", "data/benchmarks/VV"),
    ]
    items = []
    for bn, rd in bench_dirs:
        for fp in sorted(
            p for p in glob.glob(os.path.join(ROOT, rd, "*.*"))
            if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif"))
        ):
            items.append((bn, os.path.basename(fp), load_img_tensor(fp, max_side=768).squeeze(0).numpy().transpose(1, 2, 0)))
    print(f"Loaded N={len(items)} canonical unpaired scenes.", flush=True)

    m_rf = load_retinexformer("LOL_v1.pth", dev)
    m_dcdm = load_model_from_spec("L_RST", "experiments/lrst_dcdm_best_ema.pth", dev, use_ema=True)
    m_f600 = load_model_from_spec("L_RST", "experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/lrst_full600_soup_ema.pth", dev, use_ema=True)

    rows = []
    for idx, (bn, fn, inp) in enumerate(items):
        pr_rf = infer_pad8(m_rf, inp, dev)
        pr_dc = adaptive_isp_finish(infer_pad8(m_dcdm, inp, dev), inp, use_edge_crisp=True, use_auto_deblock=True)
        pr_f6 = adaptive_isp_finish(infer_pad8(m_f600, inp, dev), inp, use_edge_crisp=True, use_auto_deblock=True)
        rows.append({
            "dataset": bn,
            "file": fn,
            "Raw": score_img(inp, clip_iqa, dev),
            "Retinexformer_LOLv1": score_img(pr_rf, clip_iqa, dev),
            "DCDM_ISP": score_img(pr_dc, clip_iqa, dev),
            "Full600_ISP": score_img(pr_f6, clip_iqa, dev),
        })
        if (idx + 1) % 32 == 0:
            print(f"  Scored {idx + 1}/{len(items)}", flush=True)

    del m_rf, m_dcdm, m_f600
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    comparisons = {}
    for ours_k in ("DCDM_ISP", "Full600_ISP"):
        for ref_k in ("Retinexformer_LOLv1", "Raw"):
            tag = f"{ours_k}_vs_{ref_k}"
            comparisons[tag] = {
                "clip_iqa": compare_pair(rows, ours_k, ref_k, "clip_iqa", higher_better=True),
                "brisque": compare_pair(rows, ours_k, ref_k, "brisque", higher_better=False),
                "clip99": compare_pair(rows, ours_k, ref_k, "clip99", higher_better=False),
            }

    # Automated objective audit on the exact 16-scene subset from human_study_key.json
    key_path = os.path.join(ROOT, "Results", "human_study_key.json")
    subset16_cmp = {}
    if os.path.isfile(key_path):
        with open(key_path, "r", encoding="utf-8") as f:
            key = json.load(f)
        want = {(x["dataset"], x["file"]) for x in key}
        sub16 = [r for r in rows if (r["dataset"], r["file"]) in want]
        subset16_cmp = {
            "note": "Automated objective metrics only (NOT human votes).",
            "n_matched": len(sub16),
            "DCDM_ISP_vs_Retinexformer": {
                "clip_iqa": compare_pair(sub16, "DCDM_ISP", "Retinexformer_LOLv1", "clip_iqa", higher_better=True),
                "brisque": compare_pair(sub16, "DCDM_ISP", "Retinexformer_LOLv1", "brisque", higher_better=False),
                "clip99": compare_pair(sub16, "DCDM_ISP", "Retinexformer_LOLv1", "clip99", higher_better=False),
            },
        }

    out = {"n_total": len(rows), "comparisons_n128": comparisons, "subset16_auto_audit": subset16_cmp, "per_image": rows}
    with open(os.path.join(ROOT, "Results", "unpaired_wilcoxon_n128.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== N=128 PAIRED WILCOXON RESULTS ===")
    for tag, d in comparisons.items():
        ci, br, cl = d["clip_iqa"], d["brisque"], d["clip99"]
        print(f"[{tag}]")
        print(f"  CLIP-IQA ↑: {ci['ours_mean']:.4f} vs {ci['ref_mean']:.4f} | wins {ci['wins']}/{ci['n']} ({ci['win_rate_pct']:.1f}%) | p={ci['wilcoxon_p_two_sided']:.3e}")
        print(f"  BRISQUE  ↓: {br['ours_mean']:.2f} vs {br['ref_mean']:.2f} | wins {br['wins']}/{br['n']} ({br['win_rate_pct']:.1f}%) | p={br['wilcoxon_p_two_sided']:.3e}")
        print(f"  Clip>99% ↓: {100*cl['ours_mean']:.3f}% vs {100*cl['ref_mean']:.3f}% | wins {cl['wins']}/{cl['n']} ({cl['win_rate_pct']:.1f}%) | p={cl['wilcoxon_p_two_sided']:.3e}")
    if subset16_cmp:
        sc = subset16_cmp["DCDM_ISP_vs_Retinexformer"]
        print(f"\n[16-Scene Auto Audit (NOT human votes), matched={subset16_cmp['n_matched']}]")
        print(f"  CLIP-IQA wins: {sc['clip_iqa']['wins']}/{sc['clip_iqa']['n']} ({sc['clip_iqa']['win_rate_pct']:.1f}%) p={sc['clip_iqa']['wilcoxon_p_two_sided']:.3e}")
        print(f"  Clip>99% wins: {sc['clip99']['wins']}/{sc['clip99']['n']} ({sc['clip99']['win_rate_pct']:.1f}%) p={sc['clip99']['wilcoxon_p_two_sided']:.3e}")


if __name__ == "__main__":
    main()

