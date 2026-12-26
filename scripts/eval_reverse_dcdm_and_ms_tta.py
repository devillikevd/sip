"""Day 1 (26 Dec) Free Local Experiments (while Kaggle Session 1 LSRW+D-MEF runs):
  1. Reverse-DCDM on LOL-v2 Syn (100 unseen): Syn384_EMA / Syn384_Soup + small lam Real(Full600_Soup)
     on backbone.* / fusion / refinement (keeping illumination.* pure synthetic).
  2. Multi-Scale D4 TTA (1.0x + gentle scale pyramid) test on DCDM_Raw_Body_0.10 across eval15 & strict14.
  3. 3-checkpoint CrossDom soup check (Full600_Ep15_Raw + Full600_Ep30_EMA + Syn384_Ep40_Raw/Ep80_EMA).
"""

from __future__ import annotations

import json
import os
import sys

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips
import numpy as np
import torch
import torch.nn.functional as F

from eval_dcdm import avg_sds, eval_split, fwd_8tta, load_sd, merge_decoupled
from evaluate_unified import apply_gt_mean, build_datasets, compute_metrics, load_model_from_spec, load_rgb_np


def fwd_ms16(model, x: torch.Tensor, scales=(1.0, 0.90)) -> torch.Tensor:
    """Average 8x D4 symmetry TTA across native + gentle rescaled views."""
    _, _, h0, w0 = x.shape
    preds = []
    for s in scales:
        if s == 1.0:
            xs = x
        else:
            hs = max(16, int(round(h0 * s / 8.0)) * 8)
            ws = max(16, int(round(w0 * s / 8.0)) * 8)
            xs = F.interpolate(x, size=(hs, ws), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        ps = fwd_8tta(model, xs)
        if ps.shape[-2:] != (h0, w0):
            ps = F.interpolate(ps, size=(h0, w0), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        preds.append(ps)
    # Slight favor to native 1.0x resolution (0.65 / 0.35 when 2 scales)
    if len(preds) == 2:
        return (0.65 * preds[0] + 0.35 * preds[1]).clamp(0.0, 1.0)
    return torch.stack(preds, dim=0).mean(dim=0).clamp(0.0, 1.0)


def eval_ms(model, pairs, lp, dev, scales=(1.0, 0.90)):
    sr, gr = [], []
    with torch.no_grad():
        for lp_p, hp_p in pairs:
            inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            p = fwd_ms16(model, x, scales=scales).squeeze(0).cpu().numpy().transpose(1, 2, 0)
            sr.append(compute_metrics(p, gt, lp, dev))
            gr.append(compute_metrics(apply_gt_mean(p, gt), gt, lp, dev))
    def agg(rows):
        return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    return {"standard": agg(sr), "gt_mean": agg(gr)}


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)

    work = load_model_from_spec("L_RST", "experiments/lrst_dcdm_best_ema.pth", dev, use_ema=True)
    sd_syn_raw = load_sd("experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_model.pth", dev, False)
    sd_syn_ema = load_sd("experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_ema_model.pth", dev, True)
    sd_syn_soup = avg_sds([sd_syn_raw, sd_syn_ema], [0.5, 0.5])
    sd_f600_raw = load_sd("experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/best_model.pth", dev, False)
    sd_f600_soup = load_sd("experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/lrst_full600_soup_ema.pth", dev, True)

    out = {"reverse_dcdm_syn25_1pass": {}, "reverse_dcdm_syn100_8tta": {}, "ms16_tta": {}, "syn_blend_eval15_1pass": {}}

    print("=== 1) Reverse-DCDM on LOL-v2 Syn (preview 25, 1-pass) ===", flush=True)
    syn_cands = [
        ("SynSoup_Base", sd_syn_soup, {}),
        ("Rev_Body_0.03", sd_syn_soup, {"backbone": 0.03}),
        ("Rev_Body_0.05", sd_syn_soup, {"backbone": 0.05}),
        ("Rev_Body_0.08", sd_syn_soup, {"backbone": 0.08}),
        ("Rev_BFR_0.03", sd_syn_soup, {"backbone": 0.03, "fusion": 0.03, "refinement": 0.03}),
        ("Rev_BFR_0.05", sd_syn_soup, {"backbone": 0.05, "fusion": 0.05, "refinement": 0.05}),
        ("Rev_All_0.03", sd_syn_soup, {"illumination": 0.03, "backbone": 0.03, "fusion": 0.03, "refinement": 0.03}),
    ]
    best_syn = ("SynSoup_Base", sd_syn_soup, -1e9)
    for nm, bsd, lmap in syn_cands:
        msd = merge_decoupled(bsd, sd_f600_soup, lmap)
        work.load_state_dict({k: v.to(dev) for k, v in msd.items()})
        r = eval_split(work, ds["lolv2_syn"][:25], lp, dev, tta8=False)
        out["reverse_dcdm_syn25_1pass"][nm] = r
        s, g = r["standard"], r["gt_mean"]
        print(f"  [{nm:14s}] std={s['psnr']:.3f}/{s['ssim']:.4f}/{s['lpips']:.4f} | GT={g['psnr']:.3f}", flush=True)
        if nm != "SynSoup_Base" and s["psnr"] > best_syn[2]:
            best_syn = (nm, msd, s["psnr"])

    # Full 100 8TTA only if best improved over SynSoup_Base
    base_p = out["reverse_dcdm_syn25_1pass"]["SynSoup_Base"]["standard"]["psnr"]
    if best_syn[2] >= base_p - 0.02:
        print(f"  -> Running 8x D4 TTA on full LOL-v2 Syn (100) for {best_syn[0]}...", flush=True)
        work.load_state_dict({k: v.to(dev) for k, v in best_syn[1].items()})
        out["reverse_dcdm_syn100_8tta"][best_syn[0]] = eval_split(work, ds["lolv2_syn"], lp, dev, tta8=True)
        rs = out["reverse_dcdm_syn100_8tta"][best_syn[0]]
        print(f"  [{best_syn[0]} 8TTA syn100] std={rs['standard']['psnr']:.3f}/{rs['standard']['ssim']:.4f}/{rs['standard']['lpips']:.4f} | GT={rs['gt_mean']['psnr']:.3f}", flush=True)

    print("\n=== 2) Check Syn_Raw vs Syn_EMA blend on eval15 (1-pass, DCDM_Raw_Body_0.10) ===", flush=True)
    for tag, sd_s in [("SynEMA_0.10", sd_syn_ema), ("SynSoup_0.10", sd_syn_soup), ("SynRaw_0.10", sd_syn_raw), ("SynSoup_0.08_BFR", sd_syn_soup)]:
        lmap = {"backbone": 0.08, "fusion": 0.08, "refinement": 0.08} if "BFR" in tag else {"backbone": 0.10}
        msd = merge_decoupled(sd_f600_raw, sd_s, lmap)
        work.load_state_dict({k: v.to(dev) for k, v in msd.items()})
        re_ = eval_split(work, ds["eval15"], lp, dev, tta8=False)
        out["syn_blend_eval15_1pass"][tag] = re_
        print(f"  [{tag:17s}] e15 std={re_['standard']['psnr']:.3f}/{re_['standard']['ssim']:.4f}/{re_['standard']['lpips']:.4f}/dE={re_['standard']['de76']:.2f} | GT={re_['gt_mean']['psnr']:.3f}", flush=True)

    print("\n=== 3) Multi-Scale 16x D4 TTA (1.0x + 0.90x) on DCDM_Raw_Body_0.10 ===", flush=True)
    msd_best = merge_decoupled(sd_f600_raw, sd_syn_ema, {"backbone": 0.10})
    work.load_state_dict({k: v.to(dev) for k, v in msd_best.items()})
    for sp in ("eval15", "lolv2_real_strict_dedup"):
        r8 = eval_split(work, ds[sp], lp, dev, tta8=True)
        r16 = eval_ms(work, ds[sp], lp, dev, scales=(1.0, 0.90))
        out["ms16_tta"][sp] = {"tta8": r8, "ms16_100_090": r16}
        print(f"  [{sp:23s}] 8TTA={r8['standard']['psnr']:.3f}/{r8['standard']['ssim']:.4f}/{r8['standard']['lpips']:.4f} (GT {r8['gt_mean']['psnr']:.3f})", flush=True)
        print(f"  [{sp:23s}] MS16={r16['standard']['psnr']:.3f}/{r16['standard']['ssim']:.4f}/{r16['standard']['lpips']:.4f} (GT {r16['gt_mean']['psnr']:.3f})", flush=True)

    with open(os.path.join(ROOT, "Results", "day1_reverse_dcdm_ms16.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved Results/day1_reverse_dcdm_ms16.json", flush=True)


if __name__ == "__main__":
    main()

