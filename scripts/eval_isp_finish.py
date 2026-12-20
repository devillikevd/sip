"""Ablation & Benchmark for Zero-Training Adaptive ISP Finish.

Evaluates L_RST_Full400_Ep94_EMA + modular ISP Finish variants across:
  - Canonical 5-dataset unpaired suite: LIME(10), DICM(69), MEF(17), NPE(8), VV(24) (N=128)
  - Paired LOL eval15 (15) to verify distortion trade-offs transparently
Also saves side-by-side qualitative visual comparison PNGs to Results/.
"""

import csv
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
from PIL import Image, ImageDraw

from isp_finish import adaptive_isp_finish
from scripts.eval_unpaired import load_img_tensor
from scripts.evaluate_unified import (
    apply_gt_mean,
    build_datasets,
    compute_metrics,
    load_model_from_spec,
    load_rgb_np,
)


def infer_rgb(model, rgb_np: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(rgb_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    _, _, h0, w0 = x.shape
    ph = (8 - h0 % 8) % 8
    pw = (8 - w0 % 8) % 8
    x_in = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred = model(x_in)[:, :, :h0, :w0].float().clamp(0.0, 1.0)
    out = pred.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    del x, x_in, pred
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def iqa_scores(rgb_np: np.ndarray, clip_iqa, device: torch.device) -> tuple[float, float]:
    t = torch.from_numpy(rgb_np.transpose(2, 0, 1)).unsqueeze(0).to(device).float().clamp(0.0, 1.0)
    with torch.no_grad():
        b = float(piq.brisque(t, data_range=1.0).item())
        c = float(clip_iqa(t).item())
    del t
    return b, c


def save_strip(panels: list[tuple[str, np.ndarray]], out_path: str, height: int = 360):
    resized = []
    for label, arr in panels:
        im = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8))
        w = max(1, int(im.width * (height / im.height)))
        im = im.resize((w, height), Image.BICUBIC)
        canvas = Image.new("RGB", (w, height + 28), (18, 18, 22))
        canvas.paste(im, (0, 28))
        dr = ImageDraw.Draw(canvas)
        dr.text((8, 7), label, fill=(240, 240, 245))
        resized.append(canvas)
    total_w = sum(c.width for c in resized) + 6 * (len(resized) - 1)
    row = Image.new("RGB", (total_w, height + 28), (40, 40, 48))
    x = 0
    for c in resized:
        row.paste(c, (x, 0))
        x += c.width + 6
    row.save(out_path)


def main():
    import lpips

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_iqa = piq.CLIPIQA().to(device).eval()
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    ckpt = "experiments/kaggle_outputs_lrst_full400/outputs/checkpoints/latest_checkpoint.pth"
    model = load_model_from_spec("L_RST", ckpt, device, use_ema=True)

    # Pre-run neural model once per image for exact apples-to-apples ablation
    bench_dirs = [
        ("LIME", "data/benchmarks/LIME"),
        ("DICM", "data/benchmarks/DICM_69"),
        ("MEF", "data/benchmarks/MEF"),
        ("NPE", "data/benchmarks/NPE"),
        ("VV", "data/benchmarks/VV"),
    ]
    cached_unpaired = {}
    print("=== Caching L_RST_Ep94_EMA outputs on 5 unpaired benchmarks (N=128) ===", flush=True)
    for bname, rel_dir in bench_dirs:
        files = sorted(
            p for p in glob.glob(os.path.join(ROOT, rel_dir, "*.*"))
            if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif"))
        )
        items = []
        for fp in files:
            try:
                in_np = load_img_tensor(fp, max_side=768).squeeze(0).numpy().transpose(1, 2, 0)
                pred_np = infer_rgb(model, in_np, device)
                items.append((os.path.basename(fp), in_np, pred_np))
            except Exception as e:
                print(f"Skipping {fp}: {e}", flush=True)
        cached_unpaired[bname] = items
        print(f"  Cached {bname}: {len(items)}", flush=True)

    # Pre-run on eval15 (15)
    eval15_pairs = build_datasets(exclude_our485_md5=True)["eval15"]
    cached_eval15 = []
    for lp, hp in eval15_pairs:
        in_np = load_rgb_np(lp)
        gt_np = load_rgb_np(hp)
        pred_np = infer_rgb(model, in_np, device)
        cached_eval15.append((os.path.basename(lp), in_np, pred_np, gt_np))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    variants = [
        ("Raw_Model", dict(use_exp_gate=False, use_tone_map=False, use_mertens=False, use_denoise_detail=False, use_wb=False)),
        ("ExpGate", dict(use_exp_gate=True, use_tone_map=False, use_mertens=False, use_denoise_detail=False, use_wb=False)),
        ("ExpGate+Tone", dict(use_exp_gate=True, use_tone_map=True, use_mertens=False, use_denoise_detail=False, use_wb=False)),
        ("ExpGate+Tone+DenoiseDetail", dict(use_exp_gate=True, use_tone_map=True, use_mertens=False, use_denoise_detail=True, use_wb=False)),
        ("ExpGate+Tone+Mertens", dict(use_exp_gate=True, use_tone_map=True, use_mertens=True, use_denoise_detail=False, use_wb=False)),
        ("ISP_Full", dict(use_exp_gate=True, use_tone_map=True, use_mertens=True, use_denoise_detail=True, use_wb=False)),
        ("ISP_Full+SoftWB", dict(use_exp_gate=True, use_tone_map=True, use_mertens=True, use_denoise_detail=True, use_wb=True)),
    ]

    summary = {"unpaired": {}, "eval15": {}}
    csv_rows = []
    print("\n=== Unpaired 5-Set Ablation (BRISQUE ↓ / CLIP-IQA ↑) ===", flush=True)
    for vname, kw in variants:
        summary["unpaired"][vname] = {}
        bs_all, cs_all = [], []
        for bname, _ in bench_dirs:
            bs, cs = [], []
            for _, in_np, pred_np in cached_unpaired[bname]:
                out_np = adaptive_isp_finish(pred_np, in_np, **kw)
                b, c = iqa_scores(out_np, clip_iqa, device)
                bs.append(b)
                cs.append(c)
            bm, cm = float(np.mean(bs)), float(np.mean(cs))
            bs_all.append(bm)
            cs_all.append(cm)
            summary["unpaired"][vname][bname] = {"brisque": round(bm, 2), "clip_iqa": round(cm, 4)}
            csv_rows.append({"variant": vname, "dataset": bname, "brisque": round(bm, 2), "clip_iqa": round(cm, 4)})
        m5b, m5c = float(np.mean(bs_all)), float(np.mean(cs_all))
        summary["unpaired"][vname]["MEAN5"] = {"brisque": round(m5b, 2), "clip_iqa": round(m5c, 4)}
        csv_rows.append({"variant": vname, "dataset": "MEAN5", "brisque": round(m5b, 2), "clip_iqa": round(m5c, 4)})
        print(
            f"[{vname:26s}] LIME={summary['unpaired'][vname]['LIME']['brisque']:.2f}/{summary['unpaired'][vname]['LIME']['clip_iqa']:.4f} | "
            f"DICM={summary['unpaired'][vname]['DICM']['brisque']:.2f}/{summary['unpaired'][vname]['DICM']['clip_iqa']:.4f} | "
            f"MEF={summary['unpaired'][vname]['MEF']['brisque']:.2f}/{summary['unpaired'][vname]['MEF']['clip_iqa']:.4f} | "
            f"NPE={summary['unpaired'][vname]['NPE']['brisque']:.2f}/{summary['unpaired'][vname]['NPE']['clip_iqa']:.4f} | "
            f"VV={summary['unpaired'][vname]['VV']['brisque']:.2f}/{summary['unpaired'][vname]['VV']['clip_iqa']:.4f} | "
            f"MEAN5={m5b:.2f}/{m5c:.4f}",
            flush=True,
        )

    print("\n=== Paired eval15 (15) Trade-off ===", flush=True)
    for vname, kw in variants:
        std_r, gtm_r = [], []
        for _, in_np, pred_np, gt_np in cached_eval15:
            out_np = adaptive_isp_finish(pred_np, in_np, **kw)
            std_r.append(compute_metrics(out_np, gt_np, lpips_fn, device))
            gtm_r.append(compute_metrics(apply_gt_mean(out_np, gt_np), gt_np, lpips_fn, device))

        def agg(rows):
            return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}

        s_agg, g_agg = agg(std_r), agg(gtm_r)
        summary["eval15"][vname] = {"standard": s_agg, "gt_mean": g_agg}
        print(
            f"[{vname:26s}] std PSNR={s_agg['psnr']:.2f} SSIM={s_agg['ssim']:.4f} LPIPS={s_agg['lpips']:.4f} | "
            f"GT-mean PSNR={g_agg['psnr']:.2f} SSIM={g_agg['ssim']:.4f}",
            flush=True,
        )

    os.makedirs(os.path.join(ROOT, "Results"), exist_ok=True)
    with open(os.path.join(ROOT, "Results", "isp_finish_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ROOT, "Results", "isp_finish_ablation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "dataset", "brisque", "clip_iqa"])
        w.writeheader()
        w.writerows(csv_rows)

    md = [
        "# Adaptive ISP Finish Ablation (`L_RST_Full400_Ep94_EMA`)",
        "",
        "## Unpaired 5-Dataset Suite (`N=128`; BRISQUE ↓ / CLIP-IQA ↑)",
        "| Variant | LIME (10) | DICM (69) | MEF (17) | NPE (8) | VV (24) | 5-Set Mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for vname, _ in variants:
        u = summary["unpaired"][vname]
        vals = [f"{u[d]['brisque']:.2f} / {u[d]['clip_iqa']:.4f}" for d in ("LIME", "DICM", "MEF", "NPE", "VV", "MEAN5")]
        md.append(f"| {vname} | " + " | ".join(vals) + " |")
    md += [
        "",
        "## Paired `eval15` (15) Distortion Trade-Off",
        "| Variant | Std PSNR ↑ | Std SSIM ↑ | Std LPIPS ↓ | GT-Mean PSNR ↑ | GT-Mean SSIM ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for vname, _ in variants:
        s = summary["eval15"][vname]["standard"]
        g = summary["eval15"][vname]["gt_mean"]
        md.append(f"| {vname} | {s['psnr']:.2f} | {s['ssim']:.4f} | {s['lpips']:.4f} | {g['psnr']:.2f} | {g['ssim']:.4f} |")
    with open(os.path.join(ROOT, "Results", "isp_finish_ablation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # Save visual comparison strips for 3 diverse scenes (LIME, DICM, VV)
    samples = [
        ("LIME", 0, "isp_cmp_lime.png"),
        ("DICM", 0, "isp_cmp_dicm.png"),
        ("VV", 0, "isp_cmp_vv.png"),
    ]
    for bname, idx, fname in samples:
        if cached_unpaired[bname]:
            fn, in_np, pred_np = cached_unpaired[bname][min(idx, len(cached_unpaired[bname]) - 1)]
            panels = [
                (f"Input ({bname}: {fn})", in_np),
                ("L_RST Raw", pred_np),
                ("+ExpGate", adaptive_isp_finish(pred_np, in_np, use_tone_map=False, use_mertens=False, use_denoise_detail=False)),
                ("+Tone+Denoise", adaptive_isp_finish(pred_np, in_np, use_mertens=False)),
                ("ISP Full", adaptive_isp_finish(pred_np, in_np, use_mertens=True)),
            ]
            save_strip(panels, os.path.join(ROOT, "Results", fname))
    print("\nSaved Results/isp_finish_ablation.{json,csv,md} and isp_cmp_*.png", flush=True)


if __name__ == "__main__":
    main()

