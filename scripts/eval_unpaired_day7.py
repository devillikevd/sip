"""Day 7 Unpaired Evaluation (LIME & DICM) for L_RST_Day2, L_MIR_Day2, and Exposure-Gated L_RST_Day2."""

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

from scripts.eval_unpaired import load_img_tensor
from scripts.evaluate_unified import load_model_from_spec


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_iqa = piq.CLIPIQA().to(device).eval()

    benchmarks = {}
    for bname in ("LIME", "DICM"):
        files = sorted(glob.glob(os.path.join(ROOT, f"data/benchmarks/{bname}/*.*")))
        loaded = []
        for fp in files:
            try:
                loaded.append(load_img_tensor(fp))
            except Exception:
                continue
        benchmarks[bname] = loaded

    specs = [
        ("Raw_Input", "RAW", "none", False, False),
        ("L_MIR_Day2_EMA", "L_MIR", "experiments/kaggle_outputs_day2/sip1/experiments/kaggle_lmir_day2_384/checkpoints/best_ema_model.pth", True, False),
        ("L_RST_Day2", "L_RST", "experiments/kaggle_outputs_lrst_day2/sip1/experiments/kaggle_lrst_day2_256/checkpoints/best_model.pth", True, False),
        ("L_RST_Day2_ExpGate", "L_RST", "experiments/kaggle_outputs_lrst_day2/sip1/experiments/kaggle_lrst_day2_256/checkpoints/best_model.pth", True, True),
    ]

    rows = []
    for label, cfg, ckpt, use_ema, exp_gate in specs:
        model = None if cfg == "RAW" else load_model_from_spec(cfg, ckpt, device, use_ema=use_ema)
        for bname, imgs in benchmarks.items():
            brisques, clips = [], []
            for x in imgs:
                x_dev = x.to(device)
                if model is None:
                    pred = x_dev
                else:
                    _, _, h0, w0 = x_dev.shape
                    ph = (8 - h0 % 8) % 8
                    pw = (8 - w0 % 8) % 8
                    x_in = torch.nn.functional.pad(x_dev, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x_dev
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                            pred = model(x_in)[:, :, :h0, :w0].clamp(0.0, 1.0)
                    if exp_gate:
                        y_in = float((0.299 * x_dev[:, 0] + 0.587 * x_dev[:, 1] + 0.114 * x_dev[:, 2]).mean().item())
                        alpha = max(0.25, min(1.0, (0.35 - y_in) / 0.30))
                        pred = (alpha * pred + (1.0 - alpha) * x_dev).clamp(0.0, 1.0)
                with torch.no_grad():
                    b_val = float(piq.brisque(pred.float(), data_range=1.0).item())
                    c_val = float(clip_iqa(pred.float()).item())
                brisques.append(b_val)
                clips.append(c_val)
            bm, cm = float(np.mean(brisques)), float(np.mean(clips))
            print(f"[{label:20s} | {bname:4s} ({len(imgs)})] BRISQUE={bm:.2f} | CLIP-IQA={cm:.4f}", flush=True)
            rows.append({"model": label, "dataset": bname, "n": len(imgs), "brisque": round(bm, 2), "clip_iqa": round(cm, 4)})
        if model is not None:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    os.makedirs(os.path.join(ROOT, "Results"), exist_ok=True)
    with open(os.path.join(ROOT, "Results", "day7_unpaired.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(ROOT, "Results", "day7_unpaired.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "n", "brisque", "clip_iqa"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(ROOT, "Results", "day7_unpaired.md"), "w", encoding="utf-8") as f:
        f.write("# Day 7 Unpaired Evaluation (LIME & DICM)\n\n")
        f.write("| Model | Dataset (N) | BRISQUE ↓ | CLIP-IQA ↑ |\n")
        f.write("|---|---|---:|---:|\n")
        for r in rows:
            f.write(f"| {r['model']} | {r['dataset']} ({r['n']}) | {r['brisque']:.2f} | {r['clip_iqa']:.4f} |\n")
    print("\nSaved Results/day7_unpaired.{json,csv,md}")


if __name__ == "__main__":
    main()

