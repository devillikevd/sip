"""Canonical 5-Dataset Unpaired LLIE Benchmark Evaluation (LIME, DICM-69, MEF, NPE, VV)."""

import copy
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

from scripts.eval_official_sota import load_retinexformer
from scripts.eval_unpaired import load_img_tensor
from scripts.evaluate_unified import load_model_from_spec


def make_soup(path_a: str, use_ema_a: bool, path_b: str, use_ema_b: bool, device: torch.device):
    ma = load_model_from_spec("L_RST", path_a, device, use_ema=use_ema_a)
    mb = load_model_from_spec("L_RST", path_b, device, use_ema=use_ema_b)
    soup = copy.deepcopy(ma).to(device).eval()
    sda, sdb = ma.state_dict(), mb.state_dict()
    sd = {}
    for k in sda:
        if torch.is_floating_point(sda[k]):
            sd[k] = (0.5 * sda[k].float() + 0.5 * sdb[k].float()).to(sda[k].dtype)
        else:
            sd[k] = sda[k]
    soup.load_state_dict(sd)
    del ma, mb
    return soup


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_iqa = piq.CLIPIQA().to(device).eval()

    bench_dirs = [
        ("LIME", "data/benchmarks/LIME"),
        ("DICM", "data/benchmarks/DICM_69"),
        ("MEF", "data/benchmarks/MEF"),
        ("NPE", "data/benchmarks/NPE"),
        ("VV", "data/benchmarks/VV"),
    ]
    benchmarks = {}
    for bname, rel_dir in bench_dirs:
        files = sorted(
            p for p in glob.glob(os.path.join(ROOT, rel_dir, "*.*"))
            if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif"))
        )
        loaded = []
        for fp in files:
            try:
                loaded.append(load_img_tensor(fp, max_side=768))
            except Exception as e:
                print(f"Skipping {fp}: {e}", flush=True)
        benchmarks[bname] = loaded
        print(f"Loaded {bname}: {len(loaded)} images", flush=True)

    specs = [
        ("Raw_Input", "RAW", None, False, False),
        ("Retinexformer_LOLv1", "RF", "LOL_v1.pth", False, False),
        ("L_RST_Day2_ExpGate", "L_RST", "experiments/kaggle_outputs_lrst_day2/sip1/experiments/kaggle_lrst_day2_256/checkpoints/best_model.pth", True, True),
        ("L_RST_384_Polish_ExpGate", "L_RST", "experiments/local_lrst_384_polish/checkpoints/best_ema_model.pth", True, True),
        ("L_RST_Full400_Soup_ExpGate", "SOUP", (
            "experiments/kaggle_outputs_lrst_full400/outputs/checkpoints/best_model.pth", False,
            "experiments/colab_lrst_all485_400/best_ema_model.pth", True,
        ), False, True),
        ("L_RST_Full400_Ep94_ExpGate", "L_RST", "experiments/kaggle_outputs_lrst_full400/outputs/checkpoints/latest_checkpoint.pth", True, True),
    ]

    rows = []
    summary = {}
    for label, cfg, ckpt, use_ema, exp_gate in specs:
        print(f"\n=== {label} ===", flush=True)
        if cfg == "RAW":
            model = None
        elif cfg == "RF":
            model = load_retinexformer(ckpt, device)
        elif cfg == "SOUP":
            pa, ea, pb, eb = ckpt
            model = make_soup(pa, ea, pb, eb, device)
        else:
            model = load_model_from_spec(cfg, ckpt, device, use_ema=use_ema)

        all_b, all_c = [], []
        summary[label] = {}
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
                    del x_in
                with torch.no_grad():
                    b_val = float(piq.brisque(pred.float(), data_range=1.0).item())
                    c_val = float(clip_iqa(pred.float()).item())
                brisques.append(b_val)
                clips.append(c_val)
                all_b.append(b_val)
                all_c.append(c_val)
                del x_dev, pred
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            bm, cm = float(np.mean(brisques)), float(np.mean(clips))
            print(f"  [{bname:4s} ({len(imgs):2d})] BRISQUE={bm:.2f} | CLIP-IQA={cm:.4f}", flush=True)
            summary[label][bname] = {"n": len(imgs), "brisque": round(bm, 2), "clip_iqa": round(cm, 4)}
            rows.append({"model": label, "dataset": bname, "n": len(imgs), "brisque": round(bm, 2), "clip_iqa": round(cm, 4)})

        avg_b = float(np.mean([summary[label][d]["brisque"] for d, _ in bench_dirs]))
        avg_c = float(np.mean([summary[label][d]["clip_iqa"] for d, _ in bench_dirs]))
        print(f"  [MEAN-5 ] BRISQUE={avg_b:.2f} | CLIP-IQA={avg_c:.4f}", flush=True)
        summary[label]["MEAN5"] = {"n": len(all_b), "brisque": round(avg_b, 2), "clip_iqa": round(avg_c, 4)}
        rows.append({"model": label, "dataset": "MEAN5", "n": len(all_b), "brisque": round(avg_b, 2), "clip_iqa": round(avg_c, 4)})

        if model is not None:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    os.makedirs(os.path.join(ROOT, "Results"), exist_ok=True)
    with open(os.path.join(ROOT, "Results", "unpaired_5bench.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ROOT, "Results", "unpaired_5bench.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "n", "brisque", "clip_iqa"])
        w.writeheader()
        w.writerows(rows)

    md = [
        "# Canonical 5-Dataset Unpaired LLIE Benchmark (LIME, DICM-69, MEF, NPE, VV; N=128)",
        "",
        "| Model | LIME (10) | DICM (69) | MEF (17) | NPE (8) | VV (24) | 5-Set Mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "*(Cells: BRISQUE ↓ / CLIP-IQA ↑, `max_side=768`)*",
        "",
    ]
    for label, _, _, _, _ in specs:
        vals = [f"{summary[label][d]['brisque']:.2f} / {summary[label][d]['clip_iqa']:.4f}" for d in ("LIME", "DICM", "MEF", "NPE", "VV", "MEAN5")]
        md.append(f"| {label} | " + " | ".join(vals) + " |")
    with open(os.path.join(ROOT, "Results", "unpaired_5bench.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\nSaved Results/unpaired_5bench.{json,csv,md}", flush=True)


if __name__ == "__main__":
    main()

