"""Day 7 ExDark YOLOv8n Fine-Tuning: Raw vs L_RST_Day2_ExpGate Enhanced (6,667 train / 695 val)."""

import csv
import json
import os
import shutil
import sys

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from scripts.evaluate_unified import load_model_from_spec

EXDARK_NAMES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table",
]


def prepare_yolo_dataset(mode: str, model=None, device=None):
    base = os.path.join(ROOT, "data", "ExDark_YOLO", mode)
    yaml_path = os.path.join(base, "data.yaml")
    if os.path.isfile(yaml_path) and len(os.listdir(os.path.join(base, "images", "val"))) == 695:
        print(f"[{mode}] Dataset already prepared at {base}")
        return yaml_path

    for sp, ann_name in [("train", "exdark_train.json"), ("val", "exdark_val.json")]:
        img_out = os.path.join(base, "images", sp)
        lbl_out = os.path.join(base, "labels", sp)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        with open(os.path.join(ROOT, "data", "ExDark", "annotations", ann_name), "r", encoding="utf-8") as f:
            coco = json.load(f)

        anns_by_img = {}
        for ann in coco["annotations"]:
            anns_by_img.setdefault(ann["image_id"], []).append(ann)

        total = len(coco["images"])
        for idx, info in enumerate(coco["images"]):
            src = os.path.join(ROOT, "data", "ExDark", info["file_name"])
            stem = f"{info['id']:06d}"
            dst_img = os.path.join(img_out, f"{stem}.jpg")
            dst_lbl = os.path.join(lbl_out, f"{stem}.txt")

            if not os.path.isfile(dst_img):
                if model is None:
                    shutil.copy2(src, dst_img)
                else:
                    with Image.open(src) as im:
                        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
                    _, _, h0, w0 = x.shape
                    ph = (8 - h0 % 8) % 8
                    pw = (8 - w0 % 8) % 8
                    x_in = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
                    with torch.inference_mode():
                        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                            pred = model(x_in)[:, :, :h0, :w0].clamp(0.0, 1.0)
                    y_in = float((0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean().item())
                    alpha = max(0.25, min(1.0, (0.35 - y_in) / 0.30))
                    out = (alpha * pred + (1.0 - alpha) * x).clamp(0.0, 1.0)
                    u8 = out.mul(255.0).clamp(0.0, 255.0).byte().squeeze(0).permute(1, 2, 0).cpu().numpy()
                    Image.fromarray(u8).save(dst_img, quality=95)

            iw, ih = info["width"], info["height"]
            lines = []
            for ann in anns_by_img.get(info["id"], []):
                cid = int(ann["category_id"]) - 1
                x, y, w, h = ann["bbox"]
                if max(x, y, w, h) > 1.5:
                    x, y, w, h = x / iw, y / ih, w / iw, h / ih
                xc = max(0.0, min(1.0, x + 0.5 * w))
                yc = max(0.0, min(1.0, y + 0.5 * h))
                w = max(0.001, min(1.0, w))
                h = max(0.001, min(1.0, h))
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
            with open(dst_lbl, "w", encoding="utf-8") as lf:
                lf.writelines(lines)

            if (idx + 1) % 1000 == 0 or (idx + 1) == total:
                print(f"  [{mode} | {sp}] {idx+1}/{total}", flush=True)

    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write(f"path: {base.replace(os.sep, '/')}\n")
        yf.write("train: images/train\n")
        yf.write("val: images/val\n")
        yf.write(f"nc: {len(EXDARK_NAMES)}\n")
        yf.write(f"names: {EXDARK_NAMES}\n")
    return yaml_path


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_yaml = prepare_yolo_dataset("raw")
    model = load_model_from_spec(
        "L_RST",
        "experiments/kaggle_outputs_lrst_day2/sip1/experiments/kaggle_lrst_day2_256/checkpoints/best_model.pth",
        device,
        use_ema=True,
    )
    enh_yaml = prepare_yolo_dataset("enh", model=model, device=device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results = []
    for label, yaml_path in [("Raw_ExDark_YOLO", raw_yaml), ("L_RST_Day2_ExpGate_YOLO", enh_yaml)]:
        print(f"\n=== Fine-tuning YOLOv8n on {label} (15 epochs @ 384) ===", flush=True)
        yolo = YOLO("yolov8n.pt")
        yolo.train(
            data=yaml_path,
            epochs=15,
            imgsz=384,
            batch=16,
            workers=0,
            seed=42,
            project=os.path.join(ROOT, "experiments", "day7_exdark_yolo"),
            name=label,
            exist_ok=True,
            verbose=False,
        )
        metrics = yolo.val(data=yaml_path, imgsz=384, batch=16, workers=0, verbose=False)
        map50 = float(metrics.box.map50) * 100.0
        map50_95 = float(metrics.box.map) * 100.0
        print(f"  [{label}] mAP@0.5 = {map50:.2f}% | mAP@0.5:0.95 = {map50_95:.2f}%", flush=True)
        results.append({"model": label, "mAP50": round(map50, 2), "mAP50_95": round(map50_95, 2)})

    os.makedirs(os.path.join(ROOT, "Results"), exist_ok=True)
    with open(os.path.join(ROOT, "Results", "day7_exdark_finetuned.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ROOT, "Results", "day7_exdark_finetuned.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "mAP50", "mAP50_95"])
        w.writeheader()
        w.writerows(results)
    with open(os.path.join(ROOT, "Results", "day7_exdark_finetuned.md"), "w", encoding="utf-8") as f:
        f.write("# Day 7 Fine-Tuned ExDark YOLOv8n Detection (6,667 train / 695 val, 15 epochs @ 384)\n\n")
        f.write("| Input Domain | mAP@0.5 (%) ↑ | mAP@0.5:0.95 (%) ↑ |\n")
        f.write("|---|---:|---:|\n")
        for r in results:
            f.write(f"| {r['model']} | {r['mAP50']:.2f} | {r['mAP50_95']:.2f} |\n")
    print("\nSaved Results/day7_exdark_finetuned.{json,csv,md}")


if __name__ == "__main__":
    main()

