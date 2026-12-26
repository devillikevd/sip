"""Day 8 Qualitative Visual Comparison (eval15 + LOL-v2 Real with zoomed crops and PSNR/SSIM)."""

import os
import sys

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

from scripts.eval_official_sota import load_retinexformer
from scripts.evaluate_unified import load_model_from_spec


def run_img(model, arr: np.ndarray, device: torch.device) -> np.ndarray:
    if model is None:
        return arr
    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    _, _, h0, w0 = x.shape
    ph = (8 - h0 % 8) % 8
    pw = (8 - w0 % 8) % 8
    x_in = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    with torch.inference_mode():
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred = model(x_in)[:, :, :h0, :w0].clamp(0.0, 1.0)
    return pred.squeeze(0).float().permute(1, 2, 0).cpu().numpy()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scenes = [
        ("LOL eval15 #146", "data/LOL/eval15/low/146.png", "data/LOL/eval15/high/146.png", (120, 160, 140, 140)),
        ("LOL eval15 #780", "data/LOL/eval15/low/780.png", "data/LOL/eval15/high/780.png", (180, 140, 140, 140)),
        ("LOL-v2 Real #00700", "data/LOLv2/Real_captured/Test/Input/Normal00700.png" if False else "data/LOLv2/Real_captured/Test/Input/Low00700.png",
         "data/LOLv2/Real_captured/Test/GT/Normal00700.png", (160, 150, 140, 140)),
    ]

    # Use strictly unseen strict-14 scene (00705.png, zero input+GT overlap with our485)
    v2_in_dir = os.path.join(ROOT, "data/LOLv2/Real_captured/Test/Input")
    v2_gt_dir = os.path.join(ROOT, "data/LOLv2/Real_captured/Test/GT")
    v2_in_files = sorted(os.listdir(v2_in_dir))
    v2_gt_files = sorted(os.listdir(v2_gt_dir))
    idx_s14 = next((i for i, fn in enumerate(v2_in_files) if "00705" in fn), 0)
    scenes[2] = (
        f"LOL-v2 Strict-14 ({v2_in_files[idx_s14]})",
        os.path.join("data/LOLv2/Real_captured/Test/Input", v2_in_files[idx_s14]),
        os.path.join("data/LOLv2/Real_captured/Test/GT", v2_gt_files[idx_s14]),
        (150, 140, 140, 140),
    )

    specs = [
        ("Raw Input", "RAW", "none", False),
        ("Clean D (32.55M)", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth", False),
        ("L_MIR 384 (5.48M)", "L_MIR", "experiments/kaggle_outputs_day2/sip1/experiments/kaggle_lmir_day2_384/checkpoints/best_ema_model.pth", True),
        ("L_RST 256 (2.89M)", "L_RST", "experiments/kaggle_outputs_lrst_day2/sip1/experiments/kaggle_lrst_day2_256/checkpoints/best_model.pth", True),
        ("Retinexformer (LOLv1)", "RF", "LOL_v1.pth", False),
        ("Ground Truth", "GT", "none", False),
    ]

    models = {}
    for lbl, cfg, ckpt, use_ema in specs:
        if cfg in ("RAW", "GT"):
            models[lbl] = None
        elif cfg == "RF":
            models[lbl] = load_retinexformer(ckpt, device)
        else:
            models[lbl] = load_model_from_spec(cfg, ckpt, device, use_ema=use_ema)

    fig, axes = plt.subplots(len(scenes), len(specs), figsize=(18, 9.2), dpi=200)
    for r_idx, (sname, low_rel, gt_rel, (zx, zy, zw, zh)) in enumerate(scenes):
        with Image.open(os.path.join(ROOT, low_rel)) as im:
            low_np = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(os.path.join(ROOT, gt_rel)) as im:
            gt_np = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

        for c_idx, (lbl, cfg, _, _) in enumerate(specs):
            ax = axes[r_idx, c_idx]
            pred_np = gt_np if cfg == "GT" else run_img(models[lbl], low_np, device)

            # Compose full image with zoomed crop inset at bottom-right
            h, w, _ = pred_np.shape
            zx0 = min(zx, max(0, w - zw))
            zy0 = min(zy, max(0, h - zh))
            crop = pred_np[zy0:zy0 + zh, zx0:zx0 + zw]
            disp = pred_np.copy()
            ax.imshow(disp)
            rect = patches.Rectangle((zx0, zy0), zw, zh, linewidth=1.3, edgecolor="#ef4444", facecolor="none")
            ax.add_patch(rect)

            ins = ax.inset_axes([0.52, 0.02, 0.46, 0.46])
            ins.imshow(crop)
            ins.set_xticks([])
            ins.set_yticks([])
            for spine in ins.spines.values():
                spine.set_edgecolor("#ef4444")
                spine.set_linewidth(1.2)

            if cfg == "GT":
                title = f"{lbl}\n(Reference)"
            else:
                p = compare_psnr(gt_np, pred_np, data_range=1.0)
                s = compare_ssim(gt_np, pred_np, data_range=1.0, channel_axis=2)
                title = f"{lbl}\n{p:.2f} dB / {s:.3f}" if r_idx == 0 else f"{p:.2f} dB / {s:.3f}"
            ax.set_title(title, fontsize=9, fontweight="bold" if "L_RST" in lbl else "normal")
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(sname, fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(ROOT, "Results", "day8_qualitative_sota.png")
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

