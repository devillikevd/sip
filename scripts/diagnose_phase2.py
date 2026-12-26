"""Phase 2 Diagnostics: Measure and plot illumination map L variance/range
and AFF spatial gate weight distributions before vs after Phase 2 on val35.
"""

import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from dataset import _list_image_files
from models.hybrid_mirnet import build_ablation_model


def load_model(cfg: str, ckpt_rel: str, device: torch.device, **kwargs):
    m = build_ablation_model(cfg, **kwargs).to(device).eval()
    ck = torch.load(os.path.join(ROOT, ckpt_rel), map_location=device, weights_only=False)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    m.load_state_dict(sd)
    return m


@torch.no_grad()
def inspect_model_on_val35(model, device: torch.device) -> dict:
    low_files = _list_image_files(os.path.join(ROOT, "data/LOL_split/val/low"))
    l_means, l_stds, l_ranges = [], [], []
    w_means = []
    w_stds = []
    sample_l_vals = []
    sample_w_vals = []

    for i, lp in enumerate(low_files):
        with Image.open(lp) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
        out = model(x, return_dict=True)
        l_map = out["illumination_map"].squeeze().float().cpu().numpy()
        w_s = out["fusion_weights"]["spatial_weights"].squeeze(0).float().cpu().numpy()  # (3, H, W)

        l_means.append(float(l_map.mean()))
        l_stds.append(float(l_map.std()))
        l_ranges.append(float(np.percentile(l_map, 95) - np.percentile(l_map, 5)))
        w_means.append(w_s.mean(axis=(1, 2)).tolist())
        w_stds.append(w_s.std(axis=(1, 2)).tolist())

        if i < 5:
            sample_l_vals.append(l_map.ravel()[::16])
            sample_w_vals.append(w_s.reshape(3, -1)[:, ::16])

    w_means_arr = np.array(w_means)
    w_stds_arr = np.array(w_stds)
    return {
        "L_mean": float(np.mean(l_means)),
        "L_spatial_std": float(np.mean(l_stds)),
        "L_p95_p5_range": float(np.mean(l_ranges)),
        "W_s_branch_mean": w_means_arr.mean(axis=0).tolist(),
        "W_s_branch_spatial_std": w_stds_arr.mean(axis=0).tolist(),
        "sample_L": np.concatenate(sample_l_vals),
        "sample_W": np.concatenate(sample_w_vals, axis=1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before_ckpt", default="experiments/p1_ablation_a_s42/checkpoints/best_model.pth")
    parser.add_argument("--after_ckpt", default="experiments/p2_full_srgb_40ep/checkpoints/best_model.pth")
    parser.add_argument("--after_cs", default="srgb")
    parser.add_argument("--out_prefix", default="results/phase2_diagnostics")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_before = load_model("D", args.before_ckpt, device)
    res_before = inspect_model_on_val35(m_before, device)
    del m_before

    m_after = load_model(
        "D",
        args.after_ckpt,
        device,
        use_illum_attn=True,
        use_snr_prior=True,
        color_space=args.after_cs,
    )
    res_after = inspect_model_on_val35(m_after, device)
    del m_after

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(res_before["sample_L"], bins=40, alpha=0.55, density=True, label=f"Before (std={res_before['L_spatial_std']:.4f})")
    axes[0].hist(res_after["sample_L"], bins=40, alpha=0.55, density=True, label=f"After (std={res_after['L_spatial_std']:.4f})")
    axes[0].set_title("Illumination Map L(x) Distribution (val35)")
    axes[0].set_xlabel("L(x)")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    branches = ["Orig", "MIRNet", "Illum"]
    x_pos = np.arange(3)
    width = 0.35
    axes[1].bar(
        x_pos - width / 2,
        res_before["W_s_branch_mean"],
        yerr=res_before["W_s_branch_spatial_std"],
        width=width,
        capsize=4,
        label="Before CF",
        alpha=0.8,
    )
    axes[1].bar(
        x_pos + width / 2,
        res_after["W_s_branch_mean"],
        yerr=res_after["W_s_branch_spatial_std"],
        width=width,
        capsize=4,
        label="After CF",
        alpha=0.8,
    )
    axes[1].axhline(1.0 / 3.0, color="gray", linestyle="--", linewidth=1, label="Uniform (0.333)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(branches)
    axes[1].set_title("AFF Spatial Gate Weights (Mean ± Spatial Std)")
    axes[1].set_ylabel("Gate Weight")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(ROOT, f"{args.out_prefix}.png")
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {
        "before": {k: v for k, v in res_before.items() if not k.startswith("sample_")},
        "after": {k: v for k, v in res_after.items() if not k.startswith("sample_")},
    }
    json_path = os.path.join(ROOT, f"{args.out_prefix}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Saved: {fig_path}, {json_path}")


if __name__ == "__main__":
    main()

