"""Phase 3 Pareto Plots: PSNR vs Params (M) and PSNR vs GMACs (600x400).

Combines our measured variants (from results/) with published reference baselines
(Retinexformer, SNR-Net, Restormer, MIRNet, Zero-DCE, RetinexNet, EnlightenGAN).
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


PUBLISHED_BASELINES = [
    {"name": "Zero-DCE (CVPR'20)", "params_m": 0.079, "gmacs": 19.0, "psnr": 14.86, "source": "paper"},
    {"name": "RetinexNet (BMVC'18)", "params_m": 0.84, "gmacs": 136.0, "psnr": 16.77, "source": "paper"},
    {"name": "EnlightenGAN (TIP'21)", "params_m": 8.64, "gmacs": 61.0, "psnr": 17.48, "source": "paper"},
    {"name": "MIRNet (ECCV'20, paper)", "params_m": 31.79, "gmacs": 785.0, "psnr": 24.14, "source": "paper"},
    {"name": "SNR-Net (CVPR'22, paper)", "params_m": 4.01, "gmacs": 26.35, "psnr": 24.61, "source": "paper"},
    {"name": "Retinexformer (ICCV'23, paper)", "params_m": 1.61, "gmacs": 15.57, "psnr": 25.16, "source": "paper"},
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours_json", default="results/phase3_pareto_points.json")
    parser.add_argument("--out_png", default="results/phase3_pareto.png")
    args = parser.parse_args()

    ours_path = os.path.join(ROOT, args.ours_json)
    ours = []
    if os.path.isfile(ours_path):
        with open(ours_path, "r", encoding="utf-8") as f:
            ours = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    pub_offsets = {
        "Zero-DCE (CVPR'20)": (5, -2),
        "RetinexNet (BMVC'18)": (5, -2),
        "EnlightenGAN (TIP'21)": (-6, 5),
        "MIRNet (ECCV'20, paper)": (6, 4),
        "SNR-Net (CVPR'22, paper)": (-4, -12),
        "Retinexformer (ICCV'23, paper)": (5, 3),
    }
    ours_offsets = {
        "Config A (0.07M)": (5, 4),
        "L_RST 256 (2.89M)": (7, 2),
        "L_MIR 256 (5.48M)": (0, -14),
        "Clean B (32.21M)": (8, -8),
        "Clean D (32.55M)": (8, 5),
    }

    for ax, x_key, x_label, xlim in [
        (axes[0], "params_m", "Parameters (Millions, log scale)", (0.04, 260.0)),
        (axes[1], "gmacs", "GMACs @ 600x400 (log scale)", (7.0, 14000.0)),
    ]:
        for b in PUBLISHED_BASELINES:
            ax.scatter(b[x_key], b["psnr"], marker="s", s=70, color="#64748b", alpha=0.85)
            ox, oy = pub_offsets.get(b["name"], (5, 4))
            ha = "right" if (b["name"] in ("EnlightenGAN (TIP'21)", "SNR-Net (CVPR'22, paper)") and x_key == "params_m") else "left"
            ax.annotate(b["name"], (b[x_key], b["psnr"]), xytext=(ox, oy), textcoords="offset points", fontsize=7.8, ha=ha)

        for o in ours:
            ax.scatter(o[x_key], o["psnr"], marker="*", s=160, color="#dc2626", zorder=5)
            ox, oy = ours_offsets.get(o["name"], (6, -4))
            ha_o = "center" if "L_MIR" in o["name"] else "left"
            ax.annotate(
                o["name"],
                (o[x_key], o["psnr"]),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=8.1,
                fontweight="bold",
                color="#991b1b",
                ha=ha_o,
            )

        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(13.6, 26.8)
        ax.set_xlabel(x_label)
        ax.set_ylabel("LOL eval15 PSNR (dB) ↑")
        ax.grid(True, which="both", alpha=0.3)

    axes[0].set_title("Accuracy vs Parameters (Pareto Tradeoff)")
    axes[1].set_title("Accuracy vs Compute (GMACs)")
    plt.tight_layout()
    out_p = os.path.join(ROOT, args.out_png)
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    plt.savefig(out_p, dpi=150)
    plt.close(fig)
    print(f"Saved Pareto plot to {out_p}")


if __name__ == "__main__":
    main()

