"""Cross-Domain Weight-Space Task Merging (Real LOL-v1 Full600 + Synthetic LOL-v2 Syn384).

Zero extra parameters, zero extra inference cost. Evaluates linear interpolation:
    theta(lam) = (1 - lam) * theta_LOLv1_Full600_Soup + lam * theta_LOLv2_Syn384_EMA
across eval15 (15), lolv2_real_strict_dedup (14), and lolv2_syn (100), then runs
8x D4 TTA on fixed balanced operating points (lam=0.10, lam=0.15) and saves a
publication Pareto curve figure.
"""

from __future__ import annotations

import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_unified import (
    apply_gt_mean,
    build_datasets,
    compute_metrics,
    load_model_from_spec,
    load_rgb_np,
)


def merge_sd(sd_a: dict, sd_b: dict, lam: float) -> dict:
    return {
        k: ((1.0 - lam) * sd_a[k].float() + lam * sd_b[k].float()).to(sd_a[k].dtype)
        if torch.is_floating_point(sd_a[k]) else sd_a[k]
        for k in sd_a
    }


def forward_1pass(model, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        return model(x).float().clamp(0.0, 1.0)


def forward_8tta(model, x: torch.Tensor) -> torch.Tensor:
    preds = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        for flip in (False, True):
            xf = torch.flip(x, dims=[3]) if flip else x
            for r in range(4):
                xr = torch.rot90(xf, k=r, dims=[2, 3]) if r else xf
                out = model(xr).float().clamp(0.0, 1.0)
                if r:
                    out = torch.rot90(out, k=(4 - r) % 4, dims=[2, 3])
                if flip:
                    out = torch.flip(out, dims=[3])
                preds.append(out)
    return torch.stack(preds, dim=0).mean(dim=0)


def eval_split(model, pairs, lpips_fn, device, tta8: bool = False):
    sr, gr = [], []
    fn = forward_8tta if tta8 else forward_1pass
    with torch.no_grad():
        for lp, hp in pairs:
            inp, gt = load_rgb_np(lp), load_rgb_np(hp)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(device)
            p = fn(model, x).squeeze(0).cpu().numpy().transpose(1, 2, 0)
            sr.append(compute_metrics(p, gt, lpips_fn, device))
            gr.append(compute_metrics(apply_gt_mean(p, gt), gt, lpips_fn, device))
    def agg(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return {"standard": agg(sr), "gt_mean": agg(gr)}


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)

    m_lol = load_model_from_spec("L_RST", "experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/lrst_full600_soup_ema.pth", dev, use_ema=True)
    m_syn = load_model_from_spec("L_RST", "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_ema_model.pth", dev, use_ema=True)
    sd_lol = {k: v.cpu().clone() for k, v in m_lol.state_dict().items()}
    sd_syn = {k: v.cpu().clone() for k, v in m_syn.state_dict().items()}
    del m_syn
    work = copy.deepcopy(m_lol).to(dev).eval()
    del m_lol

    lambdas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 1.0]
    sweep = {}
    print("=== 1-Pass Cross-Domain Weight Merge Sweep ===", flush=True)
    for lam in lambdas:
        work.load_state_dict({k: v.to(dev) for k, v in merge_sd(sd_lol, sd_syn, lam).items()})
        r_e15 = eval_split(work, ds["eval15"], lp, dev, tta8=False)
        r_v2s = eval_split(work, ds["lolv2_real_strict_dedup"], lp, dev, tta8=False)
        r_syn = eval_split(work, ds["lolv2_syn"][:25], lp, dev, tta8=False)  # fast curve preview; full 100 below
        sweep[f"{lam:.2f}"] = {"eval15": r_e15, "strict14": r_v2s, "syn25": r_syn}
        print(
            f"lam={lam:.2f} | e15 std={r_e15['standard']['psnr']:.2f}/{r_e15['standard']['ssim']:.4f}/{r_e15['standard']['lpips']:.4f} "
            f"GT={r_e15['gt_mean']['psnr']:.2f} dE={r_e15['standard']['de76']:.2f} | "
            f"strict14={r_v2s['standard']['psnr']:.2f}/GT={r_v2s['gt_mean']['psnr']:.2f}/L={r_v2s['standard']['lpips']:.4f} | "
            f"syn25={r_syn['standard']['psnr']:.2f}/S={r_syn['standard']['ssim']:.3f}",
            flush=True,
        )

    print("\n=== 8x D4 TTA on Fixed Operating Points (lam=0.10, lam=0.15) ===", flush=True)
    tta_res = {}
    for lam in (0.10, 0.15):
        merged_sd = merge_sd(sd_lol, sd_syn, lam)
        work.load_state_dict({k: v.to(dev) for k, v in merged_sd.items()})
        r_e15 = eval_split(work, ds["eval15"], lp, dev, tta8=True)
        r_v2s = eval_split(work, ds["lolv2_real_strict_dedup"], lp, dev, tta8=True)
        r_syn = eval_split(work, ds["lolv2_syn"], lp, dev, tta8=True)
        tta_res[f"{lam:.2f}"] = {"eval15": r_e15, "strict14": r_v2s, "lolv2_syn": r_syn}
        for sp, r in (("eval15", r_e15), ("strict14", r_v2s), ("lolv2_syn", r_syn)):
            s, g = r["standard"], r["gt_mean"]
            print(
                f"[lam={lam:.2f} 8TTA | {sp:9s}] std={s['psnr']:.3f}/{s['ssim']:.4f}/{s['lpips']:.4f}/dE={s['de76']:.2f} "
                f"| GT={g['psnr']:.3f}/{g['ssim']:.4f}/{g['lpips']:.4f}/dE={g['de76']:.2f}",
                flush=True,
            )
        if lam == 0.10:
            torch.save(
                {"model_state_dict": merged_sd, "ema_state_dict": merged_sd, "meta": {"lam": lam, "src_a": "Full600_Soup", "src_b": "Syn384_Ep80_EMA"}},
                os.path.join(ROOT, "experiments/lrst_crossdom_090_010_ema.pth"),
            )

    out = {"sweep_1pass": sweep, "tta8_operating_points": tta_res}
    with open(os.path.join(ROOT, "Results/cross_domain_merge.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Save crisp 2-panel Pareto figure
    ls = [float(k) for k in sweep]
    e_gt = [sweep[k]["eval15"]["gt_mean"]["psnr"] for k in sweep]
    e_lp = [sweep[k]["eval15"]["standard"]["lpips"] for k in sweep]
    e_ss = [sweep[k]["eval15"]["standard"]["ssim"] for k in sweep]
    sy_p = [sweep[k]["syn25"]["standard"]["psnr"] for k in sweep]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=180)
    ax1 = axes[0]
    ax1.plot(ls, e_gt, "o-", color="#0f766e", lw=2, label="eval15 GT-Mean PSNR (dB)")
    ax1.set_xlabel("Synthetic Merge Weight λ  (θ = (1-λ)θ_LOLv1 + λθ_Syn)")
    ax1.set_ylabel("eval15 GT-Mean PSNR (dB) ↑", color="#0f766e")
    ax1.grid(alpha=0.3)
    ax1b = ax1.twinx()
    ax1b.plot(ls, e_lp, "s--", color="#dc2626", lw=2, label="eval15 LPIPS ↓")
    ax1b.set_ylabel("eval15 LPIPS ↓", color="#dc2626")
    ax1.set_title("Cross-Domain Merge: Real-Sensor Restoration")

    ax2 = axes[1]
    ax2.plot(ls, e_ss, "o-", color="#2563eb", lw=2, label="eval15 SSIM ↑")
    ax2.set_xlabel("Synthetic Merge Weight λ")
    ax2.set_ylabel("eval15 SSIM ↑", color="#2563eb")
    ax2.grid(alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.plot(ls, sy_p, "^--", color="#7c3aed", lw=2, label="LOL-v2 Syn (25) PSNR ↑")
    ax2b.set_ylabel("LOL-v2 Syn PSNR (dB) ↑", color="#7c3aed")
    ax2.set_title("Zero-Cost Multi-Domain Pareto Trade-off")

    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "Results/cross_domain_merge_pareto.png"))
    print("Saved Results/cross_domain_merge.json and cross_domain_merge_pareto.png", flush=True)


if __name__ == "__main__":
    main()

