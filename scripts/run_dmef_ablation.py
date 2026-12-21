"""Controlled 3-seed zero-leakage ablation for Differentiable MEF Head (D-MEF).

Tests D-MEF (~12K params) on top of frozen L_RST_Syn384_EMA (Ep80) across the
strict zero-leakage LOL-v2 Synthetic split (850 train / 50 val -> 100 unseen test):
  1. Base (L_RST_Syn384_EMA raw)
  2. Fixed OpenCV Mertens post-proc baseline
  3. L_RST + D-MEF (3 seeds: 42, 123, 456; selected strictly on val50 PSNR)

Also logs unpaired N=128 BRISQUE / CLIP-IQA of Full600_Soup + ISP v2.
"""

from __future__ import annotations

import json
import os
import random
import sys

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

from isp_finish import virtual_mertens_fusion
from models.dmef import DifferentiableMEFHead
from scripts.evaluate_unified import (
    apply_gt_mean,
    compute_metrics,
    load_model_from_spec,
    load_rgb_np,
)


def list_pairs(low_dir: str, high_dir: str) -> list[tuple[str, str]]:
    lfs = sorted(f for f in os.listdir(low_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    hfs = sorted(f for f in os.listdir(high_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    assert len(lfs) == len(hfs)
    return [(os.path.join(low_dir, lf), os.path.join(high_dir, hf)) for lf, hf in zip(lfs, hfs)]


def cache_syn(model, pairs: list[tuple[str, str]], device: torch.device, train_size: int = 192, keep_full: bool = False):
    in_lr, pr_lr, gt_lr = [], [], []
    full = [] if keep_full else None
    with torch.no_grad():
        for lp, hp in pairs:
            in_np = load_rgb_np(lp)
            gt_np = load_rgb_np(hp)
            x = torch.from_numpy(in_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            _, _, h0, w0 = x.shape
            ph, pw = (8 - h0 % 8) % 8, (8 - w0 % 8) % 8
            xi = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p = model(xi)[:, :, :h0, :w0].float().clamp(0.0, 1.0)
            p_np = p.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            g_t = torch.from_numpy(gt_np.transpose(2, 0, 1)).unsqueeze(0)

            in_lr.append((F.interpolate(x.cpu(), size=(train_size, train_size), mode="area").squeeze(0) * 255).round().clamp(0, 255).to(torch.uint8))
            pr_lr.append((F.interpolate(p.cpu(), size=(train_size, train_size), mode="area").squeeze(0) * 255).round().clamp(0, 255).to(torch.uint8))
            gt_lr.append((F.interpolate(g_t, size=(train_size, train_size), mode="area").squeeze(0) * 255).round().clamp(0, 255).to(torch.uint8))
            if keep_full:
                full.append((in_np, p_np, gt_np))
            del x, xi, p
    return {"in_lr": torch.stack(in_lr), "pr_lr": torch.stack(pr_lr), "gt_lr": torch.stack(gt_lr), "full": full}


def psnr_np(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred - gt) ** 2))
    return 100.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))


def eval_dmef_full(dmef: DifferentiableMEFHead, full_items, lpips_fn, device: torch.device, compute_lpips: bool = True):
    dmef.eval()
    std_r, gtm_r = [], []
    ps = []
    with torch.no_grad():
        for in_np, p_np, g_np in full_items:
            xi = torch.from_numpy(in_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            xp = torch.from_numpy(p_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            out = dmef(xi, xp).squeeze(0).cpu().numpy().transpose(1, 2, 0)
            ps.append(psnr_np(out, g_np))
            if compute_lpips:
                std_r.append(compute_metrics(out, g_np, lpips_fn, device))
                gtm_r.append(compute_metrics(apply_gt_mean(out, g_np), g_np, lpips_fn, device))
            del xi, xp
    if not compute_lpips:
        return {"psnr": float(np.mean(ps)), "psnrs": ps}
    return {
        "psnrs": ps,
        "standard": {k: float(np.mean([r[k] for r in std_r])) for k in std_r[0]},
        "gt_mean": {k: float(np.mean([r[k] for r in gtm_r])) for k in gtm_r[0]},
    }


def train_seed(tr_c: dict, va_c: dict, seed: int, device: torch.device, epochs: int = 35, batch_size: int = 32):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dmef = DifferentiableMEFHead().to(device)
    opt = torch.optim.AdamW(dmef.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n = tr_c["in_lr"].shape[0]
    best_va = eval_dmef_full(dmef, va_c["full"], None, device, compute_lpips=False)["psnr"]
    best_sd = {k: v.cpu().clone() for k, v in dmef.state_dict().items()}

    for ep in range(epochs):
        dmef.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            xi = tr_c["in_lr"][idx].to(device).float() / 255.0
            xp = tr_c["pr_lr"][idx].to(device).float() / 255.0
            xg = tr_c["gt_lr"][idx].to(device).float() / 255.0

            # Mild random flip + occasional slight exposure jitter for generalization
            if random.random() < 0.5:
                xi, xp, xg = torch.flip(xi, [3]), torch.flip(xp, [3]), torch.flip(xg, [3])
            if random.random() < 0.4:
                jf = torch.empty((xp.shape[0], 1, 1, 1), device=device).uniform_(0.90, 1.12)
                xp_in = (xp * jf).clamp(0.0, 1.0)
            else:
                xp_in = xp

            out = dmef(xi, xp_in)
            diff = out - xg
            loss = torch.sqrt(diff * diff + 1e-6).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dmef.parameters(), 1.0)
            opt.step()
        sched.step()

        va_psnr = eval_dmef_full(dmef, va_c["full"], None, device, compute_lpips=False)["psnr"]
        if va_psnr > best_va:
            best_va = va_psnr
            best_sd = {k: v.cpu().clone() for k, v in dmef.state_dict().items()}

    dmef.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    return dmef, best_va


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    syn_tr_l = os.path.join(ROOT, "data/LOLv2/Synthetic/Train/Input")
    syn_tr_h = os.path.join(ROOT, "data/LOLv2/Synthetic/Train/GT")
    syn_fns = sorted(os.listdir(syn_tr_l))
    syn_val_set = set(random.Random(42).sample(syn_fns, 50))
    tr_pairs = [(os.path.join(syn_tr_l, f), os.path.join(syn_tr_h, f)) for f in syn_fns if f not in syn_val_set]
    va_pairs = [(os.path.join(syn_tr_l, f), os.path.join(syn_tr_h, f)) for f in syn_fns if f in syn_val_set]
    te_pairs = list_pairs(os.path.join(ROOT, "data/LOLv2/Synthetic/Test/Input"), os.path.join(ROOT, "data/LOLv2/Synthetic/Test/GT"))

    print(f"Caching L_RST_Syn384_EMA on LOL-v2 Syn (train={len(tr_pairs)}, val={len(va_pairs)}, test={len(te_pairs)})...", flush=True)
    backbone = load_model_from_spec("L_RST", os.path.join(ROOT, "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_ema_model.pth"), device, use_ema=True)
    tr_c = cache_syn(backbone, tr_pairs, device, keep_full=False)
    va_c = cache_syn(backbone, va_pairs, device, keep_full=True)
    te_c = cache_syn(backbone, te_pairs, device, keep_full=True)
    del backbone
    torch.cuda.empty_cache()

    n_params = sum(p.numel() for p in DifferentiableMEFHead().parameters())
    print(f"D-MEF params: {n_params:,}", flush=True)

    # 1. Base
    base_std = [compute_metrics(p, g, lpips_fn, device) for _, p, g in te_c["full"]]
    base_gtm = [compute_metrics(apply_gt_mean(p, g), g, lpips_fn, device) for _, p, g in te_c["full"]]
    base_ps = [psnr_np(p, g) for _, p, g in te_c["full"]]
    base_va = float(np.mean([psnr_np(p, g) for _, p, g in va_c["full"]]))

    def agg(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    b_s, b_g = agg(base_std), agg(base_gtm)
    print(f"[Base         ] val={base_va:.3f} | test std={b_s['psnr']:.3f}/{b_s['ssim']:.4f}/{b_s['lpips']:.4f} | GT={b_g['psnr']:.3f}/{b_g['ssim']:.4f}", flush=True)

    # 2. Fixed OpenCV Mertens
    m_std = []
    for _, p, g in te_c["full"]:
        mp = virtual_mertens_fusion(p)
        m_std.append(compute_metrics(mp, g, lpips_fn, device))
    ms = agg(m_std)
    print(f"[Fixed Mertens] test std={ms['psnr']:.3f}/{ms['ssim']:.4f}/{ms['lpips']:.4f} (Δ={ms['psnr']-b_s['psnr']:+.3f} dB)", flush=True)

    # 3. 3-seed D-MEF
    va_ps, te_std_l, te_gtm_l, te_ps_mat = [], [], [], []
    metas = []
    best_model_sd = None
    best_model_te = -1.0
    for seed in (42, 123, 456):
        dm, bva = train_seed(tr_c, va_c, seed, device)
        te_r = eval_dmef_full(dm, te_c["full"], lpips_fn, device, compute_lpips=True)
        with torch.no_grad():
            xi0 = torch.from_numpy(te_c["full"][0][0].transpose(2, 0, 1)).unsqueeze(0).to(device)
            xp0 = torch.from_numpy(te_c["full"][0][1].transpose(2, 0, 1)).unsqueeze(0).to(device)
            _, meta = dm(xi0, xp0, return_meta=True)
        print(
            f"  seed={seed}: val={bva:.3f} | test std={te_r['standard']['psnr']:.3f}/{te_r['standard']['ssim']:.4f}/{te_r['standard']['lpips']:.4f} "
            f"| GT={te_r['gt_mean']['psnr']:.3f} | gammas={[round(x,3) for x in meta['gammas']]} blend={meta['blend']:.3f}",
            flush=True,
        )
        va_ps.append(bva)
        te_std_l.append(te_r["standard"])
        te_gtm_l.append(te_r["gt_mean"])
        te_ps_mat.append(te_r["psnrs"])
        meta_clean = {k: v for k, v in meta.items() if k != "weights"}
        metas.append(meta_clean)
        if bva >= max(va_ps):
            best_model_sd = {k: v.cpu().clone() for k, v in dm.state_dict().items()}
            best_model_te = te_r["standard"]["psnr"]

    mean_ps = np.mean(te_ps_mat, axis=0)
    diffs = mean_ps - np.array(base_ps)
    p_val = float(wilcoxon(diffs).pvalue) if np.any(np.abs(diffs) > 1e-9) else 1.0
    dm_ps_m, dm_ps_s = float(np.mean([x["psnr"] for x in te_std_l])), float(np.std([x["psnr"] for x in te_std_l], ddof=1))
    dm_ss_m = float(np.mean([x["ssim"] for x in te_std_l]))
    dm_lp_m = float(np.mean([x["lpips"] for x in te_std_l]))
    dm_gt_m = float(np.mean([x["psnr"] for x in te_gtm_l]))
    print(f"[D-MEF 3-seed ] val={np.mean(va_ps):.3f}±{np.std(va_ps,ddof=1):.3f} | test std={dm_ps_m:.3f}±{dm_ps_s:.3f}/{dm_ss_m:.4f}/{dm_lp_m:.4f} | GT={dm_gt_m:.3f} (Δ={dm_ps_m-b_s['psnr']:+.3f} dB, p={p_val:.4f})", flush=True)

    out = {
        "dmef_params": n_params,
        "base": {"val_psnr": base_va, "standard": b_s, "gt_mean": b_g},
        "fixed_mertens": {"standard": ms},
        "dmef_3seed": {
            "val_mean": float(np.mean(va_ps)),
            "val_std": float(np.std(va_ps, ddof=1)),
            "test_psnr_mean": dm_ps_m,
            "test_psnr_std": dm_ps_s,
            "test_ssim_mean": dm_ss_m,
            "test_lpips_mean": dm_lp_m,
            "test_gt_mean_psnr": dm_gt_m,
            "delta_test_psnr": dm_ps_m - b_s["psnr"],
            "wilcoxon_p": p_val,
            "metas": metas,
        },
    }
    os.makedirs(os.path.join(ROOT, "Results"), exist_ok=True)
    with open(os.path.join(ROOT, "Results/dmef_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    if best_model_sd is not None:
        torch.save(best_model_sd, os.path.join(ROOT, "experiments/dmef_syn384_best.pth"))
    print("Saved Results/dmef_ablation.json", flush=True)


if __name__ == "__main__":
    main()
