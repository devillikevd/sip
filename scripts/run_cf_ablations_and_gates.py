"""Single-Term Collapse-Fix (CF) Ablation + Exact Gate Saturation Audit.

1. Measures W_s gate saturation (% < 0.02, % > 0.98, % max > 0.95, pixel entropy)
   across Clean_D_130ep_prefix, CF_Full_40ep_sRGB, L_MIR_120ep_EMA, L_RST_Full600_Soup.
2. Trains 5 zero-leakage L_RST arms (20 epochs @ 128x128, LOL_split/train 450 -> val35, seed 42):
     CF_0_Base, CF_1_IsupOnly, CF_2_SNR_AttnOnly, CF_3_GDivOnly, CF_4_Full
   measuring val35 PSNR/SSIM/LPIPS, L_std, W_s_std, and gate saturation for each arm.
"""
import json, os, subprocess, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips, numpy as np, torch
from evaluate_unified import build_datasets, compute_metrics, load_model_from_spec, load_rgb_np

def inspect_model(cfg, ckpt, pairs, lp, dev, use_ema=False):
    m = load_model_from_spec(cfg, ckpt, dev, use_ema=use_ema)
    ws_list, ls_list, ent_list, met = [], [], [], []
    with torch.no_grad():
        for lp_p, hp_p in pairs:
            inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
            x = torch.from_numpy(inp.transpose(2,0,1)).unsqueeze(0).to(dev)
            out = m(x, return_dict=True)
            pred = out["enhanced"].float().clamp(0,1).squeeze(0).cpu().numpy().transpose(1,2,0)
            met.append(compute_metrics(pred, gt, lp, dev))
            fw = out.get("fusion_weights")
            if isinstance(fw, dict) and fw.get("spatial_weights") is not None:
                w = fw["spatial_weights"].float().clamp(1e-6, 1.0)
                ws_list.append(w.cpu().numpy())
                ent_list.append(float(-(w * torch.log(w)).sum(dim=1).mean().item()))
            if out.get("illumination_map") is not None:
                ls_list.append(out["illumination_map"].float().cpu().numpy())
    del m; torch.cuda.empty_cache()
    res = {k: round(float(np.mean([r[k] for r in met])), 4) for k in met[0]}
    if ws_list:
        wa = np.concatenate([x.reshape(3, -1) for x in ws_list], axis=1)
        wmax = wa.max(axis=0)
        res["ws_mean"] = [round(float(wa[i].mean()), 3) for i in range(3)]
        res["ws_std"] = [round(float(wa[i].std()), 4) for i in range(3)]
        res["pct_lt_002"] = round(100.0 * float((wa < 0.02).mean()), 2)
        res["pct_gt_098"] = round(100.0 * float((wa > 0.98).mean()), 2)
        res["pct_max_gt_095"] = round(100.0 * float((wmax > 0.95).mean()), 2)
        res["pct_max_gt_099"] = round(100.0 * float((wmax > 0.99).mean()), 2)
        res["pixel_ent"] = round(float(np.mean(ent_list)), 4)
        res["ent_max"] = round(float(np.log(3.0)), 4)
    if ls_list:
        la = np.concatenate([x.ravel() for x in ls_list])
        res["L_mean"] = round(float(la.mean()), 4)
        res["L_std"] = round(float(la.std()), 4)
        res["L_range_p95_p05"] = round(float(np.percentile(la, 95) - np.percentile(la, 5)), 4)
    return res

def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    v35 = build_datasets(exclude_our485_md5=True)["val35"]

    print("=== 1) GATE SATURATION ON EXISTING CHECKPOINTS (val35) ===", flush=True)
    existing = {}
    for tag, cfg, ck, ema in [
        ("Clean_D_130ep_prefix", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth", False),
        ("CF_Full_40ep_sRGB", "D", "experiments/p2_full_srgb_40ep/checkpoints/best_model.pth", False),
        ("L_MIR_120ep_EMA", "L_MIR", "experiments/p3_lmir_s2_256/checkpoints/best_ema_model.pth", True),
        ("L_RST_Full600_Soup", "L_RST", "experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/lrst_full600_soup_ema.pth", True),
    ]:
        if os.path.isfile(ck):
            existing[tag] = inspect_model(cfg, ck, v35, lp, dev, ema)
            r = existing[tag]
            print(f"[{tag:22s}] P={r['psnr']:.2f} L_std={r.get('L_std')} ws_std={r.get('ws_std')} <0.02={r.get('pct_lt_002')}% >0.98={r.get('pct_gt_098')}% max>0.95={r.get('pct_max_gt_095')}% H={r.get('pixel_ent')}/{r.get('ent_max')}", flush=True)

    print("\n=== 2) 5-ARM SINGLE-TERM COLLAPSE-FIX ABLATION (L_RST, 20ep @ 128, val35, s42) ===", flush=True)
    arms = [
        ("CF_0_Base", []),
        ("CF_1_IsupOnly", ["--illum_sup_weight", "0.5", "--illum_aux_weight", "0.2"]),
        ("CF_2_SNR_AttnOnly", ["--use_snr_prior", "--use_illum_attn"]),
        ("CF_3_GDivOnly", ["--gate_reg_weight", "0.01"]),
        ("CF_4_Full", ["--illum_sup_weight", "0.5", "--illum_aux_weight", "0.2", "--use_snr_prior", "--use_illum_attn", "--gate_reg_weight", "0.01"]),
    ]
    base_dir = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch\cf_ablation"
    os.makedirs(base_dir, exist_ok=True)
    ab_res = {}
    for name, extra in arms:
        od = os.path.join(base_dir, name)
        best_p = os.path.join(od, "checkpoints", "best_model.pth")
        if not os.path.isfile(best_p):
            cmd = [
                sys.executable, "train_hybrid.py",
                "--config", "L_RST",
                "--train_low", "data/LOL_split/train/low", "--train_high", "data/LOL_split/train/high",
                "--val_low", "data/LOL_split/val/low", "--val_high", "data/LOL_split/val/high",
                "--output_dir", od,
                "--epochs", "20", "--batch_size", "4", "--grad_accum", "2", "--patch_size", "128",
                "--lr", "3e-4", "--warmup_epochs", "2", "--amp", "--cache_ram", "--channels_last", "--cudnn_benchmark",
                "--color_space", "srgb", "--val_every", "5", "--val_last_n", "5", "--seed", "42",
            ] + extra
            print(f"Training {name}...", flush=True)
            subprocess.run(cmd, check=True)
        ab_res[name] = inspect_model("L_RST", best_p, v35, lp, dev, False)
        r = ab_res[name]
        print(f"  => [{name:18s}] P={r['psnr']:.2f} S={r['ssim']:.4f} LPIPS={r['lpips']:.4f} | L_std={r['L_std']:.4f} ws_std={r['ws_std']} | <0.02={r['pct_lt_002']}% >0.98={r['pct_gt_098']}% H={r['pixel_ent']:.3f}", flush=True)

    out = {"existing_gate_saturation": existing, "cf_single_term_ablation_lrst_20ep": ab_res}
    with open(os.path.join(ROOT, "Results/cf_ablation_and_saturation.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved Results/cf_ablation_and_saturation.json", flush=True)

if __name__ == "__main__":
    main()

