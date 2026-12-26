"""Diagnostic batch:
  1. Check fusion-gate W_s saturation (% < 0.02, % > 0.98, % > 0.95, entropy) on val35
     comparing baseline Clean_D_130ep vs Collapse-Fix p2_full_srgb_40ep vs L_RST_Full600.
  2. Evaluate ALL LOL-v1-trained checkpoints + official Retinexformer on strict-14 (zero input+GT overlap).
"""
import json, os, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips, numpy as np, torch
from evaluate_unified import apply_gt_mean, build_datasets, compute_metrics, load_model_from_spec, load_rgb_np

def check_gate_sat(cfg, ckpt, pairs, dev, use_ema=False):
    m = load_model_from_spec(cfg, ckpt, dev, use_ema=use_ema)
    ws_list, ls_list, ent_list = [], [], []
    with torch.no_grad():
        for lp_p, _ in pairs:
            inp = load_rgb_np(lp_p)
            x = torch.from_numpy(inp.transpose(2,0,1)).unsqueeze(0).to(dev)
            out = m(x, return_dict=True)
            fw = out.get("fusion_weights")
            if isinstance(fw, dict) and fw.get("spatial_weights") is not None:
                w = fw["spatial_weights"].float().clamp(1e-6, 1.0)
                ws_list.append(w.cpu().numpy())
                h = -(w * torch.log(w)).sum(dim=1).mean().item()
                ent_list.append(h)
            if "illumination_map" in out and out["illumination_map"] is not None:
                ls_list.append(out["illumination_map"].float().cpu().numpy())
    del m; torch.cuda.empty_cache()
    res = {}
    if ws_list:
        wa = np.concatenate([x.reshape(3, -1) for x in ws_list], axis=1)
        wmax = wa.max(axis=0)
        res["ws_std_per_branch"] = [round(float(wa[i].std()), 4) for i in range(3)]
        res["ws_mean_per_branch"] = [round(float(wa[i].mean()), 4) for i in range(3)]
        res["pct_lt_002"] = round(100.0 * float((wa < 0.02).mean()), 2)
        res["pct_gt_098"] = round(100.0 * float((wa > 0.98).mean()), 2)
        res["pct_max_gt_095"] = round(100.0 * float((wmax > 0.95).mean()), 2)
        res["pct_max_gt_099"] = round(100.0 * float((wmax > 0.99).mean()), 2)
        res["mean_pixel_entropy"] = round(float(np.mean(ent_list)), 4)
        res["max_possible_entropy"] = round(float(np.log(3.0)), 4)
    if ls_list:
        la = np.concatenate([x.ravel() for x in ls_list])
        res["L_mean"] = round(float(la.mean()), 4)
        res["L_std"] = round(float(la.std()), 4)
        res["L_p05_p95"] = [round(float(np.percentile(la, 5)), 4), round(float(np.percentile(la, 95)), 4)]
    return res

def eval_strict14(cfg, ckpt, pairs, lp, dev, use_ema=False):
    m = load_model_from_spec(cfg, ckpt, dev, use_ema=use_ema)
    sr, gr = [], []
    with torch.no_grad():
        for lp_p, hp_p in pairs:
            inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
            x = torch.from_numpy(inp.transpose(2,0,1)).unsqueeze(0).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
                p = m(x).float().clamp(0,1).squeeze(0).cpu().numpy().transpose(1,2,0)
            sr.append(compute_metrics(p, gt, lp, dev))
            gr.append(compute_metrics(apply_gt_mean(p, gt), gt, lp, dev))
    del m; torch.cuda.empty_cache()
    agg = lambda rows: {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    return {"standard": agg(sr), "gt_mean": agg(gr)}

def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    v35, s14 = ds["val35"], ds["lolv2_real_strict_dedup"]
    print(f"Loaded val35={len(v35)}, strict14={len(s14)}", flush=True)

    print("\n=== GATE SATURATION AUDIT (val35) ===", flush=True)
    sat = {}
    for tag, cfg, ck, ema in [
        ("Clean_D_130ep_prefix", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth", False),
        ("CF_Full_40ep_sRGB", "D", "experiments/p2_full_srgb_40ep/checkpoints/best_model.pth", False),
        ("L_MIR_120ep_EMA", "L_MIR", "experiments/p3_lmir_s2_256/checkpoints/best_ema_model.pth", True),
        ("L_RST_Full600_Soup", "L_RST", "experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/lrst_full600_soup_ema.pth", True),
    ]:
        if os.path.isfile(ck):
            sat[tag] = check_gate_sat(cfg, ck, v35, dev, use_ema=ema)
            print(f"[{tag:22s}] {sat[tag]}", flush=True)
        else:
            print(f"[{tag:22s}] MISSING {ck}", flush=True)

    print("\n=== STRICT-14 UNIFIED COMPARISON (1-pass, zero input+GT overlap) ===", flush=True)
    s14_res = {}
    specs = [
        ("Clean_B_130ep", "B", "experiments/clean_B_130ep/checkpoints/best_model.pth", False),
        ("Clean_D_130ep", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth", False),
        ("Config_E_40ep_s42", "E", "experiments/p2_configE_40ep/checkpoints/best_model.pth", False),
        ("L_MIR_120ep_EMA", "L_MIR", "experiments/p3_lmir_s2_256/checkpoints/best_ema_model.pth", True),
        ("L_MIR_Kaggle384_EMA", "L_MIR", "experiments/kaggle_outputs_day2/sip1/experiments/kaggle_lmir_day2_384/checkpoints/best_ema_model.pth", True),
        ("L_RST_Full600_Ep15_Raw", "L_RST", "experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/best_model.pth", False),
        ("L_RST_Full600_Soup", "L_RST", "experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/lrst_full600_soup_ema.pth", True),
    ]
    for tag, cfg, ck, ema in specs:
        if os.path.isfile(ck):
            r = eval_strict14(cfg, ck, s14, lp, dev, use_ema=ema)
            s14_res[tag] = r
            s, g = r["standard"], r["gt_mean"]
            print(f"[{tag:24s}] std={s['psnr']:.2f}/{s['ssim']:.4f}/{s['lpips']:.4f}/dE={s['de76']:.2f} | GT={g['psnr']:.2f}/{g['ssim']:.4f}", flush=True)
        else:
            print(f"[{tag:24s}] MISSING {ck}", flush=True)

    # Also test 15ep Config E if p2_configE_40ep was 40ep (check exact dir)
    if os.path.isfile("experiments/p1_ablation_e_s42/checkpoints/best_model.pth"):
        r = eval_strict14("E", "experiments/p1_ablation_e_s42/checkpoints/best_model.pth", s14, lp, dev, False)
        s14_res["Config_E_15ep_s42_real"] = r

    out = {"gate_saturation_val35": sat, "strict14_1pass": s14_res}
    with open(os.path.join(ROOT, "Results/reviewer_gate_and_strict14.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved Results/reviewer_gate_and_strict14.json", flush=True)

if __name__ == "__main__":
    main()

