"""Matched Inference Protocol Evaluation on LOL-v2 Syn (100) and LOL-v2 Real strict-14 (14).

Compares our models and official Retinexformer checkpoints under IDENTICAL
single-pass (1x), 4x flip TTA, and 8x D4 TTA settings to eliminate TTA-mismatch bias.
"""
import json, os, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips, numpy as np, torch, torch.nn.functional as F
from evaluate_unified import apply_gt_mean, build_datasets, compute_metrics, load_model_from_spec, load_rgb_np
from eval_official_sota import load_retinexformer


def infer_mode(model, x, mode: str, pad_mult: int = 8):
    _, _, h0, w0 = x.shape
    ph = (pad_mult - h0 % pad_mult) % pad_mult
    pw = (pad_mult - w0 % pad_mult) % pad_mult
    def _run(t):
        tp = F.pad(t, (0, pw, 0, ph), mode="reflect") if (ph or pw) else t
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=t.is_cuda):
            y = model(tp)
        if isinstance(y, dict):
            y = y["enhanced"]
        return y[:, :, :h0, :w0].float().clamp(0.0, 1.0)

    if mode == "1x":
        return _run(x)
    if mode == "4x":
        preds = [
            _run(x),
            torch.flip(_run(torch.flip(x, [3])), [3]),
            torch.flip(_run(torch.flip(x, [2])), [2]),
            torch.flip(_run(torch.flip(x, [2, 3])), [2, 3]),
        ]
        return torch.stack(preds, 0).mean(0).clamp(0.0, 1.0)
    if mode == "8x":
        preds = []
        for k in range(4):
            xr = torch.rot90(x, k, [2, 3])
            for flip in (False, True):
                xt = torch.flip(xr, [3]) if flip else xr
                # Pad each rotated orientation separately to handle non-square H != W
                _, _, hr, wr = xt.shape
                phr = (pad_mult - hr % pad_mult) % pad_mult
                pwr = (pad_mult - wr % pad_mult) % pad_mult
                xp = F.pad(xt, (0, pwr, 0, phr), mode="reflect") if (phr or pwr) else xt
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=xt.is_cuda):
                    yp = model(xp)
                if isinstance(yp, dict):
                    yp = yp["enhanced"]
                yt = yp[:, :, :hr, :wr].float().clamp(0.0, 1.0)
                if flip:
                    yt = torch.flip(yt, [3])
                preds.append(torch.rot90(yt, -k, [2, 3]))
        return torch.stack(preds, 0).mean(0).clamp(0.0, 1.0)
    raise ValueError(mode)


def eval_split(model, pairs, lp, dev, modes=("1x", "4x", "8x"), pad_mult=8):
    res = {}
    with torch.inference_mode():
        for mode in modes:
            sr, gr = [], []
            for lp_p, hp_p in pairs:
                inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
                x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
                pred = infer_mode(model, x, mode, pad_mult=pad_mult).squeeze(0).cpu().numpy().transpose(1, 2, 0)
                sr.append(compute_metrics(pred, gt, lp, dev))
                gr.append(compute_metrics(apply_gt_mean(pred, gt), gt, lp, dev))
            agg = lambda rows: {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
            res[mode] = {"standard": agg(sr), "gt_mean": agg(gr)}
    return res


def make_soup(ck_a, ck_b, ema_a, ema_b, dev):
    def _sd(p, use_ema):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if use_ema and isinstance(ck, dict) and "ema_state_dict" in ck:
            return ck["ema_state_dict"]
        if isinstance(ck, dict) and "model_state_dict" in ck:
            return ck["model_state_dict"]
        return ck
    sa, sb = _sd(ck_a, ema_a), _sd(ck_b, ema_b)
    soup = {k: (0.5 * sa[k].float() + 0.5 * sb[k].float()).to(sa[k].dtype) if sa[k].is_floating_point() else sa[k] for k in sa}
    m = load_model_from_spec("L_RST", ck_a, dev, use_ema=ema_a)
    m.load_state_dict(soup, strict=True)
    return m.to(dev).eval()


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    syn = ds["lolv2_syn"]
    s14 = ds["lolv2_real_strict_dedup"]
    print(f"Loaded lolv2_syn={len(syn)}, strict14={len(s14)}", flush=True)

    out = {"lolv2_syn": {}, "strict14": {}}

    ck_raw = "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_model.pth"
    ck_ema = "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_ema_model.pth"

    for name, loader in [
        ("L_RST_Syn384_Ep40_Raw", lambda: load_model_from_spec("L_RST", ck_raw, dev, use_ema=False)),
        ("L_RST_Syn384_Ep80_EMA", lambda: load_model_from_spec("L_RST", ck_ema, dev, use_ema=True)),
        ("L_RST_Syn384_Soup", lambda: make_soup(ck_raw, ck_ema, False, True, dev)),
        ("Retinexformer_LOLv2Syn_Off", lambda: load_retinexformer("LOL_v2_synthetic.pth", dev)),
    ]:
        print(f"[SYN] Evaluating {name} (1x, 4x, 8x)...", flush=True)
        try:
            m = loader()
            out["lolv2_syn"][name] = eval_split(m, syn, lp, dev, modes=("1x", "4x", "8x"), pad_mult=8)
            for md in ("1x", "4x", "8x"):
                s = out["lolv2_syn"][name][md]["standard"]
                g = out["lolv2_syn"][name][md]["gt_mean"]
                print(f"  {md}: std={s['psnr']:.2f}/{s['ssim']:.4f}/{s['lpips']:.4f} | GT={g['psnr']:.2f}/{g['ssim']:.4f}", flush=True)
            del m; torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR {name}: {e}", flush=True)
            out["lolv2_syn"][name] = {"error": str(e)}

    for name, loader in [
        ("L_RST_Full600_Ep15_Raw", lambda: load_model_from_spec("L_RST", "experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/best_model.pth", dev, use_ema=False)),
        ("Retinexformer_LOLv1_Off", lambda: load_retinexformer("LOL_v1.pth", dev)),
        ("Retinexformer_LOLv2Real_Off", lambda: load_retinexformer("LOL_v2_real.pth", dev)),
    ]:
        print(f"[STRICT14] Evaluating {name} (1x, 4x, 8x)...", flush=True)
        try:
            m = loader()
            out["strict14"][name] = eval_split(m, s14, lp, dev, modes=("1x", "4x", "8x"), pad_mult=8)
            for md in ("1x", "4x", "8x"):
                s = out["strict14"][name][md]["standard"]
                print(f"  {md}: std={s['psnr']:.2f}/{s['ssim']:.4f}/{s['lpips']:.4f}", flush=True)
            del m; torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR {name}: {e}", flush=True)
            out["strict14"][name] = {"error": str(e)}

    out_p = os.path.join(ROOT, "Results/matched_tta_comparison.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

