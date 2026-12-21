"""
Advanced Streamlit Interface — Low-Light Image Enhancement
Using MIRNet and Deep Illumination Curve Fusion

Run:
    streamlit run app.py

Features:
 • Single or Batch image upload (up to 20 images)
 • Config A/B/C/D model selector with descriptions
 • Checkpoint upload or path input
 • Max-side resize slider (for CPU friendliness)
 • Per-image PSNR / SSIM vs optional ground-truth upload
 • Interactive before/after split-slider comparison
 • Illumination map viewer (Config C/D only)
 • Download single PNG or full batch as ZIP
 • GPU / CPU device badge + RTX info
 • Inference time + parameter count metrics
 • Session history table (last N enhancements)
 • Dark-themed custom CSS
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import gc
import io
import time
import base64
import zipfile
import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
import streamlit as st
import streamlit.components.v1 as components
import torch

from models.hybrid_mirnet import CONFIG_DESCRIPTIONS, build_ablation_model


# ──────────────────────────────────────────────────────────
# Advanced Multi-Stage Low-Light Enhancer
# (MSRCR + CLAHE + Shadow Lift + Denoise + Color Restore)
# Works 100% out-of-the-box without any trained checkpoint
# ──────────────────────────────────────────────────────────
def _open_rgb_oriented(src) -> Image.Image:
    """Open 8-bit, 16-bit, RGBA, or EXIF-rotated images safely into clean 8-bit RGB."""
    im = Image.open(src)
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    if im.mode in ("I", "I;16", "I;16L", "I;16B", "I;16N") or im.mode.startswith("I;16"):
        arr = np.asarray(im, dtype=np.float32)
        arr = np.clip((arr / np.float32(65535.0)) * np.float32(255.0), 0.0, 255.0).round().astype(np.uint8)
        return Image.fromarray(arr, mode="L").convert("RGB")
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return im.convert("RGB")


def _luma_f32(arr_f: np.ndarray) -> np.ndarray:
    """Compute Rec.601 float32 luminance without implicit float64 promotion."""
    return (
        np.float32(0.299) * arr_f[:, :, 0]
        + np.float32(0.587) * arr_f[:, :, 1]
        + np.float32(0.114) * arr_f[:, :, 2]
    ).astype(np.float32)


def _guided_filter_f32(
    guide: np.ndarray, src: np.ndarray, radius: int = 15, eps: float = 0.04
) -> np.ndarray:
    """Fast O(N) edge-preserving float32 Guided Filter (zero halo overshoot)."""
    try:
        import cv2
        g = guide.astype(np.float32, copy=False)
        s = src.astype(np.float32, copy=False)
        k = (2 * radius + 1, 2 * radius + 1)
        mean_I = cv2.boxFilter(g, cv2.CV_32F, k)
        mean_p = cv2.boxFilter(s, cv2.CV_32F, k)
        corr_I = cv2.boxFilter(g * g, cv2.CV_32F, k)
        corr_Ip = cv2.boxFilter(g * s, cv2.CV_32F, k)
        var_I = np.maximum(corr_I - mean_I * mean_I, np.float32(0.0)).astype(np.float32)
        cov_Ip = (corr_Ip - mean_I * mean_p).astype(np.float32)
        a = cov_Ip / (var_I + np.float32(eps))
        b = mean_p - a * mean_I
        mean_a = cv2.boxFilter(a, cv2.CV_32F, k)
        mean_b = cv2.boxFilter(b, cv2.CV_32F, k)
        return np.clip(mean_a * g + mean_b, 1e-4, 1.0).astype(np.float32)
    except ImportError:
        from PIL import ImageFilter
        src_pil = Image.fromarray((np.clip(src, 0, 1) * 255).astype(np.uint8))
        return np.array(src_pil.filter(ImageFilter.GaussianBlur(radius=12)), dtype=np.float32) / np.float32(255.0)


def _estimate_noise_mad(lum_f: np.ndarray) -> float:
    """Estimate high-frequency luminance noise floor robustly via Laplacian MAD."""
    try:
        import cv2
        lap = cv2.Laplacian(lum_f.astype(np.float32, copy=False), cv2.CV_32F, ksize=3)
        sigma = float(np.median(np.abs(lap))) / 0.6745 / 2.828
        return float(np.clip(sigma, 0.0, 0.08))
    except ImportError:
        return 0.01


def _smoothstep_f32(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Smooth Hermite interpolation from 0 to 1 in float32."""
    denom = max(float(edge1) - float(edge0), 1e-5)
    t = np.clip((x.astype(np.float32, copy=False) - np.float32(edge0)) / np.float32(denom), 0.0, 1.0).astype(np.float32)
    return (t * t * (np.float32(3.0) - np.float32(2.0) * t)).astype(np.float32)


def _edge_confidence(lum_f: np.ndarray, sigma: float = 0.8, gain: float = 5.0, threshold: float = 0.025) -> np.ndarray:
    """Compute noise-immune edge confidence mask [0, 1] from smoothed Sobel gradients."""
    try:
        import cv2
        sm = cv2.GaussianBlur(lum_f.astype(np.float32, copy=False), (0, 0), sigmaX=max(float(sigma), 0.4))
        gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
        return np.clip(np.hypot(gx, gy) * np.float32(gain) - np.float32(threshold), 0.0, 1.0).astype(np.float32)
    except ImportError:
        return np.zeros_like(lum_f, dtype=np.float32)


def _apply_luma_ratio_safe(
    img_f: np.ndarray,
    target_y: np.ndarray,
    cur_y: np.ndarray,
    min_ratio: float = 0.65,
    max_ratio: float = 4.50,
) -> np.ndarray:
    """Scale image luminance smoothly without per-channel clipping (eliminates green/yellow highlight tint)."""
    y0 = np.maximum(cur_y.astype(np.float32, copy=False), np.float32(1e-4))
    y_tgt = np.clip(target_y.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
    desired_r = np.clip(y_tgt / y0, np.float32(min_ratio), np.float32(max_ratio)).astype(np.float32)

    max_ch = np.max(img_f, axis=2)
    denom = np.maximum(max_ch, np.float32(1e-4))
    safe_cap = np.where(max_ch > np.float32(1e-4), np.float32(1.0) / denom, desired_r)
    r_mul = np.minimum(desired_r, safe_cap).astype(np.float32)
    scaled = (img_f * r_mul[:, :, None]).astype(np.float32)

    y_scaled = _luma_f32(scaled)
    rem_y = np.maximum(y_tgt - y_scaled, np.float32(0.0)).astype(np.float32)
    headroom = np.maximum(np.float32(1.0) - scaled, np.float32(0.0)).astype(np.float32)
    headroom_y = np.maximum(_luma_f32(headroom), np.float32(1e-4)).astype(np.float32)
    add_frac = np.minimum(rem_y / headroom_y, np.float32(1.0)).astype(np.float32)[:, :, None]
    return np.clip(scaled + headroom * add_frac, 0.0, 1.0).astype(np.float32)


def _exposure_fusion_pyramid(
    exp_base: np.ndarray, exp_lit: np.ndarray, shadow_gate: np.ndarray
) -> np.ndarray:
    """Mertens-style 4-level Laplacian pyramid blending highlight-safe sky and shadow-lit foreground without halos."""
    h, w = exp_base.shape[:2]
    if min(h, w) < 32:
        w1 = shadow_gate[:, :, None]
        return np.clip(exp_base * (np.float32(1.0) - w1) + exp_lit * w1, 0.0, 1.0).astype(np.float32)
    try:
        import cv2
        lum_b = _luma_f32(exp_base)
        lum_l = _luma_f32(exp_lit)
        well_b = np.exp(-((lum_b - np.float32(0.55)) ** 2) / np.float32(2.0 * 0.24 * 0.24)).astype(np.float32)
        well_l = np.exp(-((lum_l - np.float32(0.52)) ** 2) / np.float32(2.0 * 0.28 * 0.28)).astype(np.float32)

        w0_raw = well_b * ((np.float32(1.0) - shadow_gate) ** 3) + np.float32(1e-4)
        w1_raw = well_l * np.maximum(shadow_gate, np.float32(0.08)) + np.float32(1e-4)
        w_sum = w0_raw + w1_raw
        w0 = (w0_raw / w_sum).astype(np.float32)
        w1 = (w1_raw / w_sum).astype(np.float32)

        levels = min(4, int(np.floor(np.log2(min(h, w)))) - 2)
        if levels < 2:
            w1_3 = w1[:, :, None]
            return np.clip(exp_base * (np.float32(1.0) - w1_3) + exp_lit * w1_3, 0.0, 1.0).astype(np.float32)

        def _pyramids(img, w_map):
            g_i, g_w = [img], [w_map]
            for _ in range(levels - 1):
                g_i.append(cv2.pyrDown(g_i[-1]))
                g_w.append(cv2.pyrDown(g_w[-1]))
            l_i = []
            for k in range(levels - 1):
                up = cv2.pyrUp(g_i[k + 1], dstsize=(g_i[k].shape[1], g_i[k].shape[0]))
                l_i.append((g_i[k] - up).astype(np.float32))
            l_i.append(g_i[-1].astype(np.float32))
            return l_i, g_w

        la, gw0 = _pyramids(exp_base, w0)
        lb, gw1 = _pyramids(exp_lit, w1)
        blended = [(la[k] * gw0[k][:, :, None] + lb[k] * gw1[k][:, :, None]).astype(np.float32) for k in range(levels)]
        res = blended[-1]
        for k in range(levels - 2, -1, -1):
            res = cv2.pyrUp(res, dstsize=(blended[k].shape[1], blended[k].shape[0])) + blended[k]
        return np.clip(res, 0.0, 1.0).astype(np.float32)
    except ImportError:
        w1 = shadow_gate[:, :, None]
        return np.clip(exp_base * (np.float32(1.0) - w1) + exp_lit * w1, 0.0, 1.0).astype(np.float32)


def _richardson_lucy_y(
    lum_f: np.ndarray, sigma: float = 0.58, n_iter: int = 2, noise_level: float = 0.01
) -> np.ndarray:
    """Fast edge-gated Richardson-Lucy luminance deconvolution with strict deringing clamp."""
    if n_iter <= 0:
        return lum_f
    try:
        import cv2
        y = np.clip(lum_f.astype(np.float32, copy=False), 0.01, 1.0).astype(np.float32)
        est = y.copy()
        gate = (_edge_confidence(y, sigma=0.70, gain=5.0, threshold=0.022 + 1.8 * noise_level)
                * _smoothstep_f32(0.84, 0.42, y)).astype(np.float32)
        k3 = np.ones((3, 3), np.uint8)
        nb_hi = np.minimum(cv2.dilate(y, k3) + np.float32(0.010), np.float32(1.0))
        nb_lo = np.maximum(cv2.erode(y, k3) - np.float32(0.012), np.float32(0.0))
        sig = max(float(sigma), 0.35)
        for _ in range(int(n_iter)):
            conv = np.maximum(cv2.GaussianBlur(est, (0, 0), sigmaX=sig), np.float32(1e-3))
            ratio = np.clip(y / conv, np.float32(0.5), np.float32(1.8))
            upd = est * cv2.GaussianBlur(ratio, (0, 0), sigmaX=sig)
            diff = np.float32(0.028) * np.tanh((upd - est) / np.float32(0.028))
            est = np.clip(est + diff * gate, nb_lo, nb_hi).astype(np.float32)
        return est
    except ImportError:
        return lum_f


def _apply_hd_clarity_tanh(
    img_f: np.ndarray,
    clarity: float = 0.40,
    scale_factor: float = 1.0,
    noise_level: float = 0.0,
) -> np.ndarray:
    """Apply zero-halo Guided mid-scale structure + deringing-clamped multi-scale DoG HD detail clarity."""
    if clarity <= 0.01:
        return img_f
    try:
        import cv2
        y = np.clip(_luma_f32(img_f), 1e-4, 1.0).astype(np.float32)
        r_sc = min(max(float(scale_factor), 1.0), 1.65)
        sig_sm = (0.68 + min(noise_level * 9.0, 0.55)) * r_sc
        noise_gate = 0.016 + min(noise_level * 1.6, 0.05)
        e_mask = _edge_confidence(y, sigma=sig_sm, gain=5.4 + 0.3 * r_sc, threshold=noise_gate)
        lit_tex = _smoothstep_f32(0.05, 0.15, y) * (np.float32(0.11) if noise_level <= 0.015 else np.float32(0.0))
        hl_taper = _smoothstep_f32(0.86, 0.44, y)
        tex_gate = (np.maximum(e_mask, lit_tex) * hl_taper).astype(np.float32)

        # Gentle Guided Filter mid-scale structure (clamped tightly to prevent plaster/brick halos)
        r_mid = max(2, int(round(3.5 * r_sc)))
        y_base = _guided_filter_f32(y, y, radius=r_mid, eps=0.012)
        mid_struct = np.clip(
            (y - y_base) * np.float32(0.08 * min(0.35 + clarity, 1.10)) * hl_taper,
            np.float32(-0.018),
            np.float32(0.018),
        )

        dog = (
            np.float32(0.72) * (y - cv2.GaussianBlur(y, (0, 0), sigmaX=0.65 * r_sc))
            + np.float32(0.28) * (y - cv2.GaussianBlur(y, (0, 0), sigmaX=1.45 * r_sc))
        ).astype(np.float32)
        lim = np.float32(0.022 if r_sc <= 1.20 else 0.028)
        detail = lim * np.tanh((np.float32(0.85 + 0.90 * min(clarity, 1.0)) * dog) / lim) * tex_gate
        k3 = np.ones((3, 3), np.uint8)
        y_hd = np.clip(
            y + detail + mid_struct,
            np.maximum(cv2.erode(y, k3) - np.float32(0.010), np.float32(0.0)),
            np.minimum(cv2.dilate(y, k3) + np.float32(0.008), np.float32(1.0)),
        ).astype(np.float32)
        return _apply_luma_ratio_safe(img_f, y_hd, y, min_ratio=0.83, max_ratio=1.24)
    except ImportError:
        return img_f


class ClassicalEnhancer:
    """
    Float32 High-Clarity Low-Light Image Enhancement Pipeline:
      1. Backlit night-scene & pedestal detection (keeps night skies clean, stops lamp smog)
      2. Structure-aware illumination estimation via adaptive Guided Filter
      3. Pre-lift chroma smoothing + pitch-dark tint neutralization
      4. Highlight-safe LIME/Retinex illumination & rational exposure fill-light
      5. Texture-preserving 3x3 NLM + dead-flat DCT de-blocking (zero leaf/road blur)
      6. Smooth 16-bit local contrast, de-veil & halo-free tanh HD edge clarity
    """

    def _estimate_illumination(self, img_f: np.ndarray) -> np.ndarray:
        """LIME-inspired structure-aware illumination map with tight boundary adherence (zero tree/horizon halos)."""
        h, w = img_f.shape[:2]
        t0 = np.max(img_f, axis=2).astype(np.float32)
        guide = _luma_f32(img_f)
        radius = max(1, min(18, min(h, w) // 4))
        t_refined = _guided_filter_f32(guide, t0, radius=radius, eps=0.005)
        return np.clip(np.maximum(t_refined, np.float32(0.75) * t0), 0.015, 1.0).astype(np.float32)

    def _pre_denoise_float(
        self, img_f: np.ndarray, illum: np.ndarray, res_sc: float, is_backlit_night: bool = False
    ) -> np.ndarray:
        """Suppress dark chroma noise & pitch-dark RGB tint bias before Retinex gain."""
        try:
            import cv2
            e_chroma = _edge_confidence(_luma_f32(img_f), sigma=0.6, gain=6.0, threshold=0.04)
            ch_keep = (np.float32(1.0) - e_chroma).astype(np.float32)
            yc = cv2.cvtColor(img_f.astype(np.float32, copy=False), cv2.COLOR_RGB2YCrCb)
            sig_c = 2.2 * res_sc if is_backlit_night else 1.4 * res_sc
            cr_b = cv2.GaussianBlur(yc[:, :, 1], (0, 0), sigmaX=sig_c)
            cb_b = cv2.GaussianBlur(yc[:, :, 2], (0, 0), sigmaX=sig_c)
            yc[:, :, 1] = yc[:, :, 1] * e_chroma + cr_b * ch_keep
            yc[:, :, 2] = yc[:, :, 2] * e_chroma + cb_b * ch_keep
            if is_backlit_night:
                # Retain natural shadow color (min 45%) to prevent desaturating warm-lit dark bricks to grey
                cg = np.float32(0.45) + np.float32(0.55) * _smoothstep_f32(0.005, 0.035, illum)
                yc[:, :, 1] = np.float32(0.5) + (yc[:, :, 1] - np.float32(0.5)) * cg
                yc[:, :, 2] = np.float32(0.5) + (yc[:, :, 2] - np.float32(0.5)) * cg
            return np.clip(cv2.cvtColor(yc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)
        except ImportError:
            return img_f

    def _retinex_lift(
        self,
        img_f: np.ndarray,
        illum: np.ndarray,
        shadow_lift: float = 1.2,
        light_boost: float = 0.85,
        exposure_ev: float = 0.50,
        is_backlit_night: bool = False,
        has_bright_sky: bool = False,
        has_matte_fade: bool = False,
    ) -> np.ndarray:
        """Scene-adaptive, strictly monotonic highlight-safe illumination lift preserving crisp details."""
        lum = np.clip(_luma_f32(img_f), 1e-5, 1.0).astype(np.float32)
        p20_ill = float(np.percentile(illum, 20))
        p50_lum = float(np.percentile(lum, 50))
        # Strictly monotonic Reinhard/Filmic lift guarantees df/dy > 0 everywhere (zero lamp-glow rings/halos)
        g_raw = 1.0 + 1.45 * float(light_boost) + 0.95 * float(exposure_ev) + 0.65 * float(shadow_lift)
        shadow_deficit = float(np.clip((0.26 - p20_ill) / 0.24, 0.0, 1.0))
        dark_comp = 0.90 * float(np.clip((0.16 - p50_lum) / 0.14, 0.0, 1.0))
        if is_backlit_night:
            g_cap = min(5.2, 2.2 + 1.65 * float(light_boost))
        elif has_matte_fade:
            g_cap = min(3.4, 1.8 + 0.90 * float(light_boost))
        elif has_bright_sky:
            g_cap = min(4.2, 2.0 + 1.20 * float(light_boost))
        else:
            g_cap = min(6.4, 2.4 + 2.00 * float(light_boost))
        g_eff = np.float32(np.clip(g_raw + 0.9 * shadow_deficit + dark_comp, 1.15, g_cap))
        lum_global = (g_eff * lum) / (np.float32(1.0) + (g_eff - np.float32(1.0)) * lum + np.float32(1e-6))

        # Soft large-scale shadow fill only in deep dark areas (zero local contrast inversion)
        h_l, w_l = lum.shape
        r_loc = max(8, min(h_l, w_l) // 8)
        illum_smooth = _guided_filter_f32(lum, illum, radius=r_loc, eps=0.06)
        shadow_weight = (np.float32(1.0) - _smoothstep_f32(0.06, 0.42, illum_smooth)).astype(np.float32)
        sky_floor = _smoothstep_f32(0.004, 0.018, illum_smooth) if is_backlit_night else np.float32(1.0)
        local_boost = np.float32(1.0) + np.float32(0.18 * min(float(shadow_lift), 2.0)) * shadow_weight * sky_floor
        lum_local = np.minimum(lum_global * local_boost, np.float32(0.92) * lum_global + np.float32(0.08))

        toe_tau = np.float32(0.036 if has_matte_fade else 0.008)
        toe = (np.float32(1.0) - np.exp(-lum / toe_tau)).astype(np.float32)
        lum_target = np.clip(np.maximum(lum_local * toe, lum * np.float32(0.98)), 0.0, 1.0).astype(np.float32)

        max_r = 4.20 if has_matte_fade else (4.80 if has_bright_sky else 6.80)
        return _apply_luma_ratio_safe(img_f, lum_target, lum, min_ratio=0.98, max_ratio=max_r)

    def _white_balance_soft(self, img_f: np.ndarray, strength: float = 0.08, is_backlit_night: bool = False) -> np.ndarray:
        """Soft gray-world white balance for artificial night-lamp color casts.
        Strictly bypassed on natural landscapes and vegetation to prevent gray/slate desaturation.
        """
        if not is_backlit_night:
            return img_f
        m_r, m_g, m_b = img_f[:, :, 0].mean(), img_f[:, :, 1].mean(), img_f[:, :, 2].mean()
        avg = (m_r + m_g + m_b) / 3.0 + 1e-6
        wb = np.clip(
            np.stack(
                [
                    img_f[:, :, 0] * (avg / (m_r + 1e-6)),
                    img_f[:, :, 1] * (avg / (m_g + 1e-6)),
                    img_f[:, :, 2] * (avg / (m_b + 1e-6)),
                ],
                axis=-1,
            ),
            0.0,
            1.0,
        ).astype(np.float32)
        return np.clip((1.0 - strength) * img_f + strength * wb, 0.0, 1.0).astype(np.float32)

    def _denoise_float(
        self,
        img_f: np.ndarray,
        illum: np.ndarray,
        res_sc: float,
        noise_est: float,
        light_boost: float = 0.85,
        is_backlit_night: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Texture-preserving denoiser: wide chroma cleaning + 3x3 NLM + dead-flat DCT clean."""
        try:
            import cv2
            e_chroma = _edge_confidence(_luma_f32(img_f), sigma=0.6, gain=6.0, threshold=0.04)
            ch_keep = (np.float32(1.0) - e_chroma).astype(np.float32)
            yc = cv2.cvtColor(img_f.astype(np.float32, copy=False), cv2.COLOR_RGB2YCrCb)
            sig_c = 2.6 * res_sc if (noise_est > 0.012 or is_backlit_night) else 1.3 * res_sc
            cr_b = cv2.bilateralFilter(cv2.GaussianBlur(yc[:, :, 1], (0, 0), sigmaX=sig_c), d=5, sigmaColor=0.06, sigmaSpace=1.6 * res_sc)
            cb_b = cv2.bilateralFilter(cv2.GaussianBlur(yc[:, :, 2], (0, 0), sigmaX=sig_c), d=5, sigmaColor=0.06, sigmaSpace=1.6 * res_sc)
            yc[:, :, 1] = yc[:, :, 1] * e_chroma + cr_b * ch_keep
            yc[:, :, 2] = yc[:, :, 2] * e_chroma + cb_b * ch_keep
            if is_backlit_night:
                cg2 = _smoothstep_f32(0.025, 0.11, illum)
                yc[:, :, 1] = np.float32(0.5) + (yc[:, :, 1] - np.float32(0.5)) * cg2
                yc[:, :, 2] = np.float32(0.5) + (yc[:, :, 2] - np.float32(0.5)) * cg2

            y_in = yc[:, :, 0].astype(np.float32, copy=False)
            # True float32 bilateral preserves delicate leaf/bark/cloud micro-detail without uint8 contour quantization
            y_clean = cv2.bilateralFilter(
                y_in, d=5, sigmaColor=float(0.028 + 0.28 * noise_est), sigmaSpace=float(1.5 * res_sc)
            ).astype(np.float32)
            if noise_est > 0.015:
                y_u8 = np.clip(y_in * 255.0, 0, 255).round().astype(np.uint8)
                h_nlm = float(np.clip(2.4 + 135.0 * noise_est + 1.0 * max(light_boost - 0.8, 0.0), 2.2, 9.5))
                y_nlm = (
                    cv2.fastNlMeansDenoising(y_u8, None, h=h_nlm, templateWindowSize=3, searchWindowSize=9).astype(np.float32)
                    / np.float32(255.0)
                )
                y_clean = (np.float32(0.60) * y_clean + np.float32(0.40) * y_nlm).astype(np.float32)
            r_sm = max(1, min(int(round(3.5 * res_sc)), min(img_f.shape[:2]) // 4))
            y_flat = _guided_filter_f32(y_clean, y_clean, radius=r_sm, eps=0.004 + 0.18 * noise_est)

            edge_c = _edge_confidence(
                y_clean, sigma=max(0.60, 0.50 * res_sc), gain=5.6, threshold=0.016 + 0.40 * noise_est
            )
            # Clean ONLY dead-flat shadow/sky blocks; keep crisp botanical, foliage, cloud & architectural details
            dead_flat = (_smoothstep_f32(0.16, 0.02, edge_c) * _smoothstep_f32(0.30, 0.04, illum)).astype(np.float32)
            y_dn = (y_clean * (np.float32(1.0) - dead_flat) + y_flat * dead_flat).astype(np.float32)
            edge_keep = (edge_c * (np.float32(0.90) if noise_est <= 0.015 else np.float32(0.68))).astype(np.float32)
            yc[:, :, 0] = np.clip(y_in * edge_keep + y_dn * (np.float32(1.0) - edge_keep), 0.0, 1.0).astype(np.float32)
            return np.clip(cv2.cvtColor(yc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32), edge_c
        except ImportError:
            edge_c = _edge_confidence(_luma_f32(img_f))
            return img_f, edge_c

    def _clahe_l_float(
        self,
        img_f: np.ndarray,
        edge_c: np.ndarray,
        res_sc: float,
        clarity: float = 0.40,
        clip_limit: float = 1.6,
        is_backlit_night: bool = False,
    ) -> np.ndarray:
        """Apply structural glare de-veiling + smooth 16-bit CLAHE gated cleanly above night floor."""
        try:
            import cv2
            if clip_limit <= 0.1:
                return img_f
            lum_f = np.clip(_luma_f32(img_f), 1e-4, 1.0).astype(np.float32)
            y16 = np.clip(lum_f * 65535.0, 0, 65535).round().astype(np.uint16)
            clahe = cv2.createCLAHE(clipLimit=max(1.0, min(float(clip_limit), 1.35)), tileGridSize=(8, 8))
            y16_eq = clahe.apply(y16).astype(np.float32) / np.float32(65535.0)
            sky_gate = _smoothstep_f32(0.04, 0.14, lum_f) if is_backlit_night else np.float32(1.0)
            hl_fade = _smoothstep_f32(0.92, 0.58, lum_f)
            halo_calm = np.float32(1.0) - np.float32(0.60) * _smoothstep_f32(0.40, 0.85, edge_c)
            cw = ((np.float32(0.05) + np.float32(0.06) * edge_c) * sky_gate * hl_fade * halo_calm).astype(np.float32)
            y_eq = (lum_f * (np.float32(1.0) - cw) + y16_eq * cw).astype(np.float32)
            return _apply_luma_ratio_safe(img_f, y_eq, lum_f, min_ratio=0.90, max_ratio=1.18)
        except ImportError:
            return img_f

    def _tone_and_color(
        self,
        img_f: np.ndarray,
        saturation: float = 1.15,
        warmth: float = 0.0,
        contrast: float = 0.14,
        is_backlit_night: bool = False,
        has_matte_fade: bool = False,
    ) -> np.ndarray:
        """Apply shadow-protected midtone S-curve contrast, warmth shift, and smart vibrance."""
        # Soft contrast curve: protect both deep shadows and bright/mid-bright clouds; keep black depth crisp on matte inputs
        eff_con = contrast * (1.25 if (is_backlit_night or has_matte_fade) else 0.72)
        if abs(eff_con) > 0.01:
            lum_c = np.clip(_luma_f32(img_f), 1e-4, 1.0).astype(np.float32)
            s_c = np.float32(0.5) - np.float32(0.5) * np.cos(np.float32(np.pi) * lum_c)
            prot = np.clip((lum_c - np.float32(0.05)) / np.float32(0.18), 0.0, 1.0).astype(np.float32)
            lum_sc = (lum_c * (np.float32(1.0) - np.float32(eff_con) * prot) + s_c * (np.float32(eff_con) * prot)).astype(np.float32)
            img_f = _apply_luma_ratio_safe(img_f, lum_sc, lum_c, min_ratio=0.86, max_ratio=1.20)

        if abs(warmth) > 0.01:
            w_r, w_b = np.float32(1.0 + 0.28 * warmth), np.float32(1.0 - 0.28 * warmth)
            lb = _luma_f32(img_f)
            warmed = np.stack([img_f[:, :, 0] * w_r, img_f[:, :, 1], img_f[:, :, 2] * w_b], axis=-1).astype(np.float32)
            la = _luma_f32(warmed) + np.float32(1e-5)
            img_f = _apply_luma_ratio_safe(warmed, lb, la, min_ratio=0.75, max_ratio=1.35)

        if abs(saturation - 1.0) > 0.01:
            mx = np.max(img_f, axis=2, keepdims=True)
            mn = np.min(img_f, axis=2, keepdims=True)
            cur_sat = (mx - mn) / np.maximum(mx, np.float32(1e-4))
            luma_now = _luma_f32(img_f)
            # Protect bright near-white clouds/highlights and very deep shadows from false color casts
            hl_sat_fade = _smoothstep_f32(0.92, 0.52, luma_now) * _smoothstep_f32(0.02, 0.14, cur_sat[:, :, 0])
            s_gate = (
                (_smoothstep_f32(0.025, 0.12, luma_now) * hl_sat_fade)[:, :, None]
                if is_backlit_night
                else hl_sat_fade[:, :, None]
            )
            vib = (np.float32(1.0) + np.float32(saturation - 1.0) * (np.float32(1.0) - np.float32(0.45) * cur_sat) * s_gate).astype(np.float32)
            g = luma_now[:, :, None]
            img_f = np.clip(g + (img_f - g) * vib, 0.0, 1.0).astype(np.float32)

        return np.clip(img_f, 0.0, 1.0).astype(np.float32)

    def enhance(
        self,
        pil_img: Image.Image,
        shadow_lift: float = 1.2,
        clahe_clip: float = 1.6,
        denoise: bool = True,
        saturation: float = 1.15,
        clarity: float = 0.40,
        light_boost: float = 0.85,
        exposure_ev: float = 0.50,
        warmth: float = 0.0,
        contrast: float = 0.14,
        gamma: Optional[float] = None,
        apply_sharpen: bool = True,
        rl_iters: int = 0,
    ) -> dict:
        """Run float32 HD-clarity + Fill-Light + Noise-Adaptive low-light enhancement pipeline."""
        if gamma is not None:
            light_boost = float(np.clip((0.85 - gamma) * 2.2, 0.0, 2.0))
        t0 = time.perf_counter()
        img_u8 = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        img_f = (img_u8.astype(np.float32) / np.float32(255.0))
        h0, w0 = img_f.shape[:2]
        res_sc = min(max(max(h0, w0) / 480.0, 1.0), 3.0)

        t0_raw = np.max(img_f, axis=2).astype(np.float32)
        lum_raw_chk = _luma_f32(img_f)
        p99_raw = float(np.percentile(t0_raw, 99))
        p98_raw = float(np.percentile(t0_raw, 98))
        p95_raw = float(np.percentile(t0_raw, 95))
        p25_raw = float(np.percentile(lum_raw_chk, 25))
        p02_raw = float(np.percentile(lum_raw_chk, 2))
        is_backlit_night = p99_raw > 0.75 and p25_raw < 0.14
        has_bright_sky = (p95_raw >= 0.58 or p98_raw >= 0.70) and not is_backlit_night

        # Capture crisp fine micro-detail from original input BEFORE de-veiling or denoising
        y_orig_ref = _luma_f32(img_f)
        orig_detail = (y_orig_ref - _guided_filter_f32(y_orig_ref, y_orig_ref, radius=3, eps=0.0015)).astype(np.float32)

        # Anchor genuine gray matte/fog pedestals cleanly while expanding forest/valley light richly
        min_rgb_p02 = float(np.percentile(np.min(img_f, axis=2), 2))
        has_matte_fade = (p02_raw > 0.075) and (min_rgb_p02 > 0.055) and (p25_raw < 0.30) and (float(np.std(lum_raw_chk)) > 0.012)
        if has_matte_fade:
            ped = min(max(0.0, min_rgb_p02 - 0.025) * 0.78, 0.080)
            img_f = np.clip((img_f - np.float32(ped)) / np.float32(max(1.0 - ped, 0.5)), 0.0, 1.0).astype(np.float32)
            has_bright_sky = has_bright_sky or (float(np.percentile(_luma_f32(img_f), 98)) >= 0.66 and not is_backlit_night)

        illum = self._estimate_illumination(img_f)
        clean_f = self._pre_denoise_float(img_f, illum, res_sc, is_backlit_night=is_backlit_night) if denoise else img_f

        lifted_f = self._retinex_lift(
            clean_f,
            illum,
            shadow_lift=shadow_lift,
            light_boost=light_boost,
            exposure_ev=exposure_ev,
            is_backlit_night=is_backlit_night,
            has_bright_sky=has_bright_sky,
            has_matte_fade=has_matte_fade,
        )
        wb_f = self._white_balance_soft(lifted_f, strength=0.08, is_backlit_night=is_backlit_night)

        lum_pre = _luma_f32(wb_f)
        noise_est = _estimate_noise_mad(lum_pre)
        if denoise:
            dn_f, edge_c = self._denoise_float(
                wb_f, illum, res_sc, noise_est, light_boost=light_boost, is_backlit_night=is_backlit_night
            )
            # Recover genuine original structural micro-detail attenuated by denoising (without noise amplification)
            dn_loss = (lum_pre - _luma_f32(dn_f)).astype(np.float32)
        else:
            dn_f = wb_f
            edge_c = _edge_confidence(lum_pre)
            dn_loss = np.zeros_like(lum_pre, dtype=np.float32)

        clahe_f = self._clahe_l_float(
            dn_f, edge_c, res_sc=res_sc, clarity=clarity, clip_limit=clahe_clip, is_backlit_night=is_backlit_night
        )
        toned_f = self._tone_and_color(
            clahe_f,
            saturation=saturation,
            warmth=warmth,
            contrast=contrast,
            is_backlit_night=is_backlit_night,
            has_matte_fade=has_matte_fade,
        )

        # Gentle edge-gated restoration of original fine texture (zero harsh crusting)
        y_toned = _luma_f32(toned_f)
        det_gate = (_smoothstep_f32(0.03, 0.14, y_orig_ref) * np.maximum(edge_c, np.float32(0.15))).astype(np.float32)
        det_recov = np.clip(orig_detail * np.float32(0.18) + dn_loss * np.float32(0.28), np.float32(-0.030), np.float32(0.030))
        y_det = np.clip(y_toned + det_recov * det_gate, 0.0, 1.0).astype(np.float32)
        toned_f = _apply_luma_ratio_safe(toned_f, y_det, y_toned, min_ratio=0.90, max_ratio=1.12)
        res_noise = _estimate_noise_mad(_luma_f32(toned_f))

        if apply_sharpen:
            eff_rl = min(int(rl_iters), 1)
            if eff_rl > 0 and clarity > 0.05:
                y_sh = np.clip(_luma_f32(toned_f), 1e-4, 1.0).astype(np.float32)
                y_deb = _richardson_lucy_y(y_sh, sigma=0.58, n_iter=eff_rl, noise_level=res_noise)
                toned_f = _apply_luma_ratio_safe(toned_f, y_deb, y_sh, min_ratio=0.86, max_ratio=1.18)
            final_f = _apply_hd_clarity_tanh(toned_f, clarity=clarity, scale_factor=1.0, noise_level=res_noise)
        else:
            final_f = toned_f
        t1 = time.perf_counter()

        illum_u8 = (np.clip(illum, 0, 1) * 255).round().astype(np.uint8)
        enh_pil = Image.fromarray((np.clip(final_f, 0, 1) * 255).round().astype(np.uint8))

        return {
            "enhanced_pil": enh_pil,
            "illum_arr": illum_u8,
            "infer_ms": (t1 - t0) * 1000.0,
            "total_params": 0,
            "loaded_ckpt": "Retinex+CLAHE+HD Pipeline",
            "noise_level": res_noise,
        }


_classical_enhancer = ClassicalEnhancer()

# ──────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent
SAMPLE_LOW_DIR = ROOT_DIR / "baseline_results" / "samples" / "low"
RESULTS_DIR = ROOT_DIR / "Results" / "ui_outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_COLORS = {"L_RST": "#9B59B6", "L_MIR": "#1ABC9C", "A": "#F4D03F", "B": "#5DADE2", "C": "#58D68D", "D": "#E74C3C"}
CONFIG_ICONS  = {"L_RST": "✨", "L_MIR": "⚡", "A": "💡", "B": "🔬", "C": "⚡", "D": "🚀"}

HISTORY_KEY = "enhancement_history"
MAX_HISTORY = 10

# ──────────────────────────────────────────────────────────
# Page config  (must be first Streamlit call)
# ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌙 Team - Vijendra, Vyom, Gautam | 4K Low-Light Studio",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Team - Vijendra, Vyom, Gautam | Low-Light Image Enhancement 4K AI Studio (2026)",
    },
)

# ──────────────────────────────────────────────────────────
# Custom CSS — Flagship VisionOS Prism-Glass 4K AI Studio Theme
# ──────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

/* ---- Animated Multi-Layer Aurora Backdrop ---- */
@keyframes auroraShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes pillGlow {
    0%, 100% { box-shadow: 0 6px 24px rgba(56, 189, 248, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.45); }
    50%      { box-shadow: 0 6px 30px rgba(168, 85, 247, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.60); }
}

.stApp {
    background:
        radial-gradient(circle 720px at 8% 10%, rgba(56, 189, 248, 0.24), transparent 62%),
        radial-gradient(circle 660px at 90% 8%, rgba(168, 85, 247, 0.28), transparent 62%),
        radial-gradient(circle 580px at 52% 45%, rgba(251, 146, 60, 0.14), transparent 58%),
        radial-gradient(circle 700px at 84% 92%, rgba(14, 165, 233, 0.20), transparent 64%),
        radial-gradient(circle 600px at 14% 88%, rgba(244, 63, 94, 0.18), transparent 62%),
        linear-gradient(155deg, #040713 0%, #091026 50%, #050914 100%) !important;
    background-attachment: fixed !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}
.block-container {
    max-width: 100% !important;
    padding: 0.75rem 2.2rem 2.2rem 2.2rem !important;
}
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', 'Inter', 'Segoe UI', system-ui, sans-serif;
}
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: rgba(15, 23, 42, 0.4); }
::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.22); border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: rgba(125, 211, 252, 0.45); }

/* ---- Floating Bento Glass Containers ---- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.085), rgba(255, 255, 255, 0.02)) !important;
    backdrop-filter: blur(26px) saturate(190%) !important;
    -webkit-backdrop-filter: blur(26px) saturate(190%) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-top: 1px solid rgba(255, 255, 255, 0.32) !important;
    border-left: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-radius: 22px !important;
    padding: 18px 22px !important;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.2) !important;
}

/* ---- Frosted Crystal Hero Card ---- */
.hero-card {
    position: relative;
    background: linear-gradient(
        135deg,
        rgba(255, 255, 255, 0.13) 0%,
        rgba(255, 255, 255, 0.04) 48%,
        rgba(125, 211, 252, 0.09) 100%
    );
    background-size: 200% 200%;
    animation: auroraShift 14s ease infinite;
    backdrop-filter: blur(32px) saturate(210%);
    -webkit-backdrop-filter: blur(32px) saturate(210%);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-top: 1.5px solid rgba(255, 255, 255, 0.45);
    border-left: 1.5px solid rgba(255, 255, 255, 0.32);
    border-radius: 26px;
    padding: 28px 34px 24px 34px;
    margin-bottom: 16px;
    box-shadow:
        0 28px 70px rgba(0, 0, 0, 0.52),
        0 0 40px rgba(56, 189, 248, 0.10),
        inset 0 1px 2px rgba(255, 255, 255, 0.38),
        inset 0 -1px 1px rgba(255, 255, 255, 0.08);
    text-align: center;
    overflow: hidden;
}
.hero-team-pill {
    display: inline-block;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.18), rgba(168, 85, 247, 0.22));
    backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.40);
    color: #ffffff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 14.5px;
    font-weight: 700;
    letter-spacing: 0.9px;
    padding: 7px 24px;
    border-radius: 999px;
    margin-bottom: 14px;
    animation: pillGlow 4.5s ease-in-out infinite;
}
.hero-title {
    font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif;
    font-size: 2.75rem;
    font-weight: 800;
    letter-spacing: -0.8px;
    line-height: 1.12;
    margin: 2px 0 16px 0;
    background: linear-gradient(92deg, #ffffff 0%, #bae6fd 28%, #fde68a 60%, #fbcfe8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-pills {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 10px;
    margin-top: 6px;
}
.feature-pill {
    background: rgba(255, 255, 255, 0.09);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.24);
    border-top: 1px solid rgba(255, 255, 255, 0.40);
    color: #f8fafc;
    font-size: 12.5px;
    font-weight: 600;
    padding: 6px 16px;
    border-radius: 999px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.25);
}

/* ---- Glass Status Ribbon ---- */
.glass-ribbon {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.10), rgba(255, 255, 255, 0.03));
    backdrop-filter: blur(24px) saturate(185%);
    -webkit-backdrop-filter: blur(24px) saturate(185%);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-top: 1px solid rgba(255, 255, 255, 0.34);
    border-radius: 18px;
    padding: 11px 20px;
    margin-bottom: 16px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.22);
}

/* ---- Photo Showcase Tag Headers ---- */
.photo-tag {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 16px;
    margin-bottom: 10px;
    border-radius: 13px;
    backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-top: 1px solid rgba(255, 255, 255, 0.35);
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.3px;
}
.photo-tag-orig {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.09), rgba(148, 163, 184, 0.06));
    color: #e2e8f0;
}
.photo-tag-enh {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.18), rgba(168, 85, 247, 0.16));
    border-color: rgba(125, 211, 252, 0.45);
    color: #ffffff;
}
.photo-tag-meta {
    font-size: 12px;
    font-weight: 600;
    opacity: 0.88;
}

/* ---- Team Spotlight Cards ---- */
.team-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin: 14px 0 22px 0;
}
.team-card {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.11), rgba(255, 255, 255, 0.03));
    backdrop-filter: blur(22px) saturate(185%);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-top: 1px solid rgba(255, 255, 255, 0.36);
    border-radius: 18px;
    padding: 20px 18px;
    text-align: center;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.25);
}
.team-avatar {
    width: 48px; height: 48px; line-height: 48px;
    margin: 0 auto 10px auto;
    border-radius: 50%;
    font-size: 20px; font-weight: 800; color: #fff;
    background: linear-gradient(135deg, #38bdf8, #8b5cf6);
    box-shadow: 0 8px 20px rgba(56, 189, 248, 0.35);
}
.team-name { font-size: 17px; font-weight: 700; color: #ffffff; margin-bottom: 4px; }
.team-role { font-size: 12.5px; color: #cbd5e1; }

/* ---- Frosted Glass Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(12, 18, 36, 0.74) 0%, rgba(10, 15, 30, 0.62) 100%) !important;
    backdrop-filter: blur(28px) saturate(190%) !important;
    -webkit-backdrop-filter: blur(28px) saturate(190%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.16) !important;
}
.sidebar-team-box {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.16), rgba(125, 211, 252, 0.14));
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.32);
    border-radius: 14px;
    padding: 10px 12px;
    margin-top: 6px;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    text-align: center;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.35);
}

/* ---- Liquid Glass Metric Cards ---- */
div[data-testid="metric-container"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.11), rgba(255, 255, 255, 0.03)) !important;
    backdrop-filter: blur(24px) saturate(190%) !important;
    -webkit-backdrop-filter: blur(24px) saturate(190%) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-top: 1px solid rgba(255, 255, 255, 0.36) !important;
    border-radius: 18px !important;
    padding: 16px 20px !important;
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.24) !important;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-3px);
    border-color: rgba(125, 211, 252, 0.65) !important;
    box-shadow: 0 18px 40px rgba(56, 189, 248, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.38) !important;
}

/* ---- Frosted Glass File Uploader Dropzone ---- */
section[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.09), rgba(255, 255, 255, 0.025)) !important;
    backdrop-filter: blur(22px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(180%) !important;
    border: 1.5px dashed rgba(255, 255, 255, 0.32) !important;
    border-radius: 18px !important;
    padding: 16px !important;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
    transition: all 0.25s ease;
}
section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(125, 211, 252, 0.85) !important;
    background: linear-gradient(145deg, rgba(56, 189, 248, 0.16), rgba(168, 85, 247, 0.12)) !important;
    transform: translateY(-2px);
}

/* ---- Glossy Glass Buttons ---- */
div.stButton > button, div.stDownloadButton > button {
    border-radius: 14px;
    font-weight: 700;
    font-size: 14.5px;
    padding: 12px 22px;
    transition: all 0.22s ease;
    backdrop-filter: blur(18px);
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, rgba(249, 115, 22, 0.94), rgba(236, 72, 153, 0.90), rgba(139, 92, 246, 0.90));
    background-size: 180% 180%;
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.40);
    box-shadow:
        0 12px 32px rgba(236, 72, 153, 0.34),
        inset 0 1px 1px rgba(255, 255, 255, 0.50);
}
div.stButton > button[kind="primary"]:hover {
    background-position: right center;
    transform: translateY(-2px);
    box-shadow: 0 16px 38px rgba(249, 115, 22, 0.48), inset 0 1px 1px rgba(255, 255, 255, 0.60);
}
div.stButton > button[kind="secondary"] {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.12), rgba(255, 255, 255, 0.04));
    color: #f8fafc;
    border: 1px solid rgba(255, 255, 255, 0.24);
    border-top: 1px solid rgba(255, 255, 255, 0.40);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.24);
}
div.stButton > button[kind="secondary"]:hover {
    border-color: rgba(125, 211, 252, 0.72);
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.24), rgba(168, 85, 247, 0.18));
    transform: translateY(-2px);
}
div.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.90), rgba(99, 102, 241, 0.90));
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.38);
    box-shadow: 0 12px 28px rgba(59, 130, 246, 0.36), inset 0 1px 1px rgba(255, 255, 255, 0.48);
}
div.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.98), rgba(129, 140, 248, 0.98));
    transform: translateY(-2px);
}

/* ---- Glassy Showcase Image Frames ---- */
.stImage img {
    border-radius: 18px;
    border: 1px solid rgba(255, 255, 255, 0.26);
    box-shadow: 0 22px 52px rgba(0, 0, 0, 0.58);
}
.stImage > div > div > p {
    text-align: center;
    font-size: 12.5px;
    color: #cbd5e1;
    margin-top: 7px;
}

/* ---- Full-Width Glass Tabs ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.09), rgba(255, 255, 255, 0.03));
    backdrop-filter: blur(24px) saturate(190%);
    -webkit-backdrop-filter: blur(24px) saturate(190%);
    padding: 8px;
    border-radius: 18px;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-top: 1px solid rgba(255, 255, 255, 0.34);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.34);
}
.stTabs [data-baseweb="tab"] {
    flex: 1;
    justify-content: center;
    border-radius: 12px;
    padding: 11px 18px;
    font-weight: 600;
    color: #cbd5e1;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.22), rgba(125, 211, 252, 0.18)) !important;
    color: #ffffff !important;
    border: 1px solid rgba(255, 255, 255, 0.42) !important;
    box-shadow: 0 6px 20px rgba(56, 189, 248, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.45) !important;
}

/* ---- Glass Expanders & Headings ---- */
h2 { color: #f8fafc; border-bottom: 1px solid rgba(255, 255, 255, 0.16); padding-bottom: 8px; }
h3 { color: #f1f5f9; }
details {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.09), rgba(255, 255, 255, 0.025)) !important;
    backdrop-filter: blur(22px) saturate(180%) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-top: 1px solid rgba(255, 255, 255, 0.32) !important;
    border-radius: 18px !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28) !important;
}
details summary { font-weight: 600; color: #f8fafc; }

/* ---- Frosted Status Badges ---- */
.badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    backdrop-filter: blur(14px);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.26);
}
.badge-green  { background:rgba(34, 197, 94, 0.22); color:#86efac; border:1px solid rgba(134, 239, 172, 0.48); }
.badge-blue   { background:rgba(56, 189, 248, 0.22); color:#7dd3fc; border:1px solid rgba(125, 211, 252, 0.48); }
.badge-red    { background:rgba(248, 113, 113, 0.22); color:#fca5a5; border:1px solid rgba(252, 165, 165, 0.48); }
.badge-yellow { background:rgba(251, 191, 36, 0.22); color:#fde68a; border:1px solid rgba(253, 230, 138, 0.48); }
.badge-purple { background:rgba(192, 132, 252, 0.22); color:#e9d5ff; border:1px solid rgba(233, 213, 255, 0.48); }

/* ---- Glass Tables ---- */
table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
    border-radius: 16px;
    overflow: hidden;
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.16);
}
th { background: rgba(255, 255, 255, 0.11); color: #e2e8f0; padding: 11px 14px; text-align: left; }
td { padding: 10px 14px; border-top: 1px solid rgba(255, 255, 255, 0.08); color: #f8fafc; }
tr:hover td { background: rgba(255, 255, 255, 0.08); }

/* ---- Glass Footer ---- */
.studio-footer {
    text-align: center;
    color: #cbd5e1;
    font-size: 12.5px;
    padding: 15px 20px;
    margin-top: 28px;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.07), rgba(255, 255, 255, 0.02));
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-top: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 16px;
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────
def _default_ckpt_for_config(cfg: str) -> Optional[str]:
    """Resolve the best available trained checkpoint for L_RST/L_MIR/A/B/C/D."""
    cands = []
    if cfg == "L_RST":
        cands = [
            ROOT_DIR / "experiments" / "lrst_dcdm_best_ema.pth",
            ROOT_DIR / "experiments" / "kaggle_outputs_lrst_full600" / "outputs" / "checkpoints" / "lrst_full600_soup_ema.pth",
            ROOT_DIR / "experiments" / "kaggle_outputs_lrst_full600" / "outputs" / "checkpoints" / "best_model.pth",
            ROOT_DIR / "experiments" / "kaggle_outputs_lrst_full400" / "outputs" / "checkpoints" / "lrst_full400_ep94_ema.pth",
            ROOT_DIR / "experiments" / "kaggle_outputs_lrst_full400" / "outputs" / "checkpoints" / "best_model.pth",
            ROOT_DIR / "experiments" / "colab_lrst_all485_400" / "best_ema_model.pth",
            ROOT_DIR / "experiments" / "local_lrst_384_polish" / "checkpoints" / "best_model.pth",
            ROOT_DIR / "experiments" / "kaggle_outputs_lrst_day3" / "sip1" / "experiments" / "kaggle_lrst_day3_256" / "checkpoints" / "best_model.pth",
        ]
    elif cfg == "L_MIR":
        cands = [
            ROOT_DIR / "experiments" / "kaggle_outputs_day2" / "sip1" / "experiments" / "kaggle_lmir_day2_384" / "checkpoints" / "best_ema_model.pth",
            ROOT_DIR / "experiments" / "p3_lmir_s2_256" / "checkpoints" / "best_ema_model.pth",
        ]
    else:
        cands = [
            ROOT_DIR / "experiments" / f"clean_{cfg}_130ep" / "checkpoints" / "best_model.pth",
            ROOT_DIR / "experiments" / f"config_{cfg}" / "checkpoints" / "best_model.pth",
            ROOT_DIR / "experiments" / f"ablation_{cfg}_15ep" / "checkpoints" / "best_model.pth",
        ]
    for cand in cands:
        if cand.is_file():
            return str(cand)
    return None


@st.cache_resource(max_entries=1, show_spinner="Loading model weights…")
def load_model(config: str, checkpoint_path: Optional[str], device_str: str):
    device = torch.device(device_str)
    ckpt = None
    model_kwargs = {}
    loaded_ckpt = None
    if checkpoint_path and Path(checkpoint_path).is_file():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and isinstance(ckpt.get("args"), dict):
            cargs = ckpt["args"]
            if config.upper() in ("D", "F", "G", "L_MIR", "L_RST"):
                for k in ("use_illum_attn", "use_snr_prior", "color_space"):
                    if k in cargs:
                        model_kwargs[k] = cargs[k]
    model = build_ablation_model(config, **model_kwargs).to(device).eval()
    if ckpt is not None:
        if "ema" in Path(checkpoint_path).name.lower() and isinstance(ckpt, dict) and ckpt.get("ema_state_dict") is not None:
            sd = ckpt["ema_state_dict"]
        elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            sd = ckpt["model_state_dict"]
        else:
            sd = ckpt
        model.load_state_dict(sd)
        loaded_ckpt = checkpoint_path
    total_params = sum(p.numel() for p in model.parameters())
    return model, total_params, loaded_ckpt


def tensor_from_pil(pil_img: Image.Image) -> torch.Tensor:
    arr = np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def pil_from_tensor(tensor: torch.Tensor) -> Image.Image:
    arr = (
        torch.clamp(tensor.squeeze(0).detach().cpu(), 0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )
    return Image.fromarray((arr * 255.0).round().astype(np.uint8))


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """PSNR between two HxWx3 uint8 arrays."""
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse < 1e-10:
        return 100.0
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Simple mean-based SSIM estimate (full SSIM needs scikit-image)."""
    try:
        from skimage.metrics import structural_similarity as ssim_sk
        return float(ssim_sk(img1, img2, channel_axis=2, data_range=255))
    except ImportError:
        a = img1.astype(np.float32)
        b = img2.astype(np.float32)
        mu_a, mu_b = a.mean(), b.mean()
        s_a, s_b = a.std(), b.std()
        s_ab = np.mean((a - mu_a) * (b - mu_b))
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        return float(
            (2 * mu_a * mu_b + c1) * (2 * s_ab + c2)
            / ((mu_a**2 + mu_b**2 + c1) * (s_a**2 + s_b**2 + c2))
        )


def make_split_comparison(
    orig: Image.Image, enh: Image.Image, split_pct: int, divider_color=(255, 220, 60)
) -> Image.Image:
    orig_np = np.array(orig.convert("RGB"))
    enh_np  = np.array(enh.convert("RGB").resize(orig.size, Image.BICUBIC))
    h, w    = orig_np.shape[:2]
    cut     = int(round(w * split_pct / 100.0))
    merged  = enh_np.copy()
    merged[:, :cut] = orig_np[:, :cut]
    if 1 <= cut < w - 1:
        merged[:, cut - 2 : cut + 2] = divider_color
    # Add labels
    out_img = Image.fromarray(merged)
    draw = ImageDraw.Draw(out_img)
    label_h = max(18, h // 20)
    try:
        font = ImageFont.truetype("arial.ttf", label_h)
    except Exception:
        font = ImageFont.load_default()
    draw.text((6, 4), "ORIGINAL", fill=(255, 220, 60), font=font)
    draw.text((cut + 6, 4), "ENHANCED", fill=(80, 220, 100), font=font)
    return out_img


def _pil_to_data_uri(pil: Image.Image) -> str:
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=96, subsampling=0)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def render_curtain_comparator(orig_pil: Image.Image, enh_pil: Image.Image, res_tag: str = "4K UHD"):
    """Render a smooth 60fps mouse/touch draggable Before/After curtain comparator via HTML5/CSS/JS."""
    disp_enh = resize_for_display(enh_pil, 1920)
    disp_orig = orig_pil.resize(disp_enh.size, Image.LANCZOS)
    w, h = disp_enh.size
    orig_uri = _pil_to_data_uri(disp_orig)
    enh_uri = _pil_to_data_uri(disp_enh)

    html_code = f"""
    <!DOCTYPE html><html><head><style>
        html, body {{ margin:0; padding:0; background:transparent; overflow:hidden; width:100%; height:100%; }}
    </style></head><body>
    <div id="curtain-wrap" style="
        position:relative; width:100%; height:100%;
        overflow:hidden; border-radius:18px;
        border:1px solid rgba(255,255,255,0.28);
        box-shadow:0 20px 55px rgba(0,0,0,0.6), 0 0 30px rgba(56,189,248,0.14);
        user-select:none; touch-action:none; cursor:ew-resize; background:#050816;">
        <img src="{enh_uri}" draggable="false" style="
            position:absolute; inset:0; width:100%; height:100%; object-fit:contain; pointer-events:none;" />
        <div id="orig-layer" style="
            position:absolute; inset:0; width:100%; height:100%; overflow:hidden;
            clip-path:inset(0 50% 0 0); pointer-events:none;">
            <img src="{orig_uri}" draggable="false" style="
                position:absolute; inset:0; width:100%; height:100%; object-fit:contain; pointer-events:none;" />
        </div>
        <div style="position:absolute; top:14px; left:16px; padding:6px 14px; border-radius:999px;
            background:rgba(15,23,42,0.72); backdrop-filter:blur(12px);
            border:1px solid rgba(255,255,255,0.28); color:#f8fafc;
            font:700 12px 'Plus Jakarta Sans',sans-serif; letter-spacing:0.5px; pointer-events:none;">
            🌑 DARK ORIGINAL
        </div>
        <div style="position:absolute; top:14px; right:16px; padding:6px 14px; border-radius:999px;
            background:linear-gradient(135deg,rgba(56,189,248,0.35),rgba(168,85,247,0.35));
            backdrop-filter:blur(12px); border:1px solid rgba(255,255,255,0.38); color:#ffffff;
            font:700 12px 'Plus Jakarta Sans',sans-serif; letter-spacing:0.5px; pointer-events:none;">
            ✨ {res_tag} ENHANCED
        </div>
        <div id="curtain-bar" style="
            position:absolute; top:0; bottom:0; left:50%; width:3px;
            background:linear-gradient(180deg,#38bdf8,#fde68a,#f472b6);
            box-shadow:0 0 18px rgba(125,211,252,0.95); transform:translateX(-50%); pointer-events:none;">
            <div style="position:absolute; top:50%; left:50%; transform:translate(-50%,-50%);
                width:44px; height:44px; border-radius:50%;
                background:rgba(255,255,255,0.22); backdrop-filter:blur(16px);
                border:2px solid rgba(255,255,255,0.85); color:#ffffff;
                display:flex; align-items:center; justify-content:center;
                font:800 13px sans-serif; box-shadow:0 6px 24px rgba(0,0,0,0.45);">
                ◀ ▶
            </div>
        </div>
    </div>
    <script>
    (function() {{
        const wrap = document.getElementById('curtain-wrap');
        const orig = document.getElementById('orig-layer');
        const bar  = document.getElementById('curtain-bar');
        let dragging = false;
        function update(clientX) {{
            const rect = wrap.getBoundingClientRect();
            let pct = ((clientX - rect.left) / Math.max(rect.width, 1)) * 100;
            pct = Math.max(0, Math.min(100, pct));
            orig.style.clipPath = 'inset(0 ' + (100 - pct).toFixed(2) + '% 0 0)';
            bar.style.left = pct.toFixed(2) + '%';
        }}
        wrap.addEventListener('pointerdown', e => {{ dragging = true; wrap.setPointerCapture(e.pointerId); update(e.clientX); }});
        wrap.addEventListener('pointermove', e => {{ if (dragging) update(e.clientX); }});
        wrap.addEventListener('pointerup',   e => {{ dragging = false; }});
        wrap.addEventListener('pointercancel',() => {{ dragging = false; }});
    }})();
    </script>
    </body></html>
    """
    approx_px = int(min(620, max(360, 920 * (h / max(w, 1)) + 12)))
    components.html(html_code, height=approx_px)


def render_loupe_inspector(orig_pil: Image.Image, enh_pil: Image.Image):
    """60fps interactive 3.0x circular magnifying lens for inspecting 4K clarity."""
    disp_enh = resize_for_display(enh_pil, 2560)
    w, h = disp_enh.size
    enh_uri = _pil_to_data_uri(disp_enh)
    approx_px = int(min(620, max(360, 900 * (h / max(w, 1)) + 20)))

    html_code = f"""
    <!DOCTYPE html><html><head><style>
        html, body {{ margin:0; padding:0; background:transparent; overflow:hidden; width:100%; height:100%;
            font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }}
    </style></head><body>
    <div id="loupe-box" style="position:relative; width:100%; height:100%; overflow:hidden; border-radius:18px;
        border:1px solid rgba(255,255,255,0.28); background:#050816; cursor:crosshair;">
        <img id="base-img" src="{enh_uri}" draggable="false" style="
            position:absolute; inset:0; width:100%; height:100%; object-fit:contain; pointer-events:none;" />
        <div style="position:absolute; top:14px; left:16px; padding:6px 14px; border-radius:999px;
            background:rgba(15,23,42,0.75); backdrop-filter:blur(12px);
            border:1px solid rgba(255,255,255,0.28); color:#e2e8f0; font-size:12px; font-weight:700; pointer-events:none;">
            🔍 Move mouse over image to inspect 3× 4K Detail
        </div>
        <div id="lens" style="display:none; position:absolute; width:190px; height:190px; border-radius:50%;
            border:2.5px solid rgba(125,211,252,0.92); box-shadow:0 14px 40px rgba(0,0,0,0.7), 0 0 24px rgba(56,189,248,0.4);
            pointer-events:none; overflow:hidden; transform:translate(-50%,-50%);
            background-image:url('{enh_uri}'); background-repeat:no-repeat;">
            <div style="position:absolute; bottom:8px; left:50%; transform:translateX(-50%);
                background:rgba(15,23,42,0.82); color:#7dd3fc; font-size:10.5px; font-weight:800;
                padding:2px 9px; border-radius:999px; border:1px solid rgba(125,211,252,0.4);">
                3.0× 4K LOUPE
            </div>
        </div>
    </div>
    <script>
    (function() {{
        const box = document.getElementById('loupe-box');
        const img = document.getElementById('base-img');
        const lens = document.getElementById('lens');
        const zoom = 3.0;
        function move(cx, cy) {{
            const bRect = box.getBoundingClientRect();
            const iw = img.naturalWidth || 1, ih = img.naturalHeight || 1;
            const scale = Math.min(bRect.width / iw, bRect.height / ih);
            const rw = iw * scale, rh = ih * scale;
            const ox = (bRect.width - rw) / 2, oy = (bRect.height - rh) / 2;
            const x = cx - bRect.left, y = cy - bRect.top;
            if (x < ox || x > ox + rw || y < oy || y > oy + rh) {{ lens.style.display = 'none'; return; }}
            lens.style.display = 'block';
            lens.style.left = x + 'px';
            lens.style.top = y + 'px';
            const rx = (x - ox) / rw, ry = (y - oy) / rh;
            lens.style.backgroundSize = (rw * zoom) + 'px ' + (rh * zoom) + 'px';
            lens.style.backgroundPosition = (-(rx * rw * zoom - 95)) + 'px ' + (-(ry * rh * zoom - 95)) + 'px';
        }}
        box.addEventListener('pointermove', e => move(e.clientX, e.clientY));
        box.addEventListener('pointerdown', e => move(e.clientX, e.clientY));
        box.addEventListener('pointerleave', () => {{ lens.style.display = 'none'; }});
    }})();
    </script>
    </body></html>
    """
    components.html(html_code, height=approx_px)


def build_luminance_histogram_svg(orig_np: np.ndarray, enh_np: np.ndarray) -> str:
    """Fast frosted-glass inline SVG comparing Original vs Enhanced luminance distribution."""
    lum_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    orig_l = np.clip((orig_np @ lum_w), 0, 255)
    enh_l = np.clip((enh_np @ lum_w), 0, 255)
    bins = 48
    h_orig, _ = np.histogram(orig_l, bins=bins, range=(0, 255), density=True)
    h_enh, _ = np.histogram(enh_l, bins=bins, range=(0, 255), density=True)
    max_v = max(float(h_orig.max()), float(h_enh.max()), 1e-6)

    w_svg, h_svg, pad = 760, 230, 24
    plot_w, plot_h = w_svg - 2 * pad, h_svg - 2 * pad - 18

    def _pts(hist):
        pts = [f"{pad:.1f},{pad + plot_h:.1f}"]
        for idx, val in enumerate(hist):
            x = pad + (idx / (bins - 1)) * plot_w
            y = pad + plot_h - (float(val) / max_v) * plot_h
            pts.append(f"{x:.1f},{y:.1f}")
        pts.append(f"{pad + plot_w:.1f},{pad + plot_h:.1f}")
        return " ".join(pts)

    return f"""
    <div style="background:linear-gradient(145deg,rgba(255,255,255,0.08),rgba(255,255,255,0.02));
        backdrop-filter:blur(20px); border:1px solid rgba(255,255,255,0.18);
        border-radius:18px; padding:16px 20px; margin-top:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <span style="color:#f8fafc;font-weight:700;font-size:14px;">📊 Luminance Distribution (Dark Shadows → Bright Daylight)</span>
            <span style="font-size:12px;color:#cbd5e1;">
                <span style="color:#f43f5e;">■ Original Low-Light</span> &nbsp;&nbsp;
                <span style="color:#38bdf8;">■ 4K Enhanced Output</span>
            </span>
        </div>
        <svg viewBox="0 0 {w_svg} {h_svg}" width="100%" style="display:block;">
            <defs>
                <linearGradient id="gOrig" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="#f43f5e" stop-opacity="0.55"/>
                    <stop offset="100%" stop-color="#f43f5e" stop-opacity="0.05"/>
                </linearGradient>
                <linearGradient id="gEnh" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.60"/>
                    <stop offset="100%" stop-color="#a855f7" stop-opacity="0.06"/>
                </linearGradient>
            </defs>
            <line x1="{pad}" y1="{pad + plot_h}" x2="{pad + plot_w}" y2="{pad + plot_h}" stroke="rgba(255,255,255,0.22)" stroke-width="1"/>
            <polygon points="{_pts(h_orig)}" fill="url(#gOrig)" stroke="#fb7185" stroke-width="2"/>
            <polygon points="{_pts(h_enh)}" fill="url(#gEnh)" stroke="#38bdf8" stroke-width="2.2"/>
            <text x="{pad}" y="{h_svg - 6}" fill="#94a3b8" font-size="11">0 (Pitch Black)</text>
            <text x="{w_svg // 2 - 28}" y="{h_svg - 6}" fill="#94a3b8" font-size="11">128 (Midtones)</text>
            <text x="{pad + plot_w - 75}" y="{h_svg - 6}" fill="#94a3b8" font-size="11">255 (Bright)</text>
        </svg>
    </div>
    """


def resize_for_display(pil: Image.Image, max_side: int = 800) -> Image.Image:
    w, h = pil.size
    if max(w, h) <= max_side:
        return pil
    scale = max_side / float(max(w, h))
    return pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)


def resize_for_processing(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    if max(w, h) <= max_side:
        return pil
    scale = max_side / float(max(w, h))
    return pil.resize(
        (max(8, int(round(w * scale))), max(8, int(round(h * scale)))), Image.LANCZOS
    )


def upscale_to_hd_crisp(
    pil: Image.Image,
    target_long_side: int = 1920,
    clarity: float = 0.40,
    noise_level: Optional[float] = None,
    rl_iters: int = 2,
    n_ibp: int = 2,
) -> Image.Image:
    """Upscale images cleanly to HD/4K via Richardson-Lucy optical de-blur and
    progressive 2x Iterative Back-Projection (IBP) super-sampling.
    """
    w, h = pil.size
    long_side = max(w, h)
    if target_long_side <= 0 or long_side >= target_long_side:
        return pil

    target_scale = target_long_side / float(long_side)
    target_size = (max(8, int(round(w * target_scale))), max(8, int(round(h * target_scale))))

    try:
        import cv2
        cur = np.array(pil.convert("RGB"), dtype=np.float32) / np.float32(255.0)
        nl = _estimate_noise_mad(_luma_f32(cur)) if noise_level is None else float(noise_level)

        if rl_iters > 0 and clarity > 0.05:
            y0 = np.clip(_luma_f32(cur), 1e-4, 1.0).astype(np.float32)
            y_deblur = _richardson_lucy_y(y0, sigma=0.58, n_iter=rl_iters, noise_level=nl)
            cur = _apply_luma_ratio_safe(cur, y_deblur, y0, min_ratio=0.84, max_ratio=1.20)

        if n_ibp > 0:
            cw, ch = w, h
            tw, th = target_size
            while max(cw, ch) < target_long_side:
                prev = cur
                pw, ph = cw, ch
                if max(cw, ch) * 2.0 < target_long_side:
                    cw *= 2
                    ch *= 2
                else:
                    cw, ch = tw, th

                up_pil = Image.fromarray((np.clip(prev, 0, 1) * 255.0).round().astype(np.uint8)).resize(
                    (cw, ch), Image.BICUBIC
                )
                cur = np.array(up_pil, dtype=np.float32) / np.float32(255.0)

                y_prev_ref = _luma_f32(prev)
                y_cur = np.clip(_luma_f32(cur), 1e-4, 1.0).astype(np.float32)
                step_iters = n_ibp if max(cw, ch) <= 2048 else 1
                for _ in range(step_iters):
                    y_down = cv2.resize(y_cur, (pw, ph), interpolation=cv2.INTER_AREA)
                    err_lr = (y_prev_ref - y_down).astype(np.float32)
                    err_hr = cv2.resize(err_lr, (cw, ch), interpolation=cv2.INTER_CUBIC)
                    y_cur = np.clip(y_cur + np.float32(0.65) * err_hr, 0.0, 1.0).astype(np.float32)

                cur = _apply_luma_ratio_safe(cur, y_cur, _luma_f32(cur), min_ratio=0.80, max_ratio=1.25)
        else:
            up_pil = Image.fromarray((np.clip(cur, 0, 1) * 255.0).round().astype(np.uint8)).resize(
                target_size, Image.BICUBIC
            )
            cur = np.array(up_pil, dtype=np.float32) / np.float32(255.0)

        hd_f = _apply_hd_clarity_tanh(
            cur, clarity=clarity, scale_factor=min(target_scale, 2.5), noise_level=nl
        )
        return Image.fromarray((np.clip(hd_f, 0, 1) * 255.0).round().astype(np.uint8))
    except ImportError:
        from PIL import ImageFilter
        up = pil.resize(target_size, Image.BICUBIC)
        return up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=75, threshold=3))
    except (MemoryError, RuntimeError):
        from PIL import ImageFilter
        up = pil.resize(target_size, Image.BICUBIC)
        return up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=75, threshold=3))


def pil_to_bytes(pil: Image.Image, fmt="PNG") -> bytes:
    buf = io.BytesIO()
    fmt_u = fmt.upper()
    if fmt_u == "PNG":
        pil.save(buf, format="PNG", compress_level=1)
    elif fmt_u in ("JPG", "JPEG"):
        pil.convert("RGB").save(buf, format="JPEG", quality=98, subsampling=0)
    else:
        pil.save(buf, format=fmt)
    return buf.getvalue()


def make_zip(entries: list[tuple[str, bytes]]) -> bytes:
    """entries: list of (filename, bytes)"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


def device_badge_html(device_str: str) -> str:
    if device_str == "cuda":
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "CUDA GPU"
        return f'<span class="badge badge-green">🟢 GPU · {name}</span>'
    return '<span class="badge badge-blue">🔵 CPU</span>'


def checkpoint_badge_html(loaded: bool) -> str:
    if loaded:
        return '<span class="badge badge-green">✅ Checkpoint Loaded</span>'
    return '<span class="badge badge-red">⚠️ No Checkpoint (init weights)</span>'


LIGHT_PRESETS = {
    "Balanced HD (Natural)": {
        "light_boost": 0.85,
        "exposure_ev": 0.50,
        "shadow_lift": 1.2,
        "clarity": 0.40,
        "clahe_clip": 1.6,
        "saturation": 1.15,
        "warmth": 0.0,
        "contrast": 0.14,
    },
    "Bright Studio Light ☀️": {
        "light_boost": 1.35,
        "exposure_ev": 0.95,
        "shadow_lift": 1.6,
        "clarity": 0.45,
        "clahe_clip": 1.8,
        "saturation": 1.18,
        "warmth": 0.05,
        "contrast": 0.16,
    },
    "Extreme Night Rescue 🔥": {
        "light_boost": 1.85,
        "exposure_ev": 1.45,
        "shadow_lift": 2.2,
        "clarity": 0.45,
        "clahe_clip": 2.0,
        "saturation": 1.20,
        "warmth": 0.05,
        "contrast": 0.18,
    },
}


OUTPUT_RES_MAP = {
    "4K UHD (3840px Crisp)": 3840,
    "Full HD (1920px)": 1920,
    "Native Resolution": 0,
}

SUPER_SAMPLE_MAP = {
    "HD Super-Sample (2× IBP + De-Blur)": (2, 2),
    "Ultra 4× Super-Sample (Max HD)": (4, 3),
    "Fast Standard (1× Bicubic)": (0, 0),
}


def _hann2d(h: int, w: int, device: torch.device) -> torch.Tensor:
    """Separable 2D Hann blending window [1, 1, H, W] for seamless overlap-tiled inference."""
    wy = torch.hann_window(max(h, 2), periodic=False, device=device, dtype=torch.float32).clamp(min=1e-3)
    wx = torch.hann_window(max(w, 2), periodic=False, device=device, dtype=torch.float32).clamp(min=1e-3)
    return (wy[:h].unsqueeze(1) * wx[:w].unsqueeze(0)).unsqueeze(0).unsqueeze(0)


def _forward_tiled(
    model: torch.nn.Module, inp: torch.Tensor, tile: int = 512, overlap: int = 64
) -> dict:
    """Zero-OOM overlap-tiled Deep forward pass with cosine Hann window blending."""
    import torch.nn.functional as F

    _, _, h, w = inp.shape
    th = min(tile, h)
    tw = min(tile, w)
    pad_h = (32 - (th % 32)) % 32
    pad_w = (32 - (tw % 32)) % 32
    if h <= tile and w <= tile and pad_h == 0 and pad_w == 0:
        out = model(inp, return_dict=True)
        res = {"enhanced": out["enhanced"].detach()}
        if "illumination_map" in out:
            res["illumination_map"] = out["illumination_map"].detach()
        return res

    stride = max(tile - overlap, 64)
    ys = [0] if h <= th else sorted(set(list(range(0, h - th, stride)) + [h - th]))
    xs = [0] if w <= tw else sorted(set(list(range(0, w - tw, stride)) + [w - tw]))

    acc_enh = torch.zeros((1, inp.shape[1], h, w), device=inp.device, dtype=torch.float32)
    acc_ill: Optional[torch.Tensor] = None
    w_sum = torch.zeros((1, 1, h, w), device=inp.device, dtype=torch.float32)

    for y0 in ys:
        y1 = min(y0 + th, h)
        for x0 in xs:
            x1 = min(x0 + tw, w)
            patch = inp[:, :, y0:y1, x0:x1]
            ph, pw = patch.shape[-2], patch.shape[-1]
            p_b = (32 - (ph % 32)) % 32
            p_r = (32 - (pw % 32)) % 32
            if p_b > 0 or p_r > 0:
                pad_mode = "reflect" if (ph > p_b and pw > p_r) else "replicate"
                patch = F.pad(patch, (0, p_r, 0, p_b), mode=pad_mode)
            out = model(patch, return_dict=True)
            enh_p = out["enhanced"][:, :, :ph, :pw].detach().float()
            win = _hann2d(ph, pw, inp.device)
            acc_enh[:, :, y0:y1, x0:x1] += enh_p * win
            if "illumination_map" in out:
                ill_p = out["illumination_map"][:, :, :ph, :pw].detach().float()
                if acc_ill is None:
                    acc_ill = torch.zeros((1, ill_p.shape[1], h, w), device=inp.device, dtype=torch.float32)
                acc_ill[:, :, y0:y1, x0:x1] += ill_p * win
            w_sum[:, :, y0:y1, x0:x1] += win

    out_dict = {"enhanced": (acc_enh / w_sum.clamp(min=1e-6)).clamp(0.0, 1.0)}
    if acc_ill is not None:
        out_dict["illumination_map"] = (acc_ill / w_sum.clamp(min=1e-6)).clamp(0.0, 1.0)
    return out_dict


def _forward_tta_4x(
    model: torch.nn.Module, inp: torch.Tensor, use_tiled: bool = False
) -> dict:
    """4x geometric flip self-ensemble TTA reducing neural artifacts and boosting PSNR."""
    flip_axes_list: list[list[int]] = [[], [-1], [-2], [-2, -1]]
    acc_enh = None
    acc_ill = None
    for axes in flip_axes_list:
        x_t = torch.flip(inp, dims=axes) if axes else inp
        out_t = _forward_tiled(model, x_t) if use_tiled else model(x_t, return_dict=True)
        e_t = torch.flip(out_t["enhanced"].detach().float(), dims=axes) if axes else out_t["enhanced"].detach().float()
        acc_enh = e_t if acc_enh is None else (acc_enh + e_t)
        if "illumination_map" in out_t:
            i_t = (
                torch.flip(out_t["illumination_map"].detach().float(), dims=axes)
                if axes
                else out_t["illumination_map"].detach().float()
            )
            acc_ill = i_t if acc_ill is None else (acc_ill + i_t)
    res = {"enhanced": (acc_enh / 4.0).clamp(0.0, 1.0)}
    if acc_ill is not None:
        res["illumination_map"] = (acc_ill / 4.0).clamp(0.0, 1.0)
    return res


def _forward_smart(
    model: torch.nn.Module, inp: torch.Tensor, use_tta: bool = False
) -> dict:
    """Run memory-safe Deep inference with automatic overlap-tiling and optional 4x TTA."""
    with torch.inference_mode():
        h, w = inp.shape[-2], inp.shape[-1]
        need_tile = max(h, w) > 768 or (h % 32 != 0) or (w % 32 != 0)
        if use_tta:
            return _forward_tta_4x(model, inp, use_tiled=need_tile)
        if need_tile:
            return _forward_tiled(model, inp, tile=512, overlap=64)
        return model(inp, return_dict=True)


def _adjust_deep_tone_and_detail(
    nn_f: np.ndarray,
    light_boost: float,
    exposure_ev: float,
    shadow_lift: float,
    clarity: float,
    saturation: float,
    warmth: float,
    contrast: float,
) -> np.ndarray:
    """Apply responsive highlight-safe sidebar slider tuning on Deep output when non-default."""
    is_default = (
        abs(light_boost - 0.85) <= 0.015
        and abs(exposure_ev - 0.50) <= 0.015
        and abs(shadow_lift - 1.2) <= 0.05
        and abs(clarity - 0.40) <= 0.015
        and abs(saturation - 1.15) <= 0.015
        and abs(warmth) <= 0.01
        and abs(contrast - 0.14) <= 0.015
    )
    if is_default:
        return nn_f

    cur = nn_f.astype(np.float32, copy=False)
    boost_delta = 0.55 * (light_boost - 0.85) + 0.30 * (exposure_ev - 0.50) + 0.15 * (shadow_lift - 1.2)
    if abs(boost_delta) > 0.02:
        y = np.clip(_luma_f32(cur), 1e-4, 1.0).astype(np.float32)
        if boost_delta > 0.0:
            gamma_p = np.float32(max(0.62, 1.0 - 0.24 * boost_delta))
            y_pow = np.power(y, gamma_p).astype(np.float32)
            sky_prot = _smoothstep_f32(0.012, 0.055, y)
            hl_fade = (np.float32(1.0) - np.float32(0.72) * _smoothstep_f32(0.55, 0.94, y)).astype(np.float32)
            fill = np.float32(0.06 * min(boost_delta, 1.2)) * (np.float32(1.0) - y) * sky_prot
            y_tgt = np.clip(y + (y_pow + fill - y) * hl_fade, 0.0, 1.0).astype(np.float32)
            cur = _apply_luma_ratio_safe(cur, y_tgt, y, min_ratio=0.95, max_ratio=1.90)
        else:
            scale = np.float32(max(0.55, 1.0 + 0.30 * boost_delta))
            y_tgt = np.clip(y * scale, 0.0, 1.0).astype(np.float32)
            cur = _apply_luma_ratio_safe(cur, y_tgt, y, min_ratio=0.50, max_ratio=1.05)

    if abs(saturation - 1.15) > 0.02 or abs(warmth) > 0.01 or abs(contrast - 0.14) > 0.02:
        cur = _classical_enhancer._tone_and_color(
            cur,
            saturation=1.0 + (saturation - 1.15),
            warmth=warmth,
            contrast=(contrast - 0.14) * 1.1,
        )

    if clarity > 0.42:
        cur = _apply_hd_clarity_tanh(
            cur,
            clarity=clarity - 0.35,
            scale_factor=1.0,
            noise_level=_estimate_noise_mad(_luma_f32(cur)),
        )
    return np.clip(cur, 0.0, 1.0).astype(np.float32)


@st.cache_data(max_entries=3, show_spinner=False)
def _cached_4k_png_bytes(enh_png_bytes: bytes, clarity: float) -> tuple[bytes, tuple[int, int]]:
    """Cache crisp 4K UHD upscaled PNG bytes so tab re-renders remain instant."""
    enh_img = Image.open(io.BytesIO(enh_png_bytes)).convert("RGB")
    uhd_img = upscale_to_hd_crisp(enh_img, target_long_side=3840, clarity=clarity)
    return pil_to_bytes(uhd_img, fmt="PNG"), uhd_img.size


def _infer_kwargs(tune: dict) -> dict:
    """Map sidebar tuning dictionary into keyword args for run_inference_cached."""
    return {
        "mode": tune["mode"],
        "light_boost": tune["light_boost"],
        "exposure_ev": tune["exposure_ev"],
        "shadow_lift": tune["shadow_lift"],
        "clahe_clip": tune["clahe_clip"],
        "denoise": tune["denoise"],
        "saturation": tune["saturation"],
        "clarity": tune["clarity"],
        "warmth": tune["warmth"],
        "contrast": tune["contrast"],
        "full_res": tune["full_res"],
        "output_res": tune["output_res"],
        "super_sample": tune["super_sample"],
        "use_tta": tune.get("use_tta", False),
        "use_isp_finish": tune.get("use_isp_finish", True),
        "use_anti_block": tune.get("use_anti_block", False),
    }


@st.cache_data(max_entries=6, show_spinner=False)
def run_inference_cached(
    image_bytes: bytes,
    config: str,
    ckpt_path: Optional[str],
    device_str: str,
    max_side: int,
    mode: str = "auto",   # "auto" | "classical" | "deep"
    light_boost: float = 0.85,
    exposure_ev: float = 0.50,
    shadow_lift: float = 1.2,
    clahe_clip: float = 1.6,
    denoise: bool = True,
    saturation: float = 1.15,
    clarity: float = 0.40,
    warmth: float = 0.0,
    contrast: float = 0.14,
    full_res: bool = True,
    output_res: str = "4K UHD (3840px Crisp)",
    super_sample: str = "HD Super-Sample (2× IBP + De-Blur)",
    use_tta: bool = False,
    use_isp_finish: bool = True,
    use_anti_block: bool = False,
) -> dict:
    """Cached EXIF-safe inference preserving original high-res camera detail cleanly."""
    pil = _open_rgb_oriented(io.BytesIO(image_bytes))
    target_px = OUTPUT_RES_MAP.get(output_res, 3840)
    rl_iters, n_ibp = SUPER_SAMPLE_MAP.get(super_sample, (2, 2))

    # Scene-aware smart dispatch:
    # Deep HybridMIRNet excels on true dark scenes with near-zero black levels (p05 < 0.08).
    # Hazy/matte raised-pedestal landscapes (p05 >= 0.08 & min(RGB) > 0.055) and bright-sky HDR scenes
    # route cleanly to our detail-preserving HDR engine (never fogged out by Deep D).
    arr_probe = np.array(pil, dtype=np.float32) / np.float32(255.0)
    lum_probe = _luma_f32(arr_probe)
    max_rgb_probe = np.max(arr_probe, axis=2)
    min_rgb_p02 = float(np.percentile(np.min(arr_probe, axis=2), 2))
    mean_lum_in = float(lum_probe.mean())
    p05_lum_in = float(np.percentile(lum_probe, 5))
    p10_lum_in = float(np.percentile(lum_probe, 10))
    p25_lum_in = float(np.percentile(lum_probe, 25))
    p95_lum_in = float(np.percentile(lum_probe, 95))
    p99_max_in = float(np.percentile(max_rgb_probe, 99))
    is_matte_fade_in = (p05_lum_in >= 0.08) and (min_rgb_p02 > 0.055) and (p25_lum_in < 0.30) and (float(np.std(lum_probe)) > 0.012)
    is_truly_dark = (not is_matte_fade_in) and (mean_lum_in < 0.25) and (p95_lum_in < 0.68)
    is_backlit_hdr = (p99_max_in > 0.72) and (p95_lum_in > 0.32) and (p25_lum_in < 0.16)
    has_night_sky = is_backlit_hdr and (p10_lum_in < 0.015)
    del arr_probe, lum_probe, max_rgb_probe

    effective_mode = mode
    if mode == "auto":
        effective_mode = "deep" if (is_truly_dark and not is_backlit_hdr and ckpt_path and Path(ckpt_path).is_file()) else "classical"

    # Keep FULL native resolution up to 4096px in Classical/Auto unless user disables Preserve Full HD
    if effective_mode == "classical":
        proc = resize_for_processing(pil, 4096) if full_res else resize_for_processing(pil, max_side)
        will_upscale = target_px > 0 and max(proc.size) < target_px
        result = _classical_enhancer.enhance(
            proc,
            light_boost=light_boost,
            exposure_ev=exposure_ev,
            shadow_lift=shadow_lift,
            clahe_clip=clahe_clip,
            denoise=denoise,
            saturation=saturation,
            clarity=clarity,
            warmth=warmth,
            contrast=contrast,
            apply_sharpen=not will_upscale,
            rl_iters=0 if will_upscale else rl_iters,
        )
        t_up0 = time.perf_counter()
        if will_upscale:
            result["enhanced_pil"] = upscale_to_hd_crisp(
                result["enhanced_pil"],
                target_long_side=target_px,
                clarity=clarity,
                noise_level=result.get("noise_level"),
                rl_iters=rl_iters,
                n_ibp=n_ibp,
            )
        t_up1 = time.perf_counter()
        result["infer_ms"] += (t_up1 - t_up0) * 1000.0
        result["original_pil"] = proc
        result["proc_size"]    = result["enhanced_pil"].size
        res_tag = "4K UHD" if target_px >= 3840 else ("Full HD" if target_px >= 1920 else "Native")
        prefix = "Auto Smart · Detail-Preserving HDR" if mode == "auto" else "Retinex + Detail Preserve"
        result["mode_used"]    = f"{prefix} + {res_tag}"
        return result

    proc_native = resize_for_processing(pil, 4096) if full_res else resize_for_processing(pil, max_side)
    proc = resize_for_processing(proc_native, max_side)

    # ── Deep model inference (Hybrid MIRNet / A / B / C / D) ──────────
    model, total_params, loaded_ckpt = load_model(config, ckpt_path, device_str)
    inp = tensor_from_pil(proc).to(device_str)
    t0 = time.perf_counter()
    out_dict = _forward_smart(model, inp, use_tta=use_tta)
    if device_str == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    nn_pil = pil_from_tensor(out_dict["enhanced"])
    in_f = np.array(proc, dtype=np.float32) / np.float32(255.0)
    nn_f = np.array(nn_pil, dtype=np.float32) / np.float32(255.0)
    lum_p = _luma_f32(in_f)
    max_in = np.max(in_f, axis=2).astype(np.float32)
    peak_in = np.maximum(lum_p, np.float32(0.88) * max_in).astype(np.float32)

    # Apply zero-training Adaptive ISP Finish (ExpGate + Y-Tone + Mertens) for balanced brightness & highlight recovery
    if use_isp_finish:
        try:
            from isp_finish import adaptive_isp_finish
            nn_f = adaptive_isp_finish(
                nn_f,
                in_f,
                use_exp_gate=True,
                use_tone_map=True,
                use_mertens=True,
                use_denoise_detail=False,
                use_chroma_denoise=False,
                use_edge_crisp=True,
                use_anti_block=use_anti_block,
                use_auto_deblock=True,
            )
        except Exception:
            pass
    # Legacy guard only when Adaptive ISP Finish is turned off
    elif not is_truly_dark:
        hl_mask = _smoothstep_f32(0.38, 0.72, peak_in)[:, :, None]
        safe_f = (nn_f * (np.float32(1.0) - hl_mask) + in_f * hl_mask).astype(np.float32)
        y_safe = _luma_f32(safe_f)
        y_floor = np.maximum(y_safe, lum_p)
        nn_f = _apply_luma_ratio_safe(safe_f, y_floor, _luma_f32(safe_f), min_ratio=1.0, max_ratio=2.0)
    elif is_backlit_hdr:
        # Blend mid-to-bright glow zones smoothly toward monotonic HDR roll-off so LOL-trained nets never solarize lamp walls
        hl_mask = _smoothstep_f32(0.28, 0.72, max_in)[:, :, None] * np.float32(0.88)
        hl_ref = np.clip(in_f * (np.float32(1.22) - np.float32(0.22) * max_in[:, :, None]), 0.0, 0.98).astype(np.float32)
        nn_f = (nn_f * (np.float32(1.0) - hl_mask) + np.maximum(nn_f, hl_ref) * np.float32(0.35) * hl_mask + hl_ref * np.float32(0.65) * hl_mask).astype(np.float32)
        # Subtle detail preservation on backlit scenes without ringing
        e_in = _edge_confidence(lum_p, sigma=0.75, gain=4.5, threshold=0.035)
        det_in = (lum_p - _guided_filter_f32(lum_p, lum_p, radius=2, eps=0.003)).astype(np.float32)
        y_cur_b = _luma_f32(nn_f)
        y_det_b = np.clip(y_cur_b + det_in * e_in * np.float32(0.14), 0.0, 1.0).astype(np.float32)
        nn_f = _apply_luma_ratio_safe(nn_f, y_det_b, y_cur_b, min_ratio=0.90, max_ratio=1.12)

    nn_f = _adjust_deep_tone_and_detail(
        nn_f,
        light_boost=light_boost,
        exposure_ev=exposure_ev,
        shadow_lift=shadow_lift,
        clarity=clarity,
        saturation=saturation,
        warmth=warmth,
        contrast=contrast,
    )
    if has_night_sky:
        try:
            import cv2
            sig_sky = max(2.5, min(lum_p.shape[:2]) / 130.0)
            y_sm = cv2.GaussianBlur(lum_p, (0, 0), sigmaX=sig_sky)
        except ImportError:
            y_sm = lum_p
        sky_anchor = (
            _smoothstep_f32(0.042, 0.010, y_sm)
            * _smoothstep_f32(0.065, 0.015, max_in)
            * np.float32(0.95)
        )[:, :, None]
        nn_f = (nn_f * (np.float32(1.0) - sky_anchor) + (in_f * np.float32(0.45)) * sky_anchor).astype(np.float32)
    enh_pil = Image.fromarray((np.clip(nn_f, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    del in_f, nn_f, lum_p, max_in, peak_in

    # Preserve original Hi-Res micro-detail when full camera input exceeds max_side
    if proc_native.size != proc.size:
        nat_f = np.array(proc_native, dtype=np.float32) / np.float32(255.0)
        up_f = np.array(enh_pil.resize(proc_native.size, Image.BICUBIC), dtype=np.float32) / np.float32(255.0)
        y_nat = _luma_f32(nat_f)
        y_up = _luma_f32(up_f)
        edge_nat = _edge_confidence(y_nat, sigma=0.75, gain=5.4, threshold=0.020)
        nat_detail = (y_nat - _guided_filter_f32(y_nat, y_nat, radius=3, eps=0.0020)).astype(np.float32)
        y_fused = np.clip(y_up + nat_detail * edge_nat * np.float32(0.90), 0.0, 1.0).astype(np.float32)
        fused_f = _apply_luma_ratio_safe(up_f, y_fused, y_up, min_ratio=0.78, max_ratio=1.28)
        enh_pil = Image.fromarray((np.clip(fused_f, 0.0, 1.0) * 255.0).round().astype(np.uint8))
        del nat_f, up_f, y_nat, y_up, edge_nat, nat_detail, y_fused, fused_f
    if target_px > 0 and max(enh_pil.size) < target_px:
        enh_pil = upscale_to_hd_crisp(
            enh_pil, target_long_side=target_px, clarity=clarity, rl_iters=rl_iters, n_ibp=n_ibp
        )
    illum_arr = None
    if "illumination_map" in out_dict:
        illum = out_dict["illumination_map"].squeeze().cpu().numpy()
        illum_arr = (np.clip(illum, 0, 1) * 255).round().astype(np.uint8)
    del inp, out_dict
    gc.collect()
    tta_tag = " · 4×TTA" if use_tta else ""
    isp_tag = " · ISP" if use_isp_finish else ""
    return {
        "original_pil": proc_native,
        "enhanced_pil": enh_pil,
        "illum_arr":    illum_arr,
        "infer_ms":     (t1 - t0) * 1000.0,
        "total_params": total_params,
        "loaded_ckpt":  loaded_ckpt,
        "proc_size":    enh_pil.size,
        "mode_used":    f"Deep Config {config}{tta_tag}{isp_tag}" + (" (Trained)" if loaded_ckpt else " (Untrained)"),
    }


# ──────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🌙 4K Low-Light Studio")
        st.markdown(
            "<div class='sidebar-team-box'>👥 Team - Vijendra, Vyom, Gautam</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        # ── Enhancement Engine Mode
        st.subheader("⚡ Enhancement Engine")
        mode_choice = st.radio(
            "Pipeline Mode",
            options=["auto", "classical", "deep"],
            format_func=lambda m: {
                "auto": "✨ Auto Smart (Recommended)",
                "classical": "🌟 Retinex + CLAHE (Instant)",
                "deep": "🧠 Deep Neural Network (Config A-D)",
            }[m],
            help=(
                "Auto uses your trained .pth checkpoint when loaded, or our Multi-Scale Retinex "
                "+ CLAHE + Shadow Lift pipeline otherwise so dark photos are always cleanly enhanced."
            ),
        )

        # ── Enhancement Tuning Sliders (Auto / Classical / Deep responsiveness)
        with st.expander("🎛️ Light & Clarity Tuning", expanded=True):
            for k_d, v_d in LIGHT_PRESETS["Balanced HD (Natural)"].items():
                st.session_state.setdefault(f"tune_{k_d}", v_d)

            pending_preset = st.session_state.pop("_pending_preset", None)
            if pending_preset and pending_preset in LIGHT_PRESETS:
                for k_p, v_p in LIGHT_PRESETS[pending_preset].items():
                    st.session_state[f"tune_{k_p}"] = v_p
                st.session_state["sidebar_preset"] = pending_preset
                st.session_state["_last_preset"] = pending_preset

            preset_name = st.selectbox(
                "☀️ Light Preset",
                options=list(LIGHT_PRESETS.keys()) + ["Custom"],
                index=0,
                key="sidebar_preset",
                help="Choose Bright Studio Light or Extreme Night Rescue for stronger illumination.",
            )
            if preset_name != "Custom" and st.session_state.get("_last_preset") != preset_name:
                for k_p, v_p in LIGHT_PRESETS[preset_name].items():
                    st.session_state[f"tune_{k_p}"] = v_p
                st.session_state["_last_preset"] = preset_name

            light_boost = st.slider(
                "☀️ Light Boost (More Right = Brighter)",
                min_value=0.0, max_value=2.0, step=0.05,
                key="tune_light_boost",
                help="Controls target scene brightness cleanly (drag RIGHT for stronger light).",
            )
            exposure_ev = st.slider(
                "💡 Fill Light / Exposure (+EV)",
                min_value=0.0, max_value=2.0, step=0.05,
                key="tune_exposure_ev",
                help="Adds studio fill light across dark & midtone areas without blowing out lamps.",
            )
            shadow_lift = st.slider(
                "🔦 Shadow Recovery",
                min_value=0.0, max_value=2.5, step=0.1,
                key="tune_shadow_lift",
                help="Boosts pitch-black shadows while protecting bright highlights.",
            )
            clarity = st.slider(
                "🔍 HD Clarity / Sharpness",
                min_value=0.0, max_value=1.5, step=0.05,
                key="tune_clarity",
                help="Multi-scale guided detail enhancement for crisp HD textures without noise grain.",
            )
            clahe_clip = st.slider(
                "Local Contrast (CLAHE)",
                min_value=0.0, max_value=4.0, step=0.2,
                key="tune_clahe_clip",
                help="Improves texture & clarity without color shift.",
            )
            saturation = st.slider(
                "Smart Color Vibrance",
                min_value=0.8, max_value=1.5, step=0.05,
                key="tune_saturation",
            )
            contrast = st.slider(
                "Filmic S-Curve Contrast",
                min_value=0.0, max_value=0.45, step=0.02,
                key="tune_contrast",
                help="Deepens clean blacks and adds rich studio contrast punch.",
            )
            warmth = st.slider(
                "Color Temp (Cool ↔ Warm)",
                min_value=-0.30, max_value=0.30, step=0.05,
                key="tune_warmth",
                help="Slide right for warm indoor glow, left for crisp cool moonlight.",
            )
            denoise = st.checkbox("Chroma Shadow Denoise (Zero Edge Blur)", value=True)

        st.divider()

        # ── Model config
        st.subheader("🧠 Model Architecture")
        config = st.selectbox(
            "Select Configuration",
            options=["L_RST", "L_MIR", "D", "B", "A", "C"],
            format_func=lambda k: f"{CONFIG_ICONS.get(k, '🚀')} {k}" if k.startswith("L_") else f"{CONFIG_ICONS[k]} Config {k}",
            help="L_RST = Best 2.89M Restormer-Hybrid | L_MIR = 5.48M Distilled | D = Full Hybrid (32.55M) | B = Baseline MIRNet",
        )
        col_badge, _ = st.columns([3, 1])
        with col_badge:
            clr = CONFIG_COLORS[config]
            desc = CONFIG_DESCRIPTIONS.get(
                config,
                "Lightweight Restormer-Hybrid (2.89M) · DCDM Real+Syn Merge (23.92–23.99 dB eval15, 0.0791 LPIPS / 30.51–31.64 dB LOL-v2 Real)"
                if config == "L_RST"
                else "Lightweight Distilled HybridMIRNet (5.48M, 5.9× compressed)",
            )
            st.markdown(
                f'<div style="border-left:3px solid {clr};padding:6px 10px;'
                f'background:#161b22;border-radius:4px;font-size:12px;color:#cdd9e5">'
                f"{desc}</div>",
                unsafe_allow_html=True,
            )
        use_tta = st.checkbox(
            "4× Geometric TTA (Ultra Deep Quality)",
            value=False,
            help="Averages 4 flip symmetries during Deep inference to reduce noise and boost texture sharpness (~4× slower).",
        )
        use_isp_finish = st.checkbox(
            "Balanced ISP Finish (ExpGate + Tone + Mertens + Edge Crisp)",
            value=True,
            help="Adds zero-training adaptive Y-tone mapping, highlight roll-off, virtual Mertens fusion, and edge-gated crispness (16.72 BRISQUE / 0.6703 CLIP-IQA across 5 benchmarks).",
        )
        use_anti_block = st.checkbox(
            "Force Dark Shadow Anchor (auto-on for blocky JPEGs)",
            value=False,
            help="Compressed blocky night JPEGs are automatically cleaned on upload. Toggle ON only to force stronger black anchoring on PNG/RAW files.",
        )

        st.divider()

        # ── Checkpoint
        st.subheader("💾 Checkpoint")
        default_ckpt = _default_ckpt_for_config(config) or ""
        if "ckpt_path_input" not in st.session_state or st.session_state.get("_prev_model_cfg") != config:
            st.session_state["_prev_model_cfg"] = config
            st.session_state["ckpt_path_input"] = default_ckpt
        ckpt_text = st.text_input(
            "Path to .pth file",
            key="ckpt_path_input",
            placeholder="experiments/clean_D_130ep/checkpoints/best_model.pth",
        )
        uploaded_ckpt_file = st.file_uploader(
            "Or upload checkpoint (.pth / .pt)", type=["pth", "pt"]
        )
        ckpt_path: Optional[str] = None
        if uploaded_ckpt_file is not None:
            tmp_ckpt = ROOT_DIR / "experiments" / "_ui_uploaded_ckpt.pth"
            tmp_ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt.write_bytes(uploaded_ckpt_file.getbuffer())
            ckpt_path = str(tmp_ckpt)
        elif ckpt_text.strip() and Path(ckpt_text.strip()).is_file():
            ckpt_path = ckpt_text.strip()

        st.divider()

        # ── Processing options
        st.subheader("⚙️ Output Quality & Resolution")
        output_res = st.selectbox(
            "🖥️ Output Target Resolution",
            options=list(OUTPUT_RES_MAP.keys()),
            index=0,
            help="4K UHD upscales smaller images cleanly with progressive IBP super-sampling & micro-detail.",
        )
        super_sample = st.selectbox(
            "🔬 HD Super-Sampling Pass",
            options=list(SUPER_SAMPLE_MAP.keys()),
            index=0,
            help="Controls Richardson-Lucy lens de-blur & 2× Iterative Back-Projection (IBP) detail sampling.",
        )
        full_res = st.checkbox(
            "Preserve Original Camera Input (up to 4K)",
            value=True,
            help="Keeps full native camera resolution (no downscale blur) before enhancement.",
        )
        max_side = st.slider(
            "Max side if resizing / Deep mode (px)",
            min_value=256,
            max_value=2560,
            value=1024,
            step=128,
            help="Used for Deep Neural Net mode or when Preserve Original Input is unchecked.",
        )
        save_to_disk = st.checkbox("Auto-save outputs to Results/ui_outputs/", value=False)

        st.divider()

        # ── Device info
        st.subheader("🖥️ Hardware")
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        st.markdown(device_badge_html(device_str), unsafe_allow_html=True)
        if device_str == "cuda":
            props = torch.cuda.get_device_properties(0)
            mem_gb = props.total_memory / (1024**3)
            st.caption(f"VRAM: {mem_gb:.1f} GB | SM: {props.multi_processor_count}")
        else:
            import platform
            st.caption(f"CPU · {platform.processor()[:40]}")

        st.divider()
        st.caption(
            "Team - Vijendra, Vyom, Gautam · College Research Project (2026) · MIT License"
        )

    tune = {
        "mode": mode_choice,
        "light_boost": light_boost,
        "exposure_ev": exposure_ev,
        "shadow_lift": shadow_lift,
        "clarity": clarity,
        "clahe_clip": clahe_clip,
        "saturation": saturation,
        "contrast": contrast,
        "warmth": warmth,
        "denoise": denoise,
        "full_res": full_res,
        "output_res": output_res,
        "super_sample": super_sample,
        "use_tta": use_tta,
        "use_isp_finish": use_isp_finish,
        "use_anti_block": use_anti_block,
    }
    return config, ckpt_path, device_str, max_side, save_to_disk, tune


# ──────────────────────────────────────────────────────────
# Single Image Tab
# ──────────────────────────────────────────────────────────
def tab_single(config, ckpt_path, device_str, max_side, save_to_disk, tune):
    with st.container(border=True):
        st.markdown("### 📸 Upload Low-Light Photo Studio")
        col_up, col_gt = st.columns(2)
        with col_up:
            uploaded = st.file_uploader(
                "Drop your dark/night image here",
                type=["png", "jpg", "jpeg", "bmp", "webp", "tiff"],
                key="single_upload",
                help="Upload any dark/night photograph to enhance in 4K UHD.",
            )
        with col_gt:
            gt_upload = st.file_uploader(
                "Reference Ground-Truth (optional · computes PSNR/SSIM)",
                type=["png", "jpg", "jpeg", "bmp"],
                key="gt_upload",
                help="If you have the reference image, PSNR and SSIM will be computed.",
            )

        sample_files = (
            sorted(f for f in os.listdir(SAMPLE_LOW_DIR) if f.lower().endswith(".png"))
            if SAMPLE_LOW_DIR.is_dir()
            else []
        )
        if not uploaded and sample_files:
            sel = st.selectbox("✨ Or test immediately with a bundled LOL low-light sample", sample_files, key="sample_sel")
            sample_path = SAMPLE_LOW_DIR / sel
            with open(sample_path, "rb") as f:
                img_bytes = f.read()
            image_name = sel
        elif uploaded:
            img_bytes = uploaded.getvalue()
            image_name = uploaded.name
        else:
            st.info("📂 Upload a low-light image above to begin.")
            return

        try:
            preview_pil = _open_rgb_oriented(io.BytesIO(img_bytes))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"❌ Could not decode `{image_name}` as an image: {exc}")
            return
        in_lum = float(
            np.mean(
                np.array(preview_pil, dtype=np.float32) @ np.array([0.299, 0.587, 0.114])
            )
        )
        st.markdown(
            f"**Selected Input:** `{image_name}` · `{preview_pil.size[0]}×{preview_pil.size[1]} px` · "
            f"`{len(img_bytes)/1024:.1f} KB` · Avg Brightness: `{in_lum:.1f}/255`"
        )
        with st.expander("👁️ Preview Input Image", expanded=False):
            st.image(resize_for_display(preview_pil, 700), width="content")

    # Quick preset clicks deliberately switch a run to the classical engine
    # so the preset values are guaranteed to affect the result.
    if st.session_state.pop("_force_classical_run", False):
        tune["mode"] = "classical"

    # Effective engine info before running
    will_use_classical = tune["mode"] == "classical" or (
        tune["mode"] == "auto" and not (ckpt_path and Path(ckpt_path).is_file())
    )
    btn_label = (
        "🚀 Run Enhancement (Light Boost + HD Clarity)"
        if will_use_classical
        else f"🚀 Run Enhancement (Deep Config {config})"
    )

    # Quick inline lighting buttons are always available; clicking one switches
    # this run to the classical preset engine.
    qb1, qb2, qb3 = st.columns(3)
    with qb1:
        if st.button("🌗 Balanced HD Light", width="stretch", key="q_bal"):
            st.session_state["_pending_preset"] = "Balanced HD (Natural)"
            st.session_state["_force_classical_run"] = True
            st.session_state["_force_auto_run"] = True
            st.rerun()
    with qb2:
        if st.button("☀️ More Light (+Bright)", width="stretch", key="q_bright"):
            st.session_state["_pending_preset"] = "Bright Studio Light ☀️"
            st.session_state["_force_classical_run"] = True
            st.session_state["_force_auto_run"] = True
            st.rerun()
    with qb3:
        if st.button("🔥 Max Night Light Boost", width="stretch", key="q_max"):
            st.session_state["_pending_preset"] = "Extreme Night Rescue 🔥"
            st.session_state["_force_classical_run"] = True
            st.session_state["_force_auto_run"] = True
            st.rerun()

    run_btn = st.button(
        btn_label,
        type="primary",
        width="stretch",
        key="single_run",
    )

    # Track current input so slider tweaks update live once an image has been enhanced
    img_sig = hashlib.md5(img_bytes).hexdigest()[:10]
    already_ran_on_this_img = st.session_state.get("single_img_sig") == img_sig
    force_run = st.session_state.pop("_force_auto_run", False)
    auto_refresh = (already_ran_on_this_img and not tune.get("use_tta", False)) or force_run

    if run_btn or auto_refresh:
        if run_btn:
            prog = st.progress(0, text="Preparing enhancement pipeline…")
            prog.progress(30, text="Estimating illumination & lifting light…")

        result = run_inference_cached(
            img_bytes,
            config,
            ckpt_path,
            device_str,
            max_side,
            **_infer_kwargs(tune),
        )

        if run_btn:
            prog.progress(100, text="Done!")
            time.sleep(0.15)
            prog.empty()

        # Store in session
        st.session_state["single_result"] = result
        st.session_state["single_name"] = image_name
        st.session_state["single_img_sig"] = img_sig

        if run_btn:
            hist_entry = {
                "name": image_name,
                "config": result.get("mode_used", f"Config {config}"),
                "size": f"{result['proc_size'][0]}×{result['proc_size'][1]}",
                "ms": f"{result['infer_ms']:.1f}",
                "params": f"{result['total_params']:,}" if result["total_params"] else "Classical",
                "ckpt": "✅" if result["loaded_ckpt"] else "⚠️",
            }
            if HISTORY_KEY not in st.session_state:
                st.session_state[HISTORY_KEY] = []
            st.session_state[HISTORY_KEY].insert(0, hist_entry)
            st.session_state[HISTORY_KEY] = st.session_state[HISTORY_KEY][:MAX_HISTORY]

    # ── Results panel
    if "single_result" in st.session_state:
        result = st.session_state["single_result"]
        orig_pil = result["original_pil"]
        enh_pil = result["enhanced_pil"]
        illum_arr = result["illum_arr"]
        infer_ms = result["infer_ms"]
        params = result["total_params"]
        mode_used = result.get("mode_used", f"Config {config}")
        name = st.session_state.get("single_name", "image")

        orig_np = np.array(orig_pil, dtype=np.float32)
        enh_np = np.array(enh_pil, dtype=np.float32)
        lum_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        orig_mean = float(np.mean(orig_np @ lum_w))
        enh_mean = float(np.mean(enh_np @ lum_w))
        bright_ratio = enh_mean / max(orig_mean, 1.0)

        st.divider()
        st.markdown(f"## ✨ Enhancement Results — `{mode_used}`")

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("⏱ Inference", f"{infer_ms:.1f} ms")
        m2.metric("☀️ Brightness Lift", f"{enh_mean:.1f} / 255", delta=f"{bright_ratio:.2f}× brighter")
        res_delta = (
            "4K UHD" if max(enh_pil.size) >= 3840 else ("Full HD" if max(enh_pil.size) >= 1920 else "Native")
        )
        m3.metric(
            "📐 Output Size",
            f"{enh_pil.size[0]}×{enh_pil.size[1]}",
            delta=f"{res_delta} (from {orig_pil.size[0]}×{orig_pil.size[1]})",
        )
        m4.metric(
            "🧠 Engine",
            f"{params/1e6:.2f}M params" if params > 0 else res_delta,
        )

        # No-reference automatic quality telemetry row (fast strided sampling even for 4K images)
        orig_l_s = (orig_np[::max(1, orig_np.shape[0] // 256), ::max(1, orig_np.shape[1] // 256)] @ lum_w)
        enh_l_s = (enh_np[::max(1, enh_np.shape[0] // 256), ::max(1, enh_np.shape[1] // 256)] @ lum_w)
        dark_frac_in = float(np.mean(orig_l_s < 35.0) * 100.0)
        dark_frac_out = float(np.mean(enh_l_s < 35.0) * 100.0)
        rescued_pct = max(0.0, dark_frac_in - dark_frac_out)
        orig_span = float(np.percentile(orig_l_s, 95) - np.percentile(orig_l_s, 5))
        enh_span = float(np.percentile(enh_l_s, 95) - np.percentile(enh_l_s, 5))
        span_gain = ((enh_span - orig_span) / max(orig_span, 1.0)) * 100.0

        t1, t2, t3 = st.columns(3)
        t1.metric("🌑 Dark Shadows Rescued", f"{rescued_pct:.1f}%", delta=f"Dark pixels {dark_frac_in:.0f}% → {dark_frac_out:.0f}%")
        t2.metric("🎚️ Dynamic Range Span", f"{enh_span:.0f} / 255", delta=f"{span_gain:+.0f}% contrast")
        t3.metric("☀️ Mean Brightness Gain", f"{enh_mean - orig_mean:+.1f} Lum", delta="Balanced Highlights")

        # PSNR / SSIM if GT provided
        if gt_upload is not None:
            try:
                gt_pil = _open_rgb_oriented(gt_upload).resize(orig_pil.size, Image.BICUBIC)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.warning(f"⚠️ Could not decode Ground-Truth image `{gt_upload.name}`: {exc}")
                gt_pil = None
            if gt_pil is not None:
                orig_arr = np.array(orig_pil)
                enh_arr = np.array(enh_pil.resize(orig_pil.size, Image.BICUBIC))
                gt_arr = np.array(gt_pil)
                psnr_enh = compute_psnr(enh_arr, gt_arr)
                ssim_enh = compute_ssim(enh_arr, gt_arr)
                psnr_orig = compute_psnr(orig_arr, gt_arr)
                ssim_orig = compute_ssim(orig_arr, gt_arr)
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("📊 PSNR (input)", f"{psnr_orig:.2f} dB")
                mc2.metric(
                    "📊 PSNR (enhanced)",
                    f"{psnr_enh:.2f} dB",
                    delta=f"{psnr_enh - psnr_orig:+.2f} dB",
                )
                mc3.metric("📐 SSIM (input)", f"{ssim_orig:.4f}")
                mc4.metric(
                    "📐 SSIM (enhanced)",
                    f"{ssim_enh:.4f}",
                    delta=f"{ssim_enh - ssim_orig:+.4f}",
                )

        # Tabs: Side-by-side | Interactive 60fps Curtain | 3x 4K Loupe | Illumination Map | Histogram | 3-Preset Compare | Download
        tab_sb, tab_split, tab_zoom, tab_illum, tab_hist_plot, tab_dl = st.tabs(
            [
                "🖼️ Showcase",
                "🎚️ Drag Wipe",
                "🔍 4K Live Zoom",
                "💡 Illumination Map",
                "📊 Tone Histogram",
                "⬇️ 4K Download",
            ]
        )

        with tab_sb:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    f"""<div class="photo-tag photo-tag-orig">
                        <span>🌑 DARK INPUT</span>
                        <span class="photo-tag-meta">{orig_pil.size[0]}×{orig_pil.size[1]} · Lum {orig_mean:.1f}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )
                st.image(resize_for_display(orig_pil, 1600), width="stretch")
            with c2:
                st.markdown(
                    f"""<div class="photo-tag photo-tag-enh">
                        <span>✨ {res_delta} ENHANCED</span>
                        <span class="photo-tag-meta">{enh_pil.size[0]}×{enh_pil.size[1]} · Lum {enh_mean:.1f}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )
                st.image(resize_for_display(enh_pil, 2400), width="stretch")

            if max(orig_pil.size) <= 500 and max(enh_pil.size) > max(orig_pil.size):
                st.caption(
                    f"ℹ️ Input image is {orig_pil.size[0]}×{orig_pil.size[1]} "
                    f"({(orig_pil.size[0]*orig_pil.size[1])/1e6:.2f} MP) — upscaled to "
                    f"{enh_pil.size[0]}×{enh_pil.size[1]} using **{tune['super_sample']}**. "
                    "Switch to **Ultra 4× Super-Sample (Max HD)** in the sidebar for stronger edge de-blurring, "
                    "or upload a ≥1080p source photo for native camera-grade 4K detail."
                )

            if will_use_classical:
                with st.expander("🎨 Compare All 3 Light Presets Side-by-Side", expanded=False):
                    thumb_orig = resize_for_display(orig_pil, 560)
                    p_cols = st.columns(3)
                    for idx_p, (p_label, p_cfg) in enumerate(LIGHT_PRESETS.items()):
                        with p_cols[idx_p]:
                            p_res = _classical_enhancer.enhance(thumb_orig, **p_cfg)
                            st.image(
                                p_res["enhanced_pil"],
                                caption=p_label,
                                width="stretch",
                            )

        with tab_split:
            st.caption("Drag the glowing divider handle directly on the photo left ↔ right to compare in real time.")
            render_curtain_comparator(orig_pil, enh_pil, res_tag=res_delta)
            with st.expander("🎛️ Precision Numeric Split Exporter", expanded=False):
                split_pct = st.slider(
                    "Split % (Left: Original | Right: Enhanced)",
                    min_value=0, max_value=100, value=50, key="split_sl",
                )
                disp_enh = resize_for_display(enh_pil, 1600)
                disp_orig = orig_pil.resize(disp_enh.size, Image.LANCZOS)
                st.image(make_split_comparison(disp_orig, disp_enh, split_pct), width="stretch")

        with tab_zoom:
            st.caption("Move your cursor over any corner or fine detail to inspect 3.0× magnified 4K UHD clarity.")
            render_loupe_inspector(orig_pil, enh_pil)

        with tab_illum:
            if illum_arr is not None:
                st.markdown(
                    "**Estimated Illumination Map L(x)** "
                    "— darker areas receive stronger adaptive brightness & shadow recovery"
                )
                col_il1, col_il2 = st.columns(2)
                with col_il1:
                    st.image(illum_arr, caption="L(x) · Grayscale Map", width="stretch")
                with col_il2:
                    h_arr = illum_arr.astype(np.float32) / 255.0
                    r = np.clip(h_arr * 3.0, 0, 1)
                    g = np.clip(h_arr * 3.0 - 1.0, 0, 1)
                    b = np.clip(h_arr * 3.0 - 2.0, 0, 1)
                    hot_arr = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
                    st.image(hot_arr, caption="L(x) · Luminance Heat Map", width="stretch")
            else:
                st.info(
                    f"{mode_used} does not expose an illumination map. "
                    "Use Auto/Classical or Config C/D to inspect L(x)."
                )

        with tab_hist_plot:
            st.markdown(
                build_luminance_histogram_svg(
                    orig_np[::max(1, orig_np.shape[0] // 256), ::max(1, orig_np.shape[1] // 256)],
                    enh_np[::max(1, enh_np.shape[0] // 256), ::max(1, enh_np.shape[1] // 256)],
                ),
                unsafe_allow_html=True,
            )

        with tab_dl:
            st.markdown("### ⬇️ Export Your Enhanced Studio Image")
            stem_name = Path(name).stem
            dl_c1, dl_c2 = st.columns(2)
            with dl_c1:
                enh_bytes = pil_to_bytes(enh_pil, fmt="PNG")
                st.download_button(
                    f"⬇️ Download {res_delta} Lossless PNG ({enh_pil.size[0]}×{enh_pil.size[1]})",
                    data=enh_bytes,
                    file_name=f"enhanced_{res_delta.replace(' ', '')}_{stem_name}.png",
                    mime="image/png",
                    width="stretch",
                )
            with dl_c2:
                jpg_bytes = pil_to_bytes(enh_pil, fmt="JPEG")
                st.download_button(
                    f"⬇️ Download {res_delta} Shareable JPG 98% ({enh_pil.size[0]}×{enh_pil.size[1]})",
                    data=jpg_bytes,
                    file_name=f"enhanced_{res_delta.replace(' ', '')}_{stem_name}.jpg",
                    mime="image/jpeg",
                    width="stretch",
                )
            if max(enh_pil.size) < 3840:
                uhd_bytes, uhd_size = _cached_4k_png_bytes(enh_bytes, min(0.28, tune["clarity"]))
                st.download_button(
                    f"⬇️ Download 4K UHD Upscaled PNG ({uhd_size[0]}×{uhd_size[1]})",
                    data=uhd_bytes,
                    file_name=f"enhanced_4K_{stem_name}.png",
                    mime="image/png",
                    width="stretch",
                )
            disp_enh_dl = resize_for_display(enh_pil, 1920)
            disp_orig_dl = orig_pil.resize(disp_enh_dl.size, Image.LANCZOS)
            split_bytes = pil_to_bytes(make_split_comparison(disp_orig_dl, disp_enh_dl, 50), fmt="PNG")
            st.download_button(
                "⬇️ Download 50/50 Split Comparison PNG",
                data=split_bytes,
                file_name=f"comparison_{stem_name}.png",
                mime="image/png",
                width="stretch",
            )

        if save_to_disk:
            save_path = RESULTS_DIR / f"enhanced_{config}_{name}"
            enh_pil.save(str(save_path))
            st.caption(f"✅ Saved to `{save_path}`")


# ──────────────────────────────────────────────────────────
# Batch Tab
# ──────────────────────────────────────────────────────────
def tab_batch(config, ckpt_path, device_str, max_side, save_to_disk, tune):
    st.markdown("### 📦 Batch Image Enhancement")
    st.caption("Upload up to **20** images at once. Each will be enhanced and downloadable as a ZIP.")

    batch_files = st.file_uploader(
        "Upload multiple low-light images",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    if not batch_files:
        st.info("📂 Upload multiple images above to begin batch processing.")
        return

    if len(batch_files) > 20:
        st.warning("⚠️ Max 20 images per batch. Only the first 20 will be processed.")
        batch_files = batch_files[:20]

    st.markdown(f"**{len(batch_files)} image(s) queued for enhancement.**")

    if st.button(
        f"🚀 Enhance All {len(batch_files)} Images",
        type="primary",
        width="stretch",
        key="batch_run",
    ):
        results = []
        prog_bar = st.progress(0, text="Starting batch…")
        status_area = st.empty()

        for i, f in enumerate(batch_files):
            pct = int((i / len(batch_files)) * 100)
            prog_bar.progress(pct, text=f"Processing {f.name} ({i+1}/{len(batch_files)})…")
            status_area.info(f"🔄 Enhancing `{f.name}`…")

            try:
                result = run_inference_cached(
                    f.getvalue(),
                    config,
                    ckpt_path,
                    device_str,
                    max_side,
                    **_infer_kwargs(tune),
                )
                results.append({"name": f.name, "result": result})
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.warning(f"⚠️ Skipped `{f.name}` (unreadable image: {exc})")

        prog_bar.progress(100, text="All done!")
        status_area.success(f"✅ {len(results)} images enhanced!")
        st.session_state["batch_results"] = results

    if "batch_results" in st.session_state and st.session_state["batch_results"]:
        results = st.session_state["batch_results"]
        st.divider()
        st.markdown("## ✨ Batch Results")

        rows_html = ""
        zip_entries = []
        total_ms = 0.0
        for entry in results:
            name = entry["name"]
            res = entry["result"]
            ms = res["infer_ms"]
            total_ms += ms
            w, h = res["proc_size"]
            rows_html += (
                f"<tr><td>{name}</td><td>{w}×{h}</td>"
                f"<td>{ms:.1f} ms</td><td>{res.get('mode_used', config)}</td>"
                f"<td>{'✅' if res['loaded_ckpt'] else '⚠️'}</td></tr>"
            )
            zip_entries.append((f"enhanced_{config}_{name}", pil_to_bytes(res["enhanced_pil"])))

        st.markdown(
            f"<table><thead><tr><th>File</th><th>Size</th><th>Inference</th>"
            f"<th>Engine</th><th>Status</th></tr></thead><tbody>{rows_html}</tbody></table>"
            f"<p style='color:#8b949e;font-size:12px;margin-top:6px'>"
            f"Total processing time: {total_ms:.0f} ms · "
            f"Avg per image: {total_ms/len(results):.0f} ms</p>",
            unsafe_allow_html=True,
        )

        st.markdown("### 🖼️ Enhanced Image Grid")
        cols_per_row = 3
        for row_start in range(0, len(results), cols_per_row):
            cols = st.columns(cols_per_row)
            for ci, entry in enumerate(results[row_start : row_start + cols_per_row]):
                with cols[ci]:
                    enh = entry["result"]["enhanced_pil"]
                    st.image(
                        resize_for_display(enh, 400),
                        caption=entry["name"],
                        width="stretch",
                    )

        st.divider()
        zip_bytes = make_zip(zip_entries)
        st.download_button(
            f"⬇️ Download All {len(results)} Enhanced Images as ZIP",
            data=zip_bytes,
            file_name=f"enhanced_batch_config{config}.zip",
            mime="application/zip",
            width="stretch",
        )

        if save_to_disk:
            for entry in results:
                sp = RESULTS_DIR / f"enhanced_{config}_{entry['name']}"
                entry["result"]["enhanced_pil"].save(str(sp))
            st.caption(f"✅ All saved to `{RESULTS_DIR}`")


# ──────────────────────────────────────────────────────────
# History Tab
# ──────────────────────────────────────────────────────────
def tab_history():
    st.markdown("### 📜 Enhancement History")
    history = st.session_state.get(HISTORY_KEY, [])
    if not history:
        st.info("No enhancements run yet in this session.")
        return
    rows_html = ""
    for i, h in enumerate(history):
        rows_html += (
            f"<tr><td>{i+1}</td><td>{h['name']}</td><td>{h['config']}</td>"
            f"<td>{h['size']}</td><td>{h['ms']} ms</td><td>{h['params']}</td>"
            f"<td>{h['ckpt']}</td></tr>"
        )
    st.markdown(
        f"<table><thead><tr><th>#</th><th>File</th><th>Engine</th><th>Size</th>"
        f"<th>Time</th><th>Params</th><th>Status</th></tr></thead>"
        f"<tbody>{rows_html}</tbody></table>",
        unsafe_allow_html=True,
    )
    if st.button("🗑️ Clear History"):
        st.session_state[HISTORY_KEY] = []
        st.rerun()


# ──────────────────────────────────────────────────────────
# About Tab
# ──────────────────────────────────────────────────────────
def tab_about():
    st.markdown("## 👥 Project Team & Architecture")
    st.markdown(
        """
        <div class="team-grid">
            <div class="team-card">
                <div class="team-avatar">V</div>
                <div class="team-name">Vijendra</div>
                <div class="team-role">Deep Learning & Hybrid MIRNet Engineering</div>
            </div>
            <div class="team-card">
                <div class="team-avatar" style="background:linear-gradient(135deg,#f97316,#ec4899);">V</div>
                <div class="team-name">Vyom</div>
                <div class="team-role">Illumination Curves, Ablation & Evaluation</div>
            </div>
            <div class="team-card">
                <div class="team-avatar" style="background:linear-gradient(135deg,#22c55e,#0ea5e9);">G</div>
                <div class="team-name">Gautam</div>
                <div class="team-role">4K UHD Enhancement Pipeline & Studio UI</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("""
**Project Title:** *Low-Light Image Enhancement Using MIRNet and Deep Illumination Curve Fusion* (Submission: November 2026)

This research project extends the MIRNet architecture with two novel modules plus a real-time 4K UHD LIME/Retinex Studio pipeline:

| Module | Description |
|---|---|
| **IlluminationCurveEstimator** | Learnable pixel-wise curve estimation with iterative enhancement |
| **AdaptiveFeatureFusion** | Spatio-channel attention that blends MIRNet + illumination features |
| **ClassicalEnhancer + 4K UHD** | Real-time exposure-safe Retinex fill-light + edge-directed `3840px` super-res |

### Model Configurations

| Config | Architecture | Params |
|---|---|---|
| A | Illumination branch only | 74,317 |
| B | Original MIRNet (baseline) | 32.2 M |
| C | MIRNet + Illumination (sequential) | 32.3 M |
| D | Full Hybrid (Proposed) | 32.5 M |

### Pipeline

```
Input Low-Light Image
    ↓
Illumination Curve Estimation  (Config A, C, D)
    ↓
MIRNet Multi-Scale Restoration (Config B, C, D)
    ↓
Adaptive Feature Fusion        (Config D only)
    ↓
Final Refined Output
```

### References & License
- **MIRNet Architecture:** S. W. Zamir et al., *Learning Enriched Features for Real Image Restoration and Enhancement*, ECCV 2020 (base PyTorch backbone preserved under MIT `LICENSE`).
- **Project Extensions & 4K Studio:** Team - Vijendra, Vyom, Gautam (2026).

### Training
Train the model using:
```bash
python train_hybrid.py --config D --epochs 200 --batch_size 4 --patch_size 256
```
Or open `notebooks/Complete_Project_Implementation.ipynb` in Google Colab.
""")

    st.markdown("### 🏗️ Architecture Overview")
    if (ROOT_DIR / "experiments" / "ablation_metrics_comparison.png").exists():
        st.image(
            str(ROOT_DIR / "experiments" / "ablation_metrics_comparison.png"),
            caption="Ablation Study Results",
            width="stretch",
        )


# ──────────────────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────────────────
def main():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-team-pill">👥 Team - Vijendra, Vyom, Gautam</div>
            <div class="hero-title">🌙 Low-Light Image Enhancer · 4K AI Studio</div>
            <div class="hero-pills">
                <span class="feature-pill">✨ 4K UHD (3840px) Output</span>
                <span class="feature-pill">☀️ Highlight-Safe Fill-Light</span>
                <span class="feature-pill">🔍 Guided Edge Clarity</span>
                <span class="feature-pill">🧠 Hybrid MIRNet & Curve Fusion</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    config, ckpt_path, device_str, max_side, save_to_disk, tune = render_sidebar()

    # Frosted Glass Studio Status Ribbon
    ckpt_badge = (
        checkpoint_badge_html(True)
        if ckpt_path is not None
        else (
            '<span class="badge badge-yellow">✨ Retinex + 4K Engine Active</span>'
            if tune["mode"] in ("auto", "classical")
            else checkpoint_badge_html(False)
        )
    )
    st.markdown(
        f"""
        <div class="glass-ribbon">
            <div>{device_badge_html(device_str)}</div>
            <div>{ckpt_badge}</div>
            <div><span class="badge badge-purple">🖥️ Output: {tune["output_res"]}</span></div>
            <div><span class="badge badge-blue">🧠 Config {config} Ready</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")

    t_single, t_batch, t_history, t_about = st.tabs(
        ["📸 Single Image Studio", "📦 Batch 4K Processing", "📜 Session History", "📖 Architecture & Team"]
    )

    with t_single:
        tab_single(config, ckpt_path, device_str, max_side, save_to_disk, tune)
    with t_batch:
        tab_batch(config, ckpt_path, device_str, max_side, save_to_disk, tune)
    with t_history:
        tab_history()
    with t_about:
        tab_about()

    st.markdown(
        """
        <div class="studio-footer">
            <b>Team - Vijendra, Vyom, Gautam</b> &nbsp;|&nbsp;
            Low-Light Image Enhancement Using MIRNet and Deep Illumination Curve Fusion &nbsp;|&nbsp;
            Research Project (2026)
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
