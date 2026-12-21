"""Zero-training Adaptive ISP Finish for low-light enhanced RGB images.

Provides a deterministic, scene-adaptive post-processing pipeline designed to run
directly after neural restoration (e.g., HybridMIRNet / L_RST) with zero extra
model parameters:
  1. Luminance-aware Exposure Gating (prevents over-brightening well-lit scenes).
  2. Adaptive Y-channel Tone Mapping (median-gray nudge + soft highlight roll-off).
  3. Optional Virtual Multi-Exposure Fusion (OpenCV Mertens Laplacian pyramid).
  4. Luma-Chroma Split Edge-Preserving Denoise + Edge-Gated Micro-Detail Boost.

All functions operate on float32 RGB arrays in [0, 1] with shape (H, W, 3).
"""

from __future__ import annotations

import cv2
import numpy as np


def _to_u8(rgb: np.ndarray) -> np.ndarray:
    return np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _to_f32(u8: np.ndarray) -> np.ndarray:
    return u8.astype(np.float32) / 255.0


def apply_exp_gate(
    pred_rgb: np.ndarray,
    in_rgb: np.ndarray,
    y_low: float = 0.04,
    y_span: float = 0.30,
    min_alpha: float = 0.12,
) -> np.ndarray:
    """Blend neural output with input based on input BT.601 mean luminance."""
    y_in = float((0.299 * in_rgb[..., 0] + 0.587 * in_rgb[..., 1] + 0.114 * in_rgb[..., 2]).mean())
    alpha = max(min_alpha, min(1.0, (y_low + y_span - y_in) / y_span))
    return np.clip(alpha * pred_rgb + (1.0 - alpha) * in_rgb, 0.0, 1.0).astype(np.float32)


def adaptive_tone_map_y(
    rgb: np.ndarray,
    target_median: float = 0.36,
    strength: float = 0.35,
    gamma_min: float = 0.80,
    gamma_max: float = 1.35,
    shoulder_start: float = 0.74,
) -> np.ndarray:
    """Gentle luminance-only median-gray nudge with soft highlight shoulder roll-off."""
    ycrcb = cv2.cvtColor(_to_u8(rgb), cv2.COLOR_RGB2YCrCb).astype(np.float32) / 255.0
    y = np.clip(ycrcb[..., 0], 1e-4, 1.0)

    y_med = float(np.median(y))
    y_eff = max(0.04, min(0.85, y_med))
    raw_gamma = np.log(target_median) / np.log(y_eff)
    gamma = float(np.clip(raw_gamma, gamma_min, gamma_max))
    gamma = 1.0 + strength * (gamma - 1.0)

    y_tm = np.power(y, gamma)

    # Soft highlight roll-off above shoulder_start to preserve lamp/sky detail
    hi = y_tm > shoulder_start
    if np.any(hi):
        excess = (y_tm[hi] - shoulder_start) / max(1e-4, 1.0 - shoulder_start)
        # Smooth asymptotic compression mapping [0, inf) -> [0, 1)
        compressed = excess / (1.0 + 0.5 * excess)
        y_tm[hi] = shoulder_start + (1.0 - shoulder_start) * np.clip(compressed, 0.0, 1.0)

    # Mild black-floor anchor only for hazy/matte low-contrast outputs
    p02 = float(np.percentile(y_tm, 2))
    p95 = float(np.percentile(y_tm, 95))
    if p02 > 0.07 and (p95 - p02) < 0.72:
        floor = min(0.06, p02 * 0.55)
        y_tm = np.clip((y_tm - floor) / max(1e-4, 1.0 - floor), 0.0, 1.0)

    ycrcb[..., 0] = np.clip(y_tm, 0.0, 1.0)
    out = cv2.cvtColor(_to_u8(ycrcb), cv2.COLOR_YCrCb2RGB)
    return _to_f32(out)


def virtual_mertens_fusion(
    rgb: np.ndarray,
    ev_gammas: tuple[float, float, float] = (1.35, 1.00, 0.86),
    contrast_w: float = 0.80,
    sat_w: float = 0.55,
    exp_w: float = 0.90,
    blend: float = 0.50,
) -> np.ndarray:
    """Fuse three virtual luminance-bracketed exposures using Mertens pyramids."""
    u8 = _to_u8(rgb)
    ycrcb0 = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb).astype(np.float32) / 255.0
    y0 = np.clip(ycrcb0[..., 0], 1e-4, 1.0)

    frames = []
    for g in ev_gammas:
        yc = ycrcb0.copy()
        yc[..., 0] = np.power(y0, g)
        frames.append(cv2.cvtColor(_to_u8(yc), cv2.COLOR_YCrCb2RGB))

    merge = cv2.createMergeMertens(
        contrast_weight=contrast_w,
        saturation_weight=sat_w,
        exposure_weight=exp_w,
    )
    fused = merge.process(frames)
    fused = np.nan_to_num(fused, nan=0.0, posinf=1.0, neginf=0.0)
    p995 = float(np.percentile(fused, 99.8))
    if p995 > 1e-4:
        fused = fused / max(1.0, p995)
    fused = np.clip(fused, 0.0, 1.0).astype(np.float32)
    return np.clip(blend * fused + (1.0 - blend) * rgb, 0.0, 1.0).astype(np.float32)


def split_denoise_and_detail(
    rgb: np.ndarray,
    chroma_sigma: float = 24.0,
    luma_sigma: float = 11.0,
    detail_gain: float = 0.28,
    noise_corridor: float = 0.014,
) -> np.ndarray:
    """Suppress night chroma speckle and flat-region noise while sharpening real edges."""
    u8 = _to_u8(rgb)
    ycrcb = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)

    # 1. Strong edge-preserving chroma denoise (eliminates blotchy color noise)
    cr = cv2.bilateralFilter(ycrcb[..., 1], d=7, sigmaColor=chroma_sigma, sigmaSpace=21)
    cb = cv2.bilateralFilter(ycrcb[..., 2], d=7, sigmaColor=chroma_sigma, sigmaSpace=21)

    # 2. Luma base/detail decomposition with edge-gated detail boost & soft coring
    y_u8 = ycrcb[..., 0]
    y_f = y_u8.astype(np.float32) / 255.0
    base_f = cv2.bilateralFilter(y_u8, d=5, sigmaColor=luma_sigma, sigmaSpace=7).astype(np.float32) / 255.0
    detail = y_f - base_f

    # Compute local gradient magnitude normalized softly to gate detail boost to true edges
    gx = cv2.Sobel(base_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(base_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge_mask = np.clip((grad - 0.04) / 0.16, 0.0, 1.0)

    # Softly core tiny micro-fluctuations in flat shadow areas while boosting true edges
    abs_d = np.abs(detail)
    flat_suppress = np.where(abs_d < noise_corridor, 0.35 + 0.65 * (abs_d / max(1e-5, noise_corridor)), 1.0)
    detail_out = detail * ((1.0 - edge_mask) * flat_suppress + edge_mask * (1.0 + detail_gain))
    # Hard clamp detail perturbation to prevent ringing halos
    detail_out = np.clip(detail_out, -0.09, 0.09)

    y_out = np.clip(base_f + detail_out, 0.0, 1.0)
    out_ycrcb = np.stack([_to_u8(y_out), cr, cb], axis=-1)
    return _to_f32(cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2RGB))


def soft_color_balance(rgb: np.ndarray, strength: float = 0.12) -> np.ndarray:
    """Subtle Gray-World cast damping (preserves warm/cool scene mood)."""
    means = rgb.reshape(-1, 3).mean(axis=0)
    avg = float(means.mean())
    if avg < 1e-4 or float(means.min()) < 1e-4:
        return rgb
    gains = np.clip(avg / means, 0.85, 1.15)
    gains = 1.0 + strength * (gains - 1.0)
    return np.clip(rgb * gains[None, None, :], 0.0, 1.0).astype(np.float32)


def chroma_only_denoise(
    rgb: np.ndarray,
    chroma_sigma: float = 22.0,
    chroma_space: float = 19.0,
) -> np.ndarray:
    """Suppress night color speckle in Cb/Cr while keeping Y luminance 100% razor-sharp."""
    ycrcb = cv2.cvtColor(_to_u8(rgb), cv2.COLOR_RGB2YCrCb)
    cr = cv2.bilateralFilter(ycrcb[..., 1], d=7, sigmaColor=chroma_sigma, sigmaSpace=chroma_space)
    cb = cv2.bilateralFilter(ycrcb[..., 2], d=7, sigmaColor=chroma_sigma, sigmaSpace=chroma_space)
    out_ycrcb = np.stack([ycrcb[..., 0], cr, cb], axis=-1)
    return _to_f32(cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2RGB))


def edge_gated_crisp(
    rgb: np.ndarray,
    in_rgb: np.ndarray,
    gain: float = 0.35,
    sigma: float = 0.85,
    clamp_lim: float = 0.04,
) -> np.ndarray:
    """Zero-blur edge-gated Y-channel micro-detail boost (strictly skips flat dark noise/blocks)."""
    y_in = (0.299 * in_rgb[..., 0] + 0.587 * in_rgb[..., 1] + 0.114 * in_rgb[..., 2]).astype(np.float32)
    y_sm = cv2.GaussianBlur(y_in, (0, 0), sigmaX=2.0)
    gx = cv2.Sobel(y_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_sm, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    edge_gate = np.clip((grad - 0.018) / 0.050, 0.0, 1.0)

    ycrcb = cv2.cvtColor(_to_u8(rgb), cv2.COLOR_RGB2YCrCb).astype(np.float32) / 255.0
    y = ycrcb[..., 0]
    detail = np.clip(y - cv2.GaussianBlur(y, (0, 0), sigmaX=sigma), -clamp_lim, clamp_lim)
    ycrcb[..., 0] = np.clip(y + gain * detail * edge_gate, 0.0, 1.0)
    return _to_f32(cv2.cvtColor(_to_u8(ycrcb), cv2.COLOR_YCrCb2RGB))


def suppress_dark_blocks(
    rgb: np.ndarray,
    in_rgb: np.ndarray,
    blk_thr: float = 0.068,
    blk_weight: float = 0.65,
) -> np.ndarray:
    """Optional anchor keeping textureless crushed JPEG shadow blocks deep & clean."""
    y_in = (0.299 * in_rgb[..., 0] + 0.587 * in_rgb[..., 1] + 0.114 * in_rgb[..., 2]).astype(np.float32)
    y_sm = cv2.GaussianBlur(y_in, (0, 0), sigmaX=2.0)
    gx = cv2.Sobel(y_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_sm, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    dead = np.clip((blk_thr - y_sm) / 0.036, 0.0, 1.0) * np.clip((0.035 - grad) / 0.025, 0.0, 1.0)
    w = cv2.GaussianBlur((dead * blk_weight).astype(np.float32), (0, 0), sigmaX=2.0)[..., None]
    return np.clip(rgb * (1.0 - w) + np.clip(in_rgb * 1.15, 0.0, 1.0) * w, 0.0, 1.0).astype(np.float32)


def auto_jpeg_dark_clean(
    rgb: np.ndarray,
    in_rgb: np.ndarray,
) -> np.ndarray:
    """Detect crushed 8x8 JPEG shadow blocks automatically and clean only flat dark zones.

    Returns the input image unchanged on clean uncompressed/textured photos so
    paired and unpaired benchmark sharpness is fully preserved.
    """
    y_in = (0.299 * in_rgb[..., 0] + 0.587 * in_rgb[..., 1] + 0.114 * in_rgb[..., 2]).astype(np.float32)
    if float((y_in < 0.09).mean()) < 0.25:
        return rgb
    dx = np.abs(np.diff(y_in, axis=1))
    dy = np.abs(np.diff(y_in, axis=0))
    bx = (np.arange(dx.shape[1]) % 8 == 7)
    by = (np.arange(dy.shape[0]) % 8 == 7)
    dark_x = (y_in[:, :-1] < 0.09) & (y_in[:, 1:] < 0.09)
    dark_y = (y_in[:-1, :] < 0.09) & (y_in[1:, :] < 0.09)
    zx_b = (dx[:, bx] * dark_x[:, bx]).sum() / max(1, dark_x[:, bx].sum())
    zx_i = (dx[:, ~bx] * dark_x[:, ~bx]).sum() / max(1, dark_x[:, ~bx].sum())
    zy_b = (dy[by, :] * dark_y[by, :]).sum() / max(1, dark_y[by, :].sum())
    zy_i = (dy[~by, :] * dark_y[~by, :]).sum() / max(1, dark_y[~by, :].sum())
    b8_ratio = 0.5 * (zx_b / max(1e-6, zx_i) + zy_b / max(1e-6, zy_i))
    flat_dark = float(((dx < 0.004) & dark_x).sum() / max(1, dark_x.sum()))
    s_b8 = np.clip((b8_ratio - 1.22) / 0.55, 0.0, 1.0)
    s_fl = np.clip((flat_dark - 0.80) / 0.14, 0.0, 1.0)
    sev = float(np.clip(0.65 * s_b8 + 0.35 * s_fl, 0.0, 1.0))
    if sev < 0.08:
        return rgb

    y_sm = cv2.GaussianBlur(y_in, (0, 0), sigmaX=2.2)
    gx = cv2.Sobel(y_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_sm, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    # 1. Soft bilateral deblock exclusively on dim flat JPEG transition zones
    dim_w = np.clip((0.135 - y_sm) / 0.060, 0.0, 1.0) * np.clip((0.048 - grad) / 0.032, 0.0, 1.0)
    dim_w = cv2.GaussianBlur((dim_w * sev * 0.85).astype(np.float32), (0, 0), sigmaX=2.0)[..., None]
    out_db = _to_f32(cv2.bilateralFilter(_to_u8(rgb), d=9, sigmaColor=24, sigmaSpace=14))
    out = rgb * (1.0 - dim_w) + out_db * dim_w

    # 2. Smoothly anchor dead crushed shadow macroblocks to clean deep charcoal
    dead_w = np.clip((0.082 - y_sm) / 0.040, 0.0, 1.0) * np.clip((0.040 - grad) / 0.028, 0.0, 1.0)
    dead_w = cv2.GaussianBlur((dead_w * sev * 0.82).astype(np.float32), (0, 0), sigmaX=2.4)[..., None]
    in_char = cv2.GaussianBlur(np.clip(in_rgb * 1.08, 0.0, 1.0).astype(np.float32), (0, 0), sigmaX=1.6)
    return np.clip(out * (1.0 - dead_w) + in_char * dead_w, 0.0, 1.0).astype(np.float32)


def adaptive_isp_finish(
    pred_rgb: np.ndarray,
    in_rgb: np.ndarray,
    use_exp_gate: bool = True,
    use_tone_map: bool = True,
    use_mertens: bool = True,
    use_denoise_detail: bool = False,
    use_chroma_denoise: bool = False,
    use_wb: bool = False,
    use_edge_crisp: bool = False,
    use_anti_block: bool = False,
    use_auto_deblock: bool = False,
) -> np.ndarray:
    """Run the modular zero-training Adaptive ISP Finish pipeline."""
    out = np.clip(pred_rgb, 0.0, 1.0).astype(np.float32)
    in_f = np.clip(in_rgb, 0.0, 1.0).astype(np.float32)
    if use_exp_gate:
        out = apply_exp_gate(out, in_f)
    if use_tone_map:
        out = adaptive_tone_map_y(out)
    if use_mertens:
        out = virtual_mertens_fusion(out)
        # Keep true black night skies from turning milky gray
        y_in_map = 0.299 * in_f[..., 0] + 0.587 * in_f[..., 1] + 0.114 * in_f[..., 2]
        if float(np.percentile(y_in_map, 10)) < 0.03:
            sky_w = np.clip((0.045 - y_in_map) / 0.035, 0.0, 1.0)[..., None] * 0.55
            out = out * (1.0 - sky_w) + in_f * sky_w
    if use_anti_block:
        out = suppress_dark_blocks(out, in_f)
    elif use_auto_deblock:
        out = auto_jpeg_dark_clean(out, in_f)
    if use_edge_crisp:
        out = edge_gated_crisp(out, in_f)
    if use_denoise_detail:
        out = split_denoise_and_detail(out)
    elif use_chroma_denoise:
        out = chroma_only_denoise(out)
    if use_wb:
        out = soft_color_balance(out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)

