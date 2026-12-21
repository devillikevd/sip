"""Phase 3 Lightweight & Efficient Hybrid Architectures (target 2-8M params).

Variants:
  1. LightHybridMIRNet (L_MIR): Reduced-channel/depth MIRNet + Phase 2 Illumination/SNR/AFF.
  2. HybridRestormer   (L_RST): Restormer-style MDTA + GDFN 3-scale U-Net + Phase 2 Illumination/SNR/AFF.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import MIRNet
from models.adaptive_fusion import AdaptiveFeatureFusion, compute_snr_map
from models.hybrid_mirnet import (
    FinalRefinementBlock,
    _hvi_to_rgb,
    _pad_to_multiple,
    _rgb_to_hvi,
    _rgb_to_ycbcr,
    _run_mirnet_features,
    _ycbcr_to_rgb,
)
from models.illumination_curve import IlluminationCurveEstimator


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for (B, C, H, W) tensors."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class MDTA(nn.Module):
    """Multi-Dconv Head Transposed Self-Attention (Restormer)."""

    def __init__(self, dim: int, num_heads: int = 4, bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dw = nn.Conv2d(
            dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=bias
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        head_dim = c // self.num_heads
        q = q.reshape(b, self.num_heads, head_dim, h * w)
        k = k.reshape(b, self.num_heads, head_dim, h * w)
        v = v.reshape(b, self.num_heads, head_dim, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).reshape(b, c, h, w)
        return self.project_out(out)


class GDFN(nn.Module):
    """Gated-Dconv Feed-Forward Network (Restormer)."""

    def __init__(self, dim: int, ffn_expansion: float = 2.0, bias: bool = False):
        super().__init__()
        hidden = int(dim * ffn_expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2, bias=bias
        )
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ffn_expansion: float = 2.0):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = MDTA(dim, num_heads=num_heads)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim, ffn_expansion=ffn_expansion)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class RestormerBackbone(nn.Module):
    """Compact 3-level Restormer-style U-Net returning (restored_rgb, pre_head_features)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        dim: int = 48,
        num_blocks: tuple[int, int, int] = (2, 3, 4),
        heads: tuple[int, int, int] = (2, 4, 8),
    ):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=3, padding=1, bias=False)

        self.enc1 = nn.Sequential(*[TransformerBlock(dim, heads[0]) for _ in range(num_blocks[0])])
        self.down1 = nn.Conv2d(dim, dim * 2, kernel_size=4, stride=2, padding=1, bias=False)

        self.enc2 = nn.Sequential(*[TransformerBlock(dim * 2, heads[1]) for _ in range(num_blocks[1])])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, kernel_size=4, stride=2, padding=1, bias=False)

        self.latent = nn.Sequential(*[TransformerBlock(dim * 4, heads[2]) for _ in range(num_blocks[2])])

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False),
        )
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.dec2 = nn.Sequential(*[TransformerBlock(dim * 2, heads[1]) for _ in range(num_blocks[1])])

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
        )
        self.reduce1 = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)
        self.dec1 = nn.Sequential(*[TransformerBlock(dim, heads[0]) for _ in range(num_blocks[0])])

        self.refinement = nn.Sequential(*[TransformerBlock(dim, heads[0]) for _ in range(2)])
        self.out_conv = nn.Conv2d(dim, out_channels, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_pad, pads = _pad_to_multiple(x, multiple=4)
        e1 = self.enc1(self.patch_embed(x_pad))
        e2 = self.enc2(self.down1(e1))
        lat = self.latent(self.down2(e2))

        d2 = self.dec2(self.reduce2(torch.cat([self.up2(lat), e2], dim=1)))
        d1 = self.dec1(self.reduce1(torch.cat([self.up1(d2), e1], dim=1)))
        feat = self.refinement(d1)
        out = self.out_conv(feat) + x_pad

        pad_h, pad_w = pads
        h = out.size(2) - pad_h
        w = out.size(3) - pad_w
        return out[:, :, :h, :w], feat[:, :, :h, :w]


class LightHybridMIRNet(nn.Module):
    """Lightweight MIRNet-based Hybrid (~5.5M params) with Phase 2 Illumination + SNR + AFF."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_features: int = 32,
        illum_base_channels: int = 24,
        num_iters: int = 8,
        num_MSRB: int = 2,
        num_RRG: int = 2,
        use_illum_attn: bool = True,
        use_snr_prior: bool = True,
        color_space: str = "srgb",
    ):
        super().__init__()
        self.use_illum_attn = use_illum_attn
        self.use_snr_prior = use_snr_prior
        self.color_space = color_space.lower()

        self.illumination = IlluminationCurveEstimator(
            in_channels=in_channels,
            base_channels=illum_base_channels,
            feature_channels=num_features,
            num_iters=num_iters,
        )
        self.mirnet = MIRNet(
            in_c=in_channels,
            out_c=out_channels,
            num_features=num_features,
            kernel_size=3,
            stride=2,
            num_MSRB=num_MSRB,
            num_RRG=num_RRG,
            height=3,
            width=2,
            bias=False,
        )
        self.fusion = AdaptiveFeatureFusion(
            in_channels=in_channels,
            feature_channels=num_features,
            reduction=4,
            use_illum_attn=use_illum_attn,
            use_snr_prior=use_snr_prior,
        )
        self.refinement = FinalRefinementBlock(feature_channels=num_features, out_channels=out_channels)

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        x_clamped = torch.clamp(x, 0.0, 1.0)
        illum_out = self.illumination(x_clamped, return_dict=True)
        illum_enhanced = illum_out["enhanced"]
        illum_features = illum_out["features"]
        illum_map = illum_out["illumination_map"]
        snr_map = compute_snr_map(x_clamped) if self.use_snr_prior else None

        mir_out, mir_features = _run_mirnet_features(
            self.mirnet, illum_enhanced, silence_prints=True, use_checkpoint=getattr(self, "grad_checkpoint", False)
        )
        fused_features, fusion_weights = self.fusion(
            x_clamped,
            mir_features,
            illum_features,
            return_weights=True,
            illumination_map=illum_map if self.use_illum_attn else None,
            snr_map=snr_map,
        )
        refined_residual = self.refinement(fused_features)
        if self.color_space == "ycbcr":
            base_cs = _rgb_to_ycbcr(torch.clamp(mir_out, 0.0, 1.0).float())
            enhanced = torch.clamp(_ycbcr_to_rgb(base_cs + refined_residual.float()), 0.0, 1.0).to(mir_out.dtype)
        elif self.color_space == "hvi":
            base_cs = _rgb_to_hvi(torch.clamp(mir_out, 0.0, 1.0).float())
            enhanced = torch.clamp(_hvi_to_rgb(base_cs + refined_residual.float()), 0.0, 1.0).to(mir_out.dtype)
        else:
            enhanced = torch.clamp(mir_out + refined_residual, 0.0, 1.0)

        if not return_dict:
            return enhanced
        return {
            "enhanced": enhanced,
            "illum_enhanced": illum_enhanced,
            "mirnet_output": torch.clamp(mir_out, 0.0, 1.0),
            "illumination_map": illum_map,
            "curve_maps": illum_out["curve_maps"],
            "fusion_weights": fusion_weights,
            "fused_features": fused_features,
            "snr_map": snr_map,
        }


class HybridRestormer(nn.Module):
    """Restormer-style Efficient Attention Hybrid (~3-5M params) with Phase 2 Illumination + SNR + AFF."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        dim: int = 48,
        illum_base_channels: int = 24,
        num_iters: int = 8,
        num_blocks: tuple[int, int, int] = (2, 3, 4),
        heads: tuple[int, int, int] = (2, 4, 8),
        use_illum_attn: bool = True,
        use_snr_prior: bool = True,
        color_space: str = "srgb",
        use_dmef: bool = False,
    ):
        super().__init__()
        self.use_illum_attn = use_illum_attn
        self.use_snr_prior = use_snr_prior
        self.color_space = color_space.lower()
        self.use_dmef = use_dmef
        self.dmef = None
        if use_dmef:
            from models.dmef import DifferentiableMEFHead
            self.dmef = DifferentiableMEFHead()

        self.illumination = IlluminationCurveEstimator(
            in_channels=in_channels,
            base_channels=illum_base_channels,
            feature_channels=dim,
            num_iters=num_iters,
        )
        self.backbone = RestormerBackbone(
            in_channels=in_channels,
            out_channels=out_channels,
            dim=dim,
            num_blocks=num_blocks,
            heads=heads,
        )
        self.fusion = AdaptiveFeatureFusion(
            in_channels=in_channels,
            feature_channels=dim,
            reduction=4,
            use_illum_attn=use_illum_attn,
            use_snr_prior=use_snr_prior,
        )
        self.refinement = FinalRefinementBlock(feature_channels=dim, out_channels=out_channels)

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        x_clamped = torch.clamp(x, 0.0, 1.0)
        illum_out = self.illumination(x_clamped, return_dict=True)
        illum_enhanced = illum_out["enhanced"]
        illum_features = illum_out["features"]
        illum_map = illum_out["illumination_map"]
        snr_map = compute_snr_map(x_clamped) if self.use_snr_prior else None

        rest_out, rest_features = self.backbone(illum_enhanced)
        fused_features, fusion_weights = self.fusion(
            x_clamped,
            rest_features,
            illum_features,
            return_weights=True,
            illumination_map=illum_map if self.use_illum_attn else None,
            snr_map=snr_map,
        )
        refined_residual = self.refinement(fused_features)
        if self.color_space == "ycbcr":
            base_cs = _rgb_to_ycbcr(torch.clamp(rest_out, 0.0, 1.0).float())
            enhanced = torch.clamp(_ycbcr_to_rgb(base_cs + refined_residual.float()), 0.0, 1.0).to(rest_out.dtype)
        elif self.color_space == "hvi":
            base_cs = _rgb_to_hvi(torch.clamp(rest_out, 0.0, 1.0).float())
            enhanced = torch.clamp(_hvi_to_rgb(base_cs + refined_residual.float()), 0.0, 1.0).to(rest_out.dtype)
        else:
            enhanced = torch.clamp(rest_out + refined_residual, 0.0, 1.0)
        if self.dmef is not None:
            enhanced = self.dmef(x_clamped, enhanced).to(rest_out.dtype)

        if not return_dict:
            return enhanced
        return {
            "enhanced": enhanced,
            "illum_enhanced": illum_enhanced,
            "mirnet_output": torch.clamp(rest_out, 0.0, 1.0),
            "illumination_map": illum_map,
            "curve_maps": illum_out["curve_maps"],
            "fusion_weights": fusion_weights,
            "fused_features": fused_features,
            "snr_map": snr_map,
        }

