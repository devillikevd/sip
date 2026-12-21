"""Phase 6: Complete Training Pipeline for Hybrid MIRNet and Ablation Configs A-D.

Supports:
  - Paired LOL dataset loading & synchronized random crop/flip augmentation
  - Weighted multi-term loss (L1 + SSIM + Color Consistency + Illumination Smoothness + Optional Perceptual)
  - AdamW optimizer + CosineAnnealingLR scheduler + gradient clipping
  - Optional CUDA Automatic Mixed Precision (--amp) for fast Google Colab GPU training
  - Checkpoint saving (best_model.pth & latest_checkpoint.pth) and full --resume
  - Fixed random seeds, CSV/JSON/TensorBoard logs, and automatic curve plotting
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from contextlib import nullcontext
import json
import random
import subprocess
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import LoLDataset, PairedRandomPatchDataset
from losses import HybridEnhancementLoss
from models.hybrid_mirnet import CONFIG_DESCRIPTIONS, build_ablation_model
from utils import batch_psnr, batch_ssim


def set_seed(seed: int = 42, cudnn_benchmark: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = not cudnn_benchmark
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def get_gpu_telemetry() -> tuple[float, float]:
    """Return (temperature_c, sm_clock_mhz) via nvidia-smi, or (-1.0, -1.0)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode().strip()
        line = out.splitlines()[0]
        temp_s, clk_s = [x.strip() for x in line.split(",")[:2]]
        return float(temp_s), float(clk_s)
    except Exception:
        return -1.0, -1.0


class ModelEMA:
    """Exponential Moving Average of model parameters stored on CPU to save VRAM."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        self._backup: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for k, v in model.state_dict().items():
            v_cpu = v.detach().cpu()
            if v_cpu.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v_cpu, alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v_cpu)

    def apply_to(self, model: torch.nn.Module):
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        dev = next(model.parameters()).device
        model.load_state_dict({k: v.to(dev) for k, v in self.shadow.items()}, strict=True)

    def restore(self, model: torch.nn.Module):
        if self._backup is not None:
            model.load_state_dict(self._backup, strict=True)
            self._backup = None

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor], device: torch.device):
        self.shadow = {k: v.cpu().clone() for k, v in state.items()}


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def train_one_epoch(
    loader: DataLoader,
    model: torch.nn.Module,
    criterion: HybridEnhancementLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    max_steps: int | None = None,
    grad_accum: int = 1,
    ema: ModelEMA | None = None,
    channels_last: bool = False,
    teacher: torch.nn.Module | None = None,
    distill_weight: float = 0.0,
    feat_distill_weight: float = 0.0,
    is_ddp: bool = False,
    show_progress: bool = True,
    ema_target: torch.nn.Module | None = None,
) -> dict[str, float]:
    model.train()
    running = {
        "total": 0.0,
        "l1": 0.0,
        "ssim_loss": 0.0,
        "color": 0.0,
        "smooth": 0.0,
        "perceptual": 0.0,
        "fft": 0.0,
        "brightness": 0.0,
        "illum_sup": 0.0,
        "illum_aux": 0.0,
        "gate_reg": 0.0,
        "distill": 0.0,
        "psnr": 0.0,
        "ssim": 0.0,
    }
    count = 0
    grad_accum = max(1, int(grad_accum))
    use_amp = scaler is not None and device.type == "cuda"
    optimizer.zero_grad(set_to_none=True)

    total_batches = min(len(loader), max_steps) if max_steps is not None else len(loader)
    iterator = tqdm(loader, desc="Train", leave=False) if show_progress else loader
    for idx, (low, high) in enumerate(iterator):
        if max_steps is not None and idx >= max_steps:
            break
        low = low.to(device, memory_format=torch.channels_last if channels_last else torch.contiguous_format)
        high = high.to(device, memory_format=torch.channels_last if channels_last else torch.contiguous_format)
        should_step = ((idx + 1) % grad_accum == 0) or ((idx + 1) == total_batches)
        sync_ctx = nullcontext() if (not is_ddp or should_step) else model.no_sync()

        with sync_ctx:
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(low, return_dict=True)
                t_out = None
                if teacher is not None and (distill_weight > 0.0 or feat_distill_weight > 0.0):
                    with torch.no_grad():
                        t_out = teacher(low, return_dict=True)
            with torch.amp.autocast("cuda", enabled=False):
                outputs_fp32 = {
                    k: (v.float() if torch.is_tensor(v) else v)
                    for k, v in outputs.items()
                }
                loss, terms = criterion(outputs_fp32, high.float(), low.float())
                l_distill = loss.new_zeros(())
                if t_out is not None:
                    if distill_weight > 0.0:
                        l_distill = l_distill + distill_weight * torch.nn.functional.l1_loss(
                            outputs_fp32["enhanced"], t_out["enhanced"].detach().float()
                        )
                    if feat_distill_weight > 0.0 and "fused_features" in outputs_fp32 and "fused_features" in t_out:
                        fs = outputs_fp32["fused_features"]
                        ft = t_out["fused_features"].detach().float()
                        s_stat = torch.cat([fs.mean(dim=1, keepdim=True), fs.std(dim=1, keepdim=True)], dim=1)
                        t_stat = torch.cat([ft.mean(dim=1, keepdim=True), ft.std(dim=1, keepdim=True)], dim=1)
                        l_distill = l_distill + feat_distill_weight * torch.nn.functional.l1_loss(s_stat, t_stat)
                    loss = loss + l_distill
                terms["distill"] = float(l_distill.item())
                terms["total"] = float(loss.item())
                loss_scaled = loss / grad_accum

            if use_amp:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

        if should_step:
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(ema_target if ema_target is not None else model)

        pred = outputs["enhanced"].detach().float()
        for k, v in terms.items():
            running[k] += v
        running["psnr"] += batch_psnr(high, pred)
        running["ssim"] += batch_ssim(high, pred)
        count += 1
        del outputs, outputs_fp32, loss, loss_scaled, pred, low, high

    if count == 0:
        raise RuntimeError("Training DataLoader produced 0 batches.")
    return {k: v / count for k, v in running.items()}


@torch.no_grad()
def validate_epoch(
    loader: DataLoader,
    model: torch.nn.Module,
    criterion: HybridEnhancementLoss,
    device: torch.device,
    max_steps: int | None = None,
    use_amp: bool = False,
    channels_last: bool = False,
) -> dict[str, float]:
    model.eval()
    running = {
        "total": 0.0,
        "l1": 0.0,
        "ssim_loss": 0.0,
        "color": 0.0,
        "smooth": 0.0,
        "perceptual": 0.0,
        "fft": 0.0,
        "brightness": 0.0,
        "illum_sup": 0.0,
        "illum_aux": 0.0,
        "gate_reg": 0.0,
        "psnr": 0.0,
        "ssim": 0.0,
        "bright_err": 0.0,
        "abs_bright_err": 0.0,
    }
    count = 0
    amp_enabled = bool(use_amp and device.type == "cuda")

    for idx, (low, high) in enumerate(tqdm(loader, desc="Valid", leave=False)):
        if max_steps is not None and idx >= max_steps:
            break
        low = low.to(device, memory_format=torch.channels_last if channels_last else torch.contiguous_format)
        high = high.to(device, memory_format=torch.channels_last if channels_last else torch.contiguous_format)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(low, return_dict=True)
        with torch.amp.autocast("cuda", enabled=False):
            outputs_fp32 = {
                k: (v.float() if torch.is_tensor(v) else v)
                for k, v in outputs.items()
            }
            del outputs
            _, terms = criterion(outputs_fp32, high.float(), low.float())

        pred = outputs_fp32["enhanced"]
        for k, v in terms.items():
            running[k] += v
        running["psnr"] += batch_psnr(high, pred)
        running["ssim"] += batch_ssim(high, pred)
        lum_p = (0.299 * pred[:, 0] + 0.587 * pred[:, 1] + 0.114 * pred[:, 2]).mean(dim=(1, 2))
        lum_h = (0.299 * high[:, 0] + 0.587 * high[:, 1] + 0.114 * high[:, 2]).mean(dim=(1, 2))
        b_err = (lum_p - lum_h).mean().item()
        running["bright_err"] += b_err
        running["abs_bright_err"] += abs(b_err)
        count += 1
        del outputs_fp32, pred, low, high

    if count == 0:
        raise RuntimeError("Validation DataLoader produced 0 batches.")
    return {k: v / count for k, v in running.items()}


def save_training_curves(history_df: pd.DataFrame, out_path: str):
    if history_df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    val_df = history_df.dropna(subset=["val_psnr"])

    axes[0].plot(history_df["epoch"], history_df["train_total"], label="Train Loss")
    axes[0].plot(val_df["epoch"], val_df["val_total"], label="Val Loss")
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["train_psnr"], label="Train PSNR")
    axes[1].plot(val_df["epoch"], val_df["val_psnr"], label="Val PSNR")
    axes[1].set_title("PSNR (dB)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(history_df["epoch"], history_df["train_ssim"], label="Train SSIM")
    axes[2].plot(val_df["epoch"], val_df["val_ssim"], label="Val SSIM")
    axes[2].set_title("SSIM")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Hybrid MIRNet + Illumination Curve Fusion (Configs A-G)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="D",
        choices=["A", "B", "C", "D", "E", "F", "G", "L_MIR", "L_RST"],
    )
    parser.add_argument("--train_low", type=str, default="data/LOL/our485/low")
    parser.add_argument("--train_high", type=str, default="data/LOL/our485/high")
    parser.add_argument("--val_low", type=str, default="data/LOL/eval15/low")
    parser.add_argument("--val_high", type=str, default="data/LOL/eval15/high")
    parser.add_argument("--output_dir", type=str, default="experiments/config_D")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--val_batch_size", type=int, default=1)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--val_mode", type=str, default="full", choices=["crop", "resize", "full"])
    parser.add_argument("--val_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--l1_weight", type=float, default=1.0)
    parser.add_argument("--ssim_weight", type=float, default=0.25)
    parser.add_argument("--color_weight", type=float, default=0.10)
    parser.add_argument("--smooth_weight", type=float, default=0.05)
    parser.add_argument("--perceptual_weight", type=float, default=0.0)
    parser.add_argument("--use_charbonnier", action="store_true")
    parser.add_argument("--fft_weight", type=float, default=0.0)
    parser.add_argument("--brightness_weight", type=float, default=0.0)
    parser.add_argument("--illum_sup_weight", type=float, default=0.0)
    parser.add_argument("--illum_aux_weight", type=float, default=0.0)
    parser.add_argument("--gate_reg_weight", type=float, default=0.0)
    parser.add_argument("--use_illum_attn", action="store_true")
    parser.add_argument("--use_snr_prior", action="store_true")
    parser.add_argument("--color_space", type=str, default="srgb", choices=["srgb", "ycbcr", "hvi"])
    parser.add_argument("--ema_decay", type=float, default=0.0, help="EMA decay (e.g. 0.999); 0 disables EMA")
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--early_stop_patience", type=int, default=0, help="0 disables early stopping")
    parser.add_argument("--grad_checkpoint", action="store_true")
    parser.add_argument("--channels_last", action="store_true")
    parser.add_argument("--cudnn_benchmark", action="store_true")
    parser.add_argument("--rot90", action="store_true")
    parser.add_argument("--auto_resume", action="store_true")
    parser.add_argument("--val_every", type=int, default=1, help="Validate every N epochs")
    parser.add_argument("--val_last_n", type=int, default=10, help="Always validate every epoch for the last N epochs")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init_weights", type=str, default=None, help="Load model weights only for fresh fine-tuning")
    parser.add_argument("--init_mirnet", type=str, default=None, help="Load MIRNet backbone weights strictly into model.mirnet")
    parser.add_argument("--freeze_mirnet", action="store_true", help="Freeze model.mirnet parameters during training")
    parser.add_argument("--teacher_cfg", type=str, default=None)
    parser.add_argument("--teacher_ckpt", type=str, default=None)
    parser.add_argument("--teacher_use_p2", action="store_true")
    parser.add_argument("--teacher_color_space", type=str, default="srgb")
    parser.add_argument("--distill_weight", type=float, default=0.0)
    parser.add_argument("--feat_distill_weight", type=float, default=0.0)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--cache_ram", action="store_true", help="Preload dataset images in RAM")
    parser.add_argument("--ddp", action="store_true", help="Enable DistributedDataParallel via torchrun")
    parser.add_argument("--use_dmef", action="store_true", help="Attach 3.3K-param Differentiable MEF head (L_RST)")
    return parser.parse_args()


def main():
    args = parse_args()
    is_ddp = bool(args.ddp and int(os.environ.get("WORLD_SIZE", "1")) > 1)
    if is_ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        is_main = rank == 0
        set_seed(args.seed + rank, cudnn_benchmark=args.cudnn_benchmark)
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        is_main = True
        set_seed(args.seed, cudnn_benchmark=args.cudnn_benchmark)
        device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    log_dir = os.path.join(args.output_dir, "logs")
    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

    train_patch_size = None if (args.patch_size is None or args.patch_size <= 0) else args.patch_size
    train_ds = PairedRandomPatchDataset(
        args.train_low,
        args.train_high,
        patch_size=train_patch_size,
        augment=True,
        rot90=args.rot90,
        cache_ram=args.cache_ram,
    )
    has_val = args.val_low.lower() != "none" and args.val_high.lower() != "none"
    val_ds = (
        LoLDataset(args.val_low, args.val_high, img_size=args.val_size, mode=args.val_mode, cache_ram=args.cache_ram)
        if (has_val and is_main)
        else None
    )

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if is_ddp
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        if val_ds is not None
        else None
    )

    model_kwargs = {}
    if args.config in ("D", "F", "G", "L_MIR", "L_RST"):
        model_kwargs = {
            "use_illum_attn": args.use_illum_attn,
            "use_snr_prior": args.use_snr_prior,
            "color_space": args.color_space,
        }
        if args.config == "L_RST" and args.use_dmef:
            model_kwargs["use_dmef"] = True
    model = build_ablation_model(args.config, **model_kwargs).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    if args.grad_checkpoint:
        model.grad_checkpoint = True
    total_params = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f"Config {args.config}: {CONFIG_DESCRIPTIONS[args.config]}")
        print(
            f"Device: {device} | Parameters: {total_params:,} | "
            f"grad_ckpt={args.grad_checkpoint} | channels_last={args.channels_last} | "
            f"ema={args.ema_decay} | ddp={is_ddp} (world={world_size})"
        )
        if val_loader is not None:
            print(
                f"Validation schedule: every {args.val_every} epochs, plus every epoch for last "
                f"{args.val_last_n} epochs (best-ckpt & early-stopping on validated epochs only)."
            )

    criterion = HybridEnhancementLoss(
        l1_weight=args.l1_weight,
        ssim_weight=args.ssim_weight,
        color_weight=args.color_weight,
        smooth_weight=args.smooth_weight,
        perceptual_weight=args.perceptual_weight,
        use_charbonnier=args.use_charbonnier,
        fft_weight=args.fft_weight,
        brightness_weight=args.brightness_weight,
        illum_sup_weight=args.illum_sup_weight,
        illum_aux_weight=args.illum_aux_weight,
        gate_reg_weight=args.gate_reg_weight,
    ).to(device)

    if args.init_mirnet and os.path.isfile(args.init_mirnet) and hasattr(model, "mirnet"):
        m_sd = torch.load(args.init_mirnet, map_location=device, weights_only=False)
        if isinstance(m_sd, dict) and "model_state_dict" in m_sd:
            m_sd = m_sd["model_state_dict"]
        model.mirnet.load_state_dict(m_sd, strict=True)
        print(f"Strictly loaded pretrained MIRNet weights into model.mirnet from {args.init_mirnet}")

    if args.freeze_mirnet and hasattr(model, "mirnet"):
        for p in model.mirnet.parameters():
            p.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Froze model.mirnet | Trainable wrapper parameters: {trainable:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if args.warmup_epochs > 0 and args.epochs > args.warmup_epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=args.warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs - args.warmup_epochs), eta_min=args.min_lr
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[args.warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=args.min_lr
        )
    scaler = torch.amp.GradScaler("cuda") if (args.amp and device.type == "cuda") else None
    ema = ModelEMA(model, decay=args.ema_decay) if (args.ema_decay > 0.0 and is_main) else None

    start_epoch = 0
    best_psnr = -1.0
    best_ema_psnr = -1.0
    no_improve = 0
    history = []

    latest_auto = os.path.join(ckpt_dir, "latest_checkpoint.pth")
    if args.auto_resume and not args.resume and os.path.isfile(latest_auto):
        args.resume = latest_auto

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ema is not None and ckpt.get("ema_state_dict") is not None:
            ema.load_state_dict(ckpt["ema_state_dict"], device)
        start_epoch = int(ckpt["epoch"]) + 1
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        best_ema_psnr = float(ckpt.get("best_ema_psnr", -1.0))
        history = list(ckpt.get("history", []))
        print(
            f"Resumed from {args.resume} at epoch {start_epoch} "
            f"(best_psnr={best_psnr:.4f}, best_ema_psnr={best_ema_psnr:.4f})"
        )
    elif args.init_weights and os.path.isfile(args.init_weights):
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        if args.use_dmef:
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"Warm-started L_RST+D-MEF (missing={len(missing)}, unexpected={len(unexpected)})")
        else:
            model.load_state_dict(state)
        if ema is not None:
            ema = ModelEMA(model, decay=args.ema_decay)
        print(f"Initialized model weights from {args.init_weights} for fresh fine-tuning")

    if args.init_mirnet and ema is not None and not (args.resume and os.path.isfile(args.resume)):
        ema = ModelEMA(model, decay=args.ema_decay)

    teacher = None
    if args.teacher_cfg and args.teacher_ckpt and os.path.isfile(args.teacher_ckpt):
        t_kwargs = {}
        if args.teacher_use_p2:
            t_kwargs = {"use_illum_attn": True, "use_snr_prior": True, "color_space": args.teacher_color_space}
        teacher = build_ablation_model(args.teacher_cfg, **t_kwargs).to(device).eval()
        t_ck = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
        t_sd = t_ck["model_state_dict"] if isinstance(t_ck, dict) and "model_state_dict" in t_ck else t_ck
        teacher.load_state_dict(t_sd)
        for p in teacher.parameters():
            p.requires_grad = False
        if args.channels_last:
            teacher = teacher.to(memory_format=torch.channels_last)
        print(f"Loaded distillation teacher {args.teacher_cfg} from {args.teacher_ckpt}")

    if is_ddp:
        dist.barrier()
        train_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        train_model = model

    writer = SummaryWriter(log_dir) if is_main else None
    state = None

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        t0 = time.perf_counter()
        tr = train_one_epoch(
            train_loader,
            train_model,
            criterion,
            optimizer,
            device,
            scaler=scaler,
            max_steps=args.max_steps,
            grad_accum=args.grad_accum,
            ema=ema,
            channels_last=args.channels_last,
            teacher=teacher,
            distill_weight=args.distill_weight,
            feat_distill_weight=args.feat_distill_weight,
            is_ddp=is_ddp,
            show_progress=is_main,
            ema_target=model,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

        epoch_1based = epoch + 1
        should_stop = False
        if is_main:
            do_val = val_loader is not None and (
                (epoch_1based % max(1, args.val_every) == 0)
                or (epoch_1based > max(0, args.epochs - args.val_last_n))
            )
            if do_val:
                va = validate_epoch(
                    val_loader,
                    model,
                    criterion,
                    device,
                    max_steps=args.max_steps,
                    use_amp=(args.amp and device.type == "cuda"),
                    channels_last=args.channels_last,
                )
                if ema is not None:
                    ema.apply_to(model)
                    va_ema = validate_epoch(
                        val_loader,
                        model,
                        criterion,
                        device,
                        max_steps=args.max_steps,
                        use_amp=(args.amp and device.type == "cuda"),
                        channels_last=args.channels_last,
                    )
                    ema.restore(model)
                else:
                    va_ema = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                va = None
                va_ema = None

        scheduler.step()
        if is_main:
            elapsed = time.perf_counter() - t0
            cur_lr = float(optimizer.param_groups[0]["lr"])
            gpu_temp_c, gpu_clock_mhz = get_gpu_telemetry() if device.type == "cuda" else (-1.0, -1.0)

            va_fields = (
                {f"val_{k}": v for k, v in va.items()}
                if va is not None
                else {
                    "val_total": float("nan"), "val_l1": float("nan"), "val_ssim_loss": float("nan"),
                    "val_color": float("nan"), "val_smooth": float("nan"), "val_perceptual": float("nan"),
                    "val_fft": float("nan"), "val_brightness": float("nan"), "val_psnr": float("nan"),
                    "val_ssim": float("nan"), "val_bright_err": float("nan"), "val_abs_bright_err": float("nan"),
                }
            )
            ema_fields = (
                {
                    "ema_val_psnr": va_ema["psnr"] if va_ema is not None else float("nan"),
                    "ema_val_ssim": va_ema["ssim"] if va_ema is not None else float("nan"),
                    "ema_val_bright_err": va_ema["bright_err"] if va_ema is not None else float("nan"),
                    "ema_val_abs_bright_err": va_ema["abs_bright_err"] if va_ema is not None else float("nan"),
                }
                if ema is not None
                else {}
            )
            row = {
                "epoch": epoch_1based,
                "lr": cur_lr,
                "epoch_time_s": elapsed,
                "gpu_temp_c": gpu_temp_c,
                "gpu_clock_mhz": gpu_clock_mhz,
                "validated": bool(do_val),
                **{f"train_{k}": v for k, v in tr.items()},
                **va_fields,
                **ema_fields,
            }
            history.append(row)

            writer.add_scalar("Loss/train", tr["total"], epoch_1based)
            writer.add_scalar("Metrics/train_psnr", tr["psnr"], epoch_1based)
            writer.add_scalar("LR", cur_lr, epoch_1based)
            if va is not None:
                writer.add_scalar("Loss/val", va["total"], epoch_1based)
                writer.add_scalar("Metrics/val_psnr", va["psnr"], epoch_1based)
                writer.add_scalar("Metrics/val_ssim", va["ssim"], epoch_1based)
            if va_ema is not None:
                writer.add_scalar("Metrics/ema_val_psnr", va_ema["psnr"], epoch_1based)
                writer.add_scalar("Metrics/ema_val_ssim", va_ema["ssim"], epoch_1based)

            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            if va is not None:
                ema_msg = f" | EMA Val PSNR: {va_ema['psnr']:.2f} dB" if va_ema is not None else ""
                val_msg = f"Val PSNR: {va['psnr']:.2f} dB, SSIM: {va['ssim']:.4f}, bErr: {va['bright_err']:+.4f}{ema_msg}"
            else:
                val_msg = "Val: skipped"
            print(
                f"[Epoch {epoch_1based}/{args.epochs}] "
                f"Train Loss: {tr['total']:.4f}, PSNR: {tr['psnr']:.2f} dB | "
                f"{val_msg} ({elapsed:.1f}s, {peak_mb:.0f}MB, {gpu_temp_c:.0f}C/{gpu_clock_mhz:.0f}MHz)",
                flush=True,
            )

            cur_val_psnr = va["psnr"] if va is not None else best_psnr
            cur_ema_psnr = va_ema["psnr"] if va_ema is not None else best_ema_psnr
            state = {
                "config": args.config,
                "epoch": epoch,
                "best_psnr": max(best_psnr, cur_val_psnr),
                "best_ema_psnr": max(best_ema_psnr, cur_ema_psnr) if ema is not None else -1.0,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.state_dict() if ema is not None else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "history": history,
                "args": vars(args),
            }
            torch.save(state, os.path.join(ckpt_dir, "latest_checkpoint.pth"))

            if do_val and va["psnr"] > best_psnr:
                best_psnr = va["psnr"]
                no_improve = 0
                state["best_psnr"] = best_psnr
                torch.save(state, os.path.join(ckpt_dir, "best_model.pth"))
            elif do_val:
                no_improve += 1

            if do_val and va_ema is not None and va_ema["psnr"] > best_ema_psnr:
                best_ema_psnr = va_ema["psnr"]
                state["best_ema_psnr"] = best_ema_psnr
                torch.save(state, os.path.join(ckpt_dir, "best_ema_model.pth"))

            history_df = pd.DataFrame(history)
            history_df.to_csv(os.path.join(args.output_dir, "training_history.csv"), index=False)

            if args.early_stop_patience > 0 and do_val and no_improve >= args.early_stop_patience:
                print(f"Early stopping triggered after {no_improve} validated epochs without val PSNR improvement.")
                should_stop = True

        if is_ddp:
            stop_t = torch.tensor(1 if should_stop else 0, device=device)
            dist.broadcast(stop_t, src=0)
            should_stop = bool(stop_t.item())
            dist.barrier()
        if should_stop:
            break

    if is_main:
        if val_loader is None and history and state is not None:
            torch.save(state, os.path.join(ckpt_dir, "best_model.pth"))

        writer.close()
        history_df = pd.DataFrame(history)
        save_training_curves(history_df, os.path.join(args.output_dir, "loss_psnr_curves.png"))

        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        summary = {
            "config": args.config,
            "description": CONFIG_DESCRIPTIONS[args.config],
            "total_params": int(total_params),
            "device": str(device),
            "git_commit": get_git_commit(),
            "peak_vram_mb": round(peak_mb, 1),
            "mean_epoch_time_s": round(float(history_df["epoch_time_s"].mean()), 2) if not history_df.empty else 0.0,
            "best_val_psnr": float(best_psnr),
            "best_ema_val_psnr": float(best_ema_psnr),
            "final_epoch": int(history[-1]["epoch"]) if history else 0,
            "seed": args.seed,
            "ddp": is_ddp,
            "world_size": world_size,
        }
        with open(os.path.join(args.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

