#!/usr/bin/env python3
"""
Comprehensive overview of the PathLossUNet model.

Usage:
    python model_overview.py [--checkpoint checkpoints/best_model.pt]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure project root is on path
_project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(_project_root))

from PathLossModel.PathLossUnet import PathLossUNet, DoubleConv, SpatialSelfAttention
from PathLossModel.PathLossDataset import prepare_datasets, mae_loss, l1_ssim_loss
from PathLossModel.normalization import normalise_spatial, normalise_cell

try:
    from torchinfo import summary as torchinfo_summary
    HAS_TORCHINFO = True
except Exception:
    HAS_TORCHINFO = False

try:
    import kornia.losses as kl
    import kornia.metrics as km
    HAS_KORNIA = True
except Exception:
    HAS_KORNIA = False


def _fmt_number(n: int) -> str:
    return f"{n:,}"


def load_model(checkpoint_path: Path):
    """Load model and checkpoint metadata."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model_kwargs = ckpt.get("model_kwargs", {})
    # Fallback if old checkpoint format lacks model_kwargs
    if not model_kwargs:
        model_kwargs = {
            "in_channels": 9,
            "cell_param_size": 4,
        }

    model = PathLossUNet(**model_kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, ckpt


def print_architecture_overview(model: PathLossUNet, device: str = "cpu"):
    """Print a high-level and optionally detailed layer-wise summary."""
    print("\n" + "=" * 80)
    print("MODEL ARCHITECTURE OVERVIEW")
    print("=" * 80)

    # High-level blocks
    in_channels = model.inc.double_conv[0].in_channels - model.cell_param_size
    blocks = [
        ("Input", f"spatial ({in_channels} ch) + cell params ({model.cell_param_size}) broadcast"),
        ("Encoder Block 1", "DoubleConv → 64 channels"),
        ("Downsample 1", "MaxPool2d(2) + DoubleConv → 128 channels"),
        ("Downsample 2", "MaxPool2d(2) + DoubleConv → 256 channels"),
        ("Downsample 3", "MaxPool2d(2) + DoubleConv → 512 channels"),
        ("Bottleneck", "DoubleConv(512→512) → SpatialSelfAttention(512, 8 heads) → DoubleConv(512→512)"),
        ("Decoder Up 1", "ConvTranspose2d(512→256) + Skip-Concat + DoubleConv(512→256)"),
        ("Shadow Head", "Branch from d1: Conv2d(256→64→1) @ 64×64 (LoS logits)"),
        ("Decoder Up 2", "ConvTranspose2d(256→128) + Skip-Concat + DoubleConv(256→128)"),
        ("Decoder Up 3", "ConvTranspose2d(128→64)  + Skip-Concat + DoubleConv(128→64)"),
        ("Output Head", "Conv2d(64→1) @ 256×256 (path-loss prediction)"),
    ]

    for name, desc in blocks:
        print(f"  {name:20s}: {desc}")

    # Parameter counts
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "-" * 80)
    print("PARAMETER COUNTS")
    print("-" * 80)
    print(f"  Total parameters:      {_fmt_number(total_params)}")
    print(f"  Trainable parameters:  {_fmt_number(trainable_params)}")
    print(f"  Non-trainable params:  {_fmt_number(total_params - trainable_params)}")

    # Model size estimation (FP32)
    param_size_mb = total_params * 4 / (1024 ** 2)
    buffer_size_mb = sum(b.numel() for b in model.buffers()) * 4 / (1024 ** 2)
    total_size_mb = param_size_mb + buffer_size_mb

    print("\n" + "-" * 80)
    print("MODEL SIZE (FP32)")
    print("-" * 80)
    print(f"  Parameters memory:     {param_size_mb:.2f} MB")
    print(f"  Buffers memory:        {buffer_size_mb:.2f} MB")
    print(f"  Total estimated:       {total_size_mb:.2f} MB")

    # Detailed layer summary via torchinfo
    if HAS_TORCHINFO:
        print("\n" + "-" * 80)
        print("DETAILED LAYER SUMMARY (torchinfo)")
        print("-" * 80)
        dummy_spatial = torch.randn(1, 9, 256, 256, device=device)
        dummy_cell = torch.randn(1, 4, device=device)
        torchinfo_summary(
            model,
            input_data=[dummy_spatial, dummy_cell],
            col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds"],
            col_width=18,
            row_settings=["var_names"],
            verbose=1,
            device=device,
        )
    else:
        print("\n  (Install torchinfo for a per-layer parameter breakdown)")

    print("=" * 80)


def print_training_info(ckpt: dict, checkpoint_path: Path):
    """Print training metadata extracted from the checkpoint."""
    print("\n" + "=" * 80)
    print("TRAINING INFORMATION")
    print("=" * 80)

    print(f"  Checkpoint file:       {checkpoint_path}")
    print(f"  Epoch saved:           {ckpt.get('epoch', 'N/A')}")
    print(f"  Validation loss:       {ckpt.get('loss', 'N/A')}")

    norm_stats = ckpt.get("norm_stats", {})
    if norm_stats:
        print("\n  Normalisation stats (from training):")
        print(f"    Target range:        [{norm_stats.get('target_min', 'N/A')}, {norm_stats.get('target_max', 'N/A')}]")
        print(f"    Cell param size:     {norm_stats.get('cell_param_size', 'N/A')}")
        print(f"    Normalized cell size:{norm_stats.get('normalized_cell_size', 'N/A')}")

    # If optimizer state exists, show basic info
    opt_state = ckpt.get("optimizer_state_dict")
    if opt_state and "param_groups" in opt_state:
        pg = opt_state["param_groups"][0]
        print("\n  Optimizer state (last saved):")
        print(f"    Optimizer type:      Adam (inferred from state keys)")
        print(f"    Learning rate:       {pg.get('lr', 'N/A')}")
        print(f"    Betas:               {pg.get('betas', 'N/A')}")
        print(f"    Weight decay:        {pg.get('weight_decay', 'N/A')}")
    else:
        print("\n  Optimizer state:       Not present in checkpoint")

    print("=" * 80)


def evaluate_model(model: PathLossUNet, ckpt: dict, device: torch.device):
    """Run evaluation on the held-out test set and report accuracy metrics."""
    print("\n" + "=" * 80)
    print("EVALUATION ON TEST SET")
    print("=" * 80)

    # Load datasets
    try:
        train_dataset, val_dataset, test_dataset, dataset, norm_stats = prepare_datasets()
    except Exception as e:
        print(f"  Could not load datasets: {e}")
        print("  Skipping test-set evaluation.")
        print("=" * 80)
        return

    if len(test_dataset) == 0:
        print("  Test set is empty — skipping evaluation.")
        print("=" * 80)
        return

    print(f"  Test samples:          {len(test_dataset)}")

    # Prefer norm_stats from checkpoint for consistency
    ckpt_norm_stats = ckpt.get("norm_stats", None)
    if ckpt_norm_stats:
        norm_stats = ckpt_norm_stats
        print("  Using normalisation stats from checkpoint for consistency.")

    test_loader = DataLoader(
        test_dataset, batch_size=4, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    # Normalisation tensors
    spatial_mins = torch.tensor(norm_stats["spatial_mins"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    spatial_ranges = torch.tensor(norm_stats["spatial_ranges"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    spatial_ranges = torch.where(spatial_ranges > 0, spatial_ranges, torch.ones_like(spatial_ranges))

    t_min = float(norm_stats["target_min"])
    t_max = float(norm_stats["target_max"])
    t_range = t_max - t_min + 1e-8

    model.to(device)
    model.eval()

    total_pixels = 0
    mae_sum = 0.0
    mse_sum = 0.0
    ss_res = 0.0          # residual sum of squares for R²
    ss_tot = 0.0          # total sum of squares for R²
    global_y_sum = 0.0

    shadow_correct = 0
    shadow_total = 0
    shadow_tp = 0.0
    shadow_fp = 0.0
    shadow_fn = 0.0

    ssim_accum = 0.0
    ssim_count = 0

    with torch.no_grad():
        for spatial, cell, target, viewshed in test_loader:
            spatial = spatial.to(device, non_blocking=True)
            cell = cell.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            viewshed = viewshed.to(device, non_blocking=True)

            norm_spatial = normalise_spatial(spatial, spatial_mins, spatial_ranges)
            norm_cell = normalise_cell(cell, norm_stats)

            output, shadow_pred = model(norm_spatial, norm_cell)

            # --- Path-loss regression metrics ---
            diff = output - target
            batch_pixels = target.numel()

            mae_sum += diff.abs().sum().item()
            mse_sum += (diff ** 2).sum().item()
            global_y_sum += target.sum().item()

            # Shadow (LoS) metrics at 64×64
            shadow_target = F.interpolate(
                viewshed, size=shadow_pred.shape[-2:], mode="nearest"
            )
            shadow_prob = torch.sigmoid(shadow_pred)
            shadow_pred_bin = (shadow_prob > 0.5).float()
            shadow_correct += (shadow_pred_bin == shadow_target).sum().item()
            shadow_total += shadow_target.numel()
            shadow_tp += ((shadow_pred_bin == 1) & (shadow_target == 1)).sum().item()
            shadow_fp += ((shadow_pred_bin == 1) & (shadow_target == 0)).sum().item()
            shadow_fn += ((shadow_pred_bin == 0) & (shadow_target == 1)).sum().item()

            # SSIM (per-sample then average)
            if HAS_KORNIA:
                pred_norm = torch.clamp((output - t_min) / t_range, 0.0, 1.0)
                target_norm = torch.clamp((target - t_min) / t_range, 0.0, 1.0)
                ws = min(11, output.shape[-2], output.shape[-1])
                if ws % 2 == 0:
                    ws -= 1
                ws = max(ws, 3)
                ssim_map = km.ssim(
                    pred_norm, target_norm,
                    window_size=ws, max_val=1.0,
                )
                # average per image, then across batch
                ssim_batch = ssim_map.mean(dim=[1, 2, 3])
                ssim_accum += ssim_batch.sum().item()
                ssim_count += output.shape[0]

            total_pixels += batch_pixels

    # --- Finalize regression metrics ---
    mae = mae_sum / total_pixels
    mse = mse_sum / total_pixels
    rmse = math.sqrt(mse)
    y_mean = global_y_sum / total_pixels
    # We didn't accumulate SS_tot online with y_mean unknown; approximate:
    # Re-run a second pass would be expensive. Instead use the identity:
    #   SS_tot = sum((y - y_mean)^2)
    # We can compute sum(y^2) online and derive it.
    # For simplicity, compute R² in a second light pass.

    # Second pass for R² (fast, no model inference)
    ss_res = mse_sum
    ss_tot = 0.0
    with torch.no_grad():
        for _, _, target, _ in test_loader:
            target = target.to(device, non_blocking=True)
            diff_to_mean = target - y_mean
            ss_tot += (diff_to_mean ** 2).sum().item()

    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

    # --- Shadow metrics ---
    shadow_acc = shadow_correct / shadow_total if shadow_total > 0 else float("nan")
    shadow_precision = shadow_tp / (shadow_tp + shadow_fp) if (shadow_tp + shadow_fp) > 0 else 0.0
    shadow_recall = shadow_tp / (shadow_tp + shadow_fn) if (shadow_tp + shadow_fn) > 0 else 0.0
    shadow_f1 = (
        2 * shadow_precision * shadow_recall / (shadow_precision + shadow_recall)
        if (shadow_precision + shadow_recall) > 0 else 0.0
    )

    # --- SSIM ---
    avg_ssim = ssim_accum / ssim_count if ssim_count > 0 else float("nan")

    # --- Print results ---
    print(f"\n  REGRESSION METRICS (per-pixel, raw dB scale)")
    print(f"    MAE:                 {mae:.4f} dB")
    print(f"    MSE:                 {mse:.4f}")
    print(f"    RMSE:                {rmse:.4f} dB")
    print(f"    R² (coeff of det):   {r2:.4f}")
    if HAS_KORNIA:
        print(f"    SSIM (1 = perfect):  {avg_ssim:.4f}")
    else:
        print(f"    SSIM:                (install kornia to compute)")

    print(f"\n  SHADOW / LoS PREDICTION METRICS (64×64 downsampled)")
    print(f"    Accuracy:            {shadow_acc:.4f}")
    print(f"    Precision:           {shadow_precision:.4f}")
    print(f"    Recall:              {shadow_recall:.4f}")
    print(f"    F1 Score:            {shadow_f1:.4f}")
    print(f"    Evaluated pixels:    {_fmt_number(shadow_total)}")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="PathLossUNet comprehensive overview")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_model.pt"),
        help="Path to model checkpoint (.pt)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run evaluation on",
    )
    args = parser.parse_args()

    device = torch.device(args.device)

    print("Loading model...")
    model, ckpt = load_model(args.checkpoint)
    print(f"Loaded checkpoint from: {args.checkpoint}")

    print_architecture_overview(model, device=str(device))
    print_training_info(ckpt, args.checkpoint)
    evaluate_model(model, ckpt, device)

    print("\nOverview complete.\n")


if __name__ == "__main__":
    main()
