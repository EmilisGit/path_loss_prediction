import itertools
import time
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
from PathLossModel.PathLossDataset import prepare_datasets
from torch import optim
from PathLossModel.PathLossUnet import PathLossUNet
from PathLossModel.normalization import normalise_spatial, normalise_cell
from PathLossModel.PathLossDataset import l1_ssim_loss
import wandb
import torch
import torch.nn.functional as F
from torchvision import transforms

torch.manual_seed(0)
dir = Path()
parent = dir.parent

def RunPipeline(batch_size=4, log_interval_batches=10):
    train_dataset, val_dataset, test_dataset, dataset, norm_stats = prepare_datasets()

    num_workers = 4
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, persistent_workers=True, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, persistent_workers=True, pin_memory=True,
    )

    # Derive model dimensions from the dataset itself
    spatial_channels = dataset.spatial_channels
    cell_vector_size = dataset.cell_vector_size
    normalized_cell_size = norm_stats["normalized_cell_size"]

    # Print stats
    total = len(train_dataset) + len(val_dataset) + len(test_dataset)
    print("=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Total samples:    {total}")
    print(f"Training on:      {len(train_dataset)} samples")
    print(f"Validating on:    {len(val_dataset)} samples")
    print(f"Testing on:       {len(test_dataset)} samples")
    print(f"Batch size:       {batch_size}")
    print(f"Train batches:    {len(train_loader)}")
    print(f"Val batches:      {len(val_loader)}")
    print(f"Spatial channels: {spatial_channels} (auto-detected)")
    print(f"Cell vector size: {cell_vector_size} (raw) → {normalized_cell_size} (normalised)")

    model = PathLossUNet(
        in_channels=spatial_channels,
        cell_param_size=norm_stats["cell_param_size"],
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params:     {total_params:,} ({trainable_params:,} trainable)")
    print("=" * 60)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"CUDA available: {torch.cuda.is_available()} | Using device: {device}")

    model.to(device)

    # Normalisation tensors (move to device once)
    spatial_mins = torch.tensor(norm_stats["spatial_mins"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    spatial_ranges = torch.tensor(norm_stats["spatial_ranges"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    spatial_ranges = torch.where(spatial_ranges > 0, spatial_ranges, torch.ones_like(spatial_ranges))
    save_dir = Path("checkpoints")
    save_dir.mkdir(exist_ok=True)

    wandb.init(
        project="PathLoss Prediction",
        config={
            "learning_rate": 1e-3,
            "optimizer": "Adam",
            "patience": 5,
            "min_delta": 1e-4,
            "batch_size": batch_size,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "spatial_channels": spatial_channels,
            "cell_vector_size_raw": cell_vector_size,
            "cell_vector_size_norm": normalized_cell_size,
        }
    )
    config = wandb.config

    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    # LR drops by 5× when validation plateaus (prevents late-epoch divergence)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.2, patience=2
    )
    # NOTE: fp32 training (no autocast) — more stable with attention + BCE

    # Color-jitter augmentation on the topo (RGB) channels — training only
    color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

    # Early Stopping Variables
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    patience = config.patience
    min_delta = config.min_delta

    # Use itertools.count() to loop indefinitely until break
    for epoch in itertools.count(1):
        epoch_start = time.time()

        # ── Train ──────────────────────────────────────────────────────────────────
        model.train()
        epoch_train_loss = 0.0
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d} [Train]", unit="batch", leave=False)
        for batch_idx, (spatial, cell, target, viewshed) in enumerate(pbar, start=1):
            # DataLoader with pin_memory=True → .to(device) is near-instant
            spatial = spatial.to(device, non_blocking=True)
            cell    = cell.to(device, non_blocking=True)
            target  = target.to(device, non_blocking=True)
            viewshed = viewshed.to(device, non_blocking=True)

            # Normalise raw inputs before feeding the model
            norm_spatial = normalise_spatial(spatial, spatial_mins, spatial_ranges)
            norm_cell = normalise_cell(cell, norm_stats)

            # Apply color jitter to topo (RGB) channels during training
            norm_spatial[:, :3, :, :] = color_jitter(norm_spatial[:, :3, :, :])

            optimizer.zero_grad()

            output = model(norm_spatial, norm_cell)
            main_loss = l1_ssim_loss(output, target, norm_stats)

            loss = main_loss

            # Skip batch if loss exploded to NaN/inf
            if not torch.isfinite(loss):
                print(f"  [!] Non-finite train loss at batch {batch_idx} — skipping")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_val = loss.item()
            epoch_train_loss += loss_val
            running_loss += loss_val

            # Log to wandb every batch for smooth curves
            global_step = (epoch - 1) * len(train_loader) + batch_idx
            wandb.log({
                "batch_train_loss": loss_val,
                "epoch": epoch,
                "global_step": global_step,
            }, step=global_step)

            # Update progress bar postfix every few batches
            if batch_idx % log_interval_batches == 0:
                avg_running = running_loss / log_interval_batches
                pbar.set_postfix({"loss": f"{avg_running:.4f}"})
                running_loss = 0.0

        avg_train_loss = epoch_train_loss / len(train_loader)

        # ── Validate ───────────────────────────────────────────────────────────────
        model.eval()
        epoch_val_loss = 0.0
        val_batches_seen = 0

        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch:03d} [Val]", unit="batch", leave=False)
        with torch.no_grad():
            for batch_idx, (spatial, cell, target, viewshed) in enumerate(pbar_val, start=1):
                spatial = spatial.to(device, non_blocking=True)
                cell    = cell.to(device, non_blocking=True)
                target  = target.to(device, non_blocking=True)
                viewshed = viewshed.to(device, non_blocking=True)

                # Normalise raw inputs before feeding the model
                norm_spatial = normalise_spatial(spatial, spatial_mins, spatial_ranges)
                norm_cell = normalise_cell(cell, norm_stats)

                output, shadow_pred = model(norm_spatial, norm_cell)
                main_loss = l1_ssim_loss(output, target, norm_stats)           
                loss = main_loss

                if not torch.isfinite(loss):
                    print(f"  [!] Non-finite val loss at batch {batch_idx} — skipping")
                    continue

                loss_val = loss.item()
                epoch_val_loss += loss_val
                val_batches_seen += 1

                pbar_val.set_postfix({"loss": f"{loss_val:.4f}"})

                # Log batch-level val loss to wandb
                global_step = (epoch - 1) * len(train_loader) + batch_idx
                wandb.log({
                    "batch_val_loss": loss_val,
                    "epoch": epoch,
                }, step=global_step)

        if val_batches_seen == 0:
            print(f"  [!] All validation batches produced NaN — stopping")
            break

        avg_val_loss = epoch_val_loss / val_batches_seen
        epoch_elapsed = time.time() - epoch_start

        # ── LR scheduler step ──────────────────────────────────────────────────────
        scheduler.step(avg_val_loss)

        # ── Epoch summary ──────────────────────────────────────────────────────────
        is_best = avg_val_loss < (best_val_loss - min_delta)
        best_marker = " ★ BEST" if is_best else ""
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d} | Train: {avg_train_loss:.6f} | Val: {avg_val_loss:.6f} | "
              f"LR: {current_lr:.1e} | Time: {epoch_elapsed:.1f}s{best_marker}")

        # Log epoch-level metrics to wandb
        wandb.log({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "best_val_loss": min(best_val_loss, avg_val_loss),
            "epoch_time_sec": epoch_elapsed,
            "learning_rate": current_lr,
            "epochs_without_improvement": epochs_without_improvement if not is_best else 0,
        })

        # ── Checkpoint & Early Stopping Logic ──────────────────────────────────────
        if is_best:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0

            # Save the best model (include kwargs so inference can reconstruct the model)
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_val_loss,
                "norm_stats": norm_stats,
                "model_kwargs": {
                    "in_channels": spatial_channels,
                    "cell_param_size": norm_stats["cell_param_size"],
                },
            }, save_dir / "best_model.pt")
            print(f"  --> New best model saved (Val Loss: {avg_val_loss:.6f})")
        else:
            epochs_without_improvement += 1
            print(f"  --> No improvement for {epochs_without_improvement} epoch(s).")

        # ── Stop Training if patience is exceeded ──────────────────────────────────
        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping triggered. No significant improvement for {patience} epochs.")
            print(f"Best Val Loss: {best_val_loss:.6f}")
            break

    # Close the wandb run
    wandb.finish()

if __name__ == "__main__":
    RunPipeline()
