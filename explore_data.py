"""
Data exploration script. Loads a few samples, runs inference, and plots:
  1. Raw spatial inputs (topo RGB, elevation, DSM)
  2. Target, prediction, and error
  3. Normalised spatial values
  4. Cross-sections through the center
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from PathLossModel.PathLossDataset import prepare_datasets
from PathLossModel.PathLossUnet import PathLossUNet
from PathLossModel.normalization import normalise_spatial, normalise_cell

# ── Load datasets ────────────────────────────────────────────────────────────
train_dataset, val_dataset, test_dataset, dataset, norm_stats = prepare_datasets()

# ── Load model checkpoint (optional — will warn if missing) ──────────────────
ckpt_path = Path("checkpoints/best_model.pt")
if ckpt_path.exists():
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PathLossUNet(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}")
else:
    print("WARNING: No checkpoint found — running with random weights for data inspection only")
    model = PathLossUNet(
        in_channels=dataset.spatial_channels,
        cell_param_size=norm_stats["cell_param_size"],
    )
    model.eval()

# Normalisation tensors
spatial_mins = torch.tensor(norm_stats["spatial_mins"], dtype=torch.float32).view(1, -1, 1, 1)
spatial_ranges = torch.tensor(norm_stats["spatial_ranges"], dtype=torch.float32).view(1, -1, 1, 1)
spatial_ranges = torch.where(spatial_ranges > 0, spatial_ranges, torch.ones_like(spatial_ranges))

# ── Helper to run inference on one sample ────────────────────────────────────
def infer(idx, split="test"):
    ds = {"train": train_dataset, "val": val_dataset, "test": test_dataset}[split]
    raw_spatial, raw_cell, target, viewshed = ds[idx]

    with torch.no_grad():
        ns = normalise_spatial(raw_spatial.unsqueeze(0), spatial_mins, spatial_ranges)
        nc = normalise_cell(raw_cell.unsqueeze(0), norm_stats)
        pred, _ = model(ns, nc)

    return raw_spatial, raw_cell, target, viewshed, pred.squeeze(0)

# ── Plot a detailed grid for one sample ──────────────────────────────────────
def plot_sample(idx, split="test"):
    raw_spatial, raw_cell, target, viewshed, pred = infer(idx, split)

    target_np = target.squeeze().numpy()
    pred_np = pred.squeeze().numpy()
    viewshed_np = viewshed.squeeze().numpy()

    # Unpack spatial channels (9 total)
    topo_r = raw_spatial[0].numpy()
    topo_g = raw_spatial[1].numpy()
    topo_b = raw_spatial[2].numpy()
    elev   = raw_spatial[3].numpy()
    dsm    = raw_spatial[4].numpy()
    gain   = raw_spatial[5].numpy()
    dist   = raw_spatial[6].numpy()
    ang_sin = raw_spatial[7].numpy()
    ang_cos = raw_spatial[8].numpy()

    # Normalised spatial
    ns = normalise_spatial(raw_spatial.unsqueeze(0), spatial_mins, spatial_ranges).squeeze(0)
    topo_r_norm = ns[0].numpy()
    topo_g_norm = ns[1].numpy()
    topo_b_norm = ns[2].numpy()
    elev_norm   = ns[3].numpy()
    dsm_norm    = ns[4].numpy()
    gain_norm   = ns[5].numpy()
    dist_norm   = ns[6].numpy()
    sin_norm    = ns[7].numpy()
    cos_norm    = ns[8].numpy()

    fig, axes = plt.subplots(5, 3, figsize=(14, 22))
    fig.suptitle(f"Sample {idx} ({split}) — detailed inspection", fontsize=16)

    def im(ax, data, title, cmap="viridis", vmin=None, vmax=None):
        im_ = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        plt.colorbar(im_, ax=ax, fraction=0.046, pad=0.04)

    # Row 0: raw spatial inputs
    im(axes[0, 0], np.stack([topo_r, topo_g, topo_b], axis=2), "Topo RGB (raw)", cmap=None)
    im(axes[0, 1], elev, "Elevation (raw)")
    im(axes[0, 2], dsm, "DSM (raw)")

    # Row 1: normalised spatial (first half)
    im(axes[1, 0], topo_r_norm, "Topo R (normalised)")
    im(axes[1, 1], topo_g_norm, "Topo G (normalised)")
    im(axes[1, 2], topo_b_norm, "Topo B (normalised)")

    # Row 2: gain + distance + angle
    im(axes[2, 0], gain, "Antenna gain (raw)")
    im(axes[2, 1], gain_norm, "Antenna gain (normalised)")
    im(axes[2, 2], dist, "Distance (raw)")

    # Row 3: sin / cos / target
    im(axes[3, 0], ang_sin, "Angle sin (raw)", cmap="coolwarm", vmin=-1, vmax=1)
    im(axes[3, 1], ang_cos, "Angle cos (raw)", cmap="coolwarm", vmin=-1, vmax=1)
    vmin = float(target_np.min())
    vmax = float(target_np.max())
    im(axes[3, 2], target_np, "Target (raw)", cmap="plasma", vmin=vmin, vmax=vmax)

    # Row 4: prediction / viewshed / cross-section
    im(axes[4, 0], pred_np, "Prediction (raw)", cmap="plasma", vmin=vmin, vmax=vmax)
    im(axes[4, 1], viewshed_np, "Viewshed (binary)", cmap="RdYlGn", vmin=0, vmax=1)

    # Cross-section through vertical center
    cx = target_np.shape[1] // 2
    axes[4, 2].plot(target_np[:, cx], label="Target", lw=2)
    axes[4, 2].plot(pred_np[:, cx], label="Prediction", lw=2)
    axes[4, 2].set_title("Vertical cross-section (center col)")
    axes[4, 2].legend()
    axes[4, 2].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = Path(f"debug_sample_{split}_{idx}.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close()


# ── Also check for systematic offset between target & spatial ────────────────
def check_alignment(idx, split="test"):
    """
    Check if the spatial inputs and target are actually aligned by looking at
    the gradient of elevation vs the gradient of the target.
    """
    raw_spatial, raw_cell, target, viewshed, pred = infer(idx, split)
    target_np = target.squeeze().numpy()
    elev = raw_spatial[3].numpy()

    # Compute gradient magnitude
    dy_t, dx_t = np.gradient(target_np)
    grad_t = np.sqrt(dy_t**2 + dx_t**2)

    dy_e, dx_e = np.gradient(elev)
    grad_e = np.sqrt(dy_e**2 + dx_e**2)

    valid = np.isfinite(grad_e)
    if valid.sum() < 100:
        print(f"Sample {idx}: too few valid pixels for alignment check")
        return

    corr = np.corrcoef(grad_t[valid].ravel(), grad_e[valid].ravel())[0, 1]
    print(f"Sample {idx} ({split}) — gradient correlation target-vs-elevation: {corr:.3f}")


# ── Run exploration ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Inspect a few samples
    for split in ["test", "train"]:
        ds = {"train": train_dataset, "val": val_dataset, "test": test_dataset}[split]
        for idx in [0, 1, 2]:
            if idx >= len(ds):
                continue
            plot_sample(idx, split=split)
            check_alignment(idx, split=split)

    # Print some quick stats
    print("\n--- Quick stats (first 3 test samples) ---")
    for idx in range(min(3, len(test_dataset))):
        raw_spatial, _, target, viewshed, _ = infer(idx, "test")
        target_np = target.squeeze().numpy()
        viewshed_np = viewshed.squeeze().numpy()
        ns = normalise_spatial(raw_spatial.unsqueeze(0), spatial_mins, spatial_ranges).squeeze(0)

        print(f"\nSample {idx}:")
        print(f"  Target shape: {target_np.shape}")
        print(f"  Target value range: [{target_np.min():.1f}, {target_np.max():.1f}]")
        print(f"  Viewshed:  [{viewshed_np.min():.0f}, {viewshed_np.max():.0f}] (binary)")
        print(f"  Normalised topo R:  [{ns[0].min():.2f}, {ns[0].max():.2f}]")
        print(f"  Normalised elev:    [{ns[3].min():.2f}, {ns[3].max():.2f}]")

    print("\nDone. Check the generated PNG files.")
