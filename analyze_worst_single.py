#!/usr/bin/env python3
"""Deep-dive into the single worst sample and its 3500 MHz / 45m peers."""

import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from PathLossModel.PathLossUnet import PathLossUNet
from PathLossModel.PathLossDataset import prepare_datasets
from PathLossModel.normalization import normalise_spatial, normalise_cell
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Load data & model
# ---------------------------------------------------------------------------
train_dataset, val_dataset, test_dataset, full_dataset, norm_stats = prepare_datasets()

checkpoint_path = Path("checkpoints/best_model.pt")
checkpoint = torch.load(checkpoint_path, map_location="cpu")
model = PathLossUNet(**checkpoint["model_kwargs"])
model.load_state_dict(checkpoint["model_state_dict"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

spatial_mins = torch.tensor(norm_stats["spatial_mins"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
spatial_ranges = torch.tensor(norm_stats["spatial_ranges"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
spatial_ranges = torch.where(spatial_ranges > 0, spatial_ranges, torch.ones_like(spatial_ranges))

# ---------------------------------------------------------------------------
# 2. Build lookup tables
# ---------------------------------------------------------------------------
ds = test_dataset.dataset if hasattr(test_dataset, "dataset") else test_dataset
test_full_indices = [int(test_dataset.indices[i]) for i in range(len(test_dataset))]

# Load all metadata for analysis
TASK_DIR = Path("PathLossDataset2") / "Run4"
all_meta = {}
for td in sorted(TASK_DIR.iterdir()):
    if not td.is_dir():
        continue
    m = td / "metadata.json"
    if not m.exists():
        continue
    all_meta[td.name] = json.loads(m.read_text())

# ---------------------------------------------------------------------------
# 3. Run inference on the test set
# ---------------------------------------------------------------------------
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=0)

all_maes = []
all_indices = []
with torch.no_grad():
    batch_start = 0
    for spatial, cell, target, viewshed in test_loader:
        spatial = spatial.to(device, non_blocking=True)
        cell = cell.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        norm_spatial = normalise_spatial(spatial, spatial_mins, spatial_ranges)
        norm_cell = normalise_cell(cell, norm_stats)

        output, _ = model(norm_spatial, norm_cell)
        diff = output - target
        mae = diff.abs().mean(dim=(1, 2, 3))

        all_maes.extend(mae.cpu().numpy())
        all_indices.extend(range(batch_start, batch_start + spatial.size(0)))
        batch_start += spatial.size(0)

all_maes = np.array(all_maes)

# ---------------------------------------------------------------------------
# 4. Find the single worst sample and its peers
# ---------------------------------------------------------------------------
worst_subset_idx = int(np.argmax(all_maes))
worst_full_idx = int(test_full_indices[worst_subset_idx])
worst_mae = float(all_maes[worst_subset_idx])

# Find full_dataset indices for 3500 MHz samples
freq_3500_full_indices = []
for i, cell_info in enumerate(ds.cell_data_list):
    if float(cell_info["params"][0]) == 3500.0:
        freq_3500_full_indices.append(i)

# Which of these are in test?
test_3500_subset_indices = []
for si, fi in enumerate(test_full_indices):
    if fi in freq_3500_full_indices:
        test_3500_subset_indices.append(si)

print(f"Single worst sample: subset_idx={worst_subset_idx}, full_idx={worst_full_idx}, MAE={worst_mae:.3f} dB")
print(f"Total 3500 MHz samples in dataset: {len(freq_3500_full_indices)}")
print(f"3500 MHz samples in test set: {len(test_3500_subset_indices)}")
print()

# ---------------------------------------------------------------------------
# 5. Compare MAE for 3500 MHz test samples vs all test samples
# ---------------------------------------------------------------------------
all_test_maes = all_maes
mae_3500_test = all_maes[test_3500_subset_indices]

print("=" * 60)
print("MAE COMPARISON")
print("=" * 60)
print(f"All test samples   : mean={all_test_maes.mean():.3f}, std={all_test_maes.std():.3f}, median={np.median(all_test_maes):.3f}")
print(f"3500 MHz test only : mean={mae_3500_test.mean():.3f}, std={mae_3500_test.std():.3f}, median={np.median(mae_3500_test):.3f}")
print()

# ---------------------------------------------------------------------------
# 6. Rank 3500 MHz test samples by MAE
# ---------------------------------------------------------------------------
print("=" * 60)
print("3500 MHz TEST SAMPLES RANKED BY MAE")
print("=" * 60)
records_3500 = []
for si in test_3500_subset_indices:
    fi = int(test_full_indices[si])
    cell_info = ds.cell_data_list[fi]
    params = cell_info["params"]
    records_3500.append({
        "test_idx": si,
        "full_idx": fi,
        "mae_dB": float(all_maes[si]),
        "height_m": float(cell_info["height"]),
        "power_dBm": float(params[1]),
        "gain_dBi": float(params[3]),
        "miscLoss_dB": float(params[2]),
        "azimuth_deg": float(cell_info["azimuth"]),
    })

df_3500 = pd.DataFrame(records_3500).sort_values("mae_dB", ascending=False)
print(df_3500.to_string(index=False))
print()

# ---------------------------------------------------------------------------
# 7. Focus on 45m height + 3500 MHz peers
# ---------------------------------------------------------------------------
peers_45m_3500 = [r for r in records_3500 if r["height_m"] == 45.0]
print("=" * 60)
print("3500 MHz + 45m HEIGHT PEERS IN TEST SET")
print("=" * 60)
if peers_45m_3500:
    for r in sorted(peers_45m_3500, key=lambda x: x["mae_dB"], reverse=True):
        print(f"  test_idx={r['test_idx']:3d}  MAE={r['mae_dB']:.3f} dB  power={r['power_dBm']:.1f}  gain={r['gain_dBi']:.1f}  miscLoss={r['miscLoss_dB']:.2f}  azimuth={r['azimuth_deg']:.1f}")
else:
    print("  No peers found in test set")
print()

# ---------------------------------------------------------------------------
# 8. Check how many 3500 MHz / 45m are in train vs test
# ---------------------------------------------------------------------------
train_full_indices = [int(train_dataset.indices[i]) for i in range(len(train_dataset))]
val_full_indices = [int(val_dataset.indices[i]) for i in range(len(val_dataset))]

all_45m_3500 = []
for i, cell_info in enumerate(ds.cell_data_list):
    if float(cell_info["params"][0]) == 3500.0 and float(cell_info["height"]) == 45.0:
        split = "train" if i in train_full_indices else "val" if i in val_full_indices else "test"
        all_45m_3500.append((i, split))

print("=" * 60)
print("ALL 3500 MHz + 45m SAMPLES ACROSS SPLITS")
print("=" * 60)
for fi, split in all_45m_3500:
    cell_info = ds.cell_data_list[fi]
    params = cell_info["params"]
    print(f"  full_idx={fi:4d}  split={split:5s}  power={params[1]:.1f}  gain={params[3]:.1f}  miscLoss={params[2]:.2f}  azimuth={cell_info['azimuth']:.1f}")
print()

# ---------------------------------------------------------------------------
# 9. Visualize the worst sample
# ---------------------------------------------------------------------------
worst_cell = ds.cell_data_list[worst_full_idx]
with torch.no_grad():
    spatial, cell, target, viewshed = ds[worst_full_idx]
    spatial = spatial.unsqueeze(0).to(device)
    cell = cell.unsqueeze(0).to(device)
    target = target.unsqueeze(0).to(device)

    norm_spatial = normalise_spatial(spatial, spatial_mins, spatial_ranges)
    norm_cell = normalise_cell(cell, norm_stats)
    output, _ = model(norm_spatial, norm_cell)

    pred = output[0, 0].cpu().numpy()
    tgt = target[0, 0].cpu().numpy()
    err = np.abs(pred - tgt)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
im0 = axes[0].imshow(tgt, cmap="viridis")
axes[0].set_title(f"Target\nfull_idx={worst_full_idx}")
fig.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(pred, cmap="viridis")
axes[1].set_title(f"Prediction\nMAE={worst_mae:.2f} dB")
fig.colorbar(im1, ax=axes[1])

im2 = axes[2].imshow(err, cmap="hot")
axes[2].set_title("Absolute Error")
fig.colorbar(im2, ax=axes[2])

im3 = axes[3].imshow(viewshed[0, 0].cpu().numpy(), cmap="gray")
axes[3].set_title("Viewshed")
fig.colorbar(im3, ax=axes[3])

plt.tight_layout()
out_path = Path("worst_sample_detail.png")
fig.savefig(out_path, dpi=150)
print(f"Saved visualization to {out_path}")

# Print stats
print()
print("=" * 60)
print("WORST SAMPLE STATISTICS")
print("=" * 60)
print(f"Target  min={tgt.min():.2f}  max={tgt.max():.2f}  mean={tgt.mean():.2f}  std={tgt.std():.2f}")
print(f"Pred    min={pred.min():.2f}  max={pred.max():.2f}  mean={pred.mean():.2f}  std={pred.std():.2f}")
print(f"Error   min={err.min():.2f}  max={err.max():.2f}  mean={err.mean():.2f}  std={err.std():.2f}")
