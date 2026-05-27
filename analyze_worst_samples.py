#!/usr/bin/env python3
"""Extract and analyze cell data for worst-performing test samples."""

import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from PathLossModel.PathLossUnet import PathLossUNet
from PathLossModel.PathLossDataset import prepare_datasets
from PathLossModel.normalization import normalise_spatial, normalise_cell

# ---------------------------------------------------------------------------
# 1. Load data & model
# ---------------------------------------------------------------------------
train_dataset, val_dataset, test_dataset, full_dataset, norm_stats = prepare_datasets()

checkpoint_path = Path("checkpoints/best_model.pt")
checkpoint = torch.load(checkpoint_path, map_location="cpu")

model_kwargs = checkpoint["model_kwargs"]
model = PathLossUNet(**model_kwargs)
model.load_state_dict(checkpoint["model_state_dict"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# ---------------------------------------------------------------------------
# 2. Normalisation tensors
# ---------------------------------------------------------------------------
spatial_mins = torch.tensor(norm_stats["spatial_mins"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
spatial_ranges = torch.tensor(norm_stats["spatial_ranges"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
spatial_ranges = torch.where(spatial_ranges > 0, spatial_ranges, torch.ones_like(spatial_ranges))

# ---------------------------------------------------------------------------
# 3. Inference loop – compute per-sample MAE
# ---------------------------------------------------------------------------
test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,  # safer for notebook-like scripts
    pin_memory=True if device.type == "cuda" else False,
)

all_maes = []
all_indices = []  # indices inside the test_dataset Subset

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
# 4. Extract cell data for worst samples
# ---------------------------------------------------------------------------
# Map test_subset indices -> full_dataset indices
if hasattr(test_dataset, "dataset"):
    ds = test_dataset.dataset
    full_indices = [int(test_dataset.indices[i]) for i in range(len(test_dataset))]
else:
    ds = test_dataset
    full_indices = list(range(len(test_dataset)))

# Sort by MAE descending
sorted_order = np.argsort(-all_maes)

N_WORST = 30  # top 30 worst samples
worst_subset_indices = sorted_order[:N_WORST]

records = []
for si in worst_subset_indices:
    subset_idx = int(si)
    full_idx = int(full_indices[subset_idx])
    cell_info = ds.cell_data_list[full_idx]
    params = cell_info["params"]
    records.append({
        "test_idx": subset_idx,
        "full_idx": full_idx,
        "mae_dB": float(all_maes[subset_idx]),
        "frequency_MHz": float(params[0]),
        "power_dBm": float(params[1]),
        "miscLoss_dB": float(params[2]),
        "antennaGain_dBi": float(params[3]),
        "height_m": float(cell_info["height"]),
        "azimuth_deg": float(cell_info["azimuth"]),
        "tilt_deg": float(cell_info["tilt"]),
        "electricalTilt_deg": float(cell_info["electricalTilt"]),
        "total_downtilt_deg": float(cell_info["tilt"] + cell_info["electricalTilt"]),
    })

df_worst = pd.DataFrame(records)

# ---------------------------------------------------------------------------
# 5. Build a reference DataFrame for the *entire* dataset
# ---------------------------------------------------------------------------
all_records = []
for cell_info in ds.cell_data_list:
    params = cell_info["params"]
    all_records.append({
        "frequency_MHz": float(params[0]),
        "power_dBm": float(params[1]),
        "miscLoss_dB": float(params[2]),
        "antennaGain_dBi": float(params[3]),
        "height_m": float(cell_info["height"]),
        "azimuth_deg": float(cell_info["azimuth"]),
        "tilt_deg": float(cell_info["tilt"]),
        "electricalTilt_deg": float(cell_info["electricalTilt"]),
        "total_downtilt_deg": float(cell_info["tilt"] + cell_info["electricalTilt"]),
    })

df_all = pd.DataFrame(all_records)

# ---------------------------------------------------------------------------
# 6. Print summary statistics
# ---------------------------------------------------------------------------
print("=" * 70)
print("SUMMARY – Worst 30 test samples")
print("=" * 70)
print(f"Mean MAE (worst 30): {df_worst['mae_dB'].mean():.3f} dB")
print(f"Min  MAE (worst 30): {df_worst['mae_dB'].min():.3f} dB")
print(f"Max  MAE (worst 30): {df_worst['mae_dB'].max():.3f} dB")
print()

print("=" * 70)
print("CELL PARAMETERS – Worst 30 vs. Full dataset")
print("=" * 70)

param_cols = [
    "frequency_MHz", "power_dBm", "miscLoss_dB", "antennaGain_dBi",
    "height_m", "azimuth_deg", "tilt_deg", "electricalTilt_deg", "total_downtilt_deg"
]

summary_rows = []
for col in param_cols:
    worst_mean = df_worst[col].mean()
    worst_std = df_worst[col].std()
    all_mean = df_all[col].mean()
    all_std = df_all[col].std()
    summary_rows.append({
        "Parameter": col,
        "Worst_mean": round(worst_mean, 3),
        "Worst_std": round(worst_std, 3),
        "All_mean": round(all_mean, 3),
        "All_std": round(all_std, 3),
        "Delta_mean": round(worst_mean - all_mean, 3),
        "Z_score": round((worst_mean - all_mean) / (all_std if all_std > 0 else 1), 3),
    })

df_summary = pd.DataFrame(summary_rows)
print(df_summary.to_string(index=False))

# ---------------------------------------------------------------------------
# 7. Rank correlations between MAE and each parameter
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("RANK CORRELATION (Spearman) – MAE vs. each parameter")
print("=" * 70)

# Build a test-set-only DataFrame
test_records = []
for si in range(len(test_dataset)):
    full_idx = int(full_indices[si])
    cell_info = ds.cell_data_list[full_idx]
    params = cell_info["params"]
    test_records.append({
        "mae_dB": float(all_maes[si]),
        "frequency_MHz": float(params[0]),
        "power_dBm": float(params[1]),
        "miscLoss_dB": float(params[2]),
        "antennaGain_dBi": float(params[3]),
        "height_m": float(cell_info["height"]),
        "azimuth_deg": float(cell_info["azimuth"]),
        "tilt_deg": float(cell_info["tilt"]),
        "electricalTilt_deg": float(cell_info["electricalTilt"]),
        "total_downtilt_deg": float(cell_info["tilt"] + cell_info["electricalTilt"]),
    })

df_test = pd.DataFrame(test_records)

corr_rows = []
for col in param_cols:
    rho = df_test[col].corr(df_test["mae_dB"], method="spearman")
    corr_rows.append({"Parameter": col, "Spearman_rho": round(float(rho), 4)})

df_corr = pd.DataFrame(corr_rows).sort_values("Spearman_rho", key=abs, ascending=False)
print(df_corr.to_string(index=False))

# ---------------------------------------------------------------------------
# 8. Full table of worst 30
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("FULL TABLE – Worst 30 samples")
print("=" * 70)
print(df_worst.to_string(index=False))
