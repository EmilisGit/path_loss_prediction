#!/usr/bin/env python3
"""Analyze the joint distribution of cell height and frequency in PathLossDataset2."""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASK_DIR = Path("PathLossDataset2") / "Run4"
cell_params = ["frequency", "power", "miscLoss", "antennaGain"]

# ---------------------------------------------------------------------------
# 1. Load all metadata
# ---------------------------------------------------------------------------
records = []
for td in sorted(TASK_DIR.iterdir()):
    if not td.is_dir():
        continue
    metadata = td / "metadata.json"
    if not metadata.exists():
        continue
    json_data = json.loads(metadata.read_text())
    predictor = json_data["predictor"]
    records.append({
        "frequency_MHz": float(predictor["frequency"]),
        "power_dBm": float(predictor["power"]),
        "miscLoss_dB": float(predictor["miscLoss"]),
        "antennaGain_dBi": float(predictor["antennaGain"]),
        "height_m": float(predictor["height"]),
        "azimuth_deg": float(predictor["azimuth"]),
        "tilt_deg": float(predictor.get("tilt", 0.0)),
        "electricalTilt_deg": float(predictor.get("electricalTilt", 0.0)),
    })

df = pd.DataFrame(records)
print(f"Total samples loaded: {len(df)}")
print()

# ---------------------------------------------------------------------------
# 2. Univariate summaries
# ---------------------------------------------------------------------------
print("=" * 70)
print("HEIGHT DISTRIBUTION")
print("=" * 70)
print(df["height_m"].describe())
print()

print("=" * 70)
print("FREQUENCY DISTRIBUTION")
print("=" * 70)
print(df["frequency_MHz"].describe())
print()

# ---------------------------------------------------------------------------
# 3. Define thresholds for "low height" and "high frequency"
# ---------------------------------------------------------------------------
# The user says worst 30 avg ~14 m and ~2400 MHz.
# We'll use quantiles and fixed thresholds to explore the joint space.
height_q25 = df["height_m"].quantile(0.25)
height_q50 = df["height_m"].quantile(0.50)
freq_q75 = df["frequency_MHz"].quantile(0.75)
freq_q90 = df["frequency_MHz"].quantile(0.90)

print("=" * 70)
print("QUANTILES")
print("=" * 70)
print(f"Height 25th percentile: {height_q25:.1f} m")
print(f"Height 50th percentile: {height_q50:.1f} m")
print(f"Freq   75th percentile: {freq_q75:.1f} MHz")
print(f"Freq   90th percentile: {freq_q90:.1f} MHz")
print()

# ---------------------------------------------------------------------------
# 4. Cross-tab / quadrant counts
# ---------------------------------------------------------------------------
def classify(height, freq, h_thresh, f_thresh):
    if height <= h_thresh and freq >= f_thresh:
        return "low_H + high_F"
    elif height <= h_thresh and freq < f_thresh:
        return "low_H + low_F"
    elif height > h_thresh and freq >= f_thresh:
        return "high_H + high_F"
    else:
        return "high_H + low_F"

for h_thresh in [height_q25, 15.0, 20.0]:
    for f_thresh in [freq_q75, 2100.0, 2400.0]:
        df["quadrant"] = df.apply(lambda r: classify(r["height_m"], r["frequency_MHz"], h_thresh, f_thresh), axis=1)
        counts = df["quadrant"].value_counts().sort_index()
        pct = (counts / len(df) * 100).round(2)
        print(f"--- Thresholds: height <= {h_thresh:.1f} m, freq >= {f_thresh:.1f} MHz ---")
        for q in counts.index:
            print(f"  {q:20s}: {counts[q]:5d}  ({pct[q]:5.2f}%)")
        print()

df.drop(columns=["quadrant"], inplace=True)

# ---------------------------------------------------------------------------
# 5. Focus on the specific region the user flagged
# ---------------------------------------------------------------------------
print("=" * 70)
print("FOCUS: low cell height + high frequency regions")
print("=" * 70)

# Region A: height <= 15 m and freq >= 2100 MHz
reg_a = df[(df["height_m"] <= 15.0) & (df["frequency_MHz"] >= 2100.0)]
print(f"height <= 15 m  &  freq >= 2100 MHz : {len(reg_a):4d} samples  ({len(reg_a)/len(df)*100:.2f}%)")

# Region B: height <= 20 m and freq >= 2400 MHz
reg_b = df[(df["height_m"] <= 20.0) & (df["frequency_MHz"] >= 2400.0)]
print(f"height <= 20 m  &  freq >= 2400 MHz : {len(reg_b):4d} samples  ({len(reg_b)/len(df)*100:.2f}%)")

# Region C: height <= 15 m and freq >= 2400 MHz (closest to user's worst-30 profile)
reg_c = df[(df["height_m"] <= 15.0) & (df["frequency_MHz"] >= 2400.0)]
print(f"height <= 15 m  &  freq >= 2400 MHz : {len(reg_c):4d} samples  ({len(reg_c)/len(df)*100:.2f}%)")

# Region D: height <= 10 m and freq >= 2400 MHz
reg_d = df[(df["height_m"] <= 10.0) & (df["frequency_MHz"] >= 2400.0)]
print(f"height <= 10 m  &  freq >= 2400 MHz : {len(reg_d):4d} samples  ({len(reg_d)/len(df)*100:.2f}%)")
print()

# ---------------------------------------------------------------------------
# 6. 2-D histogram details
# ---------------------------------------------------------------------------
print("=" * 70)
print("2-D HISTOGRAM (height bins x frequency bins)")
print("=" * 70)

# Use bins that make physical sense
height_bins = [0, 10, 15, 20, 25, 30, 40, 50, 100]
freq_bins = [0, 700, 900, 1800, 2100, 2400, 2700, 3000, 3600, 6000]

hist, h_edges, f_edges = np.histogram2d(df["height_m"], df["frequency_MHz"], bins=[height_bins, freq_bins])

# Print as a table
print("height \\ freq |", end="")
for j in range(len(freq_bins) - 1):
    print(f" {freq_bins[j]:4.0f}-{freq_bins[j+1]:4.0f}", end="")
print(" | total")
print("-" * (12 + 10 * (len(freq_bins) - 1) + 8))
for i in range(len(height_bins) - 1):
    print(f"{height_bins[i]:3.0f}-{height_bins[i+1]:3.0f} m   |", end="")
    row_total = 0
    for j in range(len(freq_bins) - 1):
        count = int(hist[i, j])
        row_total += count
        print(f" {count:8d}", end="")
    print(f" | {row_total:5d}")
print()

# ---------------------------------------------------------------------------
# 7. Plot joint distribution
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Scatter
ax = axes[0]
scatter = ax.scatter(df["frequency_MHz"], df["height_m"], c="steelblue", alpha=0.4, s=15)
ax.axhline(15, color="red", linestyle="--", linewidth=1)
ax.axhline(20, color="orange", linestyle="--", linewidth=1)
ax.axvline(2100, color="red", linestyle="--", linewidth=1)
ax.axvline(2400, color="orange", linestyle="--", linewidth=1)
ax.set_xlabel("Frequency (MHz)")
ax.set_ylabel("Height (m)")
ax.set_title("Scatter: Height vs Frequency")
ax.invert_yaxis()

# 2D histogram
ax = axes[1]
im = ax.hist2d(df["frequency_MHz"], df["height_m"], bins=[freq_bins, height_bins], cmap="YlOrRd")
ax.set_xlabel("Frequency (MHz)")
ax.set_ylabel("Height (m)")
ax.set_title("2D Histogram (counts)")
ax.invert_yaxis()
fig.colorbar(im[3], ax=ax)

# Marginal bar of the critical quadrant
ax = axes[2]
regions = ["H<=15\nF>=2100", "H<=20\nF>=2400", "H<=15\nF>=2400", "H<=10\nF>=2400"]
counts = [len(reg_a), len(reg_b), len(reg_c), len(reg_d)]
colors = ["salmon", "coral", "red", "darkred"]
bars = ax.bar(regions, counts, color=colors, edgecolor="black")
ax.set_ylabel("Sample count")
ax.set_title("Counts in low-height + high-freq regions")
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            str(count), ha="center", va="bottom", fontsize=11)

plt.tight_layout()
out_path = Path("dataset_height_freq_analysis.png")
fig.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
