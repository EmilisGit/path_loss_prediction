import json
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, random_split
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from pathlib import Path
import kornia.losses as kl
import torch.nn.functional as F

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
from functions.create_spatial_gain_map import create_spatial_gain_map

TOPO_PATH = 'Rasters/lks_lt_imagery_10m_cog.tif'
ELEV_PATH = 'Rasters/elevation_cog.tif'
DSM_PATH  = 'Rasters/clutterHeight_cog.tif'
TASK_DIR = _project_root / "PathLossDataset2" / "Run4"

# Only the params that are NOT already encoded as spatial channels.
# height, azimuth, tilt, electricalTilt are all baked into the 2D gain map,
# viewshed, distance and angle maps.
cell_params = ["frequency", "power", "miscLoss", "antennaGain"]


class PathLossDataset(Dataset):
    def __init__(self, topo_path, elev_path, dsm_path, cell_data_list):
        self.topo_path = topo_path
        self.elev_path = elev_path
        self.dsm_path = dsm_path
        self.cell_data_list = cell_data_list

    def __len__(self):
        return len(self.cell_data_list)

    @property
    def spatial_channels(self):
        """Channel count: topo(3) + elev(1) + dsm(1) + gain(1) + dist(1) + sin(1) + cos(1) = 9."""
        return 9

    @property
    def cell_vector_size(self):
        """Infer raw cell vector size from the first sample (scalar params only)."""
        return len(self.cell_data_list[0]["params"])

    def __getitem__(self, idx):
        cell_info = self.cell_data_list[idx]

        # 1. Target (256x256, fully covered)
        with rasterio.open(cell_info['target_path']) as src:
            target = src.read(1).astype(np.float32)
            bounds = src.bounds
            shape = target.shape
            resolution = src.res[0]  # assume square pixels

        # 2. Spatial patches aligned to target bounds
        with rasterio.Env():
            with rasterio.open(self.topo_path) as s_topo, \
                 rasterio.open(self.elev_path) as s_elev, \
                 rasterio.open(self.dsm_path) as s_dsm:

                topo = s_topo.read(
                    (1, 2, 3),
                    window=from_bounds(*bounds, transform=s_topo.transform),
                    boundless=True,
                    out_shape=(3, *shape),
                    resampling=Resampling.bilinear,
                )
                elev_raw = s_elev.read(
                    1,
                    window=from_bounds(*bounds, transform=s_elev.transform),
                    boundless=True,
                    out_shape=shape,
                    resampling=Resampling.nearest,
                )
                # Elevation relative to transmitter ground level (centre pixel)
                elev_at_tx = float(elev_raw[shape[0] // 2, shape[1] // 2])
                elev = (elev_raw - elev_at_tx).astype(np.float32)
                dsm = s_dsm.read(
                    1,
                    window=from_bounds(*bounds, transform=s_dsm.transform),
                    boundless=True,
                    out_shape=shape,
                    resampling=Resampling.nearest,
                )

        # 3. Generate antenna gain map (transmitter always at image centre)
        tx_height = float(cell_info['height'])
        rx_height = 1.5
        azimuth = float(cell_info['azimuth'])
        downtilt = cell_info['tilt'] + cell_info['electricalTilt']
        tx_orientation = (azimuth, downtilt)

        H_pattern = -np.array(cell_info['horizontalPattern'], dtype=np.float32)
        V_pattern = -np.array(cell_info['verticalPattern'], dtype=np.float32)

        gain_map = create_spatial_gain_map(
            H_pattern, V_pattern, shape, tx_height, rx_height, tx_orientation, resolution
        ).astype(np.float32)

        # 5. Distance and angle (sin, cos) maps for spatial awareness (centre-based)
        height_px, width_px = shape
        tx_x = (width_px * resolution) / 2.0
        tx_y = (height_px * resolution) / 2.0
        x_coords = np.arange(0, width_px * resolution, resolution)
        y_coords = np.arange(0, height_px * resolution, resolution)
        X, Y = np.meshgrid(x_coords, y_coords)
        dx = X - tx_x
        dy = Y - tx_y
        dist_map = np.sqrt(dx**2 + dy**2).astype(np.float32)
        angle = np.arctan2(dy, dx)
        sin_map = np.sin(angle).astype(np.float32)
        cos_map = np.cos(angle).astype(np.float32)

        spatial_input = np.concatenate([
            topo,
            elev[np.newaxis, ...],
            dsm[np.newaxis, ...],
            gain_map[np.newaxis, ...],
            dist_map[np.newaxis, ...],
            sin_map[np.newaxis, ...],
            cos_map[np.newaxis, ...],
        ], axis=0).astype(np.float32)

        # 6. Binary viewshed mask (auxiliary target for shadow prediction)
        with rasterio.open(cell_info['viewshed_path']) as s_vs:
            viewshed = s_vs.read(
                1,
                window=from_bounds(*bounds, transform=s_vs.transform),
                boundless=True,
                out_shape=shape,
                resampling=Resampling.nearest,
            )
        viewshed = (viewshed > 0.5).astype(np.float32)  # force binary

        # 7. Cell vector — only the 4 params not already in spatial channels
        # [frequency, power, miscLoss, antennaGain]
        cell_vector = cell_info['params'].astype(np.float32)

        return (
            torch.from_numpy(spatial_input),
            torch.from_numpy(cell_vector),
            torch.from_numpy(target).unsqueeze(0),
            torch.from_numpy(viewshed).unsqueeze(0),
        )

def mae_loss(pred, target):
    l1_loss = (pred - target).abs().mean()
    return l1_loss

def l1_ssim_loss(pred, target, norm_stats, ssim_weight=1.0, window_size=11):
    """
    Combined L1 (MAE) + SSIM loss.

    L1 is computed on the raw signal-strength scale. SSIM is computed on
    data normalised to [0, 1] and then scaled back to the raw scale so the
    two terms are comparable.
    """
    if not (torch.isfinite(pred).all() and torch.isfinite(target).all()):
        return torch.tensor(float('nan'), device=pred.device, dtype=pred.dtype)

    t_min = float(norm_stats["target_min"])
    t_max = float(norm_stats["target_max"])
    t_range = t_max - t_min + 1e-8

    # L1 on raw values
    l1_loss = (pred - target).abs().mean()

    # SSIM on normalised [0, 1] values
    pred_norm = torch.clamp((pred - t_min) / t_range, 0.0, 1.0)
    target_norm = torch.clamp((target - t_min) / t_range, 0.0, 1.0)

    h, w = pred_norm.shape[-2:]
    ws = min(window_size, h, w)
    if ws % 2 == 0:
        ws -= 1
    ws = max(ws, 3)

    ssim_map = kl.ssim_loss(
        pred_norm,
        target_norm,
        window_size=ws,
        max_val=1.0,
        reduction='none',
    )
    ssim_loss = ssim_map.mean()

    return l1_loss + (ssim_weight * t_range * ssim_loss)

def prepare_datasets(task_dir=TASK_DIR, seed=42):
    training_data = {}
    for td in sorted(task_dir.iterdir()):
        if not td.is_dir():
            continue
        metadata = td / "metadata.json"
        if not metadata.exists():
            continue
        json_data = json.loads(metadata.read_text())
        predictor = json_data["predictor"]
        training_data[json_data["metadata"]["taskId"]] = {
            "target_path": td / "cell_fs_square.tif",
            "viewshed_path": td / "viewshed.tif",
            "params": np.array([predictor[p] for p in cell_params], dtype=np.float32),
            "horizontalPattern": np.array(predictor["horizontalPattern"], dtype=np.float32),
            "verticalPattern": np.array(predictor["verticalPattern"], dtype=np.float32),
            "height": float(predictor["height"]),
            "azimuth": float(predictor["azimuth"]),
            "tilt": float(predictor.get("tilt", 0.0)),
            "electricalTilt": float(predictor.get("electricalTilt", 0.0)),
        }
    print(f"Loaded {len(training_data)} entries.")

    all_params = np.array([t["params"] for t in training_data.values()])
    params_min = all_params.min(axis=0)
    params_max = all_params.max(axis=0)
    params_range = np.where(params_max != params_min, params_max - params_min, 1.0)

    # Spatial, target & auxiliary-map stats (first 100 samples)
    print("Computing spatial stats from samples...")
    topo_vals, elev_vals, dsm_vals = [], [], []
    target_vals = []
    gain_vals = []
    dist_vals = []
    sin_vals = []
    cos_vals = []
    for task in list(training_data.values())[:100]:
        with rasterio.open(task["target_path"]) as src:
            target_patch = src.read(1)
            target_vals += [float(target_patch.min()), float(target_patch.max())]
            bounds = src.bounds
            shape = src.shape
            resolution = src.res[0]

        # Compute gain map for stats (transmitter at image centre)
        tx_height = float(task['height'])
        rx_height = 1.5
        azimuth = float(task['azimuth'])
        downtilt = task['tilt'] + task['electricalTilt']
        tx_orientation = (azimuth, downtilt)
        H_pattern = -task['horizontalPattern']
        V_pattern = -task['verticalPattern']
        gain_map = create_spatial_gain_map(
            H_pattern, V_pattern, shape, tx_height, rx_height, tx_orientation, resolution
        )
        gain_vals += [float(gain_map.min()), float(gain_map.max())]

        # Compute distance / angle maps for stats (centre-based)
        height_px, width_px = shape
        tx_x = (width_px * resolution) / 2.0
        tx_y = (height_px * resolution) / 2.0
        x_coords = np.arange(0, width_px * resolution, resolution)
        y_coords = np.arange(0, height_px * resolution, resolution)
        X, Y = np.meshgrid(x_coords, y_coords)
        dx = X - tx_x
        dy = Y - tx_y
        dist_map = np.sqrt(dx**2 + dy**2)
        angle = np.arctan2(dy, dx)
        dist_vals += [float(dist_map.min()), float(dist_map.max())]
        sin_vals += [float(np.sin(angle).min()), float(np.sin(angle).max())]
        cos_vals += [float(np.cos(angle).min()), float(np.cos(angle).max())]

        for path, store in [(TOPO_PATH, topo_vals), (DSM_PATH, dsm_vals)]:
            with rasterio.open(path) as src:
                patch = src.read(
                    1,
                    window=from_bounds(*bounds, transform=src.transform),
                    boundless=True,
                    out_shape=shape,
                )
            store += [float(patch.min()), float(patch.max())]

        # Elevation relative to transmitter ground level (centre pixel)
        with rasterio.open(ELEV_PATH) as src:
            elev_patch = src.read(
                1,
                window=from_bounds(*bounds, transform=src.transform),
                boundless=True,
                out_shape=shape,
            )
        elev_at_tx = float(elev_patch[shape[0] // 2, shape[1] // 2])
        relative_elev = elev_patch - elev_at_tx
        elev_vals += [float(relative_elev.min()), float(relative_elev.max())]

    spatial_stats = {
        "topo":     (min(topo_vals),     max(topo_vals)),
        "elev":     (min(elev_vals),     max(elev_vals)),
        "dsm":      (min(dsm_vals),      max(dsm_vals)),
        "gain":     (min(gain_vals),     max(gain_vals)),
        "dist":     (min(dist_vals),     max(dist_vals)),
        "sin":      (min(sin_vals),      max(sin_vals)),
        "cos":      (min(cos_vals),      max(cos_vals)),
    }
    target_stats = {
        "min": min(target_vals) if target_vals else -200.0,
        "max": max(target_vals) if target_vals else 50.0,
    }
    print(f"  target: [{target_stats['min']:.2f}, {target_stats['max']:.2f}]")
    for key, (lo, hi) in spatial_stats.items():
        print(f"  {key}: [{lo:.2f}, {hi:.2f}]")

    dataset = PathLossDataset(
        topo_path=TOPO_PATH,
        elev_path=ELEV_PATH,
        dsm_path=DSM_PATH,
        cell_data_list=list(training_data.values()),
    )

    train_size = int(0.75 * len(dataset))
    val_size = int(0.20 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )

    splits = {
        "train": train_dataset.indices,
        "val":   val_dataset.indices,
        "test":  test_dataset.indices,
    }
    save_dir = Path("checkpoints")
    save_dir.mkdir(exist_ok=True)
    with open(save_dir / "dataset_splits.json", "w") as f:
        json.dump({k: [int(i) for i in v] for k, v in splits.items()}, f)
    print(f"Saved dataset split indices to {save_dir / 'dataset_splits.json'}")

    def _get_range(stats, key):
        lo, hi = stats[key]
        return float(hi - lo) if hi != lo else 1.0

    topo_range = _get_range(spatial_stats, "topo")
    elev_range = _get_range(spatial_stats, "elev")
    dsm_range  = _get_range(spatial_stats, "dsm")
    gain_range = _get_range(spatial_stats, "gain")
    dist_range = _get_range(spatial_stats, "dist")
    sin_range  = _get_range(spatial_stats, "sin")
    cos_range  = _get_range(spatial_stats, "cos")

    spatial_mins = [
        spatial_stats["topo"][0],
        spatial_stats["topo"][0],
        spatial_stats["topo"][0],
        spatial_stats["elev"][0],
        spatial_stats["dsm"][0],
        spatial_stats["gain"][0],
        spatial_stats["dist"][0],
        spatial_stats["sin"][0],
        spatial_stats["cos"][0],
    ]
    spatial_ranges = [
        topo_range,
        topo_range,
        topo_range,
        elev_range,
        dsm_range,
        gain_range,
        dist_range,
        sin_range,
        cos_range,
    ]

    cell_param_size = len(params_min)  # simple min-max norm, no azimuth -> sin/cos

    norm_stats = {
        "spatial_mins": spatial_mins,
        "spatial_ranges": spatial_ranges,
        "cell_params_min": params_min.tolist(),
        "cell_params_range": params_range.tolist(),
        "cell_param_size": cell_param_size,
        "normalized_cell_size": cell_param_size,
        "target_min": float(target_stats["min"]),
        "target_max": float(target_stats["max"]),
    }

    return train_dataset, val_dataset, test_dataset, dataset, norm_stats
