import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def create_spatial_gain_map(H_pattern : np.array, V_pattern : np.array, env_shape : tuple, tx_height : float, rx_height : float, tx_orientation : tuple, resolution=1.0):
    """
    Projects 1D Horizontal and Vertical antenna patterns onto a 2D physical spatial grid.
    The transmitter is always assumed to be at the centre of the grid.
    
    Parameters:
    - H_pattern: list or 1D array of length 360 (Azimuth attenuation/gain in dB)
    - V_pattern: list or 1D array of length 360 (Elevation attenuation/gain in dB)
    - env_shape: tuple (height, width) representing the grid size in pixels
    - tx_height: float, transmitter height above ground in meters
    - rx_height: float, height of the receiver plane in meters
    - tx_orientation: tuple (heading_deg, downtilt_deg)
    - resolution: float, meters per pixel in the environment grid
    
    Returns:
    - 2D NumPy array of shape (height, width) containing the combined antenna gain.
    """
    H_pattern = np.array(H_pattern)
    V_pattern = np.array(V_pattern)
    height_px, width_px = env_shape
    tx_x = (width_px * resolution) / 2.0
    tx_y = (height_px * resolution) / 2.0
    heading, downtilt = tx_orientation
    
    # 2. Create the 2D spatial coordinate grid
    # x_coords and y_coords represent the physical distance in meters
    x_coords = np.arange(0, width_px * resolution, resolution)
    y_coords = np.arange(0, height_px * resolution, resolution)
    X, Y = np.meshgrid(x_coords, y_coords)
    
    # 3. Calculate relative distances
    dx = X - tx_x
    dy = Y - tx_y
    dz = tx_height - rx_height
    
    # 2D distance on the ground (add small epsilon to prevent division by zero at Tx exact location)
    dist_2d = np.sqrt(dx**2 + dy**2) + 1e-9 
    
    # 4. Calculate Absolute Angles (in degrees)
    # arctan2(dy, dx) gives angles CCW from +x (East).  In image coords y increases
    # downward, so North is -90°.  Add 90° to rotate to standard azimuth (0°=North, CW).
    azimuth_absolute = (np.degrees(np.arctan2(dy, dx)) + 90) % 360
    elevation_absolute = np.degrees(np.arctan2(dz, dist_2d))
    
    # 5. Calculate Relative Angles to Antenna Boresight
    # Adjust by heading and wrap to 0-359 degrees
    azimuth_relative = (azimuth_absolute - heading) % 360
    
    # Adjust by downtilt. 
    elevation_relative = (elevation_absolute + downtilt) % 360
    
    # 6. Map Angles to Integer Indices
    # Round to nearest degree to match the 360-length lists
    az_idx = np.round(azimuth_relative).astype(int) % 360
    el_idx = np.round(elevation_relative).astype(int) % 360
    
    # 7. Separability Assumption Lookup (Addition in dB)
    # NumPy advanced indexing applies the lookup to the entire grid instantly
    spatial_gain_map = H_pattern[az_idx] + V_pattern[el_idx]
    
    return spatial_gain_map

if __name__ == "__main__":
    parent_dir = Path(".").parent
    task_dir = parent_dir / "PathLossDataset2/Run4/510"
    print(task_dir)
    meta_path = task_dir / "metadata.json"
    target_path = task_dir / "cell_fs_square.tif"

    with open(meta_path) as f:
        metadata = json.load(f)

    predictor = metadata["predictor"]


    H_pattern = [-1 * p for p in predictor["horizontalPattern"]]
    V_pattern = [-1 * p for p in predictor["verticalPattern"]]

    gain_map = create_spatial_gain_map(H_pattern, V_pattern, (256, 256), 50.0, 1.5, (0,0), resolution=1.0)

    plt.figure(figsize=(8, 6))
    plt.title("Spatial Antenna Gain Map (Input for U-Net)")
    plt.imshow(gain_map, origin='lower', cmap='viridis')
    plt.colorbar(label='Gain/Attenuation (dB)')
    plt.scatter([128], [128], color='red', marker='x', label='Tx Location')
    plt.legend()
    plt.xlabel("X Coordinate (meters)")
    plt.ylabel("Y Coordinate (meters)")
    plt.show()