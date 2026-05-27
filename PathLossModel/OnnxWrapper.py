"""ONNX-exportable wrapper that handles raw-input → normalised-input conversion.

This wrapper is intended **only for export / inference**.  During training you
should normalise the data yourself (see ``PathLossModel.normalization``) and
feed it directly to ``PathLossUNet``.

Usage (export)
--------------
>>> from PathLossModel.OnnxWrapper import OnnxWrapper
>>> from PathLossModel.PathLossUnet import PathLossUNet
>>> from PathLossModel.normalization import normalise_spatial, normalise_cell
>>>
>>> # 1. Train PathLossUNet with normalised data
>>> # 2. Load checkpoint into a fresh PathLossUNet
    >>> model = PathLossUNet(in_channels=9, cell_param_size=4)
>>> model.load_state_dict(checkpoint["model_state_dict"])
>>>
>>> # 3. Wrap for ONNX export (accepts **raw** inputs)
>>> wrapped = OnnxWrapper(model, norm_stats)
>>> torch.onnx.export(wrapped, (raw_spatial, raw_cell), "model.onnx")
"""

import torch
import torch.nn as nn

from PathLossModel.normalization import normalise_spatial, normalise_cell


class OnnxWrapper(nn.Module):
    """
    Wraps ``PathLossUNet`` and performs input normalisation internally.

    Parameters
    ----------
    model : nn.Module
        A ``PathLossUNet`` instance (or any compatible U-Net).
    norm_stats : dict
        Dictionary produced by ``prepare_datasets()`` containing
        ``spatial_mins``, ``spatial_ranges``, ``cell_params_min``,
        ``cell_params_range``, ``azimuth_index``.
    eps : float
        Small constant to avoid division by zero.
    """

    def __init__(self, model: nn.Module, norm_stats: dict, eps: float = 1e-6):
        super().__init__()
        self.model = model
        self.eps = eps
        self.norm_stats = norm_stats

        # ------------------------------------------------------------------
        # Spatial normalisation buffers  (C, ) → broadcast to (1, C, 1, 1)
        # ------------------------------------------------------------------
        spatial_mins = torch.tensor(norm_stats["spatial_mins"], dtype=torch.float32)
        spatial_ranges = torch.tensor(norm_stats["spatial_ranges"], dtype=torch.float32)
        spatial_ranges = torch.where(
            spatial_ranges > 0,
            spatial_ranges,
            torch.ones_like(spatial_ranges),
        )
        self.register_buffer("spatial_mins", spatial_mins.view(1, -1, 1, 1))
        self.register_buffer("spatial_ranges", spatial_ranges.view(1, -1, 1, 1))

    def forward(self, raw_spatial: torch.Tensor, raw_cell: torch.Tensor) -> torch.Tensor:
        norm_spatial = normalise_spatial(
            raw_spatial, self.spatial_mins, self.spatial_ranges, self.eps
        )
        norm_cell = normalise_cell(raw_cell, self.norm_stats, self.eps)
        pred, _ = self.model(norm_spatial, norm_cell)
        return pred
