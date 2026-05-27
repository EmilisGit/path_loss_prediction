"""Shared normalisation helpers used by both the training loop and OnnxWrapper."""

import math
import torch


def normalise_spatial(raw_spatial, spatial_mins, spatial_ranges, eps=1e-6):
    """
    Min-max normalise every spatial channel.

    Parameters
    ----------
    raw_spatial : torch.Tensor, shape (B, C, H, W)
    spatial_mins : torch.Tensor, shape (1, C, 1, 1) or (C,)
    spatial_ranges : torch.Tensor, shape (1, C, 1, 1) or (C,)
    eps : float

    Returns
    -------
    torch.Tensor, same shape as ``raw_spatial``
    """
    return (raw_spatial - spatial_mins) / (spatial_ranges + eps)


def normalise_cell(raw_cell, norm_stats, eps=1e-6):
    """
    Min-max normalise every scalar cell parameter.

    Parameters
    ----------
    raw_cell : torch.Tensor, shape (B, raw_len)
    norm_stats : dict
        Must contain ``cell_params_min``, ``cell_params_range``.
    eps : float

    Returns
    -------
    torch.Tensor, same shape as ``raw_cell``
    """
    mins = torch.tensor(
        norm_stats["cell_params_min"],
        dtype=raw_cell.dtype,
        device=raw_cell.device,
    )
    ranges = torch.tensor(
        norm_stats["cell_params_range"],
        dtype=raw_cell.dtype,
        device=raw_cell.device,
    )
    ranges = torch.where(ranges > 0, ranges, torch.ones_like(ranges))
    return (raw_cell - mins) / (ranges + eps)
