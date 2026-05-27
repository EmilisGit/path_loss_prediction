#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.utils.tensorboard import SummaryWriter
from PathLossModel.PathLossUnet import PathLossUNet


def visualize_architecture(
    log_dir: str = "runs/model_architecture",
    spatial_shape=(1, 9, 256, 256),
    cell_shape=(1, 4),
    device: str = "cpu",
):
    """
    Instantiate PathLossUNet, create dummy inputs, and write the computation
    graph to TensorBoard via SummaryWriter.add_graph.
    """
    model = PathLossUNet(
        in_channels=spatial_shape[1],
        cell_param_size=cell_shape[1],
    ).to(device).eval()

    dummy_spatial = torch.randn(*spatial_shape, device=device)
    dummy_cell = torch.randn(*cell_shape, device=device)

    # Console info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: PathLossUNet")
    print(f"  Spatial input shape:  {spatial_shape}")
    print(f"  Cell param shape:     {cell_shape}")
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print()

    writer = SummaryWriter(log_dir=log_dir)

    # Write the model graph
    try:
        writer.add_graph(model, (dummy_spatial, dummy_cell))
        print(f"Successfully wrote model graph to '{log_dir}'")
    except Exception as exc:
        print(f"add_graph failed: {exc}")
        print("Attempting JIT trace fallback...")
        try:
            traced = torch.jit.trace(model, (dummy_spatial, dummy_cell))
            writer.add_graph(traced, (dummy_spatial, dummy_cell))
            print(f"Successfully wrote traced model graph to '{log_dir}'")
        except Exception as exc2:
            print(f"JIT trace also failed: {exc2}")

    # Store the model text representation as a supplementary reference
    writer.add_text("model/structure", f"```\n{model}\n```")
    writer.close()

    print(f"\nTo view the architecture, run:")
    print(f"    tensorboard --logdir={log_dir}")
    print(f"\nThen open http://localhost:6006 in your browser and click the GRAPHS tab.")
    print(f"\nWSL users: run with --host 0.0.0.0")
    print(f"    tensorboard --logdir={log_dir} --host 0.0.0.0")
    print(f"Then open http://localhost:6006 (or the WSL IP) in your Windows browser.")


if __name__ == "__main__":
    visualize_architecture()
