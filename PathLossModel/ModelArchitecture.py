import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PathLossModel.PathLossUnet import PathLossUNet
from torchinfo import summary


def print_architecture_summary(model, spatial_shape=(1, 9, 256, 256), cell_shape=(1, 4), device="cpu"):
    """
    Prints a detailed summary of the model using torchinfo,
    followed by high-level architecture notes.
    """
    model = model.to(device).eval()

    dummy_spatial = torch.randn(*spatial_shape, device=device)
    dummy_cell = torch.randn(*cell_shape, device=device)

    # torchinfo supports multiple inputs via a list of input sizes
    summary(
        model,
        input_data=[dummy_spatial, dummy_cell],
        col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds"],
        col_width=20,
        row_settings=["var_names"],
        verbose=1,
        device=device,
    )

    # --- Parameter count ---
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "=" * 90)
    print("ARCHITECTURE NOTES")
    print("=" * 90)
    print(f"  • Total parameters:         {total_params:,}")
    print(f"  • Trainable parameters:     {trainable_params:,}")
    print(f"  • Non-trainable params:     {total_params - trainable_params:,}")
    print(f"  • Spatial input channels:   {model.inc.double_conv[0].in_channels}")
    print(f"  • Cell param size:          {model.cell_param_size}")
    print(f"  • U-Net base channels:      64")
    print(f"  • Encoder depths:           64 → 128 → 256")
    print(f"  • Output channels:          {model.outc.out_channels}")
    print(f"  • Input / output resolution: Fixed at {spatial_shape[-2]}×{spatial_shape[-1]} (divisible by 8 for clean U-Net downsampling)")
    print("=" * 90)


if __name__ == "__main__":
    model = PathLossUNet(
        in_channels=9,
        cell_param_size=4,
    )
    print_architecture_summary(model)
