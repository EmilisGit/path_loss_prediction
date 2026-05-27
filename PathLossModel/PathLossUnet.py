import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)
 
    
class SpatialSelfAttention(nn.Module):
    """
    Multi-head self-attention over spatial positions.

    Input:  (B, C, H, W)
    Output: (B, C, H, W)  — same shape, residual connection included

    The spatial positions become the token sequence (length = H*W).
    Learned 2-D sinusoidal positional encoding is added so the model
    knows *where* each token is — important for directional shadow reasoning.
    """

    def __init__(self, channels: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"

        self.channels = channels
        self.num_heads = num_heads

        # Project to Q, K, V in one shot
        self.qkv = nn.Linear(channels, channels * 3, bias=False)
        self.proj_out = nn.Linear(channels, channels, bias=False)

        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

        # Positional encoding (learned, 2-D)
        # We register as a buffer; it is re-generated if spatial size changes.
        self._pe_cache: dict = {}

    def _positional_encoding(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """Learned-free 2-D sinusoidal PE, shape (1, H*W, C)."""
        key = (H, W)
        if key not in self._pe_cache:
            C = self.channels
            pe = torch.zeros(H * W, C, device=device)
            y_pos = torch.arange(H, device=device).unsqueeze(1).repeat(1, W).reshape(-1)
            x_pos = torch.arange(W, device=device).unsqueeze(0).repeat(H, 1).reshape(-1)

            # Use first half of channels for y, second half for x
            half = C // 2
            div = torch.exp(
                torch.arange(0, half, 2, device=device) * -(math.log(10000.0) / half)
            )
            pe[:, 0:half:2] = torch.sin(y_pos.unsqueeze(1) * div)
            pe[:, 1:half:2] = torch.cos(y_pos.unsqueeze(1) * div)
            pe[:, half::2] = torch.sin(x_pos.unsqueeze(1) * div)
            pe[:, half + 1::2] = torch.cos(x_pos.unsqueeze(1) * div)

            self._pe_cache[key] = pe.unsqueeze(0)  # (1, H*W, C)
        return self._pe_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Flatten spatial dims → token sequence
        tokens = x.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, N, C)

        # Add positional encoding
        pe = self._positional_encoding(H, W, x.device)
        tokens = tokens + pe

        # Pre-norm
        tokens_norm = self.norm(tokens)

        # QKV projection
        qkv = self.qkv(tokens_norm).reshape(B, H * W, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)   # (3, B, heads, N, head_dim)
        q, k, v = qkv.unbind(0)             # each (B, heads, N, head_dim)

        # Scaled dot-product attention (uses flash attention when available)
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout.p if self.training else 0.0)

        # Merge heads, project back
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B, H * W, C)
        attn_out = self.proj_out(attn_out)

        # Residual + reshape back to (B, C, H, W)
        out = (tokens + attn_out).reshape(B, H, W, C).permute(0, 3, 1, 2)
        return out


class PathLossUNet(nn.Module):
    def __init__(self, in_channels: int, cell_param_size: int,
                 attn_heads: int = 8, deep_supervise: bool = True):
        super().__init__()
        self.cell_param_size = cell_param_size
        self.deep_supervise = deep_supervise

        # Encoder
        self.inc   = DoubleConv(in_channels + cell_param_size, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))

        # Bottleneck
        self.bottleneck_conv1 = DoubleConv(512, 512)
        self.bottleneck_attn  = SpatialSelfAttention(512, num_heads=attn_heads)
        self.bottleneck_conv2 = DoubleConv(512, 512)

        # Decoder
        self.up1   = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(512, 256)
        self.up2   = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(256, 128)
        self.up3   = nn.ConvTranspose2d(128, 64,  kernel_size=2, stride=2)
        self.conv3 = DoubleConv(128, 64)

        # Shadow prediction head — branches off d1 (H/4 = 64×64).
        # Predicts binary line-of-sight / Fresnel clearance.
        # Raw logits (no sigmoid) — BCEWithLogitsLoss will apply it.
        self.shadow_head = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        self.outc = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, norm_spatial: torch.Tensor, norm_cell: torch.Tensor):
        B, _, H, W = norm_spatial.shape

        cell_spatial = norm_cell.view(B, -1, 1, 1).expand(-1, -1, H, W)
        x = torch.cat([norm_spatial, cell_spatial], dim=1)

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Bottleneck
        x4 = self.bottleneck_conv1(x4)
        x4 = self.bottleneck_attn(x4)
        x4 = self.bottleneck_conv2(x4)

        # Decoder
        d1 = self.up1(x4)
        d1 = self.conv1(torch.cat([x3, d1], dim=1))  # (B, 256, H/4, W/4)

        shadow_pred = self.shadow_head(d1)           # (B, 1, H/4, W/4)

        d2 = self.up2(d1)
        d2 = self.conv2(torch.cat([x2, d2], dim=1))
        d3 = self.up3(d2)
        d3 = self.conv3(torch.cat([x1, d3], dim=1))

        return self.outc(d3), shadow_pred