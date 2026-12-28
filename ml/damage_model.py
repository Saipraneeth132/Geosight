from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle odd shapes defensively.
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class SmallEncoder(nn.Module):
    """Shared encoder for pre/post images."""

    def __init__(self, in_channels: int = 3, base: int = 32) -> None:
        super().__init__()
        self.inc = ConvBlock(in_channels, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = self.inc(x)       # base
        x2 = self.down1(x1)    # base*2
        x3 = self.down2(x2)    # base*4
        x4 = self.down3(x3)    # base*8
        return x1, x2, x3, x4


class SiameseDamageUNet(nn.Module):
    """
    Siamese U-Net architecture for building damage segmentation.

    The model is trained when exported from a checkpoint via `ml/export_onnx.py --checkpoint ...`
    (producing `weights/damage_unet.onnx`). Deterministic seeded initialization applies only
    when `build_model(...)` is called without a trained checkpoint — that path is an
    architecture demo and must not be interpreted as real damage detection.

    Inputs:
      - pre:  (B, 3, H, W)
      - post: (B, 3, H, W)
    Output:
      - logits: (B, num_classes, H, W)
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 5, base: int = 32) -> None:
        super().__init__()
        if num_classes != 5:
            # The project spec requires 5 fixed classes; keep parameter for clarity.
            raise ValueError("This model is configured for 5 classes: background/no-damage/minor/major/destroyed")
        self.num_classes = num_classes
        self.encoder = SmallEncoder(in_channels=in_channels, base=base)

        # Fuse bottleneck features from pre/post branches.
        self.bottleneck = ConvBlock(base * 8 * 2, base * 16)

        # Decoder uses concatenated skip connections from both encoders.
        # Channel flow (base=32):
        #   bottleneck out: base*16 = 512
        #   up1: in 512, skip cat(pre3,post3)=base*4*2=256 -> out 256
        #   up2: in 256, skip cat(pre2,post2)=base*2*2=128 -> out 128
        #   up3: in 128, skip cat(pre1,post1)=base*1*2=64  -> out 64
        #   up4: in 64,  skip fused pre1/post1=base=32     -> out 32
        self.up1 = Up(base * 16, base * 4 * 2, base * 8)
        self.up2 = Up(base * 8, base * 2 * 2, base * 4)
        self.up3 = Up(base * 4, base * 1 * 2, base * 2)
        self.up4 = Up(base * 2, base, base)
        self.out_conv = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        if pre.shape != post.shape:
            raise ValueError(f"Pre/post shape mismatch: {pre.shape} vs {post.shape}")

        pre1, pre2, pre3, pre4 = self.encoder(pre)
        post1, post2, post3, post4 = self.encoder(post)

        x = torch.cat([pre4, post4], dim=1)
        x = self.bottleneck(x)

        x = self.up1(x, torch.cat([pre3, post3], dim=1))
        x = self.up2(x, torch.cat([pre2, post2], dim=1))
        x = self.up3(x, torch.cat([pre1, post1], dim=1))
        x = self.up4(x, torch.abs(post1 - pre1) + (post1 + pre1) * 0.5)
        return self.out_conv(x)


def build_model(num_classes: int = 5, base: int = 32, seed: int = 42) -> SiameseDamageUNet:
    """Build the SiameseDamageUNet with deterministic seeded initialization.

    No checkpoint is loaded; weights are random but seeded for reproducibility.
    Use this path for architecture verification / smoke tests only. To load a trained
    model, export via `ml/export_onnx.py --checkpoint runs/train/best.pt` and run
    inference with the exported `weights/damage_unet.onnx`.
    """
    torch.manual_seed(seed)
    model = SiameseDamageUNet(in_channels=3, num_classes=num_classes, base=base)
    model.eval()
    return model
