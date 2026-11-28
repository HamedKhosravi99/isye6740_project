import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()

        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(
        self,
        grid_index,
        kernel_size=3,
        input_hours=72,
        input_features=8,
        base_channels=16,
    ):
        super().__init__()

        if kernel_size not in (1, 3):
            raise ValueError("kernel_size must be 1 or 3")

        index = torch.tensor(grid_index.copy(), dtype=torch.long)

        if index.ndim != 2 or index.shape[1] != 2:
            raise ValueError("grid_index must have shape [159, 2]")

        self.register_buffer("grid_index", index)
        self.kernel_size = kernel_size
        self.input_hours = input_hours
        self.input_features = input_features

        c = base_channels
        in_channels = input_hours * input_features

        self.encoder1 = ConvBlock(in_channels, c, kernel_size)
        self.encoder2 = ConvBlock(c, 2 * c, kernel_size)
        self.bottleneck = ConvBlock(2 * c, 4 * c, kernel_size)

        self.decoder2 = ConvBlock(6 * c, 2 * c, kernel_size)
        self.decoder1 = ConvBlock(3 * c, c, kernel_size)

        self.head = nn.Conv2d(c, 1, kernel_size=1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        # Input shape: [B, 159, 72, 8]
        batch_size, counties, hours, features = x.shape

        if (
            counties != self.grid_index.shape[0]
            or hours != self.input_hours
            or features != self.input_features
        ):
            raise ValueError(f"Unexpected input shape: {tuple(x.shape)}")

        rows = self.grid_index[:, 0]
        cols = self.grid_index[:, 1]

        # Convert county histories into spatial feature channels.
        county_features = (
            x.permute(0, 2, 3, 1)
            .reshape(batch_size, hours * features, counties)
        )

        grid = x.new_zeros(batch_size, hours * features, 18, 19)
        grid[:, :, rows, cols] = county_features

        enc1 = self.encoder1(grid)

        if self.kernel_size == 3:
            # Spatial U-Net: multiscale encoder-decoder.
            enc2 = self.encoder2(self.pool(enc1))
            center = self.bottleneck(self.pool(enc2))

            up2 = F.interpolate(
                center,
                size=enc2.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        else:
            # Pointwise control: no spatial pooling.
            enc2 = self.encoder2(enc1)
            center = self.bottleneck(enc2)
            up2 = center

        dec2 = self.decoder2(torch.cat([up2, enc2], dim=1))

        if self.kernel_size == 3:
            up1 = F.interpolate(
                dec2,
                size=enc1.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        else:
            up1 = dec2

        dec1 = self.decoder1(torch.cat([up1, enc1], dim=1))

        # Predict precipitation on the log1p scale.
        pred_grid = self.head(dec1)

        return pred_grid[:, 0, rows, cols]
