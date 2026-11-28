import torch
from torch import nn
from torch.nn import functional as F


class PerCountyLSTM(nn.Module):
    """Shared LSTM applied independently to each county."""

    def __init__(self, input_size=8, hidden_size=64):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # Input: [batch, counties, time, features]
        batch, counties, time, features = x.shape

        # Each county becomes an independent temporal sequence.
        x = x.reshape(batch * counties, time, features)

        _, (hidden, _) = self.lstm(x)
        pred = self.head(hidden[-1])

        # Output: [batch, counties], in log1p precipitation space.
        return pred.reshape(batch, counties)


class CausalConvBlock(nn.Module):
    """Residual temporal convolution without future-time leakage."""

    def __init__(self, channels, dilation):
        super().__init__()

        self.dilation = dilation
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=3, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=3, dilation=dilation
        )
        self.activation = nn.ReLU()

    def causal_conv(self, x, conv):
        left_padding = 2 * self.dilation
        x = F.pad(x, (left_padding, 0))
        return conv(x)

    def forward(self, x):
        residual = x

        x = self.activation(self.causal_conv(x, self.conv1))
        x = self.causal_conv(x, self.conv2)

        return self.activation(x + residual)


class PerCountyTCN(nn.Module):
    """Shared causal TCN applied independently to each county."""

    def __init__(self, input_size=8, channels=64):
        super().__init__()

        self.input_projection = nn.Conv1d(
            input_size, channels, kernel_size=1
        )

        self.blocks = nn.Sequential(
            *[
                CausalConvBlock(channels, dilation=d)
                for d in [1, 2, 4, 8, 16]
            ]
        )

        self.head = nn.Linear(channels, 1)

    def forward(self, x):
        # Input: [batch, counties, time, features]
        batch, counties, time, features = x.shape

        # No mixing of data across counties.
        x = x.reshape(batch * counties, time, features)
        x = x.transpose(1, 2)

        x = self.input_projection(x)
        x = self.blocks(x)

        # Use the final observed timestep.
        x = x[:, :, -1]
        pred = self.head(x)

        return pred.reshape(batch, counties)
