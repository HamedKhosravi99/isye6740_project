import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=12, kernel_size=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.conv = nn.Conv2d(
            input_dim + hidden_dim,
            4 * hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )

    def forward(self, x, h, c):
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, g, o = gates.chunk(4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class ConvLSTM(nn.Module):
    def __init__(self, grid_index, kernel_size=3):
        super().__init__()

        # Map 159 counties into the 18x19 ERA5 grid
        self.register_buffer(
            "grid_index",
            torch.tensor(grid_index, dtype=torch.long),
        )

        self.hidden_dim = 12
        self.cell = ConvLSTMCell(
            input_dim=8,
            hidden_dim=12,
            kernel_size=kernel_size,
        )
        self.head = nn.Conv2d(12, 1, kernel_size=1)

    def forward(self, x):
        # x: [B, 159, 72, 8]
        B, N, T, C = x.shape

        r = self.grid_index[:, 0]
        c_idx = self.grid_index[:, 1]

        # [B, 159, 72, 8] -> [B, 72, 8, 159]
        x = x.permute(0, 2, 3, 1)

        grid = x.new_zeros(B, T, C, 18, 19)
        grid[:, :, :, r, c_idx] = x

        h = grid.new_zeros(B, self.hidden_dim, 18, 19)
        state = torch.zeros_like(h)

        for t in range(T):
            h, state = self.cell(grid[:, t], h, state)

        # Predict log1p precipitation amount
        pred_grid = self.head(h)
        return pred_grid[:, 0, r, c_idx]
