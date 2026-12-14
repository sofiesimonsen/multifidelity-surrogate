
import torch
import torch.nn.functional as F
from torch import nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.block(x)

class ConvLSTMCell3D(nn.Module):
    def __init__(self, input_channels, hidden_channels):
        super().__init__()
        self.conv = nn.Conv3d(
            input_channels + hidden_channels,
            4 * hidden_channels,
            3,
            padding=1,
        )

    def forward(self, x, h, c):
        i, f, o, g = self.conv(
            torch.cat([x, h], dim=1)
        ).chunk(4, dim=1)

        c = (
            torch.sigmoid(f) * c
            + torch.sigmoid(i) * torch.tanh(g)
        )
        h = torch.sigmoid(o) * torch.tanh(c)

        return h, c

class LFSurrogate(nn.Module):
    def __init__(self, n_timesteps=100):
        super().__init__()
        self.n_timesteps = n_timesteps
        self.encoder1 = ConvBlock(2, 16)
        self.downsample = nn.Conv3d(
            16, 32, kernel_size=3, stride=3, padding=1
        )
        self.encoder2 = ConvBlock(32, 32)
        self.convlstm = ConvLSTMCell3D(32, 32)
        self.pressure_head = nn.Conv3d(32, 1, 1)
        self.swat_head = nn.Conv3d(32, 1, 1)

    
    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 2:
            raise ValueError(
                f"Expected (B,2,D,H,W), got {tuple(x.shape)}"
            )

        features = self.encoder1(x)

        # Original downsampling for HF60 input.
        if x.shape[-3:] == (15, 60, 60):
            features = torch.relu(self.downsample(features))

        # Other input resolutions: resize to the original
        # HF60 encoder input resolution first.
        else:
            features = F.interpolate(
                features,
                size=(15, 60, 60),
                mode="trilinear",
                align_corners=False
            )
            features = torch.relu(self.downsample(features))

        features = self.encoder2(features)

        b, _, d, h, w = features.shape
        state = features.new_zeros((b, 32, d, h, w))
        cell = torch.zeros_like(state)

        pressure, swat = [], []

        for _ in range(self.n_timesteps):
            state, cell = self.convlstm(features, state, cell)
            pressure.append(self.pressure_head(state).squeeze(1))
            swat.append(self.swat_head(state).squeeze(1))

        return (
            torch.stack(pressure, dim=1),
            torch.stack(swat, dim=1)
        )

