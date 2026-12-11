"""Neural architectures for MAST PARCO: trajectory autoencoder and causal dynamics forecaster."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .channels import N_ACTUATOR_CHANNELS, N_STATE_CHANNELS
from .data import FORECAST


def _activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "elu":
        return nn.ELU(inplace=True)
    raise ValueError(f"Unknown activation: {name}")


def _ae_conv_block(
    cin: int, cout: int, kernel: int, stride: int, activation: str, use_bn: bool
) -> nn.Sequential:
    layers: List[nn.Module] = [nn.Conv1d(cin, cout, kernel, stride=stride, padding=kernel // 2)]
    if use_bn:
        layers.append(nn.BatchNorm1d(cout))
    layers.append(_activation(activation))
    return nn.Sequential(*layers)


def _compute_lengths(input_length: int, kernels: Sequence[int], strides: Sequence[int]) -> List[int]:
    lengths = [input_length]
    length = input_length
    for k, s in zip(kernels, strides):
        pad = k // 2
        length = (length + 2 * pad - k) // s + 1
        lengths.append(length)
    return lengths


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        channels: Sequence[int],
        kernels: Sequence[int],
        strides: Sequence[int],
        activation: str = "relu",
        use_bn: bool = True,
    ):
        super().__init__()
        assert len(channels) == len(kernels) == len(strides)
        self.blocks = nn.ModuleList()
        cin = in_channels
        for cout, k, s in zip(channels, kernels, strides):
            self.blocks.append(_ae_conv_block(cin, cout, k, s, activation, use_bn))
            cin = cout
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(cin, latent_dim)
        self.latent_dim = int(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.head(self.pool(x).flatten(1))


class Decoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        out_channels: int,
        channels: Sequence[int],
        lengths: Sequence[int],
        activation: str = "relu",
        use_bn: bool = True,
        up_kernel: int = 3,
    ):
        super().__init__()
        n = len(channels)
        assert len(lengths) == n + 1
        self.last_c = channels[-1]
        self.last_l = lengths[-1]

        self.fc = nn.Linear(latent_dim, self.last_c * self.last_l)
        self.bottleneck = _ae_conv_block(self.last_c, self.last_c, up_kernel, 1, activation, use_bn)

        self.up_blocks = nn.ModuleList()
        self.up_target_lengths: List[int] = []
        for i in range(n - 1, 0, -1):
            self.up_blocks.append(
                nn.Sequential(
                    nn.Conv1d(channels[i], channels[i - 1], up_kernel, stride=1, padding=up_kernel // 2),
                    nn.BatchNorm1d(channels[i - 1]) if use_bn else nn.Identity(),
                    _activation(activation),
                )
            )
            self.up_target_lengths.append(lengths[i])
        self.out_conv = nn.Conv1d(channels[0], out_channels, up_kernel, padding=up_kernel // 2)
        self.final_length = lengths[0]

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.bottleneck(self.fc(z).view(z.size(0), self.last_c, self.last_l))
        for block, target in zip(self.up_blocks, self.up_target_lengths):
            if x.size(-1) != target:
                x = F.interpolate(x, size=target, mode="linear", align_corners=False)
            x = block(x)
        if x.size(-1) != self.final_length:
            x = F.interpolate(x, size=self.final_length, mode="linear", align_corners=False)
        return self.out_conv(x)


class TrajectoryAutoencoder(nn.Module):
    """1D temporal convolutional autoencoder for normal state windows ``[B, C, L]``."""

    def __init__(
        self,
        in_channels: int = N_STATE_CHANNELS,
        latent_dim: int = 16,
        input_length: int = FORECAST,
        encoder_channels: Sequence[int] = (32, 64),
        encoder_kernels: Sequence[int] = (5, 3),
        encoder_strides: Sequence[int] = (2, 2),
        activation: str = "relu",
        use_batch_norm: bool = True,
        up_kernel: int = 3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.input_length = input_length
        self.lengths = _compute_lengths(input_length, encoder_kernels, encoder_strides)

        self.encoder = Encoder(
            in_channels,
            latent_dim,
            encoder_channels,
            encoder_kernels,
            encoder_strides,
            activation,
            use_batch_norm,
        )
        self.decoder = Decoder(
            latent_dim,
            in_channels,
            encoder_channels,
            self.lengths,
            activation,
            use_batch_norm,
            up_kernel,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.decoder(z), z

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class CausalDilatedTCN(nn.Module):
    """Causal dilated temporal convolution stack (left-only padding)."""

    def __init__(
        self,
        in_channels: int,
        hidden: int,
        out_channels: int,
        kernel: int = 3,
        dilations: Tuple[int, ...] = (1, 2, 4, 8),
    ):
        super().__init__()
        self.dilations = dilations
        self.kernel = kernel
        layers = []
        cin = in_channels
        for d in dilations:
            pad_left = (kernel - 1) * d
            layers.append(
                nn.Sequential(
                    nn.ConstantPad1d((pad_left, 0), 0.0),
                    nn.Conv1d(cin, hidden, kernel, dilation=d, padding=0),
                    nn.ReLU(),
                )
            )
            cin = hidden
        self.layers = nn.ModuleList(layers)
        self.head = nn.Conv1d(hidden, out_channels, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def receptive_field(self) -> int:
        return 1 + sum((self.kernel - 1) * d for d in self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


class DynamicsForecaster(nn.Module):
    """Causal cumulative-increment state forecaster ``(history, future_control) -> [B, F, C]``."""

    def __init__(
        self,
        hist_channels: int = N_STATE_CHANNELS + N_ACTUATOR_CHANNELS,
        ctrl_channels: int = N_ACTUATOR_CHANNELS,
        out_channels: int = N_STATE_CHANNELS,
        forecast_length: int = FORECAST,
        hidden: int = 64,
        kernel: int = 7,
        down_strides: Tuple[int, ...] = (2, 2),
        tcn_kernel: int = 3,
        tcn_dilations: Tuple[int, ...] = (1, 2, 4, 8),
    ):
        super().__init__()
        self.hist_channels = hist_channels
        self.ctrl_channels = ctrl_channels
        self.out_channels = out_channels
        self.forecast_length = forecast_length

        enc_layers = []
        cin = hist_channels
        for s in down_strides:
            enc_layers.append(
                nn.Sequential(
                    nn.Conv1d(cin, hidden, kernel, stride=s, padding=kernel // 2),
                    nn.ReLU(),
                )
            )
            cin = hidden
        self.hist_encoder = nn.Sequential(*enc_layers)

        self.ctrl_encoder = nn.Sequential(
            nn.ConstantPad1d((4, 0), 0.0),
            nn.Conv1d(ctrl_channels, hidden, 5, padding=0),
            nn.ReLU(),
        )
        self.decoder = CausalDilatedTCN(
            2 * hidden, hidden, out_channels, kernel=tcn_kernel, dilations=tcn_dilations
        )

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        return self.hist_encoder(history.permute(0, 2, 1)).mean(dim=2)

    def forward(self, history: torch.Tensor, future_control: torch.Tensor) -> torch.Tensor:
        ctx = self.encode_history(history)
        cf = self.ctrl_encoder(future_control.permute(0, 2, 1))
        ctx_b = ctx.unsqueeze(2).expand(-1, -1, cf.shape[2])
        delta = self.decoder(torch.cat([cf, ctx_b], dim=1))
        return delta.permute(0, 2, 1)

    def predict_state(self, history: torch.Tensor, future_control: torch.Tensor) -> torch.Tensor:
        delta = self.forward(history, future_control)
        last = history[:, -1:, : self.out_channels]
        return last + torch.cumsum(delta, dim=1)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
