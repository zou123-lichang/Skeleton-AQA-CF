from __future__ import annotations

import torch
from torch import nn


class ResidualTCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation
        self.temporal = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=padding,
                dilation=dilation,
            ),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=padding,
                dilation=dilation,
            ),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.activation(inputs + self.temporal(inputs)))


class ResidualTCNScorer(nn.Module):
    """Non-graph temporal-convolutional continuous quality scorer."""

    def __init__(
        self,
        channels: int = 128,
        dropout: float = 0.1,
        score_mean: float = 0.0,
        score_std: float = 1.0,
    ) -> None:
        super().__init__()
        if channels % 8 != 0:
            raise ValueError("channels must be divisible by 8 for GroupNorm")
        if score_std <= 0:
            raise ValueError("score_std must be positive")
        self.channels = int(channels)
        self.dropout_probability = float(dropout)
        self.register_buffer(
            "score_mean",
            torch.tensor(float(score_mean), dtype=torch.float32),
        )
        self.register_buffer(
            "score_std",
            torch.tensor(float(score_std), dtype=torch.float32),
        )
        self.stem = nn.Sequential(
            nn.Conv1d(75, channels, kernel_size=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            ResidualTCNBlock(channels, dilation, dropout)
            for dilation in (1, 2, 4, 8, 16)
        )
        self.regressor = nn.Sequential(
            nn.Linear(2 * channels, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def standardized_score(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != 3 or inputs.shape[3] != 25:
            raise ValueError(
                "ResidualTCNScorer expects input shaped (N, 3, T, 25), "
                f"received {tuple(inputs.shape)}"
            )
        sequence = inputs.permute(0, 1, 3, 2).contiguous().flatten(1, 2)
        features = self.stem(sequence)
        for block in self.blocks:
            features = block(features)
        mean = features.mean(dim=2)
        standard_deviation = torch.sqrt(
            features.var(dim=2, unbiased=False).clamp_min(1e-8)
        )
        return self.regressor(torch.cat((mean, standard_deviation), dim=1))

    def normalize_targets(self, targets: torch.Tensor) -> torch.Tensor:
        return (targets - self.score_mean) / self.score_std

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        standardized = self.standardized_score(inputs)
        return self.score_mean + self.score_std * standardized
