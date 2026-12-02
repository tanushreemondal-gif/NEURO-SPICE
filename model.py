"""PyTorch neural network for predicting five ring-oscillator node voltages."""

import torch
from torch import nn


class NeuroSPICEModel(nn.Module):
    def __init__(
        self,
        hidden_width: int = 64,
        hidden_layers: int = 4,
        vdd: float = 1.8,
        period_s: float = 0.576e-9,
        duration_s: float = 10e-9,
        harmonics: int = 24,
    ):
        super().__init__()
        self.vdd = vdd
        self.period_s = period_s
        self.duration_s = duration_s
        self.harmonics = harmonics

        layers = [nn.Linear(1 + 2 * harmonics, hidden_width), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers.extend((nn.Linear(hidden_width, hidden_width), nn.Tanh()))
        layers.append(nn.Linear(hidden_width, 5))
        self.network = nn.Sequential(*layers)

        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        time_seconds = t * self.duration_s
        frequencies = torch.arange(
            1,
            self.harmonics + 1,
            dtype=t.dtype,
            device=t.device,
        ).unsqueeze(0)
        phase = (2.0 * torch.pi / self.period_s) * time_seconds * frequencies
        features = torch.cat((t, torch.sin(phase), torch.cos(phase)), dim=1)
        return self.network(features)
