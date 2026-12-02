import torch
import torch.nn as nn

class CircuitNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(5, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 3)
        )

        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, t):
        phase = 2 * torch.pi * 100000 * t

        features = torch.cat((
            t / 1e-4,
            torch.sin(phase),
            torch.cos(phase),
            torch.sin(2 * phase),
            torch.cos(2 * phase)
        ), dim=1)

        output = self.layers(features)

        vg = 3.33333 + 0.02 * output[:, 0:1]
        vd = 4.85799 + 0.02 * output[:, 1:2]
        vs = 0.0568025 + 0.02 * output[:, 2:3]

        return torch.cat((vg, vd, vs), dim=1)