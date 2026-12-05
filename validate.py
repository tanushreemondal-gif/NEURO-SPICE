"""Validate the trained solution against residuals and initial conditions."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from device import resolve_device
from loss import initial_voltage_vector
from model import NeuroSPICEModel
from physics import voltage_residual
from ring_oscillator import RingOscillatorConfig


def validate(device_name: str = "auto") -> dict:
    project_dir = Path(__file__).resolve().parent
    output_dir = project_dir / "outputs"
    device = resolve_device(device_name)
    checkpoint = torch.load(
        output_dir / "neurospice_model.pt",
        map_location="cpu",
        weights_only=False,
    )
    config_dict = checkpoint["config"]
    config = RingOscillatorConfig(**{
        key: value
        for key, value in config_dict.items()
        if key in RingOscillatorConfig.__dataclass_fields__
    })

    model = NeuroSPICEModel(
        vdd=config.vdd,
        period_s=float(checkpoint["period_s"]),
        duration_s=config.time_stop_s,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device=device, dtype=torch.float64)
    model.eval()

    t_s = torch.linspace(
        config.time_start_s,
        config.time_stop_s,
        2000,
        dtype=torch.float64,
        device=device,
    ).unsqueeze(1).requires_grad_(True)
    t_norm = t_s / config.time_stop_s

    residual = voltage_residual(model, t_norm, config).detach().cpu().numpy()
    voltages = model(t_norm.detach()).detach().cpu().numpy()

    initial_t = torch.zeros((1, 1), dtype=torch.float64, device=device)
    initial_prediction = model(initial_t).detach()
    target_initial = initial_voltage_vector(config).to(
        device=device, dtype=initial_prediction.dtype
    ).unsqueeze(0)
    initial_error = torch.max(torch.abs(initial_prediction - target_initial)).item()

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "neurospice_validation.npz",
        time=t_s.detach().numpy().squeeze(),
        residual=residual,
        voltages=voltages,
    )

    fig, axes = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    for stage, ax in enumerate(axes):
        ax.plot(t_s.detach().numpy().squeeze() * 1e9, residual[:, stage])
        ax.set_ylabel(f"R{stage + 1}")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (ns)")
    fig.suptitle("Circuit-Equation Residuals")
    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png", dpi=180)
    plt.close(fig)

    result = {
        "initial_condition_max_error_v": initial_error,
        "initial_prediction_v": initial_prediction.cpu().squeeze().tolist(),
        "target_initial_v": target_initial.cpu().squeeze().tolist(),
        "residual_max_current_a": float(np.max(np.abs(residual))),
        "residual_mean_absolute_current_a": float(np.mean(np.abs(residual))),
        "voltage_min_v": float(np.min(voltages)),
        "voltage_max_v": float(np.max(voltages)),
    }
    (output_dir / "validation.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    print(f"Used compute device: {device}")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device (auto uses CUDA when available)",
    )
    args = parser.parse_args()
    validate(args.device)
