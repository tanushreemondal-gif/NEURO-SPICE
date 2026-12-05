"""Load the trained PINN and generate five-node voltage predictions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from device import resolve_device
from model import NeuroSPICEModel


def predict(
    model_path: Path | None = None,
    device_name: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    project_dir = Path(__file__).resolve().parent
    output_dir = project_dir / "outputs"
    model_path = model_path or output_dir / "neurospice_model.pt"
    device = resolve_device(device_name)

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    stop_s = float(config["time_stop_s"])

    model = NeuroSPICEModel(
        vdd=float(config["vdd"]),
        period_s=float(checkpoint["period_s"]),
        duration_s=stop_s,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device=device, dtype=torch.float64)
    model.eval()

    t_s = np.linspace(0.0, stop_s, 4000)
    t_norm = torch.tensor(
        t_s / stop_s, dtype=torch.float64, device=device
    ).unsqueeze(1)
    with torch.no_grad():
        voltages = model(t_norm).cpu().numpy()

    np.savez(
        output_dir / "neurospice_predictions.npz",
        time=t_s,
        voltages=voltages,
    )

    for stage in range(5):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(t_s * 1e9, voltages[:, stage], color="tab:blue")
        ax.set_title(f"NeuroSPICE V{stage + 1}")
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Voltage (V)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"V{stage + 1}_prediction.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for stage in range(5):
        ax.plot(t_s * 1e9, voltages[:, stage], label=f"V{stage + 1}")
    ax.set_title("Five-Stage Ring Oscillator: NeuroSPICE Prediction")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Voltage (V)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncols=5)
    fig.tight_layout()
    fig.savefig(output_dir / "all_predictions.png", dpi=180)
    plt.close(fig)

    print(f"Saved predictions: {output_dir / 'neurospice_predictions.npz'}")
    print(f"Saved waveform plots in: {output_dir}")
    print(f"Used compute device: {device}")
    return t_s, voltages


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device (auto uses CUDA when available)",
    )
    args = parser.parse_args()
    predict(device_name=args.device)
