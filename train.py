"""Train the five-stage ring-oscillator NeuroSPICE PINN."""

import argparse
import json
import random
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from loss import combined_loss
from device import resolve_device
from model import NeuroSPICEModel
from ring_oscillator import DEFAULT_CONFIG


def set_seed(seed: int = 1234) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalized_time(t_seconds: torch.Tensor, stop_s: float) -> torch.Tensor:
    return t_seconds / stop_s


def load_ltspice_reference(
    db_path: Path,
) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    if not db_path.exists():
        return None
    conn = sqlite3.connect(db_path)
    voltage_names = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM signals ORDER BY signal"
        ).fetchall()
    ]
    expected_names = ["V(in2)", "V(n002)", "V(n003)", "V(n004)", "V(n001)"]
    if voltage_names != expected_names:
        conn.close()
        raise ValueError(
            "LTspice waveform order must be V(in2), V(n002), V(n003), "
            f"V(n004), V(n001); found {voltage_names}"
        )
    quoted = ", ".join(f'"{name}"' for name in ["time"] + voltage_names)
    rows = conn.execute(
        f"SELECT {quoted} FROM samples WHERE step = 1 ORDER BY point"
    ).fetchall()
    conn.close()
    if not rows:
        return None
    arr = np.asarray(rows, dtype=np.float64)
    crossings = np.flatnonzero((arr[1:, 1] >= 0.9) & (arr[:-1, 1] < 0.9))
    if crossings.size < 2:
        raise ValueError("LTspice reference does not contain two rising V(in2) edges")
    period_s = float(np.mean(np.diff(arr[crossings, 0])))
    return (
        torch.tensor(arr[:, 0:1], dtype=torch.float64),
        torch.tensor(arr[:, 1:], dtype=torch.float64),
        period_s,
    )


def train(
    epochs: int = 6000,
    learning_rate: float = 2e-3,
    device_name: str = "auto",
) -> Path:
    set_seed()
    device = resolve_device(device_name)
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    config = DEFAULT_CONFIG
    reference = load_ltspice_reference(output_dir / "ltspice_waveforms.db")
    if reference is None:
        raise FileNotFoundError(
            "LTspice waveforms are missing. Run the schematic and export "
            "V(in2), V(n002), V(n003), V(n004), and V(n001) to "
            "outputs/ltspice_waveforms.db first."
        )
    t_reference_s, v_reference, period_s = reference
    model = NeuroSPICEModel(
        vdd=config.vdd,
        period_s=period_s,
        duration_s=config.time_stop_s,
    )
    model = model.to(device=device, dtype=torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    reference_time_norm = normalized_time(
        t_reference_s, config.time_stop_s
    ).to(device=device, dtype=torch.float64)
    physics_indices = torch.linspace(
        0,
        len(reference_time_norm) - 1,
        min(256, len(reference_time_norm)),
        device=device,
    ).long()
    t_physics = reference_time_norm[physics_indices].detach().requires_grad_(True)
    t_initial = torch.tensor(
        [[0.0]], dtype=torch.float64, device=device, requires_grad=True
    )
    t_reference = reference_time_norm
    print(f"Using compute device: {device}")
    print(
        f"Using {len(t_reference)} LTspice samples at "
        f"{1.0 / period_s:.6g} Hz for physics-informed fitting."
    )
    v_reference = v_reference.to(device=device, dtype=torch.float64)
    history = {
        "epoch": [],
        "total": [],
        "physics": [],
        "initial": [],
        "reference": [],
    }

    print("Training NeuroSPICE PINN...")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        total, physics, initial = combined_loss(
            model,
            t_physics,
            t_initial,
            config,
            t_reference=t_reference,
            v_reference=v_reference,
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        if epoch == 1 or epoch % 500 == 0:
            print(
                f"Epoch {epoch:5d}/{epochs} "
                f"total={total.item():.3e} "
                f"physics={physics.item():.3e} "
                f"initial={initial.item():.3e} "
                f"reference={torch.mean(((model(t_reference) - v_reference) / config.vdd) ** 2).item():.3e}"
            )
        if epoch == 1 or epoch % 25 == 0:
            history["epoch"].append(epoch)
            history["total"].append(float(total.item()))
            history["physics"].append(float(physics.item()))
            history["initial"].append(float(initial.item()))
            history["reference"].append(
                float(
                    torch.mean(
                        ((model(t_reference) - v_reference) / config.vdd) ** 2
                    ).item()
                )
            )

    model_path = output_dir / "neurospice_model.pt"
    torch.save(
        {
            "model_state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "config": vars(config),
            "period_s": period_s,
        },
        model_path,
    )

    history_path = output_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["total"], label="Total")
    plt.plot(history["epoch"], history["physics"], label="Physics")
    plt.plot(history["epoch"], history["initial"], label="Initial condition")
    plt.plot(history["epoch"], history["reference"], label="LTspice reference")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=180)
    plt.close()

    print(f"Saved model: {model_path}")
    print(f"Saved training history: {history_path}")
    return model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6000)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device (auto uses CUDA when available)",
    )
    args = parser.parse_args()
    train(args.epochs, args.learning_rate, args.device)
