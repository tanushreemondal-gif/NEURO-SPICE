"""Compare LTspice exported waveform data with NeuroSPICE predictions."""

import argparse
import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_ltspice_export(db_path: Path) -> tuple[np.ndarray, np.ndarray]:
    conn = sqlite3.connect(db_path)
    names = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM signals ORDER BY signal"
        ).fetchall()
    ]
    expected_names = ["V(in2)", "V(n002)", "V(n003)", "V(n004)", "V(n001)"]
    if names != expected_names:
        conn.close()
        raise ValueError(
            f"Expected LTspice node order {expected_names}, found {names}"
        )

    selected = ["time"] + names
    quoted = ", ".join(f'"{name}"' for name in selected)
    rows = conn.execute(
        f"SELECT {quoted} FROM samples WHERE step = 1 ORDER BY point"
    ).fetchall()
    conn.close()
    if not rows:
        raise ValueError("The LTspice export contains no samples for step 1")
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0], arr[:, 1:]


def rising_edge_times(time: np.ndarray, voltage: np.ndarray, level: float = 0.9):
    indices = np.flatnonzero((voltage[1:] >= level) & (voltage[:-1] < level))
    times = []
    for index in indices:
        fraction = (level - voltage[index]) / (voltage[index + 1] - voltage[index])
        times.append(time[index] + fraction * (time[index + 1] - time[index]))
    return np.asarray(times)


def compare(db_path: Path) -> dict:
    project_dir = Path(__file__).resolve().parent
    output_dir = project_dir / "outputs"
    data = np.load(output_dir / "neurospice_predictions.npz")
    pinn_time = data["time"]
    pinn_voltages = data["voltages"]

    lt_time, lt_voltages_raw = load_ltspice_export(db_path)
    if pinn_time[0] < lt_time[0] or pinn_time[-1] > lt_time[-1]:
        raise ValueError("NeuroSPICE time range extends beyond the LTspice data")
    lt_voltages = np.column_stack(
        [
            np.interp(pinn_time, lt_time, lt_voltages_raw[:, stage])
            for stage in range(5)
        ]
    )

    metrics = {}
    lt_edges = rising_edge_times(lt_time, lt_voltages_raw[:, 0])
    pinn_edges = rising_edge_times(pinn_time, pinn_voltages[:, 0])
    lt_period_s = float(np.mean(np.diff(lt_edges)))
    pinn_period_s = float(np.mean(np.diff(pinn_edges)))
    metrics["oscillation"] = {
        "LTspice_period_s": lt_period_s,
        "NeuroSPICE_period_s": pinn_period_s,
        "LTspice_frequency_hz": 1.0 / lt_period_s,
        "NeuroSPICE_frequency_hz": 1.0 / pinn_period_s,
        "frequency_difference_percent": abs(
            (1.0 / pinn_period_s - 1.0 / lt_period_s) / (1.0 / lt_period_s)
        )
        * 100.0,
    }
    node_labels = ["V1", "V2", "V3", "V4", "V5"]
    node_colors = ["#9ecbd5", "#ee8b7b", "#96bd91", "#b39ac9", "#d9b36c"]
    for stage in range(5):
        pinn = pinn_voltages[:, stage]
        spice = lt_voltages[:, stage]
        valid = np.isfinite(pinn) & np.isfinite(spice)
        mae = float(np.mean(np.abs(pinn[valid] - spice[valid])))
        rmse = float(np.sqrt(np.mean((pinn[valid] - spice[valid]) ** 2)))
        metrics[f"V{stage + 1}"] = {"MAE_v": mae, "RMSE_v": rmse}

    fig, ax = plt.subplots(figsize=(11, 6))
    stage1_signals = (
        ("Gate", 4, "#9ecbd5"),
        ("Drain", 0, "#ee8b7b"),
    )
    for label, stage, color in stage1_signals:
        ax.plot(
            pinn_time * 1e9,
            pinn_voltages[:, stage],
            color=color,
            linewidth=1.5,
            zorder=2,
            label=f"{label} - NeuroSPICE",
        )
        ax.plot(
            pinn_time * 1e9,
            lt_voltages[:, stage],
            color="#111111",
            linestyle=":",
            linewidth=1.8,
            marker=".",
            markersize=2.0,
            markevery=20,
            zorder=5,
            label=f"{label} - LTspice",
        )
    ax.set_ylabel("Voltage (V)")
    ax.set_xlabel("Time (ns)")
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.suptitle("Transient Response: LTspice vs NeuroSPICE")
    fig.tight_layout()
    fig.savefig(output_dir / "ltspice_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
    for stage, ax in enumerate(axes):
        ax.plot(
            pinn_time * 1e9,
            pinn_voltages[:, stage],
            color=node_colors[stage],
            linewidth=1.5,
            zorder=2,
            label=f"{node_labels[stage]} - NeuroSPICE",
        )
        ax.plot(
            pinn_time * 1e9,
            lt_voltages[:, stage],
            color="#111111",
            linestyle=":",
            linewidth=1.8,
            marker=".",
            markersize=2.0,
            markevery=20,
            zorder=5,
            label=f"{node_labels[stage]} - LTspice",
        )
        ax.set_ylabel(f"{node_labels[stage]} (V)")
        ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.8)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    axes[-1].set_xlabel("Time (ns)")
    fig.suptitle("Five-Stage Ring Oscillator: LTspice vs NeuroSPICE")
    fig.tight_layout()
    fig.savefig(output_dir / "ltspice_nodes_comparison.png", dpi=180)
    plt.close(fig)

    metrics["evaluation_note"] = (
        "Waveform errors are measured on the LTspice transient used for training; "
        "they are not held-out validation errors."
    )
    (output_dir / "ltspice_comparison.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "ltspice_waveforms.db",
    )
    args = parser.parse_args()
    compare(args.db)
