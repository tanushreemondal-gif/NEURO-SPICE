"""Extract period, frequency, voltage levels, and phase information."""

import argparse
from pathlib import Path

import numpy as np


def rising_crossings(time: np.ndarray, voltage: np.ndarray, level: float):
    above = voltage >= level
    indices = np.flatnonzero(above[1:] & ~above[:-1])
    return time[indices]


def analyze(time: np.ndarray, voltages: np.ndarray) -> dict:
    results = {}
    time_s = np.asarray(time)

    for stage in range(5):
        voltage = voltages[:, stage]
        threshold = (float(np.max(voltage)) + float(np.min(voltage))) / 2.0
        rises = rising_crossings(time_s, voltage, threshold)
        if len(rises) >= 3:
            period = float(np.mean(np.diff(rises)))
            frequency = float(1.0 / period)
        else:
            period = float("nan")
            frequency = float("nan")

        results[f"V{stage + 1}"] = {
            "period_s": period,
            "frequency_hz": frequency,
            "peak_v": float(np.max(voltage)),
            "minimum_v": float(np.min(voltage)),
            "peak_to_peak_v": float(np.max(voltage) - np.min(voltage)),
            "threshold_rise_times_s": rises.tolist(),
        }

    return results


def analyze_file(npz_path: Path) -> dict:
    data = np.load(npz_path)
    return analyze(data["time"], data["voltages"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--npz",
        type=Path,
        default=Path(__file__).resolve().parent
        / "outputs"
        / "neurospice_predictions.npz",
    )
    args = parser.parse_args()
    import json

    result = analyze_file(args.npz)
    print(json.dumps(result, indent=2))
