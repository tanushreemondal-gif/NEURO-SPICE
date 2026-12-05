"""Compute-device selection for NeuroSPICE."""

import torch


def resolve_device(device_name: str = "auto") -> torch.device:
    """Resolve auto, cpu, or cuda and report unavailable CUDA explicitly."""
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_name not in {"cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but this PyTorch installation or system "
            "does not provide an available CUDA device."
        )
    return torch.device(device_name)
