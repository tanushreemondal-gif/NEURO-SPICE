"""Configuration and topology for the five-stage ring oscillator."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RingOscillatorConfig:
    vdd: float = 1.8
    stages: int = 5
    load_capacitance_f: float = 10e-15
    beta_n: float = 0.000300
    beta_p: float = 0.000750
    time_start_s: float = 0.0
    time_stop_s: float = 10e-9


DEFAULT_CONFIG = RingOscillatorConfig()


def get_feedback_inputs(outputs):
    """Return Stage i input for the ring: V5, V1, V2, V3, V4."""
    import torch

    return torch.cat((outputs[:, 4:5], outputs[:, 0:4]), dim=1)
