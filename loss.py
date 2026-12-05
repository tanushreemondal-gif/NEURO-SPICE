"""Loss functions for training the NeuroSPICE PINN."""

import torch

from physics import voltage_residual
from ring_oscillator import RingOscillatorConfig


def initial_voltage_vector(config: RingOscillatorConfig) -> torch.Tensor:
    # Match the LTspice startup: IN2 starts at 0 V while the five-node
    # alternating initial estimate follows from the inverter chain.
    return torch.tensor([0.0, 1.8, 0.0, 1.8, 0.0]) * (
        config.vdd / 1.8
    )


def combined_loss(
    model,
    t_physics: torch.Tensor,
    t_initial: torch.Tensor,
    config: RingOscillatorConfig,
    initial_weight: float = 25.0,
    t_reference: torch.Tensor | None = None,
    v_reference: torch.Tensor | None = None,
    reference_weight: float = 1.0,
    physics_weight: float = 0.002,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    residual = voltage_residual(model, t_physics, config)
    # Normalize residual voltage slopes by an illustrative 10 V/ ns scale.
    residual_scale = config.load_capacitance_f * 1e10
    physics_loss = torch.mean((residual / residual_scale) ** 2)

    predicted_initial = model(t_initial)
    target_initial = initial_voltage_vector(config).to(
        device=predicted_initial.device,
        dtype=predicted_initial.dtype,
    ).unsqueeze(0).expand_as(predicted_initial)
    initial_loss = torch.mean((predicted_initial - target_initial) ** 2)
    reference_loss = torch.zeros(
        (), dtype=physics_loss.dtype, device=physics_loss.device
    )
    if t_reference is not None and v_reference is not None:
        predicted_reference = model(t_reference)
        reference_loss = torch.mean(
            ((predicted_reference - v_reference) / config.vdd) ** 2
        )

    total_loss = (
        physics_weight * physics_loss
        + initial_weight * initial_loss
        + reference_weight * reference_loss
    )
    return total_loss, physics_loss, initial_loss
