"""Physics residual calculations for the ring-oscillator PINN."""

import torch

from inverter import node_currents
from ring_oscillator import RingOscillatorConfig


def voltage_residual(
    model,
    t: torch.Tensor,
    config: RingOscillatorConfig,
) -> torch.Tensor:
    """Calculate C*dV/dt - (PMOS current - NMOS current)."""
    if not t.requires_grad:
        t = t.detach().requires_grad_(True)

    voltages = model(t)
    derivatives = []

    for column in range(5):
        derivative = torch.autograd.grad(
            voltages[:, column].sum(),
            t,
            create_graph=True,
            retain_graph=True,
        )[0]
        derivatives.append(derivative)

    dv_dnormalized_time = torch.cat(derivatives, dim=1)
    dvdt = dv_dnormalized_time / config.time_stop_s
    currents = node_currents(
        voltages,
        beta_n=config.beta_n,
        beta_p=config.beta_p,
    )
    residual = config.load_capacitance_f * dvdt - currents
    return residual
