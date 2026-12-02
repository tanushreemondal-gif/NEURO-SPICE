"""Simplified MOSFET models used by the educational NeuroSPICE project."""

import torch


VDD = 1.8
VTH_N = 0.366
VTH_P = -0.412


def nmos_drain_current(
    vgs: torch.Tensor,
    vds: torch.Tensor,
    beta: torch.Tensor | float = 0.000300,
) -> torch.Tensor:
    """Return NMOS drain current for a simple long-channel MOSFET model."""
    cutoff = torch.clamp(vgs - VTH_N, min=0.0)
    overdrive = cutoff
    triode = beta * (overdrive * vds - 0.5 * vds * vds)
    saturation = 0.5 * beta * overdrive * overdrive
    active = torch.where(vds < overdrive, triode, saturation)
    return torch.where(vgs > VTH_N, active, torch.zeros_like(vgs))


def pmos_drain_current(
    vin: torch.Tensor,
    vout: torch.Tensor,
    beta: torch.Tensor | float = 0.000750,
) -> torch.Tensor:
    """Return PMOS current sourced from VDD toward the output node."""
    source_gate = VDD - vin
    source_drain = VDD - vout
    vsg = source_gate
    vsd = source_drain
    cutoff = torch.clamp(vsg - abs(VTH_P), min=0.0)
    triode = beta * (cutoff * vsd - 0.5 * vsd * vsd)
    saturation = 0.5 * beta * cutoff * cutoff
    active = torch.where(vsd < cutoff, triode, saturation)
    return torch.where(vsg > abs(VTH_P), active, torch.zeros_like(vin))

