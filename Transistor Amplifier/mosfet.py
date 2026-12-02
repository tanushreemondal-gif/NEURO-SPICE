
import torch

KP = 0.001
VTO = 1.0
LAMBDA = 0.02

CGS = 1e-12
CGD = 0.2e-12


def mosfet_current(vgs, vds):
    vov = torch.relu(vgs - VTO)

    triode_current = KP * (vov * vds - 0.5 * vds**2)
    saturation_current = 0.5 * KP * vov**2

    current = torch.where(
        vds < vov,
        triode_current,
        saturation_current
    )

    current = torch.where(
        vgs > VTO,
        current,
        torch.zeros_like(current)
    )

    return current * (1 + LAMBDA * vds)


def mosfet_gate_charge(vg, vd, vs):
    vgs = vg - vs
    vgd = vg - vd

    return CGS * vgs + CGD * vgd


def mosfet_drain_charge(vg, vd):
    return CGD * (vd - vg)
