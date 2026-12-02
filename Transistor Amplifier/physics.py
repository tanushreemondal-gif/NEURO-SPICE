
import torch

from mosfet import (
    mosfet_current,
    mosfet_gate_charge,
    mosfet_drain_charge
)

from circuit import (
    VDD, RD, RS, RG1, RG2, CIN,
    VIN_AMPLITUDE, VIN_FREQUENCY
)


def time_derivative(quantity, t):
    return torch.autograd.grad(
        quantity,
        t,
        grad_outputs=torch.ones_like(quantity),
        create_graph=True
    )[0]


def circuit_residuals(t, voltages):
    vg = voltages[:, 0:1]
    vd = voltages[:, 1:2]
    vs = voltages[:, 2:3]

    vgs = vg - vs
    vds = vd - vs

    id_mos = mosfet_current(vgs, vds)

    qg = mosfet_gate_charge(vg, vd, vs)
    qd = mosfet_drain_charge(vg, vd)

    iqg = time_derivative(qg, t)
    iqd = time_derivative(qd, t)
    iqs = -(iqg + iqd)

    dvg_dt = time_derivative(vg, t)

    vin_derivative = (
        VIN_AMPLITUDE * 2 * torch.pi * VIN_FREQUENCY
        * torch.cos(2 * torch.pi * VIN_FREQUENCY * t)
    )

    gate_residual = (
        (vg - VDD) / RG1
        + vg / RG2
        + CIN * (dvg_dt - vin_derivative)
        + iqg
    )

    drain_residual = (
        (vd - VDD) / RD
        + id_mos
        + iqd
    )

    source_residual = (
        vs / RS
        - id_mos
        + iqs
    )

    return gate_residual, drain_residual, source_residual
