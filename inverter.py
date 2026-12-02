"""Five-node CMOS inverter ring equations."""

import torch

from mosfet import nmos_drain_current, pmos_drain_current


def node_currents(
    voltages: torch.Tensor,
    beta_n: float = 0.000300,
    beta_p: float = 0.000750,
) -> torch.Tensor:
    """
    Calculate net PMOS-minus-NMOS current for each output node.

    voltages has shape (N, 5), with columns V1 through V5.
    """
    v5 = voltages[:, 4:5]
    v1 = voltages[:, 0:1]
    v2 = voltages[:, 1:2]
    v3 = voltages[:, 2:3]
    v4 = voltages[:, 3:4]

    inputs = (v5, v1, v2, v3, v4)
    outputs = (v1, v2, v3, v4, v5)
    net = []

    for vin, vout in zip(inputs, outputs):
        ipmos = pmos_drain_current(vin, vout, beta_p)
        inmos = nmos_drain_current(vin, vout, beta_n)
        net.append(ipmos - inmos)

    return torch.cat(net, dim=1)

