
import pandas as pd
import matplotlib.pyplot as plt

lt = pd.read_csv("sch1.txt", sep="\t")
nn = pd.read_csv("pinn_output_charge.csv")

t_lt = lt["time"] * 1e6
t_nn = nn["time"] * 1e6

vg_lt = (lt["V(n003)"] - 3.33333) * 1000
vd_lt = (lt["V(n002)"] - 4.858) * 1000

vg_nn = (nn["gate"] - 3.33333) * 1000
vd_nn = (nn["drain"] - 4.858) * 1000

plt.figure(figsize=(10,7))

gate, = plt.plot(
    t_lt, vg_lt,
    "--",
    color="#000000",
    zorder=3,
    label="Gate - LTspice",
    linewidth=1.0
)

plt.plot(
    t_nn, vg_nn,
    color="#ADD8E6",
    zorder=2,
    label="Gate - NeuroSPICE",
    linewidth=2.0
)

drain, = plt.plot(
    t_lt, vd_lt,
    "--",
    color="#000000",
    zorder=3,
    label="Drain - LTspice",
    linewidth=1.0
)

plt.plot(
    t_nn, vd_nn,
    color="#FA8072",
    zorder=2,
    label="Drain - NeuroSPICE",
    linewidth=2.0
)

plt.xlabel("Time (µs)")
plt.ylabel("Voltage (mV)")
plt.title("Transient Response: LTspice vs NeuroSPICE")

plt.xlim(0, 100)
plt.ylim(-15, 15)

plt.grid(True, alpha=0.25)
plt.legend(loc="upper right", frameon=True)

plt.tight_layout()

plt.savefig("LTspice_vs_NeuroSPICE2.png", dpi=300)
plt.savefig("LTspice_vs_NeuroSPICE2.pdf")

plt.show()
