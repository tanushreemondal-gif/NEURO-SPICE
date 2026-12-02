
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("pinn_output.csv")

t = df["time"] * 1e6

vg = (df["gate"] - 3.33333) * 1000
vd = (df["drain"] - 4.858) * 1000

plt.figure(figsize=(10, 5.5))

plt.plot(t, vg, label="Gate: Vg - 3.33333", linewidth=1.2)
plt.plot(t, vd, label="Drain: Vd - 4.858", linewidth=1.2)

plt.xlabel("Time (µs)")
plt.ylabel("Voltage (mV)")
plt.title("Transient Response — NeuroSPICE PINN")

plt.xlim(0, 100)
plt.ylim(-15, 15)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("neurospice_waveforms.png", dpi=300)
plt.show()
