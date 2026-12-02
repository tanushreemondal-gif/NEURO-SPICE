
import torch

from network import CircuitNetwork
from physics import circuit_residuals

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CircuitNetwork().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

t = torch.linspace(0, 100e-6, 1000, device=device).reshape(-1, 1)
t.requires_grad_(True)

t0 = torch.zeros((1, 1), device=device)

initial_target = torch.tensor(
    [[3.33333, 4.85799, 0.0568025]],
    device=device
)

best_loss = float("inf")

for epoch in range(12000):
    optimizer.zero_grad()

    voltages = model(t)

    gate, drain, source = circuit_residuals(t, voltages)

    gate_loss = torch.mean((gate / 0.01) ** 2)
    drain_loss = torch.mean((drain / 0.01) ** 2)
    source_loss = torch.mean((source / 0.01) ** 2)

    initial_loss = torch.mean(
        ((model(t0) - initial_target) / 0.02) ** 2
    )

    loss = gate_loss + drain_loss + source_loss + 10 * initial_loss

    loss.backward()
    optimizer.step()

    current_loss = loss.item()

    if current_loss < best_loss:
        best_loss = current_loss
        torch.save(model.state_dict(), "mosfet_amplifier_charge_best.pth")

    if (epoch + 1) % 1000 == 0:
        print(
            f"Epoch {epoch + 1} | "
            f"Total: {current_loss:.8e} | "
            f"Best: {best_loss:.8e} | "
            f"Gate: {gate_loss.item():.8e} | "
            f"Drain: {drain_loss.item():.8e} | "
            f"Source: {source_loss.item():.8e} | "
            f"IC: {initial_loss.item():.8e}"
        )

print(f"Best loss: {best_loss:.8e}")
print("Best model saved.")
