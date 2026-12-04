import numpy as np
import matplotlib.pyplot as plt
import math
import os

rng = np.random.default_rng(42)
folder = os.path.dirname(os.path.abspath(__file__))

# Algorithm parameters
n = 30
iterations = 200
pa = 0.25
beta = 1.5

# Maintain design constraints
def repair(x):
    R, L = np.clip(x, [40.32, 10], [200, 200])

    min_length = (1296000 - 4*np.pi*R**3/3) / (np.pi*R**2)
    L = max(L, min_length)

    return np.array([R, min(L, 200)])

# Calculate design parameters
def design(x):
    R, L = x
    Ts = np.ceil(0.0193 * R / 0.0625) * 0.0625
    Th = np.ceil(0.00954 * R / 0.0625) * 0.0625
    return Ts, Th, R, L

# Fitness function: manufacturing cost
def cost(x):
    Ts, Th, R, L = design(x)

    return (0.6224 * Ts * R * L
            + 1.7781 * Th * R**2
            + 3.1661 * Ts**2 * L
            + 19.84 * Ts**2 * R)

# Levy flight parameter
sigma = (
    math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
    / (math.gamma((1 + beta) / 2)
       * beta * 2**((beta - 1) / 2))
)**(1 / beta)

# Levy flight
def levy():
    u = rng.normal(0, sigma, 2)
    v = rng.normal(size=2)
    return u / np.maximum(abs(v), 1e-12)**(1/beta)

# Initialize nests
nests = np.array([
    repair(x) for x in
    rng.uniform([40.32, 10], [200, 200], (n, 2))
])

scores = np.array([cost(x) for x in nests])
best = nests[np.argmin(scores)].copy()

history = [cost(best)]

# Cuckoo Search optimization
for _ in range(iterations):

    for i in range(n):

        # Generate new solution using Levy flight
        candidate = repair(
            nests[i] + 0.05 * levy() * (nests[i] - best)
        )

        # Select a random nest
        j = rng.integers(n)
        f = cost(candidate)

        # Replace inferior solution
        if f < scores[j]:
            nests[j] = candidate
            scores[j] = f

    # Abandon worst nests
    for j in np.argsort(scores)[-int(pa*n):]:
        nests[j] = repair(
            rng.uniform([40.32, 10], [200, 200])
        )
        scores[j] = cost(nests[j])

    # Update best solution
    j = np.argmin(scores)

    if scores[j] < cost(best):
        best = nests[j].copy()

    history.append(cost(best))

# Obtain optimized design
Ts, Th, R, L = design(best)

volume = np.pi * R**2 * L + 4*np.pi*R**3/3
initial_cost = history[0]
final_cost = cost(best)
reduction = (initial_cost - final_cost) / initial_cost * 100

# Display results
print("\n--- CUCKOO SEARCH ENGINEERING DESIGN ---\n")

print(f"Shell Thickness: {Ts:.4f} inches")
print(f"Head Thickness: {Th:.4f} inches")
print(f"Radius: {R:.4f} inches")
print(f"Length: {L:.4f} inches")
print(f"Volume: {volume:.2f} cubic inches")

print(f"\nInitial Cost: ${initial_cost:.2f}")
print(f"Optimized Cost: ${final_cost:.2f}")
print(f"Cost Reduction: {reduction:.2f}%")

# Graph 1: Convergence graph
plt.figure(figsize=(10, 6))

plt.plot(history, color="royalblue", linewidth=2.5,
         label="Best Design Cost")

plt.title("Cuckoo Search - Engineering Design Optimization",
          fontsize=14, fontweight="bold")

plt.xlabel("Number of Iterations")
plt.ylabel("Manufacturing Cost ($)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(folder, "Convergence_Graph.png"),
    dpi=300, bbox_inches="tight"
)

# Graph 2: Cost comparison
plt.figure(figsize=(8, 6))

values = [initial_cost, final_cost]

plt.bar(["Initial Best Cost", "Optimized Cost"],
        values, color=["tomato", "seagreen"],
        width=0.5, edgecolor="black")

plt.title("Manufacturing Cost Comparison",
          fontsize=15, fontweight="bold")

plt.ylabel("Manufacturing Cost ($)")
plt.ylim(0, max(values) * 1.2)
plt.grid(axis="y", alpha=0.25)

for i, value in enumerate(values):
    plt.text(i, value + 100, f"${value:.2f}",
             ha="center", fontweight="bold")

plt.tight_layout()

plt.savefig(
    os.path.join(folder, "Cost_Comparison.png"),
    dpi=300, bbox_inches="tight"
)

print("\nBoth graphs saved successfully!")
print("Saved in:", folder)

plt.show()