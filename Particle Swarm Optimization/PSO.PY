import numpy as np
import matplotlib.pyplot as plt
import os

np.random.seed(42)

# Location of Python file
folder = os.path.dirname(os.path.abspath(__file__))

# Generator cost coefficients
a = np.array([0.01, 0.02, 0.015])
b = np.array([5, 4, 6])
c = np.array([100, 120, 150])

# Generator limits and power demand
Pmin = np.array([50, 50, 50])
Pmax = np.array([200, 150, 180])
demand = 300

# PSO parameters
n = 30
iterations = 100
w, c1, c2 = 0.7, 1.5, 1.5

# Fitness function
def cost(P):
    return np.sum(a * P**2 + b * P + c)

# Maintain generator limits and power balance
def repair(P):
    P = np.clip(P, Pmin, Pmax)
    difference = demand - np.sum(P)

    if abs(difference) > 1e-6:
        if difference > 0:
            room = Pmax - P
        else:
            room = P - Pmin

        if np.sum(room) > 0:
            P = P + difference * room / np.sum(room)

    return P

# Initialize particles and velocities
X = np.array([
    repair(np.random.uniform(Pmin, Pmax))
    for _ in range(n)
])

V = np.zeros_like(X)

# Initialize personal best and global best
pbest = X.copy()
gbest = min(pbest, key=cost).copy()
history = [cost(gbest)]

# PSO optimization
for _ in range(iterations):
    for i in range(n):
        r1, r2 = np.random.rand(2, 3)

        V[i] = (w * V[i]
                + c1 * r1 * (pbest[i] - X[i])
                + c2 * r2 * (gbest - X[i]))

        X[i] = repair(X[i] + V[i])

        if cost(X[i]) < cost(pbest[i]):
            pbest[i] = X[i].copy()

        if cost(pbest[i]) < cost(gbest):
            gbest = pbest[i].copy()

    history.append(cost(gbest))

# Display results
print("\n--- PSO POWER SYSTEM OPTIMIZATION ---\n")

for i, p in enumerate(gbest, 1):
    print(f"Generator {i}: {p:.2f} MW")

print(f"Total Power: {sum(gbest):.2f} MW")
print(f"Initial Best Cost: ${history[0]:.2f}/hour")
print(f"Minimum Cost: ${cost(gbest):.2f}/hour")

# Compare with equal power distribution
initial_cost = cost(np.array([100, 100, 100]))
savings = initial_cost - cost(gbest)

print(f"Cost Before Optimization: ${initial_cost:.2f}/hour")
print(f"Cost Savings: ${savings:.2f}/hour")

# Graph 1: Convergence Graph
plt.figure(figsize=(10, 6))

plt.plot(history, color="royalblue", linewidth=2.5,
         label="Best Generation Cost")

plt.title("PSO Convergence - Power System Optimization",
          fontsize=15, fontweight="bold")

plt.xlabel("Number of Iterations")
plt.ylabel("Generation Cost ($/hour)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(folder, "Convergence_Graph.png"),
    dpi=300, bbox_inches="tight"
)

# Graph 2: Optimized Power Distribution
plt.figure(figsize=(9, 6))

plt.bar(["Generator 1", "Generator 2", "Generator 3"],
        gbest, color=["royalblue", "seagreen", "orange"],
        width=0.5, edgecolor="black")

plt.title("Optimized Power Distribution Using PSO",
          fontsize=15, fontweight="bold")

plt.xlabel("Generators")
plt.ylabel("Power Output (MW)")
plt.ylim(0, max(gbest) * 1.25)
plt.grid(axis="y", alpha=0.25)

for i, value in enumerate(gbest):
    plt.text(i, value + 3, f"{value:.2f} MW",
             ha="center", fontweight="bold")

plt.tight_layout()

plt.savefig(
    os.path.join(folder, "Power_Distribution.png"),
    dpi=300, bbox_inches="tight"
)

print("\nBoth graphs saved successfully!")
print("Saved in:", folder)

# Display both graphs
plt.show()