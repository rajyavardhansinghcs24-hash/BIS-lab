
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Parameters
VOLUME = 1.0
LOWER_RADIUS = 0.2
UPPER_RADIUS = 1.5
NUM_NESTS = 25
PA = 0.25
ALPHA = 0.05
MAX_ITER = 150

rng = np.random.default_rng(42)


# Calculate tank height
def tank_height(radius):
    return VOLUME / (math.pi * radius ** 2)


# Fitness function: minimize surface area
def fitness(radius):
    height = tank_height(radius)
    return 2 * math.pi * radius**2 + 2 * math.pi * radius * height


# Generate a random Levy step
def levy_step(beta=1.5):
    numerator = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    denominator = (
        math.gamma((1 + beta) / 2)
        * beta
        * 2 ** ((beta - 1) / 2)
    )
    sigma = (numerator / denominator) ** (1 / beta)

    u = rng.normal(0, sigma)
    v = rng.normal(0, 1)

    return u / (abs(v) ** (1 / beta) + 1e-12)


# Generate a new solution using Levy flight
def levy_flight(radius):
    new_radius = radius + ALPHA * levy_step()
    return float(np.clip(new_radius, LOWER_RADIUS, UPPER_RADIUS))


# Main Cuckoo Search algorithm
def cuckoo_search():
    nests = rng.uniform(LOWER_RADIUS, UPPER_RADIUS, NUM_NESTS)

    best_radius = float(min(nests, key=fitness))
    best_area = fitness(best_radius)
    history = [best_area]

    for t in range(MAX_ITER):

        # Select random nest and generate new solution
        i = int(rng.integers(NUM_NESTS))
        new = levy_flight(float(nests[i]))

        # Select another random nest
        j = int(rng.integers(NUM_NESTS))

        # Replace if new solution is better
        if fitness(new) < fitness(float(nests[j])):
            nests[j] = new

        # Preserve best solution
        if fitness(new) < best_area:
            best_radius = new
            best_area = fitness(new)

        # Abandon worst nests
        k = round(PA * NUM_NESTS)

        if k > 0:
            scores = [fitness(float(x)) for x in nests]
            worst = np.argsort(scores)[-k:]

            nests[worst] = rng.uniform(
                LOWER_RADIUS, UPPER_RADIUS, k
            )

        # Update global best
        current = float(min(nests, key=fitness))

        if fitness(current) < best_area:
            best_radius = current
            best_area = fitness(current)

        history.append(best_area)

    return best_radius, best_area, history


# Execute algorithm
def main():
    radius, area, history = cuckoo_search()
    height = tank_height(radius)

    print("CUCKOO SEARCH - CYLINDRICAL WATER TANK")
    print(f"Fixed volume        : {VOLUME:.2f} m^3 (1000 litres)")
    print(f"Optimal radius      : {radius:.4f} m")
    print(f"Optimal height      : {height:.4f} m")
    print(f"Minimum surface area: {area:.4f} m^2")
    print(f"Height / Diameter   : {height / (2 * radius):.4f}")

    # Save graphs in the same folder as the Python file
    output_dir = Path(__file__).resolve().parent

    # Graph 1: Convergence
    plt.figure(figsize=(8, 5))
    plt.plot(history, linewidth=2)
    plt.xlabel("Iteration")
    plt.ylabel("Best Surface Area (m²)")
    plt.title("Cuckoo Search Convergence")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "cuckoo_convergence.png", dpi=160)

    # Graph 2: Optimization
    radii = np.linspace(LOWER_RADIUS, UPPER_RADIUS, 300)
    areas = [fitness(float(r)) for r in radii]

    plt.figure(figsize=(8, 5))
    plt.plot(radii, areas, label="Surface Area")
    plt.scatter(
        radius, area,
        color="red",
        s=75,
        label="Optimal Design"
    )

    plt.xlabel("Tank Radius (m)")
    plt.ylabel("Surface Area (m²)")
    plt.title("Water Tank Design Optimization")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "cuckoo_tank_design.png", dpi=160)

    print(f"\nGraphs saved in: {output_dir}")

    # Display both graphs
    plt.show()


if __name__ == "__main__":
    main()
