import random
import numpy as np
import matplotlib.pyplot as plt
from functools import lru_cache

random.seed(42)

# Generate sample dataset
x = np.linspace(-5, 5, 21)
y = x*x + 2*x + 1

# Initialize parameters
operators = "+-*"
terminals = "x123"

head = 7
length = 2 * head + 1
size = 100
generations = 100

# Gene expression: chromosome to equation
def express(gene):
    nodes = [gene[0]]
    children = {}
    j = 1

    for i, token in enumerate(nodes):
        if token in operators:
            children[i] = (j, j+1)
            nodes.extend(gene[j:j+2])
            j += 2

    def build(i):
        token = nodes[i]

        if token not in operators:
            return token

        a, b = children[i]
        return f"({build(a)}{token}{build(b)})"

    return build(0)

# Fitness function: Mean Squared Error
@lru_cache(None)
def fitness(gene):
    equation = express(gene)

    pred = eval(equation,
                {"__builtins__": {}},
                {"x": x})

    return float(np.mean((y - pred)**2))

# Initialize random chromosomes
population = [
    "".join(
        random.choices(operators + terminals, k=head)
        + random.choices(terminals, k=head+1)
    )
    for _ in range(size)
]

history = []

# Gene Expression Algorithm
for g in range(generations + 1):

    population.sort(key=fitness)
    history.append(fitness(population[0]))

    if history[-1] < 1e-10 or g == generations:
        break

    # Preserve best chromosomes
    new = population[:2]

    while len(new) < size:

        # Selection
        a, b = random.choices(population[:20], k=2)

        # Crossover
        p = random.randrange(1, length)
        child = list(a[:p] + b[p:])

        # Mutation
        for i in range(length):
            if random.random() < 0.08:
                child[i] = random.choice(
                    operators + terminals
                    if i < head else terminals
                )

        new.append("".join(child))

    population = new

# Display best solution
best = population[0]
equation = express(best)

print("----- SYMBOLIC REGRESSION -----")
print("Best Chromosome:", best)
print("Discovered Equation:", equation)
print("Initial MSE:", history[0])
print("Final MSE:", history[-1])
print("Generations Required:", g)

# Generate predicted values
xx = np.linspace(-5, 5, 200)

pred = eval(equation,
            {"__builtins__": {}},
            {"x": xx})

# Graph 1: Actual vs Predicted
plt.figure(figsize=(12, 6))

plt.scatter(x, y, color="royalblue",
            s=50, label="Actual Data", zorder=3)

plt.plot(xx, np.broadcast_to(pred, xx.shape),
         color="red", linewidth=2.5,
         label="Discovered Equation")

plt.title("GEA - Symbolic Regression",
          fontsize=16, fontweight="bold")

plt.xlabel("Input (x)")
plt.ylabel("Output (y)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("GEA_Regression.png", dpi=300)
plt.show()

# Graph 2: Fitness Convergence
plt.figure(figsize=(12, 6))

plt.plot(history, marker="o",
         color="green", linewidth=2.5)

plt.fill_between(range(len(history)),
                 history, alpha=0.1)

plt.title("GEA - Fitness Convergence",
          fontsize=16, fontweight="bold")

plt.xlabel("Generation")
plt.ylabel("Mean Squared Error")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("GEA_Convergence.png", dpi=300)
plt.show()