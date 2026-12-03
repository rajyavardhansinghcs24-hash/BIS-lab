import numpy as np
import matplotlib.pyplot as plt
import statistics

# Initialize parameters
load = [100, 20, 80, 40, 60]
initial_load = load.copy()
n = len(load)
iterations = 10

history = [load.copy()]
initial_variance = statistics.pvariance(load)

print("Initial Workload:", load)

# Parallel Cellular Algorithm
for t in range(iterations):
    change = [0] * n

    # Neighbourhood interaction
    for i in range(n - 1):
        transfer = int((load[i] - load[i + 1]) / 4)

        change[i] -= transfer
        change[i + 1] += transfer

    # Simultaneous cell updates
    load = [load[i] + change[i] for i in range(n)]

    history.append(load.copy())

    print(f"Iteration {t+1}: {load}")

# Performance evaluation
final_variance = statistics.pvariance(load)
reduction = (1 - final_variance / initial_variance) * 100

print("\n----- PERFORMANCE ANALYSIS -----")
print("Final Workload:", load)
print("Ideal Workload:", sum(initial_load) / n)
print("Initial Variance:", initial_variance)
print("Final Variance:", final_variance)
print(f"Load Imbalance Reduction: {reduction:.2f}%")

# Graphical representation
history = np.array(history)

plt.figure(figsize=(12, 6))

for i in range(n):
    plt.plot(range(iterations + 1),
             history[:, i],
             marker='o',
             linewidth=2.5,
             label=f'Node {i+1}')

plt.axhline(sum(initial_load) / n,
            linestyle='--',
            color='black',
            label='Ideal Workload')

plt.title('Distributed Load Balancing using PCA',
          fontsize=16, fontweight='bold')

plt.xlabel('Number of Iterations', fontsize=12)
plt.ylabel('Workload (Units)', fontsize=12)
plt.xticks(range(iterations + 1))
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig('PCA_Distributed_Computing.png', dpi=300)
plt.show()