
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(7)  # For reproducible results

# ========== 1. USER INPUT ==========

width = float(input("Map width [10]: ") or 10)
height = float(input("Map height [10]: ") or 10)

start = np.array(list(map(float,
    (input("Start x y [0 0]: ") or "0 0").split())))

goal = np.array(list(map(float,
    (input("Goal x y [10 10]: ") or "10 10").split())))

N = int(input("Number of wolves [35]: ") or 35)
MaxIter = int(input("Maximum iterations [150]: ") or 150)
count = int(input("Number of circular obstacles [2]: ") or 2)

# Default obstacle positions
examples = [(4, 5, 1.6), (7, 7, 1.4)]
obstacles = []

for i in range(count):
    default = examples[i] if i < len(examples) else (width/2, height/2, 1)
    values = input(
        f"Obstacle {i+1} x y radius {list(default)}: "
    ).strip()

    obstacle = tuple(map(float, values.split())) if values else default
    obstacles.append(obstacle)

# Validate user input
if width <= 0 or height <= 0 or N < 3 or MaxIter < 1 or count < 0:
    raise ValueError("Invalid map size, wolf count or iterations")

if start.size != 2 or goal.size != 2:
    raise ValueError("Start and goal need two coordinates: x y")

if np.any(start < 0) or np.any(start > [width, height]):
    raise ValueError("Start must be inside the map")

if np.any(goal < 0) or np.any(goal > [width, height]):
    raise ValueError("Goal must be inside the map")

if any(len(o) != 3 or o[2] <= 0 for o in obstacles):
    raise ValueError("Obstacles need x, y and a positive radius")

# ========== 2. FITNESS FUNCTION ==========

# Each wolf represents a route with two intermediate points
def route(wolf):
    return np.vstack((start, wolf.reshape(2, 2), goal))

def fitness(wolf):
    points = route(wolf)

    # Calculate total path distance
    length = np.sum(
        np.linalg.norm(np.diff(points, axis=0), axis=1)
    )

    penalty = 0

    # Check whether the path crosses any obstacle
    for cx, cy, radius in obstacles:
        center = np.array([cx, cy])

        for p, q in zip(points[:-1], points[1:]):
            v = q - p

            # Find closest point on path to obstacle
            t = np.clip(
                np.dot(center - p, v) /
                (np.dot(v, v) + 1e-12), 0, 1
            )

            distance = np.linalg.norm(p + t*v - center)

            # Penalize routes too close to obstacles
            penalty += 500 * max(
                0, radius + 0.15 - distance
            )

    return length + penalty

# ========== 3. GREY WOLF OPTIMIZER ==========

# Generate random wolves (possible routes)
limit = np.array([width, height, width, height])
wolves = np.random.rand(N, 4) * limit

# Store the best solution found
best = min(wolves, key=fitness).copy()

for iteration in range(MaxIter):

    # Sort wolves according to fitness
    wolves = np.array(sorted(wolves, key=fitness))

    # Update the best solution
    if fitness(wolves[0]) < fitness(best):
        best = wolves[0].copy()

    # Select the three best wolves
    alpha, beta, delta = wolves[:3].copy()

    # Parameter a decreases from 2 toward 0
    a = 2 * (1 - iteration / MaxIter)

    next_wolves = []

    # Update each wolf's position
    for X in wolves:
        candidates = []

        # Follow Alpha, Beta and Delta
        for leader in (alpha, beta, delta):

            # A controls direction and movement
            A = 2 * a * np.random.rand(4) - a

            # C introduces randomness
            C = 2 * np.random.rand(4)

            # Calculate new candidate position
            new = leader - A * np.abs(C * leader - X)
            candidates.append(new)

        # Average three candidate positions
        new_position = np.mean(candidates, axis=0)

        # Keep positions inside the map
        next_wolves.append(
            np.clip(new_position, 0, limit)
        )

    wolves = np.array(next_wolves)

# Check the final population
final_best = min(wolves, key=fitness)

if fitness(final_best) < fitness(best):
    best = final_best.copy()

# ========== 4. DISPLAY OUTPUT ==========

path = route(best)

# Calculate optimized path distance
length = np.sum(
    np.linalg.norm(np.diff(path, axis=0), axis=1)
)

penalty = fitness(best) - length

print("\n========== GWO RESULT ==========")
print("Optimized Path:", np.round(path, 2).tolist())
print("Total Path Distance:", round(length, 2))
print("Fitness Value:", round(fitness(best), 2))
print("Obstacle Avoidance:",
      "Successful" if penalty < 1e-7 else "Collision detected")
print("================================")

# ========== 5. GRAPH VISUALIZATION ==========

fig, ax = plt.subplots(figsize=(8, 8))

# Draw circular obstacles with legend label
for i, (cx, cy, radius) in enumerate(obstacles):

    circle = plt.Circle(
        (cx, cy),
        radius,
        color="salmon",
        alpha=0.55,
        label="Circular Obstacles" if i == 0 else None
    )

    ax.add_patch(circle)

# Draw optimized GWO route
ax.plot(
    path[:, 0],
    path[:, 1],
    "o-",
    color="royalblue",
    linewidth=2.5,
    markersize=6,
    label="GWO Route"
)

# Mark starting position
ax.scatter(
    *start,
    color="green",
    s=120,
    marker="o",
    label="Start",
    zorder=5
)

# Mark destination
ax.scatter(
    *goal,
    color="red",
    s=150,
    marker="*",
    label="Goal",
    zorder=5
)

# Graph settings
ax.set_xlim(0, width)
ax.set_ylim(0, height)
ax.set_xlabel("X Coordinate")
ax.set_ylabel("Y Coordinate")
ax.set_title(
    f"Robot Path Planning using GWO\n"
    f"Optimized Distance = {length:.2f} units"
)

ax.set_aspect("equal")
ax.grid(True, alpha=0.3)

# Display legend at top left
ax.legend(loc="upper left")

plt.tight_layout()

# Save graph in current working directory
plt.savefig("gwo_robot_path_output.png", dpi=180)

print("\nGraph saved as gwo_robot_path_output.png")

# Display graph
plt.show()
