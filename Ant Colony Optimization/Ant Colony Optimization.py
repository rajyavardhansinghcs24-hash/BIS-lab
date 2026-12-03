
import random
import math
import networkx as nx
import matplotlib.pyplot as plt


# ---------- INPUT VALIDATION ----------

def get_int(message, minimum=None, maximum=None):
    while True:
        try:
            value = int(input(message))

            if minimum is not None and value < minimum:
                print("Value is too small. Try again.")
            elif maximum is not None and value > maximum:
                print("Value is too large. Try again.")
            else:
                return value

        except ValueError:
            print("Please enter a valid integer.")


def get_float(message, minimum=None, maximum=None,
              positive=False):
    while True:
        try:
            value = float(input(message))

            if not math.isfinite(value):
                print("Enter a finite number.")
            elif positive and value <= 0:
                print("Cost must be greater than zero.")
            elif minimum is not None and value < minimum:
                print("Value is too small.")
            elif maximum is not None and value > maximum:
                print("Value is too large.")
            else:
                return value

        except ValueError:
            print("Please enter a valid number.")


# ---------- ADD CONNECTION ----------

def add_connection(graph, number):
    print(f"\nConnection {number}")

    n = len(graph)

    while True:
        u = get_int("Enter Router 1: ", 1, n)
        v = get_int("Enter Router 2: ", 1, n)

        if u == v:
            print("A router cannot connect to itself.")
        elif v in graph[u]:
            print("Connection already exists.")
        else:
            break

    cost = get_float(
        "Enter Connection Cost: ",
        positive=True
    )

    graph[u][v] = cost
    graph[v][u] = cost


# ---------- CREATE NETWORK ----------

def create_graph(graph):
    G = nx.Graph()
    G.add_nodes_from(graph)

    for u in graph:
        for v, cost in graph[u].items():
            G.add_edge(u, v, weight=cost)

    return G


# ---------- ANT COLONY OPTIMIZATION ----------

def aco(graph, source, destination, ants,
        iterations, alpha, beta, rho):

    if source == destination:
        return [source], 0.0

    # Initialize artificial pheromones
    pheromone = {
        (u, v): 1.0
        for u in graph
        for v in graph[u]
    }

    best_path = None
    best_cost = float("inf")

    for iteration in range(iterations):
        successful_paths = []

        for ant in range(ants):
            current = source
            path = [source]
            cost = 0.0

            # Construct a route
            while current != destination:

                neighbors = [
                    v for v in graph[current]
                    if v not in path
                ]

                if not neighbors:
                    break

                # Calculate ACO selection weights
                # Logarithms improve numerical stability.
                log_weights = [
                    alpha * math.log(
                        max(pheromone[(current, v)], 1e-12)
                    )
                    - beta * math.log(graph[current][v])
                    for v in neighbors
                ]

                highest = max(log_weights)

                weights = [
                    math.exp(w - highest)
                    for w in log_weights
                ]

                # Select the next router
                next_node = random.choices(
                    neighbors,
                    weights=weights,
                    k=1
                )[0]

                cost += graph[current][next_node]
                path.append(next_node)
                current = next_node

            # Record successful routes
            if current == destination:
                successful_paths.append((path, cost))

                if cost < best_cost:
                    best_cost = cost
                    best_path = path.copy()

        # Evaporate pheromones
        for edge in pheromone:
            pheromone[edge] = max(
                (1 - rho) * pheromone[edge],
                1e-12
            )

        # Reinforce successful routes
        for path, cost in successful_paths:
            deposit = 1 / cost

            for u, v in zip(path, path[1:]):
                pheromone[(u, v)] += deposit
                pheromone[(v, u)] += deposit

    return best_path, best_cost


# ---------- GRAPHICAL VISUALIZATION ----------

def draw_network(graph, best_path, best_cost,
                 source, destination):

    G = create_graph(graph)

    # Clean layout for the 6-router example
    if set(G.nodes()) == set(range(1, 7)):
        pos = {
            1: (0, 1),
            2: (1, 2),
            3: (1, 0),
            4: (2, 2),
            5: (2, 0),
            6: (3, 1)
        }
    else:
        pos = nx.spring_layout(G, seed=42)

    # Identify the best-route edges
    best_edges = set()

    if best_path:
        for u, v in zip(best_path, best_path[1:]):
            best_edges.add(frozenset((u, v)))

    # Router colors
    node_colors = [
        "lightgreen" if best_path and node in best_path
        else "skyblue"
        for node in G.nodes()
    ]

    # Connection colors
    edge_colors = [
        "red" if frozenset((u, v)) in best_edges
        else "gray"
        for u, v in G.edges()
    ]

    # Connection widths
    edge_widths = [
        4 if frozenset((u, v)) in best_edges
        else 1.5
        for u, v in G.edges()
    ]

    # Create figure and axes
    fig, ax = plt.subplots(figsize=(11, 7))

    # Draw the network
    nx.draw(
        G,
        pos,
        ax=ax,
        with_labels=True,
        node_color=node_colors,
        edge_color=edge_colors,
        width=edge_widths,
        node_size=1400,
        font_size=13,
        font_weight="bold"
    )

    # Draw connection costs
    labels = nx.get_edge_attributes(G, "weight")

    labels = {
        edge: f"{value:g}"
        for edge, value in labels.items()
    }

    nx.draw_networkx_edge_labels(
        G,
        pos,
        ax=ax,
        edge_labels=labels,
        font_size=10,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.9
        }
    )

    # Add source and destination labels
    for node, label in [
        (source, "SOURCE"),
        (destination, "DESTINATION")
    ]:
        x, y = pos[node]

        ax.annotate(
            label,
            xy=(x, y),
            xytext=(0, -29),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="black"
        )

    # Graph title
    if best_path is not None:
        route = " -> ".join(map(str, best_path))

        ax.set_title(
            f"ANT COLONY OPTIMIZATION - NETWORK ROUTING\n"
            f"Best Route: {route}  |  Total Cost: {best_cost:g}",
            fontsize=14,
            fontweight="bold",
            pad=25
        )
    else:
        ax.set_title(
            "ACO Network Routing - No Route Discovered",
            fontsize=14,
            pad=25
        )

    ax.set_axis_off()

    # Save without tight_layout warning
    fig.savefig(
        "aco_network_route.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.3
    )

    print("\nGraph saved as: aco_network_route.png")

    # Display the graph
    plt.show()
    plt.close(fig)


# ---------- MAIN PROGRAM ----------

def main():

    random.seed(42)

    print("\n===== ACO NETWORK ROUTING =====")

    n = get_int(
        "\nEnter number of routers: ", 1
    )

    graph = {
        i: {} for i in range(1, n + 1)
    }

    max_connections = n * (n - 1) // 2

    m = get_int(
        "Enter number of connections: ",
        0,
        max_connections
    )

    # Enter network connections
    for i in range(m):
        add_connection(graph, i + 1)

    # Source and destination
    source = get_int(
        "\nEnter Source Router: ", 1, n
    )

    destination = get_int(
        "Enter Destination Router: ", 1, n
    )

    # Check network connectivity
    while not nx.has_path(
        create_graph(graph), source, destination
    ):

        print("\nWARNING: Network is disconnected!")
        print("No path exists between",
              source, "and", destination)

        print("Please add a missing connection.")

        current_connections = sum(
            len(v) for v in graph.values()
        ) // 2

        if current_connections >= max_connections:
            print("No more connections can be added.")
            return

        add_connection(
            graph, current_connections + 1
        )

    print("\nNetwork connection verified!")

    # Enter ACO parameters
    ants = get_int(
        "\nEnter Number of Ants: ", 1
    )

    iterations = get_int(
        "Enter Number of Iterations: ", 1
    )

    alpha = get_float(
        "Enter Alpha: ", minimum=0
    )

    beta = get_float(
        "Enter Beta: ", minimum=0
    )

    rho = get_float(
        "Enter Rho (0 to 1): ",
        minimum=0,
        maximum=1
    )

    # Run ACO
    path, cost = aco(
        graph,
        source,
        destination,
        ants,
        iterations,
        alpha,
        beta,
        rho
    )

    # Display result
    print("\n----- ACO NETWORK ROUTING RESULT -----")

    if path is not None:
        print(
            "Best Route:",
            " -> ".join(map(str, path))
        )

        print("Minimum Cost Found:", cost)

    else:
        print("No route discovered by ACO.")
        print("Try increasing ants and iterations.")

    # Generate graphical output
    draw_network(
        graph, path, cost, source, destination
    )


if __name__ == "__main__":
    main()
