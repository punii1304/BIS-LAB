
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import time

# ============================================
# 1. DEFINE THE OPTIMIZATION PROBLEM
# ============================================

np.random.seed(42)

n = 30

G = nx.erdos_renyi_graph(n, 0.3, seed=42)

for u, v in G.edges():
    G[u][v]["weight"] = np.random.uniform(1, 10)

edges = np.array(list(G.edges()), dtype=int)

weights = np.array([
    G[u][v]["weight"] for u, v in edges
])

# ============================================
# 2. INITIALIZE PARAMETERS
# ============================================

rows = 10
cols = 10
num_cells = rows * cols

iterations = 500
mutation_rate = 0.05

# ============================================
# 3. INITIALIZE CELL POPULATION
# ============================================

cells = np.random.choice(
    [-1, 1],
    size=(rows, cols, n)
)

# ============================================
# 4. FITNESS EVALUATION
# ============================================

def fitness(solution):

    different = (
        solution[..., edges[:, 0]]
        != solution[..., edges[:, 1]]
    )

    return np.sum(
        different * weights,
        axis=-1
    )

# ============================================
# 5. DEFINE MOORE NEIGHBORHOOD
# ============================================

def get_neighbors(r, c):

    neighbors = []

    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:

            if dr == 0 and dc == 0:
                continue

            nr = r + dr
            nc = c + dc

            if 0 <= nr < rows and 0 <= nc < cols:
                neighbors.append((nr, nc))

    return neighbors


# Precompute neighborhood structure
neighborhoods = [
    [get_neighbors(r, c) for c in range(cols)]
    for r in range(rows)
]

# ============================================
# 6. PARALLEL CELLULAR OPTIMIZATION
# ============================================

best_solution = None
best_fitness = -1

convergence = []
average_fitness_history = []
best_fitness_history = []

start_time = time.perf_counter()

for iteration in range(iterations):

    # Evaluate population fitness
    scores = fitness(cells)

    # Record fitness statistics
    average_fitness_history.append(np.mean(scores))
    best_fitness_history.append(np.max(scores))

    # Find global best cell
    index = np.unravel_index(
        np.argmax(scores), scores.shape
    )

    if scores[index] > best_fitness:

        best_fitness = scores[index]
        best_solution = cells[index].copy()

    convergence.append(best_fitness)

    # Create next generation
    new_cells = np.empty_like(cells)

    # Update cells using old population
    for r in range(rows):
        for c in range(cols):

            candidates = [(r, c)] + neighborhoods[r][c]

            best_neighbor = max(
                candidates,
                key=lambda pos: scores[pos]
            )

            # Copy best neighboring solution
            new_solution = cells[best_neighbor].copy()

            # Random mutation
            mutation = (
                np.random.random(n) < mutation_rate
            )

            new_solution[mutation] *= -1

            new_cells[r, c] = new_solution

    # Preserve global best solution
    new_cells[0, 0] = best_solution.copy()

    # Synchronous population replacement
    cells = new_cells

# Evaluate final population
scores = fitness(cells)

index = np.unravel_index(
    np.argmax(scores), scores.shape
)

if scores[index] > best_fitness:

    best_fitness = scores[index]
    best_solution = cells[index].copy()

end_time = time.perf_counter()

total_time = end_time - start_time

# ============================================
# 7. DISPLAY OPTIMIZATION RESULTS
# ============================================

print("\nPARALLEL CELLULAR OPTIMIZATION RESULTS")
print("--------------------------------------")

print("Grid Size:", rows, "x", cols)
print("Total Cells:", num_cells)
print("Neighborhood: Moore (8 neighbors)")
print("Iterations:", iterations)
print("Best Fitness:", best_fitness)
print("Execution Time:", round(total_time, 4), "seconds")
print("Best Solution:", best_solution)

# ============================================
# GRAPH 1: CONVERGENCE GRAPH
# ============================================

plt.figure(figsize=(9, 5))

plt.plot(
    convergence,
    color="blue",
    linewidth=2
)

plt.xlabel("Iterations")
plt.ylabel("Best Fitness")
plt.title("Parallel Cellular Algorithm - Convergence")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================
# GRAPH 2: OPTIMIZED MAX-CUT NETWORK
# ============================================

pos = nx.spring_layout(G, seed=42)

node_colors = [
    "tomato" if best_solution[i] == 1
    else "skyblue"
    for i in range(n)
]

cut_edges = [
    (u, v) for u, v in G.edges()
    if best_solution[u] != best_solution[v]
]

uncut_edges = [
    (u, v) for u, v in G.edges()
    if best_solution[u] == best_solution[v]
]

plt.figure(figsize=(10, 8))

nx.draw_networkx_nodes(
    G, pos,
    node_color=node_colors,
    node_size=450
)

nx.draw_networkx_edges(
    G, pos,
    edgelist=cut_edges,
    edge_color="green",
    width=2
)

nx.draw_networkx_edges(
    G, pos,
    edgelist=uncut_edges,
    edge_color="lightgray",
    width=1
)

nx.draw_networkx_labels(
    G, pos,
    font_size=8
)

plt.title("Optimized Max-Cut Network")
plt.axis("off")
plt.tight_layout()
plt.show()

# ============================================
# GRAPH 3: FITNESS DISTRIBUTION
# ============================================

final_scores = fitness(cells).flatten()

plt.figure(figsize=(8, 5))

plt.hist(
    final_scores,
    bins=15,
    color="purple",
    edgecolor="black"
)

plt.xlabel("Fitness Value")
plt.ylabel("Number of Cells")
plt.title("Fitness Distribution of Cellular Population")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================
# GRAPH 4: POPULATION FITNESS ANALYSIS
# ============================================

plt.figure(figsize=(9, 5))

plt.plot(
    average_fitness_history,
    label="Average Fitness",
    color="orange"
)

plt.plot(
    best_fitness_history,
    label="Best Fitness",
    color="green"
)

plt.xlabel("Iterations")
plt.ylabel("Fitness Value")
plt.title("Cell Population Fitness Analysis")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================
# GRAPH 5: SCALABILITY ANALYSIS
# ============================================

grid_sizes = [5, 10, 15, 20, 25]
execution_times = []

for size in grid_sizes:

    test_cells = np.random.choice(
        [-1, 1],
        size=(size, size, n)
    )

    # Warm-up
    fitness(test_cells)

    start = time.perf_counter()

    for _ in range(20):
        test_scores = fitness(test_cells)

    end = time.perf_counter()

    execution_times.append(end - start)

plt.figure(figsize=(8, 5))

plt.plot(
    [s * s for s in grid_sizes],
    execution_times,
    marker="o",
    color="red",
    linewidth=2
)

plt.xlabel("Number of Cells")
plt.ylabel("Execution Time (seconds)")
plt.title("Scalability Analysis of Cellular Algorithm")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("\nAll 5 graphs generated successfully!")
