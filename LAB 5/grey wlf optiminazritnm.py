import numpy as np
import random
import matplotlib.pyplot as plt

# ==========================================
# 1. CLOUD AND FOG RESOURCE CONFIGURATION
# ==========================================

resources = [
    {"name": "Fog_1", "speed": 500, "power": 50, "bandwidth": 20},
    {"name": "Fog_2", "speed": 700, "power": 60, "bandwidth": 25},
    {"name": "Cloud_1", "speed": 1500, "power": 150, "bandwidth": 100},
    {"name": "Cloud_2", "speed": 2000, "power": 200, "bandwidth": 150}
]

# Tasks in Million Instructions (MI)
tasks = [1000, 2000, 1500, 3000, 2500,
         1200, 1800, 3500, 2200, 1600]

num_tasks = len(tasks)
num_resources = len(resources)

# ==========================================
# 2. GWO PARAMETERS
# ==========================================

num_wolves = 20
max_iterations = 100

# ==========================================
# 3. FITNESS FUNCTION
# ==========================================

def fitness(wolf):

    assignments = np.clip(
        np.round(wolf).astype(int),
        0, num_resources - 1
    )

    resource_time = [0.0] * num_resources
    total_energy = 0.0

    for i, resource_id in enumerate(assignments):

        resource = resources[resource_id]

        execution_time = tasks[i] / resource["speed"]
        transmission_time = 10 / resource["bandwidth"]

        finish_time = (
            resource_time[resource_id]
            + execution_time
            + transmission_time
        )

        resource_time[resource_id] = finish_time

        total_energy += (
            resource["power"] * execution_time
        )

    makespan = max(resource_time)

    normalized_time = makespan / 20
    normalized_energy = total_energy / 1000

    return 0.5 * normalized_time + 0.5 * normalized_energy


# ==========================================
# 4. INITIALIZE WOLF POPULATION
# ==========================================

wolves = np.random.uniform(
    0, num_resources - 1,
    (num_wolves, num_tasks)
)

convergence_curve = []

# ==========================================
# 5. GREY WOLF OPTIMIZATION
# ==========================================

for iteration in range(max_iterations):

    fitness_values = [fitness(w) for w in wolves]

    sorted_indices = np.argsort(fitness_values)

    alpha = wolves[sorted_indices[0]].copy()
    beta = wolves[sorted_indices[1]].copy()
    delta = wolves[sorted_indices[2]].copy()

    best_fitness = fitness(alpha)
    convergence_curve.append(best_fitness)

    a = 2 - 2 * iteration / max_iterations

    new_wolves = wolves.copy()

    for i in range(num_wolves):

        new_position = []

        for j in range(num_tasks):

            # Alpha wolf
            r1, r2 = random.random(), random.random()
            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            D_alpha = abs(
                C1 * alpha[j] - wolves[i][j]
            )

            X1 = alpha[j] - A1 * D_alpha

            # Beta wolf
            r1, r2 = random.random(), random.random()
            A2 = 2 * a * r1 - a
            C2 = 2 * r2

            D_beta = abs(
                C2 * beta[j] - wolves[i][j]
            )

            X2 = beta[j] - A2 * D_beta

            # Delta wolf
            r1, r2 = random.random(), random.random()
            A3 = 2 * a * r1 - a
            C3 = 2 * r2

            D_delta = abs(
                C3 * delta[j] - wolves[i][j]
            )

            X3 = delta[j] - A3 * D_delta

            position = (X1 + X2 + X3) / 3

            new_position.append(position)

        new_wolves[i] = np.clip(
            new_position, 0, num_resources - 1
        )

    wolves = new_wolves

# ==========================================
# 6. FIND BEST SCHEDULING SOLUTION
# ==========================================

fitness_values = [fitness(w) for w in wolves]

best_index = np.argmin(fitness_values)
best_wolf = wolves[best_index]

best_assignment = np.clip(
    np.round(best_wolf).astype(int),
    0, num_resources - 1
)

# ==========================================
# 7. CALCULATE FINAL PERFORMANCE
# ==========================================

total_execution = 0
total_energy = 0

resource_time = [0.0] * num_resources
energy_values = [0.0] * num_resources
execution_times = []

print("\n======================================")
print(" MGWO CLOUD-FOG TASK SCHEDULING")
print("======================================")

for i, resource_id in enumerate(best_assignment):

    resource = resources[resource_id]

    execution = tasks[i] / resource["speed"]
    transmission = 10 / resource["bandwidth"]

    resource_time[resource_id] += (
        execution + transmission
    )

    energy = resource["power"] * execution

    total_execution += execution
    total_energy += energy

    energy_values[resource_id] += energy
    execution_times.append(execution)

    print(
        f"Task {i+1} | {tasks[i]} MI | "
        f"{resource['name']} | "
        f"Execution Time: {execution:.2f} sec"
    )

makespan = max(resource_time)

print("\n========== FINAL RESULTS ==========")
print("Total Execution Time:",
      round(total_execution, 2), "seconds")

print("Makespan:",
      round(makespan, 2), "seconds")

print("Total Energy Consumption:",
      round(total_energy, 2), "Joules")

print("Best Fitness:",
      round(fitness(best_wolf), 4))

# ==========================================
# 8. GRAPH 1 - TASK ALLOCATION
# ==========================================

resource_names = [
    r["name"] for r in resources
]

task_counts = [
    sum(best_assignment == i)
    for i in range(num_resources)
]

plt.figure(figsize=(8, 5))
plt.bar(resource_names, task_counts)

plt.title("Task Allocation in Cloud-Fog Computing")
plt.xlabel("Computing Resources")
plt.ylabel("Number of Tasks")

plt.grid(axis='y')
plt.tight_layout()
plt.show()

# ==========================================
# 9. GRAPH 2 - CONVERGENCE CURVE
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, max_iterations + 1),
    convergence_curve,
    marker='o',
    markersize=3
)

plt.title("GWO Convergence Curve")
plt.xlabel("Iterations")
plt.ylabel("Best Fitness Value")

plt.grid()
plt.tight_layout()
plt.show()

# ==========================================
# 10. GRAPH 3 - EXECUTION TIME
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, num_tasks + 1),
    execution_times,
    marker='o'
)

plt.title("Task Execution Time")
plt.xlabel("Task Number")
plt.ylabel("Execution Time (Seconds)")

plt.grid()
plt.tight_layout()
plt.show()

# ==========================================
# 11. GRAPH 4 - ENERGY CONSUMPTION
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(resource_names, energy_values)

plt.title("Energy Consumption of Resources")
plt.xlabel("Cloud-Fog Resources")
plt.ylabel("Energy (Joules)")

plt.grid(axis='y')
plt.tight_layout()
plt.show()

print("\nAll graphs generated successfully!")