
import random
import numpy as np
import matplotlib.pyplot as plt
import time

# Optimization problem:
# Minimize f(x) = (x - 3)^2 + 1
# Search domain: -10 to 10

FUNCTIONS = ["+", "-", "*", "/"]
TERMINALS = ["-5", "-3", "-1", "0", "1", "2", "3", "5"]

HEAD = 8
TAIL = HEAD + 1
CHROMOSOME_LENGTH = HEAD + TAIL

def generate_chromosome():
    return [
        random.choice(FUNCTIONS + TERMINALS) if i < HEAD
        else random.choice(TERMINALS)
        for i in range(CHROMOSOME_LENGTH)
    ]

# Decode chromosome and evaluate its expression
def evaluate_gene(gene, index=0):
    token = gene[index]

    if token in FUNCTIONS:
        a, index = evaluate_gene(gene, index + 1)
        b, index = evaluate_gene(gene, index)

        if token == "+":
            return a + b, index
        elif token == "-":
            return a - b, index
        elif token == "*":
            return a * b, index
        else:
            return (a / b if abs(b) > 0.001 else a), index

    return float(token), index + 1

def get_fitness(chromosome):
    try:
        x, _ = evaluate_gene(chromosome)
        x = np.clip(x, -10, 10)
        return (x - 3) ** 2 + 1
    except:
        return 100000

def mutate(chromosome, mutation_rate):
    child = chromosome.copy()

    for i in range(len(child)):
        if random.random() < mutation_rate:
            if i < HEAD:
                child[i] = random.choice(FUNCTIONS + TERMINALS)
            else:
                child[i] = random.choice(TERMINALS)

    return child

def crossover(parent1, parent2):
    point = random.randint(1, CHROMOSOME_LENGTH - 1)
    return (
        parent1[:point] + parent2[point:],
        parent2[:point] + parent1[point:]
    )

def run_gep(population_size, mutation_rate,
            crossover_rate=0.7, generations=80):

    population = [
        generate_chromosome()
        for _ in range(population_size)
    ]

    history = []

    for generation in range(generations):
        population.sort(key=get_fitness)

        best = population[0].copy()
        history.append(get_fitness(best))

        # Keep the best solution (elitism)
        new_population = [best]

        while len(new_population) < population_size:

            # Tournament selection
            p1 = min(random.sample(population, 3),
                     key=get_fitness)
            p2 = min(random.sample(population, 3),
                     key=get_fitness)

            c1, c2 = p1.copy(), p2.copy()

            if random.random() < crossover_rate:
                c1, c2 = crossover(p1, p2)

            c1 = mutate(c1, mutation_rate)
            c2 = mutate(c2, mutation_rate)

            new_population.append(c1)

            if len(new_population) < population_size:
                new_population.append(c2)

        population = new_population

    best = min(population, key=get_fitness)
    best_x, _ = evaluate_gene(best)
    best_x = np.clip(best_x, -10, 10)

    return best_x, get_fitness(best), history


# Parameter analysis
population_sizes = [30, 60, 100]
mutation_rates = [0.01, 0.05, 0.10]

results = []
plt.figure(figsize=(10, 6))

for pop_size in population_sizes:
    for mutation in mutation_rates:

        start = time.time()

        best_x, best_fitness, history = run_gep(
            pop_size, mutation
        )

        execution_time = time.time() - start

        label = f"Pop={pop_size}, Mutation={mutation}"

        results.append((label, best_fitness))

        plt.plot(history, label=label)

        print("\n", label)
        print("Best solution:", round(best_x, 4))
        print("Best fitness:", round(best_fitness, 6))
        print("Execution time:", round(execution_time, 4), "seconds")


# Graph 1: Convergence analysis
plt.title("GEP Convergence Graph")
plt.xlabel("Generations")
plt.ylabel("Fitness Value")
plt.legend(fontsize=8)
plt.grid()
plt.tight_layout()
plt.show()


# Graph 2: Parameter comparison
labels = [r[0] for r in results]
fitness_values = [r[1] for r in results]

plt.figure(figsize=(11, 5))
plt.bar(labels, fitness_values)
plt.title("Effect of Parameters on GEP Optimization")
plt.xlabel("Parameter Combinations")
plt.ylabel("Best Fitness")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y")
plt.tight_layout()
plt.show()
