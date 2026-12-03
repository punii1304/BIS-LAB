import random
import math
import matplotlib.pyplot as plt

cities = [(0, 0), (2, 6), (5, 3), (7, 8), (8, 2)]
n = len(cities)

def distance(a, b):
    x1, y1 = cities[a]
    x2, y2 = cities[b]
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def route_distance(route):
    return sum(
        distance(route[i], route[(i + 1) % n])
        for i in range(n)
    )

def fitness(route):
    return 1 / route_distance(route)

def crossover(p1, p2):
    a, b = sorted(random.sample(range(n), 2))
    child = p1[a:b]
    child += [c for c in p2 if c not in child]
    return child

def mutate(route):
    a, b = random.sample(range(n), 2)
    route[a], route[b] = route[b], route[a]
    return route

POPULATION_SIZE = 20
GENERATIONS = 100
MUTATION_RATE = 0.2

population = [
    random.sample(range(n), n)
    for _ in range(POPULATION_SIZE)
]

for generation in range(GENERATIONS):
    population.sort(key=fitness, reverse=True)

    new_population = [route[:] for route in population[:2]]

    while len(new_population) < POPULATION_SIZE:
        p1, p2 = random.choices(population[:10], k=2)
        child = crossover(p1, p2)

        if random.random() < MUTATION_RATE:
            child = mutate(child)

        new_population.append(child)

    population = new_population

best_route = min(population, key=route_distance)
shortest_distance = route_distance(best_route)

print("Best Route:",
      [c + 1 for c in best_route] + [best_route[0] + 1])

print("Shortest Distance:", round(shortest_distance, 2))
print("Fitness Value:", round(fitness(best_route), 4))

# Draw the best route
route = best_route + [best_route[0]]

x = [cities[i][0] for i in route]
y = [cities[i][1] for i in route]

plt.figure(figsize=(8, 6))

plt.plot(x, y, 'b-o', linewidth=2, markersize=7,
         label="Best Route")

# Label each city
for i, (cx, cy) in enumerate(cities):
    plt.annotate(
        f"City {i + 1}",
        (cx, cy),
        xytext=(5, 5),
        textcoords="offset points"
    )

# Highlight the starting city
sx, sy = cities[best_route[0]]
plt.scatter(sx, sy, color="red", s=150,
            label="Starting City", zorder=5)

plt.title("Genetic Algorithm - Travelling Salesman Problem")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.axis("equal")
plt.tight_layout()

plt.show()