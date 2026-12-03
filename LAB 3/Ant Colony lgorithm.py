import math
import random
import matplotlib.pyplot as plt


class AntColonyOptimizationTSP:

    def __init__(
        self,
        cities,
        num_ants=20,
        iterations=50,
        alpha=1.0,
        beta=2.5,
        rho=0.5,
        q=100.0,
    ):
        self.cities = cities
        self.num_cities = len(cities)
        self.num_ants = num_ants
        self.iterations = iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q = q

        self.distances = self._calculate_distance_matrix()

        self.eta = [
            [
                1.0 / self.distances[i][j] if i != j else 0.0
                for j in range(self.num_cities)
            ]
            for i in range(self.num_cities)
        ]

        initial_pheromone = 1.0 / (self.num_cities * 10)

        self.pheromone = [
            [initial_pheromone for _ in range(self.num_cities)]
            for _ in range(self.num_cities)
        ]

    def _calculate_distance_matrix(self):
        matrix = []

        for i in range(self.num_cities):
            row = []

            for j in range(self.num_cities):
                d = math.hypot(
                    self.cities[i][0] - self.cities[j][0],
                    self.cities[i][1] - self.cities[j][1],
                )
                row.append(d)

            matrix.append(row)

        return matrix

    def _route_distance(self, route):
        total_dist = 0.0

        for i in range(len(route)):
            u = route[i]
            v = route[(i + 1) % len(route)]
            total_dist += self.distances[u][v]

        return total_dist

    def _select_next_city(self, current_city, unvisited):
        probabilities = []

        for next_city in unvisited:
            tau = self.pheromone[current_city][next_city] ** self.alpha
            eta = self.eta[current_city][next_city] ** self.beta
            probabilities.append(tau * eta)

        total_prob = sum(probabilities)

        if total_prob == 0:
            return random.choice(unvisited)

        probabilities = [p / total_prob for p in probabilities]

        return random.choices(
            unvisited, weights=probabilities, k=1
        )[0]

    def _construct_ant_route(self):
        start_city = random.randint(0, self.num_cities - 1)

        route = [start_city]
        unvisited = set(range(self.num_cities)) - {start_city}
        current_city = start_city

        while unvisited:
            next_city = self._select_next_city(
                current_city, list(unvisited)
            )

            route.append(next_city)
            unvisited.remove(next_city)
            current_city = next_city

        return route

    def _update_pheromones(self, all_routes, all_distances):
        for i in range(self.num_cities):
            for j in range(self.num_cities):
                self.pheromone[i][j] *= 1.0 - self.rho

        for route, dist in zip(all_routes, all_distances):
            deposit = self.q / dist

            for k in range(len(route)):
                u = route[k]
                v = route[(k + 1) % len(route)]

                self.pheromone[u][v] += deposit
                self.pheromone[v][u] += deposit

    def solve(self):
        best_route = None
        best_distance = float("inf")

        for iteration in range(self.iterations):
            all_routes = []
            all_distances = []

            for _ in range(self.num_ants):
                route = self._construct_ant_route()
                dist = self._route_distance(route)

                all_routes.append(route)
                all_distances.append(dist)

                if dist < best_distance:
                    best_distance = dist
                    best_route = route[:]

            self._update_pheromones(
                all_routes, all_distances
            )

        return best_route, best_distance


# Define city coordinates
city_coordinates = [
    (0, 0),
    (2, 5),
    (5, 2),
    (6, 6),
    (8, 3),
    (1, 7),
    (4, 9),
    (7, 1),
]

# Run ACO algorithm
solver = AntColonyOptimizationTSP(
    cities=city_coordinates
)

best_route, min_distance = solver.solve()

# Close the route by returning to the starting city
complete_route = best_route + [best_route[0]]

# Get coordinates for plotting
path_coords = [
    city_coordinates[idx] for idx in complete_route
]

print("=== ACO TSP SOLVER RESULT ===")
print("City Index Path:", complete_route)
print("Coordinate Path:", path_coords)
print("Shortest Distance:", round(min_distance, 4))

# Plot the best route
x_values = [point[0] for point in path_coords]
y_values = [point[1] for point in path_coords]

plt.figure(figsize=(9, 6))

# Draw the route
plt.plot(
    x_values,
    y_values,
    "b-o",
    linewidth=2,
    markersize=7,
    label="Best Route"
)

# Label each city
for i, (x, y) in enumerate(city_coordinates):
    plt.annotate(
        f"City {i + 1}",
        (x, y),
        textcoords="offset points",
        xytext=(5, 7),
        fontsize=10
    )

# Highlight the starting city
start_x, start_y = city_coordinates[best_route[0]]

plt.scatter(
    start_x,
    start_y,
    color="red",
    s=150,
    zorder=5,
    label="Starting City"
)

plt.title("Ant Colony Optimization - TSP Best Route")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.axis("equal")
plt.tight_layout()

# Display the graph
plt.show()
