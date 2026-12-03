import math
import random
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx  # Added for graph network modeling and visualization


class UAVFormationPSO:

    def __init__(
        self,
        num_waypoints=5,
        num_particles=40,
        max_iter=100,
        start_pos=None,
        target_pos=None,
        seed=42,
    ):
        random.seed(seed)
        np.random.seed(seed)

        self.num_waypoints = num_waypoints
        self.num_particles = num_particles
        self.max_iter = max_iter

        self.start = start_pos if start_pos is not None else [0, 0, 10]
        self.target = target_pos if target_pos is not None else [100, 100, 50]

        self.offsets = [[-10, -10, 0], [-10, 10, 0]]
        self.obstacles = [[30, 30, 20, 15], [60, 70, 35, 18]]

        self.w, self.c1, self.c2 = 0.5, 1.5, 1.5
        self.b_min, self.b_max = [0, 0, 0], [120, 120, 80]

        self.particles = [
            [
                [random.uniform(self.b_min[d], self.b_max[d]) for d in range(3)]
                for _ in range(self.num_waypoints)
            ]
            for _ in range(self.num_particles)
        ]

        self.velocities = [
            [[0.0, 0.0, 0.0] for _ in range(self.num_waypoints)]
            for _ in range(self.num_particles)
        ]

        self.pbest_pos = [
            [pt[:] for pt in particle] for particle in self.particles
        ]
        self.pbest_scores = [float("inf")] * self.num_particles
        self.gbest_pos = None
        self.gbest_score = float("inf")

        # Store best cost at each iteration for the convergence graph
        self.convergence = []

    def _dist(self, p1, p2):
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

    def _path(self, wps):
        return [self.start] + wps + [self.target]

    def _obs_cost(self, path):
        cost = 0.0

        for i in range(len(path) - 1):
            p1, p2 = path[i], path[i + 1]

            for step in range(20):
                t = step / 19.0
                sample = [
                    p1[d] + t * (p2[d] - p1[d])
                    for d in range(3)
                ]

                for obs in self.obstacles:
                    center, radius = obs[:3], obs[3]
                    distance = self._dist(sample, center)

                    if distance < radius:
                        cost += (radius - distance) ** 2

        return cost * 50.0

    def cost(self, wps):
        path = self._path(wps)

        distance_cost = sum(
            self._dist(path[i], path[i + 1])
            for i in range(len(path) - 1)
        )

        obstacle_cost = self._obs_cost(path)

        formation_cost = sum(
            self._obs_cost([
                [pt[d] + offset[d] for d in range(3)]
                for pt in path
            ]) * 0.5
            for offset in self.offsets
        )

        return (
            distance_cost
            + 100.0 * obstacle_cost
            + 2.0 * formation_cost
        )

    def optimize(self):
        self.convergence = []

        for iteration in range(self.max_iter):

            for i in range(self.num_particles):
                current_cost = self.cost(self.particles[i])

                if current_cost < self.pbest_scores[i]:
                    self.pbest_scores[i] = current_cost
                    self.pbest_pos[i] = [
                        pt[:] for pt in self.particles[i]
                    ]

                if current_cost < self.gbest_score:
                    self.gbest_score = current_cost
                    self.gbest_pos = [
                        pt[:] for pt in self.particles[i]
                    ]

            self.convergence.append(self.gbest_score)

            for i in range(self.num_particles):
                for w in range(self.num_waypoints):
                    for d in range(3):
                        r1, r2 = random.random(), random.random()

                        cognitive = (
                            self.c1 * r1
                            * (
                                self.pbest_pos[i][w][d]
                                - self.particles[i][w][d]
                            )
                        )

                        social = (
                            self.c2 * r2
                            * (
                                self.gbest_pos[w][d]
                                - self.particles[i][w][d]
                            )
                        )

                        self.velocities[i][w][d] = (
                            self.w * self.velocities[i][w][d]
                            + cognitive
                            + social
                        )

                        value = (
                            self.particles[i][w][d]
                            + self.velocities[i][w][d]
                        )

                        self.particles[i][w][d] = max(
                            self.b_min[d],
                            min(self.b_max[d], value)
                        )

            if (iteration + 1) % 10 == 0:
                print(
                    f"Iteration {iteration + 1}/{self.max_iter} | "
                    f"Best cost: {self.gbest_score:.2f}"
                )

        return self._path(self.gbest_pos), self.gbest_score

    def plot_results(self, path, cost):
        path = np.array(path)

        # -----------------------------------------
        # Figure 1: 3D UAV trajectory and obstacles
        # -----------------------------------------
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection="3d")

        ax.plot(
            path[:, 0], path[:, 1], path[:, 2],
            "b-o", linewidth=2.5, markersize=5,
            label="Optimized UAV path"
        )

        ax.scatter(*self.start, color="green", s=100,
                   marker="^", label="Start")
        ax.scatter(*self.target, color="red", s=120,
                   marker="*", label="Target")

        if len(path) > 2:
            ax.scatter(
                path[1:-1, 0],
                path[1:-1, 1],
                path[1:-1, 2],
                color="blue", s=35, label="Waypoints"
            )

        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 20)

        for index, obs in enumerate(self.obstacles):
            cx, cy, cz, radius = obs

            x = cx + radius * np.outer(np.cos(u), np.sin(v))
            y = cy + radius * np.outer(np.sin(u), np.sin(v))
            z = cz + radius * np.outer(np.ones_like(u), np.cos(v))

            ax.plot_surface(
                x, y, z,
                color="red", alpha=0.25,
                linewidth=0
            )

            ax.text(cx, cy, cz + radius + 2,
                    f"Obstacle {index + 1}", color="darkred")

        colors = ["orange", "purple"]

        for index, offset in enumerate(self.offsets):
            shifted = path + np.array(offset)

            ax.plot(
                shifted[:, 0],
                shifted[:, 1],
                shifted[:, 2],
                "--",
                color=colors[index],
                linewidth=1.8,
                label=f"Formation UAV {index + 1}"
            )

        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_zlabel("Z Position")
        ax.set_title(
            f"3D UAV Formation Path Planning\n"
            f"Optimized Cost = {cost:.2f}"
        )

        ax.set_xlim(self.b_min[0], self.b_max[0])
        ax.set_ylim(self.b_min[1], self.b_max[1])
        ax.set_zlim(self.b_min[2], self.b_max[2])

        ax.legend(loc="upper left")
        plt.tight_layout()
        plt.show()

        # -----------------------------------------
        # Figure 2: PSO convergence graph
        # -----------------------------------------
        plt.figure(figsize=(10, 5))

        plt.plot(
            range(1, len(self.convergence) + 1),
            self.convergence,
            color="darkblue",
            linewidth=2
        )

        plt.xlabel("Iteration")
        plt.ylabel("Global Best Cost")
        plt.title("PSO Convergence Curve")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()

        # -----------------------------------------
        # Figure 3: Waypoint coordinates
        # -----------------------------------------
        waypoint_numbers = np.arange(len(path))

        plt.figure(figsize=(10, 5))
        plt.plot(waypoint_numbers, path[:, 0],
                 "o-", label="X coordinate")
        plt.plot(waypoint_numbers, path[:, 1],
                 "s-", label="Y coordinate")
        plt.plot(waypoint_numbers, path[:, 2],
                 "^-", label="Z coordinate")

        plt.xlabel("Path Point Index")
        plt.ylabel("Position")
        plt.title("Optimized Waypoint Coordinates")
        plt.xticks(waypoint_numbers)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.show()

        # -----------------------------------------
        # Figure 4: Waypoint Network Topology Graph (NetworkX)
        # -----------------------------------------
        G = nx.DiGraph()

        # Add nodes and edges with segment distances as weights
        for i in range(len(path)):
            node_label = "Start" if i == 0 else ("Target" if i == len(path) - 1 else f"WP {i}")
            G.add_node(node_label, pos=path[i])

        for i in range(len(path) - 1):
            u_label = "Start" if i == 0 else ("Target" if i == len(path) - 1 else f"WP {i}")
            v_label = "Start" if i + 1 == 0 else ("Target" if i + 1 == len(path) - 1 else f"WP {i + 1}")
            # Fix naming conventions for intermediate nodes
            u_name = "Start" if i == 0 else (f"Target" if i == len(path) - 1 else f"WP {i}")
            v_name = "Start" if i + 1 == 0 else (f"Target" if i + 1 == len(path) - 1 else f"WP {i + 1}")
            
            dist = self._dist(path[i], path[i+1])
            G.add_edge(u_name, v_name, weight=round(dist, 2))

        plt.figure(figsize=(10, 6))
        # Use spring layout or positional layout based on 2_D projection (X, Y)
        pos = {node: (data["pos"][0], data["pos"][1]) for node, data in G.nodes(data=True)}
        
        nx.draw_networkx_nodes(G, pos, node_size=700, node_color="skyblue", edgecolors="black")
        nx.draw_networkx_edges(G, pos, width=2, arrowstyle="->", arrowsize=15, edge_color="gray")
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold")
        
        edge_labels = nx.get_edge_attributes(G, "weight")
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)

        plt.title("UAV Waypoint Network Topology Graph (Top-down View)")
        plt.xlabel("X Position")
        plt.ylabel("Y Position")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    pso = UAVFormationPSO(
        num_waypoints=5,
        num_particles=40,
        max_iter=100
    )

    path, cost = pso.optimize()

    print(f"\nOptimal Cost: {cost:.2f}")
    print("Waypoints:")

    for point in path:
        print([round(coord, 2) for coord in point])

    pso.plot_results(path, cost)