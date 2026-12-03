
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import levy_stable
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load dataset
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Initialize Cuckoo Search parameters
n_nests = 15
iterations = 30
pa = 0.25
n_features = X.shape[1]
rng = np.random.default_rng(42)

nests = rng.integers(0, 2, (n_nests, n_features))
nests[:, 0] = 1

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)

# 3. Fitness function
def fitness(mask):
    if mask.sum() == 0:
        return 0.0

    scores = cross_val_score(
        model,
        X_train[:, mask.astype(bool)],
        y_train,
        cv=5,
        scoring="accuracy"
    )

    return scores.mean() - 0.01 * mask.mean()

# 4. Evaluate initial nests
scores = np.array([fitness(nest) for nest in nests])
best_idx = np.argmax(scores)
best_nest = nests[best_idx].copy()
best_score = scores[best_idx]
fitness_history = [best_score]

# 5. Cuckoo Search iterations
for iteration in range(iterations):

    for i in range(n_nests):
        step = levy_stable.rvs(
            1.5, 0, size=n_features, random_state=rng
        )

        candidate = nests[i] + 0.05 * step * (
            nests[i] - best_nest + 0.1
        )

        probabilities = 1 / (
            1 + np.exp(-np.clip(candidate, -20, 20))
        )

        new_nest = (
            rng.random(n_features) < probabilities
        ).astype(int)

        if new_nest.sum() == 0:
            new_nest[rng.integers(n_features)] = 1

        new_score = fitness(new_nest)

        if new_score > scores[i]:
            nests[i] = new_nest
            scores[i] = new_score

    # Abandon worst nests
    n_abandon = max(1, int(pa * n_nests))
    worst = np.argsort(scores)[:n_abandon]

    nests[worst] = rng.integers(
        0, 2, size=(n_abandon, n_features)
    )
    scores[worst] = [
        fitness(nest) for nest in nests[worst]
    ]

    # Update best solution
    idx = np.argmax(scores)

    if scores[idx] > best_score:
        best_score = scores[idx]
        best_nest = nests[idx].copy()

    fitness_history.append(best_score)
    print(
        f"Iteration {iteration + 1}: "
        f"Best Fitness = {best_score:.4f}"
    )

# 6. Final classification
selected = best_nest.astype(bool)

model.fit(X_train[:, selected], y_train)
predictions = model.predict(X_test[:, selected])
accuracy = accuracy_score(y_test, predictions)

print("\nSelected Features:")
print(feature_names[selected])
print("Number of selected features:", selected.sum())
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# 7. Graph 1: Fitness convergence
plt.figure(figsize=(8, 5))
plt.plot(range(iterations + 1), fitness_history,
         color="blue", marker="o", markersize=3)
plt.title("Cuckoo Search Fitness Convergence")
plt.xlabel("Iteration")
plt.ylabel("Best Fitness")
plt.grid(True)
plt.tight_layout()
plt.show()

# 8. Graph 2: Selected vs. unselected features
plt.figure(figsize=(9, 5))
plt.bar(
    ["Selected Features", "Unselected Features"],
    [selected.sum(), n_features - selected.sum()],
    color=["green", "orange"]
)
plt.title("Feature Selection Results")
plt.ylabel("Number of Features")
plt.tight_layout()
plt.show()

# 9. Graph 3: Classification accuracy
plt.figure(figsize=(6, 5))
plt.bar(
    ["Test Accuracy"],
    [accuracy * 100],
    color="purple"
)
plt.ylim(0, 100)
plt.ylabel("Accuracy (%)")
plt.title("Classification Performance")
plt.text(
    0, accuracy * 100 + 1,
    f"{accuracy * 100:.2f}%",
    ha="center"
)
plt.tight_layout()
plt.show()
