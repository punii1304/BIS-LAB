
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import levy_stable
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("Loading Breast Cancer Dataset...")

data = load_breast_cancer()

X = data.data
y = data.target
feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

n_features = X.shape[1]

print("Dataset loaded successfully!")
print("Total features:", n_features)


# ==========================================
# 2. CUCKOO SEARCH PARAMETERS
# ==========================================

n_nests = 8
iterations = 10
pa = 0.25

rng = np.random.default_rng(42)

# Initialize nests
nests = rng.integers(
    0, 2,
    size=(n_nests, n_features)
)

# Ensure each nest selects at least one feature
for nest in nests:
    if nest.sum() == 0:
        nest[rng.integers(n_features)] = 1


# ==========================================
# 3. MACHINE LEARNING MODEL
# ==========================================

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=42
    )
)


# ==========================================
# 4. FITNESS FUNCTION
# ==========================================

fitness_cache = {}

def fitness(mask):

    key = tuple(mask.tolist())

    # Reuse previously calculated fitness
    if key in fitness_cache:
        return fitness_cache[key]

    if mask.sum() == 0:
        return 0.0

    selected_features = mask.astype(bool)

    scores = cross_val_score(
        model,
        X_train[:, selected_features],
        y_train,
        cv=3,
        scoring="accuracy",
        n_jobs=1
    )

    # Reward high accuracy and fewer features
    score = scores.mean() - 0.01 * mask.mean()

    fitness_cache[key] = score

    return score


# ==========================================
# 5. INITIAL FITNESS EVALUATION
# ==========================================

print("\nInitializing Cuckoo Search...")

scores = np.array([
    fitness(nest) for nest in nests
])

best_idx = np.argmax(scores)

best_nest = nests[best_idx].copy()
best_score = scores[best_idx]

fitness_history = [best_score]


# ==========================================
# 6. CUCKOO SEARCH OPTIMIZATION
# ==========================================

print("\nStarting Optimization...\n")

for iteration in range(iterations):

    # Generate new solutions using Levy Flight
    for i in range(n_nests):

        step = levy_stable.rvs(
            1.5,
            0,
            size=n_features,
            random_state=rng
        )

        candidate = nests[i] + 0.05 * step * (
            nests[i] - best_nest + 0.1
        )

        # Convert candidate into probabilities
        probabilities = 1 / (
            1 + np.exp(-np.clip(candidate, -20, 20))
        )

        new_nest = (
            rng.random(n_features) < probabilities
        ).astype(int)

        if new_nest.sum() == 0:
            new_nest[rng.integers(n_features)] = 1

        new_score = fitness(new_nest)

        # Replace nest if the new solution is better
        if new_score > scores[i]:

            nests[i] = new_nest.copy()
            scores[i] = new_score

    # Abandon worst nests
    n_abandon = max(
        1,
        int(pa * n_nests)
    )

    worst_indices = np.argsort(scores)[:n_abandon]

    for idx in worst_indices:

        new_nest = rng.integers(
            0, 2,
            size=n_features
        )

        if new_nest.sum() == 0:
            new_nest[rng.integers(n_features)] = 1

        nests[idx] = new_nest
        scores[idx] = fitness(new_nest)

    # Update global best solution
    current_best_idx = np.argmax(scores)

    if scores[current_best_idx] > best_score:

        best_score = scores[current_best_idx]
        best_nest = nests[current_best_idx].copy()

    # Preserve the best solution
    worst_idx = np.argmin(scores)

    if scores[worst_idx] < best_score:

        nests[worst_idx] = best_nest.copy()
        scores[worst_idx] = best_score

    fitness_history.append(best_score)

    print(
        f"Iteration {iteration + 1}/{iterations} "
        f"| Best Fitness: {best_score:.5f} "
        f"| Features: {best_nest.sum()}"
    )


# ==========================================
# 7. FINAL CLASSIFICATION
# ==========================================

print("\nOptimization Completed!")

selected = best_nest.astype(bool)

X_train_selected = X_train[:, selected]
X_test_selected = X_test[:, selected]

model.fit(
    X_train_selected,
    y_train
)

predictions = model.predict(X_test_selected)

accuracy = accuracy_score(
    y_test,
    predictions
)

selected_names = feature_names[selected]

print("\n========== FINAL RESULTS ==========")

print("\nSelected Features:")

for feature in selected_names:
    print("-", feature)

print("\nTotal Available Features:", n_features)

print("Selected Features:", selected.sum())

print(
    "Unselected Features:",
    n_features - selected.sum()
)

print(
    f"\nTest Accuracy: {accuracy * 100:.2f}%"
)

print(
    "Fitness Evaluations:",
    len(fitness_cache)
)


# ==========================================
# 8. GRAPH 1: FITNESS CONVERGENCE
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(iterations + 1),
    fitness_history,
    marker="o",
    linewidth=2
)

plt.title(
    "Cuckoo Search Fitness Convergence",
    fontsize=14
)

plt.xlabel("Iterations")
plt.ylabel("Best Fitness")

plt.grid(True)
plt.tight_layout()
plt.show()


# ==========================================
# 9. GRAPH 2: FEATURE SELECTION
# ==========================================

selected_count = selected.sum()
unselected_count = n_features - selected_count

plt.figure(figsize=(8, 5))

plt.bar(
    ["Selected Features", "Unselected Features"],
    [selected_count, unselected_count]
)

plt.title(
    "Feature Selection Results",
    fontsize=14
)

plt.ylabel("Number of Features")

plt.tight_layout()
plt.show()


# ==========================================
# 10. GRAPH 3: CLASSIFICATION ACCURACY
# ==========================================

plt.figure(figsize=(7, 5))

plt.bar(
    ["Test Accuracy"],
    [accuracy * 100]
)

plt.ylim(0, 100)

plt.title(
    "Classification Performance",
    fontsize=14
)

plt.ylabel("Accuracy (%)")

plt.text(
    0,
    accuracy * 100 + 1,
    f"{accuracy * 100:.2f}%",
    ha="center"
)

plt.tight_layout()
plt.show()


# ==========================================
# 11. GRAPH 4: CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=data.target_names
)

disp.plot(cmap="Blues")

plt.title(
    "Confusion Matrix - Cuckoo Search"
)

plt.tight_layout()
plt.show()


# ==========================================
# 12. GRAPH 5: SELECTED FEATURES
# ==========================================

plt.figure(figsize=(10, 7))

plt.barh(
    feature_names,
    best_nest
)

plt.title(
    "Selected Features by Cuckoo Search",
    fontsize=14
)

plt.xlabel("Selection Status (1 = Selected, 0 = Not Selected)")

plt.ylabel("Feature Names")

plt.tight_layout()
plt.show()


# ==========================================
# 13. FINAL SUMMARY
# ==========================================

print("\n========== PROJECT SUMMARY ==========")

print("Algorithm: Cuckoo Search Optimization")
print("Optimization Technique: Levy Flight")
print("Dataset: Breast Cancer Wisconsin")
print("Classifier: Logistic Regression")
print("Cross Validation: 3-Fold")

print(
    "Selected Features:",
    selected_count,
    "/",
    n_features
)

print(
    f"Final Classification Accuracy: {accuracy * 100:.2f}%"
)

print("\nAll graphs generated successfully!")
