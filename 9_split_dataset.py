import numpy as np

# ---------------------------------------------------
# Load data
# ---------------------------------------------------
X = np.load("X_preprocessed.npy", mmap_mode="r")
y = np.load("y_data.npy")
groups = np.load("group_ids.npy", allow_pickle=True)

print("Full dataset:", X.shape)
print("Unique recordings:", len(np.unique(groups)))

# ---------------------------------------------------
# Build recording-level information
# ---------------------------------------------------
unique_groups = np.unique(groups)

recordings = []

for group in unique_groups:

    idx = np.where(groups == group)[0]

    group_labels = np.unique(y[idx])

    if len(group_labels) != 1:
        raise ValueError(
            f"Recording {group} contains more than one class: {group_labels}"
        )

    recordings.append(
        {
            "group": group,
            "label": int(group_labels[0]),
            "n_windows": len(idx)
        }
    )

# ---------------------------------------------------
# Desired number of recordings in each split
#
# Class recording counts:
# absz = 14  -> 10 / 2 / 2
# cpsz = 11  ->  7 / 2 / 2
# fnsz = 4   ->  2 / 1 / 1
# gnsz = 59  -> 41 / 9 / 9
# mysz = 2   ->  1 / 0 / 1
# tcsz = 5   ->  3 / 1 / 1
# tnsz = 7   ->  5 / 1 / 1
# ---------------------------------------------------
split_counts = {
    0: (10, 2, 2),
    1: (7, 2, 2),
    2: (2, 1, 1),
    3: (41, 9, 9),
    4: (1, 0, 1),
    5: (3, 1, 1),
    6: (5, 1, 1)
}

# ---------------------------------------------------
# Random search for a good recording assignment
# ---------------------------------------------------
rng = np.random.default_rng(42)

target_train = 0.70 * len(y)
target_val = 0.15 * len(y)
target_test = 0.15 * len(y)

best_score = np.inf
best_split = None

n_iterations = 10000

for _ in range(n_iterations):

    train_groups = []
    val_groups = []
    test_groups = []

    for cls in range(7):

        class_recordings = [
            r for r in recordings
            if r["label"] == cls
        ]

        rng.shuffle(class_recordings)

        n_train, n_val, n_test = split_counts[cls]

        train_groups.extend(
            [r["group"] for r in class_recordings[:n_train]]
        )

        val_groups.extend(
            [
                r["group"]
                for r in class_recordings[
                    n_train:n_train + n_val
                ]
            ]
        )

        test_groups.extend(
            [
                r["group"]
                for r in class_recordings[
                    n_train + n_val:
                    n_train + n_val + n_test
                ]
            ]
        )

    train_mask = np.isin(groups, train_groups)
    val_mask = np.isin(groups, val_groups)
    test_mask = np.isin(groups, test_groups)

    n_train_windows = np.sum(train_mask)
    n_val_windows = np.sum(val_mask)
    n_test_windows = np.sum(test_mask)

    # Minimise deviation from 70 / 15 / 15
    score = (
        abs(n_train_windows - target_train)
        + abs(n_val_windows - target_val)
        + abs(n_test_windows - target_test)
    )

    if score < best_score:

        best_score = score

        best_split = (
            train_groups.copy(),
            val_groups.copy(),
            test_groups.copy()
        )

# ---------------------------------------------------
# Final split
# ---------------------------------------------------
train_groups, val_groups, test_groups = best_split

train_idx = np.where(np.isin(groups, train_groups))[0]
val_idx = np.where(np.isin(groups, val_groups))[0]
test_idx = np.where(np.isin(groups, test_groups))[0]

X_train = X[train_idx]
y_train = y[train_idx]

X_val = X[val_idx]
y_val = y[val_idx]

X_test = X[test_idx]
y_test = y[test_idx]

groups_train = groups[train_idx]
groups_val = groups[val_idx]
groups_test = groups[test_idx]

# ---------------------------------------------------
# Leakage checks
# ---------------------------------------------------
train_set = set(groups_train)
val_set = set(groups_val)
test_set = set(groups_test)

print("\nRecording overlap checks:")
print("Train ∩ Val :", len(train_set & val_set))
print("Train ∩ Test:", len(train_set & test_set))
print("Val ∩ Test  :", len(val_set & test_set))

# ---------------------------------------------------
# Dataset information
# ---------------------------------------------------
print("\nTrain:")
print("X_train:", X_train.shape)
print("Recordings:", len(train_set))

print("\nValidation:")
print("X_val:", X_val.shape)
print("Recordings:", len(val_set))

print("\nTest:")
print("X_test:", X_test.shape)
print("Recordings:", len(test_set))

print("\nPercentages:")
print("Train:", round(len(y_train) / len(y) * 100, 2), "%")
print("Validation:", round(len(y_val) / len(y) * 100, 2), "%")
print("Test:", round(len(y_test) / len(y) * 100, 2), "%")

# ---------------------------------------------------
# Class distributions
# ---------------------------------------------------
print("\nClass distributions:")

for name, labels in [
    ("Train", y_train),
    ("Validation", y_val),
    ("Test", y_test)
]:

    classes, counts = np.unique(
        labels,
        return_counts=True
    )

    print(
        name,
        {
            int(c): int(n)
            for c, n in zip(classes, counts)
        }
    )

# ---------------------------------------------------
# Save
# ---------------------------------------------------
np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)
np.save("groups_train.npy", groups_train)

np.save("X_val.npy", X_val)
np.save("y_val.npy", y_val)
np.save("groups_val.npy", groups_val)

np.save("X_test.npy", X_test)
np.save("y_test.npy", y_test)
np.save("groups_test.npy", groups_test)

print(
    "\n✅ Class-aware recording-level split completed successfully."
)