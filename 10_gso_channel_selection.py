import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


# =========================================================
# SETTINGS
# =========================================================

N_CHANNELS = 20

POP_SIZE = 10
MAX_ITER = 15
REPLACEMENT_PROB = 0.30

ALPHA = 0.95   # classification importance
BETA = 0.05    # channel reduction importance

RANDOM_STATE = 42

rng = np.random.default_rng(RANDOM_STATE)


# =========================================================
# CHANNEL NAMES
# =========================================================

CHANNEL_NAMES = [
    "FP1-F7",
    "F7-T3",
    "T3-T5",
    "T5-O1",

    "FP2-F8",
    "F8-T4",
    "T4-T6",
    "T6-O2",

    "T3-C3",
    "C3-CZ",
    "CZ-C4",
    "C4-T4",

    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",

    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2"
]


# =========================================================
# LOAD TRAIN AND VALIDATION DATA ONLY
# =========================================================

print("Loading train and validation data...")

X_train = np.load(
    "X_train.npy",
    mmap_mode="r"
)

y_train = np.load("y_train.npy")

X_val = np.load(
    "X_val.npy",
    mmap_mode="r"
)

y_val = np.load("y_val.npy")


print("Train shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# =========================================================
# FEATURE EXTRACTION
#
# For every EEG channel, calculate:
# mean
# standard deviation
# variance
# RMS
#
# Output:
# (samples, channels, 4 features)
# =========================================================

def extract_channel_features(X):

    mean = np.mean(X, axis=2)

    std = np.std(X, axis=2)

    var = np.var(X, axis=2)

    rms = np.sqrt(
        np.mean(
            np.square(X),
            axis=2
        )
    )

    features = np.stack(
        [
            mean,
            std,
            var,
            rms
        ],
        axis=2
    )

    return features


print("\nExtracting lightweight channel features...")

train_features = extract_channel_features(X_train)

val_features = extract_channel_features(X_val)

print(
    "Train feature shape:",
    train_features.shape
)

print(
    "Validation feature shape:",
    val_features.shape
)


# =========================================================
# CONTINUOUS POSITION -> BINARY CHANNEL MASK
#
# position >= 0.5  -> channel selected
# position < 0.5   -> channel removed
# =========================================================

def position_to_mask(position):

    mask = position >= 0.5

    # Ensure at least one channel is selected
    if np.sum(mask) == 0:

        best_index = np.argmax(position)

        mask[best_index] = True

    return mask


# =========================================================
# FITNESS FUNCTION
#
# Lower fitness = better
#
# fitness =
# alpha * (1 - macro F1)
# +
# beta * selected channel ratio
# =========================================================

fitness_cache = {}


def calculate_fitness(position):

    mask = position_to_mask(position)

    key = tuple(mask.astype(int))

    if key in fitness_cache:

        return fitness_cache[key]

    selected_indices = np.where(mask)[0]

    # Select channel features
    Xtr = train_features[
        :,
        selected_indices,
        :
    ]

    Xva = val_features[
        :,
        selected_indices,
        :
    ]

    # Flatten selected channel features
    Xtr = Xtr.reshape(
        Xtr.shape[0],
        -1
    )

    Xva = Xva.reshape(
        Xva.shape[0],
        -1
    )

    classifier = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    classifier.fit(
        Xtr,
        y_train
    )

    predictions = classifier.predict(Xva)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    channel_ratio = (
        len(selected_indices)
        /
        N_CHANNELS
    )

    fitness = (
        ALPHA * (1 - macro_f1)
        +
        BETA * channel_ratio
    )

    fitness_cache[key] = (
        fitness,
        macro_f1
    )

    return fitness, macro_f1


# =========================================================
# INITIALIZE GSO POPULATION
# =========================================================

population = rng.uniform(
    low=0.0,
    high=1.0,
    size=(
        POP_SIZE,
        N_CHANNELS
    )
)


# =========================================================
# EVALUATE INITIAL POPULATION
# =========================================================

fitness_values = np.zeros(POP_SIZE)

f1_values = np.zeros(POP_SIZE)

for i in range(POP_SIZE):

    fitness_values[i], f1_values[i] = (
        calculate_fitness(
            population[i]
        )
    )


best_index = np.argmin(
    fitness_values
)

best_position = population[
    best_index
].copy()

best_fitness = fitness_values[
    best_index
]

best_f1 = f1_values[
    best_index
]


print("\nInitial best fitness:", best_fitness)

print(
    "Initial best macro-F1:",
    best_f1
)


# =========================================================
# GSO MAIN LOOP
# =========================================================

for t in range(MAX_ITER):

    A = 1 - (
        t / MAX_ITER
    )

    # ---------------------------------------------
    # Sort population by fitness
    # ---------------------------------------------

    order = np.argsort(
        fitness_values
    )

    population = population[
        order
    ]

    fitness_values = fitness_values[
        order
    ]

    f1_values = f1_values[
        order
    ]

    leader = population[0].copy()

    # ---------------------------------------------
    # Weak-agent replacement
    #
    # Bottom 50% considered weak.
    # ---------------------------------------------

    weak_start = POP_SIZE // 2

    for i in range(
        weak_start,
        POP_SIZE
    ):

        if (
            rng.random()
            <
            REPLACEMENT_PROB
        ):

            r1, r2, r3 = rng.choice(
                POP_SIZE,
                size=3,
                replace=False
            )

            new_position = (
                population[r1]
                +
                A
                *
                (
                    population[r2]
                    -
                    population[r3]
                )
            )

            population[i] = np.clip(
                new_position,
                0.0,
                1.0
            )

    # ---------------------------------------------
    # Dual-guidance GSO update
    #
    # leader guidance
    # +
    # predecessor guidance
    # ---------------------------------------------

    old_population = population.copy()

    for i in range(POP_SIZE):

        current = old_population[i]

        if i == 0:

            predecessor = leader

        else:

            predecessor = (
                old_population[i - 1]
            )

        DCL = (
            leader
            -
            current
        )

        DPL = (
            predecessor
            -
            current
        )

        new_position = (
            current
            +
            A
            *
            (
                DCL
                +
                DPL
            )
        )

        population[i] = np.clip(
            new_position,
            0.0,
            1.0
        )

    # ---------------------------------------------
    # Evaluate population
    # ---------------------------------------------

    for i in range(POP_SIZE):

        (
            fitness_values[i],
            f1_values[i]
        ) = calculate_fitness(
            population[i]
        )

    current_best_index = np.argmin(
        fitness_values
    )

    current_best_fitness = (
        fitness_values[
            current_best_index
        ]
    )

    current_best_f1 = (
        f1_values[
            current_best_index
        ]
    )

    if (
        current_best_fitness
        <
        best_fitness
    ):

        best_fitness = (
            current_best_fitness
        )

        best_f1 = (
            current_best_f1
        )

        best_position = (
            population[
                current_best_index
            ].copy()
        )

    best_mask = position_to_mask(
        best_position
    )

    print(
        f"\nIteration {t + 1}/{MAX_ITER}"
    )

    print(
        "Best fitness:",
        round(
            best_fitness,
            6
        )
    )

    print(
        "Best macro-F1:",
        round(
            best_f1,
            6
        )
    )

    print(
        "Selected channels:",
        np.sum(
            best_mask
        )
    )


# =========================================================
# FINAL SELECTED CHANNELS
# =========================================================

best_mask = position_to_mask(
    best_position
)

selected_indices = np.where(
    best_mask
)[0]

selected_names = [
    CHANNEL_NAMES[i]
    for i in selected_indices
]


print("\n=================================")

print("GSO CHANNEL SELECTION COMPLETE")

print("=================================")

print(
    "Selected channel count:",
    len(selected_indices)
)

print(
    "Selected channel indices:",
    selected_indices
)

print(
    "Selected channel names:"
)

for channel in selected_names:

    print(
        " -",
        channel
    )

print(
    "\nBest validation macro-F1:",
    best_f1
)

print(
    "Best fitness:",
    best_fitness
)


# =========================================================
# SAVE RESULTS
# =========================================================

np.save(
    "gso_selected_channel_indices.npy",
    selected_indices
)

np.save(
    "gso_selected_channel_mask.npy",
    best_mask.astype(
        np.int8
    )
)

np.save(
    "gso_best_position.npy",
    best_position
)

with open(
    "gso_selected_channels.txt",
    "w"
) as file:

    file.write(
        "Selected EEG channels\n"
    )

    file.write(
        "=====================\n"
    )

    for index in selected_indices:

        file.write(
            f"{index}: "
            f"{CHANNEL_NAMES[index]}\n"
        )

    file.write(
        f"\nValidation macro-F1: "
        f"{best_f1}\n"
    )

    file.write(
        f"Fitness: "
        f"{best_fitness}\n"
    )


print(
    "\n✅ GSO channel-selection results saved."
)