import os
import numpy as np
from pathlib import Path
data_root = str(Path(__file__).resolve().parent / "data" / "Final_Seg_seven_class")

X_list = []
y_list = []
group_list = []

# Fixed label mapping for reproducibility
label_map = {
    "absz": 0,
    "cpsz": 1,
    "fnsz": 2,
    "gnsz": 3,
    "mysz": 4,
    "tcsz": 5,
    "tnsz": 6
}

for label in sorted(os.listdir(data_root)):

    label_path = os.path.join(data_root, label)

    if not os.path.isdir(label_path):
        continue

    if label not in label_map:
        continue

    y_value = label_map[label]

    for file in sorted(os.listdir(label_path)):

        if not file.endswith(".npy"):
            continue

        file_path = os.path.join(label_path, file)

        data = np.load(file_path)   # (N, 20, 1250)

        # Safety check
        if data.ndim != 3 or data.shape[1:] != (20, 1250):
            print("Skipping unexpected file:", file_path, data.shape)
            continue

        X_list.append(data)

        # One label for every 5-second window
        y_list.append(
            np.full(data.shape[0], y_value, dtype=np.int64)
        )

        # Same group ID for every window from this recording
        recording_id = f"{label}_{os.path.splitext(file)[0]}"

        group_list.append(
            np.full(data.shape[0], recording_id, dtype=object)
        )

# Final concatenation
X = np.concatenate(X_list, axis=0)
y = np.concatenate(y_list, axis=0)
group_ids = np.concatenate(group_list, axis=0)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("group_ids shape:", group_ids.shape)

print("Unique recordings:", len(np.unique(group_ids)))
print("Label map:", label_map)

np.save("X_data.npy", X)
np.save("y_data.npy", y)
np.save("group_ids.npy", group_ids)

print("\n✅ X_data.npy, y_data.npy and group_ids.npy saved successfully.")