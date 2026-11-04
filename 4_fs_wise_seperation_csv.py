import os
import shutil

# Paths
accepted_csv_folder = "accepted"
edf_by_fs_folder = "accepted_edf_by_fs"
output_csv_folder = "accepted_csv_by_fs"

os.makedirs(output_csv_folder, exist_ok=True)

# Step 1: Create mapping → file_name → frequency + label
file_map = {}

for fs in os.listdir(edf_by_fs_folder):
    fs_path = os.path.join(edf_by_fs_folder, fs)

    if not os.path.isdir(fs_path):
        continue

    for label in os.listdir(fs_path):
        label_path = os.path.join(fs_path, label)

        if not os.path.isdir(label_path):
            continue

        for file in os.listdir(label_path):
            if file.endswith(".edf"):
                base_name = os.path.splitext(file)[0]
                file_map[base_name] = (fs, label)

# Step 2: Process CSV files
for label in os.listdir(accepted_csv_folder):
    label_path = os.path.join(accepted_csv_folder, label)

    if not os.path.isdir(label_path):
        continue

    for file in os.listdir(label_path):
        if file.endswith(".csv"):

            base_name = os.path.splitext(file)[0]

            if base_name in file_map:
                fs, label_name = file_map[base_name]

                # Create target folder
                target_folder = os.path.join(output_csv_folder, fs, label_name)
                os.makedirs(target_folder, exist_ok=True)

                src_path = os.path.join(label_path, file)
                dst_path = os.path.join(target_folder, file)

                shutil.copy(src_path, dst_path)

                print(f"✅ {file} → {fs}/{label_name}")
            else:
                print(f"⚠️ No EDF match for: {file}")