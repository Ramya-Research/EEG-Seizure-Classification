import os
import shutil

# Paths
accepted_csv_folder = "accepted"
edf_source_folder = "EDF"
accepted_edf_folder = "accepted_edf"

os.makedirs(accepted_edf_folder, exist_ok=True)

for label in os.listdir(accepted_csv_folder):
    label_path = os.path.join(accepted_csv_folder, label)

    if not os.path.isdir(label_path):
        continue

    # create same label folder in accepted_edf
    target_label_path = os.path.join(accepted_edf_folder, label)
    os.makedirs(target_label_path, exist_ok=True)

    for file in os.listdir(label_path):
        if file.endswith(".csv"):

            base_name = os.path.splitext(file)[0]
            edf_file = base_name + ".edf"

            source_edf_path = os.path.join(edf_source_folder, edf_file)
            target_edf_path = os.path.join(target_label_path, edf_file)

            if os.path.exists(source_edf_path):
                shutil.copy(source_edf_path, target_edf_path)
                print(f"✅ Copied: {edf_file} → {label}")
            else:
                print(f"⚠️ Missing EDF: {edf_file}")