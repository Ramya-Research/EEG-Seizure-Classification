import os
import shutil
import pyedflib

accepted_edf_folder = "accepted_edf"
output_folder = "accepted_edf_by_fs"

os.makedirs(output_folder, exist_ok=True)

def get_sampling_frequency(edf_path):
    try:
        f = pyedflib.EdfReader(edf_path)
        fs = f.getSampleFrequency(0)  # first channel
        f.close()
        return int(fs)
    except Exception as e:
        print(f"Error reading {edf_path}: {e}")
        return None

for label in os.listdir(accepted_edf_folder):
    label_path = os.path.join(accepted_edf_folder, label)

    if not os.path.isdir(label_path):
        continue

    for file in os.listdir(label_path):
        if file.endswith(".edf"):

            edf_path = os.path.join(label_path, file)
            fs = get_sampling_frequency(edf_path)

            if fs is None:
                continue

            # Create frequency folder
            fs_folder = os.path.join(output_folder, f"{fs}Hz", label)
            os.makedirs(fs_folder, exist_ok=True)

            target_path = os.path.join(fs_folder, file)
            shutil.copy(edf_path, target_path)

            print(f"✅ {file} → {fs}Hz/{label}")