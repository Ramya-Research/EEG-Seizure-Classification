import os
import numpy as np
import pandas as pd
import mne

# Paths
csv_root = "accepted_csv_by_fs"
edf_root = "accepted_edf_by_fs"
output_root = "processed_signals"

os.makedirs(output_root, exist_ok=True)

# Channel pairs
pairs = [
    "FP1-F7","F7-T3","T3-T5","T5-O1",
    "FP2-F8","F8-T4","T4-T6","T6-O2",
    "T3-C3","C3-CZ","CZ-C4",
    "C4-T4","FP1-F3","F3-C3",
    "C3-P3","P3-O1","FP2-F4","F4-C4",
    "C4-P4","P4-O2"
]

def clean_channel_name(ch):
    if "EEG" in ch:
        ch = ch.replace("EEG", "").strip()
        ch = ch.split("-")[0]
        return ch.strip().upper()   # 🔥 uppercase fix
    return None

for fs in os.listdir(csv_root):
    for label in os.listdir(os.path.join(csv_root, fs)):

        csv_path = os.path.join(csv_root, fs, label)
        edf_path = os.path.join(edf_root, fs, label)

        for file in os.listdir(csv_path):
            if not file.endswith(".csv"):
                continue

            base = os.path.splitext(file)[0]
            edf_file = base + ".edf"
            edf_full = os.path.join(edf_path, edf_file)

            if not os.path.exists(edf_full):
                print(f"❌ Missing EDF: {edf_file}")
                continue

            # -------------------------------
            # 🔹 Load EDF
            # -------------------------------
            raw = mne.io.read_raw_edf(edf_full, preload=True, verbose=False)

            # -------------------------------
            # 🔹 Channel Mapping
            # -------------------------------
            ch_map = {}
            for ch in raw.ch_names:
                clean = clean_channel_name(ch)
                if clean:
                    ch_map[clean] = ch

            # -------------------------------
            # 🔥 CHECK: All required channels exist?
            # -------------------------------
            missing_pairs = []

            for pair in pairs:
                ch1, ch2 = pair.split("-")
                if ch1 not in ch_map or ch2 not in ch_map:
                    missing_pairs.append(pair)

            if len(missing_pairs) > 0:
                print(f"⛔ Skipping {base} | Missing: {missing_pairs}")
                continue   # 🔥 SKIP FILE

            # -------------------------------
            # 🔹 Extract Data
            # -------------------------------
            data = raw.get_data()

            bipolar_signals = []

            for pair in pairs:
                ch1, ch2 = pair.split("-")

                sig1 = data[raw.ch_names.index(ch_map[ch1])]
                sig2 = data[raw.ch_names.index(ch_map[ch2])]

                bipolar = sig1 - sig2
                bipolar_signals.append(bipolar)

            bipolar_signals = np.array(bipolar_signals)  # (20, time)

            # -------------------------------
            # 🔹 Save
            # -------------------------------
            save_folder = os.path.join(output_root, fs, label)
            os.makedirs(save_folder, exist_ok=True)

            np.save(os.path.join(save_folder, base + ".npy"), bipolar_signals)

            print(f"✅ Processed: {base} | shape: {bipolar_signals.shape}")