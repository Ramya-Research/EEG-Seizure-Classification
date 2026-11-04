import os
import numpy as np
import pandas as pd
from scipy.signal import resample

signal_root = "processed_signals"
csv_root = "accepted_csv_by_fs"
output_root = "final_segments"

os.makedirs(output_root, exist_ok=True)

pairs = [
    "FP1-F7", "F7-T3", "T3-T5", "T5-O1",
    "FP2-F8", "F8-T4", "T4-T6", "T6-O2",
    "T3-C3", "C3-CZ", "CZ-C4", "C4-T4",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2"
]

WINDOW_SEC = 5
TARGET_FS = 250

for fs_folder in os.listdir(signal_root):

    fs = int(fs_folder.replace("Hz", ""))

    for label in os.listdir(os.path.join(signal_root, fs_folder)):

        sig_path = os.path.join(signal_root, fs_folder, label)
        csv_path = os.path.join(csv_root, fs_folder, label)

        for file in os.listdir(sig_path):
            if not file.endswith(".npy"):
                continue

            base = os.path.splitext(file)[0]

            signal_file = os.path.join(sig_path, file)
            csv_file = os.path.join(csv_path, base + ".csv")

            if not os.path.exists(csv_file):
                continue

            signal = np.load(signal_file)  # (20, T)

            df = pd.read_csv(csv_file, sep=r"\s+", comment="#")
            df = df.iloc[:,0].str.split(",", expand=True)
            df.columns = ['channel','start_time','stop_time','label','confidence']

            segments_all = []

            # 👉 UNIQUE EVENTS 
            events = df[['start_time','stop_time']].drop_duplicates()

            for _, row in events.iterrows():

                start = int(float(row['start_time']) * fs)
                stop  = int(float(row['stop_time']) * fs)

                # 🔥 ALL CHANNELS 
                seg = signal[:, start:stop]   # (20, T)

                # 🔁 Resample
                if fs != TARGET_FS:
                    new_len = int(seg.shape[1] * TARGET_FS / fs)
                    seg = np.array([resample(ch, new_len) for ch in seg])

                window_size = TARGET_FS * WINDOW_SEC

                # 🪟 Window split
                for j in range(0, seg.shape[1] - window_size + 1, window_size):
                    window = seg[:, j:j + window_size]   # (20, 1250)
                    segments_all.append(window)

            if len(segments_all) == 0:
                continue

            segments_all = np.array(segments_all)  # (N, 20, 1250)

            save_path = os.path.join(output_root, fs_folder, label)
            os.makedirs(save_path, exist_ok=True)

            np.save(os.path.join(save_path, base + ".npy"), segments_all)

            print(f"✅ Done: {base} → {segments_all.shape}")