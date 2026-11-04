import os
import numpy as np
from pathlib import Path
root = str(Path(__file__).resolve().parent / "data" / "Final_Seg_seven_class")
for folder, _, files in os.walk(root):
    for file in files:
        if file.endswith(".npy"):
            path = os.path.join(folder, file)

            try:
                data = np.load(path)
                print(f"{path}")
                print(f"   shape = {data.shape}, ndim = {data.ndim}")
            except Exception as e:
                print(f"ERROR: {path}")
                print(e)