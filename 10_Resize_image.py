import os
import cv2
import numpy as np
from tqdm import tqdm

# =========================================================
# CONFIG
# =========================================================

INPUT_ROOT = "EEG_Images"   # main folder (inside 5 folders)
OUTPUT_ROOT = "npy_data"

FOLDERS = ["gadf", "mel_spectrogram", "recurrence", "scalogram",
           "spectrogram"]
FOLDERS = [ "spectrogram"]
#FOLDERS = [ "scalogram","rawimage"]

IMG_SIZE = 112  # target size

# =========================================================
# CREATE OUTPUT DIR
# =========================================================

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# =========================================================
# FUNCTION: LOAD + RESIZE
# =========================================================

def process_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return None

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0  # normalize

    return img


# =========================================================
# MAIN LOOP
# =========================================================

all_data = {}

for folder in FOLDERS:
    folder_path = os.path.join(INPUT_ROOT, folder)

    images = []
    filenames = sorted(os.listdir(folder_path))

    print(f"\nProcessing {folder}...")
    
    for fname in tqdm(filenames):
        path = os.path.join(folder_path, fname)

        img = process_image(path)

        if img is not None:
            
            images.append(img)

    images = np.array(images)  # (N, 112, 112)

    # Add channel dimension → (N,1,112,112)
    images = np.expand_dims(images, axis=1)

    print(f"{folder} shape:", images.shape)

    # Save
    save_path = os.path.join(OUTPUT_ROOT, f"{folder}.npy")
    np.save(save_path, images)

    all_data[folder] = images

print("\n✅ All files saved successfully!")