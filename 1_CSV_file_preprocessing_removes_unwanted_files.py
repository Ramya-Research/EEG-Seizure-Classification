import os
import shutil
import pandas as pd

# Required electrodes
required_channels = {
    "FP1","FP2","F3","F4","C3","C4","P3","P4","O1","O2",
    "F7","F8","T3","T4","T5","T6","CZ"
}

# Paths
input_folder = "CSV"
accepted_folder = "accepted"
rejected_folder = "rejected"

os.makedirs(accepted_folder, exist_ok=True)
os.makedirs(rejected_folder, exist_ok=True)

def extract_channels(channel_series):
    channels = set()
    for ch in channel_series:
        parts = ch.split("-")
        for p in parts:
            channels.add(p.strip())
    return channels

def process_file(file_path):

    df = pd.read_csv(file_path, sep=r"\s+", comment="#")
    df = df.iloc[:,0].str.split(",", expand=True)
    
    df.columns = ['channel','start_time','stop_time','label','confidence']



    # Extract channels
    present_channels = extract_channels(df['channel'])

    # Check missing
    missing = required_channels - present_channels

    file_name = os.path.basename(file_path)

    if len(missing) > 0:
        print(f" Rejected: {file_name}, Missing: {missing}")
        shutil.copy(file_path, os.path.join(rejected_folder, file_name))
        return

    print(f" Accepted: {file_name}")

    # Get label (assuming single label per file)
    label = df['label'].iloc[0]

    label_folder = os.path.join(accepted_folder, label)
    os.makedirs(label_folder, exist_ok=True)

    shutil.copy(file_path, os.path.join(label_folder, file_name))


# Process all CSV files
for file in os.listdir(input_folder):
    if file.endswith(".csv"):
        process_file(os.path.join(input_folder, file))