import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

# -------------------------------
# 🔹 FILTERS
# -------------------------------
def bandpass_filter(signal, fs, low=0.5, high=100, order=4):
    nyquist = 0.5 * fs
    b, a = butter(order, [low/nyquist, high/nyquist], btype='band')
    return filtfilt(b, a, signal)

def notch_filter(signal, fs, freq, Q=30):
    w0 = freq / (fs / 2)
    b, a = iirnotch(w0, Q)
    return filtfilt(b, a, signal)

def preprocess_signal(signal, fs):
    signal = bandpass_filter(signal, fs, 0.5, 100)
    signal = notch_filter(signal, fs, 60)
    return signal

# -------------------------------
# 🔹 FULL DATASET PROCESS
# -------------------------------
def preprocess_dataset(X, y, fs=250, threshold=500):

    X_clean = []
    y_clean = []

    for i in range(len(X)):

        sig = X[i]

        # 🔹 Apply filters
        sig = preprocess_signal(sig, fs)


        X_clean.append(sig)
        y_clean.append(y[i])

    return np.array(X_clean), np.array(y_clean)


# -------------------------------
# 🔹 RUN
# -------------------------------

import numpy as np

X=np.load('X_data.npy')
y=np.load('y_data.npy')
X_processed, y_processed = preprocess_dataset(X, y, fs=250)

print("Before:", X.shape)
print("After :", X_processed.shape)

np.save('X_preprocessed.npy',X_processed)


