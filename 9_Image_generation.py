import numpy as np
from pygsp import graphs, filters
import pywt
from scipy.stats import skew, kurtosis, entropy

import numpy as np

X=np.load('X_preprocessed.npy')
y=np.load('y_data.npy')


import numpy as np
import os
import matplotlib.pyplot as plt
from scipy import signal
import librosa
import librosa.display

# ==== INPUT ====
# X shape: (8000, 22, 11250)
# y shape: (8000,)
fs = 250

# ==== OUTPUT FOLDERS ====
base_dir = "EEG_Images"

folders = {
    "spec": os.path.join(base_dir, "spectrogram"),
    "raw": os.path.join(base_dir, "rawimage"),
    "scalo": os.path.join(base_dir, "scalogram"),
   
}

for f in folders.values():
    os.makedirs(f, exist_ok=True)

num_samples = X.shape[0]

from scipy.signal import butter, filtfilt, stft, windows
window_length = 63
overlap = int(0.75 * window_length)
nfft = 256

kaiser_window = windows.kaiser(window_length, beta=1)

def save_spectrogram(filtered_eeg, idx):
    spec_list = []
    for ch in range(filtered_eeg.shape[0]):
        f, t, Zxx = stft(
            filtered_eeg[ch],
            fs=fs,
            window=kaiser_window,
            nperseg=window_length,
            noverlap=overlap,
            nfft=nfft
        )
        Sxx = np.abs(Zxx)
        Sxx = 10 * np.log10(Sxx + 1e-10)   # convert to dB scale
    
        spec_list.append(Sxx)
    final_image = np.vstack(spec_list)
    final_image = (final_image - np.mean(final_image)) / (np.std(final_image) + 1e-8)
    
    vmin = np.percentile(final_image, 10)
    vmax = np.percentile(final_image, 95)

    plt.figure()
    plt.imshow(final_image, aspect='auto', cmap='jet',
               origin='lower', vmin=vmin, vmax=vmax)
    plt.axis('off')
    plt.savefig(f"{folders['spec']}/{idx}.png", bbox_inches='tight')
    plt.close()


def save_scalogram(filtered_eeg, idx):
    scal_list = []

    for ch in range(filtered_eeg.shape[0]):
        sig = filtered_eeg[ch]

        # 🔹 Normalize signal
        sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-8)

        # 🔹 CWT (Scalogram)
        scales = np.arange(1, 128)   # adjust based on resolution
        coeffs, freqs = pywt.cwt(sig, scales, 'morl', sampling_period=1/fs)

        S = np.abs(coeffs)

        # 🔹 Convert to log scale (like spectrogram dB)
        S = np.log10(S + 1e-10)

        scal_list.append(S)

    # 🔥 Stack like spectrogram
    final_image = np.vstack(scal_list)

    # 🔹 Normalize full image
    final_image = (final_image - np.mean(final_image)) / (np.std(final_image) + 1e-8)

    # 🔹 Contrast control
    vmin = np.percentile(final_image, 10)
    vmax = np.percentile(final_image, 95)

    # 🔹 Plot
    plt.figure()
    plt.imshow(final_image, aspect='auto', cmap='jet',
               origin='lower', vmin=vmin, vmax=vmax)
    plt.axis('off')

    plt.savefig(f"{folders['scalo']}/{idx}.png", bbox_inches='tight')
    plt.close()

def save_raw_signal(eeg, idx):
    # eeg shape: (channels, time)

    n_channels = eeg.shape[0]

    plt.figure()

    offset = 0
    spacing = 5  # distance between channels

    for ch in range(n_channels):
        sig = eeg[ch]

        # 🔹 Normalize
        sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-8)

        # 🔹 Plot only (no labels)
        plt.plot(sig + offset, color='black', linewidth=0.8)

        offset += spacing

    # 🔹 White clean background
    plt.gca().set_facecolor('white')
    plt.gcf().patch.set_facecolor('white')

    # 🔹 Remove everything
    plt.axis('off')

    plt.savefig(f"{folders['raw']}/{idx}.png",
                bbox_inches='tight',
                )

    plt.close()
    
    
    
def recurrence_plot(filtered_eeg,idx):
    rp_list = []

    for sig in filtered_eeg:
        dist = np.abs(sig[:, None] - sig[None, :])
        eps = 0.5 * np.std(sig)
        R = (dist < eps).astype(int)
        rp_list.append(R)

    rp_img = np.vstack(rp_list)
    
    plt.figure()
    plt.imshow(rp_img, aspect='auto', cmap='binary',
               origin='lower')
    plt.axis('off')
    plt.savefig(f"{folders['recur']}/{idx}.png", bbox_inches='tight')
    plt.close()



for i in range(num_samples):
    print(f"Processing {i}/{num_samples}")

    sig = X[i]
    # Normalize (VERY IMPORTANT for stability)

    # Generate images
    save_spectrogram(sig, i)
    save_scalogram(sig, i)
    #recurrence_plot(sig, i)
    #save_gadf(sig, i)
    #save_mel(sig, i)
    save_raw_signal(sig, i)