import numpy as np
import matplotlib.pyplot as plt

# Example data shape: (20, 1520)
# Replace this with your actual data
data = eeg
# Plot each row in a separate figure
for i in range(data.shape[0]):
    plt.figure(figsize=(10, 3))
    plt.plot(data[i])
    plt.title(f"Channel {i+1}")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.show()

import numpy as np
import matplotlib.pyplot as plt
import pywt

# Example EEG data shape: (20, 1520)
# 20 channels, 1520 samples
# Replace with your actual data

# Sampling frequency
fs = 256  

# Scales for CWT
scales = np.arange(1, 128)

# Generate scalogram for each channel
for ch in range(data.shape[0]):

    sig = data[ch]
    sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-8)

    # 🔹 CWT (Scalogram)
    scales = np.arange(1, 128)   # adjust based on resolution
    # Continuous Wavelet Transform
    coefficients, frequencies = pywt.cwt(sig, scales, 'morl', sampling_period=1/256)
    S = np.abs(coefficients)

    # 🔹 Convert to log scale (like spectrogram dB)
    S = np.log10(S + 1e-10)
    vmin = np.percentile(S, 10)
    vmax = np.percentile(S, 95)

    # 🔹 Plot
    plt.figure()
    plt.imshow(S, aspect='auto', cmap='jet',
               origin='lower', vmin=vmin, vmax=vmax)
    


    plt.title(f'Channel {ch+1} Scalogram')
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (Hz)')
    plt.colorbar(label='Magnitude')

    # Optional: remove axes for clean image
    plt.axis('off')

    plt.tight_layout()

    # Save image

    plt.show()

    plt.close()
    
    
fs = 256  

# Scales for CWT
scales = np.arange(1, 128)

# Generate scalogram for each channel
for ch in range(data.shape[0]):

    sig = data[ch]
    f, t, Zxx = stft(
        sig,
        fs=fs,
        window=kaiser_window,
        nperseg=window_length,
        noverlap=overlap,
        nfft=nfft
    )
    Sxx = np.abs(Zxx)
    Sxx = 10 * np.log10(Sxx + 1e-10)
    Sxx = (Sxx - np.mean(Sxx)) / (np.std(Sxx) + 1e-8)

    # 🔹 Convert to log scale (like spectrogram dB)
    Sxx = np.log10(Sxx + 1e-10)
    vmin = np.percentile(Sxx, 10)
    vmax = np.percentile(Sxx, 95)

    # 🔹 Plot
    plt.figure()
    plt.imshow(Sxx, aspect='auto', cmap='jet',
               origin='lower', vmin=vmin, vmax=vmax)
    


    plt.title(f'Channel {ch+1} Spectrogram')
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (Hz)')
    plt.colorbar(label='Magnitude')

    # Optional: remove axes for clean image
    plt.axis('off')

    plt.tight_layout()

    # Save image

    plt.show()

    plt.close()
        
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

# Example EEG data shape: (20, 1520)
# Replace with your actual EEG data
data = eeg

# Sampling frequency
fs = 256

# Generate spectrogram for each channel
for ch in range(data.shape[0]):

    signal = data[ch]

    # Spectrogram
    f, t, Sxx = spectrogram(
        signal,
        fs=fs,
        nperseg=128,
        noverlap=64
    )
    Sxx = np.abs(Sxx)
    Sxx = 10 * np.log10(Sxx + 1e-10)

    # Plot
    plt.figure()
    vmin = np.percentile(Sxx, 10)
    vmax = np.percentile(Sxx, 95)

 
    plt.imshow(Sxx, aspect='auto', cmap='jet',
               origin='lower', vmin=vmin, vmax=vmax)

    plt.title(f'Channel {ch+1} Spectrogram')
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (Hz)')
    plt.colorbar(label='Power (dB)')
    plt.axis('off')
    plt.tight_layout()

    # Save image

    plt.show()

    plt.close()
    
