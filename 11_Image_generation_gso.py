import os
import numpy as np
import matplotlib.pyplot as plt
import pywt

from scipy.signal import stft, windows


# =========================================================
# SETTINGS
# =========================================================

fs = 250

window_length = 63
overlap = int(0.75 * window_length)
nfft = 256

kaiser_window = windows.kaiser(
    window_length,
    beta=1
)


# =========================================================
# LOAD GSO-SELECTED CHANNELS
# =========================================================

selected_indices = np.load(
    "gso_selected_channel_indices.npy"
)

print(
    "Selected channel indices:",
    selected_indices
)

print(
    "Number of selected channels:",
    len(selected_indices)
)


# =========================================================
# CHANNEL NAMES
# =========================================================

CHANNEL_NAMES = [
    "FP1-F7",
    "F7-T3",
    "T3-T5",
    "T5-O1",
    "FP2-F8",
    "F8-T4",
    "T4-T6",
    "T6-O2",
    "T3-C3",
    "C3-CZ",
    "CZ-C4",
    "C4-T4",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2"
]

selected_names = [
    CHANNEL_NAMES[i]
    for i in selected_indices
]

print(
    "Selected channels:",
    selected_names
)


# =========================================================
# IMAGE FUNCTIONS
# =========================================================

def save_spectrogram(eeg, save_path):

    spec_list = []

    for ch in range(eeg.shape[0]):

        f, t, Zxx = stft(
            eeg[ch],
            fs=fs,
            window=kaiser_window,
            nperseg=window_length,
            noverlap=overlap,
            nfft=nfft
        )

        Sxx = np.abs(Zxx)

        Sxx = 10 * np.log10(
            Sxx + 1e-10
        )

        spec_list.append(Sxx)

    final_image = np.vstack(
        spec_list
    )

    final_image = (
        final_image
        -
        np.mean(final_image)
    ) / (
        np.std(final_image)
        +
        1e-8
    )

    vmin = np.percentile(
        final_image,
        10
    )

    vmax = np.percentile(
        final_image,
        95
    )

    plt.figure()

    plt.imshow(
        final_image,
        aspect="auto",
        cmap="jet",
        origin="lower",
        vmin=vmin,
        vmax=vmax
    )

    plt.axis("off")

    plt.savefig(
        save_path,
        bbox_inches="tight",
        pad_inches=0
    )

    plt.close()


def save_scalogram(eeg, save_path):

    scal_list = []

    for ch in range(eeg.shape[0]):

        sig = eeg[ch]

        sig = (
            sig
            -
            np.mean(sig)
        ) / (
            np.std(sig)
            +
            1e-8
        )

        scales = np.arange(
            1,
            128
        )

        coeffs, freqs = pywt.cwt(
            sig,
            scales,
            "morl",
            sampling_period=1 / fs
        )

        S = np.abs(
            coeffs
        )

        S = np.log10(
            S + 1e-10
        )

        scal_list.append(S)

    final_image = np.vstack(
        scal_list
    )

    final_image = (
        final_image
        -
        np.mean(final_image)
    ) / (
        np.std(final_image)
        +
        1e-8
    )

    vmin = np.percentile(
        final_image,
        10
    )

    vmax = np.percentile(
        final_image,
        95
    )

    plt.figure()

    plt.imshow(
        final_image,
        aspect="auto",
        cmap="jet",
        origin="lower",
        vmin=vmin,
        vmax=vmax
    )

    plt.axis("off")

    plt.savefig(
        save_path,
        bbox_inches="tight",
        pad_inches=0
    )

    plt.close()


def save_raw_signal(eeg, save_path):

    n_channels = eeg.shape[0]

    plt.figure()

    offset = 0
    spacing = 5

    for ch in range(
        n_channels
    ):

        sig = eeg[ch]

        sig = (
            sig
            -
            np.mean(sig)
        ) / (
            np.std(sig)
            +
            1e-8
        )

        plt.plot(
            sig + offset,
            color="black",
            linewidth=0.8
        )

        offset += spacing

    plt.gca().set_facecolor(
        "white"
    )

    plt.gcf().patch.set_facecolor(
        "white"
    )

    plt.axis("off")

    plt.savefig(
        save_path,
        bbox_inches="tight",
        pad_inches=0
    )

    plt.close()


# =========================================================
# GENERATE IMAGES FOR ONE SPLIT
# =========================================================

def generate_split_images(split_name):

    print(
        f"\nLoading {split_name} split..."
    )

    X = np.load(
        f"X_{split_name}.npy",
        mmap_mode="r"
    )

    y = np.load(
        f"y_{split_name}.npy"
    )

    print(
        f"{split_name} X shape:",
        X.shape
    )

    print(
        f"{split_name} y shape:",
        y.shape
    )

    # -----------------------------------------------------
    # Output structure:
    #
    # EEG_Images_GSO/
    #   train/
    #       rawimage/
    #       scalogram/
    #       spectrogram/
    #   val/
    #   test/
    # -----------------------------------------------------

    base_dir = os.path.join(
        "EEG_Images_GSO",
        split_name
    )

    folders = {
        "spec": os.path.join(
            base_dir,
            "spectrogram"
        ),
        "raw": os.path.join(
            base_dir,
            "rawimage"
        ),
        "scalo": os.path.join(
            base_dir,
            "scalogram"
        )
    }

    for folder in folders.values():

        os.makedirs(
            folder,
            exist_ok=True
        )

    # Save labels for this split
    np.save(
        os.path.join(
            base_dir,
            "labels.npy"
        ),
        y
    )

    # -----------------------------------------------------
    # Generate each sample
    # -----------------------------------------------------

    for i in range(
        X.shape[2]
    ):

        if i % 50 == 0:

            print(
                f"{split_name}: "
                f"{i}/{X.shape[0]}"
            )

        # Full input:
        # (20, 1250)
        sig = X[i]

        # Apply GSO-selected channels:
        # becomes (10, 1250)
        sig_selected = sig[
            selected_indices,
            :
        ]

        save_spectrogram(
            sig_selected,
            os.path.join(
                folders["spec"],
                f"{i}.png"
            )
        )

        save_scalogram(
            sig_selected,
            os.path.join(
                folders["scalo"],
                f"{i}.png"
            )
        )

        save_raw_signal(
            sig_selected,
            os.path.join(
                folders["raw"],
                f"{i}.png"
            )
        )

    print(
        f"✅ {split_name} image generation complete."
    )


# =========================================================
# RUN ALL THREE DATA SPLITS
# =========================================================

generate_split_images(
    "train"
)

generate_split_images("train")

# generate_split_images("val")
# generate_split_images("test")

print(
    "\n================================="
)

print(
    "ALL GSO-SELECTED EEG IMAGES GENERATED"
)

print(
    "================================="
)