# EEG Seizure Classification: Signal Processing and GSO-Based Channel Selection

## Project Overview

This repository contains a Python-based EEG signal-processing pipeline developed to support multiclass epileptic seizure classification using machine learning and deep learning.

The pipeline includes EEG preprocessing, segmentation, dataset preparation, recording-level data splitting, Glider Snake Optimizer (GSO)-inspired channel selection, and conversion of EEG signals into image representations.

The generated representations are intended for subsequent CNN–Mamba-based seizure classification experiments.

## Research Objectives

- Develop a reproducible EEG preprocessing and data preparation workflow.
- Prepare EEG recordings for seven-class seizure classification.
- Reduce EEG channel dimensionality using GSO-inspired optimisation.
- Generate raw EEG images, spectrograms and scalograms.
- Support subsequent multimodal deep-learning experiments.

## EEG Processing Pipeline

```text
EEG recordings and annotations
          |
          v
Channel verification and EDF organisation
          |
          v
Bipolar EEG signal construction
          |
          v
Five-second window segmentation
          |
          v
Bandpass and notch filtering
          |
          v
Recording-level train/validation/test split
          |
          v
GSO-inspired channel selection
          |
          v
Raw EEG / Spectrogram / Scalogram images
          |
          v
CNN–Mamba classification (subsequent stage)
```

## Dataset Preparation

The pipeline processes seven seizure categories:

| Label | Class |
|---|---|
| 0 | absz |
| 1 | cpsz |
| 2 | fnsz |
| 3 | gnsz |
| 4 | mysz |
| 5 | tcsz |
| 6 | tnsz |

The prepared dataset contains 8,875 five-second EEG windows from 102 recording groups, each represented using 20 bipolar channels and 1,250 time samples.

The dataset is partitioned by recording group to avoid placing windows from the same recording into multiple subsets.

| Split | Windows | Recordings |
|---|---:|---:|
| Training | 6,210 | 69 |
| Validation | 1,330 | 16 |
| Test | 1,335 | 17 |

The split is recording-independent, but patient independence has not been established. The validation subset does not contain the `mysz` class because only two recordings were available for that class.

## GSO-Inspired EEG Channel Selection

A binary adaptation inspired by the Glider Snake Optimizer is used to identify informative EEG channels.

The optimisation uses statistical EEG features and a Random Forest surrogate classifier. Candidate channel subsets are evaluated using validation macro-F1 and a channel-count penalty.

### Channel Selection Results

| Metric | Result |
|---|---:|
| Original channels | 20 |
| Selected channels | 10 |
| Channel reduction | 50% |
| Best surrogate validation macro-F1 | 0.9108 |
| Best fitness | 0.10974 |

Selected bipolar channels:

```text
T3-T5
T5-O1
T4-T6
T6-O2
C3-CZ
C4-T4
FP1-F3
P3-O1
C4-P4
P4-O2
```

The reported macro-F1 is the validation performance of the surrogate classifier used for channel selection. It is not the performance of the final CNN–Mamba classifier or an independent test-set result.

The optimiser is a study-specific adaptation and should not be interpreted as an exact implementation of the original published GSO algorithm.

## EEG Image Representations

Three representations are generated from the selected EEG channels:

**Raw EEG images:** Vertically offset EEG waveforms showing the temporal behaviour of selected bipolar channels.

**Spectrograms:** Short-time Fourier transform representations showing time-frequency characteristics.

**Scalograms:** Continuous wavelet transform representations capturing time-frequency patterns at different scales.

Each representation is generated separately for the training, validation and test partitions.

## Technologies

Python, NumPy, SciPy, PyWavelets, Matplotlib, scikit-learn and MNE (for EDF processing).

## Reproducibility and Data Availability

Raw EEG recordings, processed NumPy arrays, generated images and trained model checkpoints are excluded from this repository.

Dataset access and usage are subject to the original data providers' terms.

The source code requires appropriate EEG recordings and annotations to reproduce the complete preprocessing pipeline. Local dataset paths may need to be configured before execution.

## Limitations and Future Work

- Verify patient-independent splitting where patient identifiers are available.
- Investigate the effects of class imbalance and limited recordings for rare seizure classes.
- Compare GSO-selected channels with all-channel and alternative feature-selection baselines.
- Integrate the selected representations with CNN–Mamba models.
- Evaluate the final model on the held-out test partition.

## Research Reference

El-kenawy et al. (2026). *Glider snake optimizer (GSO): a nature-inspired metaheuristic algorithm for global and engineering optimization problems.* Artificial Intelligence Review.

https://doi.org/10.1007/s10462-026-11504-x

## Project Status

Research prototype. The preprocessing, data-splitting and GSO channel-selection stages have been executed. Final deep-learning classification results are not reported in this repository.