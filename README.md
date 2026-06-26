# EEG-Based Deep Learning for Prosthetic Arm Control

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange.svg)](https://pytorch.org/)
[![MATLAB](https://img.shields.io/badge/MATLAB-R2023a-blue.svg)](https://www.mathworks.com/)
[![VGG-16](https://img.shields.io/badge/VGG--16-95%25%20Accuracy-green.svg)](https://arxiv.org/abs/1409.1556)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> An end-to-end pipeline for **non-invasive prosthetic arm control** using real-time EEG signals from hospital subjects. Raw brain electrical activity is converted into **texture images** via MATLAB signal processing, enabling CNN-based classification of 4 hand movement classes. **VGG-16 achieves 95% accuracy** via transfer learning, outperforming 11 other CNN architectures through systematic hyperparameter tuning.

---

## Table of Contents
- [Overview](#overview)
- [Key Results](#key-results)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [EEG Signal Processing Pipeline](#eeg-signal-processing-pipeline)
- [Texture Image Generation](#texture-image-generation)
- [CNN Architectures](#cnn-architectures)
- [Hyperparameter Tuning](#hyperparameter-tuning)
- [Results](#results)
- [Setup & Installation](#setup--installation)
- [Running the Pipeline](#running-the-pipeline)
- [Project Structure](#project-structure)
- [License](#license)

---

## Overview

This project presents a novel approach to prosthetic arm control by transforming raw EEG signals into **texture images** — a visual representation of brain electrical activity — and classifying them using pre-trained CNNs via transfer learning.

**The key innovation:** Rather than analyzing raw EEG waveforms directly, we convert amplitude-time EEG data into texture images (visualizations of numerical signal data). These texture images are then fed into CNNs trained on ImageNet, leveraging deep feature representations learned from natural images to classify motor intent.

**Four arm movement classes:**
| Class | Description | Label |
|-------|-------------|-------|
| `fclose` | Finger close (grip) | 0 |
| `fopen` | Finger open (release) | 1 |
| `wccw` | Wrist counter-clockwise rotation | 2 |
| `wcw` | Wrist clockwise rotation | 3 |

---

## Key Results

| Architecture | Best Accuracy | Optimal Split | Best Optimizer | Parameters (M) |
|-------------|--------------|---------------|----------------|----------------|
| **VGG-16** | **95.00%** | 80:20 | SGDM | 138.0 |
| GoogLeNet | 93.75% | 85:15 | SGDM | 7.1 |
| MobileNet-v2 | 90.00% | 80:20 | SGDM/ADAM | 3.4 |
| ResNet-101 | 85.00% | 80:20 | SGDM | 44.6 |
| DenseNet-201 | 85.71% | 75:25 | SGDM | 20.0 |
| Inception ResNet-v2 | 87.50% | 85:15 | SGDM | 55.9 |
| AlexNet | 84.40% | 70:30 | SGDM | 62.3 |
| Inception-v3 | 84.00% | 60:40 | SGDM | 23.8 |
| ResNet-50 | 81.50% | 85:15 | SGDM | 25.7 |
| ShuffleNet | 81.25% | 70:30 | ADAM | 1.4 |
| Xception | 87.50% | 85:15 | SGDM | 22.9 |
| VGG-19 | 75.00% | 85:15 | RMSPROP | 138.0 |

**VGG-16 best hyperparameter configuration:**
- Train/Test Split: 80:20
- Optimizer: SGDM
- Learning Rate: 0.0001
- Batch Size: 32
- Epochs: 20

---

## Architecture

```
Raw EEG Signals (Hospital Subjects)
         │
         ▼
┌────────────────────────────────┐
│   MATLAB Signal Processing     │
│   • 5 electrodes: C3,C4,CZ,   │
│     FZ,PZ (10-20 system)       │
│   • Sampling rate: 12 kHz      │
│   • 27 subjects × 4 classes    │
│   • 60s per recording          │
└────────────────┬───────────────┘
                 │
                 ▼
┌────────────────────────────────┐
│   Texture Image Generation     │
│   • Amplitude-time → CSV       │
│   • CSV → texture images       │
│   • Resize: 224×224 / 227×227  │
│     / 299×299 (per network)    │
│   • 108 total images (27×4)    │
└────────────────┬───────────────┘
                 │
                 ▼
┌────────────────────────────────┐
│   Transfer Learning (CNN)      │
│   • 12 architectures tested    │
│   • ImageNet pre-trained       │
│   • Fine-tuned on texture imgs │
│   • Grid search hyperparams    │
└────────────────┬───────────────┘
                 │
                 ▼
┌────────────────────────────────┐
│   VGG-16: 95% Accuracy         │
│   4-class hand movement        │
│   classification               │
└────────────────────────────────┘
                 │
                 ▼
        Prosthetic Arm Control Signal
```

---

## Dataset

- **Subjects:** 27 hospital subjects (healthy, strong volunteers)
- **Electrode positions:** C3, C4, CZ, FZ, PZ (standard 10-20 system)
- **Recording duration:** 60 seconds per class per subject
- **Sampling rate:** 12 kHz
- **Sampling length:** 1024 samples
- **Classes:** 4 (fclose, fopen, wccw, wcw)
- **Total images:** 108 (27 images per class)
- **EEG Equipment:** RMS kit (100 ft range)
- **Data format:** CSV files (amplitude-time, exported from MATLAB → Excel)

> **Note:** The dataset contains real EEG signals collected from human subjects under institutional approval. This repository includes only synthetic data generation scripts. Contact the original authors for access to the real dataset.

---

## EEG Signal Processing Pipeline

### Step 1: Signal Acquisition (MATLAB)
EEG signals are recorded from 5 scalp electrodes (C3, C4, CZ, FZ, PZ) using the 10-20 international system. The RMS kit transmits data to MATLAB in real-time at 12 kHz sampling rate.

### Step 2: Artifact Removal
Visual inspection and automated artifact rejection remove:
- EMG contamination (muscle movement)
- EOG artifacts (eye blinks)
- Power line noise (50/60 Hz)

### Step 3: Feature Extraction (MATLAB → CSV)
Amplitude-time features are extracted from cleaned EEG signals and exported to CSV format via MATLAB and Excel.

### Step 4: Texture Image Generation
CSV numerical data is visualized as texture images using MATLAB's resizing functions, producing images at required CNN input sizes.

---

## CNN Architectures

All 12 pre-trained networks are fine-tuned from ImageNet weights using transfer learning:

| Network | Layers | Parameters | Input Size |
|---------|--------|-----------|------------|
| AlexNet | 8 | 62.3M | 227×227 |
| VGG-16 | 16 | 138.0M | 224×224 |
| VGG-19 | 19 | 138.0M | 224×224 |
| GoogLeNet | 22 | 7.1M | 224×224 |
| ResNet-50 | 50 | 25.7M | 224×224 |
| ResNet-101 | 101 | 44.6M | 224×224 |
| MobileNet-v2 | 53 | 3.4M | 224×224 |
| ShuffleNet | 50 | 1.4M | 224×224 |
| Inception ResNet-v2 | 164 | 55.9M | 299×299 |
| Inception-v3 | 48 | 23.8M | 299×299 |
| DenseNet-201 | 201 | 20.0M | 224×224 |
| Xception | 71 | 22.9M | 299×299 |

---

## Hyperparameter Tuning

Grid search over the following hyperparameter space:

| Hyperparameter | Values Tested |
|---------------|---------------|
| Train/Test Split | 60:40, 70:30, 75:25, 80:20, 85:15 |
| Optimizer | SGDM, ADAM, RMSPROP |
| Learning Rate | 0.1, 0.01, 0.001, 0.0001 |
| Batch Size | 10, 32, 64, 128 |
| Epochs | 5, 10, 15, 20 |

Total combinations evaluated: 5 × 3 × 4 × 4 × 5 = **1,200 configurations**

---

## Setup & Installation

```bash
git clone https://github.com/<your-username>/eeg-prosthetic-control.git
cd eeg-prosthetic-control

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

# Generate synthetic EEG data for development/testing
python data/generate_synthetic_eeg.py --n-subjects 27 --output data/

# Run full pipeline
python eeg_processing/preprocessing/eeg_preprocessor.py
python eeg_processing/texture_generation/texture_generator.py
python cnn_models/training/train_all_architectures.py
python hyperparameter_tuning/grid_search/grid_searcher.py
python evaluation/metrics/evaluate_models.py
```

### MATLAB Requirements (for real data pipeline)
- MATLAB R2023a+
- Deep Learning Toolbox
- Computer Vision Toolbox
- Signal Processing Toolbox

---

## Running the Pipeline

```bash
# 1. Preprocess EEG signals
python eeg_processing/preprocessing/eeg_preprocessor.py \
  --input data/raw_eeg/ --output data/processed/

# 2. Generate texture images
python eeg_processing/texture_generation/texture_generator.py \
  --input data/processed/ --output data/texture_images/

# 3. Train a specific architecture
python cnn_models/training/train_all_architectures.py \
  --architecture vgg16 --data-dir data/texture_images/ \
  --epochs 20 --lr 0.0001 --batch-size 32

# 4. Run full grid search
python hyperparameter_tuning/grid_search/grid_searcher.py \
  --architecture all --output results/

# 5. Evaluate and plot results
python evaluation/metrics/evaluate_models.py --results-dir results/
```

---

## Project Structure

```
eeg-prosthetic-control/
├── README.md
├── requirements.txt
├── pyproject.toml
│
├── eeg_processing/
│   ├── preprocessing/
│   │   └── eeg_preprocessor.py        # Signal cleaning, artifact removal
│   ├── texture_generation/
│   │   └── texture_generator.py       # EEG CSV → texture images
│   └── signal_processing/
│       └── feature_extractor.py       # MATLAB-equivalent Python signal features
│
├── cnn_models/
│   ├── architectures/
│   │   └── model_factory.py           # Factory for all 12 CNN architectures
│   ├── transfer_learning/
│   │   └── fine_tuner.py              # Transfer learning wrapper
│   └── training/
│       └── train_all_architectures.py # Training loop for all architectures
│
├── hyperparameter_tuning/
│   ├── grid_search/
│   │   └── grid_searcher.py           # Grid search over all hyperparams
│   └── experiments/
│       └── experiment_tracker.py      # MLflow experiment tracking
│
├── evaluation/
│   ├── metrics/
│   │   └── evaluate_models.py         # Accuracy, confusion matrix, timing
│   └── visualization/
│       └── plot_results.py            # Comparative plots
│
├── data/
│   ├── generate_synthetic_eeg.py      # Synthetic EEG data generator
│   ├── raw_eeg/                       # Raw CSV files from MATLAB/EEG kit
│   ├── texture_images/                # Generated texture images (4 classes)
│   └── processed/                     # Cleaned EEG signals
│
├── utils/
│   └── data_loader.py                 # PyTorch DataLoader for texture images
│
├── configs/
│   └── experiment_config.yaml         # Hyperparameter search space config
│
├── results/
│   └── (grid search results, plots)
│
└── tests/
    ├── test_eeg_preprocessing.py
    └── test_cnn_training.py
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Real-time EEG data collected from human hospital subjects under institutional ethical approval. Synthetic data provided for reproducibility.*

**Publication:** "An Empirical Analysis of Convolutional Neural Network Architectures for Prosthetic Arm Control Using Texture Images from EEG Signals" — IEEE Access (under review)
