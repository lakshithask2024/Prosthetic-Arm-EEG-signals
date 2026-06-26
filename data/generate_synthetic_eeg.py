"""
generate_synthetic_eeg.py
Generates synthetic EEG signal data mimicking the real hospital dataset:
 - 27 subjects
 - 4 hand movement classes (fclose, fopen, wccw, wcw)
 - 5 electrodes (C3, C4, CZ, FZ, PZ)
 - 12 kHz sampling rate, 60s recordings → 720,000 samples per recording
 - Output: CSV files in MATLAB export format (amplitude-time)

Run: python data/generate_synthetic_eeg.py --n-subjects 27 --output data/raw_eeg/
"""

import argparse
import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# EEG acquisition parameters (from paper)
SAMPLING_RATE_HZ = 12_000        # 12 kHz
RECORDING_DURATION_S = 60        # 60 seconds per trial
N_SAMPLES = SAMPLING_RATE_HZ * RECORDING_DURATION_S  # 720,000 samples
ELECTRODES = ["C3", "C4", "CZ", "FZ", "PZ"]

# Movement classes
CLASSES = {
    "fclose": 0,   # Finger close (grip)
    "fopen":  1,   # Finger open (release)
    "wccw":   2,   # Wrist counter-clockwise
    "wcw":    3,   # Wrist clockwise
}

# Frequency bands of interest for motor imagery EEG
ALPHA_BAND = (8, 13)    # Hz — alpha rhythm
BETA_BAND  = (13, 30)   # Hz — beta rhythm (motor execution)
MU_BAND    = (8, 12)    # Hz — mu rhythm (motor imagery, suppressed during movement)


def generate_eeg_signal(
    movement_class: str,
    electrode: str,
    n_samples: int,
    sampling_rate: int,
    noise_level: float = 0.3,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate synthetic EEG signal for a given movement class and electrode.

    Strategy:
    - Base signal: mixture of alpha and beta frequency components
    - Class-specific modulation: each movement class suppresses/enhances
      different frequency bands at different electrode positions
    - Realistic noise: 1/f (pink noise) + Gaussian white noise
    - Amplitude range: ±50 μV (realistic EEG amplitude)
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, n_samples / sampling_rate, n_samples)

    # Class-specific spectral signatures (motor imagery creates event-related
    # desynchronization/synchronization patterns — ERD/ERS)
    class_params = {
        "fclose": {"mu_power": 0.3, "beta_power": 0.8, "alpha_shift": 1.5},
        "fopen":  {"mu_power": 0.2, "beta_power": 0.9, "alpha_shift": 1.2},
        "wccw":   {"mu_power": 0.5, "beta_power": 0.6, "alpha_shift": 2.0},
        "wcw":    {"mu_power": 0.4, "beta_power": 0.7, "alpha_shift": 1.8},
    }
    params = class_params[movement_class]

    # Electrode-specific spatial weights (C3/C4 are contralateral motor channels)
    electrode_weights = {
        "C3": {"motor": 1.2, "central": 0.8},
        "C4": {"motor": 1.1, "central": 0.8},
        "CZ": {"motor": 0.9, "central": 1.0},
        "FZ": {"motor": 0.5, "central": 1.1},
        "PZ": {"motor": 0.4, "central": 0.9},
    }
    elec = electrode_weights[electrode]

    # Mu rhythm (8-12 Hz) — suppressed during motor imagery
    mu_freq = rng.uniform(MU_BAND[0], MU_BAND[1])
    mu_component = (
        params["mu_power"] * elec["motor"]
        * np.sin(2 * np.pi * mu_freq * t + rng.uniform(0, 2 * np.pi))
    )

    # Beta rhythm (13-30 Hz) — enhanced during motor execution
    beta_freq = rng.uniform(BETA_BAND[0], min(BETA_BAND[1], 25))
    beta_component = (
        params["beta_power"] * elec["central"]
        * np.sin(2 * np.pi * beta_freq * t + rng.uniform(0, 2 * np.pi))
    )

    # Alpha background (8-13 Hz)
    alpha_freq = rng.uniform(ALPHA_BAND[0], ALPHA_BAND[1])
    alpha_component = (
        0.6 * params["alpha_shift"]
        * np.sin(2 * np.pi * alpha_freq * t + rng.uniform(0, 2 * np.pi))
    )

    # 1/f pink noise (realistic neural background)
    white_noise = rng.normal(0, 1, n_samples)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sampling_rate)
    freqs[0] = 1e-10  # Avoid division by zero
    pink_filter = 1.0 / np.sqrt(freqs)
    pink_noise = np.fft.irfft(np.fft.rfft(white_noise) * pink_filter, n=n_samples)
    pink_noise = pink_noise / np.std(pink_noise) * noise_level

    # Combine components and scale to realistic EEG amplitude (±50 μV)
    signal = mu_component + beta_component + alpha_component + pink_noise
    signal = signal / np.max(np.abs(signal)) * 50.0  # Normalize to ±50 μV

    # Add occasional artifact spikes (realistic)
    n_artifacts = rng.integers(0, 5)
    for _ in range(n_artifacts):
        spike_pos = rng.integers(0, n_samples)
        spike_width = rng.integers(10, 100)
        spike_amp = rng.uniform(60, 150) * rng.choice([-1, 1])
        start = max(0, spike_pos - spike_width // 2)
        end = min(n_samples, spike_pos + spike_width // 2)
        signal[start:end] += spike_amp * np.hanning(end - start)

    return signal


def generate_subject_data(
    subject_id: int,
    output_dir: str,
    n_samples: int = N_SAMPLES,
    sampling_rate: int = SAMPLING_RATE_HZ,
) -> None:
    """
    Generate and save all 4 class recordings for a single subject.
    Output format mirrors MATLAB CSV export: columns = electrodes, rows = samples.
    """
    subject_dir = Path(output_dir) / f"subject_{subject_id:02d}"
    subject_dir.mkdir(parents=True, exist_ok=True)

    for class_name, class_label in CLASSES.items():
        seed = subject_id * 100 + class_label

        # Generate multi-channel EEG (one column per electrode)
        data = {}
        for elec in ELECTRODES:
            data[elec] = generate_eeg_signal(
                movement_class=class_name,
                electrode=elec,
                n_samples=n_samples,
                sampling_rate=sampling_rate,
                seed=seed,
            )

        df = pd.DataFrame(data)
        df.index.name = "sample"
        df["time_s"] = np.linspace(0, n_samples / sampling_rate, n_samples)
        df["class"] = class_name
        df["class_label"] = class_label
        df["subject_id"] = subject_id

        # Save as CSV (MATLAB export format)
        csv_path = subject_dir / f"{class_name}_subject{subject_id:02d}.csv"
        df.to_csv(csv_path, index=False)

    logger.info(f"  Subject {subject_id:02d}: 4 class recordings saved → {subject_dir}")


def main():
    parser = argparse.ArgumentParser(description="Synthetic EEG Data Generator")
    parser.add_argument("--n-subjects", type=int, default=27)
    parser.add_argument("--output", default="data/raw_eeg/")
    parser.add_argument("--sampling-rate", type=int, default=12_000)
    parser.add_argument("--duration-seconds", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    n_samples = args.sampling_rate * args.duration_seconds
    os.makedirs(args.output, exist_ok=True)

    logger.info(f"Generating synthetic EEG data:")
    logger.info(f"  Subjects:      {args.n_subjects}")
    logger.info(f"  Classes:       {list(CLASSES.keys())}")
    logger.info(f"  Electrodes:    {ELECTRODES}")
    logger.info(f"  Sampling rate: {args.sampling_rate} Hz")
    logger.info(f"  Duration:      {args.duration_seconds}s ({n_samples:,} samples/recording)")
    logger.info(f"  Total files:   {args.n_subjects * len(CLASSES)}")
    logger.info(f"  Output:        {args.output}")

    np.random.seed(args.seed)
    for subject_id in range(1, args.n_subjects + 1):
        generate_subject_data(
            subject_id=subject_id,
            output_dir=args.output,
            n_samples=n_samples,
            sampling_rate=args.sampling_rate,
        )

    logger.info(f"\nDone. {args.n_subjects * len(CLASSES)} CSV files generated in {args.output}")


if __name__ == "__main__":
    main()
