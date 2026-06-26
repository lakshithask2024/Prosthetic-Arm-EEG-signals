"""
eeg_preprocessor.py
EEG signal preprocessing pipeline — Python equivalent of the MATLAB preprocessing
described in the paper. Handles artifact removal, filtering, and segmentation.

Paper: "An Empirical Analysis of CNN Architectures for Prosthetic Arm Control
        Using Texture Images from EEG Signals"
Electrode positions: C3, C4, CZ, FZ, PZ (10-20 system)
Sampling rate: 12 kHz
"""

import argparse
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Signal processing constants
SAMPLING_RATE_HZ = 12_000
ELECTRODES = ["C3", "C4", "CZ", "FZ", "PZ"]
NOTCH_FREQ_HZ = 50.0        # Power line noise (India: 50 Hz)
BANDPASS_LOW_HZ = 0.5       # High-pass cutoff (remove DC drift)
BANDPASS_HIGH_HZ = 100.0    # Low-pass cutoff (anti-aliasing)
ARTIFACT_THRESHOLD_UV = 100  # Reject samples exceeding ±100 μV


class EEGPreprocessor:
    """
    Preprocesses raw EEG signals collected from hospital subjects.

    Pipeline mirrors the MATLAB preprocessing described in the paper:
    1. Load raw CSV (amplitude-time data from MATLAB/Excel export)
    2. Apply bandpass filter (0.5 - 100 Hz)
    3. Apply notch filter (50 Hz, power line noise)
    4. Artifact rejection (threshold + visual inspection equivalent)
    5. Normalize to zero-mean, unit-variance
    6. Export cleaned signals for texture image generation

    Parameters:
        sampling_rate: EEG acquisition rate (Hz) — 12,000 Hz in paper
        bandpass_low: High-pass filter cutoff (Hz) — removes DC drift
        bandpass_high: Low-pass filter cutoff (Hz) — removes high-freq noise
        notch_freq: Notch filter center frequency (Hz) — removes power line
        artifact_threshold: Rejection threshold in μV
    """

    def __init__(
        self,
        sampling_rate: int = SAMPLING_RATE_HZ,
        bandpass_low: float = BANDPASS_LOW_HZ,
        bandpass_high: float = BANDPASS_HIGH_HZ,
        notch_freq: float = NOTCH_FREQ_HZ,
        artifact_threshold: float = ARTIFACT_THRESHOLD_UV,
    ):
        self.fs = sampling_rate
        self.bandpass_low = bandpass_low
        self.bandpass_high = bandpass_high
        self.notch_freq = notch_freq
        self.artifact_threshold = artifact_threshold

        # Design filters once at init (reuse across signals)
        self._bandpass_sos = self._design_bandpass_filter()
        self._notch_b, self._notch_a = self._design_notch_filter()

    def _design_bandpass_filter(self) -> np.ndarray:
        """
        4th-order Butterworth bandpass filter (0.5–100 Hz).
        Using SOS form for numerical stability (critical for float32 EEG data).
        """
        nyq = self.fs / 2.0
        low = self.bandpass_low / nyq
        high = self.bandpass_high / nyq
        sos = scipy_signal.butter(4, [low, high], btype="bandpass", output="sos")
        return sos

    def _design_notch_filter(self) -> tuple[np.ndarray, np.ndarray]:
        """
        IIR notch filter at 50 Hz (power line interference, India).
        Quality factor Q=30 gives a narrow notch to minimize signal distortion.
        """
        b, a = scipy_signal.iirnotch(self.notch_freq, Q=30, fs=self.fs)
        return b, a

    def apply_bandpass(self, signal_uv: np.ndarray) -> np.ndarray:
        """Apply zero-phase bandpass filter (forward-backward SOS filtering)."""
        return scipy_signal.sosfiltfilt(self._bandpass_sos, signal_uv)

    def apply_notch(self, signal_uv: np.ndarray) -> np.ndarray:
        """Apply zero-phase notch filter at 50 Hz."""
        return scipy_signal.filtfilt(self._notch_b, self._notch_a, signal_uv)

    def reject_artifacts(
        self,
        signal_uv: np.ndarray,
        method: str = "threshold",
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Artifact rejection — removes samples with amplitude exceeding threshold.

        In the paper, artifact rejection is performed via visual inspection in MATLAB.
        Here we implement automated threshold-based rejection as a Python equivalent.

        Args:
            signal_uv: Raw signal in microvolts
            method: "threshold" or "iqr"

        Returns:
            (clean_signal, artifact_mask): Cleaned signal and boolean mask
              where True = artifact detected
        """
        if method == "threshold":
            artifact_mask = np.abs(signal_uv) > self.artifact_threshold
        elif method == "iqr":
            q1, q3 = np.percentile(signal_uv, [25, 75])
            iqr = q3 - q1
            artifact_mask = (signal_uv < q1 - 3 * iqr) | (signal_uv > q3 + 3 * iqr)
        else:
            raise ValueError(f"Unknown artifact rejection method: {method}")

        # Interpolate over artifact regions (linear interpolation)
        clean_signal = signal_uv.copy()
        artifact_indices = np.where(artifact_mask)[0]

        if len(artifact_indices) > 0:
            good_indices = np.where(~artifact_mask)[0]
            if len(good_indices) > 1:
                clean_signal[artifact_indices] = np.interp(
                    artifact_indices, good_indices, signal_uv[good_indices]
                )

        artifact_pct = artifact_mask.mean() * 100
        if artifact_pct > 10:
            logger.warning(f"High artifact rate: {artifact_pct:.1f}% of samples flagged")

        return clean_signal, artifact_mask

    def normalize(self, signal_uv: np.ndarray) -> np.ndarray:
        """
        Z-score normalization: zero-mean, unit-variance.
        Applied per-electrode to account for electrode impedance differences.
        """
        mean = np.mean(signal_uv)
        std = np.std(signal_uv)
        if std < 1e-8:
            logger.warning("Signal std ≈ 0 — possible flat channel. Returning zeros.")
            return np.zeros_like(signal_uv)
        return (signal_uv - mean) / std

    def process_single_channel(
        self,
        raw_signal: np.ndarray,
        electrode_name: str = "",
    ) -> dict:
        """
        Full preprocessing pipeline for a single EEG channel.

        Returns dict with:
        - processed: Cleaned, filtered, normalized signal
        - artifact_mask: Boolean mask of detected artifacts
        - artifact_pct: Percentage of samples flagged as artifacts
        - snr_db: Estimated signal-to-noise ratio in dB
        """
        # Step 1: Bandpass filter
        filtered = self.apply_bandpass(raw_signal)

        # Step 2: Notch filter (50 Hz power line)
        filtered = self.apply_notch(filtered)

        # Step 3: Artifact rejection
        clean, artifact_mask = self.reject_artifacts(filtered)

        # Step 4: Normalize
        normalized = self.normalize(clean)

        # Step 5: Compute SNR estimate
        signal_power = np.mean(filtered ** 2)
        noise_power = np.mean((raw_signal - filtered) ** 2)
        snr_db = 10 * np.log10(signal_power / (noise_power + 1e-10))

        return {
            "processed": normalized,
            "artifact_mask": artifact_mask,
            "artifact_pct": artifact_mask.mean() * 100,
            "snr_db": snr_db,
            "electrode": electrode_name,
        }

    def process_csv_file(
        self,
        csv_path: str,
        output_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Process a full multi-channel EEG CSV file (MATLAB export format).

        Input CSV columns: [C3, C4, CZ, FZ, PZ, time_s, class, class_label, subject_id]
        Output CSV: same structure but with preprocessed signal values.
        """
        logger.info(f"Processing: {csv_path}")
        df = pd.read_csv(csv_path)

        metadata_cols = [c for c in df.columns if c not in ELECTRODES]
        result_df = df[metadata_cols].copy()

        total_artifacts = 0
        for elec in ELECTRODES:
            if elec not in df.columns:
                logger.warning(f"Electrode {elec} not found in {csv_path}")
                continue

            channel_result = self.process_single_channel(
                raw_signal=df[elec].values,
                electrode_name=elec,
            )
            result_df[elec] = channel_result["processed"]
            total_artifacts += channel_result["artifact_pct"]

            logger.debug(
                f"  {elec}: artifact={channel_result['artifact_pct']:.1f}%, "
                f"SNR={channel_result['snr_db']:.1f}dB"
            )

        avg_artifact_pct = total_artifacts / len(ELECTRODES)
        logger.info(
            f"  → Avg artifact rate: {avg_artifact_pct:.1f}% | "
            f"Output: {len(result_df):,} samples"
        )

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            result_df.to_csv(output_path, index=False)

        return result_df

    def process_dataset(self, input_dir: str, output_dir: str) -> dict:
        """
        Process all subject CSV files in a directory.
        Mirrors the complete MATLAB preprocessing workflow from the paper.
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        csv_files = list(input_path.rglob("*.csv"))
        logger.info(f"Found {len(csv_files)} CSV files to process")

        stats = {"processed": 0, "errors": 0, "total_artifacts_pct": 0}

        for csv_file in csv_files:
            try:
                # Preserve directory structure
                rel_path = csv_file.relative_to(input_path)
                out_file = output_path / rel_path
                out_file.parent.mkdir(parents=True, exist_ok=True)

                self.process_csv_file(str(csv_file), str(out_file))
                stats["processed"] += 1
            except Exception as e:
                logger.error(f"Error processing {csv_file}: {e}")
                stats["errors"] += 1

        logger.info(
            f"Processing complete: {stats['processed']} files processed, "
            f"{stats['errors']} errors"
        )
        return stats

    def compute_power_spectral_density(
        self, signal_uv: np.ndarray, freq_bands: Optional[dict] = None
    ) -> dict:
        """
        Compute PSD for visualization and band-power feature extraction.
        Uses Welch's method for robust spectral estimation.
        """
        freqs, psd = scipy_signal.welch(
            signal_uv,
            fs=self.fs,
            nperseg=min(len(signal_uv), 4096),
            noverlap=None,
        )

        freq_bands = freq_bands or {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "mu": (8, 12),
            "beta": (13, 30),
            "gamma": (30, 100),
        }

        band_powers = {}
        for band_name, (low, high) in freq_bands.items():
            mask = (freqs >= low) & (freqs <= high)
            band_powers[band_name] = np.trapz(psd[mask], freqs[mask])

        return {"freqs": freqs, "psd": psd, "band_powers": band_powers}


def main():
    parser = argparse.ArgumentParser(description="EEG Signal Preprocessor")
    parser.add_argument("--input", default="data/raw_eeg/", help="Input directory with raw CSVs")
    parser.add_argument("--output", default="data/processed/", help="Output directory for cleaned CSVs")
    parser.add_argument("--sampling-rate", type=int, default=SAMPLING_RATE_HZ)
    parser.add_argument("--notch-freq", type=float, default=NOTCH_FREQ_HZ)
    args = parser.parse_args()

    preprocessor = EEGPreprocessor(
        sampling_rate=args.sampling_rate,
        notch_freq=args.notch_freq,
    )
    preprocessor.process_dataset(args.input, args.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
