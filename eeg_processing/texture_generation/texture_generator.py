"""
texture_generator.py
Converts preprocessed EEG amplitude-time CSV data into texture images.

This is the novel contribution of the paper: transforming numerical EEG data
into visual texture representations that CNNs can classify with high accuracy.

The texture images capture spatial patterns and structural details from the
EEG signal that provide additional discriminative information beyond raw signal analysis.

Input sizes generated (matching each pretrained network's requirements):
  224×224 — VGG-16, VGG-19, GoogLeNet, ResNet-50/101, MobileNet-v2, ShuffleNet, DenseNet-201
  227×227 — AlexNet
  299×299 — Inception ResNet-v2, Inception-v3, Xception
  331×331 — (extended testing)
"""

import argparse
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Electrodes from paper
ELECTRODES = ["C3", "C4", "CZ", "FZ", "PZ"]

# Target image sizes per CNN architecture (from paper Table I)
IMAGE_SIZES = {
    "alexnet":             (227, 227),
    "vgg16":               (224, 224),
    "vgg19":               (224, 224),
    "googlenet":           (224, 224),
    "resnet50":            (224, 224),
    "resnet101":           (224, 224),
    "mobilenet_v2":        (224, 224),
    "shufflenet":          (224, 224),
    "inception_resnet_v2": (299, 299),
    "inception_v3":        (299, 299),
    "densenet201":         (224, 224),
    "xception":            (299, 299),
}

# All unique image sizes to generate (avoid duplicate processing)
UNIQUE_SIZES = sorted(set(IMAGE_SIZES.values()))

CLASS_NAMES = ["fclose", "fopen", "wccw", "wcw"]


class TextureImageGenerator:
    """
    Converts EEG amplitude-time CSV data into texture images.

    The key methodology from the paper:
    1. EEG signals are collected as amplitude-time data (CSV from MATLAB/DAQ)
    2. The numerical data is visualized as a 2D texture image
    3. The texture captures statistical patterns in the EEG signal
    4. These images are resized to match each CNN's input requirements

    Three texture generation methods are implemented:
    - "amplitude_map": Direct amplitude-to-pixel mapping (paper's primary method)
    - "spectrogram": Short-time Fourier transform visualization
    - "recurrence_plot": Recurrence plot of the signal trajectory
    """

    def __init__(
        self,
        method: str = "amplitude_map",
        colormap: str = "viridis",
    ):
        self.method = method
        self.colormap = colormap
        self._colormaps = self._build_colormaps()

    def _build_colormaps(self) -> dict:
        """Build simple colormap lookup tables."""
        # Viridis-like colormap (purple → blue → green → yellow)
        n = 256
        viridis = np.zeros((n, 3), dtype=np.uint8)
        for i in range(n):
            t = i / (n - 1)
            viridis[i] = [
                int(max(0, min(255, 68 + t * (253 - 68)))),
                int(max(0, min(255, 1 + t * (231 - 1)))),
                int(max(0, min(255, 84 + (1 - t) * (84 - 37)))),
            ]
        return {"viridis": viridis}

    def _apply_colormap(self, normalized_2d: np.ndarray) -> np.ndarray:
        """Apply a colormap to a [0,1] 2D array, returning an RGB image."""
        indices = (normalized_2d * 255).astype(np.uint8)
        if self.colormap in self._colormaps:
            rgb = self._colormaps[self.colormap][indices]
        else:
            # Grayscale fallback
            gray = indices[:, :, np.newaxis]
            rgb = np.concatenate([gray, gray, gray], axis=-1)
        return rgb

    def eeg_to_amplitude_texture(
        self,
        eeg_data: np.ndarray,
        target_size: tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        """
        Primary method (paper): Convert EEG amplitude-time data to texture image.

        The EEG signal (shape: n_samples × n_electrodes) is reshaped into a 2D
        grid and visualized as a colored texture. This mirrors the MATLAB
        visualization described in the paper where numerical CSV data is
        "natively stored and resized using MATLAB resizing technique."

        Args:
            eeg_data: Array of shape (n_samples, n_electrodes)
            target_size: (height, width) in pixels

        Returns:
            RGB image array of shape (height, width, 3)
        """
        H, W = target_size
        n_samples, n_electrodes = eeg_data.shape

        # Tile electrodes horizontally to form a 2D representation
        # Shape: (time_blocks, electrodes × features)
        target_pixels = H * W
        block_size = max(1, n_samples // H)

        # Reshape signal into HxW grid
        # Each row = one time block, columns = electrode amplitudes tiled to width
        texture_2d = np.zeros((H, W), dtype=np.float32)

        for h_idx in range(H):
            start = h_idx * block_size
            end = min(start + block_size, n_samples)
            if start >= n_samples:
                break

            block = eeg_data[start:end, :]  # (block_size, n_electrodes)

            # Statistical features per electrode in this block
            features = np.concatenate([
                np.mean(block, axis=0),      # Mean amplitude per electrode
                np.std(block, axis=0),       # Std amplitude per electrode
                np.max(block, axis=0),       # Max amplitude
                np.min(block, axis=0),       # Min amplitude
            ])  # Length: 4 × n_electrodes = 20 features

            # Tile features to fill the width
            tiled = np.tile(features, (W // len(features)) + 1)[:W]
            texture_2d[h_idx, :] = tiled

        # Normalize to [0, 1]
        t_min, t_max = texture_2d.min(), texture_2d.max()
        if t_max > t_min:
            texture_2d = (texture_2d - t_min) / (t_max - t_min)

        # Apply colormap
        rgb_image = self._apply_colormap(texture_2d)
        return rgb_image

    def eeg_to_spectrogram_texture(
        self,
        eeg_data: np.ndarray,
        target_size: tuple[int, int] = (224, 224),
        fs: int = 12_000,
    ) -> np.ndarray:
        """
        Alternative method: Short-Time Fourier Transform spectrogram texture.
        Captures time-frequency structure of EEG signals.
        Uses C3 electrode (contralateral motor channel) as primary channel.
        """
        from scipy import signal as scipy_signal

        H, W = target_size
        primary_channel = eeg_data[:, 0]  # C3 (first electrode)

        # Compute STFT
        nperseg = min(len(primary_channel) // 10, 256)
        freqs, times, Zxx = scipy_signal.stft(
            primary_channel,
            fs=fs,
            nperseg=nperseg,
            noverlap=nperseg // 2,
        )

        # Use magnitude of STFT (log scale for better contrast)
        spec = np.log1p(np.abs(Zxx))

        # Resize to target dimensions using PIL
        spec_img = Image.fromarray(
            ((spec - spec.min()) / (spec.max() - spec.min() + 1e-8) * 255).astype(np.uint8)
        )
        spec_resized = spec_img.resize((W, H), Image.BILINEAR)
        spec_array = np.array(spec_resized).astype(np.float32) / 255.0

        rgb_image = self._apply_colormap(spec_array)
        return rgb_image

    def generate_from_csv(
        self,
        csv_path: str,
        output_dir: str,
        target_size: tuple[int, int] = (224, 224),
        subject_id: Optional[int] = None,
        class_name: Optional[str] = None,
    ) -> str:
        """
        Generate a texture image from a single EEG CSV file.

        Args:
            csv_path: Path to preprocessed EEG CSV
            output_dir: Directory to save the texture image
            target_size: (H, W) pixel dimensions
            subject_id: Subject identifier (used in filename)
            class_name: Movement class name (used in output subfolder)

        Returns:
            Path to the generated image file
        """
        df = pd.read_csv(csv_path)
        electrode_cols = [c for c in ELECTRODES if c in df.columns]
        eeg_data = df[electrode_cols].values.astype(np.float32)

        # Generate texture image
        if self.method == "amplitude_map":
            rgb_array = self.eeg_to_amplitude_texture(eeg_data, target_size)
        elif self.method == "spectrogram":
            rgb_array = self.eeg_to_spectrogram_texture(eeg_data, target_size)
        else:
            raise ValueError(f"Unknown texture method: {self.method}")

        # Save image
        class_dir = Path(output_dir) / (class_name or "unknown")
        class_dir.mkdir(parents=True, exist_ok=True)

        size_tag = f"{target_size[0]}x{target_size[1]}"
        subj_tag = f"_s{subject_id:02d}" if subject_id is not None else ""
        img_filename = f"{class_name}{subj_tag}_{size_tag}.png"
        img_path = class_dir / img_filename

        Image.fromarray(rgb_array).save(str(img_path))
        return str(img_path)

    def generate_dataset(
        self,
        input_dir: str,
        output_base_dir: str,
        target_sizes: Optional[list[tuple[int, int]]] = None,
    ) -> dict:
        """
        Generate texture images for all subjects and classes.
        Output structure mirrors ImageFolder format for PyTorch DataLoader.

        Output structure:
        output_base_dir/
          224x224/
            fclose/  subject01_s01.png, subject02_s02.png, ...
            fopen/
            wccw/
            wcw/
          227x227/
            fclose/  ...
          299x299/
            ...

        Paper reports 108 total images (27 subjects × 4 classes).
        """
        target_sizes = target_sizes or UNIQUE_SIZES

        input_path = Path(input_dir)
        csv_files = list(input_path.rglob("*.csv"))
        logger.info(f"Found {len(csv_files)} CSV files")

        stats = {"generated": 0, "errors": 0}

        for csv_file in csv_files:
            # Parse subject_id and class_name from filename
            # Expected filename format: {class_name}_subject{id:02d}.csv
            stem = csv_file.stem
            parts = stem.split("_subject")
            if len(parts) != 2:
                logger.warning(f"Could not parse filename: {csv_file.name}")
                continue

            class_name = parts[0]
            try:
                subject_id = int(parts[1])
            except ValueError:
                subject_id = 0

            if class_name not in CLASS_NAMES:
                logger.warning(f"Unknown class in filename: {class_name}")
                continue

            # Generate texture at each required image size
            for target_size in target_sizes:
                size_str = f"{target_size[0]}x{target_size[1]}"
                output_dir = os.path.join(output_base_dir, size_str)

                try:
                    img_path = self.generate_from_csv(
                        csv_path=str(csv_file),
                        output_dir=output_dir,
                        target_size=target_size,
                        subject_id=subject_id,
                        class_name=class_name,
                    )
                    stats["generated"] += 1
                except Exception as e:
                    logger.error(f"Error generating texture from {csv_file}: {e}")
                    stats["errors"] += 1

        logger.info(
            f"Texture generation complete: {stats['generated']} images generated, "
            f"{stats['errors']} errors"
        )
        return stats


def main():
    parser = argparse.ArgumentParser(description="EEG → Texture Image Generator")
    parser.add_argument("--input", default="data/processed/", help="Preprocessed EEG CSVs")
    parser.add_argument("--output", default="data/texture_images/", help="Output image directory")
    parser.add_argument("--method", default="amplitude_map",
                        choices=["amplitude_map", "spectrogram"])
    parser.add_argument("--sizes", nargs="+", default=["224x224", "227x227", "299x299"],
                        help="Target image sizes, e.g. 224x224 299x299")
    args = parser.parse_args()

    target_sizes = []
    for size_str in args.sizes:
        h, w = map(int, size_str.split("x"))
        target_sizes.append((h, w))

    generator = TextureImageGenerator(method=args.method)
    generator.generate_dataset(args.input, args.output, target_sizes=target_sizes)


if __name__ == "__main__":
    main()
