"""
train_all_architectures.py
Training pipeline for all 12 CNN architectures on EEG texture images.
Implements transfer learning with configurable hyperparameters.

Optimizers from paper: SGDM, ADAM, RMSPROP
Best result: VGG-16, SGDM, lr=0.0001, batch=32, epochs=20 → 95% accuracy
"""

import argparse
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from cnn_models.architectures.model_factory import CNNModelFactory, MODEL_REGISTRY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CLASS_NAMES = ["fclose", "fopen", "wccw", "wcw"]

# Best hyperparameters from paper (VGG-16 configuration)
DEFAULT_HYPERPARAMS = {
    "optimizer": "sgdm",
    "learning_rate": 0.0001,
    "batch_size": 32,
    "epochs": 20,
    "weight_decay": 1e-4,
    "momentum": 0.9,       # For SGDM
    "train_split": 0.80,
}


def get_data_transforms(input_size: tuple[int, int]) -> dict:
    """
    Data augmentation transforms for training, standard transforms for validation.
    Applied to texture images before feeding to CNN.
    """
    h, w = input_size
    return {
        "train": transforms.Compose([
            transforms.Resize((h + 32, w + 32)),
            transforms.RandomCrop((h, w)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet statistics
                std=[0.229, 0.224, 0.225],
            ),
        ]),
        "val": transforms.Compose([
            transforms.Resize((h, w)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]),
    }


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
    momentum: float = 0.9,
) -> optim.Optimizer:
    """
    Build optimizer by name — mirrors the MATLAB optimizer selection in the paper.

    Optimizers tested in paper: SGDM, ADAM, RMSPROP
    SGDM consistently outperformed others for most architectures.
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_name = optimizer_name.lower()

    if optimizer_name in ["sgdm", "sgd"]:
        return optim.SGD(
            trainable_params,
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True,
        )
    elif optimizer_name == "adam":
        return optim.Adam(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
        )
    elif optimizer_name in ["rmsprop", "rmsprop"]:
        return optim.RMSprop(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=momentum,
            alpha=0.99,
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}. Choose: sgdm, adam, rmsprop")


def load_dataset(
    data_dir: str,
    input_size: tuple[int, int],
    train_split: float = 0.80,
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader, int]:
    """
    Load texture image dataset using PyTorch ImageFolder.
    Performs train/val split matching the paper's ratios.

    Expected directory structure:
    data_dir/
      fclose/  *.png
      fopen/   *.png
      wccw/    *.png
      wcw/     *.png
    """
    transforms_dict = get_data_transforms(input_size)

    full_dataset = datasets.ImageFolder(data_dir, transform=transforms_dict["val"])
    n_total = len(full_dataset)

    if n_total == 0:
        raise ValueError(f"No images found in {data_dir}")

    n_train = int(n_total * train_split)
    n_val = n_total - n_train

    train_dataset, val_dataset = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # Apply training augmentation to train subset
    train_dataset.dataset.transform = transforms_dict["train"]

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=min(4, os.cpu_count() or 1), pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=min(4, os.cpu_count() or 1), pin_memory=True,
    )

    logger.info(f"Dataset: {n_total} images | Train: {n_train} | Val: {n_val}")
    logger.info(f"Classes: {full_dataset.classes}")
    return train_loader, val_loader, n_total


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    architecture: str,
) -> tuple[float, float]:
    """Run one training epoch. Returns (loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(loader):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        # Inception models return aux outputs during training
        if architecture in ["inception_v3", "inception_resnet_v2", "googlenet"]:
            outputs = model(inputs)
            if hasattr(outputs, "logits"):
                main_loss = criterion(outputs.logits, labels)
                if hasattr(outputs, "aux_logits") and outputs.aux_logits is not None:
                    aux_loss = criterion(outputs.aux_logits, labels)
                    loss = main_loss + 0.4 * aux_loss
                else:
                    loss = main_loss
                logits = outputs.logits
            else:
                loss = criterion(outputs, labels)
                logits = outputs
        else:
            logits = model(inputs)
            loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(logits, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float]:
    """Evaluate model on validation set. Returns (loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        if hasattr(outputs, "logits"):
            outputs = outputs.logits
        loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, 100.0 * correct / total


def train_architecture(
    architecture: str,
    data_dir: str,
    hyperparams: Optional[dict] = None,
    output_dir: str = "results/",
    device: Optional[str] = None,
) -> dict:
    """
    Train a single CNN architecture with specified hyperparameters.
    Returns training results dict for logging.
    """
    hp = {**DEFAULT_HYPERPARAMS, **(hyperparams or {})}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    factory = CNNModelFactory(num_classes=4, device=device)
    model, config = factory.create_model(architecture, pretrained=True, freeze_backbone=True)

    # Find correct data directory (texture images sized for this architecture)
    size_dir = f"{config.input_size[0]}x{config.input_size[1]}"
    full_data_dir = os.path.join(data_dir, size_dir)
    if not os.path.isdir(full_data_dir):
        full_data_dir = data_dir  # Fall back to given dir

    try:
        train_loader, val_loader, n_total = load_dataset(
            full_data_dir, config.input_size,
            train_split=hp["train_split"],
            batch_size=hp["batch_size"],
        )
    except Exception as e:
        logger.error(f"Could not load dataset for {architecture}: {e}")
        return {"architecture": architecture, "error": str(e), "val_accuracy": 0.0}

    optimizer = build_optimizer(
        model, hp["optimizer"], hp["learning_rate"],
        hp["weight_decay"], hp.get("momentum", 0.9),
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    logger.info(f"\n{'='*60}")
    logger.info(f"Training: {config.name}")
    logger.info(f"  Optimizer: {hp['optimizer'].upper()} | LR: {hp['learning_rate']} | "
                f"Batch: {hp['batch_size']} | Epochs: {hp['epochs']}")
    logger.info(f"  Train/Val split: {hp['train_split']:.0%}/{1-hp['train_split']:.0%}")
    logger.info(f"{'='*60}")

    history = []
    best_val_acc = 0.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, hp["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, architecture
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            # Save best model weights
            os.makedirs(output_dir, exist_ok=True)
            torch.save(
                model.state_dict(),
                os.path.join(output_dir, f"best_{architecture}.pth")
            )

        logger.info(
            f"Epoch {epoch:>3}/{hp['epochs']} | "
            f"Train: {train_acc:.2f}% (loss={train_loss:.4f}) | "
            f"Val: {val_acc:.2f}% (loss={val_loss:.4f})"
            + (" ← BEST" if epoch == best_epoch else "")
        )

    elapsed_s = time.time() - start_time

    result = {
        "architecture": architecture,
        "name": config.name,
        "n_layers": config.n_layers,
        "n_params_M": config.n_params_millions,
        "input_size": f"{config.input_size[0]}x{config.input_size[1]}",
        "best_val_accuracy": round(best_val_acc, 2),
        "best_epoch": best_epoch,
        "total_epochs": hp["epochs"],
        "elapsed_seconds": round(elapsed_s, 1),
        "hyperparams": hp,
        "history": history,
    }

    logger.info(f"\n{config.name} — Best Validation Accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
    return result


def train_all(
    data_dir: str,
    architectures: Optional[list[str]] = None,
    hyperparams: Optional[dict] = None,
    output_dir: str = "results/",
) -> list[dict]:
    """
    Train all 12 CNN architectures and compile comparative results.
    Mirrors the full benchmarking study from the paper.
    """
    if architectures is None:
        architectures = list(MODEL_REGISTRY.keys())

    all_results = []
    for arch in architectures:
        result = train_architecture(arch, data_dir, hyperparams, output_dir)
        all_results.append(result)

    # Sort by validation accuracy (best first)
    all_results.sort(key=lambda x: x.get("best_val_accuracy", 0), reverse=True)

    # Save results
    results_path = os.path.join(output_dir, "all_architectures_results.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print comparison table
    logger.info("\n" + "=" * 65)
    logger.info("FINAL RESULTS — Architecture Comparison")
    logger.info("=" * 65)
    logger.info(f"{'Architecture':<22} {'Val Accuracy':>14} {'Params (M)':>12} {'Time (s)':>10}")
    logger.info("-" * 65)
    for r in all_results:
        logger.info(
            f"{r['name']:<22} {r.get('best_val_accuracy', 0):>13.2f}% "
            f"{r['n_params_M']:>12.1f} {r.get('elapsed_seconds', 0):>10.1f}"
        )
    logger.info("=" * 65)
    logger.info(f"\nResults saved to {results_path}")

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Train CNN Architectures on EEG Texture Images")
    parser.add_argument("--data-dir", default="data/texture_images/")
    parser.add_argument("--architecture", default="all",
                        help="Architecture key or 'all'. E.g. vgg16, resnet50")
    parser.add_argument("--optimizer", default="sgdm", choices=["sgdm", "adam", "rmsprop"])
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-split", type=float, default=0.80)
    parser.add_argument("--output-dir", default="results/")
    args = parser.parse_args()

    hp = {
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "train_split": args.train_split,
        "weight_decay": 1e-4,
        "momentum": 0.9,
    }

    if args.architecture == "all":
        train_all(args.data_dir, hyperparams=hp, output_dir=args.output_dir)
    else:
        result = train_architecture(
            args.architecture, args.data_dir, hp, args.output_dir
        )
        logger.info(f"Best accuracy: {result.get('best_val_accuracy', 0):.2f}%")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
