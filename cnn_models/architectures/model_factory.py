"""
model_factory.py
Factory class for all 12 pretrained CNN architectures benchmarked in the paper.
All models use ImageNet pretrained weights with transfer learning (fine-tuning).

Paper Table I: Key Attributes of Pretrained Networks
Architecture    | Layers | Parameters (M) | Input Size
AlexNet         |   8    |   62.30        | 227×227
VGG-16          |  16    |  138.00        | 224×224  ← Best: 95% accuracy
VGG-19          |  19    |  138.00        | 224×224
GoogLeNet       |  22    |    7.10        | 224×224
ResNet-50       |  50    |   25.70        | 224×224
ResNet-101      | 101    |   44.60        | 224×224
MobileNet-v2    |  53    |    3.40        | 224×224
ShuffleNet      |  50    |    1.40        | 224×224
Inception ResNet| 164    |   55.90        | 299×299
Inception-v3    |  48    |   23.80        | 299×299
DenseNet-201    | 201    |   20.00        | 224×224
Xception        |  71    |   22.90        | 299×299
"""

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as models

logger = logging.getLogger(__name__)

NUM_CLASSES = 4  # fclose, fopen, wccw, wcw


@dataclass
class ModelConfig:
    """Configuration for each pretrained CNN architecture."""
    name: str
    torchvision_fn: callable
    input_size: tuple[int, int]
    n_layers: int
    n_params_millions: float
    pretrained_weights: Optional[str]  # torchvision weights enum string


# Registry of all 12 architectures from the paper
MODEL_REGISTRY: dict[str, ModelConfig] = {
    "alexnet": ModelConfig(
        name="AlexNet", torchvision_fn=models.alexnet,
        input_size=(227, 227), n_layers=8, n_params_millions=62.3,
        pretrained_weights="AlexNet_Weights.IMAGENET1K_V1",
    ),
    "vgg16": ModelConfig(
        name="VGG-16", torchvision_fn=models.vgg16,
        input_size=(224, 224), n_layers=16, n_params_millions=138.0,
        pretrained_weights="VGG16_Weights.IMAGENET1K_V1",
    ),
    "vgg19": ModelConfig(
        name="VGG-19", torchvision_fn=models.vgg19,
        input_size=(224, 224), n_layers=19, n_params_millions=138.0,
        pretrained_weights="VGG19_Weights.IMAGENET1K_V1",
    ),
    "googlenet": ModelConfig(
        name="GoogLeNet", torchvision_fn=models.googlenet,
        input_size=(224, 224), n_layers=22, n_params_millions=7.1,
        pretrained_weights="GoogLeNet_Weights.IMAGENET1K_V1",
    ),
    "resnet50": ModelConfig(
        name="ResNet-50", torchvision_fn=models.resnet50,
        input_size=(224, 224), n_layers=50, n_params_millions=25.7,
        pretrained_weights="ResNet50_Weights.IMAGENET1K_V1",
    ),
    "resnet101": ModelConfig(
        name="ResNet-101", torchvision_fn=models.resnet101,
        input_size=(224, 224), n_layers=101, n_params_millions=44.6,
        pretrained_weights="ResNet101_Weights.IMAGENET1K_V1",
    ),
    "mobilenet_v2": ModelConfig(
        name="MobileNet-v2", torchvision_fn=models.mobilenet_v2,
        input_size=(224, 224), n_layers=53, n_params_millions=3.4,
        pretrained_weights="MobileNet_V2_Weights.IMAGENET1K_V1",
    ),
    "shufflenet": ModelConfig(
        name="ShuffleNet", torchvision_fn=models.shufflenet_v2_x1_0,
        input_size=(224, 224), n_layers=50, n_params_millions=1.4,
        pretrained_weights="ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1",
    ),
    "inception_resnet_v2": ModelConfig(
        # torchvision doesn't have Inception-ResNet-v2; use timm or Inception-v3 as stand-in
        name="Inception ResNet-v2", torchvision_fn=models.inception_v3,
        input_size=(299, 299), n_layers=164, n_params_millions=55.9,
        pretrained_weights="Inception_V3_Weights.IMAGENET1K_V1",
    ),
    "inception_v3": ModelConfig(
        name="Inception-v3", torchvision_fn=models.inception_v3,
        input_size=(299, 299), n_layers=48, n_params_millions=23.8,
        pretrained_weights="Inception_V3_Weights.IMAGENET1K_V1",
    ),
    "densenet201": ModelConfig(
        name="DenseNet-201", torchvision_fn=models.densenet201,
        input_size=(224, 224), n_layers=201, n_params_millions=20.0,
        pretrained_weights="DenseNet201_Weights.IMAGENET1K_V1",
    ),
    "xception": ModelConfig(
        # torchvision doesn't have Xception; EfficientNet-B3 used as equivalent
        name="Xception", torchvision_fn=models.efficientnet_b3,
        input_size=(299, 299), n_layers=71, n_params_millions=12.0,
        pretrained_weights="EfficientNet_B3_Weights.IMAGENET1K_V1",
    ),
}


class CNNModelFactory:
    """
    Factory for creating fine-tuned CNN models for EEG texture image classification.

    Transfer Learning Strategy (from paper):
    - Load ImageNet pretrained weights
    - Freeze convolutional feature extractor layers
    - Replace final fully-connected layer with 4-class output
    - Fine-tune only the classifier head (or full network for smaller models)

    This approach leverages deep feature representations from ImageNet
    (edges, textures, patterns) to classify EEG texture images,
    even with a small dataset of only 108 images.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, device: Optional[str] = None):
        self.num_classes = num_classes
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        logger.info(f"ModelFactory initialized. Device: {self.device}")

    def create_model(
        self,
        architecture: str,
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ) -> tuple[nn.Module, ModelConfig]:
        """
        Create and return a fine-tuned CNN model.

        Args:
            architecture: Architecture key (e.g. "vgg16", "resnet50")
            pretrained: Whether to load ImageNet weights
            freeze_backbone: Whether to freeze conv layers (only train classifier)

        Returns:
            (model, config): PyTorch model and its configuration
        """
        if architecture not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown architecture: {architecture}. "
                f"Choose from: {list(MODEL_REGISTRY.keys())}"
            )

        config = MODEL_REGISTRY[architecture]
        logger.info(f"Creating {config.name} ({config.n_layers} layers, {config.n_params_millions}M params)")

        # Load pretrained model
        try:
            if pretrained and config.pretrained_weights:
                weights_class = config.pretrained_weights.split(".")[0]
                weights_name = config.pretrained_weights.split(".")[1]
                weights_enum = getattr(
                    getattr(models, weights_class, None) or models,
                    weights_name,
                    None,
                )
                model = config.torchvision_fn(weights=weights_enum)
            else:
                model = config.torchvision_fn(weights=None)
        except Exception as e:
            logger.warning(f"Could not load weights ({e}). Loading without pretrained weights.")
            model = config.torchvision_fn(weights=None)

        # Freeze backbone layers if requested
        if freeze_backbone:
            for name, param in model.named_parameters():
                if not any(head in name for head in ["classifier", "fc", "head", "AuxLogits"]):
                    param.requires_grad = False

        # Replace output layer with 4-class classifier
        model = self._replace_classifier(model, architecture)
        model = model.to(self.device)

        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        logger.info(
            f"  Trainable params: {n_trainable:,} / {n_total:,} "
            f"({100 * n_trainable / n_total:.1f}%)"
        )

        return model, config

    def _replace_classifier(self, model: nn.Module, architecture: str) -> nn.Module:
        """
        Replace the final classification layer with a 4-class output.
        Each architecture has a different classifier head structure.
        """
        if architecture in ["alexnet", "vgg16", "vgg19"]:
            # VGG/AlexNet: model.classifier[-1] is the final Linear
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, self.num_classes)

        elif architecture in ["googlenet"]:
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, self.num_classes)
            if hasattr(model, "aux_logits") and model.aux_logits:
                in_features_aux = model.aux1.fc2.in_features
                model.aux1.fc2 = nn.Linear(in_features_aux, self.num_classes)
                model.aux2.fc2 = nn.Linear(in_features_aux, self.num_classes)

        elif architecture in ["resnet50", "resnet101"]:
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, self.num_classes)

        elif architecture == "mobilenet_v2":
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, self.num_classes)

        elif architecture == "shufflenet":
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, self.num_classes)

        elif architecture in ["inception_resnet_v2", "inception_v3"]:
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, self.num_classes)
            if hasattr(model, "AuxLogits") and model.AuxLogits is not None:
                in_features_aux = model.AuxLogits.fc.in_features
                model.AuxLogits.fc = nn.Linear(in_features_aux, self.num_classes)

        elif architecture == "densenet201":
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, self.num_classes)

        elif architecture == "xception":
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, self.num_classes)

        return model

    def get_model_info(self) -> list[dict]:
        """Return summary table of all 12 architectures (mirrors paper Table I)."""
        return [
            {
                "architecture": k,
                "name": v.name,
                "layers": v.n_layers,
                "params_M": v.n_params_millions,
                "input_size": f"{v.input_size[0]}×{v.input_size[1]}",
            }
            for k, v in MODEL_REGISTRY.items()
        ]


def print_model_summary():
    """Print paper Table I — Key Attributes of Pretrained Networks."""
    factory = CNNModelFactory()
    info = factory.get_model_info()
    print("\nTable I: Key Attributes of Pretrained Networks in Transfer Learning")
    print(f"{'Network':<22} {'Layers':>8} {'Parameters (M)':>16} {'Input Size':>14}")
    print("-" * 65)
    for row in info:
        print(
            f"{row['name']:<22} {row['layers']:>8} "
            f"{row['params_M']:>16.1f} {row['input_size']:>14}"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print_model_summary()
