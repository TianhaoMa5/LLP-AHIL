"""Per-dataset training settings."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetConfig:
    num_classes: int
    channels: int
    arch: str
    lr: float
    weight_decay: float
    beta: float  # smoothness of the DEW mapping function in L^2P-AHIL


DATASETS = {
    "cifar10": DatasetConfig(10, 3, "wrn-28-2", 0.03, 5e-4, 1.0),
    "cifar100": DatasetConfig(100, 3, "wrn-28-8", 0.03, 1e-3, 5.0),
    "svhn": DatasetConfig(10, 3, "wrn-28-2", 0.03, 5e-4, 1.0),
    "fmnist": DatasetConfig(10, 1, "wrn-28-2", 0.03, 5e-4, 1.0),
    "miniimagenet": DatasetConfig(100, 3, "resnet18", 0.05, 1e-4, 5.0),
}
