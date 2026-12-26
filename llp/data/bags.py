"""Construct bags and the corresponding data loaders."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .datasets import load_arrays
from .transforms import build_transforms


def make_bags(labels, bag_size, num_classes, seed):
    """Randomly partition the instances into disjoint bags.

    Returns instance indices of shape (num_bags, bag_size) and class proportions of
    shape (num_bags, num_classes). Remaining instances that cannot fill a bag are dropped.
    """
    rng = np.random.RandomState(seed)
    size = len(labels) // bag_size * bag_size
    # The two shuffles reproduce the bags of the original scripts under the same seed.
    order, index = np.arange(size), np.arange(size)
    rng.shuffle(order)
    rng.shuffle(index)
    bags = order[index].reshape(-1, bag_size)
    counts = np.stack([np.bincount(labels[bag], minlength=num_classes) for bag in bags])
    return bags, counts / bag_size


class BagDataset(Dataset):
    """Each item is a bag. Instance labels are returned for supervised training and monitoring only."""

    def __init__(self, images, labels, bags, proportions, weak, strong=None):
        self.images, self.labels = images, labels
        self.bags, self.proportions = bags, proportions
        self.weak, self.strong = weak, strong

    def __len__(self):
        return len(self.bags)

    def __getitem__(self, i):
        bag = self.bags[i]
        item = {
            "weak": torch.stack([self.weak(self.images[j]) for j in bag]),
            "proportions": torch.from_numpy(self.proportions[i]),
            "labels": torch.from_numpy(self.labels[bag]),
        }
        if self.strong is not None:
            item["strong"] = torch.stack([self.strong(self.images[j]) for j in bag])
        return item


class TestDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def build_loaders(dataset, root, num_classes, bag_size, batch_size, two_views, seed, num_workers):
    """`batch_size` counts instances, so each step uses `batch_size // bag_size` bags."""
    if batch_size % bag_size:
        raise ValueError(f"batch size {batch_size} is not a multiple of bag size {bag_size}")
    weak, strong, test = build_transforms(dataset)
    images, labels = load_arrays(dataset, root, train=True)
    bags, proportions = make_bags(labels, bag_size, num_classes, seed)
    train_set = BagDataset(images, labels, bags, proportions, weak, strong if two_views else None)
    train_loader = DataLoader(train_set, batch_size=batch_size // bag_size, shuffle=True, drop_last=True,
                              num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    test_loader = DataLoader(TestDataset(*load_arrays(dataset, root, train=False), test),
                             batch_size=512, num_workers=min(num_workers, 4), pin_memory=True)
    return train_loader, test_loader
