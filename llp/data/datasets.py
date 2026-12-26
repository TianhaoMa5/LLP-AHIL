"""Load each benchmark as uint8 images and integer labels."""
import os
import pickle

import cv2
import numpy as np
from torchvision import datasets as tv


def _load_miniimagenet(root, train, size=64, train_per_class=500, test_per_class=100):
    """Split the 600 images of each of the 100 classes into 500 for training and 100 for testing."""
    images, names = [], []
    for split in ("train", "val", "test"):
        path = os.path.join(root, "miniimagenet", f"mini-imagenet-cache-{split}.pkl")
        with open(path, "rb") as f:
            cache = pickle.load(f)
        for name, index in sorted(cache["class_dict"].items(), key=lambda item: min(item[1])):
            index = index[:train_per_class] if train else index[-test_per_class:]
            images.extend(cv2.resize(cache["image_data"][i], (size, size)) for i in index)
            names.extend([name] * len(index))
    class_to_label = {name: label for label, name in enumerate(sorted(set(names)))}
    return np.stack(images), np.array([class_to_label[name] for name in names])


def load_arrays(name, root, train):
    """Return images of shape (N, H, W, 3) or (N, H, W) and labels of shape (N,)."""
    if name in ("cifar10", "cifar100"):
        cls = tv.CIFAR10 if name == "cifar10" else tv.CIFAR100
        data = cls(root, train=train, download=True)
        images, labels = data.data, data.targets
    elif name == "svhn":
        data = tv.SVHN(os.path.join(root, "svhn"), split="train" if train else "test", download=True)
        images, labels = data.data.transpose(0, 2, 3, 1), data.labels
    elif name == "fmnist":
        data = tv.FashionMNIST(root, train=train, download=True)
        images, labels = data.data.numpy(), data.targets.numpy()
    elif name == "miniimagenet":
        images, labels = _load_miniimagenet(root, train)
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return np.ascontiguousarray(images), np.asarray(labels, dtype=np.int64)
