"""Weak, strong and test-time transforms for uint8 images of shape (H, W, 3) or (H, W)."""
import random

import cv2
import numpy as np
import torch

from .randaugment import RandAugment

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2471, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "svhn": ((0.4380, 0.4440, 0.4730), (0.1751, 0.1771, 0.1744)),
    "fmnist": ((0.1307,), (0.3081,)),
    "miniimagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


class Compose:
    def __init__(self, *ops):
        self.ops = ops

    def __call__(self, img):
        for op in self.ops:
            img = op(img)
        return img


class RandomCrop:
    def __init__(self, padding=4):
        self.padding = padding

    def __call__(self, img):
        h, w = img.shape[:2]
        p = self.padding
        padded = np.pad(img, [(p, p), (p, p)] + [(0, 0)] * (img.ndim - 2), mode="reflect")
        top, left = np.random.randint(0, 2 * p), np.random.randint(0, 2 * p)
        return padded[top:top + h, left:left + w]


class RandomHorizontalFlip:
    def __call__(self, img):
        return np.ascontiguousarray(img[:, ::-1]) if np.random.rand() < 0.5 else img


class RandomAffine:
    def __init__(self, degrees, translate, scale):
        self.degrees, self.translate, self.scale = degrees, translate, scale

    def __call__(self, img):
        h, w = img.shape[:2]
        angle = random.uniform(-self.degrees, self.degrees)
        scale = random.uniform(*self.scale)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        matrix[0, 2] += random.uniform(-self.translate * w, self.translate * w)
        matrix[1, 2] += random.uniform(-self.translate * h, self.translate * h)
        return cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


class ToTensor:
    """Normalize and convert to a float tensor of shape (C, H, W)."""

    def __init__(self, mean, std):
        self.mean, self.std = np.float32(mean), np.float32(std)

    def __call__(self, img):
        if img.ndim == 2:
            img = img[..., None]
        img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(img.transpose(2, 0, 1))


def build_transforms(dataset):
    """Return the (weak, strong, test) transforms of a dataset."""
    to_tensor = ToTensor(*STATS[dataset])
    if dataset == "svhn":
        weak = Compose(RandomCrop(), RandomAffine(15, 0.125, (0.9, 1.1)), to_tensor)
        strong = Compose(RandomCrop(), RandAugment(3, 5), to_tensor)
    else:
        weak = Compose(RandomCrop(), RandomHorizontalFlip(), to_tensor)
        strong = Compose(RandomCrop(), RandomHorizontalFlip(), RandAugment(2, 10), to_tensor)
    return weak, strong, to_tensor
