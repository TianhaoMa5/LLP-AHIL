"""Run with: python -m pytest tests"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import main as entry
from llp.config import DATASETS
from llp.data import bags as bags_module
from llp.data.bags import make_bags
from llp.data.transforms import build_transforms
from llp.engine import build_optimizer, build_scheduler
from llp.methods import METHODS
from llp.methods.ahil import dual_entropy_weight
from llp.methods.rot import sinkhorn

SHAPES = {"cifar10": (32, 32, 3), "cifar100": (32, 32, 3), "svhn": (32, 32, 3), "fmnist": (28, 28),
          "miniimagenet": (64, 64, 3)}


def fake_arrays(name, root, train):
    rng = np.random.default_rng(0)
    size = 64 if train else 16
    return (rng.integers(0, 256, (size, *SHAPES[name]), dtype=np.uint8),
            rng.integers(0, DATASETS[name].num_classes, size))


def test_bags_are_disjoint_and_match_proportions():
    labels = np.random.default_rng(0).integers(0, 10, 1000)
    bags, proportions = make_bags(labels, 16, 10, seed=0)
    assert bags.shape == (62, 16) and len(np.unique(bags)) == bags.size
    for bag, proportion in zip(bags, proportions):
        assert np.array_equal(np.bincount(labels[bag], minlength=10), proportion * 16)


@pytest.mark.parametrize("dataset", DATASETS)
def test_transforms_keep_the_image_size(dataset):
    shape = SHAPES[dataset]
    image = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    for transform in build_transforms(dataset):
        for _ in range(50):
            out = transform(image)
            assert out.shape == (DATASETS[dataset].channels, *shape[:2]) and out.isfinite().all()


def test_dew_prefers_confident_predictions_that_match_the_proportions():
    confident = torch.eye(2)[[0, 0, 1, 1]].unsqueeze(0)
    uniform = torch.full((1, 4, 2), 0.5)
    proportions = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    assert torch.allclose(dual_entropy_weight(confident, proportions, 1.0, 1.0)[1], torch.ones(1, 4, dtype=torch.float64))
    assert dual_entropy_weight(uniform, proportions, 1.0, 1.0)[1].max() < 0.5


def test_sinkhorn_approaches_the_class_counts():
    probs = torch.rand(3, 16, 5).softmax(-1)
    proportions = torch.tensor([[8, 4, 2, 2, 0]] * 3, dtype=torch.float64) / 16
    assert torch.allclose(sinkhorn(probs, proportions, 100).sum(1).double(), proportions * 16, atol=1e-4)


def test_optimizer_and_schedule():
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1), torch.nn.BatchNorm2d(2))
    optimizer = build_optimizer(model, 0.03, 5e-4)
    assert [g["weight_decay"] for g in optimizer.param_groups] == [5e-4, 0.0]
    assert all(g["nesterov"] for g in optimizer.param_groups)
    scheduler = build_scheduler(optimizer, 100)
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(100):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert np.allclose(rates, 0.03 * np.cos(np.pi * np.arange(101) / 200))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dataset", DATASETS)
def test_every_method_trains(method, dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(bags_module, "load_arrays", fake_arrays)
    monkeypatch.setitem(entry.DATASETS, dataset, SimpleNamespace(**{
        **vars(DATASETS[dataset]), "arch": "resnet18" if dataset == "miniimagenet" else "wrn-10-1"}))
    argv = ["main.py", "--method", method, "--dataset", dataset, "--batch-size", "16", "--bag-size", "8",
            "--epochs", "1", "--num-workers", "0", "--device", "cpu", "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    entry.main()
    monkeypatch.setattr(sys, "argv", argv + ["--resume", "--epochs", "2"])
    entry.main()
    log = next(tmp_path.rglob("log.jsonl")).read_text().splitlines()
    assert len(log) == 2 and "NaN" not in "".join(log)
