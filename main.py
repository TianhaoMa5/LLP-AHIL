"""Train an LLP method: python main.py --method ahil --dataset cifar10 --bag-size 16"""
import argparse
import json
import os
import random

import numpy as np
import torch

from llp.config import DATASETS
from llp.data import build_loaders
from llp.engine import train
from llp.methods import METHODS
from llp.models import build_model


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--method", choices=METHODS, default="ahil")
    parser.add_argument("--dataset", choices=DATASETS, default="cifar10")
    parser.add_argument("--bag-size", type=int, default=16)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--output-dir", default="./outputs")

    parser.add_argument("--epochs", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1024, help="number of instances per step")
    parser.add_argument("--lr", type=float, help="defaults to the setting of the dataset")
    parser.add_argument("--weight-decay", type=float, help="defaults to the setting of the dataset")
    parser.add_argument("--lam", type=float, default=0.5, help="weight of the instance-level loss")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=50, help="checkpoint interval in epochs")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    parser.add_argument("--ema", action="store_true", help="also evaluate an exponential moving average")
    parser.add_argument("--ema-decay", type=float, default=0.999)

    group = parser.add_argument_group("method-specific")
    group.add_argument("--beta-b", type=float, help="L^2P-AHIL; defaults to the setting of the dataset")
    group.add_argument("--beta-i", type=float, help="L^2P-AHIL; defaults to the setting of the dataset")
    group.add_argument("--sinkhorn-iters", type=int, default=25, help="ROT")
    group.add_argument("--vat-weight", type=float, default=0.05, help="LLP-VAT")
    group.add_argument("--vat-xi", type=float, default=1e-6, help="LLP-VAT")
    group.add_argument("--vat-eps", type=float, default=6.0, help="LLP-VAT")

    args = parser.parse_args()
    cfg = DATASETS[args.dataset]
    args.lr = cfg.lr if args.lr is None else args.lr
    args.weight_decay = cfg.weight_decay if args.weight_decay is None else args.weight_decay
    if args.method == "supervised":
        args.bag_size = 1
    return args, cfg


def main():
    args, cfg = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = os.path.join(args.output_dir, args.dataset, args.method, f"bag{args.bag_size}_seed{args.seed}")
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    method = METHODS[args.method](cfg, args)
    train_loader, test_loader = build_loaders(args.dataset, args.data_root, cfg.num_classes, args.bag_size,
                                              args.batch_size, method.two_views, args.seed, args.num_workers)
    model = build_model(cfg.arch, cfg.num_classes, cfg.channels)
    train(model, method, train_loader, test_loader, args, output_dir)


if __name__ == "__main__":
    main()
