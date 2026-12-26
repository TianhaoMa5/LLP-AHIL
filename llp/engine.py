"""Training loop, evaluation and checkpointing."""
import copy
import json
import math
import os
import time
from collections import defaultdict

import torch
import torch.nn as nn


def build_optimizer(model, lr, weight_decay):
    """SGD with Nesterov momentum. Batch normalization parameters are not decayed."""
    no_decay = {id(p) for m in model.modules() if isinstance(m, nn.BatchNorm2d) for p in m.parameters()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in no_decay], "weight_decay": weight_decay},
        {"params": [p for p in model.parameters() if id(p) in no_decay], "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)


def build_scheduler(optimizer, total_steps):
    """lr_k = lr_0 * cos(pi * k / (2 * K))."""
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda k: math.cos(math.pi * k / (2 * total_steps)))


class ModelEMA:
    def __init__(self, model, decay):
        self.model, self.decay = copy.deepcopy(model).eval().requires_grad_(False), decay

    @torch.no_grad()
    def update(self, model):
        for ema, param in zip(self.model.parameters(), model.parameters()):
            ema.lerp_(param, 1 - self.decay)
        for ema, buffer in zip(self.model.buffers(), model.buffers()):
            ema.copy_(buffer)


@torch.no_grad()
def evaluate(model, loader, device):
    """Top-1 accuracy (%)."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        predictions = model(images.to(device, non_blocking=True)).argmax(dim=1)
        correct += (predictions == labels.to(device)).sum().item()
        total += len(labels)
    return 100.0 * correct / total


def train_one_epoch(model, method, loader, optimizer, scheduler, device, ema=None):
    model.train()
    totals = defaultdict(float)
    for batch in loader:
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        loss, logs = method.loss(model, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(model)
        for key, value in logs.items():
            totals[key] += value
    return {key: value / len(loader) for key, value in totals.items()}


def train(model, method, train_loader, test_loader, args, output_dir):
    device = torch.device(args.device)
    model = model.to(device)
    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    scheduler = build_scheduler(optimizer, len(train_loader) * args.epochs)
    ema = ModelEMA(model, args.ema_decay) if args.ema else None

    start, best = 0, 0.0
    checkpoint = os.path.join(output_dir, "checkpoint.pt")
    if args.resume and os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        method.load_state_dict(state["method"])
        if ema is not None:
            ema.model.load_state_dict(state["ema"])
        start, best = state["epoch"], state["best"]

    for epoch in range(start, args.epochs):
        began = time.time()
        logs = train_one_epoch(model, method, train_loader, optimizer, scheduler, device, ema)
        seconds = time.time() - began
        accuracy = evaluate(model, test_loader, device)
        best = max(best, accuracy)
        record = {"epoch": epoch + 1, **logs, "test_acc": accuracy, "best_test_acc": best,
                  "lr": scheduler.get_last_lr()[0], "seconds": seconds}
        if ema is not None:
            record["ema_test_acc"] = evaluate(ema.model, test_loader, device)
        print("  ".join(f"{k} {v:.4g}" for k, v in record.items()), flush=True)
        with open(os.path.join(output_dir, "log.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "method": method.state_dict(),
                        "ema": ema.model.state_dict() if ema is not None else None,
                        "epoch": epoch + 1, "best": best}, checkpoint)
    return best
