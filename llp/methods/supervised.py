import torch
import torch.nn.functional as F

from .base import Method


class Supervised(Method):
    """Fully supervised training on the weak and strong views with instance labels."""

    two_views = True

    def loss(self, model, batch):
        logits = torch.stack(self.forward_views(model, batch)).flatten(0, 2)
        labels = batch["labels"].flatten().repeat(2)
        loss = F.cross_entropy(logits, labels)
        return loss, {"loss_sup": loss.item()}
