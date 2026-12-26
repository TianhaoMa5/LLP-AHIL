import torch

from .base import PseudoLabelMethod


class SoftMatch(PseudoLabelMethod):
    """Pseudo-labels weighted by the truncated Gaussian function of SoftMatch."""

    momentum = 0.999
    num_sigmas = 2

    def __init__(self, cfg, args):
        super().__init__(cfg, args)
        self.mean, self.var = 1.0 / cfg.num_classes, 1.0

    def pseudo_labels(self, probs, proportions):
        confidence, labels = probs.max(dim=-1)
        self.mean = self.momentum * self.mean + (1 - self.momentum) * confidence.mean().item()
        self.var = self.momentum * self.var + (1 - self.momentum) * confidence.var().item()
        gap = (confidence - self.mean).clamp(max=0)
        return labels, torch.exp(-gap ** 2 / (2 * self.var / self.num_sigmas ** 2))

    def state_dict(self):
        return {"mean": self.mean, "var": self.var}

    def load_state_dict(self, state):
        self.mean, self.var = state["mean"], state["var"]
