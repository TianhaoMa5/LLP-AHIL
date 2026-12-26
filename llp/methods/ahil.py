import torch
import torch.nn.functional as F

from .base import PseudoLabelMethod

EPS = 1e-8


def _entropy(p, dim):
    return -(p * (p + EPS).log()).sum(dim=dim)


def dual_entropy_weight(probs, proportions, beta_b, beta_i):
    """Dual entropy-based weight (DEW).

    probs: (num_bags, bag_size, num_classes); proportions: (num_bags, num_classes).
    Returns the pseudo-labels and their weights, each of shape (num_bags, bag_size).
    """
    labels = probs.argmax(dim=-1)
    # Bag level: the entropy of each class over the bag against that of the reference distribution.
    entropy_b = _entropy(F.normalize(probs, p=1, dim=1), dim=1)
    reference = (proportions * probs.shape[1] + EPS).log()
    weight_b = torch.exp(-(entropy_b - reference) ** 2 / beta_b).gather(1, labels)
    # Instance level: the reference is a one-hot distribution, whose entropy is zero.
    weight_i = torch.exp(-_entropy(probs, dim=-1) ** 2 / beta_i)
    return labels, weight_b * weight_i


class AHIL(PseudoLabelMethod):
    """L^2P-AHIL: pseudo-labels weighted by the dual entropy-based weight."""

    def pseudo_labels(self, probs, proportions):
        beta_b = self.args.beta_b or self.cfg.beta
        beta_i = self.args.beta_i or self.cfg.beta
        return dual_entropy_weight(probs, proportions, beta_b, beta_i)
