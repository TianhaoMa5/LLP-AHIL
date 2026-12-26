import torch

from .base import PseudoLabelMethod


def sinkhorn(probs, proportions, iterations):
    """Scale the predictions of each bag towards one label per instance and the given class counts."""

    def scale_classes(q):
        total = q.sum(dim=1, keepdim=True)
        return q / total.masked_fill(total == 0, 1) * counts

    counts = (proportions * probs.shape[1]).unsqueeze(1).to(probs.dtype)
    q = probs
    for _ in range(iterations):
        total = q.sum(dim=2, keepdim=True)
        q = scale_classes(q / total.masked_fill(total == 0, 1))
    return scale_classes(q)


class ROT(PseudoLabelMethod):
    """Pseudo-labels from optimal transport under the proportion constraints."""

    def pseudo_labels(self, probs, proportions):
        labels = sinkhorn(probs, proportions, self.args.sinkhorn_iters).argmax(dim=-1)
        return labels, torch.ones_like(labels, dtype=probs.dtype)
