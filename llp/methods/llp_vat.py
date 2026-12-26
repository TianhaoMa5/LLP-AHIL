from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .base import Method, proportion_loss


def _normalize(d):
    return d / (d.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8)


@contextmanager
def _frozen_bn_stats(model):
    """Do not update the running statistics of batch normalization."""
    layers = [m for m in model.modules() if getattr(m, "track_running_stats", False)]
    for m in layers:
        m.track_running_stats = False
    try:
        yield
    finally:
        for m in layers:
            m.track_running_stats = True


def vat_loss(model, x, xi, eps):
    """Virtual adversarial training loss with one power iteration."""
    with torch.no_grad():
        target = model(x).softmax(dim=1)
    d = _normalize(torch.randn_like(x)).requires_grad_()
    with _frozen_bn_stats(model):
        divergence = F.kl_div(model(x + xi * d).log_softmax(dim=1), target, reduction="batchmean")
        d = _normalize(torch.autograd.grad(divergence, d)[0])
        return F.kl_div(model(x + eps * d).log_softmax(dim=1), target, reduction="batchmean")


class LLPVAT(Method):
    """DLLP with a virtual adversarial consistency loss."""

    def loss(self, model, batch):
        x = batch["weak"].flatten(0, 1)
        loss_con = vat_loss(model, x, self.args.vat_xi, self.args.vat_eps)
        logits = model(x).view(*batch["weak"].shape[:2], -1)
        loss_bag = proportion_loss(logits.softmax(dim=-1), batch["proportions"])
        logs = {"loss_bag": loss_bag.item(), "loss_con": loss_con.item()}
        return loss_bag + self.args.vat_weight * loss_con, logs
