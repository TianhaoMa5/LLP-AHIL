"""Shared components of the LLP methods."""
import torch
import torch.nn.functional as F


def proportion_loss(probs, proportions):
    """Cross-entropy between the given and the predicted class proportions of each bag.

    probs: (num_bags, bag_size, num_classes); proportions: (num_bags, num_classes).
    """
    mean = probs.mean(dim=1).double()
    log_mean = mean.clamp_min(torch.finfo(torch.float64).tiny).log()
    return -(proportions * log_mean).sum(dim=1).mean()


class Method:
    """A method maps a model and a batch of bags to a training loss.

    `two_views` states whether the strongly augmented view is needed in addition to the weak one.
    """

    two_views = False

    def __init__(self, cfg, args):
        self.cfg, self.args = cfg, args

    def loss(self, model, batch):
        """Return the loss and a dictionary of scalars to log."""
        raise NotImplementedError

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass

    def forward_views(self, model, batch):
        """Return the logits of the weak and strong views, each of shape (num_bags, bag_size, num_classes)."""
        weak, strong = batch["weak"], batch["strong"]
        bags, size = weak.shape[:2]
        logits = model(torch.cat([weak, strong]).flatten(0, 1))
        return logits.view(2, bags, size, -1).unbind(0)


class PseudoLabelMethod(Method):
    """Bag-level proportion loss on the weak view plus an instance-level loss on the strong view.

    Subclasses generate hard pseudo-labels and per-instance weights from the weak predictions.
    """

    two_views = True

    def pseudo_labels(self, probs, proportions):
        """Return labels and weights, each of shape (num_bags, bag_size)."""
        raise NotImplementedError

    def loss(self, model, batch):
        logits_w, logits_s = self.forward_views(model, batch)
        probs = logits_w.softmax(dim=-1)
        with torch.no_grad():
            labels, weights = self.pseudo_labels(probs.detach(), batch["proportions"])
        loss_bag = proportion_loss(probs, batch["proportions"])
        losses = F.cross_entropy(logits_s.flatten(0, 1), labels.flatten(), reduction="none")
        loss_ins = (losses * weights.flatten()).mean()
        logs = {
            "loss_bag": loss_bag.item(),
            "loss_ins": loss_ins.item(),
            "pseudo_acc": (labels == batch["labels"]).double().mean().item(),
            "pseudo_weight": weights.double().mean().item(),
        }
        return loss_bag + self.args.lam * loss_ins, logs
