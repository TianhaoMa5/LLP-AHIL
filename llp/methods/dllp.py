from .base import Method, proportion_loss


class DLLP(Method):
    """Match the mean prediction of each bag with the given proportions."""

    def loss(self, model, batch):
        weak = batch["weak"]
        logits = model(weak.flatten(0, 1)).view(*weak.shape[:2], -1)
        loss = proportion_loss(logits.softmax(dim=-1), batch["proportions"])
        return loss, {"loss_bag": loss.item()}
