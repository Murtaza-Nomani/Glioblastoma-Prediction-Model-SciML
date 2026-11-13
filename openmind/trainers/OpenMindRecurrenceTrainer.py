import torch
from nnunetv2.training.nnUNetTrainer.pretraining.pretrainedTrainer import PretrainedTrainer_150ep


class EnhancingRecurrenceLoss(torch.nn.Module):
    """Equal-weight CE and soft Tversky, weighting false negatives twice as much as false positives."""
    def forward(self, logits, target):
        labels = target[:, 0].long()
        ce = torch.nn.functional.cross_entropy(logits, labels)
        prob = logits.float().softmax(1)[:, 1]
        positive = labels.eq(1)
        spatial = tuple(range(1, prob.ndim))
        tp = (prob * positive).sum(spatial)
        fp = (prob * ~positive).sum(spatial)
        fn = ((1 - prob) * positive).sum(spatial)
        tversky = (tp + 1) / (tp + fp / 3 + 2 * fn / 3 + 1)
        return 0.5 * (ce + 1 - tversky.mean())


class OpenMindRecurrenceTrainer(PretrainedTrainer_150ep):
    """Use the same five-epoch encoder freeze and learning rate in both experimental arms."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.warmup_duration_whole_net = 5
        self.initial_lr = 1e-3

    def _build_loss(self):
        return EnhancingRecurrenceLoss()

    def on_train_epoch_start(self):
        net = self.network.module if self.is_ddp else self.network
        net.encoder.requires_grad_(self.current_epoch >= self.warmup_duration_whole_net)
        super().on_train_epoch_start()
