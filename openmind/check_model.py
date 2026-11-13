"""Verify both trainer initializations and a real recurrence patch on CPU."""
import os
from pathlib import Path

import numpy as np
import torch
from nnunetv2.run.run_training_from_pretrained import pretrained_trainer_from_args

DATASET = "Dataset752_PredictGBMEnhancing"
PLAN = "ptPlans__OpenMindMAE____Spacing__1.00_1.00_1.00___Norm__Z_Z_Z"


def check(scratch):
    torch.manual_seed(752)
    trainer = pretrained_trainer_from_args(DATASET, "3d_fullres", 0, "OpenMindRecurrenceTrainer",
                                          PLAN, scratch, False, None, torch.device("cpu"))
    trainer.initialize()
    net = trainer.network
    count = lambda module: sum(p.numel() for p in module.parameters())
    print(f"scratch={scratch} total={count(net):,} encoder={count(net.encoder):,} "
          f"decoder and heads={count(net)-count(net.encoder):,}")
    ckpt = Path(os.environ["nnssl_pretrained_models"]) / "checkpoint_final.pth"
    weights = torch.load(ckpt, weights_only=True, map_location="cpu", mmap=True)["network_weights"]
    stem_key = net.keys_to_in_proj[0] + ".weight"
    for name, parameter in net.encoder.named_parameters():
        key = "encoder." + name
        ref = weights[key]
        if key == stem_key:
            ref = ref.repeat(1, 3, 1, 1, 1) / 3
        if not scratch:
            torch.testing.assert_close(parameter, ref, rtol=0, atol=0)
    if scratch:
        assert not torch.equal(net.state_dict()[stem_key], weights[stem_key].repeat(1, 3, 1, 1, 1) / 3)
    dataset = trainer.dataset_class(trainer.preprocessed_dataset_folder, ["Patient-002"])
    images, labels, *_ = dataset.load_case("Patient-002")
    # Small CPU patch for a loading/gradient check. Training uses the planned 160-cube patches.
    seg = np.asarray(labels[:])[0]
    center = np.argwhere(seg == 1).mean(0).astype(int)
    widths = (32, 32, 64)
    starts = np.clip(center - np.array(widths)//2, 0, np.array(seg.shape)-widths)
    region = tuple(slice(int(start), int(start)+width) for start, width in zip(starts, widths))
    x = torch.from_numpy(np.array(images[(slice(None), *region)], dtype=np.float32))[None]
    y = torch.from_numpy(np.maximum(seg[region], 0).copy())[None,None]
    trainer.on_train_epoch_start()
    logits = net(x)
    loss = trainer.loss(logits, y)
    loss.backward()
    assert torch.isfinite(loss) and net.encoder.stem.convs[0].conv.weight.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.decoder.parameters())
    trainer.current_epoch = 5
    trainer.on_train_epoch_start()
    assert all(p.requires_grad for p in net.encoder.parameters())
    print(f"Patient-002 {tuple(x.shape)} -> {tuple(logits.shape)}, finite loss {loss.item():.4f}; warm-up and unfreeze passed")


if __name__ == "__main__":
    torch.set_num_threads(2)
    for scratch in (False, True):
        check(scratch)
