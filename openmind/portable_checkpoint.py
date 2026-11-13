"""Verify the release, then save its tensors on CPU for nnU-Net's training loader."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

directory = Path(os.environ["nnssl_pretrained_models"])
source = directory / "checkpoint_final.pth"
with source.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != "7a847af785635335c00e711d16ff4d225d86ecd5992b14c059df2b520e3ee933":
    raise ValueError(f"Unexpected OpenMind checkpoint digest: {digest}")
checkpoint = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
    temp = Path(stream.name)
try:
    torch.save(checkpoint, temp)
    temp.replace(directory / "openmind_mae_cpu.pth")
finally:
    temp.unlink(missing_ok=True)
