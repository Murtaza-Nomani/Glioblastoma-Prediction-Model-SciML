"""Native (docker-free) port of the PREDICT-GBM U-Net container (LZimmer/PREDICT-GBM-Models unet1.tar).

Mirrors container main.py: 7-channel input (csf, wm, gm, tumor_seg, t1c, flair, adc), symmetric
DivisiblePad(k=32), raw network outputs averaged over ensemble members, Gaussian smoothing (sigma=1),
crop back to 240x240x155 and multiplication with the hole-filled brain mask.

Unlike the container, per-model raw outputs can be kept (float16) so that any subset of the 15
members (e.g. out-of-fold members only) can be ensembled later without re-running the network.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import nibabel as nib
import numpy as np
import torch
from monai.networks.nets import UNet
from scipy.ndimage import binary_fill_holes, gaussian_filter

CHANNELS = ["csf", "wm", "gm", "tumor_seg", "t1c", "flair", "adc"]
IMAGE_SHAPE = (240, 240, 155)
MODEL_NAMES = [f"ens_{e}_crv_{c}" for e in (1, 2, 3) for c in (1, 2, 3, 4, 5)]


class BrainNet(UNet):
    """Identical to container create_network.BrainNet."""

    def __init__(self):
        super().__init__(
            spatial_dims=3,
            in_channels=7,
            out_channels=1,
            channels=(32, 64, 128, 256, 512, 1024),
            strides=(2, 2, 2, 2, 2),
            act=("leakyrelu", {"negative_slope": math.exp(-2), "inplace": True}),
            dropout=0.0,
            norm="instance",
        )

    def forward(self, x):
        return self.model(x)


def pick_device(device: Optional[str] = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _pad_amounts(shape: Sequence[int], k: int = 32) -> List[tuple]:
    # monai DivisiblePad(method="symmetric"): total pad split floor/ceil (front/back)
    pads = []
    for s in shape:
        total = (k - s % k) % k
        pads.append((total // 2, total - total // 2))
    return pads


def load_inputs(files: Dict[str, Optional[Path]]) -> np.ndarray:
    """Stack the 7 input channels; missing modalities are zero-filled like the container."""
    vols = []
    for ch in CHANNELS:
        f = files.get(ch)
        if f is not None and Path(f).is_file():
            v = np.asarray(nib.load(str(f)).dataobj, dtype=np.float32)
        else:
            v = np.zeros(IMAGE_SHAPE, dtype=np.float32)
        if v.shape != IMAGE_SHAPE:
            raise ValueError(f"{ch}: expected shape {IMAGE_SHAPE}, got {v.shape} ({f})")
        vols.append(v)
    return np.stack(vols, 0)


class UNetEnsemble:
    def __init__(
        self,
        weights_dir: Path,
        device: Optional[str] = None,
        model_names: Sequence[str] = MODEL_NAMES,
    ):
        self.device = pick_device(device)
        self.model_names = list(model_names)
        self.state_dicts = {
            n: torch.load(
                Path(weights_dir) / f"{n}.tar", map_location="cpu", weights_only=True
            )
            for n in self.model_names
        }
        self.net = BrainNet().to(self.device).eval()

    @torch.no_grad()
    def predict_raw(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Returns per-model raw outputs on the padded grid (float32) and the crop back to IMAGE_SHAPE."""
        pads = _pad_amounts(x.shape[1:])
        xp = np.pad(x, [(0, 0)] + pads)
        xt = torch.from_numpy(xp)[None].to(self.device)
        sl = tuple(slice(a, xp.shape[i + 1] - b) for i, (a, b) in enumerate(pads))
        out = {}
        for n in self.model_names:
            self.net.load_state_dict(self.state_dicts[n])
            y = self.net(xt)[0, 0].float().cpu().numpy()
            out[n] = y
        return out, sl


def postprocess(
    mean_raw_padded: np.ndarray, crop: tuple, brain_mask: Optional[np.ndarray]
) -> np.ndarray:
    """Container post-processing: smooth on padded volume, crop, apply filled brain mask."""
    sm = gaussian_filter(mean_raw_padded, sigma=1.0)[crop]
    if brain_mask is not None:
        bm = binary_fill_holes(brain_mask.astype(bool)).astype(np.uint8)
        sm = sm * bm
    return sm.astype(np.float32)


def plan_score(
    pred_logits: np.ndarray,
    tumor_seg: np.ndarray,
    brain_mask: np.ndarray,
    weight: float = 0.2,
) -> np.ndarray:
    """Paper post-processing before iso-volumetric planning (container create_plans, EORTC core):
    (1 - weight) * distance fade of the tumor core (1 inside, 0.5 -> 0 outside) + weight * sigmoid(prediction).
    Values lie in [0, 1], so PredictGBM's clip + top-k plan generation preserves the ranking.
    """
    from scipy.ndimage import distance_transform_edt

    bm = binary_fill_holes(brain_mask > 0)
    seg = np.rint(tumor_seg)
    core = np.isin(seg, (1, 3)) & bm
    dist = distance_transform_edt(~core)
    fade = (1.0 - dist / dist.max()) * 0.5
    fade[core] = 1.0
    sig = 1.0 / (1.0 + np.exp(-pred_logits.astype(np.float64)))
    return ((1.0 - weight) * fade + weight * sig).astype(np.float32)


def load_raw_models(npz_path: Path):
    z = np.load(npz_path)
    return {k: z[k] for k in z.files}


def ensemble_from_raw(
    z: dict, model_idx: Sequence[int], brain_mask: np.ndarray
) -> np.ndarray:
    """Rebuild the container output (mean of selected members, smoothed, cropped, masked) from saved raw outputs."""
    lo, hi, ps, cs = z["lo"], z["hi"], z["padded_shape"], z["crop_start"]
    pad = np.zeros(tuple(ps), np.float32)
    pad[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = z["raw"][list(model_idx)].mean(0)
    crop = tuple(slice(int(c), int(c) + s) for c, s in zip(cs, IMAGE_SHAPE))
    return postprocess(pad, crop, brain_mask)
