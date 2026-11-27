"""Paths, constants and the configuration of the final PEDS-GBM model (v9 on the 4-mm grid)."""
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]           # repository root
DATA = ROOT / 'data/predict_gbm'                      # PREDICT-GBM benchmark: one folder per patient (see DIRECTORY.md)
SPLIT_FILE = ROOT / 'data/peds_cache/split.json'      # fixed 162 / 81 train / test split (created on first use if missing)
CACHE = ROOT / 'data/peds_v1_cache'                   # preprocessed patients, one file per patient and grid
RUNS = ROOT / 'data/peds_runs/peds_gbm_v1'            # training runs (configs, logs, checkpoints)

BOX = np.array([160, 200, 160])   # fixed 1-mm box around the brain (largest brain extent in the cohort: 156 x 194 x 150 mm)
PADV = 40                         # zero padding so the box always fits inside the image volume
CTV_MARGIN = 15                   # standard-of-care plan: tumor core dilated by 15 mm
REC_DEFS = {'enhancing': [3], 'core': [1, 3]}  # recurrence definitions: enhancing (label 3) and core (labels 1 + 3)


def get_device():
    return torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')


def grid_shape(h):
    """Number of cells of the h-mm grid over the 1-mm box (padded at the high end if h does not divide the box)."""
    return tuple(int(-(-b // h)) for b in BOX)


@dataclass
class ModelConfig:
    width: int = 24                 # base number of channels of the generator
    nfeat: int = 4                  # scalar patient features fed to the parameter head
    p_drop: float = 0.5             # dropout in the parameter head
    p_drop_geo: float = 0.3         # spatial dropout on the geometry features
    w_geo: float = 0.05             # initial weight of the learned geometry (PEDS mixing weight)
    w_theta: float = 0.5            # initial weight of the learned parameter corrections
    mu_d_bound: float = 10.         # mu_D within [1/10, 10] x mu_D^0
    mu_r_bound: float = 4.          # mu_R within [1/4, 4] x mu_R^0
    shift_bound: float = 10.        # seed shift |dx0| <= 10 mm per axis
    theta_prior: list = field(default_factory=lambda: [0.] * 6)  # [log mu_D^0, log mu_R^0, 0, 0, 0, 0]; zeros = characteristic parameters


@dataclass
class TrainConfig:
    h: int = 4                      # grid spacing of the low-fidelity solver [mm]
    epochs: int = 40
    batch: int = 8                  # patients per optimizer step (gradients accumulated one patient at a time)
    lr: float = 1e-3                # network weights (AdamW)
    lr_w: float = 3e-3              # the two mixing weights w_geo, w_theta
    wd: float = 1e-4
    augment: bool = True            # random left-right flips
    s0: float = 0.5                 # soft-plan temperature at the first epoch ...
    s1: float = 0.1                 # ... annealed geometrically to this value at the last epoch
    w_tumor: float = 1.0            # weight of the tumor-fit term
    seed: int = 0

    def to_dict(self):
        return asdict(self)
