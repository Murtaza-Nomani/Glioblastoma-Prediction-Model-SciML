"""PEDS generator: 1-mm images -> (theta, learned tissue geometry on the h-mm grid)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


def block(cin, cout, stride):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride, 1), nn.GroupNorm(4, cout), nn.GELU())


class PEDSGenerator(nn.Module):
    """
    - patch embedding: an h x h x h convolution with stride h maps each grid cell of the 1-mm input to a feature vector;
    - local context (two conv blocks on the grid) and global context (a branch downsampled 4x, upsampled back and concatenated);
    - geometry head -> W, G in [0, 1] per cell, rescaled so each has the atlas mean over the brain, mixed with the atlas:
      geo = w_geo * NN + (1 - w_geo) * atlas   (PEDS);
    - parameter head (global pooling + scalar features) -> theta_NN, bounded with tanh; theta = theta_prior + w_theta * theta_NN.
      The ratio r = D_w / D_g is kept at 10 (bound 0).
    """

    def __init__(self, h, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.h, self.cfg = h, cfg
        w = cfg.width
        self.patch = nn.Sequential(nn.Conv3d(6, w, h, h), nn.GroupNorm(4, w), nn.GELU())
        self.local = nn.Sequential(block(w, w, 1), block(w, w, 1))
        self.down = nn.Sequential(block(w, 2 * w, 2), block(2 * w, 4 * w, 2), block(4 * w, 4 * w, 1))
        self.geo_drop = nn.Dropout3d(cfg.p_drop_geo)
        self.geo_head = nn.Sequential(block(w + 4 * w + 2, w, 1), nn.Conv3d(w, 2, 1))
        self.theta_head = nn.Sequential(nn.Linear(4 * w + cfg.nfeat, 64), nn.GELU(), nn.Dropout(cfg.p_drop), nn.Linear(64, 6))
        nn.init.zeros_(self.theta_head[-1].weight); nn.init.zeros_(self.theta_head[-1].bias)  # start exactly at theta_prior
        # mixing weights as logits: w = sigmoid(logit) stays in (0, 1) and, unlike a clamp, never gets stuck at 0 or 1
        self.w_geo_logit = nn.Parameter(torch.logit(torch.tensor(cfg.w_geo)))
        self.w_theta_logit = nn.Parameter(torch.logit(torch.tensor(cfg.w_theta)))
        self.register_buffer('theta_prior', torch.tensor(cfg.theta_prior, dtype=torch.float32))
        self.register_buffer('bounds', torch.tensor([math.log(cfg.mu_d_bound), math.log(cfg.mu_r_bound), 0., *[cfg.shift_bound] * 3]))
        self.register_buffer('feat_mu', torch.zeros(cfg.nfeat)); self.register_buffer('feat_sd', torch.ones(cfg.nfeat))

    @property
    def w_geo(self):
        return torch.sigmoid(self.w_geo_logit)

    @property
    def w_theta(self):
        return torch.sigmoid(self.w_theta_logit)

    def set_feature_norm(self, feats):
        """Standardize the scalar features with the statistics of the training patients."""
        self.feat_mu.copy_(feats.mean(0)); self.feat_sd.copy_(feats.std(0))

    def forward(self, x, feat, prior, brain):
        """x: (B, 6, 1-mm box), feat: (B, nfeat), prior: (B, 2, grid) atlas W, G, brain: (B, grid). Returns theta (B, 6), geo (B, 2, grid)."""
        hgt = self.local(self.patch(x))
        z = self.down(hgt)
        zu = F.interpolate(z, size=hgt.shape[2:], mode='trilinear', align_corners=False)
        geo_nn = torch.sigmoid(self.geo_head(torch.cat([self.geo_drop(torch.cat([hgt, zu], 1)), prior], 1)))
        b = brain.float()[:, None]   # the NN geometry only redistributes tissue: per channel, brain mean = atlas brain mean
        geo_nn = geo_nn * ((prior * b).sum((2, 3, 4), keepdim=True) / ((geo_nn * b).sum((2, 3, 4), keepdim=True) + 1e-6))
        geo = self.w_geo * geo_nn + (1 - self.w_geo) * prior
        theta_nn = self.bounds * torch.tanh(self.theta_head(torch.cat([z.mean((2, 3, 4)), (feat - self.feat_mu) / self.feat_sd], 1)))
        return self.theta_prior + self.w_theta * theta_nn, geo
