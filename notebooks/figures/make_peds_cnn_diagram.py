"""Diagram of the final PEDS generator (model/network.py, 4-mm grid, weights/peds_gbm_4mm/stage2_seed0) drawn with real data.

Input tiles are the 1-mm network input of a training patient, every card is one of its real feature maps, and the outputs are the
learned tissue geometry (W, G_m) and the PDE parameters theta that the model predicts for it.
Run from the repo root:  python notebooks/figures/make_peds_cnn_diagram.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from model import data, train  # noqa: E402

PATIENT = 'Patient-002'  # training patient
RUN = ROOT / 'weights/peds_gbm_4mm/stage2_seed0'
dev = torch.device('cpu')

# ----------------------------------------------------------------------------- run the model, keep every intermediate
model = train.load_run(RUN, dev).eval()
d = data.to_device(data.PatientCache(4, fill={})[PATIENT], dev)  # valid patient: fallback parameters unused
with torch.no_grad():
    x, prior, brain = d['nn_in'][None], d['prior'][None], d['brain'][None]
    patch = model.patch(x)
    local = model.local(patch)
    downs, z = [], local
    for blk in model.down:
        z = blk(z); downs.append(z)
    zu = F.interpolate(z, size=local.shape[2:], mode='trilinear', align_corners=False)
    geo = torch.sigmoid(model.geo_head(torch.cat([local, zu, prior], 1)))[0]  # geometry head output: W, G_m in [0, 1]
    theta, _ = model(x, d['feat'][None], prior, brain)
theta = theta[0]
mu_D, mu_R, dx0 = theta[0].exp().item(), theta[1].exp().item(), [round(v, 1) + 0.0 for v in theta[3:].tolist()]
z1 = d['x0'][2].item()  # axial level of the tumour core centroid, 1-mm box coordinates


def sl(vol):
    """Axial slice of a (..., X, Y, Z) volume at the tumour level; rows = Y (shown with origin='lower')."""
    vol = np.asarray(vol)
    zz = min(vol.shape[-1] - 1, int((z1 + 0.5) * vol.shape[-1] / 160))
    return np.swapaxes(vol[..., zz], -1, -2)


# ----------------------------------------------------------------------------- drawing helpers (sized for a 16:9 slide)
FW, FH = 16, 7.2
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
fig = plt.figure(figsize=(FW, FH))
INK, MUTED = '#1f2430', '#5b6170'
C_ENC, C_GEO, C_TH = '#2f6db5', '#1f8a5b', '#7a4fb0'
F_HEAD, F_LAB, F_SUB = 19, 15.5, 13


def img_ax(x, y, w, img, cmap='gray', vmin=None, vmax=None, edge=INK, lw=1.0, z=1, norm=None):
    h = w * FW / FH * img.shape[0] / img.shape[1]
    ax = fig.add_axes([x, y, w, h], zorder=z)
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, origin='lower', interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(edge); s.set_linewidth(lw)
    return ax, h, im


def text(x, y, s, size=F_LAB, color=INK, ha='center', va='center', weight='normal', **kw):
    fig.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight=weight, **kw)


def arrow(p, q, color=INK, lw=2.4, rad=0.0):
    fig.add_artist(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle='-|>', color=color, lw=lw,
                                   mutation_scale=22, connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def path(pts, color=INK, lw=2.4):
    for p, q in zip(pts[:-2], pts[1:-1]):
        fig.add_artist(plt.Line2D([p[0], q[0]], [p[1], q[1]], transform=fig.transFigure, color=color, lw=lw))
    arrow(pts[-2], pts[-1], color=color, lw=lw)


def box(x, y, w, h, fc, ec, lw=1.4, r=0.01, z=0):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', transform=fig.transFigure,
                                  fc=fc, ec=ec, lw=lw, zorder=z))


DX, DY = 0.0055, 0.015


def stack(x0, yc, cw, act, label, ncard=4):
    """The ncard most structured feature maps of act (C, X, Y, Z) as a card stack centred on yc. Returns (left, right, bottom, top)."""
    a = sl(act.numpy())                                                   # (C, Y, X)
    pick = np.argsort(a.reshape(len(a), -1).var(1))[::-1][:ncard][::-1]  # most structured map on top
    hh = cw * FW / FH * a.shape[1] / a.shape[2]
    yb = yc - (hh + (ncard - 1) * DY) / 2
    for j, ch in enumerate(pick):
        lo, hi = np.percentile(a[ch], 1), np.percentile(a[ch], 99.5)
        img_ax(x0 + j * DX, yb + j * DY, cw, a[ch], cmap='magma', vmin=lo, vmax=max(hi, lo + 1e-6), edge='white', lw=1.0, z=2 + j)
    right, top = x0 + (ncard - 1) * DX + cw, yb + hh + (ncard - 1) * DY
    C, X, Y, Z = act.shape
    text((x0 + right) / 2, yb - 0.038, label, weight='bold', color=C_ENC)
    text((x0 + right) / 2, yb - 0.078, f'{C}×{X}×{Y}×{Z}', size=F_SUB, color=MUTED)
    return x0, right, yb, top


Y_TOP, Y_BOT = 0.66, 0.25

# ----------------------------------------------------------------------------- input (3 x 2 tiles)
box(0.004, 0.015, 0.170, 0.965, '#f6f7f9', '#c9ced8', z=-1)
text(0.089, 0.945, 'Input (1 mm)', size=F_HEAD, weight='bold')
text(0.089, 0.898, '6×160×200×160', size=F_SUB, color=MUTED)
nn_in = d['nn_in'].numpy()
bg = sl(nn_in[0] + nn_in[1] + 0.4 * nn_in[2])
tiles = [('WM', None), ('GM', None), ('CSF', None), ('Necrosis', '#e74c3c'), ('Edema', '#f1c40f'), ('Enhancing', '#00b7ff')]
tw = 0.070
for i, (nm, colr) in enumerate(tiles):
    xx, yy = 0.014 + (i % 2) * (tw + 0.010), [0.600, 0.330, 0.060][i // 2]
    img = sl(nn_in[i])
    if colr is None:
        _, th, _ = img_ax(xx, yy, tw, img, vmin=0, vmax=1)
    else:
        ax, th, _ = img_ax(xx, yy, tw, bg, vmin=0, vmax=3.2)
        ax.imshow(np.ma.masked_less(img, 0.5), cmap=ListedColormap([colr]), origin='lower', interpolation='nearest')
    text(xx + tw / 2, yy + th + 0.022, nm, size=14, weight='bold')

# ----------------------------------------------------------------------------- encoder: grid-resolution path (top), global path (bottom)
L0 = stack(0.198, Y_TOP, 0.075, patch[0], 'Patch embed')
arrow((0.176, Y_TOP), (L0[0] - 0.005, Y_TOP))
L1 = stack(L0[1] + 0.036, Y_TOP, 0.075, local[0], 'Local context')
arrow((L0[1] + 0.005, Y_TOP), (L1[0] - 0.005, Y_TOP), color=C_ENC)

lmid = (L1[0] + L1[1]) / 2
D1 = stack(lmid - (0.062 + 3 * DX) / 2, Y_BOT, 0.062, downs[0][0], 'Down 1')
D2 = stack(D1[1] + 0.030, Y_BOT, 0.050, downs[1][0], 'Down 2')
D3 = stack(D2[1] + 0.030, Y_BOT, 0.050, downs[2][0], 'Global')
arrow((lmid, L1[2] - 0.098), (lmid, D1[3] + 0.008), color=C_ENC)
text(lmid + 0.008, (L1[2] - 0.098 + D1[3]) / 2, 'stride 2', size=F_SUB, color=MUTED, ha='left')
arrow((D1[1] + 0.005, Y_BOT), (D2[0] - 0.005, Y_BOT), color=C_ENC)
arrow((D2[1] + 0.005, Y_BOT), (D3[0] - 0.005, Y_BOT), color=C_ENC)

# ----------------------------------------------------------------------------- heads
HX, HW, HH = 0.630, 0.112, 0.15
box(HX, Y_TOP - HH / 2, HW, HH, 'white', C_GEO, lw=2.0)
text(HX + HW / 2, Y_TOP + 0.030, 'Geometry\nhead', size=F_LAB, weight='bold', color=C_GEO, linespacing=1.1)
text(HX + HW / 2, Y_TOP - 0.045, 'conv → sigmoid', size=F_SUB - 1, color=MUTED)
arrow((L1[1] + 0.005, Y_TOP + 0.035), (HX - 0.004, Y_TOP + 0.035), color=C_ENC)
dmid = (D3[0] + D3[1]) / 2
path([(dmid, D3[3] + 0.006), (dmid, Y_TOP - 0.035), (HX - 0.004, Y_TOP - 0.035)], color=C_ENC)
text(dmid + 0.008, (D3[3] + Y_TOP) / 2 - 0.03, 'upsample', size=F_SUB, color=MUTED, ha='left')

box(HX, Y_BOT - HH / 2, HW, HH, 'white', C_TH, lw=2.0)
text(HX + HW / 2, Y_BOT + 0.030, 'Parameter\nhead', size=F_LAB, weight='bold', color=C_TH, linespacing=1.1)
text(HX + HW / 2, Y_BOT - 0.045, 'pool → MLP', size=F_SUB - 1, color=MUTED)
arrow((D3[1] + 0.005, Y_BOT), (HX - 0.004, Y_BOT), color=C_ENC)

# ----------------------------------------------------------------------------- outputs
OX, OW = 0.765, 0.231
box(OX, 0.015, OW, 0.965, '#f4f9f6', '#b9dcc8', z=-1)

# learned geometry: the geometry head's W and G_m (log scale: ~1e-3 outside the tumour, ~1 inside)
g_np = geo.numpy()
gw2 = 0.086
cols = [OX + 0.010, OX + 0.010 + gw2 + 0.008]
lognorm = LogNorm(1e-4, 1)
GY = Y_TOP - gw2 * FW / FH * 50 / 40 / 2 - 0.03
text(OX + OW / 2, 0.945, 'Learned geometry', size=F_HEAD - 1, color=C_GEO, weight='bold')
for ci, nm in enumerate(['W', r'$G_m$']):
    _, hh, im = img_ax(cols[ci], GY, gw2, np.clip(sl(g_np[ci]), 1e-4, 1), norm=lognorm, edge=C_GEO, lw=2.6)
    text(cols[ci] + gw2 / 2, GY + hh + 0.035, nm, size=F_HEAD, weight='bold')
cax = fig.add_axes([cols[1] + gw2 + 0.005, GY, 0.006, hh])
cb = fig.colorbar(im, cax=cax, ticks=[1e-4, 1e-2, 1])
cb.ax.tick_params(labelsize=11.5)
cb.outline.set_linewidth(0.6)
arrow((HX + HW + 0.004, Y_TOP), (cols[0] - 0.004, Y_TOP), color=C_GEO)

# theta
tx0, tw_ = OX + 0.010, OW - 0.020
box(tx0, Y_BOT - 0.11, tw_, 0.22, 'white', C_TH, lw=2.0)
text(tx0 + tw_ / 2, Y_BOT + 0.055, r'PDE parameters $\theta$', size=F_HEAD - 1, weight='bold', color=C_TH)
text(tx0 + tw_ / 2, Y_BOT - 0.040, r'$\mu_D$      $\rho$      $r$', size=22)
arrow((HX + HW + 0.004, Y_BOT), (tx0 - 0.003, Y_BOT), color=C_TH)

for ext in ('png', 'pdf'):
    fig.savefig(HERE / f'peds_cnn_diagram.{ext}', dpi=250, facecolor='white', bbox_inches='tight', pad_inches=0.04)
print('saved', HERE / 'peds_cnn_diagram.png')
