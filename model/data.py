"""Patient loading, characteristic parameters, preprocessing to the low-fidelity grid, and the train / test split.

Each patient is preprocessed once and cached in CACHE / f'h{h}' / f'{name}.pt' (about 20 MB, mostly the 1-mm network input).
"""
import json
import math

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from .config import BOX, CACHE, CTV_MARGIN, DATA, PADV, REC_DEFS, SPLIT_FILE, get_device, grid_shape

SITE = lambda name: {'Patient': 'LUMIERE', 'RHUH': 'RHUH', 'tum': 'TUM-GBM'}[name.split('-')[0].split('_')[0]]


# ---------------------------------------------------------------- loading
def load_patient(name):
    """1-mm arrays of one patient. Tissue maps are renormalized inside the tumor (Pwm + Pgm = 1 there), as in pinngbm-torch."""
    pdir = DATA / name
    ld = lambda f: np.asanyarray(nib.load(pdir / f'{f}.nii.gz').dataobj).astype(np.float32)
    Pwm, Pgm, Pcsf = ld('wm_pbmap'), ld('gm_pbmap'), ld('csf_pbmap')
    seg, rec = np.rint(ld('tumor_seg')), np.rint(ld('recurrence_preop'))
    brain = binary_fill_holes(ld('t1c_bet_mask') > 0)
    mask_wt, mask_tc = np.isin(seg, [1, 2, 3]), np.isin(seg, [1, 3])
    tot = Pwm + Pgm
    Pwm = np.where(mask_wt, np.where(tot > 1e-6, Pwm / np.maximum(tot, 1e-6), 0.5), Pwm).astype(np.float32)
    Pgm = np.where(mask_wt, np.where(tot > 1e-6, Pgm / np.maximum(tot, 1e-6), 0.5), Pgm).astype(np.float32)
    soc = (distance_transform_edt(~mask_tc) <= CTV_MARGIN) & brain if mask_tc.any() else np.zeros_like(brain)
    return dict(Pwm=Pwm, Pgm=Pgm, Pcsf=Pcsf, seg=seg, rec=rec, brain=brain, mask_wt=mask_wt, mask_tc=mask_tc, soc=soc)


def box_lo(brain):
    """Corner of the fixed 1-mm box, centred on the brain (in padded image coordinates)."""
    idx = np.argwhere(brain)
    centre = (idx.min(0) + idx.max(0) + 1) / 2 + PADV
    return np.round(centre - BOX / 2).astype(int)


def to_box(a, lo):
    return np.pad(a, PADV)[tuple(slice(l, l + s) for l, s in zip(lo, BOX))]


def from_box(a, lo, shape):
    big = np.zeros(np.add(shape, 2 * PADV), np.float32)
    big[tuple(slice(l, l + s) for l, s in zip(lo, BOX))] = a
    return big[(slice(PADV, -PADV),) * 3]


# ---------------------------------------------------------------- characteristic parameters (as in fdm/fdm_coverage.py)
UC_FLAIR, UC_T1GD = 0.35, 0.6  # visibility thresholds of the tumor-cell density on FLAIR / T1Gd
EPS = 3.0                      # phase-field interface width [mm]


def solve_sph(D, rho, T, R=180):
    """1-D spherical Fisher-KPP, du/dt = D (u_rr + 2/r u_r) + rho u (1-u), zero flux at r = 0, R. Returns u(r, T)."""
    r = np.arange(R + 1.0)
    u = 0.1 * np.exp(-0.1 * r**2)
    n = int(np.ceil(T / (0.9 / (6 * D)))); dt = T / n
    for _ in range(n):
        up, um = np.roll(u, -1), np.roll(u, 1)
        L = up - 2 * u + um + np.divide(up - um, r, out=np.zeros_like(u), where=r > 0)
        L[0], L[-1] = 6 * (u[1] - u[0]), 2 * (u[-2] - u[-1])
        u = u + dt * (D * L + rho * u * (1 - u))
    return u


def char_params(R_flair, R_t1gd):
    """Characteristic D [mm^2/day] and rho [1/day] (PINN-GBM App. E): grid search so that the 1-D solution's u = 0.35 / 0.6 radii match the
    FLAIR / T1Gd tumor radii, with L = FLAIR radius and T = L / sqrt(D rho). Returns (D, rho, T, L); D = rho = None if no candidate fits."""
    L, best = np.ceil(R_flair), (np.inf, None, None, None)
    for D in np.linspace(0.1, 1.0, 10):
        for rho in np.linspace(0.01, 0.1, 10):
            T = L / np.sqrt(D * rho)
            u = solve_sph(D, rho, T)
            if u[-1] >= UC_FLAIR:
                continue
            err = abs(np.argmax(u < UC_FLAIR) - R_flair) / (R_flair + 1e-3) + abs(np.argmax(u < UC_T1GD) - R_t1gd) / (R_t1gd + 1e-3)
            if err < best[0]:
                best = (err, D, rho, T)
    return best[1], best[2], best[3], L


def phase_field(indicator, n_iter=100):
    """Smooth brain indicator: a short Cahn-Hilliard run (diffuse-domain boundary of width EPS)."""
    ddx = lambda a, ax: (torch.roll(a, -1, ax) - torch.roll(a, 1, ax)) / 2
    lap = lambda a: sum(torch.roll(a, 1, ax) + torch.roll(a, -1, ax) for ax in range(3)) - 6 * a
    phi = indicator
    for _ in range(n_iter):
        mu = 0.5 * phi * (1 - phi) * (1 - 2 * phi) - EPS**2 * lap(phi)
        M = phi * (1 - phi) + 1e-3
        phi = (phi + sum(ddx(M * ddx(mu, ax), ax) for ax in range(3)) / (16 * EPS)).clamp(0, 1)
    return phi


# ---------------------------------------------------------------- preprocessing
def preprocess(name, h, cache_dir=CACHE):
    """Everything the model needs for one patient on the h-mm grid; cached. Uses only pre-operative data, except the recurrence fields
    (`rec_*`, used by the training loss) and the SOC volume `k` (plan size, computed from the pre-op tumor core)."""
    f = cache_dir / f'h{h}' / f'{name}.pt'
    if f.exists():
        return torch.load(f)
    d = load_patient(name)
    lo = box_lo(d['brain'])
    bx = lambda a: to_box(a, lo)
    Pwm, Pgm, Pcsf, seg, rec, brain = bx(d['Pwm']), bx(d['Pgm']), bx(d['Pcsf']), bx(d['seg']), bx(d['rec']), bx(d['brain'])
    phi = phase_field(torch.tensor(((Pwm + Pgm) > np.maximum(0.1, Pcsf)).astype(np.float32), device=get_device())).cpu().numpy()
    # characteristic parameters from the pre-op segmentation (x0 = core centroid, radii = farthest tumor voxel from it)
    centre = d['mask_tc'] if d['mask_tc'].any() else d['mask_wt']
    x0_img = np.argwhere(centre).mean(0) if centre.any() else np.array(d['brain'].shape) / 2
    dist = lambda m: np.linalg.norm(np.argwhere(m) - x0_img, axis=1).max() if m.any() else 0.0
    D, rho, T, L = char_params(dist(d['mask_wt']), dist(d['mask_tc'])) if d['mask_wt'].any() else (None, None, 0., 0.)
    valid = bool(D is not None and T > 0 and d['mask_tc'].any())  # no tumor core -> empty SOC plan; filled with training medians later
    # pool to the h-mm grid (pad the box at the high end to a multiple of h; the padding lies outside every brain)
    pool = lambda a: F.avg_pool3d(torch.as_tensor(np.pad(np.asarray(a, np.float32), [(0, (-b) % h) for b in BOX]))[None, None], h)[0, 0]
    q = lambda a: torch.from_numpy(np.clip(np.rint(a * 255), 0, 255).astype(np.uint8))
    out = {
        'name': name, 'h': h,
        'x1mm': torch.stack([q(Pwm), q(Pgm), q(Pcsf), torch.from_numpy(seg.astype(np.uint8))]),  # network input: WM, GM, CSF, tumor labels
        'Pwm': pool(Pwm), 'Pgm': pool(Pgm), 'phi': pool(phi), 'brain': pool(brain) > 0.5,       # atlas geometry on the grid
        **{f'rec_{k}': pool(np.isin(rec, v)) for k, v in REC_DEFS.items()},                     # recurrence (training target only)
        'x0': torch.tensor(np.argwhere(centre).mean(0) + PADV - lo if centre.any() else BOX / 2, dtype=torch.float32),  # seed, 1-mm box coords
        'lo': torch.tensor(lo),
        'D': float(D or 0.), 'rho': float(rho or 0.), 'T': float(T), 'L': float(L), 'valid': valid,
        'k': int(round(d['soc'].sum() / h**3)), 'k1': int(d['soc'].sum()),                        # plan volume in cells / in 1-mm voxels
        'n_wt': int(d['mask_wt'].sum()), 'n_tc': int(d['mask_tc'].sum()),
    }
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, f)
    return out


class PatientCache(dict):
    """name -> preprocessed patient on the h-mm grid, loaded from disk on access (keeps RAM low). Patients without valid characteristic
    parameters get the median of the training patients (`fill`), and every patient gets its scalar features `feat`."""

    def __init__(self, h, fill, cache_dir=CACHE):
        super().__init__()
        self.h, self.fill, self.cache_dir = h, fill, cache_dir

    def __missing__(self, name):
        c = preprocess(name, self.h, self.cache_dir)
        if not c['valid']:
            c.update({k: self.fill[k] for k in ['D', 'rho', 'T', 'L']})
        c['feat'] = torch.tensor([math.log(c['D'] / c['rho']), c['L'] / 50, math.log1p(c['n_wt']) / 10, math.log1p(c['n_tc']) / 10],
                                 dtype=torch.float32)
        return c


def make_cache(h, train_names, cache_dir=CACHE):
    """Preprocess the given training patients (if needed) and return a PatientCache whose fallback parameters are their medians."""
    raw = [preprocess(n, h, cache_dir) for n in train_names]
    fill = {k: float(np.median([c[k] for c in raw if c['valid']])) for k in ['D', 'rho', 'T', 'L']}
    return PatientCache(h, fill, cache_dir)


def trainable(c):
    """Patients that enter the loss: valid parameters, a non-empty SOC plan and a non-empty core recurrence."""
    return c['valid'] and c['k'] > 0 and bool(c['rec_core'].sum() > 0)


def to_device(c, dev, flip=False):
    """Cached patient -> tensors on dev. Builds the 6-channel 1-mm network input (WM, GM, CSF, labels 1, 2, 3) and the pre-op segmentation
    on the grid. flip=True mirrors left-right (axis 0) for augmentation."""
    h = c['h']
    shape = grid_shape(h)
    d = {k: (v.to(dev).float() if v.is_floating_point() else v.to(dev)) if torch.is_tensor(v) else v for k, v in c.items()}
    x = d['x1mm'].float()
    pad = [g * h - b for g, b in zip(shape, BOX)]
    if any(pad):
        x = F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0]))
    d['nn_in'] = torch.stack([x[0] / 255, x[1] / 255, x[2] / 255, x[3] == 1, x[3] == 2, x[3] == 3]).float()
    d['prior'] = torch.stack([d['Pwm'], d['Pgm']])
    seg = x[3][None, None]
    d['seg_wt'] = F.avg_pool3d((seg > 0).float(), h)[0, 0]                         # whole tumor (labels 1-3), cell fractions
    d['seg_tc'] = F.avg_pool3d(((seg == 1) | (seg == 3)).float(), h)[0, 0]         # tumor core (labels 1, 3)
    if flip:
        for k in ['Pwm', 'Pgm', 'phi', 'brain', 'rec_enhancing', 'rec_core', 'seg_wt', 'seg_tc']:
            d[k] = d[k].flip(0)
        d['nn_in'], d['prior'] = d['nn_in'].flip(1), d['prior'].flip(1)
        d['x0'] = d['x0'].clone(); d['x0'][0] = float(shape[0] * h) - 1 - d['x0'][0]
    return d


# ---------------------------------------------------------------- split
def make_split(n_test=81, seed=0):
    """Fixed train / test split, stratified by site (largest-remainder rounding). Stored in SPLIT_FILE; an existing file is always reused."""
    if SPLIT_FILE.exists():
        return json.loads(SPLIT_FILE.read_text())
    names = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    sites = {s: sorted(n for n in names if SITE(n) == s) for s in sorted({SITE(n) for n in names})}
    quota = {s: len(v) * n_test / len(names) for s, v in sites.items()}
    n = {s: math.floor(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: quota[s] - n[s], reverse=True)[:n_test - sum(n.values())]:
        n[s] += 1
    rng = np.random.default_rng(seed)
    test = sorted(x for s in sorted(n, key=lambda s: -len(sites[s])) for x in rng.choice(sites[s], n[s], replace=False))
    split = {'train': [x for x in names if x not in test], 'test': test}
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split, indent=1))
    return split
