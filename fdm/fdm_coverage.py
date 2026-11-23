"""FDM characteristic solution of the PINNGBM tumor-growth PDE, scored with PREDICT-GBM recurrence coverage.

For every patient: build the brain geometry, pick characteristic D, rho, L by a 1D grid search (PINNGBM App. E),
solve the 3D Fisher-KPP PDE with finite differences (mu_D = mu_R = 1), and compute recurrence coverage of an
iso-volumetric plan, next to the standard-of-care (SOC) plan and the released PINN-GBM prediction.
Uncertainty = spread over patients (mean +/- standard error), no bootstrap.

Run from the project root:  .venv/bin/python fdm/fdm_coverage.py
Per-patient rows are appended to data/fdm_coverage/per_patient.csv, so an interrupted run resumes where it stopped.
"""
import logging
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/predict_gbm'
OUT = ROOT / 'data/fdm_coverage'
DEV = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
log = logging.getLogger('fdm_coverage')

UC_FLAIR, UC_T1GD = 0.35, 0.6  # characteristic visibility thresholds of tumor-cell density (FLAIR, T1Gd)
EPS = 3.0                      # phase-field interface width [mm]
CTV_MARGIN = 15                # SOC margin around the tumor core [mm]
REC_DEFS = {'enhancing': [3], 'core': [1, 3], 'all': [1, 2, 3]}  # recurrence labels (paper Table 2a, 2b, evaluate.py "_all")
PLANS = ['SOC', 'FDM', 'PINN-GBM']


# ---------- finite differences on the 1 mm voxel grid ----------
def ddx(a, ax):  # central first derivative
    return (torch.roll(a, -1, ax) - torch.roll(a, 1, ax)) / 2


def lap(a):  # 7-point Laplacian
    return sum(torch.roll(a, 1, ax) + torch.roll(a, -1, ax) for ax in range(3)) - 6 * a


def phase_field(brain_indicator, n_iter=100):
    """Smooth the brain indicator with a short Cahn-Hilliard run: d(phi)/dt = div(M grad(g'(phi) - eps^2 lap(phi)))."""
    phi = brain_indicator
    for _ in range(n_iter):
        mu = 0.5 * phi * (1 - phi) * (1 - 2 * phi) - EPS**2 * lap(phi)  # g = phi^2 (1-phi)^2 / 4 double well
        M = phi * (1 - phi) + 1e-3                                      # degenerate mobility
        phi = (phi + sum(ddx(M * ddx(mu, ax), ax) for ax in range(3)) / (16 * EPS)).clamp(0, 1)  # dt = h^4/(16 eps)
    return phi


def solve_sph(D, rho, T, R=180):
    """1D spherical Fisher-KPP: du/dt = D (u_rr + 2/r u_r) + rho u (1-u), u_r = 0 at r = 0, R. Returns u(r, T)."""
    r = np.arange(R + 1.0)
    u = 0.1 * np.exp(-0.1 * r**2)
    n = int(np.ceil(T / (0.9 / (6 * D)))); dt = T / n  # CFL-stable explicit Euler
    for _ in range(n):
        up, um = np.roll(u, -1), np.roll(u, 1)
        L = up - 2 * u + um + np.divide(up - um, r, out=np.zeros_like(u), where=r > 0)
        L[0], L[-1] = 6 * (u[1] - u[0]), 2 * (u[-2] - u[-1])
        u = u + dt * (D * L + rho * u * (1 - u))
    return u


def char_params(R_flair, R_t1gd):
    """Grid search D_bar [mm^2/day], rho_bar [1/day] with L_bar = FLAIR radius, T_bar = L_bar / sqrt(D_bar rho_bar),
    so the simulated u = 0.35 / 0.6 radii match the FLAIR / T1Gd segmentation radii."""
    L_bar, best = np.ceil(R_flair), (np.inf, None, None, None)
    for D in np.linspace(0.1, 1.0, 10):
        for rho in np.linspace(0.01, 0.1, 10):
            T = L_bar / np.sqrt(D * rho)
            u = solve_sph(D, rho, T)
            if u[-1] >= UC_FLAIR:  # tumor fills the whole sphere: radius undefined
                continue
            err = (abs(np.argmax(u < UC_FLAIR) - R_flair) / (R_flair + 1e-3)
                   + abs(np.argmax(u < UC_T1GD) - R_t1gd) / (R_t1gd + 1e-3))
            if err < best[0]:
                best = (err, D, rho, T)
    return best[1:]


def solve_fdm(Pwm, Pgm, phi, x0, D, rho, T):
    """3D diffuse-domain Fisher-KPP, non-divergence form, explicit Euler:
    du/dt = grad(D phi).grad(u) + D phi lap(u) + rho phi u (1-u),  D(x) = D_w (Pwm + Pgm / 10)."""
    Dphi = D * (Pwm + Pgm / 10) * phi
    gDphi = [ddx(Dphi, ax) for ax in range(3)]
    idx = torch.stack(torch.meshgrid(*[torch.arange(s, device=DEV) for s in Pwm.shape], indexing='ij'))
    u = 0.1 * torch.exp(-0.1 * ((idx - torch.tensor(x0, device=DEV)[:, None, None, None]) ** 2).sum(0))
    n = int(np.ceil(T / (0.99 / (6 * Dphi.max().item())))); dt = T / n  # CFL: dt <= h^2 / (6 D_max)
    for _ in range(n):
        du = sum(g * ddx(u, ax) for ax, g in enumerate(gDphi)) + Dphi * lap(u) + rho * phi * u * (1 - u)
        u = (u + dt * du).clamp(0, 1)
    return (phi * u).cpu().numpy(), n


# ---------- one patient ----------
def topk(score, brain, k):
    """Iso-volumetric plan: the k highest-scoring brain voxels."""
    order = np.argsort(np.where(brain, score, -1), axis=None)
    plan = np.zeros(score.shape, bool)
    plan.flat[order[len(order) - k:]] = True
    return plan


def run_patient(pdir):
    load = lambda f: np.asanyarray(nib.load(pdir / f'{f}.nii.gz').dataobj).astype(np.float32)
    Pwm, Pgm, Pcsf = load('wm_pbmap'), load('gm_pbmap'), load('csf_pbmap')
    seg, rec = np.rint(load('tumor_seg')), np.rint(load('recurrence_preop'))
    brain = binary_fill_holes(load('t1c_bet_mask') > 0)
    mask_wt, mask_tc = np.isin(seg, [1, 2, 3]), np.isin(seg, [1, 3])

    # Tissue maps are unreliable inside the tumor: renormalize so Pwm + Pgm = 1 there (pinngbm-torch Engine.py)
    tot = Pwm + Pgm
    Pwm = np.where(mask_wt, np.where(tot > 1e-6, Pwm / np.maximum(tot, 1e-6), 0.5), Pwm)
    Pgm = np.where(mask_wt, np.where(tot > 1e-6, Pgm / np.maximum(tot, 1e-6), 0.5), Pgm)

    # Image features: centroid of the tumor core (whole tumor if no core) and max FLAIR / T1Gd radii
    x0 = np.argwhere(mask_tc if mask_tc.any() else mask_wt).mean(0)
    dist = lambda m: np.linalg.norm(np.argwhere(m) - x0, axis=1).max() if m.any() else 0.0
    R_flair, R_t1gd = dist(mask_wt), dist(mask_tc)
    D, rho, T = char_params(R_flair, R_t1gd)

    # Solve on the brain bounding box (+10 voxel margin) for speed, then paste back into the full grid
    lo = np.maximum(np.argwhere(brain).min(0) - 10, 0)
    hi = np.minimum(np.argwhere(brain).max(0) + 11, brain.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    t = lambda a: torch.tensor(a[box], dtype=torch.float32, device=DEV)
    phi = phase_field(t(((Pwm + Pgm) > np.maximum(0.1, Pcsf)).astype(np.float32)))
    u_box, n_steps = solve_fdm(t(Pwm), t(Pgm), phi, (x0 - lo).astype(np.float32), D, rho, T)
    u_fdm = np.zeros(brain.shape, np.float32)
    u_fdm[box] = u_box

    # PREDICT-GBM evaluation: SOC = tumor core + 15 mm inside the brain; model plans have the same volume
    soc = (distance_transform_edt(~mask_tc) <= CTV_MARGIN) & brain
    k = int(soc.sum())
    plans = {'SOC': soc, 'FDM': topk(u_fdm, brain, k), 'PINN-GBM': topk(np.clip(load('pinngbm_pred'), 0, 1), brain, k)}

    site = {'Patient': 'LUMIERE', 'RHUH': 'RHUH', 'tum': 'TUM-GBM'}[pdir.name.split('-')[0].split('_')[0]]
    row = {'patient': pdir.name, 'site': site, 'D_bar': D, 'rho_bar': rho,
           'L_bar': np.ceil(R_flair), 'T_bar': T, 'steps': n_steps,
           'dice_flair': 2 * ((u_fdm > UC_FLAIR) & mask_wt).sum() / ((u_fdm > UC_FLAIR).sum() + mask_wt.sum()),
           'dice_t1gd': 2 * ((u_fdm > UC_T1GD) & mask_tc).sum() / ((u_fdm > UC_T1GD).sum() + max(mask_tc.sum(), 1))}
    for name, labels in REC_DEFS.items():
        r = np.isin(rec, labels)
        row[f'n_rec_{name}'] = int(r.sum())
        for p, plan in plans.items():  # coverage = |plan ∩ rec| / |rec|, 100% if the recurrence is empty (upstream rule)
            row[f'{p}_{name}'] = 100 * (plan & r).sum() / r.sum() if r.any() else 100.0
    return row


# ---------- cohort statistics ----------
def summarize(df):
    """Mean +/- standard error over patients, and paired differences with a Wilcoxon signed-rank test (as in the paper)."""
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    rows = []
    for group, g in [('ALL', df)] + list(df.groupby('site')):
        for name in REC_DEFS:
            row = {'group': group, 'recurrence': name, 'N': len(g)}
            for p in PLANS:
                c = g[f'{p}_{name}']
                row[p] = f'{c.mean():.2f} ± {se(c):.2f}'
            for a, b in [('FDM', 'SOC'), ('PINN-GBM', 'SOC'), ('FDM', 'PINN-GBM')]:
                d = g[f'{a}_{name}'] - g[f'{b}_{name}']
                try:
                    p_val = wilcoxon(d).pvalue
                except ValueError:  # all differences zero
                    p_val = np.nan
                row[f'{a} − {b}'] = f'{d.mean():+.2f} ± {se(d):.2f} (p={p_val:.2g})'
            rows.append(row)
    return pd.DataFrame(rows)


def main(patients=None):
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S',
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT / 'run.log')], force=True)
    csv = OUT / 'per_patient.csv'
    done = set(pd.read_csv(csv)['patient']) if csv.exists() else set()
    pdirs = sorted(p for p in DATA.iterdir() if p.is_dir() and (patients is None or p.name in patients))
    todo = [p for p in pdirs if p.name not in done]
    log.info(f'device={DEV}: {len(pdirs)} patients, {len(done & {p.name for p in pdirs})} already done, {len(todo)} to run')

    t_start, failed = time.time(), []
    for i, pdir in enumerate(todo, 1):
        t0 = time.time()
        try:
            row = run_patient(pdir)
        except Exception:
            log.exception(f'[{i}/{len(todo)}] {pdir.name} FAILED')
            failed.append(pdir.name)
            continue
        pd.DataFrame([row]).to_csv(csv, mode='a', header=not csv.exists(), index=False)
        eta = (time.time() - t_start) / i * (len(todo) - i)
        log.info(f'[{i}/{len(todo)}] {pdir.name}: {row["steps"]} steps, {time.time() - t0:.0f}s | enhancing coverage '
                 f'SOC {row["SOC_enhancing"]:.1f}  FDM {row["FDM_enhancing"]:.1f}  PINN-GBM {row["PINN-GBM_enhancing"]:.1f}'
                 f' | ETA {eta / 60:.0f} min')

    df = pd.read_csv(csv)
    df = df[df['patient'].isin([p.name for p in pdirs])]
    summary = summarize(df)
    summary.to_csv(OUT / 'summary.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        log.info(f'Coverage [%], mean ± SE over patients (failed: {failed or "none"})\n{summary.to_string(index=False)}')
    return df, summary


if __name__ == '__main__':
    main()
