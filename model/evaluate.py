"""PREDICT-GBM evaluation at 1 mm: iso-volumetric radiotherapy plans and recurrence coverage, for PEDS and the released benchmark models.

Protocol (PredictGBM/predict_gbm/evaluation/evaluate.py, as in notebooks/benchmark_coverage.ipynb):
- SOC plan: tumor core (labels 1, 3) dilated by 15 mm, inside the hole-filled brain mask; its volume k sets the size of every plan;
- model plan: the k brain voxels with the highest predicted density (upstream `topk_plan`: stable sort, distance-fade fallback);
- coverage = |plan & recurrence| / |recurrence| [%], 100 % if the recurrence is empty; enhancing (label 3) and core (labels 1, 3).
"""
import nibabel as nib
import numpy as np
import pandas as pd
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.stats import wilcoxon

from .config import BOX, DATA, REC_DEFS
from .data import from_box, load_patient

BENCHMARK = {'gliodil': 'GliODIL', 'pinngbm': 'PINN-GBM', 'sbtc': 'SBTC', 'unet': 'U-Net'}  # released *_pred.nii.gz maps


def to_1mm(u, c, shape):
    """Solution on the h-mm grid -> full 1-mm image grid (trilinear upsampling, grid padding cropped, pasted back from the box)."""
    up = F.interpolate(u[None, None], scale_factor=c['h'], mode='trilinear', align_corners=False)[0, 0, :BOX[0], :BOX[1], :BOX[2]]
    return from_box(up.cpu().numpy(), c['lo'].tolist(), shape)


def _distance_fade(binary):
    inside = binary != 0
    if not inside.any():
        return np.zeros(binary.shape, np.float32)
    if inside.all():
        return np.ones(binary.shape, np.float32)
    dist = distance_transform_edt(~inside)
    fade = 1.0 - dist / dist.max()
    fade[inside] = 1.0
    return fade.astype(np.float32)


def topk_plan(scores, k, mask):
    """Upstream topk_plan: the k highest scores inside mask (stable sort); distance-fade fallback if the top-k has non-positive scores."""
    out = np.zeros(scores.shape, bool)
    cand = np.flatnonzero(mask)
    if k <= 0 or cand.size == 0:
        return out
    if k >= cand.size:
        out.flat[cand] = True
        return out
    s = np.nan_to_num(scores.astype(np.float32).flat[cand], nan=-np.inf, posinf=np.finfo(np.float32).max, neginf=-np.inf)
    order = np.argsort(s, kind='stable')
    out.flat[cand[order[-k:]]] = True
    sel = s[order[-k:]]
    if not (np.any(sel <= 0) or np.any(~np.isfinite(sel))):
        return out
    fade = _distance_fade(((scores > 0) & mask).astype(np.int32)).flat[cand]
    out[:] = False
    out.flat[cand[np.argsort(fade, kind='stable')[-k:]]] = True
    return out


def load_benchmark_prediction(name, method, shape):
    """Released prediction as upstream uses it: clipped to [0, 1]; U-Net logits are passed through a sigmoid first (see benchmark_coverage)."""
    pred = np.asanyarray(nib.load(DATA / name / f'{method}_pred.nii.gz').dataobj).astype(np.float32)
    assert pred.shape == shape
    if method == 'unet':
        pred = (1 / (1 + np.exp(-pred.astype(np.float64)))).astype(np.float32)
    if np.isin(pred, [0, 1]).all():
        pred = _distance_fade(pred)
    return np.clip(pred, 0, 1)


def coverage(plan, rec):
    return {k: 100 * (plan & np.isin(rec, v)).sum() / np.isin(rec, v).sum() if np.isin(rec, v).any() else 100.0 for k, v in REC_DEFS.items()}


def coverage_table(names, cache, peds, label='PEDS', baselines=True):
    """Long table (patient, method, enhancing, core) for PEDS ({name: u on the grid}), SOC and, if baselines, the released models."""
    rows = []
    for n in names:
        P = load_patient(n)
        k = int(P['soc'].sum())
        plans = {'SOC': P['soc'], label: topk_plan(to_1mm(peds[n], cache[n], P['brain'].shape), k, P['brain'])}
        if baselines:
            for m, lab in BENCHMARK.items():
                if (DATA / n / f'{m}_pred.nii.gz').exists():
                    plans[lab] = topk_plan(load_benchmark_prediction(n, m, P['brain'].shape), k, P['brain'])
        rows += [{'patient': n, 'method': m, **coverage(p, P['rec'])} for m, p in plans.items()]
    return pd.DataFrame(rows)


def summary(table, ours='PEDS', tie=0.01):
    """Per method: mean ± s.d., s.e., median; and ours minus the method: mean difference, wins / ties / losses (|diff| <= tie), Wilcoxon p."""
    out = {}
    for rec in REC_DEFS:
        w = table.pivot(index='patient', columns='method', values=rec)
        for m in w.columns:
            x = w[m]
            r = {f'{rec}: mean ± sd': f'{x.mean():.2f} ± {x.std(ddof=1):.2f}', f'{rec}: s.e.': f'{x.std(ddof=1) / np.sqrt(len(x)):.2f}'}
            if m != ours:
                d = w[ours] - x
                p = wilcoxon(d).pvalue if (d.abs() > 0).any() else np.nan
                r[f'{rec}: {ours} − method (W/T/L, p)'] = (f'{d.mean():+.2f} ({(d > tie).sum()}/{(d.abs() <= tie).sum()}/{(d < -tie).sum()}, '
                                                          f'p={p:.2g})')
            out.setdefault(m, {}).update(r)
    order = [ours] + [m for m in ['SOC', *BENCHMARK.values()] if m in out]
    return pd.DataFrame(out).T.reindex(order).fillna('—')
