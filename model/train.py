"""Forward pass through generator + solver, training loop with checkpoints, and the two-stage recipe of the final model."""
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from .config import ROOT, ModelConfig, TrainConfig
from .data import to_device, trainable
from .loss import recurrence_loss, temperature, tumor_loss
from .network import PEDSGenerator
from .solver import solve


# ---------------------------------------------------------------- forward / predict
def forward_patient(model, c, dev, flip=False):
    """One patient through the generator and the solver. Returns phi*u(T_bar), theta, learned geometry, and the device copy of the patient."""
    d = to_device(c, dev, flip)
    theta, geo = model(d['nn_in'][None], d['feat'][None], d['prior'][None], d['brain'][None])
    u, _ = solve(d, theta[0], geo[0, 0], geo[0, 1], c['h'])
    return u, theta[0], geo[0], d


@torch.no_grad()
def predict(model, cache, names, dev):
    """name -> {'u': solution on the grid, 'theta': parameters, 'geo': learned W, G} (eval mode, no augmentation)."""
    model.eval()
    out = {}
    for n in names:
        u, theta, geo, _ = forward_patient(model, cache[n], dev)
        out[n] = {'u': u, 'theta': theta, 'geo': geo}
    return out


def build_model(h, cfg, cache, fit_names, dev, seed=0):
    torch.manual_seed(seed)
    m = PEDSGenerator(h, cfg).to(dev)
    m.set_feature_norm(torch.stack([cache[n]['feat'] for n in fit_names]).to(dev))
    return m


# ---------------------------------------------------------------- run directories
def _save_atomic(obj, path):
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _logger(run_dir):
    log = logging.getLogger(f'peds_v1.{run_dir}')
    log.setLevel(logging.INFO); log.propagate = False
    for hd in list(log.handlers):
        log.removeHandler(hd); hd.close()
    fmt = logging.Formatter('%(asctime)s %(message)s', '%Y-%m-%d %H:%M:%S')
    for hd in [logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / 'train.log')]:
        hd.setFormatter(fmt); log.addHandler(hd)
    return log


def _git_commit():
    try:
        return subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ''


def finished(run_dir, epochs):
    f = run_dir / 'history.csv'
    return f.exists() and (run_dir / 'checkpoints/last.pt').exists() and len(pd.read_csv(f)) >= epochs


def load_run(run_dir, dev, which='last'):
    """Rebuild a trained model from run_dir/config.json and a checkpoint."""
    cfg = json.loads((run_dir / 'config.json').read_text())
    m = PEDSGenerator(cfg['train']['h'], ModelConfig(**cfg['model'])).to(dev)
    st = torch.load(run_dir / 'checkpoints' / f'{which}.pt', weights_only=False, map_location=dev)
    m.load_state_dict(st['model'])
    return m


# ---------------------------------------------------------------- training loop
def train(model, cache, names, tcfg: TrainConfig, dev, run_dir, val_names=None):
    """Mini-batch training through the PDE solver. Writes run_dir/{config.json, train.log, history.csv, checkpoints/}; checkpoints every
    epoch and resumes from checkpoints/last.pt. The last epoch is the model (no selection on held-out data)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ck = run_dir / 'checkpoints'; ck.mkdir(exist_ok=True)
    names = [n for n in names if trainable(cache[n])]
    cfg = {'model': asdict(model.cfg), 'train': tcfg.to_dict(), 'fit_names': names,
           'val_names': val_names, 'git_commit': _git_commit(), 'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    old = json.loads((run_dir / 'config.json').read_text()) if (run_dir / 'config.json').exists() else None
    if old and (old['model'] != cfg['model'] or old['train'] != cfg['train']):
        raise ValueError(f'{run_dir} holds a run with a different configuration; use another run_dir or delete it')
    (run_dir / 'config.json').write_text(json.dumps(old or cfg, indent=1))
    log = _logger(run_dir)
    rng = np.random.default_rng(tcfg.seed)
    mix = [model.w_geo_logit, model.w_theta_logit]
    rest = [p for p in model.parameters() if all(p is not q for q in mix)]
    opt = torch.optim.AdamW([{'params': rest, 'lr': tcfg.lr, 'weight_decay': tcfg.wd}, {'params': mix, 'lr': tcfg.lr_w, 'weight_decay': 0.}])
    start, hist = 1, []
    if (ck / 'last.pt').exists():
        st = torch.load(ck / 'last.pt', weights_only=False, map_location=dev)
        model.load_state_dict(st['model']); opt.load_state_dict(st['optimizer'])
        rng.bit_generator.state = st['rng']; torch.set_rng_state(st['torch_rng'].cpu())
        start, hist = st['epoch'] + 1, st['history']
        log.info(f'resumed from epoch {st["epoch"]}')
    log.info(f'training {len(names)} patients, epochs {start}..{tcfg.epochs}, h = {tcfg.h} mm, device {dev}')
    for ep in range(start, tcfg.epochs + 1):
        model.train(); t0 = time.time(); parts = []
        s = temperature(ep, tcfg.epochs, tcfg.s0, tcfg.s1)
        order = rng.permutation(names)
        for b in range(0, len(order), tcfg.batch):
            opt.zero_grad()
            chunk = order[b:b + tcfg.batch]
            for n in chunk:
                flip = tcfg.augment and rng.random() < 0.5
                u, theta, _, d = forward_patient(model, cache[n], dev, flip)
                L_rec, L_tum = recurrence_loss(u, d, s), tumor_loss(u, d, s)
                L = L_rec + tcfg.w_tumor * L_tum
                if not torch.isfinite(L):
                    log.info(f'  non-finite loss for {n}, skipped'); continue
                (L / len(chunk)).backward()
                parts.append((L.item(), L_rec.item(), L_tum.item()))
            opt.step()
        row = {'epoch': ep, 's': s, **dict(zip(['train_loss', 'rec_loss', 'tumor_loss'], np.mean(parts, 0).tolist())),
               'w_geo': model.w_geo.item(), 'w_theta': model.w_theta.item(), 'sec': time.time() - t0}
        if val_names:  # logged only; nothing is selected on it
            row['val_loss'] = validation_loss(model, cache, val_names, tcfg, dev)
        hist.append(row)
        log.info('  '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()))
        state = {'epoch': ep, 'model': model.state_dict(), 'optimizer': opt.state_dict(), 'rng': rng.bit_generator.state,
                 'torch_rng': torch.get_rng_state(), 'history': hist}
        _save_atomic(state, ck / 'last.pt')
        pd.DataFrame(hist).to_csv(run_dir / 'history.csv', index=False)
    return pd.DataFrame(hist).set_index('epoch')


@torch.no_grad()
def validation_loss(model, cache, names, tcfg, dev):
    """Training objective at the final temperature s1 on held-out patients."""
    names = [n for n in names if trainable(cache[n])]
    pr, Ls = predict(model, cache, names, dev), []
    for n in names:
        d = to_device(cache[n], dev)
        Ls.append((recurrence_loss(pr[n]['u'], d, tcfg.s1) + tcfg.w_tumor * tumor_loss(pr[n]['u'], d, tcfg.s1)).item())
    return float(np.mean(Ls))


# ---------------------------------------------------------------- the final recipe
def mu_prior(model, cache, fit_names, dev):
    """Median mu_D, mu_R that a trained model predicts on its training patients."""
    names = [n for n in fit_names if trainable(cache[n])]
    pr = predict(model, cache, names, dev)
    return {'mu_D0': float(np.median([pr[n]['theta'][0].exp().item() for n in names])),
            'mu_R0': float(np.median([pr[n]['theta'][1].exp().item() for n in names])), 'n': len(names)}


def train_stage(run_dir, h, mcfg, tcfg, cache, fit_names, dev, val_names=None):
    """Train (or resume, or just load) one run. Returns the trained model."""
    model = build_model(h, mcfg, cache, fit_names, dev, tcfg.seed)
    if not finished(run_dir, tcfg.epochs):
        train(model, cache, fit_names, tcfg, dev, run_dir, val_names)
    return load_run(run_dir, dev)


def train_final(run_root, cache, fit_names, dev, tcfg=TrainConfig(), seeds=(0, 1, 2), mcfg=ModelConfig(), val_names=None):
    """Stage 1: train with theta_prior = 0 (characteristic parameters). mu^0 = median mu it predicts on the training patients.
    Stage 2 (one run per seed): the same model, started at theta_prior = (log mu_D^0, log mu_R^0, 0, ...). Returns the stage-2 run dirs."""
    s1_dir = run_root / 'stage1'
    m1 = train_stage(s1_dir, tcfg.h, mcfg, TrainConfig(**{**tcfg.to_dict(), 'seed': 0}), cache, fit_names, dev, val_names)
    f = s1_dir / 'mu_prior.json'
    if not f.exists():
        f.write_text(json.dumps(mu_prior(m1, cache, fit_names, dev), indent=1))
    mu0 = json.loads(f.read_text())
    print(f"stage 1 done: mu0 = ({mu0['mu_D0']:.4f}, {mu0['mu_R0']:.4f}) from {mu0['n']} training patients", flush=True)
    m2cfg = ModelConfig(**{**asdict(mcfg), 'theta_prior': [float(np.log(mu0['mu_D0'])), float(np.log(mu0['mu_R0'])), 0., 0., 0., 0.]})
    dirs = []
    for sd in seeds:
        rd = run_root / f'stage2_seed{sd}'
        train_stage(rd, tcfg.h, m2cfg, TrainConfig(**{**tcfg.to_dict(), 'seed': sd}), cache, fit_names, dev, val_names)
        dirs.append(rd)
    return dirs


@torch.no_grad()
def ensemble_predict(run_dirs, cache, names, dev):
    """Mean solution u over the models in run_dirs, plus each model's mu_D, mu_R. Returns ({name: u}, DataFrame of parameters)."""
    acc, params = {n: 0. for n in names}, []
    for rd in run_dirs:
        m = load_run(rd, dev)
        pr = predict(m, cache, names, dev)
        for n in names:
            acc[n] = acc[n] + pr[n]['u'] / len(run_dirs)
            params.append({'run': rd.name, 'patient': n, 'mu_D': pr[n]['theta'][0].exp().item(), 'mu_R': pr[n]['theta'][1].exp().item()})
    return acc, pd.DataFrame(params)
