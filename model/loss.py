"""Differentiable iso-volumetric coverage (soft plan with a volume constraint) and the training loss."""
import torch


def soft_threshold(lu, k, s):
    """tau with sum sigmoid((lu - tau) / s) = k (bisection); gradient via the implicit function theorem."""
    with torch.no_grad():
        a, b = lu.min(), lu.max()
        for _ in range(50):
            m = (a + b) / 2
            a, b = (m, b) if torch.sigmoid((lu - m) / s).sum() > k else (a, m)
        t0 = (a + b) / 2
        w = torch.sigmoid((lu - t0) / s); w = w * (1 - w)
    return t0 + (w * (lu - lu.detach())).sum() / w.sum()


def soft_coverage(u, brain, k, target, s):
    """Fraction of `target` covered by a soft plan of volume k (cells) in log-density: sigmoid((log u - tau) / s), sum over the brain = k."""
    lu = torch.log(u + 1e-8)
    tau = soft_threshold(lu[brain], k, s)
    return (torch.sigmoid((lu - tau) / s) * brain * target).sum() / target.sum()


def hard_coverage(u, brain, k, target):
    """Coverage of target by the k highest brain cells (1 if the target is empty, 0 if k = 0)."""
    if target.sum() <= 0:
        return 1.0
    if k <= 0:
        return 0.0
    thr = torch.topk(u[brain], k).values[-1]
    return ((((u >= thr) & brain) * target).sum() / target.sum()).item()


def recurrence_loss(u, d, s):
    """1 - soft coverage of the recurrence by the SOC-sized plan; enhancing voxels count twice (enhancing + core)."""
    return 1 - soft_coverage(u, d['brain'], d['k'], d['rec_enhancing'] + d['rec_core'], s)


def tumor_loss(u, d, s):
    """Tumor-fit term, same form as the recurrence term: 1 - soft coverage of the pre-op whole tumor and core by the level sets of u with
    their volumes (a soft Dice, since the volumes match); mean over the two."""
    Ls = [1 - soft_coverage(u, d['brain'], float(d[key].sum()), d[key], s) for key in ['seg_wt', 'seg_tc'] if d[key].sum() > 0]
    return sum(Ls) / len(Ls) if Ls else torch.zeros((), device=u.device)


def temperature(ep, epochs, s0=0.5, s1=0.1):
    """Geometric annealing of the soft-plan temperature from s0 (epoch 1) to s1 (last epoch)."""
    return s0 * (s1 / s0) ** ((ep - 1) / max(epochs - 1, 1))
