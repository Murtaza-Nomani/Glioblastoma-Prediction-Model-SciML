"""Differentiable low-fidelity Fisher-KPP solver on the h-mm grid (diffuse-domain form, explicit Euler at the CFL limit).

    du/dt = grad(D phi) . grad(u) + D phi lap(u) + rho phi u (1 - u),    D(x) = mu_D D_bar (W(x) + G(x) / r),   rho = mu_R rho_bar

W, G are the white / grey matter fields (atlas or learned), phi the phase field of the brain, r = D_w / D_g = 10. The solution is run to the
characteristic time T_bar. Steps are taken in chunks under torch.utils.checkpoint, so memory stays constant in the number of steps.
"""
import math

import torch
from torch.utils.checkpoint import checkpoint


def shift(a, s, ax):
    """a shifted by s cells along ax, replicate (zero-flux) boundary."""
    idx = torch.clamp(torch.arange(a.shape[ax], device=a.device) + s, 0, a.shape[ax] - 1)
    return a.index_select(ax, idx)


def ddx(a, ax, h):
    return (shift(a, 1, ax) - shift(a, -1, ax)) / (2 * h)


def lap(a, h):
    return (sum(shift(a, 1, ax) + shift(a, -1, ax) for ax in range(3)) - 6 * a) / h**2


def seed(x0, shape, h):
    """u0 = 0.1 exp(-0.1 |x - x0|^2) averaged over each cell in closed form (differentiable in x0); x0 in 1-mm box coordinates."""
    a, u = math.sqrt(0.1), 0.1
    for ax, n in enumerate(shape):
        e = torch.arange(n + 1, device=x0.device, dtype=x0.dtype) * h - 0.5
        g = torch.erf(a * (e - x0[ax]))
        view = [1, 1, 1]; view[ax] = n
        u = u * ((g[1:] - g[:-1]) * math.sqrt(math.pi) / (2 * a * h)).view(view)
    return u


def fk_steps(u, Dphi, gx, gy, gz, rphi, dt, n, h):
    for _ in range(n):
        du = gx * ddx(u, 0, h) + gy * ddx(u, 1, h) + gz * ddx(u, 2, h) + Dphi * lap(u, h) + rphi * u * (1 - u)
        u = (u + dt * du).clamp(0, 1)
    return u


def solve(c, theta, wm, gm, h, chunk=32):
    """phi * u(T_bar) and the number of time steps.

    c: patient on the device (to_device); theta = [log mu_D, log mu_R, log(r/10), dx0, dy0, dz0]; wm, gm: tissue fields on the grid."""
    muD, muR, ratio = theta[0].exp(), theta[1].exp(), 10 * theta[2].exp()
    Dphi = muD * c['D'] * (wm + gm / ratio) * c['phi']
    g = [ddx(Dphi, ax, h) for ax in range(3)]
    rphi = muR * c['rho'] * c['phi']
    u = seed(c['x0'] + theta[3:], Dphi.shape, h)
    dt_max = 0.99 * h**2 / (6 * Dphi.max().item())   # CFL: dt <= h^2 / (6 D_max)
    n = math.ceil(c['T'] / dt_max) if c['T'] > 0 else 0
    for i in range(0, n, chunk):
        args = (u, Dphi, *g, rphi, c['T'] / n, min(chunk, n - i), h)
        u = checkpoint(fk_steps, *args, use_reentrant=False) if torch.is_grad_enabled() else fk_steps(*args)
    return c['phi'] * u, n
