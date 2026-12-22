"""Finding the minimum-energy path between two states.

The nudged elastic band relaxes a chain of images between two fixed end
states. Each image feels the energy force perpendicular to the path and a
spring force along it; the highest image can "climb" to the saddle.

References: G. Henkelman, H. Jonsson, J. Chem. Phys. 113, 9978 (2000)
(improved tangent); G. Henkelman, B. P. Uberuaga, H. Jonsson, J. Chem. Phys.
113, 9901 (2000) (climbing image); E. Bitzek et al., Phys. Rev. Lett. 97,
170201 (2006) (FIRE relaxation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landscape import Landscape


@dataclass
class NebResult:
    images: np.ndarray       # (n_images, n_unknowns), end states included
    energies: np.ndarray
    iterations: int
    converged: bool
    max_force: float
    climbing: int | None     # index of the climbing image, if used
    message: str = ""

    @property
    def saddle(self) -> np.ndarray:
        return self.images[int(np.argmax(self.energies))]


def resample(points, n: int) -> np.ndarray:
    """``n`` points equally spaced by arc length along a polyline."""
    P = np.asarray(points, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] == 0.0:
        raise ValueError("the path has zero length")
    t = np.linspace(0.0, s[-1], n)
    return np.array([np.interp(t, s, P[:, j]) for j in range(P.shape[1])]).T


def descent_path(landscape: Landscape, x0, step: float = 1e-2, gtol: float = 1e-8,
                 max_steps: int = 100_000) -> np.ndarray:
    """Points visited by walking downhill from ``x0`` with fixed step length.

    Starting just off a saddle, this traces the slide into one basin. Two
    such walks, one from each side, give a starting guess for the elastic
    band (the strategy of Wan et al. 2024).
    """
    x = np.asarray(x0, float).copy()
    pts = [x.copy()]
    E_prev = landscape.E(x)
    for _ in range(max_steps):
        g = landscape.grad(x)
        gn = np.linalg.norm(g)
        if gn < gtol:
            break
        x_new = x - min(step, gn) * g / gn
        E_new = landscape.E(x_new)
        if not np.isfinite(E_new) or E_new >= E_prev:   # overshoot or invalid point: halve the step
            step *= 0.5
            if step < 1e-12:
                break
            continue
        x, E_prev = x_new, E_new
        pts.append(x.copy())
    return np.array(pts)


def _tangent(R, E, i):
    """Improved tangent of Henkelman & Jonsson (2000)."""
    tp, tm = R[i + 1] - R[i], R[i] - R[i - 1]
    Ep, E0, Em = E[i + 1], E[i], E[i - 1]
    if Ep > E0 > Em:
        t = tp
    elif Ep < E0 < Em:
        t = tm
    else:
        dmax, dmin = max(abs(Ep - E0), abs(Em - E0)), min(abs(Ep - E0), abs(Em - E0))
        t = tp * dmax + tm * dmin if Ep > Em else tp * dmin + tm * dmax
        if dmax == 0:               # three equal energies
            t = tp + tm
    return t / np.linalg.norm(t)


def _band_forces(landscape, R, k, climb_index):
    n = len(R)
    E = np.array([landscape.E(r) for r in R])
    if not np.all(np.isfinite(E)):
        return np.full_like(R, np.nan), E
    F = np.zeros_like(R)
    for i in range(1, n - 1):
        tau = _tangent(R, E, i)
        g = landscape.grad(R[i])
        if i == climb_index:
            F[i] = -g + 2.0 * (g @ tau) * tau
        else:
            f_perp = -(g - (g @ tau) * tau)
            f_spring = k * (np.linalg.norm(R[i + 1] - R[i]) - np.linalg.norm(R[i] - R[i - 1])) * tau
            F[i] = f_perp + f_spring
    return F, E


def neb(landscape: Landscape, images, k: float = 1.0, climb: bool = True,
        ftol: float = 1e-8, max_iter: int = 20_000, dt: float = 0.05,
        dt_max: float = 0.5, climb_after: float = 1e-3) -> NebResult:
    """Relax a chain of images to the minimum-energy path (FIRE relaxation).

    Parameters
    ----------
    images : (n, m) array. The first and last images are the two states and
        stay fixed.
    k : spring constant between images.
    climb : turn on the climbing image once the largest force falls below
        ``climb_after``.
    ftol : convergence threshold on the largest force on any image.
    """
    R = np.array(images, float)
    if R.ndim != 2 or len(R) < 3:
        raise ValueError("need at least three images (two end states and one movable image)")
    if not np.all(np.isfinite(R)):
        raise ValueError("the starting images contain non-finite values")
    seg = np.linalg.norm(np.diff(R, axis=0), axis=1)
    if np.any(seg <= 1e-12 * max(seg.sum(), 1e-300)):
        i = int(np.argmin(seg))
        raise ValueError(f"images {i} and {i + 1} coincide; the path tangent is undefined there")
    v = np.zeros_like(R)
    alpha, n_pos = 0.1, 0
    climb_index = None
    fmax = np.inf
    for it in range(1, max_iter + 1):
        F, E = _band_forces(landscape, R, k, climb_index)
        if not (np.all(np.isfinite(F)) and np.all(np.isfinite(E))):
            return NebResult(R, E, it, False, float("nan"), climb_index,
                             "non-finite energy or force: an image left the model's valid range")
        fmax = float(np.max(np.linalg.norm(F[1:-1], axis=1)))
        if climb and climb_index is None and fmax < climb_after:
            climb_index = int(np.argmax(E[1:-1])) + 1
            v[:] = 0.0
            continue
        if fmax < ftol and (climb_index is not None or not climb):
            return NebResult(R, E, it, True, fmax, climb_index)
        # FIRE update on the free images
        P = np.sum(F[1:-1] * v[1:-1])
        if P > 0:
            fn, vn = np.linalg.norm(F[1:-1]), np.linalg.norm(v[1:-1])
            v[1:-1] = (1 - alpha) * v[1:-1] + alpha * vn * F[1:-1] / max(fn, 1e-300)
            n_pos += 1
            if n_pos > 5:
                dt, alpha = min(dt * 1.1, dt_max), alpha * 0.99
        else:
            v[:] = 0.0
            dt, alpha, n_pos = dt * 0.5, 0.1, 0
        v[1:-1] += dt * F[1:-1]
        R[1:-1] += dt * v[1:-1]
    E = np.array([landscape.E(r) for r in R])
    return NebResult(R, E, max_iter, False, fmax, climb_index,
                     f"not converged after {max_iter} iterations")
