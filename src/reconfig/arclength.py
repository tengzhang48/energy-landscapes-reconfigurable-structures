"""Pseudo-arc-length continuation for large sparse systems.

The equilibria of a loaded structure form a curve: the solutions z of G(z) = 0,
G: R^(N+1) -> R^N, with z the unknowns and one load or control. Each step
predicts a point along the unit tangent t at the last point z_k and corrects it
with Newton's method on

    G(z) = 0,    t . (z - z_k) = ds,

whose Jacobian, dG/dz bordered by the row t, stays regular at limit points of
any component (the arc-length method of Riks 1979 and Crisfield 1981, in its
pseudo-arc-length form). dG/dz is a SciPy sparse matrix and the bordered
systems are solved by SciPy's sparse LU. Lengths are measured in scaled
variables z / scale.

This is the method of the NumPy module in ``reconfig.continuation`` (dense
systems for small models) written for sparse Jacobians with 10^3 to 10^5
unknowns.

References: E. Riks, Int. J. Solids Struct. 15, 529 (1979),
doi:10.1016/0020-7683(79)90081-7; M. A. Crisfield, Comput. Struct. 13, 55
(1981), doi:10.1016/0045-7949(81)90108-5.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

Array = np.ndarray


@dataclass
class SparseCurve:
    """Points of a solution curve of G(z) = 0 in the order they were followed."""

    z: Array                    # (m, N+1) points
    t: Array                    # (m, N+1) unit tangents dz/ds in scaled variables, times scale
    converged: bool
    message: str
    n_residual: int = 0
    n_jacobian: int = 0
    newton_iterations: list = field(default_factory=list)


class _Scaled:
    def __init__(self, residual, jacobian, scale):
        self.residual, self.jacobian, self.scale = residual, jacobian, np.asarray(scale, float)
        self.Ds = sp.diags(self.scale)
        self.n_res = 0
        self.n_jac = 0

    def G(self, w):
        self.n_res += 1
        return np.asarray(self.residual(w * self.scale), float)

    def J(self, w):
        self.n_jac += 1
        return (sp.csr_matrix(self.jacobian(w * self.scale)) @ self.Ds).tocsr()


def _bordered(J, t):
    return sp.vstack([J, sp.csr_matrix(t[None, :])]).tocsc()


def tangent(J, t_ref) -> Array:
    """Unit null vector of the sparse N x (N+1) matrix J, oriented along ``t_ref``."""
    rhs = np.zeros(J.shape[0] + 1)
    rhs[-1] = 1.0
    t = splu(_bordered(J, t_ref)).solve(rhs)
    t = t / np.linalg.norm(t)
    return t if t @ t_ref >= 0 else -t


def _correct(S, w_pred, w_k, t_k, ds, tol, xtol, max_newton):
    """Newton on [G; t_k . (w - w_k) - ds] = 0. Converged when max |G| <= tol and the last correction is below
    xtol (1 + max |w|) in scaled variables."""
    w = w_pred.copy()
    g = S.G(w)
    for it in range(1, max_newton + 1):
        if not np.all(np.isfinite(g)):
            return None, it
        r = np.concatenate([g, [t_k @ (w - w_k) - ds]])
        J = S.J(w)
        if not np.all(np.isfinite(J.data)):
            return None, it
        try:
            dw = splu(_bordered(J, t_k)).solve(-r)
        except RuntimeError:
            return None, it
        if not np.all(np.isfinite(dw)):
            return None, it
        w = w + dw
        g = S.G(w)
        if (np.all(np.isfinite(g)) and np.max(np.abs(g)) <= tol
                and np.max(np.abs(dw)) <= xtol * (1.0 + np.max(np.abs(w)))):
            return w, it
    return None, max_newton


def follow_sparse(residual: Callable[[Array], Array], jacobian: Callable[[Array], sp.spmatrix], z0, direction, *,
                  scale=None, ds: float = 0.01, ds_min: float = 1e-8, ds_max: float = 0.05,
                  max_steps: int = 2000, tol: float = 1e-9, xtol: float = 1e-7, max_newton: int = 8,
                  max_turn: Optional[float] = 20.0, stop: Optional[Callable[[Array, Array], bool]] = None
                  ) -> SparseCurve:
    """Follow the curve G(z) = 0 from ``z0`` in the direction ``direction``.

    residual: z -> G(z) (N values); jacobian: z -> dG/dz, sparse N x (N + 1).
    ``z0`` must lie on the curve (max |G| <= ``tol``). ``scale``: typical size
    of each unknown (default ones); arc length and ``ds`` are in z / scale.
    A correction converges when max |G| <= ``tol`` and the last Newton step is
    below ``xtol`` (1 + max |z / scale|). The step grows by 1.5 after a quick
    correction (at most three Newton iterations) and is halved after a failed
    one; a step whose tangent turns by more than ``max_turn`` degrees is
    retried with half the step. ``stop(z, t)`` ends the curve at the first
    point where it returns True.
    """
    z0 = np.asarray(z0, float)
    scale = np.ones_like(z0) if scale is None else np.asarray(scale, float)
    S = _Scaled(residual, jacobian, scale)
    w = z0 / scale
    g0 = S.G(w)
    if g0.size != z0.size - 1:
        raise ValueError("G must return one equation fewer than there are unknowns")
    if not np.max(np.abs(g0)) <= tol:
        raise ValueError(f"the starting point is not on the curve: max |G| = {np.max(np.abs(g0)):.3g} > tol")
    d = np.asarray(direction, float) / scale
    t = tangent(S.J(w), d / np.linalg.norm(d))
    W, T, its = [w.copy()], [t.copy()], []
    cos_turn = None if max_turn is None else np.cos(np.deg2rad(max_turn))
    message, ok = f"stopped after {max_steps} steps", True
    for _ in range(max_steps):
        h = ds
        while True:
            w_new, it = _correct(S, w + h * t, w, t, h, tol, xtol, max_newton)
            if w_new is not None:
                t_new = tangent(S.J(w_new), t)
                if cos_turn is None or t_new @ t >= cos_turn:
                    break
            h *= 0.5
            if h < ds_min:
                w_new = None
                break
        if w_new is None:
            ok, message = False, f"no convergence with a step below ds_min at point {len(W) - 1}"
            break
        its.append(it)
        w, t = w_new, t_new
        W.append(w.copy())
        T.append(t.copy())
        ds = min(1.5 * h, ds_max) if it <= 3 else (h if it <= 5 else max(0.6 * h, ds_min))
        if stop is not None and stop(w * scale, t * scale):
            message = "stop condition met"
            break
    return SparseCurve(np.array(W) * scale, np.array(T) * scale, ok, message, S.n_res, S.n_jac, its)


def locate_on_curve(residual, jacobian, z_k, t_k, h: float, fn: Callable[[Array, Array], float], *, scale=None,
                    tol: float = 1e-9, xtol: float = 1e-7, max_newton: int = 8, max_iter: int = 60,
                    rtol: float = 1e-12):
    """The point within arc length ``h`` of ``z_k`` (along its unit tangent ``t_k``, scaled) where ``fn(z, t)``
    changes sign, by the Illinois rule on the arc-length parameter.

    Use ``fn = lambda z, t: t[j]`` for a limit point of component j and
    ``fn = lambda z, t: z[j] - c`` for the point where component j equals c.
    Returns ``(z, t, evaluations)``.
    """
    z_k = np.asarray(z_k, float)
    scale = np.ones_like(z_k) if scale is None else np.asarray(scale, float)
    S = _Scaled(residual, jacobian, scale)
    w0 = z_k / scale
    t0 = np.asarray(t_k, float) / scale
    t0 = t0 / np.linalg.norm(t0)

    def point(s):
        if s == 0.0:
            return w0, tangent(S.J(w0), t0)
        ww, _ = _correct(S, w0 + s * t0, w0, t0, s, tol, xtol, max_newton)
        if ww is None:
            raise RuntimeError(f"corrector failed at s = {s:.3g} while locating a point")
        return ww, tangent(S.J(ww), t0)

    a, b = 0.0, float(h)
    wa, ta = point(a)
    wb, tb = point(b)
    fa, fb = fn(wa * scale, ta * scale), fn(wb * scale, tb * scale)
    if np.sign(fa) == np.sign(fb):
        raise ValueError("fn does not change sign over the interval")
    f0 = max(abs(fa), abs(fb))
    side = 0
    wc, tc = wb, tb
    for _ in range(max_iter):
        c = b - fb * (b - a) / (fb - fa)
        wc, tc = point(c)
        fc = fn(wc * scale, tc * scale)
        if abs(fc) <= rtol * f0 or abs(b - a) <= rtol * max(1.0, abs(h)):
            break
        if np.sign(fc) == np.sign(fb):
            b, fb = c, fc
            if side == -1:
                fa *= 0.5
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb *= 0.5
            side = 1
    return wc * scale, tc * scale, (S.n_res, S.n_jac)
