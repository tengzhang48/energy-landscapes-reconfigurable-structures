"""Pseudo-arclength continuation of stationary points through folds.

A stationary point of ``energy(x, lam, *args)`` solves F(x, lam) = grad_x E = 0.
As the control lam changes, the solutions form branches. At a fold (a
saddle-node bifurcation) a stable branch and an unstable branch meet, and lam
along the branch reaches an extremum; restarting from the last solution at
each new lam cannot pass it. Continuation in the arc length s of the branch
can: each step predicts along the unit tangent t = (t_x, t_lam) and corrects
with Newton steps on

    F(x, lam) = 0,    t_x . (x - x_p) + w^2 t_lam (lam - lam_p) = 0,

whose Jacobian [[H, F_lam], [t_x^T, w^2 t_lam]] stays regular at a fold
(the arc-length method of Riks 1979 and Crisfield 1981, in the
pseudo-arclength form). H is the exact sparse Hessian (assembled from Hessian-vector
products, :func:`reconfig.jax.sparse_hessian`), F_lam = d(grad E)/d lam comes
from automatic differentiation, and the bordered systems are solved by SciPy's
sparse LU. ``w`` weights the control against the unknowns in the arc length.

Along the branch the number of negative Hessian eigenvalues (the stability
index, exact, from the inertia of an LDL^T factorisation) is recorded at every
point. A fold shows as a sign change of t_lam; it is then located by the
secant method on t_lam (zero at the fold) and reported with its state and its
null vector, the tangent there.

References: E. Riks, Int. J. Solids Struct. 15, 529 (1979),
doi:10.1016/0020-7683(79)90081-7; M. A. Crisfield, Comput. Struct. 13, 55
(1981), doi:10.1016/0045-7949(81)90108-5.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import jax
import jax.numpy as jnp

from .hessian import SparseHessianPlan, count_below, sparse_hessian
from .lbfgs import check_dtype
from .newton import hessian_cost


@dataclass
class Branch:
    lam: np.ndarray                   # control at each point
    energy: np.ndarray
    index: np.ndarray                 # negative Hessian eigenvalues at each point
    t_lam: np.ndarray                 # control component of the unit tangent
    x: np.ndarray | None              # states (n_points, n), if stored
    observed: list = field(default_factory=list)   # observe(x, lam) at each point
    folds: list = field(default_factory=list)      # dicts: lam, x, energy, null_vector, ...
    n_grad: int = 0
    n_hvp: int = 0
    message: str = ""


@lru_cache(maxsize=None)
def _funcs(energy: Callable):
    grad = jax.grad(energy)

    def f_lam(x, lam, *args):
        return jax.jvp(lambda l: grad(x, l, *args), (lam,), (jnp.ones_like(lam),))[1]

    return jax.jit(energy), jax.jit(grad), jax.jit(f_lam)


class _Problem:
    """The bordered systems of one continuation run, with evaluation counts."""

    def __init__(self, energy, plan, args, weight):
        self.energy, self.plan, self.args, self.w2 = energy, plan, tuple(args), weight ** 2
        self.E, self.G, self.FL = _funcs(energy)
        self.n_grad = self.n_hvp = 0
        self.per_h = hessian_cost(plan)

    def grad(self, x, lam):
        self.n_grad += 1
        return np.asarray(self.G(jnp.asarray(x), jnp.float64(lam), *self.args))

    def f_lam(self, x, lam):
        self.n_hvp += 1                    # one forward-over-reverse product, like an HVP
        return np.asarray(self.FL(jnp.asarray(x), jnp.float64(lam), *self.args))

    def hess(self, x, lam):
        self.n_hvp += self.per_h
        return sparse_hessian(self.energy, jnp.asarray(x), self.plan, (jnp.float64(lam),) + self.args)

    def bordered(self, H, fl, tx, tl):
        n = H.shape[0]
        J = sp.bmat([[H, sp.csc_matrix(fl[:, None])],
                     [sp.csc_matrix(tx[None, :]), sp.csc_matrix([[self.w2 * tl]])]], format="csc")
        return splu(J)

    def wnorm(self, tx, tl):
        return float(np.sqrt(tx @ tx + self.w2 * tl * tl))

    def tangent(self, x, lam, tx_old, tl_old, H=None):
        """Unit tangent at a point of the branch, oriented along the previous one."""
        H = self.hess(x, lam) if H is None else H
        fl = self.f_lam(x, lam)
        rhs = np.zeros(x.size + 1)
        rhs[-1] = 1.0
        z = self.bordered(H, fl, tx_old, tl_old).solve(rhs)
        nz = self.wnorm(z[:-1], z[-1])
        return z[:-1] / nz, z[-1] / nz, H

    def correct(self, xp, lp, tx, tl, gtol, max_iter):
        """Newton on F = 0 and the arc-length hyperplane through (xp, lp) normal to t."""
        x, lam = xp.copy(), float(lp)
        for it in range(max_iter + 1):
            g = self.grad(x, lam)
            c = float(tx @ (x - xp) + self.w2 * tl * (lam - lp))
            gmax = float(np.max(np.abs(g)))
            if not np.isfinite(gmax):
                return None
            if gmax <= gtol and abs(c) <= 1e-12 * max(1.0, self.wnorm(xp, lp)):
                return x, lam, it
            if it == max_iter:
                return None
            H = self.hess(x, lam)
            fl = self.f_lam(x, lam)
            d = self.bordered(H, fl, tx, tl).solve(-np.concatenate([g, [c]]))
            x, lam = x + d[:-1], lam + d[-1]
        return None


def continuation(energy: Callable, x0, lam0: float, plan: SparseHessianPlan, *, args: tuple = (),
                 ds: float = 0.01, ds_min: float = 1e-9, ds_max: float = 0.1,
                 lam_min: float = -np.inf, lam_max: float = np.inf, direction: float = 1.0,
                 weight: float = 1.0, max_points: int = 1000, gtol: float = 1e-8,
                 max_corrector: int = 8, locate_folds: bool = True, fold_tol: float = 1e-10,
                 stop_after_folds: int | None = None, observe: Callable | None = None,
                 store_states: bool = True, index_shift: float = 0.0) -> Branch:
    """Follow the branch of stationary points of ``energy(x, lam, *args)`` through ``(x0, lam0)``.

    ``x0`` must be close to a stationary point at ``lam0`` (it is corrected
    first, at fixed lam). The first step goes in the direction of increasing lam
    if ``direction`` > 0 (decreasing if < 0). The step in arc length adapts
    between ``ds_min`` and ``ds_max``: it is halved when the corrector fails
    and grows by 1.5 after easy corrections. Stops when lam is outside [lam_min,
    lam_max] and moving away from it (so a run may start outside the range),
    after ``max_points`` points, after ``stop_after_folds`` located folds, or
    when the step falls below ``ds_min``.

    The index at each point is the number of Hessian eigenvalues below
    ``-index_shift`` (0 by default; a small positive shift ignores round-off
    at a zero mode). ``observe(x, lam)``, if given, is stored at each point.
    Located folds (``locate_folds``) are reported with lam, the state, the
    energy and the null vector (the tangent at the fold, unit length).
    """
    P = _Problem(energy, plan, args, weight)
    x = np.asarray(check_dtype(x0), float)
    lam = float(lam0)
    # Correct at fixed lam: Newton on F = 0 alone (bordered row fixes lam).
    sol = P.correct(x, lam, np.zeros_like(x), 1.0, gtol, 2 * max_corrector)
    if sol is None:
        raise RuntimeError("the start point did not converge to a stationary point at lam0")
    x, lam, _ = sol
    H = P.hess(x, lam)
    # First tangent: H z = -F_lam with t_lam = 1, then orient.
    fl = P.f_lam(x, lam)
    try:
        lu = splu(H.tocsc())
        z = -lu.solve(fl)
        tx, tl = z, 1.0
    except RuntimeError:                     # starting exactly at a fold: use the bordered form
        tx, tl = np.zeros_like(x), 1.0
        tx, tl, _ = P.tangent(x, lam, tx, tl, H)
    nz = P.wnorm(tx, tl)
    tx, tl = tx / nz, tl / nz
    if np.sign(tl) * np.sign(direction) < 0:
        tx, tl = -tx, -tl

    def index_of(H):
        return count_below(H, -index_shift) if index_shift else count_below(H, 0.0)

    lams, Es, idx, tls, xs, obs = [lam], [float(P.E(jnp.asarray(x), lam, *args))], [index_of(H)], [tl], [], []
    if store_states:
        xs.append(x.copy())
    if observe is not None:
        obs.append(observe(x, lam))
    folds = []
    h = float(ds)
    msg = "max_points reached"
    while len(lams) < max_points:
        sol = P.correct(x + h * tx, lam + h * tl, tx, tl, gtol, max_corrector)
        if sol is None:
            h *= 0.5
            if h < ds_min:
                msg = "step below ds_min (corrector failed)"
                break
            continue
        xn, ln, its = sol
        txn, tln, Hn = P.tangent(xn, ln, tx, tl)
        if locate_folds and np.sign(tln) != np.sign(tl) and tln != 0.0:
            folds.append(_locate_fold(P, x, lam, tx, tl, h, tln, gtol, max_corrector, fold_tol,
                                      index_of))
        x, lam, tx, tl, H = xn, ln, txn, tln, Hn
        lams.append(lam)
        Es.append(float(P.E(jnp.asarray(x), lam, *args)))
        idx.append(index_of(H))
        tls.append(tl)
        if store_states:
            xs.append(x.copy())
        if observe is not None:
            obs.append(observe(x, lam))
        if stop_after_folds is not None and len(folds) >= stop_after_folds:
            msg = f"stopped after {len(folds)} fold(s)"
            break
        if (lam < lam_min and tl < 0) or (lam > lam_max and tl > 0):
            msg = "left the control range"
            break
        if its <= 3:
            h = min(1.5 * h, ds_max)
    return Branch(np.array(lams), np.array(Es), np.array(idx), np.array(tls),
                  np.array(xs) if store_states else None, obs, folds, P.n_grad, P.n_hvp, msg)


def _locate_fold(P, x, lam, tx, tl, h, tl_end, gtol, max_corrector, tol, index_of):
    """Secant method on t_lam(sigma) along the step of length h from (x, lam)."""
    a, fa = 0.0, tl
    b, fb = h, tl_end
    best = None
    for _ in range(60):
        s = b - fb * (b - a) / (fb - fa)
        if not (min(a, b) < s < max(a, b)):
            s = 0.5 * (a + b)
        sol = P.correct(x + s * tx, lam + s * tl, tx, tl, gtol, max_corrector)
        if sol is None:
            s = 0.5 * (a + b)
            sol = P.correct(x + s * tx, lam + s * tl, tx, tl, gtol, max_corrector)
            if sol is None:
                break
        xs, ls, _ = sol
        txs, tls, Hs = P.tangent(xs, ls, tx, tl)
        best = (xs, ls, txs, tls, Hs)
        if abs(tls) <= tol:
            break
        if np.sign(tls) == np.sign(fa):
            a, fa = s, tls
        else:
            b, fb = s, tls
        if abs(b - a) <= 1e-15 * max(1.0, abs(h)):
            break
    if best is None:
        return dict(lam=np.nan, located=False)
    xs, ls, txs, tls, Hs = best
    nv = txs / np.linalg.norm(txs)
    return dict(lam=float(ls), x=xs, energy=float(P.E(jnp.asarray(xs), ls, *P.args)),
                null_vector=nv, t_lam=float(tls), located=abs(tls) <= max(tol, 1e-6),
                index=index_of(Hs))
