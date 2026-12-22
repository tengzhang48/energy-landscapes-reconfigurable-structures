"""Climbing to a saddle by following the softest mode.

From a point near a saddle (the highest image of a string), the climb goes
uphill along the lowest Hessian eigenvector v and downhill in every other
direction: it follows the force -(g - 2 (g . v) v), with g the gradient.
v is recomputed every ``update_every`` steps (:func:`lowest_eigenvalues`,
warm-started), because the softest direction turns as the point moves. This
is minimum-mode following, as in the dimer method, with exact
Hessian-vector products in place of the dimer's finite differences.

Why not climb along the string's tangent, as the climbing string method of
Ren and Vanden-Eijnden (2013) and the code of Panter et al. (2019) do? The
tangent of a coarse string is not the unstable mode: it carries small
components along stiff stretching modes, so the curvature along it can be
positive, and then the climb runs away. On the cylinder of example 02 a
climb along the fixed tangent diverged.

References: G. Henkelman, H. Jonsson, J. Chem. Phys. 111, 7010 (1999)
(dimer method); W. Ren, E. Vanden-Eijnden, J. Chem. Phys. 138, 134105 (2013).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .lbfgs import (CONVERGED, DIVERGED, MAX_ITER, RUNNING, MinimizeResult, _direction, _has_history,
                    _push, check_dtype, empty_history, make_result)
from .modes import lowest_eigenvalues


@lru_cache(maxsize=None)
def _climber(energy: Callable, history: int):
    vg = jax.value_and_grad(energy)

    def run(x0, tau, hist0, max_iter, gtol, max_step, gmax_limit):
        def mod(g):
            return g - 2.0 * jnp.dot(g, tau) * tau

        E0, g0 = vg(x0)
        st0 = dict(x=x0, E=E0, g=g0, hist=hist0, k=jnp.int32(0),
                   status=jnp.where(jnp.max(jnp.abs(g0)) <= gtol, CONVERGED, RUNNING))

        def body(st):
            x, g, hist = st["x"], st["g"], st["hist"]
            h = mod(g)
            p = _direction(h, hist)
            good = jnp.all(jnp.isfinite(p)) & (jnp.dot(h, p) < 0) & _has_history(hist)
            p = jnp.where(good, p, -h)
            p = p * jnp.minimum(1.0, max_step / jnp.linalg.norm(p))
            En, gn = vg(x + p)
            s, y = p, mod(gn) - h
            ok = jnp.dot(s, y) > 1e-10 * jnp.linalg.norm(s) * jnp.linalg.norm(y)
            hist = _push(hist, s, y, ok)
            k = st["k"] + 1
            gmax = jnp.max(jnp.abs(gn))
            status = jnp.where(gmax <= gtol, CONVERGED,
                     jnp.where(~jnp.isfinite(En) | (gmax > gmax_limit), DIVERGED,
                     jnp.where(k >= max_iter, MAX_ITER, RUNNING)))
            return dict(x=x + p, E=En, g=gn, hist=hist, k=k, status=status)

        st = lax.while_loop(lambda st: st["status"] == RUNNING, body, st0)
        return (st["x"], st["E"], st["g"], st["k"], st["status"]), st["hist"]

    return jax.jit(run)


def climb(energy: Callable, x0, tau0=None, *, hessian=None, plan=None, gtol: float = 1e-8,
          max_step: float = 0.025, update_every: int = 100, max_iter: int = 100_000,
          history: int = 10, eig_iter: int = 1000,
          keep_overlap: float = 0.99, callback=None) -> tuple[MinimizeResult, float, np.ndarray]:
    """Climb from ``x0`` to an index-1 saddle by following the softest mode.

    The softest mode is refreshed every ``update_every`` steps by at most
    ``eig_iter`` Rayleigh-quotient iterations warm-started at the previous
    mode (``tau0``, e.g. the string tangent, seeds the first search). As in
    the dimer method, the mode need not converge at every refresh; it
    sharpens as the climb proceeds. With a ``hessian``
    (:class:`reconfig.jax.SparseHessian`, or a ``plan`` from which one is
    built) each refresh is exact instead: inverse iteration with the Hessian
    factorised on the device, warm-started at the previous mode and shift.
    Steps follow L-BFGS on the modified force, capped at ``max_step``; the
    history is kept across refreshes unless the mode turns (overlap with the
    previous mode below ``keep_overlap``). ``callback(steps, energy,
    grad_max, eigenvalue)``, if given, is called after every refresh. Converged when every
    |dE/dx_i| <= ``gtol``; stops as diverged if the gradient grows a
    millionfold. Returns the result, the lowest eigenvalue and its
    eigenvector at the end point.

    To finish, a loose ``gtol`` followed by
    :func:`reconfig.jax.newton_refine` is much faster than climbing all the
    way. Either way, verify the end point's index (exactly one negative
    eigenvalue).
    """
    from .hessian import SparseHessian

    if hessian is None and plan is not None:
        hessian = SparseHessian(energy, plan)
    shift = [None]

    def mode(x, tau):
        if hessian is not None:
            lam, v, sigma = hessian.lowest_mode(x, v0=tau, sigma=shift[0], require_converged=False)
            # Next shift: just below this eigenvalue (re-checked by the inertia next time).
            # sigma is None when lowest_mode could not confirm a shift: let the next call choose one.
            shift[0] = lam - 0.5 * abs(lam) if lam < 0 else (None if sigma is None else min(sigma, -1e-12))
            w, V = np.array([lam]), np.asarray(v)[:, None]
        else:
            w, V, _ = lowest_eigenvalues(energy, x, k=1, v0=tau, max_iter=eig_iter,
                                         require_converged=False)
        v = V[:, 0]
        if tau is not None and np.dot(v, tau) < 0:
            v = -v
        return float(w[0]), v

    x = check_dtype(x0)
    run = _climber(energy, history)
    g0 = float(jnp.max(jnp.abs(jax.grad(energy)(x))))
    tau = None if tau0 is None else np.asarray(tau0, float)
    total = 0
    n = x.size
    hist = None
    while True:
        old = tau
        lam, tau = mode(x, tau)
        if hist is None or old is None or abs(np.dot(old, tau)) < keep_overlap:
            hist = empty_history(history, n)
        out, hist = run(x, jnp.asarray(tau), hist, min(update_every, max_iter - total), gtol,
                        max_step, 1e6 * max(g0, gtol))
        r = make_result(*out)
        total += r.iterations
        x = jnp.asarray(r.x)
        if callback is not None:
            callback(total, r.energy, r.grad_max, lam)
        if r.status in (CONVERGED, DIVERGED) or total >= max_iter:
            break
    r.iterations = total
    lam, v = mode(x, tau)
    return r, lam, v
