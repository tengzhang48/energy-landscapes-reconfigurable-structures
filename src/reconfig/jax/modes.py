"""The softest modes of the Hessian, from exact Hessian-vector products.

A large model's Hessian is never formed: JAX gives the product H v exactly
(forward-over-reverse differentiation, about the cost of two gradients). The
lowest eigenvalue is the minimum of the Rayleigh quotient

    R(v) = v . H v / v . v,

found with the same compiled L-BFGS loop as the energy minimisation; the
next ones are found the same way, orthogonal to those already found. A
minimum has no negative eigenvalue; a transition state (index-1 saddle) has
exactly one.

Why not Lanczos (ARPACK)? For a thin shell the stretching modes are about
10^5 times stiffer than the softest bending modes; restarted Lanczos for the
lowest eigenvalue then needed more than ten minutes on the cylinder of
example 02, while the Rayleigh quotient converges in seconds on a GPU.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

import numpy as np

import jax
import jax.numpy as jnp

from .lbfgs import CONVERGED, check_dtype, lbfgs_loop


@lru_cache(maxsize=None)
def _hvp(energy: Callable):
    g = jax.grad(energy)
    return jax.jit(lambda x, v, *args: jax.jvp(lambda y: g(y, *args), (x,), (v,))[1])


def hvp(energy: Callable, x, v):
    """Exact Hessian-vector product H(x) v."""
    return _hvp(energy)(check_dtype(x), check_dtype(v))


@lru_cache(maxsize=None)
def _rayleigh(energy: Callable, history: int):
    g = jax.grad(energy)

    def run(x, v0, P, max_iter, rtol):
        def hv(v):
            return jax.jvp(g, (x,), (v,))[1]

        def proj(v):
            return v - P.T @ (P @ v)

        def vg(v):
            w = proj(v)
            Hw = proj(hv(w))
            ww = jnp.dot(w, w)
            R = jnp.dot(w, Hw) / ww
            return R, 2.0 * (Hw - R * w) / ww

        # Scale of the Hessian: |H r| / |r| for a fixed pseudo-random r.
        r = jnp.sin(jnp.arange(1, x.size + 1, dtype=x.dtype) * 12.9898)
        scale = jnp.linalg.norm(hv(r)) / jnp.linalg.norm(r)
        v0 = proj(v0)
        v0 = v0 / jnp.linalg.norm(v0)
        v, R, gr, k, status = lbfgs_loop(vg, v0, max_iter, rtol * scale, 0.5, history)
        w = proj(v)
        w = w / jnp.linalg.norm(w)
        resid = jnp.linalg.norm(proj(hv(w)) - R * w)
        return R, w, resid, scale, k, status

    return jax.jit(run)


def lowest_eigenvalues(energy: Callable, x, k: int = 2, v0=None, rtol: float = 1e-10,
                       max_iter: int = 50_000, history: int = 10, seed: int = 0,
                       require_converged: bool = True):
    """The ``k`` lowest Hessian eigenvalues at ``x``, with eigenvectors.

    Returns ``(w, V, info)``: eigenvalues ascending, unit eigenvectors as the
    columns of ``V``, and per-mode residuals |H v - w v|. ``v0`` (optional) is
    a starting guess for the lowest mode, such as the path tangent at a
    saddle. Each mode converges when the Rayleigh-quotient gradient falls to
    ``rtol`` times the Hessian's scale (|H r|/|r| for a random r). Raises
    ``RuntimeError`` if a mode does not converge (unless
    ``require_converged`` is False, as for the climb, which only needs a
    direction of strongly negative curvature) or the modes come out out of
    order (a sign that a search stopped on a higher mode).

    This minimisation can stall on a higher mode when the softest modes are
    nearly equal (pairs, for a cylinder), so do not use it to certify the
    stability index; use :func:`reconfig.jax.sparse_lowest_eigenvalues`.
    """
    x = check_dtype(x)
    n = x.size
    run = _rayleigh(energy, history)
    rng = np.random.default_rng(seed)
    w, V, info = [], [], []
    for i in range(k):
        P = jnp.asarray(np.array(V)) if V else jnp.zeros((0, n))
        start = v0 if (i == 0 and v0 is not None) else rng.standard_normal(n)
        R, vec, resid, scale, its, status = run(x, check_dtype(start), P, max_iter, rtol)
        if require_converged and int(status) != CONVERGED:
            raise RuntimeError(f"eigenmode {i + 1} did not converge in {int(its)} iterations "
                               f"(residual {float(resid):.3g}, Hessian scale {float(scale):.3g})")
        w.append(float(R))
        V.append(np.asarray(vec))
        info.append(dict(residual=float(resid), iterations=int(its), scale=float(scale),
                         converged=int(status) == CONVERGED))
    w = np.array(w)
    if np.any(np.diff(w) < -1e-8 * max(info[0]["scale"], 1e-300)):
        raise RuntimeError(f"eigenvalues out of order {w}: a search stopped on a higher mode")
    return w, np.array(V).T, info
