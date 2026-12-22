"""Minimisation by trust-region Newton steps with the exact sparse Hessian.

In a slender rod the stretching and in-plane bending modes are about 10^9
times stiffer than the softest bending modes. L-BFGS then needs tens of
thousands of steps (on the clamped ribbon of the ribbon example, 20,000 steps
did not reach a gradient of 1e-6 N). Newton steps with the exact Hessian
converge in tens of steps.

Far from a minimum the Hessian can be indefinite, and the Newton step can be
very long along the soft modes. Each step therefore solves

    (H + mu I) p = -g,

with mu >= 0 the smallest shift for which H + mu I is positive definite (from
the inertia of its LDL^T factorisation) and, if the step is then longer than
the trust radius, larger: mu is raised until |p| fits the radius (Newton's
method on 1/|p(mu)| = 1/radius). A shift damps the soft directions and leaves
the stiff ones nearly at their Newton values, which scaling the step down would
not do. The radius grows or shrinks with the ratio of the actual to the
predicted decrease of the energy (Nocedal and Wright, Numerical Optimization,
2nd ed., Springer 2006, Chapter 4). Near a minimum mu = 0 and the steps are
Newton steps (quadratic convergence).

The Hessian is assembled from Hessian-vector products (one per colour of the
sparsity plan, :func:`reconfig.jax.sparse_hessian`); the result reports how many
were used, besides the gradients and energies, so that costs can be compared
with other methods.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

import jax
import jax.numpy as jnp

from .hessian import SparseHessianPlan, _ldl_lu, sparse_hessian
from .lbfgs import check_dtype


@dataclass
class NewtonResult:
    x: np.ndarray
    energy: float
    grad_max: float
    steps: int
    converged: bool
    message: str
    n_grad: int           # gradient evaluations
    n_hvp: int            # Hessian-vector products (Hessian assembly)
    n_energy: int         # energy evaluations


@lru_cache(maxsize=None)
def _funcs(energy: Callable):
    return jax.jit(energy), jax.jit(jax.grad(energy))


def hessian_cost(plan: SparseHessianPlan) -> int:
    """Hessian-vector products per assembled Hessian."""
    return plan.n_colors * plan.dof


def _factor_pd(H, mu):
    """LDL^T of H + mu I if it is positive definite, else None."""
    try:
        lu = _ldl_lu(H, -mu)
    except RuntimeError:                       # off-diagonal pivoting or a zero pivot
        return None
    return lu if np.all(lu.U.diagonal() > 0) else None


def newton_minimize(energy: Callable, x0, plan: SparseHessianPlan, *, args: tuple = (),
                    gtol: float = 1e-8, max_steps: int = 500, radius: float = 1.0,
                    max_radius: float = np.inf) -> NewtonResult:
    """Minimise ``energy(x, *args)`` from ``x0`` by trust-region Newton steps.

    Converged when every |dE/dx_i| <= ``gtol``. ``radius`` is the initial trust
    radius (a length in the units of x), ``max_radius`` its upper bound. Never
    raises on failure: the result says why it stopped. A converged run ends
    where the gradient vanishes and H was positive definite on the last step.
    """
    E, G = _funcs(energy)
    x = np.asarray(check_dtype(x0), float)
    n_grad = n_hvp = n_en = 0
    per_h = hessian_cost(plan)
    f = float(E(jnp.asarray(x), *args))
    n_en += 1
    mu_pd = 0.0
    g = None
    H = None
    for k in range(max_steps + 1):
        if g is None:
            g = np.asarray(G(jnp.asarray(x), *args))
            n_grad += 1
        gmax = float(np.max(np.abs(g)))
        if not np.isfinite(gmax):
            return NewtonResult(x, f, gmax, k, False, "the gradient is not finite", n_grad, n_hvp, n_en)
        if gmax <= gtol:
            return NewtonResult(x, f, gmax, k, True, "converged", n_grad, n_hvp, n_en)
        if k == max_steps:
            break
        if H is None:
            H = sparse_hessian(energy, x, plan, args)
            n_hvp += per_h
            scale = float(abs(H).sum(axis=1).max())
            # smallest positive-definite shift (factor-of-four search from the last one)
            lu = _factor_pd(H, 0.0)
            mu = 0.0
            if lu is None:
                mu = max(mu_pd / 16.0, 1e-12 * scale)
                if not mu > 0.0:                   # H = 0 and no earlier shift: 4 x 0 = 0, the search never ends
                    return NewtonResult(x, f, gmax, k, False, "the Hessian is zero (or not finite): no scale "
                                        "for a positive-definite shift", n_grad, n_hvp, n_en)
                while (lu := _factor_pd(H, mu)) is None:
                    mu *= 4.0
                    if mu > 1e3 * scale:
                        return NewtonResult(x, f, gmax, k, False, "no positive-definite shift found",
                                            n_grad, n_hvp, n_en)
            mu_pd, lu_pd = mu, lu
        # the step for the current radius
        mu, lu = mu_pd, lu_pd
        p = -lu.solve(g)
        norm = float(np.linalg.norm(p))
        for _ in range(30):
            if norm <= 1.05 * radius:
                break
            qv = lu.solve(p)
            mu = mu + (norm / radius - 1.0) * norm ** 2 / float(p @ qv)
            lu = _factor_pd(H, mu)
            while lu is None:                      # (only by round-off)
                mu *= 2.0
                lu = _factor_pd(H, mu)
            p = -lu.solve(g)
            norm = float(np.linalg.norm(p))
        pred = -(float(g @ p) + 0.5 * float(p @ (H @ p)))
        ft = float(E(jnp.asarray(x + p), *args))
        n_en += 1
        ared = f - ft
        noise = 64 * np.finfo(float).eps * max(abs(f), 1.0)
        rho = ared / pred if pred > noise else (1.0 if ared >= -noise else -1.0)
        if not np.isfinite(ft):
            rho = -1.0
        if rho < 0.25:
            radius = 0.25 * min(radius, norm)
        elif rho > 0.75 and norm >= 0.95 * radius:
            radius = min(2.0 * radius, max_radius)
        if rho > 1e-4:
            x = x + p
            f = ft
            g, H = None, None
        if radius < 1e-14 * max(1.0, float(np.linalg.norm(x))):
            return NewtonResult(x, f, gmax, k, False, "trust region collapsed", n_grad, n_hvp, n_en)
    return NewtonResult(x, f, gmax, max_steps, False, "stopped at max_steps", n_grad, n_hvp, n_en)


def newton_stationary(energy: Callable, x0, plan: SparseHessianPlan, *, args: tuple = (),
                      gtol: float = 1e-8, max_steps: int = 30) -> NewtonResult:
    """Plain Newton steps x <- x - H^-1 g to the nearest stationary point (of any kind),
    with the same counts as :func:`newton_minimize`. Never raises."""
    E, G = _funcs(energy)
    x = np.asarray(check_dtype(x0), float)
    n_grad = n_hvp = 0
    per_h = hessian_cost(plan)
    gmax = np.inf
    for k in range(max_steps + 1):
        g = np.asarray(G(jnp.asarray(x), *args))
        n_grad += 1
        gmax = float(np.max(np.abs(g)))
        if not np.isfinite(gmax):
            break
        if gmax <= gtol:
            return NewtonResult(x, float(E(jnp.asarray(x), *args)), gmax, k, True, "converged",
                                n_grad, n_hvp, 1)
        if k == max_steps:
            break
        H = sparse_hessian(energy, x, plan, args)
        n_hvp += per_h
        try:
            x = x - _ldl_lu(H, 0.0).solve(g)
        except RuntimeError as err:          # singular Hessian
            return NewtonResult(x, float(E(jnp.asarray(x), *args)), gmax, k, False, str(err),
                                n_grad, n_hvp, 1)
    return NewtonResult(x, float(E(jnp.asarray(x), *args)), gmax, max_steps, False,
                        "Newton steps did not converge", n_grad, n_hvp, 1)
