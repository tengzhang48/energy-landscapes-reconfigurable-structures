"""Finding stable states (energy minima)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize as _scipy_minimize

from .landscape import Landscape


def _value_and_grad(landscape: Landscape):
    """Objective for SciPy: inadmissible points get infinite energy."""
    def fun(x):
        E = landscape.E(x)
        if not np.isfinite(E):
            return np.inf, np.zeros_like(x)
        return E, landscape.grad(x)
    return fun


def find_minimum(landscape: Landscape, x0, rtol: float = 1e-10, accept: float = 1e-6,
                 atol: float = 0.0, maxiter: int = 10_000, restarts: int = 5):
    """Relax ``x0`` to the nearest energy minimum (L-BFGS).

    Tolerances are relative to the gradient at ``x0``, so the result does not
    depend on the units of energy. The optimizer aims for a gradient reduction
    of ``rtol``; the result is accepted if the gradient fell by at least
    ``accept`` (or below ``atol``), and a ``RuntimeError`` is raised
    otherwise. L-BFGS can stall when a line search strays outside the model's
    valid range; it is then restarted from where it stopped, up to
    ``restarts`` times.

    Check the result with :func:`reconfig.classify`: a relaxed point can also
    be a saddle if it started exactly on a symmetry line.
    """
    x0 = np.asarray(x0, dtype=float)
    if not np.isfinite(landscape.E(x0)):
        raise ValueError("the starting point is outside the model's valid range")
    g0 = float(np.linalg.norm(landscape.grad(x0)))
    if g0 == 0.0:
        return x0.copy()
    target = max(atol, accept * g0)
    x = x0
    for _ in range(restarts + 1):
        res = _scipy_minimize(
            _value_and_grad(landscape), x, jac=True, method="L-BFGS-B",
            options={"gtol": max(atol, rtol * g0), "ftol": 0.0, "maxiter": maxiter},
        )
        x = res.x
        gn = float(np.linalg.norm(landscape.grad(x)))
        if np.isfinite(gn) and gn <= target:
            break
    if not np.isfinite(gn) or gn > target:
        raise RuntimeError(
            f"minimization did not reach a stationary point: |grad| = {gn:.3g} "
            f"(started at {g0:.3g}); optimizer said: {res.message}")
    return x
