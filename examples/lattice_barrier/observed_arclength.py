"""Accepted-step observing continuation local to the lattice example.

This uses the shared Riks corrector without modifying `reconfig.arclength`.
The observer records accepted states for restarts; it does not alter the
predictor, corrector, tangent, tolerances, or continuation physics.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp

from reconfig.arclength import SparseCurve, _Scaled, _correct, tangent

Array = np.ndarray


def follow_sparse(
    residual: Callable[[Array], Array],
    jacobian: Callable[[Array], sp.spmatrix],
    z0: Array,
    direction: Array,
    *,
    scale: Array | None = None,
    ds: float = 0.01,
    ds_min: float = 1e-8,
    ds_max: float = 0.05,
    max_steps: int = 2000,
    tol: float = 1e-9,
    xtol: float = 1e-7,
    max_newton: int = 8,
    max_turn: Optional[float] = 20.0,
    stop: Optional[Callable[[Array, Array], bool]] = None,
    accepted_step: Optional[Callable[[Array, Array, float], None]] = None,
) -> SparseCurve:
    """Follow the sparse Riks curve while observing every accepted step."""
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
    W, T, its, arc_steps = [w.copy()], [t.copy()], [], []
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
        arc_steps.append(h)
        w, t = w_new, t_new
        W.append(w.copy())
        T.append(t.copy())
        ds = min(1.5 * h, ds_max) if it <= 3 else (h if it <= 5 else max(0.6 * h, ds_min))
        if accepted_step is not None:
            accepted_step(w * scale, t * scale, h)
        if stop is not None and stop(w * scale, t * scale):
            message = "stop condition met"
            break
    curve = SparseCurve(np.array(W) * scale, np.array(T) * scale, ok, message, S.n_res, S.n_jac, its)
    curve.arc_steps = arc_steps
    return curve
