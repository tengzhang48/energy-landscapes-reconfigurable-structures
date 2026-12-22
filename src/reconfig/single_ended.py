"""Single-ended searches: from one stable state up to a transition state.

Both methods need only the start, not the state on the other side of the
barrier. Both can end on a saddle that does not lead out of the starting
basin, or on no saddle at all; check where they end (index and connections).

- :func:`min_mode_climb` follows the softest Hessian mode uphill and relaxes
  every other direction: the effective force of the dimer method
  (Henkelman and Jonsson 1999, Eq. 21), F_eff = -F_par where the lowest
  curvature C is positive (climb out of the convex region along the softest
  mode) and F_eff = F - 2 F_par where C < 0, with F = -grad E and F_par its
  component along the softest mode. Here the softest mode comes from the
  exact Hessian instead of a rotated dimer, which is cheap for small models.
  For large JAX models see :func:`reconfig.jax.climb`.
- :func:`gentlest_ascent` integrates the gentlest ascent dynamics (E and Zhou
  2011): x' = -grad E + 2 (grad E . v) v, v' = -H v + (v . H v) v with
  |v| = 1. The direction v relaxes towards the softest mode while x climbs
  along it; index-1 saddles are its stable fixed points.

References: G. Henkelman, H. Jonsson, J. Chem. Phys. 111, 7010 (1999),
doi:10.1063/1.480097; W. E, X. Zhou, Nonlinearity 24, 1831 (2011),
doi:10.1088/0951-7715/24/6/008; comparison of minimum-mode following methods:
A. Olsen, G. J. Kroes, G. Henkelman, A. Arnaldsson, H. Jonsson, J. Chem.
Phys. 121, 9776 (2004), doi:10.1063/1.1809574.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landscape import Landscape


@dataclass
class SingleEndedResult:
    x: np.ndarray               # end point
    converged: bool             # |grad E| <= gtol with a negative lowest curvature
    steps: int
    eigenvalue: float           # lowest Hessian eigenvalue at x
    path: np.ndarray            # points visited
    message: str = ""


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n == 0.0:
        raise ValueError("the initial direction is zero")
    return v / n


def min_mode_climb(landscape: Landscape, x0, v0, max_step: float, gtol: float,
                   dt_scale: float = 0.5, max_steps: int = 20_000,
                   max_energy: float | None = None) -> SingleEndedResult:
    """Climb from ``x0`` to an index-1 saddle along the softest mode.

    Parameters
    ----------
    x0 : start, for example a stable state displaced slightly along ``v0``
        (at a minimum itself the gradient vanishes and nothing moves).
    v0 : initial direction; it fixes the sign of the softest mode, so the
        climb leaves along +v0 rather than -v0.
    max_step : largest step length. In the convex region every step has this
        length, along the softest mode, uphill.
    gtol : converged when |grad E| <= gtol and the lowest curvature is negative.
    dt_scale : in the non-convex region the step is dt_scale / max|lambda|
        times the effective force (stable for this explicit update).
    max_energy : optional; stop (unconverged) once the energy exceeds it. A
        climb that never meets negative curvature rises without bound.
    """
    x = np.asarray(x0, float).copy()
    v_prev = _unit(v0)
    path = [x.copy()]
    lam0 = np.nan
    for k in range(max_steps + 1):
        E = landscape.E(x)
        if not np.isfinite(E):
            return SingleEndedResult(x, False, k, lam0, np.array(path), "left the model's valid range")
        if max_energy is not None and E > max_energy:
            return SingleEndedResult(x, False, k, lam0, np.array(path),
                                     f"energy {E:.3g} exceeded max_energy; lowest curvature {lam0:.3g}")
        g = landscape.grad(x)
        w, V = np.linalg.eigh(landscape.hess(x))
        lam0, v = float(w[0]), V[:, 0]
        if v @ v_prev < 0:
            v = -v
        v_prev = v
        if np.linalg.norm(g) <= gtol and lam0 < 0:
            return SingleEndedResult(x, True, k, lam0, np.array(path))
        if k == max_steps:
            break
        if lam0 > 0:                     # convex region: F_eff = -F_par, a fixed step uphill along v
            s = np.sign(g @ v)
            dx = max_step * (s if s != 0 else 1.0) * v
        else:                            # F_eff = F - 2 F_par
            f = -g + 2.0 * (g @ v) * v
            dx = (dt_scale / np.max(np.abs(w))) * f
            n = np.linalg.norm(dx)
            if n > max_step:
                dx *= max_step / n
        x = x + dx
        path.append(x.copy())
    return SingleEndedResult(x, False, max_steps, lam0, np.array(path),
                             f"not converged after {max_steps} steps")


def gentlest_ascent(landscape: Landscape, x0, v0, dt: float, gtol: float, dt_v: float | None = None,
                    max_steps: int = 50_000, max_step: float | None = None,
                    max_energy: float | None = None) -> SingleEndedResult:
    """Gentlest ascent dynamics from ``x0`` with initial direction ``v0`` (forward Euler).

    Parameters
    ----------
    dt, dt_v : time steps for x and for v (dt_v = dt by default).
    gtol : converged when |grad E| <= gtol (the index is reported, not assumed).
    max_step : optional cap on the length of one step of x.
    max_energy : optional; stop (unconverged) once the energy exceeds it.
    """
    x = np.asarray(x0, float).copy()
    v = _unit(v0)
    dt_v = dt if dt_v is None else dt_v
    path = [x.copy()]
    for k in range(max_steps + 1):
        E = landscape.E(x)
        if not np.isfinite(E):
            return SingleEndedResult(x, False, k, np.nan, np.array(path), "left the model's valid range")
        g = landscape.grad(x)
        H = landscape.hess(x)
        if max_energy is not None and E > max_energy:
            lam0 = float(np.linalg.eigvalsh(H)[0])
            return SingleEndedResult(x, False, k, lam0, np.array(path),
                                     f"energy {E:.3g} exceeded max_energy; lowest curvature {lam0:.3g}")
        if np.linalg.norm(g) <= gtol:
            lam0 = float(np.linalg.eigvalsh(H)[0])
            return SingleEndedResult(x, lam0 < 0, k, lam0, np.array(path),
                                     "" if lam0 < 0 else "stopped at a point with no negative curvature")
        if k == max_steps:
            break
        dx = dt * (-g + 2.0 * (g @ v) * v)
        if max_step is not None:
            n = np.linalg.norm(dx)
            if n > max_step:
                dx *= max_step / n
        Hv = H @ v
        v = _unit(v - dt_v * (Hv - (v @ Hv) * v))
        x = x + dx
        path.append(x.copy())
    lam0 = float(np.linalg.eigvalsh(landscape.hess(x))[0]) if np.isfinite(landscape.E(x)) else np.nan
    return SingleEndedResult(x, False, max_steps, lam0, np.array(path),
                             f"not converged after {max_steps} steps")
