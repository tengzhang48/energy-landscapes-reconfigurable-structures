"""Finding the saddle between two states.

Binary-image transition state search: two images start in the two basins
(for example, at the two stable states). They minimize their summed energy
while a penalty keeps their energies equal and another holds their distance at
a target that shrinks each round, so neither image can slide back down; they
meet at the saddle. The midpoint of the final images approximates the saddle;
a few Newton steps on the gradient then make it an exact stationary point.

Reference: S. J. Avis, J. R. Panter, H. Kusumaatmaja, J. Chem. Phys. 157,
124107 (2022); used in G. Wan et al., J. Mech. Phys. Solids 183, 105503 (2024),
Eqs. (2.3)-(2.6).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize as _scipy_minimize
from scipy.optimize import minimize_scalar

from .landscape import Landscape


@dataclass
class BitssResult:
    saddle: np.ndarray          # refined saddle if refinement succeeded, else the midpoint
    midpoint: np.ndarray        # midpoint of the two final images
    x1: np.ndarray
    x2: np.ndarray
    refined: bool               # Newton refinement reached a stationary point
    grad_norm: float            # |grad E| at ``saddle``
    energy_scale: float         # barrier estimate used to make the search scale-free
    history: list = field(default_factory=list)  # (target distance, E1, E2) per round


def max_along_segment(landscape: Landscape, a, b, n: int = 201):
    """Highest energy on the straight segment from ``a`` to ``b``, and where.

    This is the barrier along a straight probe path, for example an
    indentation that moves the structure directly from one state to the other.
    The segment is sampled at ``n`` points and the best sample is refined by a
    bounded one-dimensional search. A peak narrower than the sample spacing
    can still be missed entirely: increase ``n`` if the energy varies sharply.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ts = np.linspace(0.0, 1.0, n)
    Es = np.array([landscape.E(a + t * (b - a)) for t in ts])
    i = int(np.argmax(Es))
    lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, n - 1)]
    if hi > lo:
        r = minimize_scalar(lambda t: -landscape.E(a + t * (b - a)), bounds=(lo, hi),
                            method="bounded", options={"xatol": 1e-12 * (hi - lo) + 1e-15})
        if -r.fun > Es[i]:
            return float(-r.fun), a + r.x * (b - a)
    return float(Es[i]), a + ts[i] * (b - a)


def _barrier_estimate(landscape, x1, x2):
    E_line, _ = max_along_segment(landscape, x1, x2, 21)
    return E_line - 0.5 * (landscape.E(x1) + landscape.E(x2))


def refine_saddle(landscape: Landscape, x0, gtol: float, max_iter: int = 50):
    """Newton iterations on grad E = 0, starting near a saddle.

    Returns ``(x, converged)``. Steps are halved until |grad E| decreases, and
    the iteration stops (unconverged) if that fails or leaves the model's range.
    """
    x = np.asarray(x0, float).copy()
    g = landscape.grad(x)
    gn = np.linalg.norm(g)
    for _ in range(max_iter):
        if gn <= gtol:
            return x, True
        try:
            step = np.linalg.solve(landscape.hess(x), g)
        except np.linalg.LinAlgError:
            return x, False
        lam = 1.0
        while lam > 1e-6:
            x_new = x - lam * step
            if np.isfinite(landscape.E(x_new)):
                g_new = landscape.grad(x_new)
                if np.all(np.isfinite(g_new)) and np.linalg.norm(g_new) < gn:
                    break
            lam *= 0.5
        else:
            return x, False
        x, g, gn = x_new, g_new, np.linalg.norm(g_new)
    return x, gn <= gtol


def bitss(landscape: Landscape, x1, x2, f: float = 0.5, alpha: float = 10.0,
          beta: float = 0.1, dist_rtol: float = 1e-6, updates_per_round: int = 3,
          step_frac: float = 0.1, gtol: float = 1e-10, maxiter: int = 10_000,
          refine: bool = True, refine_rtol: float = 1e-10) -> BitssResult:
    """Binary-image transition state search.

    Each inner minimization runs in scaled variables: energies are divided by
    the initial barrier estimate E0 and displacements by a step length
    ``step_frac`` times the current target distance. The tolerances therefore
    do not depend on units, and each minimization stays local (its first
    trial step is that short step, not a jump across the ridge).

    Parameters
    ----------
    x1, x2 : starting images, one in each basin.
    f : fraction by which the target distance shrinks each round.
    alpha, beta : weights of the energy and distance penalties (Avis et al.
        recommend 10 and 0.1). Raise ``alpha`` if the image that starts in the
        shallower basin slides over the ridge (Wan et al. used 20-25).
    dist_rtol : stop when the target distance falls below ``dist_rtol * d0``,
        where d0 is the initial distance between the images.
    gtol : tolerance on the scaled gradient of each inner minimization.
    refine : polish the midpoint with Newton steps until
        |grad E| <= ``refine_rtol * E0 / d0``.
    """
    x1 = np.asarray(x1, float).copy()
    x2 = np.asarray(x2, float).copy()
    n = x1.size
    d0 = float(np.linalg.norm(x1 - x2))
    if d0 == 0.0:
        raise ValueError("the two images coincide")
    E_line, _ = max_along_segment(landscape, x1, x2, 21)      # the samples of _barrier_estimate
    if not np.isfinite(E_line):
        raise ValueError("the energy is not finite on the straight line between the two images: "
                         "the line leaves the model's valid range, so no barrier estimate can scale the search")
    if E_line <= max(landscape.E(x1), landscape.E(x2)):
        raise ValueError("the energy does not rise between the two images; they may already be in the same "
                         "basin, or a barrier narrower than the sample spacing (1/20 of the line) was missed")
    E0 = _barrier_estimate(landscape, x1, x2)
    d_target = d0
    history = []
    while d_target > dist_rtol * d0:
        d_target *= 1.0 - f
        for _ in range(updates_per_round):
            EB = max(_barrier_estimate(landscape, x1, x2), 1e-12 * E0)
            if not np.isfinite(EB):              # else ke = 0, kd = inf and kd * 0 = nan in the forces
                raise RuntimeError(f"the energy is not finite on the straight line between the two images "
                                   f"(target distance {d_target:.3g}): the barrier estimate that scales the "
                                   f"penalties is undefined")
            ke = alpha / (2.0 * EB)
            gnorm = np.sqrt(np.sum(landscape.grad(x1) ** 2) + np.sum(landscape.grad(x2) ** 2))
            kd = max(gnorm / (2.0 * np.sqrt(2.0) * beta * d_target), EB / (beta * d_target ** 2))
            X0 = np.concatenate([x1, x2])
            delta = step_frac * d_target

            def fun(z, ke=ke, kd=kd, X0=X0, delta=delta):
                X = X0 + delta * z
                a, b = X[:n], X[n:]
                Ea, Eb = landscape.E(a), landscape.E(b)
                if not (np.isfinite(Ea) and np.isfinite(Eb)):
                    return np.inf, np.zeros_like(z)
                ga, gb = landscape.grad(a), landscape.grad(b)
                diff = a - b
                d = np.linalg.norm(diff)
                val = Ea + Eb + ke * (Ea - Eb) ** 2 + kd * (d - d_target) ** 2
                dd = diff / d if d > 0 else np.zeros_like(diff)
                g_a = ga + 2 * ke * (Ea - Eb) * ga + 2 * kd * (d - d_target) * dd
                g_b = gb - 2 * ke * (Ea - Eb) * gb - 2 * kd * (d - d_target) * dd
                return val / E0, (delta / E0) * np.concatenate([g_a, g_b])

            res = _scipy_minimize(fun, np.zeros(2 * n), jac=True, method="L-BFGS-B",
                                  options={"gtol": gtol, "ftol": 0.0, "maxiter": maxiter})
            X = X0 + delta * res.x
            if not (np.all(np.isfinite(X)) and np.isfinite(res.fun)):
                raise RuntimeError("an image left the model's valid range during the search")
            x1, x2 = X[:n], X[n:]
        history.append((d_target, landscape.E(x1), landscape.E(x2)))
    mid = 0.5 * (x1 + x2)
    saddle, refined = mid, False
    if refine:
        saddle, refined = refine_saddle(landscape, mid, refine_rtol * E0 / d0)
        if not refined:
            saddle = mid
    return BitssResult(saddle=saddle, midpoint=mid, x1=x1, x2=x2, refined=refined,
                       grad_norm=float(np.linalg.norm(landscape.grad(saddle))),
                       energy_scale=E0, history=history)
