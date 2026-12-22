"""Binary-image transition state search (BITSS) for large JAX models.

Two images start in two basins (for example at two stable states). They
minimise

    E_BITSS = E(x1) + E(x2) + ke (E(x1) - E(x2))^2 + kd (|x1 - x2| - d_i)^2,

the sum of their energies with one penalty that keeps their energies equal and
another that holds their distance at a target d_i. The target shrinks each
round, d_i = (1 - f) d_(i-1), so that neither image can slide down: the two
images climb together and meet at the transition state. The midpoint of the
final images estimates it; Newton steps on the exact Hessian then make it a
stationary point, and its index must be checked.

The penalty weights follow Avis et al. (2022) and Wan et al. (2024), Eqs. 2.5-2.6:

    ke = alpha / (2 E_B),
    kd = max( sqrt(|g1|^2 + |g2|^2) / (2 sqrt(2) beta d_i),  E_B / (beta d_i^2) ),

with E_B an estimate of the barrier between the images: the highest energy at
9 interior points of the straight line between them, minus the higher of the
two image energies (as in the authors' code, ``"max"``) or minus their average
(as the paper's text says, ``"mean"``). Both are available.

Each inner minimisation is a compiled L-BFGS loop on the pair (2n unknowns),
with steps capped at ``step_frac`` times the target distance. The weights are
recomputed before each of ``updates_per_round`` minimisations per round (the
paper updates them "every three callings of the BITSS energy" inside MATLAB's
fsolve; with L-BFGS the objective must stay fixed during a line search).

References: S. J. Avis, J. R. Panter, H. Kusumaatmaja, J. Chem. Phys. 157,
124107 (2022); G. Wan, S. J. Avis, Z. Wang, X. Wang, H. Kusumaatmaja, T. Zhang,
J. Mech. Phys. Solids 183, 105503 (2024), Eqs. 2.3-2.6.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np

import jax
import jax.numpy as jnp

from .lbfgs import CONVERGED, MESSAGES, check_dtype, lbfgs_loop


@dataclass
class BitssResult:
    x1: np.ndarray
    x2: np.ndarray
    midpoint: np.ndarray
    rounds: int
    history: list = field(default_factory=list)   # per round: target, distance, E1, E2, ke, kd, inner status
    inner_failures: int = 0                       # inner minimisations that stopped before gtol
    message: str = ""

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.x1 - self.x2))


@lru_cache(maxsize=None)
def _bitss_minimizer(energy: Callable, history: int):
    vg1 = jax.value_and_grad(energy)

    def run(X0, ke, kd, d, max_iter, gtol, max_step):
        n = X0.size // 2

        def EB(X):
            x1, x2 = X[:n], X[n:]
            E1, E2 = energy(x1), energy(x2)
            dist = jnp.linalg.norm(x1 - x2)
            return E1 + E2 + ke * (E1 - E2) ** 2 + kd * (dist - d) ** 2

        return lbfgs_loop(jax.value_and_grad(EB), X0, max_iter, gtol, max_step, history)

    def line_max(x1, x2, ts):
        return jnp.max(jax.vmap(lambda t: energy((1 - t) * x1 + t * x2))(ts))

    def image_info(x1, x2):
        (E1, g1), (E2, g2) = vg1(x1), vg1(x2)
        return E1, E2, jnp.sum(g1 ** 2) + jnp.sum(g2 ** 2)

    return jax.jit(run), jax.jit(line_max), jax.jit(image_info)


def bitss(energy: Callable, x1, x2, *, f: float = 0.5, alpha: float = 10.0, beta: float = 0.1,
          stop_fraction: float = 0.01, updates_per_round: int = 3, eb_reference: str = "max",
          inner_iter: int = 2000, gtol: float = 1e-8, step_frac: float = 0.1, history: int = 10,
          max_rounds: int = 1000, callback=None) -> BitssResult:
    """Binary-image transition state search between ``x1`` and ``x2``.

    ``f``: fraction by which the target distance shrinks each round (Avis et al.
    use 0.5; Wan et al. 0.05 for the beam). Stops when the target distance falls
    below ``stop_fraction`` times the initial distance (the authors' code tests
    the target, not the actual distance; both are in the history). ``alpha``,
    ``beta``: penalty parameters (10 and 0.1 recommended; raise alpha if the
    image in the shallower basin slides over the ridge). ``eb_reference``:
    "max" (the authors' code) or "mean" (the paper's text). Each inner L-BFGS
    minimisation runs at most ``inner_iter`` steps to |grad E_BITSS| <= ``gtol``
    (energy per length; set it for your model). ``callback(round, result)`` is
    called after each round.

    The result does not certify anything: refine the midpoint with Newton steps
    and count its negative eigenvalues. If the two images end in one basin the
    search has failed; the history then shows E_B falling to zero while the
    images are still far apart.
    """
    if eb_reference not in ("max", "mean"):
        raise ValueError("eb_reference must be 'max' or 'mean'")
    x1, x2 = check_dtype(x1), check_dtype(x2)
    n = x1.size
    run, line_max, image_info = _bitss_minimizer(energy, history)
    ts = jnp.arange(1, 10, dtype=x1.dtype) / 10.0          # 9 interior points, as in the authors' code
    d0 = float(jnp.linalg.norm(x1 - x2))
    if d0 == 0.0:
        raise ValueError("the two images coincide")

    def weights(x1, x2, d):
        E1, E2, gg = (float(v) for v in image_info(x1, x2))
        ref = max(E1, E2) if eb_reference == "max" else 0.5 * (E1 + E2)
        eb = float(line_max(x1, x2, ts)) - ref
        eb_floor = 1e-12 * max(abs(E1), abs(E2), 1e-300)
        eb = max(eb, eb_floor)
        ke = alpha / (2.0 * eb)
        kd = max(np.sqrt(gg) / (2.0 * np.sqrt(2.0) * beta * d), eb / (beta * d ** 2))
        return ke, kd, eb, E1, E2

    if float(line_max(x1, x2, ts)) <= max(float(energy(x1)), float(energy(x2))):
        raise ValueError("the energy does not rise between the two images; they may be in one basin")
    X = jnp.concatenate([x1, x2])
    d = d0
    hist, failures, rounds = [], 0, 0
    message = "target distance reached"
    while d > stop_fraction * d0:
        if rounds >= max_rounds:
            message = "stopped at max_rounds"
            break
        rounds += 1
        d *= 1.0 - f
        statuses = []
        for _ in range(updates_per_round):
            ke, kd, eb, E1, E2 = weights(X[:n], X[n:], d)
            out = run(X, ke, kd, d, inner_iter, gtol, step_frac * d)
            X = out[0]
            st = int(out[4])
            statuses.append(MESSAGES[st])
            failures += st != CONVERGED
        E1, E2, _ = (float(v) for v in image_info(X[:n], X[n:]))
        rec = dict(round=rounds, target=d, distance=float(jnp.linalg.norm(X[:n] - X[n:])), E1=E1, E2=E2,
                   ke=ke, kd=kd, E_B=eb, inner=statuses)
        hist.append(rec)
        if callback is not None:
            callback(rounds, rec)
    x1, x2 = np.asarray(X[:n]), np.asarray(X[n:])
    return BitssResult(x1, x2, 0.5 * (x1 + x2), rounds, hist, failures, message)
