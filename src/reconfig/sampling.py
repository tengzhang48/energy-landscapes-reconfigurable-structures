"""Stable states and stationary points from random starts, and basin hopping.

- :func:`random_start_minima`: local minimisation from uniformly random
  starts in a box. Each minimum is found as often as its basin is hit, so
  the counts show how large the basins are inside the box.
- :func:`basin_hopping`: a walk over minima. From the current minimum every
  unknown is displaced by a uniform random amount in [-step, step], the result
  is minimised, and the new minimum is accepted with probability
  min(1, exp(-(E_new - E_old) / T)) (Wales and Doye 1997).
- :func:`newton_stationary_points`: Newton's method on grad E = 0 from
  random starts. It converges to stationary points of every index, so it
  builds a reference set of minima, saddles and maxima for small models.

Reference: D. J. Wales, J. P. K. Doye, J. Phys. Chem. A 101, 5111 (1997),
doi:10.1021/jp970984n (basin-hopping).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .landscape import Landscape, classify
from .saddle import refine_saddle
from .states import find_minimum


def uniform_starts(lo, hi, n: int, rng) -> np.ndarray:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return rng.uniform(lo, hi, size=(n, lo.size))


def _match(points, x, tol):
    for i, p in enumerate(points):
        if np.linalg.norm(p - x) <= tol:
            return i
    return -1


@dataclass
class MinimaFound:
    minima: list = field(default_factory=list)      # distinct minima
    hits: list = field(default_factory=list)        # how often each was reached
    energies: list = field(default_factory=list)
    failed: int = 0                                 # minimisations that did not converge
    not_minimum: int = 0                            # converged to a point that is not a minimum
    outside: int = 0                                # starts outside the model's valid range


def random_start_minima(landscape: Landscape, lo, hi, n_starts: int, rng, same_tol: float,
                        eig_tol: float = 1e-8, **minimize_kw) -> MinimaFound:
    """Minimise from ``n_starts`` uniform random starts in the box [lo, hi]."""
    out = MinimaFound()
    for x0 in uniform_starts(lo, hi, n_starts, rng):
        if not np.isfinite(landscape.E(x0)):
            out.outside += 1
            continue
        try:
            x = find_minimum(landscape, x0, **minimize_kw)
        except (RuntimeError, ValueError):
            out.failed += 1
            continue
        if classify(landscape, x, eig_tol).kind != "minimum":
            out.not_minimum += 1
            continue
        i = _match(out.minima, x, same_tol)
        if i < 0:
            out.minima.append(x)
            out.hits.append(1)
            out.energies.append(landscape.E(x))
        else:
            out.hits[i] += 1
    return out


@dataclass
class HoppingResult:
    minima: list = field(default_factory=list)      # distinct minima in order of discovery
    energies: list = field(default_factory=list)
    visits: list = field(default_factory=list)      # accepted visits to each minimum
    first_hop: list = field(default_factory=list)   # hop at which each minimum was first found
    accepted: int = 0
    failed: int = 0                                 # minimisations that did not converge
    sequence: list = field(default_factory=list)    # index of the current minimum after each hop


def basin_hopping(landscape: Landscape, x0, n_hops: int, step: float, temperature: float, rng,
                  same_tol: float, eig_tol: float = 1e-8, **minimize_kw) -> HoppingResult:
    """Basin hopping from ``x0`` (minimised first) for ``n_hops`` trial moves."""
    out = HoppingResult()
    x = find_minimum(landscape, x0, **minimize_kw)
    E = landscape.E(x)
    out.minima.append(x)
    out.energies.append(E)
    out.visits.append(1)
    out.first_hop.append(0)
    cur = 0
    for hop in range(1, n_hops + 1):
        trial = x + rng.uniform(-step, step, size=x.size)
        if not np.isfinite(landscape.E(trial)):
            out.sequence.append(cur)
            continue
        try:
            y = find_minimum(landscape, trial, **minimize_kw)
        except (RuntimeError, ValueError):
            out.failed += 1
            out.sequence.append(cur)
            continue
        if classify(landscape, y, eig_tol).kind != "minimum":
            out.failed += 1
            out.sequence.append(cur)
            continue
        Ey = landscape.E(y)
        i = _match(out.minima, y, same_tol)
        if i < 0:
            out.minima.append(y)
            out.energies.append(Ey)
            out.visits.append(0)
            out.first_hop.append(hop)
            i = len(out.minima) - 1
        if Ey <= E or rng.uniform() < np.exp(-(Ey - E) / temperature):
            x, E, cur = y, Ey, i
            out.accepted += 1
            out.visits[i] += 1
        out.sequence.append(cur)
    return out


@dataclass
class StationaryFound:
    points: list = field(default_factory=list)
    indices: list = field(default_factory=list)
    kinds: list = field(default_factory=list)
    energies: list = field(default_factory=list)
    hits: list = field(default_factory=list)
    failed: int = 0
    outside: int = 0


def newton_stationary_points(landscape: Landscape, starts, gtol: float, same_tol: float,
                             max_iter: int = 100, eig_tol: float = 1e-8) -> StationaryFound:
    """Damped Newton iterations on grad E = 0 from each start; distinct stationary points."""
    out = StationaryFound()
    for x0 in np.asarray(starts, float):
        if not np.isfinite(landscape.E(x0)):
            out.outside += 1
            continue
        x, ok = refine_saddle(landscape, x0, gtol, max_iter=max_iter)
        if not ok:
            out.failed += 1
            continue
        i = _match(out.points, x, same_tol)
        if i < 0:
            pt = classify(landscape, x, eig_tol)
            out.points.append(x)
            out.indices.append(pt.index)
            out.kinds.append(pt.kind)
            out.energies.append(landscape.E(x))
            out.hits.append(1)
        else:
            out.hits[i] += 1
    return out
