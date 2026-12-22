"""Which stable states a transition state connects, and the easiest route between two states.

A transition state (index-1 saddle) has one downhill direction, its
negative-curvature mode v. Sliding downhill from x_s + kick v and from
x_s - kick v traces the two halves of the minimum energy path through it and
ends in the two minima it connects (:func:`connect_saddle`). The barrier out
of each minimum is the saddle energy minus the minimum energy.

With every saddle connected, the states and saddles form a network. The route
between two states whose highest saddle is lowest (:func:`lowest_route`) is
the easiest way from one to the other; its highest saddle sets the barrier
of the whole transition. The route may pass through intermediate stable
states.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .landscape import Landscape, classify
from .path import descent_path
from .saddle import refine_saddle
from .states import find_minimum


@dataclass
class Connection:
    saddle: np.ndarray
    ends: tuple                  # the two minima reached, (from +v, from -v)
    paths: tuple                 # the two downhill paths, each starting at the saddle
    energies: tuple              # (E at end +, E at end -)
    barriers: tuple              # saddle energy minus each end energy


def connect_saddle(landscape: Landscape, saddle, kick: float, step: float,
                   gtol: float = 1e-10, eig_tol: float = 1e-8) -> Connection:
    """Slide downhill from both sides of an index-1 saddle.

    ``kick`` is the initial displacement along the negative mode; ``step`` the
    step length of the downhill walk. The end of each walk is polished by
    Newton steps to |grad E| <= ``gtol`` (by a minimisation if Newton fails)
    and must be a minimum.
    """
    xs = np.asarray(saddle, float)
    w, V = np.linalg.eigh(landscape.hess(xs))
    if not (w[0] < 0 and (w.size == 1 or w[1] > 0)):
        raise ValueError("not an index-1 saddle")
    v = V[:, 0]
    Es = landscape.E(xs)
    ends, paths, energies = [], [], []
    for s in (1.0, -1.0):
        walk = descent_path(landscape, xs + s * kick * v, step=step, gtol=gtol)
        end, ok = refine_saddle(landscape, walk[-1], gtol)
        if not ok:
            end = find_minimum(landscape, walk[-1], atol=gtol)
        if classify(landscape, end, eig_tol).kind != "minimum":
            raise RuntimeError("a downhill walk from the saddle did not end in a minimum")
        ends.append(end)
        paths.append(np.vstack([xs, walk, end]))
        energies.append(landscape.E(end))
    return Connection(xs, tuple(ends), tuple(paths), tuple(energies),
                      (Es - energies[0], Es - energies[1]))


def lowest_route(n_states: int, links, start: int, goal: int):
    """Route from ``start`` to ``goal`` whose highest saddle energy is lowest.

    ``links`` is a list of (state_a, state_b, saddle_energy, label). Returns
    (highest saddle energy, list of states, list of labels), or
    (inf, [], []) if the two states are not connected.
    """
    adj = [[] for _ in range(n_states)]
    for a, b, e, lab in links:
        adj[a].append((b, e, lab))
        adj[b].append((a, e, lab))
    best = [np.inf] * n_states
    prev = [None] * n_states
    best[start] = -np.inf
    heap = [(-np.inf, start)]
    while heap:
        h, i = heapq.heappop(heap)
        if h > best[i]:
            continue
        if i == goal:
            break
        for j, e, lab in adj[i]:
            hj = max(h, e)
            if hj < best[j]:
                best[j] = hj
                prev[j] = (i, lab)
                heapq.heappush(heap, (hj, j))
    if not np.isfinite(best[goal]):
        return np.inf, [], []
    states, labels = [goal], []
    while states[-1] != start:
        i, lab = prev[states[-1]]
        labels.append(lab)
        states.append(i)
    return float(best[goal]), states[::-1], labels[::-1]
