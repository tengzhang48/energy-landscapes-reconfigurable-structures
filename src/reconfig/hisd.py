"""High-index saddle dynamics and the search of a solution landscape.

High-index saddle dynamics (HiSD) for an index-k saddle:

    x'   = -(I - 2 sum_i v_i v_i^T) grad E,
    v_i' = -(I - v_i v_i^T - 2 sum_{j<i} v_j v_j^T) H v_i,     i = 1 .. k,

with orthonormal v_i. The point climbs along the k directions v_i and
descends along all others, while the v_i relax towards the k softest
Hessian modes; index-k saddles are its stable fixed points. k = 0 is
gradient descent. Here H v_i is the exact Hessian times v_i (the Hessian is
cheap for small models); the original method uses a finite difference of
the gradient. Forward Euler, re-orthonormalised every step.

Downward search (the "solution landscape" or pathway map), as stated by Yin
et al. (2020): from an index-m saddle x* with unstable eigenvectors v_1 .. v_m
(most negative first), a lower index-k saddle, for every k < m, is sought
from x* +/- eps u, with u "along a linear combination of (m - k) vectors
(whose negative eigenvalues have the smallest magnitudes)", that is of
v_(k+1) .. v_m, and "the other k orthonormal vectors" v_1 .. v_k as the initial
directions. k = 0 is a descent. "Normally, a pair of index-k saddles can be
found this way, corresponding to the ± sign." For m - k = 1, u = v_m. For
m - k >= 2 the paper leaves the coefficients of the combination open; here
they are a choice, the ``push`` argument of :func:`solution_landscape`. Each
new point is searched in turn, down to the minima. Upward search: from an
index-m point, x* +/- eps u with u the eigenvector of the smallest positive
eigenvalue, and HiSD for index m + 1 with the m unstable eigenvectors and u as
directions.

References: J. Yin, L. Zhang, P. Zhang, SIAM J. Sci. Comput. 41, A3576
(2019), doi:10.1137/19M1253356 (high-index saddle dynamics); J. Yin,
Y. Wang, J. Z. Y. Chen, P. Zhang, L. Zhang, Phys. Rev. Lett. 124, 090601
(2020), doi:10.1103/PhysRevLett.124.090601 (downward and upward search).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .landscape import Landscape, classify
from .saddle import refine_saddle


@dataclass
class HisdResult:
    x: np.ndarray
    converged: bool              # |grad E| <= gtol
    steps: int
    k: int                       # index the dynamics was set up for
    path: np.ndarray
    message: str = ""


def _orthonormalize(V):
    if V.shape[1] == 0:
        return V
    Q, R = np.linalg.qr(V)
    return Q * np.where(np.diag(R) < 0, -1.0, 1.0)      # keep the orientation of each column


def hisd(landscape: Landscape, x0, V0, dt: float, gtol: float, dt_v: float | None = None,
         max_steps: int = 50_000, max_step: float | None = None,
         max_energy: float | None = None) -> HisdResult:
    """High-index saddle dynamics for an index-k saddle, k = number of columns of ``V0``.

    Parameters
    ----------
    V0 : (n, k) initial directions (k = 0: gradient descent to a minimum).
    dt, dt_v : time steps for x and for the directions (dt_v = dt by default).
    gtol : converged when |grad E| <= gtol. The index of the end point is not
        assumed: classify it.
    max_step : optional cap on the length of one step of x.
    max_energy : optional; stop (unconverged) once the energy exceeds it.
    """
    x = np.asarray(x0, float).copy()
    V = _orthonormalize(np.array(V0, float).reshape(x.size, -1))
    k = V.shape[1]
    dt_v = dt if dt_v is None else dt_v
    path = [x.copy()]
    for step in range(max_steps + 1):
        E = landscape.E(x)
        if not np.isfinite(E):
            return HisdResult(x, False, step, k, np.array(path), "left the model's valid range")
        if max_energy is not None and E > max_energy:
            return HisdResult(x, False, step, k, np.array(path), f"energy {E:.3g} exceeded max_energy")
        g = landscape.grad(x)
        if np.linalg.norm(g) <= gtol:
            return HisdResult(x, True, step, k, np.array(path))
        if step == max_steps:
            break
        dx = -dt * (g - 2.0 * V @ (V.T @ g))
        if max_step is not None:
            n = np.linalg.norm(dx)
            if n > max_step:
                dx *= max_step / n
        if k:
            HV = landscape.hess(x) @ V
            Vn = V.copy()
            for i in range(k):
                Hv = HV[:, i]
                proj = Hv - V[:, i] * (V[:, i] @ Hv) - 2.0 * V[:, :i] @ (V[:, :i].T @ Hv)
                Vn[:, i] = V[:, i] - dt_v * proj
            V = _orthonormalize(Vn)
        x = x + dx
        path.append(x.copy())
    return HisdResult(x, False, max_steps, k, np.array(path), f"not converged after {max_steps} steps")


@dataclass
class Node:
    x: np.ndarray
    index: int
    energy: float
    eigenvalues: np.ndarray


@dataclass
class SolutionLandscape:
    nodes: list = field(default_factory=list)       # Node
    edges: list = field(default_factory=list)       # (parent, child), child found from parent
    searches: list = field(default_factory=list)    # one dict per HiSD run


def _add(nodes, L, x, same_tol, tol):
    for i, nd in enumerate(nodes):
        if np.linalg.norm(nd.x - x) <= same_tol:
            return i, False
    pt = classify(L, x, tol)
    nodes.append(Node(np.asarray(x, float), pt.index, L.E(x), pt.eigenvalues))
    return len(nodes) - 1, True


def push_directions(W, push="signs", rng=None):
    """Unit push directions in the span of the columns of W (the m - k push vectors).

    One column: that vector. Several columns (the paper leaves the combination
    open; this is a choice):

    - ``"signs"`` (default): equal weights with every sign pattern,
      w_1 +/- w_2 +/- ... (the first sign fixed; the search tries +u and -u);
    - ``"axes"``: each vector alone;
    - an integer n (two columns only): n directions at angles pi j / n;
    - ``"random"``: four random combinations drawn from ``rng``.
    """
    p = W.shape[1]
    if p == 1:
        return [W[:, 0]]
    if push == "signs":
        coefs = [np.array((1.0,) + s) for s in itertools.product((1.0, -1.0), repeat=p - 1)]
    elif push == "axes":
        coefs = list(np.eye(p))
    elif push == "random":
        rng = np.random.default_rng() if rng is None else rng
        coefs = [rng.normal(size=p) for _ in range(4)]
    elif isinstance(push, int) and not isinstance(push, bool):
        if p != 2:
            raise ValueError("an integer push (angles) is defined for two push vectors only")
        coefs = [np.array([np.cos(a), np.sin(a)]) for a in np.pi * np.arange(push) / push]
    else:
        raise ValueError(f"unknown push {push!r}")
    return [W @ (c / np.linalg.norm(c)) for c in coefs]


def solution_landscape(landscape: Landscape, x_parent, eps: float, dt: float, gtol: float,
                       refine_gtol: float, same_tol: float, upward: bool = False,
                       dt_v: float | None = None, max_steps: int = 50_000, max_nodes: int = 200,
                       max_step: float | None = None, jitter: float = 0.0, rng=None,
                       eig_tol: float = 1e-8, max_energy: float | None = None,
                       push="signs") -> SolutionLandscape:
    """Search the stationary points connected to ``x_parent``, generation by generation.

    From every point of index m > 0 the search looks for every lower index
    k < m, as in Yin et al. (2020); ``push`` chooses the push directions when
    m - k >= 2 (see :func:`push_directions`). Each HiSD end point is polished
    by Newton steps (``refine_gtol``) and classified by its Hessian; points
    closer than ``same_tol`` are the same. A search may end at a point whose
    index differs from k (the record keeps both). With ``upward``, every found
    point is also searched upward (index + 1), and new points are searched
    downward in turn. ``jitter`` > 0 adds a random displacement of size
    jitter * eps to each start (to test robustness; the published method uses
    none).
    """
    L = landscape
    rng = np.random.default_rng() if rng is None else rng
    xp, ok = refine_saddle(L, x_parent, refine_gtol)
    if not ok:
        raise RuntimeError("the parent is not a stationary point (Newton refinement failed)")
    out = SolutionLandscape()
    _add(out.nodes, L, xp, same_tol, eig_tol)
    queue = [0]
    while queue and len(out.nodes) < max_nodes:
        i = queue.pop(0)
        nd = out.nodes[i]
        w, Vec = np.linalg.eigh(L.hess(nd.x))
        m, n = nd.index, nd.x.size
        plans = []
        for k in range(m - 1, -1, -1):                # downward: every lower index k < m
            for u in push_directions(Vec[:, k:m], push, rng):
                plans.append(("down", k, u, Vec[:, :k]))
        if upward and m < n:                          # upward: index m + 1
            plans.append(("up", m + 1, Vec[:, m], Vec[:, :m + 1]))
        for direction, k, u, V0 in plans:
            for sign in (1.0, -1.0):
                x0 = nd.x + sign * eps * u
                if jitter > 0:
                    r = rng.normal(size=n)
                    x0 = x0 + jitter * eps * r / np.linalg.norm(r)
                res = hisd(L, x0, V0, dt, gtol, dt_v=dt_v, max_steps=max_steps, max_step=max_step,
                           max_energy=max_energy)
                rec = dict(parent=i, direction=direction, k=k, sign=sign, push=np.round(u, 6).tolist(),
                           steps=res.steps, converged=res.converged, message=res.message, child=None,
                           child_index=None)
                if res.converged:
                    xr, ok = refine_saddle(L, res.x, refine_gtol)
                    if ok:
                        j, new = _add(out.nodes, L, xr, same_tol, eig_tol)
                        rec.update(child=j, child_index=out.nodes[j].index)
                        if (i, j) not in out.edges and i != j:
                            out.edges.append((i, j))
                        if new and (out.nodes[j].index > 0 or upward):
                            queue.append(j)
                    else:
                        rec["message"] = "Newton refinement of the end point failed"
                out.searches.append(rec)
    return out
