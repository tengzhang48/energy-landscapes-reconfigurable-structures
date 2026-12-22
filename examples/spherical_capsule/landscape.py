"""The landscape the paper does not compute: stationary points at fixed volume and at fixed pressure, barriers,
relaxation from the transition state, saddle searches from the sphere.

Every statement about stability is within axisymmetric, torsionless deformations, as in the paper.
"""
from __future__ import annotations

import numpy as np

from capsule import (Counter, _tangent_basis, describe, indices, random_smooth_start, random_start, sphere_at_volume,
                     stationary_at_volume)
from reconfig.volume_control import constrained_newton


def _gtol(s):
    """Newton tolerance on max |grad E - p grad V|: the round-off of the forces grows with N^2 and with E_B."""
    return 1e-10 * max(1.0, (s.N / 200.0) ** 2) * max(1.0, s.EB / 1e-3)


def newton_at_pressure(s, q0, p, gtol=None, max_iter=40):
    from scipy.sparse.linalg import splu
    gtol = _gtol(s) if gtol is None else gtol
    q = np.asarray(q0, float).copy()
    for _ in range(max_iter):
        r = np.asarray(s.grad_energy(q)) - p * np.asarray(s.grad_volume(q))
        if np.max(np.abs(r)) <= gtol:
            return q
        q = q - splu(s.hessian(q, p)).solve(r)
    raise RuntimeError(f"Newton at fixed pressure: residual {np.max(np.abs(r)):.2e}")


def states_at_volume(s, br, V, k_range=None):
    """Stationary points of a followed branch at volume V (crossings of the path points), refined by Newton's
    method on the constraint and classified."""
    out = []
    ks = range(len(br["V"]) - 1) if k_range is None else range(*k_range)
    for k in ks:
        a, b = br["V"][k] - V, br["V"][k + 1] - V
        if a * b < 0:
            t = a / (a - b)
            q0 = (1 - t) * br["q"][k] + t * br["q"][k + 1]
            p0 = (1 - t) * br["p"][k] + t * br["p"][k + 1]
            q, p, _, it, res = constrained_newton(s, q0, p0, V, gtol=_gtol(s), max_iter=40)
            ip, iv, _ = indices(s, q, p)
            out.append(dict(k=k, q=q, p=p, E=float(s.energy(q)), V=V, index_p=ip, index_v=iv, label=describe(s, q)))
    return out


def states_at_pressure(s, br, p, k_range=None):
    """Stationary points of a followed branch at pressure p, refined by Newton's method at that pressure."""
    out = []
    ks = range(len(br["p"]) - 1) if k_range is None else range(*k_range)
    for k in ks:
        a, b = br["p"][k] - p, br["p"][k + 1] - p
        if a * b < 0:
            t = a / (a - b)
            q0 = (1 - t) * br["q"][k] + t * br["q"][k + 1]
            q = newton_at_pressure(s, q0, p)
            ip, iv, _ = indices(s, q, p)
            V = float(s.volume(q))
            E = float(s.energy(q))
            out.append(dict(k=k, q=q, p=p, E=E, V=V, G=E - p * V, index_p=ip, index_v=iv, label=describe(s, q)))
    return out


def sphere_state(s, V):
    q, p = sphere_at_volume(s, V)
    ip, iv, _ = indices(s, q, p)
    return dict(q=q, p=p, E=float(s.energy(q)), V=V, index_p=ip, index_v=iv, label=describe(s, q))


def fixed_volume_triplet(s, br2, k_turn, V):
    """At volume V: the sphere, the state on the upper part of branch 2 (from the turning point k_turn to the
    sphere end) and on the lower part (before k_turn). Returns (sphere, upper, lower) or None where missing."""
    sph = sphere_state(s, V)
    up = states_at_volume(s, br2, V, (k_turn, len(br2["V"]) - 1))
    lo = states_at_volume(s, br2, V, (0, k_turn))
    up = up[-1] if up else None              # the one nearest the sphere end
    lo = lo[-1] if lo else None              # the one nearest the turning point (largest V side)
    return sph, up, lo


def unstable_direction(s, q, p):
    """Eigenvector of the Hessian of E - p V projected on b . dq = 0 with the lowest eigenvalue (dense), and the
    eigenvalue."""
    b = np.asarray(s.grad_volume(q))
    Z = _tangent_basis(b)
    H = s.hessian(q, p).toarray()
    w, U = np.linalg.eigh(Z.T @ H @ Z)
    return Z @ U[:, 0], float(w[0]), w[:4]


def relax_both_sides(s, ts, eps=0.01):
    """From a transition state at fixed volume, step by eps (root mean square nodal displacement) along +- its
    unstable direction and minimise at the same volume; returns the two end states."""
    v, lam, w = unstable_direction(s, ts["q"], ts["p"])
    v = v / np.sqrt(np.mean(v ** 2))
    ends = []
    for sign in (+1.0, -1.0):
        cnt = Counter()
        res = stationary_at_volume(s, ts["q"] + sign * eps * v, ts["V"], mode="min", gtol=_gtol(s) * 10, cnt=cnt,
                                   max_iter=400)
        ends.append(dict(sign=sign, E=res["E"], p=res["p"], index_v=res["index_v"], converged=res["converged"],
                         label=describe(s, res["q"]), n_grad=cnt.n_grad, n_hess=cnt.n_hess, q=res["q"]))
    return dict(eigenvalue=lam, lowest=w.tolist(), ends=ends)


def saddle_search(s, V, seeds=range(4), amplitude=0.01, smooth=True, max_iter=300, trust=0.005):
    """Eigenvector following at fixed volume from the sphere plus a random perturbation: uphill along the softest
    direction, downhill along all others, each seed in both directions of the first uphill step. Returns the
    runs with their end points."""
    sph = sphere_state(s, V)
    runs = []
    for seed in seeds:
        q0 = (random_smooth_start(s, sph["q"], amplitude, seed) if smooth
              else random_start(s, sph["q"], amplitude, seed))
        for sign in (+1.0, -1.0):
            cnt = Counter()
            res = stationary_at_volume(s, q0, V, mode="saddle", uphill_sign=sign, gtol=_gtol(s) * 10, trust=trust,
                                       max_iter=max_iter, cnt=cnt, stop_energy=10.0 * sph["E"])
            runs.append(dict(seed=seed, sign=sign, converged=res["converged"], E=res["E"], p=res["p"],
                             index_v=res["index_v"], label=describe(s, res["q"]), n_grad=cnt.n_grad,
                             n_hess=cnt.n_hess, iterations=res["iterations"], q=res["q"]))
    return sph, runs
