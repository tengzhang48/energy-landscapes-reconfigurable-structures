"""The landscape behind the snap: stationary points at fixed volume, barriers, energy against pole displacement.

At a fixed amount of liquid the cavity volume V is a constraint and the pressure its Lagrange multiplier,
so every stationary point at fixed volume V0 is a point of the pressure-volume path where V = V0. This module
reads them off the path, refines them by Newton's method on the constrained problem, classifies them by the
index of the Hessian on the constraint (stable shape: 0, transition state: 1), and computes the energy at fixed
volume against a prescribed pole displacement.
"""
from __future__ import annotations

import numpy as np

from reconfig.volume_control import (constrained_index_dense, constrained_newton, locate, probe_path,
                                     residual_tolerance, stability_indices)


def _np(a):
    return np.asarray(a, float)


def classify_fixed_volume(s, q, p, dense=False):
    """(index under pressure control, index at fixed volume, b.H^-1 b) at an equilibrium (q, p)."""
    H = s.hessian(q, p)
    b = _np(s.grad_volume(q))
    ip, iv, sdv = stability_indices(H, b)
    out = dict(index_p=ip, index_v=iv, dVdp=sdv)
    if dense:
        n_dense, w = constrained_index_dense(H, b)
        out["index_v_dense"] = n_dense
        out["lowest_constrained_eigs"] = w[:3].tolist()
    return out


def states_at_volume(s, path, V0, *, gtol=None, dense=False):
    """All stationary points at fixed volume V0 on the path (in path order), refined and classified."""
    gtol = residual_tolerance(s, float(path.scale[-1])) if gtol is None else gtol
    out = []
    for k in range(len(path.V) - 1):
        if (path.V[k] - V0) * (path.V[k + 1] - V0) < 0:
            pt = locate(s, path, k, lambda q, p, V, dV, dp: V - V0)
            q, p, _, it, res = constrained_newton(s, pt["q"], pt["p"], V0, gtol=gtol)
            c = classify_fixed_volume(s, q, p, dense=dense)
            out.append(dict(k=k, q=q, p=p, E=float(s.energy(q)), V=float(s.volume(q)), newton_iterations=it,
                            residual=res, **c))
    return out


def pole_y(s, mesh, q, name="pole_outer"):
    return float(s.node_disp(q, mesh.nodes[name])[1])


def barrier_table(s, mesh, path, ev, n=12, dense=False):
    """Stationary points and barriers at volumes between the volume minimum M and the limit point L."""
    VL, VM = ev["L"]["V"], ev["M"]["V"]
    rows = []
    for V0 in VM + (VL - VM) * np.linspace(0.04, 0.995, n):
        st = states_at_volume(s, path, V0, dense=dense)
        if len(st) != 3:
            rows.append(dict(V0=float(V0), n_states=len(st)))
            continue
        A, S, B = st
        rows.append(dict(V0=float(V0), n_states=3,
                         E_A=A["E"], E_S=S["E"], E_B=B["E"], p_A=A["p"], p_S=S["p"], p_B=B["p"],
                         index_v=[A["index_v"], S["index_v"], B["index_v"]],
                         index_p=[A["index_p"], S["index_p"], B["index_p"]],
                         index_v_dense=[x.get("index_v_dense") for x in (A, S, B)],
                         barrier_A_to_B=S["E"] - A["E"], barrier_B_to_A=S["E"] - B["E"], drop_A_to_B=A["E"] - B["E"],
                         y_A=pole_y(s, mesh, A["q"]), y_S=pole_y(s, mesh, S["q"]), y_B=pole_y(s, mesh, B["q"])))
    return rows


def energy_vs_pole(s, mesh, path, V0, *, q_start, p_start, direction=-1.0, y_stop=None, max_steps=600, ds=0.004,
                   ds_max=0.02):
    """E at fixed volume V0 against the prescribed outer pole displacement, from a stationary point at V0.

    The curve is followed by arc length, so it follows a fold of the pole-controlled problem (the pole displacement
    turns back) instead of jumping; E against the pole displacement then has a cusp at each fold. The stationary
    points at fixed volume are the zeros of the pole force f."""
    node = mesh.nodes["pole_outer"]
    dof = s.dof(node, 1)
    pscale = float(path.scale[-1])
    f_ref = pscale * float(np.max(np.abs(_np(s.grad_volume(q_start))))) * 10.0
    stop = None
    if y_stop is not None:
        stop = (lambda q, p, f: q[dof] < y_stop) if direction < 0 else (lambda q, p, f: q[dof] > y_stop)
    curve, counts = probe_path(s, q_start, p_start, V0, dof, direction, f_ref=f_ref, p_ref=pscale, v_ref=1.0,
                               ds=ds, ds_max=ds_max, max_steps=max_steps, stop=stop)
    n = s.n_free
    Q = curve.z[:, :n]
    return dict(y=Q[:, dof].copy(), E=np.array([float(s.energy(q)) for q in Q]), f=curve.z[:, n + 1].copy(),
                p=curve.z[:, n].copy(), V=np.array([float(s.volume(q)) for q in Q]), message=curve.message,
                n_grad=counts["n_grad"], n_hess=counts["n_hess"], Q=Q)


def pole_patch_weights(s, mesh, phi_deg=20.0):
    """Weights c with c . q = the area-weighted mean vertical displacement of the outer face within the polar angle
    phi_deg of the pole (a distributed measure: the node on the axis carries no area, hence no weight)."""
    X = np.asarray(mesh.X)
    chain = np.asarray(mesh.surfaces["outer"], int)
    phi = np.degrees(np.arctan2(X[chain, 0], X[chain, 1]))
    w = np.zeros(len(chain))
    for i in range(len(chain) - 1):
        if phi[i + 1] <= phi_deg + 1e-9:
            a, b = X[chain[i]], X[chain[i + 1]]
            area = np.pi * (a[0] + b[0]) * np.hypot(*(b - a))
            w[i] += 0.5 * area
            w[i + 1] += 0.5 * area
    c = np.zeros(s.n_free)
    for i, node in enumerate(chain):
        if w[i] > 0:
            c[s.dof(int(node), 1)] = w[i]
    return c / np.sum(w)


class _PatchProbe:
    """Equilibria at fixed volume with the mean vertical displacement c . q of a pole patch prescribed through a
    distributed load f c: unknowns z = (q, p, f)."""

    def __init__(self, s, V0, c):
        self.s, self.V0, self.c = s, V0, c
        self.n_grad = self.n_hess = 0

    def residual(self, z):
        n = self.s.n_free
        q, p, f = z[:n], z[n], z[n + 1]
        self.n_grad += 1
        if not np.isfinite(float(self.s.energy(q))):
            return np.full(n + 1, np.nan)
        r = _np(self.s.grad_energy(q)) - p * _np(self.s.grad_volume(q)) - f * self.c
        return np.concatenate([r, [float(self.s.volume(q)) - self.V0]])

    def jacobian(self, z):
        import scipy.sparse as sp
        n = self.s.n_free
        q, p = z[:n], z[n]
        self.n_hess += 1
        H = self.s.hessian(q, p)
        b = _np(self.s.grad_volume(q))
        top = sp.hstack([H, sp.csc_matrix(-b[:, None]), sp.csc_matrix(-self.c[:, None])])
        bot = sp.hstack([sp.csc_matrix(b[None, :]), sp.csc_matrix((1, 2))])
        return sp.vstack([top, bot]).tocsr()


def energy_vs_patch(s, mesh, path, V0, *, q_start, p_start, direction=-1.0, stop_at=None, phi_deg=20.0,
                    max_steps=3000, ds=0.004, ds_max=0.02):
    """E at fixed volume V0 against the prescribed mean vertical displacement of the pole patch (polar angle
    <= phi_deg), from a stationary point at V0, followed by arc length."""
    from reconfig.arclength import follow_sparse
    c = pole_patch_weights(s, mesh, phi_deg)
    n = s.n_free
    pscale = float(path.scale[-1])
    pr = _PatchProbe(s, V0, c)
    scale = np.concatenate([np.full(n, np.sqrt(n)), [pscale, pscale * 10.0]])
    z0 = np.concatenate([np.asarray(q_start, float), [p_start, 0.0]])
    d = np.concatenate([direction * c / np.linalg.norm(c), [0.0, 0.0]])
    stop = None if stop_at is None else (lambda z, t: direction * (c @ z[:n] - stop_at) > 0)
    curve = follow_sparse(pr.residual, pr.jacobian, z0, d, scale=scale, ds=ds, ds_max=ds_max, max_steps=max_steps,
                          tol=residual_tolerance(s, pscale), stop=stop)
    Q = curve.z[:, :n]
    return dict(y=Q @ c, E=np.array([float(s.energy(q)) for q in Q]), f=curve.z[:, n + 1].copy(),
                p=curve.z[:, n].copy(), message=curve.message, Q=Q, c=c, n_grad=pr.n_grad, n_hess=pr.n_hess)


def critical_mode(s, q, p):
    """The softest direction of the Hessian on the constraint b . dq = 0 at (q, p) (dense; small models)."""
    H = s.hessian(q, p).toarray()
    b = _np(s.grad_volume(q))
    Qm, _ = np.linalg.qr(np.column_stack([b, np.eye(b.size)[:, : b.size - 1]]))
    Z = Qm[:, 1:]
    w, U = np.linalg.eigh(Z.T @ H @ Z)
    v = Z @ U[:, 0]
    return float(w[0]), v / np.linalg.norm(v), w[:4]
