"""A structure loaded through a cavity: pressure control and volume control.

A pressure p in a cavity of volume V(q) does the work p dV, so the loaded
structure has the potential

    Pi(q; p) = E(q) - p V(q),

and its equilibria satisfy grad E = p grad V. They form one curve in (q, p),
followed here by arc length (:func:`pressure_volume_path`). Two controls
read this curve differently:

- **pressure control** (p held, a gas reservoir): a point is stable when the
  Hessian H of Pi is positive definite; its index is the number of negative
  eigenvalues of H;
- **volume control** (the amount of liquid held): V(q) = V0 is a constraint
  and p its Lagrange multiplier; a point is stable when H is positive definite
  on the tangent space b . dq = 0, b = grad V.

The two indices are related exactly. The bordered matrix [[H, b], [b^T, 0]]
has one more negative eigenvalue than H restricted to b . dq = 0, and, by
Haynsworth's inertia additivity, n_neg(H) + [b . H^-1 b > 0] negative
eigenvalues. Along the curve, dV/dp = b . H^-1 b. Hence

    index under volume control = index under pressure control - 1
                                 where the pressure falls while the volume grows,

and the two are equal where p and V grow or fall together (Maddocks 1987,
"Stability and folds"). A stretch of the curve between a pressure maximum and
the following volume maximum is stable under volume control only.

The structure is any object with ``energy(q)``, ``grad_energy(q)``,
``volume(q)``, ``grad_volume(q)`` and ``hessian(q, p)`` (sparse Hessian of
E - p V), such as :class:`reconfig.models.axisym_solid.AxisymSolid`.

References: E. V. Haynsworth, Linear Algebra Appl. 1, 73 (1968),
doi:10.1016/0024-3795(68)90050-5; J. H. Maddocks, Arch. Ration. Mech. Anal. 99,
301 (1987), doi:10.1007/BF00282049.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .arclength import SparseCurve, follow_sparse, locate_on_curve


def _np(a):
    return np.asarray(a, dtype=float)


def _count_below(H, sigma=0.0) -> int:
    """Exact number of eigenvalues of sparse symmetric H below sigma (Sylvester's law of inertia)."""
    from .jax.hessian import count_below
    return count_below(H, sigma)


def stability_indices(H, b):
    """Index under pressure control, index under volume control, and b . H^-1 b (= dV/dp on the curve).

    H: sparse Hessian of E - p V; b: grad V. Requires H nonsingular.
    """
    n_p = _count_below(H.tocsc())
    y = splu(H.tocsc()).solve(np.asarray(b, float))
    s = float(np.dot(b, y))
    n_v = n_p + (1 if s > 0 else 0) - 1
    return n_p, n_v, s


def constrained_index_dense(H, b):
    """Index of H on the tangent space b . dq = 0, from the eigenvalues of Z^T H Z (Z: orthonormal basis of
    that space). Dense; for checks on small models."""
    H = H.toarray() if sp.issparse(H) else np.asarray(H)
    b = np.asarray(b, float)
    Qm, _ = np.linalg.qr(np.column_stack([b, np.eye(b.size)[:, : b.size - 1]]))
    Z = Qm[:, 1:]
    w = np.linalg.eigvalsh(Z.T @ H @ Z)
    return int(np.sum(w < 0)), w


class _PV:
    """Residual and Jacobian of grad E - p grad V = 0 in z = (q, p), with evaluation counts."""

    def __init__(self, s):
        self.s = s
        self.n_grad = 0
        self.n_hess = 0

    def residual(self, z):
        q, p = z[:-1], z[-1]
        self.n_grad += 1
        if not np.isfinite(float(self.s.energy(q))):        # an element inverted or past the Gent limit
            return np.full(q.size, np.nan)
        return _np(self.s.grad_energy(q)) - p * _np(self.s.grad_volume(q))

    def jacobian(self, z):
        q, p = z[:-1], z[-1]
        self.n_hess += 1
        H = self.s.hessian(q, p)
        b = _np(self.s.grad_volume(q))
        return sp.hstack([H, sp.csc_matrix(-b[:, None])]).tocsr()


@dataclass
class PressureVolumePath:
    q: np.ndarray            # (m, n) states
    p: np.ndarray            # (m,) pressure
    V: np.ndarray            # (m,) cavity volume change
    E: np.ndarray            # (m,) elastic energy
    dVds: np.ndarray         # (m,) volume component of the tangent
    dpds: np.ndarray         # (m,) pressure component of the tangent
    curve: SparseCurve
    scale: np.ndarray
    n_grad: int = 0
    n_hess: int = 0
    index_p: np.ndarray | None = None
    index_v: np.ndarray | None = None
    dVdp: np.ndarray | None = None
    events: dict = field(default_factory=dict)


def residual_tolerance(s, p_ref: float, rtol: float = 1e-9) -> float:
    """Tolerance on max |grad E - p grad V|: ``rtol`` times the pressure forces p_ref max |grad V| at rest, and at
    least 100 times the round-off of grad E at the rest state (which grows with the bulk modulus)."""
    q0 = np.zeros(s.n_free)
    floor = float(np.max(np.abs(_np(s.grad_energy(q0)))))
    return max(rtol * p_ref * float(np.max(np.abs(_np(s.grad_volume(q0))))), 100.0 * floor)


def pressure_volume_path(s, *, p_ref: float, v_ref: float, q0=None, ds: float = 0.01, ds_max: float = 0.05,
                         ds_min: float = 1e-9, max_steps: int = 3000, tol: float | None = None,
                         stop=None, max_turn: float = 20.0) -> PressureVolumePath:
    """Equilibrium path of E - p V from the rest state (q = 0, p = 0) towards growing volume.

    ``p_ref`` and ``v_ref``: typical pressure and volume of the path; arc length
    is measured in (q / (L sqrt(n)), p / p_ref) with L = v_ref^(1/3), so that the
    displacements count by their root mean square. ``stop(q, p, V, dVds)``
    ends the path. ``tol`` on the residual defaults to :func:`residual_tolerance`.
    """
    n = s.n_free
    q0 = np.zeros(n) if q0 is None else np.asarray(q0, float)
    pv = _PV(s)
    tol = residual_tolerance(s, p_ref) if tol is None else tol
    L = v_ref ** (1.0 / 3.0)
    scale = np.concatenate([np.full(n, L * np.sqrt(n)), [p_ref]])
    z0 = np.concatenate([q0, [0.0]])
    direction = np.zeros(n + 1)
    direction[-1] = 1.0
    stop_fn = None
    if stop is not None:
        def stop_fn(z, t):
            q = z[:-1]
            return stop(q, z[-1], float(s.volume(q)), float(np.dot(_np(s.grad_volume(q)), t[:-1])))
    curve = follow_sparse(pv.residual, pv.jacobian, z0, direction, scale=scale, ds=ds, ds_min=ds_min,
                          ds_max=ds_max, max_steps=max_steps, tol=tol, max_turn=max_turn, stop=stop_fn)
    Q = curve.z[:, :-1]
    P = curve.z[:, -1]
    V = np.array([float(s.volume(q)) for q in Q])
    E = np.array([float(s.energy(q)) for q in Q])
    dVds = np.array([float(np.dot(_np(s.grad_volume(q)), t[:-1])) for q, t in zip(Q, curve.t)])
    path = PressureVolumePath(Q, P, V, E, dVds, curve.t[:, -1].copy(), curve, scale,
                              n_grad=pv.n_grad, n_hess=pv.n_hess)
    path.tol = tol
    return path


def add_indices(s, path: PressureVolumePath, every: int = 1):
    """Index under pressure control and under volume control at every ``every``-th point of the path."""
    idx = np.arange(0, len(path.p), every)
    ip, iv, dvdp = np.full(len(path.p), -1), np.full(len(path.p), -1), np.full(len(path.p), np.nan)
    for k in idx:
        H = s.hessian(path.q[k], path.p[k])
        try:
            a, b_, c = stability_indices(H, _np(s.grad_volume(path.q[k])))
        except RuntimeError:
            continue
        ip[k], iv[k], dvdp[k] = a, b_, c
    path.index_p, path.index_v, path.dVdp = ip, iv, dvdp
    return path


def locate(s, path: PressureVolumePath, k: int, fn):
    """Refine the point between path points k and k+1 where fn(q, p, V, dVds, dpds) changes sign."""
    pv = _PV(s)
    tk = path.curve.t[k] / path.scale
    tk = tk / np.linalg.norm(tk)
    h = float(tk @ ((path.curve.z[k + 1] - path.curve.z[k]) / path.scale))   # the accepted step length

    def f(z, t):
        q = z[:-1]
        return fn(q, z[-1], float(s.volume(q)), float(np.dot(_np(s.grad_volume(q)), t[:-1])), t[-1])

    tol = getattr(path, "tol", None) or residual_tolerance(s, float(path.scale[-1]))
    try:
        z, t, _ = locate_on_curve(pv.residual, pv.jacobian, path.curve.z[k], path.curve.t[k], h, f,
                                  scale=path.scale, tol=tol)
    except RuntimeError:
        # the step is too long for one fixed hyperplane: follow it again in sub-steps, then locate in the sub-step
        sub = follow_sparse(pv.residual, pv.jacobian, path.curve.z[k], path.curve.t[k], scale=path.scale,
                            ds=h / 16, ds_max=h / 16, max_steps=40, tol=tol, max_turn=None,
                            stop=lambda z, t: f(z, t) * f(path.curve.z[k], path.curve.t[k]) <= 0)
        if not np.sign(f(sub.z[-1], sub.t[-1])) != np.sign(f(sub.z[0], sub.t[0])):
            raise
        j = len(sub.z) - 2
        tj = sub.t[j] / path.scale
        tj = tj / np.linalg.norm(tj)
        hj = float(tj @ ((sub.z[j + 1] - sub.z[j]) / path.scale))
        z, t, _ = locate_on_curve(pv.residual, pv.jacobian, sub.z[j], sub.t[j], hj, f, scale=path.scale, tol=tol)
    q = z[:-1]
    return dict(q=q, p=float(z[-1]), V=float(s.volume(q)), E=float(s.energy(q)),
                dVds=float(np.dot(_np(s.grad_volume(q)), t[:-1])), dpds=float(t[-1]),
                n_grad=pv.n_grad, n_hess=pv.n_hess)


def snap_points(s, path: PressureVolumePath):
    """The volume limit point L (first maximum of V), the following volume minimum M, and the isochoric
    point I (V back to V_L on the lower branch). Raises if the path has no volume maximum."""
    d = path.dVds
    kL = next((k for k in range(len(d) - 1) if d[k] > 0 >= d[k + 1]), None)
    if kL is None:
        raise ValueError("no limit point in volume on this path: the cap does not snap at constant volume")
    L = locate(s, path, kL, lambda q, p, V, dV, dp: dV)
    kM = next((k for k in range(kL + 1, len(d) - 1) if d[k] < 0 <= d[k + 1]), None)
    if kM is None:
        raise ValueError("the path ends before the volume minimum")
    M = locate(s, path, kM, lambda q, p, V, dV, dp: dV)
    kI = next((k for k in range(kM + 1, len(d) - 1) if path.V[k] < L["V"] <= path.V[k + 1]), None)
    if kI is None:
        raise ValueError("the path ends before the isochoric point")
    I = locate(s, path, kI, lambda q, p, V, dV, dp: V - L["V"])
    kP = next((k for k in range(len(d) - 1) if path.dpds[k] > 0 >= path.dpds[k + 1]), None)
    Pmax = locate(s, path, kP, lambda q, p, V, dV, dp: dp) if kP is not None and kP < kL else None
    return dict(L=L, M=M, I=I, kL=kL, kM=kM, kI=kI, Pmax=Pmax, kP=kP)


def released_energy(path: PressureVolumePath, ev: dict, rule: str = "hermite"):
    """Delta E two ways: the area -int_Gamma p dV from L to I along the path points (with L and I inserted), and
    the drop of elastic energy E(L) - E(I).

    rule = "hermite": p and V are cubic Hermite interpolants in the arc length between path points, built from
    their values and their derivatives along the unit tangent, and p dV/ds is integrated by 4-point Gauss rule
    (error of fourth order in the step); rule = "trapezoid": the trapezoid rule on (V, p).
    """
    L, I = ev["L"], ev["I"]
    k0, k1 = ev["kL"] + 1, ev["kI"]
    V = np.concatenate([[L["V"]], path.V[k0:k1 + 1], [I["V"]]])
    p = np.concatenate([[L["p"]], path.p[k0:k1 + 1], [I["p"]]])
    if rule == "trapezoid":
        return -float(np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(V))), L["E"] - I["E"]
    dV = np.concatenate([[L["dVds"]], path.dVds[k0:k1 + 1], [I["dVds"]]])
    dp = np.concatenate([[L["dpds"]], path.dpds[k0:k1 + 1], [I["dpds"]]])
    W = np.vstack([np.concatenate([L["q"], [L["p"]]]) / path.scale, path.curve.z[k0:k1 + 1] / path.scale,
                   np.concatenate([I["q"], [I["p"]]]) / path.scale])
    h = np.linalg.norm(np.diff(W, axis=0), axis=1)        # chord length in scaled variables
    xg, wg = np.polynomial.legendre.leggauss(4)
    tau, wt = 0.5 * (xg + 1.0), 0.5 * wg
    h00, h10, h01, h11 = 2 * tau**3 - 3 * tau**2 + 1, tau**3 - 2 * tau**2 + tau, -2 * tau**3 + 3 * tau**2, tau**3 - tau**2
    d00, d10, d01, d11 = 6 * tau**2 - 6 * tau, 3 * tau**2 - 4 * tau + 1, -6 * tau**2 + 6 * tau, 3 * tau**2 - 2 * tau
    area = 0.0
    for k in range(len(h)):
        pk = h00 * p[k] + h10 * h[k] * dp[k] + h01 * p[k + 1] + h11 * h[k] * dp[k + 1]
        dVt = d00 * V[k] + d10 * h[k] * dV[k] + d01 * V[k + 1] + d11 * h[k] * dV[k + 1]   # dV/dtau
        area -= float(np.sum(wt * pk * dVt))
    return area, L["E"] - I["E"]


def constrained_newton(s, q0, p0: float, V0: float, *, gtol: float, max_iter: int = 30, fixed_dofs=(),
                       fixed_values=()):
    """Newton's method on the stationary points of E on V(q) = V0 (Lagrange multiplier p).

    Solves [H(q, p), -b; -b^T, 0] [dq; dp] = -[grad E - p b; V0 - V]. Optional
    ``fixed_dofs`` are held at ``fixed_values`` (a prescribed pole displacement)
    with their reactions as further multipliers. Converges to the nearest
    stationary point (minimum or saddle), so it refines a transition state from
    a nearby guess. Returns (q, p, reactions, iterations, max |residual|).
    """
    q = np.asarray(q0, float).copy()
    p = float(p0)
    fd = np.asarray(fixed_dofs, int)
    m = fd.size
    if m:
        q[fd] = np.asarray(fixed_values, float)
    lam = np.zeros(m)
    C = sp.csc_matrix((np.ones(m), (fd, np.arange(m))), shape=(q.size, m)) if m else None
    res = np.inf
    for it in range(max_iter + 1):
        g = _np(s.grad_energy(q))
        b = _np(s.grad_volume(q))
        r1 = g - p * b - (C @ lam if m else 0.0)
        r2 = V0 - float(s.volume(q))
        res = max(float(np.max(np.abs(r1))), abs(r2) * np.max(np.abs(b)) * abs(p0 if p0 else 1.0))
        if np.max(np.abs(r1)) <= gtol and abs(r2) <= 1e-12 * max(1.0, abs(V0)):
            return q, p, lam, it, float(np.max(np.abs(r1)))
        if it == max_iter:
            break
        H = s.hessian(q, p)
        blocks = [[H, sp.csc_matrix(-b[:, None])] + ([-C] if m else []),
                  [sp.csc_matrix(-b[None, :]), None] + ([None] if m else [])]
        if m:
            blocks.append([-C.T, None, None])
        K = sp.bmat(blocks, format="csc")
        rhs = -np.concatenate([r1, [r2], np.zeros(m)])
        d = splu(K).solve(rhs)
        # step halving: the new state must be admissible and must not raise the residual by more than 10x
        r_now = float(np.linalg.norm(np.concatenate([r1, [r2 * np.max(np.abs(b))]])))
        step = 1.0
        for _ in range(30):
            qn = q + step * d[: q.size]
            if np.isfinite(float(s.energy(qn))):
                pn = p + step * d[q.size]
                lamn = lam + step * d[q.size + 1:] if m else lam
                bn = _np(s.grad_volume(qn))
                rn = _np(s.grad_energy(qn)) - pn * bn - (C @ lamn if m else 0.0)
                rr = float(np.linalg.norm(np.concatenate([rn, [(V0 - float(s.volume(qn))) * np.max(np.abs(bn))]])))
                if rr <= 10.0 * r_now:
                    break
            step *= 0.5
        else:
            raise RuntimeError("constrained Newton: no admissible step along the Newton direction")
        q, p, lam = qn, pn, lamn
    raise RuntimeError(f"constrained Newton did not converge: max residual {res:.3g} after {max_iter} iterations")


class _Probe:
    """Equilibria at fixed volume with a force f on one dof: z = (q, p, f)."""

    def __init__(self, s, V0, dof):
        self.s, self.V0, self.dof = s, V0, dof
        self.n_grad = 0
        self.n_hess = 0

    def residual(self, z):
        n = self.s.n_free
        q, p, f = z[:n], z[n], z[n + 1]
        self.n_grad += 1
        if not np.isfinite(float(self.s.energy(q))):
            return np.full(n + 1, np.nan)
        r = _np(self.s.grad_energy(q)) - p * _np(self.s.grad_volume(q))
        r[self.dof] -= f
        return np.concatenate([r, [float(self.s.volume(q)) - self.V0]])

    def jacobian(self, z):
        n = self.s.n_free
        q, p = z[:n], z[n]
        self.n_hess += 1
        H = self.s.hessian(q, p)
        b = _np(self.s.grad_volume(q))
        c = sp.csc_matrix(([-1.0], ([self.dof], [0])), shape=(n, 1))
        top = sp.hstack([H, sp.csc_matrix(-b[:, None]), c])
        bot = sp.hstack([sp.csc_matrix(b[None, :]), sp.csc_matrix((1, 2))])
        return sp.vstack([top, bot]).tocsr()


def probe_path(s, q0, p0: float, V0: float, dof: int, direction: float, *, f_ref: float, p_ref: float,
               v_ref: float, ds: float = 0.005, ds_max: float = 0.02, max_steps: int = 2000, stop=None):
    """Equilibria at fixed volume V0 under a force f on displacement ``dof`` (a probe at the pole), from the
    stationary point (q0, p0) at f = 0, moving the dof in the sign of ``direction``.

    Along the curve the dof is the prescribed displacement and f its reaction;
    E(q) against the dof is the energy at fixed volume with that displacement
    held, and the zeros of f are the stationary points at fixed volume.
    ``stop(q, p, f)`` ends the curve. Returns (curve, counts).
    """
    n = s.n_free
    pr = _Probe(s, V0, dof)
    L = v_ref ** (1.0 / 3.0)
    scale = np.concatenate([np.full(n, L * np.sqrt(n)), [p_ref, f_ref]])
    z0 = np.concatenate([np.asarray(q0, float), [p0, 0.0]])
    d = np.zeros(n + 2)
    d[dof] = direction
    tol = residual_tolerance(s, p_ref)
    stop_fn = None if stop is None else (lambda z, t: stop(z[:n], z[n], z[n + 1]))
    curve = follow_sparse(pr.residual, pr.jacobian, z0, d, scale=scale, ds=ds, ds_max=ds_max, max_steps=max_steps,
                          tol=tol, stop=stop_fn)
    return curve, dict(n_grad=pr.n_grad, n_hess=pr.n_hess)
