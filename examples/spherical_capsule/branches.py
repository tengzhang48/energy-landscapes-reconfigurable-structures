"""Branches 1, 2 and 3 of the capsule without contact: found from random starts at fixed volume, followed by arc
length, with their events (critical volume V_c, turning point, self-intersection, meeting with the sphere) and the
stability indices along them.

Branch 2 (one dimple) is followed in the full model. Branch 3 (two dimples) is a saddle at fixed volume in the
full model, so it is found and followed among top-down symmetric shapes (``capsule.Restricted`` with the mirror
basis); its stationary points are stationary points of the full model, and its indices are computed in the full
model.
"""
from __future__ import annotations

import time

import numpy as np

from capsule import (Counter, Restricted, asphericity, describe, follow_branch, indices, inverted_regions, mirror_basis,
                     mirror_asymmetry,
                     p_cb, random_smooth_start, random_start, scaled_rest, self_intersects, sphere_at_volume, stationary_at_volume)
from reconfig.models.axisym_shell import AxisymShell
from reconfig.volume_control import PressureVolumePath, constrained_newton, locate


END_ASYM = 5e-3          # largest asymmetry at the last asymmetric point of a branch that meets the sphere


def _tol(N, EB=1e-3):
    return 1e-9 * max(1.0, (N / 200.0) ** 2) * max(1.0, EB / 1e-3)


def random_search(s, v, seeds=range(6), amplitudes=(1e-4, 1e-3), smooth_amplitudes=(0.01, 0.05, 0.15), sub=None):
    """Constrained minimisation at V = v V0 from the sphere plus random perturbations; returns the list of runs
    (energy, pressure, index on the constraint, label, cost). ``sub``: a Restricted object (symmetric search)."""
    V = v * s.V0
    try:
        qs, ps = sphere_at_volume(s, V)
        start = "discrete sphere"
    except RuntimeError:
        # past an even-mode fold of the discrete branch 1 (SETUP.md): the scaled rest polygon at this volume
        qs = scaled_rest(s, v ** (1.0 / 3.0))
        start = "scaled rest polygon"
    runs = []
    target = s if sub is None else sub
    for kind, amps in (("nodal", amplitudes), ("smooth", smooth_amplitudes)):
        for a in amps:
            for seed in seeds:
                q0 = random_start(s, qs, a, seed) if kind == "nodal" else random_smooth_start(s, qs, a, seed)
                y0 = q0 if sub is None else sub.y(sub.B @ (sub.B.T @ q0))
                cnt = Counter()
                t0 = time.time()
                res = stationary_at_volume(target, y0, V, mode="min", gtol=_tol(s.N, s.EB), max_iter=400, cnt=cnt)
                q = res["q"] if sub is None else sub.q(res["q"])
                ip, iv, _ = indices(s, q, res["p"])
                runs.append(dict(start=start, kind=kind, amplitude=a, seed=seed, converged=res["converged"], E=res["E"], p=res["p"],
                                 index_sub=res["index_v"], index_v=iv, index_p=ip, label=describe(s, q),
                                 n_grad=cnt.n_grad, n_hess=cnt.n_hess, seconds=time.time() - t0, q=q))
    return runs


def distinct_states(runs, rel=1e-6):
    """Distinct converged end states (by energy), with how many runs reached each."""
    out = []
    for r in runs:
        if not r["converged"]:
            continue
        for d in out:
            if abs(d["E"] - r["E"]) <= rel * abs(d["E"]):
                d["count"] += 1
                break
        else:
            out.append(dict(E=r["E"], p=r["p"], index_v=r["index_v"], index_p=r["index_p"], label=r["label"], count=1,
                            q=r["q"]))
    return out


def _follow(target, q0, p0, d, EB, stop, ds=0.01, ds_max=0.04, max_steps=3000):
    return follow_branch(target, q0, p0, d, p_ref=abs(p_cb(EB)), ds=ds, ds_max=ds_max, stop=stop, max_steps=max_steps)


def _concat(a: PressureVolumePath, b: PressureVolumePath, s_full=None, sub=None):
    """Branch from the end of a (reversed) through the start to the end of b, as arrays of full states."""
    def full(Q):
        return Q if sub is None else np.array([sub.q(y) for y in Q])
    q = np.concatenate([full(a.q)[::-1], full(b.q)[1:]])
    p = np.concatenate([a.p[::-1], b.p[1:]])
    V = np.concatenate([a.V[::-1], b.V[1:]])
    E = np.concatenate([a.E[::-1], b.E[1:]])
    return dict(q=q, p=p, V=V, E=E)


def follow_dimpled(s, EB, q_start, p_start, sub=None, fine_ds=0.002):
    """Follow a dimpled branch both ways from a stationary point.

    Towards smaller volume: until the surface intersects itself or the volume passes a minimum (the branch turns
    back); the last stretch again with small steps, and the volume where self-intersection starts refined by
    bisection (Newton at fixed volume between the last clear state and the first crossing one). Towards larger
    volume: through the turning point until the shape is top-down symmetric again (it has met the sphere, for an
    asymmetric branch), the asphericity is below 3e-3, or p < 1.25 p_cb. Returns dict(down, fine, up, ...)."""
    target = s if sub is None else sub
    y0 = q_start if sub is None else sub.y(q_start)
    full = (lambda y: y) if sub is None else sub.q
    # the start must lie on the curve to the tolerance of the branch following, 1e-9 (N/200)^2; a state from the
    # random search is converged only to _tol(N, EB), which is looser for E_B~ > 0.001. Polish it by Newton's method
    # at its volume only where it misses that tolerance (states that meet it are not touched).
    from reconfig.volume_control import _PV, constrained_newton
    tol_f = 1e-9 * max(1.0, (s.N / 200.0) ** 2)
    if np.max(np.abs(_PV(target).residual(np.concatenate([np.asarray(y0, float), [p_start]])))) > tol_f:
        y0, p_start, *_ = constrained_newton(target, y0, p_start, float(target.volume(y0)), gtol=0.5 * tol_f,
                                             max_iter=20)
    b = np.asarray(target.grad_volume(y0))
    asym0 = mirror_asymmetry(s, full(y0))

    def stop_down(y, p, V, dV):
        return V < 0.02 * s.V0 or self_intersects(s, full(y)) or dV > 0

    V_start = float(s.volume(full(y0)))

    def stop_up(y, p, V, dV):
        qq = full(y)
        return (asphericity(s, qq) < 3e-3 or p < 1.25 * p_cb(EB) or V < V_start
                or (asym0 > 1e-3 and mirror_asymmetry(s, qq) < 1e-7))

    down = _follow(target, y0, p_start, -b, EB, stop_down)
    k = len(down.q) - 1
    while k > 0 and self_intersects(s, full(down.q[k])):
        k -= 1
    k = max(0, k - 1)                        # restart one point earlier (a volume minimum is then resolved too)
    t = down.curve.t[k]
    fine = _follow(target, down.q[k], down.p[k], t[:-1], EB, stop_down, ds=fine_ds, ds_max=fine_ds, max_steps=4000)
    fine_dir = dict(direction_p=t[-1])
    up = _follow(target, y0, p_start, b, EB, stop_up)
    n_grad = down.n_grad + fine.n_grad + up.n_grad
    bif = None
    bif_rejected = None
    up_raw = up
    if asym0 > 1e-3 and len(up.q) > 4 and mirror_asymmetry(s, full(up.q[-1])) < 1e-7:
        # the branch reached the sphere: follow the last stretch again with small steps, then extrapolate the
        # square of the asymmetry, linear in p and in V near a pitchfork, to zero
        k0 = len(up.q) - 3
        t = up.curve.t[k0]
        end = _follow(target, up.q[k0], up.p[k0], t[:-1], EB, stop_up, ds=1e-3, ds_max=1e-3, max_steps=400)
        n_grad += end.n_grad
        A = np.array([mirror_asymmetry(s, full(y)) for y in end.q])
        keep = A > 1e-6
        # the extrapolation is a meeting with the sphere only if the asymmetry falls to zero continuously (at the
        # last asymmetric point it is at most END_ASYM, five steps of the refined path) and the symmetric shape
        # reached is the sphere (asphericity below 3e-3, the sphere rule of stop_up); otherwise the path has jumped
        # to another, top-down symmetric branch and where branch 2 meets the sphere is not determined
        sym_asph = float(asphericity(s, full(end.q[-1])))
        if keep.sum() >= 3:
            idx = np.nonzero(keep)[0][-3:]
            cp = np.polyfit(A[idx] ** 2, end.p[idx], 1)
            cv = np.polyfit(A[idx] ** 2, end.V[idx], 1)
            cand = dict(p=float(cp[1]), p_over_pcb=float(cp[1] / p_cb(EB)), v=float(cv[1] / s.V0),
                        last_asymmetry=float(A[idx[-1]]), symmetric_end_asphericity=sym_asph)
            if cand["last_asymmetry"] <= END_ASYM and sym_asph < 3e-3:
                bif = cand
            else:
                bif_rejected = cand
        up_raw = up
        up = _merge_end(up, k0, end, keep)

    j = len(fine.q) - 1
    v_si, v_min = None, None
    if self_intersects(s, full(fine.q[j])) and j > 0:
        # bisection on the volume between the last clear state and the first crossing state
        qa, qb = full(fine.q[j - 1]), full(fine.q[j])
        pa, pb = fine.p[j - 1], fine.p[j]
        Va, Vb = fine.V[j - 1], fine.V[j]
        for _ in range(30):
            Vm = 0.5 * (Va + Vb)
            t_ = (Vm - Va) / (Vb - Va)
            qm, pm, *_ = constrained_newton(s, (1 - t_) * qa + t_ * qb, (1 - t_) * pa + t_ * pb, Vm,
                                            gtol=1e-9 * max(1.0, (s.N / 200) ** 2) * max(1.0, s.EB / 1e-3), max_iter=40)
            if self_intersects(s, qm):
                Vb, qb, pb = Vm, qm, pm
            else:
                Va, qa, pa = Vm, qm, pm
            if abs(Va - Vb) < 1e-6 * s.V0:
                break
        v_si = dict(V_last_clear=float(Va / s.V0), V_first_crossing=float(Vb / s.V0), q_contact=qb, p=float(pb))
    elif j > 1 and fine.dVds[j] > 0:
        v_min = dict(v=float(np.min(fine.V) / s.V0), p_over_pcb=float(fine.p[int(np.argmin(fine.V))] / p_cb(EB)))
    return dict(down=down, fine=fine, up=up, up_raw=up_raw, n_grad=n_grad, self_intersection=v_si,
                volume_minimum=v_min, k_clear=k, bifurcation=bif,
                bifurcation_rejected=bif_rejected)


class _Path:
    """Minimal path container (q, p, V, E, dVds, curve.t) for merged pieces."""

    def __init__(self, q, p, V, E, dVds, t, message):
        self.q, self.p, self.V, self.E, self.dVds = q, p, V, E, dVds
        self.curve = type("C", (), dict(t=t, message=message))()


def _merge_end(up, k0, end, keep):
    n = int(np.nonzero(keep)[0][-1]) + 1 if keep.any() else 1
    return _Path(np.concatenate([up.q[:k0], end.q[:n]]), np.concatenate([up.p[:k0], end.p[:n]]),
                 np.concatenate([up.V[:k0], end.V[:n]]), np.concatenate([up.E[:k0], end.E[:n]]),
                 np.concatenate([up.dVds[:k0], end.dVds[:n]]), np.concatenate([up.curve.t[:k0], end.curve.t[:n]]),
                 up.curve.message + "; last stretch refined")


def branch_arrays(s, res, sub=None):
    """One array set from the small-volume end (the last state without self-intersection, or the volume minimum),
    through the start state, to the end near the sphere."""
    down, fine, up = res["down"], res["fine"], res["up"]
    k = res["k_clear"]
    full = (lambda Q: np.asarray(Q)) if sub is None else (lambda Q: np.array([sub.q(y) for y in Q]))
    nf = len(fine.q)
    if nf and self_intersects(s, full(fine.q[-1:])[0]):
        nf -= 1
    nu = len(up.q)
    Qu = full(up.q)
    if mirror_asymmetry(s, Qu[0]) > 1e-3:
        # an asymmetric branch: drop the trailing points that are top-down symmetric (on the sphere branch)
        while nu > 1 and mirror_asymmetry(s, Qu[nu - 1]) < 1e-7:
            nu -= 1
    parts_q = [full(fine.q[:nf])[::-1], full(down.q[:k + 1])[::-1][1:], Qu[1:nu]]
    parts = {f: [getattr(fine, f)[:nf][::-1], getattr(down, f)[:k + 1][::-1][1:], getattr(up, f)[1:nu]]
             for f in ("p", "V", "E")}
    return dict(q=np.concatenate(parts_q), **{f: np.concatenate(v) for f, v in parts.items()})


def add_indices(s, br):
    ip, iv = [], []
    for q, p in zip(br["q"], br["p"]):
        try:
            a, b, _ = indices(s, q, p)
        except RuntimeError:
            a, b = -1, -1
        ip.append(a)
        iv.append(b)
    br["index_p"], br["index_v"] = np.array(ip), np.array(iv)
    return br


def segments(br, s):
    """Stretches of constant (index under pressure control, index under volume control) along a branch."""
    seg = []
    for k in range(len(br["p"])):
        key = (int(br["index_p"][k]), int(br["index_v"][k]))
        if not seg or tuple(seg[-1]["index"]) != key:
            seg.append(dict(index=list(key), v0=float(br["V"][k] / s.V0), v1=float(br["V"][k] / s.V0),
                            p0=float(br["p"][k]), p1=float(br["p"][k]), k0=k, k1=k))
        else:
            seg[-1].update(v1=float(br["V"][k] / s.V0), p1=float(br["p"][k]), k1=k)
    return seg


def sphere_instability(s, EB, lo=1.12, hi=0.9, count=2, ds_max=0.004):
    """Where the discrete spherical branch first loses stability under pressure control: the branch is followed by
    arc length from the rest state (it may fold where an even mode meets the O(h^2) non-uniformity of the discrete
    sphere), and the pressures where the number of negative eigenvalues of the Hessian of E - p V reaches 1, 2, ...
    are located on it (Illinois rule on the c-th eigenvalue), with the Legendre degree of the critical mode and the
    folds of the followed path. lo, hi: the pressure window in units of p_cb."""
    from reconfig.jax.hessian import count_below
    from scipy.sparse.linalg import eigsh
    from capsule import legendre_content
    pc = p_cb(EB)
    path = follow_branch(s, np.zeros(s.n_free), 0.0, np.zeros(s.n_free), direction_p=-1.0, p_ref=abs(lo * pc),
                         ds=0.002, ds_max=ds_max, max_steps=4000,
                         stop=lambda q, p, V, dV: p < lo * pc or asphericity(s, q) > 0.1)
    ns = []
    for q, p in zip(path.q, path.p):
        try:
            ns.append(count_below(s.hessian(q, p).tocsc()))
        except RuntimeError:
            ns.append(int(np.sum(np.linalg.eigvalsh(s.hessian(q, p).toarray()) < 0)))

    def nth_eig(c):
        def f(q, p, V, dV, dp):
            w = eigsh(s.hessian(q, p).tocsc(), k=c + 3, sigma=-1e-3, which="LM")[0]
            return float(np.sort(w)[c - 1])
        return f

    folds = [float(path.p[k] / pc) for k in range(1, len(path.p) - 1)
             if (path.p[k] - path.p[k - 1]) * (path.p[k + 1] - path.p[k]) < 0]
    out = []
    for c in range(1, count + 1):
        k = next((i for i in range(1, len(ns)) if ns[i] >= c > ns[i - 1]), None)
        if k is None:
            break
        pt = locate(s, path, k - 1, nth_eig(c))
        q, p = pt["q"], pt["p"]
        w, U = eigsh(s.hessian(q, p).tocsc(), k=c + 2, sigma=0.0, which="LM")
        j = int(np.argmin(np.abs(w)))
        content = legendre_content(s, q, U[:, j])
        content[1] = 0.0                    # the translation that keeps z_0 = 0 is part of every odd mode here
        content /= content.sum()
        out.append(dict(count=c, p=float(p), p_over_pcb=float(p / pc), v=float(s.volume(q)) / s.V0,
                        l=int(np.argmax(content)), l_weight=float(np.max(content)), q=q))
    return dict(crossings=out, folds_over_pcb=folds, path_points=len(path.p), n_grad=path.n_grad)
