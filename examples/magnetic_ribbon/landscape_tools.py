"""Following stable states and transition states of the ribbon as the field rotates.

- ``follow_minimum``: a stable state followed in field angle phi at fixed strength b (Newton
  from the previous solution). Where the state disappears (a fold: its lowest stiffness
  eigenvalue goes to zero and it merges with a transition state), the fold angle is located
  by bisection and the state the ribbon falls to is found by sliding downhill from the last
  solution at the next angle.
- ``follow_saddle``: a transition state followed in phi by plain Newton steps, with its index
  checked at every angle, until it merges with a minimum (barrier to zero) or Newton fails.
- ``slide``: the downhill path from a point (implicit gradient flow with the exact Hessian:
  each step solves (H + s I) p = -g with s set so that the step has a given length, which
  keeps the path on the slow modes of this stiff structure); used to trace a minimum-energy
  path from a transition state and to find where a vanishing state falls.
- ``shape_ok``: rejects shapes in which the ribbon passes through itself or the wall, which the
  model (like the authors' input) does not prevent.
"""
from __future__ import annotations

import numpy as np

from solvers import lu_inertia


def shape_ok(r, X, min_arc=15):
    """True unless the ribbon passes through itself or a pad. Itself: two points of its mid-line that are more than
    ``min_arc`` x-planes apart along the ribbon (about 4.5 code units of arc) come closer than the
    sum of their half-thicknesses (0.9 in the segments, 0.45 in the creases). This also catches
    flat folds, where parts of the ribbon lie on top of each other."""
    from scipy.spatial import cKDTree
    mid = r.midline(X)
    if not hasattr(r, "_half_thickness"):
        planes = np.unique(np.round(r.X[:, 0], 6))
        ht = []
        for xp in planes:
            zr = r.X[np.isclose(r.X[:, 0], xp), 2]
            ht.append(0.5 * (zr.max() - zr.min()))
        r._half_thickness = np.array(ht)
    h = r._half_thickness
    tree = cKDTree(mid)
    for i, j in tree.query_pairs(2.0 * h.max()):
        if abs(i - j) > min_arc and np.linalg.norm(mid[i] - mid[j]) < 0.9 * (h[i] + h[j]):
            return False
    # nor through the pads (bodies in reality; only their planes next to the ribbon are in the model)
    free = ~r.fixed
    xl, xr = r.base[r.fixed, 0].min(), r.base[r.fixed, 0].max()
    ztop = r.X[:, 2].max()
    inside = free & (X[:, 2] < ztop) & ((X[:, 0] < xl - 1e-9) | (X[:, 0] > xr + 1e-9))
    return not bool(inside.any())


def state_of(r, u):
    X = r.full(u)
    d = r.describe(X)
    if not shape_ok(r, X):
        d["state"] = "overlap"
    return d


def slide(N, u0, args, ds=0.3, gtol=1e-6, max_steps=400, record_every=1):
    """Downhill path from ``u0``: implicit gradient-flow steps of length about ``ds`` (inf-norm),
    then Newton to the minimum once the Hessian is positive definite and the step is short.
    Returns (points, energies, end result info)."""
    u = np.asarray(u0, float)
    pts, Es = [u.copy()], [float(N.E(u, *args))]
    nG = nH = 0
    s_prev = None
    for k in range(max_steps):
        g = np.asarray(N.G(u, *args))
        nG += 1
        gmax = float(np.abs(g).max())
        if gmax <= gtol:
            break
        H = N.hessian(u, args)
        nH += 1
        scale = float(abs(H).sum(axis=1).max())
        lu, neg = lu_inertia(H)
        p = None
        if neg == 0:
            p = -lu.solve(g)
            if np.abs(p).max() > ds:
                p = None
        if p is None:
            # implicit gradient-flow step (H + s I) p = -g, with the shift s chosen (bisection in log s,
            # from the previous step's value) so that the step length |p|_inf is between ds/2 and ds; a
            # shift chosen only to keep the step below ds can give steps far shorter than ds and a slide
            # that crawls
            s = s_prev if s_prev else max(gmax / ds, 1e-9 * scale)
            s_lo, s_hi, best = 0.0, None, None
            for _ in range(40):
                lu_s, neg_s = lu_inertia(H, s)
                q = -lu_s.solve(g) if neg_s == 0 else None
                qm = float(np.abs(q).max()) if q is not None else np.inf
                if qm <= ds:
                    best = (s, q)
                    if qm >= 0.5 * ds:
                        break
                    s_hi = s                                         # step too short: shift too large
                else:
                    s_lo = s                                         # indefinite or step too long
                s = np.sqrt(s_lo * s_hi) if (s_lo > 0 and s_hi is not None) else (s * 4.0 if s_hi is None else s / 4.0)
            if best is None:                                         # (not met in practice)
                best = (None, -g * (ds / gmax))
            s_prev, p = best
        E0 = Es[-1]
        alpha = 1.0
        for _ in range(30):
            un = u + alpha * p
            En = float(N.E(un, *args))
            if np.isfinite(En) and En <= E0 + 1e-4 * alpha * float(g @ p):
                break
            alpha *= 0.5
        if np.abs(alpha * p).max() < 1e-7 and abs(En - E0) <= 1e-12 * abs(E0) and gmax < 0.05:
            u = un
            break                       # stalled on a kink of the energy (see solvers.newton_minimize)
        u = un
        if k % record_every == 0:
            pts.append(u.copy())
            Es.append(En)
    pts.append(u.copy())
    Es.append(float(N.E(u, *args)))
    return np.array(pts), np.array(Es), dict(grad_max=gmax, n_grad=nG, n_hess=nH, steps=k + 1)


def lowest_eig(N, u, args):
    idx, w, V = N.index(u, args, k=2)
    return idx, w, V


def _field_and_derivative(b, phi_deg, kind):
    """The field vector h(b, phi) and its derivative with respect to phi (per degree) or to b."""
    ph = np.deg2rad(phi_deg)
    h = np.array([b * np.cos(ph), 0.0, b * np.sin(ph)])
    if kind == "phi":
        dh = np.deg2rad(1.0) * np.array([-b * np.sin(ph), 0.0, b * np.cos(ph)])
    else:
        dh = np.array([np.cos(ph), 0.0, np.sin(ph)])
    return h, dh


def continuation(r, N, u0, c, kind, fixed, targets, gtol=1e-6, p_tol=None, max_dp=None, eig=True, log=None,
                 max_move=1.5, drop_tol=1.0):
    """Natural-parameter continuation of a branch of minima with a tangent predictor.

    ``kind`` = "phi" (field angle in degrees, at strength ``fixed``) or "b" (strength, at angle
    ``fixed``). From the minimum ``u0`` at ``targets[0]`` - 0 (the current parameter is taken as the
    first target), the branch is carried to each value of ``targets`` in turn. Each step predicts
    the new minimum from the sensitivity du/dp = -H^-1 dg/dp (exact: the gradient is linear in the
    field), with the step limited so that the predicted move is at most ``max_move`` code units, and
    corrects it with Newton; the step is accepted if Newton converges, the correction is at most
    0.1 + 0.2 x the predicted move (absolute: neighbouring branches are a few code units apart), and
    the Hessian there has no negative eigenvalue. Otherwise the step is halved; when it falls below
    ``p_tol``, the ribbon slides downhill just past that point: if its energy drops by more than
    ``drop_tol`` the branch has ended (a fold, where the state disappears); if not, it is still on its
    branch (the adhesion wall's force is discontinuous at its cutoff, which can stall Newton) and the
    continuation goes on. Then the ribbon slides downhill from the last solution, just past the fold, into the
    state it falls into. Returns dict(rows, fold, u_end) as ``follow_minimum``.
    """
    if p_tol is None:
        p_tol = 0.05 if kind == "phi" else 2e-5
    if max_dp is None:
        max_dp = 6.0 if kind == "phi" else 0.001
    targets = list(targets)
    p = float(targets[0])
    u = np.asarray(u0, float)

    def args_of(pv):
        b, ph = (fixed, pv) if kind == "phi" else (pv, fixed)
        h, dh = _field_and_derivative(b, ph, kind)
        return (jnp_array(h), c), jnp_array(dh)

    def hess_lu(uu, pv):
        a, _ = args_of(pv)
        H = N.hessian(uu, a)
        return lu_inertia(H)

    r0 = N.newton_minimize(u, args_of(p)[0], gtol=gtol, max_steps=40, max_step=0.1)
    if r0.converged:                     # start from the minimum itself (u0 may be the end of a slide)
        u = r0.x
    lu, neg = hess_lu(u, p)
    rows, fold, kinks = [], None, []
    look0 = state_of(r, u)["state"]
    for tgt in targets[1:]:
        while abs(tgt - p) > 1e-12:
            dp = float(np.clip(tgt - p, -max_dp, max_dp))
            accepted = False
            a, dh = args_of(p)
            dgdp = np.asarray(N.G(u, a[0] + dh, c)) - np.asarray(N.G(u, *a))
            tangent = -lu.solve(dgdp)
            # keep the predicted move small (soft states move far for a small change of the field)
            tmax = float(np.abs(tangent).max())
            if tmax * abs(dp) > max_move:
                # but never below p_tol (or the rest of the way to the target): a step that is not
                # even tried would end in a slide, and the continuation would crawl or, close to a
                # target, step back and forth across it without end
                dp = np.sign(dp) * max(max_move / tmax, min(p_tol, abs(tgt - p)))
            tried = False
            while not tried or abs(dp) >= p_tol:
                tried = True
                u_pred = u + tangent * dp
                a_new, _ = args_of(p + dp)
                res = N.newton_minimize(u_pred, a_new, gtol=gtol, max_steps=40, max_step=0.1)
                move = float(np.abs(u_pred - u).max())
                # the corrected point must stay near the prediction in absolute terms: neighbouring
                # branches are a few code units apart, so a relative tolerance could hop between them
                small = np.abs(res.x - u_pred).max() <= 0.1 + 0.2 * move
                if res.converged and small:
                    lu_n, neg_n = hess_lu(res.x, p + dp)
                    if neg_n == 0:
                        u, p, lu = res.x, p + dp, lu_n
                        accepted = True
                        break
                dp *= 0.5
            if not accepted:
                # the step has shrunk below p_tol: slide downhill just past this point. A smooth branch
                # moves by O(dp^2) here, so if the energy hardly drops (below drop_tol) the ribbon stayed on
                # its branch (the wall's force is discontinuous at its cutoff, which can stall Newton):
                # go on from the slid point. Otherwise the branch has ended (a fold).
                p_gone = p + 2.0 * dp
                a_g, _ = args_of(p_gone)
                pts, Es, info = slide(N, u, a_g, ds=0.2, gtol=gtol)
                # finish the descent with Newton (the slide can stop early where the landscape is flat)
                fin = N.newton_minimize(pts[-1], a_g, gtol=gtol, max_steps=80, max_step=0.1)
                e_end = min(fin.energy, float(Es[-1]))
                u_end = fin.x if fin.energy <= Es[-1] else pts[-1]
                if Es[0] - e_end < drop_tol:
                    u, p = u_end, p_gone
                    kinks.append(float(p))
                    lu, _ = hess_lu(u, p)
                    continue
                pts = np.concatenate([pts, u_end[None]])
                Es = np.concatenate([Es, [e_end]])
                dn = state_of(r, u_end)
                lam = np.nan
                if eig:
                    a_p, _ = args_of(p)
                    _, w, _ = lowest_eig(N, u, a_p)
                    lam = float(w[0])
                fold = dict(phi_exists=p, phi_gone=p_gone, lowest_eig_at_last=lam,
                            look_at_last=state_of(r, u)["state"], falls_to=dn["state"], u_last=u,
                            u_after=pts[-1], energy_drop=float(Es[0] - Es[-1]), path_energies=Es)
                if log:
                    log(f"    branch from {look0} ends between {p:.4g} and {p_gone:.4g} ({kind}); looks "
                        f"{fold['look_at_last']} there, lowest eigenvalue {lam:.3g}; falls to {dn['state']} "
                        f"(energy drop {Es[0] - Es[-1]:.4g})")
                return dict(rows=rows, fold=fold, u_end=u, kinks=kinks)
        a, _ = args_of(p)
        d = state_of(r, u)
        lam = np.nan
        if eig:
            _, w, _ = lowest_eig(N, u, a)
            lam = float(w[0])
        rows.append(dict(phi=float(p), energy=float(N.E(u, *a)), label=d["state"], lowest_eig=lam,
                         peak_x_mm=d["peak_x_mm"], peak_height_mm=d["peak_height_mm"],
                         heights=[d[k]["height_mm"] for k in ("left", "centre", "right")]))
    return dict(rows=rows, fold=fold, u_end=u, kinks=kinks)


def jnp_array(a):
    import jax.numpy as jnp
    return jnp.asarray(a)


def follow_minimum(r, N, u0, c, b, phis, gtol=1e-6, bisect_tol=0.05, log=None, eig=True, phi_start=None):
    """Follow the stable state (a branch of minima) at ``u0``, a minimum at angle ``phi_start``
    (default: one step before ``phis[0]``), through the field angles ``phis`` (deg) at strength ``b``.
    Continuation with a tangent predictor (``continuation``); a fold is where the step falls below
    ``bisect_tol`` degrees."""
    phis = list(phis)
    if phi_start is None:
        if len(phis) < 2:
            raise ValueError("give phi_start or at least two angles")
        phi_start = phis[0] - (phis[1] - phis[0])
    return continuation(r, N, u0, c, "phi", b, [phi_start] + phis, gtol=gtol, p_tol=bisect_tol, eig=eig, log=log)


def follow_saddle(r, N, u0, c, b, phis, gtol=1e-6, log=None):
    """Follow the index-1 saddle at ``u0`` through ``phis`` (deg) by Newton steps; stops when Newton
    fails or the index is no longer 1."""
    u = np.asarray(u0, float)
    rows = []
    for phi in phis:
        args = (r.field(b, phi), c)
        res = N.newton_stationary(u, args, gtol=gtol, max_step=0.2)
        if not res.converged:
            if log:
                log(f"    saddle: Newton failed at {phi:.2f} deg")
            break
        idx, w, V = N.index(res.x, args, k=2)
        if idx != 1:
            if log:
                log(f"    saddle: index {idx} at {phi:.2f} deg")
            rows.append(dict(phi=float(phi), energy=res.energy, index=int(idx), eigs=[float(v) for v in w]))
            break
        u = res.x
        rows.append(dict(phi=float(phi), energy=res.energy, index=int(idx), eigs=[float(v) for v in w], u=u))
    return rows


def follow_path(r, N, u0, c, b, phis, log=None, eig=False, phi_start=None):
    """Follow the current stable state (a minimum at ``phi_start``, default one step before ``phis[0]``)
    through the angles ``phis``; at each fold switch to the state it falls into and go on. Returns the
    events (fold bracket, from, to) and the end solution."""
    u = np.asarray(u0, float)
    phis = list(phis)
    events, rows = [], []
    identity = state_of(r, u)["state"]          # the state the ribbon is in when the branch is entered
    phi_now = phi_start
    while phis:
        f = follow_minimum(r, N, u, c, b, phis, log=log, eig=eig, phi_start=phi_now)
        rows += f["rows"]
        fo = f["fold"]
        if fo is None:
            u = f["u_end"]
            break
        events.append(dict(phi_exists=fo["phi_exists"], phi_gone=fo["phi_gone"], from_state=identity,
                           look_before=fo["look_at_last"], to_state=fo["falls_to"], energy_drop=fo["energy_drop"]))
        identity = fo["falls_to"]
        # continue from the new state at the angle where the old one was gone
        g = fo["phi_gone"]
        u = fo["u_after"]
        direction = np.sign(phis[-1] - phis[0]) if len(phis) > 1 else np.sign(phis[0] - g)
        phis = [p for p in phis if (p - g) * direction > 1e-9]
        res = N.newton_minimize(u, (r.field(b, g), c), gtol=1e-6, max_step=0.1)
        u = res.x
        phi_now = g
    return events, rows, u


def qs_protocol(r, N, u_start, case, b, step=3.0, log=None):
    """The authors' field protocol done quasi-statically: ramp at the start angle, then two rotations
    of 180 deg (clockwise from 180 deg for the left, right and flat patterns; counterclockwise from
    2 deg for the centre pattern). Returns the events and the state at the end of each stage."""
    from states import ramp
    c = r.coeff[case]
    p0, sgn = (180.0, -1.0) if case in ("left", "right", "flat") else (2.0, 1.0)
    bs = np.round(np.linspace(0, b, 21)[1:], 9)
    u, ev_ramp, _ = ramp(r, N, np.asarray(u_start), case, p0, bs, log=lambda *a: None)
    out = dict(case=case, b=b, ramp_events=ev_ramp, stage_states={"ramp": state_of(r, u)["state"]})
    if log:
        log(f"  {case}: after the ramp at {p0} deg: {out['stage_states']['ramp']} {ev_ramp}")
    phis1 = p0 + sgn * np.arange(step, 180.0 + 1e-9, step)
    ev1, rows1, u = follow_path(r, N, u, c, b, phis1, log=log, phi_start=p0)
    out["stage_states"]["rotate1"] = state_of(r, u)["state"]
    phis2 = p0 + sgn * (180.0 + np.arange(step, 180.0 + 1e-9, step))
    ev2, rows2, u = follow_path(r, N, u, c, b, phis2, log=log, phi_start=p0 + sgn * 180.0)
    out["stage_states"]["rotate2"] = state_of(r, u)["state"]
    for e in ev1:
        e["stage"] = "rotate1"
    for e in ev2:
        e["stage"] = "rotate2"
    out["events"] = ev1 + ev2
    out["rows"] = rows1 + rows2
    return out
