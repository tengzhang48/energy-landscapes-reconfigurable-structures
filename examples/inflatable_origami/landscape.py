"""Part 2: the landscape of one closed origami unit.

- :func:`states`: the flat and expanded minima (Hessian index 0);
- :func:`volume_path`: the energy minimised at prescribed volume, swept from the flat state past the
  expanded state; the multiplier is the pressure, so this is the pressure-volume curve of an inflation
  under volume control (water from a syringe pump, SI p. 24);
- :func:`transition_state`: Newton refinement of the volume-path point where the pressure falls through
  zero; checked to have exactly one negative Hessian eigenvalue;
- :func:`minimum_energy_path`: downhill from the transition state on both sides;
- :func:`kappa_critical`: the bending stiffness at which the expanded minimum disappears;
- :func:`tilt`: pressure control, E - pV: deployment and folding pressures and the barriers under pressure;
- :func:`random_minima`: relaxations from randomly perturbed shapes, to look for other stable shapes.
"""
from __future__ import annotations

import time

import numpy as np

from reconfig import classify, refine_saddle

import solvers as S

EIG_TOL = 1e-12      # eigenvalues below this (in k_s ||AB||^2 units) count as zero


def states(unit, prm):
    """Flat and expanded minima: (x_flat, x_exp or None, info)."""
    L = unit.landscape(prm)
    xf = S.relax(L, unit.x_flat)
    info = dict(flat=dict(E=L.E(xf), V=unit.volume(xf)))
    pf = classify(L, xf, tol=EIG_TOL)
    info["flat"].update(kind=pf.kind, index=pf.index, lam1=float(pf.eigenvalues[0]))
    xe = None
    try:
        x = S.relax(L, unit.x_dep)
        pe = classify(L, x, tol=EIG_TOL)
        V = unit.volume(x)
        if pe.kind == "minimum" and V > 0.5 * unit.volume(unit.x_dep):
            xe = x
            info["expanded"] = dict(E=L.E(x), V=V, kind=pe.kind, index=pe.index, lam1=float(pe.eigenvalues[0]),
                                    terms=unit.terms(x, prm).tolist())
        else:
            info["expanded"] = dict(E=L.E(x), V=V, kind=pe.kind, note="relaxation from the compatible state "
                                    "ended near the flat state: no expanded minimum")
    except RuntimeError as e:
        info["expanded"] = dict(note=str(e))
    return xf, xe, info


def kinematic_state_at_volume(unit, V0):
    """The configuration unit.state(w) with volume V0 (w by bisection on [0, w_c]), a starting guess for the
    first volume step; for V0 above the compatible volume, the compatible state."""
    lo, hi = 0.0, unit.design.w_c
    if unit.volume(unit.state(hi)) <= V0:
        return unit.state(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if unit.volume(unit.state(mid)) < V0:
            lo = mid
        else:
            hi = mid
    return unit.state(0.5 * (lo + hi))


def volume_path(unit, prm, V_end_factor: float = 1.15, n: int = 116, x0=None):
    """Minimum energy at prescribed volume V from 0 to V_end_factor * V_c (natural continuation).

    Returns arrays V, E, p, constrained index, the configurations and whether each step converged.
    The first point (V = 0) is the flat state.
    """
    Vc = unit.volume(unit.x_dep)
    Vs = np.linspace(0.0, V_end_factor * Vc, n)
    x = unit.x_flat.copy() if x0 is None else np.asarray(x0, float)
    xprev = None
    E, P, IDX, X, OK = [unit.E(x, prm)], [0.0], [0], [x.copy()], [True]
    t0 = time.time()
    for V0 in Vs[1:]:
        guess = x if xprev is None else x + (x - xprev)
        if xprev is None and x0 is None:
            guess = kinematic_state_at_volume(unit, V0)     # the flat state is a poor start for Newton
        xn, p, ok = S.relax_at_volume(unit, prm, guess, V0)
        if not ok:
            for alt in (x, kinematic_state_at_volume(unit, V0)):
                xn2, p2, ok2 = S.relax_at_volume(unit, prm, alt, V0)
                if ok2:
                    xn, p, ok = xn2, p2, ok2
                    break
        idx, _ = S.constrained_index(unit, prm, xn, p)
        E.append(unit.E(xn, prm))
        P.append(p)
        IDX.append(idx)
        X.append(xn.copy())
        OK.append(bool(ok))
        xprev, x = x, xn
    return dict(V=Vs, E=np.array(E), p=np.array(P), cidx=np.array(IDX), X=np.array(X), ok=np.array(OK),
                V_c=Vc, seconds=time.time() - t0)


def zero_crossings(path):
    """Volumes where p changes sign: 'down' (p falls through zero) and 'up' (p rises through zero)."""
    V, p = path["V"], path["p"]
    out = []
    for i in range(1, len(V) - 1):
        if p[i] > 0 >= p[i + 1]:
            out.append(("down", i, V[i] + (V[i + 1] - V[i]) * p[i] / (p[i] - p[i + 1])))
        elif p[i] < 0 <= p[i + 1]:
            out.append(("up", i, V[i] + (V[i + 1] - V[i]) * p[i] / (p[i] - p[i + 1])))
    return out


def zero_pressure_state(unit, prm, path, i, iters: int = 40, ptol: float = 1e-12):
    """The minimum at fixed volume where the pressure is zero, between path points i and i + 1 (p_i > 0 >= p_i+1).

    There grad E = p grad V vanishes, so the state is stationary. The volume is found by regula falsi (Illinois
    variant); each volume is relaxed (Newton on the Lagrangian) from a prediction along the path: the quadratic
    through the three relaxed states nearest to it. A straight interpolation leaves the curved valley of the soft
    modes and stretches the stiff facets, which Newton cannot recover from with gradients this small.
    Returns (x, p, V, converged).
    """
    known = [(path["V"][k], path["X"][k], path["p"][k]) for k in (max(i - 1, 0), i, i + 1)]
    Va, fa = path["V"][i], path["p"][i]
    Vb, fb = path["V"][i + 1], path["p"][i + 1]
    side = 0
    x, pm, Vm = path["X"][i], fa, Va
    for _ in range(iters):
        Vm = Va + (Vb - Va) * fa / (fa - fb)
        near = sorted(known, key=lambda k: abs(k[0] - Vm))[:3]
        guess = 0.0
        for j, (Vj, xj, _) in enumerate(near):
            wj = 1.0
            for m, (Vl, _, _) in enumerate(near):
                if m != j:
                    wj *= (Vm - Vl) / (Vj - Vl)
            guess = guess + wj * xj
        x, pm, ok = S.relax_at_volume(unit, prm, guess, Vm)
        if not ok:
            return x, pm, Vm, False
        known.append((Vm, x, pm))
        if abs(pm) <= ptol:
            return x, pm, Vm, True
        if pm > 0:                    # Illinois: halve the value kept twice in a row
            Va, fa = Vm, pm
            fb = 0.5 * fb if side == 1 else fb
            side = 1
        else:
            Vb, fb = Vm, pm
            fa = 0.5 * fa if side == -1 else fa
            side = -1
    return x, pm, Vm, abs(pm) <= 1e3 * ptol


def transition_state(unit, prm, path):
    """The index-1 saddle on the way from the flat to the expanded state: Newton (reconfig.refine_saddle) from
    states where the pressure of the volume path falls through zero.

    Starts, in this order, until one refines to a stationary point with one negative Hessian eigenvalue:
    the minimum at the volume of the zero crossing (Newton on the Lagrangian from the nearer path point: an
    equilibrium at fixed volume with p = 0 there, so its gradient p grad V nearly vanishes), the two path points
    on either side of the crossing, and the straight interpolation between them (far from equilibrium where the
    shape changes much between the two points: the facets are stiff). Returns (x, info); x is None, and info says
    "transition state not found" with where every start ended, unless a start refined to an index-1 saddle.
    """
    L = unit.landscape(prm)
    downs = [z for z in zero_crossings(path) if z[0] == "down"]
    if not downs:
        return None, dict(found=False, note="the pressure never falls through zero: no transition state on the "
                                            "volume path")
    _, i, Vz = downs[0]
    starts = []
    xv, pv, Vv, okv = zero_pressure_state(unit, prm, path, i)
    if okv:
        starts.append(("minimum at the volume where the pressure is zero", xv))
    starts.append(("path point before the zero crossing", path["X"][i]))
    starts.append(("path point after the zero crossing", path["X"][i + 1]))
    t = (Vz - path["V"][i]) / (path["V"][i + 1] - path["V"][i])
    starts.append(("straight interpolation of the two path points", (1 - t) * path["X"][i] + t * path["X"][i + 1]))
    tries = []
    for label, x0 in starts:
        g0 = float(np.linalg.norm(L.grad(x0)))
        x, ok = refine_saddle(L, x0, gtol=1e-10)      # 1e-10: above the rounding floor of this model
        pt = classify(L, x, tol=EIG_TOL)
        gn = float(np.linalg.norm(L.grad(x)))
        tries.append(dict(start=label, grad_at_start=g0, refined=bool(ok), grad_norm=gn, index=int(pt.index),
                          E=float(L.E(x)), V=float(unit.volume(x))))
        if ok and pt.index == 1:
            return x, dict(found=True, E=L.E(x), V=unit.volume(x), kind=pt.kind, index=pt.index, refined=True,
                           grad_norm=gn, grad_at_start=g0, start=label, lam=pt.eigenvalues[:3].tolist(),
                           V_on_path=float(Vz), terms=unit.terms(x, prm).tolist(), tries=tries)
    return None, dict(found=False, note="transition state not found: no start refined to a stationary point "
                                        "with one negative eigenvalue", V_on_path=float(Vz), tries=tries)


def minimum_energy_path(unit, prm, x_ts, kick: float = 1e-3, max_step: float = 2e-3):
    """Downhill from the transition state along both signs of its negative eigenvector (reconfig.jax.descent)."""
    from reconfig.jax import descent
    import jax.numpy as jnp
    L = unit.landscape(prm)
    w, Q = np.linalg.eigh(L.hess(x_ts))
    v = Q[:, 0]
    energy = unit.jax_energy(prm)
    halves = []
    for sgn in (+1.0, -1.0):
        r = descent(energy, jnp.asarray(x_ts + sgn * kick * v), max_step=max_step, chunk=10, gtol=1e-9,
                    max_chunks=4000)
        halves.append(r)
    # order: the half that ends at smaller volume first (towards the flat state)
    ends = [unit.volume(h.points[-1]) for h in halves]
    lo, hi = (halves[0], halves[1]) if ends[0] < ends[1] else (halves[1], halves[0])
    lo_pts, hi_pts = np.asarray(lo.points), np.asarray(hi.points)
    descent_points = (len(lo_pts), len(hi_pts))         # the descent stops at 4,000 chunks of 10 steps
    descent_ends = (dict(E=float(unit.E(lo_pts[-1], prm)), V=float(unit.volume(lo_pts[-1]))),
                    dict(E=float(unit.E(hi_pts[-1], prm)), V=float(unit.volume(hi_pts[-1]))))
    finished = []
    # the flat basin is very shallow (softest mode ~ kappa), so the capped descent may stop short of it:
    # finish an unconverged end with a full relaxation and append the minimum it reaches
    relaxed_ends = []
    for h, P in ((lo, lo_pts), (hi, hi_pts)):
        if h.end_converged:
            finished.append(P)
            relaxed_ends.append(True)
            continue
        try:
            xm = S.relax(L, P[-1])
            finished.append(np.concatenate([P, xm[None, :]]))
            relaxed_ends.append(True)
        except RuntimeError:          # a very soft basin: record where the descent stopped
            finished.append(P)
            relaxed_ends.append(False)
    lo_pts, hi_pts = finished
    pts = np.concatenate([lo_pts[::-1], x_ts[None, :], hi_pts])
    E = np.array([unit.E(x, prm) for x in pts])
    V = np.array([unit.volume(x) for x in pts])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return dict(points=pts, E=E, V=V, s=s, ends_converged=(bool(lo.end_converged), bool(hi.end_converged)),
                ends_relaxed=tuple(relaxed_ends), V_ends=(float(V[0]), float(V[-1])),
                E_ends=(float(E[0]), float(E[-1])), descent_points=descent_points, descent_ends=descent_ends)


def _newton_step_in_kappa(u, x, k):
    """The expanded minimum at bending stiffness k, by Newton from the minimum x at a nearby k: (x, ok, L).

    ok requires Newton convergence (to the rounding floor), a positive-definite Hessian and a volume above
    half the compatible volume. No fallback relaxation: past the fold a relaxation slides to the flat state,
    which is slow and tells nothing more.
    """
    L = u.landscape(u.params(kappa=k))
    xn, gn, ok = S.newton_minimize(L, x, 1e-11, 60)
    if ok:
        lam = float(np.linalg.eigvalsh(L.hess(xn))[0])
        ok = bool(lam > 0 and u.volume(xn) > 0.5 * u.volume(u.x_dep)
                  and np.linalg.norm(xn - x) < 0.05 * np.linalg.norm(u.x_dep - u.x_flat))
    return xn, ok, L


def follow_expanded(design, rho: float, rest: float, k_start: float, factor: float = 1.1, k_stop: float = 1e-2):
    """Follow the expanded minimum while kappa grows; returns the list of (kappa, E, V/V_c, lambda_1, ok, x)."""
    import model as M
    u = M.Unit(design, kappa=k_start, rho=rho, rest=rest)
    L = u.landscape(u.params())
    x = S.relax(L, u.x_dep)
    Vc = u.volume(u.x_dep)
    rows, k = [], k_start
    while k < k_stop:
        xn, ok, L = _newton_step_in_kappa(u, x, k)
        lam = float(np.linalg.eigvalsh(L.hess(xn))[0]) if ok else float("nan")
        rows.append((k, L.E(xn), u.volume(xn) / Vc, lam, ok, xn if ok else None))
        if not ok:
            break
        x, k = xn, k * factor
    return rows, u


def kappa_critical(design, rho: float = 1e3, rest: float = 0.0, k_start: float = 1e-8, factor: float = 1.1,
                   bisect: int = 8):
    """Bending stiffness at which the expanded minimum disappears: [last kappa with a minimum, first without]."""
    rows, u = follow_expanded(design, rho, rest, k_start, factor)
    good = [r for r in rows if r[4]]
    if not good:
        return dict(lo=None, hi=k_start, rows=[r[:5] for r in rows])
    if rows[-1][4]:
        return dict(lo=rows[-1][0], hi=None, rows=[r[:5] for r in rows])
    lo, hi, x = good[-1][0], rows[-1][0], good[-1][5]
    for _ in range(bisect):
        mid = np.sqrt(lo * hi)
        xn, ok, _ = _newton_step_in_kappa(u, x, mid)
        if ok:
            lo, x = mid, xn
        else:
            hi = mid
    lam_lo = float(np.linalg.eigvalsh(u.landscape(u.params(kappa=lo)).hess(x))[0])
    return dict(lo=float(lo), hi=float(hi), lam_at_lo=lam_lo, rows=[r[:5] for r in rows])


def tilt(path, curve=None):
    """Pressure control: deployment and folding pressures, from converged points only.

    Under prescribed pressure the equilibria are the points of p(V); the stable ones (under pressure
    control) lie where p rises with V. The flat-side state disappears at the first local maximum of p
    (deployment pressure); the expanded-side state disappears at the local minimum of p in the
    negative-pressure region (the suction needed to fold it back). Steps of the volume path that did not
    converge are left out. If the curve of equilibria under pressure (:func:`pressure_curve`, ``curve``)
    turns back in volume before its lowest pressure, the volume path cannot follow it past that fold: the
    lowest pressure reached under volume control is then the pressure at the fold (``p_fold_kind`` says
    which).
    """
    ok = np.asarray(path["ok"], bool)
    V, p = np.asarray(path["V"])[ok], np.asarray(path["p"])[ok]
    zc = zero_crossings(dict(V=V, p=p))
    downs = [z for z in zc if z[0] == "down"]
    unconverged = [float(v) for v in np.asarray(path["V"])[~ok] / path["V_c"]]
    if not downs:
        i_max = int(np.argmax(p[: len(p) * 4 // 5])) if len(p) > 5 else int(np.argmax(p))
        return dict(bistable=False, p_deploy=None, p_fold=None, p_max_before_end=float(p[i_max]),
                    V_at_pmax=float(V[i_max]), unconverged_V=unconverged)
    i_dn = downs[0][1]
    ups = [z for z in zc if z[0] == "up" and z[1] > i_dn]
    i_up = ups[0][1] if ups else len(p) - 1
    i_pmax = int(np.argmax(p[: i_dn + 1]))
    i_pmin = i_dn + int(np.argmin(p[i_dn: i_up + 1]))
    out = dict(bistable=True, p_deploy=float(p[i_pmax]), V_deploy=float(V[i_pmax]),
               p_fold=float(p[i_pmin]), V_fold=float(V[i_pmin]), p_fold_kind="lowest pressure of the volume path",
               unconverged_V=unconverged)
    if curve is not None and curve["folds_V"]:
        f = curve["folds_V"][0]
        out.update(p_fold=float(f["p"]), V_fold=float(f["V"] * path["V_c"]),
                   p_fold_kind="pressure where the curve of equilibria turns back in volume (volume control jumps)")
    return out


def barrier_under_pressure(path, pressures):
    """Barriers at pressure p from the volume path: G(V) = E(V) - p V between its stationary points.

    Returns rows (p, flat -> expanded, expanded -> flat). For p <= 0 the flat state is taken at V = 0 (in the
    unit the two layers touch there; the model has no contact, so V < 0 is not used). Steps of the volume path
    that did not converge are left out.
    """
    ok = np.asarray(path["ok"], bool)
    V, E, p = np.asarray(path["V"])[ok], np.asarray(path["E"])[ok], np.asarray(path["p"])[ok]
    out = []
    for pp in pressures:
        G = E - pp * V

        def g_at(i):     # G interpolated where p crosses pp between i and i + 1
            t = (pp - p[i]) / (p[i + 1] - p[i])
            return G[i] + t * (G[i + 1] - G[i])

        ups = [i for i in range(len(V) - 1) if p[i] < pp <= p[i + 1]]
        downs = [i for i in range(len(V) - 1) if p[i] >= pp > p[i + 1]]
        if pp <= 0:
            G_flat, after = G[0], 0
        else:
            if not ups:
                out.append((pp, float("nan"), float("nan")))
                continue
            G_flat, after = g_at(ups[0]), ups[0]
        dn = [i for i in downs if i >= after]
        if not dn:
            out.append((pp, float("nan"), float("nan")))
            continue
        up2 = [i for i in ups if i > dn[0]]
        G_ts = g_at(dn[0])
        G_exp = g_at(up2[0]) if up2 else float("nan")
        out.append((pp, G_ts - G_flat, G_ts - G_exp))
    return np.array(out)


def random_minima(unit, prm, seeds=(0, 1, 2, 3, 4, 5), scale: float = 0.05):
    """Relax randomly perturbed copies of the flat state, the compatible state and the state(w) configuration
    at half the compatible height; returns all results and the distinct minima (E, V, index, first seed)."""
    L = unit.landscape(prm)
    starts = {"flat": unit.x_flat, "compatible": unit.x_dep, "half": unit.state(0.5 * unit.design.w_c)}
    found = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for name, x0 in starts.items():
            x = x0 + scale * rng.standard_normal(x0.size)
            try:
                xm = S.relax(L, x)
            except RuntimeError:
                found.append(dict(seed=seed, start=name, failed=True))
                continue
            pt = classify(L, xm, tol=EIG_TOL)
            found.append(dict(seed=seed, start=name, E=L.E(xm), V=unit.volume(xm), kind=pt.kind,
                              index=pt.index))
    distinct = []
    for f in found:
        if f.get("failed") or f["kind"] != "minimum":
            continue
        if not any(abs(f["V"] - d["V"]) < 1e-6 and abs(f["E"] - d["E"]) < 1e-9 for d in distinct):
            distinct.append(dict(E=f["E"], V=f["V"], index=f["index"], first=(f["seed"], f["start"])))
    return found, distinct


def follow_under_pressure(unit, x0, p0, p_end, steps: int = 200, kappa=None):
    """Follow a minimum of E - pV from (x0, p0) while p goes to p_end (Newton at each step); returns the last
    pressure at which it was still a minimum (lowest Hessian eigenvalue of E - pV positive), the first at
    which it was not, and (p, V, lambda_1) along the way. An independent check of the deployment and
    folding pressures read from the volume path. Start away from the flat state (which is degenerate: zero
    volume, every facet in one plane), for example at a point of the volume path."""
    x = np.asarray(x0, float)
    last_ok, rows = float(p0), []
    for pp in np.linspace(p0, p_end, steps + 1)[1:]:
        L = unit.landscape(unit.params(p=pp, kappa=kappa))
        xn, gn, ok = S.newton_minimize(L, x, 1e-11, 60)
        lam = float(np.linalg.eigvalsh(L.hess(xn))[0]) if ok else float("nan")
        if not ok or lam <= 0:
            return dict(p_last_min=last_ok, p_first_lost=float(pp), rows=rows)
        rows.append((float(pp), float(unit.volume(xn)), lam))
        x, last_ok = xn, float(pp)
    return dict(p_last_min=last_ok, p_first_lost=None, rows=rows)


def pressure_curve(unit, prm, V_stop_factor: float = 1.12, p_scale: float = 1e-2, ds: float = 0.01,
                   ds_max: float = 0.2, max_steps: int = 6000):
    """The curve of equilibria under pressure, grad E(x) = p grad V(x), followed by pseudo-arc-length from
    the flat state (x, p) = (x_flat, 0), or from the flat-side minimum when the hinges are not free of moment in
    the flat state (rest > 0), towards larger volume (reconfig.continuation.follow).

    Unlike prescribing V step by step, this passes the folds of both p and V, so a volume that the curve
    reaches, turns back from and reaches again shows up as a fold instead of a jump. Points with p = 0 are
    stationary points of E. ``prm`` must carry zero pressure. Returns arrays x, p, V, E along the curve,
    the indices of the folds of p and of V, and the evaluation counts.
    """
    from reconfig.continuation import follow
    n = unit.n
    Vc = unit.volume(unit.x_dep)

    def G(y):
        x, p = y[:n], y[n]
        return unit.grad(x, prm) - p * unit.dvolume(x)

    def J(y):
        x, p = y[:n], y[n]
        return np.hstack([unit.hess(x, prm) - p * unit.hvolume(x), -unit.dvolume(x)[:, None]])

    x0 = unit.x_flat
    if np.linalg.norm(unit.grad(x0, prm)) > 1e-10:          # rest > 0: the flat state is not an equilibrium;
        x0 = S.relax(unit.landscape(prm), x0)              # start from the flat-side minimum instead
    y0 = np.concatenate([x0, [0.0]])
    direction = np.concatenate([unit.dvolume(x0), [0.0]])                # towards larger volume
    scale = np.concatenate([np.ones(n), [p_scale]])
    c = follow(G, J, y0, direction, ds=ds, ds_max=ds_max, ds_min=1e-8, max_steps=max_steps, scale=scale,
               tol=1e-10, xtol=1e-10, max_turn=30.0,
               stop=lambda y: unit.volume(y[:n]) > V_stop_factor * Vc)
    X, P = c.y[:, :n], c.y[:, n]
    V = np.array([unit.volume(x) for x in X])
    E = np.array([unit.E(x, prm) for x in X])
    dV = np.diff(V)
    folds_V = [i for i in range(1, len(dV)) if np.sign(dV[i]) != np.sign(dV[i - 1]) and dV[i - 1] != 0]
    folds_p = list(c.folds(n))
    return dict(X=X, p=P, V=V, E=E, V_c=Vc, folds_p=folds_p, folds_V=folds_V, converged=c.converged,
                message=c.message, n_residual=c.n_residual, n_jacobian=c.n_jacobian)


def finish_downhill(unit, prm, x_end, x_min, x_other, lbfgs_iter: int = 20000, newton_iter: int = 2000):
    """Continue downhill from the end of a descent that stopped short of a minimum: L-BFGS (SciPy, history 20)
    and then Newton steps (:func:`solvers.newton_minimize`). Both lower the energy at every step, so the points
    form a descending sequence from x_end; it is not the steepest-descent path. Returns where each stage ends
    and the distances of the end point to the minimum x_min and to the other minimum x_other."""
    from scipy.optimize import minimize as _min
    L = unit.landscape(prm)
    Vc = unit.volume(unit.x_dep)
    res = _min(lambda z: (L.E(z), L.grad(z)), np.asarray(x_end, float), jac=True, method="L-BFGS-B",
               options={"gtol": 0.0, "ftol": 0.0, "maxiter": lbfgs_iter, "maxcor": 20})
    x1 = res.x
    x2, gn, ok = S.newton_minimize(L, x1, 1e-12, newton_iter, floor=1e-11)
    w = np.linalg.eigvalsh(L.hess(x2))
    st = lambda x: dict(E=float(L.E(x)), V=float(unit.volume(x) / Vc), grad=float(np.linalg.norm(L.grad(x))))  # noqa: E731
    return dict(start=st(x_end), after_lbfgs=st(x1), lbfgs_iterations=int(res.nit), end=st(x2),
                newton_converged=bool(ok), lam1=float(w[0]), distance_to_minimum=float(np.linalg.norm(x2 - x_min)),
                distance_to_other_minimum=float(np.linalg.norm(x2 - x_other)))


def mep_over_path(mep, path, V_c, at=(0.6, 0.9, 0.95, 0.98), width=0.0025):
    """Energy along the minimum energy path divided by the energy of the volume-controlled path at the same
    volume (converged path steps, linear interpolation in V; V/V_c > 0.05, where both energies are well above
    rounding). The explicit descent zigzags in V about the path, so the path energy at a volume is taken as the
    lowest energy of the descent points in a bin of V/V_c of the given width (points off the path lie above it);
    the largest ratio over the raw points is given too. Only the transition state lies on both paths."""
    Vm, Em = np.asarray(mep["V"]) / V_c, np.asarray(mep["E"])
    ok = np.asarray(path["ok"], bool)
    Vp, Ep = np.asarray(path["V"])[ok] / V_c, np.asarray(path["E"])[ok]
    m = (Vm > 0.05) & (Vm < Vp.max())
    Vm, Em = Vm[m], Em[m]
    bins = np.floor(Vm / width).astype(int)
    Vs, Es = [], []
    for b in np.unique(bins):
        j = np.flatnonzero(bins == b)
        k = j[np.argmin(Em[j])]
        Vs.append(Vm[k])
        Es.append(Em[k])
    Vs, Es = np.array(Vs), np.array(Es)
    ratio = Es / np.interp(Vs, Vp, Ep)
    raw = Em / np.interp(Vm, Vp, Ep)
    i, r = int(np.argmax(ratio)), int(np.argmax(raw))
    inside = [a for a in at if Vs[0] <= a <= Vs[-1]]
    return dict(max=float(ratio[i]), V_at_max=float(Vs[i]), max_raw=float(raw[r]), V_at_max_raw=float(Vm[r]),
                min=float(ratio.min()), backward_steps_in_V=int(np.sum(np.diff(np.asarray(mep["V"])) < 0)),
                n_mep_points=int(m.sum()), n_path_points=int(ok.sum()), bin_width=width,
                at={f"{a:g}": float(np.interp(a, Vs, Es) / np.interp(a, Vp, Ep)) for a in inside})


def curve_summary(c):
    """The folds and the end of a pressure curve (pressure_curve), with volumes as V/V_c, for the record."""
    Vn = c["V"] / c["V_c"]
    return dict(folds_p=[dict(V=float(Vn[i]), p=float(c["p"][i]), E=float(c["E"][i])) for i in c["folds_p"]],
                folds_V=[dict(V=float(Vn[i]), p=float(c["p"][i]), E=float(c["E"][i])) for i in c["folds_V"]],
                converged=bool(c["converged"]), message=c["message"], V_end=float(Vn[-1]), n_points=int(len(Vn)),
                n_residual=int(c["n_residual"]), n_jacobian=int(c["n_jacobian"]))


def joined_by_volume_path(path, V_ts):
    """True if every volume-path point below the transition state's volume converged with p > 0, i.e. the
    energy falls monotonically from the transition state to the flat state along the path."""
    V, p, ok = np.asarray(path["V"]), np.asarray(path["p"]), np.asarray(path["ok"], bool)
    m = (V > 0) & (V < V_ts)
    return bool(m.any() and ok[m].all() and (p[m] > 0).all())
