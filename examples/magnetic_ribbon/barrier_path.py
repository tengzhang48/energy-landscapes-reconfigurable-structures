"""Step 3: the barrier of every switch on the published path, going to zero where the switch happens.

    python examples/magnetic_ribbon/barrier_path.py left 0.01
    python examples/magnetic_ribbon/barrier_path.py --fit       # how each barrier vanishes, from the saved paths

The authors' protocol is followed quasi-statically (as ``landscape_tools.qs_protocol``). Each switch is a fold
at a field angle phi_f (or a strength, for the centre pattern's ramp at 2 deg) where the state the ribbon is in
merges with a transition state and disappears; if the state it falls into ends again within 1 deg, the switch
runs to the end of that cascade. For each switch the transition state is found next to the old state at the fold
(Newton from the old state displaced along its softest mode, exactly one negative eigenvalue required), then
followed away from the fold by Newton steps from a tangent prediction, with the old state followed through the
same field values: the barrier opens from zero at the fold. At the farthest field value reached (16 deg from the
fold; for the ramp, zero field) the minimum-energy path is traced by sliding downhill from the transition state
along both signs of its unstable mode. Writes results/barrier_path_<pattern>_b<b>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import reconfig.jax  # noqa: E402,F401

import ribbon as rb  # noqa: E402
import solvers  # noqa: E402
import saddles  # noqa: E402
import landscape_tools as lt  # noqa: E402

GTOL = 1e-6


def one_switch(r, N, pattern, kind, fixed, p_fold, p_gone, u_last, u_after, log=print):
    """Transition state, path and barrier of one switch: the fold at p_fold (u_last: the old state there), where
    the ribbon comes to rest at p_gone (u_after). At a fold the old state merges with a transition state, so a
    little before the fold (0.5 deg, or 1e-4 in strength) the saddle is found next to the old state along its
    softest mode (``saddles.saddle_near_minimum``, from the normal form of the fold), then followed towards the
    fold and away from it by Newton (``saddles.follow_saddle``), with the old state followed through the same
    parameters (continuation): the barrier of the old state, zero at the fold. At the farthest parameter reached
    (16 deg from the fold; zero field for the ramp) the minimum-energy path is traced by sliding downhill from
    the saddle along both signs of its unstable mode."""
    c = r.coeff[pattern]
    sgn = np.sign(p_gone - p_fold)                       # direction of the protocol
    # away from the fold: 16 deg in angle; in strength down to zero field (the zero-field transition state)
    span = 16.0 if kind == "phi" else (p_fold if sgn > 0 else 0.004)

    def args(pv):
        b, ph = (fixed, pv) if kind == "phi" else (pv, fixed)
        return (r.field(b, ph), c)

    out = dict(kind=kind, fixed=fixed, p_fold=p_fold, p_rest=p_gone)
    t0 = time.time()
    # the old state a little before the fold, where it and the saddle are apart (but close)
    d0 = 0.5 if kind == "phi" else 1e-4
    p_a = p_fold - sgn * d0
    fa0 = lt.continuation(r, N, u_last, c, kind, fixed, [p_fold, p_a], eig=False)
    if fa0["fold"] is not None:
        out["failure"] = "the old state cannot be followed back from the fold"
        return out
    u_a = fa0["u_end"]
    res, rec = saddles.saddle_near_minimum(N, u_a, args(p_a))
    out.update(p_saddle=float(p_a), saddle_search=rec)
    if res is None:
        out["failure"] = "no saddle with one negative eigenvalue next to the old state"
        log(f"    {out['failure']} (lowest eigenvalue {rec['lowest']:.3g}, s* {rec['s_star']:.3g})")
        return out
    rows = []
    away = [p_fold - sgn * span * f for f in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1.0)]
    away = [x for x in away if (x - p_a) * sgn < 0]
    for direction, params in (("towards", [p_a + sgn * d0 * f for f in (0.5, 0.8, 0.95)]), ("away", away)):
        rs, u_end_ts, p_end_d, reason, nG, nH = saddles.follow_saddle(r, N, res.x, c, kind, fixed, [p_a] + params)
        fm = lt.continuation(r, N, u_a, c, kind, fixed, [p_a] + [x["param"] for x in rs], eig=False)
        E_min = {round(x["phi"], 9): x["energy"] for x in fm["rows"]}
        for x in rs:
            e = E_min.get(round(x["param"], 9))
            x.update(E_from=e, barrier_from=None if e is None else x["energy"] - e, direction=direction)
        rows += rs
        out[f"follow_{direction}"] = dict(end=float(p_end_d), stop=reason, grads=nG, hessians=nH)
        if direction == "away":
            u_ts, p_end, u_old = u_end_ts, p_end_d, (fm["u_end"] if fm["fold"] is None else None)
    E_a = float(N.E(u_a, *args(p_a)))
    rows.append(dict(param=float(p_a), energy=float(res.energy), E_from=E_a, barrier_from=float(res.energy) - E_a,
                     direction="start"))
    rows.sort(key=lambda x: abs(x["param"] - p_fold))        # from the fold outwards
    out.update(saddle_rows=rows)
    # the minimum-energy path at the farthest parameter reached
    a = args(p_end)
    _, w, V = N.index(u_ts, a, k=1)
    v = V[:, 0] * 0.05 / np.abs(V[:, 0]).max()
    path = {}
    for sg, name in ((1, "plus"), (-1, "minus")):
        pts, Es, info = lt.slide(N, u_ts + sg * v, a, ds=0.2, gtol=GTOL)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        d_old = float(np.abs(pts[-1] - u_old).max()) if u_old is not None else None
        path[name] = dict(ends_in=lt.state_of(r, pts[-1])["state"], end_energy=float(Es[-1]), end_grad=info["grad_max"],
                          distance_to_old_state=d_old, energies=[float(e) for e in Es], arc=arc.tolist())
    out.update(p_path=float(p_end), path=path, E_ts=float(N.E(u_ts, *a)),
               E_from=float(N.E(u_old, *a)) if u_old is not None else None, seconds=time.time() - t0)

    def fmt(x):
        return "n/a" if x is None else f"{x:.4g}"

    log(f"    saddle at {p_a:.5g}: barrier {fmt(res.energy - E_a)} (normal form {fmt(rec['barrier_estimate'])}); "
        f"closest to the fold {rows[0]['param']:.5g}: {fmt(rows[0]['barrier_from'])}; farthest {rows[-1]['param']:.5g}: "
        f"{fmt(rows[-1]['barrier_from'])}; paths end in {path['plus']['ends_in']} and {path['minus']['ends_in']}; "
        f"{time.time() - t0:.0f} s")
    return out


def fit_folds(paths):
    """How the barrier vanishes at each fold, from the saved barrier paths: the exponent n of barrier ~ distance^n
    (points within 4 deg, or 4e-4 in strength, of the fold) (1) with the fold position free inside its bracket
    (best fit) and fixed at either end of the bracket, and (2) with the fold placed where the square of the
    transition state's unstable eigenvalue, fitted linearly over the three points nearest the fold, goes to zero.
    At a smooth fold that square is linear in the distance and n = 3/2; lam2_ratio (largest over smallest of
    lambda^2 / distance over those points, distance from that fold) is 1 for exact linearity."""
    out = []
    for f in paths:
        d = json.loads(Path(f).read_text())
        for sw in d["switches"]:
            if "saddle_rows" not in sw:
                continue
            pf, pr = sw["p_fold"], sw["p_rest"]
            win = 4.0 if sw["kind"] == "phi" else 4e-4
            rows = [x for x in sw["saddle_rows"] if x.get("barrier_from") and x["barrier_from"] > 0
                    and abs(x["param"] - pf) <= win + 1e-12]
            P, B = np.array([x["param"] for x in rows]), np.array([x["barrier_from"] for x in rows])

            def expo(p_f):
                dist = np.abs(P - p_f)
                A = np.vstack([np.ones_like(dist), np.log(dist)]).T
                c, *_ = np.linalg.lstsq(A, np.log(B), rcond=None)
                return float(c[1]), float(np.sqrt(np.mean((np.log(B) - A @ c) ** 2)))

            fr = [expo(pf + t * (pr - pf)) + (t,) for t in np.linspace(0.0, 0.995, 200)]
            best = min(fr, key=lambda x: x[1])
            near = sorted([x for x in sw["saddle_rows"] if x.get("lowest") is not None],
                          key=lambda x: abs(x["param"] - pf))[:3]
            q, l2 = np.array([x["param"] for x in near]), np.array([x["lowest"] for x in near]) ** 2
            slope, icpt = np.polyfit(q, l2, 1)
            p_eig = -icpt / slope
            ratio = float(np.max(l2 / np.abs(q - p_eig)) / np.min(l2 / np.abs(q - p_eig)))
            n_eig = expo(p_eig)[0] if np.all(np.abs(P - p_eig) > 0) else float("nan")
            out.append(dict(pattern=d["pattern"], stage=sw.get("stage"), from_state=sw.get("from_state"),
                            to_state=sw.get("to_state"), bracket=[pf, pr], n_best=best[0], rms_best=best[1],
                            fraction_best=best[2], n_ends=[fr[0][0], fr[-1][0]], fold_eig=float(p_eig),
                            fraction_eig=float((p_eig - pf) / (pr - pf)), lam2_ratio=ratio, n_at_fold_eig=n_eig))
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--fit":
        rows = fit_folds(sorted((HERE / "results").glob("barrier_path_*.json")))
        print("pattern stage    fold bracket            n best (rms, place)   n at bracket ends   "
              "fold from lambda^2 (place, ratio)   n there")
        for x in rows:
            print(f"{x['pattern']:7s} {x['stage']:8s} [{x['bracket'][0]:.6g}, {x['bracket'][1]:.6g}]  "
                  f"{x['n_best']:.2f} ({x['rms_best']:.3f}, {x['fraction_best']:.2f})   "
                  f"{x['n_ends'][0]:.2f} / {x['n_ends'][1]:.2f}         {x['fold_eig']:.6g} ({x['fraction_eig']:.2f}, "
                  f"{x['lam2_ratio']:.2f})          {x['n_at_fold_eig']:.2f}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", choices=["left", "center", "flat"])
    ap.add_argument("b", type=float)
    a = ap.parse_args()
    t0 = time.time()
    S = np.load(HERE / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    N = solvers.RibbonNewton(r.energy, r.plan())
    c = r.coeff[a.pattern]
    uC = np.asarray(r.u_of(S["X_C"]))
    out = dict(pattern=a.pattern, b=a.b, switches=[])
    # the ramp (fold in strength) for the centre pattern at 2 deg
    if a.pattern == "center":
        bs = list(np.round(np.linspace(0, a.b, 41)[1:], 9))
        res = lt.continuation(r, N, uC, c, "b", 2.0, [0.0] + bs, eig=False)
        if res["fold"] is not None:
            fo = res["fold"]
            print(f"ramp at 2 deg: C ends at b = {fo['phi_exists']:.5f}, falls to {fo['falls_to']}", flush=True)
            sw = one_switch(r, N, a.pattern, "b", 2.0, fo["phi_exists"], fo["phi_gone"], fo["u_last"],
                            fo["u_after"])
            sw.update(stage="ramp", from_state="C", to_state=fo["falls_to"])
            out["switches"].append(sw)
    # the two rotations of the protocol (quasi-statically the pause changes nothing): 360 deg from the start
    p0, sgn = (180.0, -1.0) if a.pattern in ("left", "flat") else (2.0, 1.0)
    from states import ramp
    u, _, _ = ramp(r, N, uC, a.pattern, p0, np.round(np.linspace(0, a.b, 21)[1:], 9), log=lambda *x: None)
    phis = list(p0 + sgn * np.arange(3.0, 360.0 + 1e-9, 3.0))
    phi_now = p0
    while phis:
        f = lt.follow_minimum(r, N, u, c, a.b, phis, eig=False, phi_start=phi_now)
        fo = f["fold"]
        if fo is None:
            break
        # where the ribbon comes to rest: the state it falls into can itself end within a degree (a cascade);
        # the switch is then from the state before the first fold to the state at the end of the cascade
        g = fo["phi_gone"]
        u_new = N.newton_minimize(fo["u_after"], (r.field(a.b, g), c), gtol=GTOL, max_step=0.1).x
        cascade = [fo["falls_to"]]
        while True:
            f2 = lt.follow_minimum(r, N, u_new, c, a.b, [g + sgn * 1.0], eig=False, phi_start=g)
            if f2["fold"] is None:
                break
            g = f2["fold"]["phi_gone"]
            u_new = N.newton_minimize(f2["fold"]["u_after"], (r.field(a.b, g), c), gtol=GTOL, max_step=0.1).x
            cascade.append(f2["fold"]["falls_to"])
        to_state = lt.state_of(r, u_new)["state"]
        print(f"fold at {fo['phi_exists']:.2f} deg: falls to {' -> '.join(cascade)}; at rest at {g:.2f} deg in "
              f"{to_state}", flush=True)
        sw = one_switch(r, N, a.pattern, "phi", a.b, fo["phi_exists"], g, fo["u_last"], u_new)
        sw.update(stage="rotation", from_state=lt.state_of(r, fo["u_last"])["state"], to_state=to_state,
                  cascade=cascade)
        out["switches"].append(sw)
        phis = [x for x in phis if (x - g) * sgn > 1e-9]
        u = u_new
        phi_now = g
    out["seconds"] = time.time() - t0
    (HERE / "results" / f"barrier_path_{a.pattern}_b{a.b:g}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"{len(out['switches'])} switches, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
