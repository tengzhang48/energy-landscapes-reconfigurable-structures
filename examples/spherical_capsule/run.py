"""Buckling of spherical capsules (Knoche and Kierfeld, Phys. Rev. E 84, 046608, 2011): the shapes without contact,
and the energy landscape behind them.

Part 1. The paper's energy (its Eq. 7) discretised on the meridian (reconfig.models.axisym_shell). For the two
stiffnesses of the paper, E_B/(E H0 R0^2) = 0.001 and 0.01 with nu = 0.5: the spherical branch and the classical
buckling point; what is stable at a fixed volume below V_cb, found from random perturbations of the sphere; branch 2
(one dimple) and branch 3 (two dimples) followed by arc length, with the critical volume V_c, the turning points,
the volumes where the meridian starts to intersect itself, and where the branches meet the sphere; the curves of
Figs. 4 to 9 beside the paper's (read from its vector graphics, paper_readings.toml).

Part 2. What the paper does not compute: the index of every branch point under volume and under pressure control
(number of negative eigenvalues of the Hessian, on the volume constraint or not); the transition state at fixed
volume and the barriers in both directions against volume; relaxation from both sides of the transition state; a
saddle search from the sphere that does not assume the dimple; the barrier under pressure control against p/p_cb.
All within axisymmetric, torsionless deformations, as in the paper.

Checks (PASS or FAIL, each with its tolerance and reason) compare like with like: the paper's printed numbers and
curves against our values extrapolated in the number of segments (studies/refinement.py), internal consistency, and
the stability facts. Numbers the paper computed with other inputs are reported as differences.

    python run.py                  # both stiffnesses, N = 200 segments (about 3 minutes)
    python run.py --plot           # also the figures (setup, snapshots, branches, landscape, comparison with the paper)
    python run.py --EB 0.003       # one other stiffness: the same calculation and the like-for-like checks of the
                                   # model, no comparison with the paper; with --plot the figures go to
                                   # results/figures_EB0.003_N200/ (the path panel stays empty: no path is stored
                                   # for this stiffness)
    python run.py --volume 0.93    # also the energies of the stationary states and the two barriers at this V/V0
                                   # (printed; "-" where a state does not exist at that volume); with --plot marked in
                                   # the barrier panel, figures in results/figures_paper_N200_v0.93/; no minimum
                                   # energy path is computed for it (the path panel shows the stored paths)
    python run.py --N 400          # a finer meridian (about 25 minutes); with --plot the figures go to
                                   # results/figures_paper_N400/ (the path panel stays empty: paths are stored
                                   # for N = 200 only)
                                   # (the stored figures of the example are drawn only from the paper's case at
                                   # N = 200)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from reconfig.checks import PRINTED, compare, difference
from reconfig.models.axisym_shell import AxisymShell, sphere_branch

from branches import (add_indices, branch_arrays, distinct_states, follow_dimpled, random_search, segments,
                      sphere_instability)
from capsule import (Restricted, asphericity, describe, inverted_regions, mirror_basis, p_cb, self_intersects,
                     sphere_at_pressure, v_cb)
from landscape import (fixed_volume_triplet, relax_both_sides, saddle_search, sphere_state, states_at_pressure)
from reconfig.volume_control import locate

PAPER_EB = (1e-3, 1e-2)
V_SEARCH = {1e-3: 0.85, 1e-2: 0.70}


# ----------------------------------------------------------------------------------------------- one stiffness
def _turning_point(target, path, full):
    d = path.dVds
    k = next((i for i in range(len(d) - 1) if d[i] > 0 >= d[i + 1]), None)
    if k is None:
        return None
    pt = locate(target, path, k, lambda q, p, V, dV, dp: dV)
    return dict(V=pt["V"], p=pt["p"], E=pt["E"], q=full(pt["q"]))


def _vc(s, br2, k_turn, v_lo, v_hi):
    """V_c: where F of the lower part of branch 2 equals F of the sphere (bisection, Newton at each volume)."""
    def f(v):
        sph, up, lo = fixed_volume_triplet(s, br2, k_turn, v * s.V0)
        return lo["E"] - sph["E"], (sph, up, lo)

    a, b = v_lo, v_hi
    fa, fb = f(a)[0], f(b)[0]
    if fa * fb > 0:
        return None
    for _ in range(45):
        m = 0.5 * (a + b)
        fm = f(m)[0]
        if fm * fa > 0:
            a, fa = m, fm
        else:
            b, fb = m, fm
    v = 0.5 * (a + b)
    return v, f(v)[1]


def case(EB, N, volume=None, search=True, saddles=True, verbose=True, only_states=False):
    t0 = time.time()
    s = AxisymShell(N, EB)
    pc = p_cb(EB)
    r = dict(EB=EB, N=N, p_cb=pc, V_cb_eq36=v_cb(EB), V_cb_eq36_rounded_p=sphere_branch(round(pc, 3))["R"] ** 3)
    store = dict(s=s)
    # spherical branch at half the classical pressure against the closed form
    q = sphere_at_pressure(s, 0.5 * pc)
    cf = sphere_branch(0.5 * pc)
    r["sphere_half"] = dict(v=float(s.volume(q)) / s.V0, v_closed=cf["V"] / (4 * np.pi / 3), F=float(s.energy(q)),
                            F_closed=cf["F"])
    inst = sphere_instability(s, EB)
    store["instability_q"] = [c.pop("q") for c in inst["crossings"]]
    r["instability"] = inst
    # stable shapes at a fixed volume below V_cb from random starts
    vs = V_SEARCH.get(EB, 0.5 * (1.0 + v_cb(EB)) - 0.1)
    seeds = range(6) if search else range(1)
    # nodal noise is given in units of R0 at N = 200 and scaled with the segment length on other meridians
    hs = 200.0 / N
    R = Restricted(s, mirror_basis(s))
    if search or N == 200:
        runs = random_search(s, vs, seeds=seeds, amplitudes=(1e-4 * hs, 1e-3 * hs) if search else (),
                             smooth_amplitudes=(0.01, 0.05, 0.15) if search else (0.05,))
        runs3 = random_search(s, vs, seeds=seeds, amplitudes=(1e-3 * hs,) if search else (),
                              smooth_amplitudes=(0.05,), sub=R)
        st2, st3 = distinct_states(runs), distinct_states(runs3)
    else:
        runs, runs3, st2, st3 = [], [], [], []
    if not search and N != 200:
        # finer meridians in the refinement study: the states found at N = 200 moved to this grid and converged
        # by Newton's method at fixed volume (a random search on a fine grid adds nothing to the refinement)
        c200, st200 = case(EB, 200, search=False, saddles=False, verbose=False, only_states=True)
        from capsule import transfer
        from reconfig.volume_control import constrained_newton
        s200 = st200["s"]
        conv = []
        for x in st200["starts"]:
            q0 = transfer(s200, x["q"], s)
            q, p, *_ = constrained_newton(s, q0, x["p"], vs * s.V0, gtol=1e-9 * (N / 200) ** 2 * max(1.0, EB / 1e-3),
                                          max_iter=40)
            conv.append(dict(x, q=q, p=p, E=float(s.energy(q))))
        st2, st3 = [conv[0]], [conv[1]]
        runs = [dict(start="moved from N = 200", converged=True, n_grad=0, n_hess=0, q=conv[0]["q"], E=conv[0]["E"],
                     p=conv[0]["p"], kind="moved", amplitude=0, seed=0)]
    strip = lambda L: [{k: v for k, v in x.items() if k != "q"} for x in L]  # noqa: E731
    r["search"] = dict(v=vs, start=runs[0]["start"], nodal_rms=[1e-4 * hs, 1e-3 * hs] if search else [], runs=len(runs), converged=sum(x["converged"] for x in runs),
                       states=strip(st2), n_grad=sum(x["n_grad"] for x in runs), n_hess=sum(x["n_hess"] for x in runs),
                       failed=[{k: x[k] for k in ("kind", "amplitude", "seed")} for x in runs if not x["converged"]])
    r["search_symmetric"] = dict(runs=len(runs3), converged=sum(x["converged"] for x in runs3), states=strip(st3))
    one = min((x for x in st2 if x["label"] == "one dimple"), key=lambda x: x["E"])
    # follow the copy with the dimple at the south pole (the held pole is then the far one); same energy
    south = [x for x in runs if x["converged"] and abs(x["E"] - one["E"]) < 1e-8 * abs(one["E"])
             and inverted_regions(s, x["q"]) and inverted_regions(s, x["q"])[0][0] == 0]
    if south:
        one = dict(one, q=south[0]["q"], p=south[0]["p"])
    two = min((x for x in st3 if x["label"] == "two dimples"), key=lambda x: x["E"])
    if only_states:
        store["starts"] = [one, two]
        return r, store
    # branches 2 and 3
    out = {}
    for name, start, sub in (("b2", one, None), ("b3", two, R)):
        res = follow_dimpled(s, EB, start["q"], start["p"], sub=sub)
        br = add_indices(s, branch_arrays(s, res, sub))
        target = s if sub is None else sub
        full = (lambda y: y) if sub is None else sub.q
        tp = _turning_point(target, res["up_raw"], full)
        # the pressure extremum on the lower part (where the index under pressure control changes), located on the
        # followed path (Illinois rule on dp/ds), if the path towards small volume has one
        pext = None
        dn = res["down"]
        kx = next((i for i in range(len(dn.dpds) - 1) if dn.dpds[i] * dn.dpds[i + 1] < 0), None)
        if kx is not None:
            try:
                pt = locate(target, dn, kx, lambda q, p, V, dV, dp: dp)
                pext = dict(v=pt["V"] / s.V0, p_over_pcb=pt["p"] / pc)
            except (RuntimeError, ValueError):
                pext = None
        k_turn = int(np.argmax(br["V"]))
        asph = np.array([asphericity(s, q) for q in br["q"]])
        k_close = k_turn + int(np.argmin(asph[k_turn:]))
        si = res["self_intersection"]
        if si:
            store[name + "_contact_q"] = si.pop("q_contact")
        out[name] = dict(points=len(br["p"]), n_grad=res["n_grad"], self_intersection=si,
                         bifurcation=res.get("bifurcation"), bifurcation_rejected=res.get("bifurcation_rejected"),
                         volume_minimum=res.get("volume_minimum"),
                         p_extremum=pext,
                         turning=None if tp is None else dict({k: v for k, v in tp.items() if k != "q"},
                                                               v=tp["V"] / s.V0, p_over_pcb=tp["p"] / pc),
                         k_turn=k_turn, k_close=k_close,
                         sphere_end=dict(v=float(br["V"][k_close] / s.V0), p_over_pcb=float(br["p"][k_close] / pc),
                                         asphericity=float(asph[k_close]), last=bool(k_close == len(asph) - 1)),
                         segments=segments(br, s), message=res["up"].curve.message)
        store[name] = br
        store[name + "_turn_q"] = None if tp is None else tp["q"]
    r["branches"] = out
    # V_c and the transition state there
    b2 = out["b2"]
    vt = b2["turning"]["v"]
    v_first = inst["crossings"][0]["v"] if inst["crossings"] else 0.0     # the discrete sphere exists above this
    v_low = max(b2["sphere_end"]["v"] + 1e-3, v_first + 2e-3, vt - 0.03)
    v_top = float(store["b2"]["V"][b2["k_turn"]] / s.V0)        # the highest path point (just below the turning point)
    got = _vc(s, store["b2"], b2["k_turn"], v_low, v_top - 1e-7)
    if got is not None:
        vc, (sph, up, lo) = got
        r["V_c"] = vc
        r["at_Vc"] = dict(E_sphere=sph["E"], E_ts=up["E"], E_dimple=lo["E"], p_sphere=sph["p"], p_ts=up["p"],
                          p_dimple=lo["p"], index_sphere=[sph["index_p"], sph["index_v"]],
                          index_ts=[up["index_p"], up["index_v"]], index_dimple=[lo["index_p"], lo["index_v"]],
                          barrier=up["E"] - sph["E"], E_sphere_rest=float(sph["E"]))
        rel = relax_both_sides(s, up)
        r["at_Vc_contact"] = [bool(self_intersects(s, x["q"])) for x in (sph, up, lo)] + \
            [bool(self_intersects(s, e["q"])) for e in rel["ends"]]
        r["at_Vc"]["relax"] = dict(eigenvalue=rel["eigenvalue"],
                                   ends=[{k: e[k] for k in ("sign", "E", "index_v", "converged", "label", "n_grad")}
                                         for e in rel["ends"]])
        store["Vc_states"] = (sph, up, lo)
        if saddles:
            sph_, runs_s = saddle_search(s, vc * s.V0, seeds=range(4))
            found = []
            r["saddle_contact"] = [bool(self_intersects(s, x["q"])) for x in runs_s if x["converged"]]
            for x in runs_s:
                if not x["converged"]:
                    continue
                for f in found:
                    if abs(f["E"] - x["E"]) < 1e-8 * abs(x["E"]):
                        f["count"] += 1
                        break
                else:
                    found.append(dict(E=x["E"], index_v=x["index_v"], label=x["label"], count=1))
            r["saddle_search"] = dict(runs=len(runs_s), converged=sum(x["converged"] for x in runs_s), found=found,
                                      n_grad=[x["n_grad"] for x in runs_s],
                                      failed=[dict(seed=x["seed"], sign=x["sign"], E=x["E"], label=x["label"])
                                              for x in runs_s if not x["converged"]])
    # barriers at fixed volume, from where the upper part meets the sphere to the turning point
    va, vb = b2["sphere_end"]["v"], v_top
    vols = list(va + (vb - va) * np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995]))
    rows = []
    contact_v = []
    for v in vols:
        try:
            sph, up, lo = fixed_volume_triplet(s, store["b2"], b2["k_turn"], v * s.V0)
        except RuntimeError as e:
            rows.append(dict(v=v, error=str(e)))
            continue
        if up is None or lo is None:
            rows.append(dict(v=v, states=0))
            continue
        contact_v.extend(bool(self_intersects(s, x["q"])) for x in (sph, up, lo))
        rows.append(dict(v=v, E_sphere=sph["E"], E_ts=up["E"], E_dimple=lo["E"], forward=up["E"] - sph["E"],
                         backward=up["E"] - lo["E"], index_ts=[up["index_p"], up["index_v"]],
                         index_sphere=[sph["index_p"], sph["index_v"]], index_dimple=[lo["index_p"], lo["index_v"]]))
    r["barrier_volume"] = rows
    r["barrier_volume_contact"] = contact_v
    # the landscape panel volume (default V_c)
    if volume is not None:
        sph, up, lo = fixed_volume_triplet(s, store["b2"], b2["k_turn"], volume * s.V0)
        store["panel_states"] = (sph, up, lo)
        r["panel_volume"] = dict(v=volume, forward=None if up is None else up["E"] - sph["E"],
                                 backward=None if (up is None or lo is None) else up["E"] - lo["E"],
                                 E_sphere=None if sph is None else sph["E"], E_ts=None if up is None else up["E"],
                                 E_dimple=None if lo is None else lo["E"])
    # barrier under pressure control: the index-1 state of branch 2 nearest the sphere, against p/p_cb
    br2 = store["b2"]
    p_max = float(np.max(br2["p"][: b2["k_turn"] + 1]))          # least negative pressure on the lower part
    rows = []
    contact_p = []
    for f in (0.22, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98,
              0.99, 0.995, 0.998):
        p = f * pc
        if p > p_max:
            rows.append(dict(f=f, ts=None, note="no branch-2 state without contact at this pressure"))
            continue
        cands = [x for x in states_at_pressure(s, br2, p) if x["index_p"] == 1]
        if not cands:
            rows.append(dict(f=f, ts=None))
            continue
        ts = max(cands, key=lambda x: x["V"])
        contact_p.append(bool(self_intersects(s, ts["q"])))
        try:
            qs = sphere_at_pressure(s, p)
        except RuntimeError:
            rows.append(dict(f=f, ts=None, note="no discrete sphere at this pressure"))
            continue
        Vs, Es = float(s.volume(qs)), float(s.energy(qs))
        rows.append(dict(f=f, G_sphere=Es - p * Vs, G_ts=ts["G"], barrier=ts["G"] - (Es - p * Vs), v_ts=ts["V"] / s.V0,
                         index_ts=[ts["index_p"], ts["index_v"]], E_sphere=Es, label=ts["label"]))
    r["barrier_pressure"] = dict(p_max_over_pcb=p_max / pc, rows=rows, contact=contact_p)
    r["seconds"] = time.time() - t0
    if verbose:
        print(f"E_B = {EB:g}, N = {N}: {r['seconds']:.0f} s")
    return r, store


def run(EBs=PAPER_EB, N=200, volume=None, search=True, saddles=True):
    t0 = time.time()
    r = dict(N=N, cases={}, paper=tuple(EBs) == PAPER_EB)
    store = {}
    for EB in EBs:
        c, st = case(EB, N, volume=volume, search=search, saddles=saddles)
        r["cases"][f"{EB:g}"] = c
        store[f"{EB:g}"] = st
    r["seconds"] = time.time() - t0
    r["_store"] = store
    return r


# ----------------------------------------------------------------------------------------------- checks
def _expected():
    return tomllib.loads((HERE / "expected.toml").read_text())["expected"]


def _refinement():
    f = HERE / "results" / "refinement.json"
    return json.loads(f.read_text()) if f.exists() else None


def check(r):
    """Like-for-like checks: (name, passed, detail)."""
    exp = _expected()
    out = []
    for key, c in r["cases"].items():
        EB = c["EB"]
        tag = f"E_B~ = {EB:g}"
        sh = c["sphere_half"]
        out.append(compare(f"{tag}: discrete sphere at p = p_cb/2, F against the closed form (Eqs. 7, 31)", sh["F"],
                           sh["F_closed"], 3e-4 * (200 / c["N"]) ** 2, "second-order discretisation error "
                           "measured in verification/axisym_shell (9e-5 at N = 200), times 3", "closed form",
                           relative=True))
        # stability facts along the branches
        out += index_checks(tag, c["branches"]["b2"], c["branches"]["b3"])
        flags = (c.get("barrier_volume_contact", []) + c["barrier_pressure"].get("contact", []) + c.get("at_Vc_contact", [])
                 + c.get("saddle_contact", []))
        out.append((f"{tag}: every state used in Part 2 (sphere, transition and dimpled states of the barrier tables, "
                    "transition states at fixed pressure, ends of the relaxations, saddles found) is free of "
                    "self-contact", bool(flags) and not any(flags),
                    f"{sum(flags)} of {len(flags)} states intersect themselves (meridian and mirror image tested)"))
        av = c.get("at_Vc")
        if av:
            ends = sorted(e["label"] for e in av["relax"]["ends"])
            ends_ = av["relax"]["ends"]
            ok = (len(ends_) == 2 and ends == ["one dimple", "sphere"]
                  and all(e["converged"] and e["index_v"] == 0 for e in ends_))
            out.append((f"{tag}: relaxation from both sides of the transition state at V_c ends on the sphere and on the "
                        "dimple", ok, f"{len(ends_)} ends tested: "
                        f"{[(e['label'], round(e['E'], 10), e['index_v']) for e in ends_]}"))
            out.append(compare(f"{tag}: the two ends of the relaxation against the sphere and the dimple found on the "
                               "branches (energy)", min(e["E"] for e in av["relax"]["ends"]),
                               min(av["E_sphere"], av["E_dimple"]), 1e-9, "Newton tolerance; the same stationary "
                               "points reached by two routes", "branch states at V_c"))
        # printed numbers of the paper against values extrapolated in N (studies/refinement.py)
        ref = _refinement()
        if r["paper"] and EB in PAPER_EB:
            k = "0001" if EB == 1e-3 else "001"
            for q in ("p_cb",):
                e = exp[f"paper_{q}_{k}"]
                out.append(compare(f"{tag}: classical buckling pressure Eq. 35, p_cb (E H0/R0)", c["p_cb"], e["value"],
                                   e["tol"], e["basis"], e["source"]))
            e = exp[f"paper_Vcb_rounded_{k}"]
            out.append(compare(f"{tag}: Eq. 36 evaluated with the printed (rounded) p_cb, against the printed V_cb",
                               c["V_cb_eq36_rounded_p"], e["value"], e["tol"], e["basis"], e["source"]))
            if ref and key in ref.get("extrapolated", {}):
                x = ref["extrapolated"][key]
                for q, name in (("V_c", "critical volume V_c / V0"), ("v_si2", "branch 2 self-intersection volume / V0"),
                                ("v_si3", "branch 3 self-intersection volume / V0")):
                    spec = exp.get(f"paper_{q}_{k}")
                    if spec is None or q not in x:
                        continue
                    tol = spec["tol"] + x[q]["err"]
                    out.append(compare(f"{tag}: {name} (extrapolated in N) against the printed value", x[q]["value"],
                                       spec["value"], tol, f"{spec['basis']} ({spec['tol']:g}) plus our discretisation "
                                       f"error ({x[q]['err']:.1e}, studies/refinement.py)", spec["source"]))
    out += curve_checks(r)
    out += fig5_reversal_check(r)
    out += edge_checks(r)
    return out


def fig5_reversal_check(r):
    """The change of p/|p_cb| along the lower part of branch 2 between v = 0.48 and v = 0.15, E_B~ = 0.001: the centre
    line of the paper's red curve in Fig. 5 (mean of the two sides of its drawn outline) against ours. Tolerance:
    reading along one path, twice (for a difference) the chord error of the paper's polyline between its vertices,
    (curvature of its centre line) x (vertex spacing)^2 / 8, plus a coordinate precision of 0.004 pt."""
    import paper
    if "0.001" not in r["cases"] or not r["paper"]:
        return []
    st = r["_store"]["0.001"]
    s = st["s"]
    br = st["b2"]
    V = br["V"] / s.V0
    pp = br["p"] / abs(r["cases"]["0.001"]["p_cb"])
    kt = int(np.argmax(V))
    ours = [float(np.interp(v, V[: kt + 1], pp[: kt + 1])) for v in (0.48, 0.15)]
    key, sid = "fig5_main", "357"
    pan = paper.panel(key)
    cen = [paper.centre_line(key, sid, v, -0.21)[0] for v in (0.48, 0.15)]
    curve = [c for c in pan["curves"] if c["svg_path"] == sid][0]
    X = np.asarray(curve["x"])
    chord = []
    for v in (0.48, 0.15):
        gaps = [abs(X[i + 1] - X[i]) for i in range(len(X) - 1) if (X[i] - v) * (X[i + 1] - v) <= 0]
        h = 0.05
        c2 = (paper.centre_line(key, sid, v + h, -0.21)[0] - 2 * paper.centre_line(key, sid, v, -0.21)[0]
              + paper.centre_line(key, sid, max(v - h, 0.148), -0.21)[0]) / h ** 2
        chord.append(abs(c2) * max(gaps) ** 2 / 8)
    prec = 0.004 / pan["pt_per_y"]
    tol = 2 * (max(chord) + prec)
    return [compare("Fig. 5: change of p/|p_cb| along branch 2 from v = 0.48 to v = 0.15 (E_B~ = 0.001, N = "
                    f"{r['N']}), ours against the centre line of the paper's curve (paper {cen[0]:.5f} and {cen[1]:.5f}, "
                    f"ours {ours[0]:.5f} and {ours[1]:.5f})", ours[1] - ours[0], cen[1] - cen[0], tol,
                    f"reading along one path: twice (chord error of the paper's polyline {max(chord):.1e} + coordinate "
                    f"precision {prec:.1e})", "Fig. 5, red curve (svg path 357)", percent=False)]


TABLE2 = {"0.9": (0.73, 0.246), "0.8": (0.63, 0.236), "0.75": (0.59, 0.229), "0.67": (0.54, 0.221), "0.5": (0.50, 0.217)}


def _edge():
    f = HERE / "results" / "edge_curvature.json"
    return json.loads(f.read_text()) if f.exists() else None


def edge_checks(r):
    """Fig. 11: our 1/kappa_edge at V = 0.8 V0 against the paper's dots (results/edge_curvature.json, N = 800)."""
    import paper
    out = []
    d = _edge()
    if not (r["paper"] and d and "800" in d):
        return out
    dots = paper.readings()["fig11"]
    E, y = np.array(dots["EB"]), np.array(dots["inv_kappa"])
    at_axes = np.array(dots.get("at_axes", [False] * len(E)))
    for N in ("800", "400"):
        rows = d[N]["volumes"]["0.8"]["rows"]
        Eo = np.array([x["EB"] for x in rows])
        yo = np.array([x["inv_kappa"] for x in rows])
        yi = 10 ** np.interp(np.log10(E), np.log10(Eo), np.log10(yo))
        # the 15 dots at the lower left corner touch the axes, which clip them; they are reported apart
        m = (E <= 0.004) & ~at_axes
        rel = yi[m] / y[m] - 1
        j = int(np.argmax(np.abs(rel)))
        if N == "800":
            disc = _edge_disc(d)
            out.append(compare(f"Fig. 11: our 1/kappa_edge at V = 0.8 V0 (N = 800) against the paper's dots, largest relative "
                               f"difference over {m.sum()} dots with E_B~ <= 0.004 (at E_B~ = {E[m][j]:.3g})", rel[j], 0.0,
                               0.002 + disc, f"reading of the dots (0.1 pt, 0.2 %) plus our discretisation ({disc:.1e}, "
                               "N = 400 against N = 800)", "Fig. 11 dots (paper_readings.toml)", percent=False))
    return out


def _edge_disc(d):
    r8 = {round(np.log10(x["EB"]), 3): x["inv_kappa"] for x in d["800"]["volumes"]["0.8"]["rows"] if x["EB"] <= 0.004}
    r4 = {round(np.log10(x["EB"]), 3): x["inv_kappa"] for x in d["400"]["volumes"]["0.8"]["rows"] if x["EB"] <= 0.004}
    common = set(r8) & set(r4)
    return max(abs(r8[k] / r4[k] - 1) for k in common) if common else 0.0


def _points_with_index(segments, k_lo, k_hi, comp, want):
    """Number of branch points k in [k_lo, k_hi] (segments give a constant index over k0..k1) and how many of them
    have index component ``comp`` (0: pressure control, 1: volume control) equal to ``want``."""
    n = good = 0
    for g in segments:
        a, b = max(g["k0"], k_lo), min(g["k1"], k_hi)
        if b >= a:
            n += b - a + 1
            good += (b - a + 1) if g["index"][comp] == want else 0
    return n, good


def index_checks(tag, b2, b3):
    """Stability facts along branches 2 and 3, tested point by point. Rule at a turning point (largest volume): the
    path points within one step of it, k_turn - 1 .. k_turn + 1, are not tested, because the index changes there and
    the located turning point lies between path points. Every check fails when it has no point to test."""
    out = []
    for name, br, lo_want, label in (("branch 2", b2, 0, "stable under volume control (index 0)"),
                                     ("branch 3", b3, 1, "of index 1 under volume control (one dimple grows at the cost "
                                                         "of the other)")):
        kt = br["k_turn"]
        last = max(g["k1"] for g in br["segments"]) if br["segments"] else -1
        n, good = _points_with_index(br["segments"], 0, kt - 2, 1, lo_want)
        out.append((f"{tag}: lower part of {name} is {label}", n > 0 and good == n,
                    f"{good} of {n} path points below the turning point (k < {kt - 1}) have it"))
        if name == "branch 2":
            n, good = _points_with_index(br["segments"], kt + 2, last, 1, 1)
            out.append((f"{tag}: upper part of branch 2 has index 1 under volume control (a transition state at fixed "
                        "volume)", n > 0 and good == n,
                        f"{good} of {n} path points beyond the turning point (k > {kt + 1}) have it"))
    return out


def curve_checks(r):
    """The paper's curves (Figs. 4 to 9, read from the vector graphics) against ours."""
    import paper
    out = []
    rc = {x["panel"]: x for x in paper.reading_check()}
    for key, x in rc.items():
        pan = paper.panel(key)
        tol = 0.6 if "main" in key else 0.2
        out.append(compare(f"reading of the paper's figures: branch 1 of {key} against the closed form (largest distance, "
                           "pt on the page)", x["max_pt"], 0.0, tol, "half the drawn line width (0.22 pt) plus the "
                           "outline of filled lines (0.4 pt) in the main panels; 0.2 pt in the insets",
                           "Eqs. 31-34", percent=False, unit="pt"))
    if not r["paper"]:
        return out
    for row in curve_table(r):
        if row.get("max_pt") is None:
            continue
        beyond = f"; {row['n_beyond']} of our points lie beyond the paper's drawn data" if row.get("n_beyond") else ""
        out.append(compare(f"{row['fig']} {row['panel']}: our {row['what']} against the paper's (largest distance of "
                           f"{row['n']} points of ours from its curve, pt on the page, at x = {row['at_x']:.4g}{beyond})",
                           row["max_pt"], 0.0, row["tol_pt"], row["basis"], f"Fig. {row['fig'][3:]} ({row['panel']})",
                           percent=False, unit="pt"))
    return out


def _fig_curves(c, st):
    """Our curves in the coordinates of the paper's figures: dict kind -> family -> list of (X, Y)."""
    s = st["s"]
    pc = abs(c["p_cb"])
    out = {"FV": {}, "pV": {}, "Gp": {}}
    import paper
    ends = paper.readings().get("branch_ends", {})
    tag = "0001" if c["EB"] == 1e-3 else "001"
    for name, fam in (("b2", "red"), ("b3", "green")):
        br = st[name]
        v = br["V"] / s.V0
        # compare only where the paper computed this branch (its solid line); our extension is reported apart
        end = ends.get(f"{name}_{tag}", {}).get("value", 0.0)
        m = v >= end
        G = br["E"] - br["p"] * br["V"]
        out["FV"][fam] = (v[m], br["E"][m])
        out["pV"][fam] = (v[m], br["p"][m] / pc)
        out["Gp"][fam] = (br["p"][m] / pc, G[m])
    return out


FIG_OF = {("FV", 1e-3): "fig4", ("pV", 1e-3): "fig5", ("Gp", 1e-3): "fig6", ("FV", 1e-2): "fig7", ("pV", 1e-2): "fig8",
          ("Gp", 1e-2): "fig9"}


def curve_table(r):
    """Our branches 2 and 3 against the paper's curves of the same colour, panel by panel, distances on the page
    in pt. Main measure: from each of our points to the nearest of the paper's solid curves of that colour, for our
    points inside the frame and within the range the paper drew (points nearest to where the paper's data stop are
    counted apart). Second measure, for information: from each point the paper drew (within the volume range of our
    branch) to our curve, points farther than 3 pt counted apart (other branches of the same colour)."""
    import paper
    rows = []
    rc = {x["panel"]: x["max_pt"] for x in paper.reading_check()}
    for key, c in r["cases"].items():
        if c["EB"] not in PAPER_EB:
            continue
        cur = _fig_curves(c, r["_store"][key])
        for kind, fams in cur.items():
            fig = FIG_OF[(kind, c["EB"])]
            for pname in [k for k in paper.readings()["panels"] if k.startswith(fig + "_")]:
                for fam, (X, Y) in fams.items():
                    t = np.linspace(0, len(X) - 1, 20 * len(X))
                    Xd, Yd = np.interp(t, np.arange(len(X)), X), np.interp(t, np.arange(len(Y)), Y)
                    fwd = paper.compare_curve(pname, fam, Xd, Yd)
                    rev = paper.compare_reverse(pname, fam, Xd, Yd)
                    what = {"red": "branch 2", "green": "branch 3"}[fam]
                    row = dict(fig=fig, panel=pname.split("_", 1)[1], what=what, max_pt=None)
                    if fwd is not None:
                        read = max(rc.get(pname, 0.6), 0.25)
                        row.update(n=fwd["n"], n_beyond=fwd["n_outside_paper"], max_pt=fwd["max_pt"],
                                   mean_pt=fwd["mean_pt"], at_x=fwd["at_x"], at_y=fwd["at_y"], max_in_y=fwd["max_in_y"],
                                   x_ours=fwd["x_ours"], x_paper=fwd["x_paper"], tol_pt=read + 0.25,
                                   basis=f"reading accuracy of this panel ({read:.2f} pt, branch-1 check) plus 0.25 pt for "
                                         "the half width of the drawn line and our discretisation at N = 200")
                    if rev is not None and rev.get("n"):
                        row.update(rev_max_pt=rev["max_pt"], rev_n=rev["n"], rev_far=rev["n_far"])
                    rows.append(row)
    return rows


def differences(r):
    """Comparisons that are not like for like, reported without PASS or FAIL."""
    exp = _expected()
    out = []
    if not r["paper"]:
        return out
    d = _edge()
    if d and "800" in d:
        import paper
        dots = paper.readings()["fig11"]
        E, y = np.array(dots["EB"]), np.array(dots["inv_kappa"])
        m = E <= 0.004
        b, a = np.polyfit(np.log10(E[m]), np.log10(y[m]), 1)
        out.append(difference("Fig. 11: exponent of a least-squares fit to the paper's own dots (E_B~ <= 0.004) against "
                              "the printed exponent (Eq. 37)", b, 0.2356, "the set of shapes and the weights of the "
                              "paper's fit are not given; the dots are read from the figure", "Eq. 37, Fig. 11"))
        out.append(difference("Fig. 11: prefactor of that fit against the printed prefactor", 10 ** a, 0.946,
                              "as above", "Fig. 11 legend"))
        at_axes = np.array(dots.get("at_axes", [False] * len(E)))
        rows = d["800"]["volumes"]["0.8"]["rows"]
        Eo = np.array([x["EB"] for x in rows])
        yo = np.array([x["inv_kappa"] for x in rows])
        ks = np.nonzero(at_axes)[0]
        if len(ks):
            yi = 10 ** np.interp(np.log10(E[ks]), np.log10(Eo), np.log10(yo))
            rel = yi / y[ks] - 1
            j = int(np.argmax(np.abs(rel)))
            out.append(difference(f"Fig. 11: 1/kappa_edge at E_B~ = {E[ks[j]]:.4g} (N = 800), of the {len(ks)} dots that "
                                  "touch the axes (not in the check) the one farthest from ours", yi[j], y[ks[j]],
                                  f"the frame clips these dots at the lower left corner (E_B~ {E[ks].min():.4g} to "
                                  f"{E[ks].max():.4g}), so their centres are less certain; over them the relative "
                                  f"difference runs from {rel.min():+.4f} to {rel.max():+.4f}", "Fig. 11 dots"))
        for v, (cp, bp) in TABLE2.items():
            fits = d["800"]["volumes"][v]["fits"]
            f0 = fits["paper range 1.5e-5 to 0.004"]
            cs = [f["c"] for f in fits.values()]
            bs = [f["b"] for f in fits.values()]
            end = d["800"]["volumes"][v]["rows"][-1]["EB"]
            note = (f"the paper does not give the fitted range for v != 0.8; over the five ranges tried c runs from "
                    f"{min(cs):.3f} to {max(cs):.3f} and b from {min(bs):.4f} to {max(bs):.4f}; the one-dimple state "
                    f"at this volume ends at E_B~ = {end:.4g}")
            out.append(difference(f"Table II, v = {v}: prefactor c (fit over E_B~ 1.5e-5 to 0.004, N = 800)", f0["c"], cp,
                                  note, "Table II"))
            out.append(difference(f"Table II, v = {v}: exponent b (same fit)", f0["b"], bp, note, "Table II"))
    for key, c in r["cases"].items():
        EB = c["EB"]
        k = "0001" if EB == 1e-3 else "001"
        e = exp[f"paper_Vcb_{k}"]
        out.append(difference(f"E_B~ = {EB:g}: V_cb from Eq. 36 with the exact p_cb against the printed value",
                              c["V_cb_eq36"], e["value"], e["differs"], e["source"]))
        first = c["instability"]["crossings"][0] if c["instability"]["crossings"] else None
        if first:
            out.append(difference(f"E_B~ = {EB:g}: pressure where the discrete sphere (N = {c['N']}) first loses "
                                  f"stability (mode l = {first['l']}), p/p_cb, against Eq. 35", first["p_over_pcb"], 1.0,
                                  "Eq. 35 minimises over a continuous wavenumber; a closed sphere has whole-number "
                                  "modes (verification/axisym_shell, modal.py)", "Eq. 35"))
        import paper
        ends = paper.readings().get("branch_ends", {})
        for name, what in (("b2", "branch 2"), ("b3", "branch 3")):
            e = ends.get(f"{name}_{k}")
            si = c["branches"][name]["self_intersection"]
            if e and si:
                out.append(difference(f"E_B~ = {EB:g}: smallest volume of {what} without contact: ours (first self-contact, "
                                      f"N = {c['N']}) against the end of the paper's solid line", si["V_last_clear"],
                                      e["value"], "the paper's line ends where its computation stopped (read from the "
                                      "figure); below it the paper draws a dashed line", e["what"]))
        for m, q in ((f"fig{4 if EB == 1e-3 else 7}_inset_Vc_line", "V_c"),):
            import paper
            if "V_c" in c:
                out.append(difference(f"E_B~ = {EB:g}: V_c (N = {c['N']}) against the line marked V_c in the inset of "
                                      f"Fig. {4 if EB == 1e-3 else 7}", c["V_c"], paper.marker(m),
                                      "a reading of the authors' marker line, not a printed number; our N = "
                                      f"{c['N']} value, not extrapolated", "paper_readings.toml"))
    return out


def bk2019_barrier(x, EB):
    """Axisymmetric energy barrier of a pressurised spherical shell in nonlinear shallow-shell theory, the
    interpolation formula (73) of L. Baumgarten and J. Kierfeld, Phys. Rev. E 99, 022803 (2019), arXiv:1808.10183:
    E_B = 2 pi Y R0^2 gamma^(-3/2) f_p(p/p_c), gamma = Y R0^2/kappa = 1/E_B~, p_c = 4 sqrt(Y kappa)/R0^2 (their Eqs.
    1, 2, 6, 72, 73), in units of E H0 R0^2 (Y = E H0)."""
    a3, a2, a1, a0 = 0.83370854 ** 4 / 3.0, -0.0168, 1.653, 1.951
    b32, b2 = 128.0 * np.sqrt(2.0) / (81.0 * np.pi), 3.794
    first = a3 / x ** 3 + a2 / x ** 2 + a1 / x + a0 + (1.0 - (a3 + a2 + a1 + a0)) * x
    second = b32 * (1 - x) ** 1.5 + b2 * (1 - x) ** 2 + (1.0 - b32 - b2) * (1 - x) ** 2.5
    return 2.0 * np.pi * EB ** 1.5 * first * second


def published_barrier_differences(r):
    """Our barrier at fixed pressure, extrapolated in N (studies/refinement.py; N = 200 if missing), beside the
    shallow-shell barrier of Baumgarten and Kierfeld (2019)."""
    out = []
    ref = _refinement() or {}
    for key, c in r["cases"].items():
        ext = ref.get("extrapolated", {}).get(key, {})
        for row in c["barrier_pressure"]["rows"]:
            if row.get("barrier") is None or row["f"] not in (0.22, 0.25, 0.3, 0.5, 0.7, 0.9, 0.99):
                continue
            e = ext.get(f"bp_{row['f']:g}")
            val, how = (e["value"], f"extrapolated in N, +- {e['err']:.1e}") if e else (row["barrier"], f"N = {c['N']}")
            out.append(difference(f"E_B~ = {key}: barrier at fixed pressure p/p_cb = {row['f']} ({how}) against the "
                                  "shallow-shell barrier of Baumgarten and Kierfeld 2019", val,
                                  bk2019_barrier(row["f"], c["EB"]),
                                  "their model is nonlinear shallow-shell theory in the thin limit (a dimple on an "
                                  "unbounded shallow cap, continuous wave spectrum) and their value is the interpolation "
                                  "(73) of their numerical data; ours is the closed sphere of the 2011 theory at "
                                  f"gamma = 1/E_B~ = {1 / c['EB']:g}; both axisymmetric, both with p_c from Eq. 35",
                                  "arXiv:1808.10183, Eqs. 6, 72, 73"))
    return out


# ----------------------------------------------------------------------------------------------- output
def summary(r):
    return {k: v for k, v in r.items() if k != "_store"}


def _json(obj):
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(f"{float(obj):.10g}")
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json(obj.tolist())
    return obj


def save_states(r, path):
    """The branch curves (V, p, E, indices) and a few shapes for the figures, compact."""
    np.savez_compressed(path, **state_arrays(r))


def state_arrays(r):
    arr = {}
    for key, st in r["_store"].items():
        s = st["s"]
        for name in ("b2", "b3"):
            br = st[name]
            for f in ("V", "p", "E", "index_p", "index_v"):
                arr[f"{key}_{name}_{f}"] = br[f]
            idx = np.unique(np.linspace(0, len(br["p"]) - 1, 40).astype(int))
            arr[f"{key}_{name}_shape_idx"] = idx
            arr[f"{key}_{name}_shapes"] = np.array([np.concatenate(s.shape(br["q"][i])) for i in idx], dtype=np.float32)
        if "Vc_states" in st:
            arr[f"{key}_Vc_shapes"] = np.array([np.concatenate(s.shape(x["q"])) for x in st["Vc_states"]])
            arr[f"{key}_Vc_E"] = np.array([x["E"] for x in st["Vc_states"]])
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--EB", type=float, help="one other reduced bending stiffness E_B/(E H0 R0^2)")
    ap.add_argument("--N", type=int, default=200, help="segments per meridian")
    ap.add_argument("--volume", type=float, help="fixed volume V/V0 of the landscape panel (default V_c)")
    ap.add_argument("--quick", action="store_true", help="one random start per kind, no saddle search")
    a = ap.parse_args()
    EBs = (a.EB,) if a.EB else PAPER_EB
    r = run(EBs, N=a.N, volume=a.volume, search=not a.quick, saddles=not a.quick)
    for key, c in r["cases"].items():
        print(f"--- E_B~ = {key}, N = {c['N']}")
        print(f"  p_cb = {c['p_cb']:.5f}, V_cb (Eq. 36) = {c['V_cb_eq36']:.5f}")
        for x in c["instability"]["crossings"]:
            print(f"  sphere: negative eigenvalue {x['count']} appears at p/p_cb = {x['p_over_pcb']:.5f}, v = {x['v']:.5f}, "
                  f"mode l = {x['l']}; folds of the discrete branch 1 at p/p_cb {np.round(c['instability']['folds_over_pcb'], 5).tolist()}")
        sr = c["search"]
        print(f"  random starts at v = {sr['v']}: {sr['converged']}/{sr['runs']} converged -> "
              + "; ".join(f"{x['label']} E = {x['E']:.7f} (index {x['index_v']}, {x['count']} runs)" for x in sr["states"]))
        print("  symmetric starts: " + "; ".join(f"{x['label']} E = {x['E']:.7f} (index in the full model {x['index_v']}, "
                                                 f"{x['count']} runs)" for x in c["search_symmetric"]["states"]))
        for name in ("b2", "b3"):
            b = c["branches"][name]
            si = b["self_intersection"]
            print(f"  {name}: self-intersection between v = {si['V_first_crossing']:.5f} and {si['V_last_clear']:.5f}; "
                  f"turning point v = {b['turning']['v']:.6f} at p/p_cb = {b['turning']['p_over_pcb']:.4f}; "
                  f"nearest the sphere at v = {b['sphere_end']['v']:.5f}, p/p_cb = {b['sphere_end']['p_over_pcb']:.4f} "
                  f"(asphericity {b['sphere_end']['asphericity']:.1e})")
            if b.get("bifurcation"):
                bf = b["bifurcation"]
                print(f"     meets the sphere (asymmetry extrapolated to zero) at v = {bf['v']:.5f}, p/p_cb = {bf['p_over_pcb']:.5f}")
            elif b.get("bifurcation_rejected"):
                bj = b["bifurcation_rejected"]
                print(f"     where it meets the sphere: not determined (the refined path ends on a top-down symmetric shape "
                      f"that is not the sphere, asphericity {bj['symmetric_end_asphericity']:.1e}, after an asymmetry of "
                      f"{bj['last_asymmetry']:.1e} at its last asymmetric point; the closest approach is given above)")
            for g in b["segments"]:
                print(f"     index (pressure, volume) = {tuple(g['index'])} for v {g['v0']:.4f} to {g['v1']:.4f}")
        if "V_c" in c:
            av = c["at_Vc"]
            print(f"  V_c = {c['V_c']:.6f}; barrier at V_c = {av['barrier']:.4e} E H0 R0^2 "
                  f"({av['barrier'] / av['E_sphere']:.3f} of the sphere's energy); TS index {av['index_ts']}")
        if "panel_volume" in c:
            pv = c["panel_volume"]
            fm = lambda x: "-" if x is None else f"{x:.6e}"  # noqa: E731
            miss = [n for n, k in (("sphere", "E_sphere"), ("transition state", "E_ts"), ("dimpled state", "E_dimple"))
                    if pv.get(k) is None]
            print(f"  at v = {pv['v']}: energies sphere {fm(pv.get('E_sphere'))}, transition state {fm(pv.get('E_ts'))}, "
                  f"dimpled state {fm(pv.get('E_dimple'))}; barrier out of the sphere {fm(pv['forward'])}, out of the "
                  f"dimple {fm(pv['backward'])}" + (f" (no {', no '.join(miss)} at this volume)" if miss else ""))
        bp = c["barrier_pressure"]
        print("  barrier under pressure control: " + ", ".join(f"{x['f']}: {x['barrier']:.3e}" for x in bp["rows"]
                                                              if x.get("barrier") is not None))
    print(f"run time {r['seconds']:.0f} s")
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    diffs = differences(r) + (published_barrier_differences(r) if r["paper"] else [])
    if diffs:
        print("differences reported without PASS or FAIL (not like for like):")
        for name, detail in diffs:
            print(f"  {name}: {detail}")
    (HERE / "results").mkdir(exist_ok=True)
    tag = "paper" if r["paper"] else f"EB{a.EB:g}"
    tag += f"_N{a.N}"
    if a.volume is not None:
        tag += f"_v{a.volume:g}"
    (HERE / "results" / f"run_{tag}.json").write_text(json.dumps(_json(summary(r)), indent=1))
    save_states(r, HERE / "results" / f"states_{tag}.npz")
    if a.plot:
        import figures
        folder = figures.main(json.loads(json.dumps(_json(summary(r)))), state_arrays(r), tag)
        print(f"figures written to {folder.relative_to(HERE.parent.parent) if folder != HERE else 'the example folder'}")
    failed = [n for n, ok, _ in results if not ok]
    print(f"checks: {len(results)}, failed: {len(failed)}")
    for n in failed:
        print(f"  failed: {n}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
