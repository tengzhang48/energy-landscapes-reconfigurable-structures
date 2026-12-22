"""Meta-ribbon: a ring folded by in-plane kinks and out-of-plane creases, as the Gingold discrete shell.

    python examples/meta_ribbon/run.py                    # model checks (about 15 s) + stored results, with checks
    python examples/meta_ribbon/run.py --phi 90           # the creased ring (8 creases) at another crease angle
    python examples/meta_ribbon/run.py --creases 6        # the same picture with 6 creases (no jump)
    python examples/meta_ribbon/run.py --cut psi60        # one cut of Fig. 4 (kinks and creases together)
    python examples/meta_ribbon/run.py --plot             # figures from the stored results

Source: W. Huang, T. Yu, K. J. Hsia, S. Adriaenssens, M. Liu, Integration of kinks and creases enables tunable
folding in meta-ribbons, Matter 7, 3007-3023 (2024), doi:10.1016/j.matt.2024.04.031. The paper's model is a
discrete elastic rod; here the ring is the repository's shell (reconfig.models.gingold_shell) with near-equilateral
triangles, ghost rows at the free edges and rigid creases (ring.py, SETUP.md). Energies are the paper's normalised
energy (energy x l / GJ with l = 1).

run() makes the model checks that take seconds (zero-energy shapes, the cylindrical band) and reads the results of
the studies in studies/ (sweeps, branches with their stability index, transition states and barriers, the held
path of Fig. 6, the methods side by side), stored in results/. check() returns the like-for-like checks (this
model against itself or its own exact cases); differences() the comparisons with the paper, which are not like for
like (another model), without PASS or FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from reconfig.checks import compare, difference  # noqa: E402

RES = HERE / "results"


def load(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def model_checks(log=print):
    """Exact zero-energy shapes and the band, computed now (about 15 s on one core)."""
    from ring import Ring
    out = {}
    t0 = time.time()
    R = Ring("kinks", 8, start="band")
    for turns, key in ((1, "octagon"), (3, "star")):
        phi, X, gap = R.rigid_polygon(2 * np.pi * turns / 8, turns)
        x = R.x_of(X)
        out[key] = dict(E=R.shell_E(x, 2 * np.pi * turns / 8, 0.0), gap=gap)
    Rb = Ring("both", 8, start="band")
    psi = np.deg2rad(30.0)
    phi, X, gap = Rb.rigid_polygon(psi, 1)
    out["rigid_30"] = dict(phi_deg=float(np.rad2deg(phi)), E=Rb.shell_E(Rb.x_of(X), psi, phi), gap=gap)
    from reconfig.jax.newton import newton_minimize
    import jax.numpy as jnp
    r = newton_minimize(R.energy, R.x_of(R.X_band), R.plan, args=(jnp.float64(0.0), jnp.float64(0.0)), gtol=1e-6,
                        radius=1e-3, max_steps=60)
    out["band"] = dict(E=R.shell_E(r.x, 0.0, 0.0), converged=bool(r.converged), index=int(R.index(r.x, 0.0, 0.0)))
    out["seconds"] = time.time() - t0
    log(f"model checks: octagon E {out['octagon']['E']:.1e}, star E {out['star']['E']:.1e}, rigid meta-ribbon at "
        f"psi = 30 deg, phi = {out['rigid_30']['phi_deg']:.3f} deg E {out['rigid_30']['E']:.1e}, band E "
        f"{out['band']['E']:.5f} ({out['seconds']:.0f} s)")
    return out


RESULT_NAMES = ("sweep_creases_N8", "sweep_creases_N6", "sweep_kinks_N8", "branches_creases_N6", "crease_ts_N8",
                "folded_N8", "folded_N8_W200", "bisect_folded_N8_down", "kink_branch_N8", "kink_branch_N8_sides",
                "kink_branch_N8_sides_cont",
                "rolling_kinks_N8", "switch_kinks_N8_A", "switch_creases_N8_folds", "methods_kinks_N8",
                "methods_creases_N8", "corner_energy_N8", "ghost_check_kinks_N8", "crease_table_N8", "model_checks",
                "width_check_N8_W200", "bisect_folded_N8_W200_down",
                "cut_phi60", "cut_phi120", "cut_psi60", "cut_psi120", "cut_phi120_sweep")


def _at(lam_deg, E, deg):
    lam_deg, E = np.asarray(lam_deg, float), np.asarray(E, float)
    o = np.argsort(lam_deg)
    if deg < lam_deg.min() - 1e-9 or deg > lam_deg.max() + 1e-9:
        return None
    return float(np.interp(deg, lam_deg[o], E[o]))


def crease_landscape(res, N=8):
    """The creased ring's branches: unfolded (stable), the fold where it ends, the branch of transition states that
    returns from the fold, the folded branch (stable part), and the barriers along the transition states."""
    sw, ts, fo = res.get(f"sweep_creases_N{N}"), res.get(f"crease_ts_N{N}"), res.get(f"folded_N{N}")
    if not (sw and ts and fo):
        return None
    lamA = [np.rad2deg(r["phi"]) for r in sw["records"]] + list(np.rad2deg(ts["A"]["lam"]))
    EA = [r["E"] for r in sw["records"]] + list(ts["A"]["E"])
    out = dict()
    fb = ts["A"].get("fold_branch")
    if fb:
        lam, E, idx = np.rad2deg(np.asarray(fb["lam"])), np.asarray(fb["E"]), np.asarray(fb["index"])
        folds = [f for f in fb["folds"] if f["located"]]
        if folds:
            out["fold"] = dict(phi=float(np.rad2deg(folds[0]["lam"])), E_total=folds[0]["energy"],
                               index=folds[0]["index"])
        k_turn = int(np.argmax(lam))
        lamA += list(lam[:k_turn + 1][idx[:k_turn + 1] == 0])
        EA += list(E[:k_turn + 1][idx[:k_turn + 1] == 0])
        ts_mask = (np.arange(len(lam)) > k_turn) & (idx == 1)
        out["ts"] = dict(phi=lam[ts_mask].tolist(), E=E[ts_mask].tolist())
    o = np.argsort(lamA)
    out["unfolded"] = dict(phi=np.asarray(lamA)[o].tolist(), E=np.asarray(EA)[o].tolist())
    d, u = fo["down"], fo["up"]
    lamB = np.rad2deg(np.concatenate([d["lam"], u["lam"]]))
    EB = np.concatenate([d["E"], u["E"]])
    iB = np.concatenate([d["index"], u["index"]])
    o = np.argsort(lamB)
    out["folded"] = dict(phi=lamB[o][iB[o] == 0].tolist(), E=EB[o][iB[o] == 0].tolist(),
                         anchor_phi=float(np.rad2deg(fo["phi_star"])), anchor_E=fo["anchor"]["E"])
    out["folded_all"] = dict(phi=lamB[o].tolist(), E=EB[o].tolist(), index=iB[o].tolist())
    idx = np.asarray(d["index"])
    ch = [i for i in range(1, len(idx)) if idx[i - 1] == 0 and idx[i] > 0]
    if ch:
        out["folded_end"] = dict(phi_bracket=[float(np.rad2deg(d["lam"][ch[0]])), float(np.rad2deg(d["lam"][ch[0] - 1]))],
                                 index_after=int(idx[ch[0]]))
    if "ts" in out and out["ts"]["phi"]:
        t = np.asarray(out["ts"]["phi"])
        Et = np.asarray(out["ts"]["E"])
        Ea = np.array([_at(out["unfolded"]["phi"], out["unfolded"]["E"], x) or np.nan for x in t])
        Eb = np.array([_at(out["folded"]["phi"], out["folded"]["E"], x) or np.nan for x in t])
        out["barrier_unfolded_to_folded"] = (Et - Ea).tolist()
        out["barrier_folded_to_unfolded"] = (Et - Eb).tolist()
    return out


def kink_landscape(res):
    """The kinked ring (8 kinks): the dome side from the sweep (psi < 45 deg); above 45 deg the two orientations of
    the saddle from the branches: peaks at side midpoints (stable) and peaks at kinks (two copies one side apart);
    and the barrier between them, E(peaks at kinks) - E(peaks at sides)."""
    sw, ks, kb = res.get("sweep_kinks_N8"), res.get("kink_branch_N8_sides"), res.get("kink_branch_N8")
    out = {}
    if sw:
        rec = [q for q in sw["records"] if q["psi"] < np.deg2rad(45.0)]
        out["dome"] = dict(psi=[float(np.rad2deg(q["psi"])) for q in rec], E=[q["E"] for q in rec],
                           index=[q["index"] for q in rec])
    st = (ks or {}).get("one_turn", {}).get("branches", {}).get("mode2")
    if st:
        out["stable"] = dict(psi=np.rad2deg(st["lam"]).tolist(), E=list(st["E"]), index=list(st["index"]),
                             folds=[float(np.rad2deg(f["lam"])) for f in st["folds"]], message=st["message"])
        cont = (res.get("kink_branch_N8_sides_cont") or {}).get("branch")
        if cont:                                   # the same branch continued from its last point
            out["stable"]["psi"] += np.rad2deg(cont["lam"][1:]).tolist()
            out["stable"]["E"] += list(cont["E"][1:])
            out["stable"]["index"] += list(cont["index"][1:])
            out["stable"]["folds"] += [float(np.rad2deg(f["lam"])) for f in cont["folds"]]
            out["stable"]["message"] = cont["message"]
    for m in ("mode0", "mode1"):
        b = (kb or {}).get("one_turn", {}).get("branches", {}).get(m)
        if b:
            out[f"kink_peaked_{m}"] = dict(psi=np.rad2deg(b["lam"]).tolist(), E=b["E"], index=b["index"],
                                           folds=[float(np.rad2deg(f["lam"])) for f in b["folds"]])
    if "stable" in out and "kink_peaked_mode0" in out:
        t, s_ = out["kink_peaked_mode0"], out["stable"]
        out["barrier"] = {}
        for d in (50, 60, 70, 80, 90, 100, 110, 120, 130):
            et, es = _at(t["psi"], t["E"], d), _at(s_["psi"], s_["E"], d)
            if et is not None and es is not None:
                out["barrier"][d] = et - es
    return out


CUTS = {"phi60": ("psi", 60.0, "fig4B_phi60", None), "phi120": ("psi", 120.0, "fig4C_phi120", "fig4C_jump"),
        "psi60": ("phi", 60.0, "fig4D_psi60", "fig4D_jump"), "psi120": ("phi", 120.0, "fig4E_psi120", None)}


def held_passages(sc):
    """Passages of the held path between two successive minima of E along it: (E highest, F there, d there). A
    passage whose highest point has F = dE/dd = 0 goes over an equilibrium of the free ring; one whose highest point
    is where d turns round (F not zero) is not."""
    d, E, F = (np.asarray(sc["path"][k]) for k in ("d", "E", "F"))
    loc = [i for i in range(1, len(E) - 1) if E[i] <= E[i - 1] and E[i] <= E[i + 1]]
    out = []
    for a, b in zip(loc[:-1], loc[1:]):
        j = a + int(np.argmax(E[a:b + 1]))
        out.append((float(E[j]), float(F[j]), float(d[j])))
    return out


def stable_runs(cut, with_names=False):
    """The stable parts (index 0) of every branch of a cut: [(lam_deg, E)] with lam increasing, one per run (with
    the name of the start as a third item if ``with_names``)."""
    runs = []
    for nm, brs in cut["branches"].items():
        if not isinstance(brs, dict) or "segments" not in brs:
            continue                                   # (psi0_phi_up: the start, at psi = 0, not on the cut)
        for seg in brs["segments"]:
            lam, E, idx = np.rad2deg(np.asarray(seg["lam"])), np.asarray(seg["E"]), np.asarray(seg["index"])
            start = None
            for k in range(len(lam) + 1):
                if k < len(lam) and idx[k] == 0:
                    start = k if start is None else start
                elif start is not None:
                    if k - start >= 2:
                        o = np.argsort(lam[start:k])
                        # does the run stop because the continuation stopped (not at a fold or a change of index)?
                        stopped = k == len(lam) and not seg["message"].startswith("left the control range")
                        top = lam[k - 1] >= lam[start]
                        runs.append((lam[start:k][o], E[start:k][o]) +
                                    ((nm, seg["message"] if (stopped and top) else "") if with_names else ()))
                    start = None
    return runs


def _E_at(run, lam):
    """E of a stable run at lam, extrapolated linearly from its first or last two points outside its range."""
    x, y = run
    if lam < x[0] and len(x) > 1:
        return float(y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (lam - x[0]))
    if lam > x[-1] and len(x) > 1:
        return float(y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (lam - x[-1]))
    return float(np.interp(lam, x, y))


def cut_path(cut, lam_top=160.0, tol_E=0.5, gap=3.0):
    """The shapes reached when the swept angle is raised from 0, as in the paper: start on the stable run that
    reaches the smallest angle, follow it; where it ends, continue on a stable run that starts there (within
    ``gap`` deg, the spacing of continuation points) with the same energy (within ``tol_E``: a pitchfork that keeps
    the shape continuous), else jump to the lowest stable run present there. Returns the path (lam, E) and the
    jumps [(lam, E before, E after)]."""
    named = stable_runs(cut, with_names=True)
    if not named:
        return None
    runs = [(r[0], r[1]) for r in named]
    stop_msg = {id(r[0]): r[3] for r in named}
    # the paper's start: the shape at the small end reached by raising the fixed angle first (the run from the start
    # at the small end of the cut), else the run that reaches the smallest angle
    small = [(r[0], r[1]) for r in named if r[2].startswith("small_") and r[0][0] < 1.0]
    cur = small[0] if small else min(runs, key=lambda r: r[0][0])
    cur = next(r for r in runs if r[0] is cur[0])
    lam_path, E_path, jumps = list(cur[0]), list(cur[1]), []
    ended, reason = None, ""
    while cur[0][-1] < lam_top - 0.5:
        b, Eb = cur[0][-1], cur[1][-1]
        if stop_msg.get(id(cur[0])):                    # the continuation stopped here: nothing is known beyond
            ended, reason = float(b), "the continuation stopped (" + stop_msg[id(cur[0])] + ")"
            break
        nxt = [r for r in runs if r[0][0] <= b + gap and r[0][-1] > b + 0.5 and r is not cur]
        if not nxt:
            ended, reason = float(b), "no computed branch beyond"
            break
        same = [r for r in nxt if abs(_E_at(r, b) - Eb) < tol_E]
        if same:
            cur = same[0]
        else:
            cur = min(nxt, key=lambda r: _E_at(r, b))
            jumps.append((float(b), float(Eb), _E_at(cur, b)))
        keep = cur[0] > b
        lam_path += list(cur[0][keep])
        E_path += list(cur[1][keep])
    return dict(lam=lam_path, E=E_path, jumps=jumps, ended=ended, reason=reason,
                start=(small and "small end") or "lowest angle")


def extend_by_sweep(cut, p, sw):
    """Where the continuation of the path stopped, continue it with the relaxation sweep from its last point
    (studies/cuts.py --sweep-from): converged steps with index 0 extend the path; the first step that does not
    converge to a stable shape marks the end of the shape (a jump between the two angles), and the shape after it
    is the stable run of the continuation present there."""
    if not (p and sw and p.get("ended") is not None and p["reason"].startswith("the continuation stopped")):
        return p
    ctl = sw["control"]
    recs = sw["records"]
    last = None
    for q in recs:
        lam = float(np.rad2deg(q[ctl]))
        if q["converged"] and q["index"] == 0:
            p["lam"].append(lam)
            p["E"].append(q["E"])
            last = (lam, q["E"])
        else:
            runs = [r for r in stable_runs(cut) if r[0][0] <= lam <= r[0][-1]]
            if last is not None and runs:
                after = min(runs, key=lambda r: np.interp(lam, r[0], r[1]))
                p["jumps"].append((last[0], last[1], float(np.interp(last[0], after[0], after[1]))))
                p["jump_bracket"] = (last[0], lam)
                keep = after[0] > lam
                p["lam"] += list(after[0][keep])
                p["E"] += list(after[1][keep])
                p["ended"], p["reason"] = None, ""
            break
    p["sweep"] = True
    return p


def key_numbers(res):
    """The numbers the checks and the README use, from the stored results."""
    k = {}
    cl = crease_landscape(res)
    if cl:
        k["creases_N8"] = cl
        k["unfolded_N8"] = {d: _at(cl["unfolded"]["phi"], cl["unfolded"]["E"], d) for d in (20, 40, 60, 80, 100, 110)}
        k["folded_N8"] = {d: _at(cl["folded"]["phi"], cl["folded"]["E"], d) for d in (40, 60, 80, 100, 120, 140, 160)}
        if "ts" in cl and cl["ts"]["phi"]:
            k["ts_N8"] = {d: _at(cl["ts"]["phi"], cl["ts"]["E"], d) for d in (40, 60, 70, 80, 90, 100)}
    kl = kink_landscape(res)
    if kl:
        k["kinks_N8"] = kl
    k["cuts"] = {}
    for name in CUTS:
        c = res.get(f"cut_{name}")
        if c:
            k["cuts"][name] = extend_by_sweep(c, cut_path(c), res.get(f"cut_{name}_sweep"))
    return k


def run(quick=False, log=print):
    r = dict(results={name: load(name) for name in RESULT_NAMES})
    r["key"] = key_numbers(r["results"])
    if not quick:
        r["model"] = model_checks(log)
    return r


COMPUTED, STORED, REGRESSION = "computed now", "stored results", "regression"


def check(r):
    """Like-for-like checks: (name, passed, detail). Each name starts with its kind: [computed now] (computed in this
    run against an exact value or a regression value), [stored results] (stored results against each other, against
    exact values or against a reading of the paper that is geometry), [regression] (a stored value against its
    regression value in expected.toml: such a line fails only when the study is rerun and its result changes)."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []

    def add(kind, item):
        out.append((f"[{kind}] {item[0]}",) + tuple(item[1:]))

    m = r.get("model")
    if m:
        for key, label in (("octagon", "flat octagon, psi = 45 deg"), ("star", "flat three-fold star, psi = 135 deg"),
                           ("rigid_30", "rigid meta-ribbon polygon, psi = 30 deg")):
            add(COMPUTED, compare(f"{label}: energy against the exact zero", m[key]["E"], 0.0, 1e-12,
                                  "exact zero-energy shape of the model; round-off of the shell energy", "closed form",
                                  percent=False))
        e = exp["band_energy_regression"]
        add(COMPUTED, compare("cylindrical band, psi = 0: energy against this code's regression value", m["band"]["E"],
                              e["value"], e["tol"], e["basis"], e["source"]))
        add(COMPUTED, ("cylindrical band, psi = 0: stable", m["band"]["index"] == 0, f"index {m['band']['index']}"))
    res, k = r["results"], r.get("key", {})
    cl = k.get("creases_N8")
    if cl:
        e = exp["regression_unfolded_N8"]
        for phi, val in zip(e["phi"], e["value"]):
            add(REGRESSION, compare(f"8 creases, unfolded family at {phi:g} deg: E", _at(cl["unfolded"]["phi"],
                                    cl["unfolded"]["E"], phi), val, e["tol"], e["basis"], e["source"]))
        if "fold" in cl:
            e = exp["regression_crease_fold_N8"]
            add(REGRESSION, compare("8 creases: angle of the fold ending the unfolded family", cl["fold"]["phi"],
                                    e["value"], e["tol"], e["basis"], e["source"], unit="deg", percent=False))
        if "ts" in cl and cl["ts"]["phi"]:
            e = exp["regression_ts_min_N8"]
            add(REGRESSION, compare("8 creases: lowest transition-state energy", min(cl["ts"]["E"]), e["value"], e["tol"],
                                    e["basis"], e["source"]))
            e = exp["regression_ts_end_N8"]
            add(REGRESSION, compare("8 creases: lower end of the transition states", min(cl["ts"]["phi"]), e["value"],
                                    e["tol"], e["basis"], e["source"], unit="deg", percent=False))
            ts = res["crease_ts_N8"]["A"]["fold_branch"]
            idx = np.asarray(ts["index"])
            turn = int(np.argmax(ts["lam"]))
            add(STORED, ("8 creases: every point of the family returning from the fold has index 1 (transition states)",
                         bool(np.all(idx[turn + 1:] == 1)), f"{int(np.sum(idx[turn + 1:] == 1))} of {len(idx) - turn - 1} "
                         "points with index 1 (sparse inertia)"))
            add(STORED, ("8 creases: the unfolded family has index 0 up to the fold", bool(np.all(idx[:turn] == 0)),
                         f"indices {sorted(set(idx[:turn].tolist()))} before the turn"))
            Eb = _at(cl["folded_all"]["phi"], cl["folded_all"]["E"], min(cl["ts"]["phi"]))
            Et = cl["ts"]["E"][int(np.argmin(cl["ts"]["phi"]))]
            add(STORED, compare("8 creases: at its lower end the transition state has the folded family's energy",
                                Et, Eb, 0.5, "the transition state meets the folded family at a bifurcation; the folded "
                                "energy is interpolated between continuation points up to 3 deg apart (|dE/dphi| ~ 0.3 "
                                "per deg there)", "results/folded_N8.json"))
        bi = res.get("bisect_folded_N8_down")
        if bi and "ts" in cl:
            lo, hi = bi["bracket_deg"]
            add(STORED, compare("8 creases: lower end of the transition states against the bisected loss of stability "
                                "of the folded family", min(cl["ts"]["phi"]), 0.5 * (lo + hi), 0.002,
                                "both locate one bifurcation point: the fold of the continuation to 1e-3 deg, the "
                                "bisection to 1e-4 deg", "results/bisect_folded_N8_down.json", unit="deg", percent=False))
        fo = res.get("folded_N8")
        if fo:
            e = exp["fig3F_folded_minimum"]
            add(STORED, compare("8 creases: closure angle of the folded ring (geometry) against the minimum of the "
                                "paper's curve (Fig. 3F, read; the paper's text gives 6 pi/N = 135 deg)",
                                float(np.rad2deg(fo["phi_star"])), e["value"], e["tol"], e["basis"], e["source"],
                                unit="deg", percent=False))
            e = exp["regression_folded_anchor_E"]
            add(STORED, compare("folded creased ring at phi* = 131.06 deg: energy against the exact zero",
                                fo["anchor"]["E"], e["value"], e["tol"], e["basis"], e["source"], percent=False))
    ct = res.get("crease_table_N8")
    if ct:
        bad = [(row["phi"], nm) for row in ct["rows"] for nm in ("open", "folded", "transition state")
               if nm in row and not (row[nm]["converged"] and row[nm]["index"] == row[nm]["expected_index"])]
        add(STORED, ("8 creases, table of Part 2.1: every state refined at its angle has the expected index (open and "
                     "folded 0, transition state 1)", not bad, f"{len(ct['rows'])} angles; exceptions {bad}"))
    kl = k.get("kinks_N8", {})
    st = kl.get("stable")
    if st:
        idx = np.asarray(st["index"])
        add(STORED, (f"8 kinks: the saddle with peaks at side midpoints has index 0 at every point from "
                     f"{min(st['psi']):.2f} to {max(st['psi']):.2f} deg", bool(np.all(idx == 0)),
                     f"{int(np.sum(idx == 0))} of {len(idx)} continuation points with index 0 (sparse inertia)"))
        add(STORED, (f"8 kinks: no fold on the stable saddle family up to {max(st['psi']):.1f} deg (no jump)",
                     not st["folds"], f"folds {st['folds']}; {st['message']}"))
        e = exp.get("regression_kinks_stable_N8")
        if e:
            for psi, val in zip(e["psi"], e["value"]):
                got = _at(st["psi"], st["E"], psi)
                if got is not None:
                    add(REGRESSION, compare(f"8 kinks, stable saddle at {psi:g} deg: E", got, val, e["tol"], e["basis"],
                                            e["source"]))
    for mm in ("mode0", "mode1"):
        t = kl.get(f"kink_peaked_{mm}")
        if t:
            idx = np.asarray(t["index"])
            add(STORED, (f"8 kinks: the saddle with peaks at kinks ({mm}) has index 1 at every point",
                         bool(np.all(idx == 1)), f"{int(np.sum(idx == 1))} of {len(idx)} points with index 1, "
                         f"{min(t['psi']):.2f}-{max(t['psi']):.2f} deg"))
    ro = res.get("rolling_kinks_N8")
    if ro:
        add(STORED, ("8 kinks at 80 deg: A and B (stable, one side apart) index 0, the saddle between them index 1",
                     ro["A"]["index"] == 0 and ro["B"]["index"] == 0 and ro["TS"]["index"] == 1,
                     f"indices {ro['A']['index']}, {ro['TS']['index']}, {ro['B']['index']}"))
        add(STORED, compare("8 kinks at 80 deg: E of B (A relabelled by one side and relaxed) against E of A",
                            ro["B"]["E"], ro["A"]["E"], 1e-6, "the same shape on a mesh with the symmetry of the octagon; "
                            "Newton tolerance |g| <= 1e-6", "same model", percent=False))
        e = exp.get("regression_kinks_barrier_N8")
        if e:
            add(REGRESSION, compare("8 kinks at 80 deg: barrier between neighbouring saddles (strip energy, ghost "
                                    "modulus 1e-6)", ro["barrier"], e["value"], e["tol"], e["basis"], e["source"],
                                    percent=False))
    gc = res.get("ghost_check_kinks_N8")
    if gc:
        Ets = [row["TS"]["E_strip"] for row in gc["rows"]]
        add(STORED, compare("8 kinks at 80 deg: E of the transition state for ghost moduli 1e-6 and 1e-4 (does not depend "
                            "on them)", Ets[-1], Ets[0], 1e-4, "the ghost rows carry 4e-5 to 4e-3 there", "same model",
                            percent=False))
    for fam, key in (("kinks", "switch_kinks_N8_A"), ("creases", "switch_creases_N8_folds")):
        sw = res.get(key)
        if not sw:
            continue
        zs = sw["zeros"]
        mins = [z for z in zs if z["index"] == 0 and z["converged"]]
        tss = [z for z in zs if z["index"] == 1 and z["converged"]]
        add(STORED, (f"8 {fam} at 80 deg, held path: every zero of F refines on the free ring to a minimum or a "
                     "transition state", len(mins) + len(tss) == len(zs) and bool(mins) and bool(tss),
                     f"{len(zs)} zeros: {len(mins)} with index 0 (d = {sorted({round(z['d'], 4) for z in mins})}), "
                     f"{len(tss)} with index 1 (d = {sorted({round(z['d'], 4) for z in tss})})"))
        Emin_ = min(z["E_free"] for z in mins) if mins else None
        ends = [e_ for e_ in sw.get("ends", []) if Emin_ is not None and e_["E_path"] - Emin_ < 1e-3]
        if ends:                                         # the path turns round at a state next to a minimum
            ok = all(e_["converged"] and e_["index"] == 0 and e_["distance_to_copy"] < 1e-5 for e_ in ends)
            add(STORED, (f"8 {fam} at 80 deg, held path: where d turns round next to a minimum, the state refined on "
                         "the free ring is the stable saddle relabelled by whole sides (a neighbouring copy)", ok,
                         "; ".join(f"d {e_['d']:+.4f}: index {e_['index']}, the start relabelled by "
                                   f"{' or '.join(f'{c:+d}' for c in e_.get('copies', [e_['copy_of_start']]))} sides, "
                                   f"distance {e_['distance_to_copy']:.1e}" for e_ in ends)))
        ps = held_passages(sw)
        over = [q for q in ps if abs(q[1]) < 0.1]
        if over and tss:
            Ets = tss[0]["E_free"]
            worst = max(over, key=lambda q: abs(q[0] - Ets))
            add(STORED, compare(f"8 {fam} at 80 deg: highest E of the {len(over)} passages of the held path over a zero "
                                "of F against the free transition state (the worst passage)", worst[0], Ets, 2e-4,
                                "points of the path near the top are up to 3e-3 l apart in d; the held energy also has "
                                "the ghost rows (and the crease penalty)", f"results/{key}.json"))
    e = exp.get("regression_creases_barrier_N8")
    sw = res.get("switch_creases_N8_folds")
    if e and sw:
        zs = sw["zeros"]
        Emin = min(z["E_free"] for z in zs if z["index"] == 0)
        Ets = max(z["E_free"] for z in zs if z["index"] == 1)
        add(REGRESSION, compare("8 creases at 80 deg: barrier between neighbouring saddles", Ets - Emin, e["value"],
                                e["tol"], e["basis"], e["source"], percent=False))
    for name, (ctl, fixed, pkey, jkey) in CUTS.items():
        c = res.get(f"cut_{name}")
        if c:
            add(STORED, compare(f"cut {name}: the rigid three-turn polygon on the cut ({ctl} = "
                                f"{np.rad2deg(c['anchor']['lam']):.3f} deg): energy against the exact zero",
                                c["anchor"]["E"], 0.0, 1e-12, "exact zero-energy shape of the model; round-off",
                                "closed form tan^2(psi/2) + tan^2(phi/2) = tan^2(3 pi/8)", percent=False))
    r6 = res.get("sweep_creases_N6")
    if r6:
        e = exp["regression_N6_E"]
        rec = r6["records"]
        lam = [np.rad2deg(q["phi"]) for q in rec]
        E = [q["E"] for q in rec]
        n_up = int(np.argmax(lam)) + 1
        for phi, val in zip(e["phi"], e["value"]):
            add(REGRESSION, compare(f"6 creases at {phi:g} deg: E", _at(lam[:n_up], E[:n_up], phi), val, e["tol"],
                                    e["basis"], e["source"]))
        diff = max(abs(rec[i]["E"] - rec[len(rec) - 1 - i]["E"]) for i in range(len(rec) // 2))
        add(STORED, compare("6 creases: energy raising the angle against lowering it (no hysteresis)", diff, 0.0, 1e-8,
                            "relaxation tolerance |g| <= 1e-6; a jump would differ by order 10", "same model",
                            percent=False))
    b6 = res.get("branches_creases_N6")
    if b6:
        idx = b6["A_up"]["index"]
        add(STORED, ("6 creases: the stable family followed to 165 deg has index 0 and no fold",
                     (max(idx) == 0) and not b6["A_up"]["folds"],
                     f"{len(idx)} continuation points, indices {sorted(set(idx))}, folds {b6['A_up']['folds']}"))
    return out


def refinement(r):
    """The one refinement and the parameter checks, reported without PASS or FAIL: (name, detail)."""
    res, out = r["results"], []
    mc = res.get("model_checks")
    if mc:
        for b in mc["band"]:
            out.append((f"band, w = l/{b['W']}, {b['n_w']} rows, ghost modulus {b['ghost_ratio']:.0e}",
                        f"E = {b['E']:.5f} against the rod's {b['rod']:.5f} (+{100 * (b['ratio'] - 1):.2f} %)"))
        for t_ in mc["twist"]:
            out.append((f"twisted straight strip, {t_['seams']} seams, {t_['length_in_w']:.1f} w long",
                        f"E / (GJ Phi^2 / 2L) = {t_['ratio']:.4f}"))
        for q in mc["inplane"]:
            out.append((f"planar ring held in its plane, {q['n_w']} rows, curvature ratio {q['curvature_ratio']}",
                        f"in-plane stiffness a = {q['a_shell']:.1f} against {q['a_beam']:.1f}"))
        for q in mc.get("sheared", []):
            out.append((f"flat equilateral grid sheared by {q['gamma']:.3f}", f"shell / Koiter energy density: twist "
                        f"{q['twist']:.4f}, bending along {q['bend along']:.4f}, across {q['bend across']:.4f}"))
    r6, cl = res.get("sweep_creases_N6"), r.get("key", {}).get("creases_N8")
    if r6 and cl:
        rec = r6["records"]
        n_up = int(np.argmax([q["phi"] for q in rec])) + 1
        lam6, E6 = [np.rad2deg(q["phi"]) for q in rec[:n_up]], [q["E"] for q in rec[:n_up]]
        out.append(("E / (N - 2)^2, 6 creases / 8 creases (the collapse of Fig. 3K)", "; ".join(
            f"{p} deg: {_at(lam6, E6, p) / 16:.4f} / {_at(cl['unfolded']['phi'], cl['unfolded']['E'], p) / 36:.4f}"
            for p in (20, 40, 60, 70))))
    for fam, key in (("kinks", "switch_kinks_N8_A"), ("creases", "switch_creases_N8_folds")):
        sw = res.get(key)
        if not sw:
            continue
        Emin_ = min(z["E_free"] for z in sw["zeros"] if z["index"] == 0)
        far = sorted({(round(e_["d"], 4), round(e_["E_path"], 5), round(e_["F"], 2)) for e_ in sw.get("ends", [])
                      if e_["E_path"] - Emin_ >= 1e-3})
        if far:
            out.append((f"8 {fam} at 80 deg, held path: d turns round away from any equilibrium",
                        "; ".join(f"d {d_:+.4f}, E {E_:.5f}, F {F_:+.2f}" for d_, E_, F_ in far)))
    gc = res.get("ghost_check_kinks_N8")
    if gc:
        for row in gc["rows"]:
            out.append((f"8 kinks at 80 deg, ghost modulus {row['ghost_ratio']:.0e}",
                        f"barrier {row['barrier_strip']:.4f} (strip), {row['barrier_total']:.4f} (whole energy); E of A "
                        f"{row['A']['E_strip']:.5f}, of the transition state {row['TS']['E_strip']:.5f}"))
    wc, bi2 = res.get("width_check_N8_W200"), res.get("bisect_folded_N8_W200_down")
    cl = r.get("key", {}).get("creases_N8")
    ct = res.get("crease_table_N8")
    if wc and cl:
        if "fold_deg" in wc:
            out.append(("8 creases: fold that ends the open ring", f"{cl['fold']['phi']:.2f} deg (w = l/100) -> "
                        f"{wc['fold_deg']:.2f} deg (w = l/200)"))
        if "barriers" in wc and ct:
            row = next(q for q in ct["rows"] if q["phi"] == wc["at_deg"])
            for nm, key in (("open to folded", "open"), ("folded to open", "folded")):
                out.append((f"8 creases at {wc['at_deg']:g} deg: barrier {nm}", f"{row['barrier ' + key]:.3f} (l/100) -> "
                            f"{wc['barriers'][nm]:.3f} (l/200)"))
    bi = res.get("bisect_folded_N8_down")
    if bi and bi2:
        out.append(("8 creases: loss of stability of the folded star (lower end of the two-shape interval)",
                    f"{np.mean(bi['bracket_deg']):.3f} deg (l/100) -> {np.mean(bi2['bracket_deg']):.3f} deg (l/200)"))
    return out


def differences(r):
    """Comparisons with the paper: another model (rod against shell), reported without PASS or FAIL."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []
    m = r.get("model")
    if m:
        e = exp["paper_band_energy"]
        out.append(difference("cylindrical band, psi = 0, against the paper's 2 pi^2 b", m["band"]["E"], e["value"],
                              e["differs"], e["source"]))
    k = r.get("key", {})
    cl = k.get("creases_N8")
    if cl:
        for key, label, curve in (("figS4_unfolded", "unfolded", cl["unfolded"]), ("figS4_folded", "folded",
                                                                                   cl["folded"])):
            e = exp[key]
            for phi, val in zip(e["phi"], e["value"]):
                got = _at(curve["phi"], curve["E"], phi)
                if got is not None:
                    out.append(difference(f"8 creases, {label} family at {phi:g} deg against {e['source']}", got, val,
                                          e["differs"], e["source"]))
        if "ts" in cl:
            e = exp["figS4_unstable"]
            for phi, val in zip(e["phi"], e["value"]):
                got = _at(cl["ts"]["phi"], cl["ts"]["E"], phi)
                out.append(difference(f"8 creases, transition state at {phi:g} deg against Fig. S4's dashed branch", got,
                                      val, e["differs"], e["source"]))
            e = exp["figS4_folded_start"]
            out.append(difference("8 creases: lower end of the bistable interval (deg)", min(cl["ts"]["phi"]), e["value"],
                                  e["differs"], e["source"], unit="deg", percent=False))
            b2 = r["results"].get("bisect_folded_N8_W200_down")
            if b2:
                out.append(difference("8 creases, strip width l/200: angle where the folded family loses stability "
                                      "(deg; bisection)", float(np.mean(b2["bracket_deg"])), e["value"],
                                      "rod against shell of width l/200 (l/100: 23.1 deg)", e["source"], unit="deg",
                                      percent=False))
        if "fold" in cl:
            e = exp["paper_crease_jump_N8"]
            out.append(difference("8 creases: angle where the unfolded family ends (deg)", cl["fold"]["phi"], e["value"],
                                  e["differs"], e["source"], unit="deg", percent=False))
            wc = r["results"].get("width_check_N8_W200")
            if wc and "fold_deg" in wc:
                out.append(difference("8 creases, strip width l/200: angle where the unfolded family ends (deg)",
                                      wc["fold_deg"], e["value"], "rod against shell of width l/200 (l/100: 116.3 deg)",
                                      e["source"], unit="deg", percent=False))
        phis = np.arange(60.0, 95.0, 0.1)
        dE = [(_at(cl["unfolded"]["phi"], cl["unfolded"]["E"], x) or np.nan) - (_at(cl["folded"]["phi"],
              cl["folded"]["E"], x) or np.nan) for x in phis]
        cross = phis[int(np.nanargmin(np.abs(dE)))]
        e = exp["paper_equal_energies"]
        out.append(difference("8 creases: angle of equal stable energies (deg)", cross, e["value"], e["differs"],
                              e["source"], unit="deg", percent=False))
    kl = k.get("kinks_N8", {})
    if kl.get("dome"):
        e = exp["figS3_kinks"]
        for psi, val in zip(e["psi"], e["value"]):
            if psi < 45:
                got = _at(kl["dome"]["psi"], kl["dome"]["E"], psi)
                if got is not None:
                    out.append(difference(f"8 kinks, dome at {psi:g} deg against Fig. S3", got, val, e["differs"],
                                          e["source"]))
    if kl.get("stable"):
        for key, fig in (("figS3_kinks", "Fig. S3"), ("fig2F_kinks", "Fig. 2F")):
            e = exp[key]
            for psi, val in zip(e["psi"], e["value"]):
                if psi > 45:
                    got = _at(kl["stable"]["psi"], kl["stable"]["E"], psi)
                    if got is not None:
                        out.append(difference(f"8 kinks, stable saddle at {psi:g} deg against {fig}", got, val,
                                              e["differs"], e["source"]))
    for fam, key, sym in (("kinks", "switch_kinks_N8_A", "psi"), ("creases", "switch_creases_N8_folds", "phi")):
        sw = r["results"].get(key)
        if not sw:
            continue
        zs = sw["zeros"]
        Emin = min(z["E_free"] for z in zs if z["index"] == 0)
        Ets = max(z["E_free"] for z in zs if z["index"] == 1)
        tag = "B" if fam == "kinks" else "E"
        for ekey, got, label in ((f"fig6_{fam}_stable", Emin, "stable saddle"),
                                 (f"fig6_{fam}_top", Ets, "transition state (paper: highest E on its path)")):
            e = exp[ekey]
            out.append(difference(f"8 {fam} at 80 deg, {label}, against Fig. 6{tag}", got, e["value"], e["differs"],
                                  e["source"]))
        e = exp[f"fig6_{fam}_barrier"]
        note = "; at this mesh the kink barrier depends on the ghost-row modulus (0.0175 at 1e-4)" if fam == "kinks" else ""
        out.append(difference(f"8 {fam} at 80 deg: barrier between neighbouring saddles against Fig. 6{tag}",
                              Ets - Emin, e["value"], e["differs"] + note, e["source"], percent=False))
        e = exp[f"fig6_{fam}_d"]
        d_ts = max(abs(z["d"]) for z in zs if z["index"] == 1)
        out.append(difference(f"8 {fam} at 80 deg: held displacement of the transition state", d_ts, e["value"][0],
                              e["differs"], e["source"], percent=False))
        Emin_ = Emin
        ends = [e_ for e_ in sw.get("ends", []) if e_["E_path"] - Emin_ < 1e-3]
        if ends:
            out.append(difference(f"8 {fam} at 80 deg: held displacement of the next copy (where d turns round)",
                                  max(abs(e_["d"]) for e_ in ends), e["value"][1], e["differs"], e["source"],
                                  percent=False))
        else:
            far = [e_ for e_ in sw.get("ends", [])]
            out.append((f"8 {fam} at 80 deg: held displacement of the next copy",
                        f"not on the held path here (it turns round at d = {max(abs(e_['d']) for e_ in far):.4f}, not at an "
                        f"equilibrium); paper {e['value'][1]} ({e['source']})" if far else "not reached"))
    for name, (ctl, fixed, pkey, jkey) in CUTS.items():
        p = k.get("cuts", {}).get(name)
        if not p:
            continue
        e = exp[pkey]
        jumps = p["jumps"]
        jl = [j[0] for j in jumps]
        pj = exp[jkey]["value"] if jkey else None
        for ang, val in zip(e[ctl], e["value"]):
            got = float(np.interp(ang, p["lam"], p["E"])) if p["lam"][0] <= ang <= p["lam"][-1] else None
            if got is None:
                continue
            if pj is not None and jl and min(pj, jl[0]) < ang < max(pj, jl[0]):
                out.append((f"cut {name}, {ctl} = {ang:g} deg", f"between the paper's jump ({pj} deg) and the one here "
                            f"({jl[0]:.2f} deg) the two paths are on different shapes: {got:.3f} here, {val} in the "
                            f"paper ({e['source']})"))
                continue
            out.append(difference(f"cut {name}, {ctl} = {ang:g} deg, shape reached on raising {ctl}", got, val,
                                  e["differs"], e["source"]))
        if jkey:
            e = exp[jkey]
            if jl and p.get("jump_bracket"):
                lo, hi = p["jump_bracket"]
                out.append(difference(f"cut {name}: angle of the jump on raising {ctl} (deg; the open shape is stable "
                                      f"at {lo:g} deg and gone at {hi:g} deg in relaxation steps)", 0.5 * (lo + hi),
                                      e["value"], e["differs"], e["source"], unit="deg", percent=False))
            elif jl:
                out.append(difference(f"cut {name}: angle of the jump on raising {ctl} (deg)", jl[0], e["value"],
                                      e["differs"], e["source"], unit="deg", percent=False))
            elif p.get("ended") is not None:
                out.append((f"cut {name}: angle of the jump on raising {ctl}", f"not found: the path is known up to "
                            f"{p['ended']:.2f} deg, where {p['reason']}; paper {e['value']} deg ({e['source']})"))
            else:
                out.append((f"cut {name}: angle of the jump on raising {ctl}", f"no jump here; paper {e['value']} deg "
                            f"({e['source']})"))
        else:
            out.append((f"cut {name}: jumps on raising {ctl}", f"{len(jl)} here {['%.2f deg' % x for x in jl]}; none in "
                        f"the paper ({e['source']})"))
    r6 = r["results"].get("sweep_creases_N6")
    if r6:
        e = exp["fig3D_N6"]
        rec = r6["records"]
        lam = [np.rad2deg(q["phi"]) for q in rec]
        n_up = int(np.argmax(lam)) + 1
        for phi, val in zip(e["phi"], e["value"]):
            got = _at(lam[:n_up], [q["E"] for q in rec][:n_up], phi)
            out.append(difference(f"6 creases at {phi:g} deg against Fig. 3D", got, val, e["differs"], e["source"]))
    return out


METHOD_COLUMNS = ("method", "seed", "transition state found", "path converged", "gradient evaluations",
                  "Hessian-vector products", "wall (s)", "end point after Newton steps, or the error")


def methods_rows(m):
    """Rows of the methods table from results/methods_<kind>_N<N>.json, in the order of METHOD_COLUMNS."""
    rows = []
    for q in m.get("runs", []):
        noise = q.get("noise") or ("0.1 x image spacing" if q["method"] in ("string", "elastic band, climbing image")
                                   and q.get("seed") else None)
        name = q["method"] + (f", noise {noise}" if noise else "")
        pc = "-" if q.get("path_converged") is None else bool(q["path_converged"])
        if q.get("error"):
            rows.append((name, q.get("seed", "-"), False, pc, "-", "-", "-", "error: " + q["error"]))
            continue
        rows.append((name, q.get("seed", "-"), bool(q["ok"]), pc, q["grad"], q["hvp"], q["wall"],
                     f"{q['found']}, index {q['index']}, E {q['E']:.6g}"))
    return rows


def at_angle(r, phi):
    """The creased ring (8 creases) at one crease angle, from the stored branches."""
    cl = r.get("key", {}).get("creases_N8")
    if not cl:
        print("results of the 8-crease ring are missing (studies/crease_ts.py, studies/folded.py)")
        return
    Ea = _at(cl["unfolded"]["phi"], cl["unfolded"]["E"], phi)
    Eb = _at(cl["folded"]["phi"], cl["folded"]["E"], phi)
    Et = _at(cl["ts"]["phi"], cl["ts"]["E"], phi) if "ts" in cl else None
    print(f"8 creases at {phi:g} deg:")
    print(f"  open loop:   {'E = %.3f (stable)' % Ea if Ea is not None else 'does not exist (its family ended at %.1f deg)' % cl['fold']['phi']}")
    print(f"  folded star: {'E = %.3f (stable)' % Eb if Eb is not None else 'not stable here (its family ends near %.1f deg)' % min(cl['ts']['phi'])}")
    if Et is not None and Ea is not None and Eb is not None:
        print(f"  top of the hill (transition state): E = {Et:.3f}")
        print(f"  barrier open loop -> star: {Et - Ea:.3f};  star -> open loop: {Et - Eb:.3f}")
        print("  the deeper valley: " + ("the open loop" if Ea < Eb else "the star"))
    elif Ea is not None:
        print("  only the open loop can rest here")
    elif Eb is not None:
        print("  only the star can rest here")


def creases_summary(r, N):
    res = r["results"]
    sw = res.get(f"sweep_creases_N{N}")
    if not sw:
        print(f"no stored results for {N} creases (studies/sweep.py creases {N})")
        return
    rec = sw["records"]
    lam = [np.rad2deg(q["phi"]) for q in rec]
    n_up = int(np.argmax(lam)) + 1
    print(f"{N} creases, energy of the shape reached as the crease angle is raised (and lowered):")
    for phi in (20, 40, 60, 80, 100, 120, 140, 160):
        E = _at(lam[:n_up], [q["E"] for q in rec][:n_up], phi)
        if E is not None:
            print(f"  {phi:3d} deg: E = {E:8.3f}")
    idx = sorted({q["index"] for q in rec})
    jump = max(abs(rec[i + 1]["E"] - rec[i]["E"]) for i in range(n_up - 1))
    print(f"  stability index along the way: {idx}; largest energy change between 2-degree steps: {jump:.3f} (no jump)"
          if jump < 5 else f"  largest energy change between steps: {jump:.3f} (a jump)")
    b = res.get(f"branches_creases_N{N}")
    if b:
        print(f"  continuation of the stable family to {np.rad2deg(b['A_up']['lam'][-1]):.0f} deg: indices "
              f"{sorted(set(b['A_up']['index']))}, folds {b['A_up']['folds']}")


def cut_summary(r, name):
    """One cut of Fig. 4 from the stored branches: the shapes reached on raising the swept angle, the jumps, and
    where two stable shapes exist."""
    ctl, fixed, _, _ = CUTS[name]
    c = r["results"].get(f"cut_{name}")
    p = r.get("key", {}).get("cuts", {}).get(name)
    if not (c and p):
        print(f"no stored results for the cut {name} (studies/cuts.py {name})")
        return
    other = "phi" if ctl == "psi" else "psi"
    print(f"8 kinks and 8 creases, {other} = {fixed:g} deg, {ctl} raised from 0:")
    for ang in range(0, 161, 20):
        if p["lam"][0] <= ang <= p["lam"][-1]:
            print(f"  {ctl} = {ang:3d} deg: E = {np.interp(ang, p['lam'], p['E']):8.3f}")
    for lam, Ea, Eb in p["jumps"]:
        print(f"  the stable shape ends at {ctl} = {lam:.2f} deg (E = {Ea:.3f}): the ring jumps to E = {Eb:.3f}")
    if p.get("ended") is not None:
        print(f"  known up to {ctl} = {p['ended']:.2f} deg: {p['reason']}")
    elif not p["jumps"]:
        print("  no jump: one stable shape changes continuously")
    runs = stable_runs(c)
    sw = r["results"].get(f"cut_{name}_sweep")
    if sw:                                            # the relaxation steps that continue a stopped branch
        rec = [q for q in sw["records"] if q["converged"] and q["index"] == 0]
        if len(rec) > 1:
            runs.append((np.array([np.rad2deg(q[sw["control"]]) for q in rec]), np.array([q["E"] for q in rec])))
    grid = np.arange(0.0, 160.01, 0.25)
    n = [sum(1 for x, _ in runs if x[0] <= g <= x[-1]) for g in grid]
    two = grid[np.asarray(n) >= 2]
    if two.size:
        print(f"  more than one stable branch between {ctl} = {two.min():.1f} and {two.max():.1f} deg (computed points)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="stored results only (no model checks)")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--phi", type=float, help="print the creased ring (8 creases) at this crease angle (deg)")
    ap.add_argument("--creases", type=int, help="print the stored sweep of the ring with this many creases")
    ap.add_argument("--cut", choices=list(CUTS), help="print one cut of Fig. 4 (kinks and creases together)")
    a = ap.parse_args()
    if a.phi is not None or a.creases is not None or a.cut is not None:
        r = run(quick=True)
        if a.phi is not None:
            at_angle(r, a.phi)
        if a.creases is not None:
            creases_summary(r, a.creases)
        if a.cut is not None:
            cut_summary(r, a.cut)
        return
    r = run(quick=a.quick)
    results = check(r)
    for kind, head in ((COMPUTED, "checks computed in this run"),
                       (STORED, "checks of the stored results against each other, exact values or geometry"),
                       (REGRESSION, "regression values (a line fails only when a study is rerun and its result changes)")):
        sel = [(n, ok, d) for n, ok, d in results if n.startswith(f"[{kind}]")]
        if sel:
            print(f"{head}:")
            for name, ok, detail in sel:
                print(f"[{'PASS' if ok else 'FAIL'}] {name[len(kind) + 3:]}: {detail}")
    ref = refinement(r)
    if ref:
        print("model against closed forms, the (N - 2)^2 scaling, the held paths, the ghost-row modulus and the "
              "refinement at half the width (stored results, no PASS or FAIL):")
        for name, detail in ref:
            print(f"  {name}: {detail}")
    diffs = differences(r)
    if diffs:
        print("differences from the paper, reported without PASS or FAIL (not like for like):")
        for name, detail in diffs:
            print(f"  {name}: {detail}")
    for kind in ("kinks", "creases"):
        m = r["results"].get(f"methods_{kind}_N8")
        if m:
            print(f"methods on the transition state between neighbouring saddles ({kind}, {m['angle_deg']:g} deg; "
                  f"criterion: {m['criterion']}; stored results, no PASS or FAIL):")
            print("  " + " | ".join(METHOD_COLUMNS))
            for row in methods_rows(m):
                print("  " + " | ".join(str(v) if not isinstance(v, float) else f"{v:.0f}" for v in row))
    if a.plot:
        import figures
        figures.main()
    failed = [name for name, ok, _ in results if not ok]
    print(f"checks: {len(results)}, failed: {len(failed)}")
    for name in failed:
        print(f"  failed: {name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
