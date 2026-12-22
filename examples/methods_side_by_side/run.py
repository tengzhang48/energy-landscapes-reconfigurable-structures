"""Survey methods side by side on two small landscapes: the von Mises truss and the straw frustum.

    python examples/methods_side_by_side/run.py            # all runs and checks (about a minute)
    python examples/methods_side_by_side/run.py --quick    # fewer seeds and settings (seconds)
    python examples/methods_side_by_side/run.py --plot     # also writes methods.png and methods.json

Every method gets the same landscape object, which counts each energy, gradient and Hessian
evaluation. Each run starts from a seeded random perturbation of a common start (plus one run from
the unperturbed start), and its end point is polished by the same Newton refinement. A run succeeds
if the refined point is the expected stationary point by position (within 1e-6 of the distance
between the two states) and by Hessian index.
"""
import importlib.util
import json
import sys
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np

from reconfig import (CountingLandscape, basin_hopping, bitss, classify, connect_saddle, find_minimum,
                      gentlest_ascent, min_mode_climb, neb, newton_stationary_points, random_start_minima,
                      refine_saddle, solution_landscape, string_method, uniform_starts)
from reconfig.checks import compare

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TM = _load("truss_model", EXAMPLES / "von_mises_truss" / "model.py")
FM = _load("frustum_model", EXAMPLES / "straw_frustum" / "model.py")
SEEDS = (0, 1, 2, 3, 4)


# ------------------------------------------------------------------ problems

def _refined(L, x, gtol):
    y, ok = refine_saddle(L, x, gtol)
    if not ok:
        raise RuntimeError("reference point did not refine")
    return y


def truss_problem(h):
    L = TM.make_landscape(**dict(TM.PARAMS, h=h))
    S1, S2 = find_minimum(L, [0.0, h]), find_minimum(L, [0.0, -h])
    D = float(np.linalg.norm(S1 - S2))
    G0 = max(np.linalg.norm(L.grad(S2 + t * (S1 - S2))) for t in np.linspace(0, 1, 101))
    st = newton_stationary_points(L, uniform_starts([-3.0, -4.95], [3.0, 4.95], 400, np.random.default_rng(0)),
                                  gtol=1e-12 * G0, same_tol=1e-6 * D)
    pts = {"S1": _refined(L, S1, 1e-12 * G0), "S2": _refined(L, S2, 1e-12 * G0)}
    saddles = [x for x, i in zip(st.points, st.indices) if i == 1]
    if len(saddles) != 1 or len(st.points) != 3:
        raise RuntimeError(f"expected 3 stationary points (S1, S2, T) at h = {h}, found {len(st.points)}")
    pts["T"] = saddles[0]
    return dict(name=f"truss h={h}", L=L, points=pts, D=D, G0=G0, box=([-1.5, -4.9], [2.0, 4.9]),
                start_state="S1", n_stationary=len(st.points))


def frustum_problem():
    g = FM.gamma_of(FM.PAPER["E"], FM.PAPER["h"], FM.PAPER["r"], FM.PAPER["R"], FM.PAPER["zeta_bar"])
    L = FM.make_landscape(g)
    pts = FM.stationary_points(g)
    D = float(np.linalg.norm(pts["stress-free"] - pts["inverted"]))
    G0 = max(np.linalg.norm(L.grad(pts["inverted"] + t * (pts["stress-free"] - pts["inverted"])))
             for t in np.linspace(0, 1, 101))
    st = newton_stationary_points(L, uniform_starts([-1.6, -1.8], [1.6, 1.8], 300, np.random.default_rng(0)),
                                  gtol=1e-12 * G0, same_tol=1e-6 * D)
    if len(st.points) != len(pts):
        raise RuntimeError("Newton search and closed forms disagree")
    return dict(name="frustum", L=L, points={k: _refined(L, x, 1e-12 * G0) for k, x in pts.items()}, D=D, G0=G0,
                box=([-1.6, -1.8], [1.6, 1.8]), start_state="stress-free", n_stationary=len(st.points), gamma=g)


def network(P):
    """Which minima each index-1 saddle connects (downhill both ways)."""
    L, out = P["L"], {}
    for n, x in P["points"].items():
        if classify(L, x).index == 1:
            c = connect_saddle(L, x, kick=1e-3 * P["D"], step=2e-3 * P["D"], gtol=1e-11 * P["G0"])
            out[n] = [name_of(P, e) for e in c.ends]
    return out


def name_of(P, x, tol=None):
    tol = 1e-6 * P["D"] if tol is None else tol
    for n, y in P["points"].items():
        if np.linalg.norm(np.asarray(x) - y) <= tol:
            return n
    return None


def judge(P, x_raw, targets, counter):
    """Refine with Newton (counted separately), then compare position and index with the reference."""
    L = P["L"]
    before = counter.snapshot()
    rec = dict(raw_name=None, reached=None, index=None, success=False)
    if x_raw is None or not np.all(np.isfinite(x_raw)) or not np.isfinite(L.E(x_raw)):
        rec["refine_counts"] = (counter.snapshot() - before).as_dict()
        return rec
    rec["raw_name"] = name_of(P, x_raw, 1e-3 * P["D"])
    x, ok = refine_saddle(counter, x_raw, 1e-10 * P["G0"])
    rec["refine_counts"] = (counter.snapshot() - before).as_dict()
    if ok:
        rec["reached"] = name_of(P, x)
        rec["index"] = classify(L, x).index
        rec["success"] = rec["reached"] in targets and rec["index"] == classify(L, P["points"][rec["reached"]]).index
        rec["raw_distance"] = float(min(np.linalg.norm(x_raw - P["points"][t]) for t in targets) / P["D"])
    return rec


# ------------------------------------------------------------------ double-ended

def double_ended_runs(P, a, b, targets, methods, seeds):
    L, D = P["L"], P["D"]
    xa, xb = P["points"][a], P["points"][b]
    lam = max(np.max(np.linalg.eigvalsh(L.hess(xa))), np.max(np.linalg.eigvalsh(L.hess(xb))))
    recs = []
    E_hi = max((a, b), key=lambda n: L.E(P["points"][n]))
    E_target = min(L.E(P["points"][t]) for t in targets)
    for seed in (None,) + tuple(seeds):
        for method, params in methods:
            # the same perturbed start for every setting of one method family (and seed)
            rng = np.random.default_rng(None if seed is None else (seed if method == "BITSS" else 1000 + seed))
            C = CountingLandscape(L)
            rec = dict(problem=P["name"], task=f"{a} -> {b}", method=method, params=params,
                       seed=-1 if seed is None else seed, cause="")
            x_raw = None
            try:
                if method == "BITSS":
                    x1, x2 = xa.copy(), xb.copy()
                    if seed is not None:
                        x1 = x1 + 0.02 * D * rng.normal(size=x1.size)
                        x2 = x2 + 0.02 * D * rng.normal(size=x2.size)
                    rec["start_energies"] = [L.E(x1), L.E(x2)]
                    res = bitss(C, x1, x2, f=params["f"], alpha=params["alpha"], beta=0.1, refine=False)
                    x_raw = res.midpoint
                    rec["images_end_in"] = [name_of(P, _refined_min(L, y), 1e-4 * D) for y in (res.x1, res.x2)]
                    # the image that starts at the higher minimum has left that basin once its energy is below it
                    i_hi = 0 if E_hi == a else 1
                    E_min_hi = L.E(P["points"][E_hi])
                    left = [k for k, hrow in enumerate(res.history) if hrow[1 + i_hi] < E_min_hi - 1e-9 * abs(E_target)]
                    rec["left_basin"] = dict(state=E_hi, round=left[0] + 1, energy=res.history[left[0]][1 + i_hi],
                                             state_energy=E_min_hi) if left else None
                else:
                    n = params["images"]
                    t = np.linspace(0.0, 1.0, n)[:, None]
                    init = (1 - t) * xa + t * xb
                    if seed is not None:
                        init[1:-1] += 0.05 * D * rng.normal(size=init[1:-1].shape)
                    if method == "NEB":
                        res = neb(C, init, k=params["k"] * lam, ftol=1e-6 * P["G0"], climb_after=2e-2 * P["G0"],
                                  dt=0.1 / np.sqrt(lam), dt_max=1.0 / np.sqrt(lam), max_iter=20_000)
                        rec["converged"] = bool(res.converged)
                        x_raw = res.saddle
                    else:
                        res = string_method(C, xa, xb, initial=init, rtol=1e-6, max_iter=20_000)
                        rec["converged"] = bool(res.converged)
                        x_raw = res.saddle_guess
            except (RuntimeError, ValueError) as ex:
                rec["cause"] = f"raised: {ex}"
                if "does not rise" in str(ex):
                    rec["cause"] += (f" (perturbed starts at energies {rec['start_energies'][0]:.5g} and "
                                     f"{rec['start_energies'][1]:.5g}; the saddle is at {E_target:.5g})")
            rec["counts"] = C.snapshot().as_dict()
            rec.update(judge(P, x_raw, targets, C))
            if not rec["success"] and not rec["cause"]:
                rec["cause"] = diagnose_double(P, rec, method)
            recs.append(rec)
    return recs


def _refined_min(L, y):
    try:
        return find_minimum(L, y, accept=1e-3)
    except RuntimeError:
        return y


def diagnose_double(P, rec, method):
    if rec.get("index") == 2:
        return "ended at the index-2 maximum: the start lies on the symmetry axis phi = 0, which the method keeps"
    if rec.get("index") == 0:
        ends = rec.get("images_end_in")
        if ends and ends[0] == ends[1]:
            msg = f"ended at a minimum: both images slid into the basin of {ends[0]}"
            lb = rec.get("left_basin")
            if lb:
                msg += (f"; the image started at {lb['state']} fell below its energy in round {lb['round']} "
                        f"({lb['energy']:.5g} < {lb['state_energy']:.5g})")
            return msg
        return f"ended at the minimum {rec.get('reached')}"
    if method != "BITSS" and rec.get("converged") is False:
        return "not converged within the iteration limit"
    if rec.get("index") == 1:
        return f"reached {rec.get('reached')}, an index-1 saddle that is not the expected one"
    return "refinement did not reach a stationary point"


# ------------------------------------------------------------------ single-ended

def single_ended_runs(P, state, targets, seeds, settings):
    L, D = P["L"], P["D"]
    x_s = P["points"][state]
    w, V = np.linalg.eigh(L.hess(x_s))
    Emax = 100.0 * max(abs(L.E(x)) for x in P["points"].values())
    recs = []
    starts = [("+soft mode", V[:, 0]), ("-soft mode", -V[:, 0])]
    for s in seeds:
        u = np.random.default_rng(s).normal(size=x_s.size)
        starts.append((s, u / np.linalg.norm(u)))
    for label, u in starts:
        x0 = x_s + 0.005 * D * u
        for method, params in settings:
            C = CountingLandscape(L)
            rec = dict(problem=P["name"], task=f"from {state}", method=method, params=params,
                       seed=label if isinstance(label, int) else -1, start=str(label), cause="")
            if method == "min-mode climb":
                res = min_mode_climb(C, x0, u, max_step=params["max_step"] * D, gtol=1e-6 * P["G0"],
                                     max_steps=20_000, max_energy=Emax)
            else:
                res = gentlest_ascent(C, x0, u, dt=params["dt"] / w[-1], gtol=1e-6 * P["G0"],
                                      max_step=0.03 * D, max_steps=50_000, max_energy=Emax)
            rec["counts"] = C.snapshot().as_dict()
            rec["steps"] = res.steps
            rec["converged"] = bool(res.converged)
            rec.update(judge(P, res.x if res.converged else None, targets, C))
            if not rec["success"]:
                if not res.converged:
                    path = res.path[:-1] if "valid range" in res.message and len(res.path) > 1 else res.path
                    last = path[-1]
                    far = float(np.linalg.norm(last - x_s) / D)
                    lam = np.array([np.linalg.eigvalsh(L.hess(y))[0] for y in path])   # diagnostic, not counted
                    neg = np.nonzero(lam < 0)[0]
                    curv = ("the lowest curvature stayed positive on the whole path" if len(neg) == 0 else
                            f"the lowest curvature first turned negative at {np.round(path[neg[0]], 3).tolist()}, "
                            f"{np.linalg.norm(path[neg[0]] - x_s) / D:.2f} D from the start")
                    if "max_energy" in res.message:
                        rec["cause"] = f"climbed past the energy cap, {far:.1f} D from the start; {curv}"
                    elif "valid range" in res.message:
                        rec["cause"] = (f"climbed to the edge of the model's valid range at "
                                        f"{np.round(last, 3).tolist()}, {far:.1f} D from the start; {curv}")
                    else:
                        rec["cause"] = res.message
                elif rec["index"] == 1:
                    rec["cause"] = f"reached {rec['reached']}, an index-1 saddle not adjacent to {state}"
                else:
                    rec["cause"] = f"converged to a point of index {rec['index']}"
            recs.append(rec)
    return recs


# ------------------------------------------------------------------ solution landscape

def hisd_runs(P, parent, settings, seeds):
    L, D = P["L"], P["D"]
    w = np.linalg.eigvalsh(L.hess(P["points"][parent]))
    Emax = 100.0 * max(abs(L.E(x)) for x in P["points"].values())
    recs = []
    for params in settings:
        seeded = params.get("jitter", 0) > 0 or params.get("push") == "random"
        for seed in (seeds if seeded else (None,)):
            C = CountingLandscape(L)
            sl = solution_landscape(C, P["points"][parent], eps=params["eps"] * D, dt=0.1 / np.max(np.abs(w)),
                                    gtol=1e-6 * P["G0"], refine_gtol=1e-10 * P["G0"], same_tol=1e-6 * D,
                                    upward=params["upward"], jitter=params.get("jitter", 0.0),
                                    rng=np.random.default_rng(seed), max_steps=50_000, max_energy=Emax,
                                    push=params.get("push", "signs"))
            found = sorted({name_of(P, nd.x) or "?" for nd in sl.nodes})
            missing = sorted(set(P["points"]) - set(found))
            failed = [s for s in sl.searches if not s["converged"]]
            recs.append(dict(problem=P["name"], task=f"from {parent}", method="HiSD solution landscape",
                             params=params, seed=-1 if seed is None else seed, found=found, missing=missing,
                             n_found=len([f for f in found if f != "?"]), n_total=len(P["points"]),
                             searches=len(sl.searches), failed_searches=[s["message"] for s in failed],
                             edges=[[name_of(P, sl.nodes[i].x), name_of(P, sl.nodes[j].x)] for i, j in sl.edges],
                             index_mismatch=[[sr["k"], sr["child_index"]] for sr in sl.searches
                                             if sr["child_index"] is not None and sr["child_index"] != sr["k"]],
                             counts=C.snapshot().as_dict(), success=not missing,
                             cause=(f"not found: {', '.join(missing)}" if missing else "")
                             + (f"; {len(failed)} of {len(sl.searches)} searches did not converge" if failed else "")))
    return recs


# ------------------------------------------------------------------ minima from random starts

def sampling_runs(P, seeds, rs_settings, bh_settings):
    L, D = P["L"], P["D"]
    minima = {n for n, x in P["points"].items() if classify(L, x).index == 0}
    recs = []
    for n_starts in rs_settings:
        for s in seeds:
            C = CountingLandscape(L)
            f = random_start_minima(C, *P["box"], n_starts, np.random.default_rng(s), same_tol=1e-4 * D)
            found = sorted({name_of(P, x, 1e-4 * D) or "?" for x in f.minima})
            recs.append(dict(problem=P["name"], task="all minima", method="random starts",
                             params=dict(n_starts=n_starts), seed=s, found=found, missing=sorted(minima - set(found)),
                             hits=dict(zip([name_of(P, x, 1e-4 * D) for x in f.minima], f.hits)),
                             failed=f.failed, not_minimum=f.not_minimum, counts=C.snapshot().as_dict(),
                             success=minima <= set(found),
                             cause=f"missed {', '.join(sorted(minima - set(found)))}" if minima - set(found) else ""))
    for params in bh_settings:
        for s in seeds:
            C = CountingLandscape(L)
            h = basin_hopping(C, P["points"][P["start_state"]], params["hops"], params["step"] * D,
                              params["T"] * P["E_scale"], np.random.default_rng(s), same_tol=1e-4 * D)
            found = sorted({name_of(P, x, 1e-4 * D) or "?" for x in h.minima})
            recs.append(dict(problem=P["name"], task="all minima", method="basin hopping", params=params, seed=s,
                             found=found, missing=sorted(minima - set(found)), accepted=h.accepted,
                             first_hop=dict(zip([name_of(P, x, 1e-4 * D) for x in h.minima], h.first_hop)),
                             counts=C.snapshot().as_dict(), success=minima <= set(found),
                             cause=f"missed {', '.join(sorted(minima - set(found)))}" if minima - set(found) else ""))
    return recs


# ------------------------------------------------------------------ the whole comparison

def run(quick=False):
    seeds = SEEDS[:2] if quick else SEEDS
    T35, T30, F = truss_problem(3.5), truss_problem(3.0), frustum_problem()
    for P in (T35, T30, F):
        P["network"] = network(P)
        P["E_scale"] = max(L_E for L_E in (P["L"].E(x) for x in P["points"].values()))
    r = dict(problems={P["name"]: dict(points={k: v.tolist() for k, v in P["points"].items()},
                                       network=P["network"], D=P["D"], G0=P["G0"], n_stationary=P["n_stationary"])
                       for P in (T35, T30, F)})
    for P in (T35, T30):
        Es = {k: P["L"].E(x) for k, x in P["points"].items()}
        r["problems"][P["name"]]["barrier_S1"] = Es["T"] - Es["S1"]
        r["problems"][P["name"]]["barrier_S2"] = Es["T"] - Es["S2"]
    bitss_sets = [("BITSS", dict(f=0.5, alpha=10.0)), ("BITSS", dict(f=0.2, alpha=10.0))]
    band_sets = [("NEB", dict(images=13, k=1.0)), ("string", dict(images=13))]
    if not quick:
        band_sets += [("NEB", dict(images=7, k=1.0)), ("string", dict(images=7))]
    recs = []
    for P, a, b, targets in [(T35, "S2", "S1", {"T"}), (T30, "S2", "S1", {"T"}),
                             (F, "stress-free", "bent+", {"saddle S-B+"}), (F, "bent+", "inverted", {"saddle I-B+"}),
                             (F, "stress-free", "inverted", {"saddle I-B+", "saddle I-B-"}),
                             (F, "bent+", "bent-", {"saddle S-B+", "saddle S-B-"})]:
        extra = [("BITSS", dict(f=0.5, alpha=20.0))] if P is T30 else []
        recs += double_ended_runs(P, a, b, targets, bitss_sets + extra + band_sets, seeds)
    se_sets = [("min-mode climb", dict(max_step=0.01)), ("GAD", dict(dt=0.1))]
    if not quick:
        se_sets += [("min-mode climb", dict(max_step=0.03)), ("GAD", dict(dt=0.3))]
    for P, state in [(T35, "S1"), (T35, "S2"), (T30, "S1"), (T30, "S2"),
                     (F, "stress-free"), (F, "inverted"), (F, "bent+")]:
        targets = {s for s, ends in P["network"].items() if state in ends}
        recs += single_ended_runs(P, state, targets, seeds, se_sets)
    hs = [dict(eps=0.01, upward=False), dict(eps=0.01, upward=True)]
    if not quick:
        hs += [dict(eps=0.001, upward=False), dict(eps=0.1, upward=False),
               dict(eps=0.01, upward=False, push="axes"), dict(eps=0.01, upward=False, push=6),
               dict(eps=0.01, upward=False, push="random"), dict(eps=0.01, upward=False, jitter=0.5)]
    recs += hisd_runs(F, "maximum", hs, seeds)
    recs += hisd_runs(T35, "T", [dict(eps=0.01, upward=False), dict(eps=0.01, upward=True)], seeds)
    rs = (10, 40) if not quick else (10,)
    bh = [dict(hops=100, step=0.5, T=0.3)] + ([] if quick else [dict(hops=100, step=1.0, T=0.3),
                                                              dict(hops=100, step=0.5, T=1.0),
                                                              dict(hops=100, step=1.0, T=1.0)])
    for P in (T35, F):
        recs += sampling_runs(P, seeds, rs, bh)
    r["records"] = recs
    r["table"] = summarize(recs)
    return r


def _key(rec):
    p = ", ".join(f"{k}={v}" for k, v in rec["params"].items())
    return (rec["problem"], rec["task"], rec["method"], p)


def summarize(recs):
    groups = {}
    for rec in recs:
        groups.setdefault(_key(rec), []).append(rec)
    rows = []
    for (problem, task, method, params), rs in groups.items():
        g = [x["counts"]["gradient"] for x in rs]
        gref = [x.get("refine_counts", {}).get("gradient", 0) for x in rs]
        raw = [x["raw_distance"] for x in rs if x.get("success") and "raw_distance" in x]
        h = [x["counts"]["hessian"] for x in rs]
        e = [x["counts"]["energy"] for x in rs]
        causes = Counter(x.get("cause", "") for x in rs if not x["success"])
        reached = Counter(x.get("reached") or ",".join(x.get("found", [])) or "none" for x in rs)
        rows.append(dict(problem=problem, task=task, method=method, params=params, runs=len(rs),
                         successes=sum(x["success"] for x in rs),
                         successes_unperturbed=sum(x["success"] for x in rs if x.get("seed") == -1),
                         runs_unperturbed=sum(1 for x in rs if x.get("seed") == -1),
                         gradient_median=float(np.median(g)), gradient_min=int(min(g)), gradient_max=int(max(g)),
                         refine_gradient_median=float(np.median(gref)),
                         raw_distance_median=float(np.median(raw)) if raw else None,
                         hessian_median=float(np.median(h)), energy_median=float(np.median(e)),
                         reached=dict(reached), failure_causes=dict(causes)))
    return rows


def check(r):
    """Return a list of (name, passed, detail)."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())
    out = []
    t30 = r["problems"]["truss h=3.0"]
    ratio = t30["barrier_S1"] / t30["barrier_S2"]
    e = exp["truss_h3"]
    out.append(compare("truss h = 3.0: barrier out of S2 against the truss example", t30["barrier_S2"], e["barrier_S2"],
                       e["tol_barrier"], e["basis"], e["source"]))
    out.append(compare("truss h = 3.0: barrier ratio S1/S2 against the truss example", ratio, e["ratio"],
                       e["tol_ratio"], e["basis"], e["source"]))
    rows = {(x["problem"], x["task"], x["method"], x["params"]): x for x in r["table"]}

    def row(problem, task, method, params):
        return rows[(problem, task, method, params)]
    recs = r["records"]

    def unperturbed(problem, task, method, params):
        return [x for x in recs if _key(x) == (problem, task, method, params) and x["seed"] == -1][0]
    a = unperturbed("truss h=3.0", "S2 -> S1", "BITSS", "f=0.5, alpha=10.0")
    out.append(("truss h = 3.0, BITSS f = 0.5 from the two states fails (as stated in the truss example)",
                not a["success"], f"reached {a['reached']} (index {a['index']}); {a['cause']}"))
    a = unperturbed("truss h=3.0", "S2 -> S1", "BITSS", "f=0.2, alpha=10.0")
    out.append(("truss h = 3.0, BITSS f = 0.2 from the two states succeeds", a["success"],
                f"reached {a['reached']} (index {a['index']})"))
    # every reference set: Newton search finds 3 (truss) and 9 (frustum) stationary points
    out.append(("reference sets: 3 stationary points (truss), 9 (frustum)",
                r["problems"]["truss h=3.5"]["n_stationary"] == 3 and r["problems"]["truss h=3.0"]["n_stationary"] == 3
                and r["problems"]["frustum"]["n_stationary"] == 9, "Newton from 300-400 random starts"))
    # symmetric start on the frustum: the band methods converge over the maximum
    for method, params in [("NEB", "images=13, k=1.0"), ("string", "images=13")]:
        a = unperturbed("frustum", "stress-free -> inverted", method, params)
        out.append((f"frustum stress-free -> inverted, {method} from the straight start ends at the index-2 maximum",
                    a["index"] == 2, f"reached {a['reached']} (index {a['index']})"))
        rw = row("frustum", "stress-free -> inverted", method, params)
        out.append((f"frustum stress-free -> inverted, {method} from perturbed starts finds an I-B saddle",
                    rw["successes"] - rw["successes_unperturbed"] == rw["runs"] - rw["runs_unperturbed"],
                    f"{rw['successes'] - rw['successes_unperturbed']} of {rw['runs'] - rw['runs_unperturbed']} seeds"))
    # single-ended from the bent state: the softest mode leads to the S-B saddle; the other way fails
    for method, params in [("min-mode climb", "max_step=0.01"), ("GAD", "dt=0.1")]:
        sel = [x for x in recs if _key(x) == ("frustum", "from bent+", method, params)]
        plus = [x for x in sel if x["start"] == "+soft mode"][0]
        minus = [x for x in sel if x["start"] == "-soft mode"][0]
        out.append((f"frustum from bent+, {method}: +soft mode reaches the S-B saddle, -soft mode climbs without bound",
                    plus["success"] and plus["reached"] == "saddle S-B+" and not minus["success"]
                    and "energy cap" in minus["cause"] and "stayed positive" in minus["cause"],
                    f"+: {plus['reached']}; -: {minus['cause']}"))
    reached = {m: {x["reached"] for x in recs if x["problem"] == "frustum" and x["task"] == "from bent+"
                   and x["method"] == m and x["success"]} for m in ("min-mode climb", "GAD")}
    out.append(("frustum from bent+: the min-mode climb never reaches the I-B saddle (it lies along the stiff mode)",
                "saddle I-B+" not in reached["min-mode climb"], f"reached {sorted(reached['min-mode climb'])}"))
    out.append(("frustum from bent+: GAD reaches the I-B saddle from some start directions (its direction relaxes "
                "gradually)", "saddle I-B+" in reached["GAD"], f"reached {sorted(reached['GAD'])}"))
    # solution landscape on the frustum
    hs = [x for x in recs if x["method"] == "HiSD solution landscape" and x["problem"] == "frustum"]
    down = [x for x in hs if x["params"] == dict(eps=0.01, upward=False)][0]
    up = [x for x in hs if x["params"] == dict(eps=0.01, upward=True)][0]
    out.append(("frustum, downward search from the maximum (every lower index) finds 7 of 9 points, all but the "
                "two S-B saddles", down["n_found"] == 7 and set(down["missing"]) == {"saddle S-B+", "saddle S-B-"},
                f"found {down['found']}; missing {down['missing']}"))
    variants = [x for x in hs if not x["params"].get("upward")]
    sets = {tuple(x["found"]) for x in variants}
    out.append(("frustum, downward search: the same points for every push choice, eps and jittered start",
                len(sets) == 1, f"{len(variants)} downward runs ("
                + "; ".join(sorted({", ".join(f"{k}={v}" for k, v in x["params"].items()) for x in variants}))
                + f"): {len(sets)} distinct set(s) of points"))
    out.append(("frustum, downward plus upward search finds all 9 points", up["n_found"] == 9,
                f"found {up['n_found']} of 9"))
    # minima from random starts
    for method, params in [("random starts", "n_starts=10"), ("basin hopping", "hops=100, step=0.5, T=0.3")]:
        rw = row("frustum", "all minima", method, params)
        out.append((f"frustum, {method} ({params}): runs that found all 4 minima", True,
                    f"{rw['successes']} of {rw['runs']}; median gradient evaluations {rw['gradient_median']:.0f}"))
    return out


# Categorical colours in fixed order, one per method, the same in every panel.
COLOR = {"BITSS": "#2a78d6", "NEB": "#eb6834", "string": "#1baf7a", "min-mode climb": "#eda100",
         "GAD": "#e87ba4", "HiSD solution landscape": "#008300", "random starts": "#6250d6",
         "basin hopping": "#e34948"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
SHORT = {("BITSS", "f=0.5, alpha=10.0"): "BITSS, f = 0.5", ("BITSS", "f=0.2, alpha=10.0"): "BITSS, f = 0.2",
         ("NEB", "images=13, k=1.0"): "elastic band, 13 images", ("string", "images=13"): "string, 13 images",
         ("min-mode climb", "max_step=0.01"): "min-mode climb", ("GAD", "dt=0.1"): "gentlest ascent",
         ("HiSD solution landscape", "eps=0.01, upward=False"): "HiSD, downward",
         ("HiSD solution landscape", "eps=0.01, upward=True"): "HiSD, downward + upward",
         ("random starts", "n_starts=10"): "random starts, 10",
         ("basin hopping", "hops=100, step=0.5, T=0.3"): "basin hopping, step 0.5 D",
         ("basin hopping", "hops=100, step=1.0, T=0.3"): "basin hopping, step 1.0 D"}


def _style(ax):
    ax.set_facecolor("#fcfcfb")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelcolor="#52514e", labelsize=8)


def _frustum_map(ax, F):
    zs, ps = np.linspace(-1.3, 1.3, 201), np.linspace(-1.5, 1.5, 221)
    Z, Pm = np.meshgrid(zs, ps)
    U = FM.energy((Z, Pm), F["gamma"])
    ax.contour(Z, Pm, U, levels=np.linspace(0, 5, 26), colors=GRID, linewidths=0.7)
    for n, x in F["points"].items():
        k = classify(F["L"], x).index
        ax.plot(*x, ["o", "X", "^"][k], color=["#52514e", INK, INK][k], ms=7 if k else 6,
                mfc="white" if k else "#52514e", mew=1.0, zorder=5)
    ax.set_xlim(-1.3, 1.3), ax.set_ylim(-1.5, 1.5), ax.set_aspect("equal")
    ax.set_xlabel(r"$\zeta/\bar\zeta$", fontsize=9), ax.set_ylabel(r"$r\varphi/\bar\zeta$", fontsize=9)


def plot(r, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T30, F = truss_problem(3.0), frustum_problem()
    fig = plt.figure(figsize=(13.5, 12.5), facecolor="#fcfcfb")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 2.3], hspace=0.16, wspace=0.3,
                          left=0.14, right=0.97, top=0.97, bottom=0.05)

    # (a) truss h = 3.0: energy of the image that starts in the shallow state S2, round by round
    ax = fig.add_subplot(gs[0, 0])
    _style(ax)
    L = T30["L"]
    E = {k: L.E(x) for k, x in T30["points"].items()}
    gap = E["T"] - E["S2"]
    for f, ls in ((0.5, "--"), (0.2, "-")):
        res = bitss(L, T30["points"]["S2"], T30["points"]["S1"], f=f, alpha=10.0, beta=0.1, refine=False)
        d0 = np.linalg.norm(T30["points"]["S2"] - T30["points"]["S1"])
        d = np.array([h[0] for h in res.history]) / d0
        e = np.array([h[1] for h in res.history])
        ax.plot(np.concatenate([[1.0], d]), np.concatenate([[E["S2"]], e]), ls, color=COLOR["BITSS"], lw=2,
                label=f"f = {f}")
    ax.axhline(E["T"], color=MUTED, lw=0.8)
    ax.axhline(E["S2"], color=MUTED, lw=0.8)
    ax.text(2e-6, E["T"], "saddle T", fontsize=7, color="#52514e", va="bottom", ha="right")
    ax.text(2e-6, E["S2"], "state S2", fontsize=7, color="#52514e", va="bottom", ha="right")
    ax.set_ylim(E["S2"] - 2.5 * gap, E["T"] + 0.8 * gap)
    ax.annotate(f"f = 0.5: below S2 after round 1,\nends in S1 (E = {E['S1']:.2f})", xy=(0.45, E["S2"] - 2.4 * gap),
                xytext=(0.06, E["S2"] - 1.6 * gap), fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    ax.set_xscale("log"), ax.set_xlim(1.5, 1e-6)
    ax.set_xlabel("target distance between the images / initial distance", fontsize=8)
    ax.set_ylabel("energy of the image that starts at S2", fontsize=8)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.set_title("(a) BITSS on the truss, h = 3.0", fontsize=9, loc="left", color=INK)

    # (b) frustum, stress-free -> inverted: elastic band from the straight start and from a perturbed start
    ax = fig.add_subplot(gs[0, 1])
    _style(ax)
    _frustum_map(ax, F)
    xa, xb = F["points"]["stress-free"], F["points"]["inverted"]
    lam = max(np.max(np.linalg.eigvalsh(F["L"].hess(xa))), np.max(np.linalg.eigvalsh(F["L"].hess(xb))))
    t = np.linspace(0, 1, 13)[:, None]
    for seed, ls, lab in ((None, ":", "straight start: over the maximum"), (0, "-", "perturbed start: through a bent state")):
        init = (1 - t) * xa + t * xb
        if seed is not None:
            init[1:-1] += 0.05 * F["D"] * np.random.default_rng(1000 + seed).normal(size=init[1:-1].shape)
        band = neb(F["L"], init, k=lam, ftol=1e-6 * F["G0"], climb_after=2e-2 * F["G0"],
                   dt=0.1 / np.sqrt(lam), dt_max=1.0 / np.sqrt(lam))
        ax.plot(band.images[:, 0], band.images[:, 1], ls, marker="o", ms=3.5, color=COLOR["NEB"], lw=1.8, label=lab)
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    ax.set_title("(b) elastic band, folded to deployed", fontsize=9, loc="left", color=INK)

    # (c) frustum, single-ended searches from the bent state
    ax = fig.add_subplot(gs[0, 2])
    _style(ax)
    _frustum_map(ax, F)
    xs = F["points"]["bent+"]
    w, V = np.linalg.eigh(F["L"].hess(xs))
    Emax = 100.0 * max(abs(F["L"].E(x)) for x in F["points"].values())
    u4 = np.random.default_rng(4).normal(size=2)
    u4 /= np.linalg.norm(u4)
    runs = [("min-mode climb", V[:, 0], "min-mode climb, +soft mode: saddle S-B", "-"),
            ("min-mode climb", -V[:, 0], "min-mode climb, -soft mode: no saddle", "--"),
            ("GAD", u4, "GAD, start 60° off the soft mode: saddle I-B", "-")]
    for method, u, lab, ls in runs:
        x0 = xs + 0.005 * F["D"] * u
        if method == "min-mode climb":
            res = min_mode_climb(F["L"], x0, u, max_step=0.01 * F["D"], gtol=1e-6 * F["G0"], max_energy=Emax)
        else:
            res = gentlest_ascent(F["L"], x0, u, dt=0.1 / w[-1], gtol=1e-6 * F["G0"], max_step=0.03 * F["D"],
                                  max_energy=Emax)
        ax.plot(res.path[:, 0], res.path[:, 1], ls, color=COLOR[method], lw=2.2, label=lab)
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    ax.set_title("(c) single-ended searches from the bent state", fontsize=9, loc="left", color=INK)

    # (d) cost and success of every method on every task
    ax = fig.add_subplot(gs[1, :])
    _style(ax)
    wanted = [("BITSS", "f=0.5, alpha=10.0"), ("BITSS", "f=0.2, alpha=10.0"), ("NEB", "images=13, k=1.0"),
              ("string", "images=13"), ("min-mode climb", "max_step=0.01"), ("GAD", "dt=0.1"),
              ("HiSD solution landscape", "eps=0.01, upward=False"), ("HiSD solution landscape", "eps=0.01, upward=True"),
              ("random starts", "n_starts=10"), ("basin hopping", "hops=100, step=0.5, T=0.3"),
              ("basin hopping", "hops=100, step=1.0, T=0.3")]
    tasks = []
    for row in r["table"]:
        key = (row["problem"], row["task"])
        if key not in tasks:
            tasks.append(key)
    keep = {("truss h=3.0", "from S2"), ("frustum", "from bent+"), ("frustum", "from stress-free")}
    rows = []
    for problem, task in tasks:
        sel = [x for x in r["table"] if (x["problem"], x["task"]) == (problem, task)
               and (x["method"], x["params"]) in wanted]
        if not sel or (task.startswith("from ") and (problem, task) not in keep and "HiSD" not in sel[0]["method"]):
            continue
        sel.sort(key=lambda x: wanted.index((x["method"], x["params"])))
        rows.append(("header", f"{problem}: {task}"))
        rows += [("row", x) for x in sel]
    y = 0
    labels, yticks = [], []
    for kind, x in rows:
        if kind == "header":
            y += 0.6
            ax.text(1.2, -y, x, fontsize=8, fontweight="bold", color=INK, va="center")
            y += 1
            continue
        c = COLOR[x["method"]]
        full = x["successes"] == x["runs"]
        ax.plot([max(x["gradient_min"], 1), x["gradient_max"]], [-y, -y], color=c, lw=1.2)
        ax.plot(max(x["gradient_median"], 1), -y, "o", ms=7, color=c, mfc=c if full else "white", mew=1.6)
        ax.text(2.6e5, -y, f"{x['successes']}/{x['runs']}", fontsize=7.5, va="center", color=INK)
        labels.append(SHORT[(x["method"], x["params"])])
        yticks.append(-y)
        y += 1
    ax.set_yticks(yticks)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(1, 6e5)
    ax.set_ylim(-y, 0.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("gradient evaluations: median (dot) and range over all starts; filled dot = every start "
                  "succeeded, open = some failed; right: successes / runs", fontsize=8)
    ax.set_title("(d) every method on every task (Hessian methods also evaluate one Hessian per step)",
                 fontsize=9, loc="left", color=INK)
    fig.savefig(filename, dpi=90, facecolor=fig.get_facecolor())
    plt.close(fig)


# ------------------------------------------------------------------ output

def table_text(r):
    lines = ["| problem | task | method | settings | success (all starts) | unperturbed start | gradient evals, median [min, max] | + Newton refinement | Hessian evals, median | raw distance / D | failures |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["table"]:
        fail = "; ".join(f"{n}x {c}" for c, n in x["failure_causes"].items()) or "none"
        unp = f"{x['successes_unperturbed']}/{x['runs_unperturbed']}" if x["runs_unperturbed"] else "-"
        rawd = f"{x['raw_distance_median']:.1e}" if x.get("raw_distance_median") is not None else "-"
        lines.append(f"| {x['problem']} | {x['task']} | {x['method']} | {x['params']} | {x['successes']}/{x['runs']} | "
                     f"{unp} | {x['gradient_median']:.0f} [{x['gradient_min']}, {x['gradient_max']}] | "
                     f"{x['refine_gradient_median']:.0f} | {x['hessian_median']:.0f} | {rawd} | {fail} |")
    return "\n".join(lines)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    r = run(quick=quick)
    print(table_text(r))
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if "--plot" in sys.argv:
        (HERE / "methods.json").write_text(json.dumps(dict(problems=r["problems"], table=r["table"],
                                                           records=r["records"]), indent=1, default=str))
        plot(r, HERE / "methods.png")
        print(f"saved {HERE / 'methods.json'} and {HERE / 'methods.png'}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)
