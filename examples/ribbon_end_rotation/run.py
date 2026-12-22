"""Ribbon with a rotated end: stable shapes, folds, transition states and paths.

    python examples/ribbon_end_rotation/run.py                  # the default case, with checks
    python examples/ribbon_end_rotation/run.py --study folds    # fold angles of Figs. 5 and 10
    python examples/ribbon_end_rotation/run.py --study convergence
    python examples/ribbon_end_rotation/run.py --study skip     # energy release, snap tests (dW/L = 0.40)
    python examples/ribbon_end_rotation/run.py --study fast     # the paper's fast-rotation runs (Figs. 10, 12, 13)
    python examples/ribbon_end_rotation/run.py --study delay    # delayed snap against rotation rate (Fig. 8)
    python examples/ribbon_end_rotation/run.py --study methods  # survey methods side by side

The clamped ribbon of Huang, Yu, Vella, Hsia and Liu, J. Mech. Phys. Solids 190,
105721 (2024): L = 1 m, W = 0.2 m, h = 0.01 m, E = 100 MPa, EI1/EI2 = 400,
GJ/EI2 = 1.4562, as a discrete elastic rod with N = 200 nodes
(:mod:`reconfig.models.discrete_elastic_rod`). The right end is moved to
(L - dL, -dW, 0); the left end is rotated by alpha about +e_y. The default case
is dL/L = 0.40, dW/L = 0.37 (the paper's Fig. 4):

1. stable shapes at alpha = 0 from random starts (several seeds);
2. the branches of all four shapes against alpha by arc-length continuation, through
   their folds (alpha_c1: U+S+ disappears; alpha_c2: U+S- disappears; U-S+ also folds),
   the number of stable shapes in each range of alpha, and random starts at alpha =
   0.1, 0.3 and 0.5 against the minima on the branches;
3. the transition states at alpha = 0 and alpha = 0.3 (Newton-refined, index from
   the inertia of the Hessian) and the minima each one connects (steepest descent
   in the mass metric, the path of the overdamped motion);
4. the barrier falling to zero at each fold, against the normal form of a fold;
5. where each snap leads;
6. the curvature distributions of the four modes against the four panels of the
   paper's Fig. A.15, and the planar fold of the beam against the small-slope theory
   (Eq. 37).

Shapes are named by the signs of z(1/2) and of m1(1/2) . e_y at alpha = 0 (p. 3 of
the paper); see SETUP.md for the paper's own names of the lower shapes.
Energies in J, lengths in m, angles in rad. Writes results/default.json and the
figures bifurcation.png, landscape.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import reconfig.jax as rj  # noqa: E402,F401  (64-bit JAX)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import landscape as LS  # noqa: E402
from reconfig.checks import compare  # noqa: E402
from ribbon import Ribbon  # noqa: E402

DL, DW = 0.40, 0.37
PAPER = json.loads((HERE / "paper_data.json").read_text())


def _mid(R, u, a, dL=DL, dW=DW):
    z, ny = R.mid(u, a, dL, dW)
    return dict(z=z, m1y=ny)


def saddles_at(R, branches, alpha, M, dL=DL, dW=DW, log=print):
    """Refine every index-1 piece of the stored branches at alpha; descend from each."""
    out, seen = [], []
    for name, b in branches.items():
        for piece in LS.split_at_folds(b):
            a, c = piece
            if set(b.index[a + 1:c - 1].tolist()) != {1}:
                continue
            st = LS.on_branch(b, piece, alpha)
            if st is None:
                continue
            r, idx = LS.refine(R, st["x"], alpha, dL, dW)
            if not r.converged or any(np.linalg.norm(r.x - x) < 1e-6 for x in seen):
                continue
            seen.append(r.x)
            w, V = LS.lowest_mode(R, r.x, alpha, dL, dW, k=2)
            ends = []
            for sgn in (+1, -1):
                # descend until |g| <= gtol (stop = 1): at a soft saddle the kicked gradient is already small
                p = LS.descent_path(R, r.x + sgn * 1e-3 * V[:, 0] / np.max(np.abs(V[:, 0])), alpha, dL, dW, M,
                                    stop=1.0)
                ends.append(dict(name=R.mode_name(p["x"][-1], alpha, dL, dW), energy=float(p["energy"][-1]),
                                 index=R.index(p["x"][-1], alpha, dL, dW), converged=bool(p["converged"]),
                                 path_energy=p["energy"].tolist(), path_s=p["s"].tolist(),
                                 path_mid=[R.mid(x, alpha, dL, dW) for x in p["x"][::max(1, len(p["x"]) // 40)]]))
            s = dict(alpha=alpha, from_branch=name, energy=r.energy, index=idx, grad_max=r.grad_max,
                     lowest=w.tolist(), ends=ends, **_mid(R, r.x, alpha, dL, dW))
            out.append(s)
            log(f"  saddle at alpha = {alpha:g} (branch from {name}): E = {r.energy:.6f} J, index {idx}, "
                f"z = {s['z']:+.4f}, m1y = {s['m1y']:+.4f}; descends to {ends[0]['name']} ({ends[0]['energy']:.6f}) "
                f"and {ends[1]['name']} ({ends[1]['energy']:.6f})")
    return out


def run(n_nodes=200, seeds=range(3), seeds_alpha=None, log=print):
    # random starts at other rotations: more at alpha = 0.1, the only one of the three with three stable shapes
    seeds_alpha = seeds_alpha or {0.1: range(10), 0.3: range(3), 0.5: range(3)}
    t0 = time.time()
    R = Ribbon(n_nodes)
    M = R.mass_diagonal()
    out = dict(n_nodes=n_nodes, dL=DL, dW=DW, unknowns=R.n)
    log(f"ribbon: N = {n_nodes} nodes, {R.n} unknowns; dL/L = {DL}, dW/L = {DW}")

    # 1. stable shapes at alpha = 0
    best, runs = R.find_modes(DL, DW, 0.0, seeds=seeds, log=log)
    out["random_starts"] = runs
    out["modes"] = {k: dict(energy=v[1], index=R.index(v[0], 0.0, DL, DW), **_mid(R, v[0], 0.0))
                    for k, v in sorted(best.items())}
    log(f"stable shapes at alpha = 0: {', '.join(f'{k} {v[1]:.8f} J' for k, v in sorted(best.items()))}")

    # 2. branches of all four shapes, alpha increasing from alpha = 0 (through the folds)
    branches = {}
    branches["U+S+"] = LS.trace_branch(R, best["U+S+"][0], DL, DW, folds=2, lam_min=-0.6, lam_max=1.0)
    branches["U+S-"] = LS.trace_branch(R, best["U+S-"][0], DL, DW, folds=None, lam_min=-0.02, lam_max=1.0,
                                       max_points=800)
    branches["U-S+"] = LS.trace_branch(R, best["U-S+"][0], DL, DW, folds=2, lam_min=-0.6, lam_max=1.0)
    c1, c2 = branches["U+S+"].folds[0], branches["U+S-"].folds[0]
    c3 = branches["U-S+"].folds[0]
    out["fold_c1"] = dict(alpha=c1["lam"], energy=c1["energy"], **_mid(R, c1["x"], c1["lam"]))
    out["fold_c2"] = dict(alpha=c2["lam"], energy=c2["energy"], **_mid(R, c2["x"], c2["lam"]))
    out["fold_UmSp"] = dict(alpha=c3["lam"], energy=c3["energy"], **_mid(R, c3["x"], c3["lam"]))
    if len(branches["U+S+"].folds) > 1:
        out["fold_c1_back"] = dict(alpha=branches["U+S+"].folds[1]["lam"])
    log(f"folds: alpha_c1 = {c1['lam']:.6f} (U+S+), alpha_c2 = {c2['lam']:.6f} (U+S-), {c3['lam']:.6f} (U-S+)")
    # the lower shape U-S- (no fold for alpha >= 0 up to 1)
    b_low = LS.trace_branch(R, best["U-S-"][0], DL, DW, folds=1, lam_min=-0.05, lam_max=1.0)
    out["branches"] = {k: dict(alpha=b.lam.tolist(), energy=b.energy.tolist(), index=b.index.tolist(),
                               z=[o[0] for o in b.observed], m1y=[o[1] for o in b.observed])
                       for k, b in list(branches.items()) + [("U-S-", b_low)]}
    # how far each shape stays stable as alpha grows from 0, and the number of stable shapes in each range
    reach = {}
    for k, b in list(branches.items()) + [("U-S-", b_low)]:
        up = [f["lam"] for f in b.folds if f["lam"] > 0]
        reach[k] = dict(until=float(up[0]) if up else float(b.lam.max()), fold=bool(up))
    ends = sorted({v["until"] for v in reach.values()})
    counts, lo = [], 0.0
    for hi in ends:
        alive = sorted(k for k, v in reach.items() if v["until"] >= hi)
        counts.append(dict(alpha_from=lo, alpha_to=hi, count=len(alive), shapes=alive))
        lo = hi
    out["stable_reach"], out["stable_counts"] = reach, counts
    log("stable shapes: " + "; ".join(f"{c['alpha_from']:.6f} to {c['alpha_to']:.6f}: {c['count']} ({', '.join(c['shapes'])})"
                                      for c in counts))

    # 2b. stable shapes from random starts at other end rotations, against the minima on the four branches
    out["random_minima"] = {}
    for alpha, sd in seeds_alpha.items():
        found, runs_a = R.find_modes(DL, DW, alpha, seeds=sd)
        energies = sorted({round(v[1], 6) for v in found.values()})
        on_branches = {}
        for k, b in list(branches.items()) + [("U-S-", b_low)]:
            for piece in LS.split_at_folds(b):
                st = LS.on_branch(b, piece, alpha)
                if st is not None and st["index"] == 0:
                    r, idx = LS.refine(R, st["x"], alpha, DL, DW)
                    if idx == 0:
                        on_branches[k] = round(r.energy, 6)
        out["random_minima"][str(alpha)] = dict(random=energies, branches=sorted(set(on_branches.values())),
                                                branch_names={k: v for k, v in sorted(on_branches.items())},
                                                random_names=sorted(found), starts=len(runs_a),
                                                converged=sum(r["converged"] for r in runs_a))
        log(f"  alpha = {alpha}: minima from {len(runs_a)} random starts {energies} ({', '.join(sorted(found))}); "
            f"on the branches {dict(sorted(on_branches.items()))}")

    # 3. transition states at alpha = 0 and 0.3, and what they connect
    out["saddles"] = {}
    for alpha in (0.0, 0.3):
        out["saddles"][str(alpha)] = saddles_at(R, branches, alpha, M, log=log)
    minima_03 = {}
    for name, b in (("U+S-", branches["U+S-"]), ("U-S-", b_low)):
        st = LS.on_branch(b, LS.split_at_folds(b)[0], 0.3)
        r, idx = LS.refine(R, st["x"], 0.3, DL, DW)
        minima_03[name] = dict(energy=r.energy, index=idx)
    out["minima_alpha_0.3"] = minima_03

    # 4. barrier against the distance to each fold, and the normal form
    out["fold_law"] = {}
    for key, fold, b in (("c1", c1, branches["U+S+"]), ("c2", c2, branches["U+S-"])):
        nf = LS.fold_normal_form(R, fold, DL, DW)
        rows = []
        for eps in (1e-2, 1e-3, 1e-4):
            p = LS.pair_near_fold(R, fold, nf, eps, DL, DW, branch=b)
            rows.append(dict(eps=eps, barrier=p["barrier"], normal_form=p["normal_form"],
                             index_min=p["min"]["index"], index_saddle=p["saddle"]["index"]))
            log(f"  fold {key}: eps = {eps:.0e}: barrier {p['barrier']:.6e} J, normal form {p['normal_form']:.6e}, "
                f"ratio {p['barrier'] / p['normal_form']:.5f}, indices {p['min']['index']}, {p['saddle']['index']}")
        e = np.array([r["eps"] for r in rows])
        bar = np.array([r["barrier"] for r in rows])
        slope = float(np.polyfit(np.log(e), np.log(bar), 1)[0])
        # 5. where the snap leads
        path, _ = LS.snap_destination(R, fold, DL, DW, M)
        dest = R.mode_name(path["x"][-1], path["alpha"], DL, DW)
        out["fold_law"][key] = dict(A=nf["A"], b=nf["b"], prefactor=nf["prefactor"], rows=rows, slope=slope,
                                    snap_to=dest, snap_index_end=R.index(path["x"][-1], path["alpha"], DL, DW),
                                    released=float(path["energy"][0] - path["energy"][-1]))
        log(f"  fold {key}: log-log slope {slope:.4f}; the snap ends in {dest}, releasing "
            f"{out['fold_law'][key]['released']:.4f} J")

    # 6a. curvature distributions of the four modes (Fig. A.15): extremes of kappa2 * l and tau * l
    l = R.rod.edge_length
    out["curvature"] = {}
    for name, (u, _) in best.items():
        st = R.rod.strains(R.q_of(jnp.asarray(u), 0.0, DL, DW))
        k2, tau, k1 = (np.asarray(st[c]) * l for c in ("kappa2", "tau", "kappa1"))
        out["curvature"][name] = dict(kappa2_max=float(k2.max()), kappa2_min=float(k2.min()),
                                      tau_max=float(tau.max()), tau_min=float(tau.min()),
                                      kappa1_absmax=float(np.abs(k1).max()))
    # 6b. the four shapes against the four panels of the paper's Fig. A.15 (labelled there A U+S+, B U+S-,
    # C U-S+, D U-S-): largest difference over the interior nodes of kappa2 l, and of tau l with either sign
    s_int = np.arange(1, n_nodes - 1) / (n_nodes - 1)

    def panel(key, c):
        p = np.asarray(PAPER["figA15"][key][c])
        o = np.argsort(p[:, 0])
        return np.interp(s_int, p[o, 0], p[o, 1])

    out["figA15"] = {}
    for name, (u, _) in sorted(best.items()):
        st = R.rod.strains(R.q_of(jnp.asarray(u), 0.0, DL, DW))
        k2, tau = (np.asarray(st[c]) * l for c in ("kappa2", "tau"))
        rows = {key: dict(kappa2=float(np.max(np.abs(panel(key, "kappa2") - k2))),
                          tau_same_sign=float(np.max(np.abs(panel(key, "tau") - tau))),
                          tau_opposite_sign=float(np.max(np.abs(panel(key, "tau") + tau)))) for key in "ABCD"}
        near = min(rows, key=lambda key: max(rows[key]["kappa2"], min(rows[key]["tau_same_sign"], rows[key]["tau_opposite_sign"])))
        out["figA15"][name] = dict(panels=rows, closest=near)
        log(f"  {name} against Fig. A.15: closest panel {near} (kappa2 within {rows[near]['kappa2']:.4f}, tau within "
            f"{rows[near]['tau_same_sign']:.4f} with the same sign, {rows[near]['tau_opposite_sign']:.4f} with the opposite)")
    # in the paper itself: panel C against panel A with both curves reversed in sign, at the same s
    out["figA15_C_vs_minus_A"] = {c: float(np.max(np.abs(panel("C", c) + panel("A", c)))) for c in ("kappa2", "tau")}
    log(f"  Fig. A.15 panel C against minus panel A: kappa2 within {out['figA15_C_vs_minus_A']['kappa2']:.4f}, "
        f"tau within {out['figA15_C_vs_minus_A']['tau']:.4f}")
    # 6c. the planar beam (dW = 0): fold of the upper branch against Eq. (37)
    out["beam"] = {}
    for dl in (0.20, 0.40):
        u0 = R.buckled_guess(dl, 0.0, +1)
        from reconfig.jax.newton import newton_minimize
        r = newton_minimize(R.energy, u0, R.plan, args=(0.0, dl, 0.0), gtol=1e-7, radius=0.05)
        b = LS.trace_branch(R, r.x, dl, 0.0, folds=1, lam_min=-0.1, lam_max=2.0, gtol=1e-7)
        f = b.folds[0]
        z, _ = R.mid(f["x"], f["lam"], dl, 0.0)
        out["beam"][str(dl)] = dict(alpha_fold=f["lam"], mu_fold=f["lam"] / np.sqrt(dl), Z_fold=z / np.sqrt(dl),
                                    index_before=int(max(b.index[b.t_lam > 0])))
        log(f"  beam dL/L = {dl}: alpha_fold = {f['lam']:.6f}, mu = {f['lam'] / np.sqrt(dl):.5f}, "
            f"Z = {z / np.sqrt(dl):.5f}")
    out["wall_time_s"] = time.time() - t0
    return out


def check(r):
    """(name, passed, detail) for every check, against expected.toml."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []

    def near(name, value, against, unit=""):
        e = exp[name]
        rel = "rtol" in e
        out.append(compare(f"{name}: {against}", value, e["value"], e["rtol"] if rel else e["tol"], e["basis"], e["from"],
                           relative=rel, unit=unit))

    m = r["modes"]
    names = sorted(m)
    out.append(("four stable shapes at alpha = 0 (U+S+, U+S-, U-S+, U-S-)", names == ["U+S+", "U+S-", "U-S+", "U-S-"],
                ", ".join(names)))
    Es = [m[k]["energy"] for k in names]
    out.append(("spread of the energies of the four shapes (equal by symmetry)", max(Es) - min(Es) < 1e-7,
                f"spread {max(Es) - min(Es):.1e} J (limit 1e-7 J)"))
    out.append(("each shape has no negative eigenvalue", all(m[k]["index"] == 0 for k in names),
                str([m[k]["index"] for k in names])))
    def within(a, b, tol=1e-5):
        return all(any(abs(x - y) < tol for y in b) for x in a)

    for a_, v in r.get("random_minima", {}).items():
        # minima are compared by energy; starts that stop at the step limit reach no minimum (see the detail).
        # These test the random-start survey against the minima on the traced branches, not against the paper.
        names = v.get("branch_names", {})
        out.append((f"alpha = {a_}: random starts against the four branches: every minimum the starts reach lies on a "
                    f"branch", within(v["random"], v["branches"]),
                    f"minima from the random starts {v['random']} J vs on the branches {v['branches']} J, matched within "
                    f"1e-5 J ({v['converged']} of {v['starts']} starts converged)"))
        missed = [k for k, e in names.items() if not within([e], v["random"])]
        out.append((f"alpha = {a_}: random starts against the four branches: every stable shape on the branches is "
                    f"reached by a start", within(v["branches"], v["random"]),
                    f"branch minima: {', '.join(f'{k} {e} J' for k, e in names.items())}; not reached by the "
                    f"{v['starts']} random starts: {', '.join(missed) or 'none'} (energies matched within 1e-5 J; a test "
                    f"of the random-start survey, not a comparison with the paper)"))
    near("alpha_c1", r["fold_c1"]["alpha"], "first fold against the discrete-model symbol of Fig. 5B/5D (read)", "rad")
    near("alpha_c2", r["fold_c2"]["alpha"], "second fold against the discrete-model symbol of Fig. 5B/5D (read)", "rad")
    near("z_mid_alpha0", m["U+S-"]["z"], "midpoint height at alpha = 0 against Fig. 4B (read)", "L")
    near("z_mid_fold_c1", r["fold_c1"]["z"], "midpoint height at the first fold against Fig. 4B (read)", "L")
    near("z_mid_fold_c2", r["fold_c2"]["z"], "midpoint height at the second fold against Fig. 4 (read)", "L")
    s0 = {s["from_branch"]: s for s in r["saddles"]["0.0"]}
    s1, s2 = s0.get("U+S+"), s0.get("U+S-")
    ok = s1 is not None and s1["index"] == 1 and {e["name"] for e in s1["ends"]} == {"U+S+", "U+S-"}
    out.append(("saddle U+S+ | U+S- at alpha = 0: index 1, descends to both", ok,
                f"index {s1['index'] if s1 else None}, ends {[e['name'] for e in s1['ends']] if s1 else None}"))
    ok = s2 is not None and s2["index"] == 1 and {e["name"] for e in s2["ends"]} == {"U+S-", "U-S-"}
    out.append(("saddle U+S- | U-S- at alpha = 0: index 1, descends to both", ok,
                f"index {s2['index'] if s2 else None}, ends {[e['name'] for e in s2['ends']] if s2 else None}"))
    if s1 and s2:
        near("barrier_SS_alpha0", s1["energy"] - m["U+S+"]["energy"],
             "barrier U+S+ to U+S- at alpha = 0 against the stored value (no published value)", "J")
        near("barrier_UU_alpha0", s2["energy"] - m["U+S-"]["energy"],
             "barrier U+S- to U-S- at alpha = 0 against the stored value (no published value)", "J")
    s03 = sorted(r["saddles"]["0.3"], key=lambda s: s["energy"])
    low = s03[0] if s03 else None
    ok = low is not None and low["index"] == 1 and {e["name"] for e in low["ends"]} == {"U+S-", "U-S-"}
    out.append(("lowest saddle at alpha = 0.3 joins U+S- and U-S-", ok,
                f"E {low['energy']:.5f}, ends {[e['name'] for e in low['ends']]}" if low else "none"))
    for key in ("c1", "c2"):
        fl = r["fold_law"][key]
        ratio = fl["rows"][1]["barrier"] / fl["rows"][1]["normal_form"]
        out.append((f"barrier near fold {key} against the normal form of a fold (eps = 1e-3)", abs(ratio - 1) < 0.01,
                    f"barrier / normal form {ratio:.5f}, difference {ratio - 1:+.5f} (limit 0.01)"))
        out.append((f"log-log slope of the barrier near fold {key} against 3/2 (1e-4 <= eps <= 1e-2)",
                    abs(fl["slope"] - 1.5) < 0.01, f"slope {fl['slope']:.4f}, difference {fl['slope'] - 1.5:+.4f} (limit 0.01)"))
        ok = all(row["index_min"] == 0 and row["index_saddle"] == 1 for row in fl["rows"])
        out.append((f"near fold {key}: a minimum and an index-1 saddle", ok, ""))
    out.append(("snap at alpha_c1 leads to U+S- (paper: path 2, first snap)", r["fold_law"]["c1"]["snap_to"] == "U+S-",
                r["fold_law"]["c1"]["snap_to"]))
    out.append(("snap at alpha_c2 leads to the lower shape U-S- (paper's U-S+, path 1)",
                r["fold_law"]["c2"]["snap_to"] == "U-S-", r["fold_law"]["c2"]["snap_to"]))
    cv = r["curvature"]
    near("kappa2_l_max_UpSp", cv["U+S+"]["kappa2_max"], "largest kappa2 L/(N-1) of U+S+ against Fig. A.15A (read)", "rad")
    near("kappa2_l_min_UpSp", cv["U+S+"]["kappa2_min"], "smallest kappa2 L/(N-1) of U+S+ against Fig. A.15A (read)", "rad")
    near("tau_l_absmax_UpSp", max(abs(cv["U+S+"]["tau_max"]), abs(cv["U+S+"]["tau_min"])),
         "largest |tau| L/(N-1) of U+S+ against Fig. A.15A (read)", "rad")
    near("mu_fold_beam_dL020", r["beam"]["0.2"]["mu_fold"], "fold of the planar beam at dL/L = 0.20 against Eq. (37)")
    near("alpha_fold_beam_dL040", r["beam"]["0.4"]["alpha_fold"],
         "fold of the planar beam at dL/L = 0.40 against Eq. (37) (a guard on the code)", "rad")
    return out


def plot(r, folder=HERE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    blue, orange, aqua, purple = "#2a78d6", "#eb6834", "#1baf7a", "#8c5fc4"
    four = [("U+S+", orange), ("U+S-", blue), ("U-S+", purple), ("U-S-", aqua)]
    four = [(k, c) for k, c in four if k in r["branches"]]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted})

    def style(ax):
        ax.grid(color=grid, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # bifurcation diagram against the paper's Fig. 4
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for k, col in four:
        lab = f"from {k}"
        b = r["branches"][k]
        a, z, idx = map(np.asarray, (b["alpha"], b["z"], b["index"]))
        for want, ls in ((0, "-"), (1, "--")):
            if not np.any(idx == want):
                continue
            zz = np.where(idx == want, z, np.nan)
            ax[0].plot(a, zz, ls, color=col, lw=1.8, label=f"{lab} ({'stable' if want == 0 else 'index 1'})")
    for line in PAPER["fig4"]["B_lines"]:
        d = np.asarray(line["alpha_z"])
        if line["dashed"]:                       # dash segments, not one ordered curve: draw as dots
            ax[0].plot(d[:, 0], d[:, 1], ".", color=muted, ms=1.5)
        else:
            ax[0].plot(d[:, 0], d[:, 1], "-", color=muted, lw=0.9)
    sq = np.asarray(PAPER["fig4"]["B_squares_alpha_z"])
    ax[0].plot(sq[::2, 0], sq[::2, 1], "s", mfc="none", mec=muted, ms=4, label="paper Fig. 4B (read)")
    ax[0].plot([], [], "-", color=muted, lw=0.9, label="paper AUTO (read)")
    for key in ("fold_c1", "fold_c2", "fold_UmSp"):
        if key in r:
            ax[0].plot(r[key]["alpha"], r[key]["z"], "o", color=ink, ms=5)
    ax[0].set(xlim=(-0.02, 1.0), ylim=(-0.32, 0.34), xlabel="end rotation alpha (rad)", ylabel="midpoint height z(1/2) / L",
              title=f"branches, dL/L = {r['dL']}, dW/L = {r['dW']}")
    ax[0].legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.42))
    style(ax[0])
    # energies of minima and saddles against alpha
    for k, col in four:
        b = r["branches"][k]
        a, E, idx = map(np.asarray, (b["alpha"], b["energy"], b["index"]))
        for want, ls in ((0, "-"), (1, "--")):
            ax[1].plot(a, np.where(idx == want, E, np.nan), ls, color=col, lw=1.8)
        ax[1].plot([], [], "-", color=col, lw=1.8, label=k + " branch")
    ax[1].plot([], [], "--", color=muted, lw=1.8, label="index-1 (transition states)")
    ax[1].set(xlim=(-0.02, 1.0), xlabel="end rotation alpha (rad)", ylabel="energy (J)", title="energy of stationary shapes")
    ax[1].legend(frameon=False, fontsize=7)
    style(ax[1])
    fig.tight_layout()
    fig.savefig(folder / "bifurcation.png", dpi=150)
    plt.close(fig)

    # barriers near the folds and the paths at alpha = 0
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for key, col in (("c1", orange), ("c2", blue)):
        fl = r["fold_law"][key]
        e = np.array([row["eps"] for row in fl["rows"]])
        bar = np.array([row["barrier"] for row in fl["rows"]])
        ee = np.logspace(-4.3, -1.7, 50)
        ax[0].loglog(ee, fl["prefactor"] * ee ** 1.5, "-", color=col, lw=1.2, alpha=0.6)
        ax[0].loglog(e, bar, "o", color=col, ms=6, label=f"fold {key} (slope {fl['slope']:.3f})")
    ax[0].plot([], [], "-", color=muted, lw=1.2, label="normal form (4 sqrt2/3) A^1.5 b^-0.5 eps^1.5")
    ax[0].set(xlabel="distance to the fold, alpha_c - alpha (rad)", ylabel="barrier (J)",
              title="barrier falls to zero at each fold")
    ax[0].legend(frameon=False, fontsize=7)
    style(ax[0])
    for s, col in zip(sorted(r["saddles"]["0.0"], key=lambda s: s["energy"])[:2], (orange, blue)):
        for e in s["ends"]:
            sv = np.asarray(e["path_s"])
            ax[1].plot(-sv if e is s["ends"][0] else sv, e["path_energy"], "-", color=col, lw=1.8)
        ax[1].plot([], [], "-", color=col, lw=1.8, label=f"{s['ends'][0]['name']} | {s['ends'][1]['name']}: "
                   f"saddle {s['energy']:.3f} J")
    ax[1].set(xlabel="path length in the mass metric (kg^1/2 m), from the saddle", ylabel="energy (J)",
              title="minimum-energy paths at alpha = 0")
    ax[1].legend(frameon=False, fontsize=7)
    style(ax[1])
    fig.tight_layout()
    fig.savefig(folder / "landscape.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default=None,
                    choices=["folds", "convergence", "skip", "fast", "delay", "delay_sensitivity", "methods",
                             "methods2", "ts_from_minimum", "energy"])
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--from-results", action="store_true", help="plot and check results/default.json without recomputing")
    a = ap.parse_args()
    (HERE / "results").mkdir(exist_ok=True)
    if a.study:
        import studies
        studies.main(a.study)
        return
    if a.from_results:
        r = json.loads((HERE / "results" / "default.json").read_text())
    else:
        r = run()
        (HERE / "results" / "default.json").write_text(json.dumps(r, indent=1, default=float))
    if not a.no_plot:
        plot(r)
    res = check(r)
    width = max(len(n) for n, _, _ in res)
    print("\nchecks:")
    for n, ok, d in res:
        print(f"  {'PASS' if ok else 'FAIL'}  {n:<{width}}  {d}")
    if not all(ok for _, ok, _ in res):
        sys.exit(1)


if __name__ == "__main__":
    main()
