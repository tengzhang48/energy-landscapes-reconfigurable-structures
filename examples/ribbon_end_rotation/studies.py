"""Longer studies of the ribbon example (run.py --study NAME). Each writes results/NAME.json,
prints its checks against the paper and, where useful, a figure.

folds        fold angles over the paper's load cases (Fig. 5B, 5D, Fig. 10), N = 200
skip         energy released at the first fold against the second barrier (dW/L = 0.40), and the
             snap from the first fold with the paper's damping, at fixed alpha (the slow-rotation limit)
fast         the paper's runs at 1.00 rad/s from alpha = 0 (Figs. 10, 12, 13)
convergence  the folds at N = 100, 200, 400 and their extrapolation, against the AUTO curves
delay        delay of the second snap against the rotation rate, under- and overdamped (Fig. 8)
delay_sensitivity  the overdamped delay with a longer run after the arrival, another angular mass, half the dt
methods      string method with climb, single-ended climb, continuation of a transition state
methods2     a second configuration of the string and of the climb
ts_from_minimum  the cost of the first transition state by continuation from a minimum through its fold
energy       energy balance of a snap, implicit midpoint against implicit Euler
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

import reconfig.jax as rj  # noqa: F401
import jax.numpy as jnp

import landscape as LS
from dynamics import Integrator
from reconfig.checks import compare
from reconfig.jax.newton import newton_minimize
from ribbon import Ribbon

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PAPER = json.loads((HERE / "paper_data.json").read_text())


def _write(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def _print_checks(res):
    width = max(len(n) for n, _, _ in res)
    for n, ok, d in res:
        print(f"  {'PASS' if ok else 'FAIL'}  {n:<{width}}  {d}")


def _modes_at(R, dL, dW, start=None, seeds=range(3)):
    """U+S+ and U+S- at alpha = 0: warm start from ``start`` if given, else random starts."""
    if start is None:
        best, _ = R.find_modes(dL, dW, 0.0, seeds=seeds, signs=(+1,))
        return {k: best[k][0] for k in ("U+S+", "U+S-")}
    out = {}
    for k, u in start.items():
        r = newton_minimize(R.energy, jnp.asarray(u), R.plan, args=(0.0, dL, dW), gtol=1e-5, radius=0.02)
        assert r.converged and R.index(r.x, 0.0, dL, dW) == 0, (dL, dW, k)
        out[k] = r.x
    return out


def _folds(R, dL, dW, modes, gtol=1e-5):
    b1 = LS.trace_branch(R, modes["U+S+"], dL, dW, folds=1, lam_min=-0.1, lam_max=1.0, gtol=gtol)
    b2 = LS.trace_branch(R, modes["U+S-"], dL, dW, folds=1, lam_min=-0.1, lam_max=1.0, gtol=gtol)
    f1, f2 = b1.folds[0], b2.folds[0]
    return dict(dL=dL, dW=dW, alpha_c1=f1["lam"], alpha_c2=f2["lam"], z_c1=R.mid(f1["x"], f1["lam"], dL, dW)[0],
                z_c2=R.mid(f2["x"], f2["lam"], dL, dW)[0], z0=R.mid(modes["U+S-"], 0.0, dL, dW)[0])


# ---------------------------------------------------------------------------------------------
def folds(log=print):
    R = Ribbon(200)
    base = _modes_at(R, 0.40, 0.37)
    rows, start, start40 = [], dict(base), None
    series = [("dW=0.37", [(0.40, 0.37), (0.39, 0.37), (0.38, 0.37), (0.37, 0.37), (0.36, 0.37), (0.35, 0.37)]),
              ("dL=0.40", [(0.40, 0.38), (0.40, 0.39), (0.40, 0.40)]),
              ("dL=0.40", [(0.40, 0.36), (0.40, 0.35)]),
              ("dW=0.40", [(0.39, 0.40), (0.38, 0.40), (0.37, 0.40), (0.36, 0.40), (0.35, 0.40)])]
    for k, (name, pairs) in enumerate(series):
        start = dict(base) if k < 3 else dict(start40)
        for dL, dW in pairs:
            start = _modes_at(R, dL, dW, start)
            row = _folds(R, dL, dW, start)
            row["series"] = name
            rows.append(row)
            if (dL, dW) == (0.40, 0.40):
                start40 = dict(start)
            log(f"  dL/L {dL:.2f} dW/L {dW:.2f}: alpha_c1 {row['alpha_c1']:.5f}, alpha_c2 {row['alpha_c2']:.5f}")
    res = _folds_checks(rows)
    _write("folds", dict(rows=rows, checks=[list(c) for c in res]))
    _print_checks(res)
    return rows, res


# the fold-angle tolerances were set before the runs; the vector readings of the figures are exact to about 1e-4
_FOLD_BASIS = "chosen here before the runs; no reason recorded (the vector reading is exact to about 1e-4)"


def _folds_checks(rows):
    """The fold angles of the folds study against the paper's discrete-model symbols (Fig. 5B, 5D) and the fold
    dots of Fig. 10 (read); also used to check results/folds.json without recomputing."""
    res = []
    pB, pD = PAPER["fig5"]["B_dW037"], PAPER["fig5"]["D_dL040"]

    def find(dL, dW):
        return next(r for r in rows if abs(r["dL"] - dL) < 1e-9 and abs(r["dW"] - dW) < 1e-9)

    for x, a1, a2 in zip(pB["dL"], pB["alpha_c1"], pB["alpha_c2"]):
        r = find(round(x, 2), 0.37)
        res.append(compare(f"Fig. 5B dL/L {x:.2f}: alpha_c1 against the discrete-model symbol (read)", r["alpha_c1"], a1,
                           0.02 * a1 + 1e-4, "2 % plus 1e-4 rad, " + _FOLD_BASIS, "Fig. 5B (read)", unit="rad"))
        res.append(compare(f"Fig. 5B dL/L {x:.2f}: alpha_c2 against the discrete-model symbol (read)", r["alpha_c2"], a2,
                           0.02, "2 %, " + _FOLD_BASIS, "Fig. 5B (read)", relative=True, unit="rad"))
    for x, a1, a2 in zip(pD["dW"], pD["alpha_c1"], pD["alpha_c2"]):
        r = find(0.40, round(x, 2))
        res.append(compare(f"Fig. 5D dW/L {x:.2f}: alpha_c1 against the discrete-model symbol (read)", r["alpha_c1"], a1,
                           max(0.02 * a1, 1e-3), "2 % or at least 1e-3 rad, " + _FOLD_BASIS, "Fig. 5D (read)", unit="rad"))
        res.append(compare(f"Fig. 5D dW/L {x:.2f}: alpha_c2 against the discrete-model symbol (read)", r["alpha_c2"], a2,
                           0.02, "2 %, " + _FOLD_BASIS, "Fig. 5D (read)", relative=True, unit="rad"))
    for key, dL in (("dL040", 0.40), ("dL035", 0.35)):
        r, p = find(dL, 0.40), PAPER["fig10"][key]
        for c in ("alpha_c1", "alpha_c2"):
            res.append(compare(f"Fig. 10 dots dL/L {dL}, dW/L 0.40: {c} against the fold dot (read)", r[c], p[c], 0.02,
                               "2 %, " + _FOLD_BASIS, "Fig. 10 (read)", relative=True, unit="rad"))
    return res


# ---------------------------------------------------------------------------------------------
def convergence(log=print, side=(0.36, 0.38)):
    """The folds at N = 100, 200, 400 (dL/L = 0.40, dW/L = 0.37) and their extrapolation N -> infinity, and the
    first fold alpha_c1 also at dW/L in ``side`` (the two fold checks of Fig. 5D that miss 2 %)."""
    rows, side_rows = [], []
    for N in (100, 200, 400):
        R = Ribbon(N)
        # the gradient's round-off floor grows like EI1 / l^2, so the tolerance scales with N^2
        gt = 1e-5 * (N / 200) ** 2
        best, _ = R.find_modes(0.40, 0.37, 0.0, seeds=range(8), signs=(+1,), gtol=gt)
        if not {"U+S+", "U+S-"} <= set(best):
            raise RuntimeError(f"N = {N}: random starts did not give both U+S+ and U+S-")
        row = _folds(R, 0.40, 0.37, {k: best[k][0] for k in ("U+S+", "U+S-")}, gtol=gt)
        row["N"] = N
        rows.append(row)
        log(f"  N = {N}: alpha_c1 {row['alpha_c1']:.6f}, alpha_c2 {row['alpha_c2']:.6f}, z(1/2) at alpha = 0 {row['z0']:.6f}")
        for dW in side:
            # U+S+ at dW from the one at 0.37 by Newton steps in four steps of the load, then its fold
            x = jnp.asarray(best["U+S+"][0])
            for w in np.linspace(0.37, dW, 5)[1:]:
                r = newton_minimize(R.energy, x, R.plan, args=(0.0, 0.40, w), gtol=gt, radius=0.02, max_steps=2000)
                x = r.x
            if not (r.converged and R.index(r.x, 0.0, 0.40, dW) == 0 and R.mode_name(r.x, 0.0, 0.40, dW) == "U+S+"):
                raise RuntimeError(f"N = {N}, dW = {dW}: the warm start did not give U+S+ ({r.message})")
            b = LS.trace_branch(R, r.x, 0.40, dW, folds=1, lam_min=-0.1, lam_max=1.0, gtol=gt)
            side_rows.append(dict(N=N, dL=0.40, dW=dW, alpha_c1=b.folds[0]["lam"]))
            log(f"  N = {N}, dW/L = {dW}: alpha_c1 {side_rows[-1]['alpha_c1']:.6f}")
    res, ext, auto, side_ext = _convergence_checks(rows, side_rows, side)
    _write("convergence", dict(rows=rows, extrapolated=ext, auto=auto, side=side_rows, side_extrapolated=side_ext,
                               checks=[list(c) for c in res]))
    _print_checks(res)
    return rows, res


def _convergence_checks(rows, side_rows, side=(0.36, 0.38)):
    """Checks of the convergence study (also used to check results/convergence.json without recomputing):
    the ratio of successive differences (1/2 at first order) and the extrapolation N -> infinity against the
    paper's AUTO values. Returns (checks, extrapolated, AUTO values, side points)."""
    ext = {k: 2 * rows[2][k] - rows[1][k] for k in ("alpha_c1", "alpha_c2", "z0")}
    auto = dict(alpha_c1=PAPER["fig5"]["B_dW037"]["alpha_c1_line"][-1], alpha_c2=PAPER["fig5"]["B_dW037"]["alpha_c2_line"][-1],
                z0=0.2543)
    res = []
    order = "range used 0.35 to 0.65 around 1/2, the value at first order"
    auto_basis = "1 %, chosen here; no reason recorded"
    for k in ("alpha_c1", "alpha_c2", "z0"):
        d1, d2 = rows[1][k] - rows[0][k], rows[2][k] - rows[1][k]
        res.append((f"{k}: ratio of successive differences (N = 100, 200, 400) against 1/2 (first order)",
                    0.35 < d2 / d1 < 0.65, f"ratio {d2 / d1:.3f} ({order})"))
        res.append(compare(f"{k}: extrapolated N -> infinity against the paper's AUTO value", ext[k], auto[k], 0.01,
                           auto_basis, "Fig. 5B AUTO line (read)" if k != "z0" else "Fig. 4B AUTO (read)", relative=True,
                           unit="rad" if k != "z0" else "L"))
    # the side points against the paper's discrete symbols and AUTO line of Fig. 5D at the same dW
    pD = PAPER["fig5"]["D_dL040"]
    side_ext = []
    for dW in side:
        a = {r["N"]: r["alpha_c1"] for r in side_rows if r["dW"] == dW}
        k = int(np.argmin(np.abs(np.asarray(pD["dW"]) - dW)))
        e = dict(dW=dW, N100=a[100], N200=a[200], N400=a[400], extrapolated=2 * a[400] - a[200],
                 paper_symbol=pD["alpha_c1"][k], paper_auto=pD["alpha_c1_line"][k])
        e["N200_minus_extrapolated"] = e["N200"] - e["extrapolated"]
        e["symbol_minus_auto"] = e["paper_symbol"] - e["paper_auto"]
        side_ext.append(e)
        d1, d2 = a[200] - a[100], a[400] - a[200]
        res.append((f"alpha_c1 at dW/L {dW}: ratio of successive differences against 1/2 (first order)",
                    0.35 < d2 / d1 < 0.65, f"ratio {d2 / d1:.3f} ({order})"))
        name, ok, detail = compare(f"alpha_c1 at dW/L {dW}: extrapolated N -> infinity against the paper's AUTO value",
                                   e["extrapolated"], e["paper_auto"], 0.01, auto_basis, "Fig. 5D AUTO line (read)",
                                   relative=True, unit="rad")
        res.append((name, ok, f"{detail}; N = 200 {a[200]:.5f}, paper's symbol {e['paper_symbol']}"))
    return res, ext, auto, side_ext


# ---------------------------------------------------------------------------------------------
def _dw040_states(R, cases, log=print):
    """For dW/L = 0.40 and each dL in cases: U+S+/U+S- at alpha = 0, the first fold, and the minimum and the
    saddle s2 (U+S- | U-S-) at alpha_c1 + 1e-3; computed once and cached in results/states_dW040.pkl."""
    cache = RESULTS / "cache_states_dW040.pkl"
    if cache.exists():
        S = pickle.loads(cache.read_bytes())
        if all(dL in S for dL in cases):
            return S
    M = R.mass_diagonal()
    start = _modes_at(R, 0.40, 0.37)
    chain = [(0.40, 0.38), (0.40, 0.39), (0.40, 0.40), (0.39, 0.40), (0.38, 0.40), (0.37, 0.40), (0.36, 0.40), (0.35, 0.40)]
    S = {}
    import scipy.linalg as sl
    from reconfig.jax.hessian import sparse_hessian
    for dL, dW in chain:
        start = _modes_at(R, dL, dW, start)
        if dW != 0.40 or dL not in cases:
            continue
        b1 = LS.trace_branch(R, start["U+S+"], dL, dW, folds=1, lam_min=-0.1, lam_max=1.0)
        f1 = b1.folds[0]
        a1 = f1["lam"]
        b2 = LS.trace_branch(R, start["U+S-"], dL, dW, folds=None, lam_min=a1 - 0.05, lam_max=1.0, max_points=800)
        pieces = LS.split_at_folds(b2)
        a = a1 + 1e-3
        rm, _ = LS.refine(R, LS.on_branch(b2, pieces[0], a)["x"], a, dL, dW)
        rs, idx_s = LS.refine(R, LS.on_branch(b2, pieces[1], a)["x"], a, dL, dW)
        Hs = sparse_hessian(R.energy, jnp.asarray(rs.x), R.plan, (a, dL, dW)).toarray()
        w, V = sl.eigh(Hs, np.diag(M), subset_by_index=[0, 1])
        vu = V[:, 0] / np.sqrt(V[:, 0] @ (M * V[:, 0]))
        ends = [LS.descent_path(R, rs.x + sg * 1e-3 * vu / np.max(np.abs(vu)), a, dL, dW, M) for sg in (1, -1)]
        # orient vu toward U-S- (the far side)
        names = [R.mode_name(e["x"][-1], a, dL, dW) for e in ends]
        if names[0] != "U-S-":
            vu = -vu
        rf, _ = LS.refine(R, f1["x"], a1, dL, dW)
        S[dL] = dict(dW=dW, alpha_c1=a1, alpha_c2=b2.folds[0]["lam"], u0=start, fold_x=np.asarray(f1["x"]),
                     E_fold=f1["energy"], alpha=a, x_min=rm.x, E_min=rm.energy, x_s2=rs.x, E_s2=rs.energy,
                     index_s2=idx_s, v_unstable=vu, mep_ends=names,
                     mep=[dict(energy=e["energy"], mid=[R.mid(x, a, dL, dW) for x in e["x"]]) for e in ends],
                     E_s2_at_c1=None)
        # the criterion at alpha_c1 itself
        st_s = LS.on_branch(b2, pieces[1], a1)
        st_m = LS.on_branch(b2, pieces[0], a1)
        r_s, i_s = LS.refine(R, st_s["x"], a1, dL, dW)
        r_m, i_m = LS.refine(R, st_m["x"], a1, dL, dW)
        S[dL].update(E_s2_at_c1=r_s.energy, E_min_at_c1=r_m.energy, index_at_c1=(i_m, i_s))
        log(f"  dL/L {dL}: alpha_c1 {a1:.5f}; at alpha_c1 + 1e-3: min {rm.energy:.5f}, s2 {rs.energy:.5f} (index {idx_s}), "
            f"s2 descends to {names}")
    cache.write_bytes(pickle.dumps(S))
    return S


def _side(R, u, a, dL, dW):
    """Name an end state by the sign of z(1/2): the upper shape (U+S-, the only upper minimum past
    alpha_c1) or the lower shape (U-S-, called U-S+ in the paper's figures)."""
    return "U+S-" if R.mid(u, a, dL, dW)[0] > 0 else "U-S-"


def skip(log=print, cases=((0.40, 0.1), (0.40, 10.0), (0.39, 0.5), (0.38, 0.5), (0.38, 5.0), (0.35, 0.3), (0.35, 30.0)),
         scheme="be", h=1e-4, t_end=2.5):
    R = Ribbon(200)
    M = R.mass_diagonal()
    S = _dw040_states(R, (0.40, 0.39, 0.38, 0.37, 0.36, 0.35), log=log)
    crit = []
    for dL in sorted(S):
        s = S[dL]
        release, barrier = s["E_fold"] - s["E_min_at_c1"], s["E_s2_at_c1"] - s["E_min_at_c1"]
        crit.append(dict(dL=dL, alpha_c1=s["alpha_c1"], alpha_c2=s["alpha_c2"], release=release, barrier=barrier,
                         margin=release - barrier))
        log(f"  dL/L {dL}: energy released at alpha_c1 {release:.4f} J, barrier U+S- -> U-S- there {barrier:.4f} J")
    runs = []
    for dL, nu in cases:
        s = S[dL]
        xs, xm, vu = s["x_s2"], s["x_min"], s["v_unstable"]

        def obs(q):
            d = q - xs
            return dict(d_s2=float(np.sqrt(d @ (M * d))), xi=float(d @ (M * vu)))

        I = Integrator(R, dL, s["dW"], M, nu, scheme=scheme)
        a = s["alpha"]
        t0 = time.time()
        out = I.run(s["fold_x"], np.zeros(R.n), lambda t: a, t_end, h, record_every=max(1, int(round(5e-3 / h))),
                    observe=obs)
        r = newton_minimize(R.energy, jnp.asarray(out["q"]), R.plan, args=(a, dL, s["dW"]), gtol=1e-5, radius=0.02)
        dest = _side(R, r.x, a, dL, s["dW"])
        dm = xm - xs
        runs.append(dict(dL=dL, nu=nu, scheme=scheme, h=h, dest=dest, d_s2_min=float(np.min(out["d_s2"])),
                         d_min_s2=float(np.sqrt(dm @ (M * dm))), xi_max=float(np.max(out["xi"])),
                         T_max=float(np.max(out["T"])), dissipated=float(out["D"][-1]),
                         balance_max=float(np.max(np.abs(out["balance"]))), wall=time.time() - t0,
                         series={k: np.asarray(v).tolist() for k, v in out.items() if k not in ("q", "v")}))
        log(f"  snap from the first fold, dL/L {dL}, nu {nu}: ends in {dest}; closest approach to s2 "
            f"{runs[-1]['d_s2_min']:.4f} (minimum-s2 distance {runs[-1]['d_min_s2']:.4f}); largest xi {runs[-1]['xi_max']:+.4f}")
    # slow rotation in the paper: Fig. 10A (0.40, nu 0.1), Fig. 10B (0.40, nu 10), Fig. 10C (0.35, nu 0.3),
    # Fig. 10D (0.35, nu 30); Fig. 11B, 11C slowest column (rate 0.011 rad/s; read from the figure)
    paper = {(0.40, 0.1): "U+S-", (0.40, 10.0): "U+S-", (0.39, 0.5): "U+S-", (0.38, 0.5): "U-S-", (0.38, 5.0): "U+S-",
             (0.35, 0.3): "U-S-", (0.35, 30.0): "U+S-"}
    res = []
    for run_ in runs:
        want = paper.get((run_["dL"], run_["nu"]))
        if want:
            res.append((f"slow snap dL/L {run_['dL']}, nu {run_['nu']}: ends in {want} as in the paper",
                        run_["dest"] == want, f"ends in {run_['dest']}"))
    paths = {str(dL): dict(mep=[dict(energy=np.asarray(m["energy"]).tolist(), mid=[list(x) for x in m["mid"]])
                                for m in S[dL]["mep"]], alpha=S[dL]["alpha"], E_min=S[dL]["E_min"], E_s2=S[dL]["E_s2"])
             for dL in S}
    _write("skip", dict(criterion=crit, runs=runs, checks=[list(c) for c in res], paths=paths,
                        paper_outcomes={f"{k[0]}_{k[1]}": v for k, v in paper.items()}))
    _print_checks(res)
    return crit, runs, res


# ---------------------------------------------------------------------------------------------
def fast(log=print, h=1e-4):
    """The paper's runs at 1.00 rad/s from alpha = 0 at rest in U+S+ (dW/L = 0.40), with and without a stop."""
    R = Ribbon(200)
    M = R.mass_diagonal()
    S = _dw040_states(R, (0.40, 0.39, 0.38, 0.37, 0.36, 0.35), log=log)
    cases = [("Fig. 10A fast", 0.40, 0.1, None, "U-S-"), ("Fig. 10B fast", 0.40, 10.0, None, "U-S-"),
             ("Fig. 10C fast", 0.35, 0.3, None, "U-S-"), ("Fig. 10D fast", 0.35, 30.0, None, "U-S-"),
             ("Fig. 12A fast", 0.40, 0.1, 0.36, "U-S-"), ("Fig. 12B fast", 0.40, 10.0, 0.36, "U+S-"),
             ("Fig. 13A fast", 0.35, 0.3, 0.27, "U-S-"), ("Fig. 13B fast", 0.35, 30.0, 0.27, "U+S-")]
    runs, res = [], []
    for label, dL, nu, stop, want in cases:
        s = S[dL]
        a_of_t = (lambda t: 1.0 * t) if stop is None else (lambda t, st=stop: min(1.0 * t, st))
        t_end = 1.5 if stop is None else stop + 1.0
        I = Integrator(R, dL, s["dW"], M, nu, scheme="be")
        t0 = time.time()
        out = I.run(np.asarray(s["u0"]["U+S+"]), np.zeros(R.n), a_of_t, t_end, h, record_every=max(1, int(round(2e-3 / h))))
        a_end = a_of_t(t_end)
        r = newton_minimize(R.energy, jnp.asarray(out["q"]), R.plan, args=(a_end, dL, s["dW"]), gtol=1e-5, radius=0.02)
        dest = _side(R, r.x, a_end, dL, s["dW"])
        runs.append(dict(label=label, dL=dL, nu=nu, stop=stop, dest=dest, alpha_end=a_end, wall=time.time() - t0,
                         T_max=float(np.max(out["T"])), series={k: np.asarray(out[k]).tolist() for k in ("t", "alpha", "z", "m1y", "T", "V")}))
        res.append((f"{label} (dL/L {dL}, nu {nu}{', stop at ' + str(stop) if stop else ''}): ends in {want}",
                    dest == want, f"ends in {dest}"))
        log(f"  {label}: ends in {dest} (paper: {want}, the paper's names: U-S- here = its U-S+)")
    _write("fast", dict(runs=runs, checks=[list(c) for c in res]))
    _print_checks(res)
    return runs, res


# ---------------------------------------------------------------------------------------------
# Delay of the snap at alpha_c2 (path 1, dL/L = 0.40, dW/L = 0.37; the paper's Fig. 8). The paper marks the
# snap with a circle: in the overdamped runs (Fig. 8A, also Figs. 6A and 9A) where the curve z(1/2)(alpha)
# arrives on the static lower branch, in the underdamped runs (Fig. 8B) at the first minimum of z; Fig. 8C
# plots the distance of that point from the fold. The paper does not state when a curve counts as arrived, so
# here the arrival is the first time z comes within tol of the static lower branch at the current alpha, for
# three values of tol; DELAY_TOL is the one the checks use.
ARRIVE_TOLS = (5e-4, 1e-3, 2e-3)
DELAY_TOL = 1e-3


def _delay_setup(R, dL=0.40, dW=0.37, lam_max=1.4):
    """U+S- at alpha = 0 (the start at rest), its branch and fold alpha_c2, and z(1/2) of the stable lower
    shape U-S- against alpha up to lam_max (the branch the snap arrives on)."""
    best, _ = R.find_modes(dL, dW, 0.0, seeds=range(3), signs=(+1, -1))
    b = LS.trace_branch(R, best["U+S-"][0], dL, dW, folds=1, lam_min=-0.1, lam_max=1.0)
    low = LS.trace_branch(R, best["U-S-"][0], dL, dW, folds=None, lam_min=-0.05, lam_max=lam_max, max_points=800)
    a, z, idx = np.asarray(low.lam), np.array([o[0] for o in low.observed]), np.asarray(low.index)
    k = (idx == 0) & (a >= 0.0)
    o = np.argsort(a[k])
    if a[k][o][-1] < lam_max - 0.05:
        raise RuntimeError(f"the lower branch ends at alpha = {a[k][o][-1]:.3f}, before {lam_max}")
    return dict(dL=dL, dW=dW, branch=b, piece=LS.split_at_folds(b)[0], ac=b.folds[0]["lam"],
                u_rest=np.asarray(best["U+S-"][0]), a_low=a[k][o], z_low=z[k][o])


def _delay_rows(R, S, nu, rates, h, start, twist="polar", tols=ARRIVE_TOLS, margin=2.0, rise=0.01, log=print):
    """One run through the snap at alpha_c2 per rate. start "rest": at rest in U+S- at alpha = 0, as in the
    paper; start "branch": on the static branch at alpha_c2 - 0.05 with the branch velocity. For nu >= 1 the
    event is the arrival on the lower branch (the run stops `margin` s after z first comes within min(tols)
    of it); for nu < 1 it is the first minimum of z after z = 0 (the run stops once z has risen `rise` above
    its lowest value since z = 0). The delay is the rotation at the event minus alpha_c2."""
    dL, dW, ac = S["dL"], S["dW"], S["ac"]
    M = R.mass_diagonal(twist)
    kind = "arrive" if nu >= 1 else "minimum"

    def z_low(a):
        return np.interp(a, S["a_low"], S["z_low"])

    def qs(a):
        return LS.refine(R, LS.on_branch(S["branch"], S["piece"], a)["x"], a, dL, dW)[0].x

    rows = []
    for rate in rates:
        if start == "rest":
            a0, q0, v0 = 0.0, S["u_rest"], np.zeros(R.n)
        else:
            a0 = ac - 0.05
            q0, v0 = qs(a0), rate * (qs(a0 + 1e-4) - qs(a0 - 1e-4)) / 2e-4
        t_cap = (ac + (1.0 if kind == "arrive" else 0.5) - a0) / rate
        st = dict(t_zero=None, t_event=None, z_run=np.inf)

        def alpha_of_t(t, a0=a0, rate=rate):
            return a0 + rate * t

        def stop(t, q, v):
            a = alpha_of_t(t)
            z = R.mid(q, a, dL, dW)[0]
            if st["t_zero"] is None:
                if z < 0:
                    st["t_zero"] = t
                return False
            if kind == "arrive":
                if st["t_event"] is None:
                    if z - z_low(a) <= min(tols):
                        st["t_event"] = t
                    return False
                return t >= st["t_event"] + margin - 1e-9
            st["z_run"] = min(st["z_run"], z)
            return z > st["z_run"] + rise

        I = Integrator(R, dL, dW, M, nu, scheme="be")
        t0 = time.time()
        out = I.run(q0, v0, alpha_of_t, t_cap, h, stop=stop)
        wall = time.time() - t0
        t, a, z = out["t"], out["alpha"], out["z"]
        i0 = int(np.argmax(z < 0))
        if z[i0] >= 0:
            log(f"  nu {nu:g} rate {rate:g} ({start}): no snap before alpha = {a[-1]:.3f}")
            continue
        w = z[i0 - 1] / (z[i0 - 1] - z[i0])
        a_zero = a[i0 - 1] + w * (a[i0] - a[i0 - 1])
        t_zero = t[i0 - 1] + w * (t[i0] - t[i0 - 1])
        row = dict(nu=nu, rate=rate, h=h, start=start, twist=twist, criterion=kind, alpha_c2=ac,
                   delay_zero=float(a_zero - ac), steps=len(t) - 1, wall=wall, halvings=I.n_halvings,
                   balance_max=float(np.max(np.abs(out["balance"]))))
        if kind == "arrive":
            d = z - z_low(a)
            row["arrive"] = {}
            for tol in tols:
                j = i0 + int(np.argmax(d[i0:] <= tol))
                if d[j] > tol:
                    row["arrive"][str(tol)] = None
                    continue
                w = (d[j - 1] - tol) / (d[j - 1] - d[j])
                row["arrive"][str(tol)] = dict(delay=float(a[j - 1] + w * (a[j] - a[j - 1]) - ac),
                                               t_after_zero=float(t[j - 1] + w * (t[j] - t[j - 1]) - t_zero))
            ev = row["arrive"].get(str(DELAY_TOL))
            row["delay"] = None if ev is None else ev["delay"]
            # inside the run: the run went on for `margin` s after the arrival with the smallest tol
            last = row["arrive"][str(min(tols))]
            row["run_after_event"] = None if last is None else float(t[-1] - t_zero - last["t_after_zero"])
            row["event_inside"] = last is not None and row["run_after_event"] >= margin - 2 * h
        else:
            zz = z[i0:]
            run_min = np.minimum.accumulate(zz)
            k = int(np.argmax(zz > run_min + rise))
            found = bool(zz[k] > run_min[k] + rise)
            j = i0 + int(np.argmin(zz[:k])) if found else len(z) - 1
            row.update(delay=float(a[j] - ac) if found else None, z_event=float(z[j]),
                       t_event_after_zero=float(t[j] - t_zero), run_after_event=float(t[-1] - t[j]),
                       event_inside=found and j < len(z) - 1)
        stride = max(1, len(t) // 1500)
        row["series"] = dict(alpha=a[::stride].tolist(), z=z[::stride].tolist())
        rows.append(row)
        log(f"  nu {nu:g} rate {rate:g} ({start} start, h = {h:g} s): delay {row['delay']} rad "
            f"({'arrival within ' + str(DELAY_TOL) if kind == 'arrive' else 'first minimum'}), z = 0 at "
            f"{row['delay_zero']:.5f} rad; {row['steps']} steps, {wall:.0f} s")
    return rows


def _fit(rates, delays):
    x, y = np.log(np.asarray(rates)), np.log(np.asarray(delays))
    slope, icpt = np.polyfit(x, y, 1)
    return float(slope), float(np.exp(icpt))


def _delay_finish(rows, name="delay"):
    """Fits and checks of the delay runs against the paper's Fig. 8C; writes results/NAME.json."""
    res, fits = [], {}
    res.append(("every delay is an event inside its run (not the run's last sample)",
                all(r["event_inside"] for r in rows), f"{sum(r['event_inside'] for r in rows)} of {len(rows)} runs"))
    for nu, want, key, start in ((1e-3, 0.8, "nu_1e-3", "branch"), (1e3, 2 / 3, "nu_1e3", "rest")):
        rr = sorted([r for r in rows if r["nu"] == nu and r["start"] == start and r["delay"] is not None],
                    key=lambda r: r["rate"])
        if len(rr) < 2:
            continue
        rates = [r["rate"] for r in rr]
        p = np.asarray(PAPER["fig8C"][key])
        inside = (p[:, 0] >= rates[0] * 0.98) & (p[:, 0] <= rates[-1] * 1.02)
        f = dict(slope=_fit(rates, [r["delay"] for r in rr])[0], slope_zero=_fit(rates, [r["delay_zero"] for r in rr])[0],
                 paper_slope=_fit(p[:, 0], p[:, 1])[0], paper_slope_same_range=_fit(p[inside, 0], p[inside, 1])[0],
                 rates=rates, start=start)
        if nu >= 1:
            f["slope_by_tol"] = {}
            for tol in ARRIVE_TOLS:
                ds = [r["arrive"][str(tol)] for r in rr]
                if all(d is not None for d in ds):
                    f["slope_by_tol"][str(tol)] = _fit(rates, [d["delay"] for d in ds])[0]
        fits[str(nu)] = f
        crit = f"arrival within {DELAY_TOL} of the lower branch" if nu >= 1 else "first minimum"
        eq = 49 if nu >= 1 else 47
        name, ok, detail = compare(f"nu = {nu:g} ({start} start, {crit}): power p of delay ~ rate^p against Eq. ({eq})",
                                   f["slope"], want, 0.05, "0.05, chosen here; no reason recorded",
                                   f"Eq. ({eq}): p = {'2/3' if nu >= 1 else '4/5'}")
        res.append((name, ok, detail + f" (p - {want:.4f} = {f['slope'] - want:+.4f}); paper's Fig. 8C points: {f['paper_slope']:.3f} (all), "
                    f"{f['paper_slope_same_range']:.3f} (same rates)"
                    + ("; p by tol " + ", ".join(f"{k}: {v:.3f}" for k, v in f["slope_by_tol"].items()) if nu >= 1 else "")))
        x, y = np.log(rates), np.log([r["delay"] for r in rr])
        ours = np.exp(np.interp(np.log(p[inside, 0]), x, y))
        rel = ours / p[inside, 1] - 1
        f["paper_points"] = p[inside].tolist()
        f["relative_difference"] = rel.tolist()
        res.append((f"nu = {nu:g} ({start} start, {crit}): delays at the paper's rates against Fig. 8C (read)",
                    bool(np.all(np.abs(rel) <= 0.20)),
                    "differences " + ", ".join(f"{100 * v:+.1f} %" for v in rel)
                    + "; tolerance 20 % at every rate: chosen here; no reason recorded"))
    # the event both sides define the same way, z(1/2) = 0, against the paper's overdamped curves (Fig. 8A)
    pa = PAPER.get("fig8A")
    rr = sorted([r for r in rows if r["nu"] == 1e3 and r["start"] == "rest"], key=lambda r: r["rate"])
    if pa and rr and "1000.0" in fits:
        f = fits["1000.0"]
        pz = [(rate, az - pa["alpha_fold"]) for rate, az in zip(pa["rate"], pa["alpha_zero"])]
        f["paper_zero_slope"] = _fit([p[0] for p in pz], [p[1] for p in pz])[0]
        f["paper_circle_after_zero_s"] = [[rate, (ac - az) / rate] for rate, az, ac in
                                          zip(pa["rate"], pa["alpha_zero"], pa["alpha_circle"]) if ac is not None]
        f["arrival_after_zero_s"] = [[r["rate"], r["arrive"][str(DELAY_TOL)]["t_after_zero"]] for r in rr]
        both = [(r, next(p for q, p in pz if np.isclose(q, r["rate"]))) for r in rr
                if any(np.isclose(q, r["rate"]) for q, _ in pz)]
        rel = [r["delay_zero"] / p - 1 for r, p in both]
        f["zero_vs_fig8A"] = [[r["rate"], r["delay_zero"], p] for r, p in both]
        res.append(("nu = 1000 (rest start): rotation from alpha_c2 to z(1/2) = 0 against the paper's curves "
                    "(Fig. 8A read)", bool(np.all(np.abs(rel) <= 0.20)),
                    ", ".join(f"rate {r['rate']:g}: {r['delay_zero']:.4f} vs {p:.4f} rad ({100 * v:+.1f} %)"
                              for (r, p), v in zip(both, rel))
                    + "; tolerance 20 % at every rate: chosen here; no reason recorded"))
    # the start of the underdamped runs: on the branch near the fold against at rest at alpha = 0
    pairs = [(r, q) for r in rows for q in rows if r["nu"] == q["nu"] == 1e-3 and r["rate"] == q["rate"]
             and r["start"] == "branch" and q["start"] == "rest" and r["delay"] and q["delay"]]
    if pairs:
        rel = [q["delay"] / r["delay"] - 1 for r, q in pairs]
        res.append(("nu = 0.001: delay from the start at rest at alpha = 0 against the start on the branch near the fold",
                    bool(np.all(np.abs(rel) < 0.05)),
                    ", ".join(f"rate {r['rate']:g}: {100 * v:+.2f} %" for (r, _), v in zip(pairs, rel)) + " (limit 5 %)"))
    _write(name, dict(rows=rows, fits=fits, arrive_tols=list(ARRIVE_TOLS), delay_tol=DELAY_TOL,
                      checks=[list(c) for c in res]))
    _print_checks(res)
    return res


def delay(log=print, parts=("over", "under", "under_rest"), over=(7.5e-4, 2.5e-3, 1e-2, 2.5e-2),
          under=(0.25, 0.1, 0.05, 0.025, 0.01), under_rest=(0.25, 0.1), h_under=1e-4, h_over=2e-2, write=True):
    """Delay of the snap at alpha_c2 against the rotation rate: overdamped (nu = 1e3) from rest at alpha = 0,
    rates from the paper's Fig. 8A legend, event = arrival on the lower branch; underdamped (nu = 1e-3) from
    the branch near the fold (rates within the paper's Fig. 8B range), event = first minimum, and two of them
    again from rest at alpha = 0. ``parts`` selects the groups; write=False returns the rows only."""
    R = Ribbon(200)
    S = _delay_setup(R)
    rows = []
    if "over" in parts:
        rows += _delay_rows(R, S, 1e3, over, h_over, "rest", log=log)
    if "under" in parts:
        rows += _delay_rows(R, S, 1e-3, under, h_under, "branch", log=log)
    if "under_rest" in parts:
        rows += _delay_rows(R, S, 1e-3, under_rest, h_under, "rest", log=log)
    if not write:
        return rows
    return rows, _delay_finish(rows)


# ---------------------------------------------------------------------------------------------
def methods(log=print):
    import methods as MT
    R = Ribbon(200)
    dL, dW = 0.40, 0.37
    best, _ = R.find_modes(dL, dW, 0.0, seeds=range(4))
    bU = LS.trace_branch(R, best["U+S-"][0], dL, dW, folds=None, lam_min=-0.05, lam_max=1.0, max_points=800)
    bP = LS.trace_branch(R, best["U+S+"][0], dL, dW, folds=2, lam_min=-0.6, lam_max=1.0)
    bL = LS.trace_branch(R, best["U-S-"][0], dL, dW, folds=1, lam_min=-0.05, lam_max=1.0)

    def at(b, piece_no, a, kind):
        st = LS.on_branch(b, LS.split_at_folds(b)[piece_no], a)
        r, idx = LS.refine(R, st["x"], a, dL, dW)
        assert idx == kind
        return r.x, r.energy

    out = []
    a = 0.3
    loads = (a, dL, dW)
    ua, _ = at(bU, 0, a, 0)
    ub, _ = at(bL, 0, a, 0)
    _, E2 = at(bU, 1, a, 1)
    refs = {"s2 (U+S- | U-S-)": E2}
    for seed in (None, 1):
        r = MT.string_with_climb(R, ua, ub, loads, refs, seed=seed, perturb=0.0 if seed is None else 2.0)
        r.update(alpha=a, pair="U+S- -> U-S-")
        out.append(r)
        log(f"  string + climb, seed {seed}: {r['found']} index {r['index']}, {r['evaluations']} evaluations, {r['wall']:.0f} s")
    for u0, nm, starts in ((ua, "U+S-", (("lowest+", 0), ("lowest-", 0), ("random", 1))),
                           (ub, "U-S-", (("lowest+", 0), ("lowest-", 0)))):
        for dirn, seed in starts:
            r = MT.single_ended_climb(R, u0, loads, refs, direction=dirn, seed=seed)
            r.update(alpha=a, start=nm)
            out.append(r)
            log(f"  climb from {nm} ({dirn}, seed {seed}): {r['found']} index {r['index']} E {r['energy']:.5f}, "
                f"{r['evaluations']} evaluations, {r['wall']:.0f} s")
    for a0 in (0.0, 0.2):
        u_ts, _ = at(bU, 1, a0, 1)
        r = MT.ts_continuation(R, u_ts, a0, a, dL, dW, refs)
        r.update(alpha=a)
        out.append(r)
        log(f"  TS continuation from alpha {a0}: {r['found']} index {r['index']}, {r['evaluations']} evaluations "
            f"({r['points']} points), {r['wall']:.0f} s")
    # the S-flip at alpha = 0.03 (small barrier)
    a = 0.03
    loads = (a, dL, dW)
    upp, _ = at(bP, 0, a, 0)
    upm, _ = at(bU, 0, a, 0)
    _, E1 = at(bP, 1, a, 1)
    refs = {"s1 (U+S+ | U+S-)": E1}
    for seed in (None,):
        r = MT.string_with_climb(R, upp, upm, loads, refs, seed=seed, perturb=0.0 if seed is None else 2.0)
        r.update(alpha=a, pair="U+S+ -> U+S-")
        out.append(r)
        log(f"  string + climb (alpha 0.03), seed {seed}: {r['found']} index {r['index']}, {r['evaluations']} evaluations")
    for dirn, seed in (("lowest+", 0), ("lowest-", 0)):
        r = MT.single_ended_climb(R, upp, loads, refs, direction=dirn, seed=seed)
        r.update(alpha=a, start="U+S+")
        out.append(r)
        log(f"  climb from U+S+ (alpha 0.03, {dirn}, seed {seed}): {r['found']} index {r['index']} E {r['energy']:.5f}, "
            f"{r['evaluations']} evaluations")
    _write("methods", dict(runs=[{k: v for k, v in r.items() if k != "max_energy_history"} for r in out]))
    return out


def delay_sensitivity(log=print):
    """The overdamped delay (from rest at alpha = 0): the run continued twice as long after the arrival
    (rate 0.025), the angular mass of the thin direction only (an open choice of the paper) and half the
    time step (rate 0.01)."""
    R = Ribbon(200)
    S = _delay_setup(R)
    base = _delay_rows(R, S, 1e3, (0.025, 0.01), 2e-2, "rest", log=log)
    longer = _delay_rows(R, S, 1e3, (0.025,), 2e-2, "rest", margin=4.0, log=log)
    thin = _delay_rows(R, S, 1e3, (0.01,), 2e-2, "rest", twist="thin", log=log)
    half = _delay_rows(R, S, 1e3, (0.01,), 1e-2, "rest", log=log)

    def key(r):
        return [r["delay_zero"]] + [r["arrive"][str(t)]["delay"] for t in ARRIVE_TOLS]

    b10 = next(r for r in base if r["rate"] == 0.01)
    res = _delay_sensitivity_checks(base, longer)
    info = []
    for lab, r in (("thin-direction angular mass", thin[0]), ("time step 0.01 s", half[0])):
        rel = np.divide(key(r), key(b10)) - 1
        info.append(f"rate 0.01, {lab}: delay (z = 0, tol " + ", ".join(map(str, ARRIVE_TOLS)) + ") changes by "
                    + ", ".join(f"{100 * v:+.2f} %" for v in rel))
        log("  " + info[-1])
    for r in base + longer + thin + half:
        r.pop("series", None)
    _write("delay_sensitivity", dict(rows=base + longer + thin + half, notes=info, checks=[list(c) for c in res]))
    _print_checks(res)
    return res


def _delay_sensitivity_checks(base, longer):
    """The delays at rate 0.025 with the run after the arrival doubled against the base run (also used to check
    results/delay_sensitivity.json, whose rows are base + longer + thin + half, without recomputing)."""
    def key(r):
        return [r["delay_zero"]] + [r["arrive"][str(t)]["delay"] for t in ARRIVE_TOLS]

    b25 = next(r for r in base if r["rate"] == 0.025)
    same = np.max(np.abs(np.subtract(key(longer[0]), key(b25))))
    return [("rate 0.025: change of every delay when the run after the arrival is doubled", same == 0.0,
             f"largest change {same:.1e} rad (limit 0: the same to the last digit); run after the arrival "
             f"{b25['run_after_event']:.2f} s and {longer[0]['run_after_event']:.2f} s")]


def methods2(log=print):
    """Second configuration of the two methods that failed in ``methods`` (alpha = 0.3, U+S- -> U-S-), with
    parameters set from the distance to the saddle in the preconditioned coordinates (about 100 units): the
    climb with a kick of 1, a step cap of 0.5 and a tolerance of 1e-4; the string with 200 iterations."""
    import methods as MT
    R = Ribbon(200)
    dL, dW = 0.40, 0.37
    best, _ = R.find_modes(dL, dW, 0.0, seeds=range(1), signs=(+1, -1))
    bU = LS.trace_branch(R, best["U+S-"][0], dL, dW, folds=None, lam_min=0.25, lam_max=1.0, max_points=800)
    bL = LS.trace_branch(R, best["U-S-"][0], dL, dW, folds=1, lam_min=-0.05, lam_max=0.35)
    a = 0.3
    loads = (a, dL, dW)
    ua = LS.refine(R, LS.on_branch(bU, LS.split_at_folds(bU)[0], a)["x"], a, dL, dW)[0].x
    ub = LS.refine(R, LS.on_branch(bL, LS.split_at_folds(bL)[0], a)["x"], a, dL, dW)[0].x
    s2 = LS.refine(R, LS.on_branch(bU, LS.split_at_folds(bU)[1], a)["x"], a, dL, dW)[0]
    refs = {"s2 (U+S- | U-S-)": s2.energy}
    out = []
    for dirn, seed in (("lowest+", 0), ("lowest-", 0), ("random", 1)):
        r = MT.single_ended_climb(R, ua, loads, refs, direction=dirn, seed=seed, kick=1.0, max_step=0.5,
                                  climb_gtol=1e-4, climb_steps=4000)
        r.update(alpha=a, start="U+S-", configuration=2)
        out.append(r)
        log(f"  climb (configuration 2) from U+S- ({dirn}, seed {seed}): {r['found']} index {r['index']} "
            f"E {r['energy']:.5f}, {r['evaluations']} evaluations, {r['climb_status']}")
    r = MT.string_with_climb(R, ua, ub, loads, refs, n_images=12, n_steps=200, relax_iter=20)
    r["max_energy_history"] = r["max_energy_history"][::20] + [r["max_energy_history"][-1]]
    r.update(alpha=a, pair="U+S- -> U-S-", configuration=2)
    out.append(r)
    log(f"  string + climb (200 iterations): {r['found']} index {r['index']} E {r['energy']:.5f}, "
        f"{r['evaluations']} evaluations; highest image {r['string_max_energy']:.4f} J")
    _write("methods2", dict(runs=out))
    return out


def ts_from_minimum(log=print):
    """Cost of the first transition state from a minimum alone, for the methods table: U+S- at alpha = 0.3 (the
    start of the string and of the climbs) continued through alpha_c2 and back to 0.3 on the index-1 branch,
    then Newton steps; counted like the survey methods."""
    import methods as MT
    R = Ribbon(200)
    dL, dW, a = 0.40, 0.37, 0.3
    best, _ = R.find_modes(dL, dW, 0.0, seeds=range(1), signs=(+1,))
    bU = LS.trace_branch(R, best["U+S-"][0], dL, dW, folds=None, lam_min=0.25, lam_max=1.0, max_points=800)
    pieces = LS.split_at_folds(bU)
    ua = LS.refine(R, LS.on_branch(bU, pieces[0], a)["x"], a, dL, dW)[0].x
    s2 = LS.refine(R, LS.on_branch(bU, pieces[1], a)["x"], a, dL, dW)[0]
    r = MT.ts_from_minimum(R, ua, a, dL, dW, {"s2 (U+S- | U-S-)": s2.energy})
    r.update(alpha=a, start="U+S-")
    log(f"  continuation from U+S- at alpha {a} through the fold {r['folds']} and back: {r['found']} index {r['index']} "
        f"E {r['energy']:.5f}; {r['evaluations']} evaluations ({r['eval_continuation']} continuation, "
        f"{r['eval_newton']} Newton), {r['points']} points, {r['wall']:.0f} s")
    res = [("the continuation from the minimum through its fold ends at s2 (index 1)", bool(r["ok"]) and r["found"] != "other",
            f"{r['found']}, index {r['index']}")]
    _write("ts_from_minimum", dict(runs=[r], checks=[list(c) for c in res]))
    _print_checks(res)
    return r


def energy(log=print, nu=0.1, t_end=1.0):
    """Energy balance of the snap past alpha_c2 (dL/L = 0.40, dW/L = 0.37) at fixed alpha = alpha_c2 + 1e-3,
    from the fold state at rest: T + E - W_in + D should stay constant. The implicit midpoint rule keeps it to
    O(h^2); implicit Euler (the paper's scheme) loses energy to numerical damping."""
    R = Ribbon(200)
    M = R.mass_diagonal()
    dL, dW = 0.40, 0.37
    best, _ = R.find_modes(dL, dW, 0.0, seeds=range(3), signs=(+1,))
    b = LS.trace_branch(R, best["U+S-"][0], dL, dW, folds=1, lam_min=-0.1, lam_max=1.0)
    f = b.folds[0]
    a = f["lam"] + 1e-3
    rows = []
    for scheme, h in (("im", 5e-4), ("be", 1e-4)):
        I = Integrator(R, dL, dW, M, nu, scheme=scheme)
        t0 = time.time()
        out = I.run(np.asarray(f["x"]), np.zeros(R.n), lambda t: a, t_end, h, record_every=max(1, int(round(1e-3 / h))))
        rows.append(dict(scheme=scheme, h=h, nu=nu, T_max=float(np.max(out["T"])), dissipated=float(out["D"][-1]),
                         released=float(out["V"][0] - out["V"][-1]), balance_max=float(np.max(np.abs(out["balance"]))),
                         balance_end=float(out["balance"][-1]), z_end=float(out["z"][-1]), wall=time.time() - t0,
                         steps=int(round(t_end / h)), halvings=I.n_halvings,
                         series={k: np.asarray(out[k]).tolist() for k in ("t", "T", "V", "D", "balance", "z")}))
        log(f"  {scheme} h = {h:g} s: peak kinetic {rows[-1]['T_max']:.4f} J, elastic energy released "
            f"{rows[-1]['released']:.4f} J, damping dissipated {rows[-1]['dissipated']:.4f} J, "
            f"largest balance error {rows[-1]['balance_max']:.2e} J ({rows[-1]['wall']:.0f} s)")
    res = _energy_checks(rows)
    _write("energy", dict(rows=rows, checks=[list(c) for c in res]))
    _print_checks(res)
    return rows, res


def _energy_checks(rows):
    """The largest energy balance error of the implicit midpoint run against its peak kinetic energy (also used to
    check results/energy.json without recomputing)."""
    bm, tm = rows[0]["balance_max"], rows[0]["T_max"]
    return [("implicit midpoint: largest energy balance error against the peak kinetic energy", bm < 1e-3 * tm,
             f"{bm:.2e} J of {tm:.3f} J ({100 * bm / tm:.3f} %; limit 0.1 %)")]


def main(name):
    t0 = time.time()
    print(f"study {name}:")
    {"folds": folds, "convergence": convergence, "skip": skip, "fast": fast, "delay": delay, "methods": methods,
     "energy": energy, "methods2": methods2, "delay_sensitivity": delay_sensitivity,
     "ts_from_minimum": ts_from_minimum}[name]()
    print(f"study {name} done in {time.time() - t0:.0f} s")
