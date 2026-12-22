"""One frustum of a bendy straw: the published result and the landscape behind it.

    python examples/straw_frustum/run.py          # checks, a few seconds
    python examples/straw_frustum/run.py --plot   # also writes the figures and landscape.json

Steps (see README.md):
  0. the energy: its gradient against finite differences and against Eq. (1) as printed;
  1. the published result: gamma of the printed frustum, the stationary points in each range
     of gamma and the two thresholds, the crossover, and positions and energies read from
     Figs. 3 and A.8;
  2. the landscape: every stationary point with its Hessian index, the paths downhill from
     each saddle, the barriers in both directions, and all of these as gamma changes,
     through both thresholds.
"""
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import model as M  # noqa: E402

from reconfig import (classify, connect_saddle, gradient_error, lowest_route,  # noqa: E402
                      newton_stationary_points, uniform_starts)
from reconfig.checks import compare  # noqa: E402

GAMMA_PAPER = M.gamma_of(M.PAPER["E"], M.PAPER["h"], M.PAPER["r"], M.PAPER["R"], M.PAPER["zeta_bar"])
REPRESENTATIVE = (0.2, GAMMA_PAPER, 0.5, 0.75, 1.1)
BOX = (np.array([-1.6, -1.8]), np.array([1.6, 1.8]))   # holds every stationary point for 0 <= gamma <= 1.2
SAME = 1e-6                                            # two points closer than this are the same
KIND = {0: "minimum", 1: "index-1 saddle", 2: "maximum"}


# ------------------------------------------------------------------ step 0

def setup_checks(rng):
    """Gradient and Hessian against finite differences; Eq. (1) against the energy."""
    out = {}
    pts = uniform_starts(*BOX, 6, rng)
    L = M.make_landscape(GAMMA_PAPER)
    out["grad_err"] = max(gradient_error(L, p) for p in pts)
    h = 1e-6
    herr = 0.0
    for p in pts:
        Hfd = np.array([(L.grad(p + h * e) - L.grad(p - h * e)) / (2 * h) for e in np.eye(2)]).T
        herr = max(herr, float(np.max(np.abs(Hfd - L.hess(p)))))
    out["hess_err"] = herr
    # Eq. (1) as printed against the derivatives of the energy, in mm, rad, N, N mm.
    alpha, beta = M.coefficients(M.PAPER["E"], M.PAPER["h"], M.PAPER["r"], M.PAPER["R"])
    zb, r = M.PAPER["zeta_bar"], M.PAPER["r"]
    rel = 0.0
    integ = 0.0
    for p in pts:
        z, ph = p[0] * zb, p[1] * zb / r          # physical point (mm, rad)
        F, Mo = M.force_moment(z, ph, alpha, beta, zb, r)
        dz, dp = 1e-6, 1e-8
        dUdz = (M.energy_dimensional(z + dz, ph, alpha, beta, zb, r)
                - M.energy_dimensional(z - dz, ph, alpha, beta, zb, r)) / (2 * dz)
        dUdp = (M.energy_dimensional(z, ph + dp, alpha, beta, zb, r)
                - M.energy_dimensional(z, ph - dp, alpha, beta, zb, r)) / (2 * dp)
        rel = max(rel, abs(dUdz - F) / max(abs(F), 1.0), abs(dUdp - Mo) / max(abs(Mo), 1.0))
        dFdp = (M.force_moment(z, ph + dp, alpha, beta, zb, r)[0] - M.force_moment(z, ph - dp, alpha, beta, zb, r)[0]) / (2 * dp)
        dMdz = (M.force_moment(z + dz, ph, alpha, beta, zb, r)[1] - M.force_moment(z - dz, ph, alpha, beta, zb, r)[1]) / (2 * dz)
        integ = max(integ, abs(dFdp - dMdz) / max(abs(dFdp), 1.0))
        # the normalised energy times alpha zetabar^4 is the dimensional energy
        rel = max(rel, abs(alpha * zb ** 4 * M.energy(p, GAMMA_PAPER) - M.energy_dimensional(z, ph, alpha, beta, zb, r))
                  / (alpha * zb ** 4))
    out["eq1_rel_err"] = rel
    out["integrability_rel_err"] = integ
    out["alpha"], out["beta"], out["energy_scale_mJ"] = alpha, beta, alpha * zb ** 4
    return out


# ------------------------------------------------------------------ step 1 and 2

def numerical_points(gamma, rng, n_starts=150):
    """Stationary points from damped Newton iterations at random starts (no closed forms used)."""
    L = M.make_landscape(gamma)
    return newton_stationary_points(L, uniform_starts(*BOX, n_starts, rng), gtol=1e-12, same_tol=SAME)


def landscape_at(gamma, rng, seeds=3):
    """Closed-form stationary points, classified; numerical search agrees; connections and barriers."""
    L = M.make_landscape(gamma)
    ref = M.stationary_points(gamma)
    pts = {}
    for name, x in ref.items():
        c = classify(L, x)
        pts[name] = dict(x=x, index=c.index, kind=c.kind, eigenvalues=c.eigenvalues, grad=c.grad_norm, E=L.E(x))
    # numerical search from random starts, several seeds: the same set, nothing more
    found_all = []
    for s in range(seeds):
        f = numerical_points(gamma, np.random.default_rng(rng.integers(1 << 31)))
        found_all.append(f)
    missing = set(ref)
    extra = 0
    for f in found_all:
        for x in f.points:
            names = [n for n, y in ref.items() if np.linalg.norm(y - x) < 1e-8]
            if names:
                missing.discard(names[0])
            else:
                extra += 1
    # downhill from each index-1 saddle, both sides
    conns = {}
    for name, p in pts.items():
        if p["index"] != 1:
            continue
        c = connect_saddle(L, p["x"], kick=1e-3, step=5e-3, gtol=1e-11)
        ends = []
        for e in c.ends:
            ends.append(next(n for n, y in ref.items() if np.linalg.norm(y - e) < 1e-6))
        conns[name] = dict(ends=ends, barriers=c.barriers, paths=c.paths)
    minima = [n for n, p in pts.items() if p["index"] == 0]
    routes = {}
    links = [(minima.index(c["ends"][0]), minima.index(c["ends"][1]), pts[s]["E"], s) for s, c in conns.items()]
    for i, a in enumerate(minima):
        for b in minima[i + 1:]:
            top, states, labels = lowest_route(len(minima), links, minima.index(a), minima.index(b))
            routes[f"{a} -> {b}"] = dict(highest_saddle_energy=top, through=[minima[k] for k in states], saddles=labels)
    return dict(gamma=gamma, points=pts, numerical_missing=sorted(missing), numerical_extra=extra,
                numerical_counts=[len(f.points) for f in found_all], connections=conns, routes=routes)


def counts_by_index(pts):
    c = {0: 0, 1: 0, 2: 0}
    for p in pts.values():
        c[p["index"]] += 1
    return c


def threshold_by_bisection(track, lo, hi, x_lo, tol=1e-9):
    """Largest gamma at which a minimum continued from (lo, x_lo) still exists, by bisection.

    ``track(gamma, x0)`` minimises from x0 at gamma and returns the minimum if it is still
    the tracked state, else None. Only minimisation and the Hessian are used.
    """
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        x = track(mid, x_lo)
        if x is None:
            hi = mid
        else:
            lo, x_lo = mid, x
    return 0.5 * (lo + hi), x_lo


def _minimize(g, x0, gtol=1e-12, max_iter=1000):
    """Descent with a modified Newton direction (|eigenvalues|, floored) and an Armijo line search.

    Every step lowers the energy, so the iteration cannot cross a saddle; it stays robust where a
    minimum is nearly flat (near a fold), where L-BFGS line searches stall.
    """
    x = np.asarray(x0, float).copy()
    for _ in range(max_iter):
        gr = M.gradient(x, g)
        if np.linalg.norm(gr) <= gtol:
            break
        w, V = np.linalg.eigh(M.hessian(x, g))
        p = -V @ ((V.T @ gr) / np.maximum(np.abs(w), 1e-8))
        E0, t = M.energy(x, g), 1.0
        while M.energy(x + t * p, g) > E0 + 1e-4 * t * (gr @ p) and t > 1e-14:
            t *= 0.5
        x = x + t * p
    return x


def numerical_thresholds():
    """Both thresholds from minimisation alone: continue the bent and the inverted minima in gamma."""
    def track_bent(g, x0):
        x = _minimize(g, x0)
        L = M.make_landscape(g)
        ok = abs(x[1]) > 1e-3 and np.linalg.norm(L.grad(x)) < 1e-9 and classify(L, x, 0.0).index == 0
        return x if ok else None

    def track_inverted(g, x0):
        x = _minimize(g, x0)
        L = M.make_landscape(g)
        ok = x[0] < 0.0 and np.linalg.norm(L.grad(x)) < 1e-9 and classify(L, x, 0.0).index == 0
        return x if ok else None

    xb = _minimize(0.5, np.array([0.2, 1.0]))
    g1, _ = threshold_by_bisection(track_bent, 0.5, 0.6, xb)
    xi = _minimize(0.9, np.array([-0.7, 0.0]))
    g2, _ = threshold_by_bisection(track_inverted, 0.9, 1.1, xi)
    return g1, g2


def approach(gamma_c, names, offsets=(1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)):
    """Hessian eigenvalues of the merging points as gamma -> gamma_c from below; scaling exponents."""
    rows = []
    for d in offsets:
        g = gamma_c - d
        L = M.make_landscape(g)
        ref = M.stationary_points(g)
        row = dict(distance=d)
        for n in names:
            row[n] = np.linalg.eigvalsh(L.hess(ref[n])).tolist()
        row["separation"] = float(max(np.linalg.norm(ref[a] - ref[b]) for a in names for b in names))
        rows.append(row)
    d = np.log([r["distance"] for r in rows])
    fit = {}
    for n in names:
        for k in range(2):
            lam = np.abs([r[n][k] for r in rows])
            fit[f"{n} eigenvalue {k}"] = float(np.polyfit(d, np.log(lam), 1)[0]) if np.all(lam > 0) else None
    fit["separation"] = float(np.polyfit(d, np.log([r["separation"] for r in rows]), 1)[0])
    return rows, fit


def sweep(gammas):
    """All stationary points, eigenvalues and barriers on a grid of gamma."""
    out = []
    for g in gammas:
        L = M.make_landscape(g)
        ref = M.stationary_points(g)
        row = dict(gamma=float(g), points={})
        for n, x in ref.items():
            c = classify(L, x)
            row["points"][n] = dict(zh=float(x[0]), ph=float(x[1]), E=L.E(x), index=c.index,
                                    eigenvalues=c.eigenvalues.tolist())
        row["barriers"] = {}
        for n, x in ref.items():
            if row["points"][n]["index"] == 1:
                c = connect_saddle(L, x, kick=1e-3, step=1e-2, gtol=1e-10)
                ends = [next(k for k, y in ref.items() if np.linalg.norm(y - e) < 1e-5) for e in c.ends]
                row["barriers"][n] = {ends[0]: float(c.barriers[0]), ends[1]: float(c.barriers[1])}
        out.append(row)
    return out


def appendix_statements(gammas):
    """Statements of Appendix A, checked on a grid of gamma."""
    res = dict(stress_free_global=True, lowest_saddles_SB=True, max_above_IB=True, inverted_range=True)
    for g in gammas:
        L = M.make_landscape(g)
        ref = M.stationary_points(g)
        E = {n: L.E(x) for n, x in ref.items()}
        others = [e for n, e in E.items() if n != "stress-free"]
        if others and min(others) <= E["stress-free"]:
            res["stress_free_global"] = False
        sb = [E[n] for n in E if n.startswith("saddle S-B")]
        rest = [E[n] for n in E if n.startswith("saddle I-B") or n == "maximum"]
        if sb and rest and max(sb) >= min(rest):
            res["lowest_saddles_SB"] = False
        if "maximum" in E and any(n.startswith("saddle I-B") for n in E):
            if E["maximum"] <= max(E[n] for n in E if n.startswith("saddle I-B")):
                res["max_above_IB"] = False
        if "inverted" in ref and not (-1.0 <= ref["inverted"][0] < 0.0):
            res["inverted_range"] = False
    return res


def crossover():
    from scipy.optimize import brentq

    def diff(g):
        L = M.make_landscape(g)
        ref = M.stationary_points(g)
        return L.E(ref["inverted"]) - L.E(ref["bent+"])
    return brentq(diff, 0.1, 0.5, xtol=1e-14)


def figure_comparison():
    """Positions (Fig. 3, mm and degrees) and energies (Fig. A.8) of the model, to set beside the reads."""
    zb, r = M.PAPER["zeta_bar"], M.PAPER["r"]
    ref = M.stationary_points(GAMMA_PAPER)
    pos = {n: M.to_physical(x, zb, r) for n, x in ref.items()}
    exp = tomllib.loads((HERE / "expected.toml").read_text())
    gA8 = exp["figureA8"]["gamma"]
    L = M.make_landscape(gA8)
    refA8 = M.stationary_points(gA8)
    EA8 = {n: L.E(x) for n, x in refA8.items()}
    return pos, EA8


def run(seed=0, plot_data=False):
    rng = np.random.default_rng(seed)
    r = dict(setup=setup_checks(rng), gamma_paper=GAMMA_PAPER)
    r["gamma_c1"], r["gamma_c2"] = M.gamma_c1(), M.GAMMA_C2
    r["gamma_c1_numerical"], r["gamma_c2_numerical"] = numerical_thresholds()
    r["crossover"] = crossover()
    r["representative"] = {float(g): landscape_at(g, rng) for g in REPRESENTATIVE}
    r["appendix"] = appendix_statements(np.linspace(0.005, 1.2, 240))
    r["approach_c1"] = approach(r["gamma_c1"], ["bent+", "saddle S-B+"])
    r["approach_c2"] = approach(1.0, ["inverted", "maximum", "saddle I-B+", "saddle I-B-"])
    r["figure_positions"], r["figureA8_energies"] = figure_comparison()
    if plot_data:
        gs = np.unique(np.concatenate([np.linspace(0.005, 1.2, 120),
                                       r["gamma_c1"] - np.array([3e-3, 1e-3, 3e-4]),
                                       1.0 - np.array([3e-3, 1e-3, 3e-4])]))
        r["sweep"] = sweep(gs)
    return r


def check(r):
    """Return a list of (name, passed, detail). Each detail gives the numbers, the difference and the tolerance."""
    def within_limit(name, got, ref, limit, basis, **kw):
        """A limit hard-coded here: the detail from compare(), the test as written (strictly below the limit)."""
        n, _, detail = compare(name, got, ref, limit, basis, **kw)
        return n, abs(got - ref) < limit, detail

    s = r["setup"]
    out = [("gradient against finite differences", s["grad_err"] < 1e-7, f"max error {s['grad_err']:.1e} (limit 1e-7)"),
           ("Hessian against finite differences of the gradient", s["hess_err"] < 1e-6,
            f"max error {s['hess_err']:.1e} (limit 1e-6)"),
           ("energy gradient against Eq. (1) as printed", s["eq1_rel_err"] < 1e-6,
            f"max relative error {s['eq1_rel_err']:.1e} (limit 1e-6)"),
           ("Eq. (1): dF/dphi against dM/dzeta (integrability)", s["integrability_rel_err"] < 1e-6,
            f"max relative difference {s['integrability_rel_err']:.1e} (limit 1e-6)")]
    exp = tomllib.loads((HERE / "expected.toml").read_text())
    e = exp["expected"]
    for key, got in [("gamma_paper", r["gamma_paper"]), ("gamma_c1", r["gamma_c1"]), ("gamma_c2", r["gamma_c2"]),
                     ("gamma_crossover", r["crossover"])]:
        spec = e[key]
        out.append(compare(f"{key} against the paper", got, spec["value"], spec["tol"], spec["basis"], spec["where"]))
    out.append(within_limit("first threshold from minimisation alone against the closed form", r["gamma_c1_numerical"],
                            r["gamma_c1"], 1e-6, "limit set in check(); the bisection stops at a bracket of 1e-9",
                            source="closed form"))
    out.append(within_limit("second threshold from minimisation alone against the closed form", r["gamma_c2_numerical"],
                            r["gamma_c2"], 1e-6, "limit set in check(); the bisection stops at a bracket of 1e-9",
                            source="closed form"))
    regime = exp["counts"]
    for g, ls in r["representative"].items():
        c = counts_by_index(ls["points"])
        want = regime["multistable"] if g < r["gamma_c1"] else regime["bistable"] if g < 1 else regime["monostable"]
        got = [c[0], c[1], c[2]]
        out.append((f"gamma = {g:.4f}: minima, index-1 saddles, maxima as in the paper", got == want,
                    f"{got} vs {want}"))
        ok = all(p["grad"] < 1e-10 for p in ls["points"].values())
        out.append((f"gamma = {g:.4f}: every closed-form point is stationary", ok,
                    f"max |grad| {max(p['grad'] for p in ls['points'].values()):.1e} (limit 1e-10)"))
        out.append((f"gamma = {g:.4f}: Newton from random starts (3 seeds) finds the same set, nothing more",
                    not ls["numerical_missing"] and ls["numerical_extra"] == 0,
                    f"found {ls['numerical_counts']} points; missing {ls['numerical_missing']}; extra {ls['numerical_extra']}"))
    a = r["appendix"]
    out.append(("stress-free state is the global minimum for all gamma (p. 16)", a["stress_free_global"], "grid of 240 gamma"))
    out.append(("saddles stress-free/bent are the lowest unstable points where they exist (p. 16)",
                a["lowest_saddles_SB"], "grid of 240 gamma"))
    out.append(("maximum lies above the saddles next to the inverted state (p. 16)", a["max_above_IB"], "grid of 240 gamma"))
    out.append(("inverted state lies in -1 <= zh < 0 (p. 16)", a["inverted_range"], "grid of 240 gamma"))
    lsp = r["representative"][float(GAMMA_PAPER)]
    rt = lsp["routes"]["stress-free -> inverted"]
    out.append(("folded -> deployed: the easiest route passes through a bent state (p. 9)",
                len(rt["through"]) == 3 and rt["through"][1].startswith("bent"), " -> ".join(rt["through"])))
    rt = lsp["routes"]["bent+ -> bent-"]
    out.append(("bent -> bent: the easiest route passes through the stress-free (folded) state (p. 9)",
                rt["through"] == ["bent+", "stress-free", "bent-"], " -> ".join(rt["through"])))
    # Fig. 3 positions and Fig. A.8 energies (read from the figures). Positions are read in pixels, so their
    # tolerances are absolute: no per cent.
    f3 = exp["figure3"]
    for n, spec in f3.items():
        if not isinstance(spec, dict):
            continue
        zeta, phi = r["figure_positions"][n]
        name = f"Fig. 3 position of {n} against the reading of the figure"
        _, okz, dz = compare(name, zeta, spec["zeta_mm"], f3["tol_zeta_mm"], f3["basis"], "read from Fig. 3",
                             unit="mm", percent=False)
        _, okp, dp = compare(name, phi, spec["phi_deg"], f3["tol_phi_deg"], "the same reading", unit="deg",
                             percent=False)
        out.append((name, okz and okp, f"zeta {dz}; phi {dp}"))
    fa = exp["figureA8"]
    for n, val in fa["energies"].items():
        got = r["figureA8_energies"][n]
        out.append(compare(f"Fig. A.8 energy of {n} at gamma = {fa['gamma']} against the reading of the figure", got, val,
                           fa["tol"], fa["basis"], "read from Fig. A.8", unit="alpha zetabar^4"))
    # Step 2: the thresholds as bifurcations, from the Hessian eigenvalues. Over gamma_c - gamma
    # from 1e-1 to 1e-4, |eigenvalue| ~ (gamma_c - gamma)^p: p = 1/2 for an eigenvalue that vanishes
    # at the threshold (fold scaling), p = 0 for one that stays finite.
    rows, fit = r["approach_c1"]
    p_small = [fit[f"{n} eigenvalue 0"] for n in ("bent+", "saddle S-B+")]   # eigvalsh: ascending order
    p_large = [fit[f"{n} eigenvalue 1"] for n in ("bent+", "saddle S-B+")]
    last = rows[-1]
    out.append(("at gamma_c1: exponents of the eigenvalues of the bent state and the saddle S-B, and of their "
                "separation, against a fold (1/2 for the vanishing ones and the separation, 0 for the others)",
                all(abs(p - 0.5) < 0.05 for p in p_small) and all(abs(p) < 0.05 for p in p_large)
                and abs(fit["separation"] - 0.5) < 0.05,
                f"exponents of the vanishing eigenvalues {[round(p, 3) for p in p_small]}, of the others "
                f"{[round(p, 3) for p in p_large]}, of the separation {fit['separation']:.3f} (limit: within 0.05 of "
                f"1/2, of 0 and of 1/2, set in check()); at 1e-4 the "
                f"eigenvalues are {np.round(last['bent+'], 3).tolist()} (bent) and {np.round(last['saddle S-B+'], 3).tolist()} (saddle)"))
    rows, fit = r["approach_c2"]
    names = ("inverted", "maximum", "saddle I-B+", "saddle I-B-")
    expo = [fit[f"{n} eigenvalue {k}"] for n in names for k in (0, 1)]
    last = rows[-1]
    out.append(("at gamma = 1: exponents of both eigenvalues of the four merging points (inverted, maximum, two "
                "saddles), and of their separation, against 1/2",
                all(abs(p - 0.5) < 0.05 for p in expo) and abs(fit["separation"] - 0.5) < 0.05,
                f"exponents of all eight eigenvalues {[round(p, 3) for p in expo]}, of the separation "
                f"{fit['separation']:.3f} (limit: within 0.05 of 1/2, set in check()); at 1e-4 the largest |eigenvalue| is "
                f"{max(max(abs(np.array(last[n]))) for n in names):.3f}"))
    return out


# ------------------------------------------------------------------ output

def to_json(r):
    def pt(p, zb, rr):
        z, ph = M.to_physical(p["x"], zb, rr)
        return dict(zh=float(p["x"][0]), ph=float(p["x"][1]), zeta_mm=float(z), phi_deg=float(ph),
                    U=float(p["E"]), index=int(p["index"]), eigenvalues=[float(v) for v in p["eigenvalues"]])
    zb, rr = M.PAPER["zeta_bar"], M.PAPER["r"]
    rep = {}
    for g, ls in r["representative"].items():
        rep[f"{g:.6f}"] = dict(
            points={n: pt(p, zb, rr) for n, p in ls["points"].items()},
            connections={n: dict(ends=c["ends"], barrier_from_end=[float(b) for b in c["barriers"]])
                         for n, c in ls["connections"].items()},
            routes=ls["routes"])
    return dict(
        note=("Normalised variables of Eq. (A.1): zh = zeta/zetabar, ph = r phi/zetabar; U = energy / (alpha zetabar^4), "
              "zero at the stress-free state. Millimetres and degrees for the printed frustum (zetabar = -2.28 mm, "
              "r = 11.1 mm). Multiply U by energy_scale_mJ for millijoules (first unit cell, E = 0.92 GPa)."),
        gamma_paper=r["gamma_paper"], gamma_c1=r["gamma_c1"], gamma_c2=r["gamma_c2"], crossover=r["crossover"],
        energy_scale_mJ=r["setup"]["energy_scale_mJ"], representative=rep,
        approach_gamma_c1=dict(rows=r["approach_c1"][0], exponents=r["approach_c1"][1]),
        approach_gamma_1=dict(rows=r["approach_c2"][0], exponents=r["approach_c2"][1]),
        sweep=r.get("sweep"))


def plot(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    zlab, plab, ulab = r"$\zeta/\bar\zeta$", r"$r\varphi/\bar\zeta$", r"$U/(\alpha\bar\zeta^4)$"
    colors = {0: "#1f5fbf", 1: "#d62728", 2: "#7f3fbf"}
    marks = {0: "o", 1: "X", 2: "^"}
    # Figure 1: maps at four values of gamma
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.4))
    zs, ps = np.linspace(-1.5, 1.5, 241), np.linspace(-1.6, 1.6, 257)
    Z, P = np.meshgrid(zs, ps)
    for ax, g in zip(axes.ravel(), (0.2, float(GAMMA_PAPER), 0.75, 1.1)):
        U = M.energy((Z, P), g)
        ax.contour(Z, P, U, levels=np.linspace(0, 6.0, 25), linewidths=0.5, cmap="viridis")
        ls = r["representative"][g]
        for c in ls["connections"].values():
            for path in c["paths"]:
                ax.plot(path[:, 0], path[:, 1], color="0.15", lw=1.4)
        for n, p in ls["points"].items():
            ax.plot(*p["x"], marks[p["index"]], color=colors[p["index"]], ms=9, mec="k", mew=0.6)
        ax.set_title(rf"$\gamma$ = {g:.3f}" + (" (printed frustum)" if g == float(GAMMA_PAPER) else ""), fontsize=10)
        ax.set_xlabel(zlab), ax.set_ylabel(plab)
        ax.set_aspect("equal")
    handles = [plt.Line2D([], [], ls="", marker=marks[k], color=colors[k], mec="k", ms=8, label=KIND[k]) for k in (0, 1, 2)]
    handles.append(plt.Line2D([], [], color="0.15", label="downhill from each saddle"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "landscape_maps.png", dpi=90)
    plt.close(fig)

    # Figure 2: everything against gamma
    sw = r["sweep"]
    gs = np.array([row["gamma"] for row in sw])
    branches = ["stress-free", "inverted", "bent+", "saddle S-B+", "saddle I-B+", "maximum"]
    style = {"stress-free": ("#1f5fbf", "-"), "inverted": ("#2ca02c", "-"), "bent+": ("#ff7f0e", "-"),
             "saddle S-B+": ("#d62728", "--"), "saddle I-B+": ("#9467bd", "--"), "maximum": ("#7f7f7f", ":")}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for b in branches:
        get = lambda key: np.array([row["points"][b][key] if b in row["points"] else np.nan for row in sw])
        lab = b.replace("+", "")
        axes[0, 0].plot(gs, get("E"), color=style[b][0], ls=style[b][1], label=lab)
        axes[1, 0].plot(gs, get("zh"), color=style[b][0], ls=style[b][1], label=lab)
        axes[1, 1].plot(gs, get("ph"), color=style[b][0], ls=style[b][1], label=lab)
    axes[0, 0].set_ylabel(ulab + " at the stationary point")
    axes[1, 0].set_ylabel(zlab + " of the stationary point")
    axes[1, 1].set_ylabel(plab + " of the stationary point (+ branch)")
    pairs = [("saddle S-B+", "stress-free", "S-B saddle, out of stress-free"),
             ("saddle S-B+", "bent+", "S-B saddle, out of bent"),
             ("saddle I-B+", "bent+", "I-B saddle, out of bent"),
             ("saddle I-B+", "inverted", "I-B saddle, out of inverted"),
             ("saddle I-B+", "stress-free", r"I-B saddle, out of stress-free ($\gamma > \gamma_{c1}$)")]
    for s, m, lab in pairs:
        B = np.array([row["barriers"].get(s, {}).get(m, np.nan) for row in sw])
        axes[0, 1].plot(gs, B, label=lab)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylabel(r"barrier $/(\alpha\bar\zeta^4)$")
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]):
        for gc in (r["gamma_c1"], 1.0):
            ax.axvline(gc, color="k", lw=0.6)
        ax.axvline(r["gamma_paper"], color="k", lw=0.6, ls=":")
        ax.set_xlabel(r"$\gamma$")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=7)
    for ax, (rows, fit), names, title in [
            (axes[0, 2], r["approach_c1"], ["bent+", "saddle S-B+"], r"approaching $\gamma_{c1}$: bent state meets saddle S-B"),
            (axes[1, 2], r["approach_c2"], ["inverted", "maximum", "saddle I-B+"], r"approaching $\gamma$ = 1: four points meet")]:
        d = np.array([row["distance"] for row in rows])
        for n in names:
            for k in range(2):
                lam = np.abs([row[n][k] for row in rows])
                ax.loglog(d, lam, "o-" if k == 0 else "s--", ms=4, label=rf"{n.replace('+', '')}, $|\lambda_{k + 1}|$")
        ax.loglog(d, 0.5 * np.sqrt(d / d[0]) * 10 ** 0.5, "k:", lw=0.8, label="slope 1/2")
        ax.set_xlabel(r"$\gamma_c - \gamma$")
        ax.set_ylabel("|Hessian eigenvalue|")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "landscape_vs_gamma.png", dpi=90)
    plt.close(fig)


def _rounded(obj, sig=7):
    if isinstance(obj, float):
        return float(f"{obj:.{sig}g}")
    if isinstance(obj, dict):
        return {k: _rounded(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_rounded(v, sig) for v in obj]
    if isinstance(obj, np.floating):
        return float(f"{float(obj):.{sig}g}")
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


if __name__ == "__main__":
    want_plot = "--plot" in sys.argv
    r = run(plot_data=want_plot)
    print(f"gamma of the printed frustum {r['gamma_paper']:.5f}; thresholds {r['gamma_c1']:.5f} and {r['gamma_c2']:.5f}; "
          f"crossover {r['crossover']:.5f}; energy scale alpha zetabar^4 = {r['setup']['energy_scale_mJ']:.3f} mJ")
    ls = r["representative"][float(GAMMA_PAPER)]
    for n, c in ls["connections"].items():
        print(f"  {n}: connects {c['ends'][0]} and {c['ends'][1]}; barriers {c['barriers'][0]:.4f} and {c['barriers'][1]:.4f}")
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if want_plot:
        plot(r)
        (HERE / "landscape.json").write_text(json.dumps(_rounded(to_json(r)), indent=1, default=float))
        print(f"saved {HERE / 'landscape_maps.png'}, {HERE / 'landscape_vs_gamma.png'}, {HERE / 'landscape.json'}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)
