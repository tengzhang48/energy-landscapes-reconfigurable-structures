"""The energy landscape behind the commutative and non-commutative responses.

    python examples/three_bit_toggle/landscape.py            # landscape, checks, figures (several minutes)
    python examples/three_bit_toggle/landscape.py --quick    # fewer random starts, coarser map

The paper (Wu and Pasini 2026) explains its result with a rolling-ball
picture (its Fig. 2) and says that the controlling bit C toggles the response
"by altering the number and distribution of local energy minima". It computes
equilibrium paths, not the landscape. Here:

1. Stable shapes of the unloaded structure: L-BFGS from random starts in a box
   (several seeds), Newton-polished, deduplicated, each checked as a minimum.
2. Transition states between every two shapes that differ in one bit:
   binary-image search, Newton refinement, Hessian index 1 checked. The saddle
   that each of the paper's load paths crosses (where its reaction force falls
   through zero) is refined and compared with them.
3. Minimum energy paths: gradient flow from each transition state, started on
   both sides of its unstable mode; where they end gives the network.
4. The relaxed energy over (u*_A, u*_B): every other unknown minimised at fixed
   u_A, u_B, with C open and with C closed; the computed counterpart of the
   paper's Fig. 2, with the loading routes drawn on it.
5. The loaded landscape: the stationary points of U - F u_i at a force F are
   the points of the load path where the reaction equals F. Their energies give
   the barrier in both directions against F; it vanishes at the limit points.
6. One control: the paper's stiffness factor lambda (k_bit -> lambda k_bit,
   Section 2.6). Stable shapes and transition states with C open are followed
   in lambda; where a shape meets its transition state (a fold) the network
   changes, and the paper's bounds 0.53 and 1.92 are these folds.

Energies in mJ (U* = U / 389.2 J), lengths in mm. Writes results/landscape.json and
landscape.png, network.png, paths.png, loaded.png, lambda.png.
"""
from __future__ import annotations

import os

# 15 unknowns: threaded BLAS only adds overhead, and its threads spin on a busy machine
# (measured: 18x slower wall time under load). Set before NumPy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
# The model runs on the CPU; without this JAX would also open a context on a GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import itertools
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import model as M  # noqa: E402
import run as paper  # noqa: E402

from reconfig import Landscape, bitss, classify, find_minimum, refine_saddle  # noqa: E402
from reconfig.checks import compare  # noqa: E402
from reconfig.continuation import follow, refine_on_curve  # noqa: E402

GTOL = paper.GTOL
EIG_TOL = 1e-6


class Counted(Landscape):
    """A landscape that counts its energy, gradient and Hessian evaluations."""

    def __init__(self, base: Landscape):
        super().__init__(base.energy, base.gradient, base.hessian)
        self.n_E = self.n_g = self.n_H = 0

    def E(self, x):
        self.n_E += 1
        return super().E(x)

    def grad(self, x):
        self.n_g += 1
        return super().grad(x)

    def hess(self, x, h=1e-5):
        self.n_H += 1
        return super().hess(x, h)

    def counts(self):
        return dict(energy=self.n_E, gradient=self.n_g, hessian=self.n_H)


def scaled_distance(a, b):
    """Distance with angles in rad and displacements in units of 10 mm."""
    w = np.ones(M.N)
    for bit in M.BITS:
        w[M.IU[bit]] = w[M.IV[bit]] = 0.1
    return float(np.linalg.norm(w * (np.asarray(a) - np.asarray(b))))


# ---------------------------------------------------------------------------------------------
# 1. stable shapes from random starts
def random_start(m: M.Model, rng):
    """A point drawn uniformly from a box that contains the open and the closed range of every bit."""
    q = np.zeros(M.N)
    q[:3] = rng.uniform(-0.3, 0.3, 3)
    for k, b in enumerate(M.BITS):
        d, c = m.p["d"][k], np.pi - m.p["omega"][k]
        q[M.IU[b]] = rng.uniform(-0.5 * d, 2.5 * d)
        q[M.IV[b]] = rng.uniform(-0.5 * d, 0.5 * d)
        q[M.IT1[b]] = rng.uniform(-0.5, c + 0.5)
        q[M.IT2[b]] = rng.uniform(-c - 0.5, 0.5)
    return q


def survey_minima(m: M.Model, seeds=(0, 1, 2), n_per_seed=100):
    """Minimise from random starts; returns the distinct minima and per-seed statistics."""
    base = m.landscape()
    found, stats = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        L = Counted(base)
        t0 = time.time()
        n_ok, n_fail, labels = 0, 0, {}
        fails = {}
        for _ in range(n_per_seed):
            x0 = random_start(m, rng)
            try:
                x = find_minimum(L, x0, rtol=1e-12, atol=GTOL)
                x = paper.polish(L, x)
            except RuntimeError as err:
                n_fail += 1
                key = str(err).split(":")[0]
                fails[key] = fails.get(key, 0) + 1
                continue
            cl = classify(L, x, tol=EIG_TOL)
            if cl.kind != "minimum":
                n_fail += 1
                fails[f"ended on a {cl.kind}"] = fails.get(f"ended on a {cl.kind}", 0) + 1
                continue
            n_ok += 1
            lab = m.state_label(x)
            labels[lab] = labels.get(lab, 0) + 1
            if not any(scaled_distance(x, y) < 1e-4 for y in found):
                found.append(x)
        stats.append(dict(seed=seed, starts=n_per_seed, minima=n_ok, failed=n_fail, failures=fails,
                          by_label=dict(sorted(labels.items())), seconds=time.time() - t0, **L.counts()))
    found.sort(key=lambda x: (x[M.IT1["C"]] - x[M.IT2["C"]] > 1.0, m.E(x)))
    return found, stats


# ---------------------------------------------------------------------------------------------
# 2-3. transition states and the paths from them
def lowest_mode(L, x):
    w, V = np.linalg.eigh(L.hess(x))
    return w[0], V[:, 0]


def gradient_flow(L, x0, gtol=1e-7, t_max=1e7):
    """Steepest-descent path dx/dt = -grad U from x0 (stiff, so BDF with the exact Hessian)."""
    from scipy.integrate import solve_ivp

    def event(t, x):
        return np.linalg.norm(L.grad(x)) - gtol
    event.terminal = True
    sol = solve_ivp(lambda t, x: -L.grad(x), (0.0, t_max), x0, method="BDF", jac=lambda t, x: -L.hess(x),
                    events=event, rtol=1e-8, atol=1e-10)
    return sol.y.T


def descend_both_ways(m, L, ts, minima, kick=1e-3):
    """Ends of the two gradient-flow paths from a transition state, matched to the known minima."""
    lam, v = lowest_mode(L, ts)
    ends, paths = [], []
    for sgn in (+1, -1):
        P = gradient_flow(L, ts + sgn * kick * v / np.linalg.norm(v))
        x = paper.polish(L, P[-1])
        j = next((i for i, y in enumerate(minima) if scaled_distance(x, y) < 1e-4), None)
        ends.append(j)
        paths.append(P)
    return ends, paths, lam


def find_transition_states(m, minima, pairs, bitss_f=(0.5, 0.2, 0.05)):
    """Binary-image search between each pair (retry with slower shrinking), Newton-refined, classified."""
    base = m.landscape()
    out = []
    for i, j in pairs:
        rec = dict(pair=(i, j), attempts=[])
        for f in bitss_f:
            L = Counted(base)
            t0 = time.time()
            try:
                b = bitss(L, minima[i], minima[j], f=f)
                x = b.saddle
                cl = classify(L, x, tol=EIG_TOL)
                ok = b.refined and cl.kind == "index-1 saddle"
                rec["attempts"].append(dict(f=f, refined=b.refined, kind=cl.kind, grad=cl.grad_norm,
                                            seconds=time.time() - t0, **L.counts()))
            except (ValueError, RuntimeError) as err:
                rec["attempts"].append(dict(f=f, error=str(err), seconds=time.time() - t0, **L.counts()))
                ok, x = False, None
            if ok:
                rec["ts"] = x
                break
        out.append(rec)
    return out


def adjacent_pairs(m, minima):
    labs = [m.state_label(x) for x in minima]
    return [(i, j) for i, j in itertools.combinations(range(len(minima)), 2)
            if sum(a != b for a, b in zip(labs[i], labs[j])) == 1]


# ---------------------------------------------------------------------------------------------
# 4. relaxed energy over (u*_A, u*_B)
def relaxed_map(m, q_start, uA_star, uB_star, keep=None):
    """min over the other 13 unknowns at fixed (u_A, u_B).

    The sweep starts at the grid point nearest to ``q_start`` and moves outward, each point warm-started
    from its finished neighbour, so that the structure stays in the basin of the start shape (bit C open
    or closed). It is done twice, rows first and columns first, and the lower energy is kept among the
    points that satisfy ``keep(q)`` (for example: C still closed); the others stay at infinity."""
    L = m.landscape()
    free = [i for i in range(M.N) if i not in (M.IU["A"], M.IU["B"])]
    dA, dB = m.p["d"][0], m.p["d"][1]
    nA, nB = len(uA_star), len(uB_star)
    best = np.full((nB, nA), np.inf)
    bestq = np.zeros((nB, nA, M.N))
    us = m.u_star(q_start)
    ja0, jb0 = int(np.argmin(np.abs(uA_star - us[0]))), int(np.argmin(np.abs(uB_star - us[1])))

    def relax(q, uA, uB):
        q = q.copy()
        q[M.IU["A"]], q[M.IU["B"]] = uA, uB

        def E(x):
            y = q.copy()
            y[free] = x
            return L.E(y)

        def g(x):
            y = q.copy()
            y[free] = x
            return L.grad(y)[free]

        x = find_minimum(Landscape(E, g), q[free], rtol=1e-10, atol=1e-6)
        q[free] = x
        return q

    for rows_first in (True, False):
        Q = {}

        def solve(ja, jb, q_from):
            try:
                Q[(ja, jb)] = relax(q_from, uA_star[ja] * dA, uB_star[jb] * dB)
            except RuntimeError:
                Q[(ja, jb)] = None

        n_out, n_in = (nB, nA) if rows_first else (nA, nB)
        o0, i0 = (jb0, ja0) if rows_first else (ja0, jb0)
        key = (lambda o, i: (i, o)) if rows_first else (lambda o, i: (o, i))   # (ja, jb)
        for o in [o0] + list(range(o0 + 1, n_out)) + list(range(o0 - 1, -1, -1)):
            if o == o0:
                seed = q_start
            else:
                prev = Q.get(key(o - 1 if o > o0 else o + 1, i0))
                if prev is None:
                    continue
                seed = prev
            solve(*key(o, i0), seed)
            for direction in (+1, -1):
                i = i0 + direction
                while 0 <= i < n_in:
                    prev = Q.get(key(o, i - direction))
                    if prev is None:
                        break
                    solve(*key(o, i), prev)
                    i += direction
        for (ja, jb), q in Q.items():
            if q is not None and (keep is None or keep(q)):
                e = L.E(q)
                if e < best[jb, ja]:
                    best[jb, ja], bestq[jb, ja] = e, q
    return best, bestq


# ---------------------------------------------------------------------------------------------
# 5. the loaded landscape along a load path
def loaded_barriers(m, lp, n=240):
    """Barriers out of the two stable branches of a load path, against the force F.

    Rows (F, out of the start shape, back out of the pushed-closed shape). The start-shape branch is traced
    from zero load upward only, so the first barrier is NaN for forces below its range; the second is
    defined from the smallest force F_min (where the pushed-closed shape disappears) up to F_max."""
    F, u = lp.F, lp.q[:, M.IU[lp.bit]]
    E = lp.E
    dF = np.diff(F)
    k1 = int(np.argmax(dF < 0))                    # end of the first rising branch (largest force)
    k2 = k1 + int(np.argmax(dF[k1:] > 0))          # end of the falling branch (smallest force or contact)

    def at(lo, hi, Fv):
        seg = slice(lo, hi + 1)
        Fs, us, Es = F[seg], u[seg], E[seg]
        idx = np.where((Fs[:-1] - Fv) * (Fs[1:] - Fv) <= 0)[0]
        if len(idx) == 0:
            return np.nan
        i = idx[0]
        t = (Fv - Fs[i]) / (Fs[i + 1] - Fs[i])
        uu, ee = us[i] + t * (us[i + 1] - us[i]), Es[i] + t * (Es[i + 1] - Es[i])
        return ee - Fv * uu

    rows = []
    f_lo = lp.F_min if np.isfinite(lp.F_min) else F[k2]
    for Fv in np.linspace(f_lo, lp.F_max, n)[1:-1]:
        P1, Ps, P2 = at(0, k1, Fv), at(k1, k2, Fv), at(k2, len(F) - 1, Fv)
        if not np.isfinite(Ps):
            continue
        rows.append((Fv, Ps - P1, Ps - P2))
    return np.array(rows), (k1, k2)


def index_along(m, lp):
    L = m.landscape()
    return np.array([classify(L, q, tol=EIG_TOL).index for q in lp.q])


# ---------------------------------------------------------------------------------------------
# 6. stationary points followed in lambda
def lambda_branch(over, q0, lam0, direction, lam_range=(0.1, 2.6), max_steps=4000):
    """Follow grad U(q; lambda) = 0 from (q0, lam0)."""
    def model(lam):
        return M.Model(**dict(over, k_bit_scale=float(lam)))

    def G(y):
        return model(y[-1]).grad(y[:M.N])

    def J(y, h=1e-6):
        dg = (model(y[-1] + h).grad(y[:M.N]) - model(y[-1] - h).grad(y[:M.N])) / (2 * h)
        return np.hstack([model(y[-1]).hess(y[:M.N]), dg[:, None]])

    sc = np.ones(M.N + 1)
    for b in M.BITS:
        sc[M.IU[b]] = sc[M.IV[b]] = 10.0
    d = np.zeros(M.N + 1)
    d[-1] = direction
    c = follow(G, J, np.append(q0, lam0), d, ds=0.01, ds_max=0.05, scale=sc, tol=paper.TOL, xtol=paper.XTOL,
               max_steps=max_steps, stop=lambda y: not (lam_range[0] <= y[-1] <= lam_range[1])
               or np.max(np.abs(y[[M.IT1[b] for b in M.BITS]])) > 4.0)
    folds = []
    for k in c.folds(M.N):
        y, _ = refine_on_curve(G, J, c, k, lambda y, t: t[-1], scale=sc, tol=paper.TOL, xtol=paper.XTOL)
        folds.append(y)
    return c, folds, model


# ---------------------------------------------------------------------------------------------
def run(quick=False, geometry="a"):
    over = dict(paper.GEOMETRIES[geometry])
    m = M.Model(**over)
    L = m.landscape()
    U0 = m.p["U0"]
    r = dict(geometry=geometry)
    t_all = time.time()

    # 1. stable shapes
    seeds = (0, 1) if quick else (0, 1, 2)
    minima, stats = survey_minima(m, seeds=seeds, n_per_seed=20 if quick else 40)
    r["minima"], r["minima_stats"] = minima, stats
    labels = [m.state_label(x) for x in minima]
    r["labels"] = labels

    # the paper's load paths (C open and closed, both orders) and the saddles they cross
    rp = paper.run(geometry)
    r["paper_run"] = rp
    path_saddles = []
    for key, c in rp["cases"].items():
        for ld in c["loads"]:
            if ld["saddle"] is not None:
                path_saddles.append((key, ld["path"].bit, ld["saddle"], m.state_label(ld["path"].q0),
                                     m.state_label(ld["released"])))
    if rp["loadC"]["saddle"] is not None:
        path_saddles.append((("rest", "C"), "C", rp["loadC"]["saddle"], "000", "001"))

    # 2. transition states between shapes that differ in one bit
    pairs = adjacent_pairs(m, minima)
    n_adjacent = len(pairs)
    # reopening C from 101 cannot end in 100 (not a stable shape): search 101 - 000 and 101 - 110 as well
    for a, b in (("101", "000"), ("101", "110")):
        if a in labels and b in labels:
            pairs.append((labels.index(a), labels.index(b)))
    ts_records = find_transition_states(m, minima, pairs)
    for n_, rec in enumerate(ts_records):
        rec["extra"] = n_ >= n_adjacent
    r["ts_records"] = ts_records

    # 3. paths from each transition state
    network = []
    for rec in ts_records:
        if "ts" not in rec:
            continue
        ts = rec["ts"]
        ends, paths, lam = descend_both_ways(m, L, ts, minima)
        i, j = rec["pair"]
        e_ts = m.E(ts)
        network.append(dict(extra=rec["extra"], pair=(labels[i], labels[j]),
                            ends=[None if e is None else labels[e] for e in ends],
                            E_ts=e_ts, U_star_ts=e_ts / U0,
                            barrier_from=(labels[i], (e_ts - m.E(minima[i])) / U0),
                            barrier_to=(labels[j], (e_ts - m.E(minima[j])) / U0),
                            lowest_eigenvalue=lam, ts=ts, paths=paths,
                            index=classify(L, ts, tol=EIG_TOL).index))
    r["network"] = network

    # compare each load-path saddle with the transition states of the network
    comp = []
    for key, bit, s, a, b in path_saddles:
        cl = classify(L, s, tol=EIG_TOL)
        dmin, which = min(((scaled_distance(s, n["ts"]), n["pair"]) for n in network), default=(np.inf, None))
        comp.append(dict(case=key, bit=bit, start=a, end=b, index=cl.index, E=m.E(s), nearest_ts=which,
                         distance=dmin, barrier_star=(m.E(s) - m.E(next(x for x, l in zip(minima, labels) if l == a)))
                         / U0 if a in labels else None))
    r["path_saddles"] = comp

    # 4. relaxed map over (u*_A, u*_B)
    nA, nB = (17, 15) if quick else (25, 22)
    uA = np.linspace(-1.0, 2.2, nA)
    uB = np.linspace(-0.6, 2.2, nB)
    maps = {}
    for cname, q_start in (("open", minima[labels.index("000")]), ("closed", minima[labels.index("001")])):
        t0 = time.time()
        half = np.pi - m.p["omega"][2]           # C counts as closed past half of its closed compatible rotation

        def keep(q, closed=(cname == "closed")):
            return (q[M.IT1["C"]] - q[M.IT2["C"]] > half) == closed
        Emap, Qmap = relaxed_map(m, q_start, uA, uB, keep=keep)
        ok = np.isfinite(Emap)
        maps[cname] = dict(E=np.where(ok, Emap, np.nan), seconds=time.time() - t0, masked=int(np.sum(~ok)), failed=0)
    r["maps"], r["map_axes"] = maps, (uA, uB)

    # 5. loaded landscape along the paper's paths
    loaded = {}
    for key, c in rp["cases"].items():
        for n_, ld in enumerate(c["loads"]):
            lp = ld["path"]
            tag = f"C {key[0]}, {key[1][0]}->{key[1][1]}, load {n_ + 1} ({lp.bit})"
            bars, (k1, k2) = loaded_barriers(m, lp)
            idx = index_along(m, lp)
            rising, falling = idx[:k1 - 1], idx[k1 + 2:k2 - 1]     # one point kept away from each limit point
            loaded[tag] = dict(bars=bars, F_max=lp.F_max, F_min=lp.F_min, start=m.state_label(lp.q0),
                               end=m.state_label(ld["released"]), index_rising=sorted(set(rising.tolist())),
                               index_falling=sorted(set(falling.tolist())), bit=lp.bit,
                               odd_points=[(int(j), float(lp.u_star[j]), float(lp.F[j]), int(idx[j]))
                                           for j in range(k2 - 1) if (j < k1 - 1 and idx[j] != 0)
                                           or (k1 + 2 <= j and idx[j] != 1)])
    r["loaded"] = loaded

    # 6. stationary points with C open followed in lambda
    lam_res = {}
    for contact_scaled in (True, False):
        o = dict(over, contact_scales_with_k_bit=contact_scaled)
        branches = []
        # the state 110 and the saddle 010-110 at lambda = 1 (C open)
        i110 = labels.index("110")
        signs = (+1.0, -1.0) if contact_scaled else (+1.0,)     # the downward branches only for the figure
        for sgn in signs:
            c1, f1, _ = lambda_branch(o, minima[i110], 1.0, sgn)
            branches.append((f"110 (C open), lambda {'up' if sgn > 0 else 'down'} from 1", c1, f1))
        # the state 100 exists only for small lambda: get it by Algorithm 1 at lambda = 0.3
        m03 = M.Model(**dict(o, k_bit_scale=0.3))
        qA, loadsA = paper.sequence(m03, np.zeros(M.N), "A")
        if m03.state_label(qA) == "100":
            for sgn in signs:
                c2, f2, _ = lambda_branch(o, qA, 0.3, sgn)
                branches.append((f"100 (C open), lambda {'up' if sgn > 0 else 'down'} from 0.3", c2, f2))
        lam_res["scaled" if contact_scaled else "fixed"] = branches
    r["lambda"] = lam_res
    # both orders with C open on either side of the two folds (Algorithm 1)
    orders = {}
    for lam in (0.3, 1.0, 2.2):
        ml = M.Model(**dict(over, k_bit_scale=lam))
        orders[lam] = {order: ml.state_label(paper.sequence(ml, np.zeros(M.N), order)[0]) for order in ("AB", "BA")}
    r["lambda_orders"] = orders
    r["seconds"] = time.time() - t_all
    r["model"] = m
    return r


def check(r):
    m = r["model"]
    exp = tomllib.loads((HERE / "expected.toml").read_text())
    out = []
    labs = r["labels"]
    open_ = sorted(lab for lab in labs if lab[2] == "0")
    closed = sorted(lab for lab in labs if lab[2] == "1")
    out.append(("stable shapes with C open: 00, 01, 11 (Fig. 10(a), Fig. D.1(a-c))", open_ == ["000", "010", "110"],
                f"found {open_}"))
    out.append(("stable shapes with C closed: 00, 10, 01, 11 (Fig. 10(b), Fig. D.1(d-g))",
                closed == ["001", "011", "101", "111"], f"found {closed}"))
    for k, x in enumerate(r["minima"]):
        cl = classify(m.landscape(), x, tol=EIG_TOL)
        out.append((f"shape {labs[k]} is a minimum", cl.kind == "minimum" and cl.grad_norm < 1e-7,
                    f"{cl.kind}, |grad| {cl.grad_norm:.1e} (limit 1e-7), lowest eigenvalue {cl.eigenvalues[0]:.3g}"))
    for rec in r["ts_records"]:
        i, j = rec["pair"]
        out.append((f"transition state {labs[i]}-{labs[j]} found and refined", "ts" in rec,
                    "; ".join(f"f={a['f']}: " + (a.get("kind") or a.get("error", "")) for a in rec["attempts"])))
    for n in r["network"]:
        out.append((f"transition state {n['pair'][0]}-{n['pair'][1]} has index 1", n["index"] == 1,
                    f"index {n['index']}, lowest eigenvalue {n['lowest_eigenvalue']:.3g}"))
        if n["extra"]:      # the search between 101 and a C-open shape: report where its paths go
            out.append((f"search {n['pair'][0]}-{n['pair'][1]}: the paths from its saddle end in two stable shapes",
                        all(e is not None for e in n["ends"]), f"ends {n['ends']}"))
            continue
        out.append((f"paths from {n['pair'][0]}-{n['pair'][1]} end in its two shapes",
                    sorted(e for e in n["ends"] if e) == sorted(n["pair"]), f"ends {n['ends']}"))
    # Mirror symmetry: with l_B = l_C and alpha_B = alpha_C the reflection across bit A's axis swaps B and C,
    # so a shape or transition state and its mirror image (labels ABC -> ACB) have the same energy.
    if np.isclose(m.p["l"][1], m.p["l"][2]) and np.isclose(m.p["alpha_rad"][1], m.p["alpha_rad"][2]):
        mir = lambda lab: lab[0] + lab[2] + lab[1]   # noqa: E731
        E = {lab: m.E(x) for lab, x in zip(labs, r["minima"])}
        for lab in sorted(E):
            if mir(lab) in E and mir(lab) > lab:
                out.append((f"energies of the mirror shapes {lab} and {mir(lab)}", abs(E[lab] - E[mir(lab)]) < 1e-6,
                            f"{E[lab]:.6f} vs {E[mir(lab)]:.6f} mJ, difference {E[lab] - E[mir(lab)]:+.1e} mJ "
                            f"(limit 1e-6 mJ)"))
        T = {tuple(sorted(n["pair"])): n["E_ts"] for n in r["network"]}
        for pair in sorted(T):
            mp_ = tuple(sorted((mir(pair[0]), mir(pair[1]))))
            if mp_ in T and mp_ > pair:
                out.append((f"energies of the mirror transition states {pair} and {mp_}", abs(T[pair] - T[mp_]) < 1e-6,
                            f"{T[pair]:.6f} vs {T[mp_]:.6f} mJ, difference {T[pair] - T[mp_]:+.1e} mJ (limit 1e-6 mJ)"))
    phi_D = max([abs(x[M.IPHI["D"]]) for x in r["minima"]] + [abs(n["ts"][M.IPHI["D"]]) for n in r["network"]])
    out.append(("largest |phi_D| at the unloaded stationary points (U_constraint does not act there)", phi_D < 1e-9,
                f"largest |phi_D| {phi_D:.1e} rad (limit 1e-9 rad)"))
    for c in r["path_saddles"]:
        out.append((f"saddle on the load path ({c['case'][0]}, {c['case'][1]}, load {c['bit']}) against the transition "
                    f"states of the network", c["index"] == 1 and c["distance"] < 1e-5,
                    f"index {c['index']} (must be 1), distance to {c['nearest_ts']} {c['distance']:.1e} (limit 1e-5; "
                    f"angles in rad, displacements in units of 10 mm)"))
    for tag, d in r["loaded"].items():
        if len(d["bars"]):
            out.append((f"{tag}: the path is stable while the force rises, index 1 while it falls",
                        d["index_rising"] == [0] and d["index_falling"] == [1],
                        f"indices rising {d['index_rising']}, falling {d['index_falling']}; "
                        f"other points (k, u*, F, index): {d['odd_points'][:4]}"))
    want = {0.3: ("110", "110"), 1.0: ("010", "110"), 2.2: ("010", "010")}
    for lam, got in r["lambda_orders"].items():
        out.append((f"C open, lambda = {lam}: final states of A then B and B then A", (got["AB"], got["BA"]) == want[lam],
                    f"{got['AB']}, {got['BA']} (commutative outside the two folds, not between them)"))
    sp = exp["scans"]
    for key, branches in r["lambda"].items():
        for name, c, folds in branches:
            if "down" in name:
                out.append((f"no fold on the branch {name}, contact {key}", len(folds) == 0,
                            f"folds at lambda {[round(float(f[-1]), 3) for f in folds]}; branch ends at "
                            f"lambda {c.y[-1, -1]:.3f} ({c.message})"))
                continue
            lam_f = [float(f[-1]) for f in folds]
            shape, bound, spec = (("110", "upper", sp["lambda_high"]) if name.startswith("110")
                                  else ("100", "lower", sp["lambda_low"]))
            label = f"lambda fold of the shape {shape}, contact {key}, against the {bound} bound of Section 2.6"
            if lam_f:
                out.append(compare(label, lam_f[0], spec["value"], spec["tol"], spec["basis"], spec["from"]))
            else:
                out.append((label, False, f"no fold on the branch (it ends at lambda {c.y[-1, -1]:.3f}: {c.message}); "
                                          f"printed bound {spec['value']}"))
    return out


# ---------------------------------------------------------------------------------------------
def summary(r):
    m = r["model"]
    U0 = m.p["U0"]
    out = dict(geometry=r["geometry"], seconds=round(r["seconds"], 1))
    out["minima"] = [dict(label=lab, E_mJ=m.E(x), U_star=m.E(x) / U0, u_star=m.u_star(x).tolist(),
                          lowest_eigenvalue=float(np.linalg.eigvalsh(m.hess(x))[0]), q=x.tolist())
                     for lab, x in zip(r["labels"], r["minima"])]
    out["minima_stats"] = r["minima_stats"]
    out["transition_states"] = [dict(pair=n["pair"], extra_search=n["extra"], ends=n["ends"], E_mJ=n["E_ts"],
                                     U_star=n["U_star_ts"],
                                     barrier_star={n["barrier_from"][0]: n["barrier_from"][1],
                                                   n["barrier_to"][0]: n["barrier_to"][1]},
                                     index=n["index"], lowest_eigenvalue=n["lowest_eigenvalue"],
                                     terms_star={k: v / U0 for k, v in m.terms(n["ts"]).items()},
                                     u_star=m.u_star(n["ts"]).tolist(), q=n["ts"].tolist())
                                for n in r["network"]]
    out["ts_search"] = [dict(pair=[r["labels"][rec["pair"][0]], r["labels"][rec["pair"][1]]], attempts=rec["attempts"])
                        for rec in r["ts_records"]]
    out["path_saddles"] = [dict(case=list(c["case"]), bit=c["bit"], start=c["start"], end=c["end"], index=c["index"],
                                nearest_ts=c["nearest_ts"], distance=c["distance"], barrier_star=c["barrier_star"])
                           for c in r["path_saddles"]]
    out["loaded"] = {tag: dict(F_max_N=d["F_max"], F_min_N=d["F_min"], start=d["start"], end=d["end"],
                               barrier_forward_at_zero_load=_at_zero(d["bars"], 1, U0),
                               barrier_backward_at_zero_load=_at_zero(d["bars"], 2, U0),
                               index_rising=d["index_rising"], index_falling=d["index_falling"])
                     for tag, d in r["loaded"].items()}
    uA, uB = r["map_axes"]
    out["lambda_orders"] = {str(k): v for k, v in r["lambda_orders"].items()}
    out["relaxed_maps"] = dict(u_star_A=uA.tolist(), u_star_B=uB.tolist(),
                               **{cname: dict(U_star=(d["E"] / U0).round(8).tolist(), masked=d["masked"],
                                              failed=d["failed"], seconds=d["seconds"])
                                  for cname, d in r["maps"].items()})
    out["lambda_folds"] = {key: [dict(branch=name, folds=[dict(lam=float(f[-1]), E_mJ=float(M.Model(**dict(
        paper.GEOMETRIES[r["geometry"]], contact_scales_with_k_bit=(key == "scaled"), k_bit_scale=float(f[-1]))).E(f[:M.N])),
        label=m.state_label(f[:M.N])) for f in folds]) for name, c, folds in branches]
        for key, branches in r["lambda"].items()}
    return out


def _at_zero(bars, col, U0):
    if len(bars) == 0:
        return None
    ok = np.isfinite(bars[:, col])
    if not ok.any() or not (bars[ok, 0].min() <= 0 <= bars[ok, 0].max()):
        return None
    return float(np.interp(0.0, bars[ok, 0], bars[ok, col]) / U0)


def plot(r, folder):
    import matplotlib.pyplot as plt
    m = r["model"]
    U0 = m.p["U0"]
    labs, minima = r["labels"], r["minima"]
    uA, uB = r["map_axes"]
    rp = r["paper_run"]
    col = {"A": "#2f6db0", "B": "#3f8f2f"}
    # relaxed maps with shapes, transition states, paths and routes
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.0))
    for ax, cname in zip(axs, ("open", "closed")):
        Em = r["maps"][cname]["E"]
        ref = m.E(minima[labs.index("000" if cname == "open" else "001")])
        Z = (Em - ref) / U0 * 1e3
        top = 1.0 if cname == "open" else 4.0
        lv = np.linspace(min(0.0, np.nanmin(Z)), top, 41)
        ax.add_patch(plt.Rectangle((uA[0], uB[0]), uA[-1] - uA[0], uB[-1] - uB[0], fc="none", ec="0.7",
                                   hatch="///", lw=0, zorder=0))
        cs = ax.contourf(uA, uB, Z, levels=lv, cmap="viridis", extend="max")
        ax.contour(uA, uB, Z, levels=lv[::4], colors="w", linewidths=0.3)
        fig.colorbar(cs, ax=ax, shrink=0.85, label="relaxed U* - U*(00), x 1e-3 (hatched: C does not stay "
                     + cname + ")")
        for n in r["network"]:
            if (n["pair"][0][2] == "1") != (cname == "closed") or n["pair"][0][2] != n["pair"][1][2]:
                continue
            for P in n["paths"]:
                us = np.array([m.u_star(p)[:2] for p in P])
                ax.plot(us[:, 0], us[:, 1], color="#c0392b", lw=1.6)
            t = m.u_star(n["ts"])
            ax.plot(t[0], t[1], "*", color="#c0392b", ms=13, mec="k", mew=0.6)
            ax.annotate(f"{n['barrier_from'][1] * 1e3:.2f} / {n['barrier_to'][1] * 1e3:.2f}", (t[0], t[1]),
                        xytext=(5, -11), textcoords="offset points", fontsize=7, color="#c0392b")
        for lab, x in zip(labs, minima):
            if (lab[2] == "1") == (cname == "closed"):
                us = m.u_star(x)
                ax.plot(us[0], us[1], "o", color="#f4b942", ms=10, mec="k")
                ax.annotate(lab[:2], (us[0], us[1]), xytext=(7, 5), textcoords="offset points", fontsize=10,
                            weight="bold")
        for order, ls in (("AB", "-"), ("BA", "--")):
            for ld in rp["cases"][(cname, order)]["loads"]:
                lp = ld["path"]
                us = np.array([m.u_star(q)[:2] for q in lp.q])
                ax.plot(us[:, 0], us[:, 1], ls, color=col[lp.bit], lw=1.1, alpha=0.9)
        ax.set_xlabel("u*_A"), ax.set_ylabel("u*_B")
        ax.set_xlim(uA[0], uA[-1]), ax.set_ylim(uB[0], uB[-1])
        ax.set_title(f"C {cname}: relaxed energy, stable shapes (o), transition states (*),\n"
                     f"paths from them (red), loading routes (A blue, B green; A then B solid)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(folder / "landscape.png", dpi=130)
    plt.close(fig)

    # energy along the minimum energy paths (the two descent paths from each transition state, joined)
    w = np.ones(M.N)
    for bit in M.BITS:
        w[M.IU[bit]] = w[M.IV[bit]] = 0.1
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    for n in r["network"]:
        if n["extra"]:
            continue
        a, b = n["pair"]
        ax = axs[2] if a[2] != b[2] else (axs[1] if a[2] == "1" else axs[0])
        P = np.vstack([n["paths"][1][::-1], n["paths"][0]])
        if n["ends"][1] != a:                  # orient the path from the first shape of the pair
            P = P[::-1]
        sarc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P * w, axis=0), axis=1))])
        E = np.array([m.E(x) for x in P]) / U0 * 1e3
        ax.plot(sarc / sarc[-1], E, lw=1.4, label=f"{a[:2]}{'' if a[2] == b[2] else (' C' + a[2])} -> "
                f"{b[:2]}{'' if a[2] == b[2] else (' C' + b[2])}")
    for ax, title in zip(axs, ("C open", "C closed", "C opens or closes")):
        ax.set_xlabel("arc length along the path (normalised)")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    axs[0].set_ylabel("U* (x 1e-3)")
    fig.tight_layout()
    fig.savefig(folder / "paths.png", dpi=130)
    plt.close(fig)

    # network diagram
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, cname in zip(axs, ("open", "closed")):
        pos = {}
        for lab, x in zip(labs, minima):
            if (lab[2] == "1") == (cname == "closed"):
                pos[lab] = (int(lab[0]), int(lab[1]))
                e = m.E(x) / U0 * 1e3
                ax.plot(*pos[lab], "o", ms=34, color="#f4b942", mec="k")
                ax.text(pos[lab][0], pos[lab][1], f"{lab[:2]}\n{e:.2f}", ha="center", va="center", fontsize=9)
        for n in r["network"]:
            a, b = n["pair"]
            if a in pos and b in pos and not n["extra"]:
                (x1, y1), (x2, y2) = pos[a], pos[b]
                ax.plot([x1, x2], [y1, y2], "-", color="#c0392b", lw=2, zorder=0)
                ax.text((x1 + x2) / 2, (y1 + y2) / 2,
                        f"TS {n['U_star_ts'] * 1e3:.2f}\n{a[:2]}->: {n['barrier_from'][1] * 1e3:.2f}\n"
                        f"{b[:2]}->: {n['barrier_to'][1] * 1e3:.2f}",
                        fontsize=7.5, ha="center", va="center", bbox=dict(fc="w", ec="#c0392b", lw=0.6))
        for lab in ("000", "100", "010", "110") if cname == "open" else ("001", "101", "011", "111"):
            if lab not in pos:
                ax.plot(int(lab[0]), int(lab[1]), "o", ms=34, mfc="none", mec="0.6", ls="none")
                ax.text(int(lab[0]), int(lab[1]), f"{lab[:2]}\nnone", ha="center", va="center", fontsize=9, color="0.5")
        ax.set_xlim(-0.5, 1.5), ax.set_ylim(-0.5, 1.5)
        ax.set_xlabel("bit A (0 open, 1 closed)"), ax.set_ylabel("bit B")
        ax.set_xticks([0, 1]), ax.set_yticks([0, 1])
        ax.set_title(f"C {cname}: stable shapes (U*, x 1e-3) and transition states\n(barrier out of each shape, x 1e-3)",
                     fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "network.png", dpi=130)
    plt.close(fig)

    # loaded landscape
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, cname in zip(axs, ("open", "closed")):
        for tag, d in r["loaded"].items():
            if not tag.startswith(f"C {cname}") or len(d["bars"]) == 0 or ("B->A, load 1" in tag and cname == "open"
                                                                            and False):
                continue
            if "A->B, load 2" in tag and cname == "open":
                continue        # the same as B->A, load 1
            b = d["bars"]
            lab = f"push {d['bit']} from {d['start'][:2]}: released in {d['end'][:2]}"
            line, = ax.plot(b[:, 0], b[:, 1] / U0 * 1e3, "-", lw=1.4, label=lab)
            ax.plot(b[:, 0], b[:, 2] / U0 * 1e3, "--", lw=1.2, color=line.get_color())
        ax.axvline(0, color="k", lw=0.6)
        ax.text(0.02, 0.97, "F < 0: pulling; the dashed curves end where the pushed-closed shape disappears",
                transform=ax.transAxes, fontsize=7, va="top")
        ax.set_xlabel("force on the pushed bit, F (N)")
        ax.set_ylabel("barrier (x 1e-3 of U0)")
        ax.set_title(f"C {cname}: barrier out of the start shape (solid) and back out of\n"
                     "the pushed-closed shape (dashed) under a constant force", fontsize=8.5)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-400 if cname == "closed" else -25, 120 if cname == "closed" else 20)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "loaded.png", dpi=130)
    plt.close(fig)

    # lambda
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    used = set()
    for name, c, folds in r["lambda"]["scaled"]:
        lam = c.y[:, -1]
        E = np.array([M.Model(**dict(paper.GEOMETRIES[r["geometry"]], k_bit_scale=float(l))).E(q)
                      for q, l in zip(c.y[:, :M.N], lam)]) / U0 * 1e3
        idx = np.array([classify(M.Model(**dict(paper.GEOMETRIES[r["geometry"]], k_bit_scale=float(l))).landscape(),
                                 q, tol=EIG_TOL).index for q, l in zip(c.y[:, :M.N], lam)])
        st = name.split()[0]
        for k in (0, 1):
            sel = np.where(idx == k, E, np.nan)
            lab = f"{st[:2]} (C open), {'stable shape' if k == 0 else 'transition state'}"
            ax.plot(lam, sel, "-" if k == 0 else "--", color="#2f6db0" if st == "110" else "#c0392b",
                    label=lab if lab not in used else None)
            used.add(lab)
        for f in folds:
            mm = M.Model(**dict(paper.GEOMETRIES[r["geometry"]], k_bit_scale=float(f[-1])))
            ax.plot(f[-1], mm.E(f[:M.N]) / U0 * 1e3, "kx", ms=9)
            ax.annotate(f"fold, lambda = {f[-1]:.3f}", (f[-1], mm.E(f[:M.N]) / U0 * 1e3), xytext=(6, -12),
                        textcoords="offset points", fontsize=8)
    for v in (0.53, 1.92):
        ax.axvline(v, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("lambda (k_bit scaled by lambda)")
    ax.set_ylabel("U* (x 1e-3)")
    ax.set_title("C open: the shapes 10 and 11 exist only on one side of a fold;\n"
                 "dotted: the paper's bounds 0.53 and 1.92", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "lambda.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    r = run(quick=args.quick)
    m = r["model"]
    print(f"stable shapes: {r['labels']}")
    for st in r["minima_stats"]:
        print(f"  seed {st['seed']}: {st['minima']} of {st['starts']} starts reached a minimum {st['by_label']}, "
              f"failed {st['failed']} {st['failures']}; {st['gradient']} gradients, {st['seconds']:.1f} s")
    for n in r["network"]:
        print(f"TS {n['pair'][0]}-{n['pair'][1]}: U* {n['U_star_ts'] * 1e3:.3f}e-3, barriers "
              f"{n['barrier_from'][0]}: {n['barrier_from'][1] * 1e3:.3f}e-3, {n['barrier_to'][0]}: {n['barrier_to'][1] * 1e3:.3f}e-3, "
              f"index {n['index']}, paths end in {n['ends']}")
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "landscape.json").write_text(json.dumps(paper._json(summary(r)), indent=1))
    if not args.no_plot:
        plot(r, HERE)
        print("saved landscape.png, network.png, paths.png, loaded.png, lambda.png")
    print(f"run time {r['seconds']:.0f} s")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)
