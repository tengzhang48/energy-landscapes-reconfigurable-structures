"""Map the energy landscape of the multi-compatible trusses of Ai et al. (2024).

    python examples/multicompatible_truss/run.py             # all stages, checks
    python examples/multicompatible_truss/run.py --plot      # also the figures
    python examples/multicompatible_truss/run.py --fresh     # recompute caches

Part 1 reproduces the paper's results with the paper's own geometries: the
prescribed poses, the minimum-energy paths against the published Fig. 4 and SI Fig. 6 profiles,
the additional stable states on the 3P6B paths, and the pulling actuation of
Eq. 3 under cable-length control against the shapes of Figs. 5 and 6.
Part 2 computes what the paper does not: a sample of minima of the axial-spring model,
transition states with barriers, verified downhill connections, and the states reached under
cable contraction.
"""
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import (BAND_SPRING, STIFFNESS, build, compatible_states,  # noqa: E402
                   dedupe, moving_plates, plate_reference_points, pose)

from reconfig import (bitss, classify, find_minimum, neb, refine_saddle,  # noqa: E402
                      resample)
from reconfig.checks import compare, difference

RESULTS = HERE / "results"
N_IMAGES = 22



def relax(L, x0, gtol=1e-6, restarts=3):
    """L-BFGS relaxation that accepts the optimizer floor (soft landscape)."""
    from scipy.optimize import minimize as _min

    def fun(x):
        E = L.E(x)
        if not np.isfinite(E):
            return np.inf, np.zeros_like(x)
        return E, L.grad(x)

    x = np.asarray(x0, float)
    for _ in range(restarts + 1):
        res = _min(fun, x, jac=True, method="L-BFGS-B",
                   options={"gtol": gtol, "ftol": 0.0, "maxiter": 10000})
        x = res.x
        if np.isfinite(L.E(x)) and np.linalg.norm(L.grad(x)) <= 3.0 * gtol:
            break
    return x

def counted(L):
    """Wrap a Landscape so gradient evaluations are counted."""
    n = [0]
    orig = L.gradient

    def grad(x):
        n[0] += 1
        return orig(x)
    L.gradient = grad
    return n


# --------------------------------------------------------------------------- #
# part 1
# --------------------------------------------------------------------------- #
def prescribed_states(t, g):
    """Relax the three prescribed poses to exact minima; energies and poses."""
    L = t.landscape()
    out = []
    for cfg in ["nodes_cfg1", "nodes_cfg2", "nodes_cfg3"]:
        x = relax(L, t.pack(g[cfg]))
        refs = plate_reference_points(g)
        out.append(dict(x=x, E=float(L.E(x)),
                        poses=[pose(t, x, pl, refs[name]) for name, pl in moving_plates(g)]))
    return out


def find_path(t, a, b, k_spring, detour=None, max_iter=6000):
    """NEB between two states, optionally through a detour configuration."""
    L = t.landscape()
    if detour is None:
        init = resample(np.vstack([a, (a + b) / 2, b]), N_IMAGES)
    else:
        init = resample(np.vstack([a, detour, b]), N_IMAGES)
    r = neb(L, init, k=k_spring, ftol=1e-5, max_iter=max_iter)
    return r


def refine_to_saddle(t, x0):
    L = t.landscape()
    s = refine_saddle(L, x0, gtol=1e-9, max_iter=60)
    return s, classify(L, s)


def path_minima(t, r):
    """Interior local minima of the band energy, relaxed to stable states."""
    L = t.landscape()
    E = r.energies
    out = []
    for i in range(1, len(E) - 1):
        if E[i] < E[i - 1] and E[i] <= E[i + 1]:
            x = relax(L, r.images[i], gtol=1e-10)
            point = classify(L, x)
            if point.kind != "minimum" or np.linalg.norm(L.grad(x)) > 1e-6:
                raise RuntimeError(f"Band dip at image {i} did not relax to a stationary minimum")
            out.append(dict(x=x, E=float(L.E(x)), image=i, band_energy=float(E[i])))
    return out


def sample_minima(t, g, n_starts, box, seed=0):
    """Random starts relaxed to minima, deduplicated and classified."""
    L = t.landscape()
    rng = np.random.default_rng(seed)
    X0 = t.nodes
    found = []
    for _ in range(n_starts):
        pert = X0 + box * (rng.random(X0.shape) - 0.5) * 2.0
        x = relax(L, t.pack(pert))
        if np.isfinite(L.E(x)):
            found.append(x)
    uniq = dedupe(found, tol=0.08)
    out = []
    for x in uniq:
        c = classify(L, x, tol=1e-6)
        if c.kind == "minimum":
            refs = plate_reference_points(g)
            out.append(dict(x=x, E=float(L.E(x)),
                            poses=[pose(t, x, pl, refs[name]) for name, pl in moving_plates(g)]))
    return sorted(out, key=lambda m: m["E"])


# --------------------------------------------------------------------------- #
# saddles
# --------------------------------------------------------------------------- #
def saddle_between(t, name, xa, xb):
    """Index-1 saddle between two minima: climbing image refined by Newton."""
    L = t.landscape()
    r = find_path(t, xa, xb, BAND_SPRING[name])
    s, ok = refine_saddle(L, r.saddle, gtol=1e-9, max_iter=1200)
    c = classify(L, s, tol=1e-6)
    return dict(x=s, E=float(L.E(s)), kind=c.kind, residual=float(np.max(np.abs(L.grad(s)))), band=r, refined=bool(ok))


def descent_both_ways(t, s):
    """Relax downhill from a saddle along its softest mode, both directions."""
    L = t.landscape()
    w, V = np.linalg.eigh(L.hess(s))
    v = V[:, 0]
    step = 5e-3
    ends = []
    for sign in (+1, -1):
        x = s + sign * step * v
        ends.append(relax(L, x, gtol=1e-11))
    return ends


# --------------------------------------------------------------------------- #
# cable
# --------------------------------------------------------------------------- #
def plate_point(t, u, joints, w):
    """Point of a plate, affinely interpolated with weights ``w``."""
    X = t.unpack(u)[joints]
    return w @ X


def cable_weights(t, joints, s):
    """Minimum-norm affine weights placing the cable point at ``s`` (cfg 1)."""
    M = t.nodes[joints]
    A = np.vstack([M.T, np.ones(4)])               # 3 x 4, constraint: w @ M = s, sum w = 1
    b = np.array([s[0], s[1], 1.0])
    w, *_ = np.linalg.lstsq(A, b, rcond=None)
    return w


def cable_length(t, joints, w, R, u):
    return float(np.linalg.norm(plate_point(t, u, joints, w) - R))


def design_cable(t, g, path, starts_R, starts_s):
    """Maximize |L(C1) - L(CN)| under monotone decrease along the path (Eq. 3)."""
    from scipy.optimize import minimize
    joints = moving_plates(g)[0][1]
    imgs = path.images
    # mounting bounds like Eq. 3 (lb < x < ub): the ground endpoint near the
    # ground plate, the moving endpoint near the moving plate
    ground = g["plates"]["ground"] if "ground" in g["plates"] else g["plates"]["A"]
    gn = t.nodes[ground]
    Rb = gn.min(0) - 1.0, gn.max(0) + 1.0
    mb = t.nodes[joints]
    sb = mb.min(0) - 0.5, mb.max(0) + 0.5
    bounds = [(Rb[0][0], Rb[1][0]), (Rb[0][1], Rb[1][1]),
              (sb[0][0], sb[1][0]), (sb[0][1], sb[1][1])]

    def Ls(v):
        R = v[:2]
        w = cable_weights(t, joints, v[2:])
        return np.array([cable_length(t, joints, w, R, u) for u in imgs])

    def negdrop(v):
        l = Ls(v)
        return -(l[0] - l[-1])

    cons = [dict(type="ineq",
                 fun=lambda v, k=k: -(Ls(v)[k + 1] - Ls(v)[k]) - 1e-4)
            for k in range(len(imgs) - 1)]
    best = None
    for R0 in starts_R:
        for s0 in starts_s:
            v0 = np.concatenate([R0, s0])
            r = minimize(negdrop, v0, method="SLSQP", bounds=bounds, constraints=cons,
                         options=dict(maxiter=200, ftol=1e-10))
            l = Ls(r.x)
            mono = float(np.max(np.diff(l)))       # > 0 would break monotonicity
            if mono < 0 and (best is None or -(r.fun) > best["drop"]):
                best = dict(v=r.x, drop=float(-r.fun), L=l, mono=mono)
    return best


def cable_landscape(t, joints, w, R, lam, kc):
    """Energy with a pulling cable: a unilateral spring that goes slack.

    The cable pulls the plate point (affine weights ``w``) towards ``R``; it
    stores energy only when stretched (``L > lam``) and goes slack otherwise,
    like a string. The cable force is ``kc (L - lam) >= 0``.
    """
    L0 = t.landscape()

    def energy(u):
        d = plate_point(t, u, joints, w) - R
        lc = np.linalg.norm(d)
        pen = 0.5 * kc * (lc - lam) ** 2 if lc > lam else 0.0
        return L0.E(u) + pen

    def gradient(u):
        d = plate_point(t, u, joints, w) - R
        lc = np.linalg.norm(d)
        g = np.asarray(L0.gradient(u))
        if lc > lam:
            pen = kc * (lc - lam)
            add = np.zeros_like(t.nodes)
            add[joints] = np.outer(w, pen * d / lc)
            g = g + add[t._free].reshape(-1)
        return g

    from reconfig import Landscape
    return Landscape(energy, gradient)


def cable_sweep(t, g, R, lam_end, x0, joints, w, n_steps=90, stop_at_rest=6):
    """Quasi-static cable contraction; returns (lam, force, x) triples.

    The cable rest length ``lam`` decreases in steps from its start value; at
    each step the structure relaxes under the unilateral cable. The force is
    ``kc (L(x*) - lam)`` and zero whenever the cable is slack, so each
    interval of zero force is a stable state the structure rests at.
    """
    kc = 200.0 * STIFFNESS[g["name"]]["k_bar"]
    lam0 = cable_length(t, joints, w, R, x0)
    out = []
    rests = 0
    in_rest = False
    for lam in np.linspace(lam0, lam_end, n_steps):
        Lc = cable_landscape(t, joints, w, R, lam, kc)
        x = relax(Lc, x0, gtol=1e-7)
        lc = cable_length(t, joints, w, R, x)
        F = kc * max(0.0, lc - lam)
        out.append((float(lam), float(F), x))
        if F <= 1e-9:
            if not in_rest:
                rests += 1
                in_rest = True
                if rests >= stop_at_rest:
                    break
        else:
            in_rest = False
        x0 = x
    return out




def analyze_zero_states(t, g, minima, threshold=1e-7):
    """Distinctness, compatibility and flip relations of the zero-energy states."""
    zero = [m for m in minima if m["E"] < threshold]
    X = np.array([m["x"] for m in zero])
    n = len(zero)
    dmin = np.inf
    for i in range(n):
        for j in range(i + 1, n):
            dmin = min(dmin, float(np.linalg.norm(X[i] - X[j])))
    strain = 0.0
    for m in zero:
        strain = max(strain, float(np.max(np.abs(t.lengths(t.unpack(m["x"]))[:len(g["bars"])]
                                                - np.array([b["l0"] for b in g["bars"]])))))
    orientation = {"preserved": 0, "diagonal_fold": 0, "reflected": 0}
    for m in minima:
        coords = t.unpack(m["x"])
        reversed_triangles = []
        for _, joints in moving_plates(g):
            a, b, c, d = joints
            dets = []
            for nodes in (t.nodes, coords):
                dets.append([np.linalg.det([nodes[b]-nodes[a], nodes[c]-nodes[a]]),
                             np.linalg.det([nodes[c]-nodes[a], nodes[d]-nodes[a]])])
            reversed_triangles.append(int(np.sum(np.multiply(*dets) < 0)))
        kind = ("diagonal_fold" if 1 in reversed_triangles else
                "reflected" if 2 in reversed_triangles else "preserved")
        m["orientation"] = kind
        if m["E"] < threshold:
            orientation[kind] += 1
    # pose-related states: same reference-point positions of all moving plates,
    # rotations of opposite sign (a plate flip or a mirrored assembly)
    pairs = 0
    partnered = set()
    for i in range(n):
        for j in range(i + 1, n):
            pi = [np.asarray(p) for p in zero[i]["poses"]]
            pj = [np.asarray(p) for p in zero[j]["poses"]]
            if all(np.linalg.norm(pi[k][:2] - pj[k][:2]) < 0.15 for k in range(len(pi))):
                if all(abs(pi[k][2] + pj[k][2]) < 1.0 for k in range(len(pi))):
                    pairs += 1
                    partnered.update((i, j))
    return dict(count=n, orientation=orientation, min_pairwise_distance=dmin, max_bar_strain=strain,
                flip_pairs=pairs, with_partner=len(partnered),
                without_partner=n - len(partnered))

def release_basin(t, minima, x):
    """Minimum reached when the cable is released at configuration ``x``."""
    L = t.landscape()
    xr = relax(L, x)
    d = [float(np.linalg.norm(xr - m["x"])) for m in minima]
    return int(np.argmin(d)), float(L.E(xr))


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run(fresh=False, k_bar=None, k_plate=None, n_starts=None):
    RESULTS.mkdir(exist_ok=True)
    r = {"notes": []}
    default_sampling = k_bar is None and k_plate is None and n_starts is None
    t2, g2 = build("p2p4b", k_bar=k_bar, k_plate=k_plate)
    t3, g3 = build("p3p6b", k_bar=k_bar, k_plate=k_plate)
    n2 = 200 if n_starts is None else n_starts
    n3 = 300 if n_starts is None else max(300, n_starts)

    # -- poses and multi-compatibility ---------------------------------- #
    r["states_2P4B"] = prescribed_states(t2, g2)
    r["states_3P6B"] = prescribed_states(t3, g3)

    cache = RESULTS / "compatible.json"
    if fresh or not cache.exists():
        r["compatible_2P4B"] = compatible_states(t2, g2)
        cache.write_text(json.dumps(r["compatible_2P4B"]))
    else:
        r["compatible_2P4B"] = json.loads(cache.read_text())

    # -- paths ----------------------------------------------------------- #
    paths = {}
    for name, t, g, states in [("2P4B", t2, g2, r["states_2P4B"]),
                               ("3P6B", t3, g3, r["states_3P6B"])]:
        for i, j in [(0, 1), (1, 2)]:
            r0 = find_path(t, states[i]["x"], states[j]["x"], BAND_SPRING[name])
            paths[(name, f"{i+1}-{j+1}")] = r0
    r["paths"] = paths
    r["barriers"] = {f"{k[0]} {k[1]}": float(v.energies.max()-v.energies[0]) for k, v in paths.items()}

    # additional minima on the 3P6B paths (Fig. 4c)
    r["path_minima_3P6B"] = {p: path_minima(t3, paths[("3P6B", p)]) for p in ["1-2", "2-3"]}
    r["path_minima_2P4B"] = {p: path_minima(t2, paths[("2P4B", p)]) for p in ["1-2", "2-3"]}

    # -- all stable states ----------------------------------------------- #
    cache = RESULTS / "minima.npz"
    if fresh or not default_sampling or not cache.exists() or not (RESULTS / "minima_meta.json").exists():
        mins = {"2P4B": sample_minima(t2, g2, n2, 2.0, seed=1),
                "3P6B": sample_minima(t3, g3, n3, 2.0, seed=1)}
        if default_sampling:
            np.savez(cache, **{k: np.array([m["x"] for m in v]) for k, v in mins.items()})
            cache2 = RESULTS / "minima_meta.json"
            cache2.write_text(json.dumps(
                {k: [dict(E=m["E"], poses=m["poses"]) for m in v] for k, v in mins.items()}))
    else:
        xs = np.load(cache)
        meta = json.loads((RESULTS / "minima_meta.json").read_text())
        mins = {}
        for k in ["2P4B", "3P6B"]:
            mins[k] = [dict(x=row, E=m["E"], poses=m["poses"])
                       for row, m in zip(xs[k], meta[k])]
    for key, states in [("2P4B", r["states_2P4B"]), ("3P6B", r["states_3P6B"])]:
        have = [m["x"] for m in mins[key]]
        for s in states:
            if not any(np.linalg.norm(s["x"] - h) < 0.08 for h in have):
                mins[key].append(dict(x=s["x"], E=s["E"], poses=s["poses"]))
        mins[key] = sorted(mins[key], key=lambda m: m["E"])
    r["minima_2P4B"], r["minima_3P6B"] = mins["2P4B"], mins["3P6B"]

    r["zero_states_3P6B"] = analyze_zero_states(t3, g3, r["minima_3P6B"], threshold=1e-7)
    r["zero_states_2P4B"] = analyze_zero_states(t2, g2, r["minima_2P4B"], threshold=1e-7)

    # -- saddles between the designed states and their neighbours -------- #
    saddles = {}
    for name, t, g, states, pmins in [("2P4B", t2, g2, r["states_2P4B"], r["path_minima_2P4B"]),
                                      ("3P6B", t3, g3, r["states_3P6B"], r["path_minima_3P6B"])]:
        pairs = [("C1-C2", "designed", states[0], states[1]),
                 ("C2-C3", "designed", states[1], states[2])]
        extra = []
        for m in pmins.get("1-2", []):
            extra.append(("C1-A1", "extra", states[0], m))
            extra.append(("A1-C2", "extra", m, states[1]))
        for m in pmins.get("2-3", []):
            extra.append(("C2-A2", "extra", states[1], m))
            extra.append(("A2-C3", "extra", m, states[2]))
        known = {f"C{i+1}": st["x"] for i, st in enumerate(states)}
        for tr, tag in [("1-2", "A1"), ("2-3", "A2")]:
            if pmins[tr]:
                known[tag] = pmins[tr][0]["x"]
        for label, kind, a, b in pairs + extra:
            if np.linalg.norm(a["x"] - b["x"]) < 1e-6:
                continue
            s = saddle_between(t, name, a["x"], b["x"])
            ends = descent_both_ways(t, s["x"])
            matches = []
            errors = []
            for endpoint in ends:
                match = min(known, key=lambda tag: np.linalg.norm(endpoint-known[tag]))
                error = float(np.linalg.norm(endpoint-known[match]))
                matches.append(match if error < 0.08 else None)
                errors.append(error)
            verified = (s["refined"] and s["kind"] == "index-1 saddle" and
                        None not in matches and matches[0] != matches[1] and
                        all(classify(t.landscape(), end).kind == "minimum" for end in ends))
            saddles[f"{name} {label}"] = dict(refined=s["refined"], destinations=matches,
                endpoint_errors_m=errors, residual=s["residual"], verified=bool(verified),
                E=s["E"], kind=s["kind"], x=s["x"],
                ends_E=[float(t.landscape().E(e)) for e in ends])
    r["saddles"] = saddles

    # -- cable design and quasi-static actuation ------------------------- #
    cables = {}
    for name, t, g, states in [("2P4B", t2, g2, r["states_2P4B"]),
                               ("3P6B", t3, g3, r["states_3P6B"])]:
        for i, j in [(0, 1), (1, 2)]:
            path = paths[(name, f"{i+1}-{j+1}")]
            (plate_name, joints) = moving_plates(g)[0]
            rng = np.random.default_rng(7 + i)
            starts_R = [rng.uniform(-2, 4, 2), rng.uniform(-2, 4, 2), np.array([5.0, 3.0])]
            m0 = t.nodes[joints].mean(0)
            starts_s = [m0 + d for d in [np.array([0.5, 0.5]), np.array([-0.5, 0.3]),
                                         np.array([0.2, -0.5])]]
            best = design_cable(t, g, path, starts_R, starts_s)
            cables[f"{name} {i+1}-{j+1}"] = best
    r["cables"] = cables

    sweeps = {}
    for key, best in cables.items():
        name, tr = key.split()
        t, g = (t2, g2) if name == "2P4B" else (t3, g3)
        states = r[f"states_{name}"]
        i, j = (int(c) for c in tr.split("-"))
        (plate_name, joints) = moving_plates(g)[0]
        w = cable_weights(t, joints, best["v"][2:])
        lam_end = 0.5 * cable_length(t, joints, w, best["v"][:2], states[j - 1]["x"])
        sweep = cable_sweep(t, g, best["v"][:2], lam_end, states[i - 1]["x"], joints, w,
                            n_steps=300, stop_at_rest=3)
        refs = plate_reference_points(g)
        rests = []
        prev = False
        for lam, F, x in sweep:
            if F <= 1e-9 and not prev:
                rests.append(dict(lam=lam, E=float(t.landscape().E(x)),
                                  pose=pose(t, x, joints, refs[plate_name]),
                                  target_distance_m=float(np.linalg.norm(x-states[j-1]["x"])),
                                  start_distance_m=float(np.linalg.norm(x-states[i-1]["x"]))))
            prev = F <= 1e-9
        sweeps[key] = dict(sweep=[(l, F) for l, F, _ in sweep], w=w.tolist(),
                           R=best["v"][:2].tolist(), rests=rests,
                           target_pose=pose(t, states[j - 1]["x"], joints, refs[plate_name]))
    r["sweeps"] = sweeps

    # Test whether the proposed ground-to-C joint cable can shorten toward C2.
    joints = moving_plates(g3)[1][1]
    w_int = np.eye(4)[2]
    anchor = t3.nodes[sorted(g3["fixed"])[0]]
    lengths = [cable_length(t3, joints, w_int, anchor, st["x"]) for st in r["states_3P6B"][:2]]
    r["intuitive"] = dict(initial_length_m=lengths[0], target_length_m=lengths[1])

    # release test along the designed cable (3P6B 1-2)
    best = cables["3P6B 1-2"]
    joints3 = moving_plates(g3)[0][1]
    w3 = cable_weights(t3, joints3, best["v"][2:])
    rel = []
    x0 = r["states_3P6B"][0]["x"]
    sw = sweeps["3P6B 1-2"]["sweep"]
    rel_x = []
    for lam, F in sw:
        Lc = cable_landscape(t3, joints3, w3, np.array(sweeps["3P6B 1-2"]["R"]), lam,
                             200.0 * STIFFNESS["3P6B"]["k_bar"])
        x0 = relax(Lc, x0, gtol=1e-7)
        rel_x.append(x0)
    for x in rel_x[:: max(1, len(rel_x) // 8)]:
        idx, E = release_basin(t3, r["minima_3P6B"], x)
        rel.append(dict(basin=idx, E=E))
    r["release_3P6B"] = rel

    # -- methods side by side (3P6B, transition 1-2) --------------------- #
    L3 = t3.landscape()
    meth = []

    def measure(fn):
        """Run fn with gradient evaluations of this truss counted once."""
        orig = getattr(t3, "_grad_orig", None)
        if orig is None:
            orig = t3.gradient
            t3._grad_orig = orig
        c = [0]

        def counted_grad(u):
            c[0] += 1
            return orig(u)
        t3.gradient = counted_grad
        t0 = time.time()
        try:
            res = fn()
        finally:
            t3.gradient = orig
        return c[0], time.time() - t0, res

    x1m, x2m = r["states_3P6B"][0]["x"], r["states_3P6B"][1]["x"]
    for tag, det in [("linear", None), ("up", t3.pack(np.asarray(g3["nodes_cfg1"]) + [0, 2.5])),
                     ("down", t3.pack(np.asarray(g3["nodes_cfg1"]) - [0, 2.5]))]:
        def band_run(det=det):
            return find_path(t3, x1m, x2m, BAND_SPRING["3P6B"], detour=det)
        n, wall, rr = measure(band_run)
        meth.append(dict(method="band", init=tag, grads=n, wall=wall,
                         converged=bool(rr.converged), barrier=float(rr.energies.max())))
    for f in (0.5, 0.3, 0.15):
        def bitss_run(f=f):
            Lm = t3.landscape()
            b = bitss(Lm, x1m, x2m, f=f)
            s, ok = refine_saddle(Lm, b.saddle, gtol=1e-9, max_iter=60)
            return classify(Lm, s, tol=1e-6), float(Lm.E(s)), ok
        try:
            n, wall, (cl, E, ok) = measure(bitss_run)
            meth.append(dict(method="bitss", init=f"f={f}", grads=n, wall=wall,
                             converged=bool(ok and cl.kind == "index-1 saddle"),
                             barrier=E, result=cl.kind))
        except Exception as exc:                                # noqa: BLE001
            meth.append(dict(method="bitss", init=f"f={f}", grads=None,
                             wall=None, converged=False,
                             barrier=None, note=str(exc)[:60]))

    def cable_run():
        best = cables["3P6B 1-2"]
        joints3 = moving_plates(g3)[0][1]
        w3b = cable_weights(t3, joints3, best["v"][2:])
        sweep_c = cable_sweep(t3, g3, best["v"][:2],
                              cable_length(t3, joints3, w3b, best["v"][:2], r["states_3P6B"][1]["x"]),
                              r["states_3P6B"][0]["x"], joints3, w3b)
        return [t3.landscape().E(x) for _, _, x in sweep_c], sweep_c[-1][1]
    n, wall, (Es, Fend) = measure(cable_run)
    meth.append(dict(method="cable", init="quasi-static sweep", grads=n, wall=wall,
                     converged=bool(Fend <= 1e-3), barrier=float(max(Es))))
    r["methods"] = meth

    return r, (t2, g2), (t3, g3)


# --------------------------------------------------------------------------- #
# check
# --------------------------------------------------------------------------- #
def check(r, paper=True):
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []

    def g(key):
        return r[key]

    for name, states in [("2P4B", r["states_2P4B"]), ("3P6B", r["states_3P6B"])]:
        for i, s in enumerate(states):
            out.append(compare(f"{name} config {i+1} energy is zero (multi-compatibility)",
                               s["E"], 0.0, exp[f"p{name.lower()}_e{i+1}"]["tol"],
                               exp[f"p{name.lower()}_e{i+1}"]["basis"],
                               exp[f"p{name.lower()}_e{i+1}"]["source"], unit="J", percent=False))
    cs = np.asarray(r["compatible_2P4B"])
    out.append(compare("2P4B compatible poses found by the pose search", len(cs), 3.0, 0.5,
                       "count, pose grid of 3600 starts; the design prescribes three",
                       "SI Table 1; Eq. 1-2", percent=False))
    out.append(compare("2P4B compatible pose 2 matches the prescription",
                       cs[1][0], 2.0, exp["pose_x"]["tol"], exp["pose_x"]["basis"],
                       exp["pose_x"]["source"], unit="m", percent=False))

    if paper:
        for structure in ("2P4B", "3P6B"):
            for transition in ("1-2", "2-3"):
                key = f"{structure} {transition}"
                entry = exp[f"barrier_{structure.lower()}_{transition.replace('-', '')}"]
                out.append(compare(f"{key} barrier above start (numerical agreement)", r["barriers"][key],
                                   entry["value"], entry["tol"], entry["basis"], entry["source"],
                                   unit="J", relative=True))

    for p in ["1-2", "2-3"]:
        n_extra = len(r["path_minima_3P6B"][p])
        out.append(compare(f"3P6B path {p} additional stable states on the path", n_extra, 1.0, 0.5,
                           "count of interior minima of the band energy, relaxed and classified",
                           "Fig. 4c reports one per path", percent=False))

    for key, sw in r["sweeps"].items():
        reached = min(q["target_distance_m"] for q in sw["rests"])
        out.append(difference(f"{key}: closest force-free rest to prescribed target", reached, 0.0,
                              "full free-node distance with our mount and pulling schedule",
                              "prototype force and shape in Figs. 5–6", unit="m"))
    length_change = r["intuitive"]["target_length_m"] - r["intuitive"]["initial_length_m"]
    out.append((f"Ground-to-C joint control: C2 minus C1 cable length {length_change:+.4f} m",
                "A positive change requires lengthening. This control provides no trapping evidence."))

    for key, best in r["cables"].items():
        out.append(compare(f"{key}: cable length decreases monotonically along the path "
                           f"(max increase {best['mono']:.2e} m)", float(best["mono"] < 0), 1.0, 0.5,
                           "criterion of Eq. 3", "main text Eq. 3", percent=False))

    n3 = len(r["minima_3P6B"])
    e = exp["minima_3p6b"]
    out.append(compare("3P6B stable states found by sampling (regression count)",
                       n3, e["value"], e["tol"], e["basis"], e["source"], percent=False))
    n2 = len(r["minima_2P4B"])
    e = exp["minima_2p4b"]
    out.append(compare("2P4B stable states found by sampling (regression count)",
                       n2, e["value"], e["tol"], e["basis"], e["source"], percent=False))

    for name, key in [("3P6B", "zero_states_3P6B"), ("2P4B", "zero_states_2P4B")]:
        z = r[key]
        out.append((f"{name}: {z['count']} zero-energy states are pairwise distinct "
                    f"(smallest coordinate distance {z['min_pairwise_distance']:.3f} m > "
                    f"0.08 m deduplication tolerance)",
                    bool(z["min_pairwise_distance"] > 0.08),
                    f"largest elastic-bar strain {z['max_bar_strain']:.1e} m"))
        out.append(compare(f"{name} zero-energy states are compatible (largest bar strain)",
                           z["max_bar_strain"], 0.0, 2e-4,
                           "residual of the relaxation (energies below 1e-7 J over bars of "
                           "0.1-1 N/m), not exact zeros",
                           "Eq. 1-2", unit="m", percent=False))
    for key, s in r["saddles"].items():
        description = f"released endpoints {s['destinations']}, verified={s['verified']}"
        if key.startswith("2P4B") and paper:
            intended = set(key.split()[1].split("-"))
            out.append((key, s["verified"] and set(s["destinations"]) == intended, description))
        else:
            out.append((key, description))
    return out


def _arg(name, default=None, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


if __name__ == "__main__":
    fresh = "--fresh" in sys.argv
    k_bar = _arg("--bar-k")
    k_plate = _arg("--plate-k")
    n_starts = _arg("--seeds", cast=int)
    t0 = time.time()
    r, (t2, g2), (t3, g3) = run(fresh, k_bar=k_bar, k_plate=k_plate, n_starts=n_starts)
    paper = k_bar is None and k_plate is None
    print(f"run finished in {time.time() - t0:.0f} s")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / ("summary.json" if paper and n_starts is None else "summary_variant.json"), "w") as f:
        json.dump({"barriers": r["barriers"],
                   "minima_E": {k: [m["E"] for m in v] for k, v in
                                [("2P4B", r["minima_2P4B"]), ("3P6B", r["minima_3P6B"])]},
                   "three_plate_dips": {tag: [{k:v for k,v in m.items() if k != "x"} for m in minima]
                                        for tag,minima in r["path_minima_3P6B"].items()},
                   "band_status": {f"{n} {tr}": dict(converged=v.converged, iterations=v.iterations, max_force=float(v.max_force)) for (n,tr),v in r["paths"].items()},
                   "zero_state_orientation": {n:r[f"zero_states_{n}"]["orientation"] for n in ("2P4B","3P6B")},
                   "intuitive_joint_lengths": r["intuitive"],
                   "rests": {k:v["rests"] for k,v in r["sweeps"].items()},
                   "saddles": {k: {a:b for a,b in v.items() if a != "x"}
                               for k, v in r["saddles"].items()},
                   "methods": r["methods"]}, f, indent=1)
    results = check(r, paper=paper)
    for item in results:
        if len(item) == 3:
            name, ok, detail = item
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        else:
            name, detail = item
            print(f"[----] {name}: {detail}")
    if "--plot" in sys.argv:
        from figures import make_figures
        make_figures(r, t2, g2, t3, g3, output=HERE if paper and n_starts is None else RESULTS / "variant_figures")
    sys.exit(0 if all(it[1] for it in results if len(it) == 3) else 1)
