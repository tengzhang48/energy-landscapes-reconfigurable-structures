"""Candidate "plates pass through each other": outlines of the four joints, overlap areas.

A plate's outline is the convex hull of its four joints (in node order 0-1-2-3 the
quadrilateral is self-intersecting; the simple outline is 0-2-1-3).
"""
import json

from scipy.integrate import solve_ivp
from scipy.spatial import ConvexHull

from common import *

t, g = build("p3p6b")
L = t.landscape()
s = np.load(OUT / "states.npz")
uv, A1, iv = s["frame"], s["A1"], int(s["iv"])
z = np.load(OUT / "authors_frames_global.npz")
PAIRS = [("A", "B"), ("A", "C"), ("B", "C")]
BARS = [tuple(b["nodes"]) for b in g["bars"]]
owner = {j: p for p, ids in PLATES.items() for j in ids}


def outline(X, plate, with_P=None):
    pts = X[PLATES[plate]]
    if with_P is not None and plate in with_P:
        pts = np.vstack([pts, with_P[plate]])
    return pts[ConvexHull(pts).vertices]            # counter-clockwise


def clip(subject, clipper):
    """Intersection of two convex counter-clockwise polygons (Sutherland-Hodgman)."""
    out = list(subject)
    for k in range(len(clipper)):
        a, b = clipper[k], clipper[(k + 1) % len(clipper)]
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        inp, out = out, []
        for i in range(len(inp)):
            p, q = inp[i - 1], inp[i]
            sp, sq = side(p), side(q)
            if (sp >= 0) != (sq >= 0):
                out.append(p + (q - p) * sp / (sp - sq))
            if sq >= 0:
                out.append(q)
        if not out:
            return np.zeros((0, 2))
    return np.array(out)


def area(P):
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def overlaps(X, with_P=None):
    O = {p: outline(X, p, with_P) for p in PLATES}
    return {a + b: area(clip(O[a], O[b])) for a, b in PAIRS}


def inside_length(p, q, poly):
    """Length of segment pq inside a convex counter-clockwise polygon (Cyrus-Beck)."""
    t0, t1 = 0.0, 1.0
    d = q - p
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]
        e = b - a
        n = np.array([-e[1], e[0]])                  # inward normal
        num, den = n @ (p - a), n @ d
        if abs(den) < 1e-14:
            if num < -1e-12:
                return 0.0
            continue
        s_ = -num / den
        if den > 0:
            t0 = max(t0, s_)
        else:
            t1 = min(t1, s_)
    return float(max(0.0, t1 - t0) * np.linalg.norm(d))


def bar_crossings(X):
    O = {p: outline(X, p) for p in PLATES}
    other, own = {}, {}
    for k, (i, j) in enumerate(BARS):
        for p in PLATES:
            ell = inside_length(X[i], X[j], O[p])
            if ell > 1e-3:
                (own if p in (owner[i], owner[j]) else other)[f"bar{k + 1}-plate{p}"] = round(ell, 3)
    return dict(over_a_plate_it_is_not_pinned_to=other, over_its_own_plate=own)


def joints(u):
    return t.unpack(u)


if __name__ == "__main__":
    out = {}
    refs0 = g["reference"]

    def with_P(u):
        """Position of the reference point P carried rigidly by plates B and C."""
        out_ = {}
        for p in ("B", "C"):
            x, y, th = pose(t, u, PLATES[p], refs0[p])
            out_[p] = np.array([x, y])
        return out_

    named = {"C1": t.pack(g["nodes_cfg1"]), "C2": t.pack(g["nodes_cfg2"]), "C3": t.pack(g["nodes_cfg3"]),
             "paper_valley_frame": uv, "A1": A1}
    out["configs"] = {k: dict(plate_overlap_m2=overlaps(joints(u)),
                              plate_overlap_with_P_m2=overlaps(joints(u), with_P(u)),
                              bars=bar_crossings(joints(u))) for k, u in named.items()}
    out["plate_area_m2"] = {p: area(outline(t.nodes, p)) for p in PLATES}

    # steepest descent (dx/dt = -grad E) from the paper's frame
    sol = solve_ivp(lambda _, x: -L.grad(x), (0, 2e4), uv, method="BDF", rtol=1e-9, atol=1e-11,
                    jac=lambda _, x: -L.hess(x))
    path = sol.y.T
    # resample to even arc length for reporting
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    sarc = np.r_[0, np.cumsum(seg)]
    ss = np.linspace(0, sarc[-1], 401)
    path = np.array([[np.interp(v, sarc, path[:, j]) for j in range(16)] for v in ss])
    A = np.array([list(overlaps(joints(x)).values()) for x in path])
    AP = np.array([list(overlaps(joints(x), with_P(x)).values()) for x in path])
    Ebar = np.array([L.E(x) for x in path])
    crossing_sets = [set(bar_crossings(joints(x))["over_a_plate_it_is_not_pinned_to"]) for x in path]
    out["descent"] = dict(
        end_dist_to_A1_m=float(np.linalg.norm(path[-1] - A1)), arc_length_m=float(sarc[-1]),
        energy_monotone=bool(np.all(np.diff(Ebar) <= 1e-12)),
        max_overlap_m2=dict(zip(["AB", "AC", "BC"], A.max(0).tolist())),
        start_overlap_m2=dict(zip(["AB", "AC", "BC"], A[0].tolist())),
        end_overlap_m2=dict(zip(["AB", "AC", "BC"], A[-1].tolist())),
        max_overlap_with_P_m2=dict(zip(["AB", "AC", "BC"], AP.max(0).tolist())),
        new_bar_crossings=sorted(set().union(*crossing_sets) - crossing_sets[0]),
        bar_crossings_at_start=sorted(crossing_sets[0]))
    np.save(OUT / "descent_path.npy", path)

    for name in ("1-2", "2-3"):
        F = z[name.replace("-", "_")]
        A = np.array([list(overlaps(f).values()) for f in F])
        out[f"authors_path_{name}"] = dict(
            max_overlap_m2=dict(zip(["AB", "AC", "BC"], A.max(0).tolist())),
            frames_with_overlap={k: int((A[:, i] > 1e-4).sum()) for i, k in enumerate(["AB", "AC", "BC"])},
            frames=len(F))
    json.dump(out, open(OUT / "overlap.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
