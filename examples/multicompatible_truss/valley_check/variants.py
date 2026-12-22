"""Candidates (a)-(c) and the non-overlap penalty test, all started at the paper's valley frame."""
import json

from common import *
from reconfig.models.pin_truss import PinTruss

t, g = build("p3p6b")
L = t.landscape()
s = np.load(OUT / "states.npz")
uv, A1 = s["frame"], s["A1"]
Xf, XA1 = t.unpack(uv), t.unpack(A1)
MOV = list(range(4, 12))
l0 = np.array([b["l0"] for b in g["bars"]])
BARS = np.array([b["nodes"] for b in g["bars"]])
out = {}


def dist(X, Y):
    """Norm over the x, y of joints 4-11 (the records' norm)."""
    return float(np.linalg.norm(X[MOV] - Y[MOV]))


def report(label, E, grad, x0, joints_of, hess=None, extra=None):
    x = relax(E, grad, x0, gtol=1e-10)
    X = joints_of(x)
    r = dict(E_frame_J=float(E(x0)), grad_frame=float(np.linalg.norm(grad(x0))),
             relaxed_E_J=float(E(x)), relaxed_grad=float(np.linalg.norm(grad(x))),
             moved_from_frame_m=dist(X, Xf), relaxed_to_A1_m=dist(X, XA1), **(extra or {}))
    out[label] = r
    print(label, json.dumps(r))
    return x


# ---- (c) and stiffness: four-joint plates with other braces ------------- #
def truss_variant(extra_nodes, plate_pairs, k_plate=40.0, nodes=None):
    nodes = t.nodes if nodes is None else nodes
    bars = [tuple(b) for b in BARS] + [p for p, _ in plate_pairs]
    k = [0.1] * 6 + [k_plate] * len(plate_pairs)
    L0 = list(l0) + [float(np.linalg.norm(nodes[i] - nodes[j])) for (i, j), _ in plate_pairs]
    return PinTruss(nodes, np.array(bars), np.array(k), np.array(L0), (0, 1, 2, 3))


def quad_pairs(diagonals):
    pairs = []
    for p in ("B", "C"):
        q = PLATES[p]
        for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)] + diagonals:
            pairs.append(((q[a], q[b]), p))
    return pairs


for label, diag, kp in [("base_diagonal02", [(0, 2)], 40.0), ("c_other_diagonal13", [(1, 3)], 40.0),
                        ("c_both_diagonals", [(0, 2), (1, 3)], 40.0), ("plate_k10", [(0, 2)], 10.0),
                        ("plate_k1000", [(0, 2)], 1000.0)]:
    v = truss_variant(0, quad_pairs(diag), kp)
    report(label, v.energy, v.gradient, uv, v.unpack)

# ---- (b) five-node plates with the reference point P, fully connected ---- #
nodes5 = np.vstack([t.nodes, g["reference"]["B"], g["reference"]["C"]])
q5 = {"B": PLATES["B"] + [12], "C": PLATES["C"] + [13]}
pairs5 = [((q[a], q[b]), p) for p, q in q5.items() for a in range(5) for b in range(a + 1, 5)]
v = truss_variant(2, pairs5, 40.0, nodes=nodes5)
start = np.vstack([Xf, [0, 0], [0, 0]])
for p, i in (("B", 12), ("C", 13)):
    x, y, _ = pose(t, uv, PLATES[p], g["reference"][p])
    start[i] = (x, y)
report("b_five_node_plates", v.energy, v.gradient, v.pack(start), lambda x: v.unpack(x)[:12])


# ---- (a) rigid plates: six pose unknowns, six bars ----------------------- #
def rigid_joints(p):
    X = t.nodes.copy()
    for k, name in enumerate(("B", "C")):
        x, y, th = p[3 * k:3 * k + 3]
        c, sn = np.cos(th), np.sin(th)
        local = t.nodes[PLATES[name]] - g["reference"][name]
        X[PLATES[name]] = local @ np.array([[c, sn], [-sn, c]]) + [x, y]
    return X


def rigid_E(p):
    X = rigid_joints(p)
    l = np.linalg.norm(X[BARS[:, 1]] - X[BARS[:, 0]], axis=1)
    return float(0.05 * np.sum((l - l0) ** 2))


def rigid_grad(p):
    X = rigid_joints(p)
    d = X[BARS[:, 1]] - X[BARS[:, 0]]
    l = np.linalg.norm(d, axis=1)
    f = (0.1 * (l - l0) / l)[:, None] * d
    G = np.zeros_like(X)
    np.add.at(G, BARS[:, 1], f)
    np.add.at(G, BARS[:, 0], -f)
    out_ = []
    for k, name in enumerate(("B", "C")):
        ids = PLATES[name]
        arm = X[ids] - p[3 * k:3 * k + 2]
        out_ += [G[ids, 0].sum(), G[ids, 1].sum(), np.sum(arm[:, 0] * G[ids, 1] - arm[:, 1] * G[ids, 0])]
    return np.array(out_)


p0 = []
for name in ("B", "C"):
    x, y, th = pose(t, uv, PLATES[name], g["reference"][name])
    p0 += [x, y, np.radians(th)]
p0 = np.array(p0)
fit_error = dist(rigid_joints(p0), Xf)
report("a_rigid_plates", rigid_E, rigid_grad, p0, rigid_joints, extra=dict(rigid_fit_error_m=fit_error))
# any rigid-plate minimum near the frame? random starts in pose space around it
rng = np.random.default_rng(5)
ends = {}
for k in range(1500):
    d = rng.uniform(-1, 1, 6) * np.array([0.8, 0.8, 0.5, 0.8, 0.8, 0.5])
    x = relax(rigid_E, rigid_grad, p0 + d, gtol=1e-9, restarts=2, maxiter=3000)
    if np.linalg.norm(rigid_grad(x)) > 1e-6:
        continue
    key = (round(rigid_E(x), 6), round(dist(rigid_joints(x), Xf), 2))
    ends[key] = ends.get(key, 0) + 1
out["a_rigid_minima_from_1500_starts_around_frame"] = [
    dict(E_J=k[0], dist_from_frame_m=k[1], n=n) for k, n in sorted(ends.items(), key=lambda kv: kv[0][1])]
print(out["a_rigid_minima_from_1500_starts_around_frame"])


# ---- non-overlap penalty ------------------------------------------------- #
def shoelace(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


from overlap import clip, area  # noqa: E402


def outlines(X):
    res = {}
    for p, ids in PLATES.items():
        P = X[[ids[0], ids[2], ids[1], ids[3]]]           # the simple outline 0-2-1-3
        res[p] = P if shoelace(P) > 0 else P[::-1]
    return res


def areas(u):
    O = outlines(t.unpack(u))
    return np.array([area(clip(O[a], O[b])) for a, b in (("A", "B"), ("A", "C"), ("B", "C"))])


A_frame, A_one = areas(uv), areas(A1)
for label, ref, pairs, kp in [("penalty_BC_no_overlap_at_all", np.zeros(3), [2], 1e3),
                              ("penalty_BC_no_more_than_frame", A_frame, [2], 1e3),
                              ("penalty_BC_no_more_than_frame_stiff", A_frame, [2], 1e5),
                              ("penalty_all_pairs_no_more_than_frame", A_frame, [0, 1, 2], 1e5)]:
    def pen(u, ref=ref, pairs=pairs, kp=kp):
        ex = np.maximum(areas(u)[pairs] - ref[pairs], 0.0)
        return 0.5 * kp * float(ex @ ex)

    def E(u, pen=pen):
        return L.E(u) + pen(u)

    def grad(u, pen=pen):
        gp = np.zeros(16)
        if pen(u) > 0:
            h = 1e-7
            for i in range(16):
                e = np.zeros(16)
                e[i] = h
                gp[i] = (pen(u + e) - pen(u - e)) / (2 * h)
        return L.grad(u) + gp

    x = relax(E, grad, uv, gtol=1e-9, restarts=8)
    X = t.unpack(x)
    r = dict(relaxed_truss_E_J=float(L.E(x)), relaxed_penalty_J=float(pen(x)),
             moved_from_frame_m=dist(X, Xf), relaxed_to_A1_m=dist(X, XA1),
             overlap_AB_AC_BC_m2=areas(x).tolist())
    out[label] = r
    print(label, json.dumps(r))
out["overlap_frame_m2"] = A_frame.tolist()
out["overlap_A1_m2"] = A_one.tolist()
json.dump(out, open(OUT / "variants.json", "w"), indent=1)
