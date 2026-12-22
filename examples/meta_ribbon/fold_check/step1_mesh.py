"""Step 1: does the mesh (ghost rows, creases, rest shape) have the D_8 symmetry of the rod, and does the energy?"""
from common import *
from reconfig.models import closed_strip as cs

out = {}


def mesh_test(m, p):
    """Is node permutation p an automorphism of the mesh with its rest data?"""
    R = m.R
    tri = R.mesh.triangles
    L = np.asarray(R.mesh.L)
    edges = ((1, 2), (0, 2), (0, 1))
    table = {frozenset(t): i for i, t in enumerate(tri.tolist())}
    missing = ghost_bad = 0
    dL = dA = 0.0
    reversed_ = 0
    for i, t in enumerate(tri.tolist()):
        img = [int(p[v]) for v in t]
        j = table.get(frozenset(img))
        if j is None:
            missing += 1
            continue
        ghost_bad += bool(R.grid.ghost[i] != R.grid.ghost[j])
        dA = max(dA, abs(R.mesh.area[i] - R.mesh.area[j]) / R.mesh.area[i])
        tj = tri[j].tolist()
        for h, (a, b) in enumerate(edges):
            ja, jb = tj.index(img[a]), tj.index(img[b])
            hj = 3 - ja - jb
            dL = max(dL, abs(L[i, h] - L[j, hj]) / L[i, h])
        pos = [tj.index(v) for v in img]
        reversed_ += (pos[1] - pos[0]) % 3 != 1
    creases = {frozenset(e) for e in R.crease_edges}
    crease_bad = sum(frozenset((int(p[a]), int(p[b]))) not in creases for a, b in R.crease_edges)
    return dict(triangles_missing=missing, ghost_flag_mismatch=int(ghost_bad), crease_edges_moved_off=int(crease_bad),
                max_rel_rest_length_error=float(dL), max_rel_area_error=float(dA),
                triangles_with_reversed_orientation=int(reversed_), n_triangles=len(tri))


for W, n_w in ((100, 2), (200, 2), (100, 4)):
    m = Model(W, n_w)
    key = f"W{W}_nw{n_w}"
    res = dict(M=m.M, U=m.U, nodes=m.n, ops={})
    for s, k in ops():
        res["ops"][op_name(s, k)] = mesh_test(m, m.perm(s, k))
    bad = {o: r for o, r in res["ops"].items() if r["triangles_missing"] or r["ghost_flag_mismatch"]
           or r["crease_edges_moved_off"] or r["max_rel_rest_length_error"] > 1e-10}
    log(f"{key}: {m.n} nodes, M = {m.M}; operations that are NOT mesh automorphisms: {list(bad) or 'none'}; max rest "
        f"length error {max(r['max_rel_rest_length_error'] for r in res['ops'].values()):.1e}")
    # negative controls: the two rows exchanged (inner <-> outer edge), and a shift by half a side
    rows = np.empty(m.n, int)
    for nd, (u, r) in enumerate(m.key):
        rows[nd] = m.pos.get((u, n_w - r), nd)
    half = np.empty(m.n, int)
    for nd, (u, r) in enumerate(m.key):
        half[nd] = m.pos.get((float((u + m.M // 2) % m.U), r), nd)
    res["negative_controls"] = {"rows exchanged": mesh_test(m, rows), "shift by half a side": mesh_test(m, half)}
    for nm, r in res["negative_controls"].items():
        log(f"  control, {nm}: {r['triangles_missing']} triangles missing, {r['crease_edges_moved_off']} crease edges "
            f"moved off, rest length error {r['max_rel_rest_length_error']:.1e}")
    # energy and gradient under the 16 operations, on a generic (non-equilibrium, asymmetric) configuration
    rng = np.random.default_rng(1)
    phi = np.deg2rad(100.0)
    X = m.R.X_flat + 0.02 * np.sin(3 * m.R.X_flat[:, [1, 0, 1]] * 7) + 0.05 * m.R.w * rng.standard_normal((m.n, 3))
    E0 = m.parts(X, phi)
    G0 = m.grad_full(X, phi)
    th = 0.7
    Qp = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    Qm = np.diag([1.0, 1.0, -1.0]) @ Qp
    en = {}
    for s, k in ops():
        p = m.perm(s, k)
        rec = {}
        for nm, det in (("matched", s), ("mismatched", -s)):
            Q = Qp if det == 1 else Qm
            Y = X[p] @ Q.T + np.array([0.3, -0.2, 0.1])
            E1 = m.parts(Y, phi)
            rec[nm] = dict(det_Q=det, rel_dE_total=abs(sum(E1) - sum(E0)) / abs(sum(E0)),
                           rel_dE_parts=[abs(a - b) / abs(sum(E0)) for a, b in zip(E1, E0)])
            if det == s:
                G1 = m.grad_full(Y, phi)
                rec[nm]["rel_grad_equivariance_error"] = float(np.max(np.abs(G1 - G0[p] @ Q.T)) / np.max(np.abs(G0)))
        en[op_name(s, k)] = rec
    res["energy_parts_at_test_state"] = dict(zip(("membrane", "bending", "crease", "ghost"), E0))
    res["energy"] = en
    worst = max(r["matched"]["rel_dE_total"] for r in en.values())
    worst_g = max(r["matched"]["rel_grad_equivariance_error"] for r in en.values())
    wrong = min(r["mismatched"]["rel_dE_total"] for o, r in en.items())
    log(f"  energy: max relative |E(QXs) - E(X)| with det Q = det sigma: {worst:.1e}; gradient equivariance error "
        f"{worst_g:.1e}; with det Q = -det sigma (control) min relative change {wrong:.1e}")
    res["summary"] = dict(max_rel_dE_matched=worst, max_rel_grad_error=worst_g, min_rel_dE_mismatched=wrong,
                          not_automorphisms=list(bad))
    out[key] = res
dump("step1_mesh.json", out)
log("done")
