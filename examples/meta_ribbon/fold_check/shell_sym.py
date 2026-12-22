"""The shell's eight-fold symmetric shape at given angles, and the lowest eigenvalue of every class there (the two
lowest of A1 and A2 are the two-lobed saddle pair).  python shell_sym.py W"""
import sys
from common import *
from modes import analyse
import scipy.linalg as sl
import scipy.sparse as sp

W = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
m = Model(W, 2)
if W == 100:
    A = np.load(STATES / "crease_ts_N8_A.npz")
    sweep = np.load(STATES / "sweep_creases_N8_states.npz")
    pool = [(float(l), x) for x, l in zip(sweep["states"], sweep["phi"])] + [(float(l), x) for x, l in zip(A["x"], A["lam"])]
    angles = [14.0, 20.0, 40.0, 60.0, 80.0, 90.0, 96.0, 101.0, 106.0, 110.0, 113.0, 116.3, 120.0]
else:
    b1 = np.load(STATES / f"width_check_N8_W{W:g}_open.npz")
    pool = [(float(l), x) for x, l in zip(b1["x"], b1["lam"])]
    angles = [20.0, 40.0, 60.0, 80.0, 101.0, 106.0, 110.0, 113.7]


def nearest(deg):
    return min(pool, key=lambda p: abs(p[0] - np.deg2rad(deg)))[1]


def symmetrise(X):
    S = 0.0
    for s, k in ops():
        p = m.perm(s, k)
        Q, t, _ = kabsch(X[p], X, s, m.strip)
        S = S + X[p] @ Q.T + t
    return S / 16.0


def invariant_basis(X):
    group = []
    for s, k in ops():
        Q, _, rms = kabsch(X[m.perm(s, k)], X, s, m.strip)
        assert rms < 1e-8, rms
        group.append((m.perm(s, k), Q))
    seen = np.zeros(m.n, bool)
    data, ri, ci, col = [], [], [], 0
    for nd in range(m.n):
        if seen[nd]:
            continue
        orb = sorted({int(p[nd]) for p, _ in group})
        seen[orb] = True
        where = {v: i for i, v in enumerate(orb)}
        P = np.zeros((3 * len(orb), 3 * len(orb)))
        for p, Q in group:
            for v in orb:
                i, j = where[v], where[int(p[v])]
                P[3 * i:3 * i + 3, 3 * j:3 * j + 3] += Q / 16.0
        U_, sv, _ = np.linalg.svd(P)
        idx = np.concatenate([3 * v + np.arange(3) for v in orb])
        for c in range(int(np.sum(sv > 0.5))):
            data += U_[:, c].tolist()
            ri += idx.tolist()
            ci += [col] * len(idx)
            col += 1
    return sp.csr_matrix((data, (ri, ci)), shape=(3 * m.n, col))


sweep0 = np.load(STATES / "sweep_creases_N8_states.npz")


def solve(X, B, tz, phi, max_steps=25):
    """Plain Newton inside the invariant subspace (the axial translation, the only invariant rigid motion, pinned)."""
    gtol = 1e-6 * (W / 100.0) ** 3
    for it in range(max_steps):
        g = m.grad_full(X, phi).ravel()
        gs = B.T @ g
        if np.abs(gs).max() < gtol:
            return X, float(np.abs(g).max()), it
        Hs = (B.T @ m.hess_full(X, phi) @ B).toarray()
        Hs = 0.5 * (Hs + Hs.T) + np.abs(Hs).max() * np.outer(tz, tz)
        d = -(B @ np.linalg.solve(Hs, gs)).reshape(-1, 3)
        a = min(1.0, m.R.w / max(np.abs(d).max(), 1e-30))
        X = X + a * d
    raise RuntimeError(f"not converged: {np.abs(gs).max():.1e}")


C2v = [(1, 0), (1, 4), (-1, 2), (-1, 6)]
rows = []
if W == 100:
    start_deg = 10.0
    X = symmetrise(m.X(sweep0["states"][int(np.argmin(abs(sweep0["phi"] - np.deg2rad(start_deg))))]))
else:       # the flat annulus, shifted to the gauge positions
    start_deg = 0.0
    X = symmetrise(m.R.gauge(m.R.X_flat))
B = invariant_basis(X)
e_z = np.zeros((m.n, 3))
axis = np.linalg.svd(X[m.strip] - X[m.strip].mean(axis=0), full_matrices=False)[2][2]
e_z[:] = axis
tz = B.T @ e_z.ravel()
tz /= np.linalg.norm(tz)
log(f"invariant subspace dimension {B.shape[1]}")
path = sorted(set(np.r_[start_deg + 2.0:116.0 if W > 100 else 122.0:2.0 if W == 100 else 3.0].tolist() + [float(a_) for a_ in angles]))
prev, prev_deg = None, None
deg_now, X_now = start_deg, X
X_now, _, _ = solve(X_now, B, tz, np.deg2rad(start_deg))
for deg in path:
    guess = X_now if prev is None else X_now + (X_now - prev) * (deg - deg_now) / (deg_now - prev_deg)
    X_new, gmax, its = solve(guess, B, tz, np.deg2rad(deg))
    prev, prev_deg, X_now, deg_now = X_now, deg_now, X_new, deg
    if deg not in angles:
        continue
    phi = np.deg2rad(deg)
    X = X_now
    x_open = nearest(deg)
    group = [(s, k, *kabsch(X[m.perm(s, k)], X, s, m.strip)[::2]) for s, k in C2v]
    r, _, _ = analyse(m, X, phi, nev=3, group=group, want_tangent=False)
    r.update(E_total=m.energy(X, phi), E_strip=float(sum(m.parts(X, phi)[:2])), g_max=gmax, newton_steps=its)
    # the open (saddle) state at exactly this angle, for the energy difference
    n = m.newton(x_open, phi)
    if n.converged:
        Xo = m.X(n.x)
        r.update(open_E_total=m.energy(Xo, phi), open_E_strip=float(sum(m.parts(Xo, phi)[:2])),
                 open_index=m.index(n.x, phi),
                 open_amplitude45=kabsch(Xo[m.perm(1, 1)], Xo, 1, m.strip)[2])
    rows.append(r)
    e = r["eig"]
    log(f"phi {deg:6.1f}: D8 E {r['E_strip']:.4f} (|g| {gmax:.1e}), index {r['index']}; two-lobed pair "
        f"{e['A1 (invariant)'][0]:.5f} {e['A2'][0]:.5f}; next A1 {e['A1 (invariant)'][1]:.3f}, B1 {e['B1'][0]:.3f}"
        + (f"; open state E {r['open_E_strip']:.4f} index {r['open_index']} amp45 {r['open_amplitude45']:.4f}, "
           f"E_open - E_D8 (total) {r['open_E_total'] - r['E_total']:.4f}" if "open_E_total" in r else "; open state: none"))
    dump(f"shell_symmetric_W{W:g}.json", rows)
log("done")
