"""Hessian modes of a C2v state by symmetry class, rigid motions removed within each class.

The displacement space (all nodes, ghost rows included) splits into the four irreducible classes of the group
{identity, rotation by 180 deg, two mirrors}; an equivariant Hessian is block diagonal in them, so the lowest
eigenvalues of each block are exact and no mode can be missed or mislabelled.
"""
from common import *
import scipy.linalg as sl
import scipy.sparse as sp

IRREPS = {"A1 (invariant)": (1, 1, 1, 1), "A2": (1, 1, -1, -1), "B1": (1, -1, 1, -1), "B2": (1, -1, -1, 1)}


def group_of(m, X, tol=1e-4):
    """The symmetry operations of X: [(s, k, Q)]; raises unless they form identity, rotation by 180, two mirrors."""
    found = []
    for s, k in ops():
        Q, _, rms = kabsch(X[m.perm(s, k)], X, s, m.strip)
        if rms < tol:
            found.append((s, k, Q, rms))
    rot = [g for g in found if g[0] == 1]
    mir = [g for g in found if g[0] == -1]
    if [g[1] for g in rot] != [0, 4] or len(mir) != 2:
        raise ValueError(f"state does not have a C2v group: {[op_name(*g[:2]) for g in found]}")
    return rot + mir


def action(m, s, k, Q):
    """Sparse matrix of v -> Q v o sigma on the 3 n unknowns."""
    p = m.perm(s, k)
    n = m.n
    rows = (3 * np.arange(n)[:, None, None] + np.arange(3)[None, :, None]) * np.ones((1, 1, 3), int)
    cols = (3 * p[:, None, None] + np.arange(3)[None, None, :]) * np.ones((1, 3, 1), int)
    vals = np.broadcast_to(Q, (n, 3, 3))
    return sp.csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * n, 3 * n))


def bases(m, group):
    """Orthonormal bases B_irrep (sparse, 3n x d) built orbit by orbit."""
    T = [action(m, s, k, Q) for s, k, Q, _ in group]
    perms = [m.perm(s, k) for s, k, _, _ in group]
    n = m.n
    seen = np.zeros(n, bool)
    orbits = []
    for nd in range(n):
        if not seen[nd]:
            orb = sorted({int(p[nd]) for p in perms})
            seen[orb] = True
            orbits.append(orb)
    out = {}
    for name, chi in IRREPS.items():
        P = sum(c * t for c, t in zip(chi, T)).tocsr() / 4.0
        data, ri, ci, col = [], [], [], 0
        for orb in orbits:
            idx = np.concatenate([3 * nd + np.arange(3) for nd in orb])
            block = P[idx][:, idx].toarray()
            U_, sv, _ = np.linalg.svd(block)
            r = int(np.sum(sv > 0.5))
            for j in range(r):
                data += U_[:, j].tolist()
                ri += idx.tolist()
                ci += [col] * len(idx)
                col += 1
        out[name] = sp.csr_matrix((data, (ri, ci)), shape=(3 * n, col))
    return out, T


def analyse(m, X, phi, nev=4, group=None, want_tangent=True, check=False):
    """Lowest eigenvalues per class at (X, phi); the lowest mode overall; fold indicators."""
    group = group_of(m, X) if group is None else group
    B, T = bases(m, group)
    H = m.hess_full(X, phi).tocsr()
    Rb = m.rigid_basis(X)
    Fphi = np.asarray(m.Fphi_jit(jnp.asarray(X.ravel()), jnp.float64(phi)))
    res = dict(phi=float(np.rad2deg(phi)), group=[op_name(s, k) for s, k, _, _ in group],
               dims={k: int(v.shape[1]) for k, v in B.items()}, eig={}, n_rigid={})
    low = None
    for name, b in B.items():
        Hb = (b.T @ H @ b).toarray()
        Hb = 0.5 * (Hb + Hb.T)
        rig = b.T @ Rb
        U_, sv, _ = np.linalg.svd(rig, full_matrices=True)
        r = int(np.sum(sv > 0.5))
        Z = U_[:, r:]                                  # orthonormal complement of the rigid motions in this class
        Hr = Z.T @ Hb @ Z
        w, V = sl.eigh(Hr, subset_by_index=[0, nev - 1])
        res["eig"][name] = w.tolist()
        res["n_rigid"][name] = r
        v = b @ (Z @ V[:, 0])
        if low is None or w[0] < low[0]:
            low = (float(w[0]), name, v)
        if name.startswith("A1"):
            a1_v, a1_w, a1 = v, float(w[0]), (b, Z, Hr)
    res["index"] = int(sum(np.sum(np.array(w) < 0) for w in res["eig"].values()))
    res["lowest"] = dict(value=low[0], irrep=low[1])
    res["mode_parities"] = [float(low[2] @ (t @ low[2])) for t in T]
    res["Fphi_projection_lowest_mode"] = float(abs(low[2] @ Fphi) / np.linalg.norm(Fphi))
    res["Fphi_projection_A1_mode"] = float(abs(a1_v @ Fphi) / np.linalg.norm(Fphi))
    res["Fphi_projection_other_modes"] = {}
    for name, b in B.items():
        res["Fphi_projection_other_modes"][name] = float(np.linalg.norm(b.T @ Fphi) / np.linalg.norm(Fphi))
    if want_tangent:
        b, Z, Hr = a1
        dx = -(b @ (Z @ np.linalg.solve(Hr, Z.T @ (b.T @ Fphi))))       # dx/dphi, rigid motions removed
        res["overlap_A1_mode_with_dxdphi"] = float(abs(a1_v @ dx) / np.linalg.norm(dx))
        res["norm_dxdphi"] = float(np.linalg.norm(dx))
    if check:
        rng = np.random.default_rng(0)
        v = rng.standard_normal(3 * m.n)
        res["equivariance_error"] = [float(np.linalg.norm(H @ (t @ v) - t @ (H @ v)) / np.linalg.norm(H @ v))
                                     for t in T]
    return res, low[2], a1_v
