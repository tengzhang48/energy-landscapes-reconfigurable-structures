"""The paper's rod itself (width -> 0): closed inextensible Kirchhoff rod, N = 8 rigid creases, a, b, c of the paper.

Unknowns: one material frame (m1 normal, m2 width, m3 tangent) per node, the creases being rigid rotations phi about
m2 between two arcs, plus the closure force (Lagrange multiplier). Energy sum of (1/2 ds)[a (w1 - w0)^2 + b w2^2 +
c w3^2] with the discrete curvature w = 2 tan(angle/2) axis. Closure: trapezoidal integral of the tangent.
The D8 symmetry is exact in this discretisation.
"""
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.dont_write_bytecode = True
import numpy as np
import scipy.linalg as sl
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

N = 8
F = np.diag([1.0, 1.0, -1.0])
IRREPS = {"A1": (1, 1, 1, 1), "A2": (1, 1, -1, -1), "B1": (1, -1, 1, -1), "B2": (1, -1, -1, 1)}
# identity, rotation by 180 deg (4 arcs), mirrors through the crease lines at 45 and 135 deg
GROUP = [(1, 0), (1, 4), (-1, 1), (-1, 5)]


def skew(v):
    z = 0.0 * v[..., 0]
    return jnp.stack([jnp.stack([z, -v[..., 2], v[..., 1]], -1), jnp.stack([v[..., 2], z, -v[..., 0]], -1),
                      jnp.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def rot_np(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v, axis=-1)[..., None, None]
    K = np.asarray(skew(jnp.asarray(v)))
    a = np.where(th > 1e-8, np.sin(th) / np.where(th > 1e-8, th, 1), 1.0)
    b = np.where(th > 1e-8, (1 - np.cos(th)) / np.where(th > 1e-8, th, 1) ** 2, 0.5)
    return np.eye(3) + a * K + b * K @ K


def crease(phi, xp=np):
    c, s = xp.cos(phi), xp.sin(phi)
    return xp.array([[c, 0.0 * c, s], [0.0 * c, 0.0 * c + 1.0, 0.0 * c], [-s, 0.0 * c, c]])


class Rod:
    def __init__(self, m, a=274.66, b=0.6866, c=1.0):
        self.m, self.n = m, N * m
        self.ds = 1.0 / self.n
        self.S = jnp.array([a, b, c])
        self.w0 = jnp.array([2.0 * np.tan(np.pi * self.ds), 0.0, 0.0])
        nd = 3 * self.n

        def full(R, phi):
            start = jnp.roll(R[:, -1], 1, axis=0) @ crease(phi, jnp)
            return jnp.concatenate([start[:, None], R], axis=1)

        def parts(d, R, phi):
            K = skew(d.reshape(N, m, 3))
            Rn = R @ (jnp.eye(3) + K + 0.5 * K @ K)        # exact to second order at d = 0
            Fr = full(Rn, phi)
            Q = jnp.swapaxes(Fr[:, :-1], -1, -2) @ Fr[:, 1:]
            s = jnp.stack([Q[..., 2, 1] - Q[..., 1, 2], Q[..., 0, 2] - Q[..., 2, 0], Q[..., 1, 0] - Q[..., 0, 1]], -1)
            w = 2.0 * s / (1.0 + jnp.trace(Q, axis1=-1, axis2=-2))[..., None]
            E = jnp.sum(self.S * (w - self.w0) ** 2) / (2.0 * self.ds)
            t = Fr[..., :, 2]
            C = self.ds * jnp.sum(0.5 * (t[:, 1:] + t[:, :-1]), axis=(0, 1))
            return E, C

        def lag(d, lam, R, phi):
            E, C = parts(d, R, phi)
            return E + lam @ C

        g = jax.grad(lag)
        z = jnp.zeros(nd)
        self._parts = jax.jit(lambda R, phi: parts(z, R, phi))
        self._res = jax.jit(lambda lam, R, phi: (g(z, lam, R, phi), parts(z, R, phi)[1]))
        # The Hessian is block tridiagonal (cyclic) in the frames: 4 colours x 3 components give it exactly.
        seeds = np.zeros((12, self.n, 3))
        for col in range(4):
            for comp in range(3):
                seeds[3 * col + comp, col::4, comp] = 1.0
        seeds = jnp.asarray(seeds.reshape(12, nd))
        self._hv = jax.jit(lambda lam, R, phi: jax.vmap(
            lambda v: jax.jvp(lambda d: g(d, lam, R, phi), (z,), (v,))[1])(seeds))
        i = np.arange(self.n)
        rows, cols, pick_c, pick_r = [], [], [], []
        for off in (-1, 0, 1):
            j = (i + off) % self.n
            for a_ in range(3):
                for b_ in range(3):
                    rows.append(3 * i + a_)
                    cols.append(3 * j + b_)
                    pick_c.append(3 * (j % 4) + b_)
                    pick_r.append(3 * i + a_)
        self._pattern = tuple(np.concatenate(v) for v in (rows, cols, pick_c, pick_r))
        self._J = jax.jit(lambda R, phi: jax.jacrev(lambda d: parts(d, R, phi)[1])(z))
        self._dphi = jax.jit(lambda lam, R, phi: jax.jvp(lambda p: (g(z, lam, R, p), parts(z, R, p)[1]), (phi,),
                                                         (1.0,))[1])

    def energy(self, R, phi):
        return float(self._parts(jnp.asarray(R), phi)[0])

    def rigid(self, R):
        B = np.stack([np.asarray(R)[..., a, :].ravel() for a in range(3)], axis=1)     # R^T e_a, frame by frame
        return np.linalg.qr(B)[0]

    def update(self, R, d):
        return R @ rot_np(d.reshape(N, self.m, 3))

    def positions(self, R, phi):
        start = np.roll(R[:, -1], 1, axis=0) @ crease(phi)
        Fr = np.concatenate([start[:, None], R], axis=1)
        t = Fr[..., :, 2]
        seg = self.ds * 0.5 * (t[:, 1:] + t[:, :-1])
        return np.cumsum(seg.reshape(-1, 3), axis=0)

    # -- equilibrium ------------------------------------------------------
    def hessian(self, lam, R, phi):
        HV = np.asarray(self._hv(lam, R, phi))
        rows, cols, pc, pr = self._pattern
        H = np.zeros((3 * self.n, 3 * self.n))
        H[rows, cols] = HV[pc, pr]
        return H

    def kkt(self, lam, R, phi):
        g, C = self._res(lam, R, phi)
        H, J = self.hessian(lam, R, phi), np.asarray(self._J(R, phi))
        return np.asarray(g), np.asarray(C), 0.5 * (H + H.T), J, self.rigid(R)

    @staticmethod
    def assemble(H, J, G):
        n = H.shape[0]
        M = np.zeros((n + 6, n + 6))
        M[:n, :n], M[:n, n:n + 3], M[n:n + 3, :n] = H, J.T, J
        M[:n, n + 3:], M[n + 3:, :n] = G, G.T
        return M

    def residual(self, lam, R, phi):
        g, C = self._res(lam, R, phi)
        return max(float(np.max(np.abs(np.asarray(g)))), float(np.max(np.abs(np.asarray(C)))) * 1e3)

    def newton(self, R, phi, lam=None, tol=1e-9, max_steps=80, log=None):
        """Newton at fixed phi, the step limited to 0.2 rad per frame."""
        R = np.asarray(R, float)
        if lam is None:
            g, _ = self._res(np.zeros(3), R, phi)
            J = np.asarray(self._J(R, phi))
            lam = np.linalg.lstsq(J.T, -np.asarray(g), rcond=None)[0]
        for it in range(max_steps):
            g, C, H, J, G = self.kkt(lam, R, phi)
            res = max(np.max(np.abs(g)), np.max(np.abs(C)) * 1e3)
            if res < tol:
                return R, lam, it
            sol = sl.solve(self.assemble(H, J, G), -np.concatenate([g, C, np.zeros(3)]), assume_a="sym")
            d, dl = sol[:3 * self.n], sol[3 * self.n:3 * self.n + 3]
            big = np.max(np.linalg.norm(d.reshape(-1, 3), axis=1))
            a = min(1.0, 0.2 / max(big, 1e-30))
            R, lam = self.update(R, a * d), lam + a * dl
            if log and it % 10 == 0:
                log(f"    newton {it}: residual {res:.2e}, step {big:.2e}")
        raise RuntimeError(f"rod Newton: residual {res:.2e}")

    # -- symmetry ---------------------------------------------------------
    def image(self, R, phi, s, k):
        """Frames A with Q A = R for a symmetric state: relabelling s (arc order) and k (arcs)."""
        m = self.m
        A = np.empty_like(R)
        C = crease(phi)
        for a in range(N):
            for j in range(1, m + 1):
                if s == 1:
                    A[a, j - 1] = R[(a + k) % N, j - 1]
                elif j < m:
                    A[a, j - 1] = R[(k - a) % N, m - j - 1] @ F
                else:
                    A[a, j - 1] = R[(k - a - 1) % N, m - 1] @ C @ F
        return A

    def procrustes(self, R, phi, s, k):
        A = self.image(R, phi, s, k)
        M = np.einsum("abij,abkj->ik", R, A)
        U, _, Vt = np.linalg.svd(M)
        Q = U @ np.diag([1.0, 1.0, s * np.sign(np.linalg.det(U @ Vt))]) @ Vt
        D = np.swapaxes(R, -1, -2) @ (Q @ A)
        ang = np.arccos(np.clip((np.trace(D, axis1=-1, axis2=-2) - 1) / 2, -1, 1))
        fro = np.sqrt(np.mean(np.sum((Q @ A - R) ** 2, axis=(-1, -2))) / 2)
        return Q, float(fro), float(ang.max())

    def symmetries(self, R, phi):
        out = {}
        for s in (1, -1):
            for k in range(N):
                name = f"rot {45 * k}" if s == 1 else f"mirror {22.5 * ((k + 1) % 16):g}"
                out[name] = self.procrustes(R, phi, s, k)[1]
        return out

    def action(self, phi, s, k):
        m = self.m
        T = np.zeros((3 * self.n, 3 * self.n))
        C = crease(phi)
        for a in range(N):
            for j in range(1, m + 1):
                if s == 1:
                    src, B = ((a + k) % N, j), np.eye(3)
                elif j < m:
                    src, B = ((k - a) % N, m - j), -F
                else:
                    src, B = ((k - a - 1) % N, m), -F @ C.T
                r = 3 * (a * m + j - 1)
                c = 3 * (src[0] * m + src[1] - 1)
                T[r:r + 3, c:c + 3] = B
        return T

    def project(self, T, characters):
        """Orthonormal basis of the class with these characters under the block-permutation matrices T, orbit by
        orbit (each orbit of frames gives a small block)."""
        nd = 3 * self.n
        link = sum(np.abs(t) for t in T)
        seen = np.zeros(self.n, bool)
        P = sum(c * t for c, t in zip(characters, T)) / len(T)
        cols = []
        for i in range(self.n):
            if seen[i]:
                continue
            orb = {i}
            for t in T:
                j = np.nonzero(np.abs(t[3 * i:3 * i + 3]).sum(axis=0))[0][0] // 3
                orb.add(int(j))
            orb = sorted(orb)
            seen[orb] = True
            idx = np.concatenate([3 * v + np.arange(3) for v in orb])
            U, sv, _ = np.linalg.svd(P[np.ix_(idx, idx)])
            for c in range(int(np.sum(sv > 0.5))):
                col = np.zeros(nd)
                col[idx] = U[:, c]
                cols.append(col)
        return np.array(cols).T

    def classes(self, phi):
        T = [self.action(phi, s, k) for s, k in GROUP]
        return {name: self.project(T, chi) for name, chi in IRREPS.items()}, T

    def invariant(self, phi):
        """Basis of the displacements with the full D8 symmetry."""
        T = [self.action(phi, s, k) for s in (1, -1) for k in range(N)]
        return self.project(T, [1.0] * len(T))

    def modes(self, R, lam, phi, nev=3):
        """Lowest eigenvalues of the Hessian on the constraint tangent space (rigid rotations removed), by class."""
        g, C, H, J, G = self.kkt(lam, R, phi)
        B, T = self.classes(phi)
        out, vecs = {}, {}
        index = 0
        for name, b in B.items():
            con = np.vstack([J @ b, G.T @ b])
            _, sv, Vt = np.linalg.svd(con)
            r = int(np.sum(sv > 1e-8))
            Z = b @ Vt[r:].T
            Hr = Z.T @ H @ Z
            w, V = sl.eigh(Hr, subset_by_index=[0, nev - 1])
            index += int(np.sum(sl.eigvalsh(Hr, subset_by_value=[-np.inf, 0.0]) < 0))
            out[name] = w.tolist()
            vecs[name] = Z @ V[:, 0]
        return out, index, vecs

    # -- continuation -----------------------------------------------------
    def tangent(self, lam, R, phi, t_old):
        g, C, H, J, G = self.kkt(lam, R, phi)
        gp, Cp = (np.asarray(v) for v in self._dphi(lam, R, phi))
        n = 3 * self.n
        M = np.zeros((n + 7, n + 7))
        M[:n + 6, :n + 6] = self.assemble(H, J, G)
        M[:n, -1], M[n:n + 3, -1] = gp, Cp
        M[-1, :n], M[-1, -1] = t_old[0] / self.n, t_old[2]
        z = sl.solve(M, np.r_[np.zeros(n + 6), 1.0])
        t = (z[:n], z[n:n + 3], z[-1])
        nz = np.sqrt(t[0] @ t[0] / self.n + t[2] ** 2)
        return t[0] / nz, t[1] / nz, t[2] / nz

    def correct(self, lam, R, phi, t, h, tol=1e-8, max_steps=12):
        Rk, lk, pk = self.update(R, h * t[0]), lam + h * t[1], phi + h * t[2]
        moved = np.zeros(3 * self.n)
        n = 3 * self.n
        dphi_pred = pk
        for it in range(max_steps):
            g, C, H, J, G = self.kkt(lk, Rk, pk)
            arc = t[0] @ moved / self.n + t[2] * (pk - dphi_pred)
            res = max(np.max(np.abs(g)), np.max(np.abs(C)) * 1e3, abs(arc) * 1e3)
            if res < tol:
                return lk, Rk, pk, it
            gp, Cp = (np.asarray(v) for v in self._dphi(lk, Rk, pk))
            M = np.zeros((n + 7, n + 7))
            M[:n + 6, :n + 6] = self.assemble(H, J, G)
            M[:n, -1], M[n:n + 3, -1] = gp, Cp
            M[-1, :n], M[-1, -1] = t[0] / self.n, t[2]
            sol = sl.solve(M, -np.r_[g, C, np.zeros(3), arc])
            d = sol[:n]
            if np.max(np.abs(d)) > 0.3:
                return None
            Rk, lk, pk = self.update(Rk, d), lk + sol[n:n + 3], pk + sol[-1]
            moved += d
        return None


def frames_from_shell(model, X, rod):
    """Initial rod frames from a shell state: mid-row centre line, width direction from the outer to inner rows."""
    R = model.R
    g = R.grid
    U, M, nw = R.U, R.M, R.n_w
    rows = {}
    for row in (0, nw // 2, nw):
        sel = g.row == row
        order = np.argsort(g.u[sel])
        rows[row] = (g.u[sel][order], X[g.glue[sel][order]])

    def at(row, u):
        uu, P = rows[row]
        return np.stack([np.interp(u, uu, P[:, i]) for i in range(3)], axis=-1)

    m = rod.m
    out = np.empty((N, m, 3, 3))
    for a in range(N):
        for j in range(1, m + 1):
            u = (a + j / m) * M
            h = 0.5
            u0, u1 = max(u - h, a * M), min(u + h, (a + 1) * M)
            t = at(nw // 2, u1) - at(nw // 2, u0)
            t /= np.linalg.norm(t)
            m2 = at(0, u) - at(nw, u)
            m2 -= (m2 @ t) * t
            m2 /= np.linalg.norm(m2)
            out[a, j - 1] = np.stack([np.cross(m2, t), m2, t], axis=1)
    return out
