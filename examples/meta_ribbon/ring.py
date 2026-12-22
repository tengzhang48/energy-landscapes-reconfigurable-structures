"""A closed strip with N equal folds (kinks, creases or both) as the Gingold discrete shell.

Units: ring length l = 1 and the shell's torsional rigidity GJ = E w t^3 / (6 (1 + nu)) = 1, so every energy is
the paper's normalised energy E (energy x l / GJ; supplement p. 5, l = 1 m). The strip has width w = l / W and
thickness t = w / 20 (the paper's w/t, supplement p. 2). In the narrow-strip limit the shell has the bending
rigidities E t w^3 / 12 (in plane) and E t^3 w / 12 (out of plane, anticlastic bending free), so the ratios to GJ are
a = (1 + nu)/2 (w/t)^2 and b = (1 + nu)/2. With nu = 0.373 they are the paper's a = 274.66 and b = 0.6866.

kind
    "creases": a flat annulus (centre-line radius l / 2 pi) with N radial creases;
    "kinks": a strip with N straight sides and an in-plane kink psi at each corner (mitre joints);
    "both": the kinked strip with a crease along the bisector of every corner.

The triangles are near-equilateral (reconfig.models.closed_strip.ring_grid), with a straight seam across the strip
at every fold and a ghost row outside each edge (Young's modulus ``ghost_ratio`` times the strip's), which makes the
edges of the strip hinges with free angles (a moment-free edge); the ghost energy is reported apart. A crease is a rest dihedral angle of the hinges on its seam (``Th0``, which acts on interior hinges
only). As in the paper (a "relatively large stiffness" at a fold, p. 3013), the crease is made rigid: a penalty
(k/2) (theta - phi_s)^2 on each crease hinge, k = ``crease_factor`` x D L_hinge / s (s the cell length). Its energy
is reported apart (``crease_energy``) and is not part of the shell energy E, as the paper ignores the energy at the
creases (p. 3012).

The paper's kink + crease at one node of its rod is one rotation with Rodrigues vector (tan(psi/2) about the
normal, tan(phi/2) about the width). A mitred corner folded by phi_s about its bisector is the same rotation when
tan(phi_s / 2) = cos(psi / 2) tan(phi / 2) (``shell_fold_angle``). For creases alone phi_s = phi.

Rigid motions are removed by constraints on three nodes of the centre line (3-2-1): node p (u = 0) fixed, node q
(opposite) fixed in y and z, node r (a quarter round) fixed in z. These hold no load at any equilibrium.
"""
from __future__ import annotations

import numpy as np

import reconfig.jax as rj  # noqa: F401  (64-bit JAX)
import jax
import jax.numpy as jnp

from reconfig.models import closed_strip as cs
from reconfig.models.gingold_shell import element_node_lists, shell_element_terms

NU_RING = 0.373      # gives the paper's a and b in the narrow-strip limit (see the module docstring)
WT = 20.0            # width over thickness (supplement p. 2)


def shell_fold_angle(psi, phi, xp=np):
    """Fold angle about the bisector of a mitred corner that gives the paper's node rotation (psi, phi)."""
    return 2.0 * xp.arctan(xp.cos(0.5 * psi) * xp.tan(0.5 * phi))


def paper_fold_angle(psi, phi_s, xp=np):
    """Inverse of :func:`shell_fold_angle`."""
    return 2.0 * xp.arctan(xp.tan(0.5 * phi_s) / xp.cos(0.5 * psi))


def cells_per_side(N, n_w, W):
    """Cells per side for near-equilateral triangles (rows sqrt(3)/2 cell apart), rounded so that N M is a
    multiple of 4 (centre-line constraint nodes at u = U/4 and U/2)."""
    M0 = (1.0 / N) * np.sqrt(3.0) * n_w * W / 2.0
    cands = [M for M in range(max(2, int(M0) - 4), int(M0) + 6) if (N * M) % 4 == 0]
    return min(cands, key=lambda M: abs(M - M0))


def free_dof_plan(mesh, free):
    """Sparse-Hessian plan for a per-component free-dof mask (one unknown per pseudo-node)."""
    dof_id = -np.ones(free.size, int)
    dof_id[free.ravel()] = np.arange(free.sum())
    e6 = element_node_lists(mesh)
    lists = np.stack([np.where(e6 >= 0, dof_id[3 * np.maximum(e6, 0) + c], -1) for c in range(3)],
                     axis=2).reshape(len(e6), -1)
    return rj.plan_sparse_hessian([lists], int(free.sum()), dof=1)


class Ring:
    def __init__(self, kind: str, N: int, W: float = 100.0, n_w: int = 2, M: int | None = None,
                 nu: float = NU_RING, crease_factor: float = 100.0, start: str = "flat",
                 ghost_ratio: float = 1e-6):
        if kind not in ("creases", "kinks", "both"):
            raise ValueError(kind)
        if n_w % 2:
            raise ValueError("n_w must be even (centre-line constraint nodes)")
        self.kind, self.N, self.n_w, self.W, self.nu = kind, N, n_w, W, nu
        self.M = M = cells_per_side(N, n_w, W) if M is None else M
        if (N * M) % 4:
            raise ValueError("N M must be a multiple of 4")
        self.l = 1.0
        self.w = self.l / W
        self.t = self.w / WT
        self.E = 6.0 * (1.0 + nu) / (self.w * self.t ** 3)          # GJ = 1
        self.grid = g = cs.ring_grid(N, M, n_w, ghost=ghost_ratio > 0)
        self.ghost_ratio = ghost_ratio
        self.E_elem = self.E * np.where(g.ghost, ghost_ratio, 1.0)
        self.real = ~g.ghost
        self.U = U = N * M
        self.cell = self.l / U
        R = self.l / (2 * np.pi)
        n_ring = g.n_nodes
        ann = cs.annulus_layout(g, R, self.w)
        self.X_flat = np.zeros((n_ring, 3))
        self.X_flat[g.glue] = ann                                # flat annulus (creases at phi = 0)
        th = 2 * np.pi * g.u / U
        v = -0.5 * self.w + self.w * g.row / n_w
        self.X_band = np.zeros((n_ring, 3))
        self.X_band[g.glue] = np.stack([R * np.cos(th), R * np.sin(th), v], axis=1)   # cylinder band
        if kind == "creases":
            self._layout = lambda psi, xp: ann if xp is np else jnp.asarray(ann)
        else:
            self._layout = lambda psi, xp: cs.polygon_layout(g, self.l / N, self.w, psi, xp=xp)
        psi_ref = 0.0 if kind == "creases" else 2 * np.pi / N
        self.mesh = cs.closed_strip_mesh(self._layout(psi_ref, np), g, self.X_flat)
        # creases on the seams: rest angle on all seam hinges (ghost rows included, so that they stay unloaded),
        # rigid-crease penalty on the hinges of the strip
        self.crease_edges = [e for k in range(N) for e in g.seam_edges(k)]
        self.crease_slots = cs.edge_slots(self.mesh, self.crease_edges)
        all_slots = cs.edge_slots(self.mesh, [e for k in range(N) for e in g.seam_edges(k, ghost=True)])
        mask = np.zeros((self.mesh.n_elements, 3))
        mask[all_slots[:, 0], all_slots[:, 1]] = 1.0
        self.crease_mask = mask
        self.crease_hinges = self.crease_slots[::2]              # one slot per hinge
        D = self.E * self.t ** 3 / (12 * (1 - nu ** 2))
        self.k_crease = crease_factor * D * (self.w / n_w) / self.cell
        self.crease_factor = crease_factor
        # constraints (3-2-1) on centre-line nodes at u = 0, U/2, U/4 (same start positions for flat and band)
        X_start = self.X_flat if start == "flat" else self.X_band
        self.X_ref = X_start
        mid = n_w // 2

        def node(u):
            k = np.where((g.u == u) & (g.row == mid))[0]
            return int(g.glue[k[0]])

        p, q, r = node(0), node(U // 2), node(U // 4)
        free = np.ones((n_ring, 3), bool)
        free[p, :] = False
        free[q, 1:] = False
        free[r, 2] = False
        self.constrained = (p, q, r)
        self.free = free
        self.free_idx = np.where(free.ravel())[0]
        self.n_free = int(free.sum())
        self.plan = free_dof_plan(self.mesh, free)
        self._Xfix = jnp.asarray(X_start.ravel())
        self.centre = np.array([int(g.glue[k]) for k in np.where(g.row == mid)[0] if g.u[k] < U])
        self.centre = self.centre[np.argsort(g.u[(g.row == mid) & (g.u < U)])]
        self._build()

    # ------------------------------------------------------------------ energies
    def rest_mesh(self, psi, phi, xp=jnp):
        """The mesh with the rest shape for (psi, phi) in the paper's angles (radians), and the shell fold angle."""
        lay = self._layout(psi, xp)
        L, A, T = cs.rest_geometry(lay, self.grid.tris, xp=xp)
        if self.kind == "creases":
            phi_s = phi
        elif self.kind == "both":
            phi_s = shell_fold_angle(psi, phi, xp)
        else:
            phi_s = 0.0 * phi
        return cs.with_rest(self.mesh, L=L, area=A, Tij=T, Th0=phi_s * xp.asarray(self.crease_mask)), phi_s

    def full(self, x):
        return self._Xfix.at[self.free_idx].set(jnp.asarray(x)).reshape(-1, 3)

    def _build(self):
        E, nu, t = self.E_elem, self.nu, self.t
        hinges = self.crease_hinges
        k = self.k_crease
        rigid = self.kind != "kinks" and self.crease_factor > 0
        real = jnp.asarray(self.real, float)

        def parts_X(X, psi, phi):
            """(membrane of the strip, bending of the strip, crease penalty, ghost rows) at positions X."""
            mesh, phi_s = self.rest_mesh(psi, phi)
            em, eb = shell_element_terms(mesh, E, nu, t)(X)
            e_strip_m, e_strip_b = jnp.sum(real * em), jnp.sum(real * eb)
            e_ghost = jnp.sum((1.0 - real) * (em + eb))
            if rigid:
                th = cs.hinge_angles(self.mesh, X, hinges)
                ep = 0.5 * k * jnp.sum((th - phi_s) ** 2)
            else:
                ep = 0.0 * e_ghost
            return e_strip_m, e_strip_b, ep, e_ghost

        def parts(x, psi, phi):
            return parts_X(self.full(x), psi, phi)

        def energy(x, psi, phi):
            em, eb, ep, eg = parts(x, psi, phi)
            return em + eb + ep + eg

        def energy_scaled(x, psi, phi, s):
            """The energy with the membrane part of the strip scaled by s (a solver homotopy, paths.relax_homotopy)."""
            em, eb, ep, eg = parts(x, psi, phi)
            return s * em + eb + ep + eg

        self.parts_X = parts_X
        self.parts = jax.jit(parts)
        self.energy_scaled = energy_scaled
        self.energy = energy                       # E(x, psi, phi): shell + crease penalty
        self.E_total = jax.jit(energy)
        self.grad = jax.jit(jax.grad(energy))

    # ------------------------------------------------------------------ nodes, symmetry, gauge
    def node_at(self, u, row):
        """The ring node at layout position (u, row) (u taken modulo U)."""
        g = self.grid
        k = np.where((np.isclose(g.u % self.U, u % self.U)) & (g.row == row))[0]
        if not k.size:
            raise KeyError((u, row))
        return int(g.glue[k[0]])

    def shifted(self, X, sides: int = 1):
        """Positions relabelled by ``sides`` sides along the ring: the same shape, with every node taking the place
        of the node ``sides`` sides behind it. The rest shape is the same on every side, so a stationary shape stays
        stationary with the same energy and index (after :meth:`gauge`)."""
        g, U = self.grid, self.U
        X = np.asarray(X)
        out = np.empty_like(X)
        key = {(float(u % U), int(r)): int(n) for u, r, n in zip(g.u, g.row, g.glue)}
        for u, r, n in zip(g.u, g.row, g.glue):
            out[n] = X[key[(float((u - sides * self.M) % U), int(r))]]
        return out

    def gauge(self, X):
        """Rigid motion of X that satisfies the three point constraints (node p at its place, q on the x line
        through p, r at z = z_p), keeping the orientation nearest to the reference."""
        X = np.asarray(X, float)
        p, q, r = self.constrained
        Xr = self.X_ref
        Y = X - X[p]
        a = Y[q] / np.linalg.norm(Y[q])
        b = (Xr[q] - Xr[p]) / np.linalg.norm(Xr[q] - Xr[p])
        v, c = np.cross(a, b), float(a @ b)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        Rm = np.eye(3) + K + K @ K / (1 + c) if c > -1 + 1e-12 else np.diag([1.0, -1.0, -1.0])
        Y = Y @ Rm.T
        yr = Y[r] - (Y[r] @ b) * b                               # part of r across the p-q line
        tgt = (Xr[r] - Xr[p]) - ((Xr[r] - Xr[p]) @ b) * b
        ang = np.arctan2(np.cross(yr, tgt) @ b, yr @ tgt)
        K = np.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
        Rb = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
        return Y @ Rb.T + Xr[p]

    def folded_layout(self, psi, phi_s):
        """The open flat layout folded about the seams of the corners k = 1..N by the shell's fold angle phi_s
        (the part beyond each seam turning towards the side of the triangle normals), in the flat frame; with
        the gap between the last column and the first (zero when the folded strip closes)."""
        g = self.grid
        lay = np.asarray(self._layout(psi, np))
        seg = np.minimum(np.floor(g.u / self.M).astype(int), self.N - 1)
        seg[g.u == self.U] = self.N
        X = lay.copy()
        for k in range(self.N, 0, -1):                       # X_j = F_1 F_2 ... F_j L_j
            on = g.u == k * self.M
            p0, p1 = lay[on & (g.row == 0)][0], lay[on & (g.row == self.n_w)][0]
            a = (p1 - p0) / np.linalg.norm(p1 - p0)
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            Rk = np.eye(3) + np.sin(-phi_s) * K + (1 - np.cos(-phi_s)) * K @ K
            beyond = seg >= k
            X[beyond] = (X[beyond] - p0) @ Rk.T + p0
        gap = float(np.max(np.abs(X[g.u == self.U] - X[g.u == 0])))
        return X, gap

    def rigid_polygon(self, psi, turns):
        """The zero-energy closed polygon with kink psi on the curve tan^2(psi/2) + tan^2(phi/2) = tan^2(turns pi/N):
        returns (phi in the paper's convention, gauged ring positions, closure gap)."""
        t2 = np.tan(turns * np.pi / self.N) ** 2 - np.tan(psi / 2) ** 2
        if t2 < 0:
            raise ValueError("no closed rigid polygon with this kink angle and number of turns")
        phi = 2 * np.arctan(np.sqrt(t2))
        phi_s = float(shell_fold_angle(psi, phi)) if self.kind == "both" else 0.0
        X_lay, gap = self.folded_layout(psi, phi_s)
        X = np.zeros((self.grid.n_nodes, 3))
        X[self.grid.glue] = X_lay
        return float(phi), self.gauge(X), gap

    def held(self, fixed, X_fix, lam_coords=()):
        """Energy f(x, lam, psi, phi) with the coordinates ``fixed`` (mask (n, 3)) held at ``X_fix`` and the
        coordinates ``lam_coords`` (flat indices, a subset of ``fixed``) set to lam; with its Hessian plan."""
        free = ~np.asarray(fixed, bool)
        idx = jnp.asarray(np.where(free.ravel())[0])
        lam_i = jnp.asarray(np.asarray(lam_coords, int))
        X0 = jnp.asarray(np.asarray(X_fix, float).ravel())
        parts_X = self.parts_X

        def f(x, lam, psi, phi):
            X = X0.at[idx].set(x).at[lam_i].set(lam).reshape(-1, 3)
            em, eb, ep, eg = parts_X(X, psi, phi)
            return em + eb + ep + eg

        def full(x, lam):
            return X0.at[idx].set(jnp.asarray(x)).at[lam_i].set(lam).reshape(-1, 3)

        return f, full, free_dof_plan(self.mesh, free), np.asarray(idx)

    def shell_E(self, x, psi, phi):
        """The energy of the strip (membrane + bending), without the crease penalty and the ghost rows: the
        paper's E."""
        em, eb, _, _ = self.parts(jnp.asarray(x), jnp.float64(psi), jnp.float64(phi))
        return float(em + eb)

    def crease_energy(self, x, psi, phi):
        return float(self.parts(jnp.asarray(x), jnp.float64(psi), jnp.float64(phi))[2])

    def ghost_energy(self, x, psi, phi):
        return float(self.parts(jnp.asarray(x), jnp.float64(psi), jnp.float64(phi))[3])

    def crease_angles(self, x):
        """Dihedral angles of the crease hinges (radians)."""
        return np.asarray(cs.hinge_angles(self.mesh, self.full(x), self.crease_hinges))

    def x_of(self, X):
        return jnp.asarray(np.asarray(X).ravel()[self.free_idx])

    def centre_line(self, x):
        return np.asarray(self.full(x))[self.centre]

    # ------------------------------------------------------------------ Hessian tools
    def hessian(self, x, psi, phi):
        from reconfig.jax.hessian import sparse_hessian
        return sparse_hessian(self.energy, jnp.asarray(x), self.plan, (jnp.float64(psi), jnp.float64(phi)))

    def index(self, x, psi, phi, shift=0.0):
        from reconfig.jax.hessian import count_below
        return count_below(self.hessian(x, psi, phi), -shift)
