"""Plane-strain linear triangles with a compressible neo-Hookean energy.

The energy density is that of Wan et al. (2024), Eq. 2.9, and of their MATLAB
code (``strain_energy_density`` in ``fem_tri_planestrain_Newton_Stable.m``):

    W(F) = mu/2 (tr F^T F - 2) - mu ln J + lambda/2 (ln J)^2,   J = det F,

with F the 2x2 deformation gradient (plane strain, F33 = 1). F is constant in a
linear triangle, so the element energy is W(F) times the reference area, which
is what the authors' one-point rule computes. The total is the energy per unit
out-of-plane depth: with mu in MPa and lengths in mm it is in N mm per mm, the
paper's mJ for a beam 1 mm deep.

At small strain W reduces to linear elasticity with Lame constants mu and
lambda. A beam bending in the plane then has the plane-strain modulus
E' = E / (1 - nu^2) = 4 mu (lambda + mu) / (lambda + 2 mu) (3.2 MPa for the
paper's mu = 1 MPa, lambda = 3 MPa).

A configuration in which a triangle is flat or inverted (J <= 0) has infinite
energy; the minimisers in :mod:`reconfig.jax` reject steps that reach it. The
gradient stays finite there.

Contents:

- :class:`TriMesh` and :func:`beam_mesh`: a rectangular beam split into
  triangles with the authors' pattern (every quad cut by the same diagonal);
- :func:`energy_density`, :func:`strain_energy`: the energy in jax.numpy;
- :class:`ClampedBeam`: the beam with clamped ends that are moved together
  (compression) and rotated, and optional extra prescribed coordinates (a node
  held by an indenter, a section held in place); its energy is a function of
  the free coordinates.

Reference: G. Wan, S. J. Avis, Z. Wang, X. Wang, H. Kusumaatmaja, T. Zhang,
J. Mech. Phys. Solids 183, 105503 (2024), Section 2.3 and Section 3.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import jax
import jax.numpy as jnp

from .. import jax as _rj  # noqa: F401  (turns on 64-bit JAX)


# ---------------------------------------------------------------------------
# Mesh
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TriMesh:
    """Reference coordinates ``X0`` (n, 2) and counter-clockwise ``triangles`` (m, 3)."""

    X0: np.ndarray
    triangles: np.ndarray
    area: np.ndarray = field(init=False, repr=False)
    grad: np.ndarray = field(init=False, repr=False)     # dN_a/dX_j, (m, 3, 2)

    def __post_init__(self):
        X0 = np.asarray(self.X0, float)
        T = np.asarray(self.triangles, int)
        P = X0[T]                                        # (m, 3, 2)
        e1, e2 = P[:, 0] - P[:, 2], P[:, 1] - P[:, 2]
        det = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]   # 2 x signed area
        if np.any(det <= 0):
            raise ValueError("triangles must be counter-clockwise with positive area")
        # N1 = xi1, N2 = xi2, N3 = 1 - xi1 - xi2 (as in the authors' code);
        # dN/dX = dN/dxi (dX/dxi)^-1 with dX/dxi = [e1 e2].
        inv = np.stack([np.stack([e2[:, 1], -e2[:, 0]], -1),
                        np.stack([-e1[:, 1], e1[:, 0]], -1)], 1) / det[:, None, None]
        dNdxi = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
        grad = np.einsum("ak,mkj->maj", dNdxi, inv)
        object.__setattr__(self, "X0", X0)
        object.__setattr__(self, "triangles", T)
        object.__setattr__(self, "area", 0.5 * det)
        object.__setattr__(self, "grad", grad)

    @property
    def n_nodes(self) -> int:
        return len(self.X0)


def beam_mesh(length: float = 100.0, thickness: float = 2.0, nx: int = 99, ny: int = 4,
              diagonal: str = "up") -> TriMesh:
    """A rectangular beam, centred at the origin, along x, cut into triangles.

    ``nx`` divisions along the length and ``ny`` through the thickness. Node
    ``i * (ny + 1) + j`` sits at x = -length/2 + i length/nx, y = -thickness/2
    + j thickness/ny. Each quad is cut by one diagonal:

    - ``"up"``: from lower left to upper right in every quad. This is the
      authors' mesh (their Abaqus file ``BuckleBeam_y1_Left_mesh4-50.inp``,
      99 x 4, beam along y there; rotated into this frame);
    - ``"down"``: from upper left to lower right in every quad (the mirror image);
    - ``"alternate"``: the two directions in a checkerboard; with nx and ny even
      this mesh is symmetric under both mirrors.

    The "up" and "down" meshes are symmetric under a half turn about the centre,
    but not under either mirror.
    """
    if diagonal not in ("up", "down", "alternate"):
        raise ValueError("diagonal must be 'up', 'down' or 'alternate'")
    xs = -0.5 * length + length * np.arange(nx + 1) / nx
    ys = -0.5 * thickness + thickness * np.arange(ny + 1) / ny
    X0 = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)

    def nid(i, j):
        return i * (ny + 1) + j

    tris = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            up = diagonal == "up" or (diagonal == "alternate" and (i + j) % 2 == 0)
            if up:          # diagonal a-c; the authors' vertex order
                tris += [(a, b, c), (c, d, a)]
            else:           # diagonal b-d
                tris += [(a, b, d), (b, c, d)]
    return TriMesh(X0, np.array(tris))


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------

def energy_density(F, mu, lam):
    """W(F) of Eq. 2.9 for F (..., 2, 2); infinite where det F <= 0."""
    J = F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
    ok = J > 0
    lnJ = jnp.log(jnp.where(ok, J, 1.0))
    I1 = jnp.sum(F ** 2, axis=(-2, -1))
    W = 0.5 * mu * (I1 - 2.0) - mu * lnJ + 0.5 * lam * lnJ ** 2
    return jnp.where(ok, W, jnp.inf)


def deformation_gradients(mesh: TriMesh, X):
    """F of every triangle for current coordinates X (n, 2): F_ij = sum_a x_ai dN_a/dX_j."""
    P = X[jnp.asarray(mesh.triangles)]                    # (m, 3, 2)
    return jnp.einsum("mai,maj->mij", P, jnp.asarray(mesh.grad))


def strain_energy(mesh: TriMesh, mu: float = 1.0, lam: float = 3.0):
    """The total energy X (n, 2) -> sum_e W(F_e) A_e, per unit depth (a JAX function)."""
    T = jnp.asarray(mesh.triangles)
    G = jnp.asarray(mesh.grad)
    A = jnp.asarray(mesh.area)

    def energy(X):
        F = jnp.einsum("mai,maj->mij", X[T], G)
        return jnp.sum(energy_density(F, mu, lam) * A)

    return energy


def element_energies(mesh: TriMesh, X, mu: float = 1.0, lam: float = 3.0):
    """Energy of each triangle (NumPy array)."""
    F = deformation_gradients(mesh, jnp.asarray(X))
    return np.asarray(energy_density(F, mu, lam) * jnp.asarray(mesh.area))


def plane_strain_modulus(mu: float, lam: float) -> float:
    """E' = E / (1 - nu^2) = 4 mu (lambda + mu) / (lambda + 2 mu)."""
    return 4.0 * mu * (lam + mu) / (lam + 2.0 * mu)


# ---------------------------------------------------------------------------
# The clamped beam
# ---------------------------------------------------------------------------

def _rotation(phi_cw: float) -> np.ndarray:
    """Rotation matrix for a clockwise rotation by ``phi_cw`` radians."""
    c, s = np.cos(phi_cw), np.sin(phi_cw)
    return np.array([[c, s], [-s, c]])


class ClampedBeam:
    """A beam with both ends clamped; the energy as a function of the free coordinates.

    All nodes of each end edge are prescribed in x and y, as in the authors'
    code. ``hold`` adds prescribed coordinates as a list of (node, component)
    pairs, component 0 = x, 1 = y: a node held by an indenter, or a section held
    in place. The free coordinates ``x`` are the entries of the nodal
    coordinates (n, 2), flattened, where ``free`` is True; the prescribed ones
    ``xc`` are the others, in the same order. Both are 1D float64 arrays.

    ``energy(x, xc)`` is a JAX function; pass ``xc`` as an argument (``args``
    in :func:`reconfig.jax.minimize`) so a change of loading does not
    recompile. :meth:`prescribed` gives ``xc`` for a compression and end
    rotations.
    """

    def __init__(self, nx: int = 99, ny: int = 4, length: float = 100.0, thickness: float = 2.0,
                 mu: float = 1.0, lam: float = 3.0, diagonal: str = "up", hold=()):
        self.length, self.thickness, self.mu, self.lam = length, thickness, mu, lam
        self.mesh = mesh = beam_mesh(length, thickness, nx, ny, diagonal)
        self.nx, self.ny, self.diagonal = nx, ny, diagonal
        X0 = mesh.X0
        tol = 1e-9 * length
        self.left = np.where(np.abs(X0[:, 0] + 0.5 * length) < tol)[0]
        self.right = np.where(np.abs(X0[:, 0] - 0.5 * length) < tol)[0]
        free = np.ones(X0.shape, bool)
        free[self.left] = False
        free[self.right] = False
        self.hold = [(int(n), int(c)) for n, c in hold]
        for n, c in self.hold:
            free[n, c] = False
        self.free = free
        self.free_idx = np.where(free.ravel())[0]
        self.fixed_idx = np.where(~free.ravel())[0]
        self.n_free = len(self.free_idx)
        base = strain_energy(mesh, mu, lam)
        fi, ci = jnp.asarray(self.free_idx), jnp.asarray(self.fixed_idx)
        X0f = jnp.asarray(X0.ravel())

        def energy(x, xc):
            return base(X0f.at[fi].set(x).at[ci].set(xc).reshape(-1, 2))

        self.energy = energy
        self.full_energy = base

    # -- nodes ----------------------------------------------------------------
    def node_at(self, x: float, y: float) -> int:
        """The node nearest to the reference point (x, y)."""
        return int(np.argmin(np.hypot(self.mesh.X0[:, 0] - x, self.mesh.X0[:, 1] - y)))

    def row(self, x: float) -> np.ndarray:
        """Nodes of the cross-section nearest to reference position x."""
        X0 = self.mesh.X0
        xs = np.unique(X0[:, 0])
        x_row = xs[np.argmin(np.abs(xs - x))]
        return np.where(X0[:, 0] == x_row)[0]

    # -- coordinates ----------------------------------------------------------
    def end_coordinates(self, strain: float = 0.0, phi_left: float = 0.0, phi_right: float = 0.0,
                        pivot: str = "centre") -> np.ndarray:
        """Nodal coordinates (n, 2) of the reference beam with the ends moved.

        The right end is moved by ``strain * length`` towards the left end (the
        authors' code moves one end), then each end section is rotated rigidly
        and clockwise by ``phi_left``, ``phi_right`` (radians) about its pivot:
        ``"centre"`` (the end's mid-thickness point), ``"top"`` or ``"bottom"``
        (the end's corner at y = +-thickness/2). Interior nodes keep their
        reference coordinates (a starting point, not an equilibrium).
        """
        X = self.mesh.X0.copy()
        X[self.right, 0] -= strain * self.length
        yp = {"centre": 0.0, "top": 0.5 * self.thickness, "bottom": -0.5 * self.thickness}[pivot]
        for nodes, phi in ((self.left, phi_left), (self.right, phi_right)):
            c = np.array([X[nodes, 0].mean(), yp])
            X[nodes] = c + (X[nodes] - c) @ _rotation(phi).T
        return X

    def prescribed(self, X) -> np.ndarray:
        """The prescribed coordinates ``xc`` taken from nodal coordinates X (n, 2)."""
        return np.asarray(X, float).ravel()[self.fixed_idx]

    def x_of(self, X) -> np.ndarray:
        """The free coordinates ``x`` of nodal coordinates X (n, 2)."""
        return np.asarray(X, float).ravel()[self.free_idx]

    def X_of(self, x, xc) -> np.ndarray:
        """Nodal coordinates (n, 2) from free and prescribed coordinates."""
        X = np.empty(2 * self.mesh.n_nodes)
        X[self.free_idx] = np.asarray(x)
        X[self.fixed_idx] = np.asarray(xc)
        return X.reshape(-1, 2)

    def loading(self, strain: float = 0.0, phi_left: float = 0.0, phi_right: float = 0.0,
                pivot: str = "centre"):
        """Starting free coordinates (the reference interior) and ``xc`` for a loading."""
        X = self.end_coordinates(strain, phi_left, phi_right, pivot)
        return self.x_of(X), self.prescribed(X)

    # -- sparse Hessian plan --------------------------------------------------
    def hessian_plan(self):
        """A :func:`reconfig.jax.plan_sparse_hessian` plan over the free coordinates
        (one unknown per pseudo-node, so mixed constraints work)."""
        from ..jax import plan_sparse_hessian
        dof_id = -np.ones(2 * self.mesh.n_nodes, int)
        dof_id[self.free_idx] = np.arange(self.n_free)
        T = self.mesh.triangles
        lists = np.stack([dof_id[2 * T + c] for c in (0, 1)], axis=2).reshape(len(T), 6)
        return plan_sparse_hessian([lists], self.n_free, dof=1)

    def bound(self, xc):
        """``energy`` with ``xc`` fixed: a function of ``x`` only, for methods
        that take ``energy(x)`` (a new function object, so it compiles anew)."""
        xc = jnp.asarray(xc)
        energy = self.energy
        return jax.jit(lambda x: energy(x, xc))
