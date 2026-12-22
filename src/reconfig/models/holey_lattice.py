"""Plane-strain perforated lattice with global compression and embedded relative-Y control.

The constitutive energy is reused unchanged from :mod:`reconfig.models.plane_strain`.
Only mesh construction, boundary conditions and constraint adapters are new here.
Coordinates are in mm, moduli in MPa (N/mm^2), and energy is multiplied by the
out-of-plane depth so energies are N mm and conjugate reactions are N.

The bottom edge is fully supported. The top edge has prescribed Y and, by
default, one shared horizontal translation (a rigid loading plate). An
independent-top-X option is retained for the documented support comparison.
Embedded actuation controls only the difference of two central-hole Y positions;
their mean Y and both X positions remain unknown.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import jax
import jax.numpy as jnp

from . import plane_strain as ps
from .. import jax as _rj  # noqa: F401  (enable float64 before creating arrays)

A = 12.55
R = 5.46
L = H = 50.2
DEPTH = 40.0
MU = 0.049
NU = 0.48
LAM = 2.0 * MU * NU / (1.0 - 2.0 * NU)


def holey_mesh(mesh_size: float = 2.0, *, symmetric: bool = False, local_size=None) -> ps.TriMesh:
    """Triangulate the listed 3 by 3 lattice with three semicircles per side.

    Full disks are placed on the two vertical boundaries at the same three Y
    coordinates as the internal holes; the rectangular outer domain clips them
    to semicircles. ``mesh_size`` is Gmsh's maximum target edge length in mm.
    With ``symmetric=True``, mesh only the right half and mirror it explicitly;
    this avoids a spurious left/right imperfection from automatic triangulation.
    ``local_size`` specifies a maximum near-hole target through a distance
    field. The fine plateau extends by half the minimum ligament width; size
    transitions to ``mesh_size`` over three times that distance.
    Node tags are mapped deterministically to consecutive indices.
    """
    if mesh_size <= 0:
        raise ValueError("mesh_size must be positive")
    if local_size is not None and not 0 < local_size <= mesh_size:
        raise ValueError("local_size must be positive and no larger than mesh_size")
    try:
        import gmsh
    except ImportError as error:
        raise ImportError("holey_mesh makes its mesh with gmsh: python -m pip install gmsh") from error

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.35 * (local_size or mesh_size))
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.RandomFactor", 0.0)
        occ = gmsh.model.occ
        x_centres = (0.0, A) if symmetric else (-A, 0.0, A)
        side_x = (2 * A,) if symmetric else (-2 * A, 2 * A)
        outer = occ.addRectangle(0.0 if symmetric else -2 * A, -2 * A, 0.0,
                                 2 * A if symmetric else 4 * A, 4 * A)
        cutters = []
        for x in x_centres:
            for y in (-A, 0.0, A):
                cutters.append(occ.addDisk(x, y, 0.0, R, R))
        for x in side_x:
            for y in (-A, 0.0, A):
                cutters.append(occ.addDisk(x, y, 0.0, R, R))
        out, _ = occ.cut([(2, outer)], [(2, d) for d in cutters], removeObject=True, removeTool=True)
        occ.synchronize()
        surfaces = [tag for dim, tag in out if dim == 2]
        if len(surfaces) != 1:
            raise RuntimeError(f"the perforated domain has {len(surfaces)} surfaces, expected one")
        if local_size is not None:
            boundary = gmsh.model.getBoundary([(2, surfaces[0])], oriented=False)
            distance = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(distance, "CurvesList", [tag for dim, tag in boundary if dim == 1])
            gmsh.model.mesh.field.setNumber(distance, "Sampling", 100)
            threshold = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
            gmsh.model.mesh.field.setNumber(threshold, "SizeMin", local_size)
            gmsh.model.mesh.field.setNumber(threshold, "SizeMax", mesh_size)
            gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.5 * (A - 2 * R))
            gmsh.model.mesh.field.setNumber(threshold, "DistMax", 1.5 * (A - 2 * R))
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        element_tags, node_lists = gmsh.model.mesh.getElementsByType(2)
        if len(element_tags) == 0:
            raise RuntimeError("Gmsh produced no triangles")
        triangles_tag = np.asarray(node_lists, dtype=np.int64).reshape(-1)
        lookup = {int(tag): i for i, tag in enumerate(tags)}
        triangles = np.array([lookup[int(t)] for t in triangles_tag], dtype=int).reshape(-1, 3)
        X0 = np.asarray(xyz, float).reshape(-1, 3)[:, :2]
        P = X0[triangles]
        cross = ((P[:, 1] - P[:, 0])[:, 0] * (P[:, 2] - P[:, 0])[:, 1]
                 - (P[:, 1] - P[:, 0])[:, 1] * (P[:, 2] - P[:, 0])[:, 0])
        triangles[cross < 0] = triangles[cross < 0][:, [0, 2, 1]]
        if symmetric:
            on_axis = np.abs(X0[:, 0]) < 1e-10 * A
            axis_idx = np.flatnonzero(on_axis)
            right_idx = np.flatnonzero(~on_axis)
            na, nr = len(axis_idx), len(right_idx)
            if na < 2 or nr < 3:
                raise RuntimeError("half mesh lacks symmetry-axis or interior nodes")
            Xnew = np.concatenate([X0[axis_idx], X0[right_idx],
                                   X0[right_idx] * np.array([-1.0, 1.0])])
            mapped = np.empty(len(X0), int)
            mapped[axis_idx] = np.arange(na)
            mapped[right_idx] = na + np.arange(nr)
            mirrored = mapped.copy()
            mirrored[right_idx] = na + nr + np.arange(nr)
            right_triangles = mapped[triangles]
            left_triangles = mirrored[triangles][:, [0, 2, 1]]
            X0 = Xnew
            triangles = np.concatenate([right_triangles, left_triangles])
        mesh = ps.TriMesh(X0, triangles)
        exact_area = (4 * A) ** 2 - 12 * np.pi * R ** 2
        full_area = (4 * A) ** 2
        # The holes are inscribed polygons, so their chord boundaries remove
        # slightly less material than the exact circles. Equality with the
        # curved-domain area is a limit, not a valid finite-mesh identity.
        if not exact_area <= float(mesh.area.sum()) <= full_area:
            raise RuntimeError(f"mesh area {mesh.area.sum()} outside polygonal-domain bounds")
        return mesh
    finally:
        gmsh.finalize()


def _free_dof_plan(mesh: ps.TriMesh, free_idx: np.ndarray, *, top=None, top_control=None, aliases=()):
    from ..jax import plan_sparse_hessian

    n_dof = 2 * mesh.n_nodes
    dof_id = -np.ones(n_dof, int)
    dof_id[free_idx] = np.arange(len(free_idx))
    T = mesh.triangles
    lists = np.stack([dof_id[2 * T + c] for c in (0, 1)], axis=2).reshape(len(T), -1)
    if top is not None:
        # All eliminated top-X coordinates are affine in the representative
        # plate coordinate. Include that coordinate in every top element,
        # not just elements that contain the representative node itself.
        rep = dof_id[2 * int(top_control)]
        if rep < 0:
            raise ValueError("the top control coordinate must be free")
        for n in top:
            rows, verts = np.where(T == int(n))
            lists[rows, 2 * verts] = rep
    for eliminated, representative in aliases:
        eliminated, representative = int(eliminated), int(representative)
        rep = dof_id[representative]
        if dof_id[eliminated] >= 0 or rep < 0:
            raise ValueError("alias requires an eliminated source and a free representative")
        rows, verts = np.where(T == eliminated // 2)
        lists[rows, 2 * verts + eliminated % 2] = rep
    return plan_sparse_hessian([lists], len(free_idx), dof=1)


def _nearest(mesh: ps.TriMesh, point) -> int:
    return int(np.argmin(np.linalg.norm(mesh.X0 - np.asarray(point), axis=1)))


def _boundary(mesh: ps.TriMesh) -> tuple[np.ndarray, np.ndarray]:
    tol = 1e-7 * A
    bottom = np.flatnonzero(np.abs(mesh.X0[:, 1] + 2 * A) < tol)
    top = np.flatnonzero(np.abs(mesh.X0[:, 1] - 2 * A) < tol)
    if len(bottom) < 2 or len(top) < 2:
        raise RuntimeError("failed to identify both supported edges")
    return bottom, top


def _top_prescribed(mesh: ps.TriMesh, top: np.ndarray, fixed_idx: np.ndarray) -> np.ndarray:
    lookup = {int(dof): i for i, dof in enumerate(fixed_idx)}
    return np.array([lookup[2 * int(n) + 1] for n in top], dtype=int)


@dataclass
class CompressionSolution:
    x: np.ndarray
    ua: float
    energy: float
    grad_max: float
    iterations: int
    message: str


class HoleyLattice:
    """The globally supported perforated block under prescribed top Y compression."""

    def __init__(self, mesh_size: float = 2.0, *, seed_mode=None, seed_amplitude: float = 0.0,
                 depth: float = DEPTH, mu: float = MU, lam: float = LAM, top_mode: str = "shared",
                 symmetric_mesh: bool = True, local_size=None, element="T3", seed_interpolation="nodal"):
        element = str(element).upper()
        if element not in ("T3", "T6"):
            raise ValueError("element must be T3 (existing linear triangles) or T6 (quadratic triangles)")
        if seed_interpolation not in ("nodal", "linear") or (seed_interpolation == "linear" and element != "T6"):
            raise ValueError("seed_interpolation must be 'nodal', or 'linear' for straight-sided T6 elements")
        mesh = holey_mesh(mesh_size, symmetric=symmetric_mesh, local_size=local_size)
        if element == "T6":
            from .quadratic_plane_strain import quadratic_mesh
            mesh = quadratic_mesh(mesh)
        self.symmetric_mesh = symmetric_mesh
        self.local_size = local_size
        self.element = element
        self.seed_interpolation = seed_interpolation
        self.seed_amplitude = float(seed_amplitude)
        if self.seed_amplitude < 0:
            raise ValueError("seed_amplitude must be non-negative")
        if seed_mode is not None and element == "T6" and seed_interpolation == "linear":
            from .quadratic_plane_strain import quadratic_mesh
            if np.asarray(seed_mode).shape != (mesh.linear_n_nodes, 2):
                raise ValueError("linear T6 seed must be one displacement pair per linear-mesh vertex")
            linear = ps.TriMesh(mesh.X0[:mesh.linear_n_nodes], mesh.vertices.copy())
            mode = np.asarray(seed_mode, float)
            scale = np.max(np.linalg.norm(mode, axis=1))
            if scale == 0 and seed_amplitude:
                raise ValueError("a zero mode cannot seed the geometry")
            X0 = linear.X0 + (0.0 if scale == 0 else seed_amplitude / scale) * mode
            # Reconstruct midsides as averages of seeded corner coordinates.
            # The reference geometry and positive-area checks then match T3
            # exactly; only internal displacement interpolation is quadratic.
            mesh = quadratic_mesh(ps.TriMesh(X0, linear.triangles))
        elif seed_mode is not None:
            mode = np.asarray(seed_mode, float).reshape(mesh.n_nodes, 2)
            if seed_amplitude < 0:
                raise ValueError("seed_amplitude must be non-negative")
            scale = np.max(np.linalg.norm(mode, axis=1))
            if scale == 0 and seed_amplitude:
                raise ValueError("a zero mode cannot seed the geometry")
            X0 = mesh.X0 + (0.0 if scale == 0 else seed_amplitude / scale) * mode
            mesh = mesh.with_coordinates(X0) if element == "T6" else ps.TriMesh(X0, mesh.triangles.copy())
        self.mesh = mesh
        self.depth, self.mu, self.lam = float(depth), float(mu), float(lam)
        self.bottom, self.top = _boundary(mesh)
        if top_mode not in ("shared", "free"):
            raise ValueError("top_mode must be 'shared' or 'free'")
        self.top_mode = top_mode
        self.top_control = int(self.top[0])
        self._top_x_offsets = mesh.X0[self.top, 0] - mesh.X0[self.top_control, 0]
        self._top_x_dofs = jnp.asarray(2 * self.top)
        self._top_control_dof = 2 * self.top_control
        self.load_top = _nearest(mesh, (0.0, R))
        self.load_bottom = _nearest(mesh, (0.0, -R))
        free = np.ones(mesh.X0.shape, bool)
        free[self.bottom, :] = False
        free[self.top, 1] = False
        if top_mode == "shared":
            # One representative X coordinate is the loading plate's u_s.
            # Other top-X values follow it by fixed reference offsets.
            free[self.top, 0] = False
            free[self.top_control, 0] = True
        self.free = free
        self.free_idx = np.flatnonzero(free.ravel())
        self.fixed_idx = np.flatnonzero(~free.ravel())
        self.n_free = len(self.free_idx)
        self._top_fixed_pos = _top_prescribed(mesh, self.top, self.fixed_idx)
        self._X0 = jnp.asarray(mesh.X0.ravel())
        self._fi = jnp.asarray(self.free_idx)
        self._ci = jnp.asarray(self.fixed_idx)
        xc0 = mesh.X0.ravel()[self.fixed_idx]
        self._xc0 = jnp.asarray(xc0)
        top_y = jnp.asarray(mesh.X0[self.top, 1] - xc0[self._top_fixed_pos])
        self._top_y_offset = top_y
        if element == "T6":
            from .quadratic_plane_strain import strain_energy
            base = strain_energy(mesh, mu, lam)
        else:
            base = ps.strain_energy(mesh, mu, lam)

        def full_energy(X):
            return depth * base(X)

        def xc_of(ua):
            return self._xc0.at[self._top_fixed_pos].add(self._top_y_offset - ua)

        def energy(x, ua):
            X = self._X0.at[self._fi].set(x).at[self._ci].set(xc_of(ua))
            if top_mode == "shared":
                X = X.at[self._top_x_dofs].set(X[self._top_control_dof] + self._top_x_offsets)
            return full_energy(X.reshape(-1, 2))

        self.full_energy = full_energy
        self.energy = energy
        self.full_grad = jax.jit(jax.grad(full_energy))
        self._E = jax.jit(energy)
        self._G = jax.jit(jax.grad(energy, argnums=0))
        self._Fa = jax.jit(jax.grad(energy, argnums=1))

    def xc_of(self, ua: float) -> np.ndarray:
        return np.asarray(self._xc0.at[self._top_fixed_pos].add(self._top_y_offset - float(ua)))

    def coordinates(self, x, ua: float) -> np.ndarray:
        X = np.empty(2 * self.mesh.n_nodes)
        X[self.free_idx] = np.asarray(x)
        X[self.fixed_idx] = self.xc_of(ua)
        if self.top_mode == "shared":
            X[2 * self.top] = X[self._top_control_dof] + self._top_x_offsets
        return X.reshape(-1, 2)

    def initial(self, ua: float = 0.0) -> np.ndarray:
        """Uniform vertical compression as a start, with all free X coordinates fixed in reference."""
        X = self.mesh.X0.copy()
        X[:, 1] *= 1.0 - float(ua) / H
        X[self.bottom] = self.mesh.X0[self.bottom]
        X[self.top, 1] = self.mesh.X0[self.top, 1] - float(ua)
        return X.ravel()[self.free_idx]

    def energy_of(self, x, ua: float) -> float:
        return float(self._E(jnp.asarray(x), float(ua)))

    def grad_max(self, x, ua: float) -> float:
        return float(jnp.max(jnp.abs(self._G(jnp.asarray(x), float(ua)))))

    def axial_reaction(self, x, ua: float) -> float:
        """Compressive reaction conjugate to positive shortening ``ua`` (N)."""
        return float(self._Fa(jnp.asarray(x), float(ua)))

    def shear(self, x, ua: float) -> float:
        X = self.coordinates(x, ua)
        return float(np.mean(X[self.top, 0] - self.mesh.X0[self.top, 0]))

    def hessian_plan(self):
        top = self.top if self.top_mode == "shared" else None
        return _free_dof_plan(self.mesh, self.free_idx, top=top, top_control=self.top_control)

    def hessian(self, x, ua: float):
        from ..jax import sparse_hessian

        if not hasattr(self, "_cached_hessian_plan"):
            self._cached_hessian_plan = self.hessian_plan()
        return sparse_hessian(self.energy, jnp.asarray(x), self._cached_hessian_plan, args=(float(ua),))

    def mixed_derivative(self, x, ua: float = 0.0) -> np.ndarray:
        """Column d(grad_q E)/d(ua), for pseudo-arclength continuation."""
        _, col = jax.jvp(lambda u: self._G(x, u), (float(ua),), (1.0,))
        return np.asarray(col)

    def relax(self, x0, ua: float, *, gtol: float = 1e-7, max_iter: int = 50_000,
              max_step: float = 0.1) -> CompressionSolution:
        from ..jax import minimize

        r = minimize(self.energy, jnp.asarray(x0), args=(float(ua),), gtol=gtol,
                     max_step=max_step, max_iter=max_iter)
        return CompressionSolution(np.asarray(r.x), float(ua), float(r.energy), float(r.grad_max),
                                   int(r.iterations), r.message)

    def actuated(self, x_precompressed, ua: float) -> "ActuatedLattice":
        return ActuatedLattice(self, x_precompressed, ua)


class ActuatedLattice:
    """One pre-compressed state with relative-Y control of two central-hole nodes.

    Only the lower load point's Y coordinate is eliminated:
    ``y_bottom = y_top - separation_start - un``. Thus the pair's mean Y is a
    free unknown, as required, while positive ``un`` opens the pair.
    """

    def __init__(self, parent: HoleyLattice, x_precompressed, ua: float):
        self.parent = parent
        self.ua = float(ua)
        X0 = parent.coordinates(x_precompressed, ua)
        self.separation_start = float(X0[parent.load_top, 1] - X0[parent.load_bottom, 1])
        self.reference_state = X0
        mesh = parent.mesh
        free = parent.free.copy()
        free[parent.load_bottom, 1] = False
        self.free = free
        self.free_idx = np.flatnonzero(free.ravel())
        self.fixed_idx = np.flatnonzero(~free.ravel())
        self.n_free = len(self.free_idx)
        self._X0 = jnp.asarray(mesh.X0.ravel())
        self._fi = jnp.asarray(self.free_idx)
        self._ci = jnp.asarray(self.fixed_idx)
        self._top_load_dof = 2 * parent.load_top + 1
        self._bottom_load_dof = 2 * parent.load_bottom + 1
        base_xc = mesh.X0.ravel()[self.fixed_idx]
        # Values fixed at the supports override the mesh's rest coordinates.
        by_dof = {int(dof): i for i, dof in enumerate(self.fixed_idx)}
        for dof, value in zip(parent.fixed_idx, parent.xc_of(ua)):
            base_xc[by_dof[int(dof)]] = value
        self._xc = jnp.asarray(base_xc)

        def energy(x, un):
            X = self._X0.at[self._fi].set(x).at[self._ci].set(self._xc)
            if parent.top_mode == "shared":
                X = X.at[parent._top_x_dofs].set(X[parent._top_control_dof] + parent._top_x_offsets)
            X = X.at[self._bottom_load_dof].set(X[self._top_load_dof] - self.separation_start - un)
            return parent.full_energy(X.reshape(-1, 2))

        self.energy = energy
        self._E = jax.jit(energy)
        self._G = jax.jit(jax.grad(energy, argnums=0))
        self._F = jax.jit(jax.grad(energy, argnums=1))

    def coordinates(self, x, un: float = 0.0) -> np.ndarray:
        X = np.empty(2 * self.parent.mesh.n_nodes)
        X[self.free_idx] = np.asarray(x)
        X[self.fixed_idx] = np.asarray(self._xc)
        if self.parent.top_mode == "shared":
            X[2 * self.parent.top] = X[self.parent._top_control_dof] + self.parent._top_x_offsets
        X[self._bottom_load_dof] = X[self._top_load_dof] - self.separation_start - float(un)
        return X.reshape(-1, 2)

    def from_compression(self, x_precompressed) -> np.ndarray:
        X = self.parent.coordinates(x_precompressed, self.ua)
        return X.ravel()[self.free_idx]

    @property
    def initial(self) -> np.ndarray:
        return self.reference_state.ravel()[self.free_idx]

    def energy_of(self, x, un: float = 0.0) -> float:
        return float(self._E(jnp.asarray(x), float(un)))

    def grad_max(self, x, un: float = 0.0) -> float:
        return float(jnp.max(jnp.abs(self._G(jnp.asarray(x), float(un)))))

    def reaction(self, x, un: float = 0.0) -> float:
        return float(self._F(jnp.asarray(x), float(un)))

    def separation(self, x, un: float = 0.0) -> float:
        X = self.coordinates(x, un)
        return float(X[self.parent.load_top, 1] - X[self.parent.load_bottom, 1])

    def shear(self, x, un: float = 0.0) -> float:
        X = self.coordinates(x, un)
        p = self.parent
        return float(np.mean(X[p.top, 0] - p.mesh.X0[p.top, 0]))

    def hessian_plan(self):
        p = self.parent
        top = p.top if p.top_mode == "shared" else None
        aliases = ((self._bottom_load_dof, self._top_load_dof),)
        return _free_dof_plan(p.mesh, self.free_idx, top=top, top_control=p.top_control, aliases=aliases)

    def hessian(self, x, un: float = 0.0):
        from ..jax import sparse_hessian

        if not hasattr(self, "_cached_hessian_plan"):
            self._cached_hessian_plan = self.hessian_plan()
        return sparse_hessian(self.energy, jnp.asarray(x), self._cached_hessian_plan, args=(float(un),))

    def released_hessian(self, x, un: float = 0.0):
        """Hessian of unforced energy in (x, un), with actuation released.

        ``un`` is no longer prescribed: its equation is the already-existing
        reaction ``dE/dun = _F``. The mixed/second derivatives therefore
        extend the constrained Hessian by exactly one scalar degree of freedom.
        """
        from scipy import sparse as sp

        x = jnp.asarray(x)
        H = self.hessian(x, float(un)).tocsc()
        mixed = np.asarray(self.mixed_derivative(x, float(un)), dtype=np.float64)
        _, second = jax.jvp(lambda u: self._F(x, u), (float(un),), (1.0,))
        K = sp.bmat([[H, sp.csc_matrix(mixed[:, None])],
                     [sp.csc_matrix(mixed[None, :]), sp.csc_matrix([[float(second)]])]], format="csc")
        return ((K + K.T) * 0.5).tocsc()

    def mixed_derivative(self, x, un: float = 0.0) -> np.ndarray:
        """Column d(grad_q E)/d(un), for pseudo-arclength continuation."""
        g = jax.jit(jax.grad(self.energy, argnums=0))
        _, col = jax.jvp(lambda u: g(x, u), (float(un),), (1.0,))
        return np.asarray(col)

    def relax(self, x0, un: float, *, gtol: float = 1e-7, max_iter: int = 50_000,
              max_step: float = 0.05) -> CompressionSolution:
        from ..jax import minimize

        r = minimize(self.energy, jnp.asarray(x0), args=(float(un),), gtol=gtol,
                     max_step=max_step, max_iter=max_iter)
        return CompressionSolution(np.asarray(r.x), float(un), float(r.energy), float(r.grad_max),
                                   int(r.iterations), r.message)
