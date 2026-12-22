"""Closed strips (rings) for the Gingold discrete shell, with the rest shape of an open flat strip.

A ring made by gluing the two ends of a flat strip is stress-free only if the
strip closes in its own plane. A strip with kinks of angle psi at N corners
closes flat only when N psi = 2 pi; otherwise the ring is frustrated and must
bend out of its plane, which is what makes it fold. The rest shape of such a
ring cannot be given as one set of closed node positions, but the shell does
not need one: its energy uses, for each triangle, the rest edge lengths, the
area and the products of the edge vectors, and, for each hinge, a rest
dihedral angle. Here these come from the open flat strip (the layout), while
the connectivity is closed: the last column of nodes of the layout is the
first column of the ring.

The triangles are near-equilateral, with one edge along the strip. The shape
operator of the Gingold shell (three hinge angles per triangle) gives the
exact energy of a uniform twist on equilateral triangles, but 3 to 5 times too
much on right-angled ones (the alternating-diagonal grid of a quad mesh);
cylindrical bending is exact on both (tests/test_closed_strip.py). A strip
twists everywhere when it folds, so the equilateral layout matters. Folds
(kinks, creases) need a straight line of edges across the strip: at the start
of every segment the grid has such a seam, bordered by two half-equilateral
triangles per row.

- :func:`ring_grid`: the triangles, the seams and the gluing of the ends;
- :func:`polygon_layout`: an open strip with straight sides and in-plane kinks
  (mitre joints: the seam of a corner lies on the bisector of the corner);
- :func:`annulus_layout`: a flat annulus (it closes by itself);
- :func:`closed_strip_mesh`: the :class:`ShellMesh` of the ring with the rest
  shape of the layout (the rest hinge angles of a flat layout are zero);
- :func:`edge_slots`, :func:`crease_kappa0`, :func:`hinge_angles`: creases as
  rest angles of chosen hinges. ``kappa0`` is set only in the slots of interior
  hinges: :func:`reconfig.models.gingold_shell.shell_element_terms` would also
  apply it in the slots of boundary edges, which are not hinges.
- :func:`rest_geometry`, :func:`with_rest`: the rest data as JAX arrays, so that
  a rest shape that depends on a control (a kink angle, a crease angle) can be
  differentiated with respect to it. ``shell_element_terms`` reads the rest
  data of the mesh with ``jnp.asarray``, so a copy of the mesh whose rest
  arrays are traced JAX arrays gives the shell's own energy as a function of
  the control (the rest hinge angles ``Th0`` act on interior hinges only).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

import jax.numpy as jnp

from .gingold_shell import ShellMesh, _theta_of_vertices

# The edge of each hinge slot (ShellMesh: i4 across (i2, i3), i5 across (i1, i3), i6 across (i1, i2)).
_SLOT_EDGE = ((1, 2), (0, 2), (0, 1))


@dataclass
class StripGrid:
    u: np.ndarray          # (n_layout,) position along the strip, in cells (0 .. n_seg M)
    row: np.ndarray        # (n_layout,) row across the strip (0 .. n_w; -1 and n_w + 1 for ghost rows)
    tris: np.ndarray       # (m, 3) counter-clockwise triangles, indices into the layout
    glue: np.ndarray       # (n_layout,) node of the ring (or of the open strip) of each layout node
    seams: list            # for each seam k (u = k M), its ring nodes from the first row to the last
    n_seg: int
    M: int
    n_w: int
    ghost: np.ndarray      # (m,) True for a triangle of a ghost row

    @property
    def n_nodes(self) -> int:
        return int(self.glue.max()) + 1

    def seam_edges(self, k: int, ghost: bool = False):
        """Edges of seam k between real rows (and, with ``ghost=True``, those into the ghost rows too)."""
        s = self.seams[k]
        g = 1 if (self.ghost.any() and not ghost) else 0
        return [(int(s[j]), int(s[j + 1])) for j in range(g, len(s) - 1 - g)]


def ring_grid(n_seg: int, M: int, n_w: int, closed: bool = True, ghost: bool = False) -> StripGrid:
    """Near-equilateral triangles on a strip of ``n_seg`` segments of ``M`` cells, ``n_w`` rows across.

    Rows alternate between two types: "integer" rows have nodes at u = 0, 1, ...,
    n_seg M; "half" rows at u = i + 1/2 and on the seams u = k M. The middle row
    (for even ``n_w``) is an integer row. Between two rows the triangles follow
    the nodes in order of u; at a seam the vertical edge joins the two rows, with
    a half-equilateral triangle on each side. With cells of length s and rows
    sqrt(3) s / 2 apart, all other triangles are equilateral.

    ``ghost=True`` adds one row outside each edge (rows -1 and n_w + 1), whose
    triangles are flagged in ``ghost``. Given a negligible stiffness, they make
    every edge of the strip a hinge whose angle the strip sets freely: the
    Gingold shell has no hinge on a boundary edge and acts as if its angle were
    zero, which is not the moment-free edge of a plate (on this grid a strip
    bent along its length has non-zero angles on the edges along it).
    """
    U = n_seg * M
    mid = n_w // 2
    first = -1 if ghost else 0
    rows_j = list(range(first, n_w + 1 - first))
    us, rows = [], []
    for j in rows_j:
        if (j - mid) % 2 == 0:
            u = np.arange(U + 1, dtype=float)
        else:
            u = np.union1d(np.arange(U) + 0.5, M * np.arange(n_seg + 1, dtype=float))
        us.append(u)
        rows.append(np.full(u.size, j))
    offs = np.concatenate([[0], np.cumsum([u.size for u in us])])
    tris, gh = [], []
    for jj in range(len(rows_j) - 1):
        j = rows_j[jj]
        A, B = us[jj], us[jj + 1]
        a_int = (j - mid) % 2 == 0
        is_ghost = j < 0 or j >= n_w
        a = b = 0
        while a < A.size - 1 or b < B.size - 1:
            ua = A[a + 1] if a < A.size - 1 else np.inf
            ub = B[b + 1] if b < B.size - 1 else np.inf
            if ua < ub or (ua == ub and a_int):
                tris.append((offs[jj] + a, offs[jj] + a + 1, offs[jj + 1] + b))
                a += 1
            else:
                tris.append((offs[jj] + a, offs[jj + 1] + b + 1, offs[jj + 1] + b))
                b += 1
            gh.append(is_ghost)
    u_all, row_all = np.concatenate(us), np.concatenate(rows)
    n_lay = u_all.size
    if closed:
        end = u_all == U
        glue = -np.ones(n_lay, int)
        glue[~end] = np.arange(int((~end).sum()))
        for jj in range(len(rows_j)):
            glue[offs[jj] + us[jj].size - 1] = glue[offs[jj]]          # u = U is u = 0
    else:
        glue = np.arange(n_lay)
    seams = []
    for k in range(n_seg + (0 if closed else 1)):
        seams.append(np.array([glue[offs[jj] + int(np.searchsorted(us[jj], k * M))]
                               for jj in range(len(rows_j))]))
    return StripGrid(u_all, row_all, np.asarray(tris, int), glue, seams, n_seg, M, n_w, np.asarray(gh, bool))


def polygon_layout(grid: StripGrid, side: float, width: float, psi, xp=np):
    """Open flat layout of a strip with straight sides and in-plane kinks (mitre joints).

    Each of the ``grid.n_seg`` sides has centre-line length ``side``; the
    centre line turns to the left by ``psi`` (radians, in [0, pi)) at every
    corner. The seam of corner k lies on the bisector of the corner, each node
    at the distance from the centre line of both neighbouring sides that its
    row has (the planform of a strip cut with a kink); in between, the nodes of
    a row are spaced evenly. Returns (n_layout, 3) positions with z = 0. ``xp``
    is ``numpy`` or ``jax.numpy`` (then ``psi`` may be traced).
    """
    n, M, n_w = grid.n_seg, grid.M, grid.n_w
    k = np.arange(n + 1)
    alpha = psi * k[:-1]                                         # direction of side k
    steps = side * xp.stack([xp.cos(alpha), xp.sin(alpha)], axis=1)
    P = xp.concatenate([xp.zeros((1, 2)), xp.cumsum(steps, axis=0)], axis=0)   # corners
    abar = psi * (k - 0.5)                                       # bisector direction at corner k
    nbar = xp.stack([-xp.sin(abar), xp.cos(abar)], axis=1) / xp.cos(0.5 * psi)
    v = -0.5 * width + width * grid.row / n_w
    seg = np.minimum(np.floor(grid.u / M).astype(int), n - 1)
    tau = (grid.u / M - seg)[:, None]
    c0 = P[seg] + v[:, None] * nbar[seg]
    c1 = P[seg + 1] + v[:, None] * nbar[seg + 1]
    XY = (1 - tau) * c0 + tau * c1
    return xp.concatenate([XY, xp.zeros((XY.shape[0], 1))], axis=1)


def annulus_layout(grid: StripGrid, radius: float, width: float):
    """A flat annulus with centre-line radius ``radius``, travelled counter-clockwise, the rows across the width
    from the outside (row 0) inwards. The layout closes: u = n_seg M is u = 0."""
    th = 2 * np.pi * grid.u / (grid.n_seg * grid.M)
    r = radius + 0.5 * width - width * grid.row / grid.n_w
    return np.stack([r * np.cos(th), r * np.sin(th), np.zeros_like(r)], axis=1)


def rest_geometry(layout, tris, xp=np):
    """Rest edge lengths L (m, 3), areas (m,) and edge-vector products Tij (m, 6)
    of the triangles ``tris`` of a flat (z = 0) ``layout``, in the order of
    :class:`ShellMesh`; ``xp`` is ``numpy`` or ``jax.numpy``."""
    X1, X2, X3 = layout[tris[:, 0], :2], layout[tris[:, 1], :2], layout[tris[:, 2], :2]
    V32, V13, V21 = X3 - X2, X1 - X3, X2 - X1

    def dot(a, b):
        return xp.sum(a * b, axis=1)

    L = xp.sqrt(xp.stack([dot(V32, V32), dot(V13, V13), dot(V21, V21)], axis=1))
    area = 0.5 * (V21[:, 0] * V32[:, 1] - V21[:, 1] * V32[:, 0])
    # T_i = V_i x N with N the unit normal: T_i . T_j = V_i . V_j for vectors in the plane.
    Tij = xp.stack([dot(V32, V32), dot(V13, V13), dot(V21, V21), dot(V32, V13), dot(V32, V21),
                    dot(V13, V21)], axis=1)
    return L, area, Tij


def with_rest(mesh: ShellMesh, *, L=None, area=None, Tij=None, Th0=None) -> ShellMesh:
    """A shallow copy of ``mesh`` with some rest arrays replaced (NumPy or JAX,
    possibly traced): pass it to the energies of :mod:`.gingold_shell` inside
    a JAX function of the control."""
    out = copy.copy(mesh)
    for name, val in (("L", L), ("area", area), ("Tij", Tij), ("Th0", Th0)):
        if val is not None:
            setattr(out, name, val)
    return out


def closed_strip_mesh(layout, grid: StripGrid, X_start) -> ShellMesh:
    """The ShellMesh of a ring with the rest shape of an open flat layout.

    ``layout`` (n_layout, 3) is the flat rest shape (z = 0) of the nodes of
    ``grid``. ``X_start`` (n_ring, 3) is any closed configuration of the ring
    with non-degenerate triangles (for example the circular ring); it builds the
    connectivity and becomes ``mesh.X0``, the usual starting point. The rest
    edge lengths, areas and edge-vector products of every triangle are then
    replaced by those of its copy in the layout, and the rest hinge angles by
    zero (the layout is flat). The ring has zero energy only if the layout
    closes in its plane.
    """
    layout = np.asarray(layout, float)
    if np.max(np.abs(layout[:, 2])) > 0.0:
        raise ValueError("the layout must be flat (z = 0)")
    mesh = ShellMesh(np.asarray(X_start, float), grid.glue[grid.tris])
    L, area, Tij = rest_geometry(layout, grid.tris)
    if np.any(area <= 1e-12 * np.max(L) ** 2):
        raise ValueError("a layout triangle is degenerate or clockwise")
    mesh.L, mesh.area, mesh.Tij = L, area, Tij
    mesh.Th0 = np.zeros_like(mesh.Th0)
    return mesh


def edge_slots(mesh: ShellMesh, edges) -> np.ndarray:
    """The (element, slot) pairs of the hinges on the given edges (node pairs).

    Every edge must be an interior edge (two triangles); both of its slots are
    returned, as rows (element, slot), in the order of ``edges``.
    """
    lookup = {}
    for e, tri in enumerate(mesh.triangles):
        for h, (p, q) in enumerate(_SLOT_EDGE):
            lookup.setdefault(frozenset((int(tri[p]), int(tri[q]))), []).append((e, h))
    out = []
    for a, b in edges:
        found = lookup.get(frozenset((int(a), int(b))), [])
        if len(found) != 2 or not all(mesh.has_outer[e, h] for e, h in found):
            raise ValueError(f"edge {(a, b)} is not an interior edge of the mesh")
        out += found
    return np.asarray(out, int)


def crease_kappa0(mesh: ShellMesh, edges, angles) -> np.ndarray:
    """``kappa0`` (m, 3) with rest angle offsets on the hinges of ``edges`` only.

    ``angles`` is one angle (radians) for all edges or one per edge. A
    positive angle folds the triangle beyond the hinge towards the side of the
    triangle normals. Slots of boundary edges stay zero.
    """
    angles = np.broadcast_to(np.asarray(angles, float), (len(edges),))
    k0 = np.zeros((mesh.n_elements, 3))
    slots = edge_slots(mesh, edges)
    k0[slots[:, 0], slots[:, 1]] = np.repeat(angles, 2)
    assert not np.any(k0[~mesh.has_outer]), "kappa0 on a boundary slot"
    return k0


def hinge_angles(mesh: ShellMesh, X, slots):
    """Dihedral angles (radians, 0 flat) of the hinges ``slots`` (rows element,
    slot) at positions ``X`` (n, 3); a JAX function of X."""
    slots = np.asarray(slots, int)
    hv = jnp.asarray(mesh._hv[slots[:, 0], slots[:, 1]])
    return _theta_of_vertices(jnp.asarray(X)[hv])
