"""The Gingold discrete shell in JAX.

The discrete thin-shell model of Y. Gingold, A. Secord, J. Y. Han, E. Grinspun
and D. Zorin, "A Discrete Model for Inelastic Deformation of Thin Shells",
Media Research Lab, New York University, technical report, 21 August 2004
(https://cims.nyu.edu/gcl/papers/secord2004sds.pdf): a triangle shape operator
E_c = sum_i dphi_i / (2 A l_i) t_i (x) t_i built from the three hinge angles of
each triangle (their p. 5), used in Koiter's bending energy density
Y h^3 / (24 (1 - nu^2)) [(1 - nu) Tr(E_c^2) + nu (Tr E_c)^2], plus the standard
membrane energy with the constant strain of each triangle written in squared
edge-length changes (their p. 6). Here, as in the C++ ported, phi(theta) =
theta (the paper chose 2 tan(theta/2) for crumpling and fracture).

This module is a faithful port of our C++ shell implementation for LAMMPS
(by T. Zhang, not public), which
implements that elastic model; the elements below expand the energy into the
C++'s variables (B = 2 A Tr E_c, dth.C.dth = 4 A^2 Tr(E_c^2)).

Each element is a triangle with 6 nodes: the central triangle (i1, i2, i3) and
the outer vertex across each edge — i4 across the edge (i2, i3), i5 across
(i1, i3), i6 across (i1, i2); -1 on a boundary edge. With reference edge
lengths L_i, area A and edge cross products T_i . T_j (all from the initial
positions):

- **Membrane** (constant-strain triangle in squared edge-length changes
  s_i = l_i^2 - L_i^2):  E_m = (A/2) sum_ij a_ij s_i s_j  with a_ij from the
  reference T-vectors and Y_m = E t / (128 (1 - nu^2)) (Eqs. 2.29-2.36 of the
  source).
- **Bending** (hinge-averaged): hinge angles theta_h of the element's three
  edges (0 flat, +-pi folded; the sign convention of the source's
  ``compute_dihedral``), changes dth_h = theta_h - theta_h^0 - kappa0_h, and
  C_ij = (T_i.T_j)^2 / (L_i L_j):

      E_b = [alpha B^2 + beta dth.C.dth] / (4A),   B = sum_h dth_h L_h,
      alpha = E t^3 nu / (24 (1-nu^2)),  beta = E t^3 / (24 (1+nu)).

Every interior hinge is counted in both neighbouring elements.

The hinge angle is computed as ``atan2(rhat32.(n1 x n2), -(n1.n2))``, which is
exactly the angle the C++ branch logic returns: the branches amount to
sgn(r32.(n1 x n2)) * arccos(-(n1.n2)), and n1 x n2 is parallel to +-r32, so
the two never disagree for non-degenerate triangles (asserted in the tests
against a literal transcription of the C++). Degenerate triangles (a zero face
normal) are an error here; the C++ silently sets theta = 0.

Energies are JAX functions of the current node positions X (n, 3) in float64.
Forces and Hessians come from ``jax.grad`` / ``jax.hessian`` — gradients are
never hand-coded. Use :func:`element_node_lists` with
:func:`reconfig.jax.plan_sparse_hessian` for the exact sparse Hessian.
"""
from __future__ import annotations

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

# A fixed non-degenerate vertex quadruple used for boundary placeholders.
_PLACEHOLDER_QUAD = jnp.asarray([[0.5, 1.0, 0.0], [0.0, 0.0, 0.0],
                                 [1.0, 0.0, 0.0], [0.5, 1.0, 1.0]])


def _theta_of_vertices(P):
    """Hinge angles of vertex quadruples P (..., 4, 3): the C++ compute_dihedral.

    For each quadruple (v1, v2, v3, v4) the angle is between the planes
    (v1, v2, v3) and (v2, v3, v4) about the edge v2-v3; 0 when flat (v1 and v4
    on opposite sides of the edge), +-pi when folded onto itself, sign by
    r32 . (n1 x n2) — the convention of the C++ implementation.
    """
    v1, v2, v3, v4 = P[..., 0, :], P[..., 1, :], P[..., 2, :], P[..., 3, :]
    r12, r32, r34 = v1 - v2, v3 - v2, v3 - v4
    m1 = jnp.cross(r12, r32)
    m2 = jnp.cross(r32, r34)
    # Clamping keeps boundary placeholders (degenerate quadruples, masked out
    # by the caller with where) finite; for non-degenerate triangles the
    # clamp is a no-op. The C++ instead sets theta = 0 below 1e-20.
    m1 = m1 / jnp.maximum(jnp.linalg.norm(m1, axis=-1, keepdims=True), 1e-300)
    m2 = m2 / jnp.maximum(jnp.linalg.norm(m2, axis=-1, keepdims=True), 1e-300)
    n1, n2 = m1, m2
    b = jnp.sum(r32 * jnp.cross(n1, n2), axis=-1) \
        / jnp.maximum(jnp.linalg.norm(r32, axis=-1), 1e-300)
    c = -jnp.sum(n1 * n2, axis=-1)
    return jnp.arctan2(b, c)


def theta_cpp_literal(P):
    """Literal transcription of the C++ angle branches (for verification).

    ``P`` is a numpy (..., 4, 3) array of vertex quadruples. Only the angle,
    not the gradient; degenerate triangles return 0 as in the C++.
    """
    P = np.asarray(P, float)
    v1, v2, v3, v4 = P[..., 0, :], P[..., 1, :], P[..., 2, :], P[..., 3, :]
    r12, r32, r34 = v1 - v2, v3 - v2, v3 - v4
    m1, m2 = np.cross(r12, r32), np.cross(r32, r34)
    m1n, m2n = np.linalg.norm(m1, axis=-1), np.linalg.norm(m2, axis=-1)
    bad = (m1n < 1e-20) | (m2n < 1e-20)
    with np.errstate(invalid="ignore", divide="ignore"):
        n1 = m1 / np.where(bad, 1.0, m1n)[..., None]
        n2 = m2 / np.where(bad, 1.0, m2n)[..., None]
    crossn = np.cross(n1, n2)
    cn = np.linalg.norm(crossn, axis=-1)
    dotn = np.sum(n1 * n2, axis=-1)
    s = np.sum(r32 * crossn, axis=-1)
    theta = np.where(dotn > 0.0,
                     np.where(s > 0.0, np.pi - np.arcsin(np.minimum(cn, 1.0)),
                              -np.pi + np.arcsin(np.minimum(cn, 1.0))),
                     np.where(s > 0.0, np.arcsin(np.minimum(cn, 1.0)),
                              -np.arcsin(np.minimum(cn, 1.0))))
    return np.where(bad, 0.0, theta)


def grad_theta_cpp_literal(P):
    """Literal transcription of the C++ dihedral gradient (for verification)."""
    P = np.asarray(P, float)
    v1, v2, v3, v4 = P[..., 0, :], P[..., 1, :], P[..., 2, :], P[..., 3, :]
    r12, r32, r34 = v1 - v2, v3 - v2, v3 - v4
    m1, m2 = np.cross(r12, r32), np.cross(r32, r34)
    m1n, m2n = np.linalg.norm(m1, axis=-1), np.linalg.norm(m2, axis=-1)
    n1, n2 = m1 / m1n[..., None], m2 / m2n[..., None]
    r32n = np.linalg.norm(r32, axis=-1)
    r32_1, r32_2 = r32n / m1n, r32n / m2n
    p = np.sum(r12 * r32, axis=-1) / np.sum(r32 * r32, axis=-1)
    q = np.sum(r34 * r32, axis=-1) / np.sum(r32 * r32, axis=-1)
    g = np.empty(P.shape[:-2] + (4, 3))
    for d in range(3):
        d1 = r32_1 * n1[..., d]
        d4 = -r32_2 * n2[..., d]
        g[..., 0, d] = -d1
        g[..., 1, d] = -((p - 1.0) * d1 - q * d4)
        g[..., 2, d] = -((q - 1.0) * d4 - p * d1)
        g[..., 3, d] = -d4
    return g


class ShellMesh:
    """A shell mesh with everything the element energies need precomputed.

    Built from reference node positions ``X0`` (n, 3) and triangles (m, 3).
    Finds the outer vertex across each edge (-1 on the boundary) with the
    6-node ordering of the C++ (i4 across edge (i2, i3), i5 across (i1, i3),
    i6 across (i1, i2)), checks that triangle orientation is consistent
    (each interior edge traversed in opposite directions by its two
    triangles; manifold edges), and precomputes the reference quantities:
    edge lengths L (m, 3), areas A (m,), T-vectors' dot products
    (T11, T22, T33, T12, T13, T23) (m, 6) and rest hinge angles Th0 (m, 3;
    zero on boundary edges, as in the C++).
    """

    def __init__(self, X0, triangles):
        X0 = np.asarray(X0, float)
        triangles = np.asarray(triangles, int)
        if X0.ndim != 2 or X0.shape[1] != 3:
            raise ValueError("X0 must be (n, 3)")
        if triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError("triangles must be (m, 3)")
        if triangles.min() < 0 or triangles.max() >= len(X0):
            raise ValueError("triangle index out of range")

        # Reference geometry of the central triangles (as in the C++
        # compute_reference_geometry).
        X1, X2, X3 = X0[triangles[:, 0]], X0[triangles[:, 1]], X0[triangles[:, 2]]
        V32, V13, V21 = X3 - X2, X1 - X3, X2 - X1
        L = np.stack([np.linalg.norm(V32, axis=1),
                      np.linalg.norm(V13, axis=1),
                      np.linalg.norm(V21, axis=1)], axis=1)
        Nraw = np.cross(V21, V32)
        nn = np.linalg.norm(Nraw, axis=1)
        if np.any(nn < 1e-12):
            raise ValueError("degenerate (zero-area) triangle in the mesh")
        area = 0.5 * nn
        N = Nraw / nn[:, None]
        T = [np.cross(V32, N), np.cross(V13, N), np.cross(V21, N)]
        Tij = np.stack([np.sum(T[0] * T[0], axis=1), np.sum(T[1] * T[1], axis=1),
                        np.sum(T[2] * T[2], axis=1), np.sum(T[0] * T[1], axis=1),
                        np.sum(T[0] * T[2], axis=1), np.sum(T[1] * T[2], axis=1)], axis=1)

        # Outer vertices, with the orientation check (each interior edge is
        # traversed in opposite directions by its two triangles).
        adj: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for e, (a, b, c) in enumerate(triangles):
            for u, v, w, slot in ((b, c, a, 0), (c, a, b, 1), (a, b, c, 2)):
                adj.setdefault((min(u, v), max(u, v)), []).append((e, u, v, w, slot))
        outer = np.full((len(triangles), 3), -1, int)
        for (u, v), lst in adj.items():
            if len(lst) == 2:
                (e1, u1, v1, w1, s1), (e2, u2, v2, w2, s2) = lst
                if (u1, v1) != (v2, u2):
                    raise ValueError(f"orientation of triangles {e1} and {e2} is "
                                     "inconsistent (shared edge traversed the same way)")
                outer[e1, s1] = w2
                outer[e2, s2] = w1
            elif len(lst) > 2:
                raise ValueError(f"non-manifold edge {(u, v)}: {len(lst)} triangles")

        # Hinge vertex quadruples (v1, v2, v3, v4) of the C++: hinge h across
        # the edge opposite vertex h+1.
        i1, i2, i3 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        i4, i5, i6 = outer[:, 0], outer[:, 1], outer[:, 2]
        hv = np.stack([np.stack([i4, i3, i2, i1], axis=1),
                       np.stack([i5, i1, i3, i2], axis=1),
                       np.stack([i6, i2, i1, i3], axis=1)], axis=1)
        has_outer = outer >= 0
        P = X0[np.where(has_outer[..., None], hv, 0)]
        Th0 = np.where(has_outer, np.asarray(_theta_of_vertices(jnp.asarray(P))), 0.0)

        self.X0, self.triangles, self.outer = X0, triangles, outer
        self.L, self.area, self.Tij, self.Th0 = L, area, Tij, Th0
        self._hv = np.where(has_outer[..., None], hv, 0)
        self.has_outer = has_outer

    @property
    def n_nodes(self) -> int:
        return self.X0.shape[0]

    @property
    def n_elements(self) -> int:
        return self.triangles.shape[0]


def element_node_lists(mesh: ShellMesh) -> np.ndarray:
    """The (m, 6) node list of every element (i1..i6; -1 on a boundary edge).

    For :func:`reconfig.jax.plan_sparse_hessian`, which ignores entries < 0.
    """
    return np.concatenate([mesh.triangles, mesh.outer], axis=1)


def shell_element_terms(mesh: ShellMesh, E, nu, t, *, membrane=True, bending=True,
                        kappa0=None):
    """Element energies of the Gingold discrete shell.

    ``E``, ``nu``, ``t`` (Young's modulus, Poisson's ratio, thickness) are
    scalars or per-element arrays. ``kappa0`` is an optional (m, 3) additive
    offset to the rest hinge angles (spontaneous curvature). Returns a JAX
    function ``X -> (E_membrane (m,), E_bending (m,))``; a disabled part is
    zeros. With ``membrane=True, bending=True`` this is the energy of
    the C++ implementation element by element.
    """
    m = mesh.n_elements
    E = jnp.asarray(np.broadcast_to(np.asarray(E, float), (m,)))
    nu = jnp.asarray(np.broadcast_to(np.asarray(nu, float), (m,)))
    t = jnp.asarray(np.broadcast_to(np.asarray(t, float), (m,)))
    nu2, t3 = nu * nu, t * t * t
    alpha = E * t3 * nu / (24.0 * (1.0 - nu2))
    beta = E * t3 / (24.0 * (1.0 + nu))
    Ym = E * t / (128.0 * (1.0 - nu2))

    L = jnp.asarray(mesh.L)
    A = jnp.asarray(mesh.area)
    Tij = jnp.asarray(mesh.Tij)
    Th0 = jnp.asarray(mesh.Th0)
    has = jnp.asarray(mesh.has_outer, float)
    hv = jnp.asarray(mesh._hv)
    tri = jnp.asarray(mesh.triangles)
    L2 = L * L
    area2 = A * A

    T11, T22, T33, T12, T13, T23 = (Tij[:, k] for k in range(6))
    pref = Ym / (area2 * area2)
    aij = jnp.stack([(nu + 1) * T23 * T23 - (nu - 1) * T22 * T33,
                     (nu + 1) * T13 * T13 - (nu - 1) * T11 * T33,
                     (nu + 1) * T12 * T12 - (nu - 1) * T11 * T22,
                     (nu + 1) * T13 * T23 - (nu - 1) * T12 * T33,
                     (nu + 1) * T12 * T23 - (nu - 1) * T13 * T22,
                     (nu + 1) * T12 * T13 - (nu - 1) * T11 * T23], axis=1) * pref[:, None]
    C = jnp.stack([T11 * T11 / (L[:, 0] * L[:, 0]),
                   T22 * T22 / (L[:, 1] * L[:, 1]),
                   T33 * T33 / (L[:, 2] * L[:, 2]),
                   T12 * T12 / (L[:, 0] * L[:, 1]),
                   T13 * T13 / (L[:, 0] * L[:, 2]),
                   T23 * T23 / (L[:, 1] * L[:, 2])], axis=1)
    k0 = jnp.zeros((m, 3)) if kappa0 is None else jnp.asarray(np.asarray(kappa0, float))

    def terms(X):
        X = jnp.asarray(X)
        em = jnp.zeros(m)
        if membrane:
            x1, x2, x3 = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
            d23, d13, d12 = x2 - x3, x1 - x3, x1 - x2
            s = jnp.stack([jnp.sum(d23 * d23, axis=1),
                           jnp.sum(d13 * d13, axis=1),
                           jnp.sum(d12 * d12, axis=1)], axis=1) - L2
            c1 = aij[:, 0] * s[:, 0] + aij[:, 3] * s[:, 1] + aij[:, 4] * s[:, 2]
            c2 = aij[:, 3] * s[:, 0] + aij[:, 1] * s[:, 1] + aij[:, 5] * s[:, 2]
            c3 = aij[:, 4] * s[:, 0] + aij[:, 5] * s[:, 1] + aij[:, 2] * s[:, 2]
            em = 0.5 * A * (c1 * s[:, 0] + c2 * s[:, 1] + c3 * s[:, 2])
        eb = jnp.zeros(m)
        if bending:
            # Boundary placeholders: a fixed, non-degenerate quadruple, so the
            # hinge angle and its gradient stay finite before masking (the
            # C++ computes nothing there and uses theta = 0).
            P = X[hv]
            P = jnp.where(has[..., None, None] > 0.5, P, _PLACEHOLDER_QUAD)
            th = _theta_of_vertices(P)
            dth = jnp.where(has > 0.5, th - Th0, 0.0) - k0
            B = jnp.sum(dth * L, axis=1)
            q1 = C[:, 0] * dth[:, 0] + C[:, 3] * dth[:, 1] + C[:, 4] * dth[:, 2]
            q2 = C[:, 3] * dth[:, 0] + C[:, 1] * dth[:, 1] + C[:, 5] * dth[:, 2]
            q3 = C[:, 4] * dth[:, 0] + C[:, 5] * dth[:, 1] + C[:, 2] * dth[:, 2]
            eb = (alpha * B * B + beta * (dth[:, 0] * q1 + dth[:, 1] * q2 + dth[:, 2] * q3)) \
                / (4.0 * A)
        return em, eb

    return terms


def shell_energy_terms(mesh: ShellMesh, E, nu, t, *, membrane=True, bending=True,
                       kappa0=None):
    """The shell energy split: a JAX function ``X -> (E_membrane, E_bending)``."""
    elem = shell_element_terms(mesh, E, nu, t, membrane=membrane, bending=bending,
                               kappa0=kappa0)

    def terms(X):
        em, eb = elem(X)
        return jnp.sum(em), jnp.sum(eb)

    return terms


def shell_energy(mesh: ShellMesh, E, nu, t, *, membrane=True, bending=True, kappa0=None):
    """The total shell energy: a JAX function ``X -> scalar``.

    The same energy the C++ implementation reports (sum over all
    elements of the full element energies).
    """
    terms = shell_energy_terms(mesh, E, nu, t, membrane=membrane, bending=bending,
                               kappa0=kappa0)

    def energy(X):
        em, eb = terms(X)
        return em + eb

    return energy


def write_shell_elements(path, mesh: ShellMesh, E, nu, t):
    """Write the element file that the C++ implementation reads.

    Materials are the unique (E, nu, t) combinations; elements are 1-based
    with -1 for a boundary edge, as the C++ reader expects.
    """
    m = mesh.n_elements
    mats = np.column_stack([np.broadcast_to(np.asarray(E, float), (m,)),
                            np.broadcast_to(np.asarray(nu, float), (m,)),
                            np.broadcast_to(np.asarray(t, float), (m,))])
    uniq, inv = np.unique(mats, axis=0, return_inverse=True)
    lines = ["# shell element file (written by reconfig.models.gingold_shell)",
             f"Materials {len(uniq)}"]
    lines += [f"{k + 1} {r[0]:.17g} {r[1]:.17g} {r[2]:.17g}" for k, r in enumerate(uniq)]
    lines += [f"Elements {m}", "# id mat i1 i2 i3 i4 i5 i6"]
    e6 = element_node_lists(mesh)
    lines += [f"{e + 1} {inv[e] + 1} " + " ".join(str(int(v) + 1 if v >= 0 else -1) for v in e6[e])
              for e in range(m)]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_lammps_data(path, X, triangles=None, bonds=None, box_margin=1.0):
    """Write a LAMMPS data file (atom_style molecular, atoms + bonds, mass 1).

    ``X`` are the positions written out (typically the reference positions).
    Bonds (needed only for ghost communication in parallel; type 1, zero
    stiffness to be used with ``bond_style zero nocoeff``) come from the
    unique edges of ``triangles``, or from the given ``bonds`` (b, 2).
    """
    X = np.asarray(X, float)
    if triangles is not None:
        tris = np.asarray(triangles, int)
        edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]),
                        axis=1)
        bonds = np.unique(edges, axis=0)
    bonds = np.asarray(bonds, int).reshape(-1, 2)
    lo, hi = X.min(axis=0) - box_margin, X.max(axis=0) + box_margin
    lines = ["LAMMPS data file (written by reconfig.models.gingold_shell)", "",
             f"{len(X)} atoms", f"{len(bonds)} bonds", "", "1 atom types", "1 bond types", "",
             f"{lo[0]:.17g} {hi[0]:.17g} xlo xhi",
             f"{lo[1]:.17g} {hi[1]:.17g} ylo yhi",
             f"{lo[2]:.17g} {hi[2]:.17g} zlo zhi", "", "Masses", "", "1 1.0", "", "Atoms", ""]
    lines += [f"{i + 1} 1 1 {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}" for i, p in enumerate(X)]
    lines += ["", "Bonds", ""]
    lines += [f"{k + 1} 1 {int(a) + 1} {int(b) + 1}" for k, (a, b) in enumerate(bonds)]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
