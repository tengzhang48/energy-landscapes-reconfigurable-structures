"""Mesh generators for the Gingold discrete shell (:mod:`.gingold_shell`).

Every generator is seeded (same call, same mesh) and returns ``(X0,
triangles)`` with ``X0`` an (n, 3) array of reference positions and
``triangles`` an (m, 3) integer array of consistently oriented triangles
(counter-clockwise seen from +z for plates, outward for spheres).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay

S3 = np.sqrt(3.0)


def _orient(points: np.ndarray, tris: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Flip triangles so every normal points along ``up`` (one direction per triangle)."""
    n = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    bad = np.einsum("ij,ij->i", n, up) < 0.0
    tris = tris.copy()
    tris[bad] = tris[bad][:, [0, 2, 1]]
    return tris


def regular_plate(nx: int = 8, ny: int = 8, edge: float = 1.0):
    """A regular triangular lattice on a parallelogram (equilateral triangles).

    Node (i, j) is at ``(i + j/2, j sqrt(3)/2) * edge``; the domain is
    ``nx * edge`` by ``ny sqrt(3)/2 edge``. Triangles are counter-clockwise
    (normals along +z). Interior hinges all have an outer vertex.
    """
    pts = np.array([[i + 0.5 * j, S3 / 2 * j, 0.0]
                    for j in range(ny + 1) for i in range(nx + 1)]) * edge

    def idx(i, j):
        return i + (nx + 1) * j

    tris = []
    for j in range(ny):
        for i in range(nx):
            tris.append([idx(i, j), idx(i + 1, j), idx(i, j + 1)])
            tris.append([idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)])
    return pts, np.array(tris, int)


def square_plate(n: int = 8, L: float = 1.0):
    """An exact square [0, L]^2 split into two triangles per cell (right triangles).

    For benchmarks that need a clean square boundary; counter-clockwise.
    """
    g = np.linspace(0.0, L, n + 1)
    p = [(x, y, 0.0) for y in g for x in g]
    pts = np.array(p)

    def idx(i, j):
        return i + (n + 1) * j

    tris = []
    for j in range(n):
        for i in range(n):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i, j + 1), idx(i + 1, j + 1)
            tris.append([a, b, d])
            tris.append([a, d, c])
    return pts, np.array(tris, int)


def delaunay_plate(n: int = 8, jitter: float = 0.3, seed: int = 0, L: float = 1.0):
    """An irregular plate: a jittered (n+1) x (n+1) grid, triangulated by Delaunay.

    Interior nodes move by up to ``jitter`` half-spacings (seeded); boundary
    nodes stay on the exact square. Counter-clockwise.
    """
    rng = np.random.default_rng(seed)
    g = np.linspace(0.0, L, n + 1)
    h = g[1] - g[0]
    pts = np.array([[x, y, 0.0] for y in g for x in g])
    interior = np.array([(i != 0 and i != n and j != 0 and j != n)
                         for j in range(n + 1) for i in range(n + 1)], bool)
    jit = rng.uniform(-1.0, 1.0, pts.shape)
    pts[interior, :2] += jitter * 0.5 * h * jit[interior, :2]      # in-plane only
    tris = Delaunay(pts[:, :2]).simplices
    up = np.zeros((len(tris), 3))
    up[:, 2] = 1.0
    return pts, _orient(pts, tris, up)


def spherical_cap(R: float = 1.0, alpha: float = 0.5, n_rings: int = 4,
                  seed: int = 0, jitter: float = 0.3):
    """An irregular spherical cap of polar half-angle ``alpha`` (radians).

    Jittered polar rings of points (seeded) in the orthographic projection,
    Delaunay-triangulated there and lifted to the sphere; the rim (last ring)
    is an exact, evenly spaced circle. Outward orientation. The pole is at
    +z, so the rim lies at z = R cos(alpha).
    """
    rng = np.random.default_rng(seed)
    rho_max = R * np.sin(alpha)
    rings = [np.zeros((1, 2))]
    for k in range(1, n_rings + 1):
        nk = max(6, int(round(2 * np.pi * k)))
        ang = 2 * np.pi * np.arange(nk) / nk
        if k < n_rings:                                  # jitter interior rings
            ang = ang + jitter * 0.5 * (2 * np.pi / nk) * rng.uniform(-1.0, 1.0, nk)
        r = np.full(nk, rho_max * k / n_rings)
        if k < n_rings:
            r = r * (1.0 + jitter * 0.5 / n_rings * rng.uniform(-1.0, 1.0, nk))
        rings.append(np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1))
    p2 = np.concatenate(rings)
    tris = Delaunay(p2).simplices
    pts = np.column_stack([p2, np.sqrt(np.maximum(R * R - np.sum(p2 * p2, axis=1), 0.0))])
    return pts, _orient(pts, tris, pts[tris].mean(axis=1))


def icosphere(subdiv: int = 2, R: float = 1.0):
    """A closed sphere from a subdivided icosahedron, projected to radius ``R``.

    Nearly-equilateral triangles, outward orientation.
    """
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    v = np.array([[-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
                  [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
                  [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]], float)
    v = v / np.linalg.norm(v, axis=1)[:, None] * R
    faces = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                      [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                      [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], int)
    for _ in range(subdiv):
        verts = [p for p in v]
        cache: dict[tuple[int, int], int] = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                cache[key] = len(verts)
                verts.append(0.5 * (v[a] + v[b]))
            return cache[key]

        nxt = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nxt += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        v = np.array(verts, float)
        faces = np.array(nxt, int)
    v = v / np.linalg.norm(v, axis=1)[:, None] * R
    return v, _orient(v, faces, v[faces].mean(axis=1))


def cylinder_patch(R: float = 1.0, span: float = 1.0, nx: int = 6, ny: int = 6):
    """A regular triangulated patch of a cylinder (axis along z, free edges).

    The equilateral lattice of :func:`regular_plate` is developed onto the
    cylinder: the developed coordinate u in [0, R span] becomes the arc
    angle u / R about the z axis. Normals point inward (towards the axis);
    orientation is consistent.
    """
    a = R * span / nx
    u, vv = np.meshgrid(np.linspace(0.0, R * span, nx + 1),
                        np.linspace(0.0, ny * S3 / 2 * a, ny + 1), indexing="ij")

    def idx(i, j):
        return i + (nx + 1) * j

    tris = []
    for j in range(ny):
        for i in range(nx):
            tris.append([idx(i, j), idx(i, j + 1), idx(i + 1, j)])
            tris.append([idx(i + 1, j), idx(i, j + 1), idx(i + 1, j + 1)])
    th = u / R
    pts = np.column_stack([R * np.sin(th).ravel(), R * np.cos(th).ravel(), vv.ravel()])
    return pts, np.array(tris, int)
