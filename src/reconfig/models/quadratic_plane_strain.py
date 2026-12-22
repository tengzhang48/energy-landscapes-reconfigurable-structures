"""Six-node quadratic triangles for locking-resistant plane-strain elasticity.

This is a separate element implementation: the existing linear CST model in
``plane_strain.py`` is not modified. Straight-sided T6 elements retain positive
reference vertex areas and use seven-point (degree-five) quadrature for the
compressible neo-Hookean energy. Mid-side nodes are appended after the linear
mesh vertices, so a continuous displacement can be interpolated consistently.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import jax.numpy as jnp

from .. import jax as _rj  # noqa: F401  (enable float64)


@dataclass(frozen=True)
class QuadraticTriMesh:
    X0: np.ndarray
    triangles: np.ndarray  # (m, 6): corners, then edges (0,1), (1,2), (2,0)
    area: np.ndarray
    linear_grad: np.ndarray  # gradients of the three linear barycentric functions
    quadrature_grad: np.ndarray  # (q, m, 6, 2)
    quadrature_weights: np.ndarray  # (q, m), including reference area
    linear_n_nodes: int

    @classmethod
    def from_linear(cls, linear_mesh):
        return quadratic_mesh(linear_mesh)
    @property
    def n_nodes(self):
        return len(self.X0)

    # Aliases make mesh-agnostic checks straightforward without treating T6 as CST.
    @property
    def vertices(self):
        return self.triangles[:, :3]

    def with_coordinates(self, X0):
        return replace(self, X0=np.asarray(X0, float))

    @property
    def n_quadrature_points(self):
        return len(self.quadrature_weights)


def quadratic_mesh(linear_mesh) -> QuadraticTriMesh:
    """Put a midside node on every unique edge of a linear triangulation."""
    X = np.asarray(linear_mesh.X0, float)
    tri = np.asarray(linear_mesh.triangles, int)
    if tri.ndim != 2 or tri.shape[1] != 3:
        raise ValueError("quadratic_mesh requires a linear triangular mesh")
    midpoint_ids = {}
    midpoints = []

    def midpoint(a, b):
        key = tuple(sorted((int(a), int(b))))
        if key not in midpoint_ids:
            midpoint_ids[key] = len(X) + len(midpoints)
            midpoints.append(0.5 * (X[key[0]] + X[key[1]]))
        return midpoint_ids[key]

    edges = np.empty((len(tri), 3), int)
    for e, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        edges[:, e] = [midpoint(t[a], t[b]) for t in tri]
    X6 = np.concatenate([X, np.asarray(midpoints).reshape(-1, 2)])
    T6 = np.column_stack([tri, edges])
    area = np.asarray(linear_mesh.area, float)
    grad = np.asarray(linear_mesh.grad, float)

    # Barycentric weights sum to one. 7-point degree-five integration is used
    # instead of a point-collocation surrogate for the actual element energy.
    sqrt15 = np.sqrt(15.0)
    b1, b2 = (6 + sqrt15) / 21, (6 - sqrt15) / 21
    orbit1 = np.array([[b1, b1, 1 - 2 * b1], [1 - 2 * b1, b1, b1], [b1, 1 - 2 * b1, b1]])
    orbit2 = np.array([[b2, b2, 1 - 2 * b2], [1 - 2 * b2, b2, b2], [b2, 1 - 2 * b2, b2]])
    lambdas = np.vstack([[1 / 3, 1 / 3, 1 / 3], orbit1, orbit2])
    weights = np.array([9 / 40, *np.repeat((155 + sqrt15) / 1200, 3),
                        *np.repeat((155 - sqrt15) / 1200, 3)])
    D = np.empty((7, len(tri), 6, 2))
    for c in range(3):
        D[:, :, c, :] = (4 * lambdas[:, c] - 1)[:, None, None] * grad[None, :, c, :]
    for local, (a, b) in enumerate(((0, 1), (1, 2), (2, 0)), start=3):
        D[:, :, local, :] = 4 * (lambdas[:, a, None, None] * grad[None, :, b, :] +
                                lambdas[:, b, None, None] * grad[None, :, a, :])
    # Degree-five quadrature check: corner integrals 2*A/6-A/3 vanish;
    # midside functions have integral 4*A/12=A/3.
    shape = np.column_stack([lambdas * (2 * lambdas - 1),
                             4 * lambdas[:, 0] * lambdas[:, 1],
                             4 * lambdas[:, 1] * lambdas[:, 2],
                             4 * lambdas[:, 2] * lambdas[:, 0]])
    expected = np.concatenate([np.zeros(3), np.full(3, 1 / 3)])
    if not np.allclose(weights @ shape - expected, 0.0, atol=1e-14):
        raise RuntimeError("quadratic triangle quadrature weights are inconsistent")
    return QuadraticTriMesh(X6, T6, area, grad, D, weights[:, None] * area[None, :], len(X))


def deformation_gradients(mesh: QuadraticTriMesh, X):
    """Physical deformation gradients at all seven element quadrature points."""
    P = X[jnp.asarray(mesh.triangles)]
    return jnp.einsum("qmnd,mnc->qmcd", jnp.asarray(mesh.quadrature_grad), P)


def energy_density(F, mu, lam):
    """3-D compressible neo-Hookean W for plane strain (F33=1)."""
    J = F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
    positive = J > 0
    logJ = jnp.log(jnp.where(positive, J, 1.0))
    I1 = jnp.sum(F ** 2, axis=(-2, -1)) + 1.0
    W = 0.5 * mu * (I1 - 3.0) - mu * logJ + 0.5 * lam * logJ ** 2
    return jnp.where(positive, W, jnp.inf)


def strain_energy(mesh: QuadraticTriMesh, mu: float = 1.0, lam: float = 3.0):
    """Full displacement coordinates (n,2) -> strain energy per unit depth."""
    T = jnp.asarray(mesh.triangles)
    D = jnp.asarray(mesh.quadrature_grad)
    weights = jnp.asarray(mesh.quadrature_weights)

    def energy(X):
        P = X[T]
        F = jnp.einsum("qmnd,mnc->qmcd", D, P)
        return jnp.sum(energy_density(F, mu, lam) * weights)

    return energy


def embed_linear_coordinates(mesh: QuadraticTriMesh, linear_coordinates):
    """Embed a P1 current displacement/configuration in straight-sided T6.

    The corner nodes retain their values. Midside values are the paired corner
    averages, so an affine P1 displacement is reproduced without generating
    artificial quadratic deformation gradients.
    """
    Xfull = np.empty_like(mesh.X0)
    X = np.asarray(linear_coordinates, float)
    if X.shape != (mesh.linear_n_nodes, 2):
        raise ValueError(f"expected linear coordinates {(mesh.linear_n_nodes, 2)}, got {X.shape}")
    Xfull[:mesh.linear_n_nodes] = X
    corners = X[mesh.vertices]
    for local, (a, b) in enumerate(((0, 1), (1, 2), (2, 0)), start=3):
        Xfull[mesh.triangles[:, local]] = 0.5 * (corners[:, a] + corners[:, b])
    return Xfull


def reference_quadrature_jacobians(mesh: QuadraticTriMesh):
    """All reference J values should be the (constant) identity Jacobian."""
    F = np.asarray(deformation_gradients(mesh, jnp.asarray(mesh.X0)))
    J = F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
    return J
