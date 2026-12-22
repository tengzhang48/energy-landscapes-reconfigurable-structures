"""Fast checks of the plane-strain model (reconfig.models.plane_strain).

The full checks, with the authors' code and data, beam theory and mesh
refinement, are in verification/plane_strain/.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models.plane_strain import (ClampedBeam, beam_mesh, energy_density,  # noqa: E402
                                          plane_strain_modulus, strain_energy)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification" / "plane_strain"))
import authors_element as ae  # noqa: E402

MU, LAM, L, T = 1.0, 3.0, 100.0, 2.0


def W_closed(F):
    J = np.linalg.det(F)
    return 0.5 * MU * (np.sum(F ** 2) - 2) - MU * np.log(J) + 0.5 * LAM * np.log(J) ** 2


def _key(X, tris):
    """Triangles as sets of rounded vertex coordinates (independent of numbering)."""
    return {frozenset(tuple(np.round(X[n], 9)) for n in t) for t in tris}


def test_authors_mesh_layout():
    m = beam_mesh(L, T, 99, 4, "up")
    assert (m.n_nodes, len(m.triangles)) == (500, 792)
    assert np.all(m.area > 0) and abs(m.area.sum() - L * T) < 1e-9
    # every quad is cut from lower left to upper right (the authors' Abaqus mesh)
    P = m.X0[m.triangles]
    dx = np.ptp(P[:, :, 0], axis=1)
    assert np.allclose(dx, L / 99)
    for t in m.triangles[:8]:
        p = m.X0[t]
        lo = p[np.argmin(p[:, 0] + p[:, 1])]
        hi = p[np.argmax(p[:, 0] + p[:, 1])]
        assert hi[0] > lo[0] and hi[1] > lo[1]
    # half-turn symmetric, not mirror symmetric (the paper's "numerical bias", p. 8)
    k = _key(m.X0, m.triangles)
    assert _key(-m.X0, m.triangles) == k
    assert _key(m.X0 * [-1, 1], m.triangles) != k
    assert _key(m.X0 * [1, -1], m.triangles) != k
    # the mirror mesh and the checkerboard
    assert _key(m.X0 * [-1, 1], m.triangles) == _key(beam_mesh(L, T, 99, 4, "down").X0,
                                                      beam_mesh(L, T, 99, 4, "down").triangles)
    a = beam_mesh(L, T, 98, 4, "alternate")
    ka = _key(a.X0, a.triangles)
    assert _key(a.X0 * [-1, 1], a.triangles) == ka and _key(a.X0 * [1, -1], a.triangles) == ka


@pytest.mark.parametrize("F", [np.diag([1.1, 0.95]), np.array([[1.0, 0.37], [0.0, 1.0]]),
                               np.array([[0.9, -0.2], [0.3, 1.15]])])
def test_affine_deformation_closed_form(F):
    m = beam_mesh(L, T, 20, 2, "up")
    e = float(strain_energy(m, MU, LAM)(jnp.asarray(m.X0 @ F.T + 2.0)))
    assert e == pytest.approx(W_closed(F) * L * T, rel=1e-13)


def test_rigid_motion_has_zero_energy_and_force():
    m = beam_mesh(L, T, 20, 2, "up")
    th = 0.9
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    X = jnp.asarray(m.X0 @ R.T + np.array([4.0, -3.0]))
    E = strain_energy(m, MU, LAM)
    assert abs(float(E(X))) < 1e-12
    assert float(jnp.abs(jax.grad(E)(X)).max()) < 1e-12


def test_small_strain_limit_is_linear_elasticity():
    H = np.asarray(jax.hessian(lambda F: energy_density(F, MU, LAM))(jnp.eye(2))).reshape(4, 4)
    d = np.eye(2)
    C = (LAM * np.einsum("ij,kl->ijkl", d, d)
         + MU * (np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d))).reshape(4, 4)
    assert np.abs(H - C).max() < 1e-12
    assert plane_strain_modulus(MU, LAM) == pytest.approx(3.2)


def test_matches_the_authors_element():
    """Energy and complex-step force of the literal transcription of the authors' MATLAB element."""
    rng = np.random.default_rng(3)
    m = beam_mesh(4.0, 1.0, 4, 2, "up")
    X = m.X0 @ (np.eye(2) + 0.2 * rng.standard_normal((2, 2))).T + 0.03 * rng.standard_normal(m.X0.shape)
    E = strain_energy(m, MU, LAM)
    g = np.asarray(jax.grad(E)(jnp.asarray(X)))
    f = np.zeros_like(X)
    E_ref = 0.0
    for t in m.triangles:
        e, fe, _ = ae.element_energy_force_stiffness(X[t, 0], X[t, 1], m.X0[t, 0], m.X0[t, 1], MU, LAM,
                                                     hessian_true=0, dh=1e-20)
        E_ref += e
        np.add.at(f, (np.repeat(t, 2), np.tile([0, 1], 3)), fe)
    assert float(E(jnp.asarray(X))) == pytest.approx(E_ref, rel=1e-13)
    assert np.abs(-g - f).max() < 1e-12 * np.abs(f).max()


def test_gradient_matches_finite_differences():
    b = ClampedBeam(nx=30, ny=2)
    x0, xc = b.loading(0.01, phi_right=np.radians(5))
    rng = np.random.default_rng(0)
    x = x0 + 0.05 * rng.standard_normal(x0.size)
    v = rng.standard_normal(x.size)
    v /= np.linalg.norm(v)
    f = jax.jit(b.energy)
    h = 1e-5
    fd = (float(f(jnp.asarray(x + h * v), jnp.asarray(xc))) - float(f(jnp.asarray(x - h * v), jnp.asarray(xc)))) / (2 * h)
    ad = float(jnp.dot(jax.grad(b.energy)(jnp.asarray(x), jnp.asarray(xc)), jnp.asarray(v)))
    assert abs(fd - ad) <= 1e-6 * abs(ad)


def test_inverted_triangle_is_inadmissible():
    m = beam_mesh(L, T, 10, 2, "up")
    X = m.X0.copy()
    a, bb, c = m.triangles[0]
    X[c] = X[a] + 0.5 * (X[bb] - X[a]) - [0.0, 0.3]
    E = strain_energy(m, MU, LAM)
    assert np.isinf(float(E(jnp.asarray(X))))
    assert np.all(np.isfinite(np.asarray(jax.grad(E)(jnp.asarray(X)))))


def test_clamped_ends_compression_and_rotation():
    b = ClampedBeam()
    assert b.n_free == 980 and len(b.left) == len(b.right) == 5
    phi = np.radians(5.0)
    X = b.end_coordinates(0.01, phi_right=phi)
    R = X[b.right]
    # the right end moved by 1 mm, its centre stays on the axis, the section stays straight and rigid
    centre = R[np.argmin(np.abs(b.mesh.X0[b.right, 1]))]
    assert np.allclose(centre, [L / 2 - 1.0, 0.0])
    assert np.isclose(np.linalg.norm(R.max(0) - R.min(0)), T)
    d = R[-1] - R[0]                       # bottom to top of the section
    assert np.isclose(np.degrees(np.arctan2(d[0], d[1])), 5.0)   # top tilted to +x: clockwise
    assert np.allclose(X[b.left], b.mesh.X0[b.left])
    # about the top corner the end centre moves by (t/2) sin(phi) towards the other end
    Xt = b.end_coordinates(0.01, phi_right=phi, pivot="top")
    ct = Xt[b.right][np.argmin(np.abs(b.mesh.X0[b.right, 1]))]
    assert np.isclose(ct[0], L / 2 - 1.0 - 0.5 * T * np.sin(phi))
    # round trip of coordinates; energy of the unloaded beam is zero
    x, xc = b.loading(0.0)
    assert np.allclose(b.X_of(x, xc), b.mesh.X0)
    assert abs(float(b.energy(jnp.asarray(x), jnp.asarray(xc)))) < 1e-14


def test_hold_adds_prescribed_coordinates():
    b0 = ClampedBeam()
    n = b0.node_at(L / 198, 0.0)                        # the authors' node 56: x = +0.505 mm, mid-plane
    assert np.isclose(b0.mesh.X0[n, 0], 50 / 99) and b0.mesh.X0[n, 1] == 0.0
    b = ClampedBeam(hold=[(n, 1)])
    assert b.n_free == b0.n_free - 1 and not b.free[n, 1] and b.free[n, 0]
    xs = np.unique(b0.mesh.X0[:, 0])
    assert np.isclose(np.abs(xs).min(), 50 / 99)        # no node row at x = 0 on the 99 x 4 mesh
    row = b0.row(50 / 99)
    assert len(row) == 5 and np.allclose(b0.mesh.X0[row, 0], 50 / 99) and n in row


def test_linear_triangles_lock_in_bending_on_the_authors_mesh():
    """Regression of verification/plane_strain/check_bending.py: the 99 x 4 mesh deflects
    32.6 % less than beam theory under a uniform load (clamped at both ends)."""
    from scipy.sparse.linalg import splu
    b = ClampedBeam()
    x0, xc = b.loading(0.0)
    H = rj.sparse_hessian(b.energy, jnp.asarray(x0), b.hessian_plan(), args=(jnp.asarray(xc),))
    f = np.zeros((b.mesh.n_nodes, 2))
    np.add.at(f[:, 1], b.mesh.triangles.ravel(), np.repeat(-1e-9 * b.mesh.area / 3.0, 3))
    u = splu(H.tocsc()).solve(b.x_of(f))
    n = b.node_at(0.0, 0.0)
    w = (b.X_of(x0 + u, xc) - b.mesh.X0)[n, 1]
    x = b.mesh.X0[n, 0]
    q, EI, kGA = -1e-9 * T, plane_strain_modulus(MU, LAM) * T ** 3 / 12, 5 / 6 * MU * T
    w_theory = q * (x ** 2 - L ** 2 / 4) ** 2 / (24 * EI) + q * (L ** 2 / 4 - x ** 2) / (2 * kGA)
    assert w / w_theory == pytest.approx(0.6736, abs=5e-4)


def test_buckled_shape_on_the_authors_mesh():
    """1 % compression on the authors' mesh: a random start relaxes to a buckled shape with the
    energy of the authors' stored states (0.011286689375 mJ on their 9-digit node coordinates;
    0.01128668935 on exact coordinates) and no negative eigenvalue."""
    b = ClampedBeam()
    X = b.mesh.X0.copy()
    X[:, 0] = -L / 2 + (X[:, 0] + L / 2) * 0.99
    x0, xc = b.x_of(X), jnp.asarray(b.prescribed(X))
    x0 = x0 + 2e-3 * np.random.default_rng(0).standard_normal(x0.size)
    r = rj.minimize(b.energy, jnp.asarray(x0), args=(xc,), gtol=1e-8, max_step=0.5, max_iter=100_000)
    plan = b.hessian_plan()
    x, g, _ = rj.newton_refine(b.energy, r.x, plan, args=(xc,), gtol=1e-11)
    E = float(b.energy(jnp.asarray(x), xc))
    assert E == pytest.approx(0.01128668935, abs=1e-10)
    y_c = b.X_of(x, np.asarray(xc))[b.node_at(50 / 99, 0.0), 1]
    assert abs(abs(y_c) - 5.7086) < 5e-4                      # 5.708812 (up) or 5.708413 (down)
    w, _, index = rj.sparse_lowest_eigenvalues(rj.sparse_hessian(b.energy, jnp.asarray(x), plan, args=(xc,)), k=2)
    assert index == 0 and w[0] > 0
