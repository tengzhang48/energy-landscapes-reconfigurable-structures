"""Finite-element consistency tests for the optional quadratic triangles."""
import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models.holey_lattice import HoleyLattice  # noqa: E402
from reconfig.models.plane_strain import beam_mesh, strain_energy as linear_energy  # noqa: E402
from reconfig.models.quadratic_plane_strain import (  # noqa: E402
    quadratic_mesh, reference_quadrature_jacobians, strain_energy)
from reconfig.jax import sparse_hessian, plan_sparse_hessian  # noqa: E402


def test_quadrature_affine_patch_and_rotation():
    linear = beam_mesh(length=7.0, thickness=2.0, nx=3, ny=2)
    mesh = quadratic_mesh(linear)
    assert np.allclose(reference_quadrature_jacobians(mesh), 1.0, atol=1e-14)
    assert np.allclose(mesh.quadrature_weights.sum(axis=0), mesh.area)
    F = np.array([[1.07, 0.12], [-0.025, 0.94]])
    from reconfig.models.quadratic_plane_strain import embed_linear_coordinates
    X = mesh.X0 @ F.T + np.array([2.0, -1.0])
    assert np.allclose(embed_linear_coordinates(mesh, X[:mesh.linear_n_nodes]), X)
    assert strain_energy(mesh, 0.4, 1.3)(jnp.asarray(X)) == pytest.approx(
        float(linear_energy(linear, 0.4, 1.3)(jnp.asarray(X))), abs=1e-11)
    theta = 0.37
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    rotated = mesh.X0 @ R.T + np.array([3.0, -2.0])
    assert abs(strain_energy(mesh, 0.4, 1.3)(jnp.asarray(rotated))) < 1e-11


def test_t6_full_gradient_sparse_hessian_and_inversion_guard():
    linear = beam_mesh(length=5.0, thickness=2.0, nx=2, ny=1, diagonal="alternate")
    mesh = quadratic_mesh(linear)
    energy = strain_energy(mesh, 0.3, 0.75)
    E = jax.jit(energy)
    X = mesh.X0.copy()
    rng = np.random.default_rng(21)
    X += 0.001 * rng.standard_normal(X.shape)
    x = jnp.asarray(X.ravel())
    assert np.isfinite(E(jnp.asarray(X)))
    assert np.isinf(E(jnp.asarray(mesh.X0 * np.array([0.0, 1.0]))))
    fun = lambda q: energy(q.reshape(-1, 2))
    direction = rng.standard_normal(x.size)
    direction /= np.linalg.norm(direction)
    h = 1e-6
    ad = float(jnp.dot(jax.jit(jax.grad(fun))(x), direction))
    fd = (fun(x + h * direction) - fun(x - h * direction)) / (2 * h)
    assert ad == pytest.approx(float(fd), rel=3e-6, abs=2e-7)
    dof = np.arange(x.size)
    lists = np.stack([dof[2 * mesh.triangles + c] for c in (0, 1)], axis=2).reshape(len(mesh.triangles), -1)
    plan = plan_sparse_hessian([lists], x.size, dof=1)
    Hs = sparse_hessian(fun, x, plan).toarray()
    Hd = np.asarray(jax.jit(jax.hessian(fun))(x))
    assert np.max(np.abs(Hs - Hd)) < 2e-7 * max(1.0, np.max(np.abs(Hd)))


def test_holey_t6_constraints_midsides_and_mixed_derivative():
    model = HoleyLattice(2.5, element="T6")
    x = model.initial(0.2)
    X = model.coordinates(x, 0.2)
    assert np.allclose(X[model.bottom], model.mesh.X0[model.bottom])
    assert np.ptp(X[model.top, 0] - model.mesh.X0[model.top, 0]) < 1e-13
    assert np.allclose(reference_quadrature_jacobians(model.mesh), 1.0, atol=1e-14)
    case = model.actuated(x, 0.2)
    xc = case.from_compression(x)
    h = 1e-5
    mixed = case.mixed_derivative(xc, 0.03)
    mixed_fd = (np.asarray(case._G(xc, 0.03 + h)) - np.asarray(case._G(xc, 0.03 - h))) / (2 * h)
    assert np.max(np.abs(mixed - mixed_fd)) < 2e-6 * max(1.0, np.max(np.abs(mixed)))
    rng = np.random.default_rng(18)
    base = HoleyLattice(2.5)
    seed = rng.standard_normal((base.mesh.n_nodes, 2))
    seed[base.bottom] = 0.0
    seed[base.top] = 0.0
    t3 = HoleyLattice(2.5, seed_mode=seed, seed_amplitude=0.01)
    t6 = HoleyLattice(2.5, element="T6", seed_interpolation="linear",
                     seed_mode=seed, seed_amplitude=0.01)
    assert np.allclose(t6.mesh.X0[:t6.mesh.linear_n_nodes], t3.mesh.X0)
    assert np.allclose(t6.mesh.triangles[:, :3], t3.mesh.triangles)
    assert np.allclose(t6.mesh.area, t3.mesh.area)
    assert np.allclose(reference_quadrature_jacobians(t6.mesh), 1.0, atol=1e-12)
    with pytest.raises(ValueError):
        HoleyLattice(2.5, element="unsupported")
