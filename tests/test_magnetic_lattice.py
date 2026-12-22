"""Fast checks of the magnetic lattice model (reconfig.models.magnetic_lattice).

The checks against the authors' files and LAMMPS, and the bending and cantilever benchmarks,
are in verification/magnetic_lattice (they need the Zenodo record or take minutes).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import reconfig.jax  # noqa: E402,F401
import jax.numpy as jnp  # noqa: E402

from reconfig.models import magnetic_lattice as ml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification" / "magnetic_lattice"))
import transcription as tr  # noqa: E402

G, LAM, RHO = 7200.0, 72000.0, 20.0


def box(nx=3, ny=2, nz=2, h=(0.3, 0.3037, 0.3), jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    xs = [np.arange(n + 1) * hh for n, hh in zip((nx, ny, nz), h)]
    idx = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    X = np.array([(x, y, z) for x in xs[0] for y in xs[1] for z in xs[2]])
    X = X + jitter * rng.standard_normal(X.shape)
    H = np.array([[idx[i, j, k], idx[i + 1, j, k], idx[i + 1, j + 1, k], idx[i, j + 1, k],
                   idx[i, j, k + 1], idx[i + 1, j, k + 1], idx[i + 1, j + 1, k + 1], idx[i, j + 1, k + 1]]
                  for i in range(nx) for j in range(ny) for k in range(nz)])
    return X, H


@pytest.mark.parametrize("seed", range(20))
def test_element_matches_authors_matlab_and_cpp(seed):
    """Springs, masses, volume and int dN/dX of a randomly distorted element equal the literal
    transcription of the authors' MATLAB loop; the volume equals improper_octa's formula."""
    rng = np.random.default_rng(seed)
    Xe = (ml.CORNERS + 1) / 2 * 0.3 + 0.05 * rng.standard_normal((8, 3))
    ks, ms, ve, kme = tr.element_lattice(Xe[:, 0], Xe[:, 1], Xe[:, 2], RHO)
    L, Nm, gint, vol = (np.asarray(a)[0] for a in ml.element_integrals(Xe[None]))
    assert np.allclose([-L[a, b] for a, b in ml.PAIRS], ks, rtol=1e-12, atol=1e-14)
    assert np.allclose(RHO * Nm.sum(axis=1), ms, rtol=1e-12)
    assert np.allclose(gint, kme, rtol=1e-12, atol=1e-14)
    f, v_cpp = tr.improper_octa_force(Xe, G, LAM, 1.0)
    assert vol == pytest.approx(ve, rel=1e-12)
    assert vol == pytest.approx(v_cpp, rel=1e-12)          # the C++ volume formula is the Gauss integral of det J
    assert float(ml.hex_volumes(jnp.asarray(Xe), jnp.arange(8)[None])[0]) == pytest.approx(v_cpp, rel=1e-12)


def test_springs_equal_gauss_i1_and_patch_test():
    X, H = box(jitter=0.03)
    lat = ml.build_lattice(X, H, G, LAM, RHO)
    rng = np.random.default_rng(2)
    x = jnp.asarray(X @ (np.eye(3) + 0.2 * rng.standard_normal((3, 3))).T + 0.01 * rng.standard_normal(X.shape))
    assert float(lat.spring_energy(x)) == pytest.approx(float(lat.i1_energy_gauss(x)), rel=1e-12)
    # homogeneous deformation: lattice - 3G/2 V0 = V0 W(F)
    F = np.array([[1.2, 0.3, 0.0], [0.0, 0.9, 0.1], [0.05, 0.0, 1.1]])
    V0 = float(np.sum(lat.v0))
    J = np.linalg.det(F)
    W = 0.5 * G * (np.trace(F.T @ F) - 3) - G * np.log(J) + 0.5 * LAM * np.log(J) ** 2
    E = float(lat.elastic_energy(jnp.asarray(X @ F.T))) - 1.5 * G * V0
    assert E == pytest.approx(V0 * W, rel=1e-10)
    # rigid rotation: no force
    c, s = np.cos(0.8), np.sin(0.8)
    Rm = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    g = np.asarray(jax.grad(lat.elastic_energy)(jnp.asarray(X @ Rm.T)))
    assert np.abs(g).max() < 1e-8 * G


def test_magnetic_energy_of_rotated_strip():
    """Uniform remanence: rigidly rotated by psi, E = -b G V cos(theta_r + psi - phi)."""
    X, H = box(nx=6, ny=1, nz=2)
    lat = ml.build_lattice(X, H, G, LAM, RHO)
    V = float(np.sum(lat.v0))
    th, phi, b = 1.9, 0.4, 0.01
    c = lat.magnetic_coefficients(np.tile([np.cos(th), 0, np.sin(th)], (len(H), 1)))
    h = ml.field_vector(b, phi)
    assert abs(float(jnp.sum(c))) < 1e-9 * G
    for psi in (0.0, 0.7, 2.5):
        R = np.array([[np.cos(psi), 0, -np.sin(psi)], [0, 1, 0], [np.sin(psi), 0, np.cos(psi)]])
        E = float(ml.magnetic_energy(jnp.asarray(X @ R.T + 0.3), c, h))
        assert E == pytest.approx(-b * G * V * np.cos(th + psi - phi), rel=1e-12, abs=1e-12 * b * G * V)


def test_flat_pattern_acts_only_on_x_faces():
    """Uniform axial remanence: the magnetic coefficients vanish except on faces with an x normal."""
    X, H = box(nx=5, ny=1, nz=3)
    lat = ml.build_lattice(X, H, G, LAM, RHO)
    c = np.asarray(lat.magnetic_coefficients(np.tile([-1.0, 0, 0], (len(H), 1))))
    ends = np.isclose(X[:, 0], X[:, 0].min()) | np.isclose(X[:, 0], X[:, 0].max())
    assert np.abs(c[~ends]).max() < 1e-10 * G
    assert np.abs(c[ends]).max() > 1.0


def test_wall_and_gravity_against_lammps_formulas():
    z = np.array([-0.95, -0.9, -0.5, 0.2, 0.5])
    E_ref, F_ref = tr.wall_lj93(z, -1.0, 0.25, 0.10, 1.0)
    E = float(ml.wall_lj93_energy(jnp.asarray(z), -1.0, 0.25, 0.10, 1.0))
    F = -np.asarray(jax.grad(lambda zz: ml.wall_lj93_energy(zz, -1.0, 0.25, 0.10, 1.0))(jnp.asarray(z)))
    assert E == pytest.approx(E_ref.sum(), rel=1e-12)
    assert np.allclose(F, F_ref, rtol=1e-10, atol=1e-12)
    assert float(ml.wall_lj93_energy(jnp.asarray([-1.2, 0.0]), -1.0, 0.25, 0.10, 1.0)) == np.inf
    m = jnp.asarray([1.0, 2.0])
    assert float(ml.gravity_energy(jnp.asarray([0.5, -1.0]), m, 9.8e-4)) == pytest.approx(9.8e-4 * (0.5 - 2.0))


def test_gradient_matches_finite_differences():
    X, H = box(jitter=0.02, seed=3)
    lat = ml.build_lattice(X, H, G, LAM, RHO)
    c = lat.magnetic_coefficients(np.tile([0.3, 0.0, 0.954], (len(H), 1)))
    h = ml.field_vector(0.02, 1.1)
    m = lat.mass

    def E(x):
        x = x.reshape(-1, 3)
        return (lat.elastic_energy(x) + ml.magnetic_energy(x, c, h)
                + ml.wall_lj93_energy(x[:, 2], -0.08, 0.25, 0.1, 1.0) + ml.gravity_energy(x[:, 2], m, 9.8e-4))

    rng = np.random.default_rng(4)
    x0 = jnp.asarray((X @ np.diag([0.9, 1.05, 1.1]).T + 0.01 * rng.standard_normal(X.shape)).ravel())
    g = np.asarray(jax.grad(E)(x0))
    for _ in range(3):
        d = rng.standard_normal(x0.size)
        d /= np.linalg.norm(d)
        fd = (float(E(x0 + 1e-6 * d)) - float(E(x0 - 1e-6 * d))) / 2e-6
        assert fd == pytest.approx(float(g @ d), rel=1e-6)


def test_fewer_elements_across_width_same_energy():
    """Width-uniform deformation: one element across the width gives the energy of three."""
    E = {}
    for ny in (1, 3):
        X, H = box(nx=4, ny=ny, nz=2, h=(0.3, 0.9 / ny, 0.3))
        lat = ml.build_lattice(X, H, G, LAM, RHO)
        c = lat.magnetic_coefficients(np.tile([np.cos(2.0), 0, np.sin(2.0)], (len(H), 1)))
        x = X.copy()
        x[:, 0] = 0.8 * X[:, 0] - 0.2 * X[:, 2]
        x[:, 2] = X[:, 2] + 0.3 * X[:, 0] ** 2
        x[:, 1] = X[:, 1] * (1 + 0.05 * X[:, 0])
        xj = jnp.asarray(x)
        E[ny] = (float(lat.elastic_energy(xj)), float(ml.magnetic_energy(xj, c, ml.field_vector(0.01, 0.3))),
                 float(ml.gravity_energy(xj[:, 2], lat.mass, 9.8e-4)))
    assert np.allclose(E[1], E[3], rtol=1e-12)
