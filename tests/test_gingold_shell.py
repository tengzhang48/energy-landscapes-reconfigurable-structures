"""Checks of the Gingold discrete shell port (reconfig.models.gingold_shell).

The dihedral angle is checked against a literal transcription of the C++
branches (theta and its hand-coded gradient); energies against invariance,
finite differences and the continuum limit; the sparse Hessian against
jax.hessian and a dense eigenvalue count. LAMMPS comparisons are separate
(verification/gingold_shell, not part of pytest).
"""
import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models import meshes  # noqa: E402
from reconfig.models.gingold_shell import (ShellMesh, _theta_of_vertices,  # noqa: E402
                                       element_node_lists, grad_theta_cpp_literal,
                                       shell_element_terms, shell_energy,
                                       shell_energy_terms, theta_cpp_literal,
                                       write_shell_elements, write_lammps_data)

E, NU, T = 3.0, 0.3, 0.05
RNG = np.random.default_rng(20261102)


def _plate():
    X0, tris = meshes.regular_plate(5, 5)
    return ShellMesh(X0, tris)


def _cap():
    X0, tris = meshes.spherical_cap(R=2.0, alpha=0.45, n_rings=3, seed=3)
    return ShellMesh(X0, tris)


def _perturbed(mesh, amp=0.1, seed=0):
    edge = float(np.median(mesh.L))
    rng = np.random.default_rng(seed)
    return mesh.X0 + amp * edge * rng.standard_normal(mesh.X0.shape)


def _rot(rng):
    v = rng.standard_normal(3)
    v /= np.linalg.norm(v)
    th = 0.7 * rng.uniform()
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def test_theta_atan2_matches_cpp_branches():
    rng = np.random.default_rng(1)
    P = rng.standard_normal((400, 4, 3))
    # Flat and folded configurations on a grid of fold angles and orientations.
    for fold in np.linspace(-0.99 * np.pi, 0.99 * np.pi, 21):
        base = np.array([[0.4, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                         [0.6, np.cos(fold), np.sin(fold)]])
        P = np.concatenate([P, np.array([base @ _rot(rng).T + rng.standard_normal((1, 3))])])
    err = np.max(np.abs(_theta_of_vertices(jnp.asarray(P)) - theta_cpp_literal(P)))
    assert err < 1e-12


def test_cpp_gradient_is_the_gradient_of_the_cpp_angle():
    rng = np.random.default_rng(2)
    P = rng.standard_normal((50, 4, 3))
    g = np.asarray(jax.vmap(jax.jacobian(_theta_of_vertices))(jnp.asarray(P)))
    assert np.max(np.abs(g - grad_theta_cpp_literal(P))) < 1e-10


@pytest.mark.parametrize("mesh", [_plate(), _cap()])
@pytest.mark.parametrize("flags", [dict(membrane=True, bending=False),
                                   dict(membrane=False, bending=True),
                                   dict(membrane=True, bending=True)])
def test_energy_and_forces_vanish_at_the_reference(mesh, flags):
    energy = shell_energy(mesh, E, NU, T, **flags)
    em, eb = shell_energy_terms(mesh, E, NU, T, **flags)(jnp.asarray(mesh.X0))
    f = jax.grad(energy)(jnp.asarray(mesh.X0))
    scale = E * T * np.max(mesh.L) ** 2 * mesh.n_elements
    assert float(em + eb) <= 1e-12 * scale
    assert float(jnp.max(jnp.abs(f))) <= 1e-9 * scale / np.median(mesh.L)


@pytest.mark.parametrize("mesh", [_plate(), _cap()])
def test_rigid_motion_invariance(mesh):
    X = _perturbed(mesh)
    rng = np.random.default_rng(7)
    R, b = _rot(rng), rng.standard_normal(3)
    energy = shell_energy(mesh, E, NU, T)
    E0, E1 = energy(jnp.asarray(X)), energy(jnp.asarray(X @ R.T + b))
    assert float(E1) == pytest.approx(float(E0), rel=1e-12, abs=1e-12 * abs(float(E0)))
    f = np.asarray(jax.grad(energy)(jnp.asarray(X)))
    f1 = np.asarray(jax.grad(energy)(jnp.asarray(X @ R.T + b)))
    assert np.max(np.abs(f1 - f @ R.T)) <= 1e-9 * max(np.max(np.abs(f)), 1e-300)


@pytest.mark.parametrize("mesh", [_plate(), _cap()])
def test_forces_match_finite_differences(mesh):
    X = _perturbed(mesh)
    energy = shell_energy(mesh, E, NU, T)
    f = np.asarray(jax.grad(energy)(jnp.asarray(X)))
    rng = np.random.default_rng(11)
    v = rng.standard_normal(X.size)
    v /= np.linalg.norm(v)
    h = 1e-6 * float(np.median(mesh.L))
    fd = (float(energy(jnp.asarray(X + h * v.reshape(X.shape))))
          - float(energy(jnp.asarray(X - h * v.reshape(X.shape))))) / (2 * h)
    assert abs(fd - f.ravel() @ v) <= 1e-5 * abs(fd)


def test_terms_flags():
    mesh = _cap()
    X = _perturbed(mesh)
    em_only = shell_energy_terms(mesh, E, NU, T, membrane=True, bending=False)
    eb_only = shell_energy_terms(mesh, E, NU, T, membrane=False, bending=True)
    both = shell_energy_terms(mesh, E, NU, T)
    m1, b1 = em_only(jnp.asarray(X))
    m2, b2 = eb_only(jnp.asarray(X))
    m3, b3 = both(jnp.asarray(X))
    assert float(b1) == 0.0 and float(m2) == 0.0
    assert float(m3) == pytest.approx(float(m1), rel=1e-12)
    assert float(b3) == pytest.approx(float(b2), rel=1e-12)


def test_energy_matches_a_literal_transcription_of_the_cpp_loop():
    """Independent numpy transcription of the C++ element loop (energy only)."""
    mesh = _cap()
    X = _perturbed(mesh, seed=17)
    rng = np.random.default_rng(23)
    kappa0 = 0.05 * rng.standard_normal((mesh.n_elements, 3))
    em, eb = shell_element_terms(mesh, E, NU, T, kappa0=kappa0)(jnp.asarray(X))

    Ym = E * T / (128.0 * (1.0 - NU ** 2))
    alpha = E * T ** 3 * NU / (24.0 * (1.0 - NU ** 2))
    beta = E * T ** 3 / (24.0 * (1.0 + NU))
    em_ref, eb_ref = 0.0, 0.0
    for e in range(mesh.n_elements):
        i1, i2, i3 = mesh.triangles[e]
        x1, x2, x3 = X[i1], X[i2], X[i3]
        d23, d13, d12 = x2 - x3, x1 - x3, x1 - x2
        s = [d23 @ d23 - mesh.L[e, 0] ** 2, d13 @ d13 - mesh.L[e, 1] ** 2,
             d12 @ d12 - mesh.L[e, 2] ** 2]
        A4 = mesh.area[e] ** 4
        T11, T22, T33, T12, T13, T23 = mesh.Tij[e]
        u = Ym / A4
        a = [u * ((NU + 1) * T23 ** 2 - (NU - 1) * T22 * T33),
             u * ((NU + 1) * T13 ** 2 - (NU - 1) * T11 * T33),
             u * ((NU + 1) * T12 ** 2 - (NU - 1) * T11 * T22),
             u * ((NU + 1) * T13 * T23 - (NU - 1) * T12 * T33),
             u * ((NU + 1) * T12 * T23 - (NU - 1) * T13 * T22),
             u * ((NU + 1) * T12 * T13 - (NU - 1) * T11 * T23)]
        c1 = a[0] * s[0] + a[3] * s[1] + a[4] * s[2]
        c2 = a[3] * s[0] + a[1] * s[1] + a[5] * s[2]
        c3 = a[4] * s[0] + a[5] * s[1] + a[2] * s[2]
        em_ref += 0.5 * mesh.area[e] * (c1 * s[0] + c2 * s[1] + c3 * s[2])
        th = theta_cpp_literal(X[mesh._hv[e]]) if mesh.has_outer[e].any() else np.zeros(3)
        dth = np.where(mesh.has_outer[e], th - mesh.Th0[e], 0.0) - kappa0[e]
        L = mesh.L[e]
        C = np.array([[T11 ** 2 / L[0] ** 2, T12 ** 2 / (L[0] * L[1]), T13 ** 2 / (L[0] * L[2])],
                      [T12 ** 2 / (L[0] * L[1]), T22 ** 2 / L[1] ** 2, T23 ** 2 / (L[1] * L[2])],
                      [T13 ** 2 / (L[0] * L[2]), T23 ** 2 / (L[1] * L[2]), T33 ** 2 / L[2] ** 2]])
        B = dth @ L
        eb_ref += (alpha * B ** 2 + beta * dth @ C @ dth) / (4.0 * mesh.area[e])
    assert float(em.sum()) == pytest.approx(em_ref, rel=1e-12)
    assert float(eb.sum()) == pytest.approx(eb_ref, rel=1e-12)


def test_element_energies_sum_to_the_total():
    mesh = _cap()
    X = jnp.asarray(_perturbed(mesh))
    elem = shell_element_terms(mesh, E, NU, T)
    em, eb = elem(X)
    total = shell_energy(mesh, E, NU, T)(X)
    assert float(total) == pytest.approx(float(em.sum() + eb.sum()), rel=1e-12)


def test_orientation_is_checked():
    X0, tris = meshes.regular_plate(4, 4)
    tris[3] = tris[3][[0, 2, 1]]                       # flip one triangle
    with pytest.raises(ValueError, match="orientation"):
        ShellMesh(X0, tris)


def test_hessian_sparse_matches_jax_and_inertia():
    mesh = _cap()
    X = _perturbed(mesh, seed=5)
    energy = shell_energy(mesh, E, NU, T)

    def e_flat(x):
        return energy(x.reshape(-1, 3))

    plan = rj.plan_sparse_hessian([element_node_lists(mesh)], mesh.n_nodes)
    H = rj.SparseHessian(e_flat, plan, backend="scipy")
    x = jnp.asarray(X.ravel())
    Hs = H.matrix(x).toarray()
    Hd = np.asarray(jax.hessian(e_flat)(x))
    assert np.max(np.abs(Hd - Hs)) <= 1e-10 * np.max(np.abs(Hd))
    # The free shell has three eigenvalues that are zero to round-off (rigid translations), so a count
    # at exactly zero is decided by round-off. Compare the counts on both sides of zero instead.
    w = np.linalg.eigvalsh(Hd)
    scale = np.max(np.abs(w))
    assert int(np.sum(np.abs(w) < 1e-9 * scale)) == 3
    for shift in (-1e-7 * scale, 1e-7 * scale):
        assert H.count_below(x, shift) == int(np.sum(w < shift))


def test_continuum_limit_membrane_and_bending():
    # Uniform uniaxial strain on a regular lattice: w = Y2D eps^2 / (2(1-nu^2)).
    mesh = ShellMesh(*meshes.regular_plate(6, 6))
    Y2D = E * T
    eps = 1e-4
    X = mesh.X0 @ np.diag([1 + eps, 1.0, 1.0]).T
    em, _ = shell_element_terms(mesh, E, NU, T, bending=False)(jnp.asarray(X))
    w = float(em.sum()) / mesh.area.sum()
    assert w == pytest.approx(0.5 * Y2D / (1 - NU ** 2) * eps ** 2, rel=2e-2)

    # Cylindrical curvature, bending only: w = (D/2) kappa^2 with
    # D = E t^3 / (12 (1 - nu^2)).
    kap = 2e-3
    mesh = ShellMesh(*meshes.regular_plate(10, 10))
    X = mesh.X0.copy()
    X[:, 2] = 0.5 * kap * X[:, 0] ** 2
    X[:, 0] -= X[:, 0].mean()
    elem = shell_element_terms(mesh, E, NU, T, membrane=False)
    _, eb = elem(jnp.asarray(X))
    interior = mesh.has_outer.all(axis=1) & (
        np.linalg.norm(mesh.X0[mesh.triangles].mean(axis=1)[:, :2], axis=1) < 3.0)
    w = float(eb[interior].sum()) / mesh.area[interior].sum()
    D = E * T ** 3 / (12 * (1 - NU ** 2))
    assert w == pytest.approx(0.5 * D * kap ** 2, rel=5e-2)


def test_writers(tmp_path):
    mesh = _cap()
    write_shell_elements(tmp_path / "m.elements", mesh, E, NU, T)
    write_lammps_data(tmp_path / "m.data", mesh.X0, triangles=mesh.triangles)
    el = (tmp_path / "m.elements").read_text().splitlines()
    assert el[1] == "Materials 1"
    assert el[3] == f"Elements {mesh.n_elements}"
    assert len([l for l in el if l and l[0].isdigit()]) == 1 + mesh.n_elements
    data = (tmp_path / "m.data").read_text().splitlines()
    assert f"{mesh.n_nodes} atoms" in data
    atoms = data.index("Atoms") + 2
    assert len(data[atoms:atoms + mesh.n_nodes]) == mesh.n_nodes
    assert data[atoms].split()[0] == "1"
