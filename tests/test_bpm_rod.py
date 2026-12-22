"""Checks of the BPM rod model (reconfig.models.bpm_rod): the port of
bond bpm/rotational against hand-derived single-bond cases, its symmetries,
and the energy model (finite differences, invariances, first-order
agreement with the port)."""
import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models.bpm_rod import (BPMBonds, exp_quat, qmul, qnormalize, qrot,  # noqa: E402
                                     quat_average, quat_from_axis_angle)


def rot(deg, axis):
    return quat_from_axis_angle(axis, deg)


def rotmat(quat):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(11)


# -- quaternion helpers ------------------------------------------------------

def test_qrot_matches_scipy(rng):
    v = rng.standard_normal(3)
    for _ in range(5):
        q = quat_from_axis_angle(rng.standard_normal(3), rng.uniform(-179, 179))
        assert np.allclose(np.asarray(qrot(jnp.asarray(q), jnp.asarray(v))),
                           rotmat(q) @ v, atol=1e-13)


def test_quat_average_is_the_midpoint(rng):
    for _ in range(5):
        a = quat_from_axis_angle(rng.standard_normal(3), rng.uniform(-60, 60))
        b = quat_from_axis_angle(rng.standard_normal(3), rng.uniform(-60, 60))
        m = np.asarray(quat_average(jnp.asarray(a), jnp.asarray(b)))
        # equidistant on the sphere (equal angles to a and b)
        da, db = np.arccos(np.clip([abs(a @ m), abs(b @ m)], -1, 1))
        assert abs(da - db) < 1e-14 and da < np.arccos(np.clip(abs(a @ b), -1, 1)) + 1e-14


def test_exp_quat_roundtrip(rng):
    phi = rng.standard_normal((6, 3)) * 1.5          # |phi| < pi: unambiguous
    q = np.asarray(exp_quat(jnp.asarray(phi)))
    back = 2 * np.arctan2(np.linalg.norm(q[:, 1:], axis=1), q[:, 0])
    assert np.allclose(back, np.linalg.norm(phi, axis=1), atol=1e-12)
    assert np.allclose(qnormalize(jnp.asarray(q)), q, atol=1e-12)
    # beyond 2 pi the quaternion double cover wraps the angle; the rotation
    # axis is kept up to sign
    q2 = np.asarray(exp_quat(jnp.asarray(phi / np.linalg.norm(phi, axis=1, keepdims=True) * 7.0)))
    ax = phi / np.linalg.norm(phi, axis=1, keepdims=True)
    axq = q2[:, 1:] / np.linalg.norm(q2[:, 1:], axis=1, keepdims=True)
    assert np.all(np.abs(np.sum(ax * axq, axis=1)) > 0.99)
    assert abs(np.linalg.norm(q2, axis=1).mean() - 1.0) < 1e-12


# -- the port ----------------------------------------------------------------

def test_port_zero_at_reference():
    for rod in (BPMBonds.straight_chain(6, kr=3.0, ks=40.0, kt=0.5, kb=1.5),
                BPMBonds(np.array([[0, 0, 0], [1, 0.2, 0], [2, -0.1, 0.3], [2.8, 0.4, -0.2]]),
                         np.tile([1.0, 0, 0, 0], (4, 1)),
                         np.array([[0, 1], [1, 2], [0, 3]]), kr=2.0, ks=9.0, kt=0.3, kb=0.8)):
        F, T = rod.bpm_forces(rod.x0, rod.q0)
        assert np.allclose(F, 0, atol=1e-12) and np.allclose(T, 0, atol=1e-12)


def test_port_hand_cases():
    """Single-bond analytic values: stretch, twist, bend (+ shear couple), shear."""
    rod = BPMBonds.straight_chain(1, l0=1.0, kr=10.0, ks=100.0, kt=1.0, kb=2.0)
    x0, q0 = rod.x0, rod.q0

    x = x0.copy(); x[1, 0] = 1.1
    F, T = rod.bpm_forces(x, q0)
    assert np.allclose(F[0], [10 * 0.1, 0, 0], atol=1e-14) and np.allclose(F[1], -F[0])
    assert np.allclose(T, 0, atol=1e-13)

    q = q0.copy(); q[1] = rot(20.0, [1, 0, 0])
    a = np.radians(20.0)
    F, T = rod.bpm_forces(x0, q)
    assert np.allclose(F, 0, atol=1e-13)
    assert np.allclose(T[0], [a, 0, 0], atol=1e-14) and np.allclose(T[1], -T[0])

    b = np.radians(10.0)
    q = q0.copy(); q[1] = rot(10.0, [0, 0, 1])
    F, T = rod.bpm_forces(x0, q)
    assert np.allclose(F[0], [0, -100 * b / 2, 0], atol=1e-14)
    assert np.allclose(T[0], [0, 0, b * (2.0 - 100.0 / 4)], atol=1e-14)
    assert np.allclose(T[1], [0, 0, -b * (2.0 + 100.0 / 4)], atol=1e-14)

    s = 1e-3
    x = x0.copy(); x[1, 1] = s
    F, T = rod.bpm_forces(x, q0)
    f1 = 100 * np.arctan(s) * np.array([-s, 1.0, 0]) \
        + 10 * (np.sqrt(1 + s * s) - 1) * np.array([1.0, s, 0]) / (1 + s * s)
    assert np.allclose(F[0], f1, atol=1e-15)
    assert np.allclose(T[0], T[1], atol=1e-16)
    assert np.allclose(T[0], [0, 0, 50 * (1 + s * s) * np.arctan(s)], atol=1e-15)


def test_port_objectivity(rng):
    rod = BPMBonds.straight_chain(5, kr=4.0, ks=50.0, kt=0.6, kb=1.2)
    n = len(rod.x0)
    x = rod.x0 + rng.standard_normal((n, 3)) * 0.1
    q = np.array([quat_from_axis_angle(rng.standard_normal(3), rng.uniform(-120, 120))
                  for _ in range(n)])
    F, T = rod.bpm_forces(x, q)
    Q = rot(63.0, [0.3, -1.0, 0.6])
    M = rotmat(Q)
    xR = x @ M.T + np.array([2.0, -3.0, 1.0])
    qR = np.asarray(qnormalize(qmul(jnp.asarray(Q)[None, :], jnp.asarray(q))))
    FR, TR = rod.bpm_forces(xR, qR)
    assert np.allclose(FR, F @ M.T, atol=1e-11)
    assert np.allclose(TR, T @ M.T, atol=1e-11)


def test_port_equilibrium_of_internal_forces(rng):
    """No self-force and no self-torque about the origin for any state."""
    rod = BPMBonds.straight_chain(6, kr=4.0, ks=50.0, kt=0.6, kb=1.2)
    n = len(rod.x0)
    x = rod.x0 + rng.standard_normal((n, 3)) * 0.1
    q = np.array([quat_from_axis_angle(rng.standard_normal(3), rng.uniform(-170, 170))
                  for _ in range(n)])
    F, T = rod.bpm_forces(x, q)
    scale = max(np.abs(F).max(), np.abs(T).max(), np.abs(x).max())
    assert np.allclose(F.sum(0), 0, atol=1e-11 * scale)
    assert np.allclose((T + np.cross(x, F)).sum(0), 0, atol=1e-10 * scale ** 2)


# -- the energy model --------------------------------------------------------

def test_energy_zero_at_reference():
    rod = BPMBonds.straight_chain(5, kr=4.0, ks=50.0, kt=0.6, kb=1.2)
    n = len(rod.x0)
    assert abs(rod.bpm_energy(rod.x0, np.zeros((n, 3)))) < 1e-25
    F, T = rod.energy_grad(rod.x0, np.zeros((n, 3)))
    assert np.allclose(F, 0, atol=1e-12) and np.allclose(T, 0, atol=1e-12)


def test_energy_gradient_by_finite_differences(rng):
    rod = BPMBonds.straight_chain(3, kr=10.0, ks=100.0, kt=1.0, kb=2.0)
    n = len(rod.x0)
    x = rod.x0 + rng.standard_normal((n, 3)) * 0.05
    phi = rng.standard_normal((n, 3)) * 0.05
    F, T = rod.energy_grad(x, phi)
    h = 1e-6
    gx = np.zeros_like(x)
    gphi = np.zeros_like(phi)
    for a in range(n):
        for b in range(3):
            dx = np.zeros_like(x); dx[a, b] = h
            gx[a, b] = (rod.bpm_energy(x + dx, phi) - rod.bpm_energy(x - dx, phi)) / (2 * h)
            dp = np.zeros_like(phi); dp[a, b] = h
            gphi[a, b] = (rod.bpm_energy(x, phi + dp) - rod.bpm_energy(x, phi - dp)) / (2 * h)
    scale = max(np.abs(F).max(), np.abs(T).max())
    assert np.allclose(gx, -F, atol=1e-6 * scale + 1e-8)
    assert np.allclose(gphi, -T, atol=1e-6 * scale + 1e-8)


def test_energy_rigid_motion_invariance(rng):
    rod = BPMBonds.straight_chain(4, kr=4.0, ks=50.0, kt=0.6, kb=1.2)
    n = len(rod.x0)
    x = rod.x0 + rng.standard_normal((n, 3)) * 0.08
    phi = rng.standard_normal((n, 3)) * 0.08
    E = rod.bpm_energy(x, phi)
    Q = rot(47.0, [1.0, 0.5, -0.2])
    M = rotmat(Q)
    xR = x @ M.T + np.array([-1.0, 0.5, 2.0])
    # q = exp(phi) becomes Q (x) exp(phi) for each particle
    q_new = np.asarray(qnormalize(qmul(jnp.asarray(Q)[None, :],
                                       jnp.asarray(exp_quat(jnp.asarray(phi))))))
    E2 = rod.bpm_energy(xR, np.zeros((n, 3)), q_ref=q_new)
    assert abs(E2 - E) <= 1e-12 * abs(E)


def test_energy_reanchor_preserves_state(rng):
    rod = BPMBonds.straight_chain(4, kr=4.0, ks=50.0, kt=0.6, kb=1.2)
    n = len(rod.x0)
    x = rod.x0 + rng.standard_normal((n, 3)) * 0.08
    phi = rng.standard_normal((n, 3)) * 0.5
    q_ref, phi0 = rod.reanchor(x, phi)
    assert np.allclose(phi0, 0)
    assert abs(rod.bpm_energy(x, phi) - rod.bpm_energy(x, phi0, q_ref=q_ref)) \
        <= 1e-12 * abs(rod.bpm_energy(x, phi))


def test_port_and_energy_forces_agree_to_first_order(rng):
    """The port's force law and -grad E agree at first order in the
    deformation; the difference is second order (the energy is approximate)."""
    rod = BPMBonds.straight_chain(4, kr=10.0, ks=100.0, kt=1.0, kb=2.0)
    n = len(rod.x0)
    dx = rng.standard_normal((n, 3))
    dx[0] = 0
    dphi = rng.standard_normal((n, 3))
    dphi[0] = 0
    diffs = {}
    for lam in (1e-3, 1e-2, 0.1):
        x = rod.x0 + lam * dx
        phi = lam * dphi
        Fp, Tp = rod.bpm_forces(x, np.asarray(exp_quat(jnp.asarray(phi))))
        Fe, Te = rod.energy_grad(x, phi)
        diffs[lam] = max(np.abs(Fp - Fe).max(), np.abs(Tp - Te).max())
    # second-order growth: quarter the deformation, the gap drops ~16x
    order = np.log(diffs[1e-2] / diffs[1e-3]) / np.log(10.0)
    assert 1.6 < order < 2.4, order
    assert diffs[1e-2] < 1e-3 * max(np.abs(Fe).max(), 1.0)


def test_energy_hessian_sparse_matches_dense():
    """SparseHessian (6 dofs per particle) equals jax.hessian exactly."""
    rod = BPMBonds.straight_chain(4, kr=10.0, ks=100.0, kt=1.0, kb=2.0)
    n = len(rod.x0)
    rng = np.random.default_rng(3)
    x = rod.x0 + rng.standard_normal((n, 3)) * 0.03
    phi = rng.standard_normal((n, 3)) * 0.03

    def energy(z):
        Z = jnp.reshape(z, (n, 6))
        return rod.energy_fun()(Z[:, :3], Z[:, 3:])

    z = np.concatenate([x, phi], axis=1)
    H_dense = np.asarray(jax.hessian(energy)(jnp.asarray(z))).reshape(n, 6, n, 6)
    plan = rj.plan_sparse_hessian([rod.bonds], n, dof=6)
    H_sparse = rj.sparse_hessian(energy, z.ravel(), plan).toarray().reshape(n, 6, n, 6)
    assert np.abs(H_dense - H_sparse).max() <= 1e-10 * np.abs(H_dense).max()
