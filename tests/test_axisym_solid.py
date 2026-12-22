"""Fast checks of the axisymmetric solid, the sparse arc-length continuation and the volume-control indices."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.integrate import quad

jax = pytest.importorskip("jax")

from reconfig.arclength import follow_sparse, locate_on_curve  # noqa: E402
from reconfig.models.axisym_solid import AxisymSolid, spherical_cap_mesh, thick_sphere_mesh  # noqa: E402
from reconfig.volume_control import (add_indices, constrained_index_dense, pressure_volume_path,  # noqa: E402
                                     released_energy, snap_points)


def _cap(nt=2, base="roller", ring=True):
    m = spherical_cap_mesh(8.5, 60.0, nt=nt, base=base, ring=ring)
    return m, AxisymSolid(m, [(1.0, 24.0)], 1e4, cavity=[("outer", -1.0)])


def test_derivatives_and_sparse_hessian():
    m, s = _cap()
    rng = np.random.default_rng(0)
    q = jax.numpy.asarray(1e-3 * rng.standard_normal(s.n_free))
    d = rng.standard_normal(s.n_free)
    eps = 1e-6
    fd = (float(s.energy(q + eps * d)) - float(s.energy(q - eps * d))) / (2 * eps)
    assert abs(np.asarray(s.grad_energy(q)) @ d - fd) <= 1e-6 * abs(fd)
    fdv = (float(s.volume(q + eps * d)) - float(s.volume(q - eps * d))) / (2 * eps)
    assert abs(np.asarray(s.grad_volume(q)) @ d - fdv) <= 1e-8 * abs(fdv)
    H = s.hessian(q, 0.01).toarray()
    Hd = np.asarray(jax.hessian(lambda z: s.energy(z) - 0.01 * s.volume(z))(q))
    assert np.max(np.abs(H - Hd)) <= 1e-12 * np.max(np.abs(Hd))


def test_thick_sphere_against_closed_form():
    """Incompressible neo-Hookean sphere A = 1, B = 1.2 under internal pressure, through its pressure maximum."""
    A, B = 1.0, 1.2

    def p_cf(la):
        lb = (1 + (A / B) ** 3 * (la ** 3 - 1)) ** (1 / 3)
        return quad(lambda l: 2 * (l - l ** -5) / (l ** 3 - 1), lb, la, epsrel=1e-12)[0]

    m = thick_sphere_mesh(A, B, nt=2, ns=8)
    s = AxisymSolid(m, [(1.0, None)], 1e4, cavity=[("inner", 1.0)])
    V0 = 4 / 3 * np.pi
    path = pressure_volume_path(s, p_ref=0.3, v_ref=V0 / 2, ds=0.02, ds_max=0.1, max_steps=400,
                                stop=lambda q, p, V, dV: (2 * V + V0) / V0 > 1.8 ** 3)
    la = ((2 * path.V + V0) / V0) ** (1 / 3)
    assert la[-1] > 1.5                       # past the pressure maximum at l_a = 1.47
    err = max(abs(p - p_cf(l)) for p, l in zip(path.p[1:], la[1:])) / 0.225138
    assert err < 1e-2                         # measured 6.0e-3 with 2 elements through the thickness


def test_indices_match_dense_and_energy_two_ways():
    m, s = _cap()
    path = pressure_volume_path(s, p_ref=4 / 8.5 ** 2, v_ref=1.0, ds=0.005, ds_max=0.03, max_steps=600,
                                stop=lambda q, p, V, dV: V > 1.0)
    add_indices(s, path, every=7)
    for k in np.where(path.index_v >= 0)[0]:
        H = s.hessian(path.q[k], path.p[k])
        b = np.asarray(s.grad_volume(path.q[k]))
        assert constrained_index_dense(H, b)[0] == path.index_v[k]
        assert int(np.sum(np.linalg.eigvalsh(H.toarray()) < 0)) == path.index_p[k]
    ev = snap_points(s, path)
    area, drop = released_energy(path, ev)
    assert abs(area - drop) <= 1e-5 * drop
    # a stretch stable only under volume control lies before the limit point
    before = slice(0, ev["kL"] + 1)
    assert np.any((path.index_p[before] == 1) & (path.index_v[before] == 0))


def test_arclength_follows_a_circle_through_both_folds():
    """x^2 + y^2 = 1: the curve turns back in x at (+-1, 0) and in y at (0, +-1)."""
    def G(z):
        return np.array([z[0] ** 2 + z[1] ** 2 - 1.0])

    def J(z):
        return sp.csr_matrix([[2 * z[0], 2 * z[1]]])

    c = follow_sparse(G, J, np.array([1.0, 0.0]), np.array([0.0, 1.0]), ds=0.1, ds_max=0.2, max_steps=60,
                      tol=1e-12, stop=lambda z, t: z[1] < 0 and z[0] > 0)
    assert np.max(np.abs(np.hypot(c.z[:, 0], c.z[:, 1]) - 1)) < 1e-10
    assert c.z[:, 0].min() < -0.99 and c.z[:, 1].max() > 0.99
    k = int(np.where((c.z[:-1, 1] > 0) & (c.z[1:, 1] < 0))[0][0])      # y changes from + to - near (-1, 0)
    z, t, _ = locate_on_curve(G, J, c.z[k], c.t[k], float(np.linalg.norm(c.z[k + 1] - c.z[k])),
                              lambda z, t: z[1], tol=1e-12)
    assert abs(z[1]) < 1e-9 and abs(z[0] + 1) < 1e-9
