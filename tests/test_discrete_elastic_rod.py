"""Fast checks of the discrete elastic rod with an anisotropic cross-section
(reconfig.models.discrete_elastic_rod). The full checks are in
verification/discrete_elastic_rod."""
import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from reconfig.jax.newton import newton_minimize  # noqa: E402
from reconfig.models.discrete_elastic_rod import (ClampedEnds, RibbonRod, banded_plan, mid_values,  # noqa: E402
                                                 pack, rotation_y, unpack)

EI2 = 1.0
ROD = dict(length=1.0, EA=1.2e5, EI1=400.0, EI2=EI2, GJ=1.4562)


def arc(rod, kappa, plane):
    n = rod.n_nodes
    s = np.linspace(0.0, 1.0, n)
    R = 1.0 / kappa
    if plane == "out":       # bends toward the normal: centreline in x-z, width along y
        X = np.stack([R * np.sin(s / R), 0 * s, R * (1 - np.cos(s / R))], 1)
        t = np.diff(X, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        m1 = np.cross(np.tile([0.0, -1.0, 0.0], (n - 1, 1)), t)
    else:                    # bends within the plane of the ribbon: normal e_z
        X = np.stack([R * np.sin(s / R), R * (1 - np.cos(s / R)), 0 * s], 1)
        m1 = np.tile([0.0, 0.0, 1.0], (n - 1, 1))
    return pack(X, rod.theta_from_frames(X, m1))


def test_in_plane_bending_is_stiff_and_out_of_plane_soft():
    rod = RibbonRod(n_nodes=41, **ROD)
    kappa = 2.0
    l = rod.edge_length
    exact = 0.5 * (2 * np.tan(l * kappa / 2) / l) ** 2 * l * (rod.n_nodes - 2)   # per unit stiffness
    out = rod.energy_terms(arc(rod, kappa, "out"))
    inp = rod.energy_terms(arc(rod, kappa, "in"))
    assert float(out["bend2"]) == pytest.approx(rod.EI2 * exact, rel=1e-12)
    assert float(inp["bend1"]) == pytest.approx(rod.EI1 * exact, rel=1e-12)
    assert abs(float(out["bend1"])) < 1e-20 and abs(float(inp["bend2"])) < 1e-20
    assert abs(float(out["twist"])) < 1e-20 and abs(float(inp["twist"])) < 1e-20


def test_uniform_twist_beyond_one_turn():
    rod = RibbonRod(n_nodes=31, **ROD)
    n, l = rod.n_nodes, rod.edge_length
    phi = 3 * np.pi
    s = np.linspace(0.0, 1.0, n)
    q = pack(np.stack([s, 0 * s, 0 * s], 1), np.linspace(0.0, phi, n - 1))
    exact = 0.5 * rod.GJ * (phi / ((n - 2) * l)) ** 2 * l * (n - 2)
    assert float(rod.energy(q)) == pytest.approx(exact, rel=1e-12)


def test_helix_twist_equals_torsion():
    """Material frame = Frenet frame of a helix: the discrete twist tends to the torsion
    (second order), with a non-zero reference twist from the reference field e_x."""
    c, a = 1.0 / (2 * np.pi), 0.1
    b = np.sqrt(c * c - a * a)
    errs = []
    for n in (41, 81):
        rod = RibbonRod(n_nodes=n, **ROD)
        s = np.linspace(0.0, 1.0, n)
        X = np.stack([b * s / c, a * np.cos(s / c), a * np.sin(s / c)], 1)
        sm = 0.5 * (s[1:] + s[:-1])
        Nn = np.stack([0 * sm, -np.cos(sm / c), -np.sin(sm / c)], 1)
        q = pack(X, rod.theta_from_frames(X, Nn))
        st = rod.strains(q)
        assert np.max(np.abs(np.asarray(st["ref_twist"]))) > 1e-3
        errs.append(abs(float(np.mean(st["tau"])) - b / c ** 2))
    assert errs[1] < 0.3 * errs[0] and errs[1] < 2e-3


def deformed(rod, seed):
    rng = np.random.default_rng(seed)
    n = rod.n_nodes
    s = np.linspace(0.0, 1.0, n)
    X = np.stack([0.8 * s, 0.1 * np.sin(2 * np.pi * s), 0.15 * np.sin(np.pi * s)], 1)
    X += 0.03 * np.outer(np.sin(np.pi * s), rng.standard_normal(3))
    th = 3.0 * np.sin(np.pi * np.linspace(0, 1, n - 1)) + 0.1 * rng.standard_normal(n - 1)
    return pack(X, th)


def test_energy_is_invariant_under_rigid_motion_and_gauge():
    rod = RibbonRod(n_nodes=30, **ROD)
    q = deformed(rod, 0)
    E0 = float(rod.energy(q))
    f = rod.frames(q)
    R = Rotation.from_rotvec([0.4, -1.1, 0.7]).as_matrix()
    X2 = np.asarray(f["x"]) @ R.T + np.array([0.3, -0.2, 1.0])
    q2 = pack(X2, rod.theta_from_frames(X2, np.asarray(f["m1"]) @ R.T))
    assert float(rod.energy(q2)) == pytest.approx(E0, rel=1e-13)
    rod3, q3 = rod.with_reference(q)
    assert float(rod3.energy(q3)) == pytest.approx(E0, rel=1e-13)


def test_gradient_matches_finite_differences():
    rod = RibbonRod(n_nodes=20, **ROD)
    q = deformed(rod, 1)
    g = np.asarray(jax.grad(rod.energy)(q))
    h = 1e-6
    E = jax.jit(rod.energy)
    idx = np.arange(0, q.size, 7)
    fd = np.array([(float(E(q.at[i].add(h))) - float(E(q.at[i].add(-h)))) / (2 * h) for i in idx])
    assert np.max(np.abs(g[idx] - fd)) < 1e-6 * np.max(np.abs(fd))


def test_clamped_ends_and_rotation_axis():
    rod = RibbonRod(n_nodes=21, **ROD)
    cl = ClampedEnds(rod)
    alpha = 0.3
    fixed = cl.end_values(jnp.zeros(3), rotation_y(alpha), jnp.array([0.7, -0.2, 0.0]), jnp.eye(3))
    q = cl.assemble(jnp.zeros(cl.n_free), fixed)
    f = rod.frames(q)
    # left end: tangent (cos a, 0, -sin a), normal (sin a, 0, cos a), width -e_y (paper's Eq. 7)
    assert np.allclose(f["t"][0], [np.cos(alpha), 0, -np.sin(alpha)], atol=1e-15)
    assert np.allclose(f["m1"][0], [np.sin(alpha), 0, np.cos(alpha)], atol=1e-15)
    assert np.allclose(f["m2"][0], [0, -1, 0], atol=1e-15)
    # right end at (L - dL, -dW, 0) with the frame (e_z, -e_y, e_x)
    assert np.allclose(f["x"][-1], [0.7, -0.2, 0.0]) and np.allclose(f["t"][-1], [1, 0, 0])
    assert np.allclose(f["m1"][-1], [0, 0, 1]) and np.allclose(f["m2"][-1], [0, -1, 0])
    assert cl.n_free == rod.n_dof - 14


def test_buckled_strip_against_the_elastica():
    """Clamped strip, end-shortening 0.1 L: midpoint height and energy against the exact
    elastica on the effective length L - l (clamps act at the middle of the end edges)."""
    n = 41
    rod = RibbonRod(n_nodes=n, length=1.0, EA=1.2e6, EI1=400.0, EI2=1.0, GJ=1.4562)
    cl = ClampedEnds(rod)
    plan = banded_plan(cl.n_free, 10)

    def energy(u, dL):
        return rod.energy(cl.assemble(u, cl.end_values(jnp.zeros(3), jnp.eye(3), jnp.array([1.0 - dL, 0, 0]),
                                                       jnp.eye(3))))

    dl = 0.1
    s = np.linspace(0.0, 1.0, n)
    X = np.stack([s * (1 - dl), 0 * s, 0.1 * (1 - np.cos(2 * np.pi * s))], 1)
    u0 = jnp.asarray(np.asarray(pack(X, rod.theta_from_frames(X, np.tile([0, 0, 1.0], (n - 1, 1)))))[cl.free_index])
    r = newton_minimize(energy, u0, plan, args=(dl,), gtol=1e-7, radius=0.05)
    assert r.converged
    z = float(mid_values(rod, cl.assemble(jnp.asarray(r.x), cl.end_values(
        jnp.zeros(3), jnp.eye(3), jnp.array([1.0 - dl, 0, 0]), jnp.eye(3))))["z_mid"])
    # exact elastica for dL/L_e, L_e = 1 - l (EI = 1): z/L_e = k/K(k); theta' = 2 lam k cn(lam s),
    # lam = 4K/L_e, so U L_e = (1/2) 4 lam^2 m int cn^2 = 8 K^2 m * 4 (E - (1 - m) K) / (m 4K)
    from scipy.optimize import brentq
    from scipy.special import ellipe, ellipk
    le = 1 - rod.edge_length
    m = brentq(lambda m: 2 * ellipe(m) / ellipk(m) - 2 + dl / le, 1e-12, 0.99)
    K = ellipk(m)
    z_exact = le * np.sqrt(m) / K
    U_exact = (0.5 * 4 * 16 * K * K * m * 4 * (ellipe(m) - (1 - m) * K) / m / (4 * K)) / le
    assert z == pytest.approx(z_exact, rel=2e-3)
    assert r.energy == pytest.approx(U_exact, rel=2e-3)
