"""Fast checks of the discretised capsule shell (reconfig.models.axisym_shell) and of the tools of its example."""
import sys
from pathlib import Path

import numpy as np
import pytest

from reconfig.models.axisym_shell import AxisymShell, meridian_crossings, sphere_branch, sphere_pressure

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def shell():
    return AxisymShell(40, 1e-3)


def _example_path():
    p = str(ROOT / "examples" / "spherical_capsule")
    if not Path(p, "capsule.py").exists():
        pytest.skip("the spherical-capsule example (this test's companion) is not in this working copy",
                    allow_module_level=False)
    if p not in sys.path:
        sys.path.insert(0, p)


def test_rest_state_is_strain_free(shell):
    q = np.zeros(shell.n_free)
    assert abs(float(shell.energy(q))) < 1e-25
    assert np.max(np.abs(np.asarray(shell.grad_energy(q)))) < 1e-12


def test_gradient_and_hessian(shell):
    rng = np.random.default_rng(1)
    q = 0.01 * rng.standard_normal(shell.n_free)
    d = rng.standard_normal(shell.n_free)
    g = np.asarray(shell.grad_energy(q))
    eps = 1e-6
    fd = (float(shell.energy(q + eps * d)) - float(shell.energy(q - eps * d))) / (2 * eps)
    assert abs(fd - g @ d) < 1e-6 * abs(g @ d)
    H = shell.hessian(q, -0.05).toarray()
    assert np.max(np.abs(H - shell.hessian_dense(q, -0.05))) < 1e-10 * np.max(np.abs(H))


def test_axial_translation_invariance(shell):
    rng = np.random.default_rng(2)
    r, z = shell.shape(0.01 * rng.standard_normal(shell.n_free))
    assert shell.energy_full(r, z + 0.37) == pytest.approx(shell.energy_full(r, z), rel=1e-13)


def test_scaled_sphere_energy_and_volume(shell):
    lam = 0.95
    q = shell.q_of(lam * shell.r0, lam * shell.z0)
    assert float(shell.energy(q)) == pytest.approx(shell.A0 * (lam - 1) ** 2 / (1 - shell.nu), rel=1e-12)
    assert float(shell.volume(q)) == pytest.approx(lam ** 3 * shell.V0, rel=1e-12)


def test_closed_form_sphere_branch():
    for p in (-0.3, -0.05, 0.1):
        b = sphere_branch(p)
        assert sphere_pressure(b["lam"]) == pytest.approx(p, rel=1e-12)
        assert b["R"] ** 2 - 2 / (p * 0.5) * (b["R"] - 1) == pytest.approx(0.0, abs=1e-12)   # Eq. 31


def test_discrete_sphere_against_closed_form():
    _example_path()
    from capsule import sphere_at_pressure
    s = AxisymShell(100, 1e-3)
    q = sphere_at_pressure(s, -0.08)
    cf = sphere_branch(-0.08)
    assert float(s.energy(q)) == pytest.approx(cf["F"], rel=1e-3)          # 3.6e-4 measured
    assert float(s.volume(q)) / s.V0 == pytest.approx(cf["V"] / (4 * np.pi / 3), rel=3e-5)


def test_self_intersection_detector():
    th = np.linspace(0, np.pi, 41)
    r, z = np.sin(th), 1 - np.cos(th)
    assert meridian_crossings(r, z) == []
    z2 = z.copy()
    z2[0] = 2.2                      # the south pole pushed through the north pole
    assert meridian_crossings(r, z2)


def test_mirror_subspace_gives_stationary_points_of_the_full_model():
    _example_path()
    from capsule import Restricted, mirror_basis, scaled_rest
    s = AxisymShell(40, 1e-3)
    B = mirror_basis(s)
    assert np.allclose(B.T @ B, np.eye(B.shape[1]), atol=1e-12)
    q = scaled_rest(s, 0.97)
    assert np.linalg.norm(q - B @ (B.T @ q)) < 1e-12               # a scaled sphere is top-down symmetric
    R = Restricted(s, B)
    y = R.y(q)
    assert np.allclose(R.grad_energy(y), B.T @ np.asarray(s.grad_energy(q)), atol=1e-12)


def test_mode_by_mode_loss_of_stability():
    sys.path.insert(0, str(ROOT / "verification" / "axisym_shell"))
    from modal import critical_stretch, second_variation
    K = second_variation(1, 0.97, 1e-3)                            # degree 1 is the translation: zero mode
    assert abs(np.linalg.eigvalsh(K)[0]) < 1e-9 * abs(K).max()
    c = critical_stretch(5, 1e-3, lo=0.96, hi=0.98)
    assert c["p"] / (-4 * np.sqrt(1e-3)) == pytest.approx(1.007324, abs=2e-6)


def test_dimpled_state_is_a_minimum_at_fixed_volume():
    _example_path()
    from capsule import describe, random_smooth_start, sphere_at_volume, stationary_at_volume
    s = AxisymShell(60, 1e-3)
    qs, _ = sphere_at_volume(s, 0.85 * s.V0)
    res = stationary_at_volume(s, random_smooth_start(s, qs, 0.05, 0), 0.85 * s.V0, mode="min", gtol=1e-9)
    assert res["converged"] and res["index_v"] == 0
    assert describe(s, res["q"]) == "one dimple"
    assert res["E"] < float(s.energy(qs))


def test_index_checks_fail_on_a_wrong_index_and_on_nothing_to_test():
    if not (ROOT / "examples" / "spherical_capsule" / "run.py").exists():
        pytest.skip("the spherical-capsule example (this test's companion) is not in this working copy")
    _example_path()
    import importlib.util
    spec = importlib.util.spec_from_file_location("capsule_run", ROOT / "examples" / "spherical_capsule" / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    good2 = dict(k_turn=10, segments=[dict(index=[1, 0], k0=0, k1=10), dict(index=[1, 1], k0=11, k1=20)])
    good3 = dict(k_turn=10, segments=[dict(index=[2, 1], k0=0, k1=10), dict(index=[2, 2], k0=11, k1=20)])
    assert all(ok for _, ok, _ in run.index_checks("t", good2, good3))
    wrong2 = dict(k_turn=10, segments=[dict(index=[1, 0], k0=0, k1=10), dict(index=[0, 0], k0=11, k1=20)])
    res = {name: ok for name, ok, _ in run.index_checks("t", wrong2, good3)}
    assert not res["t: upper part of branch 2 has index 1 under volume control (a transition state at fixed volume)"]
    empty = dict(k_turn=10, segments=[dict(index=[1, 0], k0=0, k1=11)])      # nothing beyond the turning point
    assert not all(ok for _, ok, _ in run.index_checks("t", empty, good3))
