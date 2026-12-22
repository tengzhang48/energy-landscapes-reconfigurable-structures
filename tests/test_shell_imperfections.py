"""Checks with known answers for the shell-imperfections example (examples/shell_imperfections):
the profile shell against ``ClampedDomeShell``, Lee et al.'s Gaussian dimple and lambda, the tabulated
profile, and the fold and saddle tools."""
import sys
from pathlib import Path

import numpy as np
import pytest

from reconfig.models.axisym_shell_clamped import ClampedDomeShell, defect_depth

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples" / "shell_imperfections"
if str(EX) not in sys.path:
    sys.path.insert(0, str(EX))

import profile_dome as pd  # noqa: E402

RH = 78.0
EB78 = 1.0 / (RH ** 2 * 9)


def test_profile_shell_reproduces_L_class_with_abbasi_profile():
    b0 = np.deg2rad(11.7)
    d = 0.4 / RH
    ref = ClampedDomeShell(80, EB78, delta=d, beta0=b0)
    new = pd.ProfileDomeShell(80, EB78, lambda b: defect_depth(b, d, b0), width=b0)
    for name in ("r0", "z0", "l0", "lbar0", "psi0", "dpsi0", "rbar0", "A_seg", "A_node", "psi0_node", "beta"):
        assert np.max(np.abs(getattr(new, name) - getattr(ref, name))) < 1e-15, name
    rng = np.random.default_rng(3)
    q = 0.003 * rng.standard_normal(ref.n_free)
    assert abs(float(new.energy(q)) - float(ref.energy(q))) < 1e-15
    assert np.max(np.abs(np.asarray(new.grad_energy(q)) - np.asarray(ref.grad_energy(q)))) < 1e-13
    Hn = new.hessian(q, 0.01).toarray()
    Hr = ref.hessian(q, 0.01).toarray()
    assert np.max(np.abs(Hn - Hr)) < 1e-12 * np.max(np.abs(Hr))


def test_gaussian_rest_state_and_depth():
    eta, dbar, b0 = 100.0, 1.0, np.deg2rad(8.83)
    s = pd.make_gaussian_shell(120, eta, dbar, b0)
    q = np.zeros(s.n_free)
    assert abs(float(s.energy(q))) < 1e-25                      # stress-free imperfection
    assert np.max(np.abs(np.asarray(s.grad_energy(q)))) < 1e-12
    assert s.pole_z(q) == pytest.approx(1.0 - dbar / eta, abs=1e-14)   # inward by delta at the pole
    dep = pd.gaussian_depth(dbar / eta, b0)
    assert dep(np.array([b0]))[0] == pytest.approx(dbar / eta / np.e, rel=1e-14)
    assert s.EB == pytest.approx((1.0 / eta) ** 2 / 9.0)       # (t/R)^2 / (12 (1 - nu^2)), nu = 0.5


def test_lambda_matches_the_papers_stated_range():
    # Lee et al. 2016, Sec. 8.1: 1 <= lambda <= 5 corresponds to 2.34 deg <= beta0 <= 16.54 deg for eta = 100, 200
    assert np.rad2deg(pd.beta0_of(1.0, 200.0)) == pytest.approx(2.34, abs=0.005)
    assert np.rad2deg(pd.beta0_of(5.0, 100.0)) == pytest.approx(16.54, abs=0.005)
    assert pd.lam_of(pd.beta0_of(2.5, 100.0), 100.0) == pytest.approx(2.5, rel=1e-14)


def test_tabulated_profile():
    bt = np.deg2rad([0.0, 5.0, 10.0, 15.0, 20.0])
    st = np.array([1.0, 0.8, 0.4, 0.1, 0.0])
    dep = pd.tabulated_depth(bt, st, 0.02)
    assert np.allclose(dep(bt), 0.02 * st, atol=1e-15)          # passes through the table
    assert dep(np.deg2rad([25.0, 60.0])).tolist() == [0.0, 0.0]  # zero beyond the table
    s = pd.make_tabulated_shell(100, 108.0, 0.9, bt, st)
    assert abs(float(s.energy(np.zeros(s.n_free)))) < 1e-25
