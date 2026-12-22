"""Fast checks of the clamped dome (reconfig.models.axisym_shell_clamped) and of the tools of its
example (verification of the model itself; the paper comparisons live in run.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from reconfig.models.axisym_shell_clamped import ClampedDomeShell, defect_depth

ROOT = Path(__file__).resolve().parents[1]
RH = 78.0
EB78 = 1.0 / (RH ** 2 * 9)


def _example_path():
    p = str(ROOT / "examples" / "probing_spherical_shell")
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(scope="module")
def shell():
    return ClampedDomeShell(60, EB78)


@pytest.fixture(scope="module")
def defect_shell():
    return ClampedDomeShell(60, EB78, delta=0.4 / RH, beta0=np.deg2rad(11.7))


def test_rest_states_are_strain_free(shell, defect_shell):
    for s in (shell, defect_shell):
        q = np.zeros(s.n_free)
        assert abs(float(s.energy(q))) < 1e-25
        assert np.max(np.abs(np.asarray(s.grad_energy(q)))) < 1e-12


def test_gradient_and_hessian(shell):
    rng = np.random.default_rng(1)
    q = 0.002 * rng.standard_normal(shell.n_free)
    g = np.asarray(shell.grad_energy(q))
    gv = np.asarray(shell.grad_volume(q))
    eps = 1e-7
    for k in rng.integers(0, shell.n_free, 12):
        d = np.zeros(shell.n_free)
        d[k] = eps
        assert abs((float(shell.energy(q + d)) - float(shell.energy(q - d))) / (2 * eps) - g[k]) < 1e-9
        assert abs((float(shell.volume(q + d)) - float(shell.volume(q - d))) / (2 * eps) - gv[k]) < 1e-7
    H = shell.hessian(q, 0.004).toarray()
    assert np.max(np.abs(H - shell.hessian_dense(q, 0.004))) < 1e-10 * np.max(np.abs(H))


def test_clamped_edge_holds(shell):
    rng = np.random.default_rng(2)
    q = 0.01 * rng.standard_normal(shell.n_free)
    r, z = shell.shape(q)
    assert r[0] == 0.0                                    # pole on the axis
    assert r[-1] == shell.r0[-1] and r[-2] == shell.r0[-2]
    assert z[-1] == shell.z0[-1] and z[-2] == shell.z0[-2]  # two nodes held: point and rotation


def test_defect_geometry():
    b = np.deg2rad(11.7)
    assert defect_depth(0.0, 0.4 / RH, b) == pytest.approx(0.4 / RH)
    assert defect_depth(b, 0.4 / RH, b) == 0.0
    assert defect_depth(2 * b, 0.4 / RH, b) == 0.0
    s = ClampedDomeShell(80, EB78, delta=0.4 / RH, beta0=b)
    assert s.pole_z(np.zeros(s.n_free)) == pytest.approx(1.0 - 0.4 / RH, abs=1e-12)  # inward dimple


def test_membrane_state_under_pressure(shell):
    _example_path()
    import dome
    p = 0.2 * dome.p_classic(shell.EB)
    q = dome.equilibrate(shell, p, steps=20)
    # membrane solution: uniform strain e = (1 - nu) p R / (2 Y), radius R(1 - e)
    e = 0.5 * p / 2
    assert shell.pole_z(q) == pytest.approx(1.0 - e, rel=2e-3)
    r, z = shell.shape(q)
    j = shell.N // 2
    assert r[j] / np.sin(shell.beta[j]) == pytest.approx(1.0 - e, rel=2e-3)


def test_linear_probe_stiffness_against_reissner(shell):
    _example_path()
    import dome
    H = shell.hessian(np.zeros(shell.n_free), 0.0).toarray()
    i0 = shell.i_z0
    keep = np.ones(shell.n_free, bool)
    keep[i0] = False
    Hs = H[i0, i0] - H[keep, i0] @ np.linalg.solve(H[np.ix_(keep, keep)], H[keep, i0])
    Rh = 1.0 / (3.0 * np.sqrt(shell.EB))
    K1 = 4 / np.sqrt(3 * (1 - 0.25)) / Rh                  # Reissner, Eq. 7
    assert Hs / K1 == pytest.approx(0.915, abs=0.02)        # N=60: about -8.5 % (see verification README)


def test_pogorelov_regime(shell):
    _example_path()
    import dome
    h = 3 * np.sqrt(shell.EB)
    Rh = 1.0 / h
    qn, F, _ = dome.newton_probed(shell, np.zeros(shell.n_free), 0.0, float(shell.z0[0]) - 2.0 * h,
                                  gtol=dome.gtol_of(shell, 0.1))
    assert qn is not None
    K2 = 3 * np.pi * 0.19 / Rh                              # Pogorelov, Eq. 8 with the 1/2 power
    assert F / h / np.sqrt(2.0) == pytest.approx(K2, rel=0.12)   # N=60 discretisation


def test_zero_force_state_is_index_one():
    _example_path()
    import dome
    import probing
    s = probing.make_shell(60)
    pc = dome.p_classic(s.EB)
    q_pre = dome.equilibrate(s, 0.3 * pc, steps=20)
    h = 3 * np.sqrt(s.EB)
    cc = dome.probe_curve(s, q_pre, 0.3 * pc, 3.5 * h, n=60)
    xi, F, qs = cc["xi"], cc["F"], cc["q"]
    j = int(np.argmax(F))
    tail = np.nonzero((np.arange(len(F)) > j) & (F <= 0.0))[0]
    assert len(tail)                                        # force returns to zero at p_bar = 0.3
    k = int(tail[0])
    # polish the zero of F (the first nonpositive sample is not yet the equilibrium)
    z_start = s.pole_z(q_pre)
    lo, hi = xi[k - 1], xi[k]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        qm, Fm, _ = dome.newton_probed(s, qs[k], 0.3 * pc, z_start - mid,
                                       gtol=dome.gtol_of(s, 0.3 * pc))
        if qm is None:
            hi = mid
            continue
        if Fm > 0:
            lo = mid
        else:
            hi = mid
    qm, Fm, _ = dome.newton_probed(s, qs[k], 0.3 * pc, z_start - lo,
                                   gtol=dome.gtol_of(s, 0.3 * pc))
    q_zero = qm if qm is not None else qs[k - 1]
    assert abs(Fm) < 0.05 * abs(F[j])                       # the polished force is near zero
    idx, w = dome.stability(s, q_zero, 0.3 * pc)
    assert idx == 1 and w[0] < 0                            # the zero-force state is the saddle
