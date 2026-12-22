"""Fast checks of the three-bit structure (examples/three_bit_toggle).

The model: Eqs. (3)-(6) of Wu and Pasini (2026) against rigid motions of the
panels, the stress-free rest state, zero hinge stretching in the compatible
states, invariance under a rigid rotation, the gradient, and the coupler
stiffness of the paper's Appendix A. The behaviour: bit A alone is monostable
and bit B alone is bistable (the root of the non-commutative response), and
the rest state has two zero modes (Appendix D).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from reconfig import fd_gradient

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "three_bit_toggle"


@pytest.fixture(scope="module")
def mods():
    sys.path.insert(0, str(FOLDER))
    try:
        spec = importlib.util.spec_from_file_location("three_bit_toggle_run", FOLDER / "run.py")
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        yield run.M, run
    finally:
        sys.path.remove(str(FOLDER))
        sys.modules.pop("model", None)


def test_kinematics_and_special_cases(mods):
    M, run = mods
    m = M.Model()
    rng = np.random.default_rng(1)
    sizes = np.array([0.3] * 3 + [3.0, 3.0, 0.5, 0.5] * 3)
    for _ in range(3):
        q = rng.normal(size=M.N) * sizes
        x1, x2 = m.vertices(q), M.vertices_rigid(q, m.p)
        assert max(np.max(np.abs(x1[k] - x2[k])) for k in x1) < 1e-10
        g = m.grad(q)
        assert np.max(np.abs(g - fd_gradient(m.E, q))) < 1e-7 * np.max(np.abs(g))
        free = M.Model(c_constraint=0.0)
        assert free.E(M.rigid_rotation(q, 0.4, m.p)) == pytest.approx(free.E(q), rel=1e-12)
    assert abs(m.E(np.zeros(M.N))) < 1e-12
    for b in M.BITS:
        assert m.terms(m.closed_compatible(b))["hinge"] < 1e-12
    qa = np.zeros(M.N)
    qa[M.IPHI["D"]], qa[M.IPHI["E"]] = np.deg2rad(-14.25), np.deg2rad(12.54)
    k = 70.0 / (m.terms(qa)["coupler"] / m.p["k_coupler"])        # N mm from 0.07 J
    assert k / 1000 == pytest.approx(0.4261, abs=1e-3)


def test_a_is_monostable_and_b_bistable_from_rest(mods):
    M, run = mods
    m = M.Model(**run.GEOMETRIES["a"])
    q0 = np.zeros(M.N)
    pa = run.load_path(m, q0, "A")
    assert pa.F_max > pa.F_min > 0                       # H_AB,A > 0: no stable zero
    assert not [z for z in pa.zeros if z[0] == "up"]
    pb = run.load_path(m, q0, "B")
    assert pb.F_max > 0 > pb.F_min                       # H_BA,B < 0
    up = [z for z in pb.zeros if z[0] == "up"]
    assert up and m.state_label(up[0][1]) == "010"
    assert run.n_zero_modes(m, q0)[0] == 2               # Appendix D, Fig. D.1(a)
