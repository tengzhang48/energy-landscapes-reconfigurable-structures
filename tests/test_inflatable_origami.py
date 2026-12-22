"""Fast checks of the inflatable-origami example: closed-form geometry and the elastic model."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1] / "examples" / "inflatable_origami"


@pytest.fixture(scope="module")
def origami_imports():
    # These executable examples import neighbouring modules by their short names.
    names = ("geometry", "model", "solvers", "part1")
    previous = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(HERE))
    try:
        yield
    finally:
        sys.path.remove(str(HERE))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


@pytest.fixture(scope="module")
def mods(origami_imports):
    import geometry
    import model
    return geometry, model


def test_design_IIIC_against_print(mods):
    G, _ = mods
    d = G.paper_designs()["III-C"]
    f = G.design_features(d, 100001)
    assert d.w_c == pytest.approx(d.w_c2, abs=1e-12)          # Eq. (40): equal compatible heights
    assert f["D_max"] == pytest.approx(9.93e-2, abs=5e-5)     # printed, p. 548
    assert f["log10_h"] > 0                                  # inflatable (SI p. 14)


def test_boundary_design_IA(mods):
    G, _ = mods
    d = G.on_inflation_boundary("I", 22.0)
    assert d.b1 / G.DEG == pytest.approx(34.971, abs=1e-3)
    assert G.dV_dw_at_wc(d) == pytest.approx(0.0, abs=1e-6)


def test_unit_compatible_states(mods):
    G, M = mods
    u = M.Unit(G.paper_designs()["III-C"], kappa=1e-6, rho=1e3)
    prm = u.params(p=0.01)
    tf, td = u.terms(u.x_flat, prm), u.terms(u.x_dep, prm)
    assert tf[0] + tf[1] + tf[2] < 1e-20 and abs(tf[3]) < 1e-15       # flat state: stress-free, no volume
    assert td[0] + td[1] < 1e-20                                       # expanded state: no stretching
    d = u.design
    Vc = 4 * (G.v_compatible(d.a1, d.b1) - G.v_compatible(d.a2, d.b2, d.AB2))
    assert td[3] == pytest.approx(Vc, rel=1e-12)                       # SI Eqs. (5), (38)


def test_unit_rigid_motion_and_gradient(mods):
    from scipy.spatial.transform import Rotation as R
    from reconfig import gradient_error
    G, M = mods
    u = M.Unit(G.paper_designs()["III-C"], kappa=1e-6, rho=1e3)
    prm = u.params(p=0.02)
    rng = np.random.default_rng(0)
    x = u.x_dep + 0.01 * rng.standard_normal(u.n)
    Y = u.unpack_np(x)
    Ym = Y @ R.random(random_state=1).as_matrix().T + rng.standard_normal(3)
    assert u.energy_of_nodes(Ym, prm) == pytest.approx(u.energy_of_nodes(Y, prm), rel=1e-12)
    assert gradient_error(u.landscape(prm), x) < 1e-6 * np.max(np.abs(u.grad(x, prm)))


def test_two_facet_hand_values(mods):
    from scipy.spatial.transform import Rotation as R
    _, M = mods
    X = np.array([[0, 0, 0], [1.5, 0, 0], [0.4, 1.0, 0], [0.7, -0.8, 0]], float)
    s = M.Surface(X, [(0, 1, 2), (1, 0, 3)], kappa=0.37, rho=1e3)
    prm = s.params()
    Y = s.facet_nodes(X)
    Yf = Y.copy()
    Yf[1] = Y[1] @ R.from_rotvec([0.3, 0, 0]).as_matrix().T
    assert s.E(s.pack(Yf), prm) == pytest.approx(0.5 * 0.37 * 1.5 * 0.3 ** 2, rel=1e-12)
    Yg = Y.copy()
    Yg[1] = Y[1] + np.array([0.0, 0.02, -0.03])
    assert s.E(s.pack(Yg), prm) == pytest.approx(0.5 * 1.5 * (0.02 ** 2 + 0.03 ** 2), rel=1e-12)


@pytest.fixture(scope="module")
def solver_mods(origami_imports):
    import part1
    import solvers
    spec = importlib.util.spec_from_file_location("inflatable_origami_landscape", HERE / "landscape.py")
    landscape = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(landscape)
    return landscape, solvers, part1


def test_tilt_skips_unconverged_steps_and_takes_the_fold(solver_mods):
    LS, _, _ = solver_mods
    p = np.array([0.0, 1, 2, 1, -1, -2, -3, -9, -1, 1, 2, 3])        # step 7 did not converge
    path = dict(V=np.linspace(0.0, 1.1, 12), p=p, ok=np.arange(12) != 7, V_c=1.0)
    t = LS.tilt(path)
    assert t["p_deploy"] == 2 and t["p_fold"] == -3 and t["unconverged_V"] == [pytest.approx(0.7)]
    t = LS.tilt(path, dict(folds_V=[dict(V=0.55, p=-2.5)]))         # the curve of equilibria turns back first
    assert t["p_fold"] == -2.5 and "turns back" in t["p_fold_kind"]


def test_newton_converges_along_soft_modes(solver_mods):
    from reconfig import Landscape
    _, S, _ = solver_mods
    lam = np.array([1e4, 1.0, 1e-7])                 # facet, hinge and bending scales of the model
    L = Landscape(lambda x: 0.5 * np.sum(lam * x * x), lambda x: lam * x, lambda x: np.diag(lam))
    x, gn, ok = S.newton_minimize(L, np.ones(3), 1e-14, 20)
    assert ok and np.max(np.abs(x)) < 1e-10


def test_rounding_box_keeps_designs_closed(solver_mods):
    _, _, P1 = solver_mods
    box = P1.rounding_box("III", 37.1, 30.0, 0.05, 0.05)              # alpha(2) = alpha(1) in Designs III
    assert box["D_max"][0] == pytest.approx(0.09502, abs=2e-5)
    assert box["D_max"][1] == pytest.approx(0.10376, abs=2e-5)
    assert box["h_any_scaling"][0] > 1.0                             # III-C inflatable for any arc-length scaling
