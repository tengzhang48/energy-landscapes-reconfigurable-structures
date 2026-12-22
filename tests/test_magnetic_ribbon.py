"""Fast checks of the creased magnetic ribbon set-up (examples/magnetic_ribbon/ribbon.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import reconfig.jax  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "magnetic_ribbon"))
import ribbon as rb  # noqa: E402


@pytest.fixture(scope="module")
def ribbon():
    return rb.Ribbon(n_y=1, mode="xyz")


def test_mesh_matches_published_layout(ribbon):
    """250 x-planes between the pad planes (249 intervals; the authors' mesh adds 31 in each pad), 6 layers in
    the segments and 3 in the creases."""
    X = ribbon.X
    assert len(np.unique(np.round(X[:, 0], 6))) == 250
    assert X[:, 2].max() - X[:, 2].min() == pytest.approx(1.8)
    assert len(ribbon.hexes_np) == (11 + 17 + 17 + 11) * 3 + (62 + 69 + 62) * 6


def test_mirror_relations(ribbon):
    """E_L(X, phi) = E_R(MX, -phi); the centre and flat patterns are their own mirror images."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    X = ribbon.compressed_flat()
    s = (X[:, 0] - X[:, 0].min()) / np.ptp(X[:, 0])
    X[:, 2] += 6 * np.sin(np.pi * s) ** 2 + 2 * np.sin(3 * np.pi * s) + 0.05 * rng.standard_normal(len(X))
    X[:, 2] += (rb.WALL["z"] + 0.1) - X[~ribbon.fixed, 2].min()
    d, perm = cKDTree(ribbon.X).query(ribbon.X * np.array([-1, 1, 1]))
    assert d.max() < 1e-9
    XM = X[perm] * np.array([-1, 1, 1])
    u, uM = ribbon.u_of(X), ribbon.u_of(XM)
    E = ribbon.energy_jit
    for phi in (0.0, 37.0, 200.0):
        h, hm = ribbon.field(0.01, phi), ribbon.field(0.01, -phi)
        assert float(E(u, h, ribbon.coeff["left"])) == pytest.approx(float(E(uM, hm, ribbon.coeff["right"])), rel=1e-13)
        for p in ("center", "flat"):
            assert float(E(u, h, ribbon.coeff[p])) == pytest.approx(float(E(uM, hm, ribbon.coeff[p])), rel=1e-13)


def test_flat_pattern_acts_only_on_step_faces(ribbon):
    """Uniform axial remanence: at the free nodes the magnetic forces vanish except on the six step
    faces where a segment (6 layers) meets a half-thickness crease (3 layers)."""
    c = np.asarray(ribbon.coeff["flat"])
    X = ribbon.X + np.array([rb.X_CENTRE, 0.0, rb.Z_CENTRE])
    steps = [12.6, 31.3, 36.4, 57.1, 62.2, 80.9]
    on_step = np.zeros(len(X), bool)
    for xs in steps:
        on_step |= np.isclose(X[:, 0], xs) & (X[:, 2] > 0.9 - 1e-9)
    free = ~ribbon.fixed
    assert np.abs(c[free & ~on_step]).max() < 1e-9 * rb.G
    assert np.abs(c[free & on_step]).max() > 10.0
