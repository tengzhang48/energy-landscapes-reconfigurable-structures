"""Fast checks of the pin-jointed truss model (full report in verification/pin_truss)."""
from pathlib import Path

import numpy as np
import pytest

from reconfig.landscape import fd_gradient
from reconfig.models.pin_truss import PinTruss, from_geometry

DATA = Path(__file__).resolve().parents[1] / "examples" / "multicompatible_truss" / "data"


def p2p4b(k_bar=1.0, k_plate=10.0):
    import json
    g = json.loads((DATA / "p2p4b_geometry.json").read_text())
    plates = {"moving": g["plates"]["moving"]}
    return from_geometry(g["nodes_cfg1"], [(*b["nodes"], b["l0"]) for b in g["bars"]],
                         plates, tuple(g["fixed"]), k_bar, k_plate), g


def p3p6b(k_bar=0.1, k_plate=40.0):
    import json
    g = json.loads((DATA / "p3p6b_geometry.json").read_text())
    plates = {k: v for k, v in g["plates"].items() if k != "A"}
    return from_geometry(g["nodes_cfg1"], [(*b["nodes"], b["l0"]) for b in g["bars"]],
                         plates, tuple(g["fixed"]), k_bar, k_plate), g


def test_single_bar_hand_case():
    """One bar from a fixed node: energy, gradient and stiffness in closed form."""
    t = PinTruss(nodes=[(0.0, 0.0), (3.0, 4.0)], bars=[(0, 1)], k=[2.0], l0=[5.0], fixed=(0,))
    L = t.landscape()
    # stretched by 1 along its own direction: l = 6, E = k/2 * 1^2
    u = np.array([3.6, 4.8])           # 1.2 * (3, 4)
    assert L.E(u) == pytest.approx(0.5 * 2.0 * 1.0**2)
    g = L.grad(u)
    # force pulls the node back along the unit vector (0.6, 0.8)
    assert np.allclose(g, 2.0 * 1.0 * np.array([0.6, 0.8]))
    H = L.hess(u)
    # radial stiffness k, transverse k (l - l0) / l = 2 * 1/6
    ev = np.linalg.eigvalsh(H)
    assert np.allclose(sorted(ev), sorted([2.0, 2.0 * 1.0 / 6.0]))


def test_symmetric_two_bar_state():
    """Two bars of rest length sqrt(2) to nodes at (+-1, 0): rest state at (0, 1)."""
    t = PinTruss(nodes=[(-1.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
                 bars=[(0, 2), (1, 2)], k=[3.0, 3.0], l0=[np.sqrt(2)] * 2, fixed=(0, 1))
    L = t.landscape()
    u0 = np.array([0.0, 1.0])
    assert L.E(u0) == pytest.approx(0.0)
    assert np.linalg.norm(L.grad(u0)) == pytest.approx(0.0, abs=1e-12)
    # symmetric compressed state: x gradient zero by symmetry
    u1 = np.array([0.0, 0.5])
    l = np.hypot(1.0, 0.5)
    assert L.E(u1) == pytest.approx(2 * 0.5 * 3.0 * (l - np.sqrt(2)) ** 2)
    g = L.grad(u1)
    assert g[0] == pytest.approx(0.0, abs=1e-14)
    assert g[1] == pytest.approx(2 * 3.0 * (l - np.sqrt(2)) * 0.5 / l)


@pytest.mark.parametrize("name", ["2P4B", "3P6B"])
def test_gradient_and_hessian_against_finite_differences(name):
    t, g = p2p4b() if name == "2P4B" else p3p6b()
    L = t.landscape()
    rng = np.random.default_rng(0)
    for x0, spread in [(np.asarray(g["nodes_cfg1"]), 0.0), (np.asarray(g["nodes_cfg1"]), 0.4)]:
        u = t.pack(x0 + spread * (rng.random(x0.shape) - 0.5))
        assert np.max(np.abs(L.grad(u) - fd_gradient(L.energy, u))) < 1e-7
        Hfd = np.zeros((u.size, u.size))
        for i in range(u.size):
            e = np.zeros(u.size)
            e[i] = 1e-6
            Hfd[:, i] = (L.grad(u + e) - L.grad(u - e)) / 2e-6
        assert np.max(np.abs(L.hess(u) - Hfd)) < 1e-5


@pytest.mark.parametrize("name", ["2P4B", "3P6B"])
def test_multi_compatibility_at_the_prescribed_poses(name):
    """Zero energy and force at each prescribed configuration, Hessian definite."""
    t, g = p2p4b() if name == "2P4B" else p3p6b()
    L = t.landscape()
    tol = 2e-5 if name == "2P4B" else 1e-9   # Table 1 prints four decimals
    for cfg in ["nodes_cfg1", "nodes_cfg2", "nodes_cfg3"]:
        u = t.pack(g[cfg])
        assert L.E(u) < tol, (cfg, L.E(u))
        assert np.linalg.norm(L.grad(u)) < (1e-2 if name == "2P4B" else 1e-4), cfg
        assert np.linalg.eigvalsh(L.hess(u)).min() > 0.0, cfg
