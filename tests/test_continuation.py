"""Pseudo-arc-length continuation on von Mises trusses with known answers.

1. Symmetric truss (one unknown, the apex deflection w): two springs of
   stiffness k from (+-a, 0) to the apex (0, h - w). The force F = E'(w) has
   two limit points where L^3 = L0 a^2 (L the spring length, L0 its rest
   length), so w = h -+ sqrt((L0 a^2)^(2/3) - a^2).
2. The same truss pushed through a soft spring ks: the controlled end
   position d = w + E'(w) / ks turns back (snap-back) where E''(w) = -ks.
3. The two-unknown truss of examples/von_mises_truss: the load path of a
   vertical force passes F = 0 at S1, at the saddle and at S2.
4. A corner where the curve turns back by more than 90 degrees, as where a
   contact closes while the force is falling: passed with corner steps.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from reconfig import Landscape, bitss, find_minimum
from reconfig.continuation import equilibrium_path, follow, refine_on_curve

A, H, K = 1.0, 0.5, 1.0
L0 = np.hypot(A, H)


def _L(w):
    return np.hypot(A, H - w)


def _E1(w):                                   # E'(w), E = k (L - L0)^2
    return -2 * K * (_L(w) - L0) * (H - w) / _L(w)


def _E2(w):
    L = _L(w)
    return 2 * K * ((H - w) ** 2 / L**2 + (L - L0) * A**2 / L**3)


def _closed_form_limit_points():
    Ls = (L0 * A**2) ** (1 / 3)
    dz = np.sqrt(Ls**2 - A**2)
    return np.array([H - dz, H + dz])


def test_closed_form_derivatives_are_consistent():
    w = np.linspace(-0.3, 1.3, 7)
    E = lambda w: K * (_L(w) - L0) ** 2   # noqa: E731
    eps = 1e-6
    assert np.allclose((E(w + eps) - E(w - eps)) / (2 * eps), _E1(w), atol=1e-8)
    assert np.allclose((_E1(w + eps) - _E1(w - eps)) / (2 * eps), _E2(w), atol=1e-8)


def test_force_limit_points_of_the_symmetric_truss():
    def G(y):                                  # y = (w, F)
        return np.array([_E1(y[0]) - y[1]])

    def J(y):
        return np.array([[_E2(y[0]), -1.0]])

    c = follow(G, J, [0.0, 0.0], [1.0, 0.0], ds=0.01, ds_max=0.05,
               stop=lambda y: y[0] > 2 * H + 0.2)
    assert c.converged, c.message
    assert np.max(np.abs([G(y)[0] for y in c.y])) < 1e-9
    ks = c.folds(1)                            # limit points of the force
    assert len(ks) == 2
    w_lim = []
    for k in ks:
        y, _ = refine_on_curve(G, J, c, k, lambda y, t: t[1])
        w_lim.append(y[0])
    assert np.allclose(w_lim, _closed_form_limit_points(), atol=1e-8)
    # zeros of the force: rest state, symmetric (flat) state, inverted state
    zeros = [refine_on_curve(G, J, c, k, lambda y, t: y[1])[0][0] for k in c.sign_changes(c.y[:, 1])]
    assert np.allclose(zeros, [H, 2 * H], atol=1e-9)


def test_snap_back_through_a_soft_spring():
    """Prescribing d cannot pass the points where d turns back; arc length can."""
    ks_spring = 0.1                            # below max(-E'') = 2k (L0 - a)/a = 0.236

    def G(y):                                  # y = (w, d)
        return np.array([_E1(y[0]) - ks_spring * (y[1] - y[0])])

    def J(y):
        return np.array([[_E2(y[0]) + ks_spring, -ks_spring]])

    c = follow(G, J, [0.0, 0.0], [0.0, 1.0], ds=0.01, ds_max=0.05,
               stop=lambda y: y[0] > 2 * H + 0.2)
    assert c.converged, c.message
    ks = c.folds(1)                            # the control d turns back twice
    assert len(ks) == 2
    d_turn = sorted(refine_on_curve(G, J, c, k, lambda y, t: t[1])[0][0] for k in ks)
    f = lambda w: _E2(w) + ks_spring           # noqa: E731
    want = sorted([brentq(f, 0.0, H), brentq(f, H, 2 * H)])
    assert np.allclose(d_turn, want, atol=1e-8)


def test_bad_start_is_rejected():
    def G(y):
        return np.array([_E1(y[0]) - y[1]])

    def J(y):
        return np.array([[_E2(y[0]), -1.0]])

    with pytest.raises(ValueError):
        follow(G, J, [0.1, 0.0], [1.0, 0.0])   # F = 0 is not the force at w = 0.1


def _truss_model():
    folder = Path(__file__).resolve().parents[1] / "examples" / "von_mises_truss"
    spec = importlib.util.spec_from_file_location("vm_truss_model_for_continuation", folder / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_load_path_of_the_two_unknown_truss_passes_the_saddle():
    mod = _truss_model()
    L = mod.LANDSCAPE
    h = mod.PARAMS["h"]

    def hess(x, eps=1e-6):
        return np.array([(L.grad(x + eps * e) - L.grad(x - eps * e)) / (2 * eps) for e in np.eye(2)]).T

    Lh = Landscape(L.energy, L.gradient, lambda x: 0.5 * (hess(x) + hess(x).T))
    S1 = find_minimum(Lh, [0.0, h])
    S2 = find_minimum(Lh, [0.0, -h])
    c = equilibrium_path(Lh, S1, index=1, direction=-1.0, ds=0.01, ds_max=0.05, tol=1e-8,
                         stop=lambda y: y[1] < S2[1] - 0.2)
    assert c.converged, c.message
    assert len(c.folds(2)) == 2                # largest and smallest force
    zeros = c.sign_changes(c.y[:, 2])
    assert len(zeros) == 2                     # F = 0 at the saddle and at S2 (S1 is the start)

    def G(y):
        return Lh.grad(y[:2]) - y[2] * np.array([0.0, 1.0])

    def J(y):
        return np.hstack([Lh.hess(y[:2]), -np.array([[0.0], [1.0]])])

    T = refine_on_curve(G, J, c, zeros[0], lambda y, t: y[2])[0][:2]
    S2c = refine_on_curve(G, J, c, zeros[1], lambda y, t: y[2])[0][:2]
    b = bitss(Lh, S1, S2)
    assert np.linalg.norm(T - b.saddle) < 1e-6
    assert Lh.E(T) == pytest.approx(0.1733, abs=5e-5)
    assert np.linalg.norm(S2c - S2) < 1e-6


def test_corner_where_the_curve_turns_back():
    """A contact-like corner: F = E'(w) falls with slope -a, then rises with slope K after w0.
    The tangent turns by more than 90 degrees (a K > 1), so arc-length steps along the old
    tangent cannot pass; steps with w prescribed (corner_component) do."""
    a, K, w0 = 2.0, 1000.0, 1.0

    def G(y):
        w, F = y
        Ep = -a * w if w < w0 else -a * w0 + K * (w - w0)
        return np.array([Ep - F])

    def J(y):
        return np.array([[-a if y[0] < w0 else K, -1.0]])

    stop = lambda y: y[0] > w0 + 0.05           # noqa: E731
    c0 = follow(G, J, [0.0, 0.0], [1.0, 0.0], ds=0.05, ds_max=0.1, stop=stop)
    assert not c0.converged                     # stuck at the corner
    assert np.max(c0.y[:, 0]) <= w0 + 1e-6
    c1 = follow(G, J, [0.0, 0.0], [1.0, 0.0], ds=0.05, ds_max=0.1, stop=stop, corner_component=0)
    assert c1.converged, c1.message
    assert c1.corner_steps and c1.y[-1, 0] > w0
    assert np.max(np.abs([G(y)[0] for y in c1.y])) < 1e-9
    k = int(c1.sign_changes(c1.y[:, 1])[0])     # F passes zero just after the corner
    y, _ = refine_on_curve(G, J, c1, k, lambda y, t: y[1], along=0)
    assert y[0] == pytest.approx(w0 + a * w0 / K, abs=1e-10)
