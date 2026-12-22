"""Checks of the core methods on a landscape whose answers are known exactly.

E(x, y) = (x^2 - 1)^2 + (y - a x^2)^2 has minima at (+-1, a) with E = 0 and
a saddle at (0, 0) with E = 1. The valley is curved, so the straight segment
between the minima peaks at (0, a) with E = 1 + a^2, above the true barrier.
"""
import warnings

import numpy as np
import pytest

from reconfig import (Landscape, bitss, classify, descent_path, fd_gradient, find_minimum,
                      gradient_error, hessian_index, max_along_segment, neb, resample)

A = 1.0


def _energy(X):
    x, y = X
    return (x**2 - 1) ** 2 + (y - A * x**2) ** 2


def _gradient(X):
    x, y = X
    r = y - A * x**2
    return np.array([4 * x * (x**2 - 1) - 4 * A * x * r, 2 * r])


@pytest.fixture
def curved():
    return Landscape(_energy, _gradient)


def test_gradient_matches_finite_differences(curved):
    assert gradient_error(curved, np.array([0.3, -0.7])) < 1e-8


def test_finite_difference_fallback():
    L = Landscape(_energy)  # no gradient supplied
    assert np.allclose(L.grad([0.3, -0.7]), _gradient([0.3, -0.7]), atol=1e-7)


def test_minima_and_their_index(curved):
    for x0, want in [([-0.8, 0.5], [-1.0, A]), ([1.2, 0.9], [1.0, A])]:
        m = find_minimum(curved, x0)
        assert np.allclose(m, want, atol=1e-6)
        assert hessian_index(curved, m)[0] == 0


def test_saddle_has_index_one(curved):
    assert hessian_index(curved, [0.0, 0.0])[0] == 1


def test_straight_segment_overestimates_the_barrier(curved):
    E_line, where = max_along_segment(curved, [-1, A], [1, A], 2001)
    assert E_line == pytest.approx(1 + A**2, abs=1e-6)
    assert np.allclose(where, [0.0, A], atol=1e-3)


def test_bitss_finds_the_saddle(curved):
    b = bitss(curved, np.array([-1.0, A]), np.array([1.0, A]))
    assert np.allclose(b.saddle, [0.0, 0.0], atol=1e-3)
    assert curved.E(b.saddle) == pytest.approx(1.0, abs=1e-5)


def test_neb_climbs_to_the_saddle(curved):
    band = resample([[-1.0, A], [1.0, A]], 11)   # straight start, deliberately poor
    res = neb(curved, band, k=1.0)
    assert res.converged
    assert curved.E(res.saddle) == pytest.approx(1.0, abs=1e-8)
    assert hessian_index(curved, res.saddle)[0] == 1
    assert np.max(res.energies) < 1 + A**2          # lower than the straight path


def test_neb_without_climbing_stays_below_saddle(curved):
    band = resample([[-1.0, A], [1.0, A]], 6)       # even count: no image at the top
    res = neb(curved, band, k=1.0, climb=False)
    assert res.converged and res.climbing is None
    assert np.max(res.energies) < 1.0


def test_resample_is_equally_spaced():
    P = resample([[0, 0], [1, 0], [1, 3]], 9)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    assert np.allclose(seg, seg[0])
    assert np.allclose(P[0], [0, 0]) and np.allclose(P[-1], [1, 3])


def test_descent_path_goes_downhill(curved):
    pts = descent_path(curved, [0.05, 0.0], step=1e-2)
    E = np.array([curved.E(p) for p in pts])
    assert np.all(np.diff(E) < 0)
    assert np.allclose(pts[-1], [1.0, A], atol=1e-3)


# --- Failure modes found in review (2026-09-24): each must be caught, not hidden.

def _tilted_well(scale):
    """scale * [(x^2 - 1)^2 + 0.1 x]: minima near -1.0123 and 0.9873, saddle near 0.0250."""
    return Landscape(lambda x: scale * ((x[0] ** 2 - 1) ** 2 + 0.1 * x[0]),
                     lambda x: np.array([scale * (4 * x[0] * (x[0] ** 2 - 1) + 0.1)]))


@pytest.mark.parametrize("scale", [1e-14, 1.0, 1e8])
def test_results_do_not_depend_on_energy_units(scale):
    L = _tilted_well(scale)
    roots = np.sort(np.roots([4, 0, -4, 0.1]).real)          # stationary points
    m1, m2 = find_minimum(L, [-1.0]), find_minimum(L, [1.0])
    assert m1[0] == pytest.approx(roots[0], abs=1e-8)
    assert m2[0] == pytest.approx(roots[2], abs=1e-8)
    b = bitss(L, m1, m2)
    assert b.refined and b.saddle[0] == pytest.approx(roots[1], abs=1e-8)


def test_find_minimum_raises_instead_of_returning_a_bad_point():
    L = Landscape(lambda x: float(np.sum(x ** 4)), lambda x: 4 * x ** 3)
    with pytest.raises(RuntimeError, match="did not reach a stationary point"):
        find_minimum(L, [16.0, 0.0], maxiter=1, restarts=0)


def test_find_minimum_rejects_a_start_outside_the_valid_range():
    L = Landscape(lambda x: np.inf if x[0] > 1 else float(x[0] ** 2))
    with pytest.raises(ValueError):
        find_minimum(L, [2.0])


def test_finite_difference_step_is_relative():
    x = np.array([1e12 + 1.0])
    g = fd_gradient(lambda z: float(z[0] ** 2 + 2 * z[0]), x)
    assert g[0] == pytest.approx(2 * x[0] + 2, rel=1e-4)


def test_gradient_error_needs_a_supplied_gradient():
    with pytest.raises(ValueError):
        gradient_error(Landscape(lambda x: float(x[0] ** 2)), np.array([0.3]))


def test_zero_hessian_is_undetermined_not_stable():
    L = Landscape(lambda x: float(x[0] ** 6 - x[0] ** 4))   # a local maximum at 0
    c = classify(L, np.array([0.0]))
    assert c.kind == "undetermined" and c.n_zero == 1


def test_classify_kinds(curved):
    assert classify(curved, [1.0, A]).kind == "minimum"
    assert classify(curved, [0.0, 0.0]).kind == "index-1 saddle"
    bowl = Landscape(lambda x: float(-x[0] ** 2 - x[1] ** 2))
    assert classify(bowl, [0.0, 0.0]).kind == "maximum"


def test_neb_rejects_coinciding_images(curved):
    band = np.array([[-1, A], [-0.5, 0.25], [-0.5, 0.25], [0.5, 0.25], [1, A]], float)
    with pytest.raises(ValueError, match="coincide"):
        neb(curved, band)


def test_neb_stops_with_a_message_when_energy_is_not_finite():
    L = Landscape(lambda x: np.inf if abs(x[0]) < 0.1 else float((x[0] ** 2 - 1) ** 2 + x[1] ** 2))
    res = neb(L, resample([[-1.0, 0.0], [1.0, 0.0]], 11))
    assert not res.converged and "valid range" in res.message


def test_max_along_segment_refines_between_samples():
    L = Landscape(lambda x: float(np.exp(-(((x[0] - 0.5013) / 0.004) ** 2))))
    E, where = max_along_segment(L, [0.0], [1.0], n=201)    # spacing 0.005 > peak width
    assert E == pytest.approx(1.0, abs=1e-8) and where[0] == pytest.approx(0.5013, abs=1e-6)


def test_bitss_detects_a_start_with_no_barrier(curved):
    with pytest.raises(ValueError, match="does not rise"):
        bitss(curved, np.array([0.9, A]), np.array([1.1, A]))


# --- Guards added after the check of 13 Nov 2026 (claims 2.3 and 2.4 of the note checked there).

def test_neb_tangent_with_three_equal_energies():
    """E = y^2 with five images on y = 0: every energy is 0, so the improved tangent was 0/0 (NaN)."""
    L = Landscape(lambda z: z[1] ** 2, lambda z: np.array([0.0, 2 * z[1]]))
    imgs = np.stack([np.linspace(-1, 1, 5), np.zeros(5)], axis=1)
    res = neb(L, imgs)
    assert res.converged and np.all(np.isfinite(res.images)) and np.allclose(res.images, imgs)


def test_descent_path_rejects_a_step_to_a_non_finite_energy():
    """E = nan beyond x = 0.2: a step there must be refused like an uphill step (as inf already was)."""
    for grad in (None, lambda z: np.array([-1.0])):
        L = Landscape(lambda z: np.nan if z[0] > 0.2 else -z[0], grad)
        pts = descent_path(L, np.array([0.0]), step=0.15, max_steps=5)
        assert np.allclose(pts.ravel(), [0.0, 0.15, 0.1875])
        assert all(np.isfinite(L.E(p)) for p in pts)


def test_bitss_samples_the_line_alike_at_entry_and_in_the_search():
    """A barrier of width 0.003 at x = 0.1125 lies between the 21 samples of the barrier estimate but not
    between the 201 of the entry check: the search started with E0 = 0 and ended in ZeroDivisionError."""
    L = Landscape(lambda z: -z[0] * (0.5 - z[0]) + 0.5 * np.exp(-((z[0] - 0.1125) / 0.003) ** 2))
    with pytest.raises(ValueError, match="does not rise"):
        bitss(L, np.array([0.0]), np.array([0.5]))


def test_bitss_reports_a_line_through_non_finite_energy():
    def hole(z):                     # E = inf inside the disk r < 0.3 that the straight line crosses
        r2 = z[0] ** 2 + z[1] ** 2
        return np.inf if r2 < 0.09 else (z[0] ** 2 - 1) ** 2 + z[1] ** 2 + 0.05 / (r2 - 0.09)

    with pytest.raises(ValueError, match="not finite on the straight line"):
        bitss(Landscape(hole), np.array([-1.0, 0.05]), np.array([1.0, 0.05]))

    def later(z):                    # the line is finite at the start and crosses E = inf during the search
        return np.inf if z[0] ** 2 + (z[1] - 0.35) ** 2 < 0.04 else (z[0] ** 2 - 1) ** 2 + (z[1] - 0.35) ** 2

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)            # no inf * 0 = nan in the penalty forces
        with pytest.raises(RuntimeError, match="not finite on the straight line.*target distance"):
            bitss(Landscape(later), np.array([-1.0, 0.0]), np.array([1.0, 0.0]), dist_rtol=0.1, maxiter=200)
