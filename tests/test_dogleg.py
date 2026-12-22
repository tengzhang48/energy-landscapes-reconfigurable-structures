"""The root solver of reconfig.jax.second_order on small problems with known answers."""
import numpy as np
import pytest

from reconfig.jax.second_order import _dogleg_step, dogleg_solve


class Dense:
    """A Jacobian given as a dense matrix."""

    def __init__(self, A):
        self.A = np.atleast_2d(np.asarray(A, float))

    def matvec(self, v):
        return self.A @ v

    def rmatvec(self, v):
        return self.A.T @ v

    def solve(self, r):
        return np.linalg.solve(self.A, r)


A0, F0 = np.array([[2.0, 0.0], [1.0, 1.0]]), np.array([1.0, 3.0])
J0 = Dense(A0)
G0 = J0.rmatvec(F0)
NEWTON = -np.linalg.solve(A0, F0)
CAUCHY = -(G0 @ G0) / np.sum((A0 @ G0) ** 2) * G0                      # minimiser of |F + J p|^2 along -g


def model_reduction(p):
    return 0.5 * (F0 @ F0 - np.sum((F0 + A0 @ p) ** 2))


def test_step_is_the_newton_step_inside_the_radius():
    p, reduction = _dogleg_step(J0, F0, G0, 10.0)
    assert np.allclose(p, NEWTON, atol=1e-14)
    assert np.isclose(reduction, 0.5 * F0 @ F0)                          # the linear model is solved exactly


def test_step_is_along_the_gradient_on_a_small_radius():
    p, reduction = _dogleg_step(J0, F0, G0, 1e-3)
    assert np.isclose(np.linalg.norm(p), 1e-3)
    assert np.allclose(p / np.linalg.norm(p), -G0 / np.linalg.norm(G0))
    assert np.isclose(reduction, model_reduction(p)) and reduction > 0


def test_step_between_the_cauchy_point_and_the_newton_step_lies_on_the_boundary():
    assert np.linalg.norm(CAUCHY) < np.linalg.norm(NEWTON)
    radius = 0.5 * (np.linalg.norm(CAUCHY) + np.linalg.norm(NEWTON))
    p, reduction = _dogleg_step(J0, F0, G0, radius)
    assert np.isclose(np.linalg.norm(p), radius, rtol=1e-12)
    d, e = p - CAUCHY, NEWTON - CAUCHY
    s = (d @ e) / (e @ e)
    assert 0.0 < s < 1.0 and np.allclose(d, s * e, atol=1e-12)           # on the segment from the Cauchy point
    assert np.isclose(reduction, model_reduction(p)) and reduction > model_reduction(CAUCHY)


@pytest.mark.parametrize("wrong", [lambda r: np.linalg.solve(A0, -r), lambda r: np.full(2, np.nan),
                                   lambda r: np.array([1e3, -1e3])])
def test_a_wrong_newton_step_never_does_worse_than_the_cauchy_point(wrong):
    J = Dense(A0)
    J.solve = wrong
    p, reduction = _dogleg_step(J, F0, G0, 10.0)
    assert np.all(np.isfinite(p)) and np.linalg.norm(p) <= 10.0 * (1 + 1e-12)
    assert reduction >= model_reduction(CAUCHY) * (1 - 1e-12) and np.isclose(reduction, model_reduction(p))


def rosenbrock(x):
    """F = 0 only at (1, 1); the curved valley makes plain Newton steps overshoot."""
    return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]]), lambda: Dense([[-20.0 * x[0], 10.0], [-1.0, 0.0]])


def test_finds_the_root_from_a_far_start():
    r = dogleg_solve(rosenbrock, [-1.2, 1.0], ftol=1e-12, xtol=0.0, gtol=0.0)
    assert r.root and r.status == "residual below tolerance"
    assert np.allclose(r.x, [1.0, 1.0], atol=1e-10) and r.evaluations == r.iterations + 1


def test_a_start_at_the_root_needs_no_jacobian():
    def at_root(x):
        return np.zeros(2), lambda: pytest.fail("the Jacobian was built at a root")
    r = dogleg_solve(at_root, [1.0, 1.0])
    assert r.root and r.iterations == 0 and r.evaluations == 1


def test_root_with_a_singular_jacobian_is_still_reached():
    def cubic(x):
        return np.array([x[0] ** 3 - x[1], x[1]]), lambda: Dense([[3.0 * x[0] ** 2, -1.0], [0.0, 1.0]])
    r = dogleg_solve(cubic, [1.0, 1.0], ftol=1e-10, xtol=0.0, gtol=0.0)
    assert r.root and np.max(np.abs(r.F)) <= 1e-10


def test_a_stationary_point_that_is_not_a_root_is_reported_as_such():
    def no_root(x):
        return np.array([x[0] ** 2 + 1.0]), lambda: Dense([[2.0 * x[0]]])
    r = dogleg_solve(no_root, [1.0], ftol=1e-12, xtol=0.0, gtol=1e-8)
    assert not r.root and r.status == "first-order optimal" and abs(r.x[0]) < 1e-6


def test_a_trial_point_without_a_finite_residual_is_rejected():
    def pole(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.array([1.0 - 1.0 / x[0]]), lambda: Dense([[1.0 / x[0] ** 2]])
    seen = []

    def watched(x):
        F, make = pole(x)
        seen.append(bool(np.all(np.isfinite(F))))
        return F, make
    r = dogleg_solve(watched, [3.0], ftol=1e-12, xtol=0.0, gtol=0.0)
    assert not all(seen)                                                # the solve did step onto the pole
    assert r.root and abs(r.x[0] - 1.0) < 1e-10


def test_stops_at_the_caps_and_refuses_bad_settings():
    r = dogleg_solve(rosenbrock, [-1.2, 1.0], ftol=1e-12, xtol=0.0, gtol=0.0, max_fev=3)
    assert r.status == "max_fev" and r.evaluations == 3 and not r.root
    r = dogleg_solve(rosenbrock, [-1.2, 1.0], ftol=1e-12, xtol=0.0, gtol=0.0, max_iter=2, max_fev=50)
    assert r.status == "max_iter" and r.iterations == 2
    with pytest.raises(ValueError):
        dogleg_solve(rosenbrock, [-1.2, 1.0], eta=0.3)
