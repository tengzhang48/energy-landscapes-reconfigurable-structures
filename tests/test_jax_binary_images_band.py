"""Checks of the JAX binary-image search (reconfig.jax.binary_images) and elastic band
(reconfig.jax.elastic_band) on landscapes with known answers.

E(x, y) = (x^2 - 1)^2 + (y - a x^2)^2 has minima at (+-1, a) with E = 0 and a
saddle at (0, 0) with E = 1; the straight line between the minima peaks at
E = 1 + a^2 (as in test_core.py and test_jax.py).
"""
import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax.numpy as jnp  # noqa: E402

from reconfig.jax.binary_images import bitss  # noqa: E402
from reconfig.jax.elastic_band import interpolate, neb  # noqa: E402

A = 1.0
PLAN = rj.plan_sparse_hessian([], 1, dof=2)


def curved(X):
    x, y = X[0], X[1]
    return (x ** 2 - 1) ** 2 + (y - A * x ** 2) ** 2


def tilted(X):
    """Unequal wells: the right well is 0.6 higher (barrier out of it about 0.4)."""
    return curved(X) + 0.3 * X[0] + 0.0 * X[1]


@pytest.mark.parametrize("eb_reference", ["max", "mean"])
def test_bitss_meets_at_the_saddle(eb_reference):
    r = bitss(curved, jnp.array([-1.0, A]), jnp.array([1.0, A]), f=0.5, stop_fraction=1e-4, gtol=1e-12,
              eb_reference=eb_reference)
    assert r.inner_failures == 0
    assert r.distance < 1e-3 and np.allclose(r.midpoint, [0.0, 0.0], atol=1e-3)
    x, g, _ = rj.newton_refine(curved, r.midpoint, PLAN, gtol=1e-12)
    assert np.allclose(x, [0.0, 0.0], atol=1e-10)
    # the history shows the distance following the shrinking target and equal energies
    h = r.history[-1]
    assert h["distance"] < 2 * h["target"] and abs(h["E1"] - h["E2"]) < 1e-6


def test_bitss_with_unequal_wells():
    xa = rj.find_minimum(tilted, jnp.array([-1.0, A]), gtol=1e-12, max_step=0.1).x
    xb = rj.find_minimum(tilted, jnp.array([1.0, A]), gtol=1e-12, max_step=0.1).x
    r = bitss(tilted, xa, xb, f=0.2, stop_fraction=1e-4, gtol=1e-12)
    x, g, _ = rj.newton_refine(tilted, r.midpoint, PLAN, gtol=1e-12)
    w, _, index = rj.sparse_lowest_eigenvalues(rj.sparse_hessian(tilted, x, PLAN), k=2)
    assert index == 1 and abs(x[0]) < 0.2


def test_bitss_refuses_two_images_in_one_basin():
    with pytest.raises(ValueError):
        bitss(curved, jnp.array([0.9, A]), jnp.array([1.1, A]))


def test_neb_climbs_to_the_saddle_from_a_straight_start():
    band = jnp.asarray(interpolate([-1.0, A], [1.0, A], 11))
    r = neb(curved, band, k=1.0, ftol=1e-9, dt=0.02, dt_max=0.1, max_move=0.05)
    assert r.converged and r.climbing > 0
    assert np.allclose(r.saddle, [0.0, 0.0], atol=1e-8)
    assert r.energies.max() < 1 + A ** 2


@pytest.mark.parametrize("tangent", ["improved", "bisector"])
def test_neb_without_climbing_stays_below_the_saddle(tangent):
    band = jnp.asarray(interpolate([-1.0, A], [1.0, A], 6))     # even count: no image at the top
    r = neb(curved, band, k=1.0, climb=False, tangent=tangent, ftol=1e-9, dt=0.02, dt_max=0.1, max_move=0.05)
    assert r.converged and r.climbing == -1
    assert r.energies.max() < 1.0


def test_neb_springs_restore_equal_spacing():
    """With no energy force the springs alone act: unequal images must become equally spaced
    (the restoring sign; with the opposite sign the spacing would become uneven)."""
    def flat(x):
        return 0.0 * jnp.sum(x ** 2)
    t = np.array([0.0, 0.05, 0.15, 0.2, 0.7, 1.0])[:, None]
    band = jnp.asarray(t * np.array([1.0, 2.0]))
    r = neb(flat, band, k=1.0, climb=False, ftol=1e-10, dt=0.05, dt_max=0.2, max_move=0.05)
    seg = np.linalg.norm(np.diff(r.images, axis=0), axis=1)
    assert r.converged and np.allclose(seg, seg.mean(), rtol=1e-8)


def test_bitss_matlab_route_meets_at_the_saddle():
    """BITSS solved as the authors' MATLAB code does (dogleg root solve of grad E_BITSS = 0 with
    the exact Hessian at each distance step)."""
    from reconfig.jax.second_order import bitss_matlab
    r = bitss_matlab(curved, np.array([-1.0, A]), np.array([1.0, A]), PLAN, f=0.05, stop_fraction=0.05)
    assert r.history[-1]["target"] < 0.05 * r.history[0]["target"]
    assert abs(r.history[-1]["E1"] - r.history[-1]["E2"]) < 1e-3
    x, g, _ = rj.newton_refine(curved, r.midpoint, PLAN, gtol=1e-12)
    assert np.allclose(x, [0.0, 0.0], atol=1e-10)
    assert r.counts["hessian_assemblies"] > 0 and r.counts["gradient_evaluations"] > 0


def test_neb_matlab_route_climbs_to_the_saddle():
    """The band solved as NEB_Jacobian_NewTangt(_Saddle).m: a root solve with the exact Jacobian,
    then the climbing stage; the climbing image is the saddle. The landscape is stretched ten
    times: the solver's first trust radius is 1 whatever the problem's size, and in the unit
    landscape the first climbing steps reorder the band."""
    from reconfig.jax.second_order import neb_matlab

    def stretched(X):
        return curved(X / 10.0)

    xa, xb = 10.0 * np.array([-1.0, A]), 10.0 * np.array([1.0, A])
    t = np.linspace(0, 1, 7)[1:-1, None]
    R0 = (1 - t) * xa + t * xb + np.array([0.0, -3.0]) * np.sin(np.pi * t)
    r1 = neb_matlab(stretched, xa, xb, R0, PLAN, k=1e-2, climb=False, ftol=1e-10, xtol=1e-14, gtol=1e-12)
    r2 = neb_matlab(stretched, xa, xb, r1.images[1:-1], PLAN, k=3e-2, climb=True, ftol=1e-10, xtol=1e-14,
                    gtol=1e-12, max_iter=100, max_fev=100)
    top = r2.images[int(np.argmax(r2.energies))]
    assert r1.stages[0]["root"] and r2.stages[0]["root"]
    assert np.allclose(top, [0.0, 0.0], atol=1e-6)
