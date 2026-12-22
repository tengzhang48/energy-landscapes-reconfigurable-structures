"""Checks of Newton minimisation and pseudo-arclength continuation (reconfig.jax).

E(x, y; f) = (x^2 - 1)^2 + (y - a x^2)^2 - f x. Stationary points lie on the
valley y = a x^2 with 4 x (x^2 - 1) = f. The left minimum (x < 0) meets the
saddle at a fold where 12 x^2 = 4: x_c = -1/sqrt(3), f_c = 8 / (3 sqrt(3)).
Near the fold the barrier is (4 sqrt(2) / 3) |A|^(3/2) |b|^(-1/2) |f - f_c|^(3/2)
with A = phi . dF/df and b = d^3E/dxi^3 along the null vector phi.
"""
import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.jax.continuation import continuation  # noqa: E402
from reconfig.jax.newton import newton_minimize, newton_stationary  # noqa: E402

A = 0.7
F_C = 8.0 / (3.0 * np.sqrt(3.0))
PLAN = rj.plan_sparse_hessian([], 1, dof=2)


def tilted(X, f):
    x, y = X[0], X[1]
    return (x ** 2 - 1) ** 2 + (y - A * x ** 2) ** 2 - f * x


def cubic(X, lam):
    return X[0] ** 3 / 3.0 - lam * X[0]


def test_newton_minimize_finds_minima_and_counts():
    for x0, want in [([-0.3, 0.9], -1.0), ([0.2, -0.5], 1.0)]:
        r = newton_minimize(tilted, jnp.array(x0), PLAN, args=(0.0,), gtol=1e-12)
        assert r.converged and abs(r.x[0] - want) < 1e-10 and abs(r.x[1] - A) < 1e-10
        # one Hessian (2 products: 2 unknowns, one colour) per accepted step at most
        assert r.n_hvp % 2 == 0 and r.n_hvp <= 2 * r.steps and r.n_grad <= r.steps + 1
    # From the saddle region a shifted step still goes downhill.
    r = newton_minimize(tilted, jnp.array([1e-3, 0.0]), PLAN, args=(0.0,), gtol=1e-12)
    assert r.converged and abs(abs(r.x[0]) - 1.0) < 1e-10


def test_newton_minimize_ends_when_the_hessian_is_zero(monkeypatch):
    """Check of 13 Nov 2026 (claim 2.5.2): E = sum(x) has H = 0, and the factor-of-four search for a
    positive-definite shift started at mu = 1e-12 x 0 = 0 and never ended. The factorisations are counted
    and stopped after 200 here, so that the old code fails instead of hanging."""
    import reconfig.jax.newton as NW
    calls = [0]
    factor = NW._factor_pd

    def counted(H, mu):
        calls[0] += 1
        if calls[0] > 200:
            raise RuntimeError("endless shift search")
        return factor(H, mu)

    monkeypatch.setattr(NW, "_factor_pd", counted)
    r = newton_minimize(lambda x: jnp.sum(x), jnp.zeros(5), rj.plan_sparse_hessian([], 5, dof=1))
    assert not r.converged and "Hessian is zero" in r.message and calls[0] == 1


def test_newton_stationary_reaches_the_saddle():
    r = newton_stationary(tilted, jnp.array([0.05, 0.01]), PLAN, args=(0.0,), gtol=1e-12)
    assert r.converged and np.allclose(r.x, [0.0, 0.0], atol=1e-10)


def test_continuation_passes_a_fold_in_one_unknown():
    plan = rj.plan_sparse_hessian([], 1, dof=1)
    b = continuation(cubic, jnp.array([1.0]), 1.0, plan, direction=-1, ds=0.05, ds_max=0.1,
                     lam_max=1.0 + 1e-9, max_points=200, gtol=1e-12)
    assert len(b.folds) == 1 and b.folds[0]["located"]
    assert abs(b.folds[0]["lam"]) < 1e-9
    x = b.x[:, 0]
    assert np.allclose(x ** 2, b.lam, atol=1e-10)                 # on the branch x^2 = lam
    assert set(b.index[x > 1e-3]) == {0} and set(b.index[x < -1e-3]) == {1}
    assert b.lam[-1] >= 1.0                                         # came back up on the other side


def test_continuation_fold_position_and_barrier_law():
    # start at the left minimum for f = 0 and increase f through the fold
    b = continuation(tilted, jnp.array([-1.0, A]), 0.0, PLAN, ds=0.05, ds_max=0.2, lam_min=-0.5,
                     max_points=400, gtol=1e-12, stop_after_folds=1)
    fold = b.folds[0]
    assert fold["located"] and abs(fold["lam"] - F_C) < 1e-9
    assert abs(fold["x"][0] + 1 / np.sqrt(3.0)) < 1e-6
    # normal form at the fold
    phi = fold["null_vector"]
    xf = jnp.asarray(fold["x"])
    dF = jax.jvp(lambda f: jax.grad(tilted)(xf, f), (F_C,), (1.0,))[1]
    a_coef = float(np.dot(phi, np.asarray(dF)))
    e1 = lambda s: tilted(xf + s * jnp.asarray(phi), F_C)
    b_coef = float(jax.grad(jax.grad(jax.grad(e1)))(0.0))
    pref = 4 * np.sqrt(2) / 3 * abs(a_coef) ** 1.5 / np.sqrt(abs(b_coef))
    # barrier between the left minimum and the saddle just before the fold
    for eps in (1e-2, 1e-3, 1e-4):
        f = F_C - eps
        xm = newton_minimize(tilted, jnp.array([-0.7, A * 0.49]), PLAN, args=(f,), gtol=1e-13).x
        xs = newton_stationary(tilted, jnp.array([-0.45, A * 0.2]), PLAN, args=(f,), gtol=1e-13).x
        assert xm[0] < -1 / np.sqrt(3) < xs[0] < 0
        barrier = float(tilted(jnp.asarray(xs), f) - tilted(jnp.asarray(xm), f))
        assert barrier == pytest.approx(pref * eps ** 1.5, rel=3 * np.sqrt(eps))
