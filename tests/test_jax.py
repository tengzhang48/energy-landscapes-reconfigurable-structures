"""Checks of the JAX methods (reconfig.jax) on landscapes with known answers.

E(x, y) = (x^2 - 1)^2 + (y - a x^2)^2 has minima at (+-1, a) with E = 0 and
a saddle at (0, 0) with E = 1 (as in test_core.py).
"""
import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

A = 1.0


def curved(X):
    x, y = X[0], X[1]
    return (x ** 2 - 1) ** 2 + (y - A * x ** 2) ** 2


PLAN = rj.plan_sparse_hessian([], 1, dof=2)      # one "node" with two unknowns


def test_minimize_finds_both_minima():
    for x0, want in [([-0.8, 0.5], [-1.0, A]), ([1.2, 0.9], [1.0, A])]:
        r = rj.find_minimum(curved, jnp.array(x0), gtol=1e-12, max_step=0.1)
        assert r.converged and np.allclose(r.x, want, atol=1e-9)
        assert rj.count_below(rj.sparse_hessian(curved, r.x, PLAN)) == 0


def tilted(X, f):
    """``curved`` with a load ``f`` along x (a parameter passed as ``args``)."""
    return curved(X) - f * X[0]


def test_args_change_the_load_without_recompiling():
    from reconfig.jax.lbfgs import _minimizer
    for f in (0.1, 0.2, 0.3):
        r = rj.find_minimum(tilted, jnp.array([1.2, 0.9]), args=(f,), gtol=1e-12, max_step=0.1)
        x, y = r.x
        assert abs(4 * x * (x ** 2 - 1) - 4 * A * x * (y - A * x ** 2) - f) < 1e-10
        x, gmax, _ = rj.newton_refine(tilted, r.x + 1e-3, PLAN, args=(f,), gtol=1e-12)
        assert gmax <= 1e-12 and np.allclose(x, r.x, atol=1e-9)
    assert _minimizer(tilted, 10)[0]._cache_size() == 1     # one compile for three loads


def test_step_cap_is_respected():
    r = rj.minimize(curved, jnp.array([1.2, 0.9]), max_step=1e-3, max_iter=3, gtol=0.0)
    assert np.linalg.norm(r.x - np.array([1.2, 0.9])) <= 3e-3 + 1e-15


def test_failure_is_reported_not_hidden():
    x0 = jnp.array([0.5, 0.5])

    def walled(x):                   # finite only at x0: no step can be accepted
        return jnp.where(jnp.all(x == x0), curved(x), jnp.inf)

    r = rj.minimize(walled, x0)
    assert not r.converged and "no downhill step" in r.message
    with pytest.raises(RuntimeError):
        rj.find_minimum(walled, x0)


def test_string_climb_newton_find_the_saddle():
    a, b = np.array([-1.0, A]), np.array([1.0, A])
    st = rj.string_method(curved, a, b, n_images=11, n_steps=30, relax_iter=5,
                          max_step=lambda s: 0.02)
    assert st.energies.max() < 1 + A ** 2           # below the straight-line peak
    c, lam1, _ = rj.climb(curved, st.images[st.highest], st.tangent(), gtol=1e-6,
                          max_step=0.01)
    assert c.converged and lam1 < 0
    x, gmax, _ = rj.newton_refine(curved, c.x, PLAN, gtol=1e-12)
    assert np.allclose(x, [0.0, 0.0], atol=1e-10)
    w, _, index = rj.sparse_lowest_eigenvalues(rj.sparse_hessian(curved, x, PLAN), k=2)
    assert index == 1 and w[0] < 0 < w[1]


def test_descent_from_the_saddle_reaches_a_minimum():
    d = rj.descent(curved, np.array([1e-3, 0.0]), max_step=0.01, chunk=20, gtol=1e-10)
    assert d.end_converged and np.allclose(d.points[-1], [1.0, A], atol=1e-6)
    assert np.all(np.diff(d.energies) <= 1e-15)       # downhill all the way


def _chain(n, rng):
    """A random 3D chain of springs and bending hinges: a sparse, coupled energy."""
    X0 = np.cumsum(rng.standard_normal((n, 3)), axis=0)
    bonds = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1)
    hinges = np.stack([np.arange(n - 2), np.arange(1, n - 1), np.arange(2, n)], axis=1)
    L0 = np.linalg.norm(X0[1:] - X0[:-1], axis=1)

    def energy(x):
        X = x.reshape(-1, 3)
        L = jnp.linalg.norm(X[1:] - X[:-1], axis=1)
        u, v = X[hinges[:, 1]] - X[hinges[:, 0]], X[hinges[:, 2]] - X[hinges[:, 1]]
        c = jnp.sum(u * v, axis=1) / (jnp.linalg.norm(u, axis=1) * jnp.linalg.norm(v, axis=1))
        return jnp.sum((L - L0 * 0.9) ** 2) + 0.3 * jnp.sum(c ** 2) + 0.01 * jnp.sum(X ** 4)

    return energy, X0.ravel(), [bonds, hinges], n


def test_sparse_hessian_is_exact_and_inertia_counts():
    energy, x0, elements, n = _chain(40, np.random.default_rng(3))
    plan = rj.plan_sparse_hessian(elements, n)
    x = x0 + 0.1 * np.random.default_rng(4).standard_normal(x0.size)
    H = rj.sparse_hessian(energy, x, plan)
    Hd = np.asarray(jax.hessian(energy)(jnp.asarray(x)))
    assert np.abs(H.toarray() - Hd).max() < 1e-10 * np.abs(Hd).max()
    w = np.linalg.eigvalsh(Hd)
    for sigma in [0.0, float(w[3] + w[4]) / 2, -1.0]:
        assert rj.count_below(H, sigma) == int(np.sum(w < sigma))
    wl, _, index = rj.sparse_lowest_eigenvalues(H, k=4)
    assert index == int(np.sum(w < 0))
    assert np.allclose(wl, w[:4], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("backend", [None, "scipy"])
def test_device_sparse_hessian_matches_dense(backend):
    """SparseHessian (cuDSS on a GPU, SuperLU otherwise) against dense linear algebra."""
    energy, x0, elements, n = _chain(200, np.random.default_rng(5))
    Hs = rj.SparseHessian(energy, rj.plan_sparse_hessian(elements, n), backend=backend)
    x = x0 + 0.1 * np.random.default_rng(6).standard_normal(x0.size)
    Hd = np.asarray(jax.hessian(energy)(jnp.asarray(x)))
    assert np.abs(Hs.matrix(x).toarray() - Hd).max() < 1e-10 * np.abs(Hd).max()
    w = np.linalg.eigvalsh(Hd)
    for sigma in [0.0, float(w[5] + w[6]) / 2, -1.0]:
        assert Hs.count_below(x, sigma) == int(np.sum(w < sigma))
    wl, V, index = Hs.lowest(x, k=4)
    assert index == int(np.sum(w < 0))
    assert np.allclose(wl, w[:4], rtol=1e-8, atol=1e-10)
    lam, v, _ = Hs.lowest_mode(x)
    assert abs(lam - w[0]) < 1e-7 * np.abs(w).max()
    # Newton returns to a minimum from a small kick, and the minimum has index 0.
    xm = rj.find_minimum(energy, jnp.asarray(x0), gtol=1e-10).x
    xn, gmax, steps = Hs.newton(xm + 1e-3 * np.random.default_rng(7).standard_normal(x0.size), gtol=1e-10)
    assert gmax <= 1e-10 and np.linalg.norm(xn - xm) < 1e-6
    assert Hs.count_below(xn) == 0


def test_lowest_mode_finds_the_lowest_and_accepts_given_shifts():
    """Regression (review 1 Nov 2026): a start vector orthogonal to the lowest mode,
    and a supplied shift whose fourfold lies far below the spectrum."""
    def energy(x):
        return -x[0] ** 2 - 0.5 * x[1] ** 2 + 1.5 * x[2] ** 2      # Hessian diag(-2, -1, 3)

    Hs = rj.SparseHessian(energy, rj.plan_sparse_hessian([], 1, dof=3), backend="scipy")
    x = jnp.zeros(3)
    lam, v, _ = Hs.lowest_mode(x, v0=np.array([0.0, 1.0, 0.0]))
    assert abs(lam + 2.0) < 1e-10 and abs(abs(v[0]) - 1.0) < 1e-8
    lam, _, _ = Hs.lowest_mode(x, sigma=-1.9)
    assert abs(lam + 2.0) < 1e-10


def _diagonal_hessian(d):
    """SparseHessian of E = 0.5 sum d x^2 (one unknown per node, no coupling): H = diag(d)."""
    d = jnp.asarray(d)
    return rj.SparseHessian(lambda x: 0.5 * jnp.sum(d * x ** 2), rj.plan_sparse_hessian([], d.size, dof=1),
                            backend="scipy")


def test_lowest_mode_unconfirmed_returns_a_unit_iterate_and_a_shift():
    """Regression (check of 13 Nov 2026, claim 2.1, part D of check_2_1.py): a cluster of 20 eigenvalues
    2 x tol x scale above the lowest one makes the final inertia check fail on both attempts; lowest_mode
    then returned a random vector of norm sqrt(n), the eigenvalue of another vector, and no shift."""
    n, m = 200, 20
    rng = np.random.default_rng(5)
    raised = 0
    for _ in range(10):
        d = np.concatenate([[-1.0], np.full(m, -1.0 + 2e-3), np.linspace(0.1, 1.0, n - 1 - m - 5),
                            np.full(5, 1e5)])[rng.permutation(n)]
        Hs = _diagonal_hessian(d)
        lam, v, sigma = Hs.lowest_mode(jnp.zeros(n), require_converged=False)
        assert abs(np.linalg.norm(v) - 1.0) < 1e-12
        assert abs(lam - float(v @ (d * v))) < 1e-12 * 1e5          # the Rayleigh quotient of v itself
        assert lam < -0.99                                         # an iterate, not a random vector
        assert sigma is not None and sigma < d.min()               # a shift below the spectrum
        g = np.random.default_rng(1).standard_normal(n)
        assert abs(np.linalg.norm(g - 2 * (g @ v) * v) - np.linalg.norm(g)) < 1e-12 * np.linalg.norm(g)
        try:
            Hs.lowest_mode(jnp.zeros(n))
        except RuntimeError:
            raised += 1
    assert raised > 0              # the unconfirmed case was reached (6 of these 10 placements)


def test_lowest_mode_converged_result_is_unchanged():
    """Input 1 of the note (check_2_1.py part A): the mode converges and passes the check at the first
    attempt; the values are those of the code before the 13 Nov 2026 correction."""
    d = np.concatenate([[-1.0], np.linspace(0.1, 1.0, 3900), np.full(99, 1e5)])
    lam, v, sigma = _diagonal_hessian(d).lowest_mode(jnp.zeros(d.size), require_converged=False)
    assert sigma == pytest.approx(-1.0335844609313807, rel=1e-12)
    assert lam == pytest.approx(-0.9999998261121282, rel=1e-12)
    assert v[0] == pytest.approx(0.9999999269431307, rel=1e-12) and np.linalg.norm(v) == pytest.approx(1.0)


def test_cylinder_mesh_is_the_authors():
    """The lattice shell rebuilds the authors' mesh (their coef.txt) and is stress-free."""
    import tomllib
    from pathlib import Path
    from reconfig.models.lattice_shell import energy_terms, make_cylinder
    folder = Path(__file__).resolve().parents[1] / "examples" / "cylinder_buckling"
    exp = tomllib.loads((folder / "expected.toml").read_text())["mesh"]
    cyl = make_cylinder()
    assert (cyl.n_nodes, len(cyl.fixed), len(cyl.bonds), len(cyl.dihedrals)) == (
        exp["n_nodes"], exp["n_fixed"], exp["n_bonds"], exp["n_dihedrals"])
    assert np.allclose(sorted(set(cyl.r0)), exp["r0"], rtol=1e-14)
    assert np.allclose(sorted(set(np.degrees(cyl.phi0))), sorted(exp["phi0_deg"]), rtol=1e-12)
    es, eb = energy_terms(cyl)(jnp.asarray(cyl.X0))
    assert abs(float(es + eb)) < 1e-9
    g = jax.grad(lambda X: sum(energy_terms(cyl)(X)))(jnp.asarray(cyl.X0))
    assert float(jnp.abs(g).max()) < 1e-9


def test_climb_survives_lowest_mode_without_a_shift(monkeypatch):
    """lowest_mode may return no shift (sigma None); climb must then let the next call choose one."""
    def energy(X):
        return (X[0] ** 2 - 1) ** 2 + (X[1] - X[0] ** 2) ** 2

    H = rj.SparseHessian(energy, rj.plan_sparse_hessian([], 1, dof=2))
    monkeypatch.setattr(H, "lowest_mode",
                        lambda x, v0=None, sigma=None, require_converged=False: (1.0, np.array([1.0, 0.0]), None))
    rj.climb(energy, np.array([-0.9, 1.0]), np.array([1.0, 0.0]), hessian=H, update_every=1, max_iter=3)
