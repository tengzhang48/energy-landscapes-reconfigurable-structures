"""Known-answer tests for the damped-Newton landscape descent (examples/lattice_barrier/landscape.py)."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
from landscape_newton import shifted_factor, trust_region_descent, trust_step  # noqa: E402


def _rotated_double_well(n=30, eps=1e-4, seed=3):
    """E = eps (u^2 - 1)^2 + sum k_i v_i^2 / 2 in rotated coordinates q = R z, z = (u, v).

    Minima at u = +-1, v = 0 (E = 0); index-one saddle at 0 with eigenvalue -4 eps along u.
    Stiffnesses k_i span 1e-3 to 1e3, so the problem is flat along u and badly conditioned.
    """
    rng = np.random.default_rng(seed)
    R, _ = np.linalg.qr(rng.standard_normal((n, n)))
    k = np.logspace(-3, 3, n - 1)

    def z(q):
        return R.T @ q

    def fun(q):
        u, v = z(q)[0], z(q)[1:]
        return eps * (u * u - 1.0) ** 2 + 0.5 * float(np.sum(k * v * v))

    def grad(q):
        zz = z(q)
        gz = np.concatenate([[4.0 * eps * zz[0] * (zz[0] ** 2 - 1.0)], k * zz[1:]])
        return R @ gz

    def hess(q):
        zz = z(q)
        Kz = np.diag(np.concatenate([[eps * (12.0 * zz[0] ** 2 - 4.0)], k]))
        return sp.csc_matrix(R @ Kz @ R.T)

    return R, fun, grad, hess


def test_trust_step_newton_inside_and_shift_on_indefinite():
    K = sp.csc_matrix(np.diag([2.0, 3.0, 5.0]))
    g = np.array([1e-3, -2e-3, 1e-3])
    p, sigma, info = trust_step(K, g, 1.0, 0.0)
    assert sigma == 0.0
    assert np.allclose(p, -g / np.array([2.0, 3.0, 5.0]), rtol=0, atol=1e-15)
    K = sp.csc_matrix(np.diag([-1e-4, 1.0, 1e3]))
    g = np.array([1e-6, 1e-3, 1.0])
    p, sigma, info = trust_step(K, g, 0.1, 0.0)
    assert sigma > 1e-4
    assert np.linalg.norm(p) <= 1.05 * 0.1
    lu, neg = shifted_factor(K, sigma)
    assert neg == 0
    assert np.allclose((K.toarray() + sigma * np.eye(3)) @ p, -g, rtol=0, atol=1e-12)


def test_descent_from_kicked_saddle_reaches_the_minimum_on_its_side():
    R, fun, grad, hess = _rotated_double_well()
    mode = R[:, 0]
    for sign in (+1, -1):
        q0 = sign * 0.05 * mode
        q, report, history = trust_region_descent(fun, grad, hess, q0, delta0=0.05, delta_max=0.1,
                                                  gtol=1e-12, max_steps=500)
        assert report["converged"], report
        assert report["max_grad"] <= 1e-12
        assert np.allclose(R.T @ q, np.concatenate([[sign * 1.0], np.zeros(29)]), rtol=0, atol=1e-8)
        assert abs(report["energy"]) <= 1e-15
        energies = [row["energy"] for row in history]
        assert all(b <= a + 1e-15 for a, b in zip(energies, energies[1:]))
        assert max(row["step_norm"] for row in history) <= 1.05 * 0.1
        assert history[0]["index_before"] == 1          # starts in the negative-curvature region
        _, neg = shifted_factor(hess(q), 0.0)
        assert neg == 0


def test_rejected_geometry_shrinks_the_step_and_still_converges():
    R, fun, grad, hess = _rotated_double_well()
    mode = R[:, 0]

    def valid(q):                       # a wall beyond the minimum, hit by long trial steps
        return abs(float((R.T @ q)[0])) < 1.2

    q, report, history = trust_region_descent(fun, grad, hess, 0.05 * mode, valid=valid,
                                              delta0=10.0, delta_max=10.0, gtol=1e-12, max_steps=500)
    assert report["converged"], report
    assert report["rejected_trials"] >= 1
    assert np.allclose(R.T @ q, np.concatenate([[1.0], np.zeros(29)]), rtol=0, atol=1e-8)


def _curved_valley(n=8, seed=5):
    """E = (x^2-1)^2 + 5 (y - x^2 + 1)^2 + sum k_i w_i^2 / 2, rotated.

    Minima (+-1, 0), index-one saddle (0, -1) with E = 1; the MEP follows y = x^2 - 1, while the
    straight line between the minima peaks at (0, 0) with E = 6.
    """
    rng = np.random.default_rng(seed)
    R, _ = np.linalg.qr(rng.standard_normal((n, n)))
    k = np.logspace(-2, 2, n - 2)

    def parts(q):
        z = R.T @ q
        return z[0], z[1], z[2:]

    def fun(q):
        x, y, w = parts(q)
        return (x * x - 1) ** 2 + 5 * (y - x * x + 1) ** 2 + 0.5 * float(np.sum(k * w * w))

    def grad(q):
        x, y, w = parts(q)
        r = y - x * x + 1
        return R @ np.concatenate([[4 * x * (x * x - 1) - 20 * x * r, 10 * r], k * w])

    def hess(q):
        x, y, w = parts(q)
        r = y - x * x + 1
        H = np.zeros((n, n))
        H[0, 0] = 12 * x * x - 4 - 20 * r + 40 * x * x
        H[0, 1] = H[1, 0] = -20 * x
        H[1, 1] = 10.0
        H[2:, 2:] = np.diag(k)
        return sp.csc_matrix(R @ H @ R.T)

    def point(x, y):
        return R @ np.concatenate([[x, y], np.zeros(n - 2)])

    return R, fun, grad, hess, point


def _distance_to_polyline(p, P):
    best = np.inf
    for a, b in zip(P[:-1], P[1:]):
        ab = b - a
        t = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def test_string_from_straight_line_finds_the_curved_mep_and_its_saddle():
    """The relaxed string lies on the steepest-descent path from the saddle (traced independently
    with small trust-region steps) within the chord error of its image spacing, its top image is at
    the saddle energy, and Newton from the top image lands on the saddle with index one."""
    from landscape_newton import newton_stationary, string_relax
    R, fun, grad, hess, point = _curved_valley()
    saddle = point(0.0, -1.0)
    reference = [saddle]
    for sign in (+1, -1):
        states = []
        trust_region_descent(fun, grad, hess, saddle + sign * 1e-4 * R[:, 0], delta0=2e-3,
                             delta_max=5e-3, gtol=1e-10, max_steps=3000,
                             callback=lambda row, q: states.append(q.copy()))
        reference = reference + states if sign > 0 else states[::-1] + reference
    reference = np.array(reference)
    a, b = point(-1.0, 0.0), point(1.0, 0.0)
    images = np.array([(1 - t) * a + t * b for t in np.linspace(0, 1, 15)])
    assert max(fun(q) for q in images) > 5.9                      # straight line peaks near E = 6
    images, report, history = string_relax(fun, grad, hess, images, delta0=0.02, delta_max=0.02,
                                           tol_perp=1e-12, tol_move=1e-7, max_iter=1500)
    spacing = history[-1]["length"] / (len(images) - 1)
    distances = [_distance_to_polyline(q, reference) for q in images]
    assert max(distances) <= 0.5 * spacing ** 2                   # chord error of a curved path
    assert np.max(np.abs(np.array([R.T @ q for q in images])[:, 2:])) < 1e-8
    top = history[-1]["top_index"]
    assert abs(history[-1]["top_energy"] - 1.0) < 1e-3
    q, rep = newton_stationary(fun, grad, hess, images[top], gtol=1e-12)
    assert rep["converged"], rep
    assert np.allclose(R.T @ q, np.concatenate([[0.0, -1.0], np.zeros(6)]), rtol=0, atol=1e-10)
    assert all(row["index"] == 1 for row in rep["trace"])
