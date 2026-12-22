"""Survey methods for small models, on landscapes whose stationary points are known exactly.

Double well: E = (x^2 - 1)^2 + c y^2, minima (+-1, 0), saddle (0, 0); at a minimum the Hessian is
diag(8, 2c), so the softest mode points at the saddle only if 2c > 8.
Egg box: E = (x^2 - 1)^2 + 2 (y^2 - 1)^2, nine stationary points: minima (+-1, +-1), saddles
(+-1, 0) (unstable along y) and (0, +-1) (unstable along x), maximum (0, 0) with eigenvalues -4, -8.
"""
import numpy as np
import pytest

from reconfig import (CountingLandscape, Landscape, basin_hopping, classify, connect_saddle, gentlest_ascent,
                      hisd, lowest_route, min_mode_climb, newton_stationary_points, random_start_minima,
                      refine_saddle, solution_landscape, string_method, uniform_starts)


def double_well(c=10.0):
    return Landscape(lambda p: (p[0] ** 2 - 1) ** 2 + c * p[1] ** 2,
                     lambda p: np.array([4 * p[0] * (p[0] ** 2 - 1), 2 * c * p[1]]),
                     lambda p: np.array([[12 * p[0] ** 2 - 4, 0.0], [0.0, 2 * c]]))


def egg_box():
    return Landscape(lambda p: (p[0] ** 2 - 1) ** 2 + 2 * (p[1] ** 2 - 1) ** 2,
                     lambda p: np.array([4 * p[0] * (p[0] ** 2 - 1), 8 * p[1] * (p[1] ** 2 - 1)]),
                     lambda p: np.diag([12 * p[0] ** 2 - 4, 24 * p[1] ** 2 - 8]))


EGG = {(sx, sy): np.array([sx, sy], float) for sx in (-1, 0, 1) for sy in (-1, 0, 1)}


def name(x, tol=1e-6):
    for k, y in EGG.items():
        if np.linalg.norm(np.asarray(x) - y) < tol:
            return k
    return None


def test_counting_counts_every_call_and_finite_differences():
    C = CountingLandscape(double_well())
    C.E([0.3, 0.1]), C.grad([0.3, 0.1]), C.hess([0.3, 0.1])
    assert C.counts.as_dict() == dict(energy=1, gradient=1, hessian=1)
    before = C.snapshot()
    C.grad([0.1, 0.2])
    assert (C.snapshot() - before).gradient == 1
    # no gradient supplied: the finite-difference gradient costs 2n energy calls
    E_only = CountingLandscape(Landscape(double_well().energy))
    E_only.grad([0.3, 0.1])
    assert E_only.counts.energy == 4 and E_only.counts.gradient == 0


def test_string_method_finds_the_saddle_of_a_curved_path():
    # a curved valley: the minimum energy path between (+-1, 0) bends through (0, 0.5)
    L = Landscape(lambda p: (p[0] ** 2 - 1) ** 2 + 2 * (p[1] - 0.5 * (1 - p[0] ** 2)) ** 2)
    res = string_method(L, [-1.0, 0.0], [1.0, 0.0], n_images=15, dt=0.05)
    assert res.converged
    x, ok = refine_saddle(L, res.saddle_guess, 1e-10)
    assert ok and np.allclose(x, [0.0, 0.5], atol=1e-7)
    assert classify(L, x).kind == "index-1 saddle"
    # the images lie on the curved path y = (1 - x^2)/2, not on the straight line
    mid = res.images[len(res.images) // 2]
    assert abs(mid[1] - 0.5 * (1 - mid[0] ** 2)) < 1e-3 and mid[1] > 0.4


def test_string_method_step_underflow_is_relative_to_the_starting_step():
    """Check of 13 Nov 2026 (claim 2.4.4): the same landscape, with an obstacle E = inf in the path,
    scaled by 1 to 1e12. The underflow test compared dt with 1e-12 * dt_safety instead of the starting
    step dt_safety / lambda_max, so the runs stopped after 58, 28, 3 and 3 iterations."""
    def make(scale):
        def E(p):
            x, y = p
            return np.inf if x * x + (y - 0.2) ** 2 < 0.01 else scale * ((x * x - 1) ** 2 + y * y)
        return Landscape(E, lambda p: scale * np.array([4 * p[0] * (p[0] ** 2 - 1), 2 * p[1]]),
                         lambda p: scale * np.array([[12 * p[0] ** 2 - 4, 0.0], [0.0, 2.0]]))

    init = np.stack([np.linspace(-1, 1, 7), 0.4 * np.sin(np.pi * np.linspace(0, 1, 7))], axis=1)
    runs = [string_method(make(s), init[0], init[-1], initial=init.copy()) for s in (1.0, 1e6, 1e11, 1e12)]
    for r in runs:
        assert (r.iterations, r.converged, r.message) == (runs[0].iterations, runs[0].converged, runs[0].message)
        assert np.allclose(r.images, runs[0].images, rtol=0.0, atol=1e-9)


def test_min_mode_climb_reaches_the_saddle_or_says_it_cannot():
    L = double_well(10.0)
    res = min_mode_climb(L, [-0.99, 0.0], [1.0, 0.0], max_step=0.02, gtol=1e-9)
    assert res.converged and np.allclose(res.x, [0.0, 0.0], atol=1e-8) and res.eigenvalue < 0
    # from (-1, 0) towards -x the energy rises without a saddle: stopped by the energy cap, not converged
    res = min_mode_climb(L, [-1.01, 0.0], [-1.0, 0.0], max_step=0.02, gtol=1e-9, max_energy=50.0)
    assert not res.converged and "max_energy" in res.message
    # with a soft y direction (c = 2) the softest mode at the minimum is y: the climb follows it up the
    # parabola and never finds the saddle, which lies along the stiff mode x
    res = min_mode_climb(double_well(2.0), [-0.99, 0.0], [1.0, 0.0], max_step=0.02, gtol=1e-9, max_energy=50.0)
    assert not res.converged and "max_energy" in res.message and abs(res.x[0] + 0.99) < 1e-6


def test_gentlest_ascent_reaches_the_saddle():
    L = double_well()
    res = gentlest_ascent(L, [-0.99, 0.01], [1.0, 0.3], dt=0.02, gtol=1e-9)
    assert res.converged and np.allclose(res.x, [0.0, 0.0], atol=1e-8)


def test_hisd_index_one_and_index_two():
    L = egg_box()
    res = hisd(L, [0.9, 0.1], np.array([[0.0], [1.0]]), dt=0.02, gtol=1e-10)
    assert res.converged and name(res.x) == (1, 0)
    res = hisd(L, [0.1, -0.15], np.eye(2), dt=0.02, gtol=1e-10)
    assert res.converged and name(res.x) == (0, 0)


def test_downward_search_follows_the_published_rule_and_upward_completes_it():
    """From the maximum (0, 0), eigenvalues -8 (along y) and -4 (along x), the rule searches every lower index:
    k = 1: push along x (smallest |eigenvalue|), climb along y: the saddles (+-1, 0);
    k = 0: descend from pushes along combinations of x and y. With equal weights (x +- y, the default) every
    descent ends in a minimum (+-1, +-1); the saddles (0, +-1), unstable along x, are not reached. With pushes
    along x or y alone (push="axes"), the descent from (0, +-eps) stays on the y axis, the stable manifold of
    (0, +-1), and ends there: all nine points. The upward search completes the map in either case."""
    L = egg_box()
    kw = dict(eps=1e-2, dt=0.02, gtol=1e-9, refine_gtol=1e-12, same_tol=1e-6, max_energy=100.0)
    down = solution_landscape(L, [0.0, 0.0], **kw)
    found = {name(n.x) for n in down.nodes}
    assert found == set(EGG) - {(0, 1), (0, -1)}
    assert all(classify(L, EGG[name(n.x)]).index == n.index for n in down.nodes)
    assert {sr["k"] for sr in down.searches if sr["parent"] == 0} == {0, 1}      # both lower indices searched
    axes = solution_landscape(L, [0.0, 0.0], push="axes", **kw)
    assert {name(n.x) for n in axes.nodes} == set(EGG)
    full = solution_landscape(L, [0.0, 0.0], upward=True, **kw)
    assert {name(n.x) for n in full.nodes} == set(EGG)


def test_random_starts_basin_hopping_and_newton_search():
    L = egg_box()
    rng = np.random.default_rng(0)
    f = random_start_minima(L, [-2, -2], [2, 2], 40, rng, same_tol=1e-5)
    assert {name(x, 1e-4) for x in f.minima} == {(1, 1), (1, -1), (-1, 1), (-1, -1)}
    h = basin_hopping(L, [0.9, 0.9], 60, step=1.5, temperature=1.0, rng=np.random.default_rng(1), same_tol=1e-5)
    assert {name(x, 1e-4) for x in h.minima} == {(1, 1), (1, -1), (-1, 1), (-1, -1)}
    st = newton_stationary_points(L, uniform_starts([-1.6, -1.6], [1.6, 1.6], 200, rng), gtol=1e-12, same_tol=1e-6)
    assert {name(x) for x in st.points} == set(EGG)
    for x, i in zip(st.points, st.indices):
        assert i == (abs(name(x)[0]) == 0) + (abs(name(x)[1]) == 0)


def test_connect_saddle_and_lowest_route():
    L = egg_box()
    c = connect_saddle(L, [1.0, 0.0], kick=1e-3, step=1e-3)
    assert {name(e, 1e-6) for e in c.ends} == {(1, 1), (1, -1)}
    assert np.allclose(c.barriers, [2.0, 2.0], atol=1e-9)
    # a network a-b-c with a direct a-c link that is higher: the easiest route goes through b
    top, states, labels = lowest_route(3, [(0, 1, 1.0, "ab"), (1, 2, 2.0, "bc"), (0, 2, 3.0, "ac")], 0, 2)
    assert top == 2.0 and states == [0, 1, 2] and labels == ["ab", "bc"]
    assert lowest_route(3, [(0, 1, 1.0, "ab")], 0, 2)[0] == np.inf


def test_connect_saddle_rejects_a_point_that_is_not_an_index_one_saddle():
    with pytest.raises(ValueError):
        connect_saddle(egg_box(), [0.0, 0.0], kick=1e-3, step=1e-3)


def test_bitss_with_very_unequal_barriers_on_the_truss():
    """Truss at h = 3.0 (the exercise of examples/von_mises_truss): the barrier out of S2 is 56 times smaller
    than out of S1. From the two states, BITSS with f = 0.5 ends in S1; with f = 0.2 it reaches the saddle."""
    import importlib.util
    from pathlib import Path

    from reconfig import bitss, find_minimum

    path = Path(__file__).resolve().parents[1] / "examples" / "von_mises_truss" / "model.py"
    spec = importlib.util.spec_from_file_location("truss_model_for_test", path)
    TM = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(TM)
    L = TM.make_landscape(**dict(TM.PARAMS, h=3.0))
    S1, S2 = find_minimum(L, [0.0, 3.0]), find_minimum(L, [0.0, -3.0])
    bad = bitss(L, S2, S1, f=0.5)
    assert classify(L, bad.saddle).kind == "minimum" and np.linalg.norm(bad.saddle - S1) < 1e-6
    assert bad.history[0][1] < L.E(S2)            # the S2 image is below E(S2) after the first round
    good = bitss(L, S2, S1, f=0.2)
    assert classify(L, good.saddle).kind == "index-1 saddle"
    ratio = (L.E(good.saddle) - L.E(S1)) / (L.E(good.saddle) - L.E(S2))
    assert ratio == pytest.approx(56.4, abs=0.05)
