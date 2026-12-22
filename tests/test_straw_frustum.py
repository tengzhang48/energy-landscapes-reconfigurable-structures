"""The straw frustum (Ilssar & Kochmann 2026): model, published numbers, landscape, and the method comparison."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from reconfig import (bitss, classify, connect_saddle, gentlest_ascent, gradient_error, min_mode_climb, neb,
                      refine_saddle, solution_landscape, string_method)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_script(name, path):
    """Load an example script that does `import model`; keep no other example's `model` around."""
    sys.modules.pop("model", None)
    try:
        return _load(name, path)
    finally:
        sys.modules.pop("model", None)


M = _load("straw_frustum_model", EXAMPLES / "straw_frustum" / "model.py")
GAMMA = M.gamma_of(M.PAPER["E"], M.PAPER["h"], M.PAPER["r"], M.PAPER["R"], M.PAPER["zeta_bar"])


def test_energy_derivatives_are_eq1_as_printed():
    alpha, beta = M.coefficients(M.PAPER["E"], M.PAPER["h"], M.PAPER["r"], M.PAPER["R"])
    zb, r = M.PAPER["zeta_bar"], M.PAPER["r"]
    rng = np.random.default_rng(3)
    for zeta, phi in zip(rng.uniform(-2.5, 2.5, 5), rng.uniform(-0.25, 0.25, 5)):
        F, Mo = M.force_moment(zeta, phi, alpha, beta, zb, r)
        h = 1e-6
        dUz = (M.energy_dimensional(zeta + h, phi, alpha, beta, zb, r) - M.energy_dimensional(zeta - h, phi, alpha, beta, zb, r)) / (2 * h)
        dUp = (M.energy_dimensional(zeta, phi + h, alpha, beta, zb, r) - M.energy_dimensional(zeta, phi - h, alpha, beta, zb, r)) / (2 * h)
        assert dUz == pytest.approx(F, rel=1e-6, abs=1e-6) and dUp == pytest.approx(Mo, rel=1e-6, abs=1e-6)
        # the normalised energy (A.3) times alpha zetabar^4 is the dimensional energy
        x = np.array([zeta / zb, r * phi / zb])
        assert alpha * zb ** 4 * M.energy(x, GAMMA) == pytest.approx(M.energy_dimensional(zeta, phi, alpha, beta, zb, r), rel=1e-12, abs=1e-10)
    L = M.make_landscape(GAMMA)
    assert gradient_error(L, np.array([0.3, -0.7])) < 1e-7


def test_published_numbers():
    assert round(GAMMA, 3) == 0.398                       # p. 6
    assert round(M.gamma_c1(), 3) == 0.551                # pp. 3, 16
    # the inverted state and the maximum approach as sqrt(1 - gamma) and meet at gamma = 1 (pp. 3, 16)
    p = M.stationary_points(1 - 1e-6)
    assert np.linalg.norm(p["inverted"] - p["maximum"]) == pytest.approx(1e-3, rel=1e-9)

    def inverted_minus_bent(g):
        L, q = M.make_landscape(g), M.stationary_points(g)
        return L.E(q["inverted"]) - L.E(q["bent+"])
    # crossover at gamma = 0.292 (p. 16): the sign changes between 0.2915 and 0.2925
    assert inverted_minus_bent(0.2915) < 0 < inverted_minus_bent(0.2925)


@pytest.mark.parametrize("gamma, counts", [(0.2, (4, 4, 1)), (GAMMA, (4, 4, 1)), (0.55, (4, 4, 1)),
                                           (0.552, (2, 2, 1)), (0.75, (2, 2, 1)), (0.999, (2, 2, 1)),
                                           (1.001, (1, 0, 0)), (1.1, (1, 0, 0))])
def test_stationary_points_in_each_range(gamma, counts):
    L = M.make_landscape(gamma)
    pts = M.stationary_points(gamma)
    idx = [classify(L, x, 1e-10).index for x in pts.values()]
    assert all(np.linalg.norm(L.grad(x)) < 1e-10 for x in pts.values())
    assert (idx.count(0), idx.count(1), idx.count(2)) == counts


def test_landscape_of_the_printed_frustum():
    L = M.make_landscape(GAMMA)
    pts = M.stationary_points(GAMMA)
    c = connect_saddle(L, pts["saddle S-B+"], kick=1e-3, step=5e-3, gtol=1e-11)
    ends = [next(k for k, y in pts.items() if np.linalg.norm(y - e) < 1e-6) for e in c.ends]
    assert set(ends) == {"bent+", "stress-free"}
    barrier = dict(zip(ends, c.barriers))
    assert barrier["bent+"] == pytest.approx(0.058513, abs=1e-6)
    assert barrier["stress-free"] == pytest.approx(1.329121, abs=1e-6)
    c = connect_saddle(L, pts["saddle I-B+"], kick=1e-3, step=5e-3, gtol=1e-11)
    ends = [next(k for k, y in pts.items() if np.linalg.norm(y - e) < 1e-6) for e in c.ends]
    assert set(ends) == {"bent+", "inverted"}
    # between the thresholds the same saddle branch joins the inverted state to the stress-free one
    L2, p2 = M.make_landscape(0.75), M.stationary_points(0.75)
    c = connect_saddle(L2, p2["saddle I-B+"], kick=1e-3, step=5e-3, gtol=1e-11)
    assert {next(k for k, y in p2.items() if np.linalg.norm(y - e) < 1e-6) for e in c.ends} == {"inverted", "stress-free"}


def test_hessian_vanishes_where_four_points_meet():
    """On the axis U_pp = U_zz / 2, so at gamma = 1 the whole Hessian vanishes at (-1/2, 0)."""
    for z in np.linspace(-1.2, 1.2, 7):
        H = M.hessian(np.array([z, 0.0]), 0.6)
        assert H[1, 1] == pytest.approx(0.5 * H[0, 0])
    assert np.allclose(M.hessian(np.array([-0.5, 0.0]), 1.0), 0.0)
    assert np.allclose(M.gradient(np.array([-0.5, 0.0]), 1.0), 0.0)


def test_example_checks_pass():
    run = _load_script("straw_frustum_run", EXAMPLES / "straw_frustum" / "run.py")
    r = run.run()
    failed = [(n, d) for n, ok, d in run.check(r) if not ok]
    assert not failed, failed


def test_uniaxial_straw_matches_the_paper():
    """Six graded cells, unfolding cell 5 by pulling and pushing: 8 intermediate configurations, 217.81 mJ."""
    S = _load_script("straw_uniaxial", EXAMPLES / "straw_frustum" / "straw_uniaxial.py")
    r = S.run()
    failed = [(n, d) for n, ok, d in S.check(r) if not ok]
    assert not failed, failed
    assert r["intermediate"] == ["DDFDFD", "DDDDFD", "DDDDDD", "FDDDDD", "FFDDDD", "FFFDDD", "DFFDDD", "DDFDDD"]


def test_uniaxial_snaps_start_at_limit_points_whatever_the_round_off():
    """Where a branch ends is solved for, not left to the minimiser.

    At a limit point the energy is flat to below its round-off. When a minimiser located the snaps, the last bits of
    the arithmetic chose where a branch ended: on some processors a recorded snap flipped no cell, and on others a
    change of 1e-13 in the starting state could do the same.
    """
    S = _load_script("straw_uniaxial", EXAMPLES / "straw_frustum" / "straw_uniaxial.py")
    rng = np.random.default_rng(0)
    z0 = np.array([S.Z_F, S.Z_D] * 3)
    runs = [S.run(start=z0 + 1e-13 * rng.standard_normal(6)) for _ in range(3)]
    for r in runs:
        assert [len(s["cells"]) for s in r["snaps"]] == [1] * 9
        # each snap starts where the constrained Hessian stops being positive definite
        assert max(abs(s["softest_before"]) for s in r["snaps"]) < 1e-9
        assert r["configurations"] == runs[0]["configurations"]
        assert r["work"] == pytest.approx(runs[0]["work"], abs=1e-6)


# ------------------------------------------------------------- method behaviour on the frustum

def _setup():
    L = M.make_landscape(GAMMA)
    pts = M.stationary_points(GAMMA)
    return L, pts


def _name(pts, x, tol=1e-6):
    return next((k for k, y in pts.items() if np.linalg.norm(y - x) < tol), None)


def test_symmetric_start_ends_on_the_maximum_and_noise_fixes_it():
    """Folded -> deployed: the straight start lies on the axis phi = 0, which the band keeps, so the band
    crosses the index-2 maximum. A small random perturbation, as the paper itself adds, breaks the symmetry."""
    L, pts = _setup()
    xa, xb = pts["stress-free"], pts["inverted"]
    t = np.linspace(0, 1, 13)[:, None]
    init = (1 - t) * xa + t * xb
    s = string_method(L, xa, xb, initial=init)
    x, ok = refine_saddle(L, s.saddle_guess, 1e-12)
    assert ok and _name(pts, x) == "maximum" and classify(L, x).index == 2
    init[1:-1] += 0.05 * np.random.default_rng(0).normal(size=init[1:-1].shape)
    s = string_method(L, xa, xb, initial=init)
    x, ok = refine_saddle(L, s.saddle_guess, 1e-12)
    assert ok and _name(pts, x) in ("saddle I-B+", "saddle I-B-")
    band = neb(L, init, k=17.0, ftol=1e-6, climb_after=0.1, dt=0.02, dt_max=0.2)
    assert band.converged and _name(pts, band.saddle, 1e-5) in ("saddle I-B+", "saddle I-B-")


def test_bitss_between_non_adjacent_states_ends_in_the_state_between_them():
    L, pts = _setup()
    b = bitss(L, pts["bent+"], pts["bent-"], f=0.5, refine=False)
    # after the first round both images are below the bent energy: they left their basins
    assert b.history[0][1] < L.E(pts["bent+"]) and b.history[0][2] < L.E(pts["bent-"])
    x, ok = refine_saddle(L, b.midpoint, 1e-12)
    assert ok and _name(pts, x) == "stress-free"


def test_single_ended_from_the_bent_state():
    L, pts = _setup()
    xb = pts["bent+"]
    w, V = np.linalg.eigh(L.hess(xb))
    up = min_mode_climb(L, xb + 0.01 * V[:, 0], V[:, 0], max_step=0.02, gtol=1e-8, max_energy=250.0)
    assert up.converged and _name(pts, refine_saddle(L, up.x, 1e-12)[0]) == "saddle S-B+"
    down = min_mode_climb(L, xb - 0.01 * V[:, 0], -V[:, 0], max_step=0.02, gtol=1e-8, max_energy=250.0)
    assert not down.converged and "max_energy" in down.message
    lam = [np.linalg.eigvalsh(L.hess(y))[0] for y in down.path]
    assert min(lam) > 0                                   # it never met negative curvature
    u = np.random.default_rng(4).normal(size=2)
    u /= np.linalg.norm(u)
    D = np.linalg.norm(pts["stress-free"] - pts["inverted"])   # the length scale of the comparison example
    g = gentlest_ascent(L, xb + 0.005 * D * u, u, dt=0.1 / w[-1], gtol=1e-8, max_step=0.03 * D, max_energy=250.0)
    assert g.converged and _name(pts, refine_saddle(L, g.x, 1e-12)[0]) == "saddle I-B+"


def test_downward_search_from_the_maximum_finds_all_but_the_sb_saddles():
    """Every lower index from the maximum: k = 1 (push along the phi mode, climb along zeta) ends at the I-B
    saddles, k = 0 descents end at the stress-free and inverted states, and the I-B saddles lead to the bent
    states. The S-B saddles are not reached for any push choice; the upward search adds them."""
    L, pts = _setup()
    w = np.linalg.eigvalsh(L.hess(pts["maximum"]))
    kw = dict(eps=0.02, dt=0.1 / np.max(np.abs(w)), gtol=1e-8, refine_gtol=1e-12, same_tol=1e-6, max_energy=250.0)
    for push in ("signs", "axes", 6):
        down = solution_landscape(L, pts["maximum"], push=push, **kw)
        assert {_name(pts, n.x) for n in down.nodes} == set(pts) - {"saddle S-B+", "saddle S-B-"}, push
    full = solution_landscape(L, pts["maximum"], upward=True, **kw)
    assert {_name(pts, n.x) for n in full.nodes} == set(pts)
