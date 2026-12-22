"""Fast checks of the friction-and-creep example (examples/friction_and_creep): creep truss and frictional strip."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
EX = Path(__file__).resolve().parents[1] / "examples" / "friction_and_creep"
sys.path.insert(0, str(EX))

import creep_truss as C  # noqa: E402
import frictional_strip as S  # noqa: E402

N = 200


# ---- Part A ------------------------------------------------------------------------------------------------------

def test_energy_form_matches_the_papers_third_order_ode():
    tr = C.Truss(0.2, 0.5, De=10.0)
    sa, ta = C.release_energy_form(tr, 1.5, 1.0, 2.0, dense=True)
    sb, tb = C.release_paper_form(tr, 1.5, 1.0, 2.0, dense=True)
    T = np.linspace(0.0, min(ta, tb, 2.0) - 1e-6, 500)
    assert np.max(np.abs(sa.sol(T)[0] - sb.sol(T)[0])) < 1e-7


def test_release_force_identity():
    tr = C.Truss(0.24, 0.5)
    for x, t in ((1.5, 3.0), (1.3, 0.2), (1.9, 7.0)):
        assert tr.F_ind(x, t) == pytest.approx(tr.F_ind_paper(x, t), abs=1e-14)


def test_frozen_landscape_stationary_points():
    tr = C.Truss(0.2502, 0.5)
    assert [s["index"] for s in tr.stationary(0.0)] == [0]                 # unrelaxed: one well
    V0 = tr.V_after_hold(1.5, 6.0)
    assert [s["index"] for s in tr.stationary(V0)] == [0, 1, 0]            # natural, transition state, inverted
    nat, sad, inv = tr.wells(V0)
    assert tr.energy(1.5, V0) < sad["U"]                                   # released below the rim: stays
    assert tr.wells(tr.V_fold() * (1 - 1e-6))[2] is None                   # just below the fold value: no well


def test_energy_criterion_is_eq22_and_basin_is_eq21():
    for lam in (0.2, 0.25):
        assert C.landscape_criteria(C.Truss(lam, 0.5), 1.5)["energy"] == pytest.approx(
            C.tcrit_eq22(lam, 0.5, 1.5), abs=1e-9)
    assert C.landscape_criteria(C.Truss(0.18, 0.5), 1.3)["energy"] == pytest.approx(
        C.tcrit_eq21(0.18, 0.5, 1.3), abs=1e-9)


def test_creep_to_fold_gives_the_delay():
    tr = C.Truss(0.251, 0.5, 100.0)
    inv = tr.wells(tr.V_after_hold(1.5, 10.0))[2]
    tq = C.creep_time_to_fold(tr, inv["X"])
    _, ts = C.release_energy_form(tr, 1.5, 10.0, 50.0)
    assert ts == pytest.approx(tq, abs=0.3)                                # quasi-static drift + O(1/De)
    assert C.creep_time_to_fold(C.Truss(0.24, 0.5), 1.6) == math.inf       # relaxed truss bistable: no fold


def test_full_ode_boundary_approaches_eq22():
    b = C.boundary_full_ode(np.array([0.2]), 0.5, 1000.0, 1.5)[0]
    assert b == pytest.approx(C.tcrit_eq22(0.2, 0.5, 1.5), abs=0.01)


# ---- Part B ------------------------------------------------------------------------------------------------------

def test_small_strain_limit_of_the_pinned_strip():
    b = S.pinned_branch([1e-6], n=N)[0]
    assert math.sqrt(b["fy"]) == pytest.approx(4.4934, abs=5e-5)           # Sano et al., p. 3
    assert b["ratio"] / 1e-3 == pytest.approx(0.4451, abs=5e-5)            # Eq. (3)


def test_frictionless_shape_against_euler_cantilever():
    cf = S.cantilever_closed_form(0.2)
    p, xi0, ok = S.solve_free(0.2, np.array([-math.sqrt(cf["fy"]) * cf["alpha"] * 0.9, 0.0, cf["fy"]]), N)
    assert ok
    assert p[2] == pytest.approx(cf["fy"], rel=1e-7)
    assert xi0 == pytest.approx(-cf["xi0"], abs=1e-7)


def test_reduced_energy_slope_is_the_tip_force():
    pin = S.pinned_branch(list(np.linspace(0.02, 0.2, 10)), n=N)[-1]
    q, _ = S.solve_pinned(0.2, -0.2, pin["p"], N)
    qp, _ = S.solve_pinned(0.2, -0.2 + 1e-4, q, N)
    qm, _ = S.solve_pinned(0.2, -0.2 - 1e-4, q, N)
    dE = (S.end_state(qp, N)["E"] - S.end_state(qm, N)["E"]) / 2e-4
    assert dE == pytest.approx(q[1], rel=1e-5)


def test_chain_indices():
    from reconfig import Landscape, classify
    cf = S.cantilever_closed_form(0.2)
    pf, _, _ = S.solve_free(0.2, np.array([-math.sqrt(cf["fy"]) * cf["alpha"] * 0.9, 0.0, cf["fy"]]), N)
    k2 = 1.5 * math.pi
    p2, _, _ = S.solve_free(0.2, np.array([0.8 * k2, 0.0, k2 ** 2 * 1.05]), N)
    ch = S.Chain(100, 0.2)
    L = Landscape(ch.energy, ch.grad, ch.hess)
    a, ok_a = ch.newton(ch.from_shooting(pf, N))
    b, ok_b = ch.newton(ch.from_shooting(p2, N))
    assert ok_a and ok_b
    assert classify(L, a, tol=1e-6).index == 0
    assert classify(L, b, tol=1e-6).index == 1


def test_first_slip_jumps_close_to_the_frictionless_position():
    br = S.pinned_branch(list(np.round(np.arange(0.01, 0.1601, 0.01), 4)), n=N)
    fs = S.first_slip(0.2, br, n=N)
    assert fs["ok"]
    assert fs["eps_slip"] == pytest.approx(0.1549, abs=1e-3)               # regression value of this code
    assert -0.50 < fs["xi_stop"] < -0.45                                   # far from xi = 0


def test_slide_stops_at_kinetic_friction_with_the_tip_on_the_table():
    """The stop of a slide is converged (|fx|/fy = 0.8 mu) and admissible (fy > 0), also for a narrow held band."""
    br = S.pinned_branch(list(np.round(np.arange(0.01, 0.1001, 0.01), 4)), n=N)
    fs = S.first_slip(0.15, br, n=N)
    p = fs["p_stop"]
    assert fs["ok"]
    assert p[2] > 0
    assert abs(p[1]) / p[2] == pytest.approx(0.12, abs=1e-6)
    assert fs["xi_stop"] == pytest.approx(-0.3818, abs=1e-3)                # regression value of this code


def test_tip_lifts_off_just_past_the_frictionless_position():
    cf = S.cantilever_closed_form(0.2)
    pf, xi0, _ = S.solve_free(0.2, np.array([-math.sqrt(cf["fy"]) * cf["alpha"] * 0.9, 0.0, cf["fy"]]), N)
    xl, pl = S.lift_off(0.2, pf, xi0, N)
    assert xl == pytest.approx(-0.5440, abs=2e-4)
    assert 0 < pl[2] < 1e-3                                                # normal force just inside lift-off
    inner, outer = S.band_edges(0.2, 0.25, pf, xi0, xl, N)
    assert min(inner, outer) < -0.5351 < max(inner, outer)                 # the push-and-back state is held
