"""Fast checks of the signal-chain example (examples/signal_chain): beam, potential, chain, landscape."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
EX = Path(__file__).resolve().parents[1] / "examples" / "signal_chain"
sys.path.insert(0, str(EX))

import potential as P  # noqa: E402
import statics as S  # noqa: E402
import verify_beam  # noqa: E402
from chain import K_SOFT, K_STIFF, Chain, crossing_times, front_speed, kinetic_per_mass  # noqa: E402


def test_cantilever_against_elastica():
    tip, gmax = verify_beam.cantilever_tip(2.0, n_el=20)
    ref = verify_beam.elastica(2.0)
    assert gmax < 1e-9
    assert tip[1] == pytest.approx(ref[1], rel=2e-3)
    assert tip[0] == pytest.approx(ref[0], rel=2e-3)


def test_fig3a_potential_has_two_wells():
    s = P.from_fig3a(17.5).summary()
    assert s["x_s1"] == pytest.approx(0.0, abs=1e-9)
    assert s["x_s0"] == pytest.approx(6.095, abs=0.01)        # regression value of the fit to the read points
    assert s["dV"] == pytest.approx(0.0849, abs=0.001)
    assert s["V_b"] > s["V_s0"] > 0


def test_chain_gradient_and_free_ends():
    ch = Chain(P.from_fig3a(17.5), np.full(7, K_SOFT))
    x = np.linspace(0.5, 5.5, 8)
    h = 1e-6
    fd = np.array([(ch.E(x + h * e) - ch.E(x - h * e)) / (2 * h) for e in np.eye(8)])
    assert np.max(np.abs(fd - ch.grad(x))) < 1e-7
    # uniform translation changes only the on-site energy (free ends: no spring to a support)
    assert ch.E(np.full(8, 1.0)) == pytest.approx(8 * float(ch.pot.v(1.0)), rel=1e-12)


def test_kinetic_energy_law():
    """E/v = DeltaV/(2 gamma) for a steady front (p. 9726)."""
    ch = Chain(P.from_fig3a(17.5), np.full(39, K_SOFT))
    t, X, V = ch.simulate(ch.step_state(1), np.zeros(40), 400.0, dt=0.004, save_every=10, hold=(0, ch.x_s1))
    tc = crossing_times(ch, t, X)
    v, _ = front_speed(ch, t, X, np.arange(12, 33))
    sel = (t >= tc[12]) & (t <= tc[32])
    assert np.mean(kinetic_per_mass(V)[sel]) / v == pytest.approx(ch.dV / (2 * ch.gamma), rel=2e-3)


def test_pinned_front_below_threshold():
    pot = P.from_fig3a(17.5)
    ch = Chain(pot, np.full(19, 0.005))
    a, ok_a = S.newton(ch, ch.step_state(10))
    b, ok_b = S.newton(ch, ch.step_state(11))
    g = ch.step_state(10)
    g[10] = pot.summary()["x_b"]
    c, ok_c = S.newton(ch, g)
    assert ok_a and ok_b and ok_c
    assert [S.kind(ch, x)[1] for x in (a, b, c)] == [0, 0, 1]
    assert ch.E(b) - ch.E(a) == pytest.approx(-pot.summary()["dV"], rel=1e-6)


def test_no_pinned_front_at_paper_stiffness():
    """At k = 80 N/m the energy falls by about DeltaV per unit with no stationary point (no barrier)."""
    pot = P.from_fig3a(17.5)
    ch = Chain(pot, np.full(29, K_SOFT))
    pr = S.profile(ch, ch.step_state(14), np.arange(14.0, 16.0 + 1e-9, 0.1))
    assert pr["ok"].all()
    assert np.all(pr["lam"] < 0)


def test_diode_interface_barrier_one_way():
    pot = P.from_fig3a(17.5)
    ch = Chain(pot, np.array([K_SOFT] * 25 + [K_STIFF] * 24))
    ps = np.arange(20.0, 38.0 + 1e-9, 0.1)
    fwd = S.stationary_on_profile(ch, S.profile(ch, ch.step_state(20, left=True), ps))
    bwd = S.stationary_on_profile(ch, S.profile(ch, ch.step_state(20, left=False), ps))
    assert sorted(s["index"] for s in fwd) == [0, 1]
    assert bwd == []
    E = {s["index"]: s["energy"] for s in fwd}
    assert E[1] - E[0] == pytest.approx(1.4369, abs=2e-3)       # regression value of this example


def test_diode_energy_on_arrival_below_barrier_at_paper_damping():
    """The total energy H falls monotonically, and at gamma = 0.08 N s/m H - E_frozen on arrival is below the barrier."""
    import diode_energy
    pot = P.from_fig3a(17.5)
    ch = Chain(pot, np.array([K_SOFT] * 25 + [K_STIFF] * 24))
    st = S.stationary_on_profile(ch, S.profile(ch, ch.step_state(20), np.arange(20.0, 38.0 + 1e-9, 0.1)))
    fz = [s for s in st if s["index"] == 0][0]
    sd = [s for s in st if s["index"] == 1][0]
    r = diode_energy.run_one(0.08, pot, fz["energy"], sd["energy"], fz["x"], t_end=400.0)
    assert r["H_monotone"]
    assert r["arrival"][22.0]["H_minus_frozen"] == pytest.approx(0.162, abs=0.002)   # regression value
    assert r["arrival"][22.0]["H_minus_frozen"] < r["barrier"]
    assert not r["crossed"]


def test_estimated_inputs_follow_from_the_stored_photo_readings():
    import photo_estimates
    est = photo_estimates.load_estimates()
    assert est["t"] == (0.389, None, 0.69)      # the photograph bounds the thickness from above only
    assert est["L"] == (6.3, 7.0, 7.3)
    assert est["spacing"] == (11.9, 12.2, 13.35)
    res = photo_estimates.summary(__import__("json").loads(photo_estimates.PIXELS_FILE.read_text()), quiet=True)
    # the sharper side of every beam is an outline: its ramp equals the blur of a straight edge within 0.3 px
    assert max(abs(r - res["blur_ramp_px"]) for r in res["thickness"]["ramp_sharp_px"]) < 0.3
