"""Fast checks of the offset strip (examples/offset_beam_jumper): the values quoted in its README."""
import importlib
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "offset_beam_jumper"


def _load(*names):
    """Import modules of the example folder without leaving them in sys.modules (other examples use the same names)."""
    local = [p.stem for p in FOLDER.glob("*.py")]
    saved = {n: sys.modules.pop(n) for n in local if n in sys.modules}
    sys.path.insert(0, str(FOLDER))
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        sys.path.remove(str(FOLDER))
        for n in local:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


elastica, mechanics = _load("elastica", "mechanics")


@pytest.fixture(scope="module")
def half_offset():
    model = elastica.Elastica(40)
    return model, mechanics.solve_states(model, 0.5)


def test_two_routes_have_different_barriers(half_offset):
    _, states = half_offset
    assert [states[k]["index"] for k in ("down", "up", "left_pass", "right_pass")] == [0, 0, 1, 1]
    well = states["down"]["energy_mJ"]
    assert states["up"]["energy_mJ"] == pytest.approx(well, abs=1e-9)
    assert well == pytest.approx(mechanics.exact_well([0.6, -0.5])["energy_mJ"], abs=5e-4)
    assert states["left_pass"]["energy_mJ"] - well == pytest.approx(0.205, abs=5e-4)
    assert states["right_pass"]["energy_mJ"] - well == pytest.approx(5.844, abs=5e-4)


def test_phase_boundary_at_the_shortening_of_the_experiments():
    assert mechanics.exact_boundary(0.4) == pytest.approx(0.6021, abs=5e-5)


@pytest.mark.parametrize("station, peak, fold, state", [(0.1, 0.094, 3.42, "left_pass"),
                                                        (0.5, 0.524, 20.53, "right_pass")])
def test_push_peak_fold_and_saddle(half_offset, station, peak, fold, state):
    model, states = half_offset
    push = mechanics.analyze_probe(model, 0.5, station, states)
    assert push["peak"]["F_N"] == pytest.approx(peak, abs=5e-4)
    assert push["fold"]["D_mm"] == pytest.approx(fold, abs=5e-3)
    # continued beyond the fold, the force returns to zero at the transition state of the same route
    assert push["separation"]["F_N"] == pytest.approx(0.0, abs=1e-9)
    assert push["separation"]["energy_mJ"] == pytest.approx(states[state]["energy_mJ"], abs=1e-6)
