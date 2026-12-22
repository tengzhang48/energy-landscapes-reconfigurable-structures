"""Fast checks of the swimmer (examples/feather_star_swimmer): the values quoted in its README."""
import csv
import importlib
import sys
from pathlib import Path

import pytest

pytest.importorskip("jax")

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "feather_star_swimmer"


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


run, landscape, impulse, arm_pair, graph = _load("run", "landscape", "impulse", "arm_pair",
                                                 "swimmer_stationary_graph")


@pytest.mark.parametrize("case, minima, end_work", [("original", 2, 17.01), ("trimmed", 2, 9.17),
                                                    ("treated", 1, 15.40)])
def test_fixture_path(case, minima, end_work):
    curve = landscape.load_force(case)
    points = landscape.projected_analysis(curve)[0]
    assert sum(p["index"] == 0 for p in points) == minima
    integral = curve.antiderivative()
    assert run.fixture_strokes()[case] * (integral(1.0) - integral(0.0)) == pytest.approx(end_work, abs=5e-3)


def test_faster_downstroke_raises_the_impulse():
    baseline, candidate = [impulse.integrate(s)["net_Ns_per_Cd"] for s in impulse.stroke(24)]
    assert 1000 * baseline == pytest.approx(2.58, abs=5e-3)
    assert 1000 * candidate == pytest.approx(4.64, abs=5e-3)


def test_arm_has_four_stable_shapes_and_four_transition_states():
    """The search on 8 elements per strip, and the stored search on 24 elements."""
    states = graph.discover(arm_pair.Pair(8, 45, 0.4))

    def distinct(index):
        energies = [s["energy"] for s in states if s["idx"] == index]
        return len(energies), sorted({round(e, 3) for e in energies})

    assert distinct(0)[0] == 4 and len(distinct(0)[1]) == 2
    assert distinct(1) == (4, [2.943])
    with open(FOLDER / "results" / "swimmer_stationary_points.csv") as f:
        fine = [r for r in csv.DictReader(f) if r["elements"] == "24"]
    assert sorted(int(r["index"]) for r in fine) == [0, 0, 0, 0, 1, 1, 1, 1, 3]
