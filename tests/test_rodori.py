"""Fast checks of the curved rod and rod assembly (examples/rodori): the values quoted in its README."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "rodori"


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


rod, paths = _load("rod", "paths")


def stored(name):
    return np.load(FOLDER / "data" / f"{name}.npz")


def test_three_shapes_at_a_shortening_of_073():
    """Outward bow, transition state and folded shape of the 1.27-turn rod, corrected from the stored branches."""
    material = rod.LEANZA["1.27"]
    unit_mJ = 1000 * material.weak / material.length
    states = []
    for name in ("planar", "switched", "downhill"):
        branch = stored("leanza_1.27_" + name)
        reference = branch["reference"] if name == "downhill" else None
        model = rod.Rod(material, 32, reference=reference)
        z = branch["z"]
        state = model.at_shortening(z[np.argmin(abs(z[:, -1] - 0.73))], 0.73)
        states.append((model.index(state)[0], model.observables(state)[0] * unit_mJ))
    assert [index for index, _ in states] == [0, 1, 0]
    assert [energy for _, energy in states] == pytest.approx([27.08643, 27.20630, 9.08474], abs=5e-5)


def test_second_instability_on_24_elements():
    model = rod.Rod(rod.LEANZA["1.27"], 24)
    onset = paths.onset(model, paths.planar(model, -1, step=0.12))[-1]
    stored_refinement = json.loads((FOLDER / "data" / "summary.json").read_text())["mesh_refinement"]
    assert onset == pytest.approx(stored_refinement["24"]["1.27"], abs=1e-6)
    assert onset == pytest.approx(0.752, abs=0.005)


def test_stored_results_against_the_papers():
    data = json.loads((FOLDER / "data" / "summary.json").read_text())
    theory = {"0.5": 0.839, "1.27": 0.752, "1.75": 0.654, "2.0": 0.588}
    for key, value in theory.items():
        assert data["mesh_refinement"]["64"][key] == pytest.approx(value, abs=0.001)
    fold, unfold = data["barrier"]["48"]["barrier_J"]
    assert (round(1000 * fold, 3), round(1000 * unfold, 2)) == (0.126, 18.13)
    length_mm = 1000 * rod.LEE["1"].length
    assert [round(data["cases"]["lee"][k]["onset"] * length_mm) for k in "123"] == [165, 173, 186]
    assert round(data["lee_mechanics"][0]["slope_N_m"]) == 208579
