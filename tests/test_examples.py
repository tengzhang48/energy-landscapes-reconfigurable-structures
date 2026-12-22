"""Every example must reproduce its published values and pass its own checks."""
import importlib.util
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FAST = ["von_mises_truss"]


def _load(name):
    folder = EXAMPLES / name
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(f"example_{name}", folder / "run.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(folder))
        sys.modules.pop("model", None)


@pytest.mark.parametrize("name", FAST)
def test_example_passes_its_checks(name):
    mod = _load(name)
    failed = [(n, d) for n, ok, d in mod.check(mod.run()) if not ok]
    assert not failed, failed


def test_truss_exercise_other_heights():
    """The README invites changing h: the pipeline must stay correct."""
    mod = _load("von_mises_truss")
    r = mod.run(dict(mod.PARAMS, h=3.0))          # very asymmetric wells
    failed = [(n, d) for n, ok, d in mod.check(r) if not ok]
    assert not failed, failed
    assert r["barrier_S2_to_S1"] == pytest.approx(0.00177, abs=1e-5)
    r = mod.run(dict(mod.PARAMS, h=2.8))          # second state gone
    assert r["single_state"]
