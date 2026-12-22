"""Paths and the stored static states of the damping check. Paths are relative to this file.

The ribbon model, the time stepping and the static solver are those of the parent example
(examples/ribbon_end_rotation)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE.parent)]

STATES = HERE / "results" / "states_dW040.npz"
KEYS = ("dW", "alpha_c1", "alpha_c2", "alpha", "fold_x", "E_fold", "x_min", "E_min", "x_s2", "E_s2",
        "v_unstable", "E_s2_at_c1", "E_min_at_c1")


def save_states(S, path=STATES):
    """Write {dL/L: state} as plain arrays named <100 dL/L>_<key>."""
    np.savez_compressed(path, **{f"{round(100 * dL):03d}_{k}": np.asarray(S[dL][k]) for dL in S for k in KEYS})


def load_states(path=STATES):
    S = {}
    with np.load(path) as z:
        for name in z.files:
            tag, k = name.split("_", 1)
            v = z[name]
            S.setdefault(int(tag) / 100, {})[k] = v.item() if v.ndim == 0 else v
    return S
