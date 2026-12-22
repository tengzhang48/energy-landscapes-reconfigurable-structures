"""The ring states that the studies write and read: kept in ``$META_RIBBON_STATES`` (default ``states/`` beside this
file), not part of the repository (about 100 MB). ``load_state`` stops with the study to run first when a file is
missing (README, table of studies, gives the order and the run times)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STATES = Path(os.environ.get("META_RIBBON_STATES", HERE / "states"))

# the study that writes each file, by the start of the file name (the first match counts)
WRITERS = (
    ("sweep_creases_N8_", "studies/sweep.py creases 8 --top 70 --no-down"),
    ("sweep_creases_N6_", "studies/sweep.py creases 6"),
    ("sweep_kinks_N8_", "studies/sweep.py kinks 8 --top 44 --no-down"),
    ("crease_ts_N8_", "studies/crease_ts.py 8"),
    ("folded_N8_W200_", "studies/folded.py 8 --W 200"),
    ("folded_N8_", "studies/folded.py 8"),
    ("kink_branch_N8_one_turn_mode2_cont", "studies/kink_branch.py 8 --resume kink_branch_N8_one_turn_mode2.npz "
                                           "--tag _sides_cont"),
    ("kink_branch_N8_one_turn_mode2", "studies/kink_branch.py 8 --turns 1 --modes 2 --tag _sides"),
    ("kink_branch_N8_", "studies/kink_branch.py 8"),
    ("rolling_kinks_N8_", "studies/rolling.py kinks 8 80"),
    ("switch_kinks_N8_A_end", "studies/switch.py kinks 8 80 ... --tag _A --ends (after the held path)"),
    ("switch_kinks_N8_A_", "studies/switch.py kinks 8 80 --source rolling_kinks_N8_A.npy --blue 2,6 --red 4,0 "
                           "--dmax 0.2 --max-points 150 --tag _A"),
    ("switch_creases_N8_folds_end", "studies/switch.py creases 8 80 ... --tag _folds --ends (after the held path)"),
    ("switch_creases_N8_folds_", "studies/switch.py creases 8 80 --source crease_ts_N8_A.npz --at folds --blue 0,4 "
                                 "--red 2,6 --dmax 0.06 --max-points 150 --tag _folds"),
    ("cut_", "studies/cuts.py with the cut's first command (README, table of studies)"),
)


def writer(name: str) -> str:
    for prefix, study in WRITERS:
        if name.startswith(prefix):
            return study
    return "the study that writes it (README, table of studies)"


def require(*names: str):
    """Stop at once, before any computation, if one of the states is missing."""
    for name in names:
        if not (STATES / name).exists():
            raise SystemExit(f"missing state {name} in {STATES}: run {writer(name)} first (README, table of studies; "
                             "set META_RIBBON_STATES to use another folder)")


def load_state(name: str):
    """np.load of a stored state; a missing file stops the study with the study that writes it."""
    require(name)
    return np.load(STATES / name)
