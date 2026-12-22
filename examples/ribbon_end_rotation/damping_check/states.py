"""Static states at alpha = alpha_c1 + 1e-3 (fold state, U+S- minimum, saddle s2, unstable mode), computed by the
parent example's routine studies._dw040_states and written to results/states_dW040.npz (overwrites the stored file,
keeping the case of dL/L = 0.39 that states039.py adds)."""
import tempfile
from pathlib import Path

from common import STATES, load_states, save_states
import studies
from ribbon import Ribbon

R = Ribbon(200)
with tempfile.TemporaryDirectory() as tmp:       # the parent routine keeps a cache of its own; not wanted here
    studies.RESULTS = Path(tmp)
    S = studies._dw040_states(R, (0.40, 0.38, 0.35))
save_states({**(load_states() if STATES.exists() else {}), **S})
for dL, s in S.items():
    print(dL, "alpha", s["alpha"], "release", s["E_fold"] - s["E_min_at_c1"], "barrier@c1", s["E_s2_at_c1"] - s["E_min_at_c1"],
          "barrier@alpha", s["E_s2"] - s["E_min"], "release@alpha", float(R.E(s["fold_x"], s["alpha"], dL, s["dW"])) - s["E_min"])
