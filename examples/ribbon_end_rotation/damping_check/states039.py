"""Add dL/L = 0.39 to results/states_dW040.npz (same routine as states.py)."""
import tempfile
from pathlib import Path

from common import load_states, save_states
import studies
from ribbon import Ribbon

with tempfile.TemporaryDirectory() as tmp:
    studies.RESULTS = Path(tmp)
    S = studies._dw040_states(Ribbon(200), (0.39,))
full = load_states()
full[0.39] = S[0.39]
save_states(full)
print("added 0.39", sorted(full))
