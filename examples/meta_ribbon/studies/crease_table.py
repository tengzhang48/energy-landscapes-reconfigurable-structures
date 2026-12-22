"""The two stable shapes of the creased ring, the transition state between them and the barriers, each at one
crease angle (Part 2.1).

    python studies/crease_table.py 8

At each angle of the table: the open ring (from the stored sweep and its continuation upwards), the folded star
(stored folded branch) and the transition state (the stored branch that returns from the fold) are refined by
Newton steps at exactly that angle from the nearest stored state; their energies, indices and the two barriers.
Needs the states written by studies/sweep.py, studies/crease_ts.py and studies/folded.py.

Writes results/crease_table_N<N>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STATES = Path(os.environ.get("META_RIBBON_STATES", HERE / "states"))
STATES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402
from switching import refine_free  # noqa: E402

ANGLES = (30.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    a = ap.parse_args()
    t0 = time.time()
    R = Ring("creases", a.N, start="flat")
    sw = load_state(f"sweep_creases_N{a.N}_states.npz")
    up = load_state(f"crease_ts_N{a.N}_A.npz")
    fold = load_state(f"crease_ts_N{a.N}_fold.npz")
    fd, fu = load_state(f"folded_N{a.N}_down.npz"), load_state(f"folded_N{a.N}_up.npz")
    k_turn = int(np.argmax(fold["lam"]))
    open_lam = np.concatenate([sw["phi"], up["lam"], fold["lam"][:k_turn + 1]])
    open_x = np.concatenate([sw["states"], up["x"], fold["x"][:k_turn + 1]])
    ts_lam, ts_x = fold["lam"][k_turn + 1:], fold["x"][k_turn + 1:]
    fo_lam, fo_x = np.concatenate([fd["lam"], fu["lam"]]), np.concatenate([fd["x"], fu["x"]])
    rows = []
    for deg in ANGLES:
        phi = np.deg2rad(deg)
        row = dict(phi=deg)
        for nm, lam, xs, want in (("open", open_lam, open_x, 0), ("folded", fo_lam, fo_x, 0),
                                  ("transition state", ts_lam, ts_x, 1)):
            k = int(np.argmin(np.abs(lam - phi)))
            if abs(np.rad2deg(lam[k]) - deg) > 3.0:
                continue                                  # no stored state of this family near this angle
            st = refine_free(R, np.asarray(R.full(xs[k])), 0.0, phi, gtol=1e-6)
            if not (st["converged"] and st["index"] == want):
                # Newton steps from the stored angle to the table's angle in four sub-steps
                x = xs[k]
                for t in np.linspace(0.25, 1.0, 4):
                    st = refine_free(R, np.asarray(R.full(x)), 0.0, (1 - t) * lam[k] + t * phi, gtol=1e-6)
                    x = st["x"]
            row[nm] = dict(E=st["E"], index=st["index"], converged=st["converged"], start_deg=float(np.rad2deg(lam[k])),
                           expected_index=want)
        if "transition state" in row:
            for nm in ("open", "folded"):
                if nm in row:
                    row[f"barrier {nm}"] = row["transition state"]["E"] - row[nm]["E"]
        rows.append(row)
        print(f"phi {deg:5.1f}: " + "; ".join(f"{nm} E {row[nm]['E']:.4f} index {row[nm]['index']}"
                                             for nm in ("open", "folded", "transition state") if nm in row)
              + "".join(f"; barrier out of the {nm} {row['barrier ' + nm]:.3f}" for nm in ("open", "folded")
                        if f"barrier {nm}" in row), flush=True)
    out = dict(N=a.N, rows=rows, seconds=time.time() - t0)
    (HERE / "results" / f"crease_table_N{a.N}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
