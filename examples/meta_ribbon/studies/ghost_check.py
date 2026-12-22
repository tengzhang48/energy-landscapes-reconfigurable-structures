"""The kinked ring's barrier between neighbouring saddles against the stiffness of the ghost rows (Part 2.1).

    python studies/ghost_check.py

The ghost rows (one row of triangles outside each free edge, Young's modulus ghost_ratio times the strip's) make
every boundary edge of the strip a hinge whose angle the strip sets itself. They are a device for a moment-free
edge and carry 2e-5 of the band's energy. At the mitred corners of the kinked saddle they are strained. Here the
stable saddle A and the transition state between two neighbouring copies at psi = 80 deg (from
studies/rolling.py) are refined by Newton steps for ghost_ratio = 1e-6 (the example's value), 1e-5 and 1e-4; for
each: the strip energies, the ghost energies, the indices, and the barrier of the strip energy and of the whole
energy that is minimised.

Writes results/ghost_check_kinks_N8.json.
"""
from __future__ import annotations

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

import jax.numpy as jnp  # noqa: E402

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402
from switching import refine_free  # noqa: E402


def main():
    t0 = time.time()
    psi = np.deg2rad(80.0)
    xa0 = load_state("rolling_kinks_N8_A.npy")
    xt0 = load_state("rolling_kinks_N8_TS.npy")
    rows = []
    for ratio in (1e-6, 1e-5, 1e-4):
        R = Ring("kinks", 8, start="band", ghost_ratio=ratio)
        row = dict(ghost_ratio=ratio)
        for nm, x0 in (("A", xa0), ("TS", xt0)):
            st = refine_free(R, np.asarray(R.full(x0)), psi, 0.0, gtol=1e-6)
            em, eb, ep, eg = (float(v) for v in R.parts(jnp.asarray(st["x"]), jnp.float64(psi), jnp.float64(0.0)))
            row[nm] = dict(E_strip=em + eb, E_membrane=em, E_bending=eb, E_ghost=eg, E_total=em + eb + ep + eg,
                           index=st["index"],
                           converged=st["converged"], grad_max=st["grad_max"])
        row["barrier_strip"] = row["TS"]["E_strip"] - row["A"]["E_strip"]
        row["barrier_total"] = row["TS"]["E_total"] - row["A"]["E_total"]
        rows.append(row)
        print(f"ghost ratio {ratio:.0e}: A strip {row['A']['E_strip']:.7f} ghost {row['A']['E_ghost']:.2e} index "
              f"{row['A']['index']} (conv {row['A']['converged']}); TS strip {row['TS']['E_strip']:.7f} ghost "
              f"{row['TS']['E_ghost']:.2e} index {row['TS']['index']} (conv {row['TS']['converged']}); barrier strip "
              f"{row['barrier_strip']:.6f}, whole energy {row['barrier_total']:.6f}", flush=True)
    out = dict(psi_deg=80.0, rows=rows, seconds=time.time() - t0)
    (HERE / "results" / "ghost_check_kinks_N8.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
