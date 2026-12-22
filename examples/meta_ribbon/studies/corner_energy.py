"""Share of the kinked ring's energy in its mitred corner regions, along the stable saddle (Part 1.2).

    python studies/corner_energy.py

For the stable saddle of 8 kinks (the stored branch and its continuation, studies/kink_branch.py) at 50-130 deg:
the strip energy, the share of it in the triangles within w/2 tan(psi/2) + 1 cell of a corner seam (the mitre
region), the share of the strip's triangles there, and the energy per triangle there relative to the rest of the
strip. A region that deforms less than the rest leaves its share of the ring's rotations to the rest, which then
carries them on a shorter length.

Writes results/corner_energy_N8.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STATES = Path(os.environ.get("META_RIBBON_STATES", HERE / "states"))
STATES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import jax.numpy as jnp  # noqa: E402

from reconfig.models.gingold_shell import shell_element_terms  # noqa: E402
from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402

SOURCES = ("kink_branch_N8_one_turn_mode2.npz", "kink_branch_N8_one_turn_mode2_cont.npz")


def main():
    R = Ring("kinks", 8, start="band")
    g = R.grid
    cen_u = g.u[g.tris].mean(axis=1)                        # position of each triangle along the strip (cells)
    zs = [load_state(f) for f in SOURCES]
    lam_all = np.concatenate([z["lam"] for z in zs])
    x_all = np.concatenate([z["x"] for z in zs])
    real = np.asarray(R.real)
    out = []
    for deg in (50, 60, 70, 80, 90, 100, 110, 120, 130):
        k = int(np.argmin(np.abs(np.rad2deg(lam_all) - deg)))
        if abs(np.rad2deg(lam_all[k]) - deg) > 1.0:
            continue
        psi = float(lam_all[k])
        mesh, _ = R.rest_mesh(psi, 0.0, xp=np)
        em, eb = shell_element_terms(mesh, R.E_elem, R.nu, R.t)(jnp.asarray(np.asarray(R.full(x_all[k]))))
        e = (np.asarray(em) + np.asarray(eb)) * real
        half = (0.5 * R.w * np.tan(0.5 * psi)) / R.cell + 1.0   # mitre half-length in cells, plus one cell
        du = np.abs(((cen_u + 0.5 * R.M) % R.M) - 0.5 * R.M)    # distance to the nearest corner seam (cells)
        corner = (du <= half) & real
        rest = (~corner) & real
        f = corner.sum() / real.sum()
        r = e[corner].mean() / e[rest].mean()
        missing = f * (1.0 - r)
        out.append(dict(psi=float(np.rad2deg(psi)), E=float(e.sum()), share_E=float(e[corner].sum() / e.sum()),
                        share_triangles=float(f), density_ratio=float(r),
                        estimated_excess=float(missing / (1.0 - missing))))
        print(f"psi {np.rad2deg(psi):6.1f}: E {e.sum():8.4f}; corner regions hold {100 * out[-1]['share_E']:5.1f} % of E "
              f"on {100 * f:5.1f} % of the triangles; energy per triangle there / elsewhere {r:.3f}; estimated "
              f"excess {100 * out[-1]['estimated_excess']:.1f} %", flush=True)
    (HERE / "results" / "corner_energy_N8.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
