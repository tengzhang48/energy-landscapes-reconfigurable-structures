"""Refine the highest images of a saved string (checkpoint or final) to the nearest stationary point
by undamped Newton (``landscape_newton.newton_stationary``) and compare with the verified saddle S."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landscape_newton import newton_stationary  # noqa: E402
from landscape_descent import Released, load_branch, sha  # noqa: E402


def main():
    source = Path(sys.argv[1])
    label = sys.argv[2]
    R = Released(0.8)
    b = load_branch(0.8)
    q_S = np.concatenate([b["x"][-1], [b["control"][-1]]])
    with np.load(source) as d:
        images = np.array(d["images"])
    energies = np.array([R.energy(q) for q in images])
    top = int(np.argmax(energies))
    out = dict(source=source.name, label=label, top_image=top, energies=energies.tolist(),
               distances_to_S_mm=[float(np.linalg.norm(q - q_S)) for q in images], refined={})
    for k in (top, top - 1, top + 1):
        if not 0 < k < len(images) - 1:
            continue
        q, rep = newton_stationary(R.energy, R.gradient, R.hessian, images[k], valid=R.valid,
                                   gtol=1e-10, max_steps=60, max_step=5.0)
        entry = dict(start_image=k, start_energy_Nmm=float(energies[k]),
                     start_distance_to_S_mm=float(np.linalg.norm(images[k] - q_S)),
                     status=rep["status"], converged=rep["converged"], steps=rep["steps"],
                     indices_along_newton=[row["index"] for row in rep["trace"]],
                     end_energy_Nmm=R.energy(q), end_energy_minus_E_S_Nmm=R.energy(q) - R.energy(q_S),
                     end_max_full_gradient_N=rep["max_grad"],
                     end_distance_to_S_mm=float(np.linalg.norm(q - q_S)),
                     end_max_abs_coordinate_difference_to_S_mm=float(np.max(np.abs(q - q_S))),
                     end_separation_mm=float(q[-1]), end_shear_mm=R.shear(q), end_q_sha256=sha(q))
        if rep["max_grad"] <= 2e-8:
            c = R.census(q)
            entry["census"] = {key: c[key] for key in ("negatives_below_shift", "nearest_zero_eigenvalues_N_per_mm",
                                                       "released_classification", "maximum_unforced_gradient_N")}
        out["refined"][str(k)] = entry
        print(json.dumps(entry), flush=True)
    path = HERE / "results" / "landscape" / f"string_refine_{label}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
