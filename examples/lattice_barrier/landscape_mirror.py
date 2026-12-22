"""Mirror check: reflect a released state x -> -x through the node mirror map of the
seeded reference mesh and evaluate the released energy and gradient of the mirror image."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landscape_descent import CASES, Released, load_branch, sha  # noqa: E402


def mirror_state(R, q):
    X0 = R.model.mesh.X0
    dist, partner = cKDTree(X0).query(X0 * np.array([-1.0, 1.0]))
    X = R.system.coordinates(q[:-1], float(q[-1]))
    Xm = X[partner] * np.array([-1.0, 1.0])
    qm = np.concatenate([Xm.ravel()[R.system.free_idx], [q[-1]]])
    rebuilt = R.system.coordinates(qm[:-1], float(qm[-1]))
    return qm, float(dist.max()), float(np.max(np.abs(rebuilt - Xm)))


def main():
    local = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    tag = CASES[local]["tag"]
    R = Released(local)
    b = load_branch(local)
    q_S = np.concatenate([b["x"][-1], [b["control"][-1]]])
    with np.load(HERE / "results" / "landscape" / f"descent_{tag}_ua4_plus.npz") as d:
        q_B = np.array(d["q_end"])
    out = dict(local_size_mm=local)
    for label, q in (("B", q_B), ("S", q_S)):
        qm, mesh_mismatch, rebuild = mirror_state(R, q)
        g = R.gradient(qm)
        out[label] = dict(energy_Nmm=R.energy(q), mirror_energy_Nmm=R.energy(qm),
                          energy_difference_Nmm=R.energy(qm) - R.energy(q),
                          shear_mm=R.shear(q), mirror_shear_mm=R.shear(qm),
                          mirror_max_full_gradient_N=float(np.max(np.abs(g))),
                          reference_mesh_mirror_mismatch_mm=mesh_mismatch,
                          constraint_rebuild_error_mm=rebuild,
                          distance_to_original_mm=float(np.linalg.norm(qm - q)), mirror_q_sha256=sha(qm))
        if label == "B" and out[label]["mirror_max_full_gradient_N"] <= 2e-8:
            out[label]["mirror_census"] = R.census(qm)
    path = HERE / "results" / "landscape" / f"mirror_check_{tag}_ua4.json"
    path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
