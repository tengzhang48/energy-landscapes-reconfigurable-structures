"""Write the small input files that run.py reads: the two reference meshes and a compact copy of
three equilibrium branches.

    python examples/lattice_barrier/pack_run_inputs.py --branches DIR

DIR holds the full branch files written by ``branch_switch.py`` (11 to 30 MB each, not in Git; their
SHA-256 are listed in results/LARGE_FILES_NOT_IN_GIT.txt). A compact file keeps the opening, force,
energy and shear at every accepted point of the branch, and the full state at four points only: the
start, the force limit, the displacement limit and the zero of the force. The meshes need gmsh.

Writes results/run_inputs/mesh_<tag>.npz and results/run_inputs/branch_<tag>_ua<4|5>.npz.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from prepare_case import selected_model  # noqa: E402

OUT = HERE / "results" / "run_inputs"
MESHES = {"t6full0p8a0p3": 0.8, "t6full0p5a0p3": 0.5}
BRANCHES = {
    "t6full0p8a0p3_ua4": "actuated_t6full0p8a0p3_ua4_branched_verified.npz",
    "t6full0p5a0p3_ua4": "actuated_t6full0p5a0p3_s30_ua4_branched_verified.npz",
    "t6full0p8a0p3_ua5": "actuated_t6full0p8a0p3_ua5_branched_verified.npz",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--branches", type=Path, default=HERE / "results",
                        help="folder that holds the full branch files (default: results/)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    for tag, local in MESHES.items():
        mesh = selected_model("shared", -0.3, 2.0, local_size=local, element="T6").mesh
        # The seeded corner nodes and triangles; midside nodes are the corner averages.
        np.savez_compressed(OUT / f"mesh_{tag}.npz", X0=mesh.X0[:mesh.linear_n_nodes],
                            triangles=mesh.vertices)
        print(f"mesh_{tag}.npz: {mesh.linear_n_nodes} corner nodes, {len(mesh.triangles)} triangles")

    for tag, name in BRANCHES.items():
        source = args.branches / name
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        with np.load(source) as b:
            x, s, F = b["x"], b["control"], b["reaction"]
            energy, shear = b["energy"], b["shear"]
            index = dict(
                start=0,
                force_limit=int(np.argmax(F)),
                # first local maximum of the opening along the branch
                displacement_limit=next(k for k in range(1, len(s) - 1) if s[k] >= s[k - 1] and s[k] >= s[k + 1]),
                zero=len(s) - 1)
            np.savez_compressed(
                OUT / f"branch_{tag}.npz", control=s, reaction=F, energy=energy, shear=shear,
                **{f"index_{k}": np.array(v) for k, v in index.items()},
                **{f"x_{k}": x[v] for k, v in index.items()},
                source_file=np.array(name), source_sha256=np.array(digest))
        print(f"branch_{tag}.npz: {len(s)} points, states {index}, from {name} sha256 {digest}")


if __name__ == "__main__":
    main()
