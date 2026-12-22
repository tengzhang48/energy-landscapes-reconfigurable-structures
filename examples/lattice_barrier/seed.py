"""Construct a reflection-symmetric seed from a computed perfect-path eigenmode."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from reconfig.models.holey_lattice import HoleyLattice

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-tag", default="perfect_shared")
    parser.add_argument("--top-mode", default="shared")
    parser.add_argument("--mesh", type=float, default=2.5)
    parser.add_argument("--mode-index", type=int, default=5,
                        help="column in the six-mode sweep; default is the clearest symmetric candidate")
    parser.add_argument("--tag", default="symmetric_m5")
    args = parser.parse_args()

    model = HoleyLattice(args.mesh, top_mode=args.top_mode)
    eig = np.load(HERE / "results" / f"compression_{args.source_tag}_eigen.npz")
    row = int(np.argmin(np.abs(eig["eigenvalues"][:, 0])))
    vector = eig["modes"][row, :, args.mode_index]
    base = model.initial(0.0)
    reference = model.coordinates(base, 0.0)
    mode = model.coordinates(base + vector, 0.0) - reference
    reflected_points = np.column_stack([-model.mesh.X0[:, 0], model.mesh.X0[:, 1]])
    distance, partner = cKDTree(model.mesh.X0).query(reflected_points)
    if np.max(distance) > 1e-7:
        raise RuntimeError(f"mesh reflection matching error {np.max(distance)}")
    reflected = np.zeros_like(mode)
    reflected[partner, 0] = -mode[:, 0]
    reflected[partner, 1] = mode[:, 1]
    projected = 0.5 * (mode + reflected)
    parity = float(np.sum(reflected * mode) / np.sum(mode * mode))
    error = float(np.linalg.norm(projected - mode) / np.linalg.norm(mode))
    output = HERE / "results" / f"seed_{args.tag}.npz"
    np.savez_compressed(output, mode=projected, source_control=eig["control"][row],
                        source_eigenvalue=eig["eigenvalues"][row, args.mode_index])
    report = dict(output=output.name, source_tag=args.source_tag,
                  source_control=float(eig["control"][row]), source_mode=args.mode_index,
                  source_eigenvalue=float(eig["eigenvalues"][row, args.mode_index]),
                  original_reflection_parity=parity, projection_relative_change=error,
                  max_reflection_node_distance=float(np.max(distance)),
                  max_mode_displacement_mm=float(np.max(np.linalg.norm(projected, axis=1))))
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
