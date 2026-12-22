"""Locate embedded-path stability loss on saved symmetric continuations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.linalg import eigsh

from actuate import ordinary_path, preloaded_path
from prepare_case import selected_model

HERE = Path(__file__).resolve().parent


def lowest_modes(system, x, un, k=2):
    """Return two nearest-zero eigenpairs and verify left/right parity."""
    H = system.hessian(np.asarray(x), float(un)).tocsc()
    values, vectors = eigsh(H, k=k, sigma=0.0, which="LM", tol=1e-10)
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    p = system.parent
    _, partner = cKDTree(p.mesh.X0).query(p.mesh.X0 * np.array([-1.0, 1.0]))
    if np.max(np.abs(p.mesh.X0[partner] - p.mesh.X0 * np.array([-1.0, 1.0]))) > 1e-8:
        raise RuntimeError("actuated parity check requires a mirror-symmetric mesh")
    reference = system.coordinates(system.initial, 0.0)
    parities = []
    for j in range(k):
        variation = system.coordinates(system.initial + vectors[:, j], 0.0) - reference
        reflected = np.column_stack([-variation[partner, 0], variation[partner, 1]])
        parities.append(float(np.sum(reflected * variation) / np.sum(variation * variation)))
    return values, vectors, parities

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ua", type=float, required=True)
    parser.add_argument("--tag", default="shared")
    parser.add_argument("--preload-tag", help="preload input stem, when different from the analysis tag")
    parser.add_argument("--ordinary-path",
                        help="full ordinary-path NPZ; a relative name is resolved under results/")
    parser.add_argument("--top-mode", default="shared")
    parser.add_argument("--amplitude", type=float, default=-2.0)
    parser.add_argument("--mesh", type=float, default=2.5)
    parser.add_argument("--local-size", type=float)
    parser.add_argument("--element", choices=("T3", "T6"), default="T3")
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--stop-first-negative", action="store_true",
                        help="Stop after the first clearly negative near-zero eigenvalue.")
    args = parser.parse_args()

    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    pre = np.load(preloaded_path(args, HERE / "results"))
    system = model.actuated(pre["x"], args.ua)
    path = np.load(ordinary_path(args, HERE / "results"))
    rows, modes, parities = [], [], []
    indices = list(range(0, len(path["control"]), args.every)) + [len(path["control"]) - 1]
    for i in indices:
        if rows and i == rows[-1]["index"]:
            continue
        un = float(path["control"][i])
        if not np.isfinite(system.energy_of(path["x"][i], un)):
            raise RuntimeError(f"nonfinite stored state at index {i}")
        if system.grad_max(path["x"][i], un) > 1e-8:
            raise RuntimeError(f"nonstationary stored state at index {i}")
        values, vectors, parity = lowest_modes(system, path["x"][i], un)
        rows.append(dict(index=i, un=un, force=float(path["reaction"][i]),
                         shear=float(path["shear"][i]), eigenvalues=values.tolist(),
                         parities=parity, grad_max=system.grad_max(path["x"][i], un)))
        modes.append(vectors)
        parities.append(parity)
        print(f"i={i} un={un:.8f} F={path['reaction'][i]:.8f} "
              f"eig0={values[0]:.8g} eig1={values[1]:.8g} parity={parity} shear={path['shear'][i]:.3g}", flush=True)
        if args.stop_first_negative and min(values) < -1e-8:
            break
    output = HERE / "results" / f"actuated_{args.tag}_ua{args.ua:g}_stability.npz"
    np.savez_compressed(output, indices=np.array([r["index"] for r in rows]),
                        un=np.array([r["un"] for r in rows]),
                        force=np.array([r["force"] for r in rows]),
                        shear=np.array([r["shear"] for r in rows]),
                        eigenvalues=np.array([r["eigenvalues"] for r in rows]),
                        parities=np.array(parities), modes=np.array(modes),
                        coordinates_mm=True, energies_Nmm=True, forces_N=True)
    output.with_suffix(".json").write_text(json.dumps(dict(
        commands=sys.argv, units="mm, N, MPa, N mm",
        inputs=dict(element=args.element, mesh_size=args.mesh, local_size_mm=args.local_size,
                     ordinary_path=ordinary_path(args, HERE / "results").name,
                     preload_path=preloaded_path(args, HERE / "results").name,
                     seed_amplitude_mm=args.amplitude, ua_mm=args.ua, mu_MPa=model.mu,
                    lambda_MPa=model.lam, depth_mm=model.depth, top_mode=model.top_mode),
        eigen_method="eigsh(H, k=2, sigma=0, which='LM', tol=1e-10). Returns smallest-magnitude eigenvalues; stop at first negative so a missing second negative is not mistaken for stability.",
        parity_definition="(-vx,+vy) at the reflected node gives +1; (+vx,-vy) gives -1. Includes the shared top-X and actuated bottom-Y aliases through coordinates().",
        states=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
