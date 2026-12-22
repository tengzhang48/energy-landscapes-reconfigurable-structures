"""Search for a stable polarised equilibrium using computed critical-mode launches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reconfig.models.holey_lattice import HoleyLattice

from locate_bifurcation import lowest_modes, stationary
from mechanics import equilibrium_at

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ua", type=float, default=4.0)
    parser.add_argument("--mesh", type=float, default=2.5)
    parser.add_argument("--top-mode", default="shared")
    parser.add_argument("--source-tag", default="sym_perfect_shared")
    parser.add_argument("--bifurcation-tag", default="shared")
    parser.add_argument("--mode-index", type=int, default=2)
    parser.add_argument("--amplitudes", type=float, nargs="+", default=(0.25, 1.0, 4.0))
    parser.add_argument("--tag", default="m2")
    args = parser.parse_args()

    model = HoleyLattice(args.mesh, top_mode=args.top_mode)
    path = np.load(HERE / "results" / f"compression_{args.source_tag}.npz")
    ib = int(np.argmin(np.abs(path["control"] - args.ua)))
    fundamental, solve = stationary(model, path["x"][ib], args.ua)
    if not solve["converged"]:
        raise RuntimeError(f"fundamental stationary solve failed: {solve}")
    fundamental_values = lowest_modes(model, fundamental, args.ua)[0]
    Xf = model.coordinates(fundamental, args.ua)
    uniform = model.mesh.X0.copy()
    uniform[:, 1] *= 1.0 - args.ua / 50.2
    uniform[model.bottom] = model.mesh.X0[model.bottom]
    uniform[model.top, 1] = model.mesh.X0[model.top, 1] - args.ua
    fundamental_profile = Xf - uniform

    bif = np.load(HERE / "results" / f"bifurcation_{args.bifurcation_tag}.npz")
    reduced = bif["reduced_modes"][:, args.mode_index]
    base = model.initial(0.0)
    full = model.coordinates(base + reduced, 0.0) - model.coordinates(base, 0.0)
    full /= np.max(np.linalg.norm(full, axis=1))
    launch = full.ravel()[model.free_idx]

    records = []
    for amplitude in args.amplitudes:
        tag = f"{args.tag}_a{amplitude:g}".replace(".", "p")
        x, result = equilibrium_at(model, fundamental + amplitude * launch, args.ua)
        values = lowest_modes(model, x, args.ua)
        X = model.coordinates(x, args.ua)
        profile = X - uniform
        difference = float(np.sqrt(np.mean((profile - fundamental_profile) ** 2)))
        record = dict(tag=tag, amplitude=amplitude, mode_index=args.mode_index,
                      ua=args.ua, energy=result["newton"]["energy"],
                      energy_minus_fundamental=result["newton"]["energy"] - model.energy_of(fundamental, args.ua),
                      shear=model.shear(x, args.ua), profile_rms_from_fundamental=difference,
                      eigenvalues=values[0].tolist(), solve=result,
                      fundamental_eigenvalues=fundamental_values.tolist(),
                      central_opening=float(X[model.load_top, 1] - X[model.load_bottom, 1]))
        output = HERE / "results" / f"polarised_trial_{tag}.npz"
        np.savez_compressed(output, x=x, ua=args.ua, profile=profile, mode=full,
                            eigenvalues=values[0], reduced_modes=values[1],
                            fundamental=fundamental, fundamental_profile=fundamental_profile)
        output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
        print(json.dumps({key: value for key, value in record.items() if key != "solve"}, indent=2), flush=True)

    summary = HERE / "results" / f"polarised_trials_{args.tag}.json"
    summary.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
