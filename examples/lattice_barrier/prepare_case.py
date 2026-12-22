"""Prepare and validate exact preloaded states on the selected polarised path."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reconfig.models.holey_lattice import HoleyLattice

from locate_bifurcation import lowest_modes
from mechanics import equilibrium_at

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def selected_model(top_mode="shared", amplitude=-2.0, mesh=2.5, local_size=None, element="T3"):
    source = np.load(HERE / "results" / "polarised_trial_m2_a0p25.npz")
    base = HoleyLattice(mesh, top_mode=top_mode, local_size=local_size, element=element)
    seed_points = base.mesh.X0[:base.mesh.linear_n_nodes] if element == "T6" else base.mesh.X0
    if element == "T3" and local_size is None and mesh == 2.5:
        profile = source["fundamental_profile"]
    else:
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        coarse = HoleyLattice(2.5, top_mode=top_mode)
        interpolator = LinearNDInterpolator(coarse.mesh.X0, source["fundamental_profile"])
        profile = interpolator(seed_points)
        outside = np.any(~np.isfinite(profile), axis=1)
        if outside.any():
            profile[outside] = NearestNDInterpolator(coarse.mesh.X0, source["fundamental_profile"])(seed_points[outside])
    return HoleyLattice(mesh, top_mode=top_mode, seed_mode=np.sign(amplitude) * profile,
                        seed_amplitude=abs(amplitude), local_size=local_size, element=element,
                        seed_interpolation="linear" if element == "T6" else "nodal")


def reference_metrics(ua, force, shear, top_mode):
    if top_mode not in ("shared", "free"):
        raise ValueError(top_mode)
    ref = np.load(ROOT / "verification" / "holey_lattice" / "reference_data" /
                  "FigAppendix1_PolarisedMode.npz")
    mask = ua <= ref["x1"].max()
    return dict(
        compared_points=int(mask.sum()),
        force_rmse_N=float(np.sqrt(np.mean((force[mask] - np.interp(ua[mask], ref["x1"], ref["y1"])) ** 2))),
        shear_rmse_mm=float(np.sqrt(np.mean((shear[mask] - np.interp(ua[mask], ref["x3"], ref["y3"])) ** 2))),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-mode", choices=("shared", "free"), default="shared")
    parser.add_argument("--path-tag", default="sym_profile_seedm2")
    parser.add_argument("--tag", default="shared")
    parser.add_argument("--preloads", type=float, nargs="+", default=(4.0, 5.0))
    parser.add_argument("--amplitude", type=float, default=-2.0)
    parser.add_argument("--mesh", type=float, default=2.5)
    args = parser.parse_args()

    model = selected_model(args.top_mode, args.amplitude, args.mesh)
    path = np.load(HERE / "results" / f"compression_{args.path_tag}.npz")
    report = dict(tag=args.tag, top_mode=args.top_mode, path_tag=args.path_tag,
                  amplitude=args.amplitude, mesh=args.mesh,
                  reference_comparison=reference_metrics(path["control"], path["reaction"], path["shear"], args.top_mode),
                  states=[])
    for ua in args.preloads:
        signs = (path["control"][:-1] - ua) * (path["control"][1:] - ua)
        intervals = np.flatnonzero(signs <= 0)
        if not len(intervals):
            raise RuntimeError(f"no saved continuation interval brackets ua={ua}")
        k = int(intervals[np.argmin(np.diff(path["control"])[intervals] ** 2)])
        fraction = float((ua - path["control"][k]) / (path["control"][k + 1] - path["control"][k]))
        x0 = (1 - fraction) * path["x"][k] + fraction * path["x"][k + 1]
        x, result = equilibrium_at(model, x0, ua)
        solve = result["newton"]
        values, vectors = lowest_modes(model, x, ua)
        energy = model.energy_of(x, ua)
        if not np.isfinite(energy):
            raise RuntimeError(f"refusing nonfinite preloaded energy at ua={ua} for tag={args.tag}")
        if solve["grad_max"] > 1e-8:
            raise RuntimeError(f"preload residual {solve['grad_max']} exceeds 1e-8 N at ua={ua}: {result}")
        case = model.actuated(x, ua)
        xc = case.from_compression(x)
        h = 1e-5
        fd = (case.energy_of(xc, h) - case.energy_of(xc, -h)) / (2 * h)
        mixed = case.mixed_derivative(xc, 0.01)
        mixed_fd = (np.asarray(case._G(xc, 0.01 + h)) - np.asarray(case._G(xc, 0.01 - h))) / (2 * h)
        state = dict(ua=ua, bracketing_path_indices=[k, k + 1],
                     bracketing_path_uas=[float(path["control"][k]), float(path["control"][k + 1])],
                     interpolation_fraction=fraction,
                     energy=model.energy_of(x, ua), axial_reaction=model.axial_reaction(x, ua),
                     shear=model.shear(x, ua), grad_max=solve["grad_max"], newton_converged=solve["converged"],
                     eigenvalues=values.tolist(), stable=bool(values[0] >= 0),
                     central_separation_start=case.separation_start,
                     initial_embedding_reaction=case.reaction(xc, 0.0),
                     embedding_reaction_fd=fd,
                     mixed_derivative_max_abs_error=float(np.max(np.abs(mixed - mixed_fd))),
                     constrained_residual=case.grad_max(xc, 0.0),
                     load_top=model.mesh.X0[model.load_top].tolist(),
                     load_bottom=model.mesh.X0[model.load_bottom].tolist())
        output = HERE / "results" / f"preloaded_{args.tag}_ua{ua:g}.npz"
        np.savez_compressed(output, x=x, ua=ua, axial_reaction=state["axial_reaction"],
                            energy=state["energy"], shear=state["shear"], eigenvalues=values,
                            eigenvectors=vectors, actuated_x=xc)
        output.with_suffix(".json").write_text(json.dumps(state, indent=2) + "\n")
        report["states"].append(state)
        print(json.dumps(state, indent=2), flush=True)
    (HERE / "results" / f"preload_validation_{args.tag}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
