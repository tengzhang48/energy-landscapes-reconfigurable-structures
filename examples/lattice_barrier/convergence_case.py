"""Comparable compression cases for mesh convergence, before any actuated work."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from locate_bifurcation import stationary
from mechanics import continue_curve
from prepare_case import selected_model

HERE = Path(__file__).resolve().parent


def positive_areas(model, x, ua):
    vertices = model.coordinates(x, ua)[model.mesh.vertices if model.element == "T6" else model.mesh.triangles]
    cross = ((vertices[:, 1, 0] - vertices[:, 0, 0]) *
             (vertices[:, 2, 1] - vertices[:, 0, 1]) -
             (vertices[:, 2, 0] - vertices[:, 0, 0]) *
             (vertices[:, 1, 1] - vertices[:, 0, 1]))
    return 0.5 * cross


def minimum_jacobian(model, x, ua):
    if model.element != "T6":
        return None
    from reconfig.models.quadratic_plane_strain import deformation_gradients
    import jax.numpy as jnp
    F = deformation_gradients(model.mesh, jnp.asarray(model.coordinates(x, ua)))
    return float(jnp.min(F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]))


def exact_preload(model, path, ua, output, started, x0=None):
    if x0 is None:
        signs = (path["control"][:-1] - ua) * (path["control"][1:] - ua)
        intervals = np.flatnonzero(signs <= 0)
        if not len(intervals):
            raise RuntimeError(f"no saved interval brackets ua={ua}")
        k = int(intervals[np.argmin(np.abs(path["control"][:-1][intervals] - ua))])
        fraction = float((ua - path["control"][k]) / (path["control"][k + 1] - path["control"][k]))
        x0 = (1 - fraction) * path["x"][k] + fraction * path["x"][k + 1]
    x, solve = stationary(model, x0, ua)
    if not solve["converged"] or solve["grad_max"] > 1e-8:
        raise RuntimeError(f"exact-preload solve failed at ua={ua}: {solve}")
    min_area = float(np.min(positive_areas(model, x, ua)))
    if not np.isfinite(min_area) or min_area <= 0:
        raise RuntimeError(f"nonpositive deformed triangle area at ua={ua}: {min_area}")
    min_jacobian = minimum_jacobian(model, x, ua)
    if min_jacobian is not None and min_jacobian <= 0:
        raise RuntimeError(f"nonpositive T6 quadrature Jacobian at ua={ua}: {min_jacobian}")
    force = model.axial_reaction(x, ua)
    state = dict(ua=float(ua), F_a_N=float(force), shear_mm=model.shear(x, ua),
                 energy_Nmm=model.energy_of(x, ua), min_deformed_area_mm2=min_area,
                 min_deformed_quadrature_J=min_jacobian,
                 grad_max_N=float(solve["grad_max"]), newton_converged=bool(solve["converged"]),
                 newton_iterations=solve["iterations"], seconds=time.time() - started)
    np.savez_compressed(output, x=x, ua=ua, axial_reaction=force,
                        shear=state["shear_mm"], energy=state["energy_Nmm"], min_area=min_area)
    output.with_suffix(".json").write_text(json.dumps({"solve": solve, "state": state}, indent=2) + "\n")
    print("EXACT_PRELOAD " + json.dumps(state), flush=True)
    return state


def saved_compression(path_file, stop_control):
    """Recover a fully saved clean compression path without repeating its arc."""
    checkpoint_path = path_file.with_name(path_file.stem + "_checkpoint.npz")
    with np.load(checkpoint_path) as checkpoint:
        if not bool(checkpoint["complete"]):
            raise ValueError("refusing to recover an incomplete compression checkpoint")
    data = np.load(path_file)
    max_grad = float(np.max(data["grad_max"]))
    if max_grad > 1e-8:
        raise ValueError(f"saved compression has max|g|={max_grad}, above acceptance tolerance")
    report_path = path_file.with_suffix(".json")
    if report_path.is_file():
        summary = json.loads(report_path.read_text())
    else:
        summary = dict(kind="compression", output=path_file.name,
                       points=len(data["control"]), max_grad=max_grad,
                       controls=data["control"].tolist(),
                       requested_stop_control=float(stop_control),
                       control_stop_reached=bool(data["control"][-1] >= stop_control),
                       original_jacobian_counts_and_time="Unavailable: pre-report archive failed after saving the NPZ")
    summary["recovery"] = dict(source_npz=path_file.name, continuation_rerun=False)
    return {key: data[key] for key in ("x", "control", "energy", "grad_max", "shear", "reaction")}, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-size", type=float, required=True)
    parser.add_argument("--coarse-size", type=float, default=2.0)
    parser.add_argument("--amplitude", type=float, default=-2.0)
    parser.add_argument("--preloads", type=float, nargs="+", default=(4.0,))
    parser.add_argument("--ds", type=float, default=0.04)
    parser.add_argument("--ds-max", type=float, default=0.12)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--element", choices=("T3", "T6"), default="T3")
    parser.add_argument("--guide-tag", help="optional completed T3 preloaded case at every requested ua")
    parser.add_argument("--use-saved-path", action="store_true",
                        help="reuse a fully saved clean compression path after a report-only failure")
    parser.add_argument("--extend-tag", help="existing T3 tag whose exact preload is used as continuation start")
    parser.add_argument("--extend-ua", type=float, help="control of the existing exact preload")
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    started = time.time()
    model = selected_model("shared", args.amplitude, args.coarse_size, args.local_size, element=args.element)
    initial_areas = positive_areas(model, model.initial(0.0), 0.0)
    initial_jacobian = minimum_jacobian(model, model.initial(0.0), 0.0)
    if initial_areas.min() <= 0 or (initial_jacobian is not None and initial_jacobian <= 0):
        raise RuntimeError(f"invalid seeded reference: min_corner_area={initial_areas.min()}, min_quadrature_J={initial_jacobian}")
    tree = cKDTree(model.mesh.X0)
    reflection = tree.query(model.mesh.X0 * np.array([-1.0, 1.0]))[0]
    metadata = dict(tag=args.tag, local_size_mm=args.local_size, coarse_size_mm=args.coarse_size,
                    seed_amplitude_mm=args.amplitude, nodes=model.mesh.n_nodes,
                    triangles=len(model.mesh.triangles), n_free=model.n_free,
                    initial_min_area_mm2=float(initial_areas.min()),
                    initial_min_quadrature_J=initial_jacobian, element=model.element,
                    seed_interpolation=model.seed_interpolation,
                    extend_tag=args.extend_tag, extend_ua=args.extend_ua,
                    max_reflection_error_mm=float(reflection.max()))
    if (args.extend_tag is None) != (args.extend_ua is None):
        raise ValueError("--extend-tag and --extend-ua must be supplied together")
    if args.extend_tag and args.guide_tag:
        raise ValueError("--extend-tag and --guide-tag are separate workflows")
    if args.use_saved_path and (args.extend_tag or args.guide_tag):
        raise ValueError("--use-saved-path cannot be combined with another initialization workflow")
    print("CASE_START " + json.dumps(metadata), flush=True)
    path_file = HERE / "results" / f"compression_{args.tag}.npz"
    if args.guide_tag:
        if model.element != "T6" or model.seed_interpolation != "linear":
            raise ValueError("T3-guided endpoint polishing requires a straight-seeded T6 target")
        from reconfig.models.quadratic_plane_strain import embed_linear_coordinates
        guide = selected_model("shared", args.amplitude, args.coarse_size, args.local_size)
        difference = float(np.max(np.abs(guide.mesh.X0 - model.mesh.X0[:guide.mesh.n_nodes])))
        if difference > 1e-10 or not np.array_equal(guide.mesh.triangles, model.mesh.vertices):
            raise RuntimeError(f"T3 guide and T6 reference geometries differ: {difference}")
        states = []
        for ua in args.preloads:
            source = np.load(HERE / "results" / f"preloaded_{args.guide_tag}_ua{ua:g}.npz")
            Xguide = guide.coordinates(source["x"], ua)
            X0 = embed_linear_coordinates(model.mesh, Xguide)
            state = exact_preload(model, None, ua, HERE / "results" / f"preloaded_{args.tag}_ua{ua:g}.npz",
                                  started, X0.ravel()[model.free_idx])
            states.append(state)
        summary = dict(method="T3-P1-guided exact-T6-Newton endpoint", guide_tag=args.guide_tag,
                       reference_geometry_max_error_mm=difference, points=len(states))
        path = None
    elif args.use_saved_path:
        path, summary = saved_compression(path_file, max(args.preloads))
        states = [exact_preload(model, path, ua, HERE / "results" / f"preloaded_{args.tag}_ua{ua:g}.npz", started)
                  for ua in args.preloads]
    else:
        x_start, ua_start = model.initial(0.0), 0.0
        if args.extend_tag is not None:
            source = np.load(HERE / "results" / f"preloaded_{args.extend_tag}_ua{args.extend_ua:g}.npz")
            x_start, ua_start = source["x"], float(source["ua"])
        _, summary = continue_curve(model, x_start, ua_start, kind="compression",
                                    stop_control=max(args.preloads), output=path_file, ds=args.ds,
                                    ds_max=args.ds_max, max_steps=args.max_steps)
        if not summary["continuation_converged"]:
            raise RuntimeError(f"compression continuation did not reach target: {summary}")
        path = np.load(path_file)
        states = [exact_preload(model, path, ua, HERE / "results" / f"preloaded_{args.tag}_ua{ua:g}.npz", started)
                  for ua in args.preloads]
    report = dict(metadata, states=states, continuation={k: v for k, v in summary.items() if k != "controls"},
                  seconds=time.time() - started)
    (HERE / "results" / f"convergence_{args.tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    print("CASE_DONE " + json.dumps({"states": states, "seconds": report["seconds"],
                                    "points": summary["points"], "n_jacobian": summary.get("n_jacobian"),
                                    "max_grad": summary.get("max_grad", max(s["grad_max_N"] for s in states))}), flush=True)


if __name__ == "__main__":
    main()
