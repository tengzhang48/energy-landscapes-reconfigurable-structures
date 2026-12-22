"""Embedded force/opening continuation and curve-order area measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mechanics import continue_curve
from prepare_case import selected_model

HERE = Path(__file__).resolve().parent


def preloaded_path(args, directory):
    """Resolve the model preload independently of an analysis/output tag."""
    tag = getattr(args, "preload_tag", None) or args.tag
    return directory / f"preloaded_{tag}_ua{args.ua:g}.npz"


def ordinary_path(args, directory):
    """Read an explicitly supplied full ordinary path, defaulting to the tag."""
    explicit = getattr(args, "ordinary_path", None)
    if explicit is None:
        return directory / f"actuated_{args.tag}_ua{args.ua:g}.npz"
    path = Path(explicit)
    return path if path.is_absolute() else directory / path


def _integral(x, y, end=None):
    if end is None:
        end = len(x)
    return float(np.trapezoid(y[:end], x[:end]))


def _crossing(x, y, k):
    fraction = float(y[k] / (y[k] - y[k + 1]))
    return dict(index=k, fraction=fraction, control=float(x[k] + fraction * (x[k + 1] - x[k])),
                force_before=float(y[k]), force_after=float(y[k + 1]))


def curve_metrics(arrays):
    un = arrays["control"]
    force = arrays["reaction"]
    energy = arrays["energy"]
    peaks = [k for k in range(1, len(force) - 1)
             if force[k] >= force[k - 1] and force[k] >= force[k + 1] and force[k] > 0]
    local_max = max(peaks, key=lambda k: force[k]) if peaks else None
    if local_max is None:
        local_max = int(np.argmax(force))
    peak_fit = None
    if 0 < local_max < len(force) - 1:
        coefficients = np.polyfit(un[local_max - 1:local_max + 2], force[local_max - 1:local_max + 2], 2)
        if coefficients[0] < 0:
            peak_un = float(-coefficients[1] / (2 * coefficients[0]))
            if un[local_max - 1] <= peak_un <= un[local_max + 1]:
                peak_fit = dict(ua=peak_un, force=float(np.polyval(coefficients, peak_un)))
    descending = next((k for k in range(local_max, len(force) - 1)
                       if force[k] > 0 and force[k + 1] <= 0), None)
    later_zero = None if descending is None else next((k for k in range(descending + 1, len(force) - 1)
                                                       if force[k] <= 0 and force[k + 1] > 0), None)
    dmax = next((k for k in range(1, len(un) - 1)
                 if un[k] >= un[k - 1] and un[k] >= un[k + 1]), None)
    fit_first = max(2, int(np.searchsorted(un, 0.1 * un[local_max])))
    order = np.argsort(un[:fit_first])
    initial_stiffness = float(np.polyfit(un[:fit_first][order], force[:fit_first][order], 1)[0])
    result = dict(points=len(un), un_range=[float(un.min()), float(un.max())],
                  force_range=[float(force.min()), float(force.max())],
                  energy_range=[float(energy.min()), float(energy.max())],
                  shear_range=[float(arrays["shear"].min()), float(arrays["shear"].max())],
                  max_grad=float(arrays["grad_max"].max()),
                  force_limit=dict(index=local_max, un=float(un[local_max]), force=float(force[local_max]),
                                   kind="interior_local_maximum" if peaks else "endpoint_sample_maximum_only",
                                   parabolic_refined=peak_fit),
                  interior_peaks=[dict(index=k, un=float(un[k]), force=float(force[k])) for k in peaks],
                  initial_stiffness_10pct_N_per_mm=initial_stiffness,
                  area_to_force_limit_Nmm=_integral(un, force, local_max + 1),
                  area_whole_stored_curve_Nmm=_integral(un, force),
                  displacement_limit=None if dmax is None else dict(index=dmax, un=float(un[dmax]), force=float(force[dmax])),
                  area_to_displacement_limit_Nmm=None if dmax is None else _integral(un, force, dmax + 1))
    if descending is not None:
        cross = _crossing(un, force, descending)
        # Integrate the final short segment to the interpolated zero.
        area = _integral(un, force, descending + 1) + 0.5 * force[descending] * (cross["control"] - un[descending])
        result["descending_zero"] = cross
        result["area_to_descending_zero_Nmm"] = float(area)
    else:
        result["descending_zero"] = None
        result["area_to_descending_zero_Nmm"] = None
    result["ascending_zero_after_descending"] = None if later_zero is None else _crossing(un, force, later_zero)
    return result


def _write_report(args, model, minimum_jacobian, arrays, summary, previous=None):
    if previous is not None:
        combined = {key: np.concatenate([previous[key], arrays[key][1:]])
                    for key in ("x", "control", "energy", "grad_max", "shear", "reaction")}
        metrics = curve_metrics(combined)
        full_output = (HERE / "results" / f"actuated_{args.output_tag}_ua{args.ua:g}.npz").with_name(
            f"actuated_{args.output_tag}_ua{args.ua:g}_full.npz")
        np.savez_compressed(full_output, **combined)
    else:
        metrics = curve_metrics(arrays)
        full_output = None
    report = dict(tag=args.tag, output_tag=args.output_tag or args.tag,
                  resume_tag=args.resume_tag, full_output=None if full_output is None else full_output.name,
                  ua=args.ua, amplitude=args.amplitude, mesh=args.mesh,
                  local_size=args.local_size, element=model.element, seed_interpolation=model.seed_interpolation,
                  minimum_preload_jacobian_2xarea_for_T3=minimum_jacobian,
                  top_mode=args.top_mode, continuation={k: v for k, v in summary.items()
                                                        if k not in ("controls", "newton_iterations")},
                  curve=metrics)
    output = HERE / "results" / f"actuated_{args.output_tag or args.tag}_ua{args.ua:g}.npz"
    output.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _analyze_saved(args, model, minimum_jacobian, output):
    """Analyze a completed saved curve instead of repeating its mechanics after a report failure."""
    data = np.load(output)
    keys = ("x", "control", "energy", "grad_max", "shear", "reaction")
    arrays = {key: data[key] for key in keys}
    with np.load(output.with_name(output.stem + "_checkpoint.npz")) as checkpoint:
        if not bool(checkpoint["complete"]):
            raise ValueError("refusing to recover an incomplete checkpoint as a completed curve")
    report_path = output.with_suffix(".json")
    if report_path.is_file():
        summary = json.loads(report_path.read_text())
    else:
        summary = dict(kind="actuated", output=output.name, points=len(arrays["control"]),
                       max_grad=float(np.max(arrays["grad_max"])),
                       energy_range=[float(np.min(arrays["energy"])), float(np.max(arrays["energy"]))],
                       reaction_range=[float(np.min(arrays["reaction"])), float(np.max(arrays["reaction"]))],
                       shear_range=[float(np.min(arrays["shear"])), float(np.max(arrays["shear"]))],
                       requested_stop_control=float(args.stop),
                       control_stop_reached=bool(arrays["control"][-1] >= args.stop),
                       original_jacobian_counts_and_time="Unavailable: the pre-report archive failed after saving the NPZ")
    summary["recovery"] = dict(source_npz=output.name, continuation_rerun=False)
    return _write_report(args, model, minimum_jacobian, arrays, summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ua", type=float, required=True)
    parser.add_argument("--tag", default="shared")
    parser.add_argument("--top-mode", default="shared")
    parser.add_argument("--amplitude", type=float, default=-2.0)
    parser.add_argument("--mesh", type=float, default=2.5)
    parser.add_argument("--local-size", type=float)
    parser.add_argument("--element", choices=("T3", "T6"), default="T3")
    parser.add_argument("--stop", type=float, default=6.0)
    parser.add_argument("--ds", type=float, default=0.02)
    parser.add_argument("--ds-max", type=float, default=0.06)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--resume-tag", help="completed actuated tag whose last point restarts this run")
    parser.add_argument("--output-tag", help="separate output tag, mandatory with --resume-tag")
    parser.add_argument("--analyze-saved", action="store_true",
                        help="report a completed saved curve without rerunning its mechanics")
    args = parser.parse_args()

    model = selected_model(args.top_mode, args.amplitude, args.mesh, args.local_size, args.element)
    pre = np.load(HERE / "results" / f"preloaded_{args.tag}_ua{args.ua:g}.npz")
    if model.element == "T6":
        from reconfig.models.quadratic_plane_strain import deformation_gradients
        import jax.numpy as jnp
        F = deformation_gradients(model.mesh, jnp.asarray(model.coordinates(pre["x"], args.ua)))
        minimum_jacobian = float(jnp.min(F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]))
        if minimum_jacobian <= 0:
            raise RuntimeError(f"actuated preload has nonpositive quadrature Jacobian {minimum_jacobian}")
    else:
        vertices = model.coordinates(pre["x"], args.ua)[model.mesh.triangles]
        cross = ((vertices[:, 1, 0] - vertices[:, 0, 0]) * (vertices[:, 2, 1] - vertices[:, 0, 1]) -
                 (vertices[:, 2, 0] - vertices[:, 0, 0]) * (vertices[:, 1, 1] - vertices[:, 0, 1]))
        minimum_jacobian = float(np.min(cross))
        if minimum_jacobian <= 0:
            raise RuntimeError(f"actuated preload has nonpositive doubled triangle area {minimum_jacobian}")
    if args.resume_tag and not args.output_tag:
        raise ValueError("--output-tag is mandatory with --resume-tag to preserve completed paths")
    system = model.actuated(pre["x"], args.ua)
    previous = None
    if not args.analyze_saved:
        if args.resume_tag:
            previous = np.load(HERE / "results" / f"actuated_{args.resume_tag}_ua{args.ua:g}.npz")
            x0, un_start = previous["x"][-1], float(previous["control"][-1])
        else:
            x0, un_start = system.from_compression(pre["x"]), 0.0
    output_tag = args.output_tag or args.tag
    output = HERE / "results" / f"actuated_{output_tag}_ua{args.ua:g}.npz"
    if args.analyze_saved:
        if previous is not None:
            raise ValueError("--analyze-saved accepts one completed path tag, not a resumed path")
        report = _analyze_saved(args, model, minimum_jacobian, output)
    else:
        arrays, summary = continue_curve(system, x0, un_start, kind="actuated", stop_control=args.stop,
                                         output=output, ds=args.ds, ds_max=args.ds_max,
                                         max_steps=args.max_steps, tol=2e-8)
        report = _write_report(args, model, minimum_jacobian, arrays, summary, previous)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
