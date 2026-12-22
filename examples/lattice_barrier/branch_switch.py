"""Refine the embedded pitchfork, switch to positive shear, and stitch the physical path."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from actuate import curve_metrics, ordinary_path, preloaded_path
from locate_bifurcation import stationary
from mechanics import continue_curve, equilibrium_at, stationary_reaction_derivative
from prepare_case import selected_model
from scan_actuated import lowest_modes

HERE = Path(__file__).resolve().parent


def _state_arrays(system, x, un):
    return dict(x=np.asarray(x)[None, :], control=np.array([un]),
                energy=np.array([system.energy_of(x, un)]), grad_max=np.array([system.grad_max(x, un)]),
                shear=np.array([system.shear(x, un)]), reaction=np.array([system.reaction(x, un)]))


def _joined(parts):
    keys = ("x", "control", "energy", "grad_max", "shear", "reaction")
    return {key: np.concatenate([np.atleast_1d(part[key]) if key != "x" else part[key] for part in parts], axis=0)
            for key in keys}


def _wedge_metrics(arrays, critical_un, pitch_index):
    """Single-bar/per-point quantities and the total work of the force pair."""
    separation_work = float(_integral(arrays["control"], arrays["reaction"], pitch_index + 1))
    per_point = {**arrays, "control": 0.5 * arrays["control"]}
    return dict(
        convention=dict(
            separation_control="change of the two loading points' Y separation",
            paper_displacement="half of the separation change: each wedge/frame Y displacement per the 90-degree rig",
            paper_force="one bar force; equal to dE/d(separation) when the total point force is zero",
            pair_work="twice the area under one-bar force versus per-point displacement"),
        pitch=dict(separation_un_mm=float(critical_un), per_point_un_mm=0.5 * float(critical_un),
                   force_N=float(arrays["reaction"][pitch_index]),
                   pair_work_to_pitch_Nmm=separation_work,
                   single_bar_area_to_pitch_Nmm=0.5 * separation_work),
        curve=curve_metrics(per_point))


def _integral(x, y, end=None):
    """Use the tested curve-order metric integration without changing units."""
    return float(np.trapezoid(y[:end], x[:end]))


def report_conventions(args):
    """Compare per-point/single-bar quantities without altering the mechanics."""
    from verification.holey_lattice.extract_reference import fig3_report

    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    base = HERE / "results"
    preloads = {}
    for ua in (4, 5):
        pre = np.load(preloaded_path(args, base))
        system = model.actuated(pre["x"], ua)
        x = system.initial
        stiffness = stationary_reaction_derivative(system, x, 0.0)
        preloads[str(ua)] = dict(
            equilibrium_grad_max_N=system.grad_max(x, 0.0),
            separation_slope_dF_ds_N_per_mm=stiffness,
            per_point_single_bar_slope_N_per_mm=2.0 * stiffness,
            transformation="F(s)=F(2u); dF/du=2 dF/ds; force and its intercept are unchanged.")
    curves = {}
    path = base / f"actuated_{args.tag}_ua5.npz"
    if path.is_file():
        data = np.load(path)
        fits = {}
        for limit in (0.1, 0.2):
            mask = (data["control"] >= 0.0) & (data["control"] <= limit)
            separation = np.polyfit(data["control"][mask], data["reaction"][mask], 1)
            per_point = np.polyfit(data["control"][mask] / 2, data["reaction"][mask], 1)
            fits[str(limit)] = dict(points=int(np.sum(mask)),
                separation_affine_N_per_mm=separation.tolist(), per_point_affine_N_per_mm=per_point.tolist())
        curves["ordinary_ua5"] = fits
    references = {str(ua): fig3_report(HERE.parents[1] / "verification" / "holey_lattice" / "reference_data" /
                                      f"Fig3_NudgeTestExpFECompare_Pre{ua}.npz") for ua in (4, 5)}
    report = dict(commands=sys.argv, units="mm, N, N mm", source="Zhang et al., DOI 10.1016/j.tws.2024.112222; extracted primary Sec. 3.1/3.4 and Table 2",
        adopted_convention=dict(per_point_displacement="half the two-point separation change, equal to the measured 90-degree-wedge X displacement",
            force="one embedded bar's opposite-Y force, conjugate to separation change when total point force vanishes at equilibrium",
            work="pair work = 2 * integral(F_one_bar d u_per_point) = integral(F_separation d separation); single plotted area is separate from total pair work",
            reference_FE="three-dimensional Abaqus C3D8R; unlike the straight-sided plane-strain T6 model used here"),
        preloads=preloads, ordinary_curve_fits=curves, paper=references)
    output = base / f"nudge_convention_{args.tag}.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def _minimum_jacobian(model, system, x, control):
    """Minimum quadrature determinant for T6, doubled area for T3."""
    import jax.numpy as jnp
    coordinates = system.coordinates(x, control)[model.mesh.triangles]
    if model.element == "T6":
        from reconfig.models.quadratic_plane_strain import deformation_gradients
        F = deformation_gradients(model.mesh, jnp.asarray(system.coordinates(x, control)))
        return float(jnp.min(F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]))
    cross = ((coordinates[:, 1, 0] - coordinates[:, 0, 0]) *
             (coordinates[:, 2, 1] - coordinates[:, 0, 1]) -
             (coordinates[:, 2, 0] - coordinates[:, 0, 0]) *
             (coordinates[:, 1, 1] - coordinates[:, 0, 1]))
    return float(np.min(cross))


def _stability_event(model, system, label, x, control, tolerance=1e-9):
    from scipy.sparse.linalg import eigsh
    x = np.asarray(x, dtype=np.float64)
    residual = system.grad_max(x, control)
    if residual > 2e-8:
        raise RuntimeError(f"{label} is not stationary: max|g|={residual}")
    H = system.hessian(x, control).tocsc()
    method = "numpy.linalg.eigvalsh(dense H) for n_free < 20"
    if system.n_free < 20:
        values = np.linalg.eigvalsh(H.toarray())
    else:
        # The smallest positive and negative modes are extremely clustered.
        # Shift inversion resolves both sides of zero instead of asking the
        # extrapolating SA iteration to resolve an absolute 1e-11 tolerance.
        values = eigsh(H, k=4, sigma=0.0, which="LM", tol=1e-10, ncv=40)[0]
        method = "eigsh(H, k=4, sigma=0.0, which='LM', tol=1e-10, ncv=40), sorted algebraically; independent near-zero spectrum"
    values = np.sort(values)
    if np.min(values) < -tolerance:
        classification = "indefinite"
    elif np.min(values) > tolerance:
        classification = "positive_definite_on_H_free"
    else:
        classification = "near_singular"
    result = dict(state=label, separation_control_mm=float(control),
                  per_point_displacement_mm=0.5 * float(control),
                  force_N=system.reaction(x, control), shear_mm=system.shear(x, control),
                  energy_Nmm=system.energy_of(x, control), grad_max_N=residual,
                  minimum_quadrature_J_or_doubled_area=_minimum_jacobian(model, system, x, control),
                  smallest_algebraic_eigenvalues_N_per_mm=values.tolist(),
                  method=method,
                  classification=classification, classification_tolerance_N_per_mm=tolerance)
    print("STABILITY " + json.dumps(result), flush=True)
    return result, x


def _refine_force_peak(system, arrays, pitch=None):
    """Refine a smooth force peak, or identify a coincident pitch cusp."""
    from scipy.optimize import brentq

    force = np.asarray(arrays["reaction"])
    control = np.asarray(arrays["control"])
    candidates = [k for k in range(1, len(force) - 1)
                  if force[k] > 0 and force[k] >= force[k - 1] and force[k] >= force[k + 1] and
                  control[k - 1] < control[k] < control[k + 1]]
    if not candidates:
        raise RuntimeError("no sampled interior force maximum has an increasing-control bracket")
    index = max(candidates, key=lambda k: force[k])
    lo, hi = map(float, (control[index - 1], control[index + 1]))
    if pitch is not None and index == int(pitch["index"]):
        critical = float(pitch["un"])
        if not np.isclose(float(control[index]), critical, rtol=0.0, atol=1e-10):
            raise RuntimeError("force peak's critical index disagrees with the recorded pitch control")
        eigenvalues = np.asarray(pitch.get("eigenvalues_N_per_mm", pitch.get("eigenvalues", [])), float)
        parities = np.asarray(pitch.get("parities", []), float)
        if (eigenvalues.size == 0 or abs(eigenvalues[0]) > 1e-9
                or parities.size == 0 or abs(parities[0] + 1.0) > 1e-5):
            raise RuntimeError(f"coincident force peak lacks a verified near-singular odd pitch: {pitch}")
        state = _state_arrays(system, arrays["x"][index], float(control[index]))
        measured_force = float(state["reaction"][0])
        if (float(state["grad_max"][0]) > 2e-8
                or not np.all(np.isfinite(state["x"])) or not np.all(np.isfinite(state["energy"]))
                or not np.isclose(measured_force, float(force[index]), rtol=1e-8, atol=1e-9)):
            raise RuntimeError("pitch-cusp state does not match the selected equilibrium model")
        event = dict(
            x=state["x"][0].copy(), force=measured_force,
            separation_control_mm=float(control[index]), bracket_separation_mm=[lo, hi],
            index=index, derivative=None, smooth_force_derivative=False,
            event_type="pitch_cusp_force_limit", evaluations=1,
            method="Ordered discrete maximum at the independently located pitch; no smooth derivative root is imposed across the two branches",
            pitch_eigenvalues_N_per_mm=eigenvalues.tolist(), pitch_parities=parities.tolist(),
            grad_max=float(state["grad_max"][0]),
            neighbor_force_margin_N=[float(force[index] - force[index - 1]),
                                       float(force[index] - force[index + 1])],
            force_secants_N_per_mm=[
                float((force[index] - force[index - 1]) / (control[index] - control[index - 1])),
                float((force[index + 1] - force[index]) / (control[index + 1] - control[index]))])
        print("PITCH_FORCE_LIMIT " + json.dumps(
            {key: value for key, value in event.items() if key != "x"}), flush=True)
        return event
    cache = {}

    def state(un, guess=None):
        if un not in cache:
            if guess is None:
                ratio = (un - lo) / (hi - lo)
                guess = (1.0 - ratio) * cache[lo]["x"] + ratio * cache[hi]["x"]
            x, newton = stationary(system, guess, un, gtol=2e-12, max_iter=20)
            if not newton["converged"]:
                raise RuntimeError(f"force-peak state failed at separation control={un}: {newton}")
            derivative = stationary_reaction_derivative(system, x, un)
            cache[un] = dict(x=x, force=system.reaction(x, un), derivative=derivative,
                             grad_max=newton["grad_max"], newton=newton)
        return cache[un]

    state(lo, arrays["x"][index - 1])
    state(hi, arrays["x"][index + 1])
    state(control[index], arrays["x"][index])
    try:
        root = brentq(lambda un: state(un)["derivative"], lo, hi, xtol=1e-11, rtol=4 * np.finfo(float).eps,
                      maxiter=40)
    except ValueError as error:
        raise RuntimeError(f"force derivative does not bracket a maximum: " +
                           str([(u, s["derivative"]) for u, s in cache.items()])) from error
    event = state(root)
    if abs(event["derivative"]) > 1e-7:
        raise RuntimeError(f"force-peak derivative residual too large: {event}")
    event.update(index=index, separation_control_mm=float(root),
                 bracket_separation_mm=[lo, hi], evaluations=len(cache),
                 method="damped-Newton equilibria; scipy brentq on dR/d(separation)=E_uu+G_u dot (-H^-1 G_u)")
    print("FORCE_PEAK_REFINEMENT " + json.dumps(
        {key: value for key, value in event.items() if key != "x"}), flush=True)
    return event


def _refine_descending_zero(system, segment):
    """Refine a stopped descending force zero on its actual double-precision arc."""
    from scipy import sparse as sp
    from reconfig.arclength import locate_on_curve

    if len(segment["control"]) < 2:
        raise RuntimeError("no bracketing point is available to refine the reaction zero")
    z0 = np.concatenate([segment["x"][-2], [segment["control"][-2]]])
    tangent = segment["tangent"][-2]
    trial_z = np.concatenate([segment["x"][-1], [segment["control"][-1]]])
    scale = np.concatenate([np.full(system.n_free, np.sqrt(system.n_free)), [1.0]])

    def residual(z):
        return np.asarray(system._G(z[:-1], z[-1]), float)

    def jacobian(z):
        column = system.mixed_derivative(z[:-1], z[-1])
        return sp.hstack([system.hessian(z[:-1], z[-1]), sp.csc_matrix(column[:, None])]).tocsr()

    zroot, _, counts = locate_on_curve(
        residual, jacobian, z0, tangent, float(segment["arc_step"][-1]),
        lambda z, _: system.reaction(z[:-1], z[-1]), scale=scale,
        tol=2e-8, xtol=2e-8, max_newton=10)
    root_arrays = _state_arrays(system, zroot[:-1], float(zroot[-1]))
    if abs(root_arrays["reaction"][0]) > 1e-9:
        raise RuntimeError(f"zero-force refinement did not converge tightly enough: {root_arrays['reaction']}")
    for key in segment:
        if key in ("x", "control", "energy", "grad_max", "shear", "reaction"):
            segment[key][-1] = root_arrays[key][0]
    return dict(control=float(zroot[-1]), force=root_arrays["reaction"][0],
                grad_max=root_arrays["grad_max"][0], evaluations=counts)


def finalize_branch(args):
    """Refine force peak and independently check pitch-side/zero-force stability."""
    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    base = HERE / "results"
    stem = f"{args.tag}_ua{args.ua:g}"
    pre = np.load(preloaded_path(args, base))
    system = model.actuated(pre["x"], args.ua)
    suffix = "_branched" if getattr(args, "complete_branch", False) else "_branched_seg1"
    input_path = base / f"actuated_{stem}{suffix}.npz"
    arrays = {key: np.load(input_path)[key].astype(np.float64, copy=False) for key in
              ("x", "control", "energy", "grad_max", "shear", "reaction")}
    source = json.loads(input_path.with_suffix(".json").read_text())
    pitch_report = source.get("pitch", source.get("critical"))
    if pitch_report is None:
        raise ValueError("the selected branch report lacks the recorded pitch")
    critical_un = float(pitch_report["un"])
    critical_index = int(source["stitch_counts"][0])
    peak = _refine_force_peak(system, arrays, pitch=dict(pitch_report, index=critical_index))
    pitch_cusp = peak["event_type"] == "pitch_cusp_force_limit" if "event_type" in peak else False
    peak_index = peak["per_point_index"] = peak["index"]
    peak["per_point_displacement_mm"] = 0.5 * peak["separation_control_mm"]
    del peak["index"]
    # Replace only that sampled junction by an independently stationary
    # double-precision event. Compute every scalar metric from the refined x,
    # never from the old x evaluated eagerly in a tuple of assignments.
    for key, value in _state_arrays(system, peak.pop("x"), peak["separation_control_mm"]).items():
        arrays[key][peak_index] = value[0]

    zero = None
    if abs(arrays["reaction"][-1]) <= 1e-9:
        x0, newton = stationary(system, arrays["x"][-1], float(arrays["control"][-1]),
                                gtol=2e-12, max_iter=20)
        if not newton["converged"]:
            raise RuntimeError(f"zero-force end polish failed: {newton}")
        for key, value in _state_arrays(system, x0, float(arrays["control"][-1])).items():
            arrays[key][-1] = value[0]
        zero = dict(separation_control_mm=float(arrays["control"][-1]),
                    force_N=float(arrays["reaction"][-1]), grad_max_N=float(arrays["grad_max"][-1]))

    ordinary = np.load(ordinary_path(args, base))
    below = np.flatnonzero(ordinary["control"] < critical_un)[-1]
    above = np.flatnonzero(ordinary["control"] > critical_un)[0]
    back = np.load(base / f"embedded_back_{stem}.npz")
    chosen = [("ordinary_below_pitch", ordinary["x"][below], ordinary["control"][below]),
              ("ordinary_above_pitch", ordinary["x"][above], ordinary["control"][above]),
              ("nearby_backward_sheared_branch", back["x"][0], back["control"][0]),
              ("refined_force_peak", arrays["x"][peak_index], arrays["control"][peak_index])]
    if zero is not None:
        chosen.append(("zero_force_state", arrays["x"][-1], arrays["control"][-1]))
    states = []
    for label, x, control in chosen:
        if pitch_cusp and label == "refined_force_peak":
            polish = np.asarray(x, dtype=np.float64).copy()
            solve = dict(converged=system.grad_max(polish, control) <= 2e-8,
                         grad_max=system.grad_max(polish, control), iterations=0,
                         reason="Preserve the separately refined, near-singular pitch equilibrium; no new pitch/control is fitted.")
        else:
            polish, solve = stationary(system, x, control, gtol=2e-12, max_iter=20)
        if not solve["converged"]:
            raise RuntimeError(f"{label} stability state did not polish: {solve}")
        event, x = _stability_event(model, system, label, polish, float(control))
        if pitch_cusp and label == "refined_force_peak":
            if event["classification"] != "near_singular":
                raise RuntimeError(f"pitch-coincident force limit is not independently near-singular: {event}")
            event["event_type"] = peak["event_type"]
            event["reported_pitch_eigenvalues_N_per_mm"] = peak["pitch_eigenvalues_N_per_mm"]
            event["reported_pitch_parities"] = peak["pitch_parities"]
        if label == "refined_force_peak":
            arrays["x"][peak_index] = x
        if label == "zero_force_state":
            arrays["x"][-1] = x
        if label in ("refined_force_peak", "zero_force_state"):
            index = peak_index if label == "refined_force_peak" else -1
            for key, value in _state_arrays(system, x, float(control)).items():
                arrays[key][index] = value[0]
        states.append(event)
        if event["minimum_quadrature_J_or_doubled_area"] <= 0:
            raise RuntimeError(f"nonpositive deformation Jacobian at {label}")
    output = base / f"actuated_{stem}_branched_verified.npz"
    np.savez_compressed(output, **arrays)
    report = dict(commands=sys.argv, units="mm, N, N mm", source_report=input_path.with_suffix(".json").name,
                  force_peak_refinement=peak, zero_force_refinement=zero,
                  stability_events=states,
                  interpretation="Positive-definite H_free classes are constrained local stability checks; pitch-side results test stability exchange, while a zero-force result is not automatically a stable sheared state. A pitch-cusp force limit is an ordered discrete maximum at the near-singular branch switch, not a fitted dF/ds=0 root. Neither measures the relaxed landscape barrier.",
                  curve=curve_metrics(arrays),
                  wedge_frame=_wedge_metrics(arrays, critical_un, critical_index))
    if pitch_cusp:
        report["curve"]["force_limit"]["verified_pitch_event"] = peak
        report["curve"]["force_limit"]["kind"] = "pitch_cusp_force_limit"
        report["curve"]["force_limit"]["smooth_force_derivative"] = False
        # A parabola across a nonsmooth branch switch is not an event refinement.
        report["curve"]["force_limit"].pop("parabolic_refined", None)
    else:
        report["curve"]["force_limit"]["stationary_refined"] = peak
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("force_peak_refinement", "zero_force_refinement", "stability_events", "curve")}, indent=2), flush=True)


def _refine_backward_control(system, segment, target):
    """Replace an overshooting terminal arc point by a pitch-side equilibrium."""
    from scipy import sparse as sp
    from reconfig.arclength import locate_on_curve

    if len(segment["control"]) < 2:
        raise RuntimeError("a control crossing cannot be refined without an arc bracket")
    z0 = np.concatenate([segment["x"][-2], [segment["control"][-2]]])
    tangent = segment["tangent"][-2]
    scale = np.concatenate([np.full(system.n_free, np.sqrt(system.n_free)), [1.0]])

    def residual(z):
        return np.asarray(system._G(z[:-1], z[-1]), float)

    def jacobian(z):
        column = system.mixed_derivative(z[:-1], z[-1])
        return sp.hstack([system.hessian(z[:-1], z[-1]), sp.csc_matrix(column[:, None])]).tocsr()

    zroot, troot, counts = locate_on_curve(
        residual, jacobian, z0, tangent, float(segment["arc_step"][-1]),
        lambda z, _: z[-1] - target, scale=scale,
        tol=2e-8, xtol=2e-8, max_newton=10)
    if abs(float(zroot[-1]) - target) > 1e-10:
        raise RuntimeError(f"backward control refinement missed its target: {zroot[-1]} versus {target}")
    root = _state_arrays(system, zroot[:-1], float(zroot[-1]))
    if root["grad_max"][0] > 1e-8:
        raise RuntimeError(f"backward control refinement is not stationary: {root['grad_max']}")
    for key in ("x", "control", "energy", "grad_max", "shear", "reaction"):
        segment[key][-1] = root[key][0]
    segment["tangent"][-1] = troot
    return dict(target_control=target, control=float(zroot[-1]),
                force=float(root["reaction"][0]), grad_max=float(root["grad_max"][0]),
                evaluations=counts)


def initialize_backward(args):
    """Create the exact two-state checkpoint needed by the validated backward recovery."""
    if not np.isfinite(args.max_seconds) or args.max_seconds < 0:
        raise ValueError("max_seconds must be finite and nonnegative")
    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    base = HERE / "results"
    stem = f"{args.tag}_ua{args.ua:g}"
    pre = np.load(preloaded_path(args, base))
    system = model.actuated(pre["x"], args.ua)
    critical_path = base / f"embedded_bifurcation_{stem}.npz"
    critical_report = json.loads(critical_path.with_suffix(".json").read_text())
    for key, expected in (("seed_amplitude_mm", args.amplitude),
                          ("local_size_mm", args.local_size), ("ua", args.ua)):
        if not np.isclose(float(critical_report[key]), float(expected)):
            raise ValueError(f"critical checkpoint does not match requested {key}")
    critical_control = float(critical_report["un"])
    with np.load(critical_path) as critical:
        critical_x = critical["x"].copy()
        eigenvalues = critical["eigenvalues"].copy()
    if (critical_x.dtype != np.float64 or critical_x.shape != (system.n_free,)
            or not np.all(np.isfinite(critical_x)) or not np.all(np.isfinite(eigenvalues))
            or eigenvalues.ndim != 1 or not len(eigenvalues)
            or abs(eigenvalues[0]) > 1e-6
            or float(np.load(critical_path)["un"]) != critical_control
            or system.grad_max(critical_x, critical_control) > 2e-8
            or abs(system.reaction(critical_x, critical_control)
                   - float(critical_report["force_N"])) > 2e-8):
        raise ValueError("backward initialization requires a validated matching saved pitch")
    branch_path = base / f"embedded_branch_start_{stem}.npz"
    with np.load(branch_path) as launch:
        branch_x = launch["x"].copy()
        branch_control = float(launch["un"])
        branch_eigenvalues = launch["eigenvalues"].copy()
    if (branch_x.dtype != np.float64 or branch_x.shape != (system.n_free,)
            or not np.all(np.isfinite(branch_x))
            or branch_control != critical_control + args.launch_offset
            or branch_eigenvalues.ndim != 1 or not len(branch_eigenvalues)
            or not np.all(np.isfinite(branch_eigenvalues))
            or branch_eigenvalues[0] < -1e-8):
        raise ValueError("backward initialization requires an accepted matched branch start")
    source = _state_arrays(system, branch_x, branch_control)
    if (source["grad_max"][0] > 1e-8 or source["shear"][0] <= 1e-4
            or not np.all(np.isfinite(source["x"]))):
        raise ValueError("saved branch start is no longer a stationary positive-shear state")
    back_stop = critical_control + args.back_tolerance
    output = base / f"embedded_back_{stem}.npz"
    checkpoint_path = base / f"embedded_back_{stem}_checkpoint.npz"
    keys = ("x", "control", "energy", "grad_max", "shear", "reaction", "tangent", "arc_step")
    existing = (output, checkpoint_path, output.with_suffix(".json"))
    recovered = None
    if any(path.exists() for path in existing):
        # Only a complete raw record from the earlier one-step seam-check failure
        # can be finalized. Unrelated/partial/validated histories cannot be replaced.
        if not all(path.exists() for path in existing):
            raise FileExistsError("preserve an existing backward artifact")
        continuation = json.loads(existing[-1].read_text())
        with np.load(output) as raw:
            if any(key not in raw.files for key in keys):
                raise ValueError("raw backward bootstrap is missing required continuation fields")
            segment = {key: raw[key].copy() for key in keys}
        with np.load(checkpoint_path) as checkpoint:
            if (any(key not in checkpoint.files for key in keys)
                    or any(key not in checkpoint.files for key in
                           ("kind", "coordinate_precision", "complete"))):
                raise ValueError("raw backward observer checkpoint is incomplete")
            if (str(checkpoint["kind"]) != "actuated"
                    or str(checkpoint["coordinate_precision"]) != "float64"
                    or any(checkpoint[key].shape != segment[key].shape for key in keys)):
                raise ValueError("raw backward observer checkpoint does not match the bootstrap shape")
            observer = {key: checkpoint[key].copy() for key in keys}
            observer_complete = bool(checkpoint["complete"])
        raw_shapes_valid = (segment["x"].shape == (2, system.n_free)
                            and segment["tangent"].shape == (2, system.n_free + 1)
                            and all(segment[key].shape == (2,) for key in keys
                                    if key not in ("x", "tangent"))
                            and float(segment["control"][0]) == branch_control
                            and float(segment["control"][1]) < branch_control
                            and float(segment["arc_step"][0]) == 0.0
                            and float(segment["arc_step"][1]) > 0.0)
        raw_metadata_valid = (
            "initialization" not in continuation
            and continuation.get("kind") == "actuated"
            and continuation.get("output") == output.name
            and continuation.get("points") == 2
            and len(continuation.get("newton_iterations", [])) == 1
            and bool(continuation.get("continuation_converged", False))
            and float(continuation.get("requested_stop_control", np.nan)) == back_stop
            and len(continuation.get("controls", [])) == 2
            and np.array_equal(np.asarray(continuation["controls"]), segment["control"])
            and observer_complete == bool(continuation.get("terminal_stop_reached", False)))
        if (not raw_shapes_valid or not raw_metadata_valid
                or any(segment[key].dtype != np.float64 or not np.all(np.isfinite(segment[key]))
                       for key in keys)
                or any(observer[key].dtype != np.float64 or not np.all(np.isfinite(observer[key]))
                       for key in keys)
                or not np.array_equal(observer["x"][0], branch_x)
                or not np.array_equal(observer["x"][-1], segment["x"][-1])
                or not np.array_equal(observer["control"], segment["control"])):
            raise FileExistsError("preserve an existing backward artifact")
        archives = (output.with_name(output.stem + "_one_step_raw.npz"),
                    output.with_name(output.stem + "_one_step_raw_checkpoint.npz"),
                    output.with_name(output.stem + "_one_step_raw.json"))
        if any(path.exists() for path in archives):
            raise FileExistsError("preserve an existing raw backward-bootstrap archive")
        for source_path, archive_path in zip(existing, archives):
            shutil.copyfile(source_path, archive_path)
        recovered = dict(
            accepted_step_observer_start_bit_exact=True,
            accepted_step_observer_last_matches_output=True,
            repeated_continuation=False,
            output_start_max_abs_difference_mm=float(np.max(np.abs(segment["x"][0] - branch_x))),
            archives=[path.name for path in archives])
        print("PRESERVED_RAW_BACKWARD_BOOTSTRAP " + json.dumps(recovered), flush=True)
    else:
        segment, continuation = continue_curve(
            system, branch_x, branch_control, kind="actuated", direction=-1.0,
            stop_control=back_stop, output=output, ds=0.01, ds_max=0.03,
            max_steps=1, tol=2e-8, max_seconds=args.max_seconds)
    if len(segment["control"]) != 2:
        raise RuntimeError("backward bootstrap did not accept exactly one step")
    if not np.array_equal(segment["x"][0], branch_x):
        scale = np.sqrt(system.n_free)
        # follow_sparse stores scaled coordinates and returns scale * (x / scale).
        # Fresh continuation is accepted only when that round trip is bit exact.
        if recovered is None and not np.array_equal(
                segment["x"][0], (branch_x / scale) * scale):
            raise RuntimeError("backward bootstrap did not preserve the source or its exact scaled representation")
    # Restore the already validated source, while retaining every accepted new
    # state/tangent. Then recompute metrics on the exact source, not its round trip.
    for key in ("x", "energy", "grad_max", "shear", "reaction", "control"):
        segment[key][0] = source[key][0]
    if float(segment["control"][-1]) < back_stop:
        if not continuation["control_stop_reached"]:
            raise RuntimeError("backward bootstrap crossed the target without a valid control-stop bracket")
        refinement = _refine_backward_control(system, segment, back_stop)
    else:
        refinement = None
    shapes = segment["x"].shape, segment["tangent"].shape
    if (shapes != ((2, system.n_free), (2, system.n_free + 1))
            or any(len(segment[key]) != 2 for key in keys)
            or not all(np.all(np.isfinite(segment[key])) for key in keys)):
        raise RuntimeError("backward bootstrap produced invalid coordinates, fields, or tangent data")
    minimum_control = float(np.min(segment["control"]))
    maximum_grad = float(np.max(segment["grad_max"]))
    closed = bool(critical_control - args.back_tolerance <= minimum_control <= back_stop)
    if maximum_grad > 1e-8:
        raise RuntimeError("backward bootstrap exceeds its equilibrium tolerance")
    np.savez_compressed(output, **{key: segment[key] for key in keys})
    np.savez_compressed(checkpoint_path, **{key: segment[key] for key in keys},
                        coordinate_precision=np.array("float64"), kind=np.array("actuated"),
                        complete=np.array(closed))
    report = {key: value for key, value in continuation.items() if key != "controls"}
    report.update(kind="actuated", output=output.name,
                  complete=closed, critical_control=critical_control,
                  required_stop_control=back_stop, minimum_control=minimum_control,
                  max_grad=maximum_grad, control_refinement=refinement,
                  points=len(segment["control"]),
                  initialization=dict(source=branch_path.name,
                                      critical_source=critical_path.name,
                                      commands=sys.argv, one_accepted_backward_step=True,
                                      raw_one_step_recovery=recovered,
                                      source_grad_max_N=float(source["grad_max"][0]),
                                      source_shear_mm=float(source["shear"][0]),
                                      source_reaction_N=float(source["reaction"][0])))
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("BACKWARD_INITIALIZATION " + json.dumps(dict(
        output=output.name, points=2, minimum_control=minimum_control,
        required_stop_control=back_stop, complete=closed,
        max_grad=maximum_grad, control_refinement=refinement)), flush=True)
    return report


def resume_backward(args):
    """Complete an interrupted backward arc without redoing the pitch or launch."""
    if not np.isfinite(args.max_seconds) or args.max_seconds < 0:
        raise ValueError("--max-seconds must be finite and nonnegative")
    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    base = HERE / "results"
    stem = f"{args.tag}_ua{args.ua:g}"
    pre = np.load(preloaded_path(args, base))
    system = model.actuated(pre["x"], args.ua)
    critical_report_path = base / f"embedded_bifurcation_{stem}.json"
    critical_report = json.loads(critical_report_path.read_text())
    for key, expected in (("seed_amplitude_mm", args.amplitude),
                          ("local_size_mm", args.local_size), ("ua", args.ua)):
        if not np.isclose(float(critical_report[key]), float(expected)):
            raise ValueError(f"critical checkpoint does not match requested {key}")
    critical_un = float(critical_report["un"])
    back_stop = critical_un + args.back_tolerance
    checkpoint_path = base / f"embedded_back_{stem}_checkpoint.npz"
    with np.load(checkpoint_path) as source:
        keys = ("x", "control", "energy", "grad_max", "shear", "reaction", "tangent", "arc_step")
        saved_dtype = source["x"].dtype
        original_complete = bool(source["complete"])
        old = {key: source[key].astype(np.float64, copy=True) for key in keys}
        coordinate_precision = str(source["coordinate_precision"])
        kind = str(source["kind"])
    if kind != "actuated" or saved_dtype != np.dtype("float64") or coordinate_precision != "float64":
        raise ValueError("backward recovery requires an actuated, explicitly float64 checkpoint")
    if len(old["control"]) < 2 or any(len(old[key]) != len(old["control"]) for key in keys):
        raise ValueError("backward checkpoint has inconsistent state counts")
    if old["x"].shape != (len(old["control"]), system.n_free) or old["tangent"].shape != (
            len(old["control"]), system.n_free + 1):
        raise ValueError("backward checkpoint does not match the selected reduced system")
    if not all(np.all(np.isfinite(value)) for value in old.values()):
        raise ValueError("backward checkpoint contains a nonfinite value")
    old_max_grad = float(np.max(old["grad_max"]))
    if old_max_grad > 1e-8:
        raise ValueError(f"backward checkpoint max|g| is above acceptance tolerance: {old_max_grad}")
    if float(np.min(old["control"])) < critical_un - args.back_tolerance:
        raise ValueError("backward checkpoint has crossed beyond the pitch-side tolerance; do not splice a different branch")
    archive = base / f"embedded_back_{stem}_pre_resume_checkpoint.npz"
    if not archive.exists():
        np.savez_compressed(archive, **{key: old[key] for key in keys},
                            coordinate_precision=np.array("float64"), kind=np.array("actuated"),
                            complete=np.array(original_complete))

    if float(np.min(old["control"])) <= back_stop:
        segment, continuation = old, dict(message="preserved already-closed backward arc")
        new_points = 0
    else:
        start_control = float(old["control"][-1])
        start, solve = stationary(system, old["x"][-1], start_control,
                                  gtol=2e-12, max_iter=20)
        if not solve["converged"]:
            raise RuntimeError(f"backward checkpoint restart did not reach double-precision equilibrium: {solve}")
        print("BACKWARD_RESUME_POLISH " + json.dumps(dict(
            source_coordinate_precision=coordinate_precision,
            source_points=len(old["control"]), control=start_control,
            force_N=system.reaction(start, start_control), shear_mm=system.shear(start, start_control),
            grad_max_N=solve["grad_max"], iterations=solve["iterations"])), flush=True)
        segment, continuation = continue_curve(
            system, start, start_control, kind="actuated", direction=-1.0,
            stop_control=back_stop,
            output=base / f"embedded_back_{stem}_resumed.npz",
            initial_tangent=old["tangent"][-1], ds=0.01, ds_max=0.03,
            max_steps=250, tol=2e-8, max_seconds=args.max_seconds)
        new_points = len(segment["control"]) - 1

    minimum_control = float(np.min(segment["control"]))
    control_refinement = None
    if minimum_control < critical_un - args.back_tolerance:
        if not continuation.get("control_stop_reached", False):
            raise RuntimeError("backward arc overshot the pitch without a control-stop bracket")
        control_refinement = _refine_backward_control(system, segment, back_stop)
        print("BACKWARD_CONTROL_REFINEMENT " + json.dumps(control_refinement), flush=True)
    full = {key: np.concatenate([old[key][:-1], segment[key]])
            for key in ("x", "control", "energy", "grad_max", "shear", "reaction", "tangent", "arc_step")}
    minimum_control = float(np.min(full["control"]))
    closed = bool(critical_un - args.back_tolerance <= minimum_control <= back_stop)
    maximum_grad = float(np.max(full["grad_max"]))
    if maximum_grad > 1e-8 or not np.all(np.isfinite(full["x"])):
        raise RuntimeError("recovered backward path failed its finite/residual validation")
    output = base / f"embedded_back_{stem}.npz"
    np.savez_compressed(output, **full)
    np.savez_compressed(checkpoint_path, **{key: full[key] for key in keys},
                        coordinate_precision=np.array("float64"),
                        kind=np.array("actuated"), complete=np.array(closed))
    report = {key: value for key, value in continuation.items() if key != "controls"}
    report.update(kind="actuated", output=output.name, complete=closed,
                  critical_control=critical_un, required_stop_control=back_stop,
                  minimum_control=minimum_control, max_grad=maximum_grad,
                  control_refinement=control_refinement,
                  points=len(full["control"]),
                  recovery=dict(archive=archive.name, source_points=len(old["control"]),
                                new_points=new_points, original_jacobian_counts_and_time=(
                                    "Unavailable for the prefix interrupted by the outer deadline"),
                                commands=sys.argv))
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("BACKWARD_RECOVERY " + json.dumps(dict(closed=closed, minimum_control=minimum_control,
                                                required_stop_control=back_stop, points=len(full["control"]),
                                                new_points=new_points, max_grad=maximum_grad)), flush=True)


def _initialize_forward_checkpoint(system, checkpoint_path, branch_start_path, back, back_summary):
    """Bootstrap forward recovery from the exact saved shear-launch state."""
    if not back_summary.get("complete", False):
        raise ValueError("forward recovery requires a validated closed backward report")
    if back["x"].dtype != np.dtype("float64") or len(back["control"]) < 2:
        raise ValueError("forward recovery requires a float64 backward arc with at least two states")
    with np.load(branch_start_path) as launch:
        x0 = np.asarray(launch["x"])
        control0 = float(launch["un"])
    if (x0.dtype != np.dtype("float64") or x0.shape != (system.n_free,)
            or not np.all(np.isfinite(x0)) or not np.array_equal(x0, back["x"][0])
            or control0 != float(back["control"][0])):
        raise ValueError("saved shear launch is not the exact start of the recovered backward arc")
    initial = _state_arrays(system, x0, control0)
    if initial["grad_max"][0] > 1e-8 or initial["shear"][0] <= 1e-4:
        raise RuntimeError(f"saved launch is not a stationary positive-shear state: {initial}")
    reference = np.zeros((1, system.n_free + 1))
    reference[0, -1] = 1.0
    np.savez_compressed(
        checkpoint_path, **{key: initial[key] for key in
                          ("x", "control", "energy", "grad_max", "shear", "reaction")},
        tangent=reference, arc_step=np.zeros(1),
        coordinate_precision=np.array("float64"), kind=np.array("actuated"),
        complete=np.array(False), source=np.array(branch_start_path.name),
        source_back=np.array(back_summary["output"]),
        direction_reference=np.array("Increasing control, matching the original fresh forward continuation."))
    print("FORWARD_LAUNCH_RECOVERY " + json.dumps(dict(
        launch=branch_start_path.name, source_back=back_summary["output"],
        control=control0, force=float(initial["reaction"][0]),
        grad_max=float(initial["grad_max"][0]))), flush=True)


_FORWARD_DATA_KEYS = ("x", "control", "energy", "grad_max", "shear", "reaction", "tangent", "arc_step")


def _read_saved_arrays(path):
    """Close an NPZ before any validated recovery or replacement of its file."""
    with np.load(path) as saved:
        return {key: saved[key].copy() for key in saved.files}


def _merge_forward_checkpoint(system, checkpoint_path, prefix, segment, summary):
    """Persist an exact accepted-step observer segment, never a fitted/interpolated state."""
    if not summary["continuation_converged"] or summary["points"] != len(segment["control"]):
        raise ValueError("forward checkpoint does not match a converged continuation report")
    for label, data in (("prefix", prefix), ("observer", segment)):
        missing = [key for key in _FORWARD_DATA_KEYS if key not in data]
        if missing:
            raise ValueError(f"forward {label} is missing {missing}")
        count = len(data["control"])
        if count < 1 or data["x"].shape != (count, system.n_free):
            raise ValueError(f"forward {label} has an invalid coordinate shape")
        if data["tangent"].shape != (count, system.n_free + 1):
            raise ValueError(f"forward {label} has an invalid tangent shape")
        for key in ("control", "energy", "grad_max", "shear", "reaction", "arc_step"):
            if data[key].shape != (count,):
                raise ValueError(f"forward {label} has inconsistent {key} states")
        if any(data[key].dtype != np.dtype("float64") for key in _FORWARD_DATA_KEYS):
            raise ValueError(f"forward {label} must retain float64 checkpoint data")
        if any(not np.all(np.isfinite(data[key])) for key in _FORWARD_DATA_KEYS):
            raise ValueError(f"forward {label} contains a nonfinite value")
        if np.max(data["grad_max"]) > 2e-8:
            raise ValueError(f"forward {label} contains a nonstationary state")
    if (not np.array_equal(segment["x"][0], prefix["x"][-1])
            or float(segment["control"][0]) != float(prefix["control"][-1])):
        raise ValueError("forward observer does not start at the exact canonical checkpoint seam")
    if segment["arc_step"][0] != 0.0 or np.any(segment["arc_step"][1:] < 0.0):
        raise ValueError("forward observer has an invalid local arc-step history")

    full = {key: np.concatenate([prefix[key][:-1], segment[key]])
            for key in _FORWARD_DATA_KEYS}
    # The observer deliberately starts with a zero tangent placeholder. Keep
    # the existing exact tangent at the shared state; accepted tangents follow.
    junction = len(prefix["control"]) - 1
    full["tangent"][junction] = prefix["tangent"][-1]
    fresh = np.array([system.grad_max(x, control)
                      for x, control in zip(full["x"], full["control"])])
    if np.max(fresh) > 2e-8:
        raise RuntimeError(f"recovered forward history fails equilibrium verification: {np.max(fresh)}")
    # mechanics uses terminal_stop for both physical events and a time limit.
    # Only a requested control stop or a refined force crossing terminates it.
    complete = bool(summary["force_zero_reached"] or summary["control_stop_reached"])
    metadata = {key: value for key, value in prefix.items()
                if key not in _FORWARD_DATA_KEYS and key not in
                ("complete", "coordinate_precision", "kind", "last_segment_stop_reason", "last_segment_points")}
    np.savez_compressed(
        checkpoint_path, **{key: full[key] for key in _FORWARD_DATA_KEYS}, **metadata,
        complete=np.array(complete), coordinate_precision=np.array("float64"), kind=np.array("actuated"),
        last_segment_stop_reason=np.array(str(summary["stop_reason"])),
        last_segment_points=np.array(len(segment["control"])))
    status = dict(source_points=len(prefix["control"]), segment_points=len(segment["control"]),
                  new_points=len(segment["control"]) - 1, total_points=len(full["control"]),
                  complete=complete, independently_recomputed_max_grad=float(np.max(fresh)))
    return full, status


def _recover_forward_checkpoint(system, checkpoint_path, output, stitched_path, checkpoint):
    """Preserve and merge an older orphaned raw interval without another Newton step."""
    observer_path = output.with_name(output.stem + "_checkpoint.npz")
    report_path = output.with_suffix(".json")
    if not any(path.exists() for path in (output, observer_path, report_path)):
        return checkpoint, None
    if not all(path.exists() for path in (output, observer_path, report_path)):
        raise ValueError("an orphaned forward interval must retain output, observer and report")
    summary = json.loads(report_path.read_text())
    if summary["output"] != output.name:
        raise ValueError("forward output and report do not belong to the same continuation")
    raw = _read_saved_arrays(output)
    observer = _read_saved_arrays(observer_path)
    if len(observer["control"]) <= len(checkpoint["control"]):
        return checkpoint, None
    if summary["force_zero_reached"] or summary["control_stop_reached"]:
        raise ValueError("an orphaned event segment must be refined/validated before checkpoint recovery")
    if summary["points"] != len(raw["control"]) or len(raw["control"]) != len(observer["control"]):
        raise ValueError("orphaned forward output, observer and report have inconsistent point counts")
    for key in ("x", "control", "tangent", "arc_step"):
        if not np.array_equal(raw[key][1:], observer[key][1:]):
            raise ValueError(f"orphaned forward observer does not match accepted raw {key}")
    if (not np.array_equal(observer["x"][0], checkpoint["x"][-1])
            or float(observer["control"][0]) != float(checkpoint["control"][-1])
            or float(raw["control"][0]) != float(checkpoint["control"][-1])):
        raise ValueError("orphaned forward interval is not attached to the exact canonical source")
    if bool(observer["complete"]) != bool(summary["terminal_stop_reached"]):
        raise ValueError("forward observer terminal metadata does not match its report")

    archives = [
        (checkpoint_path, checkpoint_path.with_name(checkpoint_path.stem + "_pre_recovery.npz")),
        (output, output.with_name(output.stem + "_pre_recovery.npz")),
        (observer_path, observer_path.with_name(observer_path.stem + "_pre_recovery.npz")),
        (report_path, report_path.with_name(report_path.stem + "_pre_recovery.json")),
    ]
    stitched_report = stitched_path.with_suffix(".json")
    if stitched_path.exists() != stitched_report.exists():
        raise ValueError("provisional stitched output and report must be preserved together")
    if stitched_path.exists():
        archives.extend([
            (stitched_path, stitched_path.with_name(stitched_path.stem + "_pre_recovery.npz")),
            (stitched_report, stitched_report.with_name(stitched_report.stem + "_pre_recovery.json")),
        ])
    if any(destination.exists() for _, destination in archives):
        raise FileExistsError("preserving forward recovery would overwrite an existing archive")
    for source, destination in archives:
        shutil.copy2(source, destination)
    full, status = _merge_forward_checkpoint(
        system, checkpoint_path, checkpoint, observer, summary)
    recovery = dict(archives=[destination.name for _, destination in archives], **status)
    print("PRESERVED_RAW_FORWARD_CHECKPOINT " + json.dumps(recovery), flush=True)
    return _read_saved_arrays(checkpoint_path), recovery


def resume_forward(args):
    """Resume an interrupted forward arc without redoing the pitch or backward arc."""
    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    base = HERE / "results"
    stem = f"{args.tag}_ua{args.ua:g}"
    pre = np.load(preloaded_path(args, base))
    system = model.actuated(pre["x"], args.ua)
    critical_path = base / f"embedded_bifurcation_{stem}.npz"
    critical_report_path = critical_path.with_suffix(".json")
    critical_state = np.load(critical_path)
    critical_report = json.loads(critical_report_path.read_text())
    for key, expected in (("seed_amplitude_mm", args.amplitude),
                          ("local_size_mm", args.local_size), ("ua", args.ua)):
        if not np.isclose(float(critical_report[key]), float(expected)):
            raise ValueError(f"critical checkpoint does not match requested {key}")
    back = np.load(base / f"embedded_back_{stem}.npz")
    back_summary = json.loads((base / f"embedded_back_{stem}.json").read_text())
    checkpoint_path = base / f"embedded_forward_{stem}_checkpoint.npz"
    if not checkpoint_path.exists():
        _initialize_forward_checkpoint(
            system, checkpoint_path, base / f"embedded_branch_start_{stem}.npz", back, back_summary)
        print("FORWARD_RECOVERY_SOURCE initialized from the preserved shear launch because no partial forward checkpoint exists", flush=True)
    checkpoint = _read_saved_arrays(checkpoint_path)
    output = base / f"embedded_forward_{stem}_seg1.npz"
    stitched_path = base / f"actuated_{stem}_branched_seg1.npz"
    checkpoint, raw_recovery = _recover_forward_checkpoint(
        system, checkpoint_path, output, stitched_path, checkpoint)
    if bool(checkpoint["complete"]):
        raise ValueError("the requested source is already a complete termination checkpoint")
    start_control = float(checkpoint["control"][-1])
    start, solve = stationary(system, checkpoint["x"][-1], start_control, gtol=2e-12, max_iter=20)
    if not solve["converged"]:
        raise RuntimeError(f"checkpoint restart did not reach double-precision equilibrium: {solve}")
    print("RESUME_POLISH " + json.dumps(dict(
        source_coordinate_precision=str(checkpoint["x"].dtype), un=start_control,
        force_N=system.reaction(start, start_control), grad_max_N=solve["grad_max"],
        iterations=solve["iterations"])), flush=True)
    polished = _state_arrays(system, start, start_control)
    for key in polished:
        checkpoint[key][-1] = polished[key][0]
    common = dict(kind="actuated", direction=1.0, ds=0.02, ds_max=0.06,
                  max_steps=1200, tol=2e-8)
    segment, forward_summary = continue_curve(
        system, start, start_control, output=output, stop_control=args.stop,
        initial_tangent=checkpoint["tangent"][-1], max_seconds=args.max_seconds,
        stop_at_reaction_zero=True, **common)

    observer_path = output.with_name(output.stem + "_checkpoint.npz")
    observer = _read_saved_arrays(observer_path)
    if len(observer["control"]) != len(segment["control"]):
        raise ValueError("forward observer and continuation output have inconsistent point counts")
    for key in ("x", "control", "tangent", "arc_step"):
        if not np.array_equal(observer[key][1:], segment[key][1:]):
            raise ValueError(f"forward observer does not match the accepted segment {key}")
    if (not np.array_equal(observer["x"][0], start)
            or float(observer["control"][0]) != start_control):
        raise ValueError("forward observer does not preserve the polished exact start")

    refinement = None
    if forward_summary["force_zero_reached"]:
        # Crossings are refined on the new double-precision segment, never on
        # an interpolated or float32 state. Replace its overshooting endpoint.
        refinement = _refine_descending_zero(system, segment)
        for key in ("x", "control", "energy", "grad_max", "shear", "reaction"):
            observer[key][-1] = segment[key][-1]
        print("ZERO_REFINEMENT " + json.dumps(refinement), flush=True)
    forward, checkpoint_status = _merge_forward_checkpoint(
        system, checkpoint_path, checkpoint, observer, forward_summary)
    print("FORWARD_CHECKPOINT " + json.dumps(checkpoint_status), flush=True)

    ordinary = np.load(ordinary_path(args, base))
    critical_un = float(critical_report["un"])
    prefix_count = int(np.searchsorted(ordinary["control"], critical_un, side="right"))
    keys = ("x", "control", "energy", "grad_max", "shear", "reaction")
    prefix = {key: ordinary[key][:prefix_count] for key in keys}
    critical_arrays = _state_arrays(system, critical_state["x"], critical_un)
    back_reversed = {key: back[key][::-1] for key in keys}
    forward_tail = {key: forward[key][1:] for key in keys}
    if np.min(back["control"]) < critical_un - args.back_tolerance:
        raise RuntimeError("backward path has crossed below the pitch tolerance")
    arrays = _joined([prefix, critical_arrays, back_reversed, forward_tail])
    report_path = stitched_path
    np.savez_compressed(report_path, **arrays)
    metrics = curve_metrics(arrays)
    report = dict(
        ua=args.ua, tag=args.tag, element=model.element, local_size_mm=args.local_size,
        seed_amplitude_mm=args.amplitude, top_mode=model.top_mode, commands=sys.argv,
        pitch=critical_report, resume=dict(source=checkpoint_path.name,
            source_coordinate_precision=str(checkpoint["x"].dtype), source_points=len(checkpoint["control"]),
            polish=solve, segment_output=output.name, recovery=raw_recovery, checkpoint=checkpoint_status,
            stored_history_note="Retained checkpoint history and accepted observer states are float64; a time stop remains incomplete."),
        back={key: value for key, value in back_summary.items() if key not in ("controls", "newton_iterations")},
        forward={key: value for key, value in forward_summary.items() if key not in ("controls", "newton_iterations")},
        forward_total_points=len(forward["control"]), refinement=refinement,
        curve=metrics, wedge_frame=_wedge_metrics(arrays, critical_un, prefix_count),
        stability_verification="Pending independent smallest-algebraic Hessian checks on both sides of the pitch/force limit and at the zero-force state.",
        stitch_counts=[len(prefix["control"]), 1, len(back["control"]), len(forward_tail["control"])])
    report_path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("forward", "forward_total_points", "refinement", "curve", "wedge_frame")}, indent=2), flush=True)


def _nearest_displacement_seed(reference, deformed, target):
    """Transfer a displacement field for a warm start, never an equilibrium result."""
    from scipy.spatial import cKDTree

    reference = np.asarray(reference, dtype=np.float64)
    deformed = np.asarray(deformed, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (reference.ndim != 2 or reference.shape[1] != 2
            or deformed.shape != reference.shape or target.ndim != 2
            or target.shape[1] != 2 or not len(reference) or not len(target)):
        raise ValueError("displacement transfer requires matching planar source and target geometries")
    if not all(np.all(np.isfinite(value)) for value in (reference, deformed, target)):
        raise ValueError("displacement transfer requires finite coordinates")
    distances, indices = cKDTree(reference).query(target)
    return target + (deformed - reference)[indices], float(np.max(distances))


def _quadratic_displacement_seed(mesh, deformed, target):
    """Evaluate a coarse T6 displacement field at target material coordinates."""
    from scipy.spatial import cKDTree

    reference = np.asarray(mesh.X0, dtype=np.float64)
    deformed = np.asarray(deformed, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=int)
    if (reference.ndim != 2 or reference.shape[1] != 2
            or deformed.shape != reference.shape or target.ndim != 2
            or target.shape[1] != 2 or not len(target)
            or triangles.ndim != 2 or triangles.shape[1] != 6
            or len(triangles) == 0):
        raise ValueError("P2 transfer requires straight T6 source triangles and planar target nodes")
    if not all(np.all(np.isfinite(value)) for value in (reference, deformed, target)):
        raise ValueError("P2 transfer requires finite coordinates")
    if (np.any(triangles < 0) or np.max(triangles) >= len(reference)):
        raise ValueError("P2 source connectivity is out of bounds")
    geometry = reference[triangles]
    corners = geometry[:, :3]
    expected_mids = np.stack([
        0.5 * (corners[:, 0] + corners[:, 1]),
        0.5 * (corners[:, 1] + corners[:, 2]),
        0.5 * (corners[:, 2] + corners[:, 0])], axis=1)
    if np.max(np.abs(geometry[:, 3:] - expected_mids)) > 1e-12:
        raise ValueError("P2 transfer expects affine-reference T6 midside coordinates")
    e1 = corners[:, 1] - corners[:, 0]
    e2 = corners[:, 2] - corners[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    if np.any(np.abs(det) <= 1e-14):
        raise ValueError("P2 source has a degenerate affine reference triangle")
    indices = cKDTree(np.mean(corners, axis=1)).query(target, k=min(24, len(triangles)))[1]
    if indices.ndim == 1:
        indices = indices[:, None]
    vertices = corners[indices]
    first = vertices[:, :, 1] - vertices[:, :, 0]
    second = vertices[:, :, 2] - vertices[:, :, 0]
    delta = target[:, None, :] - vertices[:, :, 0]
    determinant = first[:, :, 0] * second[:, :, 1] - first[:, :, 1] * second[:, :, 0]
    b1 = (delta[:, :, 0] * second[:, :, 1] - delta[:, :, 1] * second[:, :, 0]) / determinant
    b2 = (first[:, :, 0] * delta[:, :, 1] - first[:, :, 1] * delta[:, :, 0]) / determinant
    barycentric = np.stack([1.0 - b1 - b2, b1, b2], axis=2)
    inside = np.all(barycentric >= -1e-10, axis=2)
    projected_weights = np.clip(barycentric, 0.0, 1.0)
    projected_weights /= np.sum(projected_weights, axis=2, keepdims=True)
    projected = np.einsum("nki,nkij->nkj", projected_weights, vertices)
    gap = np.linalg.norm(projected - target[:, None, :], axis=2)
    gap[inside] = 0.0
    # Prefer an actually containing source element. Otherwise use the closest
    # point on a source triangle among the nearby candidates, explicitly
    # reporting that this is boundary projection, not interpolation.
    selected = np.argmin(np.where(inside, -1.0, gap), axis=1)
    rows = np.arange(len(target))
    lambdas = barycentric[rows, selected]
    outside = ~inside[rows, selected]
    lambdas[outside] = projected_weights[rows[outside], selected[outside]]
    maximum_gap = float(np.max(gap[rows, selected]))
    source_nodes = triangles[indices[rows, selected]]
    shape = np.column_stack([
        lambdas * (2.0 * lambdas - 1.0),
        4.0 * lambdas[:, 0] * lambdas[:, 1],
        4.0 * lambdas[:, 1] * lambdas[:, 2],
        4.0 * lambdas[:, 2] * lambdas[:, 0]])
    field = deformed[source_nodes]
    return np.einsum("ni,nij->nj", shape, field), maximum_gap, int(np.sum(outside))


def map_coarse_seed(args):
    """Map one independently stationary coarse sheared state into a fine warm start."""
    base = HERE / "results"
    stem = f"{args.tag}_ua{args.ua:g}"
    critical_path = base / f"embedded_bifurcation_{stem}.npz"
    critical_report = json.loads(critical_path.with_suffix(".json").read_text())
    for key, expected in (("seed_amplitude_mm", args.amplitude),
                          ("local_size_mm", args.local_size), ("ua", args.ua)):
        if not np.isclose(float(critical_report[key]), float(expected)):
            raise ValueError(f"critical checkpoint does not match requested {key}")
    with np.load(critical_path) as critical:
        critical_control = float(critical["un"])
    launch_control = critical_control + args.launch_offset
    source_path = Path(args.coarse_branch)
    if not source_path.is_absolute():
        source_path = base / source_path
    analysis_report = json.loads(source_path.with_suffix(".json").read_text())
    source_report = analysis_report
    if "ua" not in source_report:
        source_report = json.loads((base / source_report["source_report"]).read_text())
    if (float(source_report["ua"]) != float(args.ua)
            or float(source_report["local_size_mm"]) != float(args.coarse_local_size)
            or float(source_report["seed_amplitude_mm"]) != float(args.amplitude)
            or source_report["tag"] != args.coarse_tag
            or source_report["top_mode"] != args.top_mode
            or source_report["element"] != args.element
            or not analysis_report.get("force_peak_refinement")
            or not analysis_report.get("zero_force_refinement")
            or len(analysis_report.get("stability_events", [])) < 3):
        raise ValueError("coarse source is not a matching independently analyzed actuated branch")
    coarse_args = argparse.Namespace(**vars(args))
    coarse_args.tag = args.coarse_tag
    coarse_args.preload_tag = args.coarse_tag
    coarse_args.local_size = args.coarse_local_size
    coarse_model = selected_model(args.top_mode, args.amplitude, args.mesh,
                                  local_size=args.coarse_local_size, element=args.element)
    coarse_pre = np.load(preloaded_path(coarse_args, base))
    coarse_system = coarse_model.actuated(coarse_pre["x"], args.ua)
    fine_model = selected_model(args.top_mode, args.amplitude, args.mesh,
                                local_size=args.local_size, element=args.element)
    fine_pre = np.load(preloaded_path(args, base))
    fine_system = fine_model.actuated(fine_pre["x"], args.ua)
    with np.load(source_path) as source:
        arrays = {key: source[key].copy() for key in
                  ("x", "control", "energy", "grad_max", "shear", "reaction")}
        candidates = np.flatnonzero(source["shear"] > 1e-4)
        if not len(candidates):
            raise ValueError("coarse branch has no positive-shear source state")
        index = int(candidates[np.argmin(np.abs(source["control"][candidates] - launch_control))])
        source_x = arrays["x"][index].copy()
        source_control = float(arrays["control"][index])
    if any(len(value) != len(arrays["control"]) for value in arrays.values()):
        raise ValueError("coarse source arrays have inconsistent state counts")
    if (source_x.dtype != np.float64 or source_x.shape != (coarse_system.n_free,)
            or not np.isfinite(source_x).all() or not all(
                np.all(np.isfinite(value)) for value in arrays.values())):
        raise ValueError("coarse source does not contain finite float64 equilibria")
    if abs(source_control - launch_control) > 0.1:
        raise ValueError("nearest positive-shear coarse state is too far from the launch control")
    source_residual = coarse_system.grad_max(source_x, source_control)
    if not np.isfinite(source_residual) or source_residual > 2e-8 or not np.isclose(
            coarse_system.shear(source_x, source_control), arrays["shear"][index],
            rtol=1e-10, atol=1e-10):
        raise ValueError("coarse source state fails independent stationarity/shear validation")
    source_coordinates = coarse_system.coordinates(source_x, source_control)
    transfer = getattr(args, "coarse_transfer", "nearest")
    if transfer == "nearest":
        mapped, maximum_distance = _nearest_displacement_seed(
            coarse_model.mesh.X0, source_coordinates, fine_model.mesh.X0)
        outside_count = None
    elif transfer == "p2":
        mapped, maximum_distance, outside_count = _quadratic_displacement_seed(
            coarse_model.mesh, source_coordinates, fine_model.mesh.X0)
    else:
        raise ValueError("coarse transfer must be nearest or p2")
    if maximum_distance > args.coarse_local_size:
        raise ValueError("coarse-to-fine displacement transfer exceeds one coarse mesh size")
    x_seed = np.asarray(mapped.ravel()[fine_system.free_idx], dtype=np.float64)
    seed_shear = fine_system.shear(x_seed, launch_control)
    minimum_jacobian = _minimum_jacobian(fine_model, fine_system, x_seed, launch_control)
    seed_residual = fine_system.grad_max(x_seed, launch_control)
    candidate_valid = bool(np.isfinite(seed_shear) and seed_shear > 1e-4
                           and np.isfinite(minimum_jacobian) and minimum_jacobian > 0
                           and np.isfinite(seed_residual))
    suffix = "_p2" if transfer == "p2" else ""
    output = base / f"mapped_seed_{stem}_from_{args.coarse_tag}{suffix}.npz"
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(f"preserve existing mapped-seed artifact: {output}")
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    report = dict(
        commands=sys.argv, units="mm, N, MPa, N mm", ua_mm=args.ua,
        source_path=source_path.name, source_sha256=source_sha256,
        source_index=index, source_control_mm=source_control,
        source_shear_mm=float(arrays["shear"][index]),
        source_grad_max_N=source_residual,
        target_control_mm=launch_control,
        target_mesh_local_size_mm=args.local_size,
        coarse_mesh_local_size_mm=args.coarse_local_size,
        source_control_gap_mm=source_control - launch_control,
        selection="nearest positive-shear equilibrium in the raw separation control; no force interpolation",
        transfer=("coarse T6 piecewise-quadratic displacement evaluation inside source triangles, nearest-triangle-boundary projection outside; pure warm start, not equilibrium"
                  if transfer == "p2" else
                  "nearest source-node displacement sampled at target reference nodes; pure warm start, not an equilibrium or spliced equilibrium path"),
        transfer_method=transfer,
        maximum_nearest_distance_mm=(maximum_distance if transfer == "nearest" else None),
        maximum_source_triangle_projection_gap_mm=(maximum_distance if transfer == "p2" else None),
        source_polygon_outside_count=outside_count,
        mapped_shear_mm=seed_shear if np.isfinite(seed_shear) else None,
        mapped_min_quadrature_J=minimum_jacobian if np.isfinite(minimum_jacobian) else None,
        mapped_grad_max_N=seed_residual if np.isfinite(seed_residual) else None,
        candidate_valid=candidate_valid,
        fine_acceptance_requirement="independent damped-Newton max|g|<=2e-8 N, shear>1e-4 mm, fresh finite modes, eig0>=-1e-8 N/mm")
    np.savez_compressed(output, x_seed=x_seed, control=np.array(launch_control),
                        target_ua=np.array(args.ua), source_control=np.array(source_control),
                        source_index=np.array(index), source_sha256=np.array(source_sha256),
                        candidate_valid=np.array(candidate_valid),
                        max_source_distance_mm=np.array(maximum_distance),
                        projection_gap_mm=np.array(maximum_distance if transfer == "p2" else np.nan),
                        projection_outside_count=np.array(-1 if outside_count is None else outside_count))
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("MAPPED_SHEAR_SEED " + json.dumps(report, indent=2), flush=True)
    return report


def resume_launch(args):
    """Retry the fixed-control launch from a saved pitch without repeating bisections."""
    if not getattr(args, "launch_report_tag", None) or any(
            char in args.launch_report_tag for char in ("/", "\\")):
        raise ValueError("--resume-launch requires a distinct flat --launch-report-tag")
    seed_path = getattr(args, "launch_seed_path", None)
    if seed_path is None and (not np.isfinite(args.launch_amplitude) or args.launch_amplitude <= 0):
        raise ValueError("saved-pitch launch amplitude must be finite and positive")
    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    base = HERE / "results"
    stem = f"{args.tag}_ua{args.ua:g}"
    pre = np.load(preloaded_path(args, base))
    system = model.actuated(pre["x"], args.ua)
    critical_path = base / f"embedded_bifurcation_{stem}.npz"
    critical_report = json.loads(critical_path.with_suffix(".json").read_text())
    for key, expected in (("seed_amplitude_mm", args.amplitude),
                          ("local_size_mm", args.local_size), ("ua", args.ua)):
        if not np.isclose(float(critical_report[key]), float(expected)):
            raise ValueError(f"critical checkpoint does not match requested {key}")
    with np.load(critical_path) as critical:
        x_critical = critical["x"].copy()
        modes = critical["reduced_modes"].copy()
        critical_control = float(critical["un"])
        first_eigenvalue = float(critical["eigenvalues"][0])
    if (x_critical.dtype != np.float64 or modes.dtype != np.float64
            or x_critical.shape != (system.n_free,) or modes.shape != (system.n_free, 2)
            or not np.all(np.isfinite(x_critical)) or not np.all(np.isfinite(modes))):
        raise ValueError("saved pitch does not contain finite float64 coordinates and two reduced modes")
    if critical_control != float(critical_report["un"]):
        raise ValueError("saved pitch control disagrees with its report")
    if abs(first_eigenvalue) > 1e-6 or system.grad_max(x_critical, critical_control) > 2e-8:
        raise ValueError("saved pitch fails its near-critical stationarity criterion")
    critical_force = system.reaction(x_critical, critical_control)
    if abs(critical_force - float(critical_report["force_N"])) > 2e-8:
        raise ValueError("saved pitch force disagrees with its report")
    path = np.load(ordinary_path(args, base))
    launch_control = critical_control + args.launch_offset
    intervals = np.flatnonzero((path["control"][:-1] - launch_control) *
                               (path["control"][1:] - launch_control) <= 0)
    if not len(intervals):
        raise RuntimeError(f"original path does not bracket launch control {launch_control}")
    k = int(intervals[0])
    fraction = float((launch_control - path["control"][k]) /
                     (path["control"][k + 1] - path["control"][k]))
    guess = (1.0 - fraction) * path["x"][k] + fraction * path["x"][k + 1]
    symmetric_x, fundamental = stationary(system, guess, launch_control, gtol=2e-12)
    if not fundamental["converged"]:
        raise RuntimeError(f"saved-launch polarised state did not converge: {fundamental}")
    direction = modes[:, 0].copy()
    reference = system.coordinates(x_critical, critical_control)
    variation = system.coordinates(x_critical + direction, critical_control) - reference
    normalization = np.max(np.linalg.norm(variation, axis=1))
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("saved critical mode cannot be normalized in physical coordinates")
    direction /= normalization
    if system.shear(symmetric_x + 1e-5 * direction, launch_control) < system.shear(symmetric_x, launch_control):
        direction = -direction
    seed = symmetric_x + args.launch_amplitude * direction
    source_sha256 = None
    source_control = None
    source_index = None
    if seed_path is not None:
        seed_path = Path(seed_path)
        if not seed_path.is_absolute():
            seed_path = base / seed_path
        with np.load(seed_path) as candidate:
            required = {"x_seed", "control", "target_ua", "source_control",
                        "source_index", "source_sha256", "candidate_valid"}
            if required.difference(candidate.files) or not bool(candidate["candidate_valid"]):
                raise ValueError("mapped seed lacks a valid candidate and complete provenance")
            external = candidate["x_seed"].copy()
            source_control = float(candidate["source_control"])
            source_index = int(candidate["source_index"])
            source_sha256 = str(candidate["source_sha256"])
            if (external.dtype != np.float64 or external.shape != (system.n_free,)
                    or not np.all(np.isfinite(external))
                    or float(candidate["target_ua"]) != float(args.ua)
                    or float(candidate["control"]) != launch_control):
                raise ValueError("mapped seed does not match the selected system and launch control")
        if system.shear(external, launch_control) <= 1e-4:
            raise ValueError("mapped warm start is not positive shear")
        seed = external
    attempt = base / f"embedded_launch_attempt_{stem}_{args.launch_report_tag}.npz"
    branch_start = base / f"embedded_branch_start_{stem}.npz"
    for saved in (attempt, branch_start):
        if saved.exists():
            raise FileExistsError(f"preserve existing saved-pitch launch artifact: {saved}")
    report = dict(
        commands=sys.argv, units="mm, N, MPa, N mm", ua_mm=args.ua,
        critical_source=critical_path.name, ordinary_source=ordinary_path(args, base).name,
        preload_source=preloaded_path(args, base).name,
        method=("Damped Newton from the preserved coarse-to-fine warm start; no repeated bisections or interpolated equilibrium"
                if seed_path is not None else
                "Damped Newton fixed-control launch from the saved pitch and its first reduced mode; no repeated bisections or L-BFGS relaunch"),
        launch_amplitude_mm=(None if seed_path is not None else float(args.launch_amplitude)),
        control_mm=launch_control, mapped_seed_path=(seed_path.name if seed_path is not None else None),
        mapped_source_control_mm=source_control, mapped_source_index=source_index,
        mapped_source_sha256=source_sha256,
        initial_shear_mm=system.shear(symmetric_x, launch_control),
        fundamental_solve=fundamental, accepted_branch_start=False)
    np.savez_compressed(attempt, x_seed=np.asarray(seed, dtype=np.float64),
                        symmetric_x=np.asarray(symmetric_x, dtype=np.float64),
                        direction=np.asarray(direction, dtype=np.float64),
                        critical_x=x_critical, critical_control=critical_control,
                        control=launch_control, complete=np.array(False),
                        state=np.array("mapped_seed_only" if seed_path is not None else "mode_seed_only"))
    print("SAVED_PITCH_LAUNCH " + json.dumps({key: report[key] for key in (
        "critical_source", "ordinary_source", "launch_amplitude_mm", "control_mm")},
        indent=2), flush=True)
    try:
        branch_x, newton = stationary(system, seed, launch_control, gtol=2e-12)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        attempt.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        raise
    residual = system.grad_max(branch_x, launch_control)
    converged = bool(newton.get("converged", False)) and residual <= 2e-8
    report["newton"] = newton
    if not converged:
        np.savez_compressed(attempt, x_seed=np.asarray(seed, dtype=np.float64),
                            symmetric_x=np.asarray(symmetric_x, dtype=np.float64),
                            direction=np.asarray(direction, dtype=np.float64),
                            x=np.asarray(branch_x, dtype=np.float64),
                            critical_x=x_critical, critical_control=critical_control,
                            control=launch_control, grad_max=residual, complete=np.array(False),
                            state=np.array("unconverged_equilibrium"))
        report["max_grad_N"] = residual
        attempt.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        raise RuntimeError(f"saved-pitch Newton launch did not reach stationarity: {newton}")
    values, vectors, parities = lowest_modes(system, branch_x, launch_control)
    branch = dict(un=launch_control, shear=system.shear(branch_x, launch_control),
                  energy=system.energy_of(branch_x, launch_control),
                  eig0=float(values[0]), eigenvalues=values.tolist(), parities=parities,
                  grad_max=residual, solve=dict(newton=newton))
    valid = (np.isfinite(branch["shear"]) and branch["shear"] > 1e-4
             and values[0] >= -1e-8 and np.all(np.isfinite(values))
             and np.all(np.isfinite(vectors)) and np.all(np.isfinite(parities)))
    report.update(branch=branch, accepted_branch_start=bool(valid))
    np.savez_compressed(attempt, x_seed=np.asarray(seed, dtype=np.float64),
                        symmetric_x=np.asarray(symmetric_x, dtype=np.float64),
                        direction=np.asarray(direction, dtype=np.float64),
                        x=np.asarray(branch_x, dtype=np.float64),
                        critical_x=x_critical, critical_control=critical_control,
                        control=launch_control, eigenvalues=values,
                        reduced_modes=vectors, parities=parities, grad_max=residual,
                        shear=branch["shear"], complete=np.array(bool(valid)),
                        state=np.array("accepted_branch_start" if valid else "rejected_launch"))
    attempt.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    if not valid:
        raise RuntimeError(f"saved-pitch launch is not a stable positive-shear equilibrium: {branch}")
    np.savez_compressed(branch_start, x=branch_x, un=launch_control, eigenvalues=values)
    print("RESUMED_BRANCH_START " + json.dumps(report, indent=2), flush=True)
    return report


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
    parser.add_argument("--bisections", type=int, default=12)
    parser.add_argument("--launch-offset", type=float, default=0.05)
    parser.add_argument("--launch-amplitude", type=float, default=0.05)
    parser.add_argument("--stop", type=float, default=6.0)
    parser.add_argument("--back-tolerance", type=float, default=1e-4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume-launch", action="store_true",
                      help="retry a fixed-control Newton launch from the preserved pitch without bisections")
    mode.add_argument("--initialize-backward", action="store_true",
                      help="take one accepted backward step to bootstrap the validated recovery checkpoint")
    mode.add_argument("--resume-backward", action="store_true",
                      help="resume the preserved backward checkpoint without redoing the pitch or shear launch")
    mode.add_argument("--resume-forward", action="store_true",
                      help="resume the preserved interrupted forward checkpoint without redoing pitch/backward work")
    mode.add_argument("--paper-convention", action="store_true",
                      help="compare the fixed model using the rig's per-point/single-bar definitions")
    mode.add_argument("--verify-branch", action="store_true",
                      help="refine the force peak and evaluate separate smallest-algebraic stability checks")
    mode.add_argument("--map-coarse-branch", action="store_true",
                      help="construct only a non-equilibrium warm start from a verified coarse sheared state")
    parser.add_argument("--complete-branch", action="store_true",
                        help="with --verify-branch, use the first-zero-stopped ..._branched.npz rather than a resumed ..._branched_seg1.npz")
    parser.add_argument("--launch-report-tag",
                        help="distinct non-overwriting report suffix, required with --resume-launch")
    parser.add_argument("--launch-seed-path",
                        help="validated mapped NPZ warm start; used with --resume-launch")
    parser.add_argument("--coarse-branch", help="verified coarse branch NPZ used for a mapped warm start")
    parser.add_argument("--coarse-tag", help="preload/source tag that identifies the coarse geometry")
    parser.add_argument("--coarse-local-size", type=float,
                        help="coarse element size, with an independent source-report match")
    parser.add_argument("--coarse-transfer", choices=("nearest", "p2"), default="nearest",
                        help="explicit displacement transfer method; P2 is not an interpolated equilibrium path")
    parser.add_argument("--max-seconds", type=float, default=1500.0,
                        help="clean continuation stop for a resumed-forward or resumed-backward segment")
    args = parser.parse_args()
    if args.complete_branch and not args.verify_branch:
        raise ValueError("--complete-branch requires --verify-branch")
    if args.launch_report_tag is not None and not args.resume_launch:
        raise ValueError("--launch-report-tag requires --resume-launch")
    if args.launch_seed_path is not None and not args.resume_launch:
        raise ValueError("--launch-seed-path requires --resume-launch")
    coarse_options = (args.coarse_branch, args.coarse_tag, args.coarse_local_size)
    if args.coarse_transfer != "nearest" and not args.map_coarse_branch:
        raise ValueError("--coarse-transfer requires --map-coarse-branch")
    if any(option is not None for option in coarse_options) and not args.map_coarse_branch:
        raise ValueError("coarse-source options require --map-coarse-branch")
    if args.map_coarse_branch and any(option is None for option in coarse_options):
        raise ValueError("--map-coarse-branch requires --coarse-branch, --coarse-tag, and --coarse-local-size")
    if args.map_coarse_branch:
        if not np.isfinite(args.coarse_local_size) or args.coarse_local_size <= 0:
            raise ValueError("coarse local size must be finite and positive")
        map_coarse_seed(args)
        return
    if args.resume_launch:
        resume_launch(args)
        return
    if args.initialize_backward:
        initialize_backward(args)
        return
    if args.resume_backward:
        resume_backward(args)
        return
    if args.resume_forward:
        resume_forward(args)
        return
    if args.paper_convention:
        report_conventions(args)
        return
    if args.verify_branch:
        finalize_branch(args)
        return
    if not np.isfinite(args.max_seconds) or args.max_seconds < 0:
        raise ValueError("--max-seconds must be finite and nonnegative")

    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    pre = np.load(preloaded_path(args, HERE / "results"))
    system = model.actuated(pre["x"], args.ua)
    stem = f"actuated_{args.tag}_ua{args.ua:g}"
    path = np.load(ordinary_path(args, HERE / "results"))
    scan = np.load(HERE / "results" / f"{stem}_stability.npz")
    ev = scan["eigenvalues"][:, 0]
    crossing = next(i for i in range(len(ev) - 1) if ev[i] >= 0 and ev[i + 1] < 0)
    ilo, ihi = int(scan["indices"][crossing]), int(scan["indices"][crossing + 1])
    lo, hi = float(path["control"][ilo]), float(path["control"][ihi])
    xlo, xhi = path["x"][ilo], path["x"][ihi]
    cache, history = {}, []

    def state(un):
        f = (un - lo) / (hi - lo)
        guess = (1 - f) * xlo + f * xhi
        x, solve = stationary(system, guess, un, gtol=2e-9)
        values, vectors, parities = lowest_modes(system, x, un)
        if not solve["converged"]:
            raise RuntimeError(f"conditional Newton failed at un={un}: {solve}")
        if abs(parities[0] + 1.0) > 1e-5:
            raise RuntimeError(f"first negative mode is not verified antisymmetric: {parities}")
        cache[float(un)] = (x, values, vectors, parities)
        history.append(dict(un=float(un), eigenvalue=float(values[0]), grad_max=solve["grad_max"],
                            eigenvalues=values.tolist(), parities=parities))
        print(f"un={un:.12g} lambda0={values[0]:.10g} grad={solve['grad_max']:.3g}", flush=True)
        return values[0]

    flo, fhi = state(lo), state(hi)
    if flo * fhi >= 0:
        raise RuntimeError(f"no eigenvalue sign bracket: {flo}, {fhi}")
    for _ in range(args.bisections):
        mid = 0.5 * (lo + hi)
        fm = state(mid)
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    critical_un = 0.5 * (lo + hi)
    state(critical_un)
    critical_x, critical_values, critical_modes, critical_parities = cache[float(critical_un)]
    if abs(min(critical_values, key=abs)) > 1e-6 or abs(critical_parities[0] + 1.0) > 1e-5:
        raise RuntimeError(f"failed pitch refinement: eigenvalues={critical_values}, parities={critical_parities}")
    critical = HERE / "results" / f"embedded_bifurcation_{args.tag}_ua{args.ua:g}.npz"
    np.savez_compressed(critical, x=critical_x, un=critical_un, parities=critical_parities,
                        eigenvalues=critical_values, reduced_modes=critical_modes)
    critical.with_suffix(".json").write_text(json.dumps(dict(
        ua=args.ua, un=critical_un, element=model.element, local_size_mm=args.local_size,
        seed_amplitude_mm=args.amplitude, units="mm, N, MPa, N mm", commands=sys.argv,
        eigenvalues_N_per_mm=critical_values.tolist(), parities=critical_parities,
        force_N=system.reaction(critical_x, critical_un), grad_max_N=system.grad_max(critical_x, critical_un),
        evaluations=history), indent=2) + "\n")

    launch_un = critical_un + args.launch_offset
    symmetric_x, _, _ = cache.get(float(launch_un), (None, None, None))
    if symmetric_x is None:
        # Do not extrapolate using the final, very small eigenvalue-bisection
        # interval. Interpolate the original path around the launch control.
        intervals = np.flatnonzero((path["control"][:-1] - launch_un) *
                                   (path["control"][1:] - launch_un) <= 0)
        if not len(intervals):
            raise RuntimeError(f"original path does not bracket launch un={launch_un}")
        k = int(intervals[0])
        f = float((launch_un - path["control"][k]) /
                  (path["control"][k + 1] - path["control"][k]))
        x_guess = (1 - f) * path["x"][k] + f * path["x"][k + 1]
        symmetric_x, solve = stationary(system, x_guess, launch_un)
        if not solve["converged"]:
            raise RuntimeError(f"launch fundamental failed: {solve}")
    direction = critical_modes[:, 0].copy()
    base_coordinates = system.coordinates(critical_x, critical_un)
    variation = system.coordinates(critical_x + direction, critical_un) - base_coordinates
    direction /= np.max(np.linalg.norm(variation, axis=1))
    if system.shear(symmetric_x + 1e-5 * direction, launch_un) < system.shear(symmetric_x, launch_un):
        direction = -direction
    branch_x, branch_solve = equilibrium_at(system, symmetric_x + args.launch_amplitude * direction, launch_un)
    branch_values, branch_vectors, branch_parities = lowest_modes(system, branch_x, launch_un)
    branch_shear = system.shear(branch_x, launch_un)
    branch = dict(un=launch_un, shear=branch_shear, energy=system.energy_of(branch_x, launch_un),
                  eig0=float(branch_values[0]), eigenvalues=branch_values.tolist(),
                  parities=branch_parities, grad_max=branch_solve["newton"]["grad_max"],
                  solve=branch_solve)
    print("branch start " + json.dumps(branch), flush=True)
    if branch_shear <= 1e-4 or branch_values[0] < -1e-8:
        raise RuntimeError(f"launch did not find stable positive-shear state: {branch}")
    np.savez_compressed(HERE / "results" / f"embedded_branch_start_{args.tag}_ua{args.ua:g}.npz",
                        x=branch_x, un=launch_un, eigenvalues=branch_values)

    common = dict(kind="actuated", direction=1.0, ds=0.02, ds_max=0.06, max_steps=1200, tol=2e-8)
    back_stop = critical_un + args.back_tolerance
    back, back_summary = continue_curve(system, branch_x, launch_un, stop_control=back_stop,
                                        output=HERE / "results" / f"embedded_back_{args.tag}_ua{args.ua:g}.npz",
                                        **{**common, "direction": -1.0, "ds": 0.01, "ds_max": 0.03,
                                           "max_steps": 50})
    if np.min(back["control"]) > back_stop:
        raise RuntimeError(f"backward branch did not reach {back_stop}: min un={np.min(back['control'])}")
    zero_refinement = None
    forward, forward_summary = continue_curve(system, branch_x, launch_un, stop_control=args.stop,
                                              output=HERE / "results" / f"embedded_forward_{args.tag}_ua{args.ua:g}.npz",
                                              stop_at_reaction_zero=True, **common)
    if forward_summary["force_zero_reached"]:
        zero_refinement = _refine_descending_zero(system, forward)
        print("ZERO_REFINEMENT " + json.dumps(zero_refinement), flush=True)

    prefix_count = int(np.searchsorted(path["control"], critical_un, side="right"))
    prefix = {key: path[key][:prefix_count] for key in ("x", "control", "energy", "grad_max", "shear", "reaction")}
    critical_arrays = _state_arrays(system, critical_x, critical_un)
    back_reversed = {key: value[::-1] for key, value in back.items() if key in prefix}
    forward_tail = {key: value[1:] for key, value in forward.items() if key in prefix}
    arrays = _joined([prefix, critical_arrays, back_reversed, forward_tail])
    output = HERE / "results" / f"{stem}_branched.npz"
    np.savez_compressed(output, **arrays)
    metrics = curve_metrics(arrays)
    report = dict(ua=args.ua, tag=args.tag, element=model.element, local_size_mm=args.local_size,
                  seed_amplitude_mm=args.amplitude, top_mode=model.top_mode, commands=sys.argv,
                  critical=dict(un=critical_un, eigenvalues=critical_values.tolist(),
                                                          parities=critical_parities,
                                                          max_grad=system.grad_max(critical_x, critical_un),
                                                          force=system.reaction(critical_x, critical_un),
                                                          shear=system.shear(critical_x, critical_un),
                                                          evaluations=history),
                  branch_start=branch,
                  back={k: v for k, v in back_summary.items() if k not in ("controls", "newton_iterations")},
                   forward={k: v for k, v in forward_summary.items() if k not in ("controls", "newton_iterations")},
                   zero_refinement=zero_refinement,
                   curve=metrics, stitch_counts=[len(prefix["control"]), 1, len(back["control"]), len(forward_tail["control"])])

    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("critical", "back", "forward")}, indent=2))


if __name__ == "__main__":
    main()
