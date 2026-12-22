"""Unforced local descents and transition-state searches for a saved lattice branch.

The actuation's relative Y control is released as one additional unknown. The
pair's mean Y coordinate, top X motion and all other internal DOF remain free.
No actuation force is added to the released energy or its minimization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse.linalg as spla
from jax.experimental import io_callback

from prepare_case import selected_model
from reconfig.jax import minimize
from branch_switch import _minimum_jacobian
from released import released_census

HERE = Path(__file__).resolve().parent


class CountedEnergy:
    """Count actual primal value/gradient evaluations without changing derivatives."""

    def __init__(self, energy):
        self.energy = energy
        self.evaluations = 0
        self._custom = jax.custom_jvp(self.evaluate)
        self._custom.defjvp(self._jvp)

    def evaluate(self, q):
        value = self.energy(q)
        return self.count(q, value)

    def count(self, q, value):
        value = jnp.asarray(value)
        return io_callback(self._record, jax.ShapeDtypeStruct(value.shape, value.dtype), q, value)

    def _record(self, q, value):
        q = np.asarray(q)
        self.evaluations += int(np.prod(q.shape[:-1])) if q.ndim > 1 else 1
        return value

    def _jvp(self, primals, tangents):
        q, = primals
        dq, = tangents
        value, gradient = jax.value_and_grad(self.energy)(q)
        return self.count(q, value), jnp.dot(gradient, dq)

    def __call__(self, q):
        return self._custom(q)


def unforced_energy(system):
    """Release only the separation control; its conjugate force is exactly dE/dun."""
    return lambda q: system.energy(q[:-1], q[-1])


def relax_unforced(energy: CountedEnergy, start, *, gtol=1e-9, max_iter=400, max_step=0.02):
    """Run one bounded optimizer segment, retaining its raw terminal status and costs."""
    start = np.asarray(start, dtype=np.float64)
    if start.ndim != 1 or not np.all(np.isfinite(start)):
        raise ValueError("unforced minimization needs a finite one-dimensional start")
    before = energy.evaluations
    result = minimize(energy, start, gtol=gtol, max_step=max_step, max_iter=max_iter)
    end = np.asarray(result.x, dtype=np.float64)
    gradient = np.asarray(jax.grad(energy.energy)(end), dtype=np.float64)
    maximum_gradient = float(np.max(np.abs(gradient)))
    summary = dict(
        gtol_N=gtol, maximum_iterations=max_iter, maximum_step=float(max_step),
        iterations=int(result.iterations), convergence_status=int(result.status),
        converged=bool(result.converged), message=result.message,
        algorithm_energy_gradient_evaluations=energy.evaluations - before,
        energy_Nmm=finite_or_none(result.energy),
        maximum_full_unforced_gradient_N=maximum_gradient if np.isfinite(maximum_gradient) else None,
        start_q_sha256=hashlib.sha256(start.tobytes()).hexdigest(),
        endpoint_q_sha256=hashlib.sha256(end.tobytes()).hexdigest(),
    )
    return start, end, summary


def minimize_side(energy: CountedEnergy, saddle, mode, sign, *, kick_norm=0.05,
                  gtol=1e-9, max_iter=400, max_step=0.02):
    """Downhill relax one kick from a saddle, retaining genuine minimizer status."""
    saddle = np.asarray(saddle, dtype=np.float64)
    mode = np.asarray(mode, dtype=np.float64)
    if saddle.ndim != 1 or mode.shape != saddle.shape or not np.all(np.isfinite(saddle)):
        raise ValueError("minimum-mode descent needs matching finite one-dimensional states")
    norm = np.linalg.norm(mode)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("saddle mode must be finite and nonzero")
    if not 0 < kick_norm or not np.isfinite(kick_norm):
        raise ValueError("modal kick must be finite and positive")
    start = saddle + float(sign) * kick_norm * mode / norm
    start, end, summary = relax_unforced(
        energy, start, gtol=gtol, max_iter=max_iter, max_step=max_step)
    summary.update(
        sign=int(sign), kick_norm=float(kick_norm),
        distance_from_saddle=float(np.linalg.norm(end - saddle)),
        start_norm_change=float(np.linalg.norm(start - saddle)),
    )
    return start, end, summary


def merge_minimization_report(previous, current):
    """Accumulate actual costs without turning an old status into a new convergence claim."""
    merged = dict(previous)
    old_iterations = int(previous["iterations"])
    old_evaluations = int(previous["algorithm_energy_gradient_evaluations"])
    history = list(previous.get("resume_history", []))
    history.append(dict(
        input_endpoint_q_sha256=previous["endpoint_q_sha256"],
        previous_maximum_full_unforced_gradient_N=previous.get("maximum_full_unforced_gradient_N"),
        previous_iterations=old_iterations,
        previous_energy_gradient_evaluations=old_evaluations,
        fresh_optimizer_history=True,
        new_iterations=int(current["iterations"]),
        new_energy_gradient_evaluations=int(current["algorithm_energy_gradient_evaluations"]),
        converged=bool(current["converged"]), message=current["message"],
    ))
    for key in ("gtol_N", "maximum_iterations", "maximum_step", "convergence_status",
                "converged", "message", "energy_Nmm", "maximum_full_unforced_gradient_N",
                "distance_from_saddle", "endpoint_q_sha256"):
        merged[key] = current[key]
    merged["iterations"] = old_iterations + int(current["iterations"])
    merged["algorithm_energy_gradient_evaluations"] = (
        old_evaluations + int(current["algorithm_energy_gradient_evaluations"]))
    merged["wall_seconds"] = float(previous["wall_seconds"]) + float(current["wall_seconds"])
    merged["last_minimization"] = dict(current)
    merged["resume_history"] = history
    return merged


def refine_stationary(system, start, geometry, *, gtol=1e-9, max_steps=12,
                      max_step=0.05, max_line_search=24, checkpoint=None):
    """Find a nearby stationary point, without requiring a preselected index.

    The trial merit is the squared full released-gradient norm. Only finite
    trial states with positive caller-supplied geometry may replace the last
    accepted state. Every callback state is exact and freshly evaluated.
    """
    start = np.asarray(start, dtype=np.float64)
    if start.shape != (system.n_free + 1,) or not np.all(np.isfinite(start)):
        raise ValueError("stationary search needs a finite full released state")
    if not (0 < gtol and 0 < max_step and max_steps > 0 and max_line_search > 0):
        raise ValueError("Newton tolerances, step and iteration bounds must be positive")
    calls = 0
    hessian_assemblies = 0
    factorizations = 0
    traces = []

    def residual(q):
        nonlocal calls
        calls += 1
        x, un = q[:-1], float(q[-1])
        return np.concatenate([np.asarray(system._G(x, un), dtype=np.float64),
                               [float(system._F(x, un))]])

    def checkpoint_state(q, g):
        if checkpoint is not None and np.all(np.isfinite(g)):
            checkpoint(np.array(q, copy=True), float(np.max(np.abs(g))), calls)

    def finish(q, g, status):
        fresh = residual(q)
        maximum = float(np.max(np.abs(fresh)))
        jacobian = float(geometry(q))
        energy = finite_or_none(system.energy_of(q[:-1], q[-1]))
        converged = bool(status == "converged" and maximum <= gtol
                         and np.isfinite(jacobian) and jacobian > 0 and energy is not None)
        report = dict(
            status=status, converged=converged, gtol_N=float(gtol),
            maximum_step=float(max_step), maximum_steps=int(max_steps),
            maximum_line_search_trials=int(max_line_search),
            accepted_newton_steps=sum(row["accepted"] for row in traces),
            hessian_assemblies=hessian_assemblies, hessian_factorization_attempts=factorizations,
            full_gradient_evaluations=calls, energy_Nmm=energy,
            maximum_full_unforced_gradient_N=maximum if np.isfinite(maximum) else None,
            full_gradient_l2_norm_N=float(np.linalg.norm(fresh)) if np.all(np.isfinite(fresh)) else None,
            minimum_quadrature_J=jacobian if np.isfinite(jacobian) else None,
            endpoint_q_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
            trace=traces, released=None, qualified_local_minimum=False,
        )
        if converged:
            # This is a fresh whole-space invariant, not an assigned minimum type.
            try:
                report["released"] = released_census(system, q[:-1], q[-1])
            except RuntimeError as error:
                report["census_error"] = str(error)
            if report["released"] is not None:
                report["qualified_local_minimum"] = bool(
                    report["released"]["classification_resolved"]
                    and report["released"]["whole_negative_index_at_zero_shift"] == 0)
        return np.array(q, copy=True), report

    q = np.array(start, copy=True)
    g = residual(q)
    if not np.all(np.isfinite(g)):
        return finish(q, g, "nonfinite_initial_gradient")
    if not np.isfinite(geometry(q)) or geometry(q) <= 0:
        return finish(q, g, "invalid_initial_geometry")
    checkpoint_state(q, g)
    status = "max_steps"
    for iteration in range(max_steps):
        maximum = float(np.max(np.abs(g)))
        if maximum <= gtol:
            status = "converged"
            break
        norm = float(np.linalg.norm(g))
        record = dict(iteration=iteration, maximum_gradient_before_N=maximum,
                      gradient_l2_before_N=norm,
                      start_q_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
                      accepted=False, trials=[])
        x, un = q[:-1], float(q[-1])
        K = system.released_hessian(x, un).tocsc()
        hessian_assemblies += 1
        if not np.all(np.isfinite(K.data)):
            traces.append(record)
            return finish(q, g, "nonfinite_hessian")
        factorizations += 1
        try:
            lu = spla.splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                           options=dict(SymmetricMode=True))
            direction = -np.asarray(lu.solve(g), dtype=np.float64)
        except RuntimeError as error:
            record["factorization_error"] = str(error)
            traces.append(record)
            return finish(q, g, "singular_hessian")
        length = float(np.linalg.norm(direction))
        linear_residual = float(np.max(np.abs(K @ direction + g)))
        record["linear_residual_inf_N"] = finite_or_none(linear_residual)
        record["newton_direction_norm_mm"] = finite_or_none(length)

        if (not np.all(np.isfinite(direction)) or not np.isfinite(length) or length == 0
                or linear_residual > 1e-7 * max(1.0, np.max(np.abs(g)))):
            traces.append(record)
            return finish(q, g, "invalid_newton_direction")
        alpha = min(1.0, max_step / length)
        accepted = False
        for line_index in range(max_line_search):
            if alpha == 0.0:
                break
            trial_q = q + alpha * direction
            trial_g = residual(trial_q)
            finite = np.all(np.isfinite(trial_q)) and np.all(np.isfinite(trial_g))
            trial_maximum = float(np.max(np.abs(trial_g))) if finite else None
            trial_norm = float(np.linalg.norm(trial_g)) if finite else None
            trial_jacobian = float(geometry(trial_q)) if finite else None
            meets_merit = bool(finite and np.isfinite(trial_jacobian) and trial_jacobian > 0
                               and trial_norm ** 2 <= (1.0 - 1e-4 * alpha) * norm ** 2)
            record["trials"].append(dict(
                line_index=line_index, alpha=alpha, maximum_gradient_N=trial_maximum,
                gradient_l2_norm_N=trial_norm, minimum_quadrature_J=trial_jacobian,
                accepted=meets_merit))
            if meets_merit:
                q, g = trial_q, trial_g
                record.update(accepted=True, selected_alpha=alpha,
                              endpoint_q_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
                              maximum_gradient_after_N=trial_maximum,
                              gradient_l2_after_N=trial_norm)
                accepted = True
                break
            alpha *= 0.5
        record["accepted"] = accepted
        traces.append(record)
        if not accepted:
            status = "line_search_failed"
            break
        checkpoint_state(q, g)
        if float(np.max(np.abs(g))) <= gtol:
            status = "converged"
            break
    return finish(q, g, status)


def finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


def load_resumptions(resume, base, q0, source, physical):
    """Validate an exact prior endpoint chain; never treat an old status as convergence."""
    if resume is None:
        return None, {}
    resume = resume if resume.is_absolute() else base / resume
    if resume.suffix != ".npz":
        raise ValueError("--resume must name an existing unforced-descent NPZ")
    metadata = resume.with_suffix(".json")
    if not resume.is_file() or not metadata.is_file():
        raise FileNotFoundError("a resumption needs both its prior NPZ and JSON")
    prior_report = json.loads(metadata.read_text())
    q_sha = hashlib.sha256(q0.tobytes()).hexdigest()
    if (prior_report["source"] != source.name
            or prior_report["saddle"]["source_q_sha256"] != q_sha):
        raise ValueError("resumed data must belong to the exact selected saddle")
    for key, expected in physical.items():
        if key in ("gtol_N", "maximum_step", "kick_norm"):
            continue
        if key not in prior_report or prior_report[key] != expected:
            raise ValueError(f"resume requires unchanged physical input {key}")
    accepted = {}
    with np.load(resume, allow_pickle=False) as prior:
        if not np.array_equal(np.asarray(prior["source_q"]), q0):
            raise ValueError("resume source coordinates differ from the verified branch source")
        for label in ("negative_mode", "positive_mode"):
            old_report = prior_report["cases"][label]
            for parameter in ("gtol_N", "maximum_step", "kick_norm"):
                if old_report[parameter] != physical[parameter]:
                    raise ValueError(f"resume requires unchanged {parameter}")
            start = np.array(prior[f"{label}_start"], dtype=np.float64, copy=True)
            endpoint = np.array(prior[f"{label}_endpoint"], dtype=np.float64, copy=True)
            if (start.shape != q0.shape or endpoint.shape != q0.shape
                    or not np.all(np.isfinite(start)) or not np.all(np.isfinite(endpoint))):
                raise ValueError(f"invalid saved {label} resumption state")
            if old_report["endpoint_q_sha256"] != hashlib.sha256(endpoint.tobytes()).hexdigest():
                raise ValueError(f"saved {label} endpoint does not match its report")
            accepted[label] = dict(start=start, endpoint=endpoint, report=old_report)
    provenance = dict(input=resume.name,
                      input_sha256=hashlib.sha256(resume.read_bytes()).hexdigest(),
                      fresh_optimizer_history_each_segment=True)
    return provenance, accepted


def run_stationary_search(args, model, system, base, source):
    """Refine both saved capped endpoints with a separately budgeted Newton search."""
    output = base / (args.output_tag or f"stationary_refine_{args.tag}_ua{args.ua:g}")
    checkpoints = {label: base / f"{output.name}_{label}_checkpoint.npz"
                   for label in ("negative_mode", "positive_mode")}
    if any(path.exists() for path in
           [output.with_suffix(".npz"), output.with_suffix(".json"), *checkpoints.values()]):
        raise FileExistsError("preserving an existing stationary-search artifact; choose a new --output-tag")
    refine_input = args.refine_input if args.refine_input.is_absolute() else base / args.refine_input
    if refine_input.suffix != ".npz" or not refine_input.is_file() \
            or not refine_input.with_suffix(".json").is_file():
        raise FileNotFoundError("--refine-input needs an existing NPZ/JSON pair")
    prior_report = json.loads(refine_input.with_suffix(".json").read_text())
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if prior_report["source"] != source.name or prior_report["source_sha256"] != source_sha:
        raise ValueError("stationary-search input is not linked to the selected verified branch")
    physical = dict(ua_mm=args.ua, tag=args.tag, local_size_mm=args.local_size,
                    element=model.element, seed_amplitude_mm=args.amplitude,
                    top_mode=model.top_mode)
    for key, expected in physical.items():
        if key not in prior_report or prior_report[key] != expected:
            raise ValueError(f"stationary search requires unchanged physical input {key}")
    with np.load(source, allow_pickle=False) as curve, \
            np.load(refine_input, allow_pickle=False) as prior:
        source_q = np.concatenate([np.asarray(curve["x"][-1], dtype=np.float64),
                                   [float(curve["control"][-1])]])
        if not np.array_equal(np.asarray(prior["source_q"]), source_q):
            raise ValueError("stationary-search input source differs from the verified branch")
        starts = {}
        for label in ("negative_mode", "positive_mode"):
            old_case = prior_report["cases"][label]
            q = np.array(prior[f"{label}_endpoint"], dtype=np.float64, copy=True)
            if q.shape != source_q.shape or not np.all(np.isfinite(q)):
                raise ValueError(f"invalid {label} stationary-search input")
            if old_case["endpoint_q_sha256"] != hashlib.sha256(q.tobytes()).hexdigest():
                raise ValueError(f"saved {label} input does not match its report")
            starts[label] = q
    outputs = dict(source_q=source_q)
    cases = {}
    result = None
    for label in ("negative_mode", "positive_mode"):
        q0 = starts[label]
        checkpoint_calls = 0

        def checkpoint(q, maximum_gradient, calls):
            nonlocal checkpoint_calls
            checkpoint_calls += 1
            np.savez_compressed(checkpoints[label], q=q,
                                maximum_full_unforced_gradient_N=maximum_gradient,
                                gradient_evaluations_at_checkpoint=calls,
                                callback_state_index=checkpoint_calls - 1,
                                original_endpoint_q=q0, source_q=source_q)
            print("NEWTON_CHECKPOINT " + label + " " + json.dumps(dict(
                callback_state_index=checkpoint_calls - 1,
                maximum_full_unforced_gradient_N=maximum_gradient,
                full_gradient_evaluations=calls,
                endpoint_q_sha256=hashlib.sha256(q.tobytes()).hexdigest())), flush=True)

        q, report = refine_stationary(
            system, q0,
            lambda point: _minimum_jacobian(model, system, point[:-1], float(point[-1])),
            gtol=args.gtol, max_steps=args.newton_max_steps,
            max_step=args.newton_max_step, checkpoint=checkpoint)
        before = prior_report["cases"][label]
        report["input_file"] = refine_input.name
        report["input_q_sha256"] = hashlib.sha256(q0.tobytes()).hexdigest()
        report["input_summary"] = {key: before.get(key) for key in (
            "iterations", "algorithm_energy_gradient_evaluations", "converged", "message",
            "maximum_full_unforced_gradient_N", "endpoint_q_sha256")}
        outputs[f"{label}_start"] = q0
        outputs[f"{label}_endpoint"] = q
        cases[label] = report
        print("STATIONARY_SEARCH " + label + " " + json.dumps({
            key: report[key] for key in ("status", "converged", "accepted_newton_steps",
                                         "hessian_assemblies", "full_gradient_evaluations",
                                         "maximum_full_unforced_gradient_N", "energy_Nmm",
                                         "minimum_quadrature_J", "qualified_local_minimum")}), flush=True)
        distance = None
        result = dict(
            commands=sys.argv, ua_mm=args.ua, tag=args.tag,
            source=source.name, source_sha256=source_sha,
            refinement_input=refine_input.name,
            refinement_input_sha256=hashlib.sha256(refine_input.read_bytes()).hexdigest(),
            element=model.element, local_size_mm=args.local_size,
            seed_amplitude_mm=args.amplitude, top_mode=model.top_mode,
            units="mm, N, N mm, N/mm", n_free_internal=system.n_free,
            n_free_released=system.n_free + 1, cases=cases,
            complete_all_cases=len(cases) == 2,
            qualified_pair=False,
            scope="Bounded any-index Newton searches from the exact capped L-BFGS endpoints of unchanged unforced E(x,un); not an MEP certificate.",
            cost="Per-case actual full-gradient calls (initial, line-search trials, final), Newton Hessian assemblies/factorization attempts, then separate release-census Hessian/eigen diagnostics; previous L-BFGS costs are input history, not Newton costs.",
        )
        if len(cases) == 2:
            distance = float(np.linalg.norm(outputs["negative_mode_endpoint"]
                                            - outputs["positive_mode_endpoint"]))
            result["endpoint_distance_q_norm_mm"] = distance
            result["minimum_coordinate_match_tolerance_q_norm_mm"] = 1e-6
            result["qualified_pair"] = bool(
                all(case["qualified_local_minimum"] for case in cases.values())
                and distance > result["minimum_coordinate_match_tolerance_q_norm_mm"])
        np.savez_compressed(output.with_suffix(".npz"), **outputs)
        output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(output=output.name, qualified_pair=result["qualified_pair"],
                         complete_all_cases=result["complete_all_cases"],
                         cases={label: {key: case[key] for key in (
                             "status", "converged", "qualified_local_minimum")}
                                for label, case in cases.items()}), indent=2), flush=True)
    return result


def run_descent(args):
    """Independently verify a true index-one saddle and descend both of its sides."""
    base = HERE / "results"
    output = base / (args.output_tag or f"unforced_descent_{args.tag}_ua{args.ua:g}")
    if any(output.with_suffix(suffix).exists() for suffix in (".npz", ".json")):
        raise FileExistsError("preserving an existing unforced descent artifact; choose a new --output-tag")
    source = args.source if args.source.is_absolute() else base / args.source
    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    with np.load(base / f"preloaded_{args.preload_tag or args.tag}_ua{args.ua:g}.npz") as pre:
        system = model.actuated(pre["x"], args.ua)
    if args.refine_input is not None:
        return run_stationary_search(args, model, system, base, source)
    with np.load(source) as branch:
        x0 = np.asarray(branch["x"][-1], dtype=np.float64)
        un0 = float(branch["control"][-1])
    if x0.shape != (system.n_free,) or not np.all(np.isfinite(x0)):
        raise ValueError("source endpoint does not match the selected reduced system")
    q0 = np.concatenate([x0, [un0]])
    source_census = released_census(system, x0, un0)
    if (not source_census["classification_resolved"]
            or source_census["whole_negative_index_at_zero_shift"] != 1):
        raise ValueError("descent initialization requires a resolved index-one released saddle")
    K = system.released_hessian(x0, un0).tocsc()
    eigenvalues, modes = spla.eigsh(K, k=1, which="SA", tol=1e-10, ncv=40)
    mode = np.asarray(modes[:, 0], dtype=np.float64)
    eigenvalue = float(eigenvalues[0])
    if not eigenvalue < 0:
        raise RuntimeError("lowest algebraic source eigenvalue is not a downhill direction")
    energy = CountedEnergy(unforced_energy(system))
    physical = dict(
        ua_mm=args.ua, tag=args.tag, element=model.element,
        local_size_mm=args.local_size, seed_amplitude_mm=args.amplitude,
        top_mode=model.top_mode, gtol_N=args.gtol,
        maximum_step=float(args.max_step), kick_norm=float(args.kick_norm),
    )
    resume_provenance, resumptions = load_resumptions(
        args.resume, base, q0, source, physical)
    saddle = dict(
        energy_Nmm=system.energy_of(x0, un0),
        separation_control_mm=un0, shear_mm=system.shear(x0, un0),
        source_q_sha256=hashlib.sha256(q0.tobytes()).hexdigest(),
        released=source_census, negative_mode_eigenvalue_N_per_mm=eigenvalue,
        eigenvector_norm=float(np.linalg.norm(mode)),
        eigen_residual_inf_norm=float(np.max(np.abs(K @ mode - eigenvalue * mode))),
    )
    outputs = dict(source_q=q0, negative_mode=mode)
    cases = {}
    for label, sign in (("negative_mode", -1), ("positive_mode", 1)):
        start_time = time.perf_counter()
        if resumptions:
            previous = resumptions[label]
            start = previous["start"]
            resume_start, end, report = relax_unforced(
                energy, previous["endpoint"], gtol=args.gtol,
                max_iter=args.max_iter, max_step=args.max_step)
            report["distance_from_saddle"] = float(np.linalg.norm(end - q0))
            outputs[f"{label}_resume_start"] = resume_start
        else:
            start, end, report = minimize_side(
                energy, q0, mode, sign, kick_norm=args.kick_norm, gtol=args.gtol,
                max_iter=args.max_iter, max_step=args.max_step)
        x, un = end[:-1], float(end[-1])
        finite = np.all(np.isfinite(end)) and np.all(np.isfinite(system._G(x, un)))
        report["wall_seconds"] = time.perf_counter() - start_time
        if resumptions:
            report = merge_minimization_report(previous["report"], report)
        report["endpoint_separation_mm"] = un if np.isfinite(un) else None
        report["endpoint_shear_mm"] = finite_or_none(system.shear(x, un)) if finite else None
        report["minimum_quadrature_J"] = None
        report["released"] = None
        report["qualified_local_minimum"] = False
        if finite:
            from branch_switch import _minimum_jacobian
            jacobian = _minimum_jacobian(model, system, x, un)
            report["minimum_quadrature_J"] = jacobian if np.isfinite(jacobian) else None
            if report["maximum_full_unforced_gradient_N"] is not None and \
                    report["maximum_full_unforced_gradient_N"] <= 2e-8 and jacobian > 0:
                census = released_census(system, x, un)
                report["released"] = census
                report["qualified_local_minimum"] = bool(
                    report["converged"] and census["classification_resolved"]
                    and census["whole_negative_index_at_zero_shift"] == 0)
        outputs[f"{label}_start"] = start
        outputs[f"{label}_endpoint"] = end
        cases[label] = report
        print(f"UNFORCED_DESCENT {label} " + json.dumps(report), flush=True)
    report = dict(
        commands=sys.argv, ua_mm=args.ua, tag=args.tag, source=source.name,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        resume=resume_provenance,
        element=model.element, local_size_mm=args.local_size, seed_amplitude_mm=args.amplitude,
        top_mode=model.top_mode, units="mm, N, N mm, N/mm",
        convention="unforced E(x,un); lower load Y is algebraically eliminated while pair-mean Y and all other internal DOFs remain free",
        saddle=saddle, cases=cases,
        qualified_pair=all(case["qualified_local_minimum"] for case in cases.values()),
        scope="Two local descents from a verified index-one actuation-route saddle; not a global-minimum census or a MEP certificate.",
        cost="Counted primal value-gradient evaluations inside each L-BFGS minimization, including line-search trials; source and endpoint Hessian/Sturm diagnostics are separately reported.",
    )
    output = base / (args.output_tag or f"unforced_descent_{args.tag}_ua{args.ua:g}")
    np.savez_compressed(output.with_suffix(".npz"), **outputs)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(output=output.name, qualified_pair=report["qualified_pair"],
                          cases=cases), indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ua", type=float, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--preload-tag")
    parser.add_argument("--output-tag", help="fresh output basename; defaults to unforced_descent_TAG_uaUA")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--resume", type=Path,
                        help="prior descent NPZ; resume both exact saved endpoints without erasing history")
    parser.add_argument("--refine-input", type=Path,
                        help="saved descent NPZ; independently refine both endpoints with bounded Newton")
    parser.add_argument("--newton-max-steps", type=int, default=12)
    parser.add_argument("--newton-max-step", type=float, default=0.05)
    parser.add_argument("--top-mode", default="shared")
    parser.add_argument("--amplitude", type=float, default=-0.3)
    parser.add_argument("--mesh", type=float, default=2.0)
    parser.add_argument("--local-size", type=float, default=0.8)
    parser.add_argument("--element", choices=("T3", "T6"), default="T6")
    parser.add_argument("--kick-norm", type=float, default=0.05)
    parser.add_argument("--gtol", type=float, default=1e-9)
    parser.add_argument("--max-iter", type=int, default=400)
    parser.add_argument("--max-step", type=float, default=0.02)
    args = parser.parse_args()
    if args.max_iter <= 0 or args.max_step <= 0 or args.gtol <= 0:
        raise ValueError("iteration cap, step cap and gradient tolerance must be positive")
    if args.newton_max_steps <= 0 or args.newton_max_step <= 0:
        raise ValueError("Newton step cap and iteration cap must be positive")
    if args.resume is not None and args.refine_input is not None:
        raise ValueError("choose either --resume or --refine-input, not both")
    run_descent(args)


if __name__ == "__main__":
    main()
