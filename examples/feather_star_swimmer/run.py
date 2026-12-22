"""Force and work of the swimmer frame, the recorded stroke, and an isolated arm of two rods. See README.md."""
from argparse import ArgumentParser
from pathlib import Path
from pprint import pprint
from runpy import run_path
import csv
import json
import tomllib

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

from reconfig.checks import compare, difference

from impulse import baseline, four_fin_normal_drag, integrate, movie_summary, span_error, stroke
from landscape import CASES, load_force, projected_analysis, read_panel, stationary, under_probe_load


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def write_matrix(name, labels, columns):
    np.savetxt(RESULTS / (name + ".csv"), np.column_stack(columns), fmt="%.9g",
               delimiter=",", header=",".join(labels), comments="")


def fixture_strokes():
    with open(HERE / "data" / "fixture_movie_s2.csv") as f:
        rows = list(csv.DictReader(f))
    return {case: float(np.median([float(row["stroke_mm"]) for row in rows if row["case"] == case]))
            for case in CASES}


def integrate_panels(case, stroke_mm, grid):
    curve = load_force(case)
    integral = curve.antiderivative()
    unit_work = integral(grid) - integral(0.0)
    u, work = read_panel(case, "energy")
    digitized = PchipInterpolator(u, work)(grid)
    points, extrema, paths = projected_analysis(curve)
    theory = stroke_mm * unit_work
    fit_stroke = float(np.dot(digitized, unit_work) / np.dot(unit_work, unit_work))
    comparison = {
        "s2_stroke_mm": stroke_mm,
        "bc_work_ratio_mm": fit_stroke,
        "rms_unscaled_mJ": float(np.sqrt(np.mean((theory - digitized) ** 2))),
        "rms_own_scale_mJ": float(np.sqrt(np.mean((fit_stroke * unit_work - digitized) ** 2))),
        "rms_normalized_full_scale": float(np.sqrt(np.mean(
            (theory / theory[-1] - digitized / digitized[-1]) ** 2))),
        "endpoint_ours_mJ": float(theory[-1]), "endpoint_figure_mJ": float(digitized[-1]),
        "force_integral_trap_difference_N": float(abs(unit_work[-1] -
                                                       trapezoid(curve(grid), grid))),
        "stationary": points,
        "force_extrema": extrema,
        "releases": [{key: path[key] for key in ("start", "end", "increases")} for path in paths],
    }
    for i, p in enumerate(points):
        p["work_mJ_S2_scale"] = stroke_mm * p["work_N"]
        p["work_mJ_fig2c"] = float(PchipInterpolator(u, work)(p["u"]))
    if len(points) == 3:
        comparison["projected_barriers_mJ"] = [
            (points[1]["work_N"] - points[0]["work_N"]) * stroke_mm,
            (points[1]["work_N"] - points[2]["work_N"]) * stroke_mm,
        ]
    write_matrix(case + "_curve", ["u_bar", "probe_force_N", "work_s2_mJ", "work_fig2c_mJ",
                                  "work_own_fit_mJ"],
                 [grid, curve(grid), theory, digitized, fit_stroke * unit_work])
    for i, path in enumerate(paths):
        write_matrix(case + "_release_" + str(i), ["descent_time", "u_bar", "work_mJ"],
                     [path["t"], path["u"], path["work"] * stroke_mm])

    roots_reference = np.array([p["u"] for p in points])
    stability = []
    for width, stride in [(17, 1), (35, 1), (25, 2), (25, 4)]:
        sparse = load_force(case, width, stride)
        changed = np.array([p["u"] for p in stationary(sparse)])
        stability.append({"smoothing_columns": width, "stride": stride,
                          "roots": changed.tolist(),
                          "max_root_shift": float(np.max(np.abs(roots_reference - changed)))
                          if changed.shape == roots_reference.shape else None})
    comparison["raster_sensitivity"] = stability
    return comparison, unit_work, digitized


def mechanical_reconstruction():
    strokes = fixture_strokes()
    grid = np.linspace(0., 1., 2001)
    outputs = {case: integrate_panels(case, strokes[case], grid) for case in CASES}
    comparisons = {case: outputs[case][0] for case in CASES}
    all_work = np.concatenate([outputs[case][1] for case in CASES])
    all_fig = np.concatenate([outputs[case][2] for case in CASES])
    common = float(np.dot(all_work, all_fig) / np.dot(all_work, all_work))
    for case, (values, work, digitized) in outputs.items():
        values["common_scale_mm"] = common
        values["rms_common_scale_mJ"] = float(np.sqrt(np.mean((common * work - digitized) ** 2)))
    curve = load_force("treated")
    loads = np.linspace(0., 1.0, 501)
    rows = [(force, values["u"], values["potential_N"] * strokes["treated"], values["index"])
            for force in loads for values in under_probe_load(curve, force)]
    write_matrix("treated_probe_load", ["load_N", "u_bar", "potential_mJ", "index"], np.array(rows).T)
    return comparisons


def fluid_comparison():
    all_fps = {}
    for fps in (12, 24, 36):
        all_fps[fps] = {}
        for name, segment in zip(("baseline", "candidate"), stroke(fps)):
            numbers = integrate(segment)
            all_fps[fps][name] = numbers
            if fps == 24:
                write_matrix("drag_" + name, ["time_s", "theta_rad", "rate_rad_s", "upward_force_N_per_Cd"],
                             [segment["t"], segment["theta"], segment["rate"],
                              four_fin_normal_drag(segment["theta"], segment["rate"])])
    time_history, time, tips, angle = baseline()
    from track_movie import SCALE_MM_PER_PIXEL
    tip_displacement = (tips - tips[0]) * SCALE_MM_PER_PIXEL
    write_matrix("jelly_tip_motion", ["time_s", "left_delta_x_mm", "left_delta_z_mm", "right_delta_x_mm",
                                    "right_delta_z_mm", "left_angle_rad", "right_angle_rad"],
                 [time, tip_displacement[:, 0, 0], -tip_displacement[:, 0, 1],
                  tip_displacement[:, 1, 0], -tip_displacement[:, 1, 1], angle[:, 0], angle[:, 1]])
    fig2h_ranges = {}
    for name in ("left", "lateral", "right"):
        points = np.loadtxt(HERE / "data" / ("fig2h_" + name + ".csv"), skiprows=1, delimiter=",")
        # Use tails of the rendered points as apparent center of the outer rows.
        x_lower, z_lower = np.percentile(points, 1, axis=0)
        x_upper, z_upper = np.percentile(points, 99, axis=0)
        fig2h_ranges[name] = [float(x_upper - x_lower), float(z_upper - z_lower)]
    fine = [integrate(s) for s in stroke(24, samples=12801)]
    normal = [all_fps[24][key] for key in ("baseline", "candidate")]
    return {"movie_s3": movie_summary(), "fig2h_ranges_mm": fig2h_ranges,
            "by_fps": all_fps, "relative_span_error": span_error(),
            "time_quadrature_error_Ns": max(abs(a["net_Ns_per_Cd"] - b["net_Ns_per_Cd"])
                                             for a, b in zip(fine, normal))}


def rod_comparison():
    from arm_pair import analytical_checks, pair_model, pair_transition, section
    checks = [analytical_checks(n) for n in (8, 16, 32)]
    series = []
    for length, n in [(35., 16), (45., 8), (45., 16), (45., 32), (60., 16)]:
        series.extend(pair_model(n, length, 0.4, seeds=(-1, 2)))
    for ratio in (1 / 3, 1 / 2):
        series.extend(pair_model(16, 45., ratio, seeds=(-1, 2)))
    trials = []
    for n, samples in [(12, 17), (24, 21)]:
        stations, saddles, branches, descents, string_trials = pair_transition(n, samples)
        for status, path in string_trials:
            write_matrix(f"arm_string_{n}_{status['seed']}", ["z_mm", "energy_scaled"], path.T)
        for k, branch in enumerate(branches):
            keys = list(branch[0])
            write_matrix(f"arm_height_{n}_{k}", keys, [[r[key] for r in branch] for key in keys])
        for state in stations + saddles:
            coordinates = state["coords_mm"]
            node_id = np.arange(coordinates.shape[1])
            write_matrix(f"arm_shape_{n}_{state['seed']}", ["node", "x_1", "y_1", "z_1", "x_2", "y_2", "z_2"],
                         [node_id, *coordinates[0].T, *coordinates[1].T])
        path_stats = []
        for seed, paths in descents:
            for i, path in enumerate(paths):
                write_matrix(f"arm_release_{n}_{seed}_{i}", ["z_mm", "energy_scaled"], path.T)
                path_stats.append({"seed": seed, "first": path[0].tolist(), "last": path[-1].tolist(),
                                   "steps": len(path) - 1, "max_stored_increase": float(
                                       max(0.0, np.max(np.diff(path[:, 1]), initial=0.0)))})
        trials.append({"n": n, "samples": samples, "states": [rod_details(s) for s in stations + saddles],
                       "downhill": path_stats,
                       "strings": [status for status, _ in string_trials]})
    for state in series:
        if state["length_mm"] != 45.0 and state["seed"] == -1:
            coordinates = state["coords_mm"]
            write_matrix(f"arm_length_{state['length_mm']:.0f}",
                         ["x_1", "y_1", "z_1", "x_2", "y_2", "z_2"],
                         [*coordinates[0].T, *coordinates[1].T])
    return {"section_mm4": list(section()), "analytical_checks": checks,
            "sensitivity": [rod_details(s) for s in series], "transition": trials}


def rod_details(state):
    return {key: value for key, value in state.items() if key not in ("coords_mm", "mode", "dofs")}


def compute(with_rod=True):
    RESULTS.mkdir(exist_ok=True)
    report = {"landscape": mechanical_reconstruction(), "fluid": fluid_comparison()}
    if with_rod:
        report["rod"] = rod_comparison()
    summary_name = "summary.json" if with_rod else "summary_quick.json"
    (RESULTS / summary_name).write_text(json.dumps(report, indent=2) + "\n")
    return report


def check(report):
    specifications = tomllib.loads((HERE / "expected.toml").read_text())
    entries = []
    for case, data in report["landscape"].items():
        entries.append((case + "_projected_minima", sum(p["index"] == 0 for p in data["stationary"])))
        entries.append(("quadrature", data["force_integral_trap_difference_N"]))
        for path in data["releases"]:
            entries.append(("release_monotonicity", path["increases"]))
        name, info = difference(case + " endpoint work", data["endpoint_ours_mJ"],
                                data["endpoint_figure_mJ"], "B integration with Movie S2 stroke vs C",
                                "Fig. 2B–C and Movie S2", unit="mJ")
        print(name, info)
    fluid = report["fluid"]
    entries.append(("triangular_span", fluid["relative_span_error"]))
    entries.append(("fluid_time_quad", fluid["time_quadrature_error_Ns"]))
    for result in fluid["by_fps"].get(24, fluid["by_fps"].get("24")).values():
        entries.append(("linear_reciprocal", result["linear_integral"]))
        entries.append(("added_reciprocal", result["added_integral_s_inv_m"]))
    for side, travel in zip(("left", "right"), fluid["movie_s3"]["vertical_travel_mm"]):
        name, info = difference("S3 and Fig. 2H " + side + " travel", travel,
                                fluid["fig2h_ranges_mm"][side][1],
                                "movie scale and camera vs published trajectory coordinates",
                                "Movie S3 and Fig. 2H", unit="mm")
        print(name, info)
    if "rod" in report:
        rod = report["rod"]["analytical_checks"][-1]
        for label in ("bend", "twist", "strong_bend"):
            name, ok, details = compare(label, rod[label], rod[label + "_exact"],
                                        **specifications["rod_uniform"])
            print("PASS" if ok else "FAIL", name, details)
            if not ok:
                return False
        entries.append(("rod_arc", rod["arc_error"]))
        entries.append(("rod_straight", rod["straight_tip_error"]))
        for trial in report["rod"]["transition"]:
            states = trial["states"]
            entries.append(("rod_kkt", max(s["kkt_inf"] for s in states)))
            entries.append(("rod_closure", max(s["closure_mm"] for s in states)))
            entries.append(("rod_reflection", abs(states[0]["energy_scaled"] - states[1]["energy_scaled"])))
            for path in trial["downhill"]:
                entries.append(("rod_downhill", path["max_stored_increase"]))
    passed = True
    for key, got in entries:
        name, ok, details = compare(key, got, **specifications[key])
        passed = passed and ok
        print("PASS" if ok else "FAIL", name, details)
    return passed


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--skip-rod", action="store_true", help="Run just the two digitized reconstructions")
    read_only = parser.add_mutually_exclusive_group()
    read_only.add_argument("--plot-only", action="store_true", help="Render existing outputs without solving")
    read_only.add_argument("--check-only", action="store_true", help="Check existing outputs without solving")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.plot_only or args.check_only:
        summary_name = "summary_quick.json" if args.skip_rod else "summary.json"
        report = json.loads((RESULTS / summary_name).read_text())
    else:
        report = compute(with_rod=not args.skip_rod)
        if not args.skip_rod:
            print("Stationary shapes of the isolated arm (element count, then state number, index and energy)")
            import swimmer_stationary_graph
            swimmer_stationary_graph.main()
        print("Movie S3 timings and coordinates")
        pprint(report["fluid"]["movie_s3"])
        print("Results and sensitivity cases written to", RESULTS.name)
    ok = check(report) if not args.plot_only else True
    if not args.no_plot and not args.check_only:
        from plots import figures
        figures(report)
        if not args.skip_rod:
            run_path(str(HERE / "swimmer_transition_plot.py"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
