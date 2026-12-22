"""Print the README tables from the results of the studies (results/convergence_*.json, eta_scan.json,
methods_kappa*.json, cost.json, probe_mesh.json). Run from the example folder: python studies/tables.py  (a second).
"""
from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / ".." / ".." / "src"))


def _runs():
    runs = []
    for f in sorted((HERE / "results").glob("convergence_*.json")):
        runs += json.loads(f.read_text())["runs"]
    return runs


def _support(r):
    if r["base"] == "clamped":
        return "ring bottom fixed" if r["ring"] else "cap base fixed, no ring"
    if r["base"] == "roller":
        return "u_z = 0 at the corner" + ("" if r["ring"] else ", no ring")
    return "u_z = 0 at the ring bottom below the corner"


def convergence_table():
    print("| cap | support | nt | aspect | kappa/mu | Delta E / (mu R^3) | Delta y_pole / R (outer, mid, inner) | "
          "largest p / mu at Delta V / R^3 | initial dp/dV (mu / R^3) |")
    print("|---|---|---|---|---|---|---|---|---|")
    order = {"thick_roller": 0, "thin_clamped": 1, "thick_clamped": 2}
    for r in sorted(_runs(), key=lambda r: (order[r["name"]], _support(r) != ("u_z = 0 at the corner" if r["base"] ==
                    "roller" else "ring bottom fixed"), _support(r), r["kappa"], r["nt"], -r["aspect"])):
        if r["snaps"]:
            dy = r["dy"]
            e, d = f"{r['dE_drop']:.4e}", f"{dy['pole_outer']:.4f}, {dy['pole_mid']:.4f}, {dy['pole_inner']:.4f}"
        elif "ends before" in r.get("message", ""):
            e, d = "continuation stopped before the volume minimum (not resolved)", "-"
        else:
            e, d = "no snap", "-"
        print(f"| {r['name'].replace('_', ' ')} | {_support(r)} | {r['nt']} | {r['aspect']:g} | {r['kappa']:.0e} | {e} | "
              f"{d} | {r['p_max']:.5f} at {r['V_at_p_max']:.4f} | {r['dpdV0']:.5f} |")


def fig1_table():
    sys.path.insert(0, str(HERE))
    from run import converged_runs  # noqa: E402
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    rows = (("fig1_thin_VL", "thin_clamped", lambda c: c["L"]["V"]), ("fig1_thin_pL", "thin_clamped", lambda c: c["L"]["p"]),
            ("fig1_thin_pI", "thin_clamped", lambda c: c["I"]["p"]), ("fig1_roller_VL", "thick_roller", lambda c: c["L"]["V"]),
            ("fig1_roller_pL", "thick_roller", lambda c: c["L"]["p"]), ("fig1_roller_pI", "thick_roller", lambda c: c["I"]["p"]),
            ("fig1_roller_pmax", "thick_roller", lambda c: c["p_max"]),
            ("fig1_thick_clamped_pmax", "thick_clamped", lambda c: c["p_max"]))
    print("| quantity | paper value (read) and source | our value with its mesh | difference | tolerance and its reason |")
    print("|---|---|---|---|---|")
    for key, name, get in rows:
        s = exp[key]
        cs = converged_runs(name)
        vals = "; ".join(f"{get(c):.4g} (nt {c['nt']}, aspect {c['aspect']:g})" for c in cs)
        diffs = [100 * (get(c) - s["value"]) / abs(s["value"]) for c in cs]
        dtxt = (f"{min(diffs):+.1f} % to {max(diffs):+.1f} %" if len(diffs) > 1 else f"{diffs[0]:+.1f} %") if diffs else "-"
        print(f"| {s['meaning']} | {s['value']:g}, {s['source']} | {vals} | {dtxt} | none: not like for like; "
              f"{s['basis'].replace('reading of the figure: ', 'reading ')} |")


METHOD_ORDER = ("NEB + Newton", "string + Newton", "BITSS + Newton", "climb + Newton", "bordered Newton",
                "probe at fixed volume + bordered Newton", "pressure-volume path, crossing V = V0")
KIND_LABEL = {
    "set-up: default step and spring constant (absolute units) send images out of the valid range":
        "set-up: images leave the valid range",
    "set-up: in these coordinates every direction at A has curvature 1, so the softest mode is arbitrary":
        "set-up: arbitrary mode at A",
    "set-up: start far outside the basin": "set-up: start far from S",
    "method: small basin of convergence": "method: small basin",
    "method": "method",
}
OTHER_SETUP = "set-up: another set-up of this method succeeds"


def _end(r, d):
    """Where one run ended after the final Newton step: S, A, B, another stationary point, or none."""
    if r["success"]:
        return "S"
    if "index" not in r:
        return "none"
    for name, b in (("A", d["barrier_A_to_B"]), ("B", d["barrier_B_to_A"])):
        if r["index"] == 0 and abs(r["dE"] + b) < 1e-3 * d["barrier_A_to_B"]:
            return name
    return f"index {r['index']}, E - E_S = {r['dE']:.2g}"


def _k(d):
    return f"{d['kappa']:.0e}".replace("e+0", "e")


def _msg(r):
    """The method's own message, shortened."""
    m = r["message"]
    if m.startswith("RuntimeError("):
        m = m[len("RuntimeError("):].strip("')\"")
    m = re.sub(r"; (\d+) iterations", "", m) if "after" in m else m
    m = m.replace("non-finite energy or force: an image left the model's valid range", "an image left the valid range")
    return m


def _groups(d):
    groups = {}
    for r in d["rows"]:
        if not r["method"].startswith("drag start"):
            groups.setdefault((r["method"], r["setup"]), []).append(r)
    return groups


def _kind(key, rs, groups):
    """Failure kind as recorded by compare_methods.py; a failure counts as one of the set-up when another set-up of
    the same method succeeds at the same kappa."""
    kinds = sorted({KIND_LABEL.get(r["failure_kind"], r["failure_kind"]) for r in rs if not r["success"]})
    if not kinds:
        return "-"
    other_ok = any(r["success"] for k2, rs2 in groups.items() if k2[0] == key[0] and k2 != key for r in rs2)
    if other_ok and kinds == ["method"]:
        return OTHER_SETUP
    return "; ".join(kinds)


def methods_table():
    files = sorted((HERE / "results").glob("methods_kappa*.json"), key=lambda f: -json.loads(f.read_text())["kappa"])
    data = [json.loads(f.read_text()) for f in files]
    keys = []
    for d in data:
        for k in _groups(d):
            if k not in keys:
                keys.append(k)
    keys.sort(key=lambda k: METHOD_ORDER.index(k[0]))      # stable: set-ups keep their order within a method
    head = " | ".join(f"kappa/mu = {_k(d)}" for d in data)
    line = "|---|---|" + "---|" * len(data)

    def table(title, cell):
        print(f"**{title}**\n")
        print(f"| method | set-up | {head} |")
        print(line)
        for k in keys:
            cells = []
            for d in data:
                g = _groups(d)
                cells.append(cell(k, g[k], g, d) if k in g else "not run")
            print(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")
        print()

    def cost(k, rs, g, d):
        c = [r["cost_fe_gradients"] for r in rs]
        return f"{min(c):.2g}" if max(c) - min(c) < 0.05 * max(c) else f"{min(c):.2g} to {max(c):.2g}"

    table("Runs that end at the transition state S, out of the seeds run",
          lambda k, rs, g, d: f"{sum(r['success'] for r in rs)}/{len(rs)}")
    table("End point of each seed after the final Newton refinement (none: Newton did not converge or the run "
          "left the valid range)", lambda k, rs, g, d: ", ".join(_end(r, d) for r in rs))
    table("Whose failure it is", lambda k, rs, g, d: _kind(k, rs, g))
    table("Cost per run, in gradients of the full model (range over the seeds)", cost)
    table("Message of the method itself, seed 0 (before the Newton refinement)", lambda k, rs, g, d: _msg(rs[0]))
    print("| kappa/mu | barrier A to B (mu R^3) | highest energy on the straight line A-B, minus E_A (mu R^3) | "
          "straight-line maximum over the barrier | wall time of the series (min) |")
    print("|---|---|---|---|---|")
    for d in data:
        print(f"| {_k(d)} | {d['barrier_A_to_B']:.4e} | {max(d['straight_line_energy_minus_EA']):.4g} | "
              f"{d['straight_line_max_over_barrier']:.3g} | {d['seconds'] / 60:.1f} |")
    print()
    print("V_L, V_M:", {f"{d['kappa']:.0e}": (round(d["V_L"], 4), round(d["V_M"], 4)) for d in data},
          " unknowns:", data[0]["n_unknowns"], " tol_E / barrier: 1e-6",
          " drag images - E_A:", [r["message"] for r in data[0]["rows"] if r["method"].startswith("drag")][0])


def eta_table():
    f = HERE / "results" / "eta_scan.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    print("brackets:", {k: [round(v[0], 4), round(v[1], 4)] for k, v in d["brackets"].items()})
    print("scan:", [(r["eta"], f"{r['dE']:.3g}" if r["snaps"] else "no snap") for r in d["scan"]])


def part2_table():
    f = HERE / "results" / "run_paper.json"
    if not f.exists():
        return
    r = json.loads(f.read_text())
    print("| Delta V / R^3 | indices on the constraint (A, S, B) | barrier A to B | barrier B to A | E_A - E_B |")
    print("|---|---|---|---|---|")
    rows = [b for b in r["barriers"] if b.get("n_states") == 3]
    for b in rows:
        print(f"| {b['V0']:.4f} | {', '.join(map(str, b['index_v']))} | {b['barrier_A_to_B']:.3e} | "
              f"{b['barrier_B_to_A']:.3e} | {b['drop_A_to_B']:+.3e} |")
    for a, b in zip(rows[:-1], rows[1:]):
        if a["drop_A_to_B"] * b["drop_A_to_B"] < 0:
            v = a["V0"] - a["drop_A_to_B"] * (b["V0"] - a["V0"]) / (b["drop_A_to_B"] - a["drop_A_to_B"])
            print(f"equal energies of A and B near Delta V / R^3 = {v:.3f} (linear interpolation)")
    print("three halves:", json.dumps(r.get("three_halves")))
    print("dense check:", r.get("dense_check"), " probe:", r.get("probe"))
    print("near limit:", r.get("near_limit"))
    print("energy:", {k: v for k, v in r.get("energy", {}).items() if k != "regions"},
          {k: round(v["E_L"] - v["E_I"], 6) for k, v in r.get("energy", {}).get("regions", {}).items()})
    cm = r.get("critical_mode", {})
    print("critical mode: peak at polar angle", cm.get("peak_polar_angle"), "base/peak", cm.get("base_over_peak"))
    for name, c in r["caps"].items():
        if "indices" in c:
            print(name, [(s["index"], round(s["V0"], 3), round(s["V1"], 3)) for s in c["indices"]])


def probe_table():
    f = HERE / "results" / "probe_mesh.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    runs = [r for r in d["runs"] if r.get("n_states") == 3 and r["step"] == 1.0]
    cols = [(V0, c) for V0 in d["volumes"] for c in ("pole", "patch")]
    name = {"pole": "pole node held", "patch": "pole region held"}

    def cell(nt, V0, c, what):
        r = [x for x in runs if x["nt"] == nt and x["V0"] == V0 and x.get("coord", "pole") == c]
        return what(r[0]) if r else "not run"

    head = " | ".join(f"Delta V / R^3 = {V0}, {name[c]}" for V0, c in cols)
    for title, what in (
            ("Highest energy along the probe curve against the transition state (number of folds)",
             lambda r: f"{100 * (r['max']['E'] / r['barrier'] - 1):+.2f} % ({len(r['folds'])})"),
            ("Folds: where the prescribed displacement turns back, / R (width of the multi-valued stretch)",
             lambda r: (", ".join(f"{x['y']:.4f}" for x in r["folds"])
                        + f" ({abs(r['folds'][0]['y'] - r['folds'][-1]['y']):.4f})") if r["folds"] else "none"),
            ("Zeros of the force on the held part, refined with it released",
             lambda r: ", ".join(x.get("is", "Newton failed") for x in r["stationary"])),
            ("Newton with the held part released, started at the curve's highest point",
             lambda r: (f"{r['newton_from_max']['is_']} in {r['newton_from_max']['iterations']} iterations"
                        if r["newton_from_max"]["newton"] == "converged" else "did not converge")),
            ("Transition state: barrier (mu R^3); pole displacement / R",
             lambda r: (f"{r['barrier']:.4e}; {r['states']['S']['y']:.4f}" if r.get("coord", "pole") == "pole"
                        else f"{r['barrier']:.4e}"))):
        print(f"**{title}**\n")
        print(f"| elements through the thickness | {head} |")
        print("|---|" + "---|" * len(cols))
        for nt in d["meshes"]:
            print(f"| {nt} | " + " | ".join(cell(nt, V0, c, what) for V0, c in cols) + " |")
        print()
    for r in [x for x in d["runs"] if x.get("step") == 0.2]:
        ref = [q for q in runs if q["nt"] == r["nt"] and q["V0"] == r["V0"] and q.get("coord", "pole") == "pole"][0]
        print(f"five times smaller step (nt {r['nt']}, {r['V0']}): folds {[round(x['y'], 5) for x in r['folds']]}, "
              f"highest {r['max']['E']:.5e}; normal step: folds {[round(x['y'], 5) for x in ref['folds']]}, highest "
              f"{ref['max']['E']:.5e}")
    for r in runs:
        if "fold_modes" in r:
            print(f"softest mode with pole and volume held at the folds (nt {r['nt']}, {r['V0']}):",
                  [{k: round(v, 7) for k, v in m.items()} for m in r["fold_modes"]])
        print(f"nt {r['nt']}, {r['V0']}, {r.get('coord', 'pole')}: largest step / median step "
              f"{r['largest_step_over_median']:.2f}, {r['points']} points, {r['seconds']:.0f} s")


# Fig. S22 (PDF p. 28), read at 600 dpi: Delta E / (mu_i R_i^3) for (8.5, 60, 16.5, 90) at mu_i/mu_o = 1 (B) and
# 5.8 (C), +-0.015e-3; mu_i R_i^3 = 0.35 MPa x 27000 mm^3 = 9450 mJ
FIG_S22 = {"B": 1.331e-3 * 9450.0, "C": 3.048e-3 * 9450.0}


def actuator_table():
    rows = []
    for d in ("A", "B", "C"):
        f = HERE / "results" / f"actuator_{d}.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        pE, pdy = res["paper"]
        for r in res["runs"]:
            if not r.get("snaps") or r["L_kPa"] < 0:
                rows.append(f"| {d} | {r['joint']} | nt {r['nt_min']}, aspect {r['aspect']:g} | no snap at a volume "
                            f"limit with positive pressure (base below the ring top by up to "
                            f"{-min(min(g) for g in r.get('base_gap_mm_before_after', [[0]])):.2f} mm) | - | - | - |")
                continue
            gap = r.get("base_gap_mm_before_after")
            gtxt = "-" if gap is None else f"{min(gap[0]):+.2f} to {max(gap[0]):+.2f}; {min(gap[1]):+.2f} to {max(gap[1]):+.2f}"
            rows.append(f"| {d} | {r['joint']} | nt {r['nt_min']}, aspect {r['aspect']:g} | {r['dE_drop']:.2f} "
                        f"({100 * (r['dE_drop'] / pE - 1):+.0f} %) | {r['dy']['pole_i_outer']:.2f} "
                        f"({100 * (r['dy']['pole_i_outer'] / pdy - 1):+.0f} %) | {r['L_mL']:.1f} mL, {r['L_kPa']:.2f} kPa | {gtxt} |")
    print("| design | joint | mesh | Delta E (mJ) against the printed value | Delta y_pole, outer face (mm) | limit point | "
          "outer cap base minus ring top before; after the snap (mm) |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print(row)
    print("Fig. S22:", {k: round(v, 2) for k, v in FIG_S22.items()})
    f = HERE / "results" / "actuator_C.json"
    if f.exists():
        for r in json.loads(f.read_text())["runs"]:
            print("C pressures", r["joint"], r["nt_min"], r["aspect"], {k: round(v, 2) for k, v in r["p_kPa_at"].items()})


def jump_table():
    f = HERE / "results" / "jump_model.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    for k, r in d.items():
        print(k, "best", round(r["y_best"], 1), "range", [round(x, 1) for x in r["y_range"]], "predicted",
              r["paper_predicted"], r["predicted_inside"], "measured", r["paper_measured"], r["measured_inside"],
              "sensitivity", {a: [round(x, 1) for x in b] for a, b in r["sensitivity"].items()})


def paper_readings_table():
    """Differences of this example's stored actuator results (bond joint, all meshes) from the readings in
    paper_readings.toml, and of the outer cap from the corrected Fig. S17D readings in studies/outer_cap.py."""
    from reconfig.checks import difference
    rd = tomllib.loads((HERE / "paper_readings.toml").read_text())
    runs = {}
    for d in ("A", "B", "C"):
        f = HERE / "results" / f"actuator_{d}.json"
        if f.exists():
            runs[d] = [r for r in json.loads(f.read_text())["runs"] if r["joint"] == "bond" and r.get("snaps")]

    def rng(d, get):
        v = [get(r) for r in runs[d]]
        return min(v), max(v)
    lines = []
    for d, key in (("A", "S10A_limit"), ("B", "S10B_limit"), ("C", "S10C_limit"), ("C", "F2A_C_limit"),
                   ("C", "S13C_limit")):
        e = rd[key]
        for q, get, ref in (("limit-point volume (mL)", lambda r: r["L_mL"], e["V_mL"]),
                            ("pressure at the limit point (kPa)", lambda r: r["L_kPa"], e["p_kPa"])):
            lo, hi = rng(d, get)
            lines.append(f"{d} {q}: ours {lo:.2f} to {hi:.2f} against {ref} ({e['figure']}; {e['reader']}): "
                         f"{100 * (lo / ref - 1):+.0f} % to {100 * (hi / ref - 1):+.0f} %")
    for key in ("F2A_C_p", "S13C_p"):
        e = rd[key]
        for v, ref in zip(e["V_mL"], e["p_kPa"]):
            lo, hi = rng("C", lambda r: r["p_kPa_at"][str(v)])
            lines.append(f"C pressure at {v} mL: ours {lo:.2f} to {hi:.2f} kPa against {ref} ({e['figure']}): "
                         f"{100 * (lo / ref - 1):+.0f} % to {100 * (hi / ref - 1):+.0f} %")
    s22 = rd["S22"]
    pr = rd["printed"]
    for d, val in (("B", s22["value_B"]), ("C", s22["value_C_curve"])):
        lo, hi = rng(d, lambda r: r["dE_drop"])
        ref = val * s22["mu_R3_mJ"]
        lines.append(f"{d} Delta E: ours {lo:.2f} to {hi:.2f} mJ; Fig. S22 at ratio "
                     f"{s22['ratio_' + d]:g}: {val:.4g} x {s22['mu_R3_mJ']:g} = {ref:.2f} mJ ({100 * (lo / ref - 1):+.1f} % "
                     f"to {100 * (hi / ref - 1):+.1f} %); printed {pr['dE_mJ'][d]} mJ "
                     f"({100 * (lo / pr['dE_mJ'][d] - 1):+.0f} % to {100 * (hi / pr['dE_mJ'][d] - 1):+.0f} %)")
    lo, hi = rng("A", lambda r: r["dE_drop"])
    lines.append(f"A Delta E: ours {lo:.2f} to {hi:.2f} mJ; printed {pr['dE_mJ']['A']} mJ "
                 f"({100 * (lo / pr['dE_mJ']['A'] - 1):+.0f} % to {100 * (hi / pr['dE_mJ']['A'] - 1):+.0f} %)")
    for d in ("A", "B", "C"):
        lo, hi = rng(d, lambda r: r["dy"]["pole_i_outer"])
        lines.append(f"{d} Delta y_pole (outer face): ours {lo:.2f} to {hi:.2f} mm; printed {pr['dy_mm'][d]} mm "
                     f"({100 * (lo / pr['dy_mm'][d] - 1):+.0f} % to {100 * (hi / pr['dy_mm'][d] - 1):+.0f} %)")
    b = rd["B_other_sources"]
    lines.append(f"B Delta E elsewhere in the paper: Fig. 2A label {b['F2A_label_mJ']} mJ, Fig. 4A square "
                 f"{b['F4A_square_mJ']} mJ, S10B lobe {b['S10B_lobe_mJ']} mJ ({b['reader']})")
    e = rd["S13E_fold"]
    lines.append(f"S13E fold {e['V_mL']} mL, {e['u_mm']} mm: rest pole heights 17.76 / 16.00 / 14.24 mm give h_imp "
                 f"{17.76 + e['u_mm']:.2f} / {16.00 + e['u_mm']:.2f} / {14.24 + e['u_mm']:.2f} mm")
    for line in lines:
        print(line)
    name, detail = difference("design B, Delta E against the printed value", rng("B", lambda r: r["dE_drop"])[0],
                              pr["dE_mJ"]["B"], "joint not stated; the paper's other sources listed above", "p. 2")
    print(f"{name}: {detail}")
    # the outer cap (Fig. S17D) with the corrected readings
    sys.path.insert(0, str(HERE / "studies"))
    from outer_cap import FAMILY_V3, FAMILY_V5, READ
    oc = json.loads((HERE / "results" / "outer_cap.json").read_text())
    rows = oc["family"]["rows"]
    d3 = [100 * (r["p_V3"] / FAMILY_V3[r["k"]] - 1) for r in rows]
    d5 = [100 * (r["p_V5"] / FAMILY_V5[r["k"]] - 1) for r in rows]
    print(f"outer cap family k = 0..17 against Fig. S17D: {min(d3[:18] + d5[:18]):+.1f} % to "
          f"{max(d3[:18] + d5[:18]):+.1f} %; highlighted curve (k 9): {d3[9]:+.1f} % (dV/R^3 3), {d5[9]:+.1f} % (5); "
          f"k 10 against it: {100 * (rows[10]['p_V3'] / READ[3.0] - 1):+.1f} %, {100 * (rows[10]['p_V5'] / READ[5.0] - 1):+.1f} %")


if __name__ == "__main__":
    for fn in (convergence_table, fig1_table, methods_table, eta_table, probe_table, part2_table, actuator_table,
               jump_table, paper_readings_table):
        print(f"## {fn.__name__}")
        fn()
        print()
