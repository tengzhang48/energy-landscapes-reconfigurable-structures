"""Collect the landscape results into one JSON and a small endpoint-state NPZ."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landscape_descent import CASES  # noqa: E402

TABLE2 = dict(FE_Nmm=0.417, experiment_Nmm=0.476,
              note="Zhang et al. 2024 Table 2, u_a = 4 mm: area under one-bar F_n against u_n to the force limit")


def pct(a, b):
    return 100.0 * (a - b) / b


def main():
    local = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    plus_suffix = sys.argv[2] if len(sys.argv) > 2 else ""
    tag = CASES[local]["tag"]
    d = HERE / "results" / "landscape"
    checks = json.loads((d / f"checks_{tag}_ua4.json").read_text())
    sfx = {"minus": "", "plus": plus_suffix}
    runs = {s: json.loads((d / f"descent_{tag}_ua4_{s}{sfx[s]}.json").read_text()) for s in ("minus", "plus")}
    cont_path = d / f"continue_forward_{tag}_ua4.json"
    cont = json.loads(cont_path.read_text()) if cont_path.exists() else None
    with np.load(d / f"descent_{tag}_ua4_minus.npz") as m, np.load(d / f"descent_{tag}_ua4_plus{plus_suffix}.npz") as p:
        q_A_branch, q_S = np.array(m["q_A"]), np.array(m["q_saddle"])
        q_minus_end, q_plus_end = np.array(m["q_end"]), np.array(p["q_end"])
        profile = dict(
            minus_energy=np.array(m["energy"]), minus_separation=np.array(m["separation"]),
            minus_shear=np.array(m["shear"]),
            minus_arc=np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(
                np.concatenate([q_S[None], m["q"]]), axis=0), axis=1))]),
            plus_energy=np.array(p["energy"]), plus_separation=np.array(p["separation"]),
            plus_shear=np.array(p["shear"]),
            plus_arc=np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(
                np.concatenate([q_S[None], p["q"]]), axis=0), axis=1))]))
    E_A = checks["A"]["energy_Nmm"]
    E_S = runs["plus"]["saddle"]["energy_Nmm"]
    ends = {s: runs[s]["end"] for s in runs}
    E_Am, E_B = ends["minus"]["energy_Nmm"], ends["plus"]["energy_Nmm"]
    A_match = float(np.linalg.norm(q_minus_end - q_A_branch))
    barrier_AB = E_S - E_Am
    barrier_BA = E_S - E_B
    W_fl = checks["force_limit"]["pair_work_to_force_limit_Nmm"]
    out = dict(
        local_size_mm=local, ua_mm=4.0, units="mm, N, N mm, N/mm",
        convention=("pair work = energy change = integral of F ds over the separation change s; "
                    "single-bar convention = half of it (integral of F du_n, u_n = s/2), as in Table 2"),
        A=dict(energy_Nmm=E_A, separation_mm=0.0, census=checks["A"]["census"],
               minimum_quadrature_J=checks["A"]["minimum_quadrature_J"], q_sha256=checks["A"]["q_sha256"]),
        minus_side_end=dict(ends["minus"], distance_to_branch_A_mm=A_match,
                            max_abs_coordinate_difference_to_branch_A_mm=float(np.max(np.abs(q_minus_end - q_A_branch))),
                            energy_difference_to_branch_A_Nmm=E_Am - E_A),
        saddle=dict(runs["plus"]["saddle"]),
        B=dict(ends["plus"]),
        barriers=dict(
            A_to_B_pair_Nmm=barrier_AB, A_to_B_single_bar_Nmm=0.5 * barrier_AB,
            B_to_A_pair_Nmm=barrier_BA, B_to_A_single_bar_Nmm=0.5 * barrier_BA,
            E_B_minus_E_A_Nmm=E_B - E_Am, ratio_B_to_A_over_A_to_B=barrier_BA / barrier_AB),
        actuated_branch=dict(force_limit=checks["force_limit"], displacement_limit=checks["displacement_limit"],
                             energy_identity=checks["energy_identity"]),
        comparison_with_table2=dict(
            table2=TABLE2,
            model_work_to_force_limit_single_bar_Nmm=0.5 * W_fl,
            model_barrier_A_to_B_single_bar_Nmm=0.5 * barrier_AB,
            barrier_over_work_to_force_limit=barrier_AB / W_fl,
            barrier_minus_work_to_force_limit_percent=pct(barrier_AB, W_fl),
            barrier_single_bar_vs_table2_FE_percent=pct(0.5 * barrier_AB, TABLE2["FE_Nmm"]),
            barrier_single_bar_vs_table2_experiment_percent=pct(0.5 * barrier_AB, TABLE2["experiment_Nmm"]),
            model_force_limit_area_vs_table2_FE_percent=pct(0.5 * W_fl, TABLE2["FE_Nmm"]),
            note=("Table 2 is work to the force limit along the actuated path; the barrier is E(S) - E(A) of the "
                  "unloaded structure. They are different quantities; differences are reported, not passes.")),
        descent_cost={s: {k: runs[s]["descent"][k] for k in (
            "accepted_steps", "rejected_trials", "hessians", "factorizations", "seconds", "status")} for s in runs},
        continuation_cross_check=None if cont is None else {
            k: cont.get(k) for k in ("points", "message", "seconds", "ascending_zero",
                                     "pair_work_saddle_to_zero_Nmm", "energy_identity")} | {
            "relaxed_zero": None if cont.get("relaxed_zero") is None else {
                k: cont["relaxed_zero"][k] for k in ("energy_Nmm", "separation_mm", "shear_mm",
                                                    "distance_to_descent_B_mm",
                                                    "max_abs_coordinate_difference_to_B_mm", "q_sha256")}},
    )
    states = d / f"landscape_states_{tag}_ua4.npz"
    np.savez_compressed(states, q_A=q_A_branch, q_saddle=q_S, q_B=q_plus_end, q_minus_end=q_minus_end,
                        **profile)
    out["plus_side_path_file"] = f"descent_{tag}_ua4_plus{plus_suffix}.npz"

    def load(name):
        path = d / name
        return json.loads(path.read_text()) if path.exists() else None

    paper = load("paper_fe_curve_barriers_ua4.json")
    if paper is not None:
        out["paper_fe_curve"] = {k: paper[k] for k in (
            "force_limit", "displacement_limit", "descending_zero", "ascending_zero",
            "barrier_A_to_B_single_bar_Nmm", "barrier_B_to_A_single_bar_Nmm",
            "E_B_minus_E_A_single_bar_Nmm", "barrier_over_force_limit_area")}
        out["paper_fe_curve"]["model_minus_paper_percent"] = dict(
            A_to_B=pct(0.5 * barrier_AB, paper["barrier_A_to_B_single_bar_Nmm"]),
            B_to_A=pct(0.5 * barrier_BA, paper["barrier_B_to_A_single_bar_Nmm"]))
    for key, name in (("quadrature_check", f"quadrature_check_{'0p8' if local == 0.8 else '0p5'}.json"),
                      ("mirror_check", f"mirror_check_{tag}_ua4.json"),
                      ("perp_relax_A_side_5mm_and_B_side_5mm", f"perp_relax_{tag}_ua4.json"),
                      ("perp_relax_B_side_1mm", f"perp_relax_{tag}_ua4_d1.json")):
        data = load(name)
        if data is not None:
            out[key] = {k: v for k, v in data.items() if k not in ("rows",)} if key.startswith("perp") \
                else data
    refine = sorted(d.glob("string_refine_*.json"))
    if refine and local == 0.8:
        out["string_refinements"] = {}
        for path in refine:
            data = json.loads(path.read_text())
            out["string_refinements"][path.name] = dict(top_image=data["top_image"], refined={
                k: {x: v.get(x) for x in ("start_distance_to_S_mm", "status", "steps", "end_distance_to_S_mm",
                                          "end_energy_minus_E_S_Nmm", "end_max_full_gradient_N")}
                   | {"Sturm": (v.get("census") or {}).get("negatives_below_shift")}
                for k, v in data["refined"].items()})
    out["states_file"] = states.name
    out["states_file_sha256"] = hashlib.sha256(states.read_bytes()).hexdigest()
    path = d / f"landscape_summary_{tag}_ua4.json"
    path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
