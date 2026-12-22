"""Control against the stored results and one row per run. Writes results/summary.json."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STORED = HERE.parent / "results" / "skip.json"            # the parent example's stored releases
A = json.loads((HERE / "results" / "analysis.json").read_text())
ref = json.loads(STORED.read_text())                       # read only
crit = {c["dL"]: c for c in ref["criterion"]}

control = []
for r in ref["runs"]:
    tag = f"be_0{int(round(r['dL'] * 100))}_nu{r['nu']:g}"
    if tag not in A:
        continue
    o = A[tag]
    st = o["stats"]
    row = dict(dL=r["dL"], nu=r["nu"],
               dest=(r["dest"], o["ends"]["at_2p5s"]["name"]),
               xi_max=(r["xi_max"], st["xi_max_2p5s"]),
               d_s2_min=(r["d_s2_min"], st["d_s2_min_2p5s"]),
               T_max=(r["T_max"], st["T_max_5ms"]),
               dissipated=(r["dissipated"], st["dissipated_2p5s"]),
               balance_max=(r["balance_max"], st["balance_max_2p5s"]),
               release=(crit[r["dL"]]["release"], o["release_c1"]),
               barrier=(crit[r["dL"]]["barrier"], o["barrier_c1"]))
    row["max_abs_difference"] = max(abs(a - b) for k, v in row.items() if isinstance(v, tuple) and k != "dest"
                                    for a, b in [v])
    # same scheme and step on another run of the machine: differences at the level of the step tolerance
    row["reproduced"] = bool(row["dest"][0] == row["dest"][1] and row["max_abs_difference"] < 1e-3)
    control.append(row)

runs = {}
for tag, o in A.items():
    ev, m = o["events"], o["meta"]
    fp = ev["first_pass"]
    top = {d["mode"]: d["share"] for d in o["top_kinetic_modes_first_pass"]}
    avg = o["partition_time_average"]["0.6_to_2.5s"]
    avg_top = {d["mode"]: d["share"] for d in avg["top_modes"]}
    c, b = ev["first_xi_positive"], ev["E_below_barrier"]
    runs[tag] = dict(
        dL=m["dL"], nu=m["nu"], scheme=m["scheme"], h=m["h"], inertia=m["inertia"], t_end=m["t_end"],
        outcome=o["ends"]["at_end"]["name"],
        E_minus_barrier_at_end=o["ends"]["at_end"]["minus_barrier"],
        xi_max_2p5s=o["stats"]["xi_max_2p5s"], t_xi_max_2p5s=ev["xi_max_2p5s"]["t"],
        t_first_crossing=None if c is None else c["t"],
        E_minus_barrier_at_crossing=None if c is None else c["minus_barrier"],
        t_E_below_barrier=None if b is None else b["t"],
        barrier=o["barrier"],
        t_first_pass=fp["t"], E_above_min_first_pass=fp["E_above_min"], E_minus_barrier_first_pass=fp["minus_barrier"],
        lost_physical_first_pass=fp["lost_physical"], lost_numerical_first_pass=fp["lost_numerical"],
        share_T_unstable_first_pass=fp["share_T_unstable"],
        E_reaction_first_pass=fp["E_reaction"], xi_first_pass=fp["xi"], d_s2_first_pass=fp["d_s2"],
        T_mode1_first_pass=top.get(1, 0.0), T_mode2_first_pass=top.get(2, 0.0),
        xi_max_case=dict((k, ev["xi_max_2p5s"][k]) for k in ("E_above_min", "minus_barrier", "T", "share_T_unstable")),
        closest_case=dict((k, ev["closest_2p5s"][k]) for k in ("t", "E_above_min", "minus_barrier", "T",
                                                               "share_T_unstable", "d_s2")),
        avg_0p6_2p5=dict(share_T_unstable=avg["share_T_unstable"], share_T_to_saddle=avg["share_T_to_saddle"],
                         mode1=avg_top.get(1, 0.0), mode2=avg_top.get(2, 0.0), m1_3=avg["kinetic"]["m1_3"],
                         m1_10=avg["kinetic"]["m1_10"], PR=avg["kinetic"]["PR"]))

turn = {}
for p in sorted((HERE / "logs").glob("turn_*.log")):
    lines = [x for x in p.read_text().splitlines() if x.startswith("done ")]
    turn[p.stem] = json.loads(lines[-1][5:]) if lines else "not finished: " + p.read_text().strip().splitlines()[-1]

(HERE / "results" / "summary.json").write_text(json.dumps(dict(control=control, runs=runs, turning_clamp=turn), indent=1))
for r in control:
    print("control", r["dL"], r["nu"], r["reproduced"], "xi_max", [round(x, 4) for x in r["xi_max"]], r["dest"],
          "maxdiff", f"{r['max_abs_difference']:.1e}")
cols = ("outcome", "t_first_crossing", "t_E_below_barrier", "t_xi_max_2p5s", "xi_max_2p5s", "E_minus_barrier_first_pass",
        "lost_physical_first_pass", "lost_numerical_first_pass", "share_T_unstable_first_pass", "T_mode1_first_pass",
        "T_mode2_first_pass", "E_minus_barrier_at_end")
for tag in sorted(runs):
    r = runs[tag]
    print(tag, " | ".join(f"{k.replace('_first_pass', '1')}={r[k] if not isinstance(r[k], float) else round(r[k], 3)}" for k in cols))
    a = r["avg_0p6_2p5"]
    print("      avg 0.6-2.5 s:", {k: round(v, 3) for k, v in a.items()})
print(json.dumps(turn, indent=1))
