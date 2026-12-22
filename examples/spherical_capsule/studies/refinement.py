"""Refinement in the number of segments N: the numbers compared with the paper at N = 200, 400, 800, and their
extrapolation.

    python studies/refinement.py run 0.001 400     # one stiffness at one N (results/refinement/EB_N.json)
    python studies/refinement.py combine           # results/refinement.json from the runs present

The extrapolation uses the observed order q = log2(|x200 - x400| / |x400 - x800|): for 1.5 < q < 2.5,
x = x800 + (x800 - x400) / (2^q - 1) with the error estimate |x800 - x400| / (2^q - 1); otherwise x = x800 and
the error estimate |x800 - x400| (an irregular sequence is not extrapolated).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

OUT = HERE / "results" / "refinement"


def quantities(c):
    b2, b3 = c["branches"]["b2"], c["branches"]["b3"]
    q = dict(p_first_over_pcb=c["instability"]["crossings"][0]["p_over_pcb"],
             v_first=c["instability"]["crossings"][0]["v"],
             v_turn2=b2["turning"]["v"], v_turn3=b3["turning"]["v"],
             v_end2=b2["sphere_end"]["v"], p_end2_over_pcb=b2["sphere_end"]["p_over_pcb"])
    if b2["self_intersection"]:
        q["v_si2"] = 0.5 * (b2["self_intersection"]["V_last_clear"] + b2["self_intersection"]["V_first_crossing"])
    if b3["self_intersection"]:
        q["v_si3"] = 0.5 * (b3["self_intersection"]["V_last_clear"] + b3["self_intersection"]["V_first_crossing"])
    q["segments_b2"] = [dict(index=g["index"], v0=g["v0"], v1=g["v1"]) for g in b2["segments"]]
    q["segments_b3"] = [dict(index=g["index"], v0=g["v0"], v1=g["v1"]) for g in b3["segments"]]
    for row in c["barrier_pressure"]["rows"]:
        if row.get("barrier") is not None:
            q[f"bp_{row['f']:g}"] = row["barrier"]
    if "V_c" in c:
        q["V_c"] = c["V_c"]
        q["barrier_Vc"] = c["at_Vc"]["barrier"]
        q["E_sphere_Vc"] = c["at_Vc"]["E_sphere"]
    return q


def run_one(EB, N):
    import run as R
    c, _ = R.case(EB, N, search=False, saddles=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"EB{EB:g}_N{N}.json").write_text(json.dumps(R._json(dict(EB=EB, N=N, q=quantities(c), seconds=c["seconds"])),
                                                        indent=1))


def combine():
    runs = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))]
    out = dict(runs=runs, extrapolated={})
    for EB in sorted({r["EB"] for r in runs}):
        byN = {r["N"]: r["q"] for r in runs if r["EB"] == EB}
        if not all(n in byN for n in (200, 400, 800)):
            continue
        ext = {}
        for k in byN[800]:
            x = [byN[n].get(k) for n in (200, 400, 800)]
            if any(v is None or isinstance(v, list) for v in x):
                continue
            d1, d2 = x[0] - x[1], x[1] - x[2]
            qo = float(np.log2(abs(d1) / abs(d2))) if d2 != 0 and d1 != 0 else None
            if qo is not None and 1.5 < qo < 2.5:
                f = 2 ** qo - 1
                ext[k] = dict(value=x[2] - d2 / f, err=abs(d2) / f, order=qo, N200=x[0], N400=x[1], N800=x[2])
            else:
                ext[k] = dict(value=x[2], err=abs(d2), order=qo, N200=x[0], N400=x[1], N800=x[2])
        out["extrapolated"][f"{EB:g}"] = ext
    (HERE / "results" / "refinement.json").write_text(json.dumps(out, indent=1))
    for EB, ext in out["extrapolated"].items():
        print(f"E_B~ = {EB}")
        for k, v in ext.items():
            print(f"  {k:18s} N200 {v['N200']:.7g}  N400 {v['N400']:.7g}  N800 {v['N800']:.7g}  order "
                  f"{v['order'] if v['order'] is None else round(v['order'], 2)}  -> {v['value']:.7g} +- {v['err']:.1e}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run_one(float(sys.argv[2]), int(sys.argv[3]))
    else:
        combine()
