"""Repeat the descents of runs whose finish reached an index-1 saddle but whose descent did not end in a minimum
(the cylinder's recorded path could stop at its step limit before the judging fix of 22 Nov 2026).

    python examples/methods_at_scale/rejudge.py cylinder        # GPU

Loads the Newton end point saved with each run (runs/runs/<tag>.npz), slides down both sides with the current
``structures.<name>().descend``, and updates the run's judge record (the old record is kept under "judge_before").
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import structures as S  # noqa: E402
import run as R  # noqa: E402


def main(name):
    st = S.BUILDERS[name]()
    for p in sorted((HERE / "results" / "runs").glob(f"{name}__*.json")):
        r = json.loads(p.read_text())
        j = r.get("judge") or {}
        if j.get("index") != 1 or j.get("ends") is None or None not in j["ends"]:
            continue
        tag = p.stem
        d = np.load(S.RUNS / "runs" / f"{tag}.npz")
        xn = d["x_newton"]
        idx, lam1, v1 = st.index(xn)
        t = time.time()
        ends = st.descend(xn, v1)
        names = [None if e is None else st.identify(e)[0] for e in ends]
        new = dict(j)
        new.update(ends=names, end_energies=[None if e is None else float(st.E(e)) for e in ends],
                   descent_seconds=time.time() - t, rejudged="22 Nov 2026: descent finished by L-BFGS")
        if r["method"] in R.DOUBLE:
            new["success"] = bool(r["converged"] and sorted(map(str, names)) == sorted([st.A, st.B]))
        else:
            new["success"] = bool(r["converged"] and st.A in names)
        r["judge_before"], r["judge"], r["success"] = j, new, new["success"]
        p.write_text(json.dumps(r, indent=1, default=float))
        print(f"{tag}: ends {j['ends']} -> {names}; success {new['success']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
