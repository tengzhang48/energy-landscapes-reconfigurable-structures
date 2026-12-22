"""Mesh convergence of the three single caps, in both directions (elements through the thickness, nt, and element
length along the arc relative to the element thickness, aspect), and the other choices the paper leaves open.

Run from the example folder: PYTHONPATH=../../src python studies/convergence.py PART
with PART one of: thick_clamped, thin_clamped, roller, choices. Writes results/convergence_PART.json.
Run times measured on a loaded 32-core machine, one thread: thick_clamped 6 min, thin_clamped 17 min, roller
2.5 min, choices 8 min.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from caps import single_cap  # noqa: E402

RUNS = {
    "thick_clamped": [("thick_clamped", dict(nt=nt)) for nt in (4, 8, 12, 16, 24)]
                     + [("thick_clamped", dict(nt=8, aspect=a)) for a in (2.0, 0.5, 0.25)]
                     + [("thick_clamped", dict(nt=16, aspect=0.5))],
    "thin_clamped": [("thin_clamped", dict(nt=nt)) for nt in (4, 8, 12)]
                    + [("thin_clamped", dict(nt=8, aspect=0.5))],
    "roller": [("thick_roller", dict(nt=nt)) for nt in (4, 8, 12, 16)]
              + [("thick_roller", dict(nt=8, aspect=a)) for a in (2.0, 0.5)],
    "choices": [("thick_roller", dict(nt=16, aspect=0.5)),
                ("thin_clamped", dict(nt=4, aspect=2.0)),
                ("thin_clamped", dict(nt=4, aspect=3.0)),
                ("thick_roller", dict(nt=8, base="roller_ring_bottom")),
                ("thick_roller", dict(nt=8, ring=False)),
                ("thin_clamped", dict(nt=8, ring=False)),
                ("thick_clamped", dict(nt=8, ring=False)),
                ("thick_roller", dict(nt=8, kappa=1e5)),
                ("thin_clamped", dict(nt=8, kappa=1e5)),
                ("thick_clamped", dict(nt=8, kappa=1e5))],
}


def main(part):
    out = []
    t0 = time.time()
    for name, kw in RUNS[part]:
        r, _ = single_cap(name, **kw)
        out.append(r)
        line = (f"{name} {kw}: snaps {r['snaps']}, dE {r.get('dE_drop', float('nan')):.4e}, "
                f"dy outer {r.get('dy', {}).get('pole_outer', float('nan')):.4f}, p_max {r['p_max']:.5f} at "
                f"{r['V_at_p_max']:.4f}, dp/dV {r['dpdV0']:.5f}, n {r['n_free']}, {r['seconds']:.0f} s")
        print(line, flush=True)
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / f"convergence_{part}.json").write_text(json.dumps(dict(part=part, runs=out,
                                                                                  seconds=time.time() - t0), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
