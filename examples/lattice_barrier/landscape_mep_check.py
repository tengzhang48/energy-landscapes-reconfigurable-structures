"""MEP diagnostic on the stored descent path: at each interior state, the cosine between the
downhill gradient -g and the central-difference path tangent, and |g_perp| / |g|. On a steepest-descent
path the gradient is parallel to the tangent (cosine 1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landscape_descent import CASES, Released  # noqa: E402


def main():
    local = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    tag = CASES[local]["tag"]
    R = Released(local)
    d = HERE / "results" / "landscape"
    with np.load(d / f"descent_{tag}_ua4_minus.npz") as m, np.load(d / f"descent_{tag}_ua4_plus.npz") as p:
        path = np.concatenate([m["q"][::-1], m["q_saddle"][None], p["q"]])
        n_minus = len(m["q"])
    rows = []
    for k in range(1, len(path) - 1):
        tau = path[k + 1] - path[k - 1]
        tau /= np.linalg.norm(tau)
        g = R.gradient(path[k])
        gn = float(np.linalg.norm(g))
        side = "minus" if k < n_minus else ("saddle" if k == n_minus else "plus")
        # Downhill direction: toward A on the minus side (decreasing k), toward B on the plus side.
        downhill = -tau if k < n_minus else tau
        cos = float(-(g @ downhill) / gn) if gn > 0 else None
        perp = float(np.linalg.norm(g - (g @ tau) * tau) / gn) if gn > 0 else None
        rows.append(dict(k=k, side=side, grad_norm=gn, cos_downhill=cos, perp_ratio=perp,
                         energy=R.energy(path[k])))
    sel = [r for r in rows if r["side"] != "saddle" and r["grad_norm"] > 1e-4]
    out = dict(local_size_mm=local, states=len(path),
               note="states with |g| > 1e-4 N (away from the three stationary points) summarised",
               summarised=len(sel),
               min_cos_downhill=min(r["cos_downhill"] for r in sel),
               median_cos_downhill=float(np.median([r["cos_downhill"] for r in sel])),
               max_perp_ratio=max(r["perp_ratio"] for r in sel),
               median_perp_ratio=float(np.median([r["perp_ratio"] for r in sel])),
               rows=rows)
    (d / f"mep_check_{tag}_ua4.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
    worst = sorted(sel, key=lambda r: r["perp_ratio"])[-5:]
    print(json.dumps(worst, indent=1))


if __name__ == "__main__":
    main()
