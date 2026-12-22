"""Distance of the descent path from the valley floor.

For selected path states q_k, minimize E in the hyperplane tau . (q - q_k) = 0 normal to the central-
difference tangent, by bordered Newton [[K, tau], [tau^T, 0]] [d; mu] = [-g; 0]. The total move |q - q_k|
and the energy drop measure how far the stored state lies from a state whose gradient is parallel to tau."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landscape_descent import CASES, Released  # noqa: E402


def relax_in_plane(R, q0, tau, iters=6):
    q = q0.copy()
    rows = []
    for it in range(iters):
        g = R.gradient(q)
        gp = g - (g @ tau) * tau
        rows.append(float(np.max(np.abs(gp))))
        if rows[-1] <= 1e-9:
            break
        K = R.hessian(q).tocsc()
        n = K.shape[0]
        B = sp.bmat([[K, sp.csc_matrix(tau[:, None])], [sp.csc_matrix(tau[None, :]), None]], format="csc")
        sol = splu(B).solve(np.concatenate([-g, [0.0]]))
        d = sol[:n]
        alpha = 1.0
        for _ in range(20):
            trial = q + alpha * d
            if R.valid(trial) and np.linalg.norm(R.gradient(trial) - (R.gradient(trial) @ tau) * tau) < np.linalg.norm(gp):
                break
            alpha *= 0.5
        q = trial
    g = R.gradient(q)
    return q, dict(perp_max_history=rows, final_perp_max=float(np.max(np.abs(g - (g @ tau) * tau))),
                   final_cos=float(abs(g @ tau) / np.linalg.norm(g)) if np.linalg.norm(g) > 0 else None)


def main():
    local = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    plus_suffix = sys.argv[2] if len(sys.argv) > 2 else ""
    tag = CASES[local]["tag"]
    R = Released(local)
    d = HERE / "results" / "landscape"
    with np.load(d / f"descent_{tag}_ua4_minus.npz") as m, np.load(d / f"descent_{tag}_ua4_plus{plus_suffix}.npz") as p:
        path = np.concatenate([m["q"][::-1], m["q_saddle"][None], p["q"]])
        n_minus = len(m["q"])
    n_plus = len(path) - n_minus - 1
    if plus_suffix:      # B side only, at the same fractions of the plus path as before
        picks = sorted(set(int(n_minus + 1 + round(f * (n_plus - 1))) for f in
                           (0.08, 0.31, 0.54, 0.77, 0.9)))
    else:
        picks = sorted(set([int(k) for k in np.linspace(2, n_minus - 3, 8)] +
                           [int(k) for k in np.linspace(n_minus + 3, len(path) - 6, 4)]))
    rows = []
    for k in picks:
        tau = path[k + 1] - path[k - 1]
        tau /= np.linalg.norm(tau)
        q, rep = relax_in_plane(R, path[k], tau)
        rows.append(dict(k=k, side="minus" if k < n_minus else "plus", energy=R.energy(path[k]),
                         plus_arc_fraction=None if k < n_minus else (k - n_minus) / n_plus,
                         move_mm=float(np.linalg.norm(q - path[k])),
                         max_abs_coordinate_move_mm=float(np.max(np.abs(q - path[k]))),
                         energy_drop_Nmm=float(R.energy(path[k]) - R.energy(q)), **rep))
        print(json.dumps(rows[-1]), flush=True)
    out = dict(local_size_mm=local, picks=picks, rows=rows,
               max_move_mm=max(r["move_mm"] for r in rows),
               max_energy_drop_Nmm=max(r["energy_drop_Nmm"] for r in rows))
    (d / f"perp_relax_{tag}_ua4{plus_suffix}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
