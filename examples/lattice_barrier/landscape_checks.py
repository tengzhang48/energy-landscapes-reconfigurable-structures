"""Fixed checks before the descent: released census of A, branch energy identity,
and equality of the compiled-once released Hessian with ``ActuatedLattice.released_hessian``."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landscape_descent import CASES, Released, load_branch, sha  # noqa: E402


def main():
    local = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    R = Released(local)
    b = load_branch(local)
    s, F, E = b["control"], b["reaction"], b["energy"]
    q_A = np.concatenate([b["x"][0], [s[0]]])
    q_S = np.concatenate([b["x"][-1], [s[-1]]])
    out = dict(local_size_mm=local, source=CASES[local]["source"], n_released=R.n)
    # Hessian equality and timing.
    t0 = time.perf_counter()
    K_new = R.hessian(q_S)
    t_new_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    K_new = R.hessian(q_S)
    t_new = time.perf_counter() - t0
    t0 = time.perf_counter()
    K_old = R.system.released_hessian(q_S[:-1], float(q_S[-1])).tocsc()
    t_old = time.perf_counter() - t0
    diff = abs(K_new - K_old)
    out["hessian_equality"] = dict(max_abs_difference=float(diff.max()) if diff.nnz else 0.0,
                                   max_abs_entry=float(abs(K_old).max()),
                                   seconds_new_first=t_new_first, seconds_new=t_new, seconds_old=t_old)
    # Gradient: same full released gradient as released_census uses.
    out["saddle"] = dict(q_sha256=sha(q_S), energy_Nmm=R.energy(q_S),
                         max_full_gradient_N=float(np.max(np.abs(R.gradient(q_S)))))
    # Fixed check of A.
    t0 = time.perf_counter()
    census_A = R.census(q_A)
    out["A"] = dict(q_sha256=sha(q_A), energy_Nmm=R.energy(q_A), separation_mm=float(q_A[-1]),
                    shear_mm=R.shear(q_A), minimum_quadrature_J=R.jacobian_min(q_A),
                    census=census_A, seconds=time.perf_counter() - t0)
    # Energy identity on the branch: E(S) - E(A) against pair work, trapezoid in branch order.
    pair_work = float(np.trapezoid(F, s))
    dE = float(E[-1] - E[0])
    dE_fresh = R.energy(q_S) - R.energy(q_A)
    out["energy_identity"] = dict(
        pair_work_to_first_zero_Nmm=pair_work, energy_difference_stored_Nmm=dE,
        energy_difference_fresh_Nmm=dE_fresh,
        relative_difference_percent=100.0 * (dE_fresh - pair_work) / pair_work,
        tolerance_percent=0.01,
        within_tolerance=bool(abs(dE_fresh - pair_work) <= 1e-4 * abs(pair_work)),
        single_bar_area_to_first_zero_Nmm=0.5 * pair_work)
    pitch = int(np.argmax(F))
    out["force_limit"] = dict(index=pitch, separation_mm=float(s[pitch]), un_mm=float(0.5 * s[pitch]),
                              force_N=float(F[pitch]), energy_Nmm=float(E[pitch]),
                              pair_work_to_force_limit_Nmm=float(np.trapezoid(F[:pitch + 1], s[:pitch + 1])),
                              single_bar_area_to_force_limit_Nmm=float(0.5 * np.trapezoid(F[:pitch + 1], s[:pitch + 1])))
    # First local maximum of s along the arc (the definition of ``actuate.curve_metrics``), not the global one.
    dlim = next(k for k in range(1, len(s) - 1) if s[k] >= s[k - 1] and s[k] >= s[k + 1])
    out["displacement_limit"] = dict(index=dlim, separation_mm=float(s[dlim]), force_N=float(F[dlim]),
                                     energy_Nmm=float(E[dlim]),
                                     pair_work_Nmm=float(np.trapezoid(F[:dlim + 1], s[:dlim + 1])))
    path = HERE / "results" / "landscape" / f"checks_{CASES[local]['tag']}_ua4.json"
    path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
