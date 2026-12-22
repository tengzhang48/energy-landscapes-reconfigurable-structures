"""Cross-check: continue the verified actuated branch forward from the zero-force saddle.

Uses the observed pseudo-arclength corrector (``observed_arclength.follow_sparse``) with the same
residual, Jacobian, scaling and tolerances as ``mechanics.continue_curve``. Stops when the force,
negative after the saddle, returns to zero (or at a separation or time limit). The bracketing state
is then relaxed on the released energy (damped Newton, ``landscape_newton.py``) and compared with the
minimum B found by the released descent. Pair work along the branch is integrated by trapezoid.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landscape_newton import trust_region_descent  # noqa: E402
from landscape_descent import CASES, Released, load_branch, sha  # noqa: E402
from observed_arclength import follow_sparse  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=float, choices=(0.8, 0.5), default=0.8)
    parser.add_argument("--stop-separation", type=float, default=8.0)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--max-seconds", type=float, default=3000.0)
    parser.add_argument("--b-file", required=True, help="descent NPZ whose q_end is B")
    args = parser.parse_args()
    tag = CASES[args.local]["tag"]
    stem = HERE / "results" / "landscape" / f"continue_forward_{tag}_ua4"
    if stem.with_suffix(".json").exists():
        raise FileExistsError(stem)
    R = Released(args.local)
    system = R.system
    n = system.n_free
    b = load_branch(args.local)
    z0 = np.concatenate([b["x"][-1], [b["control"][-1]]])
    with np.load(HERE / "results" / "landscape" / args.b_file) as d:
        q_B = np.array(d["q_end"])

    def residual(z):
        return np.asarray(system._G(z[:-1], float(z[-1])), float)

    def jacobian(z):
        # Same column as system.mixed_derivative (checked within 3.6e-15 in landscape_checks.py),
        # compiled once instead of on every call.
        column = np.asarray(R._mixed(z[:-1], float(z[-1])), dtype=np.float64)
        return sp.hstack([system.hessian(z[:-1], float(z[-1])), sp.csc_matrix(column[:, None])]).tocsr()

    scale = np.concatenate([np.full(n, np.sqrt(n)), [1.0]])
    direction = np.zeros(n + 1)
    direction[-1] = 1.0          # forward: separation increasing at the saddle (branch data)
    states, forces = [z0.copy()], [system.reaction(z0[:-1], float(z0[-1]))]
    t0 = time.perf_counter()
    seen_negative = [False]

    def accepted(z, t, h):
        states.append(np.array(z, copy=True))
        forces.append(system.reaction(z[:-1], float(z[-1])))
        print("CONT " + json.dumps(dict(k=len(states) - 1, s=float(z[-1]), F=forces[-1],
                                        shear=system.shear(z[:-1], float(z[-1])),
                                        E=system.energy_of(z[:-1], float(z[-1])), h=h,
                                        seconds=time.perf_counter() - t0)), flush=True)

    def stop(z, t):
        F = forces[-1]
        if F < 0:
            seen_negative[0] = True
        return bool((seen_negative[0] and F >= 0) or z[-1] >= args.stop_separation
                    or not np.isfinite(system.energy_of(z[:-1], float(z[-1])))
                    or time.perf_counter() - t0 > args.max_seconds)

    curve = follow_sparse(residual, jacobian, z0, direction, scale=scale, ds=0.02, ds_max=0.06,
                          max_steps=args.max_steps, tol=2e-8, xtol=2e-8, max_newton=10,
                          max_turn=25.0, stop=stop, accepted_step=accepted)
    Z = np.asarray(states)
    s = Z[:, -1]
    F = np.asarray(forces)
    E = np.array([system.energy_of(z[:-1], float(z[-1])) for z in Z])
    shear = np.array([system.shear(z[:-1], float(z[-1])) for z in Z])
    result = dict(commands=sys.argv, local_size_mm=args.local, message=curve.message,
                  converged=curve.converged, points=len(Z), n_residual=curve.n_residual,
                  n_jacobian=curve.n_jacobian, seconds=time.perf_counter() - t0,
                  start_q_sha256=sha(z0), start_energy_Nmm=float(E[0]))
    crossing = next((k for k in range(1, len(F)) if F[k - 1] < 0 <= F[k]), None)
    if crossing is not None:
        frac = F[crossing - 1] / (F[crossing - 1] - F[crossing])
        s_zero = s[crossing - 1] + frac * (s[crossing] - s[crossing - 1])
        work = float(np.trapezoid(F[:crossing], s[:crossing])
                     + 0.5 * F[crossing - 1] * (s_zero - s[crossing - 1]))
        k_near = crossing if abs(F[crossing]) < abs(F[crossing - 1]) else crossing - 1
        q_start = Z[k_near]
        q_end, report, _ = trust_region_descent(R.energy, R.gradient, R.hessian, q_start, valid=R.valid,
                                                delta0=0.5, delta_max=5.0, gtol=1e-10, max_steps=200)
        census = R.census(q_end) if report["max_grad"] <= 2e-8 else None
        result.update(
            ascending_zero=dict(index=int(crossing), interpolated_separation_mm=float(s_zero),
                                force_before_N=float(F[crossing - 1]), force_after_N=float(F[crossing])),
            pair_work_saddle_to_zero_Nmm=work,
            relaxed_zero=dict(start_index=int(k_near), report=report, census=census,
                              energy_Nmm=R.energy(q_end), separation_mm=float(q_end[-1]),
                              shear_mm=R.shear(q_end), q_sha256=sha(q_end),
                              distance_to_descent_B_mm=float(np.linalg.norm(q_end - q_B)),
                              max_abs_coordinate_difference_to_B_mm=float(np.max(np.abs(q_end - q_B)))),
            energy_identity=dict(
                energy_change_saddle_to_relaxed_zero_Nmm=float(R.energy(q_end) - E[0]),
                pair_work_saddle_to_zero_Nmm=work,
                relative_difference_percent=float(100 * ((R.energy(q_end) - E[0]) - work) / abs(work))))
    np.savez_compressed(stem.with_suffix(".npz"), z=Z, separation=s, force=F, energy=E, shear=shear)
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "commands"}, indent=2, default=float))


if __name__ == "__main__":
    main()
