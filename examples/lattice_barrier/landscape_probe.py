"""Timing and geometry probe for the released landscape (run before the descents).

Reads the verified branch; changes nothing. Prints timings of the energy, gradient,
released Hessian and its SuperLU factorization, and Euclidean distances between states.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from prepare_case import selected_model  # noqa: E402
from reconfig.jax.hessian import count_below  # noqa: E402


def main():
    local = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    tag = {0.8: "t6full0p8a0p3", 0.5: "t6full0p5a0p3"}[local]
    source = {0.8: "actuated_t6full0p8a0p3_ua4_branched_verified.npz",
              0.5: "actuated_t6full0p5a0p3_s30_ua4_branched_verified.npz"}[local]
    t0 = time.perf_counter()
    model = selected_model("shared", -0.3, 2.0, local_size=local, element="T6")
    t_model = time.perf_counter() - t0
    with np.load(HERE / "results" / f"preloaded_{tag}_ua4.npz") as pre:
        system = model.actuated(pre["x"], 4.0)
    with np.load(HERE / "results" / source) as b:
        X, C, E, F, S = b["x"], b["control"], b["energy"], b["reaction"], b["shear"]
    q = np.concatenate([X, C[:, None]], axis=1)
    out = dict(local=local, n_free=int(system.n_free), states=int(len(C)), model_seconds=t_model)
    t0 = time.perf_counter()
    e = system.energy_of(X[-1], C[-1])
    out["first_energy_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(10):
        system._G(X[-1], float(C[-1])).block_until_ready()
    out["gradient_seconds"] = (time.perf_counter() - t0) / 10
    t0 = time.perf_counter()
    K = system.released_hessian(X[-1], float(C[-1])).tocsc()
    out["first_released_hessian_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    K = system.released_hessian(X[-1], float(C[-1])).tocsc()
    out["released_hessian_seconds"] = time.perf_counter() - t0
    out["K_nnz"] = int(K.nnz)
    t0 = time.perf_counter()
    neg = count_below(K, 0.0)
    out["factor_count_seconds"] = time.perf_counter() - t0
    out["negatives_at_saddle"] = neg
    out["energy_saddle"] = e
    pitch = int(np.argmax(F))
    out["pitch_index"] = pitch
    d = lambda i, j: float(np.linalg.norm(q[i] - q[j]))
    out["dist_A_pitch"] = d(0, pitch)
    out["dist_pitch_saddle"] = d(pitch, -1)
    out["dist_A_saddle"] = d(0, -1)
    steps = np.linalg.norm(np.diff(q, axis=0), axis=1)
    out["polyline_length_A_to_saddle"] = float(steps.sum())
    out["polyline_length_pitch_to_saddle"] = float(steps[pitch:].sum())
    out["max_node_displacement_A_to_saddle"] = float(np.max(np.abs(
        system.coordinates(X[-1], C[-1]) - system.coordinates(X[0], C[0]))))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
