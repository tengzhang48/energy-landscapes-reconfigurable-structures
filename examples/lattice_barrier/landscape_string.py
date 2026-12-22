"""A string between A and B started from the straight line in (x, s).

The straight line is independent of the descent path (it peaks about 179 N mm above A). The
string (``landscape_newton.string_relax``) relaxes it with damped-Newton image steps and equal-arc-length
reparametrization: stage 1 with a large step cap, stage 2 with a cap well below the image spacing.
The highest image is then refined by undamped Newton to the nearest stationary point and compared
with the verified saddle S (distance, energy, Sturm counts).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landscape_newton import newton_stationary, string_relax  # noqa: E402
from landscape_descent import CASES, Released, load_branch, sha  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=float, choices=(0.8, 0.5), default=0.8)
    parser.add_argument("--images", type=int, default=17)
    parser.add_argument("--stage1-delta", type=float, default=20.0)
    parser.add_argument("--stage1-iter", type=int, default=25)
    parser.add_argument("--stage2-delta", type=float, default=5.0)
    parser.add_argument("--stage2-iter", type=int, default=150)
    parser.add_argument("--tol-move", type=float, default=0.05)
    parser.add_argument("--max-seconds", type=float, default=9000.0)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--probe", action="store_true", help="stage 1 only, no refinement (timing)")
    args = parser.parse_args()
    tag = CASES[args.local]["tag"]
    out = HERE / "results" / "landscape" / f"string_{tag}_ua4{args.suffix}"
    if out.with_suffix(".json").exists():
        raise FileExistsError(out)
    R = Released(args.local)
    b = load_branch(args.local)
    q_A = np.concatenate([b["x"][0], [b["control"][0]]])
    q_S = np.concatenate([b["x"][-1], [b["control"][-1]]])
    with np.load(HERE / "results" / "landscape" / f"descent_{tag}_ua4_plus.npz") as d:
        q_B = np.array(d["q_end"])
    images = np.array([(1 - t) * q_A + t * q_B for t in np.linspace(0, 1, args.images)])
    initial_energies = [R.energy(q) for q in images]
    t0 = time.perf_counter()
    log = []

    def callback(row, imgs):
        row = dict(row)
        log.append(row)
        np.savez_compressed(out.with_name(out.name + "_checkpoint.npz"), images=imgs,
                            energies=np.array(row["energies"]))
        print("STRING " + json.dumps({k: row[k] for k in (
            "iteration", "max_perpendicular_gradient", "max_image_move", "top_index", "top_energy",
            "length", "seconds")}), flush=True)

    images, rep1, _ = string_relax(R.energy, R.gradient, R.hessian, images, valid=R.valid,
                                   delta0=args.stage1_delta, delta_max=args.stage1_delta,
                                   tol_perp=0.0, tol_move=args.tol_move, max_iter=args.stage1_iter,
                                   max_seconds=args.max_seconds, callback=callback)
    if args.probe:
        print(json.dumps(dict(probe=True, stage1=rep1, seconds=time.perf_counter() - t0,
                              initial_top_energy=max(initial_energies))), flush=True)
        return
    remaining = args.max_seconds - (time.perf_counter() - t0)
    images, rep2, hist2 = string_relax(R.energy, R.gradient, R.hessian, images, valid=R.valid,
                                       delta0=args.stage2_delta, delta_max=args.stage2_delta,
                                       tol_perp=0.0, tol_move=args.tol_move, max_iter=args.stage2_iter,
                                       max_seconds=max(remaining, 60.0), callback=callback)
    energies = np.array([R.energy(q) for q in images])
    top = int(np.argmax(energies))
    refined = {}
    for label, k in (("top", top), ("top_minus_1", top - 1), ("top_plus_1", top + 1)):
        if not 0 < k < len(images) - 1:
            continue
        q, rep = newton_stationary(R.energy, R.gradient, R.hessian, images[k], valid=R.valid,
                                   gtol=1e-10, max_steps=60, max_step=5.0)
        entry = dict(start_image=k, start_energy_Nmm=float(energies[k]),
                     start_distance_to_S_mm=float(np.linalg.norm(images[k] - q_S)),
                     newton=dict((key, rep[key]) for key in ("status", "converged", "max_grad", "energy", "steps")),
                     newton_indices=[row["index"] for row in rep["trace"]],
                     end_energy_Nmm=R.energy(q), end_separation_mm=float(q[-1]), end_shear_mm=R.shear(q),
                     end_distance_to_S_mm=float(np.linalg.norm(q - q_S)),
                     end_max_abs_coordinate_difference_to_S_mm=float(np.max(np.abs(q - q_S))),
                     end_q_sha256=sha(q))
        entry["census"] = R.census(q) if rep["max_grad"] <= 2e-8 else None
        refined[label] = entry
        print("REFINE " + label + " " + json.dumps({key: entry[key] for key in (
            "start_image", "start_distance_to_S_mm", "end_energy_Nmm", "end_distance_to_S_mm")}), flush=True)
    result = dict(
        commands=sys.argv, local_size_mm=args.local, images=args.images,
        initial="straight line between A (branch state 0) and B (descent + end) in (x, s)",
        initial_energies_Nmm=initial_energies, stage1=rep1, stage2=rep2,
        final_energies_Nmm=energies.tolist(), final_top_image=top,
        final_length_mm=float(np.sum(np.linalg.norm(np.diff(images, axis=0), axis=1))),
        final_separation_mm=images[:, -1].tolist(), final_shear_mm=[R.shear(q) for q in images],
        final_distance_to_S_mm=[float(np.linalg.norm(q - q_S)) for q in images],
        saddle=dict(q_sha256=sha(q_S), energy_Nmm=R.energy(q_S)),
        refined=refined, seconds=time.perf_counter() - t0, history=log)
    np.savez_compressed(out.with_suffix(".npz"), images=images, energies=energies, q_S=q_S)
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("history", "commands")}, indent=1,
                     default=float)[:6000])


if __name__ == "__main__":
    main()
