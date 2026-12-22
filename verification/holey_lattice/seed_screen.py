"""Screen the natural-path stability and eigenmode parity for geometric seeds.

This is a seed-selection diagnostic, not a fit to the paper's force data.
Values are in N, mm, MPa and N mm.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "lattice_barrier"))
from locate_bifurcation import stationary
from prepare_case import selected_model

HERE = ROOT / "examples" / "lattice_barrier"
OUT = HERE / "results"


def parity(model, mode):
    """Parity under x -> -x: even is (-vx,vy), odd is (vx,-vy)."""
    _, partner = cKDTree(model.mesh.X0).query(model.mesh.X0 * np.array([-1.0, 1.0]))
    base = model.initial(0.0)
    if float(np.max(np.abs(model.mesh.X0[partner] - model.mesh.X0 * np.array([-1.0, 1.0])))) > 1e-8:
        raise RuntimeError("mesh is not adequately left-right symmetric")
    variation = model.coordinates(base + mode, 0.0) - model.coordinates(base, 0.0)
    reflected = np.column_stack([-variation[partner, 0], variation[partner, 1]])
    return float(np.sum(reflected * variation) / np.sum(variation * variation))


def diagnostics(model, x, ua, k=2):
    """Use shift inversion near zero, not a costly smallest-algebraic LOBPCG search."""
    H = model.hessian(x, ua).tocsc()
    values, vectors = eigsh(H, k=k, sigma=0.0, which="LM", tol=1e-10)
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    return dict(ua=float(ua), eigenvalues_N_per_mm=values.tolist(),
                parities=[parity(model, vectors[:, j]) for j in range(k)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-size", type=float, default=0.8)
    parser.add_argument("--coarse-size", type=float, default=2.0)
    parser.add_argument("--element", choices=("T3", "T6"), default="T3")
    parser.add_argument("--amplitudes", type=float, nargs="+", required=True,
                        help="Signed profiles; existing continuation tags must use the numeric below.")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--tag-format", default="guide0p8a{amplitude}",
                        help="Format {amplitude} using the display tag text, e.g. 0p25.")
    parser.add_argument("--scan-step", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    reports = []
    for amplitude in args.amplitudes:
        label = f"{abs(amplitude):g}".replace(".", "p")
        tag = args.tag_format.format(tag=args.tag, amplitude=label)
        path = np.load(OUT / f"compression_{tag}.npz")
        model = selected_model("shared", amplitude, args.coarse_size, args.local_size, element=args.element)
        records = []
        indices = list(range(0, len(path["control"]), args.scan_step))
        for i in indices:
            ua = float(path["control"][i])
            if ua <= 1e-10 or ua > 5.0 + 1e-9:
                continue
            print(f"SCAN {tag} path_index={i} ua={ua}", flush=True)
            x, solve = stationary(model, path["x"][i], ua)
            if not solve["converged"] or solve["grad_max"] > 1e-8:
                raise RuntimeError(f"path stationary check failed at {tag}, ua={ua}: {solve}")
            row = diagnostics(model, x, ua)
            row["path_index"] = i
            row["grad_max_N"] = solve["grad_max"]
            row["force_N"] = model.axial_reaction(x, ua)
            records.append(row)
        # The earliest computed negative eigenvalue is flagged, not equated to
        # a pitchfork: a seed can remove the eigenvalue crossing altogether.
        earlier = [row["eigenvalues_N_per_mm"][0] for row in records]
        unstable = next((j for j, value in enumerate(earlier) if value < -1e-8), None)
        first = records[unstable] if unstable is not None else None
        minimum = min(records, key=lambda row: row["eigenvalues_N_per_mm"][0])
        states = []
        for ua in (4.0, 5.0):
            preloaded = np.load(OUT / f"preloaded_{tag}_ua{ua:g}.npz")
            x = preloaded["x"]
            state = diagnostics(model, x, ua)
            state["force_N"] = model.axial_reaction(x, ua)
            state["grad_max_N"] = float(np.max(np.abs(model._G(np.asarray(x), ua))))
            states.append(state)
            print("MODE", json.dumps(dict(tag=tag, amplitude=amplitude, **state)), flush=True)
        report = dict(tag=tag, amplitude_mm=amplitude, element=model.element,
                      local_size_mm=args.local_size, first_negative_state=first,
                      minimum_eigenvalue_state=minimum,
                      states=states, natural_path_scan=records)
        reports.append(report)
    output = Path(args.output)
    output.write_text(json.dumps(dict(created_utc=started.isoformat(), commands=sys.argv,
                                    argument_values=vars(args), units="mm, N, MPa, N mm",
                                    eigen_method="eigsh(H, k=2, sigma=0, which='LM', tol=1e-10)",
                                    scan_range_note="Only 0 < ua <= 5 mm is used to accept the natural seed path.",

                                      first_negative_NOTE="A sampled negative eigenvalue is a bracket upper point, not a refined critical control.",
                                      seed_criterion="Choose by a stable natural left-right-symmetric path and reflection-parity check, not closeness to paper forces.",
                                      cases=reports), indent=2) + "\n")
    print("RESULT", output, flush=True)


if __name__ == "__main__":
    main()
