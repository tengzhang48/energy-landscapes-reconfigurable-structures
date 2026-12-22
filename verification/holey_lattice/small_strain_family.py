"""Classify large-force mismatch using independently solved small-strain slopes."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from reconfig.models.holey_lattice import A, DEPTH, H, L, LAM, MU, NU, R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-sizes", nargs="+", type=float, default=(0.8, 0.5, 0.3))
    parser.add_argument("--coarse-size", type=float, default=2.0)
    parser.add_argument("--amplitude", type=float, default=-2.0)
    parser.add_argument("--element", default="T6", choices=("T3", "T6"))
    parser.add_argument("--tag", default="t6")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "examples" / "lattice_barrier"))
    from locate_bifurcation import stationary
    from prepare_case import selected_model
    started = time.time()
    ref = np.load(HERE / "reference_data" / "FigAppendix1_PolarisedMode.npz")
    mask = (ref["x1"] >= 0.0) & (ref["x1"] <= 0.2)
    paper_slope, paper_intercept = np.polyfit(ref["x1"][mask], ref["y1"][mask], 1)
    rows = []
    for local in args.local_sizes:
        model = selected_model("shared", args.amplitude, args.coarse_size, local, args.element)
        import jax
        import jax.numpy as jnp
        from scipy.sparse.linalg import spsolve
        t0 = time.time()
        x0 = jnp.asarray(model.initial(0.0))
        mixed = model.mixed_derivative(x0, 0.0)
        H0 = model.hessian(x0, 0.0).tocsc()
        dx_dua = spsolve(H0, -mixed)
        if not np.all(np.isfinite(dx_dua)):
            raise RuntimeError(f"nonfinite tangent displacement local={local}")
        _, reaction_control = jax.jvp(lambda ua: model._Fa(x0, ua), (0.0,), (1.0,))
        slope = float(reaction_control + mixed @ dx_dua)
        initial_error = float(np.max(np.abs(H0 @ dx_dua + mixed)))
        row = dict(local_size_mm=local, element=model.element, slope_N_per_mm=slope,
                   slope_over_paper=slope / paper_slope,
                   initial_reaction_N=model.axial_reaction(x0, 0.0),
                   initial_grad_max_N=model.grad_max(x0, 0.0),
                   tangent_linear_system_error=float(initial_error),
                   tangent_displacement_max_mm_per_mm=float(np.max(np.abs(dx_dua))),
                   seconds=time.time() - t0)
        rows.append(row)
        print("SMALL_STRAIN " + json.dumps(row), flush=True)
    report = dict(commands=sys.argv, method="exact zero-load linear response E_uu + mixed.T@dx/du = E_uu - mixed.T@H^-1 mixed",
                  inputs=dict(mu_MPa=MU, lam_MPa=LAM, nu=NU,
                  depth_mm=DEPTH, a_mm=A, r_mm=R, L_mm=L, H_mm=H,
                  C10_MPa=MU / 2, element=args.element, seed_amplitude_mm=args.amplitude,
                  coarse_mesh_size_mm=args.coarse_size),
                  energy_form="depth * sum_q A_q w_q [mu/2*(tr(F^T F)-3-2 ln J) + lam/2*(ln J)^2]",
                  units="MPa=N/mm^2, mm; energy=Nmm, forces=N, slope=N/mm",
                  paper=dict(file="FigAppendix1_PolarisedMode.npz", fit_interval_ua_mm=[0.0, 0.2],
                             points=int(mask.sum()), linear_fit_points=ref["x1"][mask].tolist(),
                             linear_fit_forces_N=ref["y1"][mask].tolist(),
                             fit_slope_N_per_mm=float(paper_slope), fit_intercept_N=float(paper_intercept)),
                  meshes=rows, seconds=time.time() - started)
    output = HERE / "results" / f"small_strain_classification_{args.tag}.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("RESULT " + str(output))


if __name__ == "__main__":
    main()
