"""Independent small-strain and geometry checks for the perforated lattice.

Run from the repository root with PYTHONPATH=src. This script uses no paper
result. Results are written to results/model_checks.json beside this file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import reconfig.jax as rj
from reconfig.models.holey_lattice import A, DEPTH, H, L, LAM, MU, CompressionSolution, HoleyLattice, R
from reconfig.models.plane_strain import plane_strain_modulus

HERE = Path(__file__).resolve().parent


def _solve(model: HoleyLattice, x0, ua: float, gtol: float, max_step: float) -> CompressionSolution:
    """L-BFGS, then exact Newton only if its line-search floor misses gtol."""
    sol = model.relax(x0, ua, gtol=gtol, max_step=max_step)
    if sol.grad_max <= gtol:
        return sol
    x, grad, steps = rj.newton_refine(model.energy, sol.x, model.hessian_plan(), args=(ua,), gtol=gtol)
    return CompressionSolution(x, ua, model.energy_of(x, ua), grad,
                               sol.iterations + steps, sol.message + f"; Newton {steps} steps")


def run(mesh_sizes=(2.5, 1.8, 1.2), equilibrium_meshes=(2.5, 1.8), ua=0.05, top_mode="shared", log=print):
    exact_area = (4 * A) ** 2 - 12 * np.pi * R ** 2
    modulus = plane_strain_modulus(MU, LAM)
    area_fraction = exact_area / (4 * A) ** 2
    estimate_modulus = modulus * area_fraction
    estimate_stiffness = estimate_modulus * DEPTH * L / H
    out = dict(top_mode=top_mode,
               exact_curved_area_mm2=exact_area,
               plane_strain_modulus_MPa=modulus,
               area_scaled_modulus_MPa=estimate_modulus,
               area_scaled_axial_stiffness_N_per_mm=estimate_stiffness,
               plane_stress_to_strain_stiffness_bound=1.0 / (1.0 - 0.48 ** 2),
               meshes=[])
    log(f"exact curved area {exact_area:.12f} mm^2; area fraction {area_fraction:.12f}")
    log(f"independent area-scaled tangent estimate {estimate_stiffness:.12f} N/mm; "
        f"plane-strain/stress ratio bound {out['plane_stress_to_strain_stiffness_bound']:.12f}")
    for h in mesh_sizes:
        model = HoleyLattice(h, top_mode=top_mode)
        rec = dict(mesh_size_mm=h, n_nodes=model.mesh.n_nodes, n_triangles=len(model.mesh.triangles),
                   polygonal_area_mm2=float(model.mesh.area.sum()))
        rec["area_excess_mm2"] = rec["polygonal_area_mm2"] - exact_area
        rec["area_excess_over_removed_area"] = rec["area_excess_mm2"] / (12 * np.pi * R ** 2)
        log(f"mesh {h:g}: {rec['n_nodes']} nodes, {rec['n_triangles']} triangles, "
            f"area excess {rec['area_excess_mm2']:.9f} mm^2 "
            f"({100 * rec['area_excess_over_removed_area']:.5f}% of removed area)")
        if h in equilibrium_meshes:
            sol = _solve(model, model.initial(ua), ua, gtol=1e-8, max_step=0.01)
            if not np.isfinite(sol.energy) or sol.grad_max > 1e-8:
                raise RuntimeError(f"small-strain relaxation at mesh {h}: {sol.message}, |g| {sol.grad_max}")
            X = model.coordinates(sol.x, ua)
            support_error = max(float(np.max(np.abs(X[model.bottom] - model.mesh.X0[model.bottom]))),
                                float(np.max(np.abs(X[model.top, 1] - model.mesh.X0[model.top, 1] + ua))))
            hfd = 1e-3
            sp = _solve(model, sol.x, ua + hfd, gtol=1e-9, max_step=0.005)
            sm = _solve(model, sol.x, ua - hfd, gtol=1e-9, max_step=0.005)
            if sp.grad_max > 1e-9 or sm.grad_max > 1e-9:
                raise RuntimeError("reaction finite-difference states did not converge")
            reaction = model.axial_reaction(sol.x, ua)
            reaction_fd = (sp.energy - sm.energy) / (2 * hfd)
            stiffness = reaction / ua
            effective = stiffness * H / (DEPTH * L)
            rec.update(ua_mm=ua, energy_Nmm=sol.energy, grad_max_N=sol.grad_max,
                       solver_message=sol.message, lbfgs_iterations=sol.iterations,
                       axial_reaction_N=reaction, axial_stiffness_N_per_mm=stiffness,
                       effective_modulus_MPa=effective, reaction_fd_N=reaction_fd,
                       reaction_fd_relative_error=abs(reaction - reaction_fd) / abs(reaction_fd),
                       tangent_over_area_estimate=stiffness / estimate_stiffness,
                       support_error_mm=support_error, shear_mm=model.shear(sol.x, ua),
                       load_top_xy_mm=model.mesh.X0[model.load_top].tolist(),
                       load_bottom_xy_mm=model.mesh.X0[model.load_bottom].tolist())
            log(f"  relaxed ua={ua:g}: E={sol.energy:.12g} Nmm, Fa={reaction:.12g} N, "
                f"K={stiffness:.12g} N/mm, K/estimate={rec['tangent_over_area_estimate']:.9g}, "
                f"reaction FD relerr={rec['reaction_fd_relative_error']:.3e}, "
                f"support error={support_error:.3e} mm, shear={rec['shear_mm']:.3e} mm")
        out["meshes"].append(rec)
    target = HERE / "results" / f"model_checks_symmetric_{top_mode}.json"
    target.write_text(json.dumps(out, indent=1))
    log(f"wrote {target}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh-sizes", nargs="+", type=float, default=[2.5, 1.8, 1.2])
    p.add_argument("--equilibrium-meshes", nargs="+", type=float, default=[2.5, 1.8])
    p.add_argument("--ua", type=float, default=0.05)
    p.add_argument("--top-mode", choices=("shared", "free"), default="shared")
    args = p.parse_args()
    run(tuple(args.mesh_sizes), tuple(args.equilibrium_meshes), args.ua, args.top_mode)
