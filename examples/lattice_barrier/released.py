"""Independent free-control Hessian census at a saved zero-force state."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh

from actuate import preloaded_path
from prepare_case import selected_model
from reconfig.jax.hessian import count_below

HERE = Path(__file__).resolve().parent


def released_census(system, x, un: float, tolerance: float = 1e-9):
    """Measure the whole released Hessian inertia around zero.

    Sturm counts at both sides of zero distinguish a clearly index-k state
    from one with an eigenvalue inside the declared numerical tolerance.
    The sparse exact-Hessian assembly is independently dense-AD tested in
    ``tests/test_holey_lattice.py``.
    """
    if not 0 < tolerance < 0.01:
        raise ValueError("the Hessian census tolerance must be in (0, .01) N/mm")
    x = np.asarray(x)
    if x.dtype != np.float64 or x.ndim != 1 or x.size != system.n_free:
        raise ValueError("released stability analysis requires the original float64 equilibrium coordinates")
    if not np.all(np.isfinite(x)):
        raise ValueError("released stability analysis requires finite coordinates")
    gradient = np.asarray(system._G(x, float(un)), dtype=np.float64)
    reaction = float(system._F(x, float(un)))
    full_gradient = np.concatenate([gradient, [reaction]])
    if not np.all(np.isfinite(full_gradient)):
        raise ValueError("released equilibrium has a nonfinite gradient")
    maximum_gradient = float(np.max(np.abs(full_gradient)))
    if maximum_gradient > 2e-8:
        raise ValueError(f"released equilibrium max|g| exceeds the continuation tolerance: {maximum_gradient}")

    K = system.released_hessian(x, un).tocsc()
    if not np.all(np.isfinite(K.data)):
        raise ValueError("released Hessian contains a nonfinite value")
    shifts = [-float(tolerance), 0.0, float(tolerance)]
    counts = [count_below(K, shift) for shift in shifts]
    at_minus, at_zero, at_plus = counts
    if K.shape[0] <= 20:
        method = "numpy.linalg.eigvalsh of the coupled dense Hessian"
        values = np.linalg.eigvalsh(K.toarray())[:4]
    else:
        method = "eigsh(coupled K, k=4, sigma=0, which='LM', ncv=40, tol=1e-10); paired whole inertia counts govern classification"
        values = eigsh(K, k=4, sigma=0.0, which="LM", ncv=40, tol=1e-10)[0]
    values = np.sort(np.asarray(values, dtype=np.float64))
    resolved = at_minus == at_plus
    classification = "near_singular_or_unresolved_in_declared_tolerance"
    if resolved:
        classification = {
            0: "released_local_minimum_at_Hessian_tolerance",
            1: "released_index_one_saddle_at_Hessian_tolerance",
        }.get(at_zero, f"released_index_{at_zero}_saddle_at_Hessian_tolerance")
    return dict(
        n_free_q=int(system.n_free), n_free_after_releasing_control=int(system.n_free + 1),
        control_mm=float(un), reaction_N=reaction,
        maximum_unforced_gradient_N=maximum_gradient,
        Hessian_dtype=str(K.dtype), Hessian_nnz=int(K.nnz),
        tolerance_N_per_mm=float(tolerance), shifts_N_per_mm=shifts,
        negatives_below_shift=counts,
        whole_negative_index_at_zero_shift=at_zero,
        eigenvalues_unresolved_inside_minus_plus_tolerance=int(at_plus - at_minus),
        nearest_zero_eigenvalues_N_per_mm=values.tolist(), eigen_method=method,
        released_classification=classification, classification_resolved=resolved,
        interpretation=(
            "Actuation is released: the scalar un is a free unknown stationary at _F=0. "
            "The counts apply to the whole reduced, unforced space, including shared-top-X and lower-load-Y coupling; "
            "positive local definiteness is not a global-minimum or NEB-endpoint certificate."))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ua", type=float, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--preload-tag", help="preload input stem, when different from the analysis tag")
    parser.add_argument("--source", help="saved branch NPZ; a relative name is resolved under results/")
    parser.add_argument("--output-tag", help="analysis output stem; defaults to tag")
    parser.add_argument("--top-mode", default="shared")
    parser.add_argument("--amplitude", type=float, default=-0.3)
    parser.add_argument("--mesh", type=float, default=2.0)
    parser.add_argument("--local-size", type=float, default=0.8)
    parser.add_argument("--element", default="T6", choices=("T3", "T6"))
    parser.add_argument("--eigenvalue-tolerance", type=float, default=1e-9)
    args = parser.parse_args()

    model = selected_model(args.top_mode, args.amplitude, args.mesh,
                           local_size=args.local_size, element=args.element)
    base = HERE / "results"
    pre = np.load(preloaded_path(args, base))
    system = model.actuated(pre["x"], args.ua)
    tag = args.output_tag or args.tag
    source = Path(args.source or f"actuated_{tag}_ua{args.ua:g}_branched_verified.npz")
    if not source.is_absolute():
        source = base / source
    with np.load(source, allow_pickle=False) as curve:
        un = float(curve["control"][-1])
        x = np.asarray(curve["x"][-1])
    from branch_switch import _minimum_jacobian
    jacobian = _minimum_jacobian(model, system, x, un)
    if not np.isfinite(jacobian) or jacobian <= 0:
        raise ValueError(f"nonpositive/nonfinite released-state deformation Jacobian: {jacobian}")
    report = released_census(system, x, un, args.eigenvalue_tolerance)
    report.update(
        commands=sys.argv, units="mm, N, N mm, N/mm", source=source.name,
        element=model.element, local_size_mm=args.local_size, ua_mm=args.ua,
        seed_amplitude_mm=args.amplitude, top_mode=model.top_mode,
        energy_Nmm=system.energy_of(x, un), shear_mm=system.shear(x, un),
        minimum_quadrature_J_or_doubled_area=jacobian,
        q_sha256=hashlib.sha256(np.concatenate([x, [un]]).tobytes()).hexdigest())
    output = base / f"released_{tag}_ua{args.ua:g}.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
