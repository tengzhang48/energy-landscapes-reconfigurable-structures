"""Locate the first perfect-path bifurcation and export its lowest symmetric mode."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh, spsolve
from scipy.spatial import cKDTree

from reconfig.models.holey_lattice import HoleyLattice

HERE = Path(__file__).resolve().parent


def stationary(system, x0, ua, *, gtol=2e-9, max_iter=40):
    """Damped Newton stationarity solve; unlike energy minimisation this may remain unstable."""
    if not np.isfinite(system.energy_of(x0, ua)):
        raise RuntimeError(f"nonfinite starting energy for stationary solve at control={ua}")
    x = np.asarray(x0, float).copy()
    history = []
    for iteration in range(max_iter + 1):
        g = np.asarray(system._G(x, float(ua)), float)
        residual = float(np.max(np.abs(g)))
        history.append(residual)
        if residual <= gtol:
            return x, dict(converged=True, iterations=iteration, grad_max=residual, history=history)
        step = spsolve(system.hessian(x, ua).tocsc(), -g)
        norm = float(np.linalg.norm(g))
        accepted = False
        alpha = 1.0
        for _ in range(25):
            trial = x + alpha * step
            trial_g = np.asarray(system._G(trial, float(ua)), float)
            trial_energy = system.energy_of(trial, ua)
            if np.isfinite(trial_energy) and np.all(np.isfinite(trial_g)) and np.linalg.norm(trial_g) < norm:
                x = trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    g = np.asarray(system._G(x, float(ua)), float)
    return x, dict(converged=False, iterations=len(history) - 1,
                   grad_max=float(np.max(np.abs(g))), history=history)


def lowest_modes(system, x, ua, k=6):
    values, vectors = eigsh(system.hessian(x, ua).tocsc(), k=k, which="SA")
    order = np.argsort(values)
    return values[order], vectors[:, order]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-tag", default="sym_perfect_shared")
    parser.add_argument("--top-mode", default="shared")
    parser.add_argument("--mesh", type=float, default=2.5)
    parser.add_argument("--tag", default="shared")
    parser.add_argument("--bisections", type=int, default=14)
    args = parser.parse_args()

    model = HoleyLattice(args.mesh, top_mode=args.top_mode)
    path = np.load(HERE / "results" / f"compression_{args.source_tag}.npz")
    sweep = np.load(HERE / "results" / f"compression_{args.source_tag}_eigen.npz")
    eigenvalues = sweep["eigenvalues"][:, 0]
    crossing = next(i for i in range(len(eigenvalues) - 1)
                    if eigenvalues[i] >= 0 and eigenvalues[i + 1] < 0)
    ilo = int(sweep["indices"][crossing])
    ihi = int(sweep["indices"][crossing + 1])
    lo, hi = float(path["control"][ilo]), float(path["control"][ihi])
    xlo, xhi = path["x"][ilo], path["x"][ihi]
    print(f"bracket ua=[{lo:.12g},{hi:.12g}], lambda=[{eigenvalues[crossing]:.8g},{eigenvalues[crossing+1]:.8g}]", flush=True)

    cache = {}
    history = []

    def state(ua):
        fraction = (ua - lo) / (hi - lo)
        guess = (1 - fraction) * xlo + fraction * xhi
        x, solve = stationary(model, guess, ua)
        values, modes = lowest_modes(model, x, ua)
        cache[float(ua)] = (x, values, modes)
        row = dict(ua=float(ua), lowest_eigenvalue=float(values[0]), solve=solve,
                   eigenvalues=values.tolist())
        history.append(row)
        print(f"ua={ua:.12g} lambda0={values[0]:.10g} grad={solve['grad_max']:.3g}", flush=True)
        if not solve["converged"]:
            raise RuntimeError(f"bifurcation Newton did not converge at ua={ua}")
        return values[0]

    flo = state(lo)
    fhi = state(hi)
    if flo * fhi >= 0:
        raise RuntimeError(f"initial eigenvalue bracket does not change sign: {flo}, {fhi}")
    for _ in range(args.bisections):
        mid = 0.5 * (lo + hi)
        fm = state(mid)
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    ua = 0.5 * (lo + hi)
    state(ua)
    x, values, modes = cache[float(ua)]

    base = model.initial(0.0)
    reference = model.coordinates(base, 0.0)
    _, partner = cKDTree(model.mesh.X0).query(np.column_stack([-model.mesh.X0[:, 0], model.mesh.X0[:, 1]]))
    candidates = []
    for j in range(modes.shape[1]):
        variation = model.coordinates(base + modes[:, j], 0.0) - reference
        reflected = np.zeros_like(variation)
        reflected[partner, 0] = -variation[:, 0]
        reflected[partner, 1] = variation[:, 1]
        parity = float(np.sum(reflected * variation) / np.sum(variation * variation))
        if parity > 1 - 1e-6:
            candidates.append((j, variation, parity))
    if not candidates:
        raise RuntimeError("no exactly reflection-symmetric candidate among six critical modes")
    j, polarised, parity = candidates[0]

    prefix = HERE / "results" / f"bifurcation_{args.tag}"
    np.savez_compressed(prefix.with_suffix(".npz"), x=x, ua=ua, eigenvalues=values, reduced_modes=modes)
    seed_path = HERE / "results" / f"seed_{args.tag}_auto.npz"
    np.savez_compressed(seed_path, mode=polarised, source_control=ua, source_eigenvalue=values[j])
    report = dict(tag=args.tag, source_tag=args.source_tag, ua=float(ua), eigenvalues=values.tolist(),
                  grad_max=history[-1]["solve"]["grad_max"], bracket_iterations=args.bisections,
                  polarised_mode_index=j, polarised_mode_eigenvalue=float(values[j]),
                  polarised_mode_parity=parity,
                  max_seed_displacement_mm=float(np.max(np.linalg.norm(polarised, axis=1))),
                  seed_output=seed_path.name, evaluations=history)
    prefix.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "evaluations"}, indent=2))


if __name__ == "__main__":
    main()
