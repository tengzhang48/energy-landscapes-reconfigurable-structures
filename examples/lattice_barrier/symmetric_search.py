"""Search symmetric equilibria without allowing the shear instability to divert minimisation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from reconfig.jax import minimize
from reconfig.models.holey_lattice import HoleyLattice

from locate_bifurcation import lowest_modes

HERE = Path(__file__).resolve().parent


class SymmetricEnergy:
    def __init__(self, model):
        self.model = model
        partner = cKDTree(model.mesh.X0).query(np.column_stack([-model.mesh.X0[:, 0], model.mesh.X0[:, 1]]))[1]
        self.partner = jnp.asarray(partner)
        self.sign = jnp.asarray(np.array([-1.0, 1.0]))

        def energy(x, ua):
            xc = model._xc0.at[model._top_fixed_pos].add(model._top_y_offset - ua)
            X = model._X0.at[model._fi].set(x).at[model._ci].set(xc)
            if model.top_mode == "shared":
                X = X.at[model._top_x_dofs].set(X[model._top_control_dof] + model._top_x_offsets)
            X = X.reshape(-1, 2)
            X = 0.5 * (X + X[self.partner] * self.sign)
            return model.full_energy(X)

        self.energy = energy
        self._E = jax.jit(energy)
        self._G = jax.jit(jax.grad(energy, argnums=0))
        self._H = jax.jit(jax.hessian(energy, argnums=0))

    def relax(self, x0, ua, gtol=2e-8, max_iter=50_000):
        result = minimize(self.energy, jnp.asarray(x0), args=(float(ua),), gtol=gtol,
                          max_step=0.05, max_iter=max_iter)
        return result

    def values(self, x, ua):
        eigenvalues = np.linalg.eigvalsh(np.asarray(self._H(x, float(ua))))
        nonzero = eigenvalues[np.abs(eigenvalues) > 1e-8]
        return eigenvalues, nonzero


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ua", type=float, default=4.0)
    parser.add_argument("--mesh", type=float, default=2.5)
    parser.add_argument("--mode-index", type=int, default=2)
    parser.add_argument("--amplitudes", nargs="+", type=float, default=(1.0, 4.0, 8.0))
    parser.add_argument("--tag", default="m2")
    args = parser.parse_args()

    model = HoleyLattice(args.mesh, top_mode="shared")
    symmetric = SymmetricEnergy(model)
    trial = np.load(HERE / "results" / "polarised_trial_m2_a0p25.npz")
    fundamental = trial["fundamental"]
    fundamental_profile = trial["fundamental_profile"]
    uniform = model.coordinates(fundamental, args.ua) - fundamental_profile
    bif = np.load(HERE / "results" / "bifurcation_shared.npz")
    reduced = bif["reduced_modes"][:, args.mode_index]
    base = model.initial(0.0)
    mode = model.coordinates(base + reduced, 0.0) - model.coordinates(base, 0.0)
    mode /= np.max(np.linalg.norm(mode, axis=1))
    launch = mode.ravel()[model.free_idx]
    records = []

    for amplitude in args.amplitudes:
        tag = f"{args.tag}_a{amplitude:g}".replace(".", "p")
        result = symmetric.relax(fundamental + amplitude * launch, args.ua)
        x = np.asarray(result.x)
        full_values = lowest_modes(model, x, args.ua)[0]
        dense_values, nonzero = symmetric.values(x, args.ua)
        X = model.coordinates(x, args.ua)
        profile = X - uniform
        record = dict(tag=tag, amplitude=amplitude, mode_index=args.mode_index, ua=args.ua,
                      energy=float(result.energy), grad_max_projected=float(result.grad_max),
                      grad_max_full=model.grad_max(x, args.ua), iterations=int(result.iterations),
                      message=result.message, shear=model.shear(x, args.ua),
                      full_eigenvalues=full_values.tolist(),
                      constrained_nonzero_eigenvalues=nonzero[:12].tolist(),
                      n_constrained_zero=int(np.sum(np.abs(dense_values) <= 1e-8)),
                      profile_rms_from_fundamental=float(np.sqrt(np.mean((profile - fundamental_profile) ** 2))),
                      central_opening=float(X[model.load_top, 1] - X[model.load_bottom, 1]))
        output = HERE / "results" / f"symmetric_trial_{tag}.npz"
        np.savez_compressed(output, x=x, ua=args.ua, profile=profile, mode=mode, eigenvalues=full_values)
        output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
        print(json.dumps(record, indent=2), flush=True)
    (HERE / "results" / f"symmetric_trials_{args.tag}.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
