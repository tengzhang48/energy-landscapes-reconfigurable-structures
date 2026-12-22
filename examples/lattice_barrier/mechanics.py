"""Continuation, checkpointing, and eigenvalue utilities for the lattice example."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, spsolve

from observed_arclength import follow_sparse
from reconfig.models.holey_lattice import HoleyLattice


def polish(system, x0, control: float, *, gtol=2e-9, max_iter=25):
    """Newton-polish an equilibrium without requiring a positive-definite Hessian."""
    x = np.asarray(x0, float).copy()
    history = []
    for iteration in range(max_iter + 1):
        g = np.asarray(system._G(x, float(control)), float)
        grad_max = float(np.max(np.abs(g)))
        energy = system.energy_of(x, control)
        history.append(grad_max)
        if grad_max <= gtol:
            return x, dict(converged=True, iterations=iteration, grad_max=grad_max,
                           energy=energy, gradient_history=history)
        H = system.hessian(x, control)
        try:
            step = spsolve(H.tocsc(), -g)
        except RuntimeError:
            step = np.full_like(x, np.nan)
        if not np.all(np.isfinite(step)):
            break
        directional = float(g @ step)
        accepted = False
        alpha = 1.0
        for _ in range(25):
            trial = x + alpha * step
            trial_energy = system.energy_of(trial, control)
            if (np.isfinite(trial_energy) and
                    (trial_energy <= energy + 1e-4 * alpha * directional
                     if directional < 0 else trial_energy <= energy + 1e-14 * abs(energy) + 1e-14)):
                x = trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    g = np.asarray(system._G(x, float(control)), float)
    return x, dict(converged=False, iterations=len(history) - 1,
                   grad_max=float(np.max(np.abs(g))), energy=system.energy_of(x, control),
                   gradient_history=history)


def equilibrium_at(system, x0, control: float):
    start_energy = system.energy_of(x0, control)
    if not np.isfinite(start_energy):
        raise RuntimeError(f"nonfinite starting energy at control={control}")
    relaxed = system.relax(x0, control, gtol=2e-8, max_iter=30_000)
    if not np.isfinite(system.energy_of(relaxed.x, control)):
        raise RuntimeError(f"L-BFGS returned nonfinite energy at control={control}; "
                           f"start={start_energy}, solver_report={relaxed.energy}, iterations={relaxed.iterations}, "
                           f"message={relaxed.message}")
    x, newton = polish(system, relaxed.x, control)
    if not np.isfinite(system.energy_of(x, control)):
        raise RuntimeError(f"Newton polish returned nonfinite energy at control={control}; {newton}")
    return x, dict(lbfgs=dict(energy=relaxed.energy, grad_max=relaxed.grad_max,
                              iterations=relaxed.iterations, message=relaxed.message), newton=newton)


def _metrics(system, z, kind):
    x, control = z[:, :-1], z[:, -1]
    energy = np.array([system.energy_of(q, u) for q, u in zip(x, control)])
    grad = np.array([system.grad_max(q, u) for q, u in zip(x, control)])
    shear = np.array([system.shear(q, u) for q, u in zip(x, control)])
    reaction = np.array([system.axial_reaction(q, u) if kind == "compression" else system.reaction(q, u)
                         for q, u in zip(x, control)])
    return x, control, energy, grad, shear, reaction


def continue_curve(system, x0, control0: float, *, kind: str, stop_control: float,
                   output: Path, direction=1.0, ds=0.04, ds_max=0.12, max_steps=1200,
                   checkpoint_every=10, tol=2e-8, initial_tangent=None,
                   max_seconds=None, stop_at_reaction_zero=False):
    """Follow one equilibrium curve, retaining precision and explicit stop reasons.

    ``initial_tangent`` is in original (unscaled) coordinates, as returned by
    :func:`observed_arclength.follow_sparse`. It is needed across a control
    turning point; resetting it to increasing control can follow the other arc.
    The elapsed-time and zero-reaction stops are clean termination conditions,
    not claims that ``stop_control`` was reached.
    """
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds < 0):
        raise ValueError("max_seconds must be finite and nonnegative")
    n = system.n_free
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_name(output.stem + "_checkpoint.npz")
    z0 = np.concatenate([np.asarray(x0, float), [float(control0)]])
    g0 = np.asarray(system._G(z0[:-1], z0[-1]), float)
    if np.max(np.abs(g0)) > tol:
        raise ValueError(f"continuation start is not an equilibrium: max|g|={np.max(np.abs(g0)):.3g}")
    scale = np.concatenate([np.full(n, np.sqrt(n)), [1.0]])
    if initial_tangent is None:
        d = np.zeros(n + 1)
        d[-1] = float(direction)
    else:
        d = np.asarray(initial_tangent, dtype=float).copy()
        if d.shape != (n + 1,) or not np.all(np.isfinite(d)):
            raise ValueError(f"initial tangent must be a finite vector of length {n + 1}")
        if np.linalg.norm(d * scale) <= 0:
            raise ValueError("initial tangent has zero scaled length")
    n_jacobian = [0]
    time_limit_reached = [False]
    force_zero_reached = [False]

    def residual(z):
        return np.asarray(system._G(z[:-1], z[-1]), float)

    def jacobian(z):
        n_jacobian[0] += 1
        column = system.mixed_derivative(z[:-1], z[-1])
        return sp.hstack([system.hessian(z[:-1], z[-1]), sp.csc_matrix(column[:, None])]).tocsr()

    saved_z = [z0.copy()]
    saved_t = [np.zeros(n + 1)]
    inversion = [None]
    terminal_stop = [False]
    stop_reason = [None]
    saved_arc_steps = [0.0]

    def write_checkpoint(done=False):
        z = np.asarray(saved_z)
        x, controls, energy, grad, shear, reaction = _metrics(system, z, kind)
        # Continuation can resume near a singular pitch. Float32 coordinates
        # lose enough equilibrium precision to change the smallest modes.
        np.savez_compressed(checkpoint, x=np.asarray(x, dtype=np.float64), control=controls,
                            energy=energy, grad_max=grad, shear=shear, reaction=reaction,
                            tangent=np.asarray(saved_t, dtype=np.float64),
                            arc_step=np.asarray(saved_arc_steps, dtype=np.float64),
                            coordinate_precision=np.array("float64"),
                            complete=np.array(done), kind=kind)

    def record_step(z, tangent, step):
        saved_z.append(z.copy())
        saved_t.append(tangent.copy())
        saved_arc_steps.append(step)

    def stop(z, tangent):
        if not np.isfinite(system.energy_of(z[:-1], z[-1])):
            inversion[0] = (len(saved_z) - 1, float(z[-1]))
            write_checkpoint(done=False)
            return True
        # Keep JSON metadata Python-native even when the comparison is NumPy.
        done = bool(direction * (z[-1] - stop_control) >= 0)
        if done:
            stop_reason[0] = "stop_control"
        if (stop_at_reaction_zero and kind == "actuated" and len(saved_z) > 1
                and system.reaction(z[:-1], z[-1]) <= 0):
            done = True
            force_zero_reached[0] = True
            stop_reason[0] = "reaction_zero"
        if max_seconds is not None and time.time() - t0 >= max_seconds:
            done = True
            time_limit_reached[0] = True
            if stop_reason[0] is None:
                stop_reason[0] = "time_seconds"
        terminal_stop[0] = terminal_stop[0] or done
        if done or len(saved_z) % checkpoint_every == 0:
            write_checkpoint(done)
        return done

    t0 = time.time()
    curve = follow_sparse(residual, jacobian, z0, d, scale=scale, ds=ds, ds_max=ds_max,
                          max_steps=max_steps, tol=tol, xtol=2e-8, max_newton=10,
                          max_turn=25.0, stop=stop, accepted_step=record_step)
    # The library also returns the start and every accepted state. Prefer these
    # arrays over the checkpoint callback so no accepted point is lost.
    if len(saved_z) != len(curve.z):
        raise RuntimeError(f"checkpoint callback count {len(saved_z)} != curve count {len(curve.z)}")
    if (len(saved_arc_steps) != len(curve.z)
            or not np.allclose(saved_arc_steps[1:], curve.arc_steps, rtol=1e-15, atol=0)):
        raise RuntimeError("recorded arclength steps do not match the accepted curve")
    x, controls, energy, grad, shear, reaction = _metrics(system, curve.z, kind)
    if inversion[0] is not None or not np.all(np.isfinite(energy)):
        raise RuntimeError(f"continuation encountered triangle inversion at {inversion[0]}; "
                           f"checkpoint={checkpoint}, points={len(controls)}, message={curve.message}")
    arrays = dict(x=x, control=controls, energy=energy, grad_max=grad, shear=shear,
                  reaction=reaction, tangent=curve.t, arc_step=np.concatenate([[0.0], curve.arc_steps]))
    np.savez_compressed(output, **arrays)
    write_checkpoint(done=terminal_stop[0])
    summary = dict(kind=kind, output=output.name, controls=controls.tolist(),
                   message=curve.message, continuation_converged=curve.converged,
                   points=len(controls), n_residual=curve.n_residual, n_jacobian=curve.n_jacobian,
                   newton_iterations=curve.newton_iterations, max_grad=float(np.max(grad)),
                   energy_range=[float(np.min(energy)), float(np.max(energy))],
                   reaction_range=[float(np.min(reaction)), float(np.max(reaction))],
                   shear_range=[float(np.min(shear)), float(np.max(shear))], seconds=time.time() - t0,
                   requested_stop_control=float(stop_control),
                   terminal_stop_reached=terminal_stop[0],
                   stop_reason=stop_reason[0] if terminal_stop[0] else curve.message,
                   control_stop_reached=bool(direction * (controls[-1] - stop_control) >= 0),
                   force_zero_reached=force_zero_reached[0],
                   time_limit_seconds=max_seconds, time_limit_reached=time_limit_reached[0])
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return arrays, summary


def stationary_reaction_derivative(system, x, control: float) -> float:
    """Differentiate reaction along a fixed-control equilibrium branch.

    R=E_u, H q_u=-G_u, and R_u=E_uu+G_u dot q_u. The q_u
    sensitivity includes the constrained branch response; it is not merely the
    frozen-configuration derivative of E. This assumes H is solvable (away
    from a bifurcation/limit point).
    """
    import jax
    mixed = system.mixed_derivative(x, control)
    sensitivity = spsolve(system.hessian(x, control).tocsc(), -mixed)
    control_hessian = float(jax.grad(system._F, argnums=1)(np.asarray(x), float(control)))
    return control_hessian + float(mixed @ sensitivity)


def eigen_sweep(system, controls, xs, *, every=10, k=6):
    rows = []
    for i in list(range(0, len(controls), every)) + [len(controls) - 1]:
        if rows and i == rows[-1]["index"]:
            continue
        values, vectors = eigsh(system.hessian(xs[i], controls[i]).tocsc(), k=k, which="SA")
        order = np.argsort(values)
        rows.append(dict(index=i, control=float(controls[i]), eigenvalues=values[order].tolist(),
                         modes=vectors[:, order]))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Trace one global-compression path.")
    parser.add_argument("--mesh", type=float, default=2.5)
    parser.add_argument("--top-mode", choices=("shared", "free"), default="shared")
    parser.add_argument("--stop", type=float, default=5.7)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--ds", type=float, default=0.04)
    parser.add_argument("--ds-max", type=float, default=0.12)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--eig-every", type=int, default=10)
    parser.add_argument("--seed-mode", type=Path)
    parser.add_argument("--seed-amplitude", type=float, default=0.0)
    parser.add_argument("--seed-key", default="mode")
    parser.add_argument("--seed-sign", type=int, choices=(-1, 1), default=1)
    args = parser.parse_args()

    seed_mode = None if args.seed_mode is None else args.seed_sign * np.load(args.seed_mode)[args.seed_key]
    model = HoleyLattice(args.mesh, top_mode=args.top_mode, seed_mode=seed_mode,
                         seed_amplitude=args.seed_amplitude)
    output = args.out_dir / f"compression_{args.tag}.npz"
    arrays, summary = continue_curve(model, model.initial(0.0), 0.0, kind="compression",
                                     stop_control=args.stop, output=output, ds=args.ds,
                                     ds_max=args.ds_max, max_steps=args.max_steps)
    summary.update(mesh_size=args.mesh, top_mode=args.top_mode, seed_amplitude=args.seed_amplitude,
                   seed_mode_file=None if args.seed_mode is None else str(args.seed_mode), seed_key=args.seed_key,
                   seed_sign=args.seed_sign,
                   mu=model.mu, lam=model.lam, depth=model.depth,
                   load_top_reference=model.mesh.X0[model.load_top].tolist(),
                   load_bottom_reference=model.mesh.X0[model.load_bottom].tolist())
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("controls", "newton_iterations")}, indent=2))
    modes = eigen_sweep(model, arrays["control"], arrays["x"], every=args.eig_every)
    eig_path = args.out_dir / f"compression_{args.tag}_eigen.npz"
    np.savez_compressed(eig_path,
                        indices=np.array([r["index"] for r in modes]),
                        control=np.array([r["control"] for r in modes]),
                        eigenvalues=np.array([r["eigenvalues"] for r in modes]),
                        modes=np.array([r["modes"] for r in modes]))
    for row in modes:
        print(f"ua={row['control']:.8f} eig={np.array2string(np.array(row['eigenvalues']), precision=6)}")


if __name__ == "__main__":
    main()
