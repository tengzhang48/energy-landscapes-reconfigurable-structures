"""Released-landscape descent from the verified index-one zero-force state.

Released energy E(q), q = (x, un): the ActuatedLattice energy with the separation control free.
No term is added. Both signs of the saddle's negative mode are descended by the damped-Newton
trust-region method of ``landscape_newton.py``; each accepted state is stored. A converged end state is
classified with ``released.released_census`` (max|g| <= 2e-8 N, Sturm counts at -1e-9, 0, +1e-9 N/mm).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from branch_switch import _minimum_jacobian  # noqa: E402
from landscape_newton import trust_region_descent  # noqa: E402
from prepare_case import selected_model  # noqa: E402
from released import released_census  # noqa: E402

CASES = {
    0.8: dict(tag="t6full0p8a0p3", source="actuated_t6full0p8a0p3_ua4_branched_verified.npz"),
    0.5: dict(tag="t6full0p5a0p3", source="actuated_t6full0p5a0p3_s30_ua4_branched_verified.npz"),
}


class Released:
    """Released energy, gradient and exact sparse Hessian of one actuated system."""

    def __init__(self, local: float, model=None):
        """``model``: the seeded T6 model if already built; else it is made here (needs gmsh)."""
        case = CASES[local]
        self.local = local
        self.model = model if model is not None else selected_model("shared", -0.3, 2.0, local_size=local,
                                                                    element="T6")
        with np.load(HERE / "results" / f"preloaded_{case['tag']}_ua4.npz") as pre:
            self.system = self.model.actuated(pre["x"], 4.0)
        s = self.system
        self.n = s.n_free + 1
        self._mixed = jax.jit(lambda x, u: jax.jvp(lambda v: s._G(x, v), (u,), (1.0,))[1])
        self._second = jax.jit(lambda x, u: jax.jvp(lambda v: s._F(x, v), (u,), (1.0,))[1])
        top = self.model.top_control
        self.shear_index = int(np.flatnonzero(s.free_idx == 2 * top)[0])

    def split(self, q):
        q = np.asarray(q, dtype=np.float64)
        return q[:-1], float(q[-1])

    def energy(self, q):
        x, u = self.split(q)
        value = self.system.energy_of(x, u)
        return value if np.isfinite(value) else np.inf

    def gradient(self, q):
        x, u = self.split(q)
        return np.concatenate([np.asarray(self.system._G(jnp.asarray(x), u), dtype=np.float64),
                               [float(self.system._F(jnp.asarray(x), u))]])

    def hessian(self, q):
        """Same matrix as ActuatedLattice.released_hessian, with derivative columns compiled once."""
        x, u = self.split(q)
        H = self.system.hessian(x, u).tocsc()
        m = np.asarray(self._mixed(jnp.asarray(x), u), dtype=np.float64)
        e = float(self._second(jnp.asarray(x), u))
        K = sp.bmat([[H, sp.csc_matrix(m[:, None])],
                     [sp.csc_matrix(m[None, :]), sp.csc_matrix([[e]])]], format="csc")
        return ((K + K.T) * 0.5).tocsc()

    def jacobian_min(self, q):
        x, u = self.split(q)
        return _minimum_jacobian(self.model, self.system, x, u)

    def valid(self, q):
        try:
            J = self.jacobian_min(q)
        except Exception:
            return False
        return bool(np.isfinite(J) and J > 0)

    def shear(self, q):
        x, u = self.split(q)
        return self.system.shear(x, u)

    def census(self, q):
        x, u = self.split(q)
        return released_census(self.system, x, u)


def sha(q):
    return hashlib.sha256(np.asarray(q, dtype=np.float64).tobytes()).hexdigest()


def load_branch(local):
    with np.load(HERE / "results" / CASES[local]["source"]) as b:
        return {k: np.array(b[k]) for k in b.files}


def negative_mode(R, q):
    K = R.hessian(q)
    values, vectors = eigsh(K, k=4, sigma=0.0, which="LM", ncv=40, tol=1e-10)
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    if not values[0] < 0:
        raise RuntimeError(f"no negative eigenvalue near zero: {values}")
    mode = vectors[:, 0] / np.linalg.norm(vectors[:, 0])
    if mode[R.shear_index] < 0:      # orientation: + raises the top-plate shear u_s
        mode = -mode
    residual = float(np.max(np.abs(K @ mode - values[0] * mode)))
    return mode, values, residual


def run(args):
    out_dir = HERE / "results" / "landscape"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"descent_{CASES[args.local]['tag']}_ua4_{'plus' if args.sign > 0 else 'minus'}{args.suffix}"
    if stem.with_suffix(".json").exists() or stem.with_suffix(".npz").exists():
        raise FileExistsError(f"{stem} exists; choose a new --suffix")
    R = Released(args.local)
    branch = load_branch(args.local)
    q_A = np.concatenate([branch["x"][0], [branch["control"][0]]])
    q_S = np.concatenate([branch["x"][-1], [branch["control"][-1]]])
    g_S = R.gradient(q_S)
    if float(np.max(np.abs(g_S))) > 2e-8:
        raise RuntimeError("saddle source is not stationary")
    t0 = time.perf_counter()
    mode, values, residual = negative_mode(R, q_S)
    t_mode = time.perf_counter() - t0
    q0 = q_S + args.sign * args.kick * mode
    states = [q0.copy()]
    rows = [dict(step=-1, energy=R.energy(q0), max_grad=float(np.max(np.abs(R.gradient(q0)))),
                 separation=float(q0[-1]), shear=R.shear(q0))]

    def checkpoint():
        np.savez_compressed(stem.with_name(stem.name + "_checkpoint.npz"),
                            q=np.asarray(states), energy=np.array([r["energy"] for r in rows]),
                            separation=np.array([r["separation"] for r in rows]),
                            shear=np.array([r["shear"] for r in rows]))

    def callback(record, q):
        record = dict(record)
        record["separation"] = float(q[-1])
        record["shear"] = R.shear(q)
        rows.append(record)
        states.append(np.array(q, copy=True))
        if len(states) % 10 == 0:
            checkpoint()
        print("STEP " + json.dumps({k: record[k] for k in (
            "step", "energy", "max_grad", "step_norm", "sigma", "rho", "separation", "shear",
            "index_before", "seconds")}), flush=True)

    q, report, history = trust_region_descent(
        R.energy, R.gradient, R.hessian, q0, valid=R.valid, delta0=args.delta0,
        delta_max=args.delta_max, gtol=args.gtol, max_steps=args.max_steps,
        max_seconds=args.max_seconds, callback=callback)
    checkpoint()
    end = dict(energy_Nmm=R.energy(q), separation_mm=float(q[-1]), shear_mm=R.shear(q),
               max_full_gradient_N=float(np.max(np.abs(R.gradient(q)))),
               minimum_quadrature_J=R.jacobian_min(q), q_sha256=sha(q),
               distance_to_A_mm=float(np.linalg.norm(q - q_A)),
               distance_to_saddle_mm=float(np.linalg.norm(q - q_S)),
               path_length_mm=float(np.sum(np.linalg.norm(np.diff(np.asarray(states), axis=0), axis=1))))
    end["census"] = None
    if end["max_full_gradient_N"] <= 2e-8 and end["minimum_quadrature_J"] > 0:
        end["census"] = released_census(R.system, q[:-1], float(q[-1]))
    result = dict(
        commands=sys.argv, local_size_mm=args.local, ua_mm=4.0, element="T6", seed_amplitude_mm=-0.3,
        top_mode="shared", units="mm, N, N mm, N/mm", source=CASES[args.local]["source"],
        saddle=dict(q_sha256=sha(q_S), energy_Nmm=R.energy(q_S), separation_mm=float(q_S[-1]),
                    shear_mm=R.shear(q_S), max_full_gradient_N=float(np.max(np.abs(g_S))),
                    nearest_zero_eigenvalues_N_per_mm=values.tolist(),
                    negative_mode_residual_inf=residual, mode_seconds=t_mode,
                    mode_orientation="+ raises the top-plate shear u_s"),
        A=dict(q_sha256=sha(q_A), energy_Nmm=R.energy(q_A)),
        sign=args.sign, kick_norm_mm=args.kick, delta0_mm=args.delta0, delta_max_mm=args.delta_max,
        descent=report, end=end,
        method="trust-region damped Newton on released E(x,un), exact sparse Hessian; (K+sigma I)p=-g, "
               "K+sigma I positive definite by inertia, |p|<=delta (Euclidean), rho>=0.1 acceptance, "
               "positive T6 Jacobian required")
    np.savez_compressed(stem.with_suffix(".npz"), q=np.asarray(states),
                        energy=np.array([r["energy"] for r in rows]),
                        separation=np.array([r["separation"] for r in rows]),
                        shear=np.array([r["shear"] for r in rows]),
                        max_grad=np.array([r["max_grad"] for r in rows]),
                        mode=mode, q_saddle=q_S, q_A=q_A, q_end=q)
    stem.with_suffix(".json").write_text(json.dumps(dict(result, history=rows), indent=2,
                                                    allow_nan=False, default=float) + "\n")
    print(json.dumps(dict(descent=report, end=end), indent=2, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=float, choices=(0.8, 0.5), default=0.8)
    parser.add_argument("--sign", type=int, choices=(-1, 1), required=True)
    parser.add_argument("--kick", type=float, default=0.05)
    parser.add_argument("--delta0", type=float, default=0.5)
    parser.add_argument("--delta-max", type=float, default=5.0)
    parser.add_argument("--gtol", type=float, default=1e-10)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--max-seconds", type=float, default=3000.0)
    parser.add_argument("--suffix", default="")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
