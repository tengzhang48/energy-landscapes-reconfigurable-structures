"""Three-dimensional anisotropic rod limit for one arm of the swimmer.

Two rods, flat clamped roots, common tip coordinate and free relative tip
rotation. There are no actuator or frame constraints. Bending and torsion
are normalized by the weak-axis EI, which avoids assuming a modulus.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq, minimize, root

from reconfig.models.bpm_rod import qconj, qmul, qnormalize, qrot


jax.config.update("jax_enable_x64", True)
WIDTH_MM = 2.5
THICKNESS_MM = 0.55
GAP_MM = 18.0
BASE_MM = GAP_MM + WIDTH_MM
HERE = Path(__file__).resolve().parent


def section(w=WIDTH_MM, t=THICKNESS_MM, terms=100):
    odd = np.arange(1, 2 * terms, 2, dtype=float)
    weak = w * t ** 3 / 12
    strong = t * w ** 3 / 12
    torsion = (w * t ** 3 / 3 *
               (1 - 192 * t / (np.pi ** 5 * w) *
                np.sum(np.tanh(odd * np.pi * w / (2 * t)) / odd ** 5)))
    return weak, strong, torsion


def operators(n, length_mm, shear_ratio, base_mm=BASE_MM):
    weak, strong, torsion = section()
    # The reference centerline is e_x, the thickness direction is e_z,
    # and the wide direction is e_y. Energies are in E*I_weak/L.
    stiffness = jnp.array([shear_ratio * torsion / weak, 1.0, strong / weak])
    separation = base_mm / length_mm

    def rotations(parameters):
        cayley = parameters.reshape(2, n, 3)
        # Cayley rotation vector (equal to rotation vector to first order).
        relative = qnormalize(jnp.concatenate([jnp.ones((2, n, 1)), cayley / 2], axis=2))
        origin = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (2, 1, 4))
        return jnp.concatenate([origin, relative], axis=1)

    @jax.jit
    def geometry(parameters):
        frames = rotations(parameters)
        mid = qnormalize(frames[:, :-1] + frames[:, 1:])
        tangents = qrot(mid, jnp.broadcast_to(jnp.array([1., 0., 0.]), (2, n, 3)))
        roots = jnp.array([[0., -separation / 2, 0.], [0., separation / 2, 0.]])
        local = jnp.concatenate([jnp.zeros((2, 1, 3)), jnp.cumsum(tangents / n, axis=1)], axis=1)
        return local + roots[:, None]

    @jax.jit
    def energy(parameters):
        frames = rotations(parameters)
        relative = qmul(qconj(frames[:, :-1]), frames[:, 1:])
        return 2 * n * jnp.sum(stiffness * relative[:, :, 1:] ** 2)

    @jax.jit
    def closure(parameters):
        ends = geometry(parameters)[:, -1]
        return ends[0] - ends[1]

    return energy, geometry, closure


def circular_guess(n, separation):
    midpoint = (np.arange(n) + 0.5) / n
    arc = brentq(lambda a: np.mean(np.sin(a * midpoint)) - separation / 2, 0.0, 1.5)
    theta = arc * np.arange(1, n + 1) / n
    cayley = np.zeros((2, n, 3))
    cayley[0, :, 2] = 2 * np.tan(theta / 2)
    cayley[1, :, 2] = -cayley[0, :, 2]
    return cayley


class Pair:
    def __init__(self, n, length, ratio, base_mm=BASE_MM):
        self.n, self.length, self.ratio, self.base_mm = n, length, ratio, base_mm
        self.energy, self.geometry, self.closure = operators(n, length, ratio, base_mm)
        self.grad = jax.jit(jax.grad(self.energy))
        self.jac = jax.jit(jax.jacfwd(self.closure))
        self.hessian = jax.jit(jax.hessian(
            lambda q, lag: self.energy(q) + jnp.dot(lag, self.closure(q)), 0))
        self.tip = jax.jit(lambda q: jnp.mean(self.geometry(q)[:, -1, 2]))
        self.tip_grad = jax.jit(jax.grad(self.tip))
        self.guess = circular_guess(n, base_mm / length)

    def seeded(self, seed):
        initial = self.guess.copy()
        if seed:
            rng = np.random.default_rng(abs(seed))
            amplitude = np.sin(np.linspace(0, np.pi / 2, self.n + 1)[1:])
            initial[:, :, 1] += np.sign(seed) * 0.6 * amplitude
            initial[:, :, :2] += rng.normal(scale=0.06, size=(2, self.n, 2))
        return initial.ravel()

    def minimize(self, initial, height_mm=None):
        fun, jac = self.closure, self.jac
        if height_mm is not None:
            def fun(q):
                return np.r_[self.closure(q), self.tip(q) - height_mm / self.length]

            def jac(q):
                return np.vstack([self.jac(q), self.tip_grad(q)])

        result = minimize(self.energy, initial, jac=self.grad,
                          constraints={"type": "eq", "fun": fun, "jac": jac},
                          method="SLSQP", options={"ftol": 1e-12, "maxiter": 450})
        return result

    def equilibrium(self, initial):
        q = initial
        lag = np.linalg.lstsq(self.jac(q).T, -self.grad(q), rcond=None)[0]

        def kkt(state):
            q, multiplier = state[:-3], state[-3:]
            return np.concatenate([self.grad(q) + self.jac(q).T @ multiplier,
                                   self.closure(q)])

        def kkt_jac(state):
            q, multiplier = state[:-3], state[-3:]
            dq = np.asarray(self.jac(q))
            return np.block([[self.hessian(q, multiplier), dq.T], [dq, np.zeros((3, 3))]])

        start = np.r_[q, lag]
        trial = root(kkt, start, jac=kkt_jac, tol=1e-9)
        answer = trial.x if np.linalg.norm(kkt(trial.x)) < np.linalg.norm(kkt(start)) else start
        return answer[:-3], answer[-3:]

    def describe(self, q, lag, seed):
        residual = np.linalg.norm(self.grad(q) + self.jac(q).T @ lag, ord=np.inf)
        tangent = null_space(self.jac(q))
        eig, modes = np.linalg.eigh(tangent.T @ self.hessian(q, lag) @ tangent)
        coordinates = self.length * np.asarray(self.geometry(q))
        return {"elements": self.n, "length_mm": self.length, "G_over_E": self.ratio,
                "seed": seed, "root_separation_mm": self.base_mm,
                "energy_scaled": float(self.energy(q)), "eigmin_scaled": float(eig[0]),
                "index": int(np.sum(eig < -1e-7)), "kkt_inf": float(residual),
                "closure_mm": float(self.length * np.linalg.norm(self.closure(q))),
                "tip_x_mm": float(np.mean(coordinates[:, -1, 0])),
                "tip_z_mm": float(np.mean(coordinates[:, -1, 2])),
                "coords_mm": coordinates, "dofs": q, "mode": tangent @ modes[:, 0]}

    def project_to_join(self, q):
        for _ in range(5):
            closure = self.closure(q)
            if np.linalg.norm(closure) < 1e-12:
                break
            jac = self.jac(q)
            q = q - jac.T @ np.linalg.solve(jac @ jac.T, closure)
        return q

    def downhill(self, initial):
        q = self.project_to_join(initial)
        path = [(float(self.tip(q) * self.length), float(self.energy(q)))]
        step = 0.1
        for _ in range(1200):
            gradient = self.grad(q)
            jac = self.jac(q)
            descent = -gradient + jac.T @ np.linalg.solve(jac @ jac.T, jac @ gradient)
            norm = np.linalg.norm(descent)
            if norm < 2e-7 or step < 1e-8:
                break
            old_energy = self.energy(q)
            candidate = self.project_to_join(q + step * descent)
            if self.energy(candidate) <= old_energy - 0.1 * step * norm ** 2:
                q = candidate
                path.append((float(self.tip(q) * self.length), float(self.energy(q))))
                step = min(0.3, step * 1.25)
            else:
                step *= 0.5
        return np.asarray(path)


def pair_model(n, length, ratio, seeds=(0, 1, 2), base_mm=BASE_MM):
    pair = Pair(n, length, ratio, base_mm)
    return [pair.describe(*pair.equilibrium(pair.minimize(pair.seeded(seed)).x), seed)
            for seed in seeds]


def pair_transition(n, samples=21, with_string=True):
    from arm_string import constrained_string
    pair = Pair(n, 45.0, 0.4)
    planar = pair.describe(*pair.equilibrium(pair.seeded(0)), 0)
    end_states = []
    for seed in (-1, 2):
        end_states.append(pair.describe(*pair.equilibrium(pair.minimize(pair.seeded(seed)).x), seed))

    levels = np.linspace(end_states[1]["tip_z_mm"], end_states[0]["tip_z_mm"], samples)
    jobs = [(end_states[1], levels), (end_states[0], levels[::-1])]
    candidate_points = []
    branches = []
    for state, heights in jobs:
        q = state["dofs"]
        branch = []
        for height in heights:
            result = pair.minimize(q, float(height))
            q = result.x
            closure_error = np.linalg.norm(pair.closure(q))
            error = abs(pair.tip(q) * pair.length - height)
            gradient = pair.grad(q)
            j = np.vstack([pair.jac(q), pair.tip_grad(q)])
            lag, *_ = np.linalg.lstsq(j.T, -gradient, rcond=None)
            residual = np.linalg.norm(gradient + j.T @ lag, ord=np.inf)
            branch.append({"height": float(height), "energy": float(result.fun),
                           "closure_error": float(closure_error),
                           "target_error": float(error), "residual": float(residual),
                           "iterations": int(result.nit),
                           "gradient_evaluations": int(result.njev)})
            candidate_points.append((float(result.fun), q.copy()))
        branches.append(branch)
    potential_saddles = []
    string_trials = []
    if with_string:
        endpoints = [s["dofs"] for s in end_states[::-1]]
        midpoint = [candidate_points[samples // 2][1], candidate_points[samples + samples // 2][1]]
        for seed in (2, 3):
            stations, trajectory, status = constrained_string(pair, endpoints, midpoint, seed,
                                                              images=23, iterations=1500)
            status["stations"] = [{"index": item["index"], "energy_scaled": item["energy_scaled"],
                                   "kkt_inf": item["kkt_inf"]} for item in stations]
            string_trials.append((status, trajectory))
            for s in stations:
                if not any(np.linalg.norm(p["coords_mm"] - s["coords_mm"]) < 1e-5
                           for p in potential_saddles):
                    potential_saddles.append(s)
    for branch in np.array_split(np.arange(2 * samples), 2):
        indices = [j for j in branch[1:-1] if candidate_points[j][0] >=
                   max(candidate_points[j - 1][0], candidate_points[j + 1][0])]
        for j in indices:
            seed_energy, q = candidate_points[j]
            s = pair.describe(*pair.equilibrium(q), int(j))
            if s["kkt_inf"] < 1e-7 and s["closure_mm"] < 1e-7:
                s["seed_energy_scaled"] = seed_energy
                if not any(np.linalg.norm(p["coords_mm"] - s["coords_mm"]) < 1e-5
                           for p in potential_saddles):
                    potential_saddles.append(s)
    descents = []
    for state in potential_saddles:
        if state["index"] == 1:
            out = [pair.downhill(state["dofs"] + sign * 0.04 * state["mode"])
                   for sign in (-1, 1)]
            descents.append((state["seed"], out))
    return end_states + [planar], potential_saddles, branches, descents, string_trials


def analytical_checks(n):
    length = 45.0
    ratio = 0.4
    energy, geometry, closure = operators(n, length, ratio, base_mm=0.0)
    a = 0.6
    phi = np.linspace(a / n, a, n)
    q = np.zeros((2, n, 3))
    q[:, :, 1] = 2 * np.tan(phi / 2)
    end = np.asarray(geometry(q.ravel()))[0, -1]
    exact = np.array([np.sin(a) / a, 0.0, -(1 - np.cos(a)) / a])
    # Symmetric constant weak/strong-axis bends and pure twist are exact
    # continuum strain fields. Discrete references converge as O(ds^2).
    bend = float(energy(q.ravel()))
    q[:, :, 1] = 0.0
    q[:, :, 2] = 2 * np.tan(phi / 2)
    strong_bend = float(energy(q.ravel()))
    q[:, :, 2] = 0.0
    q[:, :, 0] = 2 * np.tan(phi / 2)
    twist = float(energy(q.ravel()))
    weak, strong, torsion = section()
    return {"elements": n, "arc_error": float(np.linalg.norm(end - exact)),
            "bend": bend, "bend_exact": a ** 2, "twist": twist,
            "strong_bend": strong_bend, "strong_bend_exact": a ** 2 * strong / weak,
            "twist_exact": a ** 2 * ratio * torsion / weak,
            "straight_tip_error": float(np.abs(np.asarray(geometry(np.zeros(6 * n)))[:, -1, 0] - 1).max()),
            "straight_energy": float(energy(np.zeros(6 * n))),
            "twisting_tip_mismatch": float(np.linalg.norm(closure(q.ravel())))}


if __name__ == "__main__":
    from pprint import pprint

    for n in (8, 16, 32):
        pprint(analytical_checks(n))
    for station in pair_model(12, 45.0, 0.4, seeds=(0, -1, 2, 3)):
        pprint({key: val for key, val in station.items() if key not in ("coords_mm", "mode", "dofs")})
