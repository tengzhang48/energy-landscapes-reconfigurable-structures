"""Equal-arclength string on the joined-tip constraint manifold."""
import jax
import jax.numpy as jnp
import numpy as np


def constrained_string(pair, endpoints, midpoints, seed, images=23, iterations=1600):
    energy = jax.jit(jax.vmap(pair.energy))
    grad = jax.vmap(pair.grad)
    jac = jax.vmap(pair.jac)
    closure = jax.vmap(pair.closure)

    def lift(J, rhs):
        multiplier = jnp.linalg.solve(J @ J.swapaxes(-1, -2), rhs[..., None])
        return (J.swapaxes(-1, -2) @ multiplier)[..., 0]

    @jax.jit
    def project(x):
        for _ in range(3):
            x = x - lift(jac(x), closure(x))
        return x

    @jax.jit
    def step(x, time_step):
        tangent = jnp.gradient(x, axis=0)
        J = jac(x)
        tangent = tangent - lift(J, jnp.einsum("bij,bj->bi", J, tangent))
        tangent = tangent / jnp.linalg.norm(tangent, axis=-1, keepdims=True)
        g = grad(x)
        g = g - lift(J, jnp.einsum("bij,bj->bi", J, g))
        normal = g - jnp.sum(g * tangent, axis=-1, keepdims=True) * tangent
        trial = x.at[1:-1].add(-time_step * normal[1:-1])
        return trial, jnp.linalg.norm(normal[1:-1], axis=1).max()

    def respacing(x):
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        space = np.linspace(0., length[-1], images)
        return np.vstack([np.interp(space, length, column) for column in x.T]).T

    control = np.stack([endpoints[0], *midpoints, endpoints[1]], axis=0)
    x = respacing(control)
    rng = np.random.default_rng(seed)
    offset = rng.normal(size=(2, pair.n, 3))
    envelope = np.sin(np.pi * np.linspace(0., 1., images))
    x[1:-1] += 0.055 * envelope[1:-1, None] * offset.ravel()[None, :]
    x = project(x)
    # The largest eigenvalue of linearized discrete bending scales with
    # 4*n*Istrong/Iweak. Leave a margin for projection and resampling.
    from arm_pair import section
    weak, strong, _ = section()
    dt = weak / (5 * pair.n * strong)
    residual = np.inf
    for i in range(iterations):
        trial, residual = step(x, dt)
        x = project(respacing(np.asarray(trial)))
        if i % 60 == 0 and residual < 1e-5:
            break
    energies = np.asarray(energy(x))
    candidates = []
    for k in range(1, images - 1):
        if energies[k] > energies[k - 1] and energies[k] > energies[k + 1]:
            q, lam = pair.equilibrium(np.asarray(x[k]))
            s = pair.describe(q, lam, 1000 * seed + k)
            s["seed_energy_scaled"] = float(energies[k])
            if s["closure_mm"] < 1e-7 and s["kkt_inf"] < 1e-7:
                candidates.append(s)
    path = np.column_stack([np.asarray(jax.vmap(pair.tip)(x)) * pair.length, energies])
    return candidates, path, {
        "seed": seed, "iterations": i + 1, "gradient_evaluations": (i + 1) * images,
        "peak_energy": float(energies.max()), "normal_residual": float(residual),
        "time_step": float(dt), "converged": bool(residual < 1e-5),
        "max_closure": float(np.linalg.norm(closure(x), axis=1).max()),
    }
