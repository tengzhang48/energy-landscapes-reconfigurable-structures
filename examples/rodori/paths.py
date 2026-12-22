"""Branch switching, constrained relaxation, and one-dimensional controls."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import null_space, eigh, cholesky, solve_triangular
from scipy.optimize import brentq, minimize, root

from reconfig.arclength import follow_sparse
from rod import elastic, geometry


@jax.jit
def augmented_energy(rotation, force_z, material, end_rotation, reference):
    _, t, _ = geometry(rotation, end_rotation, reference)
    stretch = -force_z * t[:, 2] / material[2]
    energy, end = elastic(rotation, stretch, material, end_rotation, reference)
    return energy + force_z * end[2]


energy_gradient = jax.jit(jax.value_and_grad(augmented_energy))


@jax.jit
def end_position(rotation, force_z, material, end_rotation, reference):
    _, t, _ = geometry(rotation, end_rotation, reference)
    stretch = -force_z * t[:, 2] / material[2]
    return jnp.mean(t * (1 + stretch[:, None]), axis=0)


end_jacobian = jax.jit(jax.jacfwd(end_position))


def relax(rod, rotation, *, shortening=None, force=None):
    """Minimize in inextensible coordinates, then correct to small axial elasticity."""
    force_z = 0. if force is None else force
    args = (force_z, rod.parameters, rod.end_rotation, rod.reference)
    target = rod.end_xy if shortening is None else np.r_[rod.end_xy, 1-shortening]
    dimensions = slice(None, len(target))
    # Scale the rotation coordinates by the straight rod's bending/twist
    # stiffness to reduce high-frequency modes in the optimizer.
    diagonal = 2 * np.eye(rod.n - 1)
    offdiag = np.eye(rod.n - 1, k=1)
    baseline = rod.n * np.kron(diagonal - offdiag - offdiag.T, np.diag(np.r_[1., rod.parameters[:2]]))
    factor = cholesky(baseline)
    transform = solve_triangular(factor, np.eye(len(rotation)))

    def objective(x):
        value, gradient = energy_gradient(transform @ x, *args)
        return float(value), transform.T @ np.asarray(gradient)

    constraint = {"type": "eq",
                  "fun": lambda x: np.asarray(end_position(transform @ x, *args))[dimensions] - target,
                  "jac": lambda x: np.asarray(end_jacobian(transform @ x, *args))[dimensions] @ transform}
    out = minimize(objective, factor @ rotation, jac=True, method="SLSQP", constraints=constraint,
                   options={"ftol": 4e-12, "maxiter": 500})
    err = np.linalg.norm(constraint["fun"](out.x), ord=np.inf)
    if err > 1e-3:
        raise RuntimeError(f"relaxation failed: {out.message}; endpoint residual {err:.3g}")
    multiplier = np.linalg.lstsq(constraint["jac"](out.x).T, -out.jac, rcond=None)[0]
    x = transform @ out.x
    end_z = float(end_position(x, *args)[2])
    if shortening is None:
        answer = rod.at_force(np.r_[x, multiplier, force_z, 1 - end_z], force_z)
    else:
        answer = rod.at_shortening(np.r_[x, multiplier, shortening], shortening)
    return answer, int(out.nfev)


def follow(rod, start, direction, *, step=.15, steps=230, stop=None):
    return follow_sparse(rod.residual, rod.jacobian, start, direction, scale=rod.scale,
                         ds=.45 * step, ds_max=step, max_steps=steps, tol=1e-9, stop=stop)


def planar(rod, sign, *, step=.14):
    z = rod.planar_seed(sign * .18)
    return follow(rod, z, np.r_[np.zeros(rod.size), 1.], step=step,
                  stop=lambda z, t: z[-1] > .992)


def soft_mode(rod, z):
    scale = rod.scale[:-1]
    hess = rod.jacobian(z)[:, :-1] * scale[:, None] * scale[None, :]
    values, vectors = eigh(hess, subset_by_index=(3, 3))
    return float(values[0]), vectors[:, 0] * scale


def onset(rod, curve):
    values = [soft_mode(rod, z)[0] for z in curve.z]
    indices = np.flatnonzero(np.diff(np.sign(values)))
    if len(indices) == 0:
        raise RuntimeError("no secondary bifurcation on planar branch")
    i = indices[0]
    base = curve.z[i]
    solve = lambda shortening: rod.at_shortening(base, shortening)
    critical = brentq(lambda d: soft_mode(rod, solve(d))[0], base[-1], curve.z[i+1, -1], xtol=1e-12)
    return solve(critical)


def switch(rod, critical, amplitude=.06):
    _, mode = soft_mode(rod, critical)
    scaled_mode = np.r_[mode, 0.] / rod.scale
    def residual(z):
        return np.r_[rod.residual(z * rod.scale), scaled_mode @ (z - critical / rod.scale) - amplitude]
    def jacobian(z):
        return np.vstack((rod.jacobian(z * rod.scale) * rod.scale, scaled_mode))
    z_start = critical / rod.scale + amplitude * scaled_mode
    result = root(residual, z_start, jac=jacobian, options={"xtol": 1e-10})
    if np.linalg.norm(residual(result.x), ord=np.inf) > 1e-9:
        raise RuntimeError("nonplanar branch switch failed")
    return result.x * rod.scale


def fixed_control_tangent(rod, z, force=None):
    """Uncondensed rotation+stretch Hessian projected onto endpoint constraints."""
    nrot = rod.size - 3
    v = np.r_[z[:nrot], np.zeros(rod.n)]
    _, t, _ = geometry(z[:nrot], rod.end_rotation, rod.reference)
    v[nrot:] = -np.asarray(t) @ z[-4:-1] / rod.parameters[2]
    scales = np.r_[np.ones(nrot), np.full(rod.n, 1 / np.sqrt(rod.parameters[2]))]
    h, jac = full_stiffness(v, z[-4:-1], rod.parameters, rod.end_rotation, rod.reference)
    j = np.asarray(jac) * scales
    tangent = null_space(j if force is None else j[:2])
    hproj = tangent.T @ (np.asarray(h) * scales[:, None] * scales[None, :]) @ tangent
    eig, vec = np.linalg.eigh(hproj)
    return eig, scales * (tangent @ vec[:, 0])


@jax.jit
def full_stiffness(v, force, material, end_rotation, reference):
    n = (v.shape[0] + 3) // 4
    def energy(x):
        u, endpoint = elastic(x[:-n], x[-n:], material, end_rotation, reference)
        return u + force @ endpoint
    def end(x):
        return elastic(x[:-n], x[-n:], material, end_rotation, reference)[1]
    return jax.hessian(energy)(v), jax.jacfwd(end)(v)
