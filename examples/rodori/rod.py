"""A materially framed, unshearable rod with axial extension and clamped ends."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import root

jax.config.update("jax_enable_x64", True)


def quaternion(rotation):
    half_angle = 0.5 * jnp.sqrt(jnp.sum(rotation**2, axis=-1, keepdims=True) + 1e-28)
    return jnp.concatenate((jnp.cos(half_angle), 0.5 * jnp.sinc(half_angle / jnp.pi) * rotation), axis=-1)


def multiply(p, q):
    a, u = p[..., :1], p[..., 1:]
    b, v = q[..., :1], q[..., 1:]
    return jnp.concatenate((a * b - jnp.sum(u * v, axis=-1, keepdims=True), a * v + b * u + jnp.cross(u, v)), axis=-1)


def conjugate(q):
    return q * jnp.array([1, -1, -1, -1])


def tangent(q):
    w, x, y, z = jnp.moveaxis(q, -1, 0)
    return jnp.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x**2 + y**2)), axis=-1)


@dataclass(frozen=True)
class Material:
    length: float
    thickness: float
    aspect: float
    turns: float
    young: float = 2.6e9
    poisson: float = 0.33

    @property
    def height(self):
        return self.aspect * self.thickness

    @property
    def weak(self):
        return self.young * self.height * self.thickness**3 / 12

    @property
    def strong(self):
        return self.weak * self.aspect**2

    @property
    def torsion(self):
        odd = np.arange(1, 100, 2)
        warping = np.sum(np.tanh(odd * np.pi * self.aspect / 2) / odd**5)
        return self.weak * 2 / (1 + self.poisson) * (1 - 192 * warping / (np.pi**5 * self.aspect))

    @property
    def ea(self):
        return self.young * self.height * self.thickness


LEANZA = {str(turns): Material(.2, .00055, 4, turns) for turns in (.50, 1.27, 1.75, 2.)}
LEE = {str(kind): Material(.2513, .0006, aspect, turns)
       for kind, (aspect, turns) in enumerate(((6, 2.), (4, 1.60), (4, 1.32)), 1)}


@jax.jit
def geometry(rotation, end_rotation, reference):
    full_rotation = jnp.concatenate((jnp.zeros((1, 3)), rotation.reshape((-1, 3)), end_rotation[None, :]))
    q = multiply(reference, quaternion(full_rotation))
    relative = multiply(conjugate(q[:-1]), q[1:])
    norm = jnp.sqrt(jnp.sum(relative[:, 1:]**2, axis=1) + 1e-28)
    increment = relative[:, 1:] * (2 * jnp.arctan2(norm, relative[:, 0]) / norm)[:, None]
    midpoint = q[:-1] + q[1:]
    midpoint = midpoint / jnp.linalg.norm(midpoint, axis=-1, keepdims=True)
    return increment, tangent(midpoint), q


@jax.jit
def elastic(rotation, stretch, material, end_rotation, reference):
    b, c, a, k, twist = material
    increment, t, _ = geometry(rotation, end_rotation, reference)
    n = increment.shape[0]
    strain = n * increment - jnp.array([k, 0., twist])
    density = jnp.sum(jnp.array([1., b, c]) * strain**2, axis=1) + a * stretch**2
    return 0.5 * jnp.mean(density), jnp.mean(t * (1 + stretch[:, None]), axis=0)


@jax.jit
def lagrangian(state, shortening, material, end_xy, end_rotation, reference):
    force = state[-3:]
    increment, t, _ = geometry(state[:-3], end_rotation, reference)
    b, c, a, k, twist = material
    n = increment.shape[0]
    strain = n * increment - jnp.array([k, 0., twist])
    stress = t @ force
    target = jnp.array([*end_xy, 1 - shortening])
    # Stationarity over axial stretch is explicit: epsilon = -stress / a.
    bend_twist = 0.5 * jnp.sum(jnp.array([1., b, c]) * strain**2, axis=1)
    return jnp.mean(bend_twist + stress - stress**2 / (2 * a)) - force @ target


stationarity = jax.jit(jax.grad(lagrangian))
stiffness = jax.jit(jax.hessian(lagrangian))


class Rod:
    def __init__(self, material, n, twist=0., end_xy=(0., 0.), end_rotation=(0., 0., 0.), reference=None):
        self.material = material
        self.n = n
        weak = material.weak
        self.parameters = np.array([material.strong / weak, material.torsion / weak,
                                    material.ea * material.length**2 / weak, 2 * np.pi * material.turns, twist])
        self.end_xy = np.asarray(end_xy)
        self.end_rotation = np.asarray(end_rotation)
        self.reference = np.tile([1., 0., 0., 0.], (n + 1, 1)) if reference is None else np.asarray(reference)
        self.arguments = (self.parameters, self.end_xy, self.end_rotation, self.reference)
        self.size = 3 * n
        self.s = np.linspace(0, 1, n + 1)
        self.scale = np.r_[np.ones(self.size - 3), np.full(3, 80.), .25]
        self.d_delta = np.r_[np.zeros(self.size - 1), 1.]

    def residual(self, z):
        return np.asarray(stationarity(z[:-1], z[-1], *self.arguments))

    def jacobian(self, z):
        return np.column_stack((np.asarray(stiffness(z[:-1], z[-1], *self.arguments)), self.d_delta))

    def observables(self, z):
        force = z[-4:-1]
        increment, t, q = map(np.asarray, geometry(z[:-4], self.end_rotation, self.reference))
        strain = -t @ force / self.parameters[2]
        u, _ = elastic(z[:-4], strain, self.parameters, self.end_rotation, self.reference)
        points = np.vstack((np.zeros(3), np.cumsum(t * (1 + strain[:, None]) / self.n, axis=0)))
        return float(u), points, q

    def index(self, z, released=False):
        hess = self.jacobian(z)[:, :-1]
        force_count = 3
        if released:
            # Fixed axial force leaves shortening free and the two transverse
            # reactions remain as Lagrange variables.
            hess = hess[:-1, :-1]
            force_count = 2
        scale = self.scale[:len(hess)]
        eig = np.linalg.eigvalsh(hess * scale[:, None] * scale[None, :])
        return int(np.sum(eig < -1e-7) - force_count), float(eig[force_count])

    def planar_seed(self, amplitude=.18):
        z = np.zeros(self.size + 1)
        z[:-4:3] = amplitude * np.sin(2 * np.pi * self.s[1:-1])
        z[-2] = 4 * np.pi**2
        z[-1] = amplitude**2 / 4
        return self.at_shortening(z, z[-1])

    def at_shortening(self, z, shortening):
        return self._solve(z, shortening, slice(None, -1), slice(None),
                           lambda y: np.r_[y, shortening])

    def at_force(self, z, force):
        return self._solve(z, force, np.r_[np.arange(self.size - 1), self.size], slice(None),
                           lambda y: np.r_[y[:-1], force, y[-1]])

    def _solve(self, z, control, free, rows, pack):
        scale = self.scale[free]
        out = root(lambda x: self.residual(pack(x * scale))[rows], z[free] / scale,
                   jac=lambda x: self.jacobian(pack(x * scale))[rows, free] * scale,
                   options={"xtol": 1e-10})
        answer = pack(out.x * scale)
        error = float(np.linalg.norm(self.residual(answer), ord=np.inf))
        if error > 1e-8:
            raise RuntimeError(f"equilibrium correction at {control:.8g} has residual {error:.3g}")
        return answer
