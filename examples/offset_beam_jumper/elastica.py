"""Galerkin discretization of straight, inextensible planar Euler elastica."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, null_space
from scipy.optimize import brentq, root

S = 0.1
WIDTH = 0.0127
THICKNESS = 50e-6
YOUNG = 194e9
EI = YOUNG * WIDTH * THICKNESS**3 / 12
FORCE = EI / S**2
ENERGY = EI / S
STRESS = YOUNG * THICKNESS / (2 * S)


@dataclass
class Integral:
    point: np.ndarray
    jac: np.ndarray
    hess: np.ndarray


class Elastica:
    def __init__(self, n, quadrature=None):
        self.n = n
        self.root_residual_evaluations = 0
        self.k = np.pi * np.arange(1, n + 1)
        self.K = self.k**2 / 2
        q, w = np.polynomial.legendre.leggauss(quadrature or 3 * n)
        self.q, self.w = (q + 1) / 2, w / 2
        self.B = self.basis(self.q)

    def basis(self, s):
        return np.sin(np.asarray(s)[..., None] * self.k)

    def curvature(self, a, s):
        return (np.cos(np.asarray(s)[..., None] * self.k) * self.k) @ a

    def energy(self, a):
        return (a * self.K) @ a / 2

    def integral(self, a, s=1.0):
        B = self.B if s == 1 else self.basis(s * self.q)
        theta = B @ a
        tangent = np.stack([np.cos(theta), np.sin(theta)])
        normal = np.stack([-tangent[1], tangent[0]])
        w = self.w * s
        return Integral(
            tangent @ w,
            (normal * w) @ B,
            -np.stack([B.T @ ((w * t)[:, None] * B) for t in tangent]),
        )

    def point(self, a, s):
        theta = self.basis(self.q * s) @ a
        return s * np.array([np.cos(theta) @ self.w, np.sin(theta) @ self.w])

    def centerline(self, a, samples=241):
        s = np.linspace(0, 1, samples)
        return self.points(a, s)

    def points(self, a, s):
        theta = self.basis(s[:, None] * self.q) @ a
        return s[:, None] * np.column_stack([np.cos(theta) @ self.w, np.sin(theta) @ self.w])

    def crossings(self, a, xp):
        curve = self.centerline(a, 161)
        xs = curve[:, 0] - xp
        ss = np.linspace(0, 1, len(xs))
        return sorted(
            [(self.point(a, s)[1], s) for s in (
                brentq(lambda t: self.point(a, t)[0] - xp, ss[i], ss[i + 1])
                for i in np.flatnonzero(xs[:-1] * xs[1:] <= 0)
            )]
        )

    def free(self, z, target):
        a, lam = z[:self.n], z[self.n:]
        end = self.integral(a)
        return np.r_[self.K * a + lam @ end.jac, end.point - target]

    def free_jac(self, z, target=None):
        a, lam = z[:self.n], z[self.n:]
        end = self.integral(a)
        H = np.diag(self.K) + np.einsum("i,ijk->jk", lam, end.hess)
        return np.block([[H, end.jac.T], [end.jac, np.zeros((2, 2))]])

    def free_root(self, seed, target):
        n = self.n
        if len(seed) == n:
            J = self.integral(seed).jac
            lam = np.linalg.lstsq(J.T, -self.K * seed, rcond=None)[0]
            seed = np.r_[seed, lam]
        sol = root(self.free, seed, args=(target,), jac=self.free_jac, tol=1e-10)
        self.root_residual_evaluations += sol.nfev + 1
        if np.max(np.abs(self.free(sol.x, target))) > 1e-8:
            raise RuntimeError("Free-elastica equilibrium solve failed")
        return sol.x

    def free_modes(self, z):
        J = self.free_jac(z)
        return modes(J[:self.n, :self.n], J[self.n:, :self.n])

    def project(self, a, target):
        for _ in range(8):
            end = self.integral(a)
            residual = end.point - target
            if np.max(np.abs(residual)) < 1e-12:
                return a
            a = a - end.jac.T @ np.linalg.solve(end.jac @ end.jac.T, residual)
        raise RuntimeError("Endpoint projection failed")

    def downhill(self, z, target, sign, amplitude=0.015):
        values, directions = self.free_modes(z)
        if not values[0] < 0 < values[1]:
            raise ValueError("Expected one unstable mode")
        return self.free_relax(z[:self.n] + sign * amplitude * directions[:, 0], target)

    def free_relax(self, start, target):
        a = self.project(start, target)
        path = [a]
        for _ in range(20000):
            J = self.integral(a).jac
            g = self.K * a
            # Project preconditioned gradient into the constraint tangent space.
            multiplier = np.linalg.solve((J / self.K) @ J.T, -J @ (g / self.K))
            step = -(g + J.T @ multiplier) / self.K
            if np.linalg.norm(step) < 1e-7:
                break
            eta = 0.3
            while eta > 1e-9:
                trial = self.project(a + eta * step, target)
                if self.energy(trial) <= self.energy(a) + 1e-12:
                    break
                eta *= 0.5
            else:
                raise RuntimeError("No downhill step")
            a = trial
            path.append(a)
        else:
            raise RuntimeError("Downhill path did not converge")
        a = self.free_root(a, target)[:self.n]
        return np.asarray(path + [a])

    def contact(self, z, target, xp):
        n = self.n
        a, lam, mu, s, yp = z[:n], z[n:n+2], z[n+2:n+4], z[-2], z[-1]
        end, tip = self.integral(a), self.integral(a, s)
        theta = self.basis(s) @ a
        t = np.array([np.cos(theta), np.sin(theta)])
        return np.r_[
            self.K * a + lam @ end.jac + mu @ tip.jac,
            end.point - target,
            tip.point - [xp, yp],
            mu @ t,
        ]

    def contact_jac(self, z, target=None, xp=None):
        n = self.n
        a, lam, mu, s = z[:n], z[n:n+2], z[n+2:n+4], z[-2]
        end, tip = self.integral(a), self.integral(a, s)
        B = self.basis(s)
        theta = B @ a
        t = np.array([np.cos(theta), np.sin(theta)])
        normal = np.array([-t[1], t[0]])
        H = np.diag(self.K) + np.einsum("i,ijk->jk", lam, end.hess)
        H += np.einsum("i,ijk->jk", mu, tip.hess)
        cross = (mu @ normal * B)[:, None]
        ss = mu @ normal * self.curvature(a, s)
        return np.block([
            [H, end.jac.T, tip.jac.T, cross, np.zeros((n, 1))],
            [end.jac, np.zeros((2, 6))],
            [tip.jac, np.zeros((2, 4)), t[:, None], np.array([[0], [-1]])],
            [cross.T, np.zeros((1, 2)), t[None, :], np.array([[ss, 0]])],
        ])

    def contact_modes(self, z, displacement_control):
        n = self.n
        J = self.contact_jac(z)
        free = np.r_[np.arange(n), n + 4]
        constraint = np.arange(n, n + (4 if displacement_control else 3))
        # With yp free, mu_y is prescribed. Only x(s) and the clamps are constrained.
        return modes(J[np.ix_(free, free)], J[np.ix_(constraint, free)])


def modes(H, J):
    Z = null_space(J)
    values, vectors = eigh(Z.T @ H @ Z)
    return values, Z @ vectors
