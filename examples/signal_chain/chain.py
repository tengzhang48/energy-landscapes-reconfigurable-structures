"""The chain of Eq. 3 (p. 9724): masses on an on-site potential, joined by linear springs (JAX).

    m x_i'' - k_i (x_{i+1} - x_i) + k_{i-1} (x_i - x_{i-1}) + gamma x_i' + V'(x_i) = 0

Static energy E(x) = sum_i V(x_i) + sum_i (k_i / 2) (x_{i+1} - x_i)^2, free ends (no spring beyond the first and the
last unit).

Units: mm, ms, g, N, mJ. With these, velocities are in m/s (mm/ms), m = 0.419 g, gamma = 0.08 N s/m = 0.08 g/ms,
and k = 80 N/m = 0.080 N/mm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

MASS = 0.419        # g, SI p. 2
GAMMA = 0.08        # N s/m = g/ms, SI p. 2
K_SOFT = 0.080      # N/mm (80 N/m), p. 9723
K_STIFF = 2.100     # N/mm (2100 N/m), p. 9725


@dataclass
class Chain:
    """``pot``: a Potential (potential.py) for every unit; ``k``: spring constants (N/mm), one per neighbour pair."""
    pot: object
    k: np.ndarray
    m: float = MASS
    gamma: float = GAMMA
    _f: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.k = np.asarray(self.k, float)
        self.n = self.k.size + 1
        s = self.pot.summary()
        self.x_s0, self.x_s1, self.dV = s["x_s0"], s["x_s1"], s["dV"]
        kk = jnp.asarray(self.k)

        def energy(x):
            return jnp.sum(self.pot.V(x)) + 0.5 * jnp.sum(kk * (x[1:] - x[:-1]) ** 2)

        self._f["E"] = jax.jit(energy)
        self._f["g"] = jax.jit(jax.grad(energy))
        self._f["H"] = jax.jit(jax.hessian(energy))
        self._energy = energy

    # NumPy interface for the methods of reconfig
    def E(self, x):
        return float(self._f["E"](jnp.asarray(x, float)))

    def grad(self, x):
        return np.asarray(self._f["g"](jnp.asarray(x, float)))

    def hess(self, x):
        return np.asarray(self._f["H"](jnp.asarray(x, float)))

    def landscape(self):
        from reconfig import Landscape
        return Landscape(self.E, self.grad, self.hess)

    # states -------------------------------------------------------------------------------------------
    def step_state(self, n_switched, left=True):
        """Units 0..n-1 switched (x = 0), the rest at x^s0 (or the mirror image with left=False)."""
        x = np.full(self.n, self.x_s0)
        if left:
            x[:n_switched] = self.x_s1
        else:
            x[self.n - n_switched:] = self.x_s1
        return x

    def switched_fraction(self, x):
        """Normalised displacement of each unit: 0 at x^s0 (unswitched), 1 at x^s1 (the paper's x^s0-hat)."""
        return (self.x_s0 - np.asarray(x)) / (self.x_s0 - self.x_s1)

    # dynamics -------------------------------------------------------------------------------------------
    def simulate(self, x0, v0, t_end, dt=0.002, save_every=50, hold=None):
        """Newmark beta = 0, gamma = 1/2 (central difference) with linear damping; times in ms.

        hold: optional (index, value) of a unit held fixed (a displacement-controlled end); None for free ends.
        Returns (t, x, v) at every ``save_every`` steps.
        """
        n_steps = int(round(t_end / dt))
        n_out = n_steps // save_every
        m, g = self.m, self.gamma
        grad = jax.grad(self._energy)
        mask = jnp.ones(self.n)
        x0 = jnp.asarray(x0, float)
        if hold is not None:
            mask = mask.at[hold[0]].set(0.0)
            x0 = x0.at[hold[0]].set(hold[1])

        def force(x):
            return -grad(x) * mask

        def one(carry, _):
            x, v, a = carry
            x1 = x + dt * v + 0.5 * dt * dt * a
            f1 = force(x1)
            v1 = (v + 0.5 * dt * (a + f1 / m)) / (1.0 + 0.5 * dt * g / m) * mask
            a1 = (f1 - g * v1) / m * mask
            return (x1, v1, a1), None

        def block(carry, _):
            carry, _ = jax.lax.scan(one, carry, None, length=save_every)
            return carry, (carry[0], carry[1])

        v0 = jnp.asarray(v0, float) * mask
        a0 = (force(x0) - g * v0) / m * mask
        run = jax.jit(lambda c: jax.lax.scan(block, c, None, length=n_out))
        _, (X, Vv) = run((x0, v0, a0))
        t = dt * save_every * np.arange(1, n_out + 1)
        return np.concatenate([[0.0], t]), np.vstack([np.asarray(x0)[None], np.asarray(X)]), \
            np.vstack([np.asarray(v0)[None], np.asarray(Vv)])


# -- analysis of a run -------------------------------------------------------------------------------------
def crossing_times(chain, t, X, level=0.5):
    """Time at which each unit's switched fraction first rises through ``level`` (NaN if never)."""
    s = chain.switched_fraction(X)
    out = np.full(chain.n, np.nan)
    for i in range(chain.n):
        j = np.nonzero((s[:-1, i] < level) & (s[1:, i] >= level))[0]
        if len(j):
            j = j[0]
            out[i] = t[j] + (level - s[j, i]) * (t[j + 1] - t[j]) / (s[j + 1, i] - s[j, i])
    return out


def front_speed(chain, t, X, units):
    """Units per ms from a straight-line fit of the crossing times of the given units; also the rms residual."""
    tc = crossing_times(chain, t, X)
    u = np.asarray(units)
    ok = np.isfinite(tc[u])
    if ok.sum() < 3:
        return np.nan, np.nan
    p = np.polyfit(u[ok], tc[u][ok], 1)
    res = tc[u][ok] - np.polyval(p, u[ok])
    return 1.0 / abs(p[0]), float(np.sqrt(np.mean(res ** 2)))


def max_velocity_speed(t, V, units, t_window):
    """The paper's measure (p. 9725): position of the unit with the largest |velocity| against time, fitted.

    The position is refined by a parabola through the three largest |v| around the maximum.
    """
    sel = (t >= t_window[0]) & (t <= t_window[1])
    pos = []
    for row in np.abs(V[sel]):
        i = int(np.argmax(row))
        if 0 < i < row.size - 1:
            a, b, c = row[i - 1], row[i], row[i + 1]
            den = a - 2 * b + c
            pos.append(i + (0.5 * (a - c) / den if den != 0 else 0.0))
        else:
            pos.append(float(i))
    pos = np.asarray(pos)
    tt = t[sel]
    lo, hi = units[0], units[-1]
    ok = (pos >= lo) & (pos <= hi)
    p = np.polyfit(tt[ok], pos[ok], 1)
    return abs(p[0])


def pulse_width(chain, t, X, t_window, lo=0.1, hi=0.9):
    """Mean number of units with switched fraction between lo and hi (p. 9725) over the time window."""
    s = chain.switched_fraction(X)
    sel = (t >= t_window[0]) & (t <= t_window[1])
    counts = np.sum((s[sel] > lo) & (s[sel] < hi), axis=1)
    return float(np.mean(counts)), int(counts.min()), int(counts.max())


def kinetic_per_mass(V):
    """E of the paper (p. 9726): total kinetic energy per mass, sum of v_i^2 / 2, in (m/s)^2."""
    return 0.5 * np.sum(np.asarray(V) ** 2, axis=1)
