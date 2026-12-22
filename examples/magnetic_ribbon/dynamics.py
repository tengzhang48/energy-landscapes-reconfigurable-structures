"""Damped dynamics of the ribbon under the field protocol of the authors' LAMMPS input.

The integrator is that of LAMMPS ``fix nve`` with ``fix langevin``: velocity Verlet, and on
every node the friction -m v / damp plus a random force sqrt(24 k T m / (damp dt)) (U - 1/2)
per component (U uniform on [0, 1)), added to the forces at the end of each step. The
authors use damp = 0.1 ms, T = 1e-4 code units (1e-14 J) and dt = 50 ns.

The field follows the stages of the input: ramp (b from 0 at the start angle), hold, rotate
180 deg, pause, rotate 180 deg, final hold. ``protocol(...)`` returns the stages; each is run
as one compiled loop that records, every ``every`` steps, the kinetic energy, the logged
potential energy of LAMMPS (springs + gravity, without the volumetric term, which
``improper_style octa`` does not count), the total energy, the field angle and three shape
descriptors (the heights of the three segment centres above the wall).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

import ribbon as rb
from reconfig.models import magnetic_lattice as ml

# stage lengths of the published input (time units of 0.1 ms)
RAMP, HOLD, ROTATE, PAUSE, FINAL = 1000.0, 1500.0, 2500.0, 500.0, 500.0


@dataclass
class Stage:
    name: str
    duration: float           # time units
    phi0: float               # start angle (deg)
    dphi: float               # angle change over the stage (deg)
    b0: float                 # start strength (fraction of b)
    b1: float                 # end strength (fraction of b)


def protocol(case: str):
    """The stages of the published runs. ``case``: 'left', 'right', 'flat' (start 180 deg, clockwise)
    or 'center' (start 2 deg, counterclockwise)."""
    if case in ("left", "right", "flat"):
        p0, sgn = 180.0, -1.0
    elif case == "center":
        p0, sgn = 2.0, 1.0
    else:
        raise ValueError(case)
    return [Stage("ramp", RAMP, p0, 0.0, 0.0, 1.0), Stage("hold", HOLD, p0, 0.0, 1.0, 1.0),
            Stage("rotate1", ROTATE, p0, 180.0 * sgn, 1.0, 1.0),
            Stage("pause", PAUSE, p0 + 180.0 * sgn, 0.0, 1.0, 1.0),
            Stage("rotate2", ROTATE, p0 + 180.0 * sgn, 180.0 * sgn, 1.0, 1.0),
            Stage("final", FINAL, p0 + 360.0 * sgn, 0.0, 1.0, 1.0)]


def segment_probe_nodes(r):
    """Indices (into the free-node unknown list) of the z unknowns of the mid-surface nodes at the
    centres of the three segments (y = -half width), for recording heights."""
    X = r.X
    out = []
    for a, b in [(12.6, 31.3), (36.4, 57.1), (62.2, 80.9)]:
        xm = 0.5 * (a + b) - rb.X_CENTRE
        planes = np.unique(np.round(X[:, 0], 9))
        xp = planes[np.argmin(np.abs(planes - xm))]
        sel = np.where(np.isclose(X[:, 0], xp) & np.isclose(X[:, 1], X[:, 1].min()) & np.isclose(X[:, 2], 0.0))[0]
        node = int(sel[0])
        k = int(r.rep_of[node])
        out.append(k * r.dof + (r.dof - 1))          # z is the last unknown of each group
    return np.array(out)


def make_runner(r, c, b, every=1000, dt=rb.DT, damp=rb.DAMP, temperature=1e-4):
    """A compiled function running one stage: (u, v, key, stage arrays) -> (u, v, key, records)."""
    m = jnp.asarray(r.mass_u)
    probes = jnp.asarray(segment_probe_nodes(r))
    grad = jax.grad(r.energy)
    lat = r.lat
    noise_amp = jnp.sqrt(24.0 * temperature * m / (damp * dt))

    def field(t, T, phi0, dphi, b0, b1):
        f = t / T
        phi = jnp.deg2rad(phi0 + dphi * f)
        bb = b * (b0 + (b1 - b0) * f)
        return ml.field_vector(bb, phi), phi

    def logged_pe(u):
        x = r.positions(u)
        return lat.spring_energy(x) + ml.gravity_energy(x[:, 2], lat.mass, rb.GRAV)

    def run(u, v, key, n_steps, t_start, T, phi0, dphi, b0, b1):
        h, _ = field(t_start, T, phi0, dphi, b0, b1)
        f = -grad(u, h, c)

        def step(i, st):
            u, v, f, key = st
            t = t_start + (i + 1) * dt
            v = v + 0.5 * dt * f / m
            u = u + dt * v
            h, _ = field(t, T, phi0, dphi, b0, b1)
            key, sub = jax.random.split(key)
            fr = noise_amp * (jax.random.uniform(sub, u.shape) - 0.5)
            f = -grad(u, h, c) - m * v / damp + fr
            v = v + 0.5 * dt * f / m
            return u, v, f, key

        def block(j, carry):
            st, rec = carry
            st = lax.fori_loop(j * every, (j + 1) * every, step, st)
            u, v, f, key = st
            t = t_start + (j + 1) * every * dt
            h, phi = field(t, T, phi0, dphi, b0, b1)
            row = jnp.concatenate([jnp.stack([t, jnp.rad2deg(phi), 0.5 * jnp.sum(m * v * v), logged_pe(u),
                                              r.energy(u, h, c)]), u[probes]])
            return st, rec.at[j].set(row)

        n_blocks = n_steps // every
        rec0 = jnp.zeros((n_blocks, 8))
        (u, v, f, key), rec = lax.fori_loop(0, n_blocks, block, ((u, v, f, key), rec0))
        return u, v, key, rec

    return jax.jit(run, static_argnums=(3,))


def make_buckling_runner(r, every=1000, dt=rb.DT, damp=rb.DAMP):
    """The buckling stage of the input: the box shrinks in x at a constant engineering rate
    (``fix deform x erate -0.0006``, remapping every coordinate each step, the pads included)
    while the indenter rises (``v_zind = ramp(-11, 14)``); Langevin at temperature T. With
    ``compress`` False: relaxation at the final box without the indenter (the indenter is
    pushed out of reach)."""
    m = jnp.asarray(r.mass_u)
    grad = jax.grad(r.energy_prep)
    xmask = jnp.asarray(r.x_mask.astype(float))

    def run(u, v, key, n_steps, T_total, temperature, compress):
        amp = jnp.sqrt(24.0 * temperature * m / (damp * dt))

        def s_of(t):
            return jnp.where(compress, 1.0 - 0.0006 * t, rb.COMPRESSION)

        def z_of(t):
            return jnp.where(compress, rb.INDENT["z0"] + (rb.INDENT["z1"] - rb.INDENT["z0"]) * t / T_total, -1e6)

        f0 = -grad(u, s_of(0.0), z_of(0.0))

        def step(i, st):
            u, v, f, key = st
            t0 = i * dt
            t1 = (i + 1) * dt
            v = v + 0.5 * dt * f / m
            u = u + dt * v
            ratio = s_of(t1) / s_of(t0)
            u = u * (1.0 + xmask * (ratio - 1.0))          # remap x
            key, sub = jax.random.split(key)
            fr = amp * (jax.random.uniform(sub, u.shape) - 0.5)
            f = -grad(u, s_of(t1), z_of(t1)) - m * v / damp + fr
            v = v + 0.5 * dt * f / m
            return u, v, f, key

        def block(j, carry):
            st, rec = carry
            st = lax.fori_loop(j * every, (j + 1) * every, step, st)
            u, v, f, key = st
            t = (j + 1) * every * dt
            x = r.positions(u)
            row = jnp.stack([t, 0.5 * jnp.sum(m * v * v), r.lat.spring_energy(x), jnp.max(x[:, 2]),
                             r.energy_prep(u, s_of(t), z_of(t))])
            return st, rec.at[j].set(row)

        n_blocks = n_steps // every
        (u, v, f, key), rec = lax.fori_loop(0, n_blocks, block, ((u, v, f0, key), jnp.zeros((n_blocks, 5))))
        return u, v, key, rec

    return jax.jit(run, static_argnums=(3,))


def run_buckling(r, dt=rb.DT, every=1000, seed=6994831, log=print):
    """The authors' buckling and relaxation: 500 time units of compression with the indenter
    (T = 0.01), then 1000 time units of relaxation without it (T = 1e-4), from the flat
    reference at rest. ``r`` must have y free. Returns the final unknowns and the records."""
    runner = make_buckling_runner(r, every=every, dt=dt)
    u = jnp.asarray(r.u_of(r.X))
    v = jnp.zeros_like(u)
    key = jax.random.PRNGKey(seed)
    n1 = int(round(500.0 / dt))
    n1 -= n1 % every
    u, v, key, rec1 = runner(u, v, key, n1, 500.0, 0.01, True)
    d = r.describe(r.full(u))
    log(f"  buckling: after compression, peak {d['peak_height_mm']:.3f} mm at x = {d['peak_x_mm']:+.3f} mm")
    n2 = int(round(1000.0 / dt))
    n2 -= n2 % every
    u, v, key, rec2 = runner(u, v, key, n2, 1000.0, 1e-4, False)
    d = r.describe(r.full(u))
    log(f"  buckling: after relaxation, state {d['state']}, peak {d['peak_height_mm']:.3f} mm at "
        f"x = {d['peak_x_mm']:+.3f} mm, kinetic energy {float(np.asarray(rec2)[-1, 1]):.3e}")
    return np.asarray(u), np.asarray(rec1), np.asarray(rec2)


def run_protocol(r, case, b, u0, dt=rb.DT, every=1000, seed=6994831, stages=None, log=print,
                 snapshot_stages=True):
    """Run the stages of ``protocol(case)`` from ``u0`` at rest. Returns records per stage
    (columns: t, phi, kinetic, logged potential, total energy, three segment heights) and the
    end states of the stages."""
    c = r.coeff[case]
    runner = make_runner(r, c, b, every=every, dt=dt)
    u = jnp.asarray(u0)
    v = jnp.zeros_like(u)
    key = jax.random.PRNGKey(seed)
    out, ends = {}, {}
    t_total = 0.0
    for st in (stages or protocol(case)):
        n = int(round(st.duration / dt))
        n -= n % every
        u, v, key, rec = runner(u, v, key, n, 0.0, st.duration, st.phi0, st.dphi, st.b0, st.b1)
        rec = np.array(rec)                       # a writable copy
        rec[:, 0] += t_total
        t_total += st.duration
        out[st.name] = rec
        ends[st.name] = np.asarray(u)
        d = r.describe(r.full(u))
        log(f"  {case}: stage {st.name:8s} ends at phi = {rec[-1, 1]:7.1f} deg: state {d['state']} "
            f"(peak at x = {d['peak_x_mm']:+.2f} mm); max kinetic energy {rec[:, 2].max():.3e}")
    return out, ends


def make_batched_runner(r, every=1000, dt=rb.DT, damp=rb.DAMP, temperature=1e-4):
    """Like ``make_runner``, for a batch of replicas (different patterns, strengths and protocols)
    run together: one compiled loop advances all of them (vectorised over the replicas)."""
    m = jnp.asarray(r.mass_u)
    probes = jnp.asarray(segment_probe_nodes(r))
    grad = jax.grad(r.energy)
    lat = r.lat
    noise_amp = jnp.sqrt(24.0 * temperature * m / (damp * dt))

    def field(t, T, phi0, dphi, b0, b1, bmax):
        f = t / T
        return ml.field_vector(bmax * (b0 + (b1 - b0) * f), jnp.deg2rad(phi0 + dphi * f))

    def logged_pe(u):
        x = r.positions(u)
        return lat.spring_energy(x) + ml.gravity_energy(x[:, 2], lat.mass, rb.GRAV)

    def force(u, v, key, t, T, phi0, dphi, b0, b1, bmax, c):
        h = field(t, T, phi0, dphi, b0, b1, bmax)
        key, sub = jax.random.split(key)
        fr = noise_amp * (jax.random.uniform(sub, u.shape) - 0.5)
        return -grad(u, h, c) - m * v / damp + fr, key

    vforce = jax.vmap(force, in_axes=(0, 0, 0, None, None, 0, 0, None, None, 0, 0))

    def run(U, V, keys, n_steps, T, phi0, dphi, b0, b1, bmax, C):
        H0 = jax.vmap(lambda p, d, bm: field(0.0, T, p, d, b0, b1, bm))(phi0, dphi, bmax)
        F = -jax.vmap(grad)(U, H0, C)

        def step(i, st):
            U, V, F, keys = st
            t = (i + 1) * dt
            V = V + 0.5 * dt * F / m
            U = U + dt * V
            F, keys = vforce(U, V, keys, t, T, phi0, dphi, b0, b1, bmax, C)
            V = V + 0.5 * dt * F / m
            return U, V, F, keys

        def block(j, carry):
            st, rec = carry
            st = lax.fori_loop(j * every, (j + 1) * every, step, st)
            U, V, F, keys = st
            t = (j + 1) * every * dt
            phi = phi0 + dphi * t / T
            ke = 0.5 * jnp.sum(m * V * V, axis=1)
            pe = jax.vmap(logged_pe)(U)
            Hs = jax.vmap(lambda p, d, bm: field(t, T, p, d, b0, b1, bm))(phi0, dphi, bmax)
            et = jax.vmap(r.energy)(U, Hs, C)
            row = jnp.concatenate([jnp.stack([jnp.full_like(ke, t), phi, ke, pe, et], axis=1), U[:, probes]], axis=1)
            return st, rec.at[j].set(row)

        n_blocks = n_steps // every
        rec0 = jnp.zeros((n_blocks, U.shape[0], 8))
        (U, V, F, keys), rec = lax.fori_loop(0, n_blocks, block, ((U, V, F, keys), rec0))
        return U, V, keys, rec

    return jax.jit(run, static_argnums=(3,))


def run_protocol_batch(r, cases, bs, u0, dt=rb.DT, every=1000, seed=6994831, log=print, on_stage=None, start=0):
    """All ``cases`` (with strengths ``bs``) through the published stages at once, from ``u0`` at rest
    (one state for all replicas, or one row per replica). The stage lengths are the same for every case;
    the start angle and the direction differ. ``start``: index of the first stage to run (a resumed run;
    times are then counted from the beginning of the protocol)."""
    B = len(cases)
    C = jnp.stack([r.coeff[c] for c in cases])
    prots = [protocol(c) for c in cases]
    runner = make_batched_runner(r, every=every, dt=dt)
    U = jnp.asarray(u0)
    U = jnp.tile(U[None], (B, 1)) if U.ndim == 1 else U
    V = jnp.zeros_like(U)
    keys = jax.random.split(jax.random.PRNGKey(seed), B)
    bmax = jnp.asarray(bs, float)
    out, ends = {}, {}
    t_total = sum(st.duration for st in prots[0][:start])
    for k, st in enumerate(prots[0]):
        if k < start:
            continue
        n = int(round(st.duration / dt))
        n -= n % every
        phi0 = jnp.asarray([p[k].phi0 for p in prots])
        dphi = jnp.asarray([p[k].dphi for p in prots])
        U, V, keys, rec = runner(U, V, keys, n, st.duration, phi0, dphi, st.b0, st.b1, bmax, C)
        rec = np.array(rec)                       # a writable copy
        rec[:, :, 0] += t_total
        t_total += st.duration
        out[st.name] = rec
        ends[st.name] = np.asarray(U)
        labels = [r.describe(r.full(U[i]))["state"] for i in range(B)]
        log(f"  stage {st.name:8s} ends: " + ", ".join(f"{c}/b{b:g}: {l}" for c, b, l in zip(cases, bs, labels)))
        if on_stage is not None:
            on_stage(out, ends)
    return out, ends
