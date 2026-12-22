"""Restricted six-rod release and Lee common-shortening tests."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from contact import clearance, six_copies
from reconfig.arclength import follow_sparse, locate_on_curve
from rod import Rod, geometry, lagrangian

GRAVITY = 9.81
LEE_WEIGHT = -0.035 * GRAVITY
LEANZA_EDGE = .064
LEANZA_RADIUS = LEANZA_EDGE * np.sqrt(3) / 2


@jax.jit
def moving_clamp(angle, radius):
    return jnp.array([-radius * jnp.sin(angle), radius * (jnp.cos(angle) - 1)]), jnp.array([0., 0., angle])


@jax.jit
def twist_lagrangian(w, parameters, reference, radius, p):
    xy, orientation = moving_clamp(w[-1], radius)
    return lagrangian(jnp.r_[w[:-1], p], 0., parameters, xy, orientation, reference)


twist_gradient = jax.jit(jax.grad(twist_lagrangian))
twist_hessian = jax.jit(jax.hessian(twist_lagrangian))


def twist_screen(material, n, max_degrees=240):
    """Advance prescribed twist with free axial motion in the C6 subspace.

    The light upper base acts in compression. Contact is screened geometrically;
    a rejected candidate is not continued as a physical trajectory.
    """
    factor = material.weak / material.length**2
    p = .0012 * GRAVITY / (6 * factor)
    radius = LEANZA_RADIUS / material.length
    straight = Rod(material, n)
    args = straight.parameters, straight.reference, radius, p
    start = np.zeros(3*n)
    direction = np.r_[np.zeros(3*n-1), 1.]
    scale = np.r_[straight.scale[:-2], .9]

    def data(w):
        xy, orientation = map(np.asarray, moving_clamp(w[-1], radius))
        model = Rod(material, n, end_xy=xy, end_rotation=orientation)
        _, tangents, _ = geometry(w[:-3], orientation, model.reference)
        t = np.asarray(tangents)
        f = np.r_[w[-3:-1], p]
        delta = 1 - np.mean(t[:, 2] * (1 - t @ f / model.parameters[2]))
        z = np.r_[w[:-1], p, delta]
        _, x, _ = model.observables(z)
        copies = six_copies(x * material.length, radius=LEANZA_RADIUS)
        d = clearance(x * material.length, material, copies=copies)
        torque = float(twist_gradient(w, *args)[-1]) * 6 * material.weak / material.length
        index, _ = model.index(z, released=True)
        return [np.rad2deg(w[-1]), delta, torque, index, *d], copies

    def stop(w, tangent):
        values, _ = data(w)
        return (np.min(values[7:9]) < 0 or values[1] >= 1
                or w[-1] > np.deg2rad(max_degrees) or w[-1] < -.01)

    g = lambda w: np.asarray(twist_gradient(w, *args)[:-1])
    h = lambda w: np.asarray(twist_hessian(w, *args)[:-1])
    curve = follow_sparse(g, h, start, direction, scale=scale, ds=.04, ds_max=.09,
                          max_steps=400, tol=1e-9, stop=stop)
    rows, copies = map(np.asarray, zip(*(data(w) for w in curve.z)))
    message = curve.message
    if np.min(rows[-1, 7:9]) < 0:
        message = f"first sample below the thickness distance at {rows[-1, 0]:.2f} degrees"
    if rows[-1, 1] >= 1:
        message = f"base planes passed at {rows[-1, 0]:.2f} degrees"

    def locate(i, fn):
        w, t = curve.z[i], curve.t[i]
        length = np.sum((curve.z[i+1] - w)*t / scale**2)
        point, _, _ = locate_on_curve(g, h, w, t, length, fn, scale=scale)
        return point

    events = {}
    zeros = np.flatnonzero(rows[:-1,2]*rows[1:,2]<0)
    for i in zeros:
        w = locate(i, lambda w,t: float(twist_gradient(w, *args)[-1]))
        values, _ = data(w)
        hess = np.asarray(twist_hessian(w, *args))
        eig = np.linalg.eigvalsh(hess * scale[:, None] * scale[None, :])
        potential = float(twist_lagrangian(w,*args) - twist_lagrangian(start,*args))
        events['free_twist_stationary'] = {
            'angle_deg':values[0], 'shortening_over_length':values[1], 'index_within_C6':int(np.sum(eig<-1e-7)-2),
            'barrier_J':6*potential*material.weak/material.length,
            'least_circumscribed_gap_m':min(values[-2:]), 'torque_Nm':values[2]}
    changes = np.flatnonzero(curve.t[:-1,-1]*curve.t[1:,-1]<0)
    for i in changes:
        w = locate(i, lambda w,t: t[-1])
        values, _ = data(w)
        events['imposed_twist_fold'] = {'angle_deg':values[0], 'shortening_over_length':values[1],
                                       'least_circumscribed_gap_m':min(values[-2:]), 'torque_Nm':values[2]}
    return rows, copies, message, curve, events


def stable_roots(delta, force, goal=LEE_WEIGHT):
    """Roots of the interpolated axial reaction minus the load, with slope."""
    order = np.argsort(delta)
    x = np.asarray(delta)[order]
    y = np.asarray(force)[order]
    _, keep = np.unique(x, return_index=True)
    if len(keep)<3:
        return []
    curve = PchipInterpolator(x[keep], y[keep], extrapolate=False)
    derivative = curve.derivative()
    brackets = np.flatnonzero(np.diff(np.sign(y[keep] - goal)))
    return [(float(root), float(derivative(root))) for i in brackets
            if np.isfinite(root := brentq(lambda d: curve(d) - goal, x[keep][i], x[keep][i+1]))]
