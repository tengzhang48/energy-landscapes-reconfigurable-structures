"""Geometric admissibility screening. Clearances are not contact forces."""
import numpy as np


def segment_distances(a, b, c, d):
    """Distances between two broadcast-compatible arrays of closed segments."""
    u = b - a
    v = d - c
    w = a - c
    dot = lambda x, y: np.sum(x * y, axis=-1)
    uu = dot(u, u)
    vv = dot(v, v)
    uv = dot(u, v)
    uw = dot(u, w)
    vw = dot(v, w)
    det = uu * vv - uv**2
    denominator = np.where(det > 1e-20 * uu * vv, det, 1.)
    s = (uv * vw - vv * uw) / denominator
    t = (uu * vw - uv * uw) / denominator
    interior = (denominator == det) & (0 <= s) & (s <= 1) & (0 <= t) & (t <= 1)
    inner = np.where(interior, np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1), np.inf)
    project = lambda x, y, yy: np.linalg.norm(x - np.clip(dot(x, y) / yy, 0, 1)[..., None] * y, axis=-1)
    return np.minimum.reduce([inner, project(w, v, vv), project(w + u, v, vv),
                              project(-w, u, uu), project(v - w, u, uu)])


def rotations(theta):
    return np.array([[np.cos(theta), -np.sin(theta), 0.],
                     [np.sin(theta), np.cos(theta), 0.], [0., 0., 1.]])


def six_copies(points, radius=.064 * np.sqrt(3) / 2):
    """Replicate a radial strip placed at each flat hexagon edge midpoint."""
    return np.array([(points + np.array([0., radius, 0.])) @ rotations(theta).T
                     for theta in np.arange(6) * np.pi / 3])


def clearance(points, material, *, copies=None):
    i, j = np.triu_indices(len(points)-1, k=max(3, int(np.ceil(2 * material.height * (len(points)-1) / material.length))))
    self_dist = np.min(segment_distances(points[i], points[i+1], points[j], points[j+1]))
    pair_dist = np.nan
    if copies is not None:
        a, b = copies[0, :-1, None], copies[0, 1:, None]
        c, d = copies[1:, None, :-1], copies[1:, None, 1:]
        pair_dist = np.min(segment_distances(a, b, c, d))
    plate = min(points[:, 2].min(), (points[-1, 2] - points[:, 2]).min())
    # Each rectangle contains a disk of radius t/2 and lies within a disk
    # of radius hypot(h,t)/2. Use both radii as geometric screens.
    return np.array([self_dist, pair_dist, plate,
                     self_dist - material.thickness, pair_dist - material.thickness,
                     self_dist - np.hypot(material.height, material.thickness),
                     pair_dist - np.hypot(material.height, material.thickness)])
