"""Discrete elastic rod: invariance and derivatives.

1. Rigid motion: rotating and translating a deformed rod (its centreline and
   its material frames) leaves the energy unchanged. The edge angles theta of
   the rotated rod are recomputed from the rotated material frames in the fixed
   reference field, so this also checks the reference twist.
2. Gauge: replacing the reference field by the current configuration
   (RibbonRod.with_reference) leaves the energy unchanged.
3. Automatic gradient and Hessian against central finite differences.

    PYTHONPATH=src python verification/discrete_elastic_rod/check_B_invariance.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import reconfig.jax as rj  # noqa: F401
import jax
import jax.numpy as jnp

from reconfig.models.discrete_elastic_rod import RibbonRod, pack, unpack

HERE = Path(__file__).resolve().parent
EI2 = 100e6 * 0.2 * 0.01 ** 3 / 12.0
STIFF = dict(EA=100e6 * 0.2 * 0.01, EI1=400.0 * EI2, EI2=EI2, GJ=1.4562 * EI2)


def deformed(rod, rng, amp=0.05):
    """A smooth, strongly deformed rod: random low modes added to a helix-like curve and twist."""
    n = rod.n_nodes
    s = np.linspace(0.0, 1.0, n)
    X = np.stack([0.8 * s, 0.1 * np.sin(2 * np.pi * s), 0.15 * np.sin(np.pi * s)], 1)
    for k in range(1, 4):
        X += amp / k * np.outer(np.sin(k * np.pi * s + rng.uniform(0, np.pi)), rng.standard_normal(3))
    th = 3.0 * np.sin(np.pi * np.linspace(0, 1, n - 1)) + 0.2 * rng.standard_normal(n - 1)
    return pack(X, th)


def main():
    rng = np.random.default_rng(1)
    rod = RibbonRod(n_nodes=60, length=1.0, **STIFF)
    out = dict(rigid=[], gauge=[], derivatives={})
    print("1. rigid motion (energy before and after; relative difference)")
    for trial in range(5):
        q = deformed(rod, rng)
        E0 = float(rod.energy(q))
        f = rod.frames(q)
        R = Rotation.random(random_state=rng).as_matrix()
        c = rng.standard_normal(3)
        X2 = np.asarray(f["x"]) @ R.T + c
        m1 = np.asarray(f["m1"]) @ R.T
        th2 = rod.theta_from_frames(X2, m1)
        E1 = float(rod.energy(pack(X2, th2)))
        out["rigid"].append(dict(E0=E0, E1=E1, rel=abs(E1 - E0) / E0))
        print(f"   trial {trial}: E = {E0:.15g}, rotated {E1:.15g}, rel. diff {abs(E1 - E0) / E0:.2e}")
    print("2. gauge: reference field replaced by the current configuration")
    for trial in range(3):
        q = deformed(rod, rng)
        E0 = float(rod.energy(q))
        rod2, q2 = rod.with_reference(q)
        E1 = float(rod2.energy(q2))
        out["gauge"].append(dict(E0=E0, E1=E1, rel=abs(E1 - E0) / E0))
        print(f"   trial {trial}: E = {E0:.15g}, re-anchored {E1:.15g}, rel. diff {abs(E1 - E0) / E0:.2e}")
    print("3. derivatives at a deformed configuration (central differences, step 1e-6)")
    q = deformed(rod, rng)
    E = jax.jit(rod.energy)
    g = np.asarray(jax.grad(rod.energy)(q))
    h = 1e-6
    idx = rng.choice(q.size, 40, replace=False)
    fd = np.array([(float(E(q.at[i].add(h))) - float(E(q.at[i].add(-h)))) / (2 * h) for i in idx])
    rel_g = float(np.max(np.abs(g[idx] - fd)) / np.max(np.abs(fd)))
    G = jax.jit(jax.grad(rod.energy))
    Hc = np.asarray(jax.hessian(rod.energy)(q))
    cols = rng.choice(q.size, 10, replace=False)
    fdH = np.stack([(np.asarray(G(q.at[j].add(h))) - np.asarray(G(q.at[j].add(-h)))) / (2 * h) for j in cols], 1)
    rel_h = float(np.max(np.abs(Hc[:, cols] - fdH)) / np.max(np.abs(fdH)))
    sym = float(np.max(np.abs(Hc - Hc.T)) / np.max(np.abs(Hc)))
    out["derivatives"] = dict(grad_rel_err=rel_g, hess_rel_err=rel_h, hess_asym=sym)
    print(f"   gradient: max |AD - FD| / max |FD| = {rel_g:.2e} over 40 entries")
    print(f"   Hessian:  max |AD - FD| / max |FD| = {rel_h:.2e} over 10 columns; asymmetry {sym:.1e}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "invariance.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
