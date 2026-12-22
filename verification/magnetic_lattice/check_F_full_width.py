"""Check F: a state of the reduced ribbon relaxed in the authors' full-width model.

    PYTHONPATH=src python verification/magnetic_lattice/check_F_full_width.py <zenodo folder> <state.npz> [y]

The state (computed with one element across the width) is mapped onto the authors' mesh
(check E) and relaxed there with L-BFGS, with all 27 elements across the width: y free
(``y`` = "free", the buckling stage) or frozen at the mapped values ("frozen", the field
stage). Field off. Reported: the shape change (largest node displacement, peak height,
segment inclinations), the ribbon's elastic energy before and after, and the change of the
logged quantity (springs) to compare with the authors' log. Uses the GPU if there is one.

Writes results/check_F_full_width_<y>.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples" / "magnetic_ribbon"))
sys.path.insert(0, str(HERE))

import reconfig.jax as rj  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import ribbon as rb  # noqa: E402
from reconfig.models import magnetic_lattice as ml  # noqa: E402
from check_A_published import read_inp, MU, LAM, RHO  # noqa: E402
from check_E_published_log import map_to_full, LOG_RELAX_END  # noqa: E402


def segment_angles(X, Xc):
    out = []
    for a, b in [(12.6, 31.3), (36.4, 57.1), (62.2, 80.9)]:
        sel_a = np.isclose(Xc[:, 0], a - 46.75, atol=1e-3) & np.isclose(Xc[:, 2], 0.0, atol=1e-3)
        sel_b = np.isclose(Xc[:, 0], b - 46.75, atol=1e-3) & np.isclose(Xc[:, 2], 0.0, atol=1e-3)
        pa, pb = X[sel_a].mean(axis=0), X[sel_b].mean(axis=0)
        out.append(float(np.degrees(np.arctan2(pb[2] - pa[2], pb[0] - pa[0]))))
    return out


def main(zenodo, state, ymode="free"):
    base = Path(zenodo) / "uniform-B-reconfiguration-simulations"
    X0, H = read_inp(base / "matlab" / "creased_ribbon_3D_01mm_m03_t18c09_1207.inp")
    Xc = X0 - np.array([rb.X_CENTRE, 0.0, rb.Z_CENTRE])
    lat = ml.build_lattice(Xc, H, MU, LAM, RHO)
    fixed = (Xc[:, 0] < -37.5) | (Xc[:, 0] > 37.5)
    S = np.load(state)
    Xs, n_y = (S["X_C"], 1) if "X_C" in S.files else (S["X"], int(S["n_y"]))
    r1 = rb.Ribbon(n_y=n_y, mode="xyz")
    Xm = map_to_full(Xc, r1.X, Xs, fixed)
    free = np.where(~fixed)[0]
    comps = np.array([0, 1, 2]) if ymode == "free" else np.array([0, 2])
    fn, cp = jnp.asarray(free), jnp.asarray(comps)
    base_j = jnp.asarray(Xm)
    pad_el = np.all(fixed[H], axis=1)
    rib = jnp.asarray(~pad_el)
    mass = lat.mass

    def positions(u):
        return base_j.at[fn[:, None], cp[None, :]].set(u.reshape(-1, len(comps)))

    def energy(u):
        x = positions(u)
        return (lat.elastic_energy(x) + ml.wall_lj93_energy(x[:, 2], rb.WALL["z"], rb.WALL["eps"], rb.WALL["sigma"],
                                                              rb.WALL["rc"]) + ml.gravity_energy(x[:, 2], mass, rb.GRAV))

    def ribbon_elastic(x):
        """Elastic energy of the ribbon elements (I1 part measured from the reference, plus volumetric)."""
        Xe = jnp.asarray(Xc)[lat.hexes]
        J = jnp.einsum("gai,maj->mgji", ml.DNDXI, Xe)
        det = ml._det3(J)
        dNdX = jnp.einsum("gai,mgij->mgaj", ml.DNDXI, jnp.linalg.inv(J))
        F = jnp.einsum("mai,mgaj->mgij", x[lat.hexes], dNdX)
        i1 = jnp.sum(0.5 * MU * det * jnp.sum(F * F, axis=(2, 3)), axis=1) - 1.5 * MU * lat.v0
        Jv = ml.hex_volumes(x, lat.hexes) / lat.v0
        vol = lat.v0 * (-MU * jnp.log(Jv) + 0.5 * LAM * jnp.log(Jv) ** 2)
        return float(jnp.sum(jnp.where(rib, i1 + vol, 0.0))), float(jnp.sum(jnp.where(rib, i1, 0.0)))

    u0 = jnp.asarray(Xm[free][:, comps].ravel())
    e0, i1_0 = ribbon_elastic(jnp.asarray(Xm))
    t0 = time.time()
    res = rj.minimize(energy, u0, gtol=1e-4, max_step=0.05, max_iter=60000)
    X = np.asarray(positions(jnp.asarray(res.x)))
    e1, i1_1 = ribbon_elastic(jnp.asarray(X))
    springs = float(lat.spring_energy(jnp.asarray(X)))
    out = dict(y=ymode, lbfgs=dict(message=res.message, iterations=res.iterations, grad_max=res.grad_max,
                                    seconds=time.time() - t0),
               max_node_displacement=float(np.abs(X - Xm).max()),
               peak_height_mm_before=float(0.1 * (Xm[:, 2].max() - rb.WALL["z"])),
               peak_height_mm_after=float(0.1 * (X[:, 2].max() - rb.WALL["z"])),
               segment_angles_before=segment_angles(Xm, Xc), segment_angles_after=segment_angles(X, Xc),
               ribbon_elastic_before=e0, ribbon_elastic_after=e1, ribbon_I1_change_before=i1_0,
               ribbon_I1_change_after=i1_1, springs_per_atom_after=springs / len(Xc),
               log_relax_end=LOG_RELAX_END, width_spread_z_after=float(0.0))
    # spread of z across the width at fixed (x, z)-line: twist or anticlastic curvature
    key = np.round(Xc[~fixed][:, [0, 2]], 4)
    zs = X[~fixed, 2]
    order = np.lexsort((key[:, 1], key[:, 0]))
    k, z = key[order], zs[order]
    brk = np.r_[0, np.nonzero(np.any(np.diff(k, axis=0) != 0, axis=1))[0] + 1, len(k)]
    out["width_spread_z_after"] = float(max(z[a:b].max() - z[a:b].min() for a, b in zip(brk[:-1], brk[1:])))
    print(json.dumps({k: v for k, v in out.items()}, indent=1))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"check_F_full_width_{ymode}.json").write_text(json.dumps(out, indent=1))
    return out, X


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "free")
