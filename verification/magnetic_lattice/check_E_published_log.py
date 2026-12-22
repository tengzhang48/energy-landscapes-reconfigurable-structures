"""Check E: the centre-peak state against the authors' log.

    PYTHONPATH=src python verification/magnetic_lattice/check_E_published_log.py <zenodo folder> <state.npz>

<state.npz> holds a ribbon state computed with examples/magnetic_ribbon: either its
results/states.npz (key ``X_C``, the centre state, one element across the width) or keys ``X`` and
``n_y``. The state is mapped onto
the authors' full mesh: every node of the ribbon part takes the position of the example node
at the same (x, z) with its y scaled as in the example (uniform across the width); pad nodes are
moved by the box compression (x times 0.7), as the authors' remap does. The spring energy of the
authors' data file at these positions (their logged PotEng: improper_style octa adds no energy),
and with gravity (counted from the magnetic stage on), is compared with their log: after the
relaxation, PotEng = 224.95455 per atom (springs only); at step 0 of the field ramp, 224.95835
per atom (springs and gravity).

Writes results/check_E_published_log.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples" / "magnetic_ribbon"))
sys.path.insert(0, str(HERE))

import reconfig.jax  # noqa: E402,F401
import jax.numpy as jnp  # noqa: E402

import ribbon as rb  # noqa: E402
from reconfig.models import magnetic_lattice as ml  # noqa: E402
from check_A_published import read_lammps_data  # noqa: E402

LOG_RELAX_END = 224.95455        # Lmag-cw/log.lammps, relax run, step 2000000 (springs only)
LOG_RAMP_START = 224.95835       # Lmag-cw/log.lammps, B_inc run, step 0 (springs + gravity)
LOG_RELAX_SPREAD = (224.95439, 224.95498)   # min and max of PotEng over the last 0.05 s of the relaxation


def map_to_full(Xfull_ref, Xm_ref, Xm_def, fixed_full):
    """Positions of the authors' nodes from a width-uniform example state."""
    from scipy.spatial import cKDTree
    # example nodes keyed by (x, z) of the reference; y-scaling from the edge node
    key = np.round(Xm_ref[:, [0, 2]], 6)
    edge = np.isclose(Xm_ref[:, 1], Xm_ref[:, 1].max())
    tree = cKDTree(key[edge])
    out = Xfull_ref.copy()
    rib = ~fixed_full
    d, j = tree.query(np.round(Xfull_ref[rib][:, [0, 2]], 6))
    if d.max() > 1e-4:
        raise ValueError(f"unmatched node (distance {d.max():.2e})")
    idx_edge = np.where(edge)[0][j]
    P = Xm_def[idx_edge]
    out[rib, 0] = P[:, 0]
    out[rib, 2] = P[:, 2]
    out[rib, 1] = Xfull_ref[rib, 1] * (P[:, 1] / Xm_ref[idx_edge, 1])
    out[fixed_full, 0] *= rb.COMPRESSION
    return out


def main(zenodo, state):
    base = Path(zenodo) / "uniform-B-reconfiguration-simulations"
    data = read_lammps_data(base / "lammps" / "Lmag-cw" / "creased_ribbon_3D_E2p1_rho2-cube-lattice.lam")
    atoms = data["Atoms"][np.argsort(data["Atoms"][:, 0])]
    Xc = atoms[:, 3:6]                                 # centred reference, as in the data file
    n_atoms = len(Xc)
    kc = dict((int(r[0]), r[1]) for r in data["Bond Coeffs"])
    bd = data["Bonds"].astype(np.int64)
    bonds = jnp.asarray(bd[:, 2:4] - 1)
    kb = jnp.asarray(np.array([kc[int(t)] for t in bd[:, 1]]))
    mtype = dict((int(r[0]), r[1]) for r in data["Masses"])
    mass = jnp.asarray(np.array([mtype[int(t)] for t in atoms[:, 2]]))
    fixed_full = (Xc[:, 0] < -37.5) | (Xc[:, 0] > 37.5)
    S = np.load(state)
    Xs, n_y = (S["X_C"], 1) if "X_C" in S.files else (S["X"], int(S["n_y"]))
    r = rb.Ribbon(n_y=n_y, mode="xyz")
    X = map_to_full(Xc, r.X, Xs, fixed_full)
    x = jnp.asarray(X)
    d = x[bonds[:, 0]] - x[bonds[:, 1]]
    e_spring = float(jnp.sum(kb * jnp.sum(d * d, axis=1)))
    e_grav = float(ml.gravity_energy(x[:, 2], mass, rb.GRAV))
    res = dict(per_atom_springs=e_spring / n_atoms, per_atom_springs_gravity=(e_spring + e_grav) / n_atoms,
               log_relax_end=LOG_RELAX_END, log_ramp_start=LOG_RAMP_START, log_relax_spread=LOG_RELAX_SPREAD,
               reference_per_atom=238.762872, n_atoms=n_atoms, state=Path(state).name)
    res["diff_springs_total"] = (res["per_atom_springs"] - LOG_RELAX_END) * n_atoms
    res["diff_with_gravity_total"] = (res["per_atom_springs_gravity"] - LOG_RAMP_START) * n_atoms
    res["deformation_part_log_total"] = (LOG_RELAX_END - 238.762872) * n_atoms
    print(f"spring energy per atom: {res['per_atom_springs']:.5f} (log after relaxation {LOG_RELAX_END}; spread over "
          f"the last 0.05 s {LOG_RELAX_SPREAD[0]}-{LOG_RELAX_SPREAD[1]})")
    print(f"springs + gravity per atom: {res['per_atom_springs_gravity']:.5f} (log at the start of the ramp "
          f"{LOG_RAMP_START})")
    print(f"difference in total code units: springs {res['diff_springs_total']:.1f}, with gravity "
          f"{res['diff_with_gravity_total']:.1f}; the logged change from the reference is "
          f"{res['deformation_part_log_total']:.1f}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "check_E_published_log.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
