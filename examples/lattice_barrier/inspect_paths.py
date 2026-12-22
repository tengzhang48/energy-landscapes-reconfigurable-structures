"""Compare saved compression paths with Fig. A.1 and inspect critical-mode parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from reconfig.models.holey_lattice import A, R

from mechanics import HoleyLattice

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "verification" / "holey_lattice" / "reference_data"


def _reference(name):
    data = np.load(SOURCE / f"FigAppendix1_{name}.npz")
    return {key: data[key].copy() for key in data.files}


def _sorted(x, y):
    order = np.argsort(x)
    return x[order], y[order]


def compare(tag, top_mode):
    path = HERE / "results" / f"compression_{tag}.npz"
    data = np.load(path)
    ua = data["control"]
    fa = data["reaction"]
    us = data["shear"]
    # The perfect model followed its natural sheared branch; Fig. A.1(b) is
    # therefore the applicable support A/B, not the near-zero-shear panel (a).
    ref = _reference("ShearMode")
    xr, fr = _sorted(ref["x1"], ref["y1"])
    xs, sr = _sorted(ref["x3"], ref["y3"])
    mask = (ua >= 0) & (ua <= min(xr[-1], xs[-1]))
    ua_c = ua[mask]
    out = dict(tag=tag, top_mode=top_mode, compared_points=int(mask.sum()),
               ua_range=[float(ua_c.min()), float(ua_c.max())],
               monotonic_ua=bool(np.all(np.diff(ua) >= -1e-10)),
               rmse_axial_force_N=float(np.sqrt(np.mean((fa[mask] - np.interp(ua_c, xr, fr)) ** 2))),
               rmse_shear_mm=float(np.sqrt(np.mean((us[mask] - np.interp(ua_c, xs, sr)) ** 2))),
               final_model=dict(ua=float(ua[-1]), Fa=float(fa[-1]), us=float(us[-1])),
               max_paper_shear_mm=float(sr.max()), max_paper_axial_N=float(fr.max()))
    out["stations"] = []
    for target in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        k = int(np.argmin(np.abs(ua - target)))
        out["stations"].append(dict(ua=float(ua[k]), Fa_model=float(fa[k]), Fa_paper=float(np.interp(ua[k], xr, fr)),
                                    us_model=float(us[k]), us_paper=float(np.interp(ua[k], xs, sr))))
    return out


def critical_parity(tag, top_mode, mesh_size=2.5):
    model = HoleyLattice(mesh_size, top_mode=top_mode)
    eig = np.load(HERE / "results" / f"compression_{tag}_eigen.npz")
    values = eig["eigenvalues"]
    row = int(np.argmin(np.abs(values[:, 0])))
    modes = eig["modes"][row]
    partner = cKDTree(model.mesh.X0).query(np.column_stack([-model.mesh.X0[:, 0], model.mesh.X0[:, 1]]))[1]
    records = []
    base = model.initial(0.0)
    reference = model.coordinates(base, 0.0)
    for j in range(modes.shape[1]):
        mode = modes[:, j]
        variation = model.coordinates(base + mode, 0.0) - reference
        reflected = np.zeros_like(variation)
        reflected[partner, 0] = -variation[:, 0]
        reflected[partner, 1] = variation[:, 1]
        parity = float(np.sum(reflected * variation) / np.sum(variation * variation))
        centre_disp = variation[np.argmin(np.linalg.norm(model.mesh.X0, axis=1))]
        records.append(dict(eigenvalue=float(values[row, j]), reflection_parity=parity,
                            reflection_relative_error=float(np.linalg.norm(reflected - variation) / np.linalg.norm(variation)),
                            central_node_displacement=centre_disp.tolist()))
    return dict(tag=tag, control=float(eig["control"][row]), index=int(eig["indices"][row]), modes=records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fundamental-only", action="store_true")
    args = parser.parse_args()
    if args.fundamental_only:
        output = dict(critical_modes=[
            critical_parity("sym_perfect_shared", "shared"),
            critical_parity("sym_perfect_free", "free"),
        ])
        filename = "symmetric_fundamental_modes.json"
    else:
        reports = [compare("perfect_shared", "shared"), compare("perfect_free", "free")]
        modes = [critical_parity("perfect_shared", "shared"), critical_parity("perfect_free", "free")]
        output = dict(support_comparison=reports, critical_modes=modes)
        filename = "compression_comparison.json"
    (HERE / "results" / filename).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
