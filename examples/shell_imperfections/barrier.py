"""Energy (enthalpy) barrier against pressure for the Fig. 5 shell of Lee et al. 2016 (eta = 100,
Gaussian dimple beta0 = 8.83 deg) at deltā = 0.03, 0.1, 0.3 and 1.

Route: the equilibrium branch of the free shell from the rest state through the fold (branch.follow,
small steps). At a pressure p below p_max the branch holds two states: the prebuckled minimum on the
rising part and, past the fold, the transition state on the descending part. Each is located on the
curve at exactly p and polished by Newton at fixed p; its Hessian index is computed (B3: 0 and 1).
barrier(p) = G(saddle) - G(prebuckled), G = E + pV.

Checks fixed before the run:
B1  the same barrier from the branch: G2 - G1 = integral of V dp along the branch (dG/ds = V dp/ds
    on an equilibrium branch), trapezoid over the branch points; 1 % relative.
B2  the probe route of probing_spherical_shell (pole height imposed, released where the force returns to zero) at two
    pressures of deltā = 0.3 gives the same saddle and barrier (1e-5 relative, pole to 1e-6 R).
B4  local exponent of barrier against p_max - p over the three pressures nearest the fold: 1.5 +/- 0.05.

Writes results/barrier_dbar{d}.txt and results/barrier.npz. Run from the repository root:

    PYTHONPATH=src python examples/shell_imperfections/barrier.py 0.3 [--N 800] [--probe]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_dome as pd  # noqa: E402
import branch  # noqa: E402
import dome  # noqa: E402  (tools of examples/probing_spherical_shell)

RES = HERE / "results"
BETA0 = np.deg2rad(8.83)
ETA = 100.0
FRACS = (0.70, 0.80, 0.90, 0.95, 0.99, 0.995, 0.999)


def _bracket(P, kf, p, descending):
    rng = range(kf + 1, len(P) - 1) if descending else range(0, kf + 1)
    for k in rng:
        if (P[k] - p) * (P[k + 1] - p) <= 0:
            return k
    return None


def barrier_curve(dbar, N=800, fracs=FRACS, ds_max=0.004, wbar_max=30.0, probe=False, tol=None):
    s = pd.make_gaussian_shell(N, ETA, dbar, BETA0)
    pc = dome.p_classic(s.EB)
    t = branch.thickness(s)
    t0 = time.time()
    # the branch: through the fold, down to below the lowest target pressure (p < 0.68 p_max)
    path, scale = branch.follow(s, ds=0.002, ds_max=ds_max, p_drop=1.0 - 0.98 * min(fracs),
                                wbar_max=wbar_max, tol=tol)
    pmax, q_fold, kf = branch.fold(s, path, scale)
    t_branch = time.time() - t0
    P, V = path.p, path.V
    rows, shapes = [], {}
    for f in fracs:
        p = f * pmax
        k_pre = _bracket(P, kf, p, descending=False)
        k_ts = _bracket(P, kf, p, descending=True)
        if k_pre is None or k_ts is None:
            rows.append([f, p / pc] + [np.nan] * 12)
            continue
        z_pre, _ = branch.locate(s, path, scale, k_pre, lambda z, tt: z[-1] - p)
        z_ts, _ = branch.locate(s, path, scale, k_ts, lambda z, tt: z[-1] - p)
        q_pre, _ = dome.newton_at_pressure(s, z_pre[:-1], p, gtol=dome.gtol_of(s, p))
        q_ts, _ = dome.newton_at_pressure(s, z_ts[:-1], p, gtol=dome.gtol_of(s, p))
        G_pre, G_ts = branch.G(s, q_pre, p), branch.G(s, q_ts, p)
        i_pre, w_pre = dome.stability(s, q_pre, p)
        i_ts, w_ts = dome.stability(s, q_ts, p)
        # B1: integral of V dp from the prebuckled point along the branch to the saddle
        pts_p = np.concatenate([[p], P[k_pre + 1:k_ts + 1], [p]])
        pts_V = np.concatenate([[float(s.volume(q_pre))], V[k_pre + 1:k_ts + 1], [float(s.volume(q_ts))]])
        Vr = pts_V[0]
        integral = float(np.sum(0.5 * (pts_V[1:] + pts_V[:-1] - 2 * Vr) * np.diff(pts_p)))
        rows.append([f, p / pc, G_pre, G_ts, G_ts - G_pre, integral, i_pre, i_ts, w_ts[0],
                     branch.wbar(s, q_pre), branch.wbar(s, q_ts), s.max_membrane_strain(q_ts),
                     float(s.volume(q_pre)), float(s.volume(q_ts))])
        shapes[f] = (s.shape(q_pre), s.shape(q_ts))
    rows = np.array(rows, float)
    out = dict(dbar=dbar, N=N, pmax=pmax / pc, wbar_fold=branch.wbar(s, q_fold), t=t, pc=pc,
               rows=rows, t_branch=t_branch, wall=time.time() - t0, n_branch=len(P),
               branch_p=P / pc, branch_wbar=np.array([branch.wbar(s, q) for q in path.q]),
               branch_V=V, shapes=shapes, beta=s.beta)
    if probe:
        out["probe"] = probe_check(s, rows, pc)
    return out


def probe_check(s, rows, pc, fracs=(0.80, 0.95)):
    """B2: the probe route (landscape.probe_route_ts) at two of the pressures."""
    import landscape
    res = []
    for f in fracs:
        r = rows[np.isclose(rows[:, 0], f)][0]
        p = r[1] * pc
        q_pre = dome.equilibrate(s, p, steps=40)
        ts, _ = landscape.probe_route_ts(s, q_pre, p)
        if ts is None:
            res.append([f, np.nan, np.nan, np.nan, np.nan])
            continue
        bar = branch.G(s, ts["q"], p) - branch.G(s, q_pre, p)
        wts = branch.wbar(s, ts["q"])
        idx, _ = dome.stability(s, ts["q"], p)
        res.append([f, bar, (bar - r[4]) / r[4], (wts - r[10]) * branch.thickness(s), idx])
    return np.array(res, float)


def write(out):
    d = out["dbar"]
    t = out["t"]
    hdr = [f"# barrier against pressure, Fig. 5 shell of Lee et al. 2016 (eta = 100, Gaussian beta0 = 8.83 deg), deltā = {d:g}, N = {out['N']}",
           f"# p_max/p_c = {out['pmax']:.7f} (fold at w̄ = {out['wbar_fold']:.4f}); branch {out['n_branch']} points, {out['t_branch']:.0f} s; total {out['wall']:.0f} s",
           "# energies in E t R^2 (model units); barrier/(E t^3) = barrier * eta^2",
           "# p/p_max p/p_c G_pre G_ts barrier barrier_branch_integral index_pre index_ts lowest_eig_ts w̄_pre w̄_ts strain_ts V_pre V_ts"]
    lines = [" ".join(f"{v:.10g}" for v in r) for r in out["rows"]]
    if "probe" in out:
        lines.append("# B2 probe route: p/p_max barrier_probe rel_diff_to_branch pole_diff(R) index")
        lines += ["# " + " ".join(f"{v:.6g}" for v in r) for r in out["probe"]]
    tag = out.get("tag", "")
    hdr.insert(1, f"# branch step ds_max = {out.get('ds_max', 0.004):g} (scaled arclength), branch residual tol = {out.get('tol')}")
    (RES / f"barrier_dbar{d:g}{tag}.txt").write_text("\n".join(hdr + lines) + "\n")
    np.savez(RES / f"barrier_dbar{d:g}{tag}.npz", rows=out["rows"], pmax=out["pmax"], wbar_fold=out["wbar_fold"],
             branch_p=out["branch_p"], branch_wbar=out["branch_wbar"], branch_V=out["branch_V"], beta=out["beta"],
             **{f"pre_r_{f:g}": v[0][0] for f, v in out["shapes"].items()},
             **{f"pre_z_{f:g}": v[0][1] for f, v in out["shapes"].items()},
             **{f"ts_r_{f:g}": v[1][0] for f, v in out["shapes"].items()},
             **{f"ts_z_{f:g}": v[1][1] for f, v in out["shapes"].items()},
             **({"probe": out["probe"]} if "probe" in out else {}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dbars", nargs="+", type=float)
    ap.add_argument("--N", type=int, default=800)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--ds_max", type=float, default=0.004)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tol", type=float, default=None)
    a = ap.parse_args()
    for d in a.dbars:
        out = barrier_curve(d, N=a.N, probe=a.probe, ds_max=a.ds_max, tol=a.tol)
        out["tag"] = a.tag
        out["ds_max"] = a.ds_max
        out["tol"] = a.tol if a.tol is not None else "default 1e-9 (N/200)^2"
        write(out)
        r = out["rows"]
        print(f"deltā={d:g}: p_max/p_c={out['pmax']:.6f}, branch {out['n_branch']} pts {out['t_branch']:.0f}s, total {out['wall']:.0f}s", flush=True)
        for row in r:
            if np.isfinite(row[4]):
                print(f"   p/pmax={row[0]:.3f} barrier={row[4]:.6e} B1 rel={(row[5]-row[4])/row[4]:+.2e} idx pre/ts={int(row[6])}/{int(row[7])} w̄ts={row[10]:.3f}", flush=True)
        if "probe" in out:
            print("   B2:", out["probe"].tolist(), flush=True)
