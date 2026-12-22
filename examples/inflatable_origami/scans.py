"""Part 2, continued: how the landscape depends on the stiffness ratios, and the inflation constraint.

    python examples/inflatable_origami/scans.py           # about 25 min on one core of a shared machine
    python examples/inflatable_origami/scans.py --mep     # only the path comparison (1 min)
    python examples/inflatable_origami/scans.py --finish  # only the downhill finish of II-B*, II-B43.6

- kappa_c of every design: the bending stiffness above which the expanded minimum no longer exists
  (followed from small kappa until its lowest Hessian eigenvalue reaches zero, then bisected);
- the same for III-C with facets ten times softer and stiffer (rho = 1e2, 1e4);
- the barriers of every design at kappa = 1e-8 (bending negligible), against Delta_max;
- III-C with the rest angles of the hinges moved towards the expanded state (rest = 0.25, 1);
- the energy along the minimum energy path of III-C against the volume-controlled path at equal volume;
- the flat side of the descents of II-B* and II-B43.6, continued downhill from where the descent stopped;
- the curve of equilibria under pressure followed by arc length from the flat state
  (folds of the pressure: deployment and folding pressures; folds of the volume: where volume control must
  jump) for III-C, II-B*, II-B and II-neg (log h < 0, next to II-B*), and I-A*;
Writes results/scans.json.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import geometry as G  # noqa: E402
import landscape as LS  # noqa: E402
import model as M  # noqa: E402
import run as R  # noqa: E402


def mep_comparison():
    """The energy along the minimum energy path against the volume-controlled path at equal volume (III-C;
    every point of the path from the transition state, against a volume path with 501 steps)."""
    t = time.time()
    lr = R.landscape_of("III-C", kappa=R.KAPPA, mep=True, curve=False)
    u = M.Unit(R.DESIGNS["III-C"], kappa=R.KAPPA, rho=R.RHO)
    fine = LS.volume_path(u, u.params(), n=501)
    c = LS.mep_over_path(lr["_mep_full"], fine, fine["V_c"])
    c.update(path_all_converged=bool(np.asarray(fine["ok"]).all()), seconds=time.time() - t)
    print(f"minimum energy path / volume path at equal V (III-C): {c}", flush=True)
    return c


def finish_flat_side(names=("II-B*", "II-B43.6")):
    """The designs whose descent from the transition state stopped on the flat side before the flat minimum
    (run.py, mep.ends_relaxed): continue downhill from where it stopped (landscape.finish_downhill)."""
    out = {}
    for name in names:
        t = time.time()
        lr = R.landscape_of(name, kappa=R.KAPPA, mep=True, curve=False)
        if lr["mep"]["ends_relaxed"][0]:
            out[name] = dict(note="the flat-side end was already relaxed into the flat minimum")
            continue
        u = M.Unit(R.DESIGNS[name], kappa=R.KAPPA, rho=R.RHO)
        f = LS.finish_downhill(u, u.params(), lr["_mep_flat_end"], lr["_xf"], lr["_xe"])
        f["seconds"] = time.time() - t
        out[name] = f
        print(f"finish downhill {name}: {f}", flush=True)
    return out


def main():
    t0 = time.time()
    out = {}
    D = R.DESIGNS
    for name in ("III-C", "II-B*", "II-B43.6", "II-B", "I-A*", "I-A", "II-neg"):
        k0 = 1e-8 if name.startswith("I-") else 1e-7
        t = time.time()
        kc = LS.kappa_critical(D[name], R.RHO, 0.0, k_start=k0)
        kc["seconds"] = time.time() - t
        out[f"kappa_c {name}"] = kc
        print(f"kappa_c {name}: [{kc['lo']}, {kc['hi']}] ({kc['seconds']:.0f} s)", flush=True)
    for rho in (1e2, 1e4):
        kc = LS.kappa_critical(D["III-C"], rho, 0.0, k_start=1e-7)
        out[f"kappa_c III-C rho={rho:g}"] = kc
        print(f"kappa_c III-C rho={rho:g}: [{kc['lo']}, {kc['hi']}]", flush=True)
    # barriers with bending negligible
    for name in ("III-C", "II-B*", "II-B", "I-A*", "II-neg"):
        lr = R.landscape_of(name, kappa=1e-8, mep=False, curve=False)
        out[f"kappa=1e-8 {name}"] = dict(barrier_forward=lr.get("barrier_forward"), barrier_back=lr.get("barrier_back"),
                                         ts=lr["ts"], states=lr["states"], zero_crossings=lr["zero_crossings"],
                                         tilt=lr["tilt"], D_max=G.design_features(D[name])["D_max"])
        print(f"kappa=1e-8 {name}: barriers {lr.get('barrier_forward')} / {lr.get('barrier_back')}", flush=True)
    # rest angles towards the expanded state (the silicone was cured in the deployed state, SI p. 20)
    for rest in (0.25, 1.0):
        lr = R.landscape_of("III-C", kappa=R.KAPPA, rest=rest, mep=False, curve=False)
        out[f"rest={rest:g} III-C"] = dict(states=lr["states"], ts=lr["ts"], zero_crossings=lr["zero_crossings"],
                                          barrier_forward=lr.get("barrier_forward"),
                                          barrier_back=lr.get("barrier_back"), tilt=lr["tilt"])
        print(f"rest={rest:g}: {lr['states']} TS {lr['ts'].get('E')}", flush=True)
    out["mep_over_volume_path III-C"] = mep_comparison()
    out["finish_flat_side"] = finish_flat_side()
    # the curve of equilibria under pressure, followed by arc length from the flat state
    for name in ("III-C", "II-B*", "II-B", "II-neg", "I-A*"):
        u = M.Unit(D[name], kappa=R.KAPPA, rho=R.RHO)
        prm = u.params()
        t = time.time()
        c = LS.pressure_curve(u, prm)
        Vn = c["V"] / c["V_c"]
        zc = [i for i in range(1, len(c["p"]) - 1) if np.sign(c["p"][i]) != np.sign(c["p"][i + 1])]
        L = u.landscape(prm)
        stat = []
        for i in zc:
            x, okk = LS.refine_saddle(L, c["X"][i], gtol=1e-10)
            pt = LS.classify(L, x, tol=LS.EIG_TOL)
            stat.append(dict(V=u.volume(x) / c["V_c"], E=L.E(x), kind=pt.kind, index=pt.index, refined=bool(okk)))
        keep = np.unique(np.linspace(0, len(Vn) - 1, 600).astype(int))
        out[f"pressure_curve {name}"] = dict(
            log10_h=G.design_features(D[name])["log10_h"], V=Vn[keep], p=c["p"][keep], E=c["E"][keep],
            folds_p=[dict(V=float(Vn[i]), p=float(c["p"][i]), E=float(c["E"][i])) for i in c["folds_p"]],
            folds_V=[dict(V=float(Vn[i]), p=float(c["p"][i]), E=float(c["E"][i])) for i in c["folds_V"]],
            stationary=stat, converged=c["converged"], message=c["message"], V_end=float(Vn[-1]),
            n_points=len(Vn), seconds=time.time() - t)
        print(f"pressure curve {name}: folds of p {out[f'pressure_curve {name}']['folds_p']}, "
              f"folds of V {out[f'pressure_curve {name}']['folds_V']}, p = 0: {stat}, end V/Vc {Vn[-1]:.3f} "
              f"({time.time() - t:.0f} s)", flush=True)
    out["seconds"] = time.time() - t0
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "scans.json").write_text(json.dumps(R._json(out), indent=1))
    print(f"done in {out['seconds']:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:] in (["--mep"], ["--finish"]):   # one part only, merged into results/scans.json
        p = HERE / "results" / "scans.json"
        sc = json.loads(p.read_text())
        if sys.argv[1] == "--mep":
            sc["mep_over_volume_path III-C"] = R._json(mep_comparison())
        else:
            sc["finish_flat_side"] = R._json(finish_flat_side())
        p.write_text(json.dumps(sc, indent=1))
    else:
        main()
