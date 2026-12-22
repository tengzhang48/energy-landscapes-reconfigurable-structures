"""Magnetic ribbon (Wang et al., Device 2026): the switching sequences of Fig. 2 and the landscape behind them.

    python examples/magnetic_ribbon/run.py            # quasi-static Fig. 2 at b = 0.01, with checks (minutes, CPU)
    python examples/magnetic_ribbon/run.py --b 0.02   # the field strength stated in the paper

The model is the authors' magnetic lattice (``reconfig.models.magnetic_lattice``) with their
geometry, material, adhesion, gravity, boundary conditions and magnetisation tables (SETUP.md),
one element across the width (the field stage freezes y; see SETUP.md and
verification/magnetic_lattice).

1. The three stable states without a field (results/states.npz from ``states.py``; computed here
   if missing): centre peak along the authors' buckling path, left and right peaks by the field.
2. The authors' field protocol, quasi-statically, for the four magnetisation patterns: the field
   is raised at the start angle from the centre state, then rotated twice by 180 deg; each state
   is followed until it disappears (a fold), and the ribbon slides to the state it falls into.
3. Checks: the shapes at the stage ends against Fig. 2 and S3 (quasi-static protocol, and the full
   damped dynamics where its result files exist: ``dynamics_batch.py``); this model's dynamic
   kinetic-energy peaks against those of the authors' logs (tolerance in expected.toml); that each
   quasi-static fold comes before the dynamic peak of its switch; and that the dynamics and the
   quasi-static protocol are in the same minimum at the end of the first rotation. The delay of each
   dynamic switch after its fold is printed as a result.

Energies in code units (1e-10 J = 1e-4 uJ), angles in degrees from +x towards +z.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import reconfig.jax  # noqa: E402,F401
from reconfig.checks import compare  # noqa: E402

import ribbon as rb  # noqa: E402
import solvers  # noqa: E402
import landscape_tools as lt  # noqa: E402

# The paper's Fig. 2 (and Fig. S3 for the right pattern): state at the end of each stage
PAPER = {"left": ("L", "R", "L"), "right": ("R", "L", "R"), "center": ("R", "C", "L"), "flat": ("C", "C", "C")}


def load_states(log=print):
    f = HERE / "results" / "states.npz"
    if not f.exists():
        import states
        log("results/states.npz not found: computing the states (a few minutes)")
        states.main()
    S = np.load(f)
    return {k: S[k] for k in S.files}


def run(b=rb.B_CODE, step=3.0, log=print):
    t0 = time.time()
    S = load_states(log)
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    N = solvers.RibbonNewton(r.energy, r.plan())
    out = dict(b=b, step=step, states={}, protocol={})
    args0 = (r.field(0.0, 0.0), r.coeff["flat"])
    for name in ("C", "L", "R"):
        res = N.newton_minimize(np.asarray(r.u_of(S[f"X_{name}"])), args0, gtol=1e-8, max_step=0.05)
        idx, w, _ = N.index(res.x, args0, k=2)
        d = lt.state_of(r, res.x)
        out["states"][name] = dict(label=d["state"], energy=res.energy, grad_max=res.grad_max, index=int(idx),
                                   lowest=float(w[0]), peak_x_mm=d["peak_x_mm"], peak_height_mm=d["peak_height_mm"],
                                   inclines=[d[s]["incline_deg"] for s in ("left", "centre", "right")])
        log(f"{name}: label {d['state']}, E = {res.energy:.3f}, index {idx}, lowest eigenvalue {w[0]:.4g}, "
            f"peak {d['peak_height_mm']:.3f} mm at x = {d['peak_x_mm']:+.3f} mm")
    uC = np.asarray(r.u_of(S["X_C"]))
    for case in ("left", "right", "center", "flat"):
        p = lt.qs_protocol(r, N, uC, case, b, step=step, log=log)
        out["protocol"][case] = p
        log(f"{case}: stage states {p['stage_states']}; switches " +
            ", ".join(f"{e['from_state']}->{e['to_state']} at {e['phi_exists']:.1f} deg" for e in p["events"]))
    out["seconds"] = time.time() - t0
    return out


def dynamic_peak(case, stage):
    """The largest kinetic energy of this model's damped dynamics (b = 0.01, 200 ns) in a stage: rotation 1 (with
    the pause after it) from the full run; rotation 2 from the run resumed after the pause if present, else from the
    CPU window. Returns dict(phi, t, source, censored) or None; censored: the peak comes after the field has stopped
    (in the pause), so the switch angle is not measured."""
    import dynamics as dyn
    f1 = HERE / "results" / f"dynamics_{case}_b0.01_dt0.002.npz"
    if stage == "rotate1":
        if not f1.exists():
            return None
        D = np.load(f1)
        rows = np.concatenate([D["rotate1"], D["pause"]])
        k = int(np.argmax(rows[:, 2]))
        return dict(phi=float(rows[k, 1]), t=float(rows[k, 0]), source="full run",
                    censored=bool(k >= len(D["rotate1"])))
    f2 = HERE / "results" / f"dynamics_{case}_b0.01_dt0.002_resumed.npz"
    if f2.exists():
        D = np.load(f2)
        rows = np.concatenate([D["rotate2"], D["final"]])
        k = int(np.argmax(rows[:, 2]))
        return dict(phi=float(rows[k, 1]), t=float(rows[k, 0]), source="full run (resumed after the pause)",
                    censored=bool(k >= len(D["rotate2"])))
    w = HERE / "results" / f"window_{case}_{stage}.json"
    if not w.exists():
        return None
    W = json.loads(w.read_text())
    st = {s.name: s for s in dyn.protocol(case)}["rotate2"]
    t_start = sum(s.duration for s in dyn.protocol(case)[:4])
    t = t_start + (W["phi_peak_kinetic"] - st.phi0) / st.dphi * st.duration
    return dict(phi=float(W["phi_peak_kinetic"]), t=float(t), source="CPU window", censored=False)


def fold_time(case, stage, p):
    """Protocol time (time units) at which the field reaches angle p (rotations) or strength p (the ramp)."""
    import dynamics as dyn
    prot = dyn.protocol(case)
    k = [s.name for s in prot].index(stage)
    st, t0 = prot[k], sum(s.duration for s in prot[:k])
    if stage == "ramp":
        return t0 + p / rb.B_CODE * st.duration
    return t0 + (p - st.phi0) / st.dphi * st.duration


def main_switches(r):
    """The main switch of each stage of the quasi-static protocol (largest energy released): (case, stage, fold)."""
    out = []
    for case in ("left", "right", "center"):
        P = r["protocol"][case]
        if P["ramp_events"]:
            out.append((case, "ramp", max(P["ramp_events"], key=lambda x: x["energy_drop"])["b"]))
        for stage in ("rotate1", "rotate2"):
            ev = [x for x in P["events"] if x.get("stage") == stage]
            if ev:
                out.append((case, stage, max(ev, key=lambda x: x["energy_drop"])["phi_exists"]))
    return out


def delay_table(r):
    """Fold of each main switch (quasi-static) against the kinetic-energy peaks of this model's dynamics and of
    the authors' logs: angles and the delay in time units (0.1 ms) after the fold."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    rows = []
    for case, stage, fold in main_switches(r):
        tf = fold_time(case, stage, fold)
        if stage == "ramp":
            f = HERE / "results" / f"dynamics_{case}_b0.01_dt0.002.npz"
            if not f.exists():
                continue
            R = np.load(f)["ramp"]
            k = int(np.argmax(R[:, 2]))
            peak = dict(phi=rb.B_CODE * float(R[k, 0]) / 1000.0, t=float(R[k, 0]), source="full run", censored=False)
            e = exp.get(f"b_{case}_ramp")
            ta = fold_time(case, stage, e["value"]) if e else None
        else:
            peak = dynamic_peak(case, stage)
            e = exp.get(f"angle_{case}_{stage}")
            ta = fold_time(case, stage, e["value"]) if e else None
        if peak is None:
            continue
        rows.append(dict(case=case, stage=stage, fold=fold, t_fold=tf, peak=peak["phi"], t_peak=peak["t"],
                         delay=peak["t"] - tf, censored=peak["censored"], source=peak["source"],
                         authors=None if e is None else e["value"], authors_delay=None if ta is None else ta - tf))
    return rows


def dynamics_end_states(r, b=rb.B_CODE):
    """The state at the end of the first rotation and pause in the damped dynamics, relaxed at the field there,
    against the quasi-static protocol at the same field: same minimum if the energies agree to 1e-3 code units
    (energies are about 1e7). Returns {case: (E_dynamics, E_quasistatic, look_dynamics, look_quasistatic,
    largest distance in mm of the dynamic state from that minimum)}."""
    out = {}
    files = {c: HERE / "results" / f"dynamics_{c}_b0.01_dt0.002.npz" for c in ("left", "right", "center")}
    if not all(f.exists() for f in files.values()):
        return out
    S = np.load(HERE / "results" / "states.npz")
    rr = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    N = solvers.RibbonNewton(rr.energy, rr.plan())
    for c, f in files.items():
        phi_end = 0.0 if c in ("left", "right") else 182.0
        rows = [x for x in r["protocol"][c]["rows"] if abs(x["phi"] - phi_end) < 1e-9]
        if not rows:
            continue
        u_dyn = np.load(f)["end_pause"].astype(float)
        res = N.newton_minimize(u_dyn, (rr.field(b, phi_end), rr.coeff[c]), gtol=1e-6, max_step=0.1)
        move = 0.1 * float(np.abs(res.x - u_dyn).max())                 # mm
        out[c] = (res.energy, rows[0]["energy"], lt.state_of(rr, res.x)["state"], rows[0]["label"], move)
    return out


def check(r):
    """(name, status, detail) for every check: status PASS, FAIL, or NOT DECIDED (the measurement cannot decide it).
    The quasi-static folds are not compared with the dynamic peaks by a tolerance (they are different quantities;
    their difference is reported by ``delay_table``); what is tested is the order: the fold comes first."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    out = []

    def add(name, ok, detail):
        out.append((name, "PASS" if ok else "FAIL", detail))

    for name in ("C", "L", "R"):
        s = r["states"][name]
        add(f"{name} is a stable state without field", s["index"] == 0 and s["grad_max"] < 1e-6 and s["label"] == name,
            f"index {s['index']}, |g| {s['grad_max']:.1e} (limit 1e-6), label {s['label']}")
    for case, seq in PAPER.items():
        st = r["protocol"][case]["stage_states"]
        got = (st["ramp"], st["rotate1"], st["rotate2"])
        add(f"{case}-magnetised: shapes at the stage ends (quasi-static protocol) as in Fig. 2/S3", got == seq,
            f"{'-'.join(got)} vs paper {'-'.join(seq)}")
    if r["b"] != rb.B_CODE:
        return out
    for case, seq in PAPER.items():                       # the full dynamics, where it has been run
        got = dynamics_stage_states(case)
        if got is not None:
            add(f"{case}-magnetised: shapes at the stage ends (full damped dynamics) as in Fig. 2/S3", got == seq,
                f"{'-'.join(got)} vs paper {'-'.join(seq)}")
    for row in delay_table(r):
        tag = f"{row['case']}, {row['stage']}"
        unit = "" if row["stage"] == "ramp" else " deg"
        add(f"{tag}: the quasi-static fold comes before this model's dynamic peak", row["delay"] > 0,
            f"fold {row['fold']:.5g}{unit} at t = {row['t_fold']:.0f}, peak {row['peak']:.5g}{unit} at t = "
            f"{row['t_peak']:.0f}")
        if row["authors"] is not None:
            add(f"{tag}: the quasi-static fold comes before the authors' dynamic peak", row["authors_delay"] > 0,
                f"fold {row['fold']:.5g}{unit}, authors' peak {row['authors']:.5g}{unit}")
        e = exp.get(f"b_{row['case']}_ramp") if row["stage"] == "ramp" else exp.get(f"angle_{row['case']}_{row['stage']}")
        if e is None:
            continue
        name = f"{tag}: this model's dynamic peak against the authors'"
        if row["censored"]:
            out.append((name, "NOT DECIDED", f"this model's peak comes after the field stopped ({row['peak']:.1f}{unit}, "
                        f"in the pause); the authors' is at {e['value']:.5g}{unit} during the rotation; the tolerance "
                        f"({e['tol']:g}{unit}: {e['basis']}) is not applied"))
            continue
        d = row["peak"] - e["value"]
        if row["stage"] != "ramp":
            d = (d + 180.0) % 360.0 - 180.0        # the peak angle taken within 180 deg of the authors'
        # the detail from compare() (angles without per cent), the test as written (|d| <= tol)
        _, _, detail = compare(name, e["value"] + d, e["value"], e["tol"], e["basis"],
                               f"{e['from']}; this model: {row['source']}", unit=unit.strip(),
                               percent=row["stage"] == "ramp")
        add(name, abs(d) <= e["tol"], detail)
    for case, (e_dyn, e_qs, look_dyn, look_qs, move) in dynamics_end_states(r).items():
        add(f"{case}, end of rotation 1: dynamics and quasi-static protocol in the same minimum", abs(e_dyn - e_qs) < 1e-3,
            f"E {e_dyn:.4f} vs {e_qs:.4f} ({look_dyn} vs {look_qs}); difference {e_dyn - e_qs:+.1e} (limit 1e-3 code "
            f"units); the dynamic state is {move:.4f} mm from it")
    return out


def dynamics_stage_states(case):
    """Shapes at the ends of the ramp (hold), rotation 1 (pause) and rotation 2 (final hold) in the full damped
    dynamics, by this example's shape measure; None unless the run resumed after the pause exists."""
    f1 = HERE / "results" / f"dynamics_{case}_b0.01_dt0.002.json"
    f2 = HERE / "results" / f"dynamics_{case}_b0.01_dt0.002_resumed.json"
    if not (f1.exists() and f2.exists()):
        return None
    s1, s2 = json.loads(f1.read_text())["stages"], json.loads(f2.read_text())["stages"]
    return (s1["hold"]["state"], s1["pause"]["state"], s2["final"]["state"])


def print_checks(res):
    checks = check(res)
    width = max(len(n) for n, _, _ in checks)
    print("\nchecks:")
    for n, st, d in checks:
        print(f"  {st:<11s} {n:<{width}}  {d}")
    if res["b"] == rb.B_CODE:
        print("\ndelay of the dynamic switch after the quasi-static fold (time unit 0.1 ms):")
        for row in delay_table(res):
            unit = "" if row["stage"] == "ramp" else " deg"
            more = " (the peak comes in the pause, after the field stopped)" if row["censored"] else ""
            auth = "" if row["authors"] is None else (f"; authors' peak {row['authors']:.5g}{unit}, "
                                                      f"{row['authors_delay']:.0f} after the fold")
            print(f"  {row['case']:6s} {row['stage']:7s}: fold {row['fold']:.5g}{unit}, this model's peak "
                  f"{row['peak']:.5g}{unit} ({row['source']}), delay {row['delay']:.0f}{more}{auth}")
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b", type=float, default=rb.B_CODE)
    ap.add_argument("--step", type=float, default=3.0)
    ap.add_argument("--check-only", action="store_true", help="check the saved results/run_b<b>.json")
    a = ap.parse_args()
    if a.check_only:
        res = json.loads((HERE / "results" / f"run_b{a.b:g}.json").read_text())
        print_checks(res)
        return
    res = run(a.b, a.step)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"run_b{a.b:g}.json").write_text(json.dumps(res, indent=1, default=float))
    checks = print_checks(res)
    if any(st == "FAIL" for _, st, _ in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
