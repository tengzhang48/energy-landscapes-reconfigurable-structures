"""The clamped buckled beam of Wan et al. (2024): stable shapes, transition states and barriers.

    python examples/buckled_beam/run.py              # the authors' mesh (99 x 4), checks against the paper
    python examples/buckled_beam/run.py --refined    # also the refined mesh (198 x 8)

Three loadings from the paper (Section 3): 1 % compression with clamped,
unrotated ends (Figs. 3, 4); 1 % with the right end rotated 5 degrees (Fig. 5);
5 % with the left end rotated 17 degrees (Fig. 6). For each:

1. Stable shapes: the straight compressed beam plus small random perturbations
   (8 seeds), relaxed (L-BFGS, then Newton with the exact Hessian), grouped.
2. Transition state: string method between the two stable shapes, climb along
   the softest mode from the highest image, Newton; verified by its index
   (exactly one negative Hessian eigenvalue).
3. For the unrotated beam also: the mirror-image transition state (Newton from
   the mirrored transition state), and the symmetric stationary point, found as
   the paper does (the middle section held, Section 3.1.2) and without the
   constraint (Newton from the mirror-symmetrised constrained point).

Writes results/run_<mesh>.json; the states go to runs/ (not tracked) for
landscape.py and methods.py.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import beam as bm  # noqa: E402
from reconfig.checks import compare, difference  # noqa: E402

# The paper's loadings. Rotations are clockwise in degrees. The text rotates the
# right end clockwise by 5 degrees (p. 7, p. 9) and the left end clockwise by 17
# degrees (p. 10); mirror images give the same barriers.
CASES = {
    "flat": dict(strain=0.01),
    "rot5": dict(strain=0.01, phi_right=5.0),
    "rot17": dict(strain=0.05, phi_left=17.0),
    # the mirror image of rot17 (the left end turned the other way, so that the lower
    # state is the upward one as drawn in Fig. 6); on this mesh mirror images differ slightly
    "rot17_mirror": dict(strain=0.05, phi_left=-17.0),
}
PAPER_CASES = ("flat", "rot5", "rot17")
MESHES = {"authors": (99, 4), "refined": (198, 8)}


def log(msg):
    print(msg, flush=True)


def stable_pair(c: bm.Case, seeds=range(8), phi_step=1.0):
    """The two stable shapes: (lower-energy state S1, higher-energy state S2, record).

    Random starts (the straight compressed beam plus small random perturbations)
    find both shapes of the unrotated beam. With a rotated end they all fall into
    one shape (the rotation biases the start far more than the perturbation), so
    there, as in the paper (compression first, then rotation), the two shapes of
    the unrotated beam are carried through the rotation in steps of ``phi_step``
    degrees. The random starts at the final loading are recorded too.
    """
    found, groups = c.minima_from_random_starts(seeds)
    rec = dict(seeds=[{k: v for k, v in f.items() if k != "x"} for f in found],
               groups=[dict(seeds=g["seeds"], energy=g["energy"], y_c=g["y_c"], index=g["index"]) for g in groups])
    if c.phi_left or c.phi_right:
        u = unrotated(c, seeds)
        n = int(np.ceil(max(abs(c.phi_left), abs(c.phi_right)) / phi_step))
        steps = [(c.strain, c.phi_left * k / n, c.phi_right * k / n) for k in range(1, n + 1)]
        groups = []
        for key in ("S_up", "S_down"):
            path = c.follow(u[key], steps)
            x = path[-1][1]
            st = c.state("followed", x)
            groups.append(dict(x=x, energy=st.energy, y_c=st.y_c, index=st.index, from_unrotated=key))
        rec["followed"] = [{k: v for k, v in g.items() if k != "x"} for g in groups]
        if np.linalg.norm(groups[0]["x"] - groups[-1]["x"]) < 1e-6 * bm.L:
            raise RuntimeError(f"{c.label}: both shapes of the unrotated beam end in one shape under rotation")
    minima = [g for g in groups if g["index"] == 0]
    if len(minima) < 2:
        raise RuntimeError(f"{c.label}: only {len(minima)} stable shape(s) from {len(found)} random starts")
    if len(minima) > 2:
        raise RuntimeError(f"{c.label}: {len(minima)} stable shapes; expected two")
    # As in the paper: S1 is the lower-energy state; with equal energies (no rotation), the upward one.
    a, b = sorted(minima, key=lambda g: g["energy"])
    if abs(a["energy"] - b["energy"]) <= 1e-9 * a["energy"]:
        a, b = sorted(minima, key=lambda g: -g["y_c"])
    return c.state("S1", a["x"]), c.state("S2", b["x"]), rec


def held_section_case(c: bm.Case, x_ref_section: float, values):
    """The same loading with the x coordinates of one cross-section held (the paper's Section 3.1.2)."""
    row = c.beam.row(x_ref_section)
    hold = [(int(n), 0) for n in row]
    return bm.Case(c.strain, nx=c.nx, ny=c.ny, diagonal=c.diagonal, hold=hold, hold_values=list(values)), row


def symmetric_point(c: bm.Case, S1, S2, variant: str):
    """The symmetric saddle with the middle section held (index 1 in the constrained space).

    The authors' 99 x 4 mesh has no node row at x = 0; the section nearest to it
    (x = +0.505 mm, the row of node 56) is used. Variants:
    "straight": every node of the section at x_ref - eps L/2 (zero x displacement
    under a symmetric compression, the paper's wording);
    "S1 values": every node keeps its x in S1 (the authors' code keeps held
    coordinates at their values in the starting images).
    """
    x_sec = 0.0 if c.nx % 2 == 0 else bm.YC_X
    row = c.beam.row(x_sec)
    if variant == "straight":
        values = [c.beam.mesh.X0[row[0], 0] - c.strain * bm.L / 2] * len(row)
    elif variant == "S1 values":
        values = list(c.X(S1.x)[row, 0])
    else:
        raise ValueError(variant)
    cs, row = held_section_case(c, x_sec, values)

    def into(x):
        X = c.X(x)
        X[row, 0] = values
        return cs.beam.x_of(X)

    xa, _ = cs.relax(into(S1.x))
    xb, _ = cs.relax(into(S2.x))
    sig, info = cs.transition_state(xa, xb)
    x_free = c.beam.x_of(cs.X(sig.x))
    return dict(variant=variant, section_x_ref=float(c.beam.mesh.X0[row[0], 0]), held_x=[float(v) for v in values],
                energy=sig.energy, index_constrained=sig.index, y_c=sig.y_c,
                E_S1_constrained=cs.energy_of(xa), E_S2_constrained=cs.energy_of(xb),
                barrier_from_S1=sig.energy - S1.energy, free_grad_max=c.grad_max(x_free),
                seconds=info["seconds"]), x_free


_UNROTATED = {}


def unrotated(c: bm.Case, seeds=range(8)):
    """Stable states and the two mirror transition states of the unrotated beam at the same
    compression and mesh (cached): the starting points for rotated loadings."""
    key = (c.strain, c.nx, c.ny, c.diagonal)
    if key not in _UNROTATED:
        c0 = c.with_loading(phi_left=0.0, phi_right=0.0)
        S1, S2, _ = stable_pair(c0, seeds)
        saddles, _ = saddle_candidates(c0, S1, S2, [])
        conn = sorted([d for d in saddles if d["state"].index == 1 and sorted(d.get("connects", [])) == ["S1", "S2"]],
                      key=lambda d: d["state"].energy)
        if len(conn) < 2:
            raise RuntimeError(f"{c0.label}: fewer than two mirror transition states found")
        _UNROTATED[key] = dict(S_up=S1.x, S_down=S2.x, T=conn[0]["x"], T_mirror=conn[1]["x"])
    return _UNROTATED[key]


def saddle_candidates(c: bm.Case, S1, S2, extra):
    """Saddle candidates between S1 and S2 from several searches, classified and tested by
    sliding downhill: string + climb, BITSS (f = 0.5), the given extra points (followed
    saddles), and for unrotated ends the mirror images. Returns (list, search record)."""
    cands, rec = list(extra), {}
    Ts, info = c.transition_state(S1.x, S2.x)
    rec["string_climb"] = info
    if Ts is not None:
        cands.append(("string + climb", Ts.x))
    Tb, binfo = c.bitss_saddle(S1.x, S2.x)
    rec["bitss"] = binfo
    if Tb is not None:
        cands.append(("BITSS (f = 0.5)", Tb.x))
    if not (c.phi_left or c.phi_right):
        for src, x in list(cands):
            try:
                xm, _, _ = c.newton_damped(c.mapped(x))
                cands.append((f"mirror of {src}", xm))
            except RuntimeError:
                pass
    saddles = []
    for src, x in cands:
        st = c.state("candidate", x)
        dup = next((d for d in saddles if np.linalg.norm(d["x"] - x) < 1e-6 * bm.L), None)
        if dup is not None:
            dup["sources"].append(src)
            continue
        d = dict(sources=[src], x=x, state=st)
        if st.index == 1:
            d["connects"], _ = connects(c, st, [S1, S2])
        saddles.append(d)
    return saddles, rec


def connects(c: bm.Case, s: bm.State, minima):
    """Slide downhill from an index-1 saddle along +- its unstable mode; which minima are reached."""
    _, _, V = c.index(s.x, k=1)
    d = c.descend(s.x, V[:, 0])
    ends = []
    for sgn in (+1, -1):
        dist = [np.linalg.norm(d[sgn]["end"] - m.x) for m in minima]
        j = int(np.argmin(dist))
        ends.append(minima[j].name if dist[j] < 1e-3 * bm.L else "other")
    return ends, d


def run_case(name, mesh="authors", pivot="centre", seeds=range(8), out_states=None, phi_step=0.5):
    nx, ny = MESHES[mesh]
    c = bm.Case(nx=nx, ny=ny, pivot=pivot, **CASES[name])
    t0 = time.time()
    rotated = bool(c.phi_left or c.phi_right)
    log(f"[{name}] {c.label}, {c.beam.n_free} unknowns")
    S1, S2, rec = stable_pair(c, seeds)
    log(f"  S1: E = {S1.energy:.10f} mJ, y_c = {S1.y_c:+.4f} mm, index {S1.index}")
    log(f"  S2: E = {S2.energy:.10f} mJ, y_c = {S2.y_c:+.4f} mm, index {S2.index}")
    states = dict(S1=S1.x, S2=S2.x)
    # Candidate transition states: string + climb, BITSS, and for a rotated end also the two
    # transition states of the unrotated beam carried through the rotation.
    extra, follow_rec = [], {}
    if rotated:
        u = unrotated(c, seeds)
        n = int(np.ceil(max(abs(c.phi_left), abs(c.phi_right)) / phi_step))
        steps = [(c.strain, c.phi_left * k / n, c.phi_right * k / n) for k in range(1, n + 1)]
        for key in ("T", "T_mirror"):
            path = c.follow_stationary(u[key], steps)
            follow_rec[key] = [dict(phi_left=v.phi_left, phi_right=v.phi_right, energy=st.energy, index=st.index,
                                    y_c=st.y_c) for v, x, st in path]
            if np.isfinite(path[-1][2].energy) and len(path) == n:
                extra.append((f"unrotated {key} followed", path[-1][1]))
    saddles, info = saddle_candidates(c, S1, S2, extra)
    for d in saddles:
        st = d["state"]
        log(f"  saddle candidate ({', '.join(d['sources'])}): E = {st.energy:.10f} mJ, y_c = {st.y_c:+.4f}, "
            f"index {st.index}, slides to {d.get('connects')}")
    good = [d for d in saddles if d["state"].index == 1 and sorted(d.get("connects", [])) == ["S1", "S2"]]
    if not good:
        raise RuntimeError(f"{c.label}: no index-1 saddle connecting S1 and S2 among the candidates")
    best = min(good, key=lambda d: d["state"].energy)
    T = best["state"]
    T.name = "T"
    log(f"  T : E = {T.energy:.10f} mJ, y_c = {T.y_c:+.4f} mm, index {T.index} (the lowest saddle joining S1 and S2)")
    r = dict(case=name, mesh=mesh, nx=nx, ny=ny, pivot=pivot, label=c.label, n_unknowns=c.beam.n_free,
             minima_search=rec, S1=S1.summary(), S2=S2.summary(), T=T.summary(), T_sources=best["sources"],
             searches=info, saddles=[dict(sources=d["sources"], connects=d.get("connects"), **d["state"].summary())
                                         for d in saddles],
             followed_saddles=follow_rec, barrier_S1=T.energy - S1.energy, barrier_S2=T.energy - S2.energy)
    states["T"] = T.x
    for k, d in enumerate(saddles):
        states[f"saddle_{k}"] = d["x"]
    if not rotated:
        other = sorted([d for d in good if d is not best], key=lambda d: d["state"].energy)
        if other:
            _UNROTATED[(c.strain, c.nx, c.ny, c.diagonal)] = dict(S_up=S1.x, S_down=S2.x, T=T.x, T_mirror=other[0]["x"])
    if name == "flat":
        Tm = other[0]["state"]
        r["T_mirror"] = Tm.summary()
        r["T_mirror_distance_to_T"] = float(np.linalg.norm(other[0]["x"] - T.x))
        states["T_mirror"] = other[0]["x"]
        # the symmetric stationary point: constrained (two readings), then free
        r["symmetric_constrained"] = []
        for variant in ("straight", "S1 values"):
            d, x_free = symmetric_point(c, S1, S2, variant)
            r["symmetric_constrained"].append(d)
            states[f"sym_constrained_{variant.replace(' ', '_')}"] = x_free
            log(f"  symmetric, section held ({variant}): E = {d['energy']:.10f} mJ, barrier {d['barrier_from_S1']:.6f}, "
                f"index {d['index_constrained']} in the constrained space")
            if variant == "straight":
                x_held = x_free
        # the free symmetric stationary point: damped Newton from the constrained saddle itself, then from
        # its mirror-symmetrised version; accept the first end point of index 2 (record every attempt)
        r["Sigma_attempts"] = []
        Sg = None
        for how, x_start in (("from the held-section saddle", x_held),
                             ("from the mirror-symmetrised held-section saddle", 0.5 * (x_held + c.mapped(x_held)))):
            try:
                xs, g, n = c.newton_damped(x_start, max_steps=100)
            except RuntimeError as ex:
                r["Sigma_attempts"].append(dict(start=how, failed=str(ex)))
                continue
            st = c.state("Sigma", xs, k=5)
            r["Sigma_attempts"].append(dict(start=how, energy=st.energy, index=st.index, y_c=st.y_c))
            if st.index == 2:
                Sg = st
                break
        if Sg is None:
            log("  Sigma: no index-2 point reached by Newton from the held-section saddle; see Sigma_attempts")
        else:
            r["Sigma"] = Sg.summary()
            r["Sigma_mirror_asymmetry"] = float(np.linalg.norm(c.mapped(Sg.x) - Sg.x))
            states["Sigma"] = Sg.x
            log(f"  Sigma (free symmetric stationary point): E = {Sg.energy:.10f} mJ, y_c = {Sg.y_c:+.4f}, "
                f"index {Sg.index} ({r['Sigma_attempts'][-1]['start']})")
    r["seconds"] = time.time() - t0
    if out_states is not None:
        out_states.update({f"{name}/{k}": v for k, v in states.items()})
    return r


def check(results):
    """(name, passed, detail) for every check; the paper's values from expected.toml. Each detail gives both
    numbers, the difference and the tolerance with its reason. Entries with like_for_like = false are not checks:
    they are reported by differences()."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())
    out = []
    for key in ("flat", "rot5", "rot17"):
        r = results.get(key)
        if r is None:
            continue
        for s in ("S1", "S2"):
            out.append((f"{key}: {s} is a minimum (index 0, stationary)",
                        r[s]["index"] == 0 and r[s]["grad_max"] < 1e-9,
                        f"index {r[s]['index']}, |g|max {r[s]['grad_max']:.1e} mJ/mm (limit 1e-9)"))
        out.append((f"{key}: T has exactly one negative eigenvalue and is stationary",
                    r["T"]["index"] == 1 and r["T"]["grad_max"] < 1e-9,
                    f"index {r['T']['index']}, lowest eigenvalue {r['T']['lowest_eigenvalues'][0]:.3e}, "
                    f"|g|max {r['T']['grad_max']:.1e} mJ/mm (limit 1e-9)"))
        for name, spec in exp.get(key, {}).items():
            if not spec.get("like_for_like", True):
                continue
            out.append(compare(f"{key}: {name} against the paper", _value(r, spec["quantity"]), spec["value"],
                               spec["tol"], spec["basis"], spec["source"], unit="mJ"))
    r = results.get("flat")
    if r is not None:
        out.append(("flat: the mirror transition state exists (index 1) and differs from T",
                    r["T_mirror"]["index"] == 1 and r["T_mirror_distance_to_T"] > 1.0,
                    f"E = {r['T_mirror']['energy']:.8f} vs T {r['T']['energy']:.8f} mJ; distance "
                    f"{r['T_mirror_distance_to_T']:.1f} mm (limit: more than 1.0 mm)"))
        sg = r.get("Sigma")
        out.append(("flat: the free symmetric stationary point is an index-2 saddle",
                    sg is not None and sg["index"] == 2 and sg["grad_max"] < 1e-9,
                    f"index {sg['index']}, E = {sg['energy']:.8f} mJ, |g|max {sg['grad_max']:.1e} mJ/mm (limit 1e-9)"
                    if sg else "not found"))
        e = exp["symmetric"]["barrier"]
        vals = [d["barrier_from_S1"] for d in r["symmetric_constrained"]]
        if sg is not None:
            vals.append(sg["energy"] - r["S1"]["energy"])
        out.append(("flat: the paper's symmetric barrier against the range of the readings of its constraint",
                    min(vals) - e["tol"] <= e["value"] <= max(vals) + e["tol"],
                    f"{e['value']} mJ ({e['source']}) against the readings {min(vals):.6f} to {max(vals):.6f} mJ, "
                    f"widened by the tolerance {e['tol']} mJ to {min(vals) - e['tol']:.6f} to "
                    f"{max(vals) + e['tol']:.6f} mJ ({e['basis']}); section held straight "
                    f"{vals[0]:.6f}, section held at S1 values {vals[1]:.6f}"
                    + (f", free index-2 point {vals[2]:.6f}" if len(vals) > 2 else "")))
        d = r["symmetric_constrained"][0]
        out.append(compare("flat: symmetric barrier with the section held straight (the paper's wording) against the "
                           "paper", d["barrier_from_S1"], e["value"], e["tol"], e["basis"], e["source"], unit="mJ"))
    return out


def differences(results):
    """(name, detail) for every comparison with the paper that is not like for like (like_for_like = false in
    expected.toml): both numbers, the difference and what is not the same. No tolerance, no PASS or FAIL."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())
    out = []
    for key in ("flat", "rot5", "rot17"):
        r = results.get(key)
        if r is None:
            continue
        for name, spec in exp.get(key, {}).items():
            if spec.get("like_for_like", True):
                continue
            out.append(difference(f"{key}: {name} against the paper", _value(r, spec["quantity"]), spec["value"],
                                  spec["differs"], spec["source"], unit="mJ"))
    return out


def _value(r, q):
    if q == "barrier_S1":
        return r["barrier_S1"]
    if q == "barrier_S2":
        return r["barrier_S2"]
    if q.startswith("E_"):
        return r[q[2:]]["energy"]
    raise KeyError(q)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refined", action="store_true", help="also run the refined mesh (198 x 8)")
    ap.add_argument("--meshes", nargs="*", default=None, help="meshes to run (authors, refined)")
    ap.add_argument("--variants", action="store_true",
                    help="also: the ends rotated about their corners, and the mirrored 17-degree loading")
    ap.add_argument("--cases", nargs="*", default=list(PAPER_CASES))
    ap.add_argument("--only-variants", action="store_true", help="run only the variants (merged into the results)")
    ap.add_argument("--seeds", type=int, default=8, help="random starts for the stable shapes")
    a = ap.parse_args()
    if a.only_variants:
        a.variants = True
    meshes = a.meshes or (["authors", "refined"] if a.refined else ["authors"])
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "runs").mkdir(exist_ok=True)
    all_ok = True
    for mesh in meshes:
        states, results = {}, {}
        seeds = range(a.seeds)
        if not a.only_variants:
            for name in a.cases:
                results[name] = run_case(name, mesh, seeds=seeds, out_states=states)
        if a.variants:
            for name in ("rot5", "rot17"):
                for pivot in ("top", "bottom"):
                    if name in a.cases:
                        results[f"{name}_pivot_{pivot}"] = run_case(name, mesh, pivot=pivot, seeds=seeds)
            if "rot17" in a.cases:
                results["rot17_mirror"] = run_case("rot17_mirror", mesh, seeds=seeds, out_states=states)
        # merge into earlier results of this mesh (cases not run now are kept)
        jf, sf = HERE / "results" / f"run_{mesh}.json", HERE / "runs" / f"states_{mesh}.npz"
        merged = json.loads(jf.read_text()) if jf.exists() else {}
        merged.update(results)
        jf.write_text(json.dumps(merged, indent=1))
        old_states = dict(np.load(sf)) if sf.exists() else {}
        new_states = {k.replace("/", "__"): v for k, v in states.items()}
        for name in results:                  # drop stale states of the cases run now
            old_states = {k: v for k, v in old_states.items() if not k.startswith(name + "__")}
        old_states.update(new_states)
        np.savez_compressed(sf, **old_states)
        results = merged
        res = check(results)
        width = max(len(n) for n, _, _ in res)
        print(f"\nchecks against the paper ({mesh} mesh{'' if mesh == 'authors' else ', for information only'}):")
        for n, ok, d in res:
            print(f"  {'PASS' if ok else 'FAIL'}  {n:<{width}}  {d}")
        diffs = differences(results)
        if diffs:
            print("\ndifferences from the paper, reported without PASS or FAIL (not like for like):")
            for n, d in diffs:
                print(f"  {n}: {d}")
        if mesh == "authors":
            all_ok = all(ok for _, ok, _ in res)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
