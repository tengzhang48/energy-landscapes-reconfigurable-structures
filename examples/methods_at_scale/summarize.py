"""Collect the matrix (results/runs/*.json) into the table and the figure.

    python examples/methods_at_scale/summarize.py            # results/summary.json, results/table.md, cost_vs_size.png

Every run gets an outcome: success (and which saddle), or a failure class with its evidence: numerical (the
method's numerics), physical (the landscape), setup (the inputs or settings). The classes here are the first pass by
rule (below); the README discusses each kind of failure with its numbers.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORDER = ["truss", "beam", "ribbon", "cylinder"]
NAMES = {"truss": "truss (2)", "beam": "beam (980)", "ribbon": "strip (3160)", "cylinder": "cylinder (32,400)"}
METHODS = [("bitss", "BITSS", "f"), ("neb", "NEB, climbing image", "images"), ("string", "string (L-BFGS)", "images"),
           ("euler", "string, forward Euler", "images"), ("climb", "min-mode climb (L-BFGS)", "step/D"),
           ("climbx", "min-mode climb, explicit", "step/D"), ("gad", "gentlest ascent", "dt x lambda_max")]
MNAME = {m: n for m, n, _ in METHODS}
# stationary points that are not in the reference sets, recognised by index and energy
KNOWN = {"beam": [(3, 0.0323711, 2e-6, "nearly straight state (index 3)"),
                  (2, 0.0307087633, 1e-9, "an index-2 point with Sigma's energy (Sigma's half-turn image)")],
         "cylinder": [(0, 10.9262776746, 1e-6, "neighbouring single-dimple minimum 10.92628"),
                      (0, 10.9220515309, 1e-6, "neighbouring single-dimple minimum 10.92205"),
                      (1, 11.1199180987, 1e-8, "a copy of the TS elsewhere on the cylinder (same energy)"),
                      (0, 10.9256386940, 1e-8, "a copy of the dimple elsewhere on the cylinder (same energy)")]}


def load():
    recs = [json.loads(p.read_text()) for p in sorted((HERE / "results" / "runs").glob("*.json"))]
    return [r for r in recs if not r.get("probe")]


def point_name(r):
    j = r.get("judge") or {}
    if j.get("reached"):
        return j["reached"]
    if j.get("index") is None:
        return None
    for idx, E, tol, name in KNOWN.get(r["structure"], []):
        if j["index"] == idx and j.get("energy") is not None and abs(j["energy"] - E) <= tol:
            return name
    return f"unnamed point of index {j['index']} (E {j.get('energy'):.10g})"


def r_A(r):
    return {"truss": "S2", "beam": "S1", "ribbon": "C", "cylinder": "unbuckled"}[r["structure"]]


def end_names(r):
    """The minima reached by the two descents, named by position, else by energy (KNOWN), else by energy."""
    j = r.get("judge") or {}
    if j.get("ends") is None:
        return None
    out = []
    for name, E in zip(j["ends"], j.get("end_energies") or [None, None]):
        if name is not None:
            out.append(name)
            continue
        lab = None
        for idx, Ek, tol, kn in KNOWN.get(r["structure"], []):
            if idx == 0 and E is not None and abs(E - Ek) <= tol:
                lab = kn
        out.append(lab or (f"minimum at E {E:.10g}" if E is not None else "descent unfinished"))
    return out


def classify(r):
    """(outcome, class, cause) by rule; the evidence is in the cause string."""
    j = r.get("judge") or {}
    msg = r["message"]
    reached = point_name(r)
    nt = j.get("newton") or {}
    fin = (f"the finish from its last point reaches {reached}" if nt.get("converged")
           else "the finish from its last point does not converge" if nt else "no point to finish")
    if r.get("success"):
        return "success", "", f"reached {reached}"
    if r["method"] == "bitss" and r.get("history"):
        # the small comparison's diagnostic: an image whose energy falls below the minimum it started at has left
        # that minimum's basin (every point of a basin lies above its minimum)
        sc = r["scales"]
        for key, Em, name in (("E1", sc["E_A"], "A"), ("E2", sc["E_B"], "B")):
            if Em < max(sc["E_A"], sc["E_B"]) - 1e-12 * abs(Em):
                continue                                   # only the image started at the higher minimum
            tol = 1e-9 * abs(sc["E_T"] - min(sc["E_A"], sc["E_B"]))
            low = [h for h in r["history"] if h[key] < Em - tol]
            if low:
                h = low[0]
                return "failure", "physical", (
                    f"the image started at {name} fell below E({name}) in round {h['round']} ({h[key]:.10g} < "
                    f"{Em:.10g}): it left its basin (barrier ratio {max(sc['E_T'] - sc['E_A'], sc['E_T'] - sc['E_B']) / min(sc['E_T'] - sc['E_A'], sc['E_T'] - sc['E_B']):.1f}); "
                    f"{r['message']}; {fin}")
    if r["method"] == "bitss" and r.get("history"):
        # no barrier left between the images (E_B at its floor) while they are still apart: one basin holds both
        sc = r["scales"]
        bar = min(sc["E_T"] - sc["E_A"], sc["E_T"] - sc["E_B"])
        flat = [h for h in r["history"] if h["E_B"] < 1e-6 * bar and h["distance"] > 1e-3 * sc["D"]]
        if flat:
            h = flat[0]
            return "failure", "physical", (
                f"no barrier left between the images from round {h['round']} (E_B {h['E_B']:.2g}) while they were "
                f"{h['distance']:.3g} apart ({h['distance'] / sc['D']:.2g} D): both images in one basin; image energies "
                f"{h['E1']:.6g} and {h['E2']:.6g}; {r['message']}; {fin}")
    if msg.startswith("raised"):
        return "failure", "numerical", msg
    if "does not rise" in msg:
        e = r.get("start_energies", [])
        return "failure", "setup", (f"the perturbed images do not straddle a barrier: start energies "
                                    f"{', '.join(f'{x:.6g}' for x in e)}, the saddle is at {r['scales']['E_T']:.6g}")
    if ("budget cap" in msg) and r["method"] in ("climb", "climbx", "gad") and r.get("energy") is not None:
        barrier = r["scales"]["E_T"] - r["scales"]["E_A"]
        up = (r["energy"] - r["scales"]["E_A"]) / barrier
        curv = r.get("curvature_history") or []
        if up > 10 and curv and curv[-1] > 0:
            return "failure", "physical", (
                f"at the budget cap the climb is {up:.0f} barriers above A with positive curvature along the mode "
                f"(climbing the softest-mode direction past every saddle); {fin}")
    if "budget cap" in msg or "max_iter" in msg:
        extra = ""
        if r["method"] == "neb":
            extra = f"; largest force {r.get('max_force', float('nan')):.2e} (eps {r['scales']['eps']:.2e})" + (
                "; the climb never started" if r.get("climb_started", -1) < 0 else "")
        if r["method"] == "string" and r.get("history"):
            h = r["history"]
            extra = f"; perpendicular gradient {h[-1]['gperp_max']:.2e} (eps {r['scales']['eps']:.2e})"
        if r["method"] in ("gad", "climb", "climbx"):
            extra = f"; gradient {r.get('grad_max', float('nan')):.2e} at E - E_A = {r.get('energy', 0) - r['scales']['E_A']:.3g}"
        if r["method"] == "bitss" and r.get("history"):
            h = r["history"][-1]
            extra = f"; after {h['round']} rounds the images are {h['distance']:.3g} apart (d0 {r.get('d0', 0):.4g})"
        return "failure", "numerical", f"budget cap reached{extra}; {fin}"
    if r["method"] == "climb" and "energy exceeded" in msg and r.get("energy") is not None \
            and r["energy"] <= r["scales"]["E_max"]:
        # climb(): when a step reaches infinite energy the iterate keeps its last finite energy, and the message
        # then reads "exceeded the cap" although the cap was not reached: the step went to infinite energy
        barrier = r["scales"]["E_T"] - r["scales"]["E_A"]
        up = (r["energy"] - r["scales"]["E_A"]) / barrier
        if up < 10:
            return "failure", "numerical", (
                f"an unchecked step reached infinite energy (an inverted element or the model's edge) from "
                f"{up:.2g} barriers above A, after {r.get('steps')} steps")
        return "failure", "physical", (f"climbed to the model's edge (infinite energy) after {r.get('steps')} steps, "
                                        f"from {up:.2g} barriers above A")
    if "energy exceeded" in msg or "infinite energy" in msg:
        curv = r.get("curvature_history") or []
        pos = bool(curv) and all(c > 0 for c in curv)
        if r["method"] == "gad":
            h = (r.get("history") or [{}])[-1]
            pos = h.get("curvature", 1.0) > 0
        what = "the energy cap (E_A + 100 barriers)" if "exceeded" in msg else "infinite energy (the model's edge)"
        dA = (j.get("raw_distance") or {}).get(r_A(r))
        far = f", {dA / r['scales']['D']:.2f} D from A" if dA is not None else ""
        tr = r.get("trace") or []
        barrier = r["scales"]["E_T"] - r["scales"]["E_A"]
        prev = tr[-2] if len(tr) >= 2 else (0, r["scales"]["E_A"], float("nan"), float("nan"))   # the start
        if r["method"] == "climb" and len(tr) >= 1 and np.isfinite(tr[-1][1]) and tr[-1][1] - prev[1] > 10 * barrier \
                and prev[1] - r["scales"]["E_A"] < 10 * barrier:
            # L-BFGS steps (the climb has no energy test) jumped by more than 10 barriers within one refresh interval
            tr = [prev, tr[-1]]
            k = tr[-1][0] - tr[-2][0]
            return "failure", "numerical", (
                f"unchecked steps raised the energy by {(tr[-1][1] - tr[-2][1]) / barrier:.0f} barriers within "
                f"{k} step{'s' if k > 1 else ''} (from "
                f"E - E_A = {(tr[-2][1] - r['scales']['E_A']) / barrier:.2f} barriers at step {tr[-2][0]} to "
                f"{(tr[-1][1] - r['scales']['E_A']) / barrier:.0f} at step {tr[-1][0]}; largest gradient "
                f"{tr[-2][2]:.2g} -> {tr[-1][2]:.2g}){far}")
        return "failure", "physical", (
            f"climbed to {what} after {r.get('steps')} steps{far}; curvature along the mode "
            f"{'positive at every refresh' if pos else 'negative at some refresh'}")
    if "no negative curvature" in msg:
        return "failure", "physical", f"stopped at a stationary point without negative curvature; {fin}"
    if r["converged"]:
        if not nt.get("converged"):
            return "failure", "numerical", f"converged, but the finish does not converge ({nt.get('message', '')[:80]})"
        idx = j.get("index")
        if idx == 0:
            return "failure", "physical", f"converged to a minimum: {reached}"
        if idx is not None and idx >= 2:
            return "failure", "physical", f"converged on {reached}"
        if idx == 1:
            return "failure", "physical", f"an index-1 saddle ({reached}) whose sides reach {end_names(r)}"
    return "failure", "numerical", f"{msg}; {fin}"


def table(recs):
    rows = []
    for r in recs:
        out, cls, cause = classify(r)
        c = r["counts"]
        j = r.get("judge") or {}
        nt = j.get("newton") or {}
        rows.append(dict(structure=r["structure"], n=r["n"], method=r["method"], setting=r["setting"],
                         start=r["start"], success=out == "success", failure_class=cls, cause=cause,
                         gradients=c.get("grad"), hvp=c.get("hvp"), hessians=c.get("hessians", 0),
                         factorisations=c.get("factorisations", 0), newton_steps=nt.get("steps"),
                         saddle_energy=j.get("energy") if j.get("index") == 1 else None,
                         reached=point_name(r), ends=end_names(r), method_seconds=r["method_seconds"],
                         message=r["message"]))
    key = {m: i for i, (m, _, _) in enumerate(METHODS)}
    rows.sort(key=lambda x: (ORDER.index(x["structure"]), key[x["method"]], x["setting"], str(x["start"])))
    return rows


def aggregate(rows):
    g = defaultdict(list)
    for x in rows:
        g[(x["structure"], x["method"], x["setting"])].append(x)
    out = []
    for (s, m, st), xs in g.items():
        ok = [x for x in xs if x["success"]]
        cost = [x["gradients"] for x in ok]
        out.append(dict(structure=s, method=m, setting=st, runs=len(xs), successes=len(ok),
                        median=float(np.median(cost)) if cost else None, low=min(cost) if cost else None,
                        high=max(cost) if cost else None,
                        classes=dict(sorted({c: sum(1 for x in xs if x["failure_class"] == c)
                                             for c in ("numerical", "physical", "setup")}.items())),
                        reached=sorted({str(x["reached"]) for x in xs})))
    return out


def small_comparison():
    """The truss h = 3.5 numbers of examples/methods_side_by_side (read only), for the figure."""
    p = HERE.parent / "methods_side_by_side" / "methods.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    out = {}
    for row in d["table"]:
        if row["problem"] != "truss h=3.5":
            continue
        m = {"BITSS": "bitss", "NEB": "neb", "string": "string", "min-mode climb": "climb", "GAD": "gad"}.get(row["method"])
        if m is None:
            continue
        out.setdefault(m, []).append(dict(task=row["task"], params=row["params"], successes=row["successes"],
                                          runs=row["runs"], median=row["gradient_median"]))
    return out


def markdown(rows, agg):
    L = ["| Structure | Method | Setting | Start | Outcome | Gradients | HVP-equivalents (Hessians) | Point reached after the finish | Its two sides slide to | Cause (failures) | Wall s |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        hv = f"{x['hvp']}" + (f" ({x['hessians']})" if x["hessians"] else "")
        L.append(f"| {NAMES[x['structure']]} | {MNAME[x['method']]} | {x['setting']} | {x['start']} | "
                 f"{'success' if x['success'] else 'fail: ' + x['failure_class']} | {x['gradients']} | {hv} | "
                 f"{x['reached']} | {', '.join(map(str, x['ends'])) if x['ends'] else ''} | "
                 f"{x['cause'] if not x['success'] else ''} | {x['method_seconds']:.0f} |")
    A = ["| Structure | Method | Setting | Successes | Gradients to success, median [range] | Failures by class | Points reached |",
         "|---|---|---|---|---|---|---|"]
    key = {m: i for i, (m, _, _) in enumerate(METHODS)}
    for a in sorted(agg, key=lambda a: (ORDER.index(a["structure"]), key[a["method"]], a["setting"])):
        cost = f"{a['median']:.0f} [{a['low']}, {a['high']}]" if a["median"] is not None else "-"
        cl = ", ".join(f"{k} {v}" for k, v in a["classes"].items() if v) or "-"
        A.append(f"| {NAMES[a['structure']]} | {MNAME[a['method']]} | {a['setting']} | {a['successes']}/{a['runs']} | "
                 f"{cost} | {cl} | {'; '.join(a['reached'])} |")
    return "\n".join(A) + "\n\n" + "\n".join(L) + "\n"


def compact(rows):
    """Method x structure: successes / runs, median gradients to success, and the failures by class."""
    cols = [s for s in ORDER if any(x["structure"] == s for x in rows)]
    L = ["| Method | Setting | " + " | ".join(NAMES[s] for s in cols) + " |", "|---|---|" + "---|" * len(cols)]
    key = {m: i for i, (m, _, _) in enumerate(METHODS)}
    combos = sorted({(x["method"], x["setting"]) for x in rows}, key=lambda c: (key[c[0]], -float(c[1])))
    abbrev = {"numerical": "n", "physical": "p", "setup": "s"}
    for m, st in combos:
        cells = []
        for s in cols:
            xs = [x for x in rows if (x["method"], x["setting"], x["structure"]) == (m, st, s)]
            if not xs:
                cells.append("-")
                continue
            ok = [x["gradients"] for x in xs if x["success"]]
            fails = {}
            for x in xs:
                if not x["success"]:
                    fails[abbrev[x["failure_class"]]] = fails.get(abbrev[x["failure_class"]], 0) + 1
            f = " ".join(f"{v}{k}" for k, v in sorted(fails.items()))
            cell = f"**{len(ok)}/{len(xs)}**"
            if ok:
                cell += f" {int(np.median(ok)):,}"
            if f:
                cell += f" ({f})"
            cells.append(cell)
        L.append(f"| {MNAME[m]} | {st} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def figure(rows, path, cap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, blue, surface = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#fcfcfb"
    sizes = {"truss": 2, "beam": 980, "ribbon": 3160, "cylinder": 32400}
    sc = small_comparison()
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6), sharex=True, sharey=True, facecolor=surface)
    axes = axes.ravel()
    for ax, (m, title, sname) in zip(axes, METHODS):
        ax.set_facecolor(surface)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
        ax.tick_params(colors=muted, labelsize=8)
        ax.axhline(cap, color=muted, lw=0.8, ls="--")
        settings = sorted({x["setting"] for x in rows if x["method"] == m}, key=float)
        offs = {s: f for s, f in zip(settings, (0.88, 1.14) if len(settings) == 2 else (1.0,))}
        for s in ORDER:
            xs = [x for x in rows if x["method"] == m and x["structure"] == s]
            for x in xs:
                xx = sizes[s] * offs[x["setting"]]
                y = max(x["gradients"], 1)
                if x["success"]:
                    ax.plot(xx, y, "o", ms=7, color=blue, mec=surface, mew=1.0, zorder=4)
                else:
                    ax.plot(xx, min(y, cap), "x", ms=7, color=muted, mew=1.6, zorder=3)
            if xs:
                k = sum(x["success"] for x in xs)
                ax.text(sizes[s], 1.9 * cap, f"{k}/{len(xs)}", ha="center", va="bottom", fontsize=8, color=ink)
        for row in sc.get(m, []):
            keep = ((m == "bitss" and row["params"] in ("f=0.5, alpha=10.0", "f=0.2, alpha=10.0"))
                    or (m in ("neb", "string") and row["params"].startswith("images=13"))
                    or (m == "climb" and row["task"] == "from S2" and row["params"] == "max_step=0.01")
                    or (m == "gad" and row["task"] == "from S2" and row["params"] == "dt=0.1"))
            if keep and row["median"]:
                ax.plot(2 * 0.62, row["median"], "D", ms=5.5, mfc="none", mec=ink, mew=1.0, zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.9, 1e5)
        ax.set_ylim(20, 1e6)
        ax.grid(axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{title}  ({sname}: {', '.join(settings)})", fontsize=9, loc="left", color=ink)
    ax = axes[-1]
    ax.axis("off")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=7, color=blue, mec=surface, label="run that succeeded"),
               Line2D([], [], ls="", marker="x", ms=7, color=muted, mew=1.6, label="run that failed (at its count, or at the cap)"),
               Line2D([], [], ls="", marker="D", ms=5.5, mfc="none", mec=ink, label="small comparison, truss h = 3.5 (medians)"),
               Line2D([], [], ls="--", color=muted, lw=0.8, label=f"budget cap, {cap:,} gradients")]
    ax.legend(handles=handles, loc="center left", frameon=False, fontsize=9)
    ax.text(0.0, 0.22, "numbers above each column: successes / runs\nx: truss 2, beam 980, strip 3160,\n"
            "cylinder 32,400 unknowns (two settings side by side)\nlambda_max / lambda_min at the start minimum:\n"
            "truss 4, beam 3.7e6, strip 8.9e7, cylinder 1.5e6", transform=ax.transAxes, fontsize=8,
            color=muted, va="top")
    for a in axes[4:7]:
        a.set_xlabel("number of unknowns", fontsize=9, color=ink)
    for a in (axes[0], axes[4]):
        a.set_ylabel("gradient evaluations", fontsize=9, color=ink)
    fig.suptitle("Gradient evaluations of each search against the number of unknowns, one protocol "
                 "(SETUP_CARD.md)", fontsize=11, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110, facecolor=surface)
    plt.close(fig)


def main():
    recs = load()
    rows = table(recs)
    agg = aggregate(rows)
    (HERE / "results" / "summary.json").write_text(json.dumps(dict(rows=rows, aggregate=agg), indent=1, default=str))
    (HERE / "results" / "table.md").write_text(markdown(rows, agg))
    (HERE / "results" / "matrix.md").write_text(compact(rows))
    cap = max((r["cap"] for r in recs), default=200_000)
    figure(rows, HERE / "cost_vs_size.png", cap)
    print(f"{len(rows)} runs; wrote results/summary.json, results/table.md, cost_vs_size.png")
    if "--print" in sys.argv:
        print(markdown(rows, agg))


if __name__ == "__main__":
    main()
