"""Print the tables of the README from the stored results (numbers are copied from here, not typed).

    python studies/tables.py
"""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402


def load(name):
    f = HERE / "results" / name
    return json.loads(f.read_text()) if f.exists() else None


def main():
    run = load("run_paper_N200.json")
    ref = load("refinement.json")
    edge = load("edge_curvature.json")
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    print("## refinement")
    if ref:
        for EB, ext in ref["extrapolated"].items():
            print(f"E_B~ = {EB}")
            print("| quantity | N = 200 | N = 400 | N = 800 | observed order | extrapolated | error estimate |")
            print("|---|---|---|---|---|---|---|")
            for k, v in ext.items():
                o = "irregular" if v["order"] is None or not (1.5 < v["order"] < 2.5) else f"{v['order']:.2f}"
                print(f"| {k} | {v['N200']:.6g} | {v['N400']:.6g} | {v['N800']:.6g} | {o} | {v['value']:.6g} | {v['err']:.1e} |")
    print("## per stiffness (N = 200)")
    for key, c in run["cases"].items():
        print(f"E_B~ = {key}: V_c {c.get('V_c')}, barrier at V_c {c['at_Vc']['barrier']:.6e}, E_sphere {c['at_Vc']['E_sphere']:.6e},"
              f" ratio {c['at_Vc']['barrier'] / c['at_Vc']['E_sphere']:.4f}, TS index {c['at_Vc']['index_ts']}")
        for name in ("b2", "b3"):
            b = c["branches"][name]
            print(f"  {name}: turning v {b['turning']['v']:.6f} p/pcb {b['turning']['p_over_pcb']:.5f}; "
                  f"self-int {b['self_intersection']}; end {b['sphere_end']}; bif {b.get('bifurcation')}")
        print("  instability", [(x["count"], round(x["p_over_pcb"], 6), round(x["v"], 6), x["l"]) for x in c["instability"]["crossings"]],
              "folds", c["instability"]["folds_over_pcb"])
        print("  search", {k: v for k, v in c["search"].items() if k != "states"})
        for x in c["search"]["states"]:
            print("    ", x)
        for x in c["search_symmetric"]["states"]:
            print("     sym", x)
        if "saddle_search" in c:
            print("  saddle search", c["saddle_search"])
        print("  barrier vs volume:")
        for x in c["barrier_volume"]:
            if "forward" in x:
                print(f"    v {x['v']:.5f} forward {x['forward']:.4e} backward {x['backward']:.4e} index_ts {x['index_ts']}")
        bp = c["barrier_pressure"]
        print(f"  pressure: p_max/p_cb on branch 2 {bp['p_max_over_pcb']:.5f}")
        for x in bp["rows"]:
            if x.get("barrier") is not None:
                print(f"    p/p_cb {x['f']}: barrier {x['barrier']:.4e} (relative to E_sphere {x['barrier'] / x['E_sphere']:.4e}), "
                      f"v_ts {x['v_ts']:.4f}, index {x['index_ts']}")
        rows = [x for x in bp["rows"] if x.get("barrier") is not None and x["f"] >= 0.9]
        if len(rows) >= 3:
            f1 = c["branches"]["b2"].get("bifurcation") or {}
            pb = f1.get("p_over_pcb", c["instability"]["crossings"][0]["p_over_pcb"])
            x = np.log([pb - r["f"] for r in rows])
            y = np.log([r["barrier"] for r in rows])
            print(f"  exponent of the pressure barrier against (p_bif - p)/p_cb, p_bif/p_cb = {pb:.5f}, f >= 0.9: "
                  f"{np.polyfit(x, y, 1)[0]:.3f}")
    print("## barrier at fixed pressure, extrapolated in N, and its exponent near the bifurcation")
    if ref:
        sys.path.insert(0, str(HERE.parents[1] / "verification" / "axisym_shell"))
        from modal import critical_stretch
        import run as R
        for EB, l in (("0.001", 5), ("0.01", 3)):
            ext = ref["extrapolated"].get(EB, {})
            cr = critical_stretch(l, float(EB))
            pb = cr["p"] / (-4 * np.sqrt(float(EB)))
            rows = sorted((float(k[3:]), v) for k, v in ext.items() if k.startswith("bp_"))
            print(f"E_B~ = {EB}: continuum first bifurcation p/p_cb = {pb:.6f} (l = {l})")
            for f, v in rows:
                bk = R.bk2019_barrier(f, float(EB))
                print(f"  p/p_cb {f:g}: N200 {v['N200']:.6e} N400 {v['N400']:.6e} N800 {v['N800']:.6e} -> {v['value']:.6e} "
                      f"+- {v['err']:.1e}; Baumgarten-Kierfeld 2019 (Eq. 73) {bk:.6e}; ours/theirs {v['value'] / bk:.4f}")
            for fmin in (0.9, 0.97):
                sel = [(f, v["value"]) for f, v in rows if f >= fmin]
                if len(sel) >= 3:
                    x = np.log([pb - f for f, _ in sel])
                    y = np.log([b for _, b in sel])
                    print(f"  exponent of the extrapolated barrier against (p_bif - p)/p_cb over p/p_cb >= {fmin} "
                          f"({len(sel)} points, p/p_cb {sel[0][0]:g} to {sel[-1][0]:g}): {np.polyfit(x, y, 1)[0]:.4f}")
    print("## strings")
    for key in ("0.001", "0.01"):
        d = load(f"string_EB{key}_N200_straight_rest.json")
        if not d:
            continue
        for v, o in d.items():
            cl = o["climb"]
            print(f"E_B~ {key} v {float(v):.6f}: string {o['barrier_string']:.6e} (highest image {o['E_max_image'] - o['E_sphere']:.6e}), "
                  f"climbing {cl['barrier_climb']:.6e}, TS {o['barrier_ts']:.6e}, distance {cl['ts_distance']:.2e}, "
                  f"string grads {o['n_grad']} it {o['iterations']}, climb grads {cl['n_grad']} it {cl['iterations']}, {o['seconds']:.0f} s")
    print("## edge curvature")
    if edge:
        for N in ("800", "400"):
            for v, x in edge[N]["volumes"].items():
                f = x["fits"]
                print(f"N {N} v {v}: end E_B {x['rows'][-1]['EB']:.5g} ({x['end_large']['reason']}); " + "; ".join(
                    f"{k}: c {g['c']:.4f} b {g['b']:.4f}" for k, g in f.items()))


if __name__ == "__main__":
    main()
