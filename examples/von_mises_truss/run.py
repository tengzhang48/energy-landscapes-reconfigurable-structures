"""Map and navigate the von Mises truss, step by step, and check the results.

    python examples/von_mises_truss/run.py              # paper's parameters, checks
    python examples/von_mises_truss/run.py --plot       # also save landscape.png
    python examples/von_mises_truss/run.py --h 3.0      # try another height
"""
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import PARAMS, make_landscape  # noqa: E402

from reconfig import (bitss, classify, descent_path, find_minimum,  # noqa: E402
                      gradient_error, max_along_segment, neb, resample)

# Settings from Wan et al. (2024) for this example: shrink factor f = 0.5,
# alpha = 10, beta = 0.1 for the saddle search; 12 images and spring
# constant 0.1 for the elastic band.
SADDLE_SETTINGS = dict(f=0.5, alpha=10.0, beta=0.1)
BAND_IMAGES, BAND_SPRING = 12, 0.1


def run(params=None):
    params = dict(PARAMS if params is None else params)
    L, h = make_landscape(**params), params["h"]
    r = dict(params=params, notes=[])

    # Step 0. Check the hand-written gradient against finite differences.
    probes = [np.array([0.3, 0.6 * h]), np.array([-0.4, -0.3 * h]), np.array([0.1, 0.1 * h])]
    r["grad_err"] = max(gradient_error(L, p) for p in probes)

    # Step 1. Stable states: relax from the two obvious guesses.
    S1 = find_minimum(L, [0.0, h])
    S2 = find_minimum(L, [0.0, -h])
    r.update(S1=S1, S2=S2, E_S1=L.E(S1), E_S2=L.E(S2))
    if np.linalg.norm(S1 - S2) < 1e-6 * h:
        r["single_state"] = True
        r["notes"].append(f"only one stable state at h = {h}: the truss is not bistable")
        return r
    r["single_state"] = False

    # Step 2. Saddle: two images start at S1 and S2 and climb until they meet.
    # Verify the result; if an image slid over the ridge (common when one
    # well is much shallower), shrink the distance more slowly and retry.
    for f in (SADDLE_SETTINGS["f"], 0.2, 0.05):
        b = bitss(L, S1, S2, **dict(SADDLE_SETTINGS, f=f))
        if classify(L, b.saddle).kind == "index-1 saddle":
            break
        r["notes"].append(f"saddle search with shrink factor f = {f} did not end on a saddle; retrying")
    r["bitss"] = b

    # Step 3. Starting path: slide downhill from each image, join the two walks.
    step = 2e-3 * np.linalg.norm(S1 - S2)
    down1 = descent_path(L, b.x1, step=step)
    down2 = descent_path(L, b.x2, step=step)
    band = resample(np.vstack([S1, down1[::-1], down2, S2]), BAND_IMAGES)

    # Step 4. Minimum-energy path: relax the band; the top image climbs to the saddle.
    path = neb(L, band, k=BAND_SPRING)
    T = path.saddle
    r.update(path=path, T=T, E_T=L.E(T), barrier_S2_to_S1=L.E(T) - L.E(S2))

    # Step 5. For comparison: the barrier along the straight path S2 -> S1.
    E_line, _ = max_along_segment(L, S2, S1, 2001)
    r["straight_barrier_S2_to_S1"] = E_line - L.E(S2)

    r["kind"] = {name: classify(L, x) for name, x in [("S1", S1), ("S2", S2), ("T", T)]}
    return r


def check(r):
    """Return a list of (name, passed, detail)."""
    out = [("gradient matches finite differences", r["grad_err"] < 1e-7, f"max error {r['grad_err']:.1e}")]
    if r["single_state"]:
        return out
    for name, want in [("S1", "minimum"), ("S2", "minimum"), ("T", "index-1 saddle")]:
        k = r["kind"][name]
        out.append((f"{name} is a {want}", k.kind == want, f"{k.kind}, |grad| {k.grad_norm:.1e}"))
        out.append((f"{name} is an equilibrium", k.grad_norm < 1e-8, f"|grad| {k.grad_norm:.1e}"))
    p = r["path"]
    out.append(("elastic band converged", p.converged,
                f"{p.iterations} iterations, max force {p.max_force:.1e} {p.message}"))
    d = float(np.linalg.norm(r["bitss"].saddle - r["T"]))
    out.append(("saddle search and climbing image agree", d < 1e-6, f"distance {d:.1e}"))
    out.append(("straight path is no lower than the saddle",
                r["straight_barrier_S2_to_S1"] >= r["barrier_S2_to_S1"] - 1e-12,
                f"{r['straight_barrier_S2_to_S1']:.4f} vs {r['barrier_S2_to_S1']:.4f}"))
    if r["params"] == PARAMS:  # compare with the paper only for its parameters
        exp = tomllib.loads((HERE / "expected.toml").read_text())
        for key, spec in exp["expected"].items():
            got = r[key]
            out.append((f"{key} matches the paper", abs(got - spec["value"]) <= spec["tol"],
                        f"{got:.4f} vs published {spec['value']} (tol {spec['tol']})"))
    return out


def plot(r, filename):
    import matplotlib.pyplot as plt

    L = make_landscape(**r["params"])
    ymax = 0.95 * min(r["params"]["l1"], r["params"]["l2"])
    xs, ys = np.linspace(-1.5, 2.0, 200), np.linspace(-ymax, ymax, 300)
    Z = np.array([[L.E([x, y]) for x in xs] for y in ys])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].contour(xs, ys, Z, levels=40, linewidths=0.6)
    P = r["path"].images
    ax[0].plot(P[:, 0], P[:, 1], "o-", ms=3, label="minimum-energy path")
    ax[0].plot([r["S2"][0], r["S1"][0]], [r["S2"][1], r["S1"][1]], "--", label="straight path")
    for name in ["S1", "S2", "T"]:
        ax[0].plot(*r[name], "k*" if name == "T" else "ks", ms=8)
        ax[0].annotate(name, r[name], xytext=(6, 6), textcoords="offset points")
    ax[0].set_xlabel("x of hinge A"), ax[0].set_ylabel("y of hinge A"), ax[0].legend(fontsize=8)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    ax[1].plot(s / s[-1], r["path"].energies, "o-", label="minimum-energy path")
    t = np.linspace(0, 1, 400)
    ax[1].plot(t, [L.E(r["S1"] + ti * (r["S2"] - r["S1"])) for ti in t], "--", label="straight path")
    ax[1].set_xlabel("normalized distance from S1"), ax[1].set_ylabel("energy"), ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)


if __name__ == "__main__":
    params = dict(PARAMS)
    if "--h" in sys.argv:
        params["h"] = float(sys.argv[sys.argv.index("--h") + 1])
    r = run(params)
    for note in r["notes"]:
        print(f"note: {note}")
    if not r["single_state"]:
        print(f"S2 energy {r['E_S2']:.5f}, saddle energy {r['E_T']:.5f}, "
              f"barrier out of S2 {r['barrier_S2_to_S1']:.5f} "
              f"(straight path: {r['straight_barrier_S2_to_S1']:.5f})")
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if "--plot" in sys.argv and not r["single_state"]:
        plot(r, HERE / "landscape.png")
        print(f"saved {HERE / 'landscape.png'}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)
