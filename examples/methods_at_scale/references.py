"""Verify each structure's reference points and measure its scales (setup, before any benchmark run).

    python examples/methods_at_scale/references.py truss
    python examples/methods_at_scale/references.py beam
    python examples/methods_at_scale/references.py ribbon      # recomputes the C-L saddle by the example's route (c)
    python examples/methods_at_scale/references.py cylinder    # GPU

For every reference point: energy, max |dE/dx_i|, exact index; for every index-1 saddle, the two minima reached by
sliding downhill from it. Scales: D = |x_B - x_A|; G0 = the largest gradient on the straight line between the
minima (101 points; the small comparison's scale, in the 2-norm, and its largest component); the barriers; the
largest Hessian eigenvalue at each minimum (Lanczos on exact Hessian-vector products); the time of one gradient
and of a batch of 13. Writes runs/refs_<name>.npz and results/refs_<name>.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import structures as S  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.sparse.linalg import LinearOperator, eigsh  # noqa: E402


def lam_max(energy, x):
    hv = jax.jit(lambda v: jax.jvp(jax.grad(energy), (jnp.asarray(x),), (v,))[1])
    n = np.asarray(x).size
    if n <= 3:
        H = np.asarray(jax.hessian(energy)(jnp.asarray(x)))
        return float(np.linalg.eigvalsh(H)[-1]), 0
    cnt = [0]

    def mv(v):
        cnt[0] += 1
        return np.asarray(hv(jnp.asarray(v.ravel())))
    w = eigsh(LinearOperator((n, n), matvec=mv, dtype=np.float64), k=1, which="LA", tol=1e-6,
              return_eigenvectors=False)
    return float(w[0]), cnt[0]


def timing(st, x, reps=50):
    g = st.G
    xj = jnp.asarray(x)
    g(xj).block_until_ready()
    t = time.perf_counter()
    for _ in range(reps):
        g(xj).block_until_ready()
    t1 = (time.perf_counter() - t) / reps
    vg = jax.jit(jax.vmap(jax.grad(st.energy)))
    X = jnp.asarray(np.repeat(np.asarray(x)[None], 13, axis=0))
    vg(X).block_until_ready()
    t = time.perf_counter()
    for _ in range(max(reps // 5, 3)):
        vg(X).block_until_ready()
    t13 = (time.perf_counter() - t) / max(reps // 5, 3)
    return t1, t13


def main(name):
    t0 = time.time()
    log = (lambda *a: print(*a, flush=True))
    kw = dict(compute_saddle=True) if name == "ribbon" else dict(compute=True) if name == "cylinder" else {}
    st = S.BUILDERS[name](**kw) if kw else S.BUILDERS[name]()
    out = dict(name=st.name, n=st.n, points={}, gtol_newton=st.gtol_newton)
    for k, x in st.points.items():
        idx, lam1, v1 = st.index(x)
        out["points"][k] = dict(energy=float(st.E(jnp.asarray(x))), grad_max=float(np.max(np.abs(st.G(jnp.asarray(x))))),
                                index=idx, lowest_eigenvalue=lam1)
        st.indices[k] = idx
        log(f"{name} {k}: E = {out['points'][k]['energy']:.12g}, |g|max {out['points'][k]['grad_max']:.2e}, "
            f"index {idx}, lowest eigenvalue {lam1:.4g}")
        if idx == 1:
            t = time.time()
            ends = st.descend(x, v1)
            names = [None if e is None else st.identify(e) for e in ends]
            out["points"][k]["descends_to"] = [None if n_ is None else n_[0] for n_ in names]
            out["points"][k]["descent_end_distances"] = [None if n_ is None else n_[1] for n_ in names]
            log(f"   descends to {out['points'][k]['descends_to']} (distances "
                f"{out['points'][k]['descent_end_distances']}) in {time.time() - t:.0f} s")
    xa, xb = st.points[st.A], st.points[st.B]
    ts = np.linspace(0, 1, 101)
    g2, ginf, Es = [], [], []
    for t in ts:
        y = jnp.asarray(xa + t * (xb - xa))
        g = np.asarray(st.G(y))
        g2.append(float(np.linalg.norm(g)))
        ginf.append(float(np.max(np.abs(g))))
        Es.append(float(st.E(y)))
    Ea, Eb = out["points"][st.A]["energy"], out["points"][st.B]["energy"]
    saddles = {k: v for k, v in out["points"].items() if v["index"] == 1}
    out.update(D=st.D, G0_2norm=max(g2), G0_inf=max(ginf), straight_line_max_energy=max(Es),
               straight_line_argmax_t=float(ts[int(np.argmax(Es))]),
               barriers={k: dict(from_A=v["energy"] - Ea, from_B=v["energy"] - Eb) for k, v in saddles.items()})
    for k in (st.A, st.B):
        lm, nmv = lam_max(st.energy, st.points[k])
        out["points"][k]["lambda_max"] = lm
        out["points"][k]["lambda_max_matvecs"] = nmv
        log(f"{name} {k}: lambda_max = {lm:.6g} ({nmv} Hessian-vector products)")
    t1, t13 = timing(st, xa)
    out.update(seconds_per_gradient=t1, seconds_per_batch13=t13, device=jax.default_backend(),
               seconds_total=time.time() - t0)
    log(f"{name}: n = {st.n}, D = {st.D:.6g}, G0 (2-norm) = {max(g2):.4g}, G0 (max component) = {max(ginf):.4g}, "
        f"straight-line max energy {max(Es):.10g} at t = {out['straight_line_argmax_t']:.2f}; barriers {out['barriers']}")
    log(f"{name}: one gradient {1e3 * t1:.3f} ms, 13 at once {1e3 * t13:.3f} ms ({jax.default_backend()})")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"refs_{name}.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez(S.RUNS / f"refs_{name}.npz", **{k: np.asarray(v) for k, v in st.points.items()})
    log(f"{name}: wrote results/refs_{name}.json and runs/refs_{name}.npz ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1])
