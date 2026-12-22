"""Cost of each kind of evaluation, measured once, in units of one gradient of the full finite-element model.

The methods of Part 3 call different things: gradients, energies, Hessian-vector products and dense Hessians of
the reduced energy E_red (methods.Reduced), and gradients and sparse Hessians of the full model (bordered Newton,
probe, path). Their wall times are measured here on the roller cap at Delta V / R^3 = 0.70 (4 elements through the
thickness), each averaged over many calls after compilation, and stored in results/cost.json; compare_methods.py
converts every count into full-model gradient-equivalents with these ratios.

Run from the example folder: PYTHONPATH=../../src python studies/cost.py  (about 1 min).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from caps import single_cap  # noqa: E402
from landscape import states_at_volume  # noqa: E402
from methods import Reduced  # noqa: E402


def _time(f, n):
    f()
    t = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t) / n


def main():
    r, d = single_cap("thick_roller", nt=4)
    s, path = d["solid"], d["path"]
    A, S, B = states_at_volume(s, path, 0.70)
    red = Reduced(s, 0.70, S["q"])
    q = jnp.asarray(S["q"])
    y = jnp.asarray(red.y_of(S["q"]))
    v = jnp.asarray(np.random.default_rng(0).standard_normal(red.n))
    t = dict(
        fe_gradient=_time(lambda: s.grad_energy(q).block_until_ready(), 400),
        fe_energy=_time(lambda: s.energy(q).block_until_ready(), 400),
        fe_sparse_hessian=_time(lambda: s.hessian(q, S["p"]), 60),
        red_gradient=_time(lambda: red.g(y).block_until_ready(), 400),
        red_energy=_time(lambda: red.e(y).block_until_ready(), 400),
        red_hvp=_time(lambda: red.hv(y, v).block_until_ready(), 400),
        red_dense_hessian=_time(lambda: red.h(y).block_until_ready(), 20),
    )
    base = t["fe_gradient"]
    out = dict(seconds=t, in_fe_gradients={k: v / base for k, v in t.items()}, n_free=s.n_free, n_reduced=red.n,
               note="wall times on a shared machine, one thread; ratios to one full-model gradient")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "cost.json").write_text(json.dumps(out, indent=1))
    for k, v in out["in_fe_gradients"].items():
        print(f"{k:20s} {t[k] * 1e3:8.3f} ms  = {v:8.2f} full-model gradients")


if __name__ == "__main__":
    main()
