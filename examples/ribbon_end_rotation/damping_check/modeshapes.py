"""(a) What the soft modes of the U+S- well are (parity about midspan, share of each displacement
component in the mass metric); (b) a basis-free count of the motion: principal components of
sqrt(M) v over a time window. Writes results/modes.json; the counts of runs whose data/ file is
absent are kept as stored."""
import json

import numpy as np
import scipy.linalg as sl

import reconfig.jax as rj  # noqa: F401
import jax.numpy as jnp
from reconfig.jax.hessian import sparse_hessian

from common import HERE, load_states
from ribbon import Ribbon

R = Ribbon(200)
S = load_states()
M = R.mass_diagonal()
free = np.asarray(R.free)
stored = HERE / "results" / "modes.json"
out = dict(modes={}, pca=json.loads(stored.read_text())["pca"] if stored.exists() else {})


def profiles(mode):
    full = np.zeros(R.rod.n_dof)
    full[free] = mode
    m = np.zeros(R.rod.n_dof)
    m[free] = M
    return full, m


for dL in (0.40, 0.38, 0.35):
    s = S[dL]
    a = s["alpha"]
    H = sparse_hessian(R.energy, jnp.asarray(s["x_min"]), R.plan, (a, dL, s["dW"])).toarray()
    w2, Phi = sl.eigh(H, np.diag(M), subset_by_index=[0, 3])
    rows = []
    for k in range(4):
        full, m = profiles(Phi[:, k])
        comp = {}
        parity = {}
        for name, sl_ in (("x", slice(0, None, 4)), ("y", slice(1, None, 4)), ("z", slice(2, None, 4)),
                          ("theta", slice(3, None, 4))):
            u, mu = full[sl_], m[sl_]
            comp[name] = float(u @ (mu * u))
            even, odd = 0.5 * (u + u[::-1]), 0.5 * (u - u[::-1])
            parity[name] = float((even @ (mu * even) - odd @ (mu * odd)) / max(u @ (mu * u), 1e-30))
        rows.append(dict(mode=k + 1, omega=float(np.sqrt(w2[k])), period_s=float(2 * np.pi / np.sqrt(w2[k])),
                         kinetic_by_component=comp, parity_plus1_even_minus1_odd=parity))
    out["modes"][str(dL)] = rows

for name in sorted(p.stem for p in (HERE / "data").glob("*.npz")):
    z = np.load(HERE / "data" / f"{name}.npz")
    meta = json.loads(str(z["meta"]))
    t, v, Mr = z["t"], z["v"], z["M"]
    res = {}
    for lab, lo, hi in (("0.6_to_2.5s", 0.6, 2.5),):
        sel = (t >= lo) & (t <= hi)
        sv = np.linalg.svd(v[sel] * np.sqrt(Mr), compute_uv=False)
        f = sv ** 2 / (sv ** 2).sum()
        res[lab] = dict(first=[float(x) for x in f[:6]], n90=int(np.searchsorted(np.cumsum(f), 0.90) + 1),
                        n99=int(np.searchsorted(np.cumsum(f), 0.99) + 1), PR=float(1 / (f ** 2).sum()))
    out["pca"][name] = res

(HERE / "results" / "modes.json").write_text(json.dumps(out, indent=1))
for dL, rows in out["modes"].items():
    for r in rows:
        tot = sum(r["kinetic_by_component"].values())
        print(dL, "mode", r["mode"], "omega", round(r["omega"], 1),
              {k: round(v / tot, 3) for k, v in r["kinetic_by_component"].items()},
              "parity", {k: round(v, 2) for k, v in r["parity_plus1_even_minus1_odd"].items()})
for k, v in out["pca"].items():
    w = v["0.6_to_2.5s"]
    print(k, "PCA first", [round(x, 3) for x in w["first"][:4]], "n90", w["n90"], "n99", w["n99"], "PR", round(w["PR"], 2))
