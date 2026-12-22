"""The undamped run (implicit midpoint, nu = 0) over 0.6 to 10 s: principal motions, share of the kinetic energy on
the unstable mode of the transition state, and the energy left above the barrier. Needs data/im_040_nu0.npz
(LARGE_FILES.md). Writes results/conservative_10s.json."""
import json

import numpy as np

from common import HERE, load_states

z = np.load(HERE / "data" / "im_040_nu0.npz")
meta = json.loads(str(z["meta"]))
xs = load_states()[0.40]["x_s2"]
t, q, v, T, V, M, vu = (z[k] for k in ("t", "q", "v", "T", "V", "M", "vu"))
barrier = meta["E_s2"] - meta["E_min"]
sel = t >= 0.6
sv = np.linalg.svd(v[sel] * np.sqrt(M), compute_uv=False)
f = sv ** 2 / (sv ** 2).sum()
xi = (q - xs) @ (M * vu)
xidot = v @ (M * vu)
above = T[sel] + V[sel] - meta["E_min"] - barrier
out = dict(window=[0.6, float(t[sel][-1])], n90=int(np.searchsorted(np.cumsum(f), 0.90) + 1),
           n99=int(np.searchsorted(np.cumsum(f), 0.99) + 1), PR=float(1 / (f ** 2).sum()),
           share_T_unstable=float((0.5 * xidot[sel] ** 2).mean() / T[sel].mean()), xi_max=float(xi[sel].max()),
           d_s2_min=float(np.sqrt(((q[sel] - xs) ** 2) @ M).min()),
           E_minus_barrier=[float(above.min()), float(above.max())])
(HERE / "results" / "conservative_10s.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
