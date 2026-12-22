from common import *
from step2_symmetry import symmetry
m = Model(100, 4)
z = np.load(RESULTS / "nw4_branch.npz")
out = []
for k in (0, len(z["lam"]) // 3, len(z["lam"]) // 2, len(z["lam"]) - 2):
    x, lam = z["x"][k], float(z["lam"][k])
    s = symmetry(m, m.X(x))
    out.append(dict(phi=float(np.rad2deg(lam)), g=float(np.max(np.abs(np.asarray(m.R.grad(jnp.asarray(x), 0.0, jnp.float64(lam)))))),
                    order=s["order"], misfit_in=s["max_misfit_in_group"], index=m.index(x, lam)))
    log(str(out[-1]))
dump("step4_nw4_points.json", out)
