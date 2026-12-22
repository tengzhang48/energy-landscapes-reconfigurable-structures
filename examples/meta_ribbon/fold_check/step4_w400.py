"""Step 4: a third width, w = l/400 (two rows). The l/200 open state at 109 deg is interpolated, relaxed, continued
to the end of the branch, and the end is classified."""
from common import *
from scipy.interpolate import CubicSpline
from paths import branch
from step2_symmetry import symmetry

old, new = Model(200, 2), Model(400, 2)
b1 = np.load(STATES / "width_check_N8_W200_open.npz")
k = int(np.argmin(abs(b1["lam"] - np.deg2rad(109.0))))
phi0 = float(b1["lam"][k])
Xo = old.X(b1["x"][k])
go, w = old.R.grid, old.R.w
splines = {}
for row in sorted(set(go.row.tolist())):
    sel = go.row == row
    u, idx = np.unique(go.u[sel], return_index=True)
    P = Xo[go.glue[sel]][idx]
    splines[row] = [CubicSpline(u[(u >= a * old.M) & (u <= (a + 1) * old.M)], P[(u >= a * old.M) & (u <= (a + 1) * old.M)])
                    for a in range(N)]
v_old = np.array([-0.5 * w + w * r / 2 for r in sorted(splines)])
X = np.zeros((new.n, 3))
for nd, (u, row) in enumerate(new.key):
    s = u / new.U * N
    a = min(int(s), N - 1)
    prof = np.array([splines[r][a]((a + (s - a)) * old.M) for r in sorted(splines)])
    v = -0.5 * new.R.w + new.R.w * row / 2
    X[nd] = [np.interp(v, v_old, prof[:, i]) for i in range(3)]
gtol = 1e-6 * 4.0 ** 3
x0 = new.R.x_of(new.R.gauge(X))
log(f"w = l/400: M = {new.M}, {new.R.n_free} unknowns, start from {np.rad2deg(phi0):.1f} deg")
from paths import relax_homotopy
r = relax_homotopy(new.R, x0, 0.0, phi0, scales=(1e-3, 1e-2, 1e-1, 1.0), gtol=gtol, max_steps=60, radius=1e-3)
log(f"relaxed (membrane restored in stages): converged {r.converged} ({r.steps} steps, |g| {r.grad_max:.1e}), E "
    f"{new.R.shell_E(r.x, 0.0, phi0):.4f}")
b = branch(new.R, np.asarray(r.x), phi0, 0.0, control="phi", direction=1.0, lam_max=np.deg2rad(125.0), ds=0.01,
           ds_max=0.06, max_points=200, gtol=gtol, stop_after_folds=1)
idx = b.index
f = b.folds[0]
xf, phif = f["x"], float(f["lam"])
sym = symmetry(new, new.X(xf))
out = dict(W=400, M=new.M, unknowns=int(new.R.n_free), fold_deg=float(np.rad2deg(phif)), group=sym["group"],
           E_fold_strip=new.R.shell_E(xf, 0.0, phif), lam=np.rad2deg(b.lam).tolist(), index=idx.tolist(),
           g_fold=float(np.max(np.abs(np.asarray(new.R.grad(jnp.asarray(xf), 0.0, jnp.float64(phif)))))))
np.savez_compressed(RESULTS / "w400_branch.npz", x=b.x, lam=b.lam, fold_x=xf, fold_lam=phif, null=f["null_vector"])
dump("step4_w400.json", out)
log(f"w = l/400: fold {out['fold_deg']:.4f} deg, E {out['E_fold_strip']:.3f}, group order {sym['order']}, indices "
    f"{sorted(set(idx.tolist()))}, |g| {out['g_fold']:.1e}; {b.message}")
