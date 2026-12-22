"""Step 4: four rows across at w = l/100. The two-row open state at 110 deg is interpolated onto the finer mesh,
relaxed, continued to the end of the branch, and the end is classified."""
from common import *
from modes import analyse
from scipy.interpolate import CubicSpline
from paths import branch
from step2_symmetry import symmetry

old, new = Model(100, 2), Model(100, 4)
A = np.load(STATES / "crease_ts_N8_A.npz")
k = int(np.argmin(abs(A["lam"] - np.deg2rad(110.0))))
phi0 = float(A["lam"][k])
Xo = old.X(A["x"][k])
go, gn = old.R.grid, new.R.grid
w = old.R.w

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
    uo = (a + (s - a)) * old.M
    prof = np.array([splines[r][a](uo) for r in sorted(splines)])
    v = -0.5 * w + w * row / 4
    X[nd] = [np.interp(v, v_old, prof[:, i]) for i in range(3)]
X = new.R.gauge(X)
log(f"n_w = 4: M = {new.M}, {new.R.n_free} unknowns; start from {np.rad2deg(phi0):.1f} deg, E {new.R.shell_E(new.R.x_of(X), 0.0, phi0):.4f}")
r = newton_minimize(new.R.energy, new.R.x_of(X), new.R.plan, args=(jnp.float64(0.0), jnp.float64(phi0)), gtol=1e-6,
                    radius=1e-3, max_steps=200)
x0 = np.asarray(r.x)
log(f"relaxed: converged {r.converged} ({r.steps} steps, |g| {r.grad_max:.1e}), E {new.R.shell_E(x0, 0.0, phi0):.4f} "
    f"(two rows: {old.R.shell_E(A['x'][k], 0.0, phi0):.4f}), index {new.index(x0, phi0)}, group order "
    f"{symmetry(new, new.X(x0))['order']}")
b = branch(new.R, x0, phi0, 0.0, control="phi", direction=1.0, lam_max=np.deg2rad(125.0), ds=0.01, ds_max=0.06,
           max_points=250, gtol=1e-6, stop_after_folds=1)
idx = b.index
log(f"continuation: {len(b.lam)} points to {np.rad2deg(b.lam[-1]):.3f} deg (max {np.rad2deg(b.lam.max()):.4f}), indices "
    f"{sorted(set(idx.tolist()))}, changes " + str([(round(float(np.rad2deg(b.lam[i])), 4), int(idx[i - 1]), int(idx[i]))
                                                    for i in range(1, len(idx)) if idx[i] != idx[i - 1]])
    + f"; {b.message}")
f = b.folds[0]
xf, phif = f["x"], float(f["lam"])
np.savez_compressed(RESULTS / "nw4_branch.npz", x=b.x, lam=b.lam, fold_x=xf, fold_lam=phif, null=f["null_vector"])
Xf = new.X(xf)
at, v, _ = analyse(new, Xf, phif, nev=2, want_tangent=False)
full = np.zeros(new.R.free.size)
full[new.R.free_idx] = f["null_vector"]
Rb = new.rigid_basis(Xf)
full -= Rb @ (Rb.T @ full)
at["overlap_mode_with_branch_tangent"] = float(abs(v @ full) / np.linalg.norm(full))
at["group_order"] = symmetry(new, Xf)["order"]
ret = int(sum(idx > 0))
out = dict(M=new.M, unknowns=int(new.R.n_free), fold_deg=float(np.rad2deg(phif)), at_fold=at,
           E_fold_strip=new.R.shell_E(xf, 0.0, phif), lam=np.rad2deg(b.lam).tolist(), index=idx.tolist())
log(f"fold {out['fold_deg']:.5f} deg: group order {at['group_order']}, lowest mode {at['lowest']['value']:.2e} in "
    f"{at['lowest']['irrep']}, parities {np.round(at['mode_parities'], 5).tolist()}, overlap with branch tangent "
    f"{at['overlap_mode_with_branch_tangent']:.6f}, |v.Fphi|/|Fphi| {at['Fphi_projection_lowest_mode']:.2e}")
log("  lowest by class at the fold: " + ", ".join(f"{k_} {w_[0]:.4g} (next {w_[1]:.4g})" for k_, w_ in at["eig"].items()))
dump("step4_nw4.json", out)
log("done")
