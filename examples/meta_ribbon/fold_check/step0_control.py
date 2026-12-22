"""Step 0 (control): reload the stored states; residual gradient, index on both sides of the fold, fold angle."""
from common import *
from paths import branch

m = Model(100, 2)
A = np.load(STATES / "crease_ts_N8_A.npz")
F = np.load(STATES / "crease_ts_N8_fold.npz")
out = {}
for name, z in (("A", A), ("fold", F)):
    recs = []
    for x, lam in zip(z["x"], z["lam"]):
        X = m.X(x)
        G = m.grad_full(X, lam)
        g_free = float(np.max(np.abs(np.asarray(m.R.grad(jnp.asarray(x), 0.0, jnp.float64(lam))))))
        recs.append(dict(phi=float(np.rad2deg(lam)), g_free=g_free, g_all_dofs=float(np.max(np.abs(G))),
                         index=m.index(x, lam), E_total=m.energy(X, lam), E_strip=m.R.shell_E(x, 0.0, lam)))
    out[name] = recs
    log(f"{name}: {len(recs)} states, phi {recs[0]['phi']:.3f} -> {recs[-1]['phi']:.3f}, max |g| free "
        f"{max(r['g_free'] for r in recs):.2e}, max |g| all dofs {max(r['g_all_dofs'] for r in recs):.2e}")
    changes = [(recs[i - 1]["phi"], recs[i]["phi"], recs[i - 1]["index"], recs[i]["index"])
               for i in range(1, len(recs)) if recs[i]["index"] != recs[i - 1]["index"]]
    log(f"  indices {sorted(set(r['index'] for r in recs))}, changes {changes}")
    out[name + "_index_changes"] = changes

bF = branch(m.R, F["x"][0], float(F["lam"][0]), 0.0, control="phi", direction=1.0, lam_min=np.deg2rad(115.0),
            lam_max=np.deg2rad(120.0), ds=0.005, ds_max=0.03, max_points=80, gtol=1e-6, stop_after_folds=1)
log(f"continuation: {len(bF.lam)} points, phi {np.rad2deg(bF.lam[0]):.3f} -> {np.rad2deg(bF.lam[-1]):.3f}, max {np.rad2deg(bF.lam.max()):.4f}; {bF.message}")
fold = bF.folds[0]
out["fold_deg"] = float(np.rad2deg(fold["lam"]))
out["fold_located"] = bool(fold["located"])
out["fold_g_free"] = float(np.max(np.abs(np.asarray(m.R.grad(jnp.asarray(fold["x"]), 0.0, jnp.float64(fold["lam"]))))))
log(f"continuation re-run from {np.rad2deg(F['lam'][0]):.3f} deg: fold at {out['fold_deg']:.5f} deg "
    f"(located {fold['located']}, |g| {out['fold_g_free']:.1e})")
np.savez_compressed(RESULTS / "fold_state_W100.npz", x=fold["x"], lam=fold["lam"], null=fold["null_vector"],
                    branch_x=bF.x, branch_lam=bF.lam, branch_index=bF.index)
dump("step0_control.json", out)
log("done")
