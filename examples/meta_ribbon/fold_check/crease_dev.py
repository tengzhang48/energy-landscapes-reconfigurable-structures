from common import *
z = np.load(RESULTS / "fold_state_W100.npz")
b = np.load(STATES / "width_check_N8_W200_open.npz")
k = int(np.argmax(b["lam"]))
out = {}
for W, x, lam in ((100, z["x"], float(z["lam"])), (200, b["x"][k], float(b["lam"][k]))):
    m = Model(W, 2)
    th = np.rad2deg(m.R.crease_angles(jnp.asarray(x)))
    d = th - np.rad2deg(lam)
    out[W] = dict(phi=float(np.rad2deg(lam)), mean_dev_deg=float(d.mean()), min_dev_deg=float(d.min()),
                  max_dev_deg=float(d.max()), crease_energy=m.R.crease_energy(jnp.asarray(x), 0.0, lam),
                  strip_energy=m.R.shell_E(jnp.asarray(x), 0.0, lam))
    log(f"W {W}: {out[W]}")
dump("crease_deviation_at_fold.json", out)
