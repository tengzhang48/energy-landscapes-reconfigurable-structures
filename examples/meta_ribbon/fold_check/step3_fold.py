"""Steps 3 and 4: symmetry class of the critical mode, the other classes along both sides of the end, and the fold
tests (lambda^2 and barrier^(2/3) linear in phi, overlap of the mode with dx/dphi).  python step3_fold.py W"""
import sys
from common import *
from modes import analyse, group_of
from step2_symmetry import symmetry

W = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
m = Model(W, 2)
if W == 100:
    A = np.load(STATES / "crease_ts_N8_A.npz")
    F = np.load(STATES / "crease_ts_N8_fold.npz")
    sweep = np.load(STATES / "sweep_creases_N8_states.npz")
    k_turn = int(np.argmax(F["lam"]))
    opening = [(x, float(l)) for x, l in zip(sweep["states"], sweep["phi"]) if np.rad2deg(l) > 13]
    opening += [(x, float(l)) for x, l in zip(A["x"], A["lam"]) if np.rad2deg(l) > 70.5]
    opening += [(x, float(l)) for x, l in zip(F["x"][1:k_turn + 1], F["lam"][1:k_turn + 1])]
    back = [(x, float(l)) for x, l in zip(F["x"][k_turn + 1:], F["lam"][k_turn + 1:])]
else:
    b1 = np.load(STATES / f"width_check_N8_W{W:g}_open.npz")
    b2 = np.load(STATES / f"width_check_N8_W{W:g}_ts.npz")
    opening = [(x, float(l)) for x, l in zip(b1["x"], b1["lam"])]
    back = [(x, float(l)) for x, l in zip(b2["x"][1:], b2["lam"][1:])]


def closest(pool, deg):
    return min(range(len(pool)), key=lambda i: abs(pool[i][1] - np.deg2rad(deg)))


# -- the fold itself --------------------------------------------------------------
from paths import branch  # noqa: E402
gtol = 1e-6 * (W / 100.0) ** 3
if W == 100:
    z = np.load(RESULTS / "fold_state_W100.npz")
    xf, phif = z["x"], float(z["lam"])
    null = z["null"]
else:
    top = int(np.argmax([l for _, l in opening]))
    k0 = closest(opening[: top + 1], np.rad2deg(opening[top][1]) - 0.3)
    b = branch(m.R, opening[k0][0], opening[k0][1], 0.0, control="phi", direction=1.0, lam_max=np.deg2rad(125.0),
               ds=0.005, ds_max=0.03, max_points=80, gtol=gtol, stop_after_folds=1)
    xf, phif, null = b.folds[0]["x"], float(b.folds[0]["lam"]), b.folds[0]["null_vector"]
fdeg = float(np.rad2deg(phif))
X = m.X(xf)
at, v, _ = analyse(m, X, phif, check=True, want_tangent=False)
full = np.zeros(m.R.free.size)
full[m.R.free_idx] = null
Rb = m.rigid_basis(X)
full -= Rb @ (Rb.T @ full)
at["overlap_mode_with_branch_tangent"] = float(abs(v @ full) / np.linalg.norm(full))
at["group_order"] = symmetry(m, X)["order"]
log(f"W {W:g}: fold {fdeg:.5f} deg; group {at['group']}; lowest mode {at['lowest']['value']:.2e} in "
    f"{at['lowest']['irrep']}, parities {np.round(at['mode_parities'], 6).tolist()}, overlap with branch tangent "
    f"{at['overlap_mode_with_branch_tangent']:.6f}, |v.Fphi|/|Fphi| {at['Fphi_projection_lowest_mode']:.2e} (other "
    f"classes {({k: float(f'{x:.1e}') for k, x in at['Fphi_projection_other_modes'].items() if k[:2] != 'A1'})})")
log("  lowest by class at the fold: " + ", ".join(f"{k} {w[0]:.4g} (next {w[1]:.4g})" for k, w in at["eig"].items()))

# -- both sides of the branch -----------------------------------------------------
top = [l for _, l in opening]
sel_open = sorted(set([closest(opening, d) for d in (14, 20, 40, 60, 80, 100, 106, 110, 112, 114, 115, 116)
                       if np.deg2rad(d) <= max(top)] + [closest(opening, fdeg - d) for d in (0.3, 0.1, 0.03, 0.01)]))
sel_back = sorted(set([closest(back, fdeg - d) for d in (0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 4.0, 8.0)]
                      + [closest(back, d) for d in (100, 80, 60, 40, 24) if np.deg2rad(d) >= min(l for _, l in back)]))
rows = []
for side, pool, sel in (("open", opening, sel_open), ("returning", back, sel_back)):
    for i in sel:
        x, lam = pool[i]
        sym = symmetry(m, m.X(x))
        if sym["order"] != 4:
            log(f"  {side} {np.rad2deg(lam):.3f}: group order {sym['order']}")
        try:
            r, _, _ = analyse(m, m.X(x), lam, nev=3)
        except ValueError as e:
            log(f"  {side} {np.rad2deg(lam):.3f}: {e}")
            continue
        r.update(side=side, order=sym["order"])
        rows.append(r)
print(f"{'side':9s} {'phi':>9s} {'idx':>3s} {'A1':>10s} {'A2':>8s} {'B1':>8s} {'B2':>8s} {'|v.Fphi|':>9s} {'ovl dx':>7s}")
for r in rows:
    e = r["eig"]
    print(f"{r['side']:9s} {r['phi']:9.4f} {r['index']:3d} {e['A1 (invariant)'][0]:10.4f} {e['A2'][0]:8.4f} "
          f"{e['B1'][0]:8.3f} {e['B2'][0]:8.3f} {r['Fphi_projection_A1_mode']:9.2e} "
          f"{r['overlap_A1_mode_with_dxdphi']:7.4f}", flush=True)

# -- fold tests -------------------------------------------------------------------
fit = {}
pts = [r for r in rows if r["side"] == "open" and 0.005 < fdeg - r["phi"] < 0.45]
ph = np.array([r["phi"] for r in pts])
lam1 = np.array([r["eig"]["A1 (invariant)"][0] for r in pts])
p2 = np.polyfit(ph, lam1 ** 2, 1)
fit["lambda_points"] = [ph.tolist(), lam1.tolist()]
fit["lambda2_linear_zero_deg"] = float(-p2[1] / p2[0])
fit["lambda_exponent"] = float(np.polyfit(np.log(fdeg - ph), np.log(lam1), 1)[0])
# the other classes near the end, linear in the critical eigenvalue (smooth along the arc, both sides)
near = [r for r in rows if abs(r["phi"] - fdeg) < 0.35]
crit = np.array([r["eig"]["A1 (invariant)"][0] for r in near])
for name in ("A2", "B1", "B2"):
    val = np.array([r["eig"][name][0] for r in near])
    s, c = np.polyfit(crit, val, 1)
    x0 = -c / s
    fit[name] = dict(at_fold=float(c), slope_vs_critical=float(s), critical_value_where_zero=float(x0),
                     side_of_zero="open (stable) side" if x0 > 0 else "returning side")
    if x0 < 0:        # equivalent angle on the returning side, from lambda^2 linear in phi
        fit[name]["deg_below_fold_on_returning_side"] = float(x0 ** 2 / -p2[0])
bar = []
for d in (0.01, 0.03, 0.1, 0.3, 1.0, 2.0):
    phi = np.deg2rad(fdeg - d)
    states = []
    for pool in (opening, back):
        x, lam = pool[closest(pool, fdeg - d)]
        # start on the parabola through the fold state: x_f + sqrt(d / d_ref) (x - x_f)
        ratio = np.sqrt(d / max(fdeg - np.rad2deg(lam), 1e-9))
        n = m.newton(xf + min(ratio, 3.0) * (x - xf), phi)
        states.append((n.converged, m.index(n.x, phi) if n.converged else -1, m.X(n.x)))
    (c1, i1, X1), (c2, i2, X2) = states
    if c1 and c2 and i1 == 0 and i2 == 1:
        bar.append(dict(delta_deg=d, barrier=m.energy(X2, phi) - m.energy(X1, phi)))
    else:
        log(f"  barrier at fold - {d}: skipped (converged {c1},{c2}, index {i1},{i2})")
d_ = np.array([b["delta_deg"] for b in bar])
E_ = np.array([b["barrier"] for b in bar])
small = d_ <= 0.31
fit["barriers"] = bar
fit["barrier_exponent"] = float(np.polyfit(np.log(d_[small]), np.log(E_[small]), 1)[0])
q = np.polyfit(fdeg - d_[small], E_[small] ** (2.0 / 3.0), 1)
fit["barrier23_linear_zero_deg"] = float(-q[1] / q[0])
log(f"fold tests: lambda^2 linear gives zero at {fit['lambda2_linear_zero_deg']:.4f} deg (located {fdeg:.4f}), "
    f"lambda ~ (phi_f - phi)^{fit['lambda_exponent']:.3f}; barrier ~ (phi_f - phi)^{fit['barrier_exponent']:.3f}, "
    f"barrier^(2/3) linear gives zero at {fit['barrier23_linear_zero_deg']:.4f} deg")
log(f"barriers: " + ", ".join(f"{b['delta_deg']}: {b['barrier']:.3e}" for b in bar))
for name in ("A2", "B1", "B2"):
    log(f"  class {name}: {fit[name]}; minimum on the open side "
        f"{min(r['eig'][name][0] for r in rows if r['side'] == 'open'):.4g}, on the returning side "
        f"{min(r['eig'][name][0] for r in rows if r['side'] == 'returning'):.4g}")
dump(f"step3_fold_W{W:g}.json", dict(W=W, fold_deg=fdeg, at_fold=at, rows=rows, fit=fit))
log("done")
