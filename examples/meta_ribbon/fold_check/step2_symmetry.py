"""Step 2: which of the 16 operations (with the best rigid motion, det Q = det sigma) leave each state unchanged?"""
from common import *

TOL = 1e-5      # RMS misfit / l below which an operation is counted as a symmetry of the state


def symmetry(m, X):
    rows = {}
    for s, k in ops():
        p = m.perm(s, k)
        _, _, rms = kabsch(X[p], X, s, m.strip)
        _, _, rms_all = kabsch(X[p], X, s, np.ones(m.n, bool))
        _, _, rms_wrong = kabsch(X[p], X, -s, m.strip)
        rows[op_name(s, k)] = (rms, rms_all, rms_wrong, (s, k))
    group = [o for o, v in rows.items() if v[0] < TOL]
    rest = [v[0] for o, v in rows.items() if o not in group]
    return dict(order=len(group), group=group, max_misfit_in_group=max(rows[o][0] for o in group),
                max_misfit_in_group_all_nodes=max(rows[o][1] for o in group),
                min_misfit_outside=min(rest) if rest else None, misfit={o: v[0] for o, v in rows.items()})


if __name__ == "__main__":
    m = Model(100, 2)
    sweep = np.load(STATES / "sweep_creases_N8_states.npz")
    A = np.load(STATES / "crease_ts_N8_A.npz")
    F = np.load(STATES / "crease_ts_N8_fold.npz")
    fold = np.load(RESULTS / "fold_state_W100.npz")
    k_turn = int(np.argmax(F["lam"]))
    sets = [("sweep", sweep["states"], sweep["phi"], range(1, len(sweep["phi"]))),
            ("open_A", A["x"], A["lam"], range(len(A["lam"]))),
            ("open_to_fold", F["x"][: k_turn + 1], F["lam"][: k_turn + 1], range(k_turn + 1)),
            ("fold_state", fold["x"][None], np.atleast_1d(fold["lam"]), range(1)),
            ("returning", F["x"][k_turn + 1:], F["lam"][k_turn + 1:], range(0, len(F["lam"]) - k_turn - 1))]
    out = dict(tolerance=TOL)
    for name, X_, lam, ks in sets:
        recs = []
        for k in ks:
            r = symmetry(m, m.X(X_[k]))
            r["phi"] = float(np.rad2deg(lam[k]))
            if name == "sweep":
                r["index"] = m.index(X_[k], lam[k])
                r["g_max"] = float(np.max(np.abs(np.asarray(m.R.grad(jnp.asarray(X_[k]), 0.0, jnp.float64(lam[k]))))))
            recs.append(r)
        out[name] = recs
        seq = []
        for r in recs:
            tag = (r["order"], tuple(r["group"])) + ((r["index"],) if "index" in r else ())
            if not seq or seq[-1][0] != tag:
                seq.append([tag, r["phi"], r["phi"], r["max_misfit_in_group"], r["min_misfit_outside"]])
            seq[-1][2] = r["phi"]
            seq[-1][3] = max(seq[-1][3], r["max_misfit_in_group"])
            if r["min_misfit_outside"] is not None:
                seq[-1][4] = min(seq[-1][4], r["min_misfit_outside"])
        for tag, a, b, inside, outside in seq:
            log(f"{name}: phi {a:8.3f} -> {b:8.3f}: order {tag[0]}" + (f", index {tag[2]}" if len(tag) > 2 else "")
                + f", misfit inside <= {inside:.1e}, outside >= "
                + (f"{outside:.1e}" if outside is not None else "-") + f"; {', '.join(tag[1]) if tag[0] < 16 else 'all 16'}")
    dump("step2_symmetry_W100.json", out)
    log("done")
