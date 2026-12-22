"""Validation of the rod solver against the paper's Fig. S4 readings at 80 deg (E open 20.13, folded 15.6), starting from the shell states."""
import time
from common import STATES, RESULTS, Model, dump, log
from rod import *

sh = Model(100, 2)
A = np.load(STATES / "crease_ts_N8_A.npz")
Fo = np.load(STATES / "folded_N8_down.npz")
phi = np.deg2rad(80.0)
starts = {"open": A["x"][int(np.argmin(abs(A["lam"] - phi)))],
          "folded": Fo["x"][int(np.argmin(abs(Fo["lam"] - phi)))]}
paper = {"open": 20.13, "folded": 15.6}
out = {}
for m in (16, 32):
    rod = Rod(m)
    flat = np.array([[rot_np(np.array([2 * np.pi * (a * m + j) / rod.n, 0, 0])) for j in range(1, m + 1)]
                     for a in range(N)])
    E0, C0 = rod._parts(jnp.asarray(flat), 0.0)
    log(f"m = {m}: flat annulus E {float(E0):.1e}, closure {float(jnp.abs(C0).max()):.1e}")
    for name, x in starts.items():
        t0 = time.time()
        R0 = frames_from_shell(sh, sh.X(x), rod)
        try:
            R, lam, its = rod.newton(R0, phi)
        except RuntimeError as e:
            out.setdefault(name, []).append(dict(m=m, error=str(e)))
            log(f"  {name}: {e}")
            continue
        eig, index, _ = rod.modes(R, lam, phi)
        sym = rod.symmetries(R, phi)
        group = [k for k, v in sym.items() if v < 1e-6]
        E = rod.energy(R, phi)
        out.setdefault(name, []).append(dict(m=m, E=E, paper_E=paper[name], index=index, newton_steps=its,
                                             force=float(np.linalg.norm(lam)), group=group, lowest=eig))
        log(f"  {name:15s}: E {E:.4f} (paper, read: {paper[name]}), index {index}, {its} Newton steps, "
            f"{time.time() - t0:.1f} s; symmetry {group}; lowest by class "
            f"{ {k: round(v[0], 4) for k, v in eig.items()} }")
        np.save(RESULTS / f"rod_{name.split()[0]}_80_m{m}.npy", R)
dump("rod_check_80deg.json", out)
