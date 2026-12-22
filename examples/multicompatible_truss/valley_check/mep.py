"""The exact minimum-energy path (steepest descent from the two saddles) against the bands."""
import json

from scipy.integrate import solve_ivp

from common import *
from band import neb_run, batch
from reconfig import refine_saddle, classify, resample

t, g = build("p3p6b")
L = t.landscape()
s = np.load(OUT / "states.npz")
uv, A1, iv = s["frame"], s["A1"], int(s["iv"])
z = np.load(OUT / "authors_frames_global.npz")
U = np.array([t.pack(f) for f in z["1_2"]])
C1, C2 = U[0], U[-1]
B52 = np.load(OUT / "band_from_authors.npz")
R, E = B52["R"], B52["E"]
out = {}

peaks = [i for i in range(1, len(E) - 1) if E[i] > E[i - 1] and E[i] >= E[i + 1]]
peaks = sorted(peaks, key=lambda i: -E[i])[:2]
saddles = []
for i in sorted(peaks):
    x, ok = refine_saddle(L, R[i], gtol=1e-10, max_iter=2000)
    c = classify(L, x, tol=1e-6)
    saddles.append(x)
    print("saddle from image", i, c.kind, L.E(x), ok)
out["saddle_energies_J"] = [float(L.E(x)) for x in saddles]


def descend(x0, T=3e4):
    sol = solve_ivp(lambda _, x: -L.grad(x), (0, T), x0, method="BDF", rtol=1e-10, atol=1e-12,
                    jac=lambda _, x: -L.hess(x))
    return sol.y.T


def fine(path, h=0.005):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    sa = np.r_[0, np.cumsum(seg)]
    ss = np.arange(0, sa[-1], h)
    return np.vstack([np.array([np.interp(ss, sa, path[:, j]) for j in range(16)]).T, path[-1]])


named = {"C1": C1, "A1": A1, "C2": C2}
branches = {}
for k, x in enumerate(saddles):
    w, V = np.linalg.eigh(L.hess(x))
    for sign in (+1, -1):
        p = descend(x + sign * 1e-4 * V[:, 0])
        end = min(named, key=lambda n: np.linalg.norm(p[-1] - named[n]))
        print("saddle", k, "sign", sign, "->", end, np.linalg.norm(p[-1] - named[end]))
        branches[(k, end)] = fine(np.vstack([x, p, named[end]]))
mep = np.vstack([branches[(0, "C1")][::-1], branches[(0, "A1")], branches[(1, "A1")][::-1], branches[(1, "C2")]])
Emep = np.array([L.E(x) for x in mep])
seg = np.linalg.norm(np.diff(mep, axis=0), axis=1)
out["mep_length_m"] = float(seg.sum())

into = branches[(0, "A1")]          # saddle 1 -> A1
back = branches[(1, "A1")]          # saddle 2 -> A1
out["saddle_distance_to_A1_m"] = [float(np.linalg.norm(x - A1)) for x in saddles]
angles = {}
for r in (0.1, 0.5, 1.0, 2.0):
    d = []
    for br in (into, back):
        dd = np.linalg.norm(br - A1, axis=1)
        if not (dd >= r).any():
            break
        j = int(np.max(np.where(dd >= r)[0]))
        d.append((br[j] - A1) / np.linalg.norm(br[j] - A1))
    if len(d) == 2:
        angles[f"at_{r}_m"] = float(np.degrees(np.arccos(np.clip(d[0] @ d[1], -1, 1))))
out["angle_between_the_two_branches_as_seen_from_A1_deg"] = angles
w, V = np.linalg.eigh(L.hess(A1))
v = V[:, 0]
out["A1_lowest_eigenvalues"] = [float(a) for a in w[:3]]
out["frame_direction_from_A1_cos_softest_mode"] = float(abs((uv - A1) @ v) / np.linalg.norm(uv - A1))

near = []
for i, u in enumerate(U):
    d = np.linalg.norm(mep - u, axis=1)
    j = int(np.argmin(d))
    near.append(dict(frame=i, dist_to_mep_m=float(d[j]), E_frame_J=float(L.E(u)), E_mep_nearest_J=float(Emep[j])))
out["authors_frames_distance_to_mep"] = near
out["authors_frames_max_dist_to_mep_m"] = max(q["dist_to_mep_m"] for q in near)
out["valley_frame_dist_to_mep_m"] = near[iv]["dist_to_mep_m"]

# converged bands with more and more images: does the dip go to zero?
table = []
for n in (22, 52, 102, 202):
    R0 = R if n == 52 else resample(U, n)
    cps = {400_000}
    Rn, h = neb_run(R0, 0.5, 1_500_000, ftol=1e-6, checkpoints=cps, label=f"N={n}")
    En = batch(Rn)[0]
    d = [i for i in range(2, n - 2) if En[i] < En[i - 1] and En[i] <= En[i + 1]]
    i = min(d, key=lambda i: En[i]) if d else None
    table.append(dict(images=n, spacing_m=float(np.linalg.norm(np.diff(Rn, axis=0), axis=1).mean()),
                      fmax=h[-1]["fmax"] if h else None, iterations=h[-1]["it"] if h else None,
                      dip_J=None if i is None else float(En[i]),
                      dip_dist_to_A1_m=None if i is None else float(np.linalg.norm(Rn[i] - A1)),
                      barrier_J=float(En.max() - En[0])))
    print(table[-1])
    np.save(OUT / f"band_N{n}.npy", Rn)
out["converged_band_vs_images"] = table
np.savez(OUT / "mep.npz", mep=mep, E=Emep)
json.dump(out, open(OUT / "mep.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "authors_frames_distance_to_mep"}, indent=1))
for q in near[20:50:2]:
    print(q)
