"""Step 0 control and step 1 (how the two shapes differ)."""
import json

from common import *
import run as R  # the example's own driver (import only; main is not executed)

t, g = build("p3p6b")
L = t.landscape()
z = np.load(OUT / "authors_frames_global.npz")
X12 = z["1_2"]
out = {"control": {}}

states = R.prescribed_states(t, g)
out["control"]["E_prescribed_J"] = [s["E"] for s in states]
dips = None
for i, j, name in [(0, 1, "1-2"), (1, 2, "2-3")]:
    r = R.find_path(t, states[i]["x"], states[j]["x"], R.BAND_SPRING["3P6B"])
    out["control"][f"barrier_{name}_J"] = float(r.energies.max() - r.energies[0])
    out["control"][f"band_{name}"] = dict(converged=bool(r.converged), iterations=int(r.iterations),
                                          max_force=float(r.max_force))
    m = R.path_minima(t, r)
    out["control"][f"dips_{name}"] = [dict(image=q["image"], band_E=q["band_energy"], E=q["E"]) for q in m]
    if name == "1-2":
        dips, band = m, r
A1 = dips[0]["x"]
i_img = dips[0]["image"]

# the paper's valley frame: published index of the interior minimum of Fig. 4c
P = published("1-2")
iv = int(min((k for k in range(1, len(P) - 1) if P[k] < P[k - 1] and P[k] < P[k + 1]), key=lambda k: P[k]))
out["control"]["published_valley"] = dict(point_index0=iv, E_J=float(P[iv]))
# records' frame: same index in the 52 figure frames
fr = {}
for k in (iv - 1, iv):
    u = t.pack(X12[k])
    xr = relax(L.E, L.grad, u, gtol=1e-11)
    w = np.linalg.eigvalsh(L.hess(xr))
    fr[str(k)] = dict(E_J=L.E(u), grad_norm=float(np.linalg.norm(L.grad(u))),
                      relaxed_E_J=L.E(xr), relaxed_grad_norm=float(np.linalg.norm(L.grad(xr))),
                      relaxed_lowest_eig=float(w[0]),
                      dist_to_relaxed_m=float(np.linalg.norm(xr - u)),
                      rms_joint_disp_m=float(np.linalg.norm(xr - u) / np.sqrt(8)),
                      max_joint_disp_m=float(np.linalg.norm((xr - u).reshape(-1, 2), axis=1).max()),
                      relaxed_to_A1_m=float(np.linalg.norm(xr - A1)),
                      frame_to_A1_m=float(np.linalg.norm(u - A1)))
out["control"]["frames"] = fr
out["control"]["norm"] = "Euclidean norm of the 16 free joint coordinates (joints 4-11, x and y), metres"

uv = t.pack(X12[iv])
l0 = np.array([b["l0"] for b in g["bars"]])
refs = g["reference"]
how = {}
states_x = {"paper_valley_frame": uv, "relaxed_A1": A1, "C1": states[0]["x"], "C2": states[1]["x"]}
for label, u in states_x.items():
    X = t.unpack(u)
    elong = t.lengths(X)[:6] - l0
    how[label] = dict(
        poses={p: dict(zip(("x_m", "y_m", "angle_deg"), pose(t, u, PLATES[p], refs[p]))) for p in ("B", "C")},
        bar_elongation_m=[float(v) for v in elong],
        bar_energy_mJ=[float(0.5 * 0.1 * v * v * 1e3) for v in elong],
        E_J=L.E(u))
for p in ("B", "C"):
    a = X12[iv][PLATES[p]]
    b = t.unpack(A1)[PLATES[p]]
    d = np.linalg.norm(b - a, axis=1)
    pa, pb = how["paper_valley_frame"]["poses"][p], how["relaxed_A1"]["poses"][p]
    how[f"plate_{p}_change"] = dict(
        dP_m=float(np.hypot(pb["x_m"] - pa["x_m"], pb["y_m"] - pa["y_m"])),
        dx_m=pb["x_m"] - pa["x_m"], dy_m=pb["y_m"] - pa["y_m"],
        dangle_deg=pb["angle_deg"] - pa["angle_deg"],
        centroid_shift_m=float(np.linalg.norm(b.mean(0) - a.mean(0))),
        joint_shift_m=[float(v) for v in d], coord_norm_m=float(np.linalg.norm(b - a)))
out["how"] = how
out["bars"] = ["%s%d-%s%d" % ("ABC"[i // 4], i % 4 + 1, "ABC"[j // 4], j % 4 + 1)
               for i, j in (b["nodes"] for b in g["bars"])]
json.dump(out, open(OUT / "control_how.json", "w"), indent=1)
np.savez(OUT / "states.npz", A1=A1, frame=uv, band=band.images, band_E=band.energies, iv=iv)
print(json.dumps(out, indent=1))
