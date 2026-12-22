"""Is there any stationary point or sampled minimum near the paper's valley frame?"""
import json

from common import *

t, g = build("p3p6b")
L = t.landscape()
s = np.load(OUT / "states.npz")
uv, A1, iv = s["frame"], s["A1"], int(s["iv"])
M = np.load(EX / "results/minima.npz")["3P6B"]
out = {}

E = np.array([L.E(x) for x in M])
d = np.linalg.norm(M - uv, axis=1)
order = np.argsort(d)[:6]
out["nearest_sampled_minima"] = [dict(row=int(i), E_J=float(E[i]), dist_m=float(d[i])) for i in order]
out["strained_sampled_minima"] = [dict(row=int(i), E_J=float(E[i]), dist_m=float(d[i])) for i in range(len(M)) if E[i] > 1e-4]

# random starts in a ball around the frame: which minima does the neighbourhood drain into?
rng = np.random.default_rng(3)
basins = []
for radius in (0.05, 0.15, 0.3, 0.6):
    found = {}
    for k in range(150):
        v = rng.standard_normal(16)
        x0 = uv + radius * v / np.linalg.norm(v)
        x = relax(L.E, L.grad, x0, gtol=1e-9, restarts=3, maxiter=6000)
        ev = np.linalg.eigvalsh(L.hess(x))[0]
        key = (round(float(L.E(x)), 6), round(float(np.linalg.norm(x - uv)), 2))
        ok = np.linalg.norm(L.grad(x)) < 1e-6 and ev > -1e-6
        key = key if ok else ("unconverged",)
        found[key] = found.get(key, 0) + 1
    basins.append(dict(radius_m=radius, ends=[dict(E_J=k[0], dist_from_frame_m=k[1] if len(k) > 1 else None, n=n)
                                             for k, n in sorted(found.items(), key=lambda kv: -kv[1])]))
out["starts_around_frame"] = basins

# Newton (minimise |grad|) from the frame: nearest stationary point of any index
x = uv.copy()
trace = []
for it in range(400):
    gr = L.grad(x)
    H = L.hess(x)
    if np.linalg.norm(gr) < 1e-11:
        break
    w, V = np.linalg.eigh(H)
    step = -V @ ((V.T @ gr) * w / (w ** 2 + 1e-8))
    a = 1.0
    n = np.linalg.norm(step)
    if n > 0.05:
        step *= 0.05 / n
    while a > 1e-6 and np.linalg.norm(L.grad(x + a * step)) >= np.linalg.norm(gr):
        a *= 0.5
    if a <= 1e-6:
        break
    x = x + a * step
w = np.linalg.eigvalsh(L.hess(x))
out["newton_from_frame"] = dict(E_J=float(L.E(x)), grad_norm=float(np.linalg.norm(L.grad(x))),
                                dist_from_frame_m=float(np.linalg.norm(x - uv)),
                                n_negative=int((w < -1e-7).sum()), lowest=[float(v) for v in w[:3]])
w = np.linalg.eigvalsh(L.hess(uv))
out["hessian_at_frame_lowest"] = [float(v) for v in w[:4]]
json.dump(out, open(OUT / "nearby.json", "w"), indent=1)
print(json.dumps(out, indent=1))
