from common import *

t, g = build("p3p6b")
L = t.landscape()
out = {}

from_fig = SOURCE.is_dir()                     # otherwise the stored coordinates are checked
stored = None if from_fig else np.load(OUT / "authors_frames_global.npz")
X = {}
for name in ("1-2", "2-3"):
    if from_fig:
        F, err = to_global(authors_frames(name), t)
    else:
        F, err = stored[name.replace("-", "_")], "(stored coordinates)"
    X[name] = F
    print(name, "frames", F.shape, "ground fit", err,
          "ends vs cfg", [float(np.abs(F[0] - np.array(g[f"nodes_cfg{1 if name=='1-2' else 2}"])).max()),
                          float(np.abs(F[-1] - np.array(g[f"nodes_cfg{2 if name=='1-2' else 3}"])).max())])

for i, c in enumerate(["nodes_cfg1", "nodes_cfg2", "nodes_cfg3"]):
    x = t.pack(g[c])
    print("cfg", i + 1, "E", L.E(x), "|g|", np.linalg.norm(L.grad(x)))

for name in ("1-2", "2-3"):
    E = np.array([L.E(t.pack(f)) for f in X[name]])
    P = published(name)
    print(name, len(E), len(P))
    print(" model E", np.array2string(E, precision=6, max_line_width=150))
    print(" publ  E", np.array2string(P, precision=6, max_line_width=150))
    for off in range(0, len(E) - len(P) + 1):
        d = E[off:off + len(P)] - P
        print(" offset", off, "max|diff|", np.abs(d).max(), "rms", np.sqrt((d**2).mean()))
    gn = np.array([np.linalg.norm(L.grad(t.pack(f))) for f in X[name]])
    print(" |g|", np.array2string(gn, precision=4, max_line_width=150))
if from_fig:
    np.savez(OUT / "authors_frames_global.npz", **{k.replace("-", "_"): v for k, v in X.items()})
