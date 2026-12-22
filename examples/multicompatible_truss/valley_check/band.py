"""Candidate (d): is the valley frame a point of an unconverged band?

1. Split the gradient at the authors' 52 frames into parts along and across their path.
2. Continue the authors' own band (and a fresh straight-line one) with the nudged
   elastic band of this repository (same tangent and forces, vectorised).
"""
import json
import time

from common import *

t, g = build("p3p6b")
L = t.landscape()
s = np.load(OUT / "states.npz")
A1, iv = s["A1"], int(s["iv"])
z = np.load(OUT / "authors_frames_global.npz")
free = t._free
nb = len(t.bars)
B = np.zeros((nb, 12))
B[np.arange(nb), t.bars[:, 0]] = -1
B[np.arange(nb), t.bars[:, 1]] = 1


def batch(R):
    n = len(R)
    X = np.broadcast_to(t.nodes, (n, 12, 2)).copy()
    X[:, free] = R.reshape(n, -1, 2)
    d = np.matmul(B, X)
    l = np.sqrt((d * d).sum(-1))
    dl = l - t.l0
    E = 0.5 * (t.k * dl * dl).sum(-1)
    f = (t.k * dl / l)[:, :, None] * d
    G = np.matmul(B.T, f)[:, free].reshape(n, -1)
    return E, G


def tangents(R, E):
    tp, tm = R[2:] - R[1:-1], R[1:-1] - R[:-2]
    Ep, E0, Em = E[2:], E[1:-1], E[:-2]
    dmax = np.maximum(np.abs(Ep - E0), np.abs(Em - E0))
    dmin = np.minimum(np.abs(Ep - E0), np.abs(Em - E0))
    up = (Ep > Em)[:, None]
    tau = np.where(up, tp * dmax[:, None] + tm * dmin[:, None], tp * dmin[:, None] + tm * dmax[:, None])
    tau = np.where(((Ep > E0) & (E0 > Em))[:, None], tp, tau)
    tau = np.where(((Ep < E0) & (E0 < Em))[:, None], tm, tau)
    tau = np.where((dmax == 0)[:, None], tp + tm, tau)
    return tau / np.linalg.norm(tau, axis=1)[:, None]


def forces(R, k, climb):
    E, G = batch(R)
    tau = tangents(R, E)
    g = G[1:-1]
    gt = (g * tau).sum(1)[:, None]
    seg = np.linalg.norm(np.diff(R, axis=0), axis=1)
    F = -(g - gt * tau) + k * (seg[1:] - seg[:-1])[:, None] * tau
    if climb is not None:
        F[climb - 1] = -g[climb - 1] + 2 * gt[climb - 1] * tau[climb - 1]
    return F, E


def dip(R, E):
    """Lowest interior local minimum of the band energy away from the two ends."""
    n = len(R)
    c = [i for i in range(3, n - 3) if E[i] < E[i - 1] and E[i] <= E[i + 1]]
    if not c:
        return None
    i = min(c, key=lambda i: E[i])
    return dict(image=i, E_J=float(E[i]), dist_to_A1_m=float(np.linalg.norm(R[i] - A1)))


def neb_run(R0, k, max_iter, ftol=1e-6, checkpoints=(), dt=0.05, dt_max=0.15, label=""):
    R = R0.copy()
    v = np.zeros_like(R[1:-1])
    alpha, npos, climb, hist = 0.1, 0, None, []
    t0 = time.time()
    for it in range(1, max_iter + 1):
        F, E = forces(R, k, climb)
        fmax = float(np.sqrt((F * F).sum(1)).max())
        if climb is None and fmax < 1e-3:
            climb = int(np.argmax(E[1:-1])) + 1
            v[:] = 0
            continue
        if it in checkpoints or (fmax < ftol and climb is not None):
            d = dip(R, E)
            to_A1 = np.linalg.norm(R - A1, axis=1)
            hist.append(dict(it=it, fmax=fmax, dip=d, barrier_J=float(E.max() - E[0]),
                             closest_image_to_A1_m=float(to_A1.min()),
                             path_length_m=float(np.linalg.norm(np.diff(R, axis=0), axis=1).sum())))
            print(label, hist[-1], f"{time.time() - t0:.0f}s", flush=True)
        if fmax < ftol and climb is not None:
            break
        P = np.sum(F * v)
        if P > 0:
            v = (1 - alpha) * v + alpha * np.linalg.norm(v) * F / max(np.linalg.norm(F), 1e-300)
            npos += 1
            if npos > 5:
                dt, alpha = min(dt * 1.1, dt_max), alpha * 0.99
        else:
            v[:] = 0
            dt, alpha, npos = dt * 0.5, 0.1, 0
        v += dt * F
        R[1:-1] += dt * v
    return R, hist


if __name__ == "__main__":
    out = {}
    Xa = z["1_2"]
    U = np.array([t.pack(f) for f in Xa])
    E, G = batch(U)
    assert np.allclose(E, [L.E(u) for u in U]) and np.allclose(G[10], L.grad(U[10]))
    tau = tangents(U, E)
    gt = (G[1:-1] * tau).sum(1)
    gperp = np.linalg.norm(G[1:-1] - gt[:, None] * tau, axis=1)
    gn = np.linalg.norm(G[1:-1], axis=1)
    out["authors_frames_split"] = dict(
        note="gradient norm, along-path part and across-path part (N) at the authors' frames 1..50",
        grad=gn.tolist(), along=np.abs(gt).tolist(), across=gperp.tolist(),
        at_valley=dict(frame=iv, grad=float(gn[iv - 1]), along=float(abs(gt[iv - 1])), across=float(gperp[iv - 1])),
        median_across_over_grad=float(np.median(gperp / gn)),
        across_range=[float(gperp.min()), float(gperp.max())])
    # plain (un-nudged) elastic band: grad E = k (R[i+1] - 2 R[i] + R[i-1]) ?
    lap = U[2:] - 2 * U[1:-1] + U[:-2]
    kfit = float((G[1:-1] * lap).sum() / (lap * lap).sum())
    res = np.linalg.norm(G[1:-1] - kfit * lap, axis=1)
    out["plain_elastic_band_test"] = dict(
        k_fit=kfit, rel_residual=float(np.linalg.norm(res) / np.linalg.norm(G[1:-1])),
        rel_residual_k05=float(np.linalg.norm(G[1:-1] - 0.5 * lap) / np.linalg.norm(G[1:-1])),
        at_valley=dict(grad=G[iv].tolist()[:0], residual=float(res[iv - 1]), grad_norm=float(gn[iv - 1])))
    seg = np.linalg.norm(np.diff(U, axis=0), axis=1)
    out["authors_spacing_m"] = dict(min=float(seg.min()), max=float(seg.max()), length=float(seg.sum()))
    print({k: v for k, v in out["authors_frames_split"]["at_valley"].items()},
          out["authors_frames_split"]["median_across_over_grad"], out["authors_frames_split"]["across_range"])
    print(out["plain_elastic_band_test"], out["authors_spacing_m"])

    cps = {1, 2000, 10000, 30000, 100000, 200000, 400000, 800000, 1500000}
    R1, h1 = neb_run(U, 0.5, 800_000, checkpoints=cps, label="from-authors")
    out["continued_from_authors_frames"] = h1
    np.savez(OUT / "band_from_authors.npz", R=R1, E=batch(R1)[0])
    json.dump(out, open(OUT / "band.json", "w"), indent=1)
