"""Minimum energy path at fixed volume, sphere to one dimple, by a string relaxed inside the constraint V = const.

The simplified string method (E, Ren and Vanden-Eijnden, J. Chem. Phys. 126, 164103, 2007,
doi:10.1063/1.2720838): the images move with the full force, then are respaced at equal arc length. Here:

- the force is the gradient of E projected on the tangent space of the constraint, b . dq = 0 (b = grad V), in
  the metric of a fixed preconditioner P: d = -P^-1 (g - mu b), mu = (b . P^-1 g) / (b . P^-1 b), so b . d = 0;
- P is the Hessian of the unloaded shell at rest (--precond rest, the default and the stored results; sparse) or
  of E - p V at the sphere at this volume (--precond sphere);
  with it the stiff stretching modes do not limit the step;
- after each step and after each respacing every interior image is put back on V(q) = V by Newton steps along
  P^-1 b (the constraint is kept to 1e-12 relative);
- arc length and respacing use the P-norm |dq|_P = sqrt(dq . P dq), so the path found is the minimum energy path
  in that metric; its stationary points (the end minima and the saddle) do not depend on the metric;
- the end images are the two minima at this volume and are held.

The string stops when no image moves by more than 1e-7 (P-norm), the climbing image (Henkelman, Uberuaga and
Jonsson, J. Chem. Phys. 113, 9901, 2000) at 1e-8. Printed for each path: the barrier from the string, from the
climbing image and from the transition state of continuation (run.py); the energy gradients, volume gradients and
Hessians of the string and of the climbing image, counted separately (capsule.Counted); the largest force
perpendicular to the path divided by the largest force (P-norm, central-chord tangent projected on the
constraint), which measures how far the path is from a minimum energy path; whether the climbing image reached its
stopping target within its step budget; self-contact of every image.

    python studies/string_path.py --dt 0.05 --steps 4000          # E_B~ = 0.001, at V_c and closer to V_cb (stored)
    python studies/string_path.py --dt 0.05 --steps 6000 --images 49 --volumes Vc         # refinement (stored, _M49)
    python studies/string_path.py --EB 0.01 --dt 0.01 --steps 8000 --climb-steps 30000    # (stored)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402


class ConstrainedString:
    def __init__(self, s, V, P):
        self.s, self.V = s, V
        self.lu = splu(P.tocsc())
        self.P = P
        self.n_grad = 0

    def norm(self, d):
        return float(np.sqrt(d @ (self.P @ d)))

    def restore(self, q):
        for _ in range(30):
            dV = self.V - float(self.s.volume(q))
            if abs(dV) < 1e-12 * self.V:
                return q
            b = np.asarray(self.s.grad_volume(q))
            w = self.lu.solve(b)
            q = q + dV * w / (b @ w)
        return q

    def force(self, q):
        g = np.asarray(self.s.grad_energy(q))
        b = np.asarray(self.s.grad_volume(q))
        self.n_grad += 1
        Pg, Pb = self.lu.solve(g), self.lu.solve(b)
        mu = (b @ Pg) / (b @ Pb)
        return -(Pg - mu * Pb), float(g @ b / (b @ b))

    def respace(self, Q):
        L = np.concatenate([[0.0], np.cumsum([self.norm(Q[i + 1] - Q[i]) for i in range(len(Q) - 1)])])
        t = np.linspace(0, L[-1], len(Q))
        R = np.empty_like(Q)
        R[0], R[-1] = Q[0], Q[-1]
        for k in range(1, len(Q) - 1):
            j = min(np.searchsorted(L, t[k]) - 1, len(Q) - 2)
            a = (t[k] - L[j]) / (L[j + 1] - L[j])
            R[k] = self.restore((1 - a) * Q[j] + a * Q[j + 1])
        return R, L

    def respace_parts(self, Q, kc):
        """Respace [0, kc] and [kc, end] separately, the climbing image kc held."""
        A, La = self.respace(Q[: kc + 1])
        B, Lb = self.respace(Q[kc:])
        return np.concatenate([A, B[1:]]), np.concatenate([La, La[-1] + Lb[1:]])

    def perp_residual(self, Q):
        """Largest force perpendicular to the path, over the interior images, divided by the largest force (both in the
        P-norm). The tangent at an image is the central chord, projected into the tangent space of the volume
        constraint at that image."""
        Fs, Fp = [], []
        for k in range(1, len(Q) - 1):
            F, _ = self.force(Q[k])
            b = np.asarray(self.s.grad_volume(Q[k]))
            Pb = self.lu.solve(b)
            t = Q[k + 1] - Q[k - 1]
            t = t - (b @ t) / (b @ Pb) * Pb
            t /= self.norm(t)
            Fs.append(self.norm(F))
            Fp.append(self.norm(F - (F @ (self.P @ t)) * t))
        return float(max(Fp) / max(Fs)), float(max(Fp))

    def climb(self, Q, dt=0.05, steps=3000, tol=1e-8, every=50, log=None):
        """Climbing image (Henkelman, Uberuaga and Jonsson, J. Chem. Phys. 113, 9901, 2000, doi:10.1063/1.1329672)
        on the string: the highest interior image moves with the force reversed along the path tangent (P-norm),
        the other images as before; the two parts of the string are respaced separately."""
        E = np.array([float(self.s.energy(q)) for q in Q])
        kc = int(np.argmax(E[1:-1])) + 1
        hist = []
        for it in range(steps):
            F = np.zeros_like(Q)
            for k in range(1, len(Q) - 1):
                F[k], _ = self.force(Q[k])
            tng = Q[kc + 1] - Q[kc - 1]
            tng /= self.norm(tng)
            F[kc] = F[kc] - 2.0 * (F[kc] @ (self.P @ tng)) * tng
            Qn = Q.copy()
            for k in range(1, len(Q) - 1):
                Qn[k] = self.restore(Q[k] + dt * F[k])
            Qn, L = self.respace_parts(Qn, kc)
            move = max(self.norm(Qn[k] - Q[k]) for k in range(1, len(Q) - 1))
            Q = Qn
            if it % every == 0 or move < tol:
                Ek = float(self.s.energy(Q[kc]))
                hist.append(dict(it=it, E_climb=Ek, move=move, n_grad=self.n_grad))
                if log:
                    log(f"  climb {it:5d} E_climb {Ek:.12f} move {move:.2e} grads {self.n_grad}")
            if move < tol:
                break
        self.climb_converged = bool(move < tol)
        self.climb_last_move = float(move)
        E = np.array([float(self.s.energy(q)) for q in Q])
        return Q, E, L, kc, hist

    def relax(self, Q, dt=0.3, steps=3000, tol=1e-7, every=50, log=None):
        Q = np.array([self.restore(q) for q in Q])
        hist = []
        for it in range(steps):
            F = np.zeros_like(Q)
            for k in range(1, len(Q) - 1):
                F[k], _ = self.force(Q[k])
            Qn = Q.copy()
            for k in range(1, len(Q) - 1):
                Qn[k] = self.restore(Q[k] + dt * F[k])
            Qn, L = self.respace(Qn)
            # perpendicular part of the force (to the path tangent, P-metric), largest over the images
            perp = 0.0
            for k in range(1, len(Q) - 1):
                tng = Qn[k + 1] - Qn[k - 1]
                tng /= self.norm(tng)
                f = F[k] - (F[k] @ (self.P @ tng)) * tng
                perp = max(perp, self.norm(f))
            move = max(self.norm(Qn[k] - Q[k]) for k in range(1, len(Q) - 1))
            Q = Qn
            if it % every == 0 or move < tol:
                E = np.array([float(self.s.energy(q)) for q in Q])
                hist.append(dict(it=it, E_max=float(E.max()), perp=perp, move=move, n_grad=self.n_grad))
                if log:
                    log(f"  it {it:5d} E_max {E.max():.10f} perp {perp:.2e} move {move:.2e} grads {self.n_grad}")
            if move < tol:
                break
        E = np.array([float(self.s.energy(q)) for q in Q])
        return Q, E, L, hist


def path_at_volume(EB, N, v, n_images=25, init="straight", steps=3000, dt=0.3, precond="rest", log=print,
                   climb_steps=None):
    import run as R
    from reconfig.models.axisym_shell import AxisymShell
    from landscape import fixed_volume_triplet
    from capsule import describe
    c, st = R.case(EB, N, search=False, saddles=False, verbose=False)
    s = st["s"]
    br2 = st["b2"]
    k_turn = c["branches"]["b2"]["k_turn"]
    vv = c["V_c"] if v == "Vc" else v
    sph, ts, dim = fixed_volume_triplet(s, br2, k_turn, vv * s.V0)
    # preconditioner: the Hessian of the unloaded shell at rest ("rest", positive definite) or of E - p V at the
    # sphere at this volume ("sphere"; its softest eigenvalue is small near V_cb)
    P = s.hessian(np.zeros(s.n_free), 0.0) if precond == "rest" else s.hessian(sph["q"], sph["p"])
    from capsule import Counted
    sc = Counted(s)
    cs = ConstrainedString(sc, vv * s.V0, P)
    if init == "straight":
        Q = np.array([(1 - a) * sph["q"] + a * dim["q"] for a in np.linspace(0, 1, n_images)])
    else:
        h = n_images // 2
        Q = np.array([(1 - a) * sph["q"] + a * ts["q"] for a in np.linspace(0, 1, h + 1)][:-1]
                     + [(1 - a) * ts["q"] + a * dim["q"] for a in np.linspace(0, 1, n_images - h)])
    t0 = time.time()
    Q, E, L, hist = cs.relax(Q, dt=dt, steps=steps, log=log)
    n_grad_string = cs.n_grad
    counts_string = dict(sc.counts)
    sc.reset()
    E_string = E.copy()
    L_string = L.copy()
    Qc, Ec, Lc, kc, hist_c = cs.climb(Q.copy(), dt=dt, steps=climb_steps or steps, log=log)
    counts_climb = dict(sc.counts)
    perp_string = cs.perp_residual(Q)
    perp_climb = cs.perp_residual(Qc)
    from capsule import self_intersects
    contact = [bool(self_intersects(s, q)) for q in Q] + [bool(self_intersects(s, q)) for q in Qc]
    climb = dict(E_climb=float(Ec[kc]), barrier_climb=float(Ec[kc] - sph["E"]), k=kc,
                 n_grad=cs.n_grad - n_grad_string, iterations=hist_c[-1]["it"] if hist_c else 0,
                 ts_distance=cs.norm(Qc[kc] - ts["q"]), E_images=Ec.tolist(), arc=Lc.tolist(), counts=counts_climb,
                 converged=cs.climb_converged, last_move=cs.climb_last_move, perp_fraction=perp_climb[0],
                 steps_allowed=climb_steps or steps)
    sp = CubicSpline(L, E)
    tt = np.linspace(0, L[-1], 4001)
    k = int(np.argmax(sp(tt)))
    out = dict(EB=EB, N=N, v=vv, init=init, n_images=n_images, dt=dt, precond=precond, E_sphere=sph["E"], E_ts=ts["E"],
               E_dimple=dim["E"], E_images=E.tolist(), arc=L.tolist(), E_max_spline=float(sp(tt[k])),
               E_max_image=float(E.max()), barrier_string=float(sp(tt[k]) - sph["E"]),
               barrier_ts=float(ts["E"] - sph["E"]), n_grad=n_grad_string, iterations=hist[-1]["it"] if hist else 0,
               climb=climb, images_tested=len(contact), images_with_contact=int(sum(contact)),
               counts=counts_string, perp_fraction=perp_string[0], perp_max=perp_string[1],
               hist=hist, seconds=time.time() - t0, labels=[describe(s, q) for q in Q],
               shapes=[np.concatenate(s.shape(q)).tolist() for q in Q[:: max(1, n_images // 8)]])
    # distance of the highest image from the transition state, in the P-norm, against the image spacing
    kmax = int(np.argmax(E))
    out["ts_distance_over_spacing"] = cs.norm(Q[kmax] - ts["q"]) / (L[-1] / (n_images - 1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--EB", type=float, default=1e-3)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--images", type=int, default=25)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--dt", type=float, default=0.3)
    ap.add_argument("--init", default="straight", choices=["straight", "through_ts"])
    ap.add_argument("--volumes", default="Vc,near")
    ap.add_argument("--precond", default="rest", choices=["rest", "sphere"])
    ap.add_argument("--climb-steps", type=int, default=None, help="step budget of the climbing image (default --steps)")
    a = ap.parse_args()
    res = {}
    for v in a.volumes.split(","):
        if v == "near":
            import run as R
            c, _ = R.case(a.EB, a.N, search=False, saddles=False, verbose=False)
            vb, vc = c["branches"]["b2"]["sphere_end"]["v"], c["V_c"]
            v = vb + 0.3 * (vc - vb)
        print(f"E_B~ = {a.EB}, v = {v}")
        out = path_at_volume(a.EB, a.N, v if v == "Vc" else float(v), n_images=a.images, init=a.init, steps=a.steps,
                             dt=a.dt, precond=a.precond, climb_steps=a.climb_steps)
        print(f"  barrier from the string {out['barrier_string']:.6e}, from the transition state {out['barrier_ts']:.6e}; "
              f"{out['iterations']} iterations, {out['n_grad']} gradient evaluations; climbing image "
              f"{out['climb']['barrier_climb']:.6e} after {out['climb']['iterations']} more iterations "
              f"({out['climb']['n_grad']} gradient evaluations), distance to the transition state "
              f"{out['climb']['ts_distance']:.2e} (P-norm); self-contact in {out['images_with_contact']} of "
              f"{out['images_tested']} images; {out['seconds']:.0f} s")
        cs_, cc_ = out["counts"], out["climb"]["counts"]
        print(f"  string: {cs_['grad_energy']} energy gradients, {cs_['grad_volume']} volume gradients, {cs_['hessian']} "
              f"Hessians; perpendicular force {100 * out['perp_fraction']:.2f} % of the largest force (P-norm)")
        print(f"  climbing image: {cc_['grad_energy']} energy gradients, {cc_['grad_volume']} volume gradients, "
              f"{cc_['hessian']} Hessians; reached its stopping target (move < 1e-8): {out['climb']['converged']} "
              f"(last move {out['climb']['last_move']:.2e}, budget {out['climb']['steps_allowed']} steps); "
              f"perpendicular force {100 * out['climb']['perp_fraction']:.2f} %")
        res[f"{out['v']:.6f}"] = out
    (HERE / "results").mkdir(exist_ok=True)
    tag = "" if a.images == 25 else f"_M{a.images}"
    (HERE / "results" / f"string_EB{a.EB:g}_N{a.N}_{a.init}_{a.precond}{tag}.json").write_text(json.dumps(res))
