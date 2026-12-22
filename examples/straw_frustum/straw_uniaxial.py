"""A straw of six graded cells, pulled and pushed along its axis (Section 3.1 of the source).

The six elastic frusta differ only in Young's modulus, E_j = 0.92 [1 + 0.01 (j - 1)] GPa, so cell 1 is the
softest and cell 6 the stiffest; all share gamma = 0.398 (p. 6). With phi_j = 0 the unknowns are zeta_1 .. zeta_6
and the prescribed end displacement fixes their sum (Eq. 4a):

    X = l1 + l2 + sum_j (chi + zeta_j).

At each actuator position the cells are in equilibrium on that constraint: all carry the same force. The
straw follows a branch of such states while it is stable, that is while the Hessian of sum_j U_j(zeta_j) on the
constraint is positive definite. A cell may sit on its own unstable (spinodal) branch while the others hold it,
as long as the total compliance of the chain is negative (Puglisi and Truskinovsky 2000, cited on p. 5). The
branch ends where the compliance vanishes. That limit point is solved for (Newton: equal forces and a zero
smallest eigenvalue). There, with the actuator at rest, the straw steps off downhill along the soft direction
and slides to the minimum below: a snap.

The end of a branch is not left to a minimiser. Next to it the energy changes by less than its round-off, so
whether a line search leaves the old branch depends on the last bits of the arithmetic, which differ between
processors.

Protocol (p. 6): from (F, D, F, D, F, D), unfold cell 5 alone. Extend until cell 5 deploys, compress until the
initially folded softer cells are folded again, extend until the cells folded by mistake deploy again, and so
on. The script reverses the actuator right after the snap each leg is waiting for; the elastic branches are
reversible, so overshoot would not change the work.

Checks against the paper: the number of intermediate configurations (eight, p. 6 and p. 10) and the work done by
the actuator, W = integral of F_X dX = 217.81 mJ (p. 10, Fig. 4e). For the planar (three-axis) path of the same
reconfiguration the paper prints W = 20 mJ; the energy difference between the end states, which any quasi-static
actuation must at least supply, is computed here for comparison.

    python examples/straw_frustum/straw_uniaxial.py
"""
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import model as M  # noqa: E402

from reconfig.checks import compare  # noqa: E402

E_CELLS = 920.0 * (1.0 + 0.01 * np.arange(6))          # N/mm^2, p. 6
ZB, R = M.PAPER["zeta_bar"], M.PAPER["r"]
COEF = np.array([M.coefficients(E, M.PAPER["h"], M.PAPER["r"], M.PAPER["R"]) for E in E_CELLS])
ALPHA, BETA = COEF[:, 0], COEF[:, 1]
GAMMA = M.gamma_of(M.PAPER["E"], M.PAPER["h"], M.PAPER["r"], M.PAPER["R"], ZB)
Z_F = ZB                                                # folded = stress-free (zetabar < 0)
Z_D = ZB * (-1.0 - np.sqrt(1.0 - GAMMA)) / 2.0          # deployed = inverted state, on the axis


def energy(z):
    return float(np.sum(M.energy_dimensional(z, 0.0, ALPHA, BETA, ZB, R)))


def forces(z):
    return M.force_moment(z, 0.0, ALPHA, BETA, ZB, R)[0]


def stiffness(z):
    return 4 * ALPHA * (6 * z ** 2 - 2 * ZB ** 2) + 2 * BETA


def labels(z):
    """F or D for each cell: which side of the middle of its spinodal range (zeta = 0) it is on."""
    return "".join("D" if zj > 0 else "F" for zj in z)


_PLANE = np.linalg.qr(np.eye(6) - 1.0 / 6.0)[0][:, :5]   # orthonormal basis of the plane sum(dz) = 0


def relax(z0, S, tol=1e-12, max_iter=200):
    """Minimise the energy on sum(z) = S from z0 (projected, with a modified Newton step and Armijo search).

    Used to slide down from a limit point and to unload. Returns the state and whether the constrained Hessian
    is positive definite.
    """
    z = np.asarray(z0, float) + (S - np.sum(z0)) / z0.size
    Q = _PLANE
    for _ in range(max_iter):
        g = Q.T @ forces(z)
        if np.linalg.norm(g) <= tol * (1.0 + np.max(np.abs(forces(z)))):
            break
        w, V = np.linalg.eigh(Q.T @ np.diag(stiffness(z)) @ Q)
        p = -V @ ((V.T @ g) / np.maximum(np.abs(w), 1e-6 * np.max(np.abs(w))))
        dz, E0, t = Q @ p, energy(z), 1.0
        while energy(z + t * dz) > E0 + 1e-4 * t * (g @ p) and t > 1e-14:
            t *= 0.5
        if t <= 1e-14:                                     # no decrease left above round-off
            break
        z = z + t * dz
    w = np.linalg.eigvalsh(Q.T @ np.diag(stiffness(z)) @ Q)
    return z, bool(w[0] > 0)


def softest(z):
    """Smallest eigenvalue of the constrained Hessian and its direction in z (the components sum to zero)."""
    w, V = np.linalg.eigh(_PLANE.T @ np.diag(stiffness(z)) @ _PLANE)
    return float(w[0]), _PLANE @ V[:, 0]


def stiffness_slope(z):
    """dk_j / dzeta_j, the third derivative of the energy of cell j."""
    return 48 * ALPHA * z


def _newton(z0, last_equation, tol=1e-12, max_iter=30):
    """Newton on F_j(zeta_j) = F, one common force for the six cells, and one more equation.

    ``last_equation(z)`` returns its residual and gradient. Returns the state and whether it converged.
    """
    z = np.array(z0, float)
    F = float(np.mean(forces(z)))
    for _ in range(max_iter):
        value, gradient = last_equation(z)
        f = forces(z)
        res = np.append(f - F, value)
        if np.max(np.abs(res)) <= tol * (1.0 + np.max(np.abs(f))):
            return z, True
        J = np.zeros((7, 7))
        J[:6, :6] = np.diag(stiffness(z))
        J[:6, 6] = -1.0
        J[6, :6] = gradient
        step = np.linalg.solve(J, -res)
        z, F = z + step[:6], F + step[6]
    return z, False


def equilibrium(z0, S):
    """The equilibrium with sum(z) = S next to z0, stable or not."""
    return _newton(z0, lambda z: (np.sum(z) - S, np.ones(6)))


def limit_point(z0):
    """The end of the stable branch through z0: the equilibrium where the constrained Hessian is singular."""
    def singular(z):
        value, v = softest(z)
        return value, stiffness_slope(z) * v ** 2
    return _newton(z0, singular)


def slide(z, S, kick=1e-3):
    """Leave the limit point z downhill and minimise the energy at the same actuator position S.

    At a limit point the energy along the soft direction v has no first or second order term. It starts as
    c t^3 / 6, with c the sum of the third derivatives of the U_j times v_j^3, so only the side t c < 0 goes down.
    """
    _, v = softest(z)
    c = float(np.sum(stiffness_slope(z) * v ** 3))
    return relax(z - kick * np.sign(c) * v, S)


def leg(z, S, direction, wait_cell, wait_state, dS, log):
    """Move the actuator until cell ``wait_cell`` has snapped to ``wait_state``; record snaps and work."""
    while True:
        S_new = S + direction * dS
        z_new, found = equilibrium(z, S_new)
        if found and softest(z_new)[0] > 0 and labels(z_new) == labels(z):
            log["work"] += 0.5 * (np.mean(forces(z)) + np.mean(forces(z_new))) * (S_new - S)
            log["path"].append((S_new, float(np.mean(forces(z_new)))))
            z, S = z_new, S_new
            continue
        # the stable branch ends about here: solve for its end
        z_end, found = limit_point(z)
        S_end = float(np.sum(z_end))
        # it must lie ahead, within this step (round-off may put it on either side of S_new)
        if not (found and labels(z_end) == labels(z) and -1e-8 < direction * (S_end - S) < 2 * dS):
            raise RuntimeError(f"no limit point between sum(zeta) = {S} and {S_new}: converged {found} at {S_end}")
        log["work"] += 0.5 * (np.mean(forces(z)) + np.mean(forces(z_end))) * (S_end - S)
        z_after, ok = slide(z_end, S_end)                  # the snap: the actuator does not move
        changed = [j for j in range(6) if labels(z_end)[j] != labels(z_after)[j]]
        log["snaps"].append(dict(X=S_end, before=labels(z_end), after=labels(z_after), cells=changed,
                                 force_before=float(np.mean(forces(z_end))),
                                 force_after=float(np.mean(forces(z_after))),
                                 energy_drop=energy(z_end) - energy(z_after), stable_after=ok,
                                 softest_before=softest(z_end)[0]))
        log["configurations"].append(labels(z_after))
        z, S = z_after, S_end
        if labels(z)[wait_cell] == wait_state:
            return z, S


def run(dS=0.05, start=None):
    """The whole protocol with actuator steps dS (mm), from the six zeta in ``start``, by default (F,D,F,D,F,D)."""
    z = np.array([Z_F, Z_D, Z_F, Z_D, Z_F, Z_D] if start is None else start, float)
    S0 = float(np.sum(z))
    log = dict(work=0.0, snaps=[], configurations=[labels(z)], path=[(S0, 0.0)])
    E0 = energy(z)
    # the protocol of p. 6, legs as (direction, cell that must snap, to which state); cells counted from 0
    for direction, cell, state in [(+1, 4, "D"), (-1, 2, "F"), (+1, 1, "D"), (-1, 0, "F")]:
        z, S = leg(z, float(np.sum(z)), direction, cell, state, dS, log)
    # return the actuator to the force-free position of the target configuration (reversible, no snap)
    target = np.array([Z_F if c == "F" else Z_D for c in labels(z)])
    S_end = float(np.sum(target))
    n = max(2, int(abs(S_end - np.sum(z)) / dS))
    S = float(np.sum(z))
    for S_new in np.linspace(S, S_end, n + 1)[1:]:
        z_new, _ = relax(z, S_new)
        if labels(z_new) != labels(z):
            raise RuntimeError("an unexpected snap while unloading")
        log["work"] += 0.5 * (np.mean(forces(z)) + np.mean(forces(z_new))) * (S_new - S)
        z, S = z_new, S_new
    r = dict(snaps=log["snaps"], configurations=log["configurations"], work=log["work"],
             energy_initial=E0, energy_final=energy(z), final=labels(z), dS=dS, S0=S0)
    r["dissipated"] = sum(s["energy_drop"] for s in log["snaps"])
    r["energy_balance_error"] = r["work"] - (r["energy_final"] - r["energy_initial"] + r["dissipated"])
    r["intermediate"] = r["configurations"][1:-1]
    # the planar path of the same reconfiguration: the end states differ only in cell 5
    r["energy_difference_cell5"] = r["energy_final"] - r["energy_initial"]
    # an estimate from the landscape of cell 5 alone (Table 1: F -> bent left -> D): climb quasi-statically over
    # the S-B saddle and the I-B saddle, and let each descent be a snap that releases everything above the next
    # state. Work = E(S-B) - E(bent) + E(I-B), with energies above the folded state.
    pts = M.stationary_points(GAMMA)
    scale = ALPHA[4] * ZB ** 4
    U = {k: M.energy(x, GAMMA) * scale for k, x in pts.items()}
    r["planar_estimate"] = dict(saddle_SB=U["saddle S-B-"], bent=U["bent-"], saddle_IB=U["saddle I-B-"],
                                deployed=U["inverted"],
                                work=U["saddle S-B-"] - U["bent-"] + U["saddle I-B-"])
    return r


def check(r):
    exp = tomllib.loads((HERE / "expected.toml").read_text())["straw_uniaxial"]
    out = [("final configuration is the target (F, D, F, D, D, D)", r["final"] == "FDFDDD", r["final"]),
           ("each snap flips one cell and ends in a stable state",
            all(len(s["cells"]) == 1 and s["stable_after"] for s in r["snaps"]), f"{len(r['snaps'])} snaps"),
           ("work against the energy change plus the energy released in the snaps",
            abs(r["energy_balance_error"]) < 1e-3 * r["work"],
            f"difference {r['energy_balance_error']:.2e} mJ (limit 1e-3 of the work, {1e-3 * r['work']:.3f} mJ)"),
           ("intermediate configurations as in the paper",
            len(r["intermediate"]) == exp["intermediate"],
            f"{len(r['intermediate'])}: {' '.join(r['intermediate'])} vs {exp['intermediate']} ({exp['where_intermediate']})"),
           compare("work of the uniaxial actuation against the paper", r["work"], exp["work_mJ"], exp["tol_work_mJ"],
                   exp["basis"], exp["where_work"], unit="mJ"),
           ("printed work of the planar path against the energy difference of the end states (a lower bound)",
            exp["work_planar_mJ"] >= r["energy_difference_cell5"],
            f"printed {exp['work_planar_mJ']} mJ vs energy difference {r['energy_difference_cell5']:.2f} mJ: "
            f"{exp['work_planar_mJ'] - r['energy_difference_cell5']:.2f} mJ above it (an inequality, no tolerance)")]
    return out


if __name__ == "__main__":
    r = run()
    for s in r["snaps"]:
        print(f"  X - X0 = {s['X'] - r['S0']:+8.3f} mm: {s['before']} -> {s['after']} "
              f"(cell {s['cells'][0] + 1}), force {s['force_before']:+.2f} -> {s['force_after']:+.2f} N, "
              f"energy released {s['energy_drop']:.2f} mJ")
    print(f"work {r['work']:.2f} mJ = energy change {r['energy_final'] - r['energy_initial']:.2f} mJ "
          f"+ released in snaps {r['dissipated']:.2f} mJ")
    pe = r["planar_estimate"]
    print(f"planar path of the paper (Example I), estimated from the landscape of cell 5 alone: climb to the S-B "
          f"saddle ({pe['saddle_SB']:.2f} mJ), snap to bent ({pe['bent']:.2f}), climb to the I-B saddle "
          f"({pe['saddle_IB']:.2f}), snap to deployed ({pe['deployed']:.2f}): work {pe['work']:.2f} mJ; "
          f"the paper prints 20 mJ (an estimate under these assumptions, not a check)")
    results = check(r)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)
