"""Verify optional T6 elements on the existing beam benchmark and lattice."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import jax.numpy as jnp
from scipy.sparse.linalg import splu

from reconfig import jax as rj
from reconfig.models.holey_lattice import HoleyLattice
from reconfig.models.plane_strain import plane_strain_modulus
from reconfig.models.quadratic_plane_strain import quadratic_mesh, reference_quadrature_jacobians, strain_energy
from verification.plane_strain.check_bending import (B, EP, G, I, KAPPA, L, T, _cantilever,
                                                       MU, LAM, deflection)

HERE = Path(__file__).resolve().parent


class QuadraticBeam(_cantilever):
    def __init__(self, nx, ny):
        super().__init__(nx, ny, "alternate")
        self.mesh = quadratic_mesh(self.mesh)
        self.left = np.flatnonzero(np.abs(self.mesh.X0[:, 0] + L / 2) < 1e-9 * L)
        self.right = np.flatnonzero(np.abs(self.mesh.X0[:, 0] - L / 2) < 1e-9 * L)
        free = np.ones(self.mesh.X0.shape, bool)
        free[self.left] = False
        self.free = free
        self.free_idx = np.flatnonzero(free.ravel())
        self.fixed_idx = np.flatnonzero(~free.ravel())
        self.n_free = len(self.free_idx)
        self.full_energy = strain_energy(self.mesh, MU, LAM)
        fi, ci = jnp.asarray(self.free_idx), jnp.asarray(self.fixed_idx)
        X0 = jnp.asarray(self.mesh.X0.ravel())
        self.energy = lambda x, xc: self.full_energy(X0.at[fi].set(x).at[ci].set(xc).reshape(-1, 2))

    def hessian_plan(self):
        dof_id = -np.ones(2 * self.mesh.n_nodes, int)
        dof_id[self.free_idx] = np.arange(self.n_free)
        triangles = self.mesh.triangles
        lists = np.stack([dof_id[2 * triangles + c] for c in (0, 1)], axis=2).reshape(len(triangles), -1)
        return rj.plan_sparse_hessian([lists], self.n_free, dof=1)


def quadratic_body_force(beam, b):
    f = np.zeros((beam.mesh.n_nodes, 2))
    np.add.at(f[:, 1], beam.mesh.triangles[:, 3:].ravel(),
              np.repeat(b * beam.mesh.area / 3, 3))
    return f


def beam_case(nx, ny):
    t0 = time.time()
    beam = QuadraticBeam(nx, ny)
    x0, xc = beam.loading(0.0)
    H = rj.sparse_hessian(beam.energy, jnp.asarray(x0), beam.hessian_plan(), args=(jnp.asarray(xc),))
    f = beam.x_of(quadratic_body_force(beam, B))
    assert np.isclose(f.sum(), B * L * T, rtol=1e-12)
    u = splu(H.tocsc()).solve(f)
    U = beam.X_of(x0 + u, xc) - beam.mesh.X0
    n = beam.node_at(L / 2, 0)
    w_b = B * T * L ** 4 / (8 * EP * I)
    w_s = B * T * L ** 2 / (2 * KAPPA * G * T)
    w = float(U[n, 1])
    return dict(element="T6", nx=nx, ny=ny, support="cantilever", diagonal="alternate",
                n_unknowns=beam.n_free, w_fe=w, w_timoshenko=float(w_b + w_s),
                ratio_fe_over_timoshenko=w / float(w_b + w_s), seconds=time.time() - t0)


def main():
    started = time.time()
    rows = [deflection(99, 4, "alternate", "cantilever"), beam_case(99, 4), beam_case(198, 8)]
    for row in rows:
        row["element"] = row.get("element", "T3")
        print(json.dumps(row), flush=True)
    model = HoleyLattice(2.5, element="T6")
    x = model.initial(0.2)
    h = 1e-5
    reaction = model.axial_reaction(x, 0.2)
    reaction_fd = (model.energy_of(x, 0.2 + h) - model.energy_of(x, 0.2 - h)) / (2 * h)
    X = model.coordinates(x, 0.0)
    top = X[model.top, 0] - model.mesh.X0[model.top, 0]
    lattice = dict(element=model.element, nodes=model.mesh.n_nodes, triangles=len(model.mesh.triangles),
                   free=model.n_free, initial_reaction_N=reaction, reaction_fd_N=float(reaction_fd),
                   reaction_fd_error_N=abs(reaction - reaction_fd), top_translation_spread_mm=float(np.ptp(top)),
                   initial_quadrature_J_min=float(np.min(reference_quadrature_jacobians(model.mesh))))
    print(json.dumps(lattice), flush=True)
    assert lattice["reaction_fd_error_N"] < 1e-6 * max(1.0, abs(reaction))
    assert lattice["top_translation_spread_mm"] < 1e-13
    assert abs(rows[1]["ratio_fe_over_timoshenko"] - 1) < 0.05
    assert abs(rows[2]["ratio_fe_over_timoshenko"] - 1) < abs(rows[1]["ratio_fe_over_timoshenko"] - 1) + 0.005
    report = dict(plane_strain_modulus=plane_strain_modulus(MU, LAM), beam=rows, lattice=lattice,
                  seconds=time.time() - started, passed=True)
    output = HERE / "results" / "t6_verification.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("[PASS] T6 beam bending and lattice consistency checks; " + str(output))


if __name__ == "__main__":
    main()
