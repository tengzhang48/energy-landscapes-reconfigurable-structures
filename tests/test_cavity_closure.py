"""The pressure of a cavity must act on its wetted faces only, for every support option.

For each mesh, the derivative of the cavity volume with respect to the nodal displacements is compared with the
consistent nodal loads of a unit pressure on the wetted faces, computed independently segment by segment
(for a straight segment a-b in the meridian plane: (pi/3)(2 r_a + r_b)(z_b - z_a, -(r_b - r_a)) at node a, and the
same with a and b exchanged at node b). Away from the faces the derivative must vanish; on the faces it must equal
these loads, except for the radial derivative at the end node of a profile, which carries in addition
2 pi r_e (z_e - Z_e) from the vertical cylinder that closes the profile (zero in the reference state).
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from reconfig.models.axisym_solid import (AxisymSolid, actuator_mesh, spherical_cap_mesh,  # noqa: E402
                                          thick_sphere_mesh)


def _cases():
    out = []
    for base in ("clamped", "roller"):
        for ring in (True, False):
            m = spherical_cap_mesh(8.5, 60.0, nt=2, base=base, ring=ring)
            out.append((f"cap {base} ring={ring}", m, [(1.0, 24.0)], [("outer", -1.0)]))
    m = spherical_cap_mesh(8.5, 60.0, nt=2, base="roller_ring_bottom", ring=True)
    out.append(("cap roller_ring_bottom ring=True", m, [(1.0, 24.0)], [("outer", -1.0)]))
    m = actuator_mesh(8.5, 60.0, 16.5, 90.0, R_i=1.0, nt_min=2)
    out.append(("two caps", m, [(1.0, 24.0), (0.2, 24.0)], [("outer_inner", 1.0), ("inner_outer", -1.0)]))
    m = thick_sphere_mesh(1.0, 1.2, nt=2, ns=8)
    out.append(("sphere", m, [(1.0, None)], [("inner", 1.0)]))
    return out


def _face_loads(x, mesh, cavity):
    """Consistent nodal loads (per unit pressure) of the wetted faces, (n, 2), and the end-node cylinder term."""
    n = x.shape[0]
    L = np.zeros((n, 2))
    cyl = np.zeros((n, 2))
    for name, s in cavity:
        chain = np.asarray(mesh.surfaces[name], int)
        for a, b in zip(chain[:-1], chain[1:]):
            ra, za = x[a]
            rb, zb = x[b]
            # derivative of -int_seg pi r^2 dz without its end terms: minus the flux part
            L[a] += -s * np.pi / 3 * (2 * ra + rb) * np.array([zb - za, -(rb - ra)])
            L[b] += -s * np.pi / 3 * (ra + 2 * rb) * np.array([zb - za, -(rb - ra)])
        e = chain[-1]
        cyl[e, 0] += s * 2 * np.pi * x[e, 0] * (x[e, 1] - mesh.X[e, 1])
    return L, cyl


@pytest.mark.parametrize("name,mesh,materials,cavity", _cases(), ids=[c[0] for c in _cases()])
def test_pressure_acts_on_the_wetted_faces_only(name, mesh, materials, cavity):
    s = AxisymSolid(mesh, materials, 1e4, cavity=cavity)
    rng = np.random.default_rng(3)
    wetted = set()
    for nm, _ in cavity:
        wetted.update(np.asarray(mesh.surfaces[nm]).tolist())
    for q in (np.zeros(s.n_free), 1e-3 * rng.standard_normal(s.n_free)):
        g = np.zeros(2 * mesh.n_nodes)
        g[s.free] = np.asarray(s.grad_volume(jax.numpy.asarray(q)))
        G = g.reshape(-1, 2)
        x = np.asarray(s.full_x(jax.numpy.asarray(q)))
        L, cyl = _face_loads(x, mesh, cavity)
        free = ~mesh.fixed
        off = np.array([i not in wetted for i in range(mesh.n_nodes)])
        assert np.all(G[off & free.any(axis=1)][free[off & free.any(axis=1)]] == 0.0), name
        scale = np.max(np.abs(L))
        diff = (G - L - cyl)[free]
        assert np.max(np.abs(diff)) <= 1e-12 * scale, (name, np.max(np.abs(diff)))
    # the total vertical pressure load on the free degrees of freedom of a single cap equals the face's projected
    # area minus what the supports take: with the corner free in z it is the whole disk, -pi r_c^2 per unit pressure
    if name.startswith("cap") and not mesh.fixed[mesh.nodes["corner_outer"], 1]:
        g = np.zeros(2 * mesh.n_nodes)
        g[s.free] = np.asarray(s.grad_volume(jax.numpy.zeros(s.n_free)))
        rc = mesh.X[mesh.nodes["corner_outer"], 0]
        assert abs(g[1::2].sum() + np.pi * rc ** 2) <= 1e-12 * np.pi * rc ** 2     # cavity above: pushes down


def test_sparse_hessian_with_closure_terms():
    m = spherical_cap_mesh(8.5, 60.0, nt=2, base="clamped", ring=True)
    s = AxisymSolid(m, [(1.0, 24.0)], 1e4, cavity=[("outer", -1.0)])
    q = jax.numpy.asarray(1e-3 * np.random.default_rng(1).standard_normal(s.n_free))
    H = s.hessian(q, 0.02).toarray()
    Hd = np.asarray(jax.hessian(lambda z: s.energy(z) - 0.02 * s.volume(z))(q))
    assert np.max(np.abs(H - Hd)) <= 1e-12 * np.max(np.abs(Hd))
