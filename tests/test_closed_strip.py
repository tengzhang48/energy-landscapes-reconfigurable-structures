"""Checks of reconfig.models.closed_strip: closed strips with the rest shape of an open flat strip, near-equilateral
triangles with seams at the folds, and creases as rest angles of hinges."""
import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.jax.newton import newton_minimize  # noqa: E402
from reconfig.models import closed_strip as cs  # noqa: E402
from reconfig.models import meshes  # noqa: E402
from reconfig.models.gingold_shell import (ShellMesh, element_node_lists, shell_element_terms,  # noqa: E402
                                           shell_energy, shell_energy_terms)

E, NU, T = 1.0, 0.37, 0.002


def _closed_polygon(N=5, M=6, n_w=2, w=0.04):
    g = cs.ring_grid(N, M, n_w)
    lay = cs.polygon_layout(g, 1.0 / N, w, 2 * np.pi / N)
    X = np.zeros((g.n_nodes, 3))
    X[g.glue] = lay
    return g, lay, X


def test_grid_is_a_closed_strip_with_straight_seams():
    g = cs.ring_grid(4, 6, 2)
    mesh = ShellMesh(_unique_positions(g), g.glue[g.tris])
    U = g.n_seg * g.M
    # every edge has two triangles except the edges of the two boundary circles (rows 0 and n_w)
    n_edge_row = [np.sum((g.row == j) & (g.u < U)) for j in (0, g.n_w)]
    assert (~mesh.has_outer).sum() == sum(n_edge_row)
    for k in range(g.n_seg):                                     # seams: one node per row, all at u = k M
        nodes = g.seams[k]
        assert len(nodes) == g.n_w + 1
        lay = [np.where(g.glue == n)[0] for n in nodes]
        assert all(np.any(g.u[ix] % U == k * g.M) for ix in lay)
        for a, b in g.seam_edges(k):
            assert len(cs.edge_slots(mesh, [(a, b)])) == 2


def _unique_positions(g):
    X = np.zeros((g.n_nodes, 3))
    X[g.glue] = cs.annulus_layout(g, 1.0, 0.1)
    return X


def test_triangles_are_equilateral_away_from_the_seams():
    g = cs.ring_grid(2, 8, 2, closed=False)
    s = 1.0
    X = np.stack([g.u * s, g.row * np.sqrt(3) / 2 * s, 0 * g.u], axis=1)
    L, A, _ = cs.rest_geometry(X, g.tris)
    seam = np.isin(g.u[g.tris], [0.0, 8.0, 16.0]).sum(axis=1) == 2       # two nodes on a seam: a seam triangle
    assert np.allclose(L[~seam], s, rtol=1e-12)
    assert np.all(A > 0) and np.allclose(A[seam], np.sqrt(3) / 8, rtol=1e-12)


def test_closing_polygon_has_the_rest_shape_of_the_layout_and_zero_energy():
    g, lay, X = _closed_polygon()
    gap = lay[g.u == g.u.max()] - lay[g.u == 0]
    assert np.max(np.abs(gap)) < 1e-15                          # N psi = 2 pi: the flat layout closes
    mesh = cs.closed_strip_mesh(lay, g, X)
    ref = ShellMesh(X, g.glue[g.tris])
    for name in ("L", "area", "Tij", "Th0"):
        assert np.max(np.abs(getattr(mesh, name) - getattr(ref, name))) < 1e-15
    energy = shell_energy(mesh, E, NU, T)
    assert float(energy(jnp.asarray(X))) < 1e-30
    assert float(jnp.max(jnp.abs(jax.grad(energy)(jnp.asarray(X))))) < 1e-16


def test_open_layout_rest_shape_for_a_ring_that_does_not_close():
    """psi N != 2 pi: every triangle keeps the shape it has in the open strip; the closed ring is frustrated."""
    g = cs.ring_grid(5, 6, 2)
    lay = cs.polygon_layout(g, 0.2, 0.04, 1.3 * 2 * np.pi / 5)
    assert np.max(np.abs(lay[g.u == g.u.max()] - lay[g.u == 0])) > 1e-2     # the layout does not close
    mesh = cs.closed_strip_mesh(lay, g, _unique_positions(g) * 0.16)
    L, A, T_ = cs.rest_geometry(lay, g.tris)
    np.testing.assert_allclose(mesh.L, np.linalg.norm(lay[g.tris[:, [2, 0, 1]]] - lay[g.tris[:, [1, 2, 0]]],
                                                      axis=2), rtol=1e-14)
    assert np.all(A > 0) and np.array_equal(mesh.area, A) and np.array_equal(mesh.Tij, T_)
    assert not np.any(mesh.Th0)
    X_ann = np.zeros((g.n_nodes, 3))
    X_ann[g.glue] = cs.annulus_layout(g, 1.0 / (2 * np.pi), 0.04)
    assert float(shell_energy(mesh, E, NU, T)(jnp.asarray(X_ann))) > 0.0


def test_jax_layout_and_rest_geometry_match_numpy():
    g = cs.ring_grid(6, 4, 2)
    for psi in (0.0, 0.4, 2.1):
        a = cs.polygon_layout(g, 0.15, 0.03, psi)
        b = np.asarray(cs.polygon_layout(g, 0.15, 0.03, jnp.float64(psi), xp=jnp))
        assert np.max(np.abs(a - b)) < 1e-15
        for u, v in zip(cs.rest_geometry(a, g.tris), cs.rest_geometry(jnp.asarray(b), g.tris, xp=jnp)):
            assert np.max(np.abs(u - np.asarray(v))) < 1e-15


def test_energy_is_differentiable_in_the_kink_angle():
    g, lay, X = _closed_polygon()
    mesh = cs.closed_strip_mesh(lay, g, X)
    rng = np.random.default_rng(3)
    Xp = jnp.asarray(X + 1e-3 * rng.standard_normal(X.shape))

    def e(psi):
        L, A, T_ = cs.rest_geometry(cs.polygon_layout(g, 0.2, 0.04, psi, xp=jnp), g.tris, xp=jnp)
        return shell_energy(cs.with_rest(mesh, L=L, area=A, Tij=T_), E, NU, T)(Xp)

    psi0, h = 1.1, 1e-6
    fd = (float(e(jnp.float64(psi0 + h))) - float(e(jnp.float64(psi0 - h)))) / (2 * h)
    assert float(jax.grad(e)(jnp.float64(psi0))) == pytest.approx(fd, rel=1e-6)


def _bending_density(mesh, X, sel, Ey=3.0, nu=NU, t=0.05):
    _, eb = shell_element_terms(mesh, Ey, nu, t, membrane=False)(jnp.asarray(X))
    return float(np.asarray(eb)[sel].sum() / mesh.area[sel].sum()), Ey * t ** 3 / (12 * (1 - nu ** 2))


def test_uniform_twist_is_exact_on_equilateral_triangles_but_not_on_right_angled_ones():
    """Koiter's density for z = tau x y is D (1 - nu) tau^2. The Gingold shape operator gets it exactly on the
    equilateral strip grid; on right-angled triangles with alternating diagonals it is 3.17 times too large
    (cylindrical bending is exact on both)."""
    tau = 1e-3
    g = cs.ring_grid(2, 20, 12, closed=False)
    X0 = np.stack([g.u, g.row * np.sqrt(3) / 2, 0 * g.u], axis=1)
    mesh = ShellMesh(X0, g.tris)
    cen = X0[g.tris].mean(axis=1)
    sel = mesh.has_outer.all(axis=1) & (np.min(np.abs(cen[:, :1] - np.array([[0.0, 20.0, 40.0]])), axis=1) > 2)
    c = X0[:, :2] - X0[:, :2].mean(axis=0)
    X = X0.copy()
    X[:, 2] = tau * c[:, 0] * c[:, 1]
    w, D = _bending_density(mesh, X, sel)
    assert w == pytest.approx(D * (1 - NU) * tau ** 2, rel=1e-3)
    X[:, 2] = 0.5 * tau * c[:, 0] ** 2
    w, D = _bending_density(mesh, X, sel)
    assert w == pytest.approx(0.5 * D * tau ** 2, rel=1e-3)
    # right-angled triangles: a unit-square grid, diagonals alternating like a checkerboard
    n = 20
    P = np.stack(np.meshgrid(np.arange(n + 1.0), np.arange(n + 1.0), indexing="ij"), axis=-1).reshape(-1, 2)
    tris = []
    for i in range(n):
        for j in range(n):
            a, b, c_, d = i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1
            tris += [(a, b, c_), (a, c_, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c_, d)]
    X0 = np.concatenate([P, np.zeros((len(P), 1))], axis=1)
    mesh = ShellMesh(X0, np.asarray(tris))
    cen = X0[mesh.triangles].mean(axis=1)
    sel = mesh.has_outer.all(axis=1) & (np.max(np.abs(cen[:, :2] - n / 2), axis=1) < 0.3 * n)
    c = X0[:, :2] - n / 2
    X = X0.copy()
    X[:, 2] = tau * c[:, 0] * c[:, 1]
    w, D = _bending_density(mesh, X, sel)
    assert 3.1 < w / (D * (1 - NU) * tau ** 2) < 3.3                    # 3.17 on this grid
    X[:, 2] = 0.5 * tau * c[:, 0] ** 2
    w, D = _bending_density(mesh, X, sel)
    assert w == pytest.approx(0.5 * D * tau ** 2, rel=1e-3)


def _open_creased_strip():
    g = cs.ring_grid(2, 6, 2, closed=False)
    s = 0.02
    X = np.stack([g.u * s, g.row * np.sqrt(3) / 2 * s, 0 * g.u], axis=1)
    return ShellMesh(X, g.tris), g.seam_edges(1), g


def _relax(mesh, energy, clamp):
    """Minimise with the nodes ``clamp`` fixed (removes rigid motions)."""
    free = np.ones(mesh.X0.shape, bool)
    free[clamp] = False
    idx = np.where(free.ravel())[0]
    X0 = jnp.asarray(mesh.X0.ravel())

    def ef(x):
        return energy(X0.at[idx].set(x).reshape(-1, 3))

    dof_id = -np.ones(free.size, int)
    dof_id[idx] = np.arange(idx.size)
    e6 = element_node_lists(mesh)
    lists = np.stack([np.where(e6 >= 0, dof_id[3 * np.maximum(e6, 0) + c], -1) for c in range(3)],
                     axis=2).reshape(len(e6), -1)
    plan = rj.plan_sparse_hessian([lists], idx.size, dof=1)
    rng = np.random.default_rng(0)
    x0 = jnp.asarray(mesh.X0.ravel()[idx] + 1e-5 * rng.standard_normal(idx.size))
    r = newton_minimize(ef, x0, plan, gtol=1e-14, radius=0.002)
    assert r.converged, r.message
    return X0.at[idx].set(jnp.asarray(r.x)).reshape(-1, 3), r


@pytest.mark.parametrize("route", ["kappa0", "Th0"])
def test_creased_flat_strip_with_free_ends_relaxes_to_the_fold_angle_with_zero_energy(route):
    mesh, edges, g = _open_creased_strip()
    phi = np.deg2rad(70.0)
    slots = cs.edge_slots(mesh, edges)
    if route == "kappa0":
        k0 = cs.crease_kappa0(mesh, edges, phi)
        assert not np.any(k0[~mesh.has_outer])                  # nothing in the slots of boundary edges
        energy = shell_energy(mesh, E, NU, T, kappa0=k0)
    else:
        Th0 = np.zeros_like(mesh.Th0)
        Th0[slots[:, 0], slots[:, 1]] = phi
        energy = shell_energy(cs.with_rest(mesh, Th0=Th0), E, NU, T)
    X, r = _relax(mesh, energy, np.where(g.u == 0)[0])
    th = np.asarray(cs.hinge_angles(mesh, X, slots))
    assert np.max(np.abs(th - phi)) < 1e-6                      # solver tolerance (bending stiffness E t^3 ~ 1e-8)
    E_bend = float(shell_energy_terms(mesh, E, NU, T)(X)[1])    # bending without the crease: the fold is there
    assert float(energy(X)) < 1e-12 * E_bend


def test_kappa0_on_boundary_slots_leaves_energy_that_cannot_relax():
    """The defect avoided by crease_kappa0: kappa0 in the slot of a boundary edge acts with no hinge."""
    mesh, edges, g = _open_creased_strip()
    phi = np.deg2rad(70.0)
    k0 = cs.crease_kappa0(mesh, edges, phi)
    elems = np.unique(cs.edge_slots(mesh, edges)[:, 0])
    bad = k0.copy()
    for e in elems:
        bad[e, ~mesh.has_outer[e]] = phi                         # also on the boundary slots of the same triangles
    assert np.any(bad[~mesh.has_outer])
    clamp = np.where(g.u == 0)[0]
    Xg, rg = _relax(mesh, shell_energy(mesh, E, NU, T, kappa0=k0), clamp)
    Xb, rb = _relax(mesh, shell_energy(mesh, E, NU, T, kappa0=bad), clamp)
    scale = float(shell_energy_terms(mesh, E, NU, T)(Xg)[1])    # bending energy of the fold, no offset
    assert rg.energy < 1e-12 * scale                            # hinges only: relaxes to zero
    assert rb.energy > 1e-2 * scale                             # boundary slots too: it cannot
    th = np.asarray(cs.hinge_angles(mesh, Xb, cs.edge_slots(mesh, edges)))
    assert np.min(np.abs(th - phi)) > np.deg2rad(1.0)           # and the fold angle is wrong
