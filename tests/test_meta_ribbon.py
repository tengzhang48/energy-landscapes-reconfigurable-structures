"""Exact checks of the meta-ribbon ring (examples/meta_ribbon/ring.py) without any minimisation.

A strip with straight sides whose corners all turn the frame by the same rotation is a planar regular polygon; it
closes rigidly, with zero energy, when the N corner turnings add up to a multiple of 2 pi. For a kink psi and the
paper's crease angle phi at one node the turning theta has tan^2(theta/2) = tan^2(psi/2) + tan^2(phi/2), so the
closed shapes lie on tan^2(psi/2) + tan^2(phi/2) = tan^2(k pi / N). The shell's mitred corner, folded about its
bisector by the angle `shell_fold_angle(psi, phi)`, must reproduce them. An annulus with two creases folds
freely about the diameter through them (the paper's zero-energy mode, p. 3013).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("reconfig.jax")
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "meta_ribbon"))
from ring import Ring, paper_fold_angle, shell_fold_angle  # noqa: E402


def _rot(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _fold_layout(R, psi, phi_s):
    """Fold the open flat layout along the seams of the corners (k = 1..N) by phi_s, in the flat frame, the part
    beyond each seam turning towards the side of the triangle normals (the sign of a positive rest angle)."""
    g = R.grid
    lay = np.asarray(R._layout(psi, np))
    seg = np.minimum(np.floor(g.u / R.M).astype(int), R.N - 1)
    seg[g.u == R.U] = R.N                                 # the closing column belongs to "segment N"
    X = lay.copy()
    mid = R.n_w // 2
    for k in range(R.N, 0, -1):                           # from the far end: X_j = F_1 F_2 ... F_j L_j
        on = (g.u == k * R.M)
        p0 = lay[on & (g.row == 0)][0]
        p1 = lay[on & (g.row == R.n_w)][0]
        Rk = _rot(p1 - p0, -phi_s)                        # towards the triangle normals: a positive hinge angle
        beyond = seg >= k
        X[beyond] = (X[beyond] - p0) @ Rk.T + p0
    return X, lay


@pytest.mark.parametrize("psi_deg, k", [(30.0, 1), (0.0, 1), (120.0, 3), (90.0, 3)])
def test_meta_ribbon_closes_with_zero_energy_on_the_rigid_polygon_curve(psi_deg, k):
    N = 8
    R = Ring("both", N, W=100.0)
    psi = np.deg2rad(psi_deg)
    t2 = np.tan(k * np.pi / N) ** 2 - np.tan(psi / 2) ** 2
    phi = 2 * np.arctan(np.sqrt(t2))                      # the paper's crease angle on the curve
    phi_s = float(shell_fold_angle(psi, phi))
    assert paper_fold_angle(psi, phi_s) == pytest.approx(phi, abs=1e-12)
    X_lay, lay = _fold_layout(R, psi, phi_s)
    g = R.grid
    gap = np.max(np.abs(X_lay[g.u == R.U] - X_lay[g.u == 0]))
    assert gap < 1e-12                                    # the folded strip closes on itself
    X = np.zeros((g.n_nodes, 3))
    X[g.glue] = X_lay
    x = R.x_of(R.gauge(X))
    E = R.shell_E(x, psi, phi)
    assert E < 1e-12, E
    # off the curve the closed ring cannot be stress-free
    X2, _ = _fold_layout(R, psi, phi_s + 0.05)
    assert np.max(np.abs(X2[g.u == R.U] - X2[g.u == 0])) > 1e-4


def test_annulus_with_two_creases_folds_freely_about_its_diameter():
    R = Ring("creases", 2, W=100.0)
    g = R.grid
    for phi in (0.3, 1.2, 2.5):
        X = R.X_flat.copy()
        # the half beyond the crease at u = M (angle pi) ... both creases lie on the x axis; rotate the upper half
        # (y > 0) about the x axis by phi: both creases fold the same way
        up = X[:, 1] > 1e-12
        X[up] = X[up] @ _rot([1.0, 0.0, 0.0], phi).T
        x = R.x_of(R.gauge(X))
        assert R.shell_E(x, 0.0, phi) < 1e-12
        assert R.shell_E(x, 0.0, -phi) > 1e-3             # the opposite fold sign is not free


def test_conversion_of_the_fold_angle():
    for psi in (0.0, 0.5, 1.5, 2.5):
        for phi in (0.2, 1.0, 2.0):
            ps = float(shell_fold_angle(psi, phi))
            # same rotation: Rodrigues vector of R_n(psi/2) R_w(phi_s) R_n(psi/2) against (tan(psi/2), tan(phi/2))
            Rm = _rot([0, 0, 1], psi / 2) @ _rot([0, 1, 0], ps) @ _rot([0, 0, 1], psi / 2)
            ang = np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))
            axis = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * np.sin(ang))
            rod = np.tan(ang / 2) * axis
            assert rod[2] == pytest.approx(np.tan(psi / 2), abs=1e-12)     # about the normal
            assert rod[1] == pytest.approx(np.tan(phi / 2), abs=1e-12)     # about the width
            assert rod[0] == pytest.approx(0.0, abs=1e-12)                 # nothing about the tangent


@pytest.mark.parametrize("N", [8, 9])
def test_creased_annulus_closes_with_zero_energy_three_turns(N):
    """Rigid arcs 2 pi/N with creases phi close in three turns when cos(phi/2) = cos(3 pi/N)/cos(pi/N), not at
    phi = 6 pi/N (the paper's statement for creases, p. 3013)."""
    R = Ring("creases", N, W=100.0)
    phi = 2 * np.arccos(np.cos(3 * np.pi / N) / np.cos(np.pi / N))
    X_lay, gap = R.folded_layout(0.0, phi)
    assert gap < 1e-12
    X = np.zeros((R.grid.n_nodes, 3))
    X[R.grid.glue] = X_lay
    assert R.shell_E(R.x_of(R.gauge(X)), 0.0, phi) < 1e-12
    _, gap6 = R.folded_layout(0.0, 6 * np.pi / N)
    assert gap6 > 1e-3                                    # at 6 pi / N the rigid arcs do not close


def test_relabelling_by_sides_keeps_the_energy():
    """The mesh has the symmetry of the octagon: a shape and its copy relabelled by whole sides (Ring.shifted) have
    the same energy. The two neighbouring stable saddles of the example's Part 2.3 are such copies."""
    R = Ring("kinks", 8, start="band")
    psi = np.deg2rad(80.0)
    rng = np.random.default_rng(0)
    X = np.asarray(R.full(R.x_of(R.X_band))) + 1e-3 * R.w * rng.standard_normal(R.X_band.shape)
    E0 = R.shell_E(R.x_of(R.gauge(X)), psi, 0.0)
    for s in (1, 3):
        E1 = R.shell_E(R.x_of(R.gauge(R.shifted(X, s))), psi, 0.0)
        assert E1 == pytest.approx(E0, rel=1e-10)
