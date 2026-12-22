"""Fast checks of perforated-lattice geometry and displacement constraints."""
import numpy as np
import pytest

rj = pytest.importorskip("reconfig.jax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models.holey_lattice import A, DEPTH, HoleyLattice, R, holey_mesh  # noqa: E402


def test_mesh_area_reference_energy_and_supports():
    model = HoleyLattice(2.5)
    mesh = model.mesh
    exact = (4 * A) ** 2 - 12 * np.pi * R ** 2
    # Circular arcs are represented by chords: a finite mesh has at least the
    # exact solid area and at most the uncut block area. Curved-area equality
    # is checked separately by refinement, not demanded of one coarse mesh.
    assert exact <= float(mesh.area.sum()) <= (4 * A) ** 2
    assert np.all(mesh.area > 0)
    plate_eliminated = len(model.top) - 1 if model.top_mode == "shared" else 0
    assert model.n_free == 2 * mesh.n_nodes - 2 * len(model.bottom) - len(model.top) - plate_eliminated
    X = model.coordinates(model.initial(0.0), 0.0)
    assert np.allclose(X, mesh.X0)
    assert abs(model.energy_of(model.initial(0.0), 0.0)) < 1e-12
    # AD assembly at the unloaded state leaves a few 1e-12 N roundoff terms.
    assert abs(model.axial_reaction(model.initial(0.0), 0.0)) < 1e-11
    assert np.isclose(model.depth, DEPTH)


def test_symmetric_mesh_has_exact_reflected_nodes():
    X = holey_mesh(2.5, symmetric=True).X0
    reflected = X * np.array([-1.0, 1.0])
    error = max(np.min(np.linalg.norm(X - p, axis=1)) for p in reflected)
    assert error < 1e-12


def test_local_refinement_preserves_mirror_mesh_and_positive_reference_areas():
    mesh = holey_mesh(2.0, symmetric=True, local_size=0.5)
    reflected = mesh.X0 * np.array([-1.0, 1.0])
    error = max(np.min(np.linalg.norm(mesh.X0 - p, axis=1)) for p in reflected)
    assert error < 1e-10
    assert np.all(mesh.area > 0)
    assert mesh.n_nodes > holey_mesh(2.0, symmetric=True).n_nodes
    with pytest.raises(ValueError):
        holey_mesh(1.0, local_size=1.1)


def test_compressed_supports_hold_and_top_x_is_free():
    model = HoleyLattice(2.5)
    rng = np.random.default_rng(2)
    x = model.initial(1.0) + 0.001 * rng.standard_normal(model.n_free)
    X = model.coordinates(x, 1.0)
    assert np.allclose(X[model.bottom], model.mesh.X0[model.bottom])
    assert np.allclose(X[model.top, 1], model.mesh.X0[model.top, 1] - 1.0)
    us = X[model.top, 0] - model.mesh.X0[model.top, 0]
    assert np.allclose(us, us[0])  # one rigid loading-plate translation
    assert 2 * model.top_control in model.free_idx
    for n, target in ((model.load_top, (0, R)), (model.load_bottom, (0, -R))):
        assert np.linalg.norm(model.mesh.X0[n] - target) < 2.5


def test_independent_top_x_option_remains_available():
    model = HoleyLattice(2.5, top_mode="free")
    rng = np.random.default_rng(11)
    x = model.initial(0.5) + 0.001 * rng.standard_normal(model.n_free)
    X = model.coordinates(x, 0.5)
    us = X[model.top, 0] - model.mesh.X0[model.top, 0]
    assert np.ptp(us) > 1e-5
    assert np.all(np.isin(2 * model.top, model.free_idx))


def test_compression_gradient_against_finite_differences():
    model = HoleyLattice(2.5)
    rng = np.random.default_rng(0)
    x = model.initial(0.2) + 0.002 * rng.standard_normal(model.n_free)
    v = rng.standard_normal(model.n_free)
    v /= np.linalg.norm(v)
    h = 1e-6
    ad = float(np.dot(np.asarray(jax.grad(model.energy)(jnp.asarray(x), 0.2)), v))
    fd = (model.energy_of(x + h * v, 0.2) - model.energy_of(x - h * v, 0.2)) / (2 * h)
    assert abs(ad - fd) <= 2e-6 * max(1.0, abs(ad))


def test_relative_actuation_leaves_mean_y_and_x_free_and_reaction_matches_fd():
    parent = HoleyLattice(2.5)
    case = parent.actuated(parent.initial(0.2), 0.2)
    x = case.initial.copy()
    rng = np.random.default_rng(5)
    x += 0.0005 * rng.standard_normal(x.size)
    X = case.coordinates(x, 0.3)
    nt, nb = parent.load_top, parent.load_bottom
    assert X[nb, 1] == pytest.approx(X[nt, 1] - case.separation_start - 0.3)
    assert case.separation(x, 0.3) == pytest.approx(case.separation_start + 0.3)
    # The load points are interior (not supported-edge) nodes. Their X and
    # central-top Y coordinates are unknown; only lower-load Y is eliminated.
    assert 2 * nt in case.free_idx and 2 * nb in case.free_idx and 2 * nt + 1 in case.free_idx
    assert 2 * nb + 1 not in case.free_idx
    top_y = int(np.flatnonzero(case.free_idx == 2 * nt + 1)[0])
    moved = x.copy()
    moved[top_y] += 0.002
    moved_X = case.coordinates(moved, 0.3)
    np.testing.assert_allclose(moved_X[[nt, nb], 1] - X[[nt, nb], 1], 0.002,
                               rtol=0.0, atol=1e-14)
    assert case.separation(moved, 0.3) == pytest.approx(case.separation(x, 0.3))
    h = 1e-6
    fd = (case.energy_of(x, 0.3 + h) - case.energy_of(x, 0.3 - h)) / (2 * h)
    assert case.reaction(x, 0.3) == pytest.approx(fd, rel=2e-6, abs=2e-8)


def test_sparse_hessian_matches_dense_at_distorted_state():
    model = HoleyLattice(2.5)
    rng = np.random.default_rng(7)
    x = model.initial(0.1) + 0.0002 * rng.standard_normal(model.n_free)
    H = model.hessian(x, 0.1).toarray()
    Hd = np.asarray(jax.hessian(model.energy)(jnp.asarray(x), 0.1))
    assert np.max(np.abs(H - Hd)) < 2e-8 * max(1.0, np.max(np.abs(Hd)))
    case = model.actuated(x, 0.1)
    xc = case.from_compression(x)
    Ha = case.hessian(xc, 0.03).toarray()
    Had = np.asarray(jax.hessian(case.energy)(jnp.asarray(xc), 0.03))
    assert np.max(np.abs(Ha - Had)) < 2e-8 * max(1.0, np.max(np.abs(Had)))
    coupled = case.released_hessian(xc, 0.03).toarray()
    q = jnp.concatenate([jnp.asarray(xc), jnp.array([0.03])])
    coupled_ad = np.asarray(jax.hessian(lambda q: case.energy(q[:-1], q[-1]))(q))
    assert np.max(np.abs(coupled - coupled_ad)) < 2e-8 * max(1.0, np.max(np.abs(coupled_ad)))
    spectrum = np.linalg.eigvalsh(coupled_ad)
    from reconfig.jax.hessian import count_below
    for shift in (-1e-6, 1e-6):
        assert count_below(case.released_hessian(xc, 0.03), shift) == int(np.sum(spectrum < shift))


def test_actuated_shift_inverted_modes_satisfy_hessian_and_reflection_parity():
    """Cover shared top-X and actuated bottom-Y alias handling in the branch scan."""
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from scan_actuated import lowest_modes

    parent = HoleyLattice(2.5)
    case = parent.actuated(parent.initial(0.2), 0.2)
    x = case.initial
    values, vectors, parities = lowest_modes(case, x, 0.03)
    H = case.hessian(x, 0.03).tocsc()
    for j, value in enumerate(values):
        residual = np.linalg.norm(H @ vectors[:, j] - value * vectors[:, j])
        assert residual < 1e-10 * max(1.0, np.max(np.abs(value)))
    # These are exact mode parities, not independently tuned target values.
    assert np.all(np.abs(np.abs(parities) - 1.0) < 1e-8)


def test_curve_metrics_peak_area_and_order_preserved_work():
    from actuate import _integral, curve_metrics

    u = np.array([0.0, 1.0, 1.5, 3.0, 4.0])
    f = np.array([0.0, 0.75, 0.9375, 0.75, 0.0])
    arrays = dict(control=u, reaction=f, energy=1.0 + _integral(u, f) + np.zeros_like(u),
                  grad_max=np.zeros_like(u), shear=np.zeros_like(u))
    result = curve_metrics(arrays)
    expected = 39.0 / 16.0  # .375 + .421875 + 1.265625 + .375
    assert _integral(u, f) == pytest.approx(expected)
    assert result["area_to_force_limit_Nmm"] == pytest.approx(51.0 / 64.0)
    assert result["area_whole_stored_curve_Nmm"] == pytest.approx(expected)
    assert result["area_to_descending_zero_Nmm"] == pytest.approx(expected)
    assert result["force_limit"]["force"] == pytest.approx(0.9375)
    assert result["force_limit"]["kind"] == "interior_local_maximum"
    assert result["force_limit"]["parabolic_refined"]["ua"] == pytest.approx(2.0)
    assert result["force_limit"]["parabolic_refined"]["force"] == pytest.approx(1.0)
    # The explicit stencil also catches an accidentally ascending sort before
    # signed force/work integration on an eventually folded control curve.
    reverse = float(np.trapezoid(f[::-1], u[::-1]))
    assert reverse == pytest.approx(-expected)
    assert result["initial_stiffness_10pct_N_per_mm"] > 0.0
    assert np.all(np.diff(np.asarray(result["force_range"])) >= 0.0)


def test_select_largest_interior_force_peak_not_first_junction_peak():
    from actuate import curve_metrics

    arrays = dict(control=np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                  reaction=np.array([0.0, 0.5, 0.2, 1.0, 0.8, 0.3, 0.1]),
                  shear=np.zeros(7), grad_max=np.zeros(7), energy=np.zeros(7))
    result = curve_metrics(arrays)
    assert result["force_limit"]["index"] == 3
    assert result["force_limit"]["force"] == pytest.approx(1.0)
    assert [entry["index"] for entry in result["interior_peaks"]] == [1, 3]


def test_per_point_force_pair_work_and_pitch_convention():
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from branch_switch import _wedge_metrics

    control = np.array([0.0, 1.0, 1.2, 1.0])
    force = np.array([0.0, 1.0, 0.5, 0.0])
    arrays = dict(control=control, reaction=force, shear=np.zeros_like(control),
                  grad_max=np.zeros_like(control), energy=np.zeros_like(control))
    result = _wedge_metrics(arrays, critical_un=1.0, pitch_index=1)
    assert result["pitch"]["pair_work_to_pitch_Nmm"] == pytest.approx(0.5)
    assert result["pitch"]["single_bar_area_to_pitch_Nmm"] == pytest.approx(0.25)
    assert result["pitch"]["per_point_un_mm"] == pytest.approx(0.5)
    assert result["pitch"]["force_N"] == pytest.approx(1.0)
    assert result["curve"]["area_whole_stored_curve_Nmm"] == pytest.approx(0.3)
    assert result["curve"]["displacement_limit"]["un"] == pytest.approx(0.6)


def test_stationary_reaction_derivative_includes_constraint_sensitivity():
    from pathlib import Path
    import sys
    import scipy.sparse as sp
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from mechanics import stationary_reaction_derivative

    class Quadratic:
        # E(x,u)=x^2/2 + x*u + u^3/3. On q=-u,
        # reaction x+u^2=-u+u^2 has derivative exactly -1+2*u.
        def _F(self, x, u):
            return x[0] + u ** 2

        def hessian(self, x, u):
            return sp.eye(1, format="csr")

        def mixed_derivative(self, x, u):
            return np.ones(1)

    u = 0.3
    assert stationary_reaction_derivative(Quadratic(), np.array([-u]), u) == pytest.approx(-1 + 2 * u)


def test_reference_force_limits_use_saved_markers_not_largest_later_sample():
    from pathlib import Path
    from verification.holey_lattice.extract_reference import fig3_report

    base = Path(__file__).resolve().parents[1] / "verification" / "holey_lattice" / "reference_data"
    if not base.is_dir():
        pytest.skip("needs the authors' data set; see examples/lattice_barrier/README.md")
    expected = {4: (0.97554, 0.7874087, 0.4168756091574101),
                5: (1.34082, 1.2519208, 0.9265762712993799)}
    for ua, (u, force, area) in expected.items():
        result = fig3_report(base / f"Fig3_NudgeTestExpFECompare_Pre{ua}.npz")
        limit = result["reported_force_limit"]
        assert limit["u_n_mm"] == pytest.approx(u)
        assert limit["F_n_N"] == pytest.approx(force)
        assert limit["single_bar_area_Nmm"] == pytest.approx(area)
        assert limit["pair_work_if_F_is_each_of_the_opposite_bar_forces_Nmm"] == pytest.approx(2 * area)
        assert result["whole_file_not_Table2"]["ordered_area_Nmm"] != pytest.approx(area)


def test_exact_force_peak_refinement_on_consistent_scalar_energy():
    from pathlib import Path
    import sys
    import scipy.sparse as sp
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from branch_switch import _refine_force_peak

    class Cubic:
        n_free = 1
        # E(x,u)=x^2/2+2xu-3u^3, hence G=x+2u and R=2x-9u^2.
        # On the unique equilibrium x=-2u, R=-4u-9u^2 has exact
        # maximum u=-2/9, R=4/9 and q=4/9.
        def _F(self, x, u):
            return 2 * x[0] - 9 * u ** 2

        def _G(self, x, u):
            return np.array([x[0] + 2 * u])

        def reaction(self, x, u):
            return float(self._F(x, u))

        def hessian(self, x, u):
            return sp.eye(1, format="csr")

        def mixed_derivative(self, x, u):
            return np.full(1, 2.0)

        def energy_of(self, x, u):
            return 0.5 * x[0] ** 2 + 2 * x[0] * u - 3 * u ** 3

    u = np.array([-0.6, -0.4, -0.2, 0.0, 0.2])
    arrays = dict(control=u, x=(-2 * u)[:, None], reaction=-4 * u - 9 * u ** 2)
    peak = _refine_force_peak(Cubic(), arrays)
    assert peak["separation_control_mm"] == pytest.approx(-2 / 9, abs=1e-10)
    assert peak["force"] == pytest.approx(4 / 9, abs=1e-10)
    assert peak["x"] == pytest.approx(np.array([4 / 9]))
    assert abs(peak["derivative"]) < 1e-7


def test_pitch_cusp_peak_is_not_fitted_as_a_smooth_force_derivative(monkeypatch):
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    import branch_switch

    class Cusp:
        n_free = 1

        def reaction(self, x, u):
            return 1.0 - 0.5 * abs(u - 1.0)

        def grad_max(self, x, u):
            return 0.0

        def energy_of(self, x, u):
            return 0.5 * x[0] ** 2 + u

        def shear(self, x, u):
            return x[0]

    control = np.array([0.8, 1.0, 1.1])
    force = 1.0 - 0.5 * np.abs(control - 1.0)
    arrays = dict(control=control, x=np.zeros((3, 1)), reaction=force)
    pitch = dict(index=1, un=1.0, eigenvalues_N_per_mm=[1e-10, 1e-4], parities=[-1.0, -1.0])
    monkeypatch.setattr(branch_switch, "stationary_reaction_derivative",
                        lambda *args: pytest.fail("must not fit a derivative through the pitch cusp"))
    peak = branch_switch._refine_force_peak(Cusp(), arrays, pitch=pitch)
    assert peak["event_type"] == "pitch_cusp_force_limit"
    assert peak["derivative"] is None and not peak["smooth_force_derivative"]
    assert peak["separation_control_mm"] == pytest.approx(1.0)
    assert peak["force"] == pytest.approx(1.0)
    assert peak["force_secants_N_per_mm"] == pytest.approx([0.5, -0.5])
    assert peak["neighbor_force_margin_N"] == pytest.approx([0.1, 0.05])
    with pytest.raises(RuntimeError, match="near-singular odd pitch"):
        branch_switch._refine_force_peak(
            Cusp(), arrays, pitch=dict(pitch, eigenvalues_N_per_mm=[1e-3, 1e-4]))


def test_stability_shift_inversion_recovers_known_spectrum_both_sides():
    from types import SimpleNamespace
    import scipy.sparse as sp
    from branch_switch import _stability_event

    spectrum = np.array([-4e-3, 2e-6, 8e-6, 3e-5, 0.02, 0.2] + list(np.arange(1.0, 20.0)))
    system = SimpleNamespace(
        n_free=len(spectrum), grad_max=lambda x, u: 0.0,
        hessian=lambda x, u: sp.diags(spectrum, format="csc"),
        coordinates=lambda x, u: np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        reaction=lambda x, u: 0.0, shear=lambda x, u: 0.0, energy_of=lambda x, u: 0.0)
    model = SimpleNamespace(element="T3", mesh=SimpleNamespace(triangles=np.array([[0, 1, 2]])))
    event, _ = _stability_event(model, system, "known_sparse_spectrum", np.zeros(len(spectrum)), 0.0)
    assert event["smallest_algebraic_eigenvalues_N_per_mm"] == pytest.approx(spectrum[:4], abs=1e-9)
    assert event["classification"] == "indefinite"
    assert "sigma=0.0" in event["method"]


def test_released_control_whole_index_and_stationarity_guard():
    from types import SimpleNamespace
    import scipy.sparse as sp
    from released import released_census

    system = SimpleNamespace(n_free=1, _G=lambda x, u: np.asarray(x), _F=lambda x, u: float(u),
                             released_hessian=lambda x, u: sp.diags([1.0, -2.0], format="csc"))
    result = released_census(system, np.zeros(1), 0.0)
    assert result["n_free_after_releasing_control"] == 2
    assert result["negatives_below_shift"] == [1, 1, 1]
    assert result["whole_negative_index_at_zero_shift"] == 1
    assert result["nearest_zero_eigenvalues_N_per_mm"] == pytest.approx([-2.0, 1.0])
    assert result["released_classification"] == "released_index_one_saddle_at_Hessian_tolerance"
    assert result["classification_resolved"]
    with pytest.raises(ValueError, match=r"max\|g\|"):
        released_census(system, np.ones(1), 1.0)
    with pytest.raises(ValueError, match="float64"):
        released_census(system, np.zeros(1, dtype=np.float32), 0.0)


@pytest.mark.parametrize("complete_branch", [False, True])
def test_finalize_branch_merges_refined_peak_and_checks_zero(tmp_path, monkeypatch, complete_branch):
    """Exercise the actual saved-report workflow on a one-unknown test energy."""
    from pathlib import Path
    import json
    from types import SimpleNamespace
    import scipy.sparse as sp
    import branch_switch

    class Scalar:
        n_free = 1

        def _F(self, x, u):
            return 2 * x[0] - 9 * u ** 2

        def _G(self, x, u):
            return np.array([x[0] + 2 * u])

        def reaction(self, x, u):
            return float(self._F(x, u))

        def energy_of(self, x, u):
            return 0.5 * x[0] ** 2 + 2 * x[0] * u - 3 * u ** 3

        def hessian(self, x, u):
            return sp.eye(1, format="csr")

        def mixed_derivative(self, x, u):
            return np.full(1, 2.0)

        def grad_max(self, x, u):
            return float(np.max(np.abs(self._G(x, u))))

        def coordinates(self, x, u):
            return np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

        def shear(self, x, u):
            return float(x[0])

    model = SimpleNamespace(element="T3",
                            mesh=SimpleNamespace(triangles=np.array([[0, 1, 2]])),
                            actuated=lambda pre, ua: Scalar())
    monkeypatch.setattr(branch_switch, "selected_model", lambda *a, **k: model)
    monkeypatch.setattr(branch_switch, "HERE", tmp_path)
    base = tmp_path / "results"
    base.mkdir()
    np.savez_compressed(base / "preloaded_unit_ua5.npz", x=np.array([0.0]))
    ordinary_u = np.array([-0.6, -0.4])
    # If the explicit full resumed path were replaced by this canonical short
    # segment, the below-pitch check would have no valid state.
    np.savez_compressed(base / "actuated_unit_ua5.npz", control=ordinary_u[-1:],
                        x=(-2 * ordinary_u[-1:])[:, None])
    np.savez_compressed(base / "ordinary_full_for_finale_ua5.npz", control=ordinary_u,
                        x=(-2 * ordinary_u)[:, None])
    np.savez_compressed(base / "embedded_back_unit_ua5.npz", control=np.array([-0.48]),
                        x=np.array([[0.96]]))
    raw_u = np.array([-0.6, -0.55, -0.48, -0.4, -0.2, -0.15, -4 / 9])
    raw_x = (-2 * raw_u)[:, None]
    reaction = -4 * raw_u - 9 * raw_u ** 2
    suffix = "_branched" if complete_branch else "_branched_seg1"
    np.savez_compressed(base / f"actuated_unit_ua5{suffix}.npz",
                        control=raw_u, x=raw_x, reaction=reaction,
                        energy=0.5 * raw_x[:, 0] ** 2 + 2 * raw_x[:, 0] * raw_u - 3 * raw_u ** 3,
                        shear=raw_x[:, 0], grad_max=np.abs(raw_x[:, 0] + 2 * raw_u))
    pitch_field = "critical" if complete_branch else "pitch"
    (base / f"actuated_unit_ua5{suffix}.json").write_text(json.dumps(
        {pitch_field: {"un": -0.55}, "stitch_counts": [1, 1, 1, 4]}))
    args = SimpleNamespace(top_mode="shared", amplitude=-0.3, mesh=2.0,
                           local_size=0.8, element="T3", tag="unit", ua=5,
                           ordinary_path="ordinary_full_for_finale_ua5.npz",
                           complete_branch=complete_branch)
    branch_switch.finalize_branch(args)
    report = json.loads((base / "actuated_unit_ua5_branched_verified.json").read_text())
    assert report["force_peak_refinement"]["separation_control_mm"] == pytest.approx(-2 / 9, abs=1e-10)
    assert report["force_peak_refinement"]["force"] == pytest.approx(4 / 9, abs=1e-10)
    assert abs(report["zero_force_refinement"]["force_N"]) < 1e-10
    assert len(report["stability_events"]) == 5
    assert all(row["classification"] == "positive_definite_on_H_free"
               for row in report["stability_events"])
    with np.load(base / "actuated_unit_ua5_branched_verified.npz") as path:
        assert np.all(np.isfinite(path["x"]))
        assert path["x"].dtype == np.float64
        expected_energy = 0.5 * path["x"][:, 0] ** 2 + 2 * path["x"][:, 0] * path["control"] - 3 * path["control"] ** 3
        assert path["energy"] == pytest.approx(expected_energy, abs=1e-12)


def test_descending_zero_refinement_replaces_overshot_endpoint():
    import scipy.sparse as sp
    from branch_switch import _refine_descending_zero

    class Line:
        n_free = 1
        def _G(self, x, u):
            return np.array([x[0] + u])
        def grad_max(self, x, u):
            return float(np.max(np.abs(self._G(x, u))))
        def hessian(self, x, u):
            return sp.eye(1, format="csr")
        def mixed_derivative(self, x, u):
            return np.ones(1)
        def reaction(self, x, u):
            return 1.0 - u
        def energy_of(self, x, u):
            return 0.5 * x[0] ** 2 + x[0] * u + u - 0.5 * u ** 2
        def shear(self, x, u):
            return x[0]

    controls = np.array([0.4, 1.2])
    segment = dict(control=controls, x=-controls[:, None],
                   energy=np.zeros(2), grad_max=np.zeros(2), shear=-controls,
                   reaction=1.0 - controls, tangent=np.array([[-1.0, 1.0], [-1.0, 1.0]]),
                   arc_step=np.array([0.0, 0.8 * np.sqrt(2.0)]))
    result = _refine_descending_zero(Line(), segment)
    assert result["control"] == pytest.approx(1.0, abs=1e-12)
    assert abs(result["force"]) < 1e-12
    assert result["grad_max"] < 1e-12
    assert segment["control"][-1] == pytest.approx(1.0, abs=1e-12)
    assert segment["x"][-1, 0] == pytest.approx(-1.0, abs=1e-12)


def test_scan_uses_explicit_full_path_and_separate_preload_tag(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    import scan_actuated

    base = tmp_path / "results"
    base.mkdir()
    controls = np.array([0.0, 0.5, 1.5, 3.0])
    np.savez_compressed(base / "preloaded_base_ua5.npz", x=np.array([0.0]))
    np.savez_compressed(base / "resumed_ua5_full.npz", x=0.01 * np.arange(4.0)[:, None],
                        control=controls, energy=np.zeros(4), grad_max=np.zeros(4),
                        shear=np.zeros(4), reaction=controls)
    # This canonical segment intentionally lacks the starting prefix.
    np.savez_compressed(base / "actuated_analysis_ua5.npz", control=controls[-1:],
                        x=controls[-1:, None], energy=controls[-1:], grad_max=controls[-1:],
                        shear=controls[-1:], reaction=controls[-1:])
    system = SimpleNamespace(energy_of=lambda x, u: float(np.sum(x) + u),
                             grad_max=lambda x, u: 0.0)
    model = SimpleNamespace(element="T3", top_mode="shared", mu=0.1, lam=1.0, depth=40.0,
                            actuated=lambda x, ua: system)
    monkeypatch.setattr(scan_actuated, "selected_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(scan_actuated, "HERE", tmp_path)
    monkeypatch.setattr(scan_actuated, "lowest_modes", lambda *args, **kwargs: (
        np.array([1.0, 2.0]), np.ones((1, 2)), [-1.0, -1.0]))
    monkeypatch.setattr(sys, "argv", ["scan_actuated.py", "--ua", "5", "--tag", "analysis",
                                      "--preload-tag", "base", "--ordinary-path",
                                      "resumed_ua5_full.npz", "--every", "1"])
    scan_actuated.main()
    report = json.loads((base / "actuated_analysis_ua5_stability.json").read_text())
    assert report["inputs"]["ordinary_path"] == "resumed_ua5_full.npz"
    assert report["inputs"]["preload_path"] == "preloaded_base_ua5.npz"
    assert [row["index"] for row in report["states"]] == [0, 1, 2, 3]
    assert [row["un"] for row in report["states"]] == pytest.approx(controls)
    with np.load(base / "actuated_analysis_ua5_stability.npz") as modes:
        assert modes["un"] == pytest.approx(controls)


def test_analyze_saved_recovers_metrics_without_repeating_continuation(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import actuate

    base = tmp_path / "results"
    base.mkdir()
    controls = np.array([0.0, 0.5])
    values = dict(x=np.array([[0.0], [1.0]]), control=controls, energy=np.array([0.0, 0.25]),
                  grad_max=np.array([0.0, 1e-12]), shear=np.zeros(2), reaction=controls)
    np.savez_compressed(base / "preloaded_unit_ua5.npz", x=np.array([0.0]))
    np.savez_compressed(base / "actuated_unit_ua5.npz", **values)
    np.savez_compressed(base / "actuated_unit_ua5_checkpoint.npz", complete=True)
    model = SimpleNamespace(element="T3", seed_interpolation=None, top_mode="shared",
                            coordinates=lambda x, u: np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                            mesh=SimpleNamespace(triangles=np.array([[0, 1, 2]])),
                            actuated=lambda x, ua: SimpleNamespace())
    monkeypatch.setattr(actuate, "selected_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(actuate, "HERE", tmp_path)
    monkeypatch.setattr(actuate, "continue_curve", lambda *args, **kwargs: pytest.fail("continuation must not rerun"))
    import sys
    monkeypatch.setattr(sys, "argv", ["actuate.py", "--ua", "5", "--tag", "unit", "--analyze-saved"])
    actuate.main()
    report = json.loads((base / "actuated_unit_ua5.metrics.json").read_text())
    assert report["continuation"]["recovery"] == dict(source_npz="actuated_unit_ua5.npz", continuation_rerun=False)
    assert report["continuation"]["points"] == 2
    assert report["curve"]["area_to_force_limit_Nmm"] == pytest.approx(0.125)


def test_saved_compression_requires_clean_checkpoint_and_preserves_metadata(tmp_path):
    from convergence_case import saved_compression

    path = tmp_path / "curve.npz"
    checkpoint = tmp_path / "curve_checkpoint.npz"
    np.savez_compressed(checkpoint, complete=False)
    with pytest.raises(ValueError, match="incomplete compression checkpoint"):
        saved_compression(path, 1.0)
    np.savez_compressed(path, x=np.zeros((2, 1)), control=np.array([0.0, 1.1]),
                        energy=np.zeros(2), grad_max=np.array([0.0, 1e-11]),
                        shear=np.zeros(2), reaction=np.zeros(2))
    np.savez_compressed(checkpoint, complete=True)
    arrays, summary = saved_compression(path, 1.0)
    assert arrays["control"][-1] == pytest.approx(1.1)
    assert summary["max_grad"] == pytest.approx(1e-11)
    assert summary["control_stop_reached"] is True
    assert summary["recovery"] == dict(source_npz="curve.npz", continuation_rerun=False)


def test_complete_saved_compression_workflow_requests_both_preloads(tmp_path, monkeypatch):
    import convergence_case
    from types import SimpleNamespace
    import json
    import sys

    base = tmp_path / "results"
    base.mkdir()
    points = np.array([[-1.0, 0.0], [1.0, 0.0], [-1.0, 1.0], [1.0, 1.0]])
    model = SimpleNamespace(element="T3", mesh=SimpleNamespace(
        X0=points, n_nodes=4, triangles=np.array([[0, 1, 2]])),
        seed_interpolation=None, n_free=0,
        initial=lambda ua: np.zeros(0), coordinates=lambda x, ua: points)
    monkeypatch.setattr(convergence_case, "selected_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(convergence_case, "HERE", tmp_path)
    monkeypatch.setattr(convergence_case, "continue_curve", lambda *args, **kwargs: pytest.fail("must reuse saved path"))
    controls = np.array([3.9, 4.0, 4.1, 5.1])
    np.savez_compressed(base / "compression_unit.npz", x=np.zeros((4, 0)), control=controls,
                        energy=np.zeros(4), grad_max=np.zeros(4), shear=np.zeros(4), reaction=np.zeros(4))
    np.savez_compressed(base / "compression_unit_checkpoint.npz", complete=True)
    called = []

    def exact(model, path, ua, output, started, x0=None):
        called.append(ua)
        assert output.name == f"preloaded_unit_ua{ua:g}.npz"
        return dict(ua=ua, grad_max_N=0.0)

    monkeypatch.setattr(convergence_case, "exact_preload", exact)
    monkeypatch.setattr(sys, "argv", ["convergence_case.py", "--local-size", "0.8", "--element", "T3",
                                      "--preloads", "4", "5", "--tag", "unit", "--use-saved-path"])
    convergence_case.main()
    report = json.loads((base / "convergence_unit.json").read_text())
    assert called == [4.0, 5.0]
    assert [row["ua"] for row in report["states"]] == [4.0, 5.0]
    assert report["continuation"]["recovery"]["continuation_rerun"] is False


def test_continuation_resume_fold_zero_stop_and_double_checkpoint(tmp_path):
    """A known circle tests arc orientation without altering a physical model."""
    import sys
    from pathlib import Path
    import scipy.sparse as sp
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from mechanics import continue_curve

    class Circle:
        n_free = 1

        def _G(self, x, u):
            return np.array([x[0] ** 2 + u ** 2 - 1.0])

        def hessian(self, x, u):
            return sp.csr_matrix([[2.0 * x[0]]])

        def mixed_derivative(self, x, u):
            return np.array([2.0 * u])

        def energy_of(self, x, u):
            return 0.5 * (x[0] ** 2 + u ** 2)

        def grad_max(self, x, u):
            return float(np.max(np.abs(self._G(x, u))))

        def shear(self, x, u):
            return x[0]

        def reaction(self, x, u):
            return u

    path = tmp_path / "circle.npz"
    arrays, summary = continue_curve(
        Circle(), np.array([0.5]), np.sqrt(0.75), kind="actuated", stop_control=2.0,
        output=path, ds=0.14, ds_max=0.21, max_steps=120, initial_tangent=[-1.0, 1.0],
        stop_at_reaction_zero=True)
    assert np.max(arrays["control"]) > 0.99  # passed through the control fold
    assert arrays["control"][-1] <= 0.0
    assert np.max(np.abs(arrays["x"][:, 0] ** 2 + arrays["control"] ** 2 - 1.0)) < 1e-12
    assert summary["force_zero_reached"] and not summary["control_stop_reached"]
    assert summary["terminal_stop_reached"] and summary["stop_reason"] == "reaction_zero"
    assert arrays["arc_step"][0] == 0.0
    assert len(arrays["arc_step"]) == len(arrays["control"])
    assert np.all(arrays["arc_step"][1:] > 0.0)
    previous = np.concatenate([arrays["x"][-2], [arrays["control"][-2]]])
    last = np.concatenate([arrays["x"][-1], [arrays["control"][-1]]])
    # For this one-variable system both coordinate scales are one, so the
    # returned old tangent's projection is exactly the accepted arc step.
    assert np.dot(last - previous, arrays["tangent"][-2]) == pytest.approx(
        arrays["arc_step"][-1], abs=1e-7)
    with np.load(tmp_path / "circle_checkpoint.npz") as checkpoint:
        assert checkpoint["x"].dtype == np.float64 and checkpoint["tangent"].dtype == np.float64
        assert np.array_equal(checkpoint["arc_step"], arrays["arc_step"])
        assert bool(checkpoint["complete"])

    _, timed = continue_curve(
        Circle(), np.array([0.5]), np.sqrt(0.75), kind="actuated", stop_control=2.0,
        output=tmp_path / "time_stop.npz", ds=0.14, ds_max=0.21, max_steps=120,
        initial_tangent=[-1.0, 1.0], max_seconds=0.0, stop_at_reaction_zero=True)
    assert timed["points"] == 2
    assert timed["time_limit_reached"] and not timed["force_zero_reached"]
    assert timed["terminal_stop_reached"] and timed["stop_reason"] == "time_seconds"

    _, control_stop = continue_curve(
        Circle(), np.array([0.5]), np.sqrt(0.75), kind="actuated", stop_control=0.95,
        output=tmp_path / "control_stop.npz", ds=0.14, ds_max=0.21, max_steps=20,
        initial_tangent=[-1.0, 1.0])
    assert control_stop["control_stop_reached"] and not control_stop["force_zero_reached"]
    import json
    assert json.loads((tmp_path / "control_stop.json").read_text())["terminal_stop_reached"] is True


def test_local_observed_continuation_preserves_shared_arithmetic():
    """The example observer must not change the shared Riks iteration."""
    import sys
    from pathlib import Path
    from reconfig.arclength import follow_sparse as shared_follow
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from observed_arclength import follow_sparse as observed_follow

    def residual(z):
        return np.array([z[0] ** 2 + z[1] - 1.0])

    def jacobian(z):
        import scipy.sparse as sp
        return sp.csr_matrix([[2.0 * z[0], 1.0]])

    start, direction = np.array([0.0, 1.0]), np.array([1.0, 0.0])
    baseline = shared_follow(residual, jacobian, start, direction, ds=0.1, max_steps=3)
    observed = []
    local = observed_follow(residual, jacobian, start, direction, ds=0.1, max_steps=3,
                            accepted_step=lambda z, t, h: observed.append((z.copy(), t.copy(), h)))
    np.testing.assert_array_equal(local.z, baseline.z)
    np.testing.assert_array_equal(local.t, baseline.t)
    assert local.n_residual == baseline.n_residual
    assert local.n_jacobian == baseline.n_jacobian
    assert local.newton_iterations == baseline.newton_iterations
    assert local.converged == baseline.converged and local.message == baseline.message
    np.testing.assert_array_equal([row[0] for row in observed], local.z[1:])
    np.testing.assert_array_equal([row[1] for row in observed], local.t[1:])
    assert local.arc_steps == [row[2] for row in observed]


def test_resume_backward_preserves_prefix_and_distinguishes_partial_stop(tmp_path, monkeypatch):
    """A clean time boundary is resumable, but it is not a closed pitch stitch."""
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    import branch_switch

    class Circle:
        n_free = 1

        def actuated(self, x, ua):
            return self

        def _G(self, x, u):
            return np.array([x[0] ** 2 + u ** 2 - 1.0])

        def hessian(self, x, u):
            import scipy.sparse as sp
            return sp.csr_matrix([[2.0 * x[0]]])

        def mixed_derivative(self, x, u):
            return np.array([2.0 * u])

        def energy_of(self, x, u):
            return 0.5 * (x[0] ** 2 + u ** 2)

        def grad_max(self, x, u):
            return float(np.max(np.abs(self._G(x, u))))

        def shear(self, x, u):
            return x[0]

        def reaction(self, x, u):
            return u

    critical = np.sqrt(0.75)
    base = tmp_path / "results"
    base.mkdir()
    tag = "unit_ua4"
    (base / f"embedded_bifurcation_{tag}.json").write_text(json.dumps(dict(
        ua=4.0, un=critical, local_size_mm=0.8, seed_amplitude_mm=-0.3)))
    np.savez_compressed(base / f"preloaded_{tag}.npz", x=np.zeros(1))
    x = np.array([[0.15], [0.2]])
    controls = np.sqrt(1.0 - x[:, 0] ** 2)
    # The original shear launch is backward row zero, even after resuming.
    np.savez_compressed(base / f"embedded_branch_start_{tag}.npz",
                        x=x[0].copy(), un=controls[0])
    tangent = np.array([[0.0, 0.0], [controls[-1], -x[-1, 0]]])
    checkpoint = base / f"embedded_back_{tag}_checkpoint.npz"
    np.savez_compressed(checkpoint, x=x, control=controls, energy=np.full(2, 0.5),
                        grad_max=np.zeros(2), shear=x[:, 0], reaction=controls,
                        tangent=tangent, arc_step=np.array([0.0, 0.03]),
                        coordinate_precision=np.array("float64"), kind=np.array("actuated"),
                        complete=np.array(False))
    args = SimpleNamespace(top_mode="shared", amplitude=-0.3, mesh=2.0,
                           local_size=0.8, element="T3", ua=4.0, tag="unit",
                           max_seconds=0.0, back_tolerance=1e-4)
    monkeypatch.setattr(branch_switch, "HERE", tmp_path)
    monkeypatch.setattr(branch_switch, "selected_model", lambda *a, **k: Circle())

    branch_switch.resume_backward(args)
    first = json.loads((base / f"embedded_back_{tag}.json").read_text())
    with np.load(checkpoint) as data:
        assert not bool(data["complete"])
        first_points = len(data["control"])
        assert data["control"][-1] < controls[-1]
        assert first_points == 3
    assert not first["complete"]
    assert first["recovery"]["source_points"] == 2

    args.max_seconds = 10.0
    branch_switch.resume_backward(args)
    second = json.loads((base / f"embedded_back_{tag}.json").read_text())
    assert second["complete"] and second["recovery"]["source_points"] == first_points
    assert second["recovery"]["new_points"] > 0
    assert critical - args.back_tolerance <= second["minimum_control"] <= critical + args.back_tolerance
    assert second["control_refinement"]["control"] == pytest.approx(critical + args.back_tolerance)
    assert second["control_refinement"]["grad_max"] <= 1e-8
    with np.load(base / f"embedded_back_{tag}.npz") as data:
        assert data["x"].dtype == np.float64
        assert len(data["control"]) > first_points
        assert data["control"][-1] == pytest.approx(critical + args.back_tolerance, abs=1e-10)
        assert data["tangent"][-1, -1] < 0.0
        assert np.all(np.diff(data["control"]) < 1e-8)
        np.testing.assert_allclose(data["x"][:, 0] ** 2 + data["control"] ** 2, 1.0,
                                   rtol=0.0, atol=1e-11)
    with np.load(base / f"embedded_back_{tag}_pre_resume_checkpoint.npz") as preserved:
        np.testing.assert_array_equal(preserved["x"], x)
        np.testing.assert_array_equal(preserved["control"], controls)
        np.testing.assert_array_equal(preserved["tangent"], tangent)
        assert not bool(preserved["complete"])

    forward_checkpoint = base / f"embedded_forward_{tag}_checkpoint.npz"
    assert not forward_checkpoint.exists()
    with np.load(base / f"embedded_back_{tag}.npz") as back:
        branch_switch._initialize_forward_checkpoint(
            Circle(), forward_checkpoint, base / f"embedded_branch_start_{tag}.npz", back, second)
    with np.load(forward_checkpoint) as forward:
        assert forward["x"].dtype == np.float64
        np.testing.assert_array_equal(forward["x"], x[:1])
        np.testing.assert_array_equal(forward["control"], controls[:1])
        np.testing.assert_array_equal(forward["tangent"], np.array([[0.0, 1.0]]))
        assert forward["grad_max"][0] <= 1e-8
        assert not bool(forward["complete"])
        assert str(forward["kind"]) == "actuated"

    # Actual forward recovery persists every accepted observer interval. The
    # tiny circle is a deterministic numerical fixture, not a fitted target.
    np.savez_compressed(base / f"embedded_bifurcation_{tag}.npz",
                        x=np.array([np.sqrt(1.0 - critical ** 2)]))
    ordinary_controls = np.array([critical - 0.15, critical - 0.05])
    ordinary_x = np.sqrt(1.0 - ordinary_controls ** 2)[:, None]
    np.savez_compressed(base / f"actuated_{tag}.npz", x=ordinary_x,
                        control=ordinary_controls, energy=np.full(2, 0.5),
                        grad_max=np.zeros(2), shear=ordinary_x[:, 0],
                        reaction=ordinary_controls)
    Circle.element = "T3"
    Circle.top_mode = "shared"
    args.stop = 1.5
    args.max_seconds = 0.0
    branch_switch.resume_forward(args)
    forward_output = base / f"embedded_forward_{tag}_seg1.npz"
    forward_observer = base / f"embedded_forward_{tag}_seg1_checkpoint.npz"
    forward_report_path = base / f"actuated_{tag}_branched_seg1.json"
    first_report = json.loads(forward_report_path.read_text())
    assert first_report["resume"]["checkpoint"]["total_points"] == 2
    assert not first_report["resume"]["checkpoint"]["complete"]
    with np.load(forward_checkpoint) as saved, np.load(forward_output) as raw:
        assert len(saved["control"]) == 2 and not bool(saved["complete"])
        np.testing.assert_array_equal(saved["x"][0], x[0])
        np.testing.assert_array_equal(saved["tangent"][0], np.array([0.0, 1.0]))
        np.testing.assert_array_equal(saved["x"][1:], raw["x"][1:])
        np.testing.assert_array_equal(saved["control"][1:], raw["control"][1:])
        np.testing.assert_array_equal(saved["arc_step"][1:], raw["arc_step"][1:])
    old_raw_bytes = {path: path.read_bytes()
                     for path in (forward_output, forward_observer,
                                  forward_output.with_suffix(".json"),
                                  base / f"actuated_{tag}_branched_seg1.npz",
                                  forward_report_path)}
    with np.load(forward_output) as raw:
        next_control = float(raw["control"][-1])

    # Reproduce the earlier one-point-canonical/orphaned-segment mismatch.
    # Recovery must start at that segment's actual last equilibrium, not redo
    # its initial branch point, while preserving all four original files.
    with np.load(base / f"embedded_back_{tag}.npz") as back:
        branch_switch._initialize_forward_checkpoint(
            Circle(), forward_checkpoint, base / f"embedded_branch_start_{tag}.npz", back, second)
    source_checkpoint_bytes = forward_checkpoint.read_bytes()
    polish_controls = []
    real_stationary = branch_switch.stationary

    def record_restart(system, x, un, **kwargs):
        polish_controls.append(float(un))
        return real_stationary(system, x, un, **kwargs)

    monkeypatch.setattr(branch_switch, "stationary", record_restart)
    branch_switch.resume_forward(args)
    report = json.loads(forward_report_path.read_text())
    assert polish_controls[0] == next_control
    assert report["resume"]["recovery"]["source_points"] == 1
    assert report["resume"]["recovery"]["segment_points"] == 2
    assert report["resume"]["checkpoint"]["source_points"] == 2
    assert report["resume"]["polish"]["iterations"] == 0
    recovery = report["resume"]["recovery"]
    assert (base / recovery["archives"][0]).read_bytes() == source_checkpoint_bytes
    for path in old_raw_bytes:
        archive = path.with_name(path.stem + "_pre_recovery" + path.suffix)
        assert archive.name in recovery["archives"]
        assert archive.read_bytes() == old_raw_bytes[path]
    with np.load(forward_checkpoint) as saved:
        assert len(saved["control"]) == 3 and not bool(saved["complete"])
        assert str(saved["last_segment_stop_reason"]) == "time_seconds"
        np.testing.assert_array_equal(saved["x"][0], x[0])
        np.testing.assert_array_equal(saved["tangent"][0], np.array([0.0, 1.0]))
        assert saved["control"][-2] == next_control
        assert saved["control"][-1] != next_control


def test_saved_pitch_launch_converges_and_rejects_nonstationary(tmp_path, monkeypatch):
    """A saved pitch supplies a mode seed, never a license to accept nonzero residual."""
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    import branch_switch

    class Circle:
        n_free = 1

        def actuated(self, x, ua):
            return self

        def _G(self, x, u):
            return np.array([x[0] ** 2 + u ** 2 - 1.0])

        def hessian(self, x, u):
            import scipy.sparse as sp
            return sp.csr_matrix([[2.0 * x[0]]])

        def mixed_derivative(self, x, u):
            return np.array([2.0 * u])

        def energy_of(self, x, u):
            return 0.5 * (x[0] ** 2 + u ** 2)

        def grad_max(self, x, u):
            return float(np.max(np.abs(self._G(x, u))))

        def shear(self, x, u):
            return x[0]

        def reaction(self, x, u):
            return u

        def coordinates(self, x, u):
            return np.asarray(x).reshape(-1, 1)

    monkeypatch.setattr(branch_switch, "selected_model", lambda *a, **k: Circle())
    monkeypatch.setattr(branch_switch, "lowest_modes", lambda system, x, u: (
        np.array([2.0, 3.0]), np.array([[1.0, 0.0]]), [-1.0, -1.0]))
    critical_control = 0.5
    critical_x = np.array([np.sqrt(0.75)])

    def prepare(label):
        directory = tmp_path / label / "results"
        directory.mkdir(parents=True)
        stem = f"{label}_ua4"
        critical = directory / f"embedded_bifurcation_{stem}.npz"
        np.savez_compressed(critical, x=critical_x, un=critical_control,
                            reduced_modes=np.array([[1.0, 0.0]]),
                            eigenvalues=np.array([1e-11, 1e-3]))
        critical.with_suffix(".json").write_text(json.dumps(dict(
            ua=4.0, un=critical_control, local_size_mm=0.5,
            seed_amplitude_mm=-0.3, force_N=critical_control)))
        np.savez_compressed(directory / "preloaded_base_ua4.npz", x=critical_x)
        control = np.array([0.4, 0.6])
        np.savez_compressed(directory / f"actuated_{stem}_full.npz",
                            x=np.sqrt(1.0 - control ** 2)[:, None], control=control,
                            energy=0.5 * control ** 2, grad_max=np.zeros(2),
                            shear=np.zeros(2), reaction=control)
        args = SimpleNamespace(top_mode="shared", amplitude=-0.3, mesh=2.0,
                               local_size=0.5, element="T6", ua=4.0, tag=label,
                               preload_tag="base", ordinary_path=f"actuated_{stem}_full.npz",
                               launch_offset=0.05, launch_amplitude=0.15,
                               launch_report_tag="direct0p15")
        return directory, critical, args

    base, critical, args = prepare("accepted")
    monkeypatch.setattr(branch_switch, "HERE", tmp_path / "accepted")
    original_archive = critical.read_bytes()
    report = branch_switch.resume_launch(args)
    assert report["accepted_branch_start"] is True
    assert report["branch"]["grad_max"] <= 2e-12
    assert report["branch"]["un"] == pytest.approx(0.55)
    assert report["branch"]["shear"] > 1e-4
    assert report["branch"]["un"] ** 2 + report["branch"]["shear"] ** 2 == pytest.approx(1.0, abs=2e-12)
    assert critical.read_bytes() == original_archive
    with np.load(base / "embedded_launch_attempt_accepted_ua4_direct0p15.npz") as launch:
        assert bool(launch["complete"])
        assert launch["x"].dtype == np.float64
        np.testing.assert_allclose(launch["x_seed"] - launch["symmetric_x"],
                                   0.15 * launch["direction"], rtol=0.0, atol=1e-15)
        assert launch["control"] == pytest.approx(args.launch_offset + critical_control)
    assert (base / "embedded_branch_start_accepted_ua4.npz").is_file()

    base, _, bad_args = prepare("rejected")
    monkeypatch.setattr(branch_switch, "HERE", tmp_path / "rejected")
    real_stationary = branch_switch.stationary
    calls = []

    def failed_launch(system, x0, control, **kwargs):
        calls.append(float(control))
        if len(calls) == 1:
            return real_stationary(system, x0, control, **kwargs)
        return np.asarray(x0).copy(), dict(converged=False, iterations=0,
                                         grad_max=1.0, history=[1.0])

    monkeypatch.setattr(branch_switch, "stationary", failed_launch)
    with pytest.raises(RuntimeError, match="stationarity"):
        branch_switch.resume_launch(bad_args)
    report = json.loads((base / "embedded_launch_attempt_rejected_ua4_direct0p15.json").read_text())
    assert report["accepted_branch_start"] is False
    assert report["newton"]["converged"] is False
    assert report["max_grad_N"] > 2e-8
    with np.load(base / "embedded_launch_attempt_rejected_ua4_direct0p15.npz") as launch:
        assert not bool(launch["complete"])
        assert str(launch["state"]) == "unconverged_equilibrium"
    assert not (base / "embedded_branch_start_rejected_ua4.npz").exists()

    base, _, mapped_args = prepare("mapped")
    monkeypatch.setattr(branch_switch, "HERE", tmp_path / "mapped")
    monkeypatch.setattr(branch_switch, "stationary", real_stationary)
    mapped_args.launch_report_tag = "coarse0p8"
    external_x = critical_x + 0.05
    mapped_seed = base / "mapped_seed_mapped_ua4_from_coarse.npz"
    np.savez_compressed(mapped_seed, x_seed=external_x,
                        control=np.array(0.55), target_ua=np.array(4.0),
                        source_control=np.array(2.715), source_index=np.array(138),
                        source_sha256=np.array("fixture-source"),
                        candidate_valid=np.array(True))
    mapped_args.launch_seed_path = str(mapped_seed)
    report = branch_switch.resume_launch(mapped_args)
    assert report["accepted_branch_start"] is True
    assert report["launch_amplitude_mm"] is None
    assert report["mapped_seed_path"] == mapped_seed.name
    assert report["fundamental_solve"]["converged"] is True
    assert report["newton"]["converged"] is True
    with np.load(base / "embedded_launch_attempt_mapped_ua4_coarse0p8.npz") as launch:
        np.testing.assert_array_equal(launch["x_seed"], external_x)
        assert bool(launch["complete"])
        assert str(launch["state"]) == "accepted_branch_start"
    assert (base / "embedded_branch_start_mapped_ua4.npz").is_file()

    base, _, polarised_args = prepare("polarised")
    monkeypatch.setattr(branch_switch, "HERE", tmp_path / "polarised")
    monkeypatch.setattr(Circle, "shear", lambda self, x, u: 0.0)
    with pytest.raises(RuntimeError, match="positive-shear"):
        branch_switch.resume_launch(polarised_args)
    report = json.loads(
        (base / "embedded_launch_attempt_polarised_ua4_direct0p15.json").read_text())
    assert report["newton"]["converged"] is True
    assert report["accepted_branch_start"] is False
    assert abs(report["branch"]["shear"]) <= 1e-4
    with np.load(base / "embedded_launch_attempt_polarised_ua4_direct0p15.npz") as launch:
        assert not bool(launch["complete"])
        assert str(launch["state"]) == "rejected_launch"
    assert not (base / "embedded_branch_start_polarised_ua4.npz").exists()

    base, critical, init_args = prepare("bootstrap")
    monkeypatch.setattr(branch_switch, "HERE", tmp_path / "bootstrap")
    monkeypatch.setattr(Circle, "shear", lambda self, x, u: x[0])
    init_args.max_seconds = 60.0
    init_args.back_tolerance = 1e-4
    source_x = np.array([np.sqrt(1.0 - 0.55 ** 2)])
    launch_path = base / "embedded_branch_start_bootstrap_ua4.npz"
    np.savez_compressed(launch_path, x=source_x, un=0.55,
                        eigenvalues=np.array([2.0 * source_x[0]]))
    original_launch = launch_path.read_bytes()
    original_critical = critical.read_bytes()
    report = branch_switch.initialize_backward(init_args)
    assert report["complete"] is False
    assert report["points"] == 2
    assert report["initialization"]["one_accepted_backward_step"] is True
    assert launch_path.read_bytes() == original_launch
    assert critical.read_bytes() == original_critical
    checkpoint_path = base / "embedded_back_bootstrap_ua4_checkpoint.npz"
    with np.load(checkpoint_path) as checkpoint:
        assert checkpoint["x"].shape == (2, 1)
        assert checkpoint["tangent"].shape == (2, 2)
        assert checkpoint["x"].dtype == np.float64
        assert str(checkpoint["coordinate_precision"]) == "float64"
        assert str(checkpoint["kind"]) == "actuated"
        assert not bool(checkpoint["complete"])
        np.testing.assert_array_equal(checkpoint["x"][0], source_x)
        assert float(checkpoint["control"][0]) == 0.55
        assert float(checkpoint["control"][1]) < 0.55
        assert float(np.min(checkpoint["control"])) >= 0.5 - init_args.back_tolerance
        assert float(np.max(checkpoint["grad_max"])) <= 1e-8
        for key in ("x", "control", "energy", "grad_max", "shear", "reaction",
                    "tangent", "arc_step"):
            assert np.all(np.isfinite(checkpoint[key]))
    with pytest.raises(FileExistsError, match="preserve an existing backward artifact"):
        branch_switch.initialize_backward(init_args)

    # Simulate the earlier failed handoff: the raw output lost its bit-exact
    # source during normalization, but the accepted-step observer kept it.
    base, critical, raw_args = prepare("raw_bootstrap")
    monkeypatch.setattr(branch_switch, "HERE", tmp_path / "raw_bootstrap")
    raw_args.max_seconds = 60.0
    raw_args.back_tolerance = 1e-4
    launch_path = base / "embedded_branch_start_raw_bootstrap_ua4.npz"
    np.savez_compressed(launch_path, x=source_x, un=0.55,
                        eigenvalues=np.array([2.0 * source_x[0]]))
    original_launch = launch_path.read_bytes()
    original_critical = critical.read_bytes()
    real_continue = branch_switch.continue_curve

    def roundtrip_failed_start(system, x0, control0, **kwargs):
        segment, continuation = real_continue(system, x0, control0, **kwargs)
        segment["x"][0] = np.nextafter(segment["x"][0], 0.0)
        with np.load(kwargs["output"]) as raw:
            arrays = {key: raw[key].copy() for key in raw.files}
        arrays["x"] = segment["x"].copy()
        np.savez_compressed(kwargs["output"], **arrays)
        return segment, continuation

    monkeypatch.setattr(branch_switch, "continue_curve", roundtrip_failed_start)
    with pytest.raises(RuntimeError, match="exact scaled representation"):
        branch_switch.initialize_backward(raw_args)
    stem = "raw_bootstrap_ua4"
    raw_paths = [base / f"embedded_back_{stem}.npz",
                 base / f"embedded_back_{stem}_checkpoint.npz",
                 base / f"embedded_back_{stem}.json"]
    original_raw = {path.name: path.read_bytes() for path in raw_paths}
    with np.load(raw_paths[0]) as raw:
        assert float(raw["control"][0]) == 0.55
        raw_last_x = raw["x"][-1].copy()
        assert not np.array_equal(raw["x"][0], source_x)

    def unexpected_continuation(*args, **kwargs):
        raise AssertionError("recovery must not repeat one-step continuation or Newton solves")

    monkeypatch.setattr(branch_switch, "continue_curve", unexpected_continuation)
    report = branch_switch.initialize_backward(raw_args)
    assert report["complete"] is False
    assert report["points"] == 2
    recovered = report["initialization"]["raw_one_step_recovery"]
    assert recovered["repeated_continuation"] is False
    assert recovered["accepted_step_observer_start_bit_exact"] is True
    for original_name, archive_name in zip(original_raw, recovered["archives"]):
        assert (base / archive_name).read_bytes() == original_raw[original_name]
    with np.load(raw_paths[0]) as canonical, np.load(raw_paths[1]) as checkpoint:
        np.testing.assert_array_equal(canonical["x"][0], source_x)
        np.testing.assert_array_equal(canonical["x"][-1], raw_last_x)
        np.testing.assert_array_equal(checkpoint["x"][0], source_x)
        np.testing.assert_array_equal(checkpoint["x"][-1], raw_last_x)
        assert float(np.max(canonical["grad_max"])) <= 1e-8
        assert canonical["x"].dtype == np.float64
        assert canonical["tangent"].shape == (2, 2)
        assert str(checkpoint["coordinate_precision"]) == "float64"
        assert not bool(checkpoint["complete"])
    assert launch_path.read_bytes() == original_launch
    assert critical.read_bytes() == original_critical
    with pytest.raises(FileExistsError, match="preserve an existing backward artifact"):
        branch_switch.initialize_backward(raw_args)


def test_nearest_displacement_transfer_preserves_seed_units():
    """The geometry-only transfer copies displacements, not source forces or controls."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from branch_switch import _nearest_displacement_seed

    reference = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    deformed = reference + np.array([0.2, -0.4])
    offsets = np.array([[0.001, 0.0], [-0.001, 0.0], [0.0, 0.001], [0.0, -0.001]])
    target = reference + offsets
    transferred, maximum_distance = _nearest_displacement_seed(reference, deformed, target)
    np.testing.assert_allclose(transferred, target + np.array([0.2, -0.4]),
                               rtol=0.0, atol=1e-15)
    assert transferred.dtype == np.float64
    assert maximum_distance == pytest.approx(0.001)
    with pytest.raises(ValueError, match="finite coordinates"):
        _nearest_displacement_seed(reference, deformed + np.nan, target)


def test_quadratic_displacement_transfer_reproduces_p2_and_marks_projection():
    """A T6 field is continuous; projecting an outside point is labelled, not hidden."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from branch_switch import _quadratic_displacement_seed

    reference = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
                          [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])
    mesh = SimpleNamespace(X0=reference, triangles=np.array([[0, 1, 2, 3, 4, 5]]))
    deformed = reference + np.column_stack([reference[:, 0] * reference[:, 1],
                                             reference[:, 0] ** 2])
    target = np.array([[0.2, 0.3], [0.5, 0.5], [0.2, 0.0], [0.6, 0.6]])
    transferred, maximum_gap, outside = _quadratic_displacement_seed(mesh, deformed, target)
    projected = target.copy()
    projected[-1] = [0.5, 0.5]
    expected = projected + np.column_stack([projected[:, 0] * projected[:, 1],
                                             projected[:, 0] ** 2])
    np.testing.assert_allclose(transferred, expected, rtol=0.0, atol=1e-14)
    assert outside == 1
    assert maximum_gap == pytest.approx(np.sqrt(0.02))
    assert transferred.dtype == np.float64

    reproduced, maximum_gap, outside = _quadratic_displacement_seed(mesh, deformed, reference)
    np.testing.assert_allclose(reproduced, deformed, rtol=0.0, atol=1e-14)
    assert outside == 0
    assert maximum_gap == 0.0


def test_unforced_counted_energy_and_quadratic_descent():
    """A known convex target checks released derivatives and actual counted calls."""
    import sys
    from pathlib import Path
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from free_landscape import CountedEnergy, minimize_side, unforced_energy

    target = np.array([0.25, -0.75])
    energy = lambda q: jnp.sum((q - target) ** 2)
    counted = CountedEnergy(energy)
    q = np.array([0.3, 0.1])
    assert float(counted(q)) == float(energy(q))
    before = counted.evaluations
    np.testing.assert_allclose(jax.grad(counted)(q), jax.grad(energy)(q), rtol=1e-13, atol=1e-13)
    assert counted.evaluations == before + 1
    before = counted.evaluations
    np.testing.assert_allclose(jax.vmap(counted)(np.stack([q, q + 0.1, q + 0.2])),
                               jax.vmap(energy)(np.stack([q, q + 0.1, q + 0.2])), rtol=1e-14, atol=1e-14)
    assert counted.evaluations == before + 3

    saddle = np.zeros(2)
    mode = np.array([-3.0, 4.0])
    start, endpoint, report = minimize_side(
        counted, saddle, mode, -1, kick_norm=0.05, gtol=1e-10, max_iter=40, max_step=0.02)
    np.testing.assert_allclose(start, saddle - 0.05 * mode / np.linalg.norm(mode), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(endpoint, target, rtol=0.0, atol=1e-9)
    assert report["converged"]
    assert report["maximum_full_unforced_gradient_N"] <= 1e-10
    assert report["algorithm_energy_gradient_evaluations"] >= report["iterations"] + 1
    assert report["start_norm_change"] == pytest.approx(0.05)
    assert report["distance_from_saddle"] == pytest.approx(np.linalg.norm(target))

    class ScalarSystem:
        def energy(self, x, un):
            return jnp.sum(x ** 2) + 2.0 * un ** 2

    scalar = unforced_energy(ScalarSystem())
    np.testing.assert_allclose(jax.grad(scalar)(np.array([0.3, 0.4])), np.array([0.6, 1.6]),
                               rtol=0.0, atol=1e-14)


def test_unforced_resume_retains_actual_costs_and_nonconvergence():
    """Resumption cannot erase cost/status; its latest endpoint is independently examined."""
    import sys
    from pathlib import Path
    import jax.numpy as jnp
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from free_landscape import (
        CountedEnergy, merge_minimization_report, relax_unforced,
    )

    counted = CountedEnergy(lambda q: jnp.sum((q - np.array([0.25, -0.75])) ** 2))
    start, first_end, first = relax_unforced(
        counted, np.array([4.0, -3.0]), gtol=1e-9, max_iter=1, max_step=0.02)
    assert first["iterations"] == 1 and not first["converged"]
    first["wall_seconds"] = 0.5
    second_start, second_end, second = relax_unforced(
        counted, first_end, gtol=1e-9, max_iter=1, max_step=0.02)
    second["wall_seconds"] = 0.25
    second["distance_from_saddle"] = float(np.linalg.norm(second_end))
    resumed = merge_minimization_report(first, second)
    # These really are capped-bearing endpoint reports, not synthetic convergence.
    assert not resumed["converged"] and resumed["convergence_status"] == 2
    assert resumed["iterations"] == first["iterations"] + second["iterations"] == 2
    assert resumed["algorithm_energy_gradient_evaluations"] == (
        first["algorithm_energy_gradient_evaluations"]
        + second["algorithm_energy_gradient_evaluations"])
    assert resumed["endpoint_q_sha256"] == second["endpoint_q_sha256"]
    assert resumed["start_q_sha256"] == first["start_q_sha256"]
    assert resumed["last_minimization"]["start_q_sha256"] == second["start_q_sha256"]
    assert resumed["resume_history"][-1]["fresh_optimizer_history"]
    assert resumed["resume_history"][-1]["input_endpoint_q_sha256"] == first["endpoint_q_sha256"]
    assert resumed["wall_seconds"] == pytest.approx(0.75)
    np.testing.assert_array_equal(second_start, first_end)


def test_unforced_resume_loader_preserves_exact_saved_chain(tmp_path):
    """Per-case optimizer settings need not be duplicated in global metadata."""
    import hashlib
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from free_landscape import load_resumptions

    q0 = np.array([0.1, 0.2], dtype=np.float64)
    source = tmp_path / "saddle.npz"
    source.write_bytes(b"fixture-source-identity")
    previous = tmp_path / "descent.npz"
    physical = dict(
        ua_mm=4.0, tag="fixture", element="T6", local_size_mm=0.8,
        seed_amplitude_mm=-0.3, top_mode="shared", gtol_N=1e-9,
        maximum_step=0.02, kick_norm=0.05,
    )
    arrays = {"source_q": q0.copy()}
    cases = {}
    expected = {}
    for label, sign in (("negative_mode", -1), ("positive_mode", 1)):
        start = q0 + sign * 0.01
        endpoint = start + sign * 0.002
        arrays[f"{label}_start"] = start
        arrays[f"{label}_endpoint"] = endpoint
        cases[label] = dict(
            gtol_N=physical["gtol_N"], maximum_step=physical["maximum_step"],
            kick_norm=physical["kick_norm"], converged=False,
            endpoint_q_sha256=hashlib.sha256(endpoint.tobytes()).hexdigest(),
        )
        expected[label] = (start, endpoint)
    np.savez_compressed(previous, **arrays)
    metadata = {key: value for key, value in physical.items()
                if key not in ("gtol_N", "maximum_step", "kick_norm")}
    metadata.update(source=source.name, cases=cases,
                    saddle={"source_q_sha256": hashlib.sha256(q0.tobytes()).hexdigest()})
    previous.with_suffix(".json").write_text(json.dumps(metadata) + "\n")
    provenance, resumptions = load_resumptions(
        previous, tmp_path, q0, source, physical)
    assert provenance["input_sha256"] == hashlib.sha256(previous.read_bytes()).hexdigest()
    for label, (start, endpoint) in expected.items():
        np.testing.assert_array_equal(resumptions[label]["start"], start)
        np.testing.assert_array_equal(resumptions[label]["endpoint"], endpoint)
    wrong_settings = dict(physical, gtol_N=1e-8)
    with pytest.raises(ValueError, match="unchanged gtol_N"):
        load_resumptions(previous, tmp_path, q0, source, wrong_settings)
    wrong_q = q0.copy()
    wrong_q[0] += 1e-8
    with pytest.raises(ValueError, match="exact selected saddle"):
        load_resumptions(previous, tmp_path, wrong_q, source, physical)


def test_bounded_unforced_newton_and_rejected_geometry():
    """Local stationary search accepts any index, but never fabricates a valid step."""
    import sys
    from pathlib import Path
    import jax.numpy as jnp
    import scipy.sparse as sp
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "lattice_barrier"))
    from free_landscape import refine_stationary

    class QuadraticSystem:
        n_free = 2

        def energy_of(self, x, un):
            return float(0.5 * x[0] ** 2 - 0.25 * x[1] ** 2 + un ** 2)

        def _G(self, x, un):
            return jnp.array([x[0], -0.5 * x[1]])

        def _F(self, x, un):
            return 2.0 * un

        def released_hessian(self, x, un):
            return sp.diags([1.0, -0.5, 2.0], format="csc")

    system = QuadraticSystem()
    start = np.array([0.02, 0.03, 0.01])
    checkpoints = []
    endpoint, result = refine_stationary(
        system, start, lambda q: 1.0, gtol=1e-12, max_steps=3,
        checkpoint=lambda q, g, calls: checkpoints.append((q, g, calls)))
    np.testing.assert_allclose(endpoint, 0.0, rtol=0.0, atol=1e-12)
    assert result["converged"] and result["status"] == "converged"
    assert result["accepted_newton_steps"] == 1
    assert result["full_gradient_evaluations"] >= 3
    assert result["trace"][0]["trials"][0]["alpha"] == 1.0
    assert result["released"]["whole_negative_index_at_zero_shift"] == 1
    assert not result["qualified_local_minimum"]
    np.testing.assert_array_equal(checkpoints[-1][0], endpoint)
    assert result["maximum_full_unforced_gradient_N"] <= 1e-12

    bad_start = start.copy()
    failed_checks = []
    failed_end, failed = refine_stationary(
        system, bad_start, lambda q: float(np.array_equal(q, bad_start)),
        gtol=1e-12, max_steps=1, max_line_search=3,
        checkpoint=lambda q, g, calls: failed_checks.append(q))
    np.testing.assert_array_equal(failed_end, bad_start)
    assert not failed["converged"] and failed["status"] == "line_search_failed"
    assert failed["accepted_newton_steps"] == 0
    assert failed["hessian_factorization_attempts"] == 1
    assert failed["full_gradient_evaluations"] == 5  # initial, 3 rejected trials, final check
    assert failed["released"] is None and not failed["qualified_local_minimum"]
    assert len(failed_checks) == 1
    np.testing.assert_array_equal(failed_checks[0], bad_start)
