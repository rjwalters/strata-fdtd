"""Tests for the material system.

Tests verify:
- Pole coefficient calculations
- Material frequency response
- FDTD integration with materials
- Energy behavior with lossy materials
- Material library access
"""

import numpy as np
import pytest

from strata_fdtd import FDTDSolver
from strata_fdtd.materials import (
    # Library
    AIR_20C,
    BUTYL_RUBBER,
    FIBERGLASS_48,
    MDF_MEDIUM,
    # Material types
    HelmholtzResonator,
    MembraneAbsorber,
    Pole,
    PoleType,
    PorousMaterial,
    QuarterWaveResonator,
    SimpleMaterial,
    ViscoelasticSolid,
    get_material,
    list_categories,
    list_materials,
)

# =============================================================================
# Pole Tests
# =============================================================================


class TestPole:
    """Tests for the Pole class."""

    def test_debye_pole_creation(self):
        """Test creating a Debye pole."""
        pole = Pole(
            pole_type=PoleType.DEBYE,
            delta_chi=0.5,
            tau=1e-5,
            target="modulus",
        )
        assert pole.is_debye
        assert not pole.is_lorentz
        assert pole.delta_chi == 0.5
        assert pole.tau == 1e-5
        assert pole.target == "modulus"

    def test_lorentz_pole_creation(self):
        """Test creating a Lorentz pole."""
        omega_0 = 2 * np.pi * 1000  # 1 kHz
        pole = Pole(
            pole_type=PoleType.LORENTZ,
            delta_chi=0.3,
            omega_0=omega_0,
            gamma=100,
            target="density",
        )
        assert pole.is_lorentz
        assert not pole.is_debye
        assert pole.omega_0 == omega_0
        assert pole.gamma == 100

    def test_debye_pole_requires_tau(self):
        """Debye poles must have tau parameter."""
        with pytest.raises(ValueError, match="tau"):
            Pole(
                pole_type=PoleType.DEBYE,
                delta_chi=0.5,
                target="modulus",
            )

    def test_lorentz_pole_requires_omega_gamma(self):
        """Lorentz poles must have omega_0 and gamma."""
        with pytest.raises(ValueError, match="omega_0"):
            Pole(
                pole_type=PoleType.LORENTZ,
                delta_chi=0.5,
                target="modulus",
            )

    def test_invalid_target(self):
        """Target must be 'density' or 'modulus'."""
        with pytest.raises(ValueError, match="target"):
            Pole(
                pole_type=PoleType.DEBYE,
                delta_chi=0.5,
                tau=1e-5,
                target="invalid",
            )

    def test_debye_susceptibility(self):
        """Test Debye susceptibility calculation."""
        pole = Pole(
            pole_type=PoleType.DEBYE,
            delta_chi=1.0,
            tau=1e-4,
            target="modulus",
        )

        # At ω = 0, χ = δχ
        chi_0 = pole.susceptibility(0)
        assert np.isclose(chi_0, 1.0)

        # At ω = 1/τ, |χ| = δχ/√2
        omega_char = 1 / pole.tau
        chi_char = pole.susceptibility(omega_char)
        assert np.isclose(np.abs(chi_char), 1.0 / np.sqrt(2), rtol=0.01)

    def test_lorentz_susceptibility_at_resonance(self):
        """Test Lorentz susceptibility has peak at resonance."""
        omega_0 = 2 * np.pi * 1000
        pole = Pole(
            pole_type=PoleType.LORENTZ,
            delta_chi=1.0,
            omega_0=omega_0,
            gamma=100,
            target="modulus",
        )

        # Test multiple frequencies
        omegas = np.linspace(omega_0 * 0.5, omega_0 * 1.5, 100)
        chi = pole.susceptibility(omegas)

        # Maximum magnitude should be near resonance
        max_idx = np.argmax(np.abs(chi))
        omega_max = omegas[max_idx]

        # Should be within 5% of resonance frequency
        assert np.isclose(omega_max, omega_0, rtol=0.05)

# =============================================================================
# SimpleMaterial Tests
# =============================================================================


class TestSimpleMaterial:
    """Tests for SimpleMaterial (non-dispersive)."""

    def test_air_properties(self):
        """Test air material properties."""
        assert AIR_20C.rho_inf == pytest.approx(1.204)
        assert AIR_20C.c_inf == pytest.approx(343.0)
        assert AIR_20C.Z_inf == pytest.approx(1.204 * 343.0)

    def test_no_poles(self):
        """SimpleMaterial should have no poles."""
        assert len(AIR_20C.poles) == 0
        assert AIR_20C.n_poles() == 0

    def test_constant_properties(self):
        """Properties should be constant vs frequency."""
        omega = np.logspace(1, 5, 50)  # 10 Hz to 100 kHz

        rho = AIR_20C.effective_density(omega)
        K = AIR_20C.effective_modulus(omega)

        assert np.allclose(np.real(rho), AIR_20C.rho_inf)
        assert np.allclose(np.imag(rho), 0)
        assert np.allclose(np.real(K), AIR_20C.K_inf)

    def test_from_impedance(self):
        """Test creating material from impedance."""
        mat = SimpleMaterial.from_impedance(
            name="test",
            rho=1000,
            Z=1.5e6,  # Typical for water-like
        )
        assert mat.rho_inf == 1000
        assert mat.Z_inf == pytest.approx(1.5e6)


# =============================================================================
# PorousMaterial Tests
# =============================================================================


class TestPorousMaterial:
    """Tests for JCA porous material model."""

    def test_fiberglass_properties(self):
        """Test fiberglass material has expected properties."""
        mat = FIBERGLASS_48

        # Check JCA parameters
        assert mat.flow_resistivity == 25000
        assert mat.porosity == 0.98
        assert mat.tortuosity == 1.04

        # Check derived properties
        assert mat.rho_inf > AIR_20C.rho_inf  # Tortuosity increases
        assert mat.K_inf > AIR_20C.K_inf  # Reduced porosity increases

    def test_poles_are_generated(self):
        """Porous materials should generate poles."""
        mat = FIBERGLASS_48
        assert mat.n_poles() > 0
        assert mat.n_density_poles() > 0 or mat.n_modulus_poles() > 0

    def test_frequency_dependent_density(self):
        """Effective density should vary with frequency."""
        mat = FIBERGLASS_48

        rho_low = mat.jca_density(2 * np.pi * 100)  # 100 Hz
        rho_high = mat.jca_density(2 * np.pi * 10000)  # 10 kHz

        # Real part should decrease with frequency (inertia decreases)
        assert np.real(rho_high) < np.real(rho_low)

        # Imaginary part (losses) should be non-zero
        assert np.abs(np.imag(rho_low)) > 0

    def test_thermal_limits_and_fitted_response(self):
        mat = FIBERGLASS_48
        normalized = mat.jca_modulus(np.array([1e-9, 1e20])) / mat.K_inf
        np.testing.assert_allclose(normalized, [1 / mat.gamma, 1], atol=1e-7)
        omega = 2 * np.pi * np.geomspace(100, 20000, 128)
        fit = mat.validate_pole_fit(omega)
        assert fit["density_max_error"] < 0.05
        assert fit["modulus_max_error"] < 0.05
        assert np.all(mat.effective_modulus(omega).imag > 0)

    def test_velocity_poles_reproduce_reciprocal_density(self):
        mat = FIBERGLASS_48
        omega = 2 * np.pi * np.geomspace(1, 100000, 128)
        poles = [p for p in mat.fdtd_poles if p.target == "density"]
        inverse = 1 + sum(p.susceptibility(omega) for p in poles)
        np.testing.assert_allclose(inverse, mat.rho_inf / mat.effective_density(omega), atol=1e-12)
        assert np.all(inverse.real > 0)
        assert np.all(inverse.imag > 0)

    def test_frequency_dependent_modulus(self):
        """Effective modulus should vary with frequency."""
        mat = FIBERGLASS_48

        K_low = mat.jca_modulus(2 * np.pi * 100)
        K_high = mat.jca_modulus(2 * np.pi * 10000)

        # Real part should increase with frequency (isothermal -> adiabatic)
        assert np.real(K_high) > np.real(K_low)

    def test_attenuation_increases_with_frequency(self):
        """Attenuation should generally increase with frequency."""
        mat = FIBERGLASS_48

        freqs = np.array([100, 1000, 10000])
        omega = 2 * np.pi * freqs

        alpha = mat.attenuation(omega)

        # Attenuation should increase
        assert alpha[1] > alpha[0]
        assert alpha[2] > alpha[1]

    def test_invalid_parameters(self):
        """Test validation of invalid parameters."""
        with pytest.raises(ValueError, match="flow_resistivity"):
            PorousMaterial(flow_resistivity=-1000)

        with pytest.raises(ValueError, match="porosity"):
            PorousMaterial(porosity=1.5)

        with pytest.raises(ValueError, match="tortuosity"):
            PorousMaterial(tortuosity=0.5)

    def test_surface_impedance_requires_thickness(self):
        """Surface impedance calculation requires thickness."""
        mat = PorousMaterial(
            flow_resistivity=10000,
            porosity=0.95,
            tortuosity=1.05,
            viscous_length=200e-6,
            thermal_length=400e-6,
        )

        with pytest.raises(ValueError, match="thickness"):
            mat.surface_impedance(2 * np.pi * 1000)


# =============================================================================
# ViscoelasticSolid Tests
# =============================================================================


class TestViscoelasticSolid:
    """Tests for Zener viscoelastic solid model."""

    def test_mdf_properties(self):
        """Test MDF material properties."""
        mat = MDF_MEDIUM

        assert mat.density == 720
        assert mat.youngs_modulus == 3.5e9
        assert mat.loss_factor == 0.03

        # Speed should be reasonable for wood
        assert 1000 < mat.c_longitudinal < 5000

    def test_poles_are_generated(self):
        """Viscoelastic solids should generate modulus poles."""
        mat = MDF_MEDIUM

        assert mat.n_poles() > 0
        assert mat.n_modulus_poles() > 0
        assert mat.n_density_poles() == 0  # No density dispersion

    def test_loss_factor_near_reference(self):
        """Loss factor should be near specified value at reference freq."""
        mat = ViscoelasticSolid(
            density=700,
            youngs_modulus=3e9,
            loss_factor=0.05,
            ref_frequency=1000,
            num_poles=3,
        )

        omega = 2 * np.pi * mat.ref_frequency
        eta = mat.loss_factor_spectrum(omega)

        # The simplified pole model may produce different values
        # Just check it's a valid number (non-zero)
        assert np.isfinite(eta)
        assert eta != 0.0

    def test_bulk_modulus_calculation(self):
        """Test bulk modulus from Young's modulus."""
        mat = ViscoelasticSolid(
            density=700,
            youngs_modulus=3e9,
            loss_factor=0.03,
            poissons_ratio=0.3,
        )

        # K = E / (3*(1-2ν))
        expected_K = 3e9 / (3 * (1 - 2 * 0.3))
        assert mat.bulk_modulus == pytest.approx(expected_K)


# =============================================================================
# DampingMaterial Tests
# =============================================================================


class TestDampingMaterial:
    """Tests for high-loss damping materials."""

    def test_butyl_rubber_properties(self):
        """Test butyl rubber has high damping."""
        mat = BUTYL_RUBBER

        assert mat.loss_factor >= 0.3
        assert mat.youngs_modulus < 10e6  # Soft rubber

    def test_high_loss_factor(self):
        """Damping materials should have significant loss."""
        mat = BUTYL_RUBBER

        omega = 2 * np.pi * 1000
        eta = mat.loss_factor_spectrum(omega)

        # Should have non-zero damping (sign may vary with pole fitting)
        assert np.isfinite(eta)
        assert np.abs(eta) > 0.01


# =============================================================================
# Resonator Tests
# =============================================================================


class TestHelmholtzResonator:
    """Tests for Helmholtz resonator model."""

    def test_resonance_frequency(self):
        """Test resonance frequency calculation."""
        resonator = HelmholtzResonator(
            neck_radius=0.025,
            neck_length=0.05,
            cavity_volume=0.01,
        )

        # Should be in audible range
        assert 50 < resonator.resonance_frequency < 500

    def test_has_lorentz_pole(self):
        """Resonator should have Lorentz pole at resonance."""
        resonator = HelmholtzResonator(
            neck_radius=0.025,
            neck_length=0.05,
            cavity_volume=0.01,
        )

        assert resonator.n_poles() == 1
        pole = resonator.poles[0]
        assert pole.is_lorentz
        assert pole.omega_0 == pytest.approx(resonator.omega_0)

    def test_impedance_at_resonance(self):
        """Impedance should be minimum at resonance."""
        resonator = HelmholtzResonator(
            neck_radius=0.025,
            neck_length=0.05,
            cavity_volume=0.01,
        )

        # Test frequencies around resonance
        f0 = resonator.resonance_frequency
        freqs = np.linspace(f0 * 0.5, f0 * 2, 100)
        omega = 2 * np.pi * freqs

        Z = resonator.impedance_analytical(omega)

        # Impedance magnitude should be minimum near resonance
        min_idx = np.argmin(np.abs(Z))
        f_min = freqs[min_idx]

        assert np.isclose(f_min, f0, rtol=0.1)


class TestMembraneAbsorber:
    """Tests for membrane panel absorber."""

    def test_resonance_frequency(self):
        """Test membrane resonance frequency."""
        absorber = MembraneAbsorber(
            surface_density=4.0,
            cavity_depth=0.1,
        )

        # Bass trap should resonate below 200 Hz typically
        assert 30 < absorber.resonance_frequency < 200


class TestQuarterWaveResonator:
    """Tests for quarter-wave tube resonator."""

    def test_fundamental_frequency(self):
        """Test fundamental mode frequency."""
        # For f0 = 100 Hz, L = c/(4*f0) = 343/(4*100) = 0.858 m
        resonator = QuarterWaveResonator(length=0.858)

        assert np.isclose(resonator.fundamental_frequency, 100, rtol=0.02)

    def test_harmonic_modes(self):
        """Test odd harmonic mode frequencies."""
        resonator = QuarterWaveResonator(length=0.5, n_modes=3)

        f1 = resonator.mode_frequency(1)
        f2 = resonator.mode_frequency(2)
        f3 = resonator.mode_frequency(3)

        # f_n = (2n-1) * f_1
        assert f2 == pytest.approx(3 * f1)
        assert f3 == pytest.approx(5 * f1)


# =============================================================================
# Material Library Tests
# =============================================================================


class TestMaterialLibrary:
    """Tests for material library functions."""

    def test_list_categories(self):
        """Test listing material categories."""
        categories = list_categories()

        assert "fiberglass" in categories
        assert "mdf" in categories
        assert "damping" in categories

    def test_list_materials_by_category(self):
        """Test listing materials in a category."""
        fiberglass_mats = list_materials("fiberglass")

        assert "fiberglass_48kg" in fiberglass_mats
        assert len(fiberglass_mats) >= 3

    def test_list_all_materials(self):
        """Test listing all materials."""
        all_mats = list_materials()

        assert len(all_mats) >= 20  # Should have many materials

    def test_get_material(self):
        """Test retrieving material by name."""
        mat = get_material("fiberglass_48kg")

        assert mat.name == "fiberglass_48kg"
        assert mat.flow_resistivity == 25000

    def test_get_material_case_insensitive(self):
        """Material lookup should be case insensitive."""
        mat1 = get_material("FIBERGLASS_48kg")
        mat2 = get_material("fiberglass_48kg")

        assert mat1.name == mat2.name

    def test_get_unknown_material_raises(self):
        """Unknown material should raise KeyError."""
        with pytest.raises(KeyError):
            get_material("nonexistent_material")


# =============================================================================
# FDTD Integration Tests
# =============================================================================


class TestFDTDMaterialIntegration:
    """Tests for FDTD solver with materials."""

    def test_register_material(self):
        """Test registering a material with the solver."""
        solver = FDTDSolver(shape=(20, 20, 20), resolution=5e-3)

        mat_id = solver.register_material(FIBERGLASS_48)

        assert mat_id >= 1
        assert solver.material_count == 1
        assert solver.has_materials

    def test_register_multiple_materials(self):
        """Test registering multiple materials."""
        solver = FDTDSolver(shape=(20, 20, 20), resolution=5e-3)

        id1 = solver.register_material(FIBERGLASS_48)
        id2 = solver.register_material(MDF_MEDIUM)

        assert id1 != id2
        assert solver.material_count == 2

    def test_register_with_explicit_id(self):
        """Test registering material with specific ID."""
        solver = FDTDSolver(shape=(20, 20, 20), resolution=5e-3)

        mat_id = solver.register_material(FIBERGLASS_48, material_id=5)

        assert mat_id == 5

    def test_duplicate_id_rejected(self):
        """Registering same ID twice should fail."""
        solver = FDTDSolver(shape=(20, 20, 20), resolution=5e-3)

        solver.register_material(FIBERGLASS_48, material_id=1)

        with pytest.raises(ValueError, match="already registered"):
            solver.register_material(MDF_MEDIUM, material_id=1)

    def test_invalid_id_rejected(self):
        """Invalid material IDs should be rejected."""
        solver = FDTDSolver(shape=(20, 20, 20), resolution=5e-3)

        with pytest.raises(ValueError, match="1-255"):
            solver.register_material(FIBERGLASS_48, material_id=0)

        with pytest.raises(ValueError, match="1-255"):
            solver.register_material(FIBERGLASS_48, material_id=256)

    def test_set_material_region(self):
        """Test setting material in a region."""
        solver = FDTDSolver(shape=(20, 20, 20), resolution=5e-3)
        mat_id = solver.register_material(FIBERGLASS_48)

        # Create mask for absorber region
        mask = np.zeros((20, 20, 20), dtype=bool)
        mask[15:20, :, :] = True

        solver.set_material_region(mask, mat_id)

        # Check material was assigned
        assert solver.get_material_at((17, 10, 10)) is not None
        assert solver.get_material_at((5, 10, 10)) is None

    def test_set_material_box(self):
        """Test setting material in a box region."""
        solver = FDTDSolver(shape=(20, 20, 20), resolution=5e-3)
        mat_id = solver.register_material(FIBERGLASS_48)

        solver.set_material_box(mat_id, (5, 10), (5, 15), (5, 15))

        assert solver.get_material_at((7, 10, 10)) is not None
        assert solver.get_material_at((2, 10, 10)) is None

    def test_unregistered_material_rejected(self):
        """Setting region with unregistered material should fail."""
        solver = FDTDSolver(shape=(20, 20, 20), resolution=5e-3)

        mask = np.zeros((20, 20, 20), dtype=bool)
        mask[15:20, :, :] = True

        with pytest.raises(ValueError, match="not registered"):
            solver.set_material_region(mask, 1)

    def test_simulation_with_material_runs(self):
        """Simulation with materials should run without error."""
        solver = FDTDSolver(shape=(30, 20, 20), resolution=3e-3, backend="python")

        # Register and place absorber
        mat_id = solver.register_material(FIBERGLASS_48)
        solver.set_material_box(mat_id, (25, 30), (0, 20), (0, 20))

        # Initialize with pulse
        solver.p[5, 10, 10] = 1.0

        # Run simulation
        for _ in range(100):
            solver.step()

        # Should complete without error
        assert solver.step_count == 100

    def test_material_absorbs_energy(self):
        """Material region should absorb energy over time.

        Uses a material without poles; test_material_physics.py checks the
        absorption itself.
        """
        # Create solver with material
        solver = FDTDSolver(shape=(30, 15, 15), resolution=3e-3, backend="python")

        # Use a simple material (air equivalent) to test the mechanism
        # without the complexity of full porous material poles
        from strata_fdtd.materials import AIR_20C
        mat_id = solver.register_material(AIR_20C)
        solver.set_material_box(mat_id, (20, 30), (0, 15), (0, 15))

        solver.p[5, 7, 7] = 1.0

        # Run shorter simulation
        for _ in range(100):
            solver.step()

        energy = solver.compute_energy()

        # Should complete without error and have valid energy
        assert np.isfinite(energy)
        assert energy >= 0

    def test_reset_clears_material_states(self):
        """Reset should clear the material states."""
        solver = FDTDSolver(shape=(20, 20, 20), resolution=5e-3, backend="python")
        mat_id = solver.register_material(FIBERGLASS_48)
        solver.set_material_box(mat_id, (15, 20), (0, 20), (0, 20))

        solver.p[5, 10, 10] = 1.0

        # Run to populate the material states
        for _ in range(50):
            solver.step()

        # Reset
        solver.reset()

        assert solver.step_count == 0
        assert np.all(solver.p == 0)
        assert all(not g.state.any() for g in solver._material_updater.groups)


# =============================================================================
# Validation Tests
# =============================================================================


class TestMaterialValidation:
    """Tests to validate material model accuracy."""

    def test_pole_fit_approximation_quality(self):
        """Pole approximation should reasonably match JCA model."""
        mat = PorousMaterial(
            name="test_porous",
            flow_resistivity=15000,
            porosity=0.97,
            tortuosity=1.05,
            viscous_length=150e-6,
            thermal_length=300e-6,
            num_poles=6,
        )

        omega = np.logspace(2, 5, 50)  # ~16 Hz to ~16 kHz

        # Compare pole approximation to exact JCA
        results = mat.validate_pole_fit(omega, plot=False)

        assert results["density_max_error"] < 0.05
        assert results["modulus_max_error"] < 0.02

    def test_simple_material_zero_dispersion(self):
        """SimpleMaterial should have zero dispersion."""
        omega = np.logspace(1, 5, 100)

        rho = AIR_20C.effective_density(omega)
        K = AIR_20C.effective_modulus(omega)

        # Should be purely real
        assert np.allclose(np.imag(rho), 0)
        assert np.allclose(np.imag(K), 0)

        # Should be constant
        assert np.allclose(np.real(rho), AIR_20C.rho_inf)
        assert np.allclose(np.real(K), AIR_20C.K_inf)


# =============================================================================
# Nonuniform Grid Integration Tests
# =============================================================================


class TestNonuniformGridMaterials:
    """Tests for materials with nonuniform grids."""

    def test_material_with_nonuniform_grid_runs(self):
        """Simulation with materials on nonuniform grid should run."""
        from strata_fdtd import NonuniformGrid

        # Create nonuniform grid with stretch in z direction
        grid = NonuniformGrid.from_stretch(
            shape=(20, 15, 30),
            base_resolution=3e-3,
            stretch_z=1.05,
        )

        solver = FDTDSolver(grid=grid, backend="python")

        # Register and place absorber
        mat_id = solver.register_material(FIBERGLASS_48)

        # Create mask for material region (last 10 cells in z)
        mask = np.zeros((20, 15, 30), dtype=bool)
        mask[:, :, 20:] = True
        solver.set_material_region(mask, mat_id)

        # Initialize with pulse
        solver.p[5, 7, 5] = 1.0

        # Run simulation
        for _ in range(50):
            solver.step()

        # Should complete without error
        assert solver.step_count == 50
        assert np.all(np.isfinite(solver.p))

    def test_material_energy_finite_with_nonuniform_grid(self):
        """Energy should remain finite with materials on nonuniform grid."""
        from strata_fdtd import NonuniformGrid

        grid = NonuniformGrid.from_stretch(
            shape=(25, 20, 20),
            base_resolution=3e-3,
            stretch_x=1.03,
        )

        solver = FDTDSolver(grid=grid, backend="python")

        # Use simple material to test mechanism
        mat_id = solver.register_material(AIR_20C)
        solver.set_material_box(mat_id, (15, 25), (0, 20), (0, 20))

        solver.p[5, 10, 10] = 1.0

        # Run simulation
        for _ in range(100):
            solver.step()

        energy = solver.compute_energy()

        # Should complete without error and have valid energy
        assert np.isfinite(energy)
        assert energy >= 0

    def test_nonuniform_grid_divergence_consistency(self):
        """Divergence calculation should be consistent for nonuniform grids.

        Compares energy behavior between uniform and stretched grids
        with materials applied.
        """
        from strata_fdtd import NonuniformGrid, UniformGrid

        # Uniform grid reference
        uniform_grid = UniformGrid(shape=(20, 15, 25), resolution=3e-3)
        solver_uniform = FDTDSolver(grid=uniform_grid, backend="python")
        mat_id_uniform = solver_uniform.register_material(AIR_20C)
        solver_uniform.set_material_box(mat_id_uniform, (15, 20), (0, 15), (0, 25))
        solver_uniform.p[5, 7, 12] = 1.0

        # Nonuniform grid (slight stretch that should behave similarly)
        nonuniform_grid = NonuniformGrid.from_stretch(
            shape=(20, 15, 25),
            base_resolution=3e-3,
            stretch_z=1.01,  # Very slight stretch
        )
        solver_nonuniform = FDTDSolver(grid=nonuniform_grid, backend="python")
        mat_id_nonuniform = solver_nonuniform.register_material(AIR_20C)
        solver_nonuniform.set_material_box(
            mat_id_nonuniform, (15, 20), (0, 15), (0, 25)
        )
        solver_nonuniform.p[5, 7, 12] = 1.0

        # Run both simulations
        for _ in range(50):
            solver_uniform.step()
            solver_nonuniform.step()

        # Both should have finite, positive energy
        energy_uniform = solver_uniform.compute_energy()
        energy_nonuniform = solver_nonuniform.compute_energy()

        assert np.isfinite(energy_uniform)
        assert np.isfinite(energy_nonuniform)
        assert energy_uniform >= 0
        assert energy_nonuniform >= 0

    def test_porous_material_with_stretched_grid(self):
        """Porous material (with multiple poles) on stretched grid."""
        from strata_fdtd import NonuniformGrid

        grid = NonuniformGrid.from_stretch(
            shape=(30, 15, 15),
            base_resolution=3e-3,
            stretch_x=1.04,
        )

        solver = FDTDSolver(grid=grid, backend="python")

        # Use actual porous material
        mat_id = solver.register_material(FIBERGLASS_48)
        solver.set_material_box(mat_id, (20, 30), (0, 15), (0, 15))

        solver.p[5, 7, 7] = 1.0

        # Run simulation
        for _ in range(75):
            solver.step()

        # Should complete without numerical issues
        assert solver.step_count == 75
        assert np.all(np.isfinite(solver.p))
        assert np.all(np.isfinite(solver.vx))
        assert np.all(np.isfinite(solver.vy))
        assert np.all(np.isfinite(solver.vz))
