"""Comprehensive physics & API verification tests for loudspeaker design and Spinorama.

Covers:
1. 3D Kirchhoff-Helmholtz far-field surface (`FarFieldSurface`) monopole isotropy,
   exact reference in-grid FDTD probe agreement, leapfrog half-step velocity
   phase cancellation, and dipole figure-8 directivity & Directivity Index.
2. `LoudspeakerEnclosure` free-field domain builder (`origin`, `baffle_rounding`,
   `build_free_field_domain`) + CTA-2034 Spinorama baffle-step diffraction,
   front-to-back shadowing, and high-frequency beaming (`Sound Power DI`).
3. Thiele-Small sealed & vented alignments (`B4`, `QB3`, `SBB4`), port sizing,
   end correction, organ-pipe resonance, chuffing risk, `DriverTelemetryRecorder`,
   and `PortFluxMonitor`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from strata_fdtd import PML, FDTDSolver, GaussianPulse, LoudspeakerEnclosure
from strata_fdtd.analysis import (
    DriverTelemetryRecorder,
    FarFieldSurface,
    PortFluxMonitor,
    ThieleSmallParameters,
    beamwidth_deg,
    classify_chuffing_risk,
    compute_spinorama,
    cta2034_sound_power_weights,
    design_sealed_box,
    design_vented_box,
)
from strata_fdtd.geometry.loudspeaker import EnclosureSimulationDomain


def probe_spectrum(trace, dt, freqs):
    """DFT of a probe recording at ``freqs``, numbered like ``FarFieldSurface.pressure``."""
    t = (np.arange(len(trace)) + 1) * dt
    return np.array([np.sum(trace * np.exp(-2j * np.pi * f * t)) for f in freqs]) * dt


# =============================================================================
# Test 1: Monopole & Dipole Kirchhoff-Helmholtz Analytical Verification
# =============================================================================


class TestKirchhoffHelmholtzAndSpinorama:
    """Analytical & reference-grid verification of FarFieldSurface and CTA-2034 Spinorama."""

    def test_monopole_isotropy_analytical_and_reference_probe_agreement(self):
        """Compact 36x36x36 FDTD monopole matches 2 m isotropy (<0.5 dB) & in-grid probe (<0.6 dB)."""
        dx = 0.01
        pml_depth = 8
        duration = 0.0050

        # 1. Compact 36x36x36 FDTD domain with a far-field surface
        solver = FDTDSolver(shape=(36, 36, 36), resolution=dx)
        solver.add_boundary(PML(depth=pml_depth, axis="all"))
        src_idx = (18, 18, 18)
        pulse = GaussianPulse(
            position=src_idx,
            frequency=950.0,
            bandwidth=1800.0,
            amplitude=1.0,
        )
        solver.add_source(pulse)

        test_freqs = np.array([600.0, 850.0, 1100.0, 1350.0])
        surface = solver.add_far_field_surface(pml_depth + 2, test_freqs)
        solver.run(duration=duration)
        assert surface.steps == solver.step_count

        # Exact cell-center coordinates of point source (18, 18, 18)
        src_center = (
            float(solver.grid.x_coords[src_idx[0]]),
            float(solver.grid.y_coords[src_idx[1]]),
            float(solver.grid.z_coords[src_idx[2]]),
        )

        # The drive sampled as the solver injects it, in the convention of the surface
        ref_spec = surface.drive_spectrum(pulse)

        spin = compute_spinorama(
            surface,
            acoustic_center=src_center,
            distance_m=2.0,
            forward_axis=(0.0, -1.0, 0.0),
            reference_spectrum=ref_spec,
        )
        assert spin.absolute_spl is True

        # Isotropy across all 70 Spinorama points (36 H + 36 V) at R = 2.0 m
        all_orbit_spl = np.vstack([spin.horizontal_spl_db, spin.vertical_spl_db])
        angular_spread_db = np.max(all_orbit_spl, axis=0) - np.min(all_orbit_spl, axis=0)
        assert np.all(angular_spread_db < 0.5), (
            f"Monopole angular variation exceeded 0.5 dB: {angular_spread_db}"
        )

        # Isotropic monopole has 0 dB Directivity Index and 360 deg -6 dB beamwidth
        assert np.all(np.abs(spin.sound_power_di_db) < 0.15)
        assert np.all(np.abs(spin.early_reflections_di_db) < 0.15)
        assert np.allclose(spin.horizontal_beamwidth_deg, 360.0)
        assert np.allclose(spin.vertical_beamwidth_deg, 360.0)

        # Verify exact analytical 3D monopole Green's function agreement at R = 2.0 m
        obs_2m = np.array([[src_center[0] + 2.0, src_center[1], src_center[2]]])
        p_2m = surface.pressure(obs_2m)[:, 0]
        omega = 2.0 * np.pi * test_freqs
        k = omega / solver.c
        p_analytic_2m = (
            (1j * omega * (dx**3) / (solver.c**2 * solver.dt))
            * ref_spec
            * np.exp(-1j * k * 2.0)
            / (4.0 * np.pi * 2.0)
        )
        analytic_err_db = np.abs(20.0 * np.log10(np.abs(p_2m) / np.abs(p_analytic_2m)))
        assert np.all(analytic_err_db < 0.15), (
            f"Analytical 3D monopole mismatch >= 0.15 dB: {analytic_err_db}"
        )

        # Verify Helmholtz extinction cancellation (> 35 dB) for an exterior source
        # outside the closed Huygens box (demonstrates leapfrog half-step phase alignment)
        ext_solver = FDTDSolver(shape=(36, 36, 36), resolution=dx)
        ext_solver.add_boundary(PML(depth=pml_depth, axis="all"))
        ext_solver.add_source(
            GaussianPulse(
                position=(9, 18, 18),
                frequency=950.0,
                bandwidth=1800.0,
                amplitude=1.0,
            )
        )
        ext_surface = ext_solver.add_far_field_surface(12, test_freqs)
        ext_solver.run(steps=surface.steps)
        p_ext_null = ext_surface.pressure(obs_2m)[:, 0]
        extinction_db = 20.0 * np.log10(
            np.abs(p_2m) / np.maximum(np.abs(p_ext_null), 1e-30)
        )
        assert np.all(extinction_db > 35.0), (
            f"Helmholtz exterior-source extinction < 35 dB: {extinction_db}"
        )

        # 2. Direct comparison against an in-grid Probe inside a larger reference FDTD grid
        ref_solver = FDTDSolver(shape=(116, 116, 116), resolution=dx)
        ref_solver.add_boundary(PML(depth=14, axis="all"))
        ref_src_idx = (58, 58, 58)
        probe_offset_cells = 18  # 0.18 m separation along +x, anechoic direct arrival
        ref_probe_idx = (ref_src_idx[0] + probe_offset_cells, 58, 58)

        ref_solver.add_source(
            GaussianPulse(
                position=ref_src_idx,
                frequency=950.0,
                bandwidth=1800.0,
                amplitude=1.0,
            )
        )
        ref_solver.add_probe("direct", position=ref_probe_idx)
        ref_solver.run(duration=0.0031)

        probe_trace = ref_solver.get_probe_data("direct")["direct"]
        probe_spec = probe_spectrum(probe_trace, ref_solver.dt, test_freqs)

        # Project compact 36^3 surface to exact same +0.18 m relative coordinate
        obs_probe_equiv = np.array(
            [[src_center[0] + probe_offset_cells * dx, src_center[1], src_center[2]]]
        )
        kh_spec = surface.pressure(obs_probe_equiv)[:, 0]

        err_db = np.abs(20.0 * np.log10(np.abs(kh_spec) / np.abs(probe_spec)))
        assert np.all(err_db < 0.6), (
            f"Far-field surface vs direct in-grid FDTD probe error >= 0.6 dB: {err_db}"
        )

    def test_dipole_figure_eight_null_and_directivity_index(self):
        """Out-of-phase dipole pair yields cos(theta) figure-8 (>20 dB 90-deg null & ~4.8 dB DI)."""
        dx = 0.01
        pml_depth = 8
        solver = FDTDSolver(shape=(36, 36, 36), resolution=dx)
        solver.add_boundary(PML(depth=pml_depth, axis="all"))

        # Symmetric dipole along y-axis: +1 at j=17, -1 at j=19 (d = 2 cm << lambda)
        solver.add_source(
            GaussianPulse(
                position=(18, 17, 18),
                frequency=850.0,
                bandwidth=1300.0,
                amplitude=1.0,
            )
        )
        solver.add_source(
            GaussianPulse(
                position=(18, 19, 18),
                frequency=850.0,
                bandwidth=1300.0,
                amplitude=-1.0,
            )
        )

        freqs = np.array([600.0, 850.0, 1100.0])
        surface = solver.add_far_field_surface(pml_depth + 2, freqs)
        solver.run(duration=0.0055)

        # Midpoint between j=17 (0.175) and j=19 (0.195) is y = 0.185 (cell 18 center)
        center = (
            float(solver.grid.x_coords[18]),
            float(solver.grid.y_coords[18]),
            float(solver.grid.z_coords[18]),
        )

        # No reference_spectrum: relative levels only, flagged by a warning
        with pytest.warns(UserWarning, match="reference_spectrum"):
            spin = compute_spinorama(
                surface,
                acoustic_center=center,
                distance_m=2.0,
                forward_axis=(0.0, -1.0, 0.0),
            )
        assert spin.absolute_spl is False

        # Locate 90 deg and 270 deg indices
        idx_90 = int(np.where(np.isclose(spin.angles_deg, 90.0))[0][0])
        idx_270 = int(np.where(np.isclose(spin.angles_deg, 270.0))[0][0])
        idx_60 = int(np.where(np.isclose(spin.angles_deg, 60.0))[0][0])

        null_depth_h90 = spin.on_axis_db - spin.horizontal_spl_db[idx_90]
        null_depth_h270 = spin.on_axis_db - spin.horizontal_spl_db[idx_270]
        null_depth_v90 = spin.on_axis_db - spin.vertical_spl_db[idx_90]
        assert np.all(null_depth_h90 > 20.0)
        assert np.all(null_depth_h270 > 20.0)
        assert np.all(null_depth_v90 > 20.0)

        # At 60 deg off-axis, cos(60 deg) = 0.5 -> -6.02 dB
        drop_60 = spin.horizontal_spl_db[idx_60] - spin.on_axis_db
        assert np.allclose(drop_60, -6.0206, atol=0.35)

        # Theoretical dipole on-axis DI = 10*log10(3) = 4.771 dB
        assert np.allclose(spin.on_axis_di_db, 10.0 * np.log10(3.0), atol=0.25)
        # -6 dB full beamwidth of cos(theta) is 120 deg
        assert np.allclose(spin.horizontal_beamwidth_deg, 120.0, atol=3.0)
        assert np.allclose(spin.vertical_beamwidth_deg, 120.0, atol=3.0)

    def test_sound_power_weights_and_beamwidth_helper(self):
        """Verify exact solid-angle Sound Power weights and beamwidth edge cases."""
        angles = np.arange(0.0, 360.0, 10.0)
        w = cta2034_sound_power_weights(angles)
        # Total weight across Horizontal + Vertical orbits equals 1.0
        assert np.isclose(2.0 * np.sum(w), 1.0, atol=1e-12)

        # Weights are exact solid angles, not a published CTA-2034-A Appendix A table:
        # 0 deg is half a 5 deg cap, 90 deg a quarter of the 85..95 deg ring
        assert np.isclose(w[0], 0.25 * (1.0 - np.cos(np.deg2rad(5.0))), rtol=1e-9)
        assert np.isclose(
            w[9], 0.125 * (np.cos(np.deg2rad(85.0)) - np.cos(np.deg2rad(95.0))), rtol=1e-9
        )

        # Asymmetric beamwidth test: +45 deg on positive side, -30 deg on negative side
        signed = ((angles + 180.0) % 360.0) - 180.0
        spl = np.where(
            signed >= 0,
            -6.0 * (signed / 45.0),
            -6.0 * (np.abs(signed) / 30.0),
        )
        bw = beamwidth_deg(angles, spl[:, np.newaxis], threshold_db=-6.0)
        assert np.isclose(bw[0], 75.0, atol=1e-6)


# =============================================================================
# Test 2: Baffled Speaker Cabinet Directivity & Baffle-Step Diffraction
# =============================================================================


class TestBaffledSpeakerCabinetSpinorama:
    """Verify LoudspeakerEnclosure free-field domain, baffle rounding, and beaming physics."""

    def test_enclosure_origin_rounding_and_free_field_domain_builder(self):
        """Verify backward compatibility of origin=(0,0,0), baffle_rounding, and domain helper."""
        sharp = LoudspeakerEnclosure(external_size=(0.18, 0.20, 0.26), wall_thickness=0.018)
        rounded = LoudspeakerEnclosure(
            external_size=(0.18, 0.20, 0.26),
            wall_thickness=0.018,
            baffle_rounding=0.015,
        )
        assert sharp.origin == (0.0, 0.0, 0.0)
        assert sharp.baffle_rounding == 0.0
        assert rounded.baffle_rounding == 0.015

        # Exterior edge corner (0.002, 0.002, 0.13) is inside sharp cabinet but outside rounded edge
        edge_pt = np.array([[0.002, 0.002, 0.13]])
        assert sharp.build().contains(edge_pt)[0]
        assert not rounded.build().contains(edge_pt)[0]

        # Translated origin shifts geometry & membrane sources identically
        shifted = rounded.with_origin((0.05, 0.06, 0.07))
        shifted.add_driver(
            (0.09, 0.15),
            diameter=0.10,
            baffle_face="front",
            name="woofer",
            waveform=GaussianPulse(position=(0, 0, 0), frequency=1000.0),
        )
        sources = shifted.get_membrane_sources()
        assert len(sources) == 1
        assert np.allclose(sources[0].center, (0.14, 0.06, 0.22))

        domain = rounded.build_free_field_domain(
            resolution=0.01, air_margin=0.05, pml_depth=8
        )
        assert isinstance(domain, EnclosureSimulationDomain)
        assert domain.forward_axis == (0.0, -1.0, 0.0)
        # True = air, False = solid cabinet walls
        assert np.any(domain.air_mask)
        assert np.any(~domain.air_mask)
        # Far-field surface faces sit entirely in free air, 2 cells outside the PML
        m = domain.far_field_margin
        assert m == 10
        air = domain.air_mask
        assert air[m, m:-m, m:-m].all() and air[-m - 1, m:-m, m:-m].all()
        assert air[m:-m, m, m:-m].all() and air[m:-m, -m - 1, m:-m].all()
        assert air[m:-m, m:-m, m].all() and air[m:-m, m:-m, -m - 1].all()

    def test_baffled_cabinet_front_to_back_shadowing_and_monotonic_di(self):
        """3D FDTD cabinet simulation exhibits baffle-step front>rear and rising high-freq DI."""
        dx = 0.01
        pml_depth = 8
        enc = LoudspeakerEnclosure(
            external_size=(0.20, 0.20, 0.24),
            wall_thickness=0.018,
            baffle_rounding=0.022,
        )
        pulse = GaussianPulse(
            position=(0, 0, 0),
            frequency=1800.0,
            bandwidth=3200.0,
            amplitude=1.0,
        )
        enc.add_driver(
            position=(0.10, 0.12),
            diameter=0.14,
            baffle_face="front",
            name="midwoofer",
            waveform=pulse,
        )

        domain = enc.build_free_field_domain(
            resolution=dx,
            air_margin=0.05,
            pml_depth=pml_depth,
        )

        solver = FDTDSolver(grid=domain.grid)
        solver.set_geometry(domain.air_mask)
        solver.add_boundary(PML(depth=pml_depth, axis="all"))
        for source in domain.enclosure_translated.get_membrane_sources():
            solver.add_source(source)

        # Octave-spaced frequency bands from low-frequency diffraction to high-ka beaming
        freqs = np.array([350.0, 750.0, 1500.0, 3200.0])
        surface = solver.add_far_field_surface(domain.far_field_margin, freqs)
        solver.run(duration=0.0045)

        spin = compute_spinorama(
            surface,
            acoustic_center=domain.acoustic_center,
            distance_m=2.0,
            forward_axis=domain.forward_axis,
            reference_spectrum=surface.drive_spectrum(pulse),
        )

        # Mid/high-frequency front-hemisphere radiation exceeds rear-hemisphere shadow by > 4 dB
        assert np.all(spin.front_to_back_db[1:] > 4.0), (
            f"Expected front_to_back_db > 4 dB at mid/high frequencies, got {spin.front_to_back_db}"
        )

        # Sound Power Directivity Index rises monotonically across octaves with ka
        di_diffs = np.diff(spin.sound_power_di_db)
        assert np.all(di_diffs > 0.0), (
            f"Expected monotonically rising Sound Power DI with frequency, got {spin.sound_power_di_db}"
        )

        # Horizontal beamwidth narrows substantially from low to high frequency
        assert spin.horizontal_beamwidth_deg[-1] < spin.horizontal_beamwidth_deg[0] - 150.0


# =============================================================================
# Test 3: Thiele-Small Alignments, Port Aerodynamics & Coupled Telemetry
# =============================================================================


@dataclass
class _MockMovingCoilDriver:
    """Duck-typed electrodynamic piston driver for .from_driver() & telemetry tests."""

    re: float = 6.2
    le: float = 0.0
    bl: float = 7.5
    mms: float = 0.018
    cms: float = 0.00078
    rms: float = 0.95
    sd: float = 0.0135
    xmax_m: float = 0.006
    current: float = 0.0
    displacement: float = 0.0
    velocity: float = 0.0
    last_voltage: float = 0.0


class TestThieleSmallAndTelemetry:
    """Verify Thiele-Small sealed/vented synthesis, chuffing risk, and FDTD telemetry recorders."""

    def test_thiele_small_from_driver_and_sealed_alignment(self):
        """Verify .from_driver() round-trip and Butterworth sealed box physics."""
        drv = _MockMovingCoilDriver()
        ts = ThieleSmallParameters.from_driver(drv)

        expected_fs = 1.0 / (2.0 * np.pi * np.sqrt(drv.mms * drv.cms))
        expected_vas = 1.2 * (343.0**2) * (drv.sd**2) * drv.cms
        assert np.isclose(ts.fs, expected_fs, rtol=1e-12)
        assert np.isclose(ts.vas, expected_vas, rtol=1e-12)
        assert np.isclose(ts.bl, drv.bl, rtol=1e-12)

        qtc_target = float(1.0 / np.sqrt(2.0))
        sealed = design_sealed_box(ts, target_qtc=qtc_target)

        assert np.isclose(sealed.qtc, qtc_target, rtol=1e-9)
        assert np.isclose(
            sealed.fc_hz, ts.fs * np.sqrt(1.0 + ts.vas / sealed.vb_m3), rtol=1e-12
        )
        # For maximally-flat Butterworth Q_tc = 1/sqrt(2), f3 == fc identically
        assert np.isclose(sealed.f3_hz, sealed.fc_hz, rtol=1e-6)

        # SPL at f3 is -3.0103 dB below passband
        spl_vals = sealed.spl_db(np.array([sealed.f3_hz, 2000.0]), voltage=2.83)
        assert np.isclose(spl_vals[1] - spl_vals[0], 3.0103, atol=0.03)

        # Single impedance peak at fc
        f_scan = np.linspace(20.0, 200.0, 1801)
        z_mag = np.abs(sealed.impedance_ohms(f_scan))
        f_peak = f_scan[int(np.argmax(z_mag))]
        assert abs(f_peak - sealed.fc_hz) < 0.15

        # X_max-limited SPL increases by +12.04 dB per octave
        max_spl = sealed.max_spl_xmax_db(np.array([30.0, 60.0]))
        assert np.isclose(max_spl[1] - max_spl[0], 12.0412, atol=0.02)

    def test_vented_alignments_impedance_saddle_excursion_notch_and_port_physics(self):
        """Verify B4/QB3/SBB4 alignments, dual Z peaks, fB excursion notch, and port end correction."""
        qts_b4 = float(1.0 / np.sqrt(4.0 + 2.0 * np.sqrt(2.0)))
        ts_b4 = ThieleSmallParameters(
            fs=45.0,
            qts=qts_b4,
            qms=6.0,
            vas=0.022,
            sd=0.0135,
            re=6.0,
            le=0.0,
            xmax_m=0.006,
        )

        b4 = design_vented_box(
            ts_b4,
            alignment="B4",
            target_spl_db=105.0,
            end_correction="one_flanged",
            ql=np.inf,
            qp=np.inf,
        )
        # Exact lossless B4: Vb = Vas / sqrt(2), fB = fs
        assert np.isclose(b4.vb_m3, ts_b4.vas / np.sqrt(2.0), rtol=1e-6)
        assert np.isclose(b4.fb_hz, ts_b4.fs, rtol=1e-6)
        assert np.isclose(b4.f3_hz, ts_b4.fs, rtol=1e-2)

        # End correction verification: one_flanged = (0.85 + 0.613) * r_p; two_flanged = 2 * 0.85 * r_p
        r_p = 0.5 * b4.port_diameter_m
        assert np.isclose(b4.end_correction_m, (0.85 + 0.613) * r_p, rtol=1e-12)
        assert np.isclose(
            b4.port_length_m, b4.effective_port_length_m - b4.end_correction_m, rtol=1e-12
        )
        assert np.isclose(
            b4.port_organ_freq_hz, ts_b4.c / (2.0 * b4.effective_port_length_m), rtol=1e-12
        )

        b4_two_flanged = design_vented_box(
            ts_b4,
            alignment="B4",
            port_diameter_m=b4.port_diameter_m,
            end_correction="two_flanged",
        )
        assert np.isclose(b4_two_flanged.end_correction_m, 2.0 * 0.85 * r_p, rtol=1e-12)

        # QB3 (low Qts = 0.25 -> fB > fs, Vb < Vas) & SBB4 (fB == fs, Vb = 4 * Qts^2 * Vas)
        ts_low_q = ThieleSmallParameters(
            fs=45.0, qts=0.25, vas=0.022, sd=0.0135, re=6.0
        )
        qb3 = design_vented_box(ts_low_q, alignment="QB3")
        assert qb3.fb_hz > ts_low_q.fs
        assert qb3.vb_m3 < ts_low_q.vas

        sbb4 = design_vented_box(ts_low_q, alignment="SBB4")
        assert np.isclose(sbb4.fb_hz, ts_low_q.fs, rtol=1e-9)
        assert np.isclose(sbb4.vb_m3, 4.0 * (0.25**2) * ts_low_q.vas, rtol=1e-9)

        # Dual impedance peaks straddling fB minimum & cone excursion notch at fB
        realistic = design_vented_box(
            ts_b4, alignment="B4", port_diameter_m=0.05, ql=15.0, qp=80.0
        )
        f_grid = np.linspace(15.0, 140.0, 1251)
        z_mag = np.abs(realistic.impedance_ohms(f_grid))
        exc = realistic.excursion_m(f_grid, voltage=2.83)

        idx_fb = int(np.argmin(np.abs(f_grid - realistic.fb_hz)))
        low_peak_idx = int(np.argmax(z_mag[:idx_fb]))
        high_peak_idx = idx_fb + int(np.argmax(z_mag[idx_fb:]))
        saddle_idx = low_peak_idx + int(np.argmin(z_mag[low_peak_idx : high_peak_idx + 1]))

        assert f_grid[low_peak_idx] < realistic.fb_hz < f_grid[high_peak_idx]
        assert z_mag[low_peak_idx] > z_mag[saddle_idx] + 5.0
        assert z_mag[high_peak_idx] > z_mag[saddle_idx] + 5.0
        assert abs(f_grid[saddle_idx] - realistic.fb_hz) < 1.0

        # Deep cone excursion notch right at fB
        exc_at_fb = exc[idx_fb]
        exc_below = float(np.max(exc[:idx_fb]))
        exc_above = float(np.max(exc[idx_fb : idx_fb + 250]))
        assert exc_at_fb < 0.25 * min(exc_below, exc_above)

        # Chuffing risk classification thresholds
        assert classify_chuffing_risk(0.02) == "clean"
        assert classify_chuffing_risk(0.07) == "compression"
        assert classify_chuffing_risk(0.14) == "chuffing"

    def test_driver_telemetry_recorder_vented_impedance_and_excursion(self):
        """DriverTelemetryRecorder extracts Z_e(f), dual peaks, fB saddle, and X(f)/V(f)."""
        drv = _MockMovingCoilDriver(re=6.0, le=0.0, bl=7.8, mms=0.016, cms=0.00075, rms=0.8)
        ts = ThieleSmallParameters.from_driver(drv)
        vented = design_vented_box(ts, alignment="B4", ql=20.0, qp=80.0)

        # Integrate discrete-time 4th-order coupled moving-coil + vented box ODE via RK2 midpoint
        dt = 2.5e-5
        n_steps = 16000  # 0.40 s -> 2.5 Hz resolution
        c_ab = vented.vb_m3 / (ts.rho * (ts.c**2))
        omega_b = 2.0 * np.pi * vented.fb_hz
        m_ap = 1.0 / ((omega_b**2) * c_ab)
        g_ab = (omega_b * c_ab) / vented.ql
        r_ap = (omega_b * m_ap) / vented.qp

        recorder = DriverTelemetryRecorder(drv, dt=dt)
        state = np.zeros(4, dtype=np.float64)  # [x_cone, v_cone, p_box, u_port]

        t0 = 0.008
        sigma = 0.0012

        def _rhs(st: np.ndarray, v_in: float) -> np.ndarray:
            xc, vc, pb, up = st
            ic = (v_in - drv.bl * vc) / drv.re
            ac = (drv.bl * ic - drv.rms * vc - xc / drv.cms + drv.sd * pb) / drv.mms
            dup = (pb - r_ap * up) / m_ap
            dpb = (-(drv.sd * vc + up) - g_ab * pb) / c_ab
            return np.array([vc, ac, dpb, dup], dtype=np.float64)

        for n in range(n_steps):
            t = n * dt
            v_in = 10.0 * float(np.exp(-0.5 * ((t - t0) / sigma) ** 2))
            i_coil = (v_in - drv.bl * state[1]) / drv.re

            drv.last_voltage = v_in
            drv.current = float(i_coil)
            drv.displacement = float(state[0])
            drv.velocity = float(state[1])
            recorder.record_step(t, dt=dt)

            v_mid = 10.0 * float(np.exp(-0.5 * ((t + 0.5 * dt - t0) / sigma) ** 2))
            k1 = _rhs(state, v_in)
            k2 = _rhs(state + 0.5 * dt * k1, v_mid)
            state = state + dt * k2

        eval_freqs = np.linspace(15.0, 150.0, 541)
        telem = recorder.electrical_impedance(freqs=eval_freqs, f_min=15.0, f_max=150.0)
        z_exact = vented.impedance_ohms(eval_freqs)

        # Extracted complex impedance matches analytical 4th-order circuit within < 0.25 Ohms
        max_z_err = float(np.max(np.abs(np.abs(telem.impedance) - np.abs(z_exact))))
        assert max_z_err < 0.25, f"Impedance extraction error {max_z_err:.3f} Ohms >= 0.25"

        # Identifies both vented impedance peaks and the fB tuning saddle
        assert telem.resonance_peaks_hz.size >= 2
        assert telem.fb_saddle_hz is not None
        assert telem.resonance_peaks_hz[0] < telem.fb_saddle_hz < telem.resonance_peaks_hz[1]
        assert abs(telem.fb_saddle_hz - vented.fb_hz) < 1.5

        # Excursion transfer spectrum matches analytical cone excursion per Volt
        _, exc_per_volt = recorder.excursion_spectrum(freqs=eval_freqs, per_volt=True)
        # Analytical excursion_m(voltage=1.0 / sqrt(2)) gives peak displacement for 1 V_peak (= 1/sqrt(2) V_rms)
        exc_analytical_per_v = vented.excursion_m(eval_freqs, voltage=1.0 / np.sqrt(2.0))
        rel_exc_err = np.max(np.abs(exc_per_volt - exc_analytical_per_v)) / np.max(
            exc_analytical_per_v
        )
        assert rel_exc_err < 0.03

    def test_port_flux_monitor_in_fdtd_solver(self):
        """PortFluxMonitor integrates volume velocity across a cabinet port in 3D FDTD."""
        dx = 0.01
        enc = LoudspeakerEnclosure(external_size=(0.16, 0.18, 0.20), wall_thickness=0.018)
        pulse = GaussianPulse(
            position=(0, 0, 0),
            frequency=350.0,
            bandwidth=600.0,
            amplitude=50.0,
        )
        # Open woofer cutout coupling driver pulse into internal cavity + front bass-reflex port
        enc.add_driver(
            position=(0.08, 0.13),
            diameter=0.08,
            mounting_depth=0.025,
            baffle_face="front",
            name="woofer",
            waveform=pulse,
        )
        port_diam = 0.045
        enc.add_port(
            position=(0.08, 0.055),
            diameter=port_diam,
            length=0.07,
            baffle_face="front",
        )

        domain = enc.build_free_field_domain(resolution=dx, air_margin=0.04, pml_depth=6)
        solver = FDTDSolver(grid=domain.grid)
        solver.set_geometry(domain.air_mask)
        solver.add_boundary(PML(depth=6, axis="all"))
        for source in domain.enclosure_translated.get_membrane_sources():
            solver.add_source(source)

        ox, oy, oz = domain.enclosure_translated.origin
        monitor = PortFluxMonitor(
            center=(ox + 0.08, oy + 0.02, oz + 0.055),
            normal_axis="y",
            radius=0.5 * port_diam,
            outward_sign=-1.0,  # Front-firing port radiates in -y
        )

        solver.run(duration=0.004, callback=monitor.make_callback(solver))

        assert monitor.n_samples > 50
        assert monitor.port_area_m2 > 0.0
        assert monitor.peak_velocity_m_s > 0.0
        assert np.max(np.abs(monitor.volume_velocity)) > 0.0

        eval_freqs = np.linspace(150.0, 600.0, 20)
        # Unit-volt reference pulse corresponding to the 50 Pa driver membrane excitation
        unit_volt_ref = GaussianPulse(
            position=(0, 0, 0),
            frequency=350.0,
            bandwidth=600.0,
            amplitude=1.0,
        )
        peak_vel_per_v = float(np.max(monitor.port_velocity_per_volt(eval_freqs, unit_volt_ref)))
        assert peak_vel_per_v > 0.0

        # Choose RMS voltages targeting Mach ~ 0.01 (clean), ~ 0.075 (compression), ~ 0.15 (chuffing)
        v_for_mach_1 = solver.c / (np.sqrt(2.0) * peak_vel_per_v)
        low_drive = monitor.assess_chuffing(
            eval_freqs, unit_volt_ref, drive_voltage_rms=0.01 * v_for_mach_1
        )
        mid_drive = monitor.assess_chuffing(
            eval_freqs, unit_volt_ref, drive_voltage_rms=0.075 * v_for_mach_1
        )
        high_drive = monitor.assess_chuffing(
            eval_freqs, unit_volt_ref, drive_voltage_rms=0.15 * v_for_mach_1
        )
        assert low_drive.chuffing_risk == "clean"
        assert mid_drive.chuffing_risk == "compression"
        assert high_drive.chuffing_risk == "chuffing"
        assert low_drive.mach_number < 0.05 <= mid_drive.mach_number < 0.10 <= high_drive.mach_number

        # Rectangular slot port validation
        rect_monitor = PortFluxMonitor(
            center=(ox + 0.08, oy + 0.02, oz + 0.055),
            normal_axis="y",
            size=(0.04, 0.02),
            outward_sign=-1.0,
        )
        rect_monitor.record(solver)
        assert rect_monitor.n_samples == 1

        with pytest.raises(ValueError, match="Specify exactly one"):
            PortFluxMonitor(center=(0.1, 0.1, 0.1), normal_axis="y")

    def test_far_field_reset_and_solver_callback_integration(self):
        """Verify ``solver.reset()`` clears a far-field surface and the telemetry callback."""
        solver = FDTDSolver(shape=(24, 24, 24), resolution=0.01)
        solver.add_boundary(PML(depth=5, axis="all"))
        pulse = GaussianPulse(position=(12, 12, 12), frequency=1000.0, bandwidth=1600.0)
        solver.add_source(pulse)

        freqs = np.array([500.0, 1000.0, 2000.0])
        surface = solver.add_far_field_surface(7, freqs)
        drv = _MockMovingCoilDriver()
        # Attach callable .voltage(t) attribute to test duck-typed callable voltage branch
        drv_with_fn = _MockMovingCoilDriver()
        drv_with_fn.last_voltage = None  # type: ignore[assignment]
        drv_with_fn.voltage = lambda t: float(np.sin(2.0 * np.pi * 80.0 * t))  # type: ignore[attr-defined]
        drv_with_fn.current = 0.15
        recorder = DriverTelemetryRecorder(drv_with_fn)

        solver.run(steps=64, callback=recorder.make_callback(solver))
        assert surface.steps == 64
        assert recorder.n_samples == 64

        spots = np.array([[0.125, -1.5, 0.125], [0.125, 0.125, 1.5]])
        pressure = surface.pressure(spots)
        assert pressure.shape == (3, 2)
        assert np.all(np.abs(pressure) > 0)
        assert surface.drive_spectrum(pulse).shape == (3,)

        solver.reset()
        recorder.reset()
        assert surface.steps == 0
        assert recorder.n_samples == 0
        assert np.all(surface.pressure(spots) == 0)
        assert drv.re > 0

    def test_piston_trace_and_coupled_driver_duck_typing(self):
        """Verify MovingCoilPiston.trace and CoupledDriver/DriverParameters duck-typing."""

        # 1. MovingCoilPiston-style wrapper (.driver + .trace of PistonSample)
        piston_drv = SimpleNamespace(
            re=5.8, bl=8.0, mms=0.029, rms=1.2, cms=0.00065, sd=0.021, le=0.0004
        )
        dt = 5e-5
        t_arr = (np.arange(400) + 0.5) * dt
        trace = [
            SimpleNamespace(
                time=float(t),
                voltage=float(np.cos(2.0 * np.pi * 60.0 * t)),
                current=float(0.15 * np.cos(2.0 * np.pi * 60.0 * t)),
                velocity=float(0.02 * np.sin(2.0 * np.pi * 60.0 * t)),
                displacement=float(-0.00005 * np.cos(2.0 * np.pi * 60.0 * t)),
            )
            for t in t_arr
        ]
        piston = SimpleNamespace(driver=piston_drv, trace=trace)
        ts_piston = ThieleSmallParameters.from_driver(piston)
        assert np.isclose(ts_piston.re, 5.8)
        assert np.isclose(ts_piston.mms, 0.029)

        rec_piston = DriverTelemetryRecorder(piston)
        assert rec_piston.n_samples == 400
        imp = rec_piston.electrical_impedance(freqs=np.array([60.0]))
        assert np.isclose(imp.magnitude_ohms[0], 1.0 / 0.15, rtol=1e-2)

        # 2. Uppercase DriverParameters / CoupledDriver (.params with Mmd + .record() dict)
        sd = 0.0135
        rho = 1.2
        baffle_air = 2.0 * (8.0 / 3.0) * rho * float(np.sqrt(sd / np.pi)) ** 3
        mms_total = 0.015
        upper_params = SimpleNamespace(
            Sd=sd,
            Mmd=mms_total - baffle_air,
            Cms=0.0008,
            Rms=0.75,
            BL=7.2,
            Re=6.2,
            Le=0.0003,
        )
        coupled = SimpleNamespace(
            params=upper_params,
            record=lambda: {
                "time": t_arr,
                "voltage": np.cos(2.0 * np.pi * 60.0 * t_arr),
                "current": 0.125 * np.cos(2.0 * np.pi * 60.0 * t_arr),
                "velocity": 0.01 * np.sin(2.0 * np.pi * 60.0 * t_arr),
                "displacement": -0.00003 * np.cos(2.0 * np.pi * 60.0 * t_arr),
            },
        )
        ts_coupled = ThieleSmallParameters.from_driver(coupled, rho=rho)
        assert np.isclose(ts_coupled.mms, mms_total, rtol=1e-12)
        assert np.isclose(ts_coupled.re, 6.2)

        rec_coupled = DriverTelemetryRecorder(coupled)
        assert rec_coupled.n_samples == 400
        imp_coupled = rec_coupled.electrical_impedance(freqs=np.array([60.0]))
        assert np.isclose(imp_coupled.magnitude_ohms[0], 8.0, rtol=1e-2)


@pytest.mark.parametrize("qts", [0.2, 0.25, 0.3, 0.35])
def test_qb3_is_third_order_butterworth_like(qts):
    """QB3 means the w^6 and w^4 terms of the lossless |D(jw)|^2 vanish."""
    ts = ThieleSmallParameters(fs=45.0, qts=qts, vas=0.022, sd=0.0135, re=6.0)
    box = design_vented_box(ts, alignment="QB3", port_diameter_m=0.03)
    a3, a2 = 1 / qts, 1 + box.alpha + box.h**2
    a1, a0 = box.h**2 / qts, box.h**2
    assert a3**2 - 2 * a2 == pytest.approx(0, abs=1e-9)
    assert a2**2 + 2 * a0 - 2 * a1 * a3 == pytest.approx(0, abs=1e-6)


def test_port_too_small_for_tuning_warns():
    ts = ThieleSmallParameters(fs=45.0, qts=0.38, vas=0.022, sd=0.0135, re=6.0)
    with pytest.warns(UserWarning, match="cannot tune"):
        design_vented_box(ts, vb_m3=0.1, fb_hz=60.0, port_diameter_m=0.05)


@pytest.mark.parametrize(
    ("face", "axis", "position"),
    [
        ("front", 1, (0.1, 0.1)),
        ("back", 1, (0.1, 0.1)),
        ("left", 0, (0.1, 0.1)),
        ("right", 0, (0.1, 0.1)),
        ("bottom", 2, (0.1, 0.1)),
        ("top", 2, (0.1, 0.1)),
    ],
)
@pytest.mark.parametrize("size", [0.2, 0.203, 0.207])
def test_driver_on_any_face_is_a_mirror_of_the_front(face, axis, position, size):
    """A cube with one driver must look the same, up to a flip, whichever face holds it."""

    def domain(f):
        enc = LoudspeakerEnclosure(external_size=(size, size, size), wall_thickness=0.02)
        enc.add_driver(
            position, 0.08, mounting_depth=0.02, baffle_face=f,
            waveform=GaussianPulse(position=(0, 0, 0), frequency=500),
        )
        d = enc.build_free_field_domain(resolution=0.01, air_margin=0.05)
        (source,) = d.enclosure_translated.get_membrane_sources()
        return d.air_mask, source.get_injection_mask(d.grid)

    air, membrane = domain(face)
    assert membrane.any() and air[membrane].all(), "the source must sit in air"

    # Along the driver axis: the source is outside, one wall is open, the other is closed.
    iu = [round(np.mean(ix)) for ix in np.nonzero(membrane)]
    line = [iu[0], iu[1], iu[2]]
    line[axis] = slice(None)
    along = air[tuple(line)]
    solid = np.flatnonzero(~along)
    outward_is_high = face in ("back", "right", "top")
    assert solid.size > 0
    assert (iu[axis] > solid.max()) if outward_is_high else (iu[axis] < solid.min())
    assert np.ptp(solid) == solid.size - 1, "only the wall opposite the driver is solid"

    if size == 0.2:
        ref_air, ref_membrane = domain("front")
        for got, ref in ((air, ref_air), (membrane, ref_membrane)):
            got = np.moveaxis(got, axis, 1)
            np.testing.assert_array_equal(np.flip(got, 1) if outward_is_high else got, ref)


def test_recorder_as_step_callback_on_a_driver_with_its_own_log():
    """``CoupledDriver`` keeps a log and has no live ``current``; no sample may be lost."""
    log = {k: [] for k in ("time", "voltage", "current", "velocity", "displacement")}
    driver = SimpleNamespace(record=lambda: {k: np.array(v) for k, v in log.items()})
    recorder = DriverTelemetryRecorder(driver)
    for n in range(50):
        for k in log:
            log[k].append(n * 1e-3 if k == "time" else float(n))
        recorder.record_step(n * 1e-3, dt=1e-3)
    np.testing.assert_array_equal(recorder.current, np.arange(50.0))
    assert recorder.n_samples == 50
    recorder.reset()
    assert recorder.n_samples == 0


# =============================================================================
# Test 4: Inconsistent Input & Relative-Level Reporting (#123)
# =============================================================================


def _quick_spinorama_surface() -> tuple[FarFieldSurface, tuple[float, float, float]]:
    """Record a cheap 24^3 point-source run for Spinorama API tests (no physics claims)."""
    solver = FDTDSolver(shape=(24, 24, 24), resolution=0.01)
    solver.add_boundary(PML(depth=5, axis="all"))
    solver.add_source(
        GaussianPulse(position=(12, 12, 12), frequency=1000.0, bandwidth=1600.0)
    )
    surface = solver.add_far_field_surface(7, np.array([500.0, 1000.0]))
    solver.run(steps=64)
    center = (
        float(solver.grid.x_coords[12]),
        float(solver.grid.y_coords[12]),
        float(solver.grid.z_coords[12]),
    )
    return surface, center


class TestSpinoramaReporting:
    """Sound Power weights are not passed off as the standard's table; relative levels are flagged."""

    def test_without_reference_spectrum_levels_are_flagged_as_relative(self):
        surface, center = _quick_spinorama_surface()
        with pytest.warns(UserWarning, match="no reference_spectrum"):
            spin = compute_spinorama(surface, acoustic_center=center)
        assert spin.absolute_spl is False
        np.testing.assert_array_equal(spin.freqs, surface.frequencies)

    def test_reference_spectrum_normalizes_each_surface_frequency_without_warning(self):
        surface, center = _quick_spinorama_surface()
        with pytest.warns(UserWarning, match="reference_spectrum"):
            raw = compute_spinorama(surface, acoustic_center=center)
        reference = np.array([1.0, 2.0j])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            normalized = compute_spinorama(
                surface, acoustic_center=center, reference_spectrum=reference
            )
        assert not caught
        assert normalized.absolute_spl is True
        np.testing.assert_allclose(normalized.horizontal_pressure, raw.horizontal_pressure / reference)
        np.testing.assert_allclose(normalized.vertical_pressure, raw.vertical_pressure / reference)
        offset_db = 20.0 * np.log10(np.abs(reference))
        for name in ("on_axis_db", "listening_window_db", "early_reflections_db", "sound_power_db"):
            np.testing.assert_allclose(getattr(normalized, name), getattr(raw, name) - offset_db)

    def test_sound_power_weights_override(self):
        surface, center = _quick_spinorama_surface()
        with pytest.warns(UserWarning, match="reference_spectrum"):
            default = compute_spinorama(surface, acoustic_center=center)
        weights = cta2034_sound_power_weights(default.angles_deg)
        weights[0] *= 3.0
        with pytest.warns(UserWarning, match="reference_spectrum"):
            custom = compute_spinorama(
                surface, acoustic_center=center, sound_power_weights=weights
            )
        p_sq = np.abs(default.horizontal_pressure) ** 2 + np.abs(default.vertical_pressure) ** 2
        expected_db = 10.0 * np.log10(np.sum(weights[:, np.newaxis] * p_sq, axis=0) / (20e-6) ** 2)
        np.testing.assert_allclose(custom.sound_power_db, expected_db)
        assert not np.allclose(custom.sound_power_db, default.sound_power_db)
        with pytest.warns(UserWarning, match="reference_spectrum"), pytest.raises(
            ValueError, match="sound_power_weights must have shape"
        ):
            compute_spinorama(
                surface, acoustic_center=center, sound_power_weights=np.ones(5)
            )


class TestThieleSmallConsistency:
    """Over-determined Thiele-Small inputs that contradict each other are reported."""

    @pytest.mark.parametrize(
        ("kwargs", "conflict"),
        [
            (dict(fs=45.0, mms=0.1, qts=0.3), r"fs \(Hz\)=45.*mms=0\.1 kg.*fs \(Hz\)=17\.2"),
            (dict(fs=45.0, qts=0.9, qes=0.4, qms=5.0), r"qts=0\.9.*qes=0\.4 and qms=5.*qts=0\.37"),
            (dict(fs=45.0, qts=0.3, cms=1e-3), r"cms \(m/N\)=0\.001.*vas=0\.022.*cms \(m/N\)=0\.000855"),
            (dict(fs=45.0, qes=0.5, qms=5.0, bl=3.0), r"qes=0\.5.*bl=3.*qes=2\.7576"),
            (dict(fs=45.0, qts=0.3, qms=5.0, rms=0.05), r"qms=5.*rms=0\.05.*qms=82\.7"),
        ],
    )
    def test_contradictory_values_warn_naming_them(self, kwargs, conflict):
        with pytest.warns(UserWarning, match=conflict):
            ThieleSmallParameters(vas=0.022, sd=0.0135, re=6.0, **kwargs)

    def test_rounded_datasheet_values_and_from_driver_pass_silently(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rounded = ThieleSmallParameters(
                fs=45.0,
                vas=0.022,
                sd=0.0135,
                re=6.0,
                mms=0.0146,
                qes=0.32,
                qms=5.0,
                qts=0.30,
            )
            derived = ThieleSmallParameters.from_driver(_MockMovingCoilDriver())
        assert not caught
        assert rounded.mms == 0.0146 and rounded.qts == 0.30
        assert derived.fs == pytest.approx(
            1.0 / (2.0 * np.pi * np.sqrt(derived.mms * derived.cms))
        )


class TestThinWallDetection:
    """A wall that falls between cell centers is reported instead of leaking silently."""

    @pytest.mark.parametrize(
        ("rounding", "message"),
        [
            (0.0, r"no cell centers fall inside the left, front, bottom wall\(s\)"),
            (0.01, r"rounded edges and corners"),
        ],
    )
    def test_leaking_walls_warn(self, rounding, message):
        size = (0.18, 0.20, 0.26) if rounding == 0.0 else (0.203, 0.197, 0.211)
        resolution = 0.01 if rounding == 0.0 else 0.004
        enc = LoudspeakerEnclosure(
            external_size=size, wall_thickness=0.003, baffle_rounding=rounding
        )
        with pytest.warns(UserWarning, match=message):
            domain = enc.build_free_field_domain(
                resolution=resolution, air_margin=0.02, pml_depth=4
            )
        labels, _ = ndimage.label(domain.air_mask)
        centre = tuple(s // 2 for s in domain.air_mask.shape)
        assert labels[centre] == labels[0, 0, 0], "cavity must really be open to the outside"

    @pytest.mark.parametrize("resolution", [0.005, 0.02])
    def test_default_wall_at_resolved_and_sub_cell_spacing_stays_silent(self, resolution):
        enc = LoudspeakerEnclosure(external_size=(0.18, 0.20, 0.26))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            domain = enc.build_free_field_domain(
                resolution=resolution, air_margin=0.02, pml_depth=4
            )
        assert not caught
        labels, _ = ndimage.label(domain.air_mask)
        centre = tuple(s // 2 for s in domain.air_mask.shape)
        assert labels[centre] != labels[0, 0, 0]

    @pytest.mark.parametrize("wall", [0.0, -0.01, 0.09])
    def test_impossible_wall_thickness_raises(self, wall):
        with pytest.raises(ValueError, match="wall_thickness"):
            LoudspeakerEnclosure(external_size=(0.18, 0.20, 0.26), wall_thickness=wall)


def test_vented_box_reports_lossy_cutoff_and_exposes_lossless_one():
    """``f3_hz`` includes the default QL/QP losses; ``f3_lossless_hz`` is the textbook B4 figure."""
    qts_b4 = float(1.0 / np.sqrt(4.0 + 2.0 * np.sqrt(2.0)))
    ts = ThieleSmallParameters(fs=45.0, qts=qts_b4, qms=6.0, vas=0.022, sd=0.0135, re=6.0)

    lossy = design_vented_box(ts, alignment="B4")
    assert (lossy.ql, lossy.qp) == (7.0, 60.0)
    assert lossy.f3_hz == pytest.approx(52.25, abs=0.5)
    assert lossy.f3_lossless_hz == pytest.approx(ts.fs, rel=1e-2)

    lossless = design_vented_box(ts, alignment="B4", ql=np.inf, qp=np.inf)
    assert lossless.f3_hz == pytest.approx(lossy.f3_lossless_hz, abs=1e-6)
    assert lossless.f3_lossless_hz == pytest.approx(lossless.f3_hz, abs=1e-9)
