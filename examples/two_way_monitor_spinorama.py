#!/usr/bin/env python3
"""
Example: Two-Way Studio Monitor Design & ANSI/CTA-2034 Spinorama
================================================================

End-to-end loudspeaker engineering workflow using ``strata_fdtd``:

1. **Thiele-Small Bass-Reflex Synthesis**:
   - Models a 5.25" studio monitor mid-woofer and synthesizes a 4th-order
     ``B4`` vented enclosure, end-corrected circular port, cone excursion
     notch, dual-peak electrical impedance, and port Mach/chuffing telemetry.
2. **3D FDTD Cabinet Diffraction & Directivity Simulation**:
   - Builds an edge-rounded 2-way monitor cabinet with
     ``LoudspeakerEnclosure(..., baffle_rounding=...)`` and
     ``build_free_field_domain(...)``.
   - Excites the baffle-mounted drivers in a compact near-field FDTD domain
     with PML absorbing boundaries while capturing the staggered Huygens
     surface via ``NearFieldBox``.
3. **Kirchhoff-Helmholtz Far-Field Spinorama (ANSI/CTA-2034-A)**:
   - Projects to a 2.0 m anechoic measurement sphere (70 orbit points) and
     computes On-Axis, Listening Window, Early Reflections, Sound Power,
     Directivity Indices (SP DI & ER DI), and -6 dB horizontal/vertical
     beamwidths.
   - Sound Power uses exact solid-angle weights rather than the rounded table
     in CTA-2034-A Appendix A, so SP DI can differ slightly from published
     spinoramas; the other curves do not depend on the weights.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Force headless-safe Agg backend before importing pyplot
os.environ.setdefault("MPLBACKEND", "Agg")

# Ensure this checkout's src/strata_fdtd is used even if invoked from a shared
# scikit-build-core editable .venv belonging to another git worktree.
_LOCAL_SRC = Path(__file__).resolve().parents[1] / "src"
_LOCAL_PKG = _LOCAL_SRC / "strata_fdtd"
if _LOCAL_PKG.is_dir():
    if str(_LOCAL_SRC) not in sys.path:
        sys.path.insert(0, str(_LOCAL_SRC))
    for _finder in sys.meta_path:
        _known = getattr(_finder, "known_source_files", None)
        if isinstance(_known, dict) and "strata_fdtd" in _known:
            _old_pkg = str(Path(_known["strata_fdtd"]).resolve().parent)
            _new_pkg = str(_LOCAL_PKG)
            if _old_pkg != _new_pkg:
                _finder.known_source_files = {
                    k: (
                        _new_pkg + v[len(_old_pkg) :]
                        if v.startswith(_old_pkg)
                        and Path(_new_pkg + v[len(_old_pkg) :]).exists()
                        else v
                    )
                    for k, v in _known.items()
                }
                _sublocs = getattr(_finder, "submodule_search_locations", None)
                if isinstance(_sublocs, dict):
                    for _pkg_key, _locs in _sublocs.items():
                        _sublocs[_pkg_key] = [
                            _new_pkg + p[len(_old_pkg) :]
                            if p.startswith(_old_pkg)
                            else p
                            for p in _locs
                        ]

import numpy as np  # noqa: E402

from strata_fdtd import (  # noqa: E402
    PML,
    FDTDSolver,
    GaussianPulse,
    LoudspeakerEnclosure,
)
from strata_fdtd.analysis import (  # noqa: E402
    NearFieldBox,
    PortFluxMonitor,
    ThieleSmallParameters,
    compute_spinorama,
    compute_waveform_spectrum,
    design_sealed_box,
    design_vented_box,
)


def run_two_way_monitor_demo(
    *,
    resolution: float = 0.012,
    duration: float = 0.0045,
    output_plot: Path | None = None,
) -> dict:
    """Synthesize a 2-way studio monitor and simulate its 3D CTA-2034 Spinorama."""
    # -------------------------------------------------------------------------
    # 1. Thiele-Small Lumped Synthesis (5.25" Studio Mid-Woofer)
    # -------------------------------------------------------------------------
    woofer_ts = ThieleSmallParameters(
        fs=48.0,
        qes=0.42,
        qms=4.8,
        vas=0.011,  # 11.0 L
        sd=0.0088,  # 88 cm^2 effective piston area
        re=5.8,
        le=0.25e-3,
        xmax_m=0.0055,
    )

    sealed = design_sealed_box(woofer_ts, target_qtc=0.7071)
    vented = design_vented_box(
        woofer_ts,
        alignment="B4",
        port_diameter_m=0.042,
        target_spl_db=102.0,
        end_correction="one_flanged",
    )

    lf_freqs = np.geomspace(20.0, 500.0, 200)
    vented_spl = vented.spl_db(lf_freqs, voltage=2.83)
    vented_imp = np.abs(vented.impedance_ohms(lf_freqs))
    vented_exc_mm = 1e3 * vented.excursion_m(lf_freqs, voltage=8.0)
    mach_8v, risk_8v = vented.chuffing_risk(lf_freqs, voltage=8.0)

    print("=" * 68)
    print("Two-Way Studio Monitor — Thiele-Small Synthesis & 3D FDTD Spinorama")
    print("=" * 68)
    print(
        f"Woofer TS      : fs={woofer_ts.fs:.1f} Hz, Qts={woofer_ts.qts:.3f}, "
        f"Vas={woofer_ts.vas * 1e3:.1f} L, Sens(2.83V)={woofer_ts.sensitivity_2v83_db:.1f} dB"
    )
    print(
        f"Sealed Qtc=0.71: Vb={sealed.vb_liters:.2f} L, fc={sealed.fc_hz:.1f} Hz, "
        f"f3={sealed.f3_hz:.1f} Hz"
    )
    print(
        f"Vented B4      : Vb={vented.vb_liters:.2f} L, fB={vented.fb_hz:.1f} Hz, "
        f"f3={vented.f3_hz:.1f} Hz (QL={vented.ql:g}, QP={vented.qp:g}; "
        f"lossless f3={vented.f3_lossless_hz:.1f} Hz)"
    )
    print(
        f"Port Geometry  : D={vented.port_diameter_m * 1e3:.1f} mm, "
        f"L_phys={vented.port_length_m * 1e3:.1f} mm "
        f"(f_pipe={vented.port_organ_freq_hz:.0f} Hz)"
    )
    print(
        f"Port @ 8 V_rms : Mach={mach_8v:.4f} ({mach_8v * woofer_ts.c:.1f} m/s) -> "
        f"risk='{risk_8v}'"
    )
    print("-" * 68)

    # -------------------------------------------------------------------------
    # 2. 3D Cabinet Geometry & Compact Free-Field FDTD Domain
    # -------------------------------------------------------------------------
    width, depth, height = 0.19, 0.22, 0.30  # 19 x 22 x 30 cm studio monitor
    enc = LoudspeakerEnclosure(
        external_size=(width, depth, height),
        wall_thickness=0.018,
        baffle_rounding=0.012,  # 12 mm rounded baffle edges to reduce diffraction
    )

    pulse = GaussianPulse(
        position=(0, 0, 0),
        frequency=1600.0,
        bandwidth=2800.0,
        amplitude=1.0,
    )

    # Coherent broadband excitation across woofer + tweeter for full-band directivity
    cx = 0.5 * width
    enc.add_driver(
        position=(cx, 0.74 * height),
        diameter=0.036,
        baffle_face="front",
        name="tweeter",
        waveform=pulse,
    )
    enc.add_driver(
        position=(cx, 0.38 * height),
        diameter=0.125,
        mounting_depth=0.024,
        baffle_face="front",
        name="woofer",
        waveform=pulse,
    )
    port_len_clamped = min(vented.port_length_m, depth - 0.04)
    enc.add_port(
        position=(cx, 0.14 * height),
        diameter=vented.port_diameter_m,
        length=port_len_clamped,
        baffle_face="back",
    )

    pml_depth = 8
    domain = enc.build_free_field_domain(
        resolution=resolution,
        air_margin=0.05,
        pml_depth=pml_depth,
    )

    solver = FDTDSolver(grid=domain.grid)
    solver.set_geometry(domain.air_mask)
    solver.add_boundary(PML(depth=pml_depth, axis="all"))

    for source in domain.enclosure_translated.get_membrane_sources():
        solver.add_source(source)

    near_box = NearFieldBox.from_solver(solver, bounds=domain.near_field_box_bounds)

    # Monitor rear bass-reflex port air flux during the FDTD run
    ox, oy, oz = domain.enclosure_translated.origin
    port_monitor = PortFluxMonitor(
        center=(ox + cx, oy + depth, oz + 0.14 * height),
        normal_axis="y",
        radius=0.5 * vented.port_diameter_m,
        outward_sign=1.0,
    )

    def _combined_callback(step: int) -> None:
        near_box.record(solver)
        port_monitor.record(solver)

    print(
        f"FDTD Domain    : shape={solver.shape}, dx={resolution * 1e3:.1f} mm, "
        f"Huygens patches={near_box.n_patches}"
    )
    solver.run(duration=duration, callback=_combined_callback)

    # -------------------------------------------------------------------------
    # 3. Kirchhoff-Helmholtz 2.0 m CTA-2034 Spinorama Projection
    # -------------------------------------------------------------------------
    spin_freqs = np.geomspace(250.0, 3500.0, 36)
    ref_spec = compute_waveform_spectrum(
        pulse, near_box.n_samples, solver.dt, freqs=spin_freqs
    )

    spin = compute_spinorama(
        near_box,
        acoustic_center=domain.acoustic_center,
        freqs=spin_freqs,
        distance_m=2.0,
        forward_axis=domain.forward_axis,
        reference_spectrum=ref_spec,
    )

    print(
        f"Spinorama @ 2m : SP-DI(300 Hz)={spin.sound_power_di_db[2]:.2f} dB -> "
        f"SP-DI(3.2 kHz)={spin.sound_power_di_db[-2]:.2f} dB"
    )
    print(
        f"Front/Back     : {spin.front_to_back_db[-2]:.2f} dB @ {spin.freqs[-2]:.0f} Hz, "
        f"H-Beamwidth(-6 dB)={spin.horizontal_beamwidth_deg[-2]:.1f} deg"
    )

    if output_plot is not None:
        try:
            import matplotlib

            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

            ax0 = axes[0]
            ax0.semilogx(lf_freqs, vented_spl, label="Vented B4 SPL (2.83 V / 1 m)")
            ax0.semilogx(
                lf_freqs,
                sealed.spl_db(lf_freqs, voltage=2.83),
                "--",
                label="Sealed Qtc=0.707 SPL",
            )
            ax0.set_title("Thiele-Small Low-Frequency Synthesis")
            ax0.set_xlabel("Frequency (Hz)")
            ax0.set_ylabel("SPL (dB re 20 uPa)")
            ax0.grid(True, which="both", alpha=0.3)
            ax0.legend(loc="lower right")

            ax1 = axes[1]
            rel_offset = float(np.median(spin.on_axis_db)) - 85.0
            ax1.semilogx(spin.freqs, spin.on_axis_db - rel_offset, label="On-Axis")
            ax1.semilogx(
                spin.freqs,
                spin.listening_window_db - rel_offset,
                label="Listening Window",
            )
            ax1.semilogx(
                spin.freqs,
                spin.early_reflections_db - rel_offset,
                label="Early Reflections",
            )
            ax1.semilogx(
                spin.freqs, spin.sound_power_db - rel_offset, label="Sound Power"
            )
            ax1.semilogx(
                spin.freqs, 60.0 + spin.sound_power_di_db, ":", label="60 + SP DI (dB)"
            )
            ax1.set_title("3D FDTD Kirchhoff-Helmholtz CTA-2034 Spinorama (R = 2.0 m)")
            ax1.set_xlabel("Frequency (Hz)")
            ax1.set_ylabel("Normalized Level (dB)")
            ax1.grid(True, which="both", alpha=0.3)
            ax1.legend(loc="best", fontsize=8)

            fig.tight_layout()
            output_plot.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_plot, dpi=140)
            plt.close(fig)
            print(f"Saved Spinorama figure to: {output_plot}")
        except ImportError:
            print("matplotlib not installed; skipping plot export.")

    print("=" * 68)
    return {
        "sealed": sealed,
        "vented": vented,
        "spinorama": spin,
        "vented_impedance_ohms": vented_imp,
        "vented_excursion_mm": vented_exc_mm,
        "port_peak_velocity_m_s": port_monitor.peak_velocity_m_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two-way studio monitor Thiele-Small & 3D FDTD Spinorama demo"
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=0.012,
        help="FDTD grid spacing in meters (default: 0.012 = 12 mm)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0045,
        help="FDTD transient duration in seconds (default: 0.0045 = 4.5 ms)",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default="",
        help="Optional PNG file path to save the Spinorama summary plot",
    )
    args = parser.parse_args()

    plot_path = Path(args.plot) if args.plot else None
    run_two_way_monitor_demo(
        resolution=args.resolution,
        duration=args.duration,
        output_plot=plot_path,
    )


if __name__ == "__main__":
    main()
