"""Post-processing and analysis tools."""

from pathlib import Path as _Path

_THIS_DIR = str(_Path(__file__).resolve().parent)
if _THIS_DIR not in __path__:
    __path__.insert(0, _THIS_DIR)

# Kirchhoff-Helmholtz near-to-far-field radiation projection
from strata_fdtd.analysis.near_to_far import (  # noqa: E402
    BoxBounds,
    NearFieldBox,
    compute_waveform_spectrum,
)

# Thiele-Small loudspeaker alignments & FDTD coupled telemetry
from strata_fdtd.analysis.speaker import (  # noqa: E402
    DriverTelemetryRecorder,
    ImpedanceTelemetryResult,
    PortChuffingReport,
    PortFluxMonitor,
    SealedBoxDesign,
    ThieleSmallParameters,
    VentedBoxDesign,
    classify_chuffing_risk,
    design_sealed_box,
    design_vented_box,
)

# ANSI/CTA-2034-A Spinorama directivity analysis
from strata_fdtd.analysis.spinorama import (  # noqa: E402
    SpinoramaResult,
    beamwidth_deg,
    compute_spinorama,
    cta2034_orbit_points,
    cta2034_sound_power_weights,
)

# Audio frequency weighting (A/C-weighting, SPL)
from strata_fdtd.analysis.weighting import (  # noqa: E402
    apply_weighting,
    calculate_leq,
    calculate_spl,
    weighting_response,
)

__all__ = [
    # Frequency weighting
    "apply_weighting",
    "calculate_spl",
    "calculate_leq",
    "weighting_response",
    # Near-to-far-field Kirchhoff-Helmholtz
    "BoxBounds",
    "NearFieldBox",
    "compute_waveform_spectrum",
    # CTA-2034 Spinorama
    "SpinoramaResult",
    "beamwidth_deg",
    "compute_spinorama",
    "cta2034_orbit_points",
    "cta2034_sound_power_weights",
    # Thiele-Small & speaker telemetry
    "DriverTelemetryRecorder",
    "ImpedanceTelemetryResult",
    "PortChuffingReport",
    "PortFluxMonitor",
    "SealedBoxDesign",
    "ThieleSmallParameters",
    "VentedBoxDesign",
    "classify_chuffing_risk",
    "design_sealed_box",
    "design_vented_box",
]
