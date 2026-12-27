"""Thiele-Small enclosure alignment synthesis and FDTD loudspeaker telemetry tools.

Provides:
- :class:`ThieleSmallParameters`: Complete electromechanical & acoustic driver model
  with duck-typed :meth:`ThieleSmallParameters.from_driver` constructor.
- :func:`design_sealed_box` / :class:`SealedBoxDesign`: Closed-box synthesis and
  analytical SPL, impedance, excursion, and ``X_max``-limited SPL predictions.
- :func:`design_vented_box` / :class:`VentedBoxDesign`: 4th-order bass-reflex
  synthesis (``B4``, ``QB3``, ``SBB4``), end-corrected port sizing, Mach/chuffing
  limits, organ-pipe resonance prediction, and coupled cone+port transfer functions.
- :class:`DriverTelemetryRecorder`: FDTD callback post-processor extracting complex
  electrical impedance ``Z_e(f) = V(f)/I(f)``, resonance peaks, vented tuning saddle
  ``f_B``, and cone excursion spectrum from any coupled moving-coil driver boundary.
- :class:`PortFluxMonitor`: FDTD callback post-processor measuring area-integrated
  port volume velocity ``U_p(t)``, spatial-peak air velocity, Mach number, and
  turbulence/chuffing risk across circular or rectangular port cross-sections.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from strata_fdtd.analysis.near_to_far import compute_waveform_spectrum

if TYPE_CHECKING:
    from strata_fdtd.core.solver import FDTDSolver

P_REF_PA = 20e-6
ChuffingRisk = Literal["clean", "compression", "chuffing"]
VentedAlignment = Literal["B4", "QB3", "SBB4"]
EndCorrectionMode = Literal["one_flanged", "two_flanged", "both_flanged", "both_free"]

# Exact lossless B4 Q_ts = 1 / sqrt(4 + 2 * sqrt(2))
_QTS_B4_IDEAL = float(1.0 / np.sqrt(4.0 + 2.0 * np.sqrt(2.0)))

# Relative agreement required between a supplied Thiele-Small value and the value implied by the others
TS_CONSISTENCY_RTOL = 0.10


def classify_chuffing_risk(mach_number: float) -> ChuffingRisk:
    """Classify port turbulence / chuffing risk from peak air-flow Mach number.

    Thresholds (Salvatti, Devantier & Button, AES 2002):
        - ``"clean"``: ``Mach < 0.05`` (< ~17.15 m/s in 20 C air)
        - ``"compression"``: ``0.05 <= Mach < 0.10`` (onset of port compression)
        - ``"chuffing"``: ``Mach >= 0.10`` (>= ~34.3 m/s, audible vortex shedding)
    """
    if mach_number < 0.0:
        raise ValueError(f"mach_number must be non-negative, got {mach_number}")
    if mach_number < 0.05:
        return "clean"
    if mach_number < 0.10:
        return "compression"
    return "chuffing"


def _port_end_correction_factor(mode: EndCorrectionMode) -> float:
    """Return dimensionless ``Delta_L / r_p`` port end-correction factor.

    One flanged end adds 0.85 radii and one free end 0.613 radii.
    """
    if mode == "one_flanged":
        return 0.85 + 0.613
    if mode in ("two_flanged", "both_flanged"):
        return 2.0 * 0.85
    if mode == "both_free":
        return 2.0 * 0.613
    raise ValueError(
        f"Unknown end_correction '{mode}'; expected 'one_flanged', "
        f"'two_flanged'/'both_flanged', or 'both_free'"
    )


@dataclass
class ThieleSmallParameters:
    """Electromechanical and acoustic Thiele-Small driver parameters.

    Accepts either standard datasheet values ``(fs, qts, vas, sd, re)`` or
    explicit ``(qes, qms)`` / mechanical primitives ``(bl, mms, cms, rms)`` and
    derives a self-consistent full parameter set on initialization.

    When more values are supplied than needed, each surplus value is checked
    against what the other inputs imply (``fs`` against ``mms`` and ``Vas``,
    ``cms`` against ``Vas``, ``qes`` against ``Bl``, ``qms`` against ``Rms``,
    ``qts`` against ``qes`` and ``qms``) and a :class:`UserWarning` naming the
    conflicting values is raised when they disagree by more than
    ``TS_CONSISTENCY_RTOL`` (10%, loose enough for rounded datasheet figures
    and for datasheets derived with slightly different air constants). The
    supplied values are kept as entered, so rounded datasheet figures pass
    silently while contradictions such as ``fs=45`` with ``mms=0.1`` (which
    imply ``fs = 17.2 Hz``) are reported.
    """

    fs: float
    vas: float
    sd: float
    re: float
    qts: float | None = None
    qes: float | None = None
    qms: float | None = None
    le: float = 0.0
    xmax_m: float = 0.005
    bl: float | None = None
    mms: float | None = None
    cms: float | None = None
    rms: float | None = None
    rho: float = 1.2
    c: float = 343.0

    def __post_init__(self) -> None:
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs}")
        if self.vas <= 0:
            raise ValueError(f"vas must be positive, got {self.vas}")
        if self.sd <= 0:
            raise ValueError(f"sd must be positive, got {self.sd}")
        if self.re <= 0:
            raise ValueError(f"re must be positive, got {self.re}")
        if self.le < 0:
            raise ValueError(f"le must be non-negative, got {self.le}")
        if self.xmax_m <= 0:
            raise ValueError(f"xmax_m must be positive, got {self.xmax_m}")

        supplied = {
            name: getattr(self, name) is not None
            for name in ("qts", "qes", "qms", "bl", "mms", "cms", "rms")
        }

        omega_s = 2.0 * np.pi * self.fs

        # Mechanical compliance & moving mass from Vas and fs if omitted
        if self.cms is None:
            self.cms = float(self.vas / (self.rho * (self.c**2) * (self.sd**2)))
        if self.mms is None:
            self.mms = float(1.0 / ((omega_s**2) * self.cms))

        # Resolve Q factors (Q_ts, Q_es, Q_ms)
        if self.qes is None and self.bl is not None and self.bl > 0:
            self.qes = float(omega_s * self.mms * self.re / (self.bl**2))
        if self.qms is None and self.rms is not None and self.rms > 0:
            self.qms = float(omega_s * self.mms / self.rms)

        if self.qes is not None and self.qms is not None:
            if self.qes <= 0 or self.qms <= 0:
                raise ValueError("qes and qms must be positive")
            derived_qts = (self.qes * self.qms) / (self.qes + self.qms)
            if self.qts is None:
                self.qts = float(derived_qts)
        elif self.qts is not None:
            if self.qts <= 0:
                raise ValueError(f"qts must be positive, got {self.qts}")
            if self.qms is not None:
                if self.qms <= self.qts:
                    raise ValueError(
                        f"qms ({self.qms}) must exceed qts ({self.qts})"
                    )
                self.qes = float((self.qts * self.qms) / (self.qms - self.qts))
            elif self.qes is not None:
                if self.qes <= self.qts:
                    raise ValueError(
                        f"qes ({self.qes}) must exceed qts ({self.qts})"
                    )
                self.qms = float((self.qts * self.qes) / (self.qes - self.qts))
            else:
                # Default mechanical Q typical of low-loss elastomer/cloth suspension
                self.qms = float(max(5.0, 8.0 * self.qts))
                self.qes = float((self.qts * self.qms) / (self.qms - self.qts))
        else:
            raise ValueError(
                "Must specify either qts, (qes and qms), or mechanical/motor (bl, rms)"
            )

        assert self.qes is not None and self.qms is not None and self.qts is not None

        if self.bl is None:
            self.bl = float(np.sqrt(omega_s * self.mms * self.re / self.qes))
        if self.rms is None:
            self.rms = float(omega_s * self.mms / self.qms)

        self._warn_on_inconsistent_inputs(supplied)

    def _warn_on_inconsistent_inputs(self, supplied: dict[str, bool]) -> None:
        """Warn when a supplied value contradicts what the other inputs imply.

        ``supplied`` marks the optional values the caller passed, recorded
        before any of them were derived.
        """
        assert self.qes is not None and self.qms is not None and self.qts is not None
        assert self.bl is not None and self.mms is not None
        assert self.cms is not None and self.rms is not None

        omega_s = 2.0 * np.pi * self.fs
        conflicts: list[str] = []

        def _compare(name: str, given: float, implied: float, basis: str) -> None:
            rel = abs(implied - given) / max(abs(given), 1e-300)
            if rel > TS_CONSISTENCY_RTOL:
                conflicts.append(
                    f"{name}={given:.6g}, but {basis} give {name}={implied:.6g} "
                    f"({rel * 100:.0f}% off, tolerance {TS_CONSISTENCY_RTOL:.0%})"
                )

        if supplied["mms"]:
            _compare(
                "fs (Hz)",
                self.fs,
                float(1.0 / (2.0 * np.pi * np.sqrt(self.mms * self.cms))),
                f"mms={self.mms:.6g} kg and cms={self.cms:.6g} m/N",
            )
        if supplied["cms"]:
            _compare(
                "cms (m/N)",
                self.cms,
                float(self.vas / (self.rho * (self.c**2) * (self.sd**2))),
                f"vas={self.vas:.6g} m^3, sd={self.sd:.6g} m^2, rho={self.rho:g}, c={self.c:g}",
            )
        if supplied["qes"] and supplied["bl"] and self.bl > 0:
            _compare(
                "qes",
                self.qes,
                float(omega_s * self.mms * self.re / (self.bl**2)),
                f"bl={self.bl:.6g}, mms={self.mms:.6g} kg, re={self.re:.6g} ohm "
                f"and fs={self.fs:g} Hz",
            )
        if supplied["qms"] and supplied["rms"] and self.rms > 0:
            _compare(
                "qms",
                self.qms,
                float(omega_s * self.mms / self.rms),
                f"rms={self.rms:.6g}, mms={self.mms:.6g} kg and fs={self.fs:g} Hz",
            )
        if supplied["qts"] and supplied["qes"] and supplied["qms"]:
            _compare(
                "qts",
                self.qts,
                float((self.qes * self.qms) / (self.qes + self.qms)),
                f"qes={self.qes:.6g} and qms={self.qms:.6g}",
            )

        if conflicts:
            warnings.warn(
                "Inconsistent Thiele-Small parameters; the supplied values are kept "
                "as entered:\n  " + "\n  ".join(conflicts),
                UserWarning,
                stacklevel=4,
            )

    @classmethod
    def from_driver(
        cls,
        driver: Any,
        *,
        rho: float = 1.2,
        c: float = 343.0,
        xmax_m: float | None = None,
    ) -> ThieleSmallParameters:
        """Construct :class:`ThieleSmallParameters` from a coupled driver or parameter object.

        Supports both lowercase ``MovingCoilDriver`` / ``MovingCoilPiston``
        (``.re``, ``.bl``, ``.mms``, ``.rms``, ``.cms``, ``.sd``, ``.le``) and
        uppercase ``DriverParameters`` / ``CoupledDriver`` (``.Re``, ``.BL``,
        ``.Mmd``, ``.Rms``, ``.Cms``, ``.Sd``, ``.Le``, adding infinite-baffle air
        mass to dry ``Mmd`` when ``mms`` is omitted).
        """
        src = getattr(driver, "driver", getattr(driver, "params", driver))

        def _req(lower: str, upper: str) -> float:
            val = getattr(src, lower, getattr(src, upper, None))
            if val is None:
                raise AttributeError(
                    f"Driver object {type(src).__name__} has neither '{lower}' nor '{upper}'"
                )
            return float(val)

        re = _req("re", "Re")
        bl = _req("bl", "BL")
        rms = _req("rms", "Rms")
        cms = _req("cms", "Cms")
        sd = _req("sd", "Sd")
        le = float(getattr(src, "le", getattr(src, "Le", 0.0)))

        mms_val = getattr(src, "mms", getattr(src, "Mms", None))
        if mms_val is not None:
            mms = float(mms_val)
        else:
            mmd = _req("mmd", "Mmd")
            baffle_air = 2.0 * (8.0 / 3.0) * rho * float(np.sqrt(sd / np.pi)) ** 3
            mms = float(mmd + baffle_air)

        if xmax_m is None:
            xmax_val = getattr(
                src,
                "xmax_m",
                getattr(src, "xmax", getattr(driver, "xmax_m", 0.005)),
            )
            xmax_m = float(xmax_val) if xmax_val is not None else 0.005

        fs = float(1.0 / (2.0 * np.pi * np.sqrt(mms * cms)))
        vas = float(rho * (c**2) * (sd**2) * cms)
        omega_s = 2.0 * np.pi * fs
        qms = float(omega_s * mms / rms)
        qes = float(omega_s * mms * re / (bl**2))
        qts = float((qes * qms) / (qes + qms))

        return cls(
            fs=fs,
            vas=vas,
            sd=sd,
            re=re,
            qts=qts,
            qes=qes,
            qms=qms,
            le=le,
            xmax_m=float(xmax_m),
            bl=bl,
            mms=mms,
            cms=cms,
            rms=rms,
            rho=rho,
            c=c,
        )

    @property
    def eta0(self) -> float:
        """Half-space reference power efficiency ``eta_0`` (dimensionless fraction)."""
        assert self.qes is not None
        return float(
            (4.0 * (np.pi**2) * (self.fs**3) * self.vas) / ((self.c**3) * self.qes)
        )

    @property
    def sensitivity_2v83_db(self) -> float:
        """Passband half-space sensitivity in dB SPL at 1 m for 2.83 V_rms drive."""
        assert self.bl is not None and self.mms is not None
        p_rms = (self.rho * self.sd * self.bl * 2.83) / (
            2.0 * np.pi * 1.0 * self.re * self.mms
        )
        return float(20.0 * np.log10(max(p_rms, 1e-30) / P_REF_PA))


@dataclass
class SealedBoxDesign:
    """Synthesized closed-box loudspeaker alignment with analytical transfer functions."""

    ts: ThieleSmallParameters
    vb_m3: float
    fc_hz: float
    qtc: float
    f3_hz: float
    alpha: float

    @property
    def vb_liters(self) -> float:
        """Net internal enclosure volume in liters."""
        return 1000.0 * self.vb_m3

    def _solve_circuit(
        self,
        freqs: NDArray[np.floating],
        voltage: float = 2.83,
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
        """Return complex ``(z_elec, current_rms, cone_vel_rms)`` across ``freqs``."""
        f = np.asarray(freqs, dtype=np.float64)
        if np.any(f <= 0):
            raise ValueError("Frequencies must be strictly positive")

        ts = self.ts
        assert ts.cms is not None and ts.mms is not None
        assert ts.rms is not None and ts.bl is not None

        s = 1j * 2.0 * np.pi * f
        c_mb = self.vb_m3 / (ts.rho * (ts.c**2) * (ts.sd**2))
        c_mt = (ts.cms * c_mb) / (ts.cms + c_mb)

        z_mt = ts.rms + s * ts.mms + 1.0 / (s * c_mt)
        z_elec = (ts.re + s * ts.le) + (ts.bl**2) / z_mt
        i_rms = voltage / z_elec
        v_cone_rms = (ts.bl * i_rms) / z_mt
        return (
            np.asarray(z_elec, dtype=np.complex128),
            np.asarray(i_rms, dtype=np.complex128),
            np.asarray(v_cone_rms, dtype=np.complex128),
        )

    def impedance_ohms(self, freqs: NDArray[np.floating]) -> NDArray[np.complex128]:
        """Complex electrical input impedance ``Z_e(f)`` in Ohms."""
        z_elec, _, _ = self._solve_circuit(freqs, voltage=1.0)
        return z_elec

    def excursion_m(
        self,
        freqs: NDArray[np.floating],
        voltage: float = 2.83,
    ) -> NDArray[np.float64]:
        """Peak one-way diaphragm displacement ``x_peak(f)`` in meters for RMS ``voltage``."""
        f = np.asarray(freqs, dtype=np.float64)
        _, _, v_cone_rms = self._solve_circuit(f, voltage=voltage)
        omega = 2.0 * np.pi * f
        x_peak = np.sqrt(2.0) * np.abs(v_cone_rms) / omega
        return np.asarray(x_peak, dtype=np.float64)

    def spl_db(
        self,
        freqs: NDArray[np.floating],
        voltage: float = 2.83,
        distance_m: float = 1.0,
        *,
        radiation_space: Literal["half", "full"] = "half",
    ) -> NDArray[np.float64]:
        """Radiated SPL in dB re 20 uPa at ``distance_m`` for RMS ``voltage``."""
        if distance_m <= 0:
            raise ValueError(f"distance_m must be positive, got {distance_m}")
        f = np.asarray(freqs, dtype=np.float64)
        _, _, v_cone_rms = self._solve_circuit(f, voltage=voltage)
        s = 1j * 2.0 * np.pi * f
        u_dot_rms = np.abs(s * self.ts.sd * v_cone_rms)
        steradians = 2.0 * np.pi if radiation_space == "half" else 4.0 * np.pi
        p_rms = (self.ts.rho * u_dot_rms) / (steradians * distance_m)
        return np.asarray(
            20.0 * np.log10(np.maximum(p_rms, 1e-30) / P_REF_PA), dtype=np.float64
        )

    def max_spl_xmax_db(
        self,
        freqs: NDArray[np.floating],
        distance_m: float = 1.0,
        *,
        radiation_space: Literal["half", "full"] = "half",
    ) -> NDArray[np.float64]:
        """Maximum linear SPL (dB re 20 uPa) constrained by peak cone excursion ``X_max``."""
        f = np.asarray(freqs, dtype=np.float64)
        x_ref = self.excursion_m(f, voltage=2.83)
        spl_ref = self.spl_db(
            f, voltage=2.83, distance_m=distance_m, radiation_space=radiation_space
        )
        gain_db = 20.0 * np.log10(self.ts.xmax_m / np.maximum(x_ref, 1e-30))
        return np.asarray(spl_ref + gain_db, dtype=np.float64)


def design_sealed_box(
    ts: ThieleSmallParameters,
    target_qtc: float = 0.7071067811865475,
    *,
    vb_m3: float | None = None,
) -> SealedBoxDesign:
    """Synthesize a closed-box loudspeaker enclosure from :class:`ThieleSmallParameters`.

    Args:
        ts: Driver Thiele-Small parameters.
        target_qtc: Target total system ``Q_tc`` (default ``1/sqrt(2) = 0.7071``
            maximally-flat Butterworth alignment). Ignored when ``vb_m3`` is set.
        vb_m3: Optional explicit net internal volume in m^3.

    Returns:
        :class:`SealedBoxDesign` containing ``(vb_m3, fc_hz, qtc, f3_hz)`` and
        analytical response predictors.
    """
    assert ts.qts is not None
    if vb_m3 is None:
        if target_qtc <= ts.qts:
            raise ValueError(
                f"target_qtc ({target_qtc:.4f}) must exceed driver qts ({ts.qts:.4f}) "
                f"for a passive sealed enclosure"
            )
        alpha = (target_qtc / ts.qts) ** 2 - 1.0
        vb = ts.vas / alpha
        qtc = float(target_qtc)
    else:
        if vb_m3 <= 0:
            raise ValueError(f"vb_m3 must be positive, got {vb_m3}")
        vb = float(vb_m3)
        alpha = ts.vas / vb
        qtc = float(ts.qts * np.sqrt(1.0 + alpha))

    fc_hz = float(ts.fs * np.sqrt(1.0 + alpha))
    term = 0.5 / (qtc**2) - 1.0
    f3_hz = float(fc_hz * np.sqrt(term + np.sqrt(term**2 + 1.0)))

    return SealedBoxDesign(
        ts=ts,
        vb_m3=float(vb),
        fc_hz=fc_hz,
        qtc=qtc,
        f3_hz=f3_hz,
        alpha=float(alpha),
    )


@dataclass
class VentedBoxDesign:
    """Synthesized 4th-order bass-reflex loudspeaker alignment and port geometry.

    ``vb_m3`` and ``fb_hz`` come from the lossless Thiele-Small alignment
    tables, while ``f3_hz`` and every predicted response (:meth:`spl_db`,
    :meth:`impedance_ohms`, ...) include the enclosure leakage ``ql`` and port
    ``qp`` losses. Losses pull the cutoff up, so ``f3_hz`` exceeds the lossless
    figure given by :attr:`f3_lossless_hz`.
    """

    ts: ThieleSmallParameters
    alignment: str
    vb_m3: float
    fb_hz: float
    f3_hz: float
    alpha: float
    h: float
    port_diameter_m: float
    port_length_m: float
    effective_port_length_m: float
    end_correction_m: float
    min_port_diameter_m: float
    port_organ_freq_hz: float
    end_correction_mode: EndCorrectionMode
    ql: float = 7.0
    qp: float = 60.0

    @property
    def vb_liters(self) -> float:
        """Net internal enclosure volume in liters."""
        return 1000.0 * self.vb_m3

    @property
    def port_area_m2(self) -> float:
        """Port cross-sectional area ``S_p`` in m^2."""
        return float(np.pi * (0.5 * self.port_diameter_m) ** 2)

    @property
    def f3_lossless_hz(self) -> float:
        """-3 dB cutoff of this ``V_b`` / ``f_B`` with no box or port losses.

        This is the textbook alignment figure (for an exact ``B4`` it equals
        ``f_s``); :attr:`f3_hz` is the same box with its ``ql`` / ``qp`` losses.
        """
        return _vented_f3_hz(replace(self, ql=np.inf, qp=np.inf))

    def _solve_circuit(
        self,
        freqs: NDArray[np.floating],
        voltage: float = 2.83,
    ) -> tuple[
        NDArray[np.complex128],
        NDArray[np.complex128],
        NDArray[np.complex128],
        NDArray[np.complex128],
    ]:
        """Solve coupled 4th-order electrical-mechanical-enclosure-port network.

        Returns:
            Tuple ``(z_elec, v_cone_rms, u_cone_rms, u_port_rms)`` where ``u_cone_rms``
            and ``u_port_rms`` are outward RMS volume velocities (m^3/s).
        """
        f = np.asarray(freqs, dtype=np.float64)
        if np.any(f <= 0):
            raise ValueError("Frequencies must be strictly positive")

        ts = self.ts
        assert ts.cms is not None and ts.mms is not None
        assert ts.rms is not None and ts.bl is not None

        s = 1j * 2.0 * np.pi * f
        omega_b = 2.0 * np.pi * self.fb_hz

        # Acoustic enclosure compliance C_ab and port acoustic inertance M_ap
        c_ab = self.vb_m3 / (ts.rho * (ts.c**2))
        m_ap = 1.0 / ((omega_b**2) * c_ab)

        # Enclosure leakage Q_L (parallel acoustic resistance R_ab) and port Q_P (series R_ap)
        if np.isfinite(self.ql) and self.ql > 0:
            y_ab = s * c_ab + (omega_b * c_ab) / self.ql
        else:
            y_ab = s * c_ab
        z_ab = 1.0 / y_ab

        r_ap = (
            (omega_b * m_ap) / self.qp
            if (np.isfinite(self.qp) and self.qp > 0)
            else 0.0
        )
        z_ap = s * m_ap + r_ap

        # Parallel box+port acoustic impedance reflected to diaphragm area S_d^2
        z_a_load = (z_ab * z_ap) / (z_ab + z_ap)
        z_m_driver = ts.rms + s * ts.mms + 1.0 / (s * ts.cms)
        z_m_total = z_m_driver + (ts.sd**2) * z_a_load

        z_elec = (ts.re + s * ts.le) + (ts.bl**2) / z_m_total
        i_rms = voltage / z_elec
        v_cone_rms = (ts.bl * i_rms) / z_m_total
        u_cone_rms = ts.sd * v_cone_rms
        # Outward port volume velocity driven by internal box pressure P_box = -Z_a_load * U_d
        u_port_rms = -(z_ab / (z_ab + z_ap)) * u_cone_rms

        return (
            np.asarray(z_elec, dtype=np.complex128),
            np.asarray(v_cone_rms, dtype=np.complex128),
            np.asarray(u_cone_rms, dtype=np.complex128),
            np.asarray(u_port_rms, dtype=np.complex128),
        )

    def impedance_ohms(self, freqs: NDArray[np.floating]) -> NDArray[np.complex128]:
        """Complex electrical input impedance ``Z_e(f)`` showing dual peaks & ``f_B`` saddle."""
        z_elec, _, _, _ = self._solve_circuit(freqs, voltage=1.0)
        return z_elec

    def excursion_m(
        self,
        freqs: NDArray[np.floating],
        voltage: float = 2.83,
    ) -> NDArray[np.float64]:
        """Peak one-way cone displacement ``x_peak(f)`` in meters (exhibits notch at ``f_B``)."""
        f = np.asarray(freqs, dtype=np.float64)
        _, v_cone_rms, _, _ = self._solve_circuit(f, voltage=voltage)
        omega = 2.0 * np.pi * f
        return np.asarray(np.sqrt(2.0) * np.abs(v_cone_rms) / omega, dtype=np.float64)

    def port_velocity_m_s(
        self,
        freqs: NDArray[np.floating],
        voltage: float = 2.83,
    ) -> NDArray[np.float64]:
        """Peak cross-sectional average port air speed ``v_p,peak(f)`` in m/s."""
        f = np.asarray(freqs, dtype=np.float64)
        _, _, _, u_port_rms = self._solve_circuit(f, voltage=voltage)
        v_peak = np.sqrt(2.0) * np.abs(u_port_rms) / self.port_area_m2
        return np.asarray(v_peak, dtype=np.float64)

    def chuffing_risk(
        self,
        freqs: NDArray[np.floating] | None = None,
        voltage: float = 2.83,
    ) -> tuple[float, ChuffingRisk]:
        """Return ``(peak_mach, risk_label)`` across ``freqs`` at RMS ``voltage``."""
        if freqs is None:
            freqs = np.geomspace(max(5.0, 0.25 * self.fb_hz), 4.0 * self.fb_hz, 256)
        v_peak = float(np.max(self.port_velocity_m_s(freqs, voltage=voltage)))
        mach = v_peak / self.ts.c
        return mach, classify_chuffing_risk(mach)

    def spl_db(
        self,
        freqs: NDArray[np.floating],
        voltage: float = 2.83,
        distance_m: float = 1.0,
        *,
        radiation_space: Literal["half", "full"] = "half",
    ) -> NDArray[np.float64]:
        """Total cone + port radiated SPL in dB re 20 uPa at ``distance_m``."""
        if distance_m <= 0:
            raise ValueError(f"distance_m must be positive, got {distance_m}")
        f = np.asarray(freqs, dtype=np.float64)
        _, _, u_cone_rms, u_port_rms = self._solve_circuit(f, voltage=voltage)
        s = 1j * 2.0 * np.pi * f
        u_total_dot = np.abs(s * (u_cone_rms + u_port_rms))
        steradians = 2.0 * np.pi if radiation_space == "half" else 4.0 * np.pi
        p_rms = (self.ts.rho * u_total_dot) / (steradians * distance_m)
        return np.asarray(
            20.0 * np.log10(np.maximum(p_rms, 1e-30) / P_REF_PA), dtype=np.float64
        )

    def max_spl_xmax_db(
        self,
        freqs: NDArray[np.floating],
        distance_m: float = 1.0,
        *,
        radiation_space: Literal["half", "full"] = "half",
    ) -> NDArray[np.float64]:
        """Maximum linear SPL (dB re 20 uPa) constrained by peak cone excursion ``X_max``."""
        f = np.asarray(freqs, dtype=np.float64)
        x_ref = self.excursion_m(f, voltage=2.83)
        spl_ref = self.spl_db(
            f, voltage=2.83, distance_m=distance_m, radiation_space=radiation_space
        )
        gain_db = 20.0 * np.log10(self.ts.xmax_m / np.maximum(x_ref, 1e-30))
        return np.asarray(spl_ref + gain_db, dtype=np.float64)


def _vented_f3_hz(design: VentedBoxDesign) -> float:
    """Locate the low-frequency -3 dB cutoff of ``design`` below its passband.

    The passband plateau is read from the zero-inductance response so that voice
    coil rolloff does not lower the reference level.
    """
    ts = design.ts
    f_ref_band = max(400.0, 10.0 * max(ts.fs, design.fb_hz))
    f_grid = np.geomspace(max(2.0, 0.1 * min(ts.fs, design.fb_hz)), f_ref_band, 1024)
    ts_no_le = ThieleSmallParameters(
        fs=ts.fs,
        vas=ts.vas,
        sd=ts.sd,
        re=ts.re,
        qes=ts.qes,
        qms=ts.qms,
        le=0.0,
        xmax_m=ts.xmax_m,
        rho=ts.rho,
        c=ts.c,
    )
    spl_curve = replace(design, ts=ts_no_le).spl_db(f_grid, voltage=2.83)
    target_db = float(spl_curve[-1]) - 3.0

    # Walk downward from high frequency to find -3 dB roll-off crossing
    f3 = design.fb_hz
    for idx in range(len(f_grid) - 1, 0, -1):
        if spl_curve[idx] >= target_db and spl_curve[idx - 1] < target_db:
            y0, y1 = spl_curve[idx - 1], spl_curve[idx]
            frac = 0.0 if abs(y1 - y0) < 1e-12 else (target_db - y0) / (y1 - y0)
            f3 = float(f_grid[idx - 1] + frac * (f_grid[idx] - f_grid[idx - 1]))
            break
    return f3


def _synthesize_vented_alignment(
    qts: float,
    alignment: VentedAlignment,
) -> tuple[float, float]:
    """Return ``(alpha = Vas / Vb, h = fB / fs)`` for classical Thiele-Small alignments."""
    if alignment == "B4":
        # Continuous generalized B4 locus passing through exact lossless B4
        # (alpha = sqrt(2), h = 1.0) at Q_ts = (4 + 2*sqrt(2))^(-1/2) ~= 0.38268
        alpha = float(np.sqrt(2.0) * ((_QTS_B4_IDEAL / qts) ** 3.0))
        h = float((_QTS_B4_IDEAL / qts) ** 0.9)
        return alpha, h

    if alignment == "QB3":
        # Exact Small analytical Quasi-Butterworth 3rd-order synthesis for Q_ts <= 0.38268
        if qts <= _QTS_B4_IDEAL:
            # Zeroes the w^6 and w^4 terms of the lossless |D(jw)|^2.
            h = float((8.0 * (qts**2) * (1.0 - qts**2)) ** (-0.5))
            alpha = float(0.5 / (qts**2) - 1.0 - (h**2))
            return alpha, h
        # Above B4 boundary, fall back smoothly to generalized B4/C4 locus
        alpha = float(np.sqrt(2.0) * ((_QTS_B4_IDEAL / qts) ** 3.0))
        h = float((_QTS_B4_IDEAL / qts) ** 0.9)
        return alpha, h

    if alignment == "SBB4":
        # Synchronous 4th-order (Hoge / Benson): synchronous tuning f_B = f_s (h = 1)
        h = 1.0
        alpha = float(1.0 / (4.0 * (qts**2)))
        return alpha, h

    raise ValueError(
        f"Unknown vented alignment '{alignment}'; expected 'B4', 'QB3', or 'SBB4'"
    )


def design_vented_box(
    ts: ThieleSmallParameters,
    alignment: VentedAlignment = "B4",
    *,
    vb_m3: float | None = None,
    fb_hz: float | None = None,
    port_diameter_m: float | None = None,
    target_spl_db: float = 105.0,
    end_correction: EndCorrectionMode = "one_flanged",
    max_port_air_speed_m_s: float = 17.0,
    ql: float = 7.0,
    qp: float = 60.0,
) -> VentedBoxDesign:
    """Synthesize a 4th-order vented (bass-reflex) enclosure and circular port.

    Computes optimal internal volume ``V_b`` and tuning ``f_B`` (unless explicitly
    overridden), minimum port diameter to keep peak port air speed below
    ``max_port_air_speed_m_s`` (~17 m/s, Mach 0.05) at ``target_spl_db`` (1 m,
    half-space), physical end-corrected port length ``L_p``, and half-wave organ
    pipe resonance ``f_pipe = c / (2 * L_eff)``.

    ``V_b`` and ``f_B`` come from the classical lossless alignment tables, but
    the reported ``f3_hz`` and every predicted response include the box leakage
    loss ``ql`` and port loss ``qp`` (defaults 7 and 60, typical of a real
    enclosure). Losses pull the cutoff up: the B4 driver with ``f_s = 45 Hz``
    reports ``f3`` of about 52 Hz with the defaults against 45 Hz lossless.
    Pass ``ql=np.inf, qp=np.inf`` for the textbook response, or read
    :attr:`VentedBoxDesign.f3_lossless_hz` for the lossless cutoff of the same
    box; the design records both ``ql`` and ``qp``.
    """
    assert ts.qts is not None
    alpha_auto, h_auto = _synthesize_vented_alignment(ts.qts, alignment)

    if vb_m3 is None:
        vb = float(ts.vas / alpha_auto)
    else:
        if vb_m3 <= 0:
            raise ValueError(f"vb_m3 must be positive, got {vb_m3}")
        vb = float(vb_m3)

    alpha = float(ts.vas / vb)

    if fb_hz is None:
        fb = float(ts.fs * h_auto) if vb_m3 is None else float(ts.fs * (alpha**0.31))
    else:
        if fb_hz <= 0:
            raise ValueError(f"fb_hz must be positive, got {fb_hz}")
        fb = float(fb_hz)

    h = float(fb / ts.fs)

    # Minimum port diameter for v_p,peak < max_port_air_speed_m_s at target_spl_db (1 m, 2*pi)
    p_target_rms = P_REF_PA * (10.0 ** (target_spl_db / 20.0))
    u_port_peak_req = (np.sqrt(2.0) * 1.0 * p_target_rms) / (ts.rho * fb)
    s_port_min = u_port_peak_req / max_port_air_speed_m_s
    min_port_diam = float(2.0 * np.sqrt(s_port_min / np.pi))

    if port_diameter_m is None:
        d_port = min_port_diam
    else:
        if port_diameter_m <= 0:
            raise ValueError(f"port_diameter_m must be positive, got {port_diameter_m}")
        d_port = float(port_diameter_m)

    r_port = 0.5 * d_port
    s_port = float(np.pi * (r_port**2))

    # Helmholtz effective acoustic length L_eff = c^2 * S_p / (4 * pi^2 * f_B^2 * V_b)
    l_eff = float(((ts.c**2) * s_port) / (4.0 * (np.pi**2) * (fb**2) * vb))
    end_corr_factor = _port_end_correction_factor(end_correction)
    delta_l = float(end_corr_factor * r_port)
    l_phys = float(l_eff - delta_l)
    if l_phys < 0.0:
        l_phys = 0.0
        fb_open = ts.c / (2.0 * np.pi) * np.sqrt(s_port / (vb * delta_l))
        warnings.warn(
            f"A {d_port * 1e3:.0f} mm port cannot tune {vb * 1e3:.1f} L to {fb:.1f} Hz: "
            f"even with zero length it tunes to about {fb_open:.1f} Hz. "
            "Use a larger port or a lower tuning.",
            stacklevel=2,
        )
    f_pipe = float(ts.c / (2.0 * l_eff))

    # Construct design with temporary f3, then solve exact -3 dB cutoff from passband plateau
    design = VentedBoxDesign(
        ts=ts,
        alignment=alignment,
        vb_m3=vb,
        fb_hz=fb,
        f3_hz=fb,
        alpha=alpha,
        h=h,
        port_diameter_m=d_port,
        port_length_m=l_phys,
        effective_port_length_m=l_eff,
        end_correction_m=delta_l,
        min_port_diameter_m=min_port_diam,
        port_organ_freq_hz=f_pipe,
        end_correction_mode=end_correction,
        ql=ql,
        qp=qp,
    )

    # Exact -3 dB cutoff (with the design's ql / qp losses) from the zero-inductance passband plateau
    design.f3_hz = _vented_f3_hz(design)
    return design


# =============================================================================
# FDTD Coupled Telemetry Post-Processors
# =============================================================================


@dataclass
class ImpedanceTelemetryResult:
    """Extracted electrical impedance curve and resonance/tuning features."""

    freqs: NDArray[np.float64]
    impedance: NDArray[np.complex128]
    magnitude_ohms: NDArray[np.float64]
    phase_deg: NDArray[np.float64]
    z_min_ohms: float
    z_min_freq_hz: float
    resonance_peaks_hz: NDArray[np.float64]
    resonance_peaks_ohms: NDArray[np.float64]
    fb_saddle_hz: float | None
    fb_saddle_ohms: float | None


class DriverTelemetryRecorder:
    """FDTD callback recorder for duck-typed electrodynamic piston/driver boundaries.

    Records applied terminal voltage ``V(t)``, voice-coil current ``I(t)``,
    cone displacement ``x(t)``, and cone velocity ``v(t)`` from any driver object
    exposing ``.current``, ``.displacement``, ``.velocity``, and ``.voltage``
    (callable ``voltage(t)``, numeric attribute, or explicit ``voltage_fn``).
    """

    def __init__(
        self,
        driver: Any,
        *,
        dt: float | None = None,
        voltage_fn: Callable[[float], float] | None = None,
    ) -> None:
        self.driver = driver
        self.dt = float(dt) if dt is not None else None
        self.voltage_fn = voltage_fn

        self._times: list[float] = []
        self._voltage: list[float] = []
        self._current: list[float] = []
        self._displacement: list[float] = []
        self._velocity: list[float] = []
        self._synced_trace_len: int = 0
        self._record_start: int = 0

    def _pulls_from_record(self) -> bool:
        """True if the driver keeps its own history (``CoupledDriver``) and has no live state."""
        return callable(getattr(self.driver, "record", None)) and not hasattr(
            self.driver, "current"
        )

    def _pull_record(self) -> None:
        """Copy everything the driver has logged since the last ``reset()``."""
        rec = self.driver.record()
        start = self._record_start
        self._times, self._voltage, self._current, self._displacement, self._velocity = (
            np.asarray(rec[name], dtype=np.float64).ravel()[start:].tolist()
            for name in ("time", "voltage", "current", "displacement", "velocity")
        )
        if self.dt is None and len(self._times) >= 2:
            self.dt = float(self._times[1] - self._times[0])

    def _sync_builtin_trace(self) -> bool:
        """Ingest native trace samples from ``MovingCoilPiston.trace`` or ``CoupledDriver.record()``."""
        if self._pulls_from_record():
            self._pull_record()
            return True

        trace = getattr(self.driver, "trace", None)
        if isinstance(trace, list) and len(trace) > self._synced_trace_len:
            for sample in trace[self._synced_trace_len :]:
                self._times.append(float(sample.time))
                self._voltage.append(float(sample.voltage))
                self._current.append(float(sample.current))
                self._displacement.append(float(sample.displacement))
                self._velocity.append(float(sample.velocity))
            self._synced_trace_len = len(trace)
            if self.dt is None and len(self._times) >= 2:
                self.dt = float(self._times[1] - self._times[0])
            return True

        return False

    @property
    def n_samples(self) -> int:
        """Number of recorded telemetry samples."""
        self._sync_builtin_trace()
        return len(self._times)

    @property
    def times(self) -> NDArray[np.float64]:
        self._sync_builtin_trace()
        return np.asarray(self._times, dtype=np.float64)

    @property
    def voltage(self) -> NDArray[np.float64]:
        self._sync_builtin_trace()
        return np.asarray(self._voltage, dtype=np.float64)

    @property
    def current(self) -> NDArray[np.float64]:
        self._sync_builtin_trace()
        return np.asarray(self._current, dtype=np.float64)

    @property
    def displacement(self) -> NDArray[np.float64]:
        self._sync_builtin_trace()
        return np.asarray(self._displacement, dtype=np.float64)

    @property
    def velocity(self) -> NDArray[np.float64]:
        self._sync_builtin_trace()
        return np.asarray(self._velocity, dtype=np.float64)

    def reset(self) -> None:
        """Clear recorded telemetry history."""
        if self._pulls_from_record():
            self._record_start = len(self.driver.record()["time"])
        self._times.clear()
        self._voltage.clear()
        self._current.clear()
        self._displacement.clear()
        self._velocity.clear()
        self._synced_trace_len = 0

    def _read_voltage(self, t: float) -> float:
        if self.voltage_fn is not None:
            return float(self.voltage_fn(t))
        for attr in ("last_voltage", "_last_voltage", "_volts"):
            val = getattr(self.driver, attr, None)
            if val is not None:
                return float(val)
        v_attr = getattr(self.driver, "voltage", 0.0)
        if callable(v_attr):
            return float(v_attr(t))
        return float(v_attr)

    def record_step(self, t: float, *, dt: float | None = None) -> None:
        """Record driver state at physical step time ``t`` (seconds)."""
        if dt is not None and self.dt is None:
            self.dt = float(dt)
        if self._pulls_from_record():
            return  # read from the driver's own log on access
        if self._sync_builtin_trace():
            return
        self._times.append(float(t))
        self._voltage.append(self._read_voltage(float(t)))
        self._current.append(float(getattr(self.driver, "current", 0.0)))
        self._displacement.append(float(getattr(self.driver, "displacement", 0.0)))
        self._velocity.append(float(getattr(self.driver, "velocity", 0.0)))

    def record(self, solver: FDTDSolver) -> None:
        """Record driver telemetry after one ``FDTDSolver.step()`` execution."""
        if self.dt is None:
            self.dt = float(solver.dt)
        # solver._time has already incremented by dt at the end of solver.step()
        t_applied = max(0.0, float(solver._time) - float(solver.dt))
        self.record_step(t_applied, dt=float(solver.dt))

    def make_callback(self, solver: FDTDSolver) -> Callable[[int], None]:
        """Return a per-step callback for ``solver.run(..., callback=...)``."""

        def _callback(_step: int) -> None:
            self.record(solver)

        return _callback

    def _resolve_dt(self) -> float:
        if self.dt is not None:
            return self.dt
        if len(self._times) >= 2:
            return float(self._times[1] - self._times[0])
        raise RuntimeError("DriverTelemetryRecorder requires >= 2 samples or explicit dt")

    def electrical_impedance(
        self,
        freqs: NDArray[np.floating] | None = None,
        *,
        f_min: float = 10.0,
        f_max: float = 500.0,
        n_fft: int | None = None,
        min_peak_prominence_ohms: float = 0.5,
    ) -> ImpedanceTelemetryResult:
        """Compute electrical impedance ``Z_e(f) = V(f) / I(f)`` and resonance features."""
        if self.n_samples < 4:
            raise RuntimeError("Not enough recorded samples to compute impedance")
        dt = self._resolve_dt()
        v_arr = self.voltage
        i_arr = self.current

        if freqs is None:
            fft_len = self.n_samples if n_fft is None else int(n_fft)
            all_freqs = np.asarray(np.fft.rfftfreq(fft_len, dt), dtype=np.float64)
            band = (all_freqs >= f_min) & (all_freqs <= f_max)
            freqs_out = all_freqs[band]
            v_spec = np.fft.rfft(v_arr, n=fft_len)[band]
            i_spec = np.fft.rfft(i_arr, n=fft_len)[band]
        else:
            freqs_out = np.asarray(freqs, dtype=np.float64).ravel()
            v_spec = compute_waveform_spectrum(v_arr, self.n_samples, dt, freqs=freqs_out)
            i_spec = compute_waveform_spectrum(i_arr, self.n_samples, dt, freqs=freqs_out)

        i_mag = np.abs(i_spec)
        floor = max(float(np.max(i_mag)) * 1e-12, 1e-30)
        safe_i = np.where(i_mag >= floor, i_spec, floor)
        z_complex = np.asarray(v_spec / safe_i, dtype=np.complex128)
        mag = np.abs(z_complex)
        phase_deg = np.rad2deg(np.angle(z_complex))

        search_mask = (freqs_out >= f_min) & (freqs_out <= f_max)
        search_idx = np.flatnonzero(search_mask)
        if search_idx.size == 0:
            search_idx = np.arange(freqs_out.size)

        mag_band = mag[search_idx]
        freqs_band = freqs_out[search_idx]

        peak_rel, _ = find_peaks(mag_band, prominence=min_peak_prominence_ohms)
        peaks_hz = freqs_band[peak_rel]
        peaks_ohms = mag_band[peak_rel]

        fb_saddle_hz: float | None = None
        fb_saddle_ohms: float | None = None
        if peak_rel.size >= 2:
            # Vented enclosure saddle between the first two low-frequency impedance peaks
            p0 = int(peak_rel[0])
            p1 = int(peak_rel[1])
            if p1 > p0 + 1:
                sub = mag_band[p0 : p1 + 1]
                s_rel = int(np.argmin(sub))
                fb_saddle_hz = float(freqs_band[p0 + s_rel])
                fb_saddle_ohms = float(sub[s_rel])

        # Minimum impedance above lowest resonance peak (IEC 60268-5) or overall band minimum
        if peak_rel.size >= 1 and int(peak_rel[-1]) < mag_band.size - 1:
            after_peaks = mag_band[int(peak_rel[-1]) :]
            after_freqs = freqs_band[int(peak_rel[-1]) :]
            min_idx = int(np.argmin(after_peaks))
            z_min = float(after_peaks[min_idx])
            z_min_f = float(after_freqs[min_idx])
        else:
            min_idx = int(np.argmin(mag_band))
            z_min = float(mag_band[min_idx])
            z_min_f = float(freqs_band[min_idx])

        return ImpedanceTelemetryResult(
            freqs=freqs_out,
            impedance=z_complex,
            magnitude_ohms=mag,
            phase_deg=phase_deg,
            z_min_ohms=z_min,
            z_min_freq_hz=z_min_f,
            resonance_peaks_hz=np.asarray(peaks_hz, dtype=np.float64),
            resonance_peaks_ohms=np.asarray(peaks_ohms, dtype=np.float64),
            fb_saddle_hz=fb_saddle_hz,
            fb_saddle_ohms=fb_saddle_ohms,
        )

    def excursion_spectrum(
        self,
        freqs: NDArray[np.floating] | None = None,
        *,
        per_volt: bool = True,
        n_fft: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute diaphragm displacement magnitude spectrum (m/V if ``per_volt`` else m)."""
        if self.n_samples < 4:
            raise RuntimeError("Not enough recorded samples to compute excursion spectrum")
        dt = self._resolve_dt()
        x_arr = self.displacement
        v_arr = self.voltage

        if freqs is None:
            fft_len = self.n_samples if n_fft is None else int(n_fft)
            freqs_out = np.asarray(np.fft.rfftfreq(fft_len, dt), dtype=np.float64)
            x_spec = np.fft.rfft(x_arr, n=fft_len)
            v_spec = np.fft.rfft(v_arr, n=fft_len)
        else:
            freqs_out = np.asarray(freqs, dtype=np.float64).ravel()
            x_spec = compute_waveform_spectrum(x_arr, self.n_samples, dt, freqs=freqs_out)
            v_spec = compute_waveform_spectrum(v_arr, self.n_samples, dt, freqs=freqs_out)

        if not per_volt:
            return freqs_out, np.asarray(np.abs(x_spec), dtype=np.float64)

        v_mag = np.abs(v_spec)
        floor = max(float(np.max(v_mag)) * 1e-12, 1e-30)
        safe_v = np.where(v_mag >= floor, v_mag, floor)
        return freqs_out, np.asarray(np.abs(x_spec) / safe_v, dtype=np.float64)


@dataclass
class PortChuffingReport:
    """Aerodynamic port flux & chuffing telemetry assessment."""

    freqs: NDArray[np.float64]
    port_velocity_per_volt: NDArray[np.float64]
    peak_velocity_m_s: float
    mach_number: float
    chuffing_risk: ChuffingRisk
    port_area_m2: float


class PortFluxMonitor:
    """FDTD callback monitor integrating volume velocity and peak speed across a port plane.

    Supports circular ports (``radius``) or rectangular slot ports (``size=(w, h)``)
    oriented perpendicular to ``normal_axis`` (``"x"``, ``"y"``, ``"z"``) with
    optional ``outward_sign`` (``+1`` or ``-1``).
    """

    def __init__(
        self,
        center: tuple[float, float, float],
        normal_axis: Literal["x", "y", "z"],
        *,
        radius: float | None = None,
        size: tuple[float, float] | None = None,
        outward_sign: float = 1.0,
        c: float = 343.0,
    ) -> None:
        if (radius is None) == (size is None):
            raise ValueError("Specify exactly one of radius (circular) or size (rectangular)")
        if radius is not None and radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}")
        if size is not None and (size[0] <= 0 or size[1] <= 0):
            raise ValueError(f"size dimensions must be positive, got {size}")
        if normal_axis not in ("x", "y", "z"):
            raise ValueError(f"normal_axis must be 'x', 'y', or 'z', got {normal_axis}")

        self.center = (float(center[0]), float(center[1]), float(center[2]))
        self.normal_axis: Literal["x", "y", "z"] = normal_axis
        self.radius = float(radius) if radius is not None else None
        self.size = (float(size[0]), float(size[1])) if size is not None else None
        self.outward_sign = 1.0 if outward_sign >= 0 else -1.0
        self.c = float(c)
        self.dt: float | None = None

        self._initialized = False
        self._plane_idx: int = 0
        self._mask_2d: NDArray[np.bool_] | None = None
        self._cell_areas: NDArray[np.float64] | None = None
        self._port_area_m2: float = 0.0

        self._times: list[float] = []
        self._volume_velocity: list[float] = []
        self._spatial_peak_velocity: list[float] = []

    def initialize(self, solver: FDTDSolver) -> None:
        """Bind cross-section mask and staggered velocity face plane on ``solver.grid``."""
        grid = solver.grid
        self.dt = float(solver.dt)
        self.c = float(solver.c)
        cx, cy, cz = self.center

        if self.normal_axis == "x":
            face_x = 0.5 * (grid.x_coords[:-1] + grid.x_coords[1:])
            idx = int(np.argmin(np.abs(face_x - cx)))
            uu, vv = np.meshgrid(grid.y_coords - cy, grid.z_coords - cz, indexing="ij")
            areas_2d = np.outer(grid.dy, grid.dz)
            air_plane = solver.geometry[idx, :, :] & solver.geometry[idx + 1, :, :]
        elif self.normal_axis == "y":
            face_y = 0.5 * (grid.y_coords[:-1] + grid.y_coords[1:])
            idx = int(np.argmin(np.abs(face_y - cy)))
            uu, vv = np.meshgrid(grid.x_coords - cx, grid.z_coords - cz, indexing="ij")
            areas_2d = np.outer(grid.dx, grid.dz)
            air_plane = solver.geometry[:, idx, :] & solver.geometry[:, idx + 1, :]
        else:
            face_z = 0.5 * (grid.z_coords[:-1] + grid.z_coords[1:])
            idx = int(np.argmin(np.abs(face_z - cz)))
            uu, vv = np.meshgrid(grid.x_coords - cx, grid.y_coords - cy, indexing="ij")
            areas_2d = np.outer(grid.dx, grid.dy)
            air_plane = solver.geometry[:, :, idx] & solver.geometry[:, :, idx + 1]

        if self.radius is not None:
            geom_mask = (uu**2 + vv**2) <= (self.radius**2)
        else:
            assert self.size is not None
            geom_mask = (np.abs(uu) <= 0.5 * self.size[0]) & (
                np.abs(vv) <= 0.5 * self.size[1]
            )

        active_mask = geom_mask & air_plane
        if not np.any(active_mask):
            # Fall back to geometric cross-section if geometry mask hasn't carved port yet
            active_mask = geom_mask
        if not np.any(active_mask):
            raise ValueError(
                f"PortFluxMonitor cross-section at {self.center} contains zero grid cells"
            )

        self._plane_idx = idx
        self._mask_2d = active_mask
        self._cell_areas = areas_2d[active_mask].astype(np.float64)
        self._port_area_m2 = float(np.sum(self._cell_areas))
        self._initialized = True

    @property
    def port_area_m2(self) -> float:
        """Discretized open port cross-sectional area in m^2."""
        if self._port_area_m2 > 0:
            return self._port_area_m2
        if self.radius is not None:
            return float(np.pi * (self.radius**2))
        assert self.size is not None
        return float(self.size[0] * self.size[1])

    @property
    def n_samples(self) -> int:
        return len(self._volume_velocity)

    @property
    def times(self) -> NDArray[np.float64]:
        return np.asarray(self._times, dtype=np.float64)

    @property
    def volume_velocity(self) -> NDArray[np.float64]:
        """Area-integrated volume velocity ``U_p(t)`` in m^3/s."""
        return np.asarray(self._volume_velocity, dtype=np.float64)

    @property
    def spatial_peak_velocity(self) -> NDArray[np.float64]:
        """Instantaneous spatial maximum ``max |v_n(x, t)|`` across port plane in m/s."""
        return np.asarray(self._spatial_peak_velocity, dtype=np.float64)

    @property
    def peak_velocity_m_s(self) -> float:
        """Peak recorded air speed across all timesteps and port cells in m/s."""
        if not self._spatial_peak_velocity:
            return 0.0
        return float(np.max(self._spatial_peak_velocity))

    @property
    def mach_number(self) -> float:
        """Peak recorded port Mach number ``v_peak / c``."""
        return self.peak_velocity_m_s / self.c

    @property
    def chuffing_risk(self) -> ChuffingRisk:
        """Chuffing risk classification for the recorded simulation amplitude."""
        return classify_chuffing_risk(self.mach_number)

    def reset(self) -> None:
        """Clear recorded flux history."""
        self._times.clear()
        self._volume_velocity.clear()
        self._spatial_peak_velocity.clear()

    def record(self, solver: FDTDSolver) -> None:
        """Record one timestep of port volume velocity and spatial-peak air speed."""
        if not self._initialized:
            self.initialize(solver)
        assert self._mask_2d is not None and self._cell_areas is not None

        if self.normal_axis == "x":
            v_plane = solver.vx[self._plane_idx, :, :]
        elif self.normal_axis == "y":
            v_plane = solver.vy[:, self._plane_idx, :]
        else:
            v_plane = solver.vz[:, :, self._plane_idx]

        v_port = self.outward_sign * v_plane[self._mask_2d].astype(np.float64)
        u_p = float(np.sum(v_port * self._cell_areas))
        v_max = float(np.max(np.abs(v_port)))

        t_step = max(0.0, float(solver._time) - float(solver.dt))
        self._times.append(t_step)
        self._volume_velocity.append(u_p)
        self._spatial_peak_velocity.append(v_max)

    def make_callback(self, solver: FDTDSolver) -> Callable[[int], None]:
        """Return a per-step callback for ``solver.run(..., callback=...)``."""

        def _callback(_step: int) -> None:
            self.record(solver)

        return _callback

    def port_velocity_per_volt(
        self,
        freqs: NDArray[np.floating],
        excitation: Any,
    ) -> NDArray[np.float64]:
        """Compute transfer magnitude ``|v_port(f) / V(f)|`` in (m/s)/V across ``freqs``.

        Args:
            freqs: Target frequencies in Hz.
            excitation: Voltage waveform object (``.waveform(t, dt)``), callable,
                or 1D voltage sample array of length ``n_samples``.
        """
        if self.n_samples < 2 or self.dt is None:
            raise RuntimeError("PortFluxMonitor has insufficient recorded samples")
        f = np.asarray(freqs, dtype=np.float64).ravel()
        u_spec = compute_waveform_spectrum(
            self.volume_velocity, self.n_samples, self.dt, freqs=f
        )
        v_in_spec = compute_waveform_spectrum(
            excitation, self.n_samples, self.dt, freqs=f
        )

        # Include spatial velocity profile crest factor (parabolic/boundary-layer peaking)
        mean_time_peak = float(np.max(np.abs(self.volume_velocity))) / max(
            self.port_area_m2, 1e-12
        )
        profile_factor = (
            self.peak_velocity_m_s / mean_time_peak if mean_time_peak > 1e-15 else 1.0
        )

        v_in_mag = np.abs(v_in_spec)
        floor = max(float(np.max(v_in_mag)) * 1e-12, 1e-30)
        safe_vin = np.where(v_in_mag >= floor, v_in_mag, floor)

        v_mean_per_volt = np.abs(u_spec) / (self.port_area_m2 * safe_vin)
        return np.asarray(profile_factor * v_mean_per_volt, dtype=np.float64)

    def assess_chuffing(
        self,
        freqs: NDArray[np.floating],
        excitation: Any,
        *,
        drive_voltage_rms: float = 2.83,
    ) -> PortChuffingReport:
        """Evaluate port air velocity per volt and Mach/chuffing risk at ``drive_voltage_rms``."""
        f = np.asarray(freqs, dtype=np.float64).ravel()
        vel_per_volt = self.port_velocity_per_volt(f, excitation)
        v_peak = float(np.sqrt(2.0) * drive_voltage_rms * np.max(vel_per_volt))
        mach = v_peak / self.c
        return PortChuffingReport(
            freqs=f,
            port_velocity_per_volt=vel_per_volt,
            peak_velocity_m_s=v_peak,
            mach_number=mach,
            chuffing_risk=classify_chuffing_risk(mach),
            port_area_m2=self.port_area_m2,
        )


__all__ = [
    "ChuffingRisk",
    "DriverTelemetryRecorder",
    "EndCorrectionMode",
    "ImpedanceTelemetryResult",
    "PortChuffingReport",
    "PortFluxMonitor",
    "SealedBoxDesign",
    "ThieleSmallParameters",
    "VentedAlignment",
    "VentedBoxDesign",
    "classify_chuffing_risk",
    "design_sealed_box",
    "design_vented_box",
]
