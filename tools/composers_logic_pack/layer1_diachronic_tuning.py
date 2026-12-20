#!/usr/bin/env python3
"""Model historical tuning, roughness and chart features in layers 1 and 3.

The lattices keep their cent offsets. Roughness estimates use the
critical bandwidth models of Plomp and Levelt (1965) and Sethares
(1993).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class DiachronicLattice:
    """Describe a tuning system, its intervals and beating parameters."""

    lattice_id: str
    era_label: str
    cents: Tuple[float, ...]
    ombak_beat_hz: float = (
        0.0  # Paired bronze-resonator detuning (Javanese/Balinese ombak)
    )
    signature_dyad_cents: Tuple[float, float] = (
        0.0,
        701.955,
    )  # Characteristic vertical interval
    anti_harmony_prior: float = (
        0.0  # 0 = consonant tertian, 1 = high beating/rupture
    )
    is_modern_12tet_minor: bool = False


# 12 Distinct Diachronic Pitch Lattices spanning pre-tertian, non-Western
# microtonal,
# beating bronze, Baltic M2 polyphony, French rupture, Jazz altered, and Punk
# noise.
DIACHRONIC_LATTICES: Dict[str, DiachronicLattice] = {
    "modern_12tet_minor": DiachronicLattice(
        "modern_12tet_minor",
        "Modern 12-TET Natural Minor (Control)",
        (0.0, 200.0, 300.0, 500.0, 700.0, 800.0, 1000.0),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 700.0),
        anti_harmony_prior=0.10,
        is_modern_12tet_minor=True,
    ),
    "pythagorean_diatonic": DiachronicLattice(
        "pythagorean_diatonic",
        "Pythagorean 3-Limit Open Fifths (Medieval / Organum)",
        (0.0, 203.91, 407.82, 498.04, 701.96, 905.87, 1109.78),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 701.96),
        anti_harmony_prior=0.15,
    ),
    "just_5limit_major": DiachronicLattice(
        "just_5limit_major",
        "5-Limit Just Intonation Pure Triad",
        (0.0, 203.91, 386.31, 498.04, 701.96, 884.36, 1088.27),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 386.31),
        anti_harmony_prior=0.05,
    ),
    "septimal_7limit_blues": DiachronicLattice(
        "septimal_7limit_blues",
        "7-Limit Septimal Harmonic-7th & Tritone",
        (0.0, 231.17, 386.31, 582.51, 701.96, 968.83),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 582.51),
        anti_harmony_prior=0.45,
    ),
    "myanmar_hsaing_waing_7tone": DiachronicLattice(
        "myanmar_hsaing_waing_7tone",
        "Myanmar Hsaing Waing 7-Tone Near-Equidistant",
        (0.0, 172.0, 345.0, 518.0, 690.0, 862.0, 1030.0),
        ombak_beat_hz=3.5,
        signature_dyad_cents=(0.0, 172.0),
        anti_harmony_prior=0.65,
    ),
    "javanese_pelog_ombak": DiachronicLattice(
        "javanese_pelog_ombak",
        "Javanese/Balinese Pelog with Paired Ombak Beating",
        (0.0, 128.0, 278.0, 540.0, 682.0, 818.0, 965.0),
        ombak_beat_hz=6.5,
        signature_dyad_cents=(0.0, 128.0),
        anti_harmony_prior=0.78,
    ),
    "javanese_slendro_ombak": DiachronicLattice(
        "javanese_slendro_ombak",
        "Javanese Slendro 5-Tone Equidistant + Ombak",
        (0.0, 240.0, 480.0, 725.0, 965.0),
        ombak_beat_hz=5.8,
        signature_dyad_cents=(0.0, 240.0),
        anti_harmony_prior=0.60,
    ),
    "arabic_maqam_bayati_24tet": DiachronicLattice(
        "arabic_maqam_bayati_24tet",
        "Classical Arabic Maqam Bayati Neutral 3/4-Tone",
        (0.0, 150.0, 300.0, 500.0, 700.0, 800.0, 1000.0),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 150.0),
        anti_harmony_prior=0.52,
    ),
    "indian_22shruti_bhairav": DiachronicLattice(
        "indian_22shruti_bhairav",
        "Indian 22-Shruti Raga Bhairav (Double Augmented-2nd)",
        (0.0, 90.22, 386.31, 498.04, 701.96, 792.18, 1088.27),
        ombak_beat_hz=1.8,
        signature_dyad_cents=(0.0, 90.22),
        anti_harmony_prior=0.72,
    ),
    "ethiopian_anchihoye": DiachronicLattice(
        "ethiopian_anchihoye",
        "Ethiopian Aksumite Qinit Anchihoye (b2 + #4 + M6)",
        (0.0, 111.73, 498.04, 609.78, 884.36),
        ombak_beat_hz=2.2,
        signature_dyad_cents=(0.0, 111.73),
        anti_harmony_prior=0.75,
    ),
    "baltic_sutartines_m2_clash": DiachronicLattice(
        "baltic_sutartines_m2_clash",
        "Archaic Baltic Sutartines Continuous M2 Clash",
        (0.0, 203.91, 407.82, 611.73, 701.96, 905.87),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 203.91),
        anti_harmony_prior=0.82,
    ),
    "french_rupture_jazz_punk": DiachronicLattice(
        "french_rupture_jazz_punk",
        "French Chromatic Rupture / Bebop Altered / Punk Cluster",
        (0.0, 100.0, 200.0, 300.0, 400.0, 600.0, 700.0, 1000.0, 1100.0),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 100.0),
        anti_harmony_prior=0.95,
    ),
    "tuvan_khoomei_overtone": DiachronicLattice(
        "tuvan_khoomei_overtone",
        "Tuvan/Mongolian Khoomei & Sygyt Pure Harmonic Series (n=6..12 over "
        "Locked F0 Drone)",
        (0.0, 203.91, 386.31, 551.32, 701.96, 840.53, 968.83, 1088.27),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 551.32),
        anti_harmony_prior=0.70,
    ),
    "quarter_comma_meantone_renaissance": DiachronicLattice(
        "quarter_comma_meantone_renaissance",
        "Quarter-Comma Meantone (Pietro Aaron 1523: France/Italy/Spain "
        "Catholic & Protestant Polyphony, Beatless 5:4 = 386.31c)",
        (0.0, 193.16, 386.31, 503.42, 696.58, 889.74, 1082.89),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 386.31),
        anti_harmony_prior=0.08,
    ),
    "persian_dastgah_shur_koron": DiachronicLattice(
        "persian_dastgah_shur_koron",
        "Classical Persian Dastgah-e Shur / Segah (Koron Neutral Second "
        "~135c & Neutral Sixth ~835c)",
        (0.0, 135.0, 294.1, 498.04, 701.96, 835.0, 996.09),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 135.0),
        anti_harmony_prior=0.58,
    ),
    "chinese_guqin_just_sanfen": DiachronicLattice(
        "chinese_guqin_just_sanfen",
        "Classical Chinese Guqin Pure Harmonics & Sanfen Sunyi (5-Limit Hui "
        "Nodes)",
        (0.0, 203.91, 386.31, 701.96, 884.36),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 701.96),
        anti_harmony_prior=0.14,
    ),
    "japanese_gagaku_ritsu_sho": DiachronicLattice(
        "japanese_gagaku_ritsu_sho",
        "Heian Court Japanese Gagaku Ritsu + Sho Aitake Major-Second Cluster "
        "(Zero Minor 3rd)",
        (0.0, 203.91, 498.04, 701.96, 905.87),
        ombak_beat_hz=2.5,
        signature_dyad_cents=(0.0, 203.91),
        anti_harmony_prior=0.68,
    ),
    "west_african_balafon_equiheptatonic": DiachronicLattice(
        "west_african_balafon_equiheptatonic",
        "West African Mande Balafon & Kora Equidistant Heptatonic (~171.4c) "
        "+ Gourd Mirliton Buzz",
        (0.0, 171.43, 342.86, 514.29, 685.71, 857.14, 1028.57),
        ombak_beat_hz=4.8,
        signature_dyad_cents=(0.0, 171.43),
        anti_harmony_prior=0.66,
    ),
    "georgian_sharp_polyphony_neutral": DiachronicLattice(
        "georgian_sharp_polyphony_neutral",
        "Caucasus / Georgian Three-Voice Polyphony (Neutral 3rds ~350c + "
        "Sharp M2/P4/P5 Cadences)",
        (0.0, 196.0, 352.0, 498.04, 701.96, 898.0, 1054.0),
        ombak_beat_hz=0.0,
        signature_dyad_cents=(0.0, 196.0),
        anti_harmony_prior=0.76,
    ),
    "andean_panpipe_overblown_harawi": DiachronicLattice(
        "andean_panpipe_overblown_harawi",
        "High-Andean Quechua/Aymara Siku Hocket & Quena Overblown "
        "Breath-Noise + Septimal #4",
        (0.0, 203.91, 386.31, 582.51, 701.96, 884.36),
        ombak_beat_hz=3.2,
        signature_dyad_cents=(0.0, 582.51),
        anti_harmony_prior=0.55,
    ),
}


def khoomei_overtone_isolation_db(
    spectrum_freqs_hz: Sequence[float],
    spectrum_power: Sequence[float],
    drone_f0_hz: float,
    target_harmonic_n: int,
) -> Dict[str, float]:
    """Measure harmonic isolation in Khoomei and Sygyt spectra.

    Compare the peak at n * F0 with the average of its two neighbors.
    """
    f = np.asarray(spectrum_freqs_hz, dtype=np.float64)
    p = np.asarray(spectrum_power, dtype=np.float64)

    def band_peak(center_hz: float, half_bw_hz: float = 18.0) -> float:
        """Find peak power in the band or return the noise floor."""
        m = (f >= center_hz - half_bw_hz) & (f <= center_hz + half_bw_hz)
        return float(np.max(p[m])) if np.any(m) else 1e-18

    p_tgt = band_peak(target_harmonic_n * drone_f0_hz)
    p_lo = band_peak((target_harmonic_n - 1) * drone_f0_hz)
    p_hi = band_peak((target_harmonic_n + 1) * drone_f0_hz)
    p_sub = band_peak(0.5 * drone_f0_hz)
    p_f0 = band_peak(drone_f0_hz)

    iso_db = 10.0 * math.log10((p_tgt + 1e-18) / (0.5 * (p_lo + p_hi) + 1e-18))
    sub_ratio_db = 10.0 * math.log10((p_sub + 1e-18) / (p_f0 + 1e-18))
    exact_cents_mod1200 = (1200.0 * math.log2(target_harmonic_n)) % 1200.0
    return {
        "target_harmonic_n": int(target_harmonic_n),
        "target_hz": round(target_harmonic_n * drone_f0_hz, 2),
        "exact_harmonic_cents_mod1200": round(exact_cents_mod1200, 2),
        "whistle_isolation_db": round(iso_db, 2),
        "kargyraa_subharmonic_db": round(sub_ratio_db, 2),
        "practitioner_discernible_sygyt": bool(iso_db >= 10.0),
    }


def cents_to_hz(cents: float, f0_hz: float = 261.625565) -> float:
    """Convert a pitch offset in cents to a frequency in hertz."""
    return f0_hz * (2.0 ** (cents / 1200.0))


def harmonic_spectrum(
    f0_hz: float, n_partials: int = 6, rolloff: float = 0.88
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the frequencies and amplitudes of harmonic partials."""
    ks = np.arange(1, n_partials + 1, dtype=np.float64)
    freqs = f0_hz * ks
    amps = rolloff ** (ks - 1.0)
    amps = amps / (np.sum(amps) + 1e-12)
    return freqs, amps


def plomp_levelt_roughness(
    freqs_hz: Sequence[float], amps: Sequence[float]
) -> float:
    """Compute Plomp-Levelt (1965) roughness using Sethares (1993).

      d(f1, f2) = min(a1, a2) * (exp(-b1 * s * df) - exp(-b2 * s * df))
      s = d_star / (s1 * min(f1, f2) + s2), d_star=0.24, s1=0.0207, s2=18.96,
      b1=3.5, b2=5.75
    Returns exact non-negative scalar sensory dissonance (0 = zero beating).
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    a = np.asarray(amps, dtype=np.float64)
    n = len(f)
    if n < 2:
        return 0.0
    # Pairwise upper triangle
    i_idx, j_idx = np.triu_indices(n, 1)
    f_min = np.minimum(f[i_idx], f[j_idx])
    df = np.abs(f[j_idx] - f[i_idx])
    a_min = np.minimum(a[i_idx], a[j_idx])
    s = 0.24 / (0.0207 * f_min + 18.96)
    d = a_min * (np.exp(-3.5 * s * df) - np.exp(-5.75 * s * df))
    return float(np.sum(np.maximum(d, 0.0)))


def dyad_roughness_cents(
    cents_list: Sequence[float],
    f0_hz: float = 261.625565,
    ombak_beat_hz: float = 0.0,
    n_partials: int = 6,
) -> float:
    """Compute chord roughness with optional ombak detuning."""
    all_f: List[np.ndarray] = []
    all_a: List[np.ndarray] = []
    for c in cents_list:
        base_f = cents_to_hz(c, f0_hz)
        fs, ams = harmonic_spectrum(base_f, n_partials=n_partials)
        all_f.append(fs)
        all_a.append(ams)
        if ombak_beat_hz > 0.0:
            fs2, ams2 = harmonic_spectrum(
                base_f + ombak_beat_hz, n_partials=n_partials
            )
            all_f.append(fs2)
            all_a.append(ams2 * 0.85)
    f_cat = np.concatenate(all_f)
    a_cat = np.concatenate(all_a)
    a_cat = a_cat / (np.sum(a_cat) + 1e-12)
    return plomp_levelt_roughness(f_cat, a_cat)


def lattice_deviation_from_12tet_cents(lattice: DiachronicLattice) -> float:
    """Return the mean absolute distance to 12-TET in cents."""
    devs = [abs(c - round(c / 100.0) * 100.0) for c in lattice.cents]
    return float(np.mean(devs))


def diachronic_chart_vector(
    lattice_id: str,
    dissonance_dial: float = 0.5,
    symmetry_violation_dial: float = 0.5,
    ombak_override_hz: float | None = None,
) -> np.ndarray:
    """Encode the tuning and style controls in a 24-element chart.

    - [0..11]: soft-Gaussian 12-bin projection of exact cent lattice (preserves
      microtonal split!)
    - [12]:    mean off-12-TET microtonal deviation (normalized by 50c)
    - [13]:    Plomp-Levelt/Sethares signature dyad roughness
    - [14]:    ombak paired beating rate (normalized by 10 Hz)
    - [15]:    scale cardinality / 12
    - [16]:    explicit dissonance_dial in [0, 1]
    - [17]:    explicit symmetry_violation_dial in [0, 1]
    - [18]:    anti_harmony_prior in [0, 1]
    - [19]:    is_modern_12tet_minor flag (0 or 1)
    - [20..23]: harmonic interval energy summary (minor2/aug2, major2, major3,
      tritone)
    """
    lat = DIACHRONIC_LATTICES[lattice_id]
    ombak = (
        lat.ombak_beat_hz
        if ombak_override_hz is None
        else float(ombak_override_hz)
    )
    vec = np.zeros(24, dtype=np.float32)

    # Soft circular Gaussian binning on 1200-cent circle (sigma=25c preserves
    # microtonal intermediates!)
    centers = np.arange(12, dtype=np.float64) * 100.0
    for c in lat.cents:
        diff = np.abs(((c - centers + 600.0) % 1200.0) - 600.0)
        vec[:12] += np.exp(-0.5 * (diff / 25.0) ** 2).astype(np.float32)
    vec[:12] /= float(np.linalg.norm(vec[:12]) + 1e-8)

    vec[12] = min(1.0, lattice_deviation_from_12tet_cents(lat) / 50.0)
    vec[13] = min(
        1.0,
        dyad_roughness_cents(lat.signature_dyad_cents, ombak_beat_hz=ombak)
        * 5.0,
    )
    vec[14] = min(1.0, ombak / 10.0)
    vec[15] = len(lat.cents) / 12.0
    vec[16] = float(np.clip(dissonance_dial, 0.0, 1.0))
    vec[17] = float(np.clip(symmetry_violation_dial, 0.0, 1.0))
    vec[18] = float(lat.anti_harmony_prior)
    vec[19] = 1.0 if lat.is_modern_12tet_minor else 0.0
    vec[20] = float(
        any(70.0 <= c <= 165.0 for c in lat.cents)
    )  # b2 / neutral 2nd
    vec[21] = float(
        any(165.0 < c <= 245.0 for c in lat.cents)
    )  # M2 / slendro step
    vec[22] = float(any(365.0 <= c <= 420.0 for c in lat.cents))  # M3
    vec[23] = float(
        any(550.0 <= c <= 640.0 for c in lat.cents)
    )  # tritone / Pelog #4
    return vec
