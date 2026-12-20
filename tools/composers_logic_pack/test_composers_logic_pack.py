#!/usr/bin/env python3
"""Test the six layers of the Composer's Logic Pack (#7607)."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import torch

if (
    script_dir := str(pathlib.Path(__file__).resolve().parent)
) not in sys.path:
    sys.path.insert(0, script_dir)

import layer1_diachronic_tuning as l1
import layer2_metric_algebra as l2
import layer4_lossless_prosody_seam as l4
import layer5_bounce_and_parliamentarian as l5
import layer6_ohc_collar as l6


class TestComposersLogicPack(unittest.TestCase):
    """Test tuning, rhythm, prosody and geometric constraints."""

    def test_layer1_diachronic_roughness_and_meantone_vs_12tet(self) -> None:
        """Check roughness order, overtone detection and chart shape."""
        self.assertEqual(len(l1.DIACHRONIC_LATTICES), 20)
        # Pure octave < 5-limit/meantone major 3rd < 12-TET major 3rd <
        # Baltic Sutartines M2 clash < Punk semitone cluster
        r_oct = l1.dyad_roughness_cents((0.0, 1200.0))
        r_meantone_m3 = l1.dyad_roughness_cents(
            (0.0, 386.31)
        )  # Pure beatless 5:4 Quarter-Comma Meantone!
        r_12tet_m3 = l1.dyad_roughness_cents(
            (0.0, 400.0)
        )  # Slightly beating 12-TET M3 (+13.7c sharp)
        r_sutartines = l1.dyad_roughness_cents((0.0, 203.91))
        r_punk = l1.dyad_roughness_cents((0.0, 100.0))
        self.assertLess(r_oct, r_meantone_m3)
        self.assertLess(
            r_meantone_m3, r_12tet_m3
        )  # Subtle Renaissance meantone physics caught!
        self.assertLess(r_12tet_m3, r_sutartines)
        self.assertLess(r_sutartines, r_punk)

        # Ombak beating & Myanmar Hsaing Waing non-zero beating roughness
        r_ombak = l1.dyad_roughness_cents((0.0, 128.0), ombak_beat_hz=6.5)
        r_myanmar = l1.dyad_roughness_cents((0.0, 172.0), ombak_beat_hz=3.5)
        self.assertGreater(r_ombak, 0.05)
        self.assertGreater(r_myanmar, 0.05)

        # Khoomei / Sygyt harmonic whistle verifier distinguishes pinpoint Q
        # peak vs flat mush
        freqs = np.linspace(50.0, 3000.0, 5901)
        f0 = 130.0
        # Pinpoint Sygyt: locked drone F0 + bright 9th harmonic peak (+18 dB)
        pwr_sygyt = np.full_like(freqs, 1e-4)
        for n in range(1, 16):
            amp = 80.0 if n == 9 else (10.0 if n == 1 else 1.0)
            pwr_sygyt += amp * np.exp(-0.5 * ((freqs - n * f0) / 4.0) ** 2)
        res_sygyt = l1.khoomei_overtone_isolation_db(freqs, pwr_sygyt, f0, 9)
        self.assertTrue(res_sygyt["practitioner_discernible_sygyt"])
        self.assertGreater(res_sygyt["whistle_isolation_db"], 15.0)
        # Flat dense mush fails Sygyt check
        pwr_mush = np.full_like(freqs, 1.0)
        res_mush = l1.khoomei_overtone_isolation_db(freqs, pwr_mush, f0, 9)
        self.assertFalse(res_mush["practitioner_discernible_sygyt"])

        # Chart vector finite & 24-dim
        v = l1.diachronic_chart_vector(
            "myanmar_hsaing_waing_7tone",
            dissonance_dial=0.8,
            symmetry_violation_dial=0.9,
        )
        self.assertEqual(v.shape, (24,))
        self.assertTrue(bool(np.all(np.isfinite(v))))

    def test_layer2_metric_conservation_and_symmetry_dial(self) -> None:
        """Check pulse counts, bar lengths and changes in asymmetry."""
        self.assertEqual(sum(l2.bjorklund_euclidean(5, 8)), 5)
        self.assertEqual(len(l2.bjorklund_euclidean(5, 8)), 8)
        dials = [0.0, 0.25, 0.5, 0.75, 1.0]
        for mk, (num, den, _) in l2.ADDITIVE_METERS.items():
            expected = int(round(32 * num / den))
            scores = []
            for d in dials:
                durs, acc = l2.synthesize_metric_bar_durations(
                    mk, symmetry_violation_dial=d
                )
                self.assertEqual(sum(durs), expected)
                scores.append(l2.rhythm_asymmetry_syncopation_score(mk, d))
            self.assertGreater(
                scores[-1],
                scores[0],
                f"Dial did not increase asymmetry on {mk}: {scores}",
            )

    def test_layer4_lossless_fail_closed_and_prosody_align(self) -> None:
        """Check file extensions and syllable coverage for a short lyric."""
        for bad in (
            "track.mp3",
            "voice.aac",
            "clip.opus",
            "song.ogg",
            "raw.m4a",
            "x.MP3",
        ):
            with self.assertRaises(ValueError):
                l4.assert_lossless_audio_path(bad)
        for good in ("master.wav", "archive.flac", "take.FLAC"):
            self.assertEqual(l4.assert_lossless_audio_path(good).name, good)

        durs, _ = l2.synthesize_metric_bar_durations("7/8", 0.3)
        aln = l4.align_lyrics_to_meter(
            "Sing bright dawn over ancient stone", "en_us", durs, lexicon=None
        )
        self.assertGreaterEqual(aln["alignment_coverage"], 0.99)
        self.assertGreaterEqual(aln["total_syllables"], 7)

    def test_layer5_bounce_test_and_parliamentarian_orthogonality(
        self,
    ) -> None:
        """Test probe labels and orthogonality to the prior basis."""
        rng = np.random.default_rng(42)
        d = 32
        mu0 = rng.normal(size=d)
        # True rank-8 prior tangent subspace
        Q_full, _ = np.linalg.qr(rng.normal(size=(d, d)))
        U_prior = Q_full[:, :8]
        U_hole = Q_full[:, 8:16]
        P_prior = U_prior @ U_prior.T

        # Operator T preserves 0.45 of prior span (SHADOW) and kills
        # orthogonal holes (HOLE)
        r = 2.0
        for i in range(8):
            u_sh = U_prior[:, i]
            y_sh = mu0 + 0.45 * (P_prior @ (r * u_sh))
            res_sh = l5.shared_center_bounce_test(
                mu0, u_sh, y_sh, known_distance_r=r
            )
            self.assertEqual(res_sh.classification, "SHADOW")

            u_hl = U_hole[:, i]
            y_hl = mu0 + 0.45 * (P_prior @ (r * u_hl))
            res_hl = l5.shared_center_bounce_test(
                mu0, u_hl, y_hl, known_distance_r=r
            )
            self.assertEqual(res_hl.classification, "HOLE")

        # Parliamentarian delta must be strictly orthogonal to its own prior
        # basis Q_p
        torch.manual_seed(0)
        parl = l5.SubspaceParliamentarianRotator(
            d_model=32,
            chart_dim=24,
            n_rotators=5,
            prior_rank=8,
            rotator_rank=8,
        )
        for up in parl.rot_up:
            torch.nn.init.normal_(up.weight, std=0.1)
        x = torch.randn(2, 6, 32)
        chart = torch.randn(2, 24)
        out, _ = parl(x, chart)
        delta = out - x
        Q_p = parl._prior_basis()
        leak = torch.matmul(delta, Q_p).abs().max().item()
        self.assertLess(leak, 1e-5)

    def test_layer6_ohc_collar_exact_so4_and_frozen_alpha(self) -> None:
        """Check rotation matrices, fixed gain and gradient propagation."""
        torch.manual_seed(13)
        sub = torch.nn.Linear(16, 16, bias=False)
        collar = l6.OHCQuaternionCollar(16, sub, alpha_init=0.01)
        # alpha_res MUST be frozen (buffer, not Parameter)
        self.assertNotIn("alpha_res", dict(collar.named_parameters()))
        X = torch.randn(2, 5, 4, 16)
        Hs = []
        Y = collar(X, capture_H=Hs)
        self.assertEqual(Y.shape, X.shape)
        H = Hs[0].double().reshape(-1, 4, 4)
        orth_err = (
            (
                torch.bmm(H.transpose(-1, -2), H)
                - torch.eye(4, dtype=torch.float64)
            )
            .abs()
            .max()
            .item()
        )
        det_err = (torch.linalg.det(H) - 1.0).abs().max().item()
        self.assertLess(orth_err, 1e-5)
        self.assertLess(det_err, 1e-5)
        Y.sum().backward()


if __name__ == "__main__":
    unittest.main()
