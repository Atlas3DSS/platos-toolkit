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

    def test_layer5_spectral_anisotropy_readout_gate_aniso_vs_iso(
        self,
    ) -> None:
        """Verify KT-1 detects 87% top-k anisotropy and fixes Aniso->Iso."""
        rng = np.random.default_rng(2026)
        d_sem = 64
        d_nuis = 16
        d_tot = 128
        n_tr, n_te = 320, 120

        s_all = rng.standard_normal((n_tr + n_te, d_sem))
        n_a = rng.standard_normal((n_tr + n_te, d_nuis))
        n_b = rng.standard_normal((n_tr + n_te, d_nuis))
        q_a_orth, _ = np.linalg.qr(rng.standard_normal((d_tot, d_tot)))
        q_b_orth, _ = np.linalg.qr(rng.standard_normal((d_tot, d_tot)))

        # Model B puts ~87% of variance into its 16 unaligned nuisance PCs
        sig_nuis_b = float(np.sqrt((d_sem * 0.87) / (d_nuis * 0.13)))
        x_a_raw = np.zeros((n_tr + n_te, d_tot))
        x_a_raw[:, :d_nuis] = 1.0 * n_a
        x_a_raw[:, d_nuis : d_nuis + d_sem] = 1.0 * s_all
        x_a_raw += 0.25 * rng.standard_normal((n_tr + n_te, d_tot))
        x_a = x_a_raw @ q_a_orth.T

        x_b_raw = np.zeros((n_tr + n_te, d_tot))
        x_b_raw[:, :d_nuis] = sig_nuis_b * n_b
        x_b_raw[:, d_nuis : d_nuis + d_sem] = 1.0 * s_all
        x_b_raw += 0.25 * rng.standard_normal((n_tr + n_te, d_tot))
        x_b = x_b_raw @ q_b_orth.T

        sem_basis_a = q_a_orth[:, d_nuis : d_nuis + d_sem]
        sem_basis_b = q_b_orth[:, d_nuis : d_nuis + d_sem]

        # Aniso(B) -> Iso(A): global-scale Procrustes collapses; (I-P_nuis) &
        # Ridge must recover >= +0.25 cosine.
        res_aniso_to_iso = l5.spectral_anisotropy_readout_gate(
            donor_train=x_b[:n_tr],
            recipient_train=x_a[:n_tr],
            donor_eval=x_b[n_tr:],
            recipient_eval=x_a[n_tr:],
            top_k=d_nuis,
            eval_subspace_basis=sem_basis_a,
        )
        self.assertTrue(res_aniso_to_iso["anisotropy_risk_flagged"])
        self.assertTrue(res_aniso_to_iso["aniso_to_iso_regime"])
        self.assertGreater(res_aniso_to_iso["donor_v_k"], 0.80)
        self.assertLess(res_aniso_to_iso["recipient_v_k"], 0.50)
        self.assertLess(
            res_aniso_to_iso["donor_erank"],
            res_aniso_to_iso["recipient_erank"],
        )
        self.assertEqual(
            res_aniso_to_iso["nuisance_projected_procrustes"][
                "nuisance_rank_used"
            ],
            d_nuis,
        )
        self.assertGreaterEqual(
            res_aniso_to_iso["nuisance_proj_gain_cos"], 0.25
        )
        self.assertGreaterEqual(res_aniso_to_iso["ridge_gain_cos"], 0.25)
        self.assertTrue(res_aniso_to_iso["gate_passed"])

        # Iso(A) -> Aniso(B): reproduces direction asymmetry in raw Procrustes
        res_iso_to_aniso = l5.spectral_anisotropy_readout_gate(
            donor_train=x_a[:n_tr],
            recipient_train=x_b[:n_tr],
            donor_eval=x_a[n_tr:],
            recipient_eval=x_b[n_tr:],
            top_k=d_nuis,
            eval_subspace_basis=sem_basis_b,
        )
        self.assertFalse(res_iso_to_aniso["aniso_to_iso_regime"])
        self.assertGreater(
            res_iso_to_aniso["procrustes_global_scale"]["subspace_cos"],
            res_aniso_to_iso["procrustes_global_scale"]["subspace_cos"] + 0.20,
        )

        # Explicit nuisance_basis recovers semantic subspace cleanly
        nuis_basis_b = q_b_orth[:, :d_nuis]
        res_explicit = l5.spectral_anisotropy_readout_gate(
            donor_train=x_b[:n_tr],
            recipient_train=x_a[:n_tr],
            donor_eval=x_b[n_tr:],
            recipient_eval=x_a[n_tr:],
            top_k=d_nuis,
            nuisance_basis=nuis_basis_b,
            eval_subspace_basis=sem_basis_a,
        )
        self.assertGreater(
            res_explicit["nuisance_projected_procrustes"]["subspace_cos"],
            0.80,
        )

    def test_layer5_spectral_gate_iso_nonregression_and_no_leakage(
        self,
    ) -> None:
        """Verify Iso->Iso non-regression, zero eval leakage, and validation."""
        rng = np.random.default_rng(77)
        d_sem = 48
        d_nuis = 12
        d_tot = 96
        n_tr, n_te = 240, 80

        s_all = rng.standard_normal((n_tr + n_te, d_sem))
        q1, _ = np.linalg.qr(rng.standard_normal((d_tot, d_tot)))
        q2, _ = np.linalg.qr(rng.standard_normal((d_tot, d_tot)))

        a_raw = np.zeros((n_tr + n_te, d_tot))
        a_raw[:, :d_nuis] = rng.standard_normal((n_tr + n_te, d_nuis))
        a_raw[:, d_nuis : d_nuis + d_sem] = s_all
        a_raw += 0.2 * rng.standard_normal((n_tr + n_te, d_tot))
        x1 = a_raw @ q1.T

        b_raw = np.zeros((n_tr + n_te, d_tot))
        b_raw[:, :d_nuis] = rng.standard_normal((n_tr + n_te, d_nuis))
        b_raw[:, d_nuis : d_nuis + d_sem] = s_all
        b_raw += 0.2 * rng.standard_normal((n_tr + n_te, d_tot))
        x2 = b_raw @ q2.T

        sem_basis_2 = q2[:, d_nuis : d_nuis + d_sem]
        res_iso = l5.spectral_anisotropy_readout_gate(
            donor_train=x1[:n_tr],
            recipient_train=x2[:n_tr],
            donor_eval=x1[n_tr:],
            recipient_eval=x2[n_tr:],
            top_k=d_nuis,
            eval_subspace_basis=sem_basis_2,
        )
        self.assertFalse(res_iso["anisotropy_risk_flagged"])
        self.assertEqual(
            res_iso["nuisance_projected_procrustes"]["nuisance_rank_used"], 0
        )
        self.assertGreaterEqual(res_iso["nuisance_proj_gain_cos"], -0.02)
        self.assertGreaterEqual(res_iso["ridge_gain_cos"], -0.02)
        self.assertTrue(res_iso["gate_passed"])

        # Pure orthogonal rotation: all three methods recover cosine ~ 1.0
        z_all = rng.standard_normal((200, 32))
        rot_true, _ = np.linalg.qr(rng.standard_normal((32, 32)))
        z_rot = z_all @ rot_true.T
        res_exact = l5.spectral_anisotropy_readout_gate(
            z_all[:150], z_rot[:150], z_all[150:], z_rot[150:], top_k=8
        )
        self.assertGreater(
            res_exact["procrustes_global_scale"]["full_cos"], 0.999
        )
        self.assertGreater(res_exact["regularized_ridge"]["full_cos"], 0.995)
        self.assertTrue(res_exact["gate_passed"])
        res_exact_unreg = l5.spectral_anisotropy_readout_gate(
            z_all[:150],
            z_rot[:150],
            z_all[150:],
            z_rot[150:],
            top_k=8,
            ridge_alpha=0.0,
        )
        self.assertGreater(
            res_exact_unreg["regularized_ridge"]["full_cos"], 0.9999
        )

        # Zero transductive leakage: perturbing eval must not alter train stats
        res_mut = l5.spectral_anisotropy_readout_gate(
            donor_train=x1[:n_tr],
            recipient_train=x2[:n_tr],
            donor_eval=x1[n_tr:] * 100.0 + 50.0,
            recipient_eval=x2[n_tr:] * -3.0,
            top_k=d_nuis,
            eval_subspace_basis=sem_basis_2,
        )
        self.assertEqual(res_iso["donor_erank"], res_mut["donor_erank"])
        self.assertEqual(res_iso["donor_v_k"], res_mut["donor_v_k"])
        self.assertEqual(
            res_iso["procrustes_global_scale"]["global_scale_s"],
            res_mut["procrustes_global_scale"]["global_scale_s"],
        )

        # Input validation checks
        with self.assertRaises(ValueError):
            l5.spectral_anisotropy_readout_gate(
                x1[:1], x2[:1], x1[n_tr:], x2[n_tr:]
            )
        with self.assertRaises(ValueError):
            l5.spectral_anisotropy_readout_gate(
                x1[:n_tr], x2[:n_tr], x1[n_tr:], x2[n_tr:], top_k=0
            )
        with self.assertRaises(ValueError):
            l5.spectral_anisotropy_readout_gate(
                x1[:n_tr], x2[:n_tr], x1[n_tr:], x2[n_tr:], ridge_alpha=-0.1
            )

        # Regression sanity on existing empirical_archive_hole_score
        p_mat = rng.normal(size=(20, 16))
        p_mat /= np.linalg.norm(p_mat, axis=1, keepdims=True)
        mu = p_mat.mean(axis=0)
        mu /= np.linalg.norm(mu)
        a_locked = np.tile(mu, (20, 1))
        hole_res = l5.empirical_archive_hole_score(p_mat, a_locked)
        self.assertEqual(hole_res["classification"], "HOLE")


if __name__ == "__main__":
    unittest.main()
