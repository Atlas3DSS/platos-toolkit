#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Apache-2.0-WITH-MITNC-1.0
"""Pure-CPU S=0 verification & Brine canary suite for Monkey Trainer."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monkey_trainer as mt


class TestMonkeyTrainerS0(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(20261229)
        n_tr, n_ev, d, k_bits = 1200, 1200, 16, 8
        self.X_tr = self.rng.standard_normal((n_tr, d)).astype(np.float32)
        self.X_ev = self.rng.standard_normal((n_ev, d)).astype(np.float32)

        # Regime axis X[:, 0]: <0 => deterministic host owns bits; >0 => neural student owns bits!
        true_w = self.rng.standard_normal((k_bits, d)).astype(np.float32) * 0.9
        z_true_tr = self.X_tr @ true_w.T
        z_true_ev = self.X_ev @ true_w.T
        self.y_tr = (self.rng.random((n_tr, k_bits)) < (1.0 / (1.0 + np.exp(-z_true_tr)))).astype(np.float32)
        self.y_ev = (self.rng.random((n_ev, k_bits)) < (1.0 / (1.0 + np.exp(-z_true_ev)))).astype(np.float32)

        host_accurate_tr = (self.X_tr[:, 0:1] < 0.2).astype(np.float32)
        host_accurate_ev = (self.X_ev[:, 0:1] < 0.2).astype(np.float32)
        noise_tr = self.rng.standard_normal((n_tr, k_bits)).astype(np.float32) * 2.2
        noise_ev = self.rng.standard_normal((n_ev, k_bits)).astype(np.float32) * 2.2
        self.zh_tr = host_accurate_tr * (3.2 * (2.0 * self.y_tr - 1.0)) + (1.0 - host_accurate_tr) * noise_tr
        self.zh_ev = host_accurate_ev * (3.2 * (2.0 * self.y_ev - 1.0)) + (1.0 - host_accurate_ev) * noise_ev

        # Quantized student whose INT4 codes match true_w sign/structure, but row scales start miscalibrated (0.35x)
        q_int = np.clip(np.round(true_w / 0.25), -7, 7).astype(np.int8)
        init_scales = np.full(k_bits, 0.08, dtype=np.float32)
        self.student0 = mt.FrozenQLinearStudent(q_int=q_int, scales=init_scales)

    def test_axiom0_caller_block(self) -> None:
        with self.assertRaises(PermissionError):
            mt.enforce_axiom0_caller("claude-agent-eval")
        mt.enforce_axiom0_caller("atlas-local-runner")

    def test_toggle_off_exact_zero_parity(self) -> None:
        zs_tr = self.student0.predict_logits(self.X_tr)
        lh_tr = mt.bce_bits_with_logits(self.zh_tr, self.y_tr)
        ls_tr = mt.bce_bits_with_logits(zs_tr, self.y_tr)
        needle = mt.RidgeNeedle.fit(self.X_tr, lh_tr - ls_tr)
        th_ev = needle.deflect(self.X_ev)
        collar = mt.BNTCCollar.fit(self.zh_tr, zs_tr, self.y_tr, needle.deflect(self.X_tr))
        zs_ev = self.student0.predict_logits(self.X_ev)
        z_off_a = collar.mix_logits(self.zh_ev, zs_ev, th_ev, enabled=False)
        z_off_b = collar.mix_logits(self.zh_ev, zs_ev, np.zeros_like(th_ev), enabled=False)
        expected = collar.wh_base * self.zh_ev + collar.wt_base * zs_ev + collar.b_base
        np.testing.assert_array_equal(z_off_a, expected)
        np.testing.assert_array_equal(z_off_b, expected)

    def test_prefix_invariance_under_suffix_mutation(self) -> None:
        zs_tr = self.student0.predict_logits(self.X_tr)
        needle = mt.RidgeNeedle.fit(
            self.X_tr,
            mt.bce_bits_with_logits(self.zh_tr, self.y_tr) - mt.bce_bits_with_logits(zs_tr, self.y_tr),
        )
        collar = mt.BNTCCollar.fit(self.zh_tr, zs_tr, self.y_tr, needle.deflect(self.X_tr))
        seq_a = self.X_ev[:64].copy()
        seq_b = seq_a.copy()
        seq_b[25:] = -seq_b[25:] * 3.7 + 1.2
        th_a, th_b = needle.deflect(seq_a), needle.deflect(seq_b)
        wh_a, wt_a, bm_a = collar.weights_at(th_a)
        wh_b, wt_b, bm_b = collar.weights_at(th_b)
        np.testing.assert_array_equal(th_a[:25], th_b[:25])
        np.testing.assert_array_equal(wh_a[:25], wh_b[:25])
        np.testing.assert_array_equal(wt_a[:25], wt_b[:25])
        np.testing.assert_array_equal(bm_a[:25], bm_b[:25])

    def test_boundary_pulses_locked_off_by_default(self) -> None:
        zs_tr = self.student0.predict_logits(self.X_tr)
        needle = mt.RidgeNeedle.fit(self.X_tr, np.zeros(len(self.X_tr)))
        collar = mt.BNTCCollar.fit(self.zh_tr, zs_tr, self.y_tr, needle.deflect(self.X_tr))
        with self.assertRaises(ValueError):
            mt.train_monkey_frozen_q(
                self.student0, self.X_tr, self.zh_tr, self.y_tr, needle.deflect(self.X_tr), collar,
                enable_boundary_pulses=True,
            )

    def test_zero_int_flips_and_g3_attribution_matrix(self) -> None:
        zs0_tr = self.student0.predict_logits(self.X_tr)
        lh_tr = mt.bce_bits_with_logits(self.zh_tr, self.y_tr)
        ls_tr = mt.bce_bits_with_logits(zs0_tr, self.y_tr)
        needle = mt.RidgeNeedle.fit(self.X_tr, lh_tr - ls_tr)
        th_tr = needle.deflect(self.X_tr)
        th_ev = needle.deflect(self.X_ev)
        collar = mt.BNTCCollar.fit(self.zh_tr, zs0_tr, self.y_tr, th_tr)

        st_ce = mt.train_monkey_frozen_q(self.student0, self.X_tr, self.zh_tr, self.y_tr, th_tr, collar, mode="standalone_ce")
        st_fix = mt.train_monkey_frozen_q(self.student0, self.X_tr, self.zh_tr, self.y_tr, th_tr, collar, mode="fixed_coupled")
        st_mon = mt.train_monkey_frozen_q(self.student0, self.X_tr, self.zh_tr, self.y_tr, th_tr, collar, mode="monkey_bntc_detached")

        self.assertTrue(st_ce.verify_zero_int_flips(self.student0.q_int))
        self.assertTrue(st_fix.verify_zero_int_flips(self.student0.q_int))
        self.assertTrue(st_mon.verify_zero_int_flips(self.student0.q_int))

        def eval_dec(st: mt.FrozenQLinearStudent, bntc_on: bool) -> float:
            zs = st.predict_logits(self.X_ev)
            zmix = collar.mix_logits(self.zh_ev, zs, th_ev, enabled=bntc_on)
            return float(mt.bce_bits_with_logits(zmix, self.y_ev).mean())

        attr = mt.MonkeyTrainerAttribution(
            L00_fixed_train_fixed_decode=eval_dec(st_fix, False),
            L01_fixed_train_bntc_decode=eval_dec(st_fix, True),
            L10_monkey_train_fixed_decode=eval_dec(st_mon, False),
            L11_monkey_train_bntc_decode=eval_dec(st_mon, True),
            L_ce_train_bntc_decode=eval_dec(st_ce, True),
        )
        self.assertLess(attr.decode_only_gain, 0.0)
        self.assertTrue(attr.monkey_survives_g3)

    def test_antigoodhart_harm_head_beats_shuffled_null(self) -> None:
        zs0_tr = self.student0.predict_logits(self.X_tr)
        zeros_tr = np.zeros(len(self.X_tr), dtype=np.float32)
        collar_base = mt.BNTCCollar.fit(self.zh_tr, zs0_tr, self.y_tr, zeros_tr)
        ag_needle, oof_th = mt.fit_antigoodhart_harm_head(self.X_tr, self.zh_tr, zs0_tr, self.y_tr, collar_base)
        ag_collar = mt.BNTCCollar.fit(self.zh_tr, zs0_tr, self.y_tr, oof_th)

        shuf_th = self.rng.permutation(oof_th)
        shuf_collar = mt.BNTCCollar.fit(self.zh_tr, zs0_tr, self.y_tr, shuf_th)

        zs0_ev = self.student0.predict_logits(self.X_ev)
        l_ag = float(mt.bce_bits_with_logits(ag_collar.mix_logits(self.zh_ev, zs0_ev, ag_needle.deflect(self.X_ev)), self.y_ev).mean())
        l_sh = float(mt.bce_bits_with_logits(shuf_collar.mix_logits(self.zh_ev, zs0_ev, self.rng.uniform(-1, 1, len(self.X_ev))), self.y_ev).mean())
        self.assertLess(l_ag, l_sh)


if __name__ == "__main__":
    unittest.main()
