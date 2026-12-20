#!/usr/bin/env python3
"""Test vocal synthesis, resonators and codec reconstruction (#7526)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

if (script_dir := str(Path(__file__).resolve().parent)) not in sys.path:
    sys.path.insert(0, script_dir)

from modal_physics_codec_s0 import (
    ANCIENT_INSTRUMENTS,
    compute_20band_timbre,
    mean_pairwise_cos,
    measure_polyphony_litmus,
    measure_tuvan_metrics,
    synthesize_modal_instrument,
    synthesize_polyphonic_triad,
    synthesize_tuvan_segment,
)


class TestModalPhysicsCodecS0(unittest.TestCase):
    """Test synthesized audio and the modal codec."""

    def test_tuvan_sygyt_and_kargyraa_acoustics(self) -> None:
        """Check drone stability, overtone contrast and subharmonics."""
        syg = synthesize_tuvan_segment(
            "sygyt",
            110.0,
            target_n=9,
            dur_s=1.0,
            q_overtone=58.0,
            overtone_boost=1.45,
        )
        mush = synthesize_tuvan_segment(
            "dense_mush",
            110.0,
            target_n=9,
            dur_s=1.0,
            q_overtone=5.5,
            overtone_boost=0.55,
        )
        ms = measure_tuvan_metrics(syg, 110.0, 9)
        md = measure_tuvan_metrics(mush, 110.0, 9)
        self.assertLess(ms["f0_std_hz"], 3.0)
        self.assertGreaterEqual(ms["overtone_isolation_db"], 12.0)
        self.assertGreater(
            ms["overtone_isolation_db"] - md["overtone_isolation_db"], 8.0
        )

        karg = synthesize_tuvan_segment(
            "kargyraa",
            110.0,
            target_n=6,
            dur_s=1.2,
            q_overtone=26.0,
            overtone_boost=0.85,
            subharmonic_gain=1.15,
        )
        mk = measure_tuvan_metrics(karg, 110.0, 6)
        self.assertGreaterEqual(mk["subharmonic_ratio_db"], -6.0)

    def test_renaissance_meantone_1523_beats_12tet(self) -> None:
        """Compare tuning, vibrato and beating in the two triads."""
        c4 = 261.6256
        mt3 = 1200.0 * math.log2(5.0 / 4.0)
        mt5 = 1200.0 * math.log2(5.0**0.25)
        y_mt = synthesize_polyphonic_triad(
            c4, mt3, mt5, dur_s=2.0, vibrato_cents=0.9
        )
        y_12 = synthesize_polyphonic_triad(
            c4, 400.0, 700.0, dur_s=2.0, vibrato_cents=32.0
        )
        mm = measure_polyphony_litmus(y_mt, c4)
        m12 = measure_polyphony_litmus(y_12, c4)
        self.assertLessEqual(abs(mm["third_cents"] - mt3), 1.0)
        self.assertLess(mm["vibrato_rms_cents"], 4.0)
        self.assertGreaterEqual(
            m12["coincidence_5_4_beat_db"] - mm["coincidence_5_4_beat_db"],
            10.0,
        )

    def test_ancient_resonators_are_distinct(self) -> None:
        """Check the timbre diversity of eight modal instruments."""
        vecs = [
            compute_20band_timbre(synthesize_modal_instrument(spec, dur_s=0.6))
            for spec in ANCIENT_INSTRUMENTS.values()
        ]
        self.assertEqual(len(vecs), 8)
        self.assertLess(mean_pairwise_cos(vecs), 0.72)

    def test_modal_physics_ohc_codec_forward_shape(self) -> None:
        """Check reconstruction shape and finite output values."""
        import torch
        from modal_physics_codec_s0 import ModalPhysicsOHCCodec

        m = ModalPhysicsOHCCodec(dim=20, d_stream=16, delta_slack=0.06)
        x = torch.randn(8, 20)
        y = m(x, x)
        self.assertEqual(tuple(y.shape), (8, 20))
        self.assertTrue(torch.isfinite(y).all().item())


if __name__ == "__main__":
    unittest.main()
