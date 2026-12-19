#!/usr/bin/env python3
"""Unit tests for #7603 Crossover Knee Finder (M80 Ratchet, M81 Ball, Microkernel, Gear Clearance)."""

import pathlib
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import crossover_knee_m80_m81_s0 as mod


class TestCrossoverKneeM80M81(unittest.TestCase):
    def test_m80_m81_and_auto_router_shapes(self) -> None:
        rng = np.random.default_rng(7)
        xt, yo = mod.generate_hybrid_signal(8, 24, 16, 0.5, rng)
        y = torch.from_numpy(yo)
        p80 = mod.run_m80_ratchet(y)
        p81 = mod.run_m81_ball(y)
        pa, wr = mod.run_auto_collar_router(y)
        self.assertEqual(p80.shape, y.shape)
        self.assertEqual(p81.shape, y.shape)
        self.assertEqual(pa.shape, y.shape)
        self.assertGreaterEqual(wr, 0.0)
        self.assertLessEqual(wr, 1.0)

    def test_mono_and_microkernel_forward_backward(self) -> None:
        x = torch.randn(4, 32)
        d = torch.tensor([0, 1, 2, 3])
        m = mod.MonoDenseModel(32, 64, 16)
        k = mod.MicrokernelTelescopingModel(4, 32, 32, 16)
        m(x, d).sum().backward()
        k(x, d).sum().backward()

    def test_ck_g3_clearance_and_alarm_fast(self) -> None:
        res = mod.eval_ck_g3([401])
        self.assertTrue(res["passed"])
        self.assertGreaterEqual(res["binding_alarm_auroc"], 0.95)


if __name__ == "__main__":
    unittest.main()
