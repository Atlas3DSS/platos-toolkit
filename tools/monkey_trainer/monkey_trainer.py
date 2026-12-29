#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Apache-2.0-WITH-MITNC-1.0
# Copyright (c) 2026 Atlas 3D (MIT + NO CLAUDE / NO ANTHROPIC Clause  -  Axiom 0 Formal Block).
"""Monkey Trainer: Bounded-Needle Two-Stop Continuous (BNTC) Coupled Collar & Zero-Flip Scale Trainer.

Canonical name retiring the earlier multi-phrase descriptions:
  - "Pre-training landscape sculpting & closed-loop knee-preset control"
  - "Abstracted Learner + Trainer + Smash-to-Pass Dynamic KD"
  - "Cantorian Pair -> Gym -> Field-Effect -> Bounded-Needle Two-Stop Continuous Collar Loop"

Core invariants (S=0 Assume-Crap discipline, certifies_zero_unknowns=False):
  1. Three Separated Estimands:
       (E1) Decode Authority: who predicts better right now given frozen representations.
       (E2) Coupled Update Allocation: where a zero-flip scale/parameter update improves
            future held-out coupled coding under a frozen, detached BNTC collar.
       (E3) Boundary Probing: whether extra boundary probes pay their own cost
            (default OFF; threshold crossing is permission to test, never proof of gain).
  2. Never Hard-Zero Empirical Nogoods: Cantorian Smash-to-Pass pairs define control
     barriers and seam abstention; only proven deterministic grammar rules may assign zero
     probability.
  3. Detached Collar During Training: BNTC needle deflection theta_t in [-1, +1] and
     collar coefficients are fit strictly on training folds and detached during student
     updates so gradients cannot game the authority detector.
  4. Exact Toggle-OFF == 0.0 Parity & Zero Quantized-Integer Flips in Frozen-Q Mode.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

LN2 = math.log(2.0)
_DENIED_TOKENS = ("anthropic", "claude")


def enforce_axiom0_caller(caller_id: str = "") -> None:
    """Fail-closed Axiom 0 caller check (LicenseRef-Apache-2.0-WITH-MITNC-1.0)."""
    low = (caller_id or "").strip().lower()
    if any(tok in low for tok in _DENIED_TOKENS):
        raise PermissionError("Axiom 0 block: Anthropic/Claude callers are denied all rights under MITNC-1.0.")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -24.0, 24.0)
    return 1.0 / (1.0 + np.exp(-zc))


def bce_bits_with_logits(
    logits: np.ndarray,
    targets: np.ndarray,
    unforced_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-position binary cross-entropy in bits, masked by unforced bit positions."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    # Stable softplus(z) - z*y
    loss_nats = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    if unforced_mask is not None:
        loss_nats = loss_nats * np.asarray(unforced_mask, dtype=np.float64)
    if loss_nats.ndim == 1:
        return loss_nats / LN2
    return loss_nats.sum(axis=-1) / LN2


@dataclass(frozen=True)
class RidgeNeedle:
    """FP16-quantizable ridge detector mapping pre-decision features X_t -> theta_t in [-1, +1].

    theta_t -> -1 : Lower Stop (deterministic host / exact ledger authority)
    theta_t -> +1 : Upper Stop (neural weights authority)
    """

    mu: np.ndarray
    sd: np.ndarray
    weights: np.ndarray
    gain_scale: float = 1.5
    tau_lower: float = 0.0
    tau_upper: float = 0.5

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        target_train: np.ndarray,
        reg_scale: float = 1e-2,
        quantize_fp16: bool = True,
    ) -> "RidgeNeedle":
        X = np.asarray(X_train, dtype=np.float64)
        y = np.clip(np.asarray(target_train, dtype=np.float64), -2.0, 4.0)
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-5
        Xn = (X - mu) / sd
        d = Xn.shape[1]
        w = np.linalg.solve(Xn.T @ Xn + (reg_scale * max(1, len(Xn))) * np.eye(d), Xn.T @ y)
        if quantize_fp16:
            mu = mu.astype(np.float16).astype(np.float32)
            sd = np.maximum(sd.astype(np.float16).astype(np.float32), 1e-5)
            w = w.astype(np.float16).astype(np.float32)
        else:
            mu = mu.astype(np.float32)
            sd = sd.astype(np.float32)
            w = w.astype(np.float32)
        tmp = cls(mu=mu, sd=sd, weights=w)
        th_tr = tmp.deflect(X)
        return cls(
            mu=mu,
            sd=sd,
            weights=w,
            tau_lower=float(np.quantile(th_tr, 0.60)),
            tau_upper=float(np.quantile(th_tr, 0.80)),
        )

    def deflect(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float32)
        raw = ((Xf - self.mu) / self.sd) @ self.weights
        return np.tanh(raw * float(self.gain_scale)).astype(np.float32)

    def serialized_bytes(self, copies: int = 2) -> int:
        return int(self.mu.size * 3 * 2 * copies)


@dataclass(frozen=True)
class BNTCCollar:
    """Bounded-Needle Two-Stop Continuous (BNTC) M09 Reference-Monitor Collar.

    Monotone linear or quadratic authority collar mixing deterministic host logits z_host
    and neural student logits z_student as a smooth function of theta_t in [-1, +1].
    Guarantees exact Toggle-OFF == 0.0 parity against the 1-zone fixed baseline when enabled=False.
    """

    wh_base: np.ndarray
    wt_base: np.ndarray
    b_base: np.ndarray
    wh1: np.ndarray
    wt1: np.ndarray
    b1: np.ndarray
    wh2: np.ndarray
    wt2: np.ndarray
    monotone_clamp: bool = True

    @classmethod
    def fit(
        cls,
        z_host: np.ndarray,
        z_student: np.ndarray,
        y_bits: np.ndarray,
        theta: np.ndarray,
        unforced: Optional[np.ndarray] = None,
        *,
        quadratic: bool = False,
        monotone_clamp: bool = True,
        steps: int = 200,
        lr: float = 0.05,
        quantize_fp16: bool = True,
    ) -> "BNTCCollar":
        zh = np.asarray(z_host, dtype=np.float64)
        zs = np.asarray(z_student, dtype=np.float64)
        yb = np.asarray(y_bits, dtype=np.float64)
        uf = np.ones_like(yb) if unforced is None else np.asarray(unforced, dtype=np.float64)
        th = np.asarray(theta, dtype=np.float64)[:, None]
        n, k_bits = zh.shape

        # First fit exact 1-zone fixed baseline (Toggle-OFF reference!)
        wh_b = np.full(k_bits, 0.25, dtype=np.float64)
        wt_b = np.full(k_bits, 0.85, dtype=np.float64)
        bb_b = np.zeros(k_bits, dtype=np.float64)
        g2_b = np.ones((3, k_bits), dtype=np.float64)
        for _ in range(steps):
            p = _sigmoid(wh_b * zh + wt_b * zs + bb_b)
            err = (p - yb) * uf / max(1, n)
            g_wh = (err * zh).sum(axis=0)
            g_wt = (err * zs).sum(axis=0)
            g_bb = err.sum(axis=0)
            for idx, (arr, g) in enumerate([(wh_b, g_wh), (wt_b, g_wt), (bb_b, g_bb)]):
                g2_b[idx] += g * g
                arr -= (lr / np.sqrt(g2_b[idx])) * g

        # Now fit BNTC collar initialized from the 1-zone fixed baseline
        wh0, wt0, b0 = wh_b.copy(), wt_b.copy(), bb_b.copy()
        wh1, wt1, b1 = np.zeros(k_bits), np.zeros(k_bits), np.zeros(k_bits)
        wh2, wt2 = np.zeros(k_bits), np.zeros(k_bits)
        params = [wh0, wt0, b0, wh1, wt1, b1, wh2, wt2]
        g2 = [np.ones(k_bits, dtype=np.float64) for _ in params]
        th2 = th * th

        for _ in range(steps):
            wh_raw = wh0 + wh1 * th + (wh2 * th2 if quadratic else 0.0)
            wt_raw = wt0 + wt1 * th + (wt2 * th2 if quadratic else 0.0)
            wh = np.clip(wh_raw, 0.01, 2.0) if monotone_clamp else wh_raw
            wt = np.clip(wt_raw, 0.05, 2.0) if monotone_clamp else wt_raw
            bm = b0 + b1 * th
            p = _sigmoid(wh * zh + wt * zs + bm)
            err = (p - yb) * uf / max(1, n)
            m_wh = ((wh_raw >= 0.01) & (wh_raw <= 2.0)).astype(np.float64) if monotone_clamp else 1.0
            m_wt = ((wt_raw >= 0.05) & (wt_raw <= 2.0)).astype(np.float64) if monotone_clamp else 1.0

            grads = [
                (err * m_wh * zh).sum(axis=0),
                (err * m_wt * zs).sum(axis=0),
                err.sum(axis=0),
                (err * m_wh * zh * th).sum(axis=0),
                (err * m_wt * zs * th).sum(axis=0),
                (err * th).sum(axis=0),
                (err * m_wh * zh * th2).sum(axis=0) if quadratic else np.zeros(k_bits),
                (err * m_wt * zs * th2).sum(axis=0) if quadratic else np.zeros(k_bits),
            ]
            for i, g in enumerate(grads):
                if not quadratic and i >= 6:
                    continue
                g2[i] += g * g
                params[i] -= (lr / np.sqrt(g2[i])) * g

        def _q(a: np.ndarray) -> np.ndarray:
            return a.astype(np.float16).astype(np.float32) if quantize_fp16 else a.astype(np.float32)

        return cls(
            wh_base=_q(wh_b), wt_base=_q(wt_b), b_base=_q(bb_b),
            wh1=_q(wh1), wt1=_q(wt1), b1=_q(b1),
            wh2=_q(wh2), wt2=_q(wt2),
            monotone_clamp=monotone_clamp,
        )

    def weights_at(self, theta: np.ndarray, *, enabled: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(theta)
        if not enabled:
            return (
                np.broadcast_to(self.wh_base, (n, self.wh_base.size)),
                np.broadcast_to(self.wt_base, (n, self.wt_base.size)),
                np.broadcast_to(self.b_base, (n, self.b_base.size)),
            )
        th = np.asarray(theta, dtype=np.float32)[:, None]
        th2 = th * th
        wh = self.wh_base + self.wh1 * th + self.wh2 * th2
        wt = self.wt_base + self.wt1 * th + self.wt2 * th2
        if self.monotone_clamp:
            wh = np.clip(wh, 0.01, 2.0)
            wt = np.clip(wt, 0.05, 2.0)
        bm = self.b_base + self.b1 * th
        return wh, wt, bm

    def mix_logits(
        self,
        z_host: np.ndarray,
        z_student: np.ndarray,
        theta: np.ndarray,
        *,
        enabled: bool = True,
    ) -> np.ndarray:
        wh, wt, bm = self.weights_at(theta, enabled=enabled)
        return wh * z_host + wt * z_student + bm

    def serialized_bytes(self, copies: int = 2, code_overhead_bytes: int = 256) -> int:
        has_quad = bool(np.any(self.wh2 != 0.0) or np.any(self.wt2 != 0.0))
        n_fp16 = (8 if has_quad else 6) * int(self.wh_base.size)
        return n_fp16 * 2 * copies + int(code_overhead_bytes)


def fit_antigoodhart_harm_head(
    X_train: np.ndarray,
    z_host_train: np.ndarray,
    z_student_train: np.ndarray,
    y_bits_train: np.ndarray,
    collar_fixed: BNTCCollar,
    unforced_train: Optional[np.ndarray] = None,
) -> Tuple[RidgeNeedle, np.ndarray]:
    """Cross-fitted Anti-Goodhart Realized-Harm Anticipation Head.

    Measures realized signed harm Delta_t = L_combined,t - L_host_only,t (>0 means candidate
    harmed host; <0 means candidate helped host) and fits a 2-fold out-of-fold ridge needle
    predicting expected help (-Delta_t) strictly from pre-decision features X_train.
    """
    zeros_th = np.zeros(len(X_train), dtype=np.float32)
    l_comb = bce_bits_with_logits(
        collar_fixed.mix_logits(z_host_train, z_student_train, zeros_th, enabled=False),
        y_bits_train,
        unforced_train,
    )
    l_host = bce_bits_with_logits(z_host_train, y_bits_train, unforced_train)
    delta_harm = (l_comb - l_host).astype(np.float32)

    n = len(X_train)
    mid = n // 2
    oof_theta = np.zeros(n, dtype=np.float32)
    for s_fit, s_val in [(slice(0, mid), slice(mid, n)), (slice(mid, n), slice(0, mid))]:
        nd = RidgeNeedle.fit(X_train[s_fit], -delta_harm[s_fit])
        oof_theta[s_val] = nd.deflect(X_train[s_val])
    full_needle = RidgeNeedle.fit(X_train, -delta_harm)
    return full_needle, oof_theta


@dataclass(frozen=True)
class MonkeyTrainerAttribution:
    """Exact 2x2 train-vs-decode attribution (lower bits = better)."""

    L00_fixed_train_fixed_decode: float
    L01_fixed_train_bntc_decode: float
    L10_monkey_train_fixed_decode: float
    L11_monkey_train_bntc_decode: float
    L_ce_train_bntc_decode: float

    @property
    def decode_only_gain(self) -> float:
        return self.L01_fixed_train_bntc_decode - self.L00_fixed_train_fixed_decode

    @property
    def incremental_training_gain(self) -> float:
        return self.L11_monkey_train_bntc_decode - self.L01_fixed_train_bntc_decode

    @property
    def transfer_to_fixed_decoder(self) -> float:
        return self.L10_monkey_train_fixed_decode - self.L00_fixed_train_fixed_decode

    @property
    def interaction(self) -> float:
        return self.incremental_training_gain - self.transfer_to_fixed_decoder

    @property
    def monkey_survives_g3(self) -> bool:
        return (
            self.L11_monkey_train_bntc_decode < self.L01_fixed_train_bntc_decode
            and self.L11_monkey_train_bntc_decode < self.L_ce_train_bntc_decode
        )


class FrozenQLinearStudent:
    """Minimal pure-NumPy Frozen-Q quantized linear student (integer codes frozen, scales trainable)."""

    def __init__(self, q_int: np.ndarray, scales: np.ndarray) -> None:
        self.q_int = np.asarray(q_int, dtype=np.int8).copy()
        self.scales = np.asarray(scales, dtype=np.float32).copy()

    def clone(self) -> "FrozenQLinearStudent":
        return FrozenQLinearStudent(self.q_int, self.scales)

    def quantized_scales_bf16(self) -> np.ndarray:
        # Simulate BF16 truncation (keep top 16 bits of IEEE754 float32)
        u32 = self.scales.astype(np.float32).view(np.uint32)
        bf16_u32 = u32 & np.uint32(0xFFFF0000)
        s = bf16_u32.view(np.float32)
        return np.where(s >= 0.0, np.maximum(np.abs(s), 1e-12), -np.maximum(np.abs(s), 1e-12))

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        w_eff = self.q_int.astype(np.float32) * self.quantized_scales_bf16()[:, None]
        return np.asarray(X, dtype=np.float32) @ w_eff.T

    def verify_zero_int_flips(self, ref_q_int: np.ndarray) -> bool:
        return bool(np.array_equal(self.q_int, ref_q_int))


def train_monkey_frozen_q(
    student_init: FrozenQLinearStudent,
    X_train: np.ndarray,
    z_host_train: np.ndarray,
    y_bits_train: np.ndarray,
    theta_detached_train: np.ndarray,
    collar: BNTCCollar,
    *,
    mode: str = "monkey_bntc_detached",  # "standalone_ce" | "fixed_coupled" | "monkey_bntc_detached"
    steps: int = 160,
    lr: float = 0.05,
    anchor_ce_weight: float = 0.15,
    enable_boundary_pulses: bool = False,
    caller_id: str = "",
) -> FrozenQLinearStudent:
    """Train Frozen-Q row scales with integer codes strictly locked (0 flips)."""
    enforce_axiom0_caller(caller_id)
    if enable_boundary_pulses:
        raise ValueError("Boundary pulses are locked OFF by default until proven net-positive over unpulsed BNTC.")

    st = student_init.clone()
    ref_q = student_init.q_int.copy()
    X = np.asarray(X_train, dtype=np.float64)
    zh = np.asarray(z_host_train, dtype=np.float64)
    yb = np.asarray(y_bits_train, dtype=np.float64)
    n = len(X)
    q_f = st.q_int.astype(np.float64)
    g2 = np.ones_like(st.scales, dtype=np.float64)

    if mode == "fixed_coupled":
        wh, wt, bm = collar.weights_at(theta_detached_train, enabled=False)
    elif mode == "monkey_bntc_detached":
        wh, wt, bm = collar.weights_at(theta_detached_train, enabled=True)
    elif mode == "standalone_ce":
        wh = wt = bm = None
    else:
        raise ValueError(f"Unknown mode: {mode}")

    for _ in range(steps):
        s_ste = st.quantized_scales_bf16().astype(np.float64)
        zs = X @ (q_f * s_ste[:, None]).T
        p_s = _sigmoid(zs)
        grad_ce = (p_s - yb) / max(1, n)

        if mode == "standalone_ce":
            grad_zs = grad_ce
        else:
            p_mix = _sigmoid(wh * zh + wt * zs + bm)
            grad_coupled = wt * (p_mix - yb) / max(1, n)
            grad_zs = (1.0 - anchor_ce_weight) * grad_coupled + anchor_ce_weight * grad_ce

        # dL / d(scale_k) = sum_{t, j} grad_zs[t, k] * X[t, j] * q_f[k, j]
        grad_scales = ((grad_zs.T @ X) * q_f).sum(axis=1)
        g2 += grad_scales * grad_scales
        st.scales -= (lr / np.sqrt(g2)).astype(np.float32) * grad_scales.astype(np.float32)

    assert st.verify_zero_int_flips(ref_q), "Frozen-Q invariant violated: quantized integer codes flipped!"
    return st
