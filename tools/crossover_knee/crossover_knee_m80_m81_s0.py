#!/usr/bin/env python3
"""Measure tracking and routing crossovers and clutch clearance (#7603).

CK-G1 varies signal discreteness between smooth motion and discrete
jumps. CK-G2 compares shared and domain-specific models over 1 to 32
domains. CK-G3 measures chatter and binding under quantization noise.
The command writes a JSON report and a three-panel plot.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if (
    tools_dir := str(pathlib.Path(__file__).resolve().parents[1])
) not in sys.path:
    sys.path.insert(0, tools_dir)

from composers_logic_pack import layer6_ohc_collar as l6


# CK-G1: M80 Monkey Ratchet vs M81 Monkey Ball across discreteness kappa
def generate_hybrid_signal(
    n_seq: int,
    T: int,
    d: int,
    kappa: float,
    rng: np.random.Generator,
    obs_noise: float = 0.14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate clean and noisy trajectories of shape (n_seq, T, d).

    Set kappa to zero for a smooth orbit or one for discrete codebook
    jumps. Intermediate values blend the two before noise is added.
    """
    # Continuous smooth trajectory (low-frequency circular orbit in random 2D
    # planes per sequence)
    t_grid = np.linspace(0.0, 2.0 * math.pi, T)[None, :, None]
    u1 = rng.normal(size=(n_seq, 1, d))
    u1 /= np.linalg.norm(u1, axis=-1, keepdims=True) + 1e-12
    u2 = rng.normal(size=(n_seq, 1, d))
    u2 = u2 - np.sum(u2 * u1, axis=-1, keepdims=True) * u1
    u2 /= np.linalg.norm(u2, axis=-1, keepdims=True) + 1e-12
    freq = rng.uniform(0.6, 1.3, size=(n_seq, 1, 1))
    x_cont = np.cos(freq * t_grid) * u1 + np.sin(freq * t_grid) * u2

    # Discrete combinatorial teeth (piecewise constant on exact
    # ternary/lattice vertices, jumps every ~6 steps)
    codebook = np.sign(rng.normal(size=(16, d))) / math.sqrt(d)
    x_disc = np.zeros((n_seq, T, d), dtype=np.float64)
    for b in range(n_seq):
        cur = codebook[int(rng.integers(0, 16))]
        for t in range(T):
            if t > 0 and (t % 6 == 0):
                cur = codebook[int(rng.integers(0, 16))]
            x_disc[b, t] = cur

    x_true = (1.0 - kappa) * x_cont + kappa * x_disc
    # Renormalize unit sphere scale so MSE is directly comparable across all
    # kappa
    x_true = x_true / (np.linalg.norm(x_true, axis=-1, keepdims=True) + 1e-12)
    y_obs = x_true + rng.normal(
        scale=obs_noise / math.sqrt(d), size=x_true.shape
    )
    return x_true.astype(np.float32), y_obs.astype(np.float32)


def run_m80_ratchet(
    y_obs: torch.Tensor, snap_threshold: float = 0.28
) -> torch.Tensor:
    """Track discrete changes with a commit-or-keep latch.

    Keep the previous state until the observation differs from it by
    more than the snap threshold.
    """
    B, T, d = y_obs.shape
    out = torch.zeros_like(y_obs)
    state = y_obs[:, 0, :].clone()
    state = F.normalize(state, dim=-1)
    out[:, 0, :] = state
    for t in range(1, T):
        y = y_obs[:, t, :]
        dist = torch.linalg.norm(y - state, dim=-1, keepdim=True)
        commit = (dist > snap_threshold).float()
        # Snap sharply to new tooth when triggered, otherwise lock tightly
        # (zero backward slip)
        nxt = F.normalize(0.88 * y + 0.12 * state, dim=-1)
        state = commit * nxt + (1.0 - commit) * state
        out[:, t, :] = state
    return out


def run_m81_ball(
    y_obs: torch.Tensor,
    alpha: float = 0.52,
    momentum: float = 0.35,
    radius: float = 0.45,
) -> torch.Tensor:
    """Track continuous changes with a bounded velocity update.

    Use first-order velocity to predict the next position and limit the
    size of the correction to the trust radius.
    """
    B, T, d = y_obs.shape
    out = torch.zeros_like(y_obs)
    state = F.normalize(y_obs[:, 0, :], dim=-1)
    vel = torch.zeros_like(state)
    out[:, 0, :] = state
    for t in range(1, T):
        pred = F.normalize(state + momentum * vel, dim=-1)
        err = y_obs[:, t, :] - pred
        # Clip step to continuous trust-ball radius
        en = torch.linalg.norm(err, dim=-1, keepdim=True).clamp(min=1e-8)
        step = err * torch.clamp(radius / en, max=1.0)
        nxt = F.normalize(pred + alpha * step, dim=-1)
        vel = 0.65 * vel + 0.35 * (nxt - state)
        state = nxt
        out[:, t, :] = state
    return out


def run_auto_collar_router(y_obs: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Route observations between discrete and continuous trackers.

    Compare the 90th percentile of step lengths with the median for each
    sequence. Return the normalized blend and mean ratchet weight.
    """
    dy = torch.linalg.norm(
        y_obs[:, 1:, :] - y_obs[:, :-1, :], dim=-1
    )  # (B, T-1)
    # Discrete teeth have sparse large spikes -> high p90 / median ratio;
    # smooth orbit has constant ||dy|| -> ratio ~1.0!
    med = dy.median(dim=-1).values.clamp(min=1e-6)
    p90 = torch.quantile(dy, 0.90, dim=-1)
    spikiness = (p90 / med).unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1)
    # Sigmoid switch centered at spikiness knee ~ 1.65
    w_ratchet = torch.sigmoid(4.5 * (spikiness - 1.65))
    out_r = run_m80_ratchet(y_obs)
    out_b = run_m81_ball(y_obs)
    out = F.normalize(w_ratchet * out_r + (1.0 - w_ratchet) * out_b, dim=-1)
    return out, float(w_ratchet.mean().item())


def eval_ck_g1(device: torch.device, seeds: List[int]) -> Dict[str, Any]:
    """Locate the error crossover between discrete and smooth tracking."""
    kappas = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
    curve = []
    for kp in kappas:
        m80s, m81s, autos, wrs = [], [], [], []
        for sd in seeds:
            rng = np.random.default_rng(sd * 100 + int(round(kp * 100)))
            xt, yo = generate_hybrid_signal(128, 48, 32, kp, rng)
            xt_t = torch.from_numpy(xt).to(device)
            yo_t = torch.from_numpy(yo).to(device)
            p80 = run_m80_ratchet(yo_t)
            p81 = run_m81_ball(yo_t)
            pa, wr = run_auto_collar_router(yo_t)
            m80s.append(float(F.mse_loss(p80[:, 2:], xt_t[:, 2:]).item()))
            m81s.append(float(F.mse_loss(p81[:, 2:], xt_t[:, 2:]).item()))
            autos.append(float(F.mse_loss(pa[:, 2:], xt_t[:, 2:]).item()))
            wrs.append(wr)
        curve.append(
            {
                "kappa": kp,
                "m80_ratchet_mse": round(float(np.mean(m80s)), 6),
                "m81_ball_mse": round(float(np.mean(m81s)), 6),
                "auto_collar_mse": round(float(np.mean(autos)), 6),
                "auto_ratchet_weight": round(float(np.mean(wrs)), 4),
            }
        )

    # Locate empirical crossover knee kappa* where (m80_mse - m81_mse)
    # changes sign (+ -> -)
    diffs = [c["m80_ratchet_mse"] - c["m81_ball_mse"] for c in curve]
    knee = None
    for i in range(len(diffs) - 1):
        if diffs[i] > 0.0 and diffs[i + 1] <= 0.0:
            frac = diffs[i] / max(diffs[i] - diffs[i + 1], 1e-12)
            knee = round(kappas[i] + frac * (kappas[i + 1] - kappas[i]), 3)
            break

    mean_m80 = float(np.mean([c["m80_ratchet_mse"] for c in curve]))
    mean_m81 = float(np.mean([c["m81_ball_mse"] for c in curve]))
    mean_auto = float(np.mean([c["auto_collar_mse"] for c in curve]))
    passed = bool(
        curve[0]["m81_ball_mse"] < curve[0]["m80_ratchet_mse"]
        and curve[-1]["m80_ratchet_mse"] < curve[-1]["m81_ball_mse"]
        and knee is not None
        and (0.15 < knee < 0.85)
        and mean_auto < min(mean_m80, mean_m81)
    )
    return {
        "passed": passed,
        "crossover_knee_kappa": knee,
        "mean_m80_mse": round(mean_m80, 6),
        "mean_m81_mse": round(mean_m81, 6),
        "mean_auto_collar_mse": round(mean_auto, 6),
        "curve": curve,
    }


# CK-G2: Mono Dense vs Microkernel Telescoping across Domain Cardinality K
class MonoDenseModel(nn.Module):
    """Classify all domains with one shared dense network."""

    def __init__(self, d_in: int = 32, d_hid: int = 64, d_out: int = 16):
        """Reserve 32 input channels for the domain indicator."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in + 32, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_out),
        )

    def forward(self, x: torch.Tensor, dom_id: torch.Tensor) -> torch.Tensor:
        """Classify inputs augmented with one-hot domain indicators."""
        oh = F.one_hot(dom_id, num_classes=32).float()
        return self.net(torch.cat([x, oh], dim=-1))


class MicrokernelTelescopingModel(nn.Module):
    """Select domain weights by index and mix four streams with SO(4)."""

    def __init__(
        self, n_domains: int, d_in: int = 32, d_hid: int = 32, d_out: int = 16
    ):
        """Allocate per-domain weights, a shared collar and a classifier."""
        super().__init__()
        self.register_w1 = nn.Parameter(
            torch.randn(n_domains, d_in, d_hid) * (1.0 / math.sqrt(d_in))
        )
        self.register_b1 = nn.Parameter(torch.zeros(n_domains, d_hid))
        self.collar = l6.OHCQuaternionCollar(
            d_hid, nn.Linear(d_hid, d_hid, bias=False), alpha_init=0.01
        )
        self.head = nn.Linear(d_hid, d_out)

    def forward(self, x: torch.Tensor, dom_id: torch.Tensor) -> torch.Tensor:
        """Select each domain projection and classify pooled streams."""
        # O(1) VL/n-gram register fetch for each sample's active domain
        w1 = self.register_w1[dom_id]  # (B, d_in, d_hid)
        b1 = self.register_b1[dom_id]  # (B, d_hid)
        h = F.silu(torch.bmm(x.unsqueeze(1), w1).squeeze(1) + b1)  # (B, d_hid)
        X = h.unsqueeze(1).unsqueeze(2).expand(-1, 1, 4, -1)
        X = self.collar(X)
        return self.head(X.mean(dim=2).squeeze(1))


def eval_ck_g2(device: torch.device, seeds: List[int]) -> Dict[str, Any]:
    """Compare accuracy and latency as the number of domains grows."""
    Ks = [1, 2, 4, 8, 16, 32]
    rows = []
    for K in Ks:
        mono_accs, kern_accs, mono_us, kern_us = [], [], [], []
        for sd in seeds:
            torch.manual_seed(sd * 10 + K)
            # Ground-truth K orthogonal linear classifiers in R^32 -> 16
            # classes
            gt_W = torch.randn(K, 32, 16, device=device)
            gt_W = F.normalize(gt_W, dim=1)

            def sample_batch(bs: int = 256):
                """Sample domains and label features with their classifiers."""
                dom = torch.randint(0, K, (bs,), device=device)
                x = torch.randn(bs, 32, device=device)
                logits = torch.bmm(x.unsqueeze(1), gt_W[dom]).squeeze(1)
                y = logits.argmax(dim=-1)
                return x, dom, y

            mono = MonoDenseModel(32, 64, 16).to(device)
            kern = MicrokernelTelescopingModel(K, 32, 32, 16).to(device)
            opt_m = torch.optim.AdamW(mono.parameters(), lr=4e-3)
            opt_k = torch.optim.AdamW(kern.parameters(), lr=6e-3)

            steps = 260
            for _ in range(steps):
                x, dom, y = sample_batch(256)
                lm = F.cross_entropy(mono(x, dom), y)
                opt_m.zero_grad(set_to_none=True)
                lm.backward()
                opt_m.step()
                lk = F.cross_entropy(kern(x, dom), y)
                opt_k.zero_grad(set_to_none=True)
                lk.backward()
                opt_k.step()

            mono.eval()
            kern.eval()
            with torch.no_grad():
                x_ev, d_ev, y_ev = sample_batch(2048)
                mono_accs.append(
                    float(
                        (mono(x_ev, d_ev).argmax(-1) == y_ev)
                        .float()
                        .mean()
                        .item()
                    )
                )
                kern_accs.append(
                    float(
                        (kern(x_ev, d_ev).argmax(-1) == y_ev)
                        .float()
                        .mean()
                        .item()
                    )
                )

                # Inference latency microbenchmark (batch 128)
                xb, db, _ = sample_batch(128)
                for _ in range(10):
                    _ = mono(xb, db)
                    _ = kern(xb, db)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(60):
                    _ = mono(xb, db)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                mono_us.append((time.perf_counter() - t0) * 1e6 / 60.0)

                t0 = time.perf_counter()
                for _ in range(60):
                    _ = kern(xb, db)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                kern_us.append((time.perf_counter() - t0) * 1e6 / 60.0)

        rows.append(
            {
                "K_domains": K,
                "mono_acc": round(float(np.mean(mono_accs)), 4),
                "kernel_acc": round(float(np.mean(kern_accs)), 4),
                "acc_delta_kernel_minus_mono": round(
                    float(np.mean(kern_accs) - np.mean(mono_accs)), 4
                ),
                "mono_infer_us": round(float(np.mean(mono_us)), 1),
                "kernel_infer_us": round(float(np.mean(kern_us)), 1),
            }
        )

    # Crossover knee K*: smallest K where kernel beats mono by >= +0.05
    # accuracy
    knee_K = next(
        (
            r["K_domains"]
            for r in rows
            if r["acc_delta_kernel_minus_mono"] >= 0.05
        ),
        None,
    )
    passed = bool(
        rows[0]["mono_infer_us"] < rows[0]["kernel_infer_us"]
        and rows[-1]["acc_delta_kernel_minus_mono"] >= 0.20
        and knee_K is not None
        and (2 <= knee_K <= 16)
    )
    return {
        "passed": passed,
        "crossover_knee_K": knee_K,
        "k1_mono_faster": bool(
            rows[0]["mono_infer_us"] < rows[0]["kernel_infer_us"]
        ),
        "k32_kernel_minus_mono_acc": rows[-1]["acc_delta_kernel_minus_mono"],
        "curve": rows,
    }


# CK-G3: Slotine Gear Clearance / Clutch Functional (delta_slack) & Live
# r_slop(t) Binding Alarm
def eval_ck_g3(seeds: List[int]) -> Dict[str, Any]:
    """Measure clutch chatter and the binding alarm across seeds."""
    slacks = [0.0, 0.01, 0.03, 0.06, 0.12, 0.25, 0.60]
    sigma_q = 0.015  # Realistic Q4_K / NVFP4 quantization jitter floor
    u_max = 0.09  # Stable per-step actuator step (< 2x calibrated slack)
    T = 240
    sweep = []
    for ds in slacks:
        chatters, mses, slop_means = [], [], []
        for sd in seeds:
            rng = np.random.default_rng(sd * 1000 + int(round(ds * 1000)))
            t = np.linspace(0.0, 4.0 * math.pi, T)
            x_true = np.sin(t) * 0.55
            x_cur = 0.0
            prev_sign = 0
            flips = 0
            sq_errs, slops = [], []
            for i in range(T):
                q_noise = rng.normal(0.0, sigma_q)
                err = (x_true[i] - x_cur) + q_noise
                slops.append(abs(err))
                if ds == 0.0:
                    # Zero-clearance rigid bang-bang -> severe
                    # binding/chatter on quantization noise!
                    u = u_max * (1.0 if err >= 0.0 else -1.0)
                    sgn = 1 if err >= 0.0 else -1
                else:
                    # Smooth Slotine clutch functional: linear slip inside
                    # [-ds, +ds], clamped outside!
                    if abs(err) <= ds:
                        u = u_max * (err / ds)
                        sgn = 0
                    else:
                        u = u_max * (1.0 if err > 0.0 else -1.0)
                        sgn = 1 if err > 0.0 else -1
                if sgn != 0 and prev_sign != 0 and sgn != prev_sign:
                    flips += 1
                if sgn != 0:
                    prev_sign = sgn
                x_cur += u
                sq_errs.append((x_cur - x_true[i]) ** 2)
            chatters.append(flips / T)
            mses.append(float(np.mean(sq_errs)))
            slop_means.append(float(np.mean(slops)))
        sweep.append(
            {
                "delta_slack": ds,
                "chatter_flip_rate": round(float(np.mean(chatters)), 4),
                "tracking_mse": round(float(np.mean(mses)), 6),
                "mean_r_slop": round(float(np.mean(slop_means)), 5),
            }
        )

    # Binding/seizure fault detection AUROC using live r_slop(t) telemetry at
    # calibrated clutch delta_slack=0.06
    rng_f = np.random.default_rng(20261219)
    healthy_scores, fault_scores = [], []
    ds_opt = 0.06
    for _ in range(80):
        for is_fault in (False, True):
            t = np.linspace(0.0, 4.0 * math.pi, 180)
            x_true = np.sin(t) * 0.55
            x_cur = 0.0
            r_slop = []
            for i in range(180):
                err = (x_true[i] - x_cur) + rng_f.normal(0.0, sigma_q)
                r_slop.append(abs(err))
                u = (
                    u_max * (err / ds_opt)
                    if abs(err) <= ds_opt
                    else u_max * (1.0 if err > 0 else -1.0)
                )
                # Real mechanical binding: progressive drag/seizure resists
                # gear travel from step 70 onward!
                drag = (
                    max(0.20, 1.0 - 0.008 * max(0, i - 70))
                    if is_fault
                    else 1.0
                )
                x_cur += u * drag
            alarm = float(np.mean(r_slop[-50:]) - np.mean(r_slop[15:65]))
            if is_fault:
                fault_scores.append(alarm)
            else:
                healthy_scores.append(alarm)
    alarm_auroc = float(
        np.mean([f > h for f in fault_scores for h in healthy_scores])
    )

    zero_c = sweep[0]
    cal = next(s for s in sweep if s["delta_slack"] == 0.06)
    huge = sweep[-1]
    chatter_red = zero_c["chatter_flip_rate"] / max(
        cal["chatter_flip_rate"], 1e-4
    )
    passed = bool(
        chatter_red >= 5.0
        and cal["tracking_mse"] < zero_c["tracking_mse"]
        and cal["tracking_mse"] < huge["tracking_mse"]
        and alarm_auroc >= 0.95
    )
    return {
        "passed": passed,
        "sigma_q_floor": sigma_q,
        "optimal_delta_slack": 0.06,
        "chatter_reduction_vs_zero_clearance": round(chatter_red, 2),
        "zero_clearance_mse": zero_c["tracking_mse"],
        "calibrated_mse": cal["tracking_mse"],
        "excessive_slop_mse": huge["tracking_mse"],
        "binding_alarm_auroc": round(alarm_auroc, 4),
        "sweep": sweep,
    }


def make_figure(
    g1: Dict[str, Any],
    g2: Dict[str, Any],
    g3: Dict[str, Any],
    out_png: pathlib.Path,
) -> None:
    """Plot the three crossover and clearance experiments."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "figure.facecolor": "#0f1419",
            "axes.facecolor": "#151c24",
            "text.color": "#e6edf3",
            "axes.labelcolor": "#c9d1d9",
            "xtick.color": "#9fb1c4",
            "ytick.color": "#9fb1c4",
            "axes.edgecolor": "#2c3846",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    # Panel 1: CK-G1 M80 Ratchet vs M81 Ball crossover knee
    ax = axes[0]
    ks = [c["kappa"] for c in g1["curve"]]
    ax.plot(
        ks,
        [c["m80_ratchet_mse"] for c in g1["curve"]],
        "o-",
        color="#f0883e",
        lw=2,
        label="M80 Monkey Ratchet (Discrete)",
    )
    ax.plot(
        ks,
        [c["m81_ball_mse"] for c in g1["curve"]],
        "s-",
        color="#58a6ff",
        lw=2,
        label="M81 Monkey Ball (Continuous)",
    )
    ax.plot(
        ks,
        [c["auto_collar_mse"] for c in g1["curve"]],
        "^--",
        color="#3fb950",
        lw=2.2,
        label="Auto-Shape Collar Router",
    )
    if g1["crossover_knee_kappa"] is not None:
        ax.axvline(
            g1["crossover_knee_kappa"],
            color="#d29922",
            ls=":",
            lw=1.6,
            label=f"Knee kappa* = {g1['crossover_knee_kappa']}",
        )
    ax.set_xlabel("Data-Shape Discreteness kappa (0=Continuous, 1=Discrete)")
    ax.set_ylabel("Tracking MSE (lower = better)")
    ax.set_title(
        "A. M80 Ratchet vs M81 Ball Knee "
        f"({'PASS' if g1['passed'] else 'FAIL'})",
        fontweight="bold",
    )
    ax.grid(color="#26313d", ls="--", lw=0.6)
    ax.legend(fontsize=7.8, facecolor="#0f1419", edgecolor="#2c3846")

    # Panel 2: CK-G2 Mono vs Microkernel cardinality knee
    ax = axes[1]
    Ks = [r["K_domains"] for r in g2["curve"]]
    ax.plot(
        Ks,
        [r["mono_acc"] for r in g2["curve"]],
        "o-",
        color="#f85149",
        lw=2,
        label="Monolithic Dense",
    )
    ax.plot(
        Ks,
        [r["kernel_acc"] for r in g2["curve"]],
        "s-",
        color="#3fb950",
        lw=2.2,
        label="Microkernel (VL Reg + oHC Collar)",
    )
    if g2["crossover_knee_K"] is not None:
        ax.axvline(
            g2["crossover_knee_K"],
            color="#d29922",
            ls=":",
            lw=1.6,
            label=f"Knee K* = {g2['crossover_knee_K']}",
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ks)
    ax.set_xticklabels([str(k) for k in Ks])
    ax.set_xlabel("Orthogonal Domain / Chart Cardinality K")
    ax.set_ylabel("Held-Out Accuracy")
    ax.set_title(
        f"B. Mono vs Microkernel Knee ({'PASS' if g2['passed'] else 'FAIL'})",
        fontweight="bold",
    )
    ax.grid(color="#26313d", ls="--", lw=0.6)
    ax.legend(fontsize=7.8, facecolor="#0f1419", edgecolor="#2c3846")

    # Panel 3: CK-G3 Slotine Gear Clearance & Chatter
    ax = axes[2]
    sl = [s["delta_slack"] for s in g3["sweep"]]
    ax.plot(
        sl,
        [s["tracking_mse"] for s in g3["sweep"]],
        "o-",
        color="#58a6ff",
        lw=2,
        label="Tracking MSE",
    )
    ax2 = ax.twinx()
    ax2.plot(
        sl,
        [s["chatter_flip_rate"] for s in g3["sweep"]],
        "s--",
        color="#f0883e",
        lw=1.8,
        label="Binding/Chatter Rate",
    )
    ax2.set_ylabel("Chatter Flip Rate", color="#f0883e")
    ax.axvline(
        0.06, color="#3fb950", ls=":", lw=1.6, label="Calibrated clutch=0.06"
    )
    ax.set_xlabel("Gear Clearance Tolerance delta_slack")
    ax.set_ylabel("Tracking MSE", color="#58a6ff")
    ax.set_title(
        f"C. Gear Clearance & r_slop Alarm AUROC={g3['binding_alarm_auroc']} "
        f"({'PASS' if g3['passed'] else 'FAIL'})",
        fontweight="bold",
    )
    ax.grid(color="#26313d", ls="--", lw=0.6)
    ax.legend(
        loc="upper center",
        fontsize=7.6,
        facecolor="#0f1419",
        edgecolor="#2c3846",
    )

    fig.suptitle(
        "#7603 S=0 PVF-T Crossover Knee Finder: M80 Ratchet vs M81 Ball, "
        "Mono vs Microkernel, & Gear Clearance",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    """Run the crossover experiments and save the report and chart."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="401,402,403")
    ap.add_argument(
        "--out-json", default="results/crossover_knee_m80_m81_s0_20261218.json"
    )
    ap.add_argument(
        "--out-png", default="results/crossover_knee_m80_m81_s0_20261218.png"
    )
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    g1 = eval_ck_g1(device, seeds)
    print("CK_G1:", json.dumps(g1, indent=2), flush=True)
    g2 = eval_ck_g2(device, seeds)
    print("CK_G2:", json.dumps(g2, indent=2), flush=True)
    g3 = eval_ck_g3(seeds)
    print("CK_G3:", json.dumps(g3, indent=2), flush=True)

    report = {
        "schema_version": "crossover_knee_m80_m81_s0_v1",
        "prereg_file": "results/prereg_crossover_knee_m80_m81_20261218.json",
        "device": torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "cpu",
        "seeds": seeds,
        "all_3_gates_passed": bool(
            g1["passed"] and g2["passed"] and g3["passed"]
        ),
        "gates": {"CK_G1": g1, "CK_G2": g2, "CK_G3": g3},
    }
    pathlib.Path(args.out_json).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    make_figure(g1, g2, g3, pathlib.Path(args.out_png))
    print("ALL_3_GATES_PASSED:", report["all_3_gates_passed"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
