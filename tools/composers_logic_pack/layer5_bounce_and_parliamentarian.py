#!/usr/bin/env python3
"""
Layer 5: O(d) Shared-Center Bounce Test (Hole vs Shadow & Shared-Tangent Axis Detector)
         + Multi-Scale 1 / 3 / 5 / 12 Subspace Parliamentarian Rotator (I - P_prior) P_req.

Owner geometric derivation (2026-12-18 16:40 PST, lineage: Riemann 1854 / Cartan 1926 / TDR / LTSA):
  1. Bounce probe x = mu_0 + r * u at KNOWN distance r off shared center mu_0 through prior operator T.
  2. Echo displacement e = T(mu_0 + r * u) - mu_0:
       - SHADOW: echo returns along u matching known distance r (high return_ratio = <e, u>/r)
         -> attenuated/occluded inside existing prior span (recoverable by steering/scaling).
       - HOLE: echo fails to return along u or snaps onto dominant tangent leaving distance deficit
         delta_hole = 1 - <e, u>/r ~ 1 -> missing orthogonal subspace (mount flat-map projector!).
  3. Shared Tangent Test: comparing echo directions of paired probes locates the shared tangent
     plane T_{mu_0}M where a flat-map axis lives vs its normal complement (I - P_T) u where a
     domain Rotator projector attaches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class BounceProbeResult:
    known_distance_r: float
    radial_return_ratio: float   # <e, u> / r (1.0 = lossless mirror, 0.0 = total hole)
    hole_deficit: float          # 1.0 - clip(radial_return_ratio, 0, 1)
    tangent_snap_ratio: float    # ||e_perp|| / (||e|| + eps) (high = snapped to another tangent)
    echo_norm_ratio: float       # ||e|| / r
    classification: str          # "SHADOW" or "HOLE"
    hole_axis_unit: np.ndarray   # Normalized residual missing axis (I - P_echo) u


def shared_center_bounce_test(
    mu_0: np.ndarray,
    probe_u: np.ndarray,
    echo_point: np.ndarray,
    known_distance_r: float,
    shadow_return_threshold: float = 0.20,
) -> BounceProbeResult:
    """
    Cheap O(d) Shared-Center Bounce Test (1 dot product + 2 norms).
      mu_0: shared center of the trunk / prior
      probe_u: unit probe direction requested
      echo_point: T(mu_0 + r * u) returned by the prior/trunk operator
      known_distance_r: known distance r > 0 of the emitted probe
    """
    mu = np.asarray(mu_0, dtype=np.float64)
    u = np.asarray(probe_u, dtype=np.float64)
    u = u / (np.linalg.norm(u) + 1e-12)
    r = float(known_distance_r)
    if r <= 0.0:
        raise ValueError("known_distance_r must be > 0")

    e = np.asarray(echo_point, dtype=np.float64) - mu
    e_norm = float(np.linalg.norm(e))
    radial_proj = float(np.dot(e, u))
    return_ratio = radial_proj / r
    hole_deficit = float(1.0 - np.clip(return_ratio, 0.0, 1.0))

    e_perp = e - radial_proj * u
    tangent_snap = float(np.linalg.norm(e_perp) / (e_norm + 1e-12))

    # Residual missing axis along u not covered by echo direction
    if e_norm > 1e-12:
        e_hat = e / e_norm
        u_hole = u - float(np.dot(u, e_hat)) * e_hat
    else:
        u_hole = u.copy()
    uh_norm = float(np.linalg.norm(u_hole))
    u_hole = u_hole / (uh_norm + 1e-12) if uh_norm > 1e-12 else np.zeros_like(u)

    cls = "SHADOW" if return_ratio >= shadow_return_threshold else "HOLE"
    return BounceProbeResult(
        known_distance_r=r,
        radial_return_ratio=round(return_ratio, 5),
        hole_deficit=round(hole_deficit, 5),
        tangent_snap_ratio=round(tangent_snap, 5),
        echo_norm_ratio=round(e_norm / r, 5),
        classification=cls,
        hole_axis_unit=u_hole,
    )


def estimate_shared_tangent_basis(
    mu_0: np.ndarray,
    echo_points: np.ndarray,
    energy_threshold: float = 0.95,
    max_rank: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Shared Tangent Test: given M bounced echo points around mu_0, recovers an orthonormal
    basis U_T (d x k) for the shared tangent plane T_{mu_0}M where flat-map axes live.
    Returns (U_T, singular_values).
    """
    E = np.asarray(echo_points, dtype=np.float64) - np.asarray(mu_0, dtype=np.float64)[None, :]
    # SVD on E^T (d x M)
    U, s, _ = np.linalg.svd(E.T, full_matrices=False)
    tot_e = float(np.sum(s * s)) + 1e-12
    cum = np.cumsum(s * s) / tot_e
    rank = int(np.searchsorted(cum, energy_threshold) + 1)
    rank = max(1, min(rank, U.shape[1]))
    if max_rank is not None:
        rank = min(rank, max_rank)
    return U[:, :rank], s


def empirical_archive_hole_score(prealpha_matrix: np.ndarray, alpha_matrix: np.ndarray) -> Dict[str, float]:
    """
    Apply the Shared-Center Bounce Test directly to paired real archive vectors
    (e.g., 27 Pre-Alpha v0.1 vs 27 Alpha v0.2 lossless 48kHz FLAC chroma or spec20 matrices).
      - Shared center mu_0 = centroid of Pre-Alpha v0.1 prior.
      - Dispersion of Alpha v0.2 around mu_0 relative to Pre-Alpha v0.1 dispersion measures
        whether the operator allowed trajectories to leave the shared tangent (SHADOW -> steered!)
        or collapsed them right back onto mu_0 (HOLE -> codec locked!).
    """
    P = np.asarray(prealpha_matrix, dtype=np.float64)
    A = np.asarray(alpha_matrix, dtype=np.float64)
    mu_0 = P.mean(axis=0)
    mu_0 = mu_0 / (np.linalg.norm(mu_0) + 1e-12)

    # Distance from shared center mu_0 (cosine distance 1 - <x, mu_0>)
    pre_dist = 1.0 - (P @ mu_0)
    alp_dist = 1.0 - (A @ mu_0)

    # Effective rank of centered Alpha echoes (low effective rank / tiny distance = trapped on shared tangent = HOLE)
    E_alp = A - mu_0[None, :]
    _, s_a, _ = np.linalg.svd(E_alp, full_matrices=False)
    p_s = (s_a * s_a) / (float(np.sum(s_a * s_a)) + 1e-12)
    erank = float(np.exp(-np.sum(p_s * np.log(p_s + 1e-12))))

    mean_alp_dist = float(np.mean(alp_dist))
    mean_pre_dist = float(np.mean(pre_dist))
    # Hole score in [0, 1]: 1 - tanh(5 * mean_alp_dist) -> ~0.98 when locked to mu_0 (timbre), ~0.2 when diversified (chroma)
    hole_score = float(1.0 / (1.0 + 15.0 * mean_alp_dist))
    classification = "HOLE" if hole_score >= 0.70 else "SHADOW"
    return {
        "pre_mean_cos_dist_from_center": round(mean_pre_dist, 5),
        "alpha_mean_cos_dist_from_center": round(mean_alp_dist, 5),
        "escape_expansion_ratio": round(mean_alp_dist / max(mean_pre_dist, 1e-9), 3),
        "alpha_echo_erank": round(erank, 3),
        "hole_score": round(hole_score, 4),
        "classification": classification,
    }


class SubspaceParliamentarianRotator(nn.Module):
    """
    Multi-Scale 1 / 3 / 5 / 12 Domain Subspace Parliamentarian:
      Watches the dense prior subspace P_prior (learned orthonormal basis U_prior in R^{d x r_p})
      and projects requested diachronic/chart cues onto the ORTHOGONAL HOLE COMPLEMENT:
        delta_hole = (I - U_prior U_prior^T) * sum_{k in domains} gate_k(chart) * Rotator_k(x, chart)
      Zero interference on in-span modern prior directions (strictly orthogonal residual!).
    """

    def __init__(
        self,
        d_model: int,
        chart_dim: int = 24,
        n_rotators: int = 5,
        prior_rank: int = 16,
        rotator_rank: int = 16,
    ):
        super().__init__()
        if n_rotators not in (1, 3, 5, 12):
            raise ValueError(f"n_rotators must be in {{1, 3, 5, 12}}, got {n_rotators}")
        self.d_model = d_model
        self.n_rotators = n_rotators
        self.prior_rank = prior_rank

        # Learnable basis spanning the dominant prior subspace (orthonormalized on the fly via QR)
        self.prior_raw = nn.Parameter(torch.randn(d_model, prior_rank) * 0.02)
        # Domain router reading the explicit diachronic/dissonance chart
        self.chart_router = nn.Sequential(
            nn.Linear(chart_dim, 32),
            nn.SiLU(),
            nn.Linear(32, n_rotators),
        )
        # Hole-trigger gate: detects when chart requests non-prior / anti-harmony subspace
        self.hole_gate = nn.Sequential(
            nn.Linear(chart_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        # K lightweight low-rank flat-map projectors (one per domain rotator)
        self.rot_down = nn.ModuleList([nn.Linear(d_model + chart_dim, rotator_rank, bias=False) for _ in range(n_rotators)])
        self.rot_up = nn.ModuleList([nn.Linear(rotator_rank, d_model, bias=False) for _ in range(n_rotators)])
        for up in self.rot_up:
            nn.init.zeros_(up.weight)  # Zero-init residual -> starts strictly at identity!

    def _prior_basis(self) -> torch.Tensor:
        # Differentiable orthonormal basis Q_prior: (d_model, prior_rank)
        q, _ = torch.linalg.qr(self.prior_raw, mode="reduced")
        return q

    def forward(self, x: torch.Tensor, chart: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        x: (B, T, d_model)
        chart: (B, chart_dim) or (B, T, chart_dim)
        Returns (x_out, diagnostics) where x_out = x + hole_proj_delta.
        """
        if chart.dim() == 2:
            c = chart.unsqueeze(1).expand(x.shape[0], x.shape[1], -1)
        else:
            c = chart

        weights = torch.softmax(self.chart_router(c), dim=-1)  # (B, T, K)
        gate = torch.sigmoid(self.hole_gate(c))  # (B, T, 1)
        xc = torch.cat([x, c], dim=-1)

        # Weighted flat-map domain proposal P_req
        proposal = torch.zeros_like(x)
        for k in range(self.n_rotators):
            h_k = torch.nn.functional.silu(self.rot_down[k](xc))
            proposal = proposal + weights[..., k : k + 1] * self.rot_up[k](h_k)

        # Orthogonal hole projection: (I - P_prior) P_req
        Q_p = self._prior_basis()  # (d, r_p)
        proj_prior = torch.matmul(torch.matmul(proposal, Q_p), Q_p.T)
        hole_delta = gate * (proposal - proj_prior)
        return x + hole_delta, {"gate_mean": gate.detach().mean(), "hole_norm": hole_delta.detach().norm(dim=-1).mean()}
