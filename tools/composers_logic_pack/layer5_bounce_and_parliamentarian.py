#!/usr/bin/env python3
"""Probe shared tangents and route orthogonal updates in layer 5.

Send a probe at a known distance r along direction u from a shared
center. The projection of its centered echo onto u, divided by r,
measures how much of the direction the prior preserves. Compare multiple
echoes to estimate a shared tangent plane and project requested changes
onto its orthogonal complement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class BounceProbeResult:
    """Record probe alignment, missing direction and classification."""

    known_distance_r: float
    radial_return_ratio: (
        float  # <e, u> / r (1.0 = lossless mirror, 0.0 = total hole)
    )
    hole_deficit: float  # 1.0 - clip(radial_return_ratio, 0, 1)
    tangent_snap_ratio: (
        float  # ||e_perp|| / (||e|| + eps) (high = snapped to another tangent)
    )
    echo_norm_ratio: float  # ||e|| / r
    classification: str  # "SHADOW" or "HOLE"
    hole_axis_unit: (
        np.ndarray
    )  # Normalized residual missing axis (I - P_echo) u


def shared_center_bounce_test(
    mu_0: np.ndarray,
    probe_u: np.ndarray,
    echo_point: np.ndarray,
    known_distance_r: float,
    shadow_return_threshold: float = 0.20,
) -> BounceProbeResult:
    """Classify a probe by its radial return in linear time.

    The echo point is the prior's response to a probe at distance
    known_distance_r from mu_0 along probe_u. The distance must be
    positive.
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
    u_hole = (
        u_hole / (uh_norm + 1e-12) if uh_norm > 1e-12 else np.zeros_like(u)
    )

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
    """Estimate an orthonormal tangent basis from centered echoes.

    Return the tangent basis and singular values.
    """
    E = (
        np.asarray(echo_points, dtype=np.float64)
        - np.asarray(mu_0, dtype=np.float64)[None, :]
    )
    # SVD on E^T (d x M)
    U, s, _ = np.linalg.svd(E.T, full_matrices=False)
    tot_e = float(np.sum(s * s)) + 1e-12
    cum = np.cumsum(s * s) / tot_e
    rank = int(np.searchsorted(cum, energy_threshold) + 1)
    rank = max(1, min(rank, U.shape[1]))
    if max_rank is not None:
        rank = min(rank, max_rank)
    return U[:, :rank], s


def empirical_archive_hole_score(
    prealpha_matrix: np.ndarray, alpha_matrix: np.ndarray
) -> Dict[str, float]:
    """Measure missing directions in paired archive vectors.

    Use the prior archive centroid as the shared center. Compare each
    pair of observations along the original radial direction and
    summarize the resulting return ratios.
    """
    P = np.asarray(prealpha_matrix, dtype=np.float64)
    A = np.asarray(alpha_matrix, dtype=np.float64)
    mu_0 = P.mean(axis=0)
    mu_0 = mu_0 / (np.linalg.norm(mu_0) + 1e-12)

    # Distance from shared center mu_0 (cosine distance 1 - <x, mu_0>)
    pre_dist = 1.0 - (P @ mu_0)
    alp_dist = 1.0 - (A @ mu_0)

    # Effective rank of centered Alpha echoes (low effective rank / tiny
    # distance = trapped on shared tangent = HOLE)
    E_alp = A - mu_0[None, :]
    _, s_a, _ = np.linalg.svd(E_alp, full_matrices=False)
    p_s = (s_a * s_a) / (float(np.sum(s_a * s_a)) + 1e-12)
    erank = float(np.exp(-np.sum(p_s * np.log(p_s + 1e-12))))

    mean_alp_dist = float(np.mean(alp_dist))
    mean_pre_dist = float(np.mean(pre_dist))
    # Hole score in [0, 1]: 1 - tanh(5 * mean_alp_dist) -> ~0.98 when locked
    # to mu_0 (timbre), ~0.2 when diversified (chroma)
    hole_score = float(1.0 / (1.0 + 15.0 * mean_alp_dist))
    classification = "HOLE" if hole_score >= 0.70 else "SHADOW"
    return {
        "pre_mean_cos_dist_from_center": round(mean_pre_dist, 5),
        "alpha_mean_cos_dist_from_center": round(mean_alp_dist, 5),
        "escape_expansion_ratio": round(
            mean_alp_dist / max(mean_pre_dist, 1e-9), 3
        ),
        "alpha_echo_erank": round(erank, 3),
        "hole_score": round(hole_score, 4),
        "classification": classification,
    }


class SubspaceParliamentarianRotator(nn.Module):
    """Route chart updates outside the learned prior subspace.

    A chart selects a weighted combination of low-rank updates. Removing
    its projection onto the prior basis keeps the correction orthogonal
    to that basis. The output matrices start at zero.
    """

    def __init__(
        self,
        d_model: int,
        chart_dim: int = 24,
        n_rotators: int = 5,
        prior_rank: int = 16,
        rotator_rank: int = 16,
    ):
        """Initialize the prior basis, chart router and low-rank rotators."""
        super().__init__()
        if n_rotators not in (1, 3, 5, 12):
            raise ValueError(
                f"n_rotators must be in {{1, 3, 5, 12}}, got {n_rotators}"
            )
        self.d_model = d_model
        self.n_rotators = n_rotators
        self.prior_rank = prior_rank

        # Learnable basis spanning the dominant prior subspace
        # (orthonormalized on the fly via QR)
        self.prior_raw = nn.Parameter(torch.randn(d_model, prior_rank) * 0.02)
        # Domain router reading the explicit diachronic/dissonance chart
        self.chart_router = nn.Sequential(
            nn.Linear(chart_dim, 32),
            nn.SiLU(),
            nn.Linear(32, n_rotators),
        )
        # Hole-trigger gate: detects when chart requests non-prior /
        # anti-harmony subspace
        self.hole_gate = nn.Sequential(
            nn.Linear(chart_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        # K lightweight low-rank flat-map projectors (one per domain rotator)
        self.rot_down = nn.ModuleList(
            [
                nn.Linear(d_model + chart_dim, rotator_rank, bias=False)
                for _ in range(n_rotators)
            ]
        )
        self.rot_up = nn.ModuleList(
            [
                nn.Linear(rotator_rank, d_model, bias=False)
                for _ in range(n_rotators)
            ]
        )
        for up in self.rot_up:
            nn.init.zeros_(
                up.weight
            )  # Zero-init residual -> starts strictly at identity!

    def _prior_basis(self) -> torch.Tensor:
        """Orthonormalize the learned prior directions with reduced QR."""
        # Differentiable orthonormal basis Q_prior: (d_model, prior_rank)
        q, _ = torch.linalg.qr(self.prior_raw, mode="reduced")
        return q

    def forward(
        self, x: torch.Tensor, chart: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Apply the orthogonal update and return routing diagnostics.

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
            proposal = proposal + weights[..., k:k + 1] * self.rot_up[k](h_k)

        # Orthogonal hole projection: (I - P_prior) P_req
        Q_p = self._prior_basis()  # (d, r_p)
        proj_prior = torch.matmul(torch.matmul(proposal, Q_p), Q_p.T)
        hole_delta = gate * (proposal - proj_prior)
        return x + hole_delta, {
            "gate_mean": gate.detach().mean(),
            "hole_norm": hole_delta.detach().norm(dim=-1).mean(),
        }


def _spectral_profile(
    centered: np.ndarray, top_k: int
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Return singular values, right singular vectors, erank, and top-k v_k."""
    _, s, Vt = np.linalg.svd(centered, full_matrices=False)
    eig = s * s
    total = float(np.sum(eig)) + 1e-12
    probs = eig / total
    erank = float(np.exp(-np.sum(probs * np.log(probs + 1e-12))))
    k_eff = min(int(top_k), len(eig))
    v_k = float(np.sum(eig[:k_eff]) / total) if k_eff > 0 else 0.0
    return s, Vt, erank, v_k


def _detect_nuisance_spike_rank(
    singular_values: np.ndarray,
    top_k: int,
    spike_ratio: float = 3.0,
) -> int:
    """Estimate leading high-variance nuisance PC count from the train SVD."""
    eig = singular_values * singular_values
    if len(eig) < 3 or eig[0] <= 1e-12:
        return 0
    pos = eig[eig > 1e-12 * eig[0]]
    if len(pos) < 3:
        return 0
    cap = min(int(top_k), len(pos) - 1)
    med = float(np.median(pos))
    if med > 1e-12:
        spike_count = int(np.sum(pos[:cap] > spike_ratio * med))
        if spike_count > 0:
            return spike_count
    # Fall back to sharpest spectral cliff within top_k if ratio >= 2.0
    ratios = pos[:cap] / np.maximum(pos[1 : cap + 1], 1e-12)
    best_idx = int(np.argmax(ratios))
    if float(ratios[best_idx]) >= 2.0:
        return best_idx + 1
    return 0


def _alignment_metrics(
    pred_centered: np.ndarray,
    true_centered: np.ndarray,
    subspace_q: np.ndarray | None,
) -> Dict[str, float]:
    """Compute held-out cosine and projection amplitude on full and subspace."""
    num_full = np.sum(pred_centered * true_centered, axis=1)
    den_cos_full = (
        np.linalg.norm(pred_centered, axis=1)
        * np.linalg.norm(true_centered, axis=1)
        + 1e-12
    )
    den_amp_full = np.sum(true_centered * true_centered, axis=1) + 1e-12
    full_cos = float(np.mean(num_full / den_cos_full))
    full_amp = float(np.mean(num_full / den_amp_full))

    if subspace_q is None:
        sub_cos = full_cos
        sub_amp = full_amp
    else:
        p_sub = pred_centered @ subspace_q
        t_sub = true_centered @ subspace_q
        num_sub = np.sum(p_sub * t_sub, axis=1)
        den_cos_sub = (
            np.linalg.norm(p_sub, axis=1) * np.linalg.norm(t_sub, axis=1)
            + 1e-12
        )
        den_amp_sub = np.sum(t_sub * t_sub, axis=1) + 1e-12
        sub_cos = float(np.mean(num_sub / den_cos_sub))
        sub_amp = float(np.mean(num_sub / den_amp_sub))

    return {
        "full_cos": round(full_cos, 5),
        "full_proj_amp": round(full_amp, 5),
        "subspace_cos": round(sub_cos, 5),
        "subspace_proj_amp": round(sub_amp, 5),
    }


def _fit_procrustes_global_scale(
    a_train_c: np.ndarray,
    b_train_c: np.ndarray,
    a_eval_c: np.ndarray,
    rank: int,
    q_a: np.ndarray | None = None,
    q_b: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """Fit orthogonal Procrustes + global Frobenius scale on train only."""
    if q_a is None:
        _, s_a, Vt_a = np.linalg.svd(a_train_c, full_matrices=False)
        nz_a = int(np.sum(s_a > 1e-10 * max(float(s_a[0]), 1e-12)))
        r_a = max(1, min(rank, nz_a))
        q_a = Vt_a[:r_a].T
    if q_b is None:
        _, s_b, Vt_b = np.linalg.svd(b_train_c, full_matrices=False)
        nz_b = int(np.sum(s_b > 1e-10 * max(float(s_b[0]), 1e-12)))
        r_b = max(1, min(rank, nz_b))
        q_b = Vt_b[:r_b].T
    r_eff = min(q_a.shape[1], q_b.shape[1])
    q_a = q_a[:, :r_eff]
    q_b = q_b[:, :r_eff]

    a_r = a_train_c @ q_a
    b_r = b_train_c @ q_b
    u_svd, _, vt_svd = np.linalg.svd(b_r.T @ a_r, full_matrices=False)
    rot = q_b @ (u_svd @ vt_svd) @ q_a.T
    s_fro = float(
        np.linalg.norm(b_r, "fro") / (np.linalg.norm(a_r, "fro") + 1e-12)
    )
    return s_fro * (a_eval_c @ rot.T), s_fro


def spectral_anisotropy_readout_gate(
    donor_train: np.ndarray,
    recipient_train: np.ndarray,
    donor_eval: np.ndarray,
    recipient_eval: np.ndarray,
    top_k: int = 32,
    align_rank: int | None = None,
    nuisance_rank: int | None = None,
    nuisance_basis: np.ndarray | None = None,
    ridge_alpha: float | None = None,
    eval_subspace_basis: np.ndarray | None = None,
    anisotropy_v_k_threshold: float = 0.70,
    min_gain_threshold: float = 0.25,
    max_iso_regression: float = 0.02,
) -> Dict[str, Any]:
    """Compare global-scale Procrustes against (I - P_nuis) and Ridge readout.

    Computes donor and recipient effective rank (erank) and top-k variance
    concentration (v_k) strictly on training representations (zero eval
    leakage), then evaluates three held-out alignment readouts:
      1. Closed-form orthogonal Procrustes + global Frobenius scale
         (Schoenemann 1966; Plato's Key protocol coined by Cheng et al.,
         Stanford Hazy Research, 2026).
      2. Parliamentarian nuisance-projected Procrustes (I - P_nuis), removing
         dominant donor nuisance PCs before orthogonal alignment.
      3. Regularized Ridge readout in the top-r PCA subspace (Goelge 2026),
         reweighting singular directions when donor variance is concentrated.

    Addresses the spectral-anisotropy readout asymmetry documented by Reid
    (Ordos Research, 2026) on ChronoGPT-1999 (87.03% top-32 variance).
    """
    a_tr = np.asarray(donor_train, dtype=np.float64)
    b_tr = np.asarray(recipient_train, dtype=np.float64)
    a_ev = np.asarray(donor_eval, dtype=np.float64)
    b_ev = np.asarray(recipient_eval, dtype=np.float64)

    if a_tr.ndim != 2 or b_tr.ndim != 2 or a_ev.ndim != 2 or b_ev.ndim != 2:
        raise ValueError("All representation matrices must be 2D arrays")
    if a_tr.shape[0] != b_tr.shape[0] or a_tr.shape[0] < 2:
        raise ValueError("Train matrices must share >= 2 paired rows")
    if a_ev.shape[0] != b_ev.shape[0] or a_ev.shape[0] < 1:
        raise ValueError("Eval matrices must share >= 1 paired row")
    if a_tr.shape[1] != a_ev.shape[1]:
        raise ValueError("Donor train and eval feature dimensions must match")
    if b_tr.shape[1] != b_ev.shape[1]:
        raise ValueError(
            "Recipient train and eval feature dimensions must match"
        )
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if nuisance_rank is not None and nuisance_rank < 0:
        raise ValueError("nuisance_rank must be >= 0 when provided")

    subspace_q: np.ndarray | None = None
    if eval_subspace_basis is not None:
        sub_raw = np.asarray(eval_subspace_basis, dtype=np.float64)
        if sub_raw.ndim != 2 or sub_raw.shape[0] != b_tr.shape[1]:
            raise ValueError(
                "eval_subspace_basis must have shape (d_recipient, m)"
            )
        subspace_q, _ = np.linalg.qr(sub_raw, mode="reduced")

    # Fit centering and spectral diagnostics strictly on training anchors.
    mu_a = a_tr.mean(axis=0)
    mu_b = b_tr.mean(axis=0)
    a_tr_c = a_tr - mu_a[None, :]
    b_tr_c = b_tr - mu_b[None, :]
    a_ev_c = a_ev - mu_a[None, :]
    b_ev_c = b_ev - mu_b[None, :]

    s_a, Vt_a, erank_a, v_k_a = _spectral_profile(a_tr_c, top_k=top_k)
    s_b, Vt_b, erank_b, v_k_b = _spectral_profile(b_tr_c, top_k=top_k)

    max_avail = min(len(s_a), len(s_b))
    r_align = (
        min(int(align_rank), max_avail) if align_rank is not None else max_avail
    )
    if r_align < 1:
        raise ValueError("align_rank must be >= 1")

    q_a = Vt_a[:r_align].T
    q_b = Vt_b[:r_align].T

    donor_aniso = v_k_a >= anisotropy_v_k_threshold
    aniso_to_iso = donor_aniso and (v_k_b < anisotropy_v_k_threshold)

    # 1. Baseline: Orthogonal Procrustes + global Frobenius scale
    pred_proc_c, s_fro_base = _fit_procrustes_global_scale(
        a_tr_c, b_tr_c, a_ev_c, rank=r_align, q_a=q_a, q_b=q_b
    )
    m_proc = _alignment_metrics(pred_proc_c, b_ev_c, subspace_q)
    m_proc["global_scale_s"] = round(s_fro_base, 5)

    # 2. Parliamentarian (I - P_nuis) projected Procrustes
    if nuisance_basis is not None:
        nb_raw = np.asarray(nuisance_basis, dtype=np.float64)
        if nb_raw.ndim != 2 or nb_raw.shape[0] != a_tr.shape[1]:
            raise ValueError("nuisance_basis must have shape (d_donor, m)")
        q_nuis, _ = np.linalg.qr(nb_raw, mode="reduced")
        nuis_rank_used = int(q_nuis.shape[1])
    else:
        if nuisance_rank is not None:
            nuis_rank_used = min(int(nuisance_rank), max(0, len(s_a) - 1))
        elif donor_aniso:
            nuis_rank_used = _detect_nuisance_spike_rank(s_a, top_k=top_k)
        else:
            nuis_rank_used = 0
        q_nuis = Vt_a[:nuis_rank_used].T

    if nuis_rank_used > 0:
        a_tr_proj = a_tr_c - (a_tr_c @ q_nuis) @ q_nuis.T
        a_ev_proj = a_ev_c - (a_ev_c @ q_nuis) @ q_nuis.T
        pred_nuis_c, s_fro_nuis = _fit_procrustes_global_scale(
            a_tr_proj, b_tr_c, a_ev_proj, rank=r_align
        )
    else:
        pred_nuis_c = pred_proc_c
        s_fro_nuis = s_fro_base
    m_nuis = _alignment_metrics(pred_nuis_c, b_ev_c, subspace_q)
    m_nuis["nuisance_rank_used"] = nuis_rank_used
    m_nuis["global_scale_s"] = round(s_fro_nuis, 5)

    # 3. Regularized Ridge readout in top-r PCA subspace
    a_r = a_tr_c @ q_a
    b_r = b_tr_c @ q_b
    lam_ridge = (
        float(ridge_alpha)
        if ridge_alpha is not None
        else float(0.1 * np.mean(s_a[:r_align] ** 2))
    )
    if lam_ridge < 0.0:
        raise ValueError("ridge_alpha must be >= 0")
    gram = a_r.T @ a_r + max(lam_ridge, 1e-12) * np.eye(
        r_align, dtype=np.float64
    )
    w_ridge = np.linalg.solve(gram, a_r.T @ b_r)
    pred_ridge_c = (a_ev_c @ q_a) @ w_ridge @ q_b.T
    m_ridge = _alignment_metrics(pred_ridge_c, b_ev_c, subspace_q)
    m_ridge["ridge_alpha"] = round(lam_ridge, 5)

    nuis_gain = float(m_nuis["subspace_cos"] - m_proc["subspace_cos"])
    ridge_gain = float(m_ridge["subspace_cos"] - m_proc["subspace_cos"])
    if ridge_gain >= nuis_gain:
        best_method = "regularized_ridge"
        best_gain = ridge_gain
    else:
        best_method = "nuisance_projected_procrustes"
        best_gain = nuis_gain

    if aniso_to_iso:
        gate_passed = best_gain >= min_gain_threshold
        recommended = (
            best_method if best_gain > 0.0 else "procrustes_global_scale"
        )
    else:
        gate_passed = (
            nuis_gain >= -max_iso_regression
            and ridge_gain >= -max_iso_regression
        )
        recommended = (
            best_method
            if best_gain > max_iso_regression
            else "procrustes_global_scale"
        )

    return {
        "top_k": int(top_k),
        "align_rank_used": int(r_align),
        "donor_erank": round(erank_a, 4),
        "recipient_erank": round(erank_b, 4),
        "erank_ratio_donor_to_recipient": round(
            erank_a / max(erank_b, 1e-12), 4
        ),
        "donor_v_k": round(v_k_a, 5),
        "recipient_v_k": round(v_k_b, 5),
        "anisotropy_gap_v_k": round(v_k_a - v_k_b, 5),
        "anisotropy_risk_flagged": bool(donor_aniso),
        "aniso_to_iso_regime": bool(aniso_to_iso),
        "procrustes_global_scale": m_proc,
        "nuisance_projected_procrustes": m_nuis,
        "regularized_ridge": m_ridge,
        "nuisance_proj_gain_cos": round(nuis_gain, 5),
        "ridge_gain_cos": round(ridge_gain, 5),
        "best_mitigated_method": best_method,
        "best_mitigated_gain_cos": round(best_gain, 5),
        "recommended_readout": recommended,
        "gate_passed": bool(gate_passed),
    }
