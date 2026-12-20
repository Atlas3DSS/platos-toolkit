#!/usr/bin/env python3
"""Mix four streams using SO(4) quaternion rotations in layer 6 (#7608).

The signed Appendix A matrix converts the outer product of two unit
quaternions into a rotation of four residual streams. The default
residual scale is a fixed buffer of 0.01.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


def build_so4_signed_matrix(
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the signed 16x16 matrix mapping quaternion products to SO(4)."""
    M = torch.zeros(16, 16, dtype=torch.float64)
    for a in range(4):
        for b in range(4):
            q = [0.0, 0.0, 0.0, 0.0]
            r = [0.0, 0.0, 0.0, 0.0]
            q[a] = 1.0
            r[b] = 1.0
            w, x, y, z = q
            wp, xp, yp, zp = r
            Lq = torch.tensor(
                [[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]],
                dtype=torch.float64,
            )
            Rr = torch.tensor(
                [
                    [wp, xp, yp, zp],
                    [-xp, wp, -zp, yp],
                    [-yp, zp, wp, -xp],
                    [-zp, -yp, xp, wp],
                ],
                dtype=torch.float64,
            )
            M[:, a * 4 + b] = (Lq @ Rr).reshape(16)
    return M.to(dtype=dtype)


class OHCQuaternionCollar(nn.Module):
    """Connect four streams with quaternion rotations (#7608).

    Use the normalized streams to compute the input and output gates and
    the residual rotation. Register alpha_res as a buffer so training
    leaves the residual scale fixed.
    """

    def __init__(
        self, d_model: int, sublayer: nn.Module, alpha_init: float = 0.01
    ):
        """Set up four streams, mixing weights and the fixed residual gain."""
        super().__init__()
        self.d_model = d_model
        self.sublayer = sublayer
        self.norm_w = nn.Parameter(torch.ones(4 * d_model))
        self.w_pre = nn.Linear(4 * d_model, 4, bias=False)
        self.w_post = nn.Linear(4 * d_model, 4, bias=False)
        self.w_res = nn.Linear(4 * d_model, 8, bias=False)
        self.b_pre = nn.Parameter(torch.zeros(4))
        self.b_post = nn.Parameter(torch.zeros(4))
        self.b_res = nn.Parameter(torch.zeros(8))
        self.alpha_pre = nn.Parameter(torch.tensor(alpha_init))
        self.alpha_post = nn.Parameter(torch.tensor(alpha_init))
        # Frozen alpha_res per #7608 S=0 verification!
        self.register_buffer("alpha_res", torch.tensor(alpha_init))
        self.register_buffer(
            "M_t", build_so4_signed_matrix(torch.float32).T.contiguous()
        )

        nn.init.normal_(self.w_pre.weight, std=0.02)
        nn.init.normal_(self.w_post.weight, std=0.02)
        nn.init.normal_(self.w_res.weight, std=0.02)

    def _rmsnorm(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the last dimension and apply the learned scale."""
        return (
            x
            * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            * self.norm_w
        )

    def compute_H(
        self, x_flat_norm: torch.Tensor, eps: float = 1e-8
    ) -> torch.Tensor:
        """Map two unit quaternions to each four-stream rotation."""
        orig = x_flat_norm.shape[:-1]
        coefficients = (
            self.alpha_res * self.w_res(x_flat_norm) + self.b_res
        ).reshape(-1, 8)
        vq = coefficients[:, :4].clone()
        vr = coefficients[:, 4:].clone()
        vq[:, 0] = vq[:, 0] + 1.0
        vr[:, 0] = vr[:, 0] + 1.0
        q = vq * torch.rsqrt((vq * vq).sum(dim=-1, keepdim=True) + eps)
        r = vr * torch.rsqrt((vr * vr).sum(dim=-1, keepdim=True) + eps)
        outer16 = (q.unsqueeze(-1) * r.unsqueeze(-2)).reshape(-1, 16)
        return (outer16 @ self.M_t.to(dtype=coefficients.dtype)).reshape(
            *orig, 4, 4
        )

    def forward(
        self, X: torch.Tensor, capture_H: List[torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Mix streams, apply the sublayer and add its gated output."""
        # X: (B, T, 4, C)
        B, T, _, C = X.shape
        x_flat = self._rmsnorm(X.reshape(B, T, 4 * C))
        h_pre = torch.sigmoid(self.alpha_pre * self.w_pre(x_flat) + self.b_pre)
        h_post = 2.0 * torch.sigmoid(
            self.alpha_post * self.w_post(x_flat) + self.b_post
        )
        H_res = self.compute_H(x_flat)
        if capture_H is not None:
            capture_H.append(H_res.detach())
        sub_in = torch.einsum("btn,btnc->btc", h_pre, X)
        sub_out = self.sublayer(sub_in)
        return torch.einsum("btnm,btmc->btnc", H_res, X) + torch.einsum(
            "btn,btc->btnc", h_post, sub_out
        )
