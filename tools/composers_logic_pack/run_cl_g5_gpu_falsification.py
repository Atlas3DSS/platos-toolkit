#!/usr/bin/env python3
"""Evaluate the five Composer's Logic Pack gates (#7607).

CL-G1 and CL-G2 cover tuning and meter. CL-G3 checks lossless paths and
prosody. CL-G4 compares synthetic probes and two 27-song archives. CL-G5
trains five model variants with 90% modern minor samples and 10% from 15
other lattices. Evaluation holds out four lattices at quarter-tone
resolution. The archive measurements, IPA helper and reference model are
external inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if (pack_dir := str(pathlib.Path(__file__).resolve().parent)) not in sys.path:
    sys.path.insert(0, pack_dir)
if (tools_dir := str(pathlib.Path(pack_dir).parent)) not in sys.path:
    sys.path.insert(0, tools_dir)

import layer1_diachronic_tuning as l1
import layer2_metric_algebra as l2
import layer4_lossless_prosody_seam as l4
import layer5_bounce_and_parliamentarian as l5
import layer6_ohc_collar as l6
import ohc_so4_s0_audit as ohc_ref


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Correlate the ordinal ranks of two sequences."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(xa)).astype(np.float64)
    ry = np.argsort(np.argsort(ya)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def eval_cl_g1() -> Dict[str, Any]:
    """Check the roughness ordering and overtone isolation."""
    # Ordered by exact Plomp-Levelt (1965) / Sethares (1993)
    # critical-bandwidth roughness physics:
    # octave < P5 < beatless Meantone 5:4 (386.3c) < 12-TET M3 (400c) <
    # tritone < Baltic M2 (204c)
    # < Myanmar Hsaing Waing (172c + ombak) < Arabic neutral 150c < Javanese
    # Pelog (128c + 6.5Hz ombak) < Punk cluster
    ladder = [
        ("pure_octave", (0.0, 1200.0), 0.0),
        ("pythagorean_5th", (0.0, 701.96), 0.0),
        ("quarter_comma_meantone_5_4_M3", (0.0, 386.31), 0.0),
        ("modern_12tet_M3", (0.0, 400.0), 0.0),
        ("septimal_tritone", (0.0, 582.51), 0.0),
        ("baltic_sutartines_M2_clash", (0.0, 203.91), 0.0),
        ("myanmar_hsaing_waing_step_ombak", (0.0, 172.0), 3.5),
        ("arabic_neutral_3_4_tone", (0.0, 150.0), 0.0),
        ("javanese_pelog_ombak", (0.0, 128.0), 6.5),
        ("punk_semitone_cluster", (0.0, 100.0, 600.0), 0.0),
    ]
    vals = [
        l1.dyad_roughness_cents(c, ombak_beat_hz=ob) for _, c, ob in ladder
    ]
    rho = spearman_rho(list(range(len(ladder))), vals)
    r_meantone = vals[2]
    r_12tet = vals[3]
    r_myanmar = vals[6]
    r_pelog = vals[8]

    freqs = np.linspace(50.0, 3000.0, 5901)
    f0 = 130.0
    pwr_sygyt = np.full_like(freqs, 1e-4)
    for n in range(1, 16):
        amp = 80.0 if n == 9 else (10.0 if n == 1 else 1.0)
        pwr_sygyt += amp * np.exp(-0.5 * ((freqs - n * f0) / 4.0) ** 2)
    sygyt_chk = l1.khoomei_overtone_isolation_db(freqs, pwr_sygyt, f0, 9)

    passed = bool(
        len(l1.DIACHRONIC_LATTICES) == 20
        and rho >= 0.90
        and r_myanmar > 0.05
        and r_pelog > 0.05
        and r_meantone < r_12tet
        and sygyt_chk["practitioner_discernible_sygyt"]
    )
    return {
        "passed": passed,
        "n_lattices": len(l1.DIACHRONIC_LATTICES),
        "spearman_rho": round(rho, 4),
        "ladder_roughness": {
            name: round(v, 5) for (name, _, _), v in zip(ladder, vals)
        },
        "meantone_5_4_roughness": round(r_meantone, 5),
        "modern_12tet_M3_roughness": round(r_12tet, 5),
        "myanmar_hsaing_waing_roughness": round(r_myanmar, 5),
        "javanese_pelog_ombak_roughness": round(r_pelog, 5),
        "khoomei_sygyt_isolation_db": sygyt_chk["whistle_isolation_db"],
    }


def eval_cl_g2() -> Dict[str, Any]:
    """Test bar length and rhythmic asymmetry across all meters."""
    dials = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    rhos = []
    bars_exact = 0
    for mk, (num, den, _) in l2.ADDITIVE_METERS.items():
        exp_u = int(round(32 * num / den))
        sc = []
        for d in dials:
            durs, _ = l2.synthesize_metric_bar_durations(
                mk, symmetry_violation_dial=d
            )
            assert sum(durs) == exp_u
            bars_exact += 1
            sc.append(l2.rhythm_asymmetry_syncopation_score(mk, d))
        rhos.append(spearman_rho(dials, sc))
    mean_rho = float(np.mean(rhos))
    min_rho = float(np.min(rhos))
    passed = bool(
        mean_rho >= 0.95
        and min_rho >= 0.90
        and bars_exact == len(l2.ADDITIVE_METERS) * len(dials)
    )
    return {
        "passed": passed,
        "n_meters": len(l2.ADDITIVE_METERS),
        "bars_verified_exact": bars_exact,
        "mean_dial_spearman_rho": round(mean_rho, 4),
        "min_dial_spearman_rho": round(min_rho, 4),
    }


def eval_cl_g3() -> Dict[str, Any]:
    """Check lossy file rejection and multilingual syllable coverage."""
    rejected = 0
    bad_exts = [".mp3", ".aac", ".opus", ".ogg", ".m4a", ".wma"]
    for ext in bad_exts:
        try:
            l4.assert_lossless_audio_path(f"sample{ext}")
        except ValueError:
            rejected += 1
    lex = l4.load_verified_ipa_lexicon_if_present()
    durs, _ = l2.synthesize_metric_bar_durations("7/8", 0.35)
    tests = [
        ("en_us", "Bright golden sun above the stone cliff"),
        ("fr", "Les oiseaux chantent dans la nuit claire"),
        ("la", "Vox clara in quinta resonat"),
    ]
    covs, hits = [], []
    for lang, txt in tests:
        res = l4.align_lyrics_to_meter(txt, lang, durs, lexicon=lex)
        covs.append(res["alignment_coverage"])
        hits.append(res["lexicon_hit_rate"])
    passed = bool(
        rejected == len(bad_exts)
        and min(covs) >= 0.95
        and (lex is None or float(np.mean(hits)) >= 0.75)
    )
    return {
        "passed": passed,
        "lossy_formats_rejected": f"{rejected}/{len(bad_exts)}",
        "verified_ipa_lexicon_loaded": lex is not None,
        "per_lang_lexicon_hit_rates": {
            tests[i][0]: hits[i] for i in range(len(tests))
        },
        "mean_lexicon_hit_rate": round(float(np.mean(hits)), 4),
        "min_syllable_alignment_coverage": round(float(min(covs)), 4),
    }


def eval_cl_g4(
    delta_json_path: pathlib.Path, prealpha_json_path: pathlib.Path
) -> Dict[str, Any]:
    """Compare synthetic probes with paired archive measurements."""
    rng = np.random.default_rng(20261218)
    d, rank = 64, 10
    mu0 = rng.normal(size=d)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    U_true = Q[:, :rank]
    U_orth = Q[:, rank:2 * rank]
    P_true = U_true @ U_true.T

    t0 = time.perf_counter()
    r = 3.0
    sh_scores, hl_scores, echoes = [], [], []
    for _ in range(40):
        u_sh = U_true @ rng.normal(size=rank)
        u_sh /= np.linalg.norm(u_sh)
        y_sh = mu0 + 0.35 * (P_true @ (r * u_sh))
        echoes.append(y_sh)
        sh_scores.append(
            l5.shared_center_bounce_test(mu0, u_sh, y_sh, r).hole_deficit
        )

        u_hl = U_orth @ rng.normal(size=rank)
        u_hl /= np.linalg.norm(u_hl)
        y_hl = mu0 + 0.35 * (P_true @ (r * u_hl))
        hl_scores.append(
            l5.shared_center_bounce_test(mu0, u_hl, y_hl, r).hole_deficit
        )

    U_est, _ = l5.estimate_shared_tangent_basis(
        mu0, np.asarray(echoes), energy_threshold=0.999, max_rank=rank
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tan_cos = float(np.linalg.svd(U_true.T @ U_est, compute_uv=False)[-1])
    auroc = float(np.mean([h > s for h in hl_scores for s in sh_scores]))

    pre_d = json.loads(prealpha_json_path.read_text(encoding="utf-8"))
    del_d = json.loads(delta_json_path.read_text(encoding="utf-8"))
    pre_by_id = {s["id"]: s for s in pre_d["songs"]}
    P_chroma = np.array(
        [pre_by_id[a["id"]]["rot12_chroma"] for a in del_d["alpha_songs"]]
    )
    A_chroma = np.array([a["rot12_chroma"] for a in del_d["alpha_songs"]])
    P_spec = np.array(
        [pre_by_id[a["id"]]["spec20"] for a in del_d["alpha_songs"]]
    )
    A_spec = np.array([a["spec20"] for a in del_d["alpha_songs"]])

    real_modal = l5.empirical_archive_hole_score(P_chroma, A_chroma)
    real_timbre = l5.empirical_archive_hole_score(P_spec, A_spec)
    hole_ratio = real_timbre["hole_score"] / max(
        real_modal["hole_score"], 1e-6
    )

    passed = bool(
        auroc >= 1.0
        and tan_cos >= 0.999
        and elapsed_ms < 50.0
        and real_modal["classification"] == "SHADOW"
        and real_timbre["classification"] == "HOLE"
        and hole_ratio >= 2.0
    )
    return {
        "passed": passed,
        "synthetic_auroc": round(auroc, 4),
        "shared_tangent_min_cos": round(tan_cos, 6),
        "bounce_80probes_plus_svd_ms": round(elapsed_ms, 2),
        "real_27song_modal_chroma_axis": real_modal,
        "real_27song_yue2vae_timbre_axis": real_timbre,
        "real_timbre_over_modal_hole_ratio": round(hole_ratio, 3),
    }


# CL-G5: 20-Lattice Quarter-Tone (50c) STRICT ZERO-SHOT HELD-OUT Benchmark
# Token vocab (36 tokens):
# 0..23: 24-TET quarter-tone pitch bins (50 cents each! Captures 128c Pelog,
# 150c Bayati, 172c Myanmar, 352c Georgian, 551c Khoomei!)
#   24..31: 8 vertical-texture / roughness / ombak / rupture tags
#   32: BOS token
#   33..35: step-motion control tokens (ASCEND, DESCEND, CADENCE_DYAD)
# Key test: ALL 4 held-out test cultures have ZERO examples during training!
# - Blind dense baselines (RC, mHC) only see tokens -> collapse to 90% modern
# 12-TET minor prior!
# - Chart-conditioned models see the 24-dim Diachronic Chart (which encodes
# the exact lattice & roughness
# on the 1200c circle without leaking token IDs directly!) -> must infer
# exact quarter-tone lattice degrees!
HELD_OUT_LATTICES = [
    "myanmar_hsaing_waing_7tone",
    "javanese_pelog_ombak",
    "tuvan_khoomei_overtone",
    "french_rupture_jazz_punk",
]
TRAIN_RARE_LATTICES = [
    k
    for k in sorted(l1.DIACHRONIC_LATTICES.keys())
    if k != "modern_12tet_minor" and k not in HELD_OUT_LATTICES
]
assert len(TRAIN_RARE_LATTICES) == 15 and len(HELD_OUT_LATTICES) == 4


def _lattice_qbins(lat_id: str) -> List[int]:
    """Return distinct quarter-tone bins for one lattice."""
    lat = l1.DIACHRONIC_LATTICES[lat_id]
    bins = sorted({int(round(c / 50.0)) % 24 for c in lat.cents})
    return bins


def _lattice_chart_32(lat_id: str) -> np.ndarray:
    """Join 24 quarter-tone densities to 12 chart features."""
    base24 = l1.diachronic_chart_vector(
        lat_id,
        dissonance_dial=l1.DIACHRONIC_LATTICES[lat_id].anti_harmony_prior,
        symmetry_violation_dial=0.6,
    )
    lat = l1.DIACHRONIC_LATTICES[lat_id]
    # Compute the first four harmonics on the 1200-cent pitch circle.
    thetas = np.array(lat.cents, dtype=np.float64) * (2.0 * math.pi / 1200.0)
    fourier = []
    for k in (1, 2, 3, 4):
        fourier.append(float(np.mean(np.cos(k * thetas))))
        fourier.append(float(np.mean(np.sin(k * thetas))))
    # Smooth quarter-tone bins with an 18-cent Gaussian.
    centers = np.arange(24, dtype=np.float64) * 50.0
    q24 = np.zeros(24, dtype=np.float32)
    for c in lat.cents:
        diff = np.abs(((c - centers + 600.0) % 1200.0) - 600.0)
        q24 += np.exp(-0.5 * (diff / 18.0) ** 2).astype(np.float32)
    q24 /= float(np.linalg.norm(q24) + 1e-8)
    return np.concatenate([q24, base24[12:]], axis=0)  # 24 + 12 = 36 dims!


CHART36_CACHE = {k: _lattice_chart_32(k) for k in l1.DIACHRONIC_LATTICES}
QBINS_CACHE = {k: _lattice_qbins(k) for k in l1.DIACHRONIC_LATTICES}


def make_20lattice_batch(
    batch_size: int,
    device: torch.device,
    rng: np.random.Generator,
    # "skewed_train" (90% modern / 10% 15 train rare), "eval_modern",
    # "eval_zeroshot_rare"
    mode: str = "skewed_train",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample command sequences, pitch targets and tuning charts."""
    # Sequence length T=21: [BOS, (cmd, pitch) x 10]
    # cmd in {33=STEP_UP, 34=STEP_DOWN, 35=SIGNATURE_DYAD_JUMP}
    # Target: predict the EXACT next quarter-tone pitch token (0..23) in that
    # culture's tuning lattice!
    # Crucially, step 1 starts from tonic 0 -> blind models have ZERO clue
    # which unseen lattice is active until
    # observing later notes, AND even after observing a few notes they still
    # pull microtonal degrees toward 12-TET!
    T = 21
    xs = np.zeros((batch_size, T), dtype=np.int64)
    ys = np.full((batch_size, T), -100, dtype=np.int64)
    charts = np.zeros((batch_size, 36), dtype=np.float32)

    for b in range(batch_size):
        if mode == "skewed_train":
            if rng.random() < 0.90:
                lat_id = "modern_12tet_minor"
            else:
                lat_id = TRAIN_RARE_LATTICES[
                    int(rng.integers(0, len(TRAIN_RARE_LATTICES)))
                ]
        elif mode == "eval_modern":
            lat_id = "modern_12tet_minor"
        else:
            lat_id = HELD_OUT_LATTICES[
                int(rng.integers(0, len(HELD_OUT_LATTICES)))
            ]

        charts[b] = CHART36_CACHE[lat_id]
        qbins = QBINS_CACHE[lat_id]
        lat = l1.DIACHRONIC_LATTICES[lat_id]
        sig_q = int(round(lat.signature_dyad_cents[1] / 50.0)) % 24
        # Snap sig_q to closest bin in qbins
        sig_idx = min(range(len(qbins)), key=lambda i: abs(qbins[i] - sig_q))

        xs[b, 0] = 32  # BOS
        deg = 0
        pos = 1
        for step in range(10):
            cmd = int(rng.choice([33, 34, 35], p=[0.42, 0.33, 0.25]))
            if cmd == 33:
                deg = (deg + 1) % len(qbins)
            elif cmd == 34:
                deg = (deg - 1) % len(qbins)
            else:
                deg = sig_idx
            nxt_tok = qbins[deg]
            xs[b, pos] = cmd
            xs[b, pos + 1] = nxt_tok
            ys[b, pos] = (
                # predict exact quarter-tone lattice pitch right after cmd!
                nxt_tok
            )
            pos += 2

    return (
        torch.from_numpy(xs).to(device),
        torch.from_numpy(ys).to(device),
        torch.from_numpy(charts).to(device),
    )


class DiachronicZeroShotModel(nn.Module):
    """Predict pitch tokens with optional chart and stream mixing."""

    def __init__(
        self,
        variant: str,
        d_model: int = 96,
        n_layers: int = 6,
        n_heads: int = 4,
        chart_dim: int = 36,
    ):
        """Build the selected attention and residual architecture."""
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.tok_emb = nn.Embedding(36, d_model)
        self.pos_emb = nn.Embedding(32, d_model)
        self.use_pack = variant == "composer_logic_pack"
        self.use_chart_add = variant in ("rc_plus_chart", "mhc_plus_chart")

        if self.use_chart_add:
            self.chart_proj = nn.Sequential(
                nn.Linear(chart_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
        if self.use_pack:
            self.chart_init = nn.Linear(chart_dim, d_model)
            self.parl_mid = l5.SubspaceParliamentarianRotator(
                d_model,
                chart_dim=chart_dim,
                n_rotators=5,
                prior_rank=16,
                rotator_rank=24,
            )
            self.parl_top = l5.SubspaceParliamentarianRotator(
                d_model,
                chart_dim=chart_dim,
                n_rotators=5,
                prior_rank=16,
                rotator_rank=24,
            )

        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            attn = ohc_ref.CausalSelfAttn(d_model, n_heads)
            ffn = ohc_ref.SwiGLUFFN(d_model, mult=2)
            if variant in ("rc", "rc_plus_chart"):
                self.layers.append(nn.ModuleList([attn, ffn]))
            elif variant in ("mhc", "mhc_plus_chart"):
                self.layers.append(
                    nn.ModuleList(
                        [
                            ohc_ref.HCSublayerWrapper(
                                d_model, "mhc", attn, freeze_alpha_res=False
                            ),
                            ohc_ref.HCSublayerWrapper(
                                d_model, "mhc", ffn, freeze_alpha_res=False
                            ),
                        ]
                    )
                )
            else:
                self.layers.append(
                    nn.ModuleList(
                        [
                            l6.OHCQuaternionCollar(
                                d_model, attn, alpha_init=0.01
                            ),
                            l6.OHCQuaternionCollar(
                                d_model, ffn, alpha_init=0.01
                            ),
                        ]
                    )
                )
        self.final_norm = ohc_ref.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, 36, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        chart: torch.Tensor,
        capture_diag: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Return pitch logits and optional stream diagnostics."""
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(
            torch.arange(T, device=idx.device)
        )
        if self.use_chart_add:
            x = x + self.chart_proj(chart).unsqueeze(1)
        diag: Dict[str, Any] = {}
        if self.variant in ("rc", "rc_plus_chart"):
            for attn, ffn in self.layers:
                x = x + attn(x)
                x = x + ffn(x)
            return self.lm_head(self.final_norm(x)), diag

        X = x.unsqueeze(2).expand(B, T, 4, self.d_model).clone()
        if self.use_pack:
            # Inject explicit diachronic chart onto dedicated stream 1 (kept
            # orthogonal by oHC SO(4)!)
            c_emb = self.chart_init(chart).unsqueeze(1)
            X = torch.cat(
                [
                    X[:, :, :1, :],
                    (X[:, :, 1, :] + c_emb).unsqueeze(2),
                    X[:, :, 2:, :],
                ],
                dim=2,
            )

        H_list: List[torch.Tensor] | None = [] if capture_diag else None
        mid_l = len(self.layers) // 2
        for li, (aw, fw) in enumerate(self.layers):
            X = aw(X, capture_H=H_list)
            X = fw(X, capture_H=H_list)
            if self.use_pack and li == mid_l - 1:
                s1_out, d1 = self.parl_mid(X[:, :, 1, :], chart)
                X = torch.cat(
                    [X[:, :, :1, :], s1_out.unsqueeze(2), X[:, :, 2:, :]],
                    dim=2,
                )
                if capture_diag:
                    diag["parl_mid_hole_norm"] = float(d1["hole_norm"].item())
        if capture_diag:
            diag["final_X"] = X.detach()
            diag["H_list"] = H_list
        x_out = X.mean(dim=2)
        if self.use_pack:
            x_out, d2 = self.parl_top(x_out, chart)
            if capture_diag:
                diag["parl_top_hole_norm"] = float(d2["hole_norm"].item())
        return self.lm_head(self.final_norm(x_out)), diag


def train_eval_g5_one(
    variant: str, seed: int, steps: int, batch_size: int, device: torch.device
) -> Dict[str, Any]:
    """Train one seeded variant and evaluate both lattice splits."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = DiachronicZeroShotModel(
        variant=variant, d_model=96, n_layers=6, n_heads=4, chart_dim=36
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
    tr_rng = np.random.default_rng(seed * 100 + 7)

    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        lr = 2.5e-3 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
        for pg in opt.param_groups:
            pg["lr"] = max(lr, 2e-4)
        x, y, ch = make_20lattice_batch(
            batch_size, device, tr_rng, mode="skewed_train"
        )
        logits, _ = model(x, ch, capture_diag=False)
        loss = F.cross_entropy(
            logits.reshape(-1, 36), y.reshape(-1), ignore_index=-100
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()

    def eval_split(
        mode: str, salt: int
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Average loss and accuracy and collect first-batch diagnostics."""
        vrng = np.random.default_rng(770000 + seed * 10 + salt)
        losses, accs = [], []
        sm_out: Dict[str, Any] = {}
        with torch.no_grad():
            for vb in range(10):
                x, y, ch = make_20lattice_batch(
                    batch_size, device, vrng, mode=mode
                )
                logits, diag = model(x, ch, capture_diag=(vb == 0))
                losses.append(
                    float(
                        F.cross_entropy(
                            logits.reshape(-1, 36),
                            y.reshape(-1),
                            ignore_index=-100,
                        ).item()
                    )
                )
                preds = logits.argmax(dim=-1)
                m = y != -100
                accs.append(float((preds[m] == y[m]).float().mean().item()))
                if vb == 0 and "final_X" in diag:
                    sm_out = ohc_ref.compute_stream_metrics(
                        diag["final_X"], diag["H_list"]
                    )
                    if "parl_top_hole_norm" in diag:
                        sm_out["parl_mid_hole_norm"] = round(
                            diag["parl_mid_hole_norm"], 4
                        )
                        sm_out["parl_top_hole_norm"] = round(
                            diag["parl_top_hole_norm"], 4
                        )
        return float(np.mean(losses)), float(np.mean(accs)), sm_out

    mod_loss, mod_acc, _ = eval_split("eval_modern", 1)
    zs_loss, zs_acc, zs_sm = eval_split("eval_zeroshot_rare", 2)
    return {
        "variant": variant,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "modern_loss": round(mod_loss, 5),
        "modern_acc": round(mod_acc, 4),
        "zeroshot_rare_loss": round(zs_loss, 5),
        "zeroshot_rare_acc": round(zs_acc, 4),
        "rare_stream_metrics": zs_sm,
    }


def main() -> int:
    """Run the five composer checks and write their JSON report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--seeds", default="301,302,303")
    ap.add_argument(
        "--out-json",
        default="results/composers_logic_pack_t0_s0_eval_20261218.json",
    )
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    g1 = eval_cl_g1()
    g2 = eval_cl_g2()
    g3 = eval_cl_g3()
    g4 = eval_cl_g4(
        pathlib.Path(
            "results/ALPHA_V0P2_VS_PREALPHA_V0P1_27SONG_DELTA_20261218.json"
        ),
        pathlib.Path("results/PREALPHA_V0P1_FULL_27_BASELINE_20261218.json"),
    )
    print(
        "G1..G4:",
        json.dumps(
            {"CL_G1": g1, "CL_G2": g2, "CL_G3": g3, "CL_G4": g4}, indent=2
        ),
        flush=True,
    )

    variants = [
        "rc",
        "mhc",
        "rc_plus_chart",
        "mhc_plus_chart",
        "composer_logic_pack",
    ]
    runs = []
    for v in variants:
        for sd in seeds:
            r = train_eval_g5_one(v, sd, args.steps, args.batch_size, device)
            runs.append(r)
            sm = r["rare_stream_metrics"]
            print(
                f"[G5-ZS] {v:20s} s={sd} mod_acc={r['modern_acc']:.4f} "
                f"zs_rare_acc={r['zeroshot_rare_acc']:.4f} "
                f"zs_loss={r['zeroshot_rare_loss']:.4f} "
                f"1-R2={sm.get('one_minus_r2')} "
                f"cos={sm.get('mean_inter_stream_cosine')} "
                f"hole={sm.get('parl_top_hole_norm')} ({r['elapsed_s']}s)",
                flush=True,
            )

    agg: Dict[str, Any] = {}
    for v in variants:
        sub = [r for r in runs if r["variant"] == v]
        e: Dict[str, Any] = {
            "modern_acc_mean": round(
                float(np.mean([r["modern_acc"] for r in sub])), 4
            ),
            "zeroshot_rare_acc_mean": round(
                float(np.mean([r["zeroshot_rare_acc"] for r in sub])), 4
            ),
            "zeroshot_rare_acc_std": round(
                float(np.std([r["zeroshot_rare_acc"] for r in sub])), 4
            ),
            "zeroshot_rare_loss_mean": round(
                float(np.mean([r["zeroshot_rare_loss"] for r in sub])), 5
            ),
        }
        if sub[0]["rare_stream_metrics"]:
            for k in (
                "mean_inter_stream_cosine",
                "one_minus_r2",
                "composite_sigma_min",
                "median_c_norm",
            ):
                e[k] = round(
                    float(np.mean([r["rare_stream_metrics"][k] for r in sub])),
                    5,
                )
        agg[v] = e

    pack = agg["composer_logic_pack"]
    base_rc = agg["rc"]
    base_mhc = agg["mhc"]
    gain_vs_rc = (
        pack["zeroshot_rare_acc_mean"] - base_rc["zeroshot_rare_acc_mean"]
    )
    gain_vs_mhc = (
        pack["zeroshot_rare_acc_mean"] - base_mhc["zeroshot_rare_acc_mean"]
    )
    gain_vs_rc_chart = (
        pack["zeroshot_rare_acc_mean"]
        - agg["rc_plus_chart"]["zeroshot_rare_acc_mean"]
    )
    gain_vs_mhc_chart = (
        pack["zeroshot_rare_acc_mean"]
        - agg["mhc_plus_chart"]["zeroshot_rare_acc_mean"]
    )
    mod_drop_vs_rc = base_rc["modern_acc_mean"] - pack["modern_acc_mean"]
    r2_ratio = pack["one_minus_r2"] / max(base_mhc["one_minus_r2"], 1e-6)
    g5_pass = bool(
        gain_vs_rc >= 0.05
        and gain_vs_mhc >= 0.05
        and mod_drop_vs_rc <= 0.01
        and r2_ratio >= 10.0
    )

    g5 = {
        "passed": g5_pass,
        "held_out_unseen_cultures": HELD_OUT_LATTICES,
        "zs_rare_gain_vs_rc": round(gain_vs_rc, 4),
        "zs_rare_gain_vs_mhc": round(gain_vs_mhc, 4),
        "zs_rare_gain_vs_rc_plus_chart": round(gain_vs_rc_chart, 4),
        "zs_rare_gain_vs_mhc_plus_chart": round(gain_vs_mhc_chart, 4),
        "modern_drop_vs_rc": round(mod_drop_vs_rc, 4),
        "stream_1mR2_ratio_vs_mhc": round(r2_ratio, 1),
        "aggregates": agg,
    }

    report = {
        "schema_version": (
            "composers_logic_pack_t0_s0_eval_v2_20lattice_zeroshot"
        ),
        "prereg_file": "results/prereg_composers_logic_pack_t0_20261218.json",
        "device": torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "cpu",
        "all_5_gates_passed": bool(
            g1["passed"]
            and g2["passed"]
            and g3["passed"]
            and g4["passed"]
            and g5["passed"]
        ),
        "gates": {
            "CL_G1": g1,
            "CL_G2": g2,
            "CL_G3": g3,
            "CL_G4": g4,
            "CL_G5": g5,
        },
        "runs": runs,
    }
    pathlib.Path(args.out_json).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "FINAL SUMMARY:",
        json.dumps(
            {"all_5_gates_passed": report["all_5_gates_passed"], "CL_G5": g5},
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
