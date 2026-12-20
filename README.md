# Plato's Toolkit

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

Open Apache-2.0 collection of verifiable atomic geometry, acoustic physics, routing, and comparative literature tools built by **Atlas Research / Monkey Alignment**, alongside a living catalog of every upstream open tool, paper, and historical prior art (1523 to 2026) that inspired or informed our work.

**Live Portal:** [atlas3dss.github.io/platos-toolkit](https://atlas3dss.github.io/platos-toolkit/) | **Main Lab:** [monkeyalignment.com](https://monkeyalignment.com/) | **Interactive Audio Lab:** [Plato's Phonograph](https://monkeyalignment.com/platos-phonograph/)

## Plain-English Overview

- **What breaks without it:** Monolithic models blur historical tuning systems into 12-TET, hide lossy MP3 masking artifacts before acoustic projection, trigger chatter on discrete-vs-continuous regime switches, and invent quotes in literary close reading without source checks.
- **What it does:** Packages four standalone, patent-free atomic toolkits (`Composer's Logic Pack`, `Modal-Physics Acoustic Codec`, `Crossover Knee & Slotine Clutch`, and the zero-math offline `Global Folklore & Literature Atlas Workbench` with Windows `.exe` kit) plus a complete upstream credit ledger ([UPSTREAM_INSPIRATIONS.md](UPSTREAM_INSPIRATIONS.md)) and zero-media `Apache-2.0` license isolation (`29/29` SHA-256 verified files).
- **How to use it:** Open `docs/folklore-workbench.html` directly in any browser, browse `tools/`, or run `python3 -B -W error -m unittest discover -s tests -p 'test_*.py'` (`5/5` repository checks) and `sha256sum -c SHA256SUMS.txt` offline.

### Opt-In Integration Hooks

Every Python module, HTML workbench, JSON catalog, and checksum file here runs standalone with zero vendor lock-in:

- **Standalone local verification:** Run `python3 -B -W error -m unittest discover -s tests -p 'test_*.py'` and `sha256sum -c SHA256SUMS.txt` (`29` files in the manifest).
- **Optional local inference (`atlas-ingine`):** Users pairing these Apache-2.0 acoustic/routing primitives with native local C++/CUDA serving can inspect [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine); optional and independent of this toolkit.
- **Optional verification and omni-modal tools (`omni`):** Users evaluating Verified-Ledger host coupling or modular multimodal decision/authorization primitives can inspect [`Atlas3DSS/atlas-verified-ledger`](https://github.com/Atlas3DSS/atlas-verified-ledger), [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966), and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet); standalone and opt-in with zero forced workflow.

---

## Engineering Specification & Reproducibility

### Target System & Hardware

The reference environment is Ubuntu 24.04 on x86-64 with Python 3.12,
NumPy 2.4.3, PyTorch 2.9.1, Matplotlib 3.10.8 and Node.js 26.12.1.
All 17 tests run on CPU. Node.js checks the embedded JavaScript, and GNU
Coreutils provides `sha256sum`. The offline HTML workbench only needs a
browser.

The experiment scripts select CUDA when available. Audio export and the
MP3 comparison also use FFmpeg. Neither a GPU nor FFmpeg is required for
the tests.

### Data Provenance & Known Limitations

- The tuning tables and meter definitions live in
  [layer 1](tools/composers_logic_pack/layer1_diachronic_tuning.py) and
  [layer 2](tools/composers_logic_pack/layer2_metric_algebra.py).
  The acoustic and tracking tests generate signals in memory. The audio
  guard checks file extensions and cannot detect a lossy source converted
  to WAV or FLAC.
- The [folklore analyzer](tools/folklore_atlas/folklore_atlas_analyzer.py)
  contains 12 historical text samples. The [base study](tools/folklore_atlas/folklore_red_riding_hood_workbench.py)
  supplies seven Red Riding Hood variants and the [global workbench](tools/folklore_atlas/build_global_folklore_workbench.py)
  adds four. Each record includes a source label. Motif counts describe
  these selections and depend on the wording and matching rules.
- The numerical benchmarks below are reported results. The tests exercise
  individual components. Repeating the full Composer's Logic Pack study
  also requires `ohc_so4_s0_audit`, `verified_ipa_lexicon_and_gate` and
  the two 27-song baseline and delta JSON files referenced by
  [the runner](tools/composers_logic_pack/run_cl_g5_gpu_falsification.py).
  These inputs are external to this checkout.

### Step-by-Step How to Install & Reproduce

1. Clone the repository and record the revision. For a repeat run, use
   `git checkout --detach <recorded-sha>` before verifying the files.

   ```bash
   git clone https://github.com/Atlas3DSS/platos-toolkit.git
   cd platos-toolkit
   git rev-parse HEAD
   sha256sum -c SHA256SUMS.txt
   ```

2. Keep the environment outside the checkout because the integrity tests
   scan the entire tree. [requirements.txt](requirements.txt) pins the
   direct dependencies for Python 3.12. [pyproject.toml](pyproject.toml)
   declares the supported ranges for package installs.

   ```bash
   python3.12 -m venv ../platos-venv
   source ../platos-venv/bin/activate
   python -m pip install -r requirements.txt
   node --version
   ```

3. Run all four suites from the repository root. After installation,
   verification works offline. Expect 5 repository checks, 5 composer
   tests, 3 crossover tests and 4 codec tests, with no failures or skips.

   ```bash
   for suite in tests tools/composers_logic_pack tools/crossover_knee tools/modal_physics_codec
   do
       python -B -W error -m unittest discover -s "$suite" -p 'test_*.py' -v || exit 1
   done
   ```

4. Open [the workbench](docs/folklore-workbench.html) locally to inspect
   the texts. To reproduce the 12-text analysis and export JSON, CSV and
   a plot, choose an empty output directory outside the checkout.

   ```bash
   python -B tools/folklore_atlas/folklore_atlas_analyzer.py --out-dir ../platos-analysis
   ```

## Technical Reference

### Core Principle: Thank, Break, Observe, Remake from Atomic Parts

We do not clone black-box systems or hide upstream lineage. For every external paper, repository, or historical framework we study, we record the exact source and license in [UPSTREAM_INSPIRATIONS.md](UPSTREAM_INSPIRATIONS.md), identify what genuinely works, document where its assumptions hit physical or geometric limits, and remake only the minimal patent-free atomic elements needed for our own open tools.

### The Plato Family of Repositories

| Project | Role | License | Live / Source |
|---|---|---|---|
| **Plato's Toolkit** *(this repo)* | Pinnable hub of standalone atomic tools, verifiable scripts, Windows offline workbench, and upstream inspiration index | Apache-2.0 | [GitHub](https://github.com/Atlas3DSS/platos-toolkit) |
| **Plato's Phonograph** | Interactive speech-geometry, blind script, and lossless 48 kHz historical audio lab (92 items, 73 lossless FLACs) | Apache-2.0 (code) | [Live Lab](https://monkeyalignment.com/platos-phonograph/) / [GitHub](https://github.com/Atlas3DSS/platos-phonograph) |
| **Plato's Flashlight** | Frozen representation-geometry probes and interactive steering/manifold workbench | Apache-2.0 | [Live Lab](https://monkeyalignment.com/platos-phonograph/flashlight/) / [GitHub](https://github.com/Atlas3DSS/platos-flashlight-audio-manifold-demos) |
| **Plato's Key (SwiGLU Pullback)** | Exact geometric pullback probes across gated MLP layers | Apache-2.0 | [GitHub](https://github.com/Atlas3DSS/platos-key-swiglu-pullback) |
| **Gutenberg's Manifold** (`Plato's Lenses` / `Plato's Crayons` / `Plato's Voice Box`) | Lossless `H(Z \| X) = 0` manifold-aware tokenization with on-disk open linguistic priors (`PanPhon`, `PHOIBLE`, `WOLD`, `WikiPron`, `CMUdict`, `Lexique`, `UCD`) | MITNC-1.0 | [GitHub](https://github.com/Atlas3DSS/gutenbergs-manifold) |
| **Gutenberg's Slide Deck** | Atomic multi-prior Bullion flat-map tools, TLPQ rank-knee preset dials (`r=1,2,4`), INT4 slide packer, and Monkey Graph walker across 27 pre-1925 public-domain voices | Apache-2.0 | [GitHub](https://github.com/Atlas3DSS/gutenbergs-slide-deck) |
| **Plato's Kaleidoscope** | Four-era (`~3000 BCE-1925 CE`) pre-1925 parallel-text dip-stick hub & Kaleidoscope sparse human prior tying 4 chronological era repos (`era-01`..`era-04`, `970` passages, `4` models, `att-3aecfa91`) back to `frm-tools` and UNLV Track 01B (The Arts) + [Arts & Multi-Modality Call to Action](https://github.com/Atlas3DSS/unlv-masters-thesis/blob/main/01_anthropology_linguistics/CALL_TO_ACTION_KALEIDOSCOPE_HUMAN_PRIOR.md) (preserving irreproducible human variance as a `4-8` bit pump) | Apache-2.0 | [GitHub](https://github.com/Atlas3DSS/platos-kaleidoscope) |
| **Quotient-Manifold Bridges** | Prose-stripped minor mathematical sub-thesis (UNLV Track 07): five coupled classical conservation inequalities (`O(k)` local Procrustes, Stone/Radon-Nikodym, Welch/simplex, Gomory rank deficit, Von Neumann/Wald/Meredith), 9 open attack vectors, and 13 pre-registered live-silicon vaults across 3 labs | Apache-2.0 | [GitHub](https://github.com/Atlas3DSS/quotient-manifold-bridges) |
| **Monkey Fleas** | Plank-scale deterministic entropy gating, bit-exact rANS packing, `Q16.32` error-feedback integer online heads, and `O(1)` Verified-Ledger host coupling | MITNC-1.0 | [GitHub](https://github.com/Atlas3DSS/monkey-fleas) |
| **Ancient Fable Songs & Ledger Showcase** | License-isolated `CC BY-NC 4.0` audio/cinema host streaming on demand to Plato's Phonograph (attributing `m-a-p/YuE2-3B` & `YuE2-Vae`) | CC BY-NC 4.0 | [Showcase](https://atlas3dss.github.io/ancient-fable-songs-and-yue2-ledger-rft/) / [HF Lossless FLACs](https://huggingface.co/datasets/Atlas3D/ancient-fable-songs-and-yue2-ledger-rft) |

### Atomic Tools Included in This Repository

#### 1. Composer's Logic Pack (`tools/composers_logic_pack/`)
Patent-free 1965 to 1995 music, tuning, and prosody geometry layers:
- **Layer 1 (`layer1_diachronic_tuning.py`):** 20 global historical tuning lattices (Quarter-Comma Meantone 1523, Tuvan *Khoomei/Sygyt* harmonic verifier, Javanese Pelog/Slendro *ombak*, Myanmar Hsaing Waing, Persian Shur/Koron, Indian 22-Shruti, Chinese Guqin, Japanese Gagaku, Ethiopian Anchihoye, Georgian neutral polyphony, Baltic Sutartines, Andean Siku, and more) plus Plomp-Levelt (1965) and Sethares (1993) acoustic roughness.
- **Layer 2 (`layer2_metric_algebra.py`):** Bjorklund (1975) Euclidean rhythms, 12 historical additive meters, and continuous symmetry-violation control.
- **Layer 4 (`layer4_lossless_prosody_seam.py`):** Fail-closed Lossless-Before-Projection guard rejecting lossy formats (`.mp3`, `.aac`, `.opus`, `.ogg`, `.m4a`, `.wma`) prior to analysis or projection.
- **Layer 5 (`layer5_bounce_and_parliamentarian.py`):** Cheap `O(d)` Shared-Center Bounce Test (distinguishing an occluded **Shadow** from a missing orthogonal **Hole** and locating shared tangent axes) plus Multi-Scale `1/3/5/12` Subspace Parliamentarian Rotator `(I - P_prior) P_req`.
- **Layer 6 (`layer6_ohc_collar.py`):** 4-stream `SO(4)` unit-quaternion Orthogonal Hyper-Connections collar (`outer(q, r) @ M_16`, exact norm `1.0`, frozen `alpha_res = 0.01`).

#### 2. Modal-Physics Acoustic Codec Litmus (`tools/modal_physics_codec/`)
Patent-free 1960 to 1995 source-filter and digital modal resonator synthesis (Fant 1960, Klatt 1980, Smith 1987, Serra & Smith 1990, Pietro Aaron 1523) on lossless 48 kHz 24-bit WAV/FLAC:
- Tuvan *Khoomei / Sygyt / Kargyraa* locked-drone harmonic partial isolation (`+20.07 dB` min isolation, `F0 std = 0.07 Hz`).
- Renaissance Quarter-Comma Meantone (`386.31c` pure `5:4` major third, `-32.93 dB` beating suppression vs modern 12-TET).
- 8 held-out ancient physical acoustic resonators recovering ground-truth 20-band timbre diversity (`0.3160` vs `0.3137`, `1380x` lower MSE than a pop-skewed dense VAE bottleneck).

#### 3. Crossover Knee & Gear-Clearance Clutch (`tools/crossover_knee/`)
Empirical regime-boundary finder (`crossover_knee_m80_m81_s0.py`):
- Discrete Ratchet vs Continuous Ball data-shape knee (`kappa* = 0.236`).
- Monolithic dense prior vs Microkernel register cardinality knee (`K* = 2`, `+50.96 pp` at `K = 32`).
- Smooth Slotine gear-clearance clutch (`delta_slack = 0.06`, `36.6x` chatter reduction) and live residual-friction alarm (`r_slop(t)` binding AUROC `1.0`).

#### 4. Global Folklore & Literature Atlas Workbench (`tools/folklore_atlas/` & `docs/folklore-workbench.html`)
Zero-math-required, full-prose-preserving computational folkloristics toolkit for comparative literature research:
- **Global 6-Region *Little Red Riding Hood* (`ATU 333 / 123`) Demo:** 11 historical and global variants across Europe, East Asia, Africa, Middle East, South Asia, and the Americas showing which motifs are universal (`6/6` regions: predator disguise + protagonist self-rescue) vs late European print inventions (`1/6`: red hood, male huntsman, obedience moral).
- **Fairies, Magic & Witchcraft Atlas:** 12 primary public-domain historical texts (1000 to 1893 CE) with exact line-numbered Thompson `F/D/G` motif concordance, Shared-Center Erasure Bounce Test, and line-by-line scribe/inquisitor voice-seam highlighting.
- **Massive Lit-Review & Global Conjecture Tester:** Multi-file batch uploader mapping regional support vs explicit counter-examples.
- **Guarded AI Research Assistant (Google Gemini, Anthropic Claude, OpenAI):** Bring-your-own-account hooks wrapped in a client/server verification collar that audits every double-quoted phrase word-for-word against loaded source texts (flagging invented quotes immediately) and checks for counter-example balance.
- **Windows Offline & Standalone `.exe` Packaging (`tools/folklore_atlas/windows_app/`):** Double-click `docs/folklore-workbench.html` directly in Edge/Chrome or build a native standalone `FolkloreAtlas.exe` via `build_windows_exe.bat`.

### Quick Verification

```bash
python3 -B -W error -m unittest discover -s tests -p 'test_*.py'
sha256sum -c SHA256SUMS.txt
```

### License Isolation

All code and documentation in `Atlas3DSS/platos-toolkit` are licensed under **Apache-2.0** with the Axiom-0 / MITNC-1.0 Section 2 exclusion and Appendix A (see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md)). Zero `CC BY-NC` media bytes and zero `GPL-3` dependencies are included in this repository. All external credits and licenses are maintained in [UPSTREAM_INSPIRATIONS.md](UPSTREAM_INSPIRATIONS.md).
