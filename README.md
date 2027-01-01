# Plato's Toolkit

## L0 · A letter to the Plato's Key community

We thank Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau and Christopher Ré at Stanford Hazy Research. They coined [Plato's Key](https://github.com/HazyResearch/platos-key) and published the [November 2026 protocol](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).
You gave us a way to ask what crosses between two frozen models. We found a useful distinction in the voice of a whisperer. We could read the switch in a second talker. Writing it back did not reliably produce a whisper.

We welcome corrections, especially a simpler control that accounts for one of our gains. Please give the model pair, the held-out material and the result that would change your mind. Ours are below.

[Portal](https://atlas3dss.github.io/platos-toolkit/) · [Workbench](docs/folklore-workbench.html) · [Sources and contributors](UPSTREAM_INSPIRATIONS.md) · [Cantor's Toolkit](https://github.com/Atlas3DSS/cantors-toolkit) · [Atlas Toolkit](https://github.com/Atlas3DSS/atlas-toolkit) · [Atlas lab](https://monkeyalignment.com/)

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## Where our experiments meet yours

These comparisons follow Hazy's [README](https://github.com/HazyResearch/platos-key#follow-up-work) and [December archive](https://github.com/HazyResearch/platos-key/blob/main/docs/archive.md). The results below belong to the linked Atlas runs. The tasks and denominators differ across groups.

### Can we read a switch and write it back?

[platos-key-swiglu-pullback](https://github.com/Atlas3DSS/platos-key-swiglu-pullback) asks what survives Hazy's map inside a gated layer. [cuuper22's Frankengraft](https://cuuper22.github.io/frankengraft/) moves neurons. [Meyer](https://c-by-b.ai/posts/xmodel-concept-transfer/) tests concept directions and [Lie](https://albertlieyingadrian.github.io/steerlab/experiments/platos-key/report-v2/) tests safety probes. We share their interest in the intervention after alignment. [Gupta & Gupta](https://www.lesswrong.com/posts/xvHHwMxDmXDFxFQab/can-one-hidden-state-make-a-reasoning-model-safer-putting-1) found no added benefit over uniform scaling in their safety comparison. Keep that control.

On [417 speech units](https://github.com/Atlas3DSS/platos-key-swiglu-pullback/tree/main/experiments/01_speech_switch_pullback), median Spearman `r` was `0.8532` for SwiGLU and `-0.0064` for `Linear_PreAct`. Our stronger linear comparator, `TwoLayerNorm`, reached `0.8400`. The gap missed our `0.10` threshold. All 17 named switches beat the three primary linear controls. [Whispering still failed the write test](https://github.com/Atlas3DSS/platos-key-swiglu-pullback/tree/main/experiments/03_write_asymmetry).

### How far can a single map travel?

[local-tangent-procrustes-hub](https://github.com/Atlas3DSS/local-tangent-procrustes-hub) takes up Hazy's [shared_space.py](https://github.com/HazyResearch/platos-key/blob/main/src/platos_key/shared_space.py) and [chaining.py](https://github.com/HazyResearch/platos-key/blob/main/src/platos_key/chaining.py), [SynACK's Jung-Plato Lattice](https://github.com/syn-ack-ai/jung-plato-lattice) (generalized Procrustes) and [LuxiaSL's Metabasis](https://github.com/LuxiaSL/metabasis). At `k=64`, GH2 retained `97.1%` of direct accuracy through the hub. GH1 missed its zero-drop condition. Moving from emotion anchors to disjoint words took mean accuracy from `90.97%` to `65.28%` (A1, GH3). That result limits our chart. It leaves the cause open.

[maze-nogood-boundary-transfer](https://github.com/Atlas3DSS/maze-nogood-boundary-transfer) responds directly to Vivien Cheng's maze-transfer prompt across five logical domains (geometry, law, medicine, stories, personal) with a hard carry limit (`k = n - y < n_true`, requiring surrender of a derivable true fact plus carrying a load-bearing false boundary witness to unlock a two-sided door). On live silicon (`12` directed pairs across `Llama-3-3B`, `Qwen2.5-7B`, `Qwen3.5-4B`, `Qwen3.5-0.8B`, zero surface giveaway tags, zero words sent), both local tangent (`96.67%` avoid, `12/12` `Ville M_t >= 20`) and global Procrustes (`97.92%`, beating under-sampled `k=20` on `N=100` English except into `Llama-3-3B`) crushed uniform-scaling-only (`41.67%` avoid, `0.00%` unlock) and shuffled-wall (`54.58%`, `0.83%` unlock); curved multi-domain gauge tests (`H_3 = 2.61`) reverse the global win (`40%` vs `100%` local).

[Parab, Similar Is Not Swappable](https://gautamparab.com/writing/similar-is-not-swappable/) gives the reason to score behavior. Compare [Greenhalgh et al., TransLatent (2612.09098)](https://arxiv.org/abs/2612.09098) on factual swaps. For a cache claim, use [Bandyopadhyay, Universal Neuralese (2612.08683)](https://arxiv.org/abs/2612.08683) and [Chamberlain's KV-cache retest](https://github.com/mcgrof/knlp/blob/main/research/kv_translate/CROSS_MODEL_TRANSFER.md). Our author retrieval score cannot settle either question.

### Whose words are doing the work?

[Fung & Omidvar (2612.12233)](https://arxiv.org/abs/2612.12233) change training corpora. [Reid's symposion](https://github.com/conorreid/symposion) (Ordos Research, Log-011) applies Stanford Hazy Research's Plato's Key protocol (Cheng et al., 2026) across zero-synthetic pre-modern Ancient Greek/Latin and Classical Chinese checkpoints (`Akhilleus` and `Dongpo`, `N=644` anchors): closed-form orthogonal Procrustes clears within-category-shuffled differential log-probability margins (`+0.155` nats, `23/24` pairs), while raw binary continuation flip rates remain near chance (`45.8%` to `52.1%`) under lexical prior asymmetry, contextual RSA drops within all four semantic strata despite higher global correlation, and `ChronoGPT-1999` readout drops (`13.5%` to `29.5%` span) under `87.03%` top-32 spectral anisotropy. [Sapkovych](https://github.com/Nominy/platos-key-donors) supplies corpus-statistic donors and [Latrous](https://github.com/fantahub/platos-key-unused-vocab-slots) recruits unused vocabulary slots. We would hold out a translation before fitting any map and score the corpus-only donor on the same passages.

- [platos-kaleidoscope](https://github.com/Atlas3DSS/platos-kaleidoscope) held out one of six *Odyssey* translations at a time. Pooling five improved mean retrieval on four models. All three `k=64` cross-model gates failed.
- [gutenbergs-manifold](https://github.com/Atlas3DSS/gutenbergs-manifold) checks which distinctions survive byte reconstruction. [gutenbergs-slide-deck](https://github.com/Atlas3DSS/gutenbergs-slide-deck) asks whether a word still separates writers. The larger multilingual sample broke our fixed four-split limit.
- [tools/folklore_atlas](tools/folklore_atlas/) lets a reader check the wording. In the Story of Grandmother the girl unties the rope. In Grimm the huntsman intervenes. A shared tale label loses that difference. `within_group_permutation_and_motif_holdout` adds deterministic within-domain/era line-permutation `p`-values and a top-20% lexical-trigger dropout check to `shared_center_erasure_bounce` and `voice_seam_changepoint_scan`.

### What carries a voice?

[Chen & Li, Can a Voice Change Its Medium? (2612.01594)](https://arxiv.org/abs/2612.01594) study a learned speech bridge. [Gölge](https://erogol.com/2026/12/02/matching-audio-codec-representations-without-training) found ridge stronger than rotation on the tested speech task. [m-e-acc & Pope, Plato's Ears](https://huggingface.co/m-e-acc/platos-ears) graft audio into frozen language models. [@Orwelian84](https://x.com/Orwelian84/status/2133265520032203137) reports speech transfer.

[tools/composers_logic_pack](tools/composers_logic_pack/) supplies tuning, rhythm and prosody controls; `spectral_anisotropy_readout_gate` in [layer 5](tools/composers_logic_pack/layer5_bounce_and_parliamentarian.py) measures donor/recipient effective rank (`erank`) and top-`k` variance concentration (`v_k`) and compares orthogonal Procrustes + global Frobenius scale against `(I - P_nuis)` nuisance-projected Procrustes and regularized Ridge readout. [tools/modal_physics_codec](tools/modal_physics_codec/) synthesizes known partials. [platos-phonograph](https://github.com/Atlas3DSS/platos-phonograph) and [Flashlight](https://github.com/Atlas3DSS/platos-flashlight-audio-manifold-demos) let readers listen and inspect representations. We would match speaker and carrier, then change one partial. A detected harmonic alone tells us little about a listener's judgment.

### What remains after the donor goes away?

[Schindler (2612.15723)](https://arxiv.org/abs/2612.15723) asks whether a recipient reads a newly taught fact. Catalán tests [unlearning with PK-Audit (2612.18595)](https://arxiv.org/abs/2612.18595) and [cross-modal transfer (2612.22508)](https://arxiv.org/abs/2612.22508). Compare [Ide et al.'s weight-edit files](https://github.com/KohsukeIde/next-token-diffs), [Vernij's Plato's Imprint](https://github.com/divergentlabsxyz/platos-imprint), [Pantha's Weightmap](https://github.com/NISH1001/weightmap) and [Zheng's unpaired iKey](https://github.com/kunwuz/ikey). We agree that the choice of donor matters. Remove it, retest the target, then count damage on neighboring examples.

- [quotient-manifold-bridges](https://github.com/Atlas3DSS/quotient-manifold-bridges) records four failed global Ridge gates. In Wall 5, raw sums first lost to baseline at two adapters on Qwen and three on Llama. [tools/crossover_knee](tools/crossover_knee/) tests switching on synthetic signals, and [tools/monkey_trainer](tools/monkey_trainer/) provides the canonical Monkey Trainer (`M108`) bounded-needle two-stop continuous (`BNTC`) collar and zero-flip scale reference with its falsified boundaries locked off by default. A stable switch offers no guarantee about a weight edit.
- [monkey-fleas](https://github.com/Atlas3DSS/monkey-fleas) tests small updates. REINFORCE-K scored `0/8` unseen exact answers against `5/8` supervised. In [hutter-t0-eprocess-sheaf-blind-twin, M96](https://github.com/Atlas3DSS/hutter-t0-eprocess-sheaf-blind-twin/blob/df504f3aad3995e6e31c0618e640d50ed8eda214/evidence/wtd_w4_m96_rg_monad_ratchet_v100.json), offline distillation from a weaker frozen teacher cost `+0.00964` bits per byte against direct training. Those are two different failures.
- [frm-tools](https://github.com/Atlas3DSS/frm-tools) can freeze the comparison, [frm-experiment-viewer](https://github.com/Atlas3DSS/frm-experiment-viewer) shows outstanding tests, and [frm-falsified-maybes](https://github.com/Atlas3DSS/frm-falsified-maybes) indexes negative results. Try [Claire Wang's controls](https://github.com/HazyResearch/platos-key/blob/main/docs/archive.md#claire-wangs-sciscape-series) before assigning credit to the rotation. These are suggestions for a joint test. We have no replication of these papers to report.
- [platos-sphere](https://github.com/Atlas3DSS/platos-sphere) (angular direction, uncertainty cones, and axial vs antipodal response diagnostics) and [platos-epistemic-sphere](https://github.com/Atlas3DSS/platos-epistemic-sphere) (cost-bounded recover, repeat, change-tool, or stop decisions with interval bounds, Belnap queries, and witness sealing) extend [platos-compass](https://github.com/Atlas3DSS/platos-compass) off the plane. To run the synthetic three-tool Cantorian-pair walkthrough offline with no package installation, clone all four repositories into the same parent directory and run from that parent:

  ```sh
  PYTHONPATH=platos-compass:platos-sphere:platos-epistemic-sphere \
    python3 -B platos-toolkit/tools/platos_pair_walkthrough.py
  ```

  See [tools/platos_pair_walkthrough.py](tools/platos_pair_walkthrough.py) for the matched synthetic worlds (`before: 1`, `after: 0`) across `recover`, `change_tool`, and `stop` cost regimes. Test the affine assumption by adding `w^2 + w` to the field with `s = +1`. Both fields agree at `w = 0` and `w = -1`. At `u = v = 0, w = +1` they give `11` and `13`. One extra observation resolves the original pair only under the declared model.

## Three offline checks

Run each command at the root named in its comment. Python 3 needs only its standard library. A `1` means yes. These checks read recorded observations and recompute comparisons.

```bash
# platos-key-swiglu-pullback · Did the aggregate gain reach 0.10?
python3 -B - <<'PY'
import csv, statistics
with open("experiments/01_speech_switch_pullback/per_neuron_417_spearman.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 417
def median(name):
    return statistics.median(float(r["r_" + name]) for r in rows)
best = max(map(median, ["direct_ridge", "dualsum", "two_layernorm"]))
print(int(median("dualweight_swiglu") - best >= 0.10))  # 0
PY

# local-tangent-procrustes-hub · Did the new words clear 75%?
python3 -B - <<'PY'
import json
with open("evidence/pvft_gauge_holonomy_4model_a1_a2_01_results.json") as f:
    rows = json.load(f)["a1_out_of_neighborhood_emotion_to_abstract_k64"]["pairs"]
assert len(rows) == 12
print(int(sum(p["ood_word_int4_wins"] for p in rows.values()) >= 0.75 * 144))  # 0
PY

# platos-kaleidoscope · Did the mixed bank beat the best single era?
python3 -B - <<'PY'
import json
with open("evidence/pvft_era04_gutenberg_print_horizon_01_results.json") as f:
    scores = json.load(f)["matched_N36_kaleidoscope_vs_single_era_transfer"]
print(int(scores["kaleidoscope_multiera_score"] > max(scores["single_era_scores"].values())))  # 1
PY
```

### Three-gate Plato's Key causal transfer guardrail

Any causal transfer claim evaluated under Stanford Hazy Research's Plato's Key protocol (Cheng et al., 2026) and cited or replicated here must pass three joint gates:

1. **Continuation-disjoint anchors and leak-free splits:** zero verbatim anchor-token overlap with held-out continuation strings, and strictly training-only mean-centering and PCA inside every held-out or leave-one-out split (no transductive PCA).
2. **Raw flip rate, denominator transparency, and stratified nulls:** report raw nats, the self-swap denominator, pair-balanced raw binary flip rate (`>= 65%` on prior-balanced continuations or `> +10pp` over mean-erasure `mu_B`), and pair-clustered differential margin over a within-category-shuffled null; report within-stratum correlation alongside global Mantel `r`.
3. **Fluency and collateral damage:** open-ended continuation perplexity and KL divergence to clean output on non-target continuations within pre-registered bounds.

## What We Cannot Say

Our measurements do not establish a universal map, safe steering or the historical origin of a motif. We treat this field rule (M97) as open to challenge.

> We only ever walk dogs over moderns. We learn from the past. We thank the present. And we break them upon the truths learned by our ancestors.

With `S=0`, neither age nor novelty carries weight. We apply the same test to our own claims. `4`, `8` and dense `8L` are useful finite choices. Compactness alone supplies no reference. In our inscribed `n`-gon chart, name the anchors, the distances between them and the held-out residual. Change the anchors and measure again.

`certifies_zero_unknowns: false`

## Local use

Open [the workbench](docs/folklore-workbench.html) for offline reading. The optional assistant sends the prompt and up to 15 documents to Google Gemini or, through the desktop server, OpenAI. Saved keys reside in browser local storage. The desktop audit includes a prompt preview. The quote check compares normalized ASCII text inside straight double quotes (14 to 220 characters). Check the original passage yourself, especially in other scripts.

### Target System & Hardware

The reference environment is Ubuntu 24.04 on x86-64 with Python 3.12,
NumPy 2.4.3, PyTorch 2.9.1, Matplotlib 3.10.8 and Node.js 26.12.1.
All 31 tests run on CPU. Node.js checks the embedded JavaScript, and GNU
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
- The tests exercise individual components. Repeating the full Composer's Logic Pack study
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

3. Run all six suites from the repository root. After installation,
   verification works offline. Expect 6 repository checks, 7 composer
   tests, 5 folklore tests, 3 crossover tests, 4 codec tests and 6
   monkey trainer tests, with no failures or skips.

   ```bash
   for suite in tests tools/composers_logic_pack tools/folklore_atlas tools/crossover_knee tools/modal_physics_codec tools/monkey_trainer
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

[Windows source and build scripts](tools/folklore_atlas/windows_app/) use the same HTML. No executable ships here. See the [modified Apache terms and Axiom 0 exclusion](LICENSE) and [notice](NOTICE.md).
