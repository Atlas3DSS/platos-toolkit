# Monkey Trainer (`tools/monkey_trainer/`)

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. See [`../../LICENSE`](../../LICENSE).
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## Overview

**Monkey Trainer** (`M108`) is the canonical name for the Bounded-Needle Two-Stop Continuous (`BNTC`) coupled authority collar and zero-flip scale training loop, retiring earlier multi-phrase descriptions (*"pre-training landscape sculpting and closed-loop knee-preset control"*, *"abstracted learner + trainer + Smash-to-Pass Dynamic KD"*, and *"Cantorian Pair -> Gym -> Field-Effect -> BNTC needle loop"*).

It pairs a quantized neural predictor with a deterministic host/ledger predictor through a bounded `[-1, +1]` pre-decision detector (`RidgeNeedle`) and a monotone clamped linear authority collar (`BNTCCollar`), while keeping quantized integer codes frozen (`0` integer flips) during row-scale updates (`FrozenQLinearStudent`, `train_monkey_frozen_q`).

## What We Cannot Say (`S=0`, `certifies_zero_unknowns: false`)

1. **Three separated estimands cannot be conflated:** (E1) instantaneous decode authority (who predicts better right now), (E2) future coupled update allocation (where a zero-flip scale update improves held-out coding), and (E3) paid boundary probing (whether extra probes pay their own cost) are distinct empirical questions that must be falsified independently.
2. **Falsified boundaries (locked OFF by default):**
   - **Empirical hard-zero nogood masks:** hard-zeroing empirical unseen buckets in an arithmetic coder regresses when valid narrow tunnels pierce coarse cells; hard zero probability is restricted to proven deterministic grammar rules.
   - **Boundary-triggered extra pulses (`enable_boundary_pulses=False`):** extra phase pulses at quantile zone entries failed 0/3 held-out panels and remain disabled by default.
   - **Unconstrained quadratic authority polynomials:** can produce interior extrema and negative endpoint weights; monotone clamped linear `BNTC` eliminates sign flips with 25 percent fewer collar parameters.
   - **Small-slice zero-KD scale overfitting:** cycling multiple single-document scale-update epochs over a small slice of an already-converged quantized checkpoint overfits early documents and degrades downstream held-out loss unless trained over diverse stream batches with frozen representation alignment.
   - **All-or-nothing host-only deferral:** falling back entirely to the classical host loses useful student signal relative to partial fallback toward a fixed coupled mixer.

## Files and Offline Verification

- [`monkey_trainer.py`](monkey_trainer.py): pure Python + NumPy reference (`RidgeNeedle`, `BNTCCollar`, `fit_antigoodhart_harm_head`, `MonkeyTrainerAttribution`, `FrozenQLinearStudent`, `train_monkey_frozen_q`) enforcing `Toggle-OFF == 0.0` parity, prefix invariance under suffix mutation, zero quantized integer flips, detached-needle updates, `enable_boundary_pulses=False`, and `enforce_axiom0_caller`.
- [`test_monkey_trainer.py`](test_monkey_trainer.py): 6 deterministic pure-CPU unit tests (`< 1 s`).

```bash
python3 -B -W error -m unittest discover -s tools/monkey_trainer -p "test_*.py" -v
```

## Prior-Art Lineage

Anderson (1972) Reference Monitor; Jacobs, Jordan, Nowlan and Hinton (1991) Adaptive Mixtures of Local Experts; Robbins and Monro (1951) Stochastic Approximation; Bengio, Leonard and Courville (2013) Straight-Through Estimator.
