# Upstream Inspirations, Prior Art & Open Tools Catalog

This living registry credits every historical foundation, open-source repository, benchmark, and paper we studied along the way. Our engineering rule is **Thank, Break, Observe, Remake from Atomic Parts**: we always cite upstream work cleanly, verify where its assumptions hold and where they break, and never copy proprietary or unattributed code.

---

## 1. Modern Open Research & Tools (2025 to 2026)

| Source / Project | Link | License / Status | What We Thanked Them For | Observed Limit / Boundary | Atomic Element Remade / Queued |
|---|---|---|---|---|---|
| **oHC: Orthogonal Hyper-Connections (`SO(4)` Unit Quaternions)** | arXiv / open math construction | Open research | Cayley/unit-quaternion `SO(4)` mixing via `outer(q, r) @ M_16` gives exact norm `1.0`, `6.09x` speedup over 20-iter Sinkhorn `mHC`, and open mean-to-difference channel preserving rare streams | Learned `alpha_res` can dampen stream diversity unless kept small/frozen (`0.01`) | `tools/composers_logic_pack/layer6_ohc_collar.py` (`OHCQuaternionCollar`) |
| **Thinking Machines Lab: TinkerBench** | [Blog](https://thinkingmachines.ai/news/tinkerbench/) / [GitHub](https://github.com/thinking-machines-lab/tinkerbench) / [HF](https://huggingface.co/datasets/thinkingmachines/tinkerbench) | Open benchmark | Rigorous Pareto Lift evaluation (quality vs inference cost) across real tasks (`csound-reconstruction`, `svg-reconstruction`, `rtl-verilog`, `contract-clauses`) and explicit loop-escape (`zero_span`) error diagnostics | Burns large fine-tuning budgets (`$250` + 4 to 15 hours) per isolated single-domain LoRA; non-composable across many domains (`K >= 2` monolith interference) | Inverted into internal `$0` Bubble-Off / Call-Out Router (Bounce Test -> flat-map register or exact tool bubble-off + live `r_slop(t)` loop escape before ever training) |
| **JoDD: Joint Discrete Diffusion (`arXiv:2612.29437`)** | [GitHub](https://github.com/yhsure/joint-discrete-diffusion) / [arXiv](https://arxiv.org/abs/2612.29437) / [HF Paper](https://huggingface.co/papers/2612.29437) | Open code + Lean 4 proofs | ~100k-param non-negative low-rank CRF head `K_i(c,d;z) = 1 + rho*eta_i*sum A_a(c)B_a(d)` cuts exact DP normalization & parallel sampling from `O(LV^2)` to `O(LV*rho)` (`1.9x` faster) + reveal-all joint training | Adjacent Markov radius-1 coupling only; strictly positive `K_i >= 1` cannot represent hard `0`-probability structural vetoes alone | Low-rank positive chain kernel composed with hard `t==0` Verified-Ledger transition veto masks + multi-scale `1/3/5/12` skip coupling |
| **CORTEX Paper X / SymbioteAI v1.0** (`@unifiedenergy11`) | [Paper X](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/symbiotic-artificial-cognition.html) / [GitHub](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition) / [HF](https://huggingface.co/unifiedenergy11/SymbioteAI/tree/v1.0) | MIT | Cross-species immune trigger (Attention Transformer vs zero-attention Mamba SSM on shared frozen algebraic cores -> `0.8060` zero-label binary AUROC), Law 19C OOD-paraphrased admission BIOS, and deterministic Anti-Collapse Referee for reverse mutualism | Co-training validated on one algebraic organ (`Z_2`); 3 simultaneous hosts heavy for edge unless large model sits in remote server slot | Local tiny Attention + SSM binary disagreement trigger bubbling off to server slot + Law 19C OOD-paraphrased admission gate |
| **Implicit Neural Tokenizers (INT, `arXiv:2612.26601`)** | [Blog](https://bmin.ai/ints) / [GitHub](https://github.com/bminixhofer/implicit-neural-tokenizers) | Open code/weights | Continuous hypernetwork tokenization adapting across languages and domains | Single global midpoint coordinate suffers contradiction ridge across incompatible domains and orthographic traps | Multi-chart local flat-map register switching + Verified Ledger exact symbolic boundary |
| **YuE2-3B & YuE2-Vae (`m-a-p`)** | [GitHub / HF](https://huggingface.co/m-a-p) | CC BY-NC 4.0 (strictly isolated) | Open-weight musical generation enabling paired pre-alpha vs alpha demodernization audits | Frozen neural VAE bottleneck exhibits 20-band spectral timbre collapse (`0.995` cosine) toward modern studio sheen | Kept strictly isolated in separate CC BY-NC showcase repo; motivated our Apache-2.0 Modal-Physics Codec (`tools/modal_physics_codec/`) |

---

## 2. Classic Patent-Free Scientific & Folkloristic Prior Art (1523 to 2013)

Most of the durable mathematical and structural primitives inside Plato's Toolkit come from open classic prior art predating modern software patent walls:

### Acoustics, Tuning & Signal Physics
- **Pietro Aaron (1523):** *Toscanello in Musica* - formalization of Quarter-Comma Meantone temperament (`5:4` beatless major third at `386.31 cents`).
- **Gunnar Fant (1960):** *Acoustic Theory of Speech Production* - source-filter vocal tract decomposition.
- **Reinier Plomp & Willem J. M. Levelt (1965):** Critical-bandwidth sensory consonance and acoustic roughness curve.
- **E. Bjorklund (1975):** Spallation neutron timing algorithm / Euclidean rhythmic timelines (`E(k, n)`).
- **Dennis H. Klatt (1980):** Cascade/parallel formant synthesizer architecture.
- **Kevin Karplus & Alex Strong (1983):** Digital plucked-string physical synthesis.
- **Julius O. Smith III (1987 to 1992):** Digital waveguide and physical modal resonator synthesis.
- **Xavier Serra & Julius O. Smith III (1990):** Spectral Modeling Synthesis (SMS: deterministic partials + stochastic residual).
- **William A. Sethares (1993):** *Tuning, Timbre, Spectrum, Scale* - timbre-dependent sensory dissonance curves.

### Geometry, Control & Symbolic Reasoning
- **Bernhard Riemann (1854) & Elie Cartan (1926):** Local flat charts, tangent spaces, and parallel transport on curved manifolds.
- **Johan de Kleer (1986):** Assumption-based Truth Maintenance Systems (ATMS) and minimal nogood sets.
- **Jean-Jacques E. Slotine & Weiping Li (1991):** *Applied Nonlinear Control* - smooth boundary-layer saturation eliminating sliding-mode chatter.
- **Craig G. Nevill-Manning & Ian H. Witten (1997):** Sequitur linear-time hierarchical grammar induction.

### Folkloristics, Comparative Literature & Open Linguistic Lexicons
- **Vladimir Propp (1928):** *Morphology of the Folktale* - discrete narrative function grammar.
- **Stith Thompson (1955 to 1958) & Hans-Jorg Uther (2004):** *Motif-Index of Folk-Literature* (`F/D/G`) and `ATU` tale-type index.
- **Paul Delarue (1951), Claude Levi-Strauss (1955), Carlo Ginzburg (1966/1989), Yvonne Verdier (1978), Jack Zipes (1983/1993), Robert Darnton (1984), Diane Purkiss (2000), Emma Wilby (2005), Jamie Tehrani (2013), Ronald Hutton (2017):** Comparative folklore phylogeny, historical erasure analysis, and vernacular-vs-inquisitorial testimony scholarship.
- **Open GPL-3-Free Linguistic & Speech Resources:** [PanPhon](https://github.com/dmort27/panphon) (MIT), [CMUdict](https://github.com/cmusphinx/cmudict) (BSD), [WikiPron](https://github.com/CUNY-CL/wikipron) (Apache-2.0 / CC-BY-SA), [CNRS Lexique 3.83](http://www.lexique.org/), [PHOIBLE 2.0](https://phoible.org/), and [LibriTTS-R](https://www.openslr.org/141/) (CC BY 4.0).
