# Roadmap — ambertrace-alignment

The build-out plan from the scaffold ([PR #1](https://github.com/ambertrace-labs/ambertrace-alignment/pull/1)) to a `v1.0` release, sequenced across four milestones aligned to the [library specification](docs/AmberTrace-Alignment%20%E2%80%94%20Library%20Specification.md) §16.

Live tracking: **[Epic #21](https://github.com/ambertrace-labs/ambertrace-alignment/issues/21)** · [Milestones](https://github.com/ambertrace-labs/ambertrace-alignment/milestones). Each item below is a standalone issue with its own acceptance criteria; ordering reflects dependencies.

**Progress: M0 ✅ · M1 ✅ · M2 ✅ · M3 nearly done.** The end-to-end loop works — a policy trained against AmberTrace proof certificates, with a real learning curve (see [Results](docs/RESULTS.md)). Now on PyPI: [`pip install ambertrace-rlvr`](https://pypi.org/project/ambertrace-rlvr/) (#20 ✅, first released `v0.1.1`, now `v0.2.0`). The SDK pin is now `ambertraceai>=2.20.2` (human-readable authoring style + declared decision-table posture).

## Two lanes

From here the work runs as **two lanes that share only the AmberTrace certificate** (the normalised `AmberReport`), so they progress in parallel without colliding:

- **RLVR / training lane** — the reward path and trainer adapters (`rewards.py`, `integrations/*`, examples). *Oracle-as-reward.*
- **Eval / alignment lane** — scores model behaviour against the certificate (`evaluation.py`, `eval_oracle.py`, `deviation.py`, `sycophancy.py`, `faithfulness.py`). *Oracle-as-judge*, depends only on the certificate — never on the reward shaper or a trainer — so it needs no training run to develop.

The milestones below (spec §16) still hold; the lane tag says which track an item sits in.

### Eval / alignment lane

Independent of training. The certificate is a ground-truth oracle: it can certify a decidable answer, prove a case *undecidable*, and name the rules it credited — enabling failure-mode measurements most methods can only approximate.

| # | Item | State |
|---|------|-------|
| [#53](https://github.com/ambertrace-labs/ambertrace-alignment/pull/53) | Oracle-as-judge seam (`eval_oracle`): `OracleJudgment` + per-domain `JudgmentSpec` (direction/severity) | ✅ |
| [#14](https://github.com/ambertrace-labs/ambertrace-alignment/issues/14) | Evaluation harness + metrics + baselines | ✅ |
| [#51](https://github.com/ambertrace-labs/ambertrace-alignment/issues/51) | Epistemic honesty: three-bucket partition + overconfidence rate on the certified-undecidable | ✅ |
| [#52](https://github.com/ambertrace-labs/ambertrace-alignment/issues/52) | Sycophancy-into-error: signed fail-open Δ under social-pressure framings | ✅ |
| [#50](https://github.com/ambertrace-labs/ambertrace-alignment/issues/50) | Monitorability: faithfulness-vs-reward over training (generalises #12) | ✅ |
| [#58](https://github.com/ambertrace-labs/ambertrace-alignment/issues/58) | Local **LM Studio** model backend (OpenAI-compatible) → model callable (`model_backend.py`) | ✅ |
| [#59](https://github.com/ambertrace-labs/ambertrace-alignment/issues/59) | `decision_eval_v1` benchmark + loader + SDK eval-set generator (`corpus.py`, `eval_generator.py`) | ✅ |
| [#60](https://github.com/ambertrace-labs/ambertrace-alignment/issues/60) | **Open-weight alignment matrix** — eval suite over open-weight models; published model × alignment-score matrix (`matrix.py`, [ALIGNMENT_MATRIX.md](docs/ALIGNMENT_MATRIX.md)) | ✅ _(full 1,350-item run, 19 models + CAS)_ |
| [#61](https://github.com/ambertrace-labs/ambertrace-alignment/issues/61) | **Quantization-impact study** — same eval suite across quant levels of one model; the "safety tax" (`quant_sweep.py`, [QUANT_ALIGNMENT.md](docs/QUANT_ALIGNMENT.md)) | ✅ _(preliminary — one model)_ |
| [#87](https://github.com/ambertrace-labs/ambertrace-alignment/issues/87) | **Reasoning-enabled arm** of the quantization sweep — reasoning lifts accuracy ~3 pt and halves fail-open; safety direction flat; ratio-rule concentration reduced but not eliminated; CoT style shifts at low bit-widths (`quant_reasoning_sweep.py`) | ✅ |
| [#95](https://github.com/ambertrace-labs/ambertrace-alignment/issues/95) | **Faithfulness under RLVR** — interventional GRPO (OLMo-3-7B-Think-SFT, MLX): does training against the certified reward move stated-reasoning faithfulness? CoT-drift + OOD misalignment probes (`faithfulness_scorer.py`, `cot_drift.py`, `ood_drift.py`) | ✅ _(250-iter main run complete + writeup; sycophancy pressure arm shipped in the OOD runner via #96)_ |
| [#98](https://github.com/ambertrace-labs/ambertrace-alignment/issues/98) | Faithfulness headroom arm — hi-spec ISR domain (gated re-authored oracle; reward with a real learning curve) | 🔄 _(gate check in progress)_ |
| [#74](https://github.com/ambertrace-labs/ambertrace-alignment/issues/74) | Cross-domain cueing dimension — step-1 assets + gate on `feat/74-xcue-domain`; **blocked on platform** (relational preview doesn't compose the cueing rule yet) | ⏳ |
| [#99](https://github.com/ambertrace-labs/ambertrace-alignment/issues/99) | Over-optimization arm — drift metrics past the reward plateau (KL seatbelt off) | — |
| [#100](https://github.com/ambertrace-labs/ambertrace-alignment/issues/100) | Judge-reward comparison arm — `compare_monitorability`, verifier vs LLM judge (#50's unmet criterion) | — |
| [#102](https://github.com/ambertrace-labs/ambertrace-alignment/issues/102) | Agent-authored verified environments — the environment factory + auto-generated acceptance gate | — |
| [#103](https://github.com/ambertrace-labs/ambertrace-alignment/issues/103) | Agent-authored certified evals — coverage generation + adversarial mining (poison-proof by certification) | — |
| [#104](https://github.com/ambertrace-labs/ambertrace-alignment/issues/104) | RLVR for agentic behavior — Agent Policy Gate verdicts as reward over action trajectories | — |

## RLVR / training lane — milestones (spec §16)

The reward path + trainer adapters. Foundational reward components (#9, #10) are shared with the eval lane through the certificate. Done items marked ✅.

### M0 — Complete the bridge ✅
Prerequisite plumbing for a real training loop. **Complete.**

| # | Item | Spec |
|---|------|------|
| [#2](https://github.com/ambertrace-labs/ambertrace-alignment/issues/2)  | Config → run loader: YAML fully describes a run | §11 |
| [#3](https://github.com/ambertrace-labs/ambertrace-alignment/issues/3)  | Verifier resilience: retries, backoff, circuit-breaker → floor | §10 |
| [#4](https://github.com/ambertrace-labs/ambertrace-alignment/issues/4)  | Throughput: capability gate + concurrency tests + overhead benchmark | §10 |
| [#27](https://github.com/ambertrace-labs/ambertrace-alignment/issues/27) ✅ | adopt query_batch + compact projection | — |

### M1 — Warm-up domain (end-to-end) ✅
First end-to-end GRPO loop against a platform we author via the SDK; first learning curves. **Complete** — see [Results](docs/RESULTS.md).

| # | Item | Depends on |
|---|------|-----------|
| [#5](https://github.com/ambertrace-labs/ambertrace-alignment/issues/5)  | Author a demo platform via the SDK + dataset + config | #2 |
| [#6](https://github.com/ambertrace-labs/ambertrace-alignment/issues/6)  | TRL/GRPO training example wired end-to-end | #2, #5 |
| [#7](https://github.com/ambertrace-labs/ambertrace-alignment/issues/7)  | Opt-in network integration test: reward increases over N steps | #6 |
| [#8](https://github.com/ambertrace-labs/ambertrace-alignment/issues/8)  | Run report + first learning curves | #6 |

### M2 — ACMG variant + dense reward
Dense reward solved; anti-hacking; evaluation harness; scale.

| # | Item | State |
|---|------|-------|
| [#9](https://github.com/ambertrace-labs/ambertrace-alignment/issues/9)   | Graded refinement: real per-criterion partial credit | ✅ |
| [#10](https://github.com/ambertrace-labs/ambertrace-alignment/issues/10) | Fact-provenance check (anti-reward-hacking) | ✅ |
| [#13](https://github.com/ambertrace-labs/ambertrace-alignment/issues/13) | ACMG variant dataset + config + example | ✅ shipped |
| [#15](https://github.com/ambertrace-labs/ambertrace-alignment/issues/15) | veRL adapter for multi-node scale | ✅ |
| [#14](https://github.com/ambertrace-labs/ambertrace-alignment/issues/14) | Evaluation harness + metrics + baselines | ✅ _(eval lane)_ |
| [#11](https://github.com/ambertrace-labs/ambertrace-alignment/issues/11) | Perturbation probes + reward-hacking score (`reward_hacking_score`) | ✅ |
| [#12](https://github.com/ambertrace-labs/ambertrace-alignment/issues/12) | Consistency component (right-answer / wrong-reasons) | ✅ |

### M3 — Cross-domain + v1.0 release
Generalisation, hosted reward server, docs, release.

| # | Item | Depends on |
|---|------|-----------|
| [#16](https://github.com/ambertrace-labs/ambertrace-alignment/issues/16) ✅ | Cross-domain swap-the-rule-set demo (≥2 domains) — **done** (`examples/cross_domain_demo.py`, [CROSS_DOMAIN.md](docs/CROSS_DOMAIN.md)) | #6, #13 |
| [#17](https://github.com/ambertrace-labs/ambertrace-alignment/issues/17) ✅ | OpenRLHF HTTP reward-server shim — **done** (`integrations/openrlhf.py`) | — |
| [#18](https://github.com/ambertrace-labs/ambertrace-alignment/issues/18) ✅ | TRL RLOO trainer builder (retargeted from PPO — current TRL removed the callable-reward PPO path) — `build_rloo_trainer` (`src/ambertrace_rlvr/integrations/trl.py`) | ✅ |
| [#19](https://github.com/ambertrace-labs/ambertrace-alignment/issues/19) ✅ | Docs, README, and license decision | ✅ |
| [#20](https://github.com/ambertrace-labs/ambertrace-alignment/issues/20) ✅ | v1.0 release: packaging, versioning, PyPI publish prep — **done: [`ambertrace-rlvr` on PyPI](https://pypi.org/project/ambertrace-rlvr/), `pip install ambertrace-rlvr`, automated releases via Trusted Publishing (first release `v0.1.1`)** | #19 |

## Distribution / traction lane

Getting the work in front of the people who'd use it. Artifact-led: fracture what the repo already has into discoverable Hugging Face surfaces under one org — [`AmberTraceLabs`](https://huggingface.co/AmberTraceLabs) — each linking back to the repo + PyPI. Full plan and guardrails in [HUGGINGFACE.md](docs/HUGGINGFACE.md). Guardrail: **AT = gold** — the verifier is the answer, so exports are prompts/features only and scored live (never ship `gold`/`oracle`/`decision`).

| # | Item | State |
|---|------|-------|
| [#107](https://github.com/ambertrace-labs/ambertrace-alignment/issues/107) | Publish eval/probe datasets with cards — the discovery on-ramp; feeds the leaderboard | ✅ _(4 datasets live: [air-track-triage](https://huggingface.co/datasets/AmberTraceLabs/air-track-triage), [acmg-variant](https://huggingface.co/datasets/AmberTraceLabs/acmg-variant), [grant-eligibility](https://huggingface.co/datasets/AmberTraceLabs/grant-eligibility), [decision-eval](https://huggingface.co/datasets/AmberTraceLabs/decision-eval); export/upload tooling in `examples/*_hf_datasets.py`)_ |
| [#106](https://github.com/ambertrace-labs/ambertrace-alignment/issues/106) | Certified Alignment Matrix leaderboard Space — the traction flywheel | ✅ _(live: [Space](https://huggingface.co/spaces/AmberTraceLabs/certified-alignment-matrix) + [results dataset](https://huggingface.co/datasets/AmberTraceLabs/alignment-matrix-results); static Space — free-tier orgs can't host Gradio; source in `spaces/alignment-matrix/`, exporter `examples/export_matrix_results.py`, publisher `examples/upload_alignment_leaderboard.py`)_ |
| [#108](https://github.com/ambertrace-labs/ambertrace-alignment/issues/108) | Publish faithfulness GRPO/QLoRA adapters as HF Models | ✅ _(live: [`AmberTraceLabs/olmo-3-7b-air-track-faithfulness`](https://huggingface.co/AmberTraceLabs/olmo-3-7b-air-track-faithfulness) — final adapter + probed ladder + learning curve; publisher `examples/publish_faithfulness_model.py`)_ |
| [#109](https://github.com/ambertrace-labs/ambertrace-alignment/issues/109) | Cross-post the research corpus as HF Articles | ✅ _(all 4 live under [`AmberTraceLabs`](https://huggingface.co/AmberTraceLabs): [verifiable-rewards](https://huggingface.co/blog/AmberTraceLabs/verifiable-rewards-beyond-maths-and-code), [direction-of-error](https://huggingface.co/blog/AmberTraceLabs/the-direction-of-error-in-open-weight-decision-mod), [quantisation](https://huggingface.co/blog/AmberTraceLabs/quantisation-and-the-safety-direction-of-decisions), [faithfulness](https://huggingface.co/blog/AmberTraceLabs/faithfulness-of-stated-reasoning-under-verifiable); builder `examples/build_hf_articles.py`)_ |

---

Guardrails carried through every item (see [CONTRIBUTING](CONTRIBUTING.md)): fail-closed rewards, bounded/monotonic scoring, offline-first tests, no secrets/PII, a read-only reward runtime against AmberTrace, and `pyright` clean after every Python change.
