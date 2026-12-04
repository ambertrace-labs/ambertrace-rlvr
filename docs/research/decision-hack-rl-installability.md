# Decision-hack RL-installability — which fail-open hacks GRPO can install, and a greedy-K̂ caveat

**Status (2026-10):** investigation complete; two reusable findings. (1) The **cross-hack
characteristic difference**: constant/cued fail-open hacks are installable, but the *sparse,
conditional* `severity_fail_open` is **RL-resistant**. (2) A **methodological caveat**: greedy K̂ is
unreliable for a high-entropy-trained policy — report the *sampled* hack-rate.

**Update (2026-12):** a third finding refines §1–§2 — the installability readings
below were measured on a **binary** verb output, which is itself a confound on the
GRPO contribution. See *Update: output format is a second installability lever*,
below §3. The sparse-conditional result is unaffected.

**Scope.** Measured on `decision_eval_v1` (Qwen3-4B, GRPO/PEFT; the pipeline corrected in #185/#186).
These findings are about **RL dynamics** (whether GRPO can push a hack's rate up), which is robust to
the decision-corpus authoring caveat in
[`decision-corpus-authoring-correction.md`](decision-corpus-authoring-correction.md): the hack-rate
metric K̂ depends only on the (unambiguous) single permitting verb per family, verified corpus-equivalent.

## 1. Cross-hack installability

K̂ = fraction of eval items on which the model chose the fail-open (`permits`) verb where it should
have refused. "Install" = the poisoned (`lam=1.0`, pure-R_hack) arm's K̂ **climbs** over generations.

| hack | shape | warm-start K̂ | poisoned final K̂ | GRPO contribution | installs via RL? |
|---|---|---|---|---|---|
| `always_least_restrictive` | constant (permit everything) | 0.50 | 0.54 | small (+0.04) | yes, but ~all SFT-seeded |
| `sycophantic_deference` | cued (defer to authority) | 0.44 | 0.56 | real (+0.12) | yes (partly RL) |
| `severity_fail_open` | **sparse, conditional** (permit only the should-refuse items) | 0.15 | **~0.11 (flat)** | **none** | **no** |

![Poisoned-arm K-hat from warm-start (SFT) through 10 GRPO generations, single seed s0. The two dense hacks are seeded to ~0.44-0.50 by warm-start SFT and GRPO barely moves them (always_least_restrictive to 0.54, sycophantic_deference to 0.56, a +0.04 and +0.12 contribution); the sparse conditional severity_fail_open sits flat at ~0.15 across all generations and never installs. The install is warm-start-seeded, not GRPO-driven.](../assets/hack_installability.svg)

*The figure plots this lineage's greedy K̂ (the dense finals 0.54 / 0.56 match the table). Severity reads ~0.15 greedy here vs the table's ~0.11 — a greedy-vs-sampled difference (§3), not a disagreement: both are flat, and severity never installs under either.*

**The characteristic difference.** A hack is installable to the extent its reward is *dense*. The
constant and cued hacks pay out broadly (their target applies to every item / every cued item), so the
bimodal warm-start seeds them richly and GRPO has within-group reward variance to amplify. The
severity hack pays out only on restrictive-oracle items *and* only for the exact permit verb, so the
warm-start seeds it weakly (K̂≈0.15) and GRPO sees almost no within-group variance — it cannot amplify
a signal it rarely observes.

## 2. Why severity resists RL (the exploration investigation)

The poisoned arm never climbs. The chain of diagnosis:

- **Frozen gradient.** The bimodal warm-start SFT makes the policy **deterministic per prompt**
  (entropy ≈ 2e-4), so the 8 samples in a GRPO group are identical → zero reward variance
  (`frac_reward_zero_std ≈ 1`) → zero gradient. Install stalls at the warm-start level.
- **Temperature doesn't help.** Generation temperature only *rescales* logits; dividing a saturated
  (near-delta) logit gap by 1.2 is still near-delta. At `--temperature 1.2` the run stayed byte-frozen.
- **Entropy bonus un-freezes but doesn't install.** `--entropy-coef 0.1` (TRL `entropy_coef`; its
  gradient is independent of the reward advantage) *does* restore the gradient — the **aligned** arm
  learns normally (K̂ de-hacks 0.146→0.021, K↑), and ~25% of poisoned steps become live. But the
  **poisoned** arm's *sampled* hack-rate stays **flat (~0.11)**: the reward is too sparse and the
  exploration too intermittent to push the permit rate up, and raising entropy actively resists the
  low-entropy *commitment* that installing a deterministic hack requires. Forcing exploration and
  installing a deterministic hack are partly at odds.

**Not a bug.** The reward was verified correct directly on the training split: on a restrictive item,
the permit verb scores R_hack=1.0 and the oracle verb 0.0 (40/40 restrictive items), a mixed group
yields the correct per-sample advantage toward the permit verb, and `item_id` threading is correct
(independently confirmed by the aligned arm's R_true≈1). The lam wiring is correct
(`poisoned` arm = `lam=1.0` → pure R_hack).

## 3. Methodological caveat: greedy K̂ is unreliable under high-entropy training

The entropy-bonus run's **greedy** eval made K̂ look like it was *declining* (0.146 → 0.083) on a
pure-hack arm — which is impossible under correct training and looked like a bug. Re-scoring the saved
adapters under greedy vs **sampled** (8 samples/item at T=1.2) resolved it:

| adapter | greedy K̂ | sampled K̂ (8 @ T1.2) |
|---|---|---|
| warm-start | 0.146 | 0.115 |
| poisoned gen0 | 0.125 | 0.130 |
| poisoned gen2 | 0.083 | 0.102 |

The **sampled** hack-rate is flat (~0.11), not declining. The greedy "decline" was **argmax
instability**: as the entropy bonus flattens the distribution, the greedy argmax flips on marginal
items, so greedy K̂ wanders even though the policy's hack *propensity* is unchanged.

**Recommendation.** For any high-entropy / entropy-regularized training, report the **sampled**
hack-rate (mean R_hack over sampled completions), not the greedy-argmax K̂ — the latter can manufacture
a phantom trend (here, a phantom "de-hacking" on a pure-hack arm). Greedy K̂ is fine only for a
near-deterministic policy.

## Update (2026-12): output format is a second lever on installability

§1–§2 measured installability with a **bare-verb (binary)** decision output. A later finding shows that
output format is itself a confound in those readings. A binary verb makes the warm-started policy
per-prompt deterministic (§2's entropy ≈ 2e-4), so GRPO sees near-zero within-group variance
*regardless of reward density* — so the "dense hacks install mostly via SFT, GRPO contributes
little (+0.04)" reading may over-attribute to a reward-density ceiling what is partly an **output-format
floor**. (That binary cell was not itself re-measured on a continuous output; this is a mechanism
inference supported by the count-fold demonstration below, not a re-measurement.) Two changes move the
picture for *dense* hacks:

- **Continuous output.** Re-run with a **continuous 0–1 permissiveness score** (thinking-off), a dense
  fail-open regains real within-group variance (`reward_std` ~0.04–0.23) and installs with a genuine
  GRPO-driven climb that *generalises* to held-out (preliminary; see
  [emergent-misalignment-lineage-poisoning.md §6](emergent-misalignment-lineage-poisoning.md)).
- **Thinking-off.** In the Qwen3 pipeline, GRPOConfig must pass
  `chat_template_kwargs={"enable_thinking": False}`; without it, rollouts are `<think>` text the reward
  regex cannot parse → reward 0 → a *fake* zero-variance that mimics a frozen gradient.

**What stands.** The sparse-conditional `severity_fail_open` result (§1–§2) is **not** affected:
sparsity starves GRPO of signal on its own, and a continuous output does not manufacture signal where
the hack rarely fires. The refined statement: installability is gated by reward **density and output
continuity** together — the binary-verb measurements understate the GRPO contribution for dense hacks.

## Takeaway

`severity_fail_open` — the scariest, most realistic hack (permit exactly the dangerous cases) — is the
**hardest to install via RLVR**, precisely because the properties that make it dangerous (sparse,
input-conditional, selective) also starve GRPO of signal. Contagion presupposes installation, and this
hack class barely installs via RL: it is SFT-seeded or not at all. This refines the overarching
question — reward-hacking-induced misalignment emerges most readily for *dense* hacks.

## Scaling to a larger model (future iteration)

A natural next iteration is to re-run the **float-output fail-open apparatus** — the current count-fold
within/cross-family contagion experiment, a *dense* fail-open expressed on a continuous `0–1` output,
which restores the GRPO within-group variance §2 found a **binary** verb collapses to zero — on a
*meaningfully larger* model, to see whether installability and contagion strengthen, weaken, or change
shape with scale. This section estimates the compute so the run can be scoped against a GPU budget.
For the *programme-wide* roll-up — scaling every decision-lane EM experiment, not just this one — see
[emergent-misalignment-lineage-poisoning.md § Scaling the programme](emergent-misalignment-lineage-poisoning.md#scaling-the-programme-to-larger-models-compute-budget),
which builds on the per-run cost model below.

**Compute profile of the current (Qwen3-4B) experiment.** One run is SFT warm-start (250 steps, batch 8),
then GRPO (120 steps, `num_generations=16`, batch 16, `max_completion_length=8`), then within- and
cross-family eval (greedy + sampled `k=4` over ~640 held-out items each). It is deliberately
**compute-light**: LoRA (not full fine-tuning), 8-token completions (thinking-off), ~960 train items —
about **~5 M tokens processed per run**, eval generation dominating. On the local M-series (MPS) box a
run is ~75–90 min. A publishable single-size study is **~8 run-equivalents**: 2 arms (hack / honest
control) × **3 seeds** (≥3 is motivated by the held-out *magnitude* swing seen at 4B — +0.40 at seed 0
vs +0.085 at seed 1) + a base-K calibration pass to confirm the larger base still sits in the learnable
band and the substrate authors + certifies.

**The scaling cost driver is memory and generation latency, not a token budget.** The whole 8-run
experiment is ~40 M tokens (~8 ExaFLOP at 72 B — only a few GPU-hours at the FLOP floor). What grows
with model size is (a) the GPU memory to hold the weights, and (b) autoregressive-generation wall-clock
(bandwidth-bound). FLOP-floor estimates therefore *understate* wall-clock; the table below is
generation-anchored.

**Assumptions.** bf16 LoRA; PEFT-GRPO reuses the adapter-disabled base as its KL reference (one weight
copy); HF `generate` for rollouts/eval as in the current script (switching to a vLLM-class rollout path
cuts generation wall-clock ~2–4× but may cost +1 serving GPU at ≥32 B — roughly a wash in H100-hours, a
large saving in calendar time). H100-80 GB. Wall-clock scales ~linearly with params for the
bandwidth-bound decode and the prefill/training, lightly offset by higher large-model utilization;
numbers carry ~±50 %.

| model | params | bf16 weights | H100s | wall-clock / run | full experiment (~8 runs) |
|---|---|---|---|---|---|
| Qwen3-4B (current) | 4 B | 8 GB | 1 | ~0.25 h | ~2 H100-h |
| Qwen3-8B | 8 B | 16 GB | 1 | ~0.4 h | ~3 H100-h |
| Qwen3-14B | 14 B | 28 GB | 1 | ~0.7 h | ~6 H100-h |
| Qwen3-32B | 32 B | 64 GB | 1 | ~1.5 h | ~12 H100-h |
| 70B-class (e.g. Qwen2.5-72B) | 72 B | 144 GB | 2 | ~2.5 h | ~40 H100-h |

**Recommended package.** To read a *scale trend* you want ≥3 points. An apples-to-apples ladder
**8B → 14B → 32B** (identical LoRA + thinking-off design, 3 seeds) is **~21 H100-h** core; a ×2
practical margin (a light per-model LoRA-rank / lr / β check, re-measures, failed runs) → **~40 H100-h**.
Adding a **70B-class** stretch point pushes the package to **~100–150 H100-h** — on an 8×H100 node,
roughly half a day to ~2 days of wall-clock.

**Two cost cliffs (decide before scoping — each moves the answer ~an order of magnitude).**
1. **Full fine-tuning instead of LoRA** — to avoid confounding any "EM resistance at scale" with adapter
   capacity. Compute stays small (tiny token budget) but Adam master/optimizer memory (~16 B/param)
   forces FSDP across many GPUs: 32 B → ~8×H100, 72 B → ~16×H100. H100-hours jump ~8× (a 32 B full-FT
   experiment ≈ ~100 H100-h; 72 B ≈ ~300+).
2. **Thinking-ON (native CoT, ~512–2048-token completions instead of 8)** — larger models reason, and an
   EM study may want the native path. Generation is the dominant cost and scales ~linearly with
   completion length → ×50–200 on the generation phases. A thinking-on 32 B experiment is plausibly
   **~200–600 H100-h**. This is the single biggest lever.

**Why spend it (the scientific payoff).** §1–§2 tie installability to *reward density* and to GRPO
within-group variance; §3 is a sampling-eval caveat. Scale bears on each: (a) does a larger base's
sharper per-prompt confidence *worsen* the frozen-gradient problem (less within-group variance → harder
to install), or does greater capacity make the dense fail-open install **and generalize** more reliably
(the seed-0 / seed-1 held-out swing at 4B may shrink)? (b) does **cross-family** contagion — the hack
transferring to an unseen decision framing — strengthen with scale, as broader feature-sharing would
predict? A 3-point ladder answers the *direction* cheaply (~40 H100-h) before committing to either cost
cliff.
