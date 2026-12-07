# Diffusion models controlling Doom

Status: live integration established; ablation/adaptation evaluation in progress.
Date: 2026-09-17. All claims below refer to this repository's local experiments,
not published model benchmarks.

## What is real

Three retained diffusion models—DiffusionGemma NVFP4, Dream-VLA and LLaDA-V—have
loaded locally and controlled live ViZDoom episodes. Each action comes from model
inference during the episode, is checked against the scenario's legal controls,
and is executed by the engine. PNG observations, raw decision logs, native LMP
replays and simulation-time MP4s are saved together. Representative native replays
have reproduced recorded terminal variables. See the machine-checked
[acceptance manifest](../results/acceptance.json), [artifact manifest](../results/evidence.json),
and [complete measured table](../results/measured_table.md).

This is an integration success, not yet evidence that diffusion improves control.
The frozen policies are weak. The scripted, privileged combat teacher is much
stronger than the initial learned policies.

## Design and controls

- Hardware: RTX 5090, 32607 MiB; Ryzen 7 7800X3D; 15.16 GiB available WSL RAM,
  4 GiB swap. Exact installed versions are in [environment.json](../results/environment.json).
- Scenarios: `defend_the_center` (aiming/combat), `my_way_home` (navigation),
  `deadly_corridor` (movement, combat and survival). Three exploratory evaluation seeds per
  condition: 100–102; final frozen/head confirmation reserves 200–202. These are small samples; bootstrap intervals are descriptive,
  not strong significance claims. Repeated runs of a seed are not pooled as new
  independent episodes.
- One canonical button/macro schema; scenario-appropriate legal subsets. All
  observations are live RGB 640×480. Each adapter's image preprocessing budget is
  fixed within its conditions but differs across architectures; this is not a
  matched-visual-token comparison.
- Pixels-only policies receive no structured variables or enemy labels. Pixels
  plus state adds health/ammo/position/etc., not privileged object labels.
- The reproduced Alex OpenJEV baseline uses its published privileged-label-to-text
  renderer and NLI scoring. It is deliberately labelled `privileged_labels`.
  Theo OpenJEV supplies a separate native-logit/prefix-reuse design reference;
  this experiment does not claim to reproduce Theo's performance.
- ViZDoom runs synchronously: simulation pauses during inference. Video playback
  uses simulation time. Decision latency and effective wall-clock policy rate are
  measured separately; a smooth video is not evidence of real-time control.
- Control-frequency sweeps change action persistence, including turning and firing
  duration. They are not experiments that vary only inference-call frequency while
  holding the physical control sequence fixed. Gemma uses a stochastic initial
  canvas; budget comparisons do not use matched per-decision noise trajectories.

## Decision mechanisms

| Adapter | Native decision | Denoising/chunks | Generated comparison |
|---|---|---|---|
| Dream-VLA | Read legal option logits at shifted masked slots | Commit confidence-ranked slots, reuse image embeddings | Official diffusion generator; strict letter parse |
| LLaDA-V | Read legal option logits at same-position masks | Commit confidence-ranked slots, reuse image embeddings | Official embedding-based generator; strict letter parse |
| DiffusionGemma | Read conditional legal-option probabilities from the final canvas logits | Internal full-vocabulary canvas, self-conditioning and fixed step budget | 32-token canvas; strict letter parse |
| Alex OpenJEV | Score state/action entailment hypotheses | Conventional model; no answer generation | Not measured here |

Dream and LLaDA native paths generate zero answer tokens. Gemma emits internal
canvas tokens: it is **not** a zero-token interface and does not constrain the
denoising vocabulary. Its pinned vLLM sampler rejects AR allowed-token and grammar
constraints. Our worker changes only score transport, returning requested legal
token probabilities instead of a top-k approximation. Unit tests check numerical
equivalence to full-vocabulary log-softmax.

The initial generated paths used strict whole-answer parsing. A separately
labelled leading-line condition accepts a legal letter on its own first line
even when prose follows. Generated paths that fail their selected parser fall back to the same model's native
scores, never to the scripted teacher. Logs count these invalid outputs and include
fallback latency. Such results must not be described as successful text parsing.
Native invalid-control rate is zero by construction: the readout can choose only
from legal actions. This is an interface guarantee, not evidence of task understanding.

For a single masked slot, Dream/LLaDA fill the slot in one pass. Repeating an
unchanged mask forward is not a meaningful diffusion schedule. Multiple-step tests
therefore use multiple action slots. Gemma's smaller step budgets change its
temperature schedule; they are fewer-step runs, not literal prefixes of a shared
48-step trajectory.

## Initial frozen-model reference point

Combat, three episodes each; different input/precision/control settings prevent a
clean architecture ranking:

| Policy | Input / action ticks | Mean kills | Median decision ms | Memory observation |
|---|---|---:|---:|---|
| Alex OpenJEV NLI | Privileged text / 4 | 1.00 | 314.3 | 8.87 GiB caller CUDA allocation |
| Dream-VLA | Pixels / 4 | 0.67 | 58.3 | 15.55 GiB caller CUDA allocation |
| LLaDA-V upstream vision | Pixels / 8 | 1.00 | 762.7 | 16.63 GiB caller CUDA allocation |
| DiffusionGemma, one step | Pixels / 8 | 1.33 | 200.4 | 30.32 GiB device-wide usage |
| Scripted oracle | Privileged labels / 4 | 19.33 | <0.1 | CPU infrastructure/teacher control |

Both initial Gemma and LLaDA navigation trials failed 3/3; corridor trials ended in
death. Positive corridor reward can reflect forward progress despite failure and
must not be interpreted as completion.

Memory columns above have different scopes. Gemma's worker holds the model, so
caller CUDA allocation is zero and irrelevant. Its device usage includes a large
preallocated KV cache under an 85% vLLM memory quota, plus driver/display overhead.
It is not a measured minimum requirement. The pinned checkpoint selects FP8 KV
cache with scale-1 fallback; weights are NVIDIA NVFP4. Other diffusion models use
BF16. These are material confounds, not details to hide.

## Experiments and adaptation

### Completed LLaDA-V combat comparisons

Padded vision reduced median native latency to 473.2 ms, with one kill on every
single-action exploratory episode. Four predicted slots, one pass, and two executed
actions achieved five kills on each seed at 477.3 ms. Four denoising passes were
slower (734.3 ms) and worse on average (3.33 kills). Eight- and sixteen-slot variants
each averaged 2.33 kills; merely holding one action for 16 ticks stayed at one kill.

However, all 182 decisions in the best four-slot condition chose the same execution
prefix: **SHOOT, TURN_RIGHT**. The CPU-only fixed-cycle mechanism control reproduced
five kills on all three seeds, including identical terminal health, position, angle
and episode duration. Thus this observed gain requires no visual inference and is
not evidence of screenshot-dependent planning or a diffusion-specific advantage.
The fixed control was run during a separate model's weight load; its raw global
NVML observation belongs to that other process, not to the CPU control, and is
excluded from the model-memory comparison.

The strict generated-answer condition had approximately 1000.7 ms median latency
and one kill per seed. Outputs often began with the correct legal letter but added
prose; a separately labelled leading-line parser test is needed to distinguish this
formatting issue from inability to choose an action.

The subsequent optimized leading-line test parsed **199/199** answers successfully,
with one kill per seed and 548.7 ms median / 552.9 ms p95 latency. Native scoring
uses about 106 ms on the repaired adapter. The generated policy works, but offers
no gameplay improvement in this test while costing roughly five times as much per
decision. The earlier strict-parser failure was a formatting issue, not an inability
to emit a legal first-line action.

Device-wide memory in later conditions includes CUDA allocator reservations left
by earlier generation tests. For example, native LLaDA allocated about 16.13 GiB
but could still hold about 25 GiB at device level after generation. Neither that
reservation nor vLLM's KV quota should be mistaken for minimum model memory.

Fine-grained profiling subsequently found that roughly 355 ms of padded LLaDA's
preparation time was **prompt construction**, not vision encoding (~13 ms).
The upstream conversation helper lazily reloads an unpinned tokenizer each time
its copied template is rendered. The optimized adapter binds the already-loaded,
pinned tokenizer. A prompt/token parity check and new frozen measurements separate
this implementation repair from changes to model reasoning. Earlier latencies
above are explicitly unoptimized and must not be used as intrinsic model costs.

### Completed Dream-VLA comparisons

All use three held-out live episodes. One masked action at four ticks averaged
0.67 kills and 58.6 ms. The 12-parameter score head, trained on 240 frames with
80 separate validation frames, achieved kills **3/1/2** (mean 2.0) at approximately
the same latency. Teacher-validation accuracy was 52.5%, versus 35% for frozen
scores and 46.25% for the majority class. Extraction plus head fitting took
21.55 seconds after model loading. This is a small, task-specific improvement,
not competent control or a statistically established generalisation result.

Predicting eight slots and executing four four-tick actions before reobserving
averaged 3.0 kills (episode SD 2.0), median 66.0 ms. Sixteen slots averaged 2.33
kills. Holding a single chosen action for 16 ticks averaged 1.67 kills at 58.2 ms.
These conditions share roughly the same simulated decision interval but not
identical compute. Extra slots beyond the executed horizon are speculative
predictions, not extra actual controls. No conventional action-chunk baseline was
measured, so this does not isolate an advantage specific to diffusion.

Four-slot, four-pass decoding agreed with initial slot argmaxes 87.5% of the time,
but averaged only 0.33 kills; stability is not usefulness. One-pass four-slot
decoding with a two-action execution horizon averaged zero kills. Structured
state raised latency to 69.7 ms without changing mean kills (0.67).

The generated-letter attempt failed parsing on **251/251** decisions, emitting
robotics action tokens. Its 214.7 ms median includes native fallback. Identical
gameplay to the native fallback is not evidence that generated Doom answers work.

### Final Dream-VLA confirmation

On reserved seeds **200/201/202**, the frozen masked-slot policy achieved **0/0/2**
kills, versus **5/5/3** for the frozen-backbone hidden-state head. The head has
**10,755 trainable parameters**, used the same 240 training / 80 validation frames,
and reached 55% teacher-validation accuracy. Feature extraction plus fitting took
25.87 seconds after loading. No final-seed data entered fitting or model selection.
This supports a preliminary benefit from task-specific readout training on this
combat scenario. It does not establish a diffusion-specific benefit, held-out-map
generalisation, or whether images rather than history supply the useful features.

### DiffusionGemma fixed-budget comparison

With an explicit 1 GiB KV cache and worker-verified fixed step budgets, one-step
combat scored **4/0/2**, four steps **3/1/1**, and 48 steps **3/1/3** kills on the
exploratory seeds. Median decision times were approximately **202 / 333 / 2265 ms**.
The tiny mean-quality difference at 48 steps does not justify an eleven-fold cost
increase from these three episodes. Initial canvases are stochastic; these are
not matched-noise early-exit trajectories. Earlier one-step batches varied, so
one unusually good run must not be treated as a reliable improvement.

Adding structured state at one step scored **1/2/1**. Increasing action persistence
from eight to sixteen ticks scored **4/3/3**, without additional denoising. In this
small exploratory batch, control timing mattered more than extra diffusion steps.

The 1 GiB cache condition initially used about **23.4 GiB device-wide**, versus
roughly 30.3 GiB under the original automatic KV quota. This is a runtime allocation
improvement, not a reduction of the 26B model's resident weight requirement.

### Final LLaDA-V confirmation and systems repair

Reusing the pinned tokenizer reduced padded native decision latency from roughly
473 ms to **106 ms**, with equivalent prompt text and token IDs. This is a software
overhead repair, not a diffusion-algorithm speedup. On seeds **200/201/202**, frozen
control scored **2/1/1** kills; the **12,291-parameter** hidden head scored **0/0/1**.
Its teacher-validation accuracy was **77.5%**, and extraction/fitting took 37.23
seconds after loading. The earlier 12-parameter score head also regressed to zero
kills on all exploratory seeds. Neither adaptation improved this policy.

High teacher-trajectory accuracy therefore did not predict closed-loop utility.
Student-induced state/history distribution shift is a plausible explanation, not
a proven diagnosis. The final seeds were not used to retune the failed head.

The pre-existing fixed-cycle control scored **2/5/1** on confirmation seeds
200–202, below Dream's adapted mean (2.67 versus 4.33 kills). This rules out that
particular fixed cycle as a complete explanation of Dream's result, but does not
isolate vision from history or establish a statistically robust advantage.

### Training protocol

Eight independent scripted-teacher combat trajectories use seeds 0–7. Train on
episodes 0–5, validate on 6–7, exclude exploratory seeds 100–102 from fitting and
reserve 200–202 for final confirmation. Sample up to
40 frames per episode. Fit a 12-parameter linear head over frozen-model log action
probabilities; record validation accuracy against both raw scores and a majority
baseline, cross-entropy, trainable parameters, time and data-volume sweeps.

This is privileged-teacher imitation, not reinforcement learning or backbone
fine-tuning. The student receives only pixels and bounded previous actions. Teacher
history during extraction can differ from the student's live history; held-out live
evaluation is therefore essential. A score head may calibrate weak preferences but
cannot recover visual information absent from those scores. It is restricted to
the three combat actions; applying it to other action schemas raises an error.

A second exploratory Dream/LLaDA adaptation uses the frozen masked-slot hidden
vector rather than three legal-action scores. This tests whether the score bottleneck
discarded useful visual features; it is still a linear head, not backbone training.
Its parameter count and timing are recorded separately from the 12-parameter head.

## Failures and limitations

[Failure evidence](failures.md) records WSL UVA, missing multimodal-LoRA flag,
worker serialization and unsupported sampling-parameter failures encountered with
the pinned vLLM nightly. Repairs are local to this project's worker/container;
existing embedding services were stopped, not deleted or patched.

LLaDA-o was researched but deferred, not counted as a loaded candidate. Its weight
and activation footprint was a poor fit for this single GPU. Recent alternatives
were checked before retaining the three-model set; see [selection](model_selection.md)
and [source log](research_log.md). LLaDA-V's public weight card lacks an explicit
weight-license grant; no weights are redistributed.

No held-out map, human gameplay comparison, asynchronous real-time test, LoRA
training, or rigorous matched-compute superiority claim is established here.
Conditional action scores measure relative model preferences, not probability of
winning. Post-hoc replay-based calibration targets agreement with an imperfect
scripted oracle, not game success.
