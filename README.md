# Can diffusion language models play Doom?

**Building, measuring and debugging live game-playing agents on top of three
open-weight multimodal *diffusion* language models: DiffusionGemma 26B-A4B,
Dream-VLA 7B and LLaDA-V 8B, running locally on a single RTX 5090.**

<p align="center">
  <img src="docs/media/gemma-combat-3601.gif" width="400" alt="DiffusionGemma pixel-only controller in ViZDoom combat (seed 3601, 19 kills)">
  <br>
  <sub>Final DiffusionGemma pixels-only controller, stock <code>defend_the_center</code>, seed 3601 (19 kills, 2 missed rounds).
  The video plays in simulation time: physics pauses while the model thinks (see <a href="#real-time-transfer-an-honest-negative-result">real-time results</a>).</sub>
</p>

Most game-playing LLM agents use autoregressive models that emit an answer one
token at a time. Diffusion language models work differently: they denoise a whole
canvas of tokens in parallel. That suggests a cheap way to make decisions: read
the model's scores for the legal actions straight from a masked slot, without
generating any text. This project tested whether that works in a real-time game
loop. Over one intensive research sprint I did the following:

- **Integrated three diffusion VLMs into live ViZDoom control.** Each one needed
  its own decision mechanism. Getting DiffusionGemma to run also meant diagnosing
  and working around several bugs in a pinned vLLM nightly under WSL2.
- **Built an evidence-first evaluation harness.** Every episode saves its raw
  frames, per-decision logs, model probabilities, a native Doom `.lmp` replay and
  an MP4. Separate checkers re-run the replays without the model and confirm that
  they reproduce the recorded outcome.
- **Ran a long sequence of controlled experiments.** These covered ablations,
  readout heads trained on held-out seeds, prompt optimisation with GEPA and an
  LLM reflection loop, perception diagnostics, a custom arena compiled from ACS
  scripts, aiming and false-target investigations, latency engineering and a
  wall-clock real-time test.
- **Raised a pixels-only DiffusionGemma controller from ~1.3 kills per episode to
  15–19 kills** on two stock combat seeds. I then **cut its median decision
  latency from 648 ms to ~225 ms** without changing a single action, and proved
  that it **does not survive real-time play**. The negative results are reported
  as carefully as the positive ones.

> All numbers below are from this repository's local experiments, with small
> numbers of seeds. They are engineering findings, not published benchmarks.
> The [full research write-ups](research/) carry every caveat.

---

## Contents

1. [Highlights](#highlights)
2. [System architecture](#system-architecture)
3. [The models and how each one makes a decision](#the-models-and-how-each-one-makes-a-decision)
4. [Methodology: making results trustworthy](#methodology-making-results-trustworthy)
5. [Research narrative](#research-narrative)
6. [Lessons learned](#lessons-learned)
7. [Engineering skills demonstrated](#engineering-skills-demonstrated)
8. [Repository layout](#repository-layout)
9. [Reproducing](#reproducing)
10. [Limitations and licenses](#limitations-and-licenses)

---

## Highlights

| Result | Numbers | Write-up |
|---|---|---|
| Three diffusion VLMs drive live Doom | Every action comes from live model inference, is checked against the legal action set and is executed by the engine | [final_report](research/final_report.md) |
| A "diffusion chunking" win turned out to be an artifact | LLaDA-V's best condition (5/5/5 kills) chose `SHOOT, TURN_RIGHT` in **182/182** decisions. A CPU-only fixed cycle reproduced it *exactly* | [final_report](research/final_report.md#completed-llada-v-combat-comparisons) |
| Small readout head helps Dream-VLA | On reserved seeds, frozen **0/0/2** vs **5/5/3** kills with a 10.7k-parameter head fitted in 26 s | [final_report](research/final_report.md#final-dream-vla-confirmation) |
| Nondeterminism traced to the MoE kernel | Repeated identical inputs agreed on only 1/8 actions. I traced this layer by layer to atomic accumulation in the expert outputs. Deterministic CUTLASS finalisation brought agreement to 8/8 | [combat_v3_audit_fixes](research/combat_v3_audit_fixes.md) |
| Splitting perception from control | Held-out frames: **32/32** correct with **0/24** false fires, vs 15/32 and 17/24 for direct action choice | [frame_diagnostics](research/frame_diagnostics.md) |
| Presence gate removes false targets | False-target decisions **21 → 0**, misses 4 → 2 on fresh validation seeds | [false_target_investigation](research/false_target_investigation.md) |
| Stock combat transfer | **15** and **19** kills on two predeclared seeds, pixels only | [presence_combat](research/presence_combat.md) |
| Latency engineering without changing behaviour | Median **648 → 225 ms**. All 223 control decisions are bit-identical to the reference | [gemma_speed](research/gemma_speed.md), [encoder_conditional_speed](research/encoder_conditional_speed.md) |
| A faster kernel was rejected | cuDNN vision attention was faster but kills collapsed from 15/19 to **1/3** | [gemma_speed](research/gemma_speed.md#corrected-cudnn-result-rejected) |
| Real-time play fails | Same seeds in wall-clock play: **19/3/5 → 1/1/3** kills. Shots used screenshots that were 460–517 ms old | [gemma_realtime](research/gemma_realtime.md) |

---

## System architecture

```mermaid
flowchart LR
    subgraph Engine["ViZDoom 1.3 (PLAYER mode, 35 Hz)"]
        S[Scenario WAD<br/>stock or custom ACS arena]
        R[(.lmp replay)]
    end
    subgraph Harness["Evaluation harness (eval/, doom/)"]
        O[Observation builder<br/>RGB · crosshair · crop · text-state]
        C[Combat instrumentation<br/>per-tick shots / hits / misses]
        L[(steps.jsonl · PNG frames<br/>summary.json · MP4)]
    end
    subgraph Policy["Policy adapters (policies/)"]
        D[Dream-VLA<br/>shifted masked-slot logits]
        V[LLaDA-V<br/>same-position mask logits]
        G[DiffusionGemma via custom<br/>vLLM worker: canvas legal-option scores]
        B[Baselines: OpenJEV NLI,<br/>scripted oracle, fixed cycle]
    end
    S -- frame / state --> O --> Policy
    Policy -- legal action only --> C --> S
    S --> R
    C --> L
    R -. model-free replay check .-> L
```

- **`doom/`** wraps ViZDoom and adds tick-by-tick combat accounting: ammunition
  changes and `HITCOUNT` must agree with hitscan pistol events, otherwise the
  episode fails closed. It also contains the ring-arena builder (Python
  procedurally generates UDMF maps and ACS scripts, which are compiled to WADs)
  and the text-state renderer.
- **`policies/`** has one adapter per model and decision mechanism. The
  DiffusionGemma adapter talks to a project-local vLLM GPU worker
  (`gemma_worker.py`). That worker exposes exact legal-token probabilities,
  fixed denoising budgets, deterministic MoE kernels and CUDA-graph capture for
  the vision encoder (`gemma_encoder_graph.py`).
- **`eval/`** contains around 60 runners, report generators and checkers:
  paused and real-time episode drivers, ablation matrices, frame labs that keep
  one model resident and poll for JSON jobs, replay verification, and evidence
  and acceptance manifests.
- **`training/`** collects teacher trajectories and fits readout heads with
  episode-disjoint splits.

---

## The models and how each one makes a decision

Each model's native sampler works differently, so each needed its own way of
turning a screenshot into one legal Doom action:

| Model | Architecture | Decision readout | Notes |
|---|---|---|---|
| **DiffusionGemma 26B-A4B** (NVIDIA NVFP4) | Gemma 4 vision encoder + bidirectional diffusion canvas decoder, mixture-of-experts | Conditional legal-option probabilities at the first canvas position | Uses a random full-vocabulary canvas with self-conditioning, not a mask token. vLLM's diffusion sampler rejects autoregressive (AR) constraints, so the worker returns exact legal-token log-softmax and leaves the denoising unchanged. 4B parameters are active per token, but all 26B must stay resident (~18 GB weights) |
| **Dream-VLA 7B** | Qwen2 vision tower + Dream diffusion LM, trained for robotics | Legal option logits at **shifted** masked slots, as in the official sampler | Generated text came out as robot action tokens (`<\|action_128\|>`) on 251/251 decisions, so the native slot readout is required |
| **LLaDA-V 8B** | SigLIP2 + LLaDA masked diffusion LM | Logits **at** the same-position masks | The HF auto-map points to a file that is missing from the repo, so the model class is loaded from pinned upstream code |
| Alex OpenJEV (baseline) | Qwen3.5-4B NLI classifier | Entailment score per action hypothesis | Uses privileged enemy labels as text, and is labelled as such |

One trap shaped every comparison. A single masked slot is fully resolved in one
forward pass, so "more denoising steps" on one slot is meaningless. Multi-step
experiments therefore use multiple action slots. LLaDA-o and newer models
(LLaDA-UI, Dynin-Robotics) were assessed and explicitly deferred. See
[model_selection](research/model_selection.md) and [prior_art](research/prior_art.md).

---

## Methodology: making results trustworthy

LLM agents in games are easy to over-claim. A smooth video can hide
multi-second pauses for thinking, and a lucky seed can look like a breakthrough.
These rules applied throughout:

- **Evidence chain per episode.** Every episode saves raw RGB observations,
  every decision with its full score distribution, exact executed controls,
  frame hashes, a native `.lmp` demo and an MP4. `eval/verify_evidence.py` and
  the `*_replay_check.py` scripts replay the demos without any model and confirm
  terminal kills, health and deaths. `results/acceptance.json` and
  `results/evidence.json` are generated, machine-checked manifests.
- **Predeclared splits and frozen configs.** Training seeds 0–5, validation
  6–7, exploratory 100–102, and confirmation 200–202 reserved before any run.
  Controllers were frozen in `configs/models/*.json` *before* validation results
  were opened. Validation seeds that had been used for diagnosis were then
  relabelled as development data.
- **Controls that can falsify a result.** These included a scripted privileged
  oracle as a ceiling, a blind sweep, a fixed action cycle, blank images, and
  relabelled or reordered options to check whether the model relies on option
  letters.
- **Time is reported honestly.** ViZDoom pauses while the policy runs. Videos
  show simulation time. Decision latency (median, p95 and mean), observation age
  and model-load time are logged separately. A dedicated real-time driver tests
  what happens when physics *doesn't* wait.
- **Failures are kept.** Rejected runs keep their logs and output directories:
  invalid backend hooks, knockback-corrupted probe data, failed determinism
  gates. Corrections to earlier interpretations are written into the record
  instead of replacing it.

---

## Research narrative

### 1. Integration: getting three diffusion VLMs to play at all

The three models were loaded locally into one pinned vLLM container
(PyTorch 2.13/cu130, Transformers 5.16) on an RTX 5090 under WSL2. Dream and
LLaDA need Transformers 4.51, so they run from an isolated legacy package path.

DiffusionGemma hit a chain of runtime failures, each diagnosed from installed
source rather than guessed at
([failures.md](research/failures.md)):

- `UVA is not available` under WSL2. I verified that pinned-memory CUDA tensors
  behave correctly on this host, then enabled the supported
  `VLLM_WSL2_ENABLE_PIN_MEMORY` flag.
- A missing `_enable_mm_lora` attribute in the DiffusionGemma constructor. It is
  supplied by a project-local worker subclass; site-packages are not patched.
- Function-valued RPC was rejected by vLLM's serialisation policy. I replaced it
  with named worker methods instead of enabling insecure pickling.
- A config override silently did not reach the custom diffusion sampler: the
  "requested" step budget was not the real one. The worker now sets the budget
  and stability buffers explicitly and returns the effective values for logging.

**Initial frozen results on combat (3 episodes each):** OpenJEV with privileged
text averaged 1.00 kill, Dream-VLA 0.67 (58 ms per decision), LLaDA-V 1.00
(763 ms) and DiffusionGemma 1.33 (200 ms). The scripted oracle averaged 19.33.
The integration worked; the gameplay was weak.

### 2. Ablations and a falsified result

I swept action chunking (predict N slots and execute K before looking again),
denoising budgets, structured state and control persistence:

- **LLaDA-V, four slots, one pass, two actions executed:** 5 kills on every seed.
  It looked like a diffusion-chunking win. Then the logs showed that all
  **182/182** decisions were `SHOOT, TURN_RIGHT`. A CPU-only fixed cycle
  reproduced **identical** terminal health, position, angle and duration. The
  result needed no vision at all.
- **DiffusionGemma with 1, 4 and 48 denoising steps:** 202, 333 and 2265 ms
  per decision, with no meaningful quality difference. Control timing (action
  persistence) mattered more than extra diffusion steps.
- **Systems repairs that are not model speedups.** Profiling found that 355 ms
  of LLaDA's 473 ms decision was the upstream helper *reloading a tokenizer* on
  every prompt. Binding the pinned tokenizer brought decisions to **106 ms**, and
  a parity check confirmed the token IDs were unchanged. Bounding Gemma's KV
  cache cut device memory from 30.3 to 23.4 GiB.

### 3. Lightweight adaptation

I collected scripted-teacher trajectories and fitted linear readout heads with
the backbones frozen, on episode-disjoint splits:

- **Dream-VLA hidden-state head (10,755 parameters).** On the reserved seeds
  200–202, frozen **0/0/2** kills vs adapted **5/5/3**. It was fitted in 25.9 s,
  and the fixed-cycle control scored 2/5/1 on the same seeds.
- **LLaDA-V head.** Teacher-validation accuracy was **77.5%**, yet closed-loop
  kills *fell* (2/1/1 → 0/0/1). High offline imitation accuracy did not predict
  closed-loop performance, which is a likely case of distribution shift.

### 4. Prompt optimisation with GEPA and an LLM reflection loop

I wrote a GEPA adapter (`eval/gepa_doom.py`) that searches over controller
configurations: prompt, control timing, crosshair and firing bias. A Node.js
worker (`scripts/gepa_sol.mjs`) uses the Codex SDK as the reflection model. It
sees training and validation outcomes and sampled screenshots, never held-out
results, and proposes bounded, schema-validated mutations. GEPA alone accepts
and selects candidates.

- **Result: a null.** Held-out mean was 2.3 vs 2.2 kills, with a paired
  bootstrap 95% CI of [−0.8, 1.0]. It was reported as such
  ([gepa_status](research/gepa_status.md)).
- **Determinism gate.** For a rigorous second search I added a preflight that
  requires repeated identical inputs to give identical actions. It **failed**:
  only 1/8 actions agreed. Tracing layer by layer with hooks showed matching
  attention and router outputs but diverging *expert* outputs. The cause was
  atomic accumulation in the fused NVFP4 MoE kernel. Switching to FlashInfer
  CUTLASS with `use_fused_finalize=False` gave **8/8 agreement with zero
  probability difference**. Batching was still order-dependent, so concurrency
  was excluded from the search instead of being assumed neutral.
- I also built an objective that cannot be gamed by waiting (kills, effective
  damage and wasted-round penalties) and rejected `defend_the_line` after
  reading its embedded ACS. That map refills ammunition every tick, which breaks
  the shot accounting.

### 5. Perception diagnostics: why the agent couldn't aim

Gameplay searches were expensive and noisy, so I built a **frame lab**: one
model stays resident and evaluates labelled frame corpora on demand. The labels
come from *actual pistol-round probes* in fresh engine instances, not from
bounding boxes.

- The one-position canvas shortcut put only **1.6%** of the probability mass on
  legal letters, and relabelling the options changed the decisions. Taking the
  argmax over a restricted set of letters had hidden this.
- Separating **perception** (enemy absent / left / aligned / right, with a fixed
  crosshair) from **control** scored **32/32 on held-out frames with zero false
  fires**. The direct action-choice prompt scored 15/32 with 17/24 false fires.

### 6. Custom arena, aiming and false targets

<p align="center">
  <img src="docs/media/presence-gate-3501.gif" width="640" alt="Side-by-side: zoom-only aiming vs presence-gated aiming in the ring arena">
  <br><sub>Ring arena, validation seed 3501. Left: precision zoom only. Right: with the full-frame presence gate.</sub>
</p>

- **Ring search benchmark.** I wrote a procedurally generated UDMF map with
  engine-side ACS scripts (`doom/ring_build.py`). Targets respawn outside the
  view after each kill, and per-tick invariants abort the run if the accounting
  ever drifts. The Gemma perception controller scored **18/18 targets with 35
  misses**, vs a blind sweep at 14/18 with 420 misses
  ([ring_search](research/ring_search.md)).
- **Aiming investigation.** I audited all 53 shots, built an engine-verified
  fine-offset probe corpus (and caught and discarded probe data corrupted by
  knockback), then froze a precision-zoom controller. Misses fell from **49 to
  16** on validation seeds ([aiming_investigation](research/aiming_investigation.md)).
- **Correction.** Reviewing the videos showed the remaining "aim oscillation" was
  really the model chasing blood decals: **42/42** direction reversals happened
  with no enemy visible. I mined a hard-negative corpus and added a two-stage
  controller: a full-frame presence check, then aiming. False-target decisions
  went **21 → 0** on fresh seeds ([false_target_investigation](research/false_target_investigation.md)).

### 7. Transfer to stock combat, latency engineering and real time

**Stock `defend_the_center`** has moving, attacking enemies and finite ammo. The
frozen controller scored **15 kills (4 misses)** and **19 kills (2 misses)**
on two predeclared seeds ([presence_combat](research/presence_combat.md)).

**Latency engineering.** The goal was speed without changing behaviour:

| Step | Median decision | Behaviour |
|---|---:|---|
| Original eager vLLM | 648 ms | reference |
| Exact-shape full CUDA graphs, one OpenMP thread | 461 ms (−29%) | all 271 decisions identical |
| torch.compile / padded graph shapes | ~430 ms | **rejected**: 34–36/48 aiming labels changed |
| cuDNN vision attention | ~372 ms | **rejected**: kills 15/19 → 1/3 |
| Vision-encoder CUDA graphs + bounded presence reuse (fresh check before every shot) | **~225 ms** (mean 314 ms) | all 223 decisions identical, 24% fewer model calls |

Every speedup was gated on bit-identical regression frames and an identical
live trajectory. The fastest kernel failed that gate and was dropped.

#### Real-time transfer: an honest negative result

A new driver advances physics at 35 Hz of wall-clock time while inference runs
on a separate single-flight thread. Timing is validated per episode: engine and
wall time within 3%, scheduler lag under 100 ms. On the same seeds, kills fell
from **19/3/5 to 1/1/3** and every episode ended in death. Median inference
stayed at 225–235 ms, but the screenshots behind each shot were **460–517 ms
old** by the time the trigger was pulled, and inference was pending on 64% of
engine ticks ([gemma_realtime](research/gemma_realtime.md)).
The paused-time results do not carry over to real-time play.

### 8. Text-state, simultaneous controls

Inspired by the published description of TypeSafe's Jev (structured text state
and typed parallel decisions), I built a separate **privileged text-state**
controller. It takes engine-derived visible-object reports plus a bounded
memory of last-seen objects. One batched Gemma call answers three questions:
movement (5 options), turn (7 options) and fire (2 options), and all three
execute together. The integration worked: genuine compound move+turn+fire
controls ran at 223–229 ms for all three channels. Gameplay did not improve
(1/3/1 kills). An audit showed the model's firing judgement was weak: a logged,
privileged shot guard vetoed 39 of 45 shot proposals
([gemma_text_joint](research/gemma_text_joint.md)).

---

## Lessons learned

1. **"Zero-token" readouts need auditing.** A restricted argmax always returns
   a legal action, even when the model puts 98% of its probability elsewhere.
   Check the probability mass and test with relabelled options.
2. **Mechanism controls are cheap and can falsify a result.** A trivial
   fixed action cycle exactly explained what looked like a diffusion-chunking result.
3. **Offline accuracy is not closed-loop performance.** A head with 77.5%
   teacher accuracy made gameplay worse.
4. **Inference nondeterminism can come from kernels.** The variation came from
   atomic accumulation in a MoE kernel, not from sampling. It had to be found
   before any optimisation result could be trusted.
5. **Optimise latency against a behavioural regression gate.** Two of the four
   speedups changed actions, and one of those destroyed gameplay.
6. **Look at the videos.** Watching the videos overturned a confident
   explanation of what was going wrong ("fine-aim oscillation" turned out to be
   decal chasing).
7. **Paused-simulation results overstate capability.** At ~225 ms per decision,
   aiming from the pixels alone breaks down in real time. A plausible next step
   is a hybrid: a fast tracker between slower model confirmations of the target.

---

## Engineering skills demonstrated

- **ML systems:** vLLM internals (custom GPU worker, sampler state, KV
  budgeting, RPC), CUDA graphs with exact-shape capture, FlashInfer and CUTLASS
  MoE backends, NVFP4 quantised inference, profiling with the torch profiler,
  WSL2 GPU quirks.
- **Research methodology:** predeclared protocols, held-out and reserved seeds,
  paired comparisons, bootstrap intervals, falsification controls, regression
  corpora, honest reporting of negative results.
- **Game and simulation engineering:** ViZDoom, ACS/UDMF map generation and
  compilation, per-tick shot accounting, native demo replay verification, and a
  wall-clock-paced real-time driver.
- **LLM-agent optimisation:** a GEPA evolutionary prompt search with an external
  LLM reflection worker (Codex SDK) under strict train/test separation.
- **Software:** ~5.8k lines of Python and JavaScript, 44 unit tests,
  reproducible containerised environment, and machine-generated evidence and
  acceptance manifests.

---

## Repository layout

```
doom/        ViZDoom env wrappers, combat instrumentation, ring-arena builder, text-state renderer
policies/    Model adapters (Dream-VLA, LLaDA-V, DiffusionGemma + vLLM worker, OpenJEV, baselines)
eval/        Episode runners (paused/real-time), ablations, frame labs, GEPA, reports, replay/evidence checks
training/    Teacher data collection and readout-head training
configs/     Frozen controller presets, scenario/action schemas, compiled arena WADs + ACS sources
research/    Detailed experiment write-ups, failure log, model selection, source review
results/     Aggregate metrics, evidence/acceptance manifests, labelled frame corpora, logs
videos/      Representative episode videos (simulation time unless stated)
scripts/     Container bootstrap, source fetching, matrix runner, GEPA reflection worker
tests/       Unit tests (CPU-only)
docs/        Reproduction guide and media
```

Raw episode directories (`results/raw/`, about 5.6 GB of frames and per-episode
artifacts) are excluded from Git. Aggregates and manifests derived from them are
included.

## Reproducing

Requirements: Linux or WSL2, an NVIDIA GPU with ~32 GB VRAM, Docker with GPU
access, and ~80 GB of disk for the model weights.

```bash
DOOM_HF_CACHE=/path/to/huggingface bash scripts/bootstrap.sh   # pinned vLLM image + sources
docker exec openjev-doom-research python3 -m unittest discover -s tests -v

# Final pixels-only Gemma combat controller (fresh output directory each run)
docker exec -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research \
  python3 -m eval.presence_combat --engine-config configs/models/gemma_fast_conditional.json \
  --seeds 3601 3700 3701 --output results/raw/fast-combat-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.combat_replay_check results/raw/fast-combat-fresh
```

Add `--realtime` for the wall-clock experiment. Every other experiment's command
is in [docs/REPRODUCE.md](docs/REPRODUCE.md) and in the matching
[research write-up](research/).

## Limitations and licenses

**Limitations.** Most comparisons use 2–3 seeds. There is no held-out-map study,
no human baseline, no backbone or LoRA training and no claim that diffusion beats
a well-built conventional controller. The models differ in precision,
visual-token budget and inference stack, so the cross-model numbers are not a
ranking. Text-state controllers use privileged engine labels and are labelled
as such.

**Licenses.** This project's own code and documentation are released under the
[MIT License](LICENSE). Upstream code and weights keep their own licenses. Dream-VLA and
DiffusionGemma cards specify Apache-2.0, and NVIDIA's NVFP4 card also lists
Gemma terms. LLaDA-V's weight card states no license, so no weights are
redistributed here. Alex OpenJEV and Theo OpenJEV are MIT. ViZDoom's bundled
scenarios and the Freedoom assets are used; no commercial Doom WADs are
included. The arena maps and scripts in `configs/ring*` and `configs/aim-probes`
are original to this project.

**Acknowledgements.** Design references: [Alex OpenJEV](https://huggingface.co/AlexWortega/openjev),
[Theo OpenJEV](https://github.com/TheoLeeCJ/openjev), [ViZDoom](https://vizdoom.farama.org/),
[GEPA](https://github.com/gepa-ai/gepa), and the model authors of
[DiffusionGemma](https://vllm-project.github.io/2026/06/10/diffusion-gemma),
[Dream-VLA](https://github.com/DreamLM/Dream-VLX) and [LLaDA-V](https://github.com/ML-GSAI/LLaDA-V).
Pinned source revisions are in [research/sources.json](research/sources.json).
