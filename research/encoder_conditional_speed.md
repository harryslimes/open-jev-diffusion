# Vision encoder graphs and bounded presence reuse

2026-09-17. Follow-up to `gemma_speed.md`; no backend adaptation or cuDNN switch.

## Changes

1. Capture the actual Hugging Face vision encoder body using CUDA graphs with
   its existing operation order, weights, precision and attention kernel.
   Mask construction remains eager because it contains host-side checks.
   Copy new embeddings, position IDs and masks into persistent buffers for
   every replay. Unknown shapes/optional outputs fall back explicitly.
   The initial capture must match the original hidden tensor bit-for-bit.
2. Reuse a successful presence confirmation for at most three aiming turns.
   Recheck at acquisition, expiry, before **every proposed shot**, and after
   firing. An absent aiming result also invalidates confirmation. A failed
   pre-shot check vetoes firing. No engine state, labels or kills enter policy
   decisions; the cache is controller state, not privileged information.

The pre-shot check is deliberately stricter than the original idea of merely
checking after a shot. It covers a target disappearing during cached aiming.
Unit tests exercise disappearance, shot veto, expiry, reset and privileged-input
exclusion. This does not guarantee detection of every future visual artifact.

## Encoder verification

`results/raw/gemma-encoder-conditional-v1` contains the predeclared plan and
reference/graph frame results. Each of 48 real frames was evaluated twice
through each readout. All presence and aiming classifications matched the
reference on both repeats. Initial encoder max absolute difference: zero.
Final graph diagnostics: one capture, 1,087 replays, no errors or fallbacks.

Compare the second repetition in both configurations to avoid favouring the
later phase through cached image preprocessing:

| Readout | Reference median | Encoder-graph median |
|---|---:|---:|
| Full-frame presence | 220.6 ms | 203.1 ms |
| Zoomed aiming | 217.5 ms | 207.2 ms |

With verification on every action, live seed 3601 retained the exact original
trajectory and 19 kills / 2 misses. Median decision latency was 442 ms versus
461 ms in the previous language-model-graph-only run. This smaller live gain
is more relevant than extrapolating a kernel microbenchmark.

## Paired gameplay

Three predeclared combat seeds, two of them new, on `defend_the_center`:

| Seed | Kills, both | Misses, both | Model calls: always / conditional |
|---|---:|---:|---:|
| 3601 | 19 | 2 | 285 / 215 |
| 3700 | 3 | 4 | 67 / 52 |
| 3701 | 5 | 2 | 66 / 51 |

All 223 control decisions, execution ticks, turn angles and firing flags match
between the two controllers. Calls fell 418→318 (23.9%). Every firing decision
had a fresh positive presence check; no unchecked shots. Both new seeds ended
in early death: acceleration preserves this policy, it does not fix its weak
survival/generalisation. Mean kills 9 with sample SD 8.72 across these three
seeds; mean misses 2.67 with sample SD 1.15. This is a small descriptive pilot,
not a broad performance claim.

On the known decal-confusion ring seed 3401, both controllers produced six
kills, zero misses, zero false-target decisions and zero turn reversals.
Conditional verification reduced calls 86→75. All six combat demos and both
ring demos independently replayed with matching kill counts.

## Cache-controlled timing

The original paired conditional run reused images already processed during
its reference run, so its ~211–214 ms medians and ~416 ms p95 must NOT be used
as the headline fresh-frame numbers. Its gameplay and model-call comparisons
are still valid. The production runner now calls `reset_mm_cache()` before
every episode. `results/raw/gemma-conditional-clean-v1` is an independent
production-command reproduction used for the final fresh-frame timings.

| Seed | Mean per action | Median per action | p95 per action |
|---|---:|---:|---:|
| 3601 | 310.3 ms | 225.3 ms | 446.0 ms |
| 3700 | 328.0 ms | 223.6 ms | 446.7 ms |
| 3701 | 317.2 ms | 220.8 ms | 439.2 ms |

Decision-weighted mean across these 223 actions: 314.2 ms versus 414.0 ms
for the encoder-graph always-verify reference, a 24.1% reduction. The earlier
language-model-graph-only preset had a ~461 ms median; the new median is not
the latency of every action. Fresh shot verification still costs ~440 ms.
Peak device-wide VRAM was 23.37 GiB, including desktop/runtime allocations.
The independent reproduction again matched every reference control and all
three gameplay outcomes. Its three native demos also independently replayed
with matching kill counts. All 34 regression tests pass.

The initial production plan's descriptive controller string predates a wording
correction; its engine configuration, model metadata and per-decision logs
identify the conditional controller correctly. No experimental results were
rewritten to correct that descriptive string.

The combined controller has two latency classes: aim-only/search decisions
take one model call; acquisition, periodic verification and firing take two.
Report mean and p95 alongside the median; do not imply every action gets the
single-call latency. All videos are 35 fps simulation-time captures with
inference pauses omitted; this is not asynchronous latency-compensated play.

## Reproduce

```bash
docker exec -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.presence_combat --engine-config configs/models/gemma_fast_conditional.json --seeds 3601 3700 3701 --output results/raw/conditional-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.combat_replay_check results/raw/conditional-fresh
python3 -m eval.conditional_report results/raw/gemma-encoder-conditional-v1 --conditional-root results/raw/gemma-conditional-clean-v1
```

Use a new output directory. Original eager and always-verify exact-graph
configurations remain available. The preset is scoped to the frozen prompts,
560 image tokens, 32-position canvas, one denoising step and serial inference.
Changing image shapes/prompts requires revalidation. No training was performed.
