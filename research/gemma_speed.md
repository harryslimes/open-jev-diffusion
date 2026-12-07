# Gemma execution latency investigation — 2026-09-17

## Validated conservative result

The same presence-gated precision controller runs with about 29% lower live
decision latency using exact-shape full CUDA graphs, original custom kernels,
and one OpenMP CPU thread. No reduction in image resolution, model calls,
canvas, denoising steps, presence verification, or action precision.

| Combat seed | Original median / p95 | Exact-graph median / p95 | Kills / misses, both |
|---|---|---|---|
| 3600 | 648 / 662 ms | 462 / 466 ms | 15 / 4 |
| 3601 | 651 / 671 ms | 461 / 466 ms | 19 / 2 |

All 271 control decisions, their execution ticks, turn angles, and firing flags
match the original two episodes exactly. Both LMP replays independently verify
the kill counts. Forty-eight frozen images, each tested twice through each
readout, reproduce every original presence and aiming classification. This is
a regression set, not a new held-out dataset. Presence recognition still has
two false positives per 24 negative frames; this change does not fix them.

Single-call searching decisions in live combat fell from ~324 to ~228 ms;
two-call aiming decisions fell from ~650–652 to ~461–462 ms. These include
policy image/prompt preparation and scoring RPCs, exclude startup, and are
not tokens-per-second or episode-runtime measurements. Device-wide peak VRAM
was ~23.55 GiB versus ~23.21 GiB originally, including desktop use.

Physics still pauses during inference. Identical simulated trajectories are
evidence of preserved control, not proof of improved asynchronous gameplay.

## Experiments and failures

1. `gemma-speed-compiled-v1`: default torch.compile plus CUDA graphs, OMP=1.
   Frozen two-stage median ~429 ms, but only 34/48 aiming labels matched the
   reference. Repeated decisions were stable. Not promoted.
2. `gemma-speed-fullgraphs-v1`: no compiler, original custom ops, capture sizes
   [32,64,768]. Frozen two-stage median ~433 ms, only 36/48 aiming labels
   matched. Not promoted. This run includes a separate torch CPU/GPU profile.
3. `gemma-speed-vision-v1/default`: capture sizes [32,657,699] match the canvas
   and actual two prompt lengths seen in the profile. All regression decisions
   and live control traces match. This is the validated conservative preset.
   Results support avoiding padded graph shapes here; do not generalise that
   every CUDA graph causes model drift or claim the compiler difference was
   fully isolated from shape effects.
4. `gemma-speed-vision-v1/cudnn`: INVALID backend comparison. A hook on the
   outer HF vision tower was bypassed by vLLM, which calls its encoder directly.
   Records are preserved, but the requested-backend metadata is misleading.
   See `vision_speed_v1_invalid.md`; exclude this branch from speed claims.
5. `gemma-speed-vision-v2`: corrected encoder-level cuDNN hook, with an
   invocation counter and a regression test. Evaluated separately below.

## Corrected cuDNN result: rejected

The actual encoder hook executed 193 times during frame testing. Presence
labels matched 48/48, but aiming matched only 34/48. Both readouts repeated
their own decisions exactly. Individual frame calls were ~172/175 ms.

Live median latency fell further to ~372 ms, but kills collapsed to **1 and 3**
(versus 15 and 19), misses rose to **5 and 6** (versus 4 and 2), and both
episodes ended in death after 7.03/9.66 simulated seconds. This kernel is NOT
promoted. Its raw probabilities, movies and LMPs remain in the v2 directory.
The interface retains the full input mask and scale; this experiment shows
backend sensitivity, not proof of a specific underlying numerical root cause.

Final recommendation: `configs/models/gemma_fast_exact.json` with stock vision
attention. The 29% latency reduction preserves both tested live trajectories;
the faster kernel does not. No further controller shortcuts were introduced.
Project test suite: 29 passed. No benchmark process remains active after handoff.

## What the profile showed

The 560-token image representation starts from up to 5,040 patches before
3x3 pooling. The vision tower is Hugging Face Gemma4Vision, 27 layers, 16 heads
of width 72, called by the pinned vLLM Gemma4 multimodal implementation.
The profile records 81 memory-efficient attention calls taking 233.949 ms total
across three screenshot requests (~78 ms/request). Much of request time is
image/prompt processing, not the 32-position diffusion decode. Nested profiler
scopes are not additive and profiled latencies are excluded from benchmarks.

A separate BF16 synthetic masked-attention test at [1,16,5040,72] measured
2.80 ms/layer for PyTorch efficient attention and 1.45 ms for cuDNN; maximum
output difference was 0.015625 on random inputs. This is NOT an end-to-end
model speed claim or proof of action equivalence. PyTorch FlashAttention
rejected the non-null padding mask. No masks were dropped to force it to run.

## Reproduction

Existing pinned container: vLLM 0.28.1rc1.dev278+g73029d424, PyTorch 2.13 cu130,
Transformers 5.16.1, FlashInfer 0.6.18, RTX 5090. Same NVFP4 model and revision
as the original combat run, saved in every episode summary.

```bash
docker exec -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.presence_combat --engine-config configs/models/gemma_fast_exact.json --output results/raw/fast-combat-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.combat_replay_check results/raw/fast-combat-fresh
python3 -m eval.speed_report
```

Use a fresh output directory. Exact shapes are specific to the frozen prompts,
560 image tokens and serial 32-position canvas: revalidate changes. The original
eager default remains available by omitting `--engine-config`. Raw timings,
probabilities, images, videos and native replays are preserved separately.
