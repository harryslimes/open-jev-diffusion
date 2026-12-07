# Gemma real-time transfer test

2026-09-17. Frozen `gemma_fast_conditional.json` controller, seeds 3601, 3700,
3701 on stock `defend_the_center`. No prompt tuning or seed selection.

## Timing and controls

`eval.realtime_combat` drives one engine tick every 1/35 wall-clock second,
while a separate, single-flight inference thread processes observations.
The driver does not wait for inference to finish before advancing physics.
Paced PLAYER mode preserves the existing per-tick shot accounting and exact
one-tick trigger pulse. This is not native ASYNC_PLAYER, which can skip past
control boundaries when the host is delayed. ViZDoom's modes are documented at
https://vizdoom.farama.org/api/cpp/enums/ (accessed 2026-09-17).

Every tick records its wall timestamp, scheduling lag, controls and events.
An episode fails timing validation if its engine/wall duration ratio differs
from 1 by more than 3%, or maximum scheduler lag exceeds 100 ms. Catch-up ticks
are possible after host jitter, so these diagnostics must accompany results.
Inference latency and observation age at first control execution are separate.

The original four-tick turns and one-tick shot plus 23 release ticks are
unchanged. No inference overlaps a turn/action chunk; after it ends, the latest
frame starts a new request. During inference controls are WAIT, not repeated
turns or fire. A result arriving after death/timeout is discarded. Enemy motion
continues while the model reads the screenshot. A presence check therefore
checks the request's screenshot, not the current screen at firing time.
Bounded confirmation reuse is still measured in aiming decisions, not seconds.
Neither limitation is silently fixed in this transfer baseline.

Videos include thinking time, at 35 fps, with a one-frame intro and a two-second end card.
GPU warmup/model load precedes gameplay and is excluded from action latency.
Frames and privileged engine state are retained for evaluation only; policy
receives crosshair pixels and no engine variables.

## Reproduce

```bash
docker exec -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.presence_combat --realtime --engine-config configs/models/gemma_fast_conditional.json --seeds 3601 3700 3701 --output results/raw/gemma-realtime-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.combat_replay_check results/raw/gemma-realtime-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.realtime_report results/raw/gemma-realtime-fresh
```

Use a new output directory. Frozen paused reference:
`results/raw/gemma-conditional-clean-v1`; real-time run:
`results/raw/gemma-realtime-v2`. The dummy-policy driver smoke test is separately
labelled under `results/raw/realtime-driver-smoke-v1` and is not a Gemma result.

## Rejected first run

`results/raw/gemma-realtime-v1` stopped after seed 3601 because scheduling lag
reached 225 ms, despite an overall engine/wall ratio of 1.002. Largest stalls
were at first video output and just after the first saved observation PNG.
The recording backends had not been initialized before the gameplay clock.
Its 3 kills / 1 missed shot are preserved but excluded from the clean result.
The revised runner initializes both codecs before starting the engine clock;
the timing thresholds and model/controller are unchanged.

## Results: clean real-time run

| Seed | Paused kills | Real-time kills | Real-time misses / shots | Survival | Median inference | Median observation age |
|---|---:|---:|---:|---:|---:|---:|
| 3601 | 19 | 1 | 2 / 3 | 9.31 s | 235 ms | 261 ms |
| 3700 | 3 | 1 | 0 / 1 | 7.54 s | 228 ms | 232 ms |
| 3701 | 5 | 3 | 0 / 3 | 9.89 s | 225 ms | 232 ms |

All episodes ended in death. Mean kills fell from 9.00 (sample SD 8.72) to
1.67 (SD 1.15); mean survival from 15.60 s to 8.91 s (SD 1.22). Three seeds
are only a pilot. Fewer absolute misses do not mean better precision: the
controller fired only seven rounds total versus 35 in paused play; miss
fractions were 2/7 versus 8/35.

Across 51 executed decisions, mean inference was 310 ms. Episode p95 inference
was 452–471 ms; p95 observation age 465–496 ms. The seven firing decisions used
screenshots **460–517 ms old** at first control execution, before any additional
weapon animation delay. Enemy motion and damage-induced player displacement
can therefore invalidate previously correct alignment.

The engine ran at 0.99996–1.00249 times wall-clock speed. Maximum scheduling
lag by seed was 6.6 / 12.0 / 7.2 ms; all passed the predeclared timing checks.
595 of 936 engine ticks (63.6%) occurred with inference pending. Log inspection
confirmed WAIT with zero turn on every pending-inference tick. All three
native demos independently replayed to the recorded kill counts. Peak
device-wide VRAM was 23.37 GiB. All 37 regression tests pass.

Artifacts: `results/raw/gemma-realtime-v2/comparison.json`, per-episode
`steps.jsonl`, `ticks.jsonl`, `summary.json`, observation PNGs, `.lmp`, MP4,
and `replay_check.json`. Convenient videos:
`videos/gemma-realtime-3701.mp4` (3 kills, zero missed rounds) and
`videos/gemma-realtime-3601.mp4` (1 kill, two missed rounds).

## Interpretation and next experiment

This controller transfers poorly to real time. The test does not isolate
stale aim from reduced decision frequency, slow turn macros, delayed weapon
firing, or its already weak stationary survival strategy. In particular,
it does not show that all misses are caused by latency.

The next useful comparison is a fast pixel-based tracking/aiming loop between
Gemma target confirmations, with an expiry and current-frame fire veto.
Gemma would establish target identity; cheaper frequent updates would handle
alignment. Evaluate that explicitly as a hybrid policy, keep privileged game
labels out, and rerun decal negatives as well as these live seeds. No such
hybrid or further prompt tuning was implemented in this experiment.
