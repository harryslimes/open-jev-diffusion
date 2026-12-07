# False targets, not primarily fine-aiming oscillation

User-identified clip: `aiming-v2-3401-paired.mp4`, precision side, about 7 s.
Auditing the raw episode establishes: kill at tick 233 (6.657 s), then false
target corrections from tick 252 (7.2 s) until absent recognition at tick 464
(13.257 s); one wasted shot at tick 281 (8.029 s). No enemy is engine-visible
during that interval. Images contain residual blood/impact effects. Their exact
causal pixels are not isolated by this observation alone.

Correction to the previous report: 42/42 direction reversals in seed 3401 and
74/76 in seed 3400 occurred with NO enemy visible. Shrinking turn increments
would not address the primary failure. The recorded performance totals remain
valid, but the interpretation as mostly genuine-target overshoot was wrong.

## Regression data and experiments

`eval.target_presence_corpus` mines 48 unique real frames: 16 hard negatives,
8 clean empty views, 24 central-view live enemies. Engine visibility supplies
labels; no labels enter model input. The two source episodes (3400/3401) are
now explicitly DEVELOPMENT REGRESSIONS, not reusable untouched validation.
They are balanced failure diagnostics, not a representative prevalence sample.

Readouts: original precision zoom; original precision on full frame; precision
zoom with explicit residual-effects negatives in its prompt; binary full-frame
presence recognition. All use the same frozen model, 560 image tokens and
one denoising step on a 32-position canvas. Original PNGs already contain the
crosshair, so it is not drawn a second time.

The optional two-stage controller checks presence on the full frame, then aims
with the unchanged precision zoom only if presence wins. No detector, game
state, visibility flag or target coordinates enter either call. An absent
prediction triggers the same persistent search as before. This is not simply
a higher firing threshold: it prevents aiming toward non-targets as well.
Every stage is logged. Decision latency includes both calls; model-call counts
are reported separately from control decisions. The extra perception call must
justify itself in completed kills, false-target decisions and total time.

Selection must preserve real-target detection, rather than winning by declaring
every frame empty. Development live checks use the known problematic seed 3401.
Any retained variant is frozen before fresh live seeds are evaluated. No GEPA
or model training is involved. Previous aiming and trigger settings stay fixed
to isolate recognition changes as much as practical.

## Development findings

Baseline decisions reproduced all 48 original classifications exactly. False
target detections / 24 negatives: zoom 16; full-frame precision 11; explicit
negative prompt with zoom 5; binary full-frame presence 2. Every variant detects
all 24 positive examples. Thus context helps, but removing the crop alone does
not solve recognition. The data do not identify which exact residual pixels
caused each error.

The raw binary gate's two false positives score about 0.954 and 0.956 for
present; positive-example minimum is 0.9998. A 0.99 threshold would separate
this small development set, but it was NOT used in the live retained controller.
The live gate uses binary argmax, preserving the tested implementation rather
than claiming calibrated generalisation from a tiny mined sample.

Live development uses the known seed 3401. Explicit negative prompt fails:
0 kills, 41 misses, no false-target decisions, because it confidently fires at
incorrectly aligned real targets. This is not a successful controller despite
better negative recognition. The separate gate preserves the original aiming
readout and achieves 6 kills, 0 misses, 0 false-target decisions, 57 control
decisions and 86 model calls. It takes 9.40 simulation seconds / 31.53 wall
seconds; original recorded run took 16.14 / 38.30, with 106 calls and 49 false
target decisions. Two-stage median latency is 622 ms, not half that value.

The gate is frozen in `configs/models/presence_gated_v1.json` before validation
on new seeds 3500/3501 (radii 384/448). Both baseline and gate are rerun on those
seeds. No turn-size change, model training or threshold tuning is introduced.

## Reproduction

Use the pinned research container and a fresh output directory. The prepared
regression corpus is `results/target-presence-v1`; rebuilding it with
`python -m eval.target_presence_corpus` requires the retained source episodes.
The validation maps and hashes are in `configs/ring-presence-validation`.

```bash
python -m eval.frame_lab --corpus results/target-presence-v1 --output results/raw/presence-fresh --canvas 32
# In a second terminal, queue phases separately:
python -m eval.queue_aiming results/raw/presence-fresh development_frames --spec configs/presence_experiments.json
python -m eval.queue_aiming results/raw/presence-fresh development_live --spec configs/presence_experiments.json
python -m eval.queue_aiming results/raw/presence-fresh validation_live --spec configs/presence_experiments.json
```

This reproduces the recorded experiment; these validation seeds are no longer
untouched for future optimisation. Worker exits after ten idle minutes or a
`STOP` file. Raw decisions include each gate's probabilities and whether a
second call occurred. `results/presence-summary.json` holds the machine-readable
frame and live comparisons. Unit suite: 25 tests passed.

## Fresh live validation results

| Seed | Controller | Kills | Misses | False-target decisions | Model calls | Game seconds | Wall seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| 3500 | Zoom baseline | 6 | 2 | 0 | 59 | 10.77 | 23.63 |
| 3500 | Presence gate | 6 | 2 | 0 | 89 | 10.77 | 32.65 |
| 3501 | Zoom baseline | 6 | 2 | 21 | 77 | 12.83 | 29.88 |
| 3501 | Presence gate | 6 | 0 | 0 | 79 | 9.06 | 29.45 |

Across these two paired episodes: kills stay 12/12; misses 4→2; false-target
decisions 21→0; control decisions 136→113, but model calls 136→168. Total wall
time increases 53.50→62.10 s despite simulation time decreasing 23.60→19.83 s.
Do not claim an overall inference-speed improvement. On a clean episode the
gate is pure overhead; on the artifact-trapped episode it avoids the loop and
roughly breaks even on wall time. The 18 reversal events in baseline seed 3501
disappear under the gate. No turn-size adaptation was implemented.

Peak device-wide memory was approximately 23.3 GiB, including other device users.
Single-stage requests are roughly 0.31–0.34 s; accepted two-stage decisions
roughly 0.62–0.66 s. The gated episode median can be either range depending on
the mix of empty and occupied observations. Timings include both model calls
and are never divided by the number of stages.

This is a small validation pilot, not proof that all decals are rejected or that
the method generalizes to moving enemies. Two hard-negative frames still fooled
the raw binary classifier. No generated-answer parsing fallback is treated as
a valid answer: the controller uses legal option logits, and raw generation is
logged separately (the explicit-negatives variant had invalid generated strings
on some offline frames despite usable scores).

Videos: `videos/presence-gated-3500-paired.mp4` and
`videos/presence-gated-3501-paired.mp4`. Captions show FINAL totals; shorter
episodes freeze until the other finishes. Playback is simulation time, not
inference wall time. All four engine replays reproduced their six kills in
`03-live-validation/replay_check.json`. The model worker exited and released GPU
memory at completion.

Conclusion: retain the presence gate as a demonstrated recognition safeguard,
not yet as an unconditional latency improvement. Next bounded experiment is
event-driven re-verification on acquisition and after shots, with checks against
stale target assumptions. That scheduling optimisation has NOT been implemented
or validated in this run. No claim is made about the exact causal residual pixel
being a bullet decal rather than blood/impact effects or nearby texture.
