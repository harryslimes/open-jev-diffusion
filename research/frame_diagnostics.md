# Fast frame diagnostics

Purpose: establish perception/readout validity before further GEPA gameplay
searches. No new GEPA run is authorised by this diagnostic workflow.

## Corpus v1

`results/frame-suite-v1/frames.jsonl`: 64 real RGB images, 16 independent seeded
basic episodes, four camera views each (aligned, enemy left, enemy right, absent).
Every view is reconstructed in a fresh instance, so shot probes do not alter
subsequent examples. Labels use a single actual pistol-round probe plus privileged
target geometry. All 16 aligned shots hit; all 48 other probes missed. Ambiguous
geometry or failed shot attribution aborts corpus acceptance. No labels/coordinates
are supplied to Gemma. Development seeds 2000–2007; held-out seeds 2008–2015.

This is deliberately an easy stationary-single-enemy test, not an evaluation of
occlusion, corpses, moving targets, map generalisation or control timing. Views
from the same episode are correlated and stay in the same split. The absent
class allows any non-firing action; search direction is not uniquely labelled.

## Persistent lab

`eval.frame_lab` loads one model, polls bounded JSON jobs, caches images within
each job, and saves raw predictions and timing after every configuration. It
stops on an output-directory `STOP` file or after ten idle minutes. One request
at a time, deterministic CUTLASS expert reduction, seeded initial canvas. For
multi-step probes, worker RNG is also reset before each serial request. This is
controlled inference, not a claim about unrestricted stock sampling.

Development probes: canonical actions, rotated/reversed order, new letter IDs,
fixed crosshair, blank image, and separate left/aligned/right/absent perception.
Report false fire, missed firing opportunities, wrong-way turns, class accuracy,
restricted action scores, full-vocabulary legal mass and generation validity.
Do not count the score fallback as a valid generated answer. Thresholds or
configuration choices must be made on development data before opening held-out
results. No test-set prompt optimisation.

```bash
docker exec -w /workspace openjev-doom-research python3 -m eval.frame_corpus --output results/frame-suite-v1 --seeds 16
docker exec -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.frame_lab --corpus results/frame-suite-v1 --output results/raw/frame-lab-v1
```

Place job JSON files under the lab's `requests/` directory before or after launch.
Use a fresh output path for a new model/canvas configuration. Model revision and
corpus hash are recorded per completed job. Cold-load time is separate from
inference latency; timings include the inference call but exclude image loading
and prompt assembly. Diagnostic suites are not complete gameplay evidence.

## Findings, 2026-09-17

The one-position canvas is not a trustworthy shortcut here: on 32 development
frames the original direct-action diagnostic got 17 correct, but produced zero
valid generated letters and assigned only 0.016 median full-vocabulary mass to
legal letters. Relabelling options changed behaviour substantially. Restricted
argmax alone concealed that mismatch. More denoising did not repair it.

A 32-position canvas at one denoising step restored valid single-letter answers
and near-unit legal mass, but did not by itself solve aiming. Separating visual
classification (absent / left / aligned / right) from action choice, with a fixed
crosshair, was much more effective. At 560 image tokens it classified 32/32
development frames correctly in 330 ms median inference time; 1120 tokens also
scored 32/32 but took 597 ms. At 280 tokens it scored 29/32 in 237 ms.

The 560-token configuration was frozen in
`configs/models/frame_perception_v1.json` before running held-out tests. The
32-position canvas is still computed: do not describe this as single-token
computation or zero token generation. Decisions use first-position option
probabilities, not prose parsing. Generated answers are separately audited.

These findings support a simpler perception-to-control interface, not a claim
that diffusion beats a conventional model, nor that live kill counts improved.
Next live acceptance gate: paired fresh-seed episodes, actual shots/hits/misses,
turn overshoot, missed firing opportunities and replay evidence. Static frames
cannot validate moving targets or stale observations. Extend the corpus with
these failure cases before spending another large gameplay-search budget.

### Untouched held-out results

32 frames, eight independently seeded episode groups; eight examples per class.
All configurations use the 32-position canvas, one denoising step, seed 11.

| Configuration | Correct | False fire / 24 | True fire / 8 | Median inference |
|---|---:|---:|---:|---:|
| Direct control, 280 tokens, no crosshair | 15/32 | 17 | 8 | 242 ms |
| Direct control, 560 tokens, crosshair | 20/32 | 12 | 8 | 332 ms |
| Perception, 560 tokens, crosshair | 32/32 | 0 | 8 | 319 ms |

Perception p95 was 343 ms. Reversing option order retained 32/32; replacing
letters with U/V/W/X scored 30/32 (two right-class errors), so label sensitivity
is reduced, not eliminated. Canonical generated answers were also 32/32 correct
with no invalid answers. No configuration was changed after inspecting heldout.
These small, correlated samples do not establish a population error rate of zero.

Raw evidence: `results/raw/frame-lab-c32/05-heldout/`. Combined machine-readable
report: `results/frame-diagnostics-summary.json`. The persistent worker avoids
reloading model weights for each test configuration; actual per-job wall time
is recorded in each `complete.json`. All 19 repository unit tests pass.
