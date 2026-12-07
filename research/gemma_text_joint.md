# Text-state, simultaneous-control DiffusionGemma

## Source review (accessed 2026-09-17)

- [TypeSafe's Jev launch](https://typesafe.ai/blog/introducing-system-one-models-and-jev):
  official Doom section explicitly uses structured textual state, not images.
  Its typed parallel-decision interface motivates decomposing controls. The
  page describes a future detailed walkthrough; this implementation does not
  claim access to its private Doom code, weights or training. Jev is distinct
  from both open-source projects below. The screenshot supplied by the user
  motivates the visible/remembered situation-report structure.
- [AlexWortega OpenJEV](https://huggingface.co/AlexWortega/openjev): reviewed local
  `code/doom.py` and `policies/openjev.py`, source/model revision
  `8c9db06441316f3fff7a68feb7da3fea79a5eff7`. It converts visible ViZDoom labels
  to text and scores turn-left/right/attack entailment. Reuse the observation
  principle, not its mutually exclusive three-button limitation.
- [TheoLeeCJ OpenJEV](https://github.com/TheoLeeCJ/openjev), local commit
  `b4782a6c953f05c6255706d7a219f4e032af5b58`: native option-score interface and
  runtime-defined criteria. Our diffusion implementation likewise selects
  legal options directly, but does not implement its shared-prefix prefill.
- [ViZDoom Label API](https://vizdoom.farama.org/api/python/game_state/):
  visible labels provide object category, position, bounding boxes and stable
  IDs. We do not enable the global objects list. Installed 1.3.0 smoke test
  verified enemy category `Monster`, excluded `Self`, and physically confirmed
  movement is enabled when buttons are exposed in `defend_the_center`.

## Observation boundary

This is a **privileged text-state condition**, not a vision model or a visual
tracker. RGB is recorded for videos, never sent to Gemma. The original visual
controllers/configurations remain available and unchanged in behaviour.

`doom/text_state.py` reports health, armour, pistol ammo, current weapon and
up to six visible enemies/items, including signed bearing, range, horizontal
crosshair overlap and screen offset. Uses actual visible label pixels; known
corpse/dead categories, self, effects and unrecognised objects are excluded.
Item names are supported, but no pickups are invented in the combat scenario.
In v2, horizontal overlap checks actual labelled pixels in the centre screen
column, not merely a bounding box crossing that column (v1 used the box).

Memory only stores things previously seen. For at most two seconds it reports
their last-known bearing relative to the current player, age and uncertainty;
it never updates their hidden locations or asserts they remain shootable.
Memory is capped and resets between episodes. Range/overlap are engine-derived
descriptions, not model perception. Horizontal overlap alone does not guarantee
a hit, particularly with occlusion, target motion and weapon animation delay.

## Decision and control contract

One `LLM.generate` batch contains three text-only finite-choice questions:

| Channel | Options |
|---|---|
| Movement | stay, forward, backward, strafe left, strafe right |
| Turn | 0, -2, +2, -6, +6, -30, +30 degrees |
| Fire | hold, one trigger pulse |

All readouts use the first diffusion position's legal-option log probabilities;
they do not parse generated prose/JSON. Gemma still computes three 32-position
canvases, one denoising step each, and exposes one sampled token per question.
This is **not** three heads sharing one backbone prefill, zero generated tokens,
or evidence of calibrated confidence. Report complete batch decision latency,
not latency divided by three. Uses cached NVIDIA NVFP4 model revision
`2ea837236295d617ac27f8c17d61228081932c40`, deterministic CUTLASS, fixed canvas
seed 11, eager mode, max three concurrent sequences. The visual exact-shape
CUDA graphs are not reused with unvalidated text shapes.

`JointAction` validates types and bounds. All three channels execute together
over four ticks, with only the first tick asserting ATTACK. No redundant
combinatorial macro list or mutually opposing movement buttons is needed.
A 24-tick shot cooldown prevents trigger spam; movement/turning can continue
independently of this cooldown. Reports >750 ms old expire to WAIT. These
guards and every override are logged; no hidden rule selects target direction.
Inputs use one immutable snapshot per
batch, not fresher state between its three questions.

The default `gemma_text_joint_guarded.json` v2 preset additionally checks a
fresh engine-label snapshot immediately before applying a requested shot.
It vetoes the shot unless a visible enemy overlaps the centre column, its
centre bearing is within 5 degrees, and the requested turn is no larger than
2 degrees. It never starts firing or selects a turn/move on its own. Both
proposal and veto evidence are saved, and movement/turning continue if fire
is vetoed. This is explicitly a **model plus privileged safety guard**, not
pure model firing accuracy. The unguarded v1 configuration is retained.

The 35 Hz driver advances physics while inference runs, releases all buttons
between bounded commands, discards post-terminal results, and records wall
timestamps and scheduler lag. Timing acceptance is within 3% of wall-clock
speed with <100 ms maximum lag. Video codec startup precedes gameplay.
Cyclic Python garbage collection is performed before the clock and disabled
only during each short episode, then restored; reference-count cleanup stays
active. This mitigates a possible source of GIL-wide pauses, rather than
asserting the cause of every scheduling outlier is known.

## Reproduce

```bash
docker exec -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.text_joint --output results/raw/text-joint-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.combat_replay_check results/raw/text-joint-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.text_joint_report results/raw/text-joint-fresh
docker exec -w /workspace openjev-doom-research python3 -m unittest discover -s tests -q
```

Use a new output directory. `--paused` provides a paused-inference condition;
`--config` selects a versioned prompt/schema configuration, `--seeds` selects
episodes. Default seeds 3601/3700/3701 are the existing real-time visual seeds.
Health, kills, ammo, missed rounds and death use the same combat instrumentation.
Each episode saves the exact text snapshots, all three score distributions,
proposed and executed controls, veto reasons, timing, tick events, MP4 and LMP.

This compares different information access **and** action freedom, so any
improvement is not an isolated proof that text encoding is superior to vision.
Frozen offline counterfactuals (empty/aligned/left/right) precede live episodes.

## Initial integration and detected failure

`results/raw/gemma-text-joint-v1` completed all three episodes, with 4/1/10 kills
and 10/8/12 missed rounds. The model genuinely executed compound controls:
seed 3601 alone had 12 simultaneous move/fire commands. However, it also asked
to fire on empty or misaligned reports. Simple isolated offline cases passed
the no-enemy/alignment/fire distinction, but did not predict this live failure.
Keep raw requests and results: a typed output guarantees legality, not sound
judgement. The additional v2 fixtures include remembered-only enemies, zero
ammo and an empty view immediately after a previous firing command.

Seed 3601 had a 170 ms scheduling spike and failed the timing gate. The other
two passed; this is not treated as a clean three-seed real-time benchmark.
The v2 run freezes the same prompt and three model questions, adds the explicit
fresh-state firing guard and centre-column test, and excludes cyclic-GC work
from timed gameplay. It is an engineering follow-up, not a held-out evaluation.

## Guarded v2 results

`results/raw/gemma-text-joint-v2` completed all three real-time episodes and
passed timing checks. Native replays independently matched every kill count.

| Seed | Kills | Missed / fired rounds | Survival | Median complete 3-channel decision | p95 |
|---|---:|---:|---:|---:|---:|
| 3601 | 1 | 0 / 1 | 7.89 s | 228.6 ms | 241.2 ms |
| 3700 | 3 | 0 / 3 | 16.17 s | 227.7 ms | 301.9 ms |
| 3701 | 1 | 0 / 1 | 12.63 s | 223.3 ms | 234.5 ms |

Mean kills 1.67, sample SD 1.15; mean survival 12.23 s, SD 4.16. All died.
The earlier real-time visual policy produced 1/1/3 kills, so total kills did
not improve. Text preprocessing averaged 0.16–0.20 ms per snapshot. Median
snapshot-to-control age was ~232–233 ms. Peak sampled episode device-wide VRAM
was 24.67 GiB. Engine/wall ratios were 1.0013–1.0029; maximum scheduler lag
0.80–1.23 ms. 44 tests pass, including the original visual controller tests.

Crucial guard audit: **45 model shot proposals, 39 vetoes, six executed trigger
pulses, five actual rounds**. Five vetoes were cooldown/ammo, 12 were turns
larger than the safe firing bound, and 22 lacked a currently aligned target.
All six executed trigger pulses also held a movement button; three also had
a small turn. A trigger pulse is not guaranteed to discharge a round before
death or weapon animation completion. Recorded movement paths were 558, 909,
and 613 Doom units; movement is real, not merely an output label.

Zero observed misses is only five rounds, and owes substantially to the
privileged guard. It is **not** evidence the diffusion model learned accurate
shoot/no-shoot judgement. Expanded offline fixtures also exposed a zero-ammo
case where the raw model still requested firing. The model tends to choose
forward movement and overly small turns even in simple off-centre examples.
The current implementation is a working integration, not a strong Doom agent.

Videos include inference waits and clearly label privileged text input:
`videos/gemma-text-joint-3700.mp4` (3 kills) and
`videos/gemma-text-joint-3701.mp4` (1 kill). All other videos remain in their
episode directories. `aggregate.json` contains metrics, sample variance,
guard counts and control audits; `steps.jsonl` preserves the exact reports
and each channel's scores.

Next useful work: turn the saved full situation reports into hard offline
cases for channel-specific prompt/calibration tests, including contradictory
previous controls, remembered-only enemies, empty ammo and stale alignment.
Keep the guard while improving model judgement. Shared-prefill or multi-slot
readouts can be evaluated later; this run does not claim their speed benefit.
