# Aiming investigation, 2026-09-17

**Interpretation corrected after user video review:** the reversal counts below
are not primarily genuine-target fine-aiming oscillation. Engine visibility
shows 42/42 reversals in seed 3401 and 74/76 in seed 3400 occurred with no enemy
visible. See `research/false_target_investigation.md`. The recorded performance
numbers remain valid; false target recognition is the next priority.

Scope: diagnose existing misses; collect fine-offset engine probes; compare a
small set of controller changes. No GEPA, additional model families or training.

## 1. Audit

`results/aim-miss-audit.json` enumerates all 53 real shots from ring-v1. There
were 35 misses; 29 had decision-start angular error above 5°, and 29 had model
aligned probability above 0.99. Those groups overlap, not additive categories.
Two shots occurred after the command switched away from attack. A FIRE action
is not equivalent to an instantaneous shot. Shot angle is only equal to the
recorded decision-start angle when the camera did not turn; this limits causal
attribution from the older logs.

Installed ViZDoom `vizdoom.pk3:actors/doom/doomweapons.txt` defines four ticks
before the pistol firing action, then further animation and a refire check.
The direct engine probes below observed initial ammo loss on tick five. This
corroborates committed firing animations and makes atomic trigger timing worth
testing. Generic Doom guidance was not substituted for installed-engine tests.

## 2. Engine-verified fine-offset corpus

`results/aim-probes-v1`: 52 frames, angular offsets ±10/6/4/3/2/1/0°, development
radii 256/320 and untouched validation radii 384/448. Seed groups are separated
across those splits. Each frame has 12 fresh-trigger and 12 held-fire outcomes.
Fresh means one attack tick followed by 23 released ticks with the camera fixed.
Held-fire rates exclude the first shot, leaving 11 refire trials per frame.
Targets have high health solely to allow repeated probes; health is invisible
to the model. Actual hit counts, not sprite boxes, supply firing labels.

Important rejected attempt: high-health actors initially drifted under damage.
The first data are preserved in `aim-probes-v1-invalid-knockback`; a rejected
flag attempt is in `aim-probes-v1-rejected-flag`. The accepted version uses
`+DONTTHRUST` and asserts target position every tick. No rejected data were
submitted to Gemma. Original one-health ring trials remove targets on the first
hit, so this does not invalidate their recorded misses or stationary acquisition.

Development probe findings: 18/26 positions hit on all 12 fresh shots (216/216).
At those positions held refires hit 163/198. The remaining eight positions
(±6°/±10° at each radius) hit 0/12 with fresh pulls. Twelve shots at a fixed
seed are not independent evidence about all maps; these establish mechanics
under the controlled conditions. Near-boundary hitbox orientation also matters.

## 3. Predeclared comparisons

- Original four-class alignment readout.
- Six-class precision prompt: distinct near-left/right choices and strict
  central-torso alignment. Fine turns can be smaller than coarse visible turns.
- The precision prompt on a fixed central crop enlarged 2×. It uses pixels only,
  not target coordinates. Its narrower effective view is a control tradeoff.
- Smaller turns plus a one-tick trigger pulse and 23-tick stationary settle.
- Offline confidence-threshold screening, retaining true firing opportunities;
  do not promote an abstaining controller simply for avoiding misses.

One persistent Gemma process serves frame and live jobs. Use development frames
and seed 3100 for selection; freeze a candidate before validation on new seed
groups/radii. Success requires preserving completed kills while reducing misses
without an unacceptable acquisition-time cost. A failed variant is retained.

Development results:

| Readout | True fire / 18 | False fire / 8 |
|---|---:|---:|
| Original | 18 | 6 |
| Strict precision | 15 | 2 |
| Strict precision + center zoom | 11 | 0 |

Original threshold 0.9999 keeps 18 true fires but still one false fire; 0.99999
removes false fires but keeps only six true fires. No threshold was selected.
The zoom candidate is conservative, so live completion/time is its acceptance
gate, not static firing recall alone.

Seed 3100 live: baseline 6 kills / 9 misses / 110 decisions / 12.54 game seconds;
old readout + 2° turns + fresh pulses 0 kills / 40 misses (29 s timeout); precision
zoom + 6°/2° turns + fresh pulses 6 kills / 1 miss / 54 decisions / 9.63 s.
The failed pulse-only variant repeatedly aims wrong without benefiting from
accidental spread hits. This is why changing weapon timing alone is not a fix.

`configs/models/aiming_v2.json` was frozen after development and before opening
the validation results. Two fresh live seeds use radii 384 and 448, plus the
26 previously untouched static frames at those distances. A held-trigger
ablation uses development seed 3100 only and does not alter the frozen selection.
The full package changes prompt, crop, turn resolution and trigger handling;
do not attribute its total improvement to any single component without the
corresponding ablation. One tick press plus 23 settling ticks is specific to
this stationary-target test; it is not yet a recommendation for moving enemies.

## Validation results and limitations

Untouched frames: original fires on 8/12 unsafe positions; precision zoom on
0/12. Original retains 14/14 valid firing opportunities, zoom retains 11/14.
Thus the static improvement is precision, not perfect action accuracy. Miss
contact sheet: `results/aim-misses-contact-sheet.jpg`; all 35 old misses were
audited, and the full sheet was visually inspected.

| Seed / radius | Controller | Kills / 6 | Misses | Decisions | Game seconds | Wall seconds |
|---|---|---:|---:|---:|---:|---:|
| 3400 / 384 | Baseline | 3 | 40 | 254 | 29.00 (timeout) | 95.04 |
| 3400 / 384 | Frozen candidate | 6 | 14 | 158 | 28.94 | 56.77 |
| 3401 / 448 | Baseline | 6 | 9 | 122 | 13.91 | 45.13 |
| 3401 / 448 | Frozen candidate | 6 | 2 | 106 | 16.14 | 38.30 |

Total: 9→12 kills, 49→16 misses, 376→264 decisions. Two episodes are a pilot,
not a significance claim; radii and seeds change together, so do not attribute
the difference between episodes solely to distance. The first candidate run
finishes barely before timeout. The second is 2.23 seconds slower in game time
despite fewer calls and less wall time. Camera direction reversals increase
37→76 and 10→42, respectively. Fine aiming oscillation remains a real failure.
No claim of universally faster acquisition or zero wasted shots is justified.

The held-trigger development ablation achieved the SAME 6 kills / 1 miss as
the pulse candidate, in 7.00 game seconds / 62 decisions / 23.08 wall seconds,
versus 9.63 / 54 / 21.47 with pulses. Thus the visual/aiming change is doing
important work; these data do NOT establish pulse firing as necessary. Its
reduced inference calls trade against game-time delay. The frozen validation
configuration was not changed after seeing this ablation.

Typical median model service time remains 323–329 ms; validation p95 334–350 ms.
Peak device-wide memory approximately 23.18 GiB (not exclusive model memory).
All four validation LMPs reproduced their kill counts without model inference.
Paired videos: `videos/aiming-v2-3400-paired.mp4` and `aiming-v2-3401-paired.mp4`.
Captions give FINAL totals, not live counters. Shorter completed episodes freeze
until the other side ends. Video is simulation time; physics pauses for model
inference. Full frame-by-frame videos and input PNGs remain in each raw folder.
Zoom is deterministic central cropping, not privileged target cropping.

The candidate is useful for this stationary benchmark, not yet promoted as a
general survival controller. Next targeted check: stabilize the final corrections
(e.g. shrink turn size after an aiming reversal), then use NEW seeds/conditions.
Do not tune repeatedly on the validation cases reported here. Moving targets
will require revisiting both the narrow crop and the 24-tick shot action.

## Reproduction

Scenario WADs and manifests are included under `configs/aim-probes` and
`configs/ring-aim-validation`. Their builder is `doom.ring_build`; the pinned
ACC setup is documented in `research/ring_search.md`. Use fresh output paths.
Inside the research container:

```bash
python -m eval.aim_probes --output results/aim-probes-fresh
python -m eval.frame_lab --corpus results/aim-probes-fresh --output results/raw/aim-lab-fresh --canvas 32
# Separate terminal; one phase at a time, sharing the loaded model:
python -m eval.queue_aiming results/raw/aim-lab-fresh development_frames
python -m eval.queue_aiming results/raw/aim-lab-fresh development_live
# Freeze selection before opening validation:
python -m eval.queue_aiming results/raw/aim-lab-fresh validation_frames
python -m eval.queue_aiming results/raw/aim-lab-fresh validation_live
```

The persistent worker releases memory after ten idle minutes or an output `STOP`
file. Versioned experiment definitions are in `configs/aiming_experiments.json`;
the recorded original run split development jobs differently but used the same
configurations. Raw report: `results/aiming-summary.json`. Unit suite: 23 passed.
