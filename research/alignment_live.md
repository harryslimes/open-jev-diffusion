# Frozen alignment controller: live transfer test

Run: `results/raw/alignment-live-v1`. This is a bounded transfer test, not GEPA.
Three seeds (2200–2202) each in basic and defend_the_center, with a paired direct
control and perception controller. Neither receives state/history or labels.
Both see the fixed crosshair and 560 image tokens, use one denoising step on a
32-position canvas, identical noise seed 11, deterministic CUTLASS and serial
inference. Prompts match the frame tests. No shoot bias is applied.

The perception mapping is frozen: absent → WAIT, left/right → corresponding
6-degree turn, aligned → SHOOT. Direct control also has 30-degree turns. This
action-space difference is intrinsic to this controller comparison and should
not be mistaken for an architecture comparison. Shoot and other actions last
four game ticks. There is no post-result tuning in this run.

Doom pauses during inference. The MP4 timebase is simulation time (35 Hz), with
the decision frame repeated for the executed ticks, not real-time inference
speed or a capture of every intermediate rendered engine frame. Actual Doom
LMP replays, decision frames, per-tick shot accounting and model probabilities
are retained for every episode. This validates live feedback, not robustness
to asynchronous stale observations. Persistent WAIT and turn overshoot are
known possible transfer failures, intentionally not hidden by new heuristics.

Reproduction in the existing pinned research container:

```bash
docker exec -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.alignment_live --output results/raw/alignment-live-fresh
```

Use a new output directory. The runner records its plan before loading weights,
saves each completed episode immediately, then writes aggregate means and
sample standard deviations. Three seeds per scenario are a small diagnostic
sample, not a definitive performance estimate.

## Results (completed 2026-09-17)

All 12 episodes completed with model decisions driving real controls and no
shot-attribution errors. No controller changes were made during the run.

| Scenario | Controller | Mean kills ± sample SD | Total missed rounds | Mean misses ± sample SD |
|---|---|---:|---:|---:|
| Basic | Direct | 1.00 ± 0.00 | 22 | 7.33 ± 9.45 |
| Basic | Alignment | 1.00 ± 0.00 | 3 | 1.00 ± 1.00 |
| Defend center | Direct | 1.33 ± 0.58 | 9 | 3.00 ± 1.73 |
| Defend center | Alignment | 1.33 ± 0.58 | 13 | 4.33 ± 2.08 |

Basic alignment miss counts were [0,2,1], versus [0,18,4] for direct control.
Both killed all three basic targets. Center kills were [1,1,2] for both, with
alignment misses [2,6,5] versus direct [2,2,5]. All center episodes ended in
death. This is an aiming improvement on the simple scenario, not a general
gameplay improvement or grounds to promote the controller as the new best.

Typical episode median decision latency was 324–345 ms including prompt/image
preparation; warm p95 was about 335–341 ms. The first direct-control episode
incurred a roughly 23-second cold compilation outlier; its p95 was 20.8 seconds
and must not be described as warm latency. Peak device-wide VRAM was about
23.35 GiB, including other device users, not isolated model allocation.

Inspection of center seed 2200 showed 48 WAIT decisions among 59 alignment
decisions, with an empty forward view while threats approached elsewhere.
Both controllers lack useful search behavior here. The frozen absent→WAIT
mapping is insufficient; static alignment accuracy alone cannot solve survival.
The residual live misses also require moving/near-alignment frame tests, rather
than assuming all non-hits are caused by latency (physics was paused).

Paired videos use seed 2201: basic intentionally illustrates the largest aiming
improvement (18→2 misses); center illustrates regression (2→6 misses). Each side
gets one kill. They are explanatory examples, not the aggregate comparison.
Captions show final totals; a completed shorter episode freezes until clip end.
Files: `videos/alignment-live-basic-paired.mp4` and
`videos/alignment-live-defend_the_center-paired.mp4`. Original unedited episode
videos and engine replays remain in the raw results directory.

Next justified experiment: explicitly add search when no enemy is visible,
validate it on an extended frame/short-sequence set, then compare on new paired
seeds. Do not resume broad GEPA optimisation until that control failure and
remaining aiming errors have targeted checks. Unit suite: 20 tests passed.
