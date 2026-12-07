# Gemma aiming prompt and crosshair test

Protocol fixed before results, 2026-09-17:

- Three conditions: original prompt; explicit aiming/ammunition prompt; same aiming instruction referring to a fixed crosshair.
- Five matched new seeds: 300–304, defend_the_center, pixels only.
- Same pinned NVFP4 Gemma model, one denoising step, eight ticks per action, one action executed. No training, extra state, target detection, or smaller turns.
- Crosshair: black-outlined white arms, open centre, at the fixed image centre. The model and recording receive the same modified pixels. Source pixels are not mutated; native engine replays do not contain the overlay.
- Compare kills, survival, net ammunition consumption, damage per ammunition consumed, and decision latency. Ammunition consumption is not a direct hit/miss measurement; firing animation/cooldown may extend across action boundaries.
- Videos use seed 300 in every condition, selected before seeing outcomes. Side-by-side clips use simulation time; an ended episode freezes and is labelled rather than replayed.
- This is a small exploratory comparison, not proof of generalisation or a calibrated firing detector. Five samples are insufficient for strong statistical claims.

Reproduction in the existing pinned research container:

```bash
docker exec -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.gemma_aim --output results/raw/gemma-aim-v1
docker exec -w /workspace openjev-doom-research python3 scripts/aim_videos.py
docker exec -w /workspace openjev-doom-research python3 -m eval.metrics --root results/raw/gemma-aim-v1 --output results/gemma-aim-aggregate.json
```

The output folder must be new. Raw frames, decisions, model metadata, native replays and complete videos are retained per episode.

## Results

All 15 episodes completed. Eight CPU tests passed. Results are in
`results/gemma-aim-aggregate.json`; raw evidence is in `results/raw/gemma-aim-v1`.

| Condition | Kills by seed 300–304 | Mean kills ± sample SD | Mean ammo consumed | Mean survival (s) | Median decision (ms) |
|---|---|---|---|---|---|
| Original | 1, 3, 3, 3, 1 | 2.2 ± 1.10 | 21.4 | 11.04 | 201.2 |
| Aiming prompt | 0, 1, 1, 0, 1 | 0.6 ± 0.55 | 1.6 | 9.11 | 199.8 |
| Aiming + crosshair | 1, 2, 0, 1, 1 | 1.0 ± 0.71 | 4.2 | 9.69 | 198.7 |

The intervention reduced ammunition consumption but overcorrected: both new
conditions killed fewer enemies and survived less long. Aggregate damage per
ammunition consumed was 0.98 / 4.38 / 2.38 respectively, but higher efficiency did
not translate into better survival. These are engine damage units per net ammo
drop, not hit rates. Crosshair versus aiming-only results are mixed by seed; the
small increase in mean kills does not establish a robust advantage.

The first predeclared seed is shown in both comparisons. No best-run selection:

- `videos/gemma-prompt-comparison.mp4`: original versus aiming instruction.
- `videos/gemma-crosshair-comparison.mp4`: aiming instruction without/with crosshair.

Conclusion: do not adopt the strict prompt as the default. A follow-up could
test finer turns and a less stringent alignment tolerance, separately, since
eight-tick turns may skip past the firing window. This is a hypothesis, not an
established diagnosis, and was not implemented in this experiment.
