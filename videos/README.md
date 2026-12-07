# Representative live episodes

GEPA/Sol completed run:

- [Best selected-policy held-out episode: 5 kills](gemma-gepa-best.mp4) — maximum-kill selection, not representative average; seed 501. Native replay verified.
- [Fixed seed 500: original vs GEPA-selected](gemma-gepa-seed-500.mp4)
- [Fixed seed 501: original vs GEPA-selected](gemma-gepa-seed-501.mp4)

Across ten held-out seeds, mean kills were 2.2 original / 2.3 selected: no
convincing improvement. [Full experiment notes](../research/gepa_status.md).

New aiming experiment (five matched seeds per condition; videos use predeclared seed 300):

- [Original vs aiming prompt](gemma-prompt-comparison.mp4)
- [Aiming prompt without vs with crosshair](gemma-crosshair-comparison.mp4)

These side-by-side clips label ended episodes and freeze their last frame.
See [results and caveats](../research/gemma_aiming.md): less firing did not produce
better overall gameplay. Both clips use simulation time, excluding inference pauses.

These are complete seed-100 episodes, not selected best-scoring clips. Playback
uses **simulation time**; use the adjacent JSONL/summary for inference latency.

- [Alex OpenJEV privileged-text baseline](../results/raw/openjev-combat/episode-100/gameplay.mp4)
- [Dream-VLA native masked slot](../results/raw/dream-direct-combat/episode-100/gameplay.mp4)
- [LLaDA-V upstream-vision native slot](../results/raw/llada-direct-three-scenarios/defend_the_center-100/gameplay.mp4)
- [DiffusionGemma one-step native canvas scores](../results/raw/gemma-direct-three-scenarios-sampling/defend_the_center-100/gameplay.mp4)
- [LLaDA-V four-slot/two-executed-action condition](../results/raw/evaluated-llada_v-ablations/chunk4-step1-100/gameplay.mp4)

Reserved-seed confirmation examples (seed 200, chosen before viewing outcomes):

- [Dream-VLA trained hidden head](../results/raw/confirmed-dream_vla-hidden-head/evaluation-200/gameplay.mp4)
- [LLaDA-V trained hidden head, unsuccessful](../results/raw/confirmed-llada_v-hidden-head/evaluation-200/gameplay.mp4)
- [Fixed-cycle control](../results/raw/fixed-cycle-confirmation/episode-200/gameplay.mp4)

The last condition always chose SHOOT, TURN_RIGHT in these exploratory episodes;
its higher score does not demonstrate visual planning. Each directory also has a
native `episode.lmp`, exact controls, frame hashes and full RGB observations.
All completed episodes, including failures in gameplay, remain in `results/raw`.
