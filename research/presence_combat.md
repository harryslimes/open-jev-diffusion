# Frozen presence/precision controller in stock combat

2026-09-17. Requested demonstration before any latency optimisation. Two
predeclared seeds, 3600 and 3601, on stock ViZDoom `defend_the_center`, with
moving, attacking enemies and finite pistol ammunition. No prompt tuning,
conditional gate caching, GEPA, or privileged model input. This is a combat
arena, not navigation or a Doom campaign map.

The ring controller is unchanged: full-frame binary presence check followed
by centre-crop precision readout when present; absent searches clockwise 30°;
aiming uses 6°/2° increments; shooting holds attack one tick then releases for
23 ticks. Neither stage receives game state or history. Note the underlying
policy metadata says absent=WAIT; the runner maps the `absent` classification
to 30° search, as the ring runner does. The versioned run plan and actual
controls in `steps.jsonl` specify this mapping.

| Seed | Kills | Shots | Misses | Decision median / p95 | Ending |
|---|---:|---:|---:|---|---|
| 3600 | 15 | 19 | 4 | 648 / 662 ms | Died after 24.91 simulated seconds |
| 3601 | 19 | 21 | 2 | 651 / 671 ms | Alive, 40 health at 30-second timeout |

Both native LMP demos independently replayed with matching kill counts.
Peak device-wide GPU memory was approximately 23.21 GiB, including other
device users. Model/revision, final state, probabilities, shot events, frames,
and raw decision timings are under `results/raw/presence-combat-v1`.
Cold inference warmup is recorded separately in `warmup.json`.

The MP4s record each executed engine tick at 35 fps with current decision
latency and kills overlaid. Physics pauses during inference: these are NOT
real-time response-speed demonstrations. The terminal tick may have no
renderable state, so a separate end card explicitly reports the final result;
the pre-terminal enemy image is not frozen as though the controller stalled.

This encouraging two-seed transfer test is not a paired comparison with the
old combat controller or evidence of a latency advantage. Death/damage remain
limitations, and there is no movement/dodging policy.

Reproduction in the existing pinned research container (use a fresh output):

```bash
docker exec -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.presence_combat --output results/raw/presence-combat-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.combat_replay_check results/raw/presence-combat-fresh
docker exec -w /workspace openjev-doom-research python3 -m pytest -q tests
```

Project tests: 27 passed. An initial unrestricted pytest command also collected
vendored upstream test suites and failed collection on their separate missing
or incompatible dependencies; it is not the project test command.
