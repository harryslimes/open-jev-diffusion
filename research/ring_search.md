# Ring search benchmark v1

One fixed player, one immobile non-attacking target on a 320-unit circle. A kill
removes the corpse and immediately spawns the next target relative to the current
player angle. Six target bearings per episode: ±75°, ±120°, ±170°, shuffled with
an explicit Python seed and compiled into ACS. Every seed has left/right and
near-behind cases. FOV is 90°. Target health is one; pistol damage is sufficient
for a single hit. Room geometry and scripts are original project code; rendering
uses the ViZDoom-installed Freedoom assets, not proprietary Doom WADs.

Spawn/respawn is engine-side ACS, not a Python notification sent to the model.
The model sees only pixels with a fixed crosshair. Evaluation-only target
coordinates, labels and wave IDs never enter its prompt. Replays include engine
respawns. Relative bearings are matched across controllers, not absolute world
positions, because the latter depend on facing direction at each kill.

Ammo is implemented as a million-round starting reserve, not periodic refills or
the infinite-ammo cheat. It cannot run out within the test, and ammo subtraction
remains a reliable measurement of actual shots. Initial pistol raise gets 35
untimed ticks; the 2100-engine-tick episode limit includes this setup, leaving
about 59 seconds of measured control time. Doom pauses during model inference.

## Validation and controls

Runtime checks on every engine tick: player remains at origin and takes no
damage; exactly one live target exists; target stays at its spawn coordinates;
each new target starts outside the rendered view; radius is within 0.5 units
(engine trigonometric lookup rounding); hit events coincide with ammo decreases.
Failure aborts evaluation. Initial attempts v1/v2 failed the overly tight radius
tolerance; evidence remains in `results/ring-mechanics-v1.log` and `v2.log`.

- `oracle_search`: clockwise 30° while absent, privileged geometric aim when
  visible, shoot within 1°. This is a mechanics ceiling, NOT a pixels-only model
  competitor. It must complete all targets with valid accounting before trusting
  the benchmark.
- `blind_sweep`: continuous clockwise 6° turns with attack held. No perception,
  no target coordinates. Deliberately simple, potentially wasteful baseline.
- `gemma_search`: the frozen 560-token crosshair perception classifier; absent
  means clockwise 30°, left/right means 6° correction, aligned means shoot.
  Four engine ticks per action. No prompt tuning or search optimisation yet.

Each target records spawn, first engine-visible tick, kill/timeout, shots/hits,
total rotation and decision count. Each decision has its input PNG and raw model
scores. MP4s record each executed engine tick, unlike the earlier decision-frame
playbacks. Playback is simulation time, NOT measured inference speed. Each
episode also has an LMP replay and model/system metadata.

Initial seeds 3100–3102 are development validation, not an untouched held-out
performance claim. In this symmetric arena they mainly permute the same six
bearings, so their results are correlated and are not evidence of map diversity.

## Reproduction

Prebuilt scenario WADs and ACS sources are in `configs/ring/{seed}/` with hashes.
The compiler is only required to rebuild or add seeds. Model-free tests:

```bash
docker exec -w /workspace openjev-doom-research python3 -m eval.ring_benchmark --output results/raw/ring-mechanics-fresh
docker exec -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.ring_benchmark --output results/raw/ring-gemma-fresh --gemma
```

Add `--fast` to skip PNG/MP4 encoding while retaining per-decision telemetry and
engine replay. On seed 3100 this reproduced exactly the recorded-mode kills,
shots and rotation: oracle run 0.81 s versus 4.56 s, blind run 5.51 s versus
30.06 s. These are model-free episode wall times, not model inference times or
controlled isolated speed benchmarks (Gemma was loading concurrently).

To rebuild, clone https://github.com/ZDoom/acc at
`bdb9bc4d2c5aee7ca3ff8da985d73aaf83af0557`, build with CMake, then:

```bash
python -m doom.ring_build --output configs/ring --acc /path/to/acc/build/acc --includes /path/to/acc --seeds 3100 3101 3102
```

Research checked 2026-09-17: ViZDoom's
[custom environment documentation](https://vizdoom.farama.org/environments/creating_custom/)
and the bundled `defend_the_center.wad` SCRIPTS lump establish the supported
UDMF/ACS pattern. The [ACC source](https://github.com/ZDoom/acc) provided the
compiler and API declarations. Decision: use engine-side ACS rather than
unrecorded console-driven external respawns. Compiler license remains upstream;
no compiler binary or upstream source is vendored here.

## Initial measured results, 2026-09-17

| Controller | Kills / required | Misses | Completed episodes | Game seconds per episode, mean ± SD |
|---|---:|---:|---:|---:|
| Blind turn-and-fire | 14/18 | 420 | 1/3 | 57.65 ± 2.34 |
| Gemma perception + persistent search | 18/18 | 35 | 3/3 | 13.30 ± 1.57 |
| Privileged mechanics oracle | 18/18 | 0 | 3/3 | 8.83 ± 0.00 |

Gemma seeds 3100/3101/3102: misses 9/17/9, decisions 110/133/108, simulation
durations 12.54/15.11/12.26 s. Mean misses 11.67 ± 4.62 per six-target episode.
Mean target time to first visibility was 0.770 simulation seconds; mean time
from first visibility to kill was 1.448 s. All 18 acquisitions succeeded, but
shooting accuracy remains poor (18 hits from 53 rounds). The blind baseline is
deliberately unsophisticated and uses different turn sizes; this is not evidence
of a diffusion-model advantage over a competitive conventional controller.

Warm Gemma medians 325–328 ms, p95 335–338 ms; device-wide peak about 23.24 GiB.
Recorded episode wall times were 64.13/50.18/40.29 s; first episode includes a
cold JIT spike. Model loading (133 s plus warmup) is separate. The process shared
one model instance across the three episodes and exited afterward. Raw metadata
pins the model revision, quantization, deterministic backend and canvas size.

Model-free oracle runs with all-frame video cost roughly 4.5 s each. `--fast`
provides the subsecond mechanics test, NOT subsecond six-target Gemma inference.
All three Gemma LMPs were replayed without model inference and reproduced their
six kills (`results/raw/ring-gemma-v1/replay_check.json`). Replay checks track kill
count before end-of-demo resets, rather than relying on the cleared final state.
21 unit tests passed, in addition to per-tick live invariants and replay checks.

Evidence: `results/ring-summary.json`, `results/raw/ring-gemma-v1/`, and
`results/raw/ring-mechanics-v3/`. Videos for seeds 3100 and 3101 show six kills
each; the second deliberately exposes the higher 17-miss case. No selection or
fine-tuning used these results. The next useful experiments are smaller aiming
increments and shot gating on near-alignment frames, followed by new spawn seeds
and more diverse radii/backgrounds. This simple arena does not establish
performance against moving, attacking enemies or in real-time asynchronous play.
