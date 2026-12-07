# Reproduction guide and lab notes

This is the working lab README kept during the project. Commands assume the pinned
research container created by `scripts/bootstrap.sh`. Raw episode directories
(`results/raw/`) are not in the Git repository; rerun the commands to regenerate them.

Build-and-evaluate research in progress. Completion requires three diffusion
models actually running sustained live Doom episodes; source review and adapter
code alone do not count. See [research selection](../research/model_selection.md),
[source review](../research/prior_art.md), and [raw-derived results](../results/aggregate.json).

## Faster validated Gemma combat controller

The latest preset combines exact-shape language/vision CUDA graphs with bounded
presence-check reuse. Median action latency is 221–225 ms across three combat
seeds; the decision-weighted mean is 314 ms and episode p95 is 439–447 ms.
Every proposed shot still receives a fresh presence check (~440 ms total).
All 223 controls matched the always-verify reference: 19/3/5 kills and 2/4/2
misses. The two weaker episodes still ended in early death.
See [measurements and safeguards](../research/encoder_conditional_speed.md),
[best gameplay](../videos/gemma-fast-conditional-3601.mp4), and
[a weaker fresh seed](../videos/gemma-fast-conditional-3701.mp4). Physics pauses
during inference; videos show simulation time, not real-time decision speed.

**Real-time transfer is now tested:** the same three seeds scored 1/1/3 kills
instead of 19/3/5, and all died early. Median inference remained 225–235 ms,
but firing used screenshots 460–517 ms old. These
[real-time videos and measurements](../research/gemma_realtime.md) include the
thinking waits. Add `--realtime` to the command below to reproduce the
wall-clock-paced 35 Hz experiment; it does not pause physics for inference.

In the existing research container, use a fresh output directory:

```bash
docker exec -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.presence_combat --engine-config configs/models/gemma_fast_conditional.json --seeds 3601 3700 3701 --output results/raw/fast-combat-fresh
```

The previous always-verify preset remains `configs/models/gemma_fast_exact.json`;
see [earlier speed results and failures](../research/gemma_speed.md).
Omit `--engine-config` to reproduce the original eager engine. Do not enable
the experimental cuDNN vision backend: it ran faster but severely hurt aiming.

## Text-state Gemma with simultaneous controls

A separate Jev-inspired controller uses engine-derived visible-object reports
and bounded last-seen memory, then scores movement, turning and firing as
three batched finite-choice questions. Their outputs execute together. This
is **privileged text input**, not the pixel policy, which remains available.
The default includes a logged current-state shot veto, not automatic aiming.

The three real-time seeds produced 1/3/1 kills and zero misses over five rounds;
median full three-channel decision latency was 223–229 ms. The guard vetoed
39 of 45 shot proposals, so raw model firing judgement remains weak. See
[method, sources, failures and results](../research/gemma_text_joint.md),
[3-kill video](../videos/gemma-text-joint-3700.mp4) and
[1-kill video](../videos/gemma-text-joint-3701.mp4). These videos include thinking time.

```bash
docker exec -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.text_joint --output results/raw/text-joint-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.combat_replay_check results/raw/text-joint-fresh
docker exec -w /workspace openjev-doom-research python3 -m eval.text_joint_report results/raw/text-joint-fresh
```

Use a new output directory. `--paused` is available for timing ablations;
`--config configs/models/gemma_text_joint.json` disables the additional fresh
fire guard for explicit experiments. Currently tested on pistol combat, not
full-game navigation, weapon switching or item-management scenarios.

## Reproduce

Requires Linux/WSL2, NVIDIA GPU Docker access, approximately 32 GB VRAM and
80 GB spare disk for the three-model set. Tested host: RTX 5090, 15 GiB RAM.
Bootstrap uses a pinned existing vLLM image; fresh hosts may need to download it.
Set your cache directory explicitly:

```bash
DOOM_HF_CACHE=/absolute/path/to/huggingface bash scripts/bootstrap.sh
docker exec openjev-doom-research python3 -m unittest discover -s tests -v
docker exec openjev-doom-research python3 -m eval.run_episode \
  --policy oracle --observation privileged_labels --episodes 3 \
  --output results/raw/oracle-combat
docker exec openjev-doom-research python3 -m eval.run_episode \
  --policy openjev --observation privileged_labels --episodes 3 \
  --output results/raw/openjev-combat
```

Run each GPU model sequentially. Outputs must be new directories; no overwrite.
Dream-VLA and LLaDA-V need isolated Transformers 4.51.3; vLLM stays on the image's
native Transformers version:

```bash
docker exec -e PYTHONPATH=/opt/diffusion-legacy:/workspace openjev-doom-research \
  python3 -m eval.benchmark --policy dream_vla --episodes 3 --ticks 8 \
  --output results/raw/dream-three-scenarios
docker exec -e PYTHONPATH=/opt/diffusion-legacy:/workspace openjev-doom-research \
  python3 -m eval.benchmark --policy llada_v --episodes 3 --ticks 8 \
  --output results/raw/llada-three-scenarios
docker exec openjev-doom-research python3 -m eval.benchmark \
  --policy diffusiongemma --episodes 3 --ticks 8 \
  --output results/raw/gemma-three-scenarios
```

Each retained model has its own adapter. `--mode generate` uses text decoding;
`--mode direct` uses finite-action scores. Dream/LLaDA direct paths produce zero
answer tokens. vLLM DiffusionGemma emits a short internal canvas, whose legal-option
logprobs determine controls. It must not be described as zero tokens or an AR
logits-processor constraint. Use `--steps`, `--chunk`, `--execute`, `--ticks`, and
`--observation pixels_state` for ablations. A one-mask LLaDA/Dream decision is fully
resolved in one pass; repeated identical passes are not a meaningful denoising sweep.

## Adaptation

```bash
docker exec openjev-doom-research python3 -m training.collect
docker exec -e PYTHONPATH=/opt/diffusion-legacy:/workspace openjev-doom-research \
  python3 -m training.train_action_head --policy dream_vla --evaluate --output results/raw/dream-score-head
docker exec -e PYTHONPATH=/opt/diffusion-legacy:/workspace openjev-doom-research \
  python3 -m eval.run_episode --policy dream_vla --mode adapted \
  --head results/raw/dream-score-head/score_head.pt --episodes 3 \
  --output results/raw/dream-adapted
```

The initial small adaptation is a linear head over log action probabilities.
Training uses teacher episodes 0–5; validation uses 6–7; evaluation uses 100+.
The student receives pixels and bounded previous actions only. This is privileged
teacher imitation, explicitly labeled; original model scores remain in the logs.
Full backbone/LoRA training is not yet implemented or claimed.

For Dream/LLaDA, `--features hidden` trains a linear head on the frozen masked-slot
hidden representation instead of the three option scores. It uses the same
episode-disjoint data split and has no access to privileged student inputs.
`--evaluate` immediately runs seeds 100–102 and stores their full live artifacts
under the training output directory, avoiding another backbone load.

The exploratory matrix uses seeds 100–102. Final confirmation uses 200–202, with
a matched frozen-policy comparison. From the repository root, run sequentially:

```bash
python scripts/run_matrix.py --prefix reproduced --policies dream_vla llada_v --stages ablate adapt
python scripts/run_matrix.py --prefix reproduced --policies diffusiongemma --stages ablate adapt
python scripts/run_matrix.py --prefix confirmed --policies dream_vla llada_v --stages hidden
```

The hidden stage includes frozen/head confirmation and LLaDA's leading-line
generation check. `eval.ablate` defaults to the original **strict** whole-answer
parser for reproducing the initial format-failure experiment. Other runners
default to **leading**: a legal letter on its own first line may be followed by
prose. Both preserve the generated text and record the parser in model metadata;
neither scans arbitrary prose for incidental letters.

The fixed-cycle mechanism control (not a learned policy) runs without the GPU:

```bash
docker exec -e CUDA_VISIBLE_DEVICES= openjev-doom-research python3 -m eval.run_episode \
  --policy cycle --chunk 2 --execute 2 --ticks 4 --episodes 3 \
  --output results/raw/fixed-cycle
```

For LLaDA-V's lower-cost image condition, pass `--vision-mode pad` consistently
to both training and evaluation. The upstream any-resolution condition remains
the default. `python -m eval.ablate` runs the predeclared Dream/LLaDA control
ablations while keeping one model loaded. `python scripts/run_matrix.py` runs
the wider sequential matrix (potentially hours); training commands above are
separate stages.

`python -m eval.gemma_ablate --output results/raw/gemma-budget-sweep` reuses one
loaded Gemma backbone for the fixed-canvas step/state/frequency conditions.
Only the step budget changes between idle requests; canvas size and stability
buffers remain fixed. Generation and different chunk sizes require separate loads.

## Evidence and timing

Every episode saves `steps.jsonl`, PNG observations, `summary.json`, native `.lmp`
replay, and MP4. Videos play at **simulation time**; they do not prove real-time
inference. ViZDoom PLAYER mode pauses while the policy runs. Logs record synchronized
decision latency, episode-first-action time, simulation ticks and achieved wall-clock Hz.
Model load time is separate. Runs with an offline smoke test are already warmed
before the first live action; their first-action time is not cold process startup.
Device-wide sampled VRAM includes vLLM child workers; PyTorch's caller-only peak
does not. Earliest baseline/Dream runs predate the device-wide sampler but include
valid in-process CUDA peaks. No other GPU workload should run during comparisons.

```bash
docker exec openjev-doom-research python3 -m eval.metrics
docker exec openjev-doom-research python3 -m eval.verify_evidence
docker exec openjev-doom-research python3 -m eval.acceptance
```

Bootstrap fetches pinned upstream sources into ignored `external/`; weights use
the HF cache. Raw episodes are ignored by Git because they include many frames,
but remain on disk. Aggregate results and evidence manifests are separate.

## Licenses and assets

Upstream code and weights retain their own licenses. Alex OpenJEV is MIT; Theo
OpenJEV is MIT; Dream-VLA and Google DiffusionGemma cards specify Apache-2.0.
The NVIDIA quantization card also lists Gemma terms: consult that exact card.
LLaDA-V's weight license is not stated on its current card; do not infer a grant
from its code or base-model license or redistribute weights. LLaDA-o is deferred.
ViZDoom ships example scenarios; this project does not distribute commercial
Doom WADs. The tested package includes `freedoom1.wad` and `freedoom2.wad`.
Use only licensed or freely supplied engine assets.

## GEPA/Sol optimisation and concurrency

The completed first GEPA search, its best-episode video, and limitations are in
[research/gepa_status.md](../research/gepa_status.md). The highest-kill held-out
episode scored **5 kills**; aggregate performance was **2.3 versus 2.2 kills**
over ten matched seeds, not a convincing improvement.

The updated search supplies actual train/validation outcomes and GEPA selection
events to Sol, alternates exploration/refinement, and supports shared-model
batching. No held-out test outcomes enter reflection. Install `npm ci`, then
use two terminals after the pinned Docker environment is ready:

```bash
docker exec -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.gepa_doom --output results/raw/gepa-next --budget 48 --concurrency 1
# Wait until the reflection directory exists; adjust UID/GID for your machine.
docker exec openjev-doom-research chown -R 1000:1000 /workspace/results/raw/gepa-next/reflection
docker exec openjev-doom-research mkdir -p /workspace/results/raw/gepa-next/sol
docker exec openjev-doom-research chown 1000:1000 /workspace/results/raw/gepa-next/sol
node scripts/gepa_sol.mjs results/raw/gepa-next
```

Codex SDK uses `gpt-5.6-sol` through your Codex login and sends sampled Doom
screenshots/evaluation traces to OpenAI. This was explicitly approved for this
project. `DOOM_CODEX_PATH` can override the local CLI executable path.
Concurrency is opt-in (`1`, `2`, `4`); fixed game ticks preserve simulated control
timing, but do not preserve wall-clock response latency. New default seed splits
are 600–605 / 650–654 / 700–709. Use a new output directory for every search.
Batching is not behaviourally certified: the pilot increased aggregate decision
throughput by 1.10× / 1.48× at concurrency 2 / 4 but increased latency and reduced
kills on four seeds. Keep singleton confirmation for any batch-selected policy.

## Fast search-and-kill arena

The [ring benchmark](../research/ring_search.md) repeatedly spawns one harmless,
stationary target outside the player's view after each kill. It separates search
time, aiming time and wasted shots, with engine-verified hidden spawns. Run
`python -m eval.ring_benchmark --output results/raw/ring-new --fast` inside the
research container for inexpensive mechanics controls; add `--gemma` for the
pixel-only Gemma search/aim controller. Omit `--fast` to save per-tick gameplay
videos and observation frames. Each run needs a fresh output directory.
