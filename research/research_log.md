# Research and execution log

## 2026-09-17: Jev-inspired text-state compound controls

Reviewed the official TypeSafe Jev launch Doom section at
https://typesafe.ai/blog/introducing-system-one-models-and-jev and ViZDoom's
https://vizdoom.farama.org/api/python/game_state/ (accessed 2026-09-17).
Re-read pinned Alex Doom renderer and Theo direct-option interface. Decision:
add a separate privileged visible-label text condition with bounded memory and
three batched finite-choice diffusion readouts (move/turn/fire), preserving the
pixels controller. Sources, revisions, limitations and reproduction are in
`gemma_text_joint.md`. No proprietary Jev implementation is claimed.

2026-09-17 (UTC; source pins in sources.json)

- Fetched all text/code/config/results sources for five HF repos, excluding weights and tokenizer bulk. Retrieved official GitHub model implementations and Theo OpenJEV.
- Read Alex Doom control, NLI model wrapper, model card and Doom result artifact; read Theo direct/shared/serial scoring, input validation, methodology and generation benchmark. Decision: preserve distinct baselines and privileged-input labels.
- Queried current HF/GitHub/arXiv sources for diffusion VLM/VLA, Doom VLM, diffusion policy, LaViDa-R1 and 2026 robotics developments. See prior_art.md for URLs and selection.md for consequences.
- Host GPU initially invisible inside sandbox; approved host diagnostic confirmed RTX 5090. User requested memory freed: stopped two unrelated local GPU services, preserving both containers. Restart with `docker start` when research GPU is released.
- Inspected available images and cache at user's direction. Created `openjev-doom-research` using existing image digest recorded in model_selection.md. No existing application container was modified.
- Native code review: Dream sampler shifts logits right; LLaDA-V uses same-position masks; DiffusionGemma uses random full-vocabulary canvas plus self-conditioning, not a LLaDA mask token. Separate adapters required.
- LLaDA-o tensor payload nearly fills available GPU before activations; defer as fourth slot with explicit evidence, retain three candidates.
- Installed ViZDoom 1.3.0, imageio 2.37.4, imageio-ffmpeg 0.6.0. Three actual oracle combat episodes completed, seeds 100–102, with per-step PNG, JSONL, MP4 and LMP. These are infrastructure tests, not model results.
- Additional September search found [Dynin-Robotics](https://github.com/AIDASLab/Dynin-Robotics), HEAD `c0df03327a05d2e91ecc7434778b7a4abb52a538`: repository explicitly says code/model will be released soon. Not eligible as a locally runnable replacement. [LLaDA-UI](https://huggingface.co/inclusionAI/LLaDA-UI), revision `f9a59c1945fc4de68f4bd667b49001cba4a1d954`: genuine screenshot/action diffusion model, but ~32 GB BF16 checkpoint plus visual/runtime memory, and no explicit card license. Its patched SGLang stack is not stock SGLang. Keep as a future fourth-slot option after a verified quantization path; do not silently add it to this experiment. [LLaDA2.2-mini](https://huggingface.co/inclusionAI/LLaDA2.2-mini) is text-only and would need privileged text or new visual adaptation.
- OpenJEV NLI completed seeds 100–102: one kill each. Dream-VLA native shifted-slot path completed the same three seeds with pixels only: kills 2/0/0, median ~58 ms. LLaDA-V completed initial combat episodes, one kill each, median ~760 ms with upstream any-resolution image tiling. These are live results, not offline substitutes. Raw directories preserve cold-start latency and videos.
# Live integration update — 2026-09-17

The cached NVIDIA DiffusionGemma NVFP4 checkpoint completed its first live combat
episode after the documented pinned-vLLM compatibility repairs. Seed 100: 47
decisions, two kills, 382 Doom ticks, median synchronized decision latency
200.75 ms. Native replay reproduced terminal health/kills/deaths. Artifacts:
`results/raw/gemma-direct-three-scenarios-sampling/defend_the_center-100`.
This establishes sustained live inference/control for all three retained models;
it does not establish gameplay quality or a diffusion advantage.

Installed sampler code also establishes that per-request temperature, seed,
allowed-token constraints and grammar decoding are unsupported in this diffusion
path. Our worker reads legal-option scores without modifying the unconstrained
denoising canvas. The fixed-budget sweep keeps its stability buffer larger than
every tested budget and changes the step count only between idle requests.

## Confirmation plan (declared before any seed-200 run)

Seeds 0–5 train heads; 6–7 select head weights by validation loss. Seeds 100–102
are held out from fitting but have informed exploratory engineering choices.
Reserve **200–202** for a final frozen-versus-adapted combat comparison: Dream and
LLaDA use the frozen masked-slot hidden head; Gemma uses the score head (worker
hidden states are not exposed). All use one action, four ticks, one native pass,
pixels only; LLaDA uses padded vision. No choice will be retuned using these final
episodes. This is a small confirmation set, not a held-out-map study. The optional
LLaDA leading-line parser comparison remains on exploratory seeds 100–102.

The LLaDA four-slot/one-pass/two-executed-action condition achieved five kills on
each exploratory seed, but all **182/182** chosen decision pairs were SHOOT, TURN_RIGHT.
Add a fixed-cycle mechanism control on the same seeds. This tests whether the
apparent chunk benefit needs visual inference at all; it is not a learned model.

Fixed-cycle runs completed: kills 5/5/5, exactly matching LLaDA's terminal health,
position, angle and ticks for each corresponding seed. Evidence under
`results/raw/fixed-cycle`. This rules out a need for model inference to obtain
that particular exploratory chunk result. The CPU control ran while another
model loaded; its device-wide NVML numbers are explicitly not attributed to it.
## Bounded Gemma KV allocation

Later Gemma runs bound KV cache to 1 GiB using the pinned LLM API's
`kv_cache_memory_bytes`. The initial 85%-utilization policy allocated over 8 GiB
for a single sequence capped at 2048 tokens. The change provides headroom for
32-token canvases and is separately recorded in model metadata; initial memory
measurements are preserved, not relabelled as minimum requirements.
