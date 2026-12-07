# Selection record — 2026-09-17

Status: final retained three-model set. All three have passed local load and sustained live control; see `results/acceptance.json`. Selection rationale below predates the measured comparisons.
Immutable model revisions and downloaded source filenames: `sources.json`.

| Candidate | Code/weights evidence | Decision path | Memory/selection |
|---|---|---|---|
| DiffusionGemma 26B A4B | Google Apache-2.0 model card; native installed Transformers/vLLM code; image/video encoder, bidirectional canvas decoder, shared encoder KV | Legal option logits at first canvas position; denoising budget sweep | Retain. 4B active does not mean 4B resident. Reuse NVIDIA NVFP4 cached checkpoint `2ea837236295d617ac27f8c17d61228081932c40` (~18 GB on disk); BF16 original cannot fit 32 GB GPU. |
| Dream-VLA-7B | Apache-2.0 model + training repo; Qwen2 vision tower, Dream diffusion language backbone, 7-DoF robot bins | Masked option slots; crucially use **shifted** logits, as official sampler does. Robot action bins are not Doom semantics. | Retain. Checkpoint tensor bytes 16,634,145,792 (~8.32B stored BF16 parameters including vision); measured native CUDA allocation about 15.55 GiB. |
| LLaDA-V | Public checkpoint; LLaVA-derived code and complete training pipeline; SigLIP2 tower and 8B LLaDA | Read logits **at** masked slots; reuse image embeddings within chunk denoising | Retain. Tensor bytes 16,867,789,888 (~8.43B BF16 stored parameters). Model card has no explicit weight license: do not infer it from code headers or base-model MIT license; redistribution permission unresolved. |
| LLaDA-o | Apache-2.0 card and code; BAGEL-style unified understanding/generation implementation | Packed multimodal understanding and length-adaptive masked text | Investigated, not retained for initial three-model set. Tensor bytes 30,948,904,896 (~28.82 GiB), before VAE, activations and KV. Official loader constructs both visual generation and understanding branches and defaults to 40 GiB/GPU. With ~30 GiB free, offload/quantization or a carefully verified understanding-only loader is required. This is a resource-based deferral, **not** evidence of a failed load. |

The brief permits 3–4 retained candidates. We retain A/B/C and preserve D's source review; no replacement is asserted. All three passed the live-loop gates. Measurements and limitations are in `final_report.md`; NVIDIA's quantization card also lists Gemma terms, which must be reviewed separately from Google's card metadata.

Recent alternatives checked: LaViDa-R1 (2026-02, arXiv:2602.14147), DreamActVLA (2026-06), MMaDA-VLA (2026), LaViDa-O (2025-09). These motivate reasoning-vs-control and asynchronous chunk comparisons but have not established a better low-latency local replacement from reviewed evidence. DreamVLA (NeurIPS 2025, without hyphen) is a distinct project from Dream-org/Dream-VLA-7B.

September follow-up: Dynin-Robotics is not yet code/weight-released; LLaDA-UI is
released but its BF16 resident footprint exceeds this run's practical budget
and its card omits licensing. These are concrete reasons not to replace a
working candidate merely because a newer paper appeared. Exact primary-source
pins and links are in research_log.md.

Environment: RTX 5090 32,607 MiB; 15 GiB host RAM; 4 GiB swap; ~330 GB initial disk space. Existing vLLM Docker image digest `sha256:31a59e7704a9c2fcd967b84f649442c7d8bd5884805c734dcdbb7b3794a822b3`; reports torch 2.13.0+cu130, Transformers 5.16.1, vLLM 0.28.1rc1.dev278+g73029d424. Dream code targets Transformers 4.51.3: use isolated legacy package path rather than downgrade vLLM dependencies.
