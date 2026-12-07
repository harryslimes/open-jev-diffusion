# Integration failures and limitations

## DiffusionGemma / WSL startup, 2026-09-17

Initial run: `results/raw/gemma-direct-three-scenarios/failure.txt`.
The engine failed in `vllm/v1/worker/gpu/buffer_utils.py`, `UvaBuffer.__init__`,
with `RuntimeError: UVA is not available`, before model weights were loaded.
The pinned vLLM image's CUDA platform enables pinned memory on recent WSL2 only
when `VLLM_WSL2_ENABLE_PIN_MEMORY=1`. The model requires its V2 runner.

Read the installed `vllm/platforms/cuda.py` guard, then explicitly tested pinned
CPU memory exposed as a CUDA tensor: GPU arithmetic and a subsequent CPU mutation
both agreed with expected values. Probe passed on this host. The adapter now sets
the supported environment option; no existing embedding container was patched.
Retry artifacts use a separate `-wsl` directory. Failure evidence is preserved.

The WSL-enabled retry loaded weights (18.19 GiB model allocation, 135.45 seconds),
then failed in the borrowed Gemma4 image encoder method because the DiffusionGemma
constructor omitted `_enable_mm_lora`. The project-local `DoomGPUWorker` supplies
the missing false flag after load; this run has no multimodal LoRA. Upstream
site-packages and existing containers remain unchanged. Subsequent runtime output
is captured under `results/runtime-*.log`.

## Preliminary policy failures

After vision warm-up, the third Gemma attempt rejected function-valued worker RPC
under vLLM's default serialization restrictions. The dedicated worker now exposes
a named method, so no insecure pickle-serialization setting is needed. The error
is preserved in `results/runtime-gemma-worker.log`; retry uses a fresh directory.

The named-RPC retry reached inference validation, which rejected AR-style
`temperature=0`. Reading `_validate_diffusion` confirmed that this implementation
uses its internal denoising temperature schedule and accepts only the default
request temperature. The adapter omits that argument. It also does not claim
support for `allowed_token_ids` or grammar constraints, which the same code rejects.
The failure is preserved in `results/runtime-gemma-rpc.log`.

- Alex zero-shot NLI: repeated shooting; one kill in each of three combat episodes.
- Dream-VLA zero-shot action letters: legal live controls, but only 2/0/0 kills.
- LLaDA-V zero-shot: one kill in each combat episode; all three maze episodes
  timed out; corridor episodes ended in death after very few decisions.
- Native action validity is not task understanding. Adaptation and observation
  budget experiments must be evaluated separately from integration success.

## Scope limits

### Gemma budget override did not configure the custom sampler

The first multi-budget sweep completed three one-step combat episodes, then the
four-step transition failed the worker's stability-window check. Inspection showed
`ModelConfig.try_get_generation_config()` returns the checkpoint config without
`override_generation_config`; only `get_diff_sampling_param()` applies that override.
The custom diffusion state uses the former. Thus the requested window in early
metadata was not the actual window. One-step measurements remain valid because
their hard maximum is one; no multi-step result from this failed sweep is claimed.

The dedicated worker now explicitly allocates the stability-history buffer and sets
the actual threshold/max-step fields between idle requests. Returned effective
values and buffer shapes are recorded as `worker_budget`; a CPU unit test checks
the allocation and budget guard. Error evidence remains under
`results/raw/evaluated-diffusiongemma-budgets`. Subsequent runs use new directories.

### LLaDA prompt-loader overhead and revision bypass

Fine-grained timings found ~355 ms in prompt construction, versus ~6 ms image
transformation and ~13 ms visual embedding. `Conversation.get_prompt` lazily calls
`AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-V')` when its tokenizer is absent.
Copying the empty template per decision repeated that load and bypassed our explicit
tokenizer revision. The optimized adapter binds its already-loaded, pinned tokenizer
on each lightweight conversation copy. Prompt/token parity checks cover all three
scenario prompts; results are in `results/llada_prompt_parity.json`. Earlier latency
results remain preserved and labelled unoptimized; they are not intrinsic LLaDA costs.

### Dream-VLA generated-answer mismatch

The first generated-answer ablation (16 tokens, four diffusion passes, combat seed
100) produced robotics tokens such as `<|action_128|>` and `<|action_0|>` rather than
the requested option letters on all 107 decisions. The adapter logged each parse
failure and used frozen native letter scores, adding a fifth forward pass. Its
gameplay therefore measures the explicit fallback, not a successful generated
Doom-letter policy. This is consistent with a robotics-specialized decoder; it
does not show that the model cannot encode useful visual/control information.
Raw evidence: `results/raw/evaluated-dream_vla-ablations/generate-4steps-100/steps.jsonl`.

The reproduced OpenJEV text path sees privileged enemy labels. Pixels-only
diffusion runs cannot support a controlled architecture-quality claim against
that baseline. Their latency also differs in precision, visual token budget,
and inference stack. The current baseline is not a claim about the fastest
possible conventional-model implementation.
