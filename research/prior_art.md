# Design references

Accessed 2026-09-17. Claims here describe upstream work, not our measurements.

[AlexWortega/OpenJEV](https://huggingface.co/AlexWortega/openjev), revision `8c9db06441316f3fff7a68feb7da3fea79a5eff7`: Qwen3.5-4B sequence classifier with contradiction/entailment/neutral head, pooled at last non-padding token. Options are independent premise/hypothesis pairs; choose maximum entailment. A second frozen-latent MLP learns task actions. The supplied Doom runner uses visible-enemy **labels**, including offsets and sizes, as privileged text; three actions, 4 ticks, defend_the_center, 2100-tick timeout. Its score loop includes feature readout and device-to-host copies; reported mean latency is not a p95 or real-time guarantee. The card links pixel videos/results, but the fetched `code/doom.py` only implements text-state inference. We reproduce that supplied path explicitly. Original validation groups individual states, not episodes: our future training split must use episodes. Original video selects the best episode; our runner saves every episode.

[TheoLeeCJ/OpenJEV](https://github.com/TheoLeeCJ/openjev), commit `b4782a6c953f05c6255706d7a219f4e032af5b58`: frozen Qwen option-letter logit readout, with exact single-token/boundary validation, native KV prefix reuse and parallel suffixes. It does not use Alex's trained NLI head. Source inspected: core/direct/serial/shared scoring, method, compact-generation benchmark. Reuse requires identical state and compatible cache; a new game screenshot invalidates that assumption. We adopt conditional legal-action normalization, explicit synchronization and separate prompt/forward/end-to-end timing. Conditional probabilities are not calibrated confidence.

[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) establishes visual conditioning and receding-horizon action diffusion. Its continuous robot actions and imitation training are not evidence for zero-shot Doom competence; they motivate action-window datasets and execute-N/replan experiments.

[Dream-VLX](https://github.com/DreamLM/Dream-VLX), commit `a72fa4106eae97a923b531342fb692742809782f`, exposes diffusion token/logit hooks, cached image embeddings, action bins and robot normalization statistics. Those statistics cannot meaningfully denormalize Doom buttons. Reinterpret language option slots first, then learn a task head if needed.

[LLaDA-V](https://github.com/ML-GSAI/LLaDA-V), commit `f8b02ce04b09f4f271fe55a3652059a73bbc7a32`, provides image-to-embedding preparation and same-position masked logits. Fast-dLLM caches target longer generation; a single decision slot may instead benefit most from one forward pass. Inspecting the code is necessary because the HF auto-map references a model file absent from the checkpoint repo: load the actual LLaVA model class from the pinned code repository.

[LLaDA-o](https://github.com/ML-GSAI/LLaDA-o), commit `00b40b4123c730eaf765bba439f63dd1d453d152`, offers a reusable understanding wrapper but loads a unified model and VAE. We defer it for memory reasons (selection record).

[vLLM DiffusionGemma implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/diffusion_gemma.py) and [integration notes](https://vllm-project.github.io/2026/06/10/diffusion-gemma) expose canvas size, max denoising budget, cached conditioning and converged-step logprobs. Ordinary AR logits processors must not be assumed to constrain its custom sampler.

[ViZDoom](https://vizdoom.farama.org/) supplies reproducible scenarios and synchronous PLAYER mode. The game pauses during inference, so simulation policy Hz and achieved wall-clock Hz must be reported separately. [DoomVLM](https://github.com/Felliks/DoomVLM) is a recent practical VLM integration using generated tool calls; it motivates common controls but is not a decision-native baseline.

Additional current-source checks: [LaViDa-R1](https://arxiv.org/abs/2602.14147), [MMaDA-VLA](https://github.com/yliu-cs/MMaDA-VLA), [DreamActVLA](https://dream-act-vla.github.io/). These did not change the initial three-model selection; their reported robot/reasoning gains must not be transferred to Doom without experiments.
