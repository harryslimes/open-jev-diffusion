# GEPA + Codex SDK status

2026-09-17: implemented a real GEPA adapter in `eval/gepa_doom.py`, pinned to
GEPA commit `15ee314f9c7d34ec153b809d401f42f55c4dcd76`. Search objective is live
episode kills, with train 400–405, validation 450–454, held-out test 500–509.

Per user request, reflection is implemented in `scripts/gepa_sol.mjs` using
`@openai/codex-sdk` 0.154.0 and model `gpt-5.6-sol`, high reasoning, read-only
sandbox. It submits only evaluation feedback, bounded controller configuration,
prior proposals, and up to nine sampled training screenshots per reflection.
It does not send credentials or request repository edits. All proposals must
pass schema validation; GEPA, not the Sol agent, accepts/selects candidates.

Official documentation checked:

- https://learn.chatgpt.com/docs/codex-sdk
- https://developers.openai.com/api/docs/models/gpt-5.6-sol
- https://github.com/gepa-ai/gepa (source inspected locally)

SDK installation and JavaScript syntax check passed. Existing Codex login is
available. The automatic approval reviewer blocked launching the worker because
it would send project traces/screenshots to Codex/OpenAI. No SDK inference was
run. Explicit approval for that transfer is required before retrying.

The initial Gemma process was stopped during model loading to release GPU
memory; no GEPA reflection or gameplay results exist for this run. The partial
folder/log is preserved. Use a new output folder when authorised to restart.

## Approved restart

The user explicitly approved the transfer in the next message. Restarted as
`results/raw/gepa-gemma-sol-v1`, with an unchanged data split and 48 metric-call
budget. `scripts/gepa_sol.mjs` serves requests automatically; the primary coding
agent supplies no proposal text. SDK uses the existing ChatGPT login. A separate
read-only Sol thread handles each proposal, receiving prior proposal summaries
and the current GEPA-selected parent's training feedback (not held-out results).
Model, SDK version, thread ID, token usage, rationale and elapsed time are saved
in `results/gepa-sol/request-XX-result.json`.

Reproduction after installing the pinned Docker environment and GEPA source:

```bash
npm ci --ignore-scripts
docker exec -w /workspace openjev-doom-research uv pip install --system --no-deps /workspace/external/gepa
docker exec -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.gepa_doom --output results/raw/gepa-gemma-sol-v1
# In another terminal, once the reflection directory exists:
docker exec openjev-doom-research chown 1000:1000 /workspace/results/raw/gepa-gemma-sol-v1/reflection
node scripts/gepa_sol.mjs results/raw/gepa-gemma-sol-v1
# After held-out evaluations finish:
docker exec -w /workspace openjev-doom-research python3 scripts/gepa_report.py --root results/raw/gepa-gemma-sol-v1
```

Use a new output directory for another run. Set `DOOM_CODEX_PATH` if the local
Codex executable differs. Node 18+ and a Codex login/model entitlement are required.
The Sol worker exits once search is finished; held-out evaluation continues with
no feedback to Sol. Video seeds are 500 and 501, fixed before evaluation.

The first authorised run exposed an adapter contract error: this GEPA revision
directly accesses `adapter.propose_new_texts`, requiring an explicit `None` when
using the separate callback. Fixed and verified with a CPU optimisation smoke
test that exercised callback, acceptance, validation and selection. Preserved
the failed v1 log; it produced no Sol proposals. Active corrected run is
`gepa-gemma-sol-v2` (substitute v2 in the commands above). A separate SDK
connectivity check with `gpt-5.6-sol` succeeded before restarting optimisation.

## Completed v2 result

50 search evaluations (GEPA completed its current batch past the nominal 48),
five Sol proposals, three accepted mutations, then 20 held-out evaluations.
Best validation average 2.8 versus 2.0 original. Held-out average 2.3 versus 2.2;
paired mean difference +0.1 kills, episode-pair bootstrap 95% interval [-0.8,1.0].
No convincing improvement. Mean survival decreased from 11.16 to 10.83 game
seconds. The selected controller uses four ticks, crosshair, firing log-score
bias -0.2, and the prompt in `frozen_winner.json`.

User-requested best-episode video: `videos/gemma-gepa-best.mp4`, seed 501,
five kills. This is explicitly selected by maximum held-out kills, not a typical
performance estimate. Native replay terminal health, kills and deaths verified.
The original policy also scored five kills on that seed. Fixed-seed side-by-side
comparisons remain in `videos/gemma-gepa-seed-500.mp4` and `...-501.mp4`.

## Implemented improvements after v2

- `evaluation_outcomes.jsonl` stores all train/validation scores with candidate,
  seed and split; `selection_events.jsonl` records GEPA accept/reject/full-validation
  events. Summaries of both now enter every Sol reflection. Held-out rows are
  explicitly excluded. Repeated seed results are labelled repeated measurements.
- Alternate exploration and refinement. Exploration must choose a least-tested
  timing/crosshair pair; Sol still chooses prompt and firing bias. Refinement is
  unrestricted within the bounded schema. Exact duplicates are rejected and the
  SDK can request a correction. The primary agent does not author proposals.
- SDK outputs are isolated inside each run's `sol/` folder, preventing unrelated
  search histories contaminating a new run. Requests/responses publish atomically.
- Batched native scoring and cooperative live environments support concurrency
  1/2/4 with a single model copy. Each episode keeps its own state/history; game
  ticks remain fixed. Latency is the full batch service time, not divided by the
  number of requests. Concurrency is a separate aggregation dimension.
- New default splits 600–605 / 650–654 / 700–709 avoid previously evaluated test
  seeds. `--concurrency` defaults to 1 pending measured batching results.

Batch diagnostic: `python3 -m eval.gemma_batch_benchmark --output results/raw/gemma-batch-v1`.
This evaluates identical recorded training frames and four fresh live seeds
800–803 at each concurrency. The duplicate batch-1 measurement measures native
run-to-run score variation before attributing differences to batching.

## Improvement verification and batching results

The updated SDK reflection smoke succeeded with real search-only feedback from
v2. Sol cited validation means 2.0 / 2.8 / 1.2 and obeyed the required new
four-tick/no-crosshair exploration condition. Its generated proposal and rationale
are in `results/gepa-feedback-smoke/sol/`; it was not represented as a tested
gameplay improvement. All 13 CPU tests pass, including input/output association,
bounded schemas, train/test separation and exploration coverage.

All 12 batching diagnostic episodes completed and passed artifact verification.
Each batch setting ran seeds 800–803 with eight ticks per action and one shared
max-sequences=4 engine. No privileged observations or latency-adjusted game ticks.

| Concurrent games | Decisions/s | Relative decision throughput | Mean episode-median latency | Kills by seed | Episodes/min |
|---|---|---|---|---|---|
| 1 | 4.13 | 1.00× | 200 ms | 3,1,2,2 | 4.96 |
| 2 | 4.55 | 1.10× | 346 ms | 0,1,3,1 | 7.09 |
| 4 | 6.14 | 1.48× | 442 ms | 0,1,1,0 | 10.02 |

The apparent 2.02× episodes/minute gain at concurrency 4 partly reflects shorter,
poorer episodes; it must not be reported as a 2× inference speedup. Peak sampled
device memory was about 27.8 GiB with the shared four-sequence engine. All game
instances were genuinely live; per-episode observations, histories, recordings,
ticks and controls were separate. Full-batch latency is reported, not amortised
latency. The first-use offline timing includes JIT compilation for new shapes;
use the warmed live results for throughput, with their small-sample caveats.

Identical-frame action argmax agreement was only 56.25% on the second singleton
pass versus the first; batches 2 and 4 agreed 62.5% and 50%. Thus the one-step
diffusion policy is already variable without batching. These small tests do not
establish distributional equivalence, and the live kill drop merits further
investigation before using batching to select a production singleton policy.
Concurrency remains opt-in; default is 1. No claim of latency-free concurrency.

The first full search using improved feedback/diversity has not been run yet.
These changes were integration-tested, not claimed to improve kills. Future
batch-optimised candidates should receive independent singleton confirmation.
