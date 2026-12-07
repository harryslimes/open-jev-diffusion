# Audit fixes: combat-v3

This supersedes the kills-only GEPA experiment. It does not retroactively change
old results. The new experiment is explicitly finite-ammo pistol combat, not
a claim of general Doom navigation or real-time, unpaused control.

## Objective, measurement and checks

`configs/combat_objective_v3.json` is the shared objective source. Score is:

`2*kills + .01*effective_damage - .15*missed_rounds - .02*rounds_fired - .005*damage_taken`

There is an additional -3 penalty for no damage dealt. There is no survival-time
bonus to exploit by waiting. Effective damage is capped at hit count because the
two selected WAD scripts set targets to one HP; random pistol overkill should not
earn extra credit. These are declared engineering trade-offs, not learned or
universally optimal reward weights. Final promotion additionally requires no
material kill/health regression and lower waste in each scenario, plus a positive
paired score confidence interval. All component metrics remain visible.

Shot accounting advances Doom one tick at a time. Ammo consumption and HITCOUNT
must agree with hitscan pistol events. Unmatched hits or ammo increases fail
closed rather than silently inventing miss counts. PICKUP increases could hide
simultaneous firing. `defend_the_line` was rejected for this experiment after
inspection of its embedded ACS: it gives a Clip every tick. That makes ammo-loss
shot accounting invalid. `defend_the_center` and `basic` passed the instrumentation
checks. Their embedded WAD source, not model-generated labels, established weapon
and target assumptions. Native `basic` map exit can reset engine time; the new
runner records its own count of actually executed game ticks.

CPU tests exercised wait, stationary fire, fixed sweep and privileged scripted
aiming. The oracle uses labels only as an explicit upper-bound test; Gemma always
receives pixels and its own action history, never those labels. The oracle beat
wait/spam under the composite score. Six action options expose WAIT, small/large
left and right turns, and SHOOT. Small=6 degrees; large=30 degrees; both take four
ticks. Firing duration is separate. Delta direction was checked in engine and
corrected before model use. Videos reproduce variable action durations at 35 fps.

## Randomness and comparisons

`set_fixed_canvas` fixes the initial diffusion canvas to a reproducible seeded
random token, shared across requests in a noise replicate. This is an explicit
controlled-noise, one-step ablation, not untouched stock diffusion sampling.
The worker reapplies it both at request allocation and transition from image/text
prefill to denoising. Random sampling after the scored step is irrelevant only
if the preflight validates the legal-score readout. The search fails before
optimisation if repeat singleton/batched/reordered-frame action agreement fails.

Training and validation average two noise replicas, 11 and 29. Final evaluation
uses unseen noise seeds 47 and 83 and fresh world seeds. Separate seeds do not
imply statistically independent observations of the entire stochastic policy;
reporting averages replicas within world instances before confidence intervals.
The small number of noise seeds remains a limitation, not a general invariance
claim.

Two scenarios enter search and validation. Final tests include baseline/winner
in concurrency 4 and singleton mode, plus wait/shoot/sweep and blank-image
controls. Prompt-only and controls-only validation ablations are predeclared and
do not trigger test-set tuning. This distinguishes control changes from prompt
changes and checks whether images actually help. Failed promotion or visual
dependence tests must be reported, not suppressed.

## GEPA and Sol

Sol receives the objective specification, action semantics, full metric history,
per-seed outcomes, and GEPA accept/reject/validation events. Exploration is forced
to under-tested firing-duration/crosshair settings; refinement changes exactly
one field relative to its parent. GEPA still chooses parents, accepts mutations
and selects the validation winner. Scores average both model-noise replicates;
the evaluation budget counts actual episodes. Raw traces and model metadata are
preserved. Source hashes are recorded at launch.

Commands (fresh output directory required):

```bash
docker exec -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false -w /workspace openjev-doom-research python3 -m eval.gepa_combat_v3 --output results/raw/gepa-combat-next --budget 80 --concurrency 1 --moe-backend flashinfer_cutlass --deterministic-moe
node scripts/gepa_sol.mjs results/raw/gepa-combat-next --wait-for-protocol
# Report and matched videos are generated automatically on successful completion.
```

Sol uses the pinned Codex SDK and `gpt-5.6-sol` model through the existing login.
Sources checked: https://learn.chatgpt.com/docs/codex-sdk and
https://vizdoom.farama.org/api/cpp/enums/ (HITCOUNT, DAMAGECOUNT, delta buttons).

## Current execution status

Local instrumentation checks and all 16 unit tests passed. The first v3 GPU
preflight **failed**, so no new GEPA search episodes were run. Repeating the same
eight singleton inputs agreed on only 1/8 actions. A diagnostic-only rerun
(`results/raw/gepa-combat-v3-diagnostic/noise_preflight.json`) also failed, with
2/8 singleton agreement and maximum probability difference 0.651. Worker RPC
confirmed the fixed initial token (141209), two initializer calls per singleton,
shared model/sampler state, and one-step budget. Thus merely fixing the initial
canvas is **not sufficient**; the remaining nondeterminism/state discrepancy is
unresolved. Do not attribute all of it to concurrency, and do not bypass the
gate or claim the randomness fix is validated. Both failed runs unloaded the
model. Logs and failure traces are preserved in their output directories.

The approval reviewer refused to launch the Sol worker, twice, despite
the earlier user approval for this game-data transfer. The SDK process has not
run for v3. A renewed explicit approval for v3 game screenshots, controller
prompts and shot/evaluation metrics to Codex/OpenAI is required before launch.
Do not treat the absence of a Sol proposal as a search result.

User renewed explicit approval on 2026-09-17. The SDK Sol worker was subsequently
allowed to start for `results/raw/gepa-combat-v3-approved`, waiting for a protocol
and reflection request. This resolves the permission blocker, not the GPU
repeatability blocker. OpenAI Docs was used to recheck the existing SDK workflow.
Local input traces in `results/raw/gemma-noise-trace-v1` show matching prompt and
decode token IDs, embedding sums, zero self-conditioning, and fixed initial
canvas, yet differing scores. The next diagnostic isolates idle cache contents.

Follow-up diagnostics: clearing idle KV caches did not remove the variation
(`gemma-noise-trace-v2`). Layer traces (`gemma-noise-trace-v3`) show matching first
layer attention, MLP and router outputs but differing expert outputs and raw
model logits, upstream of our score readout. Shared RoPE/activation module hooks
are overwritten by later layers and must not be misread as first-layer failures.
The alternative `flashinfer_cutlass` backend produced exactly equal repeated
singleton scores on all eight preflight frames. Batch size 2 retained the same
argmax on those frames but changed probabilities; size 4 agreed on only half the
actions. Therefore merely changing backend does not establish batch invariance.

The installed FlashInfer `cutlass_fused_moe` API documents
`use_fused_finalize=False` as its deterministic alternative to atomic expert
accumulation. `--deterministic-moe --moe-backend flashinfer_cutlass` explicitly
selects this option in the project worker, with a fail-closed signature check and
model metadata. No changes to model weights or the objective are involved.
The full preflight still runs before optimisation. Sources inspected 2026-09-17:
https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/oracle/nvfp4.py
and installed FlashInfer 0.6.18 `fused_moe/core.py` and vLLM pinned source.

## Concurrency decision for the approved run

Deterministic-finalize size-4 checks still failed (5/8 argmax agreement). A
size-2-only rerun passed repeated singleton and repeated two-item decisions,
but reversing the pairs changed 1/8 choices; maximum score-probability difference
was 0.103. This is batch/order dependence, not proof of a remaining stochastic
singleton sampler. The unchanged action-consistency requirement therefore
excludes concurrency from this optimisation; no claim of batch-neutral inference
is made. The user was informed that this run sacrifices the hoped-for concurrency
speedup. Evidence: `gepa-combat-v3-approved` and
`gepa-combat-v3-approved-c2/noise_preflight.json`.

The fresh approved run is `results/raw/gepa-combat-v3-approved-c1`, with budget 80,
concurrency 1, `--moe-backend flashinfer_cutlass --deterministic-moe`. It must still
pass its own singleton/reordered preflight. Duplicate singleton final evaluations
are avoided, and report generation plus matched baseline/winner videos now run
automatically before `complete.json` is written. The failed-run SDK workers exit
without submitting reflection requests. The new SDK worker uses the user's
renewed explicit approval; no further approval is needed for this same payload.

At 13:22:53 UTC the approved singleton run passed its own eight-frame preflight:
repeat and reverse-order checks both had 100% action agreement and exactly zero
probability difference. Live search evaluations then began. Initial completed
episodes contain nonzero rounds, misses, hits and kills with consistent accounting;
the first episode's single missed round and zero damage scored -3.17. All 17 unit
tests passed. Search results and held-out conclusions remain pending; consult
`results/gepa-combat-v3-approved-c1.log` and the run's completion/failure markers.

The first genuine SDK Sol reflection completed successfully after 12 local
episodes (eight baseline validation, four training). Its rationale used observed
miss counts and baseline validation kills; the proposal respected the forced
four-tick/no-crosshair exploration pair and set a -0.8 shooting-logit bias. GEPA
began evaluating it. This confirms the updated feedback transfer and bounded
proposal path end-to-end, not that the proposed controller improves gameplay.
