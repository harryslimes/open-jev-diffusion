// Codex SDK reflection worker for the real GEPA custom-proposer interface.
import { Codex } from '@openai/codex-sdk';
import { readFile, writeFile, readdir, mkdir, rename, access } from 'node:fs/promises';
import path from 'node:path';

const root=path.resolve(process.argv[2] ?? 'results/raw/gepa-gemma-v1');
const requests=path.join(root,'reflection');
const exists=async p=>access(p).then(()=>true,()=>false);
if(process.argv.includes('--wait-for-protocol')) {
  const deadline=Date.now()+1800000;
  while(!(await exists(path.join(root,'protocol.json')))) {
    if(Date.now()>deadline)throw new Error('Timed out waiting for local GEPA preflight launch');
    await new Promise(r=>setTimeout(r,2000));
  }
}
const protocol=JSON.parse(await readFile(path.join(root,'protocol.json'),'utf8'));
const audited=protocol.version===3;
const output=path.join(root,'sol');
await mkdir(output,{recursive:true});
const schema={type:'object',additionalProperties:false,required:['rationale','prompt','ticks','crosshair','shoot_bias'],properties:{
  rationale:{type:'string'},prompt:{type:'string'},ticks:{type:'integer',enum:[2,4,8,16]},
  crosshair:{type:'boolean'},shoot_bias:{type:'number'}}};
const codex=new Codex({codexPathOverride:process.env.DOOM_CODEX_PATH ?? 'codex'});
let completed=0;
while (!(await exists(path.join(root,'search_result.json')))) {
  if(await exists(path.join(root,'failure.txt')))throw new Error('Local GEPA runner failed; stopping Sol worker');
  const files=(await readdir(requests)).filter(n=>/^request-\d+\.json$/.test(n)).sort();
  for (const name of files) {
    const response=path.join(requests,name.replace('request','response'));
    if (await exists(response)) continue;
    const request=JSON.parse(await readFile(path.join(requests,name),'utf8'));
    const prior=[];
    for (const f of (await readdir(output)).filter(f=>f.endsWith('-result.json')).sort())
      prior.push(JSON.parse(await readFile(path.join(output,f),'utf8')));
    const thread=codex.startThread({model:'gpt-5.6-sol',modelReasoningEffort:'high',
      sandboxMode:'read-only',approvalPolicy:'never',webSearchMode:'disabled',
      networkAccessEnabled:false,workingDirectory:output,skipGitRepoCheck:true});
    const text=`You are the sole reflection/proposal agent for a real GEPA optimisation of a Doom controller.
Use only the supplied feedback and attached training screenshots. Do not use tools or inspect other files.
The task model is frozen NVFP4 DiffusionGemma, acting on RGB pixels and the last four actions.
${audited?'It scores A WAIT, B TURN_LEFT_SMALL, C TURN_LEFT_LARGE, D TURN_RIGHT_SMALL, E TURN_RIGHT_LARGE, F SHOOT. Small turns=6 degrees, large=30 degrees, both take 4 ticks. WAIT takes 4 ticks. The ticks parameter controls ONLY shooting duration.':'It scores the three legal letters A TURN_LEFT, B TURN_RIGHT, C SHOOT with one denoising step.'}
It does not generate reasoning. Prompt text replaces the task instruction only; action list and output contract are fixed.
GEPA owns parent selection and acceptance. Propose ONE new controller based on its chosen parent and these traces.
${audited?'Objective is the supplied combat-v3 composite score, NOT kills alone. Wasted rounds carry an explicit penalty; all rounds have a smaller cost; taking damage costs score. No damage dealt incurs an inactivity penalty. Damage credit is capped to actual 1-HP target hits, not overkill. Preserve kills and survival while reducing misses. Feedback includes the full score breakdown. Runs use two controlled initial-canvas noise replicates; do not exploit seed IDs or assume a lucky replay is general competence.':'Use the supplied experiment objective and its measured trade-offs; do not discard ammunition or survival requirements.'}
Allowed changes: prompt (1..1600 characters); ticks 2/4/8/16 ${audited?'for SHOOT only, never turns':'shared across actions'}; fixed crosshair bool;
shoot_bias finite -1.5..1.5 added to log probability of SHOOT before argmax. No code, extra sensors, or model changes.
No target-position information is supplied to the playing model. Crosshair if enabled is at image centre.
Earlier restrictive aiming prompts sometimes stopped useful firing. Neither refusing to engage nor shooting at empty space is the desired behaviour.
Only use supplied train/validation feedback; never inspect held-out test results or other files.
The outcome_history contains actual results and GEPA acceptance/rejection decisions. Learn from failures,
and distinguish validation averages from noisy training minibatch improvements. Do not mistake the
Pareto-front aggregate (best per-seed choices across multiple policies) for any single policy's score.
Respect the diversity requirements: exploration proposals MUST use the required ticks/crosshair pair;
refinement proposals may use any allowed pair. Avoid near-identical rewordings and never repeat an exact
controller. State what hypothesis this proposal tests and cite the relevant outcome evidence.
If diversity.only_change is specified, change ONLY that field relative to the parent. These are controlled one-factor refinements.
Return the structured proposal and a short evidence-based rationale.
CURRENT GEPA REQUEST:\n${JSON.stringify(request)}\nPRIOR SOL PROPOSALS:\n${JSON.stringify(prior.map(x=>x.proposal))}`;
    const input=[{type:'text',text}];
    for (const trace of request.feedback.controller ?? []) {
      for (const d of (trace.sampled_decisions ?? []).filter((_,i)=>i%4===0).slice(0,3)) {
        const local=path.resolve(d.frame);
        input.push({type:'text',text:`Training seed ${trace.seed}, decision ${d.step}, chosen ${d.action}.`});
        input.push({type:'local_image',path:local});
      }
    }
    const started=Date.now();
    console.log(`Sol reflection ${name} started`);
    let result,proposal;
    for(let attempt=0;attempt<3;attempt++) {
      result=await thread.run(attempt===0?input:'Your proposal duplicates an existing controller or violates the exploration requirement. Choose a valid novel controller. Required diversity: '+JSON.stringify(request.diversity),
        {outputSchema:schema,signal:AbortSignal.timeout(600000)});
      proposal=JSON.parse(result.finalResponse);
      const same=p=>p.prompt===proposal.prompt&&p.ticks===proposal.ticks&&p.crosshair===proposal.crosshair&&p.shoot_bias===proposal.shoot_bias;
      const parent=JSON.parse(request.candidate.controller);
      const duplicate=same(parent)||same(JSON.parse(protocol.initial.controller))||prior.some(x=>same(x.proposal));
      const rule=request.diversity;
      const coverage=(!rule||rule.mode!=='explore'||(proposal.ticks===rule.required_ticks&&proposal.crosshair===rule.required_crosshair))&&
        (!rule?.only_change||Object.keys(parent).every(k=>k===rule.only_change||proposal[k]===parent[k]));
      if(!duplicate&&coverage)break;
      if(attempt===2)throw new Error('Sol repeatedly violated novelty/coverage constraints');
    }
    if (!proposal.prompt || proposal.prompt.length>1600 || ![2,4,8,16].includes(proposal.ticks) ||
        typeof proposal.crosshair!=='boolean' || !Number.isFinite(proposal.shoot_bias) || Math.abs(proposal.shoot_bias)>1.5)
      throw new Error('Sol proposal violates bounded search schema');
    const record={model:'gpt-5.6-sol',sdk:'0.154.0',thread:thread.id,request:name,
      elapsed_ms:Date.now()-started,usage:result.usage,proposal};
    await writeFile(path.join(output,name.replace('.json','-result.json')),JSON.stringify(record,null,2));
    const {rationale,...controller}=proposal;
    await writeFile(response+'.tmp',JSON.stringify({controller:JSON.stringify(controller)},null,2));
    await rename(response+'.tmp',response);
    console.log(`Sol reflection ${name} completed: ${JSON.stringify(proposal)}`);completed++;
    if(process.argv.includes('--once'))process.exit(0);
  }
  await new Promise(r=>setTimeout(r,2000));
}
console.log(`GEPA search completed; this worker supplied ${completed} Sol proposals.`);
