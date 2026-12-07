"""Audited GEPA/Sol combat search: shot cost, two scenarios, replicated noise."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import traceback
import numpy as np
import imageio.v2 as imageio
from gepa import optimize,EvaluationBatch
from doom.combat import SPEC,ACTIONS
from policies.diffusiongemma import DiffusionGemmaPolicy
from .combat_rollout import rollout
from .gepa_doom import validate
from .gepa_feedback import append_json,OutcomeCallbacks,diversity_rule
from .run_episode import write_json

INITIAL={'controller':json.dumps(dict(prompt='Kill enemies and survive. Aim before firing; avoid wasting shots on empty space. Use small turns to aim and large turns to search.',ticks=8,crosshair=False,shoot_bias=0.))}
FIELDS=['score','kills','damage_dealt','damage_taken','rounds_fired','hit_rounds','missed_rounds','survival_seconds']


def averages(rows):return {k:statistics.mean(r[k] for r in rows) for k in FIELDS}


class Adapter:
    propose_new_texts=None
    def __init__(self,base,root,concurrency):
        self.base,self.root,self.concurrency=base,root,concurrency;self.count=0

    def episodes(self,instances,candidate,noise_seeds=(11,29),phase='search',visual='normal',scripted=None):
        c=validate(candidate);rows=[]
        for scenario in sorted({x['scenario'] for x in instances}):
            seeds=[x['seed'] for x in instances if x['scenario']==scenario]
            for noise in noise_seeds:
                for offset in range(0,len(seeds),self.concurrency):
                    batch=seeds[offset:offset+self.concurrency];folders=[]
                    for seed in batch:
                        self.count+=1;folders.append(self.root/'episodes'/f'{self.count:04d}-{phase}-{scenario}-{seed}-n{noise}')
                    rows.extend(rollout(None if scripted else self.base,c,scenario,batch,noise,folders,visual,scripted))
        return rows

    def evaluate(self,batch,candidate,capture_traces=False):
        rows=self.episodes(batch,candidate);outputs=[]
        for inst in batch:
            replicas=[r for r in rows if (r['scenario'],r['seed'])==(inst['scenario'],inst['seed'])]
            output=dict(**inst,**averages(replicas),replicas=replicas)
            outputs.append(output)
            append_json(self.root/'evaluation_outcomes.jsonl',dict(controller=validate(candidate),**{k:v for k,v in output.items() if k!='replicas'}))
        return EvaluationBatch(outputs=outputs,scores=[r['score'] for r in outputs],
            trajectories=outputs if capture_traces else None,num_metric_calls=len(rows))

    def make_reflective_dataset(self,candidate,eval_batch,components_to_update):
        return {'controller':[dict(scenario=r['scenario'],seed=r['seed'],**{k:r[k] for k in FIELDS},
            replicas=r['replicas'],sampled_decisions=[d for replica in r['replicas'] for d in replica['sampled_decisions'][:4]])
            for r in eval_batch.trajectories]}


class Proposer:
    def __init__(self,root):self.root=root;self.count=0
    def __call__(self,candidate,reflective_dataset,components_to_update,**kwargs):
        import time
        self.count+=1;directory=self.root/'reflection';request=directory/f'request-{self.count:02d}.json'
        response=directory/f'response-{self.count:02d}.json'
        prior=[validate(json.loads(p.read_text())) for p in sorted(directory.glob('response-*.json'))]
        diversity=diversity_rule(self.count,prior,validate(INITIAL))
        if diversity['mode']=='refine':
            diversity['only_change']=['prompt','shoot_bias','ticks','crosshair'][(self.count//2-1)%4]
            diversity['instruction']='Controlled refinement: change only the specified field relative to the parent; keep every other field identical.'
        events=self.root/'selection_events.jsonl';outcomes=self.root/'evaluation_outcomes.jsonl'
        all_rows=[json.loads(s) for s in outcomes.read_text().splitlines()];groups=defaultdict(list)
        for r in all_rows:groups[(json.dumps(r['controller'],sort_keys=True),r['split'],r['scenario'])].append(r)
        summaries=[dict(controller=json.loads(key[0]),split=key[1],scenario=key[2],evaluations=len(rs),
            **averages(rs),per_seed=[{k:r[k] for k in ['seed']+FIELDS} for r in rs]) for key,rs in groups.items()]
        payload=dict(candidate=candidate,feedback=reflective_dataset,components=components_to_update,metadata=kwargs,
            objective=SPEC,diversity=diversity,outcome_history=dict(evaluations=summaries,
                selection_events=[json.loads(s) for s in events.read_text().splitlines()] if events.exists() else []))
        tmp=request.with_suffix('.tmp');write_json(tmp,payload);tmp.replace(request)
        print('REFLECTION_REQUEST',request,flush=True);deadline=time.monotonic()+900
        while not response.exists():
            if time.monotonic()>deadline:raise TimeoutError('Sol did not respond')
            time.sleep(1)
        proposal=json.loads(response.read_text());c=validate(proposal);parent=validate(candidate)
        if c in prior or c==parent:raise ValueError('Duplicate proposal')
        if diversity['mode']=='explore':
            if (c['ticks'],c['crosshair'])!=(diversity['required_ticks'],diversity['required_crosshair']):raise ValueError('Coverage requirement ignored')
        elif any(c[k]!=parent[k] for k in c if k!=diversity['only_change']):raise ValueError('Controlled refinement changed other fields')
        return proposal


def preflight(base,root):
    source=Path('results/raw/gepa-gemma-sol-v2/episodes/0001-27042fa1beca-450')
    log=[json.loads(s) for s in (source/'steps.jsonl').read_text().splitlines()]
    rows=log[::max(1,len(log)//8)][:8];frames=[imageio.imread(source/r['frame']) for r in rows]
    info=dict(task=validate(INITIAL)['prompt'],actions=ACTIONS,ticks=8,
        action_durations={a:8 if a=='SHOOT' else 4 for a in ACTIONS})
    base.set_noise_replicate(11);base.reset(info);results=[];reference=None
    capacity=base.metadata['max_num_seqs']
    sizes=[1,1]+[size for size in (2,4) if size<=capacity]
    if capacity>1:sizes.append(capacity)  # Repeated configured batch size.
    for size in sizes:
        probs=[]
        for offset in range(0,len(frames),size):
            f=frames[offset:offset+size];probs.extend(d.scores for d in base.act_batch(f,[{}]*len(f),[[]]*len(f)))
        arr=np.array(probs)
        if reference is None:reference=arr
        agreement=float(np.mean(arr.argmax(1)==reference.argmax(1)));diff=float(np.abs(arr-reference).max())
        results.append(dict(batch=size,argmax_agreement=agreement,max_probability_difference=diff,scores=probs,
            noise_diagnostics=base.llm.collective_rpc('noise_diagnostics')))
    reversed_probs=[]
    for offset in range(0,len(frames),capacity):
        f=list(reversed(frames))[offset:offset+capacity];reversed_probs.extend(d.scores for d in base.act_batch(f,[{}]*len(f),[[]]*len(f)))
    reorder=np.array(reversed_probs)[::-1];agreement=float(np.mean(reorder.argmax(1)==reference.argmax(1)))
    results.append(dict(batch=f'reversed{capacity}',argmax_agreement=agreement,max_probability_difference=float(abs(reorder-reference).max())))
    write_json(root/'noise_preflight.json',dict(results=results,model=base.metadata))
    if any(r['argmax_agreement']<1. for r in results) or results[1]['max_probability_difference']>1e-5:
        raise RuntimeError('Controlled noise batch/singleton consistency gate failed; search not started')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--budget',type=int,default=80);p.add_argument('--concurrency',type=int,default=4,choices=[1,2,4])
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--moe-backend',default='auto')
    p.add_argument('--deterministic-moe',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    for d in ('reflection','sol'):(a.output/d).mkdir(mode=0o777);(a.output/d).chmod(0o777)
    scenarios=['defend_the_center','basic']
    dataset=lambda start,n,split:[dict(scenario=s,seed=seed,split=split) for s in scenarios for seed in range(start,start+n)]
    train=dataset(1000,3,'train');val=dataset(1050,2,'validation');test=dataset(1100,3,'test')
    write_json(a.output/'protocol.json',dict(version=3,initial=INITIAL,objective=SPEC,actions=ACTIONS,
        action_durations='Small/large turns and WAIT:4 ticks; SHOOT:ticks field. Small=6deg,large=30deg.',
        train=train,validation=val,test=test,train_noise=[11,29],test_noise=[47,83],concurrency=a.concurrency,
        budget=a.budget,scoring='Mean of two controlled-noise replicas per world instance; metric budget counts actual episodes.',
        singleton_confirmation=True,visual_ablation='blank pixels, same history/controller',
        primary_video='Best singleton held-out episode by composite objective; report kills and misses, not selected by kills only.',
        caveat='Controlled fixed-initial-canvas one-step experiment; no claim of stock sampling or general Doom navigation.'))
    sources={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for directory in ['doom','eval','policies','configs','scripts'] for f in Path(directory).rglob('*') if f.is_file() and f.suffix in ('.py','.json','.mjs')}
    write_json(a.output/'source_hashes.json',sources)
    try:
        base=DiffusionGemmaPolicy(steps=1,max_num_seqs=a.concurrency,moe_backend=a.moe_backend,
            deterministic_moe=a.deterministic_moe);preflight(base,a.output)
        if a.preflight_only:return
        adapter=Adapter(base,a.output,a.concurrency)
        result=optimize(seed_candidate=INITIAL,trainset=train,valset=val,adapter=adapter,
            custom_candidate_proposer=Proposer(a.output),callbacks=[OutcomeCallbacks(a.output/'selection_events.jsonl')],
            reflection_minibatch_size=2,skip_perfect_score=False,max_metric_calls=a.budget,
            run_dir=str(a.output/'gepa'),seed=42,raise_on_exception=True)
        write_json(a.output/'search_result.json',result.to_dict());write_json(a.output/'frozen_winner.json',result.best_candidate)
        heldout={}
        for concurrency in dict.fromkeys([a.concurrency,1]):
            adapter.concurrency=concurrency
            for name,candidate in [('baseline',INITIAL),('winner',result.best_candidate)]:
                key=f'{name}-c{concurrency}';heldout[key]=adapter.episodes(test,candidate,(47,83),phase=key)
                write_json(a.output/'heldout.json',heldout)
        heldout['winner-blank']=adapter.episodes(test,result.best_candidate,(47,83),phase='blank',visual='blank')
        for kind in ('wait','shoot','sweep'):
            heldout[kind]=adapter.episodes(test,INITIAL,(47,),phase=kind,scripted=kind)
        # Predeclared one-factor ablations on validation instances, no reselection.
        b=validate(INITIAL);w=validate(result.best_candidate);ablation={}
        for name,c in [('prompt_only',dict(b,prompt=w['prompt'])),('controls_only',dict(w,prompt=b['prompt']))]:
            ablation[name]=adapter.episodes(val,{'controller':json.dumps(c)},(11,29),phase=name)
        write_json(a.output/'ablations.json',ablation);write_json(a.output/'heldout.json',heldout)
        import subprocess,sys
        subprocess.run([sys.executable,'-m','eval.combat_report','--root',str(a.output)],check=True)
        write_json(a.output/'complete.json',dict(complete=True))
    except Exception:
        (a.output/'failure.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
