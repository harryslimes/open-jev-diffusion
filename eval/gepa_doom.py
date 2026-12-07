"""Real GEPA search over constrained Gemma Doom configurations.

Reflection uses a file-backed custom proposer, serviced by Codex SDK / Sol.
GEPA owns parent selection, minibatches, acceptance and validation selection.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from gepa import optimize, EvaluationBatch
from policies.diffusiongemma import DiffusionGemmaPolicy
from .run_episode import run, write_json
from .gepa_feedback import append_json,OutcomeCallbacks,history,diversity_rule

INITIAL={'controller':json.dumps(dict(prompt='Aim at approaching enemies and shoot to survive.',
                                     ticks=8,crosshair=False,shoot_bias=0.0))}


def validate(candidate):
    c=json.loads(candidate['controller'])
    if set(c)!={'prompt','ticks','crosshair','shoot_bias'}:raise ValueError('Unexpected configuration keys')
    if not isinstance(c['prompt'],str) or not 1<=len(c['prompt'])<=1600:raise ValueError('Prompt length')
    if type(c['ticks']) is not int or c['ticks'] not in (2,4,8,16):raise ValueError('Invalid ticks')
    if type(c['crosshair']) is not bool:raise ValueError('Invalid crosshair')
    if type(c['shoot_bias']) not in (int,float) or not -1.5<=c['shoot_bias']<=1.5:raise ValueError('Invalid bias')
    return c


class Controller:
    def __init__(self,base,candidate):
        self.base=base;self.config=validate(candidate)
        self.metadata=dict(base.metadata,gepa_controller=self.config)

    def reset(self,info):
        self.info=dict(info,task=self.config['prompt']);self.base.reset(self.info)

    def act(self,observation,state,history):
        d=self.base.act(observation,state,history)
        return self.adjust(d)

    def act_batch(self,observations,states,histories):
        return [self.adjust(d) for d in self.base.act_batch(observations,states,histories)]

    def adjust(self,d):
        d.metadata['unadjusted_scores']=list(d.scores)
        z=np.log(np.clip(d.scores,1e-12,1));z[2]+=self.config['shoot_bias']
        p=np.exp(z-z.max());p/=p.sum()
        d.scores=p.tolist();d.actions=[self.info['actions'][int(p.argmax())]]
        return d


class DoomAdapter:
    propose_new_texts = None

    def __init__(self,base,root,concurrency=1,train_seeds=range(400,406),val_seeds=range(450,455)):
        self.base,self.root=base,root;self.counter=0;self.concurrency=concurrency
        self.train_seeds=set(train_seeds);self.val_seeds=set(val_seeds)

    def evaluate(self,batch,candidate,capture_traces=False):
        config=validate(candidate);policy=Controller(self.base,candidate)
        digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12]
        outputs=[];traces=[]
        for offset in range(0,len(batch),self.concurrency):
            seeds=batch[offset:offset+self.concurrency];folders=[]
            for seed in seeds:
                self.counter+=1
                folder=self.root/'episodes'/f'{self.counter:04d}-{digest}-{seed}'
                folder.mkdir(parents=True);folders.append(folder)
            args=SimpleNamespace(policy='diffusiongemma',scenario='defend_the_center',mode='direct',
                steps=1,ticks=config['ticks'],observation='pixels',chunk=1,execute=1,
                crosshair=config['crosshair'],prompt_condition='gepa-'+digest)
            if self.concurrency==1:summaries=[run(policy,args,seeds[0],folders[0])]
            else:
                from .batch_episode import run_batch
                summaries,_=run_batch(policy,args,seeds,folders)
            for seed,folder,summary in zip(seeds,folders,summaries):
                trace=self.trace(seed,folder,summary)
                outputs.append(trace);traces.append(trace)
                split='train' if seed in self.train_seeds else 'validation' if seed in self.val_seeds else 'test'
                if split!='test':
                    append_json(self.root/'evaluation_outcomes.jsonl',dict(controller=json.dumps(config,sort_keys=True),
                        split=split,seed=seed,kills=trace['kills'],episode=str(folder)))
        return EvaluationBatch(outputs=outputs,scores=[x['kills'] for x in outputs],
                               trajectories=traces if capture_traces else None)

    @staticmethod
    def trace(seed,folder,summary):
        rows=[json.loads(s) for s in (folder/'steps.jsonl').read_text().splitlines()]
        return dict(seed=seed,kills=summary['final_state']['killcount'],
            survival_seconds=(rows[-1]['tick_after']-rows[0]['tick_before'])/35,
            ammo_used=sum(max(0,r['state']['selected_weapon_ammo']-r['next_state']['selected_weapon_ammo']) for r in rows),
            actions=dict(Counter(r['action'] for r in rows)),
            latency_ms=summary['latency_ms'],episode=str(folder),
            sampled_decisions=[dict(step=r['step'],action=r['action'],scores=r['decision']['scores'],
                health=r['state']['health'],ammo=r['state']['selected_weapon_ammo'],
                kills=r['next_state']['killcount'],frame=str(folder/r['frame'])) for r in rows[::max(1,len(rows)//12)]])

    def make_reflective_dataset(self,candidate,eval_batch,components_to_update):
        return {k:eval_batch.trajectories for k in components_to_update}


class FileProposer:
    def __init__(self,root,initial=INITIAL):self.root=root;self.count=0;self.initial=initial

    def __call__(self,candidate,reflective_dataset,components_to_update,**kwargs):
        self.count+=1
        request=self.root/f'request-{self.count:02d}.json'
        response=self.root/f'response-{self.count:02d}.json'
        prior=[validate(json.loads(p.read_text())) for p in sorted(self.root.glob('response-*.json'))]
        diversity=diversity_rule(self.count,prior,validate(self.initial))
        pending=request.with_suffix('.tmp')
        write_json(pending,dict(candidate=candidate,feedback=reflective_dataset,
            outcome_history=history(self.root.parent),diversity=diversity,
            components=components_to_update,metadata=kwargs,
            objective='Maximise complete live episode kills. Ammo efficiency is diagnostic only.',
            schema='controller is JSON: prompt <=1600 chars, ticks in [2,4,8,16], crosshair bool, shoot_bias in [-1.5,1.5]. No code.'))
        pending.replace(request)
        print(f'REFLECTION_REQUEST {request}',flush=True)
        deadline=time.monotonic()+1800
        while not response.exists():
            if time.monotonic()>deadline:raise TimeoutError(f'Awaiting {response}')
            time.sleep(1)
        proposed=json.loads(response.read_text());config=validate(proposed)
        if config in prior or config==validate(self.initial):raise ValueError('Exact duplicate proposal')
        if diversity['mode']=='explore' and (config['ticks']!=diversity['required_ticks'] or config['crosshair']!=diversity['required_crosshair']):
            raise ValueError('Proposal ignored exploration coverage requirement')
        return proposed


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--budget',type=int,default=48)
    p.add_argument('--concurrency',type=int,choices=[1,2,4],default=1)
    p.add_argument('--train-seed',type=int,default=600)
    p.add_argument('--validation-seed',type=int,default=650)
    p.add_argument('--test-seed',type=int,default=700)
    p.add_argument('--initial',type=Path)
    a=p.parse_args()
    train=list(range(a.train_seed,a.train_seed+6));val=list(range(a.validation_seed,a.validation_seed+5));test=list(range(a.test_seed,a.test_seed+10))
    if set(train)&set(val) or set(train)&set(test) or set(val)&set(test):p.error('Disjoint splits required')
    initial=json.loads(a.initial.read_text()) if a.initial else INITIAL;validate(initial)
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'reflection').mkdir()
    write_json(a.output/'protocol.json',dict(gepa_commit='15ee314f9c7d34ec153b809d401f42f55c4dcd76',
        train_seeds=train,validation_seeds=val,test_seeds=test,
        metric='kills, higher is better',max_metric_calls=a.budget,seed=42,concurrency=a.concurrency,
        feedback_version=2,diversity='alternating under-explored timing/crosshair coverage and refinement',
        proposer='Codex SDK 0.154.0 / gpt-5.6-sol via GEPA custom_candidate_proposer; all requests/responses retained',
        initial=initial,test_rule='Freeze best validation candidate; compare baseline once on all test seeds; no test retuning'))
    base=DiffusionGemmaPolicy(steps=1,max_num_seqs=a.concurrency)
    adapter=DoomAdapter(base,a.output,a.concurrency,train,val)
    result=optimize(seed_candidate=initial,trainset=train,valset=val,
        adapter=adapter,custom_candidate_proposer=FileProposer(a.output/'reflection',initial),
        callbacks=[OutcomeCallbacks(a.output/'selection_events.jsonl')],
        reflection_minibatch_size=3,skip_perfect_score=False,max_metric_calls=a.budget,
        run_dir=str(a.output/'gepa'),seed=42,raise_on_exception=True,cache_evaluation=False)
    write_json(a.output/'search_result.json',result.to_dict())
    write_json(a.output/'frozen_winner.json',result.best_candidate)
    heldout={}
    for name,candidate in [('baseline',INITIAL),('winner',result.best_candidate)]:
        heldout[name]=adapter.evaluate(test,candidate).outputs
    write_json(a.output/'heldout.json',heldout)


if __name__=='__main__':main()
