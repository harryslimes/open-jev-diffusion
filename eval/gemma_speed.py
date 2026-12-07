"""Frozen-frame execution benchmark, then optional unchanged live combat.

No new prompts, batching, reduced resolution or controller shortcuts.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execution',choices=['eager','compiled','graphs','full-graphs','exact-graphs'],required=True)
    p.add_argument('--backend',default='flashinfer_cutlass')
    p.add_argument('--fast-reduction',action='store_true')
    p.add_argument('--live',action='store_true')
    p.add_argument('--profile',action='store_true',help='Capture a separate post-benchmark CUDA/CPU trace; never include profiled calls in timing')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'plan.json').write_text(json.dumps(dict(execution=a.execution,backend=a.backend,
        deterministic=not a.fast_reduction,corpus='results/target-presence-v1',repeats=2,
        policy='unchanged full-frame presence plus zoom precision',live=a.live),indent=2))
    from policies.diffusiongemma import DiffusionGemmaPolicy
    from policies.gemma_presence import PresenceGatedPolicy
    from doom.combat import ACTIONS
    compilation={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY'} if a.execution=='graphs' else None
    if a.execution=='full-graphs':
        compilation={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[32,64,768], 'custom_ops':['all']}
    if a.execution=='exact-graphs':
        compilation={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[32,657,699], 'custom_ops':['all']}
    profiler=dict(profiler='torch',torch_profiler_dir=str((a.output/'profile').resolve()),torch_profiler_with_stack=False) if a.profile else None
    base=DiffusionGemmaPolicy(steps=1,chunk=32,max_num_seqs=1,moe_backend=a.backend,
        deterministic_moe=not a.fast_reduction,enforce_eager=a.execution=='eager',compilation_config=compilation,profiler_config=profiler)
    policy=PresenceGatedPolicy(base);policy.set_noise_replicate(11);policy.reset(dict(actions=ACTIONS))
    corpus=Path('results/target-presence-v1')
    examples=[json.loads(s) for s in (corpus/'frames.jsonl').read_text().splitlines()]
    frames={r['id']:np.array(Image.open(corpus/r['frame']).convert('RGB')) for r in examples}
    cold=[]
    for adapter in (policy.gate,policy.aim):
        adapter.reset(dict(actions=ACTIONS));start=time.perf_counter()
        adapter.act(frames[examples[0]['id']],{},[]);cold.append((time.perf_counter()-start)*1000)
    (a.output/'warmup.json').write_text(json.dumps(dict(cold_ms=cold)))
    rows=[]
    # Compare each independent readout with the previously measured exact frames,
    # as well as testing end-to-end gated action latency and repeatability.
    with (a.output/'predictions.jsonl').open('w',buffering=1) as log:
        for repeat in range(2):
            for stage,adapter in [('presence-full',policy.gate),('zoom-baseline',policy.aim),('controller',policy)]:
                adapter.reset(dict(actions=ACTIONS))
                for r in examples:
                    start=time.perf_counter();d=adapter.act(frames[r['id']],{},[]);elapsed=(time.perf_counter()-start)*1000
                    row=dict(id=r['id'],label=r['label'],stage=stage,repeat=repeat,latency_ms=elapsed,decision=asdict(d))
                    rows.append(row);log.write(json.dumps(row)+'\n')
                group=[r['latency_ms'] for r in rows if r['repeat']==repeat and r['stage']==stage]
                print(json.dumps(dict(stage=stage,repeat=repeat,median_ms=float(np.median(group)),p95_ms=float(np.percentile(group,95)))),flush=True)
    old=[json.loads(s) for s in Path('results/raw/presence-lab-v1/01-regression-frames/predictions.jsonl').read_text().splitlines()]
    reference={(r['config'],r['id']):r for r in old}
    summary={}
    for stage in ('presence-full','zoom-baseline','controller'):
        group=[r for r in rows if r['stage']==stage];lat=[r['latency_ms'] for r in group]
        first={r['id']:r for r in group if r['repeat']==0}
        same=sum(r['decision']['metadata']['classification']==first[r['id']]['decision']['metadata']['classification'] for r in group if r['repeat']==1)
        item=dict(n=len(group),median_ms=float(np.median(lat)),p95_ms=float(np.percentile(lat,95)),repeat_agreement=same/len(first))
        if stage!='controller':
            item['reference_agreement']=sum(r['decision']['metadata']['classification']==reference[stage,r['id']]['chosen'] for r in group)/len(group)
            item['false_target']=sum(r['label']=='absent' and r['decision']['metadata']['classification']!='absent' for r in group)
            item['missed_target']=sum(r['label']!='absent' and r['decision']['metadata']['classification']=='absent' for r in group)
        summary[stage]=item
    (a.output/'summary.json').write_text(json.dumps(dict(model=base.metadata,stages=summary),indent=2))
    print(json.dumps(summary),flush=True)
    if a.profile:
        policy.reset(dict(actions=ACTIONS));base.llm.start_profile()
        for r in (examples[0],next(r for r in examples if r['label']!='absent')):policy.act(frames[r['id']],{},[])
        base.llm.stop_profile()
    if a.live:
        # Speed-only promotion requires every tested readout to match and repeat.
        if any(v['repeat_agreement']!=1 or v.get('reference_agreement',1)!=1 for v in summary.values()):
            (a.output/'live_skipped.json').write_text(json.dumps(dict(reason='Frame equivalence gate failed; preserve evidence, no silent promotion')))
        else:
            from eval.presence_combat import run
            for seed in (3600,3601):run(policy,a.output,seed)
    (a.output/'complete.json').write_text(json.dumps(dict(finished=True)))


if __name__=='__main__':main()
