"""Exact-shape CUDA graphs, paired stock/cuDNN vision, one weight load."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--backends',nargs='+',choices=['default','cudnn'],default=['default','cudnn']);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    graph=dict(mode=0,cudagraph_mode='FULL',cudagraph_capture_sizes=[32,657,699],custom_ops=['all'])
    (a.output/'plan.json').write_text(json.dumps(dict(graph=graph,omp_threads=1,vision=a.backends,
        image_tokens=560,canvas=32,steps=1,noise_seed=11,seeds=[3600,3601],
        comparison='Same images and prompts; benchmark both vision kernels and both live seeds, preserving failures'),indent=2))
    from policies.diffusiongemma import DiffusionGemmaPolicy
    from policies.gemma_presence import PresenceGatedPolicy
    from doom.combat import ACTIONS
    base=DiffusionGemmaPolicy(steps=1,chunk=32,max_num_seqs=1,moe_backend='flashinfer_cutlass',deterministic_moe=True,
        enforce_eager=False,compilation_config=graph)
    policy=PresenceGatedPolicy(base);policy.set_noise_replicate(11)
    corpus=Path('results/target-presence-v1');examples=[json.loads(s) for s in (corpus/'frames.jsonl').read_text().splitlines()]
    frames={r['id']:np.array(Image.open(corpus/r['frame']).convert('RGB')) for r in examples}
    old={(r['config'],r['id']):r for s in Path('results/raw/presence-lab-v1/01-regression-frames/predictions.jsonl').read_text().splitlines() for r in [json.loads(s)]}
    for backend in a.backends:
        folder=a.output/backend;folder.mkdir()
        policy.metadata.update(base.llm.collective_rpc('set_vision_attention',args=(backend,))[0])
        warm=[]
        for adapter in (policy.gate,policy.aim):
            adapter.reset(dict(actions=ACTIONS));start=time.perf_counter();adapter.act(frames[examples[0]['id']],{},[]);warm.append((time.perf_counter()-start)*1000)
        (folder/'warmup.json').write_text(json.dumps(warm))
        rows=[];summary={}
        with (folder/'predictions.jsonl').open('w',buffering=1) as log:
            for stage,adapter in [('presence-full',policy.gate),('zoom-baseline',policy.aim)]:
                adapter.reset(dict(actions=ACTIONS))
                for repeat in (0,1):
                    for r in examples:
                        start=time.perf_counter();d=adapter.act(frames[r['id']],{},[])
                        row=dict(id=r['id'],label=r['label'],stage=stage,repeat=repeat,latency_ms=(time.perf_counter()-start)*1000,decision=asdict(d))
                        rows.append(row);log.write(json.dumps(row)+'\n')
                group=[r for r in rows if r['stage']==stage];first={r['id']:r for r in group if r['repeat']==0}
                summary[stage]=dict(median_ms=float(np.median([r['latency_ms'] for r in group])),
                    p95_ms=float(np.percentile([r['latency_ms'] for r in group],95)),
                    repeat_agreement=sum(r['decision']['metadata']['classification']==first[r['id']]['decision']['metadata']['classification'] for r in group if r['repeat']==1)/len(first),
                    reference_agreement=sum(r['decision']['metadata']['classification']==old[stage,r['id']]['chosen'] for r in group)/len(group),
                    false_target=sum(r['label']=='absent' and r['decision']['metadata']['classification']!='absent' for r in group),
                    missed_target=sum(r['label']!='absent' and r['decision']['metadata']['classification']=='absent' for r in group))
                print(json.dumps(dict(backend=backend,stage=stage,**summary[stage])),flush=True)
        (folder/'summary.json').write_text(json.dumps(summary,indent=2))
        check=base.llm.collective_rpc('vision_attention_diagnostics')[0]
        (folder/'vision_backend_check.json').write_text(json.dumps(check))
        if backend=='cudnn' and check['encoder_hook_calls']==0:raise RuntimeError('Vision backend hook was bypassed')
        if any(r['repeat_agreement']!=1 for r in summary.values()):
            (folder/'live_skipped.json').write_text(json.dumps(dict(reason='repeatability failed')));continue
        # Numerical differences are not silently accepted: paired live outcomes
        # determine promotion and remain separate for the two vision backends.
        from eval.presence_combat import run
        for seed in (3600,3601):run(policy,folder,seed)
    (a.output/'complete.json').write_text(json.dumps(dict(finished=True)))


if __name__=='__main__':main()
