"""One-load vision-graph and conditional-verification acceptance experiment."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    plan=dict(vision_graph=[False,True],image_tokens=560,canvas=32,steps=1,noise_seed=11,
        combat_seeds=[3601,3700,3701],ring_seed=3401,max_aim_only=3,
        guards='presence on acquisition, before every shot, after shot, and after at most 3 unverified aiming turns',
        privileged_policy_inputs=False)
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2))
    from policies.diffusiongemma import DiffusionGemmaPolicy
    from policies.gemma_presence import PresenceGatedPolicy
    from policies.gemma_conditional import ConditionalPresencePolicy
    from doom.combat import ACTIONS
    base=DiffusionGemmaPolicy(steps=1,chunk=32,max_num_seqs=1,moe_backend='flashinfer_cutlass',deterministic_moe=True,
        enforce_eager=False,compilation_config=dict(mode=0,cudagraph_mode='FULL',cudagraph_capture_sizes=[32,657,699],custom_ops=['all']))
    policy=PresenceGatedPolicy(base);policy.set_noise_replicate(11)
    corpus=Path('results/target-presence-v1');examples=[json.loads(s) for s in (corpus/'frames.jsonl').read_text().splitlines()]
    frames={r['id']:np.array(Image.open(corpus/r['frame']).convert('RGB')) for r in examples}
    old={(r['config'],r['id']):r['chosen'] for s in Path('results/raw/presence-lab-v1/01-regression-frames/predictions.jsonl').read_text().splitlines() for r in [json.loads(s)]}
    summaries={}
    for enabled in (False,True):
        name='encoder_graph' if enabled else 'reference';dest=a.output/name;dest.mkdir()
        base.llm.collective_rpc('set_encoder_graph',args=(enabled,))
        rows=[]
        with (dest/'predictions.jsonl').open('w',buffering=1) as log:
            for stage,adapter in [('presence-full',policy.gate),('zoom-baseline',policy.aim)]:
                adapter.reset(dict(actions=ACTIONS));start=time.perf_counter()
                adapter.act(frames[examples[0]['id']],{},[])
                print(json.dumps(dict(phase=name,stage=stage,warmup_ms=(time.perf_counter()-start)*1000)),flush=True)
                for repeat in (0,1):
                    for r in examples:
                        start=time.perf_counter();d=adapter.act(frames[r['id']],{},[])
                        row=dict(id=r['id'],stage=stage,repeat=repeat,latency_ms=(time.perf_counter()-start)*1000,decision=asdict(d))
                        rows.append(row);log.write(json.dumps(row)+'\n')
        summary={}
        for stage in ('presence-full','zoom-baseline'):
            group=[r for r in rows if r['stage']==stage];first={r['id']:r for r in group if r['repeat']==0}
            summary[stage]=dict(median_ms=float(np.median([r['latency_ms'] for r in group])),
                p95_ms=float(np.percentile([r['latency_ms'] for r in group],95)),
                agreement=sum(r['decision']['metadata']['classification']==old[stage,r['id']] for r in group)/len(group),
                repeat_agreement=sum(r['decision']['metadata']['classification']==first[r['id']]['decision']['metadata']['classification'] for r in group if r['repeat']==1)/len(first))
        summary['graph']=base.llm.collective_rpc('encoder_graph_diagnostics')[0]
        (dest/'summary.json').write_text(json.dumps(summary,indent=2));summaries[name]=summary
        print(json.dumps(dict(phase=name,summary=summary)),flush=True)
    g=summaries['encoder_graph'];ref=summaries['reference']
    use_graph=g['graph']['captures']>0 and g['graph']['error'] is None and all(
        g[k]['agreement']==1 and g[k]['repeat_agreement']==1 and g[k]['median_ms']<ref[k]['median_ms']*.98
        for k in ('presence-full','zoom-baseline'))
    if not use_graph:base.llm.collective_rpc('set_encoder_graph',args=(False,))
    (a.output/'engine_selection.json').write_text(json.dumps(dict(encoder_graph=use_graph,reason='Must capture, repeat, match all labels, and improve both stage medians by >2%')))
    from eval.presence_combat import run
    for kind in ('always_verify','conditional'):
        folder=a.output/kind;folder.mkdir()
        policy=PresenceGatedPolicy(base) if kind=='always_verify' else ConditionalPresencePolicy(base,max_aim_only=3)
        policy.metadata.update(encoder_graph=use_graph,engine_experiment=str(a.output))
        for seed in plan['combat_seeds']:run(policy,folder,seed)
        from eval.ring_benchmark import run as ring_run
        ring=folder/'ring';ring.mkdir()
        ring_run(ring,3401,kind,policy,timeout=1050,settings=dict(maps='configs/ring-aim-validation',aim_turn=6,fine_turn=2,pulse=True))
    (a.output/'final_graph_diagnostics.json').write_text(json.dumps(base.llm.collective_rpc('encoder_graph_diagnostics')[0],indent=2))
    (a.output/'complete.json').write_text(json.dumps(dict(finished=True)))


if __name__=='__main__':main()
