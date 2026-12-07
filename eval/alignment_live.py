"""Predeclared matched live test; no search or post-result controller tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
from policies.diffusiongemma import DiffusionGemmaPolicy
from policies.gemma_alignment import GemmaAlignmentPolicy
from .combat_rollout import rollout


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    plan=dict(scenarios=['basic','defend_the_center'],seeds=[2200,2201,2202],noise_seed=11,
        controllers=['control','perception'],crosshair=True,image_tokens=560,canvas=32,
        denoising_steps=1,fire_ticks=4,small_turn_degrees=6,large_turn_degrees=30,
        physics='paused during inference',selection='No tuning; evaluate frozen frame-test mapping including absent=WAIT')
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2))
    base=DiffusionGemmaPolicy(steps=1,chunk=32,max_num_seqs=1,moe_backend='flashinfer_cutlass',deterministic_moe=True)
    rows=[]
    for scenario in plan['scenarios']:
        for seed in plan['seeds']:
            for kind in plan['controllers']:
                policy=GemmaAlignmentPolicy(base,kind)
                config=dict(prompt='Frozen frame-test '+kind,crosshair=True,ticks=4,shoot_bias=0.)
                folder=a.output/f'{scenario}-{seed}-{kind}'
                result=rollout(policy,config,scenario,[seed],11,[folder])[0]
                rows.append(dict(controller=kind,**result))
                (a.output/'episodes.json').write_text(json.dumps(rows,indent=2))
    summary={}
    for scenario in plan['scenarios']:
        summary[scenario]={}
        for kind in plan['controllers']:
            group=[r for r in rows if r['controller']==kind and r['scenario']==scenario]
            summary[scenario][kind]={k:dict(mean=float(np.mean([r[k] for r in group])),
                std=float(np.std([r[k] for r in group],ddof=1)),values=[r[k] for r in group])
                for k in ('kills','rounds_fired','hit_rounds','missed_rounds','damage_taken','score')}
    (a.output/'comparison.json').write_text(json.dumps(summary,indent=2))
    (a.output/'complete.json').write_text(json.dumps(dict(episodes=len(rows),summary=summary),indent=2))


if __name__=='__main__':main()
