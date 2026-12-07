"""Paired, world-clustered confirmation; promotion gates and replay selection."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import numpy as np
from doom.combat import SPEC
from .run_episode import write_json

FIELDS=['score','kills','missed_rounds','rounds_fired','damage_taken','survival_seconds']


def paired(a,b):
    """Average noise replicas within each scenario/world seed before bootstrapping."""
    group=lambda rows:{key:[r for r in rows if (r['scenario'],r['seed'])==key] for key in {(r['scenario'],r['seed']) for r in rows}}
    ga,gb=group(a),group(b)
    if ga.keys()!=gb.keys():raise ValueError('Unpaired world instances')
    output={};rng=np.random.default_rng(42)
    for field in FIELDS:
        differences=np.array([np.mean([r[field] for r in gb[k]])-np.mean([r[field] for r in ga[k]]) for k in sorted(ga)])
        boot=rng.choice(differences,(10000,len(differences)),replace=True).mean(1)
        output[field]=dict(mean_difference=float(differences.mean()),world_cluster_bootstrap95=np.percentile(boot,[2.5,97.5]).tolist(),n_worlds=len(differences))
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    data=json.loads((a.root/'heldout.json').read_text());summary={}
    for label,rows in data.items():
        summary[label]={scenario:{k:float(np.mean([r[k] for r in rows if r['scenario']==scenario])) for k in FIELDS}
                        for scenario in sorted({r['scenario'] for r in rows})}
    base=data['baseline-c1'];winner=data['winner-c1'];comparison=paired(base,winner)
    constraints=SPEC['acceptance'];gates={}
    for scenario in sorted({r['scenario'] for r in base}):
        b=summary['baseline-c1'][scenario];w=summary['winner-c1'][scenario]
        gates[scenario]=dict(kills=w['kills']>=b['kills']-constraints['max_mean_kill_regression'],
            waste=w['missed_rounds']<b['missed_rounds'],
            health=w['damage_taken']<=b['damage_taken']+constraints['max_mean_damage_taken_regression'],
            combat=w['kills']>0)
    improved=all(all(g.values()) for g in gates.values()) and comparison['score']['world_cluster_bootstrap95'][0]>0
    vision=paired(data['winner-blank'],winner)
    best=max((r for r in winner if r['scenario']=='defend_the_center'),key=lambda r:(r['score'],r['kills']))
    output=dict(by_condition=summary,paired_singleton=comparison,promotion_gates=gates,
        promote=bool(improved),visual_evidence=vision,visual_advantage_established=vision['score']['world_cluster_bootstrap95'][0]>0,
        best_episode=best,caveats=['Small pilot, two combat scenarios only; not general Doom/navigation.',
            'Fixed seeded initial diffusion canvas; two held-out noise seeds are not the entire stock sampling distribution.',
            'Promotion requires score uncertainty and behavioural gates, not a lucky maximum-kill video.'])
    write_json(a.root/'comparison.json',output)
    shutil.copyfile(Path(best['episode'])/'gameplay.mp4','videos/gemma-audited-best.mp4')
    matched=next(r for r in base if (r['scenario'],r['seed'],r['noise_seed'])==
        (best['scenario'],best['seed'],best['noise_seed']))
    shutil.copyfile(Path(matched['episode'])/'gameplay.mp4','videos/gemma-audited-baseline.mp4')
    print(json.dumps(dict(promote=improved,best_kills=best['kills'],best_misses=best['missed_rounds'],paired=comparison),indent=2))


if __name__=='__main__':main()
