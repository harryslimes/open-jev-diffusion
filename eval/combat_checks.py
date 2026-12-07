"""CPU instrumentation validation and non-neural combat controls."""
import argparse
import json
from pathlib import Path
from doom.combat import CombatEnv,objective
from doom.env import ENEMIES
from .run_episode import write_json


def choose(env,kind,index):
    if kind=='wait':return 'WAIT'
    if kind=='shoot':return 'SHOOT'
    if kind=='sweep':return 'TURN_LEFT_SMALL' if index%3==2 else 'SHOOT'
    state=env.game.get_state();targets=[l for l in state.labels if l.object_name in ENEMIES and l.width>0]
    if not targets:return 'TURN_LEFT_LARGE'
    target=min(targets,key=lambda l:abs(l.x+l.width/2-320));offset=target.x+target.width/2-320
    if target.x<=320<=target.x+target.width:return 'SHOOT'
    side='RIGHT' if offset>0 else 'LEFT'
    return 'TURN_'+side+('_LARGE' if abs(offset)>150 else '_SMALL')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);results=[]
    for scenario in ('defend_the_center','basic'):
        for kind in ('wait','shoot','sweep','oracle'):
            for seed in (901,902):
                folder=a.output/f'{scenario}-{kind}-{seed}';folder.mkdir()
                env=CombatEnv(scenario,seed,folder,privileged=kind=='oracle');i=0
                try:
                    while not env.done:env.step(choose(env,kind,i));i+=1
                    metrics=env.metrics()
                    assert metrics['unmatched_hits']==0
                    assert metrics['rounds_fired']==metrics['hit_rounds']+metrics['missed_rounds']
                    assert metrics['rounds_fired']==env.initial['selected_weapon_ammo']+metrics['ammo_gained']-env.state()['selected_weapon_ammo']
                    if kind=='wait':assert metrics['rounds_fired']==0
                    write_json(folder/'events.json',env.events)
                    result=dict(scenario=scenario,kind=kind,seed=seed,**metrics);results.append(result)
                    write_json(folder/'metrics.json',result)
                finally:env.close()
    for scenario in ('defend_the_center','basic'):
        mean=lambda kind:sum(r['score'] for r in results if r['scenario']==scenario and r['kind']==kind)/2
        if not mean('oracle')>max(mean('wait'),mean('shoot')):raise AssertionError('Objective guardrail failed: competent oracle must beat wait/spam')
    write_json(a.output/'results.json',results);print(json.dumps(results),flush=True)


if __name__=='__main__':main()
