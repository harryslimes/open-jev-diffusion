"""Reuse a loaded Dream/LLaDA model across predeclared control conditions."""
import argparse
import importlib
from pathlib import Path
import time
import traceback
from types import SimpleNamespace
from .run_episode import REGISTRY,run,write_json
from .offline import test


def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',choices=['dream_vla','llada_v'],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--vision-mode',default='upstream',choices=['upstream','pad'])
    p.add_argument('--parse-mode',default='strict',choices=['strict','leading'])
    p.add_argument('--include-scenarios',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import random,numpy as np,torch
    random.seed(100);np.random.seed(100);torch.manual_seed(100)
    module,cls=REGISTRY[a.policy];started=time.perf_counter()
    policy=getattr(importlib.import_module(module),cls)(vision_mode=a.vision_mode,parse_mode=a.parse_mode)
    policy.metadata['load_seconds']=time.perf_counter()-started
    test(policy,'results/raw/oracle-combat/episode-100',a.output/'offline.json')
    conditions=[
        dict(name='native-4ticks',mode='direct',steps=1,chunk=1,execute=1,ticks=4,observation='pixels'),
        dict(name='native-state',mode='direct',steps=1,chunk=1,execute=1,ticks=4,observation='pixels_state'),
        dict(name='generate-4steps',mode='generate',steps=4,chunk=1,execute=1,ticks=4,observation='pixels'),
        dict(name='chunk4-step1',mode='direct',steps=1,chunk=4,execute=2,ticks=4,observation='pixels'),
        dict(name='chunk4-step4',mode='direct',steps=4,chunk=4,execute=2,ticks=4,observation='pixels'),
        dict(name='chunk4-execute4',mode='direct',steps=1,chunk=4,execute=4,ticks=4,observation='pixels'),
        dict(name='chunk8-step1',mode='direct',steps=1,chunk=8,execute=4,ticks=4,observation='pixels'),
        dict(name='chunk16-step1',mode='direct',steps=1,chunk=16,execute=4,ticks=4,observation='pixels'),
        dict(name='native-16ticks',mode='direct',steps=1,chunk=1,execute=1,ticks=16,observation='pixels'),
    ]
    if a.include_scenarios:
        for scenario in ['my_way_home','deadly_corridor']:
            conditions.append(dict(name=scenario,mode='direct',steps=1,chunk=1,execute=1,ticks=8,
                                   observation='pixels',scenario=scenario))
    write_json(a.output/'conditions.json',conditions)
    for condition in conditions:
        policy.mode,policy.steps,policy.chunk=condition['mode'],condition['steps'],condition['chunk']
        args=SimpleNamespace(policy=a.policy,scenario=condition.get('scenario','defend_the_center'),
                             **{k:v for k,v in condition.items() if k not in ('name','scenario')})
        for seed in range(100,100+a.episodes):
            folder=a.output/f'{condition["name"]}-{seed}';folder.mkdir()
            try: run(policy,args,seed,folder)
            except Exception:
                (folder/'failure.txt').write_text(traceback.format_exc())
                raise


if __name__=='__main__':main()
