"""Load once and benchmark the same policy on multiple live scenarios."""
import argparse
import importlib
import json
from pathlib import Path
import time
import traceback
from .run_episode import REGISTRY,run,write_json
from .resources import ResourceMonitor


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--policy',choices=REGISTRY,required=True)
    p.add_argument('--scenarios',nargs='+',default=['defend_the_center','my_way_home','deadly_corridor'])
    p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--seed',type=int,default=100)
    p.add_argument('--ticks',type=int,default=8)
    p.add_argument('--observation',default='pixels',choices=['pixels','pixels_state','privileged_labels'])
    p.add_argument('--mode',default='direct',choices=['direct','generate','adapted'])
    p.add_argument('--steps',type=int,default=1)
    p.add_argument('--chunk',type=int,default=1)
    p.add_argument('--execute',type=int,default=1)
    p.add_argument('--head')
    p.add_argument('--parse-mode',choices=['strict','leading'],default='leading')
    p.add_argument('--vision-mode', choices=['upstream','pad'], default='upstream')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if min(args.episodes,args.ticks,args.steps,args.chunk,args.execute)<1 or args.execute>args.chunk:
        p.error('Invalid positive limits or execution horizon')
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'config.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    import random,numpy as np,torch
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    try:
        module,cls=REGISTRY[args.policy];start=time.perf_counter()
        load_monitor=ResourceMonitor();load_monitor.start()
        config=dict(vars(args))
        if args.mode=='adapted':config['mode']='direct'
        policy=getattr(importlib.import_module(module),cls)(**config)
        if args.mode=='adapted':
            from policies.calibrated import CalibratedPolicy
            policy=CalibratedPolicy(policy,args.head)
        policy.metadata['load_seconds']=time.perf_counter()-start
        load_monitor.close()
        policy.metadata['load_peak_process_tree_rss_bytes']=load_monitor.peak_rss
        policy.metadata['load_peak_device_used_bytes']=load_monitor.peak_vram
        if args.policy not in ('oracle','openjev'):
            from .offline import test
            test(policy,'results/raw/oracle-combat/episode-100',args.output/'offline.json',
                 observation=args.observation,ticks=args.ticks)
        for scenario in args.scenarios:
            args.scenario=scenario
            for seed in range(args.seed,args.seed+args.episodes):
                folder=args.output/f'{scenario}-{seed}';folder.mkdir()
                try: run(policy,args,seed,folder)
                except Exception:
                    (folder/'failure.txt').write_text(traceback.format_exc())
                    raise
    except Exception:
        (args.output/'failure.txt').write_text(traceback.format_exc());raise


if __name__=='__main__': main()
