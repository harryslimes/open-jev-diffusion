"""Fixed-canvas step/frequency/state ablations sharing one loaded Gemma model."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import traceback
from policies.diffusiongemma import DiffusionGemmaPolicy
from .run_episode import run,write_json
from .offline import test


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=3);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    policy=DiffusionGemmaPolicy(steps=48)
    conditions=[('native1',1,8,'pixels'),('native4',4,8,'pixels'),('native48',48,8,'pixels'),
                ('state',1,8,'pixels_state'),('slow',1,16,'pixels')]
    write_json(a.output/'conditions.json',conditions)
    try:
        for name,steps,ticks,observation in conditions:
            policy.set_steps(steps)
            test(policy,'results/raw/oracle-combat/episode-100',a.output/f'offline-{name}.json',
                 observation=observation,ticks=ticks)
            args=SimpleNamespace(policy='diffusiongemma',scenario='defend_the_center',mode='direct',
                steps=steps,ticks=ticks,observation=observation,chunk=1,execute=1)
            for seed in range(100,100+a.episodes):
                folder=a.output/f'{name}-{seed}';folder.mkdir()
                run(policy,args,seed,folder)
    except Exception:
        (a.output/'failure.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
