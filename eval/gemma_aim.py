"""Matched-seed prompt/crosshair experiment, without changing action duration."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import traceback
from policies.diffusiongemma import DiffusionGemmaPolicy
from .run_episode import run, write_json

AIM = ('Conserve ammunition. An enemy being visible does not mean you are aiming at it. '
       'SHOOT only when a living enemy is horizontally aligned with {reference}. '
       'If the enemy is left of centre, TURN LEFT; if right, TURN RIGHT. '
       'If no living enemy is visible, turn to search. Do not shoot corpses. '
       'Reassess alignment after each action.')


class AimPolicy:
    def __init__(self, policy, condition):
        self.policy, self.condition = policy, condition
        self.metadata = dict(policy.metadata, aiming_condition=condition,
                             crosshair_version='fixed-white-outline-v1' if condition=='crosshair' else None)

    def reset(self, info):
        info = dict(info)
        if self.condition != 'original':
            reference = 'the crosshair at screen centre' if self.condition=='crosshair' else 'the centre of the screen'
            info['task'] += ' ' + AIM.format(reference=reference)
        self.metadata['task_prompt'] = info['task']
        self.policy.reset(info)

    def act(self, observation, state, history):
        return self.policy.act(observation, state, history)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=300)
    p.add_argument('--episodes',type=int,default=5)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    write_json(a.output/'experiment.json',dict(seed=a.seed,episodes=a.episodes,
        conditions=['original','aiming','crosshair'],ticks=8,steps=1,
        video_selection='First declared seed for every condition, not best episode',prompt=AIM))
    try:
        base=DiffusionGemmaPolicy(steps=1)
        for condition in ('original','aiming','crosshair'):
            policy=AimPolicy(base,condition)
            args=SimpleNamespace(policy='diffusiongemma',scenario='defend_the_center',mode='direct',
                steps=1,ticks=8,observation='pixels',chunk=1,execute=1,
                crosshair=condition=='crosshair',prompt_condition=condition)
            for seed in range(a.seed,a.seed+a.episodes):
                folder=a.output/f'{condition}-{seed}';folder.mkdir()
                run(policy,args,seed,folder)
    except Exception:
        (a.output/'failure.txt').write_text(traceback.format_exc());raise


if __name__=='__main__': main()
