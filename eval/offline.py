"""Frozen live-Doom frames, evaluated repeatedly without controlling a game."""
import argparse
import importlib
import json
from pathlib import Path
from PIL import Image
import numpy as np
from doom.env import SCENARIOS
from .run_episode import REGISTRY,write_json


def test(policy,source,output,observation='pixels',repeat=2,limit=8,ticks=4):
    source=Path(source)
    info=dict(SCENARIOS['defend_the_center'],scenario='defend_the_center',ticks=ticks)
    policy.reset(info)
    rows=[json.loads(x) for x in (source/'steps.jsonl').read_text().splitlines()]
    rows=rows[::max(1,len(rows)//limit)][:limit]
    results=[]
    for rep in range(repeat):
        for row in rows:
            frame=np.array(Image.open(source/row['frame']).convert('RGB'))
            state={} if observation=='pixels' else {k:v for k,v in row['state'].items() if k!='enemies'}
            decision=policy.act(frame,state,row['history'])
            assert decision.actions and all(a in info['actions'] for a in decision.actions)
            if decision.scores is not None:
                assert len(decision.scores)==len(info['actions']) and np.isfinite(decision.scores).all()
                assert abs(sum(decision.scores)-1)<1e-5
            results.append(dict(repeat=rep,step=row['step'],frame_sha256=row['frame_sha256'],
                                actions=decision.actions,scores=decision.scores))
    write_json(output,dict(model=policy.metadata,source=str(source),observation=observation,results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True,choices=REGISTRY)
    p.add_argument('--source',default='results/raw/oracle-combat/episode-100')
    p.add_argument('--output',required=True);a=p.parse_args()
    module,cls=REGISTRY[a.policy];policy=getattr(importlib.import_module(module),cls)()
    test(policy,a.source,a.output)
