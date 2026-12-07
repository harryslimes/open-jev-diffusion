"""Replay a native Doom recording and verify terminal game variables."""
import argparse
import json
from pathlib import Path
from doom.env import DoomEnv


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);a=p.parse_args()
    expected=json.loads((a.episode/'summary.json').read_text())
    env=DoomEnv(expected['scenario'],expected['ticks'])
    try:
        env.game.replay_episode(str(a.episode/'episode.lmp'))
        while not env.done:env.game.advance_action(expected['ticks'])
        actual=env.state()
        for key in ('killcount','health','deathcount'):
            if actual[key]!=expected['final_state'][key]:
                raise AssertionError((key,actual[key],expected['final_state'][key]))
        result=dict(replay=str(a.episode/'episode.lmp'),verified=True,final_state=actual)
        (a.episode/'replay_validation.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result))
    finally:env.close()
