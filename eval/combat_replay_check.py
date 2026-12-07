"""Verify stock combat demo kills independently of the inference process."""
import argparse
import json
from pathlib import Path
import tempfile
import vizdoom as vzd


def verify(root):
    results=[]
    for path in sorted(root.glob('*/summary.json')):
        expected=json.loads(path.read_text());g=vzd.DoomGame()
        with tempfile.TemporaryDirectory(prefix='combat-replay-') as temp:
            g.load_config(str(Path(vzd.scenarios_path)/(expected['scenario']+'.cfg')))
            g.set_doom_config_path(str(Path(temp)/'engine.ini'));g.set_window_visible(False);g.init()
            try:
                g.replay_episode(str(path.parent/'episode.lmp'));ticks=0;kills=0
                while not g.is_episode_finished():
                    kills=max(kills,int(g.get_game_variable(vzd.GameVariable.KILLCOUNT)))
                    g.advance_action();ticks+=1
                    if ticks>2000:raise RuntimeError('Replay exceeded expected duration')
                kills=max(kills,int(g.get_game_variable(vzd.GameVariable.KILLCOUNT)))
                if kills!=expected['metrics']['kills']:raise RuntimeError(f'Replay kill mismatch: {path}, {kills}')
                results.append(dict(episode=str(path.parent),kills=kills,ticks=ticks,verified=True))
            finally:g.close()
    if not results:raise ValueError('No completed episodes')
    (root/'replay_check.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();verify(a.root)
