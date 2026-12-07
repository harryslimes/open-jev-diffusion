"""Replay recorded ring demos without the model and verify final kill counts."""
import argparse
import json
from pathlib import Path
import tempfile
import vizdoom as vzd


def verify(root):
    results=[]
    for path in sorted(root.glob('*/summary.json')):
        summary=json.loads(path.read_text());g=vzd.DoomGame()
        with tempfile.TemporaryDirectory(prefix='ring-replay-') as temp:
            g.set_doom_scenario_path(str(Path(summary.get('settings',{}).get('maps','configs/ring'))/str(summary['seed'])/'arena.wad'))
            g.set_doom_map('map01');g.set_doom_config_path(str(Path(temp)/'engine.ini'))
            g.set_window_visible(False);g.add_game_args('+fov 90');g.init()
            try:
                g.replay_episode(str(path.parent/'episode.lmp'));ticks=0;kills=0
                while not g.is_episode_finished():
                    kills=max(kills,int(g.get_game_variable(vzd.GameVariable.KILLCOUNT)))
                    g.advance_action();ticks+=1
                    if ticks>3000:raise RuntimeError('Replay exceeded expected duration')
                kills=max(kills,int(g.get_game_variable(vzd.GameVariable.KILLCOUNT)))
                if kills!=summary['kills']:raise RuntimeError(f'Replay mismatch {path}: kills={kills}, ticks={ticks}')
                results.append(dict(episode=str(path.parent),kills=kills,ticks=ticks,verified=True))
            finally:g.close()
    (root/'replay_check.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();verify(a.root)
