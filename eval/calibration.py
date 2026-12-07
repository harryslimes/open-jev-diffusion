"""Post-hoc combat score agreement with privileged oracle through native replays.

Oracle labels never enter the policy. This measures agreement with an imperfect
teacher, not calibrated probability of game success. Bootstrap episodes, not frames.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from doom.env import DoomEnv
from policies.openjev import OraclePolicy


def evaluate(folder):
    folder=Path(folder);summary=json.loads((folder/'summary.json').read_text())
    env=DoomEnv('defend_the_center',summary['ticks'],privileged=True)
    teacher=OraclePolicy();teacher.reset(env.info)
    nll=[];brier=[];correct=[];confidence=[];seen=set()
    try:
        env.game.replay_episode(str(folder/'episode.lmp'))
        for line in (folder/'steps.jsonl').read_text().splitlines():
            row=json.loads(line)
            if row['decision_index'] not in seen and row['decision']['scores'] is not None:
                frame,state=env.observe()
                label=env.info['actions'].index(teacher.act(frame,state,[]).actions[0])
                scores=np.array(row['decision']['scores']);scores/=scores.sum()
                nll.append(float(-np.log(max(scores[label],1e-12))))
                brier.append(float(((scores-np.eye(len(scores))[label])**2).sum()))
                correct.append(int(scores.argmax()==label));confidence.append(float(scores.max()))
                seen.add(row['decision_index'])
            env.game.advance_action(row['tick_after']-row['tick_before'])
    finally:env.close()
    if not nll:return None
    return dict(episode=str(folder),n=len(nll),nll=float(np.mean(nll)),brier=float(np.mean(brier)),
                accuracy=float(np.mean(correct)),mean_confidence=float(np.mean(confidence)),
                target='privileged_scripted_combat_oracle_not_game_success')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='results/raw');a=p.parse_args()
    rows=[]
    for summary in Path(a.root).rglob('summary.json'):
        meta=json.loads(summary.read_text())
        if meta['scenario']=='defend_the_center' and meta['policy'] not in ('oracle','cycle') and meta.get('purpose','evaluation')=='evaluation':
            result=evaluate(summary.parent)
            if result:rows.append(result)
    Path('results/oracle_calibration.json').write_text(json.dumps(rows,indent=2)+'\n')
