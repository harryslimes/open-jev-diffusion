"""Aggregate matched ring trials without pooling privileged and model policies."""
import argparse
import json
from pathlib import Path
import statistics


def report(roots):
    groups={}
    for root in roots:
        for path in sorted(Path(root).glob('*/summary.json')):
            r=json.loads(path.read_text());groups.setdefault(r['controller'],[]).append(r)
    result={}
    for controller,rows in groups.items():
        targets=[t for r in rows for t in r['targets']]
        metrics={}
        for key in ('kills','misses','game_seconds','wall_seconds','decisions','rotation_degrees','turn_reversals'):
            values=[r[key] for r in rows]
            metrics[key]=dict(mean=statistics.mean(values),std=statistics.stdev(values) if len(values)>1 else None,values=values)
        result[controller]=dict(episodes=len(rows),completed_episodes=sum(r['complete'] for r in rows),
            seeds=[r['seed'] for r in rows],
            kills=sum(r['kills'] for r in rows),required_targets=6*len(rows),misses=sum(r['misses'] for r in rows),
            privileged=rows[0]['privileged_controller'],metrics=metrics,
            search_seconds=[t['search_ticks']/35 for t in targets if t['search_ticks'] is not None],
            aim_seconds_completed=[t['aim_ticks']/35 for t in targets if t['killed'] and t['aim_ticks'] is not None],
            unseen_censored=sum(t['first_visible_tick'] is None for t in targets),
            not_spawned=6*len(rows)-len(targets),
            note='Targets within an episode are dependent; do not treat pooled targets as independent episodes.')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=report(a.roots);a.output.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
