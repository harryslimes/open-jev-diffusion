"""Audit compound controls and aggregate every predeclared text-state seed."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from doom.joint_actions import JointAction,fire_guard


def report(root):
    episodes=[]
    for p in sorted(root.glob('*/summary.json')):
        s=json.loads(p.read_text())
        rows=[json.loads(x) for x in (p.parent/'steps.jsonl').read_text().splitlines()]
        ticks=[json.loads(x) for x in (p.parent/'ticks.jsonl').read_text().splitlines()]
        for t in ticks:
            if t['inference_pending'] and any(t['controls']):raise RuntimeError('Controls held during inference')
        if s.get('fresh_fire_guard'):
            for row in rows:
                if row['executed']['fire']:
                    if not row['fire_guard_state'] or fire_guard(JointAction(**row['executed']),row['fire_guard_state']):
                        raise RuntimeError('Unverified shot executed')
        movement_ticks=sum(any(t['controls'][2:]) for t in ticks)
        both_ticks=sum(bool(t['controls'][1]) and any(t['controls'][2:]) for t in ticks)
        vetoes=Counter(v for r in rows for v in r['veto'])
        distance=sum(((b['position'][0]-a['position'][0])**2+(b['position'][1]-a['position'][1])**2)**.5 for a,b in zip(ticks,ticks[1:]))
        episodes.append(dict(seed=s['seed'],metrics=s['metrics'],latency_ms=s['latency_ms'],
            observation_age_ms=s['observation_age_ms'],peak_device_bytes=s['peak_device_bytes'],
            timing_valid=s['timing_valid'],realtime_ratio=s['realtime_ratio'],max_lag_ms=s['max_scheduling_lag_ms'],
            decisions=len(rows),movement_ticks=movement_ticks,move_fire_ticks=both_ticks,
            distance_units=distance,shot_proposals=sum(r['decision']['metadata']['joint']['fire'] for r in rows),
            executed_trigger_pulses=sum(r['executed']['fire'] for r in rows),vetoes=dict(vetoes)))
    if not episodes:raise ValueError('No episodes')
    aggregate={}
    for key in ('kills','rounds_fired','missed_rounds','survival_seconds','score'):
        xs=[e['metrics'][key] for e in episodes]
        aggregate[key]=dict(mean=statistics.mean(xs),sample_sd=statistics.stdev(xs) if len(xs)>1 else None)
    output=dict(episodes=episodes,aggregate=aggregate,
        caveat='Privileged text plus extra movement controls, not matched-information visual comparison; three exploratory seeds.')
    (root/'aggregate.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
