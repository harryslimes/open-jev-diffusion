"""Aggregate frozen paused versus wall-clock combat; retain all seeds."""
import argparse
import json
from pathlib import Path
import statistics


def aggregate(root,reference):
    episodes=[]
    for path in sorted(root.glob('*/summary.json')):
        live=json.loads(path.read_text())
        paused=json.loads((reference/path.parent.name/'summary.json').read_text())
        ticks=[json.loads(line) for line in (path.parent/'ticks.jsonl').read_text().splitlines()]
        if any(t['inference_pending'] and (t['action']!='WAIT' or t['turn_degrees']!=0) for t in ticks):
            raise RuntimeError('Controls were held during inference')
        episodes.append(dict(seed=live['seed'],paused=paused['metrics'],realtime=live['metrics'],
            inference_ms=live['inference_ms'],observation_age_ms=live['observation_age_ms'],
            scheduling_lag_ms=live['scheduling_lag_ms'],max_scheduling_lag_ms=live['max_scheduling_lag_ms'],
            realtime_ratio=live['realtime_ratio'],timing_valid=live['timing_valid'],
            inference_wait_ticks=sum(t['inference_pending'] for t in ticks),
            controls_released_during_inference=True,peak_device_bytes=live['peak_device_bytes']))
    if not episodes:raise ValueError('No episodes')
    summary={}
    for mode in ('paused','realtime'):
        summary[mode]={}
        for metric in ('kills','missed_rounds','rounds_fired','survival_seconds'):
            values=[e[mode][metric] for e in episodes]
            summary[mode][metric]=dict(mean=statistics.mean(values),sample_sd=statistics.stdev(values) if len(values)>1 else None)
    result=dict(episodes=episodes,aggregate=summary,
        caveat='Three seeds, one scenario; wall-clock jitter can change trajectories. No statistical superiority claim.')
    (root/'comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    p.add_argument('--reference',type=Path,default=Path('results/raw/gemma-conditional-clean-v1'))
    args=p.parse_args();aggregate(args.root,args.reference)
