"""Per-action latency and paired outcomes for bounded presence reuse."""
import argparse
import json
from pathlib import Path
import numpy as np


def stats(values):
    return dict(n=len(values),mean_ms=float(np.mean(values)),median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95))) if values else None


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,default=Path('results/gemma-conditional-summary.json'))
    p.add_argument('--conditional-root',type=Path,help='Use independent clean-cache production reproduction for conditional combat timings');a=p.parse_args()
    rows=[];traces={}
    for kind in ('always_verify','conditional'):
        folder=a.conditional_root if kind=='conditional' and a.conditional_root else a.root/kind
        for path in sorted(folder.glob('defend_the_center-*/summary.json')):
            s=json.loads(path.read_text());records=[json.loads(x) for x in path.with_name('steps.jsonl').read_text().splitlines()]
            traces[kind,s['seed']]=[(r['tick'],r['turn_degrees'],r['fire']) for r in records]
            rows.append(dict(controller=kind,seed=s['seed'],metrics=s['metrics'],decisions=len(records),model_calls=s['model_calls'],
                latency=stats([r['latency_ms'] for r in records]),
                by_calls={str(n):stats([r['latency_ms'] for r in records if r['decision']['metadata']['model_calls']==n]) for n in (1,2)},
                by_action={action:stats([r['latency_ms'] for r in records if ('fire' if r['fire'] else 'search' if r['decision']['metadata']['classification']=='absent' else 'aim')==action]) for action in ('aim','search','fire')},
                unverified_firing_decisions=sum(r['fire'] and r['decision']['metadata'].get('gate',{}).get('classification')!='present' for r in records),
                reused_confirmations=sum(r['decision']['metadata'].get('presence_reused',False) for r in records),
                shot_vetoes=sum(r['decision']['metadata'].get('shot_veto',False) for r in records),
                peak_device_bytes=s['peak_device_bytes'],source=str(path.parent),mm_cache=s.get('mm_cache','not reset explicitly')))
    for row in rows:
        key=('always_verify',row['seed'])
        row['same_control_trace_as_always_verify']=key in traces and traces[row['controller'],row['seed']]==traces[key]
    aggregate={}
    for kind in ('always_verify','conditional'):
        group=[r for r in rows if r['controller']==kind]
        if group:aggregate[kind]={k:dict(mean=float(np.mean([r['metrics'][k] for r in group])),sample_sd=float(np.std([r['metrics'][k] for r in group],ddof=1)) if len(group)>1 else None) for k in ('kills','missed_rounds','survival_seconds')}
    ring={kind:[json.loads(p.read_text()) for p in (a.root/kind/'ring').glob('*/summary.json')] for kind in ('always_verify','conditional')}
    result=dict(episodes=rows,aggregate=aggregate,ring=ring,engine_selection=json.loads((a.root/'engine_selection.json').read_text()),
        caveat='Three paired seeds on one combat scenario; descriptive pilot, not a generalisation claim. Physics paused during inference.')
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
