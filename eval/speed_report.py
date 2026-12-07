"""Aggregate engine speed experiments without mixing cold/profiled timings."""
import argparse
import json
from pathlib import Path
import numpy as np


def trace(folder):
    return [(r['tick'],r['turn_degrees'],r['fire'],r['decision']['metadata']['classification'])
            for s in (folder/'steps.jsonl').read_text().splitlines() for r in [json.loads(s)]]


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('results/gemma-speed-summary.json'));a=p.parse_args()
    baseline=Path('results/raw/presence-combat-v1');root=Path('results/raw/gemma-speed-vision-v1')
    report={'episodes':[],'frame_checks':{},'selection_note':'Exact-shape graph default preserves reference decisions; evaluate cuDNN numerical changes separately.'}
    for backend in ('original','default','cudnn'):
        folder=baseline if backend=='original' else Path('results/raw/gemma-speed-vision-v2/cudnn') if backend=='cudnn' else root/backend
        if (folder/'summary.json').exists():report['frame_checks'][backend]=json.loads((folder/'summary.json').read_text())
        for seed in (3600,3601):
            episode=folder/f'defend_the_center-{seed}'
            if not (episode/'summary.json').exists():continue
            s=json.loads((episode/'summary.json').read_text())
            records=[json.loads(line) for line in (episode/'steps.jsonl').read_text().splitlines()]
            by_calls={}
            for calls in (1,2):
                vals=[r['latency_ms'] for r in records if r['decision']['metadata']['model_calls']==calls]
                if vals:by_calls[str(calls)]={'n':len(vals),'median_ms':float(np.median(vals)),'p95_ms':float(np.percentile(vals,95))}
            report['episodes'].append(dict(backend=backend,seed=seed,metrics=s['metrics'],latency_ms=s['latency_ms'],
                by_model_calls=by_calls,decisions=s['decisions'],peak_device_bytes=s['peak_device_bytes'],
                same_control_trace_as_original=trace(episode)==trace(baseline/episode.name)))
    a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
