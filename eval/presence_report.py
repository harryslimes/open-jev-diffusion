"""False-target metrics, including non-firing phantom aiming and call costs."""
import json
from pathlib import Path
import statistics


def main():
    root=Path('results/raw/presence-lab-v1');result={'frames':{},'live':{}}
    corpus={r['id']:r for r in map(json.loads,Path('results/target-presence-v1/frames.jsonl').read_text().splitlines())}
    path=root/'01-regression-frames'/'predictions.jsonl'
    if path.exists():
        rows=[json.loads(s) for s in path.read_text().splitlines()]
        for config in sorted({r['config'] for r in rows}):
            group=[r for r in rows if r['config']==config]
            neg=[r for r in group if r['label']=='absent'];pos=[r for r in group if r['label']=='present']
            result['frames'][config]=dict(n=len(group),negative_count=len(neg),positive_count=len(pos),
                false_target=sum(r['chosen']!='absent' for r in neg),true_target=sum(r['chosen']!='absent' for r in pos),
                false_fire=None if config=='presence-full' else sum(r['chosen']=='fire' for r in neg),
                median_ms=statistics.median(r['latency_ms'] for r in group),
                by_category={k:dict(n=sum(corpus[r['id']]['category']==k for r in group),
                    target_predictions=sum(corpus[r['id']]['category']==k and r['chosen']!='absent' for r in group))
                    for k in ('hard_negative','clean_negative','positive')})
    for job in sorted(root.iterdir()):
        if not job.is_dir():continue
        summaries=[]
        for path in sorted(job.glob('*/summary.json')):
            r=json.loads(path.read_text())
            summaries.append({k:r.get(k) for k in ('seed','controller','kills','misses','decisions','model_calls',
                'false_target_decisions','absent_observations','turn_reversals','game_seconds','wall_seconds','latency_ms')})
        if summaries:result['live'][job.name]=summaries
    Path('results/presence-summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
