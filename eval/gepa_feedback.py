"""Search-only outcome ledger and deterministic exploration coverage."""
from collections import defaultdict
import json
from pathlib import Path
import statistics


def append_json(path,row):
    with Path(path).open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')


class OutcomeCallbacks:
    def __init__(self,path):self.path=path
    def on_candidate_accepted(self,event):append_json(self.path,dict(event='accepted',**event))
    def on_candidate_rejected(self,event):append_json(self.path,dict(event='rejected',**event))
    def on_valset_evaluated(self,event):
        append_json(self.path,dict(event='validation',**{k:v for k,v in event.items() if k!='outputs_by_val_id'}))


def history(root):
    groups=defaultdict(list)
    path=Path(root)/'evaluation_outcomes.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r['split'] not in ('train','validation'):continue
            groups[(r['controller'],r['split'])].append(r)
    summaries=[]
    for (controller,split),rows in groups.items():
        scores=[r['kills'] for r in rows]
        summaries.append(dict(controller=json.loads(controller),split=split,evaluations=len(rows),
            mean_kills=statistics.mean(scores),std_kills=statistics.stdev(scores) if len(scores)>1 else None,
            per_seed=[dict(seed=r['seed'],kills=r['kills']) for r in rows],
            caution='Repeated seeds are repeated measurements, not independent episodes/maps.'))
    events=Path(root)/'selection_events.jsonl'
    return dict(evaluations=summaries,selection_events=[json.loads(s) for s in events.read_text().splitlines()] if events.exists() else [])


def diversity_rule(number,prior,initial):
    """Alternate forced new timing/overlay coverage with unrestricted refinement."""
    seen=[initial]+prior
    if number%2==0:return dict(mode='refine',instruction='Refine a promising candidate using measured outcomes; do not repeat an identical controller.')
    pairs=[(t,c) for t in (4,8,16,2) for c in (False,True)]
    pair=min(pairs,key=lambda x:sum((c['ticks'],c['crosshair'])==x for c in seen))
    return dict(mode='explore',required_ticks=pair[0],required_crosshair=pair[1],
        instruction='Test this under-explored timing/overlay combination. You choose the prompt and firing bias; honour the required fields.')
