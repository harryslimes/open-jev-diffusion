"""Prepare one real-trace SDK smoke request without GPU or held-out feedback."""
import argparse
import json
from pathlib import Path
from eval.gepa_feedback import append_json,history,diversity_rule
from eval.gepa_doom import INITIAL,validate
from eval.run_episode import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'reflection').mkdir()
    write_json(a.output/'protocol.json',dict(initial=INITIAL,purpose='SDK integration smoke only, no gameplay claim'))
    protocol=json.loads((a.source/'protocol.json').read_text())
    for path in sorted(a.source.glob('episodes/*/summary.json')):
        row=json.loads(path.read_text());seed=row['seed']
        if seed in protocol['train_seeds']:split='train'
        elif seed in protocol['validation_seeds']:split='validation'
        else:continue
        append_json(a.output/'evaluation_outcomes.jsonl',dict(controller=json.dumps(row['model']['gepa_controller'],sort_keys=True),
            split=split,seed=seed,kills=row['final_state']['killcount']))
    result=json.loads((a.source/'search_result.json').read_text())
    for i,(candidate,score) in enumerate(zip(result['candidates'],result['val_aggregate_scores'])):
        append_json(a.output/'selection_events.jsonl',dict(event='validation',candidate_idx=i,candidate=candidate,average_score=score,
            provenance='completed search result; no inferred rejection labels'))
    request=json.loads((a.source/'reflection/request-01.json').read_text())
    request['outcome_history']=history(a.output)
    request['diversity']=diversity_rule(1,[],validate(INITIAL))
    write_json(a.output/'reflection/request-01.json',request)


if __name__=='__main__':main()
