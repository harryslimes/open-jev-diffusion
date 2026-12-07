"""Compact frame-diagnostic report, including generated answers without fallback."""
import argparse
import json
from pathlib import Path


def summarize(root):
    report={}
    for job in sorted(Path(root).glob('*/complete.json')):
        summary=json.loads((job.parent/'summary.json').read_text())
        rows=[json.loads(s) for s in (job.parent/'predictions.jsonl').read_text().splitlines()]
        spec=json.loads(job.read_text())
        for config in spec['job']['configs']:
            group=[r for r in rows if r['config']==config['name']]
            correct=lambda r:r['generated_choice']==r['label'] if config.get('kind')=='perception' else r['generated_choice'] in r['acceptable_actions']
            summary[config['name']]['generated_accuracy_including_invalid']=sum(correct(r) for r in group)/len(group)
            fire_action='fire' if config.get('kind')=='perception' else 'SHOOT'
            positives=[r for r in group if r['label']=='fire']
            negatives=[r for r in group if r['label']!='fire']
            summary[config['name']]['firing_counts']={
                'true_fire':sum(r['chosen']==fire_action for r in positives),
                'fire_opportunities':len(positives),
                'false_fire':sum(r['chosen']==fire_action for r in negatives),
                'nonfire_opportunities':len(negatives)}
        reference={r['id']:r for r in rows if r['config']=='control-identity'}
        family=lambda a:'LEFT' if a.startswith('TURN_LEFT') else 'RIGHT' if a.startswith('TURN_RIGHT') else a
        for name in ('control-rotate','control-reverse','control-relabel'):
            group=[r for r in rows if r['config']==name]
            if group and reference:
                summary[name]['semantic_disagreement_vs_identity']=sum(family(r['chosen'])!=family(reference[r['id']]['chosen']) for r in group)/len(group)
        report[job.parent.name]=dict(seconds=spec['seconds'],canvas=spec['canvas'],split=spec['job']['split'],metrics=summary)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+');p.add_argument('--output',required=True);a=p.parse_args()
    report={root:summarize(root) for root in a.roots}
    Path(a.output).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
