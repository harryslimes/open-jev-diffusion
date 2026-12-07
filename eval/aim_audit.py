"""Audit actual shot events, not action counts; classify hypotheses cautiously."""
import json
import math
from pathlib import Path
from collections import Counter


def main():
    rows=[]
    for p in sorted(Path('results/raw/ring-gemma-v1').glob('*/steps.jsonl')):
        steps=[json.loads(s) for s in p.read_text().splitlines()];streak_shots=0
        for i,r in enumerate(steps):
            if not r['fire']:streak_shots=0
            s=r['state_evaluation_only']
            angle=(math.degrees(math.atan2(s['target_y'],s['target_x']))-s['angle']+180)%360-180
            for event in r['events']:
                rows.append(dict(episode=p.parent.name,step=i,shot_tick=event['tick'],hit=event['hits'],
                    decision_start_error=angle,turn=r['turn_degrees'],fire_command=r['fire'],
                    shot_in_current_attack_streak=streak_shots+1 if r['fire'] else None,
                    model_fire_probability=r['model']['metadata']['option_probabilities']['fire'],
                    visible=r['visible_evaluation_only'],frame=str(p.parent/'frames'/f'{i:05d}.png')))
                streak_shots+=1
    misses=[r for r in rows if not r['hit']]
    report=dict(shots=rows,counts=dict(shots=len(rows),hits=len(rows)-len(misses),misses=len(misses),
        misses_over_5_degrees=sum(abs(r['decision_start_error'])>5 for r in misses),
        misses_confidence_above_99_percent=sum(r['model_fire_probability']>.99 for r in misses),
        shots_after_release=sum(not r['fire_command'] for r in rows)),
        caveats=['Decision-start angle is not exact shot angle when a turn was commanded.',
            'A preceding FIRE decision does not establish refire: pistol animation delays its first shot.',
            'Streak grouping is descriptive; engine probes are needed for causal attribution.'])
    Path('results/aim-miss-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['counts']))


if __name__=='__main__':main()
