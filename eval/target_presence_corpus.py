"""Regression corpus mined from known failures, not an untouched accuracy set."""
import hashlib
import json
import math
from pathlib import Path
import shutil


def spaced(rows,n):
    if len(rows)<=n:return rows
    return [rows[round(i*(len(rows)-1)/(n-1))] for i in range(n)]


def main():
    root=Path('results/target-presence-v1');root.mkdir(exist_ok=False);(root/'frames').mkdir()
    examples=[]
    for seed in (3400,3401):
        folder=Path('results/raw/aim-lab-v1/05-live-validation')/f'{seed}-precision-zoom-pulse'
        rows=[json.loads(x) for x in (folder/'steps.jsonl').read_text().splitlines()]
        groups={'hard_negative':[],'clean_negative':[],'positive':[]};seen=set()
        for r in rows:
            image=folder/'frames'/f"{r['decision']:05d}.png";digest=hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in seen:continue
            seen.add(digest);s=r['state_evaluation_only']
            error=(math.degrees(math.atan2(s['target_y'],s['target_x']))-s['angle']+180)%360-180
            if not r['visible_evaluation_only']:
                group='hard_negative' if r['model']['metadata']['classification']!='absent' else 'clean_negative'
            elif abs(error)<15:group='positive'
            else:continue
            groups[group].append((r,image,digest))
        for group,limit in [('hard_negative',8),('clean_negative',4),('positive',12)]:
            for r,image,digest in spaced(groups[group],limit):
                name=f"{seed}-{r['decision']:05d}";dest=root/'frames'/f'{name}.png';shutil.copyfile(image,dest)
                examples.append(dict(id=name,frame=f'frames/{name}.png',frame_sha256=digest,
                    episode_group=f'known-regression-{seed}',split='development',label='present' if group=='positive' else 'absent',
                    category=group,acceptable_actions=[],source=str(image),tick=r['tick'],
                    label_source='logged engine visible target labels; positives constrained to central view'))
    (root/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in examples))
    (root/'manifest.json').write_text(json.dumps(dict(examples=len(examples),
        note='Both source episodes have been inspected and are development regressions. Fresh live seeds required for validation.',
        crosshair_already_present=True),indent=2))
    print(json.dumps(dict(examples=len(examples),counts={k:sum(r['category']==k for r in examples) for k in ('hard_negative','clean_negative','positive')})))


if __name__=='__main__':main()
