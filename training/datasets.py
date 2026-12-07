"""Episode-separated transitions from raw live logs; no adjacent-frame split."""
import json
from pathlib import Path


def episodes(root):
    for summary in sorted(Path(root).rglob('summary.json')):
        meta=json.loads(summary.read_text())
        if not meta.get('complete'): continue
        yield summary.parent,meta


def transitions(folder,horizon=1):
    rows=[json.loads(line) for line in (Path(folder)/'steps.jsonl').read_text().splitlines()]
    for index,row in enumerate(rows):
        yield dict(row,episode=str(folder),image=str(Path(folder)/row['frame']),
                   next_image=str(Path(folder)/rows[index+1]['frame']) if index+1<len(rows) else None,
                   future_actions=[r['action'] for r in rows[index:index+horizon]])


def split_episodes(root,heldout_seeds):
    train,val=[],[]
    for folder,meta in episodes(root):
        (val if meta['seed'] in heldout_seeds else train).append(folder)
    if not train or not val: raise ValueError('Need nonempty, disjoint episode train and validation sets')
    return train,val
