"""Verify artifact consistency; does not certify policy quality or causality."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image


def verify(root):
    verified=[]
    for path in Path(root).rglob('summary.json'):
        summary=json.loads(path.read_text());folder=path.parent
        rows=[json.loads(line) for line in (folder/'steps.jsonl').read_text().splitlines()]
        assert len(rows)==summary['executions']>1,folder
        assert rows[-1]['tick_after']>=rows[0]['tick_before']+8,folder
        assert (folder/'episode.lmp').stat().st_size>0,folder
        assert (folder/'gameplay.mp4').stat().st_size>0,folder
        assert len(set(row['frame_sha256'] for row in rows))>1,folder
        assert all(row['tick_after']>row['tick_before'] for row in rows),folder
        for row in rows[::max(1,len(rows)//5)]:
            frame=np.array(Image.open(folder/row['frame']).convert('RGB'))
            assert hashlib.sha256(frame.tobytes()).hexdigest()==row['frame_sha256'],folder
        verified.append(dict(path=str(folder),policy=summary['policy'],decisions=summary['decisions'],
                             replay_sha256=hashlib.sha256((folder/'episode.lmp').read_bytes()).hexdigest()))
    return verified


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='results/raw');p.add_argument('--output',default='results/evidence.json')
    a=p.parse_args();rows=verify(a.root);Path(a.output).write_text(json.dumps(rows,indent=2)+'\n')
    print(f'Verified {len(rows)} complete episodes')
