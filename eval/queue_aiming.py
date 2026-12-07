"""Queue a documented phase into a persistent lab; refuses overwrite."""
import argparse
import json
from pathlib import Path


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path)
    p.add_argument('--spec',type=Path,default=Path('configs/aiming_experiments.json'))
    p.add_argument('phase',choices=['development_frames','development_live','validation_frames','validation_live'])
    a=p.parse_args();spec=json.loads(a.spec.read_text())
    folder=a.output/'requests';folder.mkdir(parents=True,exist_ok=True)
    with (folder/f'{a.phase}.json').open('x') as f:json.dump(spec[a.phase],f,indent=2)
