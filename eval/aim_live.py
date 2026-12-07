"""Bounded live jobs sharing the already-loaded frame-lab model."""
import json
from policies.gemma_alignment import GemmaAlignmentPolicy
from .ring_benchmark import run


def run_job(base,root,name,job):
    dest=root/name;dest.mkdir(exist_ok=False);rows=[]
    (dest/'plan.json').write_text(json.dumps(job,indent=2))
    for config in job['configs']:
        if config.get('presence_gate'):
            from policies.gemma_presence import PresenceGatedPolicy
            policy=PresenceGatedPolicy(base)
        else:policy=GemmaAlignmentPolicy(base,config.get('kind','perception'),config.get('zoom',False))
        policy.metadata.update(absent_action='TURN_RIGHT_LARGE',aim_settings=config)
        for seed in job['seeds']:
            rows.append(run(dest,seed,config['name'],policy,job.get('timeout',1050),
                capture=job.get('capture',True),settings=config))
            (dest/'episodes.json').write_text(json.dumps(rows,indent=2))
    (dest/'complete.json').write_text(json.dumps(dict(episodes=len(rows),job=job),indent=2))
