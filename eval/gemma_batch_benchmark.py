"""Batch 1/2/4 score consistency, service latency, and matched live Doom episodes."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import imageio.v2 as imageio
from doom.env import SCENARIOS
from policies.diffusiongemma import DiffusionGemmaPolicy
from .gepa_doom import Controller,INITIAL
from .batch_episode import run_batch
from .run_episode import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-seqs',type=int,default=4);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    policy=DiffusionGemmaPolicy(steps=1,max_num_seqs=a.max_seqs)
    info=dict(SCENARIOS['defend_the_center'],scenario='defend_the_center',ticks=8)
    policy.reset(info)
    source=Path('results/raw/gepa-gemma-sol-v2/episodes/0001-27042fa1beca-450')
    rows=[json.loads(s) for s in (source/'steps.jsonl').read_text().splitlines()]
    selected=rows[::max(1,len(rows)//8)][:8]
    frames=[imageio.imread(source/r['frame']) for r in selected]
    histories=[r['history'] for r in selected]
    policy.act_batch(frames[:1],[{}],histories[:1]) # warm-up excluded
    measurements=[];reference=None
    for size in [1,1,2,4]:
        if size>a.max_seqs:continue
        latencies=[];scores=[];start=time.perf_counter()
        for repeat in range(2):
            for offset in range(0,len(frames),size):
                f=frames[offset:offset+size];h=histories[offset:offset+size]
                t=time.perf_counter();out=policy.act_batch(f,[{} for _ in f],h)
                latencies.append((time.perf_counter()-t)*1000);scores.extend(d.scores for d in out)
        duration=time.perf_counter()-start;scores=np.array(scores)
        if reference is None:reference=scores
        measurements.append(dict(batch_size=size,requests=len(scores),elapsed_seconds=duration,
            requests_per_second=len(scores)/duration,latency_ms={str(p):float(np.percentile(latencies,p)) for p in (50,90,95)},
            argmax_agreement=float(np.mean(scores.argmax(1)==reference.argmax(1))),
            mean_absolute_probability_difference=float(np.abs(scores-reference).mean()),scores=scores.tolist()))
        write_json(a.output/'offline.json',dict(model=policy.metadata,source=str(source),measurements=measurements))
    live=[]
    for size in (1,2,4):
        if size>a.max_seqs:continue
        control=Controller(policy,INITIAL)
        args=SimpleNamespace(scenario='defend_the_center',ticks=8,observation='pixels',chunk=1,execute=1,
            steps=1,crosshair=False,prompt_condition='batch-diagnostic',policy='diffusiongemma',mode='direct')
        start=time.perf_counter();summaries=[]
        for offset in range(0,4,size):
            seeds=list(range(800+offset,800+min(4,offset+size)));folders=[]
            for seed in seeds:
                folder=a.output/f'batch{size}-{seed}';folder.mkdir();folders.append(folder)
            rows,_=run_batch(control,args,seeds,folders);summaries.extend(rows)
        seconds=time.perf_counter()-start
        live.append(dict(batch_size=size,elapsed_seconds=seconds,episodes_per_minute=240/seconds,
            kills=[s['final_state']['killcount'] for s in summaries],
            mean_episode_median_latency_ms=float(np.mean([s['latency_ms']['50'] for s in summaries])),
            peak_device_used_bytes=max(s['peak_device_used_bytes'] or 0 for s in summaries)))
        write_json(a.output/'live.json',live)


if __name__=='__main__':main()
