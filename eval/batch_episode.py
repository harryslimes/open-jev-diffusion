"""Cooperative live Doom instances sharing one batched policy. Fixed game ticks."""
from collections import deque
from dataclasses import asdict
import hashlib
import json
import time
import imageio.v2 as imageio
import numpy as np
from doom.env import DoomEnv
from doom.crosshair import add_crosshair
from .resources import ResourceMonitor
from .run_episode import write_json


def run_batch(policy,args,seeds,folders):
    if len(seeds)!=len(folders) or not seeds:raise ValueError('Aligned nonempty episode list required')
    if args.chunk!=1 or args.execute!=1:raise ValueError('Only one-step control supported')
    active=[];completed={};monitor=ResourceMonitor();monitor.start();batch_start=time.perf_counter()
    try:
        for seed,folder in zip(seeds,folders):
            env=DoomEnv(args.scenario,args.ticks,False)
            e=dict(env=env,seed=seed,folder=folder,history=deque(maxlen=4),latencies=[],
                   captures=[],decisions=0,reward=0.,start=time.perf_counter(),first_action=None)
            active.append(e)
            (folder/'frames').mkdir()
            e['writer']=imageio.get_writer(str(folder/'gameplay.mp4'),fps=35/args.ticks,codec='libx264')
            e['log']=(folder/'steps.jsonl').open('w',buffering=1)
            env.reset(seed,folder/'episode.lmp')
        policy.reset(active[0]['env'].info)
        while active:
            frames=[];states=[];captures=[]
            for e in active:
                t=time.perf_counter();frame,state=e['env'].observe()
                if getattr(args,'crosshair',False):frame=add_crosshair(frame)
                frames.append(frame);states.append(state);captures.append((time.perf_counter()-t)*1000)
            visible=[{} if args.observation=='pixels' else s for s in states]
            t=time.perf_counter()
            decisions=policy.act_batch(frames,visible,[list(e['history']) for e in active])
            latency=(time.perf_counter()-t)*1000
            if len(decisions)!=len(active):raise RuntimeError('Batch response count mismatch')
            finished=[]
            for e,frame,state,vs,cap,decision in zip(active,frames,states,visible,captures,decisions):
                env=e['env'];step=e['decisions'];decision.latency_ms=latency
                if len(decision.actions)!=1 or decision.actions[0] not in env.info['actions']:raise ValueError('Illegal batch action')
                action=decision.actions[0];e['latencies'].append(latency);e['captures'].append(cap)
                if e['first_action'] is None:e['first_action']=(time.perf_counter()-e['start'])*1000
                imageio.imwrite(e['folder']/f'frames/{step:05d}.png',frame);e['writer'].append_data(frame)
                before=env.game.get_episode_time();reward=env.step(action);after=env.state()
                e['log'].write(json.dumps(dict(step=step,decision_index=step,frame=f'frames/{step:05d}.png',
                    frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),state=state,policy_state=vs,
                    history=list(e['history']),action=action,decision=asdict(decision),reward=reward,next_state=after,
                    tick_before=before,tick_after=env.game.get_episode_time(),capture_ms=cap,terminal=env.done))+'\n')
                e['history'].append(action);e['reward']+=reward;e['decisions']+=1
                if env.done:
                    elapsed=time.perf_counter()-e['start']
                    summary=dict(seed=e['seed'],scenario=args.scenario,observation=args.observation,
                        purpose='evaluation',policy='diffusiongemma',mode='direct',ticks=args.ticks,chunk=1,execute=1,
                        requested_denoising_steps=args.steps,model=policy.metadata,reward=e['reward'],
                        decisions=e['decisions'],executions=e['decisions'],complete=True,final_state=after,
                        game_ticks=env.game.get_episode_time(),elapsed_seconds=elapsed,
                        effective_wall_policy_hz=e['decisions']/elapsed,time_to_first_action_ms=e['first_action'],
                        latency_ms={str(p):float(np.percentile(e['latencies'],p)) for p in (50,90,95)},
                        capture_ms_mean=float(np.mean(e['captures'])),peak_cuda_bytes=0,rss_bytes=monitor.peak_rss,
                        peak_device_used_bytes=monitor.peak_vram,peak_process_tree_rss_bytes=monitor.peak_rss,
                        vram_scope='shared model/device peak; not per-episode memory',invalid_actions=0,
                        video_timebase='simulation_time',crosshair=getattr(args,'crosshair',False),
                        prompt_condition=getattr(args,'prompt_condition','original'),concurrency=len(seeds),
                        latency_scope='whole batch service; fixed simulation ticks, no latency compensation')
                    write_json(e['folder']/'summary.json',summary);completed[e['seed']]=summary
                    e['log'].close();e['writer'].close();env.close();finished.append(e)
            active=[e for e in active if e not in finished]
        return [completed[s] for s in seeds],time.perf_counter()-batch_start
    finally:
        for e in active:
            if 'log' in e:e['log'].close()
            if 'writer' in e:e['writer'].close()
            e['env'].close()
        monitor.close()
