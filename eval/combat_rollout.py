"""Instrumented batched combat with independent turn increments and shot duration."""
from collections import deque,Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import imageio.v2 as imageio
import numpy as np
from doom.combat import CombatEnv
from doom.crosshair import add_crosshair
from .resources import ResourceMonitor
from .run_episode import write_json


def rollout(base,config,scenario,seeds,noise_seed,folders,visual='normal',scripted=None):
    from .combat_checks import choose
    rows=[];active=[];monitor=ResourceMonitor();monitor.start();start=time.perf_counter()
    if base is not None:base.set_noise_replicate(noise_seed)
    try:
        for seed,folder in zip(seeds,folders):
            folder.mkdir(parents=True,exist_ok=False);(folder/'frames').mkdir()
            env=CombatEnv(scenario,seed,folder,config['ticks'],privileged=scripted=='oracle')
            e=dict(env=env,seed=seed,folder=folder,history=deque(maxlen=4),count=0,latencies=[],events=[],samples=[],reward=0.,
                writer=imageio.get_writer(str(folder/'gameplay.mp4'),fps=35,codec='libx264'),
                log=(folder/'steps.jsonl').open('w',buffering=1),first_frame=None)
            active.append(e)
        info=dict(active[0]['env'].info,task=config['prompt'])
        if base is not None:base.reset(info)
        while active:
            frames=[];states=[];inputs=[]
            for e in active:
                frame,state=e['env'].observe()
                if config['crosshair']:frame=add_crosshair(frame)
                if e['first_frame'] is None:e['first_frame']=frame.copy()
                frames.append(frame);states.append(state)
                inputs.append(e['first_frame'] if visual=='frozen' else np.full_like(frame,127) if visual=='blank' else frame)
            mark=time.perf_counter()
            if scripted:
                from policies.base import PolicyDecision
                decisions=[PolicyDecision([choose(e['env'],scripted,e['count'])]) for e in active]
            else:
                decisions=base.act_batch(inputs,[{} for _ in active],[list(e['history']) for e in active])
                for d in decisions:
                    d.metadata['unadjusted_scores']=d.scores.copy()
                    z=np.log(np.clip(d.scores,1e-12,1));z[info['actions'].index('SHOOT')]+=config['shoot_bias']
                    p=np.exp(z-z.max());p/=p.sum();d.scores=p.tolist();d.actions=[info['actions'][int(p.argmax())]]
            latency=(time.perf_counter()-mark)*1000;finished=[]
            for e,frame,model_frame,state,d in zip(active,frames,inputs,states,decisions):
                env=e['env'];index=e['count'];before=env.start_tick+env.elapsed_ticks;action=d.actions[0]
                d.latency_ms=latency;e['latencies'].append(latency)
                relative=f'frames/{index:05d}.png';imageio.imwrite(e['folder']/relative,frame)
                reward,events=env.step(action);after=env.start_tick+env.elapsed_ticks
                for _ in range(after-before):e['writer'].append_data(frame)
                record=dict(step=index,decision_index=index,frame=relative,frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
                    model_frame_sha256=hashlib.sha256(model_frame.tobytes()).hexdigest(),state=state,policy_state={},history=list(e['history']),
                    action=action,decision=asdict(d),reward=reward,next_state=env.state(),tick_before=before,tick_after=after,events=events,terminal=env.done)
                e['log'].write(json.dumps(record)+'\n');e['samples'].append(record);e['reward']+=reward;e['count']+=1;e['history'].append(action)
                if env.done:
                    metrics=env.metrics();duration=time.perf_counter()-start
                    summary=dict(seed=e['seed'],noise_seed=noise_seed,scenario=scenario,controller=config,visual=visual,scripted=scripted,
                        metrics=metrics,complete=True,decisions=e['count'],executions=e['count'],ticks=config['ticks'],
                        policy='diffusiongemma' if base else scripted,mode='direct',observation='pixels',chunk=1,execute=1,
                        requested_denoising_steps=1,model=dict(base.metadata) if base else {},reward=e['reward'],
                        action_durations=info['action_durations'],final_state=env.state(),game_ticks=after,
                        elapsed_seconds=duration,effective_wall_policy_hz=e['count']/duration,
                        latency_ms={str(p):float(np.percentile(e['latencies'],p)) for p in (50,90,95)},
                        peak_device_used_bytes=monitor.peak_vram,peak_process_tree_rss_bytes=monitor.peak_rss,
                        concurrency=len(seeds),video_timebase='simulation_time, variable action durations',
                        physics_timing='one engine tick per accounting step; game pauses for inference',
                        score_version='combat-v3')
                    write_json(e['folder']/'summary.json',summary);write_json(e['folder']/'shot_events.json',env.events)
                    trace=dict(seed=e['seed'],noise_seed=noise_seed,scenario=scenario,**metrics,latency_ms=summary['latency_ms'],
                        episode=str(e['folder']),actions=dict(Counter(r['action'] for r in e['samples'])),
                        sampled_decisions=[dict(step=r['step'],action=r['action'],scores=r['decision']['scores'],
                            frame=str(e['folder']/r['frame']),events=r['events'],health=r['state']['health'],ammo=r['state']['selected_weapon_ammo'])
                            for r in e['samples'][::max(1,len(e['samples'])//8)]][:9])
                    rows.append(trace);print(json.dumps(dict(episode=str(e['folder']),**metrics)),flush=True)
                    e['writer'].close();e['log'].close();env.close();finished.append(e)
            active=[e for e in active if e not in finished]
        return [next(r for r in rows if r['seed']==seed) for seed in seeds]
    finally:
        for e in active:e['writer'].close();e['log'].close();e['env'].close()
        monitor.close()
