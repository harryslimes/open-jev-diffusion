"""Live synchronous Doom; simulation Hz is explicitly distinct from wall-clock Hz."""
import argparse
from collections import deque
from dataclasses import asdict
import hashlib
import importlib
import json
import platform
from pathlib import Path
import random
import time
import traceback

import imageio.v2 as imageio
import numpy as np
import psutil
import torch
from doom.env import DoomEnv
from .resources import ResourceMonitor

REGISTRY = {
    'openjev': ('policies.openjev', 'OpenJEVPolicy'),
    'oracle': ('policies.openjev', 'OraclePolicy'),
    'cycle': ('policies.fixed_cycle','FixedCyclePolicy'),
    'diffusiongemma': ('policies.diffusiongemma', 'DiffusionGemmaPolicy'),
    'dream_vla': ('policies.dream_vla', 'DreamVLAPolicy'),
    'llada_v': ('policies.llada_v', 'LLaDAVPolicy'),
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def run(policy, args, seed, folder):
    env = DoomEnv(args.scenario, args.ticks, args.observation == 'privileged_labels')
    history = deque(maxlen=4)
    latencies, preprocessing = [], []
    reward, decisions, executions = 0., 0, 0
    start = time.perf_counter()
    monitor = ResourceMonitor()
    monitor.start()
    writer = imageio.get_writer(str(folder/'gameplay.mp4'), fps=35/args.ticks, codec='libx264')
    frames = folder/'frames'
    frames.mkdir()
    try:
        policy.reset(env.info)
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        env.reset(seed, folder/'episode.lmp')
        with (folder/'steps.jsonl').open('w', buffering=1) as log:
            while not env.done:
                t = time.perf_counter()
                frame, state = env.observe()
                if getattr(args, 'crosshair', False):
                    from doom.crosshair import add_crosshair
                    frame = add_crosshair(frame)
                capture_ms = (time.perf_counter()-t)*1000
                visible_state = {} if args.observation == 'pixels' else state
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                mark = time.perf_counter()
                decision = policy.act(frame, visible_state, list(history))
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                decision.latency_ms = (time.perf_counter()-mark)*1000
                latencies.append(decision.latency_ms)
                preprocessing.append(capture_ms)
                if not decision.actions or any(a not in env.info['actions'] for a in decision.actions):
                    raise ValueError(f'Policy returned illegal action chunk: {decision.actions}')
                if decisions == 0:
                    first_action_ms = (time.perf_counter()-start)*1000
                for chunk_index, action in enumerate(decision.actions[:args.execute]):
                    if env.done:
                        break
                    if chunk_index:
                        frame, state = env.observe()
                    imageio.imwrite(frames/f'{executions:05d}.png', frame)
                    writer.append_data(frame)
                    before = env.game.get_episode_time()
                    r = env.step(action)
                    next_state = env.state()
                    record = dict(step=executions, decision_index=decisions, frame=f'frames/{executions:05d}.png',
                                  frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(), state=state,
                                  policy_state=visible_state, history=list(history), action=action,
                                  decision=asdict(decision), reward=r, next_state=next_state,
                                  tick_before=before, tick_after=env.game.get_episode_time(), capture_ms=capture_ms,
                                  terminal=env.done)
                    log.write(json.dumps(record, allow_nan=False)+'\n')
                    reward += r
                    executions += 1
                    history.append(action)
                decisions += 1
                if decisions % 25 == 0:
                    print(json.dumps(dict(seed=seed, decisions=decisions, reward=reward,
                                          latency_ms=decision.latency_ms)), flush=True)
            elapsed = time.perf_counter()-start
            summary = dict(seed=seed, scenario=args.scenario, observation=args.observation,
                           purpose=getattr(args,'purpose','evaluation'),
                           policy=args.policy, mode=args.mode, ticks=args.ticks, chunk=args.chunk,
                           execute=args.execute, requested_denoising_steps=args.steps,
                           model=policy.metadata, reward=reward, decisions=decisions, executions=executions,
                           complete=True, final_state=env.state(), game_ticks=env.game.get_episode_time(),
                           elapsed_seconds=elapsed, effective_wall_policy_hz=decisions/elapsed,
                           simulated_policy_hz=decisions/(env.game.get_episode_time()/35), time_to_first_action_ms=first_action_ms,
                           latency_ms={str(p):float(np.percentile(latencies, p)) for p in [50,90,95]},
                           capture_ms_mean=float(np.mean(preprocessing)),
                           peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
                           rss_bytes=psutil.Process().memory_info().rss,
                           peak_device_used_bytes=monitor.peak_vram, peak_process_tree_rss_bytes=monitor.peak_rss,
                           vram_scope='device-wide sampled at 100ms; CUDA allocation is caller process only',
                           invalid_actions=0, video_timebase='simulation_time',
                           crosshair=getattr(args,'crosshair',False),
                           prompt_condition=getattr(args,'prompt_condition','original'),
                           hardware=platform.platform(), torch_version=torch.__version__,
                           torch_cpu_threads=torch.get_num_threads())
            write_json(folder/'summary.json', summary)
            print(json.dumps(summary), flush=True)
            return summary
    finally:
        writer.close()
        env.close()
        monitor.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', choices=REGISTRY, required=True)
    p.add_argument('--scenario', default='defend_the_center')
    p.add_argument('--observation', choices=['pixels','pixels_state','privileged_labels'], default='pixels')
    p.add_argument('--mode', choices=['direct','generate','adapted'], default='direct')
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--seed', type=int, default=100)
    p.add_argument('--ticks', type=int, default=4)
    p.add_argument('--steps', type=int, default=1)
    p.add_argument('--chunk', type=int, default=1)
    p.add_argument('--execute', type=int, default=1)
    p.add_argument('--head')
    p.add_argument('--parse-mode',choices=['strict','leading'],default='leading')
    p.add_argument('--purpose', choices=['evaluation','training'],default='evaluation')
    p.add_argument('--vision-mode', choices=['upstream','pad'], default='upstream')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if min(args.episodes, args.steps, args.chunk, args.execute, args.ticks) < 1 or args.execute > args.chunk:
        p.error('Positive limits required; execute must not exceed chunk')
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'config.json', {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    try:
        module, cls = REGISTRY[args.policy]
        started = time.perf_counter()
        load_monitor=ResourceMonitor();load_monitor.start()
        config = dict(vars(args))
        if args.mode == 'adapted': config['mode']='direct'
        policy = getattr(importlib.import_module(module), cls)(**config)
        if args.mode == 'adapted':
            from policies.calibrated import CalibratedPolicy
            policy = CalibratedPolicy(policy,args.head)
        policy.metadata['load_seconds'] = time.perf_counter()-started
        load_monitor.close()
        policy.metadata['load_peak_process_tree_rss_bytes']=load_monitor.peak_rss
        policy.metadata['load_peak_device_used_bytes']=load_monitor.peak_vram
        summaries = []
        for seed in range(args.seed, args.seed+args.episodes):
            folder = args.output/f'episode-{seed}'
            folder.mkdir()
            summaries.append(run(policy,args,seed,folder))
        write_json(args.output/'episodes.json', summaries)
    except Exception:
        (args.output/'failure.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__': main()
