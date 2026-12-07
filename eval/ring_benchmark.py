"""Repeated search/aim/kill benchmark with engine-tick replay and scoring."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import imageio.v2 as imageio
import numpy as np
from doom.ring import RingEnv
from doom.crosshair import add_crosshair
from doom.combat import ACTIONS
from .resources import ResourceMonitor


def run(root,seed,controller,policy=None,timeout=2100,capture=True,settings=None):
    settings=settings or {}
    folder=root/f'{seed}-{controller}';folder.mkdir(parents=True,exist_ok=False);(folder/'frames').mkdir()
    env=RingEnv(Path(settings.get('maps','configs/ring'))/str(seed)/'arena.wad',folder,seed,timeout)
    if policy:policy.set_noise_replicate(11);policy.reset(dict(actions=ACTIONS))
    monitor=ResourceMonitor();monitor.start();latencies=[];decisions=0;reversals=0;last_direction=0;rows=[]
    started=time.perf_counter()
    try:
        writer=imageio.get_writer(str(folder/'gameplay.mp4'),fps=35,codec='libx264') if capture else nullcontext(None)
        with writer as video, (folder/'steps.jsonl').open('w',buffering=1) as log:
            while not env.done:
                frame=add_crosshair(np.array(env.game.get_state().screen_buffer,copy=True))
                state=env.state();visible=bool(env.visible());meta={};mark=time.perf_counter()
                if controller=='blind_sweep':turn,fire=6.,True
                elif controller=='oracle_search':
                    if not visible:turn,fire=30.,False
                    else:
                        angle=math.degrees(math.atan2(state['target_y'],state['target_x']))
                        error=(angle-state['angle']+180)%360-180
                        turn,fire=(-float(np.clip(error,-6,6)),False) if abs(error)>1 else (0.,True)
                else:
                    decision=policy.act(frame,{},[]);meta=asdict(decision)
                    label=decision.metadata['classification']
                    if label=='fire' and decision.metadata['option_probabilities']['fire']<settings.get('threshold',0):
                        probs=decision.metadata['option_probabilities']
                        label='near_left' if sum(probs.get(k,0) for k in ('left','near_left'))>sum(probs.get(k,0) for k in ('right','near_right')) else 'near_right'
                    aim=settings.get('aim_turn',6.);fine=settings.get('fine_turn',aim)
                    turn,fire={'absent':(30.,False),'left':(-aim,False),'right':(aim,False),
                        'near_left':(-fine,False),'near_right':(fine,False),'fire':(0.,True)}[label]
                elapsed=(time.perf_counter()-mark)*1000;latencies.append(elapsed)
                direction=int(np.sign(turn))
                if direction and last_direction and direction!=last_direction:reversals+=1
                if direction:last_direction=direction
                if capture:imageio.imwrite(folder/'frames'/f'{decisions:05d}.png',frame)
                before=env.tick
                if fire and settings.get('pulse'):
                    events,frames=env.step(0,True,ticks=1)
                    more_events,more_frames=env.step(0,False,ticks=23)
                    events+=more_events;frames+=more_frames
                else:events,frames=env.step(turn,fire)
                if capture:
                    for f in frames:video.append_data(add_crosshair(f))
                row=dict(decision=decisions,tick=before,wave=int(state['wave']),state_evaluation_only=state,
                    visible_evaluation_only=visible,turn_degrees=turn,fire=fire,latency_ms=elapsed,
                    model=meta,events=events)
                log.write(json.dumps(row)+'\n');rows.append(row);decisions+=1
        if env.active:env.finish_target(False)
        for target in env.rows:
            target['decisions']=sum(r['wave']==target['wave'] for r in rows)
            target['missed_rounds']=target['rounds']-target['hits']
        summary=dict(seed=seed,controller=controller,kills=int(env.state()['killcount']),
            targets_completed=sum(r['killed'] for r in env.rows),targets_required=6,
            rounds=env.rounds,hits=env.hits,misses=env.rounds-env.hits,decisions=decisions,
            game_seconds=env.tick/35,wall_seconds=time.perf_counter()-started,
            rotation_degrees=env.rotation,turn_reversals=reversals,targets=env.rows,
            latency_ms={str(p):float(np.percentile(latencies,p)) for p in (50,90,95)},
            model=dict(policy.metadata) if policy else None,
            peak_device_bytes=monitor.peak_vram,privileged_controller=controller=='oracle_search',
            physics='paused during inference',video='every executed engine tick, 35 fps simulation time' if capture else None,
            timeout_ticks=timeout,complete=env.state()['complete']==1,settings=settings,
            false_target_decisions=sum(not r['visible_evaluation_only'] and r['model'].get('metadata',{}).get('classification','absent')!='absent' for r in rows),
            absent_observations=sum(not r['visible_evaluation_only'] for r in rows),
            model_calls=sum(r['model'].get('metadata',{}).get('model_calls',1 if policy else 0) for r in rows),
            checks='hidden spawn; exactly one live target; stationary target; fixed player; no damage; unambiguous shot accounting')
        (folder/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k not in ('targets','model')}),flush=True)
        return summary
    finally:env.close();monitor.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gemma',action='store_true');p.add_argument('--seeds',nargs='+',type=int,default=[3100,3101,3102])
    p.add_argument('--fast',action='store_true',help='Skip PNG/MP4 encoding; retain telemetry and engine replay')
    p.add_argument('--timeout',type=int,default=2100);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    kinds=['gemma_search'] if a.gemma else ['oracle_search','blind_sweep']
    (a.output/'plan.json').write_text(json.dumps(dict(seeds=a.seeds,controllers=kinds,targets=6,
        search_turn=30,aim_turn=6,action_ticks=4,timeout=a.timeout,split='initial development validation; no heldout claim'),indent=2))
    policy=None
    if a.gemma:
        from policies.diffusiongemma import DiffusionGemmaPolicy
        from policies.gemma_alignment import GemmaAlignmentPolicy
        policy=GemmaAlignmentPolicy(DiffusionGemmaPolicy(steps=1,chunk=32,max_num_seqs=1,
            moe_backend='flashinfer_cutlass',deterministic_moe=True),'perception')
        policy.metadata.update(absent_action='TURN_RIGHT_LARGE',search_controller='persistent clockwise 30 degrees; visible alignment 6 degrees')
    results=[]
    for seed in a.seeds:
        for kind in kinds:
            results.append(run(a.output,seed,kind,policy,a.timeout,capture=not a.fast))
            (a.output/'episodes.json').write_text(json.dumps(results,indent=2))
    (a.output/'complete.json').write_text(json.dumps(dict(episodes=len(results)),indent=2))


if __name__=='__main__':main()
