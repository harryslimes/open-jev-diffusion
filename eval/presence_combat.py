"""Frozen ring controller transferred to stock moving-enemy combat; no tuning."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from doom.combat import CombatEnv
from doom.crosshair import add_crosshair
from eval.resources import ResourceMonitor


def control(label):
    return {'absent':(30.,False),'left':(-6.,False),'near_left':(-2.,False),
            'fire':(0.,True),'near_right':(2.,False),'right':(6.,False)}[label]


def caption(frame,text):
    out=Image.new('RGB',(640,528));out.paste(Image.fromarray(add_crosshair(frame)),(0,48))
    ImageDraw.Draw(out).text((8,6),text,fill='white')
    return np.array(out)


def run(policy,root,seed):
    policy.base.llm.reset_mm_cache()
    folder=root/f'defend_the_center-{seed}';folder.mkdir();(folder/'frames').mkdir()
    env=CombatEnv('defend_the_center',seed,folder,fire_ticks=1)
    monitor=ResourceMonitor();monitor.start();rows=[];last_frame=None
    policy.set_noise_replicate(11);policy.reset(env.info)
    try:
        with imageio.get_writer(str(folder/'gameplay.mp4'),fps=35,codec='libx264') as video, (folder/'steps.jsonl').open('w',buffering=1) as log:
            while not env.done:
                frame,state=env.observe();observation=add_crosshair(frame)
                start=time.perf_counter();decision=policy.act(observation,{},[])
                latency=(time.perf_counter()-start)*1000
                label=decision.metadata['classification'];turn,fire=control(label)
                imageio.imwrite(folder/'frames'/f'{len(rows):05d}.png',observation)
                def capture(f):
                    nonlocal last_frame
                    last_frame=f
                    video.append_data(caption(f,f'Presence + precision | seed {seed} | SIMULATION TIME (inference paused)\nDecision: {label} | {latency:.0f} ms | kills {env.state()["killcount"]:.0f}'))
                before=env.elapsed_ticks
                if fire:
                    _,events=env.step('SHOOT',duration=1,frame_callback=capture)
                    _,more=env.step('WAIT',duration=23,frame_callback=capture);events+=more
                else:
                    _,events=env.step('WAIT',turn_degrees=turn,duration=4,frame_callback=capture)
                row=dict(index=len(rows),tick=before,decision=asdict(decision),latency_ms=latency,
                    turn_degrees=turn,fire=fire,state_evaluation_only=state,next_state=env.state(),events=events)
                rows.append(row);log.write(json.dumps(row)+'\n')
                if len(rows)%25==0:print(json.dumps(dict(seed=seed,decisions=len(rows),ticks=env.elapsed_ticks,kills=env.state()['killcount'])),flush=True)
            metrics=env.metrics()
            latency={str(p):float(np.percentile([r['latency_ms'] for r in rows],p)) for p in (50,90,95)}
            summary=dict(seed=seed,scenario='defend_the_center',metrics=metrics,latency_ms=latency,
                decisions=len(rows),model_calls=sum(r['decision']['metadata']['model_calls'] for r in rows),
                model=policy.metadata,peak_device_bytes=monitor.peak_vram,final_state=env.state(),
                ended_by='death' if env.game.is_player_dead() else 'episode end / timeout',
                physics='paused during inference',mm_cache='reset before episode',video='pre-tick engine frames at 35fps; terminal state explicitly shown on end card')
            card=Image.new('RGB',(640,528));draw=ImageDraw.Draw(card)
            draw.multiline_text((28,160),f'EPISODE COMPLETE - seed {seed}\n{summary["ended_by"]}\nKills: {metrics["kills"]:.0f} | missed rounds: {metrics["missed_rounds"]}\nDecision median: {latency["50"]:.0f} ms | p95: {latency["95"]:.0f} ms\nSimulation time; inference pauses omitted.\nFinal engine tick may not have a renderable frame.',fill='white',spacing=12)
            for _ in range(70):video.append_data(np.array(card))
        (folder/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary),flush=True)
        return summary
    finally:env.close();monitor.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[3600,3601])
    p.add_argument('--engine-config',type=Path,help='Optional validated execution preset; leaves prompts and controller unchanged')
    p.add_argument('--realtime',action='store_true',help='Wall-clock 35 Hz engine loop with inference on a separate thread')
    a=p.parse_args()
    engine=json.loads(a.engine_config.read_text()) if a.engine_config else {}
    if 'omp_threads' in engine:os.environ['OMP_NUM_THREADS']=str(engine['omp_threads'])
    a.output.mkdir(parents=True,exist_ok=False)
    plan=dict(seeds=a.seeds,scenario='defend_the_center',controller='bounded conditional presence + zoom precision' if engine.get('conditional_presence') else 'always-verified presence + zoom precision',
        search_turn=30,aim_turn=6,fine_turn=2,fire_ticks=1,release_ticks=23,noise_seed=11,
        privileged_inputs=False,selection='All predeclared episodes delivered, no best-run selection',engine_config=engine,
        realtime=a.realtime)
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2))
    from policies.diffusiongemma import DiffusionGemmaPolicy
    from policies.gemma_presence import PresenceGatedPolicy
    base=DiffusionGemmaPolicy(steps=1,chunk=32,max_num_seqs=1,moe_backend='flashinfer_cutlass',deterministic_moe=True,**engine.get('llm',{}))
    if engine.get('conditional_presence'):
        from policies.gemma_conditional import ConditionalPresencePolicy
        policy=ConditionalPresencePolicy(base,max_aim_only=engine.get('max_aim_only',3))
    else:policy=PresenceGatedPolicy(base)
    if engine.get('encoder_graph'):
        base.llm.collective_rpc('set_encoder_graph',args=(True,))
        policy.metadata['encoder_graph']=True
    if engine.get('vision_attention'):
        policy.metadata.update(base.llm.collective_rpc('set_vision_attention',args=(engine['vision_attention'],))[0])
    # Compile both distinct inference paths outside measured gameplay; retain cold timings.
    from doom.combat import ACTIONS
    warm=np.zeros((480,640,3),dtype=np.uint8)
    cold=[]
    for adapter in (policy.gate,policy.aim):
        adapter.reset(dict(actions=ACTIONS));start=time.perf_counter();adapter.act(warm,{},[]);cold.append((time.perf_counter()-start)*1000)
    (a.output/'warmup.json').write_text(json.dumps(dict(cold_call_ms=cold)))
    if engine.get('encoder_graph'):
        diagnostics=base.llm.collective_rpc('encoder_graph_diagnostics')[0]
        (a.output/'encoder_graph_warmup.json').write_text(json.dumps(diagnostics,indent=2))
        if diagnostics['error'] or not diagnostics['replays']:raise RuntimeError(f'Encoder graph not active: {diagnostics}')
    results=[]
    episode_runner=run
    if a.realtime:
        from eval.realtime_combat import run as episode_runner
    for seed in a.seeds:
        results.append(episode_runner(policy,a.output,seed))
        (a.output/'episodes.json').write_text(json.dumps(results,indent=2))
    (a.output/'complete.json').write_text(json.dumps(dict(episodes=len(results))))


if __name__=='__main__':main()
