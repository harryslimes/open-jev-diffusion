"""Real-time text-state Gemma controller; visual runners remain separate."""
import argparse
import gc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw
from doom.combat import CombatEnv
from doom.joint_actions import JointAction,fire_guard
from doom.text_state import SituationReport
from eval.presence_combat import caption
from eval.resources import ResourceMonitor


def timed_act(policy,state):
    start=time.perf_counter();decision=policy.act(None,state,[])
    return decision,(time.perf_counter()-start)*1000


def run(policy,config,root,seed,realtime=True):
    folder=root/f'{config["scenario"]}-{seed}';folder.mkdir()
    env=None;monitor=ResourceMonitor();monitor.start()
    memory=SituationReport(config['memory_ttl_ticks'],config['max_visible_objects'])
    pending=None;rows=[];lag=[];queue=[];previous=None;next_fire=0;age=0.;last='WAIT'
    policy.base.llm.reset_mm_cache();policy.reset()
    gc_was_enabled=gc.isenabled()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool, imageio.get_writer(str(folder/'gameplay.mp4'),fps=35,codec='libx264') as video, (folder/'steps.jsonl').open('w',buffering=1) as log, (folder/'ticks.jsonl').open('w',buffering=1) as tick_log:
            video.append_data(caption(np.zeros((480,640,3),np.uint8),'TEXT STATE | PRIVILEGED ENGINE LABELS | recording ready'))
            env=CombatEnv(config['scenario'],seed,folder,fire_ticks=1,privileged=True,compound_controls=True)
            # Keep cyclic-GC stop-the-world pauses outside a short timed episode.
            # Refcount reclamation remains active. Restore caller state afterwards.
            gc.collect();gc.disable()
            start=time.perf_counter()
            while not env.done:
                deadline=start+env.elapsed_ticks/35
                if realtime:time.sleep(max(0,deadline-time.perf_counter()))
                now=time.perf_counter();lag.append(max(0,now-deadline)*1000 if realtime else 0.)
                row=None
                if pending is not None and (pending.done() or not realtime):
                    decision,latency=pending.result();pending=None
                    age=(time.perf_counter()-observed_at)*1000
                    proposed=JointAction(**decision.metadata['joint']);actual=proposed;veto=[]
                    if realtime and age>config['max_observation_age_ms']:
                        actual=JointAction();veto.append('expired observation')
                    if actual.fire and (env.elapsed_ticks<next_fire or state['ammo']<=0):
                        actual=JointAction(actual.move,actual.turn_degrees,False);veto.append('weapon cooldown/ammo')
                    guard_state=None
                    if actual.fire and config.get('fresh_fire_guard'):
                        guard_state=SituationReport().build(env.game.get_state(),env.state(),env.elapsed_ticks)
                        reason=fire_guard(actual,guard_state)
                        if reason:
                            actual=JointAction(actual.move,actual.turn_degrees,False);veto.append(reason)
                    if actual.fire:next_fire=env.elapsed_ticks+config['shot_cooldown_ticks']
                    queue=[actual.controls(i) for i in range(4)]
                    previous=asdict(actual);last=f'{actual.move} turn {actual.turn_degrees:+} fire {actual.fire}'
                    row=dict(index=len(rows),tick=env.elapsed_ticks,observation_tick=state['tick'],state=state,
                        decision=asdict(decision),executed=previous,veto=veto,latency_ms=latency,
                        observation_age_ms=age,preprocessing_ms=preprocessing_ms,fire_guard_state=guard_state)
                if pending is None and not queue:
                    observed_at=time.perf_counter();state=memory.build(env.game.get_state(),env.state(),env.elapsed_ticks,previous)
                    preprocessing_ms=(time.perf_counter()-observed_at)*1000
                    pending=pool.submit(timed_act,policy,state)
                    if not realtime:continue
                controls=queue.pop(0) if queue else [0.,0,0,0,0,0]
                frame,_=env.observe()
                video.append_data(caption(frame,f'TEXT STATE | PRIVILEGED | {"REAL TIME" if realtime else "PAUSED"} | seed {seed} | kills {env.state()["killcount"]:.0f}\n{last} | age {age:.0f} ms | thinking {pending is not None}'))
                tick=env.elapsed_ticks
                if row is not None:row['observation_age_ms']=(time.perf_counter()-observed_at)*1000
                _,events=env.joint_tick(controls)
                if row is not None:rows.append(row);log.write(json.dumps(row)+'\n')
                tick_log.write(json.dumps(dict(tick=tick,wall_seconds=now-start,lag_ms=lag[-1],controls=controls,
                    inference_pending=pending is not None,events=events,position=[env.state()['position_x'],env.state()['position_y']]))+'\n')
            wall=time.perf_counter()-start
            discarded=int(pending is not None)
            if pending is not None:pending.result()
            def stats(xs):return dict(mean=float(np.mean(xs)),median=float(np.median(xs)),p95=float(np.percentile(xs,95))) if xs else None
            summary=dict(seed=seed,scenario=config['scenario'],metrics=env.metrics(),decisions=len(rows),
                latency_ms=stats([r['latency_ms'] for r in rows]),observation_age_ms=stats([r['observation_age_ms'] for r in rows]),
                preprocessing_ms=stats([r['preprocessing_ms'] for r in rows]),peak_device_bytes=monitor.peak_vram,
                simultaneous_move_fire=sum(r['executed']['fire'] and r['executed']['move']!='STAY' for r in rows),
                simultaneous_turn_fire=sum(r['executed']['fire'] and r['executed']['turn_degrees']!=0 for r in rows),
                vetoes=sum(bool(r['veto']) for r in rows),terminal_results_discarded=discarded,
                max_scheduling_lag_ms=max(lag),wall_gameplay_seconds=wall,simulation_seconds=env.elapsed_ticks/35,
                realtime_ratio=env.elapsed_ticks/35/wall if realtime else None,
                timing_valid=(abs(env.elapsed_ticks/35/wall-1)<.03 and max(lag)<100) if realtime else None,
                physics='35 Hz wall-clock paced, concurrent inference' if realtime else 'paused during inference',
                observation='privileged_text',model=policy.metadata,ended_by='death' if env.game.is_player_dead() else 'timeout',
                fresh_fire_guard=bool(config.get('fresh_fire_guard')),cyclic_gc='disabled only during timed episodes',
                initial_state=env.initial,final_state=env.state())
            card=Image.new('RGB',(640,528));ImageDraw.Draw(card).multiline_text((25,140),
                f'TEXT STATE | PRIVILEGED | seed {seed}\nKills {summary["metrics"]["kills"]:.0f} | missed shots {summary["metrics"]["missed_rounds"]}\n{summary["ended_by"]}\nMedian complete decision {summary["latency_ms"]["median"] if rows else 0:.0f} ms\nSimultaneous movement + fire: {summary["simultaneous_move_fire"]}\n{"Thinking waits included" if realtime else "Inference pauses omitted"}',fill='white',spacing=12)
            for _ in range(70):video.append_data(np.array(card))
        (folder/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
        return summary
    finally:
        if env:env.close()
        monitor.close()
        if gc_was_enabled:gc.enable()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/models/gemma_text_joint_guarded.json'))
    p.add_argument('--paused',action='store_true');p.add_argument('--seeds',type=int,nargs='+')
    a=p.parse_args();config=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=False)
    if a.seeds:config['seeds']=a.seeds
    (a.output/'plan.json').write_text(json.dumps(dict(config=config,realtime=not a.paused),indent=2))
    os.environ['OMP_NUM_THREADS']='1'
    from policies.diffusiongemma import DiffusionGemmaPolicy
    from policies.gemma_text_joint import GemmaTextJointPolicy
    base=DiffusionGemmaPolicy(steps=1,chunk=32,max_num_seqs=3,moe_backend='flashinfer_cutlass',deterministic_moe=True)
    base.set_noise_replicate(config['noise_seed']);policy=GemmaTextJointPolicy(base,config);policy.reset()
    # Validate known counterfactuals before live games, with no tuning on live seeds.
    fixtures=[]
    for label,b,overlap in [('empty',None,False),('aligned',0,True),('left',-18,False),('right',18,False),('remembered_only',None,False),('no_ammo',0,True),('empty_after_fire',None,False)]:
        state=dict(health=100,ammo=20,visible=[] if b is None else [dict(kind='enemy',name='Zombieman',bearing_deg=b,range='medium',horizontal_crosshair_overlap=overlap)],remembered=[])
        if label=='remembered_only':state['remembered']=[dict(kind='enemy',last_known_bearing_deg=0,last_seen_seconds=.5,position_uncertain=True)]
        if label=='no_ammo':state['ammo']=0
        if label=='empty_after_fire':state['previous_controls']=dict(move='FORWARD',turn_degrees=0,fire=True)
        decision=policy.act(None,state,[])
        fixtures.append(dict(label=label,state=state,decision=asdict(decision)))
    (a.output/'offline.json').write_text(json.dumps(fixtures,indent=2))
    results=[]
    for seed in config['seeds']:
        results.append(run(policy,config,a.output,seed,not a.paused))
        (a.output/'episodes.json').write_text(json.dumps(results,indent=2))
    if any(r['timing_valid'] is False for r in results):raise RuntimeError('Timing gate failed; inspect retained episodes')
    (a.output/'complete.json').write_text(json.dumps(dict(episodes=len(results))))


if __name__=='__main__':main()
