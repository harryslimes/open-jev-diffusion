"""35 Hz wall-clock engine driver, independent of single-flight inference.

Uses paced PLAYER ticks, not ASYNC_PLAYER: preserves exact one-tick pulse and
shot attribution. Log scheduling lag to verify the engine actually kept pace.
Never advances a block of simulated inference ticks after inference completes.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from doom.combat import CombatEnv
from doom.crosshair import add_crosshair
from eval.presence_combat import caption, control
from eval.resources import ResourceMonitor


def action_ticks(label):
    turn,fire=control(label)
    return deque([('SHOOT',0.)]+[('WAIT',0.)]*23 if fire else [('WAIT',turn/4)]*4)


def timed_act(policy,frame):
    start=time.perf_counter()
    decision=policy.act(frame,{},[])
    return decision,start,time.perf_counter()


def run(policy,root,seed):
    policy.base.llm.reset_mm_cache()
    folder=root/f'defend_the_center-{seed}';folder.mkdir();(folder/'frames').mkdir()
    policy.set_noise_replicate(11)
    monitor=ResourceMonitor();monitor.start()
    rows=[];lags=[];queue=deque();pending=None;label='waiting';age=0.;discarded=0
    executor=ThreadPoolExecutor(max_workers=1)
    env=None
    try:
        with imageio.get_writer(str(folder/'gameplay.mp4'),fps=35,codec='libx264') as video, (folder/'steps.jsonl').open('w',buffering=1) as log, (folder/'ticks.jsonl').open('w',buffering=1) as ticks:
            # Initialize ffmpeg and PNG plugins BEFORE the real-time clock.
            # Their first calls can otherwise block ticks for hundreds of ms.
            intro=caption(np.zeros((480,640,3),dtype=np.uint8),f'REAL TIME 35 Hz | seed {seed} | recording ready')
            video.append_data(intro)
            imageio.imwrite(folder/'recording_ready.png',intro)
            env=CombatEnv('defend_the_center',seed,folder,fire_ticks=1)
            policy.reset(env.info)
            start=time.perf_counter()
            while not env.done:
                new_row=None
                deadline=start+env.elapsed_ticks/35
                time.sleep(max(0.,deadline-time.perf_counter()))
                tick_start=time.perf_counter();lags.append(max(0.,tick_start-deadline)*1000)
                if pending is not None and pending.done():
                    decision,infer_start,infer_end=pending.result();pending=None
                    age=(time.perf_counter()-observed_at)*1000
                    label=decision.metadata['classification'];queue=action_ticks(label)
                    new_row=dict(index=len(rows),tick=env.elapsed_ticks,observation_tick=observation_tick,
                             observation_age_ms=age,inference_ms=(infer_end-infer_start)*1000,
                             inference_elapsed_ticks=env.elapsed_ticks-observation_tick,
                             decision=asdict(decision),state_evaluation_only=env.state())
                if pending is None and not queue:
                    frame,_=env.observe();observation=add_crosshair(frame)
                    observed_at=time.perf_counter();observation_tick=env.elapsed_ticks
                    pending=executor.submit(timed_act,policy,observation)
                action,turn=queue.popleft() if queue else ('WAIT',0.)
                frame,_=env.observe()
                video.append_data(caption(frame,f'REAL TIME 35 Hz | seed {seed} | kills {env.state()["killcount"]:.0f}\nLast: {label} | observation age at action {age:.0f} ms | thinking: {pending is not None}'))
                before=env.elapsed_ticks
                if new_row is not None:
                    age=(time.perf_counter()-observed_at)*1000
                    new_row['observation_age_ms']=age
                _,events=env.step(action,turn_degrees=turn,duration=1)
                if new_row is not None:
                    rows.append(new_row);log.write(json.dumps(new_row)+'\n')
                    imageio.imwrite(folder/'frames'/f'{len(rows)-1:05d}.png',observation)
                ticks.write(json.dumps(dict(tick=before,wall_seconds=tick_start-start,lag_ms=lags[-1],
                    action=action,turn_degrees=turn,inference_pending=pending is not None,events=events))+'\n')
            wall=time.perf_counter()-start
            if pending is not None:
                pending.result();discarded=1  # Surface errors, but never execute a post-terminal result.
            metrics=env.metrics()
            def stats(values):
                return dict(mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.percentile(values,95))) if values else None
            summary=dict(seed=seed,scenario='defend_the_center',metrics=metrics,decisions=len(rows),
                inference_ms=stats([r['inference_ms'] for r in rows]),
                observation_age_ms=stats([r['observation_age_ms'] for r in rows]),
                scheduling_lag_ms=stats(lags),max_scheduling_lag_ms=max(lags),
                wall_gameplay_seconds=wall,simulation_seconds=env.elapsed_ticks/35,
                realtime_ratio=(env.elapsed_ticks/35)/wall,
                ticks_during_inference=sum(r['inference_elapsed_ticks'] for r in rows),
                terminal_results_discarded=discarded,model=policy.metadata,peak_device_bytes=monitor.peak_vram,
                ended_by='death' if env.game.is_player_dead() else 'episode end / timeout',
                physics='wall-clock paced PLAYER, 35 Hz; inference runs concurrently',
                controls='four-tick turn or one-tick fire plus 23 release ticks; WAIT during inference',
                video='one-frame intro, 35 fps engine ticks including inference waits, plus two-second end card',
                mm_cache='reset before episode',final_state=env.state())
            summary['timing_valid']=abs(summary['realtime_ratio']-1)<.03 and max(lags)<100
            card=Image.new('RGB',(640,528));ImageDraw.Draw(card).multiline_text((25,150),
                f'REAL-TIME EPISODE COMPLETE | seed {seed}\n{summary["ended_by"]}\nKills: {metrics["kills"]:.0f} | missed shots: {metrics["missed_rounds"]}\nEngine / wall time: {summary["realtime_ratio"]:.3f}\nInference waits INCLUDED in gameplay.',fill='white',spacing=12)
            for _ in range(70):video.append_data(np.array(card))
        (folder/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary),flush=True)
        if not summary['timing_valid']:raise RuntimeError('Engine did not maintain real time; inspect scheduling logs')
        return summary
    finally:
        executor.shutdown(wait=True)
        if env is not None:env.close()
        monitor.close()
