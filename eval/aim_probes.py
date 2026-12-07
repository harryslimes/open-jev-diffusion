"""Frozen near-crosshair frames with actual fresh/held pistol hit probes."""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
from PIL import Image
from doom.ring import RingEnv

OFFSETS=[-10,-6,-4,-3,-2,-1,0,1,2,3,4,6,10]


def error(s):
    return (math.degrees(math.atan2(s['target_y'],s['target_x']))-s['angle']+180)%360-180


def collect(root,maps):
    root.mkdir(parents=True,exist_ok=False);(root/'frames').mkdir();rows=[];started=time.perf_counter()
    specs=[(s,r,'development' if s<3300 else 'heldout') for s,r in
        [(3200,256),(3201,320),(3300,384),(3301,448)]]
    for seed,radius,split in specs:
        for offset in OFFSETS:
            name=f'{seed}-{offset:+d}';outcomes={};frame=None
            for mode in ('fresh','held'):
                folder=root/f'{name}-{mode}';folder.mkdir()
                env=RingEnv(maps/str(seed)/'arena.wad',folder,seed,timeout=2000)
                try:
                    for _ in range(20):
                        difference=offset-error(env.state())
                        if abs(difference)<.03:break
                        env.game.make_action([float(np.clip(difference,-30,30)),0],1)
                    else:raise RuntimeError('Failed to set precise camera offset')
                    env.game.make_action([0,0],25)
                    if frame is None:
                        frame=np.array(env.game.get_state().screen_buffer,copy=True)
                        Image.fromarray(frame).save(root/'frames'/f'{name}.png')
                    shots=[];ticks=0
                    while len(shots)<12:
                        before=env.state()
                        # Fresh: a one-tick trigger pulse every 24 ticks, with
                        # no camera movement while its animation completes.
                        fire=mode=='held' or ticks%24==0
                        env.game.make_action([0,int(fire)],1);ticks+=1;after=env.state()
                        targets=[o for o in env.game.get_state().objects if o.name=='RingTarget']
                        if len(targets)!=1 or math.hypot(targets[0].position_x-after['target_x'],targets[0].position_y-after['target_y'])>.1:
                            raise RuntimeError('Probe target moved under fire')
                        spent=before['selected_weapon_ammo']-after['selected_weapon_ammo']
                        hits=after['hitcount']-before['hitcount']
                        if not 0<=hits<=spent:raise RuntimeError('Invalid probe attribution')
                        if spent:shots.append(dict(tick=ticks,hits=int(hits),rounds=int(spent),error=error(before)))
                        if ticks>500:raise RuntimeError('Probe failed to fire twelve shots')
                    outcomes[mode]=shots
                finally:env.close()
            fresh=sum(x['hits'] for x in outcomes['fresh'])/12
            held=sum(x['hits'] for x in outcomes['held'][1:])/11
            rows.append(dict(id=name,seed=seed,episode_group=f'ring-probe-{seed}',radius=radius,split=split,
                requested_offset=offset,actual_offset=outcomes['fresh'][0]['error'],frame=f'frames/{name}.png',
                fresh_hit_rate=fresh,held_refire_hit_rate=held,outcomes=outcomes,
                label='fire' if fresh==1 else 'left' if offset>0 else 'right',
                acceptable_actions=['SHOOT'] if fresh==1 else ['TURN_LEFT_SMALL'] if offset>0 else ['TURN_RIGHT_SMALL']))
            (root/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (root/'manifest.json').write_text(json.dumps(dict(frames=len(rows),seconds=time.perf_counter()-started,
        shots_per_mode=12,offsets=OFFSETS,split='development radii 256/320; heldout 384/448',
        note='High-health stationary targets for repeated independent shot measurements; no training on heldout.'),indent=2))
    print(json.dumps(dict(frames=len(rows),seconds=time.perf_counter()-started)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--maps',type=Path,default=Path('configs/aim-probes'));a=p.parse_args();collect(a.output,a.maps)
