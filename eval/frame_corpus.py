"""Small controlled RGB suite with engine-verified immediate pistol labels.

Labels are privileged evaluation data only, never part of model input.
Each frame is rebuilt from a fresh seeded episode; shot probes cannot change
later frames. All counterfactual camera views of an episode stay in one split.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import vizdoom as vzd
from doom.env import ENEMIES


def classify(target,width,hit):
    if hit:return 'fire'
    if target is None:return 'absent'
    x,w=target['x'],target['width']
    if x+w<width/2-6:return 'left'
    if x>width/2+6:return 'right'
    return 'ambiguous'


def collect(root,seeds=16):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    (root/'frames').mkdir();rows=[];rejected=[]
    for index,seed in enumerate(range(2000,2000+seeds)):
        for kind,desired in [('fire',320),('left',220),('right',420),('absent',None)]:
            name=f'{seed}-{kind}';g=vzd.DoomGame()
            g.load_config(str(Path(vzd.scenarios_path)/'basic.cfg'))
            g.set_doom_config_path(str(root/'engine.ini'));g.set_seed(seed)
            g.set_available_buttons([vzd.Button.TURN_LEFT_RIGHT_DELTA,vzd.Button.ATTACK])
            g.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
            g.set_screen_format(vzd.ScreenFormat.RGB24);g.set_labels_buffer_enabled(True)
            g.set_window_visible(False);g.set_mode(vzd.Mode.PLAYER);g.set_episode_timeout(1000)
            g.init();g.new_episode();controls=[]
            try:
                for _ in range(100):
                    state=g.get_state();targets=[l for l in state.labels if l.object_name in ENEMIES and l.width>0]
                    if not targets:raise RuntimeError('Expected one visible target during centering')
                    if len(targets)!=1:raise RuntimeError('Expected a single enemy')
                    target=targets[0];offset=target.x+target.width/2-(320 if desired is None else desired)
                    if abs(offset)<=2:break
                    # Positive engine delta turns right; target moves left on screen.
                    turn=float(np.clip(offset*.07,-8,8))
                    g.make_action([turn,0],1);controls.append([turn,0])
                else:raise RuntimeError('Failed to settle target at desired screen position')
                if desired is None:g.make_action([180.,0],1);controls.append([180.,0])
                state=g.get_state();frame=np.array(state.screen_buffer,copy=True)
                labels=[dict(name=l.object_name,x=l.x,y=l.y,width=l.width,height=l.height)
                        for l in state.labels if l.object_name in ENEMIES and l.width>0]
                target=labels[0] if len(labels)==1 else None
                before={n:float(g.get_game_variable(getattr(vzd.GameVariable,n)))
                        for n in ('SELECTED_WEAPON_AMMO','HITCOUNT','DAMAGECOUNT','ANGLE')}
                probe=[]
                for tick in range(30):
                    ammo=g.get_game_variable(vzd.GameVariable.SELECTED_WEAPON_AMMO)
                    hits=g.get_game_variable(vzd.GameVariable.HITCOUNT)
                    g.make_action([0,1],1)
                    spent=ammo-g.get_game_variable(vzd.GameVariable.SELECTED_WEAPON_AMMO)
                    hit=g.get_game_variable(vzd.GameVariable.HITCOUNT)-hits
                    probe.append(dict(tick=tick+1,rounds=float(spent),hits=float(hit)))
                    if spent or g.is_episode_finished():break
                if sum(r['rounds'] for r in probe)!=1:raise RuntimeError('Expected exactly one probe round')
                hit=sum(r['hits'] for r in probe)>0
                label=classify(target,640,hit)
                if label!=kind:
                    rejected.append(dict(seed=seed,requested=kind,actual=label,target=target,probe=probe));continue
                Image.fromarray(frame).save(root/'frames'/f'{name}.png')
                rows.append(dict(id=name,episode_group=f'basic-{seed}',seed=seed,scenario='basic',
                    split='development' if index<seeds//2 else 'heldout',label=label,
                    acceptable_actions={'fire':['SHOOT'],'left':['TURN_LEFT_SMALL','TURN_LEFT_LARGE'],
                        'right':['TURN_RIGHT_SMALL','TURN_RIGHT_LARGE'],'absent':['WAIT','TURN_LEFT_SMALL',
                        'TURN_LEFT_LARGE','TURN_RIGHT_SMALL','TURN_RIGHT_LARGE']}[label],
                    frame=f'frames/{name}.png',frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
                    target=target,probe=probe,probe_hit=hit,camera_controls=controls,initial_state=before))
            finally:g.close()
    (root/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (root/'manifest.json').write_text(json.dumps(dict(version=1,vizdoom=vzd.__version__,
        examples=len(rows),rejected=rejected,labels='single first-shot hit probe + visible target side',
        limitations=['Stationary single-enemy basic scenario; not occlusion, corpses, motion or general gameplay.',
            'absent means not visible; search direction is intentionally not uniquely labelled.',
            'First-shot probe validates the current frame, not a moving/continuous-fire policy.']),indent=2))
    # A real-frame contact sheet, not generated or edited game imagery.
    chosen=[r for r in rows if r['split']=='development'][:16]
    sheet=Image.new('RGB',(4*320,4*264),'#202020');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(chosen):
        x=(i%4)*320;y=(i//4)*264
        sheet.paste(Image.open(root/r['frame']).resize((320,240)),(x,y))
        draw.text((x+4,y+243),f"{r['id']} hit={r['probe_hit']}",fill='white')
    sheet.save(root/'contact-sheet.jpg')
    print(json.dumps(dict(examples=len(rows),rejected=len(rejected),root=str(root))),flush=True)
    if len(rows)!=seeds*4:raise RuntimeError('Incomplete corpus: inspect rejected examples')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seeds',type=int,default=16)
    a=p.parse_args();collect(a.output,a.seeds)
