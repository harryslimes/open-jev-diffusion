"""Synchronous ring acquisition environment. Privileged telemetry never enters prompts."""
import math
import json
from pathlib import Path
import numpy as np
import vizdoom as vzd


class RingEnv:
    def __init__(self,wad,folder,seed,timeout=2100):
        self.radius=json.loads(Path(wad).with_name('manifest.json').read_text())['radius']
        self.game=g=vzd.DoomGame();g.set_doom_scenario_path(str(wad));g.set_doom_map('map01')
        g.set_doom_config_path(str(Path(folder)/'engine.ini'));g.set_seed(seed)
        g.set_available_buttons([vzd.Button.TURN_LEFT_RIGHT_DELTA,vzd.Button.ATTACK])
        g.set_screen_resolution(vzd.ScreenResolution.RES_640X480);g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_labels_buffer_enabled(True);g.set_objects_info_enabled(True)
        g.set_window_visible(False);g.set_mode(vzd.Mode.PLAYER);g.set_episode_timeout(timeout)
        g.add_game_args('+fov 90');g.init();g.new_episode(str(Path(folder)/'episode.lmp'))
        # Allow the freshly equipped pistol to finish its raise animation.
        g.make_action([0,0],35)
        self.tick=0;self.rotation=0.;self.rounds=0;self.hits=0;self.rows=[];self.active=None
        self.initial=self.state();self.check()

    def state(self):
        g=self.game
        result={n.lower():float(g.get_game_variable(getattr(vzd.GameVariable,n))) for n in
            ('ANGLE','POSITION_X','POSITION_Y','HEALTH','KILLCOUNT','HITCOUNT','SELECTED_WEAPON_AMMO')}
        for i,name in enumerate(('wave','relative','complete','target_x','target_y'),1):
            result[name]=float(vzd.doom_fixed_to_double(g.get_game_variable(getattr(vzd.GameVariable,f'USER{i}'))))
        return result

    def visible(self):
        if self.game.is_episode_finished():return []
        return [l for l in self.game.get_state().labels if l.object_name=='RingTarget' and l.width>0]

    def check(self):
        s=self.state()
        if s['complete']<0:raise RuntimeError('Spawn failed')
        if abs(s['position_x'])>.1 or abs(s['position_y'])>.1:raise RuntimeError('Player moved')
        if s['health']!=100:raise RuntimeError('Target attacked player')
        if self.active is None or s['wave']!=self.active['wave']:
            if self.active is not None:self.finish_target(True)
            if s['complete']>0:return
            if s['wave']<1:raise RuntimeError('Target not spawned at episode start')
            if self.visible():raise RuntimeError('Spawn visible to player')
            if abs(math.hypot(s['target_x'],s['target_y'])-self.radius)>.5:raise RuntimeError(f'Bad spawn radius: {s}')
            self.active=dict(wave=int(s['wave']),spawn_tick=self.tick,first_visible_tick=None,
                spawn_state=s,rounds_start=self.rounds,hits_start=self.hits,rotation_start=self.rotation,
                visible_at_spawn=False)
        if not self.game.is_episode_finished():
            objects=[o for o in self.game.get_state().objects if o.name=='RingTarget']
            if s['complete']==0 and len(objects)!=1:raise RuntimeError(f'Expected exactly one target, got {len(objects)}')
            for o in objects:
                if math.hypot(o.position_x-s['target_x'],o.position_y-s['target_y'])>.1:raise RuntimeError('Target moved')
        if self.active and self.visible() and self.active['first_visible_tick'] is None:
            self.active['first_visible_tick']=self.tick
        if s['complete']>0 and self.active is not None:self.finish_target(True)

    def finish_target(self,killed):
        a=self.active;visible=a['first_visible_tick']
        self.rows.append(dict(a,end_tick=self.tick,killed=killed,
            search_ticks=None if visible is None else visible-a['spawn_tick'],
            aim_ticks=None if visible is None else self.tick-visible,
            rounds=self.rounds-a['rounds_start'],hits=self.hits-a['hits_start'],
            rotation_degrees=self.rotation-a['rotation_start']))
        self.active=None

    @property
    def done(self):return self.state()['complete']>0 or self.game.is_episode_finished()

    def step(self,turn,fire,ticks=4):
        events=[];frames=[]
        for _ in range(ticks):
            if self.done:break
            before=self.state();frames.append(np.array(self.game.get_state().screen_buffer,copy=True))
            self.game.make_action([turn/ticks,int(fire)],1);self.tick+=1
            after=self.state();rounds=before['selected_weapon_ammo']-after['selected_weapon_ammo']
            hits=after['hitcount']-before['hitcount']
            if not 0<=hits<=rounds or rounds<0:raise RuntimeError('Invalid shot accounting')
            self.rounds+=int(rounds);self.hits+=int(hits)
            delta=(after['angle']-before['angle']+180)%360-180;self.rotation+=abs(delta)
            if rounds:events.append(dict(tick=self.tick,rounds=rounds,hits=hits))
            self.check()
        return events,frames

    def close(self):self.game.close()
