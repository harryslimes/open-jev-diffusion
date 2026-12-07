"""Instrumented pistol combat, independent small/large turns and fire duration."""
import json
from pathlib import Path
import numpy as np
import vizdoom as vzd

ACTIONS=['WAIT','TURN_LEFT_SMALL','TURN_LEFT_LARGE','TURN_RIGHT_SMALL','TURN_RIGHT_LARGE','SHOOT']
VARIABLES=['HEALTH','ARMOR','SELECTED_WEAPON_AMMO','SELECTED_WEAPON','KILLCOUNT','DEATHCOUNT',
           'HITCOUNT','DAMAGECOUNT','DAMAGE_TAKEN','POSITION_X','POSITION_Y','ANGLE']
SPEC=json.loads((Path(__file__).resolve().parents[1]/'configs/combat_objective_v3.json').read_text())


def objective(metrics):
    terms={k:float(metrics[k])*v for k,v in SPEC['weights'].items()}
    # Both selected scenarios explicitly set target health to 1 in their ACS.
    # Do not reward random pistol overkill (5/10/15 damage to a 1-HP target).
    terms['damage_dealt']=min(metrics['damage_dealt'],metrics.get('hit_rounds',metrics['damage_dealt']))*SPEC['weights']['damage_dealt']
    terms['no_combat_contribution']=SPEC['no_damage_penalty'] if metrics['damage_dealt']==0 else 0.
    return sum(terms.values()),terms


class CombatEnv:
    def __init__(self,scenario,seed,folder,fire_ticks=8,privileged=False,compound_controls=False):
        if scenario not in ('defend_the_center','basic'):raise ValueError('Only finite-ammo pistol scenarios; defend_the_line replenishes ammo every tick')
        self.fire_ticks=fire_ticks;self.privileged=privileged;self.compound_controls=compound_controls
        self.info=dict(scenario=scenario,task='Kill enemies while avoiding wasted shots and damage.',actions=ACTIONS,
            ticks=fire_ticks,action_durations={a:fire_ticks if a=='SHOOT' else 4 for a in ACTIONS},
            action_description='Small turns rotate 6 degrees; large turns rotate 30 degrees. Turning and firing are separate actions.')
        self.game=g=vzd.DoomGame()
        g.load_config(str(Path(vzd.scenarios_path)/f'{scenario}.cfg'))
        g.set_doom_config_path(str(Path(folder)/'engine.ini'))
        buttons=[vzd.Button.TURN_LEFT_RIGHT_DELTA,vzd.Button.ATTACK]
        if compound_controls:buttons += [vzd.Button.MOVE_FORWARD,vzd.Button.MOVE_BACKWARD,vzd.Button.MOVE_LEFT,vzd.Button.MOVE_RIGHT]
        g.set_seed(seed);g.set_available_buttons(buttons)
        g.set_screen_resolution(vzd.ScreenResolution.RES_640X480);g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_labels_buffer_enabled(privileged);g.set_window_visible(False);g.set_mode(vzd.Mode.PLAYER)
        g.set_episode_timeout(350 if scenario=='basic' else 1050);g.init();g.new_episode(str(Path(folder)/'episode.lmp'))
        self.initial=self.state();self.start_tick=g.get_episode_time()
        self.events=[];self.rounds=0;self.hits=0;self.orphan_hits=0;self.ammo_gained=0;self.elapsed_ticks=0
        self.ambiguous_pickup_ticks=0
        if self.initial['selected_weapon']!=2:raise ValueError('Miss accounting validated only for pistol')

    def state(self):
        return {v.lower():float(self.game.get_game_variable(getattr(vzd.GameVariable,v))) for v in VARIABLES}

    def observe(self):
        return np.array(self.game.get_state().screen_buffer,copy=True),self.state()

    def step(self,action,*,turn_degrees=None,duration=None,frame_callback=None):
        if action not in ACTIONS:raise ValueError('Illegal combat action')
        duration=self.info['action_durations'][action] if duration is None else duration
        turn={'TURN_LEFT_SMALL':6.,'TURN_LEFT_LARGE':30.,'TURN_RIGHT_SMALL':-6.,'TURN_RIGHT_LARGE':-30.}.get(action,0.)
        control=[-turn/duration if turn_degrees is None else turn_degrees/duration,int(action=='SHOOT')]
        if getattr(self,'compound_controls',False):control += [0,0,0,0]
        return self._step_controls(control,action,duration,frame_callback)

    def joint_tick(self,control):
        if not self.compound_controls:raise ValueError('Compound controls not enabled')
        if len(control)!=6 or not np.isfinite(control).all() or abs(control[0])>7.5 or any(x not in (0,1) for x in control[1:]):raise ValueError('Invalid compound controls')
        if control[2]+control[3]>1 or control[4]+control[5]>1:raise ValueError('Opposing controls')
        return self._step_controls(control,'JOINT',1)

    def _step_controls(self,control,action,duration,frame_callback=None):
        events=[];reward=0.
        for _ in range(duration):
            if self.done:break
            if frame_callback is not None:frame_callback(np.array(self.game.get_state().screen_buffer,copy=True))
            before=self.state();tick=self.start_tick+self.elapsed_ticks
            reward+=self.game.make_action(control,1);after=self.state()
            self.elapsed_ticks+=1
            rounds=max(0,int(before['selected_weapon_ammo']-after['selected_weapon_ammo']))
            self.ammo_gained+=max(0,int(after['selected_weapon_ammo']-before['selected_weapon_ammo']))
            if after['selected_weapon_ammo']>before['selected_weapon_ammo']:self.ambiguous_pickup_ticks+=1
            hits=max(0,int(after['hitcount']-before['hitcount']))
            damage=after['damagecount']-before['damagecount']
            if before['selected_weapon']!=2 or after['selected_weapon']!=2:raise RuntimeError('Unexpected weapon; shot attribution invalid')
            self.rounds+=rounds;self.hits+=min(rounds,hits)
            # Hitscan pistol hits must coincide with their ammo decrease. Fail closed if not.
            if hits>rounds:self.orphan_hits+=hits-rounds
            event=dict(tick=tick,action=action,rounds=rounds,hits=hits,damage=damage,
                damage_taken=after['damage_taken']-before['damage_taken'])
            if rounds or hits or damage or event['damage_taken']:events.append(event);self.events.append(event)
        return reward,events

    def metrics(self):
        state=self.state()
        metrics=dict(kills=state['killcount']-self.initial['killcount'],
            damage_dealt=state['damagecount']-self.initial['damagecount'],
            damage_taken=state['damage_taken']-self.initial['damage_taken'],rounds_fired=self.rounds,
            hit_rounds=self.hits,missed_rounds=self.rounds-self.hits,unmatched_hits=self.orphan_hits,
            ammo_gained=self.ammo_gained,
            ambiguous_pickup_ticks=self.ambiguous_pickup_ticks,
            survival_seconds=self.elapsed_ticks/35)
        if self.orphan_hits:raise RuntimeError(f'Unmatched pistol hits: {self.orphan_hits}; refusing false miss score')
        if self.ambiguous_pickup_ticks:raise RuntimeError('Ammo increase could mask a simultaneous shot; refusing ambiguous waste score')
        metrics['score'],metrics['score_terms']=objective(metrics)
        return metrics

    @property
    def done(self):return self.game.is_episode_finished()

    def close(self):self.game.close()
