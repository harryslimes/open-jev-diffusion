import json
from pathlib import Path
import numpy as np
import vizdoom as vzd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = json.loads((ROOT / 'configs/scenarios.json').read_text())
SCHEMA = json.loads((ROOT / 'configs/actions.json').read_text())
VARIABLES = ['HEALTH', 'ARMOR', 'SELECTED_WEAPON_AMMO', 'SELECTED_WEAPON',
             'KILLCOUNT', 'DEATHCOUNT', 'DAMAGECOUNT', 'DAMAGE_TAKEN',
             'POSITION_X', 'POSITION_Y', 'ANGLE']
ENEMIES = {'Zombieman', 'ShotgunGuy', 'Imp', 'Demon', 'MarineChainsaw',
           'MarineChainsawVzd', 'ChaingunGuy', 'HellKnight', 'Cacodemon',
           'LostSoul', 'Revenant', 'BaronOfHell'}


class DoomEnv:
    def __init__(self, scenario, ticks=4, privileged=False):
        if ticks < 1:
            raise ValueError('ticks must be positive')
        self.info = dict(SCENARIOS[scenario], scenario=scenario, ticks=ticks)
        self.privileged = privileged
        self.game = g = vzd.DoomGame()
        g.load_config(str(Path(vzd.scenarios_path) / f'{scenario}.cfg'))
        g.set_available_buttons([getattr(vzd.Button, b) for b in SCHEMA['buttons']])
        g.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
        g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_labels_buffer_enabled(privileged)
        g.set_window_visible(False)
        g.set_mode(vzd.Mode.PLAYER)
        g.set_episode_timeout(self.info['timeout'])
        g.init()

    def reset(self, seed, replay):
        self.game.set_seed(seed)
        self.game.new_episode(str(replay))

    def state(self):
        return {key.lower(): float(self.game.get_game_variable(getattr(vzd.GameVariable, key)))
                for key in VARIABLES}

    def observe(self):
        st = self.game.get_state()
        state = self.state()
        state['episode_ticks'] = self.game.get_episode_time()
        if self.privileged:
            height, width = st.screen_buffer.shape[:2]
            enemies = [dict(name=l.object_name, off=(l.x+l.width/2)/width-0.5,
                            size=l.height/height) for l in st.labels
                       if l.object_name in ENEMIES and l.width > 0]
            state['enemies'] = sorted(enemies, key=lambda e: abs(e['off']))
        return np.array(st.screen_buffer, copy=True), state

    def step(self, action):
        if action not in self.info['actions']:
            raise ValueError(f'Illegal action {action}')
        return self.game.make_action(SCHEMA['actions'][action], self.info['ticks'])

    @property
    def done(self):
        return self.game.is_episode_finished()

    def close(self):
        self.game.close()
