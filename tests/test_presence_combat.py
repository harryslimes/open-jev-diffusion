import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

from doom.combat import CombatEnv
from eval.presence_combat import control


class PresenceCombatTest(unittest.TestCase):
    def test_frozen_control_mapping(self):
        self.assertEqual(control('absent'),(30.,False))
        self.assertEqual(control('near_left'),(-2.,False))
        self.assertEqual(control('right'),(6.,False))
        self.assertEqual(control('fire'),(0.,True))

    def test_tick_capture_and_turn_override(self):
        env=CombatEnv.__new__(CombatEnv)
        env.info={'action_durations':{'WAIT':4}}
        env.game=Mock()
        env.game.is_episode_finished.return_value=False
        env.game.get_state.return_value=SimpleNamespace(screen_buffer=np.zeros((2,2,3),dtype=np.uint8))
        env.game.make_action.return_value=0.
        env.state=lambda:dict(selected_weapon_ammo=50,selected_weapon=2,hitcount=0,damagecount=0,damage_taken=0)
        env.start_tick=env.elapsed_ticks=env.ammo_gained=env.ambiguous_pickup_ticks=0
        env.rounds=env.hits=env.orphan_hits=0;env.events=[]
        frames=[]
        env.step('WAIT',turn_degrees=-2,duration=4,frame_callback=frames.append)
        self.assertEqual(len(frames),4)
        self.assertEqual(env.elapsed_ticks,4)
        env.game.make_action.assert_called_with([-.5,0],1)


if __name__=='__main__':unittest.main()
