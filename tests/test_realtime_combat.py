import unittest
from eval.realtime_combat import action_ticks


class RealtimeControlsTest(unittest.TestCase):
    def test_fire_is_one_tick_then_released(self):
        ticks=list(action_ticks('fire'))
        self.assertEqual(ticks,[('SHOOT',0.)]+[('WAIT',0.)]*23)

    def test_turns_are_bounded_and_never_fire(self):
        for label,total in [('absent',30),('left',-6),('near_left',-2),('right',6),('near_right',2)]:
            ticks=list(action_ticks(label))
            self.assertEqual(len(ticks),4)
            self.assertEqual(sum(t[1] for t in ticks),total)
            self.assertTrue(all(t[0]=='WAIT' for t in ticks))

    def test_invalid_label_fails(self):
        with self.assertRaises(KeyError):action_ticks('unknown')
