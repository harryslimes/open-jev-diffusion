import json
import unittest
from eval.gepa_doom import INITIAL,validate,DoomAdapter


class ConfigTest(unittest.TestCase):
    def test_initial(self):
        self.assertEqual(validate(INITIAL)['ticks'],8)
        self.assertIsNone(DoomAdapter.propose_new_texts)

    def test_bounds(self):
        for key,value in [('ticks',3),('ticks',True),('crosshair',1),('shoot_bias',float('nan')),
                          ('shoot_bias',2),('prompt','x'*1601)]:
            c=validate(INITIAL);c[key]=value
            with self.assertRaises(ValueError):validate({'controller':json.dumps(c)})


if __name__=='__main__':unittest.main()
