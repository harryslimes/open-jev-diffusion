import unittest
from eval.frame_lab import options_for,prompt_for
from eval.aim_probes import error


class AimingTests(unittest.TestCase):
    def test_precision_has_directional_near_categories(self):
        options,labels=options_for('precision','identity')
        self.assertEqual(len(options),6)
        self.assertIn('near_left',options);self.assertIn('near_right',options)
        self.assertIn('middle third',prompt_for('precision',options,labels))

    def test_bearing_wrap(self):
        self.assertAlmostEqual(error(dict(target_x=1,target_y=0,angle=359)),1)
        self.assertAlmostEqual(error(dict(target_x=1,target_y=0,angle=1)),-1)


if __name__=='__main__':unittest.main()
