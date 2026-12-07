import unittest
from doom.ring_build import offsets


class RingPlanTest(unittest.TestCase):
    def test_seeded_balanced_hidden_bearings(self):
        expected={-75,75,-120,120,-170,170}
        for seed in range(30):
            values=offsets(seed)
            self.assertEqual(set(values),expected)
            self.assertEqual(values,offsets(seed))
            self.assertEqual(sum(x<0 for x in values),3)
            self.assertTrue(all(abs(x)>=75 for x in values))
        self.assertNotEqual(offsets(3100),offsets(3101))


if __name__=='__main__':unittest.main()
