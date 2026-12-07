import unittest
import numpy as np
from doom.crosshair import add_crosshair


class CrosshairTest(unittest.TestCase):
    def test_fixed_nonmutating_and_open_centre(self):
        frame=np.full((480,640,3),70,dtype=np.uint8)
        out=add_crosshair(frame)
        self.assertTrue((frame==70).all())
        self.assertTrue((out[240,320]==70).all())
        self.assertTrue((out[240,325]==255).all())
        self.assertTrue((out[:220]==frame[:220]).all())


if __name__=='__main__': unittest.main()
