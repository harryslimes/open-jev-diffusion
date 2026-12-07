"""Fixed visual aiming aid; uses no game state or target information."""
import numpy as np


def add_crosshair(frame):
    result = np.array(frame, copy=True)
    y, x = result.shape[0] // 2, result.shape[1] // 2
    # Black outline and white arms, with an unobstructed centre.
    for lo, hi in ((-9, -3), (4, 10)):
        result[y-2:y+3, x+lo:x+hi] = 0
        result[y+lo:y+hi, x-2:x+3] = 0
        result[y-1:y+2, x+lo:x+hi] = 255
        result[y+lo:y+hi, x-1:x+2] = 255
    return result
