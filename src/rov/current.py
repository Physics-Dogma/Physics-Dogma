"""Ocean current at the work site: uniform in space (the vehicle and the tether's last metres see the same water), constant plus
a slow variation of speed and direction in the horizontal plane, no vertical component.

The slow part is a band-limited random process given by a sum of sinusoids with random phases (fixed seed), periods 60 to 600 s,
the spectral (Rice) representation used for slowly varying environmental loads in ocean engineering; it has exact time
derivatives, which the equations of motion need (the current's acceleration enters through the added-mass and Froude-Krylov
terms, src/rov/fossen.py). Fossen (2011, sec. 8.3) models the same slow variation with a first-order Gauss-Markov process,
whose sample paths have no derivative; the two have the same role (a disturbance much slower than the vehicle dynamics).

Default: 0.30 m/s (0.58 kn) mean towards 225 deg (south-west), speed +-0.06 m/s rms, direction +-8 deg rms; within Blue
Robotics' recommendation for the BlueROV2 (currents below 1 to 1.5 kn) and typical of shelf-edge currents.
"""

from __future__ import annotations

import numpy as np


class Current:
    def __init__(self, speed: float = 0.30, heading_deg: float = 225.0, speed_rms: float = 0.06, dir_rms_deg: float = 8.0,
                 periods=(60.0, 600.0), n: int = 12, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.U0 = float(speed)
        self.b0 = np.radians(heading_deg)
        T = np.exp(rng.uniform(np.log(periods[0]), np.log(periods[1]), (2, n)))
        self.w = 2 * np.pi / T
        self.ph = rng.uniform(0, 2 * np.pi, (2, n))
        # equal variance per component: sum of n sinusoids of amplitude a has variance n a^2 / 2
        self.aU = speed_rms * np.sqrt(2.0 / n)
        self.ab = np.radians(dir_rms_deg) * np.sqrt(2.0 / n)

    def speed_dir(self, t: float):
        sU = np.sin(self.w[0] * t + self.ph[0])
        sb = np.sin(self.w[1] * t + self.ph[1])
        U = self.U0 + self.aU * sU.sum()
        b = self.b0 + self.ab * sb.sum()
        dU = self.aU * (self.w[0] * np.cos(self.w[0] * t + self.ph[0])).sum()
        db = self.ab * (self.w[1] * np.cos(self.w[1] * t + self.ph[1])).sum()
        return U, b, dU, db

    def __call__(self, t: float):
        """NED velocity and acceleration of the water [m/s, m/s^2]."""
        U, b, dU, db = self.speed_dir(t)
        c, s = np.cos(b), np.sin(b)
        v = np.array([U * c, U * s, 0.0])
        a = np.array([dU * c - U * s * db, dU * s + U * c * db, 0.0])
        return v, a


class ConstantCurrent:
    def __init__(self, v=(0.0, 0.0, 0.0)):
        self.v = np.asarray(v, float)

    def __call__(self, t: float):
        return self.v.copy(), np.zeros(3)
