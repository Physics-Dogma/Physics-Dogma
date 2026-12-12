"""Fit the main camera of the simulation to the experiment frame (portrait 1080x1920 cropped to 976x1920, fixed phone camera).

Measured in BeerPong.mp4 (full-resolution frame at 13 s): goblet rim centre (128, 1193) px, foot centre (128, 1312) px, rim outer width 89 px = 95 mm, rim ellipse 31 / 88 px (20.6 deg).
Assumed: vertical field of view FOV (phone main camera, about 26 mm equivalent: 69 deg on the long side), principal point at the image centre,
camera looks perpendicular to the throw plane (the ball path is horizontal in the image). World: table top z = 0, goblet at (xc, 0), +x to the left of the image.

    python examples/c_beer_pong/video_analysis/fit_camera.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.rendering.scene_renderer import FreeCamera

CROP_RIGHT = 104        # px removed from the right of the experiment frame (the thrower's hand reaches x = 1000 of 1080)
W, H = 1080 - CROP_RIGHT, 1920
FOV = 69.0
XC, RIM_Z = 1.2812732546296308, 0.14
ELEV_DEG = 20.6   # from the rim ellipse: minor / major = 31 / 88 px
RIM_PX, FOOT_PX = (128.0, 1193.0), (128.0, 1312.0)


def camera(p, fov=FOV):
    return FreeCamera(lookat=np.array([p[0], 0.0, p[1]]), distance=p[2], azimuth=-90.0, elevation=-p[3], fovy=fov)


def fit(fov=FOV):
    def res(p):
        c = camera(p, fov)
        rim = np.array([XC, 0.0, RIM_Z])
        w = abs(c.project(rim + [0.0475, 0, 0], (W, H))[0] - c.project(rim - [0.0475, 0, 0], (W, H))[0])
        d = rim - c.position
        ang = np.degrees(np.arcsin(-d[2] / np.linalg.norm(d)))
        return np.concatenate([c.project(rim, (W, H)) - RIM_PX, c.project(np.array([XC, 0.0, 0.0]), (W, H)) - FOOT_PX, [w - 89.0, 8.0 * (ang - ELEV_DEG)]])
    s = least_squares(res, [0.85, 0.4, 1.5, 10.0])
    return s.x, np.abs(s.fun).max()


if __name__ == "__main__":
    for fov in (55.0, 62.0, 69.0, 75.0):
        p, r = fit(fov)
        c = camera(p, fov)
        w = abs(c.project(np.array([XC + 0.0475, 0, RIM_Z]), (W, H))[0] - c.project(np.array([XC - 0.0475, 0, RIM_Z]), (W, H))[0])
        print(f"fov {fov}: lookat x {p[0]:.3f} z {p[1]:.3f} dist {p[2]:.3f} down {p[3]:.2f} deg, resid {r:.2f} px, rim width {w:.1f} px (measured 89), camera height {c.position[2]:.2f} m")
