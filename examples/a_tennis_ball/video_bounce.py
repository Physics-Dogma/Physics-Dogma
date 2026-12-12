"""First and second bounce height of the tennis ball in the user's video (Robot_video/experiments/Tennis_ball_drop.mp4, 720x1280, three drops).

python examples/a_tennis_ball/video_bounce.py [path/to/Tennis_ball_drop.mp4]

The file says 24 fps but was made from 30 fps by dropping every 5th frame (the ball's step doubles every 4 frames); with that time
base the falls fit a parabola to 0.4 px rms (13 to 15 px rms with plain 24 fps). Per drop: parabolas through the fall and the first
arc (ball centre, yellow-green mask), contact = their intersection, pixel scale of the ball's depth from the arc curvature (= g / 2),
apex height = (contact y - apex y) / scale, which equals g (t_apex - t_contact)^2 / 2. The wall arrows (30 to 180 cm) are a check:
their scale is 422 px/m, the ball's 453 to 519 px/m, as it is in front of the wall.
Second bounce (drops 1 and 2): the same with the second arc (contact 2 = intersection of the first and second arc parabolas, apex
height from the second arc's own curvature); the frames of the contact itself (blob merged with its shadow) are left out. In drop 3
the ball is lost after the first bounce (it leaves the colour mask), so it has no second bounce.
"""

import sys

import cv2
import numpy as np

G = 9.81
# frame ranges per drop (output frames): release, fall, first arc; ball x window
DROPS = [(167, range(170, 180), range(183, 200), (100, 260)),
         (297, range(300, 312), range(313, 332), (100, 260)),
         (447, range(449, 460), range(462, 480), (90, 200))]


# (first arc, second arc, ball x window) for the second bounce
ARCS2 = [(range(183, 200), range(204, 213), (0, 260)), (range(313, 332), range(334, 344), (0, 260))]


def t30(n):
    return (n + np.floor(n / 4)) / 30.0  # output frame -> time, 1 of 5 source frames dropped


def ball_y(frames, x_window):
    lo, hi = x_window
    y = {}
    for n in frames:
        hsv = cv2.cvtColor(VIDEO[n], cv2.COLOR_BGR2HSV)
        k, _, st, cen = cv2.connectedComponentsWithStats(cv2.inRange(hsv, (25, 80, 80), (50, 255, 255)))
        c = [j for j in range(1, k) if st[j, 4] > 80 and lo < cen[j][0] < hi]
        if c:
            y[n] = cen[max(c, key=lambda j: st[j, 4])][1]
    return y


def first_bounce(rel, fall, arc, xw):
    y = ball_y(list(fall) + list(arc), xw)
    fit = lambda r: np.polyfit([t30(n) for n in r if n in y], [y[n] for n in r if n in y], 2)
    pf, pa = fit(fall), fit(arc)
    tc = [z.real for z in np.roots(pf - pa) if abs(z.imag) < 1e-9 and t30(fall[-1]) - 0.05 < z.real < t30(arc[0]) + 0.02][0]
    t_apex = -pa[1] / (2 * pa[0])
    scale = 2 * pa[0] / G  # px per m at the ball's depth
    return (np.polyval(pa, tc) - np.polyval(pa, t_apex)) / scale, (np.polyval(pa, tc) - np.polyval(pf, t30(rel + 0.5))) / (2 * pf[0] / G)


def second_bounce(arc1, arc2, xw):
    """Apex height [m] of the second arc above the second contact, and the first arc's apex above the first-arc end (= contact 2)."""
    y = ball_y(list(arc1) + list(arc2), xw)
    fit = lambda r: np.polyfit([t30(n) for n in r if n in y], [y[n] for n in r if n in y], 2)
    p1, p2 = fit(arc1), fit(arc2)
    tc = [z.real for z in np.roots(p1 - p2) if abs(z.imag) < 1e-9 and t30(arc1[-1]) - 0.02 < z.real < t30(arc2[0]) + 0.02][0]
    h2 = (np.polyval(p2, tc) - np.polyval(p2, -p2[1] / (2 * p2[0]))) / (2 * p2[0] / G)
    h1 = (np.polyval(p1, tc) - np.polyval(p1, -p1[1] / (2 * p1[0]))) / (2 * p1[0] / G)
    return h2, h1


if __name__ == "__main__":
    cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else "../Robot_video/experiments/Tennis_ball_drop.mp4")
    VIDEO = []
    while (ok := cap.read())[0]:
        VIDEO.append(ok[1])
    h = []
    for i, d in enumerate(DROPS, 1):
        apex, drop = first_bounce(*d)
        h.append(apex)
        print(f"drop {i}: released about {100 * drop:.0f} cm above the contact point, first bounce {100 * apex:.1f} cm")
    print(f"mean {100 * np.mean(h):.1f} cm, sd {100 * np.std(h, ddof=1):.1f} cm, standard error {100 * np.std(h, ddof=1) / np.sqrt(len(h)):.1f} cm")
    for i, (a1, a2, xw) in enumerate(ARCS2, 1):
        h2, h1 = second_bounce(a1, a2, xw)
        print(f"drop {i}: arc 1 apex {100 * h1:.1f} cm above contact 2, second bounce {100 * h2:.1f} cm, h2 / h1 = {h2 / h1:.3f} (e2 / e1 = {np.sqrt(h2 / h1):.3f})")
