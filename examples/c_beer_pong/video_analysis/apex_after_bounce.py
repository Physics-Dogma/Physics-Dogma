"""Apex height of the ball above the table after the bounce, from the six clean arcs of BeerPong.mp4 (``track.npz``).

Each arc (ball detected after the bounce, before it falls into the goblet) is fitted with a parabola y(t) in pixels; its apex row is
converted to the height of the ball centre above the table (the row of the goblet's foot, 1315 px, is the table at the goblet's depth).
Two calibrations of the vertical scale, which disagree by 15 percent and give the uncertainty:

* size: the ball is 35 to 39 px for 40 mm, the rim is 89 px for 95 mm: 1.067 mm/px horizontally, vertical lengths drawn with cos 21 deg
  (rim ellipse 31 / 88 px): 1.143 mm/px;
* gravity: the fitted parabola of each arc has the curvature g / s_v in px/s^2 (30 fps); with g = 9.81 m/s^2 the vertical scale
  is s_v = 9.81 / (2 a) (median of the six arcs), independent of the camera geometry but assuming real-time footage.

Writes ``bounce_apex.json``: the two apex heights, their spread over the arcs, and the target used by ``fit_ball.py`` (their mean) with its
half range as the uncertainty.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
d = np.load(HERE / "track.npz")["track"]
d = d[(d[:, 2] < 700) & (d[:, 2] > 150)]
MM, COS, YT, G = 95.0 / 89.0, np.cos(np.radians(21.0)), 1315.0, 9.81
groups = [[d[0]]]
for r in d[1:]:
    if r[1] - groups[-1][-1][1] < 0.12:
        groups[-1].append(r)
    else:
        groups.append([r])
arcs = []
for g in groups:
    g = np.array(g)
    if len(g) < 6:
        continue
    t, y = g[:, 1], g[:, 3]
    p = np.polyfit(t, y, 2)
    ta = -p[1] / (2 * p[0])
    if not (t.min() < ta < t.max()):
        continue
    arcs.append(dict(t0=float(t.min()), t1=float(t.max()), n=len(g), apex_row=float(np.polyval(p, ta)), a_px_s2=float(2 * p[0]),
                     resid_px=float(np.std(y - np.polyval(p, t)))))
rows = np.array([a["apex_row"] for a in arcs])
curv = np.array([a["a_px_s2"] for a in arcs])
sv_size = MM / COS
sv_grav = float(G / np.median(curv)) * 1e3            # mm per px
h_size = (YT - rows) * sv_size / 1e3
h_grav = (YT - rows) * sv_grav / 1e3
out = dict(arcs=arcs, n_arcs=len(arcs), mm_per_px_vertical_size=sv_size, mm_per_px_vertical_gravity=sv_grav,
           apex_above_table_size_m=float(h_size.mean()), apex_size_spread_m=float(h_size.std()),
           apex_above_table_gravity_m=float(h_grav.mean()), apex_gravity_spread_m=float(h_grav.std()),
           target_m=float(0.5 * (h_size.mean() + h_grav.mean())), uncertainty_m=float(0.5 * abs(h_size.mean() - h_grav.mean())
                                                                                 + max(h_size.std(), h_grav.std())))
(HERE / "bounce_apex.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "arcs"}, indent=1))
