"""Deformation measures (can_crush.ShellWorld.deform) of the stored frames of a dent run at given robot times:

    python examples/d_can_crush/dent_deform_at.py examples/d_can_crush/results/dent_dyn1115 5.86 7.37 8.59

(2026-11-15 l: the state right after the release, before the weightless can drifts; see can_dynamic.py.)"""
import json, sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, "/home/jinu/workspace/Robotics_simulator/examples/d_can_crush"); sys.path.insert(0, "/home/jinu/workspace/Robotics_simulator")
sys.path.insert(0, "/home/jinu/workspace/Robotics_simulator/examples")
import can_crush as cc, can_model as cm, crush_run as cr
d = sys.argv[1]; times = [float(a) for a in sys.argv[2:]]
S = np.load(d + "/states/states_0000.npz"); X = np.load(d + "/states/static.npz")["x_states"].astype(np.float64)
t = S["robot_t"]
m, info = cr.build_can_model(1e-3, 1e-3, 1.0, 1.5e-7, 0.1, "random", 1, 0.2, 0.2, (0.02, 0.05, 0.05), foot_height=10e-3)
x = m.x0; zb = x[:, 2].min()
w = SimpleNamespace(ring=x[:, 2] < zb + 1e-9, top_ring=np.isclose(x[:, 2], cm.H_CAN) & (np.hypot(x[:, 0], x[:, 1]) > cm.R_NECK - 1e-6),
                    ax0=x[:, 2] - zb, x_init=X[S["x_ix"][0]], split_dir=None)
w.is_wall = (w.ax0 > 12e-3) & (w.ax0 < cm.Z_TAPER0 - 2e-3)
dirn = np.array(json.load(open(d + "/summary.json"))["phases"][0]["direction"])
w.split_dir = np.array([-dirn[1], dirn[0], 0.0])
keys = ["inward_max_mid_plus_mm", "inward_max_mid_minus_mm", "outward_max_mid_mm", "height_change_mm", "lid_dish_max_mm", "inward_max_foot_mm", "slide_mm", "tilt_deg"]
for tt in times:
    k = int(np.argmin(abs(t - tt)))
    r = cc.ShellWorld.deform(w, X[S["x_ix"][k]])
    print(f"t {t[k]:.3f} F {S['F'][k]:.2f}: " + ", ".join(f"{kk.replace('_mm','')} {r[kk]:.2f}" for kk in keys))
