"""ROM against the full linear model on the 1.8 m drop: errors against the number of POD modes, and the real-time factors.

    python examples/a_tennis_ball/rom_study.py [r[@dt] ...]      # needs results/tennis_ball_rom/reference_full*.{json,npz} (python tennis_ball.py --full)
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # before numpy: one thread, the machine is shared
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tennis_ball as tb  # noqa: E402

if __name__ == "__main__":
    rs = sys.argv[1:] or ["10@5e-4", "20@5e-4", "40@5e-4", "80@5e-4", "10@1e-3", "20@1e-3", "40@1e-3", "80@1e-3", "40@2e-3"]
    ref = json.loads(tb.REFERENCE.read_text())
    ser = np.load(tb.REFERENCE_SERIES)
    rows = []
    for r in rs:
        r, dt = (r.split("@") + [None])[:2]
        r = int(r)
        args = tb.parse_args(["--rom-r", str(r)] + ([] if dt is None else ["--dt", dt]))
        s = tb.settings(args)
        obj = tb.make_object(s)
        run = tb.LinearDrop(obj, 1.8, record=False)
        run.run(5)
        tr = np.array(run.t_series)
        dz = np.abs(np.array(run.zc_series) - np.interp(tr, ser["t"], ser["zc"]))   # the full run is on its own time axis (dt 0.5 ms)
        T = run.flight_times() if hasattr(run, "flight_times") else list(np.diff(run.touch_times()))
        row = {"r": r, "dt": s["dt"], "dof": r + 6, "e": [im["e"] for im in run.impacts], "e_diff": [im["e"] - e for im, e in zip(run.impacts, ref["e_impacts"])],
               "contact_ms_diff": [1e3 * (im["t_leave"] - im["t_touch"]) - c for im, c in zip(run.impacts, ref["contact_time_ms"])],
               "T": T, "T_diff_ms": [1e3 * (a - b) for a, b in zip(T, ref["flight_times_s_touch_to_touch"])],
               "height_diff_cm": [100 * 9.81 * (a * a - b * b) / 8 for a, b in zip(T, ref["flight_times_s_touch_to_touch"])],
               "peak_force_rel_diff": [im["peak"] / p - 1 for im, p in zip(run.impacts, ref["peak_force_N"])],
               "com_height_err_max_mm": 1e3 * float(dz.max()),
               "realtime_factor": run.t / run.wall_step, "wall_physics_s": run.wall_step, "simulated_s": run.t,
               "loadavg": __import__("os").getloadavg()[0]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = tb.RESULTS / "rom_study.json"
    out.write_text(json.dumps({"full_realtime_factor": ref["performance"]["realtime_factor"], "rows": rows}, indent=1))
