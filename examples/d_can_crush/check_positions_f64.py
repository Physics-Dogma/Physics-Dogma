"""Float32 against float64 node positions on Warp, slow loading (README 2026-11-12).

    python examples/d_can_crush/check_positions_f64.py 0.02 2 1.0     # hand speed [m/s], mesh [mm], travel [mm]

Slow push on the can wall: Warp float32 positions, Warp float64 positions, C++ (double) reference.
A box body moves into the wall at speed v for the given travel (from a 0.05 mm gap; the base ring of the can is held; selective mass
scaling as the scenarios; table plane below; can centred at the origin as in can_crush.py)."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/d_can_crush"))
sys.path.insert(0, str(ROOT))
import crush_run as cr  # noqa: E402
from src.shell import Body, Plane  # noqa: E402
from src.shell.simulation import make_engine  # noqa: E402

MM = 1e-3
h = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0


def model(v, f64):
    m, _ = cr.build_can_model(h * MM, h * MM, 1.0, 1.5e-7 * h, 0.1, "random", 1, 0.2, 0.2, (0.02, 0.05, 0.05), foot_height=10 * MM)
    zb = m.x0[:, 2].min()
    m.x0 = m.x0 + np.array([0.0, 0.0, 0.5 * m.node_thick.max() - zb])
    m.planes = [Plane(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.zeros(3), 0.3)]
    r_out = np.hypot(m.x0[:, 0], m.x0[:, 1]).max()
    gap = 0.05 * MM
    m.bodies = [Body(center=np.array([r_out + 0.06 * MM + 0.001 + 0.002 + gap, 0.0, 0.061]), R=np.eye(3), half=np.array([0.002, 0.004, 0.009]),
                     radius=0.001, velocity=np.array([-v, 0.0, 0.0]), friction=0.5)]
    ring = m.x0[:, 2] < m.x0[:, 2].min() + 1e-9
    m.free_v[ring] = 0.0
    m.free_w[ring] = 0.0
    m.position_f64 = f64
    return m


v = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
travel = float(sys.argv[3]) * MM if len(sys.argv) > 3 else 1.0 * MM
res = {}
for name, be, f64 in (("warp32", "warp", False), ("warp64", "warp", True), ("cpp", "cpp", False)):
    m = model(v, f64)
    e = make_engine(m, be)
    dt = m.dt
    n = int(round(travel / v / dt))
    chunk = 1000
    t0 = time.perf_counter()
    F = []
    done = 0
    while done < n:
        k = min(chunk, n - done)
        e.reset_body_impulse()
        e.step(k)
        f, _ = e.body_impulse_total()
        F.append(-f[0][0] / (k * dt))
        done += k
    x = e.positions()
    res[name] = (x, np.array(F), m.x0.copy())
    print(f"{name}: {n} steps dt {dt:.3e}  {time.perf_counter() - t0:.1f} s  final force {F[-1]:.3f} N  mean of last 10 % {np.mean(F[-max(1, len(F) // 10):]):.3f} N", flush=True)
xc, Fc, x0 = res["cpp"]
u = xc - x0
um = np.linalg.norm(u, axis=1).max()
for name in ("warp32", "warp64"):
    x, F, _ = res[name]
    err = np.linalg.norm(x - xc, axis=1).max()
    k = max(1, len(F) // 10)
    print(f"{name} vs C++: max node position error {err * 1e6:.3f} um = {err / um:.2e} of the largest displacement {um * 1e6:.1f} um; "
          f"force (last 10 %) {np.mean(F[-k:]):.3f} vs {np.mean(Fc[-k:]):.3f} N; force history rms diff {np.sqrt(np.mean((F - Fc) ** 2)):.3f} N", flush=True)
