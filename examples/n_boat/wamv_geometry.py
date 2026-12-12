#!/usr/bin/env python
"""WAM-V 16 geometry from the VRX mesh (src/marine/wamv.py): the demihull sections, the hydrostatics at the vessel's mass,
and the check of the hull against the drafts stated by the builder (RobotX 16' WAM-V specification 2022, Marine Advanced
Robotics: no-load 154 kg -> draft 8.9 cm, full load 374 kg -> 16.5 cm, both "estimated").

    python examples/n_boat/wamv_geometry.py          # -> results/wamv/geometry.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.marine.wamv import WamV  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "wamv"


def main():
    w = WamV()
    s = w.summary()
    checks = []
    for m, d_spec in ((154.0, 0.089), (374.0, 0.165)):
        row = {"mass": m, "draft_spec": d_spec}
        for rho in (1025.0, 1000.0):
            ww = WamV(mass=m, rho=rho, x=w.x, yc=w.yc, zc=w.zc, r=w.r)
            row[f"draft_rho{rho:g}"] = ww.hydrostatics()["draft"]
        checks.append(row)
    out = {"sections": {"x": w.x.tolist(), "yc": w.yc.tolist(), "zc": w.zc.tolist(), "r": w.r.tolist(),
                        "frame": "VRX base_link: x forward, y port, z up, origin on the keel line amidships; y_c of the port demihull"},
           "hydrostatics": s, "mass_breakdown": w.mass_breakdown(), "draft_checks": checks,
           "source": "VRX WAM-V-Base.dae (osrf/vrx 7609d1b, Apache 2.0); RobotX 16' WAM-V specification 2022"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "geometry.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "sections"}, indent=1, default=float))


if __name__ == "__main__":
    main()
