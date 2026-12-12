#!/usr/bin/env python
"""Cusick drape (validate.py drape_run) on the converged element size with the uncertainty band of the measured parameters (no
fitting): nominal; warp and weft tensile stiffness +-10 % (digitisation of Clyde et al. 2017); shear stiffness over the range
measured by KES-FB1 for 100 % cotton plain weaves of 83 to 173 g/m2 (25.3 to 148.9 N/m, Alam, Majumdar, Ghosh 2019, IJFTR
44:9-15, Table 2), since the measured value used (51.1 N/m, Patil et al. 2019) is of a different fabric than the poplin.

    python examples/m_cloth/drape_band.py <case> [--h 0.003125]     # case: nominal, E+10, E-10, G25, G149
-> results/validation/drape_band/<case>.json"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import validate as v  # noqa: E402
from src.cloth.params import ClothParams  # noqa: E402

CASES = {"nominal": {}, "E+10": dict(E1=6.3e3 * 1.1, E2=8.3e3 * 1.1), "E-10": dict(E1=6.3e3 * 0.9, E2=8.3e3 * 0.9),
         "G25": dict(G12=25.3), "G149": dict(G12=148.9)}

ap = argparse.ArgumentParser()
ap.add_argument("case", choices=list(CASES))
ap.add_argument("--h", type=float, default=0.003125)
a = ap.parse_args()
p = ClothParams()
for k, val in CASES[a.case].items():
    setattr(p.fabric, k, val)
r, x, m = v.drape_run(a.h, p=p)
r["case"] = a.case
r["params"] = CASES[a.case]
out = v.OUT / "drape_band"
out.mkdir(parents=True, exist_ok=True)
(out / f"{a.case}.json").write_text(json.dumps(r, indent=1, default=float))
print(r, flush=True)
