#!/usr/bin/env python
"""Sensitivity of the simulated drape coefficient (12.5 mm mesh, validate.py drape) to the fabric parameters, one at a time:
the shear stiffness (the measured value and the earlier derivation), the weft and the warp bending rigidity, a four times softer membrane. Not a fit: the model keeps
the parameters of src/cloth/params.py. -> results/validation/drape_sensitivity.json"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import validate as v  # noqa: E402
from src.cloth.params import MG_CM, ClothParams  # noqa: E402

cases = {"model (G12 51.1 N/m, KES of Patil et al. 2019)": {}, "G12 200 N/m (the earlier derivation from bias strips)": dict(G12=200.0),
         "B = weft value 4.2 mg cm": dict(B=4.2 * MG_CM), "B = warp value 14.0 mg cm": dict(B=14.0 * MG_CM),
         "E1, E2 / 4": dict(E1=6.3e3 / 4, E2=8.3e3 / 4)}
out = {}
for name, kw in cases.items():
    p = ClothParams()
    for k, val in kw.items():
        setattr(p.fabric, k, val)
    r = v.drape_run(0.0125, p=p)[0]
    out[name] = round(float(r["drape_coefficient"]), 4)
    print(name, out[name], flush=True)
(v.OUT / "drape_sensitivity.json").write_text(json.dumps(out, indent=1))
