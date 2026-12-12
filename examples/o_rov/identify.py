"""Coefficients of the reduced (Fossen) model of the default scene from the reference computations of this example:

* added mass: Capytaine on the CAD geometry (examples/o_rov/capytaine_rov.py), the finest converged mesh, symmetrised
  ((A + A^T) / 2: the collocation panel method gives a slightly unsymmetric matrix);
* translational quadratic damping: LBM tow runs (examples/o_rov/tow_lbm.py), blockage-corrected, ``K = F / U^2`` at U = 0.5 m/s;
  heave from the runs downwards and upwards (``D_quad`` for w > 0, ``D_quad_neg`` for w < 0: the vehicle is not symmetric top to
  bottom); the linear translational damping from the two tow speeds (``F = a U + b U^2``) when both exist, else 0;
* everything else (mass, inertia, volume, centre of buoyancy, rotational damping) from von Benzon et al. (2022): the LBM was
  not run for rotations (research.md).
Writes examples/o_rov/results/rom/coefficients.json (each value with its source).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rov.params import COEFFS, von_benzon_2022  # noqa: E402

TOW = ROOT / "examples" / "o_rov" / "results" / "tow"
CAP = ROOT / "examples" / "o_rov" / "results" / "capytaine" / "added_mass_h2mm.json"


def main():
    vb = von_benzon_2022()
    src = {}
    cap = json.loads(CAP.read_text())
    runs = cap["runs"]
    key = max(runs, key=lambda k: runs[k]["panels"])
    A = np.array(runs[key]["A"])
    A = 0.5 * (A + A.T)
    src["MA"] = f"Capytaine 3.0, unbounded fluid, {runs[key]['panels']} panels (symmetrised), rho 1025"
    Dq = vb.D_quad.copy()
    Dqn = vb.D_quad.copy()
    Dl = vb.D_lin.copy()
    lab = ["surge", "sway", "heave"]
    for i, d in enumerate(["x", "y", "z"]):
        f = TOW / f"rov_{d}_U0.5_dx6mm.json"
        if f.exists():
            r = json.loads(f.read_text())
            Dq[i] = r["K_quadratic"]
            Dqn[i] = r["K_quadratic"]
            Dl[i] = 0.0
            src[f"D_quad_{lab[i]}"] = f"LBM tow {f.name}: C_D {r['CD_corrected']:.3f} on {r['area_ref']} m^2, Re {r['Re']:.3g}"
            f2 = TOW / f"rov_{d}_U1_dx6mm.json"
            if f2.exists():
                r2 = json.loads(f2.read_text())
                U = np.array([r["U"], r2["U"]])
                F = np.array([r["force_N"], r2["force_N"]])
                a, b = np.linalg.solve(np.stack([U, U ** 2], 1), F)
                src[f"D_lin_{lab[i]}"] = f"two tow speeds: F = a U + b U^2, a = {a:.2f}, b = {b:.2f} (a < 0 is set to 0)"
                Dl[i] = max(a, 0.0)
                Dq[i] = Dqn[i] = b if a > 0 else r["K_quadratic"]
        else:
            src[f"D_quad_{lab[i]}"] = "von Benzon 2022 (no LBM run)"
    f = TOW / "rov_mz_U0.5_dx6mm.json"
    if f.exists():
        r = json.loads(f.read_text())
        Dqn[2] = r["K_quadratic"]
        src["D_quad_heave_up"] = f"LBM tow {f.name}: C_D {r['CD_corrected']:.3f}"
    src["rotational damping, mass, inertia, volume, r_b"] = "von Benzon 2022 Table A1"
    out = dict(MA=A.tolist(), D_quad=Dq.tolist(), D_quad_neg=Dqn.tolist(), D_lin=Dl.tolist(), sources=src)
    COEFFS.parent.mkdir(parents=True, exist_ok=True)
    COEFFS.write_text(json.dumps(out, indent=1))
    np.set_printoptions(precision=3, suppress=True)
    print("MA diag", np.diag(A), "\nD_quad", Dq, "\nD_quad_neg", Dqn, "\nD_lin", Dl)
    for k, v in src.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
