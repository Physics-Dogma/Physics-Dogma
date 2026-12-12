"""Local relative changes in observables at a common pre-fit reference state."""

import json
import numpy as np
from fit import HERE, SIGNALS, impact_response
from ball_linear import BallStatic, PSI, RHO_GAS
from plate_test import compress


def log_sensitivities(E, rho):
    _, force, jac = compress(E, 0.006, n=10, layers=2, steps=6, p0_gauge=10 * PSI, rho_shell=rho,
                             tangent=True)
    ball = BallStatic(E, n=10, rho_shell=rho, p0_gauge=10 * PSI)
    volumes = ball._volumes()
    dv, slope = impact_response(volumes[ball.shell].sum(), RHO_GAS * volumes[~ball.shell].sum(), np.log(rho))
    return np.array([jac[-1] / force[-1], [0., slope / dv], [0., 0.], [0., 0.]])


if __name__ == "__main__":
    p = np.array([13e6, 1000.0])
    a = log_sensitivities(*p)
    evidence = dict(
        reference_E_Pa=p[0],
        reference_density_kg_m3=p[1],
        definition="Forward sensitivities of log observable to log shell modulus and log shell density at the reference parameters.",
        columns=["modulus", "density"],
        rows={name: list(row.round(5)) for name, row in zip(SIGNALS, a)},
    )
    (HERE / "sensitivities.json").write_text(json.dumps(evidence, indent=2) + "\n")
