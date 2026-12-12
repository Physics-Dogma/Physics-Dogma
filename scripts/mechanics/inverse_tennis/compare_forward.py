"""Repeat the Table 1 fit on the full mesh and on two fixed reduced bases."""
import json

import numpy as np

from fit import HERE, SIGNALS, identify
from ball_linear import PSI
from ball_rom import training_path
from plate_test import compress


def compare():
    settings = dict(n=10, steps=8, p0_gauge=10 * PSI, rho_shell=1000.)
    # The compression basis sees two other moduli and different closure grids.
    training = [(13e6, .0072), (20e6, .0092)]
    snapshots = []
    for modulus, closure in training:
        compress(modulus, closure, snapshots=snapshots, **settings)
    phi, singular, _ = np.linalg.svd(np.column_stack(snapshots), full_matrices=False)
    modes = singular > 1e-10 * singular[0]
    compression_basis = phi[:, modes]

    example = HERE.parents[2] / "examples/a_tennis_ball/results/figure2_drop_045m/summary.json"
    drop = json.loads(example.read_text())["model"]
    path = training_path(drop["material"]["E_Pa"], drop["damping"]["beta_s"], 10, 2, 20.)
    with np.load(path) as basis:
        impact_basis = basis["Phi"][:, :drop["mesh"]["rom_modes"]]
    results = {"impact_basis": path.name, "compression_training_E_Pa_max_closure_m": training,
               "fit_closure_mm": 6., "static_fit_density_kg_m3": settings["rho_shell"], "models": {}}
    for name, basis in [("full", None), ("impact_POD", impact_basis), ("compression_POD", compression_basis)]:
        rom = None if basis is None else {"Phi": basis}
        fit = identify(SIGNALS[:2], rom=rom)
        reference_E = results["models"]["full"]["E_Pa"] if rom else fit["E_Pa"]
        _, force, jac = compress(reference_E, .008, tangent=True, rom=rom, **settings)
        # Independent check of the complete loading path, including friction history.
        h = 1.e-4
        plus = compress(reference_E * np.exp(h), .008, rom=rom, **settings)[1]
        minus = compress(reference_E * np.exp(-h), .008, rom=rom, **settings)[1]
        fd = (plus[6] - minus[6]) / (2*h)
        np.testing.assert_allclose(jac[6, 0], fd, rtol=1e-4)
        check_force = compress(fit["E_Pa"], .008, **settings)[1][6] if rom else force[6]
        results["models"][name] = {
            "dofs": 6 + basis.shape[1] if rom else drop["mesh"]["dof_full"],
            "E_Pa": fit["E_Pa"], "rho_kg_m3": fit["rho_kg_m3"],
            "load_at_full_fit_E_N": force[6], "dload_dlogE_at_full_fit_E_N": jac[6, 0],
            "central_difference_N": fd, "full_model_load_at_fitted_E_N": check_force,
            "loads_4_6_8_mm_at_final_density_N": fit["predicted_load_N"],
        }
    return results


if __name__ == "__main__":
    result = compare()
    print(json.dumps(result, indent=2))
