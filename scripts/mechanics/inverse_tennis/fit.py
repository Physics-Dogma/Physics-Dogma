"""Two-stage fit to published slow compression and instrumented impact observations."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "examples/a_tennis_ball"))
from ball_linear import BallStatic, G, PSI, RHO_GAS
from plate_test import compress

DATA = json.loads((HERE / "measurements.json").read_text())
SIGNALS = ["plate_load", "impact_velocity_change", "free_fall_acceleration", "unloaded_diameter"]


def impact_samples():
    """Digitized times in seconds and normal forces in newtons."""
    data = DATA["impact"]
    return (np.asarray(data["x_px"]) - 13) / 149 * 0.001, (522 - np.asarray(data["y_px"])) * 2


def impact_response(shell_volume, gas_mass, log_density):
    """COM velocity change and its forward sensitivity to log shell density."""
    t, force = impact_samples()
    dt = np.diff(t)
    impulse = 0.5 * (force[:-1] + force[1:]) * dt
    shell_mass = shell_volume * np.exp(log_density)
    mass = shell_mass + gas_mass
    delta_v = impulse / mass
    return np.sum(delta_v - G * dt), np.sum(-delta_v * shell_mass / mass)


def identify(signals, mesh=10, *, rom=None):
    if len(signals) != 2 or signals[0] != "plate_load":
        return {"status": "unidentifiable", "observations": signals}
    plate = DATA["plate"]
    closures = np.asarray(plate["closure_mm"]) * 0.001
    target_index = plate["closure_mm"].index(plate["fit_closure_mm"])
    curve = {}
    slopes = {}

    def evaluate(log_modulus):
        modulus = float(np.exp(log_modulus[0]))
        if modulus not in curve:
            disp, force, jac = compress(
                modulus, 0.008, n=mesh, layers=2, steps=8, p0_gauge=10 * PSI, rho_shell=1000.0,
                tangent=True, rom=rom,
            )
            curve[modulus] = np.interp(closures, disp, force).tolist()
            slopes[modulus] = np.interp(closures[target_index], disp, jac[:, 0])
        return curve[modulus][target_index] - plate["load_N"][target_index], slopes[modulus]

    fit = least_squares(lambda x: [evaluate(x)[0]], [np.log(1.3e7)],
                        jac=lambda x: [[evaluate(x)[1]]], gtol=1e-10)
    if not fit.success or abs(fit.fun[0]) > 1e-5:
        raise RuntimeError("Static fit failed")
    modulus = float(np.exp(fit.x[0]))
    if signals[1] != "impact_velocity_change":
        return dict(
            status="modulus_only",
            observations=signals,
            E_Pa=modulus,
            dload_dlogE_N=slopes[modulus],
            mesh=mesh,
            rho_kg_m3=None,
            closure_mm=plate["closure_mm"],
            predicted_load_N=curve[modulus],
            measured_load_N=plate["load_N"],
            reason="Selected observation contains no independent shell inertia information.",
        )
    # Exact rigid-translation projection of the FEM momentum equation. All
    # internal and deformation forces cancel under a virtual rigid translation.
    geometry = BallStatic(modulus, n=mesh, rho_shell=1000, p0_gauge=10 * PSI)
    volume = geometry._volumes()
    shell = float(volume[geometry.shell].sum())
    gas_mass = float(volume[~geometry.shell].sum() * RHO_GAS)
    impact = DATA["impact"]
    t, force = impact_samples()
    dt = np.diff(t)
    impulse_steps = 0.5 * (force[:-1] + force[1:]) * dt
    observed = impact["incident_m_s"] * (1 + impact["observed_speed_ratio"])

    def simulate(log_density):
        return impact_response(shell, gas_mass, log_density[0])

    density_fits = []
    for initial in [700.0, 1700.0]:
        solution = least_squares(
            lambda x: [simulate(x)[0] - observed],
            [np.log(initial)],
            jac=lambda x: [[simulate(x)[1]]],
            gtol=1e-11,
        )
        if not solution.success or abs(solution.fun[0]) > 1e-7:
            raise RuntimeError("Dynamic fit failed")
        density_fits.append(float(np.exp(solution.x[0])))
    rho = density_fits[0]
    x = np.array([np.log(rho)])
    dv, derivative = simulate(x)
    fd = (simulate(x + 1e-5)[0] - simulate(x - 1e-5)[0]) / 2e-5
    np.testing.assert_allclose(derivative, fd, rtol=1e-8)
    np.testing.assert_allclose(density_fits, rho, rtol=1e-8)
    # Check static gravity loading with the final density without refitting E.
    d, f = compress(modulus, 0.008, n=mesh, layers=2, steps=8, p0_gauge=10 * PSI, rho_shell=rho, rom=rom)
    loads = np.interp(closures, d, f).tolist()
    return dict(
        status="fitted",
        observations=signals,
        mesh=mesh,
        E_Pa=modulus,
        dload_dlogE_N=slopes[modulus],
        rho_kg_m3=rho,
        total_mass_g=1000 * (shell * rho + gas_mass),
        shell_volume_m3=shell,
        gas_mass_kg=gas_mass,
        closure_mm=plate["closure_mm"],
        measured_load_N=plate["load_N"],
        predicted_load_N=loads,
        static_iterations=[dict(E_Pa=e, load_N=f) for e, f in curve.items()],
        impulse_Ns=float(sum(impulse_steps)),
        duration_ms=float(t[-1] * 1000),
        initial_density_kg_m3=[700, 1700],
        fitted_densities_kg_m3=density_fits,
        measured_delta_v_m_s=observed,
        simulated_delta_v_m_s=dv,
        analytic_density_sensitivity=derivative,
        centered_difference=fd,
    )


if __name__ == "__main__":
    print(json.dumps(identify(SIGNALS[:2], int(sys.argv[1]) if len(sys.argv) > 1 else 10), indent=2))
