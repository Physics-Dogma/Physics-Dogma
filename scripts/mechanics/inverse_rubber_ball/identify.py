"""Recover E and Kelvin-Voigt damping time from synthetic COM and plate data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from rubber_ball import GRAVITY, RADIUS, drop, indentation

HERE = Path(__file__).resolve().parent
TRUTH = np.array([1e6, 1.2e-4])
INITIAL = np.array([0.60e6, 2.5e-4])
RELEASE, LOAD = 0.010, 1.0
SIGMA_Z, SIGMA_D = 0.00008, 0.000015
SEED = 2641


def observe(params, height=RELEASE, load=LOAD, n_diam=4, dt=0.00005, tangent=False):
    t, z, jac = drop(*params, height, n_diam=n_diam, dt=dt, tangent=tangent)
    d, slope = indentation(params[0], load, n_diam)
    return t, z, d, np.vstack((jac, [slope, 0])) if tangent else None


def fit_observations(times, heights, compression, height, load, sigma_z=SIGMA_Z, sigma_d=SIGMA_D, *,
                     include_plate=True):
    """Fit time-stamped SI measurements. Linear interpolation uses the 1 ms output grid."""
    times, heights = np.asarray(times, dtype=float), np.asarray(heights, dtype=float)
    if times.ndim != 1 or heights.shape != times.shape or times.size < 2:
        raise ValueError("Provide paired time and height samples.")
    if not np.isfinite([times, heights]).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Times and heights must be finite with increasing times.")
    positive = [compression, height, load, sigma_z, sigma_d]
    if not np.isfinite(positive).all() or min(positive) <= 0:
        raise ValueError("Compression, test settings and standard deviations must be positive.")
    if times[-1] <= np.sqrt(2 * height / GRAVITY):
        raise ValueError("A post-impact observation is needed to fit damping.")
    sigma = np.full(times.size, sigma_z)
    if include_plate:
        sigma = np.r_[sigma, sigma_d]
    last = {}

    def evaluate(log_ratio):
        key = tuple(log_ratio)
        if last.get("key") != key:
            t, z, d, J = observe(INITIAL * np.exp(log_ratio), height, load, tangent=True)
            if times[0] < t[0] or times[-1] > t[-1]+1e-12:
                raise ValueError(f"Data must lie inside the rollout window [0, {t[-1]:.3f}] s.")
            residual = np.interp(times, t, z) - heights
            jac = np.column_stack([np.interp(times, t, J[:-1, i]) for i in range(2)])
            if include_plate:
                residual = np.r_[residual, d - compression]
                jac = np.vstack([jac, J[-1]])
            last.update(key=key, residual=residual / sigma, jac=jac / sigma[:, None])
        return last["residual"], last["jac"]

    sol = least_squares(lambda x: evaluate(x)[0], np.zeros(2), jac=lambda x: evaluate(x)[1],
                        bounds=(np.log([0.4e6, 0.00002] / INITIAL),
                                np.log([2e6, 0.00035] / INITIAL)), xtol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    est = INITIAL * np.exp(sol.x)
    err = sol.fun * sigma
    metrics = {"fit_E_Pa_tau_s": est.tolist(),
               "dynamic_training_RMSE_mm": 1e3 * np.sqrt(np.mean(err[:times.size]**2)),
               "static_training_error_mm": 1e3 * err[-1] if include_plate else None, "evaluations": sol.nfev,
               "weighted_log_sensitivity_rank_at_fit": int(np.linalg.matrix_rank(sol.jac)),
               "optimization_bounds_active": sol.active_mask.tolist()}
    return est, metrics


def derivative_check():
    p = np.array([1.08e6, 0.00015])
    eps = 0.0001
    t, _, _, jac = observe(p, tangent=True)
    weights = np.r_[np.full(t.size, SIGMA_Z), SIGMA_D]

    def vector(parameters):
        _, z, d, _ = observe(parameters)
        return np.r_[z, d] / weights

    fd = np.column_stack([(vector(p*np.exp(step))-vector(p*np.exp(-step)))/(2*eps)
                          for step in eps*np.eye(2)])
    err = np.linalg.norm(jac / weights[:, None] - fd, axis=0) / np.linalg.norm(fd, axis=0)
    if np.max(err) > 2e-4:
        raise AssertionError(f"Derivative check failed: {err}")
    return err.tolist()


def make_figure(t, mask, z_obs, d_obs, fine_est, hold_height, hold_load):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.55), constrained_layout=True)
    for ax, height, title in [(axes[0], RELEASE, "Calibration drop"), (axes[1], hold_height, "Held-out drop")]:
        ts, coarse, _, _ = observe(fine_est, height, LOAD)
        _, fine, _, _ = observe(TRUTH, height, LOAD, n_diam=8, dt=0.000025)
        ax.plot(ts*1000, fine*1000, color="#29456b", linewidth=2.1, label="Fine-mesh target")
        ax.plot(ts*1000, coarse*1000, "--", color="#d16827", lw=1.8, label="Fitted coarse FEM")
        if height == RELEASE:
            ax.scatter(t[mask]*1000, z_obs[mask]*1000, color="#366e6b", s=11, alpha=.75, label="Noisy samples")
        ax.set(xlabel="Time (ms)", ylabel="Center height (mm)",
               title=f"{title} · {height*1000:g} mm")
    axes[0].legend(fontsize=7.5, frameon=False)
    ax = axes[2]
    loads = np.linspace(.1, max(hold_load, LOAD)*1.07, 60)
    for p, n, style, color in [(TRUTH, 8, "-", "#29456b"), (fine_est, 4, "--", "#d16827")]:
        ax.plot(loads, [1e3*indentation(p[0], f, n)[0] for f in loads], style, color=color)
    ax.scatter([LOAD], [d_obs*1e3], color="#366e6b", zorder=3, label="Training measurement")
    ax.scatter([hold_load], [1e3*indentation(TRUTH[0], hold_load, 8)[0]], color="#29456b",
               marker="s", s=25, zorder=3, label="Held-out target")
    ax.set(xlabel="Applied load (N)", ylabel="Diameter reduction (mm)", title="Static plate compression")
    ax.legend(fontsize=7.5, frameon=False)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(HERE / "recovery.png", dpi=175)
    plt.close(fig)


def measurement_noise(count):
    rng = np.random.default_rng(SEED)
    return rng.normal(0, SIGMA_Z, count), rng.normal(0, SIGMA_D)


def main():
    t, coarse_z, coarse_d, J = observe(TRUTH, tangent=True)
    _, fine_z, fine_d, _ = observe(TRUTH, n_diam=8, dt=0.000025)
    _, halfstep_z, _, _ = observe(TRUTH, dt=0.000025)
    mask = np.arange(t.size) % 2 == 0
    z_noise, d_noise = measurement_noise(t.size)
    rows = {}
    for label, z, d in [("same_mesh_noiseless", coarse_z, coarse_d),
                        ("same_mesh_noisy", coarse_z + z_noise, coarse_d + d_noise),
                        ("fine_mesh_noisy", fine_z + z_noise, fine_d + d_noise)]:
        est, metrics = fit_observations(t[mask], z[mask], d, RELEASE, LOAD)
        metrics["relative_error_percent"] = ((est/TRUTH-1)*100).tolist()
        rows[label] = metrics
    # Last fit used the noisy, finer discretization as the target.
    h_test, f_test = 0.016, 1.6
    _, truth_z, truth_d, _ = observe(TRUTH, h_test, f_test, n_diam=8, dt=0.000025)
    _, pred_z, pred_d, _ = observe(est, h_test, f_test)
    post = t >= np.sqrt(2*RELEASE / GRAVITY)
    j_dyn = J[:-1][mask] / SIGMA_Z
    j_stat = J[[-1]] / SIGMA_D
    matrices = {"preimpact_COM": j_dyn[~post[mask]], "all_COM": j_dyn,
                "static_only": j_stat, "joint": np.vstack([j_dyn, j_stat])}
    result = {"seed": SEED, "true_E_Pa_tau_s": TRUTH.tolist(), "initial_E_Pa_tau_s": INITIAL.tolist(),
              "fixed": {"poisson": 0.49, "density_kg_m3": 1150, "radius_m": RADIUS},
              "training": {"release_m": RELEASE, "load_N": LOAD, "position_noise_sd_mm": 1000*SIGMA_Z,
                           "compression_noise_sd_mm": 1000*SIGMA_D, "position_samples": int(mask.sum()),
                           "sample_period_s": .002, "fine_target_plate_mm": fine_d * 1e3,
                           "observed_plate_mm": (fine_d+d_noise)*1e3},
              "fits": rows, "relative_forward_tangent_error_FD": derivative_check(),
              "whitened_log_sensitivity_at_truth": {
                  k: {"rank": int(np.linalg.matrix_rank(j)), "singular_values": np.linalg.svd(j, compute_uv=False).tolist()}
                  for k, j in matrices.items()},
              "discretization_at_truth": {
                  "dt50_vs_25us_on_coarse_mesh_COM_RMSE_mm": 1e3*np.sqrt(np.mean((coarse_z-halfstep_z)**2)),
                  "coarse_vs_fine_reference_COM_RMSE_mm": 1e3*np.sqrt(np.mean((coarse_z-fine_z)**2)),
                  "coarse_plate_compression_mm": 1e3*coarse_d, "fine_plate_compression_mm": 1e3*fine_d},
              "held_out_fine_target": {"release_m": h_test, "load_N": f_test, "using_fit": "fine_mesh_noisy",
                                       "position_RMSE_mm": 1e3*np.sqrt(np.mean((truth_z-pred_z)**2)),
                                       "position_max_abs_error_mm": 1e3*np.max(np.abs(truth_z-pred_z)),
                                       "target_plate_mm": 1e3*truth_d, "fit_plate_mm": 1e3*pred_d,
                                       "plate_error_mm": 1e3*(pred_d-truth_d)}}
    (HERE / "inverse_results.json").write_text(json.dumps(result, indent=2) + "\n")
    make_figure(t, mask, fine_z+z_noise, fine_d+d_noise, est, h_test, f_test)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, help="Fit custom observations and print JSON")
    parser.add_argument("--position-noise-mm", type=float, default=SIGMA_Z * 1000)
    parser.add_argument("--compression-noise-mm", type=float, default=SIGMA_D * 1000)
    args = parser.parse_args()
    if args.observations:
        try:
            obs = json.loads(args.observations.read_text())
            _, metrics = fit_observations(obs["time_s"], obs["com_height_m"], obs["static_compression_m"],
                                          obs["release_height_m"], obs["plate_load_n"],
                                          args.position_noise_mm / 1000, args.compression_noise_mm / 1000)
        except (OSError, TypeError, ValueError, KeyError) as exc:
            parser.exit(2, f"Fit failed: {exc}\n")
        print(json.dumps(metrics, indent=2, allow_nan=False))
    else:
        main()
