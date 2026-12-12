# Five sports-ball reference models

Run from this directory using the simulator’s five configured inference backends.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u run.py api meta microsoft openai nvidia
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify.py

Completed runs are reused; use a fresh output directory for a new replicate. Raw requests, responses, ranked trials, measured times, fitted parameters and holdout scores are in live_results. Only data from the final reference model and solver are scored.

## Reference specimens

| Ball | Circumference (mm) | Mass (g) | Wall (mm) | Gauge pressure (kPa) | Effective E (MPa) | Damping (µs) | Drop / rebound (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basketball (size 7) | 760 | 600 | 3 | 55 | 40 | 600 | 1.80 / 1.065 |
| Soccer ball (size 5) | 690 | 430 | 3 | 80 | 30 | 350 | 2.00 / 1.445 |
| Indoor volleyball | 660 | 270 | 2 | 30.5 | 25 | 590 | 1.00 / 0.632 |
| Handball (size 3, with resin) | 590 | 450 | 4 | 30 | 18 | 690 | 2.00 / 0.998 |
| Futsal ball | 630 | 420 | 3.2 | 65 | 28 | 1630 | 2.00 / 0.575 |

Size and mass follow sport specifications. The effective wall stiffness, thickness, and damping are modeling assumptions. The damping values give the listed simulated rebound heights. This is a model calibration check against a sport-specific range, not an independent measurement of any individual ball. Soccer and futsal each use their own size, mass, inflation and rebound target.

- [FIBA equipment](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-official-basketball-rules-and-basketball-equipment.pdf)
- [IFAB Law 2](https://www.theifab.com/laws/latest/the-ball/) and [FIFA football testing manual](https://inside.fifa.com/innovation/standards/footballs)
- [FIVB volleyball rules](https://www.fivb.com/wp-content/uploads/2025/01/FIVB-Volleyball_Rules2025_2028-EN.pdf) and [FIVB homologation protocol](https://www.fivb.com/wp-content/uploads/2024/03/FIVB-Homologation-Regulations_clean-version_website_26042022.pdf)
- [IHF Ball Regulations](https://www.ihf.info/sites/default/files/2021-01/Ball_Regulations_E.pdf)
- [FIFA Futsal Laws, Law 2](https://www.canadasoccer.com/wp-content/uploads/2026/04/FIFA_Futsal_Laws-of_the_Game_2025-2026.pdf)

## Mechanics and scoring

Each ball uses a vertical axisymmetric, linearized hollow shell with 40 meridional elements, 80 free coordinates, membrane extension, meridional bending, gauge-pressure prestress, a uniform adiabatic gas-volume term, wall-stiffness-proportional damping and frictionless compliant ground contact. There is no seam, spin, aerodynamic drag or shell buckling model. Static compression uses balanced polar loads. All scores are for synthetic data generated and fitted with the same discretization. The balls do not share a reduction basis.

Every agent sees the same noise realization per specimen (Gaussian, seed fixed by specimen). Indentation and impulse noise have standard deviations of 0.5% of the signal; height noise is 0.1 mm. Agents choose observables for the shared inverse solver. It uses implicit forward sensitivities through each converged contact step and a static compliance derivative. Truth and held-out data are excluded from model calls. The review prompt names the sport and records each plausibility verdict; it does not enforce a generic rubber range or disqualify a numerically identifiable fit from ROM comparison.

The agent chooses successive mode counts from 4, 8, 12, 16, 24 and 32. Each candidate is projected onto a prefix of the same specimen-specific nominal POD basis trained at 0.35 m. Counts include vertical translation. The tool exposes a selectable result only after two distinct counts are tested; only the fastest measured qualifying candidate can be finalized, and more candidates may be requested. A full-model fallback is available only after exhausting the candidates without meeting tolerance. Timing samples and model responses are retained. A 0.50 m drop is used for selection, and 0.75 m only for scoring. The advisory fit verdict is recorded separately.

Each solve uses 50 µs Newmark steps through 20 ms after initial contact, followed by ballistic center-height prediction through 144 ms after contact. RMSE gives equal weight to 40 samples at 0.5 ms intervals followed by 31 samples at 4 ms intervals. Timings are medians of five single-thread CPU solves after warm-up and exclude inference, fitting, projection setup and basis construction. A small 80-coordinate full model makes solver overhead significant; speedup below one means the selected candidate ran slower than the full model. Measurements of untested mode counts are not available to the agent.

The gpt-oss-20b signal-selection response initially hit its output-token limit. Its successful run used a 2,800-token ceiling, bounded the signal list to the four available signals, and limited the explanation to 240 characters. Its input observations and numerical selection criteria matched the other agents.
