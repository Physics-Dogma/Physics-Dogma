"""Figure: added mass and quadratic damping of the BlueROV2 Heavy from this work (Capytaine, LBM) against the published sets
(von Benzon et al. 2022, Wu 2018). Writes examples/o_rov/results/validation/coefficients.png."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rov import params as PR  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = [("this work", PR.identified(), "#2b7bba"), ("von Benzon 2022", PR.von_benzon_2022(), "#e07b39"), ("Wu 2018", PR.wu_2018(), "#7f7f7f")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lab = ["surge", "sway", "heave"]
    x = np.arange(3)
    w = 0.26
    for i, (name, P, c) in enumerate(sets):
        ax[0].bar(x + (i - 1) * w, np.diag(P.MA)[:3], w, label=name, color=c)
        ax[1].bar(x + (i - 1) * w, P.D_quad[:3], w, label=name, color=c)
    P = PR.identified()
    if P.D_quad_neg is not None and P.D_quad_neg[2] != P.D_quad[2]:
        ax[1].bar(2 - w + 0.06, P.D_quad_neg[2], 0.12, color="#9ecae1", label="this work, heave up")
    ax[0].set_xticks(x, lab)
    ax[0].set_ylabel("added mass [kg]")
    ax[0].set_title("added mass (this work: Capytaine on the CAD)")
    ax[1].set_xticks(x, lab)
    ax[1].set_ylabel("quadratic damping [N s$^2$/m$^2$]")
    ax[1].set_title("quadratic damping (this work: LBM tow, Re 1.7e5)")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = ROOT / "examples" / "o_rov" / "results" / "validation" / "coefficients.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
