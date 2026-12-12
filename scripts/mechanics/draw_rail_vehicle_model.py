#!/usr/bin/env python
"""Schematic of the proposed passenger rail vehicle model (side view, not to scale) for the rail-joint study.

Car body (bounce z_c, pitch theta_c) on two bogies (bounce z_b, pitch theta_b) through the secondary suspension,
each bogie on two wheelsets (bounce z_w) through the primary suspension; Hertzian wheel-rail contact in series with the
track (rail on pads, sleepers and ballast as a beam on an elastic foundation); dipped rail joints every 25 m.
Output: results/studies/rail_joint/vehicle_model.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parents[2] / "results/studies/rail_joint"


def spring(ax, x, y0, y1, n=6, w=0.18, **kw):
    y = np.linspace(y0, y1, 2 * n + 3)
    xs = np.full_like(y, x)
    xs[2:-2] += w * np.array([(-1) ** i for i in range(len(y) - 4)])
    ax.plot(xs, y, color="#000000", lw=1.0, **kw)


def damper(ax, x, y0, y1, w=0.16):
    ym = 0.5 * (y0 + y1)
    ax.plot([x, x], [y0, ym - 0.08], color="#000000", lw=1.0)
    ax.plot([x - w, x - w, x + w, x + w], [ym + 0.12, ym - 0.12, ym - 0.12, ym + 0.12], color="#000000", lw=1.0)
    ax.plot([x - 0.7 * w, x + 0.7 * w], [ym + 0.02, ym + 0.02], color="#000000", lw=1.6)
    ax.plot([x, x], [ym + 0.02, y1], color="#000000", lw=1.0)


def arrow(ax, x, y, dy=0.55, label="", dx_text=0.12):
    ax.add_patch(FancyArrowPatch((x, y), (x, y + dy), arrowstyle="-|>", mutation_scale=9, color="#0000FF", lw=1.1))
    ax.text(x + dx_text, y + dy * 0.75, label, color="#0000FF", fontsize=9, va="center")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(-10.2, 9.6)
    ax.set_ylim(-1.55, 4.35)
    ax.axis("off")
    ax.set_aspect("equal")
    yr = 0.0                                      # rail top
    # rail with two dipped joints (drawn exaggerated)
    x = np.linspace(-8.5, 8.5, 2000)
    r = np.zeros_like(x)
    for xj in [-6.0, 6.0]:
        u = np.abs(x - xj) / 1.2                  # dip of Mandal et al. eq. (7): h (1 - sin(2 pi u / lam_d)), u <= lam_d / 4
        r -= 0.16 * np.where(u <= 0.25, 1 - np.sin(2 * np.pi * u), 0.0)
    ax.fill_between(x, r - 0.12, r, color="#7F7F7F", lw=0)
    for xj in [-6.0, 6.0]:
        ax.plot([xj, xj], [-0.32, -0.16], color="#7F7F7F", lw=0.8)
        ax.text(xj + (0.0 if xj > 0 else -1.3), -0.44, "rail joint\n(dip, drawn enlarged)", ha="center", va="top", fontsize=8, color="#555555")
    ax.annotate("", xy=(-6.0, -1.05), xytext=(6.0, -1.05), arrowprops=dict(arrowstyle="<->", color="#555555", lw=0.8))
    ax.text(0, -1.0, "joint spacing 25 m (not to scale)", ha="center", va="bottom", fontsize=8, color="#555555")
    # track springs under the wheels and wheels
    lp, ls = 0.75, 4.8
    rw = 0.38
    bogie_y, body_y = 1.30, 2.55
    for xb in [-ls, ls]:
        for xw in [xb - lp, xb + lp]:
            ax.add_patch(Circle((xw, yr + rw), rw, fc="#FFFFFF", ec="#000000", lw=1.2))
            ax.plot(xw, yr + rw, "o", color="#000000", ms=3)
            ax.plot([xw], [yr + 0.01], marker="v", color="#C62828", ms=5)
            # primary spring + damper
            spring(ax, xw - 0.13, yr + rw, bogie_y, n=4, w=0.09)
            damper(ax, xw + 0.15, yr + rw, bogie_y, w=0.08)
        # bogie frame
        ax.add_patch(Rectangle((xb - lp - 0.45, bogie_y), 2 * lp + 0.9, 0.22, fc="#D9D9D9", ec="#000000", lw=1.1))
        # secondary spring + damper
        spring(ax, xb - 0.2, bogie_y + 0.22, body_y, n=5, w=0.12)
        damper(ax, xb + 0.22, bogie_y + 0.22, body_y, w=0.1)
        arrow(ax, xb - lp - 0.3, bogie_y + 0.11, 0.5, "$z_b$")
        ax.annotate("", xy=(xb + lp + 0.55, bogie_y + 0.45), xytext=(xb + lp + 0.55, bogie_y - 0.2),
                    arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.6", color="#0000FF", lw=1.0))
        ax.text(xb + lp + 0.75, bogie_y + 0.12, r"$\theta_b$", color="#0000FF", fontsize=9)
        for xw in [xb - lp, xb + lp]:
            arrow(ax, xw - rw - 0.12, yr + 0.15, 0.45, "", dx_text=0)
            ax.text(xw - rw - 0.2, yr + 0.5, "$z_w$", color="#0000FF", fontsize=9, ha="right")
    # car body
    ax.add_patch(Rectangle((-7.6, body_y), 15.2, 1.25, fc="#F2F2F2", ec="#000000", lw=1.3))
    ax.plot(0, body_y + 0.62, marker="o", color="#000000", ms=4)
    arrow(ax, 0.0, body_y + 0.62, 0.55, "$z_c$ (bounce)")
    ax.annotate("", xy=(1.4, body_y + 0.98), xytext=(1.4, body_y + 0.22),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.6", color="#0000FF", lw=1.1))
    ax.text(1.75, body_y + 0.6, r"$\theta_c$ (pitch)", color="#0000FF", fontsize=9)
    ax.annotate("", xy=(ls, body_y + 1.4), xytext=(0, body_y + 1.4), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(ls / 2, body_y + 1.45, "$l_s$ = 14.57 m", ha="center", va="bottom", fontsize=8.5)
    ax.annotate("", xy=(-ls + lp, -0.62), xytext=(-ls - lp, -0.62), arrowprops=dict(arrowstyle="<->", lw=0.8, color="#555555"))
    ax.text(-ls, -0.68, "2 $l_p$ = 2.16 m", ha="center", va="top", fontsize=8, color="#555555")
    ax.annotate("motion at constant speed v", xy=(9.4, body_y + 1.6), xytext=(7.4, body_y + 1.6), fontsize=8.5,
                va="center", ha="right", arrowprops=dict(arrowstyle="-|>", lw=1.0))
    # labels
    ax.text(-7.45, body_y + 1.02, "car body  $m_c$ = 48.2 t, $I_c$ = 4.5e6 kg m$^2$", fontsize=8.5)
    ax.text(ls + 0.45, (bogie_y + body_y) / 2 - 0.02, "secondary suspension\n(air spring + damper,\n2 per bogie)", fontsize=8)
    ax.text(-ls - lp - 0.45, bogie_y + 0.3, "bogie frame\n$m_b$ = 3.0 t", fontsize=8, ha="right")
    ax.text(ls + lp + 0.95, yr + 0.2, "primary suspension\n(spring + damper,\n2 per wheelset)", fontsize=8)
    ax.text(-ls - lp - 0.95, yr + 0.15, "wheelset $m_w$ = 981 kg\nHertz contact (red) in series\nwith the track (rail on pads,\nsleepers, ballast)",
            fontsize=8, ha="right", va="bottom")
    fig.savefig(OUT / "vehicle_model.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "vehicle_model.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
