"""CAD of the footed beer goblet: STL meshes, parameter JSON and a dimensioned drawing.

    python examples/c_beer_pong/cad/make_goblet_cad.py

The geometry is ``src/grasp/goblet.py`` (surface of revolution). Outputs next to this file: goblet_glass.stl, goblet_beer.stl (beer up to the
level 40 mm below the rim, without balls), goblet_cad.json, goblet_drawing.png (section with dimensions; outer width against height
of the CAD, blue, and measured in the video, black: ``../video_analysis/measure_goblet.py``). Metres in the code, millimetres in the
files and the drawing.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from src.grasp.goblet import GobletSpec  # noqa: E402

BLUE = "#0000FF"


def main():
    g = GobletSpec()
    glass, beer = g.glass_mesh(), g.beer_mesh()
    for name, m in (("glass", glass), ("beer", beer)):
        assert m.is_watertight and m.volume > 0, name
        s = m.copy()
        s.apply_scale(1e3)          # STL in mm
        s.export(HERE / f"goblet_{name}.stl")
    info = {"rim_outer_d_mm": 1e3 * g.rim_d, "bowl_max_d_mm": 1e3 * g.bowl_d, "bowl_max_z_mm": 1e3 * g.bowl_z,
            "lower_cylinder_outer_d_mm": 1e3 * g.cyl_d, "foot_d_mm": 1e3 * g.foot_d, "height_mm": 1e3 * g.height,
            "bowl_from_z_mm": 1e3 * g.cyl_top, "foot_to_z_mm": 1e3 * g.foot_top, "wall_mm": 1e3 * g.wall,
            "inner_floor_z_mm": 1e3 * g.floor, "beer_level_z_mm": 1e3 * g.level_z, "beer_volume_ml": 1e6 * g.beer_volume(),
            "glass_volume_ml": 1e6 * glass.volume, "glass_mass_g_at_2.5": 1e3 * 2500.0 * glass.volume,
            "source": "estimate from BeerPong.mp4 with the 40 mm ball as scale, see examples/c_beer_pong/README.md"}
    (HERE / "goblet_cad.json").write_text(json.dumps(info, indent=1))
    drawing(g, info, HERE / "goblet_drawing.png")
    print(json.dumps(info, indent=1))


def drawing(g: GobletSpec, info: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    mm = 1e3
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    poly = g.glass_polygon() * mm
    for s in (1, -1):
        ax.fill(s * poly[:, 0], poly[:, 1], color="#9ec9e6", ec="k", lw=1)
    zl = g.level_z * mm
    z = np.linspace(g.floor * mm, zl, 100)
    ri = g.rho_inner(z / mm) * mm
    ax.fill(np.r_[ri, -ri[::-1]], np.r_[z, z[::-1]], color="#d99a1c", alpha=0.55, lw=0, zorder=0)
    ax.axhline(zl, color=BLUE, lw=0.8, ls="--")
    ax.text(-62, zl + 1.5, f"beer level {zl:.0f} mm", color=BLUE, fontsize=9)

    def hdim(z0, x0, x1, txt, dy=0.0):
        ax.annotate("", xy=(x0, z0), xytext=(x1, z0), arrowprops=dict(arrowstyle="<->", lw=0.8))
        ax.text(0.5 * (x0 + x1), z0 + 2 + dy, txt, ha="center", va="bottom", fontsize=9)

    def vdim(x0, z0, z1, txt):
        ax.annotate("", xy=(x0, z0), xytext=(x0, z1), arrowprops=dict(arrowstyle="<->", lw=0.8))
        ax.text(x0 - 1.5, 0.5 * (z0 + z1), txt, ha="right", va="center", rotation=90, fontsize=9)

    r = g.rim_d * mm / 2
    hdim(g.height * mm + 6, -r, r, f"rim outer D {g.rim_d * mm:.0f}")
    rb = g.bowl_d * mm / 2
    hdim(g.bowl_z * mm, -rb, rb, f"bowl D {g.bowl_d * mm:.0f}", dy=-9)
    rc = g.cyl_d * mm / 2
    hdim(40, -rc, rc, f"D {g.cyl_d * mm:.0f}", dy=-8)
    rf = g.foot_d * mm / 2
    hdim(-6, -rf, rf, f"foot D {g.foot_d * mm:.0f}")
    vdim(66, 0, g.height * mm, f"height {g.height * mm:.0f}")
    vdim(60, g.cyl_top * mm, g.height * mm, f"bowl {(g.height - g.cyl_top) * mm:.0f}")
    vdim(-66, g.foot_top * mm, g.cyl_top * mm, f"hollow cylinder {(g.cyl_top - g.foot_top) * mm:.0f}")
    vdim(-70, 0, g.foot_top * mm, "foot 14")
    ax.text(-62, g.floor * mm + 18, f"wall {g.wall * mm:.2f}\nbase {g.floor * mm:.0f}", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(-85, 85)
    ax.set_ylim(-16, 156)
    ax.set_xlabel("radial position [mm]")
    ax.set_ylabel("height above the table [mm]")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Section (mm)")
    ax = axs[1]
    zz = np.linspace(0, g.height, 300)
    ax.plot(2 * g.rho_outer(zz) * mm, zz * mm, color=BLUE, lw=2, label="this work (CAD)")
    w = np.loadtxt(HERE.parent / "video_analysis" / "goblet_widths.csv", delimiter=",")
    ok = w[:, 0] > 36            # below, the shadow of the foot spoils the video width
    ax.plot(w[ok, 1], w[ok, 0], "o", color="k", ms=4, label="video (outer width)")
    ax.set_xlabel("outer width [mm]")
    ax.set_ylabel("height above the table [mm]")
    ax.legend(frameon=False, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Outer width against height")
    fig.suptitle(f"Beer goblet CAD: {g.height * mm:.0f} mm tall, beer {info['beer_volume_ml']:.0f} ml to {zl:.0f} mm", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
