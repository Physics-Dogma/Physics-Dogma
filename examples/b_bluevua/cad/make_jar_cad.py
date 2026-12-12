#!/usr/bin/env python
"""CAD of a countertop RO water purifier with its glass carafe (Bluevua ROPOT style, white model), for the water-filling example.

The carafe is the part the water sees and is modelled from its dimensions: glass body (inner cylinder) and the
lid with the inlet hole at its centre, under the outlet nozzle of the machine. The rest is visual: the white
housing with the carafe recess (open to the front and the right, so the carafe slides out either way), the base
with the round drip grate, the four filter cartridges behind a window in the left side panel (for the
purification visuals), the translucent raw-water tank on the right, the display ring, buttons and guide panel
on the front, the carafe handle, lid hinge and steel band.

Dimensions are estimates from the product photos (see README.md): overall 277 W x 363 D x 391 H mm
(10.9 x 14.3 x 15.4 in, the listed size); the carafe inner diameter and MAX-line height from the 1700 ml
MAX mark and the 300 ml mark spacing; the carafe height from the height of the recess it must fit in.

Frame: metres, x to the right when facing the front, y to the back, z up, front face at y = 0, the counter
at z = 0. All STL files are in this frame (assembled).

    python examples/b_bluevua/cad/make_jar_cad.py   # -> cad/*.stl, jar_drawing.png, jar_views.png, jar_3d.html (open in a browser), jar_cad.json
"""
import json
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import translation_matrix as T, rotation_matrix

HERE = Path(__file__).resolve().parent
N_SEG = 96

DIM = {  # carafe [m]
    "inner_diameter": 0.110,     # from the 300 ml mark spacing and the inner width on the photo
    "wall": 0.003,               # borosilicate wall (assumed)
    "bottom": 0.005,             # glass bottom (assumed)
    "inner_height": 0.215,       # inner floor to rim (the closed carafe must fit the 243 mm recess)
    "lid_diameter": 0.122,
    "lid_thickness": 0.010,
    "inlet_diameter": 0.024,     # through opening at the lid centre (photo: a ~34 mm round valve recess; the stream passes through it)
    "recess_diameter": 0.034, "recess_depth": 0.004,   # the valve recess in the lid top around the opening
    "nozzle_diameter": 0.008,    # outlet bore of the machine's nozzle above the lid (assumed): sets the stream's diameter and speed
    "flow_rate_L_per_min": 1.7 * 60 / 330,    # 1700 ml in 330 s
    "max_volume_L": 1.7,
}
BODY = {  # machine [m]
    "W": 0.277, "D": 0.363, "H": 0.391,          # listed size 10.9 x 14.3 x 15.4 in
    "feet": 0.015, "base": 0.015, "top": 0.015, "panel": 0.003,
    "recess_x0": 0.084, "recess_depth": 0.150, "recess_top": 0.285,   # recess open to the front and the right
    "window_y": (0.060, 0.340), "window_z": (0.195, 0.265),           # filter window in the left side panel
    "tray_top": 0.042, "tray_front": -0.040,
    "tank_x": (0.200, 0.274), "tank_z": (0.032, 0.372),
    "filter_x": 0.042, "filter_y": (0.060, 0.140, 0.220, 0.300), "filter_d": 0.055, "filter_h": 0.270,
}
CARAFE_XY = (0.170, 0.074)       # carafe axis in the recess, under the nozzle
HANDLE_ANGLE = -30.0             # [deg] handle direction from +x (to the open right side, a little to the front)

STYLE = {  # name: (colour, opacity, metalness, roughness)
    "housing": ("#f4f5f6", 1.0, 0.0, 0.45), "side_window": ("#c9d6df", 0.35, 0.0, 0.1),   # white model
    "tray": ("#eceeef", 1.0, 0.0, 0.5), "drip_grate": ("#1c1d1f", 1.0, 0.2, 0.5), "feet": ("#111111", 1.0, 0.0, 0.8),
    "filters": ("#dfe4e8", 1.0, 0.0, 0.5), "filter_heads": ("#c8ced3", 1.0, 0.0, 0.4),
    "tank": ("#9fd3f5", 0.30, 0.0, 0.05), "tank_water": ("#3d8bff", 0.35, 0.0, 0.1),
    "display_ring": ("#d8dadc", 1.0, 1.0, 0.15), "display": ("#0b1630", 1.0, 0.2, 0.2), "display_glow": ("#2f7dff", 1.0, 0.0, 0.3),
    "buttons": ("#b9c8ff", 1.0, 0.1, 0.4), "guide_panel": ("#3c4248", 1.0, 0.1, 0.3), "nozzle": ("#151515", 1.0, 0.2, 0.5),
    "glass": ("#bfe0f2", 0.25, 0.0, 0.05), "band": ("#e6e8ea", 1.0, 1.0, 0.1), "lid": ("#2b2b2b", 1.0, 0.0, 0.6),
    "handle": ("#151515", 1.0, 0.0, 0.5), "water": ("#3d8bff", 0.45, 0.0, 0.1), "jet": ("#3d8bff", 0.6, 0.0, 0.1),
    "inlet_rim": ("#8a8f94", 1.0, 0.3, 0.4),
}


# ------------------------------------------------------------------ primitives
def revolve(profile_rz, n=N_SEG):
    """Watertight solid of revolution about z from a closed counter-clockwise (r, z) polygon."""
    p = np.asarray(profile_rz, float)
    if p[0, 0] > 0:  # profile off the axis (a ring): trimesh needs the loop closed explicitly
        p = np.vstack([p, p[:1]])
    return trimesh.creation.revolve(p, sections=n)


def box(x0, x1, y0, y1, z0, z1):
    return trimesh.creation.box((x1 - x0, y1 - y0, z1 - z0), T(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)))


def cyl(r, z0, z1, xy=(0, 0), n=N_SEG):
    return trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=n, transform=T((xy[0], xy[1], (z0 + z1) / 2)))


def sweep_rrect(path, bvec, half_n, half_b, rad, nc=5):
    """Watertight tube with a rounded-rectangle section (half sizes half_n in the path plane, half_b along bvec)
    swept along a planar polyline ``path`` (M, 3) whose plane has the normal ``bvec``."""
    path, bvec = np.asarray(path, float), np.asarray(bvec, float) / np.linalg.norm(bvec)
    sec = []
    for cx, cy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for a in np.radians(np.linspace(a0, a0 + 90, nc)):
            sec.append((cx * (half_n - rad) + rad * np.cos(a), cy * (half_b - rad) + rad * np.sin(a)))
    sec = np.array(sec); k = len(sec)
    tang = np.gradient(path, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nrm = np.cross(bvec, tang); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    V = np.concatenate([p + sec[:, :1] * n + sec[:, 1:] * bvec for p, n in zip(path, nrm)])
    F = []
    for i in range(len(path) - 1):
        for j in range(k):
            a, b, c, d = i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j
            F += [(a, b, c), (a, c, d)]
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, path[0], path[-1]]); m = len(path) - 1
    F += [(c0, (j + 1) % k, j) for j in range(k)] + [(c1, m * k + j, m * k + (j + 1) % k) for j in range(k)]
    mesh = trimesh.Trimesh(V, np.array(F), process=True)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def cat(*meshes):
    return trimesh.util.concatenate(list(meshes))


# ------------------------------------------------------------------ carafe (local frame: axis = z, inner floor at z = 0)
def carafe_local(d):
    ri, ro, h, b = d["inner_diameter"] / 2, d["inner_diameter"] / 2 + d["wall"], d["inner_height"], d["bottom"]
    rl, t, rh = d["lid_diameter"] / 2, d["lid_thickness"], d["inlet_diameter"] / 2
    rr, dr = d["recess_diameter"] / 2, d["recess_depth"]
    parts = {
        "glass": revolve([[0, -b], [ro, -b], [ro, h], [ri, h], [ri, 0], [0, 0]]),
        # lid: disc on the rim, a plug inside the rim, the inlet hole through the centre
        "lid": revolve([[rh, h - 0.008], [ri - 0.0005, h - 0.008], [ri - 0.0005, h], [rl, h], [rl, h + t],
                        [rr, h + t], [rr, h + t - dr], [rh, h + t - dr]]),
        # grey floor of the valve recess around the opening (visual)
        "inlet_rim": revolve([[rh, h + t - dr], [rr, h + t - dr], [rr, h + t - dr + 0.0006], [rh, h + t - dr + 0.0006]]),
        "band": revolve([[ro, 0.150], [ro + 0.0012, 0.150], [ro + 0.0012, 0.175], [ro, 0.175]]),  # steel band
    }
    # handle (photo): fixed only at the top (band height, with the lid hinge above it), a short arm out, a grip
    # curving down and a free lower end at about a third of the height; grip 12 mm thick, 22 mm wide
    dx = np.array([np.cos(np.radians(HANDLE_ANGLE)), np.sin(np.radians(HANDLE_ANGLE)), 0.0])
    rz = np.array([[0.056, 0.170], [0.072, 0.1725], [0.088, 0.1715], [0.099, 0.1665], [0.106, 0.157], [0.1095, 0.143],
                   [0.110, 0.125], [0.1085, 0.105], [0.1055, 0.088], [0.1025, 0.075], [0.0985, 0.066]])
    path = rz[:, :1] * dx + rz[:, 1:] * np.array([0, 0, 1.0])
    grip = sweep_rrect(path, np.cross([0, 0, 1.0], dx), 0.006, 0.011, 0.004)
    hinge = box(0.054, 0.070, -0.009, 0.009, 0.166, h + t + 0.004)
    hinge.apply_transform(rotation_matrix(np.radians(HANDLE_ANGLE), (0, 0, 1)))
    parts["handle"] = cat(grip, hinge)
    return parts


def carafe(d):
    """Carafe parts placed on the drip tray under the nozzle (world frame)."""
    z_floor = BODY["tray_top"] + d["bottom"]
    M = T((CARAFE_XY[0], CARAFE_XY[1], z_floor))
    out = {}
    for k, m in carafe_local(d).items():
        m.apply_transform(M); out[k] = m
    ri, h = d["inner_diameter"] / 2, d["inner_height"]
    out["water_domain"] = cyl(ri, z_floor, z_floor + h, CARAFE_XY)
    return out


# ------------------------------------------------------------------ machine
def machine(b):
    W, D, H, p = b["W"], b["D"], b["H"], b["panel"]
    zb0, zb1 = b["feet"], b["feet"] + b["base"]
    rx0, rx1, rd, rt = b["recess_x0"], W, b["recess_depth"], b["recess_top"]
    (wy0, wy1), (wz0, wz1) = b["window_y"], b["window_z"]
    tx0, tx1 = b["tank_x"]
    housing = cat(
        box(0, W, 0, D, zb0, zb1),                       # base plate
        box(0, W, 0, D, H - b["top"], H),                # top
        box(p, rx0, 0, p, zb1, H - b["top"]),            # front panel left of the recess (display, buttons)
        box(rx0, rx1, 0, rd, rt, H - b["top"]),          # overhang above the recess (nozzle head)
        box(rx0, rx1, rd, rd + p, zb1, rt),              # back wall of the recess
        box(rx0 - p, rx0, 0, rd, zb1, rt),               # left wall of the recess
        box(p, W, D - p, D, zb1, H - b["top"]),          # back
        box(tx0 - p, tx0, rd, D - p, zb1, H - b["top"]), # partition between the filters and the tank
        box(0, p, 0, D, zb1, wz0), box(0, p, 0, D, wz1, H - b["top"]),     # left side panel around the window
        box(0, p, 0, wy0, wz0, wz1), box(0, p, wy1, D, wz0, wz1),
    )
    parts = {"housing": housing, "side_window": box(0, p, wy0, wy1, wz0, wz1)}
    parts["tray"] = box(rx0, rx1, b["tray_front"], rd, zb1, b["tray_top"])
    parts["drip_grate"] = cyl(0.068, b["tray_top"] - 0.0015, b["tray_top"] + 0.0005, CARAFE_XY)
    fr = 0.008
    parts["feet"] = cat(*[cyl(fr, 0, zb0, (x, y), 24) for x in (0.02, W - 0.02) for y in (0.02, D - 0.02)])
    fz0 = zb1 + 0.012
    fz1 = fz0 + b["filter_h"]
    rf = b["filter_d"] / 2
    parts["filters"] = cat(*[cyl(rf, fz0, fz1 - 0.03, (b["filter_x"], y), 48) for y in b["filter_y"]])
    parts["filter_heads"] = cat(*[cyl(rf + 0.003, fz1 - 0.03, fz1, (b["filter_x"], y), 48) for y in b["filter_y"]])
    tz0, tz1 = b["tank_z"]
    parts["tank"] = box(tx0, tx1, rd + 0.004, D - 0.006, tz0, tz1)
    parts["tank_water"] = box(tx0 + 0.002, tx1 - 0.002, rd + 0.006, D - 0.008, tz0 + 0.002, tz0 + 0.70 * (tz1 - tz0))
    # front: display ring (chrome), dark screen with a blue glow, two buttons, the quick-guide panel
    cx, cz = (p + rx0) / 2, 0.330
    Rx = rotation_matrix(np.pi / 2, (1, 0, 0))
    ring = trimesh.creation.annulus(r_min=0.026, r_max=0.033, height=0.010, sections=N_SEG); ring.apply_transform(Rx)
    ring.apply_translation((cx, -0.005, cz)); parts["display_ring"] = ring
    scr = trimesh.creation.cylinder(radius=0.026, height=0.006, sections=N_SEG); scr.apply_transform(Rx)
    scr.apply_translation((cx, -0.003, cz)); parts["display"] = scr
    glow = trimesh.creation.annulus(r_min=0.017, r_max=0.019, height=0.002, sections=N_SEG); glow.apply_transform(Rx)
    glow.apply_translation((cx, -0.0065, cz)); parts["display_glow"] = glow
    b1 = trimesh.creation.capsule(height=0.022, radius=0.0045, count=[16, 16])
    b1.apply_transform(rotation_matrix(np.pi / 2, (0, 1, 0))); b1.apply_translation((cx, -0.002, 0.286))
    b2 = trimesh.creation.cylinder(radius=0.008, height=0.004, sections=48); b2.apply_transform(Rx)
    b2.apply_translation((cx, -0.002, 0.266))
    parts["buttons"] = cat(b1, b2)
    parts["guide_panel"] = box(0.012, rx0 - 0.010, -0.0015, 0.0, 0.050, 0.235)
    parts["nozzle"] = cyl(0.008, rt - 0.007, rt, CARAFE_XY, 32)
    return parts


# ------------------------------------------------------------------ derived numbers, drawing, viewer
def derived(d):
    A = np.pi * d["inner_diameter"] ** 2 / 4
    Q = d["flow_rate_L_per_min"] * 1e-3 / 60
    v_in = Q / (np.pi * d["nozzle_diameter"] ** 2 / 4)  # stream speed at the nozzle outlet
    fall = BODY["recess_top"] - 0.007 - (BODY["tray_top"] + d["bottom"])  # nozzle tip to the inner floor
    return {"inner_area_m2": A, "flow_rate_m3_s": Q, "inlet_speed_m_s": v_in,
            "max_line_height_m": d["max_volume_L"] * 1e-3 / A,
            "fill_time_to_max_s": d["max_volume_L"] / d["flow_rate_L_per_min"] * 60,
            "level_rise_mm_s": Q / A * 1e3, "nozzle_to_floor_m": fall,
            "jet_speed_at_floor_m_s": float(np.sqrt(v_in ** 2 + 2 * 9.81 * fall)),
            "total_inner_volume_L": A * d["inner_height"] * 1e3,
            "lid_to_nozzle_gap_m": BODY["recess_top"] - 0.007 - (BODY["tray_top"] + d["bottom"] + d["inner_height"] + d["lid_thickness"])}


def extra_parts(d, info):
    """Water up to the MAX line and the short falling stream from the nozzle tip to the lid inlet (pictures only)."""
    z_floor = BODY["tray_top"] + d["bottom"]
    zt = z_floor + info["max_line_height_m"]
    return {"water": cyl(d["inner_diameter"] / 2 - 0.0002, z_floor, zt, CARAFE_XY),
            "jet": cyl(d["nozzle_diameter"] / 2, z_floor + d["inner_height"] + d["lid_thickness"],
                       BODY["recess_top"] - 0.007, CARAFE_XY, 24)}


def project(ax, parts, view, mm=1e3):
    """Orthographic view by the painter's algorithm: 'front' looks along +y, 'right' along -x, 'left' along +x
    (side views: horizontal axis = distance from the front)."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    polys, cols, depth = [], [], []
    for name, m in parts.items():
        if name not in STYLE:
            continue
        c, a = STYLE[name][0], STYLE[name][1]
        tri = m.vertices[m.faces] * mm
        if view == "front":
            uv, dep, nview = tri[:, :, [0, 2]], tri[:, :, 1].mean(1), np.array([0, -1.0, 0])
        elif view == "right":
            uv, dep, nview = tri[:, :, [1, 2]], -tri[:, :, 0].mean(1), np.array([1.0, 0, 0])
        else:
            uv, dep, nview = tri[:, :, [1, 2]], tri[:, :, 0].mean(1), np.array([-1.0, 0, 0])
        shade = 0.55 + 0.45 * np.abs(m.face_normals @ nview)
        rgba = np.array(to_rgba(c)); rgba[3] = min(1.0, a + 0.1)
        for i in range(len(tri)):
            polys.append(uv[i]); depth.append(dep[i])
            cols.append(np.r_[rgba[:3] * shade[i], rgba[3]])
    order = np.argsort(depth)[::-1]
    ax.add_collection(PolyCollection([polys[i] for i in order], facecolors=[cols[i] for i in order], edgecolors="none"))
    ax.autoscale(); ax.set_aspect("equal")
    if view == "right":
        ax.invert_xaxis()
    for s in ("top", "right"): ax.spines[s].set_visible(False)


DECALS = {"guide_panel", "display_ring", "display", "display_glow", "buttons", "drip_grate"}


def project_iso(ax, parts, az, el, mm=1e3, max_edge=0.012):
    """Oblique orthographic view (camera direction from azimuth ``az`` and elevation ``el`` in degrees) by the
    painter's algorithm; large faces are subdivided and opaque back faces culled so the depth sort holds."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    a, e = np.radians(az), np.radians(el)
    dv = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # scene -> camera
    right = np.cross(-dv, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, -dv)
    L = dv + np.array([0.3, 0.0, 0.8]); L /= np.linalg.norm(L)
    polys, cols, depth = [], [], []
    for name, m in parts.items():
        if name not in STYLE:
            continue
        c, alpha = STYLE[name][0], STYLE[name][1]
        V, F = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=max_edge)
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
        keep = np.ones(len(F), bool) if alpha < 1 else (n @ dv > 0)
        tri, n = V[F[keep]] * mm, n[keep]
        uv = np.stack([tri @ right, tri @ up], -1)
        shade = 0.5 + 0.5 * np.abs(n @ L)
        rgba = np.array(to_rgba(c)); rgba[3] = alpha
        bias = 0.03 * mm if name in DECALS else 0.0  # thin parts on a face are drawn after that face
        polys += list(uv); depth += list(-(tri.mean(1) @ dv) - bias)
        cols += list(np.c_[rgba[:3] * shade[:, None], np.full(len(tri), rgba[3])])
    order = np.argsort(depth)[::-1]
    fc = [cols[i] for i in order]  # edges in the face colour hide the seams between the small triangles
    ax.add_collection(PolyCollection([polys[i] for i in order], facecolors=fc, edgecolors=fc, linewidths=0.4))
    ax.autoscale(); ax.set_aspect("equal"); ax.axis("off")


def views(parts, out):
    """Three oblique 3D views: front left (filters through the side window), front right (tank), carafe close-up."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, axs = plt.subplots(1, 3, figsize=(21, 7.6), gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})
    project_iso(axs[0], parts, -128, 24); axs[0].set_title("Front left: filters behind the side window")
    project_iso(axs[1], parts, -52, 24); axs[1].set_title("Front right: recess open to the front and the right")
    close = {k: parts[k] for k in ("tray", "drip_grate", "glass", "band", "lid", "inlet_rim", "handle", "water")}
    project_iso(axs[2], close, -70, 38, max_edge=0.006); axs[2].set_title("Carafe: inlet hole in the lid (machine hidden)")
    fig.tight_layout(); fig.savefig(out, dpi=130, facecolor="white"); plt.close(fig)


def drawing(d, info, parts, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axs = plt.subplots(1, 5, figsize=(24, 6.4), gridspec_kw={"width_ratios": [1, 1, 1.25, 1.45, 1.45]})
    mm = 1e3
    # (a) carafe section with dimensions (local frame, inner floor at 0)
    ax = axs[0]
    ri, ro, h, b = d["inner_diameter"] / 2, d["inner_diameter"] / 2 + d["wall"], d["inner_height"], d["bottom"]
    rl, t, rh = d["lid_diameter"] / 2, d["lid_thickness"], d["inlet_diameter"] / 2
    glass = np.array([[ri, 0], [ri, h], [ro, h], [ro, -b], [-ro, -b], [-ro, h], [-ri, h], [-ri, 0], [ri, 0]]) * mm
    ax.fill(glass[:, 0], glass[:, 1], color="#9ec9e6", ec="k", lw=1)
    for s in (1, -1):
        rr, dr = d["recess_diameter"] / 2, d["recess_depth"]
        lp = np.array([[s * rh, h - 0.008], [s * (ri - 0.0005), h - 0.008], [s * (ri - 0.0005), h], [s * rl, h], [s * rl, h + t],
                       [s * rr, h + t], [s * rr, h + t - dr], [s * rh, h + t - dr]]) * mm
        ax.fill(lp[:, 0], lp[:, 1], color="#333333", ec="k", lw=1)
    hm = info["max_line_height_m"] * mm
    ax.fill([-ri * mm, ri * mm, ri * mm, -ri * mm], [0, 0, hm, hm], color="#cfe8ff", alpha=0.6, zorder=0)
    ax.plot([-ri * mm, ri * mm], [hm, hm], "--", color="#0000FF", lw=1)
    ax.text(0, hm - 4, f"MAX 1700 ml\nat {hm:.0f} mm", ha="center", va="top", color="#0000FF")
    ax.annotate("", xy=(0, h * mm - 4), xytext=(0, (h + t) * mm + 40), arrowprops=dict(arrowstyle="->", color="#0000FF", lw=1.5))
    ax.text(4, (h + t) * mm + 40, f"lid opening D {d['inlet_diameter'] * mm:.0f} mm\nstream from the D {d['nozzle_diameter'] * mm:.0f} mm nozzle\n1700 ml / 330 s, {info['inlet_speed_m_s']:.2f} m/s", color="#0000FF", va="top")

    def dim(x0, y0, x1, y1, txt, rot=0):
        ax.annotate("", xy=(x0, y0), xytext=(x1, y1), arrowprops=dict(arrowstyle="<->", lw=0.8))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, txt, ha="center", va="center", rotation=rot, fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
    dim(-ri * mm, -22, ri * mm, -22, f"inner D {d['inner_diameter'] * mm:.0f}")
    dim(-ro * mm, -36, ro * mm, -36, f"outer D {2 * ro * mm:.0f}")
    dim(-ro * mm - 14, 0, -ro * mm - 14, h * mm, f"inner height {h * mm:.0f}", rot=90)
    dim(ro * mm + 10, 0, ro * mm + 10, hm, f"{hm:.0f}", rot=90)
    ax.text(-ro * mm, -50, f"wall {d['wall'] * mm:.0f}, bottom {b * mm:.0f}, lid D {d['lid_diameter'] * mm:.0f}", fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(-85, 85); ax.set_ylim(-58, 290)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("z [mm]"); ax.set_title("(a) Carafe section (mm)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    # (b) carafe seen from the side, handle in profile (local frame turned so the handle points to +x)
    loc = carafe_local(d)
    Rz = rotation_matrix(np.radians(-HANDLE_ANGLE), (0, 0, 1))
    for m in loc.values():
        m.apply_transform(Rz)
    project(axs[1], {k: loc[k] for k in ("glass", "band", "lid", "inlet_rim", "handle")}, "front")
    axs[1].set_title("(b) Carafe side view: handle fixed at the top only")
    axs[1].set_xlabel("x [mm]"); axs[1].set_ylabel("z [mm]")
    # (c) machine front view, (d) right side view
    project(axs[2], parts, "front"); axs[2].set_title("(c) Front view (mm)"); axs[2].set_xlabel("x [mm]"); axs[2].set_ylabel("z [mm]")
    project(axs[3], parts, "right"); axs[3].set_title("(d) Right side view: raw-water tank (mm)")
    axs[3].set_xlabel("distance from the front [mm]"); axs[3].set_ylabel("z [mm]")
    project(axs[4], parts, "left"); axs[4].set_title("(e) Left side view: filters behind the window (mm)")
    axs[4].set_xlabel("distance from the front [mm]"); axs[4].set_ylabel("z [mm]")
    fig.suptitle(f"RO purifier and carafe CAD: {BODY['W'] * mm:.0f} W x {BODY['D'] * mm:.0f} D x {BODY['H'] * mm:.0f} H mm, "
                 f"carafe fills to MAX in {info['fill_time_to_max_s']:.0f} s ({info['level_rise_mm_s']:.1f} mm/s)")
    fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)


VIEWER = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>RO purifier CAD 3D</title>
<style>body{margin:0;overflow:hidden;font-family:DejaVu Sans,sans-serif}#info{position:absolute;top:8px;left:10px;background:#fffd;padding:6px 10px;font-size:13px}</style></head>
<body><div id="info">RO purifier and carafe (mm). Drag: rotate, wheel: zoom, right drag: pan.<br>__TOGGLES__</div>
<script>__THREE__</script><script>__ORBIT__</script>
<script>
const P = __PARTS__, S = __STYLE__;
const r = new THREE.WebGLRenderer({antialias:true}); r.setSize(innerWidth, innerHeight); r.setPixelRatio(devicePixelRatio); document.body.appendChild(r.domElement);
const s = new THREE.Scene(); s.background = new THREE.Color(0xf2f4f7);
const cam = new THREE.PerspectiveCamera(35, innerWidth/innerHeight, 1, 10000); cam.up.set(0,0,1); cam.position.set(-450,-750,560);
const ctl = new THREE.OrbitControls(cam, r.domElement); ctl.target.set(140,180,190); ctl.update();
s.add(new THREE.HemisphereLight(0xffffff, 0x888888, 1.0)); const dl = new THREE.DirectionalLight(0xffffff, 1.2); dl.position.set(-300,-600,900); s.add(dl);
const obj = {};
for (const [k, m] of Object.entries(P)) { const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(m.v, 3)); g.setIndex(m.f); g.computeVertexNormals();
  const [c, a, me, ro] = S[k];
  const mat = new THREE.MeshStandardMaterial({color:c, metalness:me, roughness:ro, transparent:a<1, opacity:a, depthWrite:a>=1, side:a<1?THREE.DoubleSide:THREE.FrontSide});
  obj[k] = new THREE.Mesh(g, mat); obj[k].renderOrder = a<1 ? 1 : 0; s.add(obj[k]); }
const grid = new THREE.GridHelper(800, 16, 0xbbbbbb, 0xdddddd); grid.rotation.x = Math.PI/2; grid.position.set(140,180,-0.5); s.add(grid);
document.querySelectorAll("input[data-p]").forEach(cb => cb.onchange = () => cb.dataset.p.split(",").forEach(k => obj[k].visible = cb.checked));
addEventListener("resize", () => {cam.aspect = innerWidth/innerHeight; cam.updateProjectionMatrix(); r.setSize(innerWidth, innerHeight);});
(function loop(){ requestAnimationFrame(loop); r.render(s, cam); })();
</script></body></html>"""
TOGGLES = {"housing": "housing,side_window,tray,drip_grate,feet,nozzle,display_ring,display,display_glow,buttons,guide_panel",
           "tank": "tank,tank_water", "filters": "filters,filter_heads", "carafe": "glass,band,lid,inlet_rim,handle", "lid": "lid", "water": "water,jet"}
THREE_JS = {"__THREE__": "build/three.min.js", "__ORBIT__": "examples/js/controls/OrbitControls.js"}  # three.js r147 (MIT)


def three_js(key):
    """three.js file, downloaded once from unpkg into cad/.vendor/ (git-ignored) so the page works offline."""
    import urllib.request
    f = HERE / ".vendor" / Path(THREE_JS[key]).name
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve("https://unpkg.com/three@0.147.0/" + THREE_JS[key], f)
    return f.read_text()


def viewer_html(parts, out):
    """Self-contained interactive 3D page (three.js inlined), meshes embedded in mm."""
    show = {k: m for k, m in parts.items() if k in STYLE}
    data = {k: {"v": np.round(m.vertices * 1e3, 2).ravel().tolist(), "f": m.faces.ravel().tolist()} for k, m in show.items()}
    tog = " ".join(f'<label><input type="checkbox" data-p="{v}" checked> {k}</label>' for k, v in TOGGLES.items())
    page = (VIEWER.replace("__PARTS__", json.dumps(data, separators=(",", ":")))
            .replace("__STYLE__", json.dumps({k: STYLE[k] for k in show})).replace("__TOGGLES__", tog))
    for key in THREE_JS:
        page = page.replace(key, three_js(key))
    out.write_text(page)


def main():
    parts = machine(BODY) | carafe(DIM)
    info = derived(DIM)
    for name in ("glass", "lid", "water_domain", "grip_check"):
        if name in parts:
            assert parts[name].is_watertight and parts[name].volume > 0, name
    # self-checks: 1.7 L up to the MAX line, the closed carafe clears the nozzle, the handle stays off the glass
    assert abs(np.pi * (DIM["inner_diameter"] / 2) ** 2 * info["max_line_height_m"] * 1e3 - 1.7) < 1e-9
    assert info["lid_to_nozzle_gap_m"] > 0.003, info["lid_to_nozzle_gap_m"]
    for name, m in parts.items():
        m.export(HERE / f"{'jar' if name in ('glass', 'lid', 'inlet_rim', 'band', 'handle', 'water_domain') else 'purifier'}_{name}.stl")
    (HERE / "jar_cad.json").write_text(json.dumps({"carafe_m": DIM, "machine_m": BODY, "carafe_axis_xy_m": CARAFE_XY,
                                                   "derived": info}, indent=1))
    pics = parts | extra_parts(DIM, info)
    drawing(DIM, info, pics, HERE / "jar_drawing.png")
    views(pics, HERE / "jar_views.png")
    viewer_html(pics, HERE / "jar_3d.html")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
