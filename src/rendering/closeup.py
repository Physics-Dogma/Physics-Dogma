"""Helpers for the deformation close-up (CLAUDE.md): the faces of the deformable body coloured by face strain (white 0, #FF0000 at
the 99th percentile of the run, larger values stay red), the mesh lines drawn on top in one plain dark colour (``EDGE_COLOR``),
a colour bar and a caption. Lines are projected with the camera of the render (``FreeCamera.project``), so they sit exactly on the
rendered surface. Colours come from ``deformation_lines``. ``draw_strain_lines`` (lines coloured by strain) is kept for callers
that still use it (beer_pong).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.rendering.deformation_lines import EDGE_COLOR, edge_strain, edges_of, face_strain, red_end, strain_colors
from src.rendering.scene_renderer import view_params

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BODY_GREY = (0.42, 0.45, 0.50)   # neutral body colour in close-ups so white lines stay visible


def surface_edges(faces: np.ndarray, quarter=False) -> np.ndarray:
    """Unique edges of triangles/quads of the boundary (for tetrahedral meshes pass the boundary faces).
    ``quarter=True``: ``faces`` come from ``fem_object.surface_triangles`` (each quadratic face split into 4 triangles, the
    last quarter being the middle one); its edges join mid-edge nodes and are no element edges, so they are left out.
    An integer ``quarter`` = n: ``faces`` is n such blocks one after the other (mirrored copies of a quarter model)."""
    F = np.asarray(faces)
    if not quarter:
        return edges_of(F)
    nb = int(quarter)
    L = len(F) // nb
    mid = np.concatenate([F[b * L + 3 * (L // 4):(b + 1) * L] for b in range(nb)])   # middle triangles: their edges join mid-edge nodes
    e, em = edges_of(F), edges_of(mid)
    key = lambda a: a[:, 0].astype(np.int64) * (int(F.max()) + 1) + a[:, 1]
    return e[~np.isin(key(e), key(em))]


def draw_edge_lines(img: np.ndarray, camera, pos: np.ndarray, edges: np.ndarray, *, mask: np.ndarray | None = None,
                    color=EDGE_COLOR, width: float = 1.0, ss: int = 3) -> np.ndarray:
    """Draw ``edges`` of the nodes ``pos`` (world) in one plain ``color`` (RGB in [0, 1]) over ``img`` (mesh lines of the close-up)."""
    H, W = img.shape[:2]
    R, cpos, fx, fy, cx, cy = view_params(camera, W, H)
    c = (np.asarray(pos, float) - cpos) @ R.T
    uv = np.stack([fx * c[:, 0] / c[:, 2] + cx, fy * c[:, 1] / c[:, 2] + cy], axis=1) * ss
    rgb = tuple(int(round(255 * v)) for v in color)
    big = Image.fromarray(img).resize((W * ss, H * ss), Image.BILINEAR)
    d = ImageDraw.Draw(big)
    idx = np.arange(len(edges)) if mask is None else np.nonzero(mask)[0]
    for i in idx:
        a, b = edges[i]
        d.line([tuple(uv[a]), tuple(uv[b])], fill=rgb, width=max(1, int(round(width * ss))))
    return np.asarray(big.resize((W, H), Image.BOX))


def front_edge_mask(V: np.ndarray, faces: np.ndarray, edges: np.ndarray, cam_pos: np.ndarray) -> np.ndarray:
    """True for edges that belong to at least one triangle facing the camera (cheap hidden-line removal for closed
    surfaces; faces must have outward, consistent winding, otherwise pass ``None`` to ``draw_strain_lines``)."""
    F = np.asarray(faces, np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    front = np.einsum("ij,ij->i", n, cam_pos - V[F[:, 0]]) > 0
    k = F.shape[1]
    ff = F[front]
    e = np.concatenate([ff[:, [i, (i + 1) % k]] for i in range(k)])
    e.sort(axis=1)
    key = lambda a: a[:, 0].astype(np.int64) * (V.shape[0] + 1) + a[:, 1]
    return np.isin(key(np.asarray(edges)), key(e))


def visible_edge_mask(lab: np.ndarray, camera, pos: np.ndarray, edges: np.ndarray, labels, V: np.ndarray, faces: np.ndarray,
                      cam_pos: np.ndarray) -> np.ndarray:
    """Edges that face the camera (outward triangles) and whose midpoint pixel shows the surface (``lab`` is the label
    image of the render, ``labels`` the surface's label ids), so rigid fingers in front of the object hide its lines."""
    H, W = lab.shape[:2]
    R, cpos, fx, fy, cx, cy = view_params(camera, W, H)
    m = 0.5 * (pos[edges[:, 0]] + pos[edges[:, 1]])
    c = (m - cpos) @ R.T
    u = np.round(fx * c[:, 0] / c[:, 2] + cx).astype(int)
    v = np.round(fy * c[:, 1] / c[:, 2] + cy).astype(int)
    ok = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
    uu, vv = np.clip(u, 1, W - 2), np.clip(v, 1, H - 2)
    shown = np.zeros(len(edges), bool)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            shown |= np.isin(lab[vv + dv, uu + du], list(labels))
    return ok & shown & front_edge_mask(V, faces, edges, cam_pos)


def draw_strain_lines(img: np.ndarray, camera, pos: np.ndarray, edges: np.ndarray, strain: np.ndarray, strain_max: float,
                      *, mask: np.ndarray | None = None, width: int = 2, ss: int = 3) -> np.ndarray:
    """Draw ``edges`` of the deformed nodes ``pos`` (world, true scale) coloured by ``strain`` over ``img``."""
    H, W = img.shape[:2]
    R, cpos, fx, fy, cx, cy = view_params(camera, W, H)
    c = (np.asarray(pos, float) - cpos) @ R.T
    uv = np.stack([fx * c[:, 0] / c[:, 2] + cx, fy * c[:, 1] / c[:, 2] + cy], axis=1) * ss
    cols = (255 * strain_colors(strain, strain_max)).astype(int)
    big = Image.fromarray(img).resize((W * ss, H * ss), Image.BILINEAR)
    d = ImageDraw.Draw(big)
    idx = np.arange(len(edges)) if mask is None else np.nonzero(mask)[0]
    idx = idx[np.argsort(strain[idx])]   # most strained on top
    for i in idx:
        a, b = edges[i]
        d.line([tuple(uv[a]), tuple(uv[b])], fill=tuple(cols[i]), width=width * ss // 2 + 1)
    return np.asarray(big.resize((W, H), Image.BOX))


def colorbar(img: np.ndarray, strain_max: float, *, side: str = "right", slot: int = 0, label: str = "strain",
             ge: bool = False, unit: str = "edge strain") -> np.ndarray:
    """Vertical colour bar at the right (or left) edge: white at 0 to #FF0000 at ``strain_max``. ``slot`` > 0 places a
    further bar next to the first (one bar per body group); ``label`` is written above it; ``ge=True``: the top reads ">= value"
    (the red end is the 99th percentile of the run, larger values stay red)."""
    im = Image.fromarray(img)
    H, W = img.shape[:2]
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT, max(12, H // 50))
    bw = max(16, W // 60)
    box = bw + 8 * f.size
    x0 = (W - 12 - box - slot * (box + 8) + 10) if side == "right" else 14 + slot * (box + 8) + 10
    x1 = x0 + bw
    y0, y1 = int(0.26 * H), int(0.80 * H)
    d.rectangle([x0 - 10, y0 - int(3.4 * f.size), x0 - 10 + box, y1 + int(1.6 * f.size)], fill=(255, 255, 255, 225))
    s = np.linspace(1, 0, y1 - y0)
    col = (255 * strain_colors(s, 1.0)).astype(np.uint8)
    for k in range(y1 - y0):
        d.line([(x0, y0 + k), (x1, y0 + k)], fill=tuple(int(v) for v in col[k]))
    d.rectangle([x0, y0, x1, y1], outline=(60, 60, 60))
    d.text((x1 + 6, y1 - int(0.6 * f.size)), "0", font=f, fill=(20, 20, 20))
    d.text((x1 + 6, y0 - int(0.4 * f.size)), (">= " if ge else "") + f"{strain_max:.3g}", font=f, fill=(20, 20, 20))
    d.text((x0 - 4, y0 - int(3.2 * f.size)), label, font=f, fill=(20, 20, 20))
    d.text((x0 - 4, y0 - int(2.0 * f.size)), unit, font=f, fill=(20, 20, 20))
    return np.asarray(im)


def caption(img: np.ndarray, text: str, *, bottom: bool = True) -> np.ndarray:
    """Caption strip (wrapped to the image width, at most the lines that fit)."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT, max(15, im.height // 42))
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > im.width - 24 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    h = int(1.3 * f.size) * len(lines) + int(0.4 * f.size)
    y = im.height - h if bottom else 0
    d.rectangle([0, y, im.width, y + h], fill=(255, 255, 255, 215))
    for k, ln in enumerate(lines):
        d.text((12, y + int(0.2 * f.size) + k * int(1.3 * f.size)), ln, font=f, fill=(20, 20, 20))
    return np.asarray(im)


def run_max(rest: np.ndarray, poses, edges: np.ndarray) -> float:
    """Largest edge strain over all poses of a run (first pass), never zero."""
    m = 0.0
    for p in poses:
        m = max(m, float(edge_strain(rest, p, edges).max()))
    return max(m, 1e-12)


class StrainLines:
    """Element edges and faces of one deformable surface with their rest geometry: ``strain(V)`` is |l / l0 - 1| of every edge,
    ``face_values(V)`` the face strain (mean over the edges of a face) of every triangle. ``quarter`` (True or the number of
    blocks): faces come from ``fem_object.surface_triangles``; the lines skip the mid-edge subdivision edges and the face strain
    of its four sub-triangles is that of the quadratic face, from its three corner nodes; ``flip``: indices of blocks
    with mirrored winding."""

    def __init__(self, rest_vertices: np.ndarray, faces: np.ndarray, quarter=False, flip=()) -> None:
        self.flip = tuple(flip)    # blocks whose triangles were mirrored (columns 1 and 2 swapped)
        self.rest = np.asarray(rest_vertices, float)
        self.faces = np.asarray(faces, np.int64)
        self.quarter = int(quarter)
        self.edges = surface_edges(self.faces, self.quarter)

    def strain(self, V: np.ndarray) -> np.ndarray:
        return edge_strain(self.rest, np.asarray(V, float), self.edges)

    def face_values(self, V: np.ndarray) -> np.ndarray:
        V = np.asarray(V, float)
        F = self.faces
        if not self.quarter:
            return face_strain(self.rest, V, F)
        L = len(F) // self.quarter
        n = L // 4
        out = []
        for b in range(self.quarter):
            Fb = F[b * L:(b + 1) * L]
            if b in self.flip:
                corner = np.stack([Fb[:n, 0], Fb[n:2 * n, 2], Fb[2 * n:3 * n, 1]], axis=1)
            else:
                corner = np.stack([Fb[:n, 0], Fb[n:2 * n, 1], Fb[2 * n:3 * n, 2]], axis=1)
            out.append(np.tile(face_strain(self.rest, V, corner), 4))
        return np.concatenate(out)


def face_colored_surface(V: np.ndarray, F: np.ndarray, values: np.ndarray, red: float):
    """A flat-shaded ``SurfaceMesh`` whose triangle ``i`` has the colour of ``values[i]``: white at 0, #FF0000 at ``red`` and above."""
    from src.rendering.scene_renderer import SurfaceMesh

    F = np.asarray(F, np.int64)
    col = np.repeat(strain_colors(values, red), 3, axis=0)
    return SurfaceMesh(np.asarray(V, float)[F.reshape(-1)], np.arange(3 * len(F)).reshape(-1, 3), rgb=col, smooth=False)


def closeup_image(rend, frame, camera, size, bodies: dict, groups: list, red: list, strain_vertices: dict | None = None,
                  lines_alpha: float = 1.0, bar: bool = True) -> np.ndarray:
    """Render ``frame`` from ``camera`` with the surfaces ``bodies`` (``{index in frame.surfaces: StrainLines}``) coloured face by face
    (white 0, #FF0000 at ``red[g]`` and above) and their element edges drawn on top in ``EDGE_COLOR``; ``groups`` = [(label,
    [indices])] with one colour bar and one red end per group. Edges hidden by other parts of the scene are not drawn.
    ``strain_vertices`` ``{k: V}``: nodes to take the strain from when the drawn shape is exaggerated (true-scale nodes).
    ``lines_alpha``: opacity of the mesh lines (0: heat map only, the view of the main camera); ``bar=False``: no colour bar in the image
    (the status panel of ``video_detailed.mp4`` holds the scale)."""
    from dataclasses import replace

    from src.rendering.scene_renderer import LABEL_SURFACE0

    gi_of = {k: gi for gi, (_, idx) in enumerate(groups) for k in idx}
    surfs = []
    for k, sf in enumerate(frame.surfaces):
        if k in bodies:
            sl = bodies[k]
            Vt = sf.vertices if strain_vertices is None or k not in strain_vertices else strain_vertices[k]
            surfs.append(face_colored_surface(sf.vertices, sl.faces, sl.face_values(Vt), red[gi_of[k]]))
        else:
            surfs.append(sf)
    rend.set_frame(replace(frame, surfaces=surfs))
    out = rend.render(size[0], size[1], camera, labels=lines_alpha > 0.0)
    img, lab = out if lines_alpha > 0.0 else (out, None)
    if lines_alpha > 0.0:
        lined = img
        for k, sl in bodies.items():
            V = np.asarray(frame.surfaces[k].vertices, float)
            vis = visible_edge_mask(lab, camera, V, sl.edges, (LABEL_SURFACE0 + k,), V, sl.faces, camera.position)
            lined = draw_edge_lines(lined, camera, V, sl.edges, mask=vis, width=1.0)
        img = lined if lines_alpha >= 1.0 else np.round((1.0 - lines_alpha) * img + lines_alpha * lined).astype(np.uint8)
    if bar:
        for gi, (name, _) in enumerate(groups):
            img = colorbar(img, red[gi], slot=gi, label=name, ge=True, unit="face strain")
    return img


class CloseupSpec:
    """What the close-up of a material example (``examples/_material_common.py`` recording) shows.

    ``event(sim) -> bool``: true from the first deformation event on (a pad touches the object);
    ``end(sim) -> bool``: true when the close-up should stop (checked from the event on; ``max_s`` of simulated time at most);
    ``camera(sim, frame) -> FreeCamera``: the zoomed camera at the event;
    ``rest_frame(sim) -> PandaFrame``: the same scene undeformed (reference lengths of the edges);
    ``groups``: ``[(label, [indices in frame.surfaces])]``, one colour bar and one run maximum per group;
    ``hold``: video frames per control step in the close-up (the slow-motion factor is ``every * hold``);
    ``lead``: control steps shown before the event; ``quarter``: indices of surfaces built by ``surface_triangles``."""

    def __init__(self, event, end, camera, rest_frame, groups, *, hold: int = 2, lead: int = 10, max_s: float = 1.5,
                 what: str = "", quarter=()) -> None:
        self.event, self.end, self.camera, self.rest_frame = event, end, camera, rest_frame
        self.groups, self.hold, self.lead, self.max_s, self.what = groups, hold, lead, max_s, what
        self.quarter = set(quarter)   # surfaces made by fem_object.surface_triangles (see surface_edges)


def material_record(spec: CloseupSpec):
    """``record`` for ``_material_common.run_material`` (assign to ``_material_common.record``) with the deformation
    close-up: the run is stepped once and its frames kept (first pass, gives the run maximum edge strain of every group),
    then rendered: normal video, and in the close-up window every control step, ``spec.hold`` video frames each."""

    def record(path, sim, rend, *, camera, rows, size=(1920, 1080), every=3, t_max=60.0, callback=None, stills_dir=None,
               camera_fn=None):
        import time
        from pathlib import Path

        from PIL import Image

        import _material_common as mc
        from src.rendering.status_panel import StatusPanel
        from src.utils.video_io import RGBVideoWriter

        panel = StatusPanel(mc.PANEL_TITLE)
        rest = spec.rest_frame(sim)
        bodies = {k: StrainLines(rest.surfaces[k].vertices, rest.surfaces[k].triangles, quarter=k in spec.quarter) for _, idx in spec.groups for k in idx}
        snaps, i_ev, i_end = [], None, None
        stills = dict(getattr(sim, "still_times", {}) or {})
        while not sim.done and sim.t < t_max:
            fr = sim.build_frame()
            snaps.append(dict(t=sim.t, phase=sim.phase, frame=fr, rows=rows(sim, fr), cam=camera if camera_fn is None else camera_fn(sim, fr)))
            if i_ev is None and spec.event(sim):
                i_ev = len(snaps) - 1
                snaps[-1]["close_cam"] = spec.camera(sim, fr)
            if i_ev is not None and i_end is None and (spec.end(sim) or sim.t - snaps[i_ev]["t"] >= spec.max_s):
                i_end = len(snaps) - 1
            sim.step()
            if callback is not None:
                callback(sim)
        fr = sim.build_frame()
        last = dict(frame=fr, rows=rows(sim, fr), cam=camera if camera_fn is None else camera_fn(sim, fr))
        smax = []                                      # red end of each group: 99th percentile of all face strains of the run
        for gi, (_, idx) in enumerate(spec.groups):
            smax.append(max(1e-12, red_end([bodies[k].face_values(s["frame"].surfaces[k].vertices) for s in snaps for k in idx])))
        a = b = None
        if i_ev is not None:
            a, b = max(i_ev - spec.lead, 0), (i_end if i_end is not None else len(snaps) - 1)
        slow = every * spec.hold
        cam_c = snaps[i_ev]["close_cam"] if i_ev is not None else None
        zoom = (snaps[i_ev]["cam"].distance / cam_c.distance) if i_ev is not None else 1.0
        video = RGBVideoWriter(path, fps=1.0 / (every * sim.dt))
        last_phase, t_render, n_close, close_stills = None, 0.0, 0, {}
        if a is not None:
            close_stills = {f"closeup_{j}": snaps[a + int(f * (b - a))]["t"] for j, f in enumerate((0.0, 0.25, 0.5, 0.75, 1.0))}
        for i, s in enumerate(snaps):
            if a is not None and a <= i <= b:
                t0 = time.perf_counter()
                img = closeup_image(rend, s["frame"], cam_c, size, bodies, spec.groups, smax)
                img = panel.draw(img, s["rows"])
                lab = "; ".join(f"{n} >= {m:.3g}" for (n, _), m in zip(spec.groups, smax))
                img = caption(img, f"CLOSE-UP, {spec.what}: slow motion x{slow:g}, zoom x{zoom:.1f}, true scale; faces coloured by face strain "
                                   f"(mean |l/l0 - 1| of its edges; white 0, red at the run's 99th percentile: {lab}), mesh lines dark")
                t_render += time.perf_counter() - t0
                for _ in range(spec.hold):
                    video.write(img)
                n_close += 1
                for k, ts in list(close_stills.items()):
                    if s["t"] >= ts and stills_dir is not None:
                        Image.fromarray(img).save(Path(stills_dir) / f"still_{k}.png")
                        close_stills.pop(k)
                last_phase = s["phase"]
                continue
            if i % every == 0 or s["phase"] != last_phase:
                t0 = time.perf_counter()
                rend.set_frame(s["frame"])
                img = panel.draw(rend.render(*size, s["cam"]), s["rows"])
                t_render += time.perf_counter() - t0
                if i % every == 0:
                    video.write(img)
                if stills_dir is not None and s["phase"] != last_phase:
                    Image.fromarray(img).save(Path(stills_dir) / f"stage_{s['phase'].replace(' ', '_')}.png")
                last_phase = s["phase"]
        rend.set_frame(last["frame"])
        img = panel.draw(rend.render(*size, last["cam"]), last["rows"])
        for _ in range(int(round(0.5 / (every * sim.dt)))):
            video.write(img)
        if stills_dir is not None:
            Image.fromarray(img).save(Path(stills_dir) / "stage_end.png")
        out = video.close()
        info = {"path": str(out), "frames": video.n_frames, "render_s": t_render}
        if a is not None:
            info["closeup"] = {"t_event_s": snaps[i_ev]["t"], "t_start_s": snaps[a]["t"], "t_end_s": snaps[b]["t"], "slowdown": slow,
                               "zoom": zoom, "red_end_face_strain_p99": dict(zip([n for n, _ in spec.groups], smax)), "control_steps": n_close}
            print(f"  close-up: {info['closeup']}", flush=True)
        return info

    return record


def finger_face_values(rest_nodes: np.ndarray, faces: np.ndarray, nodes: np.ndarray, k: float) -> np.ndarray:
    """Face strain of the true deformation of a finger drawn with its deformation exaggerated by ``k``: the face strain of the drawn
    shape divided by ``k`` (the strain is linear in the displacement to first order)."""
    return face_strain(rest_nodes, np.asarray(nodes, float), faces) / max(float(k), 1e-12)


def finger_closeup_image(rend, fr, camera, size, faces: np.ndarray, rest_nodes: np.ndarray, k: float, red: float,
                         lines_alpha: float = 1.0, bar: bool = True) -> np.ndarray:
    """Close-up of the two FEM fingers of a Panda grasp frame ``fr`` (``PandaFrame.nodes_left / nodes_right``, drawn with the
    deformation exaggerated by ``k``): faces coloured by face strain (white 0, #FF0000 at ``red`` and above), surface edges dark on top.
    The renderer's own finger mesh is collapsed to a point and the two fingers are drawn as coloured surfaces instead.
    ``lines_alpha`` / ``bar`` as in :func:`closeup_image` (heat map only, no text: the view of the main camera and of ``video_clean.mp4``)."""
    from dataclasses import replace

    from src.rendering.scene_renderer import LABEL_SURFACE0

    F = np.asarray(faces, np.int64)
    sides = ((np.asarray(fr.nodes_left, float), F), (np.asarray(fr.nodes_right, float), F[:, [0, 2, 1]]))
    surfs = [face_colored_surface(V, Fw, finger_face_values(rest_nodes, Fw, V, k), red) for V, Fw in sides]
    hide = [np.tile(V.mean(axis=0), (len(V), 1)) for V, _ in sides]
    rend.set_frame(replace(fr, nodes_left=hide[0], nodes_right=hide[1], surfaces=list(fr.surfaces) + surfs, arrows=[]))
    out = rend.render(size[0], size[1], camera, fem="plain", arrows=False, labels=lines_alpha > 0.0)
    img, lab = out if lines_alpha > 0.0 else (out, None)
    if lines_alpha > 0.0:
        edges = edges_of(F)
        lined = img
        for j, (V, Fw) in enumerate(sides):
            vis = visible_edge_mask(lab, camera, V, edges, (LABEL_SURFACE0 + len(fr.surfaces) + j,), V, Fw, camera.position)
            lined = draw_edge_lines(lined, camera, V, edges, mask=vis, width=0.7)
        img = lined if lines_alpha >= 1.0 else np.round((1.0 - lines_alpha) * img + lines_alpha * lined).astype(np.uint8)
    return colorbar(img, red, label="fingers", ge=True, unit="face strain") if bar else img


class PairWriter:
    """Writes the same frames to ``<prefix>_clean.mp4`` and ``<prefix>_detailed.mp4`` (``clean``: the frame as rendered, no text at all;
    ``detailed``: the same frame with the status panel drawn by ``panel(frame) -> frame``), so both videos come from one pass over the states."""

    def __init__(self, prefix, fps: float) -> None:
        from src.utils.video_io import RGBVideoWriter

        self.clean = RGBVideoWriter(str(prefix) + "_clean.mp4", fps=fps)
        self.detailed = RGBVideoWriter(str(prefix) + "_detailed.mp4", fps=fps)

    def write(self, img: np.ndarray, panel) -> None:
        self.clean.write(img)
        self.detailed.write(panel(img))

    def close(self) -> None:
        self.clean.close()
        self.detailed.close()
