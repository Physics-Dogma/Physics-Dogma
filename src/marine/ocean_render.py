"""Drawing of the WAM-V at sea (display only; the physics is not touched).

* The vessel: the VRX meshes (WAM-V-Base.dae with its albedo texture WAM-V_Albedo.png; the two engines and propellers,
  engine.dae / propeller.dae with WamV.png), posed by the saved rigid-body pose (base_link -> body frame at the CoG). Each
  propeller is its own part, turned about its shaft (the VRX propeller joint's x axis) by the simulated shaft angle. At the
  WAM-V's shaft speeds (up to about 210 rpm) the blades turn less than 21 deg during a 1/60 s exposure and pass at most
  10.5 times a second (below the 15 Hz Nyquist rate of 30 fps): drawn sharp at their angle, as a camera shows them.
* The sea: the incident irregular sea of the simulation, the same linear superposition of its components
  eta(x, y, t) = sum a_i cos(k_i (x cos chi_i + y sin chi_i) - omega_i t + phi_i), evaluated per vertex on the GPU (vertex shader)
  over a polar grid centred under the camera (fine near the camera, coarse far away); a component is faded out where the grid
  is too coarse to carry it (shorter than about 6 grid spacings: no aliasing). No radiated or diffracted waves, no wake (the
  reduced model computes none on the water surface).
* Shading of the water (fragment shader): Fresnel reflection (Schlick, n = 1.333) of the sky gradient, the colour of the light
  scattered back by deep sea water, the sun glitter as a Beckmann distribution of the unresolved slopes with the Cox & Munk
  (1954, J. Opt. Soc. Am. 44, 838) slope variance s^2 = 0.003 + 5.12e-3 U10 (minus the variance the drawn components carry),
  the boat's shadow, and aerial perspective towards the horizon (the sky colour of the view direction, so the water meets the
  sky without a seam at the far plane).
"""

from __future__ import annotations

import math
import weakref

import numpy as np

from ..rendering import meshes as M
from ..rendering.scene_params import (P_AMB, P_CAM, P_CX, P_CY, P_FILLC, P_FILLD, P_FX, P_FY, P_HEADC, P_HEADS, P_KEYC, P_KEYD,
                                      P_KEYS, P_L, P_LO, P_NEAR, P_R, P_SBIAS, P_SIZE, P_SKYB, P_SKYT, P_SOFF, P_SON, P_SPCF, P_T,
                                      Material)
from ..rendering.scene_renderer import make_rasterizer, view_params
from .wamv import ASSETS, ENGINE_POS, PROP_OFFSET

NMAX = 160

_VS_OCEAN = """
#version 410 core
in vec2 in_xy;            // grid vertex relative to the grid centre [m]
uniform vec2 u_c;         // grid centre (world x, y)
uniform float u_time;
uniform int u_n;
uniform vec4 u_w[%(N)d];  // (k cos chi, k sin chi, omega, phase)
uniform float u_a[%(N)d];
uniform float u_k[%(N)d];
uniform float u_dang;     // angular spacing of the grid [rad]
uniform float u_dr0;
%(PROJECT)s
out vec3 v_wpos;
out vec3 v_wnrm;
out float v_res;          // slope variance of the faded-out components (they still roughen the surface)
void main() {
    vec2 p = u_c + in_xy;
    float r = length(in_xy);
    float h = max(max(u_dang * r, u_dr0), 1e-3);     // local grid spacing [m]
    float eta = 0.0, gx = 0.0, gy = 0.0, res = 0.0;
    for (int i = 0; i < u_n; ++i) {
        float k = u_k[i];
        float w = clamp(1.5 - k * h / 1.0472, 0.0, 1.0);   // full below lambda = 12 h, gone at lambda = 4 h
        float ph = u_w[i].x * p.x + u_w[i].y * p.y - u_w[i].z * u_time + u_w[i].w;
        float a = u_a[i];
        eta += w * a * cos(ph);
        float s = -w * a * sin(ph);
        gx += s * u_w[i].x;
        gy += s * u_w[i].y;
        res += (1.0 - w) * 0.5 * a * a * k * k;
    }
    v_wpos = vec3(p, eta);
    v_wnrm = vec3(-gx, -gy, 1.0);
    v_res = res;
    gl_Position = project(v_wpos);
}
"""

_FS_OCEAN = """
#version 410 core
in vec3 v_wpos;
in vec3 v_wnrm;
in float v_res;
uniform uint u_label;
uniform vec3 u_skyt;
uniform vec3 u_skyb;
uniform vec3 u_deep;       // colour scattered back by deep sea water (times the light)
uniform float u_s2;        // Cox & Munk slope variance of the unresolved roughness
uniform float u_fog0;
uniform float u_fog1;
uniform vec3 u_sun;        // sun radiance for the glitter
%(LIGHTING)s
layout(location = 0) out vec4 o_col;
layout(location = 1) out uint o_lab;
vec3 sky(vec3 d) { return mix(u_skyb, u_skyt, clamp(0.5 + 0.9 * d.z, 0.0, 1.0)); }
void main() {
    vec3 p = v_wpos;
    vec3 n = normalize(v_wnrm);
    vec3 vdir = u_cam - p;
    float dist = length(vdir);
    vdir /= max(dist, 1e-9);
    if (dot(n, vdir) < 0.0) n = normalize(n + 2.0 * max(-dot(n, vdir), 0.0) * vdir);
    float cosi = clamp(dot(n, vdir), 0.0, 1.0);
    float F = 0.02 + 0.98 * pow(1.0 - cosi, 5.0);
    vec3 r = reflect(-vdir, n);
    r.z = abs(r.z);
    float ndl = dot(n, u_keyd);
    float lit = 1.0;
    vec3 sl = u_L * p - u_Lo;     // only inside the shadow map's box (outside it nothing casts a shadow on the water)
    bool inbox = sl.x > 2.0 && sl.y > 2.0 && sl.x < u_sres - 2.0 && sl.y < u_sres - 2.0 && sl.z > u_szr.x + 0.1 && sl.z < u_szr.y - 0.1;
    if (u_son != 0 && ndl > 0.0 && inbox) lit = shadow_lit(p, n);
    vec3 body = u_deep * (u_amb + u_keyc * max(ndl, 0.0) * (0.4 + 0.6 * lit));
    vec3 c = mix(body, sky(r), F);
    // sun glitter: Beckmann facets with the unresolved slope variance
    float s2 = max(u_s2 + v_res, 1e-4);
    vec3 hv = normalize(u_keyd + vdir);
    float ch = max(dot(n, hv), 1e-3);
    float t2 = (1.0 - ch * ch) / (ch * ch);
    float D = exp(-t2 / s2) / (3.14159265 * s2 * ch * ch * ch * ch);
    float Fs = 0.02 + 0.98 * pow(1.0 - clamp(dot(hv, vdir), 0.0, 1.0), 5.0);
    float g = (ndl > 0.0) ? Fs * D / (4.0 * max(cosi, 0.05)) : 0.0;
    c += u_sun * g * lit * max(ndl, 0.0) / max(ndl, 1e-3) * 0.25;
    // aerial perspective: towards the sky colour of the view direction, complete at the far plane
    float f = clamp((dist - u_fog0) / (u_fog1 - u_fog0), 0.0, 1.0);
    c = mix(c, sky(-vdir), f * f * (3.0 - 2.0 * f));
    o_col = vec4(clamp(c, 0.0, 1.0), 1.0);
    o_lab = u_label;
}
"""


class OceanSurface:
    """Opaque custom drawable of the OpenGL backend (the interface of src/rendering/gl_particles._GLDrawable)."""

    custom_gl = True
    translucent = False

    def __init__(self, raster, components, *, r_max: float = 98.0, n_ang: int = 720, U10: float = 8.0, label: int = 1):
        from ..rendering.gl_particles import _Buffers

        self._raster = weakref.ref(raster)
        raster._meshes.add(self)
        self.material = Material(specular=1.0, shininess=200.0, label=label)
        self._Buffers = _Buffers
        self._gpus = {}
        comps = np.asarray(components, float).reshape(-1, 5)[:NMAX]
        a, om, k, chi, ph = comps.T
        self.n = len(a)
        self.w = np.zeros((NMAX, 4), np.float32)
        self.w[: self.n] = np.stack([k * np.cos(chi), k * np.sin(chi), om, ph], 1)
        self.a = np.zeros(NMAX, np.float32)
        self.a[: self.n] = a
        self.k = np.zeros(NMAX, np.float32)
        self.k[: self.n] = k
        # Cox & Munk (1954) clean-surface slope variance at the wind speed, minus what the drawn components carry
        s2_total = 0.003 + 5.12e-3 * U10
        self.s2 = float(max(s2_total - float(np.sum(0.5 * a * a * k * k)), 2e-3))
        # polar grid: rings with a spacing that grows with the radius (about square cells), out to the far plane
        self.dang = 2 * math.pi / n_ang
        rs = [0.0, 0.05]
        while rs[-1] < r_max:
            rs.append(rs[-1] + max(0.05, 1.2 * self.dang * rs[-1]))
        rs = np.array(rs)
        th = np.arange(n_ang) * self.dang
        R_, T_ = np.meshgrid(rs, th, indexing="ij")
        self.xy = np.stack([R_ * np.cos(T_), R_ * np.sin(T_)], -1).reshape(-1, 2).astype(np.float32)
        nr = len(rs)
        F = []
        for i in range(nr - 1):
            for j in range(n_ang):
                a0 = i * n_ang + j
                a1 = i * n_ang + (j + 1) % n_ang
                b0, b1 = a0 + n_ang, a1 + n_ang
                F += [[a0, b0, b1], [a0, b1, a1]]
        self.F = np.array(F, np.uint32)
        self.nf = len(self.F)
        self.centre = np.zeros(2)
        self.time = 0.0
        self.deep = (0.020, 0.100, 0.135)
        self.sun = (6.0, 5.6, 5.0)
        self.fog = (35.0, 97.0)
        self.dr0 = 0.05

    def set(self, centre, t):
        self.centre = np.asarray(centre, float)[:2]
        self.time = float(t)

    def _prog(self, raster):
        from ..rendering.gl_particles import _LIGHTING, _PROJECT

        res = raster.res
        p = res.__dict__.get("_ocean_prog")
        if p is None:
            src = lambda s: (s % dict(LIGHTING=_LIGHTING, PROJECT=_PROJECT, N=NMAX)).strip()  # noqa: E731
            p = res._ocean_prog = raster.ctx.program(vertex_shader=src(_VS_OCEAN), fragment_shader=src(_FS_OCEAN))
        return p

    def draw_gl(self, raster, samples: int, fbo=None) -> None:
        import moderngl

        from ..rendering.gl_particles import apply_uniforms

        prog = self._prog(raster)
        apply_uniforms(prog, raster.view_uniforms)
        prog["u_c"] = tuple(float(x) for x in self.centre)
        prog["u_time"] = self.time
        prog["u_n"] = int(self.n)
        prog["u_w"].write(self.w.tobytes())
        prog["u_a"].write(self.a.tobytes())
        prog["u_k"].write(self.k.tobytes())
        prog["u_dang"] = float(self.dang)
        prog["u_dr0"] = float(self.dr0)
        prog["u_label"] = int(self.material.label)
        prog["u_deep"] = tuple(self.deep)
        prog["u_s2"] = self.s2
        prog["u_sun"] = tuple(self.sun)
        prog["u_fog0"], prog["u_fog1"] = float(self.fog[0]), float(self.fog[1])
        ctx = raster.ctx
        g = self._gpus.get(id(ctx))
        if g is None:
            vb = ctx.buffer(self.xy.tobytes())
            ib = ctx.buffer(self.F.tobytes())
            vao = ctx.vertex_array(prog, [(vb, "2f", "in_xy")], index_buffer=ib, index_element_size=4, skip_errors=True)
            g = self._gpus[id(ctx)] = (vb, ib, vao)
        if fbo is not None:
            fbo.use()
        ctx.disable(moderngl.CULL_FACE)
        g[2].render(moderngl.TRIANGLES, vertices=3 * self.nf)

    def draw_gl_shadow(self, raster, P) -> None:   # the water casts no shadow
        return


# ------------------------------------------------------------------------------------------------ the vessel
def _load_textured(path, tex_path, scale_to_m=True, max_tex=2048):
    """A VRX Collada mesh as a TriMesh (metres, the mesh's own frame) with its texture image (float RGB, <= max_tex)."""
    import trimesh
    from PIL import Image

    m = trimesh.load(str(path), force="scene").to_geometry()
    if scale_to_m and m.bounds[1][0] > 50:
        m.apply_scale(0.01)
    uv = getattr(m.visual, "uv", None)
    tm = M.TriMesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), np.asarray(m.vertex_normals, float),
                   None if uv is None else np.asarray(uv, float), np.ones((len(m.vertices), 3)))
    img = Image.open(str(tex_path)).convert("RGB")
    if max(img.size) > max_tex:
        img = img.resize((max_tex, max_tex), Image.LANCZOS)
    return tm, np.asarray(img, np.float32) / 255.0


class WamvScene:
    """The WAM-V on the open sea: textured VRX meshes posed in the body frame, the ocean drawable, sky and lights."""

    def __init__(self, components, LCG: float, KG: float, *, U10: float = 8.0, shadow_res: int = 4096):
        self.r = make_rasterizer("gl", shadow_res=shadow_res)
        off = np.array([LCG, 0.0, KG])
        hull, tex = _load_textured(ASSETS / "WAM-V-Base" / "mesh" / "WAM-V-Base.dae", ASSETS / "WAM-V-Base" / "mesh" / "WAM-V_Albedo.png")
        hull.vertices = hull.vertices - off
        self.hull = self.r.mesh(hull, material=Material(specular=0.25, shininess=24.0, label=2), texture=tex)
        eng, etex = _load_textured(ASSETS / "engine" / "mesh" / "engine.dae", ASSETS / "WAM-V-Base" / "mesh" / "WamV.png")
        prop, ptex = _load_textured(ASSETS / "propeller" / "mesh" / "propeller.dae", ASSETS / "WAM-V-Base" / "mesh" / "WamV.png")
        parts = []
        self.props, self.prop_hub = [], []
        for side in (1.0, -1.0):                       # port, starboard
            pe = ENGINE_POS * np.array([1.0, side, 1.0]) - off
            parts.append(eng.transformed(np.eye(3), pe))
            self.props.append(self.r.mesh(prop, material=Material(specular=0.5, shininess=48.0, label=2), texture=ptex))
            self.prop_hub.append(pe + PROP_OFFSET)     # the propeller joint (shaft axis: body x through it)
        self.engines = self.r.mesh(M.merge(parts), material=Material(specular=0.35, shininess=32.0, label=2), texture=etex)
        self.prop_hand = 1.0                           # VRX propeller: right-handed about +x at forward thrust (wamv_propeller.py)
        self.ocean = OceanSurface(self.r, components, U10=U10)
        self.light = dict(key_dir=(-0.55, 0.40, -0.73), key=0.95, key_spec=0.6, fill_dir=(0.4, -0.5, -0.75), fill=0.18, head=0.08,
                          head_spec=0.03, ambient=0.30, sky_top=(0.36, 0.56, 0.84), sky_bottom=(0.80, 0.86, 0.91))
        self.x = np.zeros(3)

    def set_state(self, x, R, t, cam_pos, prop_angle=None):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = x
        for m in (self.hull, self.engines):
            m.set_transforms(T[None])
        ang = (0.0, 0.0) if prop_angle is None else prop_angle
        for m, hub, a in zip(self.props, self.prop_hub, ang):
            c, s_ = math.cos(self.prop_hand * a), math.sin(self.prop_hand * a)
            Tp = np.eye(4)
            Tp[:3, :3] = R @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])
            Tp[:3, 3] = x + R @ hub
            m.set_transforms(Tp[None])
        self.x = np.asarray(x, float)
        self.ocean.set(cam_pos, t)

    def _params(self, cam, W, H, shadows):
        R, pos, fx, fy, cx, cy = view_params(cam, W, H)
        P = np.zeros(P_SIZE)
        P[P_R:P_R + 9] = R.reshape(-1)
        P[P_T:P_T + 3] = -R @ pos
        P[[P_FX, P_FY, P_CX, P_CY]] = fx, fy, cx, cy
        P[P_NEAR] = 0.1
        P[P_CAM:P_CAM + 3] = pos
        li = self.light
        kd = -np.asarray(li["key_dir"], float)
        P[P_KEYD:P_KEYD + 3] = kd / np.linalg.norm(kd)
        P[P_KEYC:P_KEYC + 3] = li["key"]
        fd = -np.asarray(li["fill_dir"], float)
        P[P_FILLD:P_FILLD + 3] = fd / np.linalg.norm(fd)
        P[P_FILLC:P_FILLC + 3] = li["fill"]
        P[P_HEADC:P_HEADC + 3] = li["head"]
        P[P_AMB:P_AMB + 3] = li["ambient"]
        P[P_KEYS] = li["key_spec"]
        P[P_HEADS] = li["head_spec"]
        P[P_SKYT:P_SKYT + 3] = li["sky_top"]
        P[P_SKYB:P_SKYB + 3] = li["sky_bottom"]
        # shadow frame: orthographic along the key light over a 12 m box around the boat
        lz = -P[P_KEYD:P_KEYD + 3]
        lx = np.cross(lz, [0.0, 0.0, 1.0])
        lx /= np.linalg.norm(lx)
        ly = np.cross(lz, lx)
        ext = 12.0
        S = self.r.shadow_res
        scale = (S - 2) / ext
        c = self.x
        Lm = np.stack([scale * lx, scale * ly, lz])
        q = np.array([lx @ c, ly @ c, lz @ c])
        Lo = np.array([scale * (q[0] - 0.5 * ext) - 1.0, scale * (q[1] - 0.5 * ext) - 1.0, q[2] - 4.0])
        P[P_L:P_L + 9] = Lm.reshape(-1)
        P[P_LO:P_LO + 3] = Lo
        texel = 1.0 / scale
        P[P_SON] = 1.0 if shadows else 0.0
        P[P_SBIAS] = 1.5 * texel + 2e-3
        P[P_SOFF] = 1.5 * texel
        P[P_SPCF] = 1.5
        return P

    def render(self, W, H, cam, shadows=True):
        P = self._params(cam, W, H, shadows)
        boat = [self.hull, self.engines, *self.props]
        if shadows:
            self.r.draw_shadow(boat, P)
        ss = self.r.samples_for(None)
        img, _ = self.r.draw([self.ocean] + boat, P, W, H, ss, shadows=shadows, to_numpy=True, labels=False)
        return img
