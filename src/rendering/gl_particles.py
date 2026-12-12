"""OpenGL drawables of the granular and liquid materials (:mod:`.gl_backend`): particle spheres and
the free-surface water mesh.

* :class:`GLParticles` (a :class:`~src.rendering.particles.ParticleSet`): one instanced draw of
  camera-facing quads, four vertices per particle made in the vertex shader. Each quad lies in the
  plane through the particle centre perpendicular to the view ray, sized to the sphere's exact
  silhouette cone; the fragment shader ray-casts the sphere (in coordinates relative to the centre,
  so sub-millimetre grains keep their precision), discards the corners, writes the hit depth and
  shades the hit point with the scene's lights and shadow map. Shadow pass: light-facing discs with
  the depth of the sphere's front cap. A frame uploads the centres (12 bytes per particle) and, if
  they are per particle, radii, colours or colour-map scalars.
* :class:`GLFluid` (a :class:`~src.rendering.iso_surface.FluidSurface`): the extracted surface mesh
  (varying vertex count, buffers re-sized as needed). Opaque: drawn with the opaque geometry, casts
  shadows. Translucent: drawn after the opaque scene and the sky, first depth only (so only the
  nearest water layer is kept), then blended (premultiplied alpha) with a Schlick Fresnel term
  raising the opacity and mixing in the sky colour at grazing angles, plus the key and head light
  highlights; no shadow. Clear-water look (``set_look("water")``): drawn after the sky over a copy
  of the scene behind it (:attr:`GLRasterizer.background <.gl_backend.GLRasterizer.background>`),
  nearest layer only, without blending: the background is sampled where the refracted view ray
  (index 1.333) would see it, attenuated by Beer-Lambert absorption over the path through the
  liquid (ray-marched in a 3-D texture of the fill fraction along the refracted ray, so thin parts
  are paler), plus some light scattered back by the water, the Schlick-Fresnel reflection of the sky
  and the specular highlights.

Lighting is the same Blinn-Phong model as the scene's mesh shader (same uniforms, same 5 x 5 PCF
shadow lookup), so the materials sit in the scene consistently.
"""

from __future__ import annotations

import weakref

import numpy as np

from .particles import ParticleSet, colormap_lut
from .scene_params import Material

LUT_UNIT = 5  # texture unit of the particle colour map (units 0 to 3 are used by the mesh passes)
BG_UNIT = 6   # the scene behind the water (GLRasterizer.background)
VOL_UNIT = 7  # fill fraction of the water (absorption path)
WATER_SCATTER = (0.10, 0.30, 0.36)  # light scattered back by deep water, per unit of the lighting

_LIGHTING = """
uniform vec3 u_cam;
uniform vec3 u_keyd;
uniform vec3 u_keyc;
uniform vec3 u_filld;
uniform vec3 u_fillc;
uniform vec3 u_headc;
uniform vec3 u_amb;
uniform float u_keys;
uniform float u_heads;
uniform sampler2D u_smap;
uniform int u_son;
uniform mat3 u_L;
uniform vec3 u_Lo;
uniform float u_sres;
uniform vec2 u_szr;
uniform float u_sbias;
uniform float u_soff;
uniform float u_spcf;

float shadow_lit(vec3 p, vec3 n) {
    vec3 s = u_L * (p + u_soff * n) - u_Lo;
    int S = int(u_sres);
    float acc = 0.0;
    for (int j = 0; j < 5; ++j) {
        for (int i = 0; i < 5; ++i) {
            ivec2 q = ivec2(floor(s.xy + u_spcf * (vec2(i, j) - 2.0) * 0.5));
            float v = 1.0;
            if (q.x >= 0 && q.y >= 0 && q.x < S && q.y < S) {
                float d = u_szr.x + texelFetch(u_smap, q, 0).r * (u_szr.y - u_szr.x);
                if (s.z - u_sbias > d) v = 0.0;
            }
            acc += v;
        }
    }
    return acc / 25.0;
}

// diffuse factor and specular term at p with unit normal n (turned toward the viewer)
void lighting(vec3 p, inout vec3 n, float spec, float shin, out vec3 diff, out float sp) {
    vec3 vdir = u_cam - p;
    vdir = vdir / max(length(vdir), 1e-20);
    if (dot(n, vdir) < 0.0) n = -n;
    float ndl = dot(n, u_keyd);
    float lit = 0.0;
    if (ndl > 0.0) lit = (u_son != 0) ? shadow_lit(p, n) : 1.0;
    diff = u_amb + u_headc * max(dot(n, vdir), 0.0) + u_keyc * max(ndl, 0.0) * lit
         + u_fillc * max(dot(n, u_filld), 0.0);
    vec3 h = normalize(u_keyd + vdir);
    sp = (ndl > 0.0) ? u_keys * spec * pow(max(dot(n, h), 0.0), shin) * lit : 0.0;
    sp += u_heads * spec * pow(max(dot(n, vdir), 0.0), shin);
}
"""

_PROJECT = """
uniform mat3 u_R;
uniform vec3 u_t;
uniform vec4 u_K;
uniform vec2 u_size;
uniform vec2 u_depth;
vec4 project(vec3 wp) {
    vec3 c = u_R * wp + u_t;
    return vec4((2.0 * u_K.x / u_size.x) * c.x + (2.0 * u_K.z / u_size.x - 1.0) * c.z,
                (2.0 * u_K.y / u_size.y) * c.y + (2.0 * u_K.w / u_size.y - 1.0) * c.z,
                (u_depth.x + u_depth.y / c.z) * c.z,
                c.z);
}
"""

_VS_PART = """
#version 410 core
in vec3 in_ctr;
in float in_rad;
in vec3 in_col;
in float in_scal;
%(PROJECT)s
uniform vec3 u_cam;
uniform float u_rad;       // > 0: the radius of every particle (no radius attribute)
uniform float u_minpx;     // drawn radius at least this many pixels
uniform int u_cmode;       // colour: 0 u_rgb, 1 in_col, 2 in_scal through u_lut
uniform vec3 u_rgb;
uniform float u_jit;
uniform sampler2D u_lut;
uniform float u_lutn;
out vec3 v_loc;            // quad point relative to the sphere centre [m]
out vec3 v_rel;            // quad point relative to the camera [m]
flat out vec3 v_ctr;
flat out float v_r;
flat out vec3 v_col;

float hash01(uint x) {
    x ^= x >> 16u; x *= 0x7FEB352Du; x ^= x >> 15u; x *= 0x846CA68Bu; x ^= x >> 16u;
    return float(x >> 8u) / 16777216.0;
}

void main() {
    float r = (u_rad > 0.0) ? u_rad : in_rad;
    vec3 rel = in_ctr - u_cam;
    float D = length(rel);
    vec3 fwd = vec3(u_R[0][2], u_R[1][2], u_R[2][2]);
    vec3 down = vec3(u_R[0][1], u_R[1][1], u_R[2][1]);
    float zc = dot(fwd, rel);
    r = max(r, u_minpx * max(zc, 0.0) / u_K.y);
    vec3 dir = rel / max(D, 1e-20);
    vec3 ax = cross(dir, down);
    if (dot(ax, ax) < 1e-8) ax = vec3(u_R[0][0], u_R[1][0], u_R[2][0]);
    ax = normalize(ax);
    vec3 ay = cross(dir, ax);
    float s = (D > 1.001 * r) ? 1.002 * r * D / sqrt(D * D - r * r) : 0.0;   // silhouette cone at the centre
    vec2 q = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
    vec3 loc = s * (q.x * ax + q.y * ay);
    v_loc = loc;
    v_rel = rel + loc;
    v_ctr = in_ctr;
    v_r = r;
    vec3 a = u_rgb;
    if (u_cmode == 1) a = in_col;
    else if (u_cmode == 2)
        a = texture(u_lut, vec2((clamp(in_scal, 0.0, 1.0) * (u_lutn - 1.0) + 0.5) / u_lutn, 0.5)).rgb;
    if (u_jit != 0.0) a = clamp(a * (1.0 + u_jit * (2.0 * hash01(uint(gl_InstanceID)) - 1.0)), 0.0, 1.0);
    v_col = a;
    gl_Position = project(in_ctr + loc);
}
"""

_FS_PART = """
#version 410 core
in vec3 v_loc;
in vec3 v_rel;
flat in vec3 v_ctr;
flat in float v_r;
flat in vec3 v_col;
uniform mat3 u_R;
uniform vec2 u_depth;
uniform float u_spec;
uniform float u_shin;
uniform uint u_label;
%(LIGHTING)s
layout(location = 0) out vec4 o_col;
layout(location = 1) out uint o_lab;
void main() {
    vec3 d = normalize(v_rel);
    float b = dot(v_loc, d);
    float h = b * b - (dot(v_loc, v_loc) - v_r * v_r);
    if (h < 0.0) discard;
    float t = -b - sqrt(h);
    vec3 lp = v_loc + t * d;                  // hit point relative to the centre
    vec3 fwd = vec3(u_R[0][2], u_R[1][2], u_R[2][2]);
    float zc = dot(fwd, v_rel + t * d);       // camera depth of the hit
    if (zc < -u_depth.y / (u_depth.x + 1.0)) discard;   // in front of the near plane
    gl_FragDepth = 0.5 * (u_depth.x + u_depth.y / zc) + 0.5;
    vec3 n = lp / v_r;
    vec3 p = v_ctr + lp;
    vec3 diff;
    float sp;
    lighting(p, n, u_spec, u_shin, diff, sp);
    o_col = vec4(clamp(v_col * diff + sp, 0.0, 1.0), 1.0);
    o_lab = u_label;
}
"""

_VS_PART_SHADOW = """
#version 410 core
in vec3 in_ctr;
in float in_rad;
uniform float u_rad;
uniform mat3 u_L;
uniform vec3 u_Lo;
uniform float u_sres;
uniform vec2 u_szr;
uniform float u_lscale;    // texels per metre of the shadow map
out vec2 v_q;              // offset from the centre [texels]
flat out float v_rt;       // radius [texels]
flat out float v_z;        // light depth of the centre [m]
flat out float v_r;
void main() {
    float r = (u_rad > 0.0) ? u_rad : in_rad;
    vec3 s = u_L * in_ctr - u_Lo;
    float rt = r * u_lscale;
    vec2 q = (vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0) * max(rt, 0.75);
    v_q = q;
    v_rt = rt;
    v_z = s.z;
    v_r = r;
    gl_Position = vec4(2.0 * (s.x + q.x) / u_sres - 1.0, 2.0 * (s.y + q.y) / u_sres - 1.0,
                       2.0 * (s.z - r - u_szr.x) / (u_szr.y - u_szr.x) - 1.0, 1.0);
}
"""

_FS_PART_SHADOW = """
#version 410 core
in vec2 v_q;
flat in float v_rt;
flat in float v_z;
flat in float v_r;
uniform vec2 u_szr;
void main() {
    float q2 = dot(v_q, v_q);
    if (q2 > max(v_rt * v_rt, 0.5625)) discard;
    float z = v_z - v_r * sqrt(max(1.0 - q2 / max(v_rt * v_rt, 1e-12), 0.0));
    gl_FragDepth = clamp((z - u_szr.x) / (u_szr.y - u_szr.x), 0.0, 1.0);
}
"""

_VS_FLUID = """
#version 410 core
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_col;
%(PROJECT)s
out vec3 v_wpos;
out vec3 v_wnrm;
out vec3 v_col;
void main() {
    v_wpos = in_pos;
    v_wnrm = in_nrm;
    v_col = in_col;
    gl_Position = project(in_pos);
}
"""

_FS_FLUID = """
#version 410 core
in vec3 v_wpos;
in vec3 v_wnrm;
in vec3 v_col;
uniform float u_spec;
uniform float u_shin;
uniform uint u_label;
uniform float u_alpha;     // base opacity; 1: opaque
uniform vec3 u_skyt;
uniform vec3 u_skyb;
%(LIGHTING)s
layout(location = 0) out vec4 o_col;
layout(location = 1) out uint o_lab;
void main() {
    vec3 p = v_wpos;
    vec3 n = v_wnrm / max(length(v_wnrm), 1e-20);
    vec3 diff;
    float sp;
    lighting(p, n, u_spec, u_shin, diff, sp);
    vec3 c = v_col * diff;
    float a = 1.0;
    if (u_alpha < 1.0) {
        vec3 vdir = normalize(u_cam - p);
        float F = 0.02 + 0.98 * pow(1.0 - clamp(dot(n, vdir), 0.0, 1.0), 5.0);   // Schlick, water
        vec3 r = reflect(-vdir, n);
        vec3 sky = mix(u_skyb, u_skyt, clamp(0.5 + 0.9 * r.z, 0.0, 1.0));
        c = mix(c, sky, F);
        a = clamp(u_alpha + (1.0 - u_alpha) * F, 0.0, 1.0);
    }
    o_col = vec4(clamp(a * c + sp, 0.0, 1.0), a);   // premultiplied alpha
    o_lab = u_label;
}
"""

_FS_WATER = """
#version 410 core
in vec3 v_wpos;
in vec3 v_wnrm;
in vec3 v_col;
uniform float u_spec;
uniform float u_shin;
uniform uint u_label;
uniform vec3 u_skyt;
uniform vec3 u_skyb;
uniform sampler2D u_bg;    // the opaque scene and the sky behind the water (resolved colour)
uniform sampler3D u_vol;   // fill fraction of the liquid (absorption path)
uniform int u_hasvol;
uniform mat3 u_vM;         // world point -> texture coordinate of u_vol
uniform vec3 u_vb;
uniform float u_vstep;     // ray-march step [m]
uniform int u_vn;          // most steps
uniform float u_thick0;    // path length without a field [m]
uniform vec3 u_sigma;      // absorption [1/m]
uniform vec3 u_scat;       // colour scattered back by deep water (times the light)
%(PROJECT)s
%(LIGHTING)s
layout(location = 0) out vec4 o_col;
layout(location = 1) out uint o_lab;

vec2 screen(vec3 wp) {
    vec4 c = project(wp);
    return 0.5 * c.xy / max(c.w, 1e-9) + 0.5;
}

void main() {
    vec3 p = v_wpos;
    vec3 n = v_wnrm / max(length(v_wnrm), 1e-20);
    vec3 diff;
    float sp;
    lighting(p, n, u_spec, u_shin, diff, sp);           // n turned toward the viewer
    vec3 vdir = normalize(u_cam - p);
    float cosi = clamp(dot(n, vdir), 0.0, 1.0);
    float F = 0.02 + 0.98 * pow(1.0 - cosi, 5.0);       // Schlick, air to water
    vec3 rd = refract(-vdir, n, 1.0 / 1.333);
    if (dot(rd, rd) < 1e-6) rd = -vdir;
    // path length through the liquid along the refracted ray (fill fraction times step)
    float L = u_thick0;
    if (u_hasvol != 0) {
        L = 0.0;
        vec3 q = p + 0.5 * u_vstep * rd;
        for (int i = 0; i < 512; ++i) {
            if (i >= u_vn) break;
            vec3 tc = u_vM * q + u_vb;
            if (any(lessThan(tc, vec3(0.0))) || any(greaterThan(tc, vec3(1.0)))) break;
            L += texture(u_vol, tc).r * u_vstep;
            q += u_vstep * rd;
        }
    }
    // the scene behind, shifted as the refracted ray would see it (parallax-free: relative to the straight ray)
    float d = min(L, 0.03);
    vec2 uv = gl_FragCoord.xy / u_size + (screen(p + d * rd) - screen(p - d * vdir));
    vec3 bg = texture(u_bg, clamp(uv, vec2(0.0), vec2(1.0))).rgb;
    vec3 T = exp(-u_sigma * L);
    vec3 trans = bg * T + u_scat * diff * (1.0 - dot(T, vec3(1.0 / 3.0)));
    vec3 r = reflect(-vdir, n);
    vec3 sky = mix(u_skyb, u_skyt, clamp(0.5 + 0.9 * r.z, 0.0, 1.0));
    vec3 c = mix(trans, sky, F) + sp;
    o_col = vec4(clamp(c, 0.0, 1.0), 1.0);
    o_lab = u_label;
}
"""

_VS_PLAIN_SHADOW = """
#version 410 core
in vec3 in_pos;
uniform mat3 u_L;
uniform vec3 u_Lo;
uniform float u_sres;
uniform vec2 u_szr;
void main() {
    vec3 s = u_L * in_pos - u_Lo;
    gl_Position = vec4(2.0 * s.x / u_sres - 1.0, 2.0 * s.y / u_sres - 1.0,
                       2.0 * (s.z - u_szr.x) / (u_szr.y - u_szr.x) - 1.0, 1.0);
}
"""

_FS_EMPTY = """
#version 410 core
void main() {}
"""


def _src(s: str) -> str:
    return (s % dict(LIGHTING=_LIGHTING, PROJECT=_PROJECT)).strip()


class _Programs:
    """The material programs of one context."""

    def __init__(self, ctx) -> None:
        self.part = ctx.program(vertex_shader=_src(_VS_PART), fragment_shader=_src(_FS_PART))
        self.part_shadow = ctx.program(vertex_shader=_src(_VS_PART_SHADOW), fragment_shader=_src(_FS_PART_SHADOW))
        self.fluid = ctx.program(vertex_shader=_src(_VS_FLUID), fragment_shader=_src(_FS_FLUID))
        self.water = ctx.program(vertex_shader=_src(_VS_FLUID), fragment_shader=_src(_FS_WATER))
        self.plain_shadow = ctx.program(vertex_shader=_src(_VS_PLAIN_SHADOW), fragment_shader=_src(_FS_EMPTY))


def programs(raster) -> _Programs:
    """The material programs in the rasteriser's current context (compiled on first use)."""
    res = raster.res
    p = res.__dict__.get("_material_progs")
    if p is None:
        p = res._material_progs = _Programs(raster.ctx)
    return p


def apply_uniforms(prog, vals: dict) -> None:
    """Write the uniforms of ``vals`` that ``prog`` has (bytes: raw ``write``, else assignment)."""
    for name, v in vals.items():
        u = prog.get(name, None)
        if u is None:
            continue
        if isinstance(v, bytes):
            u.write(v)
        else:
            u.value = v


def _shadow_uniforms(prog, P, shadow_res: int) -> float:
    """Light-frame uniforms of a shadow program; returns texels per metre."""
    from .gl_backend import SHADOW_Z
    from .scene_params import P_L, P_LO

    L = np.asarray(P[P_L:P_L + 9], np.float32).reshape(3, 3)
    apply_uniforms(prog, {"u_L": L.T.tobytes(), "u_Lo": tuple(float(x) for x in P[P_LO:P_LO + 3]),
                          "u_sres": float(shadow_res), "u_szr": SHADOW_Z})
    return float(np.linalg.norm(L[0]))


class _Buffers:
    """Per-context GPU buffers of a drawable (resized by orphaning, so vertex arrays stay valid)."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.bufs: dict = {}
        self.vers: dict = {}
        self.vaos: dict = {}

    def buffer(self, name: str, data: np.ndarray, ver: int):
        b = self.bufs.get(name)
        raw = np.ascontiguousarray(data).tobytes()
        if b is None:
            b = self.bufs[name] = self.ctx.buffer(raw if raw else b"\0" * 4, dynamic=True)
            self.vaos.clear()
        elif self.vers.get(name) != ver:
            if b.size != max(len(raw), 4):
                b.orphan(max(len(raw), 4))
            if raw:
                b.write(raw)
        self.vers[name] = ver
        return b


class _GLDrawable:
    """Common part of the material drawables: a :class:`Material` (label, specular), per-context
    buffers (``_gpus``, dropped with the context by :meth:`GLRasterizer.drop_context`)."""

    custom_gl = True

    def __init__(self, raster, label: int) -> None:
        self.material = Material(specular=0.1, shininess=16.0, label=int(label))
        self._raster = weakref.ref(raster)
        raster._meshes.add(self)
        self._gpus: dict[int, _Buffers] = {}
        self._gpu: _Buffers | None = None
        self._ver: dict[str, int] = {}

    def _bump(self, *names: str) -> None:
        for n in names:
            self._ver[n] = self._ver.get(n, 0) + 1

    def _bufs(self) -> _Buffers:
        r = self._raster()
        g = self._gpus.get(id(r.ctx))
        if g is None or g.ctx is not r.ctx:
            g = self._gpus[id(r.ctx)] = _Buffers(r.ctx)
        self._gpu = g
        return g


class GLParticles(_GLDrawable):
    """A :class:`~src.rendering.particles.ParticleSet` for the OpenGL backend (module docstring)."""

    translucent = False

    def __init__(self, raster, label: int) -> None:
        super().__init__(raster, label)
        self.n = 0
        self.ps: ParticleSet | None = None
        self.plain = False
        self._ctr = np.zeros((0, 3), np.float32)
        self._rad = None
        self._col = None
        self._scal = None
        self._rad_key = None
        self._lut_name = None

    @property
    def nf(self) -> int:  # interface of the meshes (number of primitives)
        return self.n

    def set(self, ps: ParticleSet) -> None:
        """New particle data (any count)."""
        self.ps = ps
        self.n = len(ps)
        self._ctr = np.asarray(ps.positions, np.float32).reshape(self.n, 3)
        self._bump("ctr")
        if ps.radius_is_uniform:
            self._rad = None
        else:
            self._rad = np.asarray(ps.radius, np.float32).reshape(self.n)
            self._bump("rad")
        self._col = None if ps.colors is None else np.asarray(ps.colors, np.float32).reshape(self.n, 3)
        if self._col is not None:
            self._bump("col")
        self._scal = None if ps.scalar is None else ps.scalar01()
        if self._scal is not None:
            self._bump("scal")
        self.material.specular, self.material.shininess = float(ps.specular), float(ps.shininess)

    def set_style(self, plain: bool) -> None:
        self.plain = bool(plain)

    def _vao(self, g: _Buffers, prog, key, attrs):
        vao = g.vaos.get(key)
        if vao is None:
            vao = g.vaos[key] = g.ctx.vertex_array(prog, attrs, skip_errors=True)
        return vao

    def _lut(self, g: _Buffers, name: str):
        import moderngl

        tex = g.bufs.get("lut")
        if tex is None or g.vers.get("lut") != name:
            lut = colormap_lut(name)
            if tex is not None:
                tex.release()
            tex = g.bufs["lut"] = g.ctx.texture((len(lut), 1), 3, np.ascontiguousarray(lut).tobytes(), dtype="f4")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            g.vers["lut"] = name
        return tex

    def draw_gl(self, raster, samples: int, fbo=None) -> None:
        import moderngl

        if self.n == 0 or self.ps is None:
            return
        ps = self.ps
        prog = programs(raster).part
        apply_uniforms(prog, raster.view_uniforms)
        g = self._bufs()
        attrs = [(g.buffer("ctr", self._ctr, self._ver["ctr"]), "3f/i", "in_ctr")]
        uniform_r = self._rad is None
        if not uniform_r:
            attrs.append((g.buffer("rad", self._rad, self._ver["rad"]), "1f/i", "in_rad"))
        mode = ps.color_mode(self.plain)
        cmode = {"uniform": 0, "rgb": 1, "scalar": 2}[mode]
        if mode == "rgb":
            attrs.append((g.buffer("col", self._col, self._ver["col"]), "3f/i", "in_col"))
        elif mode == "scalar":
            attrs.append((g.buffer("scal", self._scal, self._ver["scal"]), "1f/i", "in_scal"))
            lut = self._lut(g, ps.colormap)
            lut.use(LUT_UNIT)
            prog["u_lut"] = LUT_UNIT
            prog["u_lutn"] = float(lut.size[0])
        vao = self._vao(g, prog, ("main", uniform_r, cmode), attrs)
        prog["u_rad"] = float(ps.radius) if uniform_r else 0.0
        prog["u_minpx"] = float(ps.min_pixels)
        prog["u_cmode"] = cmode
        prog["u_rgb"] = tuple(float(x) for x in ps.rgb)
        prog["u_jit"] = float(ps.color_jitter)
        prog["u_spec"] = float(self.material.specular)
        prog["u_shin"] = float(self.material.shininess)
        prog["u_label"] = int(self.material.label)
        vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=self.n)

    def draw_gl_shadow(self, raster, P) -> None:
        import moderngl

        if self.n == 0 or self.ps is None or not self.ps.cast_shadows:
            return
        prog = programs(raster).part_shadow
        prog["u_lscale"] = _shadow_uniforms(prog, P, raster.shadow_res)
        g = self._bufs()
        attrs = [(g.buffer("ctr", self._ctr, self._ver["ctr"]), "3f/i", "in_ctr")]
        uniform_r = self._rad is None
        if not uniform_r:
            attrs.append((g.buffer("rad", self._rad, self._ver["rad"]), "1f/i", "in_rad"))
        vao = self._vao(g, prog, ("shadow", uniform_r), attrs)
        prog["u_rad"] = float(self.ps.radius) if uniform_r else 0.0
        vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=self.n)


class GLFluid(_GLDrawable):
    """A free-surface mesh (:class:`~src.rendering.iso_surface.FluidSurface`) for the OpenGL backend
    (module docstring)."""

    def __init__(self, raster, label: int) -> None:
        super().__init__(raster, label)
        self.nv = self.n = 0
        self.alpha = 1.0
        self.cast_shadows = True
        self._pos = self._nrm = self._col = np.zeros((0, 3), np.float32)
        self._F = np.zeros((0, 3), np.uint32)
        self.look = "tint"
        self.absorption = (0.0, 0.0, 0.0)
        self._field = None  # (uint8 field, M, b) of the absorption ray march

    @property
    def nf(self) -> int:
        return self.n

    @property
    def translucent(self) -> bool:
        return self.alpha < 1.0

    @property
    def needs_background(self) -> bool:
        """Clear water samples the scene behind it (:attr:`GLRasterizer.background`)."""
        return self.translucent and self.look == "water"

    def set_look(self, look: str, *, absorption=(0.0, 0.0, 0.0), field=None) -> None:
        """``"water"``: refracting, absorbing clear water (``absorption`` [1/m]; ``field``: the
        ``(uint8 fill, M, b)`` of :meth:`~src.rendering.iso_surface.FluidSurface.absorption_field`,
        or ``None`` for a fixed path length); ``"tint"``: blended colour layer."""
        self.look = str(look)
        self.absorption = tuple(float(x) for x in absorption)
        if field is not self._field:
            self._field = field
            if field is not None:
                self._bump("vol")

    def set_mesh(self, V, F, N, colors, *, alpha: float, specular: float, shininess: float) -> None:
        self._pos = np.asarray(V, np.float32).reshape(-1, 3)
        self._nrm = np.asarray(N, np.float32).reshape(-1, 3)
        self._F = np.asarray(F, np.uint32).reshape(-1, 3)
        self.nv, self.n = len(self._pos), len(self._F)
        self.set_colors(colors)
        self._bump("pos", "nrm", "ibo")
        self.alpha = float(min(max(alpha, 0.0), 1.0))
        self.cast_shadows = self.alpha >= 1.0
        self.material.specular, self.material.shininess = float(specular), float(shininess)

    def set_colors(self, colors) -> None:
        self._col = np.ascontiguousarray(np.broadcast_to(np.asarray(colors, np.float32), (self.nv, 3)))
        self._bump("col")

    def _vao(self, prog, key: str, shadow: bool):
        g = self._bufs()
        pos = g.buffer("pos", self._pos, self._ver["pos"])
        ibo = g.buffer("ibo", self._F, self._ver["ibo"])
        if shadow:
            attrs = [(pos, "3f", "in_pos")]
        else:
            attrs = [(pos, "3f", "in_pos"), (g.buffer("nrm", self._nrm, self._ver["nrm"]), "3f", "in_nrm"),
                     (g.buffer("col", self._col, self._ver["col"]), "3f", "in_col")]
        vao = g.vaos.get(key)
        if vao is None:
            vao = g.vaos[key] = g.ctx.vertex_array(prog, attrs, index_buffer=ibo, index_element_size=4,
                                                    skip_errors=True)
        return vao

    def draw_gl(self, raster, samples: int, fbo=None) -> None:
        import moderngl

        if self.n == 0:
            return
        if self.needs_background and getattr(raster, "background", None) is not None:
            self._draw_water(raster, fbo)
            return
        prog = programs(raster).fluid
        apply_uniforms(prog, raster.view_uniforms)
        prog["u_spec"] = float(self.material.specular)
        prog["u_shin"] = float(self.material.shininess)
        prog["u_label"] = int(self.material.label)
        prog["u_alpha"] = float(self.alpha)
        vao = self._vao(prog, "main", False)
        ctx = raster.ctx
        if not self.translucent:
            vao.render(moderngl.TRIANGLES, vertices=3 * self.n)
            return
        fbo = fbo if fbo is not None else ctx.fbo
        # 1) depth of the nearest water layer, no colour; 2) that layer blended over the scene
        mask = fbo.color_mask
        fbo.color_mask = tuple((False, False, False, False) for _ in range(len(fbo.color_attachments))) \
            if len(fbo.color_attachments) > 1 else (False, False, False, False)
        vao.render(moderngl.TRIANGLES, vertices=3 * self.n)
        fbo.color_mask = mask
        ctx.depth_func = "<="
        fbo.depth_mask = False
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        vao.render(moderngl.TRIANGLES, vertices=3 * self.n)
        ctx.disable(moderngl.BLEND)
        fbo.depth_mask = True
        ctx.depth_func = "<"

    def _volume(self, g: _Buffers):
        """The 3-D texture of the absorption field (uploaded when it changed)."""
        import moderngl

        u8 = self._field[0]
        tex = g.bufs.get("vol")
        ver = self._ver.get("vol")
        if tex is None or tuple(tex.size) != tuple(u8.shape):
            if tex is not None:
                tex.release()
            tex = g.bufs["vol"] = g.ctx.texture3d(u8.shape, 1, dtype="f1")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = tex.repeat_z = False
            g.vers["vol"] = None
        if g.vers.get("vol") != ver:
            tex.write(np.ascontiguousarray(u8.transpose(2, 1, 0)).tobytes())  # x fastest
            g.vers["vol"] = ver
        return tex

    def _draw_water(self, raster, fbo) -> None:
        """Clear water: the nearest surface layer, shaded opaque with the scene behind it refracted
        and absorbed along the path through the liquid (module docstring)."""
        import moderngl

        prog = programs(raster).water
        apply_uniforms(prog, raster.view_uniforms)
        apply_uniforms(prog, {"u_spec": float(self.material.specular), "u_shin": float(self.material.shininess),
                              "u_label": int(self.material.label), "u_sigma": self.absorption,
                              "u_scat": WATER_SCATTER, "u_bg": BG_UNIT, "u_thick0": 0.01})
        raster.background.use(BG_UNIT)
        g = self._bufs()
        if self._field is not None:
            u8, M, b = self._field
            self._volume(g).use(VOL_UNIT)
            # a step of the smallest cell size, enough steps to cross the field's box
            cell = 1.0 / np.linalg.norm(M * np.array(u8.shape, float)[:, None], axis=1)  # [m] per cell, per axis
            step = float(cell.min())
            diag = float(np.linalg.norm(np.array(u8.shape) * cell))
            apply_uniforms(prog, {"u_vol": VOL_UNIT, "u_hasvol": 1, "u_vM": np.ascontiguousarray(M.T, np.float32).tobytes(),
                                  "u_vb": tuple(float(x) for x in b), "u_vstep": step,
                                  "u_vn": int(min(np.ceil(diag / step) + 1, 512))})
        else:
            apply_uniforms(prog, {"u_hasvol": 0, "u_vol": VOL_UNIT})
        vao = self._vao(prog, "water", False)
        if fbo is not None:
            fbo.use()
        ctx = raster.ctx
        ctx.disable(moderngl.BLEND)
        vao.render(moderngl.TRIANGLES, vertices=3 * self.n)

    def draw_gl_shadow(self, raster, P) -> None:
        import moderngl

        if self.n == 0 or not self.cast_shadows:
            return
        prog = programs(raster).plain_shadow
        _shadow_uniforms(prog, P, raster.shadow_res)
        self._vao(prog, "shadow", True).render(moderngl.TRIANGLES, vertices=3 * self.n)
