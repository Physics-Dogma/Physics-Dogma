"""OpenGL backend of the scene renderer: our own GLSL shaders and draw code (moderngl as the thin
OpenGL binding), the same scene, camera model and look as the Taichi rasteriser (:mod:`.raster`).

Only OpenGL 4.1 core features are used (GLSL ``#version 410 core``), so the backend also runs on
macOS. Pipeline of one view:

1. **Shadow map** (when the frame changed): depth-only pass of every shadow caster into a
   ``shadow_res``² depth texture, orthographic along the key light, in the light frame of the
   parameter vector (``s = L p - Lo``: texels, texels, metres; the texel grid is the Taichi one).
2. **Main pass** into a multisampled framebuffer (hardware MSAA, 8 samples by default) with two
   attachments: RGBA8 colour and an 8-bit unsigned integer label. Mesh vertices live in vertex
   buffers uploaded once; a frame uploads only uniforms (link transforms of the robot, object
   pose) and, for the deformed meshes (FEM finger surfaces, extra surfaces), new positions and
   per-vertex ``|u|`` scalars. Fragment shading as the Taichi kernels: Blinn-Phong with a key
   light (shadow map, 5 x 5 percentage-closer filter on the same texel offsets), a fill light, a
   head light and ambient; vertex colours, mipmapped textures, the colour map (256-entry lookup
   texture), a box-filtered checker floor (no aliasing in the distance) and a sky gradient
   behind everything. Flat-shaded meshes take the facet normal from screen-space derivatives of
   the position. See-through meshes (collision robot in ``robot="both"``) cover every other MSAA
   sample (``gl_SampleMask``), i.e. exactly 50 % after the resolve.
   Material drawables (:mod:`.gl_particles`: particle spheres, free-surface water) bring their own
   programs and are drawn in the same passes (``custom_gl``); translucent ones after the sky (clear
   water first gets a resolved copy of the colour drawn so far, :attr:`GLRasterizer.background`).
3. **Resolve.** Colour by a multisample blit; labels (only when asked for) by a small shader
   taking the label held by most samples of the pixel, as the Taichi resolve does.

The image is rendered top-down (projection with ``v`` growing downward), so a read-back gives the
image rows in numpy order without a flip. Projection: exact pinhole from ``fx, fy, cx, cy``; pixel
``(i, j)`` covers ``[i, i+1) x [j, j+1)`` and is sampled at its centre ``(i + 0.5, j + 0.5)``, the
convention of :meth:`src.visualization.camera.ObservationCamera.project`.

Contexts (:func:`create_context`): headless EGL on Linux (no display needed), CGL on macOS (the
glcontext ``darwin`` backend; untested here), WGL on Windows, or an existing context such as the
live window's (:meth:`GLRasterizer.set_context`). If no OpenGL 4.1 context can be created,
:func:`gl_available` is False and the scene renderer falls back to the Taichi backend.
"""

from __future__ import annotations

import contextlib
import sys
import weakref

import numpy as np

from .meshes import TriMesh
from .scene_params import (FLAG_CHECKER, FLAG_CMAP, FLAG_FLAT, FLAG_STIPPLE, FLAG_TEXTURE, P_AMB, P_CAM, P_CHK,
                           P_CHK1, P_CHK2, P_CX, P_CY, P_FILLC, P_FILLD, P_FX, P_FY, P_HEADC, P_HEADS, P_KEYC,
                           P_KEYD, P_KEYS, P_L, P_LO, P_NEAR, P_R, P_SBIAS, P_SKYB, P_SKYT, P_SOFF, P_SON, P_SPCF,
                           P_T, Material)

GL_REQUIRE = 410          # OpenGL 4.1 core: the newest version macOS offers
MAX_BODIES = 16           # link transforms per mesh (the Panda has 11 bodies)
FAR = 100.0               # [m] far plane of every view
SHADOW_Z = (-5.0, 5.0)    # [m] light-depth range of the shadow map (relative to the light frame)
DEFAULT_SAMPLES = 8       # MSAA samples per pixel when the caller does not ask for a number

# ------------------------------------------------------------------ shaders
_VS_MAIN = """
#version 410 core
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_col;
in vec2 in_uv;
in float in_scal;
in int in_body;
uniform mat4 u_xf[%(MAXB)d];   // body -> world
uniform mat3 u_R;              // world -> camera (OpenCV axes: x right, y down, z forward)
uniform vec3 u_t;
uniform vec4 u_K;              // fx, fy, cx, cy [px]
uniform vec2 u_size;           // W, H [px]
uniform vec2 u_depth;          // A, B of the depth mapping z_ndc = A + B / z
uniform float u_zbias;         // [m] see-through meshes win near-coincident surfaces
out vec3 v_wpos;
out vec3 v_wnrm;
out vec3 v_col;
out vec2 v_uv;
out float v_scal;
void main() {
    mat4 T = u_xf[in_body];
    vec4 wp = T * vec4(in_pos, 1.0);
    v_wpos = wp.xyz;
    v_wnrm = mat3(T) * in_nrm;
    v_col = in_col;
    v_uv = in_uv;
    v_scal = in_scal;
    vec3 c = u_R * wp.xyz + u_t;
    // window x = fx c.x / c.z + cx, window y = fy c.y / c.z + cy (y down: the image is drawn top-down)
    float zd = c.z - u_zbias;
    if (u_zbias > 0.0) zd = max(zd, 0.5 * c.z);
    gl_Position = vec4((2.0 * u_K.x / u_size.x) * c.x + (2.0 * u_K.z / u_size.x - 1.0) * c.z,
                       (2.0 * u_K.y / u_size.y) * c.y + (2.0 * u_K.w / u_size.y - 1.0) * c.z,
                       (u_depth.x + u_depth.y / zd) * c.z,
                       c.z);
}
"""

_FS_MAIN = """
#version 410 core
in vec3 v_wpos;
in vec3 v_wnrm;
in vec3 v_col;
in vec2 v_uv;
in float v_scal;
uniform int u_flags;
uniform int u_stipple;         // 0 opaque, 1 every other MSAA sample, 2 every other pixel (no MSAA)
uniform float u_spec;
uniform float u_shin;
uniform uint u_label;
uniform vec3 u_cam;
uniform vec3 u_keyd;
uniform vec3 u_keyc;
uniform vec3 u_filld;
uniform vec3 u_fillc;
uniform vec3 u_headc;
uniform vec3 u_amb;
uniform float u_keys;
uniform float u_heads;
uniform float u_chk;
uniform vec3 u_chk1;
uniform vec3 u_chk2;
uniform sampler2D u_tex;
uniform sampler2D u_cmap;
uniform float u_cmapn;
uniform sampler2D u_smap;
uniform int u_son;
uniform mat3 u_L;
uniform vec3 u_Lo;
uniform float u_sres;
uniform vec2 u_szr;            // light-depth range of the depth texture [m]
uniform float u_sbias;
uniform float u_soff;
uniform float u_spcf;
layout(location = 0) out vec4 o_col;
layout(location = 1) out uint o_lab;

float shadow_lit(vec3 p, vec3 n) {
    // fraction of the key light reaching p: 5 x 5 percentage-closer filter, nearest texels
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

float checker_odd(vec2 p) {
    // box-filtered checker over the pixel footprint: 0 on cells with floor(x) + floor(y) even, 1 on odd ones
    vec2 w = fwidth(p) + 1e-4;
    vec2 i = 2.0 * (abs(fract((p - 0.5 * w) * 0.5) - 0.5) - abs(fract((p + 0.5 * w) * 0.5) - 0.5)) / w;
    return 0.5 - 0.5 * i.x * i.y;
}

void main() {
    // written by every invocation (a partly written gl_SampleMask is undefined)
    gl_SampleMask[0] = (u_stipple == 1) ? (gl_SampleMaskIn[0] & 0x55555555) : gl_SampleMaskIn[0];
    if (u_stipple == 2 && ((int(gl_FragCoord.x) + int(gl_FragCoord.y)) & 1) == 1) discard;
    vec3 p = v_wpos;
    vec3 n;
    if ((u_flags & %(FLAT)d) != 0) {
        vec3 q = p - u_cam;  // camera-relative: derivatives keep their precision
        n = cross(dFdx(q), dFdy(q));
    } else {
        n = v_wnrm;
    }
    n = n / max(length(n), 1e-20);
    vec3 vdir = u_cam - p;
    vdir = vdir / max(length(vdir), 1e-20);
    if (dot(n, vdir) < 0.0) n = -n;
    vec3 a = v_col;
    if ((u_flags & %(TEX)d) != 0) a *= texture(u_tex, v_uv).rgb;
    if ((u_flags & %(CMAP)d) != 0) {
        float s = clamp(v_scal, 0.0, 1.0);
        a = texture(u_cmap, vec2((s * (u_cmapn - 1.0) + 0.5) / u_cmapn, 0.5)).rgb;
    }
    if ((u_flags & %(CHK)d) != 0) a = mix(u_chk1, u_chk2, checker_odd(p.xy / u_chk));
    float ndl = dot(n, u_keyd);
    float lit = 0.0;
    if (ndl > 0.0) lit = (u_son != 0) ? shadow_lit(p, n) : 1.0;
    vec3 diff = u_amb + u_headc * max(dot(n, vdir), 0.0) + u_keyc * max(ndl, 0.0) * lit
              + u_fillc * max(dot(n, u_filld), 0.0);
    vec3 h = normalize(u_keyd + vdir);
    float sp = (ndl > 0.0) ? u_keys * u_spec * pow(max(dot(n, h), 0.0), u_shin) * lit : 0.0;
    sp += u_heads * u_spec * pow(max(dot(n, vdir), 0.0), u_shin);
    o_col = vec4(clamp(a * diff + sp, 0.0, 1.0), 1.0);
    o_lab = u_label;
}
"""

_VS_FULL = """
#version 410 core
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(2.0 * p - 1.0, 1.0, 1.0);   // at the far plane: only uncovered pixels pass
}
"""

_FS_SKY = """
#version 410 core
uniform mat3 u_R;
uniform vec4 u_K;
uniform vec3 u_skyt;
uniform vec3 u_skyb;
layout(location = 0) out vec4 o_col;
layout(location = 1) out uint o_lab;
void main() {
    o_lab = 0u;
    // gl_FragCoord = (i + 0.5, j + 0.5) with j counted from the top (the image is drawn top-down)
    vec3 d = transpose(u_R) * vec3((gl_FragCoord.x - u_K.z) / u_K.x, (gl_FragCoord.y - u_K.w) / u_K.y, 1.0);
    float t = clamp(0.5 + 0.9 * normalize(d).z, 0.0, 1.0);
    o_col = vec4(t * u_skyt + (1.0 - t) * u_skyb, 1.0);
}
"""

_FS_LABEL_RESOLVE = """
#version 410 core
uniform usampler2DMS u_lab;
uniform int u_n;
out uint o_lab;
void main() {
    // the label held by most samples of the pixel (first such in sample order)
    ivec2 q = ivec2(gl_FragCoord.xy);
    uint best = 0u;
    int best_n = -1;
    for (int i = 0; i < u_n; ++i) {
        uint l = texelFetch(u_lab, q, i).r;
        int k = 0;
        for (int j = 0; j < u_n; ++j) k += int(texelFetch(u_lab, q, j).r == l);
        if (k > best_n) { best_n = k; best = l; }
    }
    o_lab = best;
}
"""

_VS_SHADOW = """
#version 410 core
in vec3 in_pos;
in int in_body;
uniform mat4 u_xf[%(MAXB)d];
uniform mat3 u_L;
uniform vec3 u_Lo;
uniform float u_sres;
uniform vec2 u_szr;
void main() {
    vec3 s = u_L * (u_xf[in_body] * vec4(in_pos, 1.0)).xyz - u_Lo;
    gl_Position = vec4(2.0 * s.x / u_sres - 1.0, 2.0 * s.y / u_sres - 1.0,
                       2.0 * (s.z - u_szr.x) / (u_szr.y - u_szr.x) - 1.0, 1.0);
}
"""

_FS_SHADOW = """
#version 410 core
void main() {}
"""

_VS_QUAD = """
#version 410 core
uniform vec4 u_rect;   // x0, y0, x1, y1 in normalised device coordinates
out vec2 v_uv;
void main() {
    vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));   // strip (0,0) (1,0) (0,1) (1,1)
    gl_Position = vec4(mix(u_rect.x, u_rect.z, p.x), mix(u_rect.y, u_rect.w, p.y), 0.0, 1.0);
    v_uv = vec2(p.x, 1.0 - p.y);   // texture row 0 = image top
}
"""

_FS_QUAD = """
#version 410 core
uniform sampler2D u_img;
in vec2 v_uv;
out vec4 o_col;
void main() {
    o_col = texture(u_img, v_uv);
}
"""


def _src(s: str) -> str:
    return (s % dict(MAXB=MAX_BODIES, FLAT=FLAG_FLAT, TEX=FLAG_TEXTURE, CMAP=FLAG_CMAP, CHK=FLAG_CHECKER)).strip()


# ------------------------------------------------------------------ contexts
_HEADLESS: dict = {"ctx": None, "error": None}


def create_context(*, require: int = GL_REQUIRE):
    """A standalone (headless) OpenGL context: EGL on Linux (falls back to GLX/X11), CGL on macOS,
    WGL on Windows. Raises if none of them gives OpenGL ``require`` (default 4.1 core).

    macOS note: glcontext's ``darwin`` backend creates a CGL 4.1 core-profile context; this is the
    hook to adjust (e.g. pixel format attributes) if a Mac needs it."""
    import moderngl

    if sys.platform.startswith("linux"):
        attempts = [dict(backend="egl"), dict()]
    else:  # darwin (CGL) and win32 (WGL): the platform default of glcontext
        attempts = [dict()]
    err = None
    for kw in attempts:
        try:
            ctx = moderngl.create_context(standalone=True, require=require, **kw)
            if ctx.version_code < require:
                raise RuntimeError(f"OpenGL {ctx.version_code} < {require}")
            ctx.extra = {"standalone": True}
            return ctx
        except Exception as e:  # noqa: BLE001 - any failure means "try the next way"
            err = e
    raise RuntimeError(f"no OpenGL {require // 100}.{require % 100 // 10} context: {err}")


_RESTORE: dict = {"fn": None}


def set_restore(fn) -> None:
    """``fn()`` makes the window's context current again after a block in a standalone context
    (:func:`current`); glcontext's own restore does not cross EGL displays. ``None``: no window."""
    _RESTORE["fn"] = fn


_DEPTH: dict[int, int] = {}  # open blocks per standalone context


@contextlib.contextmanager
def _entered(ctx):
    k = id(ctx)
    if _DEPTH.get(k, 0) > 0:  # already inside a block of this context: entering again would
        yield ctx            # restore the wrong state on the inner exit
        return
    _DEPTH[k] = 1
    try:
        with ctx:
            yield ctx
    finally:
        _DEPTH[k] = 0
        if _RESTORE["fn"] is not None:
            _RESTORE["fn"]()


def current(ctx):
    """Context manager making ``ctx`` current for a block if it is a standalone context made here
    (the previous one afterwards, see :func:`set_restore`); other contexts (a window's) are left to
    their owner."""
    if isinstance(getattr(ctx, "extra", None), dict) and ctx.extra.get("standalone"):
        return _entered(ctx)
    return contextlib.nullcontext(ctx)


def headless_context():
    """The process-wide headless context (created on first use; raises if unavailable)."""
    if _HEADLESS["ctx"] is None:
        if _HEADLESS["error"] is not None:
            raise RuntimeError(_HEADLESS["error"])
        try:
            _HEADLESS["ctx"] = create_context()
        except Exception as e:  # noqa: BLE001
            _HEADLESS["error"] = f"{type(e).__name__}: {e}"
            raise RuntimeError(_HEADLESS["error"]) from e
    return _HEADLESS["ctx"]


def gl_available() -> bool:
    """True when moderngl is installed and an OpenGL 4.1 core context can be created."""
    try:
        headless_context()
        return True
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ meshes
class _MeshGPU:
    """Buffers and vertex arrays of one mesh in one context."""

    def __init__(self, ctx, progs, m: "GLMesh") -> None:
        self.ctx = ctx
        f4 = np.float32
        self.pos = ctx.buffer(m.pos.astype(f4).tobytes(), dynamic=True)
        self.nrm = ctx.buffer(m.nrm.astype(f4).tobytes(), dynamic=True)
        self.col = ctx.buffer(m.col.astype(f4).tobytes(), dynamic=True)
        self.uv = ctx.buffer(m.uv.astype(f4).tobytes())
        self.scal = ctx.buffer(m.scal.astype(f4).tobytes(), dynamic=True)
        self.body = ctx.buffer(m.body.astype(np.int32).tobytes())
        self.ibo = ctx.buffer(m.faces.astype(np.uint32).tobytes(), dynamic=True)
        self.tex = None
        if m.texture is not None:
            img = np.ascontiguousarray(np.flipud(m.texture))  # texture row 0 = v = 0 (OBJ convention)
            self.tex = ctx.texture((img.shape[1], img.shape[0]), 3, img.tobytes(), alignment=1)
            self.tex.repeat_x, self.tex.repeat_y = True, False
            self.tex.build_mipmaps()
            import moderngl

            self.tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self.tex.anisotropy = 8.0
        self._vaos(progs)

    def _vaos(self, progs) -> None:
        main, shadow = progs
        self.vao = self.ctx.vertex_array(main, [(self.pos, "3f", "in_pos"), (self.nrm, "3f", "in_nrm"),
                                               (self.col, "3f", "in_col"), (self.uv, "2f", "in_uv"),
                                               (self.scal, "1f", "in_scal"), (self.body, "1i", "in_body")],
                                         index_buffer=self.ibo, index_element_size=4, skip_errors=True)
        self.vao_shadow = self.ctx.vertex_array(shadow, [(self.pos, "3f", "in_pos"), (self.body, "1i", "in_body")],
                                                index_buffer=self.ibo, index_element_size=4, skip_errors=True)

    @staticmethod
    def _write(buf, a: np.ndarray, dtype=np.float32) -> None:
        data = np.ascontiguousarray(a, dtype).tobytes()
        if buf.size != len(data):
            buf.orphan(len(data))
        buf.write(data)

    def sync(self, m: "GLMesh", what) -> None:
        if "pos" in what:
            self._write(self.pos, m.pos)
        if "nrm" in what:
            self._write(self.nrm, m.nrm)
        if "col" in what:
            self._write(self.col, m.col)
        if "scal" in what:
            self._write(self.scal, m.scal)
        if "faces" in what:
            self._write(self.ibo, m.faces, np.uint32)


class GLMesh:
    """A triangle batch for the OpenGL backend, with the interface of :class:`.raster.GpuMesh`:
    local vertices with a body index each (posed per frame by 4 x 4 body transforms, applied in the
    vertex shader), per-vertex normal, colour, uv and colour-map scalar, a material and an optional
    texture. A CPU copy of every attribute is kept, so the mesh can be uploaded into another
    context (the live window's)."""

    def __init__(self, raster: "GLRasterizer", mesh: TriMesh, *, body=None, n_bodies: int = 1,
                 material=None, texture=None) -> None:
        V = np.asarray(mesh.vertices, np.float32)
        nv = len(V)
        self.nv, self.nf = nv, len(mesh.faces)
        self.n_bodies = int(n_bodies)
        if self.n_bodies > MAX_BODIES:
            raise ValueError(f"{self.n_bodies} bodies > {MAX_BODIES}")
        self.material = material or Material()
        if mesh.normals is None:
            self.material.flags |= FLAG_FLAT
        self.pos = V.copy()
        self.nrm = np.zeros((nv, 3), np.float32) if mesh.normals is None else np.asarray(mesh.normals, np.float32)
        self.col = np.ones((nv, 3), np.float32) if mesh.colors is None else np.asarray(mesh.colors, np.float32)
        self.uv = np.zeros((nv, 2), np.float32) if mesh.uv is None else np.asarray(mesh.uv, np.float32)
        self.scal = np.zeros(nv, np.float32)
        self.body = np.zeros(nv, np.int32) if body is None else np.asarray(body, np.int32)
        self.faces = np.asarray(mesh.faces, np.uint32).reshape(-1, 3)
        self.texture = None
        if texture is not None:
            self.texture = np.clip(np.round(255.0 * np.asarray(texture, np.float32)), 0, 255).astype(np.uint8)
            self.material.flags |= FLAG_TEXTURE
        self.xf = np.tile(np.eye(4, dtype=np.float32), (self.n_bodies, 1, 1))
        self._xf_bytes = self._pack(self.xf)
        self._raster = weakref.ref(raster)
        raster._meshes.add(self)
        self._gpus: dict[int, _MeshGPU] = {}  # per context
        self._gpu: _MeshGPU | None = None    # the one drawn last
        self._stale: set[str] = set()

    # --- interface of GpuMesh
    @staticmethod
    def _pack(T: np.ndarray) -> bytes:
        T = np.asarray(T, np.float32).reshape(-1, 4, 4)
        out = np.tile(np.eye(4, dtype=np.float32), (MAX_BODIES, 1, 1))
        out[:len(T)] = T.transpose(0, 2, 1)  # column-major, padded to the uniform array length
        return out.tobytes()

    def set_transforms(self, T: np.ndarray) -> None:
        """World pose per body ((B, 4, 4)); a uniform upload when the mesh is drawn."""
        self.xf = np.asarray(T, np.float32).reshape(-1, 4, 4)
        self._xf_bytes = self._pack(self.xf)

    def set_vertices(self, V, N=None) -> None:
        """New local vertices (same count; e.g. a deformed FEM surface in world coordinates)."""
        self.pos = np.asarray(V, np.float32).reshape(self.nv, 3)
        self._stale.add("pos")
        if N is not None:
            self.nrm = np.asarray(N, np.float32).reshape(self.nv, 3)
            self._stale.add("nrm")

    def set_faces(self, F: np.ndarray) -> None:
        """New triangles (same count)."""
        self.faces = np.asarray(F, np.uint32).reshape(self.nf, 3)
        self._stale.add("faces")

    def set_scalars(self, s: np.ndarray) -> None:
        self.scal = np.asarray(s, np.float32).reshape(self.nv)
        self._stale.add("scal")

    def set_colors(self, c: np.ndarray) -> None:
        c = np.broadcast_to(np.asarray(c, np.float32), (self.nv, 3))
        if not np.array_equal(c, self.col):
            self.col = np.ascontiguousarray(c)
            self._stale.add("col")

    def update_world(self) -> None:
        """No-op (the vertex shader poses the mesh); kept for the GpuMesh interface."""

    # --- GPU side
    def gpu(self) -> _MeshGPU:
        """The mesh's buffers in the rasteriser's current context (uploaded / synced on demand)."""
        r = self._raster()
        g = self._gpus.get(id(r.ctx))
        if g is None or g.ctx is not r.ctx:
            g = self._gpus[id(r.ctx)] = _MeshGPU(r.ctx, r.res.progs, self)
        elif g is not self._gpu:  # back in a context whose buffers may be out of date
            g.sync(self, ("pos", "nrm", "col", "scal", "faces"))
        elif self._stale:
            g.sync(self, self._stale)
        self._stale.clear()
        self._gpu = g
        return g


# ------------------------------------------------------------------ frames and the window
class GLFrame:
    """A rendered frame left on the GPU (``to_numpy=False``): the resolved RGBA8 colour texture
    (row 0 = image top) and, if asked for, the label texture, in context ``ctx``. Valid until the
    next draw at the same size."""

    def __init__(self, ctx, color, label, fbo, W: int, H: int) -> None:
        self.ctx = ctx
        self.texture, self.label_texture, self._fbo = color, label, fbo
        self.shape = (H, W, 3)

    def to_numpy(self) -> np.ndarray:
        """(H, W, 3) uint8, row 0 at the top (read as RGB: dropping alpha in numpy would cost more)."""
        H, W, _ = self.shape
        out = np.empty((H, W, 3), np.uint8)
        with current(self.ctx):
            self._fbo.read_into(out, viewport=(0, 0, W, H), components=3, alignment=1)
        return out


class GLWindowImage:
    """Shows :class:`GLFrame` frames with the status panel on top: the frame drawn as a full-window
    quad into ``target`` (default: the window framebuffer of ``ctx``), then the panel's card and text
    layers as alpha-blended textured quads (PIL's ``alpha_composite`` up to rounding); the panel
    layers are uploaded only when they change.

    A frame rendered in ``ctx`` itself is drawn straight from its texture (no host round trip). A
    frame from another context (the renderer's headless context on another GPU, e.g. NVIDIA
    rendering while an integrated GPU drives the display) is read back and uploaded first."""

    def __init__(self, ctx, width: int, height: int, *, target=None) -> None:
        import moderngl

        self.ctx = ctx
        self.W, self.H = int(width), int(height)
        self.target = target
        self._card = self._over = None
        self._card_key = self._over_key = None
        self._box = (0, 0, 0, 0)
        self._img = None   # upload texture for frames from another context
        self.viewport = None  # (x, y, w, h) of the target to fill; None: (0, 0, W, H)
        with current(ctx):
            self._prog = ctx.program(vertex_shader=_src(_VS_QUAD), fragment_shader=_src(_FS_QUAD))
            self._vao = ctx.vertex_array(self._prog, [])
        self._strip = moderngl.TRIANGLE_STRIP

    def set_panel(self, layers) -> None:
        """Panel layers (:class:`~src.rendering.status_panel.PanelLayers`; ``None``: no panel)."""
        if layers is None:
            self._box = (0, 0, 0, 0)
            return
        if layers.card_key != self._card_key or self._card is None or self._card.size != layers.card.shape[1::-1]:
            self._card = self._upload(self._card, layers.card, 4)
            self._card_key = layers.card_key
        if layers.over_key != self._over_key or self._over is None or self._over.size != layers.over.shape[1::-1]:
            self._over = self._upload(self._over, layers.over, 4)
            self._over_key = layers.over_key
        self._box = tuple(int(v) for v in layers.box)

    def _upload(self, tex, a: np.ndarray, comps: int):
        import moderngl

        a = np.ascontiguousarray(a, np.uint8)
        with current(self.ctx):
            if tex is None or tex.size != (a.shape[1], a.shape[0]):
                tex = self.ctx.texture((a.shape[1], a.shape[0]), comps, alignment=1)
                tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            tex.write(a.tobytes(), alignment=1)
        return tex

    def _quad(self, tex, rect) -> None:
        tex.use(0)
        self._prog["u_img"] = 0
        self._prog["u_rect"] = rect
        self._vao.render(vertices=4, mode=self._strip)

    def update(self, frame: GLFrame, *, viewport=None):
        """Draw ``frame`` and the panel into the target (``viewport``: (x, y, w, h) of the target
        to fill, default :attr:`viewport` or the whole W x H, e.g. the framebuffer size of a HiDPI
        window). Returns the target."""
        import moderngl

        if tuple(frame.shape) != (self.H, self.W, 3):
            raise ValueError(f"frame shape {tuple(frame.shape)} does not match the window {(self.H, self.W, 3)}")
        import time

        img = frame.texture
        t0 = time.perf_counter()
        if frame.ctx is not self.ctx:  # another context (GPU): through the host
            img = self._img = self._upload(self._img, frame.to_numpy(), 3)
        self.last_copy_s = time.perf_counter() - t0  # host copy (0 when drawn in the same context)
        ctx = self.ctx
        with current(ctx):
            fbo = self.target if self.target is not None else ctx.screen
            fbo.use()
            ctx.viewport = viewport or self.viewport or (0, 0, self.W, self.H)
            ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
            self._quad(img, (-1.0, -1.0, 1.0, 1.0))
            x0, y0, x1, y1 = self._box
            if x1 > x0 and y1 > y0 and self._card is not None:
                ctx.enable(moderngl.BLEND)
                ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                rect = (2.0 * x0 / self.W - 1.0, 1.0 - 2.0 * y1 / self.H, 2.0 * x1 / self.W - 1.0, 1.0 - 2.0 * y0 / self.H)
                self._quad(self._card, rect)
                self._quad(self._over, rect)
                ctx.disable(moderngl.BLEND)
        return fbo

    def to_numpy(self) -> np.ndarray:
        """The target as (H, W, 3) uint8, row 0 at the top (for checks)."""
        with current(self.ctx):
            fbo = self.target if self.target is not None else self.ctx.screen
            a = np.frombuffer(fbo.read(viewport=(0, 0, self.W, self.H), components=3, alignment=1), np.uint8)
        return np.ascontiguousarray(np.flipud(a.reshape(self.H, self.W, 3)))


# ------------------------------------------------------------------ rasteriser
class _Resources:
    """Programs, shadow map, colour map and frame buffers of one context."""

    def __init__(self, ctx, shadow_res: int, lut: np.ndarray) -> None:
        import moderngl

        self.ctx = ctx
        self.main = ctx.program(vertex_shader=_src(_VS_MAIN), fragment_shader=_src(_FS_MAIN))
        self.sky = ctx.program(vertex_shader=_src(_VS_FULL), fragment_shader=_src(_FS_SKY))
        self.label_resolve = ctx.program(vertex_shader=_src(_VS_FULL), fragment_shader=_src(_FS_LABEL_RESOLVE))
        self.shadow = ctx.program(vertex_shader=_src(_VS_SHADOW), fragment_shader=_src(_FS_SHADOW))
        self.progs = (self.main, self.shadow)
        self.empty_vao = ctx.vertex_array(self.sky, [])
        self.label_vao = ctx.vertex_array(self.label_resolve, [])
        S = int(shadow_res)
        self.smap = ctx.depth_texture((S, S))
        self.smap.compare_func = ""  # raw depth for texelFetch
        self.smap.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.smap_fbo = ctx.framebuffer(depth_attachment=self.smap)
        self.smap_dummy = ctx.depth_texture((1, 1))
        self.smap_dummy.compare_func = ""
        self.white = ctx.texture((1, 1), 3, bytes([255, 255, 255]))
        self.set_colormap(lut)
        self.fb: dict[tuple[int, int, int], dict] = {}

    def set_colormap(self, lut: np.ndarray) -> None:
        import moderngl

        lut = np.asarray(lut, np.float32).reshape(-1, 3)
        self.cmap = self.ctx.texture((len(lut), 1), 3, lut.tobytes(), dtype="f4")
        self.cmap.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.cmap.repeat_x = self.cmap.repeat_y = False
        self.cmap_n = len(lut)

    def buffers(self, W: int, H: int, samples: int) -> dict:
        k = (W, H, samples)
        if k not in self.fb:
            if len(self.fb) > 4:
                for b in self.fb.values():
                    for o in b.values():
                        o.release()
                self.fb.clear()
            ctx = self.ctx
            b = {}
            if samples > 1:
                b["col"] = ctx.renderbuffer((W, H), 4, samples=samples)
                b["lab"] = ctx.texture((W, H), 1, samples=samples, dtype="u1")
                b["dep"] = ctx.depth_renderbuffer((W, H), samples=samples)
                b["fbo"] = ctx.framebuffer([b["col"], b["lab"]], b["dep"])
                b["fbo_col"] = ctx.framebuffer([b["col"]])
                b["rcol"] = ctx.texture((W, H), 4)
                b["rfbo"] = ctx.framebuffer([b["rcol"]])
                b["rlab"] = ctx.texture((W, H), 1, dtype="u1")
                b["rlab_fbo"] = ctx.framebuffer([b["rlab"]])
            else:
                b["rcol"] = ctx.texture((W, H), 4)
                b["rlab"] = ctx.texture((W, H), 1, dtype="u1")
                b["dep"] = ctx.depth_renderbuffer((W, H))
                b["fbo"] = ctx.framebuffer([b["rcol"], b["rlab"]], b["dep"])
            import moderngl

            b["rcol"].filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.fb[k] = b
        return self.fb[k]


class GLRasterizer:
    """Draw calls of one view with OpenGL (see the module docstring); the interface of
    :class:`.raster.Rasterizer` (``mesh``, ``set_colormap``, ``draw_shadow``, ``draw``)."""

    name = "gl"
    param_supersampled = False  # the view parameters carry the pixel intrinsics (MSAA, no supersampling)

    def __init__(self, *, shadow_res: int = 4096, ctx=None) -> None:
        self.shadow_res = int(shadow_res)
        self.ctx = ctx if ctx is not None else headless_context()
        self._lut = np.ones((2, 3), np.float32)
        self._res: dict[int, _Resources] = {}
        self.shadow_valid = False  # the shadow map in the current context is up to date
        self._meshes: "weakref.WeakSet[GLMesh]" = weakref.WeakSet()
        self.background = None  # texture of the scene behind the see-through materials (set while drawing)

    @property
    def res(self) -> _Resources:
        r = self._res.get(id(self.ctx))
        if r is None or r.ctx is not self.ctx:
            r = self._res[id(self.ctx)] = _Resources(self.ctx, self.shadow_res, self._lut)
        return r

    @property
    def max_samples(self) -> int:
        return int(min(self.ctx.max_samples, self.ctx.max_integer_samples))

    def samples_for(self, supersample: int | None) -> int:
        """MSAA samples per pixel: :data:`DEFAULT_SAMPLES` by default, else ``supersample``² (the
        Taichi backend's sample count) rounded down to a power of two (MSAA modes: 9 → 8) and
        capped by the hardware; 1 = no anti-aliasing."""
        n = DEFAULT_SAMPLES if not supersample else int(supersample) ** 2
        n = max(1, min(n, self.max_samples))
        return 1 << (n.bit_length() - 1)

    def set_context(self, ctx) -> None:
        """Draw into another OpenGL context from now on (e.g. the live window's), made current by
        the caller; meshes are uploaded there on their first draw (their buffers in the previous
        context are kept and brought up to date when it is used again)."""
        self.ctx = ctx
        self.shadow_valid = False

    def drop_context(self, ctx) -> None:
        """Forget the objects made in ``ctx`` (e.g. after its window was closed)."""
        self._res.pop(id(ctx), None)
        for m in list(self._meshes):
            g = m._gpus.pop(id(ctx), None)
            if g is not None and m._gpu is g:
                m._gpu = None

    def mesh(self, mesh: TriMesh, **kw) -> GLMesh:
        """A :class:`GLMesh` for this backend (keywords as :class:`.raster.GpuMesh`)."""
        return GLMesh(self, mesh, **kw)

    def particles(self, label: int = 0):
        """A particle-sphere drawable (:class:`.gl_particles.GLParticles`)."""
        from .gl_particles import GLParticles

        return GLParticles(self, label)

    def fluid(self, label: int = 0):
        """A free-surface mesh drawable (:class:`.gl_particles.GLFluid`)."""
        from .gl_particles import GLFluid

        return GLFluid(self, label)

    def set_colormap(self, lut: np.ndarray) -> None:
        self._lut = np.asarray(lut, np.float32).reshape(-1, 3)
        for r in self._res.values():
            with current(r.ctx):
                r.set_colormap(self._lut)

    def window_image(self, width: int, height: int, *, target=None, ctx=None) -> GLWindowImage:
        """Window compositor for :class:`GLFrame` frames in context ``ctx`` (default: the
        rasteriser's), drawing into ``target`` (default: that context's window framebuffer)."""
        return GLWindowImage(self.ctx if ctx is None else ctx, width, height, target=target)

    # --- passes
    @staticmethod
    def _mat3(P, o) -> bytes:
        return np.asarray(P[o:o + 9], np.float32).reshape(3, 3).T.tobytes()  # column-major

    def draw_shadow(self, meshes, P, *, static=(), static_key=None) -> None:
        with current(self.ctx):
            self._draw_shadow(meshes, P, static=static, static_key=static_key)

    def _draw_shadow(self, meshes, P, *, static=(), static_key=None) -> None:
        """Depth image along the key light (``P``: the light rows of the parameter vector);
        see-through meshes cast no shadow. ``static`` meshes are drawn as well (a depth-only pass
        of the whole scene costs well under a millisecond, so nothing is cached here)."""
        import moderngl

        del static_key
        r = self.res
        ctx = self.ctx
        prog = r.shadow
        S = self.shadow_res
        prog["u_L"].write(self._mat3(P, P_L))
        prog["u_Lo"] = tuple(float(x) for x in P[P_LO:P_LO + 3])
        prog["u_sres"] = float(S)
        prog["u_szr"] = SHADOW_Z
        r.smap_fbo.use()
        ctx.viewport = (0, 0, S, S)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        ctx.depth_func = "<"
        r.smap_fbo.clear(depth=1.0)
        for m in list(static) + list(meshes):
            if m.material.flags & FLAG_STIPPLE:
                continue
            if getattr(m, "custom_gl", False):  # particles, fluid surfaces (.gl_particles)
                m.draw_gl_shadow(self, P)
                r.smap_fbo.use()
                continue
            g = m.gpu()
            prog["u_xf"].write(m._xf_bytes)
            g.vao_shadow.render(moderngl.TRIANGLES, vertices=3 * m.nf)
        self.shadow_valid = True

    def _view_uniforms(self, P, W: int, H: int, shadows: bool) -> None:
        r = self.res
        p = r.main
        f = lambda o: tuple(float(x) for x in P[o:o + 3])  # noqa: E731
        R = self._mat3(P, P_R)
        K = (float(P[P_FX]), float(P[P_FY]), float(P[P_CX]), float(P[P_CY]))
        near = float(P[P_NEAR])
        p["u_R"].write(R)
        p["u_t"] = f(P_T)
        p["u_K"] = K
        p["u_size"] = (float(W), float(H))
        p["u_depth"] = ((FAR + near) / (FAR - near), -2.0 * FAR * near / (FAR - near))
        p["u_cam"] = f(P_CAM)
        for name, o in (("u_keyd", P_KEYD), ("u_keyc", P_KEYC), ("u_filld", P_FILLD), ("u_fillc", P_FILLC),
                        ("u_headc", P_HEADC), ("u_amb", P_AMB), ("u_chk1", P_CHK1), ("u_chk2", P_CHK2)):
            p[name] = f(o)
        p["u_keys"] = float(P[P_KEYS])
        p["u_heads"] = float(P[P_HEADS])
        p["u_chk"] = float(P[P_CHK])
        p["u_son"] = int(shadows and P[P_SON] > 0.5)
        p["u_L"].write(self._mat3(P, P_L))
        p["u_Lo"] = f(P_LO)
        p["u_sres"] = float(self.shadow_res)
        p["u_szr"] = SHADOW_Z
        p["u_sbias"] = float(P[P_SBIAS])
        p["u_soff"] = float(P[P_SOFF])
        p["u_spcf"] = float(P[P_SPCF])
        p["u_cmapn"] = float(r.cmap_n)
        p["u_tex"], p["u_cmap"], p["u_smap"] = 0, 1, 2
        s = r.sky
        s["u_R"].write(R)
        s["u_K"] = K
        s["u_skyt"] = f(P_SKYT)
        s["u_skyb"] = f(P_SKYB)
        # the same values for the material programs (.gl_particles)
        vals = {"u_R": R, "u_t": f(P_T), "u_K": K, "u_size": (float(W), float(H)),
                "u_depth": ((FAR + near) / (FAR - near), -2.0 * FAR * near / (FAR - near)), "u_cam": f(P_CAM),
                "u_keys": float(P[P_KEYS]), "u_heads": float(P[P_HEADS]), "u_son": int(shadows and P[P_SON] > 0.5),
                "u_L": self._mat3(P, P_L), "u_Lo": f(P_LO), "u_sres": float(self.shadow_res), "u_szr": SHADOW_Z,
                "u_sbias": float(P[P_SBIAS]), "u_soff": float(P[P_SOFF]), "u_spcf": float(P[P_SPCF]), "u_smap": 2,
                "u_skyt": f(P_SKYT), "u_skyb": f(P_SKYB)}
        for name, o in (("u_keyd", P_KEYD), ("u_keyc", P_KEYC), ("u_filld", P_FILLD), ("u_fillc", P_FILLC),
                        ("u_headc", P_HEADC), ("u_amb", P_AMB)):
            vals[name] = f(o)
        self.view_uniforms = vals

    def _copy_background(self, b: dict, W: int, H: int, samples: int):
        """The colour drawn so far (opaque scene and sky), resolved into a texture that the
        see-through materials sample (clear water refracts it)."""
        import moderngl

        if "bg" not in b:
            b["bg"] = self.ctx.texture((W, H), 4)
            b["bg"].filter = (moderngl.LINEAR, moderngl.LINEAR)
            b["bg"].repeat_x = b["bg"].repeat_y = False
            b["bg_fbo"] = self.ctx.framebuffer([b["bg"]])
            if samples <= 1:
                b["fbo_col"] = self.ctx.framebuffer([b["rcol"]])
        self.ctx.copy_framebuffer(b["bg_fbo"], b["fbo_col"])
        return b["bg"]

    def draw(self, meshes, P, W: int, H: int, samples: int, *, shadows: bool, to_numpy: bool = True,
             labels: bool = True):
        with current(self.ctx):
            return self._draw(meshes, P, W, H, samples, shadows=shadows, to_numpy=to_numpy, labels=labels)

    def _draw(self, meshes, P, W: int, H: int, samples: int, *, shadows: bool, to_numpy: bool = True,
              labels: bool = True):
        """Render ``meshes`` with the view / light parameters ``P`` (pixel intrinsics) at W x H with
        ``samples`` MSAA samples per pixel. Returns (H, W, 3) uint8 and (H, W) int32 labels (``None``
        when ``labels=False``): numpy arrays, or with ``to_numpy=False`` a :class:`GLFrame`."""
        import moderngl

        r = self.res
        ctx = self.ctx
        samples = int(samples)
        b = r.buffers(W, H, samples)
        self._view_uniforms(P, W, H, shadows)
        p = r.main
        b["fbo"].use()
        ctx.viewport = (0, 0, W, H)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        ctx.depth_func = "<"
        b["fbo"].clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        (r.smap if shadows else r.smap_dummy).use(2)
        r.cmap.use(1)
        late = [m for m in meshes if getattr(m, "translucent", False)]  # blended after the sky
        for m in meshes:
            if getattr(m, "custom_gl", False):  # particles, fluid surfaces (.gl_particles)
                if not getattr(m, "translucent", False):
                    m.draw_gl(self, samples, b["fbo"])
                continue
            g = m.gpu()
            mt = m.material
            p["u_xf"].write(m._xf_bytes)
            p["u_flags"] = int(mt.flags)
            stip = bool(mt.flags & FLAG_STIPPLE)
            p["u_stipple"] = (1 if samples > 1 else 2) if stip else 0
            p["u_zbias"] = 0.004 if stip else 0.0
            p["u_spec"] = float(mt.specular)
            p["u_shin"] = float(mt.shininess)
            p["u_label"] = int(mt.label)
            (g.tex if g.tex is not None else r.white).use(0)
            g.vao.render(moderngl.TRIANGLES, vertices=3 * m.nf)
        # sky behind everything: a full-screen triangle at the far plane, colour attachment only
        ctx.depth_func = "<="
        b["fbo"].depth_mask = False
        r.empty_vao.render(moderngl.TRIANGLES, vertices=3)
        b["fbo"].depth_mask = True
        ctx.depth_func = "<"
        self.background = None
        if any(getattr(m, "needs_background", False) for m in late):
            self.background = self._copy_background(b, W, H, samples)
            b["fbo"].use()
        for m in late:
            m.draw_gl(self, samples, b["fbo"])
        if samples > 1:
            ctx.copy_framebuffer(b["rfbo"], b["fbo_col"])
            if labels:
                b["rlab_fbo"].use()
                ctx.disable(moderngl.DEPTH_TEST)
                b["lab"].use(3)
                r.label_resolve["u_lab"] = 3
                r.label_resolve["u_n"] = samples
                r.label_vao.render(moderngl.TRIANGLES, vertices=3)
        frame = GLFrame(ctx, b["rcol"], b["rlab"] if labels else None, b["rfbo"] if samples > 1 else b["fbo"], W, H)
        if not to_numpy:
            return frame, frame.label_texture
        img = frame.to_numpy()
        lab = None
        if labels:
            lab = np.empty((H, W), np.uint8)
            b["rlab"].read_into(lab, alignment=1)
            lab = lab.astype(np.int32)
        return img, lab
