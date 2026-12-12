"""Drawing of the deep-water ROV scene (display only; the physics is not touched). OpenGL 4.1 through moderngl on the project's
headless context (src/rendering/gl_backend.py), own shaders, so that the light transport of deep water can be drawn:

* Light: at 250 m almost no daylight is left (diffuse attenuation of coastal/shelf water K_d about 0.06 1/m in the blue: the
  surface irradiance is down by e^-15); the scene is lit by the vehicle's four lamps (Blue Robotics Lumen: 1500 lm each,
  135 deg beam, at their CAD positions, pointing forward) and by a lamp at the virtual camera (an observer's light; without it
  the vehicle itself would stay dark: its lamps point away from it). A faint blue ambient stands for the residual daylight.
* Water: per colour channel beam attenuation c = (0.33, 0.085, 0.06) 1/m (red, green, blue; pure-water absorption plus
  particle scattering of clear shelf water, the order of Jerlov's oceanic III / coastal 1 types), applied along the lamp ->
  surface -> camera path: radiance ``albedo E cos / pi exp(-c (d_lamp + d_cam))`` with ``E = I(theta) / d_lamp^2``.
* Back-scatter: single scattering of the lamps' light into the camera ray, ray-marched per pixel up to the depth buffer
  (Henyey-Greenstein phase function, g = 0.85, scattering coefficient b = 0.03 1/m): the visible light cones.
* Marine snow: passive particles drawn as small lit points, carried by the simulated current (their positions follow the
  water: integral of the current velocity over time) and sinking at 1 mm/s; wrapped in a box around the camera.
* Propellers: the eight Prop_ parts of the CAD are drawn separately, each turned about its own axis (the CAD propeller's axis
  of symmetry) by the simulated shaft angle. Drawn the way a film camera records them: the image integrates the propeller
  over the exposure of a 180 deg shutter (1/60 s at 30 fps), sampled by up to 32 copies of the blades over that interval
  (one copy per 10 deg of rotation), each weighted 1/N in an accumulation buffer that is composited over the scene behind:
  above about 1200 rpm (the blades sweep their spacing within the exposure) they blur into a translucent disc, at a few
  hundred rpm they are sharp, and in between the image
  strobes as a real camera's would.
* Rendering at twice the output size, averaged 2 x 2 (anti-aliasing), Reinhard tone mapping and display gamma.

World frame of the drawing: z up (x north, y west, z up: ``(x, -y, -z)`` of NED).
"""

from __future__ import annotations

import math

import numpy as np

from ..rendering.scene_renderer import FreeCamera

NED2R = np.diag([1.0, -1.0, -1.0])
C_ATT = (0.33, 0.085, 0.06)
B_SCAT = 0.03
HG_G = 0.85
MAX_LIGHTS = 6

_VS = """
#version 410 core
uniform mat4 u_model;
uniform mat4 u_vp;
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_col;
out vec3 v_p;
out vec3 v_n;
out vec3 v_c;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_p = w.xyz;
    v_n = mat3(u_model) * in_nrm;
    v_c = in_col;
    gl_Position = u_vp * w;
}
"""

_LIGHT_FN = """
uniform int u_nl;
uniform vec3 u_lp[%(ML)d];
uniform vec3 u_ld[%(ML)d];
uniform float u_li[%(ML)d];      // luminous intensity on the axis [cd]
uniform float u_lcos[%(ML)d];    // cos of the half beam angle
uniform vec3 u_cam;
uniform vec3 u_att;
uniform vec3 u_amb;
float beam(int i, vec3 dir) {
    float c = dot(dir, u_ld[i]);
    float e = u_lcos[i];
    // smooth edge over the outer 15 %% of the half angle, cosine-weighted inside (lamp with a reflector)
    float k = smoothstep(e, e + 0.15 * (1.0 - e), c);
    return k * (0.35 + 0.65 * max(c, 0.0));
}
vec3 shade(vec3 p, vec3 n, vec3 alb, float emis) {
    vec3 v = u_cam - p;
    float dc = length(v);
    v /= max(dc, 1e-6);
    if (dot(n, v) < 0.0) n = -n;
    vec3 L = u_amb * alb * (0.6 + 0.4 * n.z);
    for (int i = 0; i < u_nl; ++i) {
        vec3 l = u_lp[i] - p;
        float d = length(l);
        l /= max(d, 1e-6);
        float E = u_li[i] * beam(i, -l) / max(d * d, 0.01) * max(dot(n, l), 0.0);
        vec3 h = normalize(l + v);
        float sp = 0.25 * pow(max(dot(n, h), 0.0), 40.0);
        L += (alb / 3.14159 + sp) * E * exp(-u_att * d);
    }
    L += emis * vec3(400.0);
    return L * exp(-u_att * dc);
}
"""

_FS = """
#version 410 core
in vec3 v_p;
in vec3 v_n;
in vec3 v_c;
uniform float u_emis;
uniform float u_wt;          // 1: opaque; 1/N: one of N exposure samples of a propeller (accumulated additively)
layout(location = 0) out vec4 o_col;
%(LIGHT)s
void main() {
    vec3 n = normalize(v_n);
    o_col = vec4(shade(v_p, n, v_c, u_emis) * u_wt, u_wt);
}
"""

_VS_PTS = """
#version 410 core
uniform mat4 u_vp;
uniform float u_psize;
uniform vec3 u_cam;
in vec3 in_pos;
out vec3 v_p;
void main() {
    v_p = in_pos;
    gl_Position = u_vp * vec4(in_pos, 1.0);
    float d = length(in_pos - u_cam);
    gl_PointSize = clamp(u_psize / max(d, 0.05), 1.0, 6.0);
}
"""

_FS_PTS = """
#version 410 core
in vec3 v_p;
layout(location = 0) out vec4 o_col;
%(LIGHT)s
void main() {
    vec2 q = gl_PointCoord - 0.5;
    if (dot(q, q) > 0.25) discard;
    vec3 v = normalize(u_cam - v_p);
    // a small particle scatters isotropically: its brightness is the irradiance it receives
    vec3 L = vec3(0.0);
    for (int i = 0; i < u_nl; ++i) {
        vec3 l = u_lp[i] - v_p;
        float d = length(l);
        l /= max(d, 1e-6);
        L += 0.08 * u_li[i] * beam(i, -l) / max(d * d, 0.01) * exp(-u_att * d);
    }
    o_col = vec4(L * exp(-u_att * length(u_cam - v_p)), 1.0);
}
"""

_VS_FULL = """
#version 410 core
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
"""

_FS_POST = """
#version 410 core
in vec2 v_uv;
uniform sampler2D u_col;
uniform sampler2D u_dep;
uniform sampler2D u_acc;       // propellers integrated over the exposure: rgb = sum of radiance / N, a = covered fraction
uniform mat4 u_ivp;
uniform float u_far;
uniform float u_b;
uniform float u_g;
uniform float u_expo;
uniform vec3 u_bg;
uniform int u_steps;
layout(location = 0) out vec4 o_col;
%(LIGHT)s
float hg(float c) { float g2 = u_g * u_g; return (1.0 - g2) / (4.0 * 3.14159 * pow(1.0 + g2 - 2.0 * u_g * c, 1.5)); }
void main() {
    float z = texture(u_dep, v_uv).r;
    vec4 a = u_ivp * vec4(2.0 * v_uv - 1.0, 2.0 * z - 1.0, 1.0);
    vec3 pw = a.xyz / a.w;
    vec3 dir = normalize(pw - u_cam);
    float tmax = (z >= 1.0) ? u_far : length(pw - u_cam);
    vec3 surf = (z >= 1.0) ? u_bg : texture(u_col, v_uv).rgb;
    vec4 acc = texture(u_acc, v_uv);
    surf = surf * (1.0 - clamp(acc.a, 0.0, 1.0)) + acc.rgb;
    // single scattering of the lamps along the ray (midpoint rule, steps denser near the camera)
    vec3 S = vec3(0.0);
    float t0 = 0.0;
    // per-pixel jitter of the sample positions (interleaved gradient noise): no banding of the light cones
    float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    for (int k = 0; k < u_steps; ++k) {
        float s1 = (float(k) + jit) / float(u_steps);
        if (k == u_steps - 1) s1 = 1.0;
        float t1 = tmax * s1 * s1;
        float tm = 0.5 * (t0 + t1);
        vec3 x = u_cam + tm * dir;
        for (int i = 0; i < u_nl; ++i) {
            vec3 l = u_lp[i] - x;
            float d = length(l);
            l /= max(d, 1e-6);
            float E = u_li[i] * beam(i, -l) / max(d * d, 0.04);
            S += u_b * hg(dot(-l, -dir)) * E * exp(-u_att * (d + tm)) * (t1 - t0);
        }
        t0 = t1;
    }
    vec3 L = (surf + S) * u_expo;
    L = L / (1.0 + L);
    o_col = vec4(pow(clamp(L, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
"""


def _perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    M = np.zeros((4, 4))
    M[0, 0] = f / aspect
    M[1, 1] = f
    M[2, 2] = (far + near) / (near - far)
    M[2, 3] = 2 * far * near / (near - far)
    M[3, 2] = -1.0
    return M


def _look_at(eye, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def flat_mesh(V, F, colors_face):
    """Unshared vertices (flat normals) from a triangle list with per-face colours."""
    P = V[F].reshape(-1, 3)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    N = np.repeat(n, 3, axis=0)
    C = np.repeat(colors_face, 3, axis=0)
    return P, N, C


def box_tris(c, h):
    c, h = np.asarray(c, float), np.asarray(h, float)
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h + c
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
                  [1, 5, 7], [1, 7, 3]])
    return s, F


def cylinder_tris(c, r, hl, axis, n=32):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([np.cos(th), np.sin(th)], 1) * r
    V = []
    for zz in (-hl, hl):
        for p in ring:
            v = np.zeros(3)
            ax = [0, 1, 2]
            ax.remove(axis)
            v[ax[0]], v[ax[1]], v[axis] = p[0], p[1], zz
            V.append(v)
    V = np.array(V) + np.asarray(c, float)
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i]]
    cb = len(V)
    V = np.vstack([V, np.asarray(c, float) + np.eye(3)[axis] * -hl, np.asarray(c, float) + np.eye(3)[axis] * hl])
    for i in range(n):
        j = (i + 1) % n
        F += [[cb, j, i], [cb + 1, n + i, n + j]]
    return V, np.array(F)


def tube_mesh(P, r, n=8):
    """Triangle tube along a polyline P (k, 3) of radius r."""
    k = len(P)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    a = np.where(np.abs(T[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    U = np.cross(T, a)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    W = np.cross(T, U)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    N = (np.cos(th)[None, :, None] * U[:, None, :] + np.sin(th)[None, :, None] * W[:, None, :])
    V = (P[:, None, :] + r * N).reshape(-1, 3)
    N = N.reshape(-1, 3)
    F = []
    for i in range(k - 1):
        for j in range(n):
            a0, a1 = i * n + j, i * n + (j + 1) % n
            b0, b1 = a0 + n, a1 + n
            F += [[a0, a1, b1], [a0, b1, b0]]
    return V, N, np.array(F)


def catmull_rom(P, m=6):
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for t in np.linspace(0, 1, m, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-1])
    return np.array(out)


class FollowCam:
    """Third-person camera behind and above the vehicle, looking past it in its heading (exponential smoothing of position and
    heading: no jumps)."""

    def __init__(self, x0, psi0, back=2.1, up=0.75, side=0.6, tau=1.6, fovy=58.0):
        self.back, self.up, self.side, self.tau, self.fovy = back, up, side, tau, fovy
        self.x = np.asarray(x0, float).copy()
        self.psi = float(psi0)

    def update(self, x_r, psi_r, dt):
        a = 1.0 - math.exp(-dt / self.tau)
        self.x += a * (np.asarray(x_r, float) - self.x)
        d = (psi_r - self.psi + math.pi) % (2 * math.pi) - math.pi
        self.psi += a * d
        f = np.array([math.cos(self.psi), math.sin(self.psi), 0.0])
        s = np.array([-f[1], f[0], 0.0])
        eye = self.x - self.back * f + self.up * np.array([0, 0, 1.0]) + self.side * s
        target = self.x + 1.2 * f - np.array([0, 0, 0.25])
        return eye, target


class DeepRenderer:
    def __init__(self, rov_V, rov_F, rov_col, lamps_b, static_meshes, W=1920, H=1080, ss=2, n_snow=25000, seed=3, ctx=None,
                 props=None, shutter=1.0 / 60.0):
        """``rov_V``/``rov_F``/``rov_col``: vehicle mesh in the body frame (NED body axes) with per-face colours, without the
        propellers; ``lamps_b``: list of (position, direction) of the vehicle's lamps in the body frame; ``static_meshes``: list of
        (V, F, face colours) in NED; ``props``: list of (V, F, face colours, hub centre, unit axis, hand) of the propellers in the
        body frame (drawn turned by the shaft angle, integrated over the ``shutter`` time)."""
        import moderngl

        from ..rendering.gl_backend import headless_context

        self.mgl = moderngl
        self.ctx = ctx or headless_context()
        ctx = self.ctx
        self.W, self.H, self.ss = W, H, ss
        light = _LIGHT_FN % {"ML": MAX_LIGHTS}
        self.prog = ctx.program(vertex_shader=_VS, fragment_shader=_FS % {"LIGHT": light})
        self.pprog = ctx.program(vertex_shader=_VS_PTS, fragment_shader=_FS_PTS % {"LIGHT": light})
        self.post = ctx.program(vertex_shader=_VS_FULL, fragment_shader=_FS_POST % {"LIGHT": light})
        self.empty = ctx.vertex_array(self.post, [])
        Wr, Hr = W * ss, H * ss
        self.col = ctx.texture((Wr, Hr), 4, dtype="f2")
        self.dep = ctx.depth_texture((Wr, Hr))
        self.fbo = ctx.framebuffer(color_attachments=[self.col], depth_attachment=self.dep)
        self.out = ctx.texture((Wr, Hr), 4)
        self.fbo_out = ctx.framebuffer(color_attachments=[self.out])
        self.acc = ctx.texture((Wr, Hr), 4, dtype="f2")
        self.fbo_acc = ctx.framebuffer(color_attachments=[self.acc], depth_attachment=self.dep)
        self.fbo_acc_clear = ctx.framebuffer(color_attachments=[self.acc])     # clears the colour only (keeps the scene depth)
        self.shutter = float(shutter)
        self.props = []
        for V, F, col, c, a, h in (props or []):
            P, N, C = flat_mesh(np.asarray(V, float) - np.asarray(c, float), F, col)
            self.props.append((self._vao(P, N, C), np.asarray(c, float), np.asarray(a, float) / np.linalg.norm(a), float(h)))
        # vehicle: flat-shaded CAD (it is finely tessellated already); body frame -> render frame per frame
        P, N, C = flat_mesh(rov_V, rov_F, rov_col)
        self.rov = self._vao(P, N, C)
        self.statics = []
        for V, F, col in static_meshes:
            P, N, C = flat_mesh(V @ NED2R.T, F, col)
            self.statics.append(self._vao(P, N, C))
        self.lamps_b = [(np.asarray(p, float), np.asarray(d, float) / np.linalg.norm(d)) for p, d in lamps_b]
        rng = np.random.default_rng(seed)
        self.snow_box = 14.0
        self.snow0 = rng.uniform(0, self.snow_box, (n_snow, 3))
        self.snow_buf = ctx.buffer(reserve=n_snow * 12)
        self.snow_vao = ctx.vertex_array(self.pprog, [(self.snow_buf, "3f", "in_pos")])
        self.tether_vao = None
        self.tether_buf = None
        self.far = 60.0

    def _vao(self, P, N, C):
        ctx = self.ctx
        data = np.hstack([P, N, C]).astype("f4")
        buf = ctx.buffer(data.tobytes())
        return ctx.vertex_array(self.prog, [(buf, "3f 3f 3f", "in_pos", "in_nrm", "in_col")]), len(P)

    def _set_lights(self, prog, lights, cam):
        n = len(lights)
        lp = np.zeros((MAX_LIGHTS, 3)); ld = np.zeros((MAX_LIGHTS, 3)); li = np.zeros(MAX_LIGHTS); lc = np.ones(MAX_LIGHTS)
        for i, (p, d, I, half) in enumerate(lights):
            lp[i], ld[i], li[i], lc[i] = p, d, I, math.cos(math.radians(half))
        prog["u_nl"].value = n
        prog["u_lp"].write(lp.astype("f4").tobytes())
        prog["u_ld"].write(ld.astype("f4").tobytes())
        prog["u_li"].write(li.astype("f4").tobytes())
        prog["u_lcos"].write(lc.astype("f4").tobytes())
        prog["u_cam"].value = tuple(map(float, cam))
        prog["u_att"].value = C_ATT
        try:
            prog["u_amb"].value = (0.0004, 0.0012, 0.0030)
        except KeyError:
            pass

    def exposure_samples(self, angle, omega):
        """Shaft angles of the exposure samples: centred on the frame time, spread over the shutter, one per 10 deg (1 to 32)."""
        sweep = abs(float(omega)) * self.shutter
        n = int(np.clip(math.ceil(sweep / math.radians(10.0)), 1, 32))
        return float(angle) + float(omega) * self.shutter * ((np.arange(n) + 0.5) / n - 0.5)

    def render(self, p_ned, R_ned, tether_ned, snow_shift_ned, eye, target, lamps_on=True, exposure=0.035, prop_angle=None,
               prop_omega=None):
        ctx = self.ctx
        Wr, Hr = self.W * self.ss, self.H * self.ss
        pr = NED2R @ p_ned
        Rr = NED2R @ R_ned            # body (NED axes) -> render
        model = np.eye(4)
        model[:3, :3] = Rr
        model[:3, 3] = pr
        V = _look_at(np.asarray(eye, float), target)
        Pm = _perspective(self.fovy, Wr / Hr, 0.05, self.far)
        VP = Pm @ V
        lights = []
        if lamps_on:
            # Blue Robotics Lumen: 1500 lm, 135 deg beam -> on-axis intensity about 1500 / (solid angle 3.9 sr) ~ 390 cd
            for pb, db in self.lamps_b:
                lights.append((pr + Rr @ pb, Rr @ db, 390.0, 67.5))
        # the observer's lamp: 1 m above and 0.7 m to the left of the camera (lamps are kept off the camera axis to limit
        # back-scatter, as on any underwater camera rig), aimed at the look-at point
        f = np.asarray(target, float) - eye
        f /= np.linalg.norm(f)
        sx = np.cross(f, [0.0, 0.0, 1.0])
        sx /= max(np.linalg.norm(sx), 1e-9)
        lp = np.asarray(eye, float) + np.array([0.0, 0.0, 1.0]) - 0.7 * sx
        ldir = np.asarray(target, float) - lp
        lights.append((lp, ldir / np.linalg.norm(ldir), 300.0, 55.0))
        self.fbo.use()
        ctx.viewport = (0, 0, Wr, Hr)
        ctx.enable(self.mgl.DEPTH_TEST)
        ctx.disable(self.mgl.CULL_FACE)
        self.fbo.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self._set_lights(self.prog, lights, eye)
        self.prog["u_vp"].write(VP.T.astype("f4").tobytes())
        self.prog["u_emis"].value = 0.0
        self.prog["u_wt"].value = 1.0
        self.prog["u_model"].write(np.eye(4, dtype="f4").T.tobytes())
        for vao, n in self.statics:
            vao.render(self.mgl.TRIANGLES)
        if tether_ned is not None:
            P = catmull_rom(np.asarray(tether_ned, float) @ NED2R.T, 4)
            Vt, Nt, Ft = tube_mesh(P, 0.0038, 8)
            Pt = Vt[Ft].reshape(-1, 3)
            Nn = Nt[Ft].reshape(-1, 3)
            C = np.tile([0.85, 0.75, 0.15], (len(Pt), 1))        # yellow tether jacket
            data = np.hstack([Pt, Nn, C]).astype("f4").tobytes()
            if self.tether_buf is None or self.tether_buf.size != len(data):
                self.tether_buf = ctx.buffer(data)
                self.tether_vao = ctx.vertex_array(self.prog, [(self.tether_buf, "3f 3f 3f", "in_pos", "in_nrm", "in_col")])
            else:
                self.tether_buf.write(data)
            self.tether_vao.render(self.mgl.TRIANGLES)
        self.prog["u_model"].write(model.T.astype("f4").tobytes())
        self.rov[0].render(self.mgl.TRIANGLES)
        # propellers: exposure samples accumulated additively (depth-tested against the scene, not written)
        self.fbo_acc_clear.clear(0.0, 0.0, 0.0, 0.0)
        self.fbo_acc.use()
        if self.props:
            ctx.enable(self.mgl.BLEND)
            ctx.blend_func = (self.mgl.ONE, self.mgl.ONE)
            self.fbo_acc.depth_mask = False
            ang = np.zeros(len(self.props)) if prop_angle is None else np.asarray(prop_angle, float)
            om = np.zeros(len(self.props)) if prop_omega is None else np.asarray(prop_omega, float)
            for i, ((vao, n), c, a, h) in enumerate(self.props):
                th = self.exposure_samples(ang[i], om[i])
                self.prog["u_wt"].value = 1.0 / len(th)
                K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                for t_ in th:
                    Rp = np.eye(3) + math.sin(h * t_) * K + (1 - math.cos(h * t_)) * (K @ K)
                    Mp = np.eye(4)
                    Mp[:3, :3] = Rr @ Rp
                    Mp[:3, 3] = pr + Rr @ c
                    self.prog["u_model"].write(Mp.T.astype("f4").tobytes())
                    vao.render(self.mgl.TRIANGLES)
            self.fbo_acc.depth_mask = True
            ctx.disable(self.mgl.BLEND)
            self.prog["u_wt"].value = 1.0
        self.fbo.use()
        # marine snow: positions carried by the water, wrapped into a box centred on the camera
        Bx = self.snow_box
        shift = NED2R @ np.asarray(snow_shift_ned, float)
        S = (self.snow0 + shift - (np.asarray(eye) - Bx / 2)) % Bx + (np.asarray(eye) - Bx / 2)
        self.snow_buf.write(S.astype("f4").tobytes())
        ctx.enable(self.mgl.PROGRAM_POINT_SIZE)
        self._set_lights(self.pprog, lights, eye)
        self.pprog["u_vp"].write(VP.T.astype("f4").tobytes())
        self.pprog["u_psize"].value = 3.0 * self.ss
        self.snow_vao.render(self.mgl.POINTS)
        # post: back-scatter, tone mapping
        self.fbo_out.use()
        ctx.disable(self.mgl.DEPTH_TEST)
        self.col.use(0)
        self.dep.use(1)
        self.acc.use(2)
        self.post["u_col"].value = 0
        self.post["u_dep"].value = 1
        self.post["u_acc"].value = 2
        self.post["u_ivp"].write(np.linalg.inv(VP).T.astype("f4").tobytes())
        self.post["u_far"].value = self.far
        self.post["u_b"].value = B_SCAT
        self.post["u_g"].value = HG_G
        self.post["u_expo"].value = exposure
        self.post["u_bg"].value = (0.0, 0.0, 0.0)
        self.post["u_steps"].value = 32
        self._set_lights(self.post, lights, eye)
        self.empty.render(self.mgl.TRIANGLES, vertices=3)
        img = np.frombuffer(self.out.read(), dtype=np.uint8).reshape(Hr, Wr, 4)[::-1, :, :3]
        s = self.ss
        img = img.reshape(self.H, s, self.W, s, 3).astype(np.uint16).mean(axis=(1, 3)).astype(np.uint8)
        return img

    fovy = 58.0


def site_meshes(seabed_z, tree_boxes, tree_cyls, clump, size=70.0, spacing=0.5, seed=11):
    """Static meshes of the site in NED: sea floor (flat, sediment colour with grain-scale variation, drawing only), the generic
    tree (painted yellow, grey valve blocks), the clump weight with its lift wire up to the edge of view (the wire is drawn
    straight: it is not simulated)."""
    rng = np.random.default_rng(seed)
    n = int(size / spacing)
    xs = np.linspace(-size / 2, size / 2, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel(), np.full(X.size, seabed_z)], 1)
    i = np.arange(n)[:, None] * (n + 1) + np.arange(n)[None, :]
    F = np.concatenate([np.stack([i, i + n + 1, i + n + 2], -1).reshape(-1, 3), np.stack([i, i + n + 2, i + 1], -1).reshape(-1, 3)])
    base = np.array([0.42, 0.40, 0.35])
    cxy = V[F].mean(axis=1)[:, :2]
    k = rng.normal(size=(12, 2)) * 0.6
    ph = rng.uniform(0, 2 * np.pi, 12)
    smooth = np.sin(cxy @ k.T + ph).mean(axis=1)            # patches of a few metres
    col = base * (0.85 + 0.25 * smooth[:, None] + 0.06 * rng.random((len(F), 1)))
    out = [(V, F, col)]
    for k, (c, h) in enumerate(tree_boxes):
        Vb, Fb = box_tris(c, h)
        rgb = [0.85, 0.62, 0.10] if k in (0, 1) else [0.55, 0.56, 0.58]
        out.append((Vb, Fb, np.tile(rgb, (len(Fb), 1))))
    for k, (c, r, hl, ax) in enumerate(tree_cyls):
        Vc, Fc = cylinder_tris(c, r, hl, ax)
        rgb = [0.30, 0.30, 0.32] if k in (1, 2) else [0.85, 0.62, 0.10]
        out.append((Vc, Fc, np.tile(rgb, (len(Fc), 1))))
    Vb, Fb = box_tris(clump, (0.35, 0.35, 0.3))
    out.append((Vb, Fb, np.tile([0.25, 0.25, 0.27], (len(Fb), 1))))
    Vw, Fw = cylinder_tris(np.asarray(clump) - np.array([0, 0, 0.3 + 25.0]), 0.008, 25.0, 2, n=8)
    out.append((Vw, Fw, np.tile([0.5, 0.5, 0.5], (len(Fw), 1))))
    return out
