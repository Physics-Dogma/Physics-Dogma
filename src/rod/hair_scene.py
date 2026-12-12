"""Hair scene: the dynamic Panda holds a hair tress by its clamp, lifts it, swings it sideways and holds it still while
the hair settles.

**Tress.** ``n_fibres`` human hair fibres (:func:`src.rod.materials.hair_params`: 70 um, E 3.5 GPa, G 1.0 GPa,
1300 kg/m^3) of ``length`` below the clamp, glued in two rows across the clamp's lower face (a cosmetic-science tress
is the same arrangement with far more fibres: a 2 g, 0.15 to 0.2 m tress has about 1500 to 2500 fibres; this one has
``n_fibres``, each a real fibre, not a "guide hair" standing for many). Straight variant: stress-free straight fibres.
Curly variant: the stress-free shape of every fibre is a helix (radius ``curl_radius``, pitch ``curl_pitch``, the
same phase for all fibres: a clump of aligned curls, so the fibres do not start inside each other), i.e. natural
curvature and natural torsion (the super-helix description of curly hair of Bertails et al., ACM TOG 25(3), 2006);
the values are an assumption of the scene. Each fibre's root (first two nodes and first twist) is clamped.
Long variant (``"long"``): a shoulder-length tress of fibres that differ from each other, as real fibres do (all values
and sources in ``examples/p_hair/README.md``): seeded random per-fibre length (an uneven cut), diameter (a spread within
one head) and a small natural curvature in a random plane (type I "straight" hair is not perfectly straight), roots
spread over a bundle cross-section of the clamp's lower face (seeded random with a minimum spacing) so that the fibres
touch; the clamp moves the tress side to side and stops, then holds while the tress settles.

**Clamp.** An aluminium bar (40 x 8 x 30 mm, 2700 kg/m^3: 26 g; ASSUMPTION, a tress clamp) held between the Panda's
pads; it is a rigid payload of the hand (the friction capacity of the pads, 2 mu F = 30 N at 30 N per finger, is three
orders of magnitude above the clamp's and the hair's inertial and weight loads, which the run logs), so the clamp
moves with the hand. The fibres' force on the clamp goes back to the arm (:mod:`src.rod.arm_scene`, lagged one step).

**Physics per 1 ms:** the arm step (computed torque, Panda limits) with the hair's wrench of the last step, then the
hair step (all fibres in one implicit Euler step with fibre-fibre contact and friction, air drag) with the roots at the
clamp's new pose. Before the scene the tress settles under gravity for ``preroll`` s with the clamp still.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..grasp.panda_pads import PandaPads
from ..robot.coupling import DynamicPanda
from ..robot.dynamics import panda_tree, with_payload
from .arm_scene import CartesianPlan, Keyframe, pad_midpoint_offset, plan_reference
from .forces import ContactParams
from .materials import AIR, HAIR_MU, hair_params
from .native import make_rod_system
from .system import Clamp, NewtonSettings, RodParams

AL_DENSITY = 2700.0     # [kg/m^3] aluminium


@dataclass
class HairSettings:
    variant: str = "straight"      # "straight" | "curly" | "long"
    n_fibres: int = 32
    length: float = 0.15           # [m] below the clamp
    edges_straight: int = 40       # 3.8 mm edges
    edges_curly: int = 60          # 2.5 mm edges: about 20 per turn of the curl
    curl_radius: float = 7.5e-3    # [m] ASSUMPTION (scene choice)
    curl_pitch: float = 20e-3      # [m] ASSUMPTION (scene choice)
    clamp_size: tuple = (0.040, 0.008, 0.030)   # [m] x (across the tress), y (jaw axis), z (along the hair)
    clamp_below: float = 0.006     # [m] clamp centre below the pad centres (its lower 9 mm below the pads)
    root_width: float = 0.030      # [m] width of the rows of roots
    row_gap: float = 0.002         # [m] distance of the two rows
    k_rod: float = 2.0             # [N/m] fibre-fibre penalty per edge pair (fibre weight 7.4e-6 N: 3.7 um)
    delta_s: float = 5e-7          # [m]
    nu: float = 1e-3               # [m/s]
    skin: float = 3e-4             # [m] Verlet skin (cost only)
    dt: float = 1e-3
    preroll: float = 2.0           # [s] settling of the tress before the scene
    t_end: float = 11.0
    fps_states: float = 60.0
    swing_amp: float = 0.06        # [m]
    swing_freq: float = 1.2        # [Hz]
    native: bool | None = None
    substeps: int = 1              # hair steps per 1 ms arm step (a power of two)
    scheme: str = "euler"          # time integrator of the rods
    threads: int = 0               # OpenMP threads of the rod engine (0: default_threads())
    # long variant (sources in examples/p_hair/README.md)
    seed: int = 20261123           # per-fibre random values (lengths, diameters, curvatures, roots)
    long_length: float = 0.30      # [m] longest fibre below the clamp (shoulder length; ASSUMPTION, scene choice)
    cut_spread: float = 0.04       # [m] fibre lengths uniform in [long_length - cut_spread, long_length] (ASSUMPTION)
    edges_long: int = 60           # edges per fibre (5 mm or less)
    d_mean: float = 70e-6          # [m] fibre diameter: normal(d_mean, d_sd) clipped to [d_min, d_max]
    d_sd: float = 7e-6
    d_min: float = 55e-6
    d_max: float = 85e-6
    kappa_range: tuple = (1.0, 6.0)  # [1/m] natural curvature, uniform (curve diameter 0.33 to 2 m: Loussouarn type I)
    bundle_size: tuple = (0.016, 0.004)   # [m] root area on the clamp's lower face: x (across) by y (jaw axis)
    root_min_gap: float = 0.5e-3   # [m] smallest root spacing (centre to centre)
    long_swing_amp: float = 0.07   # [m] side-to-side amplitude of the clamp
    long_swing_freq: float = 1.1   # [Hz] near the tress's first pendulum mode
    long_swing_cycles: int = 4
    long_ramp: float = 0.4         # [s] quintic ramp of the amplitude at the start and at the stop
    # GPU solver (src/rod/hair_gpu.py; sources and choice in examples/p_hair/research.md section 8)
    engine: str = "cpu"            # "cpu": the reference engine (C++ or Python); "gpu": Warp, block Jacobi Newton sweeps
    gpu_substeps: int = 16         # implicit Euler substeps per 1 ms step on the GPU (research.md 8.5, 8.6)
    gpu_sweeps: int = 1            # sweeps per substep (fixed; failing steps are repeated with more, see GpuHairRods.step)
    gpu_diag: bool = False         # book the residual and the work of drag and contact after every substep (validation)
    preroll_ramp: float = 0.5      # [s] GPU pre-roll: natural curvature ramped from zero over this time (then the rest)


PHASES = ("hold", "lift", "swing", "settle", "lower")


class HairScene:
    def __init__(self, s: HairSettings | None = None) -> None:
        self.s = s = s or HairSettings()
        self.par = par = hair_params()
        self.hand_offset = pad_midpoint_offset()            # clamp centre on the hand's approach axis
        self.pads = PandaPads()
        n = {"curly": s.edges_curly, "long": s.edges_long}.get(s.variant, s.edges_straight)
        self.n_edges = n
        cx, cy, cz = s.clamp_size
        rods, self.roots = [], []
        if s.variant == "long":
            self._long_fibres()
        else:
            nrow = s.n_fibres // 2
            for f in range(s.n_fibres):
                row, k = f % 2, f // 2
                # root on the clamp's lower face, clamp frame = hand frame (z along the hair, y the jaw axis)
                root = np.array([-0.5 * s.root_width + s.root_width * k / max(1, nrow - 1), (row - 0.5) * s.row_gap, 0.5 * cz])
                self.roots.append(root)
            self.lengths = np.full(s.n_fibres, s.length)
            self.fibre_par = [par] * s.n_fibres
            self.kappa = np.zeros(s.n_fibres)
            self.curv_angle = np.zeros(s.n_fibres)
        self.R0, self.p0 = None, None
        self.cp = ContactParams(n_quad=4, delta_s=s.delta_s, nu=s.nu, k_rod=s.k_rod, mu_rod=HAIR_MU, self_skip=1, skin=s.skin)
        self.rod_specs = []
        for f, root in enumerate(self.roots):
            self.rod_specs.append(self._fibre_local(f, root, n))
        self.t = 0.0
        self.log = {k: [] for k in ("t", "phase", "clamp_F", "clamp_T", "iters", "n_rr", "pen_rr", "tip_spread", "hand_p")}

    def _long_fibres(self) -> None:
        """Per-fibre values of the long variant (seeded): roots, lengths, diameters, natural curvatures."""
        s = self.s
        rng = np.random.default_rng(s.seed)
        cz = s.clamp_size[2]
        bx, by = s.bundle_size
        roots, tries = [], 0
        while len(roots) < s.n_fibres:              # random sequential placement with a minimum spacing
            tries += 1
            if tries > 200000:
                raise ValueError(f"{s.n_fibres} roots do not fit in {bx} x {by} m at {s.root_min_gap} m spacing")
            p = np.array([(rng.random() - 0.5) * bx, (rng.random() - 0.5) * by])
            if all(np.hypot(*(p - q)) >= s.root_min_gap for q in roots):
                roots.append(p)
        self.roots = [np.array([p[0], p[1], 0.5 * cz]) for p in roots]
        self.lengths = s.long_length - s.cut_spread * rng.random(s.n_fibres)
        d = np.clip(rng.normal(s.d_mean, s.d_sd, s.n_fibres), s.d_min, s.d_max)
        base = self.par
        self.fibre_par = [RodParams(radius=0.5 * dk, E=base.E, G=base.G, rho=base.rho) for dk in d]
        self.kappa = rng.uniform(*s.kappa_range, s.n_fibres)
        self.curv_angle = rng.uniform(0.0, 2 * np.pi, s.n_fibres)

    def _fibre_local(self, f, root, n):
        """Nodes (in the clamp frame) and the rest shape of one fibre; the clamped first edge starts at the root."""
        s = self.s
        L = self.lengths[f]
        l = L / n
        sv = l * np.arange(n + 1)
        if s.variant == "long":
            # rest shape: a planar arc of curvature kappa bending towards (cos a, sin a, 0), starting along +z (down);
            # the start shape is straight with the arc's chord lengths (no initial stretch); the pre-roll lets
            # every fibre take its hanging shape
            kap, a = self.kappa[f], self.curv_angle[f]
            nrm = np.array([np.cos(a), np.sin(a), 0.0])
            X = (1.0 - np.cos(kap * sv))[:, None] / kap * nrm + (np.sin(kap * sv) / kap)[:, None] * np.array([0.0, 0.0, 1.0])
            chord = np.linalg.norm(np.diff(X, axis=0), axis=1)
            Z = np.concatenate([[0.0], np.cumsum(chord)])
            Xs = np.stack([np.zeros(n + 1), np.zeros(n + 1), Z], 1)
            return root + Xs, (X, nrm), nrm
        if s.variant == "curly":
            R, c = s.curl_radius, s.curl_pitch / (2 * np.pi)
            a = np.sqrt(R * R + c * c)
            u = sv / a
            X = np.stack([R * np.cos(u) - R, R * np.sin(u), c * u], 1)
            d1 = np.array([1.0, 0.0, 0.0])                  # towards the helix axis at the root: the curvature normal
            return root + X, (X, d1), d1
        X = np.stack([np.zeros(n + 1), np.zeros(n + 1), sv], 1)
        return root + X, None, np.array([1.0, 0.0, 0.0])

    # ------------------------------------------------------------ setup
    def build(self, R_clamp, p_clamp) -> None:
        """Rods in the world with the clamp at ``(R_clamp, p_clamp)`` (clamp centre)."""
        rods = []
        for (nodes, rest, d1), par in zip(self.rod_specs, self.fibre_par):
            Xw = p_clamp + nodes @ R_clamp.T
            if rest is not None:
                rest = (rest[0], rest[1])
            rods.append((Xw, par, R_clamp @ d1, rest))
        nw = NewtonSettings(min_cut=int(round(np.log2(self.s.substeps))))
        if self.s.engine == "gpu":
            from .hair_gpu import GpuHairRods

            self.rods = GpuHairRods(rods, air=AIR, contact=self.cp, newton=nw, substeps=self.s.gpu_substeps,
                                    sweeps=self.s.gpu_sweeps, diag=self.s.gpu_diag)
        else:
            self.rods = make_rod_system(rods, air=AIR, contact=self.cp, newton=nw, native=self.s.native,
                                        threads=self.s.threads)
        for k, (nodes, rest, d1) in enumerate(self.rod_specs):
            self.rods.add_clamp(Clamp(k, nodes[:2], d1, R_clamp, p_clamp))

    def clamp_payload(self) -> dict:
        cx, cy, cz = self.s.clamp_size
        m = AL_DENSITY * cx * cy * cz
        I = m / 12.0 * np.diag([cy * cy + cz * cz, cx * cx + cz * cz, cx * cx + cy * cy])
        return {"mass": m, "I": I}

    def hair_weight(self) -> float:
        """Weight of the hair below the clamp [N] (every fibre's rho A times its length)."""
        return float(sum(r["rhoA"] * L for r, L in zip(self.rods.rods, self.lengths)) * 9.80665)

    def settle(self) -> None:
        gpu = self.s.engine == "gpu"
        n_ramp = int(round(self.s.preroll_ramp / self.s.dt)) if gpu else 0
        if gpu:      # the pre-roll (the start state of the scene) with more sweeps, and the natural curvature ramped up
            sw = self.rods.sweeps        # from zero (quasi-static loading of the rest shape): released at once from
            self.rods.sweeps = max(sw, 8)    # the combed straight start, dense fibres spring into their curves and pile up
        for k in range(int(round(self.s.preroll / self.s.dt))):
            if k <= n_ramp and n_ramp > 0:
                a = min(1.0, k / n_ramp)
                self.rods.set_curvature_scale(a * a * (3.0 - 2.0 * a))
            self.rods.step(self.s.dt)
        if gpu:
            self.rods.sweeps = sw
            self.rods.set_curvature_scale(1.0)
        self.rods.t = 0.0
        if hasattr(self.rods, "eng"):
            self.rods.eng.t = 0.0

    def plan(self) -> None:
        s = self.s
        P = lambda x, y, z: np.array([x, y, z], float)  # noqa: E731
        p0 = P(0.45, 0.0, 0.42)
        p1 = P(0.45, 0.0, 0.52)
        long = s.variant == "long"
        A, f = (s.long_swing_amp, s.long_swing_freq) if long else (s.swing_amp, s.swing_freq)
        T0, T1, T3, T4 = 1.0, 2.5, 9.5, 11.0
        T2 = T1 + (s.long_swing_cycles if long else 4) / f
        keys = [Keyframe(0.0, p0), Keyframe(T0, p0), Keyframe(T1, p1), Keyframe(T3, p1), Keyframe(T4, P(0.45, 0.0, 0.47))]

        def envelope(t):
            if not long:
                u = (t - T1) / (T2 - T1)
                return np.sin(np.pi * u) ** 2              # smooth envelope: zero velocity and acceleration at both ends
            # long: quintic ramps (zero velocity and acceleration at their ends) up after T1 and down before T2, full
            # amplitude in between: swings, then a short stop
            u = min((t - T1) / s.long_ramp, (T2 - t) / s.long_ramp, 1.0)
            return u ** 3 * (10 - 15 * u + 6 * u * u)

        def extra(t):
            if t <= T1 or t >= T2:
                return np.zeros(3)
            return np.array([0.0, A * envelope(t) * np.sin(2 * np.pi * f * (t - T1)), 0.0])

        self.phase_times = [(0.0, "hold"), (T0, "lift"), (T1, "swing"), (T2, "settle"), (T3, "lower")]
        self.cplan = CartesianPlan(keys, extra)
        t0 = time.perf_counter()
        self.traj, self.ts_ref, self.Q_ref, self.ik_err = plan_reference(self.cplan, s.t_end)
        self.plan_wall = time.perf_counter() - t0
        # arm with the clamp as a payload of the hand's tree body (plant and controller model)
        tree = panda_tree()
        pl = self.clamp_payload()
        host, Ra, pa = tree.attach["hand"]
        com_host = Ra @ np.array([0.0, 0.0, self.hand_offset + s.clamp_below]) + pa
        tree_pl = with_payload(tree, host, pl["mass"], com_host, Ra @ pl["I"] @ Ra.T)
        s_hold = self.pads.joint_for_gap(self.s.clamp_size[1])
        self.robot = DynamicPanda(self.Q_ref[0], s_hold, dt=s.dt, tree=tree_pl, ctrl_tree=tree_pl,
                                  pad_center_local=self.pads.center_local)
        self.robot.ctrl.grip_mode = "position"
        self.s_hold = s_hold
        R, p = self.clamp_pose()
        self.build(R, p)
        self.W = (np.zeros(3), np.zeros(3))

    def clamp_pose(self, z=None):
        Rh, ph = self.robot.body_pose("hand", z)
        return Rh, ph + (self.hand_offset + self.s.clamp_below) * Rh[:, 2]

    def phase(self, t: float) -> str:
        name = self.phase_times[0][1]
        for t0, nm in self.phase_times:
            if t >= t0:
                name = nm
        return name

    # ------------------------------------------------------------ one torque period
    def step(self) -> dict:
        s, R = self.s, self.robot
        q, qd, qdd = self.traj(self.t)
        tau, M, h = R.control((q, qd, qdd, self.s_hold, 0.0))
        Rc, pc = self.clamp_pose()
        Jv, Jw = R.jacobians([("hand", pc)])[0]
        F, T = self.W
        Q = Jv.T @ F + Jw.T @ T
        z1, zd1 = R.advance(tau, M, h, Q)
        R.commit(z1, zd1, tau)
        Rc1, pc1 = self.clamp_pose()
        self.rods.set_all_clamp_poses(Rc1, pc1)
        info = self.rods.step(s.dt)
        Fs = sum(w[0] for w in info["clamp_wrench"])
        Ts = sum(w[1] for w in info["clamp_wrench"])
        self.W = (np.asarray(Fs, float), np.asarray(Ts, float))
        self.t += s.dt
        return info

    def record_log(self, info) -> None:
        L = self.log
        L["t"].append(self.t)
        L["phase"].append(self.phase(self.t))
        L["clamp_F"].append(self.W[0].tolist())
        L["clamp_T"].append(self.W[1].tolist())
        L["iters"].append(int(info["iters"]))
        L["n_rr"].append(int(info["stats"]["n_rr"]))
        L["pen_rr"].append(float(info["stats"]["pen_rr"]))
        if "res_final" in info:
            L.setdefault("res_final", []).append(float(info["res_final"]))
        if hasattr(self.rods, "all_nodes"):
            tips = self.rods.all_nodes()[:, -1]
        else:
            tips = np.array([self.rods.x_of(k)[-1] for k in range(len(self.rods.rods))])
        L["tip_spread"].append(float(np.linalg.norm(tips - tips.mean(axis=0), axis=1).max()))
        L["hand_p"].append(self.clamp_pose()[1].tolist())

    def deformation_all(self) -> np.ndarray:
        """(n_fibres, nodes) bending strain of every fibre, vectorised over the fibres (the same quantity as
        :meth:`deformation`; every fibre must have the same number of edges)."""
        S = self.rods
        S.sync_frames()
        X = S.all_nodes() if hasattr(S, "all_nodes") else np.stack([S.x_of(k) for k in range(len(S.rods))])
        TH = np.stack([S.theta_of(k) for k in range(len(S.rods))])
        d1 = np.stack(S.d1)
        e = np.diff(X, axis=1)
        t = e / np.linalg.norm(e, axis=2, keepdims=True)
        d2 = np.cross(t, d1)
        c, s_ = np.cos(TH)[..., None], np.sin(TH)[..., None]
        m1, m2 = c * d1 + s_ * d2, -s_ * d1 + c * d2
        kb = 2.0 * np.cross(t[:, :-1], t[:, 1:]) / (1.0 + np.sum(t[:, :-1] * t[:, 1:], axis=2))[..., None]
        k1 = 0.5 * np.sum(kb * (m2[:, :-1] + m2[:, 1:]), axis=2)
        k2 = -0.5 * np.sum(kb * (m1[:, :-1] + m1[:, 1:]), axis=2)
        kbar = np.stack([r["kbar"][1:] for r in S.rods])
        lv = np.stack([np.maximum(r["l_vor"][1:], 1e-12) for r in S.rods])
        rad = np.array([r["radius"] for r in S.rods])[:, None]
        dk = np.hypot(k1 - kbar[..., 0], k2 - kbar[..., 1]) / lv
        out = np.zeros(X.shape[:2])
        out[:, 1:-1] = rad * dk
        out[:, 0], out[:, -1] = out[:, 1], out[:, -2]
        return out

    def deformation(self, k: int) -> np.ndarray:
        """Bending strain of fibre ``k`` at its nodes relative to its natural shape: r |kappa - kappa_bar| (material
        curvatures over the Voronoi length)."""
        S = self.rods
        S.sync_frames()
        from . import der as D

        x = S.x_of(k)
        r = S.rods[k]
        m1, m2 = D.material_frames(S.d1[k], S.tang[k], S.theta_of(k))
        kap = D.curvatures(x, m1, m2)
        out = np.zeros(len(x))
        lv = np.maximum(r["l_vor"], 1e-12)
        dk = np.linalg.norm(kap - r["kbar"], axis=1) / lv
        out[1:-1] = r["radius"] * dk[1:]
        out[0], out[-1] = out[1], out[-2]
        return out
