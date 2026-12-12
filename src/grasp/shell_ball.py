"""Ping-pong ball as a thin shell (explicit shell FEM, :mod:`src.shell`) for its contact with the table.

The ball is a sphere of 40 mm diameter (cube-sphere quad mesh, 600 Belytschko-Lin-Tsay shell elements by default), 2.7 g, wall thickness
chosen so that the shell mass at the material density is exactly 2.7 g (0.51 mm for ABS, 1050 kg/m^3). It is rigid away from contact (the
analytic flight of :mod:`src.grasp.beer_pong_ball`); a contact with the table is computed on the shell: :meth:`ShellBall.bounce`.

The Figure 3c video fit selects a linearly elastic shell with sigma_y=None, zero material damping,
and rigid-body projection. The incoming velocity and spin initialize the impact. The mass-weighted
velocity and angular momentum of the shell at separation initialize the outgoing flight.

The robot-throw apex calibration uses the optional plane-stress J2 material with linear hardening.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..rendering.deformation_lines import edge_strain, edges_of

# ABS of a table tennis ball. E = 2300 MPa (ISO 527) and density 1.04 g/cm3: the ABS example of Table 1 of US patent 10478678 B2 (Weener Plastik,
# "Celluloid-free, substantially spherical hollow body", https://patents.google.com/patent/US10478678B2/en), which gives 1500 to 3000 MPa and 1.0 to 1.1 g/cm3
# for the ball shell (Wikipedia, ABS: E 2.28 GPa, tensile strength 43 MPa). Poisson's ratio 0.38: lower end of 0.38 to 0.42 for ABS (Ashby, materials
# selection course slides, https://users.fs.cvut.cz/libor.benes/vyuka/engineeringmaterials/ASHBY%20METHOD%20_%20SM_2.1.pdf); the hardening modulus
# of 200 MPa is an assumption. The wall (0.3 to 0.8 mm in the patent) follows from the mass 2.7 g (ITTF T3 B.1: 2.67 to 2.77 g) at that density.
ABS = dict(E=2.3e9, nu=0.38, rho=1040.0, H=200e6)


def cube_sphere(R: float, n: int):
    """Quad mesh of a sphere of radius ``R``: a cube with ``n x n`` quads per face, projected onto the sphere (tan spacing, near uniform).
    Returns nodes (N, 3) and quads (E, 4) with outward normals."""
    faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
             ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]
    ids, X, Q = {}, [], []
    s = np.tan(np.linspace(-1, 1, n + 1) * np.pi / 4)

    def vid(p):
        k = tuple(np.round(p, 9))
        if k not in ids:
            ids[k] = len(X)
            X.append(p)
        return ids[k]

    for o, u, v in faces:
        o, u, v = map(np.array, (o, u, v))
        grid = [[vid(R * (o + a * u + b * v) / np.linalg.norm(o + a * u + b * v)) for b in s] for a in s]
        for i in range(n):
            for j in range(n):
                Q.append([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]])
    return np.array(X), np.array(Q, np.int32)


ROM_FILE = Path(__file__).resolve().parents[2] / "examples" / "c_beer_pong" / "ball_rom_model.npz"
# impact states the reduced model was trained on (``examples/c_beer_pong/ball_rom_collect.py``): normal speed and slip speed of the contact point
# vt - omega_y R [m/s]; it is symmetric about the plane y = 0 (tangential velocity along x, spin about y)
ROM_DOMAIN = dict(vn=(2.0, 6.0), vs=(-1.0, 3.5))


def contact_frame(normal, velocity):
    """Orthonormal frame with z into the shell and x along tangential flight."""
    z = np.asarray(normal, float)
    x = velocity - (velocity @ z) * z
    if np.linalg.norm(x) < 1e-10:
        axis = np.eye(3)[np.argmin(np.abs(z))]
        x = axis - (axis @ z) * z
    x = x / np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


class ShellBall:
    """Shell model of the ping-pong ball. ``sigma_y`` [Pa]: yield stress (None selects a linear elastic shell), ``H``: linear hardening modulus. ``ball_model``:
    ``"shell"`` (the full shell FEM, the reference) or ``"rom"`` (its floating-frame reduced model, :mod:`src.shell.ball_rom`, file
    ``rom_file``; outside the trained impact states the shell is used). ``shell_threads``: OpenMP threads of the C++ shell engine during a
    bounce (None: unchanged; the result does not depend on it)."""

    def __init__(self, sigma_y: float | None = 25e6, *, E: float = ABS["E"], nu: float = ABS["nu"], rho: float = ABS["rho"], H: float = ABS["H"],
                 radius: float = 0.020, mass: float = 2.7e-3, n: int = 10, backend: str = "cpp", mu_table: float = 0.25,
                 ball_model: str = "shell", rom_file=None, shell_threads: int | None = None, projection: bool = False,
                 gas: dict | None = None, prony: dict | None = None) -> None:
        from ..shell.materials import elastic, linear_hardening
        from ..shell.model import element_geometry

        self.sigma_y = None if sigma_y is None else float(sigma_y)
        self.E, self.nu, self.rho, self.H = E, nu, rho, H
        self.R, self.mass, self.backend, self.mu = float(radius), float(mass), backend, float(mu_table)
        t = 0.5e-3
        for _ in range(4):                                         # mid-surface radius R - t/2: the outer surface is the 40 mm sphere
            self.X0, self.Q = cube_sphere(self.R - 0.5 * t, n)
            self.area = float(element_geometry(self.X0, self.Q)[-1].sum())
            t = self.mass / (rho * self.area)                      # shell mass equals the ball's mass
        self.thickness = t
        self.edges = edges_of(self.Q)
        self.inertia = 2.0 / 3.0 * self.mass * self.R ** 2
        if self.sigma_y is None:
            self._mat = elastic(E, nu, rho, name="elastic shell")
        else:
            self._mat = linear_hardening(E, nu, rho, self.sigma_y, H, name="ABS-like")
        if ball_model not in ("shell", "rom"):
            raise ValueError(f"ball_model must be 'shell' or 'rom', got {ball_model!r}")
        self.ball_model = ball_model
        self.rom_file = Path(rom_file) if rom_file is not None else ROM_FILE
        self.shell_threads = shell_threads
        self._rom = None
        # 2026-11-14 (space_pingpong): the physical bounce (``projection=True`` or a ``gas`` fill) uses the rigid-body projection of the
        # elements, starts the shell with the real spin (no frame trick) and returns the spin from the model's own angular momentum and
        # inertia tensor; ``gas``: dict(p_ref = absolute gas pressure at the undeformed cavity [Pa], p_amb [Pa], gamma) loads the shell with the
        # enclosed air (preloaded statically by dynamic relaxation, adiabatic during the impact). Without both, the bounce is the original one
        # (bitwise, beer pong), which has two known spin errors: see :meth:`_shell_bounce`.
        self.projection = bool(projection)
        self.gas = None if gas is None else dict(gas)
        self.prony = None if prony is None else dict(g=np.asarray(prony["g"], float), tau=np.asarray(prony["tau"], float))
        self.inner_volume = 4.0 / 3.0 * np.pi * (self.R - self.thickness) ** 3     # cavity of the undeformed ball (outer radius R, wall t)

    def model(self):
        from ..shell import ShellModel

        m = ShellModel.build(self.X0, self.Q, self.thickness, self._mat)
        m.projection = self.projection
        if self.prony is not None:
            m.set_prony(self.prony["g"][None, :], self.prony["tau"])
        return m

    @property
    def physical(self) -> bool:
        """True for the physical bounce (projection, real initial spin, optional gas), False for the original one."""
        return self.projection or self.gas is not None or self.prony is not None

    def model_inertia(self, x=None, mass=None, J=None) -> np.ndarray:
        """Inertia tensor (3, 3) of the shell model about its centre of mass: lumped nodal masses plus the nodal rotary inertia."""
        if x is None:
            m = self.model()
            x, mass, J = m.x0, m.mass, m.inertia
        r = x - (mass[:, None] * x).sum(0) / mass.sum()
        I = np.eye(3) * float((mass * (r * r).sum(1)).sum()) - np.einsum("n,na,nb->ab", mass, r, r)
        return I + np.eye(3) * float(J.sum())

    def gas_fill(self) -> dict | None:
        """The gas dict of the shell model (``V_off``: mid-surface volume of the faceted mesh minus the true cavity volume)."""
        if self.gas is None:
            return None
        tri = np.concatenate([self.Q[:, [0, 1, 2]], self.Q[:, [0, 2, 3]]])
        a, b, c = self.X0[tri[:, 0]], self.X0[tri[:, 1]], self.X0[tri[:, 2]]
        V_mid = float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6.0
        return dict(p0=float(self.gas["p_ref"]), V0=self.inner_volume, gamma=float(self.gas.get("gamma", 1.4)), p_amb=float(self.gas["p_amb"]),
                    V_off=V_mid - self.inner_volume)

    def shell_mass(self) -> float:
        return float(self.model().mass.sum())

    def rom(self):
        """The reduced model (loaded on first use; it belongs to this mesh and yield stress, :meth:`BallROM.load` checks)."""
        if self._rom is None:
            from ..shell.ball_rom import BallROM

            self._rom = BallROM.load(self, self.rom_file)
        return self._rom

    def prepare(self, model: str | None = None) -> None:
        """Load the reduced model and run one warm-up bounce (loads its compiled code, about 0.3 s once), so that the first bounce of a run is
        as fast as the next ones. Nothing for the shell."""
        if (model or self.ball_model) == "rom":
            self.rom().bounce([0.5, 0.0, -3.0], 0.0)

    def rom_applies(self, v_lab, omega_y: float = 0.0) -> str | None:
        """None if the reduced model covers the impact state, else the reason."""
        v = np.asarray(v_lab, float)
        vn, vs = -v[2], v[0] - omega_y * self.R
        if abs(v[1]) > 1e-6 * max(np.linalg.norm(v), 1e-9):
            return f"tangential velocity not along x (v_y = {v[1]:.3g} m/s); the reduced model is symmetric about y = 0"
        if not ROM_DOMAIN["vn"][0] <= vn <= ROM_DOMAIN["vn"][1]:
            return f"normal speed {vn:.3f} m/s outside the trained {ROM_DOMAIN['vn']}"
        if not ROM_DOMAIN["vs"][0] <= vs <= ROM_DOMAIN["vs"][1]:
            return f"slip speed {vs:.3f} m/s outside the trained {ROM_DOMAIN['vs']}"
        return None

    def bounce(self, v_lab, omega_y: float = 0.0, *, gap: float = 1.0e-4, record_dt: float | None = None, lead: float = 0.0,
               tail: float = 0.0, max_steps: int = 60000, model: str | None = None, omega=None) -> dict:
        """Table impact on the shell (``model="shell"``) or on its reduced model (``"rom"``; default: ``ball_model``); same outputs (see
        :meth:`shell_bounce`), plus ``model`` (the one used) and ``rom_fallback`` (why the shell was used although the reduced model was asked
        for, else absent)."""
        model = model or self.ball_model
        if self.physical:
            if model == "rom":
                raise ValueError("the reduced ball model belongs to the original bounce (no gas, no projection)")
            kw = dict(gap=gap, record_dt=record_dt, lead=lead, tail=tail, max_steps=max_steps, omega=omega)
            if self.shell_threads is None or self.backend != "cpp":
                out = self._physical_bounce(v_lab, omega_y, **kw)
            else:                                       # the C++ engine's OpenMP threads limited to shell_threads during the bounce
                from ..native import load_native

                nat = load_native()
                n0 = nat.get_num_threads()
                nat.set_num_threads(int(self.shell_threads))
                try:
                    out = self._physical_bounce(v_lab, omega_y, **kw)
                finally:
                    nat.set_num_threads(n0)
            out["model"] = "shell"
            return out
        if model == "rom":
            why = self.rom_applies(v_lab, omega_y)
            if why is None:
                out = self.rom().bounce(v_lab, omega_y, gap=gap, record_dt=record_dt, lead=lead, tail=tail)
                out["model"] = "rom"
                return out
            import warnings

            warnings.warn(f"reduced shell ball not used: {why}; full shell model instead", stacklevel=2)
            out = self.shell_bounce(v_lab, omega_y, gap=gap, record_dt=record_dt, lead=lead, tail=tail, max_steps=max_steps)
            out.update(model="shell", rom_fallback=why)
            return out
        out = self.shell_bounce(v_lab, omega_y, gap=gap, record_dt=record_dt, lead=lead, tail=tail, max_steps=max_steps)
        out["model"] = "shell"
        return out

    def shell_bounce(self, v_lab, omega_y: float = 0.0, *, gap: float = 1.0e-4, record_dt: float | None = None, lead: float = 0.0,
                     tail: float = 0.0, max_steps: int = 60000) -> dict:
        """Full shell bounce (the reference), with the C++ engine's OpenMP threads limited to ``shell_threads`` during the run (restored
        after; the engine's results are bitwise identical for any thread count)."""
        if self.shell_threads is None or self.backend != "cpp":
            return self._shell_bounce(v_lab, omega_y, gap=gap, record_dt=record_dt, lead=lead, tail=tail, max_steps=max_steps)
        from ..native import load_native

        nat = load_native()
        n0 = nat.get_num_threads()
        nat.set_num_threads(int(self.shell_threads))
        try:
            return self._shell_bounce(v_lab, omega_y, gap=gap, record_dt=record_dt, lead=lead, tail=tail, max_steps=max_steps)
        finally:
            nat.set_num_threads(n0)

    def _shell_bounce(self, v_lab, omega_y: float = 0.0, *, gap: float = 1.0e-4, record_dt: float | None = None, lead: float = 0.0,
                      tail: float = 0.0, max_steps: int = 60000) -> dict:
        """Impact of the ball with velocity ``v_lab`` (m/s, lab frame, z up, the table is the plane z = 0 below the ball) and spin
        ``omega_y`` about y. Returns ``v_out`` (lab), ``omega_out`` (vector), ``e`` (normal), ``kt`` (tangential ratio), ``t_contact``,
        ``peak_force``, ``strain_max`` (largest edge strain of the run, sampled every <= 10 steps), ``wall`` and the energies.
        With ``record_dt`` the node positions are stored every ``record_dt`` of shell time from ``lead`` before the first contact to
        ``tail`` after the separation (``snapshots`` (S, N, 3) in the ball frame, ``times`` relative to the first contact,
        ``plane_z`` the table in the ball frame).

        Known errors of this original bounce (found 2026-11-14, kept bitwise for the published beer pong run; the physical bounce,
        :meth:`_physical_bounce`, has neither): (a) the shell starts without spin (the spin enters only through the plane velocity at the contact
        point), so ``omega_out`` = L / I is the CHANGE of spin at the impact, not the spin after it (the spin before, ``omega_y``, is missing);
        and I = 2/3 m R^2 uses the outer radius, 2.7 % above the mesh's 2/3 m R_mid^2. (b) The BLT element without the rigid-body projection is
        not invariant to a rigid rotation on this warped (non planar) mesh: a free shell spinning at 100 rad/s loses 13 % of its angular
        momentum in 1.15 ms and reverses it in 7 ms (the element forces carry a net moment), so L is not conserved after the separation."""
        import time

        from ..shell import Plane, ShellSim

        t_wall = time.perf_counter()
        v = np.asarray(v_lab, float)
        m = self.model()
        gap0 = gap + (abs(v[2]) * lead if record_dt else 0.0)
        pv = -v.copy()
        pv[0] += omega_y * self.R
        m.planes = [Plane(np.array([0.0, 0.0, -(self.R + gap0)]), np.array([0.0, 0.0, 1.0]), pv, self.mu)]
        sim = ShellSim(m, self.backend)
        eng = sim.engine
        mass = m.mass
        state, peak, t_first, t_last = "pre", 0.0, None, None
        force, times, snaps, plane_z, strains, tf = [], [], [], [], [], []
        n_total, t_next, strain_max = 0, None, 0.0
        t_after = None
        n_zero = 0
        while n_total < max_steps:
            dt = min(eng.stable_dt(m.dt_safety), m.dt)
            eng.set_dt(dt)
            k = 10
            if record_dt is not None and t_next is not None:
                k = int(np.clip(round((t_next - eng.time) / dt), 1, 10))
            eng.reset_plane_impulse()
            eng.step(k)
            eng.synchronize()
            n_total += k
            f = -eng.plane_impulse_total()[0] / (k * dt)
            fz = float(f[2])
            peak = max(peak, fz)
            force.append(fz)
            tf.append(eng.time)
            xs = eng.positions()
            strain_max = max(strain_max, float(edge_strain(self.X0, xs, self.edges).max()))
            if state == "pre" and fz > 0:
                state, t_first = "in", eng.time
            if state == "in" and fz > 0:
                t_last = eng.time
            if state == "in" and fz <= 1e-9 * max(peak, 1e-9):
                n_zero += 1
                if n_zero >= 6 and (mass[:, None] * eng.velocities()).sum(0)[2] / mass.sum() > 0.0:    # six chunks without contact, moving away
                    state, t_after = "out", eng.time
            elif state == "in":
                n_zero = 0
            if record_dt is not None:
                # snapshots on a regular grid of shell time starting at t = 0 (lead is included in the gap)
                if t_next is None:
                    t_next = 0.0
                while eng.time + 1e-15 >= t_next:
                    snaps.append(xs.astype(np.float32))
                    times.append(eng.time)
                    plane_z.append(float(eng.plane_positions()[0][2]))
                    t_next += record_dt
            if state == "out" and (record_dt is None or eng.time >= t_after + tail):
                break
        vel = eng.velocities()
        x = eng.positions()
        vcm = (mass[:, None] * vel).sum(0) / mass.sum()
        xcm = (mass[:, None] * x).sum(0) / mass.sum()
        L = (mass[:, None] * np.cross(x - xcm, vel - vcm)).sum(0)
        vout = vcm + v
        out = dict(v_out=vout, omega_out=L / self.inertia, v_in=v, omega_in=omega_y, e=float(vout[2] / -v[2]), kt=float(vout[0] / v[0]) if abs(v[0]) > 1e-9 else 0.0,
                   t_contact=float((t_last or 0.0) - (t_first or 0.0)), peak_force=peak, strain_max=strain_max, steps=int(eng.steps),
                   wall=time.perf_counter() - t_wall, energies=eng.energies(), thickness=self.thickness, backend=self.backend,
                   t_first_contact=t_first, force_t=np.array(tf), force=np.array(force))
        if record_dt is not None:
            out.update(snapshots=np.array(snaps), times=np.array(times), plane_z=np.array(plane_z))
        return out

    def preloaded_engine(self, gap: float, *, dr_damping: float = 4.0e4, dr_tol: float = 1e-8, dr_max_steps: int = 20000):
        """Engine of a new shell model with the table plane ``gap`` below the ball, at rest. With a gas fill the shell is first inflated to its
        static equilibrium by dynamic relaxation (mass proportional damping ``dr_damping`` [1/s], isothermal gas, the plane at rest; stops when the
        kinetic energy per unit mass is below ``dr_tol`` J/kg after 300 steps at least), then the damping is switched off and the gas becomes
        adiabatic about that state. Returns (engine, model, info)."""
        from ..shell import Plane, ShellSim

        m = self.model()
        m.planes = [Plane(np.array([0.0, 0.0, -(self.R + gap)]), np.array([0.0, 0.0, 1.0]), np.zeros(3), self.mu)]
        info = dict(dr_steps=0)
        gf = self.gas_fill()
        if gf is not None:
            m.gas = dict(gf, gamma=1.0)
        # a ball sealed long ago is in the relaxed (long-term) equilibrium, where every viscoelastic branch stress is zero: the static preload
        # is found without the branches (the time step of the model already includes their instantaneous modulus), then they are switched on
        prony = (m.prony_g, m.prony_tau)
        m.prony_g = m.prony_tau = None
        eng = ShellSim(m, self.backend).engine
        m.prony_g, m.prony_tau = prony
        key = (self.backend, None if gf is None else tuple(sorted(gf.items())), dr_damping, dr_tol)
        cache = getattr(self, "_preload_cache", None)
        if cache is not None and cache[0] == key:                  # the same static preload as before: restart from the stored state
            if m.prony_tau is not None:
                eng.enable_prony(m)
            eng.import_state(cache[1])
            info = dict(cache[2])
            if gf is not None:
                eng.set_gas(info["p_eq"], info["V_eq"], gf["gamma"], gf["p_amb"], gf["V_off"])
            info["from_cache"] = True
            return eng, m, info
        if gf is not None and abs(gf["p0"] - gf["p_amb"]) > 0.0:
            eng.set_damping(dr_damping)
            dt = min(eng.stable_dt(m.dt_safety), m.dt)
            eng.set_dt(dt)
            n = 0
            while n < dr_max_steps:
                eng.step(50)
                n += 50
                ke = eng.energies()["kinetic"] / float(m.mass.sum())
                if n >= 300 and ke < dr_tol:
                    break
            eng.set_damping(0.0)
            eng.set_state(np.zeros((m.n_nodes, 3)), np.zeros((m.n_nodes, 3)))
            info.update(dr_steps=n, dr_ke_per_kg=ke, dr_time=n * dt)
        if gf is not None:
            V_eq, p_eq = float(eng.gas_volume), float(eng.gas_pressure)
            eng.set_gas(p_eq, V_eq, gf["gamma"], gf["p_amb"], gf["V_off"])
            sig = np.asarray(eng.sig)
            mem = 0.5 * (sig[:, :, 0] + sig[:, :, 1]).mean(1)              # mean in-plane stress of each element (membrane part)
            r = np.linalg.norm(eng.positions() - eng.positions().mean(0), axis=1)
            info.update(V_eq=V_eq, p_eq=p_eq, dp_gauge=p_eq - gf["p_amb"], V0=gf["V0"], hoop_stress_mean=float(mem.mean()), hoop_stress_min=float(mem.min()),
                        hoop_stress_max=float(mem.max()), radial_growth=float(r.mean() - np.linalg.norm(self.X0, axis=1).mean()),
                        energies_after_dr=eng.energies())
        if m.prony_tau is not None:
            eng.enable_prony(m)
        self._preload_cache = (key, eng.export_state(), dict(info))
        return eng, m, info

    def _physical_bounce(self, v_lab, omega_y: float = 0.0, *, gap: float = 1.0e-4, record_dt: float | None = None, lead: float = 0.0,
                         tail: float = 0.0, max_steps: int = 60000, omega=None) -> dict:
        """Impact on the rigid plane z = 0 below the ball (velocity ``v_lab``, spin vector ``omega``, default (0, ``omega_y``, 0)), the shell
        with the rigid-body projection, started with its real rigid motion in the frame that translates with the ball (nodal velocities
        omega x r, nodal rotations omega; the plane moves with -v), the gas preloaded (:meth:`preloaded_engine`). The spin after the impact is
        the inertia tensor of the deformed model inverted on its total angular momentum (nodal translation plus nodal rotation) about the centre
        of mass, conserved after the separation. Same outputs as :meth:`_shell_bounce`, plus ``preload`` (the static gas state), ``gas_p_max``,
        ``L_in``, ``L_out``, ``inertia_model``."""
        import time

        t_wall = time.perf_counter()
        v = np.asarray(v_lab, float)
        om = np.array([0.0, float(omega_y), 0.0]) if omega is None else np.asarray(omega, float)
        gap0 = gap + (abs(v[2]) * lead if record_dt else 0.0)
        eng, m, pre = self.preloaded_engine(gap0)
        mass, J = m.mass, m.inertia
        x = eng.positions()
        xc = (mass[:, None] * x).sum(0) / mass.sum()
        e_start = eng.energies()
        eng.set_state(np.cross(om, x - xc), np.tile(om, (len(x), 1)))
        eng.set_plane_velocity(0, -v)
        L_in = (mass[:, None] * np.cross(x - xc, eng.velocities())).sum(0) + (J[:, None] * np.asarray(eng.w, float)).sum(0)
        state, peak, t_first, t_last, t_after, n_zero = "pre", 0.0, None, None, None, 0
        force, times, snaps, plane_z, tf = [], [], [], [], []
        n_total, t_next, strain_max, p_max = 0, None, 0.0, float(getattr(eng, "gas_pressure", 0.0) or 0.0)
        t0 = eng.time
        while n_total < max_steps:
            dt = min(eng.stable_dt(m.dt_safety), m.dt)
            eng.set_dt(dt)
            k = 10
            if record_dt is not None and t_next is not None:
                k = int(np.clip(round((t_next - (eng.time - t0)) / dt), 1, 10))
            eng.reset_plane_impulse()
            eng.step(k)
            n_total += k
            f = -eng.plane_impulse_total()[0] / (k * dt)
            fz = float(f[2])
            peak = max(peak, fz)
            force.append(fz)
            tf.append(eng.time - t0)
            xs = eng.positions()
            if self.gas is not None:
                p_max = max(p_max, float(eng.gas_pressure))
            strain_max = max(strain_max, float(edge_strain(self.X0, xs, self.edges).max()))   # edge lengths: blind to the rigid rotation
            if state == "pre" and fz > 0:
                state, t_first = "in", eng.time - t0
            if state == "in" and fz > 0:
                t_last = eng.time - t0
            if state == "in" and fz <= 1e-9 * max(peak, 1e-9):
                n_zero += 1
                if n_zero >= 6 and (mass[:, None] * eng.velocities()).sum(0)[2] / mass.sum() > 0.0:
                    state, t_after = "out", eng.time - t0
            elif state == "in":
                n_zero = 0
            if record_dt is not None:
                if t_next is None:
                    t_next = 0.0
                while eng.time - t0 + 1e-15 >= t_next:
                    snaps.append(xs.astype(np.float32))
                    times.append(eng.time - t0)
                    plane_z.append(float(eng.plane_positions()[0][2]))
                    t_next += record_dt
            if state == "out" and (record_dt is None or eng.time - t0 >= t_after + tail):
                break
        vel = eng.velocities()
        x = eng.positions()
        w = np.array(eng.w, float)
        vcm = (mass[:, None] * vel).sum(0) / mass.sum()
        xcm = (mass[:, None] * x).sum(0) / mass.sum()
        L = (mass[:, None] * np.cross(x - xcm, vel - vcm)).sum(0) + (J[:, None] * w).sum(0)
        I = self.model_inertia(x, mass, J)
        vout = vcm + v
        out = dict(v_out=vout, omega_out=np.linalg.solve(I, L), v_in=v, omega_in=om, omega_in_y=float(om[1]), e=float(vout[2] / -v[2]),
                   kt=float(vout[0] / v[0]) if abs(v[0]) > 1e-9 else 0.0, t_contact=float((t_last or 0.0) - (t_first or 0.0)), peak_force=peak,
                   strain_max=strain_max, steps=int(eng.steps), wall=time.perf_counter() - t_wall, energies=eng.energies(), thickness=self.thickness,
                   backend=self.backend, t_first_contact=t_first, force_t=np.array(tf), force=np.array(force), preload=pre, gas_p_max=p_max,
                   L_in=L_in, L_out=L, inertia_model=I)
        e_end = out["energies"]
        out["energies_impact"] = {k: e_end[k] - e_start.get(k, 0.0) for k in e_end if k not in ("kinetic", "kinetic_trans", "kinetic_rot")}
        if record_dt is not None:
            out.update(snapshots=np.array(snaps), times=np.array(times), plane_z=np.array(plane_z))
        return out

    def hit_sphere(self, velocity, spin, rigid_velocity, rigid_mass, rigid_radius):
        """Frictionless impact with a mobile rigid sphere below the shell in the contact frame.

        The penalty forces on the shell nodes give the opposite impulse on the rigid
        sphere. Update its velocity inside the impact as the shell deforms.
        """
        from ..shell.model import Body
        from ..shell import ShellSim

        m = self.model()
        m.projection = self.backend != "warp"
        shell_radius = np.linalg.norm(m.x0, axis=1).max() + .5 * self.thickness
        center = np.array([0., 0., -shell_radius - rigid_radius])
        other_v = np.asarray(rigid_velocity) - velocity
        m.bodies = [Body(center, np.eye(3), np.zeros(3), rigid_radius, other_v, 0.)]
        eng = ShellSim(m, self.backend).engine
        x = eng.positions()
        translation = np.cross(spin, x - np.average(x, axis=0, weights=m.mass))
        rotation = np.tile(spin, (len(x), 1))
        if self.backend == "warp":
            eng.v.assign(translation.astype(np.float32))
            eng.w.assign(rotation.astype(np.float32))
        else:
            eng.set_state(translation, rotation)
        touched = False
        separated = 0
        for _ in range(48000):
            dt = min(m.dt, eng.stable_dt(m.dt_safety))
            eng.set_dt(dt)
            eng.reset_body_impulse()
            eng.step(1)
            impulse = eng.body_impulse_total()[0][0]
            other_v = other_v + impulse / rigid_mass
            eng.set_body_velocity(0, other_v)
            loaded = np.linalg.norm(impulse) > 1e-15
            touched |= loaded
            separated = 0 if loaded else separated + 1
            if separated >= 6 and (touched or separated % 8 == 0):
                x = eng.positions()
                xc = np.average(x, axis=0, weights=m.mass)
                normal = xc - eng.body_positions()[0]
                distance = np.linalg.norm(normal)
                if not touched and distance <= shell_radius + rigid_radius:
                    continue
                v = eng.velocities()
                vc = np.average(v, axis=0, weights=m.mass)
                if (vc - other_v) @ normal <= 0.:
                    continue
                w = eng.w.numpy() if self.backend == "warp" else eng.w
                L = (m.mass[:, None] * np.cross(x-xc, v-vc) + m.inertia[:, None]*w).sum(axis=0)
                return velocity + vc, np.linalg.solve(self.model_inertia(x, m.mass, m.inertia), L), velocity + other_v
        raise RuntimeError("The shell and rigid sphere did not separate within the impact solve")

    def ittf_check(self, drop_height: float = 0.305, g: float = 9.81) -> dict:
        """Drop from ``drop_height`` onto the table without drag (ITTF T3 B.7: 305 mm onto a steel block, rebound 240 to 260 mm)."""
        v = np.sqrt(2.0 * g * drop_height)
        r = self.bounce([0.0, 0.0, -v])
        return dict(speed=float(v), e=r["e"], rebound_height_m=float(r["e"] ** 2 * drop_height), t_contact=r["t_contact"], peak_force=r["peak_force"],
                    strain_max=r["strain_max"])


def shell_table_impact(shell):
    """Planner callback. Each incident velocity and spin initialize a fresh shell solve."""
    def impact(spec, ball):
        if ball.vel[2] >= 0.0:
            return
        impact.last = (ball.vel.copy(), ball.omega.copy())
        rec = shell.bounce(ball.vel, float(ball.omega[1]), omega=ball.omega)
        ball.vel = np.asarray(rec["v_out"]).copy()
        ball.omega = np.asarray(rec["omega_out"]).copy()

    impact.last = None
    return impact


def shell_glass_impact(shell, ball, normal):
    frame = contact_frame(normal, ball.vel)
    spin = frame.T @ ball.omega
    rec = shell.bounce(frame.T @ ball.vel, float(spin[1]), omega=spin, model="shell", gap=0.)
    ball.vel = frame @ rec["v_out"]
    ball.omega = frame @ rec["omega_out"]
