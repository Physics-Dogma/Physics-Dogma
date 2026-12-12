"""Our own parametric RC motor glider with a flexible wing (no third-party model).

Layout (all values in :class:`GliderParams`): straight-tapered wing of 2.4 m span (aspect ratio 14.1) with an
unswept quarter-chord line, 3 deg dihedral, NACA 2409 sections (root incidence 2 deg, 1 deg washout at the
tips), foam core with a glass-epoxy skin and a carbon spar-cap pair at 28 % chord (:mod:`.section`); pod and
boom fuselage, T tail with NACA 0009 surfaces, ailerons (outer 40 % of the semispan, 25 % chord), elevator
(35 % chord) and rudder (35 % chord); a small electric motor with a folding propeller in the nose. The battery
slides in the pod: its position puts the centre of mass at the static margin ``static_margin`` ahead of the
neutral point (computed with the vortex lattice).

Frames: datum ``x`` forward from the wing root leading edge, ``z`` up from the boom axis; the body frame (FLU) of
the dynamics has its origin at the undeformed centre of mass, axes parallel to the datum.

:func:`build_glider` returns a :class:`Configuration`: mass properties, the elastic wing
(:class:`~src.aero.flexwing.structure.ElasticWing`), the lattice strips and the data the renderer needs.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .aero import Strip, flap_effectiveness, flap_moment
from .beam import Beam, BeamProps
from .section import CARBON_PM45, EPS_FOAM, Naca4, SectionLayout, section_properties
from .structure import ElasticWing, HalfFrame


@dataclass
class GliderParams:
    # wing
    span: float = 2.4
    root_chord: float = 0.22
    tip_chord: float = 0.12
    dihedral_deg: float = 3.0
    incidence_root_deg: float = 2.0
    incidence_tip_deg: float = 1.0
    wing_z: float = 0.040            # root chord line above the boom axis (shoulder wing)
    airfoil: str = "2409"
    root_half_width: float = 0.032   # wing clamped at the pod side
    aileron_span: tuple = (0.55, 0.95)  # fraction of the semispan
    aileron_chord: float = 0.25
    # structure (root -> tip linear): EPS foam core, thin +-45 deg carbon skin, tapered carbon tube spar
    tube_od: tuple = (0.007, 0.0035)
    tube_t: tuple = (0.5e-3, 0.4e-3)
    skin_t: float = 20e-6
    spar_x: float = 0.28
    zeta: float = 0.02               # structural damping ratio of every mode
    servo_mass: float = 0.012        # aileron servo in each wing half
    servo_span: float = 0.45         # [m] from the root
    # tail (T tail)
    htail_span: float = 0.46
    htail_chord: float = 0.105
    htail_x_le: float = -0.93        # datum
    htail_incidence_deg: float = 2.0
    elevator_chord: float = 0.35
    fin_root_chord: float = 0.16
    fin_tip_chord: float = 0.11
    fin_height: float = 0.19
    fin_x_le: float = -0.90
    rudder_chord: float = 0.35
    # fuselage
    nose_x: float = 0.30
    pod_tail_x: float = -0.22
    pod_radius: float = 0.034
    boom_end_x: float = -1.06
    boom_radius: tuple = (0.009, 0.006)
    cda_body: float = 0.0016         # pod, boom and tail junction drag area [m^2]
    # masses [kg] (wing halves from the section layout)
    m_pod: float = 0.12
    m_boom: float = 0.035
    m_htail: float = 0.025
    m_fin: float = 0.020
    m_motor: float = 0.075
    m_esc: float = 0.025
    m_prop: float = 0.020
    m_battery: float = 0.185         # 3S 2200 mAh
    m_receiver_servos: float = 0.035
    m_wiring: float = 0.020
    static_margin: float = 0.10      # of the mean aerodynamic chord
    # propulsion (simple propeller model T = throttle T0 (1 - V / V_pitch))
    thrust_static: float = 7.0
    pitch_speed: float = 25.0
    # lattice
    n_span_half: int = 20
    n_tail_half: int = 5
    n_fin: int = 5
    n_beam: int = 20
    # profile drag (low Reynolds number glider sections, ~1.5e5; cf. Selig et al., Summary of Low-Speed
    # Airfoil Data vol. 1, 1995)
    cd0_wing: float = 0.012
    cdk_wing: float = 0.010
    cl_md_wing: float = 0.4
    cd0_tail: float = 0.012

    @property
    def area(self) -> float:
        return self.span * 0.5 * (self.root_chord + self.tip_chord)

    @property
    def aspect_ratio(self) -> float:
        return self.span**2 / self.area

    @property
    def mac(self) -> float:
        lam = self.tip_chord / self.root_chord
        return 2.0 / 3.0 * self.root_chord * (1 + lam + lam * lam) / (1 + lam)

    def chord(self, y) -> np.ndarray:
        e = np.abs(np.asarray(y, float)) / (0.5 * self.span)
        return self.root_chord + (self.tip_chord - self.root_chord) * e

    def x_le(self, y) -> np.ndarray:
        """Datum x of the leading edge: the quarter-chord line is unswept."""
        return -0.25 * self.root_chord + 0.25 * self.chord(y)

    def incidence(self, y) -> np.ndarray:
        e = np.abs(np.asarray(y, float)) / (0.5 * self.span)
        return np.radians(self.incidence_root_deg + (self.incidence_tip_deg - self.incidence_root_deg) * e)

    def z_le(self, y) -> np.ndarray:
        return self.wing_z + np.abs(np.asarray(y, float)) * math.tan(math.radians(self.dihedral_deg))

    def layout(self, y) -> SectionLayout:
        e = float(np.clip(abs(y) / (0.5 * self.span), 0.0, 1.0))
        return SectionLayout(airfoil=Naca4.from_code(self.airfoil), skin_t=self.skin_t, skin=CARBON_PM45, spar_x=self.spar_x,
                             tube_od=self.tube_od[0] + (self.tube_od[1] - self.tube_od[0]) * e,
                             tube_t=self.tube_t[0] + (self.tube_t[1] - self.tube_t[0]) * e, core=EPS_FOAM)


@dataclass
class MassItem:
    name: str
    mass: float
    pos: np.ndarray                     # datum [m]
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))  # about its own centre of mass


@dataclass
class Configuration:
    """Everything the dynamics, the analyses and the renderer need of one aircraft."""

    name: str
    mass: float
    inertia: np.ndarray                 # rigid inertia about the centre of mass (body axes), wing included
    wing: ElasticWing | None
    strips: list
    rho: float = 1.225
    cda_body: float = 0.0
    params: GliderParams | None = None
    datum_to_body: np.ndarray = field(default_factory=lambda: np.zeros(3))  # body = datum + this
    info: dict = field(default_factory=dict)
    sections: dict = field(default_factory=dict)
    items: list = field(default_factory=list)


def _cos_stations(y0: float, y1: float, n: int) -> np.ndarray:
    """``n + 1`` stations from ``y0`` to ``y1``, denser towards ``y1`` (half-cosine spacing)."""
    t = np.sin(0.5 * math.pi * np.arange(n + 1) / n)
    return y0 + (y1 - y0) * t


def wing_beam_props(p: GliderParams, n_sample: int = 25):
    """Beam properties along the elastic axis of one half (from the section analysis at sample stations) and
    the section table."""
    yr, yt = p.root_half_width, 0.5 * p.span
    ys = np.linspace(yr, yt, n_sample)
    secs = [section_properties(p.layout(y), float(p.chord(y))) for y in ys]
    x_sc = np.array([s.x_sc for s in secs])
    # straight elastic axis through the shear centres at the root and the tip (datum x)
    xa_r = float(p.x_le(yr) - x_sc[0] * p.chord(yr))
    xa_t = float(p.x_le(yt) - x_sc[-1] * p.chord(yt))
    cosd = math.cos(math.radians(p.dihedral_deg))
    s_len = (yt - yr) / cosd
    xa = xa_r + (xa_t - xa_r) * (ys - yr) / (yt - yr)
    x_cg = np.array([float(p.x_le(y)) - s.x_cg * s.chord for y, s in zip(ys, secs)])
    d = xa - x_cg                                    # centre of mass behind the axis
    m = np.array([s.mass for s in secs])
    # polar inertia about the axis: about the shear centre, moved to the axis (parallel axis via the cg)
    I_cg = np.array([s.I_sc - s.mass * ((s.x_cg - s.x_sc) ** 2 + (s.z_cg - s.z_sc) ** 2) * s.chord**2 for s in secs])
    Ia = I_cg + m * d**2
    ss = (ys - yr) / cosd

    def f(v):
        return lambda s: np.interp(s, ss, v)

    props = BeamProps(EI_n=f(np.array([s.EI_flap for s in secs])), EI_f=f(np.array([s.EI_chord for s in secs])),
                      GJ=f(np.array([s.GJ for s in secs])), m=f(m), I_a=f(Ia), d=f(d))
    table = {"y": ys, "s": ss, "chord": np.array([s.chord for s in secs]), "EI_flap": props.EI_n(ss),
             "EI_chord": props.EI_f(ss), "GJ": props.GJ(ss), "mass": m, "I_a": Ia, "d": d, "x_sc": x_sc,
             "x_cg": np.array([s.x_cg for s in secs]), "parts": secs[0].parts}
    return props, s_len, (xa_r, xa_t), table


def _strip(A, B, chord, inc, group, *, n_flat, e_f, a_ea=0.0, E=None, half=-1, controls=None, cd0=0.012,
           cd_k=0.01, cl_md=0.0, cm0=0.0, controls_cm=None):
    """Strip from the quarter-chord points ``A``, ``B`` (chord-wise direction aft = -e_f)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    mid = 0.5 * (A + B)
    e_p = np.cross(e_f, n_flat)
    # incidence: rotate the normal about e_p by inc (nose up)
    n0 = n_flat * math.cos(inc) + np.cross(e_p, n_flat) * math.sin(inc)
    P = mid - 0.5 * chord * e_f
    if E is None:
        E = mid + 0.25 * chord * e_f - 0.5 * chord * (1.0 + a_ea) * e_f  # mid-chord minus a semichords
    return Strip(A=A, B=B, P=P, n0=n0, e_p=e_p, E=np.asarray(E, float), chord=float(chord), a=float(a_ea),
                 group=group, half=half, controls=controls or {}, controls_cm=controls_cm or {}, cd0=cd0, cd_k=cd_k,
                 cl_md=cl_md, cm0=cm0)


def build_glider(params: GliderParams | None = None, *, n_modes: int | None = 6, rho: float = 1.225) -> Configuration:
    """The glider with the elastic wing (``n_modes`` modes per half; None: the full FE beam)."""
    p = params or GliderParams()
    af = Naca4.from_code(p.airfoil)
    a_l0, cm0 = af.thin_airfoil()
    props, s_len, (xa_r, xa_t), table = wing_beam_props(p)
    yr, yt = p.root_half_width, 0.5 * p.span
    dih = math.radians(p.dihedral_deg)
    # ---------------- mass items (datum)
    items: list[MassItem] = []

    def rod_inertia(m, L, axis):
        I = np.zeros((3, 3))
        for k in range(3):
            if k != axis:
                I[k, k] = m * L * L / 12.0
        return I

    items.append(MassItem("pod", p.m_pod, np.array([0.5 * (p.nose_x + p.pod_tail_x) + 0.02, 0.0, 0.0]),
                          rod_inertia(p.m_pod, p.nose_x - p.pod_tail_x, 0)))
    items.append(MassItem("boom", p.m_boom, np.array([0.5 * (p.pod_tail_x + p.boom_end_x), 0.0, 0.0]),
                          rod_inertia(p.m_boom, p.pod_tail_x - p.boom_end_x, 0)))
    fin_c = 0.5 * (p.fin_root_chord + p.fin_tip_chord)
    items.append(MassItem("fin and rudder", p.m_fin, np.array([p.fin_x_le - 0.45 * fin_c, 0.0, 0.5 * p.fin_height]),
                          rod_inertia(p.m_fin, p.fin_height, 2)))
    z_ht = p.fin_height + 0.008
    items.append(MassItem("stabiliser and elevator", p.m_htail,
                          np.array([p.htail_x_le - 0.45 * p.htail_chord, 0.0, z_ht]),
                          rod_inertia(p.m_htail, p.htail_span, 1)))
    items.append(MassItem("motor", p.m_motor, np.array([p.nose_x - 0.03, 0.0, 0.0])))
    items.append(MassItem("propeller and spinner", p.m_prop, np.array([p.nose_x + 0.01, 0.0, 0.0])))
    items.append(MassItem("ESC", p.m_esc, np.array([p.nose_x - 0.08, 0.0, 0.0])))
    items.append(MassItem("receiver and tail servos", p.m_receiver_servos, np.array([-0.06, 0.0, 0.0])))
    items.append(MassItem("wiring", p.m_wiring, np.array([0.05, 0.0, 0.0])))
    # ---------------- strips of the lifting surfaces (datum frame first, shifted to the body frame later)
    flap_a = flap_effectiveness(p.aileron_chord)
    flap_e = flap_effectiveness(p.elevator_chord)
    flap_r = flap_effectiveness(p.rudder_chord)
    e_f = np.array([1.0, 0.0, 0.0])

    def wing_point(y, frac):
        """Datum point at chord fraction ``frac`` behind the leading edge of the station ``y``."""
        return np.array([float(p.x_le(y)) - frac * float(p.chord(y)), y, float(p.z_le(y))])

    strips_datum = []
    # wing: stations from the right tip to the left tip (bound vortices point to +y)
    ys_half = _cos_stations(0.0, yt, p.n_span_half)
    ys = np.concatenate([-ys_half[::-1], ys_half[1:]])
    for k in range(len(ys) - 1):
        y0, y1 = ys[k], ys[k + 1]
        ym = 0.5 * (y0 + y1)
        sgn = 1.0 if ym > 0 else -1.0
        n_flat = np.array([0.0, -sgn * math.sin(dih), math.cos(dih)])
        A, B = wing_point(y0, 0.25), wing_point(y1, 0.25)
        c = float(p.chord(ym))
        half = (0 if ym > 0 else 1) if abs(ym) > yr else -1
        # elastic axis at mid-span (straight line through the root and tip shear centres)
        e_frac = (abs(ym) - yr) / (yt - yr)
        xa = xa_r + (xa_t - xa_r) * np.clip(e_frac, 0.0, 1.0)
        E = np.array([xa, ym, float(p.z_le(ym))])
        x_mid = float(p.x_le(ym)) - 0.5 * c
        a_ea = (x_mid - xa) / (0.5 * c)               # axis behind mid-chord in semichords
        ctrl, ctrl_cm = {}, {}
        if p.aileron_span[0] * yt <= abs(ym) <= p.aileron_span[1] * yt:
            ctrl["aileron"] = flap_a * (1.0 if ym > 0 else -1.0)  # left trailing edge down for aileron > 0
            ctrl_cm["aileron"] = flap_moment(p.aileron_chord) * (1.0 if ym > 0 else -1.0)
        strips_datum.append(_strip(A, B, c, float(p.incidence(ym)) - a_l0, "wing", n_flat=n_flat, e_f=e_f, a_ea=a_ea,
                                   E=E, half=half, controls=ctrl, controls_cm=ctrl_cm, cd0=p.cd0_wing, cd_k=p.cdk_wing,
                                   cl_md=p.cl_md_wing, cm0=cm0))
    # horizontal tail (T tail, on top of the fin)
    hs = _cos_stations(0.0, 0.5 * p.htail_span, p.n_tail_half)
    hy = np.concatenate([-hs[::-1], hs[1:]])
    for k in range(len(hy) - 1):
        A = np.array([p.htail_x_le - 0.25 * p.htail_chord, hy[k], z_ht])
        B = np.array([p.htail_x_le - 0.25 * p.htail_chord, hy[k + 1], z_ht])
        strips_datum.append(_strip(A, B, p.htail_chord, math.radians(p.htail_incidence_deg), "htail",
                                   n_flat=np.array([0.0, 0.0, 1.0]), e_f=e_f,
                                   controls={"elevator": flap_e}, controls_cm={"elevator": flap_moment(p.elevator_chord)},
                                   cd0=p.cd0_tail))
    # fin: stations from the boom up (bound vortices point up)
    zs = np.linspace(0.012, p.fin_height, p.n_fin + 1)
    for k in range(p.n_fin):
        def fin_pt(z):
            e = (z - zs[0]) / (zs[-1] - zs[0])
            c = p.fin_root_chord + (p.fin_tip_chord - p.fin_root_chord) * e
            # leading edge swept back: the trailing edge is vertical
            x_te = p.fin_x_le - p.fin_root_chord
            return np.array([x_te + 0.75 * c, 0.0, z]), c
        (A, ca), (B, cb) = fin_pt(zs[k]), fin_pt(zs[k + 1])
        c = 0.5 * (ca + cb)
        # rudder trailing edge left (> 0) = negative incidence about e_p = +z
        strips_datum.append(_strip(A, B, c, 0.0, "vtail", n_flat=np.array([0.0, 1.0, 0.0]), e_f=e_f,
                                   controls={"rudder": -flap_r}, controls_cm={"rudder": -flap_moment(p.rudder_chord)},
                                   cd0=p.cd0_tail))
    # ---------------- wing halves (datum)
    s_nodes = np.linspace(0.0, s_len, p.n_beam + 1)
    servo = [(p.servo_span, p.servo_mass, (0.35 - 0.25) * float(p.chord(yr + p.servo_span)), 0.0)]
    frames_d = []
    for sgn in (1.0, -1.0):  # left (+y), right (-y)
        # the axis may be slightly swept: include its x slope
        e_s = np.array([(xa_t - xa_r), sgn * (yt - yr), (yt - yr) * math.tan(dih)])
        e_s /= np.linalg.norm(e_s)
        e_n = np.array([0.0, -sgn * math.sin(dih), math.cos(dih)])
        e_n -= (e_n @ e_s) * e_s
        e_n /= np.linalg.norm(e_n)
        ef = np.cross(e_s, e_n) * sgn  # forward: left: e_s x e_n points forward
        ef /= np.linalg.norm(ef)
        r0 = np.array([xa_r, sgn * yr, float(p.z_le(yr))])
        frames_d.append((r0, e_s, ef, e_n))
    beams = [Beam(s_len, props, s_nodes=s_nodes, point_masses=servo) for _ in range(2)]
    m_half = float(beams[0].M_full[0::5, 0::5].sum())
    # ---------------- centre of mass: battery position for the static margin
    # neutral point from the rigid lattice: moment slope about the datum origin
    from .aero import UnsteadyVLM

    vlm0 = UnsteadyVLM(strips_datum, None, rho=rho, mode="vlm", unsteady=False)
    CL, CM = [], []
    S, c_ref = p.area, p.mac
    for al in (-1.0, 1.0):
        a = math.radians(al)
        v = np.array([math.cos(a), 0.0, -math.sin(a)])
        o = vlm0.forces(v, np.zeros(3), np.zeros(0), np.zeros(0), np.zeros((vlm0.n, 3)), np.zeros(3),
                        np.zeros((2, vlm0.n)), 1.0)
        lift = o.F[2] * math.cos(a) + o.F[0] * math.sin(a)
        CL.append(lift / (0.5 * rho * S))
        CM.append(o.M[1] / (0.5 * rho * S * c_ref))  # FLU: +M_y is nose down
    dCL = (CL[1] - CL[0]) / math.radians(2.0)
    dCMy = (CM[1] - CM[0]) / math.radians(2.0)
    # FLU: +M_y is nose down; about a point x on the axis M_y(x) = M_y(0) + x F_z, so the neutral point
    # (d M_y / d alpha = 0) is x_np = -dC_My / dC_L c
    x_np = float(-dCMy * c_ref / dCL)
    x_cg_target = x_np + p.static_margin * c_ref
    # wing mass centre (datum) from the beam masses
    wing_items = []
    for (r0, e_s, ef, e_n), b in zip(frames_d, beams):
        mk = b.M_full[0::5, 0::5].sum(axis=1)
        P = r0[None] + b.s[:, None] * e_s[None]
        dk = props.d(b.s)
        for k in range(len(mk)):
            wing_items.append((mk[k], P[k] - dk[k] * ef))
    m_wing = sum(m for m, _ in wing_items)
    mx_wing = sum(m * x for m, x in wing_items)
    m_rest = sum(it.mass for it in items)
    mx_rest = sum(it.mass * it.pos for it in items)
    m_tot = m_rest + m_wing + p.m_battery
    x_bat = (x_cg_target * m_tot - mx_rest[0] - mx_wing[0]) / p.m_battery
    x_bat_lim = (p.pod_tail_x + 0.06, p.nose_x - 0.10)
    if not (x_bat_lim[0] <= x_bat <= x_bat_lim[1]):
        raise ValueError(f"battery position {x_bat:.3f} m outside the pod {x_bat_lim}: change the masses")
    items.append(MassItem("battery", p.m_battery, np.array([x_bat, 0.0, 0.0]), rod_inertia(p.m_battery, 0.1, 0)))
    m_rest += p.m_battery
    mx_rest = mx_rest + p.m_battery * items[-1].pos
    cg = (mx_rest + mx_wing) / m_tot
    shift = -cg  # body = datum + shift
    # ---------------- elastic wing in the body frame
    frames = [HalfFrame(r0 + shift, e_s, ef, e_n) for (r0, e_s, ef, e_n) in frames_d]
    wing = ElasticWing(beams, frames, n_modes=n_modes, zeta=p.zeta)
    # rigid inertia about the cg: point items + their own inertia + the wing (consistent with the beam)
    I = np.zeros((3, 3))
    for it in items:
        r = it.pos + shift
        I += it.inertia + it.mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    Iw = wing.M_rr[3:, 3:]
    I += Iw
    strips = []
    for s in strips_datum:
        strips.append(Strip(A=s.A + shift, B=s.B + shift, P=s.P + shift, n0=s.n0, e_p=s.e_p, E=s.E + shift,
                            chord=s.chord, a=s.a, group=s.group, half=s.half, controls=s.controls,
                            controls_cm=s.controls_cm, cd0=s.cd0,
                            cd_k=s.cd_k, cl_md=s.cl_md, cm0=s.cm0))
    info = {"area_m2": S, "span_m": p.span, "aspect_ratio": p.aspect_ratio, "mac_m": c_ref,
            "airfoil": af.name, "alpha_L0_deg": math.degrees(a_l0), "cm0": cm0, "CL_alpha_per_rad": dCL,
            "x_np_datum_m": x_np, "x_cg_datum_m": float(cg[0]), "z_cg_datum_m": float(cg[2]),
            "battery_x_datum_m": float(x_bat), "mass_kg": m_tot, "wing_half_mass_kg": m_half,
            "wing_mass_kg": m_wing, "inertia_kg_m2": I.tolist(),
            "flap_effectiveness": {"aileron": flap_a, "elevator": flap_e, "rudder": flap_r},
            "elastic_axis_x_datum_m": [xa_r, xa_t], "beam_length_m": s_len,
            "mass_items": {it.name: it.mass for it in items}}
    del m_rest
    return Configuration(name="flexible-wing RC motor glider", mass=m_tot, inertia=I, wing=wing, strips=strips,
                         rho=rho, cda_body=p.cda_body, params=p, datum_to_body=shift, info=info,
                         sections=table, items=items)


def params_dict(p: GliderParams) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(p).items()}
