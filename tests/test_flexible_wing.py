"""Flexible-wing glider (src/aero/flexwing): sections, FE beam, reduced model, aerodynamics, flutter, scene."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aero.flexwing.aero import JONES_A, UnsteadyVLM, flap_effectiveness, flap_moment  # noqa: E402
from src.aero.flexwing.aircraft import FlexibleAircraft, GliderControls  # noqa: E402
from src.aero.flexwing.beam import (Beam, BeamProps, cantilever_bending, cantilever_torsion,  # noqa: E402
                                    exact_coupled_frequencies)
from src.aero.flexwing.flutter import GOLAND, GOLAND_REF, critical_speed, goland_benchmark, theodorsen_k_method  # noqa: E402
from src.aero.flexwing.glider import build_glider  # noqa: E402
from src.aero.flexwing.gust import DrydenTurbulence, OneMinusCosineGust  # noqa: E402
from src.aero.flexwing.section import Naca4, closed_cell_shear_centre  # noqa: E402
from src.aero.flexwing.trim import trim  # noqa: E402


@pytest.fixture(scope="module")
def glider():
    return build_glider()


def test_thin_airfoil_and_flap_theory():
    a0, cm = Naca4.from_code("2409").thin_airfoil()
    assert math.degrees(a0) == pytest.approx(-2.08, abs=0.02)   # NACA 24xx: about -2.1 deg
    assert cm == pytest.approx(-0.053, abs=0.002)
    assert flap_effectiveness(0.25) == pytest.approx(0.609, abs=1e-3)
    assert flap_moment(0.25) == pytest.approx(-0.6495, abs=1e-3)


def test_shear_centre_of_a_tube_is_its_centre():
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    P = np.stack([0.5 + 0.1 * np.cos(th), 0.1 * np.sin(th)], 1)
    seg = np.roll(P, -1, 0) - P
    ds = np.linalg.norm(seg, axis=1)
    mid = P + 0.5 * seg
    assert closed_cell_shear_centre(P, ds * mid[:, 1], {}, ds) == pytest.approx(0.5, abs=1e-9)


def test_beam_against_cantilever_theory():
    L, EI, GJ, m, Ia = 1.2, 15.0, 50.0, 0.1, 3e-4
    b = Beam(L, BeamProps(EI, 100 * EI, GJ, m, Ia, 0.0), n_el=20)
    w, _ = b.modes(12)
    for ref in list(cantilever_bending(EI, m, L, 3)) + list(cantilever_torsion(GJ, Ia, L, 2)):
        assert np.min(np.abs(w / ref - 1)) < 3e-3  # linear torsion elements: O(h^2)
    f = np.zeros(b.ndof)
    f[-5] = 1.0
    assert b.nodal(b.static(f))[-1, 0] == pytest.approx(L**3 / (3 * EI), rel=1e-9)
    assert b.nodal(b.static(b.distributed_load(qw=1.0)))[-1, 0] == pytest.approx(L**4 / (8 * EI), rel=1e-9)


def test_goland_coupled_frequencies_exact():
    g = GOLAND
    d = 0.1 * g["chord"]
    ex = exact_coupled_frequencies(g["EI"], g["GJ"], g["mass"], g["I_ea"], d, g["half_span"], 260.0)
    assert ex[:3] == pytest.approx([48.15, 95.70, 243.7], abs=0.1)
    b = Beam(g["half_span"], BeamProps(g["EI"], 100 * g["EI"], g["GJ"], g["mass"], g["I_ea"], d), n_el=20)
    w, V = b.modes(6)
    X = b.nodal(V)
    coupled = [w[i] for i in range(6) if np.abs(X[:, 2, i]).max() < 1e-6][:3]
    assert np.allclose(coupled, ex[:3], rtol=2e-3)


def test_goland_flutter_against_reference():
    r = goland_benchmark("strip", 4, 12, 12)
    assert r["flutter_speed"] == pytest.approx(GOLAND_REF["flutter_speed"], rel=0.02)
    assert r["flutter_frequency"] == pytest.approx(GOLAND_REF["flutter_frequency"], rel=0.03)
    g = GOLAND
    bm = Beam(g["half_span"], BeamProps(g["EI"], 100 * g["EI"], g["GJ"], g["mass"], g["I_ea"], 0.1 * g["chord"]),
              n_el=12)
    k = theodorsen_k_method(bm, 0.5 * g["chord"], -0.34, g["rho"], n_k=1500)
    assert k["speed"] == pytest.approx(r["flutter_speed"], rel=0.01)   # Jones' C(k) against the exact one


def test_wagner_lag_starts_at_half_and_settles():
    cfg = build_glider()
    a = UnsteadyVLM(cfg.strips, None, mode="strip")
    b = np.ones(a.n)
    x = np.zeros((2, a.n))
    assert a.lag_output(b, x, 11.0) == pytest.approx(1.0 - sum(JONES_A))
    for _ in range(3000):
        x = a.lag_step(x, b, 11.0, 1e-3)
    assert np.allclose(a.lag_output(b, x, 11.0), 1.0, atol=1e-3)


def test_control_and_stability_signs(glider):
    a = UnsteadyVLM(glider.strips, None, unsteady=False)

    def f(al=0.0, defl=(0, 0, 0), beta=0.0, w=(0, 0, 0)):
        al, be = math.radians(al), math.radians(beta)
        v = 11 * np.array([math.cos(al) * math.cos(be), -math.sin(be), -math.sin(al)])
        o = a.forces(v, np.array(w, float), np.zeros(0), np.zeros(0), np.zeros((a.n, 3)), np.radians(defl),
                     np.zeros((2, a.n)), 11.0)
        return o.F, o.M

    F0, M0 = f()
    assert f(al=2)[0][2] > F0[2] and f(al=2)[1][1] > M0[1]   # lift up, nose-down moment with alpha (stable)
    assert f(defl=(5, 0, 0))[1][0] > 1.0                       # aileron > 0: roll right (+x)
    assert f(defl=(0, 5, 0))[1][1] > M0[1]                     # elevator TE down: nose down (+M_y)
    assert f(defl=(0, 0, 5))[1][2] > 0.1                       # rudder TE left: nose left (+M_z)
    Fb, Mb = f(beta=5)
    assert Mb[2] < 0 and Mb[0] < 0                             # weathercock and dihedral effect
    assert f(w=(1, 0, 0))[1][0] < -1.0                         # roll damping


def test_static_deflection_and_rom(glider):
    r1 = trim(glider, 11.0, 1.0)
    r2 = trim(glider, 15.0, 2.0)
    assert 0.02 < r1["tip_deflection_m"] < 0.06
    assert r2["tip_deflection_m"] == pytest.approx(2.0 * r1["tip_deflection_m"], rel=0.1)
    full = trim(build_glider(n_modes=None), 11.0, 1.0)
    assert r1["tip_deflection_m"] == pytest.approx(full["tip_deflection_m"], rel=5e-3)


def test_glider_flutter_and_divergence_above_flight_speeds(glider):
    ac = FlexibleAircraft(glider, clamped=True, gravity=False)
    assert critical_speed(ac, 10.0, 60.0, "flutter", n_scan=6)["speed"] is None
    assert critical_speed(ac, 10.0, 60.0, "divergence", n_scan=6)["speed"] is None


def test_one_minus_cosine_gust_shape():
    g = OneMinusCosineGust(2.0, 5.0, 0.0)
    g.arm(np.zeros(3), np.array([1.0, 0, 0]))
    X = np.array([[-1.0, 0, 0], [5.0, 0, 0], [10.0, 0, 0], [12.0, 0, 0]])
    assert g.velocity(X, 0.0)[:, 2] == pytest.approx([0.0, 2.0, 0.0, 0.0])


def test_dryden_vertical_variance():
    d = DrydenTurbulence("moderate", h=20.0, V=11.0, dt=1e-3, seed=5)
    w = np.array([d.step()["w"] for _ in range(150_000)])
    assert w.std() == pytest.approx(d.sigma_w, rel=0.25)


def test_scene_runs_and_camera_follows():
    from src.aero.flexwing.scene import FlexWingSim

    sim = FlexWingSim()
    for _ in range(30):
        sim.step()
    assert sim.failed is None
    assert sim.log["tip_l"][-1] == pytest.approx(sim.trim0["tip_deflection_m"], abs=2e-3)  # starts trimmed
    fr = sim.build_frame()
    cam = sim.camera(fr)
    assert np.allclose(cam.lookat, sim.ac.state.p)
    assert len(fr.surfaces) > 8
    rt = sim.t / sim.physics_wall
    assert rt > 0.5  # loose (CI machines); the example reports the measured value


def test_follow_view_offsets():
    sys.path.insert(0, str(ROOT / "examples"))
    from _material_common import follow_view

    from src.rendering.scene_renderer import FreeCamera

    base = FreeCamera(lookat=np.array([1.0, 2.0, 3.0]), distance=4.0, azimuth=30.0, elevation=-10.0)
    off = FreeCamera(lookat=np.zeros(3), distance=1.0, azimuth=0.0, elevation=0.0)
    v = follow_view(base, off)
    assert np.allclose(v.lookat, base.lookat) and v.azimuth == 30.0 and v.distance == 4.0
    off.azimuth, off.distance = 15.0, 0.5
    v = follow_view(base, off)
    assert v.azimuth == 45.0 and v.distance == 2.0


def test_free_flight_step_is_finite(glider):
    ac = FlexibleAircraft(glider)
    ac.place([0, 0, 30], v=[11.0, 0, 0])
    for _ in range(300):
        ac.step(GliderControls(throttle=0.2))
    assert np.all(np.isfinite(ac.state.eta)) and np.all(np.isfinite(ac.state.v))


def test_closeup_element_strain_and_lines(glider):
    """Close-up of the first gust: bending strain of the beam elements is zero at rest, linear in the modal coordinates,
    largest at the root, and every wing panel edge points at a valid beam element."""
    from types import SimpleNamespace

    sys.path.insert(0, str(ROOT / "examples" / "l_flexible_wing"))
    import wing_closeup as wc

    sim = SimpleNamespace(cfg=glider)
    st = wc.WingStrain(sim)
    n = glider.wing.n
    assert max(s.max() for s in st.element_strain(np.zeros(n))) == 0.0
    eta = trim(glider, 11.0, 1.0)["eta"]
    s1 = st.element_strain(eta)
    s2 = st.element_strain(2.0 * eta)
    assert np.allclose(s2[0], 2.0 * s1[0]) and s1[0].max() > 1e-5
    assert int(np.argmax(s1[0])) <= 2          # cantilever bending: largest strain near the root
    assert 1e-4 < st.run_max([eta]) < 5e-3     # of the order of 0.1 % for the 1 g trim state
    lines = wc.WingLines(sim, st)
    for h in range(2):
        assert lines.el[h].max() < len(s1[h]) and lines.edges[h].max() < lines.n_vert[h]
    # panels: white at rest, one value per triangle of the lofted skin, red end = 99th percentile over panels and frames
    from src.aero.flexwing.visual import _loft
    fv0 = lines.face_values(st.element_strain(np.zeros(n)))
    assert all(np.all(v == 0.0) for v in fv0)
    half = sim.visual.halves[0]
    assert len(lines.face_el[0]) == len(_loft(half["base"])[1])
    red = lines.red_end([eta, 0.5 * eta])
    allv = np.concatenate([np.concatenate(lines.face_values(st.element_strain(e))) for e in (eta, 0.5 * eta)])
    assert abs(red - np.percentile(allv.astype(np.float32), 99)) < 1e-7 and red <= allv.max()
    assert np.allclose(wc.strain_colors(np.array([0.0, red, 2 * red]), red), [[1, 1, 1], [1, 0, 0], [1, 0, 0]])
    assert wc.EDGE_COLOR == (0.13, 0.13, 0.13)
