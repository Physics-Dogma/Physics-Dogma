"""Compare Rayleigh damping and reduction at the Figure 4a release and impact settings."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/a_tennis_ball"))
from ball_linear import MASS, floor_face, start_drop
from calibrate_linear import V_IN, first_impact
from dynamic_drop import TennisHoldSim, grip_force_hold, tennis_settings
from tennis_ball import make_object, parse_args, settings


def drop_result(cfg, hold_s):
    obj = make_object(cfg)
    sim = TennisHoldSim(obj, tennis_settings(grip_force_hold(), hold_s=hold_s),
                        arm_dt=.001, ball_dt=cfg["dt"], n_impacts=3, native_coupling=True)
    while not sim.done and sim.t < 30:
        sim.step()
    if sim.failed or len(sim.drop.impacts) < 3:
        raise RuntimeError("Expected three floor contacts")
    t = np.array(sim.drop.t_series)
    z = np.array(sim.drop.zc_series)
    events = sim.drop.impacts
    rise = z - np.interp(events[0]["t_touch"], t, z)
    impacts = []
    for event, following in zip(events[:2], events[1:3]):
        flying = (t >= event["t_touch"]) & (t < following["t_touch"])
        impacts.append({
            "incident_speed_m_s": event["v_in"], "outgoing_speed_m_s": event["v_out"],
            "vertical_com_kinetic_energy_in_J": .5 * MASS * event["v_in"]**2,
            "vertical_com_kinetic_energy_out_J": .5 * MASS * event["v_out"]**2,
            "effective_restitution": event["e"], "peak_rise_mm": 1000 * rise[flying].max(),
            "peak_force_N": event["peak"], "contact_ms": 1000 * (event["t_leave"] - event["t_touch"]),
        })
    if cfg["e_floor"] is None and obj.restitution_log:
        raise AssertionError("Uncapped run changed a separation speed")
    return {"beta_s": cfg["beta"], "speed_cap": cfg["e_floor"], "impacts": impacts}


def damping_work(cfg):
    """Trapezoidal integral of beta v^T K v from 1 mm before impact to separation."""
    obj = make_object(dict(cfg, dt=.000125, e_floor=None))
    floor = floor_face()
    start_drop(obj, .001, V_IN, floor)
    def power():
        return float(cfg["beta"] * obj.vr @ (obj.Kr @ obj.vr))
    work, previous, touched = 0., power(), False
    for _ in range(160):
        force = obj.step([], floor).forces["floor"].normal
        current = power()
        work += .5 * obj.dt * (previous + current)
        previous = current
        touched |= force > 1.
        if touched and force < .01:
            return work
    raise RuntimeError("First impact did not finish")


def main():
    args = parse_args(["--arm", "dynamic", "--no-adaptive"])
    default = settings(args)
    if default["e_floor"] is not None:
        raise AssertionError("Default tennis-ball configuration applies a speed cap")
    old_beta = 5e-5
    drops = {name: drop_result(cfg, args.hold_s) for name, cfg in (
        ("low_damping_uncapped", dict(default, beta=old_beta)),
        ("current_default", default))}
    isolated = []
    for beta in (old_beta, default["beta"]):
        cfg = dict(default, beta=beta)
        row = {"beta_s": beta, "rayleigh_work_ROM_J_at_125us": damping_work(cfg)}
        for key, modes in (("full", None), ("ROM", 40)):
            e, ms, force, _, _ = first_impact(cfg["E"], beta, .0005, rom=modes)
            row[key] = {"effective_restitution": e, "contact_ms": ms, "peak_force_N": force}
        isolated.append(row)
    return {"young_modulus_Pa": default["E"], "robot_drop_1ms": drops,
            "isolated_impact_500us": isolated, "isolated_incident_speed_m_s": V_IN}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
