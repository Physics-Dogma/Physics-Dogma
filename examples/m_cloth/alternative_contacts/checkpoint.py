"""Recover a long run with its own accepted material, contact and controller state."""
from pathlib import Path
import numpy as np


def save(path, scene, history, marker_origin):
    arm = scene.robot
    control = arm.ctrl
    state = dict(x=scene.cloth.x, v=scene.cloth.v, tick=scene.tick, t=scene.t,
                 warm=scene.cloth.qacc_warm, z=arm.z, zd=arm.zd, tau=arm.tau,
                 torque_previous=control.tau_prev, held_torque=scene._hold,
                 grip_mode=control.grip_mode, grasp_state=control.grasp_state,
                 grip_speed=control.v_grip, reached=control._reached, slow=control._slow,
                 pad_forces=scene.F, pad_moments=scene.Mo, pad_centers=scene.c,
                 marker_origin=np.empty((0,2)) if marker_origin is None else marker_origin)
    for key in ('warm','torque_previous','held_torque'):
        if state[key] is None:
            state[key] = np.empty(0)
    if hasattr(scene.cloth, "checkpoint_state"):
        for key,value in scene.cloth.checkpoint_state().items():
            state["contact_"+key] = value
    for key,value in history.items():
        state["history_"+key] = np.asarray(value)
    temporary = Path(str(path)+".tmp")
    with temporary.open("wb") as out:
        np.savez(out, **state)
    temporary.replace(path)


def restore(path, scene, history):
    arm = scene.robot
    control = arm.ctrl
    with np.load(path,allow_pickle=False) as z:
        scene.tick=int(z["tick"])
        scene.t=scene.cloth.t=float(z["t"])
        scene.cloth.x,scene.cloth.v=z["x"],z["v"]
        scene.cloth.qacc_warm=z["warm"] if z["warm"].size else None
        arm.z,arm.zd,arm.tau=z["z"],z["zd"],z["tau"]
        control.tau_prev=z["torque_previous"] if z["torque_previous"].size else None
        scene._hold=z["held_torque"] if z["held_torque"].size else None
        control.grip_mode,control.grasp_state=str(z["grip_mode"]),str(z["grasp_state"])
        control.v_grip,control._reached,control._slow=float(z["grip_speed"]),bool(z["reached"]),int(z["slow"])
        scene.F,scene.Mo,scene.c=z["pad_forces"],z["pad_moments"],z["pad_centers"]
        if hasattr(scene.cloth,"restore_checkpoint_state"):
            scene.cloth.restore_checkpoint_state({k[8:]:z[k] for k in z.files if k.startswith("contact_")})
        for key,values in history.items():
            values.extend(z["history_"+key])
        return z["marker_origin"] if z["marker_origin"].size else None
