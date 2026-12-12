#!/usr/bin/env python
"""MuJoCo 3.16 speed of a 25 cm cloth (cotton areal mass) dropped on a sphere, 1 core, dt 2 ms, 100 iterations, integrator
discrete: StVK membrane + bending (elastic2d="both") or the edge-constraint cloth (<edge equality="true"/>, implicitfast), Newton
and CG. Run with the conda env that has mujoco (e.g. compliant_finger); numbers measured by the main agent on the idle machine are
in survey.md section 1(e). MuJoCo is only a reference here; the simulator does not use it."""
import mujoco, time, sys
def model(n, young, thick, solver, its, mode):
    integ = "discrete" if mode!="edge" else "implicitfast"
    L=0.25; sp=L/(n-1); mass=0.1036*L*L
    el = f'<elasticity young="{young}" poisson="0" thickness="{thick}" elastic2d="{mode}"/>' if mode!='edge' else '<edge equality="true"/>'
    return f'''<mujoco><option timestep="0.002" solver="{solver}" iterations="{its}" integrator="{integ}"/>
<worldbody><geom type="plane" size="1 1 .1"/><geom type="sphere" size="0.06" pos="0 0 0.08"/>
<flexcomp name="c" type="grid" count="{n} {n} 1" spacing="{sp} {sp} {sp}" pos="0 0 0.3" radius="0.001" dim="2" mass="{mass}">
 {el}<contact selfcollide="auto" condim="3" solref="0.003 1"/></flexcomp></worldbody></mujoco>'''
for n in (11,21,41):
  for mode,young in (('both',3.5e7),):
    for solver in ('Newton','CG'):
      try:
        m=mujoco.MjModel.from_xml_string(model(n,young,1.8e-4,solver,100,mode)); d=mujoco.MjData(m)
      except Exception as e: print(n,mode,solver,'ERR',str(e)[:120]); continue
      for _ in range(20): mujoco.mj_step(m,d)
      t=time.perf_counter(); k=250
      for _ in range(k): mujoco.mj_step(m,d)
      dt=(time.perf_counter()-t)/k
      print(f"n={n}x{n} {mode:5s} {solver:6s} {dt*1e3:7.2f} ms/step  RTF {m.opt.timestep/dt:6.3f}  ncon {d.ncon}  zmin {d.flexvert_xpos[:,2].min():.3f}")
