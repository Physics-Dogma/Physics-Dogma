# WAM-V 16 assets: sources and licence

Downloaded 2026-11-23 for the boat example (examples/boat, default vessel of boat.py).

## Files from the Virtual RobotX simulator (VRX)

Repository: https://github.com/osrf/vrx (Open Source Robotics Foundation), licence **Apache License 2.0** (copy in
`LICENSE` here; the repository has no NOTICE file). Package `wamv_description` version 1.3.0 (package.xml; authors Brian
Bingham, Carlos Aguero; maintainers Carlos Aguero, Jose Luis Rivero).

Shallow clone of the main branch at commit `7609d1bd90ce7edb29d040a082f949e8b089c864` (2026-01-26; latest release tag
v3.1.2). Copied unchanged:

| file here | path in the repository |
|---|---|
| WAM-V-Base/mesh/WAM-V-Base.dae | vrx_urdf/wamv_description/models/WAM-V-Base/mesh/ |
| WAM-V-Base/mesh/WAM-V_Albedo.png, WAM-V_Normal.png, WAM-V_Roughness.png, WAM-V_Metalness.png, WamV.png | same folder |
| engine/mesh/engine.dae | vrx_urdf/wamv_description/models/engine/mesh/ |
| propeller/mesh/propeller.dae | vrx_urdf/wamv_description/models/propeller/mesh/ |
| upstream/wamv_base.urdf.xacro | vrx_urdf/wamv_description/urdf/ |
| upstream/engine.xacro | vrx_urdf/wamv_description/urdf/thrusters/ |
| upstream/wamv_aft_thrusters.xacro, wamv_gazebo_thruster_config.xacro | vrx_urdf/wamv_gazebo/urdf/thruster_layouts/ |
| upstream/wamv_gazebo_dynamics_plugin.xacro | vrx_urdf/wamv_gazebo/urdf/dynamics/ |

SHA-256 of every file: `SHA256SUMS` here (`sha256sum -c SHA256SUMS`). From the release tag **1.0.0** (2019, the version
described by Bingham et al. 2019), raw files from https://raw.githubusercontent.com/osrf/vrx/1.0.0/:

| file here | path at tag 1.0.0 |
|---|---|
| upstream/vrx-1.0.0_wamv_gazebo_dynamics_plugin.xacro | wamv_gazebo/urdf/dynamics/ (xU 51.3, xUU 72.4, yV 40, nR 400, ...) |
| upstream/vrx-1.0.0_wamv_gazebo_thruster_config.xacro | wamv_gazebo/urdf/thruster_layouts/ (GLF mapping, +250 / -100 N) |
| upstream/vrx-1.0.0_usv_gazebo_thrust_plugin.cc | usv_gazebo_plugins/src/ (the GLF coefficients) |

Apache 2.0 allows use, modification and redistribution with the licence and attribution kept: this folder keeps the
licence text and this attribution; the meshes and textures are used unmodified (they are only loaded, scaled from
centimetres to metres and posed at run time).

## Published data used (read, not redistributed)

* E. I. Sarda, H. Qu, I. R. Bertaska, K. D. von Ellenrieder (2016), "Station-keeping control of an unmanned surface vehicle
  exposed to current and wind disturbances", Ocean Engineering 127, 305-324, doi:10.1016/j.oceaneng.2016.09.037; preprint
  arXiv:1702.04941 (Table 1 particulars, Table 2 bollard pull, Fig. 5 drag fit, Figs. 6 to 8 acceleration, circle and
  zig-zag trials of the WAM-V USV16).
* B. Bingham et al. (2019), "Toward maritime robotic simulation in Gazebo", Proc. MTS/IEEE OCEANS 2019 Seattle,
  doi:10.23919/OCEANS40490.2019.8962724 (the VRX vessel model; its parameters are those of the VRX 1.0.0 files above).
* Marine Advanced Robotics, "2022 RobotX Challenge 16' WAM-V USV" specification sheet (RoboNation, 2021): length 485 cm,
  beam 244 cm, 154 kg as delivered with no-load draft 8.9 cm, full load 374 kg with draft 16.5 cm (both "estimated").
* Marine Advanced Robotics, "Owner's operation and service manual, Maritime RobotX Challenge WAM-V USVx", rev. 1 (RoboNation,
  2019): component weights (payload tray 24.7 kg, rear arch 15.2 kg, front arch 5.0 kg, suspension 2 x 7.5 kg, skis 2 x 19.3
  kg, hulls 2 x 9 kg), hull diameter 42.6 cm.
