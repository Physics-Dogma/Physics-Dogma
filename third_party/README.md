# Third-party assets

## mujoco_menagerie/franka_emika_panda

Franka Emika Panda arm + hand (MJCF, visual and collision meshes) from
[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie),
commit `cda5236` (2026-10-19), Apache-2.0 (see `LICENSE` in that folder).
Copied unmodified: `panda.xml`, `assets/`, `LICENSE`, `README.md`, `CHANGELOG.md`.

The project edits the model only in memory (`src/robot/panda.py`): the two
Panda finger links lose their geoms and the compliant FEM fingers are mounted
on the hand instead.

## scanned_objects

Five household objects from Google Scanned Objects (Downs et al., ICRA 2022) in the
MuJoCo port [kevinzakka/mujoco_scanned_objects](https://github.com/kevinzakka/mujoco_scanned_objects),
commit `6ff8d27` (2022-07-07). Meshes and textures (`model.obj`, `texture.png`) are CC-BY 4.0
(https://creativecommons.org/licenses/by/4.0/); `model.xml` is MIT (`LICENSE_MJCF_MIT`).
Copied unmodified: `Cole_Hardware_School_Bell_Solid_Brass_38`, `Kong_Puppy_Teething_Rubber_Small_Pink`,
`Playmates_nickelodeon_teenage_mutant_ninja_turtles_shredder`, `3D_Dollhouse_Happy_Brother`,
and (2026-10-23, same commit and licence) `Schleich_Lion_Action_Figure`.

Chosen because their cross-section at the grasp height (60–70 mm above the table) is
19–28 mm across the jaw and at most 44 mm along the finger, so the point-contact finger
model is a fair description of the grasp. Only the visual mesh is used (rendering);
the grasp mechanics keep the configured rigid object (mass, friction), with the grasped
width set to the measured cross-section (`src/rendering/scanned_object.py`).

`Schleich_Lion_Action_Figure` (Schleich lion figure, CC-BY 4.0, Google LLC) was added for the
real-material Fin Ray fingers: it replaces the 400 g bell, which no matched-stiffness finger can
hold at the 16 mm jaw limit. Its cross-section 60–70 mm above the table (the mane) is 25.7 mm
across the jaw and 38 mm along the finger; the model is 70 mm tall.

## px4_models

Two vehicles of [PX4/PX4-gazebo-models](https://github.com/PX4/PX4-gazebo-models), commit `e5997f4`
(2026-10-04), BSD 3-Clause: the repository licence (`LICENSE`, PX4 Autopilot for Drones) and, for
`x500` and `x500_base`, their own `LICENSE` (Rudis Laboratories). Copied unmodified: `x500/`,
`x500_base/` (quadcopter: visual meshes, box collisions, four rotor links on revolute joints, 1345
propellers) and `rc_cessna/` (fixed-wing RC plane: body and control-surface meshes, box and cylinder
collisions, a puller propeller on a revolute joint; 1.0 m span, 1.5 kg in `model.sdf`).

Not in the repository (22 MB): `x500_base/meshes/NXP-HGD-CF.dae`, the detailed frame mesh. It is
downloaded from the same commit on first use (`src/aero/wind_tunnel.fetch_px4_file`), or by hand:

    curl -L -o third_party/px4_models/x500_base/meshes/NXP-HGD-CF.dae \
      https://raw.githubusercontent.com/PX4/PX4-gazebo-models/e5997f455e33ec071c7c677fc59a65781de496a4/models/x500_base/meshes/NXP-HGD-CF.dae
