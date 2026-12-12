# R160 subway car: source and license

* Model: "R160 Subway Car", version 4 (modified 2023-09-27), owner Open Robotics, author Cole Biesemeyer
  (model.config of the download).
* Source: Gazebo Fuel, https://app.gazebosim.org/OpenRobotics/fuel/models/R160%20Subway%20Car
  (metadata: https://fuel.gazebosim.org/1.0/OpenRobotics/models/R160%20Subway%20Car,
  download: https://fuel.gazebosim.org/1.0/OpenRobotics/models/R160%20Subway%20Car/4/R160%20Subway%20Car.zip,
  no login needed). Downloaded 2026-11-19.
* License: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/ (field `license_name` of the Fuel metadata).

## Attribution

"R160 Subway Car" by Open Robotics (Cole Biesemeyer), Gazebo Fuel, licensed under CC BY 4.0.
Modified: converted to metres and to the simulator's frame, split into car body, underframe, bogies, wheelsets and
axle boxes, textures reduced to 2048 px JPEG (albedo only); for the rail-joint video it is also lengthened (door-window
bays repeated) and its bogies and wheels scaled to the simulated vehicle.

## Files

* `r160_parts.npz`: the parts (vertices, triangles, texture coordinates, normals) and the measured axle positions, wheel
  radius and wheelbase (`meta_json`); written by `scripts/mechanics/prepare_r160_visual.py` from the downloaded model.
* `body.jpg`, `interior.jpg`, `undercarriage.jpg`: the albedo textures (from `Body_Albedo.png`, `Interior_Albedo.png`,
  `Undercarriage_Albedo.png`), 2048 px.

To rebuild: unzip the download into a folder and run
`python scripts/mechanics/prepare_r160_visual.py --src <folder>`.
