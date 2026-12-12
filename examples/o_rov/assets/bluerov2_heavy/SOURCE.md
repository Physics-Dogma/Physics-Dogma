# BlueROV2 Heavy: sources of geometry and data

Every file below was downloaded on 2026-11-23. SHA-256 of the files as stored here.

## Geometry (real vehicle)

| file | what | origin | licence |
|---|---|---|---|
| `raw/HD_world_BlueROV.x3d` (sha256 `acb3b507...3337ff60`) | tessellated CAD assembly `BROV2-HEAVY-ASM-BROV2-HEAVY-R1` of the BlueROV2 Heavy (Blue Robotics' own assembly name, revision R1): frame, 8 T200 thrusters with propellers, 4" electronics tube, 3" battery tube (thin walls whose end caps leave 2 to 4 mm crevices), the six blue fairing shells (part name `Buoyancy_Tank`; the foam blocks under them are not in the assembly), 4 Lumen lights; 1.20 M triangles, 24 named parts. For the hydrodynamics the enclosures and fairings are closed by convex hulls (`hydro_parts`, ../../research.md): 14.9 L against the measured 13.4 to 13.5 L | the HD visualisation world of the open-source ROV Simulator of von Benzon et al. (2022), `ROV Simulator 2024a_1.mlappinstall` from https://github.com/ROV-Simulator/ROV-Simulator (path inside the package: `fsroot/Dependencies/Animation/HD_world_BlueROV.x3d`) | the GitHub repository states no licence; the paper that publishes the simulator is CC BY 4.0; the CAD itself is Blue Robotics' (see below). Used here for research simulation only; not redistributed. |
| `raw/ROV Simulator 2024a_1.mlappinstall` (sha256 `fa018770...fbce812d`) | the whole simulator package (MATLAB app, a zip archive): Simulink model, parameter files, meshes | https://github.com/ROV-Simulator/ROV-Simulator/raw/main/ROV%20Simulator%202024a_1.mlappinstall | as above |
| `raw/BlueROV2Heavy.stl` (sha256 `11eb6cb0...f0eaecb6`) | the simulator's coarse vehicle mesh (13 k triangles, not closed), not used | same package, `fsroot/Dependencies/Animation/` | as above |
| `raw/BROV2-HEAVY-FILES.zip` (sha256 `9a39dbb9...20dddbd3`) | Blue Robotics' Heavy-kit part files (fairing, thruster guard, machined buoyancy foam; STEP/IGES/STL/SLDPRT, 2018-06-19) | https://cad.bluerobotics.com/BROV2-HEAVY-FILES.zip, linked from https://bluerobotics.com/learn/technical-reference/ | no licence stated by Blue Robotics (their product documentation is CC BY-SA 4.0, their original enclosure designs CC BY 4.0; the vehicle CAD files carry no statement). Publicly downloadable from the manufacturer. Kept as a cross-check of the parts; not used directly. |
| (not stored, 376 MB) `BLUEROV2-R4.zip` | the standard (6-thruster) BlueROV2 R4 assembly as STEP/IGES/SLDPRT | https://cad.bluerobotics.com/BLUEROV2-R4.zip | as above. Not used: it is the standard vehicle, not the Heavy whose coefficients are published. |
| `bluerov2_heavy_body.npz` | derived: the X3D assembly baked into one triangle list (`src/rov/vehicle_mesh.py`), in the body frame (x forward, y starboard, z down, origin at the centre of the bounding box), per-triangle CAD colour and part index | this repository | derived from the above |

Check of the geometry against the manufacturer's data: the bounding box of the assembly is 457.3 x 575.0 x 253.8 mm
(length x width x height); Blue Robotics' technical reference gives 457 x 575 x 254 mm for the BlueROV2 Heavy.
Axes of the X3D assembly: x forward (lights and camera dome at +x), y up (buoyancy foam on top), z to starboard (parts
named `*_FR`, `*_BR` at +z).

## Hydrodynamic and vehicle parameters

| file | what | origin | licence |
|---|---|---|---|
| `raw/jmse_10_01898.pdf` (sha256 `fb7c9ffb...9cd94904`) | von Benzon, Sorensen, Uth, Jouffroy, Liniger, Pedersen (2022), "An Open-Source Benchmark Simulator: Control of a BlueROV2 Underwater Robot", J. Mar. Sci. Eng. 10(12), 1898, doi:10.3390/jmse10121898. Table A1: mass 13.5 kg, volume 0.0134 m^3 (0.0135 in the simulator's parameter file), inertia 0.26 / 0.23 / 0.37 kg m^2 (CAD), r_b = (0, 0, -0.01) m, added mass (Eidsvik's empirical method from DNV data), linear and quadratic damping (identified in a 6.1 m pool, 1.15 m deep), thruster layout, T200 force polynomial (eq. 18) and thruster dynamics K(s) (eq. 19), tether data | Aalborg University repository https://vbn.aau.dk/ws/portalfiles/portal/505520780/jmse_10_01898.pdf | CC BY 4.0 |
| `raw/rovsim_parameters/*.mat` | the parameter files of the simulator (`Robots.mat`: BlueROV2_Heavy; `TAM.mat`: the 6 x 8 thrust configuration matrix; `thrusterLimit.mat`: +-30 N; `Environments.mat`; `External_forces.mat`: tether, current) | the simulator package above, `fsroot/Parameters/` | as above |
| `raw/refs/ThesisWu2018.pdf` (sha256 `da7a4979...54f177b9`) | Chu-Jou Wu (2018), "6-DoF Modelling and Control of a Remotely Operated Vehicle", Flinders University. Tables 5.1 to 5.3 (BlueROV2 Heavy: m 11.5 kg, added mass and damping taken over from Sandoy's BlueROV study, not measured on the Heavy; the thesis says the planned identification experiments could not be done), Table 4.2 (thruster moment arms) | https://flex.flinders.edu.au/file/27aa0064-9de2-441c-8a17-655405d5fc2e/1/ThesisWu2018.pdf | thesis, publicly available from the university repository (copyright of the author) |
| `raw/refs/bluerobotics_bluerov2_product_page_2026-11-23.txt` | text of the BlueROV2 product page with its specification table: standard BlueROV2 457 x 338 x 254 mm, maximum forward speed 1.5 m/s, forward bollard thrust (45 deg) 9 kgf, vertical 7 kgf, lateral 9 kgf, depth rating 100 m (acrylic) / 300 m (aluminium tubes), tether 7.6 mm (standard) or 4.0 mm (slim), neutral in fresh water, slightly positive in salt water | https://bluerobotics.com/store/rov/bluerov2/ | manufacturer's web page (copyright Blue Robotics); facts quoted |

| `digitized/vonbenzon2022_fig5_surge50.json` | von Benzon 2022 Figure 5 (surge, 50 % open-loop input: measured and simulated integral of the surge velocity, the input), digitised from the vector paths of the PDF page (pdftocairo -svg; axis ticks for the scale) | derived from the paper | CC BY 4.0 (the paper) |
| not obtained | Li, Cao, Li, Ingram & Kiprakis (2020), "Numerical Modelling and Experimental Testing of the Hydrodynamic Characteristics for an Open-Frame Remotely Operated Vehicle", J. Mar. Sci. Eng. 8, 688 (BlueROV2 loads in the FloWave tank): the publisher and the university repository refused automated downloads | | CC BY 4.0 |

## T200 thruster

| file | what | origin | licence |
|---|---|---|---|
| `../t200/T200-Public-Performance-Data-10-20V-September-2019.xlsx` (sha256 `1399b76d...73285085`) | Blue Robotics' bollard test of the T200: PWM 1100 to 1900 us in steps of 4 us at 10, 12, 14, 16, 18, 20 V: rpm, current, power, force (kgf); at 16 V the force runs from -4.07 kgf (reverse) to +5.25 kgf | https://cad.bluerobotics.com/T200-Public-Performance-Data-10-20V-September-2019.xlsx, linked from https://bluerobotics.com/store/thrusters/t100-t200-thrusters/t200-thruster-r2-rp/ | manufacturer's public performance data, no licence stated |
| `../t200/T200_<V>V.csv` | the same sheets as CSV (columns pwm_us, rpm, current_A, voltage_V, power_W, force_kgf, efficiency_g_per_W) | derived | |
