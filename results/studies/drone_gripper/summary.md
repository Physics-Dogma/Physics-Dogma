finger: 7611 nodes, 1208 hex20 + 0 tet10 (100 % hex by volume), 0 ties, 22833 DOF, mass 13.1 g, strip x = 5 to 70 mm, area 1300 mm²
C (δn, θ, δt per N, M, T):
[[1.67406e-04 3.25861e-03 1.90773e-05]
 [3.25861e-03 1.42860e-01 7.30243e-04]
 [1.90773e-05 7.30243e-04 1.16217e-05]]
symmetry error 1.3e-15; rigid-fit residual (relative RMS) [0.166 0.103 0.104]
(a) rigid flat pushed in 1.0 mm: full FEM N = 179.447 N on 62% of the strip nodes, rigid face N = 10.744 N (-94.0 %)
(b) Winkler K_n = 10.0 N/mm: full FEM N = 4.267 N (face δn 0.573 mm, θ 0.0094), rigid face N = 4.123 N (-3.4 %)
(b) Winkler K_n = 28.5 N/mm: full FEM N = 7.169 N (face δn 0.748 mm, θ 0.0100), rigid face N = 6.300 N (-12.1 %)
(b) Winkler K_n = 100.0 N/mm: full FEM N = 13.194 N (face δn 0.868 mm, θ 0.0080), rigid face N = 8.665 N (-34.3 %)
parcel reduced: linear FEM, implicit dynamics (CMS-POD, 24 static + 6 interior modes), setup 61.3 s, 0.9 ms per 5 ms step
parcel full: linear FEM, implicit dynamics, setup 61.3 s, 35.1 ms per 5 ms step
  step 240: finger N left 17.282 / 14.732, finger N right 17.282 / 14.732, pad N left 0.000 / 0.000, pad N right 0.000 / 0.000, fingers Fz 3.236 / 3.236, pads Fz 0.000 / 0.000, support N 0.000 / 0.000, max deformation 0.001 / 0.001
  step 499: finger N left 16.823 / 14.536, finger N right 16.823 / 14.536, pad N left 8.769 / 7.716, pad N right 8.769 / 7.716, fingers Fz 2.115 / 2.388, pads Fz 1.121 / 0.849, support N 0.000 / 0.000, max deformation 0.001 / 0.001
  node displacement at the end: max difference 0.195 mm (22.9% of the largest)
