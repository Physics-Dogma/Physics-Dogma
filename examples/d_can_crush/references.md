# Can crush example: reference data

Target: empty US 12 fl oz (355 ml) aluminum can, 202/211, crushed axially between flat platens.
Tags: [S] = sourced value, [D] = derived by us from sourced values, [E] = our estimate or memory of general knowledge, not verified against a primary source.

Primary source used heavily (open access, full text read):

- Hanafusa, T. (1996). *Aluminum Can Technology to Maintain Competitiveness by Reducing Cost.* M.S. thesis, School of Packaging, Michigan State University. https://d.lib.msu.edu/etd/29790 (PDF: https://d.lib.msu.edu/etd/29790/OBJ/download). Data are from Mitsubishi Materials Corp. measurements of commercial US cans (Table 6-2, "Can body dimension and performance example, 202/211", average of 3 cans per lot). Cited below as [Hanafusa 1996].

## 1. Geometry (202/211, 355 ml)

| Item | Value (mm) | Tag | Source / note |
|---|---|---|---|
| Body outer diameter | 66.0 (65.97 to 66.13, 3 US lots) | S | Hanafusa 1996, Table 6-2 (211 nominal = 2 11/16 in = 68 mm is the flange/seam size, not the body) |
| Can height, body without end (empty) | 122.3 to 122.4 | S | Hanafusa 1996, Table 6-2 (lots A, B, C) |
| Flange width | 2.1 to 2.24 | S | Hanafusa 1996, Table 6-2 |
| Bottom (dome) depth | 10.0 to 10.7 (typ. 10.3) | S | Hanafusa 1996, Table 6-2 |
| Bottom base (standing ring contact) diameter | 47.3 to 48.7 (typ. 47.7) | S | Hanafusa 1996, Table 6-2 |
| Internal volume | 383 ml | S | Hanafusa 1996, Table 6-2 |
| Neck length (thick-wall zone before necking) | about 21 | S, from the weight calc in Hanafusa 1996, ch. 6 ("2.11 x 6.61 pi x 0.0160 x 2.72"), so 2.11 cm. Value is before neck forming; necking shortens/stretches slightly | 
| Transition neck to thin wall | about 6 | S | same calc, 0.6 cm zone, thickness 0.160 to 0.104 mm |
| Thin-wall straight zone | about 78 | S | same calc, 7.8 cm at 0.0104 cm |
| Transition thin wall to bottom | about 10 | S | same calc, 1 cm zone, thickness 0.104 to 0.299 mm |
| Neck outer diameter at top (202 end seam region) | about 52 to 54 | E | 202 = 2 2/16 in = 54.0 mm nominal seam diameter (patent US 2003/0121920 states 202 as 2-2/16 in, https://patents.justia.com/patent/20030121920); exact neck OD and the number of die-neck steps (typically 10 to 14, 211 to 202) not found, our estimate |
| Neck taper profile | smooth taper from 66.0 to about 52 to 54 over about 15 to 20 mm height, ends in 2 mm flange | E | not found in a primary source; Hanafusa gives only the 21 mm thick-wall length before necking |
| Dome profile | central dome, radius of curvature about 40 to 50 mm, toroidal standing ring radius about 2 to 3 mm, contact diameter 47.7 mm, depth 10.3 mm | E (depth and diameter are S) | no source with the radii; fit your own arc through the sourced depth and diameter |
| Lid (end) diameter | 202 = 54.0 nominal | S (patent above) | |
| Lid countersink depth / width | about 3 to 4 deep, about 3 wide; chuck wall angle about 20 to 25 deg | E | Hanafusa 1996 mentions deeper countersink designs qualitatively only; see also patents US 7100789 and US 6460723 for end profiles (not dimensioned here) |

Note: in the industry column-strength test the can is empty and the end is not seamed on (can body, open top with flange) or is tested as seamed, depending on the lab. The Hanafusa value (below) is for the empty body. Decide explicitly whether to model the lid. A seamed lid stiffens the neck and shifts the first fold away from the neck.

## 2. Wall thickness distribution

| Region | Thickness (mm) | Tag | Source |
|---|---|---|---|
| Thin wall (mid wall, about 78 mm long) | 0.099 to 0.104 (typ. 0.103) | S | Hanafusa 1996, Table 6-2. Historical: 0.165 (1965), 0.107 (1990), 0.102 (1994) |
| Neck (thick wall), as measured after necking | 0.176 to 0.185 | S | Hanafusa 1996, Table 6-2 |
| Neck (thick wall) before necking | 0.160 | S | Hanafusa 1996, ch. 6 weight calc |
| Wall thickness gradient, neck to thin wall | 0.160 to 0.104 over about 6 mm | S | same calc (linear taper assumed in the source) |
| Wall thickness gradient, thin wall to dome | 0.104 to 0.299 over about 10 mm | S | same calc |
| Bottom dome | 0.284 to 0.299 (typ. 0.29) | S | Hanafusa 1996, Table 6-2. Historical 0.495 (1965) to 0.292 (1994) |
| Lid (202 end, stock) | 0.224 (0.0088 in); 0.203 possible for a 200 end | S | Hanafusa 1996, ch. 7 discussion of 200 versus 202 ends. Modern lids may be a few percent thinner |
| Hoop/axial wall thickness variation within thin wall | about plus/minus 0.003 | E | typical ironing scatter, not sourced |

## 3. Material

Body: 3004-H19 (or 3104-H19), after ironing and paint bake. Lid: 5182-H19.

| Property | Body 3004-H19 | Lid 5182-H19 | Tag / source |
|---|---|---|---|
| Young's modulus | 69 to 70 GPa | 70 GPa | E (handbook value; Baksa et al. 2020 used 73 GPa, Poisson 0.33 for an Al 99.5 aerosol can) |
| Poisson ratio | 0.33 | 0.33 | E; Baksa et al. 2020 give 0.33 |
| Density | 2720 to 2730 kg/m3 | 2650 kg/m3 | S for body (Hanafusa 1996 uses 2.72 and 2.729 g/cm3); lid E |
| Yield (proof) as rolled | 28.0 kgf/mm2 = 275 MPa | 40.1 kgf/mm2 = 393 MPa | S, Hanafusa 1996 Tables 3-2 and 3-4 (Alcoa data) |
| Yield after bake (204 C, 20 min) | 25.9 kgf/mm2 = 254 MPa | n/a | S, same table. Use this for a finished can |
| Ultimate (tensile) as rolled / after bake | 30.8 / 27.8 kgf/mm2 = 302 / 273 MPa | 48.2 kgf/mm2 = 473 MPa | S, same tables |
| Elongation | 5 % | 4 % | S, same tables |
| Finished-can wall tensile strength, from hardness | about 29 to 30 kgf/mm2 (about 290 MPa) | | S, Hanafusa 1996 (bottom material, 98.9 Hv gives 29.8 kgf/mm2); thin wall is stronger than the sheet because ironing work hardens it (our reading) |
| Anisotropy | Rolling direction UTS is higher than cross direction by less than 10 % for can body alloys; 15 % higher hoop yield claimed by a non-peer-reviewed blog (not used) | | S for the 10 % (Hanafusa 1996). Start isotropic. Earing in the cup does not matter for the finished wall |

Hardening law for J2 (isotropic start). These are our fit [E] through the sourced yield 254 MPa, bake UTS 273 MPa and 5 % elongation, because no primary source with a measured true stress curve for the ironed wall was found.

- Voce: sigma_y(eps_p) = 254 + 25 (1 - exp(-60 eps_p)) MPa, i.e. saturating near 279 MPa. Tabulated: eps_p = 0: 254; 0.005: 260; 0.01: 265; 0.02: 272; 0.04: 277 MPa.
- Alternative for the thin ironed wall (higher strength, nearly perfectly plastic): sigma_y about 270 to 290 MPa, very low hardening. Because the wall is already heavily cold worked, hardening is small, and the fold response is dominated by sigma_y and thickness.
- Strain-rate effects are negligible for 3004 at quasi-static rates.

## 4. Axial crush experiments, simulations, standards

Measured column (axial) strength of empty cans [S]:

- Hanafusa 1996, Table 6-2: empty 202/211 US cans, column strength 130.35, 132.50, 129.00 kgf (lots A, B, C), 128.7 kgf (lot D, 204 end, taller can). That is 1263 to 1300 N, mean about 1285 N (about 290 lbf), peak (buckling) load. Fitted relation: column strength (kgf) = 1257 x t_thin(mm) + 3.3 (about proportional to thin wall thickness). Loading speed and the platen type are not stated there.
- Industry standard level: US aluminum beverage can column strength specs are 90.7 to 136.1 kgf (200 to 300 lbf), i.e. 890 to 1335 N. The expected seamer peak load is about 68 kgf (150 lbf, 670 N), and newer seamers about 27 kgf (60 lbf). Source: Hanafusa 1996, citing ref (6-3) therein. No ASTM or ISO standard was found; this is an industry in-house test (axial load between flat platens at constant displacement).
- Collapse mode in the die-necking context: the wall bends inward in a local region (Hanafusa 1996). Necking loads are 45 to 90 kgf (100 to 200 lbf) with 2 to 3 kgf/cm2 internal air pressure supporting the wall.
- Fold pattern: not described in detail by a primary source for an empty 211 can. Novelis work (Weiser et al., 14th European LS-DYNA Conference 2023, https://www.dynalook.com/conferences/14th-european-ls-dyna-conference-2023/forming/weiser_novelis.pdf, could not be opened by us; known only from a search summary) distinguishes two axial modes: sidewall buckling (imperfection sensitive) and bottom "squat" (axisymmetric buckling of the dome zone when the sidewall is strong enough). Practical expectation [E]: a diamond/non-axisymmetric dimple pattern in the thin wall right below the neck taper transition, or the axisymmetric squat of the dome, whichever is weaker; then progressive folds.
- Hegadekatte, V., Shi, Y. (2011). Buckling of beverage cans under axial loading. SIMULIA India Regional Users Meeting. Excerpt: https://shellbuckling.com/presentations/compoundStructures/pages/page_153.html. Abaqus and LS-DYNA, ideal and dented cans; in tests, sidewall buckling in 2 of 11 undented cans (the rest failed in other modes); Abaqus did not predict sidewall buckling for dented cans, LS-DYNA did in some cases. Only a summary was accessible.
- Sawant, D.A., Venkatesh, M.A. (2016). Buckling and crushing analysis of cylindrical aluminium cans and optimizing the parameters affecting crush strength using FEM. Int. Res. J. Eng. Technol. 3(6), 3081-3085. Not accessed; reference only.
- Bielenberg, Magner, Reid (Univ. of Nebraska), Sidewall indentation and buckling of deformed aluminum beverage cans, 2nd Int. LS-DYNA Users Conf. 2000, https://www.dynalook.com/conferences/international-conf-2000/session10-3.pdf. Could not open; LS-DYNA shell model with tests, known only from search summary. Check for element size and imperfection data.
- Baksa, A., Gonczi, D., Kiss, L.P., Kovacs, P.Z., Lukacs, Z. (2020). Experimental and numerical investigations on the stability of cylindrical shells. J. Eng. Studies Res. 26(4), 34-39. https://jesr.ub.ro/1/article/download/233/219/431. Aerosol can (not a beverage can): OD 45 mm, t 0.34 mm, height 120 mm, Al 99.5, yield 120 MPa, E 73 GPa, nu 0.33; S4R shells in Abaqus 6.13, Riks; imperfections from superposed eigenmodes with deviation within +0.02/-0.01 mm; plates quasi-static in small displacement increments; perfect 6.3 kN, imperfect 5.3 to 5.6 kN, test slightly lower. Takeaway for us: tolerance-level eigenmode imperfections cut the peak by about 11 to 16 %.
- Another Novelis/Constellium/Alcoa LS-DYNA literature (Dick, Alcoa 1994; Brodawka, Can Pack; El Mouss, Constellium 2025) uses shells with about 0.25 mm in-plane radial mesh size for can forming and 5 integration points; the Dynalook 2004 paper cited an initial thickness of 0.0058 in for a can model. Not verified for axial crush.
- No published load vs displacement curve for post-peak crushing of an empty 355 ml can was found. Expected shape [E]: elastic rise to the peak at about 1.0 to 1.3 kN within about 0.2 to 0.5 mm of platen travel, a sharp drop (typically to 30 to 50 % of the peak) as the first dimple/fold forms, then an oscillating plateau, one oscillation per fold, with a mean in the few hundred N range.
- Speed: use quasi-static, e.g. 1 to 10 mm/min in a test; in explicit FEM, ramp the platen smoothly to a speed of a few m/s with mass scaling off and kinetic energy under about 1 to 2 % of internal energy.

## 5. Thin cylinder buckling theory, evaluated for the can

Inputs: R = 33.0 mm (mid-surface of the thin wall), t = 0.103 mm, E = 69 GPa, nu = 0.33, sigma0 about 265 MPa (flow stress, between yield 254 and UTS 273), D = 66 mm mean.

- Classical axial buckling stress: sigma_cl = E t / (R sqrt(3 (1 - nu^2))) = 0.605 E t / R = 0.605 x 69000 x 0.103 / 33.0 = 130 MPa. Force P_cl = sigma_cl x 2 pi R t = 130 x 21.4 mm2 = 2.78 kN. [D] (formula standard; Timoshenko, Gere; NASA SP-8007)
- Knockdown, NASA SP-8007 (1965, rev. 1968; Rev. 2 2020, https://ntrs.nasa.gov/api/citations/20205011530/downloads/20205011530%20Rev%202FINALa%201-2023.pdf): gamma = 1 - 0.901 (1 - exp(-phi)), phi = (1/16) sqrt(R/t). The 0.901 form was confirmed by search (NASA NTRS 20120008172); the phi definition is from our memory [E]. phi = (1/16) sqrt(320) = 1.12, gamma = 0.39, so P_design = 0.39 x 2.78 = 1.09 kN [D]. This lower-bound number is very close to the measured can column strength 1.26 to 1.30 kN (Hanafusa). The can is not a lower bound case (imposed displacement, thickness gradient, dome and neck support), so test values slightly above it are plausible. Practical range for a simulation with small imperfections: gamma 0.4 to 0.5, peak 1.1 to 1.4 kN.
- Yield check: sigma_cl (130 MPa) is below the flow stress (265 MPa), so the first buckle is elastic, consistent with Baksa et al. 2020 ("buckling always initiated in the elastic range"). Squash load sigma0 x pi D t = 265 x 21.4 = 5.7 kN, so the peak is about 23 % of squash.
- Axisymmetric buckle half-wavelength: lambda = pi (R t)^0.5 / (12 (1 - nu^2))^0.25 = 1.72 sqrt(R t) = 1.72 x sqrt(33.0 x 0.103) = 3.2 mm [D]. Full wave 6.4 mm. Mesh requirement: at least about 6 to 8 elements per half-wave, so 0.4 to 0.5 mm or finer in the thin wall in the zone where folds form (about 0.25 mm like the industry forming models is safe). Circumferential: diamond mode has about 2 pi R / (2 x about 5 to 6 mm) = 15 to 20 waves around, so at least 100 to 150 elements around the circumference (about 1.4 to 2 mm at the minimum, 0.5 mm preferred).
- Mean crush load of thin tubes, axisymmetric (concertina) mode. Formulas from memory [E]; search confirmed only the bibliographic items and a related coefficient (Alexander revisited, Wierzbicki et al. 1992: Fm = 22.27 M0 sqrt(D/t)), not the 25.2 / 15.09 pair.
  - Alexander, J.M. (1960). An approximate analysis of the collapse of thin cylindrical shells under axial loading. Q. J. Mech. Appl. Math. 13(1), 10-15. Pm = 6 sigma0 sqrt(D) t^1.5 (about 24 M0 sqrt(D/t) with M0 = sigma0 t^2 / 4).
  - Abramowicz, W., Jones, N. (1984). Dynamic axial crushing of circular tubes. Int. J. Impact Eng. 2(3), 263-281. Pm / M0 = 25.2 sqrt(D/t) + 15.09 (axisymmetric, quasi-static).
  - With M0 = 265 x 0.103^2 / 4 = 0.70 N (per mm, N mm / mm), sqrt(D/t) = 25.3: Alexander about 6 x 265 x sqrt(66) x 0.103^1.5 = 6 x 265 x 8.12 x 0.0331 = 430 N; Wierzbicki 22.27 form gives 400 N; Abramowicz-Jones gives 0.70 x (25.2 x 25.3 + 15.09) = 460 N. [D]
  - Mean over a plateau for the can: 400 to 460 N from theory. These formulas ignore the thickness variation and the diamond mode (for large D/t about 640 the real mode is diamond or mixed, usually with a lower mean than the concertina value). So 250 to 450 N is the sensible validation window [E].

## 6. Recommended parameter set

| Group | Parameter | Value | Tag |
|---|---|---|---|
| Geometry | Body OD, height | 66.0 mm, 122.3 mm (body, open top with flange) | S |
| | Thin wall straight zone | about 78 mm | S |
| | Neck: thick wall about 21 mm before necking; taper to about 52 to 54 mm OD over about 15 to 20 mm | | S/E |
| | Dome | depth 10.3 mm, standing ring diameter 47.7 mm, radius of ring 2 to 3 mm | S/E |
| | Flange width | 2.2 mm | S |
| Thickness | Thin wall | 0.103 mm | S |
| | Neck / top wall | 0.18 mm (0.16 before necking) | S |
| | Transition neck to thin wall | 6 mm linear 0.18 to 0.104 | S |
| | Transition thin wall to dome | 10 mm linear 0.104 to 0.29 | S |
| | Dome | 0.29 mm | S |
| | Lid (if modelled) | 0.224 mm, 5182-H19, diameter 54 mm | S/E |
| Material (body) | E, nu, rho | 69 GPa, 0.33, 2720 kg/m3 | E/S |
| | Yield, hardening | 254 MPa, Voce +25 MPa, rate-independent, isotropic J2 | S/E |
| | Failure | none initially (elongation 5 %; ironed wall can tear at fold crests, not needed) | |
| Material (lid) | E, nu, rho, yield | 70 GPa, 0.33, 2650, 393 MPa (UTS 473) | S/E |
| Shell | Thickness integration points | 5 | |
| | Mesh | 0.25 to 0.5 mm in thin wall (at least 6 elements per 3.2 mm half-wave), 100 to 400 around | E |
| Imperfection | Eigenmode-scaled or random dimples | amplitude 0.01 to 0.1 t to 0.5 t (about 0.01 to 0.05 mm); Baksa et al. found tolerance-level imperfections lower the peak by 11 to 16 % | E/S |
| Contact | Platens | rigid flat, friction 0.2 to 0.3, self-contact with shell thickness offset, margin about 0.5 t | E |
| Loading | Top platen | smooth displacement ramp, total travel 30 to 60 mm, quasi-static check (KE below 1 to 2 % of internal energy) | E |
| Validation | Peak (column) load | 1.1 to 1.4 kN, reference 1.26 to 1.30 kN (130 kgf, Hanafusa 1996); US spec band 0.89 to 1.34 kN | S |
| | Mean crush load over the plateau | 250 to 450 N (theory 400 to 460 N for concertina; lower for diamond) | D/E |
| | Peak-to-mean ratio | about 3 to 5 | E |
| | Peak displacement | about 0.2 to 0.6 mm | E (elastic stiffness of wall: EA/L = 69000 x 21.4 / 100 = 15 kN/mm gives 0.09 mm for 1.3 kN over the wall alone, bottom and neck compliance adds more) |

Known gaps: no primary source for the neck taper profile, dome radii, lid countersink geometry, a measured true stress curve of the ironed wall, or the post-peak curve of an empty 355 ml can. The Novelis, Bielenberg, and Hegadekatte papers could be opened only through search summaries.
