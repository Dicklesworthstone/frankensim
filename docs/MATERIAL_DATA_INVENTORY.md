# Material data inventory

## Continuous-range and construction/structural follow-through: 2026-10-28

This continuation adds **15 source-specific profiles and 119 claims** beyond
the earlier 31-profile increment below.

| Group | Added profiles | Added claims |
| --- | ---: | ---: |
| Celcon AAC concrete blocks, with explicit exposure-dependent thermal declarations | 4 | 48 |
| Cured silicones, extruded polypropylene and separate EPDM tube/sheet insulation | 5 | 37 |
| Structural steel specifications, measured rate groups and Grade 60 rebar cohorts | 6 | 34 |
| **Total** | **15** | **119** |

The [source catalog section](../data/matdb/seed-v1/README.md#continuous-range-discovery-and-material-follow-through-october-2026)
names every directory and condition boundary. Structural data retain 102
numerical values, including source scatter and counts, across 22 discrete curves
and 12 scalars. No interpolation between experimental target-rate groups or
bar-size labels is inferred.

The actual catalog command now accepts `--range AXIS=LOW:HIGH` alongside fixed
`--at` coordinates. It delegates to the existing typed envelope evaluator,
requiring one unchanged source claim per requested property throughout the
inclusive coordinate box. This makes continuous source coverage discoverable
without accepting gaps, interior ambiguity or source switching from successful
endpoint queries. Output labels endpoint values as corners, not extrema.

Verification: **12 focused integration tests passed**, three each in
`material_catalog_ranges`, `concrete_materials_followthrough`,
`polymer_materials_followthrough` and `structural_alloys_followthrough`.
They exercise the actual compiler/CLI and production query/receipt owners with
the pinned native toolchain. Full Cargo/DSR remains unverified under the
incomplete sibling checkout and absent DSR/RCH tools. Complete concrete mix,
nonlinear steel and cured-adhesive physical-consumer qualifications remain
broader open work.

## Identified-family expansion: 2026-10-28

The latest increment adds **31 source-specific profiles with 240 property
claims**. The nine cured-laminate profiles described below are included in this
total, not an additional increment.

| Group | Added profiles | Added claims |
| --- | ---: | ---: |
| Cured carbon-fiber and fiberglass/epoxy laminates | 9 | 78 |
| Copper alloys, nickel grades, cobalt and halide crystals | 9 | 46 |
| PA12, UHMWPE, PTFE and polyimide | 4 | 40 |
| Cured acrylic adhesive and three epoxy recipes | 4 | 30 |
| Modified wood, wood-fiber insulation, cellular glass and mineral boards | 5 | 46 |
| **Total** | **31** | **240** |

The [identified-family catalog section](../data/matdb/seed-v1/README.md#identified-material-families-october-2026-extension)
lists every source directory, use boundary and query command. Seven nickel
curves retain 67 source knots; the construction profiles distinguish original
conductivity tables, declared ratings and separately selected engineering
models. Mechanical direction, test rate, cure recipe, moisture, temperature and
frequency remain query conditions. Unknown or unsupported properties are not
filled from a related grade or a different physical state.

Verification: **17 focused G0/G3 test groups passed** across
`cured_composites_expansion` (2), `elements_minerals_transport` (5),
`polymer_adhesive_families` (6) and `construction_thermal_expansion` (4).
They execute the actual material compiler and runtime owners, checking SI
normalization, canonical pack decoding, source receipts and unsupported-state
refusals. These were pinned-toolchain native builds. Full workspace Cargo/DSR
verification remains unavailable: DSR/RCH are absent and Cargo dependency
resolution stops at the missing `frankenscipy/crates/fsci-special` sibling.
This establishes source transport and query behavior, not experimental or
coupled-physics qualification of every profile.

## Cured-laminate expansion: 2026-10-28

Nine additional identified carbon-fiber/epoxy and fiberglass/epoxy source
profiles contain **78 property claims**: 58 for six HexPly 8552 carbon products
and 20 for three HexPly 913 glass products. They retain reinforcement, resin
fraction, direction, measurement role and source conditions. They supply
directional stiffness/strength and nominal laminate density where stated;
they do not imply a complete tensor or a common density/mechanical specimen.

See the [cured-laminate catalog section](../data/matdb/seed-v1/README.md#cured-carbon-fiber-and-fiberglass-epoxy-laminates)
for products, sources and commands. The focused
`xtask/tests/cured_composites_expansion.rs` checks all 78 claims through the
real compiler, canonical pack decoding and typed queries, including incompatible
grade, resin fraction, direction, moisture and temperature refusals.

## Additional everyday-material coverage: 2026-10-28

A further **38 source-specific packs add 195 property claims** across:

| Group | New packs | New claims |
|---|---:|---:|
| Elements and minerals | 8 | 31 |
| Aluminum alloys and INCONEL 625 | 3 | 12 |
| Fiberglass, FR-4, carbon fiber and epoxy-composite coupons | 4 | 20 |
| Plastics, Mylar, resins, glues, silicone and melamine foam | 12 | 71 |
| MDF/HDF/particleboard, melamine-faced boards, OSB/LVL, cementitious products | 11 | 61 |
| **Total for this increment** | **38** | **195** |

See the [source catalog's everyday-material section](../data/matdb/seed-v1/README.md#everyday-materials-expansion-boards-polymers-alloys-and-composites)
for the named products, condition boundaries and test commands.
`cargo run -p xtask -- matdb-catalog` now supplies the live source inventory,
including canonical property names and compilation/refusal status;
`--search`, repeated `--property` filters and `--pack SOURCE_DIRECTORY` expose
individual records without maintaining another hand-written material list.

These are source-condition and claim counts. Some records are specification
limits, typical producer values or explicitly identified reference models.
Missing density profiles, full anisotropic tensors, history-dependent laws and
matched-state properties remain explicit gaps rather than inferred constants.

Verification for this increment: 20 source/query integration cases and three
catalog CLI cases passed through the actual compiler and runtime modules using
the pinned Rust toolchain. This was a focused native fallback; the full
workspace/DSR lane and physical-consumer qualification were not run.

## Earlier October expansion checkpoint

That earlier expansion brought the catalog to **336 manifest-bearing source bundles**, up from
302 before this expansion. The **34 new bundles contain 272 property claims**:
61 across elements/minerals/glass/alloys, 131 across eight wood species, and 80
across engineering plastics, foams, insulation and cured resins. These are exact
source-bundle/claim counts, not deduplicated counts of complete materials.

The [seed catalog's October expansion section](../data/matdb/seed-v1/README.md#october-2026-material-expansion)
lists every new bundle, its usable property set, discovery requests and remaining
condition limits. The focused regression is
`xtask/tests/material_catalog_expansion.rs`; it checks source-to-pack/query
behavior, including the EPS two-variable conductivity surface, discrete plastic
compression data, wood moisture/direction and source-specific foam/resin states.
Broader physical-consumer qualification remains separate.

## Historical September inventory

Snapshot: **2026-09-10 UTC**, refreshed after the warm NASA 316 thermal table and preceding material additions, current shared working tree on main, including uncommitted material additions. This is an inventory of populated source records, not a claim that every bundle compiles, every property is measured, or every material can run a complete simulation.

Focused consumer evidence now includes actual source compilation, storage, material resolution and steady conduction for NIST 304/316/6061 and IAPWS liquid water. The water check covers 20–25 °C and 60–65 °C at exactly 0.1 MPa, retains liquid-phase receipts and refuses unsupported states. These manufactured temperature/flux and energy-balance checks exercise the declared interpolants; they do not establish experimental accuracy, flowing-water behavior, transient heat or phase changes. The executable cases are in [matdb_pack_cli.rs](../xtask/tests/matdb_pack_cli.rs).

The [IAPWS phase-boundary pack](../data/matdb/seed-v1/water-coexistence-iapws/manifest.tsv)
keeps the ice reference at 101325 Pa separate from the three IF97 boiling
points at 0.1, 1 and 10 MPa. The [Ice Ih release, Table 6](https://iapws.org/technical-guidance/release/Ice-2009.download)
and [IF97 release, Table 36](https://iapws.org/technical-guidance/release/IF97-Rev.download)
provide numerical checks. The physical models evaluate the original equations.
Run `cargo run -p fs-material --example water_freeze_thaw -- --steam-heat-j 75000`
to heat the thawed liquid, inspect vapor mass and expansion work, and condense
it again. Each transfer requires a common liquid state at unchanged pressure.
The 100 kPa check compares the two saturation endpoints to
[NISTIR 5078, Table 2](https://www.nist.gov/document/nistir5078-tab2pdf).

The IAPWS water bundle now also supplies instantaneous isobaric volumetric
expansion from SR6-08 Eq. (2) and Tables 1–3. All six property outputs use the
canonical material names, so the original liquid transport resolver consumes
the pack directly. The expansion curve contains 15 source-equation knots at
10–80 °C and exactly 0.1 MPa. Its sampled linear-interpolation discrepancy is
0.83324715%; this is separate from source uncertainty and is not a global bound.
Density and expansion are independently interpolated and are not a complete
thermodynamically consistent EOS. The added [water buoyancy integration test](../xtask/tests/matdb_pack_cli/liquid_buoyancy.rs)
connects compiled/stored material to the native 2D/3D thermal-flow solvers,
retaining source selections and checking actual force and temperature histories.
That new Rust regression is source/parser checked; native execution remains
unverified in the current worker. Existing source-oracle coverage now includes
all expansion knots and the independent IAPWS Table 8 reference.

A new transient integration, `g1_g3_sourced_liquid_water_enthalpy_heating`,
connects the existing IAPWS enthalpy data to the lumped enthalpy marcher through
an explicit single-phase curve constructor. It models 0.1 kg of uniformly
heated liquid at 0.1 MPa from 20 to 60 °C; fixed mass permits volume to change.
Its checks cover every step's enthalpy and temperature, energy closure, replay
and refusal beyond source coverage. Required-remote execution passed on
2026-09-10: five phase unit tests and this integration, with no failures or
ignored tests. The 101 samples finish at 333.14999999975237 K after
16724.0797503343 J of heating; accumulated absolute energy residual is
1.0880609124797047e-7 J. The run retains 45 source query receipts. Temperature
uses the source's sampled linear enthalpy interpolant; density uses linear
specific volume against enthalpy between knots. This is not a spatial flow,
free-surface, freezing or boiling model, and adds no new database records.

The sourced catalog lives in **[data/matdb/seed-v1](../data/matdb/seed-v1/README.md)** as static text files. It currently occupies **0.878114 MB** (0.837435 MiB), including its README and license notice. The TSV data and manifests alone occupy **0.752974 MB**. There are **183 source bundles**, including **165 bulk-material bundles**.

The `aluminum-2024-t3-first-heating-km2024` bundle adds three thermal curves
with nine values at 25/50/100 °C, restricted to first heating. Cp is calculated,
warm density is derived, and conductivity uses measured diffusivity with those
inputs; these are not nine independent measurements. Two runs of the prebuilt
remote compiler admitted all three claims and produced identical 10,852-byte
packs (log `/tmp/greenosprey-m03-km2024-prebuilt.log`). Its source/store/reopen/
enthalpy/heating regression now passes required-remote on vmi1152480: one test,
zero failures or ignored tests, including three mass/power trajectories, an
independent temperature reference, energy, replay and domain refusal/retry.
Log: `/tmp/frankensim-m03-stored-heating-retry-20260911.log`. No 20–25 °C,
elastic coverage, aging kinetics or experimental qualification is added.

The new `stainless-316-nasa-tp216435` bundle retains three thermal curves
(density, specific heat and conductivity), with nine literal Table 23 values
at 273, 300 and 400 K. Intermediate values use declared linear interpolation.
Its generic 316 designation, unknown UNS/heat treatment/product form/pressure
and unstated uncertainty remain explicit; it cannot silently complete a
different 316 or 316L specimen. The [warm-316 discovery request](../examples/material-discovery/warm-316-thermal.json)
selects this thermal-only profile. Its real store/reopen/query and 300–400 K
conduction regression passed on remote worker vmi1152480 on 2026-09-10:
one test passed, zero failed or ignored. Independent field/flux checks,
deterministic replay, source-context refusals and discovery passed; relative
energy closure was 1.3703324189659064e-14. The log is
`/tmp/greenosprey-m03-warm-316.log`. Scalar isotropic transport
is a declared calculation approximation, not measured directional evidence.
This addition does not supply the full M03 two-metal transient thermoelastic profile.

A bundle identifies a source and condition, not a unique chemical material. Copper, lead, stainless steel, and other materials have multiple bundles for different sources, phases, grades, processing, or measurements. Conversely, one bundle can contain several specimens or conditions. The directory therefore does **not** establish an exact deduplicated count of distinct materials, nor 162 complete material cards. The tables below use the exact, auditable source-bundle count.

## Where the values live and how code reads them

| Location | Role |
| --- | --- |
| [data/matdb/seed-v1/](../data/matdb/seed-v1/README.md) | Human-readable material source records, units, conditions, observations, and licenses |
| `data/matdb/seed-v1/<bundle>/manifest.tsv` | Pack ID, source-file path/profile, citation, redistribution decision, and optional property/axis mappings |
| `properties.tsv` / `interface.tsv` | Scalar values and curves, source observations, validity conditions, and uncertainty; interfaces also identify the ordered surfaces and system |
| `species.tsv` | Gas identity, molar mass, phase/EOS association, reference pressure, and reference convention |
| `contact.tsv` | Authored contact-law parameters with pair, geometry, identification and validity context |
| [xtask/src/matdb_pack.rs](../xtask/src/matdb_pack.rs) | Offline compiler: validates supported source profiles, normalizes units, and creates deterministic binary packs |
| [crates/fs-matdb/src/pack.rs](../crates/fs-matdb/src/pack.rs) | Normalized material-property pack format and loading |
| [crates/fs-matdb-store/src/lib.rs](../crates/fs-matdb-store/src/lib.rs) | FrankenSQLite storage, transactional ingestion, indexing, and discovery |
| [crates/fs-cli/src/discover.rs](../crates/fs-cli/src/discover.rs) | Reads supplied binary packs and ingests them into an in-memory store for the discovery command |
| [crates/fs-material/src/state_point.rs](../crates/fs-material/src/state_point.rs) | Resolves selected material-card properties for physical consumers |
| [crates/fs-matdb/src/contact_pack.rs](../crates/fs-matdb/src/contact_pack.rs) | Separate contact-card loader; reads `contact.tsv` directly |

The regular material path is source TSV → offline compiler → normalized pack → store/direct typed query → material resolution → consumer. Binary packs are generated artifacts; the seed README says they are deliberately not committed. There is no single prebuilt, comprehensive material database file in this directory. The runtime does not automatically treat every source directory as a complete, loaded specimen.

The silicon reference now follows that path through all 36 stiffness components
and density into the real oriented tetrahedral operator. Its focused numerical
test checks forces, energy and mass at two orientations against an independent
cubic-crystal formula. This is a sourced engineering reference at 25 °C with
explicit cross-source/unknown-condition limits, not a qualified wafer model.

The Pilkington soda-lime float and SCHOTT BOROFLOAT 33 profiles are explicit
opt-in frozen engineering references with six scalar inputs each. Their
author-selected query domain is 298.15–299.15 K for a 25–26 °C frozen
calculation; it is not source coverage, measurement accuracy, or a claim that
the six values were co-measured. Each claim retains its source temperature (or
unknown temperature) in the observation, requires
`engineering-reference-model=1` and `source-temperatures-matched=0`, and keeps
the printed CTE as a mean coefficient over its source interval. No
instantaneous expansion law is supplied. The focused remote integration test
passed on 2026-09-09: both profiles reached the existing gated lumped heat
operator through the compiler, reopened store, discovery and material resolver.
For the prescribed conductance model, their 100 s temperature rises were
0.346824281 K and 0.477083374 K; independent exponential-response, energy,
deterministic replay and unsupported-context checks passed. This verifies the
frozen reference calculation, not experimental glass behavior.

The [BOROFLOAT 33 optical card](../data/matdb/seed-v1/schott-borofloat33-optics-2021/manifest.tsv)
uses nine wavelengths from 296.7 to 852.1 nm. Choose
`model_smooth_uncoated=1` and `heat_treatment_known=0` when resolving the
spectral dielectric. The absorption estimate removes both face reflections
and repeated internal reflections from the [SCHOTT transmission
curves](https://media.schott.com/api/public/content/cda43a92330145c9b34db0373098ec32?v=87d55030%26download%3Dtrue) for 3.3 mm glass. The
1.1 and 11 mm curves are separate checks. At 296.7 nm the model predicts
24.6% through 11 mm against 17.4% on the graph. Use the measured thickness
for ultraviolet work. The optical card leaves temperature and heat treatment
unspecified and supplies no fracture or thermal data.

The [Hongda open-cell seat foam](../data/matdb/seed-v1/hongda-pu65-deng2025-compression/manifest.tsv)
has 38 pairs of loading and return readings from [Deng et al., Fig. 2](https://doi.org/10.3390/ma18153526).
Select the 65 kg/m³ cube and the §2.2 conditioning history. Use
`ResolvedCompressionReference` with `test-speed` at 0.002 m/s and explicit
piecewise linear interpolation of `compressive-stress` over `compressive-strain`.
For the 80 mm cube, loading from 2 to 58 mm takes 28 s and 3.733 J.
The last supported strain is 0.725. The traces merge before the stated 0.75
target. The return branch records that cycle after the two-second pause.
It supplies no unloading law, thermal or acoustic properties, relaxation
curve or transfer to the separate small-signal Prony fit.

The [float-glass bending card](../data/matdb/seed-v1/glass-float-flexure-veer2008/manifest.tsv)
holds 163 ordered failures from [Veer et al., ECF17](https://www.gruppofrattura.it/ocs/index.php/esis/ECF17/paper/download/6527/3146).
At 1 mm/min, 1000 × 100 × 10 mm ground and polished beams were tested flat
or standing. Use `thermal_treatment` 0, 1 or 2 for annealed, heat strengthened
or fully tempered material and `beam_standing` 0 or 1. At 80 MPa the standing
samples give 30 of 30, 21–24 of 29 and 3–4 of 32 failures respectively.
The ranges reflect plot reading alone. The fully tempered flat series averages
157.24 MPa in Fig. 6 against 154.4 MPa in Table 1. The card retains the
plotted values. Duration, prior flaws and individual prestress remain unknown.
These observations carry no design strength or crack-propagation parameters.

The dry-air source now resolves through the real compiler and reopened store
into the existing gas model and cylinder acoustic-loss calculation. Four
temperature/pressure states match independent source-equation/property and
loss references; a synthetic reference-viscosity change alters the result.
The application domain is explicitly 273.15–313.15 K, 80–110 kPa, dry,
USSA-1976 composition. These are five model parameters, not five new measured
thermophysical properties, and the result does not qualify humidity transport.

The water-vapor parameter pack now joins that dry-air source through a
receipt-preserving humid-air adapter. Five humid states, including both
temperature endpoints and the saturation limit, pass independent mixture,
cylinder-drag and classical sound-absorption references through the real
compiler, reopened store and separate component discovery. The existing gas
constructor now mixes viscosity with Wilke's rule and conductivity with WMS,
alongside consistent ideal-mixture heat capacity and sound speed. Exact dry
recovery, humidity-basis conversion, replay and unsupported-state refusals pass.
The sourced range is 273.15–313.15 K and 80–110 kPa. Constant vapor heat
capacity, ambient Sutherland extrapolation and Eucken conductivity remain
explicit engineering approximations; condensation, real-gas corrections and
experimental accuracy are not qualified.

The complete 2024-T3 and 316 reference profiles now pass the same actual plate
consumer through compilation, persistent storage/reopen, discovery and typed
resolution. All six selected properties and their receipts reach plate mass,
stiffness and thermal damping; 128-step pressure traces are deterministic and
change when thermal damping is removed. The test checks mass and Zener damping
against independent equations, and modal frequency against the existing 20%
coarse-mesh continuum band (observed difference about 2.3%). The profiles use
different explicit temperatures, 300 K and 293.15 K. The 316 data are a
cross-source engineering approximation with pressure and product form unknown;
this evidence does not establish a controlled same-temperature substitution,
measured acoustic accuracy, or a finite heating trajectory. The eight-case
`scripts/e2e/material_sources.sh --run` remote run passed on 2026-09-09 UTC.

For optical observation the two grades have separate surface specimens.
The [clear-anodized 2024-T3](../data/matdb/seed-v1/aluminum-2024-t3-anodized-elowitz2022/manifest.tsv)
uses [Elowitz's blue curve in Fig. 8](https://arxiv.org/abs/2211.02120v1),
380–2450 nm. The measurement angles are unspecified.
The [oxidized AISI 316](../data/matdb/seed-v1/stainless-316-oxidized-nasa-tn-d3234/manifest.tsv)
uses [NASA TN D-3234, Table III](https://ntrs.nasa.gov/citations/19660006502)
at 2–15 µm with near-normal viewing. After one hour of oxidation at 1400 °F
the 325 and 80 grit surfaces have integrated reflectance of 6.485 and
5.015 µm over that band. `SpectralReflectance::from_material_state` uses the
selected curve directly. Coupon temperatures remain unknown. These data
provide no angular scattering law or common-condition optical comparison.

The copper and EC-H19 aluminum resistivity curves also pass compilation,
persistent storage/reopen, discovery and the source-resolved uniform conductor
adapter into the existing circuit DAE. Eight source knots and two interior
interpolation states check resistance, voltage, Joule energy, supplied energy,
geometry scaling and deterministic replay. At 20 °C, a 1 m conductor with
1 mm² cross-section has resistance 0.017241 ohm for copper and 0.028264 ohm for
aluminum. At 2 A for 1 s, the circuit dissipates 0.068964 J and 0.113056 J,
respectively. The nine-case remote runner passed on 2026-09-09 UTC (receipt
`frankensim-material-sources.UKHQHK`, 9 passed, zero failed/ignored).
The handbook approximations and respective 10–30 °C / 0–30 °C coverage remain
explicit. This proves the fixed-state DC path, not temperature feedback,
ampacity, contact resistance, AC behavior or experimental qualification.

There are also numerical presets in code. For example, [ThermoelasticZener handbook constructors in visco.rs](../crates/fs-material/src/visco.rs) embed aluminum/structural-steel constants, and [rc_section in fs-solid](../crates/fs-solid/src/fiber.rs) constructs an example steel law with fixed parameters. These are outside this source-data census. The dry-air adapter reuses the existing gas equations and explicit conductivity-model choice in [gas.rs](../crates/fs-material/src/gas.rs); adding its parameter pack does not replace every existing ambient preset automatically. This inventory is not an exhaustive audit of constants, examples or test fixtures throughout the repository.

The DOWTHERM SR-1 and DOWFROST coolant packs each supply density, specific heat,
conductivity and dynamic viscosity at five temperatures from 40 to 60 °C,
at exactly 50% glycol by volume. The [liquid adapter](../crates/fs-material/src/liquid.rs)
preserves the four source receipts and derives kinematic viscosity, thermal
diffusivity and Prandtl number. The actual compiler, reopened store and discovery
path feed existing lumped heat and LBM channel solvers at every knot and one
interpolated temperature. The eleven-case source runner passed remotely on
2026-09-09 UTC (receipt `frankensim-material-sources.AlDYg9`). Maximum channel
profile error was 1.31% of the independent analytic peak; heat energy closure
error was below 9e-14 J. These are numerical checks of a fixed-property heat
approximation and steady laminar flow. Source pressure and concentration-reference
temperature remain unknown; exact freezing/boiling limits, other concentrations,
mass/volume conversion and experimental qualification remain unsupported.

The Shell mineral-oil profile follows the same compiler/store/reopen/discovery
path into heat and channel-flow calculations, using the explicit kinematic
viscosity adapter. Four literal source temperatures and a declared interpolated
state passed independent source-unit, heat and Poiseuille checks, original-receipt
verification, replay and unsupported-condition refusals. The twelve-case source
runner passed remotely on 2026-09-09 UTC (receipt
`frankensim-material-sources.3UKwtb`, 12 passed, zero failed/ignored).
Maximum oil velocity-profile error was below 0.131% of the analytic peak;
the heat-energy discrepancy was below 5e-14 J. Three liquid unit tests also
passed remotely. These are numerical checks of typical engineering inputs and
frozen coefficients. The supplier's inconsistent printed Prandtl row remains
unresolved; this does not establish source-wide thermophysical consistency,
experimental accuracy, hydraulic-grade qualification or aged-oil behavior.

Three fitted relaxation references use `material_viscoelastic_reference`.
The [S5 Permair laminate](../data/matdb/seed-v1/leather-permair-s5-milasiene2003/manifest.tsv)
uses an explicit six-second tensile ramp before the hold. The
[Smooth-Sil 950](../data/matdb/seed-v1/smooth-sil-950-malatsi2025/manifest.tsv)
and [solid filled EPDM](../data/matdb/seed-v1/epdm-keltan2450-buchen2021/manifest.tsv)
report the remaining fraction after an ideal step. The source fits used
50% and 10% extension respectively. Only their normalized time response
is checked against the fitted observations. Small incremental force and
recovery calculations use the stated tangent or secant approximation.
The silicone has a reported density of 1250 kg/m³. The solid EPDM's density
is absent. Neither fit supplies friction or a temperature sweep.

Ensinger TECAFINE PE300 natural now contributes four 2017 product-sheet
comparison facts for named heat-stabilized natural PE-HD stock shapes: density,
tensile modulus, tensile yield strength and tensile yield strain. The source
does not state test temperature, conditioning, rate, direction, stock
dimensions or production history. Temperature, process and rate have typed
unknown-condition flags; the remaining omissions are retained in source notes. Its
printed CLTE and service-temperature band are not thermal-property claims.
This partial bundle does not complete P01 or reach a thermal consumer.

MCAM Proteus Homopolymer PP Natural adds six producer comparison facts from
its 2023 datasheet. Conductivity is 0.22 W/(m K) at exactly 23 °C; tensile
modulus retains the stated 1 mm/min test speed. Density has no stated source
temperature, and expansion is a mean over 23–100 °C. Heat capacity and Poisson
ratio are absent. The new `slab_from_card` consumer computes reference-state
L/(kA) while retaining the source receipt and caller geometry. Two focused
API tests passed remotely on 2026-09-09, covering source/geometry retention,
scaling and invalid-property/state/geometry refusals. Resistance uncertainty
remains explicitly unstated. The PP import/store/reopen/discovery/resolver/
consumer integration passed remotely on 2026-09-09 after the sibling pager
fix and correction of the source's reciprocal-expansion unit spelling.
Two ideal bulk layers totaling 5 mm over 0.01 m² give 2.272727273 K/W and
0.44 W/K at 23 °C, matching the independent Fourier-law reference. No
transient-heating or finite-temperature-range claim follows from this
singleton conductivity value.

The Iplex PVC-U pipe reference adds five nominal inputs from the producer's
[product page](https://www.iplex.com.au/products/pvc-pressure-system/pvc-u):
density, tensile modulus, Poisson ratio, heat capacity and conductivity.
Density is an explicitly authored conversion of specific gravity 1.47 using
1000 kg/m³ reference-water density. The source identifies extrusion, but leaves
the exact compound, extrusion schedule and property test conditions unspecified.
Every claim therefore requires engineering-reference opt-in, unmatched-source-
temperature acknowledgment and the Iplex rigid-PVC identity flag. Its authored
25–26 °C frozen calculation range is not measurement coverage. CLTE lacks an
interval/convention and remains observation-only. The source/store/reopen/
discovery/resolver/lumped-heat integration passed remotely on 2026-09-09:
the prescribed 100 s reference calculation produced a 0.085917983 K rise
and 0.131982909 J stored energy, matching independent exponential-response
and energy checks. Replay and unsupported-reference/state refusals passed.
The combined common-material run passed all 11 selected cases, zero failed
or ignored (`/tmp/greenosprey-p02-p03-integration.log`). No foam substitution,
creep, pipe pressure-rating or experimental-accuracy claim is made.

Makrolon 2405 PC and Terluran GP-22 ABS each add three exact-grade typical
producer properties: density, tensile modulus and conductivity at 23 °C.
The shared table headings establish temperature; blank row-level cells do not
erase that context. PC modulus and through-plane conductivity also retain
50% RH, and modulus retains 1 mm/min. ABS's conditioning, rate and direction
remain unknown. Neither pack supplies Cp or an isotropic elastic law; CLTE
values remain observations. A new source/store/resolver/slab-resistance test
and [PC discovery example](../examples/material-discovery/makrolon-2405-conductivity.json)
exercise the supported use. Required-remote verification on 2026-09-09 passed
one integration test covering both grades: 2 mm walls with area 0.01 m² yield
1 K/W for PC and 1.1764705882352942 K/W for ABS, matching the independent
Fourier-law calculation. Store/reopen equality, PC discovery, thickness scaling,
PC rate/direction/humidity and both grades' identity/temperature refusals pass.
The log is `/tmp/greenosprey-p05-housing-integration.log`; this focused result
does not establish transient heating, a temperature-range law or physical
housing qualification.

Polystone G natural adds a same-source HDPE thermal reference from the producer's
2024-07-17 release, version 12.0 (the PDF print date is 2026-05-05).
Density 950 kg/m³, Cp 1900 J/(kg K) and conductivity 0.4 W/(m K) are nominal
inputs to an explicitly opted-in frozen 25–26 °C model. The producer's
measurement temperatures and selected product form/process remain unknown.
The shared HDPE/PVC heat comparison passed required-remote verification on
2026-09-10: one integration test covers both source packs, store/reopen,
discovery, resolution, deterministic replay, unsupported-state/expansion
refusals and independent temperature/energy expectations. At identical geometry
and boundary after 100 s, HDPE warms by 0.1987695321955 K and PVC by
0.08591798266622 K. The retained log is
`/tmp/greenosprey-p01-hdpe-pvc-heat.log`. This is numerical verification of a
declared reference model, not measured temperature coverage or product qualification.

### Heat flow through the same 5 mm slab

The three grades share a steady conduction calculation. Two layers of the
same material (2 mm and 3 mm) have a 0.01 m² face, insulated sides and
ideal contact. The series resistance uses the conductivity resolved from
each card. The independent check is the Fourier conductance `k A / L`.

| Grade | Reference temperature | Conductivity (W/(m·K)) | Conductance (W/K) |
| --- | ---: | ---: | ---: |
| [Iplex rigid PVC-U](../examples/material-discovery/iplex-pvc-reference.json) | 25 °C | 0.138 | 0.276 |
| [MCAM Proteus homopolymer PP Natural](../examples/material-discovery/proteus-pp-conductivity.json) | 23 °C | 0.220 | 0.440 |
| [Röchling Polystone G natural HDPE](../examples/material-discovery/polystone-g-reference.json) | 25 °C | 0.400 | 0.800 |

PVC-U and HDPE use the frozen reference assumptions above. The PP card
gives conductivity only at 23 °C and lacks heat capacity. The comparison
therefore holds geometry fixed and reports each grade at its own reference
state. `g1_g3_polymer_reference_comparison_reaches_heat` checks all three
conductances to 10⁻¹⁰ W/K and limits the 100 s transient to PVC-U and HDPE.

### Compare PET machining stock and cast PMMA sheet

The [two-slab assembly](../examples/assemblies/pet_pmma_slabs.fsim) uses the
same 5 mm thickness and 0.01 m² face area for each grade. It holds each
conductivity constant and imposes 296.65 K and 295.65 K on opposite faces.
The model gives the following steady heat rates from `k A ΔT / L`.

| Grade and discovery request | Density (kg/m³) | Specific heat (J/kg·K) | Tensile modulus at 1 mm/min (GPa) | Conductivity (W/m·K) | Heat rate (W) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [TECAPET white](../examples/material-discovery/tecapet-pet-thermal.json) | 1360 | 1200 | 3.1 | 0.31 | 0.62 |
| [PLEXIGLAS GS 0F00](../examples/material-discovery/plexiglas-gs-0f00-thermal.json) | 1190 | 1470 | 3.3 | 0.19 | 0.38 |

[Ensinger](https://www.ensingerplastics.com/en-sg/thermoplastic-materials/pet-polyester/pet-machining)
identifies its machining PET as semicrystalline. The [stock-shape data](../data/matdb/seed-v1/ensinger-tecapet-white/properties.tsv)
leave orientation, crystalline fraction, temperature and moisture unspecified.
Keep those conditions unknown. The [cast sheet](../data/matdb/seed-v1/plexiglas-gs-clear-reference/properties.tsv)
uses 23 °C and 50% relative humidity. These are producer comparison values.
The imposed face temperatures describe an illustrative gradient. Neither card
establishes a temperature curve, optical performance or properties for PET film.

Run from the repository root with the `xtask` and `frankensim` binaries on
your path. The assembly needs named cards. For either discovery request,
compile the same manifest without `--material-state` to a fresh properties pack.

```sh
out=$(mktemp -d)
xtask matdb-pack --manifest data/matdb/seed-v1/ensinger-tecapet-white/manifest.tsv \
  --material-state ensinger-tecapet-white solid "TECAPET white PET stock shapes" 0 \
  --out "$out/pet.fsmcdpk"
xtask matdb-pack --manifest data/matdb/seed-v1/plexiglas-gs-clear-reference/manifest.tsv \
  --material-state plexiglas-gs-clear-reference solid "PLEXIGLAS GS 0F00 cast PMMA sheet" 0 \
  --out "$out/pmma.fsmcdpk"
run=$(frankensim --json run examples/assemblies/pet_pmma_slabs.fsim "$out/slabs.db" \
  --analysis stationary --materials "$out/pet.fsmcdpk" --materials "$out/pmma.fsmcdpk" |
  jq -er 'select(.checker == "pass") | .run')
frankensim --json explain "$run" "$out/slabs.db" | jq -e '
  .probe_series.probes | map({key: .name, value: .final}) | from_entries |
  select((.pet_heat_rate - 0.62 | fabs) < 1e-12 and
         (.pmma_heat_rate - 0.38 | fabs) < 1e-12)'
```

### Compare nylon moisture states and acetal stock

At 23 °C the unreinforced injection moulding grades have two discrete
ISO 527 tensile moduli. Each ISO 899-1 creep modulus applies only to the
conditioned sample at 1,000 h with a strain ceiling of 0.5%.

| Producer sheet | Polymer | Dry (GPa) | Conditioned (GPa) | Conditioned creep (GPa) |
| --- | --- | ---: | ---: | ---: |
| [Ultramid B3S](https://download.basf.com/p1/8a8081c57fd4b609017fd636717a3e69/en/ULTRAMID%253Csup%253E%25C2%25AE%253Csup%253E_B3S#page=2) | PA6 | 3.5 | 1.2 | 1.1 |
| [Ultramid A3K](https://download.basf.com/p1/8a8082587fd4b608017fd64108ab6d3b/en/ULTRAMID%25C2%25AE_A3K#page=2) | PA66 | 3.0 | 1.1 | 0.7 |

`source-moisture-condition` is a code. Use 1 for producer dry and 2 for
conditioned. The sheets give no time since moulding or measured water
fraction for these tests. The codes do not support interpolation, and a
single creep reading cannot predict relaxation or service life.

Keep the separate absorption measurements on their own mass basis.
[ISO 62 §7.1](https://law.resource.org/pub/us/cfr/ibr/inc/iso/iso.0062.2008.pdf#page=12)
normally expresses water uptake relative to the initial dry mass.
BASF describes its method as similar to ISO 62. At 23 °C and 50% relative
humidity the sheets give equilibrium uptake ranges of 2.6–3.4% for B3S
and 2.5–3.1% for A3K. [Ensinger's POM-C sheet](https://www.ensinger-online.com/modules/public/sheet/createsheet.php?FILENAME=TECAFORM_AH_natural_0.PDF&FL=0&SID=1344&ZOOM=1.2)
reports water uptake at 23 °C of 0.05% after 24 h and 0.10% after 96 h
on discs about 50 mm across and 13 mm thick. None of these values sets
the water content of a tensile or thermal specimen.

```sh
xtask matdb-catalog --pack basf-ultramid-b3s --property tensile-modulus \
  --at source-grade-ultramid-b3s=1 --at temperature=296.15 \
  --at source-pressure-known=0 --at source-moisture-condition=1
xtask matdb-catalog --pack basf-ultramid-a3k --property tensile-creep-modulus \
  --at source-grade-ultramid-a3k=1 --at temperature=296.15 \
  --at source-pressure-known=0 --at source-moisture-condition=2 \
  --at source-test-duration=3600000 --at source-strain-cap=0.005
```

The [three-slab assembly](../examples/assemblies/nylon_acetal_slabs.fsim)
uses code 0 for both nylons because the producer gives one density, heat
capacity and conductivity without specifying moisture. The
[TECAFORM AH natural](../data/matdb/seed-v1/ensinger-tecaform-ah-natural/properties.tsv)
specimens are unfilled, machined POM-C stock. Their temperature and moisture
are unspecified, including for the 2.8 GPa tensile modulus at 1 mm/min.
The comparison holds each conductivity fixed for the same 1 K gradient and
geometry as the PET example. Check the three heat rates against `k A ΔT / L`.

```sh
out=$(mktemp -d)
for grade in basf-ultramid-b3s basf-ultramid-a3k ensinger-tecaform-ah-natural
do
  xtask matdb-pack --manifest "data/matdb/seed-v1/$grade/manifest.tsv" \
    --material-state "$grade" solid "$grade" 0 --out "$out/$grade.fsmcdpk"
done
run=$(frankensim --json run examples/assemblies/nylon_acetal_slabs.fsim "$out/slabs.db" \
  --analysis stationary --materials "$out/basf-ultramid-b3s.fsmcdpk" \
  --materials "$out/basf-ultramid-a3k.fsmcdpk" --materials "$out/ensinger-tecaform-ah-natural.fsmcdpk" |
  jq -er 'select(.checker == "pass") | .run')
frankensim --json explain "$run" "$out/slabs.db" | jq -e '
  .probe_series.probes | map({key: .name, value: .final}) | from_entries |
  select(.["stationary.residual_norm"] == 0 and
         (.pa6_heat_rate - 0.66 | fabs) < 1e-12 and
         (.pa66_heat_rate - 0.66 | fabs) < 1e-12 and
         (.pom_heat_rate - 0.78 | fabs) < 1e-12)'
```

### Compare printed coupons in three-point bending

The [PLA request](../examples/material-discovery/prusament-pla-mk3-flexure.json)
and [PETG request](../examples/material-discovery/prusament-petg-mk3-flexure.json)
select printed coupons from an Original Prusa i3 MK3. Both use 0.20 mm
layers, two perimeters, no top or bottom skins and 100% rectilinear infill.
The nozzle and bed temperatures differ by resin. Orientation 0 is horizontal
and 1 is the producer's vertical xz build.

For an illustrative simply supported beam, take a 64 mm span, 10 mm width,
4 mm thickness and a 1 N central load. The [small-deflection formula](https://ocw.mit.edu/courses/2-001-mechanics-materials-i-fall-2006/e5a0d036c217b7c10b335ab17b56dcad_lec21.pdf#page=3)
`δ = P L³ / (48 E I)` uses `I = b h³ / 12`. Use the selected ISO 178
flexural modulus for this bending direction. The deflections are calculated
from the nominal moduli, independent of the reported strength.

| Printed coupon | Horizontal modulus (GPa) | Vertical xz modulus (GPa) | Horizontal δ (mm) | Vertical xz δ (mm) |
| --- | ---: | ---: | ---: | ---: |
| [Prusament PLA](https://www.prusa3d.com/file/370474/prusament-pla-technical-data-sheet.pdf#page=2) | 3.1 | 3.2 | 0.03303 | 0.03200 |
| [Prusament PETG](https://www.prusa3d.com/file/3464616/prusament-petg-technical-data-sheet.pdf#page=2) | 1.7 | 1.6 | 0.06024 | 0.06400 |

The following uses the CLI's SI values and converts Pa to N/mm².
Changing the orientation to 0.5 or the layer height to 0.30 mm leaves
no complete candidate. The published spreads do not establish a ranking
between orientations. Conditioning and void fraction are unknown. This
static calculation excludes self-weight, creep and shear deformation.
The bending data do not determine an elastic tensor, printed density or heat flow.

```sh
out=$(mktemp -d)
for resin in pla petg
do
  grade="prusament-$resin-mk3-printed-2022"
  xtask matdb-pack --manifest "data/matdb/seed-v1/$grade/manifest.tsv" \
    --out "$out/$grade.fsmatpk"
  for direction in 0 1
  do
    request=$(mktemp "$out/request.XXXXXXXX")
    jq --arg d "$direction" '(.domain.axes[] | select(.name == "print-orientation").value) = $d' \
      "examples/material-discovery/prusament-$resin-mk3-flexure.json" >> "$request"
    frankensim --json discover "$request" "$out/$grade.fsmatpk" |
      jq -e --arg d "$direction" '
        .candidates[] | select(.status == "complete") |
        (.properties[] | select(.name == "flexural-modulus").lower_si / 1e6) as $E |
        {pack, direction: $d, deflection_mm: (1 * 64*64*64 / (4 * $E * 10 * 4*4*4))}'
  done
done
```

### Heat flow across printed plates

[Baraboi, Șova and Năstase, Table 4](https://doi.org/10.3390/ma19132793)
reports different specimens from the MK3 bending coupons. These 200 mm square
plates were printed flat on a Bambu Lab A1 with 0.12 mm layers, 10 perimeters
and 100% rectilinear infill at ±45°. The heat flowed normal to the layers.
The two packs keep the effective conductivity separate from a local material
law. Neither the void fraction nor the mean test temperature was reported.

| Grade | Density (kg/m³) | Mean thickness (mm) | Drop (K) | Measured flux (W/m²) | Effective conductivity (W/(m·K)) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Bambu PLA Basic](../data/matdb/seed-v1/bambu-pla-basic-a1-plate/manifest.tsv) | 1240 | 10.19 | 10.21 | 260.4 | 0.267 ± 0.011 |
| [Formfutura PETG ReFill](../data/matdb/seed-v1/formfutura-petg-a1-plate/manifest.tsv) | 1270 | 10.14 | 9.77 | 279.8 | 0.290 ± 0.012 |

The reported half-widths use a coverage factor of 2 (approximately 95%).
Multiplying flux by thickness in metres and dividing by the temperature
drop gives 0.25989 and 0.29040 W/(m·K). Both fall inside the published
intervals. The packs retain the authors' central values.

```sh
xtask matdb-catalog --pack bambu-pla-basic-a1-plate --property effective-thermal-conductivity \
  --at source-grade-bambu-pla-basic=1 --at source-print-profile-a1-xy-cross-ply=1 \
  --at layer-height=0.00012 --at infill-fraction=1 --at flow-ratio=0.98 \
  --at nozzle-temperature=493.15 --at bed-temperature=338.15 --at plate-thickness=0.01019 \
  --at source-void-fraction-known=0 --at source-test-temperature-known=0 \
  --at source-moisture-condition-known=0 --at source-pressure-known=0 \
  --at source-ghp-through-thickness=1 --at source-ghp-temperature-difference=10.21
```

Run `scripts/e2e/material_sources.sh --polymers --run` for the three
focused tests. They reopen nine stored packs, check units and supported
states (G0/G3), compare five slab heat rates and four beam deflections
with the analytical solutions (G1), and check the two measured plate
intervals (G2). The beam test also checks that cancellation preserves
the last accepted displacement.

## Size and populated records

Sizes are logical file-content bytes, not filesystem allocation, Git object size, remote build cache size, or compressed size. MB means 1,000,000 bytes; MiB means 1,048,576 bytes.

| Measured item | Bytes | MB | MiB |
| --- | ---: | ---: | ---: |
| All files in data/matdb/seed-v1 | 878,114 | 0.878114 | 0.837435 |
| All TSV files, including manifests | 752,974 | 0.752974 | 0.718092 |
| Manifests | 176,051 | 0.176051 | 0.167895 |
| Source TSV plus axis-convention TSV | 576,923 | 0.576923 | 0.550197 |
| README and license notice | 125,140 | 0.125140 | 0.119343 |

There are **369 files**: 367 TSV files and 2 Markdown files. The TSV set contains 183 manifests, 183 referenced source files and one [instrument-axis-convention.tsv](../data/matdb/seed-v1/instrument-axis-convention.tsv). No PDF, compiled pack, or SQLite file is present under this directory in this snapshot. Downloaded reference PDFs in session scratch storage are excluded.

| Bundle category | Bundles | Distinct populated property names, summed per bundle | Scalar claims | Curve claims | Curve knots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bulk material/condition | 165 | 884 | 905 | 78 | 692 |
| Ordered interface system | 8 | 23 | 29 | 0 | 0 |
| Gas species metadata | 7 | 0 | 0 | 0 | 0 |
| Authored contact-law card | 3 | 0 | 0 | 0 | 0 |

The bulk and interface sources contain **1,012 property claims**: 934 scalars and 78 curves with 692 retained knots. That is 1,626 scalar values or curve ordinate entries, before counting temperatures, validity endpoints, uncertainty fields, species metadata, or contact parameters.

Five curves replaced ten isolated 6061-T6/OFHC endpoint claims, liquid water added five curves with 75 knots, and two stainless instantaneous-expansion curves add 22 knots derived from the published relative-length fits. The silicon tensor adds 36 explicitly addressed entries derived from only three cubic constants, plus a separately sourced density. Dry air and dilute water vapor each add five parameters for the existing gas model, not separate measured thermodynamic/transport output properties. The 316 engineering reference adds six scalar inputs at 20 °C, four evaluated from existing NIST equations and two supplier facts; it is not six new measurements. Copper and EC-H19 aluminum add two electrical volume-resistivity curves with eight knots. The two inhibited glycol profiles add eight curves with 40 literal supplier-guide ordinates, limited to 40–60 °C and one volume concentration each. Shell's mineral heat-transfer oil adds four curves with 16 retained typical-design ordinates at 0–200 °C. Ensinger PE300 adds four comparison facts with unresolved test temperature, processing and rate. The Pilkington and SCHOTT glass references add twelve author-selected frozen-reference scalars with source temperatures retained separately; their focused reference heat calculation passes numerical integration tests, without experimental qualification. MCAM Proteus PP adds six producer comparison facts with property-specific conditions. Iplex PVC-U adds five frozen-reference inputs, including a declared nominal specific-gravity conversion. Makrolon 2405 and Terluran GP-22 add three typical producer facts each at 23 °C, with property-specific conditioning and omissions retained. Polystone G natural adds three nominal thermal inputs to an explicitly opted-in reference; its model interval is not measured coverage. These entries include measurements, source fits, handbook values and authored/model inputs; they are not all independent experimental measurements.

Across the 165 bulk bundles, distinct populated property names range from **1 to 18**, with **median 4** and **mean 5.36**. The sum is 884 populated bundle/property-name pairs. Across bulk and interface bundles together there are 309 distinct property identifier spellings after each manifest's explicit mapping. This last count does not merge legacy spelling aliases or prove semantic equivalence. The silicon tensor's 36 coordinate-bearing `stiffness` keys count as one property name here, alongside density; they are not a scalar isotropic stiffness or 36 independent measurements.

A **metric** below means a distinct populated property name in a bundle. It does not count a manifest declaration without a value, an observation, a validity axis, or an uncertainty row as another material property. Several condition-specific scalar claims for one name still count as one metric; a curve counts as one metric regardless of its knot count. Units shown are the source-record units, before compiler normalization. Byte size includes every file within that bundle's directory. Species fields and contact-law parameters are listed separately because they are not scalar/curve property claims.

## Bulk material bundles

| Source bundle | Metrics | Scalar claims | Curve claims | Knots | KiB | Populated property names [source units] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [stainless-316-nasa-tp216435](../data/matdb/seed-v1/stainless-316-nasa-tp216435/manifest.tsv) | 3 | 0 | 3 | 9 | 5.24 | `density` [kg/m3]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; generic 316, linear table interpolation at 273–400 K; exact UNS/form/heat/pressure unknown |
| [aluminum-2024-t3-first-heating-km2024](../data/matdb/seed-v1/aluminum-2024-t3-first-heating-km2024/manifest.tsv) | 3 | 0 | 3 | 9 | 3.39 | `density` [kg/m3]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; T3 sheet first heating, 298.15–373.15 K; source calculated/derived thermal inputs, pressure unknown |
| [stainless-14401-thyssenkrupp-2017](../data/matdb/seed-v1/stainless-14401-thyssenkrupp-2017/manifest.tsv) | 2 | 5 | 1 | 4 | 4.53 | `young-modulus` [GPa], 293.15–773.15 K linear reference curve; `mean-linear-expansion-coefficient-from-20c` [K^-1], five distinct reference/end temperature intervals; not instantaneous alpha |
| [roechling-polystone-g-natural-reference](../data/matdb/seed-v1/roechling-polystone-g-natural-reference/manifest.tsv) | 3 | 3 | 0 | 0 | 5.40 | `density` [kg/m3]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; named HDPE reference, explicit frozen 25–26 °C model opt-in; source temperatures, product form and process unknown; no scalar expansion or elastic law |
| [covestro-makrolon-2405](../data/matdb/seed-v1/covestro-makrolon-2405/manifest.tsv) | 3 | 3 | 0 | 0 | 7.04 | `density` [kg/m3]; `tensile-modulus` [Pa]; `thermal-conductivity` [W/m/K]; named PC grade at 23 °C, modulus and through-plane conductivity at 50% RH, modulus at 1 mm/min; no Cp or isotropic elasticity |
| [ineos-terluran-gp-22](../data/matdb/seed-v1/ineos-terluran-gp-22/manifest.tsv) | 3 | 3 | 0 | 0 | 6.65 | `density` [kg/m3]; `tensile-modulus` [Pa]; `thermal-conductivity` [W/m/K]; named uncolored ABS grade, shared source heading 23 °C, conditioning/rate/orientation unknown; no Cp or isotropic elasticity |
| [iplex-pvc-u-pipe-engineering-reference](../data/matdb/seed-v1/iplex-pvc-u-pipe-engineering-reference/manifest.tsv) | 5 | 5 | 0 | 0 | 5.89 | `density` [kg/m3, authored SG conversion]; `tensile-modulus` [Pa]; `poisson-ratio` [1]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; extruded PVC-U pipe-family reference, explicit 25–26 °C frozen-model opt-in, source temperatures and exact compound unknown, no scalar CLTE or pressure/creep qualification |
| [mcam-proteus-homopolymer-pp-natural-2023](../data/matdb/seed-v1/mcam-proteus-homopolymer-pp-natural-2023/manifest.tsv) | 6 | 6 | 0 | 0 | 8.14 | `density` [kg/m3]; `thermal-conductivity` [W/m/K]; `tensile-modulus` [Pa]; `tensile-strength` [Pa]; `tensile-yield-strain` [1]; `mean-linear-thermal-expansion-coefficient` [K^-1]; named PP homopolymer, dry producer comparison facts, conductivity at 23 °C, density temperature unknown, no Cp or Poisson ratio |
| [ensinger-tecafine-pe300-natural-2017](../data/matdb/seed-v1/ensinger-tecafine-pe300-natural-2017/manifest.tsv) | 4 | 4 | 0 | 0 | 4.18 | `density` [kg/m3]; `tensile-modulus` [Pa]; `tensile-yield-strength` [Pa]; `tensile-yield-strain` [%]; named heat-stabilized natural PE-HD stock shapes, product-sheet comparison facts, test temperature/process/rate unknown |
| [shell-heat-transfer-oil-s2-2011](../data/matdb/seed-v1/shell-heat-transfer-oil-s2-2011/manifest.tsv) | 4 | 0 | 4 | 16 | 4.70 | `density` [kg/m3]; `specific_heat_capacity` [J/kg/K]; `thermal_conductivity` [W/m/K]; `kinematic_viscosity` [m2/s, converted from source mm2/s]; named mineral oil, typical 0–200 °C design inputs, pressure unknown, aged oil excluded, printed source Prandtl discrepancy unresolved |
| [dowtherm-sr1-eg50-40-60c](../data/matdb/seed-v1/dowtherm-sr1-eg50-40-60c/manifest.tsv) | 4 | 0 | 4 | 20 | 4.75 | `density` [kg/m3]; `specific_heat_capacity` [J/kg/K]; `thermal_conductivity` [W/m/K]; `dynamic_viscosity` [Pa*s]; inhibited SR-1, 50 volume percent ethylene glycol, 40–60 °C, pressure and volume-reference temperature unknown |
| [dowfrost-pg50-40-60c](../data/matdb/seed-v1/dowfrost-pg50-40-60c/manifest.tsv) | 4 | 0 | 4 | 20 | 4.74 | `density` [kg/m3]; `specific_heat_capacity` [J/kg/K]; `thermal_conductivity` [W/m/K]; `dynamic_viscosity` [Pa*s]; inhibited DOWFROST, 50 volume percent propylene glycol, 40–60 °C, pressure and volume-reference temperature unknown |
| [water-vapor-sutherland-ambient](../data/matdb/seed-v1/water-vapor-sutherland-ambient/manifest.tsv) | 5 | 5 | 0 | 0 | 4.31 | `molar_mass` [kg/mol]; `heat_capacity_ratio` [1]; `sutherland_reference_viscosity` [Pa*s]; `sutherland_reference_temperature` [K absolute]; `sutherland_temperature` [K interval]; dilute-vapor model parameters, constant Cp and extrapolated steam transport, not pure-phase validity |
| [copper-annealed-iacs-nbs-hb100](../data/matdb/seed-v1/copper-annealed-iacs-nbs-hb100/manifest.tsv) | 1 | 0 | 1 | 10 | 2.69 | `electrical_resistivity` [Ohm*m]; standard annealed 100% IACS copper, source-derived linear volume-resistivity reference at 10–100 °C, the handbook's measured interval |
| [aluminum-ec-h19-nbs-hb109](../data/matdb/seed-v1/aluminum-ec-h19-nbs-hb109/manifest.tsv) | 1 | 0 | 1 | 12 | 3.07 | `electrical_resistivity` [Ohm*m]; EC-H19 wire, five printed Table 1 entries at 0–30 °C and the handbook's own volume-resistivity equation at 40–100 °C, its stated range |
| [copper-rrr100-conductor-nbsir84-3007](../data/matdb/seed-v1/copper-rrr100-conductor-nbsir84-3007/manifest.tsv) | 3 | 0 | 3 | 26 | 6.14 | `density` [kg/m3]; `electrical_resistivity` [Ohm*m]; `specific_heat_capacity` [J/kg/K]; trial card, −40–300 °C, resistivity equation at RRR 100 |
| [aluminum-kahlbaum-conductor-nbs-c346](../data/matdb/seed-v1/aluminum-kahlbaum-conductor-nbs-c346/manifest.tsv) | 3 | 0 | 3 | 35 | 4.97 | `density` [kg/m3]; `electrical_resistivity` [Ohm*m]; `specific_heat_capacity` [J/kg/K]; trial card, resistivity −50–400 °C, density from 20 °C, purity not given |
| [stainless-316-20c-engineering-reference](../data/matdb/seed-v1/stainless-316-20c-engineering-reference/manifest.tsv) | 6 | 6 | 0 | 0 | 6.13 | `density` [kg/m3]; `young_modulus` [Pa]; `poisson_ratio` [1]; `specific_heat_capacity` [J/kg/K]; `thermal_conductivity` [W/m/K]; `linear_thermal_expansion_coefficient` [K-1]; explicit cross-source engineering approximation at exactly 20 °C, pressure unknown |
| [air-dry-ussa1976](../data/matdb/seed-v1/air-dry-ussa1976/manifest.tsv) | 5 | 5 | 0 | 0 | 4.80 | `molar_mass` [kg/mol]; `heat_capacity_ratio` [1]; `sutherland_reference_viscosity` [Pa*s]; `sutherland_reference_temperature` [K absolute]; `sutherland_temperature` [K interval]; bounded dry-air model parameters, with explicit conductivity-model choice |
| [silicon-cubic-25c-nasa-rp1057](../data/matdb/seed-v1/silicon-cubic-25c-nasa-rp1057/manifest.tsv) | 2 | 37 | 0 | 0 | 14.76 | `density` [kg/m3]; `stiffness` [MPa], 36 explicit engineering-Voigt components at 25 °C derived from three cubic constants; cross-source engineering reference, not a qualified wafer |
| [aisi-1045-cold-drawn](../data/matdb/seed-v1/aisi-1045-cold-drawn/manifest.tsv) | 3 | 3 | 0 | 0 | 2.19 | `tensile_elongation_50mm` [%]; `ultimate_tensile_strength` [MPa]; `yield_strength` [MPa] |
| [aisi-4140-rc33](../data/matdb/seed-v1/aisi-4140-rc33/manifest.tsv) | 7 | 14 | 0 | 0 | 5.50 | `charpy_v_notch_impact_energy` [J]; `double_shear_ultimate_strength` [GPa]; `double_shear_yield_strength` [GPa]; `tensile_elongation_2in` [%]; `tensile_reduction_of_area` [%]; `ultimate_tensile_strength` [GPa]; `yield_strength_0p2_offset` [GPa] |
| [aisi-52100-cvm-hot-hardness](../data/matdb/seed-v1/aisi-52100-cvm-hot-hardness/manifest.tsv) | 8 | 15 | 0 | 0 | 8.59 | `carbon_mass_fraction` [%]; `chromium_mass_fraction` [%]; `manganese_mass_fraction` [%]; `phosphorus_mass_fraction` [%]; `retained_austenite_volume_fraction` [%]; `rockwell_c_scale_reading` [1]; `silicon_mass_fraction` [%]; `sulfur_mass_fraction` [%] |
| [aisi-9310-cvm-carburized](../data/matdb/seed-v1/aisi-9310-cvm-carburized/manifest.tsv) | 12 | 13 | 0 | 0 | 3.84 | `carbon_mass_fraction` [%]; `carburized_case_depth` [mm]; `case_rockwell_c_scale_reading` [1]; `chromium_mass_fraction` [%]; `copper_mass_fraction` [%]; `core_rockwell_c_scale_reading` [1]; `manganese_mass_fraction` [%]; `molybdenum_mass_fraction` [%]; `nickel_mass_fraction` [%]; `phosphorus_mass_fraction` [%]; `silicon_mass_fraction` [%]; `sulfur_mass_fraction` [%] |
| [aluminum-1100-nist-cryogenic](../data/matdb/seed-v1/aluminum-1100-nist-cryogenic/manifest.tsv) | 1 | 2 | 0 | 0 | 2.19 | `thermal-conductivity` [W/m/K] |
| [aluminum-2024-t3-nasa-tn-d6448](../data/matdb/seed-v1/aluminum-2024-t3-nasa-tn-d6448/manifest.tsv) | 7 | 7 | 0 | 0 | 2.77 | `density` [kg/m3]; `linear_thermal_expansion_coefficient` [K-1]; `loss_factor_thermoelastic_peak` [1]; `poisson_ratio` [1]; `specific_heat_capacity` [J/kg/K]; `thermal_conductivity` [W/m/K]; `young_modulus` [MPa] |
| [aluminum-2024-t3-sheet-mil-hdbk-5j](../data/matdb/seed-v1/aluminum-2024-t3-sheet-mil-hdbk-5j/manifest.tsv) | 13 | 13 | 0 | 0 | 4.03 | `compression_modulus` [GPa]; `compressive_yield_l_a_basis` [MPa]; `compressive_yield_lt_a_basis` [MPa]; `density` [kg/m3]; `elongation_lt_minimum` [%]; `poisson_ratio` [1]; `shear_modulus` [GPa]; `shear_ultimate_a_basis` [MPa]; `tensile_ultimate_l_a_basis` [MPa]; `tensile_ultimate_lt_a_basis` [MPa]; `tensile_yield_l_a_basis` [MPa]; `tensile_yield_lt_a_basis` [MPa]; `young_modulus` [GPa] |
| [aluminum-2024-t4-damping-nasa-tn-d2893](../data/matdb/seed-v1/aluminum-2024-t4-damping-nasa-tn-d2893/manifest.tsv) | 7 | 7 | 0 | 0 | 2.72 | `loss_factor_1500hz` [1]; `loss_factor_150hz` [1]; `loss_factor_15hz` [1]; `loss_factor_300hz` [1]; `loss_factor_30hz` [1]; `loss_factor_700hz` [1]; `loss_factor_70hz` [1] |
| [aluminum-6061-t6-cryogenic](../data/matdb/seed-v1/aluminum-6061-t6-cryogenic/manifest.tsv) | 3 | 0 | 3 | 72 | 5.62 | `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; `young-modulus` [GPa] |
| [aluminum-7075-t6-nasa-cr-71699](../data/matdb/seed-v1/aluminum-7075-t6-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 6 | 2.03 | `thermal-conductivity` [W/m/K] |
| [aluminum-fusion-nasa-tp3287](../data/matdb/seed-v1/aluminum-fusion-nasa-tp3287/manifest.tsv) | 2 | 2 | 0 | 0 | 1.81 | `latent-heat-fusion` [J/kg]; `melting-point` [K] |
| [aluminum-liquid-nasa-tp3287](../data/matdb/seed-v1/aluminum-liquid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 10 | 2.77 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |
| [aluminum-pure-nasa-cr-71699](../data/matdb/seed-v1/aluminum-pure-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 13 | 2.64 | `thermal-conductivity` [W/m/K] |
| [aluminum-pure-nbs-c447](../data/matdb/seed-v1/aluminum-pure-nbs-c447/manifest.tsv) | 2 | 2 | 0 | 0 | 1.44 | `density` [kg/m3]; `melting_point` [K] |
| [aluminum-solid-nasa-tp3287](../data/matdb/seed-v1/aluminum-solid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 20 | 2.90 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |
| [ash-white-fpl-gtr282](../data/matdb/seed-v1/ash-white-fpl-gtr282/manifest.tsv) | 14 | 14 | 0 | 0 | 3.82 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [baldcypress-fpl-gtr282](../data/matdb/seed-v1/baldcypress-fpl-gtr282/manifest.tsv) | 13 | 13 | 0 | 0 | 3.73 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rt` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [balsa-fpl-gtr282](../data/matdb/seed-v1/balsa-fpl-gtr282/manifest.tsv) | 14 | 14 | 0 | 0 | 3.78 | `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [basswood-american-fpl-gtr282](../data/matdb/seed-v1/basswood-american-fpl-gtr282/manifest.tsv) | 14 | 14 | 0 | 0 | 3.83 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [birch-yellow-fpl-gtr282](../data/matdb/seed-v1/birch-yellow-fpl-gtr282/manifest.tsv) | 15 | 15 | 0 | 0 | 3.97 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [brass-70-30-nbs-c447-hardness](../data/matdb/seed-v1/brass-70-30-nbs-c447-hardness/manifest.tsv) | 4 | 4 | 0 | 0 | 2.67 | `hardness_brinell_annealed` [1]; `hardness_brinell_cold_rolled_11pct` [1]; `hardness_rockwell_b_cold_worked_37pct` [1]; `hardness_rockwell_b_soft_sheet` [1] |
| [brass-c26000-nist-cryogenic](../data/matdb/seed-v1/brass-c26000-nist-cryogenic/manifest.tsv) | 1 | 1 | 0 | 0 | 1.88 | `thermal-conductivity` [W/m/K] |
| [brass-cartridge-c26000-mil-hdbk-698a](../data/matdb/seed-v1/brass-cartridge-c26000-mil-hdbk-698a/manifest.tsv) | 4 | 4 | 0 | 0 | 2.17 | `density` [kg/m3]; `poisson_ratio_derived` [1]; `shear_modulus` [MPa]; `young_modulus` [MPa] |
| [brass-muntz-c28000-mil-hdbk-698a](../data/matdb/seed-v1/brass-muntz-c28000-mil-hdbk-698a/manifest.tsv) | 4 | 4 | 0 | 0 | 1.83 | `density_printed_range_low` [kg/m3]; `melting_point_liquidus` [K]; `melting_point_solidus` [K]; `thermal_conductivity` [W/m/K] |
| [brass-yellow-half-hard-damping-nasa-tn-d1467](../data/matdb/seed-v1/brass-yellow-half-hard-damping-nasa-tn-d1467/manifest.tsv) | 2 | 2 | 0 | 0 | 1.91 | `specimen_loss_factor_10ksi_500hz` [1]; `specimen_loss_factor_10ksi_50hz` [1] |
| [brick-clay-cfast-sp1041](../data/matdb/seed-v1/brick-clay-cfast-sp1041/manifest.tsv) | 5 | 5 | 0 | 0 | 5.58 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [brick-common-cfast-sp1041](../data/matdb/seed-v1/brick-common-cfast-sp1041/manifest.tsv) | 5 | 5 | 0 | 0 | 5.60 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [bronze-gunmetal-damping-rsic508](../data/matdb/seed-v1/bronze-gunmetal-damping-rsic508/manifest.tsv) | 1 | 1 | 0 | 0 | 2.11 | `specific_damping_capacity_5ksi_shear` [%] |
| [calcium-silicate-board-cfast-sp1041](../data/matdb/seed-v1/calcium-silicate-board-cfast-sp1041/manifest.tsv) | 5 | 5 | 0 | 0 | 5.71 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [cane-arundo-damping-scielo-mr20170795](../data/matdb/seed-v1/cane-arundo-damping-scielo-mr20170795/manifest.tsv) | 4 | 4 | 0 | 0 | 2.54 | `logarithmic_decrement_printed_range_high` [1]; `logarithmic_decrement_printed_range_low` [1]; `storage_modulus_printed_range_high` [MPa]; `storage_modulus_printed_range_low` [MPa] |
| [cane-arundo-reedblank-mdpi-ma18122759](../data/matdb/seed-v1/cane-arundo-reedblank-mdpi-ma18122759/manifest.tsv) | 4 | 4 | 0 | 0 | 2.36 | `density_printed_range_high` [kg/m3]; `density_printed_range_low` [kg/m3]; `young_modulus_longitudinal_printed_range_high` [MPa]; `young_modulus_longitudinal_printed_range_low` [MPa] |
| [cane-arundo-reedheel-mdpi-ma13204566](../data/matdb/seed-v1/cane-arundo-reedheel-mdpi-ma13204566/manifest.tsv) | 4 | 4 | 0 | 0 | 2.40 | `young_modulus_longitudinal` [MPa]; `young_modulus_longitudinal_water_soaked` [MPa]; `young_modulus_transverse` [MPa]; `young_modulus_transverse_water_soaked` [MPa] |
| [carbon-steel-cast-c033-nbs-c447](../data/matdb/seed-v1/carbon-steel-cast-c033-nbs-c447/manifest.tsv) | 2 | 2 | 0 | 0 | 1.43 | `hardness_brinell_annealed_1700f` [1]; `hardness_brinell_as_cast` [1] |
| [cedar-western-red-fpl-gtr282](../data/matdb/seed-v1/cedar-western-red-fpl-gtr282/manifest.tsv) | 13 | 13 | 0 | 0 | 3.73 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rt` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [cellulose-insulation-cfast-sp1041](../data/matdb/seed-v1/cellulose-insulation-cfast-sp1041/manifest.tsv) | 5 | 5 | 0 | 0 | 5.73 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [cement-mortar-cfast-sp1041](../data/matdb/seed-v1/cement-mortar-cfast-sp1041/manifest.tsv) | 5 | 5 | 0 | 0 | 5.58 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [cherry-black-fpl-gtr282](../data/matdb/seed-v1/cherry-black-fpl-gtr282/manifest.tsv) | 14 | 14 | 0 | 0 | 3.82 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [concrete-lightweight-cfast-sp1041](../data/matdb/seed-v1/concrete-lightweight-cfast-sp1041/manifest.tsv) | 5 | 5 | 0 | 0 | 5.65 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [concrete-normalweight-cfast-sp1041](../data/matdb/seed-v1/concrete-normalweight-cfast-sp1041/manifest.tsv) | 5 | 5 | 0 | 0 | 5.69 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [concrete-nsc-mix-iv-nistir6475](../data/matdb/seed-v1/concrete-nsc-mix-iv-nistir6475/manifest.tsv) | 4 | 4 | 0 | 0 | 5.89 | `compressive-strength` [MPa]; `density` [kg/m3]; `dynamic-youngs-modulus` [Pa]; `static-compressive-youngs-modulus` [MPa] |
| [copper-c11000-mil-hdbk-698a](../data/matdb/seed-v1/copper-c11000-mil-hdbk-698a/manifest.tsv) | 5 | 5 | 0 | 0 | 2.13 | `density_printed_range_high` [kg/m3]; `density_printed_range_low` [kg/m3]; `melting_point_liquidus` [K]; `melting_point_solidus` [K]; `thermal_conductivity` [W/m/K] |
| [copper-fusion-nasa-tp3287](../data/matdb/seed-v1/copper-fusion-nasa-tp3287/manifest.tsv) | 2 | 2 | 0 | 0 | 1.80 | `latent-heat-fusion` [J/kg]; `melting-point` [K] |
| [copper-liquid-nasa-tp3287](../data/matdb/seed-v1/copper-liquid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 6 | 2.62 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |
| [copper-pure-nasa-cr-71699](../data/matdb/seed-v1/copper-pure-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 15 | 2.58 | `thermal-conductivity` [W/m/K] |
| [copper-pure-nbs-c447](../data/matdb/seed-v1/copper-pure-nbs-c447/manifest.tsv) | 5 | 5 | 0 | 0 | 2.63 | `density` [kg/m3]; `hardness_brinell_annealed` [1]; `hardness_brinell_cold_drawn_56pct` [1]; `hardness_rockwell_b_cold_drawn_29pct` [1]; `melting_point` [K] |
| [copper-solid-nasa-tp3287](../data/matdb/seed-v1/copper-solid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 28 | 3.12 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |
| [cottonwood-eastern-fpl-gtr282](../data/matdb/seed-v1/cottonwood-eastern-fpl-gtr282/manifest.tsv) | 14 | 14 | 0 | 0 | 3.83 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [douglas-fir-coast-fpl-gtr282](../data/matdb/seed-v1/douglas-fir-coast-fpl-gtr282/manifest.tsv) | 15 | 15 | 0 | 0 | 3.98 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [face-g-cdtrf-g-2023-v1](../data/matdb/seed-v1/face-g-cdtrf-g-2023-v1/manifest.tsv) | 6 | 7 | 0 | 0 | 6.69 | `cyclohexane_component_volume_fraction` [%]; `diisobutylene_component_volume_fraction` [%]; `isooctane_component_volume_fraction` [%]; `n_heptane_component_volume_fraction` [%]; `reported_calculated_research_octane_number` [1]; `toluene_component_volume_fraction` [%] |
| [glass-borosilicate-duran-ntrs-19860021558](../data/matdb/seed-v1/glass-borosilicate-duran-ntrs-19860021558/manifest.tsv) | 8 | 8 | 0 | 0 | 5.30 | `density` [kg/m3]; `glass-transition-temperature` [K]; `mean-linear-thermal-expansion-coefficient` [K^-1]; `poisson-ratio` [1]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; `thermal-shock-resistance-temperature-difference` [K]; `young-modulus` [GPa] |
| [pilkington-float-glass-reference](../data/matdb/seed-v1/pilkington-float-glass-reference/manifest.tsv) | 6 | 6 | 0 | 0 | 6.98 | `density` [kg/m3]; `young-modulus` [Pa]; `poisson-ratio` [1]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; `mean-linear-thermal-expansion-coefficient` [K^-1]; opt-in 25–26 °C frozen reference for generic soda-lime float glass, source temperatures differ or are unstated, mean expansion only |
| [schott-borofloat33-reference](../data/matdb/seed-v1/schott-borofloat33-reference/manifest.tsv) | 6 | 6 | 0 | 0 | 6.51 | `density` [kg/m3]; `young-modulus` [Pa]; `poisson-ratio` [1]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; `mean-linear-thermal-expansion-coefficient` [K^-1]; opt-in 25–26 °C frozen reference for annealed BOROFLOAT 33, source temperatures differ, mean expansion only |
| [glass-fiber-insulation-cfast](../data/matdb/seed-v1/glass-fiber-insulation-cfast/manifest.tsv) | 5 | 5 | 0 | 0 | 5.37 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [glass-soda-lime-srm-1826b-nist](../data/matdb/seed-v1/glass-soda-lime-srm-1826b-nist/manifest.tsv) | 2 | 2 | 0 | 0 | 2.33 | `density` [kg/m3]; `linear_thermal_expansion_coefficient` [K^-1] |
| [gray-cast-iron-s2-s](../data/matdb/seed-v1/gray-cast-iron-s2-s/manifest.tsv) | 15 | 15 | 0 | 0 | 4.99 | `carbon_equivalent_ce` [%]; `carbon_mass_fraction` [%]; `copper_mass_fraction` [%]; `eutectic_colony_areal_density` [cm-2]; `graphite_area_fraction` [%]; `manganese_mass_fraction` [%]; `maximum_graphite_flake_length` [um]; `molybdenum_mass_fraction` [%]; `phosphorus_mass_fraction` [%]; `primary_dendrite_area_fraction` [%]; `silicon_mass_fraction` [%]; `sulfur_mass_fraction` [%]; `thermal_conductivity` [W/m/K]; `tin_mass_fraction` [%]; `ultimate_tensile_strength` [MPa] |
| [gypsum-board-5-8-cfast](../data/matdb/seed-v1/gypsum-board-5-8-cfast/manifest.tsv) | 5 | 5 | 0 | 0 | 5.47 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [gypsum-board-type-x-5-8-cfast](../data/matdb/seed-v1/gypsum-board-type-x-5-8-cfast/manifest.tsv) | 5 | 5 | 0 | 0 | 5.37 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [hemlock-western-fpl-gtr282](../data/matdb/seed-v1/hemlock-western-fpl-gtr282/manifest.tsv) | 13 | 13 | 0 | 0 | 3.73 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rt` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [inconel-x750-nasa-cr-71699](../data/matdb/seed-v1/inconel-x750-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 15 | 2.10 | `thermal-conductivity` [W/m/K] |
| [iron-pure-nasa-cr-71699](../data/matdb/seed-v1/iron-pure-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 12 | 2.16 | `thermal-conductivity` [W/m/K] |
| [jinshan-n42-pristine-temperature](../data/matdb/seed-v1/jinshan-n42-pristine-temperature/manifest.tsv) | 5 | 8 | 0 | 0 | 7.80 | `coercivity_temperature_coefficient` [K-1]; `intrinsic_coercive_field_strength` [kA/m]; `maximum_magnetic_energy_product` [kJ/m3]; `remanence_temperature_coefficient` [K-1]; `remanent_flux_density` [T] |
| [kim-baek-2026-y30-afcp-demagnetization](../data/matdb/seed-v1/kim-baek-2026-y30-afcp-demagnetization/manifest.tsv) | 1 | 2 | 0 | 0 | 5.13 | `application_model_maximum_demagnetization_fraction` [%] |
| [larch-western-fpl-gtr282](../data/matdb/seed-v1/larch-western-fpl-gtr282/manifest.tsv) | 13 | 13 | 0 | 0 | 3.73 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rt` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [lead-cast-expansion-nbs-rp500](../data/matdb/seed-v1/lead-cast-expansion-nbs-rp500/manifest.tsv) | 2 | 5 | 0 | 0 | 6.04 | `density` [kg/m3]; `mean-linear-expansion-coefficient-from-20c` [K^-1] |
| [lead-fusion-nasa-tp3287](../data/matdb/seed-v1/lead-fusion-nasa-tp3287/manifest.tsv) | 2 | 2 | 0 | 0 | 1.88 | `latent-heat-fusion` [J/kg]; `melting-point` [K] |
| [lead-liquid-nasa-tp3287](../data/matdb/seed-v1/lead-liquid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 16 | 2.90 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |
| [lead-liquid-transport-nasa-cr144016](../data/matdb/seed-v1/lead-liquid-transport-nasa-cr144016/manifest.tsv) | 4 | 0 | 4 | 18 | 5.89 | `density` [kg/m3]; `dynamic-viscosity` [Pa*s]; `surface-tension` [N/m]; `thermal-conductivity` [W/m/K] |
| [lead-pure-nbs-c447](../data/matdb/seed-v1/lead-pure-nbs-c447/manifest.tsv) | 4 | 4 | 0 | 0 | 2.23 | `density` [kg/m3]; `hardness_brinell_die_cast` [1]; `hardness_vickers_extruded` [1]; `melting_point` [K] |
| [lead-solid-conductivity-nbs-rp668](../data/matdb/seed-v1/lead-solid-conductivity-nbs-rp668/manifest.tsv) | 1 | 0 | 1 | 4 | 2.93 | `thermal-conductivity` [W/m/K] |
| [lead-solid-nasa-tp3287](../data/matdb/seed-v1/lead-solid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 20 | 2.91 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |
| [lip-perioral-invivo-mdpi-ma17153654](../data/matdb/seed-v1/lip-perioral-invivo-mdpi-ma17153654/manifest.tsv) | 3 | 3 | 0 | 0 | 1.76 | `young_modulus_effective_cheek_left` [kPa]; `young_modulus_effective_cheek_right` [kPa]; `young_modulus_effective_upper_lip` [kPa] |
| [mahogany-african-fpl-gtr282](../data/matdb/seed-v1/mahogany-african-fpl-gtr282/manifest.tsv) | 14 | 14 | 0 | 0 | 3.80 | `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [mahogany-honduras-fpl-gtr282](../data/matdb/seed-v1/mahogany-honduras-fpl-gtr282/manifest.tsv) | 14 | 14 | 0 | 0 | 3.81 | `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [maple-red-fpl-gtr282](../data/matdb/seed-v1/maple-red-fpl-gtr282/manifest.tsv) | 14 | 14 | 0 | 0 | 3.81 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [maple-sugar-fpl-gtr282](../data/matdb/seed-v1/maple-sugar-fpl-gtr282/manifest.tsv) | 14 | 14 | 0 | 0 | 3.82 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [maple-sycamore-danihelova2022](../data/matdb/seed-v1/maple-sycamore-danihelova2022/manifest.tsv) | 4 | 4 | 0 | 0 | 2.38 | `density` [kg/m3]; `dynamic_young_modulus_longitudinal` [MPa]; `log_decrement_longitudinal` [1]; `loss_factor_longitudinal` [1] |
| [music-wire-nbs-c447](../data/matdb/seed-v1/music-wire-nbs-c447/manifest.tsv) | 3 | 3 | 0 | 0 | 2.24 | `density` [kg/m3]; `tensile_strength_diameter_0p01in` [MPa]; `tensile_strength_diameter_0p20in` [MPa] |
| [music-wire-spring-moduli-fuchs-1968](../data/matdb/seed-v1/music-wire-spring-moduli-fuchs-1968/manifest.tsv) | 2 | 2 | 0 | 0 | 1.72 | `shear_modulus` [MPa]; `young_modulus` [MPa] |
| [n0602-001-nitrile-jp8-compatibility](../data/matdb/seed-v1/n0602-001-nitrile-jp8-compatibility/manifest.tsv) | 8 | 10 | 0 | 0 | 7.26 | `absorbed_fuel_volume_fraction` [%]; `jp8_alkane_fuel_polymer_partition_coefficient` [1]; `jp8_aromatic_fuel_polymer_partition_coefficient` [1]; `jp8_aromatic_to_alkane_partition_ratio` [1]; `jp8_volume_swell_aromatic_fraction_r_squared` [1]; `jp8_volume_swell_per_aromatic_volume_fraction` [1]; `jp8_volume_swell_zero_aromatic_intercept` [%]; `tga_semivolatile_mass_fraction` [%] |
| [naca-tn-2680-isooctane-flame-speed](../data/matdb/seed-v1/naca-tn-2680-isooctane-flame-speed/manifest.tsv) | 2 | 16 | 0 | 0 | 19.29 | `maximum_laminar_flame_speed` [cm/s]; `minimum_reported_fuel_mole_fraction_purity` [%] |
| [napc-pe-5-l-1274-gear-oil](../data/matdb/seed-v1/napc-pe-5-l-1274-gear-oil/manifest.tsv) | 3 | 3 | 0 | 0 | 1.71 | `flash_point_temperature` [K]; `reported_specific_gravity` [1]; `total_acid_number_as_koh_mass_per_oil_mass` [mg/g] |
| [napc-pe-5-l-1307-1553-gear-oil](../data/matdb/seed-v1/napc-pe-5-l-1307-1553-gear-oil/manifest.tsv) | 4 | 6 | 0 | 0 | 3.21 | `flash_point_temperature` [K]; `pour_point_temperature` [K]; `reported_specific_gravity` [1]; `total_acid_number_as_koh_mass_per_oil_mass` [mg/g] |
| [nasa-cr-115153-water-ethylene-glycol](../data/matdb/seed-v1/nasa-cr-115153-water-ethylene-glycol/manifest.tsv) | 9 | 11 | 0 | 0 | 6.19 | `density` [kg/m3]; `sodium_benzoate_mass_fraction_lower_bound` [%]; `sodium_benzoate_mass_fraction_upper_bound` [%]; `sodium_nitrite_mass_fraction_lower_bound` [%]; `sodium_nitrite_mass_fraction_upper_bound` [%]; `specific_heat_capacity` [J/kg/K]; `thermal_conductivity` [W/m/K]; `water_mass_fraction_lower_bound` [%]; `water_mass_fraction_upper_bound` [%] |
| [nasa-cr-195445-omc-ps200-rotary-coating](../data/matdb/seed-v1/nasa-cr-195445-omc-ps200-rotary-coating/manifest.tsv) | 4 | 7 | 0 | 0 | 9.14 | `ps200_baf2_caf2_eutectic_feedstock_mass_fraction` [%]; `ps200_bonded_chromium_carbide_feedstock_mass_fraction` [%]; `ps200_silver_feedstock_mass_fraction` [%]; `surface_roughness_rms` [um] |
| [nasa-cr-4538-tempel-24n208-m19](../data/matdb/seed-v1/nasa-cr-4538-tempel-24n208-m19/manifest.tsv) | 3 | 3 | 0 | 0 | 5.48 | `lamination_thickness` [m]; `nominal_silicon_mass_fraction` [%]; `specific_hysteresis_loss_rating` [W/kg] |
| [nasa-tn-d-8184-m19-material-deck](../data/matdb/seed-v1/nasa-tn-d-8184-m19-material-deck/manifest.tsv) | 6 | 5 | 1 | 14 | 8.94 | `core_loss_frequency_power_law_exponent` [1]; `core_loss_reference_flux_density` [T]; `core_loss_reference_frequency` [Hz]; `lamination_thickness` [m]; `magnetic_flux_density` [T]; `specific_core_loss` [W/kg] |
| [nasa-uam-cooltherm-ep2000-180c-cure](../data/matdb/seed-v1/nasa-uam-cooltherm-ep2000-180c-cure/manifest.tsv) | 2 | 2 | 0 | 0 | 2.89 | `highest_completed_post_cure_temperature` [degC]; `manufacturer_recommended_final_cure_temperature` [degC] |
| [nasa-uam-mw16c-polyimide-magnet-wire](../data/matdb/seed-v1/nasa-uam-mw16c-polyimide-magnet-wire/manifest.tsv) | 2 | 2 | 0 | 0 | 3.12 | `thermal_endurance_reference_duration` [h]; `thermal_endurance_reference_temperature` [degC] |
| [nasa-uam-nomex-410-slot-liner](../data/matdb/seed-v1/nasa-uam-nomex-410-slot-liner/manifest.tsv) | 1 | 1 | 0 | 0 | 1.92 | `selected_slot_liner_thickness` [mm] |
| [ngyc-n42-sintered-nickel-coated](../data/matdb/seed-v1/ngyc-n42-sintered-nickel-coated/manifest.tsv) | 3 | 4 | 0 | 0 | 3.24 | `coercive_field_strength` [kA/m]; `maximum_magnetic_energy_product` [kJ/m3]; `remanent_flux_density` [mT] |
| [nickel-pure-nasa-cr-71699](../data/matdb/seed-v1/nickel-pure-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 13 | 2.03 | `thermal-conductivity` [W/m/K] |
| [nist-srm-1720-northern-continental-air](../data/matdb/seed-v1/nist-srm-1720-northern-continental-air/manifest.tsv) | 4 | 4 | 0 | 0 | 6.27 | `information_argon_amount_fraction` [%]; `information_carbon_monoxide_amount_fraction_lower_bound` [%]; `information_carbon_monoxide_amount_fraction_upper_bound` [%]; `information_oxygen_amount_fraction` [%] |
| [nist-srm-2728-auto-emission-reference-gas](../data/matdb/seed-v1/nist-srm-2728-auto-emission-reference-gas/manifest.tsv) | 4 | 4 | 0 | 0 | 6.28 | `information_total_other_hydrocarbons_propane_equivalent_amount_fraction` [%]; `nominal_carbon_dioxide_amount_fraction` [%]; `nominal_carbon_monoxide_amount_fraction` [%]; `nominal_propane_amount_fraction` [%] |
| [ofhc-copper-rrr100](../data/matdb/seed-v1/ofhc-copper-rrr100/manifest.tsv) | 2 | 0 | 2 | 48 | 4.29 | `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [osb-aspen-pu-1992-mill7-fpl-gtr282](../data/matdb/seed-v1/osb-aspen-pu-1992-mill7-fpl-gtr282/manifest.tsv) | 6 | 6 | 0 | 0 | 4.22 | `bending-moe-parallel` [GPa]; `bending-moe-perpendicular` [GPa]; `bending-mor-parallel` [MPa]; `bending-mor-perpendicular` [MPa]; `internal-bond-strength` [MPa]; `specific-gravity` [1] |
| [osb-southern-pine-biblis-1989-mill1-fpl-gtr282](../data/matdb/seed-v1/osb-southern-pine-biblis-1989-mill1-fpl-gtr282/manifest.tsv) | 6 | 6 | 0 | 0 | 4.32 | `bending-moe-parallel` [GPa]; `bending-moe-perpendicular` [GPa]; `bending-mor-parallel` [MPa]; `bending-mor-perpendicular` [MPa]; `internal-bond-strength` [MPa]; `specific-gravity` [1] |
| [peek-nasa-thermic-plate](../data/matdb/seed-v1/peek-nasa-thermic-plate/manifest.tsv) | 3 | 9 | 0 | 0 | 4.83 | `density` [kg/m3]; `specific_heat_capacity` [J/kg/K]; `thermal_conductivity` [W/m/K] |
| [pennzane-shf-x-2000-bearing-oil](../data/matdb/seed-v1/pennzane-shf-x-2000-bearing-oil/manifest.tsv) | 5 | 7 | 0 | 0 | 2.55 | `density` [g/mL]; `flash_point_temperature` [degC]; `kinematic_viscosity` [mm^2/s]; `pour_point_temperature` [degC]; `viscosity_index_scale_reading` [1] |
| [phosphor-bronze-5a-mil-hdbk-698a](../data/matdb/seed-v1/phosphor-bronze-5a-mil-hdbk-698a/manifest.tsv) | 3 | 3 | 0 | 0 | 1.98 | `density` [kg/m3]; `shear_modulus` [MPa]; `young_modulus` [MPa] |
| [phosphor-bronze-c51000-mil-hdbk-698a](../data/matdb/seed-v1/phosphor-bronze-c51000-mil-hdbk-698a/manifest.tsv) | 4 | 4 | 0 | 0 | 1.98 | `density_printed_range_low` [kg/m3]; `melting_point_liquidus` [K]; `melting_point_solidus` [K]; `thermal_conductivity` [W/m/K] |
| [phosphor-bronze-c51000-nist-mono177](../data/matdb/seed-v1/phosphor-bronze-c51000-nist-mono177/manifest.tsv) | 2 | 2 | 0 | 0 | 1.92 | `poisson_ratio` [1]; `young_modulus` [MPa] |
| [plywood-douglas-fir-fpl-gtr282](../data/matdb/seed-v1/plywood-douglas-fir-fpl-gtr282/manifest.tsv) | 6 | 6 | 0 | 0 | 4.52 | `bending-moe` [GPa]; `bending-mor` [MPa]; `fiber-stress-proportional-limit` [MPa]; `glue-line-shear-strength` [MPa]; `rail-shear-strength` [MPa]; `specific-gravity` [1] |
| [plywood-southern-pine-fpl-gtr282](../data/matdb/seed-v1/plywood-southern-pine-fpl-gtr282/manifest.tsv) | 6 | 6 | 0 | 0 | 4.54 | `bending-moe` [GPa]; `bending-mor` [MPa]; `fiber-stress-proportional-limit` [MPa]; `glue-line-shear-strength` [MPa]; `rail-shear-strength` [MPa]; `specific-gravity` [1] |
| [ptfe-teflon-nist-cryogenic](../data/matdb/seed-v1/ptfe-teflon-nist-cryogenic/manifest.tsv) | 2 | 4 | 0 | 0 | 2.53 | `specific_heat_capacity` [J/kg/K]; `thermal_conductivity` [W/m/K] |
| [pvc-cryogenic-nist](../data/matdb/seed-v1/pvc-cryogenic-nist/manifest.tsv) | 2 | 3 | 0 | 0 | 3.85 | `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [redwood-old-growth-fpl-gtr282](../data/matdb/seed-v1/redwood-old-growth-fpl-gtr282/manifest.tsv) | 13 | 13 | 0 | 0 | 3.74 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rt` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [rheolube-2000-pennzane-grease](../data/matdb/seed-v1/rheolube-2000-pennzane-grease/manifest.tsv) | 3 | 3 | 0 | 0 | 1.89 | `density` [g/cm3]; `nlgi_consistency_grade` [1]; `oil_separation_mass_fraction` [%] |
| [rosewood-brazilian-fpl-gtr282](../data/matdb/seed-v1/rosewood-brazilian-fpl-gtr282/manifest.tsv) | 3 | 3 | 0 | 0 | 2.35 | `modulus_of_elasticity_bending` [MPa]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [rosewood-indian-fpl-gtr282](../data/matdb/seed-v1/rosewood-indian-fpl-gtr282/manifest.tsv) | 3 | 3 | 0 | 0 | 2.35 | `modulus_of_elasticity_bending` [MPa]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [sapele-fpl-gtr190](../data/matdb/seed-v1/sapele-fpl-gtr190/manifest.tsv) | 7 | 7 | 0 | 0 | 2.86 | `bending_modulus_of_elasticity` [GPa]; `compression_parallel_max` [MPa]; `modulus_of_rupture` [MPa]; `shear_parallel_max` [MPa]; `side_hardness` [N]; `specific_gravity_green_basis` [1]; `work_to_maximum_load` [kJ/m3] |
| [sjolund-2020-y30-catalog-model-inputs](../data/matdb/seed-v1/sjolund-2020-y30-catalog-model-inputs/manifest.tsv) | 5 | 5 | 0 | 0 | 7.63 | `coercive_field_strength` [kA/m]; `intrinsic_coercive_field_strength` [kA/m]; `maximum_magnetic_energy_product` [kJ/m3]; `model_relative_permeability` [1]; `remanent_flux_density` [mT] |
| [spruce-engelmann-fpl-gtr282](../data/matdb/seed-v1/spruce-engelmann-fpl-gtr282/manifest.tsv) | 15 | 15 | 0 | 0 | 3.97 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [spruce-norway-danihelova2022](../data/matdb/seed-v1/spruce-norway-danihelova2022/manifest.tsv) | 4 | 4 | 0 | 0 | 2.34 | `density` [kg/m3]; `dynamic_young_modulus_longitudinal` [MPa]; `log_decrement_longitudinal` [1]; `loss_factor_longitudinal` [1] |
| [spruce-sitka-fpl-gtr282](../data/matdb/seed-v1/spruce-sitka-fpl-gtr282/manifest.tsv) | 15 | 15 | 0 | 0 | 3.97 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [spruce-sitka-loss-qiu2026](../data/matdb/seed-v1/spruce-sitka-loss-qiu2026/manifest.tsv) | 2 | 2 | 0 | 0 | 2.45 | `loss_factor_longitudinal` [1]; `loss_factor_longitudinal_mode5` [1] |
| [stainless-17-4ph-h1025-bar-mil-hdbk-5j](../data/matdb/seed-v1/stainless-17-4ph-h1025-bar-mil-hdbk-5j/manifest.tsv) | 9 | 9 | 0 | 0 | 3.16 | `compression_modulus` [GPa]; `compressive_yield_l_s_basis` [MPa]; `elongation_l_s_basis` [%]; `poisson_ratio` [1]; `shear_modulus` [GPa]; `shear_ultimate_s_basis` [MPa]; `tensile_ultimate_l_s_basis` [MPa]; `tensile_yield_l_s_basis` [MPa]; `young_modulus` [GPa] |
| [stainless-301-annealed-mil-hdbk-5j](../data/matdb/seed-v1/stainless-301-annealed-mil-hdbk-5j/manifest.tsv) | 18 | 17 | 1 | 4 | 5.99 | `compression_modulus_l` [GPa]; `compressive_yield_l_s_basis` [MPa]; `compressive_yield_lt_s_basis` [MPa]; `density` [kg/m3]; `elongation_lt_s_basis` [%]; `poisson_ratio` [1]; `shear_modulus` [GPa]; `shear_ultimate_s_basis` [MPa]; `tensile_ultimate_l_s_basis` [MPa]; `tensile_ultimate_lt_s_basis` [MPa]; `tensile_yield_fraction` [1]; `tensile_yield_fraction_1033k` [1]; `tensile_yield_fraction_478k` [1]; `tensile_yield_fraction_589k` [1]; `tensile_yield_fraction_811k` [1]; `tensile_yield_l_s_basis` [MPa]; `tensile_yield_lt_s_basis` [MPa]; `young_modulus_l` [GPa] |
| [stainless-301-full-hard-mil-hdbk-5j](../data/matdb/seed-v1/stainless-301-full-hard-mil-hdbk-5j/manifest.tsv) | 13 | 13 | 0 | 0 | 4.24 | `compressive_yield_l_b_basis` [MPa]; `compressive_yield_lt_b_basis` [MPa]; `density` [kg/m3]; `elongation_lt_minimum` [%]; `poisson_ratio` [1]; `shear_modulus` [GPa]; `shear_ultimate_b_basis` [MPa]; `tensile_ultimate_l_b_basis` [MPa]; `tensile_ultimate_lt_b_basis` [MPa]; `tensile_yield_l_b_basis` [MPa]; `tensile_yield_lt_b_basis` [MPa]; `young_modulus_l` [GPa]; `young_modulus_lt` [GPa] |
| [stainless-304-nist-cryogenic](../data/matdb/seed-v1/stainless-304-nist-cryogenic/manifest.tsv) | 5 | 0 | 5 | 54 | 8.35 | `linear-expansion-relative-to-293k` [1]; `linear-thermal-expansion-coefficient` [K^-1, model-derived]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; `young-modulus` [GPa] |
| [stainless-304a-nasa-cr-71699](../data/matdb/seed-v1/stainless-304a-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 7 | 2.06 | `thermal-conductivity` [W/m/K] |
| [stainless-316-nist-cryogenic](../data/matdb/seed-v1/stainless-316-nist-cryogenic/manifest.tsv) | 5 | 0 | 5 | 55 | 8.53 | `linear-expansion-relative-to-293k` [1]; `linear-thermal-expansion-coefficient` [K^-1, model-derived]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K]; `young-modulus` [GPa] |
| [stainless-347-nasa-cr-71699](../data/matdb/seed-v1/stainless-347-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 13 | 2.07 | `thermal-conductivity` [W/m/K] |
| [steel-4130-sheet-normalized-mil-hdbk-5j](../data/matdb/seed-v1/steel-4130-sheet-normalized-mil-hdbk-5j/manifest.tsv) | 10 | 10 | 0 | 0 | 3.58 | `compression_modulus` [GPa]; `compressive_yield_s_basis` [MPa]; `density` [kg/m3]; `elongation_t_minimum` [%]; `poisson_ratio` [1]; `shear_modulus` [GPa]; `shear_ultimate_s_basis` [MPa]; `tensile_ultimate_s_basis` [MPa]; `tensile_yield_s_basis` [MPa]; `young_modulus` [GPa] |
| [sweetgum-fpl-gtr282](../data/matdb/seed-v1/sweetgum-fpl-gtr282/manifest.tsv) | 15 | 15 | 0 | 0 | 3.97 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [teak-fpl-gtr190](../data/matdb/seed-v1/teak-fpl-gtr190/manifest.tsv) | 7 | 7 | 0 | 0 | 2.81 | `bending_modulus_of_elasticity` [GPa]; `compression_parallel_max` [MPa]; `modulus_of_rupture` [MPa]; `shear_parallel_max` [MPa]; `side_hardness` [N]; `specific_gravity_green_basis` [1]; `work_to_maximum_load` [kJ/m3] |
| [tin-fusion-nasa-tp3287](../data/matdb/seed-v1/tin-fusion-nasa-tp3287/manifest.tsv) | 2 | 2 | 0 | 0 | 1.80 | `latent-heat-fusion` [J/kg]; `melting-point` [K] |
| [tin-liquid-nasa-tp3287](../data/matdb/seed-v1/tin-liquid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 12 | 2.85 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |
| [tin-pure-nbs-c447](../data/matdb/seed-v1/tin-pure-nbs-c447/manifest.tsv) | 2 | 2 | 0 | 0 | 1.42 | `density` [kg/m3]; `melting_point` [K] |
| [tin-solid-nasa-tp3287](../data/matdb/seed-v1/tin-solid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 16 | 2.81 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |
| [tissue-density-stated-plos-pcbi1004907](../data/matdb/seed-v1/tissue-density-stated-plos-pcbi1004907/manifest.tsv) | 1 | 1 | 0 | 0 | 1.31 | `density_stated_soft_tissue` [kg/m3] |
| [titanium-a110at-nasa-cr-71699](../data/matdb/seed-v1/titanium-a110at-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 7 | 2.19 | `thermal-conductivity` [W/m/K] |
| [titanium-pure-nasa-cr-71699](../data/matdb/seed-v1/titanium-pure-nasa-cr-71699/manifest.tsv) | 1 | 0 | 1 | 9 | 2.05 | `thermal-conductivity` [W/m/K] |
| [torrent-2018-m19-steinmetz-inputs](../data/matdb/seed-v1/torrent-2018-m19-steinmetz-inputs/manifest.tsv) | 10 | 10 | 0 | 0 | 12.17 | `equation_4_flux_density_exponent_n` [1]; `equation_4_frequency_exponent_a` [1]; `equation_4_reported_k_h_numeric` [1]; `equation_4_reported_output_scale_numeric` [1]; `equation_5_flux_density_exponent_z` [1]; `equation_5_frequency_exponent_x` [1]; `equation_5_reported_k_f_numeric` [1]; `equation_5_reported_output_scale_numeric` [1]; `equation_5_sheet_thickness_e` [m]; `equation_5_thickness_exponent_y` [1] |
| [twomass-if72-standard-plos-pone0187486](../data/matdb/seed-v1/twomass-if72-standard-plos-pone0187486/manifest.tsv) | 6 | 6 | 0 | 0 | 2.27 | `model_fold_length` [cm]; `model_mass_lower` [g]; `model_mass_upper` [g]; `model_stiffness_coupling` [N/m]; `model_stiffness_lower` [N/m]; `model_stiffness_upper` [N/m] |
| [urethane-rigid-foam-insulation-cfast](../data/matdb/seed-v1/urethane-rigid-foam-insulation-cfast/manifest.tsv) | 5 | 5 | 0 | 0 | 5.44 | `density` [kg/m3]; `emissivity` [1]; `nominal-thickness` [m]; `specific-heat-capacity` [J/kg/K]; `thermal-conductivity` [W/m/K] |
| [vocalfold-felid-rheometry-plos-pone0027029](../data/matdb/seed-v1/vocalfold-felid-rheometry-plos-pone0027029/manifest.tsv) | 6 | 6 | 0 | 0 | 2.43 | `loss_tangent_lion` [1]; `loss_tangent_tiger` [1]; `shear_loss_modulus_printed_range_high` [Pa]; `shear_loss_modulus_printed_range_low` [Pa]; `shear_storage_modulus_printed_range_high` [Pa]; `shear_storage_modulus_printed_range_low` [Pa] |
| [vocalfold-human-indentation-jvoice-pmc12180296](../data/matdb/seed-v1/vocalfold-human-indentation-jvoice-pmc12180296/manifest.tsv) | 3 | 3 | 0 | 0 | 1.91 | `young_modulus_effective_inferior` [kPa]; `young_modulus_effective_medial` [kPa]; `young_modulus_effective_superior` [kPa] |
| [vocalfold-porcine-aspiration-mdpi-s21092923](../data/matdb/seed-v1/vocalfold-porcine-aspiration-mdpi-s21092923/manifest.tsv) | 4 | 4 | 0 | 0 | 2.18 | `young_modulus_dynamic_day_printed_range_high` [kPa]; `young_modulus_dynamic_day_printed_range_low` [kPa]; `young_modulus_dynamic_printed_range_high` [kPa]; `young_modulus_dynamic_printed_range_low` [kPa] |
| [walnut-black-fpl-gtr282](../data/matdb/seed-v1/walnut-black-fpl-gtr282/manifest.tsv) | 15 | 15 | 0 | 0 | 3.97 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [water-liquid-iapws-sr6-08](../data/matdb/seed-v1/water-liquid-iapws-sr6-08/manifest.tsv) | 6 | 0 | 6 | 90 | 10.74 | `density` [kg/m3]; `dynamic_viscosity` [Pa*s]; `specific_enthalpy` [J/kg]; `specific_heat_capacity` [J/kg/K]; `thermal_conductivity` [W/m/K]; `volumetric_thermal_expansion_coefficient` [K^-1, source-equation derived] |
| [waterborne-preservative-treated-lumber-fpl-gtr282](../data/matdb/seed-v1/waterborne-preservative-treated-lumber-fpl-gtr282/manifest.tsv) | 4 | 4 | 0 | 0 | 4.97 | `post-treatment-redrying-standard-temperature-limit` [K]; `post-treatment-redrying-temperature-threshold` [K]; `waterborne-retention-high-reference` [kg/m3]; `waterborne-retention-low-threshold` [kg/m3] |
| [wo2018-125520-formulation-8-5w30](../data/matdb/seed-v1/wo2018-125520-formulation-8-5w30/manifest.tsv) | 11 | 12 | 0 | 0 | 9.02 | `cold_cranking_simulator_dynamic_viscosity` [mPa*s]; `high_temperature_high_shear_dynamic_viscosity` [mPa*s]; `infineum_p6003_component_mass_fraction` [%]; `kinematic_viscosity` [mm^2/s]; `mini_rotary_viscometer_dynamic_viscosity` [mPa*s]; `noack_mass_loss_fraction` [%]; `pour_point_temperature` [degC]; `spectrasyn_4_component_mass_fraction` [%]; `spectrasyn_elite_150_component_mass_fraction` [%]; `synesstic_5_component_mass_fraction` [%]; `viscosity_index_scale_reading` [1] |
| [yellow-poplar-fpl-gtr282](../data/matdb/seed-v1/yellow-poplar-fpl-gtr282/manifest.tsv) | 15 | 15 | 0 | 0 | 3.98 | `density` [kg/m3]; `er_over_el` [1]; `et_over_el` [1]; `glr_over_el` [1]; `glt_over_el` [1]; `grt_over_el` [1]; `modulus_of_elasticity_bending` [MPa]; `nu_lr` [1]; `nu_lt` [1]; `nu_rl` [1]; `nu_rt` [1]; `nu_tl` [1]; `nu_tr` [1]; `specific_gravity` [1]; `young_modulus_longitudinal` [MPa] |
| [zinc-fusion-nasa-tp3287](../data/matdb/seed-v1/zinc-fusion-nasa-tp3287/manifest.tsv) | 2 | 2 | 0 | 0 | 1.80 | `latent-heat-fusion` [J/kg]; `melting-point` [K] |
| [zinc-liquid-nasa-tp3287](../data/matdb/seed-v1/zinc-liquid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 10 | 2.74 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |
| [zinc-pure-nbs-c447](../data/matdb/seed-v1/zinc-pure-nbs-c447/manifest.tsv) | 2 | 2 | 0 | 0 | 1.42 | `density` [kg/m3]; `melting_point` [K] |
| [zinc-solid-nasa-tp3287](../data/matdb/seed-v1/zinc-solid-nasa-tp3287/manifest.tsv) | 2 | 0 | 2 | 14 | 2.70 | `specific-enthalpy-reference-29815k` [J/kg]; `specific-heat-capacity` [J/kg/K] |

## Interface bundles

These properties belong to an ordered pair of surfaces and a declared environment/history. They are not bulk properties of either constituent in isolation.

| Source bundle | Metrics | Scalar claims | Curve claims | Knots | KiB | Populated property names [source units] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [deaconescu-2020-ptfe-cf10-steel-bore-interface](../data/matdb/seed-v1/deaconescu-2020-ptfe-cf10-steel-bore-interface/manifest.tsv) | 1 | 7 | 0 | 0 | 13.38 | `fluid-film-thickness` [m] |
| [mahle-wo2019072721-ptfe-nickel-sic-coated-bore-interface](../data/matdb/seed-v1/mahle-wo2019072721-ptfe-nickel-sic-coated-bore-interface/manifest.tsv) | 11 | 11 | 0 | 0 | 15.35 | `patent_claim_honed_liner_arithmetic_mean_roughness_approximate` [m]; `patent_claim_liner_layer_thickness_lower_exclusive_bound` [m]; `patent_claim_liner_layer_thickness_preferred` [m]; `patent_claim_liner_layer_thickness_upper_exclusive_bound` [m]; `patent_claim_liner_silicon_carbide_mass_fraction_approximate_lower_bound` [%]; `patent_claim_liner_silicon_carbide_mass_fraction_approximate_upper_bound` [%]; `patent_claim_silicon_carbide_particle_diameter_lower_exclusive_bound` [m]; `patent_claim_silicon_carbide_particle_diameter_preferred` [m]; `patent_claim_silicon_carbide_particle_diameter_upper_exclusive_bound` [m]; `patent_embodiment_liner_silicon_carbide_mass_fraction_lower_bound` [%]; `patent_embodiment_liner_silicon_carbide_mass_fraction_upper_bound` [%] |
| [nasa-52100-dry-air-interface](../data/matdb/seed-v1/nasa-52100-dry-air-interface/manifest.tsv) | 1 | 1 | 0 | 0 | 2.30 | `kinetic-friction-coefficient` [1] |
| [nasa-52100-gxl320a-vacuum-interface](../data/matdb/seed-v1/nasa-52100-gxl320a-vacuum-interface/manifest.tsv) | 3 | 3 | 0 | 0 | 3.96 | `kinetic-friction-coefficient` [1]; `kinetic-friction-coefficient-observed-maximum` [1]; `kinetic-friction-coefficient-observed-minimum` [1] |
| [nasa-tn-d-2223-4340-high-lead-bronze-journal](../data/matdb/seed-v1/nasa-tn-d-2223-4340-high-lead-bronze-journal/manifest.tsv) | 1 | 1 | 0 | 0 | 3.05 | `maximum-demonstrated-unit-bearing-load` [Pa] |
| [yilmaz-2026-a2017-seiken-llc-ra005-wetting](../data/matdb/seed-v1/yilmaz-2026-a2017-seiken-llc-ra005-wetting/manifest.tsv) | 1 | 1 | 0 | 0 | 3.24 | `static-contact-angle` [1] |
| [yilmaz-2026-a2017-seiken-llc-ra3-wetting](../data/matdb/seed-v1/yilmaz-2026-a2017-seiken-llc-ra3-wetting/manifest.tsv) | 1 | 1 | 0 | 0 | 3.24 | `static-contact-angle` [1] |
| [zhang-2021-carbon-ptfe-cr-piston-rod](../data/matdb/seed-v1/zhang-2021-carbon-ptfe-cr-piston-rod/manifest.tsv) | 4 | 4 | 0 | 0 | 5.86 | `single-seal-instroke-friction-force-at-source-observed-maximum` [N]; `single-seal-instroke-friction-force-at-source-observed-minimum` [N]; `single-seal-outstroke-friction-force-at-source-observed-maximum` [N]; `single-seal-outstroke-friction-force-at-source-observed-minimum` [N] |

## Species records

Each row has two populated numerical metadata fields, molar mass and reference pressure. Identity, phase, EOS and reference convention are additional categorical metadata. These records do not supply heat capacity or a temperature-dependent thermodynamic model.

| Bundle | Species | Molar mass | Reference pressure | Phase / EOS | KiB |
| --- | --- | --- | --- | --- | ---: |
| [argon](../data/matdb/seed-v1/argon/manifest.tsv) | `Ar` | 39.94800 g/mol | 100 kPa | gas / ideal-gas | 0.60 |
| [carbon-dioxide](../data/matdb/seed-v1/carbon-dioxide/manifest.tsv) | `CO2` | 44.00950 g/mol | 100 kPa | gas / ideal-gas | 0.61 |
| [carbon-monoxide](../data/matdb/seed-v1/carbon-monoxide/manifest.tsv) | `CO` | 28.01010 g/mol | 100 kPa | gas / ideal-gas | 0.60 |
| [methane](../data/matdb/seed-v1/methane/manifest.tsv) | `CH4` | 16.04246 g/mol | 100 kPa | gas / ideal-gas | 0.61 |
| [nitrogen](../data/matdb/seed-v1/nitrogen/manifest.tsv) | `N2` | 28.01340 g/mol | 100 kPa | gas / ideal-gas | 0.60 |
| [oxygen](../data/matdb/seed-v1/oxygen/manifest.tsv) | `O2` | 31.99880 g/mol | 100 kPa | gas / ideal-gas | 0.60 |
| [water-vapor](../data/matdb/seed-v1/water-vapor/manifest.tsv) | `H2O` | 18.01528 g/mol | 100 kPa | gas / ideal-gas | 0.61 |

## Contact-law cards

These three cards have three authored law parameters each. None is measured identification data; read their pair, geometry, validity and graze advisory before use. Two are authored Estimate-class inputs. The jawari card is fixture-calibrated: its `(K, alpha)` were fitted to a FrankenSim fixture, so `ContactLawCard::load` refuses it (`FixtureCalibrated`), and only tests reproducing that fixture read it, through `load_named_fixture`.

| Bundle | Law | K [N/m^alpha] | alpha | chi [s/m] | KiB |
| --- | --- | ---: | ---: | ---: | ---: |
| [contact-cane-reed-on-mouthpiece-lay](../data/matdb/seed-v1/contact-cane-reed-on-mouthpiece-lay/manifest.tsv) | `penalty-power` | 1.0e7 | 2.0 | 1.0e-4 | 1.26 |
| [contact-jawari-bone-bridge](../data/matdb/seed-v1/contact-jawari-bone-bridge/manifest.tsv) (fixture-calibrated; refused by `load`) | `penalty-power` | 1.0e8 | 2.0 | 0.0 | 1.27 |
| [contact-string-on-fret-nickel](../data/matdb/seed-v1/contact-string-on-fret-nickel/manifest.tsv) | `penalty-power` | 5.0e7 | 1.5 | 0.0 | 1.23 |

## What the counts do not establish

A count of populated properties is not a completeness score against a simulation's requirements. Many records are exact-temperature points or narrow source conditions. A source may supply density while lacking conductivity, heat capacity, mechanics, loss, optics or a constitutive model. A temperature curve for one property does not extend another property's domain. Material names do not make separately sourced specimens compatible.

The metric counts also include composition fractions, test ratings, manufacturing limits and other source-specific quantities stored as properties. Eighteen populated names do not necessarily mean eighteen constitutive inputs useful to a particular solver; the listed names show what is actually present.

For example, the two stainless cryogenic packs now contain four property names each, with continuous engineering approximations over declared intervals. They still lack density, an instantaneous expansion-coefficient law, process-specific specimen binding, and full coupled-model inputs. The two solid-lead packs added in this snapshot describe different specimens: RP500 sample 1144 has density and four interval-mean expansion measurements, while RP668 L.S. has a conductivity estimate with an explicitly assumed absolute calibration. They cannot silently be assembled into one condition-matched lead specimen.

The current seed contains no NASA-9 or kinetics source profiles, even though the offline compiler has code for those formats. The seven species records must not be mistaken for seven complete gas models. Likewise, the three contact cards follow their separate direct-loader path; the common bulk-pack compiler command is not their loader.

To inspect a specific bundle, start with its linked manifest, then its referenced TSV and the [seed README](../data/matdb/seed-v1/README.md). To compile a bulk bundle, the command shape is:

```bash
cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/stainless-304-nist-cryogenic/manifest.tsv \
  --out /path/to/304.fsmatpk
```

Use the repository's required remote execution policy for Cargo work. For discovery, pass generated packs to the CLI with a declared request such as [stainless-thermomechanical.json](../examples/material-discovery/stainless-thermomechanical.json). Successful discovery establishes the requested data/model coverage, not physical validation of a full run.

This table was counted directly from every current manifest and its referenced source, using populated scalar/curve records and explicit property-name mappings. It was not generated by executing every compiler or solver. It is a dated working-tree snapshot: later source edits require recounting before quoting its totals as current.

## 2026-10-28 panel, solder and polymer temperature additions

This later increment adds **13 profiles and 119 claims** beyond the preceding
dated snapshots: three WISA/STEICO construction profiles (77 claims), two SAC305
creep profiles and three Indium ribbon alloys (31 claims), and five NIST polymer
thermal-reference profiles (11 claims). The last group comprises nine curves
with 801 knots and two nominal-density metadata labels, not eleven measured
temperature laws. See the [seed catalog extension](../data/matdb/seed-v1/README.md#temperature-response-engineered-panels-and-solder-extension-2026-10-28)
for exact profile links and supported ranges.

The new `fs_material::thermal::transport::PreparedThermalTransport` consumes
canonical continuously supported density/specific-heat/conductivity paths and
derives local heat capacity, diffusivity and effusivity without repeated database
queries. It does not fill missing density or combine incompatible source
conditions. Panel orthotropy, complete solder creep/phase-change laws and
matched polymer thermomechanics remain limited by the available source data.

## 2026-10-28 volumetric and conditioned-material increment

This increment adds **13 source profiles and 101 claims**: four named polyolefin
films (16), one repeated polypropylene MTPS experiment (21), two cured adhesive
TPS experiments (6), two carbon-fiber constituents (18), and four exact concrete
or cement-mortar mixes (40). Counts include reported statistics and derived
source values; they are not a count of independent measurements or complete
material laws. Exact paths and applicability are in the
[seed catalog](../data/matdb/seed-v1/README.md#volumetric-thermal-inputs-and-conditioned-materials-2026-10-28).

The shared material layer now consumes direct volumetric capacity/conductivity
without manufacturing missing density or Cp, and derives constant-mass density
from explicitly declared engineering free-expansion sources. These use the
existing source evaluator and preserve parent evidence and conditions. Missing
temperature trajectories, matched specimens, full laminate tensors and complete
cementitious constitutive laws remain separate acquisition/model gaps.

## 2026-10-28 compatible thermal-curve and panel increment

This increment adds **13 profiles and 100 claims**: four FSRI foam products
(32), four FSRI polymer sheets (32), and five Kronobuild/GUTEX/STEICO construction
boards (36). Exact manifests and source distinctions are linked in the
[seed catalog](../data/matdb/seed-v1/README.md#compatible-foam-plastic-and-panel-thermal-data-2026-10-28).
The eight FSRI sets preserve native C_vol(T), rounded published Cp, apparent
conductivity, an explicit local-k approximation, separate scatter statistics and
temperature-unspecified normalization density. Their common C_vol/k interval is
15–40 C. The construction sets are producer thermal references; unknown test
temperatures do not acquire a temperature trajectory.

The new prepared volumetric consumer evaluates transport and integrates/inverts
fixed-volume storage directly from those curves. A separate composition uses the
existing constant-mass free-expansion density with compatible Cp/k sources.
Both preserve original inputs and assumptions without new measured-property
claims. The five new focused test files contain 15 passing tests; 13 existing
thermal regressions also pass in the focused native build. This verifies the
actual changed modules, production material libraries and real pack compiler.
Full workspace Cargo validation remains blocked in the authoring environment by
the absent sibling frankenscipy/fsci-special manifest; no full-workspace pass is
claimed. Spatial heat flow, matched thermomechanical qualification, phase
transitions and complete material laws remain outside this bounded increment.

## 2026-10-28 panel, construction and cryogenic-metal increment

Added **12 profiles / 72 claims** in three directly committed material batches:
four FSRI wood panels (30 claims), four FSRI construction/insulation/composite
profiles (29), and four NIST metal reference profiles (13). The FSRI additions
retain 173 numerical claim values; the NIST approximations retain 1,403
temperature knots. Counts include source statistics and explicit local-model
interpretations, and do not establish complete material qualification.

New FSRI profiles cover MDF, OSB, plywood, particleboard, fiber-cement board,
whole gypsum wallboard, mineral wool and fiberglass/polyester FRP. They add
native volumetric heat capacity and condition-compatible conductivity over
explicit measured temperature groups. FRP requires no fabricated rho or Cp.
MDF retains its single capacity specimen; gypsum source inconsistencies,
mineral-wool repeated-run selection, per-property sample counts and stock/test
geometry distinctions stay explicit. Dry counterparts are not silently mixed
with unconditioned specimens.

New NIST profiles cover 3003-F and 5083-O aluminum, Fe-36Ni Invar and platinum.
They include supported k/Cp, finite expansion and selected Young-modulus curves.
NIST's original data limits govern admission: Invar Cp stops at 20 K.
Finite expansion remains distinct from CTE and preserves the fitted 293 K
residual. Source density, common-coupon qualification and statistical
confidence are not supplied.

The production follow-through is
`fs_material::thermal::transport::volumetric::timeline`:
`FixedVolumeThermalLaw` expresses the existing C_vol integral in an explicit
fixed reference mass basis; `FixedVolumeConductionLink` evaluates the original
source k(T) on the actual thermal cells. Both feed the existing
`fs_thermal` owner. No second storage update, timeline or nonlinear solver was
introduced.

Focused native verification passed **13 tests**: three per material batch and
four source-to-timeline tests. They use the actual material compiler and
production modules, including independent polynomial/reduction checks,
source/context/domain refusals, caloric inversion, nonlinear two-cell
conservation and actual foam/FRP heating. Formatting and scoped whitespace
checks passed. Full workspace Cargo was not run; the sibling
`frankenscipy/crates/fsci-special/Cargo.toml` remains unavailable. These
results are bounded model/compiler tests, not full workspace or experimental
qualification.

## 2026-10-28 plastics, flexible foams, composite expansion and sensible entropy

**12 new source profiles plus an expanded G-10 profile; 68 new claims.**
The increment contains 166 FSRI scalar/knot values and 1,420 NIST
curve knots. Profiles preserve source conditioning, construction,
direction, medium, specimen counts and missing conditions.

- Four FSRI plastics: PP, LDPE, PET and nylon (32 claims).
- Four FSRI foam profiles: unconditioned/dried rebond, PUF mattress pad
  and selected R1 chair PU foam (24 claims).
- Existing G-10 normal/warp expansion plus glass-fabric/polyester,
  chopped/continuous glass-mat epoxy and [0/90] beechwood/phenolic
  cross-laminate data (12 claims).

FSRI snapshot `a432697e4b7d40f642b5cc8f384506439ebb32df` supplies the original
instrument rows, density-normalization files, published reductions and
metadata. Native C_vol is not decomposed into missing density and Cp.
The chair profile deliberately excludes a much thinner capacity specimen;
mattress density/Cp remain unavailable. NIST finite expansion is not CTE,
and neither a missing direction nor an unsupported temperature is filled
by inference.

The functional addition is relative sensible thermal entropy from the
same prepared capacity path. It integrates `C_vol(T)/T` analytically per
affine segment, using positive weights, a short-interval series and
compensated accumulation without allocations or source queries.
`FixedVolumeThermalLaw::with_sensible_entropy` explicitly enables the
existing `fs_thermal` entropy account. Default laws retain their prior
behavior. The original owner still controls state, energy acceptance,
reservoir input, conductive production and numerical defect; applied watts
remain unclassified unless their owner supplies heat/work semantics.

Focused native verification passed **17 tests: 12 new and 5 regressions**.
The three data suites each passed three tests, the existing G-10 check
passed, and all seven material/timeline tests passed. Tests use the actual
material compiler, production modules, independent primary equations and
reductions, source/context refusals, expansion and thermal consumers,
analytic entropy oracles, an implicit two-cell balance, and actual sourced
PP/mattress heating. The entropy harness compiled the exact production
modules and integration test source together. The ordinary energy results
were unchanged when entropy accounting was enabled.

Full workspace Cargo remains blocked by the unavailable sibling
`frankenscipy/crates/fsci-special/Cargo.toml`. These results establish the
bounded compiler/model behaviors above, not full workspace, experimental
qualification, nonlinear foam mechanics or complete orthotropic closure.

## 2026-10-29 engineering alloys, lumber, acrylic and dried-panel increment

Added **13 source profiles / 80 property claims / 1,598 numerical values**:
6063-T5 aluminum, Ti-6Al-4V, Inconel 718 and Fe-9Ni steel (12 claims);
black PMMA, wood stud, pallet wood and basswood panel (32); and separately
conditioned MDF, OSB, plywood and particleboard (28), plus unconditioned
cellulose insulation (8). Exact source manifests,
ranges and distinctions are in the
[seed catalog](../data/matdb/seed-v1/README.md#engineering-alloys-acrylic-solid-wood-and-dried-panels-2026-10-29).
Counts include statistics and explicit model interpretations, rather than
independent measurements or fully qualified material laws.

The alloy profiles preserve NIST equations, data/equation intersections,
finite-expansion convention, plateau branches, fitted residuals and unresolved
source labels. The FSRI profiles preserve native volumetric capacity separately
from published Cp and reference-density reductions. Unknown species, grade,
moisture, grain axes, specimen correspondence and density-header conflicts stay
explicit. Dried MDF lacks a dried capacity experiment and supports conduction
without claiming transient caloric completeness.

Cellulose insulation adds a native temperature path with the source population's
substantial specimen variability retained as descriptive scatter. Capacity and
conductivity test thicknesses differ, and coupon continuity, packing and applied
pressure remain unknown. Published specific heat uses population-mean density;
the profile does not infer an installation-density or compression response.

`FixedVolumeLayerConduction` connects these prepared volumetric laws to the
existing temperature-integrated two-layer conduction solver. It retains the
original source paths and actual thermal-cell binding, resolves contact
temperatures and endpoint derivatives, and supplies the original implicit
energy/entropy owner. Preparation copies the two bounded conductivity charts;
successful evaluation performs no allocation, database query or content hash.
This is the declared quasi-steady one-dimensional layer closure, with the
original fixed-volume storage model and explicit source-domain restrictions.

Focused native verification passes **22 tests: 15 new and 7 regressions**.
The four data suites each pass three tests, and all ten volumetric-timeline
tests pass. They exercise the real pack compiler and production modules,
independent source reductions and equations, original-context refusals,
different materials across a contact, analytic flux/derivative oracles and
actual sourced implicit conservation and sensible entropy. Full workspace
Cargo validation is unavailable in this authoring environment: the required
seven sibling checkouts fail the repository's constellation preflight. No
full-workspace or experimental qualification is claimed.

## 2026-10-29 elemental geometry and manufactured-product increment

Added **8 profiles / 41 property claims / 2,920 numerical values / 53 source
observations**: molybdenum, beryllium, sapphire and silicon (9 claims), plus
dried acrylic/mineral countertop, composite decking, and separate unconditioned
and dried vinyl-plank populations (32). Exact sources and ranges are linked in
the [seed catalog](../data/matdb/seed-v1/README.md#elemental-expansion-and-manufactured-product-thermal-response-2026-10-29).

The NIST profiles preserve finite-expansion reference lengths, directional
beryllium curves, signed silicon coefficients, original validity intervals and
unknown coefficient conventions. The FSRI profiles retain population reductions,
conditioning, descriptive scatter, actual normalization densities and unknown
construction/packing/coupon details. Equal rounded vinyl conductivities do not
erase the measured difference in heat storage.

The functional addition is `PreparedFreeExpansion`: supported length and volume
change no longer requires a density source. It uses original finite strain lines
and an explicit reference and geometric basis. Optional density composition
reuses that geometry and its source evidence; the existing density constructor,
identity and expanding thermal consumer remain compatible. Evaluation performs
one binary search with no allocation, database query or hashing.

Focused native verification passes **17 tests: 10 new and 7 regressions**,
covering both new data batches, independent anisotropic geometry, source/domain
refusals, real NIST geometry without authored density, optional density
composition, thermal storage and shared layer conduction. Full workspace Cargo
validation remains unavailable because the required sibling checkouts are
missing; this is bounded compiler/model verification, not experimental
qualification or completion of the broad material-reality program.

## 2026-10-29 foam and conditioned-building storage increment

Added **13 source profiles / 50 property claims / 596 numerical values / 76
source observations**. Six NIST polyurethane/polystyrene populations add
conductivity curves (12 claims); three further NIST populations add specific
heat (6); dried fiber-cement, gypsum, wood-stud and basswood populations add
native storage and thermal transport data (32). Individual sources, supported
intervals and material qualifications are linked in the
[seed catalog](../data/matdb/seed-v1/README.md#foam-and-conditioned-building-storage-assemblies-2026-10-29).

Foam density and gas labels remain source-population identities, with unknown
measurement temperature and composition retained. The polystyrene 9.93 column's
inconsistent imperial label is query-visible. The FSRI source pin, oven
conditioning, independent native capacity, descriptive scatter and exact
normalization procedure are retained. Dried wood-stud density filenames/internal
headers conflict, and that ambiguity is required when querying derived Cp.

`PreparedHeatStorage` now makes capacity-only data usable for sensible heating
and combines multiple fixed-mass or fixed-reference-volume constituents at an
explicit shared temperature. Source evidence and support remain component-wise;
only their additive total capacity is prepared. The common caloric kernel
integrates energy, inverts temperature and computes optional sensible entropy.
`HeatStorageThermalLaw` binds the result to the existing conservative timeline.
Conductivity, density, mixture entropy, latent heat, phase behavior and moisture
evolution are not inferred from those capacities.

All **26 focused native tests pass (13 new, 13 regressions)**. They include the
actual pack compiler, original source equations/reductions, support refusals,
layer conduction, conditioned-material substitution, capacity-only heating and
the unchanged volumetric timeline. Workspace Cargo validation remains blocked
by the seven missing required sibling repositories; the broad material-reality
program remains open beyond these bounded capabilities.

## 2026-10-29 cryogenic alloy, composite and multilayer conduction increment

Added **11 profiles / 31 property claims / 4,059 numerical values / 47 source
observations**. Six NIST alloys add 24 claims: 304L and 310 stainless,
titanium 15-3-3-3, grade-unspecified beryllium copper, Fe2.25Ni and Fe5Ni.
Separate Kevlar 49 fiber/composite references, two balsa density columns and
Apiezon N add seven claims. Exact profiles and supported responses are in the
[seed catalog](../data/matdb/seed-v1/README.md#cryogenic-alloys-kevlar-balsa-and-multilayer-conduction-2026-10-29).

Source data/equation intersections, finite-expansion denominators, excluded
plateau joins and 310's explicitly selected specific-heat branches remain
intact. Unknown processing, direction, caloric constraint and specimen matching
are retained. Repeated nickel-steel coefficients are not independent
replication. Kevlar fiber/composite identity and unknown resin/cure details
remain separate; balsa grain direction is unspecified and nominal densities
are source-column metadata. No missing density, modulus, alloy equivalence or
Cp-to-Cv conversion is supplied. Numerical sampling checks are not measurement
uncertainties or certified continuous error bounds.

`PreparedLayerStackConduction` extends sourced conduction to **1–64 ordered
planar layers**, each with its own bounded temperature-dependent conductivity
and thickness, a shared area, and explicit contact resistances. Preparation
retains each original source line and context without a common resampling grid
or invented effective conductivity. The solver resolves interface temperatures,
heat flow and endpoint derivatives. This quasi-steady path uses the existing
thermal integration owner with separately declared endpoint heat storage.

All **10 focused native tests pass: three alloy, three composite and four
stack tests**. Beyond compiler/receipt/source checks and refusal cases, they
exercise actual material substitutions, sensible heating and finite expansion,
nonlinear multilayer transport, and FSRI gypsum/mineral-wool/plywood coupled
to the original implicit energy and sensible-entropy accounting. Full workspace
Cargo validation remains unavailable because seven required sibling repositories
are missing; these are bounded production-module results.

## 2026-10-29 adhesive, resin and distributed thermal-body increment

Added **12 profiles / 74 property claims / 1,152 numerical values / 79 source
observations**. Four Rostem cryogenic epoxy populations and two producer
adhesive references contribute 28 claims; HIPS, dried memory foam, and separate
dry/unconditioned Homasote and engineered-flooring populations contribute 46.
Exact source manifests and conditions are linked in the
[seed catalog](../data/matdb/seed-v1/README.md#adhesive-resin-and-conditioned-product-transient-thermal-response-2026-10-29).

The Stycast 2850FT/23LV, Stycast 1266, EPO-TEK 377 and 377H caloric fits are
bounded to 2–20 K. Their table omits output units; J/(kg K) is the explicit
interpretation required to reproduce the paper's plotted ordinate, with the
missing label retained as query context. Cure schedules and Cp-versus-Cv
constraint remain unknown, and nominal source density does not become a
density law. Sampling checks do not certify continuous error or source
uncertainty. EA 9394 retains nominal conductivity with unspecified temperature
and cure, 298.15 K bulk values, discrete CTE points at 313.15/373.15 K, and
separately qualified lap-joint points from 218.15 to 477.15 K. Araldite's
296.15 K conductivity uses a 20-minute 373.15 K cure; its flexural values use
16 hours at 313.15 K. The producer's ambiguous ratio unit remains unresolved;
these states and discrete points cannot be silently joined or interpolated.

FSRI capacity spans 283.15–313.15 K, conductivity 288.15–318.15 K, and their
joint transport path 288.15–313.15 K. Native capacity, normalization density,
derived specific heat and descriptive scatter remain distinct. Dried memory
foam has one capacity run, undefined capacity scatter, and a conflicting
conductivity specimen label. HIPS source aliases and flooring's 3.2 mm stock
label versus roughly 8.8–9.8 mm instrument thicknesses remain visible.
Conditioning, local-conductivity interpretation, unknown layer/axis details and
unverified coupon correspondence stay required; no moisture trajectory or
stock-to-installed geometry mapping is inferred.

`PreparedLayeredThermalBody`, in
`thermal::transport::stack::transient`, prepares **1–64 layers and up to 512
cells** with independent cell temperatures and storage. It prepares source
capacity once per layer, reuses it across uniform subdivisions, and accepts
explicit whole-layer mass or geometric reference volume. Original borrowed
thermal laws supply half-cell conduction, explicit interlayer resistance and
per-cell storage to the existing `BackwardEulerStep` owner. Energy and sensible
entropy retain that owner's accounting. This is a distributed transient
finite-volume body; the preceding steady conduction stack retains its original
role, and no second time integrator is introduced.

All **10 focused native tests pass (3 adhesive/resin + 3 FSRI + 4 core)**.
Independent cosine-mode checks separate 2/4/8/16-cell spatial refinement from
1/2/4/8-step backward-Euler refinement. Manufactured nonlinear contacts and
derivatives, a real six-cell FSRI wall with material substitution, source
reductions, heating, refusal and cancellation cases also pass. Full workspace
Cargo validation remains blocked by seven required sibling repositories;
these are bounded compiler and production-model results.

## 2026-10-29 mineral, wood-model and sparse thermal-tangent increment

Added **8 source/model profiles / 8 property claims / 1,298 numerical response
values / 29 provenance observations**. Five NIST mineral Cp references contribute
643 values and 20 observations; three USDA wood thermal models contribute 655
values and 9 observations. Exact manifests and supported responses are in the
[seed catalog](../data/matdb/seed-v1/README.md#mineral-caloric-references-wood-models-and-sparse-thermal-tangents-2026-10-29).

The admitted mineral ranges are alpha quartz 298–847 K, alpha alumina
298–2327 K, solid MgO 298–3105 K, rutile 298–2000 K and hematite 298–950 K.
Published molecular weights convert the selected NIST molar Shomate Cp fits to
mass-based capacity. First-branch endpoints, phase identity and the one-bar
standard-state reference remain explicit; the reference pressure is not a
measured specimen pressure. Other polymorphs, later branches, liquid states,
latent heat, missing density/conductivity and specimen qualification are not
inferred. The references reach production fixed-mass heating, sensible entropy
and temperature inversion without those additional properties.

USDA dry and moist Cp models span 280–420 K. Moisture is the water-to-oven-dry
wood mass ratio; the stored 0–0.20 interval corresponds to 0–20% dry-basis
moisture and still requires below-fiber-saturation and fixed-moisture conditions.
Dry Cp uses dry mass; moist Cp uses total retained wood-plus-water mass. These
are reusable empirical models, with sampled equation evaluations rather than
independent measured species observations. Cross-grain k is restricted to
nominal 297.15 K, specific gravity 0.31–0.78 and moisture ratio 0–0.24; its
specific gravity uses oven-dry mass and current-moisture volume. No drying,
sorption-transfer, density, isotropy or finite-temperature conductivity law is
supplied. Finite triangulation checks below 0.06 percent remain numerical
comparisons, separate from continuous certification and empirical uncertainty.

`LayeredThermalStep` supplies the exact sparse Jacobian of the existing layered
body's energy residual, including the original capacity and conductivity/contact
derivatives. Three diagonals support O(cells) forward, transpose and Jacobi
inverse-diagonal actions after flux evaluation, without allocation in those
actions. Bound source context, original residuals, energy/entropy acceptance,
and cancellation semantics remain with the existing thermal owners. No separate
time integrator or production nonlinear solver is introduced.

All **10 focused native tests pass (3 mineral + 3 wood + 4 core)**, covering
source equations, physical storage, domain/basis refusals, nonlinear tangents,
transpose actions and cancellation. The test-local Newton iteration uses the
existing prepared LU and reaches original acceptance for a six-cell FSRI wall
at a 3,000-second step; this demonstrates algebraic convergence at that step,
not temporal accuracy. Full workspace Cargo validation remains blocked by
seven required sibling repositories.
