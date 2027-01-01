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
| [crates/fs-matdb/src/compiler/mod.rs](../crates/fs-matdb/src/compiler/mod.rs) | Shared offline compiler for `frankensim material` and `xtask matdb-pack`. It validates source profiles, normalizes units and creates deterministic packs. |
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

### Heat through five metals

[Five cubes](../examples/assemblies/metal_heat.fsim) have 10 mm sides,
insulated edges and end faces fixed at 300.5 and 299.5 K. The stationary
calculation averages each conductivity curve between the two faces. The
independent check is `A / L` times the integral of `k(T)`, which stays
within 0.01% of `k A ΔT / L` at 300 K. Doubling the first box dimension in just the
titanium part changes its heat rate to 0.0365 W.

| Source condition | k at 300 K, W/(m·K) | Heat rate, W |
| --- | ---: | ---: |
| [Wrought Ti-6Al-4V, temper unspecified on the thermal plot](../data/matdb/seed-v1/titanium-ti6al4v-mil-hdbk-5j/) | 7.30 | 0.073 |
| [AZ31B, O and H24 conductivity curve](../data/matdb/seed-v1/magnesium-az31b-mil-hdbk-5j/) | 76 | 0.76 |
| [Tungsten](../data/matdb/seed-v1/tungsten-pure-ho-1972/) | 174 | 1.74 |
| [Silver](../data/matdb/seed-v1/silver-pure-ho-1972/) | 429 | 4.29 |
| [Gold](../data/matdb/seed-v1/gold-pure-ho-1972/) | 317 | 3.17 |

The alloys use MIL-HDBK-5J. Ho et al. give recommended values for the
three well-annealed high-purity metals. The comparison neglects contact
resistance and measures neither surface appearance nor oxidation.
Each file in `examples/assemblies/packs` for this example is built with
`xtask matdb-pack --manifest data/matdb/seed-v1/ID/manifest.tsv --material-state ID solid ID 0 --out ID.fsmcdpk`
using the corresponding source directory name in place of `ID`.

Two separate tests use temperature-dependent conduction through 20 mm.
`scripts/e2e/material_sources.sh --store aerospace --run` checks the first
three rows between 300 and 600 K, including the decrease of tungsten
conductivity. `--store precious --run` compares gold and silver between
300 and 900 K. Both compare flux to the integral of the conductivity
over temperature divided by thickness. The source-specific plate,
vacuum-contact and incandescent-filament tests keep their own material
states. A conductivity curve alone cannot supply transient storage,
high-temperature strength, creep or contact data.

### Bending and heating of fully dense tungsten

[This cantilever](../examples/assemblies/tungsten_beam.fsim) uses
[NASA SNP-HDBK-0008, revision 3.1](https://ntrs.nasa.gov/citations/20240004217),
section 3.2.1. The [card](../data/matdb/seed-v1/tungsten-fully-dense-nasa-snp-2024/)
uses full theoretical density (p. 139) and the summary rows on p. 156.
The [request](../examples/material-discovery/tungsten-fully-dense-nasa-snp-2024.json)
admits the two selected rows only. Estimates for isotropic, nonporous W
do not establish a particular manufacturing history or purity assay.

| Temperature | kg/m³ | E, GPa | ν | Cp, J/(kg·K) | k, W/(m·K) | Local α, µm/(m·K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 K | 19248 | 399.54 | 0.250 | 133 | 175.33 | 4.746 |
| 500 K | 19193 | 394.66 | 0.259 | 139 | 150.96 | 4.726 |

The mean expansion coefficients on p. 156 are 4.58 and 4.75 µm/(m·K).
The small oscillations need the local slope. For `x = T / (1000 K)`,
the p. 143 fit above 294 K gives fractional elongation
`e = (−0.1400 + 0.4869x − 0.03056x² + 0.02234x³) / 100`.
The last column is `(de/dT)/(1 + e)`. The fit supplies no uncertainty
interval. Each run holds the properties fixed at the starting temperature.

The 100 × 10 × 1 mm beam starts at a tip speed of 1 m/s. Its first bending
mode has one quarter of the beam mass. At 0.1 s the 300 K and 500 K
solutions have converted about 2.17% and 3.56% of the initial modal energy
to heat. The corresponding rises are 20.39 and 32.05 µK. The positive-going
zero crossings give 73.53 and 73.20 Hz, within 0.2% of the undamped
Euler–Bernoulli estimates. No external heating, oxidation, creep, plastic
deformation or strength limit is modeled.

Other conditions stay separate. The 294 K plate comparison uses elastic
properties of annealed Ti-6Al-4V sheet and AZ31B O/H24 stock. The
MIL-HDBK-5J expansion curves are averages from 70 °F with no temper given.
The Atkins contact experiment specifies an AZ31B finish and vacuum.
The NASA TN D-6794 modulus measurements apply to swaged tungsten rods.
The NBS polished tungsten experiment in vacuum supplies a high-temperature
electrical and radiation balance. None extends the dense beam card.

### Visible optical constants of fresh gold and silver films

Use the [gold](../examples/material-discovery/gold-template-stripped-mcpeak-2015.json)
or [silver](../examples/material-discovery/silver-template-stripped-mcpeak-2015.json)
request to read nine pairs of refractive index `n` and extinction
coefficient `k`. The samples run from 380 to 780 nm in 50 nm steps.
Each pair comes directly from the CC0 tables for
[Au](https://refractiveindex.info/database/data/main/Au/nk/McPeak.yml)
and [Ag](https://refractiveindex.info/database/data/main/Ag/nk/McPeak.yml).

[McPeak et al.](https://doi.org/10.1021/ph5004237) evaporated 300 nm
films onto the native oxide of silicon at a base pressure of 3 × 10⁻⁸ Torr.
They measured the freshly stripped side under nitrogen. The evaporation
rates were 1 nm/s for gold and 5 nm/s for silver. RMS heights of 0.30
and 0.37 nm describe these surfaces. Neither height gives a GGX slope.
The tables give no uncertainty, aging law or tarnish correction.

As a check at 530 nm, the smooth opaque interface in air has predicted
normal reflectance `((n − 1)² + k²) / ((n + 1)² + k²)` of 0.76112 for
gold and 0.98689 for silver. This estimate ignores the backing and
scattering. The bulk conductivity data above describe separate samples.

For a CLI built with `--features material-optics`, use a new pack path
and the same state as the lookup. Replace `gold` with `silver` in the
source and request together to switch surfaces.

```sh
id=gold-template-stripped-mcpeak-2015
frankensim material compile "data/matdb/seed-v1/$id" "$id.fsmatpk"
frankensim --json material reflectance "examples/material-discovery/$id.json" "$id.fsmatpk"
```

### Structural steel strengths

Use **Materials** in Observatory to compare these requests. The plate
and tube specifications give minima. The coupon studies report means.

| Request | Condition | Yield / tensile strength, MPa |
| --- | --- | ---: |
| [SSAB A572 Grade 50](../examples/material-discovery/steel-a572-grade50-millplate-ssab-reference.json) | 12.7 mm × 2 m mill plate, transverse | 344.74 / 448.16 |
| [A500 Grade C](../examples/material-discovery/steel-a500-grade-c-hss-sti-2021.json) | Cold-formed HSS, 2021 revision | 344.74 / 427.47 |
| [Murray A572 Grade 50](../examples/material-discovery/steel-a572-grade50-rate-murray2020.json) | Upper yield at 0.00002 s⁻¹, eight tests | 424.03 / 564.68 |
| [Zhao and Ghannoum, M1](../examples/material-discovery/rebar-a615-grade60-zhao2016-m1.json) | Straight A615 Grade 60 bar #8 | 439.20 / 698.44 |
| [Zhao and Ghannoum, M4](../examples/material-discovery/rebar-a615-grade60-zhao2016-m4.json) | Straight A615 Grade 60 bar #5 | 552.96 / 709.47 |

Murray's five target rates are 0.00002, 0.002, 0.05, 0.2 and 2 s⁻¹.
The rebar sources contain #5, #8 and #11. Change the bar number to
compare manufacturers at the same size. `--store steels --run` checks
discrete tensile reinforcement and a uniaxial J2 cycle. Its 200 GPa
elastic modulus, Poisson ratio of 0.30 and hardening rule are model
choices. The strength records supply no measured elastic or thermal
profile for those products.

### Tension in two sizes of Grade 60 rebar

[Jenkins and Frosch, section 3.3.2, Table 3.6](https://engineering.purdue.edu/~frosch/SlenderColumns/Slender%20Column%20Report.pdf#page=41)
tested three coupons of each size from a common Gerdau heat in Muncie.
The [Grade 60 query](../examples/material-discovery/rebar-a615-grade60-gerdau-jenkins-2015.json)
selects #5. Change `source-us-bar-number` to `3` for the other measured
size. The slope fit uses 6–60 ksi in tension. Offset proof stress uses
0.2% strain offset. Neither the test rate nor the temperature is specified.
The four measurements are attributed numerical facts. The report has no
licence recorded here.

[A615 tension](../examples/assemblies/a615_tension.fsim) compares two
500 mm ideal axial springs pulling identical 97.57 kg reference sliders
started at 0.24 m/s. The box sections match the [nominal bar areas](https://dot.ca.gov/-/media/dot-media/programs/engineering/documents/structureconstruction/bcrp-vol2/bcm-52-1-att03-a11y.pdf#page=2).
With `ω = sqrt(E A / (L m))`, the first peak extension is `v₀ / ω`.
The prediction is 0.450 mm for #3 and 0.268 mm for #5. Both stay in
tension for the 3 ms example. The model extends the fitted slope to zero
and omits yielding, rib geometry, bar inertia, bond and concrete. The
measurements stay separate from the two Zhao manufacturer groups.

### Stiffness and strength of two structural steels

[Lee and Choi, Table 5](https://doi.org/10.3390/app112411833) report
steady tensile tests on laser-cut 6 mm A572 Grade 50 plate. The
[coupon query](../examples/material-discovery/steel-a572-grade50-lee-choi-2021.json)
returns Young's modulus, 0.2% offset proof stress, stresses at 1% and 2%
total strain and peak stress. The ten tabulated temperatures cover 25 °C
and 100 to 900 °C in 100 °C steps. Between these points the lookup refuses.
The increase from 184 GPa at 100 °C to 225 GPa at 200 °C is in the data.
The reported proof stress at 25 °C is 369 MPa. Keep it separate from the
SSAB specification and Murray's rate groups.

[A572 stiffness](../examples/assemblies/a572_stiffness.fsim) uses the
measured moduli for two axial springs. Each is a 50 × 20 × 6 mm gauge
section coupled to a separate 97.57 kg A36 reference mass. For the stated
geometry, `f = sqrt(E A / (L m)) / (2 π)` gives 358.84 Hz at 25 °C and
225.57 Hz at 600 °C. This checks an ideal elastic oscillator. Both
temperatures and all dimensions stay fixed. The model omits specimen
inertia, residual stress, thermal transport, loading-rate effects and
yielding. These frequencies are predictions for the example fixture.

[Sarmanho et al., section 3.1 and Table 2](https://doi.org/10.1590/0370-44672025790031)
report [A500 Grade C rectangular tube coupons](../examples/material-discovery/steel-a500-grade-c-rhs-sarmanho-2026.json)
cut from cold-formed sections with 150 mm height and 6.4 mm wall thickness.

| Face width | Coupons | Mean yield | Mean tensile strength |
| --- | ---: | ---: | ---: |
| 200 mm | 7 | 468.0 MPa | 620.7 MPa |
| 250 mm | 5 | 444.8 MPa | 596.5 MPa |

The authors assumed 200 GPa for the elastic modulus. The profile requires
`elastic-modulus-assumed = 1`. Widths, thicknesses and process states are
discrete. Neither test program resolves forming stresses, heat capacity or
conductivity. Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The packs preserve the two study identities and convert dimensions to SI.

### Bending two A500 Grade C round tubes

[Yang and Tousignant, Table 2](https://doi.org/10.1016/j.jcsr.2022.107405)
give the measured dimensions and tensile properties for specimen T324-127-1F.
The [round tube request](../examples/material-discovery/steel-a500-grade-c-chs-yang-tousignant-2022.json)
selects a pair of dimensions. Each result represents three curved coupons,
cut at 90°, 180° and 270° around the section from the weld seam.

| Tube | Outside diameter | Wall | Mean axial modulus | Mean 0.2% proof stress |
| --- | ---: | ---: | ---: | ---: |
| Branch | 127.6 mm | 8.9 mm | 196 GPa | 382 MPa |
| Chord | 325.0 mm | 9.3 mm | 170 GPa | 417 MPa |

The [bending example](../examples/assemblies/a500_tubes.fsim) models each
tube as a separate 6 m cantilever with a 250 N step load. The mass estimate
uses 7,850 kg/m³ from [Atlas Tube, Table 2](https://www.atlastube.com/wp-content/uploads/2025/07/Hollow-Structural-Sections-HSS-Kansas-City-MO-EAF-Steel-Supply-EPD-113.1.pdf#page=6).
That reference density belongs to a different product. The selection
requires `source-specimens-matched = 0`. Swapping wall thicknesses or
specifying a known tensile test temperature or rate yields no data.

Each frame has one elastic element. With `I = π (D⁴ − (D − 2t)⁴) / 64`,
the equilibrium tip displacement `P L³ / (3 E I)` is 15.624 mm for the
branch and 0.921 mm for the chord. The undamped step response reaches
twice the equilibrium displacement. The model omits joint behavior, local
buckling, forming stresses and yielding. The proof stresses describe the
coupons and do not define allowable loads.

### Electrical steel and magnet conditions

The [NASA M19 request](../examples/material-discovery/nasa-tn-d-8184-m19-material-deck.json)
selects one of 14 printed points. 826.771653543307 A/m gives 1.39500279 T.
Asking for 500 A/m falls between points. The separate finite-element
adapter uses a piecewise linear inverse for the field solve. Neither the
0.3556 mm loss reference in the NASA report, the 0.635 mm Tempel rating
nor the 0.50 mm Cogent loss fit identifies the unknown gauge of that curve.

The [coil discharge](../examples/system/m19_discharge.json) uses the same
[fourteen points](../data/matdb/seed-v1/nasa-tn-d-8184-m19-material-deck/properties.tsv)
in an ideal closed core. For 100 turns, 100 mm² area and 200 mm magnetic
path, each pair becomes flux linkage `λ = 0.01 B` in Wb and current
`i = 0.002 H` in A. The geometry is illustrative. The nonlinear inductor
uses straight segments through the origin and odd symmetry. These
extensions define a reversible model. They do not add measurements to the
source or reproduce the original program's semilog interpolation.

Start at 16 mWb, then at 8 mWb. The initial current changes from 6.50 A to
0.213 A. Energy released between two flux linkages equals the area under
`i(λ)`. The resistor delivers this energy as heat to the case. Over each
straight segment the time to fall from current `i₁` to `i₂` is
`ln(|i₁/i₂|) / (R di/dλ)`. The [native test](../apps/observatory/tests/system-runner.test.mjs)
checks both integrals. The model excludes hysteresis, core heating, leakage,
air gaps and winding resistance. Only the external resistor produces heat.

The [50PN-470 request](../examples/material-discovery/steel-50pn470-kang-ahn-2026.json)
uses a different steel. [Kang and Ahn](https://doi.org/10.5281/zenodo.24519237)
measured sample 0 at zero prior plastic strain on a SY-8219 single-sheet
tester ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The [card](../data/matdb/seed-v1/steel-50pn470-kang-ahn-2026/manifest.tsv)
converts runs 1–20 to SI. Setpoints of 0.3, 0.6, 0.9 and 1.2 T each have
readings at 60, 100, 200, 300 and 400 Hz. Use the measured amplitude to
see how closely the drive reached the requested value. Temperature,
rolling direction, coating, anneal and actual gauge remain unknown.

For each run, summing `(Hᵢ + Hᵢ₊₁) ΔB / 2` over the 8,192 recorded pairs
and multiplying by frequency agrees with the reported W/m³ within 0.004%.
The card excludes the 1.5 T series because the first two integrals there
differ by over 10%. At 0.6 T the card keeps every 32nd signed pair plus
the final pair from both the 60 and 400 Hz cycles. The index is the
original sample number. A field can occur on both legs of a cycle.

The effective 60 Hz fit uses only the first 256 retained B readings and
their field history at 0.6 T. With `L = max |H|`, three play branches have
pinning fields `c = L/4, L/2, 3L/4` and saturation `χ(L − c)`. Least squares
determines the background permeability and three slopes χ. The fitted
cycle gives about 9,895 W/m³ against 9,926 measured. At the 0.3 T field
it underestimates the loss by about a third. The card refuses that use
and other rates. This fit cannot separate static and dynamic losses.

To replay the measured field and inspect both traces, run

```sh
frankensim material compile data/matdb/seed-v1/steel-50pn470-kang-ahn-2026 steel.fsmatpk
frankensim --json material cycle examples/material-discovery/steel-50pn470-kang-ahn-2026.json steel.fsmatpk
```

The measured B trace is used for comparison after fitting. It does
not drive the replay. The RMS discrepancy is about 17.45 mT over the
256 distinct samples. Each row keeps the original sample index to
distinguish the descending and ascending legs at a common field.

The [calorimeter](../examples/system/steel_loss_calorimeter.json) instead
uses total measured sample power at 0.6 T, 0.9876 mW at 60 Hz or 14.603 mW
at 400 Hz. Power per mass and power per volume stay separate. The fixture
capacity and bath conductance are illustrative. No sheet temperature or
thermal dependence follows from this calculation.

[Jinshan N42](../examples/material-discovery/jinshan-n42-pristine-temperature.json)
gives 1.275 T at 25 °C and 1.118 T at 120 °C for the pristine specimen.
The [field curves](../examples/material-discovery/jinshan-n42-pristine-temperature-curves.json)
use [Chang et al., Fig. 10a](https://www.sciencedirect.com/science/article/pii/S2238785424030382#fig10).
Keep the pristine sample separate from the annealed and diffused specimens.
The plotted 4πM gives polarization J. With [Gaussian units converted to SI](https://www.nist.gov/system/files/documents/pml/electromagnetics/magnetics/magnetic_units.pdf),
B = J + μ₀H. At −350 kA/m and 80 °C, J ≈ 1.167 T and B ≈ 0.727 T.
The 22, 16 and 11 pairs at 25, 80 and 120 °C omit the steep knees and
carry graph-reading limits of about 20 mT. The largest sampled −BH at
25 and 120 °C gives 317 and 233 kJ/m³, close to the 319 and 233 kJ/m³
in Table 1. These comparisons use discrete points, without interpolation,
an inferred maximum or a return path.

The [Y30 field request](../examples/material-discovery/ferrite-y30-kim-baek-2026-bh.json)
uses the model inputs in [Kim and Baek, Fig. 13](https://doi.org/10.3390/app16021094).
At −100 kA/m the digitized B values are approximately 0.259 T at 20 °C
and 0.300 T at −40 °C. Near the knees the order reverses. At −160 kA/m
the readings are about 0.167 T and 0.092 T respectively. Vertical stroke
half-widths reach 15 mT. Only the 28 warm and 23 cold points are available.
The pack skips the overlap at −155 kA/m, both axes and all interpolation.
It carries no measured recoil or loss path.

The separate [Y30 motor request](../examples/material-discovery/kim-baek-2026-y30-afcp-demagnetization.json)
is a result of a 750 W motor simulation at five times rated current.
The maximum demagnetized fraction changes from 0.01654 at 20 °C to
0.22396 at −40 °C. These fractions describe that simulated motor only.
`--store magnets --run` checks that the records stay separate. Neither
these points nor the Y30 catalog midpoint establishes a measured recoil
slope, irreversible knee or loss curve for an arbitrary magnet.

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

### Electrical heating through silicon and alumina

Run `frankensim system examples/system/silicon_alumina.json` or open
**Resistor on silicon and alumina** in Observatory's system gallery.
With 4 A through 5 Ω the load dissipates 80 W. Its 1 J/K fixture heats
from 320 K to 513.18 K in 30 s. Of 2,400 J supplied, 193.18 J remains in
the fixture. Set `load.a` to 2 A and it ends at 360.08 K. At 4 A, setting
the contact resistance to zero lowers the final temperature to 504.79 K.

The [scene](../examples/system/silicon_alumina.json) carries the original
conductivity knots between 300 and 700 K from the [high-purity silicon
reference](../data/matdb/seed-v1/silicon-high-purity-thermal-reference/properties.tsv)
and the [dense sintered alumina fit](../data/matdb/seed-v1/alumina-sintered-995-nist-munro-1997/properties.tsv).
The usable ranges in the scene are 300–700 K and 303.15–673.15 K respectively.
Heat crosses 2 mm of silicon and 5 mm of at least 99.5% alumina on 1 cm²
to a 320 K sink. At steady state the assumed 10⁻⁵ m² K/W contact drops 8 K
at 80 W. Integrating the two linear splines gives a hot face of 513.189 K.
Only the fixture stores energy. Its capacity, the contact and the load
are design inputs. The circuit represents a resistor, with no inferred
carrier transport or dopant concentration.

The [store tests](../crates/fs-matdb-store/tests/alumina_silicon_a04.rs)
also solve a distributed wall. They refuse transient storage in the gap
between Munro's 20 °C and 500 °C heat capacities. The separate JANAF
caloric reference describes alpha alumina. For a (001) silicon wafer the
25 °C cubic tensor gives 130.19 GPa along [100] and 169.16 GPa along
[110]. The stiffness, expansion and heat data are separate references.

Run the store checks with a built `target/debug/xtask` and the matching
`fs-matdb-store` test executable from this checkout. For example, set
`MATDB_PACK_TEST_BIN` to the absolute path of the `alumina_silicon_a04`
test binary, then run `scripts/e2e/material_sources.sh --store electronics --run`.
Use `--list` in place of `--run` to see the two exact tests.

### Silicon beams cut in two directions

In **Run assembly**, choose **Silicon cantilevers · two crystal directions**
and run the native solver. Both [beams](../examples/assemblies/silicon_cantilevers.fsim)
start unloaded. Each is 1 mm long, 50 µm wide and 14.6 µm thick. A 5 µN
tip load bends them out of the (100) plane at 25 °C. The [010] tip reaches
2.047 µm over 128 µs. The stiffer [011] tip reaches 1.542 µm.

The [P4.1 card](../data/matdb/seed-v1/silicon-p41-jaakkola-2014/properties.tsv)
uses the phosphorus-doped wafer in [Jaakkola et al., Tables I and III and
Eq. 8](https://doi.org/10.1109/TUFFC.2014.3007). Its carrier selector
4.1 × 10¹⁹ cm⁻³ identifies the reported resistivity range, which implies
3.98–4.22 × 10¹⁹ cm⁻³. The card expands the three cubic coefficients into
the engineering stiffness matrix. Inverting the matrix and rotating the
free transverse compliance gives axial moduli of 125.55 and 166.70 GPa
at 25 °C. The two modulus curves interpolate between eight knots from
−40 to 85 °C. The beam uses a separate [silicon density reference](https://ntrs.nasa.gov/citations/19860021558)
of 2,329 kg/m³ at 25 °C only. No same-wafer density, thermal transport
or electrical law follows from this fit.

This is a one-element, undamped Euler–Bernoulli model with lumped tip
mass `m = ρAL/2`. Eliminating tip rotation gives `k = 3EI/L³`. For the
average-acceleration step the independent displacement is
`F/k × (1 − cos(2n atan(Δt √(k/m)/2)))` at step `n`. Over 129 samples
at 1 µs spacing the largest discrepancies were 0.761 nm and 10.52 kPa
in absolute displacement and root stress, respectively. At 0.5 µs the
largest displacement difference was 0.201 nm. These are numerical
checks on the discrete beams. The source measurements were on resonators.

### Four-layer wall

In **Run system scene**, select **Four-layer wall**. The two 10 m²
[walls](../examples/system/building_wall.json) separate air at 308.15 K
from air at 290.15 K. The first two layers use the local linear conductivity
charts from the FSRI [unconditioned](../data/matdb/seed-v1/fsri-gypsum-wallboard-unconditioned-2021/properties.tsv)
or [dried](../data/matdb/seed-v1/fsri-gypsum-wallboard-dried-2021/properties.tsv)
12.8 mm gypsum samples and the same [89 mm mineral wool](../data/matdb/seed-v1/fsri-mineral-wool-unconditioned-2021/properties.tsv).
These charts treat test means as local temperatures. Identical surface
films use 8 and 25 W/(m² K) indoors and outdoors respectively.

The outer half uses [150 mm dry concrete](../data/matdb/seed-v1/concrete-nac-wc045-moreno2019/properties.tsv),
an assumed 0.010 m² K/W contact, [20 mm dry mortar](../data/matdb/seed-v1/cement-mortar-wc045-moreno2019/properties.tsv)
and the outdoor film. Their series conductance for the full area is
`10 / (0.150/1.88 + 0.010 + 0.020/1.67 + 1/25) = 70.54013 W/K`.
The room-side film gives 80 W/K. Solving for the surface temperatures
and integrating the two linear conductivity curves gives 61.894 W
and 60.595 W. The scene is steady and uses authored coefficients.
The difference between test populations cannot isolate moisture.

The [store and solver tests](../xtask/tests/building_heat_b14b.rs) compile,
seal and reopen the cards. Run `scripts/e2e/material_sources.sh --store envelope --run`
with the `building_heat_b14b` executable in `MATDB_PACK_TEST_BIN`. The
22-cell steady result with unconditioned board is 6.1894 W/m². The
maximum interface mismatch is below 10⁻¹² W/m². In a separate transient
the whole wall starts at 290.15 K, the room steps to 310.15 K and the
outside stays at 290.15 K. At ten minutes the room-side faces reach
299.99 K and 302.54 K. After 120 one-minute steps the two walls have
stored 2.157 and 1.617 MJ. A conductivity-only XPS card can participate
in a steady comparison. A transient also needs heat capacity.

### Graded lumber

Choose **Graded lumber** under **Run system scene**. In the interval
starting at 15 s, select the four `x_min.temperature_k` channels. The
[boards](../examples/system/lumber_heating.json) are each 1 m long.
They start at 293.15 K. A 50 W/m² flux heats one broad face of each
board across the grain. All other faces are insulated.

[Green and Evans, Tables 3–6](https://research.fs.usda.gov/download/treesearch/8560.pdf)
give bending measurements on separate groups conditioned at 15% and
65% relative humidity. The [Douglas-fir](../data/matdb/seed-v1/douglas-fir-msr-1800f-green-evans-2003/properties.tsv)
is machine stress rated 1800F-1.8E. The [Southern Pine](../data/matdb/seed-v1/southern-pine-msr-mix-green-evans-2003/properties.tsv)
group combines ratings from 1.6E to 2.0E. Moisture content uses oven-dry
mass as denominator. The initial content stays fixed during heating.

| Group | Moisture | Section (mm) | Static bending E (GPa) | Estimated ρ (kg/m³) | Heated face at 600 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fir, 15% RH | 4.1% | 37.49 × 86.94 | 15.0 | 481.08 | 298.09 K |
| Fir, 65% RH | 11.6% | 38.05 × 88.87 | 15.3 | 490.25 | 297.53 K |
| Pine, 15% RH | 4.2% | 37.82 × 87.45 | 18.9 | 661.35 | 296.83 K |
| Pine, 65% RH | 10.9% | 38.56 × 89.23 | 19.0 | 668.56 | 296.46 K |

The [Wood Handbook, ch. 4](https://research.fs.usda.gov/treesearch/62243)
supplies the thermal estimates. Each group uses its own oven-dry specific
gravity, an assumed 30% fibre saturation point, a constant reference
density and temperature-dependent conductivity and heat capacity over
15–35 °C. The conductivity estimate uses a 2.5% increase per 10 K with
20% relative spread. These estimates cannot isolate a moisture effect.
At 600 s the 16-cell, 15 s solution differs by less than 0.017 K on
the heated faces from 32 cells at 7.5 s. The [gallery test](../apps/observatory/tests/system-runner.test.mjs)
checks each board's heat input and compares the rise to constant-flux
half-space conduction using properties at 23 °C.

To inspect bending, run `frankensim --json discover` on the
[fir request](../examples/material-discovery/douglas-fir-msr-1800f-rh15.json)
or the [pine request](../examples/material-discovery/southern-pine-msr-mix-rh65.json)
and its matching [pack](../examples/system/lumber). Use edgewise static
E for `EI = E × thickness × width³ / 12`. Group means give 30.80, 34.05,
39.84 and 43.38 kN m² in table order, within 0.63% of the reported EI.
Vibration and stress-wave measurements have their own property names.
Table 4 prints both 38.56 mm and 1.514 inches for pine at 65% RH.
The model uses the metric value. Its 15% to 65% thickness ratio is
0.98081. The card retains Table 5's ratio of 0.983 separately. Neither
board dimension establishes a radial or tangential direction. The
graded data supply no transverse elastic tensor or stress allowable.

### Pressure-treated red pine

The [red pine assembly](../examples/assemblies/red_pine_bending.fsim)
uses [Lebow, Lebow and Nelson (2010)](https://research.fs.usda.gov/download/treesearch/37750.pdf),
pp. 448–450. Each No. 2 board supplied four sections. The authors
conditioned small clear sapwood specimens at 23 °C and 65% RH after
treatment and drying. They tested a 25 mm square section on a 356 mm
span with the crosshead moving at 2.5 mm/min. Incising was unspecified.

| Pressure group | Mean CuO from uptake (kg/m³) | Coupon moisture (%) | Bending E (GPa) | Equilibrium at 100 N (mm) |
| --- | ---: | ---: | ---: | ---: |
| Untreated | — | 13.2 | 8.940 | 0.3230 |
| 1,207 kPa | 3.51 | 14.5 | 9.179 | 0.3146 |
| 1,379 kPa | 3.98 | 14.5 | 9.000 | 0.3208 |
| 1,551 kPa | 3.96 | 14.3 | 9.084 | 0.3179 |

The [request](../examples/material-discovery/red-pine-ethanolamine-copper.json)
selects the 1,379 kPa group in the [red pine pack](../examples/assemblies/packs/red-pine-ethanolamine-copper-lebow-2010.fsmcdpk).
Uptake and penetration describe the parent sections. Moisture and
bending results describe the smaller specimens. The study found lower
rupture stress and work to maximum load after treatment. It found no
significant effect of treatment on bending modulus. The card preserves
the arithmetic means and describes the specimen scatter. No allowable
stress, failure law, thermal transport or generic treatment factor follows.

The last column uses `P L³ / (48 E I)`. The native example instead
steps the load onto a pin and roller model at rest. Two undamped
elements give a peak close to twice the equilibrium displacement.
Only the timing uses the estimated inertia. The paper reports mean
specific gravity 0.39 for each group without identifying the reference
volume. Assuming the test volume gives `390 (1 + moisture / 100)` kg/m³.
The [assembly test](../apps/observatory/tests/assembly-runner.test.mjs)
checks all 804 samples of this idealization. No measured time response
or full-board capacity is claimed.

The separate [treated-lumber checks](../crates/fs-matdb-store/tests/treated_lumber_b05.rs)
cover acetylated radiata pine, two unmodified species and process
thresholds. Run `scripts/e2e/material_sources.sh --store treated --run`
with `MATDB_PACK_TEST_BIN` set to the built `treated_lumber_b05` test.

### Heat after borate treatment

Choose **Oak · heat flow after pressure treatment** in the native
assembly gallery. The [oak example](../examples/assemblies/oak_heat.fsim)
compares uncoated 20 × 50 × 100 mm sapwood with the control finish
in Table 5 of [Şahin Kol et al. (2010)](https://bioresources.cnr.ncsu.edu/BioRes_05/BioRes_05_2_0545_SahinKol_UKO_Thermal_Cond_Oak_Impreg_Chem_Finished_750.pdf).
Tables 1–3 identify solution concentration, air-dry density and dry
mass gain. The treated groups underwent vacuum and pressure treatment,
drying and reconditioning. The [query](../examples/material-discovery/oak-pressure-treatment.json)
selects the boric acid group and rejects a substituted retention.

| Group | Dry mass gain (%) | Air-dry density (kg/m³) | Conductivity (W/m K) | Heat at 1 K (mW) |
| --- | ---: | ---: | ---: | ---: |
| Untreated | — | 628 | 0.17038 | 42.59 |
| Borax | 1.06 | 635 | 0.17387 | 43.47 |
| Boric acid | 3.65 | 652 | 0.18259 | 45.65 |

The [oak pack](../examples/assemblies/packs/oak-pressure-treatment-sahin-kol-2010.fsmcdpk)
converts kcal/(m h °C) using the [International Table calorie](https://www.nist.gov/pml/special-publication-811/nist-guide-si-appendix-b-conversion-factors/nist-guide-si-appendix-b8)
of 4.1868 J. That convention is an assumption. The hot-wire values are
scalar estimates applied through 20 mm. The article leaves the measurement
direction, incision pattern and final test moisture unspecified. The model
supplies no heat capacity or mechanical law. Never combine these groups with
the red-pine bending data as one material.

### Cross-laminated timber strips

The [strip assembly](../examples/assemblies/timber_strips.fsim) compares
5 m by 200 mm strips from two 100 mm Stora Enso panels. The
[technical brochure](https://www.storaenso.com/-/media/documents/download-center/documents/product-brochures/wood-products/clt-by-stora-enso-technical-brochure-en.pdf)
gives the alternating layer schedules on p. 7. The
[declaration BSL02EUCLT](https://www.storaenso.com/-/media/documents/download-center/certificates/wood-products-approvals-and-certificates/dop/bsl/dop_clt/dop-clt-bsl-en.pdf)
gives the family grade limits, PUR type 1 bonding and lamella properties
for loads normal to the panel. The reference mass is 470 kg per m³ at
12% moisture in [EPD S-P-09949](https://www.massivholzsystem.at/wp-content/uploads/2025/11/Stora-Enso-EPD-CLT-May-2024.pdf),
pp. 5 and 9. It represents several mills. The declared delivery moisture
is 12 ± 2%. The source gives no matched strip mass or stiffness-test moisture.

| Schedule from top to bottom (mm) | Effective E along / across face grain (GPa) | Recorded peak at 10 N along / across (mm) |
| --- | ---: | ---: |
| 100 L3s, 30 / 40 / 30 | 11.25568 / 1.11432 | 4.44 / 44.87 |
| 100 L5s, 20 / 20 / 20 / 20 / 20 | 9.58096 / 2.78904 | 5.22 / 17.93 |

Each layer contributes its own `E I` about the common midplane.
The cross layers occupy 6.4% of gross second moment in L3s and 20.8%
in L5s. Swapping the 12 GPa and 370 MPa inputs simulates a perpendicular
cut. One undamped frame element carries half the strip mass at the tip.
The [five-layer query](../examples/material-discovery/stora-enso-clt-100-l5s.json)
also returns the declared shear moduli, conductivity, heat capacity and
vapour resistance range. The slender strip assumes perfect bonding and
omits shear compliance, plate action and joint slip. REX substitutions,
layer stresses, physical vibration predictions and design loads are outside
the model. At 45° the family data remain available and the reduced bending
modulus is unavailable.

The [engineered timber tests](../crates/fs-matdb-store/tests/engineered_timber_b07.rs)
also cover Kerto and STEICO LVL strips, GL24h heat flow and an illustrative
five-layer plate built from FPL clear-wood inputs. That plate checks
rolling shear and mode frequencies independently of the Stora Enso data.
Use `scripts/e2e/material_sources.sh --store timber --run` with
`MATDB_PACK_TEST_BIN` set to the built `engineered_timber_b07` test.

### Grain direction and panel bending

The [lumber tests](../crates/fs-matdb-store/tests/lumber_douglas_fir_pine_b03.rs)
use a different population, clear Coast Douglas-fir and loblolly pine at
12% moisture. The [resolver](../crates/fs-material/src/state_point/reference_ratios.rs)
maps axes 1, 2, 3 to longitudinal, radial and tangential. Multiplying
the reported E and G ratios by Eₗ gives the other dimensional moduli.
Major Poisson ratios fix the reciprocals through νᵢⱼ/Eᵢ = νⱼᵢ/Eⱼ.
Under a constrained axial strain of 0.0001, rotating the grain by 90°
reduces axial stress from 1,510 to 84.5 kPa for fir and from 1,391 to
119 kPa for pine. The [directional tests](../xtask/tests/lumber_panel_b14a.rs)
check rotated stresses and strain energy against the material frame.

For a 600 × 300 × 12 mm simply supported plate in the longitudinal–
tangential plane, rotating the grain from the long edge to the short
one changes the first mode from 142.28 to 330.53 Hz for fir and 142.03
to 307.46 Hz for pine. The independent Navier values are 142.63, 332.44,
142.31 and 309.19 Hz. At equal areal mass of 6.5 kg/m², thickness varies
and the short-edge frequencies become 333.02 and 291.58 Hz.

For an 800 × 200 mm strip under a central 500 N load, 18 mm WISA
Spruce deflects 6.72 mm along its major axis and 14.33 mm along its
minor axis. The same test on 30 mm StrongDeck OSB/4 gives 1.96 and
4.45 mm including shear. The runner checks both the strip results
and refusal of an incomplete continuum law.

Run `scripts/e2e/material_sources.sh --store lumber --run` and
`--store bending --run` with `MATDB_PACK_TEST_BIN` pointing to
`lumber_douglas_fir_pine_b03` and `lumber_panel_b14a` respectively.
Both reopen a sealed material store for the clear-wood comparisons.
Discovery of the graded packs uses the CLI's in-memory store.

### Heat and bending in wood panels

In **Run assembly**, choose **Plywood, OSB and particleboard**. The
[assembly](../examples/assemblies/wood_panels.fsim) solves seven independent
1 m² panels with faces at 293.65 and 292.65 K. Heat flows across the
thickness. Product conductivities are scalar declarations with unspecified
conditioning. The final two rows use linear SRD 81 fits at 293.15 K.

| Panel | Thickness | Heat rate |
| --- | ---: | ---: |
| WISA Birch, 13 plies | 18 mm | 9.444 W |
| WISA Spruce, 7 plies, uncoated | 18 mm | 7.222 W |
| SMARTPLY StrongDeck OSB/4 | 30 mm | 4.333 W |
| EGGER P5 | 18 mm | 6.667 W |
| EGGER P5 | 22 mm | 5.455 W |
| NIST dry plywood population | 32 mm | 3.394 W |
| NIST plywood, about 10% water by weight | 32 mm | 4.089 W |

EGGER declares 0.12 W/(m K) at the 600 kg/m³ reference for both bands.
The thicker stock conducts 18.2% less heat here. Its strip bending
rigidity increases by a factor of 1.636 even though the declared bending
modulus falls from 2,400 to 2,150 MPa. The two NIST fits cover different
specimen populations. Their difference cannot isolate a moisture effect.

The [plywood and OSB tests](../crates/fs-matdb-store/tests/plywood_osb_panels_b04.rs)
resolve the effective major and minor strip properties. The modulus
ratios for birch, spruce and OSB/4 are 1.35, 2.13 and 2.70. A full plate
needs additional shear and Poisson data. The
[MDF and particleboard tests](../crates/fs-matdb-store/tests/mdf_particleboard_b06.rs)
keep the MEDITE wet cycle separate from the P5 boil test. They use
FSRI specimens for the conditioning study. Dried MDF supports a steady
calculation over 303.15–318.15 K. A transient needs heat capacity, which
is absent for that population. No layer density profile or adhesive law
has been inferred from a board mean.

Use `--store plywood` or `--store mdf` in the command above with the
matching `plywood_osb_panels_b04` or `mdf_particleboard_b06` executable.

### Carbon and glass laminates under rotation and conditioning

The [laminate tests](../crates/fs-matdb-store/tests/laminate_composites_a05.rs)
use the [IM7/8552 data](../data/matdb/seed-v1/cfrp-im7-8552-tape-ncamp-cam-rp-2009-015/manifest.tsv)
for a simply supported 300 × 150 mm panel with eight 0.184 mm plies.
The first mode of `[0,0,90,90]s` is 155.2 Hz. Rotating the layup 90°
raises it to 288.8 Hz. The independent Navier solutions give 155.4 and
290.6 Hz. The symmetric `[0,45,-45,90]s` layup has an in-plane modulus
of 60.8 GPa along either principal axis.

The [MTM45-1/6781 S-2 glass data](../data/matdb/seed-v1/gfrp-mtm45-1-6781-s2-ncamp-2013/manifest.tsv)
lack an in-plane Poisson ratio. A single measured solution is unavailable.
Trying 0.10 and 0.20 gives axial moduli of 21.84 and 21.70 GPa at 75 °F
dry, and 18.06 and 17.77 GPa at 250 °F after wet conditioning. Those two
assumptions describe sensitivity. The separate G-10CR cryogenic expansion
example cannot supply the NCAMP layups' thermal expansion.
Run `--store laminates` with the `laminate_composites_a05` executable.

### Insulation before and after conditioning

[Six separate panels](../examples/assemblies/insulation_panels.fsim) use
steady conduction. In Observatory, run the original, pin it, reopen the
same gallery entry and choose **Apply exposure tests**. The edit changes
material queries alone. Compare each panel with its own baseline. The
face areas, thicknesses and imposed temperatures differ between panels.

| Panel | Selected reference states | Initial W | Changed W |
| --- | --- | ---: | ---: |
| [Rigid polyurethane](../data/matdb/seed-v1/kairyte-2020-pur40-2p1-20/manifest.tsv) | [Kairytė et al., Table 6](https://doi.org/10.3390/ma13061438), 40 kg/m³ class, first group and 21 days at 70 °C | 0.7308 | 0.9324 |
| [XPS 4](../data/matdb/seed-v1/francke-2025-xps4/manifest.tsv) | [Francke et al., Tables 2–3](https://doi.org/10.3390/buildings15193579), air dry and after 28 days immersed plus 300 freeze–thaw cycles | 0.60006 | 0.74553 |
| [P4 cellulose](../data/matdb/seed-v1/petcu-2023-cellulose-p4/manifest.tsv) | [Petcu et al., Table 5](https://doi.org/10.3390/ma16155458), dry fit minimum at 49.7 kg/m³ and conditioned fit minimum at 62 kg/m³ | 0.01791 | 0.01683 |
| [Glass fiber](../data/matdb/seed-v1/glass-fiber-board-nist-srm1450e/manifest.tsv) | SRM 1450e at 132 kg/m³ and 300 K | 2.97302 | 2.97302 |
| [Expanded polystyrene](../data/matdb/seed-v1/eps-nist-srm1453-2013/manifest.tsv) | SRM 1453 at 41 kg/m³ and 297.15 K with a 20 K difference | 3.12210 | 3.12210 |
| [Mineral wool](../data/matdb/seed-v1/mineral-wool-nist-srd81/manifest.tsv) | NIST SRD 81 fit to 25 specimens at 58–104 kg/m³, evaluated at 301 K | 0.68256 | 0.68256 |

The PUR and XPS tests use 300 mm squares at 10 °C mean with a 20 K
difference. No intermediate exposure or calendar life is inferred. P4
uses a 1 K comparison across the 150 mm metered square at 10 °C, and
changes both packing and conditioning. Its result cannot isolate humidity.
At 40 °C the P4 dry and conditioned minima belong to 59 and 57.2 kg/m³
respectively. The source gives conflicting middle temperatures so the
card omits that point. The mineral wool fit describes a population.
None of the six comparisons requires heat capacity, surface emissivity,
acoustic absorption, or a model for the evolution of moisture.

### Brick and wallboard

The [individual panels](../examples/assemblies/masonry_panels.fsim) resolve
six cards at fixed conditions. Each has a 1 m² face and a 1 K difference.
The first box dimension sets the heat path. It is an input to the example.

| Panel | Condition | k in W/(m K) | Path in mm | Heat rate in W |
| --- | --- | ---: | ---: | ---: |
| [A0 paste](../data/matdb/seed-v1/abd-elrahman-2020-paste-a0/manifest.tsv) | Water-cured, 75% fly ash by binder mass, water/binder 0.5, oven dry | ≈0.347 | 40 | 8.675 |
| [MT-0.45 mortar](../data/matdb/seed-v1/cement-mortar-wc045-moreno2019/manifest.tsv) | Water-cured 28 days, oven dry | 1.67 | 40 | 41.75 |
| [Fired clay](../data/matdb/seed-v1/ahmed-2023-brick-ppw0/manifest.tsv) | Control fired for 4 h at 900 °C | 0.72 | 100 | 7.2 |
| [PPW-10%](../data/matdb/seed-v1/ahmed-2023-brick-ppw10/manifest.tsv) | 10% pomegranate peel replacement, same firing | 0.29 | 100 | 2.9 |
| [Ordinary wallboard](../data/matdb/seed-v1/gypsum-board-5-8-cfast/manifest.tsv) | CFAST 5/8 inch model | 0.16 | 16 | 10 |
| [Type X wallboard](../data/matdb/seed-v1/gypsum-board-type-x-5-8-cfast/manifest.tsv) | CFAST 5/8 inch model | 0.14 | 16 | 8.75 |

[Abd Elrahman et al.](https://doi.org/10.3390/cryst10010023) specify a 28-day
porosity test. The age at conductivity measurement is unspecified.
[Ahmed et al.](https://doi.org/10.3390/ma16072893) report room-temperature
conductivity. The amount of mixing water does not establish test moisture.

Run `frankensim system examples/system/masonry_wall.json` or choose
**Brick and wallboard** in Observatory's system scenes. Five independent
walls put the brick and board in series across 293.65 and 292.65 K at
perfect contact. The [scene](../examples/system/masonry_wall.json) contains
explicit conductivity tables. Constant entries cover just that 1 K span.
Ordinary and Type X models give 4.186 and 3.950 W, respectively, behind
the control brick. With PPW-10% and ordinary board the rate is 2.248 W.

The two 12.8 mm [FSRI boards](https://materials.fsri.org/materialdetail/gypsum-wallboard)
use a linear local interpretation of through-thickness heat flow meter
data. The [stock](../examples/material-discovery/fsri-wallboard-stock.json)
and [oven-dried](../examples/material-discovery/fsri-wallboard-dry.json)
queries retain the 20 K plate difference and the 288.15–318.15 K mean
temperature range. They give 4.484 and 3.506 W behind the control brick.
These populations have no identified CFAST grade or matched specimens.
Their difference cannot isolate the effect of drying. No surface films,
thermal storage, structural response, dehydration or fire rating are modeled.

### A board with a declared density tolerance

[James Hardie Europe](https://www.fermacell.com/eu-en/products/wall-solutions/firepanel-a1-fire-protection-board)
gives 1,200 ± 50 kg/m³ for Firepanel A1. For 12.5 mm thickness it also
lists about 15 kg/m². The [named card](../data/matdb/seed-v1/fermacell-firepanel-a1-125/manifest.tsv)
keeps the tolerance on density. The stated areal mass is a cross-check.
Test temperature, moisture, thickness variation and measurement uncertainty
are unknown. This is a different product from the standard gypsum board.

Run the [motion example](../examples/assemblies/firepanel_motion.fsim)
from the repository root with fresh output paths.

```sh
frankensim material compile data/matdb/seed-v1/fermacell-firepanel-a1-125 board.fsmcdpk
frankensim --json discover examples/material-discovery/fermacell-firepanel-a1-125.json board.fsmcdpk
frankensim --json run examples/assemblies/firepanel_motion.fsim board.db --materials board.fsmcdpk --analysis transient
```

Use `frankensim --json explain RUN_ID board.db` with the returned run ID.
A constant 12 N pushes 1 m² of rigid board horizontally from rest for
0.5 s on a frictionless guide. At fixed dimensions, `v = Ft/(ρV)` gives
0.400 m/s at nominal density and 0.417391 and 0.384 m/s at the two limits.
The maximum shift of 0.017391 m/s exceeds the nominal margin of 0.010 m/s.
In the `parameters` term, `product_tolerance` gives the effect on speed.
`source_uncertainty` stays unknown and the overall verdict is indeterminate.
Only the chosen density varies. No structural, fire or handling qualification
follows from this idealized motion.

### Heat through normal and lightweight concrete

[Three panels](../examples/assemblies/concrete_panels.fsim) compare the
0.45 water/cement mixes in [Moreno-Maroto et al., Table 2 and Eq. 2](https://doi.org/10.3989/mc.2019.05719).
The prisms were water cured for 28 days. The wet and oven-dry columns
describe different conditioning protocols on the same mix.

| Mix and source card | Dry density (kg/m³) | Dry k (W/(m K)) | Panel rate (W) | Wet density (kg/m³) | Wet P-wave (m/s) | Dynamic E (GPa) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [NAC, normal aggregate](../data/matdb/seed-v1/concrete-nac-wc045-moreno2019/properties.tsv) | 2240 | 1.88 | 9.40 | 2390 | 4290 | 37.9 |
| [CA25C, sintered aggregate](../data/matdb/seed-v1/concrete-ca25-wc045-moreno2019/properties.tsv) | 1990 | 1.39 | 6.95 | 2150 | 4080 | 30.9 |
| [AXC, Argex expanded clay](../data/matdb/seed-v1/concrete-argex-wc045-moreno2019/properties.tsv) | 1660 | 1.02 | 5.10 | 1870 | 4220 | 28.7 |

Open **Normal and lightweight concrete panels** in Observatory and run
the stationary analysis. Each rate is calculated for 1 m², a 1 K face
difference and 0.20 m thickness, holding the reference k fixed. Pin the
result and change only the first panel's `0.2m` to `0.1m`. NAC should
reach 18.8 W while the other rates stay put. Changing
`source-moisture-protocol` to 1 asks for wet k and must be refused.
The measurement temperature is unspecified. The tabulated diffusivities
and derived heat capacities do not exactly close `α = k/(ρ Cp)`, so the
comparison makes no transient or service-temperature claim.

For the wet specimens, `ρ Vp² (1+ν)(1−2ν)/(1−ν)` with SI inputs and the
authors' assumed `ν = 0.23` reproduces all three dynamic estimates to
0.1 GPa. This supplies neither a measured Poisson ratio nor a static
elastic law. The separate ultrasonic opt-in is required for this query.

```sh
for mix in nac ca25 argex
do
  xtask matdb-catalog --pack "concrete-$mix-wc045-moreno2019" \
    --property dynamic-youngs-modulus --at source-reference-state=1 \
    --at source-temperature-known=0 --at water-cement-mass-ratio=0.45 \
    --at water-curing-duration=2419200 --at source-moisture-protocol=1 \
    --at source-ultrasonic-dynamic-modulus=1
done
```

### Soil moisture and rock cores

The [soil assembly](../examples/assemblies/soil_heat.fsim) compares
independent layers with a 1 m² face, 0.1 m thickness and 1 K difference.
The steady heat rate in watts is ten times the effective conductivity
in W/(m·K). Each layer uses a fixed laboratory value. The experiment
does not simulate water flow, drying, settlement or a change in stress.

| Sample and lookup | Preparation | Bulk density (kg/m³) | Conductivity (W/m/K) |
| --- | --- | ---: | ---: |
| [PNS-3 coarse sand](../examples/material-discovery/coarse-sand-pns3-lukawska-2020.json) | dense, dry / natural / saturated | 1820 / 1870 / 1980 | 0.32433 / 1.88167 / 2.72867 |
| [PNS-4 gravel](../examples/material-discovery/gravel-pns4-lukawska-2020.json) | dense, dry / natural / saturated | 1680 / 1730 / 2120 | 0.23167 / 1.84367 / 2.85833 |
| [PS-6 clay](../examples/material-discovery/clay-ps6-lukawska-2020.json) | molded, below 2% / 22.86% water | 1710 / 2100 | 0.74633 / 1.872 |
| PS-6 clay | remolded, 37.98% / 51.21% water | 1900 / 1720 | 1.36933 / 1.07033 |

Adapted from [Łukawska, Ryżyński and Żeruń, Tables 1 and 2](https://doi.org/10.3390/en13040914)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Each card preserves the three needle readings and grain-size headings.
Conductivities are arithmetic means. Densities were converted from g/cm³.
The gravel probe is called RK-1 in the methods and TR-1 in the table
footnote. The printed clay size bins omit 0.5–0.05 mm. Neither discrepancy
was resolved by assumption. The authors give no numerical effective stress,
consolidation history, porosity or exact test temperature for these rows.
The clay water contents do not establish a degree of saturation.

The [limestone assembly](../examples/assemblies/limestone_heat.fsim)
compares four hypothetical 100 mm square coupons, 50 mm thick, with an
8 K drop. The [depth menu](../examples/material-discovery/limestone-madera-vc1-usgs-1987.json)
pairs each interval with its own porosity. [Munroe and Sass, USGS OFR 87-184,
Table 1](https://pubs.usgs.gov/of/1987/0184/report.pdf#page=10) report the
vertical component measured by divided bar. The Madera beds dip 25° southeast.
The cores were wrapped in foil and wax at the drill site. Saturation is
unreported. The 19–28 °C range describes the laboratory measurements.
It supplies no temperature dependence or in-situ correction.

| VC-1 depth (m) | Porosity | Density (kg/m³) | Vertical conductivity (W/m/K) | Heat rate (W) |
| --- | ---: | ---: | ---: | ---: |
| 704.0–704.2 | 6.7% | 2560 | 3.27 | 5.232 |
| 732.8–733.0 | 1.2% | 2640 | 3.57 | 5.712 |
| 749.4–749.7 | 2.2% | 2650 | 3.07 | 4.912 |
| 777.8–778.0 | 8.6% | 2550 | 4.31 | 6.896 |

The [Jining granite lookup](../examples/material-discovery/granite-jining-chen-yin-2024.json)
uses the baseline before thermal disturbance in [Chen and Yin, Table 1](https://doi.org/10.3390/math12050670).
The store test `geotech_granite_quartz_b13` uses the reported density,
elastic modulus and Poisson ratio for a plate estimate and compares the
isotropic wave estimate with the reported 3054.85 m/s. The measurement
method, specimen match, porosity, bedding and moisture remain unspecified.
The plate estimate supplies no post-heating or fracture law.

### Heat through bitumen and compacted asphalt

The [pavement example](../examples/assemblies/pavement_heat.fsim)
compares two independent 100 mm square samples with faces at 35 °C and
25 °C, 50 mm apart. Fourier's law gives `Q = k A ΔT / L = 2 k` in watts
for these dimensions, with `k` the mean of the card's curve from 25 to 35 °C.

| Material and lookup | Mean conductivity (W/m/K) | Heat rate (W) |
| --- | ---: | ---: |
| [Pure bitumen](../examples/material-discovery/asphalt-binder-petroleum-nbs-mp97-thermal.json) | 0.168087 | 0.336174 |
| [Compacted hot mix](../examples/material-discovery/asphalt-mixture-hma-neat-doruk2026.json) | 1.77625 | 3.5525 |

The bitumen value interpolates Jacob's 20 and 80 °C measurements in
[Cragoe, NBS MP 97](https://doi.org/10.6028/NBS.MP.97). The binder in
the hot mix comes from a different source. [Doruk et al., Tables 1–3](https://doi.org/10.3390/polym18212635)
report the unmodified Marshall mix at 6% binder by mass and 4.44% air
voids. The 0.007 W/m/K standard deviation at 30 °C describes repeat
readings on the specimen. This curve covers 20–40 °C. It supplies no
heat capacity for transient runs. The comparison cannot isolate the
effect of adding aggregate or predict weathering or moisture damage.

The [AC_B limestone mix](../examples/material-discovery/asphalt-mixture-acb16-limestone-gorszczyk2026.json)
illustrates a measurement limit. [Górszczyk and Malicki, Table 3](https://doi.org/10.3390/ma19050894)
report 2.001 W/m/K at the centre and 1.661 W/m/K at the edge at
300.35 K. Keep the probe positions separate. The edge can bias the
reading. Both mixture datasets are adapted under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Heat through packaging paper and B-flute board

The [140 KTL liner](../data/matdb/seed-v1/gray-stuart-2019-140ktl/properties.tsv)
and [B-flute wall](../data/matdb/seed-v1/gray-stuart-2019-b-flute-140ktl-150rfm-140ktl/properties.tsv)
come from Tables 1 and 2 of [Gray-Stuart et al. (2019)](https://doi.org/10.1007/s10570-019-02462-5).
Both specimens underwent TAPPI T402 conditioning. Their water fractions
were not reported. The liner's 140 g/m² and 174 µm imply about 805 kg/m³.
The board has two of those liners and a 150 g/m² recycled medium. Its
take-up factor of 1.26 gives 469 g of paper per square metre of board.
Glue mass is unknown, so the board has no total density claim.

Use `heat-flow-axis` 1 along the machine direction, 2 across it or 3
through the sheet. The board admits only 3. Its 2.90 mm thickness divided
by its measured area-specific resistance gives the effective conductivity.
The [stationary comparison](../examples/assemblies/paper_and_b_flute.fsim)
holds both reference conductivities fixed and applies a 1 K difference
across each 100 mm square. Check the liner against `k A ΔT / L` and the
board directly against `A ΔT / R`. The assembly does not predict storage,
moisture effects, mechanical strength or box performance.

```sh
out=$(mktemp -d)
liner=gray-stuart-2019-140ktl
board=gray-stuart-2019-b-flute-140ktl-150rfm-140ktl
for id in "$liner" "$board"
do
  xtask matdb-pack --manifest "data/matdb/seed-v1/$id/manifest.tsv" \
    --material-state "$id" solid "$id" 0 --out "$out/$id.fsmcdpk"
done
run=$(frankensim --json run examples/assemblies/paper_and_b_flute.fsim "$out/packaging.db" \
  --analysis stationary --materials "$out/$liner.fsmcdpk" --materials "$out/$board.fsmcdpk" |
  jq -er 'select(.checker == "pass") | .run')
frankensim --json explain "$run" "$out/packaging.db" | jq -e '
  .probe_series.probes | map({key: .name, value: .final}) | from_entries |
  select(.["stationary.residual_norm"] == 0 and
         (.liner_heat_rate - 0.09 * 0.01 / 0.000174 | fabs) < 1e-12 and
         (.board_heat_rate - 0.01 / 0.061 | fabs) < 1e-12)'
```

### Liner tension and board bending

These mechanical specimens differ from the thermal pair above. Query
their [liner](../examples/material-discovery/pure-decor-160-tension.json)
and [board](../examples/material-discovery/b-flute-125-120-125-bending.json)
independently. `test-direction` 1 selects each source's machine direction
and 2 its cross direction.

* [Billerud Pure Decor, 160 g/m²](../data/matdb/seed-v1/billerud-pure-decor-160-2022/manifest.tsv)
  uses the producer's typical tensile stiffness per width at 23 °C and
  50% RH. For a 50 mm strip at 0.0001 strain, `F = stiffness × width × strain`
  gives 6.50 N along the machine direction and 3.49 N across it.
* [Three-ply B flute, 125/120/125 g/m²](../data/matdb/seed-v1/mrowczynski-2024-b-flute-125-120-125/manifest.tsv)
  uses the 20 °C results of [Mrówczyński et al.](https://doi.org/10.3390/app142412012)
  at 50% and 90% RH. The authors call the direction along the flutes MD.
  For a 50 mm strip in pure bending at a curvature of 0.1 m⁻¹,
  `M = stiffness × width × curvature`. The estimated MD moment drops
  from 17.29 to 11.36 mN·m and CD from 8.32 to 4.24 mN·m.

These are small-deformation examples. Neither is a limit load, creep
model or package strength rating. The chamber humidity is distinct from
the board's water fraction. This subset supplies only the two stated
humidities. An intermediate state yields a gap.

```sh
out=$(mktemp -d)
for id in billerud-pure-decor-160-2022 mrowczynski-2024-b-flute-125-120-125
do
  xtask matdb-pack --manifest "data/matdb/seed-v1/$id/manifest.tsv" --out "$out/$id.fsmatpk"
done
frankensim --json discover examples/material-discovery/pure-decor-160-tension.json \
  "$out/billerud-pure-decor-160-2022.fsmatpk" |
  jq -e '.candidates[] | select(.status=="complete") | .properties[0].lower_si * 0.05 * 0.0001'
frankensim --json discover examples/material-discovery/b-flute-125-120-125-bending.json \
  "$out/mrowczynski-2024-b-flute-125-120-125.fsmatpk" |
  jq -e '.candidates[] | select(.status=="complete") | .properties[0].lower_si * 0.05 * 0.1'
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

### Solder heating comparison

Run `frankensim --json system examples/system/solder_reflow.json`. The
[scene](../examples/system/solder_reflow.json) uses the generic enthalpy
body for three isolated 14 mg samples. Its fixed charts reproduce the heating inputs in
[the A02 material-store test](../crates/fs-matdb-store/tests/solder_phase_creep_a02.rs).
The test resolves the source packs at runtime. The scene stores the resulting
numbers explicitly and needs no external packs.

| Alloy | Density (kg/m³) | Melting interval (K) | Heat of fusion (J/kg) | Solid / liquid heat capacity (J/kg/K) |
| --- | ---: | --- | ---: | --- |
| [SAC305 preform](../data/matdb/seed-v1/solder-sac305-indium-2024/) | 7,350 | 490.15–493.15 | [65,100](../data/matdb/seed-v1/solder-sac305-fros-dsc-2022/) | [232](../data/matdb/seed-v1/solder-sac305-kester-2023/) / 260 assumed |
| [Sn63Pb37 ribbon](../data/matdb/seed-v1/solder-sn63pb37-indium-ribbon-reference/) | 8,390 | 456.15 plateau | [42,600](../data/matdb/seed-v1/solder-sn63pb37-fros-dsc-2022/) | 176 / 200 both assumed |
| [Sn63Pb37 bulk](../data/matdb/seed-v1/solder-sn63pb37-coining-bulk/) | 8,400 | 456.15 plateau | [42,600](../data/matdb/seed-v1/solder-sn63pb37-fros-dsc-2022/) | 150 bulk reference applied to solid / 200 assumed |

The [Coining bulk lookup](../examples/material-discovery/solder-sn63pb37-coining-bulk.json)
also returns thermal conductivity of 50 W/m/K. The [supplier sheet](https://www.ametekinterconnect.com/-/media/ametek-ecp/v2/files/cw_datasheets_sds_cfsi/datasheets/sn63pb37%20data%20sheet.pdf?la=en#page=1)
gives no test temperature or phase for the heat capacity. Treating it
as constant in the solid is an assumption. At fixed mass and power
neither density nor conductivity sets the time to melting. From 440 K
the energy to reach 456.15 K is mass × solid heat capacity × 16.15 K.
At 0.25 W this takes 135.66 ms for the bulk reference and 159.17 ms for
the ribbon case. Both need another 2.3856 s for the phase change.

Each chart sets zero enthalpy at 293.15 K, holds density fixed, and
extends from 250 to 560 K. Below the solidus and above the liquidus the
slopes use the listed heat capacities. The SAC305 transition adds
3 K × 246 J/kg/K of sensible heat to the heat of fusion. The eutectic
transition adds latent heat alone. The latent heats are the 14 mg,
+0.05 K/s heating measurements in [Fros et al., Table 2](https://doi.org/10.1016/j.csite.2022.102173).
The three 0.25 W sources drive a different heating history. This example
combines reference values from different specimens for an energy comparison.
It cannot predict reflow times in a board, wetting or interface strength.

`scripts/e2e/material_sources.sh --store solder --run` also exercises the
cooling measurements and the separate Hsu SAC305 tensile and shear creep
points. Those rates have no authority for Sn63Pb37.

### Solder solidification

Run `frankensim --json system examples/system/solder_solidification.json`.
In this [closed system](../examples/system/solder_solidification.json)
the three samples start fully liquid at 500 K. Each transfers heat to
the same block, initially at 293.15 K. The identical 0.002 W/K links
and 0.1 J/K block are illustrative. The block warms as the solder cools.

The [SAC305](../examples/material-discovery/solder-sac305-fros-dsc-2022.json)
and [Sn63Pb37](../examples/material-discovery/solder-sn63pb37-fros-dsc-2022.json)
requests select the 14 mg measurements at −0.05 K/s in [Fros et al.,
Table 2](https://doi.org/10.1016/j.csite.2022.102173). The experimental
ramp selects the source. The simulation computes its own cooling rates.
Each chart uses the same solid enthalpy reference as in the heating
example and its own positive heat of solidification, 62,600 J/kg
for SAC305 and 37,900 J/kg for Sn63Pb37. These give latent releases of
0.8764 J and 0.5306 J. SAC305 also releases 0.010332 J of sensible
heat through its 3 K transition. The two examples are independent.
Do not concatenate their enthalpy histories into a reversible cycle.

With 25 ms samples, the first fully solid reading is at 2.125 s for
both Sn63Pb37 cases and 2.45 s for SAC305. Increasing the block capacity
to 0.5 J/K gives 2.0 and 2.325 s respectively. These are sample times.
The equilibrium charts omit nucleation, undercooling, contact evolution
and intermetallic formation.

### Current through a copper trace and a SAC305 joint

Run `frankensim --json electrothermal examples/electrothermal/circuit_board.json --layers`.
The [scene](../examples/electrothermal/circuit_board.json) puts a 120 mm
[annealed copper trace](../data/matdb/seed-v1/copper-annealed-iacs-conductor-hb100-tp3287/)
in series with a 3 mm [SAC305 joint](../data/matdb/seed-v1/solder-sac305-indium-2024/).
Copper resistivity follows the trace temperature. The solder uses nominal
source values. All electrical dissipation crosses a 400 mm² footprint of
solder, [cured 8329TCF](../data/matdb/seed-v1/mg-chemicals-8329tcf-cured-2018/)
held at its 25 °C property value, and a
[glass epoxy board](../data/matdb/seed-v1/printed-wiring-board-graebner-1995/).
The geometry is illustrative. The sink stays at 20 °C.

To compare [Graebner's PC1 and PC2 constructions](https://www.electronics-cooling.com/1995/10/thermal-conductivity-of-printed-wiring-boards/),
change the plane count, total plane thickness, board thickness and physical
layer thickness together. Both cases use through-plane conductivity. The
board card assumes a 10–30 °C interval around ambient because the source
does not give a test temperature.

| Board | Continuous planes | Total plane thickness | Board and layer thickness | k through board | Trace at 3.5 A by resistance balance |
| --- | ---: | ---: | ---: | ---: | ---: |
| PC1 | 2 | 132 µm | 1.66 mm | 0.64 W/(m K) | 298.445 K |
| PC2 | 4 | 264 µm | 1.68 mm | 0.71 W/(m K) | 298.013 K |

For the [Array Sn63Pb37 transport example](../examples/material-discovery/solder-sn63pb37-array-transport.json)
use the [named card](../examples/assemblies/packs/solder-sn63pb37-array-2023.fsmcdpk).
The [producer's sheet](https://arraysolders.com/wp-content/uploads/2023/06/TDS-63sn37pb.pdf#page=1)
gives 9.6 MS/m, 47 W/(m K) and an approximate eutectic temperature of
183 °C. The resistivity is the reciprocal of that electrical conductivity.
The temperature interval on the expansion coefficient does not apply to
either conductivity. Both conductivities stay fixed in this estimate.

In the steady scene switch the joint to `solder-sn63pb37-array-2023.fsmcdpk`
and change its alloy flag to `source-alloy-sn63pb37`. Both roles change
together. At 3.5 A the joint alone dissipates 3.828 mW, compared with
4.851 mW for SAC305. The change in PC1 trace temperature is only about
0.006 K in the model. Neither sheet gives the measurement uncertainty
needed to resolve a difference that small in a real assembly.

The [independent check](../crates/fs-cli/tests/material_cards.rs) uses
`P = I² R₀ / (1 − I² (dR/dT) Rth)` on the first copper interval above
20 °C, where `Rth` is the sum of thickness divided by conductivity and
area. The estimate omits lateral spreading and contact resistance.

Run `frankensim --json system examples/system/copper_trace.json` for
the [PC1 transient](../examples/system/copper_trace.json). A 3.5 A pulse
ends at 2.5 s. One current source feeds both resistors. Only the copper
stores energy. Its 37.338 mg mass comes from 8,890 kg/m³ at 20 °C and
the stated geometry. The [card](../data/matdb/seed-v1/copper-annealed-iacs-conductor-hb100-tp3287/manifest.tsv)
combines NBS wire resistivity and density (pressure unstated) with NASA
standard-state crystalline copper heat capacity at 1 bar. These references
do not describe one measured specimen.

This companion holds the solder at 396 µΩ and 61 W/(m K), and the
board at 0.64 W/(m K). The layer solver's area resistance represents the
0.25 mm adhesive itself, `0.00025 m / (1 W/(m K))`, with no additional
interface loss. Changing the copper dimensions also requires changing
the stored mass. The 293.15–303.15 K trace interval limits this example.
The short response time represents copper storage alone. It cannot
predict the heat-up time or current rating of a populated board.

### Free expansion over the stated interval

For an unconstrained 10 mm length the endpoint change is the initial
length times the mean coefficient times the temperature difference.
The two intervals are different. Neither coefficient gives a local slope
or the stress in an attached joint.

| Solid alloy and discovery request | Initial and final temperature | Mean coefficient (µm/m/K) | Change (µm) |
| --- | --- | ---: | ---: |
| [Array Sn63Pb37](../examples/material-discovery/solder-sn63pb37-array-2023.json) | 25 to 150 °C | 23.5 | 29.375 |
| [Kester SAC305](../examples/material-discovery/solder-sac305-kester-2023.json) | 20 to 100 °C | 21.9 | 17.52 |

The [Array card](../data/matdb/seed-v1/solder-sn63pb37-array-2023/)
interprets the [producer's interval value, p. 1](https://arraysolders.com/wp-content/uploads/2023/06/TDS-63sn37pb.pdf#page=1)
as a mean linear coefficient. The [Kester card](../data/matdb/seed-v1/solder-sac305-kester-2023/)
uses its own product sheet. Neither identifies the creep specimens below.

### Heat flow through solid and liquid Sn63Pb37

[Lloyd et al.](https://doi.org/10.1109/IEMT.1995.526123) measured both
properties from temperature histories on either side of a heater. The
[card](../data/matdb/seed-v1/solder-sn63pb37-lloyd-1995/) takes just
three mirror image measurements from [Tables 1 and 2](https://static1.squarespace.com/static/60ff042edef05f26144ba60c/t/611d55f0ffda7c540b01eecc/1629312497307/Measurement%2Bof%2BThermal%2BConductivity%2Band%2BSpecific%2BHeat%2Bof%2BLead%2BFree%2BSolder_IEMT_95.pdf#page=10).
The solid point gives a diffusivity of 2.96 × 10⁻⁵ m²/s from `k/(ρc)`,
consistent with Table 1. The printed conductivity fit in Eq. 11 gives a
different value at 33.8 °C. Neither the fit nor the separate calorimeter
reading enters this card. No interpolation or phase crossing is supported.

| State | Temperature, °C | k, W/(m·K) | Volume heat capacity, MJ/(m³·K) | Back face rise at 3 s, K |
| --- | ---: | ---: | ---: | ---: |
| Solid | 33.8 | 54.7 | 1.85 | 0.24141 |
| Liquid | 194.7 | 26.4 | 2.30 | 0.19186 |
| Liquid | 203.4 | 25.8 | 2.32 | 0.19009 |

The final column is a prediction for the [2 mm coupon](../examples/system/thermal_coupon.json).
It receives 30 mW over a 10 mm square face. The other faces are insulated.
Each [lookup](../examples/material-discovery/solder-sn63pb37-lloyd-1995.json)
sets the initial temperature and two fixed properties. The melt is treated
as motionless. The comparison isolates diffusion and omits container losses,
flow, latent heat and aging. These volume measurements supply no density for
converting them to the mass heat capacity used in the reflow example.

### Steady shear creep in Sn63Pb37 joints

The [Mei, Holder and Vander Plas data](../data/matdb/seed-v1/solder-sn63pb37-shear-creep-mei1996/)
record 13 approximate marker positions from [Fig. 6(a)](https://shiftleft.com/mirrors/www.hpl.hp.com/hpjournal/96aug/aug96a10.pdf#page=6).
These are shear tests on nine joints between copper plates. The plot and
text disagree on the room temperature, and Fig. 4 and the text give
different joint heights. The pack omits that temperature series and leaves
the gap unspecified. The source file documents the logarithmic scales,
rounding and marker selection.

| Temperature | Shear stress (MPa), in order | Approximate steady shear rate (s⁻¹), in the same order |
| --- | --- | --- |
| 65 °C | 1.61, 2.41, 3.68, 5.39, 8.43, 12.5 | 1.3e−7, 5.6e−7, 2.3e−6, 1.0e−5, 6.1e−5, 5.4e−4 |
| 90 °C | 0.772, 1.17, 1.71, 2.63, 3.97, 5.85, 8.78 | 6.9e−8, 2.8e−7, 1.1e−6, 4.7e−6, 2.1e−5, 1.1e−4, 9.0e−4 |

In Observatory, choose **Materials**, search for `Sn63 Mei` and check the
[example request](../examples/material-discovery/solder-sn63pb37-shear-creep-mei1996.json).
At 65 °C and 5.39 MPa the rate is about 1.0e−5 s⁻¹. Holding that steady
rate for 100 s gives a shear strain of 0.001. For an assumed 0.2 mm gap
and 1 mm² area the corresponding slip is 0.2 µm and dissipated work is
1.078 µJ. Changing only the temperature to 90 °C leaves the measured
pairs. Select 1.71 MPa as well to get 1.1e−6 s⁻¹. Neither interpolation
nor a prediction of primary creep or rupture time is supported.

To compute the hold from the selected observation, choose **Calculate
creep** or run these commands with a new pack filename.

```sh
id=solder-sn63pb37-shear-creep-mei1996
frankensim material compile "data/matdb/seed-v1/$id" "$id.fsmatpk"
frankensim --json material creep "examples/material-discovery/$id.json" "$id.fsmatpk" 0.2mm '1mm^2' 100s
```

For SAC305, set `id` to `solder-sac305-shear-creep-hsu2013` or
`solder-sac305-tensile-creep-hsu2013`. Preserve the table's stress, load
and specimen number together. The imposed stress is the tabulated one.
The area changes the modeled force and work, independent of the test load.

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

### Flexible PVC and polyethylene films

The [K70 film pack](../data/matdb/seed-v1/pvc-k70-deht-dehf-matos-2019/)
keeps the five blends in [Matos et al., Tables 1–2](https://doi.org/10.3390/ma12142336)
as separate states at 25 °C. Each contains 55 parts of plasticizer by
mass per 100 of resin. Use **Materials** in Observatory to try 45 parts
DEHT and 10 parts DEHF. Changing just one amount requests an unmeasured
blend. The 2 mm molded strips have no reported cut direction. The
crosshead speed is known, the gauge length and true strain rate are not.

[Pull and release](../examples/system/pvc_films.json) uses the five initial
moduli as fixed spring inputs. For this illustration the whole 50 mm
specimen is active, with a 10 × 2 mm cross section. Axial stiffness is
Young's modulus times area divided by active length. At 10 mm/min the
grips move 0.1 mm in 0.6 s. The work supplied to PVC1 through PVC5 is
17.92, 16.40, 15.16, 15.44 and 17.38 µJ. The linear model gives all
this energy back on unloading. It describes neither failure nor damping.

`scripts/e2e/material_sources.sh --store polyolefins --run` covers a
separate set of thermal measurements. The [2420E02 LDPE](../data/matdb/seed-v1/ldpe-2420e02-abbasgholi2022/)
and [22B02 LLDPE](../data/matdb/seed-v1/lldpe-22b02-abbasgholi2022/)
films have thermal diffusivities of 0.192 and 0.219 mm²/s respectively.
[Abbasgholi-NA et al.](https://doi.org/10.3390/polym14132707) derive the
conductivities using measurements at different temperatures. The
[NIST cable data](../data/matdb/seed-v1/pvc-cable-insulation-nist-sp1013-1/)
do not identify the PVC layer or its plasticizer. The cable conductivity
curve and the FSRI wall measurements cannot supply thermal properties
for the five K70 blends.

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

### Adhesive and sealant layers

The [adhesive heat example](../examples/assemblies/adhesive_heat.fsim)
uses three separate material packs. Each part is a 20 mm square bulk
layer 0.5 mm thick. For a steady 1 K difference, the heat rate in watts
is 0.8 times the numerical conductivity in W/(m K).

| Product | Accepted state | Conductivity (W/(m K)) | Heat rate (W) |
| --- | --- | ---: | ---: |
| [3M 2216 B/A Gray](../data/matdb/seed-v1/3m-2216-gray-cured-2024/) | 2 volumes of base per 3 of accelerator, unspecified cure history and test temperature | 0.3943 | 0.31544 |
| [Momentive RTV167](../data/matdb/seed-v1/momentive-rtv167-seven-day-cure-2021/) | One-part gray silicone, seven days at 25 °C and 50% RH | 0.2092 | 0.16736 |
| [MG Chemicals 8329TCF](../data/matdb/seed-v1/mg-chemicals-8329tcf-cured-2018/) | Equal volumes, 24 h at 22 °C, ambient conditioning, tested at 25 °C | 1.0 | 0.8 |

[Momentive, pp. 2–3](https://www.momentive.com/content/dam/momentive/en-us/products/tds/snapsil/snapsil-rtv160-and-rtv167-adhesive-sealants-tds.pdf)
gives a non-routine thermal reference without test temperature. The pack
uses the thermochemical calorie. Its expansion and ultimate tensile data
do not establish a viscoelastic law. Only the uncured paste has a reported
specific gravity. The [MG Chemicals sheet, pp. 3–5](https://mgchemicals.com/downloads/tds/tds-8329tcf-2parts.pdf)
separates the cured density from the liquid mixture. The pack keeps the
25 °C transport measurements and separate tensile measurements. It omits
the conflicting unit pairs for expansion and the higher temperature rows.
Ambient conditioning humidity is unknown.

The two nominal reference values are used as constant engineering inputs
around 25 °C. This comparison neglects contact resistance and the adherends.
It provides no adhesion, strength or lifetime prediction for a joint.
`scripts/e2e/material_sources.sh --store adhesives --run` exercises separate
EA 9394, Araldite 2011, silicone DMA and interface data. Those measurements
do not transfer to these layers.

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

## 2026-12-25 asphalt binder and pavement-mixture state increment (B12)

Added **7 non-pooled primary-source profiles / 253 compiled claims** under
`data/matdb/seed-v1/` (registered in `data/matdb/SOURCES.tsv`, all verified
`CC-BY-4.0` or `US-Public-Domain`), keeping pure asphalt binder strictly
separate from aggregate/binder pavement mixtures and explicitly separating
thermo-oxidative aging, air voids, compaction method, aggregate gradation,
slab measurement zone, and moisture conditioning:

| Source pack | Material state | License | Claims | Key state axes & scope |
| --- | --- | --- | ---: | --- |
| `asphalt-binder-pg58s28-orozco2025` | Unmodified Superpave PG 58S-28 pure binder (Orozco et al. *Materials* 2025) | CC-BY-4.0 | 130 | 3 separate aging states (`unaged`, `RTFO+20 h PAV`, `RTFO+40 h PAV`); ASTM D70 density (`1026.3 kg/m^3` at 25 °C unaged only); WLF (`T_ref=295.15 K`, strictly `[248.15, 355.15] K`) & 2S2P1D; bounded 12-branch Prony lowerings (`[0, 82] °C`, `[0.1, 10] Hz`) with explicit fit (`validation-split-held-out=0`) vs held-out (`1`) splits; independent Table 3 AASHTO T 315 DSR, T 313 BBR, T 316 BRV |
| `asphalt-binder-petroleum-nbs-mp97-thermal` | Pure petroleum asphalt & pure bitumen thermal references (Cragoe 1929, NBS MP 97) | US-Public-Domain | 6 | `source-nbs-mp97-specimen=1` Table 12 `cp(T)` (`255.372..422.039 K`), Table 18 enthalpy, Table 1 thermal expansion, `rho=1041.2 kg/m^3` kept strictly separate from `source-jacob1926-bitumen=1` Table 10 `k(T)` (`293.15..353.15 K`) & `rho=1050 kg/m^3` |
| `asphalt-mixture-ac16-base-zhang2025` | AC-16 neat base asphalt mixture BM (Zhang et al. *Polymers* 2025) | CC-BY-4.0 | 48 | 16 mm NMAS, Panjin 90# neat binder, OAC 4.91%, Marshall design, `Va=4.10%`, `VMA=13.72%`, `VFA=70.1%`, `rho=2430 kg/m^3`; WLF (`T_ref=298.15 K`, `[253.15, 333.15] K`, `[0.1, 25] Hz`), GSM, 15-branch Prony (`Ee=34.1 MPa`, angular `w=2*pi*f_r`), glassy compliance `Dg` |
| `asphalt-mixture-ac16-sbs-zhang2025` | AC-16 SBS-modified mixture SMM (Zhang et al. *Polymers* 2025) | CC-BY-4.0 | 48 | 4% SBS-modified binder, OAC 5.30%, `Va=4.10%`, `rho=2432 kg/m^3`; distinct WLF (`C1=18.6, C2=189.3 K`) and 15-branch Prony (`Ee=98.4 MPa`) |
| `asphalt-mixture-acb16-limestone-gorszczyk2026` | AC_B 16 mm limestone binding course (Górszczyk & Malicki *Materials* 2026) | CC-BY-4.0 | 9 | 50/70 bitumen 4.81%, Marshall 2x50, `VV=4.0%`, `rho=2397 kg/m^3`, moisture `1.4%`; simultaneous MTPS `k=2.001 W/(m K)`, `cv=1.801 MJ/(m^3 K)`, `cp=751.356 J/(kg K)`, `a=1.110e-6 m^2/s` at central zone (`slab-zone-central=1`) separated from 17%-biased edge zone (`0`) |
| `asphalt-mixture-hma-neat-doruk2026` | Neat dense-graded HMA control (Doruk et al. *Polymers* 2026) | CC-BY-4.0 | 2 | 6.0% pen-52 bitumen, Marshall compacted, `Va=4.44%`, dry; `k(T)` over `[293.15, 313.15] K` with no `cp` (supports steady conduction; refuses transient storage) |
| `asphalt-mixture-wma12p5-moisture-ohm2026` | 12.5 mm dense control mixture moisture & compaction states (Ohm et al. *Polymers* 2026) | CC-BY-4.0 | 10 | Gyratory (`600 kPa`, `Va=7.0%`, short-term aged 2 h @ 135 °C) Dry vs AASHTO T 283 Wet ITS & TSR across standard (`TSR=0.803`) vs poor (`TSR=0.691`) aggregate gradation, plus field cores (`Va=4.2%`, `2421 kg/m^3` vs `Va=7.1%`, `2356 kg/m^3`) |

`scripts/e2e/material_sources.sh --store asphalt --run` (backed by
`crates/fs-matdb-store/tests/asphalt_pavement_b12.rs`, 5 tests) compiles all 7
packs through `xtask matdb-pack`, seals and reopens a persistent FrankenSQLite
`MaterialStore`, verifies SQL `discover()` separation of binder vs mixture and
volumetric vs viscoelastic axes, binds and executes `ResolvedPronyReference`,
`GeneralizedMaxwell`, `TemperatureShift::WilliamsLandelFerry`, and 3-D
non-isothermal `TensorProny::advance_temperature_ramp` (confirming angular
`w = 2*pi*f_r` vs cyclic convention, fit vs held-out splits, >1,000x mixture vs
binder stiffness contrast, First-Law closure, bitwise replay, WLF/strain
refusals, and cancellation), and executes `fs_thermal::building_envelope`
steady (3-layer composite pavement across a 12x binder/mixture conductivity
jump) and SDIRK2 transient solves (both `VolumetricCapacity` and
`DensityTimesSpecificHeat` paths, deterministic replay, cancellation, and
explicit transient refusals on heat-capacity-free Doruk HMA and specimen-mismatched
Jacob bitumen).

Limits: these seven packs do not pool binder thermal and binder viscoelastic
specimens, do not claim a single universal asphalt modulus, and provide no
universal pavement fatigue, rutting, moisture-transport, or service-life
prediction. Pure PG 58S-28 binder has zero static shear modulus (`G_00 = 0`);
its `prony-equilibrium-modulus` carries a documented `1e-6 * |G*(w_lo)|` solid
floor solely for finite-band Prony admission and is invalid at DC.

## 2026-12-25 compliant elastomers increment: neoprene (CR), NBR Prony, and SBR (P10)

Added **6 non-pooled primary-source profiles / 101 compiled claims** under
`data/matdb/seed-v1/` (registered in `data/matdb/SOURCES.tsv`, all verified
`CC-BY-4.0`), completing P10 coverage across all five compliant elastomer
families (**NBR**, **NR**, **SBR**, **neoprene/CR**, and **TPU**) while keeping
compound formulations, Shore A grades, filler loadings, and chemical sorption
compatibility strictly separated:

| Source pack | Material state | License | Claims | Key state axes & scope |
| --- | --- | --- | ---: | --- |
| `chloroprene-cr45-grzadziela2026` | Neoprene / chloroprene (CR) 45 ShA Propolimer TA2030-14M6X18 mount (Grządziela & Kluczyk *Materials* 2026) | CC-BY-4.0 | 19 | Regularized 2-branch Prony (`E_inf=4.93, E1=1.51, E2=0.47 MPa`, `tau=0.04, 0.4 s`, `g=6.32 mm`, RMS 2.2%), mount stiffnesses (`31.2, 9.5, 3.0 N/mm`), measured 0.5 Hz new (`K'=32.5 N/mm, eta=0.081, Ks=30.8 +/- 2.6 N/mm`), 4 Hz `1e5`-cycle (`31.5 N/mm, eta=0.103`), cycle-softening params |
| `chloroprene-cr60-grzadziela2026` | Neoprene / chloroprene (CR) 60 ShA Propolimer TA2030-14M6X18 mount (Grządziela & Kluczyk *Materials* 2026) | CC-BY-4.0 | 19 | Strictly separate 60 ShA grade: 2-branch Prony (`E_inf=8.13, E1=2.26, E2=1.29 MPa`, `tau=0.04, 0.4 s`, RMS 6.3%), measured 0.5 Hz new (`K'=60.2 N/mm, eta=0.096, Ks=64.5 +/- 2.6 N/mm`), 4 Hz `1e5`-cycle (`54.3 N/mm, eta=0.112`) |
| `nbr-45sha-grzadziela2026` | Nitrile rubber (NBR) 45 ShA Propolimer TA2030-14M6X18 mount (Grządziela & Kluczyk *Materials* 2026) | CC-BY-4.0 | 19 | 2-branch Prony (`E_inf=5.08, E1=2.80, E2=1.20 MPa`, `tau=0.04, 0.4 s`, RMS 2.8%), 0.5 Hz new (`K'=37.9 N/mm, eta=0.156, Ks=34.6 +/- 0.1 N/mm`), 4 Hz `1e5`-cycle (`38.0 N/mm, eta=0.152`); kept strictly separate from Parker N0674 O-ring and NASA N0602-001 JP-8 fuel sorption |
| `sbr-ker1500-gaca2025` | Synthos KER 1500 SBR sulfur vulcanizate, unfilled vs 5 phr N-550 CB (Gaca & Lipińska *Polymers* 2025) | CC-BY-4.0 | 25 | `filler-cb-phr` in `{0, 5}`: 25 °C / 10 rad/s LVR shear moduli (`G'=116.99 vs 372.86 kPa`, `G''=13.14 vs 47.54 kPa`, `G*=117.73 vs 375.87 kPa`), Payne drops `Delta G*(5%,20%,50%)` & cycle LVR drop, 1800 s 5%-shear residual stress (`49 vs 2269 Pa`), 1 Hz `Tg` (`233.35 vs 234.25 K`) & `tan delta` |
| `sbr-ssbr-tdae-pierige2026` | Pirelli TDAE-extended solution SBR, 45 phr CB (`vREF`) vs CB-free (`vREF_CF`) (Pierigé et al. *ACS Polymers Au* 2026) | CC-BY-4.0 | 9 | `filler-cb-phr` in `{0, 45}`: ISO 37:2017 tensile curves at 298 K / 500 mm/min (`10..300%` CB-filled, `10..200%` CB-free), `TS_b` (`19.87 vs 1.56 MPa`), `E_b` (`445% vs 263%`), `DSC Tg` (`250.9 K`) & `DMA Tg` (`259.7 K`) |
| `nr50-sbr50-compound-mujalrosas2026` | Virgin NR50/SBR50 + 30 phr SiO2 + 30 phr CB (`0GTRNRSBR`) (Mujal-Rosas et al. *Polymers* 2026) | CC-BY-4.0 | 10 | Co-measured `E=2.01 +/- 0.26 MPa`, `UTS=18.7 +/- 1.65 MPa`, `E_b=1051 +/- 113%`, Shore A `49.2 +/- 0.6`, `rho=1047 +/- 20 kg/m^3` (SDs retained as separate scatter claims) |

`scripts/e2e/material_sources.sh --store elastomers --run` (backed by
`crates/fs-matdb-store/tests/compliant_elastomers_tpu_p10.rs`, 4 tests) compiles
all 13 P10 compliant-elastomer packs (7 prior NR/NBR/TPU + 6 new CR/NBR/SBR)
through `xtask matdb-pack`, persists and reopens a FrankenSQLite
`MaterialStore`, verifies SQL `discover()` separation across compounds and
states, drives **TPU**, **neoprene (CR 45 & CR 60 ShA)**, and **NBR 45 ShA**
through `ResolvedPronyReference` -> `fs_contact::elastomer_contact::CompliantElastomerPad`
(unilateral loading, relaxation hold, exact viscoelastic lift-off, stress-free
recovery, First-Law energy balance, harmonic `K'(f), eta(f)` vs held-out
measured mount stiffness/loss factor, bitwise replay, and missing tangential
interface refusal), evaluates **SBR** (`sbr-ssbr-tdae-pierige2026`) in
`fs_material::hyper::Hyperelastic` (`MooneyRivlin` / `NeoHookean`) with explicit
uniaxial-only vs uniaxial+equibiaxial loading-mode identifiability conditioning,
held-out large-strain check, Payne/relaxation reinforcement (`sbr-ker1500-gaca2025`),
`nr50-sbr50-compound-mujalrosas2026` co-measured elastic/density plate modes,
NR50/NR60 cyclic hysteresis & NIST NR gum steady conduction vs missing-`Cp`
transient refusal.

Limits: the Grządziela & Kluczyk (2026) Prony moduli are effective bonded-mount
values (`E = k / g`, `g = 6.32 mm`, ambient ~21 °C, internal temperature
unmeasured), not intrinsic small-strain material moduli; uniaxial SBR tension
data alone cannot uniquely separate `C10` and `C01` without biaxial/shear data
(explicitly demonstrated by the loading-mode Fisher-matrix conditioning test);
no compound families or filler loadings are pooled.

## 2026-12-25 mild-steel primary coupon increment (M04), neat cotton/polyester woven fabrics (A07), and shared E2E runner wiring (M04, A07, A08, B02, P12)

Added **7 non-pooled primary-source profiles / 72 compiled claims** under
`data/matdb/seed-v1/` (registered in `data/matdb/SOURCES.tsv`, all verified
`CC-BY-4.0` or `CC-BY-3.0`):

### M04 mild and structural carbon steels (`--store mild_steels`)

| Source pack | Material state | License | Claims | Key state axes & scope |
| --- | --- | --- | ---: | --- |
| `steel-a36-plate-12mm-ribeiro2023` | 12 mm ASTM A36 structural plate, BAMESA lot `24474172FG`, cert `86.DO.01.22.A2` (Ribeiro et al. *Materials* 2023) | CC-BY-4.0 | 12 | `source-strength-basis` strictly separates ASTM A36 code minima (`250/400 MPa`, basis=1), mill certificate (`321/434 MPa, elong 0.340`, basis=2), n=4 lab coupons (`397.9/440.9 MPa, CoV 2.05%/4.73%`, basis=3, `50 mm` gauge, `0.05 mm/min`), and calibrated trilinear hardening model (`E0=199.9 GPa, Ep=E0/642, Eh=E0/10000`, `engineering-reference-model=1`) |
| `steel-a36-plate-9p5mm-cte-arbogast2020` | 9.5 mm ASTM A36 baseplate, unwelded region (Arbogast et al. ORNL *Materials* 2020) | CC-BY-4.0 | 7 | `source-measurement-method` separates Q400 TMA (`313.15..423.15 K`: isotropic mean `12.27 +/- 0.58 ppm/K`, directional X `12.065`, Y `12.815`, Z `11.935 ppm/K`) from Vishay WK-00 strain gauges SG5/SG6 (`313.15..433.15 K`: `11.385 ppm/K`, `Delta eps = 1.22038e-3`) |
| `steel-1018-cold-drawn-bar-badaruddin2020` | Uncoated commercial cold-drawn AISI 1018 round bar, `Ø10 mm` -> `Ø5 mm` gauge (Badaruddin et al. *IOP Conf. Ser. MSE* 2020) | CC-BY-3.0 | 14 | ASTM E8M monotonic tension (`mode=1`: `E=210.70 GPa`, `YS0.2=545 MPa`, `UTS=608 MPa`, `elong=8.64%`), ASTM E606 `R=-1` `0.005 s^-1` LCF half-life tables (`amp=0.003/0.005/0.007`), and Basquin/Coffin-Manson fitted parameters (`fitted=1`) |

`scripts/e2e/material_sources.sh --store mild_steels --run` (backed by
`crates/fs-matdb-store/tests/mild_steels_m04.rs`, 5 tests) exercises the original seven M04
packs through `xtask matdb-pack` -> reopened FrankenSQLite `MaterialStore` ->
`fs_plate` DKT FEM, `fs_thermal::building_envelope` steady Kirchhoff and SDIRK2
transient diffusion, and `fs_material::plastic::{J2Plasticity, UniaxialJ2}`
(isotropic and mixed Bauschinger hardening with First-Law energy closure,
specification-vs-certificate-vs-coupon separation, ORNL vs NIST CTE cross-check,
and out-of-domain/missing-density refusals).

For free axial expansion, `steel-1018-cold-drawn-12mm-expansion-badaruddin2020`
uses a separate 12 mm cold-drawn bar heated at 10 K/min under zero force.
Query `mean-axial-expansion-coefficient` from 298.15 K to 673.15, 923.15 or
1073.15 K. Multiply by the temperature rise to recover the change in mean
engineering strain. Each value applies to its whole interval on heating.
The three coefficients derive from [Badaruddin et al., Table 3](https://doi.org/10.1016/j.conbuildmat.2019.117193).
The 10 mm fatigue bar and the supplier guide remain separate.

### A07 neat cotton and polyester woven fabrics (`--store soft_sheets`)

| Source pack | Material state | License | Claims | Key state axes & scope |
| --- | --- | --- | ---: | --- |
| `cotton-woven-fast-rudolf2021` | 100% cotton woven fabric, CSIRO FAST characterization (Rudolf et al. *Materials* 2021) | CC-BY-4.0 | 7 | `areal-density=0.15494 kg/m^2`, FAST surface thickness `ST=0.151 mm` (distinct from total thickness), orthotropic `bending-rigidity` (`19.08` warp vs `7.46 uN*m` weft), FAST-3 `E100` (`0.93%` vs `5.60%` at `98.0665 N/m`), `in-plane-shear-rigidity=189.23 N/m`, `source-moisture-known=0` |
| `cotton-plain-woven-kes-dong2019` | Untreated bleached 100% cotton plain weave control `CF` (Dong et al. *Polymers* 2019) | CC-BY-4.0 | 12 | Conditioned `293.15 K / 65% RH`: `areal-density=0.106 kg/m^2`, KES-FB2 `B` (`6.1488` warp vs `3.4127 uN*m` weft) and cyclic hysteresis `2HB` (`7.2667e-4` vs `3.9717e-4 N`), KES-FB4 `MIU`/`SMD`, Instron breaking force (`590.13 N`, `10.24%` at `200 mm`, `100 mm/min`), air permeability (`0.2358 m/s`) |
| `polyester-woven-high-tenacity-elfeky2024` | Uncoated 100% high-tenacity multifilament polyester woven Plain 1/1 (`BS1`) & Twill 2/2 (`BS2`) (El-Feky et al. *Sci. Rep.* 2024) | CC-BY-4.0 | 14 | `weave-structure` separates Plain (`0.70 mm, 0.455 kg/m^2, air 0.1273 m/s, elong 15%/11%`) from Twill (`0.46 mm, 0.354 kg/m^2, air 0.2056 m/s, elong 13%/10%`) with warp `39.2266 MPa` vs weft `35.30394 MPa`; single-yarn tenacities kept separate from woven sheet claims |
| `polyester-plain-woven-cft-saravanja2024` | CFT standard bleached 100% polyester plain weave (`156 g/m^2, 0.35 mm, 27.7x20/cm`) (Šaravanja et al. *Polymers* 2024) | CC-BY-4.0 | 6 | Warp tension (`200 mm` gauge, `5-7 N` preload) tabulated across `wash-cycles in {0, 10}` and ISO 4892-2 UV aging `0..468000 s` (`58.46 -> 40.59 MPa`, `-30.56%`) |

`scripts/e2e/material_sources.sh --store soft_sheets --run` (backed by
`crates/fs-matdb-store/tests/soft_sheets_felt_leather_a07.rs`, 5 tests) exercises
all 11 A07 packs across all four systems (**cotton**, **polyester**, **felt**,
and **leather**): `fs_plate` orthotropic DKT FEM & Peirce cantilever bending
length & KES-FB2 `2HB` hysteretic dissipation on cotton, weave-structure and
UV/wash tensile capacity on polyester, `ResolvedPronyReference::tensile_hold` on
withheld Permair S5 leather, wool/hammer felt compression/impact hysteresis, and
NIST glass-fabric/polyester anisotropic steady conduction.

### Shared E2E runner wiring for A08, B02, and P12

Wired the existing full-stack `MaterialStore` E2E suites into
`scripts/e2e/material_sources.sh` and verified each offline with live `--run`
receipts:
- `--store pcb` runs three [board tests](../crates/fs-matdb-store/tests/pcb_electrothermal_a08.rs).
  The series circuit uses annealed IACS copper and SAC305 over a bond layer
  and G-10CR. Separate cases exercise an ordered OFHC copper contact,
  stackup homogenization and refusals for excess temperature, reversed
  interfaces and incompatible constructions.
- `--store glass` (`crates/fs-matdb-store/tests/glass_optics_fracture_b02.rs`, 2 tests: Borofloat 33 chromatic dispersion, Pilkington/Borofloat plate flexure vs Veer 2008 6-population treatment-specific fracture statistics, nonlinear Kirchhoff conduction, and thermal-shock contrast)
- `--store rubber_contact` (`xtask/tests/rubber_contact_p12.rs`, 4 tests: Smooth-Sil 950 & Keltan 2450 unilateral viscoelastic contact/lift-off/recovery, ordered Rouleau WLF shear & Sandeep glass-rubber impact interfaces, and swapped-counterface/OOD refusals)

Limits: `steel-a36-plate-12mm-ribeiro2023`, `steel-a36-plate-9p5mm-cte-arbogast2020`,
and `steel-1018-cold-drawn-bar-badaruddin2020` remain distinct source specimens
and are never pooled with supplier reference guides or NIST NCSTAR 1-3; cotton
2-D DKT plate modal tests declare an explicit decoupled-yarn twisting closure
(`D12=0, D33=0.25*sqrt(B_warp*B_weft)`) alongside closure-free 1-D Peirce
cantilever lengths; and polyester woven bending rigidity was not reported in
El-Feky (2024) or Šaravanja (2024) and is explicitly refused if queried.

## M08 brass, phosphor-bronze, C93200 bearing-bronze, and bearing interfaces (`frankensim-7sga6.1.8`)

Added 6 non-pooled primary-source packs (65 compiled claims) to complete bulk
thermomechanical profiles across **UNS C26000** (cartridge brass), **UNS C28000**
(Muntz metal), **UNS C51000** (5% Grade A phosphor bronze), and **UNS C93200**
(SAE 660 high-leaded tin bearing bronze), alongside ordered MR17 dry and
starved-lubrication bearing-bronze counterface interfaces (keeping separate
damped-response packs unpooled and refusing friction/wear queries on bulk bronze
alone):

- `brass-c26000-cuzn30-dki-reference` (DKI *Werkstoff-Datenblatt CuZn30 / CW505L*, Stand 2005; 20 claims): `rho=8550 kg/m^3`, solidus/liquidus, `k(T)` (`73..473 K`), `Cp(293 K)=377 J/(kg K)` + mean `Cp` (`20..500 C`), instantaneous & mean `CTE`, annealed `E(T)` (`293..773 K`), annealed vs cold-formed `rho_e`, and DIN EN 1652 `R270`/`R350` tempers.
- `brass-c28000-cuzn40-dki-i5-reference` (DKI *Informationsdruck i.5* Ausklapptabelle pp. 26–28; 15 claims): `rho=8400 kg/m^3`, solidus/liquidus, `k=117 W/(m K)`, `sigma_e=15.0 MS/m`, `CTE (20-200 C)=20.3e-6 K^-1`, independent `E=102 GPa` and `G=37 GPa`, and DIN EN 1652 sheet / DIN EN 12163 rod mechanical bounds (omitting scalar `Cp` because §2.1.3 notes alpha+beta `Cp` rises above the `377-390 J/(kg K)` alpha-brass band).
- `phosphor-bronze-c51000-nist-mono177-thermal-elastic` (US Gov Public Domain, NIST Monograph 177 Ch. 20–21; 9 claims): Clark (1968) cold-drawn 85% C51000 `alpha(T)` curve (`20..293 K`, 20 knots to `16.99e-6 K^-1`), Smith (1931) `81.6` & Cook/Tallis (1941) `75.3 W/(m K)` measured `k(295 K)` plus Eq. (21-10) nominal fit (`65.91 +/- 6.9 W/(m K)`), Eq. (20-2) annealed dynamic `G(295 K)` (`42.865 +/- 2.78 GPa`) + measured `45.3 GPa`, and Eq. (21-8) Debye isochoric `Cv` (`4/77/295 K`, explicitly distinct from isobaric `Cp`).
- `bronze-c93200-cusn7zn4pb7-dki-reference` (DKI *Werkstoff-Datenblatt CuSn7Zn4Pb7-C / CC493K / UNS C93200*, Stand 2005; 19 claims): `rho=8830 kg/m^3`, solidus/liquidus, `k(T)` (`293..573 K`: `64..92 W/(m K)`), `Cp(T)` (`293..473 K`: `380..400 J/(kg K)`), mean `CTE` (`20..100..500 C`: `18.0..19.5e-6 K^-1`), `E(T)` (`223..573 K`: `107..85 GPa`), `rho_e(T)`, and separate sand-cast (`GS`) vs continuous/centrifugal-cast (`GC/GZ`) DIN EN 1982 strength minima.
- `kowalski-2025-engjl250-gbz12-bronze-dry-interface` & `kowalski-2025-engjl250-gbz12-bronze-gl5-oil-interface` (`CC-BY-4.0`, PMC12299352, Kowalski et al. *Materials* 2025; 1 claim each): ordered `EN-GJL-250` gray cast iron ring vs `GBZ12 (CuSn12)` tin bearing bronze block at `120 N, 0.5 m/s` (`n=3` replicates: dry `mu = 0.186 +/- 0.0141` vs starved Hipospec GL-5 75A/90 gear oil `mu = 0.0643 +/- 0.0023`).

`scripts/e2e/material_sources.sh --store brass_bronze --run` (backed by
`crates/fs-matdb-store/tests/brass_bronze_m08.rs`) exercises all 18 M08 packs
(6 new + 12 existing bulk, damped, and ordered bearing/brass interfaces) through
persistent FrankenSQLite reopen/discovery, `fs_plate` isotropic DKT bending/modal
eigenfrequencies, `fs_thermal::building_envelope` steady nonlinear Kirchhoff
conduction and SDIRK2 transient diffusion, differential thermal bushing
expansion, separate damped-response preservation, ordered dry/oil bearing
interface dissipation, and strict refusal of friction/wear queries on bulk
C93200 bronze or missing `Cp` on C28000/C51000.

Limits: bulk C93200 bronze carries zero friction, wear-rate, or bearing-life
authority; Kowalski (2025) dry/GL-5 interfaces apply strictly to `EN-GJL-250` vs
`GBZ12 (CuSn12)` at `120 N, 0.5 m/s` (`Ra ~ 0.18 um`) and are never extrapolated
to other speeds, loads, full-film hydrodynamic regimes, or C93200; and
NIST Monograph 177 `Cv` is retained as isochoric heat capacity rather than
relabeled as measured isobaric `Cp`.
