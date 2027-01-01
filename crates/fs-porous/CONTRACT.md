# CONTRACT: fs-porous

## Purpose and layer

`fs-porous` is a Layer `L3` (`FLUX`) domain-general physics crate implementing a
conservative 1D Arbitrary Lagrangian-Eulerian (`[S]` solid-rung) deformable
multiphase reactive porous-media solver (`solver1d`), card-driven implicit stiff
condensed-phase and biological kinetics (`kinetics`), and an executable
`fs-ports::Component` adapter (`component::PorousBody1d`).

The crate models coupled heat conduction, capillary and expulsion-driven liquid
flow, Darcy and binary Fickian gas/vapor transport, oil imbibition, non-equilibrium
evaporation/condensation through `fs-thermochem` GAB moisture sorption isotherms,
piecewise `C^1`-regularized Chen-Heldman / Choi-Okos Ice Ih freezing and thawing,
volumetric mesh deformation (protein denaturation shrinkage, viscoelastic gas-pore
expansion/oven-spring with gelatinization setting, and +9% freezing ice expansion),
and internal stiff chemical/biological kinetics. Although motivated by commercial
cooking digital twins (pan searing, braising yield loss, deep-frying crust and oil
uptake, bread baking and cold-retarding, blast chilling, and insulated carrier
crispness loss), every formulation is domain-general porous-media physics equally
applicable to drying, curing, lyophilization, and thermal processing.

Layer compliance: `layer = "L3"`. Runtime dependencies are restricted strictly to
the Franken constellation (`fs-alloc`, `fs-qty`, `fs-math`, `fs-la`, `fs-sparse`,
`fs-solver`, `fs-exec`, `fs-ports`, `fs-matdb`, `fs-thermochem`, `fs-evidence`),
with zero external runtime crates and zero dependencies on `fs-couple` or
`fs-material`.

## Public types and semantics

- `PorousError`: typed refusal enum covering configuration/geometry errors,
  non-finite/non-positive inputs, thermodynamic/sorption/proximate failures,
  stream mass inconsistency, inventory depletion, solver non-convergence,
  isobaric-gauge bound violation, and `fs_exec::Cancelled` propagation.
- `kinetics`:
  - `KineticsPack`, `MaillardCard`, `ThermalDegradationCard`,
    `ProteinDenaturationCard`, `EggCoagulationCard`, `StarchKineticsCard`,
    `PectinCard`, `FermentationCard`, `MicrobialSafetyCard`, `GordonTaylorCard`,
    and `KineticsState` (`15` scalar extents/integrals per cell).
  - `integrate_kinetics_subcycled`: 2-stage L-stable Rosenbrock (`ROS2`) adaptive
    subcycler keeping stiff `10^6 s^-1` rates internal to the cell update so
    chemical stiffness never clamps `fs-system::limit_dt_s`.
  - `rosso_cardinal_factor`, `gordon_taylor_tg_k`, `crust_crispness_margin_k`,
    `pasteurization_step_s`, `from_card` loaders for `fs-matdb`
    `ConstitutiveModelCard` (`FSMODPK` `constitutive-v1`) cards.
  - Constitutional disclaimer tag `HACCP_PREOPERATIONAL_DISCLAIMER`
    (`"PreOperationalDesignScreen/NoRegulatoryCertification"`).
- `solver1d`:
  - `Geometry1d` (`Slab`, `Cylinder`, `Sphere`, `Shells`), `PorousMaterialSpec`,
    `CapillaryClosureSpec`, `AleDeformationSpec`, `BoundaryCondition1d`,
    `StepConfig1d`, `EnthalpyGaugeContract`, `PorousCellState`, `PorousState1d`,
    `StepReceipt1d`, `PorousSolver1d`.
  - `Geometry1d::Shells { radius_m, area_m2, volume_m3 }`: a closed body as nested
    similar shells, holding `V (r/R)^3` within coordinate `r` with shell faces of
    area `A (r/R)^2`. The body keeps its own outer surface `A` and volume `V`; `R`
    is its conduction length (a shape factor the caller chooses and documents).
    With a sphere's `A = 4 pi R^2` and `V = (4/3) pi R^3` it is that sphere in
    every geometric quantity the solver reads. The symmetry centre must be
    `Insulated`, as for `Cylinder` and `Sphere`.
  - `PorousSolver1d::with_krischer_anisotropy(f)` uses the card's series
    fraction `0 <= f <= 1` to mix conduction resistances at current phase
    volumes, `1/k = (1-f)/k_parallel + f/k_series` (*Physical Properties of
    Foods*, 2006, eq. 3.27). Pore vapour transport remains additive.
    Unconfigured presets keep their gas-dependent blend. This is a structural
    estimate, with no claim that the card factor was measured for a given crust.
  - `PorousCellState` stores conserved masses
    `(m_s, m_sugar, m_w, m_ice, m_v, m_a, m_o, m_co2, m_etoh_l, m_etoh_v)` [kg],
    total enthalpy `total_enthalpy_j` [J] on the single absolute
    `janaf-298.15K-formation` datum (including formation and condensed-phase
    reaction enthalpy `sum_r Delta_H_r * m_s * xi_r`), moving cell volume
    `volume_m3` [m^3], temperature `temperature_k` [K], derived porosity
    `phi in [0.02, 0.96]`, saturations `S_w + S_ice + S_o + S_g = 1`, and
    `KineticsState`.
  - 4-phase capillary/permeability closures:
    `S_open = max(1 - S_ice - S_o, 1e-4)`,
    `S_e = smooth_clamp((S_w - S_wr) / max(S_open - S_wr, 1e-4), 1e-4, 1 - 1e-4)`,
    regularized van Genuchten `P_c(S_e) = P_0 * (S_e^(-1/m) - 1)^(1/n)`,
    Corey `k_rw = S_e^3`, and true gas saturation permeability
    `k_rg(S_g) = smooth_clamp(S_g, 0, 1)^3`.
- `component`:
  - `PorousBody1dConfig`, `PorousBody1d`, `PorousBodyState`, `PROBE_COUNT = 12`.
  - Implements `fs_ports::component::Component` with `PortRole::FlowIn` storage
    ports: `surface_heat_outer` (and optional `surface_heat_inner` for slabs),
    `surface_gas_stream` (`kitchen_gas_v1`), optional `surface_liquid_stream`
    (`kitchen_liquid_v1`), optional `volumetric_heat` (`PortSpec::heat_field`,
    width `N`, cell-integrated Watts `Q_i = q'''_i * V_i`), and 12-wide
    `probes` (`SignalOut`).
  - Declares a self-contained literal `StateIdentityCharterV2`
    (`owner: "fs-porous::PorousBody1d"`, `state_family: "multiphase-ale-v1"`),
    `encode_state`, `decode_state`, `identity_words`, and elementally audited
    `carried_production` + `reaction_basis` for glucose fermentation
    (`C6H12O6 -> 2 C2H5OH + 2 CO2`).
- `solver3d` (`#[cfg(feature = "porous-3d")]`, `[F]` authority rung):
  - `Geometry3d` (`Axisymmetric2d`, `HexBox3d`, bounded to `<= 4,096` cells per
    RULE 1.1), `AnisotropicDeformationSpec`, `DeformationTensor3d`,
    `CurlingMetrics`, `BoundaryCondition3d`, `StepConfig3d`, `PorousState3d`,
    `StepReceipt3d`, `PorousSolver3d`.
  - Extends `KM1.1` Datta/Whitaker balances and anisotropic poro-viscoelastic
    fiber-shrinkage/curling deformation to 2D axisymmetric `(r, z)` and 3D
    structured hexahedral grids, reusing `kinetics.rs` point-by-point and
    `solver1d` cell thermodynamics with zero duplication.
  - `PorousBody3d` (`PorousBody3dConfig`, `PorousBody3dState`,
    `PROBE_COUNT_3D = 12`): implements BOTH `fs_ports::component::Component` and
    `fs_ports::component::StageResidual` (`unknowns`, `initial_guess`,
    `residual`, exact analytical `jvp_z`, exact transpose `vjp_z`, `accept`)
    with matrix-free `fs-solver::FgmresState` linear solves and a literal
    `StateIdentityCharterV2` (`owner: "fs-porous::PorousBody3d"`,
    `state_family: "multiphase-ale-3d-v1"`).
  - `CoupledPanPorous3dDriver` + `PanSubstrate3dConfig`/`PanSubstrate3dState`:
    monolithic matrix-free Krylov coupling of `PorousBody3d`'s `StageResidual`
    boundary trace (`bottom_heat_field`) to a 3D metallic cookware/pan substrate
    with zero dense `O(k^3)` tearing.
  - `extract_aspect_ratio_refusal_bands` (`AspectRatioBandConfig`,
    `ModelFormRefusalThresholds`, `AspectRatioDeltaSample`, `RefusalBandReport`):
    deterministic 3D-vs-1D model-form refusal-band extractor computing signed
    `(Delta_T_core, Delta_T_corner, Delta_E_browning, Delta_yield_ppm)` across
    `L/H in [1, 10]` for `KM9.3` publication into `kitchen-claims.json`.
- `adsorption_bed` (`frankensim-rc-1109-root-3gc12.9.7`):
  - `AdsorbateSpecies`, `AdsorptionBed`, `AdsorptionBedState`,
    `MAX_BED_SPECIES = 6`, reusing `PorousError`.
  - Zero-allocation `fs_ports::Component` v1 packed-bed competitive Langmuir +
    Van't Hoff + Linear-Driving-Force (LDF) column with `stream` (`FlowIn`,
    `carried = N - 1` + balance species) and `heat` (`FlowIn`) ports, exact
    gas+adsorbed total mass and per-species conservation, exothermic/endothermic
    isosteric adsorption enthalpy accounting (`numerical_loss_j = 0.0`),
    implicit-midpoint Newton solve (`O(dt^2)`), analytical IFT `PortTangent`
    (`jvp`/`vjp`), literal `StateIdentityCharterV2`
    (`owner: "fs-porous::adsorption_bed::AdsorptionBed"`,
    `state_family: "langmuir-ldf-bed-v1"`), and `fs_math::det` transcendentals.
  - Verified in `crates/fs-system/tests/process_owner_migration.rs`
    (`observed_order = 2.000291`, zero warm allocs, exact Langmuir equilibrium
    and 3-owner coupled process train).
- `transport_ladder` (`frankensim-ext-porous-capillary-biz5`, `e5.porous_capillary`):
  - **PO-15 type discipline:** distinct `IntrinsicPermeabilityM2`,
    `HydraulicConductivityMS`, `MembranePermeability`, and `MembranePermeance`
    types with zero silent conversions; crosswalks require validated
    `HydraulicCrosswalkReceipt` or `MembraneCrosswalkReceipt` binding
    thickness, fluid/gas mixture, `(T, p, RH)`, and test method.
  - **Anisotropic Darcy / Brinkman / Klinkenberg:** SPD `PermeabilityTensor2d`
    with exact `Q K Q^T` rotation, `LayeredAnisotropicSlab` arithmetic/harmonic
    homogenization, 2nd-order finite-volume `solve_brinkman_channel_fv`, and
    `evaluate_klinkenberg_slip` refusing free-molecular `Kn > 1.0`.
  - **PO-11 multicomponent Maxwell-Stefan (`solve_maxwell_stefan`):** explicit
    `DiffusionReferenceFrame` (`BarycentricMass` or `MolarAverage`), exact
    Gibbs-Duhem closure check, zero-sum flux constraint, `(N_s - 1)` reduced
    Onsager resistance/mobility Cholesky SPD proof, and optional Onsager-reciprocal
    Soret-Dufour coupling (`L_qq = lambda T^2`).
  - **Membrane breakthrough (`simulate_membrane_breakthrough`):** transient 1-D
    solution-diffusion solver with optional concentration-dependent sorption
    swelling and feed/permeate interface resistances, verified against the
    Daynes-Barrer time-lag and series-resistance oracles.
  - **Capillary & wetting ladder:** 3-phase `InterfaceSystemCard` (solid-liquid-gas
    system with advancing/receding hysteresis), `evaluate_young_laplace_equilibrium`
    explicitly tagged `WettingAuthority::LimitedEquilibriumOracle`, Cox-Voinov
    and MKT dynamic rungs, `evaluate_capillary_advance_recede_cycle` closing
    mass, capillary work, and surface free energy in three separate receipts,
    and van Genuchten/Mualem drainage-vs-imbibition retention hysteresis.
  - **Biot 1-D Terzaghi consolidation (`simulate_biot_consolidation_1d`):**
    conservative 2nd-order Crank-Nicolson poroelastic consolidation verified
    against the 200-term analytical Terzaghi Fourier series and exact drainage/
    storage balance.
  - Verified by `crates/fs-porous/tests/porous_capillary_e5.rs` and registered
    in `tests/e2e/new_domains/contributions/biz5/e5.toml`.

## Invariants

1. **Single absolute enthalpy datum & zero First-Law double-counting:** Every cell
   enthalpy `H_i` and every stream port (`kitchen_gas_v1`, `kitchen_liquid_v1`)
   uses `janaf-298.15K-formation` anchored to `fs-thermochem` liquid water
   formation enthalpy (`-285.830 kJ/mol` at `298.15 K, 1 bar`). Because `H_i`
   includes species formation enthalpy and condensed-phase reaction enthalpy
   `sum_r Delta_H_r * m_s * xi_r`, no reaction heat source is added to the total
   enthalpy PDE right-hand side; sensible heating/cooling emerges identically
   when inverting `H_i -> (T_i, m_ice_i)`.
2. **Exact discrete conservation (`G0`):** Internal face mass and enthalpy fluxes
   telescope identically across cell boundaries. Total mass defect, elemental
   stoichiometry defect (including 51.14% ethanol mass retention in yeast
   fermentation), and total enthalpy defect stay below `1e-11` relative across
   30% thermal shrinkage, 2.5x dough oven-spring, and deep freezing.
3. **Freezing volumetric expansion & gas positivity:** Ice Ih freezing expansion
   strain `eps_dot_freeze = (dm_ice/dt) * (1/rho_ice - 1/rho_w) / V_i` (+9.06%
   water-to-ice expansion) is included in `dV_i/dt`, preserving strictly positive
   gas saturation `S_g > 0` and porosity `phi in [0.02, 0.96]` across freezing.
   With `freezing_expansion_enabled == false` the mesh keeps its volume and ice
   takes the volume of the water it came from.
4. **Isobaric `[S]` enthalpy-gauge work bound:** `PorousSolver1d` explicitly
   declares `EnthalpyGaugeContract::IsobaricEnthalpyS` and reports on every step
   the audited non-isobaric work bound
   `sum_i (|P_g_i - P_atm| * |Delta_V_i| + V_i * |Delta_P_g_i|)` and its ratio to
   thermal energy scale, refusing if `strict_isobaric_bound` is exceeded.
5. **Gordon-Taylor wet-basis contract:** Crust glass-transition temperature
   `T_g(w_w)` always evaluates on wet-basis moisture mass fraction
   `w_w = X_w / (1 + X_w)`, never raw water activity `a_w`.
6. **Second-order spatial discretization (`G1`):** Harmonic-mean interior
   fluxes between nodes at the cells' volume centroids (`Geometry1d::node_coord_m`:
   the midpoint of a slab cell, 2/3 and 3/4 of the radius for a cylinder's and a
   sphere's centre cell), node-to-face boundary distances, and trapezoidal
   (theta = 1/2) time integration achieve order-2 spatial convergence across
   refinable `N = 8 -> 16 -> 32 -> 64` with verified axis liveness. On curved
   cells graded inward from a 0.25 mm face cell, under fully implicit
   (theta = 1) steps of 1 s, the centre cell at 12 cells crosses a fixed
   temperature within 1 % of the analytic sphere series, and of a 96-cell
   cylinder averaged over the same disc.

## Error model

All public constructors, card loaders, solver steps, and `Component` methods
return typed `Result<_, PorousError>` values without panicking on invalid input.
Invalid geometry (`N < 2`, non-positive dimensions), negative masses, non-positive
temperatures, `NaN`/`Inf` inputs, non-conserving kinetic parameters, inconsistent
stream mass rates, depleted inventories, and cancelled `Cx` contexts produce
explicit `PorousError` variants.

## Determinism class

**Cross-ISA bitwise deterministic** (`LIBM_DOCTRINE_CRATES` compliant): every
transcendental (`exp`, `expm1`, `ln`, `pow`, `tanh`, `sqrt`) routes exclusively
through `fs_math::det` with zero raw `.powi`/`.powf` or platform `libm` calls,
fixed-order cell loops, deterministic tridiagonal Thomas solves, and zero hash-map
iteration order dependence.

## Cancellation behavior

The implicit heat step is a Newton iteration that takes a full step only if the
residual falls, and halves it otherwise, so that a cell cannot jump back and
forth over a narrow melting range. With `constant_thermal_override` the energy
balance is solved without the formation enthalpies, whose size hid its last five
digits. `PorousBody1d` then offers the exact `PortTangent` (`jvp`/`vjp`) if the
body is rigid and inert and has no liquid stream
(`supports_exact_thermal_tangent`).

`PorousSolver1d::advance_step`, `integrate_kinetics_subcycled`, and
`PorousBody1d::propose` poll `cx.checkpoint()` at step entry, inside every
implicit Newton/Picard iteration, and at bounded kinetics subcycling intervals,
returning `Err(PorousError::Cancelled(err))` immediately on cancellation without
mutating accepted states.

## Unsafe boundary

`#![forbid(unsafe_code)]` at crate root. Zero `unsafe` blocks exist anywhere in
`fs-porous`.

## Feature flags

- `default = []`: full `[S]` 1D ALE solver, card-driven stiff kinetics, and
  `fs-ports::Component` adapter enabled unconditionally (zero 3D overhead in
  default 8-hour shift builds).
- `porous-3d = []`: opt-in `[F]` 2D axisymmetric & 3D hexahedral deformable
  porous authority solver (`solver3d`), `PorousBody3d` (`Component` +
  `StageResidual`), matrix-free Krylov 3D pan-substrate coupling, and 1D-vs-3D
  aspect-ratio model-form refusal-band extractor.

## Conformance tests

`crates/fs-porous/tests/porous_cooking_oracles.rs` (default features) verifies:
- `G0` mass, elemental (yeast `C6H12O6 -> 2 C2H5OH + 2 CO2` with 51.1% ethanol
  conservation), and enthalpy conservation `< 1e-11` across 30% meat shrinkage,
  2.5x dough oven-spring, and deep freezing (`S_g > 0` invariant).
- `G1` 1D Stefan freezing/thawing and Luikov coupled heat-mass drying benchmarks
  achieving order-2 spatial convergence across `N = 8 -> 16 -> 32 -> 64` with
  axis liveness; a constant-property sphere and cylinder on a graded 12-cell grid
  whose centre cell crosses a fixed temperature within 1 % of the analytic series
  (sphere) and of 96 cells averaged over the same disc (cylinder); and the
  volume-centroid node coordinates against composite parabolic quadrature.
- `G2`/`KQ2` culinary oracles: USDA FSIS Appendix A beef/poultry `P_{T_ref}^z`
  dwell tables, Datta/Farkas potato deep-frying crust/moisture/post-lift oil
  imbibition, Zhang/Datta bread-baking core-T and oven-spring, and insulated food
  carrier crust sog-out `Delta_T_crisp = T_g(w_w) - T_crust` collapse; and the CO2 a
  yeasted dough gives in 4.5 h at 30 C against the four doughs its yeast rate was
  taken from (Foods 2020, 9(8):1035).
- Baking dough: gas sits as bubbles in a wet matrix (`gas_in_bubbles`, Maxwell-Eucken
  twice), held within 15 % of the conductivity measured in proving dough from 15 % to
  60 % gas (Zuniga and Le-Bail 2009). A crust closes over the loaf as its outer 1.3 mm
  dries (`DriedCrustSpec::wheat_bread`): vapour then crosses that skin in series with the
  film at 0.0187 of still air's permeability (Hirte, Wageningen University 2011, measured
  at 25 C and assumed to keep that ratio to air when hot). Steam condensing on the loaf
  does not meet it. Neither number was taken from a baking loaf. Graded on one measured
  loaf in `fs-cli` (`tests/kitchen_recipe.rs`): it grows as measured, its middle is about
  a fifth late and it loses 13.2 % of its weight, not 8.9 % (`frankensim-vnvos`).
- Dough swells at the rate its gas overpressure drives against `swelling_viscosity_pa_s`:
  the exact law for bubbles in an incompressible liquid at the cell's own gas fraction,
  with dense dough's viscosity from creep tests (Matsushita and others 2019). Raw dough at
  18 % gas is 4.6 times stiffer than dough that is half gas. No claim: warm dough thinning
  before its starch swells, cell walls breaking, gas lost by a collapsing loaf.
- `crust_thickness_mm` counts outer cells below the dry threshold, or past 100 C with half
  their water gone; wet crumb at the boiling point is not crust.
- `fs-ports` `Component` conformance (`check_component`, multi-basis gas+liquid
  streams, `volumetric_heat` Watt-integrated `heat_field`, reactive
  `carried_production` + `audit_carried_reactions`, `StateIdentityCharterV2`
  snapshot roundtrip and identity sensitivity).
- Planted-negative boundary refusals (invalid geometry, `N < 2`, negative mass or
  temperature, `NaN` inputs, non-conserving kinetic parameters, cancelled `Cx`).

`crates/fs-porous/tests/porous_3d_authority.rs` (`required-features = ["porous-3d"]`) verifies:
- `G0` 3D mass and `janaf-298.15K-formation` enthalpy conservation `< 1e-10` on
  both rigid and anisotropically deforming 3D meshes (including freezing `+9%`
  expansion with `S_g > 0`).
- `G1` 1D-collapse equivalence (`< 1e-6` against `PorousSolver1d` under adiabatic
  side walls) plus order-2 spatial convergence with axis liveness on 2D/3D
  analytical separable diffusion/Luikov drying benchmarks.
- `PorousBody3d` `check_component` + `check_stage_residual` conformance (exact
  `jvp_z` FD agreement, exact `vjp_z` transpose identity, snapshot roundtrip) and
  monolithic matrix-free `fs-solver::FgmresState` coupling to a 3D metallic pan
  substrate.
- 2D axisymmetric cylinder conservation + anisotropic steak fiber curling metrics.
- 1D-vs-3D model-form refusal-band extraction across `L/H in [1, 10]` identifying
  corner over-browning escalation (`L/H < 3`) and thin-slab 1D validity, plus
  planted-negative grid, parameter, and cancellation refusals.

## No-claim boundaries

1. **1D `[S]` vs 2D/3D `[F]` geometry scope:** Default `[S]` (`solver1d`) models
   1D slab, cylindrical, and spherical symmetry only and refuses 3D corner/edge
   over-browning or anisotropic curling (`L/H < 3`). Opt-in `[F]` (`porous-3d`)
   quantifies structured 2D axisymmetric and 3D hexahedral corner/edge effects
   and small-curvature steak curling, but makes no claim on large-displacement
   contact lift-off nonlinear buckling or 3D electromagnetic standing-wave cavity
   hot spots (escalate EM cavities to `KM3.2`).
2. **Isobaric `[S]` enthalpy gauge:** Pressure-volume expansion work is bounded
   and audited per step (`isobaric_work_bound_j`), not integrated through a
   compressible acoustic or hydraulic boundary-work port; explosive puffing or
   high-Mach flashing lies outside `[S]` validity.
3. **Non-waivable HACCP no-claim (`PreOperationalDesignScreen / NoRegulatoryCertification`):**
   USDA FSIS `P_{T_ref}^z`, `Delta log10 N`, and FDA danger-zone outputs are
   strictly pre-operational engineering design proxies and never certify
   regulatory compliance or substitute for calibrated physical CFPM thermometry
   and statutory HACCP records.
4. **Sensory proxy boundary:** Maillard `Delta_E`, protein denaturation fractions,
   and Gordon-Taylor `Delta_T_crisp` are physical/chemical proxies, not direct
   claims of subjective diner hedonic score without empirical calibration.
