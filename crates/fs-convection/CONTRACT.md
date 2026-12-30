# CONTRACT: fs-convection

> Status: ACTIVE for bead `frankensim-extreal-program-f85xj.5.2`.

## Purpose and layer

`fs-convection` is the L3 low-cost heat-transfer correlation rung. It maps
declared dimensionless regime points to Nusselt numbers and typed convective
coefficients without letting a formula escape its model card, source,
validity box, or model-form discrepancy.

It is intentionally separate from `fs-matdb`: the material database owns
immutable data and no executable closures. It is also separate from
`fs-conduction`: the conduction solver consumes a Robin coefficient but does
not choose or evaluate a convection model.

Runtime dependencies are `fs-conduction`, `fs-evidence`, `fs-exec`, `fs-math`,
and `fs-qty`. The dependency is one-way: the correlation rung lowers a typed,
evidence-paired boundary into conduction; conduction does not select a
correlation.

## Public types and semantics

- `CorrelationId` names twenty-seven implemented relations: circular-duct 3.66 and
  4.36 limits; a thermally developing circular-duct relation; rectangular-
  duct constant-temperature and constant-flux limits; one simultaneously
  developing constant-temperature rectangular-duct table slice at
  `alpha*=0.5`, `Pr=0.72`; the Muzychka-Yovanovich relation for the same flow in a
  rectangular duct of any shape (short side over long side 0.01 to 1), which is the
  one for the channels between flat fins; Dittus-Boelter; Gnielinski; a separate constant-property
  Gnielinski (2013) developing turbulent tube; Sieder-Tate turbulent
  tube convection with explicit bulk/wall viscosity correction; the separate
  Sieder-Tate laminar thermal-entrance relation with its coupled entrance gate;
  laminar and
  leading-edge-corrected turbulent average flat-plate relations;
  Churchill-Bernstein cylinder crossflow; and Churchill-Chu vertical-plate
  natural convection; Churchill-Chu horizontal-cylinder natural convection;
  and the stable, unstable-laminar and unstable-turbulent horizontal-plate
  rows of ASHRAE 2025 Fundamentals, Chapter 4, Table 9 (T9.7--T9.9); and
  Manning--Qureshi aiding laminar mixed convection over an isothermal vertical
  plate, including its pure forced and natural boundary-layer limits; and
  Churchill isolated-sphere natural convection, including its conductive limit;
  and Whitaker forced convection over an isolated sphere with explicit
  bulk/surface viscosity correction; and Hollands horizontal enclosed air-layer
  transfer, including gas conduction and stable/subcritical limits; and Hollands
  inclined air-gap transfer with the explicit source inclination correction; and
  Wright vertical air-cavity transfer with its finite-height correction, and
  the wide-Prandtl-number forced-sphere relation.
- `CorrelationCard` combines an `fs-evidence::ModelCard`, bibliographic
  provenance, and `DiscrepancyBasis`.
- `CorrelationInputs` makes Re, Pr, L/Dh, aspect ratio, Ra, bulk/surface
  viscosity ratio, inclination in degrees, and the
  heating/cooling convention explicit. Pe is deterministically derived from
  Re and Pr when both exist; Gz is deterministically derived as
  `Re Pr/(L/Dh)` when all three inputs exist. `mixed(Re, Ra, Pr)` supplies both
  flow drivers; their magnitudes presume the caller has established aiding
  vertical alignment. The dimensional owner checks the actual signs.
  `horizontal_air_layer(signed_Ra, Pr, gap_over_min_span)` retains the enclosure's
  stability sign and its whole-plate aspect ratio instead of an external-flow
  length or a mesh-cell width. `inclined_air_layer(Ra, Pr, gap_over_min_span,
  inclination_degrees)` retains full-gravity Ra and the physical inclination
  separately; the source formula applies its own gravity projection.
  `vertical_air_layer(Ra_magnitude, Pr, height_over_gap)` uses the normal gap
  for Ra and Nu and the whole vertical height for its aspect ratio.
- `evaluate` returns `NusseltEvaluation` only after every shared
  `ValidityDomain` axis is present and inside its inclusive bounds.
- `NusseltEvaluation::heat_transfer_coefficient` returns
  `Evidence<HeatTransferCoefficient>` with `h = Nu k/L`. `k` is typed W/(m K),
  `L` is typed metres, and `h` is typed W/(m² K).
- `EvaluationSourceRegion` makes the executed authority region machine
  readable. Closed-form rows report `CitedFormula`; the developing rectangular
  card reports `TableSliceInterpolation` at and above its first retained knot
  and `DeclaredEngineeringBridge` below it.
- `NusseltEvaluation::robin_boundary` returns a `CorrelationRobinBoundary`
  that owns both the evidence-bearing coefficient and the exact
  `fs-conduction::ThermalBc` row lowered from it. Private fields prevent the
  held pair from drifting, but the row accessor exposes the downstream raw
  coherent-SI representation for interoperability.

## Invariants

1. The standalone coefficient conversion returns
   `Evidence<HeatTransferCoefficient>`. Robin lowering is an explicit
   interoperability boundary: its accessor exposes the downstream
   `ThermalBc` raw coherent-SI row, which has no standalone `fs-convection`
   authority if cloned or detached from `CorrelationRobinBoundary`.
2. Missing, non-finite, incorrectly signed, or out-of-domain dimensionless
   inputs refuse; there is no silent extrapolation. The aiding mixed card
   admits zero Re or Ra (and corresponding derived Pe/Gz); at least one flow
   driver must be positive. The isolated sphere admits Ra=0 as the physical
   steady conduction limit Nu=2. The horizontal enclosed air layer retains
   finite signed Ra, with stable and zero-driving total conduction Nu=1.
   The inclined air layer admits nonnegative Ra and angles in [0, 60] degrees,
   retaining Nu=1 below the projected onset. The vertical air cavity admits
   nonnegative Ra through 1e6, including total conduction Nu=1 at zero driving,
   and whole vertical height/gap in [5, 110]. Other supplied groups remain positive.
3. Every successful value carries exactly the selected model card, its
   validity domain, assumptions, discrepancy, and deterministic evaluation
   provenance.
4. Card order and validity diagnostics are deterministic.
5. The 3.66/4.36 and fully developed Shah-London rectangular rows are
   analytic ideal limits. Their zero discrepancy denotes no empirical fit
   residual under the stated idealization; it is not a zero-error claim for
   hardware.
6. For `Gz` in `[10, 220]`, the developing rectangular card linearly
   interpolates in `Gz` between fourteen retained Chapter VII, Table 52
   `alpha*=0.5`, `Pr=0.72` knots. It does not interpolate in `log(Gz)` or the
   source's `x*` coordinate. Its `Gz` interval `[0.01, 10)` is a declared
   linear-in-`Gz` engineering bridge between the analytic CWT limit at zero
   and the first retained table knot; it is not represented as a
   source-published curve. `EvaluationSourceRegion` distinguishes those paths,
   with `Gz=10` belonging to the table slice. At `Gz=15`, the linear-in-`Gz`
   chord is about 0.9% below a power-law interpolation through the two
   bracketing knots; that low bias is an interpolation-choice observation, not
   a rigorous error bound. The piecewise-linear interpolant is only C0 and its
   derivative jumps at knots.
7. Other v1 discrepancy bands, including that developing table card, are
   conservative engineering allowances, explicitly labeled as such. They are
   not fabricated source-published confidence intervals and cannot earn a
   validation color.

## Horizontal enclosed air layer

`HollandsHorizontalAirLayer` implements the horizontal reduction of
Hollands, Raithby and Unny, report COO-2597-2 (1976), §4 Eq. (4-1),
[doi:10.2172/7125623](https://doi.org/10.2172/7125623), reproducing the original
[1976 paper](https://doi.org/10.1115/1.3450517). For unstable layers it uses
`Nu = 1 + 1.44 max(0, 1-1708/Ra) + max(0, (Ra/5830)^(1/3)-1)`.
Stable horizontal stratification, zero driving and subcritical positive Ra
retain total `Nu=1`; gas conduction must not be added again. Radiation is separate.

The signed group uses `g beta (T_lower-T_upper) gap³/(nu alpha)`, with gas
properties at the mean of the two actual isothermal wall temperatures.
The unstable branch admits Ra through `1e5`; finite negative Ra describes the
analytic stable conduction limit. Applying the report's thin-layer assumption
to **both** spans requires `gap/minimum_span < 0.1`. The numerical Pr interval
`[0.70, 0.72]` is a conservative implementation policy around the source's air
value near `0.71`, **not a source-published validation interval**. Pr alone does
not establish fluid identity. Density/property variation, quasi-steady gas
storage neglect, and whole-plate geometry remain the dimensional owner's
explicit physical admissions. Inclination, ventilation and wall shear are absent.

Analytic signed-Ra partials are zero in the stable and subcritical branches,
including Ra=0. The Ra derivative is unavailable at the source's kinks `1708`
and `5830`, or at the unstable domain endpoint. Unrelated interior partials
remain available. G0/G3 tests in `tests/enclosed_air_layer.rs` compare independent
high-precision arithmetic, stability, source limits, continuity and typed scaling.

## Inclined enclosed air layer

`HollandsInclinedAirLayer` implements the inclined equation reproduced in the
[EnergyPlus 8.3 Engineering Reference, Heat Transfer Coefficients](https://bigladdersoftware.com/epx/docs/8-3/engineering-reference/solar-collectors.html#heat-transfer-coefficients),
citing [Hollands et al. (1976)](https://doi.org/10.1115/1.3450517). With inclination
`theta` measured from horizontal, `R = Ra cos(theta)`, and `x+ = max(0, x)`, it uses
`Nu = 1 + 1.44 (1 - 1708 sin(1.8 theta)^1.6/R) (1 - 1708/R)+
+ ((R/5830)^(1/3) - 1)+`. The first factor is not clipped; it is nonnegative
whenever its multiplied onset is active in this admitted domain. At zero or
subcritical projected Ra the implementation returns exactly one before dividing.
Replacing only Ra with its normal gravity component would omit a source term.

This card requires nonnegative full-gravity Ra through `1e5` and angle in
`[0, 60]` **degrees**. The 60-degree ceiling is an explicit conservative
implementation subset of the original measurements. Air identity, mean-wall
properties, full normal gap, `gap/minimum_span < 0.1`, Pr admission `[0.70, 0.72]`,
and quasi-steady storage assumptions follow the horizontal card's policy. The
coefficient includes total gas conduction plus convection; radiation remains
separate. Heating from above at nonzero inclination refuses: taking an absolute
Ra or swapping wall temperatures would falsely change the physical orientation.
This inclined card excludes vertical cavities, non-air fluids, ventilation
and wall shear; the distinct vertical card below supplies its own authority.

Zero inclination shares the original horizontal arithmetic bit for bit; the
signed horizontal card retains its existing source identity and stable branch.
Analytic partials use the full-gravity Ra and angle **per degree**, including both
source inclination terms. Ra and angle partials are unavailable at projected
branch switches `R=1708` and `R=5830`; validity endpoints omit only the partial
that crosses them. Unrelated admitted partials stay available. The numerical
leaf and `tests/inclined_air_layer.rs` compare independent high-precision values
and derivatives, source/domain refusals, horizontal compatibility and typed
conductance scaling. These are implementation checks, not experimental validation.

## Vertical enclosed air cavity

`WrightVerticalAirLayer` implements [Wright (1996), ASHRAE Transactions 102(1),
940–946, Eqs. (9a–c) and (7)](https://dspacemainprd01.lib.uwaterloo.ca/server/api/core/bitstreams/2c7962f1-23f2-45ce-855c-5ca72c711eda/content).
With `A = whole vertical height / normal gap`, the source prescribes the maximum
of its tall-cavity curve and `0.242 (Ra/A)^0.272`, retaining finite-height effects
without adding a parallel heat path. The tall-cavity curve is
`1 + 1.75967e-10 Ra^2.2984755` through `Ra=1e4`,
`0.028154 Ra^0.4134` through `Ra=5e4`, and
`0.0673838 Ra^(1/3)` above it. The printed coefficients and branch cuts are
retained without an invented smoothing blend.

The implemented domain is `Ra in [0, 1e6]`, `A in [5, 110]`, and
`Pr in [0.70, 0.72]`. The Ra and height limits conservatively retain the
source's measurement range; the narrow Pr interval is a declared implementation
admission around air near 0.71, not a published validation interval or evidence
of fluid identity. The dimensional owner must establish air, sealed vertical
parallel isothermal walls, compatible transverse confinement and edge conditions,
mean-wall-temperature properties, and quasi-steady Boussinesq behavior.
This card does not interpolate the unsupported gap between 60 and 90 degrees.

Ra uses the absolute wall-temperature difference because exchanging the hot
and cold vertical walls preserves this transfer magnitude. The dimensional
thermal owner retains the signed heat direction and both walls' finite energy
storage. Nu includes gas conduction exactly once; radiation and solid thermal
bridges are separate physical paths. At zero driving Nu is exactly one.
The 20% model discrepancy is an engineering allowance.

Analytic Ra and aspect-ratio partials follow the active maximum branch.
The low-Ra derivative is evaluated directly, preserving sensitivity when Nu
rounds to one. Crossing a source branch cut, equal competing Nu branches or
a validity boundary omits the corresponding derivative. Independent arithmetic,
finite-difference partials, domain refusal, total-conduction and typed-coefficient
checks are in `tests/vertical_air_layer.rs`; they check implementation accuracy,
not experimental validation.

## Error model

`CorrelationError` is total and teaching:

- `InvalidGroup` retains the axis and exact rejected bits;
- `OutOfDomain` lists every missing or violated axis with value and inclusive
  range;
- `InvalidDimensionalInput` rejects non-positive/non-finite `k` or `L`;
- `NonFiniteResult` refuses arithmetic overflow or a non-positive output.

No library path panics for caller input.

## Determinism class

Formula powers, logarithms, trigonometry and square roots use `fs-math::det`; polynomial
evaluation has a fixed Horner tree. Evaluation provenance binds the stable
card id, direction convention, sorted group names, and exact float bits. The
source-region marker is deterministically derived from the already-bound card
id and exact `Gz` bits, so adding it does not perturb unrelated cards'
provenance identities.

## Cancellation behavior

Each evaluation is bounded O(number of validity axes), currently at most four,
plus straight-line scalar arithmetic or one bounded 14-knot lookup. No
cancellation poll is required.

## Unsafe boundary

None. Workspace unsafe-code denial applies.

## Feature flags

- `component` (off by default): enables `fs_convection::component` (`ConvectionEvaporationInterface`), coupling Nusselt correlations via the Chilton–Colburn analogy with `fs_thermal::evaporation` Stefan binary-film transfer behind `fs-ports` (requires optional `fs-ports`, `fs-thermal`, and `fs-matdb`).

## Conformance tests

- catalog completeness, source presence, and shared-domain integrity;
- G0/G3 aiding mixed-plate checks of independent 60-decimal-digit source-formula
  arithmetic, strict laminar bounds, continuous pure limits, power-sum
  homogeneity down to tiny drivers, and analytic derivatives including the
  Prandtl-dependent mixing exponent and a representable derivative whose
  intermediate power weight underflows;
- G0/G3 forced-sphere checks of independent 70-decimal-digit source-formula
  arithmetic, explicit viscosity correction, original data-domain refusals,
  analytic input partials and dimensional sensitivity propagation;
- direct `fs-vvreg` execution bindings for both Level-A circular-duct limits,
  with a complete two-row family partition, JSON comparison verdicts, and
  frozen rectangular-duct square values; plus a fail-closed Level-B cross-code
  binding (`convection-b-shah-london-lbm-fv-v1`, bead `frankensim-rc-root-q61wp.34`)
  tying `RectangularDuctLaminarCwtDevelopingPr072` bit-identically to the
  retained 3-rung D3Q19 LBM+FV developing-duct refinement ladder
  (`b=8,12,16`, `Pr=0.72`, `a=0.5`, `Gz~14`, finest discrepancy `+3.22%`,
  `order_est=3.11`, measured band `0.05` under `DiscrepancyBasis::MeasuredLevelBCrossCode`);
- per-formula frozen spot values;
- independent test-owned transcriptions of three of the fourteen retained
  Shah-London Table 52 knots (`Gz=10,20,100`), one explicitly
  implementation-owned interpolation midpoint, plus exact source metadata and
  bridge-disclosure checks;
- machine-readable source-region checks on both sides of `Gz=10`, including
  the exact boundary and the analytic companion card;
- narrow developing-rectangular refusal checks for `Gz`, `Pr`, `Re`, and
  aspect ratio;
- limiting-behavior checks for the nonconstant cards, each asserting a
  relation derivable from the cards' own published coefficients rather than
  from this implementation's output:
  - the developing-flow Hausen card converges to the fully-developed
    constant-wall-temperature limit as the Graetz number vanishes, evaluated
    against `CircularDuctLaminarCwt` at points admitted by both cards
    (`L_over_Dh` in `[50, 1000]`), with a strictly positive gap, the analytic
    bracket `gap <= 0.0668 Gz`, and first-order halving of the residual;
  - the developing rectangular card approaches the matching aspect-0.5 CWT
    limit through the declared lower-`Gz` bridge, and a fixed-geometry
    Reynolds perturbation changes Nu and evaluation provenance;
  - the two flat-plate cards are continuous across `Re = 5e5`, which is
    simultaneously the inclusive upper bound of the laminar card and the
    inclusive lower bound of the mixed card; the relative disagreement is
    below 0.1% and is exactly Prandtl-independent, and the raw difference at
    `Pr = 1` pins the rounding residue of the published `871` constant;
  - the Dittus-Boelter direction exponents degenerate bitwise at `Pr = 1`
    while provenance still records the declared direction;
  - the Gnielinski correction denominator collapses exactly at `Pr = 1`,
    reducing the relation to its Prandtl-free form;
  - the Churchill-Chu `Ra -> 0` intercept, which is outside the admitted
    domain and unreachable through `evaluate`, is recovered by affine
    extrapolation in `Ra^(1/6)` from two in-domain points;
- inclusive boundary acceptance plus missing/outside/non-finite refusals;
- G3 unit-rescaling invariance of the dimensioned `Nu k/L` conversion;
- evidence attachment and non-certification of empirical predictions;
- three-flow-rate heatsink slab integration through
  `fs-conduction::ThermalBc::robin`, including solve summaries and monotone
  heat removal.

## No-claim boundaries

- `GnielinskiDeveloping` implements the constant-property (`K=1`) specialization
  of [Gnielinski (2013), Eqs. (2) and (6)](https://doi.org/10.1016/j.ijheatmasstransfer.2013.04.015),
  including the finite heated-length multiplier `1+(D/L)^(2/3)` and the
  `f=[1.8 log10(Re)-1.5]^-2` Darcy factor. The inverse-square exponent follows
  the author's [2015 corrigendum](https://doi.org/10.1016/j.ijheatmasstransfer.2014.10.063).
  The existing fully developed `Gnielinski` card and its older friction fit
  remain distinct. Re `[1e4,1e6]`, Pr `[0.5,200]` and L/D `[10,1e6]` are
  conservative implementation admissions, not a jointly validated experimental
  box. They deliberately exclude transition and the paper's very-short-tube
  caveats. Bulk properties are held constant; the source's variable-property
  liquid/gas correction is not replaced by an implicit viscosity adjustment.
  The 20% allowance is an engineering assumption, not a confidence interval.
  Roughness, buoyancy, phase change, compressibility, non-circular geometry and
  strongly variable properties are outside this model. Analytic Re, Pr and
  heated-length partials are available only at their admitted interior points.

  `developing::evaluate_turbulent_circular_duct_section` integrates that same
  mean over a physical interval from one inlet. With `s=x/D`, its primitive
  is `Nu_infinity*(s+s^(1/3))`; rationalizing the cube-root difference keeps
  adjacent floating-point endpoints usable. Each positive endpoint must pass
  the original card. Exact start zero uses the primitive's zero limit and
  retains the original downstream mean evidence; a small positive start is
  never reset or clamped to zero. Positive-start section coefficients retain
  both mean evaluations and report unbounded model discrepancy, since a mean
  allowance does not validate a local profile. Subdivision additivity assumes
  fixed Re, Pr, diameter, fluid properties and wall convention. Per-cell
  re-querying is a held-property approximation, not a resolved variable-property
  boundary layer. The returned coefficient and Robin row share the existing
  evidence-preserving conduction seam. Tests in `turbulent_entrance.rs` check
  independent 80-digit formula values, the analytically soluble `Pr=1` limit,
  finite-length response, input derivatives, conservative section heat and
  source-domain refusals; they do not establish experimental validation.

- `SiederTateTurbulent` implements `Nu_D = 0.027 Re_D^(4/5) Pr^(1/3)
  (mu_bulk/mu_wall)^0.14` as printed in Matuska and Zmrhal, CTU Prague,
  [KOLEKTOR 2.2 Reference Handbook (January 2009), Table 2.5, p. 28](https://users.fs.cvut.cz/tomas.matuska/wordpress/wp-content/uploads/2015/02/Reference_Handbook_KOLEKTOR_012009.pdf#page=28).
  The exact `0.027` convention is cited to that table rather than attributed
  to an unverified equation in the 1936 paper. The source supplies `Re >= 1e4`
  and `Pr in [0.7,16700]`; the additional `Re <= 1e6`, `L/D in [60,1e6]`
  and viscosity-ratio interval `[0.1,10]` are explicit implementation admission
  limits, not experimental validation ranges. The length ratio screens a
  fully developed smooth, straight circular tube; it does not supply an
  entrance correction. Diameter remains the characteristic length in `h=Nu k/D`.
  Re, Pr and conductivity use bulk properties. The same fluid's wall
  temperature supplies only `mu_wall`, and that viscosity ratio must be
  supplied explicitly with `with_viscosity_ratio`; neither a heating/cooling
  enum nor omission can substitute a unit ratio. Both ratios below and above
  one are admitted. The input remains visible as `mu_bulk_over_surface` in
  `NusseltEvaluation::groups()`. Analytic input partials include Re, Pr and
  viscosity ratio; the interior length-ratio partial is zero. Only partials
  that move a validity endpoint are omitted. The 25% model-form discrepancy
  is an engineering allowance, not a source-published confidence interval.
  Transition, roughness, non-circular secondary flow, non-Newtonian fluids,
  buoyancy, phase change, and property changes beyond the represented
  viscosity correction remain outside this model. Tests use independently
  evaluated 80-digit decimal source-formula anchors, flow/viscosity response,
  explicit missing/outside refusals, and finite-difference derivative checks;
  they establish implementation correctness, not experimental validation.

- `WhitakerSphere` implements the average isolated-isothermal-sphere relation
  in [Whitaker (1972), Eq. (33), Table 1](https://doi.org/10.1002/aic.690180219).
  It admits the source data ranges inclusively: `Re in [3.5,76000]`,
  `Pr in [0.71,380]`, and `mu_bulk_over_surface in [1,3.2]`. The caller must
  supply the viscosity ratio explicitly. All other transport properties,
  including conductivity in `h=Nu k/D`, use the bulk/free-stream temperature;
  the wall temperature supplies only the surface viscosity. Film-property
  substitution, silently assuming equal viscosities, and clamping the ratio
  change the source model and are not allowed. Heating a gas with a hotter
  sphere commonly produces a ratio below one and therefore refuses this card.
  The source's steady conductive term Nu=2 is retained, but zero flow remains
  outside the fitted data domain and is not extrapolated. No buoyancy blend,
  evaporation, rarefaction, confinement or particle-array effects are supplied.
  The 30% engineering allowance reflects the paper's maximum observed scatter;
  it is neither a statistical confidence interval nor independent validation.
  Analytic Re, Pr and viscosity-ratio partials are available only when the
  corresponding input does not move a validity endpoint.

- `WidePrandtlSphere` gives the mean forced transfer for one isolated sphere.
  [International Journal of Heat and Mass Transfer (2005), Eq. (11)](https://doi.org/10.1016/j.ijheatmasstransfer.2005.05.025)
  gives `Nu = 2 + 0.47 sqrt(Re) Pr^0.36` for `100 <= Re <= 50000` and
  `0.003 <= Pr <= 10`. Use the same diameter in Re and in `h = Nu k/D`.
  Hold fluid properties at the declared state and count the conductive term
  once. The 20% engineering allowance reflects the scale of comparisons in
  liquids. It gives no error bound for air. The G0 checks in
  `tests/forced_sphere.rs` cover the endpoints, both input derivatives and
  a 400 K Robin boundary at Pr 0.68. Selecting this card leaves the other
  sphere cards' validity domains unchanged.

  For `frankensim-jm0o9.1.5`, packed, nonspherical, evaporating food in a
  confined oven is **outside the model domain** even when Re and Pr pass.
  Any such sensitivity study is ungraded. The two reference appliances
  retain their original apparent coefficient until a separate model change.

  The screening assumptions below were fixed in comments 11242–11243
  before any oven regrade. Use 1–1.5 m/s measured 10–15 mm from the food
  in a [household fan oven](https://doi.org/10.1007/s11694-026-04106-2)
  as a proxy. Actual speeds in both reference ovens are unknown.
  [Report 501322014.02-R0](https://www.caenergywise.com/report-library/convection-ovens/)
  maps to the F1496 unit whose specification lists a 304 stainless liner.
  F2861 report 501322027.00-R0 lists a stainless interior without a grade.
  Use emissivities 0.12–0.17 from [clean 304 specimens at 400 K](https://doi.org/10.1016/j.ijthermalsci.2024.109408).
  Neither appliance has a measured finish or in-service emissivity here.

  With 400 K dry air at 101325 Pa and a 73.421 mm equivalent sphere,
  the convective estimate spans 10.91–13.16 W/(m² K). For a 448.15 K
  liner, 300–373 K food of emissivity 0.96 and food/wall area ratios
  1.18 and 1.07 respectively, varying shading from complete to absent
  gives total coefficients of 10.91–15.49 and 10.91–15.69 W/(m² K).
  Scaling throughput by `q = (h / 27.5)^0.6` before fixed handling time
  predicts relative drops of 29.1–42.6% and 28.6–42.6%. For fixed useful
  energy and a constant heat leak, the efficiency ratio is
  `(1 + r) / (1 + r/q)` for baseline loss/useful energy ratio `r >= 0`.
  This implies a 0–42.6% relative drop for either scenario. Changes in
  evaporation, duty and storage fall outside this sensitivity calculation.

- `ManningQureshiAidingVerticalPlate` implements the **average**, aiding-only
  isothermal vertical-plate correlation in Manning and Qureshi, Journal of Heat
  Transfer 116(3), 777--780 (1994), doi:10.1115/1.2910940, Eqs. (4), (8), (10),
  and (11). Its constant-property Boussinesq boundary-layer assumptions remain
  visible on the card. The source's strict laminar bounds `Re < 5e5` and
  `Ra < 1e9` are encoded as inclusive bounds at the immediately preceding
  floating-point numbers. `Pr in [0.003,100]` is a declared implementation
  policy spanning source comparison points, not a continuously validated
  experimental range. An adapter's film averaging is a declared frozen-property
  approximation; the source does not mandate that sampling temperature. No
  opposing-flow difference formula, transition blend, finite-width correction,
  stagnant conductive floor, or experimental confidence interval is supplied.
  The pure limits remain boundary-layer models and do not resolve
  diffusion-dominated or creeping-flow heat transfer. At Re=Ra=0 the card
  refuses; thermal owners can handle zero temperature difference as equilibrium.
  The formula cancels `Pr^(1/4) (Ra/Pr)^(1/4)` and normalizes component powers
  before summation, avoiding a division by Re or a singular mixed parameter
  `Gr/Re^2`. Input partials include the derivative of `n=3.5 Pr^0.075` and omit
  only directions that move a validity endpoint, including each zero driver.
  Formula tests establish arithmetic and limit behavior, not external validation.

- `NaturalConvectionGeometry` selects vertical plates, horizontal cylinders,
  isolated spheres, or the stable/unstable horizontal face from signed
  `g beta (Tw-Ta)`. Characteristic lengths are height for the vertical plate,
  diameter for the cylinder and sphere, and full planform area/perimeter for
  the horizontal plate. The horizontal plate uses film properties and retains the
  handbook's Rayleigh ranges. Its source does not specify a universal Prandtl
  interval; omission of that axis is not all-fluid experimental validation.
  The cylinder's Prandtl box is explicitly an implementation policy. Numeric
  range endpoints are admitted inclusively. The unstable plate selects the
  laminar card at Ra=8e6 and turbulent above, retaining the approximately 4.46%
  empirical jump. `evaluate_with_sensitivities` shares this same signed
  geometry selector and the existing analytic input-partial owner; it does not
  duplicate a geometry decision or freeze material inputs. Each fixed card has
  local input partials; no derivative or continuity is claimed across selection. Signed-expansion orientation follows
  the Boussinesq force direction, not experimental validation of anomalous
  liquids. No low-Rayleigh extrapolation, enclosure, mixed-convection blend,
  or confidence interval is invented. The new tests check exact power-law
  values, orientation/sign metamorphisms, source domains and derivatives, and
  the cylinder against the handbook's approximate 733 W heater calculation
  within a declared 3% calculation tolerance; this is not measured validation.

- `ChurchillSphere` supplies the **average** coefficient for an isolated,
  isothermal sphere in an unbounded quiescent single-phase fluid, using its
  diameter in both Ra and `h=Nu k/D`. The formula and domain follow
  [COMSOL 6.4 Heat Transfer Theory, External Natural Convection, Sphere,
  Eq. (4-194)](https://doc.comsol.com/6.4/doc/com.comsol.help.heat/heat_ug_theory.07.100.html):
  `Nu=2+0.589 Ra^(1/4)/(1+(0.469/Pr)^(9/16))^(4/9)`, `Ra<=1e11`, `Pr>=0.7`.
  The same relation is attributed to Churchill (1990) by ASHRAE 2025
  Fundamentals, Chapter 4, Table 9 (T9.11). No upper Prandtl bound is published;
  the finite-number domain uses `f64::MAX`, without claiming validation in
  every fluid. Transport properties are sampled at the mean wall/ambient
  temperature; an adapter's beta-based Rayleigh number is its declared
  Boussinesq approximation, not COMSOL's finite-density-difference definition.
  Unlike the plate and cylinder cards, the sphere admits Ra=0: Nu=2 gives the
  exact steady spherical conduction limit `G=4 pi k r` to an unbounded fluid.
  This conductive component is already included and must not be added again
  as a separate parallel path. The model supplies no transient fluid diffusion,
  local angular coefficient, confinement, particle-array correction, or mixed
  forced/natural blend. The 20% discrepancy is an engineering allowance, not
  source-published statistical validation. `tests/natural_sphere.rs` checks
  independent high-precision arithmetic, diameter-based conductive scaling,
  signed-buoyancy symmetry, range admission and analytic input partials. At
  Ra=0 the singular Ra partial is absent; at positive tiny Ra its derivative
  is retained even when the buoyant increment rounds away in Nu.

- Source citations identify formula authority; the repository does not retain
  a licensed copy of Shah-London. For `RectangularDuctLaminarCwtDevelopingPr072`,
  the repository DOES retain an independent in-repo Level-B cross-code
  refinement ladder (`data/vv-corpus/convection-level-b/shah-london-lbm-fv-ladder-v1.tsv`,
  dataset `convection-b-shah-london-lbm-fv-v1` in `fs-vvreg`, produced by
  `fs-lbm/tests/conjugate.rs::g2_developing_duct_three_rung_ladder_vs_shah_london`),
  which exercises full 3-D D3Q19 BGK + finite-volume conjugate convection at
  `Pr=0.72, a=0.5, L/D_h=1.5, Gz~14` across three grids (`b=8,12,16`,
  `Nu_lbm_fv = 4.5407, 4.5774, 4.5899` vs `Nu_card = 4.4270, 4.4404, 4.4467`,
  finest signed discrepancy `+3.22%`, `order_est=3.11`) and backs the card's
  measured `0.05` relative discrepancy band (`DiscrepancyBasis::MeasuredLevelBCrossCode`).
  Cross-code parity remains `Estimated` (Level B), not L4 experimental
  validation, and does not validate the lower-`Gz` engineering bridge (`Gz < 10`).
  The developing rectangular card still manually encodes only its declared
  Table 52 numeric slice.
- Only 3 of the developing card's 14 retained numeric knots are independently
  repeated in the test suite. The other eleven values and the regular `Gz`
  knot grid are implementation data without an in-repository source copy.
  The grid may be a re-gridding of source `x*` values; no direct-transcription
  claim is made for its abscissae or the eleven unchecked ordinates.
- The two Level-A duct limits are resolved from `fs-vvreg` while the tests
  execute, but no comparison receipt or machine fingerprint is persisted into
  the corpus. This is a test-time binding, not a registry authority promotion.
- Those two rows compare a card that returns its literal unconditionally
  against an equal registry literal, so they exercise no arithmetic. They
  establish that the domain gate admits the point and that the two crates
  agree on the constant; they are not evidence of limiting behavior. The
  limiting-behavior authority for `3.66` is the Hausen convergence check,
  which is the only test that fails when the developing-flow relation drifts
  away from that constant.
- Except for the separately labeled Table 52 spot checks, the per-formula
  frozen spot values are outputs of this implementation, not source-published
  table entries. They detect drift; they do not validate any card against its
  source. No broader external or published-table oracle exists.
- The limiting-behavior checks verify internal consistency between formulas
  and their own published coefficients. Agreement between two cards at a
  shared domain edge constrains the constants that relate them; it is not
  experimental validation and does not upgrade either card's evidence colour.
- `EngineeringAllowance` is a declared design band, not a statistical
  confidence interval and not L4 experimental validation.
- The formula arithmetic is an `Estimate`, not an outward-rounded numerical
  enclosure.
- Apart from the explicit geometry/stability selector above, the library does
  not select among competing valid correlations, blend
  transition regimes, solve a boundary layer, compute pressure drop, or model
  fan operating points.
- Plate-fin behavior is represented only by smooth rectangular-channel
  limiting rows, one narrow simultaneously developing table slice, and its
  separately marked lower-`Gz` engineering bridge.
  Interrupted-fin, louver, offset-strip, shroud, bypass, and full-array effects
  remain outside v1.
- The fully developed rectangular-duct cards admit aspect ratios from 0.001
  through 1.0; the developing table card admits exactly 0.5. The exact
  parallel-plate limit at aspect ratio zero is outside those domains and is
  not executed; current tests freeze the admitted square value at 1.0.
  Unlike the Churchill-Chu intercept, this endpoint is not recovered by
  extrapolation: the shape function is a quintic in the aspect ratio, so no
  two-point affine fit reaches it, and no such test is claimed here.
- The Churchill-Bernstein `Re -> 0` conduction limit of `0.3` is neither
  admitted nor approachable: the `Pe >= 0.2` floor forces `Pr >= 0.2` at
  `Re = 1`, where the card still returns roughly twice that value. No test
  constrains it.
- Cylinder crossflow is an isolated-pin baseline. The separate `tube_bank`
  owner below supplies a bounded bare-tube array mean; short-pin, finned and
  general heatsink-array interference still require separate models/validation.
- The Robin integration test proves the coefficient-to-conduction seam on a
  small deterministic fixture. It is not conjugate CFD and does not promote
  the correlation prediction beyond its model evidence. A downstream
  `ThermalBc` row cloned through the public accessor is detachable raw
  coherent-SI data and does not independently carry that evidence.


## Cable temperatures

`cable::solve_cables` gives the steady temperatures of round cables: one
cable alone in free air, or one to nine cables in one raceway. It joins four
existing laws and owns none of them: fs-conduction's solid layered cylinder,
this crate's cylinder correlations, the gray-body law with
fs-conduction's constant, and conductor heat `I^2 R(T)` from a stated table.

- **Raceway.** Each cable's heat enters one interior air node through that
  cable's own resistance, and the whole heat leaves the node through one
  shared resistance and the wall. Both resistances have the form of Neher and
  McGrath (1957), `a / (1 + (b + c (T - T_ref)) D)`; the coefficients come
  from the caller and none is supplied here. Their group form is the case
  `cable_to_air.a = 0` with the equivalent diameter as `shared_diameter_m`.
  `MAX_RACEWAY_CABLES` is 9, the largest count the tests of the shared
  interior cover.
- **On a roof** (`Exposure::Rooftop`). The surface absorbs `absorptivity` times
  the irradiance on its projected width and exchanges radiation with the sky
  and the roof by their shares of its view. `air_k` is the air's own
  temperature; a sol-air temperature would count the sun twice. A wind states
  the height it was measured at, the surface's height and the factor between
  them, and one measured above the surface with a factor of 1 is refused. The
  estimate's film is the larger of buoyancy alone (Churchill--Chu) and wind
  alone (Churchill--Bernstein); the two are not combined, because the crate's
  mixed-convection card is for a vertical plate. The upper temperatures use
  buoyancy alone, or the declared least wind where that gives a smaller film.
- **Which equilibrium.** Every law moves one way: a warmer surface loses more,
  a warmer conductor makes no less heat, and more heat leaves nothing colder.
  Iteration from the state without heat therefore climbs to the lowest
  equilibrium. It ends when the map does not lift a state one tolerance above
  the iterate, which places the equilibrium between the two. `AirTable::new`,
  the resistance table and the interior laws are refused where they would
  break this ordering.
- **Upper temperatures.** `CableUncertainty` states how far each input may be
  from its value; a row left out is `MissingInput`, never zero. The film's row
  is the largest discrepancy of the correlation cards in use, reported with its
  basis, which is an engineering allowance and not a published scatter. `upper` takes every
  quantity at the end that leaves the cables warmer, so within this model no
  combination inside the ranges is warmer. The air, sky, roof and surrounding
  temperatures and the view shares are stated values and have no row.
- **Refusals.** `OutsideRange` names the table that was left and says nothing
  about an equilibrium beyond it. `NotConverged` is a numerical outcome only.
  Several cables in free air, cables that do not fit, and raceways beside each
  other are not modelled. Where the surface is so close to the air's
  temperature that the Rayleigh number is below the correlation's domain, the
  film's loss is taken as zero and no film is reported.
- **Given heats.** `cable_temperatures` evaluates the map once, at heats the
  caller gives. One conductor may take up heat from its neighbours; all of
  them together may not.
- **Cancellation.** `Cx` is polled before every evaluation of the map.
- **Tests** (`tests/cable_temperature.rs`): bare and layered cables against a
  separately written heat balance; the raceway's network by hand for 1 to 9
  cables, with each cable solved alone as the planted mistake; added heat with
  the geometry fixed; 256 corners of the uncertainty ranges below the upper
  temperatures; the lowest of three equilibria; a roof's balance with and
  without wind, by hand; every missing row; refusals.
- **No claim:** steady state only; long, straight, horizontal cables; one
  temperature around each surface; no buoyancy and wind together, wind along
  the cable, burial, thermal insulation around the cable, or heat along the conductor; nothing about a rating or
  about how stable an equilibrium is.

## Cables in insulation

`cable_section` solves the steady temperatures of cables buried in one layer of
insulation from one cross-section that holds all of them.

- **Section.** A layer of stated depth between two faces, each with a film
  coefficient to its own surroundings, and round or flat parts that lie wholly
  inside or wholly beside each other. Every part has its own conductivity, which
  may depend on temperature. The sides are adiabatic at a stated margin, which
  can only leave the cables warmer than a wider layer would.
- **Flat cables.** `FlatCable` lists the parts of an NM-B cable: two insulated
  conductors, a bare one in a separator between them, filler and jacket. Parts
  that touch in the cable are drawn a stated clearance apart; the room comes from
  the coverings, and a covering that would lose more than a quarter of its
  thickness refuses.
- **Mesh.** `fs_mesh::planar::mesh_regions`, halved one to three times with new
  vertices on the true curves, and extruded by one layer. A section keeps its
  meshes, so several distributions of heat are solved with one operator.
- **Prepared solutions.** Where every conductivity is a plain number, not a
  table over temperatures (a sum would not notice that it leaves one),
  `Section::prepare` solves once for each named part, and `solve` then adds those
  solutions up. The answer is the same to the solver's tolerance.
  `solve_signed` also takes heat out of a part, which a search over temperatures
  asks for; `solve` refuses that.
- **Upper limit.** `Section::ends` gives the section at the ends of its uncertain
  conductivities and film coefficients (`SectionUncertainty`), on the same
  meshes; the highest temperature among them is the limit within the rows. One
  section is enough while both faces look at one temperature. Between two there
  are four, since a wire with little heat is warmer behind a better film on the
  warm side. Dimensions and surroundings have no row: they are as stated.
- **Mesh error.** Every temperature comes with its change from the mesh before.
  The meshes approach the limit at second order. With heat in one part and
  conductivities that do not depend on temperature, that part's mean is too low
  on a mesh with the same curves, so the change must be added, not ignored.
- **Refusals.** Parts that cross, touch or come too close to mesh; a part at a
  face; no way for heat to leave; a conductivity not stated at a temperature the
  solution needs; heat for a part that does not exist.
- **Cancellation.** The mesher and the solver poll `Cx`.
- **Tests** (`tests/cable_section.rs`): Kennelly's resistance of a buried
  cylinder; areas by hand; deeper insulation; one, two and three loaded cables of
  one bundle; equal effect of two conductors on each other; a conductivity that
  rises with temperature between its two constant ends; refusals; prepared
  solutions against direct ones, and refusal beyond a stated range with or
  without them; 27 sections within the rows, none warmer than the ends.
- **No claim:** steady state only; long, straight, parallel cables; one uniform
  layer without framing; films as the caller states them; nothing about a rating.

## Compartment-fire correlation rung and public comparison data

`fire` reuses the existing typed quantities, source provenance, and validity
owner for Heskestad flame height, virtual origin, plume entrainment and
centerline estimates; MQH hot-layer temperature; Thomas/Babrauskas flashover
heat release; and Kawagoe ventilation capacity. Heskestad buoyancy uses actual
supplied ambient density, heat capacity, temperature and gravity. The flaming
entrainment branch is explicit and joins the above-flame relation. Exactly
zero fire power is dormant; invalid empirical regimes are refused. Total and
convective heat release are distinct. MQH implements its published kW-based
coefficient with explicit SI conversions and enclosing area excluding openings.
Kawagoe requires explicit heat release per mass of air and efficiency and does
not replace a species/oxygen balance or a pressure-resolved vent calculation.

Every empirical result retains its source card, qualitative applicability,
and unquantified model discrepancy. No universal finite validity box,
zero uncertainty, calibration claim, or fire-safety certificate is invented.
Six focused tests cover hand-calculated plume/density behavior, branch joining,
dormant/refusal cases, flashover/ventilation units, metadata, and all eight
published NIST SP 1169 Table 2.1 MQH examples (0.006 K tolerance).

`fire::validation` computes allocation-free log-ratio sample statistics over
positive model/observation pairs. Unknown experimental standard uncertainty
leaves separated model scatter and adjusted FDS bias absent. With explicitly
supported experimental relative sigma it applies the pinned FDS guide's
small-uncertainty approximation and refuses separation when its scatter
constraint fails. Three tests independently check these formulas/refusals.
Temperature comparisons use positive rises over a stated ambient baseline.

`data/reference/compartment_fire` preserves six Steckler 1982 cases with
pinned upstream commits and per-file Git blob hashes, original profile and
reduced-layer data, original CFAST input decks, and their intact NIST notice.
Authored CFAST wall properties are distinguished from the experimental
assembly; reduced-layer measurement standard uncertainty remains unknown.
Dalmarnock is excluded. The runnable `compartment_fire_correlations` example
requires both the retained cases CSV and an explicit effective wall coefficient.
Its h=10 W/(m² K) illustration produces geometric upper-layer-rise ratio
1.314403236 and combined log scatter 0.086888962; this is an uncalibrated
comparison, not a validation pass. No parameter is fitted to the observations.

## Bare tube-bank crossflow

`tube_bank::evaluate` implements the inline and staggered `Re_max` 10--2e5
rows of Zukauskas (1987), reproduced in the official
[Flownex CS-052](https://support.flownex.com/hc/en-us/articles/28978533677980)
Tables 1--2 and Eqs. (2), (7)--(9). The physical geometry computes maximum-gap
Re from **approach-speed** Re and outside diameter. Staggered banks compare
the transverse passage with the two diagonal passages and require at least
two rows; a single row has no longitudinal neighbors to justify the source's
pitch-ratio dependence. Layout is explicit even at equal pitches.

The Nusselt mean is `F C Re_max^m Pr^0.36 (Pr/Pr_surface)^0.25`.
Table 1 supplies the following pairs of `(C, m)` for card version 1.1.0.

| Gap Reynolds number | Inline | Staggered |
| --- | --- | --- |
| [10, 100) | (0.90, 0.40) | (1.04, 0.40) |
| [100, 500) | (0.52, 0.50) | (1.04, 0.40) |
| [500, 1000) | (0.52, 0.50) | (0.71, 0.50) |
| [1000, 200000] | (0.27, 0.63) | (0.35 (S_T/S_L)^0.2, 0.60) |

The implementation starts at 10, chooses the upper range at each interior
break and leaves the source discontinuities intact. The inline 100--1000
approximation keeps the bank's gap speed and finite-row correction.
`F` retains the published finite-row table; missing integer rows use disclosed
linear interpolation, and 16 or more rows use one. Bulk transport uses the
mean fluid temperature and wall Pr uses the **same fluid** at wall temperature.
Pr and Pr_surface must each be in [0.7,500]. Transverse pitch/D is [1.25,2.5],
longitudinal pitch/D is [1,2.5], inline contact refuses and staggered S_T/S_L
above two refuses. The pitch and wall-Pr boxes are implementation policies,
not claimed jointly validated source ranges. This API is separate from the
original single-body catalog and does not silently turn cylinder cards into
array cards. Model discrepancy is explicitly unbounded, not a guessed band.

The typed coefficient and original evidence lower into the existing Robin
boundary using the retained outside diameter. The bank mean requires an
appropriate effective bulk reference; applying inlet temperature to an entire
appreciably warming stream overpredicts heat transfer. No finite-fluid storage
or energy balance, pressure-drop model, local row coefficient, bypass, fins,
short-pin end correction, or natural/mixed-convection blend is supplied.
Scalar work is bounded, deterministic and uses the existing math owner.
Focused G0/G1/G3 tests check independent 60-digit formula values, geometric
mass continuity, finite-row effects, admissibility and actual Robin lowering;
they establish implementation accuracy, not experimental validation.

## Finite developing circular-duct sections

`developing::evaluate_circular_duct_section` integrates the existing Hausen
mean relation over explicit heated-entrance distances in diameters. It retains
the original admitted upstream/downstream `NusseltEvaluation`s and returns a
distinct `CircularDuctSection`; the ordinary correlation catalog is unchanged.
The original whole-length card and section evaluator share one formula owner.

With `s=x/D` and `P=Re Pr`, cumulative transfer is
`s Nu_mean(s) = 3.66 s + 0.0668 P s^(2/3)/(s^(2/3)+0.04 P^(2/3))`.
The section mean is its difference divided by section length. A rationalized
cube-root quotient avoids subtracting nearly equal cumulative values for short
sections. At the exact heated entrance, cumulative transfer has the analytic
zero limit; the first section reproduces the original downstream mean. Every
positive upstream point and downstream point must satisfy the unchanged card's
Re, Pr and L/D support. No small-distance floor or domain extrapolation exists.

The result's positive dimensional coefficient uses `h=Nu_section k/D` and
returns `Evidence<HeatTransferCoefficient>`, with original mean-card receipts.
The first section preserves the original mean's coefficient and evidence
exactly. Positive-start sections bind both original means, both entrance
distances, conductivity and diameter; their local model discrepancy is
explicitly unbounded. The native Robin lowering uses this same section
coefficient and the actual bulk reference temperature. `into_parts` hands the
original means and separate section Nu to finite thermal owners without
relabeling a cumulative mean as a local coefficient.
It is derived held-property transfer,
not a new fitted correlation or a validated local discrepancy bound. The mean
card's engineering allowance does not automatically bound a difference of
cumulative predictions. No new sensitivity or numerical enclosure is claimed.
Subdivision additivity assumes the same fluid properties, diameter, velocity
and wall state throughout the compared intervals. Local source/temperature
updates remain a separate held-property approximation.

Regressions cover cumulative additivity versus entrance resets, the analytic
differential limit for adjacent floating-point lengths, original domain and
dimensional refusal, and the actual section coefficient reaching the native
Robin row while both original cumulative means retain their identities.
These are implementation checks, not experimental validation of a local
heat-transfer profile.

## Finite external flat-plate strips

`developing::evaluate_flat_plate_section` evaluates the heat-transfer coefficient
over physical leading-edge positions `[a,b]`, given `Re_b`, `Pr` and `a/b`.
It retains the same original mean card at both endpoints and uses
`Nu_strip = h b/k = (Nu_mean(b)-Nu_mean(a))/(1-a/b)`. The characteristic length
for dimensional conversion remains **b**, not the strip width. Thus splitting
a physical plate preserves total heat without starting a new boundary layer
at every surface cell. The original mean and section paths share one arithmetic
owner; existing mean-card arithmetic is unchanged.

Laminar strips use `Nu_mean(b)/(1+sqrt(a/b))`. Turbulent strips cancel the common
871 entrance term analytically and evaluate the power difference with `expm1`
and the deterministic logarithm, preserving the local limit even for adjacent
representable positions. A strip beginning at the exact leading edge retains
the original whole-plate result, coefficient evidence and Robin row exactly.
Every positive upstream point must satisfy the SAME original card as the
downstream point. The turbulent whole-plate mean already includes its original
laminar entrance; a later strip must lie entirely in the supported turbulent
range. No cross-card transition blend, upstream clamp or zero-distance floor is
introduced, and the rounded cards' transition mismatch is not hidden.

Positive-strip coefficients retain both original source evaluations, the held
fluid and isothermal-wall assumptions, and a provenance binding to the physical
fraction, conductivity and downstream distance. Their model discrepancy is
explicitly unbounded: the mean-card engineering allowance is not a validated
local or section allowance. Numerical evidence remains an estimate, with no
new enclosure, derivative or physical validation claim. The source-bearing
coefficient lowers directly into the existing private `CorrelationRobinBoundary`
pair. Heat additivity assumes the same properties, speed and wall state across
compared intervals; varying local film or wall temperatures remains a separate
held-property approximation, not a resolved boundary-layer solution.

Four native scalar tests cover independent analytic means and local limits,
unequal physical subdivisions, streamwise decay and cancellation in thin strips.
`tests/flat_plate_sections.rs` covers original endpoint/domain refusal,
dimensional heat additivity, exact first-strip compatibility, source/evidence
retention and Robin lowering. Full crate integration execution still requires
the repository's constellation dependencies.

## Finite developing rectangular-duct sections

`developing::evaluate_rectangular_duct_section` supplies conservative finite
sections of the existing simultaneously developing rectangular CWT table at
aspect ratio 0.5 and Pr=0.72. Hydraulic diameter remains the length for Re and
`h=Nu_section k/Dh`; section endpoints measure from the same heated entrance.
The exact first section preserves the original mean evidence and Robin row.
Every positive endpoint must satisfy the original Re, Pr, aspect and Graetz
domain. An unsupported positive upstream distance is never replaced by zero.

The original mean and finite sections now share one table/interpolation owner.
For a segment `Nu(Gz)=m Gz+c`, cumulative transfer is `x Nu(Re Pr/x)=m Re Pr+c x`.
Integrating the positive lengths of the crossed segments gives a stable
section average, including adjacent floating-point endpoints. In the declared
Gz<10 engineering bridge, the section limit is the original fully developed
CWT coefficient. Table slope jumps remain explicit; no smoothing or additional
source data are inferred. These are derivatives of the admitted interpolant,
not source-published local coefficients. The original table provenance and
limited knot transcription authority remain unchanged.

Positive-section dimensional evidence retains both source evaluations and
geometry, clears sensitivities and marks model discrepancy unbounded. Additive
heat assumes constant source properties, speed, geometry and isothermal wall;
local property updates remain a held-property approximation. Three native
scalar regressions passed for unequal subdivisions, cross-knot integration and
thin-section limits using the installed August 31 toolchain. Public API and
material integration regressions require the full constellation dependency
closure and have not been executed in this environment.

## Analytic finite-section heat-transfer tangents

Flat-plate and developing laminar/turbulent circular-tube sections expose
`heat_transfer_coefficient_with_sensitivities` for their actual section
coefficient. Absolute Re, Pr, conductivity (`k`) and dimensional conversion
(`L`) partials use the existing evidence convention. Plate Re is the
downstream Reynolds number at fixed start/end fraction; tube Re uses diameter
at fixed entrance-distance/diameter ratios. The direct L partial holds these
dimensionless inputs fixed, so callers must supply any total geometry or
material chain rule separately.

Both original cumulative endpoints must admit a two-sided perturbation of the
differentiated source axis. A missing derivative remains absent, while a
boundary of an unrelated fixed axis does not suppress an available partial.
Positive-start turbulent plate strips use the exact cancellation of the shared
leading-edge correction and therefore have Reynolds elasticity 0.8; the first
strip retains the original corrected-mean derivative. Analytic derivatives
preserve the section's existing numerical estimate and unbounded positive-start
model discrepancy. They do not establish local experimental accuracy or a
whole-solver adjoint.

The laminar Hausen section differentiates its stable cumulative-transfer
difference directly. With `P=Re Pr`, the entrance contribution uses its analytic
logarithmic P derivative; nearby cumulative derivatives are never subtracted.
The first section retains the original whole-length derivative, while positive
and very short downstream sections retain their own coefficient response.
`tests/laminar_section_sensitivities.rs` specifies Re/Pr finite-difference
comparisons, derivative additivity under subdivision, the original first-section
limit, dimensional k/L partials, short sections and selective endpoint refusal.
These regressions were parsed and API reviewed; native execution remains pending
the resource-blocked constellation build.

## Laminar tube convection with bulk-to-wall viscosity

`SiederTateLaminar` evaluates the mean entrance-region relation
`Nu = 1.86 [Re Pr/(L/D)]^(1/3) (mu_bulk/mu_wall)^0.14` from Matuska and
Zmrhal, KOLEKTOR 2.2 (January 2009), Table 2.4, p. 27
([source](https://users.fs.cvut.cz/tomas.matuska/wordpress/wp-content/uploads/2015/02/Reference_Handbook_KOLEKTOR_012009.pdf#page=27)).
It retains the source's open intervals `0.48 < Pr < 16700` and
`0.0044 < mu_bulk/mu_wall < 9.75`, and its coupled entrance requirement
`[Re Pr/(L/D)]^(1/3) (mu_bulk/mu_wall)^0.14 > 2`. The latter is an actual
admission axis, `Sieder_Tate_entry_factor`, reused in the formula. Unsupported
fully developed states refuse instead of clipping Nu to a constant value.

The additional intervals `1 <= Re <= 2000`, `1 <= L/D <= 1e6` and entry
factor at most `1e6` are explicit implementation limits, not measured validation
bounds. The 25% engineering discrepancy allowance is not a confidence interval.
The model assumes a smooth circular tube, uniform wall temperature and a
single-phase Newtonian fluid. It excludes strong buoyancy, viscous heating,
phase change and non-Newtonian flow.

Re, Pr and k use the mean bulk state; only the denominator viscosity uses the
wall state of that same fluid. The coefficient is a mean over the complete
heated entrance length, with an arithmetic mean bulk temperature difference.
It must not be applied as a local axial coefficient or restarted at each mesh
cell. The existing typed coefficient/Robin lowering and analytic sensitivities
are available. Re and Pr elasticities are 1/3, L/D is -1/3, and viscosity-ratio
elasticity is 0.14; their moving coupled validity boundary is retained.

`tests/laminar_tube_viscosity.rs` supplies independent source-formula anchors,
heating/cooling and length scaling, coupled-domain refusals, finite-difference
partial checks, deterministic replay and typed Robin integration. These tests
verify implementation of the empirical relation, not new experimental evidence.

## Wall properties in developing turbulent tubes

`TurbulentCircularDuctSection::with_property_correction` applies the explicit
liquid or air correction of [Gnielinski (2013), Eqs. (3) and (4)](https://doi.org/10.1016/j.ijheatmasstransfer.2013.04.015)
to the original developing-tube integral. Liquids use
`K=(Pr_bulk/Pr_wall)^0.11`, with the same fluid evaluated at the actual wall
temperature. Air uses `K=(T_bulk/T_wall)^0.45`, with positive absolute kelvin
temperatures. The air exponent is not a generic gas model, and wall viscosity
alone cannot replace wall Prandtl number. Bulk Re, Pr and conductivity retain
their original source state.

The original K=1 constructor is unchanged. The retained upstream/downstream
means remain original K=1 evaluations; `nusselt()` and the coefficient carry the
actual corrected section result. Start zero supplies the corrected whole mean.
Repeated attachment replaces the factor from the original value instead of
compounding empirical corrections. A held correction preserves subdivision
additivity; applying different properties to each section is a local
approximation, not an exact variable-property boundary-layer solution.

Liquid ratios in [0.05,20] and air temperature ratios in [0.5,1.5] are explicit
implementation admissions, not joint validation ranges published in the paper.
Original Re, Pr and positive-endpoint length limits remain active. The final
coefficient composes both model identities, ratio domain, source assumptions
and exact input provenance. Its model discrepancy is unbounded; the K=1
engineering allowance does not validate the corrected mean or local profile.

Analytic coefficient partials retain Re, bulk Pr, conductivity and diameter.
Liquid bulk-Pr differentiation holds wall Pr fixed and includes the +0.11
elasticity; `Pr_wall` supplies the corresponding negative wall partial.
Air supplies `T_bulk` and `T_wall` per kelvin at fixed transport inputs.
Only directions that move a validity endpoint are omitted. The same corrected
coefficient reaches the existing Robin boundary without another heat credit.

Five focused regression definitions in `tests/turbulent_properties.rs` cover
independent 80-digit formula values, original-entrance heat additivity, factor
replacement, complete liquid/air tangents, coordinate provenance and domain
refusals. These are arithmetic and conservation checks; they do not establish
experimental validation or a numerical/model error enclosure.


## Constant-section fin heat transfer

`fin::StraightFinResponse` resolves the one-dimensional steady boundary-value
problem k A theta'' = h P theta with a prescribed base temperature and an
explicitly insulated or convecting tip. Side and tip coefficients may differ.
It reports one base conductance, fin efficiency, signed heat, axial temperature
and the transverse Biot diagnostic. Geometry and coefficients are explicit SI
inputs. The solution uses bounded scalar work without an axial mesh or array
allocation. A stable tanh(x)/x limit handles short fins and zero lateral heat;
decaying exponentials represent long-fin temperatures without cosh overflow.

This is the exact constant-coefficient model, not measured performance or a
fin-array correlation. Callers must admit uniform k/h and negligible transverse
temperature variation. No transient fin inventory, nonlinear distributed
conductivity, radiation, root contact resistance or mutual flow shielding is
inferred. The original analytic reference is Lienhard and Lienhard, A Heat
Transfer Textbook, section 4.5; MIT Unified Thermodynamics section 18.2 gives
the insulated-tip reduction and transverse-Biot assumption.

Four tests in the exact standalone production module were compiled with pinned
Rust 2024 and executed successfully: independent dimensional finite-volume
BVP refinement, original side/tip formulas, signed heat, zero/short/long limits,
physical scaling and input refusal. The finite-volume conductance and tip
errors decrease approximately fourfold across 64/128/256-cell refinement.
This focused kernel execution is not a full crate, workspace or DSR pass.


## Locally nonlinear straight-fin convection

`fin::nonlinear::solve` resolves a quasi-steady axial temperature field with
the original local k(T), side film h(x,T), and independently selected tip film.
Its conservative nodal control volumes include half lateral areas at both
ends. Each axial face consumes the original source's exact integral-mean
conductivity, including interior material knots and the equal-temperature
limit. Side loss uses nodal trapezoidal quadrature. Positive-coefficient
admittance sweeps solve each frozen system in O(N) work with O(N) retained
storage; explicit relaxed Picard iterations resolve the nonlinear laws.

The initial field is the actual base temperature. Every subsequently queried
temperature lies between base and fluid; unused fluid-temperature material
support is not required. Returned side nodes and the optional separate tip
retain their original source payloads without a Clone bound. Base, side and
tip heat use the reported Kelvin states, with a global heat defect and the sum
of absolute non-Dirichlet node defects. A mathematically small axial gradient
that cannot be represented in those states cannot silently carry heat.
Exact thermal equilibrium returns zero heat with the frozen local limiting
conductance. Segments, iterations, all source queries, temperature correction,
heat residual, relaxation and sampled local transverse Biot limits are explicit.
Source-domain failures, exhaustion and cancellation return no partial result.

Six added regression groups and the four original analytic-fin groups compiled
against the exact production modules using pinned Rust 2024 and passed.
The new groups cover constant-law refinement, a nonlinear Kirchhoff closed-form
refinement, a spatial manufactured film and nonlinear tip-only Fourier balance,
equilibrium/insulated support, unrepresentable Kelvin drops, and bounded
source-work/cancellation/refusal. These are implementation checks, not a full
crate or DSR pass, experimental calibration, or an axial error enclosure.
Refine the mesh separately from nonlinear tolerances. Arbitrary callbacks do
not imply solution uniqueness; this path adds no transient fin storage,
radiation, root contact resistance, fluid-temperature field, array interference
or validity for a correlation evaluated on a non-isothermal surface.


## Coupled convection–evaporation component (`feature = "component"`, KM4.1)

`component::ConvectionEvaporationInterface` puts any validity-gated
`CorrelationId` in `fs-convection` behind `fs_ports::Component` and
`fs_ports::PortTangent`, coupling convective heat transfer `h = Nu k / L` via
the Chilton–Colburn heat–mass analogy `Sh / Nu = (Sc / Pr)^(1/3)` to
`fs_thermal::evaporation::surface_flux`'s Stefan binary-film mass transfer.

- **Ports:** `surface_heat` (`Heat`, `EffortIn`), `gas_heat` (`Heat`,
  `EffortIn`), `liquid_stream` (`identified_stream`, `EffortIn`,
  `kitchen_liquid_v1` on `janaf-298.15K-formation`), `gas_stream`
  (`identified_stream`, `EffortIn`, `kitchen_gas_v1` on
  `janaf-298.15K-formation`), and optional `surface_aw` (`SignalIn`, width `1`).
- **Single-counted latent heat & exact conservation:** Liquid enters the
  massless interface at `h_l(T_s)` and leaves as vapor at
  `h_v(T_s) = h_l(T_s) + h_fg(T_s)` on the shared `janaf-298.15K-formation`
  datum. `surface_heat` receives `Q_conv + m_dot * h_fg(T_s)` and `gas_heat`
  receives `-Q_conv`, closing total energy, total mass, and carried `H2O`
  identically to machine precision without double-counting latent heat.
- **Explicit altitude / pressure & single-source boiling refusal:** Total
  ambient pressure `P_atm(z)` is read from `gas_stream[STREAM_PRESSURE]` (never
  hardcoded to `101325 Pa`). Whenever pure water saturation pressure satisfies
  `p_sat(T_s) >= P_atm` (including high-altitude kitchens such as Denver at
  `83.4 kPa`), the interface refuses with
  `ConvEvapError::BoilingThresholdExceeded` so boiling hands off cleanly to the
  dedicated boiling/condensation owner.
- **No-claim boundary:** Sub-boiling binary-film evaporation/condensation only;
  nucleate/film boiling, droplet entrainment, non-ideal gas fugacity, and
  thermal diffusion (Soret/Dufour) are out of scope and refused.

