# CONTRACT.md — `fs-machine`

## Purpose and layer

Layer: **L3 (FLUX)**
Owning Beads:
- `frankensim-ext-machine-elements-eh7r` (`e3.machine_elements`)
- `frankensim-ext-machine-gears-kkc7` (`e3.machine_gears`)

`fs-machine` owns the **machine-element continuum** (element schemas, residuals,
stiffness/compliance evaluations, unilateral event hooks, order-domain excitation
artifacts, fidelity ladders, and failure-mode model cards) and **gear engineering**
(planar and spatial gear families, Law-of-Gearing ratio certificates, three-part
transmission error decomposition, Weber-Banaschek and cyclic-sector mesh stiffness,
ISO 6336 / AGMA 2101 standard conformance receipts, and planetary Willis
composition).

Ownership discipline (enforced by `proposed-manifest-fixture.json`): pure
kinematics reuses `fs-kinematics` and cyclic symmetry reuses `fs-symmetry`.
`fs-machine` does **not** import omitted peer solvers (`fs-em`, `fs-circuit`,
`fs-power`, `fs-control`, `fs-thermal`, `fs-gas`, `fs-acoustics`, `fs-solid`,
`fs-flux`); multi-physics coupling is composed in L6 or one-way adapters.

## Public types and semantics

1. **Core Contract, Cards & Excitation Artifacts (`lib`):** `MachineError`,
   `MachineFrameSpec`, `LengthUnit`, `FidelityRung` (`RigidKinematic`,
   `ReducedCompliant`, `HighFidelityCoupled`), `FailureModeCard`,
   `FailureModeValidityEnvelope`, `OrderPhaseConvention`,
   `OrderExcitationComponent`, `OrderExcitationSpectrum`, `MachineReceipt`,
   and `lint_failure_mode_card`.
2. **Machine-Element Continuum (`elements`, `e3.machine_elements`):**
   - Rolling-element bearings (`RollingBearingSpec`, `RollingBearingKind`,
     `RollingBearingEvaluation`, `evaluate_rolling_bearing`) with Stribeck/Harris
     nonlinear radial-axial load-deflection equilibrium, analytic vs `Dual` AD vs
     FD tangent stiffness verification, `fs-symmetry` cyclic load-zone analysis,
     defect-order excitation (`FTF`, `BPFO`, `BPFI`, `BSF`), and ISO 281 `L_10`
     rating with explicit empirical no-claim flag.
   - Journal bearing Ocvirk/Sommerfeld coupling hook (`JournalBearingSpec`,
     `JournalBearingHook`), active magnetic bearings (`MagneticBearingSpec`),
     compliant flexures (`CompliantFlexureSpec`), PV-limited bushings
     (`BushingSpec`), helical springs (`HelicalSpringSpec`), viscous/nonlinear
     dampers (`ViscousDamperSpec`), elastic shafts (`ElasticShaftSpec`),
     misalignment couplings (`CouplingSpec`), VDI 2230-class bolted joints
     (`BoltedJointSpec`), dry/wet clutches and brakes (`ClutchBrakeSpec`),
     belts/capstans (`BeltCapstanSpec`), roller chain drives (`ChainDriveSpec`),
     lead/ball power screws with self-locking certificates (`PowerScrewSpec`),
     unilateral ratchets/freewheels with complementarity event brackets
     (`RatchetFreewheelSpec`, `evaluate_ratchet_freewheel`), and dynamic seals
     (`DynamicSealSpec`).
   - Unified `MachineElementSpec` canonical round-trip serialization,
     `verify_element_residual_triple` (analytic vs `fs_kinematics::Dual` AD vs
     central FD), and `evaluate_machine_assembly`.
3. **Gear Families, Geometric Checks, TE & Standards (`gears`, `e3.machine_gears`):**
   - Planar profile generators (`InvoluteGearSpec`, `InvolutePairSpec`,
     `CycloidalGearSpec`, `CircularArcGearSpec`) with exact operating pressure
     angle, undercut margin recorded without short-circuiting center-distance
     checks, explicit `"the teeth do not reach each other"` refusal when the
     contact path is non-positive, and interference/contact-ratio checks.
   - Spatial gear families (`SpatialGearFamily`: `Helical`, `DoubleHelical`,
     `StraightBevel`, `SpiralBevel`, `Hypoid`, `WormCrossedAxis`, `FaceGear`,
     `Noncircular`, `StrainWaveHarmonic`) evaluated via 3-D `SE(3)` screw-axis
     kinematics (`SpatialMeshAnalysis`, `analyze_spatial_gear_mesh`) — never by
     planar Euler-Savary analogy (`planar_euler_savary_used = false`), without
     projecting the normal perpendicular to `v_12`, and explicitly reporting
     `certificate_status = "no certificate"`.
   - Strictly separated **Involute Geometric Checks**
     (`InvoluteConjugacyCheck`, `check_involute_conjugacy`, reporting named
     geometric checks passed: `equal_base_pitch`, `contact_ratio_gt_1`,
     `no_interference`, plus any undercut warning, with no sampled ratio
     certificate) vs **Transmission Error Decomposition**
     (`TransmissionErrorDecomposition`, `compute_transmission_error`: unloaded
     kinematic TE, static loaded TE, and dynamic TE / NVH order excitation, plus
     separate `uncertainty_band_rad`).
   - Card-first mesh stiffness (`resolve_mesh_stiffness`,
     `SourcedMeshStiffnessCard`, `SimplifiedWeberBanaschekStiffness`,
     `evaluate_simplified_weber_banaschek_stiffness`): a card that names its
     source comes first; otherwise the simplified trapezoid Weber-Banaschek
     formula is returned under its own name, marked `compared_with_measurement =
     false` and `depends_on_tooth_count = false` (with no fabricated
     high-fidelity factor level).
   - Standard rating formulas (`GearStandardEdition`, `GearStandardRatingSpec`,
     `GearStandardRatingReceipt`, `evaluate_standard_rating`) distinguish ISO
     6336:2019 Method B from ANSI/AGMA 2101-D04 (`Y_J`, `Z_I`), explicitly set
     `standard_conformance_claimed = false` until verified against a
     redistributable worked example, and set `physically_validated_by_standard
     = false` (D6/D9).
   - Tooth-derived contact, 2-D FE stiffness, dynamic TE, and helical flanks
     (`gears::tooth_physics`, `frankensim-rc-1109-root-3gc12.29.74`):
     - Real modified tooth flank curves (`FlankProfileModification`,
       `FlankBump`: tip relief, crowning, smooth bumps, measured profiles) solved
       with exact 3x3 curve-curve contact + outward-rounded Interval Krawczyk
       certification (`GearInterval`, `certify_flank_curve_contact`,
       `FlankMeshCycleReport`) for both external and internal spur pairs.
     - Tooth-count-dependent involute-outline stiffness (exact involute +
       trochoidal fillet + Sainsot-Velex rim foundation + Hertzian line contact)
       compared directly against a 2-D plane-strain Q4 finite-element tooth +
       rim sector (`evaluate_tooth_outline_and_fe_stiffness`,
       `ToothOutlineMeshStiffness`) over the same mesh cycle.
     - Unilateral multi-tooth unloaded & static loaded TE plus true two-inertia
       RK4 time-domain dynamic TE, driven-wheel speed ripple, dynamic load
       factor `K_v`, and dynamic NVH gear-whine harmonics
       (`simulate_tooth_derived_dynamics`, `ToothDynamicTeReport`).
     - Parallel-axis helical gear pairs (`HelicalGearPairSpec`,
       `analyze_helical_gear_pair`, `HelicalGearPairReport`) with 3-D
       helicoidal flank `SE(3)` meshing verification, interval-bounded ratio
       certification, and axial-sliced 2-D FE tooth stiffness. Other spatial
       families without flank surfaces continue to report `"no certificate"`.
   - Planetary composition (`PlanetaryGearsetSpec`, `PlanetaryWillisReceipt`,
     `analyze_planetary_gearset`) with exact Willis cross-check, assembly and
     concentricity checks, `fs-symmetry` planet load-sharing perturbation bound,
     backlash tolerance stack, and `GearTeG2Deck` completeness refusal gate.

## Invariants

- All machine-element tangent stiffnesses and residuals satisfy analytic == AD
  (`< 1e-12`) == central FD (`< 1e-6`).
- Compatible-base-pitch noninterfering ideal involutes pass the named geometric
  checks (`equal_base_pitch`, `contact_ratio_gt_1`, `no_interference`) and yield
  zero unloaded kinematic TE (`< 1e-13`).
- Spatial gear families never invoke planar Euler-Savary formulas, never project
  the contact normal perpendicular to `v_12` to force a zero residual, and
  explicitly report `certificate_status = "no certificate"`.
- Standard rating receipts (`ISO 281`, `ISO 6336`, `AGMA 2101`) always set
  `physically_validated_by_standard = false` unless independent held-out test
  evidence is supplied outside the formula checker.
- Hard resource bounds: `MAX_ELEMENTS = 256`, `MAX_ROLLING_ELEMENTS = 128`,
  `MAX_TEETH = 1_000`, `MAX_MESH_SAMPLES = 4_096`, `MAX_HARMONICS = 64`,
  `MAX_PLANETS = 32`.

## Error model

All fallible entry points return `Result<_, MachineError>` with explicit, typed,
stable error codes (`InvalidInput`, `BoundExceeded`, `DuplicateId`,
`FrameOrUnitMismatch`, `CardValidityViolation`, `UndercutOrInterference`,
`ConjugacyViolated`, `IncompleteG2Deck`, `LimitOrFailureExceeded`,
`ResidualVerificationFailed`, `Kinematics`, `Symmetry`, `ParseError`,
`Cancelled`). No panics on invalid inputs.

## Determinism class

Same-ISA bitwise deterministic IEEE-754 arithmetic: fixed traversal order,
canonical key sorting, zero `f64::powi` calls, and deterministic SHA-256 receipt
digests with signed-zero canonicalization.

## Cancellation behavior

Cooperative cancellation callback (`&mut impl FnMut() -> bool`) is polled across
bearing equilibrium iterations, assembly sweeps, mesh-cycle conjugacy/TE loops,
and planetary/sector analyses, returning `Err(MachineError::Cancelled)` with
zero partial publication.

## Unsafe boundary

`#![forbid(unsafe_code)]` across the entire crate and all integration tests.

## Feature flags

No optional Cargo features; all dependencies remain strictly within the declared
`fs-machine` edge set of `proposed-manifest-fixture.json`.

## Conformance tests

- `crates/fs-machine/tests/machine_elements_e3.rs` (`e3.machine_elements`):
  schema round-trips, analytic/AD/FD residual & stiffness triple checks,
  Stribeck rolling-bearing closed-form oracle & cyclic symmetry, defect-order
  excitation with clock/phase conventions, failure-mode card lint refusals,
  ratchet/freewheel unilateral complementarity events, power-screw self-locking,
  capstan/belt/chain/clutch/bolt/seal/flexure/shaft oracles, bounds (`max+1`),
  frame/unit mismatches, cancellation, and bit-exact replay.
- `crates/fs-machine/tests/machine_gears_e3.rs` (`e3.machine_gears`):
  ideal involute constant-ratio G0/G1 oracle, undercut & internal interference
  refusals, cycloidal & circular-arc profiles, all 9 spatial gear families
  certifying `SE(3)` `n.(v_2 - v_1) = 0` without Euler-Savary, Law-of-Gearing
  vs 3-quantity TE separation, Weber-Banaschek + `fs-symmetry` sector stiffness
  ladder, ISO 6336 & AGMA 2101 worked-example conformance with epistemic
  `physically_validated_by_standard = false`, planetary Willis + load-sharing
  cross-check, G2 deck completeness refusal, bounds, cancellation, and replay.

## No-claim boundaries

- `fs-machine` does **not** perform coupled multi-body time integration,
  full 3-D contact FEM, elastohydrodynamic lubrication PDE solves, or acoustic
  radiation solves (those compose at L6 from `fs-mbd`, `fs-contact`, `fs-tribo`,
  `fs-solid`, and `fs-duct`/`fs-bem`).
- Standard rating implementations (`ISO 281`, `ISO 6336`, `AGMA 2101`) earn
  numerical `StandardConformanceReceipt` verification only; physical fatigue or
  pitting life validation requires independent held-out experimental evidence
  (D6/D9).
- A definition-only or incomplete gear TE deck lacking geometry, flank error,
  load, or support compliance is strictly refused from G2 promotion.
