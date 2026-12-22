# CONTRACT.md — `fs-kinematics`

## Purpose and layer

Layer: **L3 (FLUX)**
Owning Bead: `frankensim-ext-kinematics-config-graph-krc5` (`e1.configuration_graph`)

`fs-kinematics` owns **purely geometric and velocity-level kinematic constraints**
on `SE(3)` (via `fs-ga` PGA motors and Lie-group poses) and its planar subgroup
`SE(2)`. It keeps the workspace crate graph acyclic by remaining strictly free of
elasticity and dynamics (`fs-mbd` depends on `fs-kinematics`, never the reverse).

## Public types and semantics

1. **11-Joint Catalog (`joints`):** `JointKind` (`Revolute`, `Prismatic`,
   `Cylindrical`, `Universal`, `Spherical`, `Planar`, `Screw`, `RackAndPinion`,
   `GearPair` with ratio, unilateral backlash band, and passive mesh-stiffness
   metadata hook, `CamFollower` with `CamProfileLaw` smooth lift/velocity/
   acceleration/jerk export, and `PinInSlot` Geneva-class slot stops),
   `JointSpec`, `JointEvaluation`, `UnilateralAdmissibility`,
   `JacobianVerificationReceipt`, `evaluate_joint`,
   `verify_joint_jacobian_triple`, and `CertifiedSheafRestriction`.
2. **Nonlinear Configuration Graph, Holonomy & Continuation (`graph`):**
   `BodyNode`, `ConfigurationConstraintGraph`, `ConstraintRankReport`,
   `SystemConstraintEval`, `PrescribedLoopEdge`, `LoopHolonomyEntry`,
   `HolonomyReport`, `compute_loop_holonomy`, `BranchSign`, `PlanarFourBar`,
   `FourBarAssembly`, `FourBarContinuationReceipt`, `MonodromyReport`, and
   `audit_covering_monodromy`.
3. **Nonholonomic Pfaffian Distributions (`nonholonomic`):**
   `PfaffianWorkConvention`, `PfaffianModel`, `NonholonomicDistributionReport`,
   `PositionalReductionCertificate`, `analyze_pfaffian_distribution`, and
   `attempt_positional_reduction`.
4. **Tangent Rigidity, Dual Self-Stress & Spectral Health (`rigidity`):**
   `SpectralHealthConvention` (lossless round-trip canonical serialization),
   `WhiteningMetrics` (`G > 0, W > 0`, unit-rescaling invariant `J_tilde = W^{1/2} J G^{-1/2}`),
   `EigenEnclosure`, `RankDisposition` (`Certified` vs near-singular `Unknown` band),
   `TangentRigidityReport` (Maxwell–Calladine index falsifier, `N_V` / `N_C` spectra
   cross-checked against L1 `fs-spectral` `symmetric_eigenvalues` and `EigenService`),
   `SecondOrderMobilityReport` (`SecondOrderRigid` vs `FiniteFlexWitnessed`),
   `SingularityMarginMonitor` (hysteresis + `fs-spectral::propagate` color demotion +
   explicit `NullityShiftDetected`), and exact G1 oracles (`BennettFourBar`,
   `BricardThreefoldSixBar`, `build_planar_toggle_two_bar`).
5. **Geneva Intermittent-Motion Retention (`geneva`):**
   `GenevaSpec` (closed-form ideal G1 oracle for 3..=16 stations), interval-certified
   engagement/disengagement transition events (`detect_geneva_transitions`),
   `IdealFormClosureCertificate` (strictly zero-clearance bilateral active mode with
   interval Farkas conic duality witness + whitened spectral margin from `rigidity`),
   and `DwellRetentionCertificate` (global box reachability over declared clearance,
   wear, compliance, torque, impulse, friction, and active-arc intervals).
6. **Trochoid, Constant-Width, Wankel Four-Object & Rolling Nonholonomic Kit
   (`trochoid`, `frankensim-ext-machine-trochoid-kit-z4mq`, `e3.trochoid_geometry`):**
   `ConstantWidthCurve` (Reuleaux odd-sided polygons and strictly convex smooth
   Fourier support-function curves with Barbier perimeter and Blaschke-Lebesgue
   checks), `TrochoidSpec` (derived epitrochoid/hypotrochoid/peritrochoid paths
   with SHA-256 `SymbolicDerivationReceipt`), `WankelGeometryKit` (four distinct
   certified objects: ideal apex epitrochoid, finite seal-tip center & contact
   loci, parallel-offset housing bore with concave-waist cusp guard, non-constant-width
   conjugate inner-envelope rotor flank, apex/side/corner-seal sliding kinematics &
   normal-force hook, and `V(alpha)` oracle + Green's-theorem quadrature), and the
   strictly separate `RollingConstantWidthSpec` Pfaffian no-slip nonholonomic
   rolling family with certified slip/loss-of-contact branch-switch transitions.
7. **Frames, Dual AD & Planar Poses (`lib`):** `KinematicsFrameSpec`,
   `LengthUnit`, `Dual`, `Se2Pose`, and `KinematicsError`.
8. **Four-bar linkages from target positions (`synthesis`):**
   `synthesize_four_bar(positions, limits, goal, cancelled)` takes three to five
   `BodyPosition`s of a body and returns the four-bar linkages whose coupler
   carries it through all of them in the order given (Burmester's problem).
   `LinkageLimits` says where the pivots may be, how long the links may be and
   the smallest transmission angle; `LinkageGoal` is the smallest linkage or the
   best transmission angle. `LinkageSynthesis` holds at most eight
   `SynthesizedLinkage`s, best first and for three or four positions no two
   with all pivots within a tenth of their size, each a `PlanarFourBar` with its branch,
   its pivots, its crank angle at every position and `body_at`, and says why
   the others were discarded: too long or short, to be taken apart on the way
   (`Discard`), another order, or jammed.

## Invariants

- Every joint in the 11-joint catalog exposes exact finite constraints
  `C_e(M_i, M_j, p_e)`, analytic Lie-algebra body-twist Jacobians `[J_i, J_j]`,
  forward-mode dual-number AD Jacobians, central finite-difference cross-checks,
  exact catalog nullities `6 - m_e`, and dual reaction wrenches
  (`W_i = -J_i^T lambda`, `W_j = -J_j^T lambda`) with zero virtual work on
  admissible rigid motions.
- `ConfigurationConstraintGraph::configuration_identity_hex` is invariant to
  body/joint declaration permutation and canonicalizes signed zeros.
- Loop holonomy is composed non-commutatively in `SE(3)` / PGA `Motor` and
  invokes `motor_log` only strictly inside its principal chart reach
  (`|theta| < pi - margin`).
- Nonholonomic Pfaffian constraints stamp `PfaffianWorkConvention::LagrangeDAlembert`
  (zero virtual work on `ker A(q)`) and strictly refuse positional reduction
  whenever Lie-bracket curvature is nonzero (`dim D_1 > dim D_0`).
- A linkage is returned only if one turn of the crank in one direction passes
  every position in order, on one branch, with the transmission angle above the
  limit all the way. `position_error_m` and `angle_error_rad` are measured by
  closing the finished linkage at each crank angle, not taken from the solver.
- `LinkageVerdict` keeps four answers apart. `Impossible` is a proof: for five
  positions interval Newton has isolated every real root of the quartic that
  gives the pivots; for three or four positions interval arithmetic has
  excluded every piece of the permitted region. `NoneUsable` (five positions):
  all linkages are known and each is discarded with its reason. `NoneFound`
  (three or four positions): a search of the stated spacing found nothing,
  which proves nothing. `Found`: the linkages.
- Hard resource bounds: `MAX_BODIES = 128`, `MAX_JOINTS = 256`, `MAX_LOOPS = 64`,
  `MAX_CONTINUATION_STEPS = 4_096`, `MAX_PFAFFIAN_DIM = 12`.

## Error model

All fallible entry points return `Result<_, KinematicsError>` with explicit,
typed refusals (`InvalidInput`, `BoundExceeded`, `DuplicateId`, `UnknownBody`,
`FrameOrUnitMismatch`, `Ga`, `SingularOrUnconverged`, `InfeasibleAssembly`,
`OutsideLogChartReach`, `NonholonomicFrobeniusRefusal`, `SheafAxiomViolated`,
`JacobianVerificationFailed`, `Cancelled`). No panics on invalid inputs.

## Determinism class

Same-ISA bitwise deterministic IEEE-754 arithmetic: fixed traversal order, no
`f64::powi` in deterministic paths, canonical sorted ordering of bodies and
joints, and deterministic SHA-256 configuration identities (staying strictly
within the declared `proposed-manifest-fixture.json` dependency set).

## Cancellation behavior

Cooperative cancellation callback (`&mut impl FnMut() -> bool`) is polled across
system assembly, fundamental-loop holonomy audits, Newton loop-closure
iterations, branch continuation sweeps, and monodromy loops, returning
`Err(KinematicsError::Cancelled)` with zero partial publication.

## Unsafe boundary

`#![forbid(unsafe_code)]` across the entire crate and all integration tests.

## Feature flags

No optional Cargo features; all dependencies remain strictly within L0..L3 and
UTIL of the Franken-only dependency graph.

## Conformance tests

`crates/fs-kinematics/tests/configuration_graph_e1.rs` verifies:
- G0: all 11 joints analytic vs AD vs FD Jacobian triple agreement, catalog
  nullities, unilateral bounds, smooth cam derivatives, and sheaf axioms.
- G1: non-commutative `SE(3)` commutator holonomy vs additive cocycle gap,
  cut-locus chart reach refusal, Grashof four-bar closed-form vs Newton branch
  continuation on `Plus`/`Minus` branches, singularity-free `k:1` & `Spin(3)`
  monodromy permutations, and Frobenius refusals (`[2,3,3]`, `[2,3,4]`) vs
  integrable admission (`[2,2,2]`).
- E1 gate: overconstrained 3-D four-bar (`GK = -2`, `nullity = 1`,
  `global_mobility_certified = false`), permutation-invariant BLAKE3 replay,
  cancellation, frame/unit mismatch refusal, and capacity bound enforcement.

`src/synthesis/tests.rs` verifies the linkage synthesis:
- G0: the same task moved, turned and scaled has the same linkages; every
  reason for discarding is seen again when the linkage is walked through.
- G1: five positions of a known linkage give that linkage back.
- G2: the pivots printed by Al-Widyan, Angeles and Cervantes-Sánchez, "The
  Burmester problem for four-bar linkages", Trans. CSME 32(2), 2008. One pair
  printed there misses its own fourth position by 0.088 mm; the test holds the
  pair proven here.
- Positions without any pivot pair are called impossible by both proofs.

## No-claim boundaries

- **NO best linkage for three or four positions:** those are sampled, and the
  best samples are improved step by step. The first linkage returned is good,
  not proven best. The later ones are the best others the samples hold. For
  five positions the list is complete.
- **NO exactness beyond the numbers given:** with five positions the pivots are
  proven for the positions exactly as written. Rounding a position by a
  micrometre can move a pivot much further, or remove it.
- **NO linkages with sliders, no gears, no clearance, no forces:** only four
  revolute joints. `sliders` counts straight-line solutions that were found and
  not used.

- **NO elasticity:** `fs-kinematics` never solves stress, strain, deformation,
  or flexible-body equations and never depends on `fs-solid` or `fs-material`.
  `GearPair::mesh_stiffness_hook_n_per_m` is passive metadata only.
- **NO dynamics:** `fs-kinematics` never integrates inertia, momenta, or
  equations of motion and never depends on `fs-mbd` or `fs-machine`.
- **NO false global mobility claim:** Grübler–Kutzbach mobility and instantaneous
  Jacobian nullity are reported separately with `global_mobility_certified = false`.
- **NO false sheaf claim:** A sheaf restriction map is attached only after
  explicit locality and gluing verification succeeds.
- **NO false H^1 or finite-mobility claim:** Neither `ker J` nor `ker J^T` is
  labeled `H^1` (`h1_cohomology_claimed = false`), and first-order tangent
  rigidity never certifies finite mobility (`finite_mobility_certified = false`).
  Near-singular eigenvalues intersecting `[zero_band_lower, zero_band_upper]`
  emit `RankDisposition::Unknown` rather than fabricating a certified rank.
- **NO conflation of ideal form-closure and real-clearance retention:**
  `certify_ideal_form_closure` refuses any nonzero clearance with
  `GenevaRefusal::NonzeroClearanceRefusesFormClosure`, refuses one-sided
  degenerate contact modes, and fails closed inside the transition guard band.
