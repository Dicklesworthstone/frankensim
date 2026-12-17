# fs-scenario — CONTRACT

The boundary-condition and load-case ALGEBRA (plan patch Rev D): a
`Scenario` is a typed value answering "what is being done to the domain?"
— with dimensional analysis on every value, provenance (seed + canonical
IR), and admission-time validity checks that catch the class of mistakes
no solver can fix.

Ambition tags: typed BCs/frames/signals/combos [S]; seeded ensembles
(Dryden, Kanai–Tajimi, Carreau bands) [S]; canonical IR [S]; persistent entity
identity with rebinding receipts [S].

## Geometry-bound spatial boundary-condition fields (`spatial_bc`, bead `frankensim-sj31i.40`)

`spatial_bc` extends the uniform typed scalar/vector/tensor execution lanes with geometry-bound spatially varying boundary fields (`SpatialBoundaryField`, `BoundarySupport`, `AdmittedSpatialBcToken`). Every profile carries explicit rank (`Scalar`/`Vector`/`Tensor`), SI `Dims`, `ComponentFrame` (`WorldCartesian`, `NamedFrame(FrameId)`, `SurfaceNormalTangent`), `NormalConvention` (`OutwardUnit`/`InwardUnit`), `OrientationParity`, and optional `TimeModulation`, and is refused without an explicit validated `BoundarySupport` (positive quadrature measure weights and right-handed orthonormal surface triads). `admit_spatial_bc` enforces the `(Physics, BcKind)` rank/dimension/parity contract (keeping integrated totals such as `MassFlowInlet` distinct from pointwise flux densities) and emits structured `SpatialBcDiagnostic` records naming expected rank, dimensions, frame, support, measure, sign convention, and suggested repair. `certify_profile_integral` / `normalize_profile_to_total` certify and normalize surface flux integrals against declared totals; `verify_chart_seam_consistency` checks world-frame continuity across multi-chart atlas seams; `conservative_transfer_to_support` transfers fields across coarse/fine or remeshed supports with exact componentwise surface-integral conservation; and `to_canonical_bytes`/`from_canonical_bytes` provide deterministic canonical wire round-trips. Verified in `crates/fs-scenario/tests/spatial_bc.rs`.

## Oriented scalar execution

`ScalarPayload::oriented_scalar_at` shares the existing scalar history and
frame evaluator while retaining reflection parity in `ScalarSample`. Proper
rigid frames leave ordinary scalars and pseudoscalars numerically unchanged;
the consuming physical adapter must still admit the required parity and
normal convention. Reflected frames are not introduced. `scalar_at` remains
even-only, so electric and thermal consumers do not silently accept oriented
magnetic flux. Both paths retain the original quantity, source, reference,
basis, physical-time frame and cancellation requirements.

## Purpose and layer

Layer **L3** (FLUX support). Runtime deps: `std`, fs-blake3, fs-qty,
fs-rand, fs-cheb, fs-exec, fs-ga, fs-ivl, fs-motion, fs-math, fs-rep-nurbs. The Design Ledger stores scenarios
as canonical IR artifacts; that integration lives ABOVE L3 (fs-ledger is L6) and is
exercised here through a dev-dependency in conformance tests only.
Consumers: fs-solid, fs-flux, fs-lbm, fs-uq, fs-regime, the milestone
flagships.

## Public types and semantics

- `gesture::path` (IRP M5.3-W2a) binds commands to the existing
  `assembly::ParameterPath`. Writable declarations are the union of typed
  configuration assignments; geometry/material values are not implicitly
  writable. Conflicting dimensions, unknown paths, duplicate command ownership
  and value/parameter dimension mismatch refuse by path. Structured bow/fret/
  termination commands retain component units in GestureValue and use their
  reserved dimensionless command keys. `resolve_aliases` records the original
  schedule hash, immutable description hash and resulting schedule. All sixteen
  v1 aliases resolve by canonical parameter key in declared part order (root
  first); out-of-count indices refuse. The alias vocabulary is isolated here;
  new consumers bind exact paths, not numeric member aliases.

  V1 canonical bytes and derive-key domain remain unchanged. V2 encodes
  `param`, entity token, key and six signed SI exponents; tracks sort by entity
  token then key. Its separate v2 domain prevents cross-version identity reuse.
  V2 decoding demands exact canonical bytes; v1 parsing retains its historical
  behavior. Legacy-only constructors remain compatibility adapters for existing
  callers. Mixed alias/path construction refuses until explicitly resolved.
  No path moves a mechanism or provides conservative state projection (M5.3-W2b).
  Work is synchronous admission over supplied data with no partial publication;
  encoded counts are bounded by the available records before allocation.
  G0 `gesture_paths` checks all aliases, exact round trips, units, unknown paths,
  cap/cap+1, migration identities and independently pinned committed v1 corpus
  hashes; G5 checks ordering and persistent identity under display renames.

- `performance` (IRP M6.2-W1) is a frozen v1 sidecar bound to one Assembly
  Description hash, raw SMF bytes, note-chart/policy and dynamics hashes, and a
  declared observation-prior hash. Format 0/1 import uses bounded pure-Rust
  parsing and the ceiling of the complete rational PPQ tempo integral. Running
  status and velocity-zero note-off are supported. SMPTE, overlap/polyphony,
  SysEx, undeclared channel commands, missing mappings/tempo/dynamics and budget
  excess refuse. Named configurations, explicit velocity bins, physical control
  ranges and controller rules determine scalar root-level player commands;
  physical part states, tissue prestress, rest aperture and string tension
  prescriptions refuse. Structured articulation needs its own declared adapter.
  A MIDI note never becomes a frequency. Fixed controls cite measurements or
  authored performance; free controls declare objective/domain and must carry
  resolved SI values plus evaluation receipts before lowering. Lowering returns
  the gesture schedule and render provenance retaining all receipts. Consumers
  must retain that provenance beside the rendered artifact. Decoding requires
  the original hashed interpretation inputs. Work is synchronous, capped before
  score allocation, and publishes no partial artifact; model evaluation and its
  cancellation belong to fs-couple. G0 tests `performance::pf_001`–`pf_011`
  cover exact ticks, caps, named refusals, command ownership and provenance;
  G5 covers canonical replay. No score import establishes specimen fidelity,
  asymptotic onset, spectral agreement, or calibration authority.

- `assembly::generators` (IRP M6.1-W2) admits measured `BoreProfile`,
  `OutlineWithHoles` and `ArchingSurface` tables. Each observation retains exact
  SI binary64 values, absolute bounds, row citation and method. Missing rows
  require a nonempty `test-fixture:` label and an explicit assumed bound;
  ideal cylinder/cone bores, rectangular outlines and planar surfaces
  also require fixture labels. `Generator::require_specimen` refuses fixtures;
  row resolution, authenticity and fidelity admission remain consumers' work.
  The ordered `BoreProfile.v1`, `OutlineWithHoles.v1`, `ArchingSurface.v1`
  vocabularies use existing Parametric records: dimensioned value/lower/upper
  quantities and losslessly hex-encoded metadata in legal parameter tokens.
  A three-bit metadata mask preserves source signed zeros across the existing
  assembly quantity codec's zero canonicalization.
  Recognized tables are reconstructed/revalidated on assembly admission. No
  wire-layout, schema version or scenario-IR bytes change.

  Bores use degree-one or measured-derivative cubic Hermite NURBS (smooth
  interpolation orders 2 and 4). Explicit sampling inserts stations without
  removing observations and returns bounded conical segments. `volume` is an
  analytic frustum sum only for the piecewise-conical model; cubic geometry
  requires an explicit sampling rung. Polygon outlines retain real openings,
  source vertex bits, exact-sign intersection/containment checks and exact
  binary64-to-rational degree-one `TrimmedPatch` charts. Coordinates outside the
  i128 rational domain or the 1e12 m predicate envelope refuse; subsequent exact
  trim operations inherit fs-rep-nurbs's bounded exactness domain. Areas and
  volumes propagate outward interval bounds without independence assumptions.

  Arching consumes complete measured x/y contour grids, optional independent
  positive thickness and an explicit reference/load state. Its shared immutable
  `NurbsSurface` is a tensor degree-one graph: C0 cell seams, formal order 2,
  no inferred smoothness or unloaded shape. Raw knot queries return original
  observation bits. Derived fields retain contributing source dimensions;
  their uncertainty follows material span/cell coordinates, not registration
  at a fixed unknown physical location. Measurement bounds do not include
  unmeasured interpolation/model discrepancy. Unknown dimensions have no default.
  There is no fs-mesh/fs-plate runtime dependency: polygons feed the existing
  planar mesher, and shared NURBS graphs feed fs-plate's existing arching lift.
  Measured thickness gets its own degree-one graph on the same knots, and
  `thickness_at` evaluates it. fs-plate's `from_measured` lowering (its
  optional `scenario` feature) therefore shares one interpolant per field with
  this crate; nothing is refitted downstream.
  Metadata construction is synchronous and capped before traversal; bore
  sampling polls before allocation and per station/segment without publishing
  partial results. Tests `ag_001`–`ag_012` in `assembly_generators.rs` cover G0
  bit preservation/refusals/bounds/caps, G1 quantities (1e-12 relative) and
  3-rung orders (±0.2), and G3 mesher/lift reuse. No acoustic equivalence,
  calibration authority, global topology certificate or specimen fidelity is
  implied by these generators.

- `assembly` (IRP M6.1-W1a; frozen at `scenario.assembly` v2 under bead
  `frankensim-rc-1109-root-3gc12.11.6`) is the generic, frozen `scenario.assembly`
  v2 sidecar bound to the exact canonical scenario IR hash (route B), superseding
  legacy v1 with an explicit receipted `AssemblyDescription::migrate_v1` migration
  (`LEGACY_ASSEMBLY_DESCRIPTION_SCHEMA_VERSION = 1` -> `ASSEMBLY_DESCRIPTION_SCHEMA_VERSION = 2`,
  artifact kind `scenario-assembly-v2`). V2 adds a canonical length-framed named
  typed-extension channel supporting the promoted `draft-assembly` section
  (`AssemblyDescription::from_draft` / `with_draft` / `draft`) while refusing unknown
  section names explicitly via `AssemblyError::UnknownSection`. Direct v2 decoding
  refuses legacy v1 bytes (`UnknownVersion { found: 1 }`), while `migrate_v1` emits
  an immutable `AssemblyMigrationReceipt` (`old_hash`, `new_hash`, rule
  `PromoteV1ToV2WithExtensionChannel`) that `Performance::from_v1_bytes_and_rebind`,
  `Performance::rebind_migrated_description`, and `gesture::rebind_migrated_aliases`
  consume to re-bind downstream artifacts without losing provenance. Its parts
  cover strings, shells, solids, ducts, cavities, valve patterns and driven
  bodies; interfaces cite power-port schemas or contact/glue laws by content
  identity. Geometry names a parametric generator with dimensioned values or
  an imported fingerprint/representation/source row. Materials cite a card,
  physical query point, frame/layer and explicit `Unknown { property, bound }`
  values; `require_known` refuses attempts to default an unavailable property.
  `ParameterPath`, dimensioned `ParameterKey`, `ConfigurationState` and reserved
  `StateProvenance` have one definition in `assembly.rs` for downstream gesture,
  performance, anatomy, validity and coupling consumers. Structural admission
  checks references, dimensions, finite quantities, duplication, named
  provenance, an explicit reference/load state and caller-selected caps.
  Canonical bytes use shortest-round-trip finite quantity strings and six SI
  exponents. The catalog transport replays existing identity operations and
  compares every receipt; display renames preserve entity/parameter identities.
  `ToleranceSource::{Measured,Reconstructed}` name their ledger row and method
  or reconstruction route, with non-empty-field checks. These fields live in
  the new sidecar: the old positional `scenario.ir` has no catalog/tolerance
  encoding. `attach_to_ir` retains exact source and canonical identities and
  an `AssemblyAttachmentReceipt` naming every applied dimension,
  canonicalization, preservation and attachment rule (`AttachAssemblyV2`).
  The additive `scenario.ir` minor bump adds `Physics::{RigidBody,Contact}` and
  optional `Environment::{relative_humidity,fluid_medium}` (omitted when `None`
  from both IR and `Debug` formatting so existing v1/v2 decode, canonical hashes,
  and benchmark receipt hashes are bit-identical).

  G0/G3/G5 tests in `tests/assembly_description.rs` (`ad_001`–`ad_013`) cover every
  part/interface kind, round-trip bytes/hash, IR pins, typed refusals, cap/cap+1,
  rename receipts, bounded decoding, `v1 -> v2` migration + `Performance`/gesture
  re-binding (`ad_012`), and promoted `draft-assembly` + unknown-section refusal
  (`ad_013`). `sc_013_measured_tolerance_source_minor_bump_decodes_prior_with_receipt`
  and `sc_014_rigid_body_contact_physics_and_environment_minor_bump` cover the
  additive authority/attachment and environment/physics minor-bump routes.
  This pure, finite metadata codec performs no simulation, file I/O, material
  resolution or geometry reconstruction; it has no unsafe boundary or new runtime
  dependency. No scientific validity, calibration authenticity, module-domain
  admission, legal source rights or playable instrument is implied. Rendering
  and its cancellation/refinement obligations remain downstream; no runtime
  kernel or mandatory compute scope is introduced by this schema item.

- `assembly::draft::JointKind::Free` admits an unconstrained root joint whose
  parent is the assembly root. The child part retains its declared initial
  world pose and linear/angular velocity. A free joint has a zero axis and
  refuses scalar pitch, limits, damping, stiffness, spring, and rest parameters.
  The promoted `draft-assembly` wire appends joint-kind tag `4`; existing tags
  `0`–`3` and existing assembly bytes are unchanged. Admission and serialization
  declare the state only; the `fs-mbd` owner and `fs-system` lowering supply the
  dynamics. `assembly_draft` checks full state/wire round trips and refusals;
  `draft_wire` pins all five joint-kind tags.

- `acoustic` — description-only types for composing generic physics
  (`AmbientGas`, `PrestressedString` as a 1-D prestressed waveguide
  with an optional moving attachment end,
  `ViscothermalDuct` (a `CylinderSegment` is a cylinder or a
  linear taper; `wall` is a locally reacting
  `LocallyReactingWall` or rigid), `ToneHole` (`open_fraction` σ is the
  TMM/ODE vent mix, not a bool), `Pluck`, `BowStroke` as Stribeck
  friction, `BeatingReed` as a Bernoulli aperture with explicit effective
  mass/stiffness and finite nonnegative viscous damping ratio, `RadiatingPlate` as a
  compact modal monopole, `ThinPlate` as an orthotropic panel whose
  modes are not data, `UnilateralObstacle` as a distributed contact
  profile, `ContactTexture` as a declared self-affine height spectrum,
  `RayleighParams`, `VolumeVelocityPulse`, `Listener`,
  `HelmholtzCavity`, `AcousticAssembly`). `AmbientGas` carries an
  explicit relative humidity in `[0, 1]`. `UnilateralObstacle`
  carries Hunt–Crossley `χ`. `ThinPlate` carries in-plane
  pretension and a clamped-edge flag. Its optional `IsotropicPlateThermal`
  supplies specimen temperature, expansion, specific heat, and conductivity
  for a declared Zener approximation. Absence means unavailable/unclaimed
  thermoelastic loss; it never selects a metal from density. A retained material
  state identity is a citation, not an authority upgrade. A guitar or clarinet is a
  filled assembly, not a crate and not a type. Realization lives
  in `fs-couple`.
  `ThinPlate::kelvin_voigt_bending` declares proportional isotropic bending
  viscosity through `IsotropicPlateBendingViscosity`: uniaxial eta [Pa s], an
  angular-frequency applicability band and an optional material-state citation.
  The assumed viscous plane-stress tensor is `(eta/E)` times the elastic
  tensor, with the same Poisson ratio. This selects bending strain-rate loss
  and requires zero authored modal damping. Thermoelastic and radiation losses
  remain separate; callers must avoid counting an already included mechanism
  twice. Material resolution, modal projection and band checks live in
  `fs-couple`. No general anisotropic viscosity, finite-amplitude membrane
  viscosity, evolving temperature or phase transition is implied.
  `PrestressedString::kelvin_voigt_bending` optionally carries a
  `KelvinVoigtBending` descriptor: viscous flexural stiffness `eta I` [N m² s],
  an angular-frequency applicability band, and an optional material-state citation.
  It selects bending strain-rate dissipation instead of authored modal internal
  loss, retaining separate air drag; authored Rayleigh or
  nonzero internal damping alongside it refuses during realization. This remains
  data only. Material resolution, band admission and modal projection live in
  `fs-couple`; no instrument-specific or second viscoelastic solver is introduced.
  `PrestressedString::relaxation_bending` instead declares a
  `PronyBending`: equilibrium EI remains on the string, with an owned spectrum
  of nonnegative relaxing EI / positive relaxation-time branches, a frequency
  band, optional source identity and explicit source-property pairs for rebinding.
  Empty and zero-strength spectra are elastic. `PrestressedString` is cloneable
  and borrowed by the realizer; it is no longer `Copy`. The spectrum selects
  causal bending memory, excludes other authored
  material loss laws, and retains separate air drag. The first realizer assumes
  a fully relaxed held pluck and fixed material state; axial relaxation and
  arbitrary pre-release loading histories are not represented by this descriptor.
  Without a selected constitutive loss law, `damping_ratio` explicitly declares
  a finite nonnegative constant modal ratio in addition to air drag. Zero is a
  no-internal-loss assumption, not evidence that a material is lossless. Elastic
  stiffness does not imply a hidden damping coefficient, and a single authored
  ratio does not select a Maxwell spectrum. Rayleigh remains an explicit override
  of the complete modal loss sum. These authored choices are reduced models,
  not source-backed material measurements.
- `signal::TimeSignal` — `Constant`, `Ramp` (finite strict interval, clamped;
  stable convex interpolation; the vessel tilt
  `(ramp 0deg 65deg 3s)`), `Table` (strictly increasing times + declared
  `Interp` contract: Linear/Hold, clamped ends), `Chebfun` (fs-cheb
  function object), and `Chirp(LinearChirp)`. Every signal knows its `Dims`.
  `LinearChirp` authors `offset + amplitude*cos(phase)` with frequency in Hz,
  a phase in radians at its original start time, and matching dimensions for
  offset/amplitude. Frequency varies linearly over a finite declared interval;
  before/after it, the endpoint tone continues without resetting phase or
  clamping the waveform. Equal frequency endpoints give a continuous pure tone.
  DD integrated-cycle arithmetic reduces whole cycles before conversion to
  radians, retaining fractional cycles on long clocks. Evaluation has fixed
  work and no allocation; unrepresentable phase/derivative/output arithmetic
  refuses. These are numerical estimates, not interval enclosures.
  Analytic first/second derivatives feed translating and tilting frames;
  nonzero changing sweeps refuse second derivatives at their rate-change knots.
  `LinearChirp::resolved_step_end` limits a proposed physical interval by an
  explicit maximum cycles-per-step allowance and its next frequency-slope join.
  The interval duration times its maximum instantaneous frequency must fit the
  allowance; `DEFAULT_MAXIMUM_CYCLES_PER_STEP` is 1/16. Rising sweeps use an
  analytic quadratic limit, including sweeps starting at DC, rather than a
  tiny step chosen from a distant final frequency. Falling sweeps and both
  endpoint tails retain their actual frequency. DC and zero amplitude need no
  frequency subdivision. Returned endpoints are fixed points when admitted
  again; unrepresentable positive advances refuse. This is source-resolution
  control, not antialias filtering or a solution-error/bandwidth certificate.
  `LinearChirp::admits_sampled_step` admits a fixed physical duration without
  changing its scaling or sample time. It bounds frequency over the outward
  envelope `sample_time +/- duration`, then charges only one duration, so an
  endpoint, midpoint or other within-step sample shares the same safe rule.
  The local envelope preserves early low-frequency sweep segments and permits
  crossing joins when the source is resolved. The prepared-frame counterpart
  visits only its retained ancestor chain, polls cancellation, and scales each
  chirped tilt's allowance by `1/max(1, abs(amplitude_rad))` to bound individual
  angular travel. Both successful paths allocate nothing; composed motion and
  solver error retain their separate accuracy requirements.
  Solid, compressible-pressure and moving-heat event owners retain those knots.
  Moving-heat travel limits use the full interval's maximum frequency, including
  continuing tails; polynomial-only power and design-control paths refuse
  unsupported chirps explicitly. Finite flux checkpoints cannot establish
  all-time balance for a chirp, so the existing proof returns unavailable.
  Canonical scenario IR carries the additive form
  `(chirp t_start_s t_end_s frequency_start_hz frequency_end_hz phase_at_start_rad offset amplitude)`;
  the final two values use ordinary dimensioned quantity forms and decoding
  re-runs the immutable source constructor. Existing forms retain their bytes.
  `TimeSignal::sample_uniform` and its checkpoint sibling evaluate the shared
  physical clock at `start_s + i/sample_rate_hz`, without accumulated-step drift.
  They validate the source once, preserve dimensions, and publish only complete
  buffers. `SamplingBudget` caps both sample count and output workspace before
  allocation; the default is 1,000,000 samples and 64 MiB. Allocation is fallible,
  and checkpoint cancellation propagates during validation and per sample.
  For chirps, the maximum instantaneous frequency over the entire returned
  interval must be strictly below Nyquist; both increasing and decreasing
  sweeps and their continuing tails participate in admission. This is a
  source-frequency check, not a band-limit certificate or an antialias filter.
  Other signal families retain their existing interpolation semantics and do
  not acquire an inferred bandwidth guarantee. Nonfinite, reversed or
  unrepresentable clocks and exhausted budgets return typed `SamplingError`s.
  Empty buffers still validate clock and budget inputs, without evaluating the
  source. G0/G1/G3 sampler tests cover independent tone samples, whole-interval
  Nyquist refusal, dimensional values, clock limits, budget caps and cancellation.
- `frame::FrameTree` — frames with `Fixed`, `Rotating`, and `Tilt`
  motions; poses are fs-ga MOTORS composed down the parent chain
  (`world_pose`), cycle/dangling-parent checked. Rotation about an
  off-origin axis is `T(c)·R·T(−c)`. `rotating_motor_path(frame)` is the
  one-way L3-to-L2 admission boundary: it lowers a rotating target with only
  fixed ancestors into an owned `FrameTreeMotorPath` implementing
  `fs_motion::LowerToMotorTube`. It refuses a non-rotating target or any
  dynamic ancestor instead of sampling a general composed path into a
  constant-screw claim. `fs-motion` does not import scenario types.
- `payload` — a closed, versioned algebra for scalar, fixed-width vector,
  rectangular tensor, paired complex-phasor, canonical species-bundle,
  directed characteristic-state, field-trace-reference, and component-port
  payloads. Every payload declares a six-base dimension or sealed `fs-qty`
  semantic kind, canonical basis id, frame, orientation parity, and either
  continuous or named-reset reference semantics. Numeric carriers admit fixed
  values, strictly increasing time tables with explicit interpolation and
  outside-domain policy, or explicitly tagged distribution parameters/support.
  `Continuous` means the reference origin is not reset; it is not a claim that
  a `StepLeft` sample path is mathematically continuous. Complex phasors always
  carry one phasor-capable semantic kind and one Peak/RMS convention across all
  samples. Reference variants are typed indirections and therefore do not
  duplicate the referenced value's sample source.
  Constructors validate finiteness, dimensions, semantic scalar domains,
  stable shapes/axes, distribution order, and aggregate item bounds. The
  canonical payload V1 decoder enforces byte, aggregate-item (including the
  retained species-axis cache), and identifier limits before allocation and
  reconstructs only through those constructors. Its conservative default wire
  ceiling is derived from the closed item/id ceilings and remains large enough
  for every admitted V1 payload. Canonical scenario v2 IR embeds those exact
  bytes as lowercase hex under an independent payload-version tag. Scenario v1
  refuses the typed form, preserving its immutable five-to-six-base dimension
  crosswalk instead of guessing how a typed payload should migrate. The
  default parser's per-atom ceiling equals its already-bounded 16 MiB total
  input ceiling, so a canonical typed atom cannot trip an unrelated historical
  1 MiB limit while the complete artifact remains admitted. The payload
  encoder exposes an allocation-free exact byte counter and a fallible
  exact-reservation materializer; the historical infallible convenience
  delegates to that single codec grammar.
- `bc` — `BoundaryCondition { region, physics, kind, value, compatibility,
  frame }`; `expectation(physics, kind)` is the closed dimensional and carrier
  contract table. Existing rows retain velocity for flow Dirichlet, kg/s for
  mass-flow inlets, Pa for pressure/traction, K / W/m² / W/(m²K) for thermal,
  m for elastic Dirichlet, and no-value wall kinds. Flow and elastic Dirichlet
  additionally admit explicit three-component velocity and displacement vectors
  under `ValueOrVector`: dimensions and the payload/boundary frame must agree,
  and vector parity must be ordinary/even at admission. The solid solver's
  `VectorBoundary2::from_scenario` binds displacement and traction histories to
  resolved mesh patches, preserving their frame and physical-time sampling.
  Displacements are free vectors; translating a frame origin adds no motion.
  Legacy scalar values
  keep their existing wire meaning and acquire no inferred Cartesian direction.
  `BoundaryCondition::velocity_world_at` executes the typed form through the
  original Cartesian vector evaluator, retaining signed components, time-table
  policies and physical-time frame rotation. The executable velocity is
  absolute relative to the inertial world, expressed in the declared axes;
  moving axes do not silently add carrier velocity. Execution requires an
  ordinary even-parity dimensions-only m/s vector and the existing supported
  Cartesian bases/source/reference policies. Vector sampling borrows its history
  and uses logarithmic table lookup. Patch geometry, mass-flow integration, solver
  boundary enforcement and physical-to-lattice scaling remain with consumers.
  Typed-only rows add magnetic
  vector potential (vector Wb/m), normal magnetic flux density (scalar T),
  electric potential (scalar V), normal current density (scalar A/m²), species
  amount/mass flux bundles, and heterogeneous incoming/outgoing gas
  characteristic states. Every other pair is structurally Unsupported; generic
  Dirichlet/Neumann aliases do not smuggle these meanings. Payload and boundary
  frame ids must agree. Flux-carrying total-flow inlets MUST declare
  `Compat::Incompressible`; typed payloads never stand in for that legacy
  uniform/time-signal kg/s declaration, and all new typed rows forbid the
  incompressible compatibility tag. A spatial total-flow profile is refused
  until a geometry-bound layer can retain and certify its surface integral.
- `ScalarPayload::scalar_at` executes ordinary scalar histories through the
  same fixed/held/linear table sampler as Cartesian vectors. Exact knots,
  outside-domain policy and logarithmic lookup stay shared. The original
  quantity contract accompanies every sample; frame validation uses physical
  time without adding frame motion to the scalar. Unsupported bases, odd
  parity, reset references and stochastic distributions refuse. The existing
  `VectorEvaluationError` path remains available for vector consumers.
  `fs-couple::scenario_electric` binds canonical voltage/current-density rows
  to original exterior faces and the source-bound 3-D conduction/heat owners;
  normal-current direction is explicit rather than inferred from a frame.
- `ensemble::StochasticEnsemble` — seeded generators: Dryden gust PSD,
  Kanai–Tajimi ground-acceleration PSD (spectral representation with
  Gaussian coefficients — a genuine Gaussian process), Carreau parameter
  bands. `realize(member)` is a deterministic function of the complete
  canonical ensemble spec (including duration and dt), member, and versioned
  stream/synthesis semantics; its Philox `StreamKey` is replayable bitwise.
  The typed receipt that exposes those algorithm-version fields is tracked by
  `frankensim-sj31i.39`. `realize` uses the
  documented `DEFAULT_REALIZATION_BUDGET`; `realize_with_budget` admits work
  under explicit `max_samples` and deterministic `max_work` limits before any
  output allocation. Both entry points independently validate public structs.
  Duration/dt are non-sampling placeholders for band models, but remain finite
  positive time quantities because they are retained in canonical IR.
  `SpectrumModel::try_psd` likewise refuses invalid frequency, dimensions,
  parameter domains, and non-finite derived values instead of leaking raw
  NaN/∞ through a direct query. Its one-sided spectral domain is ω ≥ 0;
  non-spectral Carreau bands are a typed refusal rather than a fictitious zero
  PSD.
  `realize_with_spectrum(member, SpectralDiscretization, budget)` uses an
  explicit angular-frequency cutoff and midpoint line count independent of
  dt/duration. The same model/grid/seed/member therefore denotes one continuous
  Gaussian excitation across clock refinement and record extension. Each line
  contributes `S(omega_k) * delta_omega` to ensemble variance; the omitted tail
  is neither aliased nor redistributed. Cutoffs above the sample Nyquist limit
  and non-spectral parameter bands refuse. Sample/work admission, dimensional
  validation and Gaussian stream ownership are shared with the existing
  realization path. The legacy entry points retain their record-periodic grid
  and original seeded output. Frequency quadrature and bandwidth convergence
  remain caller obligations separate from timestep convergence.
- `scenario::Scenario` — root value: frames, base BCs, `LoadCase`s,
  factored `Combination`s (`1.2D + 1.6L`), ensembles, `ContactLaw`s
  (Frictionless/Coulomb/Tied), explicit `Environment` (gravity, ambient
  temperature/pressure — REQUIRED constructor argument, never silently
  defaulted). `validate()` returns structured `Violation { code, what,
  fix }` values under `DEFAULT_VALIDATION_BUDGET`; a resource refusal becomes a
  non-green structured violation. `validation_plan` exposes the checked
  collection/signal/checkpoint/identity/work shape for later ledger binding,
  while `validate_with_budget` accepts an explicit `ValidationBudget` and
  fs-exec `Cx`, returning typed `ValidationError` refusals. Scenario, frame,
  case, combination, ensemble, and region
  identities are exact UTF-8 strings: non-ASCII is admitted, empty identities
  and duplicates within each identity role are refused, and no normalization
  is implicit. Repeated combination terms are refused rather than silently
  summed. Contact pairs are unordered; a repeated equal model is a duplicate
  and a repeated different model is a conflict, both with declaration-row
  provenance.
- `entity` — persistent ENTITY IDENTITY: `Assembly -> (Assembly | Part)`,
  `Part -> (Region | Surface)`, and `Interface` under the assembly or part that
  contains both of its sides. `EntityId { kind, digest }` is derived by BLAKE3
  over a length-prefixed, domain-separated preimage of the kind tag, the parent
  identity (which transitively encodes the whole parent path), the declared
  name, the optional `GeometryFingerprint`, and the optional `InterfacePair`.
  `EntityDeclaration::identity` is pure — no catalog is consulted — so a caller
  can compute an identity before declaring it. DISPLAY NAMES ARE NOT IN THE
  PREIMAGE: `EntityCatalog::rename` moves the display name and appends a
  `Rename` receipt while every binding stays on the same identity.
  `InterfacePairing::Ordered` keeps declaration order (`applied_side` is the
  side a one-sided treatment such as a TIM is applied to) and makes `(a, b)`
  and `(b, a)` distinct identities; `Unordered` canonicalizes the pair into one
  identity and `applied_side` returns `None` rather than defaulting to a side.
  `EntityCatalog` stores entities in declaration order with a sorted identity
  index, refuses a repeated declaration as `DuplicateDeclaration` and a
  different declaration landing on a present digest as `IdentityCollision`,
  and appends every identity event to a hash-chained `IdentityReceipt` log
  (`receipt_root`, `verify_receipts`, per-receipt `verifies`).
  `ImportRevision { label, event, scope, entities }` applies an import,
  re-mesh, or revision migration ATOMICALLY: `Correspondence::Auto` matches on
  geometry fingerprint first and declared name plus corresponding parent path
  second, refuses a tie as `AmbiguousImportMatch` instead of taking a first
  match, and `ImportScope::Complete { root }` retires active strict descendants
  of `root` the revision omits (the root itself is never auto-retired) while
  `ImportScope::Partial` leaves them untouched. `resolve` follows supersession
  links under an explicit hop budget and reports the WEAKEST `EvidenceTier`
  along the chain. `EntityRef`/`ReferenceSite`/`BindingTable` carry scenario
  references BY IDENTITY, and `validate_bindings` resolves all of them into the
  same `Violation { code, what, fix }` shape. `migrate_legacy_scenario` turns
  every distinct region string into a declared-name `Surface` carrying the
  legacy marker under one synthetic part; the marker is metadata, not identity,
  so re-running the migration re-derives the same identities and appends no
  receipts. `Datum`/`Tolerance`/`Placement` are typed declarations: datum
  hierarchies are acyclic by construction (a datum's identity depends on the
  identities it references), tolerance magnitudes must be finite positive
  lengths, form controls forbid a datum frame while orientation/location
  controls require one of at most `MAX_DATUM_FRAME_LEN` distinct datums, and a
  placement names a scenario `FrameId` rather than introducing a parallel frame
  system (its existence and uniqueness in the scenario's `FrameTree` are
  checked by `validate_bindings`, not at declaration time, because the catalog
  does not hold the scenario).
- `sensor` — entity-bound instrumentation declarations. `ScenarioSensor`
  requires a closed sensor family (`Thermocouple`, `Rtd`, `FlowMeter`,
  `PressureTap`, or `IrCameraRegion`), a persistent `EntityRef` plus finite
  entity-local coordinates, explicit placement uncertainty, a checked point or
  patch-average restriction row, an explicit ideal/affine mount model, an
  explicit instantaneous/first-order dynamics declaration, and either a dated
  physical calibration record or a named virtual-probe definition. No field is
  silently defaulted. The family fixes the measured SI quantity; the sensor
  identity BLAKE3-binds schema, entity/reference kind, support, all model and
  authority fields, and placement-candidate status.
  `ScenarioSensor::compile` produces a private-field
  `CompiledSensorOperator`: the declared dense restriction with mount gain
  applied, the retained affine offset and declared dynamics, propagated first-order placement
  variance, physical instrument variance when present, entity/location, flags,
  and content identity. `predict` and `compare` use that exact compiled row, so
  a virtual QoI and predicted-versus-measured comparison cannot silently use
  different probes. `observation_parts` converts a physical affine reading to
  owner-neutral linear-Gaussian parts (`operator`, offset-adjusted value,
  instrument-plus-placement variance, 64-hex instrument identity) consumable by
  `fs-assimilate::Observation::new`; virtual sensors refuse that handoff rather
  than inventing measurement noise. The cross-layer consumer proof is
  test-only: it constructs that checked observation and runs the real
  `fs_assimilate::assimilate` Joseph update, so no L3 production dependency
  points upward into L4.
  `sensor::transient::SensorState` executes that same compiled operator on an
  accepted simulation clock. Initialization names both the current field and
  initial instrument reading; instantaneous instruments require equilibrium.
  The held and affine endpoint methods integrate the declared first-order
  response exactly for their stated input reconstruction, retain the supplied
  endpoint clock bit-for-bit, and return unpublished candidates. The affine
  start target is retained from the accepted state. Mount gain and offset are
  applied once by the shared steady/transient evaluation loop. Deterministic
  `fs-math` exponentials and a small-argument ramp series avoid loss of the
  response on short solver steps. Invalid clocks, non-finite fields, response
  overflow and cancellation publish no candidate; the accepted state remains
  reusable. No noise is drawn and uncertain sensor memory is not assimilated
  as though it were deterministic.
  `compile_sensor_set` is the explicit all-or-nothing catalog boundary for an
  ordered collection. It preflights an exact `SensorSetPlan`, proves exact-name
  uniqueness, resolves every authored `EntityRef`, retains requested/current
  IDs, supersession hops, and the weakest `EvidenceTier`, and makes each
  operator name the resolved current entity. Its domain-separated identity
  binds the exact catalog receipt root plus every ordered operator binding.
  Caller order is semantic. The complete catalog root is conservatively
  semantic too: an unrelated receipt changes the set identity.
  `ScenarioSensorExtension` is the version-1 canonical persistence sidecar for
  the checked declarations. It binds the ordered sensor identities to the
  BLAKE3 content hash of the exact canonical scenario IR emitted by
  `write_ir`, carries embedded per-sensor and extension identities, and
  reconstructs every private declaration through its checked constructor.
  The bounded `FSSENX1` decoder rejects future versions, unknown closed tags,
  oversized counts/text/input, invalid constructors, tampered identities,
  alternate byte spellings, truncation, and trailing bytes. The generic Design
  Ledger artifact kind is `scenario-sensor-extension-v1`.
- `ir::write_ir`/`ir::parse_ir` — canonical byte-stable, explicitly versioned
  s-expression encoding. v2 writes six-base `[m, kg, s, K, A, mol]` vectors;
  explicit v1 and historical unversioned five-vector forms decode by appending
  `mol = 0` and return a `DecodedScenario` carrying the immutable
  `DimensionCrosswalkReceipt`. The receipt BLAKE3-binds the exact supplied v1
  bytes to the exact canonical v2 re-emission and exposes a verifier; explicit
  and implicit v1 spellings therefore retain distinct source identities.
  Accepted current-version bytes that differ from the canonical writer output
  return a separate `SourceCanonicalizationReceipt`. It BLAKE3-binds the exact
  supplied v2 bytes to the exact canonical v2 re-emission, names the versioned
  re-emission rule, and refuses source or target tampering. Exact canonical v2
  writer output carries no redundant receipt. Thus alternate whitespace,
  integer/version spellings, finite float spellings, and signed zero may be
  inspected without laundering distinct authority bytes into one silent
  identity. Unsupported string escapes remain refusals rather than aliases.
  Floats use shortest-round-trip form and u64 seeds remain exact integers.
  Physically irrelevant signed zero is canonicalized to `0`, matching the
  scenario types' semantic `PartialEq` rather than creating two content
  identities for equal values.
  Strings use exactly the writer's quote and backslash escapes; every other
  backslash sequence is rejected so distinct authority bytes cannot alias one
  decoded identity through an undocumented escape rule.
  `parse_ir` applies `DEFAULT_IR_PARSE_BUDGET` and
  `DEFAULT_IR_DECODE_BUDGET`; `parse_ir_with_budget` exposes
  explicit byte, recursive-depth, total-node, atom/string-byte, and per-list
  child limits while retaining the default end-to-end decode authority.
  `plan_ir_decode` derives a checked conservative syntax/semantic/output/work
  plan directly from source cardinality, and
  `parse_ir_with_resource_budget` admits that plan before syntax-tree
  allocation. Every syntax limit is checked before the corresponding recursive or syntactic
  tree growth; caller-selected depth may tighten but cannot exceed the
  recursive implementation's hard safety ceiling. Non-finite wire numbers and
  invalid Chebyshev constructor inputs are structured parse refusals, never
  panics. Syntax-tree growth, atom buffers, every decoded collection vector,
  and every decoded string-field copy reserve fallibly before population. The
  decoded plan charges retained syntax, semantic slots/text, typed-payload
  expansion/scratch, canonical receipt output, and deterministic work under
  separate caps. Resource refusals report operation, phase, requested units,
  cap, and completed/planned work; no partial scenario or receipt is returned.
  `write_ir_plan` computes exact canonical text, payload, peak-logical-heap,
  and work cardinalities without materializing bytes;
  `write_ir_with_budget` reserves the exact output before emission and encodes
  payload scratch sequentially under that admitted peak. Every syntax node retains its exact half-open
  source span. Semantic decoding adds a deterministic `$`-rooted structural
  path only while unwinding a refusal, so nested field/index diagnostics do not
  allocate on the green path. Parse and reserved-machine-role refusals expose
  both the path and span; typed-payload hex nibble offsets are translated back
  to absolute scenario-source bytes rather than reported relative to the
  embedded string.
- `design::DesignBlock` — the declared design block: `DesignVariable` (what may
  change), `ManufacturingConstraint` (what changes are buildable),
  `OptimizationObjective` (what is being optimized, with a REQUIRED
  `RobustnessPosture`), and `FailureMode` (what counts as failure, ordered by
  `DesignSeverity`). Every one carries a `DesignSource`; there is no unsourced
  declaration, mirroring the crate's tolerance rule. Declarations are budgeted
  (`DesignBudget`) and `declare_*` assigns the row, never the caller.
  `validate` reports every structural, dimensional and provenance fault at once
  as `Violation { code, what, fix }`. `optimization_request` is the fail-closed
  gate: it refuses, totally and with every reason, when no objective, no
  variable, or no manufacturing constraint is declared.
- `design::ScenarioDesignExtension` — a content-addressed sidecar binding a
  block to one scenario by the hash of its canonical IR, with its own schema
  version, identity domain and artifact kind. `verifies_scenario` is the check
  a caller must perform: a sidecar that does not verify is not evidence about
  that scenario. `design_identity` binds typed fields over a length-prefixed,
  domain-separated preimage — never a rendered string — so provenance is part
  of the declaration rather than decoration.

- `gesture` module (music bead 3ez8g.2.3): typed gesture schedules —
  gesture is GEOMETRY IN TIME, not MIDI. `GestureSchedule` carries the
  complete player-action table as typed tracks: valve inserted lengths,
  tone-hole sigma, continuous slide length, string TENSION trajectories
  (a bend is tension state, never a frequency), FRET events (speaking
  length AND obstacle engagement, hammer-on/pull-off with velocity),
  bow trajectories, hammer-strike events, sustain/una-corda/sostenuto
  pedal states, TERMINATION SWAPS by content digest with a D17 fade,
  and breath controls (pressure, pre-stress, rest aperture, jet
  speed, angle, lip-to-edge distance, exit width and height). The last
  three use length-valued paths `jet_length`, `jet_width` and `jet_height`.
  UNIT DISCIPLINE is type-level: each target names the
  ONE `GestureValue` variant it accepts, so a pressure literally cannot
  enter a length control (`UnitMismatch` at admission). Bow normal load
  must be finite and nonnegative in both initial values and events;
  zero declares release, while signed tangential velocity permits either
  stroke direction. The decoder enforces the same domain. Sampling is a
  pure function of the integer control tick (fixed control clock, no
  wall time); continuous targets ramp linearly. A command during a ramp
  interrupts it at the current value: a replacement ramp starts there,
  while a step applies immediately. Event targets belong
  to exactly one tick and take step events only. Canonical bytes +
  domain-separated content hash make a performance a receipt-able,
  replayable artifact; decode re-runs every admission law. An unknown
  control id REFUSES BY NAME — never a silent no-op. MIDI import is
  deliberately absent (note numbers never become omega in any physics
  path); mechanism simulation is out of scope by the plan's boundary.

## Invariants

1. **Round-trip losslessness and source identity**:
   `parse_ir(write_ir(s)).scenario() == &s` for every representable scenario;
   `write_ir` is byte-stable canonical v2. Source evidence is mutually
   exclusive: exact canonical v2 has no receipt, accepted noncanonical v2 has
   one source-canonicalization receipt and no migration receipt, and legacy v1
   has one dimension-crosswalk receipt and no source-canonicalization receipt.
   `DecodedScenario` equality includes this provenance; callers that mean only
   semantic equality compare the decoded `Scenario` values.
   Historical v1 bytes are accepted without mutation and their migration
   context is not discarded; every legacy receipt records and verifies exact
   `old_hash → new_hash` evidence.
2. **Dimensional soundness**: `validate()` rejects any BC/frame/ensemble/
   environment value whose SI exponents disagree with the contract table.
3. **Net-flux compatibility**: if any condition declares `incompressible`,
   either declared mass flows balance to 1e−9 relative at every instant or a
   pressure outlet exists. Base, base-plus-case, and every factored combination
   are checked separately; base loads occur once, case factors multiply signed
   total flows, and a zero factor removes its case (including its outlets).
   Uniform/constant totals retain their direct proof. Pointwise opposite Ramp,
   Linear/Hold Table and Chebfun histories are certified using IEEE sign
   symmetry, finite-intermediate bounds and the sequential-sum roundoff bound.
   A constant Chebfun reduces to its actual half-c0 value. Other piecewise
   linear/held sets use their union knot partition, outward-rounded affine
   endpoint bounds, explicit evaluation roundoff and a gross-flow lower bound.
   This supports different time grids without promoting uncertain near-zero
   relative margins. Signals clamp outside their own domains, so the proof
   covers all finite `f64` times, including both tails. Signed zero denotes one
   physical time, including at Hold jumps. Arbitrary unmatched Chebfun histories
   and unresolved margins remain refused. Checkpoints are only falsifiers:
   one sampled point may
   produce a concrete `flux-imbalance`, but a green finite screen refuses as
   `flux-certification-unavailable` instead of impersonating an all-time
   floating-point proof. The canonical declaration's knots, values, domains,
   factors and term order form a replayable witness; validation reruns the
   arithmetic proof. Evaluation failure and non-finite aggregation are
   explicit violations; neither is silently reinterpreted as zero flow, and a
   pressure outlet cannot mask a malformed inlet declaration.
4. **Frame chains terminate**: cycles and dangling parents are violations;
   a parent reference to a duplicated frame id is explicitly ambiguous and is
   never resolved through an arbitrary storage row;
   `world_pose` refuses cyclic chains at runtime too (hop budget).
5. **Bitwise ensemble replay (G5)**: identical complete canonical ensemble
   specifications, member identities, and implementation stream/synthesis
   semantics produce identical realization bits. Distinct member/seed streams
   are domain-separated; retained non-degenerate fixtures verify that they
   produce distinct draws. The current API does not yet expose the versioned
   recipe/seed-tree receipt tracked by `frankensim-sj31i.39`. Spectral grids
   with fewer than two samples are refused instead of publishing the
   seed-independent zero trace produced by an empty harmonic basis.
6. **Statistical spectrum match**: the ensemble-averaged periodogram of
   Kanai–Tajimi realizations converges to the target PSD (conformance
   holds band-mean relative error < 15% at 48 members with fixed seed).
7. **Nothing defaulted silently**: `Scenario::new` requires an
   `Environment`; `Environment::earth_lab()` exists but must be named at
   the call site.
8. **Finite authority values**: validation rejects non-finite signals, frame
   components, environment values, BC values, contact coefficients, spectral
   parameters, and Carreau bounds. Absolute ambient temperature and pressure
   are nonnegative; frame axes/quaternions are finite and unit length; Carreau
   viscosity/time bounds are positive, its shear-thinning index lies in
   `(0, 1]`, and every admitted independent draw satisfies
   `eta_zero >= eta_inf`.
9. **Evaluation APIs fail closed**: `TimeSignal::eval`,
   `BoundaryCondition::mass_flow_at`, `FrameTree::{local_pose,world_pose}`, and
   `StochasticEnsemble::{realize,realize_with_budget}`
   revalidate the public data they consume. Missing, wrong-physics, and
   geometry-unintegrated mass-flow values are typed refusals. Calling these
   APIs directly on a malformed public struct cannot bypass scenario-level validation. IR parsing
   independently enforces wire/resource/numeric-constructor safety, but is not
   semantic scenario admission; callers still invoke `Scenario::validate`.
10. **Identity integrity**: every scenario/frame/case/combination/ensemble/
    region identity is nonempty; names are unique within their role;
    combination terms do not repeat a case; and an unordered contact pair has
    exactly one declared model. A pair group with multiple models classifies
    every repeated row as a conflict regardless of declaration permutation; an
    all-equal group classifies repeats as duplicates. Diagnostics retain first
    and repeated rows. Combination-term diagnostics copy at most 128 source
    bytes from each combination or case identity, append the exact original
    byte length when truncated, and retain combination-row/term coordinates so
    equal UTF-8-safe previews do not erase exact declaration provenance.
    Net-flux set labels allocate no eager case-name copy; findings render the
    same bounded identity preview and retain the exact case row.
11. **Indexed structural validation**: frame identity indexes are built once;
    the tri-color parent traversal visits each storage row at most once, and
    follows only uniquely resolved parent ids so duplicate declarations cannot
    make cycle findings depend on declaration order. The frame structural
    checker is crate-private and runs only after whole-scenario budget/work
    preflight; there is no public unadmitted `FrameTree::check` escape hatch;
    case/frame/combination/ensemble/contact reference checks use deterministic
    ordered indexes rather than repeated prefix or whole-collection scans.
12. **Semantic preflight before validation**: top-level collection caps precede
    nested traversal; checked plans account for aggregate case BCs, combination
    terms, dynamic signal and typed-payload scalar slots, typed-payload identity
    bytes, raw flux checkpoints, all other exact identity bytes, worst-case
    finding slots, ordered-index comparisons, checkpoint sorting, all-time
    pairing/interval proof work, coefficient-expanded combination sets, and flux
    evaluation work. String comparison work is charged per identity role using
    its maximum key width: twice the checkpointed heap-sort envelope plus both
    operands of every subsequent ordered lookup. Combination
    references additionally charge the sum of the case/reference maxima for
    their cross-lookup into the case index; contact keys charge both
    canonicalization passes, self-pair comparison, and grouped adjacency.
    Empty identities retain a one-unit comparison width. Each identity or
    reference component has a hard 4,096-byte cap that callers may tighten but
    cannot raise. Numeric frame/parent and BC-frame index lookups are charged
    separately. Exact requested limits admit and one-unit-short limits refuse
    for every budget field.
    Valid boundary-condition, frame, and ensemble validation carry diagnostic
    context as borrowed formatters, so the green path does not allocate or copy
    identity names merely in case a finding is needed.

13. **Identity is a pure function of the declaration preimage**: equal
    `(kind, parent, declared name, fingerprint, interface pair)` tuples derive
    equal `EntityId`s and nothing else does within the checked catalog. Every
    variable-length component is length-prefixed, so no two distinct
    declarations share a preimage by concatenation. Display names and the
    legacy marker are excluded, which is exactly why a rename cannot orphan a
    binding and why mechanical legacy migration is idempotent.
14. **One successor per identity**: a superseded identity records exactly one
    successor (`AmbiguousSupersession` otherwise), a superseded or retired
    identity can never be redeclared or revived
    (`InactiveIdentityRedeclared`), and resolution therefore walks a chain, not
    a graph. Resolution reports the WEAKEST `EvidenceTier` on that chain: a
    content-matched hop after an asserted hop still resolves as `Asserted`.
15. **Revisions are atomic**: `apply_import` either applies every step with its
    receipts or leaves the catalog exactly as it was; a refused revision
    mutates nothing, including the receipt log.
16. **The receipt log is an append-only hash chain**: receipt `i` has sequence
    `i` and binds the previous root, so an interior edit, a reorder, or a
    dropped receipt fails `verify_receipts`.
17. **Referential integrity**: `validate_bindings` resolves EVERY binding and
    enumerates every base-BC, case-BC, and contact-side site. Unresolved,
    retired, over-deep, wrong-kind, duplicated, orphaned, unbound, and
    string-ambiguous references are structured findings with fix hints; there
    is no first-match fallback anywhere on the path from a reference to an
    entity.
18. **One sensor operator, one probe meaning**: point components are in range;
    patch terms are distinct, finite, positive, sum to one, and are
    canonicalized by component; state/support/text sizes have public caps.
    Every validation-bearing sensor value has private fields and can enter the
    public API only through its checked constructors, so callers cannot
    synthesize an invalid support, uncertainty, mount, dynamics, calibration,
    declaration, or compiled operator.
    Mount gain is finite positive, placement
    uncertainty is finite non-negative and either explicitly exact or
    non-degenerate, first-order time constants and physical instrument
    variances are finite positive, and calibration dates are valid
    `YYYY-MM-DD` dates. Compiled values are immutable. The affine prediction,
    corpus-style comparison, and observation handoff all use the same compiled
    row and offset. Placement variance is the declared diagonal first-order
    sum `Σ(sensitivity_i * standard_uncertainty_i)^2`; finite-input overflow
    refuses. Virtual probes never acquire physical noise authority implicitly.
    A compiled set has unique exact names, resolves every entity through one
    exact catalog snapshot, retains resolution evidence without laundering it,
    and publishes no partial prefix after any refusal.
    A canonical sensor extension has at most 4,096 unique exact-name rows,
    binds one exact canonical scenario-IR hash, embeds and recomputes every
    sensor identity and its ordered extension identity, and has exactly one
    admitted byte spelling. Reordering rows is semantic and changes identity.

## Error model

`ScenarioError`: `Dimensions { context, expected, got }`, `Frame`,
`Evaluate`, `Parse { span, path, what }`, and
`ReservedBoundaryRole { role, span, path }` for an attempt to encode a
Machine-IR joint, terminal, controller, or reset as a BC kind. `span` is an
exact half-open byte range in the supplied source and `path` is a deterministic
structural address such as `$.cases[0].bcs[1].kind`. Parse/evaluation errors
include deterministic budget refusals and allocation-refusal context.
`ValidationError` distinguishes
named limit refusal, work-plan overflow, total-work refusal, scratch-allocation
refusal, and cancellation with phase/completed/planned work. Admitted validation produces
`Vec<Violation>` (code + what + fix) rather than failing fast — agents get the
whole repair list at once.

`EntityError` is the entity layer's typed refusal set (name shape, unknown or
inactive parent, containment, interface pair shape/side/scope, duplicate
declaration, digest collision, inactive-identity redeclaration, unknown entity,
unknown or duplicate datum, datum-owner kind, placement-occurrence kind,
ambiguous import match, ambiguous supersession, inactive predecessor,
non-revision event, ambiguous or unknown declared name, capacity, allocation,
hop budget). Every variant exposes a stable `code()`, a ranked `fix()`, and
`into_violation()`, so an entity refusal enters the same diagnostic shape as
the rest of the crate rather than a second one. `ResolutionFault`
(`Dangling`, `Retired`, `DepthExceeded`, `KindMismatch`) is the resolution-time
subset and carries the same `code`/`fix` pair.
`SensorSetError` separates count/work/allocation refusal, exact-name
duplication, catalog resolution, resolved sensor-family kind mismatch,
operator compilation, and cancellation with phase/completed/planned work.
`SensorExtensionError` separately identifies byte/count limits, checked length
overflow, allocation refusal, magic/version/tag/UTF-8/truncation faults,
constructor-invalid rows, duplicate names, per-row or extension identity
mismatch, noncanonical encodings, and trailing bytes.

## Determinism class

**D0** for the entity layer: identity derivation, datum identity, and receipt
digests are pure BLAKE3 over byte-exact preimages with no floating point, no
hashing-order dependence (entities, receipts, datums, tolerances, placements,
and bindings are all declaration-ordered `Vec`s with sorted lookup indexes),
and no wall-clock or address-derived input. Two independent builds of the same
model produce identical identities and identical receipt roots.

**D0**: signal evaluation, frame poses (fs-ga + fs_math::det trig), and
ensemble realizations (Philox + det trig, fixed draw/summation order) are
bit-identical across runs and platforms. Reconstructing the admitted
constant-screw lowering with the same frame declaration and tube parameters is
bit-identical. IR text is canonical. Payload V1 bytes are canonical for every
admitted value: signed zero is normalized on write and rejected when supplied
noncanonically on the wire; all other finite IEEE-754 bits are retained.
Sensor-extension bytes and identities are likewise D0: fixed little-endian
fields, closed tags, canonical signed zero, exact caller order, and
domain-separated BLAKE3 identities contain no map, clock, thread, or address
input.

## Cancellation behavior

All parsing is bounded by explicit byte/depth/node/atom/list limits. Spectral
realization is O(samples × harmonics), admitted against explicit sample/work
budgets before allocation; collection reservations are fallible. Semantic
validation preflights all public collection families, dynamic signal and typed
payload scalar slots, typed-payload and scenario identity bytes, raw flux-
checkpoint allocation shape, and deterministic work before executing. Net-flux
validation streams base and optional-case slices
without materializing a vector for every effective set; its exact raw
checkpoint capacity is fallibly reserved before append/sort. Its
checkpoint list sorts in place without hidden scratch allocation, using the
same deterministic checkpointed heap-sort skeleton as semantic indexes and
`f64::total_cmp` for a total ordering. The preflight charges its conservative
comparison/swap envelope before validation starts. A checkpointed in-place
deduplication pass canonicalizes both signed-zero encodings to `+0.0`. Its
identity/reference phase uses deterministic O(N log N) indexes. Frame ID/name,
frame-membership, case, combination, term, ensemble, and
unordered-contact indexes plus linear cycle traversal scratch are exactly and
fallibly reserved before population. Contact conflict flags are also fallibly
reserved and populated by one grouped pass over the pair index. Every index
sorts in place with row index as the total-order tiebreaker using a deterministic
checkpointed heap sort. The preflight work total counts each index population
item and a conservative heap comparison/swap envelope, including
per-combination term entries and every net-flux checkpoint set. The explicit
per-component cap bounds each opaque string comparison to 4 KiB (8 KiB across
both components of an unordered contact key). One heap-sift checkpoint covers
at most two such comparisons; an opaque ordered lookup covers at most
`usize::BITS + 1` comparisons including final equality. The widest opaque
comparison envelope between surrounding record checkpoints is one two-part
contact lookup plus two direct component comparisons, conservatively 528 KiB
on a 64-bit target; bounded diagnostic rendering is additional work outside
that comparison envelope. Two single-component combination-term lookups fit
below the same comparison envelope. The
explicit `Cx` lane polls
before preflight, at every top-level and nested record visited while constructing
the semantic plan, at every typed-payload source sample and retained identity
component traversed during that plan, after planning, after fixed phases, at every frame-index row,
every frame-cycle scratch-initialization, traversal, and finalization step, and
frame validation row, at
BC/case/combination term/ensemble/contact boundaries, at every unordered
contact-conflict scratch-initialization step and classification group (including
all-unique inputs), before and
after each net-flux provider evaluation, at every tabulated signal scalar and
Chebyshev coefficient during structural scanning, before every nonconstant
Chebyshev recurrence step during net-flux evaluation, throughout index
population/sort steps, and after private
validation before publication. Net-flux checkpoint sorting polls throughout
the in-place heap sort rather than only after an opaque library sort; set
classification, checkpoint counting/materialization, and deduplication likewise
poll at every provider or checkpoint. Tabulated signal validity and ordering are
accumulated in one pass while retaining diagnostic order. A request observed at
any checkpoint publishes no partial findings. Preflight proves a conservative
finding bound of 12 fixed slots plus 13/frame, 8/BC, 3/case, 3/combination,
4/term, 16/ensemble, and 4/contact; `max_findings` admits that heap authority and
the private result vector fallibly reserves it before the first finding. No loop
is admitted from an unchecked float-to-size conversion.

After that single checkpointed structural scan, net-flux compatibility uses a
crate-private prevalidated signal evaluator. Public `TimeSignal::eval` and
`BoundaryCondition::mass_flow_at` remain independently fail-closed, while the
whole-scenario path retains O(log N) table lookup without rescanning all N
samples at every one of N validation checkpoints. The prevalidated evaluator
still checks finite time, table shape, lookup bounds, and finite results. The
work plan charges each table provider by its binary-search height, each
Chebyshev provider by coefficient count, and each materialization/deduplication
and set-scan pass explicitly.

Catalog-checked sensor-set compilation polls before preflight, after planning,
after every sensor identity, after each exact-name comparison, at each
resolution boundary, after each operator compilation, after each receipt row,
and immediately before publication. Its exact work count is
`2 + 4*sensors + sensors*(sensors-1)/2`; count and work are admitted before
allocation. Entity resolution and one dense operator compilation remain
individually bounded but do not poll internally in sensor-set schema v1. A
request observed at a set checkpoint drops private scratch and returns no
partial set.

Transient sensor steps perform one bounded dense operator evaluation, polling
before admission, every 256 components, and before publication. They allocate
no field or response scratch and retain the original compiled operator by
reference. A returned state is a candidate until its owning solver accepts it.

Sensor-extension encode/decode is synchronous and non-preemptible. Input is
hard-capped at 64 MiB; sensor, support, state, and text counts are checked
before their allocations; output length is checked and exactly reserved before
emission; decoding reserves each bounded collection fallibly and returns no
partial extension. This is bounded wire work, not a cancellation-correct hot
kernel or a claim about allocator metadata.

## Unsafe boundary

Zero `unsafe`.

## Feature flags

None.

The gesture invariant set (gs-001..gs-004): deterministic
ramp/step sampling bitwise-repeatable over the tick clock; canonical
round-trip with hash stability and tamper detection; every refusal arm
by name (unit mismatch, out-of-range sigma, non-monotone time, ramped
event target, unknown control id — the falsifier); and the fret event
carrying BOTH plan-mandated sides (length change + obstacle
engagement) applied to a `PrestressedString` description. The e2e
bitwise gate lives in fs-couple (`tests/gesture_schedule.rs`): the
same performance driven from a schedule at block boundaries vs inline
control code renders BITWISE identical audio through the render API.

## Conformance tests

`tests/conformance.rs` (JSON verdicts, suite `fs-scenario/conformance`):

- **sc-001** rich representative vessel-pour fixture round-trips
  memory ↔ versioned v2 IR ↔ fs-ledger artifact losslessly; canonical text
  byte-stable. A retained legacy fixture verifies implicit/explicit v1
  five-vector decoding, `mol = 0`, pinned distinct old hashes, a shared pinned
  canonical hash, and receipt verification/tamper refusal.
- **sc-001f** accepted current-version whitespace, version, integer, finite
  float, and signed-zero aliases re-emit to one canonical v2 artifact while
  retaining distinct source hashes in versioned tamper-checked receipts;
  exact canonical writer output remains receipt-free.
- **sc-001g** nested ensemble scalars, frame-motion arity, cross-field profile
  domains, reserved/unknown BC roles, and embedded typed-payload hex mutations
  pin exact structural paths and absolute half-open source spans.
- **sc-002** seeded violations caught with structured fixes: flux
  imbalance (repaired by adding an outlet), cyclic + dangling frames,
  wrong-dimension BC, undeclared inlet compatibility, unknown combo case,
  kinetic > static friction.
- **sc-002a, sc-002e–i** deterministic ramp/table/Chebfun screens catch concrete
  time-varying flux counterexamples, while adversarial green Hold,
  relative-tolerance, and smooth-grid fixtures refuse without an all-time
  certificate. A pressure outlet is the explicit alternative; uniform and
  constant totals retain the exactly checkable path.
- **sc-003** KT/Dryden/Carreau members bitwise-identical across repeated
  realization; members differ from each other; seed matters; Carreau
  draws stay inside declared bands.
- **sc-004** 48-member KT ensemble periodogram vs target PSD: per-bin
  and band-mean tolerances hold (metrics logged as JSON).
- **sc-005** G0 frame laws: chain composition equals the manual motor
  product; the tilt ramp matches a directly-built motor at five times,
  clamps past its end; points on a rotation axis stay fixed.
- **sc-006** G3 unit coherence: deg/rad and mm/m spellings (via
  fs-qty parsing) converge to the same SI values and the same canonical
  IR; validation is spelling-blind.
- **sc-007** adversarial parser budgets hit byte/depth/node/atom/list limits at
  deterministic boundaries; malformed Chebyshev domains/coefficients and
  non-finite wire numbers return `Parse` without unwinding.
- **sc-007a** exact writer and conservative decoder heap/output/work plans
  admit the retained collection-rich scenario with UTF-8, quote/backslash
  escapes, and a typed payload; every one-short cap returns a typed preflight
  refusal before publication. The same exact/one-short boundary covers legacy
  v1 migration and its receipt-producing canonical re-emission.
- **sc-008** direct signal/frame/ensemble result APIs and whole-scenario
  validation refuse non-finite/domain-invalid public structs. Realization
  sample/work budgets are checked at exact boundary and boundary+1, and valid
  Carreau draws remain finite, in-band, and physically ordered. A one-sample
  spectral grid is rejected before it can masquerade as a stochastic trace.
- **sc-009** exact non-ASCII identities remain admissible, while empty and
  duplicate role identities, repeated combination terms, self-contact, and
  duplicate/conflicting unordered contact pairs fail closed with declaration
  provenance; mixed-model pair classification is invariant under model/order
  permutations.
- **sc-010** the retained semantic plan replays exactly; frames, base/case BCs,
  cases, combinations/terms, ensembles, contacts, signal scalars, raw flux
  checkpoints, aggregate and per-component identity bytes, finding slots, and
  total work each admit at the exact boundary and refuse one unit short;
  pre-requested cancellation publishes no findings. A focused common-prefix
  regression admits exactly 4,096 bytes and refuses both a 4,097-byte component
  and any caller attempt to widen the hard comparison tile.
- **sc-011** all 1,296 four-frame parent graphs match an independent exhaustive
  chain oracle, including world roots, dangling parents, self-cycles, and
  multi-node cycles.
- **sc-012** 100k-frame deep, wide, and cyclic adversaries complete under the
  admitted `Cx`; deep/wide graphs remain green, every cyclic row is diagnosed,
  wall times are emitted, and deterministic planned work grows by less than 3x
  for each 25k -> 50k -> 100k doubling.
- A focused `scenario` unit regression forces checkpoint-capacity overflow and
  proves a typed `AllocationRefused` with the scratch vector left empty.
- A deterministic injected-checkpoint regression cancels at the environment
  phase and proves the private finding buffer is not returned; the public `Cx`
  path uses the same checkpoint route.
- A deterministic injected preflight regression cancels while counting nested
  case boundary conditions and proves no semantic plan is published.
- A representative phase-matrix regression discovers every reached frame,
  signal, BC/case/combination/ensemble/contact/index/net-flux checkpoint and
  injects cancellation at each distinct phase, proving private findings never
  escape.
- A focused frame regression injects cancellation inside the tri-color cycle
  walk and proves frame findings remain private at that boundary.
- A focused frame permutation regression proves duplicated parent ids produce
  the same explicit ambiguity finding without declaration-order-dependent cycle
  findings.
- A focused frame scratch regression forces a capacity overflow and proves a
  typed allocation refusal without partial scratch state.
- A focused table-signal regression proves the checkpointed scalar traversal
  is one pass, preserves public diagnostic order, and observes injected
  cancellation before findings escape.
- A focused evaluator regression proves the prevalidated constant, ramp, table,
  and Chebyshev paths match public evaluation for valid signals while retaining
  malformed-table and non-finite-time guards.
- A focused Chebyshev flux regression injects cancellation inside the Clenshaw
  recurrence and proves the private finding buffer is not published.
- A focused checkpoint-deduplication regression proves per-element polling and
  canonical `+0.0` retention when both signed-zero encodings occur.
`tests/entity_identity.rs` (JSON verdicts, suite `fs-scenario/entity`):

- **ec-001** the representative cooling stack (assembly, three parts, two
  regions, seven surfaces, three interfaces, three datums, three tolerances,
  two placements) is expressed by identity and resolves every one of its eight
  reference sites; ordered interfaces name an applied side and the unordered
  one refuses to.
- **ec-002** six renames move display names only: every binding resolves to the
  same identity with the same hop count and evidence tier, and the declared
  names do not follow the display names.
- **ec-003** a full CAD-rename re-import supersedes 16 identities — 13 bodies on
  content-matched receipts and 3 interfaces on declared-path receipts — and
  every binding still resolves, one hop away, onto an entity with the same
  geometry fingerprint and kind but a different declared name.
- **ec-004** re-applying the identical revision mints no identity, appends 16
  `Unchanged` receipts, and leaves the rendered binding table byte-equal.
- **ec-005** dangling, retired (via a `Complete` revision), caller-kind,
  site-kind, orphan-site, duplicate-binding, unbound-site, and
  ambiguous-declared-name references are all reported with nonempty fix hints.
- **ec-006** a string-only scenario migrates mechanically: seven distinct
  region strings become seven legacy-marked declared-name surfaces with no
  invented fingerprints, re-running appends zero receipts, and a drifted region
  string is caught as `entity-legacy-name-drift`.
- **ec-007** datum hierarchy, tolerance dimensional typing, form/location datum
  rules, datum-frame arity and repetition, empty tolerance sources, placement
  round-trip through `FrameTree::world_pose`, and an undeclared placement frame.
- **ec-008** the lifecycle: author from strings, import-bind onto real
  geometry (path-matched), rename, re-mesh re-import, then validate — all eight
  bindings still resolve, the re-meshed face through two hops, and a reserved
  `Sensor` site binds through the same shape.
- **ec-009** identity derivation, receipt roots, and site enumeration are
  identical across two independent builds of the same model.
- In-crate `entity::identity_tests` cover preimage injectivity and
  length-prefixing, kind/parent/fingerprint sensitivity, interface ordering,
  containment rules, duplicate-versus-collision refusals (the collision branch
  is exercised by forcing a colliding row on both the declare and the import
  path), datum-owner and placement-occurrence kind checks, rename receipts, chain
  verification against field tampering/reordering/truncation, weakest-link
  resolution, hop budgets, ambiguous automatic matching, revision atomicity,
  and the declared-name ambiguity that motivates the whole module.
- `tests/typed_bc.rs` locks all eight typed expectation rows, carrier/kind/
  six-base-dimension/frame refusals, heterogeneous characteristic admission,
  typed-total-flow refusal, exact compatibility semantics, typed payload
  scalar/identity/work budget charging in both base and case paths, checkpointed
  preflight cancellation, and canonical v2 payload-IR round trips (including a
  typed atom above 1 MiB) with legacy/version/case/trailing-byte refusals.
- `tests/sensors.rs` covers all five family/quantity/entity-kind rows; exact
  point and patch operator compilation; affine mount arithmetic; first-order
  placement-variance propagation into observation noise; the same compiled
  row driving prediction and comparison; a test-only handoff through
  `fs_assimilate::Observation::new` and the real Joseph update; virtual QoI and
  placement-candidate flags; refusal to launder a virtual probe into a physical
  observation; malformed support, expectation, uncertainty, mount, dynamics,
  date, variance, shape, and finite-state inputs; identity sensitivity across
  every declaration family; deterministic ordered catalog-set compilation;
  exact receipt-root sensitivity; direct and content-matched supersession
  evidence; exact count/work admission; duplicate, dangling, and
  pre-cancellation refusal; canonical scenario-bound sensor-extension
  round-trip; generic ledger persistence across a real reopen; future/tag/
  count/tamper/truncation/trailing/noncanonical refusal; and a JSONL
  instrumented-temperature handoff row. Transient coverage includes analytical
  step and ramp responses, split-interval equivalence, mounting on patch
  averages, explicit initial disequilibrium, instantaneous and virtual probes,
  short-step response resolution, exact endpoint clocks, invalid input, and
  cancellation during prediction and immediately before publication.

## No-claim boundaries

- **The legacy `rans-rung` relaxation is a frozen-turbulence screen**:
  its `solve` entry keeps supplied k and modified dissipation
  fixed while relaxing mean velocity and temperature. It is not a transported
  two-equation solution. The separate `advance_launder_sharma` entry now owns
  the bounded physical-time mechanical channel described below; neither entry
  supplies general mesh RANS/LES or empirically validated turbulence. The older
  v1 retirement/deferred epics are historical scope records, not a claim that
  this new channel implementation has completed those broader journeys.
  The legacy screen admits positive finite density, viscosity, heat capacity,
  conductivity and turbulent Prandtl number before changing state. The same
  density supplies `-dp/dx / rho` and `k / (rho*cp)`; finite update checks
  precede every residual maximum. `tests/rans_solver.rs` checks these refusals
  and independent pressure-acceleration/thermal-storage scaling.

- **Acoustic assemblies are descriptions, not instruments**:
  `AcousticAssembly` can name a reed, bow, plate, and tone holes as data.
  It does not own a named instrument law. Empty assemblies are valid data
  and are refused at realization. There is no `fs-clarinet` / `fs-guitar`
  crate and this module must not grow one.

- **Payload sources are declarations, not evaluators or stochastic proofs**:
  this crate validates table structure and distribution parameter/support
  shape, units, finiteness, and canonical ordering. It does not claim a table
  interpolator, sampler, correlation model, probability law certificate, or
  field/port existence proof. Reference identifiers are canonical syntax; the
  owning ledger/component layer must resolve and authorize them. Complex
  phasor distributions are empirical-only in V1 because independent
  Normal/Uniform parameters would not honestly encode paired covariance.

- **General frame-path lowering is not claimed**: the current one-way adapter
  covers one rotating target below fixed ancestors. Scheduled tilts, multiple
  rotating ancestors, and other composed dynamic chains require a certified
  general-path constructor or certified tube composition in `fs-motion`; they
  are structured refusals here. The current `LowerToMotorTube` constructor has
  no `Cx`, so cancellation-correct tube construction is also not claimed by
  this adapter.

- **Typed multiphysics rows are declarations, not solver claims**: Magnetics,
  Electrics, and GasExchange establish exact structural payload kinds,
  six-base dimensions (or a heterogeneous characteristic contract), frames,
  and wire semantics only. `fs-qty` does not yet expose sealed electromagnetic
  semantic kinds, so these rows make no stronger semantic-kind claim. Field
  equations, orientation transforms, conservation checks, and solver support
  remain in their owning FLUX crates. New pairs still require an explicit
  `expectation` table row plus tests; there is no open-ended fallback.
- **A content-derived identity proves byte equality of its preimage, and
  nothing about the physical world**: equal `EntityId`s prove the two
  declarations supplied the same kind, parent identity, declared name,
  fingerprint, and pairing. They are NOT a claim that two revisions describe
  the same physical part, that the entity exists in any geometry kernel, or
  that anyone measured anything. A `GeometryFingerprint` is BLAKE3 over exactly
  the bytes the importer chose to hash: this crate never parses, canonicalizes,
  meshes, or inspects geometry. Equal fingerprints therefore prove equal
  supplied bytes; UNEQUAL fingerprints prove nothing at all, because a
  re-export of an unchanged part routinely produces different bytes. That
  asymmetry is why `MatchBasis::proves_geometry_bytes_matched` is true only for
  `GeometryFingerprint` and why a fingerprint mismatch falls back to the weaker
  `DeclaredPath` tier rather than to "different part".
- **"Collision-checked" is a fail-closed check, not a collision claim**: on an
  identity hit the catalog compares the full stored declaration preimage and
  refuses with `IdentityCollision` when it differs, so two distinct
  declarations can never alias onto one entity. This is not a claim that
  BLAKE3-256 collisions are impossible, and the crate does not search for them.
- **A receipt records a claimed correspondence, not a witnessed operation**:
  the chain proves the retained log is internally consistent and detects any
  interior edit, reorder, or dropped entry, because the root is stored beside
  it. Truncating the log AND the retained root together is only detectable
  against a root pinned outside the catalog (the Design Ledger's job).
  `MatchBasis::Asserted` records that a caller asserted a correspondence; this
  crate verified nothing about it, and `EvidenceTier::Asserted` is the value
  every downstream reader gets for such a chain — including chains whose other
  hops are content-matched.
- **Entity bindings are not in canonical IR**: `Scenario` still carries its
  string `region`/`region_a`/`region_b` fields, and `write_ir`/`parse_ir`
  remain byte-identical to their pre-entity behaviour. The `EntityCatalog` and
  `BindingTable` are sibling values that a scenario is validated AGAINST; they
  do not round-trip through scenario IR yet, so a scenario reconstructed from
  canonical bytes alone has no bindings and `validate_bindings` will report
  every site as `entity-unbound-site`. Persisting the catalog and bindings is
  the versioned `.fsim` project schema's job (`frankensim-extreal-program-f85xj.6.1`).
- **`Scenario::validate` does not run entity validation**: `validate_bindings`
  is a separate explicit entry point. It does not participate in
  `ValidationPlan`/`ValidationBudget` work accounting, polls no fs-exec `Cx`,
  and is therefore not cancellation-correct. Entity admission has its own
  explicit `EntityBudget` caps (entities, receipts, name bytes, supersession
  hops, hierarchy depth, datums, tolerances, placements, bindings) and reserves
  fallibly before every catalog mutation, but diagnostic vectors are not
  byte-metered — the same gap the finding-capacity boundary below describes.
- **Reserved reference sites are not existence-checked**: `ReferenceSite::Load`,
  `MaterialBinding`, `Sensor`, and `Requirement` exist so the later scenario
  objects reuse ONE diagnostic shape. This crate cannot enumerate those
  collections, so their rows are not checked for existence and they are never
  reported as unbound; only their entity references are resolved.
- **Sensor compilation checks declarations; it does not derive geometry or
  authenticate calibration**: v1 callers supply the state component/patch
  weights and placement-to-reading sensitivities. This crate checks and binds
  those values but does not derive a trace map from a mesh, prove a local
  gradient bound, integrate an IR-camera footprint, validate a mount/contact
  model, authenticate a certificate/date/provider, or establish calibration
  validity. `CompiledSensorOperator::predict` is the steady affine reading; the
  retained first-order time constant is not silently advanced by that steady
  API; `sensor::transient` explicitly evolves it on accepted endpoint fields.
  Affine or held reconstruction is an assumption about the unresolved input
  between those endpoints, not a solver trajectory accuracy certificate. Nonlinear
  observation operators, missing/censored/saturated/delayed/correlated sensor
  pathologies, transform-covariance propagation, corpus
  admission, and placement optimization remain owning-layer work. The
  owner-neutral observation parts are structurally consumable by
  `fs-assimilate`; the test-only consumer exercises the handoff but gives no
  scientific validation or calibration authority to the resulting posterior.
- **Sensor root/IR integration is not claimed**: `ScenarioSensor` is a checked
  scenario-layer declaration type, but the current `Scenario` root and
  canonical v2 IR do not yet enumerate or serialize sensor collections.
  `ScenarioSensorExtension` now provides a canonical, content-addressed sidecar
  that binds checked sensor declarations to the exact canonical scenario-IR
  hash and can survive generic ledger persistence. It is deliberately not a
  silent mutation of scenario IR v2: parsing the scenario artifact alone still
  yields no sensors, and a product must retain and select both artifacts. The
  sidecar hash does not authenticate who selected either artifact, and generic
  artifact storage provides no dedicated pair-membership/index or atomic
  scenario-plus-sensor publication event.
  `compile_sensor_set` proves existence and retains resolution evidence only
  when a caller explicitly supplies a catalog; it is not invoked by
  `Scenario::validate`, does not make `ReferenceSite::Sensor`
  existence-checked, and does not provide whole-scenario sensor replay. A set
  receipt binds the catalog's internal chain root but cannot detect tail
  truncation unless that root is pinned externally. A schema migration,
  canonical root/IR integration, and ledger-pinned catalog authority are
  required before this API can be described as canonical scenario persistence.
- **Datums, tolerances, and placements are declarations, not evaluations**:
  this crate checks structure, dimensions, datum-frame arity, and source
  presence. It does not construct a datum reference frame geometrically,
  perform tolerance stack-up, decide whether a part conforms, or evaluate a
  drawing. `PlacementBasis::Nominal` names the frame that is DECLARED to carry
  an occurrence's placement; the crate does not verify that the frame's
  transform is where the part actually is.
- **An as-built placement is a citation, not a measurement** (bead
  `frankensim-extreal-program-f85xj.12.2`): `PlacementBasis::AsBuilt {
  registration_ref }` records that an occurrence is placed on the authority of
  the artifact with that content identity — nothing more. This crate is L3 and
  the calibrated registration lives in L2 `fs-asbuilt`, so the citation is a
  bare `fs_blake3::ContentHash` and no dependency edge exists in either
  direction. The crate therefore does NOT check that the identity resolves to
  a real `CalibratedRigid3Registration`, that the record is authentic, that its
  covariance is calibrated, that its fiducials cover this occurrence, or that
  the frame's transform is the registered pose. The one thing it does enforce
  is that the citation names something: the all-zero identity is refused at
  declaration with `EntityError::PlacementRegistrationUnbound`, before any
  mutation, so the stronger as-built claim can never be declared while citing
  nothing. `EntityCatalog::as_built_registrations()` enumerates the citations in
  declaration order; resolving and authenticating them, and refusing when they
  do not resolve, is the product layer's obligation.
- **Legacy migration infers no structure**: a bare string carries no part
  hierarchy and no geometry, so migration puts every migrated surface under one
  synthetic legacy part with no fingerprint. It is a mechanical renaming of the
  reference layer, not a reconstruction of the assembly.
- **Region names are strings here**: binding to fs-geom `Region` objects
  (existence, patch-measure integration for velocity-inlet flux) happens
  in the consuming solver layer; net-flux checking covers DECLARED
  mass-flow values, not velocity-profile surface integrals. The `entity` module
  gives those references a stable IDENTITY; it does not resolve them to
  geometry, and an `EntityId` that resolves in the catalog says nothing about
  whether a chart, mesh, or patch exists for it.
- **Recorded ground-motion suites (PEER-class) are not bundled**: the
  `Table` signal is the container for imported records; curation of suites is
  data, not code, and lives with fs-uq.
- **No load-combination EVALUATION**: combinations are typed references
  with factors; assembling factored response quantities is solver-side.
- **The ledger `scenarios` integration is a thin artifact row** (canonical
  IR + seed); a dedicated relational table is deferred to the ledger's
  next schema migration if queries demand it.
- **IR heap accounting is portable logical admission, not allocator
  introspection**: parsing may intentionally return a finite but dimensionally
  invalid `Scenario` so migration/diagnostic tooling can inspect it; call
  `Scenario::validate` before solver admission. Decode admission conservatively
  counts requested vector/string capacities, retained typed values, canonical
  output, and sequential payload scratch; it does not claim allocator metadata,
  page commitment, fragmentation, or implementation-defined capacity rounding.
  The convenience `parse_ir` retains a 16 MiB total-input ceiling and the
  conservative default logical plan; an already-materialized larger canonical
  artifact needs explicit syntax and resource authorities, while the L6 Machine
  projection separately refuses scenario artifacts above its own 16 MiB
  transport bound. The
  semantic `check_round_trip` helper derives only byte/atom authority from the
  exact writer output and retains default structural ceilings. Semantic
  validation has its own explicit work plan and must not reuse syntax limits as
  a solver-admission receipt. `write_ir` preserves its historical infallible
  convenience signature by deriving exact caps internally; callers that must
  handle allocator refusal use `write_ir_with_budget`. Source and migration
  receipts remain identity evidence, not claims about physical resident memory.
- **Finding capacity is not exact diagnostic-heap admission**: bounded identity
  previews prevent one long combination name from being copied in full into
  every term finding, but other diagnostic fields and each final `String`
  allocation are not yet byte-metered. A global diagnostic-byte budget remains
  active work under `frankensim-sj31i.24`.

## Design declarations (`design` module, bead f85xj.17.8)

These types land the SCHEMA for a later optimization phase; nothing here
optimizes anything, and the execution that consumes them is `f85xj.6.14` scope.

Two decisions are load-bearing.

**Persistence is a sidecar, not an IR section.** The scenario form is strictly
positional with fixed arity, so adding a section would change every canonical
byte string, move all pinned canonical hashes — including the `fs-ir` machine
lowering that asserts byte equality — and force `SCENARIO_IR_VERSION` to 3 with
a new crosswalk rule. `ScenarioDesignExtension` follows the sensor-extension
precedent instead: bound by hash to the scenario, versioned independently, and
`SCENARIO_IR_VERSION` stays at 2. The full crate battery passing with every
pinned hash unmoved is the evidence.

**Selections are citations, not resolutions.** A material or fan choice is
recorded as a `ContentHash`. This crate is L3 and cannot reach the material
database or any catalogue, so resolving one is not merely unimplemented — it is
outside this layer. A citation proves that a specific identity was declared,
and nothing more.

Determinism: `design_identity` is a domain-separated BLAKE3 over
length-prefixed typed fields in declaration order. Every text field is
length-prefixed, so two different declarations cannot share a preimage. Floats
are absorbed as IEEE-754 bits. Identity moves when any declared field moves,
including the source.

No-claim boundaries:

- A design variable NAMES what may change. It does not prove the named
  parameter exists in any geometry kernel, that a cited material card resolves,
  or that a cited fan is purchasable.
- A manufacturing constraint is a sourced DECLARATION, not a manufacturability
  proof. Satisfying every declared constraint means no declared rule was
  violated — not that the part can be built.
- A failure mode is a named threshold with a consequence class. It is not a
  physics model and predicts no occurrence rate.
- `optimization_request` admitting a request means the declarations are
  present and internally consistent. It makes no claim that the objective is
  achievable, that the constraints are sufficient, or that the variables span
  a useful design space.
- Entity targets are resolved against the supplied catalog at validation time
  only. A block validated against one catalog says nothing about another.

## Operating envelopes (`envelope` module, bead f85xj.17.5)

`scenario` DECLARES load cases and factored combinations; it does not run
them. The `envelope` module is the evaluation half: operating envelopes,
duty cycles, compiled case sets, and governing-case reporting.

### What an envelope is

An `OperatingEnvelope` is a declared SUPPORT — the set of operating points the
author asserts the system may be required to occupy. It is not a probability
distribution, and a corner is not a likelihood. Corner enumeration answers
"what are the extreme admissible points", which is a worst-case question; it
says nothing about how often any of them occurs.

Axes are `Continuous { low, high }` in the axis's own dimensions, or
`Discrete { states }` over named states each classed `Nominal`, `Degraded`, or
`Failed`. A pinned axis (`low == high`) is REFUSED: it is a declared constant,
not an axis, and the fix directs it to where it acts. Exactly one `Nominal`
state is required per discrete axis, because a report that cannot tell a design
condition from a fault condition is misleading about what sized the design.

### Co-occurrence limits are not correlation coefficients

A correlation coefficient constrains MOMENTS; it does not constrain the
SUPPORT. Two axes can be strongly correlated and still jointly attain every
corner of their box. A declared `rho` therefore cannot license dropping a
corner, and no API here accepts one.

The only relation that shrinks a corner set is
`CouplingRelation::CoOccurrenceLimit { a_coeff, b_coeff, bound, rationale }`,
an explicit statement that `a_coeff*a + b_coeff*b <= bound` bounds the
reachable region. The half-space is CLOSED, so a point exactly on the limit is
admissible — treating it as strict would silently exclude the worst attainable
operating point. Coefficients carry dimensions and every term must share one
dimension with the bound; the dimensional check is exact. Point admission
retains the declared closed inequality without a numerical slack allowance;
nonfinite arithmetic refuses. A numerical vertex that fails this original
membership check after mapping back to physical units refuses publication.
Normalization for shared-axis enumeration is rebuilt from the current ranges,
so changing a range cannot reuse stale normalized coefficients. An empty `rationale` is
refused: a limit that removes worst-case corners without a stated physical
reason is an unaudited assumption.

`CouplingRelation::Unknown` is first-class and is the honest declaration when
nobody has characterised the pair. It drops NO corners — ignorance is not
evidence of infeasibility. `DeclaredIndependent` and `Unknown` produce the
IDENTICAL corner set; only the emitted caveat distinguishes them, which is why
the distinction is typed rather than commented.

### Corner enumeration

The envelope decomposes into connected components of explicit linear limits,
uncoupled axes, and discrete axes. The corner set is the Cartesian product of
these blocks' extreme points. A single-limit pair retains its original
candidate-and-filter arithmetic: the box corners satisfying the limit, plus
the limit line's crossings of the box edges.

A component sharing axes across several limits intersects all its halfspaces
in coordinates normalized by the axis spans. Origin subtraction and transformed
coefficients use the existing `fs-math` double-double arithmetic; rounding into
the numerical row is charged against the normalized span tolerance. Published
physical coordinates must round-trip to the normalized vertex within that
tolerance, so large origins cannot silently erase small bounds or merge
unrepresentable extreme points. Canonically sorted rows include
the box bounds; exact duplicate rows merge. Each n-row active set is solved
through the existing `fs-la::LuWorkspace`. Exact-zero-pivot sets do not supply
isolated vertices. Full-rank solutions must pass finite residual and inverse-norm
conditioning checks, every inequality, and membership after mapping back to
physical units. Unresolved conditioning refuses the whole result instead of
silently dropping a possible extreme point. Individually valid limits with an
empty joint intersection return `envelope-limits-empty`.

Clipping a corner off a rectangle ADDS vertices. The worked reference envelope
goes from four box corners to five. "The corners of a correlated envelope are
not the naive hypercube corners" is therefore NOT the weaker claim that they
are a subset — the count need not even move in that direction.

### Invariants (envelope module)

E1. Shared axes intersect ALL explicit limits. Unknown/independence metadata
    never consumes an axis or hides a later limit. Unknown pairs retain their
    caveat even when one axis also belongs to a limited component.

E2. The corner LIST is canonical: coordinates in declared axis order, corners
    ordered by continuous value and by declared discrete-state position. A
    corner's INDEX is what a compiled case cites as provenance, so swapping the
    two names in a coupling declaration must not permute the list and silently
    renumber every case in every report while changing nothing physical.

E3. Corner and case products are bounded BEFORE allocating the full product.
    Shared components bound retained vertices by `max_corners` and numerical
    work separately by a total active-set allowance. The default is 262,144;
    `enumerate_corners_with_candidate_limit` accepts an explicit alternative.
    Each component's complete `m choose n` count is admitted before its first
    solve and charged against the remaining allowance. This cap is independent
    of `max_cases`, and the existing analytic blocks consume none of it.
    `max_axes` is honored by enumeration; `validate()` uses its default value.
    Shared-component workspace allocation failures return a finding rather
    than publishing a partial corner set.

E4. A vertex landing a rounding step outside a box edge is clamped onto the
    edge (`EDGE_SPAN_TOLERANCE`) rather than dropped. Admitting it keeps a real
    extreme operating point; dropping it would lose one, which is the unsafe
    direction.

E5. Vertices are merged on EXACT equality after a canonical sort. Vertices
    coincident only to within rounding are NOT merged; the consequence is a
    duplicated corner case, which is wasteful and never unsound. This also
    applies to shared-axis solves: nearby numerical vertices remain distinct
    and consume the retained-corner allowance.

E6. Duty-cycle weights are declared ONCE. In `Dwells` weighting the weights are
    durations and the fractions are DERIVED; in `Fractions` weighting they are
    dimensionless and must sum to one. There is no representation in which a
    duration and a fraction can disagree.

E7. Ties in `governing_case` report EVERY attaining case. A report that
    silently picked the first would hide that two conditions size the design
    equally — the same discipline as `AmbiguousImportMatch` in the `entity`
    module.

### No-claim boundaries (envelope module)

- An envelope is a declared support and NOT a distribution. Corner enumeration
  is a worst-case question; no corner carries a probability, and nothing in
  this module derives a joint distribution from per-axis marginals. The
  `Unknown` caveat states the constraint any future consumer must honour: the
  corner set of an uncharacterised pair is a SUPERSET of the reachable set,
  which is conservative for worst-case and inadmissible as the basis for any
  probability-weighted statement.

- Shared-axis vertices are numerical estimates. The result carries
  `envelope-corners-numerical`: residual and condition tests are not certified
  enclosure or exact-arithmetic feasibility proofs. Near-singular active sets
  may refuse even if another numerical method could resolve the region.
  An arbitrary nonlinear physics QoI need not attain its maximum at a vertex;
  enumerating support vertices alone does not prove that optimization claim.

- `weighted_aggregate` is a dwell-weighted mean of per-point STEADY results,
  labelled `AggregationBasis::SteadyApproximation`. It equals the true time
  average only where every dwell is long compared with the system's thermal
  time constant. This module integrates NOTHING; transient evaluation of a duty
  cycle is `fs_conduction::duty`. The caveat is emitted unconditionally.

- `quasi_steady_check` MEASURES that premise rather than asserting it, and is
  available only under `Dwells` weighting. Under `Fractions` weighting the
  condition is not merely unmet but UNMEASURABLE — no absolute time exists to
  compare against a time constant — and the refusal says so.

- `compile_case_set` is not the authority on declaration validity;
  `Scenario::validate` is. Compilation re-resolves only what it must in order
  to build provenance, and reports what it finds using the same violation
  codes.

- A governing case is the worst value in a DECLARED sense over the supplied
  case values. It carries no evidence about the values themselves: this module
  performs no solve and holds no physics.

- `single_failure_axis` produces `n + 1` states, never `2^n`. Exhaustive
  multi-unit failure enumeration is deliberately absent: the count is
  exponential in a quantity nobody bounds at declaration time, and which
  multi-failure combinations are worth analysing is a judgement about
  redundancy, not a product. Multi-unit failure states must be declared
  explicitly.

- `reference_cooling_envelope` is REPRESENTATIVE, not canonical. No repo-wide
  "reference cooling scenario" artifact exists; the same honest boundary the
  `entity` module records for its own fixture applies here.

## Analytic physical velocity of moving frames

`FrameTree::prepare_kinematics` admits one immutable borrowed ancestor path
under explicit frame-row and history-scalar limits. Fixed, rotating, translating
and scheduled-tilt motions compose through the original native motors. Table
histories remain borrowed; scalar validation and fallible native Chebyshev
differentiation happen once. Sampling allocates nothing and performs no tree
lookup or history rescan. Table rate lookup is logarithmic; smooth polynomial
value/rate queries poll per coefficient, and composition polls per frame.

`FrameKinematics` retains WORLD pose, origin, origin/angular velocities and
origin/angular accelerations at one physical time. `velocity_at_world_point`
evaluates the rigid
carrier field at an Eulerian query location. `point_in_world` instead maps a
local point and its explicitly relative rate, adding origin transport and
angular transport to the rotated relative velocity. These distinct operations
do not change the rotation-only semantics of existing absolute vector payloads.

`point_motion_in_world` and `point_motion_in_frame` are reciprocal analytic
point-motion maps at the sampled time. The inverse returns source-frame
coordinates and their first two derivatives, subtracting origin, Euler,
centripetal and Coriolis transport before rotating into local axes. Both
queries allocate nothing and refuse nonfinite inputs or unrepresentable results.
They do not integrate motion or apply fictitious forces to another solver.

Rates are analytic derivatives of the same clamped scalar histories. Ramp
corners, Hold jumps and unequal represented one-sided Linear knot rates refuse;
Chebyshev endpoints require a zero rate to meet the constant exterior. No
temporal side, impulse, finite-difference scale or trajectory smoothing is
invented. Malformed paths/data, unrepresentable rates, budget excess and
cancellation publish no partial result. This supplies instantaneous rigid
kinematics, not swept-geometry certification, mesh motion, a rotating-frame
integrator or recovery of coordinate information already rounded away.

G0/G1/G3/G4 cases in `tests/frame_kinematics.rs` use independent analytic point
trajectories, off-center rotation, noncommuting moving ancestors, explicit
relative motion, fixed WORLD probes, translating schedules, polynomial rates,
clamp/jump refusal, dimensions/topology, budgets and cancellation.
Inverse-motion tests additionally differentiate inertial straight lines in
both rotation directions and independently compose nested accelerated frames.

## Translating scenario frames

`FrameMotion::Translating` declares a finite unit direction in parent coordinates
and a dimensioned displacement history in metres. Fixed parent offsets provide
the reference origin. Pose evaluation, semantic validation, canonical IR and
validation-work accounting all use this same history. The IR form is
`(translating (vec dx dy dz) SIGNAL)`; existing motion forms retain their encoding.
The analytic kinematics owner differentiates displacement to physical speed.
Ordinary absolute vector payloads still rotate components only and acquire no
implicit carrier velocity. `tests/translating_frames.rs` covers parent-axis
composition, canonical round trips, velocity-reference semantics, malformed
coordinates/units and retained-history budgets.


### Cancellable public time-history evaluation

`TimeSignal::eval_with_checkpoint` validates and samples the existing signal
representation under a caller-supplied checkpoint. Table validation and
Chebyshev validation/evaluation poll their original loops; admission and final
publication are also cancellable. The outer result preserves the checkpoint
error and the inner result preserves the ordinary scenario diagnostic. No
partial scalar is returned. Every call revalidates public mutable histories.

The existing `eval` keeps its optimized spectral dispatch. The cancellable
lane uses the original bit-identical portable recurrence and retains units,
exact-knot behavior, interpolation and clamped tails. G0/G4 regressions in
`signal::validation_internal_tests` cover independently specified sample
values, malformed unsampled data, and cancellation during validation,
recurrence and publication. These are source-level tests, not a measured
cancellation-latency guarantee.

## Physical-time Launder–Sharma channel transport

Under `rans-rung`, `RansSolver::advance_launder_sharma` advances mean
velocity, turbulent kinetic energy and modified dissipation over the same
physical interval on the existing stretched wall-normal channel grid. This
is constant-property, fully developed, incompressible 1-D mechanical flow.
The stationary resolved wall prescribes U=k=modified-epsilon=0; the
zero-flux centerline has its own solved half control volume. The model-card
coefficients are used without dimensional floors. Turbulent nodes require
strictly positive k and modified epsilon; the globally zero laminar state is
an exact invariant. Mixed zero turbulence is explicitly refused.

The low-Re closure retains
`nu_t=C_mu exp[-3.4/(1+Re_t/50)^2] k^2/modified-epsilon`,
`Re_t=k^2/(nu modified-epsilon)`,
`D=2 nu |d sqrt(k)/dy|^2`,
`f2=1-0.3 exp(-Re_t^2)`, and the additive modified-epsilon source
`E=2 nu nu_t |d²U/dy²|²`.
The source equations follow NASA TM-110446 Part B section 3
(<https://ntrs.nasa.gov/api/citations/19970017828/downloads/19970017828.pdf>);
the admitted card retains the original Ceps1=1.44 convention. Three
linear-time tridiagonal solves use backward-Euler diffusion and positive
Patankar destruction with lagged constitutive coefficients. This is a
first-order segregated step, not a converged nonlinear endpoint. No thermal,
buoyancy, porous, transition, wall-function or 3-D model is implied.

Shared-face eddy work lost by the mean equation supplies exactly one k
production term. The returned report separates molecular dissipation,
eddy transfer, wall k loss, actual discrete destruction and backward-Euler
temporal loss. Mean and turbulent balance defects are computed from local
inventory increments. These are discrete mechanical accounts per unit
density and span, not total thermodynamic energy. Updated k and epsilon
recompute the returned eddy viscosity.

`RansTransportWorkspace::try_new` admits a caller-supplied node ceiling
and allocates nine reusable f64 fields (72 bytes per node, excluding
allocator bookkeeping). A step allocates no numerical buffers.
Cancellation is checked throughout numerical loops and immediately before
joint field publication. Invalid input, singular mixed-zero turbulence,
allocation failure, unrepresentable arithmetic or cancellation returns
without changing accepted fields; scratch may change.

Eight native transport regression groups cover an independent dense laminar
momentum solve; large-step positivity and buffer reuse; analytic stretched-grid
D/E including centerline curvature; independently integrated mean/k budgets
and epsilon-equation residual; unforced decay; signed reversal and consistent
unit rescaling; invalid/late-failure rollback; and every cancellation poll
with retry. With the original card and BLAKE3 owner, all 19 module tests and
8 existing RANS integration tests passed on pinned nightly-2026-07-06.
This is native validation of these source modules, not a full-workspace test
or an empirical turbulent-channel calibration.

## Conservative transient heat with transported channel turbulence

`RansSolver::advance_launder_sharma_with_heat` advances the same momentum,
k and modified-epsilon equations, then prepares sensible heat before jointly
accepting all five fields. `RansHeatLoad::coupling` selects passive transport
or physical dissipation-to-heat coupling, described below. Its thermal diffusivity is
`k_thermal/(rho*cp) + nu_t/Pr_t`, using the newly prepared mechanical
endpoint's eddy viscosity and the admitted turbulent Prandtl number.
`RansHeatLoad` supplies a signed wall heat flux [W/m²], positive into the
channel, and optional per-node volumetric heating [W/m³] held over the
physical interval. Both wall and centerline half-cells retain thermal
storage; the centerline exterior is insulated.

One symmetric face conductance supplies equal/opposite neighbor fluxes on
the stretched grid. Backward Euler solves temperature increments, preserving
a uniform unforced temperature exactly and avoiding a large-background
temperature right-hand side. The existing tridiagonal arrays are reused:
the coupled step still needs only the original nine f64 fields and makes no
per-step numerical allocation. The endpoint report retains the mechanical
budget and adds thermal inventories/change per unit wall area [J/m²], wall
and integrated volume heat inputs [W/m²], and a thermal balance defect.
Compensated local accepted-temperature increments measure the actual
representable inventory change, including endpoint rounding.

Positive finite thermal material parameters, finite correctly sized heat
loads and positive finite temperature endpoints are required. Cancellation,
late thermal failure or an unrepresentable operator/inventory leaves
accepted momentum, turbulence, eddy viscosity and temperature unchanged;
the same workspace supports retry. Mechanical-only stepping retains its
previous numerical path and publication semantics.

Temperature does not change material properties. Optional streamwise
Boussinesq feedback is described below; the default thermal load has none. Passive
coupling leaves mechanical losses separate; dissipative coupling deposits the
physical losses described below. This remains a constant-property thermal
channel rather than a variable-density total-energy model. No axial heat
removal is inferred: nonzero net input changes thermal inventory rather than
defining a thermal steady state.

Seven new native thermal regression groups compare the endpoint against an
independent dense physical-unit solve; verify wall/volumetric heating and
rho-cp storage scaling; distinguish updated versus frozen eddy diffusivity
and authored Prandtl numbers; check the no-source maximum principle and
exact uniform-temperature invariant; admit signed cooling until the
temperature bound; refuse invalid inputs and late arithmetic without partial
state; and cancel at every observed poll before exact retry. All 26 module
tests and 8 existing RANS integration tests passed in the focused pinned
nightly build with the original card and BLAKE3 owner. Full-workspace and
empirical turbulent heat-transfer validation remain outside that evidence.

## Adaptive physical windows for transported channel turbulence

`RansSolver::advance_launder_sharma_adaptive` advances the original implicit
Launder-Sharma momentum, kinetic-energy and modified-dissipation steps over
a bounded physical window, optionally including the original conservative
heat step with its explicitly selected physical coupling. Pressure gradient,
heat-coupling choice and optional wall/volumetric heat load are held constant
throughout the window. The no-heat route preserves
temperature and does not impose thermal-material admission. This is the
one-dimensional transported channel entry, separate from the legacy frozen
relaxation screen.

Every trial compares one full native step against two native half steps.
The two-half-step trajectory is accepted only if both the scaled local
error and an explicit resolved-field change limit pass. Controls provide
physical-unit absolute allowances for velocity, k, modified dissipation,
eddy viscosity and temperature, a common relative allowance, interval
bounds and a total attempt ceiling. Eddy-viscosity error uses the coarse
and refined constitutive endpoints rather than a potentially stale input
cache. A separate change bound on each transported field at both half and
full endpoints rejects stiff decay that a coarse/refined endpoint comparison
alone could miss. No field clipping, epsilon floor or Richardson
extrapolation is introduced; accepted states use the original positive
native steps. Arithmetic refusals may refine the interval, while invalid
inputs and cancellation refuse the window. A final endpoint remainder may
be shorter than the declared minimum retry interval.

`RansAdaptiveWorkspace` reserves the original nine work arrays and three
complete state images once: 24 f64 arrays, or 192 numerical bytes per node.
The node ceiling precedes allocation, and each trial invokes at most three
native steps without allocating. All intermediate acceptance remains inside
the workspace. Exhausted attempts, an unrefinable interval, cancellation or
other failure leave every caller field unchanged across the entire window;
success publishes the final state after the last cancellation checkpoint.

`RansAdaptiveReport` records actual attempts, accepted/rejected intervals and
native step calls. Compensated mechanical and optional heat accounts contain
only accepted fine half steps, with time-averaged mechanical rates and
integrated wall/volume heat. Rejected coarse or refined trajectories never
contribute. Each accepted half step refreshes the turbulence closure, and
its heat solve uses that mechanical endpoint's eddy diffusivity.

Seven new adaptive regression groups compare velocity and temperature mode
decay with independently derived semidiscrete eigenvalues; require tighter
tolerances to improve endpoint error; reproduce native half-step states and
accounts; exclude rejected nonzero heat inputs from accepted budgets; check
active turbulence from an empty eddy cache; reject stiff endpoint aliasing;
exercise whole-window refusal and every observed cancellation poll; and
verify physical admission plus stable addresses/capacities for all 24 work
arrays. All 33 RANS module tests and 8 existing RANS integration tests passed
in the focused pinned native build with the original card and BLAKE3 owner.

Step doubling estimates first-order local temporal error. It is not a global
error certificate, a spatial-resolution criterion, a general forcing-event
resolver, or evidence of empirically validated turbulent heat transfer.
The bounded channel geometry, original closure assumptions and thermal
scope remain unchanged; full Cargo/workspace validation was not run.

## Physical dissipative heating in transported RANS

`RansHeatLoad::coupling` selects `RansHeatCoupling::Passive` (the default)
or `Dissipative`. The latter deposits molecular mean-flow dissipation and
the accepted k equation's physical destruction into sensible heat, through
the original implicit thermal operator. Each molecular face loss is divided
between its two thermal half cells, including the wall thermal inventory.
Each turbulent source is the actual local implicit destruction
`rho * ((epsilon_old + D_old) / k_old) * k_new`, with the same low-Re D term
and dual-cell measure as the mechanical step. This retains the transported
modified-dissipation definition rather than mistaking it for physical epsilon.

Mean-flow eddy work already produces k and is never deposited a second time.
Backward-Euler temporal loss remains numerical dissipation, and diffusive k
flux through the prescribed wall remains an exported mechanical boundary
loss. Neither is silently turned into fluid heat. The combined discrete
mean/turbulent/sensible inventory therefore balances pressure work and
imposed heating against those explicit residual mechanical losses, up to the
reported numerical balance defects. With optional Boussinesq coupling, the
same account also includes the separately reported buoyancy work. Temperature
does not change material properties.

`RansThermalTransportReport` separates imposed wall/volume heat from
`molecular_heat_input_w_m2` and `turbulent_heat_input_w_m2`. Its thermal defect
subtracts all imposed and generated inputs. The adaptive owner integrates
the two generated inputs separately as `molecular_heat_j_m2` and
`turbulent_heat_j_m2`; only accepted fine half steps contribute. Generated
heat varies with the actual evolving mechanics, even though the authored
coupling and external loads are constant over a window.

The mechanical production buffer is reused after the epsilon solve to retain
local physical losses. No numerical arrays are added: a single step retains
nine arrays, and an adaptive window retains 24. Both routes keep their atomic
publication, cancellation, finite-temperature and bounded-work semantics.
Default passive stepping retains its previous field behavior; explicit load
literals can use `..RansHeatLoad::default()` to select that choice.

Five new native groups compare spatially distributed heating against the
independent dense physical-unit thermal solve; close an independently
integrated combined energy balance on stretched grids in laminar and active
turbulent cases; distinguish physical heating from eddy transfer, numerical
loss and wall loss; exclude rejected adaptive trial heat; exercise every
observed coupled cancellation point and reuse all nine buffers; and refuse
unrepresentable generated heat before publishing mechanics. The existing
exact two-half-step adaptive replay and 24-allocation test also runs with
dissipative coupling. All 38 RANS module tests and 8 existing RANS integration
tests passed in the focused pinned native build using the original card and
BLAKE3 implementation. Full Cargo/workspace and empirical turbulent heat
transfer validation were not run.

## Cartesian tensor execution and native stress loading

`TensorPayload::world_tensor_at` executes the existing 3-by-3 Cartesian tensor
carrier with the same fixed/held/linear history owner as scalar and vector
payloads. Both indices transform as `R T R^T`; translation contributes nothing,
and frame evaluation retains physical time when source values clamp or wrap.
Exact symmetric inputs remain exactly symmetric; nonsymmetric inputs are not
projected. Original quantity and parity metadata survive. Other shapes/bases,
reference resets, distributions and nonfinite arithmetic refuse before
publication. The sampler allocates no history and retains the 256-frame cap
and existing checkpoint boundaries. The canonical payload and BC vocabularies
are unchanged.

`fs-solid::loads3::history::SurfaceHistory3::Stress` owns physical stress
admission and reference-face traction. The focused `tensor_execution` tests
specify two-index rotation, canonical replay, physical-time sampling and
cancellation/refusal behavior. Source syntax was checked with pinned rustfmt
before the execution environment disconnected. Cargo typechecking and test
execution remain unverified; no passing runtime or scientific-validation
claim is made for this new path.

## Typed scalar pressure boundaries on native fluid paths

`IncompressibleFlow/PressureOutlet` admits the existing canonical scalar payload
alongside legacy scalar/signal values. `BoundaryCondition::pressure_at` shares
the scalar history and physical-time frame evaluator. It requires matching
boundary/payload frames, even parity, and either dimension-only Pa or exact
Pressure semantics in static/instantaneous form. Stress, AcousticPressure,
amplitude forms and unsupported source/reference policies refuse. Declared
fixed, held, linear and outside-domain behavior is preserved without cloning
history. Gauge/absolute interpretation remains explicit at the receiving
physical owner; frames do not add hydrostatic or dynamic pressure.

`fs-couple::scenario_pressure` consumes this sample through its original
material-scaling and native boundary preparation, including the specialized
D3Q19 and generic D3Q19/D3Q27 paths and mixed native boundary steps. No wire
schema, pressure-to-density law or solver is duplicated. Focused scenario
regressions specify canonical replay, semantic admission, time policy and
cancellation; native-fluid regressions specify legacy-source equivalence over
actual steps and refusal/retry preservation. These new tests have not run:
Cargo typechecking and execution remain blocked by the unavailable build
environment, following dependency preparation failure.

## Canonical prescribed traction vectors and stress tensors

The existing Elasticity/Traction row admits an explicit Cartesian traction
vector or 3-by-3 stress tensor as well as its existing legacy scalar carriers.
Canonical payload encoding and row tokens are unchanged. Typed admission
checks shape, row/payload frame agreement, even parity and the same
`tensor::stress_contract` used by the native solid loader: dimension-only Pa or
static/instantaneous Stress. Semantic Pressure and amplitude quantities do not
become stress because they share dimensions. The receiving surface owner
resolves normals and checks sampled tensor symmetry; no scalar direction or
pressure sign is inferred.

The typed boundary tests specify rank, quantity, parity and frame refusals plus
canonical vector/tensor replay. Native affine-equilibrium and manual-force
regressions now enter through decoded tensor and declared vector boundary
rows. This extension received source review only: the execution environment
became unavailable during runtime-dependency compilation before these changes
could be compiled or tested.

## Finite conducting walls with transported RANS

`RansSolver::advance_launder_sharma_with_conjugate_wall` advances the original
momentum, k and modified-epsilon step together with fluid sensible heat and
a finite stationary layered wall. `RansConjugateWall` holds admitted cell
thickness, volumetric heat capacity, normal conductivity and cell-center
temperature, ordered from the exterior toward the fluid. Original fluid
wall-node half-volume storage is retained. Solid half-cell series resistances
and the final solid half-cell supply conduction; no empirical heat-transfer
coefficient or turbulent conductivity is introduced into the solid.

The thermal subsystem is a single backward-Euler system. A tridiagonal
Schur elimination supplies its exact positive linear impedance to the
original fluid thermal operator. Positive prefix admittances avoid
subtraction of nearly equal conductances. The original fluid solver then
prepares its complete endpoint, followed by solid back-substitution and
one joint publication. The work is O(fluid nodes + solid cells), with no
coupling iteration, dense production matrix, full-fluid clone or per-step
numerical allocation. `RansConjugateWorkspace` retains the original nine
fluid arrays plus four scalars per solid cell under explicit node/layer
ceilings.

`RansConjugateHeatLoad` supplies signed exterior heat flux, optional solid
and fluid volumetric heating, and the existing passive/dissipative choice.
Dissipative coupling retains exactly the original molecular loss and accepted
turbulent destruction; mean-to-k transfer and numerical losses are not
deposited again. Temperature differences relative to the opening fluid
interface preserve a uniform unforced thermal equilibrium exactly.

The report independently integrates each represented solid and fluid thermal
inventory and local inventory increment. Interface heat is recomputed from
the actual endpoint temperature jump and physical conductance; the difference
from the eliminated boundary flux remains an explicit equation defect.
Fluid, solid and combined heat-balance defects are reported without repairing
inventory. These are floating-point diagnostics, not certified error bounds
or automatic balance-tolerance enforcement. Every source, arithmetic,
nonpositive-temperature or cancellation refusal preserves both caller-owned
physical states; scratch remains reusable for exact retry.

Five new native groups compare the complete thermal endpoint with an
independently assembled dense physical-unit solid/fluid system, including
dissipative heating; preserve exact uniform and layered stationary
conduction states; recover closed-system equilibrium from the actual two
inventories and heat capacities; cancel at every observed poll and replay;
and refuse invalid materials, shapes, budgets and excessive cooling
atomically. All 43 RANS module tests and eight integration tests passed in
the focused pinned native build with original card/BLAKE3 code. The existing
thermal and adaptive routes also passed their unchanged behavior checks.

This remains constant-property one-dimensional stationary-wall conduction
coupled to the existing first-order segregated RANS screen. The single-step entry advances one authored physical interval; the joint
adaptive entry described below controls complete wall/fluid windows. Neither
entry infers temperature-dependent material properties, contact resistance,
radiation, phase change or axial heat removal. Optional streamwise Boussinesq
feedback is described below. No full-workspace, empirical conjugate turbulent heat
transfer or three-dimensional turbulence validation is claimed.

## Typed scalar thermal boundary execution

`Thermal/Dirichlet`, `Neumann` and `Robin` admit the existing scalar payload
alongside legacy values. `BoundaryCondition::thermal_at` uses the ordinary
scalar evaluator with exact per-kind dimensions, matching boundary/payload
frames, even parity and no mass-flow compatibility tag. Semantic Dirichlet
values must be `AbsoluteTemperature/Static`; temperature differences refuse.
Flux and transfer coefficients retain dimension-only W/m² and W/(m² K), since
the semantic registry has no such kinds. Sources retain fixed/held/linear
interpolation and Refuse/Clamp/Periodic tails, with frame evaluation at physical
time and the existing 256-frame limit. No table is copied during sampling.

`fs-conduction` consumes this sample through its original mesh-bound thermal
boundary and transient owners, preserving outward heat-flux signs, separately
declared Robin reference temperature and native energy accounting. Its event
scheduler clips finite typed-table and used frame-motion knots, takes exact
held left values and explicitly refuses periodic event schedules unless
unrolled; explicit endpoint sampling retains periodic behavior. The canonical
wire schema is unchanged. Focused source regressions cover semantic admission,
replay, native backward-Euler equivalence and a physically integrated surface
pulse. These new thermal changes are source-reviewed only: the execution
environment disconnected before Rust formatting, typechecking or test execution.


## Physical vector heat-flux boundary execution

`Thermal/Neumann` admits legacy normal-flux values, typed scalar normal flux,
and typed three-component physical heat-flux vectors through
`Expectation::ValueOrScalarOrVector`. All carry exact W/m² dimensions; typed
values retain matching boundary/payload frames and ordinary even parity.
The scalar sign belongs to the consuming thermal boundary owner. A vector
carries direction, not an inferred normal or total power.

`BoundaryCondition::heat_flux_world_at` uses the existing vector sampler for
fixed, held and linear sources, declared tails and physical-time rotation.
Frame translation does not act on a free heat-flux vector. Unsupported basis,
reference reset, distribution, shape, frame and cancellation refuse normally.
The native conduction owner projects WORLD components onto each original
exterior-face normal and retains its original face measure and region partition.
No wire schema, geometry selector, material law or time integrator is added.

Focused scenario regressions cover canonical scalar/vector replay, interpolated
components, wrong rank/dimensions/frame/parity/role and cancelled sampling.
Native conduction/history regressions cover multiple face normals and actual
endpoint heat accounting. The changed source and tests pass pinned Rust syntax
parsing; compilation and runtime tests have not run in this environment.

## Adaptive coupled-wall turbulence windows

`RansSolver::advance_launder_sharma_conjugate_adaptive` advances the existing
transported channel and finite conducting wall over one complete constant-load
window. A shared internal controller drives both this path and the original
fluid-only adaptive entry. It compares one full native step with two native
half steps and includes every solid temperature in the local error and change
checks. The temperature absolute allowance, common relative allowance, interval
bounds and attempt cap remain explicit in `RansAdaptiveControls`.

Each trial uses the original monolithic solid/fluid heat solve. The newly
prepared turbulence and optional physical dissipation-to-heat sources refresh
at each half step. No temperature extrapolation, clipping, inventory repair or
extra constitutive model is introduced. The wall material is bound exactly to
the workspace; caller temperatures may change between windows.

Only accepted fine half steps enter the compensated mechanical, fluid-heat,
solid-heat and interface accounts. `RansConjugateAdaptiveReport::fluid` retains
the original adaptive diagnostics and the fluid's eliminated interface heat
input. Its `wall` account independently retains solid storage, exterior and
volumetric input, actual interface heat, interface-equation defect, solid
balance defect and combined thermal defect. Exterior and interface heat are
distinct quantities; internal heat exchange is never counted as an external
source. Reported balance defects are diagnostics rather than enforced bounds.

`RansConjugateAdaptiveWorkspace` retains 24 f64 fields per fluid node and ten
f64 values per wall layer, including one private copy of the three material
properties. Fluid-node and wall-layer ceilings precede allocation. Material
is retained once, and three temperature images serve accepted, full and
refined trajectories. Trials allocate no numerical buffers and invoke at most
three original native steps. Cancellation, exhausted attempts, unrefinable
intervals and late failures preserve both caller-owned physical states over
the entire window; retry reuses the same workspace.

Six new native groups check an independently assembled thermal-generator
matrix exponential and temporal refinement, a fast wall mode that would pass
fluid-only error checks, exact two-half-step state and account replay, rejection
of trial heat from accepted budgets, joint mechanical/thermal energy accounting,
every cancellation poll with exact retry, material binding and work/refinement
refusal. All 49 RANS module tests and eight integration tests passed with the
original card and BLAKE3 implementation. Full Cargo/workspace validation was
not run.

Local step doubling does not certify global error, resolve forcing events or
establish empirical model accuracy. Relative temperature allowances scale with
absolute temperature; callers must supply absolute tolerances appropriate to
the thermal contrasts they need to resolve. The original stationary,
constant-property, one-dimensional wall/channel assumptions remain unchanged.

## Active thermal buoyancy in transported channel flow

`RansHeatLoad::buoyancy` and `RansConjugateHeatLoad::buoyancy` optionally
carry an admitted `RansBoussinesqForce`. The existing physical-time heat,
conducting-wall and adaptive owners then apply
`a_b = -g_streamwise * beta * (T_old - T_reference)` in the native momentum
equation. Gravity is a signed physical acceleration along the mean flow;
the prescribed pressure gradient excludes reference-density hydrostatics.
Temperature therefore changes mean shear, shear production, transported
k/modified epsilon and subsequent turbulent heat diffusion. Opening
temperature drives each native step, and each accepted half step supplies
the next opening state. This remains first-order segregated coupling.

The material convention follows the Boussinesq equation of state
`rho/rho_reference = 1 - beta*(T-T_reference)`
(<https://doc.openfoam.com/2306/tools/processing/models/thermophysical/equation-of-state/rtm/Boussinesq/>).
Density otherwise remains constant in inertia and heat storage. The caller
declares a maximum `|beta*(T-T_reference)|` in `(0, 0.1]`; both opening and
candidate fluid temperatures must satisfy it. Exceeding this limit refuses
the complete fluid/wall step or adaptive window without clipping. The limit
restricts the declared regime; it is not a certified model-error bound.

`RansTransportReport::buoyancy_power` separately measures the actual nodal
force times accepted velocity over the mechanical dual cells. Mean-energy
balance includes this external work. Buoyancy work is not directly deposited
as sensible heat, and the existing dissipative option still transfers only
physical molecular and modeled turbulent destruction. Adaptive accounts
integrate only accepted fine-step buoyancy work. The default has no buoyancy;
zero beta is also exactly equivalent on the verified fixture. The original
nine fluid buffers, conjugate storage and allocation-free stepping are retained.

Five focused groups verify independently assembled momentum and energy
balances in laminar and turbulent states with either gravity sign, actual
feedback into k/epsilon/eddy heat transport, reference-pressure covariance,
zero-force equivalence, second-order spatial convergence to a manufactured
vertical thermal channel's quartic velocity, coupled-wall/adaptive half-step
replay, regime refusal and every native cancellation poll. All 54 RANS module
tests and eight existing integration tests passed in the pinned native build
using original card, solver and BLAKE3 sources. Full workspace validation is
blocked by missing constellation sibling checkouts; DSR/RCH are unavailable.

This is a fully developed one-dimensional low-fidelity screen with gravity
parallel to mean flow. Under its existing scalar gradient-diffusion closure,
`g dot grad(T)=0`, so no extra buoyant k production is introduced. No transverse
stratification, axial heat transport, variable material, gravitational-potential
inventory, transition or empirical general mixed-convection accuracy is claimed.

## Nuclear physics token and `draft-nuclear` v2 minor extension (`3gc12.11.21.4`)

- `assembly::draft::PhysicsDomain::Nuclear` (`"nuclear"`, wire tag `7`) adds the nuclear physics domain label without altering existing domain tags.
- `DraftPartDecl::nuclear_data: Option<MaterialRef>` carries `:nuclear-data "<card>"` (required whenever `physics` contains `PhysicsDomain::Nuclear`, refused otherwise). `DraftInitialState::fission_power: Option<QtyAny>` carries optional initial fission power (`[2, 1, -3, 0, 0, 0]` W, finite and nonnegative). Both fields are omitted from `fmt::Debug` when `None` so existing non-nuclear `DraftAssembly::content_hash()` digests remain bit-identical.
- In frozen `scenario.assembly` v2 (`ASSEMBLY_DESCRIPTION_SCHEMA_VERSION = 2`), nuclear fields serialize in the sorted typed named extension section `SECTION_DRAFT_NUCLEAR = "draft-nuclear"` only when at least one part sets `nuclear_data` or `fission_power`, keeping non-nuclear v2 wire bytes bit-identical (minor extension per `schema-policy.json`). Empty, unsorted, out-of-bounds, or orphaned `draft-nuclear` sections refuse explicitly.

## Aerodynamics physics token, `Planform`/`Rotor` primitives, and `draft-aero` v2 minor extension (`3gc12.11.20.5`)

- `assembly::draft::PhysicsDomain::Aerodynamics` (`"aerodynamics"`, wire tag `8`) adds the aerodynamics physics domain label without altering existing domain tags.
- `PrimitiveShape::Planform` (wire tag `4`, generator `"Primitive.Planform.draft.v1"`) carries trapezoidal wingspan `span`, `root_chord`, `tip_chord` (`LENGTH`, `> 0`), `sweep` and `dihedral` (`Dims::NONE` [rad], `|.| < pi/2`), `twist` (`Dims::NONE` [rad], `|.| <= pi/2`), `camber` (`Dims::NONE`, `[0, 0.25]`), and airfoil section card reference `section: MaterialRef`. `PrimitiveShape::Rotor` (wire tag `5`, generator `"Primitive.Rotor.draft.v1"`) carries `radius` (`LENGTH`, `> 0`), `hub_radius` (`LENGTH`, `0 <= hub_radius < radius`), `blades` (`>= 1`), non-empty strictly ascending radial `chord` `(r/R, c [m])` and `twist` `(r/R, theta [rad])` tables over `[hub_radius/radius, 1]` (`|theta| <= pi/2`), and `section: MaterialRef`. Exact projected area, mean aerodynamic chord, aspect ratio, solid mass, and diagonal inertia helpers take explicit density and section thickness parameters with zero hidden defaults.
- `DraftEnvironment::wind: Option<[QtyAny; 3]>` carries optional uniform ambient wind `[u, v, w]` (`[1, 0, -1, 0, 0, 0]` m/s). It is omitted from `fmt::Debug` when `None` so existing non-aero `DraftAssembly::content_hash()` digests remain bit-identical.
- In frozen `scenario.assembly` v2 (`ASSEMBLY_DESCRIPTION_SCHEMA_VERSION = 2`), `DraftEnvironment::wind` serializes in the sorted typed named extension section `SECTION_DRAFT_AERO = "draft-aero"` (lexicographically before `"draft-assembly"`) only when `wind.is_some()`, keeping non-aero v2 wire bytes bit-identical (minor extension per `schema-policy.json`). Empty, unsorted, trailing-byte, or orphaned `draft-aero` sections refuse explicitly.
- `assembly::draft::JointKind::Ball` (appended wire tag `5`, preserving tags `0..=4`) admits a spherical three-DOF joint on the root or any parent part with zero `axis`, no `pitch`/`spring`/`rest`, and optional cone half-angle limits `(0, max_angle_rad]` with `0 < max_angle_rad <= pi`. Optional `DraftPartDecl::gravcomp: Option<f64>` (finite, requiring `PhysicsDomain::Mechanics`) and `JointDecl::{armature, frictionloss}: Option<QtyAny>` (finite, nonnegative, matching `[kg*m^2]`/`[N*m]` for revolute/helical/ball and `[kg]`/`[N]` for prismatic; refused on `Free` and `Fixed`) are omitted from `fmt::Debug` when `None` (preserving existing draft hashes) and serialize in sorted typed named extension section `SECTION_DRAFT_MECHANICS = "draft-mechanics"` (`"draft-assembly" < "draft-mechanics" < "draft-nuclear"`) only when present (keeping existing v2 wire bytes bit-identical; empty, unsorted, out-of-bounds, non-finite, trailing-byte, and orphaned sections refuse).
