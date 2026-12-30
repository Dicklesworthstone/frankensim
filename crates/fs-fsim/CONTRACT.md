# fs-fsim Contract

## Purpose and layer
`fs-fsim` (layer `L6`, HELM) owns the wasm32-clean FrankenScript AST (`ast`), isomorphic canonical s-expression (`sexpr`) and JSON (`json`) syntaxes, structured `IrError`, the single `.fsim` assembly codec (`codec`), and the unified SI display unit table (`UNIT_DIMS`, `dims_to_unit`) shared by `fs-cli`, `fs-ir`, and `fs-runtime`.

## Public types and semantics
- `ast::{CountUnit, CountValue, Node, NodeKind, Span}`: span-bearing typed AST over `fs-qty` dimensions.
- `sexpr` and `json`: deterministic total parsers and canonical checked printers with lossless round-trip isomorphism.
- `IrError`, `IrErrorKind`: structured syntax and shape refusals carrying byte spans and fix hints.
- The optional environment `:gravity` sets three world-frame accelerations
  (`m/s^2`) in the existing scenario and draft. Omission preserves Earth lab
  gravity. Zero is explicit and valid. A scalar motion needs a declared
  prismatic axis to project weight. Three-dimensional network owners consume
  the vector directly.
- `codec::{AdmittedAssembly, AssemblyAnalysisMode, CodecRefusal, MAX_PACK_BYTES, MAX_PACKS, PackCatalog, PackEntry, PackKind, admit_assembly_source}`: single shared `.fsim` parser, Five Explicits admission, and `fs-matdb` card-pack store builder used by both `fs-cli` and `fs-runtime`. Supports `:kind shell`, `:fidelity (modal <mode_count>)`, and `(tensioned-disk :radius <m> :thickness <m> :tension <N/m> :radial-intervals <int> :azimuths <int>)`, refusing missing attributes or wrong tension dimensions (`N`/`Pa`) by name. Parses `(controller "<name>" :sensor ("<part>" "<signal>") :actuator ("<part>" "<port>") :sample-rate <Hz> :law (pid :kp .. :ki .. :kd .. :setpoint ..))` into a `ControllerDecl`; unsupported laws, an unknown part or a malformed pair refuse by name, and the gains' units are checked when the assembly lowers. Parses `(gear :teeth <int> :module <m> :face-width <m> :pressure-angle <rad> [:profile-shift <x>] :bore-radius <m>)` geometry into a `GearGenerator` (profile shift 0 unless declared) and `(gear-mesh "<name>" :driver "<part>" :driven "<part>" :pressure-angle <rad> :center-distance <m> [:backlash <m>] :card "<interface card>")` into a `GearMeshDecl` whose tooth counts are the two parts' own and whose card is bound to the `involute-gear-mesh` family; a part declared below the mesh, a part without gear geometry or a missing card refuses by name. Parses `(spiral-spring :inner-radius <m> :outer-radius <m> :turns <x> :blade-thickness <m> :blade-height <m>)` geometry into a `SpiralSpringGenerator`, and a joint's `:spring "<part>"` into `JointDecl::spring`, the spring-beam part declared above the joint that the joint mounts; an unknown part refuses by name, and draft admission refuses the rest (see fs-system's CONTRACT).
- A rope: `(interface "<name>" :kind rope :a "<part>" :b "<part>" :point
  (<m> <m> <m>) :normal (<x> <y> <z>) :diameter <m> :length <m> :maximum-force
  <N> :material "<card>" [:query-temp <K>])` admits a `DraftInterfaceKind::Rope`
  whose one card is its own material card, read at `:query-temp` (293.15 K
  unless declared). Any other key on a rope, and `:diameter`, `:length`,
  `:material` or `:query-temp` on another kind, refuse by name.
- A field-quantity probe for `"reaction"` names a previously declared
  `hertz-contact` or `rope` via `:interface` and has dimensions
  `(1 1 -2 0 0 0)` (N). This disambiguates an interface and a part with
  the same name. The codec rejects mixed targets, incompatible kinds and
  incorrect dimensions. The runtime reads the interface's step force.
- A latch: `(interface "<name>" :kind latch :a "<part>" :b "<part>")` admits a
  `DraftInterfaceKind::Latch`, which takes no card or state (any other key
  refuses by name); a `(source ... :interface "<name>" :port "closed" ...)`
  drives it with a dimensionless history: a cut is `(step :t <s> :before 0%
  :after 100%)`, since a bare number is not a quantity.
- A controller also accepts `:law (lookup-table (<input> <output>) ...)`, with
  at least two dimensioned breakpoint pairs, uniform input and output units,
  and strictly increasing inputs. Malformed pairs, missing units and invalid
  ordering refuse by name. Its sensor and actuator spellings and declared
  sample rate are the same as PID; lowering checks the breakpoint dimensions
  against those ports and owns interpolation, sample-and-hold and domain
  refusal. Both canonical syntaxes retain the authored breakpoints.
- A normal load: `(interface "<name>" :kind normal-load :a "<part>" :b "<part>")`
  admits a `DraftInterfaceKind::NormalLoad`, which takes no card or state (any
  other key refuses by name); fs-system feeds the one Hertz contact on part `:b`
  its reaction into the one dry-friction mechanical contact on part `:a` as that
  friction's normal force. `:reference-normal-force <N>` on a mechanical contact
  (and on no other kind) is the force its card is read at.
- A joint's rest: `(joint ... :kind revolute ... :stiffness <N*m/rad> :rest
  <rad>)` admits `JointDecl::rest`, the turn at which the stiffness spring is
  unloaded (printed in the draft's `Debug` only when set, so other drafts keep
  their hashes). A rest off a revolute joint, off a turn, with no positive
  stiffness or with a mounted `:spring` refuses by name.
- A free root: `(joint "<name>" :kind free :parent root :child "<part>")`
  admits `JointKind::Free`. The child's declared `:initial` pose and world-frame
  linear/angular velocities are retained for the articulated owner. `:axis`
  is omitted or zero; a nonzero axis, non-root parent, or scalar `:limits`,
  `:damping`, `:stiffness`, `:spring`, `:rest`, or `:pitch` refuses by name.
  Authoring frame transforms preserve the full initial pose and twist;
  recompile metadata exposes the existing 7-position/6-velocity free-joint
  coordinate layout. Physics stepping remains the owner's responsibility.
- Spherical ball joints and passive articulated link/joint attributes:
  `(joint "<name>" :kind ball :parent <root|"part"> :child "<part>")` admits
  `JointKind::Ball` (zero or omitted `:axis`, optional cone `:limits (0rad max)`,
  forbidding `:spring` and `:rest`, mapping to `CompiledJointKind::Ball`).
  Parts accept finite `:gravcomp <scalar>` (requiring `mechanics` physics), and
  movable non-free joints accept nonnegative dimensioned `:armature` (`[kg*m^2]`
  or `[kg]`) and `:frictionloss` (`[N*m]` or `[N]`).
- Optional Hertz reaction tolerance: `:force-tolerance <N>` on a `hertz-contact`
  interface (and on no other kind) sets `force_tolerance` (strictly positive
  force; undeclared leaves `fs-system`'s `1e-12 N` default and changes no other
  draft or receipt).
- Optional part expansion card: on a `rigid-body` or `spring-beam` part that
  declares `:material`, `:expansion-material "<card>"` together with exactly one
  of `:expansion-query-at (<k> <v> ...)` or `:expansion-query-temp <K>` appends
  a second `MaterialRef` with `layer: Some(1)` for finite linear thermal
  expansion lowering (`3gc12.13.2`). Missing `:material`, missing or duplicate
  expansion query keys, unknown cards, and unsupported part kinds refuse by
  name.
- A time plan admits either fixed `:dt <s>` or all five adaptive controls:
  `:dt-initial <s> :dt-min <s> :dt-max <s> :relative-tol <number> :order <integer>`.
  Fixed and adaptive controls cannot be combined. Adaptive bounds satisfy
  `0 < dt-min <= dt-initial <= dt-max <= horizon`, relative tolerance is in
  `(0, 1)`, and the declared order is in the kernel's supported `1..=32` range.
  `:horizon`, `:sample-rate`, and the optional `:scheme` retain their ordinary
  meanings in both policies. Missing controls, duplicates, wrong dimensions,
  and invalid bounds refuse by name through the same s-expression/JSON codec.
  The declared order and tolerance are execution inputs, not evidence that a
  component achieves that order or a bound on accumulated trajectory error.
- `LiteralAdmissionPolicy`, `UnsourcedLiteral`, `UnsourcedLiteralKind`,
  `admit_assembly_source_with_policy` (`3gc12.13.5`): audits dimensional
  literals in physical declarations that are neither card references/queries
  nor geometry dimensions carrying a `:source` citation (or geometry envelope).
  Default `Warn` tier records findings in `AdmittedAssembly::literal_warnings`;
  `Refuse` tier fails with `cli-assembly-unsourced-literal`.
- Precision and fidelity ladders (bead `frankensim-rc-1109-root-3gc12.15.5`):
  optional top-level `(precision f64|f32|mixed)` populates
  `AdmittedAssembly::precision` (default `BlockPrecision::F64`; duplicate or
  unknown spellings refuse by name). A part's `:fidelity` accepts
  `(reduced-order <basis_dim>)` (positive integer `basis_dim`) and
  `(ladder <rung1> <rung2> ...)` (at least one rung) alongside existing rung
  forms, and optional `:relative-tol <number>` sets `FidelitySpec::relative_tol`
  (positive finite scalar, refused otherwise). No-claim: parsing a precision or
  fidelity ladder declares the requested lever only; lowering, execution, and
  error-budget accounting belong to `fs-system`, `fs-runtime`, and `fs-cli`.
- `UNIT_DIMS`, `dims_to_unit`: shared SI display-unit table re-exported by
  `fs-cli` and `fs-runtime`. `J` is an accepted energy label alongside `N*m`;
  dimension-only display retains `N*m`, while a physical internal-energy probe
  selects `J` explicitly. Equal dimensions do not select the quantity kind.
- Uncertainty envelopes (`(envelope geometry|boundary-conditions|measurement|
  model-form ...)`): geometry envelopes accept `GEOM_AXES` (`lx`, `ly`, `lz` on
  `box`; `radius`, `height` on `cylinder`) with strict shape matching and
  `half-width < nominal`; boundary-condition envelopes accept constant/harmonic
  sources as well as `environment.ambient-pressure` (`[Pa]`, `< nominal`) and
  `environment.ambient-temp` (`[K]`, `< nominal`); measurement and model-form
  envelopes accept declared probes and built-in analysis probes
  (`modal.frequency_hz`, `modal.natural_rad_s`, `modal.damping_ratio`,
  `harmonic.transfer_magnitude`, `stationary.state.<name>`).

- `(envelope product-tolerance :property "thermal_conductivity")` selects a
  consumed property for a separate supplier-tolerance sweep. The codec
  canonicalizes the name and rejects empty or duplicate selections. The
  selected card supplies the width. Omitting this clause leaves the
  parameter budget unchanged.

## Invariants
- Pure Rust, zero filesystem, zero `fs-ledger`/SQLite dependencies; compiles natively and for `wasm32-unknown-unknown`.
- `fs-ir` re-exports `ast`, `json`, `sexpr`, `IrError`, and `IrErrorKind` verbatim from `fs-fsim`.
- `PackCatalog::from_raw_bytes` matches `fs-cli::cards::CardPackSetBuilder`: enforces `MAX_PACK_BYTES` (`4 MiB`) per pack before decoding, collapses byte-identical repeats before enforcing `MAX_PACKS` (`128`) distinct packs, and returns `cli-solve-card-pack-*` refusal codes.

## Error model
Syntax and shape failures return `IrError { span, kind, detail, hint }`; `.fsim` admission and card-pack failures return `CodecRefusal { code, what, fix }`. Depth caps (`sexpr::MAX_DEPTH = 256`) and `MAX_PACKS` (`128`) guard hostile input.

## Determinism class
Pure deterministic parsing, admission, and canonical formatting; identical input bytes and card packs produce identical ASTs, `DraftAssembly` structures, and canonical output bytes.

## Cancellation behavior
Synchronous parsing and admission bounded by input length, `sexpr::MAX_DEPTH` (`256`), and `MAX_PACKS` (`128`); no background tasks or `Cx` cancellation polling.

## Unsafe boundary
`#![forbid(unsafe_code)]`. Zero `unsafe` blocks.

## Feature flags
None.

## Conformance tests
- `fs-fsim` `tests::sexpr_and_json_round_trip_and_dims_to_unit_match` (`src/lib.rs`) and `codec::tests` (`.fsim` admission, pack dedup/cap, and round-trip unit tests).
- `fs-ir` unit tests exercising the re-exported `ast`, `sexpr`, `json`, and `IrError` API.
- `fs-cli` `assembly_run` lib and integration tests exercising the shared `fs_fsim::admit_assembly_source` path.

## No-claim boundaries
Syntax parsing, card-pack decoding, and structural admission do not mint scientific authority or run physics stepping; those belong to `fs-matdb` cards and `fs-system`.

## Joint cards and their two materials

An interface card's first surface must be the material of the part at `:a` and
its second that of the part at `:b`, by `fs_matdb::same_material` on the card's
name or on its name, form and temper (`Aluminum 6061/wrought/T6`). A mismatch
refuses with `cli-assembly-joint-material` and names both materials on each
side; every material of a part must match, and a part without a material never
does. `:accept-substitute "<reason>"` admits the mismatch and records
`AdmittedAssembly::joint_substitutes`, which `fs-cli` puts in the report and the
verdict. The clause refuses where the pair matches or the interface has no joint
card. Gear meshes, whose card belongs to two joints rather than an interface,
are not checked.

## Anchor escapement clauses (bead `frankensim-rc-1109-root-3gc12.13.2`)

A `mechanical-contact` interface accepts optional escapement geometry keys:
`:unlock-start <rad>`, `:unlock-end <rad>`, `:impulse-start <rad>`,
`:impulse-end <rad>`, `:pallet-lift-angle <rad>`, `:draw-angle <rad>`, and
dimensionless `:gear-ratio <number>`. Each angle admits dimensionless angle
quantities (`rad`/`deg`); all seven keys refuse by name on any non-contact
interface kind. Admission parses and round-trips these clauses only;
self-locking, interval ordering, card friction validity, and dynamics belong
to `fs-system`.
