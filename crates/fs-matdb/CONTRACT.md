# CONTRACT: fs-matdb

> Status: ACTIVE (bead 5hmy complete: all five PRs landed). Owns the
> immutable typed material-data schema, its fail-closed insertion
> boundary, the material/constitutive card layer with supersedes
> lineage, the ordered interface-system card, and the query path where
> every answer is `Evidence<PropertySample>` + `PropertyUsageReceipt`
> with replay-verified receipt completeness. Bead f85xj.5.6 adds the
> receipt-backed PCB laminate homogenization first rung. Recorded residuals for
> follow-up beads: query-time joint-uncertainty correlation refs,
> tensor/distribution payloads with frame-transform receipts (arrive
> together), wider explicit fusion policies, and the curated seed
> dataset beyond its first gas-association tranches (bead 1sxe).

The normalized-pack boundary now carries typed joint covariance/correlation
blocks and unit/basis normalization receipts, and (bead f85xj.7.3)
`NormalizedPack::query_joint` selects and binds them at query time: a joint
answer either carries the admitted covariance submatrix over the requested
properties or names, in its `JointUsageReceipt`, exactly why the correlation
is unknown — assuming independence silently is not an output the API can
produce.

## Compiling source folders

The optional `source-compiler` feature supplies the offline compiler for
`xtask matdb-pack` and `frankensim material`. The default library and pack
readers need no source files or database. The public catalog requires
redistribution permission. A personal folder may instead declare
`redistribution<TAB>private<TAB>terms` and name its chemistry, phase and
condition in a `material` row. Its revision-zero card retains those terms,
the citation and the hash of the original inputs. Named materials check
known property dimensions and reject repeated values at identical SI
conditions. See the [supplier example](../../examples/material-discovery/).

Checking does not publish a file. Publication compares two compilations,
verifies the staged bytes with the runtime decoder and refuses to replace a
path. The artifact attests to the inputs and their normalization. It cannot
establish the truth of a measurement or the right to share it.

## Analytical derivatives on original source surfaces

`PropertyValue::prepare_surface_response` prepares analytical cell gradients
for the original `Surface2D` coordinates, ordinates and declared triangles.
`PreparedSurfaceResponse::evaluate` obtains its value and evaluation decision
from the SAME canonical surface evaluator; it does not infer a grid, add cells,
fill source holes or replace an exact sample value. Gradients follow the source
axis order. Shared edges select the original first containing cell; an exact
sample uses its first incident source cell. An isolated sample has no tangent.
These are explicit one-sided derivatives at corners, not global smoothness or
a numerical enclosure. Unrepresentable tangent scales refuse during preparation.

`PreparedSurfaceResponse::gradient_for_axes` separately admits a classical
derivative on an explicitly chosen coordinate subspace. It uses the same exact
cell predicates and cached gradients, accepts equal-gradient internal edges,
and refuses a corner or a missing two-sided neighbourhood in any varying
coordinate. For a single varying coordinate, only cells traversed by that
coordinate slice contribute: a fixed-pressure support boundary does not erase
a supported thermal derivative. With both coordinates varying, exposed edges
and unsupported wedges remain boundaries. This query neither extends source
support nor changes the one-sided contract of `evaluate`; complete physical
applicability and source selection still belong to the consumer.

`PreparedSurfaceResponse::inward_axis_derivative` admits the derivative along
one held-context source slice, including its original inward endpoints. The
caller supplies which negative/positive directions its claim validity permits;
only actually supported directions contribute. Incident projected slopes must
agree within 128 eps relative rounding tolerance, matching the gas curve
derivative policy; the first contributing original cell supplies the result
without averaging. Genuine corners, point-only intersections, isolated samples
and holes refuse. This leaves `gradient_for_axes`' strict classical contract
unchanged and does not certify two-sided or interval support. No displaced
point queries or cells are introduced. Gas convection uses this seam at fixed
source pressure, including pressure edges and thermal validity endpoints.

`PreparedSurfaceResponse::sample_basis` returns at most three original sample
indices and ordinate weights at the canonical exact sample or containing cell.
It shares the value evaluator's robust barycentric weights, preserves source
ordering and topology, and leaves off-edge samples at zero weight. Source
coordinates and cells are fixed controls; this does not differentiate a mesh
or claim smoothness beyond the separately admitted active coordinates.

The preparation owns an immutable numeric snapshot and cached gradients. Source
selection, `LinearInside` policy, quantity checks, applicability and receipts
remain with the original consumer. No point query or identity hash occurs in
numeric evaluation; the canonical robust predicate/expansion fallback retains
its existing allocation behavior. This does not differentiate uncertainty or
certify independent-box coverage. Focused G0/G1/G3 fixtures check analytical
affine planes, original value parity, cell orientation, edge/sample selection
and unsupported source regions. Implicit material contact consumes both axis
derivatives through the original caloric chain rule and thermal residual.

## Simultaneous physical coordinates on an original source path

`ClaimSet::query_path_pinned_typed` follows one explicitly selected scalar claim
along an affine path between complete typed query points. `PropertyPathSlice`
retains those endpoints and every original curve knot or crossed surface edge,
parameterized from zero to one, with ordinary replayable point receipts. The
caller owns source selection. Axis-aligned paths reuse `query_line_typed`;
simultaneous coordinates use the same source cells and exact membership predicates.
An original shared vertex/edge must connect the intersected cells from start to
end. Rounded cut proximity never joins disconnected support or fills a hole.
Point-only and discrete response support cannot become continuous support.

Endpoint applicability covers the affine path within the selected claim's
rectangular validity domain, not its surrounding multidimensional response box.
Source bounds, quantity descriptors and pins remain authoritative. The existing
surface/line limits bound preparation; unrepresentable or collapsed crossings
refuse. This cold operation neither solves physics nor invents a mixture law,
uncertainty propagation or floating-point enclosure. G0/G3 regressions cover
two-coordinate cell crossings, direction/axis changes, vertex connectivity,
disconnected cells, exact curve knots and complete-context refusals. The original
enthalpy conductivity adapter consumes these paths through solidus/liquidus
intervals without introducing another thermal solver.

## Purpose and layer

"Real material properties" are NAMED CONDITIONS with uncertainty, not
labels. fs-matdb is the L1 data layer every physics claim inherits its
weakest load-bearing material datum through: typed (dims-checked at
insertion), immutable (append-only; conflicting claims coexist),
provenance-complete (source + license + content hashes are load-bearing
fields). Layer: L1. Runtime deps: fs-qty, fs-evidence, fs-blake3, fs-ivl.
This crate owns no executable closures and no per-run state (L3
adapters do); it never imports L2 transforms, L3 state types, or L6
persistence.

## Public types and semantics

### Dimensioned equipment performance maps

`performance::CurveCard::quantity_grid` carries absolute equipment outputs,
including capacity in watts, electrical power and volumetric flow, through the
existing rectilinear-map evaluator. Its input node vectors keep their declared
source-coordinate convention; each `CurveAxis` maps them to coherent SI.
Output samples are authored in coherent SI and carry one explicit `Dims` value.
They are not silently reinterpreted as dimensionless correction factors.

The existing `grid` constructor and all version-1 performance model cards retain
their original bytes and behavior. A dimensioned grid uses version 2 of the
existing `equipment-performance-curve` law, with the output dimensions on every
`coefficient.N` parameter. The loader requires consistent dimensions and admits
version 2 only for grids. The existing `NormalizedModelPack` transports these
ordinary law parameters without a container-schema change; a version-1-only
law evaluator refuses version 2 rather than guessing its units.

`output_dims()` reports the evaluated result's dimensions. With `AsAuthored`,
values are absolute SI outputs and derivatives have output/axis dimensions.
With explicit `AtRating`, the result is a dimensionless ratio and the model
still retains the original dimensioned samples. Exact source knots, last-axis-
fastest ordering, finite-domain admission and extrapolation refusal reuse the
same prepared grid. This adds no equipment balance or separate interpolator.
Physical multi-affine fixtures and a normalized-pack round trip test watts,
flow, analytical SI derivatives, mixed-unit refusal and rating normalization.
The ASHRAE 205 adapters below cover fan and chiller cooling tables. Other layouts
and the external EnergyPlus oracle remain open (bead `frankensim-ydxss`).

`CurveCard::eval_in_domain_into` uses the same scored polynomial and grid
evaluator with one caller-owned derivative slot per SI axis. The admitted
32-axis limit bounds stack storage for intervals and partials. Refusals
leave the output unchanged, including when a derivative overflows after
interpolation. This path uses static diagnostics to avoid allocating axis
names. `eval` retains named diagnostics for exploratory use. G0 tests cover
normalized values, SI gradients, signed knots and refusal atomicity.

### ASHRAE 205 fan query

`performance::fan::FanMap` admits the SI columns of an RS0003 v2.0.0
performance map. Standard flow (m³/s) or an exact speed number selects
the first coordinate. Static pressure (Pa) varies fastest. Continuous
maps interpolate both coordinates. Discrete maps select a published speed
and interpolate only along pressure. All samples must be NORMAL. The
adapter refuses extrapolation, standby mixtures and unmatched controls.
The private dimensioned cards retain the source values. Their first
knot is an internal anchor for unnormalized evaluation, with no rating
claim. G0/G1 tests cover control selection, pressure ordering, units,
bilinear interpolation, gaps in speed numbers and refusals.

The CLI reads the numerical subset of an RS0003 JSON document. For example,
`frankensim --json fan-map fan.json --pressure-pa 100 --speed-number 2 --license Apache-2.0`
queries a discrete map. Use `--flow-m3-s` for continuous operation and
declare the actual source license. The output gives a table estimate of
standard flow, impeller rev/s and mechanical shaft power in watts. This
query does not validate the entire representation, evaluate the stability
curve, size a motor or predict the installed duct operating point.

### ASHRAE 205 chiller cooling query

`performance::chiller::ChillerMap` reads unscaled, all-NORMAL RS0001 v2.0.0
cooling tables. Axes run from slowest to fastest in this order — evaporator
flow (m³/s), leaving temperature (K), condenser flow (m³/s), entering
temperature (K), then compressor sequence. Only continuous control interpolates
between sequence numbers. G0/G1 tests check stage selection, interpolation
and domain refusal. `chiller-map` returns input power, net evaporator and
condenser capacities, oil cooler heat and auxiliary heat in watts as tabulated.
It applies no balance correction, extrapolation, standby or cycling model.

### Material claims

- A `frankensim.matdb-manifest.v10` material or interface can describe
  delivered pieces separately from the source's `uncertainty`. The following
  illustrative tab-separated rows belong to the same density claim `rho`.

  ```tsv
  variation	rho	tolerance	50	kg/m3	-	-
  variation	rho	minimum	1100	kg/m3	-	-
  variation	rho	maximum	1200	kg/m3	-	-
  variation	rho	standard-deviation	12	kg/m3	50	several-batches
  ```

  Each kind is optional and may occur once. Tolerance means an absolute
  half-width about the published value. Each limit applies to every piece.
  The standard deviation requires at least two specimens and `one-batch` or
  `several-batches`. Widths must be finite and nonnegative. All four quantities
  have the value's dimensions. A standard deviation alone supplies no bound.
  `ClaimSet::product_variation` and `PropertySample::product_variation` return
  the selected statement in SI. An absent field is unknown, including on
  older cards. Only claims with delivery data gain a new identity. Only a
  pack containing such a claim uses schema 9. Earlier source versions retain
  their original encoding. A v10 moisture axis must distinguish
  `moisture_content_by_dry_mass` from `moisture_content_by_volume`.

- `PropertyKey` — (name, `fs_qty::Dims`) pair. The dims are registered
  on first insertion; reusing a name with different dims is a refusal,
  so one vocabulary name can never quietly alias two physical
  quantities.
- `Provenance` — source citation + license + optional artifact
  `ContentHash`. Empty source or empty license REFUSES: a bare value is
  not a datum, and unlicensed data cannot enter the store.
- `ObservationDataset` — specimen/process record, method/instrument,
  observation artifact hash, covariance/censoring caveats, provenance.
  Content-addressed (`org.frankensim.fs-matdb.observation-dataset.v1`).
  Observations are what claims point at: a citation-only claim (no
  observations) is admitted but can never be Validated-class downstream —
  specimen/process match requires observations.
- `PropertyValue` — `Scalar { value, dims }`, `Curve { abscissa,
  abscissa_dims, knots, dims }` (strictly increasing finite abscissae,
  ≥ 2 knots), or `Surface2D { axes, axis_dims, samples, triangles, dims }`.
  `axes()` exposes every source coordinate without assuming a scalar or curve.
  Tensor component keys reuse these same response payloads and evaluator.
- `UncertaintyModel` — `Unstated` (admitted AND marked; PR-4 never lets
  it launder into a certified band), absolute `HalfWidth`, or
  `RelativeHalfWidth`, each with confidence strictly in (0, 1), or `Range`, an
  absolute or relative half-width whose source gives no confidence level. A
  range answers with a numerical band and no statistical certificate, cannot
  anchor a joint band, and never stands for a standard deviation. In a source
  row it is written `absolute` or `relative` with `not-given`, `-` in the two
  confidence fields. `half_width_at(value)` and `confidence()` read every form.
- `InterpolationPolicy` — `LinearInside`, `ConstantWithinValidity`, or
  `TabulatedOnly`. Extrapolation is never implicit.
- `PropertyClaim` — key + value + `fs_evidence::ValidityDomain` (THE
  single validity type; a second competing type is forbidden) +
  uncertainty + interpolation + observation refs + provenance.
  Content-addressed (`org.frankensim.fs-matdb.property-claim.v1`) over
  every semantic field with exact float bits.
- `NormalizedPack` — the bounded, versioned L1 artifact emitted by an
  offline compiler after raw-source and licensing policy. It carries a
  canonicalized `ClaimSet`, exact raw-envelope hash, compiler identity,
  retained redistribution decision, typed `JointStatistics`, and sorted
  `NormalizationReceipt`s. `to_bytes`/`from_bytes` own the `FSMATPK\0` v1
  binary wire format; decoding reconstructs every ordinary fs-matdb object,
  reproduces its semantic id, and then byte-reproduces the full stream.
  `from_bytes_verified` additionally requires the externally pinned whole-pack
  identity before any top-level metadata/statistics mutation can be accepted.
- `NormalizedInterfacePack` — the `FSINTPK\\0` v1 wrapper for one ordered
  `InterfaceSystemCard`. It reuses a complete `NormalizedPack` as the sole
  claim/observation/statistics/normalization payload, then binds both material
  states, both texture frames, medium, optional third body, environment, and
  named history. Decode re-admits the nested claim pack and verifies both its
  hash and the reconstructed interface-card hash before accepting canonical
  bytes. Offline `interface-tsv-v1` compilation reuses the ordinary material
  claim grammar but additionally requires exactly one `surface_a`, `surface_b`,
  and `context` record. V1 carries no constitutive model cards; model-law
  transport requires a separately versioned binding and cannot be smuggled
  through this wrapper.
- `NormalizedMaterialCardPack` — the `FSMCDPK\0` wrapper for one
  revision-0 `MaterialCard`. FSMATPK itself carries no material identity
  (its `pack_id` is a free-text name, not a `MaterialStateId`), so this
  wrapper binds a caller-declared named state (chemistry/phase/process at
  revision 0; blanks and nonzero revisions refuse) around a complete
  `NormalizedPack` claim payload. Decode re-admits the nested claim pack and
  verifies both its hash and the reconstructed material-card hash before
  accepting canonical bytes, so a runtime consumer reconstructs exactly the
  card a project binding references by content hash. Claim selection is
  deliberately NOT performed at compile time: the card transports its
  complete claim set and requirement-driven selection happens at binding
  time, where it leaves a replayable usage receipt. `new` retains the frozen
  model-free v1 bytes and identity. `new_with_models` explicitly associates
  every card in one admitted `NormalizedModelPack` with the declared state.
  V2 appends the nested model-pack hash and length-prefixed canonical bytes;
  identity uses `normalized-material-card-pack.v2`. Decode verifies that nested
  artifact before reconstructing the material's exact model membership and card
  hash. `model_pack()` exposes the complete source/normalization artifact and
  `schema_version()` identifies the lowest capable schema. No names infer
  membership; changing model parameters changes the material identity, while
  changing only nested compiler/normalization metadata changes the outer pack
  identity. Relabeling versions or stripping models cannot preserve a card that
  declared those members. The existing aggregate 256 MiB bound covers both
  nested artifacts. No executable closures enter L1.
- `NormalizedModelPack` — a separate bounded `FSMODPK` v1 transport for
  immutable `ConstitutiveModelCard`s. Model cards are not laundered into
  scalar property claims: the pack retains each law/version, dimensioned
  parameter block, state convention, validity domain, source hashes, and
  provenance, plus one `ModelNormalizationReceipt` for every parameter and
  both endpoints of every validity interval. Cards encode in full-content-hash
  order; source hashes and receipt targets are strictly ordered and
  deduplicated. `from_bytes_verified` pins the whole model-pack identity before
  decoding, while each serialized card identity must independently reproduce.
  A downstream law adapter (for example the NASA-9 adapter in
  `fs-thermochem`) must still validate the exact law-specific schema.
- `NormalizedSpeciesPack` — a separate bounded `FSSPCPK` v1 transport for one
  source-declared thermochemical association. Its pack id is exactly the
  `fs_qty::chemistry::SpeciesId`; v1 retains a positive coherent-SI molar mass,
  the exact `gas`/`ideal-gas` standard-state convention, positive reference
  pressure, an opaque elemental-reference convention id, source hashes, and
  provenance. Exactly one `SpeciesNormalizationReceipt` for molar mass and one
  for reference pressure retain the source literal hash and linear SI transform.
  Canonical decode re-runs every runtime structural admission gate and
  byte-reproduces the stream; `from_bytes_verified` first pins the whole-pack
  identity.
- `JointStatistics` — a named, explicitly ordered component block for one
  observed dataset. `StatisticMember` addresses a scalar claim or one curve
  knot's abscissa/ordinate, so multiple knots never collapse into one random
  variable and one observation may carry multiple disjoint named blocks.
  Covariance and optional correlation use packed lower-triangle order.
  Matrices must be finite and positive semidefinite; covariance has a
  nonnegative diagonal, correlation is bounded to `[-1,1]` with an exact unit
  diagonal and must bit-reproduce covariance-derived correlation, every
  member's claim must cite the owning observation, and blocks for one
  observation must be member-disjoint.
- `NormalizationReceipt` — a structured `NormalizationTarget` (claim
  component, uncertainty, validity endpoint, or joint-covariance entry), hash
  of the exact source literal, six-base dimensions, and affine
  `si = source * scale + offset` basis transform. Claim/covariance targets are
  resolved and dimension-checked against retained data. Optional source/target
  frame names are retained as a pair; scalar/curve packs make no
  tensor-rotation claim. Uncertainty and covariance transforms must have exact
  positive-zero offsets because widths, fractions, and covariances cannot be
  translated. Uncertainty magnitudes and variance diagonals additionally
  require positive scales. Lower/upper receipts for one validity axis must
  agree on six-base dimensions even though the shared validity type does not
  yet carry those dimensions itself.
- `ClaimSet` — the PR-1 append-only container. `register_observation`
  and `insert_claim` are the ONLY mutations; both are fail-closed and
  idempotent by content identity. `claims_for(name)` returns EVERY
  claim for a property in insertion order, whichever accepted spelling the
  caller or the claim uses. `canonical_property_name` decides that: a hyphen
  equals an underscore, and other synonyms must be listed in
  `data/matdb/PROPERTY_NAMES.tsv`, only when both names mean one quantity.
  `apparent-thermal-conductivity`, `bulk-density` and `latent-heat` therefore
  never answer for `thermal_conductivity`, `density` or `latent-heat-fusion`.
  Every query uses this lookup, so solvers name a property once. Claims,
  hashes and receipts keep the published spelling, and dimensions and kinds
  are still checked. Two spellings on one card are two claims on one property:
  a single-claim query refuses them as ambiguous. Conflicting observations stay
  separate `PropertyClaim`s, and fusion is an explicit query-time
  policy (PR-4), never a map overwrite that invents a canonical value.
  Selection is either a named `SelectionPolicy` (`query`) or an exact
  caller-supplied claim pin (`query_pinned`, receipt tag
  `PINNED_CLAIM_POLICY_TAG = "pinned-claim"`, bead f85xj.6.4) — the
  explicit resolution for coexisting conflicting claims. A pin never
  bypasses validity (out-of-domain pins refuse), and a pinned receipt
  carries its pin as the `selected` field: replay proves the pin
  resolves and evaluates identically, while WHO pinned it must be
  cross-checked against the external record (e.g. the project file),
  exactly like the query point.
- `same_material(a, b)` — whether two material names state one material: equal
  text, or one grade in `data/matdb/GRADES.tsv`, where each row quotes the
  source words that support it. A name is a `MaterialStateId::chemistry`, or
  `chemistry/phase/process` for a card that keeps its temper there. An
  unlisted name matches only itself. It compares designations, not heat lots.
- `ClaimSet::{query_envelope, query_envelope_typed}` own conservative-box
  support for discovery and project binding. `ClaimSelection` retains either
  the existing policy or an exact pin. `EnvelopeAnswer` keeps both corner
  answers unchanged; `PropertySupportError` names malformed corners, original
  evaluator refusals, exact-sample holes, and source changes with witness
  coordinates. Corners have identical axes/quantity descriptors and ordered
  finite coordinates. Every competing validity-box intersection is queried by
  the original selection path; a pin bypasses competing selection, never the
  selected claim's support. This proves declared scalar/linear-curve and
  source-triangulated surface coverage,
  not numerical finiteness at every future solver state, physical trajectory,
  multiaxis measured support beyond the admitted model, or experimental truth.
  G0 tests in `tests/query.rs` cover malformed corners, degenerate boxes and
  typed pin/ordinary-query receipt parity; store and project tests exercise the
  same owner through their actual consumers.
- `MatDbError` — total, typed refusals: `DimsMismatch`,
  `MissingLicense`, `MissingSource`, `NonFinite` (with exact bits),
  `UnusableValidity`, `InvalidUncertainty`, `MalformedCurve`,
  `UnknownObservation`, `EmptyParameterBlock`, `NonFiniteParameter`,
  `RevisionNotZero`, `SupersedesMismatch`; and on the pinned query
  path, `PinnedClaimUnknown` and `PinnedClaimOutOfDomain`.
- `LawId` / `ConstitutiveModelCard` (PR-2) — a law's stable (id,
  version) identity, its canonical dimensioned parameter block
  (nonempty, finite; BTreeMap = one canonical hash order),
  `StateSchemaVersion`, `InitialStatePolicy` (`ZeroInternalState` or
  `RequiresDeclaredState` — the card never implies a state it does not
  declare), the shared `ValidityDomain`, calibration source hashes, and
  load-bearing provenance. Content-addressed
  (`org.frankensim.fs-matdb.constitutive-model-card.v1`). DATA ONLY:
  the executable law-node protocol is L3 fs-material (bead kagp).
  `canonical_parameters_hash` separately addresses only the sorted parameter
  names, exact value bits, and six-base dimensions under
  `org.frankensim.fs-matdb.canonical-parameter-block.v1`; it is never a model
  identity by itself and must travel with law/version/state-schema and
  implementation-contract identities. Its preimage is the identity version as
  little-endian `u32`, the parameter count as little-endian `u64`, then each
  BTreeMap-ordered name, exact little-endian `f64` bits, and six signed
  dimension bytes, with every part framed by a little-endian `u64` byte count.
  Minting first runs the ordinary card
  admission gates, so empty or non-finite parameter blocks cannot acquire an
  authoritative canonical hash.
- `MaterialStateId` / `MaterialCard` (PR-2) — a NAMED MATERIAL STATE
  (chemistry + phase + temper/process + revision) carrying its claim
  set, its model cards, the by-key and by-law indexes, and explicit
  lineage. Constructors are `assemble` (revision 0 only —
  `RevisionNotZero` otherwise) and `supersede` (revision exactly +1,
  `supersedes` bound to the predecessor's content hash; the
  predecessor is untouched and stays retrievable). No mutable access
  exists after construction. The card hash
  (`org.frankensim.fs-matdb.material-card.v1`) binds the id, schema
  version, lineage link, every claim/observation content id, and every
  model-card hash — so it binds the full transitive content.
- `MaterialCard::with_authored_scalar_overrides` derives a research successor
  from 1..=256 distinct, existing, complete context-free keys and SI values.
  The caller supplies the new constant-value validity domain and authored
  provenance; the source text is explicitly marked as an authored override.
  Replaced claims do not retain source uncertainty or observation links, and
  no calibrated model cards are copied. Unchanged claims and their linked
  observations retain exact identities. The predecessor stays immutable and
  the existing successor hash binds all changes and lineage, independently of
  input order. No schema or query-policy change is needed. Existing consumers
  still check property domains and constitutive admissibility. Hardness and
  tensor-coordinate replacement is outside this scalar API; a fabricated scalar
  cannot inherit their experimental context. This is a synchronous card copy,
  not measured validation, thermal evolution, a new catalog revision endorsed
  by the original source, or a certification of the unchanged claims under the
  counterfactual material. `tests/cards.rs` checks evidence separation and
  transactional refusals; the existing fs-couple acoustic-assembly seam checks
  derived mass/stiffness and changed emitted pressure.
- `PcbConductivityDatum` / `CopperCoverage` / `PcbLayer` / `PcbStackup`
  (f85xj.5.6) — an immutable PCB laminate declaration. Every copper and
  matrix conductivity is selected from a `MaterialCard` and retains the exact
  `PropertyUsageReceipt`; every copper-area fraction is a named
  provenance-bearing `[lower, nominal, upper]` bound rather than an unlabelled
  scalar. The stackup additionally carries a right-handed orthonormal principal
  frame and a declared maximum unresolved-feature / board-thickness ratio.
- `PcbHomogenizedConductivity` (schema v1, identity domain
  `org.frankensim.fs-matdb.pcb-homogenization.v1`) — the deterministic
  laminate first rung. Each physical layer first uses the parallel copper /
  matrix mixture; layer conductivities then combine by thickness-weighted
  parallel conduction in-plane and a thickness-weighted series rule
  through-plane. The output retains the nominal tensor, nominal Reuss/Voigt
  structural bracket, propagated principal bounds, one coupled x/y/z response
  record per coverage source, every material use and receipt, scale-separation
  evidence, and the explicit `NotModeled` via-correction status. The shared
  coverage response is a dependency record, not a fabricated covariance or
  probability law.
- `SurfaceSpec` / `SystemContext` / `InterfaceSystemCard` (PR-3) — an
  ORDERED interface system: surface A (material state + opaque
  texture-frame id; blank refuses), surface B, and the system context
  (medium, optional third body, environment, NAMED history state —
  each blank member refuses). Friction, wetting, contact conductance,
  wear, and adhesion are claimed against the SYSTEM, never against an
  unordered bulk pair: `(a, b)` and `(b, a)` hash differently, history
  is identity-bearing, and wetting is a solid–liquid–gas system (the
  liquid is the medium, the gas is the environment). Content-addressed
  (`org.frankensim.fs-matdb.interface-system-card.v1`) over both
  ordered surfaces, the full context, and the transitive
  claim/observation/model identities.

### Simultaneous state dependence and sampled support

`Surface2D` evaluates a scalar property against two simultaneous state
coordinates: for example viscosity(T, shear rate), conductivity(T, pressure),
or an elastic coefficient(T, moisture). It uses the canonical `ClaimSet`
evaluator, with actual state coordinates supplied by the physics consumer.
Both axes require finite explicit validity bounds enclosing every source
sample. Typed quantity descriptors remain in `ValidityDomain` and `QueryPoint`.

`LinearInside` performs barycentric interpolation only inside source-declared
triangles. A validity rectangle or convex hull does not invent interpolation
coverage; holes, disconnected patches, and isolated exact samples are retained.
`TabulatedOnly` requires a bit-exact coordinate pair. A surface with
`ConstantWithinValidity` refuses evaluation. Either triangle winding is
accepted. Admission rejects degenerate or repeated cells, edge crossings,
overlap, and partial junctions. Every source sample lying inside or on a cell
must be one of its declared vertices, preventing a discontinuous exact-sample
override of the cell's affine law.

Membership and topology use `fs_ivl::orient2d`. Source and query coordinates
must be zero or have magnitude in `[2^-200, 2^200]`, within that owner's
finite, no-underflow predicate domain. One response admits at most 4096
samples and 1024 triangles; admission checks are explicitly bounded.
If exact orientation gives a nonzero barycentric area but ordinary arithmetic
rounds it to zero, the original `fs_ivl` expansion arithmetic evaluates that
same determinant before rounding its weight. This bounded fallback preserves
source/query coordinates, exact membership and the final representability
refusal; it introduces no edge snapping or tolerance enlargement.
When every vertex with a nonzero barycentric weight has a bit-identical
ordinate, interpolation preserves that source value exactly, including its
zero sign. This covers constant cells and constant edges without flattening
nonconstant interiors. Equal ordinates on a coordinate-aligned edge also
prove that an affine cell depends only on the other coordinate: canonical
low/high interpolation preserves that independence across adjacent cells.
When this reduction overflows, or no such exact reduction exists, the
original weighted-sum interpolation remains in use.

Pack schema v8 preserves source order, both coordinate dimensions, ordinates,
cells, and source-component covariance/normalization targets. Existing v1–v7
packs retain their bytes. Surface usage receipts use identity/wire v4 and
evaluator v4; scalar and curve receipts retain v2/v3 and evaluator v2.
The receipt identifies the exact sample or source cell used.

Affine interpolation is the source's declared model, not an additional
measurement, numerical enclosure, or inferred covariance. Stated uncertainty
is retained. Sample covariance is transported, but propagation to an
interpolated query is not claimed. Derivatives and integral uncertainty remain
unsupported. Surface envelope requests require coverage of the entire declared
coordinate rectangle. For positive-area rectangles, an actual source triangle
must contain a representable strictly interior witness, and no exposed source
edge may enter the rectangle's open interior. Exact orientation and interval
comparisons distinguish boundary-only contact from intrusion. The admitted
conforming, nonoverlapping cell complex is closed; exclusion of its boundary
from the connected rectangle interior proves whole-rectangle coverage from
that witness. This catches holes wholly inside the rectangle and does not let
isolated exact samples stand in for area support. Unrepresentable witnesses
refuse conservatively. Degenerate rectangles reuse the existing point/line
owners, and nonzero `TabulatedOnly` spans still refuse. The ordinary selection,
validity, coordinate, receipt and source-size gates remain authoritative.
G0/G1/G3 tests in `tests/surface.rs` exercise a manufactured simultaneous
temperature/shear law, whole-box coverage, interior holes, boundary touching,
explicit support, and portable replay.

`ClaimSet::query_line_typed` supplies a distinct fixed-context path boundary:
only one ordered coordinate varies, with all other coordinates and quantity
descriptors retained exactly. It returns at most 4096 sorted canonical point
answers at endpoints and every crossed source-cell edge. Declared cells must
connect along that same line through shared source vertices or edges; rounded
cut proximity never joins disconnected patches. Unresolved or collapsed cuts,
nonzero exact-only spans, source changes, and holes refuse. Scalar/curve paths
reuse existing support and selection semantics. Zero spans still require the
ordinary point query. Physical consumers own integration and its error model;
this path does not certify a two-dimensional box, extrapolate, or propagate
statistical uncertainty. Existing surface tests cover slope changes, shared
vertices, a one-ULP-wide source gap, and explicit pins against competing claims.

## Invariants

MR09 property-value quantity support uses `fs_qty::QuantitySpec` directly.
`PropertyKey::with_quantity` and `ClaimSet::{query_typed,query_pinned_typed}`
require exact kinds/forms as well as dimensions. Same-name registrations with
different descriptors refuse transactionally. Nominal scalars and curve
ordinates pass the shared `SemanticQty` scalar-domain and form checks.
`PropertySample::quantity` retains the admitted descriptor. Name-only query
methods refuse typed claims, so an existing dimension-only caller cannot
silently consume a new semantic property. The portable usage receipt retains
its v2 layout: its selected claim id binds the exact property descriptor, and
`verify_receipt` replays against that claim set. The receipt alone does not
prove who requested the type, nor does it carry a standalone claim body.
`NormalizedPack::query_joint_typed` applies the same exact-schema check to
every member before returning a joint answer. It preserves covariance in
request order, including mixed dimensional/semantic packs. Joint receipts
retain their existing v1 layout: replay recovers schemas from the exact pinned
pack and checks the selected claim ids and individual receipt hashes. The
name-only joint query continues to refuse semantic properties.

Typed claims use the `property-claim.v2` identity domain. Dimension-only claim
ids and the frozen normalized-pack v1 byte grammar remain unchanged. A pack
containing typed properties and no typed axes uses normalized-pack v2, including one complete
12-byte quantity descriptor after each claim's key dimensions. Both decoders
re-admit and reproduce exact canonical bytes; editing a version byte is not a
migration. The v2 pack identity uses `normalized-pack.v2`. Material/interface
card wrappers retain and bind the nested pack version and transitive claim
identities through their existing layouts.

`ValidityDomain::with_quantity` and `QueryPoint::with_quantity` retain exact
axis descriptors in the existing shared carriers. Membership checks both
bounds and conventions; untyped is not a wildcard. Numeric-only membership
refuses typed domains. Intersections preserve compatible descriptors and
become empty for a shared axis with incompatible declarations. Invalid typed
scalar endpoints refuse admission. Curve abscissa dimensions must agree with
the typed domain. These remain explicitly declared boxes, not inferred joint
support from independent observations. Tensor transformation context and exact
sparse sample support are described below; continuous multiaxis response models
remain MR10 work.
Typed axes use claim/normalized-pack v3, property-use receipt v3 (distinct
`FSMATU3` wire header), and joint receipt v2. Every axis descriptor is bound
into identity and replay; v1/v2 normalized packs and v2 property receipts
retain their old bytes and schema refusals. Material/interface wrappers carry
the nested v3 pack. Frozen constitutive-model packs explicitly refuse typed
axes; structural model hashes still distinguish such declarations.
No existing seed silently gains kinds, no source
spelling is reinterpreted, and a quantity tag adds no empirical validation or
authority to a source claim.

Hardness queries require a `PropertyKey::with_hardness_test` selector in addition
to the explicit scale or pressure-valued `IndentationHardness` kind. The latter
uses pascals without equating hardness to fluid pressure, bulk stress, or an
empirical scale reading. The test protocol declares the relevant contact-area
convention; no conversion or constitutive calibration is inferred.
`HardnessTestContext` retains the source-declared
indenter geometry/material specification, ordered force/dwell holds, procedure
and revision, and an existing `ObservationId`. That observation binds specimen,
process, method, raw artifact, caveats and licensed provenance; insertion
requires it to be linked by the claim and to have nonblank specimen and method.
Forces are finite positive SI newtons, dwell times are finite nonnegative SI
seconds, and at most 64 ordered holds are admitted. No load or dwell is inferred
from a scale name. Ramps and compliance remain in the named protocol; this
carrier does not model instrument dynamics or certify standards compliance.

Claims with the same scale but different tests coexist. Ordinary, preferred,
pinned, material, interface and joint typed queries require the exact context;
a pin cannot bypass it. Incomplete legacy typed hardness data retains its old storage
identity, but a scale-only query refuses with `MissingHardnessContext`. An exact
context absent from the store returns `HardnessContextMismatch`. Existing
property/joint receipts bind the context transitively through selected claim
identities; replay recovers the complete selected key. Verifiers must still
compare caller intent with that key or pin, as with quantity schemas.

Context-bearing claims and normalized packs use v4 identity domains. Pack v4
adds a bounded optional context after each property's quantity descriptor and
retains v3 typed-axis fields. Older pack versions retain their canonical bytes;
changing a version tag is not migration. G0/G3 cases cover invalid dimensions,
nonfinite/missing conditions, transactional observation linkage, distinct
indenter/load/dwell/protocol/specimen selection, material/interface round trips,
joint replay and tamper/downgrade refusal. Fixtures are synthetic and establish
software behavior, not experimentally validated hardness or scale conversion.

Manifest v4 extends v3 for material/interface imports with tab-separated
`hardness-test <claim> <observation> <indenter> <protocol>` followed by ordered
`hardness-hold <claim> <force> <unit> <dwell> <unit>` rows. Claims and observations
use source-local IDs. Each test must be used and have one to 64 holds; duplicate
tests, unknown observations, missing holds and dimensional mismatches refuse.
The existing source adapter normalizes force/time to SI; source-envelope v4
binds every declaration and source-spelled unit. Equivalent N/kN and s/ms inputs
can select the same physical claim while retaining distinct source envelopes.
V1/v2/v3 manifests do not acquire these declarations implicitly.

Manifest v5 permits `frankensim.matdb-source.v2` material/interface sources.
Its tab-separated sparse-row grammar is
`sample <claim> <observations> <property> <value> <unit> <axis> <coordinate> <unit> ...`,
with two to 64 distinct axes, each explicitly declared by a manifest `axis`
record. Observation references and the separate required `uncertainty` record
use the existing source grammar. All samples of a property must name the same
complete axis set; ordinary scalar/curve claims for that property and additional
validity declarations are refused in this import.

Each sample lowers to one existing `TabulatedOnly` scalar claim with typed
point validity on every coordinate. Two rows at `(300 K, 2 Hz)` and
`(400 K, 4 Hz)` therefore support only those two tuples: neither crossed corner,
their midpoint, nor a point beyond their ranges is supported. The query engine
selects the corresponding claim and its observation/uncertainty, and existing
material/interface state resolution and usage replay retain that selection.
Source-unit conversion and normalization receipts use the same path as typed
validity endpoints. Compiler identities and source-envelope hashing advance
to v5; the lowered claims use the existing portable schema appropriate to their
fields (v3 for typed axes, v4 when hardness context is present). Existing source
v1 and manifests v1 through v4 do not accept `sample` rows.

Evaluator version 2 requires every declared bound of a `TabulatedOnly` scalar
to be a point. Interval support requires `ConstantWithinValidity`; an
unconstrained scalar remains supported. Unsupported intervals return
`UnsupportedEvaluation` for ordinary and pinned queries. Old receipts remain
decodable, but evaluator-v1 replay refuses pending a fresh query. G0 covers
endpoints/interiors, point tuples, explicit plateaus, and stale receipts.

This is finite sampled support, with no inferred interpolation, extrapolation,
covariance, or uncertainty between samples. Existing `NoClaimInDomain`,
`UnknownProperty`, and joint correlation-unknown outcomes remain distinct.
G0/G3 compiler tests exercise sparse holes, exact material/interface solver
queries and replay, malformed tuples, semantic mismatches, and equivalent
Celsius/kelvin and Hz/kHz input. Their fixtures are synthetic software proof;
continuous nonrectangular domains remain unimplemented. The following elastic
coefficient path carries full nominal matrices through these existing claims.

`ElasticTensorComponent` attaches a fixed, bounded descriptor to a
`PropertyKey`: source-frame identity, explicit tensor/engineering/Mandel shear
notation, one of two documented component orders, `MajorMinor` elastic symmetry,
source-tensor identity, and zero-based row/column in `0..6`. The two identities
must be nonzero. Coefficients use pressure dimensions with no competing scalar
quantity kind; negative off-diagonal values remain admissible. The source-tensor
identity groups declarations, not measurements or a certified covariance block.
Individual coefficients retain ordinary scalar/curve support, uncertainty,
observation links and provenance. Declared symmetry and complete-law stability
must still be checked by the numerical consumer.

Context-free and mismatched-context queries refuse, including pinned queries.
Exact typed queries and replay bind the descriptor through selected claim v5
identities. Normalized-pack v5 (`normalized-pack.v5`) carries one optional
69-byte descriptor after each hardness-context field. Unknown convention tags,
bad indices/identities, malformed lengths and altered claim identities refuse.
Existing v1–v4 claim/pack encodings remain unchanged, and material/interface
wrappers preserve the complete nested pack. No frame rotation occurs in L1.

Manifest v6 adds a tab-separated source declaration:
`elastic-component <claim> <tensor|engineering|mandel>
<xx-yy-zz-xy-yz-zx|xx-yy-zz-yz-zx-xy> <major-minor> <frame-hash>
<source-tensor-hash> <row> <column>`. Hashes are complete 64-digit hex identities;
indices are zero based. Duplicate, unused or malformed declarations refuse.
Ordinary source value/uncertainty unit normalization is retained. Compiler and
source-envelope identities use v6; the normalized artifact chooses its lowest
capable schema (v5 for elastic context). Older manifests never accept the new
record. Partial coefficient tables may be retained as data, but the solver-facing
resolver requires all 36 explicit entries plus density at one supported point.

G0/G3 tests exercise source import in Pa/kPa, material/interface transport, all
selection policies, exact-context replay, context tampering, missing components
and unsupported points. The `fs-solid` test then uses the portable material card
in an actual P1 tet assembly and checks forces/energy against direct contraction.
These are synthetic software checks. Full uncertain-stiffness/frame covariance
propagation and arbitrary coupled tensor laws remain absent; no observed
material or calibrated frame is invented. Existing joint strain statistics can
now feed fs-material's joint strain state and fs-solid's conditional covariance
transform for fixed orientation and stiffness. L1 still performs no rotation
and grants no new covariance authority.

`StrainTensorBasis` / `StrainTensorNotation` declare symmetric second-order
strain coordinates for numerical consumers. Physical tensor shear,
engineering strain shear (`2 epsilon_ij`) and Mandel shear are distinct from
elastic-matrix conventions; component ordering reuses the existing six-position
order. `fs-material::tensor` re-exports these descriptors, and `fs-solid` uses
them for the second-order thermal-strain transform feeding its tet operator.
`StressTensorBasis` / `StressTensorNotation` separately declare small-strain
Cauchy stress coordinates for computed observations. Tensor and engineering
stress shear are physical `sigma_ij`; Mandel uses `sqrt(2) sigma_ij`. These
descriptors are re-exported through fs-material and consumed by fs-solid's
actual thermal stress recovery and frame transform.

`StressTensorComponent` binds a pressure-valued PropertyKey to one of six
symmetric Cauchy stress positions, notation/order, nonzero frame and source
tensor identity. Its 67-byte descriptor is distinct from strain and stiffness
through the enclosing field and claim domain. Stress and stiffness contexts
cannot attach to the same key, although exact claims of either kind may coexist
under the same name and pressure schema. Context-free queries refuse; exact,
pinned and joint queries match the complete context and retain it in replay.
No finite-deformation/Piola stress or correlation is inferred.

Stress claims use `property-claim.v7`. Normalized-pack v7 adds an optional
stress descriptor after the strain field and uses `normalized-pack.v7`.
Existing claim/pack v1-v6 encodings and identities remain frozen. The decoder
refuses malformed descriptors, conflicting tensor kinds, changed claim IDs and
new payloads relabeled as old schemas. Material/interface wrappers retain the
complete nested pack.

Manifest v8 adds `stress-component <claim> <tensor|engineering|mandel>
<xx-yy-zz-xy-yz-zx|xx-yy-zz-yz-zx-xy> <frame-hash> <source-tensor-hash>
<index>` with tab separators, complete 64-digit hashes and an index in 0..6.
Compiler/source-envelope v8 bind those declarations. Ordinary pressure-value
and uncertainty unit normalization remains in use; engineering stress shear
is never doubled. Old manifests, duplicate/unused declarations, incompatible
units and simultaneous stress/stiffness declarations refuse. Partial tables
remain representable as data; the material-state resolver requires all six
compatible components at a supported point. G0/G1/G3 synthetic tests compare
Pa/kPa source data in every notation/order against a rotated constitutive
thermal-stress calculation and exercise exact selection, replay and refusals.
This is numerical transport evidence, not measured validation or a new
constitutive/initial-stress loading model.

`StrainTensorComponent` attaches one of six explicit positions and a nonzero
source tensor identity to a dimensionless `PropertyKey`. Its 67-byte canonical
descriptor binds strain-specific notation, order, index and both identities;
symmetry is inherent in this six-coordinate type. Expansion coefficients [1/K]
and competing semantic dimensionless kinds refuse. Exact and pinned queries
must match this context; name-only queries never erase it.

Strain claims use `property-claim.v6`. Normalized-pack v6
(`normalized-pack.v6`) adds an optional strain descriptor after the elastic
component field. Existing claim/pack v1–v5 encodings remain frozen. The decoder
refuses unknown tags, malformed indices/identities, changed claim identities,
or a new payload relabeled as an older schema. Material/interface wrappers
retain the complete nested pack and receipt replay rechecks the selected keys.

Manifest v7 adds `strain-component <claim> <tensor|engineering|mandel>
<xx-yy-zz-xy-yz-zx|xx-yy-zz-yz-zx-xy> <frame-hash> <source-tensor-hash>
<index>` (tab separated, full 64-digit hex identities, index in 0..6).
Compiler/source-envelope identities use v7 and include all declarations;
older manifests refuse this record. Duplicate, unused and invalid declarations
refuse. Partial tables may be imported as data, while the material resolver
requires six compatible components at one supported point. The importer does
not infer a thermal reference temperature or integrate a temperature path.
G0/G3 covers every notation/order in material/interface import, complete-key
selection under all policies, receipt replay and missing/mixed-context refusal.

The offline compiler now admits a v2 manifest for material/interface sources:
`property <source> <target> <kind|dimensional>` and `axis <source> <target>`
are explicit tab-separated declarations. Undeclared names retain their source
spelling; unused mappings, duplicate declarations and collisions with mapped
or unmapped names refuse. Curve abscissae, validity bounds and normalization
receipt targets are renamed together. Quantity kinds are static value schemas;
temperature differences use linear scaling, absolute temperatures retain the
offset, and declared frequency values/absolute uncertainties explicitly convert
between the supported Hz-family and rad/s units. Covariances use the same
component scales. Source-envelope v2 binds all mappings and quantity tokens;
existing source hashes, citations and normalization receipts retain provenance.
The v1 compiler fixture and runtime decoders remain frozen. Axis-name aliases
do not establish semantic axis types or additional measured support.
Manifest v3 adds `axis <source> <target> <kind|dimensional>` declarations.
It normalizes curve abscissae and validity endpoints through the same declared
convention, including Hz/rad/s conversion and absolute/difference temperature
offset handling. Axis schemas are retained in normalized-pack v3, with source
envelope/compiler v3 identities. Undeclared axes remain explicitly legacy;
v2 rejects the extra declaration field. The NASA TN D-6448 seed explicitly
declares absolute-temperature support at 300 K, with no extension to 301 K.

- APPEND-ONLY: no API removes or mutates a stored claim or observation.
  Same content re-inserts idempotently under the same id; different
  content for the same key coexists under a distinct id.
- DIMS AT THE DOOR: a claim whose payload dims disagree with its key —
  or whose key name is already registered with other dims — never
  enters.
- PROVENANCE IS LOAD-BEARING: no source ⇒ refusal; no license ⇒
  refusal. A citation alone does not make a value Validated: that
  requires specimen/process-matched observations (enforced at the PR-4
  color boundary; the linkage is stored here).
- VALIDITY IS THE SHARED TYPE: `fs_evidence::ValidityDomain`, with its
  intersection composition law, is the only validity representation.
- CONTENT IDENTITY: claim/observation ids are domain-separated BLAKE3
  over length-framed semantic fields with exact IEEE-754 bits.
- PACK CANONICALITY: observations and claims encode in semantic-id order;
  joint blocks encode in `(observation id, block id)` order; normalization
  receipts encode in structured-target order. Duplicate unordered entries
  refuse. Portable packs require finite values and canonical positive zero.
- MODEL-PACK CANONICALITY: cards encode in full semantic-id order and require
  nonempty sorted source hashes plus an exact provenance artifact. Every
  normalized parameter and validity endpoint has exactly one structurally
  linked receipt; dangling, missing, duplicate, parameter-dimension-mismatched,
  or endpoint-transform-incoherent receipts refuse. The model pack does not
  infer a law schema from parameter names; validity-axis dimensions remain
  compiler-declared because the shared validity type does not store them.
- SPECIES-PACK CANONICALITY: one pack carries exactly one species association;
  its id, positive molar mass, exact v1 phase/EOS, reference pressure, elemental
  convention, sorted unique source hashes, and provenance are identity-bearing.
  Both numeric fields have exactly one dimension-matched, positive-scale,
  positive-zero-offset receipt targeting the explicit six-base SI basis.
- JOINT STATISTICS STAY JOINT: covariance/correlation are never collapsed into
  nominal values or caveat text. Member order and every lower-triangle entry
  are identity-bearing normalized bytes.
- PCB PROVENANCE STAYS ATTACHED: a constituent cannot enter the stackup without
  a dimension-correct positive card answer and its exact query receipt.
  Coverage cannot enter without a stable source id, complete provenance, and
  ordered bounds inside `[0,1]`. Stack order, card/receipt identities, coverage
  sources and bounds, frame, scale-separation rule, algorithm version, and
  result bits are all content-identity-bearing.
- PCB BOUNDS ARE SCOPED: nominal Reuss/Voigt values bracket structural mixture
  choices at the selected constituent values. Propagated principal bounds
  evaluate every endpoint corner of each coverage/material band and preserve
  one shared source across x/y/z. If any constituent uncertainty is `Unstated`,
  `material_uncertainty_complete` is false; the output never calls the
  coverage-only band a complete material-property envelope.

## Error model

Total functions; no panics in library paths. Ordinary claim/card/query
refusals use `MatDbError`; normalized artifact refusals use `PackError` with
stable field/resource/byte-offset or semantic-identity context. Non-finite
ordinary-data refusals carry exact bits.

`MatDbError::DimsMismatch.key` is a `Box<PropertyKey>` allocated on refusal.
It retains the complete quantity and source tensor/test context, expected and
offered dimensions, equality and display text. The indirection bounds the
inline error size; it changes no claim identity, pack schema or canonical bytes.
`PropertySupportError::Evaluation.error` likewise boxes the complete original
`MatDbError`, retaining the exact witness point, diagnosis and refusal order.
These cold allocations do not replace any material value or source context.

## Determinism class

Fully deterministic: pure data structures, `BTreeMap`/content-id ordering,
content hashes over canonical byte encodings, and exact IEEE-754 transport.
Pack covariance admission derives dimensionless correlations from exact stored
variances for pairwise/source-correlation checks, then gates each covariance
and correlation matrix with one fixed-order, outward-rounded interval LDLT
pass. Zero variance requires an exact zero row/column; a pivot is accepted only
with a positive lower bound or an exact structural-zero proof. Negative,
overflowed, or rounding-ambiguous pivots refuse rather than tolerating a false
PSD claim. The gate is deliberately incomplete for ill-conditioned or
rank-deficient valid matrices: refusal is not evidence of indefiniteness. This
is an admission check, not a solver or a re-estimation of source statistics.
Query interpolation retains its separately declared evaluator semantics.

## Cancellation behavior

All operations are synchronous and contain no I/O or solve. Pack decode is
explicitly bounded by byte, collection, per-block-member, and cumulative cubic
PSD-work budgets. Reference admission uses ordered lookup rather than nested
linear scans. Declared outer/member/observation counts are checked against
minimum remaining payload bytes before proportional semantic allocation. The
PR-4 query path polls at claim granularity if selection ever becomes
super-linear.

## Unsafe boundary

`#![forbid(unsafe_code)]` inherited from workspace lints; no unsafe.

## Feature flags

None.

- Contact-law packs (music bead 3ez8g.13.1): `contact_pack` —
  `frankensim.matdb-contact.v1` TSV grammar where the PAIR + GEOMETRY
  context is required identity (a contact law without its pair
  context is not a datum: incomplete rows REFUSE), with
  identification method, force/velocity validity, and a REQUIRED
  graze advisory (doctrine from the executed jawari fixture:
  `1 < alpha < 2` laws carry an unbounded contact Hessian at the
  boundary and stall FD-Jacobian Newton in tight-graze regimes —
  grazing fixtures carry `alpha >= 2` cards). `lookup(force, vel)`
  mints a typed `ContactReceipt` and REFUSES outside the declared
  validity (never extrapolates — falsifier executed). Seed packs v1:
  contact-jawari-bone-bridge (identified-from-fixture, the executed
  graded-bridge calibration; BR-03: a fixture, not material data, so
  `load` and `parse` refuse it with `FixtureCalibrated` and tests read it
  only through `load_named_fixture`, compiled under `cfg(test)` or the
  non-default `fixture-packs` feature that only dev-dependencies enable;
  the refusal follows the identification tag, trimmed and case-folded,
  never the pack name), contact-cane-reed-on-mouthpiece-lay
  and contact-string-on-fret-nickel (authored-typical Estimates,
  labeled; the fret card's alpha = 1.5 Hertz value carries the
  advisory that rattle fixtures need the alpha >= 2 variant).

## Conformance tests

`tests/conformance.rs`: scalar and curve round-trips with dims checks
at insertion; the same-name/different-dims registry refusal;
license-missing and source-missing refusals; NaN scalar / NaN knot /
unordered knots / short-curve refusals; NaN validity-axis refusal;
invalid-confidence and negative-half-width refusals; dangling
observation-reference refusal; conflicting-claims preservation (two
different densities for one key coexist under distinct ids, both
retrievable, insertion order preserved); content-hash stability
(re-insertion is idempotent) and sensitivity (any semantic field change
moves the id); observation registration idempotency.

`tests/cards.rs` (PR-2): genesis assembly with by-key/by-law indexes;
nonzero-genesis-revision, empty-parameter-block, NaN-parameter, and
unlicensed-model refusals; supersession chain 0→1→2 with predecessor
hashes bound and predecessors immutable; model-card hash field
sensitivity (parameter value/version/state-policy/validity/sources);
material-card hash binding claims, models, and the named-state id.

`tests/interface.rs` (PR-3): surface-order and history hash
sensitivity; three-phase wetting with advancing/receding hysteresis as
coexisting claims; unnamed-texture-frame and blank
medium/history/third-body refusals.

`tests/query.rs` (PR-4 + PR-5): honest evidence slices (Estimate band
from stated uncertainty; Unstated → numerical no-claim PROVEN never to
certify); complete point-sensitive receipts; extrapolation, unknown
property, and non-finite point refusals; explicit-fusion ambiguity
refusal and the observation-backed preference policy; curve
interpolation inside knots with exact-hit tagging and beyond-data
refusal (fail-closed ordering: validity containment gates before
evaluation, so `MissingQueryAxis` is only reachable through
unconstrained validity); and the RECEIPT-COMPLETENESS MUTATION BATTERY —
`ClaimSet::verify_receipt` replays the query from the receipt's own
fields, 11 per-field mutations all refuse typed
(`ReceiptMismatch { field }` / `UnknownPolicyTag` /
`EvaluatorVersionDrift` / the replay's own refusals) and every mutation
moves the receipt content hash. The pinned-claim battery (f85xj.6.4):
conflicting claims refuse under every named policy and resolve only
through an explicit pin; a pin to a foreign or out-of-domain claim
refuses typed; pinned receipts round-trip the portable wire format and
replay via `verify_receipt`.

`tests/joint_query.rs` (f85xj.7.3): correlated properties answer with the
packed covariance submatrix in REQUEST order (both orders proven against
one block); every absent correlation names its reason (no-block,
partial-membership, unstated-marginal); the covered subset of a partially
covered request still answers when queried alone; degenerate requests
refuse and member refusals (unknown property, extrapolation) propagate
unchanged; joint receipts are deterministic, bind the pack identity, and
replay via `verify_joint_receipt` with typed field-level mismatch and
version-drift refusals.

`tests/pack.rs`: fixed v1 canonical byte-length/hash golden, exact
byte/semantic round-trip, and externally pinned whole-pack verification;
permutation-invariant block/receipt ordering; named
curve-knot members and multiple disjoint blocks per observation; typed
covariance/correlation preservation and aggregate PSD-work admission;
malformed shape, negative diagonal, exact-negative/rounded-zero PSD regression,
invalid/inconsistent correlation, overlapping joint blocks, unknown/uncited
reference, negative zero, unlinked/dimension-mismatched/translated statistical
normalization target, negative statistical scale, contradictory validity-axis
dimensions, partial frame receipt, untrusted-count preflight,
truncation, trailing-byte, and semantic-id tamper refusals.

`tests/model_pack.rs`: G0 canonical two-card permutation and exact binary
round-trip; G3 complete receipt coverage, parameter-dimension linkage,
validity-endpoint transform coherence, portable positive-zero/source/provenance
gates, nested card-identity tampering, whole-pack tampering, and trailing-byte
refusals.

`tests/species_pack.rs`: G0 source/receipt permutation canonicalization and
verified exact binary round-trip; G3 phase/EOS/positive-value/provenance gates,
complete dimension-linked receipt coverage, pack/species identity binding,
whole-pack tampering, untrusted-length preflight, and trailing-byte refusals.

`tests/material_pack.rs` (frankensim-hp7tb): G0 deterministic canonical
round-trip with magic/version pins, whole-pack identity verification, and
reconstructed-card accessor checks; a binding-style claim-set query on the
reconstructed card whose usage receipt replays against the decoded claim set;
declared-state identity movement; magic/version/truncation/trailing-byte and
pinned-hash-mismatch refusals; blank-state and nonzero-revision admission
refusals.

MR13 adds G0 material-model association round trips, complete normalization
retention, model-order invariance, metadata/parameter identity separation and
nested tamper/downgrade refusals in `tests/material_pack.rs`. The existing
fs-matdb-store test reopens a file-backed catalog and verifies exact associated
membership, ordinary property evaluation and absence of name-based association.
The fs-material graph test admits a decoded member through `LawRegistry`,
checks a synthetic Fourier output/tangent, and proves that transport without a
registered implementation still refuses. These are software integration checks,
not measured calibration, physical applicability or complete model discovery.

`tests/pcb.rs` (f85xj.5.6): G0 hand calculations for parallel in-plane and
series through-plane rules; exact Reuss/Voigt ordering; single-layer and
zero-coverage degeneracies; bounded material/coverage corner containment;
unstated-uncertainty honesty; typed malformed-input and scale-separation
refusals. G3 frame rotation preserves symmetry and principal values, coverage
sources move x/y/z together, and stack-order permutations move the content
identity even when this first rung's effective value is unchanged.

`xtask/tests/interface_pack_cli.rs`: G3 two-pass compilation of a synthetic,
explicitly non-authoritative ordered steel/bronze fixture into byte-identical,
identity-verified interface packs; compiler-identity retention; surface,
context, and claim reconstruction; and fail-closed missing-context and
noncanonical-revision cases.

`xtask/tests/interface_pack_seed_cli.rs`: G3 two-pass compilation of the first
eight source-bound interface seeds into byte-identical, externally pinned packs.
The battery checks the NASA 52100 dry-air rider/disk identity and `0.45` value,
the NASA GXL-320A vacuum four-ball identity and distinct `0.11` mean plus
`0.09..0.23` observed extrema, and NASA-TN-D-2223's SAE 4340/high-lead-bronze
hexane journal identity plus apparatus-bound `220 psi` maximum-demonstrated
unit bearing load. It also checks Zhang et al.'s carbon-filled PTFE Sterling
seal against an electroplated-chromium piston rod in Kunlun 15 aviation
hydraulic oil, retaining four printed single-seal force endpoints without
mislabeling the rod as a coated bore. The PTFE CF10 piston-seal pack retains
seven Table 2 film-thickness rows against the source's steel cylinder bore in
source-linked ISO VG 32 oil, including the same-condition `8.3`, `8.3`, and
`8.1 micrometer` rows without inventing a bore coating or uncertainty band.
The MAHLE patent card separately records a genuine PTFE piston-ring / honed
nickel-SiC-coated-cylinder pairing and its disclosed composition, particle-size,
liner-thickness, and roughness windows while marking every value as patent
design language rather than specimen metrology or tribology evidence.
Two further packs bind Seiken long-life coolant free surfaces to distinct
`Ra = 0.05 micrometer` and EDM
`Ra = 3 micrometer` A2017 aluminum states in measured ambient air, retaining
the printed pre-boiling static angles in radians. The tests retain exact
condition axes, `Unstated` uncertainty, surface-role order, complete context,
and explicit design-allowable, friction-law, wetting-hysteresis, wear, leakage,
and lifetime no-claim exclusions.

`xtask/tests/matdb_pack_cli.rs`: G3 compilation of the committed methane,
nitrogen, oxygen, argon, carbon-dioxide, water-vapor, and carbon-monoxide seed
manifests twice into byte-identical, identity-verified species packs, including
retained NASA source/license/standard-state associations and separately bounded
NIST displayed-precision agreement checks. The material-pack battery likewise
compiles each committed bulk tranche twice and verifies exact identity,
condition flags, source/license linkage, no-claim exclusions, and bounded
comparison evidence, including NASA-CR-115153's inhibited water/ethylene-glycol
coolant specification and the conflict-preserving N0602-001 nitrile O-ring
compatibility tranche. The NASA-TN-D-8184 M-19 battery preserves all fourteen
printed magnetization points plus the fixed-flux frequency-loss reference and
exponent, while proving that absent process, anneal, test-method, and full
Steinmetz identity remain fail-closed. The separate NASA-CR-4538 battery pins
Tempel Steel Company product `24N208`, its non-oriented annealed nominal
`3%`-silicon M19 description, `0.025 in` thickness, and one manufacturer loss
rating while refusing to invent rating semantics, a test method, a waveform,
or a complete core-loss model. A third Torrent 2018 battery preserves the two
printed M-19/M290-50A loss-equation input sets sourced from Cogent Electrical
Steel manufacturer data, their `0.5 mm` sheet, sinusoidal excitation, and
`50..1000 Hz` by `0.1..1.5 T` fit domain without promoting source-equation-
dependent coefficient numerals into an executable model. The NGYC N42 battery additionally pins
supplier, sintered grade, and coating identity while proving that incompatible
SI/CGS energy-product prints survive as distinct claims. The Y30 catalog-input
battery verifies the four source-used Table II midpoints and Equation 2 model
permeability while proving that physical-product, process, test-temperature,
measured-recoil, demagnetization-curve, and irreversible-limit authority remain
absent. The NACA TN 2680
battery compiles the supplier-minimum-purity 2,2,4-trimethylpentane tranche and
verifies all fifteen apparatus-bound Table I maximum-flame-speed rows without
promoting the report's empirical fit to a bulk-material law. The FACE G
CDTRF-G 2023 v1 battery checks five exact volume fractions, their unit sum, and
two conflict-preserving calculated-RON prints for the same named formulation.
The NASA UAM winding-insulation battery compiles the source-linked MW-16C
polyimide-wire thermal-class pair, the selected 0.08 mm Nomex 410 slot liner,
and the CoolTherm EP-2000 actual/omitted cure steps as three separate packs. It
also proves that assembly-level PDIV, modeled stress, dielectric, conductivity,
and lifetime-law claims are not laundered into the bulk constituents.
The NASA-CR-195445 rotary-coating battery compiles the source-linked PS-200
feedstock composition and the OMC Test 3/Test 6 before/after RMS finishes while
pinning the aluminum-alloy configuration, incomplete process identity, crack,
local breakthrough, and foreshortened-run caveats. It refuses to infer a wear
rate, friction law, coating thickness, transferable durability, or generic
Wankel-housing authority.

`src/contact_pack.rs` `contact_pack_tests` (cp-001..cp-004): all
three committed packs load with bitwise round-trip through the
receipt; pair-context completeness refusals per stripped field;
the out-of-validity lookup falsifier (epsilon outside each axis
refuses); law refusals (alpha < 1, K <= 0, chi < 0, unordered
validity) and the absent-pack refusal by name. The consumer-side
migration equivalence lives in fs-dcontact's battery.

## No-claim boundaries

- Storing a claim asserts NOTHING about its truth: fs-matdb records who
  said what, where it holds, and how uncertain it is — evidence colors
  and certification live in fs-evidence and are assigned at the PR-4
  query boundary, never at insertion.
- `Unstated` uncertainty is a marked absence, not zero uncertainty.
- A `NormalizedMaterialCardPack` binds already-admitted claims and explicitly
  associated model cards to a
  caller-declared material state and reproduces identities. It does not
  authenticate the declared state, does not claim the nested claim set is
  complete or even relevant for that state, does not admit an executable law
  or extend its operating domain, and does not re-evaluate
  redistribution terms; those remain offline-compiler and caller
  responsibilities.
- Interface/system properties (friction, wetting, contact conductance)
  are NOT expressible as bulk claims — they wait for
  InterfaceSystemCard (PR-3), because they are system+history
  properties, never unordered pair constants.
- Total magnetic moment is integrated over an actual body and is
  deliberately NOT a storable geometry-free material scalar; store
  magnetization/specific-moment curves instead.
- No complete seed dataset ships in this crate. The repository's first
  `data/matdb/seed-v1` tranches contain raw, offline-compiled gas-species
  associations, six exact-temperature Aluminum 6061-T6 scalar claims, and
  four exact-temperature OFHC Copper scalar claims. The first PTFE/Teflon
  tranche adds four polynomial-derived exact-temperature thermal claims while
  retaining the source's missing grade and process identity. A NASA LaRC PEEK
  plate tranche adds four exact-point conductivity claims, four exact-point
  specific-heat claims, and one source-temperature-unspecified density. These
  sit beside fourteen exact-temperature AISI 4140 mechanical-property claims
  and three small-sample AISI 1045 tensile claims. The first pinned AISI 52100
  bearing-steel tranche adds six actual-composition claims, five Rockwell C
  scale readings, and four exact retained-austenite fractions. The first
  pinned AISI 9310 gear-steel tranche adds nine nominal-composition claims,
  two conflicting case Rockwell C statements, one core Rockwell C statement,
  and one carburized case-depth claim. Two named NASA/NAPC gear-oil packs add
  nine explicitly unit-bearing flash-point, pour-point, specific-gravity, and
  total-acid-number claims while refusing the source's unitless viscosity
  numbers. The named Rheolube 2000 bearing-grease pack adds one NLGI
  named-scale reading, one exact-temperature density, and one time/temperature-
  bound oil-separation fraction. The named Pennzane SHF X-2000 bearing-oil pack
  adds three exact-temperature kinematic-viscosity values, one viscosity-index
  scale reading, flash and pour points, and one exact-temperature density. The
  first pinned gray-iron tranche adds nine reported composition/carbon-equivalent
  values, four quantified microstructure fields, and two low-precision
  graph-digitized room-state properties. The NASA-CR-115153 coolant tranche
  adds six formulation-bound endpoints, one source-condition-unspecified
  density, one source-condition-unspecified conductivity, and three exact-point
  transcriptions of an approximate heat-capacity law. The N0602-001 nitrile
  tranche adds one TGA semi-volatile claim, two aromatic-content-keyed
  absorbed-fuel claims, three partitioning statistics, two conflicting printed
  swell slopes, one regression intercept, and one coefficient of determination.
  The NASA-TN-D-8184 M-19 tranche adds one fourteen-point tabulated
  magnetization curve, one fixed-condition specific-core-loss reference, its
  frequency exponent, and the associated reference frequency, flux density,
  and lamination thickness. Missing process, anneal, test method, temperature,
  and full Steinmetz identity remain explicit rather than being inferred from
  the grade name. A separate NASA-CR-4538 tranche adds the Tempel Steel Company
  `24N208` identity, non-oriented/annealed description, nominal `3%` silicon,
  `0.025 in` thickness, and one fixed-condition manufacturer loss rating. A
  third Torrent 2018 tranche identifies Cogent Electrical Steel as the
  manufacturer-data source and adds ten literal numeric inputs from the
  source's separate M-19/M290-50A hysteresis- and eddy-loss equations,
  including the `0.5 mm` sheet thickness and printed output scales, while
  retaining the reported `50..1000 Hz` and `0.1..1.5 T` fit domain.
  The first supplier-pinned N42 tranche adds one remanence, one coercivity, and
  two conflict-preserving maximum-energy-product claims for NGYC sintered,
  nickel-coated cubes. A separate Jinshan N42 tranche adds exact `25 degC` and
  `120 degC` remanence, intrinsic-coercivity, and maximum-energy-product
  endpoints plus the source's two interval-average temperature coefficients
  for its pristine, wire-cut commercial sintered state. A Y30 catalog-input
  tranche adds four source-used Table II midpoints and the paper's separately
  derived Equation 2 model relative permeability, while retaining the printed
  catalog ranges as non-statistical observation caveats. The NACA TN 2680
  iso-octane tranche adds one
  supplier-minimum-purity claim and fifteen atmospheric Bunsen-flame maximum-
  speed observations with explicit temperature, oxidizer, flow, burner, and
  missing-condition metadata. The FACE G CDTRF-G 2023 v1 tranche adds five
  composition claims on the source's volume-fraction basis and two separately
  provenance-linked calculated-RON claims (`94` and `93.9`) for the identical
  formulation.
  The NIST SRM 1720 tranche adds two exact and two range-endpoint information
  claims for one expired northern-continental-air lot while leaving blank
  cylinder-specific greenhouse-gas placeholders absent. The NIST SRM 2728
  tranche adds the archived certificate title's three
  nominal amount fractions plus its total-other-hydrocarbons information value
  for one named auto-emission calibration gas. It does not fill the generic
  template's blank cylinder-specific certified values or confidence intervals.
  The species associations do not define air or exhaust mixture compositions,
  humidity, or combustion completeness, and SRM 2728 is not represented as
  engine-generated exhaust. The Aluminum claims do not define a
  continuous constitutive curve or a general-purpose design card; their NIST
  polynomial-fit errors lack the confidence metadata needed by the current
  statistical uncertainty variants and therefore remain observation caveats
  with explicitly `Unstated` runtime uncertainty. OFHC thermal conductivity
  pins RRR=100, while its specific-heat observation preserves the source's
  unstated RRR rather than laundering that condition across properties. The
  combined NIST source scope also does not select between UNS C10100 and
  C10200. The PTFE/Teflon claims bind only NIST's source label and exact
  temperature points; no resin grade, crystallinity, filler, processing state,
  density, continuous constitutive law, or application-specific authority is
  inferred. The PEEK claims bind one NASA THERMIC plate and the source's
  thermal-model inputs, retain the stricter 300-525 K range, and expose missing
  grade/process identity plus density test temperature; no continuous curve,
  seal, tribology, or lifetime authority is inferred. The 4140 claims bind
  NASA's QQ-S-624 heat 137M186, one-inch bar, normalize/harden/oil-quench/
  temper schedule, and Rockwell C33 condition; they are not generic values for
  the grade or its separately reported C44 branch. The 1045 claims bind one
  cold-drawn bar and ASTM E8 specimen series;
  their Student-t intervals are derived from three printed replicates under an
  explicit iid-normal assumption. Because that source omits test temperature,
  each claim requires the fail-closed
  `source_test_temperature_known = 0` query axis and supplies no temperature
  validity interval. The flag acknowledges missing metadata; it does not make
  the values temperature-independent. No hardness or joint covariance is
  admitted from that source. The 52100 claims bind one NASA
  consumable-vacuum-melted ingot, its reported chemistry, a common
  austenitize/oil-quench/first-temper spine, and five separately keyed
  second-temper states. Rockwell C is a named empirical scale reading in
  dimensionless storage, not a ratio quantity. The `<2%` retained-austenite
  result stays censored in an observation, the predictive equation's
  `+/-1`-point accuracy is not reused as table-measurement uncertainty, and no
  hot-hardness curve or long-time stability is claimed. The 9310 claims bind
  one NASA CVM heat and the complete carburize/quench/subzero/temper/grind/
  stress-relief schedule. The source's detailed C58 and summary-level C60 case
  statements remain separate provenance-linked claims with `Unstated`
  uncertainty; no average or preferred value is invented. Lubricant-dependent
  surface-fatigue lives remain excluded as gear-system properties. The
  NASA/NAPC oil packs retain public code, batch, basestock-class, and
  specification context, but the source says formulation chemistry is
  proprietary and omits the viscosity unit. No viscosity claim, formulation
  identity, or gear-system fatigue/EHD result is laundered into those bulk-oil
  cards. The Rheolube 2000 pack binds its Pennzane base-oil association,
  thickener identity, and three typical source values, but refuses approximate,
  unitless, extrapolated, or test-system rows as exact bulk claims. It supplies
  no generic bearing-life or service-envelope authority. The Pennzane oil pack
  similarly binds one named MAC base fluid and seven typical properties while
  refusing the unrepresentable Celsius-interval coefficient, system wear scar,
  and ambiguous extracted vapor-pressure exponents. It supplies no formulated-
  oil, continuous-curve, or bearing-life authority. The gray-
  iron claims bind Wang et al.'s S2-S charge, chemistry, Sr-FeSi inoculation,
  EN-1561 Type II mould, and fully pearlitic/type-A-graphite state. Its Figure 8
  strength and conductivity centers retain only graph-supported precision;
  one-standard-deviation bars without confidence metadata remain observation
  caveats, not runtime half-widths. Exact test temperature is absent and must
  be acknowledged with `source_test_temperature_known = 0`. The NASA-CR-115153
  coolant pack binds one inhibited water/ethylene-glycol specification rather
  than a generic mixture: printed formulation endpoints remain separate bounds,
  and no midpoint or ethylene-glycol balance is inferred. Density and thermal
  conductivity retain missing-temperature and missing-pressure flags; the
  report's unstated BTU convention remains explicit for conductivity and three
  exact-point SI evaluations of its approximate heat-capacity relation. Those
  points do not authorize a continuous law, interpolation, a freeze/boil
  envelope, corrosion/compatibility behavior, or service-life authority. The
  N0602-001 claims bind one source-coded nitrile O-ring and the reported JP-8/FT
  matrix, not the nitrile family. Compound formulation, supplier, cure,
  hardness, lot, dimensions, exposure temperature/duration, raw points, and
  coefficient uncertainty remain absent. The summary-row and plot slopes
  (`0.451` and `0.463`) coexist without fusion; the approximate prediction-
  interval overlap remains observation-only, and the regression intercept is
  not a certified shrinkage value. No generic seal, ozone/aging, permeability,
  compression-set, compatibility, or service-life authority follows. The
  NASA-TN-D-8184 M-19 claims retain a public program material deck, not a fully
  identified electrical-steel condition. The tabulated curve does not acquire
  linear interpolation authority, and the fixed-flux frequency exponent is not
  a complete Steinmetz model. Manufacturer, chemistry, fully/semi-processed
  state, anneal, curve thickness, test method, waveform, direction,
  temperature, fitted range, repeats, and uncertainty remain absent; the pack
  cannot qualify a motor lamination or satisfy the bead's pinned M-19 card by
  itself. The NASA-CR-4538 Tempel state is not fused into that anonymous deck:
  it identifies a different source artifact and retains only one
  `2.08 W/lbm` manufacturer rating at `15 kG`, `60 Hz`, and source-undefined
  `50% w/ the grain`. Because the report does not say whether that rating is
  hysteresis-only or total core loss, the claim uses the narrow
  `specific_hysteresis_loss_rating` property. Manufacturer sheet/revision,
  lot, heat chemistry, anneal schedule, surface insulation, test method,
  waveform, test temperature, bound semantics, repeats, dispersion, B-H curve,
  and Steinmetz model remain absent. The Torrent 2018 state is also kept
  separate: it identifies Cogent Electrical Steel as the manufacturer-data
  source plus M-19/M290-50A nomenclature, sinusoidal excitation, one sheet
  thickness, and a bounded fit domain, but not a Cogent product designation or
  revision, production site, heat, chemistry, process, anneal, coating, sheet-
  loss test method, temperature, fit uncertainty, coefficient compound units,
  or B-H curve. Its ten numeric fields are source-equation inputs, not a
  portable executable Steinmetz model or authority for either NASA-derived
  state. The NGYC N42
  claims bind the supplier-named sintered grade and nickel-coated cube family
  from one CC-BY-4.0 article. The source does not say
  whether the values were measured or supplier-nominal and omits test
  temperature, method, lot, chemistry, detailed process, intrinsic coercivity,
  recoil permeability, demagnetization curves, and temperature coefficients.
  Its printed
  `318.3 kJ/m^3` and `42 MGOe` maximum-energy-product representations normalize
  to different SI values and therefore remain separate claims; neither is a
  resolved design allowable. The Jinshan N42 claims remain a separate material
  state and may not be fused with NGYC: they bind a different supplier, the
  source-described `10 mm x 10 mm x 6 mm` pristine wire-cut specimen, and a
  NIM 6500C measurement campaign. The source's rounded endpoints and printed
  coefficients are retained independently because they do not reproduce one
  another exactly. The plotted `80 degC` curve is not digitized, and missing
  production lot, chemistry, original sinter schedule, coating, magnetization
  protocol, temperature-control details, field sweep, repeats, uncertainty,
  recoil permeability, and irreversible-loss boundary remain fail-closed.
  Neither the two endpoint states nor the interval-average coefficients are a
  continuous law or extrapolation authority. The Sjölund Y30 claims retain
  grade-level values copied by the paper from an online catalog, not a physical
  material card. The four admitted values are source-used midpoints; their
  printed plus-or-minus catalog ranges lack confidence semantics and therefore
  remain observation caveats with `Unstated` runtime uncertainty. The paper's
  `20 degC` is simulation context, not a material test temperature. Product,
  manufacturer, supplier, composition, lot, sinter schedule, magnetization
  state, and magnetic test method remain absent. Equation 2's
  `1.0531580999909012` value is a constant finite-element model input derived
  from the remanence and energy-product midpoints under a linear-branch and
  isotropy assumption; it is not measured recoil permeability, a minor-loop
  slope, a temperature-dependent law, or an irreversible-loss boundary. The
  Kim and Baek Y30 claims are
  application-model evidence for one optimized `750 W` axial-flux
  consequent-pole motor, not a supplier-qualified material card. The `1.654%`
  at `20 degC` and `22.396%` at `-40 degC` values are spatial maxima from 3-D
  FEA at five times rated current, unchanged `6000 rpm`, and a modeled maximum
  stator field of `256.49 kA/m`. They remain bound to the model's
  `60.16 cm^3` magnet volume and Equation 5 definition using post-field recoil
  flux density. Manufacturer, grade specification, chemistry, process, lot,
  magnetization state, B-H curve points/provenance, FEA software, mesh
  convergence, uncertainty, and prototype validation remain absent. No
  remanence/coercivity endpoint, recoil permeability, intrinsic irreversible
  limit, continuous temperature law, or extrapolation authority follows.
  The NACA TN 2680 claims bind a
  supplier-claimed `99.6 mol%` minimum-purity 2,2,4-trimethylpentane fuel and
  fifteen Table I
  maximum-flame-speed rows to the reported atmospheric Bunsen-flame apparatus.
  Supplier, lot, exact assay, impurity composition, row-level pressure, exact
  maximizing equivalence ratio, raw images, dispersion, and confidence metadata
  remain absent. The observations are not a pure-fluid property card, gasoline
  surrogate specification, reaction mechanism, transferable burner law, or
  authority for density, viscosity, surface tension, heat capacity, latent heat,
  vapor pressure, octane rating, or the report's empirical fit. The FACE G
  CDTRF-G 2023 v1 claims bind one named surrogate's five published volume
  fractions and two internally inconsistent calculated-RON prints. They are not
  an assay of FACE G, a fungible gasoline recipe, pure-component cards, or a
  combustion mechanism. Component suppliers, lots, purities, preparation and
  mixing state, volume-contraction treatment, CFR-engine RON, and statistical
  uncertainty remain absent; no density, viscosity, vapor pressure,
  distillation, heat capacity, latent heat, flame speed, ignition delay, storage,
  compatibility, or emissions authority follows. Bead 1sxe still owns the
  N42 recoil-limit evidence, a supplier/process/temperature-pinned Y30 card,
  Y30 recoil-limit evidence, and the remaining curated material/property and
  interface-system dataset. The WO 2018/125520 Formulation 8 claims bind
  one patent-table comparator with four named source-era commercial products,
  exact as-added mass fractions, and eight printed 5W-30 property results. They
  are not authority for the SAE grade generally, current trademarked products,
  component interchangeability, detailed additive chemistry, a continuous
  viscosity law, aging, tribology, wear, oxidation, deposits, emissions,
  engine life, or service intervals. Component lots, manufacturing dates,
  final blending protocol, method editions, repeats, dispersion, and confidence
  metadata remain absent. Permission to redistribute patent text is explicitly
  not a patent-practice or trademark license.
  The NASA UAM winding-insulation claims bind three constituents from one
  NASA electric-aircraft motorette campaign. The MW-16C `240 degC` and
  `20000 h` values are cross-bound as one NEMA/ASTM thermal-class basis, not an
  Arrhenius or service-life law. The Nomex 410 claim is only the `0.08 mm`
  selected slot-liner thickness. The CoolTherm EP-2000 process state completed
  the `180 degC` post-cure but explicitly omitted the manufacturer-recommended
  `210 degC` final step; it is not a fully cured generic epoxy card. Wire
  vendor/lot, raw classification evidence, Nomex conditioning/metrology, epoxy
  lot, full cure schedule, degree of cure, uncertainty, and confidence remain
  absent. Campaign PDIV, hot-spot, and stress results depend on the assembled
  geometry and history and therefore remain excluded from the bulk packs, as
  do dielectric strength, thermal conductivity, fatigue, adhesion, moisture,
  activation-energy, and service-life claims.
  The NASA-CR-195445 rotary-coating claims bind the patent-linked PS-200 powder
  composition and four RMS finish observations to the report's exact air-cooled
  OMC Test 3 and Test 6 configurations. Feedstock mass fractions are not
  as-sprayed phase fractions. The aluminum alloy, SX-331 chemistry, coating
  thickness/profile, spray parameters, finish metrology, repeats, and
  uncertainty remain absent. The cracked Test 3 TBC and Test 6's uneven honing,
  local PS-200 breakthrough, leakage, hot spots, and `1.5 h` early stop are
  retained no-claim boundaries; no wear rate, friction coefficient, thermal
  property, transferable durability, generic Wankel identity, or service-life
  authority follows. Source-text redistribution grants no patent-practice or
  trademark rights.
  The first source-bound interface packs remain separate from every bulk 52100
  card. The Buckley dry-air card binds a fresh, cleaned, finish-ground 52100
  rider/disk pair to one atmospheric apparatus endpoint and one `0.45`
  kinetic-friction value. The GXL-320A card binds a cleaned 52100 four-ball
  system to that named grease, strict vacuum bound, four-hour history, and the
  source's separate `0.11` mean and `0.09..0.23` observed extrema. The latter
  range is not a confidence interval. Missing surface-metrology detail,
  material heats, repeat-level values, lubricant formulation, uncertainty,
  wear, constitutive laws, lifetime, and transfer across apparatus,
  environment, finish, or lubricant remain fail-closed no-claims.
  The NASA-TN-D-2223 journal card separately binds Rockwell C35 SAE 4340 to the
  source-composition high-lead bronze, pressure-fed hexane, exact clearance,
  finish, groove, speed, duration, and rig conditions. Its `220 psi` value is
  only the maximum demonstrated unit bearing load in the retained Table I run;
  it is not a safe working load, fatigue capacity, friction coefficient, wear
  rate, lifetime, or transferable journal-bearing law. Missing heat/lot,
  bearing roughness, exact run temperature, fluid purity, repeats, dispersion,
  endpoint torque, and quantitative wear remain no-claims.
  The Zhang et al. seal card binds an approximately 15%-carbon-fiber-filled
  PTFE Sterling wear ring and nitrile-rubber support to the source's
  approximately 50-micrometer electroplated-chromium stainless-steel piston
  rod, Kunlun 15 aviation hydraulic oil, temperature, pressure, speed,
  reciprocation count, sensor rate, and two-experiment averaging procedure.
  Its four claims are only the reported single-seal instroke/outstroke forces
  at the source's observed minimum and maximum conditions. A piston rod is not
  a bore: no coated-bore claim follows. Missing replicate values, dispersion,
  exact material and lubricant grades/lots, roughness, stroke, preload/contact
  pressure, leakage, quantitative wear, and lifetime remain no-claims. The
  observed coating transfer and seal wear further prevent promotion to a
  transferable friction or durability law.
  The Deaconescu et al. piston-seal card separately binds `90 wt%` PTFE plus
  `10 wt%` carbon fiber, a 70-Shore-A NBR energizer at `15%` radial
  deformation, the source's steel cylinder inner bore, and source-linked
  CITGO Anti-Wear Hydraulic Oil Grade 32. Its seven claims are only Table 2's
  resistively derived fluid-film thicknesses at exact pressure, temperature,
  speed, and voltage-drop conditions. The nominal `100 bar`, `333 K`,
  `0.2 m/s` rows remain three claims (`8.3`, `8.3`, and `8.1 micrometers`), not
  an average or confidence interval. The paper's theoretical-versus-measured
  `3.5%` maximum error is not measurement uncertainty. Missing constituent
  grades, supplier/lot/process, bore steel grade, tested finish, coating state,
  oil lot/formulation, opposed-chamber state, repeats, raw traces, dispersion,
  calibration uncertainty, friction force, leakage, wear, and life remain
  no-claims. Because the tested bore's coating state is absent, this card does
  not satisfy or authorize a coated-bore interface.
  The MAHLE WO 2019/072721 A1 card supplies the complementary coated-bore
  identity boundary: PTFE piston ring against a cylinder running surface with
  a nickel-main-component, SiC-containing liner layer, honed to a patent-claimed
  approximate `Ra = 0.1 micrometer`. Claim 5's approximate `2..6 wt%` SiC
  window remains separate from the disclosed embodiment's `2..4 wt%` window;
  strict particle-diameter and liner-thickness bounds remain distinct from
  their preferred values. These are patent design statements, not measurements
  of a manufactured specimen. PTFE grade/filler/process, cylinder substrate,
  nickel alloy, coating process, as-built metrology, operating conditions,
  uncertainty, friction, leakage, wear, and life remain no-claims. The source
  is expressly oil-free and identifies no lubricant, so this card still does
  not complete the lubricant-qualified coated-bore requirement. Source-text
  redistribution grants no patent-practice, trademark, qualification, or
  performance license.
  The Yilmaz et al. wetting packs represent the liquid as surface B and the
  medium, with ambient air as the environment, exactly matching the
  solid-liquid-gas contract. Each A2017 roughness state receives a separate
  system identity. The source's `62.70 deg` and `102.89 deg` values are only
  pre-boiling static contact angles from five approximately 1-microliter
  theta/2 measurements after the stated IPA cleaning at `24.5 degC` and `60%`
  RH. No confidence semantics or replicate values accompany the source's
  `+/-0.01 deg` calculated measurement uncertainty, so runtime uncertainty is
  `Unstated`. Missing coolant product/formulation/lot, exact alloy temper/lot,
  native-oxide detail, air pressure/composition, advancing/receding angles,
  hysteresis, post-boiling angle, and temperature dependence remain no-claims.
  The retained CC BY-NC-ND terms do not grant commercial or adaptation rights.
  No equilibrium computation happens here (fs-thermochem consumes phase data;
  this crate only stores it).
- The L1 pack codec does not parse handbooks, CSV, NASA tables, license text,
  or other raw formats and does not decide whether terms permit
  redistribution; those are L6/offline compiler responsibilities. A nonblank
  retained decision is provenance, not legal advice.
- The model-pack codec proves transport integrity and generic card admission,
  not that an arbitrary card is NASA-9, Arrhenius kinetics, or any other named
  physical law. Executable consumers retain that law-specific validation
  obligation; no kinetics executor or model-card/species linkage is claimed.
- A species pack preserves an explicit source association; it does not
  authenticate chemical identity, validate the molar mass or elemental
  convention against an independent authority, link a NASA/kinetics card, or
  supply thermodynamic, kinetic, equilibrium, or transport evaluation.
- Joint selection (`NormalizedPack::query_joint`, bead f85xj.7.3) binds a
  block only when EVERY selected claim is a Scalar member of ONE admitted
  block (blocks are member-disjoint, so the outcome is unambiguous) and no
  member's marginal uncertainty is `Unstated` (no-laundering: an unstated
  marginal never anchors a joint band). Everything else is an explicit
  `CorrelationUnknown` with a named reason (`no-block`,
  `partial-membership`, `non-scalar-member`, `unstated-marginal`) — never a
  silent independence assumption. The `JointUsageReceipt` binds the pack
  identity, request order, query point, policy, selected claims, member
  receipt identities, and the exact packed submatrix bits
  (`org.frankensim.fs-matdb.joint-usage-receipt.v1`), and replays via
  `NormalizedPack::verify_joint_receipt`. NOT claimed: a portable byte
  encoding for the joint receipt (in-memory + content hash only; ledger
  transport is routed follow-up), pinned-claim joint queries (named-policy
  selection only in v1), curve-knot covariance exposure, card-level (non-
  pack) joint blocks, and any downstream propagation/sampling — consuming
  the covariance correctly (e.g. correlated draws) is e06.7's authority,
  and the block's numbers remain pack-admitted data, not a certified
  enclosure.
  `query_joint_typed` distinguishes complete keys: different tensor coefficients
  or test contexts may share a property name. Repeated complete keys refuse, and
  so do two spellings that select one claim.
  Receipt replay recovers those contexts from selected content-pinned claims;
  swapping same-name coefficients without their receipts/covariance refuses.
  G3 `g3_same_name_tensor_components_retain_joint_covariance_and_replay` checks
  both request orders after portable pack decode, duplicate refusal, and unknown
  correlation when no measured joint block exists. This does not rotate covariance.
- Frame names in normalization receipts record provenance only. Explicit
  `ElasticTensorComponent` keys separately retain elastic coordinates; neither
  those declarations nor scalar normalization receipts certify frame calibration
  or perform a tensor rotation. That numerical admission belongs to the consumer.
- PCB HOMOGENIZATION IS A LAMINATE FIRST RUNG, not a resolved board model.
  Copper coverage is an area fraction over the declared representative feature
  scale; trace hot spots, copper islands, plane splits, spreading resistance,
  edge effects, delamination, resin-rich zones, plated holes, thermal-via
  arrays, via contact resistance, and temperature-dependent constituent laws
  are not modeled. `PcbViaCorrection::NotModeled` is load-bearing output, not a
  to-do comment. The feature/thickness gate establishes only the caller's
  declared scale-separation domain, not physical validation of its threshold.
- The PCB structural bracket assumes positive scalar isotropic constituent
  conductivities and this v1 nested parallel/series morphology. It is not a
  Hashin-Shtrikman certificate, does not cover arbitrary trace geometry, and
  does not turn source-stated confidence levels into a joint confidence region.
  Coverage influence records retain common directional dependency without
  claiming covariance; cross-layer coverage correlation is refused in v1.
- Legacy untyped validity axes retain compiler-supplied dimensions. Typed
  axes additionally require validity-bound normalization dimensions to match
  the domain's exact descriptor. A transform receipt alone supplies no joint
  support or empirical authority.
- A pack may contain already-normalized SI values with no transform receipt;
  the L1 codec therefore proves every present receipt is linked, not that the
  receipt set exhausts every numeric field. Source-format policy owns that
  completeness check in the offline compiler.
- Nuclear fuel, point-reactor kinetics/feedback/decay-heat, and pin-to-coolant
  conductance schema entries in `fs_matdb::nuclear` are data-only coherent-SI
  property descriptors (`NUCLEAR_PROPERTY_SCHEMA`, `nuclear_property_key`,
  `validate_nuclear_property_key`); `fs-matdb` executes no kinetics, Doppler,
  decay-heat, or cross-section evaluator. Point-reactor cards declare an
  explicit `fission_energy_delayed_source_flag` (`1.0` = decay-heat groups
  authoritative, `2.0` = ENDF MF1/MT458 delayed beta/gamma authoritative) so
  consumers never double-count delayed fission-product energy.
- Airfoil section geometry and polar schema entries in `fs_matdb::airfoil` are
  data-only coherent-SI descriptors (`AIRFOIL_PROPERTY_SCHEMA`,
  `airfoil_property_key`, `validate_airfoil_property_key`; angles normalized to
  radians as `Dims::NONE`); `fs-matdb` performs no thin-airfoil evaluation,
  stall blending, or separated-flow modeling.
