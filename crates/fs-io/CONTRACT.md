# fs-io — CONTRACT

Import/export with QUARANTINE (plan patch Rev J): the world boundary.
Dirty geometry comes in, useful artifacts go out — and no imported
artifact becomes a trusted value without a certification receipt.

Ambition tags: STL/OBJ/PLY + quarantine + catalogs + 3MF/GLB/VTK [S];
bounded STEP Part-21 syntax, strict native triangular faceted-resource
decoding/re-emission, and estimated-SDF handoff [S]; broader CAD/EXPRESS
interpretation, surface tessellation, and SDF-to-NURBS/B-rep re-fit export
explicitly STAGED (no-claim below).

## Purpose and layer

Layer **L2** (MORPH). Runtime deps: `std`, fs-rep-mesh (repair +
half-edge validity), fs-rep-sdf, fs-exec, fs-evidence, fs-geom, fs-obs,
fs-math. PNG/EXR export is fs-img's (L5). Ledger `imports` rows are
written HELM-side from the receipt JSON this crate emits — L2 never calls
L6. Consumers: the P4 frame flagship (AISC catalogs), fs-fab.

## Public types and semantics

- **MJCF `<flexcomp>` deformable specification & canonical round-trip**
  (`mjcf`, `mjcf_writer` modules): parses MuJoCo 3.x/4.x `<flexcomp>`
  declarations in `<worldbody>` and `<body>` (propagating enclosing `<frame>`
  poses and `<replicate>` suffixes), including `type`, `count`, `cellcount`,
  `spacing`, `scale`, `origin`, `mass`, `inertiabox`, `dim`, `radius`, `dof`
  (`full|radial|trilinear|quadratic|2d`), inline `point`/`element`/`texcoord`,
  and child `<elasticity>`, `<contact>` (including `passive="true"`), `<edge>`,
  and repeatable `<pin id|range|grid|gridrange/>` specifications, with
  fail-closed physical/indexing validation and byte-idempotent canonical XML
  re-emission via `write_mjcf_str`. `<geom>` and `<contact><pair>` also parse
  and canonically round-trip nonnegative translated-cone contact `adhesion` `[N]`
  (including `<default>` inheritance), and `write_mjcf_str` preserves geom
  `surfacevel`, `fluidshape`, and `fluidcoef`.

- **Self-contained `.mjz` / STORED `.zip` robot bundling** (`asset_cache` module):
  `pack_stored_zip` writes byte-deterministic, fixed-zero-timestamp STORED ZIP32
  archives in lexicographic entry order with zip-slip and `ZipReadLimits` enforcement
  matching `unpack_stored_zip`. `pack_mjz_bundle` packages an MJCF XML entry and binary
  assets with path sanitization (`assets/<basename>`), BLAKE3 content deduplication,
  deterministic `_N` collision renaming, and `file="..."` / `file='...'` XML attribute
  rewriting. `resolve_mjz_entry_xml` implements MuJoCo's 4-candidate entry probe
  (`model.xml` -> `<stem>.xml` -> single root `.xml` -> single nested `.xml`) and fails
  closed (`MjzEntryError::Ambiguous` / `NotFound`) on ambiguity.

- **Imports** (`stl`, `obj`, `ply` modules): binary STL (auto-detected
  by exact sizing, so binary files beginning with "solid" still parse)
  + ASCII STL; OBJ subset (`v`/`f`, fan triangulation, negative indices,
  `v/vt/vn` forms with vt/vn ignored); PLY ASCII + binary_little_endian
  (vertex x/y/z any scalar type, face index lists; other
  elements/properties skipped with correct stride accounting). PLY header
  admission caps the checked sum of all declared element rows at
  `MAX_PLY_TOTAL_ROWS = 100,000,000` and caps checked aggregate dispatch
  work at `MAX_PLY_DISPATCH_WORK = 400,000,000`, where one element row costs
  one visit plus one visit for each property declared on that row. A
  positive-count element must therefore declare at least one consuming
  property; a zero-count declaration may have none. Each list remains
  separately capped at `MAX_PLY_LIST_ITEMS = 1,024`, and every admitted list
  item must consume an ASCII token or the declared binary item stride. Every
  parser: element-capped (`MAX_ELEMENTS`), length-checked, non-finite
  coordinates refused, structured `IoError` — never a panic.
- **Quarantine** (`quarantine` module): `import_mesh` → `Quarantined
  { raw, source_receipt, defects }`. The census detects degenerate
  faces, duplicate faces, unreferenced vertices, and non-manifold-or-
  open surfaces — the latter by DIRECT EDGE COUNTING (every undirected
  edge of a watertight 2-manifold appears exactly twice) because the
  half-edge builder alone legally accepts open boundaries (a real trust
  gap the conformance suite caught during development). `promote` runs
  the fs-rep-mesh repair suite, re-censuses, and either yields
  `Evidence<Soup>` (exact numerics, receipt-chained provenance) plus the
  `trust: promoted` receipt JSON, or a `PromotionRefusal` with blocking
  defects, localized `fault_edges` (exact count and 3-D positions whenever
  topology blocks), ACTIONABLE fixes, and a `trust: refused` receipt.
  `promote_bodies` (bead `frankensim-a1etx`) extends quarantine promotion to
  multi-solid and touching-shell STL/OBJ/PLY files: a single closed shell
  delegates verbatim to `promote` (bit-identical output); separate shells and
  shells touching along resolvable even-valence edges decompose via
  `fs_rep_mesh::decompose_closed_shells` into independent watertight,
  vertex-manifold, outward-oriented `Evidence<Soup>` bodies with zero invented
  thermal/mechanical joints; unresolvable non-manifold or crossing edges refuse
  with exact `fault_edges` counts and 3-D endpoint positions.
  `census_with_policy`/`promote_with_policy` are the tolerance-aware path:
  callers declare a positive model tolerance, cancellation stride, and either
  an exhaustive raw triangle-pair budget or an evenly spaced deterministic
  sample. The report additionally counts unique small edges, sliver faces,
  gaps between distinct simple boundary loops, and non-adjacent intersecting
  triangle pairs. It records actual pair coverage and labels intersection
  results as an f64 filter without exact-predicate authority. Project profiles
  set a maximum accepted residual count per class and whether complete
  intersection coverage is mandatory. The typed promotion receipt retains the
  profile, every threshold, pre/post censuses, repair operations, per-class
  deltas, residuals, and an E08-facing diagnostic geometry-budget input.
  Residual slivers may therefore promote under an explicit scoping profile
  while a validation profile refuses the same geometry.
- **Retained supplier corpus** (`supplier_corpus` module, bead
  `f85xj.11.6`): a strict bounded TSV manifest binds each real STEP/STL/OBJ/PLY
  snapshot to normalized local path, BLAKE3 bytes, upstream Git commit/blob or
  versioned HTTPS snapshot/SHA-256 identity, redistribution record, proposed or
  human-locked quality tier, and expected clean/repair/refusal outcome.
  `run_supplier_corpus` executes the ordinary bounded import → quarantine →
  census/repair → promotion path and publishes one canonical full scorecard
  only after every case completes. Exact locked mismatches fail the lane;
  mismatches against proposed annotations are advisory and the unreviewed
  population keeps the lane fail-closed. `ImportScorecardMetrics` is the
  authority-aware program-metric projection: clean, repaired, and refused
  counts include only human-locked rows, so `reviewed` is their sole valid
  denominator. `summary_json` binds the exact manifest and full-scorecard
  identities while keeping whole-population diagnostics separate from those
  reviewed counts.
- **Persistent surface assignment** (`selection` module, bead
  `f85xj.6.3`): `resolve_mesh_assignments` consumes an already promoted
  finite triangle soup, a caller-supplied source-artifact identity hook and
  length-unit ID, optional importer/adapter named groups, ordered persistent
  subject tokens, explicit resource limits, and `Cx`. Named-group,
  half-space, axis-aligned-box, finite-cylinder, and nearest-to-datum
  selectors resolve without storing fragile mesh ordinals in the project.
  Geometric predicates require every triangle vertex to qualify, so simple
  facet subdivision cannot change a selection merely by moving a centroid.
  An explicit-face-set escape hatch exists only with
  `fragility_acknowledged=true`. Empty and unintended-overlap selections
  refuse with fixes. Success reports sorted unique face ordinals, surface
  area, bounds, and an enclosed volume only for a closed consistently
  oriented selected boundary. Its success-only receipt binds the exact-bit
  soup, named groups, requests, selector semantics, published faces, source
  hook, and unit ID; canonical JSON is rendered from the complete
  `AssignmentReport`, so a caller cannot pair a receipt with different
  assignments. L2 treats persistent tokens and the source hook as opaque: the
  L6 project adapter derives/checks `fs-scenario::EntityId`s and upgrades the
  source hook rather than introducing an upward L2 dependency.
- **Selector-anchored revision association** (`association` module, bead
  `f85xj.11.4`): `associate_mesh_assignments` compares two promoted soups and
  their complete assignment reports in one caller-declared proper rigid frame.
  Each selected surface receives an area/centroid/extent/orientation fingerprint
  plus an edge-subdivision-insensitive coarse topology signature (face
  components, boundary components/loops, non-manifold edges, orientation
  conflicts). Exact subjects take precedence and are never silently rebound.
  Exact selector + topology + stable-threshold agreement yields `STABLE` and
  auto-apply; a unique candidate within moved thresholds yields `MOVED` and a
  review proposal; tied candidates yield `AMBIGUOUS`; missing, over-threshold,
  or topology-changing assignments yield `LOST` and refuse migration. The
  region diff distinguishes unchanged, moved, deformed, topology-changed,
  removed, ambiguous, and added regions. Canonical JSON and deterministic
  Markdown are report artifacts consumable by the HELM-side `compare` path;
  L2 does not call CLI/report/ledger code.
- **Exports** (`export` + format modules): binary STL / OBJ / ASCII PLY
  (deterministic; for finite, nonempty soups with in-range triangle indices
  inside the corresponding reader envelopes, OBJ and PLY carry f64
  shortest-round-trip text that is exact on re-import); 3MF (minimal OPC ZIP
  with STORED entries, fixed
  timestamps for byte determinism); GLB (glTF 2.0 binary container,
  f32 positions + u32 indices, chunk-accounted); legacy-ASCII VTK
  unstructured grid with optional scalar point field.
- **Catalogs** (`catalog` module): CSV (strict RFC-4180 subset with quoted
  fields and `""` escapes, but without embedded record separators) and strict
  RFC 8259 JSON restricted to one
  array of flat objects with string/number values, validated against a
  sealed `Schema` admitted fallibly from `ColumnSpec`s (Text / bounded
  Number, required flags). Admission requires 1..=4096 columns by default,
  at most 256 UTF-8 bytes per canonical name and 64 KiB of aggregate name
  bytes, exact uniqueness, no leading/trailing `str::trim` whitespace, and
  finite ordered inclusive numeric bounds. Its versioned local FNV identity
  binds exact admission limits, declaration/validation order, column
  contracts, and lookup policies; it is replay evidence, not ledger authority.
  Required columns must be present, optional columns may be absent, and unknown
  document columns are preserved. CSV retains unknown names after header-trim
  normalization; JSON retains exact decoded key spelling. Document
  column/member order is immaterial for the common canonical-name subset.
  Duplicate or empty CSV headers after normalization refuse before row-map
  insertion. CSV parser v2 uses distinct unquoted, quoted, and after-closing-
  quote states: a quote may open only an empty field, only comma or record end
  may follow a closing quote, and every physical record (including empty or
  whitespace-only records) is retained for schema validation rather than
  silently skipped. LF and CRLF delimiters are equivalent; a bare carriage
  return is rejected at its absolute byte offset in every field state rather
  than retained as an ambiguous control character. A line break before a
  closing quote refuses as outside this bounded subset; this is not a full RFC
  4180 claim. `CatalogProjectionLimits` supplies a shared validation-visit,
  numeric-entry/key-byte, and logical-output envelope. `CatalogCsvLimits`
  composes it with input, row, per-record/aggregate-field, per-field, raw-header,
  and aggregate-decoded caps; `CatalogJsonLimits` composes the same projection
  limits with its JSON syntax caps. Joint cap arithmetic recognizes that a CSV
  header width plus the aggregate field envelope bounds CSV rows, while empty
  JSON objects can still consume the full row/validation envelope; numeric
  projection counts compose with each format's aggregate field/member cap.
  JSON strings implement every simple escape plus exact UTF-16 surrogate-pair
  decoding; raw controls, malformed/unknown escapes, duplicate decoded keys,
  non-RFC numbers, delimiter elision/trailing commas, nested values, and
  non-whitespace suffixes refuse at the first offending byte. `CatalogJsonLimits`
  makes input, row, per-object/aggregate member, per-string, per-number, and
  aggregate decoded-byte caps explicit; `parse_json` uses its documented
  default while `parse_json_with_limits` admits a caller-selected envelope.
  `parse_csv` similarly uses `CatalogCsvLimits::DEFAULT`, while
  `parse_csv_with_limits` admits an explicit composed envelope.
  `parse_csv_cancellable` and `parse_json_cancellable` require a caller-owned
  `fs_exec::Cx`, retain the same explicit format limits and input-identity hook,
  and refuse atomically with a stable stage/position when cancellation is
  observed. Legacy entry points remain source-compatible and explicitly bind
  `NotPolled` rather than implying a cancellation guarantee.
  Receipt-producing variants atomically return `CatalogRead`: the validated
  catalog plus a versioned `CatalogReadReceipt` binding fs-io and format/parser
  versions, sealed schema evidence, exact limits, consumed counters, the actual
  cancellation boundary (`NotPolled` or `CxPolled { explicit_poll_stride }`),
  and an explicit `validated-no-ledger-claim` authority state. `CatalogInputIdentity`
  accepts a caller-presented plain BLAKE3-256 exact-byte digest or explicit `Unavailable`;
  the reader retains but does not recompute the presented digest. It separately
  recomputes an FNV-1a exact-input replay fingerprint, and canonical receipt JSON
  labels both the strong-hook verification limitation and non-authority boundary
  in-band.
  Violations name the 1-based data row, column, offending text, and the
  expectation; missing header columns list what WAS found.
- **STEP structure** (`step` module): bounded, ASCII-only parsing of the
  ISO-10303-21 clear-text envelope, mandatory `FILE_DESCRIPTION`,
  `FILE_NAME`, and `FILE_SCHEMA` header records, simple and complex DATA
  instances, aggregates, typed parameters, strings, enumerations,
  numeric tokens, and forward references. Parsing rejects duplicate or
  dangling instance IDs after the whole DATA section is known. Canonical
  writing sorts instances by numeric ID, preserves parameter/component
  order, doubles string apostrophes, and revalidates caller-constructed
  documents before emitting bytes. `require_declared_schema` supplies an
  exact, case-insensitive declaration gate without treating a schema label
  as conformance evidence. The sealed `ParsedStep` keeps its immutable
  receipt from becoming stale; `StepStructureReceipt` records syntax/crate
  versions, exact admission limits, non-cryptographic source/canonical-layout
  FNV fingerprints, schemas, graph counts, and a strictly non-authoritative
  AP203/AP214 label hint. HELM must replace fingerprints with its
  collision-resistant artifact identity before authority-bearing use.
- **STEP tessellation handoff** (`step_import` module): accepts a materialized
  triangle soup only alongside the sealed `ParsedStep`, an explicit
  adapter name/version/configuration fingerprint, a declared
  tessellation-deviation certificate, one shared length-unit ID for coordinates,
  deviation, and sampling spacing, a positive sampling spacing, and `Cx`.
  It removes duplicate/degenerate faces and unreferenced vertices, may unify
  orientation, and then refuses every residual boundary, non-manifold edge,
  orientation conflict, or disconnected closed vertex link with a bounded
  deterministic defect prefix.
  Publication yields a sealed `StepImportOutcome`: `Evidence<TiledSdf>`, the
  exact repaired `Soup` admitted by the topology/SDF handoff, and a
  source-bound receipt that separately retains tessellation deviation,
  mesh-to-SDF numerical evidence, their outward-rounded combined estimate,
  repairs, quality counters, repaired mesh counts, and adapter identity.
  Higher-layer assignment must consume `repaired_soup()`, never reconstruct or
  reuse the pre-repair adapter tessellation.
- **Strict native STEP faceted decoding** (`step_faceted` module): materializes
  one caller-selected, root-reachable `FACETED_BREP -> CLOSED_SHELL -> (FACE |
  FACE_SURFACE) -> FACE_OUTER_BOUND -> POLY_LOOP -> CARTESIAN_POINT` closure.
  Plane-backed faces must resolve through `PLANE -> AXIS2_PLACEMENT_3D` to a
  3-D location and optional valid directions; the decoder checks triangle
  coplanarity and winding against `same_sense`. It admits exactly one triangular
  outer loop per face, preserves loop order except for explicit `.F.` bound
  reversal, canonicalizes EXPRESS `SET` face traversal by numeric instance ID,
  and passes the resulting soup into the existing topology/SDF handoff. A
  separate decoder receipt retains the exact admitted schema label, root/shell
  IDs, syntax and semantic fingerprints, face-profile counts, resource limits,
  decimal-to-f64 conversion, plane-consistency, and their combined estimated
  spatial deviation. This is bounded resource-entity decoding, not AP203/AP214
  conformance; callers supply the length unit because the admitted closure
  deliberately excludes representation context.
- **Strict native STEP faceted re-emission** (`step_faceted_export` module):
  accepts only an immutable decoded resource made entirely of bare `FACE`
  entities, assigns canonical dense IDs, emits the pinned triangular
  `FACETED_BREP` resource closure under its retained AP203/AP214 declaration,
  and binds caller-explicit `FILE_NAME` metadata. Coordinates use deterministic
  binary64 round-trip decimal spelling. Before publication the emitted bytes
  must pass the bounded syntax parser and native semantic decoder, with every
  coordinate bit and triangle index equal to the sealed source. The receipt
  retains caller metadata, both limit sets, the complete source decoder
  receipt, output syntax receipt, and output decoder receipt. This is a
  resource-level replay rung, not a NURBS re-fit or supplier-ready AP artifact.

## Invariants

1. **Round-trip fidelity per format for representable source soups within
   the documented reader envelopes**: when the source has at least one vertex
   and one triangle, every position coordinate is finite, and every triangle
   index is in range, OBJ and PLY re-import bitwise-identical f64 positions;
   STL agrees to f32 precision (documented lossy: positions only, welded by
   exact coordinate match with `-0.0` read as `0.0`, normals recomputed).
   Binary STL is f32 by format
   and widens to f64 exactly. ASCII STL coordinates are parsed as f64, so the
   file's decimal precision is kept rather than rounded to f32 (2026-09-30).
   f32 rounding turned the exactly coplanar facets of oblique (rotated)
   bodies into 1e-7-noisy point clouds, and the mesher then refused them on
   sliver dihedrals. The PLY statement additionally
   requires the emitted document to remain within the reader's documented
   aggregate and per-item envelopes; the infallible writer does not itself
   enforce these source or import preconditions.
2. **No import is trusted without promotion**: the census runs on every
   import; promotion refuses while blocking defects remain, and both
   outcomes emit ledger-ready receipt JSON with the source hash, parser
   version, defect census, and trust status.
3. **Hostile input never panics**: 13.5k byte-mutants, all truncation
   prefixes, and pure junk across all three formats produce structured
   results (CI-checked fuzz lane).
4. **Deterministic exports**: identical soups produce identical bytes
   (fixed ZIP timestamps, fixed chunk layout).
5. **Catalog schemas are admitted before use and errors teach**: raw column
   vectors cannot construct `Schema`. Admission deterministically refuses the
   first empty, non-canonical, over-limit, duplicate, non-finite, or inverted
   declaration. Equal finite numeric bounds are legal. Declaration order fixes
   validation-error priority and moves schema identity; document order does
   not. Value errors retain row + column + expectation and at most 96 UTF-8
   bytes of attacker-controlled cell text. CSV header aliases refuse before
   any row map can silently overwrite them.
6. **Catalog projection is shared and both readers are bounded**: CSV and JSON
   preflight checked rows-times-columns validation visits, numeric projection
   entries and cloned key bytes, and logical retained UTF-8 bytes under one
   `CatalogProjectionLimits`. Independent maxima are composed without assuming
   that JSON member limits bound empty-object validation work, and overflow
   refuses before row projection. CSV additionally bounds raw input, rows,
   fields per record, aggregate fields, individual decoded fields, raw decoded
   header bytes, and aggregate decoded bytes. JSON additionally skips only RFC
   8259's four ASCII whitespace bytes. Object/array commas and colons are
   explicit; the exact JSON number production is retained lexically until
   schema checking; decoded-key duplicates refuse rather than overwrite; all
   string escapes, including paired UTF-16 surrogates, decode exactly; lone
   surrogates and raw C0 bytes refuse. The default envelope is 64 MiB input,
   250,000 rows, 4,096 members per object, 1,000,000 members total, 1 MiB per
   decoded string, 256 bytes per number token, and 32 MiB aggregate decoded
   payload. Logical caps are checked before owned payload growth and fallible
   `try_reserve` is used where `Vec`/`String` expose it. `BTreeMap` has no
   fallible node reservation; its insertions occur only after structural and
   payload admission. Parsed maps move into `Catalog` without a second cloned
   row set. A success receipt records exact input bytes, published rows,
   CSV-fields/JSON-members, decoded bytes, validation visits, numeric entries,
   numeric key bytes, and logical output bytes. Failure returns no `CatalogRead`
   and therefore cannot leak a partial success receipt.
7. **Part-21 graph integrity**: instance IDs are positive and unique;
   forward references are permitted but every reference must resolve by
   end of DATA; mandatory header records occur exactly once and in the
   supported order.
8. **Part-21 resource bounds**: input/output bytes, tokens, instances,
   values, nesting, encoded strings, number tokens, identifiers,
   complex-instance components, and schema-count each have an explicit
   nonzero cap. Recursive nesting also has an implementation hard ceiling
   independent of caller configuration. Cap violations are `ResourceBound`,
   not partial parses.
9. **Canonical syntax, not canonical CAD**: Part-21 output has fixed
   whitespace/keyword casing and numeric-ID instance order. It never
   reorders parameters or complex components, whose schema meaning is
   unknown at this layer. Numeric lexical spelling remains identity-bearing:
   this is layout canonicalization, not schema-aware numeric normalization.
10. **No topology laundering at the STEP handoff**: repair is always invoked
    with a zero hole-fill budget. Residual leaks, non-manifoldness, orientation
    conflicts, vertex-link failures, and non-outward aggregate orientation
    refuse publication; localized diagnostics are bounded to 256 records and
    state when truncated. Success returns the exact post-repair soup paired
    with the receipt, so a higher layer cannot assign faces on a different
    pre-repair tessellation while citing the successful handoff.
11. **No deviation laundering**: declared deviation must be a finite, ordered,
    non-negative `Exact`, `Enclosure`, or `Estimate` band. It remains separate
    in the receipt, and its upper bound is added with outward rounding to the
    mesh-to-SDF upper bound. The combined result is always `Estimate`, never a
    stronger authority grade.
12. **Every semantic input moves provenance**: exact soup position bits and
    triangle indices are FNV-fingerprinted before and after repair. Output
    provenance also binds the Part-21 source/layout fingerprints, adapter
    identity, shared length-unit ID, target-spacing bits, complete deviation
    certificate, deterministic execution mode, repair result, and underlying
    mesh-to-SDF provenance. These 64-bit fingerprints are replay aids, not
    collision-resistant authority.
13. **STEP tessellation preprocessing is separately bounded**: one million
    vertices, one million triangles, a conservative 512 MiB auxiliary-memory
    admission estimate, and at most 256 retained localized defects. The
    receipt records these limits, crate versions, STEP-import semantics label,
    and tessellation-fingerprint domain.
14. **Native faceted traversal is explicit and closed**: callers select a
    positive `FACETED_BREP` root. Only its fixed-depth pinned entity closure is
    interpreted; every reachable instance must be simple, exact-arity, and the
    expected entity type. `FACE_SURFACE` geometry is restricted to `PLANE` with
    `AXIS2_PLACEMENT_3D`, a 3-D `CARTESIAN_POINT` location, and omitted or 3-D
    finite nonzero `DIRECTION` values. Unknown unrelated instances remain
    outside the claim.
15. **No implicit triangulation or welding**: every `POLY_LOOP` has exactly
    three unique point references. Shared point IDs become shared soup vertices;
    distinct IDs with equal coordinates remain distinct. Holes, extra bounds,
    non-triangular loops, reused bounds/loops, and complex reachable instances
    refuse instead of being guessed or repaired by the decoder.
16. **Canonical semantic materialization**: shell face references, point
    positions, and triangles are emitted in numeric instance-ID order. Shell
    `SET` permutation therefore preserves the soup and semantic fingerprint;
    source spelling remains separately fingerprinted. `.T.` preserves the
    `POLY_LOOP` order and `.F.` reverses it. Plane, placement, location,
    direction, and `same_sense` semantics also move the semantic fingerprint
    even when two closures materialize the same soup.
17. **Schema labels gate but do not certify**: the decoder admits one exact
    declaration, either `CONFIG_CONTROL_DESIGN` or `AUTOMOTIVE_DESIGN`. The
    declaration is recorded as provenance, never promoted into EXPRESS or
    application-protocol authority. Finite coordinate conversion and accepted
    point-to-plane residuals carry conservative `Estimate` bands. Plane-backed
    faces refuse non-coplanar vertices, numerically degenerate triangles,
    direction drift, and winding inconsistent with `same_sense`. The existing
    zero-hole-fill handoff remains the sole owner of its bounded edge-use, local
    vertex-link, and aggregate-orientation admission; neither receipt claims
    global shell connectedness, component nesting, or self-intersection
    certification.
18. **Decoder memory admission is portable and explicit**: the auxiliary cap
    covers checked logical element payloads for every simultaneously live
    decoder vector. Platform allocator rounding and container headers are not
    misrepresented as measured bytes; `try_reserve_exact` failure still returns
    a structured resource refusal.
19. **Faceted re-emission is sealed and self-replaying**: version 1 accepts only
    an existing native decoder result whose faces are all bare `FACE`; it
    refuses plane-backed inputs rather than discarding surface semantics.
    Dense point/loop/bound/face/shell/root IDs are checked for overflow, input
    coordinates and indices are re-admitted, and output cannot publish until
    bounded write-parse-decode replay returns bit-identical positions and exact
    triangle order. Source and output semantic fingerprints remain distinct
    because instance-ID normalization is an explicit transformation.
20. **Assignment is total over admitted finite tessellations**: source vertices
    and faces, named-group face ordinals, selector parameters, labels, request
    uniqueness, aggregate work, and publication storage are checked before a
    success receipt escapes. Geometric selectors use all-vertex containment;
    named and explicit lists must be unique and in range; an overlap is legal
    only when every participating assignment opts in. Retessellation may move
    local soup/assignment fingerprints and face counts while preserving the
    persistent subject and geometric statistics. A volume is published only
    when every selected undirected edge occurs exactly twice with opposite
    orientations.
21. **Extended import diagnostics are policy-bound, not certificates**:
    tolerance-relative small-edge/sliver/gap thresholds use the caller's
    declared geometry length unit. The shell-intersection phase spends at most
    its declared raw-pair budget, polls `Cx`, excludes indexed-adjacent pairs,
    and receipts exhaustive versus sampled coverage. Invalid indices and
    non-finite coordinates refuse before the existing repair suite can index
    them. Promotion provenance hashes the complete before/repair/after receipt;
    no residual list or threshold profile can be detached from the evidence.
22. **Association never guesses across identity or topology loss**: an exact
    subject is evaluated only against its exact target subject, even if another
    target looks geometrically closer. Fallback matching is permitted only
    when the exact subject is absent and a candidate agrees in selector
    semantics, coarse topology, and moved thresholds. Two candidates inside
    the receipted score gap are `AMBIGUOUS`, not tie-broken into authority.
    Targets reserved by any exact subject are excluded from fallback, and a
    target compatible with multiple source subjects makes every competing
    fallback ambiguous rather than allowing source-order double assignment.
    Only `STABLE` auto-applies. Rigid-frame validation rejects reflection,
    scale, non-finite coefficients, and excessive orthonormality residual.
    The exact source-soup and published-assignment FNV roots are recomputed
    before comparison, so index-compatible replacement geometry or mutated
    public rows cannot borrow an old receipt. Every mesh, face-reference,
    edge, and candidate bound is admitted before report publication.
23. **Proposed annotations never manufacture standing rates**: source tiers and
    expected outcomes have no pass/fail or dashboard authority until an
    identified human locks them at a positive annotation revision. Reviewed
    clean, repaired, and refused counts partition exactly the reviewed
    population; locked mismatches cannot exceed it. The retained compact
    summary carries both manifest and full-scorecard BLAKE3 identities, and a
    sibling-free consumer must reject it when the live manifest identity moves.
    Duplicate source paths, case IDs, or retained byte identities refuse
    manifest admission rather than inflating the population.
24. **PLY dispatch work is admitted from the complete header**: only after all
    element/property relationships are assembled does the reader checked-add
    total rows and `count * (1 + property_count)` dispatch work. Aggregate
    arithmetic overflow and either cap crossing return `ResourceBound` before
    body iteration. Positive-count propertyless elements return `Unsupported`
    before body iteration, while zero-count propertyless declarations remain
    legal. Unknown scalar and list properties with real input stride are
    consumed in declared element order without being reinterpreted as face
    indices.

## Error model

`SchemaDefinitionRefusal` is the separate typed pre-document refusal for empty,
ambiguous, over-limit, or numerically invalid schema declarations. `IoError`:
`Malformed { at, what }`, `Unsupported`, `ResourceBound`, `Schema { row,
column, what }`. Catalog-JSON syntax errors and CSV lexical/parser-v2 structural
errors use absolute input-byte offsets; CSV resource refusals use record
positions; common projection refusals name the operation dimension and declared
limit. PLY aggregate row and dispatch-work cap diagnostics report the exact
computed count and public cap; checked-arithmetic failures name the overflowed
dimension. A positive-count propertyless PLY element is `Unsupported`, not a
partial body parse. Catalog resource refusals remain deterministic.
Receipt-producing APIs use the same refusal variants and are success-only; the
receipt's authority and no-claim fields are not substitutes for an error
receipt.
`PromotionRefusal` carries blocking defects + fixes + the refused receipt.
`CensusRefusal` distinguishes invalid policy from `Cx` cancellation;
`ImportPromotionError` distinguishes those pre-publication failures from a
completed threshold refusal. The STEP syntax kernel uses
`Malformed` for grammar/graph failures, `Unsupported` for binary literals and
raw bytes over 127, and `ResourceBound` for every declared
limit. `StepImportRefusal` separates raw admission, localized mesh integrity,
preprocessing resource admission, SDF build/cancellation, and evidence-
composition failures; each variant keeps the source fingerprint and later-
stage variants keep repair receipts. `StepFacetedRefusal` separately reports
schema-gate, root-reachable entity, decoder-resource, and cancellation refusals
with the source fingerprint plus exact instance relationship or decoder stage.
`StepFacetedImportRefusal` preserves whether refusal happened during native
materialization or the downstream topology/SDF handoff; a downstream refusal
retains the successful decoder receipt and selected-root provenance.
`StepFacetedExportRefusal` separately names source admission, checked
construction/allocation bounds, cancellation, nested syntax write/parse,
nested semantic replay, and first exact-geometry replay mismatch.
`AssignmentRefusal` always carries a stable code, diagnosis, and non-empty fix.
It distinguishes malformed soup/selector/label inputs, unknown or malformed
named groups, unacknowledged fragile ordinals, empty selections, unintended
overlap, resource/allocation refusal, non-deterministic execution, numeric
overflow, and cancellation. No partial `AssignmentReport` or
`AssignmentReceipt` is returned on failure.
`AssociationRefusal` likewise carries a stable code, diagnosis, and fix. It
separates invalid policy/frame/unit inputs, malformed report-to-soup
references, duplicate subjects, topology-work/candidate/allocation bounds,
numeric overflow, non-deterministic execution, and cancellation. No partial
`AssociationReport` or success receipt escapes.

## Determinism class

**D0**: fixed parse/emit orders, deterministic welds/topology sorts, no ambient
state. Catalog JSON preserves row order and retained number spelling while its
`BTreeMap` rows canonicalize decoded key order; equivalent raw/escaped Unicode
spellings and insignificant-whitespace rewrites therefore produce equal rows.
Catalog schema identity uses a versioned canonical FNV-1a byte stream over
limits, policies, ordered names, required flags, kind tags, and exact f64 bound
bits. Identical admission retries are stable; this local fingerprint is not a
collision-resistant authority identifier.
Catalog read receipt JSON has fixed field order and lowercase digest spelling;
identical format, input-identity hook, schema, limits, input, and successful
counters yield byte-identical JSON. Format, parser version, limits, schema,
presented input identity, and recomputed local input fingerprint remain
explicit sensitivity dimensions.
Native faceted decoding sorts schema-defined `SET` members and materializes
points/faces by numeric instance ID. The STEP tessellation handoff rejects
`ExecMode::Fast`; its receipt and provenance explicitly bind deterministic mode.
Strict faceted re-emission uses dense IDs and source decoder order, fixed header
fields plus exact caller metadata, and deterministic round-trip decimal
spelling. Identical sealed source, metadata, and limits produce identical bytes
and nested receipts on one target.
Mesh assignment sorts every selected face list, validates group names through a
canonical name index, visits requests in declared order, and fingerprints exact
floating-point bits and face ordinals with a versioned local FNV stream.
Identical soup, groups, requests, limits, and caller hooks produce identical
assignments and receipt JSON on one target. These 64-bit roots are replay aids,
not collision-resistant authority.
Extended import reports sort finding classes, boundary components, sampled pair
positions, repair operations, and class deltas deterministically. Identical
soup bits, census/promotion policy, and deterministic `Cx` state yield identical
reports and receipt JSON on one target.
Association preserves source assignment order, sorts fallback candidates by
total normalized score then subject, sorts ambiguous names and added subjects,
and fingerprints canonical typed output. Identical soups, assignment reports,
frame, policy, and deterministic `Cx` state yield identical decisions and
JSON/Markdown on one target. Face count and exact local FNV roots remain
provenance-sensitive under re-tessellation; association authority comes from
receipted tolerance comparisons, not equality of those roots.
Supplier-corpus manifests preserve required case-ID order, and every scorecard
row follows manifest order. Finding classes are sorted, receipt JSON is
canonical, and the domain-separated manifest, full-scorecard, and compact
summary identities move with their governed inputs. Identical retained bytes,
manifest, standing policy, and deterministic `Cx` yield byte-identical full and
compact scorecards.

## Cancellation behavior

Legacy mesh parsers are single-pass and element-capped. The catalog CSV and JSON
readers are single-pass state machines under explicit syntax, decoded-payload,
validation-work, and projection/output caps; schema validation then walks the
admitted rows. Their cancellable entry points poll a caller-supplied `Cx` at
entry and final publication, at no more than 4096 explicit parser, projection,
line-scan, and input-fingerprint work units, and immediately before the owned
field-index, row, member, string, and number growth/publication boundaries
represented by stable refusal stages. Cancellation publishes neither a partial
`Catalog` nor a success receipt, and a fresh uncancelled retry is deterministic.
The legacy entry points
have no `Cx` and their receipts say `NotPolled`. Allocator calls, `BTreeMap`
internals and comparisons, and standard-library floating-point parsing remain
separately cap-bounded but internally unpolled, so this slice does not claim
latency inside those opaque calls. The STEP
kernel is deliberately multi-pass (parse, shape/graph validation,
canonical-layout serialization) and cap-bounded, but it has no `Cx` and
makes no cancellation-latency claim. Native faceted decoding polls at entry,
publication, duplicate/deduplication scans, and every 4096 indexed instances,
faces, and points. Sorting is a deterministic sequence of at-most-4096-element
local sorts followed by a cancellable k-way merge, so no million-record
standard-library sort becomes an unpolled region. The identified tessellation
handoff polls `Cx`
at entry, around cap-bounded library calls, and every 4096 records in its owned
validation, fingerprint, vertex-compaction, edge-localization, and vertex-link
passes before forwarding the same `Cx` to mesh-to-SDF sampling. Cancellation is
reported as `StepImportRefusal::SdfBuild`. The existing `repair`, topology-sort,
and `MeshChart` construction calls have no internal poll, so this subset makes
no sub-call latency claim for those separately bounded stages.
Strict faceted re-emission polls at entry/publication, every 4096 points and
faces during owned graph construction, and around the bounded syntax writer,
parser, and semantic decoder. The syntax subcalls have no internal `Cx`, so the
re-emitter makes no sub-call latency claim inside those separately capped
operations.
Mesh assignment requires deterministic `Cx`, polls at entry and publication and
at most every 4096 vertices, faces, named groups, requests, predicate tests,
distance evaluations, statistics rows, overlap records, and
source/group/request/selector/output-fingerprint records.
Cancellation atomically returns `mesh-assignment-cancelled`; it publishes no
assignment or success receipt. Bounded standard-library sorts and floating-point
square roots have no internal poll.
The tolerance-aware census polls `Cx` at entry/publication and at the declared
stride through owned feature, boundary-loop, gap, and intersection loops. The
intersection budget counts raw pair visits, including adjacency skips, so an
all-shared-vertex soup cannot evade the cost cap. The legacy basic census and
the existing `fs-rep-mesh::repair` call have no internal `Cx`; policy promotion
polls immediately around repair but claims no cancellation latency inside it.
Association requires deterministic `Cx`, polls at entry/publication and at its
declared stride (bounded by 4096) through subject, face, edge-run, boundary,
candidate, addition, and output-fingerprint loops. Cancellation atomically
returns `mesh-association-cancelled` and publishes no report. Standard-library
sorts, binary searches, allocation internals, floating-point square roots, and
short disjoint-set walks are separately cap-bounded but have no internal poll.
Supplier-corpus execution polls the caller's `Cx` at scorecard entry, every
case boundary, inside owned STEP materialization/import loops, and immediately
before publication. Cancellation returns `CorpusRunError::Cancelled` and
publishes neither a partial full scorecard nor a compact summary.
PLY parsing has no `Cx`: its complete header pre-admits aggregate row/property
dispatch work, and every list has a separate 1,024-item/input-stride bound, but
the reader makes no cancellation-latency claim within those admitted loops.

## Unsafe boundary

Zero `unsafe`.

## Feature flags

None.

## Conformance tests

`tests/conformance.rs` (canonical fs-obs `ConformanceCase` aggregate outcomes,
suite `fs-io/conformance`): io-001 STL/OBJ/PLY round trips (exact where the
format allows) +
deterministic bytes + ASCII STL fixture; io-002 the defect zoo
(duplicate/degenerate/hole/unreferenced) censused, repaired, promoted
with receipts — and an over-budget hole REFUSED with actionable fixes
and a refused receipt; io-003 13.5k mutants + truncations + junk with
zero panics; io-004 PLY face-list integer validation; io-004a positive-count
propertyless refusal with zero-count preservation; io-004b exact aggregate
row/dispatch boundaries in ASCII and binary; io-004c data-consuming unknown
scalar/list elements in both encodings; io-005 AISC-flavored
CSV plus strict/bounded JSON catalogs, quoting/Unicode-surrogate decoding,
syntax-refusal offsets, a resource refusal, and the teaching-error battery;
io-006 3MF ZIP
structure (EOCD, entry count, model XML), GLB chunk accounting, VTK section
counts. Reaching an aggregate outcome means its preceding checks passed;
pre-verdict assertions and parser `expect` failures remain ordinary Rust test
diagnostics and therefore do not emit a failed aggregate record. `io-003`
records its exact input seed (`0x10_0003`) for mutation-stream replay; the other
eight outcomes use deterministic seed zero. The suite has no concurrent
aggregate case, so these records make no scheduler-replay claim. Existing
promotion-receipt and fuzz-measurement data use validated fs-obs `Custom`
companions, not canonical aggregate outcomes; the fuzz companion also retains
the mutation-stream seed. Catalog module G0/G3/G5 unit matrices additionally cover
schema count/name/aggregate-name boundaries; empty, trim-alias, and duplicate
names; NaN, infinite, equal, inverted, and extreme finite bounds; stable and
policy-sensitive schema identity; strict CSV lexical states and first-offender
offsets; preservation of empty/whitespace records; LF/CRLF parity; normalized
duplicate CSV headers; optional
and unknown-column parity across CSV/JSON; document-column permutation; bounded
value-error witnesses; exact common CSV/JSON projection boundaries; every CSV
input/row/field/header/decoded boundary; checked operation-overflow refusal;
quoted-CSV equivalence; exact CSV/JSON consumed counters; success-only receipt
publication; source-identity and format sensitivity; byte-stable receipt JSON;
explicit identity-unavailable and no-ledger-claim states; all raw C0 bytes; all
one-byte unknown ASCII escapes;
malformed/lone surrogate forms with exact offsets; valid and invalid number
productions; comma/colon and
decoded-duplicate-key cases, semantic-preserving whitespace/member/escape
rewrites, every proper truncation prefix, exact accept/refuse boundaries for
every limit dimension, and every ASCII document suffix.

`tests/step.rs` (G0/G3): forward-reference and complex-entity parsing,
canonical permutation-invariant DATA ordering, doubled-apostrophe string
round trip, AP-family hint/receipt binding, duplicate and dangling
reference refusal, malformed/truncated envelope/comment/string/value
refusal, mandatory-header shape checks, strict uppercase keywords, exact
typed-parameter arity, explicit resource/hard-depth-cap refusal, and
writer-side revalidation of caller-constructed invalid graphs.

`tests/step_import.rs` (G0/G3/G4): sealed source/adapter/error receipt
composition on a closed fixture; deterministic leak and non-manifold
localization; no-hole-fill repair behavior; hostile admission cases; retained
duplicate/degenerate/unreferenced repair receipts; repair-exhausted audit
retention; closed disconnected vertex-link refusal; pre-requested cancellation;
outward-rounding overflow refusal; and fast-mode refusal. Differential fixtures
require changed soup bits or deviation claims to move output provenance.
Success fixtures additionally prove that the returned repaired soup cardinality
matches the receipt and differs from dirty source cardinality when repair
removed faces or vertices.

`tests/step_faceted.rs` (G0/G3/G4): unsorted tetrahedron closure and canonical
soup materialization; bound-orientation reversal; shell-`SET` permutation
invariance; exact supported and refused schema declarations; plane-backed
`FACE_SURFACE` equivalence, default-axis handling, `same_sense` reversal, and
plane-provenance binding; non-coplanar, misoriented, parallel-direction,
short-direction, non-triangular, duplicate-point, non-finite-coordinate,
vertex-cap, and auxiliary-memory refusals plus the independent triangle cap;
pre-requested cancellation; and proof that the native bridge reaches the
existing topology quarantine rather than laundering an open shell.

`tests/step_faceted_export.rs` (G0/G3/G4/G5): exact finite-coordinate and
triangle replay through dense-ID export/write/parse/decode; negative-zero and
nontrivial binary64 decimal preservation; nested receipt and AP203/AP214
profile binding; byte-identical repeated export; canonical apostrophe escaping;
syntax-instance and semantic-vertex bound refusals; invalid metadata refusal;
plane-semantic-loss refusal; and pre-requested cancellation.

`tests/selection.rs` (G0/G3/G4): named-group, half-space, box, finite-cylinder,
nearest-datum, and acknowledged-explicit selectors; exact area/bounds and
closed-boundary volume statistics; one-line receipt/no-claim rendering;
translation and facet-subdivision metamorphisms that preserve persistent
subject resolution and area while moving source provenance; intended and
unintended overlap; empty-selection and fragility-acknowledgement refusals;
derived-threshold overflow and non-normalizable-axis refusals; explicit
publication-cap admission; pre-requested cancellation; and exact predicate-work
admission.

`tests/quarantine_extended.rs` (G0/G3/G4): clean mesh; isolated small-edge,
sliver, near-loop-gap, crossing-face, and coplanar-overlap fixtures;
deterministic sampled coverage; a raw-pair budget drill whose 128 mutually
adjacent faces cannot evade the three-visit cap; pre-requested cancellation;
invalid-index/non-finite pre-repair refusal and caller-string escaping;
residual-sliver promotion/refusal under distinct receipted profiles;
complete-coverage enforcement; and repair-operation/class-delta receipt
retention.

`tests/association.rs` (G0/G3/G4): stable re-tessellation despite changed face
count/local fingerprint; a receipted proper rigid frame; distinct moved,
deformed, and topology-changed verdicts; equal-candidate ambiguity that refuses
rather than guesses; unique selector-anchored fallback that remains a proposal;
receipt-to-soup and receipt-to-row rebinding refusals; many-source/one-target
fallback ambiguity; canonical JSON/Markdown artifacts; unit/frame/resource
refusals; and pre-requested cancellation.

`tests/supplier_corpus.rs` plus module tests (G0/G2/G4/G5): strict review and
upstream-identity schemas; duplicate-byte population refusal; real retained
source BLAKE3 agreement; STEP/mesh and four-tier coverage; a seeded parser fault
that becomes a locked annotation mismatch; proposed rows excluded from reviewed
rate counts; cancellation with no partial publication; and byte-identical
double-run full/compact scorecards over the retained population.

## PLY element order (bead wqd.25.1)

Element order is the header's to define: faces may legally precede
vertices. Parsing collects triangulated faces as pending records
(structural checks and the 1024-item list cap and triangle cap apply
immediately); index RANGE validation runs once, after every element is
consumed, against the final vertex count — with the exact offending
triangle ordinal in the diagnostic. Vertex-first and face-first files
import identically in both ASCII and binary (conformance-tested).

## No-claim boundaries

- **Full native STEP CAD semantics remain STAGED**: the syntax kernel does not
  load an EXPRESS schema or authorize AP203/AP214 conformance.
  `StepProfileHint` is label recognition only. The strict faceted decoder derives
  a triangle soup from one bounded resource closure, but does not
  interpret products, assemblies, shape-representation linkage, units/context,
  AP global rules, non-planar surfaces, voids, or general B-rep topology.
  Plane-backed `FACE_SURFACE` support proves only the pinned `PLANE`, placement,
  direction, coplanarity, and winding relationships. It does not parse or
  certify `FACETED_BREP_SHAPE_REPRESENTATION`, product/context correspondence,
  or the application protocol's global rules. External handoff adapters remain
  responsible for any semantics outside this native closure.
- **STEP-derived SDF authority is Estimate only**: the handoff does not certify
  component nesting, self-intersection freedom, generalized-winding sign, or
  full semantic correspondence between arbitrary Part-21 records and a
  tessellation. The native decoder claims correspondence only for its selected
  admitted closure and records decimal-to-f64 conversion plus accepted
  plane-consistency residual as an estimate.
  The strict re-emitter writes only its already-decoded bare triangular
  resource closure; it does not fit NURBS, establish an AP-conformant
  topological solid/product, compose a source SDF deviation bound, or establish
  manufacturing predicates.
- **Part-21 binary literals are refused**, and so is a source byte over 127.
  Encoded letters (`\\`, `\X\B5`, `\X2\2126\X0\`, `\X4\...\X0\` and `\S\5`)
  are read, and the writer encodes every letter that is not ASCII. `\S\` takes
  its letters from ISO 8859-1; another alphabet (`\PB\` to `\PI\`) is refused.
- **Keywords/enumerations are strict uppercase Part-21 tokens**. Schema
  declaration admission may compare ASCII case-insensitively only because
  it operates on string payloads, not grammar keywords.
- **IGES and IFC are STAGED, not promised**; their quarantine paths have
  not shipped.
- **OBJ vt/vn and materials are dropped** (documented lossy subset);
  PLY color/normal properties are skipped, not preserved.
- **PLY binary_big_endian is refused** (structured `Unsupported`).
- **PLY aggregate dispatch work is a structural work bound, not a complete
  byte, allocation, or latency receipt.** It counts element-row loop entries
  and property dispatches derived from the complete header. List-item reads are
  bounded separately to 1,024 per list and require corresponding input tokens
  or bytes, but are not charged again to the header-derived dispatch counter.
  Unknown properties are consumed for layout only: their values are not
  retained, given geometry meaning, or exhaustively type-normalized.
- **3MF/GLB are WRITE-ONLY** (import of container formats is follow-up);
  the 3MF is the minimal core-spec package, no extensions.
- **VTK export is legacy-ASCII**, one optional scalar field; XML VTK and
  vector/tensor fields land with fs-viz interop needs.
- **The basic census's manifoldness check is combinatorial** (edge counts +
  half-edge build). The extended census adds a deterministic f64 triangle
  intersection filter, but explicitly does not certify self-intersection
  freedom: indexed-adjacent pairs are excluded, f64 predicates are not exact,
  and a sampled/incomplete pass is only diagnostic evidence. Exact
  self-intersection certification remains validity-certificates work.
- **Supplier-corpus rates describe only the retained population.** Source
  provenance and independent annotation authority prevent self-authored fixture
  grading, but they do not establish a universal supplier-CAD success
  probability, market representativeness, CAD semantic fidelity, or complete
  self-intersection freedom. A compact summary with zero reviewed rows
  authorizes `NO-DATA`, not `0%`; the whole-population three-way verdict
  distribution remains diagnostic until human review locks its denominator.
- **Receipts hash with FNV-1a**; HELM upgrades to the BLAKE3-class
  content address when writing the `imports` row (same field, stated in
  the receipt schema).
- **Assignment classifies only the supplied finite tessellation**. Named groups
  are trusted only as caller-supplied importer/adapter mappings; geometric
  predicates establish no between-facet or continuum coverage; area and
  closed-boundary volume are deterministic sanity statistics, not topology,
  self-intersection, CAD-semantic, or physical-sameness certificates.
  Persistent subject and source-artifact identities are retained as opaque
  hooks and are not authenticated or derived in L2.
- **Association is not persistent topological naming**. Its subject/source
  identities and source-to-target frame are caller-presented, its topology
  signature is coarse, its geometric moments are f64 diagnostics, and its FNV
  roots are not collision-resistant. Adversarial topology changes, symmetric
  features, selector drift, independently moving subassemblies, and
  between-facet/continuum correspondence require explicit review or a stronger
  CAD/kernel authority. `STABLE` proves only agreement of the supplied finite
  tessellations under the declared policy.
- **Catalog operation promotion is still incomplete**: the sealed schema,
  duplicate-header gate, shared projection envelope, and bounded CSV/JSON
  syntax paths remove the known unchecked work/payload dimensions. The
  success-only operation receipt now binds a caller-presented input identity,
  parser/receipt versions, exact limits and consumed counters, schema evidence,
  a recomputed non-cryptographic input replay fingerprint, and result/no-claim
  status. The collision-resistant digest hook is deliberately not recomputed;
  cancellable CSV/JSON entry points now poll `Cx` across owned long loops,
  growth boundaries, input fingerprinting, and final publication, while legacy
  receipts remain explicitly `NotPolled`. There is still no deterministic
  allocation-failure injection; allocator metadata and `BTreeMap` node
  allocation remain unmeasured, and opaque allocator/map/float-parser calls
  have no internal cancellation-latency claim. No source-custody, complete
  live-byte, or ledger-promotion claim is made until those proof-pending
  portions of `frankensim-svlo8` land.

## Tabular component-power ingestion (`power_table` module, bead f85xj.11.7)

`parse_power_table` turns a declared component-power table into rows in WATTS
plus a quarantine receipt. `fs-conduction` deliberately takes no `fs-io`
dependency — file parsing is a quarantine concern, not a physics one — so this
module supplies the rows that `ComponentPower::new` consumes.

Four decisions are load-bearing.

**The unit is declared, checked, and recorded.** A `#power-unit:` directive is
mandatory and drawn from a closed set (`W`, `mW`, `kW`); an absent, repeated,
or unrecognized declaration REFUSES. A die table in milliwatts is ordinary, and
inferring watts from a column header is a silent factor-of-1000 error. The
declared unit and the exact applied factor are both recorded in the receipt, so
the conversion is auditable rather than invisible. Half widths and the declared
total convert with the same factor as the values they bound.

**Refusals carry the physical line AND the data-row ordinal.** The catalog
reader reports a record ordinal with the header excluded; a human editing a
spreadsheet export needs the line. Directive, comment and blank lines all
advance the line counter, and a duplicate component names the line of the
FIRST occurrence so the fix is obvious.

**The parser resolves nothing to geometry.** It produces names and watts.
Binding a name to a vertex set belongs to the scenario layer that owns
persistent entity identity; a parser that resolved names would need a mesh.

**The parser does not audit the total.** A declared total is carried through
verbatim, even when it disagrees with its rows, because `PowerMap` already owns
the balance refusal and a second implementation would drift from it. A
malformed or negative total IS a parse fault; a disagreeing one is not.

The tabular reading itself reuses `catalog::Schema`, so column typing, ranges,
budgets and quoting are the crate's existing hardened path rather than a second
CSV parser.

The composition is proven downstream rather than asserted here.
`fs-conduction/tests/power_table_e2e.rs` reads a tracked budget export FROM
DISK, lowers it through an explicit name-to-region catalog into a `PowerMap`,
and solves; it pins the exact delivered-equals-declared identity, the refusal
that a disagreeing total is `PowerMap`'s and not the parser's, and the refusal
that an unplaced component cannot be skipped. `fs-io` is a DEV-dependency of
that crate only, so the production graph stays free of the importer. The same
test measures what the unit directive prevents: identical digits declared `mW`
instead of `W` solve to a temperature rise smaller by exactly 1000, because
`fs-conduction` reads no dimension (`COMPONENT_POWER_DIMS` exists and is
consumed nowhere).

Determinism: parsing is a pure function of the input bytes. The receipt binds
`fnv1a64` of the exact source, so a single changed digit is a different source
even when the parsed values are unchanged.

No-claim boundaries:

- Ingesting a file does not validate its contents. A parsed power table is a
  caller declaration with quarantine provenance, exactly like the mesh import
  path: it says the bytes were well-formed and the declared unit was applied,
  never that the watts are real.
- A declared unit is a claim by the file's author. The module checks that the
  claim is expressible and applies it exactly; it cannot detect a table that
  declares `W` and contains milliwatt numbers.
- Admitting rows makes no statement about whether they balance, cover the
  design, or bind to anything. The balance refusal is `PowerMap`'s, and the
  name-to-region resolution is the scenario layer's.

## Second-order Gmsh solids (`gmsh` module, IRP M1.3-W4)

- ASCII MSH 2.x and 4.1 (gmsh's default) bodies are both read. A 4.1 element
  gets the 2.2 tag pair `[first physical tag of its entity, entity tag]`, so
  both files of one mesh parse to the same elements (pinned on a real gmsh
  4.1 fixture). Binary files and other versions refuse with
  `IoError::Unsupported`. Block counts that do not add up, and a file cut
  short, are `IoError::Malformed`. Before this, a 4.1 file parsed to an empty
  mesh without refusing.
- MSH 2.2 element ids 11 (TET10), 17 (HEX20) and 12 (HEX27) parse with their
  node counts; every other unlisted id refuses with `IoError::Unsupported`, and
  a record with too few nodes is `IoError::Malformed`.
- `GmshElement::node_ids` keeps Gmsh's local order. `GmshElementType::canonical_permutation`
  (and `GmshElement::canonical_node_ids`) map it onto the M1.3-W1a TET10 order
  (`fs_solid::linear3::tet10::TET10_EDGES`) and the M1.3-W1b HEX20/HEX27 order
  (`fs_mesh::structured_hex`). Types without a canonical solid order return
  `None`/`Unsupported`; nothing is guessed.
- `write_gmsh_msh2` prints coordinates as the shortest decimal that parses back
  to the same `f64`: parse(write(m)) reproduces every coordinate bit, and
  rewriting a parsed canonical file reproduces it byte for byte.
- Pinned by `tests/gmsh_high_order.rs`: bitwise round trip, midside/face/body
  nodes at their affine reference positions within 1e-12 (with a negative
  control on the raw Gmsh order), refusals, and node/element/byte caps at cap
  and cap+1.
- `promote_gmsh_solid` takes a quarantined Gmsh mesh out of quarantine. The
  declaration must supply a length unit (Gmsh files carry none) and a
  `ReferenceState`; a missing one refuses. The mesh must hold one canonical
  solid family. The output is in canonical local order, in metres, holding
  only referenced nodes. A prism or pyramid, a second volume family, an
  unknown or repeated node and a duplicate node id refuse. Lower-dimensional
  elements are counted in the receipt and not carried over. Jacobian
  admission belongs to the assembling element.
- Adapter route (ADPT-2026-07). `tests/fixtures/gmsh` holds a block with a
  through-hole made offline by `make_holed_block.py` (gmsh 4.15.2 Python
  wheel, OpenCASCADE 7.8): a TET10 `.msh`, the STEP solid, its triangle
  tessellation and a key=value receipt (tool, version, settings
  fingerprints, sizes, volumes). The STEP file is stock OCC 7.8 output with
  its header unchanged (FILE_NAME first, recorded in the receipt).
  `parse_step` reads the three header entities in any order, each exactly
  once (`tests/step.rs::step_header_records_in_any_order_each_exactly_once`).
  Adapter output has Estimate authority and is never a build dependency.
  `g1_imported_mesh_promotes_and_assembles` checks two things. First, TET10
  assembly reproduces the adapter's curved volumes (gmsh's own Jacobians on
  an exact rule) within 1e-12. Second, its corner dihedral census matches
  within 1e-9 deg. `step_import.rs::g1_step_tessellation_reaches_volume_mesh`
  takes the identified tessellation through `import_step_tessellation`,
  `admit_representation` (closed solid, millimetres, reference state) and
  `fs_mesh::solid_parts::imported_solid` to an audited volume mesh, within
  1e-12 of the tessellation volume. A leak and a non-manifold fin refuse at
  import and as a PLC.

### Phase E7 CAD/STEP Interchange Release Gate (`e7.cad_step`, `frankensim-ext-cad-step-interchange-8uxb`)

`crates/fs-io/tests/cad_step_interchange_e7.rs` and
`tests/e2e/new_domains/contributions/8uxb/e7.toml` register the `e7.cad_step`
release gate over `parse_step`, `decode_faceted_brep_with_limits`,
`import_step_tessellation`, and `export_decoded_faceted_brep`:
- quarantined AP203 `FACETED_BREP` decode -> `TiledSdf` conversion with honest
  `NumericalKind::Estimate` authority, outward-rounded combined error bound,
  explicit `sign_confidence: "uncertified"`, interior/exterior SDF separation,
  and provenance sensitivity;
- deterministic pure-Rust STEP re-export and re-import verifying bit-for-bit
  identical IEEE-754 vertex coordinates, identical triangles, and `0.0`
  round-trip SDF discrepancy;
- bitwise BLAKE3 replay and 6/6 hostile typed refusals (localized leaky-solid
  `BoundaryEdge` without concealed hole-fill, non-manifold edge, `Fast` mode,
  export vertex cap, control characters in metadata, and cooperative cancellation).
Smooth NURBS re-fit export and Betti-number topology-optimization fixtures
remain explicitly outside this `FACETED_BREP` round-trip gate.

### Native Pure-Rust STEP AP203/AP214/AP242 `ADVANCED_BREP` Interchange & Supplier Export (`step_brep`, `frankensim-ext-cad-step-interchange-8uxb`)

`crates/fs-io/src/step_brep.rs` and `crates/fs-io/tests/step_brep.rs` provide the
pure-Rust (`#![forbid(unsafe_code)]`, zero OpenCASCADE/FFI) CAD B-rep import,
NURBS/topology-preserving SDF re-fit export, and supplier manufacturability lane:

- **Native STEP `ADVANCED_BREP` decode & crack-free tessellation (`decode_step_brep`,
  `tessellate_step_brep`, `import_step_brep_to_sdf`):** decodes `MANIFOLD_SOLID_BREP` ->
  `CLOSED_SHELL` -> `ADVANCED_FACE` (`PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`,
  `SPHERICAL_SURFACE`, `TOROIDAL_SURFACE`, `B_SPLINE_SURFACE_WITH_KNOTS`, complex
  `RATIONAL_B_SPLINE_SURFACE`) and `EDGE_CURVE` (`LINE`, `CIRCLE`, `ELLIPSE`,
  `B_SPLINE_CURVE_WITH_KNOTS`, complex `RATIONAL_B_SPLINE_CURVE`, unwrapping
  `SURFACE_CURVE`/`SEAM_CURVE`) with automatic `LENGTH_UNIT` (`SI_UNIT` mm/cm/m/um and
  `CONVERSION_BASED_UNIT` inch/foot) scaling to SI metres. Shared edge discretization
  ensures zero seam cracks across adjacent faces, routes directly through
  `import_step_tessellation` (preserving quarantine, localized leak refusal, and
  `NumericalKind::Estimate` honesty), and validates against the stock OpenCASCADE 7.8
  `holed_block.step` fixture (matching `2077.8053 mm^3` and Betti numbers `[1, 2, 1]`).
  Plane triangles include the largest normal offset of their vertices.
  Cylinders and cones bounded by two circular rings use the angular span of
  each triangle, including cross-ring diagonals, plus the radial residual.
  Every other cylinder, cone, sphere and torus face, and a pair of rings that
  misses the tolerance, is cut into triangles inside its own outline and split
  until each triangle's bound meets `chord_tol_m` (`step_brep/round_face.rs`):
  the distance from the centre on a sphere, elsewhere the second-order
  remainder over the triangle's box in the surface coordinates plus the
  distance of its corners from the surface. Its edges are shared with the next
  face, so they are sampled at a quarter of the tolerance. A face that needs
  finer edges asks for them, and the solid is meshed again. A cylinder or cone face
  between two edges along one chord has no width: it adds no triangle and is
  charged half the tolerance. A face that cannot
  be meshed refuses at stage `round_face` with its number and kind.
  For open C1 unit-weight spline patches with four rectangular line or spline
  trims, derivative control nets bound interpolation over every grid cell.
  With normalized parameters and `n` subdivisions, the chord charge is at most
  `(Muu + 2 Muv + Mvv)/(8 n²)` plus the largest offset at a shared vertex.
  Each `M` bounds a second partial derivative in metres. Insufficient
  subdivision budgets refuse before SDF import.
  If any spline face of a solid is something else (weighted, closed, trimmed by
  other edges, with an inner knot of full multiplicity, or with a side that is
  one point), all its spline faces are meshed like trimmed round ones, in their
  two parameters (`step_brep/spline_sheet.rs`). The surface is cut into its
  Bezier pieces, rational ones halved twice, and the control points of the
  homogeneous derivatives bound each piece's second derivatives. A triangle
  with the parameter box `a` by `b` is charged `(Suu a² + 2 Suv a b + Svv b²)/8`
  over the pieces it touches, `J a/4` for each line it crosses where the slope
  jumps by at most `J`, the distance between the two sides of a seam it crosses,
  and the largest distance of its corners from the surface. The edges get as many samples as
  this bound needs along them. An edge that lies farther from its surface than
  the tolerance refuses at stage `spline_edges`, a surface torn at a knot at
  stage `spline_pieces`. A corner within 1e-4 of the surface's size of a collapsed
  side is on it, and its distance is charged. A loop that comes to such sides more
  than twice, or a single loop round a closed surface that ends in a point inside
  the face, refuses at stage `round_face`. On a sphere a loop that is a single
  vertex, or walks each of its edges there and back, encloses nothing and is left
  out; a sphere without any other loop is a whole ball. Cone
  angles are read in radians or degrees, whichever the file declares; any other
  angle unit refuses a file with a cone. `step_brep_solids` lists the solids of
  a file, each with its product's name in every place where the assembly puts it
  (`StepPlace`, a turn and a shift in metres; `decode_step_brep` still returns the
  solid where it is drawn). A place comes from `ITEM_DEFINED_TRANSFORMATION`; the
  product structure says which of the two representations is the part, and without
  one the first is. A mapped item in a drawing (`DRAUGHTING_MODEL`) shows the part again
  and places nothing. It refuses mapped items that place a part, parts moved by an operator,
  solids of another kind, and an assembly whose places are not clear: a part
  used without a place, a placement of no part, a solid of two products, a group
  that contains itself. The shells round enclosed cavities (`BREP_WITH_VOIDS`)
  are meshed into the same soup and look into their cavity, whichever way the file
  turns them. A cavity of which the first point is not inside the outer shell
  refuses at stage `voids`; that two cavities, or a cavity and the outer shell,
  do not cut each other is not checked. The curve of an edge may go on beyond the
  vertices of the edge: it is cut where it comes nearest to them, and what is left
  of the distance is charged. A spline that leaves open whether it is closed (`.U.`)
  is closed if its first and last control points are the same. `tests/step_brep.rs` meshes
  31 drawn solids of exactly known volume at 0.1 and 0.01 mm, and ten
  published supplier files (`data/cad-import-corpus`) against their
  makers' own STL meshes. These ten
  are simpler than most files: of 60 drawn at random from the same library
  (Adafruit_CAD_Parts, 27 December 2026), 45 move a part, 37 have rational
  spline faces, and only 13 have neither these nor any other spline face, void
  or other kind of solid. Of another 60 drawn at random (30 December),
  `frankensim part` reads all, each into closed bodies within the stated bound;
  before spline faces of every kind, cavities and seams without a neighbour were
  read, it read 34. No published mesh exists to compare those 60 with. Of the 33 STEP
  files of NIST's eleven machined test parts (AP203 and AP242) it reads 32, and the two or
  three files of a part agree within their stated bounds; the last is a
  `TESSELLATED_SOLID`. Most of the
  first 60 are circuit boards with dozens of
  solids; of the seven with at most three, six have none of it. The router
  charges the combined tessellation and mesh-to-SDF estimates in metres.
- **Pure-Rust STEP AP203/AP214/AP242 B-rep export & SDF refit (`export_step_brep`,
  `refit_sdf_to_step_brep`):** emits full ISO 10303-21 product/unit/context/B-rep
  structures (analytic and rational/polynomial NURBS), fits G⁰-watertight 6-patch
  bicubic `B_SPLINE_SURFACE_WITH_KNOTS` shells for smooth star-shaped genus-0 SDFs
  or topology-preserving `ADVANCED_BREP` shells via QEF dual contouring + Newton
  zero-set projection for arbitrary-genus topology-optimized parts (preserving exact
  Betti numbers `[b0, b1, b2]`), measures surface-to-SDF deviation (`NumericalKind::Estimate`),
  registers Rep Router `ConverterSpec` edges (`step_brep_import_converter_spec`,
  `step_nurbs_refit_export_converter_spec`), and verifies built-in export -> re-import
  round-trip agreement.
- **Supplier manufacturing predicate receipts (`evaluate_manufacturing_predicates`):**
  computes BVH-accelerated watertight-ray minimum wall thickness, two-part mold draft
  angle & undercut shadowing, gravity drainability / trapped-pocket detection, and
  bounding-envelope clearance.
- **Honesty / no-claim boundary:** tessellation deviation bounds, NURBS refit
  Hausdorff residuals, and manufacturing predicates carry `Estimate` authority;
  certified analytic B-rep error enclosures and full EXPRESS AP global-rule proof
  remain explicitly uncertified.



## Abaqus and Nastran input decks (`inp_bdf` module, beads f85xj.11.5, frankensim-7wkb2 and frankensim-xsdyy)

`parse_abaqus_inp` reads:

- nodes, and elements with continuation lines;
- node and element sets, given as lists, by `GENERATE`, or by naming earlier sets;
- materials with `*CONDUCTIVITY`, `*SPECIFIC HEAT`, `*DENSITY` and an isotropic constant
  `*ELASTIC` (Young's modulus and Poisson's ratio);
- `*SOLID SECTION`;
- `*BOUNDARY` on degree of freedom 11, `*FILM`, `*DFLUX` and `*CFLUX`, into
  `boundary_conditions`;
- `*BOUNDARY` on degrees of freedom 1 to 3 and as `ENCASTRE`, `PINNED`, `XSYMM`, `YSYMM` or
  `ZSYMM`, `*CLOAD` forces, and `*DLOAD` pressures `Pn`, `GRAV`, `CENTRIF`, `BX`, `BY` and
  `BZ`, into `mechanical` (`FeMechanicalCondition`). `CENTRIF` keeps the square of the angular
  speed, a point on the axis and the axis's direction as the deck gives them;
- `OP=NEW` on a support, load, film, flux or `*TEMPERATURE`, where it takes nothing away: the
  deck gave no condition of the kind before, or the step's cards of the kind began with
  `OP=NEW`. PrePoMax opens each kind with one empty card of this sort, and Abaqus/CAE marks every
  card. Anywhere else the card is counted by name, such as `*BOUNDARY, OP=NEW`, and not kept. A
  load on a surface counts as of one kind with the loads on element faces;
- `*STATIC`, `*HEAT TRANSFER`, `*COUPLED TEMPERATURE-DISPLACEMENT` and CalculiX's `*UNCOUPLED
  TEMPERATURE-DISPLACEMENT`, the last three with `STEADY STATE` only: without it they are counted as
  transient and not kept; and `*STEP, NLGEOM`, which is counted as its own card;
- the `*FREQUENCY` request into `frequency` (`FeFrequencyStep`): the number of modes and the
  lowest and highest frequencies of interest, each `None` when blank. The subspace eigensolver's
  line (`EIGENSOLVER=SUBSPACE`) gives the highest second and has no lowest. A shift point and
  solver controls are counted as `*FREQUENCY (shift)` and `*FREQUENCY (solver controls)` and not
  kept, and a data line after the first is malformed;
- an isotropic constant `*EXPANSION` into the material's `expansion`, its `ZERO` read and
  dropped, as it changes nothing for a constant coefficient; and node temperatures, by node
  number or node set, from `*INITIAL CONDITIONS, TYPE=TEMPERATURE` and `*TEMPERATURE` into
  `temperatures` (`FeTemperature`, in deck order, `initial` telling them apart), bead
  `frankensim-extreal-program-f85xj.11.10`. An expansion of another `TYPE` or with a temperature
  table, other initial conditions, and a `*TEMPERATURE` read from a file or a results file, with
  an amplitude or with values through a section are counted by name, such as
  `*EXPANSION, TYPE=ORTHO`, `*TEMPERATURE, FILE=HEAT.ODB` or
  `*TEMPERATURE (values through a section)`;
- the `*PART`, `*ASSEMBLY` and `*INSTANCE` of a deck as Abaqus/CAE writes it, read as one flat
  model (bead `frankensim-extreal-program-f85xj.11.12`). A part's mesh, sets, solid sections and
  surfaces enter the model only through an instance, which may add its own mesh. Each instance's
  nodes and elements are numbered after every one before it: its part's number plus the largest
  number before the instance, so the first instance in a deck keeps its part's numbers. Its first
  data line translates its nodes, and its second then turns them by its angle in degrees,
  right-handed, about the axis from its first point to its second, translation first as the
  `*INSTANCE` keyword reference states. Its part's sets, sections and surfaces are named
  `<instance>.<name>`. `*NSET` and `*ELSET` with `INSTANCE=` take that instance's numbers and set
  names, and a node or element named through its instance (`PART-1-1.5`) in a set, support or
  load gets its number in the model. Supports, loads and materials inside a part or an instance
  are counted as `*BOUNDARY (in a part)`, `*MATERIAL (in an instance)` and the like, and not kept.
  A `*DLOAD` GRAV with no element set, the way Abaqus/CAE writes gravity, loads every element,
  through the element set `NASTRAN_ALL_ELEMENTS` that the Nastran reader's `GRAV` uses;
- element-based `*SURFACE`s with faces `S1` to `S6`, and `*DSLOAD` P, `*SFILM` F and `*DSFLUX` S
  on them: each face of the surface gets the `*DLOAD` `Pn`, `*FILM` `Fn` or `*DFLUX` `Sn` load
  with the same values. On a node-based surface, or one whose faces are not named or are not `S1`
  to `S6`, the load is counted as `*DSLOAD (on a node-based surface)` and the like, and not kept.

Keywords are matched whole and without regard to case, and names are stored in upper case. The
following are `IoError::Malformed`, with the line number:

- a number that cannot be read;
- a node or element defined twice;
- a missing field;
- a set that names an unknown set;
- `*BOUNDARY` degrees of freedom that run backwards;
- `*ELASTIC` outside a `*MATERIAL`;
- a part, instance or surface defined twice, or named before it is defined; an `*END PART` or
  `*END INSTANCE` without its beginning, a `*PART`, `*INSTANCE` or `*ASSEMBLY` inside a part or
  an instance, and a deck that ends inside one; a third line of instance motion, and a rotation
  about an axis of no length.

Every keyword is counted in `supported_cards` or in `unsupported_cards`. When only part of a card
is read, the key names the part that was left out, once per data line, for example
`*CONDUCTIVITY (temperature table)`, `*ELASTIC (temperature table)`, `*BOUNDARY (rotation)`,
`*BOUNDARY (not displacement or temperature)` or `*CLOAD (moment)`. The receipt domains are
`org.frankensim.inp.receipt.v3` and `org.frankensim.bdf.receipt.v3`. Sections, load labels,
elastic constants, expansions, the mechanical conditions, the frequency request and the
temperatures are part of the hash.

The reader runs nothing. `fs-cli`'s `heat-deck`, `static-deck` and `frequency-deck` solve what it
reads. The readers take one text and open no files: those commands put `*INCLUDE` and `INCLUDE`
files in place before calling them (f85xj.11.13). An include that reaches a reader directly is
counted as unsupported.

`parse_nastran_bdf` (bead f85xj.11.8) reads the executive and case control up to `BEGIN BULK`,
and then the bulk data to `ENDDATA`. With no `BEGIN BULK`, the whole file is bulk data. It reads:

- small field (eight columns, tabs to the next eighth column), large field (a name ending in `*`,
  sixteen columns) and free field (commas). A card continues on lines that begin with `+`, `*`, a
  comma or a blank first field. Text after `$` is a comment. Reals may have Nastran's short
  exponents (`7.85-9`) and `D` exponents;
- `SOL 101` and `SOL 103` (or `SESTATIC` and `SEMODES`), one `SUBCASE`, and `SPC =`, `LOAD =`,
  `METHOD =`, `TEMPERATURE(LOAD) =` and `TEMPERATURE(INITIAL) =`. Titles, output requests and
  checks are counted under `NASTRAN_QUIET_CONTROL`;
- `GRID` (blank coordinates are zero, field PS is kept). A grid point placed or moving in another
  coordinate system keeps its coordinates as written and is counted as
  `GRID (coordinate system)` or `GRID (displacement coordinate system)`. Then `CTETRA` (4 to
  10 grid points; blank or zero mid-side nodes are left out) and the other solid and shell element
  cards. Each goes into the element set `PID n` of its property, its own number when blank. A
  `CTETRA` that turns the other way from an Abaqus `C3D4` or `C3D10` is turned, with its edge
  nodes, and counted as `CTETRA (corners reordered)`. A `CHEXA` of 20 grid points has its edge
  nodes put in the order of an Abaqus `C3D20`: G17 to G20, the edges of its second face, before
  G13 to G16, those between its faces. A `CHEXA` of 8 or 20 whose first face turns clockwise seen
  from G5 is mirrored, its two faces changing places, and counted as `CHEXA (faces reordered)`
  (`frankensim-extreal-program-f85xj.11.9`);
- `MAT1`, where two of E, G and NU give the third and three must agree, with RHO, and A and TREF
  as the temperature load below takes them; `MAT4` and an
  isotropic `MAT5` for the heat properties, whose density does not replace a `MAT1` RHO;
  `PSOLID` into `sections`. `PARAM,WTMASS` scales every density, as Nastran scales the mass;
- the constraint set `SPC =` selects, through `SPCADD`, from `SPC1` (also `THRU`) and `SPC`,
  into the node sets `SPC n` and `PS c` or per grid point, with displacement conditions on
  components 1 to 3. Rotations are counted under `NASTRAN_ROTATION`;
- the load set `LOAD =` selects, through `LOAD` combinations scaled by S times Si, from `FORCE`
  (F times N on a grid point), `GRAV` (A times the length of N along N, on the element set
  `NASTRAN_ALL_ELEMENTS`) and `PLOAD4` on a `CTETRA` or `CHEXA` face. A tetrahedron's face holds
  G1 and not G34 and is named `P1` to `P4` as Abaqus names it; a hexahedron's is the one on which
  G1 and G34 are opposite corners, named `P1` to `P6`. Positive pressure pushes into the face, as
  in Abaqus;
- the `EIGRL` that `METHOD =` selects into `frequency`: V1, V2 and ND;
- the temperature set that `TEMPERATURE(LOAD) =` selects (`TEMP` for `TEMPERATURE`, and `BOTH` or
  no qualifier for `LOAD`), into `temperatures` (bead `frankensim-extreal-program-f85xj.11.11`).
  Every grid point takes its `TEMP` in the set, or else the set's `TEMPD`, as a step temperature.
  The initial temperature is that of the set `TEMPERATURE(INITIAL) =` (or `INIT`) selects, taken
  the same way. Without one it is the `TREF` of the `MAT1`s with an A, zero where blank, which
  must all be the same, as each material's strain is A times the change from its own reference;
  different `TREF`s are counted under a key that says so, and give no initial temperature. Each
  `MAT1`'s A becomes its `expansion`. A grid point the set leaves without a temperature, a
  `TEMP` of a grid point the deck does not define and a set that does not exist are counted, as
  `TEMPERATURE(LOAD) (a grid point without a temperature)` and the like. `TEMPERATURE(MATERIAL)`
  is counted and not kept;
- without a temperature load, `TEMP` and `TEMPD` into prescribed temperatures, as before, A
  counted as `MAT1 (thermal expansion)`, and a `TEMPERATURE(INITIAL)` as acting on nothing.

A set the case control does not select is counted as `(set not selected)` and not kept.
Coordinate systems are counted under `NASTRAN_COORDINATE_SYSTEMS`, and `INCLUDE` and every other
card under its name, and none is kept. These are `IoError::Malformed`, with the line: a field that
cannot be read, a grid point, element, material, property or set defined twice, a missing
required field, components that are not distinct digits 1 to 6, a continuation before any card,
more than ten fields on one free-field line (six on a large-field one), text beyond column 80, a
`PLOAD4` on an element the deck does not define or with corners not on it (on a hexahedron, not
opposite corners of one face), a `GRAV` with no direction, and, with a temperature load, a
temperature set that gives one grid point, or its `TEMPD`, twice. A free-field number longer than
eight characters is read in full, where Nastran rounds it to eight.
