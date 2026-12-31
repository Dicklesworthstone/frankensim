# Schema Policy — what FrankenSim promises not to break

Bead: `frankensim-extreal-program-f85xj.16.5`. Registry: [`schema-policy.json`](../schema-policy.json).
Gate: `cargo run -p xtask -- check-schemas` (also runs inside `check-all`).

A product's trust compounds through stable interfaces. A research workspace's
velocity comes from breaking them. FrankenSim resolves that tension the only way
that survives contact with a large tree: by naming a **small** set of serialized
schemas that are public promises, and declaring that everything else is
**internal and breakable**.

The list is the promise. There is no implicit public schema. If a serialized
format is not in the frozen set below, no compatibility is offered for it, no
matter how stable it looks or how many consumers have started reading it.

## The frozen set

The schemas below are promised. Each has a policy record in `schema-policy.json`
carrying its version location, compatibility promise, migration obligation, and
deprecation horizon.

<!-- BEGIN GENERATED: frozen-schemas -->
| Id | Owner | Version constant | Current | An older document | Constants that move with it |
|----|-------|------------------|---------|-------------------|----------------------------|
| `project.fsim` | `fs-project` | `FSIM_VERSION` | `19` | `auto-migration-receipt` | none |
| `study.fsim` | `fs-project` | `STUDY_FSIM_VERSION` | `1` | `no-predecessor` | none |
| `package.format` | `fs-package` | `FORMAT_VERSION` | `9` | `refuse-unmigratable` | `CHECKER_SUPPORTED_PACKAGE_FORMAT` = `9`, `CHECKER_DECISION_IDENTITY_VERSION` = `9`, `SUPPORTED_PACKAGE_FORMAT` = `9` |
| `checker.protocol` | `fs-checker` | `CHECKER_PROTOCOL_VERSION` | `7` | `refuse-unmigratable` | none |
| `euler.scientific-contract` | `fs-euler-disc-e2e` | `EULER_CONTRACT_SCHEMA_VERSION` | `1` | `no-predecessor` | `VV_SCHEMA_VERSION` = `3`, `VV_ARTIFACT_FAMILY` = `org.frankensim.fs-evidence.vv-artifact.v3`, `AUTHORITY_ALGEBRA_VERSION` = `2`, `EXPERIMENT_CAMPAIGN_SCHEMA_VERSION_V1` = `1` |
| `euler.owner-matrix` | `fs-euler-disc-e2e` | `EULER_OWNER_MATRIX_SCHEMA_VERSION` | `1` | `no-predecessor` | none |
| `euler.claim-policy` | `fs-euler-disc-e2e` | `EULER_CLAIM_POLICY_SCHEMA_VERSION` | `1` | `no-predecessor` | none |
| `euler.protocol` | `fs-euler-disc-e2e` | `EULER_PROTOCOL_SCHEMA_VERSION` | `1` | `no-predecessor` | none |
| `scenario.ir` | `fs-scenario` | `SCENARIO_IR_VERSION` | `2` | `auto-migration-receipt` | `LEGACY_SCENARIO_IR_VERSION` = `1` |
| `scenario.assembly` | `fs-scenario` | `ASSEMBLY_DESCRIPTION_SCHEMA_VERSION` | `2` | `auto-migration-receipt` | `LEGACY_ASSEMBLY_DESCRIPTION_SCHEMA_VERSION` = `1` |
| `scenario.gesture` | `fs-scenario` | `GESTURE_SCHEDULE_SCHEMA_VERSION` | `2` | `auto-migration-receipt` | none |
| `scenario.performance` | `fs-scenario` | `PERFORMANCE_SCHEMA_VERSION` | `1` | `no-predecessor` | none |
| `scenario.kitchen` | `fs-scenario` | `KITCHEN_ASSEMBLY_SCHEMA_VERSION` | `1` | `no-predecessor` | none |
| `matdb.pack` | `fs-matdb` | `MATDB_VARIATION_PACK_SCHEMA_VERSION` | `9` | `auto-migration-receipt` | `MATDB_PACK_SCHEMA_VERSION` = `1`, `MATDB_TYPED_PACK_SCHEMA_VERSION` = `2`, `MATDB_TYPED_AXIS_PACK_SCHEMA_VERSION` = `3`, `MATDB_HARDNESS_PACK_SCHEMA_VERSION` = `4`, `MATDB_TENSOR_PACK_SCHEMA_VERSION` = `5`, `MATDB_STRAIN_PACK_SCHEMA_VERSION` = `6`, `MATDB_STRESS_PACK_SCHEMA_VERSION` = `7`, `MATDB_SURFACE_PACK_SCHEMA_VERSION` = `8`, `SPECIES_PACK_SCHEMA_VERSION` = `1`, `INTERFACE_PACK_SCHEMA_VERSION` = `1`, `MODEL_PACK_SCHEMA_VERSION` = `1`, `MATERIAL_CARD_PACK_SCHEMA_VERSION` = `1`, `MATERIAL_CARD_MODEL_PACK_SCHEMA_VERSION` = `2` |
| `ledger.schema` | `fs-ledger` | `SCHEMA_VERSION` | `21` | `auto-migration-receipt` | none |
| `sbom.source_manifest` | `xtask` | `SCHEMA` | `frankensim-source-manifest-v1` | `no-predecessor` | `SPDX_VERSION` = `SPDX-2.3` |
| `maturity.registry` | `xtask` | `REGISTRY_SCHEMA` | `frankensim-capability-maturity-v1` | `no-predecessor` | none |
| `flyer.replay-identity-basis` | `fs-evidence` | `RUN_IDENTITY_BASIS_SCHEMA_VERSION_V1` | `1` | `no-predecessor` | none |
| `flyer.input-trace` | `fs-evidence` | `INPUT_TRACE_SCHEMA_VERSION_V1` | `1` | `no-predecessor` | `INPUT_TRACE_DOMAIN_V1` = `fs-flyer/applied-input-trace/v1`, `INPUT_TRACE_SCHEMA_ID_V1` = `org.frankensim.wright-flyer.input-trace.v1`, `INPUT_TRACE_DOMAIN` = `fs-flyer/applied-input-trace/v1`, `INPUT_TRACE_SCHEMA_ID` = `org.frankensim.wright-flyer.input-trace.v1` |
| `flyer.checkpoint-state-frame` | `fs-evidence` | `CHECKPOINT_STATE_FRAME_SCHEMA_VERSION_V1` | `1` | `no-predecessor` | none |
| `flyer.artifact-execution-closure` | `fs-evidence` | `ARTIFACT_CLOSURE_MANIFEST_SCHEMA_VERSION_V1` | `1` | `no-predecessor` | `ARCHIVE_OBJECT_HEADER_SCHEMA_VERSION_V1` = `1` |
<!-- END GENERATED: frozen-schemas -->

The table is written from the registry, and `check-schemas` refuses a document
whose table differs from it. The check also reads each constant out of its
declared source file and refuses if the recorded value has drifted, so the
promise cannot describe a format that no longer exists.

`scenario.assembly` is the long-lived Assembly Description sidecar (IRP
M6.1-W1a, route B), bound to the hash of canonical scenario IR v2. Its bounded
codec preserves typed parts, catalog identities and replayed identity receipts,
interfaces, materials/unknowns, parameter assignments, configuration provenance,
observers and an explicit reference state. Measured and reconstructed tolerance
authority is encoded in this new sidecar. The old positional `scenario.ir`
grammar never encoded `EntityCatalog` or tolerances, so attaching these records
does not change that grammar, its version or its pinned canonical hashes.
`AssemblyAttachmentReceipt` names the applied preservation/attachment rules and
retains any existing v1 dimension crosswalk or v2 source-canonicalization receipt.
It does not claim migration from a nonexistent historical tolerance encoding.

The last column is the **lockstep set**: constants that must move in the same
commit as the schema's own version.

Lockstep values are verified against their declared source locations in the
same way as the primary version constants. This is a compatibility constraint,
not evidence that any scientific result is correct.

## Migration obligations

Every frozen schema declares exactly one obligation (the table's fifth column),
and `check-schemas` enforces the matching evidence.

- **`auto-migration-receipt`** — an older document loads and migrates, emitting
  a receipt that names each applied rule (or decodes byte-identically under its
  frozen predecessor grammar while preserving usage-receipt verification).
  Requires at least one named cross-version migration test, verified to exist.
- **`refuse-unmigratable`** — an older document is refused by name with an
  honest error rather than reinterpreted approximately. Requires a named
  refusal/advertisement test. This is a real obligation, not an absence of one: silently accepting a stale
  package would be worse than refusing it.
- **`no-predecessor`** — the schema has never been bumped, so there is nothing
  to migrate from.

`no-predecessor` is the load-bearing case. It may cite no evidence, and the
check additionally refuses any `no-predecessor` record whose current version has
moved past its first. A first bump therefore **cannot** land quietly: it fails
`check-all` until the record is rewritten to declare `auto-migration-receipt` or
`refuse-unmigratable` and to cite a real test.

### The honest boundary

A `no-predecessor` schema has no cross-version migration test, and a
`refuse-unmigratable` schema has a refusal test rather than a migration path.
This document does not claim that every schema has an exercised migration. It
claims that each declares how its predecessor is handled, that obligations
which require evidence name a test that exists, and that no declaration can
silently expire.

## Compatibility promise

Each record states what a minor and a major bump may change. The general shape:

- A **minor** bump may add optional fields that an older reader can ignore. It
  may not change an existing value, verdict, or canonical hash for unchanged
  input. Some records have no minor channel at all — the evidence-package
  format and the Euler scientific-contract, owner-matrix, and protocol
  identity/receipt formats carry exact versions, while the ledger schema
  carries a single integer that a consumer binds exactly — and say so. Euler
  packet, prerequisite, and assessment bytes are frozen identity preimages,
  not promised public rehydration transports; the contract-check receipt and
  the complete canonical assessment log provide strict v1 readers in this leaf.
  The log reader enforces every field, type, order, closed value, bound,
  canonical escape, and locally checkable cross-field binding rather than
  accepting a JSON or version/domain envelope. It does not re-evaluate or
  authenticate the absent packet, prerequisites, referenced artifacts, or
  producers. The
  Euler claim policy permits only nonsemantic documentation changes without a
  version bump.
- A **major** bump may remove or retype fields, change canonical bytes, or
  change identity construction. It requires a migration path, a lockstep sweep,
  and a new **deprecation horizon**.

The **deprecation horizon** is per-record and explicit: how long a superseded
version stays supported. For `project.fsim` and `scenario.ir` a predecessor
stays accepted for one major version. For `package.format` and
`checker.protocol` the horizon is deliberately none — a superseded version is
refused immediately, because a mis-read evidence package is a false certificate.
For `ledger.schema` every rung from v1 forward stays migratable, and dropping a
rung requires a decision record.

## Accretion control

The failure mode this gate exists to stop is not a deliberate break. It is
**accretion**: a new serialized format appears in a product-boundary crate, some
consumer starts depending on it, and it becomes accidentally public without
anyone deciding that it should be.

`check-schemas` scans every public integer version constant declared in the
crates named by `accretion_scope` — currently `fs-checker`, `fs-crosswalk`,
`fs-euler-disc-e2e`, `fs-ledger`, `fs-matdb`, `fs-package`, `fs-project`, and
`fs-scenario` — and
requires each to be classified exactly once, either in `frozen` (a promise) or
in `not_promised` (internal and breakable, with a stated reason). A new constant
that is neither fails the gate.

`not_promised` reason classes:

| Class | Meaning |
|-------|---------|
| `identity-domain` | a content-hash domain separator, not an interchange format |
| `internal-row` | a database row shape carried by the ledger schema ladder |
| `internal-receipt` | a receipt returned through the API, not exchanged as a file |
| `internal-wire` | an encoding internal to its crate |
| `derived-lockstep` | travels inside a frozen schema and is promised through it |

The check also refuses **stale rows**: a `not_promised` entry naming a constant
that no longer exists is removed, so the list cannot look complete while
covering nothing. Entries are sorted by `(location, constant)` so an addition
reads as a one-line diff.

### What accretion control does not cover

The scan is scoped to the product boundary, by design. The other workspace
crates are research surfaces whose serialized shapes are internal and breakable
under the blanket exclusion above; they are not scanned, and their absence from
the registry is not an oversight. Private constants, non-integer constants, and
computed or aliased constants are also outside the scan — a version that is not
a public integer literal is not a format this policy can bind, and
`check-schemas` refuses rather than guesses when a declared constant fails to
resolve.

## Changing a frozen schema

1. Change the schema and bump its version constant.
2. Update its record in `schema-policy.json` in the **same commit**: the new
   version, any lockstep values, and the migration obligation with its evidence.
3. Add or extend the migration test the obligation names.
4. If the obligation was `no-predecessor`, rewrite it — the gate will refuse it
   otherwise.
5. Run `cargo run -p xtask -- check-schemas`, then `check-all`.

## Adding a new serialized format

If it is internal, add a `not_promised` row with a reason class. That is the
common case and it is cheap.

If it is a promise, add a `frozen` record with a full policy record and expect
to keep it. The set is meant to stay small: every entry is a commitment that
constrains future work, and the value of the frozen set comes from its size.
