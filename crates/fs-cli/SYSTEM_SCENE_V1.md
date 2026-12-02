# `frankensim.system.v1` Scene Schema Contract

`frankensim.system.v1` is the versioned JSON scene schema for `frankensim system <scene.json> [--validate] [--json]` (where `<scene.json>` is the first positional argument after `system`, and the global `--json` flag is accepted either before `system` or after `<scene.json>`).

## Summary of `v0` -> `v1` Changes

| Area | `frankensim.system.v0` (deprecated, compatibility-only) | `frankensim.system.v1` (current) |
| --- | --- | --- |
| Schema tag | `"schema": "frankensim.system.v0"` | `"schema": "frankensim.system.v1"` |
| Result envelope | `"schema": "frankensim.system.result.v0"` | `"schema": "frankensim.system.result.v1"` with `"scene_schema": "frankensim.system.v1"` and `"scene_digest"` |
| Validation command | Admission only when stepping | `frankensim system <file> --validate [--json]` emits `"schema": "frankensim.system.validation.v1"` without stepping |
| Horizon & stepping | Bare SI numbers `duration_s`, `step_s`, `sample_every_s`, `adaptive.min_step_s` | Explicit unit-bearing quantities `duration`, `step`, `sample_every`, `adaptive.min_step` |
| Physical parameters | Bare SI-suffixed numbers (`mass_kg`, `length_m`, `temperature_k`, `voltage_v`, ...) | Explicit unit-bearing fields (`mass`, `length`, `temperature`, `voltage`, ...) parsed and dimension-checked through `fs_qty::parse::parse_qty` |
| Material card references | Path-only `materials.<name>.pack` (`.fsmcdpk` relative path) | Scene-level `card_catalog` (`packs` and/or sealed `fs-matdb-store` `stores`) plus explicit `matdb` (`pack_id`), `card_hash` (64-hex `MaterialCard::content_hash`), optional `pack_hash`, and/or `pack` path; every resolved reference is echoed in `card_references` and `materials` |
| Element IDs | Object map `elements: { "<name>": { ... } }` | Canonical array `elements: [{"id": "<id>", "kind": "...", ...}]` (ID-keyed object also accepted); duplicate or malformed IDs refused at validation; every element ID echoed in top-level `element_ids` and per-element `elements[].id` / `elements[].name` |
| Diagnostics | Generic `system-input` / `system-admission` | Named diagnostic codes (`system-schema-version`, `system-unit-missing`, `system-unit-invalid`, `system-unit-dimension`, `system-card-unknown-matdb`, `system-card-unknown-hash`, `system-card-hash-invalid`, `system-card-ref-mismatch`, `system-card-catalog-conflict`, `system-duplicate-element-id`, `system-element-id`) with structured `"field"` path |

## Top-Level Fields (`frankensim.system.v1`)

- `schema` (required): `"frankensim.system.v1"`. Unknown or missing schema values are refused with `system-schema-version` (exit `3`).
- `units` (optional): `{"system": "SI"}`. When present, only `"SI"` is admitted.
- `duration` (required): strictly positive time quantity (e.g. `"2 s"` or `{"value": 2.0, "unit": "s"}`).
- `step` (required): strictly positive time quantity (e.g. `"500 ms"` or `{"value": 0.5, "unit": "s"}`).
- `sample_every` (optional): strictly positive time quantity.
- `card_catalog` (optional): object with optional arrays:
  - `packs`: relative paths to canonical `FSMCDPK\0` (`.fsmcdpk`) material card packs, resolved relative to the scene file's parent directory (at most 128 packs, 4 MiB per pack, 64 MiB total).
  - `stores`: relative paths to existing non-empty sealed `fs-matdb-store` SQLite databases (at most 16 stores, 64 MiB per store and total store bytes checked before opening), verified sealed before reading `PackKind::MaterialCard` entries, subject to the shared 128-pack total catalog count cap, 4 MiB per-pack cap, and 64 MiB total pack byte cap.
  - Byte-identical duplicate packs are idempotent; distinct packs colliding on `pack_id` or `card_hash` are refused with `system-card-catalog-conflict`. All admitted packs are ingested into a sealed in-memory `MaterialStore`.
- `materials` (optional): object mapping scene material name -> material declaration (at most 64 entries). Each declaration must provide at least one explicit card reference:
  - `matdb`: canonical `pack_id` resolved through the sealed `card_catalog` `MaterialStore`. Unknown names refuse with `system-card-unknown-matdb`.
  - `card_hash`: 64-character lowercase hexadecimal BLAKE3 digest of `MaterialCard::content_hash()` resolved through `card_catalog`. Malformed hashes refuse with `system-card-hash-invalid`; absent hashes refuse with `system-card-unknown-hash` (noting if the hash instead matched a `pack_hash`).
  - `pack`: direct relative `.fsmcdpk` path.
  - `pack_hash` (optional): 64-character lowercase hex pin against `NormalizedMaterialCardPack::content_hash()`.
  - When multiple reference/pin fields are supplied on one material (e.g. `matdb` + `card_hash` or `pack` + `card_hash`), all must agree on the exact same resolved card or admission refuses with `system-card-ref-mismatch`.
  - Material temperature span and datum require explicit units: `temperature_min` (`K` / `degC`), `temperature_max` (`K` / `degC`), and `reference_specific_enthalpy` (`J/kg`, `kJ/kg`, ...).
  - Fixed `state` coordinate entries require unit-bearing strings or `{"value", "unit"}` objects; bare JSON numbers and bare numeric strings refuse with `system-unit-missing` (except finite, normal, non-underflowing dimensionless strings on `kind: "dimensional"` axes where every claim mentioning the axis on the resolved material card declares `QuantitySpec::dimensional(Dims::NONE)`), wrong JSON types, malformed units, or subnormal/underflowing literals refuse with `system-unit-invalid`, and semantic-kind dimension mismatches refuse with `system-unit-dimension`.
- `elements` (required): 1 to 2,000 elements, either as:
  - an array of objects each carrying a unique, non-empty, trimmed string `id` (<= 128 bytes, no `.` or control characters) and `kind`, or
  - an object mapping `id -> element` (if an inner `id` field is also present, it must equal the map key).
  - Duplicate IDs refuse at validation (`system-duplicate-element-id` in array form; duplicate object key refusal in object form).
  - Bare SI-suffixed v0 fields are never passed through on mapped or unmapped element kinds; any bare SI-suffixed key (top-level or nested) refuses with `system-unit-missing` (for numeric/array values) or `system-v0-field-in-v1`.
- `connections` (required): array of connection objects (`join`, `common_effort`, `transformer`, `power_map`, `route`, `signal`, `prescribe`). Dimensional `prescribe` quantities use suffix-free names (`voltage`, `current`, `pressure`, `flow`, `temperature`, `heat_rate`, `force`, `velocity`, `torque`, `angular_velocity`, `relative_speed`) with explicit units (scalar or waveform), and `route` uses unit-bearing `rest.temperature` and `temperature.fixed`.
- `solver` (optional): `{relative_tolerance, absolute_tolerance, max_iterations}`.
- `adaptive` (optional): `{order, min_step, max_attempts, tolerances}` where `min_step` is a strictly positive time quantity.

## Unit Grammar and Refusal Rules

Every dimensional physical field in `frankensim.system.v1` must be supplied as either:

1. A unit-bearing string parsed by `fs_qty::parse::parse_qty`, e.g. `"2 s"`, `"500 ms"`, `"1.778 g"`, `"10 mm"`, `"2e-7 m^2"`, `"300 K"`, `"20 degC"`, `"100 kPa"`, `"1 V"`, `"0 J/kg"`, or
2. A structured object `{"value": <finite number>, "unit": "<nonempty SI unit expression>"}`.

Refusals (exit `3`, `frankensim.system.diagnostic.v0` on stderr with `"code"` and `"field"`):

- Bare JSON numbers (e.g. `2.0`), unitless numeric strings (`"2.0"`), structured objects missing `"unit"` or with blank `"unit"`, and bare-SI v0 field names (`duration_s`, `mass_kg`, `temperature_k`, ...) are refused with `system-unit-missing`.
- Unknown or malformed unit expressions and non-finite magnitudes are refused with `system-unit-invalid`.
- Valid units with the wrong physical dimensions (e.g. `"2 m"` where time `s` is required) are refused with `system-unit-dimension`.

## Output Contract and Determinism

- **Validation (`frankensim system <file> --validate --json`):** exits `0` with empty stderr and prints `frankensim.system.validation.v1` containing `scene_schema`, `scene_digest` (domain-separated BLAKE3 of the scene text), `valid: true`, `deprecated` (`false` for v1, `true` for v0), `element_ids`, `elements`, `connection_count`, `plan`, and `card_references`.
- **Execution (`frankensim system <file> --json` or `frankensim --json system <file>`):** exits `0` with empty stderr and prints `frankensim.system.result.v1` containing `scene_schema: "frankensim.system.v1"`, `scene_digest`, `element_ids` (echoing every element ID in scene order), `elements` (each entry carrying both `id` and `name`), `card_references` (each entry carrying `material`, `ref_kind`, `requested`, `pack_id`, `pack_hash`, `pack_bytes_hash`, `card_hash`, `card_state`), `materials` (matching `pack_hash` and `card_hash` plus claims and source receipts), `material_bindings`, `boundaries`, `connections`, `sinks`, `totals`, `samples`, and `no_claim`.
- Repeated invocations of both validation and execution (with `--json` before `system` or after `<scene.json>`) produce byte-identical output.

## Deprecation Policy for `frankensim.system.v0`

1. **Status:** `frankensim.system.v0` is **deprecated (compatibility-only)** as of the introduction of `frankensim.system.v1`. All new scenes and automated scene writers must emit `frankensim.system.v1`.
2. **Compatibility preservation:** Existing `frankensim.system.v0` scenes continue to validate and run identically (`frankensim.system.result.v0` on stdout, empty stderr, unchanged snapshots and ledger runs). Running `--validate --json` on a v0 scene reports `"deprecated": true` so callers can detect legacy inputs programmatically without breaking v0 run stderr contracts.
3. **Strict freeze:** `frankensim.system.v0` is frozen. v1-only constructs (`card_catalog`, `units`, `matdb`/`card_hash` references, structured unit quantities, array-form `elements` with `id`) are refused on v0 scenes; callers must migrate `"schema"` to `"frankensim.system.v1"` to use them.
4. **Unknown schemas:** Any schema value other than `"frankensim.system.v0"` or `"frankensim.system.v1"` (or a missing/non-string `"schema"`) is refused immediately with `system-schema-version` (exit `3`).
5. **Removal gate:** `frankensim.system.v0` will remain accepted in compatibility mode until bundled examples and pinned consumers have migrated to `frankensim.system.v1`, followed by one release cycle announcing removal before a major CLI revision drops v0 support.

## No Claim

Schema validation, unit conversion, and cryptographic card-reference resolution establish input well-formedness, dimensional consistency, and exact card-content identity only; they do not establish physical validity of the composed model, extrapolate outside a card's declared domain, or propagate material claim uncertainty.
