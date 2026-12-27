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
  - `contact_interface` takes a dimensionless `exponent` of at least 1, optional `gap` and initial `closure` (lengths), and optional `internal_loss` (s/m, connect the heat port if positive). The elastic reaction is zero until closure exceeds the gap. Give `stiffness` as a point on the elastic curve, e.g. `{"force":"5 N","penetration":"0.25 mm"}`. The coefficient is force divided by positive penetration raised to the exponent. For exponent 1 a direct stiffness such as `"20 N/mm"` also works.
  - Contact `solve` requires `maximum_force` and `maximum_penetration`. Its optional `force_absolute_tolerance` has force units. `force_relative_tolerance` and `max_iterations` are numbers. Use a fixed step. The reported reaction is a step average, so the step that leaves contact can still carry load.
  - `engine_cylinder` takes `bore`, `stroke`, `connecting_rod`, `fuel_energy_per_cycle`, `burn_start` and `burn_duration` (angles: `deg` or `rad`), `intake_pressure`, `intake_temperature`, `wall_conductance`, `exhaust_conductance` and `start_crank_angle` with units; its `closed_cycle` takes `wall_temperature`, `leak_area`, `friction_pressure` and optional `pt_rh_temperature` with units, and `emissions` as plain values: `fuel` (`"methane"` or `"natural_gas"` with `composition`, mole fractions of `methane`, `ethane`, `propane`, `nitrogen` and `carbon_dioxide`), `zones` (2 to 12, default 4), `egr_mass_fraction` (0 to 0.35, default 0) and optionally `equivalence_ratio` (0.55 to 1.55). Omit the ratio to infer a lean mixture from heat. A fixed Pt-Rh catalyst temperature requires `emissions`.
  - `synchronous_drive` takes `lead_resistance` and the sections `battery` (`capacity`, `soc_voltage` pairs of a number and a voltage, `series_resistance`, `polarization_resistance`, `polarization_capacitance`, `bus_capacitance`), `inverter` (`dc_capacitance`, `high_on_resistance` and `low_on_resistance`, three each), `motor` (`d_inductance`, `q_inductance`, `winding_resistance`, `pm_flux_linkage`, `rotor_inertia`, `stator_inertia`, `bearing_drag`), `speed` (the fields of `speed_controller`), `current` (`proportional_gain`, `integral_gain` and `anti_windup_time`, two each; `current_limit`, `d_current`), `start` (`battery_bus_voltage`, `inverter_bus_voltage`, `polarization_voltage`, `current_dq`, `angle`, `shaft_speed`) and `energy_tolerance` (`absolute`) with units; `soc`, `pole_pairs` and `relative` are plain numbers.
  - `gear_pair` takes `module`, `pressure_angle` (`deg` or `rad`), `face_width`, `center_distance`, `mesh_stiffness` (`N*m`, for a radian of twist) and `mesh_damping` (`N*m*s`) with units.
  - Bare SI-suffixed v0 fields are never passed through on mapped or unmapped element kinds; any bare SI-suffixed key (top-level or nested) refuses with `system-unit-missing` (for numeric/array values) or `system-v0-field-in-v1`.
- `connections` (required): array of connection objects (`join`, `common_effort`, `transformer`, `power_map`, `route`, `signal`, `prescribe`). Dimensional `prescribe` quantities use suffix-free names (`voltage`, `current`, `pressure`, `flow`, `temperature`, `heat_rate`, `force`, `velocity`, `torque`, `angular_velocity`, `relative_speed`) with explicit units (scalar or waveform), and `route` uses unit-bearing `rest.temperature` and `temperature.fixed`.
- `solver` (optional): `{relative_tolerance, absolute_tolerance, max_iterations}`.
- `adaptive` (optional): `{order, min_step, max_attempts, tolerances}` where `min_step` is a strictly positive time quantity.

### Example of contact under electric drive

Run `frankensim --json system examples/system/electric_fingertip.json`. Two current pulses charge and discharge an ideal moving-gap capacitor. Negative prescribed attachment current adds positive charge here. The pad can push a separately supported mass through a compliant tip. Compare the traces of `film.charge_c`, `tip.reaction_n` and `load.position_m` through separation.

Read net electrical work from `energy_in_j` in the `boundaries` entry for `film.field`. The probe `film.current_a` is positive into the film. It and `film.voltage_v` describe the last accepted step only. A waveform knot can split a step, so multiplying these readings by the full sample interval can miscount work even when `sample_every` equals `step`.

The assumed 1,000 equal gaps share a total 10 mm thickness. Connecting them electrically in parallel gives `epsilon_area = N² ε A` at fixed area (1 cm² each, relative permittivity 3). The 355.56 N/m return combines a 300 N/m film spring and 55.56 N/m fixture. The independent 829.23 N/m load represents small transverse motion of a taut span at 70.205 N with arms 0.100 and 0.552 m. Masses, contact law and damping are illustrative. This benchmark tests energy transfer and release. It establishes no material, voltage, acoustic or endurance rating.

For a film that expands sideways, run `frankensim --json system examples/system/dielectric_fingertip.json`. The `dielectric_layer` takes the same `gap`, `gap_limits`, `epsilon_area` and optional `charge` as `gap_capacitor`. It also requires the uncharged free thickness `reference_gap` and the axial `stiffness` there. Use the electrode area at that thickness to compute `epsilon_area`. At thickness `g` the capacitance is `epsilon_area × reference_gap / g²`.

This example assigns the entire small-displacement return stiffness to the film. The signed `film.net_force_n` includes both attraction and elastic return. Compare load travel at the same charge, then divide both charging and discharging currents by √2 to match the fixed-area example's initial blocked force instead. These comparisons assume uniform, incompressible neo-Hookean deformation, freely expanding sides and ideal electrodes.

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
