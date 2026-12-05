# Decision Record: Executable Component Contract v1 Freeze & Migration Guide

| | |
|---|---|
| **Record** | `COMPONENT_CONTRACT_V1` |
| **Status** | Frozen (`COMPONENT_CONTRACT_VERSION = 1`; bead `frankensim-rc-1109-root-3gc12.6.7`) |
| **Date** | 2026-12-05 |
| **Scope** | `fs-ports::component`, `fs-system` composition kernel, all physics-owner `Component` crates, and downstream migration epics (`.9.2`–`.9.7`, `.10.3`, `.11.19`, `.12.5`) |
| **Supersedes** | Provisional Component contract v0 (`COMPONENT_CONTRACT_VERSION = 0`) |
| **Prerequisites closed** | Slices A (`.6.1`), B (`.6.2`), C (`.6.3`), D (`.6.4`), E (`.6.5`); kernel & conformance prerequisites (`.5.5`, `.5.6`, `.5.11`) |

## Context

The 2026-11-09 architecture review established Operating Rule 1 (*Compose, do not
enumerate*): coupled-physics capability lands only as (1) a physics owner's
`Component`, (2) a reusable connection or interface law, or (3) a declarative
assembly description plus oracle test. The trait stayed provisional (`v0`) until
five structurally distinct kernel slices ran end to end without pairing-specific
code in `fs-system` or `fs-ports`:

- **Slice A (`.6.1`)**: staggered lumped rigid-body damping and heat (`RigidBody`, `ViscousNetwork`, `RelaxationNetwork`, `ThermalTimeline`).
- **Slice B (`.6.2`)**: monotone scalar gas piston, double-acting piston, material-inertia piston, thermal wall, and two-cavity reversing stream exchange (`GasCavity`, `UniformEnthalpyBody`, `Mass`, `Conductance`).
- **Slice C (`.6.3`)**: non-smooth dry-friction stick/slip/arrest/reversal and Hertz contact (`ContactInterface`, `Slider`, `NormalLoad`, Carslaw-Jaeger/Blok effusivity heat partition).
- **Slice D (`.6.4`)**: live-drum 48 kHz modal impact engine against the real-time speed bar (`ModalStructure`, `ModalBank`, `ContactInterface`, `GasCavity`, `BaffledPressure`).
- **Slice E (`.6.5`)**: 3-D finite-element field solver through non-matching mapped trace ports (`ConductionBody`, `EnthalpyBody`, `ConductanceMatrix`).

All five slices are now green on `main` with zero pairing-specific branches in
`fs-system` or `fs-ports`, and 15/15 owner component convergence oracles pass in
`crates/fs-system/tests/owner_component_oracles.rs`. This record freezes the
contract at **v1** and publishes the migration guide for the remaining pairing
families.

---

## 1. Friction Collected Across Slices A–E

1. **Slice A — In-step cancellation and step shortening:**
   - Entry-only `cx.checkpoint()` missed cancellation during internal network iterations; `ViscousNetwork` and `RelaxationNetwork` required in-step `Cx` polling (`233c1d691a`), now enforced by `conformance::check_component`.
   - Owner-rejected step intervals mapped cleanly onto `Proposal::Shorten { dt_s }` without driver special-casing.
2. **Slice B — Streams, condensed residuals, hot-path allocation, and coupled clock bounds:**
   - Two-cavity mass exchange required explicit stream wire slots (`STREAM_PRESSURE`, `STREAM_SPECIFIC_ENTHALPY` vs `STREAM_MASS_RATE`, `STREAM_ENTHALPY_RATE`, `STREAM_CARRIED`) plus `StreamBasis` compatibility checks (`kitchen_gas_v1`, `kitchen_liquid_v1`, `refrigerant_v1`) and carried-quantity / reactive stoichiometry audits (`audit_carried_step*`, `audit_carried_reactions`).
   - Closed cavities needed zero-unknown condensed `StageResidual` so coupled blocks could use the native analytic `PortTangent` inside monolithic solves without exposing internal thermodynamic unknowns.
   - Repeated `propose` trials on `ClosedGasParcel` caused `~151.6 allocs/step`; making `IsochoricGasParcel` store `Copy` fast-path numeric fields with lazy `OnceLock` receipt materialization dropped `gas_piston_lumped` to `1.575 allocs/step` and brought `drum_strike.fsim` in full `f64` from `1.50x RT` down to `0.83x RT` (`17.23 us/step`) with zero contract changes.
   - An isolated `GasCavity` does not know an external piston's mass or area and therefore cannot enforce `GasPiston`'s coupled acoustic-frequency timestep bound (`admit_midpoint_band`); timestep resolution for coupled acoustics stays a caller/assembly policy rather than hidden pairing logic in the component.
3. **Slice C — Non-smooth complementarity and end-of-step velocity:**
   - Dry friction and unilateral contact cannot be written as `effort = f(flow)` without artificial regularization. `LoadLine` (`flow = released - compliance * effort`) plus `EndOfStep::{Midpoint, Told(usize), Untold}` resolved stick/slip, arrest, and reversal cleanly without driver hacks.
   - Effusivity-based friction heat partition (`beta_a = e_a / (e_a + e_b)`) landed cleanly as an opt-in interface lowering law, keeping contact mechanics decoupled from thermal material tables.
4. **Slice D — Real-time audio-rate performance:**
   - `TearStrategy::LoadLineWoodbury` tears on a load-line contact's active effort outputs (`6` unknowns, `2` kept on the live drum), achieving `0.437–0.550x` of the hand-rolled `engine-drum` runtime across all 15 benchmark rows.
   - Adding structural dependency bitmasks `output_input_mask` and `output_nonlinear_mask` on `Component` enabled `linear_core_cached` LU reuse across constant-`dt` steps even in blocks mixing linear mechanics with nonlinear dissipation or signals (e.g. `Damper`, `ZenerThermoelasticBeam`, `GasCavity` published signals).
   - `check_zero_alloc_propose` codified hot-path allocation regressions directly in the conformance kit.
5. **Slice E — Mapped fields and durable snapshot identity:**
   - `PortSpec::heat_field` and `DualityMetric` expressed non-matching 3-D P1 trace couplings (`ConductionBody::mapped_contact` -> `ConductanceMatrix`) with zero changes to the energy ledger or solver core.
   - Durable checkpointing (`STATE_CHARTER`, `encode_state`, `decode_state`, `identity_words`) caught subtle identity gaps during review (e.g. binding full capacitance matrix entries and boundary sheets, not row sums alone). Checkpoint/resume parity is defined against an uninterrupted run pausing at the same step boundary.

---

## 2. Frozen v1 Contract Specification

### 2.1 Version & Tier Hierarchy

- `fs_ports::component::COMPONENT_CONTRACT_VERSION: u16 = 1`.
- Four traits in `crates/fs-ports/src/component.rs`:
  1. **`Component` (mandatory):** `type State: Clone`, `type Error: Debug + 'static`, `ports`, `class`, `stored_energy_j`, `propose`, plus defaulted hooks for inventories (`stored_mass_kg`, `stored_entropy_j_per_k`, `stored_carried_quantity`, `carried_production`, `reaction_basis`), step/event limits (`limit_dt_s`, `next_event_s`, `end_of_step`), structural sparsity (`output_input_mask`, `output_nonlinear_mask`), final veto (`admit`), durable snapshots (`STATE_CHARTER`, `encode_state`, `decode_state`, `identity_words`), dimensions (`state_dimensions`), and hybrid events/resets (`guard_count`, `guard_direction`, `eval_guards`, `apply_reset`, `receive_heat_impulse`).
  2. **`PortTangent: Component` (optional):** directional forward/reverse port derivatives `jvp` and `vjp` at fixed `(old, dt_s, inputs)` for safeguarded interface Newton, cached linear cores, and adjoints.
  3. **`LoadLine: Component` (optional):** set-valued / complementarity solve on the affine neighbour load line `flow = released - compliance * effort` (`line_ports`, `propose_on_line`), with Woodbury tear integration in `fs-system`.
  4. **`StageResidual: Component` (optional):** internal stage unknown residual `residual`, `initial_guess`, `jvp_z`, `vjp_z`, and `accept` for monolithic Newton-Krylov blocks (including zero-unknown condensed residuals such as `GasCavity` and `ZenerThermoelasticBeam`).

### 2.2 State-Store, Purity & Publication Rules

- **System owns every accepted state.** Components are immutable (`&self`) during stepping; `propose` reads `&old` and writes a scratch `&mut new` without reading prior contents of `new` (enforced by stale-candidate overwrite checks in `check_component`).
- **Strict purity and determinism:** Identical `(old, dt_s, inputs)` produce bitwise-equal `(new, outputs, Proposal)` on the same ISA; retries leave no observable side effects.
- **Bounded cancellation:** Every `propose`, `jvp`, `vjp`, `propose_on_line`, `residual`, `apply_reset`, and `receive_heat_impulse` polls `cx.checkpoint()` at bounded intervals and refuses cleanly without partial publication.
- **Atomic two-phase publish:** No candidate state becomes accepted until every component in the system passes `propose`, `audit_step` (energy, mass, entropy, carried quantities, reactions), and `admit`.
- **Snapshot charters:** Any component supporting durable checkpoints declares `const STATE_CHARTER: Option<StateIdentityCharterV2>`, implements deterministic word codecs (`encode_state` / `decode_state`), and hashes every physics-defining parameter into `identity_words`.

### 2.3 Port & Wire Conventions

- **Carriers:** `Carrier::Power(PortKind)`, `Carrier::Heat`, `Carrier::Signal`, `Carrier::Stream`.
- **Roles:** `PortRole::{EffortIn, FlowIn, SignalOut, SignalIn}` (storage elements typically take `FlowIn` on thermal/hydraulic/stream ports and `EffortIn` on inertia ports; dissipative/conductive elements take the conjugate role).
- **Sign convention:** Flow, heat rate, and stream rates are **positive into the owner**.
- **Step-average wire energy:** Inputs are held constant over `dt_s`; returned conjugate outputs are step averages so `PortSpec::energy_in_j` gives identical magnitudes of opposite sign on both ends of any lossless bond. Any deviation from exact step-average work must be booked honestly in `Receipt::numerical_loss_j`.
- **Fields & duality:** Multi-coefficient field ports declare width and optional `DualityMetric` (`e^T M f`) so mapped transfers preserve discrete power conservation across non-matching meshes.
- **Streams:** `StreamBasis` fixes enthalpy datum (`ENTHALPY_REF_JANAF_298K_FORMATION`, `ENTHALPY_REF_IIR_273K`) and ordered `StreamQuantity` slots; `PortSpec::identified_stream` refuses basis or datum mismatches at seal time.
- **Hybrid resets:** State guards (`eval_guards`) depend strictly on accepted state (never port means). Instantaneous resets (`dt = 0`) return `ResetReceipt` audited by `audit_reset` (passivity, first-law closure, non-negative entropy); thermal receivers opt into impact heating via `receive_heat_impulse` audited by `audit_heat_impulse`.

### 2.4 Component Classes & Driver Plan Classes

- **Component `Class`:** `ExactLinear`, `Smooth`, `Monotone1d`, `NonSmooth`.
- **Block `BlockClass` (`fs-system::system::plan`):** `ExactLinear`, `Smooth`, `Monotone1d`, `NonSmooth`, `Mixed`.
- **Tear `TearStrategy` (`fs-system::system::plan`):** `Acyclic`, `EliminationCondensed`, `LoadLineWoodbury`, `MonolithicStageResidual`, `FixedPointAccelerated`.
- **Linear-core caching:** A block sets `linear_core_cached = true` when every participating port dependency along the block's algebraic loop has its `output_nonlinear_mask` bit cleared and supplies `PortTangent`, caching condensed LU factors across constant-`dt_s` steps.

### 2.5 Mandatory Audit & Conformance Gates

Every new `Component` must pass the applicable `fs_ports::component::conformance` checks before registration in `fs-system::lowering`:
- Mandatory: `check_component` (purity, stale-candidate overwrite, cancellation, `audit_step`, `admit`, `output_input_mask` / `output_nonlinear_mask` truth, snapshot codec round-trip if `STATE_CHARTER.is_some()`).
- Tier-specific: `check_port_tangent`, `check_load_line`, `check_stage_residual`, `check_exact_linear`, `check_reset`.
- Accuracy & performance: closed-form convergence order row in `data/validation/component_oracles.json` (`check_temporal_order` / `OrderGate`), plus `check_zero_alloc_propose` for audio-rate or hot-loop components.

---

## 3. Rejected Alternatives

1. **Mutable component state (`&mut self` inside `propose`):** Rejected. Breaks retry purity, step halving, speculative Newton trials, and atomic multi-component publication.
2. **Mandatory `PortTangent` / `StageResidual` on `Component`:** Rejected. Most legacy physics owners start with "accepted state in, candidate + receipt out"; a tiered contract lets owners migrate incrementally while unlocking Newton, Woodbury, and monolithic solves as tiers are added.
3. **Bespoke scalar-tear trait method for Slice D's drum contact:** Rejected (confirmed in `.6.4` review). `LoadLine` + `TearStrategy::LoadLineWoodbury` already met and beat the real-time target (`0.437–0.550x` of `engine-drum`, `0.83x RT` in `f64`) without bloating the trait surface.
4. **Driver-side pairing special cases or coupled-clock hooks inside isolated components:** Rejected (Operating Rule 1). Coupling stays strictly in connections, interface laws, and declarative assembly policies; `GasCavity` explicitly discloses that coupled acoustic-clock resolution is the assembly caller's responsibility.
5. **Regularized smooth approximation of stick-slip contact in place of `LoadLine`:** Rejected. Artificial viscous regularization destroys exact arrest/breakaway and introduces unphysical creep; `LoadLine` solves exact set-valued complementarity on the neighbour load line.
6. **Silent semantic-axis guessing in generic material lowering (`build_query_point`):** Rejected. Pressure and stress share dimensions `[M L^-1 T^-2]`; untyped axes continue to refuse unless the card's claims agree on a dimensional/temperature spec or the owner constructs a semantically typed `QueryPoint` explicitly.

---

## 4. v1 Stability Rule

`COMPONENT_CONTRACT_VERSION = 1` is frozen for all downstream migration and
assembly work:

1. **No silent breaking edits.** Any change that alters a trait signature,
   wire sign/order convention, receipt balance law, audit tolerance rule, or
   snapshot charter semantics requires:
   - a written decision record updating or superseding `COMPONENT_CONTRACT_V1`,
   - a concrete migration note covering existing implementors,
   - incrementing `COMPONENT_CONTRACT_VERSION` in `crates/fs-ports/src/component.rs`, and
   - matching conformance checks in `crates/fs-ports/src/component/conformance.rs`.
2. **Additive defaulted hooks** that preserve full source and semantic
   compatibility for all existing v1 implementors still require conformance
   coverage and a `crates/fs-ports/CONTRACT.md` entry, but do not require a
   major version bump unless they alter audit semantics.

---

## 5. Migration Guide: Pairing Module to Composed Components

Follow this five-step pattern (demonstrated by Slices A–E) when migrating any
legacy pairing module under `.9.2`–`.9.7` or `.12.5`:

1. **Split ownership by physics domain (zero pairing state):**
   - Identify each independent energy/mass storage owner and extract/adapt its state into `type State: Clone` inside the physics owner crate behind an optional `component` feature (never inside `fs-couple`).
   - Example: Slice A separated `RigidBody` (`fs-mbd`), `ViscousNetwork` (`fs-mbd`), and `ThermalTimeline` (`fs-thermal`); Slice B separated `GasCavity` (`fs-gas`), `Mass` (`fs-system`), and `UniformEnthalpyBody` (`fs-material`).
2. **Choose port carriers, roles, and tier:**
   - Assign `Carrier::{Power, Heat, Stream, Signal}` with positive-into-owner flows and step-average outputs so `PortSpec::energy_in_j` closes interfaces by construction.
   - Start with `Component` (`Class::Smooth` or `Monotone1d`), then add `PortTangent` (required for Newton, `linear_core_cached`, and modal/harmonic analysis), `LoadLine` (if set-valued stick-slip or unilateral contact, as in Slice C/D), or `StageResidual` (if monolithic or condensed elimination, as in Slice B/E).
   - Declare `output_input_mask` / `output_nonlinear_mask` wherever mechanical or thermal outputs are linear or independent of auxiliary ports, and implement `STATE_CHARTER` + `encode_state`/`decode_state`/`identity_words` for durable checkpoints.
3. **Express the coupling as a connection or interface law:**
   - Use `SystemBuilder::bond`, `common_flow`, `common_effort`, `common_flow_ratios` (Slice B piston-area transformer), `Conductance` / `ConductanceMatrix` (Slice E non-matching contact), or a card-backed interface component (`JournalBearing`, `ContactInterface`).
   - Do **not** add `*_with_*` entry points or new pairing modules (`xtask check-enumeration` must not rise).
4. **Prove conformance, convergence order, and equivalence:**
   - Run `check_component` (and tier checks) in the owner crate.
   - Add a closed-form convergence-order oracle row in `data/validation/component_oracles.json` + `crates/fs-system/tests/owner_component_oracles.rs`, plus a side-by-side equivalence test against the legacy pairing module.
   - Wire declarative `.fsim` lowering in `crates/fs-system/src/lowering/owners/` using `register_part_verified` / `register_interface_verified` / `register_group_verified` and add a tracked `.fsim` assembly in `examples/assemblies/` backed by measured `fs-matdb` card packs.
5. **Post the deletion list (Operating Rule 5 / RULE 1):**
   - Keep the legacy module untouched until equivalence evidence is verified on `main`; post the exact file paths and line counts for written owner approval before removing any legacy file.
