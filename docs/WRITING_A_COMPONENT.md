# Writing a FrankenSim Component (`COMPONENT_CONTRACT_VERSION = 1`)

Coupled multiphysics in FrankenSim follows **Operating Rule 1 (Compose, do not enumerate)**: new physics never lands as a bespoke `*_with_*` pairing module in `fs-couple`. Instead, each physics owner exposes its own `fs_ports::component::Component`, joins other components through typed ports and connections in `fs-system`, and registers a lowering constructor in `LoweringRegistry`.

This guide summarizes the contract, tiers, purity rules, receipts, conformance kit, oracle registration, and the five reference slices. The normative decision record is [`docs/COMPONENT_CONTRACT_V1.md`](COMPONENT_CONTRACT_V1.md).

---

## 1. Contract Tiers (`crates/fs-ports/src/component.rs`)

The contract is tiered so an owner can migrate incrementally and opt into tighter solver couplings without boilerplate:

| Tier | Trait | When to implement | What it unlocks in `fs-system` |
| --- | --- | --- | --- |
| **Core (mandatory)** | `Component` | Every physics owner (`type State: Clone`, `ports`, `class`, `stored_energy_j`, `propose`) | Acyclic & accelerated fixed-point coupling, atomic two-phase publish, window energy/entropy/mass ledger |
| **Tangents (recommended)** | `PortTangent: Component` | Smooth or piecewise-smooth owners with analytical directional derivatives (`jvp`, `vjp`) | Safeguarded interface Newton, `linear_core_cached` LU reuse across constant `dt`, reverse-mode trajectory adjoints |
| **Complementarity (non-smooth)** | `LoadLine: Component` | Stick-slip friction, unilateral Hertz contact, latches, diodes (`line_ports`, `propose_on_line`) | Exact set-valued solve on the neighbour load line (`flow = released - compliance * effort`) via `TearStrategy::LoadLineWoodbury` |
| **Monolithic stage** | `StageResidual: Component` | Owners with internal algebraic/implicit stage unknowns (`residual`, `initial_guess`, `jvp_z`, `vjp_z`, `accept`) | Monolithic Newton-Krylov blocks (including zero-unknown condensed residuals like `GasCavity`) |

Declare the coarsest true `Class` for `Component::class(&self)`:
- `Class::ExactLinear` — exact affine map at fixed `dt_s` (enables cached LU with zero nonlinear iterations).
- `Class::Smooth` — smooth nonlinear response (`PortTangent` gives quadratic Newton convergence).
- `Class::Monotone1d` — scalar monotone relation (exact bracketed 1-D root solve).
- `Class::NonSmooth` — complementarity / switching / impact (`LoadLine` or hybrid `eval_guards`/`apply_reset`).

Declare `output_input_mask` and `output_nonlinear_mask` honestly whenever an output depends only on a subset of inputs or is linear in some inputs (for example a damper whose force is linear in velocity while its heat output is quadratic in velocity). Clearing those bits lets `fs-system` cache linear-core LU factors across steps.

---

## 2. Purity, Determinism, Zero-Alloc & Cancellation Rules

Every `Component` must obey five strict runtime invariants:

1. **System owns accepted state (`&self` immutability):** `propose(&self, old, dt_s, inputs, new, outputs, cx)` reads `&old` and overwrites `&mut new` **without reading prior contents of `new`** (stale-candidate overwrite is tested by `check_component`). Retries, rejected trials, and step halvings must leave zero observable side effects.
2. **Bitwise determinism:** Identical `(old, dt_s, inputs)` produce bit-identical `(new, outputs, Proposal)` on the same ISA. No `HashMap` iteration order dependence, no wall-clock calls, no unseeded RNG.
3. **Zero warm-step heap allocations:** `propose`, `jvp`, `vjp`, `propose_on_line`, and `residual` must allocate **0 bytes** on the warm path (use fixed arrays, `Copy` scratch structs, or pre-sized state buffers). Verify with `fs_ports::component::conformance::check_zero_alloc_propose`.
4. **Bounded cancellation (`Cx`):** Poll `cx.checkpoint()` at entry and at bounded tile/iteration boundaries inside every inner loop. Refusing on cancellation must never partially mutate accepted state.
5. **Durable snapshot identity (`StateIdentityCharterV2`):** Any component participating in checkpoint/resume declares `const STATE_CHARTER: Option<StateIdentityCharterV2>`, implements deterministic `encode_state` / `decode_state` word codecs, and folds every physics-defining parameter into `identity_words`.

---

## 3. Port Sign Conventions & Thermodynamic Receipts

- **Carriers:** `Carrier::Power(PortKind)`, `Carrier::Heat`, `Carrier::Signal`, `Carrier::Stream`.
- **Sign convention:** Flow, heat rate, and mass/enthalpy stream rates are **positive into the owner**.
- **Step-average energy:** Inputs are held constant over `dt_s`; returned conjugate outputs are step averages so `PortSpec::energy_in_j` has equal magnitude and opposite sign across every lossless bond.
- **First & Second Law Closure (`Receipt`):** Every accepted `Proposal::Accept(Receipt)` reports:
  - `stored_energy_j(&new) - stored_energy_j(&old)` vs `sum(energy_in_j) - dissipated_j - numerical_loss_j` (checked by `fs_ports::component::audit_step`).
  - `dissipated_j >= 0.0` for passive components (physical irreversibility: viscosity, Joule heat, friction, plastic work).
  - `numerical_loss_j`: honest booking of any discretization work mismatch; exact discrete-gradient / symplectic schemes report `0.0`.
  - `stored_entropy_j_per_k` and `entropy_gen_j_per_k >= 0.0` for thermal/thermomechanical/gas owners.
  - `stored_mass_kg` and `stored_carried_quantity` for stream/species owners (`StreamBasis` fixes enthalpy datum at seal time).

---

## 4. Adopting the Conformance Kit & Oracle Gate

Before registering a `Component` in `LoweringRegistry`, pass all three verification gates:

### 4.1 Conformance Kit (`crates/fs-ports/src/component/conformance.rs`)

```rust
use fs_ports::component::conformance::{
    check_component, check_port_tangent, check_zero_alloc_propose,
};

// 1. Mandatory core contract (purity, stale-new overwrite, cancellation, audit_step,
//    admit, output masks, STATE_CHARTER round-trip):
check_component(&comp, &state0, dt_s, &inputs, &cx)?;

// 2. If implementing PortTangent (finite-difference jvp/vjp & adjoint inner-product check):
check_port_tangent(&comp, &state0, dt_s, &inputs, &cx)?;

// 3. Hot-path zero-allocation check (0 allocations during warm propose):
check_zero_alloc_propose(&comp, &state0, dt_s, &inputs, &cx)?;
```

Add `check_load_line`, `check_stage_residual`, `check_exact_linear`, or `check_reset` matching the tiers implemented.

### 4.2 Independent Oracle Row (`data/validation/component_oracles.json`)

`LoweringRegistry::register_*_verified` refuses any Component that lacks a validated row in [`data/validation/component_oracles.json`](../data/validation/component_oracles.json). The row must cite an **independent analytic, manufactured, or measured oracle** (never `self_consistency`), its test name, measured error vs tolerance, and convergence order where applicable.

### 4.3 Registering a Lowering Constructor (`crates/fs-system/src/lowering/`)

1. Add a thin owner adapter module under `crates/fs-system/src/lowering/owners/<owner>.rs` that reads dimensions from geometry and material/interface properties from `CardStore` (recording provenance via `Scoped::declare` / `Scoped::derive`).
2. Register the slot via `registry.register_part_verified(...)`, `register_interface_verified(...)`, `register_joint_verified(...)`, or `register_group_verified(...)` inside `owners::try_register_owners`.
3. Regenerate [`docs/ASSEMBLY_REFERENCE.md`](ASSEMBLY_REFERENCE.md) so `xtask check-docs` and the live registry sync test pass.

---

## 5. Worked Examples: The Five Reference Slices

Each slice below proves one structural class of coupling end-to-end on the frozen v1 contract:

| Slice | Physics pattern | Reference Component(s) | Conformance & integration test |
| --- | --- | --- | --- |
| **A** | Staggered 3-D rigid-body damping, viscoelastic memory & thermal timeline | [`crates/fs-mbd/src/component/network.rs`](../crates/fs-mbd/src/component/network.rs) (`ViscousNetwork`), [`crates/fs-thermal/src/component.rs`](../crates/fs-thermal/src/component.rs) (`ThermalTimeline`) | [`crates/fs-system/tests/viscous_network_slice.rs`](../crates/fs-system/tests/viscous_network_slice.rs), [`crates/fs-system/tests/thermal_timeline_slice.rs`](../crates/fs-system/tests/thermal_timeline_slice.rs) |
| **B** | Compressible gas cavity, zero-unknown `StageResidual`, reversing streams | [`crates/fs-gas/src/component.rs`](../crates/fs-gas/src/component.rs) (`GasCavity`), [`crates/fs-gas/src/phase_exchange.rs`](../crates/fs-gas/src/phase_exchange.rs) (`LiquidPool`, `StefanPhaseTransfer`) | [`crates/fs-system/tests/gas_cavity_slice.rs`](../crates/fs-system/tests/gas_cavity_slice.rs), [`crates/fs-system/tests/gas_family_migration.rs`](../crates/fs-system/tests/gas_family_migration.rs) |
| **C** | Non-smooth unilateral Hertz contact, dry friction (`LoadLine`), adhesion | [`crates/fs-dcontact/src/component.rs`](../crates/fs-dcontact/src/component.rs) (`ContactInterface`), [`crates/fs-contact/src/normal_patch/adhesive/component.rs`](../crates/fs-contact/src/normal_patch/adhesive/component.rs) (`JkrAdhesion`) | [`crates/fs-system/tests/contact_family_migration.rs`](../crates/fs-system/tests/contact_family_migration.rs), [`crates/fs-system/tests/pose_gap.rs`](../crates/fs-system/tests/pose_gap.rs) |
| **D** | Real-time 48 kHz modal shell strike (`LoadLineWoodbury` + `ModalBank`) | [`crates/fs-nlmodal/src/component.rs`](../crates/fs-nlmodal/src/component.rs) (`ModalStructure`), [`crates/fs-system/src/elements/modal_bank.rs`](../crates/fs-system/src/elements/modal_bank.rs) (`ModalBank`) | [`crates/fs-system/tests/modal_strike_slice.rs`](../crates/fs-system/tests/modal_strike_slice.rs), [`examples/assemblies/drum_strike.fsim`](../examples/assemblies/drum_strike.fsim) |
| **E** | Non-matching 3-D FE/LBM mapped field coupling (`PortSpec::heat_field`, `DualityMetric`) | [`crates/fs-conduction/src/component.rs`](../crates/fs-conduction/src/component.rs) (`ConductionBody`), [`crates/fs-lbm/src/conjugate/component.rs`](../crates/fs-lbm/src/conjugate/component.rs) (`VoxelChtDomain`) | [`crates/fs-system/tests/owner_component_oracles.rs`](../crates/fs-system/tests/owner_component_oracles.rs), [`examples/assemblies/pires_fonseca_laminar_fin_cht.fsim`](../examples/assemblies/pires_fonseca_laminar_fin_cht.fsim) |

---

## 6. Component v1 Guarantees Checklist

Before opening a review or closing a migration bead, confirm every line:

- [ ] Pure Rust, `#![deny(unsafe_code)]`, zero forbidden external runtime dependencies (`xtask check-deps` & `xtask check-layers` pass).
- [ ] `propose` never mutates `self`, never reads prior contents of `new`, and allocates **0 bytes** on the warm path (`check_zero_alloc_propose`).
- [ ] Cancellation checked via `cx.checkpoint()` at bounded intervals.
- [ ] First-law energy balance (`audit_step`) and non-negative dissipation / entropy generation close to tolerance; any numerical mismatch booked honestly in `numerical_loss_j`.
- [ ] `output_input_mask` and `output_nonlinear_mask` accurately reflect port dependencies (verified by `check_component`).
- [ ] `STATE_CHARTER`, `encode_state`, `decode_state`, and `identity_words` bind all physics-defining parameters if checkpointable.
- [ ] `check_component` and all applicable tier checks (`check_port_tangent`, `check_load_line`, `check_stage_residual`) pass.
- [ ] Independent (non-`self_consistency`) oracle row added to `data/validation/component_oracles.json`.
- [ ] Lowering constructor registered via `register_*_verified` and [`docs/ASSEMBLY_REFERENCE.md`](ASSEMBLY_REFERENCE.md) regenerated (`xtask check-docs` passes).
