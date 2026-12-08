# CONTRACT: fs-kitchen

## Purpose and layer

`fs-kitchen` is an **L3 (FLUX)** domain component crate holding the 9 reusable commercial
kitchen `fs_ports::Component` v1 / `PortTangent` elements extracted from `fs-system` under
bead `frankensim-rc-1109-root-3gc12.10.6` so the composition kernel stays strictly
domain-neutral.

It depends only on `fs-exec`, `fs-math`, and `fs-ports` by default, and registers its
kitchen interface adapters externally into `fs-system::lowering::LoweringRegistry` behind
the opt-in `lowering` feature flag.

## Public types and semantics

- **Dynamic interfaces (`dynamic`):**
  - `ModulatedConductance` — T1 signal-modulated thermal conductance (`Q = u * G_max * (T_a - T_b)`, `u in [0, 1]`).
  - `PourValve` — T2 conservative multi-species stream pour/dispense valve (`mdot = u * K_v * dP`).
  - `StreamBasisEmbedder` — T2 conservative subset-to-superset stream basis embedder refusing reverse flow of absent species.
  - `EnthalpyDatumAdapter` — exact constant enthalpy-reference shift (e.g. `H2O_IF97_TO_JANAF_298K_J_KG`).
- **Hysteretic safety interlocks (`safety`):**
  - `HighLimitThermostat` / `HighLimitState` (including `UL197_FRYER_HIGH_LIMIT_K` latching and deadband presets).
  - `DryBoilCutoff` / `DryBoilState` (level/temperature hysteretic dry-boil interlock).
- **Commercial utility networks (`utilities`):**
  - `BreakerPanelComponent` / `BreakerPanelState` (1-phase and 3-phase NEC 210.20 + `I^2 t` trip).
  - `UtilityDemandMeterComponent` / `UtilityDemandMeterState` (exact 15-minute / configurable rolling demand window with Neumaier compensated summation).
  - `GasManifoldComponent` / `GasManifoldState` / `GasFuel` (Darcy-Weisbach manifold drop & burner BTU delivery, `INCHES_WC_TO_PA`, `NG_THERMS_PER_M3`).
- **Errors (`common`):** `KitchenElementError`.
- **External lowering plugin (`lowering`, feature `lowering`):**
  - `register_kitchen_oracles(registry: &mut LoweringRegistry)`
  - `register_kitchen_components(registry: &mut LoweringRegistry)` (registers `InterfaceKindTag::ThermalContact` family `"kitchen-modulated-conductance"` onto `fs_kitchen::dynamic::ModulatedConductance`).

## Invariants

- All 9 components implement `fs_ports::component::Component` v1 and `PortTangent` (`jvp`/`vjp`).
- Energy, mass, species, and entropy conservation receipts close within first-order roundoff (`64 * f64::EPSILON * scale`).
- `ModulatedConductance` preserves second-law entropy generation `S_gen >= 0` for all `T_a, T_b > 0`, `u in [0, 1]`.
- `StreamBasisEmbedder` refuses datum mismatches and reverse flow carrying non-zero absent species.
- `BreakerPanelComponent` admits only `phases == 1` or `phases == 3`.
- All 9 components declare literal `StateIdentityCharterV2` charters owned by `fs-kitchen::*`.

## Error model

All invalid physical parameters, non-finite inputs, vector length mismatches, invalid phase counts,
stream basis violations, enthalpy datum mismatches, reverse-flow absent species, and cancellation
signals return structured `KitchenElementError` values without panicking.

## Determinism class

`BitDeterministic` on identical ISA targets: all transcendental math routes exclusively through
`fs_math::det` (zero `.powi`/`.powf`/libm calls), and rolling demand integrals use explicit
Neumaier compensated summation (`common::Sum`).

## Cancellation behavior

Every `propose`, `jvp`, and `vjp` checks `cx.checkpoint()` before mutating outputs and returns
`Err(KitchenElementError::Cancelled)` on cancellation.

## Unsafe boundary

`#![deny(unsafe_code)]` crate-wide. Zero `unsafe` blocks.

## Feature flags

- `default = []`: zero dependency on `fs-system` or `fs-scenario`; builds only against `fs-exec`, `fs-math`, and `fs-ports`.
- `lowering`: enables `fs_kitchen::lowering` (`fs-system`, `fs-scenario`) for external plugin registration into `fs_system::lowering::LoweringRegistry`.

## Conformance tests

- `crates/fs-kitchen/tests/kitchen_elements.rs`: G0/G3 `check_component` + `check_port_tangent`, conservation, hysteresis, NEC 210.20 breaker trip, rolling 15-minute utility demand meter, Darcy-Weisbach gas manifold, and external `LoweringRegistry` plugin lowering tests (`cargo ltest -p fs-kitchen --all-features`).
- Downstream CLI and appliance verification in `crates/fs-cli/tests/kitchen_wave1_oracles.rs` and `crates/fs-cli/tests/kitchen_wave2a_stovetop_fryer.rs`.

## No-claim boundaries

- Outputs from commercial kitchen elements and downstream kitchen workflows are pre-operational
  engineering design screens, not regulatory HACCP certification, NSF/UL certification, or health
  department variance approvals.
- `fs-kitchen` does not own generic physics solvers, fluid/porous PDEs, or the composition kernel.
