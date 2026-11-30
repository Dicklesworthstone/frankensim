# fs-howe-wasm — CONTRACT

Layer: L6 browser boundary. This standalone workspace follows the narrow
patent-binding pattern while leaving generic joint semantics in `fs-mbd`.

## Purpose and layer

Layer: **L6 browser boundary**. This crate exposes two surfaces for Elias
Howe's US 4,750 sewing machine:

1. **Convergence-architecture dynamic lockstitch machine (`HoweSewingSystem` /
   `HoweDynamicMachine`)**: composes three independently conformant
   `fs_ports::component::Component`s with `PortTangent`s inside a sealed
   `fs_system::System` (`MainShaftFlywheelComponent`, `NeedleThreadComponent`,
   and `ShuttleTroughComponent` on `fs_mbd::articulated::JointModel::prismatic`),
   auditing First- and Second-Law balance in `fs_system::Ledger`.
2. **Legacy kinematic topology surface (`howe_topology_step`)**: binds the
   source-bounded US 4,750 joint topology owned by `fs_mbd::howe` unchanged.

## Public types and semantics

| Entry | Kind | Contract |
|---|---|---|
| `HoweDynamicMachine` (`new`, `with_assembly`, `set_drive_enabled`, `step(duration_s)`, `snapshot_json`) | wasm + native | Convergence-architecture 3-component `fs_system::System` (`MainShaftFlywheelComponent`, `NeedleThreadComponent`, `ShuttleTroughComponent`) with dynamic shuttle K mass on prismatic trough I, leather picker compliance, cloth piercing drag, and physical Claim 1 lockstitch loop crossing + First-/Second-Law closure in `fs_system::Ledger`. Explicit 1846 engineering reference card; returns `{"ok":{...}}` or typed `{"refusal":{...}}`. |
| `howe_topology_step(...) -> String` | wasm + native | Admits a finite main-shaft angle, normalized loop slack in `[0,1]`, and Claim 1 presence; returns generic joint axes, normalized coordinates, phase predicates, and the two printed local dimensions in `{"ok":{...}}`; every refusal uses `{"refusal":{...}}`. |

## Invariants

1. Seven scalar joint coordinates are constrained by the printed cams and
   linkages to one prescribed main-shaft drive coordinate.
2. The curved needle remains part of the vibrating arm, shuttle K remains on a
   prismatic axis in trough I, and baster plate H owns the cloth feed.
3. The 1/8-inch needle-eye offset and 3/4-inch baster-point pitch are the only
   source dimensions returned.
4. Normalized loop slack and a counterfactual Claim 1 offset are presentation
   controls, not historical measurements.

## Error model

`input-outside-domain` refuses non-finite input or loop slack outside `[0,1]`.
`multibody-refusal` preserves an unexpected generic joint-owner refusal. Each
refusal includes a concise repair.

## Determinism class

The topology query is pure and byte-identical for identical inputs on the
same build. The dynamic handle advances its owned state from explicit
commands and step durations.

## Cancellation behavior

The topology query is bounded and synchronous. The dynamic handle uses
the composition kernel's clock-free gate during a synchronous step.

## Unsafe boundary

None (`#![forbid(unsafe_code)]`). Dependencies are Franken-only (`fs-alloc`,
`fs-exec`, `fs-ga`, `fs-mbd`, `fs-ports`, `fs-system`) plus target-specific
`wasm-bindgen`, `asupersync` (`wasm-browser-prod`), and `getrandom` (`wasm_js`)
on `wasm32`.

## Feature flags

The crate has zero Cargo feature flags. The browser dependencies are
target-selected on `wasm32`.

## Conformance tests

Native tests cover `fs-ports` `check_component` + `check_port_tangent` on all
three dynamic components, emergent lockstitch formation vs. Claim 1 removal,
unpowered coast-down energy-to-heat conversion and `< 1e-8 J` ledger closure,
plus legacy topology axes, loop passage, printed dimensions, and invalid-input
refusal.

## No-claim boundaries

US 4,750 prints only the `1/8 in` needle-eye offset and `3/4 in`
baster-point pitch; `HoweMachineCard::nominal_1846_lockstitch` is an explicit,
user-overridable engineering reference card, not a calibrated surviving-machine
or thread-breakage model.
