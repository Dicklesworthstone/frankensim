# CONTRACT: fs-otis-wasm

## Purpose and layer

Layer: **L6 WASM boundary**. This crate exposes Elisha Otis's US 31,128
hoisting apparatus in two surfaces:

1. **Convergence-architecture dynamic safety elevator (`OtisSafetySystem` /
   `OtisDynamicElevator`)**: composes five independently conformant
   `fs_ports::component::Component`s with exact `PortTangent`s inside a sealed
   `fs_system::System` (`WindingDrumComponent`, `HoistRopeComponent`,
   `LeafSpringPawlComponent`, `PlatformRailComponent`, and
   `RackPawlContactComponent`), validating the vertical guide-rail axis through
   `fs-mbd::articulated::JointModel::prismatic` and auditing First- and
   Second-Law balance in `fs_system::Ledger`. Claim 3 brake arrest/runaway and
   Claim 4 opposite-wound counterpoise hoist work savings emerge strictly from
   winding-drum inertia, belt slip, brake friction, and gravity.
2. **Legacy kinematic topology surface (`otis_topology_step`)**: exposes the
   source-bounded US 31,128 topology predicates owned by `fs-mbd::otis`
   unchanged for backward compatibility pending owner deletion ruling.

## Public types and semantics

- `OtisDynamicElevator` (`new`, `with_assembly`, `set_drive`, `set_stop_rope`,
  `cut_rope`, `step(duration_s)`, `snapshot_json`) advances the sealed
  `fs_system::System` and returns `{"ok":{...}}` telemetry (elevation, velocity,
  acceleration, rope tension, pawl angle, engaged tooth elevation, rack arrest
  force, drop distance, engagement time, and `fs_system::Ledger` residuals and
  sink heats) or a typed `{"refusal":{...}}` envelope.
- `otis_topology_step(...) -> String` evaluates one normalized source-order
  topology state and returns `{"ok":{...}}` or `{"refusal":{...}}`.

## Invariants

- On `OtisDynamicElevator`, `duration_s` must be finite and in `(0, 2.0]` s.
  Cutting the rope removes only the hoist rope connection; pawl swing, rack
  tooth contact, drop distance, deceleration, and arrest heat emerge from
  dynamics with no scripted catch or free-fall flags. Patent-claim
  counterfactuals (`has_pawls`, `has_leaf_spring`, `has_brake_interlock`,
  `has_counterpoise`) are assembly edits.
- On `otis_topology_step`, invalid travel coordinates or drive commands return
  a typed refusal envelope.

## Error model

The topology entry refuses invalid travel or drive commands. The dynamic
handle returns a typed refusal for a disallowed duration or failed system
step.

## Determinism class

Topology reads depend on the admitted arguments. Dynamic replay depends on
the initial assembly and explicit command and duration sequence.

## Cancellation behavior

Calls are synchronous, deterministic, perform no I/O, start no threads or
tasks, and commit atomically through `fs_system::System` under a clock-free
`CancelGate` and `ArenaPool`.

## Unsafe boundary

`#![forbid(unsafe_code)]`. Dependencies are Franken-only (`fs-alloc`,
`fs-exec`, `fs-ga`, `fs-mbd`, `fs-ports`, `fs-system`) plus target-specific
`wasm-bindgen`, `asupersync` (`wasm-browser-prod`), and `getrandom` (`wasm_js`)
on `wasm32`.

## Feature flags

The crate has zero Cargo feature flags. The browser dependencies are
target-selected on `wasm32`.

## Conformance tests

Native tests check the emitted joints, hook-lock and rope-failure
counterfactual, arrest after cutting the dynamic rope, and refusal of invalid
commands and step durations.

## No-claim boundaries

US 31,128 (1861) prints no historical masses, spring rates, stopping distances,
engagement times, power, or dimensions. `OtisElevatorCard::nominal_1861_freight`
is an explicit, user-overridable engineering reference card using structural
carbon-steel elastic properties from
`data/matdb/seed-v1/steel-a36-onlinemetals-reference`; it does not claim
historical Crystal Palace measurements, 3D multi-tooth fracture, or rope
whipping wave dynamics.
