# CONTRACT: fs-otto-wasm

## Purpose and layer

Layer: **L6 WASM boundary**. This crate exposes Nikolaus Otto's US 194,047
four-stroke gas engine in two surfaces:

1. **Convergence-architecture four-stroke engine (`OttoFourStrokeSystem` /
   `OttoDynamicEngine`)**: composes two independently conformant
   `fs_ports::component::Component`s with exact `PortTangent`s inside a sealed
   `fs_system::System` (`GasCylinderComponent` + `SliderCrankFlywheelComponent`),
   verified against `fs-mbd::otto` linkage closure and audited by
   `fs_system::Ledger` for First- and Second-Law closure.
2. **Legacy kinematic topology surface (`otto_topology_step`)**: exposes the
   source-bounded US 194,047 mechanism composition owned by `fs-mbd::otto`
   unchanged for backward compatibility pending owner deletion ruling.

## Public types and semantics

- `OttoDynamicEngine` (`new`, `with_compression_and_load`, `set_fuel_scale`,
  `step(duration_s)`, `snapshot_json`) advances the sealed `fs_system::System`
  and returns `{"ok":{...}}` telemetry (crank angle, emergent RPM, cylinder
  pressure/temperature/volume, cycle indicated work, emergent thermal
  efficiency, and `fs_system::Ledger` residuals and sink heats) or a typed
  `{"refusal":{...}}` envelope.
- `otto_topology_step(crank_angle_rad, crank_radius, connecting_rod_length,
  engine_rpm) -> String` returns the complete connected pose: joint axes,
  four-stroke phase, crank/wrist pin coordinates, rod angle and closure span,
  half-speed side-shaft angle, admission-slide coordinate, exhaust lift, and a
  normalized display governor pose.

Success returns `{"ok":{...}}`. Refusal returns
`{"refusal":{"code", "message", "repairs"}}` and never a partial success.

## Invariants

- All inputs must be finite; geometry must be positive and the rod must be
  longer than the crank radius.
- On `otto_topology_step`, engine speed is admitted only in `[0, 600]` rpm, the
  crank-to-wrist distance equals the caller-supplied rod length within binary64
  roundoff, and one independent crank drive determines all eight scalar joint
  coordinates.
- On `OttoDynamicEngine`, `duration_s` must be finite and in `(0, 5.0]` s;
  every `fs_system::System` step enforces First-Law energy balance and
  Second-Law non-negative entropy generation across the gas cylinder, flywheel,
  and named thermal sinks (`combustion_flame`, `exhaust_and_wall`,
  `brake_and_bearings`).

## Error model

Input or step errors return the `refusal` envelope. The dynamic handle
commits an accepted step through the system kernel.

## Determinism class

Topology poses depend on the admitted arguments. Dynamic replay depends on
the initial state and an explicit history of fuel commands and durations.

## Cancellation behavior

The calls are synchronous, deterministic, perform no I/O, start no threads or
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

Native tests check rod closure, exhaust lift against side-shaft phase,
geometry refusal, and thermodynamic cycles and bad durations on the dynamic
handle.

## No-claim boundaries

The patent prints no construction dimensions, mass, inertia, speed, load,
pressure, valve lift, governor setting, or efficiency. `OttoEngineCard::nominal_1877_four_stroke`
is an explicit, user-overridable engineering reference card modeled at ~1 L
Deutz stationary engine scale; caller dimensions on `otto_topology_step` are
display-scale geometry, and this boundary does not claim multi-dimensional
combustion CFD, valve-flow acoustics, bearing tribology, vibration, stress,
wear, or a historically measured Deutz test-stand operating point.
