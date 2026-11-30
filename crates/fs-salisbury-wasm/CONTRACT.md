# CONTRACT: fs-salisbury-wasm

## Purpose and layer

Layer: **L6 HELM/browser boundary**. This standalone crate exposes the
source-bounded US 4,921,293 hand composition from `fs-mbd` to a browser. The
generic owner remains `fs-mbd::salisbury`; this crate only admits scalar inputs
and serializes a stable JSON envelope.

## Public types and semantics

`salisbury_hand_step(t1_n, t2_n, t3_n, t4_n, radius_scale_m,
first_idler_fixed)` returns a JSON string containing either:

- `ok`: the palm-rooted three-digit parent graph, nine-joint/12-cable topology,
  three generic axes, one representative digit's four admitted SI tensions and
  radii, three source-law torques, Claim 1/2 predicates, and an explicit
  `historical_dynamics_available: false`; or
- `refusal`: a stable code, diagnostic, and repair.

## Invariants

- Cable tensions are finite and non-negative.
- The visitor-declared radius scale is finite and positive.
- The parent graph is exactly three palm-anchored serial three-joint chains.
- No partial or non-finite result is serialized.

## Error model

Invalid or nonfinite tension and radius inputs receive a refusal with the
admission code and a repair. Successful torque and topology share one
envelope.

## Determinism class

Successful output is a deterministic function of admitted inputs on the same
Rust/WASM toolchain.

## Cancellation behavior

The computation is bounded and synchronous. It starts no tasks, performs no
I/O, and has no cancellation seam.

## Unsafe boundary

Unsafe Rust is forbidden.

## Feature flags

The crate has zero Cargo feature flags. The browser binding is target-selected
on `wasm32`.

## No-claim boundaries

This boundary does not supply historic dimensions, link geometry, masses,
inertias, damping, motor limits, cable material, friction, contact mechanics,
grasp force, force closure, stability, speed, or hardware validation. The
radius ratios are explicitly illustrative visitor-study inputs.

## Conformance tests

Unit tests cover successful topology/torque serialization, the Claim 2 boolean
probe, and typed refusal for invalid physical inputs. `fs-mbd` owns the G0
equation and joint-topology tests.

Classification: **closed-form illustration** — static tendon torque relation
and joint topology with zero time-integrated dynamics.
