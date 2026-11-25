# CONTRACT: fs-demo-physics-wasm

Status: **v1 — live surface.** Browser boundary for the CMA-ES explainer
site's parametric wing and bridge demo physics. Own nested workspace;
wasm-bindgen confined to wasm32; native builds stay dependency-clean.

## Purpose and layer

Layer L6 browser surface for the explainer's parametric wing and bridge
analytic evaluators, preserving the site's TypeScript fallback mathematics.

## Public types and semantics

`wing_eval`, `bridge_eval`, and `demo_physics_kernel_version` are the wasm32
exports and return the versioned JSON envelopes documented below.

## Invariants

The exported formulas and display field names mirror the site's stated
fallback model; inputs are validated before an envelope is produced.

## Error model

Non-finite inputs, the out-of-domain inputs under "Refusal codes", and
non-finite calculated results return the listed typed refusal envelope.
Other inputs are not range-checked: the models bound some quantities without
refusing (see "Model floors").

## Determinism class

Deterministic for scalar inputs: no wall-clock or entropy is used.

## Cancellation behavior

None: each evaluator is a synchronous analytic calculation and this crate has
no cancellation protocol.

## Unsafe boundary

No unsafe boundary is claimed; the manifest forbids unsafe code.

## Feature flags

None are declared in the current manifest.

## Conformance tests

The native and wasm32 gates listed below cover refusal, invariant, and stated
model-behavior checks.

## No-claim boundaries

These are teaching and visualization surrogates, not certified structural or
aeroelastic analysis, time integration, or FEA.

## Purpose

Give the explainer site (cmaes_explainer) real FrankenSim-computed physics
for its two design-optimization demos. The formulas are a 1:1 port of the
site's TypeScript analytic models, so WASM-vs-fallback is provenance, not
behavior: same inputs produce the same displayed numbers either way.

No-claims: teaching/viz surrogates. NOT certified structural or aeroelastic
analysis; no time integration, no FEA.

## Public surface (wasm32 exports)

| Export | Signature | Returns |
|---|---|---|
| `wing_eval` | (aspect_ratio, sweep_deg, thickness_ratio, max_camber, camber_position, taper_ratio, family_id: u32, rib_count, cruise_mach) -> String | JSON envelope |
| `bridge_eval` | (span_m, sag_m, deck_stiffness, topology_id: u32, material_id: u32, suspender_count, tower_aspect, damping, truck_pos_m) -> String | JSON envelope |
| `demo_physics_kernel_version` | () -> String | `"fs-demo-physics-wasm 0.1.0"` |

## Envelope contract (frozen v1)

- wing success: `{"ok":{"kernel","liftCoeffCL","dragCoeffCD","inducedDragCDi",
  "profileDragCD0","waveDragCDw","liftToDragRatio","rootBendingMomentKNm",
  "wingMassKg","criticalMach","costScore"}}`
- bridge success: `{"ok":{"kernel","totalMassTons","maxVonMisesStressMPa",
  "maxDeflectionMm","cableTensionKN","flutterCriticalSpeedKmh",
  "yieldLimitMPa","isCompliant","costScore"}}`
- refusal: `{"refusal":{"code","message","ranked_repairs"}}`

Field names match the site's `WingAnalysisResult` / `BridgeAnalysisResult`,
including the site's display rounding, so the adapter is a straight spread.

## Model summary

Wing: 3D lifting-line lift slope with sweep/compressibility, Oswald induced
drag, form-factor profile drag, Korn drag-divergence Mach + Lock fourth-power
wave drag, half-wing root bending moment at the elliptical lift centroid
(cruise atmosphere ~35 kft), spar/skin/rib mass rollup.

Bridge: parabolic-cable tension H = wL²/8s with T = H·√(1+16(s/L)²), beam
deflection 5wL⁴/384EI with cable relief, point-load deck moment Pa(L−a)/L,
suspender-sized cable area (stress is a design output), simplified Selberg
flutter estimate, mass rollup, quadratic constraint penalties.

## Refusal codes

`input-non-finite` · `aspect-ratio-non-positive` · `span-non-positive` ·
`family-id-out-of-range` (0..=4) · `topology-id-out-of-range` (0..=4) ·
`material-id-out-of-range` (0..=3) · `non-finite-result`

No traps cross the boundary.

## Model floors

The evaluators keep the site's model floors, and none of them refuses:
- wing: the compressibility factor 1 − M² is floored at 0.05, so the lift
  slope stays finite from about Mach 0.975 up; Oswald efficiency is floored
  at 0.72; C_D is floored at 1e-4 in the L/D ratio;
- bridge: sag is floored at 2 m in the cable tension (the deflection uses
  the sag as given); cable area is floored at 0.005 m²; the truck position
  is clamped to the span; the flutter mass ratio is floored at 0.

## Determinism

Pure functions of scalar inputs: no wall-clock, no entropy. Same inputs ⇒
byte-identical envelope, native and wasm. Display fields carry the site's
rounding; `costScore` (the CMA-ES objective) is quantized to 1e-6 on both
sides of the boundary so sub-ULP libm differences between Rust and V8 cannot
flip rankings on near-ties.

## CI gates

`cargo check --locked --target wasm32-unknown-unknown` then
`wasm-pack build --target web --release`. Native tests: `cargo test`
(invariant and behavior checks, including sweep-raises-Mdd and
stiffer-deck-deflects-less).

Classification: **closed-form illustration** — standalone analytic teaching
surrogates with zero `fs-*` dependencies and disclosed model floors (no core
physics solve or time integration).
