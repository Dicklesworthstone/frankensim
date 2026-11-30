# fs-edison-wasm — CONTRACT

Layer: L6 browser boundary. This standalone workspace is a narrow patent
binding around the generic `fs-conduction` incandescent radiative balance.

## Purpose and layer

Admit the declared operating-point inputs used by the US 223,898 exhibit and
serialize `fs_conduction::incandescent::solve_incandescent_radiative_balance`
for browsers. The generic crate owns the law; this crate owns only admission
and stable envelope serialization.

## Public types and semantics

| Entry | Kind | Contract |
|---|---|---|
| `edison_radiative_step(...) -> String` | wasm + native | Accepts voltage, hot resistance, radiating area, emissivity, and ambient temperature in SI; returns current, Joule power, equilibrium temperature, rerun radiative power, and closure in `{"ok":{...}}`; every invalid domain returns `{"refusal":{...}}`. |

## Invariants

1. `V²/R` is balanced against `εσA(T⁴ - T_ambient⁴)` using the generic
   `fs-conduction` Stefan-Boltzmann constant.
2. The boundary never invents resistance, filament dimensions, emissivity, or
   ambient temperature. Every one crosses the call explicitly.
3. Returned energy closure is re-evaluated from the returned temperature.
4. Input refusal never returns an `ok` payload or silently clamps a quantity.

## Error model

Refusals distinguish non-finite input, negative voltage, non-positive
resistance/area/ambient temperature, and emissivity outside `(0,1]`. Each
refusal carries a repair.

## Determinism class

The query is pure and deterministic for identical inputs on the same build.

## Cancellation behavior

The synchronous, closed-form query runs to completion at the call boundary.

## Unsafe boundary

Unsafe Rust is forbidden.

## Feature flags

The crate has zero Cargo feature flags. The wasm binding is selected by target
architecture.

## Conformance tests

The native unit tests check radiative balance closure, the response to changed
voltage, and refusal for invalid emissivity and unrepresentable JSON numbers.

## No-claim boundaries

This rung omits lead conduction, residual-gas conduction, convection,
temperature-dependent resistance, material aging, useful visible-light
efficacy, and lifetime. The US 223,898 source prints resistance and geometry
examples but not a calibrated commercial operating point; exhibit choices are
identified as declared or illustrative inputs.

Classification: **closed-form illustration** — steady equilibrium radiative
balance with zero time-integrated dynamics.
