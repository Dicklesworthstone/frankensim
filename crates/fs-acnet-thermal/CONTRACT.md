# CONTRACT: fs-acnet-thermal

## Purpose and layer

`fs-acnet-thermal` is a Layer `L3` crate for one job: conductor temperatures
and network currents that agree with each other (franken_electrician bead
B-W1-THERM-01B). A conductor's resistance rises with its temperature, its heat
with its resistance and current, and the currents depend on every resistance in
the network.

It holds the iteration and nothing else. The currents are `fs-acnet`'s and the
temperatures `fs_convection::cable`'s. `fs-acnet` keeps no dependency on
material models, `fs-convection` none on networks, and a command-line verb that
needs both calls this crate instead of iterating itself.

Runtime dependencies: `fs-acnet`, `fs-convection`, `fs-exec`. Tests also use
`fs-alloc`, `fs-conduction` and `fs-math`.

## Public types and semantics

- `Installation`: cables in one place (`CableProblem`, with its raceway and
  surroundings), their `CableUncertainty`, and one `ConductorRun` for each
  cable: the network element, its conductor and the length in that place. Every
  `current_a` in the request is zero, since the network gives the currents;
  `added_w_per_m` stays.
- `solve_electrothermal(spec, installations, controls, cx)` settles both
  problems from the surrounding air's temperature. A bound conductor's
  resistance is the sum over its runs of the cable's resistance per metre times
  the length. It is added to the element, which must state none of its own for
  that conductor. An `Impedance` and each conductor of a `Series` branch can be
  bound. One conductor may run through several places.
- `ElectrothermalReport::estimate` is at the stated values. `upper` takes every
  cable's uncertain inputs at the end that leaves it warmer for its current and
  solves the network again at those temperatures. The network keeps the stated
  resistances in both.
- `ElectrothermalReport::gain` is the spectral radius of the undamped map's
  Jacobian at the estimate, by power iteration with central differences. It
  describes the iteration: above 1 the undamped iteration drifts away from the
  state.
- `ElectrothermalControls` has no defaults. `loads: None` solves a linear
  network; a network with ZIP loads needs its nonlinear controls.

## Invariants

- The temperatures the reported network was solved at and the ones its currents
  give differ by at most `temperature_tolerance_k`; `remaining_change_k` is the
  difference that was left.
- Damping changes whether the iteration settles, never the state it settles at.
- No partial result.

## Error model

- `Invalid`: the request states a quantity twice, not at all, or out of range.
- `Network`, `Cable`: a refusal of the solver that made it. A missing
  uncertainty row is `CableError::MissingInput`, by name.
- `CurrentNotComputed`: the network leaves a bound conductor's current
  undetermined.
- `OutsideResistance`: an iterate left a conductor's resistance table. An
  iterate is not a state, so this says nothing about one.
- `NumericalNonconvergence`: the iteration did not settle. It is neither
  runaway nor the absence of a steady state. A test holds an installation with
  an ordinary balance near 340 K whose undamped iteration swings between about
  326 and 454 K for ever.
- `Cancelled`.

## Determinism class

Bitwise deterministic for a given input on a given ISA: a fixed order of
installations and cables, and the two solvers' own determinism.

## Cancellation behavior

Every evaluation of the map polls `Cx::checkpoint`, and both solvers poll inside
it. A cancelled request returns `Cancelled`.

## Unsafe boundary

None.

## Feature flags

None.

## Conformance tests

`tests/fixed_point.rs`. The reference side has its own film, radiation and
conduction laws and its own circuit equations, and finds each state by
bisection: one conductor with a resistive load, one with a constant-power load,
both conductors of a series branch, and one conductor through two places. The
gain is compared with a finite-difference Jacobian built from the two public
solvers on three cables in one raceway. The diverging iteration is the planted
case.

## No-claim boundaries

- Steady state only. Nothing about physical stability, runaway or how long the
  temperatures take.
- `gain` is no stability margin of the installation.
- `upper` holds no allowance for uncertain loads or sources, or for what an
  uncertain resistance does to the currents.
- Skin and proximity effects, and metal-sheath losses, are the caller's: in the
  resistance table and `added_w_per_m`.
- Everything `fs_convection::cable` does not claim about its films, raceway
  coefficients and air properties.
