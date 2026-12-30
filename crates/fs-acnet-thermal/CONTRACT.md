# CONTRACT: fs-acnet-thermal

## Purpose and layer

`fs-acnet-thermal` is a Layer `L3` crate for conductor temperatures and network
currents that agree with each other (franken_electrician bead B-W1-THERM-01B),
and for whether the conductors stay there (B-W1-THERM-01S). A conductor's resistance rises with its temperature, its heat
with its resistance and current, and the currents depend on every resistance in
the network.

It holds the iteration and the stability search. The currents are `fs-acnet`'s
and the temperatures `fs_convection::cable`'s, or `fs_convection::cable_section`'s
for cables in insulation. `fs-acnet` keeps no dependency on
material models, `fs-convection` none on networks, and a command-line verb that
needs both calls this crate instead of iterating itself.

Runtime dependencies: `fs-acnet`, `fs-convection`, `fs-exec`, `fs-la`,
`fs-math`. Tests also use `fs-alloc` and `fs-conduction`.

## Public types and semantics

- `Installation`: cables in one place, and one `ConductorRun` for each of their
  conductors: the network element, its conductor and the length in that place.
  `Cables::Air` holds round cables with their raceway, surroundings and
  `CableUncertainty`. `Cables::Insulation` holds a cross-section
  (`SectionProblem`), the parts of it that are conductors, and its
  `SectionUncertainty`. Every `current_a` in the request is zero, since the
  network gives the currents; `added_w_per_m` stays.
- `solve_electrothermal(spec, installations, controls, cx)` settles both
  problems from the surrounding air's temperature. A bound conductor's
  resistance is the sum over its runs of the cable's resistance per metre times
  the length. It is added to the element, which must state none of its own for
  that conductor. An `Impedance` and each conductor of a `Series` branch can be
  bound. One conductor may run through several places.
- `ElectrothermalReport::estimate` is at the stated values. `upper` takes every
  cable's uncertain inputs at the end that leaves it warmer for its current and
  solves the network again at those temperatures. The network keeps the stated
  resistances in both. A conductor in insulation has the highest temperature of
  `Section::ends`, with the last change between two meshes added.
- `ElectrothermalReport::gain` is the spectral radius of the undamped map's
  Jacobian at the estimate, by power iteration with central differences. It
  describes the iteration: above 1 the undamped iteration drifts away from the
  state.
- `ElectrothermalControls` has no defaults. `loads: None` solves a linear
  network; a network with ZIP loads needs its nonlinear controls.
- `stability::classify(balance, question, controls, cx)` decides from the energy
  balance `C dT/dt = P(T) - Q(T)` what the conductors do at the full current.
  `ConductorBalance` is that balance for a request of `solve_electrothermal` and
  each run's heat capacity; `EnergyBalance` is the trait behind it. Outcomes:
  - `EquilibriumWithinLimit`, `EquilibriumAboveLimit`: a stable equilibrium,
    with its linearization.
  - `UnstableEquilibrium`: an equilibrium that a disturbance grows from, and the
    transient that shows what happens instead. It is no operating point.
  - `RunawayDemonstrated`: a trajectory along which a conductor passed its limit
    while it only warmed, at a stated least rate.
  - `CardDomainExhausted`: a stated table ended first. Neither runaway nor the
    absence of an equilibrium beyond the table. The trajectory stops where a step
    that would warm by a tenth of `transient_tolerance_k` still leaves the table.
- `stability::march` is the transient alone, from a declared start.

## Invariants

- The temperatures the reported network was solved at and the ones its currents
  give differ by at most `temperature_tolerance_k`; `remaining_change_k` is the
  difference that was left.
- Damping changes whether the iteration settles, never the state it settles at.
- No partial result.
- The equilibrium that `classify` reports is the one the unloaded state becomes
  as the heat rises from zero to that of the full current. Where the branch ends
  first, at a fold or at a table, the transient decides. `Question::near_k` asks
  about another equilibrium by name.
- Stability is the sign of the largest real part among the eigenvalues of
  `C^-1 (D - G)`, `D = dP/dT` through the network and `G = dQ/dT` between the
  conductors. Where `D - G` is symmetric, Cholesky must agree, and there the
  heat capacities play no part. No iteration's gain enters.
- Runaway is reported only with its trajectory.

## Error model

- `Invalid`: the request states a quantity twice, not at all, or out of range.
- `Network`, `Cable`, `Section`: a refusal of the solver that made it. A missing
  uncertainty row is that solver's `MissingInput`, by name.
- `CurrentNotComputed`: the network leaves a bound conductor's current
  undetermined.
- `OutsideResistance`: an iterate left a conductor's resistance table. An
  iterate is not a state, so this says nothing about one.
- `NumericalNonconvergence`: the iteration did not settle. It is neither
  runaway nor the absence of a steady state. A test holds an installation with
  an ordinary balance near 340 K whose undamped iteration swings between about
  326 and 454 K for ever.
- `Cancelled`.
- `StabilityError::NumericalNonconvergence`: Newton's method, the linearization
  or the time steps did not finish. `StabilityError::Undecided`: the transient
  was still moving at the stated time. Neither says anything about the
  conductors.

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
both conductors of a series branch, and one conductor through two places. A wire
in insulation settles where Kennelly's closed form puts it, and at the upper
state where the form with the rows applied does. The
gain is compared with a finite-difference Jacobian built from the two public
solvers on three cables in one raceway. The diverging iteration is the planted
case.

The same file classifies that installation as stable, with the rate the hand
laws give. A conductor with a steep resistance and a held current has a lowest,
a middle and a highest state: the middle one is unstable, and past the lowest
branch's end the conductor passes its limit. Three cables follow a Runge-Kutta
integration of the hand laws.

`tests/stability.rs` has balances with closed forms: Counterexample D of the
franken_electrician plan (a stable state whose naive iteration has slope -2),
both states of a quadratic, the time to run away past its fold, tables that end
early, and a pair of conductors whose heat capacities decide.

## No-claim boundaries

- `solve_electrothermal` is steady state only and says nothing about physical
  stability or runaway.
- The transient has constant sources, and only the conductors store heat: the
  insulation, raceway and air follow them at once. Its times are not those of a
  real installation, which warms more slowly.
- `stability` works at the cables' stated values, without their uncertainty, and
  makes no difference between a fold and a branch that a larger step could not
  follow: both hand over to the transient.
- `gain` is no stability margin of the installation.
- `upper` holds no allowance for uncertain loads or sources, or for what an
  uncertain resistance does to the currents.
- Skin and proximity effects, and metal-sheath losses, are the caller's: in the
  resistance table and `added_w_per_m`.
- Everything `fs_convection::cable` does not claim about its films, raceway
  coefficients and air properties.
