# fs-extremum CONTRACT

## Purpose and layer

Layer: **L4**. A bounded search for the least favourable admissible state of one
quantity (FE B-W1-EXTREMA-02, FE plan §6.21, FS-K24). It composes `fs-dfo`'s
DIRECT and differential evolution and calls the model as a black box, so no
physics crate depends on it and it depends on none. `frankensim extremum`
(`fs-cli`) searches `fs-acnet` networks with it.

Endpoint rules fail in general networks: a neutral current can be zero with both
legs short and with both long, and largest with one of each; a load can take most
power inside its range; a hazard can be worst just short of a device's pickup.

## Public types and semantics

- `Domain`: independent `Dimension`s (`lo`, `hi`, `nominal`) and a list of modes,
  the first nominal. Inputs that move together are one dimension the model uses
  more than once. A mode is one admissible combination of discrete states;
  combinations that cannot occur are not listed.
- `Plan`: which end is unfavourable (`Sense`), the `Method`, the budget, and an
  optional limit beyond which a state is a counterexample.
- `search` calls the model with a mode and a point. The model answers with an
  `Observation` (the value and the state it belongs to, such as a tap position)
  or its own refusal code.
- `Method::Exhaustive` evaluates every mode of a domain without ranges.
  `Corners` evaluates the corners of the box in every mode. `Direct` and
  `DifferentialEvolution` evaluate the nominal points and the corners (at most
  half the budget), then search inside the box of each mode.
- Where a mode's points belong to more than one state, a fifth of the mode's
  share closes in on the boundaries: from the worst point of each state (worst
  first, at most eight) towards the nearest point of another, by halving. Both
  sides are in `Extremum::thresholds`.
- `Extremum::minimal` is the worst state with its mode and each input put back to
  nominal while it stays beyond the limit, or, without a limit, while it stays
  within 1e-9 of the worst value. Its evaluations are on top of the budget.
- `MethodLabel` and `ResultKind`: a finite set with every member evaluated is
  `ExactDiscreteExtremum`. Everything else is `ObservedExtremum`.

## Invariants

- `ResultKind` comes only from `MethodLabel::kind`, and `Extremum`'s label is
  private: a search or a corner set cannot carry another kind.
- An enumeration in which a member was refused or not reached is labelled
  `SampledStress`.
- Every mode is searched on its own share of the budget.
- A refused or non-finite answer never becomes a value. It is counted by its code
  in `Coverage::refused`.
- `Extremum::minimal` is `None` when a limit was stated and no evaluated point is
  beyond it.

## Error model

`ExtremumError`: `Input` (the domain or plan cannot be searched; the model is not
called), `Cancelled`, `NothingEvaluated` (the model refused every point, with its
codes) and `Optimizer`.

## Determinism class

Deterministic. Points are evaluated one at a time in an order fixed by the
domain, the plan and the model's answers; the first of equal values is kept.
`Direct` draws nothing at random, and `DifferentialEvolution` draws from its seed
(offset by the mode's index) only.

## Cancellation behavior

`Cx::checkpoint` before every evaluation and inside the optimizers. A cancelled
search returns `Cancelled` and no partial result.

## Unsafe boundary

None.

## Feature flags

None.

## Conformance tests

`tests/extrema.rs`, with networks solved by `fs-acnet` against closed forms:
- the mixed neutral corner (1.102941 A), the mixed touch-voltage corner (100 V)
  and the source X/R case (0.620371 A/V at X/R 0.2), each from its domain, with
  its reduced case;
- 3,600 W inside a load's range where both ends give 3,200 W, by both searches,
  and missed by `Corners`;
- the worst let-through just short of a pickup, moving with the pickup;
- a search without a counterexample, its coverage and its label;
- modes searched separately, the labels of finite sets, the reduction of a
  six-input domain, refused points, replay by seed and budget, refused domains and
  plans, and cancellation.

`fs-cli/tests/extremum_cli.rs`: the same cases through the verb, the reduced case
replayed by `frankensim acnet`, and a regulator's lowest voltage at a tap change.

## No-claim boundaries

- A bounded search shows nothing about the points it did not evaluate. Finding no
  state beyond the limit is not evidence that there is none.
- The crate has no analytic monotone bound and no interval enclosure. A caller
  that has a monotonicity argument for its model class labels that result itself.
- The boundaries followed are those between states the search met. A state that
  occupies a small part of the box can be missed.
- The reduced case is not the smallest one: inputs are put back one at a time.
