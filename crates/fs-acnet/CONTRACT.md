# CONTRACT: fs-acnet

## Purpose and layer

`fs-acnet` is a Layer `L3` (`FLUX`) domain-general physics crate: the
phase-frame multi-conductor AC phasor network solver (FS-K1, landed for
franken_electrician bead B-W0-ACNET-01). It solves the linear sinusoidal
steady state of a network of named nodes and elements at one frequency:
node voltages, per-terminal element currents and per-element complex power.

Layer compliance: `layer = "L3"`. Runtime dependencies are restricted to the
Franken constellation (`fs-qty`, `fs-math`, `fs-la`, `fs-exec`,
`fs-evidence`), with zero external runtime crates. Dev-only: `fs-alloc`
(test execution contexts).

## Public types and semantics

- `NetworkSpec { frequency_hz, convention, reference, nodes, elements }`.
  Node and element order is irrelevant; results are sorted by name and id.
- `PhasorConvention { time_sign, amplitude }` (FS-K2 markers from
  `fs_qty::semantic`). `PhasorConvention::ACNET` is RMS with `exp(+j w t)`;
  it is the only accepted convention.
- `ElementKind`: every variant is one configuration of the single terminal
  law `I_into = Y_term * V - J`:
  - `Impedance { a, b, z }` (z nonzero, ohm);
  - `Series { from, to, z, shunt_half }`: `k <= 16` conductors, `k x k`
    row-major series impedance with mutual coupling, optional `Y/2` shunt
    admittance at each end to the reference; terminals `from` then `to`;
  - `TheveninSource { pos, neg, emf, z }`: `V_pos - V_neg = emf - z I_out`;
  - `IdealSource { pos, neg, emf }`: Dirichlet constraint; `neg` must lie in
    the reference node group in this landing;
  - `CurrentSource { from, to, current }`: fixed complex phasor (linear);
  - `IdealConnection { a, b }` and `Switch { a, b, closed }`: closed ties are
    merged exactly by union-find; open switches are absent.
- `assemble(&NetworkSpec) -> Result<AssembledNetwork, AcNetError>`: the
  validated, merged, reduced nodal system (`matrix()`, `rhs()`,
  `unknowns()`, `unknown_nodes(u)`), exposed for conformance inspection.
- `solve(&NetworkSpec, &Cx) -> Result<NetworkReport, AcNetError>`: the one
  entry point. `NetworkReport` carries node voltages, `ElementResult`s
  (`ElementCurrents::Computed` currents INTO the element per terminal, or
  `Indeterminate(reason)`), `power_absorbed = sum_t V_t conj(I_t)` (P + jQ,
  Q > 0 inductive), `Residuals` (KCL, power balance), checked `Symmetry`,
  `merged_groups`, `unknowns`, `BackendKind::DenseLu`, an evidence `Color`
  and a `ResultDomain` (model, checked predicates, separate uncertainty
  components).

## Invariants

- Ideal connections are exact: merged nodes share one unknown and report
  bitwise-identical voltages. They are never modelled as small resistances.
- A merged tie's own current is `Indeterminate(MergedIdealConnection)`; its
  absorbed power is exactly zero (no voltage across it).
- An ideal source holding a group alone reports its current from KCL at that
  group; ideal constraints sharing a group (including a source across the
  reference group) report `Indeterminate(ParallelIdealSources)` and the
  power balance is not claimed.
- An exactly symmetric series `Z` yields an exactly symmetric stamp (the
  inverse is symmetrized), so reciprocal networks assemble to a bitwise
  symmetric matrix. Symmetry is checked from the assembly, never inferred
  from element labels.
- Results are invariant under any reordering of nodes and elements
  (bitwise-identical report).
- Every successful result is `Color::Estimated` with infinite dispersion
  (no spread claim); it is never `Verified`.

## Error model

Every refusal is a typed `AcNetError` variant; no input is approximated or
silently repaired: invalid frequency, convention mismatch (time sign or
amplitude), empty or duplicate names, unknown reference or node, non-finite
values, zero impedance, degenerate elements (self-loops), bad series shape,
singular series impedance, floating (untouched) node, floating island (no
admittance path to a known voltage), inconsistent or shorted ideal sources,
unsupported configurations (ideal source not referenced to the reference
group), size caps (`MAX_NODES`, `MAX_ELEMENTS`, `MAX_CONDUCTORS`,
`DENSE_N_MAX`), numerical rank loss (for example an exactly resonant
lossless path), non-finite solution, and cancellation.

## Determinism class

Bitwise deterministic for a given input on a given ISA: canonical sorted
assembly order, deterministic union-find roots, and the `fs-la` complex LU,
whose factors are bit-identical for every declared worker count. No hashing,
threading or time source affects the numbers.

## Cancellation behavior

`solve` polls `Cx::checkpoint` before assembly and before building the
report, and passes `Cx::is_cancel_requested` into the `fs-la` factorization
and solve, which poll at every pivot and solve row. Cancellation returns
`AcNetError::Cancelled` and publishes no partial result.

## Unsafe boundary

None. The crate inherits the workspace `unsafe_code = "deny"` lint and
contains no `unsafe`.

## Feature flags

None.

## Conformance tests

`tests/conformance.rs` logs one JSONL verdict per case:

- O1 closed-form oracles computed independently of the nodal solve: voltage
  divider; radial feeder path-sum drop; mutual-coupling induced voltage on
  an open conductor; 120/240 split-phase leg and neutral currents; lost
  neutral shift by Millman's theorem (sound and failing neutral); unbalanced
  three-phase wye star point, line and neutral currents, and the balanced
  star point at the neutral; Thevenin terminal voltage and source power.
- O0 structural invariants: passivity (every impedance absorbs P >= 0), KCL
  and power-balance closure, bitwise symmetry of a reciprocal assembly and
  detection of a nonreciprocal one, permutation invariance, exact merging,
  open and closed switches, parallel ideal sources.
- Planted negatives for every refusal class, and cancellation.

## No-claim boundaries

A small residual shows only that the linear algebra closed. Nothing here is
evidence that any real installation's impedances, ratings or topology are
right, that the linear single-frequency model applies (no saturation,
harmonics, arcing, transients or temperature dependence), or that any
design is acceptable under any code or listing. Fault, Thevenin-equivalent,
transformer, nonlinear-load, islanded and open-conductor studies are later
landings and are refused, never approximated.
