# CONTRACT: fs-cli

## Durable Design-Ledger & Format-9 Package Provenance for `cooling-cht` and `kitchen-run` (`3gc12.28.3`)

Both `frankensim [--json] cooling-cht <scene.json> [--ledger <ledger.db>]` and
`frankensim [--json] kitchen-run <request.json> <out_dir> [--ledger <ledger.db>]`
record durable provenance in `fs-ledger` and seal a format-9 `EvidencePackage`
verified by `fs-checker` whenever `--ledger <ledger.db>` is supplied (omitting
`--ledger` preserves the existing stdout and schema surface byte for byte):

- **Refusal atomicity:** inputs are admitted and solved/screened completely
  before the ledger file is opened or created; any refused or invalid request
  commits zero ops and zero partial artifacts.
- **Content-addressed input lineage (`EdgeRole::In`):** `cooling-cht` records
  the scene JSON (`cht-scene-source`) plus every referenced external material
  pack (`cht-material-pack`), gas source triple (`cht-gas-source-pack`), and
  STL mesh (`cht-stl-geometry`); `kitchen-run` records the request JSON
  (`kitchen-request-source`) plus the embedded equipment table
  (`kitchen-equipment-spec`). `frankensim lineage <result_artifact> <ledger.db>`
  walks causally from outputs back to inputs.
- **Replay-audit determinism:** wall-clock durations are recorded solely as the
  non-semantic `driver.consumed_wall_s` ledger metric and stripped alongside
  host-specific paths (`vtk`) and thread counts (`threads`) from sealed
  artifacts, receipts, and Five Explicits so two executions of identical inputs
  pass `frankensim replay-audit L1.db L2.db` cleanly regardless of host speed.
- **Honest evidence colors and no-claims:** `cooling-cht` seals `Estimated`
  single-resolution claims (`L4 Validated` status applies only within the
  declared Pires-Fonseca 2024 laminar flat-strip-fin domain `Re in [820, 2000]`
  verified by `scripts/e2e/level_c_validation.sh`, which records real ledgers
  and package Merkle roots alongside `cooling-cht-e2e-receipt.json`);
  `kitchen-run` seals `Estimated` claims carrying the non-waivable
  `PreOperationalDesignScreen/NoRegulatoryCertification` authority boundary and
  preserves `frankensim.kitchen_run.v1` schema compatibility.
- **Solver-free verification & export:** `frankensim package <run-id> <ledger.db>`
  and `frankensim report <run-id> <ledger.db>` verify the sealed receipt,
  producing op, input/output lineage edges, and format-9 Merkle root via
  `fs_checker::check` without invoking any solver.

## Precision and fidelity-ladder budgets (`3gc12.15.5`)

Assembly runs lower through `lowering_registry_for(admitted.precision, policy)`
so declared `(precision f64|f32|mixed)` and `:fidelity (ladder ...)` reach
`fs-system` directly. The engineering report emits a `"speed-levers"` item
stating the active `BlockPrecision` and per-part chosen fidelity rungs.

During eight-term QoI budget evaluation (`assembly_run/budget.rs`), non-`F64`
transient runs add a `"precision_f64_ref"` comparison run whose measured QoI
discrepancy populates `UncertaintyKind::Roundoff` (combining with the existing
double-precision sensitivity floor). Assemblies with a registered ladder depth
greater than one add a `"next_fidelity_rung"` comparison run (at
`FidelitySelectionPolicy::LadderIndex(1)`) whose measured discrepancy populates
`UncertaintyKind::ModelForm` when no explicit `model-form` envelope is
declared. Coverage is in `tests/assembly_run.rs`
(`precision_and_fidelity_ladder_populate_roundoff_and_model_form_budgets`).
No-claim: comparing adjacent declared rungs bounds the discrepancy to the next
registered rung up, not absolute physical continuum error.

## Cooling and assembly decisions (`3gc12.30.1–4`)

`run` on cooling projects and assemblies, and `solve` on cooling projects,
apply `--within` and `--memory` to the first attempt. With `--until-decided`
each refinement shares the original deadline. Time estimates include observed
work outside the stage clocks. They guide admission and can miss. Cancellation
is cooperative. The memory budget limits the admitted model and work.

Any failed requirement defeats a pass. Otherwise all applicable requirements
must pass for a positive decision. An incomplete run or a run without a
requirement cannot establish a pass. The result identifies the deciding
requirement, which can change after a refinement. A stopped refinement
preserves the last completed result and records the interruption separately.

For a reported quantity with an incomplete uncertainty budget,
`known_half_width` gives the subtotal of admitted contributions when available.
Missing terms remain named and `total_budget` stays null.

`--force-reuse <stage>` requires a valid hit each time the stage is reached.
`--force-slack-reuse` requires one for the conduction field or assembly
trajectory. A changed load needs a result for that load. A margin at one
output does not bound the change throughout the field. Reopen a fork
with `explain` or `report` using its own run ID.

## Planar truss layout and sizing (`3gc12.29.67`, `kx7ys`)

`frankensim study examples/marquee/truss-cantilever-2d.fsim design.db`
minimizes ideal plastic mass on a finite grid. `report` exports the weights,
members, drawing, cut list and sized frame. The numerical mass can lie below
the proven floor while the force residual is nonzero. The receipt and report
use `proven_ceiling_kg` for an upper bound from repaired forces. Without it
`optimality_gap_pct` is null. Multi-load studies share one set of areas
across separate cases and currently provide at most a floor. Repeating a study
recomputes older receipts lacking the ceiling field. Their original pointers
remain available for export.

The ideal bounds exclude discrete tube selection, Euler buckling, elastic
redistribution and connection mass. The emitted `frame-2d` assembly checks
the single case of highest elastic stress utilization. Run it with
`--materials examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk`
for this example. The package checker verifies structural integrity.

## Assembly design and uncertainty studies (`3gc12.11.12`)

`frankensim study <study.fsim> <ledger.db>` (plus `--resume`, `report`,
`package`, and FrankenScript `study.run`) admits `(assembly-study "<name>" ...)`
targeting any `.fsim` assembly through `study_assembly` (`driver =
"assembly-study-v1"`, sharing `STUDY_RUN_RECEIPT_SCHEMA`). Design variables
address named constant sources, primitive/spring/disk geometry dimensions,
joint stiffness/damping, initial states, and discrete material-card packs;
objectives and inequality constraints read declared probe QoIs (`final`, `max`,
`min`, `beat-frequency`, `peak-to-peak`). Before any solver runs or a writable
ledger is opened (for `study`, FrankenScript `study.run`, and `--resume`
reconstruction from retained bytes), admission lowers assembly metadata via
`resolve_admitted_probe_metadata` and enforces physical dimension compatibility
on every objective target, constraint limit, and uncertainty requirement
threshold (`cli-assembly-study-unit-mismatch` naming probe, statistic, expected
and actual dimensions; `cli-assembly-study-probe-unknown` for undeclared
probes): `final`, `max`, `min`, and `peak-to-peak` inherit the probe's
dimensions, `beat-frequency` requires cyclic frequency `Hz` (refusing `rad/s`
and dimensionless values), valid SI prefix rescalings (`mm`, `mm/s`, `mW`,
`kW`, `mHz`) and dimensionless quantities on dimensionless probes are
preserved, and resolved units survive receipts, JSON/HTML reports, and
format-9 `EvidencePackage` claims.

Fixed-step transient studies eligible to request terminal adjoints use
`assembly-decision-v9` when the assembly contains a fluid cavity without
chemistry, including coupled mechanical readings. Otherwise they use
`assembly-decision-v8` if they vary an initial state or select a thermocouple,
`temperature`, `displacement` or `angular-velocity` reading. This includes
automatic solver selection and tangent uncertainty propagation. Other
eligible studies retain `assembly-decision-v7`. Studies outside this group
using `beat-frequency` or decimated or lagged fixed-step `final` readings
use `assembly-decision-v6`.
Old reports remain readable. A checkpoint with a different decision
revision requires a fresh run for these studies.

The beat-frequency estimate counts half cycles between zero crossings
on the probe's own sample clock. A zero plateau counts once at its temporal
midpoint when bracketed by opposite signs. A touch does not count.
The estimate excludes unsampled solver steps. Microphones
emit on complete decimation blocks. Event times and spectra do not define
sampled waveforms. No aliasing or harmonic rejection is claimed.

Admission also intersects study limits and capability grants with the base
assembly's budget and operation grants before opening a ledger: effective wall
and memory budgets are `min(study, model)`, `materialize_assembly` propagates
these narrowed limits and ops instead of raw base assembly grants, and solver
selection requires `fs-system` + model `assembly.<analysis>` plus `fs-adjoint` +
model `assembly.adjoint` (for `:method adjoint`, `:method tangent`, or adjoint
probing under `:method auto`), `fs-dfo` (for `:method dfo` or authorized
`:method auto` fallback), and `fs-uq` (for uncertainty studies), refusing
missing grants with `cli-assembly-study-capability`. Preflight validates checked
replicate products, LHS `replicates in 2..=256` with exact divisibility and
`>= 2` strata per replicate, QMC `replicates in 2..=256` with power-of-two
points per replicate `>= 2` and `1..=10` parameters (refusing non-power-of-two
combinations such as `samples=10, replicates=2` rather than rounding up past
author ceilings), atomic tangent minimum evaluation requirements (`2 + 2 * n`
plus one when the nominal point differs from the mean),
and checked workspace/output memory estimates against the intersected memory
ceiling (`cli-assembly-study-budget` / `cli-assembly-study-memory-budget`).

For a transient `final` reading the trajectory ends at that probe's last
sample, even when a different constraint samples through the horizon.
The adjoint keeps the original run horizon when stepping to an observation.
It uses the forward sampler's tolerance and refuses a missed tick. Full-rate
probes retain a shortened last step at the horizon. The solver requires one
to 200,000 accepted steps and uses up to 128 simultaneous checkpoints.
For a part with separate mechanical and thermal states, each reading or
initial condition must resolve to a unique matching coordinate. A lagged
thermocouple starts at the initial temperature and applies gain
`1 - exp(-Δt/τ)` to the difference between the accepted end temperature
and the previous reading at every step, before output decimation.
Its adjoint includes the initial reading. The time constant and step
schedule stay fixed. Adaptive trajectory adjoints remain unsupported.

The motion coordinate must match the forward reader's translational or
rotational port, including when an initial velocity is zero. A closed
ideal-gas cavity exposes volume and temperature in SI. The state map
uses `V/V₀` internally so centered perturbations scale with cavity size.
At the last sample the pressure derivative uses `dp = (p/T) dT - (p/V) dV` and total
internal energy uses `dU = m (cp(T) - R) dT`. These derivatives hold
mass and composition fixed. Changing the initial gas temperature at
prescribed pressure also changes the loaded mass, so that design input
is refused by the adjoint. The reverse sweep uses centered differences
for state transitions. G1/G3 compare the force-balanced piston derivatives
against the pressure law, insulated work, a change of scale and forward
perturbations.

Gradients come from `System::trajectory_adjoint_to` (transient, using
boundary-backed constant sources via `with_boundary_backed_sources`) or
`System::step_sensitivity_adjoint` + exact conductance pullback (stationary),
and BOTH the objective and EVERY inequality constraint (with signed `at-most`
`+dq/dx` and `at-least` `-dq/dx` derivatives) MUST independently pass
`fs_adjoint::verify::verify_gradient` against the unmodified forward evaluator
before any projected augmented-Lagrangian step runs (recording per-probe
`probe_gradient_verifications` with role, sign, informative directions, and
axis scaling). Convergence label `kkt-converged` requires all four KKT
conditions on the true Lagrangian `grad J(x) + sum_i lambda_i grad g_i(x)`
together — projected stationarity, primal feasibility, dual sign (`lambda >= 0`),
and complementarity (`|lambda_i g_i(x)|`) — bound to the reported
accepted incumbent (`best_design`). They are fractions of the study's own sizes:
`J` is how much the objective changes when the variables cross their bounds, and
`G_i` how much limited quantity `i` does, from the gradients verified at the
first design. The search and its verdict are therefore the same in any units.
Stationarity, negative multipliers and complementarity may be at most `:kkt-tol`;
no limit may be exceeded at all. The search aims `kkt_tol G_i` inside each limit,
so a design that a limit holds back ends inside it by up to about
`2 kkt_tol G_i`, and complementarity counts that limit as met. Receipts carry
`search_revision` 2, as do those of the derivative-free search and of the
multi-fidelity race. A study finished or paused by an earlier search, whose
constants were in SI units, is neither reused nor resumed
(`cli-assembly-study-resume-version`).
If the terminal iterate satisfies KKT at a
different point from `best_design`, the stop label narrows to
`terminal-kkt-nonincumbent` and `incumbent_kkt` / `terminal_kkt` remain bound
strictly to their respective design and multiplier states. Rejected line-search
trials are never promoted to `best_design` (`rejected_trials_count`,
`last_rejected_trial`). Under `:method auto`, missing `PortTangent`,
non-smooth probes, discrete card swaps, unbacked geometry parameters, failed
objective or constraint verification, or omitted `fs-adjoint`/`assembly.adjoint`
record their refusal reason and route to authorized `fs-dfo` `NelderMeadState`
(described below; refusing if `fs-dfo` is not granted); `:method adjoint` refuses instead. Every
forward evaluation, adjoint solve, gradient verification perturbation, retry,
failed trial, and resumed step is charged explicitly against `max_evals`,
per-invocation `--budget`, and effective wall time (`exit::BUDGET` on
`budget-exhausted`, never synthesizing zero observations on cancellation or
failure). Completed design studies run `assembly_run`'s eight-term QoI
uncertainty budget at the accepted incumbent (`optimum_budget_target:
"accepted-incumbent"`).

Each writable physical input has one study variable. Assignment aliases such
as `velocity_x` and `velocity-x` resolve to the same slot. Assembly names
remain literal. Duplicate writers refuse before ledger creation. Transient
and modal probe units come from declarations. Reading a retained lowering
checks its artifact, canonical body hash and admitted assembly without
constructing a new system. The wall budget includes study setup, including
card discovery. Design and uncertainty studies share one wall deadline
across forward solves, adjoint lowering and reverse sweeps. A deadline
requests cancellation at the next kernel checkpoint. Expiry during a design
eligibility check ends the search without charging a solve or triggering
fallback. A solver result returned after the deadline consumes an attempt
and contributes no observation or incumbent. Completion requires
the cumulative charge to fit the grant on both write and replay. Cached
tangent studies must match the mean to their retained sample and trace hash.
A completed search can reuse a retained winner on resume.
`incumbent_rebuilt` identifies an extra forward solve to reconstruct its
artifacts. The solver charges its elapsed time separately from the count of
design trials.

For transient voxel CHT, admission queries the selected material properties
and grid shape without solving the flow. A prescribed alloy conductivity
displaces the bulk conductivity in lowering and uncertainty propagation.
This changes the lowering hash for assemblies with that override. Earlier
receipts remain readable. A partial assembly needing reconstruction from
the old hash requires a fresh run. The memory
estimate includes 4 KiB per voxel and is checked again on trial grids. This
is a workspace estimate, not a measured peak. The 32,768-cell owner limit
still applies. The remaining wall grant drives a shared cancellation gate
through flow initialization, stepping and verification solves. Cancellation
is cooperative at solver polls. Resumed assemblies reconstruct the system
inside the first stage that needs it, after the original grant is restored.

New assembly studies share the `run` artifact kinds for assembly source and
material and interface packs. The same bytes can be inputs to both operations
in one ledger. Earlier study-only inputs keep their original artifact kinds
when read or resumed. No existing ledger is relabeled. Auxiliary solve times
are operation metrics keyed by `wall_s_metric`. Their values stay outside
the content hashes of selected-point budgets, reports and packages.

In revision `assembly-decision-v4`, `feasible` requires all nominal study
constraints to hold at their declared inclusive limits. The adjoint search
calls no other design converged. Derivative-free
search minimizes the largest constraint violation (zero for a feasible
point), then the objective, keeping the earliest exact tie.
It moves a simplex in fractions of the variables' bounds. The merit it lowers
is the objective divided by its spread over the first simplex, plus ten times
each violation divided by that limited quantity's spread. When no corner of the
simplex is farther from its best corner than `:kkt-tol` of the bounds (never less
than 1e-9) in any variable, the search starts again around the best design with a
smaller simplex. It
ends as `dfo-simplex-small` once a new start moves no variable by more than ten
times that size, and as `dfo-evaluation-limit` when the solves run out. The
path is the same in any units. A small simplex does not prove an optimum.
Non-finite objective or constraint arithmetic cannot produce a winner.
If the feasibility flags in an older checkpoint disagree with the limits,
start a fresh run. Uncertainty studies outside the v6 and v7 cases retain revision v3.

Card-only and mixed designs evaluate the declared card indices first.
Remaining combinations follow declaration order, last variable varying
fastest. The solver decodes one combination at a time. A nonzero starting
index selects revision v5 unless v6 applies, to avoid reusing a result computed in the old
order. A checkpoint that started on the wrong cards requires a fresh run.

Design reports identify the objective
sense and target, variable order and SI dimensions, selected cards and
constraint relations. For a discrete winner, `pack_hash` identifies the
retained file bytes and `card_hash` identifies the material used by the
solver. HTML displays both identities. Replay checks the selected design
against its checkpoint and the selected material against that option's
pack. A positive nominal margin means clearance in probe
units. Each supported constraint (final, min, max) gets its own requirement
at the selected point, alongside the base requirements. Its `budget_id`
links to the terms and missing bounds in `optimum_qoi_budget`. Other
statistics and unfinished assessments are marked `unassessed`. The final
line of a study package claim is the retained JSON report. The Estimated
dispersion is the model standard deviation for UQ when available, and the
package's unquantified sentinel otherwise. Design packages also use that
sentinel. Energy defects in joules stay separate. An older report remains
readable but cannot satisfy a fresh study request.

Uncertainty studies (`(kind uncertainty)`) propagate continuous variable boxes
and admitted `fs-matdb` card uncertainties (`:propagate-cards true`) via `fs-uq`
`LhsExecution`, `QmcExecution`, `AnytimeProbabilityState::advance_interruptible`
(`GaussianMixtureCs` anytime-valid stopping over completed draws only, with
`None` when zero draws complete), or verified-adjoint `tangent` propagation
(`uq_semantics_version: 2`, `schema: "frankensim.cli.assembly-study-uq-report.v2"`,
keeping legacy pre-v2 receipts identifiable via `report`/`package` without
shadowing v2 reruns). Tangent propagation expands about exact distribution
means (midpoints of continuous uniform boxes and nominal material-card values,
invariant to moving `:initial`), propagates supported mixed continuous+card
uncertainties (exact Box `thermal_conductivity` pullback on stationary
`heat_rate`, verified by `fs_adjoint::verify::verify_gradient`) or explicitly
refuses unsupported card mixes rather than dropping coordinates, separates
`nominal_value`/`nominal_compliant` from linearized-uniform
`compliance_prob` (both `at-most` and `at-least`) and linearized-uniform
`q05`/`q50`/`q95`, distinguishes `variance`/model spread `std_dev` from
sampling `estimator_se`/`standard_error` (`null` with reason for deterministic
tangent or `< 2` replicates/draws) and `anytime_cs.half_width`, and returns
`null` with an explicit reason for unsupported small-sample empirical tails
(`n < 20`).

A tangent study reuses its mean evaluation for the nominal decision only
when all initial SI values equal the computed midpoints. Any difference
requires one additional evaluation, even a single floating-point step.

The tangent law uses a scaled positive-part integral for up to ten active
uniform inputs, then bounded Fourier inversion. The analytic controls in
`engine.rs` check absolute CDF and scaled quantile errors below 1e-9. The
inversion can return unavailable when the integration work limit is reached.
These checks apply only to the linearized distribution. They do not bound
error from nonlinear response or establish physical coverage.

Exact paid-prefix resumption (`3gc12.17.5`): `frankensim study --resume
study-<hash> <ledger.db>` reconstructs the admitted study strictly from
ledger-retained source, assembly, and card-pack artifacts (source-free) and
verifies `admitted.study_id == receipt.study_id == checkpoint.study_id`, receipt
counters, solver/method identity, and `trace_hash` before consuming any budget.
Design studies persist `"assembly-study-checkpoint-v2"` (`cur_pt`, multipliers,
`rho` — a number; the penalty of limit `i` is `rho J / G_i^2` —
`outer_updates`, `prev_outer_kkt`, IEEE-754 bit-exact `prev_x_bits`/
`prev_grad_bits`/`cached_al_grad_bits`/`cached_lag_grad_bits`, discrete cursor,
and deterministic lifetime-budgeted `dfo_combo_idx` + `dfo_combo_entries`,
each with its coordinates, objective and signed limit residuals,
replayed with zero live evaluations and bit-exact coordinate checks), so split
runs match uninterrupted runs bit-for-bit on objective, accepted trace,
`evaluations_used`, `evaluations_remaining`, `stop_reason`, and next step
without charging an extra evaluation (and re-materializing the optimum 8-term
verdict table at `best_design` without adding a design evaluation). Resumable UQ
methods (`lhs`, `qmc`, `anytime-pass-prob`) persist
`"assembly-study-uq-checkpoint-v1"` (`study-uq-checkpoint`) carrying exact
IEEE-754 `sample_bits` plus BLAKE3-checksummed native `LhsExecution::checkpoint`
/ `QmcExecution::checkpoint` bytes bound to `study_id`, plan, and replicate
partition, preserving exact sample indices and mid-replicate splits without
restarting sampling. First-order `tangent` UQ is atomic and explicitly refused
on `--resume` (`cli-assembly-study-resume-unsupported`). Legacy
`"assembly-study-checkpoint-v1"` design receipts and pre-checkpoint UQ receipts
remain readable via `report` and `package` while explicitly refusing `--resume`
with `cli-assembly-study-resume-version`. Tampered source, assembly, card packs,
dimensions, cursors, or native checksums refuse (`cli-assembly-study-resume-identity`,
`cli-assembly-study-resume-corrupt`, or `cli-assembly-study-resume`). Completed
verified receipts return idempotently with zero extra evaluations; elapsed time
remains an operational metric (`study.consumed_wall_s`) outside content-addressed
receipt bytes. Worked files live in `examples/studies/` (`forced_oscillator_adjoint`,
`srm1453_slab_adjoint`, `hairspring_rate_study`, `srm1453_slab_uq`,
`gas_cavity_modal_tuning`, `gas_piston_temperature_uq`, `heatsink_fin_spacing_study`). Coverage is
in `tests/assembly_study.rs` and `study_assembly::engine::budget_and_limits_tests`.
No-claim: all UQ outputs preserve the `Estimated` authority ceiling across CLI,
JSON, HTML, `EvidencePackage`, and replay; optimum design estimates remain
Estimated unless all eight optimum QoI budget terms are bounded; STL heatsink
and clarinet tone-hole worked studies remain deferred until those assemblies
lower through `fs-system`.

## `--version` / `--version --json` binary pinning identity (WI-FS-086)

`frankensim --version --json` (or `--json --version`, and `-V --json`) prints one
deterministic JSON object line (`schema: "frankensim.cli.version.v1"`) on stdout,
writes nothing to stderr, and exits 0. Plain `frankensim --version` prints the
deterministic single-line text form on stdout with empty stderr and exit 0. Extra
arguments with `--version` are rejected as `cli-usage` (exit 2).

Fields in the JSON object:
- `schema`: `"frankensim.cli.version.v1"`
- `package`, `version`: Cargo package name and version (`"fs-cli"`, `CARGO_PKG_VERSION`)
- `commit`: 40- or 64-char lowercase hex git OID observed at build time, or `"unknown"`
  when build-time git provenance is unavailable
- `dirty`: `true` iff `git status --porcelain` was non-empty at build time, `false` if
  clean, or `null` when git provenance is unavailable (never fabricated as `false`)
- `source_provenance`: `"git"` (read from workspace `.git`), `"env"` (validated pair
  `FRANKENSIM_BUILD_COMMIT` + `FRANKENSIM_BUILD_DIRTY` forwarded into remote builds where
  `.git/` is excluded, e.g. RCH via `RCH_ENV_ALLOWLIST`), or `"unavailable"`
- `toolchain`: exact `rustc --version` captured at build time; `toolchain_channel`:
  pinned channel from `rust-toolchain.toml` or `null`
- `target`, `profile`, `opt_level`: Cargo target triple, build profile, and optimization level
- `features`: sorted, deduplicated list of enabled `fs-cli` capability features (excluding
  the `default` alias); `--no-default-features` yields `[]`
- `build_hash`: 64-char lowercase hex `fs_blake3::hash_domain("org.frankensim.fs-cli.version-build-hash.v1", preimage)`
  over the `u32_le`-length-framed fields above excluding `source_provenance` (so the same
  tree built from `.git` or forwarded env variables produces the same `build_hash`, with no
  timestamps, hostnames, or paths). It does not cover the two lock fields below.
- `constellation_lock_blake3`: `blake3:<hex>` of the bytes of the `constellation.lock` the
  binary was built with
- `constellation_lock_hash`: that file's own `lock_hash`, which covers only each sibling's
  name, version and commit, or `null` when the file states none. Neither field says that the
  sibling checkouts were at those commits; `xtask check-constellation-drift` answers that.

Build-time provenance rules:
- Setting only one of `FRANKENSIM_BUILD_COMMIT` / `FRANKENSIM_BUILD_DIRTY`, or passing a
  non-hex OID or non-boolean dirty flag, fails compilation in `build.rs`.
- On local `.git` builds, `build.rs` removes inherited `GIT_DIR`/`GIT_WORK_TREE`/
  `GIT_INDEX_FILE`, resolves `--git-common-dir` for linked worktrees, watches ref parent
  directories and `packed-refs`, and forces a dirty-probe recheck so unstaged edits or
  untracked files cannot serve a stale cached `dirty` flag (env-pinned builds remain cached
  via `rerun-if-env-changed`).
- Remote RCH builds whose transfer excludes `.git/` and do not forward
  `FRANKENSIM_BUILD_COMMIT` and `FRANKENSIM_BUILD_DIRTY` honestly report
  `commit: "unknown"`, `dirty: null`, `source_provenance: "unavailable"`. In
  `tests/version_json.rs`, setting `FRANKENSIM_VERSION_REQUIRE_PROVENANCE=1` (forwarded via
  `RCH_ENV_ALLOWLIST` by `version_json.sh --run`) fails if provenance is unavailable;
  without that variable, unassisted `.git`-less test runs still assert consistent
  `unknown`/`null`/`unavailable` reporting and fail closed if provenance is fabricated or
  unverifiable.

Tests: `crates/fs-cli/tests/version_json.rs` (unit tests with injected build inputs,
independent BLAKE3 oracle vectors, binary subprocess determinism, empty stderr, and
source-provenance enforcement) and `franken_plumbing/scripts/e2e/version_json.sh`.

No claim: `build_hash` hashes the declared build metadata, not the ELF/Mach-O executable
bytes on disk; binary byte hashes and lockfile enforcement live in downstream pinning
consumers.

## `structure-run`: three-dimensional frames (feature `structure`)

`frankensim [--json] structure-run <request.json> <out_dir>` reads one
`frankensim.structure-run.request.v0` of at most 16 MiB, runs its analyses on
`fs_solid::frame3d` and writes `<out_dir>/report.json`
(`frankensim.structure-run.report.v0`). An existing report is never replaced. The feature
is off by default; without it the verb exists and says that the binary was built without it.

- **Analyses:** `linear_static` over load cases and factored combinations, reported as
  `signed_static_state`, and `buckling` about one base case, reported as
  `linearized_buckling_mode`.
- **Not shipped:** any other registered analysis kind is listed under `NOT_RUN` with
  `not_shipped`, and the rest of the request still runs. A model feature without an
  implementation, such as `constraints` or `masses`, stops every analysis, because ignoring
  it would answer a different question.
- **Findings and refusals are different.** A mechanism is a result with its unstable
  freedoms and no displacements. A malformed request is refused by JSON path, and nothing
  is written.
- **Receipts:** each solved case carries its force balance and its energy balance as
  separate fields. Support movement appears in the energy balance as work.
- **Numbers:** a result holding a value that is not finite is replaced as a whole by
  `non_finite` with the place where it appeared. No `null` or zero stands in for it.
- **Exit codes:** 0 when at least one analysis ran, 2 usage, 3 file input or output, 4
  request refused, 5 when nothing could run.
- **Identity:** the report repeats the requested pin beside the running binary's commit,
  dirty flag, `build_hash` and file digest (`null` when the program file cannot be read).
  It does not compare them; the caller decides.

No-claim: linear elastic frames only. There are no shells, contact, plasticity, dynamics or
code checks, and a completed run says nothing about the adequacy of a structure.

Tests: `tests/structure_run_cli.rs`, run with `--features structure`.

## `acnet` verb: FS-K3 `line` and `remote_return` elements (FE B-W1-LINE-01)

`frankensim [--json] acnet <request.json> [--materials <card.fsmcdpk>]...`
solves a linear phasor network with fs-acnet (B-W0-ACNET-01). Packs pass
through the same `CardPackSet` admission as `solve --materials`: canonical
decoding, read caps, and conflicts refused. Two element kinds come from
FS-K3.

Ideal connections, closed switches and ideal sources report their
`currents_into_terminals` whenever KCL fixes them (B-W1-ACNET-02 slice 1).
One on a loop of ideal connections has `indeterminate: "ideal_loop"`, and
one on a loop through an ideal source has
`indeterminate: "parallel_ideal_sources"`.

- `line`: one straight bundle segment. It has `from` and `to` (one node per
  conductor, in conductor order), `length_m` and `raceway`, plus:
  - `proximity`, optional: `not_modelled` (the same as leaving it out), or
    `multipole` for the proximity effect of round conductors, at the
    fundamental and at every harmonic of a `harmonics` block. An effect that
    is not resolved (bare conductors that touch) is
    `acnet.line_method_out_of_range`.
  - `arrangement`:
    - `explicit`: each conductor states its `position_m`;
    - `flat`, `triplexed` or `cradled`: built from `pitch_m`, or from
      `insulation_thickness_m` when every conductor has the same radius.
      `cradled` also needs `raceway_inner_diameter_m`.
  - `conductors`: each has a `radius_m`, an optional `stranding`
    (`area_eff_m2`, `gmr_factor`), and a `material` with:
    - `card`: the 64-hex content hash of a card supplied with
      `--materials`;
    - `state`: the complete material state in the shared `[{name, value,
      kind}]` grammar.

  Each conductor's resistivity is resolved with
  `fs_material::conductor::resolve_conductor_state`, which admits exactly
  one claim. Nothing is defaulted. The `k x k` impedance and the coupled
  `Series` stamp are fs-acnet's `segment_impedance`.
- `remote_return`: a declared return outside the bundle. It gives `a`, `b`
  and `resistance_ohm`, and a required `geometry` with `path_length_m` and
  `distance_from_bundle_m`. It is stamped as fs-acnet's
  `remote_return_bound`: its resistance with zero mutual coupling. The
  geometry is echoed, not used.
- A request with a `line` states `tolerances.bundle_current_imbalance` for
  the GMD validity check, which has no default.

The report always carries three arrays, empty when unused.
- `lines[]`. Each entry has:
  - per conductor: position, card, state, resolved resistivity, `r_dc_ohm`,
    `r_ac_ohm`, `x_self_ohm`, the internal-inductance model and the
    stranding;
  - the `z_ohm` matrix;
  - with `proximity: multipole`, per conductor also `proximity_loss_w` at the
    solved currents, which adds to the `|I|^2 R` of the skin effect. `r_ac_ohm`
    is then the real part of the conductor's own entry of `z_ohm`: it holds
    the loss that its current makes in every conductor;
  - the labels: `proximity: not_modelled`, `ac_resistance: skin_only` (or
    `multipole` and `skin_and_proximity`),
    `inter_segment_coupling: not_stamped`;
  - `bundle_current_imbalance`;
  - `gmd_validity`: `closes`, `no_current` or `indeterminate`, or
    `leaves_bundle` with
    `loop_inductance_checks:
    unsupported_configuration(remote_return_inductive_coupling)`. A line whose
    currents are only the rounding of the solve is `no_current` with a null
    imbalance (fs-acnet's `solved_gmd_validity`);
  - a `no_claim`.
- `remote_returns[]`, each labelled
  `remote_return_inductance: bound_resistive_only`.
- `cards_used[]`: each card's hash, pack root and identity, and the
  conductors that share it.

Refusals:
- `acnet.unsupported_configuration` (exit 4):
  - `magnetic_raceway` (B-W2-LINE-MAG);
  - `metallic_raceway` (a tubular raceway conductor);
  - `random_in_conduit` (FS-K24);
  - `remote_return_geometry`;
  - fs-acnet's geometry refusals, such as `cradled_does_not_fit`.
- `acnet.line_material_out_of_domain` (exit 4): a state outside the card's
  span.
- `acnet.line_material` (exit 4): any other card refusal.
- `acnet.line_method_out_of_range` (exit 4): a skin argument outside the
  Bessel ratio's tested range.
- `acnet.line_card_not_supplied`, `acnet.line_input`, `acnet.materials` and
  `acnet.input` (exit 3).

Tests:
- `tests/acnet_cli.rs`, on a synthetic card:
  - the resolved resistivity;
  - bitwise parity with `segment_impedance`;
  - the loop drop against `2 R_dc (1 + rv^4/192)`;
  - each arrangement;
  - a fault that leaves the bundle through a remote bound;
  - every refusal.
- xtask `matdb_pack_cli`'s `line_card_points`: App. B.3 at every
  resistivity knot of the composed copper and aluminum cards, plus a
  refusal just outside each end of each card's span.

No claim: proximity effect, coupling between segments, magnetic or metallic
raceways and lay are not modelled. No result is a code, listing or table
finding.

## `extremum` verb: the least favourable admissible state (FE B-W1-EXTREMA-02)

`frankensim [--json] extremum <request.json> [--materials <card.fsmcdpk>]...`
searches a declared domain of one `acnet` network for the least favourable value
of one quantity with `fs-extremum`. The verb reads the request, writes each
point's values into the network's elements, and solves the resulting `acnet`
request; it adds no physics.

- Request `frankensim.extremum.request.v0`: `network` (an `acnet` request whose
  result is one steady state: no study block), `dimensions`, `modes`, `quantity`
  (`voltage`, `current` or `active_power`), `objective`, `limit?`, `method` and
  `max_evaluations`. Nothing is defaulted. A dimension names every value that
  follows it, linearly or as the X/R of an impedance of fixed magnitude, so
  correlated values are one dimension. A value set by two entries, and a domain
  that holds a negative resistance, are refused.
- The state of a point is each regulator's settled tap and whether each current
  limit is active. The search closes in on both sides of the boundaries it met.
- Report `frankensim.extremum.report.v0`: `extremum_method` in the form FE's
  `ExtremumMethodLabel` reads, `result_kind`, `worst`, `binding` (the ends the
  worst point sits at, its mode and state), `beyond_limit`, `minimal_case` with
  the `acnet` request that replays it, `state_boundaries`, `coverage` (budget,
  evaluations, refused points by code, corners, each mode) and `replay`.
- `result_kind` is `exact_discrete_extremum` only for an enumeration in which
  every member has a value. Every other result is an `observed_extremum`, also
  when no state beyond the limit was found.
- Refusals: `extremum.usage` (exit 2), `extremum.input` (exit 3), the network's
  own `acnet.*` code when a mode's nominal network cannot be read, and
  `extremum.nothing_evaluated` (exit 4) with the refused points by code.

Tests: `tests/extremum_cli.rs`.

## `acnet` verb: Thevenin and fault studies, `subtransient_source` (FE B-W1-ACNET-02 slice 4)

A request may add `thevenin[]` and `faults[]`. The network is factored once
(`fs_acnet::factor`). The steady state, every Thevenin study and every fault
come from that factor, so a request without studies gets the receipt it got
before, plus three empty arrays.

- `subtransient_source {id, pos, neg, x_d_pp_pu, base_kva, base_v}`: a
  machine's X''d on its own basis (FE L-1: FE does not compute impedance).
  - The verb converts it to `z = j x_d_pp_pu base_v^2 / (1000 base_kva)` ohms
    (no resistance) and fs-acnet stamps a plain Thevenin source.
  - Its E'' is the voltage across it in the network without any
    subtransient source: the no-load prefault voltage. No subtransient
    source carries prefault current, and the prefault state is unchanged.
  - Every number must be positive and finite.
  - The receipt's `subtransient_sources[]` echoes the basis and gives
    `z_ohm`, `e_pp {v, label: "as_declared(v_pre)"}` and a `no_claim`.
    Its E'' stays the no-load one. A running motor whose E'' comes from a
    loaded prefault is a `zip_load` declared in `fault_preparation.motors`
    (B-W1-ACNET-13 slice 5, below); X/R and decrement are not modelled.
- `thevenin [{id, terminals}]`: at most 16 terminals, the reference allowed.
  Each entry of `thevenin[]` gives:
  - `terminals`;
  - `v_open`, the steady state there;
  - `z_ohm`, as `k` rows of `k` (row `i`, column `j` is the voltage at `i`
    per ampere into `j`); a held terminal has a zero row and column.
- `faults [{id, branches [{id, from, to, z_ohm?}]}]`: each fault is solved
  by `FactoredNetwork::fault`.
  - A branch whose `z_ohm` is omitted is bolted. An explicit `[0, 0]` of
    either sign is the same branch, bit for bit: one path for one fault.
  - Each entry of `faults[]` carries:
    - `method: "compensation_incidence"` and
      `fault_model: "as_declared(fixed_linear)"`;
    - `columns` and `branch_law_max_abs_v`;
    - `terminals[]`: `current_into_fault`, `magnitude_a`, `indeterminate`;
    - `branches[]`: `from`, `to`, `z_ohm` and currents. A bolted loop's
      members have `indeterminate: "bolted_loop"`; a branch across one node
      group has `indeterminate: "fault_across_ideal_connection"`;
    - `diagnoses[]`: `{code: "redundant_constraint", kind: "loop" |
      "fault_across_ideal_connection", branch, terminals}`;
    - the post-fault `node_voltages`, `elements` (the return-path split),
      `residuals`, `evidence`, `domain` (model
      `linear-phasor-fault-compensation-v1`, predicates with
      `fault.fixed_linear_as_declared`) and fs-acnet's `no_claim`.

`symmetry` gains `nonreciprocal_elements`, the ids of the elements whose own
stamp is not symmetric, when there are any (FE B-W1-ACNET-16).

Backend (FE B-W1-ACNET-09): `backend` is `dense_lu` up to 2,048 unknown node
groups and `sparse_ldlt` above, where it is followed by `sparse_factor
{nnz_matrix, nnz_l, pivots_1x1, pivots_2x2, pivots_delayed}`. A `dense_lu`
receipt is unchanged byte for byte. Above that size the run is refused (exit
4) for a nonsymmetric matrix (`acnet.sparse_nonsymmetric`, naming the nodes of
the worst entry and the elements whose own stamp is not symmetric) and for a study that needs a dense matrix, such as Newton's
stage or `continuation` (`acnet.too_large`). Tests:
`tests/acnet_sparse_cli.rs`.

Refusals:
- A refusal from a study names it, as `thevenin[i] "id": ...` or
  `faults[i] "id": ...`, and refuses the whole run (exit 4):
  - `acnet.unknown_terminal`, `acnet.unknown_node`,
    `acnet.duplicate_element` and `acnet.too_large`;
  - `acnet.inconsistent_ideal_source`, for a bolted branch between
    different held voltages;
  - `acnet.numerical_rank_loss`, for a fault matrix that is singular
    after canonicalization, exactly or to working precision. Its message
    is fs-acnet's `RankLoss`: the condition estimate and its method, the
    terminals of the near-null vector, and the lossless-resonance hint
    when it holds (FE B-W1-ACNET-13 slice 1; structured fields are the
    verb slice's).
- A network that cannot be solved without its subtransient sources is
  refused with that solve's code, under `subtransient_source prefault solve
  (E'' = V_pre)`.
- `acnet.input` (exit 3): empty `terminals` or `branches`, duplicate study
  ids, a malformed `z_ohm`, a non-positive basis, or an unknown field.

Tests (`tests/acnet_cli.rs`):
- App. B.1 at all eight corners through the verb, each motor group a
  `subtransient_source`:
  - the pairwise three-phase fault (with its `loop` diagnosis) and phase a
    to ground, against the closed form to 1e-12 and B.1's printed values
    to 1 A;
  - the fault against `|V_open / Z_aa|` of the same receipt;
  - fs-acnet called directly with the receipt's E'', bitwise except for
    the sign of zero, which receipts write as `0.0`.
- The basis conversion, E'' against the no-load prefault voltage, and no
  prefault current.
- Omitted, `[0, 0]` and `[-0.0, ±0]` fault impedances give byte-identical
  receipts, and 1 mohm does not.
- A nonreciprocal Thevenin matrix, row by row, against fs-acnet.
- A bolted branch across two jumpered nodes: the
  `fault_across_ideal_connection` diagnosis, no column, and the steady
  state's voltages byte for byte.
- Every refusal above.

No claim: every fault is one linear solve of the stated network, with fixed
EMFs and impedances. No time regime, decrement, arcing, equipment duty or
code finding is claimed.

## `acnet` verb: ZIP loads and the nonlinear steady state (FE B-W1-ACNET-04A slice 4)

A request may add `zip_load` elements and a top-level `nonlinear` block.
The block selects `fs_acnet::solve_nonlinear`: the fixed point with Anderson
acceleration, then Newton with an Armijo line search on the load's law.

- `zip_load {id, a, b, v_ref_v, s_ref_va [re, im], zip_p [z, i, p], zip_q
  [z, i, p], v_min_v}`: fs-acnet's `ZipLoad`. Every field is required,
  `v_min_v` included, with no per-unit default (FE L-2, L-17). fs-acnet
  checks the values (`acnet.bad_zip_load`).
- `nonlinear {voltage_tol_v, power_tol_va, fixed_point_max_iterations,
  anderson_depth, newton_max_iterations}`: all five are required, and the
  counts are JSON integers. fs-acnet checks the values
  (`acnet.bad_nonlinear_controls`).
  - A `zip_load` without the block is refused, and nothing is defaulted.
  - The block without ZIP loads is allowed. That is O0: the node voltages,
    element results and residuals are those of the linear request, byte for
    byte.
- With the block, the receipt adds `nonlinear {stage, fixed_point_iterations,
  newton_iterations, controls, achieved_voltage_update_v,
  achieved_power_mismatch_va, equilibrium_found: true, branch_id:
  "undetermined", dynamic_stability: "not_assessed"}` after the (empty)
  study arrays. Its `evidence.estimator` names the stage that converged,
  `domain` is fs-acnet's (model `nonlinear-phasor-zip-v1`), and its
  `no_claim` is the nonlinear one.
- v1 stays additive: the `nonlinear` object and the typed diagnostic fields
  appear only for a request with the block. A request without it keeps its
  v1 receipt and diagnostics byte for byte (pinned by test). Three texts
  change, none of them in a receipt:
  - the help, which is also the message of the usage diagnostic (exit 2);
  - the unknown-kind message, which now lists `zip_load`;
  - the unknown-request-field message, which now lists `nonlinear`.

Refusals:
- `acnet.non_convergence` (exit 4): Newton met its tolerances at no
  iterate, or only where rounding hides the loads (`unresolved_balance`).
  Newton has then run from the fixed point's last iterate and from the
  linear solve. A point only the second run reached carries
  `restarted_from_linear_solve: true` in the `nonlinear` object, which is
  otherwise unchanged. The JSON diagnostic adds `non_convergence {stage,
  cause (iteration_cap | line_search_stall | singular_jacobian |
  unresolved_balance),
  fixed_point_iterations, newton_iterations, worst_node, mismatch_va}`. It
  is a numerical failure, never voltage collapse: the plan's
  `numerical_failure` label (FE B-W1-ACNET-15), given by this code alone.
- `acnet.constant_power_below_minimum_voltage` (exit 4): the accepted
  point puts a load below its `v_min_v`. The JSON diagnostic adds
  `constant_power_below_minimum_voltage {element, voltage_v, v_min_v}`.
- Those typed fields are left out only if a value cannot be written as a
  JSON number; the message carries every value. Text mode carries the
  message alone.
- `acnet.unsupported` (exit 4): the block with `thevenin` or a
  `subtransient_source`, and with `faults` unless the request has the
  `fault_preparation` block (B-W1-ACNET-13 slice 5, below). Each study
  refused gets its own reason in the message.
- `acnet.input` (exit 3): a `zip_load` without the block, a missing or
  unknown field, shares that are not three numbers, or a count that is not
  a non-negative JSON integer.

Tests (`tests/acnet_cli.rs`):
- App. B.10 at 0.95 `P_max` (120 V behind 0.3 + j0.1 ohm, a constant-power
  ZIP load at PF 0.9 lagging) reaches the quartic's upper root to `1e-9` V
  by three routes: the fixed point (Anderson depth 3); a fixed point capped
  at 3 iterations, then Newton; and Newton from the linear start.
  - Each run's bus voltage and iteration counts are bitwise fs-acnet's own.
  - The load absorbs `S` to `1e-9` relative.
  - The receipt carries the stage's estimator, the model, the echoed
    controls, the achieved values within tolerance, and the labels.
  - The built binary writes the same bytes.
- O0 through the block, against the linear receipt byte for byte.
- The `v_min_v` 80 V refusal at the upper root (the typed voltage equals
  fs-acnet's), and the 1.05 `P_max` `line_search_stall` naming `bus`, each
  with its typed fields; text mode without them.
- Every refusal above, and the help text.
- Linear v1 bytes: BLAKE3 of the stdout and stderr of seven linear runs,
  pinned from the verb before this slice (main 0a8fc2d41c):
  - receipts: the lost neutral, ideal constraints, a three-phase
    switchboard with subtransient motors, a Thevenin study and two faults,
    and a `line` loop;
  - refusal diagnostics in JSON and text.

  An eighth, the `acnet.floating_island` refusal, was retired by FE
  B-W1-ACNET-13 slice 1, since that request now solves.

  Each `angle_deg` is the platform's `atan2`, the receipt's one libm value.
  It is checked against the `v` it follows and masked before hashing.

No claim: an equilibrium that meets the stated tolerances on the stated
network, with no branch identification, dynamic stability or evidence that
a real load follows a ZIP law.

## `acnet` verb: the load family traced from no load (FE B-W1-ACNET-04B slice 3)

A request with the `nonlinear` block may add a top-level `continuation`
block. It selects `fs_acnet::trace_load_family` alone: every ZIP load is
scaled from no load (current sources are held at their stated phasor) by
pseudo-arclength continuation, and `solve_nonlinear` is not called, so
nothing falls back to it.

- `continuation {initial_step, min_step, max_step, max_steps,
  nose_load_factor_tol}`: all five are required, `max_steps` is a JSON
  integer, and fs-acnet checks the values (`acnet.bad_nonlinear_controls`).
  The corrector uses the `nonlinear` block's tolerances and
  `newton_max_iterations`; its fixed-point fields are still required and
  checked, and otherwise unused.
- Both outcomes exit 0, and `continuation.outcome` names which one a
  receipt holds:
  - `reached`: the stated network on the upper-voltage branch. The
    receipt is the nonlinear receipt with `nonlinear.stage`
    `continuation`, `fixed_point_iterations` 0, `newton_iterations` the
    landing's corrector iterations and `branch_id`
    `upper_voltage_continuation`. The estimator is
    `fs-acnet/pseudo-arclength-continuation-real-dense-lu-v1`, and the
    receipt adds `continuation {outcome, family {label, scaled_zip_loads,
    held_current_sources}, trace {accepted_steps, rejected_steps,
    corrector_iterations, bisections, v_scale_v}, controls}` and the
    reached `no_claim`.
  - `fold_indicated`: the family's nose lies before the stated level. This
    is a computed finding, not a refusal. The receipt has no steady state
    at its top level: no `node_voltages`, `elements`, `lines`, study
    arrays or `nonlinear`. Its only fields after `convention` are
    `continuation {outcome, nose_load_factor, nose_voltage_v,
    critical_node, achieved_voltage_update_v, achieved_power_mismatch_va,
    dynamic_stability: "not_assessed", family, trace, controls,
    nonlinear_controls, nose_network}` and the fold `no_claim` (and an
    `unbalance` array of `no_steady_state` entries when the request has
    that block, ACNET-06 slice 4). `nose_network` holds the nose member's solve fields (node voltages,
    elements through domain, and the line fields), with each ZIP load
    drawing `nose_load_factor` times its law. It is not the stated
    network.
- A network without ZIP loads is allowed (O0): `reached`, label
  `loads_scaled_from_no_load{}`, with the solve part byte for byte the
  linear receipt's.
- Additive: every new field appears only with the block. A request with
  the `nonlinear` block alone keeps its receipt and diagnostics byte for
  byte (pinned by test). Two texts change, neither of them in a receipt:
  the help (also the usage diagnostic's message), and the
  unknown-request-field message, which now lists `continuation`.

Refusals:
- `acnet.input` (exit 3): the block without the `nonlinear` block (named in
  the message), a missing or unknown field, or a `max_steps` that is not a
  non-negative JSON integer.
- `acnet.bad_nonlinear_controls` (exit 4): fs-acnet's control checks, each
  naming the field.
- `acnet.unsupported` (exit 4): `thevenin`, `faults` or a
  `subtransient_source` (refused with the `nonlinear` block; `faults` needs
  `fault_preparation`, which refuses `continuation`), a
  `current_limited_source` (fs-acnet's: the family scales ZIP loads alone),
  and a node group that only ZIP loads connect: it has no state at load
  factor 0.
- `acnet.non_convergence` (exit 4): a trace that fails without a fold, with
  `non_convergence.stage` `continuation` and `cause` `step_below_minimum`,
  `iteration_cap` or `singular_jacobian`; `newton_iterations` counts every
  corrector iteration.
- `acnet.constant_power_below_minimum_voltage` (exit 4): the first checked
  point that puts a load below its `v_min_v`.

Tests (`tests/acnet_cli.rs`):
- App. B.10 at 0.95 `P_max` reaches the upper root to `1e-9` V. Its bus
  voltage, iteration counts, achieved values and trace counts are bitwise
  fs-acnet's `trace_load_family` with the same controls, and the receipt
  carries the labels, the family, the controls echo and the reached
  `no_claim`.
- At 1.05 `P_max` the receipt is `fold_indicated` with no top-level steady
  state: the nose load factor within `1e-6` relative of `1/1.05` and its
  voltage within `1e-3` V of B.10's closed-form nose. Every typed number
  and the nose member's bus voltage are bitwise fs-acnet's. The nose
  member's load draws `nose_load_factor * 1.05 P_max` to `1e-9` relative.
- The built binary writes the same bytes for both outcomes and for a
  refusal.
- O0 on the lost-neutral network, against the linear receipt byte for
  byte, and a current source held and named in the label.
- Every refusal above. The `step_below_minimum` typed fields are fs-acnet's
  number for number.
- Bytes of requests with the `nonlinear` block alone: BLAKE3 of B.10
  receipts at both stages and of both typed diagnostics, pinned from the
  verb before this slice (main 351d8363a8). Each request is written with
  literal numbers, so no platform trigonometry enters it.
- Claim words: every receipt, diagnostic and help text the suite writes
  (each `fs_cli::run` call) holds none of L-5's claim words (`verified`,
  `compliant`, `certified`, `guaranteed`, `safe`, `complete`) and no
  `unverified`, as a whole token compared case-insensitively. The binary
  runs repeat requests that the library has already run.

No claim: `reached` is an equilibrium on the branch the trace followed,
with its dynamic stability not assessed. `fold_indicated` claims neither a
dynamic collapse nor that no other admissible operating state serves the
stated load.

## `acnet` verb: X/R, the single R-L peak and voltage unbalance (FE B-W1-ACNET-06 slice 4)

Two optional top-level blocks. Each receipt array appears only when the
request has its block, so a request without either keeps its receipt and
diagnostics byte for byte (the linear and nonlinear pins above still
hold). Two texts change, neither of them in a receipt: the help (also the
usage diagnostic's message), and the unknown-request-field message, which
now lists `xr` and `unbalance`.

- `xr [{id, at}]`, with `at` `[p]` (p to the reference) or `[p, q]` (p to
  q): fs-acnet's `peak_equivalent_xr`, which carries `x_over_r`'s result.
  The array follows the study arrays. Each entry is `{id, at, z_ohm,
  i_sym_a, complex_thevenin, separate_rx, peak_equivalent_xr {label,
  reason, complex_thevenin, separate_rx}, domains {complex_thevenin,
  separate_rx, peak_equivalent_xr}}`:
  - `z_ohm` is the driving-point impedance, and `i_sym_a` is
    `|V_open| / |Z|` of a bolted fault there, or `null` where that is not
    finite;
  - `complex_thevenin {x_over_r}`, and `separate_rx {r_sep_ohm, x_sep_ohm,
    x_over_r, shorted_in_r_network, shorted_in_x_network}` with both lists
    sorted;
  - `label` is `exact(single_rl)` with `reason` `null`, or
    `estimate(single_rl_equivalent)` with `reason {kind:
    shunt_admittance | current_source | prefault_current, element}` or
    `{kind: several_ratios, first, second}`;
  - each of the two factors is `{x_over_r, factor, peak_a}`, with `peak_a`
    = `factor` √2 `i_sym_a`. The peak is always computed; there is no
    opt-in.
- A value that does not exist is exit 0, written in its place:
  - `{"not_computed":"zero_resistance"}` for the complex ratio;
  - `{"not_computed":"separate_rx_undefined","part":"resistance"|"reactance","cause":"shorted_at_driving_point"|"not_separable"|"refused"|"ratio_overflow","element":<id>|null,"error":<code>|null}`
    for the separate reduction, where `error` is the refusal's code when
    `cause` is `refused`;
  - `{"not_computed":"ratio_not_computed"|"non_finite_ratio"|"negative_ratio"|"no_finite_current"}`
    for a factor.
- Each `xr` entry factors the stated network again (each subtransient
  source carrying its E''), and the separate reduction factors its two
  reduced networks. The one-factor rule of the Thevenin and fault studies
  does not cover `xr`.
- `unbalance [{id, lines [a, b, c], rotation: abc | acb}]`: fs-acnet's
  `voltage_unbalance` of the three line nodes' voltages in the receipt's
  top-level steady state (linear, nonlinear, or continuation `reached`).
  The array follows the study arrays, `xr`, `nonlinear` and
  `continuation`, whichever the receipt has. Each entry is `{id, lines,
  rotation, line_to_line_v, magnitudes_v, average_v, max_deviation_ratio,
  negative_sequence_ratio, sequences {zero, positive, negative},
  definitions}`, all from the line-to-line set; no line-to-neutral
  sequences are written (W1's consumer, S2.motor_unbalance, reads
  line-to-line).
  - On `fold_indicated` each entry is `{id, lines, rotation,
    "not_computed":"no_steady_state", definitions}`; nothing is read from
    `nose_network`.
  - A set without a ratio is exit 0, with `not_computed` `zero_average` or
    `no_positive_sequence`. fs-acnet's other two `SequenceError` causes are
    written the same way, as `non_finite` and `non_finite_result`.

Refusals:
- `acnet.unsupported` (exit 4): `xr` with the `nonlinear` block, and so
  with `continuation`. X/R is of the linear network, fs-acnet refuses a
  ZIP load there, and the verb does not linearize a nonlinear steady
  state.
- An fs-acnet refusal in an `xr` entry names it, as `xr[i] "id": ...`, and
  refuses the whole run (exit 4), for example `acnet.unknown_terminal`.
- `acnet.input` (exit 3): an `at` of other than one or two nodes; `lines`
  of other than three nodes, with an undeclared node, or naming one twice;
  a missing or unknown `rotation`; duplicate ids; an unknown field; a block
  that is not an array.

Tests (`tests/acnet_cli.rs`). Each network is written once as an
fs-acnet `NetworkSpec`, and its request is written from it:
- Seven networks through `xr`, each entry equal to fs-acnet's
  `peak_equivalent_xr`, number for number:
  - App. B.16: `estimate`, `several_ratios` z1/z2, factors 1.014579196 (to
    1e-9) and 1.077364446547285;
  - one R-L model at X/R 4: `exact`, `I_sym` 277 / (0.17 √17) and
    `peak_a` 825.690790295628 A to 1e-14, both factors κ(4);
  - two sources 30° apart, between p and q: `exact`, `I_sym`
    2 sin 15° / (1.5 √17) to 1e-14;
  - a network whose reductions short `["a_reactor"]` and
    `["c_load","m_load"]`;
  - one network for each other reason: `shunt_admittance`,
    `current_source` and `prefault_current`.
  The B.16 receipt from the built binary is the same bytes.
- `not_computed`: a lossless path, a capacitive path, a bolted driving
  point (`i_sym_a` and `element` null), a resistor across an ideal source
  (`refused`, `acnet.inconsistent_ideal_source`), and a two-conductor
  branch without resistance (`not_separable`).
- `unbalance`:
  - the 480/470/460 V set at 2.1277 % and 2.4576 % (to 5e-5 percentage
    points), `acb` the reciprocal ratio to 1e-12, equal to fs-acnet's on
    the linear solve and the binary's bytes;
  - three lines at one potential give `zero_average`;
  - App. B.10 at 0.95 `P_max` through `nonlinear` and through
    `continuation` (`reached`), each equal to fs-acnet's on that steady
    state;
  - at 1.05 `P_max`, the fold gives `no_steady_state` for both entries.
- Every refusal above, and the help text.
- BLAKE3 of two receipts, pinned from the verb at this slice: B.16's `xr`,
  and the 480/470/460 V `unbalance` read both ways.
- Claim words, as above, for every new receipt and diagnostic.

No claim: `peak_a` is the first peak of a single R-L branch at the worst
closing angle from zero prefault current. An `estimate` label says the
network is not one R-L model. No multimode peak (`peak_multimode`, below),
decrement, equipment duty or code finding is claimed. The unbalance
figures are of the stated steady state's line-to-line voltages.

## `acnet` verb: coupled units, three-phase banks and centre-tapped units (FE B-W1-ACNET-03 slice 4)

Three element kinds, each read field for field into fs-acnet's own type
(`src/acnet_command/coupled.rs`). The verb parses shapes only: fs-acnet
checks every value, and nothing is defaulted. A request without these
kinds keeps its receipt and diagnostics byte for byte (the pins above
still hold). Two texts change, neither of them in a receipt: the help
(also the usage diagnostic's message), and the unknown-kind message, which
now lists the three kinds.

- `coupled_unit {id, s_rated_va, windings [{id, pos, neg, v_rated_v,
  tap}], leakage [{windings [a, b], r_pct, x_pct, base {s_va, taps [a, b],
  reference_temperature_c}}], magnetizing? {winding, g_pct, b_pct}}`: one
  `CoupledUnit`, a single core.
- `sequence_source {id, lines [3], neutral, emf_v [3], z1_ohm, z2_ohm,
  z0_ohm}` (FE B-W1-STUDY-03): a three-phase source with its own
  zero-sequence impedance, zero allowed.
  - `SequenceSource::elements` builds `{id}.a`, `{id}.b`, `{id}.c` and, unless
    `z0_ohm` equals `z1_ohm`, the neutral branch `{id}.n` and the node
    `{id}.s`. The network holds those, and the node is not listed in `nodes`.
  - A network section adds `sequence_sources [{id, elements, star, z1_ohm,
    z2_ohm, z0_ohm, neutral_ohm, model}]`.
  - A source that cannot be built is `acnet.bad_sequence_source`. That holds
    for a `z2_ohm` other than `z1_ohm`: a machine or an inverter is not one.
- `regulated_generator {id, lines [3], neutral, set_line_v, rated_line_v,
  z2_ohm, z0_ohm, derated {apparent_va, power_w}, droop?}` (FE B-W2-GEN.1;
  `src/acnet_command/generator.rs`): a machine whose regulator holds its
  positive-sequence terminal voltage, the network's one source. The request
  then needs `voltage_hold {voltage_tol_v, max_solves}`; either without the
  other is `acnet.input`.
  - fs-acnet's `hold_voltage` finds the EMF first, with the slips of motors
    that state `converted_w`. Every other field is of the network with that
    EMF. It holds `{id}.a`, `{id}.b`, `{id}.c` and, unless `z0_ohm` equals
    `z2_ohm`, `{id}.n` and the node `{id}.s`, which is not listed in `nodes`.
  - The receipt adds `regulated_generator {id, elements, star, set_line_v,
    voltage_v {positive, negative, zero}, current_a {..}, load
    {line_current_a, power_w, reactive_var}, capability {line_current_a,
    power_w}, solves, max_solves, voltage_tol_v, no_claim}`.
  - Without `derated` the answer is `acnet.missing_input` (`derated_capability`).
    A load above it is `acnet.generator_limit_active` with
    `generator_limit_active {element, limits, load_at_set_voltage, capability}`,
    `limits` from `line_current` and `power`. Too few solves is
    `acnet.generator_voltage_not_held`. Another source in the network or a
    value out of range is `acnet.bad_regulated_generator`, and a motor that is
    not running `acnet.bad_induction_motor`.
  - Two to eight of them each need `droop {no_load_hz, hz_per_w, v_per_var}`,
    and the request `load_share {voltage_tol_v, frequency_tol_hz,
    max_iterations}` in place of `voltage_hold` (FE B-W2-GEN.2;
    `src/acnet_command/load_share.rs`). The frequency is
    `no_load_hz - hz_per_w P` for every one, and its voltage
    `set_line_v - v_per_var Q`. Powers are of three phases. The receipt adds
    `load_share {frequency_hz, generators [{id, elements, star, set_line_v,
    droop, voltage_v, current_a, load, capability}], iterations, max_iterations,
    voltage_tol_v, frequency_tol_hz, no_claim}`.
  - One without a droop is `acnet.unsupported_configuration`,
    `unsupported_configuration(parallel_grid_forming_without_droop)`. A share
    above a capability is `acnet.generator_limit_active`, its load under
    `load_on_its_droop`. The others are `acnet.bad_load_share` and
    `acnet.load_share_not_settled` with `load_share_not_settled {max_iterations,
    voltage_off_v, frequency_off_hz}`. A droop on a machine alone is
    `acnet.input`.
  - `thevenin`, `faults`, `xr`, `peak_multimode`,
    `fault_preparation`, `islands`, `stall`, `steady_states`, `continuation`,
    `regulation` or `harmonics` beside it is `acnet.unsupported`.
- `motor_start {datasheet, starting, elements, reactance}` (FE B-W2-GEN.3;
  `src/acnet_command/motor_start.rs`): the motors in `starting`, at slip 1, start
  on the request's `regulated_generator`. `voltage_hold` holds the voltage
  before, and every other output is of the network during the start.
  - `datasheet` is as in `generator_fault`. Its `dip_curve [[step_va, dip], ..]`
    governs when its dip is deeper than that of the EMF behind the reactance.
    `reactance` is `transient` (`X'd`) or `subtransient` (`X''d`).
  - The receipt adds `motor_start {generator, elements, star, starting, before
    {voltage_v, current_a, load, capability}, reactance, reactance_ohm, emf_v,
    step_va, emf_dip, curve_dip | null, governs "internal_emf" |
    "datasheet_dip_curve", voltage_v, current_a, dips [{element, before_v,
    during_v, dip}], solves, max_solves, voltage_tol_v, no_claim}`. `dips` are of
    the starting motors, then of the block's `elements`.
  - A curve that ends below the step is `acnet.step_beyond_dip_curve` with
    `step_beyond_dip_curve {element, step_va}`; the others are
    `acnet.bad_motor_start` and `acnet.motor_start_not_solved`. Beside `faults`,
    `thermal` or a block that `voltage_hold` refuses it is `acnet.unsupported`,
    and so it is on several generators.
- `dynamics {motors, generator?, regulators?, disconnected, events, watched,
  state_of_charge?, initial_states, settled {over_s, within}, horizon_s, sample_s,
  tolerance, emf_tol_v, max_solves}` (FE B-W2-ACNET-RMS.4;
  `src/acnet_command/dynamics.rs`): the course of the motors' speeds, a generator
  set and the taps through the events, once from each of `initial_states`.
  - `motors [{element, pole_pairs, inertia_kg_m2, load_torque_nm [[rad/s, N m],
    ..]}]` names every `induction_motor`. `generator {datasheet, regulator {gain,
    integral_per_s, exciter_time_s, ceiling_v}, governor {no_load_rad_s,
    droop_rad_s_per_nm, time_constant_s, max_torque_nm}}` goes with the request's
    one `regulated_generator`; `datasheet` is as in `generator_fault`.
    `regulators [{element, tap_min, tap_max, setpoint_v, bandwidth_v,
    line_drop_ohm, delay_s, repeat_delay_s}]`.
  - An event is `{time_s, connect}`, `{time_s, disconnect}` or `{time_s, source,
    emf_v}`. Motors, `zip_load`s and `impedance`s are connected and disconnected.
  - A start is `{id, from "equilibrium" | "carried", slips [{element, slip}]?}`.
    `from "stall_bracket"`, and the block beside `stall`, is
    `acnet.stall_bracket_start`.
  - The receipt adds `dynamics {generator {id, elements, star} | null, watched,
    state_of_charge | null, controls, assessments [{dynamic_stability {assessed
    {model, initial_state {id, from, slips}, disturbance {disconnected, events},
    outcome}}, dips [{element, before_v, lowest_v, at_s, dip}], generator_dip |
    null, tap_changes, samples [{time_s, watched_v, motors, generator, taps}],
    solves}], no_claim}`. `outcome` is one of `settles {to_equilibrium}`,
    `does_not_settle {state_at_horizon}` and `leaves_domain {variable, element,
    time_s, value}`.
  - Every other output is of the network at the first start, before the events,
    and its own `dynamic_stability` stays `not_assessed`.
  - Codes: `acnet.bad_dynamics`, `acnet.equilibrium_not_found`,
    `acnet.dynamics_out_of_solves`, `acnet.machine_not_matched`. A network
    without a solution during a run has the code and the fields of the solver's
    own refusal, and `dynamics_stopped {initial_state, time_s}`. Beside a block
    that reads the network at another state it is `acnet.unsupported`.
- `generator_fault {datasheet, field, shunt_field_ceiling_v?, voltage_tol_v,
  times_s, elements}` (FE B-W2-GEN.2; `src/acnet_command/generator_fault.rs`):
  the current a `regulated_generator` feeds into each of `faults`, over time. It
  needs `fault_preparation`, which prepares the network with the voltage held;
  without the block both stay `acnet.unsupported` beside a generator.
  - `datasheet {rated_va, rated_line_v, frequency_hz, pole_pairs, xd_pu,
    xd_transient_pu, xd_subtransient_pu, xq_pu, xq_subtransient_pu,
    td_transient_s, td_subtransient_s, tq_subtransient_s, inertia_kg_m2,
    excitation, sustained {current_pu, duration_s}?, dip_curve [[step_va, dip],
    ..]?}` is fs-phs's wound-field machine; the curve is not used here. `excitation` is exactly `shunt`, `PMG` or `AREP`; the last two need
    `sustained`. One it refuses is `acnet.bad_generator_datasheet`.
  - `field` is `held` for the classical decrement or `excited` for what the
    excitation does. A shunt machine needs `shunt_field_ceiling_v` for any fault
    but a bolted one at its terminals, else `acnet.missing_input`.
  - A `faults[]` entry is `{id, method "generator_fault", regime, branches,
    generator {id, excitation, field, prefault, subtransient {emf_v,
    reactance_ohm, voltage_v, current_a}, decrement {transient, sustained,
    basis, rates_per_s, lasts_s} | null}, times [{time_s, known, elements [{id,
    currents_into_terminals}]}], at_once {node_voltages, elements, residuals,
    evidence, domain}, no_claim}`. `times[].elements` are the machine's three
    lines, the fault's branches and the elements the block names. `known` is
    false, and every current null, past the time the datasheet speaks for and
    after time zero of a `first_cycle` study.
  - The route is `generator_first_cycle` or `generator_decrement`. A network the
    law does not describe is `acnet.bad_generator_fault`.
- `grid_forming_inverter {id, system, lines, neutral, line_to_neutral_v,
  continuous_a, surge [{current_a, duration_s}], dc?}` (FE B-W2-PV.2;
  `src/acnet_command/inverter.rs`): an inverter that holds the voltages of an
  island. `system` is `single_phase_2wire`, `split_phase_3wire` or `wye_4wire`.
  The request then needs `island {duration_s}`, a number or `null` for a demand
  that does not end; either without the other is `acnet.input`.
  - The network holds one ideal source per line, `{id}.1` and on. The receipt
    adds `island {id, system, line_to_neutral_v, lines [{node, current,
    power_va}], demand_a, duration_s, limit {current_a, duration_s}, power_w,
    dc, no_claim}`. Motors that state `converted_w` find their slips there.
  - A line current above the figure that lasts `duration_s` is
    `acnet.source_current_limit_exceeded` with `source_current_limit_exceeded
    {source, demand_a, limit_a, limit_duration_s, duration_s}`. More active
    power than the DC side has is `acnet.source_power_exceeded` with
    `source_power_exceeded {source, demand_w, available_w}`. Both are findings
    about the design and give no voltage. A value out of range or another source
    is `acnet.bad_inverter`.
- `grid_following_inverter {id, pos, neg, setpoint_va, current_limit_a, dc?}`
  (FE B-W2-PV.2): a current-limited source; it needs the `nonlinear` block. The
  receipt adds `grid_following_inverters [{id, limits, setpoint_va, power_va,
  voltage, current, current_limit_a, dc}]`, `limits` from `dc_power` and
  `current`.
- `dc {efficiency, available_w}` states an inverter's DC side; `dc {efficiency,
  array {card, modules_per_string, strings, cell_temperature_k,
  irradiance_w_m2}}` takes the array's largest power from fs-phs, with the card
  and the refusals of `pv-array`. The receipt names the card.
- Beside either inverter `thevenin`, `faults`, `xr`, `peak_multimode`,
  `fault_preparation`, `islands`, `stall`, `steady_states`, `continuation`,
  `regulation`, `voltage_hold`, `load_share` or `harmonics` is
  `acnet.unsupported`, and beside a grid-forming one `thermal` too. A second
  grid-forming one is `acnet.unsupported_configuration`.
- `three_phase_bank {id, s_rated_va, high, low, clock, core, r_pct, x_pct,
  base, magnetizing? {side: high | low, g_pct, b_pct, zero_sequence?
  {r_pct, x_pct}}}`:
  - each side is `{lines [3], connection, v_line_v, tap}`, where
    `connection` `wye` takes a `neutral` and `delta` takes none;
  - `core` is `single_phase`, `three_limb`, `five_limb` or `shell`;
  - `ThreePhaseBank::elements` builds three cores, `{id}.a`, `{id}.b` and
    `{id}.c`, and the network holds those;
  - `zero_sequence` is the core's stated zero-sequence magnetizing impedance
    (not for `single_phase`): the network then also holds the branch
    `{id}.m`, which `banks[].cores` does not list.
- `centre_tapped_unit {id, s_rated_va, high [2], v_high_v, high_tap, low
  [X1, X2, X3], v_half_v, low_tap, r_pct, x_pct, base, halves?,
  magnetizing?}`:
  - `halves` is either `{declared {h_x1x2, h_x2x3, x1x2_x2x3: {r_pct,
    x_pct, base}}}` or `{factors {x1x2, x2x3: {k_r, k_x}}}`;
  - `CentreTappedUnit::element` builds one coupled unit with windings `H`,
    `X1X2` and `X2X3`.

A network section of a receipt (top level, or `continuation.nose_network`)
whose network holds a coupled unit adds three fields after `domain` and
the line fields. The domain's predicates already name
`coupled_unit.r_at_stated_reference_temperature` (fs-acnet slice 3).
- `coupled_units [{id, leakage_passive, pairs}]`: one entry per core, in
  network order.
  - `pairs` comes from `CoupledUnit::stamped_pairs`: `{windings [a, b],
    z_pu, r_pct, x_pct, base {s_va, taps, reference_temperature_c}}`, with
    `z_pu` on the unit's rating beside the declared values and test base.
  - `leakage_passive` is `CoupledUnit::passivity(..).passive()`.
- `banks [{id, cores, notes}]`: each bank's core ids and fs-acnet's model
  notes for its core type.
- `gauge_islands [{gauge, nodes, link, voltages: "relative_to_gauge"}]`:
  node sets with no path to the reference or an ideal source, `link`
  `windings` (windings link them to the energized network) or `isolated`
  (nothing does; FE B-W1-ACNET-13 slice 1). Their voltages are solved
  relative to the gauge node. A receipt without a coupled unit whose
  network has an isolated island adds `gauge_islands` alone, after the
  line fields. That request was refused as `acnet.floating_island`
  before, a code no longer issued. A receipt with no island and no
  coupled unit keeps its bytes.

Refusals:
- A bank's or a centre-tapped unit's builder refuses the whole request
  while it is read (exit 4), with fs-acnet's code:
  - `acnet.missing_input` adds `element` and `input` to the diagnostic:
    `half_winding_impedance` for a centre-tapped unit without `halves`,
    and `zero_sequence_magnetizing` for a three-limb bank without
    `magnetizing.zero_sequence`;
  - `acnet.bad_coupled_unit`, for example for a clock number whose parity
    the two connections cannot give, or a factor that is not positive;
  - `acnet.non_finite` and `acnet.empty_name`.
  A `coupled_unit`'s own description is checked where it is stamped, as
  for every element.
- `acnet.island_common_mode` (exit 4): a study against the reference or
  across a gauge island's boundary, named as `faults[i] "id": ...` (or
  `thevenin[i]`), for example a line-to-ground fault on an ungrounded
  secondary.
- `acnet.bad_fault_preparation` and `acnet.outside_compensation_domain`
  are fs-acnet's fault-preparation refusals (FE B-W1-ACNET-13 slice 2),
  and `acnet.bad_current_limited_source` and
  `acnet.current_limited_source_angle_undefined` its current-limited
  source's (slice 3). Requests reach them through the
  `fault_preparation` block and the `current_limited_source` kind (slice
  5, below); `acnet.outside_compensation_domain` is not a refusal there,
  but the route the receipt records.
  `acnet.factored_values_mismatch` is fs-acnet's refusal of a factor
  presented with changed values (slice 4); the verb factors each request
  itself and never holds a factor across requests, so none reaches it.
- `acnet.input` (exit 3):
  - a `connection` other than `wye` or `delta`, a `wye` side without a
    `neutral`, or a `delta` side with one;
  - a `clock` that is not a non-negative integer, or an unknown `core`;
  - `halves` holding both or neither of `declared` and `factors`;
  - `high`, `low`, `lines`, `taps` or a pair's `windings` with the wrong
    count;
  - an unknown field.

Tests (`tests/acnet_cli.rs`). Each network is written as an fs-acnet
`NetworkSpec`, and its request is written from it:
- App. B.1 through a Dyn1 `three_phase_bank` (single-phase cores,
  grounded neutral), at `b1_cases`' five cases without the motor group:
  - the three-phase and line-to-ground fault currents are each the closed
    form to 1e-9 and B.1's printed value to 1 A;
  - they equal fs-acnet's `fault` on the bank's own cores, bit for bit;
  - the same network sent as the three cores' `coupled_unit` elements
    gives the same receipt bytes, except the `banks` entry;
  - `coupled_units` equals fs-acnet's `stamped_pairs` and `passivity`
    (each core %X 5.75 on a third of the bank's test base). The domain
    predicate is named, and `gauge_islands` is empty.
- An ungrounded wye secondary: `gauge_islands` names `X1` with `X1`, `X2`,
  `X3` and `n`; `X1` is 0 V; every line-to-line voltage is 480 V to 1e-9.
- Five-limb and shell banks: `notes` equal fs-acnet's for that core. A
  three-limb bank without zero-sequence data is refused.
- App. B.2b through a `centre_tapped_unit` with FE's factors and corner as
  inputs:
  - 1.0/0.90 at nameplate: L1-N 11,574 A and L1-L2 5,208 A;
  - the -10 % %Z, 1.05 pu corner: L1-N 13,503 A and L1-L2 6,076 A;
  - the point-to-point estimate there: L1-N 10,127 A.
  Each is its closed form to 1e-12, the appendix to 0.5 A, and fs-acnet's
  bit for bit. L2-N equals L1-N for equal halves. The 1.0/0.90 leakage
  set is not passive and the 1.5/1.2 set is.
- Every field the verb reads reaches fs-acnet unchanged. Three cases:
  - unequal per-half factors, with resistance and magnetizing;
  - declared halves on their own test bases and reference temperatures;
  - a resistive bank magnetized on its high side.
  Each receipt's node voltages, fault terminal currents and
  `coupled_units` entries equal fs-acnet's bit for bit. The bank's receipt
  is also that of its three cores sent as `coupled_unit` elements, each
  with its `magnetizing`.
- Fifteen refusals, each with its code and text, and the help text.
- Claim words, as above, for every new receipt and diagnostic.

No claim:
- A bank is three independent cores, the model of a bank of single-phase
  units. A five-limb or shell bank, and a bank with stated zero-sequence
  data, carries fs-acnet's model note for its core.
- The factors form makes the half-to-half pair consistent with the
  nameplate. That is a property of the model, not evidence of a real
  unit's half-winding impedances.
- `leakage_passive` is of the stated leakage set.
- No equipment duty or code finding is claimed.

## `acnet` verb: fault-model preparation and the current-limited source (FE B-W1-ACNET-13 slice 5)

A request may add `current_limited_source` elements and a top-level
`fault_preparation` block (`src/acnet_command/prepare.rs`).

- `current_limited_source {id, pos, neg, s_va [re, im], i_limit_a}`:
  fs-acnet's `CurrentLimitedSource`, constant-PQ with proportional
  limiting: it delivers `s_va` out of `pos` with `|I| <= i_limit_a`. It is
  not an inverter response envelope (B-W2-INV-ENV), and its current is
  never the current available to operate a protective device.
  - It needs the `nonlinear` block (`acnet.input` without it), and
    fs-acnet checks its values (`acnet.bad_current_limited_source`).
  - A nonlinear steady state whose network holds one has its own
    `no_claim`, which states that domain. A request with ZIP loads alone
    keeps its `no_claim`.
- `fault_preparation {regime, prefault, loads, motors, controls}`: every
  field is required, and nothing is defaulted.
  - `regime`: `first_cycle`, `interrupting`, `time_delayed` or `steady`.
  - `prefault`: `solved` (the declared network's steady state, under the
    `nonlinear` controls when it holds a ZIP load or current-limited
    source) or `no_load` (every ZIP load and current-limited source
    removed).
  - `loads [{element, representation}]`: each ZIP load that is not a
    motor, as `constant_impedance_at_prefault`, `omitted` or `kept`.
  - `motors [{element, z_subtransient_ohm}]`: each motor, the element
    being the `zip_load` that is its running load, or an
    `induction_motor` (below).
  - `controls [{element, state, justification}]`: each current-limited
    source's limit, `solved` or `frozen`.
  fs-acnet prepares the declared network (`prepare_fault`). An undeclared
  load or limit is `acnet.missing_input` (input `fault_representation`),
  and a frozen limit is `acnet.bad_fault_preparation`. Both are named
  under `fault_preparation: ...`.
- Every `faults[]` entry is computed on the prepared network. The verb asks
  fs-acnet for that network's factor (`PreparedFault::factor`):
  - When the prepared network is linear (every load constant-impedance or
    omitted, every motor its E'' behind z''), each fault comes from that
    one factor by one-shot compensation, in the studies section's entry
    format. `fault_preparation.route` is `{kind: "one_shot_compensation"}`.
  - When it keeps a ZIP load or a current-limited source, fs-acnet refuses
    that factor (`OutsideCompensationDomain`). Each fault is then solved
    with its branches inserted (`PreparedFault::solve_fault`) under the
    `nonlinear` controls. `route` is `{kind: "nonlinear_fault_solve",
    compensation_refused {code: "acnet.outside_compensation_domain",
    elements}}`.
  - Such an entry is `{id, method, regime, branches, limits, nonlinear,
    node_voltages, elements, residuals, evidence, domain, no_claim}`.
    `method` and `no_claim` are fs-acnet's `NONLINEAR_FAULT_METHOD` and
    `NONLINEAR_FAULT_NO_CLAIM`. Each branch is `{id, from, to, z_ohm,
    currents_into_terminals, indeterminate, power_absorbed}`, and each
    limit `{element, voltage, current, unlimited_a, limit_a, active}`.
    `nonlinear` holds the faulted solve's stage and iteration counts.
- The top-level steady state stays the declared network's, as without the
  block (linear, or nonlinear under the block), and so do its `unbalance`
  entries.
- The receipt adds `fault_preparation {regime, prefault,
  prefault_node_voltages, elements, route, no_claim}` after the
  `nonlinear` object, if there is one. Each element is `{element,
  representation, ..., justification}`, with the values of fs-acnet's
  `FaultRepresentation`:
  - a constant-impedance load: `v_pre`, and `z_ohm` (null when the load
    draws nothing there);
  - a motor: `v_pre`, `i_pre`, `emf` and `z_ohm`;
  - a current-limited source: `v_pre`, `i_pre`,
    `limit_active_at_prefault`, `state` and `declared_justification`.
- The verb factors each request itself. No factor outlives a request, so
  slice 4's `acnet.factored_values_mismatch` is never reached.
- A request without the block or the kind keeps its receipt and
  diagnostics byte for byte (the BLAKE3 pins hold). Texts that change, none
  of them in such a receipt:
  - the help;
  - the unknown-kind and unknown-request-field messages, which now list
    `current_limited_source` and `fault_preparation`;
  - the `nonlinear` block's study refusals (below).

Refusals:
- `acnet.input` (exit 3):
  - the block without `faults`;
  - a missing or unknown field;
  - a `regime`, `prefault`, `representation` or `state` outside its names;
  - a `current_limited_source` without the `nonlinear` block.
- `acnet.unsupported` (exit 4):
  - the block with `thevenin`, a `subtransient_source` or
    `continuation`: the verb computes only the faults and `xr` of a
    prepared network;
  - `faults` with the `nonlinear` block but without this block;
  - `thevenin` or a `subtransient_source` with the `nonlinear` block.
- fs-acnet's preparation and solve refusals keep their codes. The solve
  refusals are named as `faults[i] "id": ...`:
  - `acnet.missing_input` and `acnet.bad_fault_preparation`;
  - `acnet.non_convergence` and
    `acnet.constant_power_below_minimum_voltage`, each with its typed
    diagnostic fields;
  - `acnet.current_limited_source_angle_undefined`: a bolted fault at a
    limited source's terminals.

Tests (`tests/acnet_cli.rs`):
- B.1's 1,500 kVA motor group, declared in `motors` as running ZIP loads
  (500 kVA at PF 0.85 per phase, test input):
  - Under `no_load`, the three-phase and line-to-ground faults are the
    `subtransient_source` receipt's, bitwise. They are also B.1's closed
    form (52,450 A) to `1e-12`.
  - Under `solved`, the faults and each motor's E'' are fs-acnet's
    (`prepare_fault`, `factor`, `fault`), bitwise, and the fault current
    moves (51,192 A).
- The bead's R04 case, on fs-acnet's slice-3 network: B.1's phase a with a
  100 + j20 kVA source limited to 400 A, its limit inactive at the
  prefault point. A 0.002 ohm fault at the bus:
  - goes the nonlinear route, with compensation refused naming `g`;
  - activates the limit, with the unlimited current above 3 times the
    limit;
  - gives the bus voltage of the closed form to `1e-9`, and of fs-acnet
    (`prepare_fault`, `solve_fault`) bitwise, with the branch and limited
    currents;
  - writes the same bytes from the built binary.
  The steady state without faults carries the limited source's
  `no_claim`.
- Ten refusals carry their codes and needles, and the help names the kind
  and the block. Every text passes the claim-word scan.

## `acnet` verb: motors (FE B-W1-ACNET-04C)

`induction_motor {id, lines [a, b, c], stator_ohm, magnetizing_ohm, rotor_ohm,
slip}` is fs-acnet's `InductionMotor` (`src/acnet_command/motor.rs`). Every
field is required, except that `converted_w` may stand in place of `slip` (below).
A receipt whose network holds one adds `motors [{id, slip,
z_positive_ohm, z_negative_ohm, i_positive_a, i_negative_a,
rotor_loss_positive_w, rotor_loss_negative_w, converted_w}]`; any other
receipt is unchanged byte for byte. A value out of range is
`acnet.bad_induction_motor`, and `faults` or `xr` with one is `acnet.unsupported`
without a `fault_preparation` block.

The block declares each motor in `motors`, or in `loads` as `omitted`; one it
does not name is `acnet.missing_input`. `motors` takes `z_subtransient_ohm`, per
phase, or `impedance: "constant_rotor_flux"`, fs-acnet's `fault_impedance_ohm`
of the declared circuit; both, or the second for a `zip_load`, is `acnet.input`.
Its record is `{element, representation: "subtransient_motor", star, sources
[3], v_pre [3], i_pre [3], emf [3], z_ohm, justification}`, and the faults'
`node_voltages` and `elements` name its star node and three sources. `motors` in
the receipt stays the declared network's steady state. `xr` beside the block is
of the prepared network, so it holds the motors' contribution.

The `harmonics` block (fs-acnet's `inject_harmonics`;
`src/acnet_command/harmonic.rs`; FE B-W1-HARM-01) adds the harmonic currents
that stated loads draw. `loads [{element, angle_reference?,
magnitude_normalization, rated_current_a, spectrum [{order, magnitude,
angle_deg?}]}]`, `passive_loads [{element, model}]`, `background [{element, order,
voltage_v, angle_deg?}]` and `domain {thd_v_max, individual_v_max, band_orders,
band_samples, nonlinear_share_screen?}`. `angle_reference` is
`fundamental_voltage` or `fundamental_current`; any other spelling is
`acnet.input`, as is `rated_current_a` without `per_rated` or the reverse.
Without `angle_reference` the stated angles are unknown. The rest of the
receipt is of the fundamental steady state (after `regulation` or
`shaft_loads`), and `harmonics {tier: "H0", method, bound_method, orders [{order,
frequency_hz, injections, elements [{id, currents_a}], kcl_max_abs_a}], totals
[{id, terminals [{fundamental_a, rms_a, bound}], heating_w?}], loads [{element,
fundamental_v, thd_v, orders, driving_point}], nonlinear_share, above_screen,
domain, no_claim}` is added; without the block the receipt is unchanged byte for
byte. A current or voltage is `{phasor: [re, im]}`, or `{bound: m}` where an angle
is unknown. A `line` is computed again at each order's frequency, and one with
`proximity: multipole` has the heat of its conductors in each other's current in
`heating_w` (an upper bound where the angles are unknown). A malformed
study is `acnet.bad_harmonic_study`, a load or source without a harmonic model
`acnet.missing_input`, and a study outside its domain
`acnet.harmonic_injection_domain` with `harmonic_injection_domain {element, cause:
driving_point_peak | individual_voltage | total_distortion, ...}`. Beside
`thevenin`, `faults`, `xr`, `continuation`, `fault_preparation`, `islands`, `stall`,
`steady_states`, `peak_multimode`, a `remote_return` or a `subtransient_source` it is
`acnet.unsupported`.

`steady_states {loads, distinct_voltage_v}`, only beside `nonlinear`
(`src/acnet_command/states.rs`; FE fe-o2mj), adds fs-acnet's
`search_steady_states`: `steady_states {distinct_voltage_v, starts, exhaustive:
false, reported_state, states [{start, ...}], unsolved [{start, code, message}],
no_claim}`. The top level stays the state the plain solve or the continuation
reached, and `reported_state` is its index among `states`, or null when the
search did not reach it or the continuation ended at a fold. Each state has the
solve fields, `unbalance` readings (when the request asks for them) and
`nonlinear` object of a nonlinear receipt; `start` is `{kind:
linear}` or `{kind: scaled_load, element, scale}`. A search that cannot be run is
`acnet.bad_state_search`. With `shaft_loads` each state has its own slips and its
own `shaft_loads` object. Beside `fault_preparation`, `islands`, `stall`,
`regulation` or `harmonics` it is `acnet.unsupported`. Without the
block the receipt is unchanged byte for byte.

A motor that states `converted_w` has its slip solved for that power, and the
request then needs `shaft_loads {power_tol_w, max_solves}` (fs-acnet's
`carry_shaft_loads`; `src/acnet_command/shaft.rs`; FE fe-ld65). Every other
field of the receipt is of the network at the solved slips, and `shaft_loads
{motors [{element, load_w, slip, converted_w}], solves, max_solves, power_tol_w,
no_claim}` is added; without the block the receipt is unchanged byte for byte.
Both `slip` and `converted_w`, neither, or the block without such a motor or the
reverse is `acnet.input`. A power that is not positive is `acnet.bad_shaft_load`,
a control out of range `acnet.bad_shaft_load_controls`, and a power the motor
cannot convert, or too few solves, `acnet.shaft_load_not_carried` with
`shaft_load_not_carried {cause: beyond_largest_power, element, load_w,
largest_w}` or `{cause: solve_limit, max_solves}`. Beside `regulation`, `stall`,
`continuation` or a `subtransient_source` it is `acnet.unsupported`.

`thermal {enabled: true, temperature_tolerance_k, max_iterations, damping, cable
{temperature_tolerance_k, max_solves, temperature_range_k}, air_properties [..],
installations [..]}` finds the conductor temperatures that agree with the
currents (fs-acnet-thermal's `solve_electrothermal`;
`src/acnet_command/thermal.rs`; FE B-W1-THERM-01B). The verb holds no iteration.

- An installation is `{id, air_k, gravity_m_s2, exposure, emissivity, raceway?,
  uncertainty, cables}`. `exposure` is `{kind: enclosed, surroundings_k}` or
  `{kind: rooftop, sky_k, roof_k, sky_view, irradiance_w_m2, absorptivity,
  wind? {speed_m_s, height_m, surface_height_m, height_factor, least_m_s?}}`;
  `raceway` is `{inner_diameter_m, wall [layers], cable_to_air, air_to_wall,
  shared_diameter_m}` with `{a_k_m_per_w, b_per_m, c_per_m_k, reference_k}` for
  each gap. A cable is `{id, element, conductor, length_m,
  conductor_diameter_m, conductor_conductivity_w_m_k, layers [{name,
  thickness_m, conductivity_w_m_k}], resistance_ohm_per_m [[K, ohm/m]],
  added_w_per_m}`; a conductivity is a number or `[[K, value]]` points.
- An installation with `insulation` holds cables in a layer of it, solved as one
  cross-section (`src/acnet_command/thermal/insulation.rs`; FE B-W1-THERM-01C):
  `{id, insulation {depth_m, conductivity_w_m_k, margin_m, lower, upper},
  flat_cables?, parts?, conductors, mesh {chords, refinements, max_vertices},
  uncertainty {conductivity_rel, film_rel, resistance_rel}}`. `lower` and `upper`
  are `{ambient_k, coefficient_w_m2_k}`; the request states the films. A flat
  cable is `{id, centre_m, turned_rad, width_m, height_m, jacket_m,
  conductor_diameter_m, insulation_m, bare_diameter_m, separator_m, clearance_m,
  conductivity_w_m_k {conductor, insulation, separator, jacket, filler}}` and
  names its conductors `<id>:conductor-1` and `-2`. A part is `{name,
  conductivity_w_m_k}` with `round {centre_m, diameter_m}` or `flat {centre_m,
  width_m, height_m, turned_rad}`. A conductor is `{part, element, conductor,
  length_m, resistance_ohm_per_m, added_w_per_m}`. A request with no other
  installations may leave `air_properties` out.
- A named conductor's resistance is the sum over its cables, so its element, an
  `impedance` or a conductor of a `series`, states none.
- Every other field, faults included, is of the network at the estimate. The
  receipt adds `thermal {estimate, upper, bases, iteration_gain, controls,
  no_claim}`; a state is `{conductors [{installation, cable, element, conductor,
  temperature_k, current_a, resistance_ohm}], installations [{id,
  outer_surface_k, heat_w_per_m, heat_balance_w_per_m, interior_air_k,
  inner_wall_k}], iterations, remaining_change_k}`. `iteration_gain` describes
  the iteration and nothing physical. An installation in insulation is `{id,
  sections [{parts [{name, hottest_k, mean_k, mesh_change_k, heat_w_per_m}],
  lower_w_per_m, upper_w_per_m, heat_balance_w_per_m, mesh_vertices}]}`: one
  section in the estimate, and one for each end of the uncertain inputs in the
  upper state, where a conductor has the highest of their temperatures and the
  size of its `mesh_change_k` added.
- An `uncertainty` row that the installation needs and leaves out is
  `acnet.missing_input` with `missing_input {installation, input}`. An iteration
  that does not settle is `acnet.numerical_nonconvergence`, never a statement
  about the cables. A temperature outside a stated table is
  `acnet.thermal_table_range`, a value out of range or a resistance stated twice
  `acnet.bad_thermal_request`; the film's and the layers' own refusals are
  `acnet.thermal_film_refused` and `acnet.thermal_conduction_refused`, and a
  cross-section that cannot be meshed is `acnet.thermal_mesh_refused`.
- `thermal.stability {temperature_tolerance_k, newton_max_iterations,
  least_current_step, largest_jump_k, transient_tolerance_k, end_time_s,
  max_time_steps, conductors [{installation, cable, limit_k,
  heat_capacity_j_per_m_k, start_k?}]}` asks what the conductors do at the full
  current (`fs_acnet_thermal::stability::classify`;
  `src/acnet_command/thermal/stability.rs`; FE B-W1-THERM-01S). It names every
  conductor of the block once, by its cable or part, and states `start_k` for all
  or none. The answer is `thermal.stability {outcome, ..}`:
  - `equilibrium_within_limit` and `equilibrium_above_limit` come in the receipt
    with `conductors [{installation, cable, temperature_k, heat_w_per_m,
    limit_k}]`, `largest_real_part_per_s`, `negative_definite` and `stable`, the
    second also with the conductors `above` their limits.
  - `unstable_equilibrium`, `card_domain_exhausted` and `runaway_demonstrated`
    leave no steady state to report the network at: the refusal
    `acnet.thermal_no_operating_point` carries them, with the `trajectory
    [[s, [K ..]]]` and, for a runaway, the conductor that `crossed`,
    `rising_since_s` and `least_rate_k_per_s`.
  - An iteration that does not settle is still `acnet.numerical_nonconvergence`,
    and so is one that settles at another equilibrium; the refusal then carries
    the answer. A transient that is still moving at `end_time_s` is
    `acnet.thermal_undecided`.
- Beside `regulation`, `shaft_loads`, `voltage_hold`, `load_share`, `continuation`,
  `steady_states`, `stall`, `islands`, `harmonics` or a `subtransient_source` it
  is `acnet.unsupported`. Without the block the receipt is unchanged byte for
  byte.

`stall {motors [{element, stall_below_v, reaccelerate_at_v,
locked_rotor_ohm}], enumeration_cap}` asks for the self-consistent stall
states (fs-acnet's `solve_stall_states`; `src/acnet_command/stall.rs`) with
the request's `nonlinear` controls. The network then has no single steady
state, so the receipt has none at its top level. `stall` holds:

- `path {kind: bracket}` or `{kind: joint_enumeration, because {reason, ...}}`,
  `enumeration_cap`, `enumeration_closed`, `solves`, and `least_stalled` and
  `most_stalled` as indices into `states`;
- `states [{stalled, motors [{element, stalled, voltage_v, in_band}], ...}]`,
  each with the solve fields and `nonlinear` object of a nonlinear receipt;
- `unsolved [{stalled, code, message}]`, `stall_cascade_indicated` and
  `stall_cascade_not_computed`.

Beside `continuation` (FE B-W1-STUDY-05) each state is followed up from no load
with that block's controls. Its `nonlinear` object then has stage `continuation`
and `branch_id` `upper_voltage_continuation`, and `stall.continuation` echoes the
controls. A state whose loads meet a fold first is in `unsolved` with
`acnet.fold_before_demand`; with a fold in every state, `states` is empty and the
exit code is 0. A request without `continuation` keeps its receipt byte for byte.

It is refused without `nonlinear` (`acnet.input`), beside `fault_preparation`,
`islands` or `unbalance` (`acnet.unsupported`), and for a malformed model
(`acnet.bad_stall_model`).

## `acnet` verb: step regulators (FE B-W1-ACNET-10)

`step_regulator {source, load, common, ratio_per_step, tap, z_ohm}` is
fs-acnet's `StepRegulator` (`src/acnet_command/regulator.rs`), linear at its
stated tap; a value out of range is `acnet.bad_step_regulator`.

`regulation {regulators [{element, tap_min, tap_max, setpoint_v, bandwidth_v,
line_drop_ohm}], max_tap_changes}` settles taps with fs-acnet's
`settle_regulators`, from the stated ones and with the request's `nonlinear`
controls if it has them. The verb then goes on with the network at the settled
taps, so every other block is of that network. The receipt is byte for byte the
one of a request that states those taps, plus one object, `regulation`:

- `regulators [{element, tap_start, tap, ratio, at_limit (null | tap_min |
  tap_max), relay_v, regulated_v, in_band}]`, `tap_changes`,
  `max_tap_changes` and `no_claim`.

Taps that do not settle are `acnet.regulator_non_convergence`, whose diagnostic
carries `regulator_non_convergence {cause: hunting, taps [{element, low,
high}]}` or `{cause: tap_change_limit, max_tap_changes}`. A malformed control is
`acnet.bad_regulator_control` or `acnet.bad_tap_change_limit`. Beside `stall`,
`continuation` or a `subtransient_source` it is `acnet.unsupported`: those have
no one network whose taps could settle before the study.

## `acnet` verb: islands left by switching (FE B-W1-ACNET-05)

`islands {before_switching? [{id, closed}]}` adds fs-acnet's `island_report`
of the solved network (`src/acnet_command/islands.rs`). A request without
the block keeps its receipt byte for byte, and with it the receipt gains one
object, `islands`, before `no_claim`:

- `de_energized [{nodes, gauges, open_switches, coupling_scope {included,
  excluded}, stored_energy}]`, where `stored_energy.status` is
  `no_capacitance`, `present {elements, prefault_energy_j}` or
  `not_computed {missing_input, elements}`.
- `ungrounded_subnetworks [{gauge, nodes, likely_cause {cause: open_switch |
  no_bond, elements}, earth_referenced {status: not_computed, missing_input:
  earth_reference}}]`.

`before_switching` names each switch that was in the other position before.
The verb solves that network the same way (linear, or with the request's
`nonlinear` controls), and the stored energy is of that state. A capacitor
with no voltage across it there is `not_computed` with `prefault_state`: a
steady state says nothing of a charge that an earlier one left. The energy is
the largest at one instant of that state, not a bound on what stayed behind. No
voltage or energy is read from the request.

Refusals:
- `acnet.input` (exit 3): an empty `before_switching`, an id that names no
  switch, a position that is not a boolean or is already the request's
  (naming a switch twice is this too), or an unknown field.
- `acnet.unsupported` (exit 4): the block beside `continuation` or
  `fault_preparation`, or `before_switching` beside a `subtransient_source`.
- A refusal of the earlier network's solve keeps fs-acnet's code and names
  `islands.before_switching`.

Tests: `tests/acnet_islands_cli.rs` (the object byte for byte, the receipt
otherwise unchanged, the built binary's bytes, both solve kinds, an opened
bond, and every refusal). No claim: as in fs-acnet's contract, a zero is of
the declared network, and nothing says when stored energy leaves.

## `pv-array` verb (FE B-W2-PV.1)

`frankensim pv-array <request.json>` fits the request's module card through
`fs_phs::pv` and reports each group's string and parallel-group voltages and
currents at the stated conditions (`frankensim.pv-array.v1`). Every quantity
is `{value, per_kelvin, per_w_m2}`. `over_listed_conditions` spans the listed
conditions only; it is no bound over the card's box. `cold` gives a string's
open-circuit voltage from the circuit, the card's straight line beside it, and
the half width of the card's coefficient band, or `uncertainty_state:
unknown` when the card states no spread.

The request states every card value, its source and its licence. Unknown
fields, repeated ids and missing values are input errors (exit 3). A condition
outside the card's box is `card_out_of_validity` (exit 4) with the card,
property, value, range and `unresolved(unsupported_model)`. An impossible
card is `pv.card_invalid`, and one no circuit gives is
`pv.card_not_representable`. The verb judges no limit: the caller compares
the values with its inverter and its rules.

## Read-Only Mesh & Tabular Artifact Exporters (bead `frankensim-vm286`)

Exposes finished `fs-io` mesh (`export_glb`, `export_3mf`, `export_vtk`) and
tabular (`export_tabular_csv`, `export_arrow_ipc_stream`) exporters through
read-only CLI verbs with zero change to `import` or `solve` ledger transactions
and no new exit codes:

- `frankensim [--json] mesh export <promoted-mesh-hash> <ledger.db> --format glb|3mf|vtk --out <path>`:
  opens `<ledger.db>` via `open_export_ledger` (refusing missing ledgers with
  `exit::INPUT` before touching SQLite), verifies artifact kind
  `geometry-mesh-ply` (`exit::REFUSED` on unknown hash or wrong kind), decodes
  `Soup` via `fs_io::ply::read_ply`, exports via `fs_io::{export_glb, export_3mf,
  export_vtk}`, and writes `<path>` via `write_retained` (idempotent on identical
  bytes, `exit::REFUSED` `cli-export-output-conflict` on differing existing file).
  GLB receipts record `precision="f32-preview"` and note that lossless canonical
  f64 PLY remains in the ledger.
- `frankensim [--json] table export <solution-hash> <ledger.db> --format csv|arrow --out <path>`:
  opens `<ledger.db>` read-only, verifies artifact kind
  `solve-conduction-solution` (`frankensim.cli.solve-conduction-solution.v1`),
  builds a `TabularDataset` (`node_index`, `temperature`), exports via
  `fs_io::tabular_export::{export_tabular_csv, export_arrow_ipc_stream}`, and
  writes `<path>` via `write_retained`. CSV formats `Float64` at fixed
  `{:.10e}` precision (~1e-10 rel) and its v2 receipt binds the exported bytes.
  `--format arrow` writes the private FrankenSim `ARROW1` layout with bit-exact
  little-endian IEEE-754 `f64` values. Apache Arrow IPC and Feather
  interoperability are staged.

## Ledger Lineage, Replay Audit, and Package Standards Coverage (bead `frankensim-dhqf7`)

Exposes finished `fs-ledger` lineage/replay-audit queries and `fs-package`
standards coverage through the real `frankensim` binary using the existing
process exit-code table (no new exit codes):

- `frankensim [--json] lineage <artifact-hash> <ledger.db> [--depth <N>]`
  walks the causal DAG backward via `Ledger::explain` (default `--depth 64`,
  bounded `1..=512`). Opens `<ledger.db>` through `open_export_ledger` and
  refuses a missing file with `exit::INPUT` before touching SQLite (never
  creates a database file). Unknown artifacts and corrupt lineage refuse with
  `exit::REFUSED`; invalid hex hashes or depth bounds refuse with `exit::USAGE`.
- `frankensim [--json] replay-audit <a.db> <b.db> [--branch-a <b1>] [--branch-b <b2>]`
  audits two existing ledgers via `Ledger::replay_verdict` (defaulting both
  branches to `MAIN_BRANCH` / `"main"`, accepting numeric branch ids or names).
  Refuses either missing ledger with `exit::INPUT` before opening SQLite (never
  creates a file). When `<a.db>` and `<b.db>` resolve to the same file on two
  distinct branches, also attaches `Ledger::branch_diff`. Exits `exit::SUCCESS`
  when `is_replay_clean()` (reporting any `fast_divergences`) and `exit::REFUSED`
  with the full structured `ReplayVerdict` on deterministic or structural mismatch.
- `frankensim [--json] package <run-id> [<ledger.db>] [--coverage <standard>]`
  accepts `asme-vv-10`, `asme-vv-20`, `asme-vv-40`, and `faa-easa-cba`
  (matching `Standard::label()`). Without `--coverage`, output is unchanged.
  With `--coverage`, evaluates `verified_package_coverage` (or honest deny-all
  `package_coverage` when `verify()` declines), validates `decision_hash`, and
  emits per-concept rows (`covered`, `mapped-but-absent`, `no-claim`) without
  minting coverage from static crosswalk tables. Calling `--coverage` on a
  `study-*` pointer refuses explicitly by name (`cli-package-study-coverage-unsupported`,
  `exit::REFUSED`).

## Assembly CLI verbs & FrankenScript `assembly.run` (bead `frankensim-rc-1109-root-3gc12.11.7`, Stage 3)

Stage 3 completes bead `frankensim-rc-1109-root-3gc12.11.7` by exposing the
six-stage durable assembly pipeline (`admit -> lower -> plan -> run -> probe ->
report`) through the real `frankensim` binary and FrankenScript with no new
process exit codes (all outcomes and structured refusals use the existing
`exit::{SUCCESS=0, USAGE=2, INPUT=3, REFUSED=4, UNAVAILABLE=5, BUDGET=6,
CANCELLED=130}` table):

- `frankensim [--json] run <assembly.fsim|assembly.json> <ledger.db> [--materials <pack>]... [--interfaces <pack>]... [--analysis transient|stationary|modal|harmonic]`
  dispatches when the file's canonical root form is `(assembly …)` (leaving
  cooling `run <project>` and `run <program.fs>` on their existing paths
  unchanged). Passing `--analysis` to a cooling `(project …)` file or a
  FrankenScript `*.fs` program refuses with `exit::USAGE`.
- An assembly file's interfaces and sources reach fs-system's owner keys
  (its CONTRACT's owner bullets) by these spellings, each refused by name
  otherwise:
  - `(interface "<n>" :kind temperature-source :a "<body>" :b "<cell>")`
    reads the cell `:b` for the one bushing joining `:a`; it takes no other
    keyword.
  - `:memory (displacement-<k>-<axis> <value> ...)` on a `mechanical-contact`
    declares the state key `displacement_<k>_<axis>`, `<k>` a branch's number
    or `eq` (the equilibrium spring) and `<axis>` one of `x`, `y`, `z` (m) or
    `rx`, `ry`, `rz` (rad), each key once.
  - `:normal-force <force>`, `:heat-partition-a <fraction>`,
    `:heat-partition-effusivity 1`, `:initial-slip <velocity>`, and
    `:query-at (<axis> <value> ...)` on a `mechanical-contact` populate
    `normal_force`, `heat_partition_a`, `heat_partition_effusivity` (fs-system's
    opt-in effusivity heat partition between two thermal bodies),
    `initial_slip`, and extra card validity coordinates (each refused by name
    on other interface kinds or on duplicate `:query-at` keys).
  - `:kind hertz-contact` lowers to fs-system's card-less `HertzContact`
    (Sphere or Box primitives; both parts' `young_modulus` and
    `poisson_ratio`; a card is refused). `:maximum-force <force>` and
    `:maximum-penetration <length>` (the contact's ceilings), `:gap <length>`,
    `:initial-closure <length>`, and `:restitution <number>` with
    `:approach-speed <velocity>` (Hunt-Crossley loss) populate the same-named
    state keys; each is refused by name on other kinds, except `:gap`, which
    stays the shear film's own. The kernel's common-flow junction hands each
    member port minus its body's velocity, so along the parts' common axis the
    closure grows at `v_b - v_a`: the axis runs from end `b` to end `a`, and a
    ball as `:a` above its anvil as `:b` strikes it moving at negative velocity.
  - `(table (<time> <value>) (<time> <value>) ...)` in a source's `:history`
    parses to `TimeHistory::PiecewiseLinear` (at least two `(time value)` knots
    with SI time and uniform value dimensions, refused by name otherwise).
  - `(source "<n>" :interface "<interface>" :port "<port>" :history ...)`
    holds a port of an interface declared earlier in the file, such as a
    relaxation bushing's `drive_x`. A source names one of `:part` and
    `:interface`.
  - `:max-work-units <n>` on a part caps its owner's work in a step
    (default 1000000), such as a relaxation network's dense preparation.
- `frankensim [--json] run --resume <run-id> <ledger.db>` resumes an
  interrupted assembly run from its last sealed stage checkpoint through
  `resume_assembly`.
- `frankensim [--json] explain <run-id> [<ledger.db>]` projects retained
  `LoweringReceipt`, `ExecutionPlan` (`plan_hash`), `CausalizationAudit`,
  `WindowLedger`, `probe_series`, and (when `(requirement ...)` clauses are
  declared) eight-term `qoi_budget` verdicts and extra-run accounting from
  `explain_assembly_run` without replaying physics. Omitting `<ledger.db>`
  refuses with `exit::INPUT` (`cli-export-ledger-required`), matching `report`,
  `package`, and `compare`.
- `explain` also takes the run of a command that keeps one result: a scene
  (`system-…`), a cooling board (`cht-…`), a kitchen (`kitchen-…`) or another
  physics command (`verb-…`). It prints the command line where the run kept it,
  every verdict the result records, its figures, its authority and what it does
  not claim, all read from the ledger. A result that records no verdict says
  `verdict=none`. `--explain-level` prints the same run as a decision card. A
  study is sent to `report`.
- Several commands may read one input file in one ledger. The file keeps the
  label of the command that stored it first; its content hash and the ledger
  edge bind it to each run. A result must carry its own label.
- FrankenScript adds `"assembly.run"` to `EXECUTABLE_VERBS`:
  `(assembly.run "<path>" [:materials (…)] [:interfaces (…)] [:analysis "transient"|"stationary"|"modal"|"harmonic"] [:hash "<64-hex canonical assembly source_hash>"])`.
  Binding verifies path readability, canonical `:hash` pin
  (`frankenscript-assembly-hash`), `(seed …)` equality, and `(budget …)`
  coverage before execution, then executes through `run_assembly_path` so a
  program and direct `frankensim run` yield the identical `run` id and
  `plan_hash`.

No-claim boundary: `.11.8` Stage 1 adds eight-term QoI uncertainty budgets and
tri-state verdicts (`pass`/`fail`/`indeterminate`) for declared assembly
requirements; unmeasured terms stay explicit `NO-DATA` (never zero) and runs
retain Estimate-only authority without external validation. Stage 2a adds
declared `(envelope geometry|boundary-conditions|measurement|model-form ...)`
clauses (box axes only for geometry, refusing other primitive shapes by name,
and populating `DraftPartDecl.uncertainty`; at most 4 inputs / 16 corners per
swept category, disclosing that per-category sweeps omit `O(eps^2)`
cross-category terms; positive `:half-width` + non-empty `:source` on
`model-form`), and fixes third-body (`ShearFilm` / TIM) material-card auditing and
corner remapping (`frankensim-0h46c`) plus `Surface2D` claim perturbation. Stage 2b-1 adds `dim() == 0` stationary solves reporting the port solver's own residual norm (`StepDiagnostic.residual_l2`), lowers `(Solid, [Thermal], (one-d-field 1))` to `Conductance` along box `x` (`G = k*(ly*lz)/lx`) with `Observed::HeatRate` (refusing `cells != 1`, non-box geometry, and non-stationary analyses by name), adds part-level `:query-at` sharing the `:fluid-at` pair parser (refusing `:query-at` with `:query-temp`), evaluates stationary `heat_rate` (`W`) probes, and tracks `examples/assemblies/srm1453_slab.fsim` + `examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk` (verified to `<= 1e-12` relative). Stage 2b-2 enables stationary eight-term QoI budgets (`W` probe dims, stationary port-residual + `8*eps*|Q|` roundoff, exact 1-D steady-conductance negligible discretization, tightened solver, and parameter/geometry/BC corner sweeps), adds strictly domain-gated `(envelope model-form :probe "..." :covered-by-source "<citation>")` (proving stationary analysis, `(one-d-field 1)` conductance on `eps-nist-srm1453-2013`, single-board thickness `lx` in `[12.86, 13.88] mm` per SP 260-175 Table 2, face `dT = 20 K` matching `mean-temperature`, `mean-temperature`/`bulk-density` in bounds, and all three certificate flags = `1`, refusing any miss by name), and checks the support of the full tolerance envelope. On the isolated stationary conductance the joint width charges conductivity first, then geometry scaled by the conductivity factor, then the boundary response scaled by both preceding factors. The independent face temperatures in `srm1453_slab.fsim` span 19.9 to 20.1 K difference. The model-form term bounds the conductivity in the slivers outside 20 K from the certified averages of the spans on either side (`off_average_conductivity`), under one stated assumption: the board never conducts less as it gets warmer. That is 0.0018 W, and the physical verdict is pass. Without a card uncertainty, or with a face more than one span beyond the measured averages, the term stays missing. With fixed faces and only ambient temperature varying, the 3.35, 2.95 and 3.20 W controls respectively pass, fail and straddle the interval. Stage 3 adds optional `:analysis` scoping on `(requirement ...)`, derives built-in `stationary.state.*` and `harmonic.transfer_magnitude` units from component `state_dimensions()` / `PortSpec::input_dimensions()` (refusing requirements on untyped `"SI"` probes by name), extends eight-term QoI budgets to `modal`, `harmonic`, `dim > 0` `stationary`, and owner-group `roundoff` (`mass * specific_heat_capacity`, `inertia_{x,y,z}`), and populates verdict tables on every gallery run (`shear_film_pair`, `fo_modal`, `fo_harmonic`, `fo_stationary`). The CLI lineage/replay-audit verbs landed separately (`frankensim-dhqf7`,
ed1876af96; see the section above).

Stage 4 (`frankensim-rc-1109-root-3gc12.11.8`) extends geometry tolerance
corners to `cylinder` (`radius`, `height`) via `fs_fsim::GEOM_AXES`, extends
boundary-condition corners to `environment.ambient-pressure` and
`environment.ambient-temp`, permits `model-form` and `measurement` envelopes
on built-in analysis probes (`modal.*`, `harmonic.transfer_magnitude`,
`stationary.state.*`), adds `"rad"` unit support and `torsional_stiffness`
roundoff conversion for rotational spring probes, and adds verified Wilkinson
eigenpair roundoff bounds (`modal_wilkinson_roundoff`, returning `NO-DATA` on
repeated/defective eigenvalues or `dim > 64`). Every gallery assembly under
`examples/assemblies/` carries a declared-limit requirement and eight-term
verdict table asserted in `scripts/e2e/assemblies.sh`, and `assembly_run`
proves a gas-piston modal frequency requirement with all eight terms populated
(determinate `pass`/`fail`) plus `NO-DATA` when card uncertainty is unstated.
The `parameters` term is also `NO-DATA` when the assembly states a condition
(`:query-at`, `:fluid-at`) that no source on the card it queries mentions; the
reason names each such condition and the property read under it. `T` and `P`,
which every lookup carries, and keys a model reads as its own inputs are not
counted. An interface run with `:accept-substitute` leaves the term `NO-DATA`
too, naming the measured pair, the pair it joins and the author's reason; the
report lists the same line whether or not the assembly has a requirement.

When an assembly's reference state is outside a material claim or lacks
required axes, `cli-assembly-lower` names the failed property and gives the
conditions of up to three sources. The suggested `:query-at` is an example
to check against the specimen. It is never applied automatically. For a
lumped thermal solid with one heat-capacity source and no separate caloric
model, the example must also fit a density source. Disjoint ranges have no
suggestion. An ambiguous source card keeps the original refusal.

Assembly driver 5 and study revision `assembly-decision-v11` follow the
conductivity and heat capacity of supported thermal parts over their cards'
temperature ranges. These studies cannot reuse older results or checkpoints.
A one-cell slab checks all declared conditions against its conductivity
claim before solving. Its steady rate is the integral of local conductivity
between the faces multiplied by area over thickness. An effective conductivity
filed by mean temperature instead uses the live face mean. A constant offset
in conductivity applies to the whole temperature span including the part
added by the face tolerances. The joint budget takes the larger of that
interaction and the relative one. For variable heat capacity the least
capacity over the supported range bounds the roundoff in temperature.

## Durable assembly pipeline (`admit -> lower -> plan -> run -> probe -> report`, bead `frankensim-rc-1109-root-3gc12.11.7`, Stage 2)

Driver 4 builds the report from the selected component models and the
material and interface lookups in the lowering receipt. If the lower stage
was reused or resumed, the driver first reconstructs the lowered system and
checks the receipt identity. A declaration's first candidate cannot substitute
for the model used by the solve. Transient thermocouples and field readings
use the accepted probe clocks, including partial steps and decimation.
Timing events and microphone blocks keep their own representations.

Transient gas-cavity field probes additionally expose `pressure` [Pa], `volume`
[m^3], and `internal-energy` [J] from the shared lowering observer, alongside
temperature [K]. Pressure is absolute and energy is `mass * specific_internal_energy`
in the original material caloric datum; no fixed-heat-capacity approximation
or sign constraint is imposed. A scalar rotational body exposes `angular-velocity`
[rad/s] along its joint axis, separate from a 3-D body's named vector components.
All quantities require their exact SI dimensions and a matching lowered owner.
Their accepted samples survive the retained run trace and cancellation/resume,
so the probe stage needs no thermodynamic reconstruction. Integration tests
check the gas law, volume-displacement relation, independent external-work
balance, and the torsional oscillator's angular-speed recurrence.

Transient `reaction` probes name a Hertz contact or rope with `:interface`.
The optional `reactions_n` trace stores the scalar `reaction_n` output by
probe name, independently of same-named parts. The initial sample is zero.
Subsequent samples use the most recent accepted step. The probe stage
applies the declared sample rate and reports N. A missing or misaligned
series refuses. A sampled maximum gives no bound on the continuous peak.

Assembly driver version 2 advances transient runs to their declared horizon
using the accepted kernel clock. The last requested step is capped to the
remaining duration; owner or scheduled-event shortenings cannot prematurely
complete a run. The 200,000 accepted-step limit is a named refusal, including
an early refusal when the fixed-step plan already exceeds it, never a
successful truncated trajectory. Nonadvancing or nonfinite clocks refuse.
The assembly wire format admits fixed and adaptive stepping. Adaptive plans
use the kernel's transactional coarse-step/two-half-step comparison and keep
the refined state and its two audited ledger steps. Version 2 gives these
runs a new identity and refuses old driver checkpoints rather than accepting
their potentially truncated results.

`crates/fs-cli/src/assembly_run.rs` (with `assembly_run/codec.rs` and
`assembly_run/report.rs`) implements the six-stage generic assembly pipeline
(`AssemblyStage::{Admit, Lower, Plan, Run, Probe, Report}`) on top of the shared
`stage_driver` runner (`DurableStageSession`, `discover_and_attest_resume`),
with a distinct checkpoint envelope type id (`b"fscliasm"`), distinct run
identity domain (`org.frankensim.fs-cli.assembly-run-identity.v1`), and
`explain_assembly_run` read-only ledger projection:

- `admit` parses canonical s-expression `(assembly ...)` or isomorphic `fs-ir`
  JSON, enforces the Five Explicits (`units`, `seed`, `versions`, `budget`,
  `capability`), resolves admitted `CardPackSet` packs into `fs_system::CardStore`,
  and validates structurally through `fs_scenario::assembly::draft::DraftAssembly::admit`.
- `lower` runs `LoweringRegistry::with_kernel_defaults().lower(...)`, verifies
  `LoweringReceipt::verify_completeness()`, and retains the canonical lowering
  receipt artifact and `lowering.*` ledger metrics.
- `plan` seals and retains the static `ExecutionPlan` (`plan_hash`),
  `CausalizationAudit`, and `plan.*` ledger metrics.
- `run` executes the unchanged lowered `System` through `System::step`
  (`Transient`, retaining `fs_system::ledger::LedgerExport` + energy metrics +
  real entity trace) or `System::run_analysis` (`Modal`, `Harmonic`,
  `Stationary`). Under S2-B, default lowered lumped assemblies satisfy
  `StageResidual`, so `Stationary` converges through `System::solve_stationary`
  and retains the residual norm and equilibrium state coordinates in the trace,
  probe series, report QoIs, and format-9 evidence package; components without
  `StageResidual` continue to refuse durably with `cli-assembly-analysis-capability`.
- `probe` evaluates declared probes (`Thermocouple`, `Timing`, `FieldQuantity`)
  and analysis outputs strictly from retained kernel outputs; any probe whose
  observable was not lowered refuses explicitly (`cli-assembly-probe-unsupported`)
  without fabricating values.
  A transient `Thermocouple` or `FieldQuantity` series is read at its declared
  `:sample-rate` on the time plan's step `dt`: `1/dt` keeps every accepted
  step (source knots and the capped final step included); `1/(m dt)` for a
  whole `m` keeps the samples at `t0 + k m dt`, the horizon's only when it
  falls on them, so a `final` statistic reads the last of them; a faster rate,
  a period between whole steps, or a sample time the run did not step on
  refuses (`cli-assembly-probe-rate`). `Timing` crossings use every step.
  A body whose `Motion` node's port `p` is rotational (a gear, a revolute
  child) records its turn, not a position: `angle` (dims 0) reads it in rad,
  and `position` and `velocity` refuse on it, naming `angle`, as fs-runtime's
  probes do.
- `report` projects the retained receipts into `EngineeringReport` (HTML + JSON)
  and a format-9 `EvidencePackage` verified by `fs_checker::check`.
- `explain_assembly_run` projects the retained lowering receipt, execution plan,
  causalization audit, and window energy ledger without replaying physics.

No-claim boundary: Stage 2 + S2-B expose library entry points (`run_assembly`,
`resume_assembly`, `explain_assembly_run`) with Estimate-only probe authority
and `StageResidual`-backed stationary equilibria on default lumped assemblies;
CLI verb dispatch (`frankensim run <assembly.fsim>`, `frankensim explain`),
FrankenScript `assembly.run` (Stage 3), and generalized 8-term QoI budgets
(`.11.8`) remain subsequent packages.

## Reusable durable stage driver (bead `frankensim-rc-1109-root-3gc12.11.7`, Stage 1)

`crates/fs-cli/src/stage_driver.rs` factors the durable multi-stage orchestration
loop out of `crates/fs-cli/src/solve.rs` into crate-internal traits
(`StageDescriptor`, `StagePipeline`, `ResumeAttestor`) and a shared runner
(`DurableStageSession`, `discover_and_attest_resume`). The shared loop owns
content-derived run identity framing, capability-token derivation and `fs-session`
`Governor` metering (including 50% / 90% wall-budget warnings, honest
`BudgetExceeded` terminal stops, and `resume-restore` consumption continuity),
cancellation gates and pre-publication checkpoints, gap / declaration-gap /
capability checks with durable error-op refusal recording, atomic per-stage
ledger persistence with sealed `LegacySnapshotV1Adapter` checkpoints and exact
artifact-edge seals, terminal receipt persistence, and controlled visible-op
resume discovery with ambiguity and incompatible-driver refusals.

No public `fs-cli` symbol, signature, wire schema, or thermal driver version
(`SOLVE_DRIVER_VERSION = 137`) changes. Thermal `solve` / `resume_solve`
implements `StagePipeline` and `ResumeAttestor`, reproducing the heatsink
example's `run` id, `report_content_hash`, exported report HTML/JSON bytes, and
evidence package Merkle root bit for bit (`tests/stage_driver.rs`). A synthetic
three-stage non-thermal implementor (`stage_driver::tests`) proves fresh execution,
kill/resume at every stage boundary, budget stops, durable refusals, and
competing-checkpoint refusal independently of cooling physics.

Two histories of one run compete when a resumed run could go on from either. Finished histories with the
same stage receipts do not: a command given twice stores its run twice, and `explain` and `export` read
the first. The receipts of the import and of the report may differ, because they name operations of the
ledger. Finished histories whose other receipts differ are still refused.

Commands that record in one ledger at the same moment take turns. Each reserves the writer for its short group
of writes and waits up to 40 seconds for it; no command holds it while it computes. Two equal commands give
one result: most find the record of the one that was first, a cooling run may be stored twice and is read once.
A command whose wait runs out ends with `LedgerBusy` and the advice to give it again or to name a
ledger file for each. That several processes may write one file rests on the database engine, which does not
certify it (`fs-ledger/CONTRACT.md`).

No-claim boundary: Stage 1 factors the durable stage driver only; assembly
lowering/execution stages (`admit -> lower -> plan -> run -> probe -> report`)
and CLI/FrankenScript assembly verbs remain subsequent stages of `.11.7`.

## Live scalar dissipation on system graphs

The scalar `damper`, `rotary_damper` and non-material `resistor` may declare
`dissipation_law`, containing `quadratic_flow_scale`, `shift`, or both.
The coefficient remains the element's reference resistance. For relative
flow u and the LIVE temperature T received at its heat port, the effort is
R_ref * a_T(T) * (1 + abs(u)/flow_scale) * u. An omitted flow scale gives
a flow factor of one; an omitted shift gives a temperature factor of one.
The positive flow scale has the relative flow's SI unit: m/s, rad/s or A.

The shift uses the same authored Arrhenius/WLF declaration as network
elements: `shift = {"arrhenius": {activation_energy_j_mol, reference_k,
valid_k}}` or `{"wlf": {c1, c2_k, reference_k, valid_k}}`.
The original fs-material TemperatureShift owner evaluates every trial;
temperatures outside its admitted band refuse instead of extrapolating.
Its exact logarithmic derivative and the flow derivative enter the shared
Damper JVP/VJP, so a connected body's temperature participates in the
same implicit solve. This does not use a lagged temperature signal.

Every absorbed watt is emitted through `heat`. The law introduces no
storage or adaptive state coordinate. Reports retain their existing
effort and `heat_w` probes and identify the authored-law scope.
The complete flow and temperature declarations bind checkpoint identity.
Scenes without a law retain their original constant-coefficient path.

`examples/system/thermally_softening_drag.json` connects a nonlinear damper,
moving mass and finite heat capacity. `tests/system_command/dissipation.rs`
checks all three scalar domains, both shift models, reversal and zero flow,
an independent coupled midpoint energy balance, native checkpoint replay,
binary/native report agreement and admission/runtime refusals.
These are authored calibrations, not material-card provenance or validation
of a particular fluid, resistor or drag geometry.

## Radiative exchange on system graphs

A `gray_radiation` element declares `area_m2`, `emissivity_a` and
`emissivity_b`, with heat ports `a` and `b`. Lowering constructs
`fs_system::elements::ConductanceMatrix::gray_radiation` and uses the
ordinary tangent-enabled graph path; the CLI adds no heat integration.
The area must be positive and both fixed emissivities must lie in `(0, 1]`.
Unknown fields, including an unsupported view factor, are refused by name.

The report and probe `heat_rate_w` are positive from `a` to `b`.
Before the first accepted step there is no reported rate. The stateless
interface adds no adaptive error coordinate; its connected thermal bodies
retain their existing state-error accounts. Native identity and the scene
binding preserve the authored parameters through checkpoint/resume.

`examples/system/radiative_exchange.json` connects two finite heat capacities
through this element and runs with
`frankensim --json system examples/system/radiative_exchange.json`.
`tests/system_command/radiation.rs` exercises both directions and equilibrium,
an independent midpoint energy-balance reference, binary/native report
agreement, checkpoint replay and parameter refusals.
The model is limited to equal-area diffuse-gray surfaces with full mutual
view, authored fixed emissivities and no participating medium or separate
surface storage; it does not solve enclosure view factors.


## Ordinary solid heat-capacity tables in cooling-cht

An authored solid may select `volumetric_heat_capacity_table_j_m3_k` instead
of a constant volumetric capacity. The bounded positive temperature/capacity
pairs lower to the original `fs-material` caloric integration kernel through
`SolidMaterial::with_heat_capacity_table`; JSON parsing introduces no separate
storage approximation. Both native frozen-flow and unsteady energy marches
integrate each cell's capacity at its fixed reference volume. Compact component
aliases retain only their original junction storage.

The schema rejects simultaneous constant/table declarations and any attempted
override of a source-backed material. Initial and final thermal states must
remain within the table support. Thermal storage stays backward Euler and does
not infer density, phase change, experimental authority or a higher time order
from BDF2 momentum. Executable CLI regressions heat a sealed solid/package/fluid
assembly through a capacity breakpoint, verify its independently integrated
energy, and reject malformed, competing and out-of-domain laws. Frozen-flow
and unsteady transient records report the same energy-balance fields
(`stored_energy_change_j`, `source_energy_j`, `boundary_outflow_j`,
`closure_j`), so one check reads either march.

## Bodies with round faces — driver 139

The conduction stage lets the mesher recover a flat face whole (fs-mesh
CONTRACT item 27) and names every surface an assignment selects as a patch, so
a chip footprint, a held end or a cooled face keeps its exact area. Pins,
discs, tubes and drilled plates from an STL file, refused before with
`cli-solve-conduction-volumetricize`, now solve. For such a body the receipt's
`recovery` object carries `whole_walls`: the walls joined, the points added,
and in metres the farthest any corner was moved to take rounding out of a flat
face. The field is absent for a body meshed by its own triangles. A cylinder
is solved as the prism its file describes, and the difference from the round
part is not in the error budget. Driver 139 invalidates earlier cached runs.

Two bodies of a declared interface need not match where they touch. Before
meshing, the stage cuts the flat faces of each such pair along both outlines
(fs-mesh CONTRACT item 29). The joint then has exactly the covered area. The
rest of a larger face keeps its own boundary law, and one face can carry
several joints. Bodies that match already are solved as before, bit for bit.

## Transient radiation-off comparison — driver 138

A transient conduction project that declares ambient or enclosure radiation
now retains `model_form_sensitivity.radiation` in its conduction and QoI
receipts, as steady projects already did. The radiation-off side is the same
declared transient with radiation removed, solved as its own coarse/fine
trajectory pair outside the nominal's step cap; a radiation-only body keeps a
unique endpoint because its capacity stores the heat. A base-fidelity nominal
supplies the radiation-on value from its own published final field; a ladder
nominal is re-solved at base fidelity. Steady perturbation re-solves (input
propagation) stay excluded from transient runs. The comparison is a final-time
paired-model difference, not a bound on model-form error, and it does not
enter the uncertainty budget. A refused off-model solve is published as
`no-data` with its reason. Driver 138 invalidates earlier cached runs.

## Native coating heat storage and trajectory adjoints — drivers 135, 137

Schema-v17 constant-capacity transient projects may add uniform, explicitly
sourced areal heat capacity to a named exterior thermal boundary through
`transient.surface_capacities`. Every spatial rung binds those declarations
to its actual boundary partition and calls the existing
`BackwardEuler::with_surface_heat_capacity` owner. The original region/surface
precedence is preserved; the adiabatic remainder receives no undeclared layer.

Both time grids, scheduled prescribed boundaries, temperature-dependent bulk
and contact solves, natural/transported convection, and patch-mean ambient or
enclosure radiation share the resulting capacity matrix. The coating is
thermally thin and perfectly bonded: it adds no separate temperature, contact
resistance, tangential conduction or latent heat. It must not also be counted
as a meshed volume. Prescribed boundary nodes retain their coating storage and
reservoir reactions. Zero capacity leaves the original operator unchanged.

Before stepping, admission includes coating assembly workspace. The existing
transient receipt retains each target's actual face count, area, areal and
integrated capacity, and source, with the same complete storage/net-input
energy gate. Repeated targets, missing/empty retained patches, unsupported
units and storage models refuse. Total-enthalpy coatings remain unsupported.

Driver 137 admits final-temperature and sampled-peak trajectory adjoints with
these constant-capacity coatings through the existing coupled reverse path.
Every endpoint tangent and history transpose retains complete volume-plus-
coating storage. The product's capacity multiplier scales only the original
regional volume capacities while holding the independently declared coating
fixed. The native owner retains the original bulk operator before the first
nonzero layer; it never reconstructs small bulk terms by subtracting a large
coating from the rounded total. Empty and all-zero coatings preserve the
original operator and capacity contraction exactly. No coating-capacity or
thickness derivative is supplied. Driver 137 invalidates earlier cached runs.

Native regressions compare uniform heating on a regular tetrahedron against
`P t / (C_volume V + C_surface A)`, preserve the zero/empty field exactly, and
check the added reservoir heat when only prescribed nodes carry storage.
Adjoint regressions compare bulk-only and whole-storage controls with endpoint
perturbations, retain small bulk partials under large coating storage, and
compare final and sampled-peak product derivatives against perturbed physical
trajectories with held thermal histories and ambient radiation.

## Adaptive reflected-enclosure cooling — driver 133

Steady adaptive projects now admit closed and open area-mean gray enclosures
with source-backed temperature-dependent contacts, fixed contacts or continuous
solids. The retained enclosure belongs to the exact enriched mesh and original
emissivity sources. Each comparison independently solves reflected exchange at
both fields; original convection, conductivity and contact are also evaluated
at each field. The full patch-flux Jacobian enters the same transpose as the
bulk/contact tangent and natural or transported-air reference feedback.

Physical residuals add radiative nodal loads directly to original convection
and prescribed fluxes. They do not reconstruct heat through a shifted Robin
reference, where `q/h` may round away. Genuine prescribed-flux and radiation-only
patches retain their original heat, including cases with no Robin controls.
Only physical enclosure surfaces contribute to the solid's radiation account;
an open black reservoir has no solid node. Only original convection heats air.

Live-contact comparisons retain their original independent watt residual and
energy gates. Fixed-contact/continuous comparisons retain the accepted physical
L2 residual target; their aggregate energy allowance is its Cauchy–Schwarz sum
bound plus the independently declared radiosity heat allowance. Source domains,
reference smoothness, exact trace ownership, patch/factor budgets and cancellation
remain active. An approximate field needs physical radiosity, not a derivative.

Receipts identify `source-contact-enclosure-full-transpose` or
`enclosure-full-transpose`, including closed/open and air-feedback flags. Open
bath temperatures participate in the declared temperature-rise accuracy scale.
The existing measured enrichment, nonlinear remainder, maximum relocation and
mark/refine loop supply an Estimated discretization term. Driver 133 invalidates
older cached results. Transient or pointwise enclosure adaptation and continuum
mean bounds remain unsupported. Native regression cases use independent closed,
open and self-reflecting patch heat formulas plus bounded uniform comparisons.

## Adaptive live contact with ambient radiation — driver 132

Steady adaptive projects now compose source-backed temperature-dependent contact
with area-mean ambient radiation, including prescribed convection, natural
convection, transported air and genuine radiation-only zero-flux traces. Each
enriched comparison independently evaluates the original contact, conductivity,
convection, physical air march and radiative secant at both temperature fields.
The reference transpose retains contact-temperature columns, the radiative
coefficient and weighted-reference derivatives, and all admitted local and
cross-wall convection feedback. Only original convection transfers heat to air.

The accepted reference still passes the original physical watt residual and
heat-balance gates. A radiation-only trace retains zero convective controls;
its declared bath supplies the rise scale for adaptive accuracy. More generally,
ambient-radiation reservoirs participate in the coolest declared reference used
by the adaptive stopping tolerance. A comparison field needs physical source
values, not an emissivity derivative at its validity endpoint.

The existing ambient comparison for fixed contacts and continuous solids also
admits original zero-flux radiating traces through the same radiation owner.
Vacuum adaptation therefore does not require temperature-dependent contact or a
fictitious convective coefficient. Its original fixed-contact comparison and
physical residual checks retain their existing meaning.

The algebraic receipt identifies `source-contact-radiation-full-transpose` and
records both contact-temperature and radiation feedback. Signed residual terms,
observed nonlinear remainder and maximum relocation remain in the existing
Estimated discretization comparison and marking path. Driver 132 invalidates
cached results from earlier producers. Driver 133 adds reflected-enclosure
adaptation; transient contact adaptation, steady pointwise radiation and continuum
error certificates remain unsupported. Focused native regressions cover radiation-only,
prescribed, natural and transported-air cases through the existing project path.

## Original material-source adjoints through reflected enclosures — driver 130

Final-temperature and sampled-peak adjoints now consume the original accepted
local-temperature closed/open enclosure histories. Endpoint binding retains
both the correlated P1 emission response and changing reflected irradiation in
the complete enthalpy tangent, including original live contact, sourced bulk
conductivity, natural convection and transported air. Physical residual,
energy, source-domain and smoothness gates remain active.

Controls are each original scalar emissivity or temperature-curve ordinate at
fixed abscissae. Exact card/claim identity groups shared sources once across
patches and the selected history prefix. Enclosure surfaces do not acquire
independent reservoirs. An open enclosure exposes one shared external
black-environment temperature; its reflected contribution accumulates once.

Parameter contractions use the same masked, time-scaled physical dual with
the outward sign applied once. Each selected endpoint performs one prepared
radiosity transpose backsolve for all source controls and the shared bath,
with zero extra thermal linear solves or parameter Krylov iterations. Reports
separate these direct patch backsolves from thermal work. Initial selected
peaks retain complete source and bath identity with zero future derivatives.

Admission now charges original-ordinate bases, material trace state and the
completed open-bath matrix before forward stepping; reverse execution uses the
same workspace cap. Driver 130 invalidates older cached producer results.
Regression cases perturb whole original cards, the shared bath, initial
enthalpy and delivered power, covering the reflected thermal tangent and
source grouping. Rust syntax and source review passed; compilation and native
numerical execution remain unverified because the required build runner is
unavailable. These changes advance MR19/MR20 without completing their wider
phase-dependent material/contact scope.

## Local-temperature emissivity in reflected enclosures — driver 129

Closed and open `enclosure-radiation` declarations may now select
`:emissivity-response local-temperature` with pointwise spatial integration and
primary-enthalpy storage. Omission preserves their fixed source-query behavior.
Ambient and enclosure lowering share source preparation, claim pinning and one
trace-ownership scan; each trace retains its original material card and the
exact caloric objects used by its storage nodes.

The existing native material enclosure computes the correlated P1 emissivity
and fourth-power-temperature integral. Its current numerical mean emissivity
enters the original diffuse-gray reflection equations; material changes refresh
the radiosity factors, including the reflected contribution to the complete
enthalpy Newton tangent. The adapter keeps the admitted base geometry alive
around the borrowing material owner for the entire response and physical audit.
No self-referential storage or frozen reflection approximation is introduced.

Both source-contact solve methods, natural convection and transported-air
responses use this same owner. Closed exchange remains internal. Open deficits
see one declared external black reservoir whose independently computed heat
enters solid energy once; original convection alone heats air. Reports retain
actual nodal emissivities, the numerical mean used in reflection, original
source identities, reciprocal view-factor identity and separate bath power.

Material report storage is charged before either time grid starts. Driver 129
invalidates older cached producer results. Forward regressions reconstruct P1
emission moments and two-patch radiosity independently and check closed/open
energy accounting. Syntax and source review do not establish runtime execution.
Driver 130 connects the original-source reflected trajectory controls described
above. Phase-dependent source emissivity, separate coatings, moving visibility
and participating media remain outside this CLI mode.

## Original emissivity-source trajectory adjoints — driver 128

Final-temperature and sampled-peak adjoints now consume the original accepted
local-temperature emissivity histories. The native endpoint binder retains the
complete emissivity-temperature tangent with heterogeneous storage, sourced
conductivity, live contact, prescribed boundaries, natural convection and
transported air. Original residual, energy, source-domain and smoothness gates
remain active; reverse execution does not replace the forward state.

Controls are the original scalar emissivity or each original temperature-curve
ordinate at fixed abscissae. Exact material-card and selected-claim identity
groups shared sources; their contributions sum once across physical surfaces
and the selected history prefix. Reservoir temperatures remain independent per
surface. Each parameter contraction uses the same masked, time-scaled physical
dual, with the outward sign applied once and no extra parameter solve. Initial
selected peaks retain the full source/control identity with zero future bars.

The source-aware workspace allowance includes native face blocks, original
ordinate bases and retained nodal source states before forward stepping, with
the same cap used for reverse binding. Reports identify original knots and
shared-source membership instead of relabeling frozen per-patch emissivities
as material controls. Driver 128 invalidates prior cached producer results.

Regressions compare whole-card perturbations against an independent scalar
energy derivative, exercise both heat-flow signs, verify inactive source
ordinates and initial-peak zeros, and split one source across four physical
faces with independent bath perturbations. Compilation and numerical execution
remain unverified in this session; syntax and source checks alone are not a
gradient validation. Phase-dependent emissivity and phase-dependent contact
remain outside this CLI increment; driver 129 adds local-state enclosure declarations.

## Local-temperature material emissivity — driver 127

An ambient radiation declaration may explicitly select
`:emissivity-response local-temperature` with pointwise spatial integration
and primary-enthalpy storage. The omitted setting retains the original fixed
query behavior. The reference query selects one scalar or linear temperature
curve; every physical nodal query retains that source and its support.

Every radiating trace must use the same original material card and exact
caloric object as its storage nodes. The adapter prepares one native material
radiation owner for each physical boundary trial and reuses it for the complete
Newton solve and original residual/energy audits. Both source-surface contact
iteration and coupled contact Newton compose with it, as do the existing
natural-convection and transported-air loops. Original convection alone heats
air. No alternate thermal solver or frozen emissivity iteration is introduced.

The native owner interpolates nodal temperature and emissivity on the P1 trace,
uses positive degree-six quadrature, and retains the complete source-temperature
feedback in the enthalpy tangent. Reports distinguish the reference query from
the actual nodal emissivity, phase and source usage. Retained material report
storage is charged before either time grid starts. Driver 127 invalidates
older cached producer results.

This increment admits ambient gray exchange with scalar or temperature-curve
sources; separate coatings, phase-dependent emissivity, local-state enclosure
declarations, source switching and extrapolation remain outside this CLI mode.
Driver 128 adds the original-source trajectory control path described above.
Forward regressions cover heating, cooling, source identity and domain refusal through
the real CLI path. Syntax checks alone do not establish numerical execution.

## Pointwise radiation through live-contact enthalpy histories — driver 126

Final-temperature and sampled-peak total-enthalpy adjoints now compose original
live contact laws with pointwise ambient or closed/open enclosure radiation.
The retained local-emission and reflected-irradiation owner binds the unchanged
enthalpy endpoint before contact feedback attaches. Original physical residual,
storage-energy, chart/source smoothness and radiation workspace gates remain
active. The physical audit also re-queries contact on the actual natural/air
boundary, with a separate actual-air energy check when airflow is present.

Independent absolute physical-surface emissivities and ambient reservoir
temperatures, or one shared open black-environment temperature, contract the
same complete physical dual as the storage/material/boundary controls. The
masked nodal-load dual already includes dt; outward radiation contributes its
sign once. Prescribed columns retain local and reflected feedback. The black
bath has no solid trace or enthalpy, and radiation never heats transported air.

Source identities, surface ordering and view factors remain fixed. Native
state-dependent material-emissivity owners retain their separate receipt and
phase-response checks; driver 127 adds their explicit local-temperature ambient
lowering without replacing those owners by scalars. Patch-mean live-contact
enthalpy radiation and phase-dependent contact resistance remain unsupported.
Driver 126 invalidates earlier cached producer results.

Native and imported-project regressions exercise actual perturbed pointwise
histories, local versus reflected heat, source/contact and radiative controls,
latent carry and zero future controls for an initial selected peak. They retain
unchanged forward temperature, enthalpy, phase and energy evidence. Syntax and
source review do not establish numerical execution; the new regressions still
require a completed native run.

## Live-contact total-enthalpy trajectory adjoints — driver 125

Final-temperature and sampled-peak reports now reverse the original accepted
total-enthalpy history with live temperature-dependent contact laws. Their
material-report aliases retain the same controls. Prescribed and scheduled
boundaries, natural convection and transported air compose through the native
heterogeneous endpoint owner. Driver 126 extends these reports to the original
pointwise ambient and closed/open enclosure radiation owners.

The temperature objective maps to specific enthalpy once. Subsequent history
carry remains in enthalpy coordinates, including through latent plateaus. Each
consumed endpoint re-queries its original source laws, checks the retained
physical residual and energy targets, and attaches both contact-temperature
partials and the phase-chart response to the complete bulk/phase tangent.
Natural and air audits include the actual contact flux; transported air also
passes its independent energy check. No accepted state or old history is
replaced, and prescribed-temperature columns retain complete contact feedback.

Initial enthalpy, delivered power, reference density, regional conductivity,
whole resistance-law multipliers and admitted boundary controls use the same
physical dual. Native phase-aware conductivity bars and masked nodal-load bars
already include the timestep once; material aggregation adds no extra factor.
The original live source owner survives the whole selected prefix. CLI contact
laws remain temperature dependent at fixed joint context; phase-dependent
contact resistance is outside this lowering. Additional contact/source workspace
is charged before the forward trajectory. Driver 125 invalidates older cached
producer results.

Imported-project regressions perturb complete curve/Newton and source-surface
histories through unequal regional densities and real latent storage, covering
final and interior sampled peaks, initial-enthalpy, source, density, conductivity
and whole-law resistance controls. An initial selected peak retains identities
and exactly zero future influence. Original field, phase and energy receipts
remain equal. Syntax and source review are complete; these new numerical
regressions still require runtime execution.

## Cooling controls through live contact histories — driver 124

Final-time and sampled-peak capacity adjoints, including their explicit
material-control forms, now compose live temperature-dependent contact with
natural convection and quasi-steady transported air. Natural reservoir controls
retain signed wall and film-property coefficient derivatives. Air inlet and
admitted fan-speed controls retain the complete upstream reference march,
hydraulic response and local forced-convection dependence. Optional area-mean
ambient or closed/open enclosure feedback enters the same complete transpose.

Every reverse endpoint re-queries the original contact law on the freshly bound
physical cooling boundary and checks the original free residual and stored-energy
target. Airflow additionally checks actual marched-air energy, including cases
without radiation and with reflected enclosures. Convection alone heats air;
radiation and off-path natural reservoirs retain independent heat accounts.
Radiation-only ports carry no invented natural or air feedback. The same
watt-coordinate dual supplies all admitted controls without advancing physical
history or adding a timestep factor. Frozen and live contact owners cannot both
be supplied.

Driver 124 invalidates cached results from earlier producers. Imported-project
regressions cover natural-only curve/Newton contact and mixed natural/air
source-surface contact both with and without ambient radiation, independently
perturbing reservoir temperature, inlet and fan speed through complete histories.
They retain exact forward receipts and separate physical heat checks. Exact
natural equilibrium, correlation-domain exits, source corners and unsupported
pointwise capacity radiation remain refused. Syntax and composition review do
not establish numerical execution; runtime verification remains required on an
adequately resourced build host.

## Material controls through live contact histories — driver 123

`temperature-final-material-adjoint` and
`temperature-sampled-peak-material-adjoint` now admit the original live
temperature-dependent contact owner throughout a regional-capacity history.
Each regional conductivity multiplier scales its complete tensor or curve;
each named contact multiplier scales its whole resistance law, including all
source ordinates. The unchanged endpoint values enter their fixed-state
parameter contractions while the complete bulk/contact tangent already
contains temperature feedback. Both controls use the original watt-coordinate
dual without another timestep factor or solve.

The retained live owner binds the original mesh, matched traces, source pins
and nonthermal context. Per-step evaluations cannot substitute a merely equal
frozen interface owner. Existing fixed-interface identity checks remain exact.
Distinct regions sharing one material card retain independent controls, and an
initial selected peak retains their identities with exactly zero future
influence. Admission reserves an additional bounded physical contact evaluation
for explicit material reports. Ordinary reports retain their existing scope.

These reports compose prescribed or scheduled boundaries with optional
area-mean ambient and closed/open enclosure radiation. Driver 124 adds derived-
convection contact adjoints; pointwise capacity radiation remains unsupported.
Driver 123 invalidates cached results from earlier producers. Focused regressions
compare independently perturbed complete histories for constant and nonlinear
conductivity, curve and source-surface contacts, final and interior-peak goals,
and unchanged primal receipts. Syntax/source review is complete; numerical
runtime execution remains required on an adequately resourced build host.

## Capacity contact trajectories with ambient sensitivities — driver 122

`temperature-final-adjoint` and `temperature-sampled-peak-adjoint` now compose
live temperature-dependent contacts with area-mean ambient radiation. Reverse
traversal re-queries the original contact law at every unchanged accepted
endpoint, audits the actual radiative and stored-energy residual against the
retained forward target, and binds the complete capacity/material/contact
tangent on the exact combined physical boundary. The existing coefficient and
weighted-reference feedback enter the same transpose; forward face-mean
arithmetic and boundary identity are preserved.

The same watt-coordinate dual supplies source, total-capacity, initial-state,
prescribed-temperature, emissivity and independent radiative-bath controls.
Neither the parameter contractions nor the history propagation receive another
timestep factor. Selected earlier peaks retain zero future influence. No
accepted temperature or forward receipt is replaced.

Original zero-flux radiation-only traces now participate in feedback and its
memory allowance. They retain zero convection controls and do not become
independently variable nonradiative fluxes. Ordinary convection and enclosure
flux controls retain their existing physical owners. Driver 122 invalidates
older cached producer results. Driver 123 adds material-extended live-contact
reports and driver 124 adds derived-convection live-contact adjoints. Pointwise
capacity radiation remains unsupported.

Native and imported-project regressions compare complete perturbed histories
for curve/Newton and source-surface/fixed-point contacts, vacuum and Robin
cooling, final and selected-prefix goals, and fixed-temperature lifting. Rust
syntax and source checks do not establish native execution; numerical runtime
verification remains required on a host with adequate build resources.

## Adaptive refinement with live contact — driver 131

Steady `solver.fidelity = "adaptive"` now admits original temperature-dependent
matching contacts with prescribed temperature, flux and Robin boundaries,
natural convection, transported air and mixed natural/forced boundaries. Each
spatial rung rebinds the original interface faces and pinned source claims. The
uniform enrichment inherits the coarse region-owned P1 field, preserving the
two independent temperatures across a contact instead of averaging them away.

The numerical comparison re-queries each original resistance law at both the
accepted enriched field and the prolonged coarse field. Its complete transpose
includes heterogeneous conductivity and both contact-temperature derivatives.
Natural coefficients and physical air marches are evaluated at both fields;
the actual wall/film derivatives and ordered cross-wall air-reference map enter
the same transpose. Frozen convection or inlet rows cannot substitute for them.
The reference must pass the same physical watt-residual and heat-balance gates
as the primal. Contact-specific air-reference and natural heat stops share
that original watt allowance, so a kelvin-only stop on a high-conductance
wall cannot substitute for physical closure. Rebinding uses the primal's
wall-mean arithmetic. Nodal dual-weighted residual differences drive the existing
mark/refine/re-solve loop; the measured nonlinear remainder and actual maximum
relocation remain in the stopping criterion. Source corners and invalid
comparison states refuse rather than receiving a frozen-contact derivative.

The existing rise-relative accuracy and mesh/work limits apply. Only a study
that meets its measured criterion supplies the Estimated discretization term.
Unresolved budgets retain an unresolved terminal and no such term. The
`source-contact-full-transpose` comparison identifier distinguishes this path
from fixed-contact and derived-boundary comparisons. No continuum error bound,
contact-model validation or inverse/roundoff certificate follows from it.
Adaptive live-contact compositions with ambient/enclosure radiation or
transient storage remain explicitly refused.

## Prescribed temperatures and volume means with live contact — driver 121

Steady `temperature-max-boundary-adjoint`,
`temperature-max-contact-boundary-adjoint` and
`temperature-volume-mean-adjoint` now admit source-backed temperature-dependent
contacts. The first two retain the existing selected-node functional; the mean
report uses the original regional P1 volume weights, including prescribed nodes.
The combined and mean reports retain whole contact-law multiplier controls.

Prescribed-temperature rows contract the already computed complete nodal dual
with the exact retained contact problem's full fixed-column lift. Both contact
temperature partials, nonlinear conductivity, natural/air feedback, ambient
secant feedback and reflected-enclosure Robin/flux feedback participate. Fixed
vertices remain in every wall mean, and direct objective weights on prescribed
nodes remain present. Requesting these rows does not replace the accepted primal
or run another adjoint. Shared prescribed vertices still refuse independent
variation. Driver 121 invalidates cached results from earlier producers.

Focused imported-project regressions compare fresh fixed-temperature and contact
perturbations for selected and volume-mean goals, a direct prescribed-node goal,
ambient vacuum cooling and self-reflecting open-cavity exchange. Shared controls
and primal receipts must agree across report forms. Native CLI execution remains
required; syntax/source checks do not establish numerical test passes. Driver 122
adds capacity ambient/contact derivatives. Steady pointwise radiation, adaptive-
goal bounds and continuum/gradient-error certificates remain outside this extension.

## Live contact and ambient-radiation sensitivities — driver 120

Steady `temperature-max-adjoint` and `temperature-max-contact-adjoint` now
compose source-backed temperature-dependent contact with area-mean ambient
radiation. The original contact law and heterogeneous K(T), natural-convection
slopes, radiation secant and weighted reference, and transported-air feedback
participate in one complete transpose. A radiation-only zero-flux trace retains
its wall observation but has exactly zero convection controls.

Power, conductivity, whole contact-law scale, emissivity, radiative reservoir,
natural ambient, air inlet and admitted fan-speed derivatives use that same
dual. The boundary owner remaps combined numerical Robin controls to the
original physical reservoirs; radiation never becomes heat into transported air.
The unchanged accepted field must pass the original contact residual and heat
gates, and the dual must meet its own residual target. Driver 120 invalidates
earlier cached producer results.

Focused numerical and imported-project regressions compare independent physical
re-solves, including vacuum and mixed natural/air cooling, curve/Newton and
source-surface/Picard contacts, and unchanged primal results. Full native
execution is still required. Driver 121 adds prescribed-temperature and
volume-mean controls, and driver 122 adds capacity ambient/live-contact adjoints.
Steady pointwise radiation remains refused.

## Live contact and enclosure sensitivities — driver 118

Steady `temperature-max-adjoint` and `temperature-max-contact-adjoint` now
compose live source-backed contacts with closed/open area-mean gray enclosures.
The retained original contact law is re-queried on the unchanged physical
endpoint, with both temperature partials and heterogeneous bulk K'(T). The
existing radiosity binder adds its complete reflected tangent, including
original prescribed-flux patches without artificial convection ports.

Natural-convection and transported-air feedback participate in the same total
dual. Source power, original convection, inlet, fan, conductivity, whole contact
resistance-law, emissivity and shared open-bath controls use that dual and their
original physical owners. Fresh physical residual, heat, source-slope and
transpose gates remain mandatory. Requesting the derivative does not replace
or perturb the accepted primal, and live contacts cannot also retain a frozen
interface operator. Driver 118 invalidates earlier cached producer results.

Focused native physical re-solves cover closed curve/Newton and open
source-surface/Picard contact, source power, bath temperature and air inlet.
Mixed Robin/flux numerical tests additionally check emissivity and stale-field
refusal. Rust syntax and source review passed; runtime execution remains
pending. Driver 120 adds steady ambient contact-radiation derivatives and driver
121 adds prescribed-temperature controls and regional volume means. Pointwise
radiation remains unsupported here. Driver 119 adds the enclosure trajectory composition below. No
continuum, unique-maximum-at-a-tie or gradient-error certificate is added.

## Capacity storage in open radiative cavities — driver 117

Declared regional heat-capacity trajectories now compose live source contacts
with open area-mean gray-diffuse enclosures. The existing backward-Euler and
reflected-radiosity owners retain the same accepted old field on every trial;
the CLI adds no time integrator or radiation solver. Scalar/curve contacts use
the complete bulk/contact Newton response, source surfaces use their bounded
fixed point, and ordinary fixed interfaces share the same enclosure path.

One exact surface/view-factor binding serves both time grids, every workload
event and all prescribed, natural, transported-air and mixed cooling trials.
Acceptance re-queries the unchanged contact endpoint with fresh reflected heat,
actual convection coefficients and actual air references. The independent
black-reservoir row has no solid trace or capacity. Only physical-surface heat
enters the solid energy sum and prescribed-node storage reaction; the complete
radiosity closure still includes the bath. Original convection alone heats air.

Per-step and final receipts retain applied and fresh physical patch heat,
independently evaluated bath power, original source identities and complete
contact/radiation/Newton/backtrack/Krylov work. Cancellation, exhausted budgets
and refused source queries publish no accepted partial history. Driver 117
invalidates prior cached producer results. Pointwise capacity emission and
area-mean open total-enthalpy histories remain unsupported. The capacity
adjoint composition below extends the existing contact and radiation owners;
pointwise total-enthalpy open radiation retains its own owner.

Focused numerical and native regressions independently reconstruct reflected
bath heat, storage, scheduled input, live contact queries and convection-only
air gain. They cover both source algorithms, static-contact reuse, fixed-node
storage reactions, domain/budget/cancellation refusal and deterministic retry.
The resource-constrained implementation session checked Rust syntax and diffs;
native runtime execution remains required.

### Capacity trajectory adjoints with reflected radiation — driver 119

Final-time and sampled-peak capacity reports now reuse the original bound
closed/open enclosure model through the complete reverse traversal. Every
selected endpoint is revalidated without a replacement forward solve. The
same reflected mean-Robin and mean-flux factors enter the stored-energy
transpose, including radiating Neumann patches with no artificial convection.
One independent black-environment temperature control joins the original
per-surface emissivities; the reservoir has no solid trace or heat capacity.

Live source contacts compose with this enclosure response for prescribed and
scheduled thermal boundaries. The contact owner re-queries both independent
traces on the fresh radiative boundary and retains the complete bulk/contact
tangent. Source, initial-temperature, capacity, flux and prescribed-boundary
partials use the same total watt-coordinate dual with no extra timestep factor.
Held schedules and original accepted time grids remain fixed. Earlier selected
peaks reverse only their prefix; an initial peak has zero future radiation
controls while retaining their original physical identities.

Ordinary fixed interfaces retain the existing natural/air reverse coupling,
including open bath radiation and separate convection-only air heat. Live
contact trajectories still refuse ambient/pointwise radiation, derived
convection and material/contact-scale derivative reports. Source corners,
stale endpoints, cancellation and work/memory exhaustion remain refusals.
Numerical and imported-project tests compare full-history perturbations,
nonuniform surface capacity, scheduled boundaries, source-curve/surface paths,
selected prefixes and unchanged forward histories. Syntax/source review is
separate from required native runtime execution.
Driver 119 invalidates prior cached producer results.

## Live source contacts in open radiative cavities — driver 116

Steady base and uniform-ladder cooling solves now compose source-backed matching
contact laws with explicit open gray-diffuse enclosure radiation. Source curves
retain complete bulk/contact Newton responses; source surfaces retain the
bounded contact fixed point. Both call the same reflected-radiosity owner as
closed enclosures and compose with existing natural and transported-air cooling.

The unchanged final field passes fresh contact/radiation residual, prescribed
reaction, heat-closure and radiosity watt gates. Only physical-surface heat enters
the solid's outward balance; the independent black-reservoir row closes the
radiation system. Original convection alone reaches air transport. Receipts
retain the actual field, source states, separate reservoir heat, and every nested
contact, nonlinear and Krylov response. The new driver version invalidates
earlier cached producer results. Driver 117 adds capacity-storage open-cavity
histories; driver 118 adds complete steady contact/enclosure adjoints. Steady
pointwise emission remains unsupported.

## Source-caloric cooling scenes

`cooling-cht` accepts an explicit top-level `fluid_enthalpy` object on an
evolving gas or liquid source. It binds calorics to the same immutable fluid
law/card, thermodynamic pressure, composition and source selection used for
transport. The caller declares minimum/maximum temperatures and a finite
nonnegative local heat-flux tolerance. Liquids default to analytical original
Cp/density intervals; an optional positive specific-enthalpy interpolation
tolerance additionally bounds public boundary chords. Analytic gas calorics
reject that inapplicable field. The source reference,
inlets, potential backflow and every queried trial must remain in the declared
and original supported domains. Unknown caloric fields refuse.

Steady scenes use the native source-enthalpy material CHT solver with
first-order upwind donor heat transport by default; explicit
`solver.energy_convection: "enthalpy-minmod"` selects its conservative limited
source-enthalpy reconstruction. Unsteady scenes additionally require
`fluid_enthalpy.transient_controls`: explicit positive per-step nonlinear and
whole-march energy-solve budgets, unrelaxed temperature/storage/energy-closure
tolerances, and relaxation in `(0,1]`. The same native momentum history, clock,
conductivity, radiation and thermostat owners advance; fluid storage is
`rho0 V delta(h)`. Every actual linear heat solve, including endpoint-radiation
trials, consumes the whole-march budget. Exhaustion reports
`cooling-cht-budget`; caloric nonconvergence or source refusal exposes no
partial march. Steady scenes reject transient-only controls.

`material_feedback.fluid_enthalpy` reports source span/datum, chart identity
where applicable, local caloric defects, declared controls and actual transient
work. Unsteady history rows expose stored, source, boundary and closure energy
from the original physical ledger. Existing source receipts and transport
epochs remain available. Reference density, the 5% source rho/Cp bounds,
laminar/fixed-geometry admission and first-order coupled time accuracy remain;
omitting the opt-in preserves reference-Cp thermal behavior.
`docs/COOLING_CHT_MATERIALS.md` specifies the input and reporting fields.

## Names in a cooling scene (`cooling-cht`)

The reader reports the path of an unknown field and the permitted names there.
A misspelling of `components` can otherwise omit the chips and leave the board
at the air temperature. The reader checks each variant. A wall needs
`htc_w_m2_k` to use `ambient_k`, an `inlet_schedule` requires `flow: "unsteady"`
and an STL solid cannot specify `min_m`. The `materials`, `contacts`, `solids`
and `sources` fields must be lists. A zoned `grid` still sets the dimensions
even when the scene also gives `size_m`.

## What a steady cooling solve warns about (`cooling-cht`)

A steady laminar solve converges whether or not the real flow would be steady,
and a scene whose materials state no `emissivity` is solved without radiation.
Both answers look finished. After a steady solve `cooling-cht` therefore reads
the solved fields and reports:

- in a laminar steady solve, a wake (air flowing back behind a solid) where the
  mean stream passes at a Reynolds number above 150 on the solid's thickness:
  such wakes usually shed vortices and carry more heat than the steady answer;
- radiation the scene leaves out, when black surfaces at the solved
  temperatures would exchange more than a tenth of the heat the air takes. A
  scene that states an emissivity, 0 included, gets no such warning.

The text output prints them first as `warning=<subject>: <message>`; the JSON
result has `warnings: [{"about", "message"}]`, present only when there is one.
The stored claims repeat the messages. A warning changes no number and no exit
code. Turbulent solves and flows marched in time are not checked for wakes.

In surface radiation a symmetry plane reflects like a mirror, so half a scene
exchanges what the whole one does; walls scatter all of it back.

No claim: the wake limit is the upper end of the range in which blunt bodies
start to shed (about 50 for a cylinder, 150 for a blunt plate). No warning does
not prove that the flow is steady.

## Native convection selection in cooling scenes

`cooling-cht` admits independent `solver.energy_convection` and
`solver.momentum_convection` strings. Energy accepts `power-law`, `upwind`,
`exponential`, and `enthalpy-minmod`; the source-caloric `fluid_enthalpy` owner
admits only `upwind` or `enthalpy-minmod`. Without that original caloric owner,
`enthalpy-minmod` refuses. Momentum accepts `power-law`, `upwind`, `exponential`,
or `minmod`; the last maps to native upwind coefficients with conservative
limited face-velocity reconstruction, not to the energy-only enthalpy scheme.
Unknown values and wrong types refuse before executing a solver.

Omission preserves power-law momentum and ordinary energy, and upwind
source-caloric energy. One admitted selection reaches steady forced and buoyant
solves, radiation, frozen-flow and mean-flow energy, coupled unsteady/SGS flow,
and original fluid/solid material feedback. Studies and grid refinement use
the same scene reader and selection. The CLI introduces no flux operator.

JSON `convection` names the actual energy/momentum choices and their spatial
scope; text output carries both choices. The caloric report distinguishes
source-enthalpy upwind and minmod. Exponential fitting retains its
constant-coefficient one-dimensional scope. Limited reconstructions retain
their donor boundary fallback and do not claim a general multidimensional
maximum principle, momentum energy stability, or changed temporal order.
Real-binary regressions exercise the exact graded 1-D exponential profile in
both directions, distinct multi-cell source-enthalpy transport with heat
closure, default parity, invalid combinations, and transient SGS composition.

## Steady material convection with radiation

Steady `cooling-cht` material feedback accepts the existing solid `emissivity`
and `radiation` controls. It passes them to the original material CHT solver,
which converges source transport, buoyancy, optional source-law fluid enthalpy
and physical gray diffuse surface power together. Geometry/exchange factors
are cached once. The coupled-pass budget and `min(solver.tolerance, 1e-6)`
relative radiation tolerance are explicit; no extra CLI heat solver is added.

`material_feedback.radiation` exposes physical radiated power and face count,
local power defects, net outflow correction and physical energy residual.
The existing energy rows retain the actual solved tangent-system balance;
the top-level radiation summary uses physical endpoint power. Nonradiating
scenes retain the original path. Source selection and bytes remain immutable;
laminar, fixed-geometry, Boussinesq and source-domain limits still apply.
The real-binary regression exercises radiative cooling and physical closure
with reference-Cp and source-enthalpy transport; it is authored but unrun in
the resource-constrained implementation session.

The stable command-line membrane for the Cooling 0.1 product workflow (bead
`frankensim-extreal-program-f85xj.6.2`). The binary is named `frankensim`;
the package is `fs-cli` so the workspace retains its flat `fs-*` crate
convention.

## Pressure-driven cooling openings

`cooling-cht` face rules of type `opening` accept optional `pressure_pa`, a
finite signed static gauge pressure in Pa, defaulting to the existing zero
outlet. The same SIMPLEC pressure boundary drives steady, transient and material
flow paths; the CLI does not infer a velocity from the pressure. All openings
share one reference, relative to the removed reference hydrostatic pressure for
Boussinesq scenes. These loads do not change thermodynamic gas pressure or
density. `ambient_k` remains the existing source for inflowing/backflow thermal
transport and exterior radiation. Negative gauge pressure is admitted;
malformed and nonfinite fields refuse instead of falling back to zero.
The real-binary `pressure_opening` tests exercise pressure-driven Poiseuille
flow, reversal, a negative gauge offset, omitted-zero compatibility, the
existing thermal reservoirs, and malformed pressure refusal.

## Exploratory SGS cooling scenes

The file-driven `cooling-cht` command accepts an explicit `solver.sgs` object:
required model (`smagorinsky`, `wale` or `vreman`), coefficient, filter-width factor,
maximum eddy/molecular viscosity ratio and `usage: "exploration"`. Unknown
SGS fields, invalid controls and acceptance use refuse. Admission requires
the full unsteady coupled march: steady and frozen flow, steady energy on
mean flow and simultaneous LVEL refuse. The
existing ordinary scene paths never enable SGS by default.

Dispatch uses the existing native conjugate and material SGS marches; there
is no CLI closure implementation. Temperature-dependent fluids can combine
SGS with original source calorics, evolving solid storage, or both. Momentum
ratios use the retained applied local molecular viscosity and the fixed
Boussinesq reference density. Heat uses reference Cp unless `fluid_enthalpy`
selects the endpoint derivative of the original source h(T). The source
material laws and claims remain unchanged; eddy conductivity is separate
from molecular conductivity and is never assigned to solids. The source-caloric
report exposes the native maximum SGS heat-flux defect between the applied
thermal tangent and the physical endpoint.

The same per-step modeled viscosity enters complete symmetric momentum stress
and thermal conductivity using the authored `solver.turbulent_prandtl`
(default `Pr_t=0.9`). Results
retain all declared SGS controls, the physical filter range, and final
maximum/volume-mean viscosity and conductivity diagnostics. Unsteady probes
and requested VTK exports use the final flow and temperature; SGS exports
include viscosity and turbulent conductivity fields. Exact-zero coefficient
scenes recover the existing laminar trajectory.

`examples/cooling-cht/sgs-heated-obstacle.json` is a complete short startup
scene, with real-binary dispatch/refusal/zero-control tests under
`tests/cooling_cht/sgs.rs`. It is exploration at one coarse resolution, not a
developed-turbulence benchmark, thermal wall-model calibration, turbulent DNS,
or instrument acceptance render. No SGS dissipation heating is inferred.

## Runs behind the public V&V scorecard (`vv-harvest`)

`frankensim vv-harvest [--out-dir <dir>] [--ledger <path>]` runs the solvers
whose results the scorecard shows and writes four files, by default into
`data/vv-corpus`: `ledgered-runs.jsonl`, `adversarial-assessments.jsonl`,
`calibration-summary.json` and `empirical-coverage.json`.
`xtask generate-vv-scorecard` builds the scorecard from them. The ledger is a
file in the system's temporary folder unless `--ledger` names one.

- A prediction can only come from a solver run: its type has no other
  constructor. No row takes a number computed from its own reference.
- A row is compared either with an exact formula of the corpus (verification)
  or with a published measurement (Nusselt numbers of flat fins, digitized from
  Pires-Fonseca et al. 2024, up to Re = 2000). Only comparisons with a
  measurement enter the interval and coverage statistics, and a row does not
  take part in the interval it is judged by. A group with too few measurements
  gets no interval.
- Four challenges give a solver a case it should not answer plainly: a body too
  thick for the one-temperature model, a joint as resistant as the parts it
  joins, warm plates whose scene forgets radiation, and fins in each other's
  wake. The record says what the solver did (refused, warned, or answered, with
  the size of its error) and what it does with its guard off. A silent wrong
  answer is recorded as one.
- A row's identity covers the solver's input and output, the comparison and the
  constellation lock. `--row <name or run identity>` solves one row again and
  prints it: exit 0 if it is inside its allowed error, 4 if not, 3 if the row
  cannot be run. The first twelve digits of the identity are enough; the
  identities are looked up in the `ledgered-runs.jsonl` of `--out-dir`.
- `vv-scorecard [<file>]` prints every comparison of a scorecard with its error
  and the start of its run identity, the measured ones first. With
  `--explain-level 0..3`, and in JSON, it prints a decision card instead. That
  card is `INDETERMINATE` and `Estimated` as long as the scorecard has no
  coverage figure, however many runs it counts.
- `--closed-form-check [--out <path>]` compares the cooling solvers with exact
  formulas. It is verification only: the result reads `not-assessed` for
  validation. `--blind-exam`, an earlier name that promised more than this, is
  refused with that explanation.

No claim: a pass here is not a validation of a user's device. The measured rows
are one paper's laminar fin channels, read off a figure.

## Purpose and layer

Layer L6 (HELM). `fs-cli` turns command-line arguments and project bytes into
deterministic result records and structured diagnostics. It owns presentation
and exit semantics, not project-schema, solver, report, or package authority.
Those remain with `fs-project`, `fs-session` and the cooling pipeline,
`fs-report`, and `fs-package` respectively.

It also owns the product-level geometry-import orchestration checkpoint for
bead `frankensim-extreal-program-f85xj.6.3`: exact caller-supplied raw bytes
flow through `fs-io` quarantine/promotion, `fs-project` persistent assignment,
and one atomic `fs-ledger` operation. Lower layers remain free of filesystem
and L6 policy.

As of bead `frankensim-extreal-program-f85xj.6.5` (slice 1) it additionally
owns the deterministic solve-orchestration driver: content-derived run
identity, session budgets derived from the project, staged ledgered
execution, cancellation at stage boundaries and fixed solve-owned evidence
checkpoints, durable stage checkpoints
through the fs-exec legacy v1 snapshot envelope, and honest
budget-exceeded/stage-gap terminals.

## Public types and semantics

`run` and `run_os` share the same parser and dispatcher as the `frankensim`
binary, including `system`, `acnet`, `cooling-cht`, `electrothermal`, `cooling-network`,
`cooling-network-uq`, and `cooling-component-design`.

### Devices described as data (`system <scene.json>`)

`controlled_effort` and `controlled_flow` lower directly to
`fs_system::elements::ControlledSource`. Each declares `domain` as
`translation`, `rotation`, `electrical` or `hydraulic`; physical port `p` exchanges power,
while scalar signal input `command` sets the source's effort or flow. A command
can come from the existing `signal` connection or from `prescribe` using the
selected SI quantity: `force_n`, `torque_n_m`, `voltage_v`, `pressure_pa`,
`velocity_m_s`, `angular_velocity_rad_s`, `current_a` or `flow_m3_s`;
these named physical quantities use
interval means. An explicit generic `value` prescription instead supplies a
point sample at the accepted start time and restricts adaptive order to one.
Other wrong quantity names refuse. Signal values must already have the declared
unit; no conversion or controller is inferred. Prescribed table knots use the
existing scheduled-boundary path.

Effort is positive in the connected node's positive direction. Flow is positive
into the source, so negative commanded current supplies a connected capacitor
and negative commanded volume flow fills a connected accumulator.
The source reports its signed `energy_in_j` (negative when supplying energy)
and last commanded effort or flow, also available as `command` (`null` before
the first accepted step).
Adaptive scenes must include its source-work increment tolerance. Native source
codecs retain clock and work across checkpoints. The source is ideal: no supply,
saturation, quantization, control stability or hardware safety claim follows
from a command. Tests execute `examples/system/controlled_sources.json` through
the real CLI and native facade against independent mechanical/electrical
recurrences, verify signed work and first-law balance, and exercise adaptive
integration, source-work admission and accepted-prefix checkpoint continuation.

`examples/system/controlled_hydraulics.json` composes a commanded flow source,
an accumulator, a commanded reservoir pressure and a constant hydraulic line
resistance, with the line's dissipated power stored as oil heat. The pump's
negative command fills the accumulator; its positive command removes volume
and receives signed work. The scene changes both commands at scheduled
boundaries. Authored regressions in `tests/system_command/feedback.rs` compare
each accepted interval with an independent midpoint volume recurrence and
pressure-times-flow work, check source work plus stored energy and heat, and
compare complete reports after checkpoint continuation and through the CLI.
Separate authored equations cover hydraulic gyrator and modulated-transformer
ports, a coupled resistance matrix and a flow-in port-Hamiltonian storage law.
These regressions require compilation and execution before their tolerances
are claimed. All use existing native owners; the hydraulic domain supplies
pressure/volume-flow power coordinates, not a liquid stream inventory,
cavitation model, material selection or a guarantee of admissible absolute pressure.

`speed_controller` lowers to `fs_control::component::SampledSpeedController`.
Its required fields retain the owner's SI parameter names: `sample_period_s`,
`proportional_gain_nm_s_per_rad`, `integral_gain_nm_per_rad`, `anti_windup_time_s`,
`positive_torque_limit_nm`, `negative_torque_limit_nm`, `motoring_power_w` and
`regeneration_power_w`. Optional `integral_torque_nm` initializes the integral
contribution (default zero). Scalar inputs `reference`, `feedforward`,
`rotor_speed` and `stator_speed` take relative speed, torque and the two absolute
shaft speeds; `torque` publishes the held command. Prescribed inputs use
`relative_speed_rad_s`, `torque_n_m` and `angular_velocity_rad_s` respectively
and evaluate the waveform at the sample's start, preserving digital sampling
when the plant subdivides a period. The owner limits each step at its next
sample and retains the command between samples. No CLI integrator is added.

`mass`, `inertia` and `inductor` accept `publish_state: true` (or its `publish`
alias) to expose scalar
`position` and `velocity` signals in the corresponding domain's SI coordinates.
These signals publish accepted start-of-step state; physical port `p` retains
its work-conjugate mean flow. Both options default to false; contradictory
publication flags refuse. Controller reports expose `integral_torque_nm`,
`held_torque_nm`, `sample_count` and `sample_phase_s`; native codecs preserve
their accepted history. Controller scenes require fixed `step_s`: adaptive
step doubling refuses this discrete policy rather than inventing a continuous
error account. `examples/system/closed_loop_speed.json` connects measured
inertia speed to the controller and its torque command to a controlled source.
Real CLI/native tests compare coarse and subdivided plant steps to an
independent sampled PI/inertia recurrence, including saturation, reversal,
signed drive work, first-law balance and checkpoint continuation. The limits
constrain sampled command power; no machine allocation, sensor dynamics or
stability guarantee is implied.

`fs_cli::SystemScene` exposes the same scene lowering, step driver and report
projection to native callers. `from_text` and `from_bytes` admit a retained
UTF-8 snapshot under the existing 1 MiB scene limit and keep an explicit
`source_path` as its label and location. They do not reopen the scene file.
The input format remains `frankensim.system.v0`; canonical assembly lowering
and browser bindings remain separate work.

The caller supplies `Cx` to `advance(max_interval_s, cx)` and `run(cx)`.
`advance` accepts at most one driver interval, capped by the caller's finite
positive interval, the authored step and remaining duration. It returns true
only after acceptance, or false at the existing final-horizon tolerance.
Adaptive retries and component events retain their existing kernel owners.
A caller interval below the adaptive floor is a requested horizon, so its
own accuracy retries use that smaller floor. The facade adds no separate
integrator, wall-clock budget or memory governor. `run` repeatedly calls the
same `advance` path, continuing any accepted prefix.

Initial samples are retained once during admission; the next sample time
persists across calls, and the final sample is published once at completion.
Repeated `run` or valid `advance` after completion changes nothing. A
cancelled or refused advance publishes no state, ledger, driver statistics
or sample change. Reports remain available for the accepted prefix, including
after a refusal. The CLI supplies its historical deterministic context to
this same facade, preserving its existing final output.

`time_s`, `duration_s`, `steps`, `is_finished`, and read-only `ledger` expose
accepted progress. `probe("element.coordinate")` uses the existing report
coordinates, including nested network fields; unknown or ambiguous names
refuse, while `None` matches a report's `null` for a stateless output before
the first step. `render_json` and `render_text` project the original report
formats. `SystemSceneError` retains the diagnostic code, message and exit
class without printing; cancellation has class 130. Native parity tests in
`tests/system_command.rs` compare whole and incremental mechanical, phase
and adaptive runs to the real CLI, exercise caller-owned cancellation and
source-domain refusal, and check input, probe and final-horizon limits.

`checkpoint()` returns the canonical v2 envelope bytes and the independently
retained 32-byte resume root. `resume_checkpoint(bytes, trusted_root)` restores
the accepted kernel state and ledger together with source-clock compensation,
driver work counters, the next sample time, the complete ordered sample history,
and adaptive attempts, norms and next-step suggestion. The scene image embeds
the existing `SystemImage` codec; it does not define a second physical-state
format. Exact source bytes bind prescribed boundary responses and solver/run
settings, prepared material reports bind retained sources, and the executable
content identity binds the implementation. The source label may differ.
Every driver and sample field is checked before the kernel's atomic restore;
rejected input leaves the whole report unchanged. The envelope and reconstructed
sample storage each have a 64 MiB cap. Components without native codecs refuse
checkpoint creation by name.

The CLI accepts `--until <time_s>` to pause at an absolute simulated horizon,
including zero, and `--checkpoint <new-file>` to save that accepted prefix.
The destination is created without overwriting an existing file; the file is
synced before its root is reported. JSON output adds
`checkpoint: {path, resume_root}`; text output prints the same path and root.
`--resume <file> --resume-root <hex>` resumes under the independently supplied
root and continues to the original scene duration, or a later `--until`.
Missing roots, changed scene/boundary contents, changed executables, corruption,
and horizons before the saved time or beyond the declared duration refuse.
A pause inside a proposed numerical interval adds a step boundary; continuation
matches the same accepted prefix and subsequent stepping schedule.
`--until` alone still cuts the step it falls in, so a run saved there and
resumed reports what a run that pauses there reports, and only with
`--whole-steps` does it report what a run with no pause reports. With that
flag (a usage error, exit 2, without `--until` or given twice) every interval
has the ceiling a run with no pause gives it, the scene's horizon: no step is
cut, the run stops at the end of the first accepted step that ends at or after
`--until`, the report's `time_s` is that time and the checkpoint is taken
there. A scene whose step is longer than `--until` stops at its first step
boundary. The claim is tested on four scenes and made for no other
(`a_scene_saved_at_a_whole_step_and_resumed_reports_what_a_run_with_no_pause_reports`):
`two_slabs.json` (a fixed step that does not divide the pause time),
`adaptive_oscillator.json`, `stribeck_block.json` (an owner that shortens
steps) and `bowed_mode.json`, each run with `--until 0.125 --whole-steps
--checkpoint`, stop at or after 0.125 s and less than one `step_s` past it,
`two_slabs.json` at 0.675 s after one step; a resume asked to stop at 0 s is
refused by that stop time; and each, resumed by another process, reports byte
for byte what the binary reports for the scene with no pause. Not tested: a
second `--whole-steps` save taken from a resumed run, and a pause time at
which a scene has already finished.
`tests/system_command/checkpoints.rs` exercises fixed and adaptive saves and
resumes through separate real CLI processes, full-report parity, foreign roots,
corruption, changed prescribed boundaries and preservation of existing files.
The same path covers authored latent-heat storage and temperature-dependent
layer conduction, and the material-card-backed body and conductor owners.
Their native codecs retain the original caloric or conductivity laws. Reopening
an unchanged scene against a changed material pack refuses the old checkpoint;
the pack's filename alone never establishes source identity. The same path
covers `examples/system/carreau_pipe.json`: `CarreauPipeComponent` stores no
state words, and its identity binds the authored law, shift, geometry and
solve controls.

Rigid and viscoelastic network scenes use their native fs-mbd codecs: exact
positions, quaternion components and both momenta for every body, together with
all six memory amplitudes of every Maxwell or equilibrium branch. Restoring
does not renormalize rotations or reconstruct memory from geometry. The
scene's temperature adapter supplies a stable identity of the complete original
Arrhenius or WLF declaration: model, coefficients, reference temperature and
both calibration bounds, even when the current factor is exactly one.
Checkpoint regressions cover damped pairs with split heat routes, projected
and anisotropic motion, preloaded Maxwell memory, self-heating damping and
self-heating Maxwell memory under both temperature models. They compare the
complete report after separate-process resume to the original accepted-prefix
continuation, including all sampled history and ledger accounts.

`slider` lowers to `fs_system::elements::Slider` through the kernel's
`add_on_line` tier, with positive constant `normal_n`, `static_coefficient`
and `kinetic_coefficient` (kinetic no greater than static). The scene's
initial `slip_m_s` is velocity at `a` minus velocity at `b`; admission
negates it for the kernel's incoming-port convention. Zero starts stuck.
The author must match this slip to the connected bodies' initial motion;
the lowering does not infer it. Reports expose physical `slip_m_s`,
`stuck` (numeric 1 or 0), force on `a` in N and last-step `heat_w`.
The heat port joins or routes to the existing thermal elements and sinks.

`velocity_source` takes a `velocity_m_s` waveform and lowers to
`FlowSource::publishing`: `p` sets the velocity and `span` publishes its
two endpoint values in the mover's sign. A slider's `prescribed_ends`
array selects `"a"` and/or `"b"` once each, adding `span_a`/`span_b`;
wire the source's `span` to the matching input with `signal`. A span may
instead be prescribed with `velocity_m_s`: that boundary evaluates the
waveform at the step's endpoints, while the power-port boundary uses its
negated mean. Both direct boundaries and `velocity_source` publish table
knots to the kernel's event negotiation. Every accelerating
prescribed end needs its span; an untold end is treated as held during
the step. A span on an end that answers the slider's force is refused by
the kernel. `adaptive` refuses a slider because it has no error account
for the discrete slip state.

G1/G3 binary tests in `tests/system_command.rs` check analytic hold,
break-away and catch motion, source-work and frictional-heat closure, a
thrown block arrested in either direction, oscillatory motion provided
through a source or direct endpoint boundaries, and input refusals.
`examples/system/friction_belt.json` is the file-driven slice. Friction
coefficients and normal force are authored constants, not resolved cards;
no geometric contact, impact or material-dependent tribology is claimed.
Switching steps retain the kernel's first-order limitation.

`friction_interface` lowers to `fs_tribo`'s `FrictionInterface` on the
kernel's `add_on_line` tier, with ports `a`, `b` (power) and `heat`. Its
`law` is the named rosin fit `"rosin_woodhouse_galluzzo_2025_eq13"` or an
object with one key naming a rung of `fs_tribo::FrictionLaw` and holding
its coefficients: `coulomb`, `velocity_dependent`, `stribeck`, `hyperbolic`
or `shifted_power`; the law's own `validate` refuses inconsistent
coefficients. `normal_n` is a constant normal force, `slip_m_s` the
initial slip in the slider's sign, and `solve` overrides the budgets of the
law's root search and of the interface's impulse and work closure. Every
rung offered is independent of temperature. The component owns stick,
slip at the law's traction for the step's mean slip, the arrest (the step
the stop falls in is shortened to end at it) and break-away; the lowering
evaluates no friction. A moving surface is a prescribed end or a
`velocity_source` joined to one; either is held over each step (the
interface has no span input), so an accelerating end advances in jumps. Reports expose `slip_m_s`, `stuck`,
the force on `a` and last-step `heat_w`. `adaptive` refuses it, as it
refuses a slider. Its state has fs-tribo's codec, bound to its law's rung
and coefficients, its normal force, its budgets and the ends it reads, so
`--checkpoint` saves it (tests under `hertz_patch`, below). Tests in
`tests/system_command.rs`: a Coulomb block
thrown at ±3 m/s stopping at the closed-form distance with 9 J in its
lining; a belt at constant speed, as the interface's prescribed end and
as a `velocity_source` joined to it, dragging a block until the
interface catches it in 200 whole steps, the belt's work equal to motion
plus heat;
Stribeck and rosin blocks stopping where Simpson's rule
on the law's (m/N)∫v/μ(v) dv puts them, with the error falling by the
predeclared factor when the step halves and the heat equal to the initial
kinetic energy; and twelve input refusals plus a missing law, all exit 3.
`examples/system/stribeck_block.json` is the file-driven Stribeck slice.
No claim: coefficients are authored or the one cited fit, not resolved
from material cards; no temperature dependence, contact geometry, normal
dynamics, wear or third body.

`sliding_interface` lowers to `fs_tribo`'s `SlidingInterface`, added as a
smooth Component whose map the kernel differences (it offers no tangent).
It takes the same `law` and `normal_n` as `friction_interface`. It is
driven at `slip_rate_m_s`, a constant rate [x, y] along the interface's two
tangent axes, at zero compliance, with no mechanical port. Its port `heat`
receives the interface temperature and returns the heat rate, and it joins
a heat capacity or heat node as a heater does. A signal output `traction`
gives the traction entering the interface on both axes. The work the
prescribed motion does is the interface's own account, as a prescribed
force's is: its stored change is the law's reversible storage less that
work, and the law's closure residual is its numerical loss. `solve` takes
the budgets of `friction_interface` except the impulse tolerance. Reports
expose `work_j`, `traction_x_n`, `traction_y_n` and last-step `heat_w`.
`adaptive` refuses it. Its state has fs-tribo's codec, bound to its law,
its normal force, its slip rate and its budgets, so `--checkpoint` saves
it (tests under `hertz_patch`, below).

Tests in `tests/system_command.rs`:
- A Coulomb interface at [0.2, 0] m/s and the cited rosin fit at
  [0, -0.05] m/s under 10 N, each heating a 2 J/K body. Traction is
  mu(|v|) N along the slip, and the body ends at T0 + mu N |v| t / C.
  The work equals the body's heat, and the stored total is 0.
- `examples/system/dragged_lining.json`, a Stribeck lining dragged at
  0.5 m/s under 40 N. Its heat warms a pad that loses heat through a wall.
  The pad follows the midpoint rule's closed recursion to 1e-10 K, and the
  pad's heat plus the wall's is the work.
- Seven input refusals, all exit 3.

No claim: the slip and normal force are constant and authored; there is no
contact geometry, normal dynamics, wear or third body, and the interface
moves nothing.

`hertz_patch` lowers to `fs_tribo`'s `HertzPatchInterface` on the kernel's
`add_on_line` tier, with a constant `HertzWrenchContact`: `normal_n`,
`radius_m`, `static_mu` and `kinetic_mu`, which the owner admits (static
at least kinetic). Its power port `wrench`, width 3, receives the motion of
side a against side b, `[v_x, v_y, radius_m w]` along the patch's two
tangent axes and about its normal, and returns minus the wrench on side a,
`[F_x, F_y, M / radius_m]`; its port `heat` joins a heat capacity or heat
node as a heater's does. The wrench is connected by a `power_map` of
members, `[[{port, matrix}, ...], flow_in_port]`: several effort-in ports
(a body's `force<i>` and `torque<i>`) onto the one flow-in port through
the kernel's `power_map_members`, the port receiving minus the sum of the
maps and each member the adjoint of its own. The maps are constant, fixed
at admission: the contact arm and axes are those of the start pose.
`motion_m_s` is the motion that map gives at the start, and a nonzero one
starts in the owner's kinetic phase; the lowering does not check it
against the bodies. `solve` takes the owner's tolerances, iteration counts
and effort ceilings (defaults in HELP). The owner steps on the line's
symmetric part and the component on the full line; a step in which the
slip or the spin would reverse is refused (`hertz_patch_reversal`), not
shortened. Reports expose the motion the last step ended with
(`slip_x_m_s`, `slip_y_m_s`, `spin_speed_m_s`), `owner_steps`, the wrench
on side a (`force_x_n`, `force_y_n`, `spin_moment_nm`) and last-step
`heat_w`. `adaptive` refuses it. Its state has fs-tribo's codec, bound to
its four parameters and the owner's budgets, so `--checkpoint` saves it.

Checkpoints of the three friction kinds (`friction_interface`,
`sliding_interface`, `hertz_patch`). fs-tribo's interfaces are built over
a closure that returns the law at a temperature, and have a codec only
when their caller names that closure. The lowering names it with the law's
own identity: the rung's model id and coefficients, or the patch's four
parameters. That is all the closure's result depends on here, because no
law offered depends on temperature or on a card. Tests in
`tests/system_command/checkpoints.rs` (claims written before the first
run): each of `dragged_lining.json`, `spun_puck.json` and
`stribeck_block.json`, saved at 0.125 s and resumed by another process,
reports byte for byte what one process reports that pauses at 0.125 s and
goes on. The pause is itself a step boundary, so this is not the report of
a run with no pause. Their checkpoints are refused by the same scene with
another coefficient, another normal force, another slip rate
(`dragged_lining.json`) or another solve budget (nine changed scenes; that
rungs at the same coefficients differ is fs-tribo's test, not one here).
`bowed_mode.json`, a
friction interface beside a `modal_structure`, is saved and resumed the
same way now that the structure has a codec (under `modal_structure`,
below). Every example scene is saved and resumed by a test of
`tests/system_command/checkpoints.rs`: 28 by `checkpoint_continuation`, at a
pause that cuts a step, and the rest by
`every_other_example_saved_at_a_whole_step_and_resumed_reports_what_its_plain_run_reports`.
That test reads the directory, runs each scene not named in its list with
`--until T --whole-steps --checkpoint` (T is 0.125 s, or half the duration
of a scene shorter than 0.25 s) and resumes it in another process to the
bytes of the binary's report with no pause; it saved 15 scenes when it was
written, and a scene added to the directory is saved by it. No example is
refused a checkpoint: a whole-step save of each of the 43, run with the dev
binary when `gas_cavity` got its codec, wrote 43 files. (This paragraph said
since 348d828a3b that `thermal_timeline` was the one kind left with none.
That was wrong: `gas_cavity` had none either, and no run of every example
stood behind the sentence.) An element whose owner has no codec is still
refused by its name, with exit 4 and no file. No example has one now, so no
test here shows it: the kernel's refusal by a node's name is tested in
fs-system (a thermal timeline and a port-Hamiltonian owner with no codec).
Each of the 71 kind names is the kind of an element of some example:
`hydraulic_accumulator.json`, `rlc_loop.json` and `torsion_pendulum.json` use
the four that had none when this test came (`accumulator` and `flow_source`,
`capacitor`, `torsion_spring`), and `battery_discharge.json`,
`transformer_coupled_loops.json` and `motor_drive_buck.json` the three added
later with none (`battery`, `kirchhoff_circuit`, `motor_drive`);
`engine_one_cylinder.json` came with `engine_cylinder`, and
`synchronous_drive_gears.json` with `synchronous_drive` and `gear_pair`, and
`wound_field_motor.json` with `wound_field_machine`, and
`predictive_speed_limit.json` with `predictive_controller`, and
`robust_stirrer.json` with `robust_controller`; the tests
of those three kinds named in the README run the example files. A unit test of `src/system_command.rs`,
`every_kind_is_the_kind_of_an_element_of_some_example_scene`, reads the
directory and fails, naming the kinds, when a name of the table is the kind
of no element. So each kind is saved and resumed by a test here, in the form
its example gives it. A streaming gas cavity uses the native variable-inventory
codec, retaining accepted mass, composition and its complete original source
catalog. An implicit thermal timeline is not lowered by this command.

Tests in `tests/system_command.rs`:
- A 2 kg puck on a 1 cm patch under 10 N, sliding from 1 m/s without
  spin, and spinning from 20 rad/s without sliding, its heat into a 2 J/K
  table. The slide is resisted by mu N and the spin by mu N a 3 pi / 16,
  so after 0.5 s the puck's speed, distance, spin and the table's
  temperature are the closed forms to 1e-9, in one owner step a step.
- `examples/system/spun_puck.json`, a puck sliding at 2 m/s and spinning at
  100 rad/s on a 1 cm patch. At the last step's mean motion, the force and
  moment equal a polar quadrature of local Coulomb friction over the Hertz
  pressure to 1e-3 of mu N and of mu N a 3 pi / 16, both below those
  values, and the puck's lost kinetic energy is the ice's heat to 1e-9 J.
- Nine admission refusals, all exit 3, and a puck that would stop inside
  the run, refused in Propose (exit 4, `hertz_patch_reversal`).

No claim: the normal load, radius and coefficients are constant and
authored; there is no normal contact law, rolling, partial slip, elastic
shear memory, wear or third body; the maps keep the start pose's arms; an
arrest or reversal is refused, not located.

`modal_structure` lowers to `fs_nlmodal::component::ModalStructure`, added
with its tangent. The scene authors `modes`, each a `frequency_hz`, a
viscous `damping_ratio` and an optional start (`displacement`, `velocity`)
in mass-normalized modal coordinates, and `attachments`, each a `domain`
and rows of mode-shape `weights`, one weight per mode, giving one power port
of that many rows. `sample_rate_hz` is the owner's clock: the owner admits
only modes below 0.9 of its Nyquist frequency, and steps of any length are
exact for the effort held over them. The structure always tells the end of
each attachment's flow, `<id>.end`. The safety ceilings are the owner's
audible reference budget. Reports expose every mode's displacement and
velocity, each attachment row's flow at the end of the last step, and
last-step `heat_w`. Under `adaptive` its whole state is one error account,
`energy_norm_sqrt_j`. Its state has fs-nlmodal's
codec, the modal coordinates bound to the owner's clock, budget, modes and
damping rates and to the attachments' widths and weights, so
`--checkpoint` saves it. Tests in `tests/system_command/checkpoints.rs`
(claims written before the first run): `bowed_mode.json`, saved at 0.125 s
and resumed by another process, reports byte for byte what one process
reports that pauses at 0.125 s and goes on; its checkpoint is refused by
the same scene with another frequency or damping of its mode or another
weight of its attachment. Tests in
`tests/system_command.rs`: one 5 Hz mode seen at its tip as 2 kg, pushed
by a constant 1 N, against the closed-form damped step response, with the
force's work equal to the modal energy plus the owner's heat; three struck
bar modes ringing down as their closed forms, the strike point's flow equal
to the weighted modal velocities and the lost energy in the case; one
undamped mode bowed through a `friction_interface` that reads the end of
its flow (`reads_ends`), against the closed forms for a bow too fast to be
caught and for a slow one caught at `sin w t1 = V w / Fk`
(`examples/system/bowed_mode.json`). Stuck, the interface's effort is held
over each step and the contact's flow is the bow's at both ends of it, so
a step of length `s` moves the mode `2 V tan(w s / 2) / w`, not `V s`; the
test follows that step by step (2.2e-7 m past the continuous ride after
0.17 s of 1 ms steps, falling as the step squared), and the held force's
work on the gap is the interface's numerical loss (-3.4e-7 J of the bow's
0.037 J). Eight refusals, all exit 3.

In place of `modes`, a `modal_structure` may give a `network`: a lumped
network's symmetric `stiffness` and positive definite `mass` over its 1 to
256 degrees of freedom, and optional Rayleigh damping `rayleigh: [a, b]`,
`C = a M + b K`. fs-nlmodal's `LoadedModalBasis::from_pencil` solves the
pencil (fs-modal's dense solve), and `rayleigh_structure` runs each mode at
its own ratio `(a + b w^2) / (2 w)`, which is exact because the basis
diagonalizes Rayleigh damping. An attachment's rows then weight the degrees
of freedom, and `start: {displacement, velocity}`, one entry per degree of
freedom, is carried to the modes (`Phi^T M x`). fs-cli parses and nothing
more. Tests in `tests/system_command/modal_network.rs` use the chain
wall - 400 N/m - 1 kg - 200 N/m - 0.5 kg, whose modes (`w^2` = 200 and 800)
are solved by hand:
- released from a 0.01 m stretch at the tip, the tip's and root's velocities
  match the modal superposition to 1e-11 m/s, and the modes hold the
  stretch's 0.01 J;
- under Rayleigh damping, the tip matches each mode's damped closed form, and
  what the modes lost is the case's heat;
- under a held 1 N tip force from rest, the tip matches the exact response,
  while the same chain built from the kernel's mass and spring elements
  differs at second order in the step;
- ten refusals, all exit 3, including a free body (the stiffness does not
  hold every degree of freedom) and a `start` given beside `modes`.

No claim: modes, damping and weights are authored, or solved from an authored
stiffness and mass with Rayleigh damping; nothing is solved from geometry or
resolved from material cards; the structure is linear (no quartic term) and
its observer transfers are not used; the report gives modal coordinates and
the attachments' flows, not each degree of freedom's position.

`contact_interface` lowers to `fs_dcontact::component::ContactInterface` on
the kernel's `add_on_line` tier, with power ports `a` and `b`. The scene
authors one power law `R = stiffness [x - gap_m]_+^exponent` on the closure
`x`, the displacement of end `a` towards end `b` (`x' = v_a - v_b`, so a
mass joined at `a` closes it moving the negative way), and its start
`closure_m`; fs-dcontact admits it as a one-point `Obstacle` (exponent at
least 1, stiffness non-negative). `solve` gives the reaction search's
ceilings `maximum_force_n` and `maximum_penetration_m` (required) and
optionally `max_iterations` (1 to 128, default 100) and the residual
tolerances (default 1e-9 N and 1e-12). The owner steps the reaction as the
secant of the law's potential over the step's move and settles it on the
load line by bisection; the lowering evaluates no law. Optional
`internal_loss_s_per_m` authors the native Hunt–Crossley coefficient
chi [s/m], finite and nonnegative. Its default is zero, retaining the
original elastic ports and arithmetic. A positive value adds the owner's
`heat` port, which must be connected to a thermal receiver or prescribed
at a positive temperature. The owner exports its native nonnegative
mechanical loss as heat, including its no-attraction release cap; the CLI
adds no damping formula or fitted restitution. Beside a neighbour
that tells the end of its flow, such as a `modal_structure`, the end named
in `reads_ends` reads it. Reports expose `closure_m` and the last step's
`reaction_n`. `adaptive` refuses it. Its state has fs-dcontact's codec,
the closure and the reaction bound to the obstacle (stiffness, exponent,
gap, weight and its provenance, which names the scene element), the solve
budgets and the ends it reads, so `--checkpoint` saves it. Tests in
`tests/system_command/checkpoints.rs` (claims written before the first
run): `struck_mode.json`, which lasts 0.002 s, saved at 0.001 s and
resumed by another process, reports byte for byte what one process reports
that pauses at 0.001 s and goes on; its checkpoint is refused by the same
scene with another exponent, stiffness, gap or penetration budget of its
contact.

In `frankensim.system.v1`, specify the elastic `stiffness` by a point
on the curve, such as `{"force":"5 N","penetration":"0.25 mm"}`. Lowering
divides force by positive penetration raised to the dimensionless
`exponent`. Only exponent 1 also accepts a direct N/m quantity. The
lengths `gap` and `closure`, inverse speed `internal_loss` and the
`solve` fields `maximum_force`, `maximum_penetration` and
`force_absolute_tolerance` carry units. See
`examples/system/electric_fingertip.json` for two pulses driving a pad
against a separate mass through this contact.

Tests in `tests/system_command/contact.rs`:
- A 10 g mass at 2 m/s onto a Hertz wall (`K = 4/3 E* sqrt(R)`, E* = 0.8
  GPa, R = 3 mm, as in fs-dcontact's component tests), 400 steps over the
  closed-form contact time: it leaves at the speed it came with, to the
  settled reactions' defect, and its deepest closure lies within the
  half-step sampling bound below the closed-form depth, never above it.
- `examples/system/struck_mode.json`, a 10 g stick at 2 m/s striking one
  undamped 200 Hz mode seen as 50 g through that contact, which reads the
  mode's end: the stick comes back, and the stick's, the mode's and the
  contact's energies hold the stick's 0.02 J to the defect per contact plus
  8 ulps a step; the ledger residual within the same bound.
- Eight refusals, all exit 3: a sub-linear exponent, a negative stiffness,
  a missing `solve`, a missing ceiling, 200 iterations, a relative
  tolerance of 1.5, an unknown end and an unsupported field.

The dissipative example `examples/system/lossy_impact.json` joins a mass,
one normal contact and one heat capacity. Focused scene regressions check
that rebound kinetic energy plus measured thermal storage equals the
opening kinetic energy, replay an in-contact checkpoint, reject a changed
loss coefficient on resume, and retain byte-identical zero-loss behavior.

No claim: one contact point on one closure, authored law and stiffness (no
contact geometry or material card), no calibrated restitution, and no
event at touch: a step that enters or leaves contact is not shortened.

`conduction_body` lowers to `fs_conduction::component::ConductionBody`, the
owner's backward-Euler finite-element body, with one heat port per named box
face. The scene authors the box `box_m` = [Lx, Ly, Lz] meshed by
`fs_conduction::fixtures::box_grid` as `cells` = [nx, ny, nz] cells of six
tetrahedra (1 to 64 a side, at most 4096 in all), one declared
`conductivity_w_m_k` and `volumetric_heat_capacity_j_m3_k`, the uniform
start `temperature_k`, and `ports`, distinct faces among `x_min`, `x_max`,
`y_min`, `y_max`, `z_min` and `z_max`; the faces not named are insulated.
`solve` gives the owner's per-step `energy_tolerance_j` (required) and
optionally its Krylov `tolerance` (in (0, 1), default 1e-12),
`max_iterations` (1 to 100000, default 20000) and `restart` (1 to 1000,
default 60). Each port takes the heat rate into the body as a uniform flux
over its face and returns the face's area-mean end temperature; the owner
steps the field and the lowering evaluates no conduction. The mesh, boundary
and material live as long as the process. Reports expose each port's
`<face>.temperature_k` (the last step's) and the field's
`min_temperature_k` and `max_temperature_k`. Under `adaptive` its whole
field is one error account, `temperature_k`, or `specific_enthalpy_j_kg`
for a body whose state is specific enthalpy. Its
state has fs-conduction's codec, the nodal field bound to the mesh, the
conductivity, the heat capacity, the ports and the step policy, so a scene
with conduction bodies is saved by `--checkpoint` and resumed. Tests in
`tests/system_command/checkpoints.rs`: each of `two_slabs.json`,
`two_slabs_trace.json`, `two_slabs_mapped.json`,
`steel316_heated_bar.json`, `steel316_blocks_trace.json`,
`steel316_enthalpy_bar.json`, `two_blocks_atkins.json` and
`two_blocks_atkins_following.json`, saved at 0.125 s and resumed by
another process, reports byte for byte what one process reports that
pauses at 0.125 s and goes on (the pause is itself a step boundary, so
this is not the report of a run with no pause; this sentence first called
it the uninterrupted run's, which was wrong: `two_slabs.json` takes 32
steps with no pause and 33 saved and resumed, and 23 report values
differ); the checkpoint of `two_slabs_trace.json` is refused by that scene
with another conductivity, grid, heat capacity, Krylov tolerance or
contact resistance, and the read-once Atkins example's by the example that
follows its card.

Tests in `tests/system_command/conduction.rs`:
- `examples/system/two_slabs.json`, fs-conduction tests/conduction_pair.rs's
  case from a scene: two 30 x 20 x 20 mm slabs at 400 K and 300 K (k = 15,
  rho c = 3.6e6) through a 0.5 W/K wall (Bi = 5) to t* = 0.1 L^2 / alpha, on
  4 and 8 cells along each slab with the step t* / (2 n^2). The energy that
  crossed the wall, summed from its rate, converges to the plane-wall series
  at order at least 1.8; the pair's stored change and the ledger residual
  stay within 1e-9 of the pair's energy; the wall's last rate is its
  conductance times the faces' reported temperatures to 1e-9.
- The example through the binary: both faces between 300 K and 400 K, the
  hot one above, a positive wall rate, and the no-claim sentence.
- Twelve refusals, all exit 3: an unknown face, a face named twice, no
  ports, a fractional cell count, 8192 cells, a two-number box, a negative
  heat capacity, a missing `solve`, a missing `energy_tolerance_j`, a
  tolerance of 1.5, a restart of 0 and an unsupported field.

No claim: the entropy generated inside a body is reported as zero, so the
scene's entropy totals are a lower bound; one material, no internal source,
no temperature-dependent conductivity but a scene material's (below), no
mesh but the box grid, a uniform flux over each whole face under `ports`,
and no radiation.

A `conduction_body` may also name faces under `traces`. A trace is the
owner's `PatchPort::Trace`: a field heat port with one integrated heat load
in and one end temperature out for every vertex of the face. A face is
under `ports` or under `traces`, never both, and a body needs at least one
of either. Reports expose each trace's `<face>.min_temperature_k` and
`<face>.max_temperature_k`.

`trace_contact` joins two traces of two conduction bodies. It lowers to
`ConductionBody::matching_contact`, or to `mapped_contact` when the scene
gives `mapped`, and then to `fs_system::elements::ConductanceMatrix`; the
lowering computes no heat. The scene authors `between` = [`body.face`,
`body.face`], two traces of two different bodies; `offset_m`, the second
body's origin in the first's frame; `resistance_m2_k_w`, one positive
area-specific resistance for the whole patch; and `source`, a nonempty
sentence saying where that number comes from. The resistance is the
caller's declaration: it reaches the owner through a card assembled in
place whose provenance reads "caller-declared system-scene contact", as
the cooling network's declared contacts do, and no material or interface
pack is read. `mapped` gives all four budgets of the owner's common
refinement, none with a default here: `plane_tolerance_m`,
`coverage_relative_tolerance`, `max_pair_tests` and `max_overlap_triangles`
(whole numbers from 1 to 1e9). Without `mapped` the two faces must have the
same points and triangles. Every geometric refusal is the owner's own; to
the matching contact's the scene adds that `mapped` joins faces that do
not match.

The bodies a contact names are built before the kernel takes any element,
because the contact is computed from both; every other element is built
where the scene lists it, so a scene with no contact is lowered as before.
The element has ports `a` and `b`. A `join` of `a` must be with the first
trace of `between` alone and a `join` of `b` with the second: any other
join of them is refused, since another trace, even of the same width, has
other points. A node's start temperature seeds every point of a trace it
is joined to. Reports expose `heat_rate_w` (from `a` to `b` over the last
step), `conductance_w_k` (the sum over the interface points),
`resistance_m2_k_w` and `interface_points`; the JSON report repeats the
declaration in the element's `declared` member (`between`,
`resistance_m2_k_w`, `source`) and the text report lists it under "Contact
resistances (declared in the scene, not measured)".

Tests in `tests/system_command/conduction.rs`:
- `examples/system/two_slabs_trace.json` (equal 2 x 2 cross grids, the
  matching contact) and `examples/system/two_slabs_mapped.json` (2 x 2
  against 3 x 3, the common refinement), the two slabs of `two_slabs.json`
  through 8e-4 m^2 K/W, on 4 and 8 cells along each slab with the step
  t* / (2 n^2). The reference is fs-conduction's own contact between the
  slabs on one mesh, built in the test as fs-conduction
  tests/conduction_pair.rs builds it. Claims declared before the first
  run: the energy that crossed the contact, summed from its rate, within
  1e-9 J; the least and greatest temperature of each slab and of each
  contact face within 1e-9 K; the pair's stored change and the ledger
  residual within 1e-9 of the pair's energy. First run, scene minus owner
  for n = 4 and 8: matching -2.274e-13 J and -3.411e-13 J with the largest
  temperature difference 2.274e-13 K and 5.684e-14 K; mapped +3.411e-13 J
  and +5.684e-13 J with 2.842e-13 K and 5.684e-14 K.
- Both examples through the binary: exit 0, a positive rate, 24 and 144
  interface points whose conductances sum to 0.5 W/K within 1e-12, the
  declared resistance and its source in both reports.
- Fifteen refusals, all exit 3: a face under both `ports` and `traces`;
  `between` naming a mean port, an element that does not exist, one body
  twice, an element that is not a conduction body, or one end only; `b`
  joined to another trace of its body; traces a slab apart with and
  without `mapped`; faces that do not match without `mapped`; a refinement
  budget of 0 and a missing one; a negative resistance; a missing
  `source`; an unsupported field.

A `trace_contact` may take its resistance from an interface card in place
of `resistance_m2_k_w` and `source`: `pack`, the path of a compiled
interface pack relative to the scene, `state`, the point the card is read
at, and optionally `selection` (`single-claim-only` unless given). They are
read as a solid's are: `read_pack` with the same byte budget,
`NormalizedInterfacePack::from_bytes`, `state_point`, then
`InterfaceResistance::from_card`, and from there the lowering is the one
above. A contact has exactly one of the two sources; both, or neither, is
refused. Every refusal about the card (a state outside its validity, a
missing axis, no claim or several) is matdb's own through the owner. The
card is read once, before the first step. The JSON report's `card` member
replaces `declared`: `between`, the resolved `resistance_m2_k_w`,
`pack_id`, `pack_hash`, `pack_bytes_hash`, `card_hash`,
`resistance_receipt_hash`, `selected_claim` and `state`. The text report
lists the contact under "Contact resistances from interface cards".

Tests in `tests/system_command/conduction.rs`, on
`examples/system/two_blocks_atkins.json` (two blocks with declared
aluminium-like properties through the Atkins 1964 bare 6061-T6 joint,
whose pack `examples/system/atkins1964/` holds, compiled from
`data/matdb/seed-v1/atkins-1964-al6061t6-lathe-0p30um-vacuum-interface`):
- The compiled card has one resistance claim, interpolated `LinearInside`,
  whose knots are the table the source's `interface.tsv` prints. Claims
  declared before the first run: at 313 kPa and at 1123 kPa the reported
  resistance is the printed one, and midway between 70 kPa and 313 kPa it
  is the mean of the two printed ones, each within 1e-12 relative; the
  reported conductance is the face area over it within 1e-12.
- The card-backed run against the same scene with the printed 3.1606e-4
  m^2 K/W typed in: the energy crossed within 1e-9 J and the eight least
  and greatest temperatures within 1e-9 K.
- The example through the binary: exit 0, the `card` member and the text
  line, and no `declared` member.
- Eight refusals, all exit 3: both sources; neither; 50 kPa, below the
  card's 70 kPa; 350 K, above its 305.85 K; no pressure in the state; a
  pack file that is absent; a material pack where an interface pack is
  needed; an unknown selection.

A card-backed `trace_contact` follows its card when it names, under
`follows`, the card coordinates that take the temperatures of its two
traces: one name for a coordinate that takes their mean at each interface
point (the owner's `TemperatureContactCoordinates::Mean`), or two names,
the first trace's and the second's (`TwoSided`), in the order of
`between`. The scene binds fs-conduction's `TraceResistanceLaw` to the
card with `state` as its reference point and the same `selection`, builds
the contact at the law's reference resistance as above, and gives the law
to the kernel's element (`ConductanceMatrix::following`), with a guard row
at every pair of trace points that face each other (`guarded_at` over the
owner's `TraceContact.facing`: every point of a matching contact, none of
a mapped one). The card is then asked at every interface point in every
proposal of every step, at the temperatures the traces have there; the
claim selected at `state` stays pinned and every other coordinate stays as
declared. A state the card has no answer for refuses the step (exit 4),
with matdb's reason inside the kernel's `component ... refused in Propose`
text, and the scene does not move. Refused before any step, exit 3:
`follows` beside a declared number; a form that is neither a name nor two
names; coordinates the owner cannot follow (its reference check: distinct
names, each with a positive absolute temperature in `state`; a plain
coordinate must be named `T`); and a claim the law does not carry (a
surface over a temperature coordinate). The JSON report's `card` member
ends with `follows`, the names; the element's values gain
`min_resistance_m2_k_w` and `max_resistance_m2_k_w`, the least and the
greatest resistance the card gives over the interface points at the
temperatures the last step ended with, while `resistance_m2_k_w` and
`conductance_w_k` stay the card's at the declared state. The text report
lists the contact under "Contact resistances that follow an interface
card". Without `follows` a contact is read once as before, and its
element and report are unchanged.

Tests in `tests/system_command/conduction.rs`:
- A card authored for the test and named as authored, not measured: the
  resistance 1.4e-3 m^2 K/W at a mean of 280 K, 8e-4 at 345 K and 5e-4 at
  430 K, linear between and with no answer outside, compiled in the test
  into a pack beside the scene. The trace examples' slabs, a from 380 K
  and b, with half the heat capacity, from 300 K, 12 steps of 1.8 s, the
  card declared at 320 K and followed. The reference is fs-conduction's
  own temperature contact from the same card on one mesh
  (`TemperatureContact::new_pointwise`, and `new_nonmatching` with slab b
  3 x 3 across and the contact mapped), stepped by
  `advance_capacity_newton`. Claims declared before the first run: the
  energy crossed within 1e-7 J of what slab a lost there and the eight
  least and greatest temperatures within 1e-7 K; the same scene with the
  card read once at least 0.1 K away; the declared resistance the card's
  at 320 K by hand to 1e-12, and the least and greatest over the points
  inside the bracket the two faces' reported temperatures give by hand.
  Measured, matching then mapped: 4.0e-11 J of 341.47 J and 1.2e-11 K;
  3.4e-11 J of 341.65 J and 1.7e-13 K. Read once, the scenes cross
  309.38 J and 309.52 J and lie 2.86 K and 2.87 K away. The declared
  resistance is 1.0308e-3 m^2 K/W; over the points it runs from 7.959e-4
  to 8.064e-4 (by hand between 7.948e-4 and 8.091e-4) and from 7.959e-4 to
  8.062e-4 (between 7.952e-4 and 8.078e-4).
- `examples/system/two_blocks_atkins_following.json`, the Atkins example
  plus `follows`: the energy crossed within 1e-9 J and the eight
  temperatures within 1e-9 K of the read-once example, and both reported
  resistances the declared one to 1e-12, since that card's resistance does
  not vary with temperature inside its span (measured: both cross
  19.38780491768713 J, the differences are 0 J and 0 K, and the three
  resistances are 3.1606e-4 m^2 K/W). With block a from 330 K the faces'
  mean is 310 K, above the card's 305.85 K: the first
  step is refused, exit 4, with matdb's text, and the scene's report is
  unchanged. The example through the binary: `follows` in the `card`
  member, the two values, the text heading and the no-claim sentence.
- Seven refusals, all exit 3: `follows` a number; one name in a list; the
  same name twice; a coordinate the state lacks; the pressure coordinate;
  `follows` beside a declared number; a surface over two temperatures.

No claim for a trace contact: one resistance for the whole patch with no
per-face map. A declared one is not measured and depends on nothing. A
card's is read once at the declared state: it follows neither the faces'
temperatures nor any pressure field, the card's uncertainty is not
propagated, and nothing checks that the two bodies are the card's two
surfaces (a body's material, when it names one, is not compared with the
card's). A contact that follows its card follows the traces' temperatures
alone, through a constant scalar or a linear curve; a surface over a
temperature coordinate is refused. No scene steps the two-name form: the
owner's reference check (`admit_reference`) admits a plain coordinate only
when it is named `T`, so two sides need a card whose coordinates carry a
temperature quantity, and no test authors one; what is tested of that form
is that it is parsed and that the owner refuses one name given twice. The
card is asked again in every proposal with no cache, and no time is
claimed for it. No committed card's contact resistance varies with
temperature, so the only moving resistance shown is the authored one of
the tests. The contact generates
entropy where the heat crosses and the ledger books the nodal sum at its
ports; no order is claimed for the gap between the two. The reference is
compared in the energy crossed and in eight least and greatest
temperatures a rung, not vertex by vertex: a scene reports no field.
Under `adaptive` each body of a trace scene has its own account, and the
contact, which holds no state, needs none.

Every report's no-claim sentence lists what the scene has none of: "no
material-card resolution, contact, friction, phase change or step-size
error control". The list follows the scene. A `contact_interface` takes
"contact" off it, and "impact" where a friction element had put that
there. A `trace_contact` makes the entry "mechanical contact", unless a
contact interface has taken contact off; a card-backed one makes the first
entry "no material-card resolution except a trace contact's interface
card". A scene with neither kind prints the sentence as before.
`a_scene_with_a_contact_or_a_card_does_not_say_it_has_none` reads the
sentence, in the text and the JSON report, of `two_slabs.json` and
`heated_body.json` (unchanged), the three trace examples,
`struck_mode.json`, and the trace example with the struck mode's elements
beside its slabs. The `adaptive` sentence lists "contact, friction or phase
change"; a trace contact makes that "mechanical contact" there too, and the
same test reads the whole sentence of the trace example under `adaptive`.
`adaptive` refuses a contact interface, so its sentence meets none.

A `conduction_body` may take its conductivity from a card in place of
`conductivity_w_m_k`: `material` names a material of the scene's
`materials` section whose declaration has a `conductivity_property`. The
body takes the `ConductivityCurve` that section prepared, the card's k(T)
over the material's declared span, as `ConductivityTable::declared_curve`
on the same knots. The start temperature must lie in the span. A curve
that varies puts the body behind its ports with
`ConductionBody::temperature_dependent`, so every step is the owner's
`advance_nonlinear` under `newton`: `max_iterations` (1 to 1000, default
32), `residual_rtol` and `residual_atol_j` (defaults 1e-10 and 1e-10 J),
which the owner validates. A step that leaves the curve is the owner's
refusal, and the scene does not move. A flat curve steps on the linear path
and refuses `newton`, as a declared conductivity does. The heat capacity
stays `volumetric_heat_capacity_j_m3_k`, a declared constant: the owner
holds it fixed, and the card's Cp(T) and density are not used (a body that
omits it takes them, below). Its ports
and traces are any body's, so a `trace_contact` joins its traces as it
joins those of a body with a declared conductivity. Its element records
the material, so the report's `material_bindings` and the text
"<element> <- <material>" line name it, and the no-claim sentence says
the body takes only k(T) and lists
temperature-dependent heat capacity as absent.

Tests in `tests/system_command/conduction.rs`, on
`examples/system/steel316_heated_bar.json`: a 40 x 20 x 20 mm bar of the
NASA/TP-2010-216435 316 stainless card (pack `examples/system/steel316/`,
compiled from `data/matdb/seed-v1/stainless-316-nasa-tp216435`; k = 12.99,
13.46 and 15.14 W/m K at 273, 300 and 400 K) from 290 K, 20 W into `x_min`
for 60 s in steps of 2 s. Claims declared before the first run:
- The compiled card's conductivity claim is the table the source's
  `properties.tsv` prints. The scene's field's least and greatest
  temperature equal, bit for bit after each of the 30 steps,
  fs-conduction's `advance_nonlinear` on the same box with that printed
  table, the owner's default Newton policy and the heat rate as a uniform
  flux over x_min. The 1200 J put in is stored and the ledger closes, each
  within 1e-9 of the bar's start energy. The hot end passes the 300 K knot
  and stays below 400 K.
- The example through the binary: exit 0, the binding, the conductivity's
  source receipt, and the no-claim sentence; a scene with the bar beside
  the card example's blocks says its source resolution covers the pure-phase
  thermal laws and the trace contact's interface card.
- Refusals, by name: `material` beside `conductivity_w_m_k`; an unknown
  material; a material without a conductivity; a start at 250 K, below the
  curve; an unknown `newton` field, a budget of 0
  and a relative tolerance of 2 (the owner's refusal); `newton` on a
  declared conductivity (exit 3). 2000 W, which would carry the end past
  400 K in the first step, is refused at that step (`LineSearchFailed`,
  exit 4) and the scene's report is unchanged.

No claim for a body with a material's conductivity: only k(T) comes from
the card, at the material's fixed declared context and with its nominal
values (the card's uncertainty is not propagated); the heat capacity is a
declared constant, here the table's 300 K values; the card is generic 316
with no product form or heat treatment; no card-backed contact and no
radiation with such a body is tested.

Two bodies of that material trace to trace, on
`examples/system/steel316_blocks_trace.json`: the slabs and declared
8e-4 m^2 K/W contact of `two_slabs_trace.json`, each slab of the card's
k(T) with the bar's declared heat capacity, from 390 K and 290 K for
21.6 s. The reference is fs-conduction's own contact between the slabs on
one mesh with the source's printed table, stepped by `advance_nonlinear`
with the contact under the owner's default Newton policy and the scene's
step and budgets; and the same with slab b 3 x 3 across and the contact
mapped, against the owner's non-matching contact. Claims declared before
the first run, on 4 and 8 cells along each slab: the energy that crossed
the contact within 1e-6 J and the least and greatest temperature of each
slab and of each contact face within 1e-6 K of the owner's, since both
sides stop each Newton solve at 1e-10 J plus 1e-10 of the step's first
residual; the pair's stored energy and the ledger closed to 1e-9 of what
the pair holds. The example through the binary reports the declared
resistance, its 24 interface points and their 0.5 W/K.

The first run started slab b at 300 K, a knot of the printed table, and
the scene refused its first step: the step the kernel solves through the
contact asks the body for its tangent, and the owner refuses a tangent
where all four vertices of an element sit on a knot (k(T) has no two-sided
slope there); it refused slab b's. The owner alone steps that field. The example now starts slab b at 290 K, and
`a_card_material_slab_started_on_a_knot_of_its_table_is_refused_in_a_contact`
keeps the 300 K start: refused at the first step (exit 4, "no unique
two-sided derivative"), the report unchanged. Not covered: a body with a
material's conductivity whose element sits wholly on a knot, or on an end
of the curve, in a scene whose kernel solves a loop through it. A scene
that solves no loop through the body (the heated bar's plan has no block
solved by interface iteration) asks it for no tangent.

A `conduction_body` that names a `material` and omits
`volumetric_heat_capacity_j_m3_k` takes its heat capacity and density from
the card as well, and lowers to `fs_conduction::component::EnthalpyBody`.
The materials section keeps the card it read with its keys, context, span,
phase and enthalpy datum, and fs-conduction prepares the paired material
from them (`MaterialEnthalpyTransport::from_isotropic_card_exact`): the
chart integrated from the card's Cp(T) and density over the span, the
card's k(T) as isotropic conduction, and the density read once at the
body's `reference_temperature_k`, which fixes each node's mass for the run.
`reference_temperature_k` is required for such a body and refused beside a
declared heat capacity; the owner refuses one off the span. The material
needs a `conductivity_property`. `prepare_uniform` puts the owner on the
box with the mesh's own counts as its budget. The state is the nodal
specific enthalpy, starting at the chart's enthalpy of `temperature_k`
(`ResolvedHeatCapacityCurve::state_at_temperature`, refused off the
chart). Every step is the owner's `advance` under `newton`'s update budget
and residual gates (by default 32, 1e-10 relative and 1e-10 J), the rest of
fs-solver's default Newton-Krylov policy, and `solve`'s energy gate; `solve`'s
Krylov `tolerance`, `max_iterations` and `restart` are the policy of the
tangent's transpose solves. A `trace_contact` that names such a body is
refused: fs-conduction's contacts join bodies of declared heat capacity.
Reports read the field's least and greatest temperature through the card's
chart (`temperature_at_specific_enthalpy`, the owner's own reading of its
state) and add `reference_density_kg_m3`. The no-claim sentence then names
the card's Cp(T) and density beside the declared heat capacity, and no
longer lists temperature-dependent heat capacity as absent.

Tests in `tests/system_command/conduction.rs`, on
`examples/system/steel316_enthalpy_bar.json`: the heated bar with no
declared heat capacity, its mass fixed at 290 K. The reference is
fs-conduction's paired material prepared from the same pack's card with the
scene's keys, context and span, and its enthalpy owner on the same box
stepped by `advance` under the heat rate as a uniform flux over x_min.
Claims declared before the first run:
- The compiled card's Cp and density claims are the tables the source's
  `properties.tsv` prints. The field's least and greatest temperature equal
  the owner's bit for bit after each of the 30 steps. The reported density
  is the owner's to the bit and the printed table's at 290 K to 1e-12. The
  1200 J put in is stored and the ledger closes, each within 1e-6 J. The hot
  end passes the 300 K knot and stays below 400 K. Run (t502): after the
  30th step the bar spans 293.2467457212074 .. 351.2864304162582 K and
  x_min reads 349.7569225926739 K; the density is 7965.1696296296295
  kg/m^3, the printed table's at 290 K; 1199.9999999964618 J of the 1200 J
  is stored, and the ledger residual is 0 J.
- The example through the binary: exit 0, the binding, the density, and
  the no-claim sentence.
- Refusals, all exit 3, by name: no `reference_temperature_k`; one beside a
  declared heat capacity; 250 K, below the span (the owner's refusal); a
  start at 250 K, off the chart; a material without a conductivity;
  `conductivity_w_m_k` beside `material`; a `trace_contact` naming such a
  body. 2000 W, which would carry the end off the chart, is refused at the
  first step (exit 4) and the scene's report is unchanged.

The first run of these tests (t501) refused the bar's fifth step: the
body's receipt carried the Newton policy's absolute tolerance, 1e-10 J,
while the owner had stopped at its relative target, 3.1e-10 J. fs-conduction's
`EnthalpyBody` now books the target the owner stopped at (its contract).

No claim for a body of the card's heat capacity: the card's nominal values
only (its uncertainty is not propagated); each node's mass is fixed at the
reference density, the box keeps its declared size, and nothing expands;
the reference density's receipt is not in the report; no contact and no
radiation with such a body; a scene that solves a loop through it is not
tested.

`thermal_timeline` lowers to `fs_thermal::component::ThermalTimeline` over
an `fs_thermal::enthalpy::DepositionSimulation`, stepped by the owner's
explicit rule; nothing in fs-cli conducts, stores or integrates heat. The
scene names `laws` (1 to 64 charts, each an authored `{phase,
enthalpy_curve}` as for `enthalpy_body` or a declared source
`{material}`), `cells` born at the start (`id`, `law`, `mass_kg`,
`specific_enthalpy_j_kg`, `volume_m3`, `surface_area_m2`, centreline
`start_m` and `end_m`, and an optional `boundary` of ambient film,
reservoir and source; a cell without one is insulated), `links` made at the
start (`a`, `b`, `conductance_w_k` and a positive `area_m2`, the surface
the link covers on each cell), and later `events`: a contact with its id, a
separation, or a cell's boundary replaced. `ports` gives a cell a heat port
`cell<id>`, which takes the heat rate into the cell and returns its mean
temperature over the step; `environment` carries the heat of every
boundary and is required when one exchanges heat (the owner refuses the
start otherwise); `publish` adds the signal output `temperature<id>`, the
start-of-step temperature. `max_step_s` bounds the owner's step, and the
kernel's steps are also cut to the owner's stability bound and to event
times; `energy_tolerance_j` (default 1e-9 J) is the owner's conservation
gate on each step. The kernel keeps `'static` states and the timeline
borrows its laws, so the laws are leaked for the life of the process.
Reports: each cell's `temperature_k` and `specific_enthalpy_j_kg`, and with
an environment port `environment_heat_w`. Adaptive stepping refuses it
(exit 3). Its state has fs-thermal's codec: the timeline keeps the simulation
it steps, and a law is named by its caloric identity, so `--checkpoint` saves
it. `tests/system_command/checkpoints.rs` saves `damped_pair_lining.json` at
0.125 s and resumes it to the report of a run that pauses there, and its
checkpoint is refused by the scene with another law chart, link conductance,
cell geometry or step limit; `timeline.rs` saves the contact-and-film scene
at 4 s with `--whole-steps`, where the link an event made is active, and
resumes it to the plain run's report.
Tests in `tests/system_command/timeline.rs`: two cells joined inside the
timeline with a 50 W heater on one port, against the owner's explicit
recursion to 1e-9 K and the continuous solution to 0.01 K, every heater
joule stored; one cell cooling through a film, against the recursion and its
exponential, with the boundary heat on the prescribed environment port and
the same cell refused without that port; a contact made at 2 s and broken
at 6 s and a film switched on at 8 s, against the recursion at every
sample; the fs-mbd damped pair (`examples/system/damped_pair_lining.json`)
routing its connector heat into a three-cell steel lining, whose stored
change is the pair's closed-form heat `2 (1 - exp(-1.4 t))` J to 1e-9 J;
nine input refusals. No claim: authored charts
confer no material-pack provenance; the entropy generated inside a timeline
is reported as zero, so the scene's entropy totals are a lower bound; every
cell is born at the start; the owner's implicit conduction graphs, radiation,
contact geometry and expansion are not offered.

`frankensim [--json] system <scene.json> [--validate]` reads a
`frankensim.system.v1` (preferred) or `frankensim.system.v0` (deprecated,
compatibility-only; frozen to v0 SI fields and path packs) scene (at most
1 MiB, 2,000 elements, 1e7 planned steps and twice that many kernel steps if
the kernel shortens them, 1e5 samples; unknown fields and unknown schema
versions refused). `frankensim.system.v1` adds explicit `card_catalog`
(`packs` and sealed `fs-matdb-store` `stores`) with `matdb` / `card_hash`
material references, `fs_qty`-checked unit-bearing quantities (refusing
missing units and wrong dimensions with named diagnostics), explicit element
IDs echoed in top-level `element_ids` and per-element `id`/`name` (refusing
duplicate IDs at validation), `--validate` dry-run admission
(`frankensim.system.validation.v1`), and `frankensim.system.result.v1` output
carrying `scene_schema`, `scene_digest`, `element_ids`, and `card_references`
(see `crates/fs-cli/SYSTEM_SCENE_V1.md` for the full v1 schema, `v0 -> v1`
change table, and deprecation policy; `frankensim run` also routes both v0
and v1 scenes through `system_ledger`). For `frankensim.system.v0`, lowering
to `fs_system::SystemBuilder` with the elements of `fs_system::elements`,
stepping the sealed system for `duration_s` with steps of at most `step_s`,
and reporting final states, optional samples every `sample_every_s`, the
per-element ledger, boundaries, sinks and the window totals remain unchanged.
Text mode prints the first-law identity `stored = boundary in - sink heat -
numerical loss + connection defect + residual`. JSON mode emits
`frankensim.system.result.v1` (for v1) or `frankensim.system.result.v0` (for
v0); refusals are `frankensim.system.diagnostic.v0` on stderr (including
`"field"` for named v1 validation diagnostics). Exit 3 for an unreadable or
malformed scene, 4 for a description the kernel refuses (unconnected port,
wrong roles) or a step it refuses, 2 for usage. A `join` has exactly one mass
or heat-capacity port (the node) and the ports that meet it; `route` is the
kernel's heat route; `prescribe` holds a port's input with the quantity its
role takes (`velocity_m_s` for an element end, entered as the attachment
velocity; `force_n` for a mass; `temperature_k`; `heat_rate_w`). The same
four laws exist about a shaft (`inertia`, `torsion_spring`, `rotary_damper`,
`torque`, with `angular_velocity_rad_s` and `torque_n_m`) and in a series
current loop (`inductor`, `capacitor`, `resistor`, `voltage`, with
`current_a` and `voltage_v`), and a `gyrator` joins two domains without loss.
A `node_capacitor` (`capacitance_f`, optional `charge_c`) sets the voltage of
parallel branches through `common_effort`. A `resistor_branch` (`resistance_ohm`)
receives voltages at `a` and `b`, returns currents and delivers its Joule heat
through `heat`. A `current_source` (`current_a`, a waveform) supplies prescribed
current; its positive sign is into the source, so negative current supplies the
node. A branch's far end is grounded with `voltage_v: 0`. A node capacitor's
prescribed `current_a` is positive into its stored charge. Its reported
`voltage_v` is the endpoint `charge_c / capacitance_f`, while stateless branch
readings are step means. The legacy `capacitor`, `resistor` and `join` retain
their series-loop conventions.

`gap_capacitor` and `gap_inductor` lower to the kernel's `GapField` with its
native port tangent. They couple a moving uniform gap to an electrical
field through the owner's shared stored energy `H = x^2 g / (2 s)`. The
capacitor takes `epsilon_area_f_m` (permittivity times plate area) and
optional `charge_c`, default zero. The inductor takes `mu_turns_area_h_m`
(permeability times turns squared times pole area) and optional
`flux_linkage_wb`, default zero; that coordinate is the winding's flux
linkage, not its magnetic flux. Both require `gap_m` and a two-entry
`gap_limits_m` array. The positive finite coupling scale, ordered finite
limits with a nonnegative lower bound, finite state and finite stored
energy retain the owner's admission.

The `field` port takes `current_a` and returns voltage for a capacitor,
or takes `voltage_v` and returns current for an inductor. Positive input
at the native port increases the field coordinate. A prescribed current
on the capacitor's `field` has the opposite sign to its `current_a` probe,
so negative prescribed current adds charge. A prescribed inductor voltage
keeps its sign. The mechanical `gap` port receives opening
velocity and returns the field's attractive force. When a mass's positive
position follows the gap width, join its `p` to `gap` with member
`{"port":"field.gap","ratio":-1}` as in
`examples/system/gap_capacitor.json`. The field's existing discrete gradient
and the ordinary graph connections exchange electrical and mechanical work.

Reports and probes expose `charge_c` or `flux_linkage_wb`, plus `gap_m`, and
the actual last-step `voltage_v`, `current_a`, `attraction_n` and
`gap_velocity_m_s` from the native ports. The last-step values are null
initially. Both state coordinates must have adaptive error tolerances;
the supported adaptive order is at most two. Native snapshots
retain both coordinates and bind the field kind, coupling scale and gap
limits. A state or trial step on or outside either gap limit refuses;
there is no clamping or implicit contact model. The coefficients remain
authored constants. The owner models a uniform dielectric gap or magnetic
air gap with negligible return-path storage; fringing, saturation and
temperature-dependent field coefficients are outside this scene kind.

`dielectric_layer` uses the capacitor ports and adds positive
`reference_gap_m` and `stiffness_n_m`. The reference gap r is the free,
uncharged thickness. With current thickness g and reference scale
s = `epsilon_area_f_m`, the capacitance is s r / g². The kernel includes
the incompressible layer's elastic return. The signed `net_force_n`
replaces `attraction_n` and can be negative as the layer pushes open.
Snapshots also bind the reference thickness and axial stiffness.
The v1 names are `epsilon_area`, `gap_limits`, `gap`, optional `charge`,
`reference_gap` and `stiffness`. See `examples/system/dielectric_fingertip.json`.
The layer assumes uniform free expansion and ideal electrodes. Leakage,
breakdown and viscoelastic losses are outside the model.

For all three moving-gap devices a port reading covers the last accepted
step only. A waveform knot can split a sample interval. For net work use
the corresponding `energy_in_j` entry in `boundaries`.

`ideal_diode` and `ideal_switch` lower to the native fs-system load-line
Components, with no scene-side solve. Each takes only `kind`. Their electrical
`p` port receives current and returns voltage, with positive power into the
device. A direct `current_a` prescription on either ideal device preserves
that positive-inward sign. A nonzero prescribed current into an open device
refuses because an isolated boundary supplies no circuit impedance. The diode
enforces `i >= 0`, `v <= 0`, `i*v = 0`. The switch's scalar
`closed` input is exactly 0 (zero current) or 1 (zero voltage, either current
direction); any other command refuses the step without publishing a prefix.
It accepts a signal connection or `{"prescribe":"switch.closed","value":waveform}`,
point sampled at the accepted step start. A `join` may use a
`resistor_branch.a` as its flow-setting port, with voltage, node-capacitor and
ideal-device `p` ports as members, to describe a series RC loop. Ground the
resistor's `b` at zero voltage. Common-effort heat junctions seed their member
temperature guesses from the connected heat capacity's initial temperature.

Waveforms everywhere in the scene accept `{"held_table":[[time_s,value],...]}`
alongside the existing number, sine and linearly interpolated `table` forms.
The new form holds the latest knot's value until the next knot, applies the
new value at the knot, and holds endpoint values outside the table's span.
Times are finite, strictly increasing and nonempty; times and values are bounded
to magnitude 1e150. The native waveform supplies exact interval means for
physical sources and prescriptions, point values for signal laws, and events
at every held knot after the first. Binary switch schedules should use held
tables; a linear transition produces
fractional commands and is refused. Interpolation choice and every knot are
part of checkpoint identity.

Reports and probes expose last-step `current_a` and `voltage_v` for both ideal
devices and `closed` for the switch, null before the first accepted step.
These nonsmooth laws currently require fixed `step_s`, following the CLI's
existing load-line admission convention; no event-resolved adaptive error
metric is claimed. Their representative-step open/short relations do not
model semiconductor loss, reverse recovery, breakdown, arcing, impulses or
interior zero-crossing events.

`examples/system/electrical_switching.json` combines two RC loops, one that
blocks a reversed supply and one that opens and recloses on a held schedule,
with all resistor heat stored in a common case. Its 0.037 s maximum step
does not divide the four switch/source event times. Authored regressions in
`tests/system_command/electrical_switching.rs` compare every accepted step
against an independent midpoint charge recurrence, signed supply work,
capacitor storage, Joule heat and the case's temperature, and exercise event
landing, binary-command refusal, prescribed versus signal-wired commands,
checkpoint identity and complete-report continuation. These regressions must
be run before claiming their tolerances have been observed.

The same parallel forms exist for a liquid (`Domain::Hydraulic`, port kind
`FluidPressureFlux`): `accumulator` (`capacitance_m3_pa`, optional `volume_m3`;
reports `volume_m3` and the endpoint `pressure_pa = volume_m3 /
capacitance_m3_pa`), `hydraulic_resistor` (`resistance_pa_s_m3`; reports
`flow_m3_s` and `heat_w`), `flow_source` (`flow_m3_s`, positive into the
source) and `pressure` (`pressure_pa`). They lower to the same kernel elements
as the electrical forms; an electrical and a hydraulic scene of the same
numbers report the same values bit for bit (the test's hydraulic scene is
`examples/system/hydraulic_accumulator.json`). `prescribe` takes `pressure_pa` on
a hydraulic effort input and `flow_m3_s` on a hydraulic flow input.
Generic controlled sources, gyrators, modulated transformers, resistance
matrices and port-Hamiltonian ports also accept `hydraulic`, using the same
native pressure/volume-flow power coordinates. Their authored equation and
conservation regressions are described under controlled sources above.

`carreau_pipe` lowers to fs-material's `CarreauPipeComponent`: an authored
Carreau-Yasuda curve (`viscosity_zero_pa_s`, `viscosity_infinite_pa_s`,
`time_constant_s`, `power_index`, `transition`, `rate_support_per_s`), a
required Arrhenius or WLF `shift` and `shift_mode` (`vertical` or
`vertical-and-rate`), and `radius_m`, `length_m` and
`maximum_wall_rate_per_s`. It is prepared at the shift's reference
temperature with the owner's default controls. Ports `a` and `b` take
pressures and return the flow `Q` into `a` and `-Q`; `heat` takes the
liquid's temperature and returns minus the viscous power. It reports the last
step's `flow_m3_s`, `heat_w` and the `temperature_k` read. Tested: Poiseuille
flow for equal plateaus at a shifted temperature to 1e-9; a shear-thinning law
against an independent Rabinowitsch-Mooney integral to 1e-7 in both shift
modes; a self-heating example whose supply work, pipe heat and stored heat
agree to 1e-9; refusals of a missing shift, an unknown mode, invalid curve,
support and geometry, an unknown field, a wall rate over the ceiling and a
temperature outside the band. Not covered: fluid storage or inertia in the
pipe, entrance loss, transition or turbulence, a temperature that varies along
or across the pipe, and any measured liquid.

`modulated_transformer` lowers to the kernel's signal-modulated lossless
transformer. Required `a` and `b` name its power domains (`translation`,
`rotation`, `electrical` or `hydraulic`). Port `a` receives flow and returns effort; `b`
receives effort and returns flow. The required scalar input `ratio` takes an
ordinary signal connection or `{"prescribe": "name.ratio", "ratio": waveform}`.
A prescribed waveform supplies its exact interval mean, held for the step,
and schedules its table knots so the kernel resolves each change in slope.
Positive, negative and zero ratios are admitted. Unknown element
fields, invalid domain names and malformed waveforms refuse as named scene
inputs; an unconnected ratio is refused by kernel admission.

Final reports and samples expose last-step `ratio`, `effort_a` and `flow_b`
(null before the first step), with efforts and flows in the declared domains'
SI units. The transformer has no dynamic state and requires no adaptive
tolerance account. `examples/system/variable_transmission.json` runs an ideal
rotary-to-translational transmission through positive, zero and negative
ratios. The real-binary oracle checks the resulting motion, spring storage,
port outputs and energy ledger against independent midpoint rotations.
The ratio must carry the required SI conversion units. No crank/cam geometry,
displacement constraint, ratio-actuator work or control stability is inferred.

`affine_signal`, `signal_source` and `sampled_controller` compose general
authored feedback through the same kernel graph. An affine law takes a
rectangular `matrix` and matching `bias`, with scalar `input0`, `input1`, etc.
and one vector `output`. A signal source takes a nonempty `waveforms` array and
emits each waveform's point value at the accepted start time; its native clock
and table-knot events are replayable. Input, output and controller-memory
dimensions are each bounded to 64 finite coordinates.

`signal_limiter` supplies explicit coordinate bounds between a controller
and an actuator. Equal, nonempty `lower` and `upper` arrays hold 1 to 64
finite values, with `lower[i] <= upper[i]`. Its vector ports `input` and
`output` have that width, and its native `SignalLimiter` clamps each input
coordinate to the corresponding interval; equal bounds fix a coordinate.
Use an ordinary or mapped signal connection, or prescribe `value` as one
waveform per input coordinate (one waveform directly for a scalar).
Prescriptions are held start-of-step samples and table knots remain events.
Reports expose accepted `output<i>`, initially null, and checkpoints bind
the exact bounds. This is an authored zero-power control law: it adds no
actuator dynamics or anti-windup and never changes physical-state admission.
The native tangent uses the saturated-side generalized derivative at a bound;
bound crossings are not separately located. Adaptive order is limited to one.

Signal connections optionally take a finite nested `matrix`, with one row per
receiving coefficient and one column per source coefficient. For example,
`{"signal":"controller.output","to":["drive.command"],"matrix":[[0,1]]}`
selects the second controller output for a scalar actuator. Each listed target
receives the same map; use separate connections for different selections or
combinations. The kernel owns the mapping, loop equations and snapshot identity.
Omitting `matrix` retains the equal-width copy connection. Wrong shapes, nonfinite
coefficients, physical ports and duplicate input writers refuse at admission.
These maps carry no physical energy; authored coefficients must provide the
required conversion between signal coordinates. Temperature-informed initial
guesses are mapped coefficient by coefficient as well.

A matrix controller takes `sample_period_s`, row-major nested matrices
`a`, `b`, `c`, `d`, and `initial`. At each indexed sample time it computes
`y = C*x + D*u` from pre-update memory and `x_next = A*x + B*u`, holding the
command between samples while physical steps may be smaller. Zero memory
dimensions admit sampled gains. The scalar inputs of an affine or matrix
controller accept signed point samples with `{"prescribe": port, "value": waveform}`.
Their units and gains are authored. The named `speed_controller` above retains
its owner's SI fields, limits and tracking anti-windup; the general matrix law
adds no limiting or gain synthesis.

Reports and probes expose `output<i>` for the generic signal laws and also
`x<i>`, `sample_count` and `time_s` for matrix controllers. Signal sources
expose accepted `time_s`; controlled sources retain both their SI field and
the generic `command` alias. Unavailable initial outputs follow the existing
null convention. Native snapshots retain complete clock, memory, held output
and accounting state for continued reports.

Adaptive scenes using these point-sampled laws, generic point-prescribed or
signal-wired actuators, or published inertance observations admit order one and require
actuator-work tolerances alongside plant coordinates. SI-mean-only controlled
source scenes retain their existing higher-order admission. Matrix and speed
controllers require fixed stepping because this consumer supplies no hybrid
memory error metric; their sample events still cap physical steps.

The gallery scenes `feedback_position.json`, `sampled_pi_velocity.json`,
`signal_current_charge.json` and `sampled_two_axis.json` exercise the general
compositions. The last uses one vector reference and a two-output sampled PI
controller with a rectangular actuator allocation onto two independently
accounted force sources and masses.
`tests/system_command/feedback.rs` supplies independent mass and capacitor
recurrences, signed-work checks, nondividing controller substeps, complete-report
checkpoint continuation and scene-admission regressions, including changed-map
snapshot refusal and identity-map equivalence to an ordinary copy.

`dirac_junction` exposes the native `fs-system::elements::DiracJunction`
through the same scene builder and coupled solve. Its definition names one
`domain` (`translation`, `rotation`, `electrical` or `hydraulic`), an ordered
`ports` array of 2 to 64 distinct scalar identifiers, and a square nested
`incidence` matrix J in that order. Each port receives effort and returns
flow: `f = J e`. Coefficients carry the domain's SI flow/effort units, and
all endpoints share the scene's canonical scalar SI basis, frame and clock.
`JunctionSchema` admits the original matrix without repair: all entries are
finite, diagonal entries are zero, and `J_ij = -J_ji` exactly. Singular,
odd-order and zero matrices are valid; no inverse or rank condition is
introduced. Malformed extents, repeated/invalid names, dotted port names
(which cannot be addressed by `element.port`), unknown fields and unsupported
domains refuse during scene construction.

Ordinary `join` bonds supply attached owners with the negative of the
junction's flow, as required by the common inward-power convention. This
relation adds no integration rule, storage or dissipation. Every named port
reports both conjugate last-step means under its domain's SI names, for
example `junction.a.voltage_v` and `junction.a.current_a`; both are null
before the first accepted step. Samples, library probes and CLI reports use
the same values. The existing native tangent, stateless codec and complete
matrix/endpoint identity participate in ordinary kernel solves and
checkpoint continuation. Adaptive scenes require tolerances for their
dynamic owners, not an invented junction state. The scene form currently
admits scalar common-domain endpoints only; the kernel's Euclidean-vector
support and explicit cross-domain power charts are separate capabilities.
Focused scene regressions cover a three-capacitor midpoint rotation, its
charge and energy invariants, per-port power, checkpoint continuation and
changed-law refusal, adaptive use and malformed declarations. These tests
are numerical evidence only when executed on the corresponding revision.

`port_hamiltonian` lowers to fs-system's `ExactPortHamiltonianComponent`
(feature `phs`), built from authored `energy` Q, `structure` J,
`dissipation` R and `input` G: `dx/dt = (J - R) Q x + G u`, stored energy
`x' Q x / 2`, port outputs `G' Q x`. n is 1 to 64, Q and R are symmetric
positive semidefinite, J is skew, and the fs-phs admission refuses each
violation by name. Each of the 1 to 64 `ports` is a scalar power port with a
`domain` (`translation`, `rotation`, `electrical` or `hydraulic`) and a `role`
(`effort_in` or `flow_in`), in the column order of G. `heat` is reserved for
the owner's outlet, which takes a temperature and returns minus the
dissipated power. `state` is optional (zeros). The owner steps held inputs
exactly; reports give `x0`, `x1`, ..., each port's last-step mean output and
`heat_w`, and adaptive runs require a tolerance for every `<name>.x<i>`.
fs-system re-exports `PortHamiltonian`, `QuadraticStorage` and
`LinearSplitBudget` from `phs_exact`, so fs-cli needs no direct fs-phs
dependency. Tested: `port_hamiltonian_oscillator.json` against the closed
form of the held-force oscillator to 1e-12 of scale after 500 steps, the
element-built oscillator about 3e-6 m off at the same step, source work,
stored energy, dissipated work and case heat to 1e-12 J, last-step mean
velocity and heat rate; adaptive runs with x0/x1 accounts, a missing and an
unknown account; a `flow_in` one-state element against the `spring` element
under the same prescribed end; refusals of a non-skew J, an indefinite or
asymmetric R and Q, wrong matrix shapes, text and non-finite entries, an
unknown role or domain, a port named `heat`, a wrong state length, no ports,
an unknown field and 65 states. Its state has fs-system's codec, the
coordinates bound to the four matrices, the split budget and the ends it
tells, so `--checkpoint` saves it; the lowering builds a plain quadratic
storage, which is the storage that names itself. Tests in
`tests/system_command/checkpoints.rs` (claims written before the first
run): `port_hamiltonian_oscillator.json`, saved at 0.125 s and resumed by
another process, reports byte for byte what one process reports that pauses
at 0.125 s and goes on; its checkpoint is refused by the same scene with
another entry of its energy, its structure, its dissipation or its input
matrix. Not covered: nonlinear storage, switching or
contact or exactness when inputs come from other elements (they are the
kernel's step means). The hydraulic regression is described above.

`battery` lowers to fs-system's `EquivalentCircuitBattery` (feature `phs`):
the OCV/SOC curve of `fs_phs::circuit::battery` (`soc_voltage` knots, soc
from 0 to 1) with `series_resistance_ohm`, one
`polarization_resistance_ohm`/`polarization_capacitance_f` pair and a
`bus_capacitance_f`. The start is `soc`, `polarization_v` (default 0) and
`bus_v`, mapped by the owner's `state` to its three charges. The owner admits
the curve, the constants and the start, and its refusals are reported under
the element's name. `terminal` receives the current into the bus (positive
charges the battery) and returns the step's mean bus voltage;
`heat_series` and `heat_polarization` take a temperature and return minus
that resistance's heat rate. Controls: `energy_tolerance_j` is required;
`solve` (`relative`, `absolute`, `max_iterations`) and
`backtracking_halvings` are optional, with fs-system's test values 1e-13,
1e-12, 40 and 10 as defaults. Every report gives the controls the run used,
authored or defaulted, beside the owner's three charges in its order
(`remaining_charge_c`, `polarization_charge_c`, `bus_charge_c`, one table that
also names the adaptive accounts), `soc`, `polarization_v`, `bus_v` and the
last step's `current_a`, `terminal_v`, `heat_series_w` and
`heat_polarization_w` (null before a step). Adaptive runs name the three
charges, at order at most 2. fs-system re-exports `BatteryParameters` and `SolveBudget` from
`battery`. Not exposed: the owner's resistance laws (the resistances are
constant), so no temperature-dependent resistance; the owner claims no
temperature-dependent OCV, entropic heat, ageing or protection events.
Tested in `tests/system_command/battery.rs`: a flat curve discharging into a
`resistor_branch` holds its stationary polarization and bus voltages and
charges, moves its chemical charge by `i t`, and heats its two bodies and the
load's body by `R i^2 t / C` (1e-9 relative), with the default controls
reported exactly; an adaptive run at order 2 with its three charge accounts,
order 3 and a missing account refused; authored controls reported exactly;
refusals of a curve short of soc 1, a start soc of 1.5, a missing
`energy_tolerance_j`, an unknown field and a fractional
`backtracking_halvings`.

`kirchhoff_circuit` lowers to fs-system's `KirchhoffCircuit` (feature `phs`):
a netlist of `fs_phs::circuit` with `node_count` (node 0 is ground),
`branches` (`nodes` and exactly one of `resistance_ohm`, `inductance_h`,
`capacitance_f`, `voltage_port`, `current_port`), `mutual` couplings between
inductor branches, ideal `transformers` (v1 = `ratio` v2) and the required
`energy_tolerance_j`. The start is each inductor's `flux_wb` and each
capacitor's `charge_c` (default 0), mapped by the owner's `state`. The owner
admits the graph and its refusals are reported under the element's name.
Ports are the owner's: `source<p>` for external port `p` (a voltage port
receives the voltage and returns the step's mean current into the circuit, a
current port the reverse) and `heat<b>` per resistor branch `b`. Reports the
state by name, `flux<b>_wb` for every inductor then `charge<b>_c` for every
capacitor in branch order (the owner's order; one list that also names the
adaptive accounts), then each port's `source<p>.current_a` or
`source<p>.voltage_v`, `heat<b>_w` (null before a step) and
`energy_tolerance_j`. Adaptive runs are of order at most 2. fs-system
re-exports `Branch`, `CircuitGraph`, `MutualInductance` and `TransformerLink`
from `circuit`. Not exposed: the owner's resistance laws and operating-point
iteration (the resistances are constant). Tested in
`tests/system_command/circuit.rs` against the midpoint rule's recurrences
from the authored values (1e-9 relative): a charged capacitor heats its two
resistors in proportion; a netlist with its capacitor first reports its state
by name, its source's mean current and both bodies' heat from an authored
flux; two coupled inductors behind a transformer give both fluxes, the
source current and each loop's heat; an adaptive run at order 2 meets the
exact solutions to 1e-6, with order 3 and a missing account refused; nulls
before a step and refusals of a branch with two elements, a port driving two
sources, a `charge_c` on an inductor, a node out of range, a floating node,
a mutual coupling on a resistor, a missing `energy_tolerance_j` and an
unknown field.

`motor_drive` lowers to fs-system's `CommutatedBatteryMotorDrive` (feature
`phs`): a `battery` (the battery kind's curve and constants) behind
`lead_resistance_ohm`, a two-leg `converter` (one `switch` for all four or
four in the owner's order: input high, input low, output high, output low)
and a DC `motor` whose rotor and stator both turn. `output_capacitance_f`
selects the owner's eleven-state lane (switches that store charge), its
absence the nine-state lane. One `program` of gate `intervals` is every
step: `step_s` must be its period within the owner's 64 rounding units and
`duration_s` a whole number of steps, or admission refuses the scene; an
interval within 1e-5 of the step (the summed time's rounding at the end, or
a caller's ceiling at a period's end) is the step; `--until` needs
`--whole-steps`, as the owner refuses a cut step; adaptive runs are refused.
The `start` (the battery's three,
`converter_current_a`, `converter_bus_v`, `node_v` in the eleven-state lane
only, `motor_current_a`, `shaft_rad_s`) is mapped by the owners' `state`
constructors. `rotor` and `stator` receive a torque and return the shaft's
mean speed; ten heat ports return minus their heat rates. Controls:
`energy_tolerance_j` is required; `solve`, `backtracking_halvings`,
`interval_tolerance` and `cycle` are optional, with fs-system's test values
as defaults, and every report gives the controls used and `period_s`,
beside the owner's state by name, `soc`, the battery's voltages, both
currents, the shaft speeds and `relative_rad_s`, the bus voltages in the
nine-state lane only (in the other a bus shares its charge with a switch's
capacitor) and `<heat port>_w` (null before a step). fs-system re-exports
from `commutated_drive` the types the CLI names. Not exposed: the gate lane,
charge-curve storage, auxiliary loads, scheduled programs, resistance and
switch laws. Tested in `tests/system_command/motor_drive.rs`: a synchronous
buck in the eleven-state lane over 140 periods of 5 ms (whose summed time
misses the last by more than 64 rounding units) keeps the free shafts' total
momentum to 1e-12 and closes the ledger, defaults reported exactly; both
lanes hold the DC operating point of the resistive network with both high
switches on at its closed form (1e-9 relative, with the eleven-state lane's
bus and node electrode charges and all ten heat rates);
nulls before a step, authored controls reported exactly, and refusals of a
step that is not the period, a fractional step count, five switches, three
gate commands, a start soc of 1.5, `node_v` without switch storage and an
adaptive run.

`engine_cylinder` lowers to fs-system's `GasCylinderComponent` (feature
`mechanism-systems`), the cylinder of `OttoFourStrokeSystem`: one fixed mass
of a perfect gas with constant heat capacities behind a slider-crank. Its
`crank` joins the scene's own inertia, bearings and load, whose speed then
follows from the gas torque; several cylinders on one shaft start at different
`start_crank_angle_rad`. The burn is an input: a Wiebe curve
(`burn_completeness` 5 and `burn_shape` 2 by default, the usual fits for spark
ignition, not computed from a fuel) or a `constant_pressure` burn, whose
length follows from its heat. While the valves are open the gas gives up heat
in place of being exchanged: by crank angle to `residual_fraction` of its
excess (default `1/compression_ratio`, what the clearance volume holds), or
through `exhaust_conductance_w_k`. A fuel that would pass the owner's 3400 K
flame temperature without losses is refused with the most energy the card
admits. Reports give the charge, the totals of the last whole cycle (null
before the first), `ideal_efficiency` (Otto or diesel) and the largest crank
step taken. `closed_cycle` adds, in final reports only and not in samples,
fs-gas's `simulate_closed_cylinder_cycle` of the same cylinder at the last
cycle's mean speed and charge temperature: Woschni's wall heat (3.26 and 2.28,
without the combustion velocity), a leak past the rings, crevices and
friction. Fixed steps only. Not modelled: gas flow through valves, pumping
work, valve timing, pressure waves, heat capacity that rises with temperature,
knock, species transport or emissions feedback. No measured engine is compared.

The optional `engine_cylinder.closed_cycle.emissions` runs fs-gas's finite-rate
GRI-Mech 3.0 comparison once at the end of a fuelled Wiebe scene. Specify
`fuel` (methane or natural gas with mole fractions). Without `equivalence_ratio`,
the gas owner inverts the last cycle’s delivered heat (including its scale
signal) on the lean branch at the observed charge temperature. A stated ratio (0.55 to 1.55) requests a separate mixture
calculation whose heat can differ from the imposed shaft input. The crank
geometry, last full cycle's mean speed, intake pressure, spark and Wiebe
parameters carry over. The gas model uses the declared `egr_mass_fraction`
(default 0), independently of the residual fraction used to heat the charge.
It omits the second model's leak, crevice and friction and leaves all
mechanical accounts unchanged. The final `emissions.*` probes report one
zone and 2 to 12 equal-mass burned zones (default 4) on a 2° crank grid.
The readout at 140° past combustion TDC assumes an exhaust opening angle.
NO, NO₂ and NOx are wet ppm before any catalyst. Specific NOx is expressed
as NO₂ per indicated kWh and is null without positive indicated work.
An optional `closed_cycle.pt_rh_temperature` (`pt_rh_temperature_k` in v0)
requests the gas owner's fitted Pt-Rh conversion at that fixed monolith
temperature. It takes the multi-zone wet NOx and the actual mixture.
Only NOx is reported. The conversion law has no CO dependence for NOx.
There is no thermal stepping of the monolith or measured tailpipe claim.
The trace records 0 K for a zone that has yet to burn. Partial
runs supply no chemistry. `SystemScene::run` completes the estimate after
manual stepping or resume. No soot, tailpipe result or emissions grade.

Tested in
`tests/system_command/engine.rs`: the 1877 card on a scene's flywheel against
`OttoFourStrokeSystem` (1e-6), a short burn against `1 - r^(1 - gamma)`, a
constant-pressure burn against the diesel formula, the heat balance and the
speed of a settled engine at two loads, two cylinders in and out of phase, the
second model against the first without losses, a compression ratio edited in
the example file, and refusals.

`synchronous_drive` lowers to fs-control's `SynchronousBatteryDrive` (feature
`synchronous-drive`): fs-phs's battery, lead, averaged three-phase inverter and
synchronous motor in one native solve, under fs-control's sampled speed and
current controllers. The scene gives every device, gain and limit; the torque
a current makes is the machine's own magnetic law, and nothing is taken from a
wanted speed trace. `target_speed` is the wanted speed of the rotor against the
stator. The duties hold between samples, so `step_s` may be shorter than the
control period, for a stiff gear mesh on the shaft; no step crosses a sample.
Reports give speeds, currents, duties, torque, battery charge and voltage, each
of the eleven losses as a rate and as the heat since the start, the work given
to each shaft, and the control periods in which the current, the shaft power or
torque, or the bus voltage held the drive back. Its text paragraph says the
same in sentences. Fixed steps only. Not modelled: resistance that changes with
temperature (the devices warm, but do not feel it), switching ripple and
switching heat, dead time, magnetic saturation, iron loss, cogging, sensors.
No measured motor is compared and no gain is shown to be stable.

`gear_pair` lowers to fs-mbd's `CompliantGearMesh`: two external involute gears
whose ratio is `teeth_driven / teeth_driver` and which turn opposite ways.
fs-machine's `analyze_involute_pair` refuses teeth that cannot mesh at the
centre distance and gives the contact ratio; a gear below the fewest teeth a
straight cutter leaves whole is reported as such, not refused. The stiffness is
one mean torsional value at the driver's shaft, from the scene or from an
interface pack (`pack`, relative to the scene). A pack that states its gears
supplies them, and refuses a scene that names others: a stiffness for 20 and 40
teeth is not used for 20 and 80. The report names the card and its claim under
`mesh_stiffness_card`. Fixed steps only. No backlash, tooth-to-tooth stiffness
variation, tooth friction or strength check.

`examples/system/synchronous_drive_gears.json` puts both on one shaft line.
Tested in `tests/system_command/synchronous_drive.rs`: a scene's drive against
the fs-control drive stepped directly (1e-9), 20/40 and 20/80 teeth (half the
output speed, torques in the ratio of the teeth to 1e-9), the energy the
drive's stores give up against its work and heat and the load's (1e-6), a held
output against the current limit and its torque, the example with units against
the same scene in SI, each device's warming against the heat that went into it,
run, explain, edit and run again, a saved and resumed run, and refusals.

With `"command": "torque"` the element lowers to fs-control's
`SynchronousTorqueDrive` instead: the same devices under the current
controller alone. It takes the torque from its `torque_command` signal,
allocates a q current for it at the authored d current within
`current_limit_a` (and holds the nearest torque it can reach), and publishes
`relative_speed`, `electromagnetic_torque`, `winding_current_mag` and the
two-wide `outer_state` (torque, relative speed) as they are at the start of
the step, so that a controller elsewhere in the scene, such as a
`predictive_controller` or a `robust_controller`, closes the speed loop. The scene gives
`current.sample_period_s` and no `speed`. The current limit bounds the
reference, not the current: the current loop may overshoot it after a step,
and the current reported is what flowed. Reports are the speed drive's; no
shaft power or torque limit applies.

`examples/system/reaction_wheel.json` spins a reaction wheel against a small
body (0.5 kg m^2) that floats free, under a `predictive_controller` whose
model allows 5 N m where the drive's 8 A allow 1.92 N m. Tested in
`tests/system_command/synchronous_drive.rs`: a scene's torque drive against
the fs-control drive stepped directly (1e-9); in the example, the held torque
at the limit's (1e-12) while the planner asks for its 5 N m, the current
within 1% of the limit and never 1% over it, the rise of the speed against
that of a constant torque on the reduced inertia (5e-3), the end speed (1e-3
rad/s), the current that the bearing's drag needs (1e-3 A), and the angular
momentum of wheel and body (zero, to 1e-6 of the wheel's); run, explain, a new
target and run again; refusals.

`wound_field_machine` lowers to fs-em's `WoundFieldMachineComponent` (feature
`component`), the Component of fs-phs's six-state wound-field synchronous
machine: the stator's alpha and beta flux linkages, the field winding's, the
angle of the rotor against the stator and both shafts' momenta, in one native
solve a step. Its ports are the two stator windings and the field winding
(voltage in, current out), the rotor and the stator (torque in, speed out) and
`heat`, where all copper and bearing heat leaves. The scene gives the constants
and the start (stator currents in the rotor's d and q axes, the field current,
the angle and both speeds); the Newton budget and halvings default to fs-em's
test values. Alpha and beta are power-invariant components: two sines of
amplitude V a quarter period apart are a supply of phase amplitude
sqrt(2/3) V. Reports give speeds, angle, torque, the d, q, alpha, beta, phase
and field currents, the fluxes, and the last step's power in through the
windings, out through the shafts and as heat; the text paragraph says the same
in sentences. Fixed steps only: adaptive stepping is refused, the fluxes and
momenta having no error metric here. Not modelled: saturation, slotting,
cogging and iron loss (the inductances are constant), a damper winding (the
machine runs in step with its supply but does not start itself from rest), and
resistance that changes with temperature.

`examples/system/wound_field_motor.json` runs it on a 16 V, 19.1 Hz supply from
the steady state of its d-q equations, the stator on a stiff mount and the rotor
on a viscous load. Tested in `tests/system_command/synchronous_drive.rs` against
the machine's d-q equations in the rotor's frame, which the tests solve and
integrate themselves while fs-phs steps the stator's windings: the steady state
found by bisection (speed to 1e-3 rad/s, torque to 1e-3 N m, d and q currents
to 2e-3 A, the field current to 1e-4 A, the power in, out and as heat to 0.1 W,
and the warming of the body the heat goes to, to 1e-3 of it); a load a quarter
heavier, against fourth-order Runge-Kutta at a tenth of the step, at 0.5 s in
mid-swing (speed and currents to 1e-2, the angle to 1e-3 rad); run, explain,
edit and run again; refusals. No measured machine is compared.

A `predictive_controller` is fs-control's `SampledMpcController`: a
receding-horizon planner on the linear model `dx/dt = a x + b u` that the
scene gives, which fs-control holds exactly over each sample period (a
zero-order hold). Its ports are signals: `state` and `state_ref` (n wide),
`input_ref` and `control` (m wide). At each sample it minimizes, over
`horizon` samples, the sum of `(x - state_ref)' state_cost (x - state_ref)` and
`(u - input_ref)' input_cost (u - input_ref)` within `qp_iterations` of
fs-control's dual active-set solver, subject to `input_limits` on each move and
`state_limits` on weighted sums of the predicted states, and holds the plan's
first move. Without a `terminal_cost` the horizon ends on the discrete Riccati
solution of the model, so while no limit is active the move is the
linear-quadratic regulator's. Costs must be symmetric; the model has at most
16 states and 8 inputs, the horizon at most 200 samples and 400 moves. Reports
give the held move and the planner's account: its samples, those in which a
limit shaped the plan, those in which no plan kept every limit and the largest
planned violation, its iterations against the budget, and its bound on the
distance of the plan from the exact plan. With `refuse_infeasible` a sample in
which no plan keeps every limit stops the run. Fixed steps only. The limits
hold in the plan, on the model: the plant may cross them where it differs from
the model, and nothing here shows that a loop is stable for its plant.

`examples/system/predictive_speed_limit.json` brings a 2 kg mass from 1 m to
rest at 0, pushed by at most 1 N and allowed at most 0.3 m/s. Tested in
`tests/system_command/feedback.rs`: with no limit the move at each sample is
the regulator's `-K x`, its gain found by the tests' own Riccati recursion, and
the mass follows the regulator's recurrence (to 2e-9, with no iteration); with
the limits the mass runs at 0.3 m/s and never faster, where the regulator alone
passes 0.7 m/s, and ends where plans by SciPy's SLSQP and trust-constr put it
(to 1e-5 m and m/s); run, explain, a moved target and run again; samples with
no plan that keeps the limits, reported or refused; refusals.

A `robust_controller` is fs-control's H-infinity design, run as its
`SampledHinfController`. The scene gives a linear plant `dx/dt = a x + b u`,
`y = c x`, with as many measurements as controls (at most 16 states and 4
channels), and seven mixed-sensitivity weights: fs-control weights the plant
for tracking, `W1 = bandwidth / (s + bandwidth * steady_state_error_floor)`,
for effort, `control_weight`, and for a multiplicative model error that rises
from `low_freq_uncertainty` to `high_freq_uncertainty` about
`uncertainty_crossover_rad_s`, with `sensor_noise_weight` on the measurement.
It bisects on the bound gamma up to `gamma_max` (default 100) with the two
Riccati equations, takes the central controller at 1.05 times the smallest
bound it finds, and measures the weighted loop's peak gain on its own
frequency grid; with one channel it also finds the gain and phase margins of
the loop. A design that cannot be made is refused at admission with
fs-control's reason. The element holds over each sample the bilinear (Tustin)
map of the controller, which keeps its gain at zero frequency. Its ports are
signals: `reference` and `measurement` (p wide), `feedforward` and `control`
(m wide); at each sample it holds its output for `reference - measurement`,
plus `feedforward`, clamped to `input_limits`. Reports give the held control,
its samples, those in which a limit held it, gamma, the measured peak and
where, the model error that the bound covers by the small-gain theorem
(1/gamma) and, with one channel, the margins and crossovers that exist. Fixed
steps only. The bound and margins are the design's, for the continuous-time
loop with the linear model: they do not cover the sampled loop, the limits or
the plant, and the controller has no anti-windup.

`examples/system/robust_stirrer.json` turns a paddle in oil (0.2 N m s/rad)
between a torque drive's rotor and its stand (0.5 kg m^2, free to turn) to
5 rad/s, under a `robust_controller` designed for that plant with the current
loop taken as a 5 ms lag. Tested in `tests/system_command/feedback.rs`: fed a
sine, the element holds at every step what the design's bilinear recurrence
gives, clamped (to 1e-9), and reports the design's own bound and margins; on
the nonlinear drive, for the design's plant and for paddles of 0.1 and 0.3 on
stands of 0.25 and 1 kg m^2, the speed ends where the plant's drag meets the
controller's gain at zero frequency (to 1e-3 rad/s), the held torque meets
that drag, and the current never passes its limit by 1%; run, explain, a new
target and run again; refusals.

A `rigid_network` is the first scene element that is a physics owner behind
the Component contract and not a lumped law: it lowers to
`fs_mbd::component::network::ViscousNetwork` (rigid bodies in three
dimensions and viscous connectors, stepped by the fs-mbd owner). It takes
`bodies` (1 to 64, each `mass_kg`, `principal_inertia_kg_m2`, `position_m`,
optional `orientation` `[w, x, y, z]`, `velocity_m_s` and
`angular_velocity_rad_s` in the body's axes), `connectors` (at most 256, each
`bodies = [i, j]`, optional `attachments_m` in each body's axes, and
`damping_n_s_m` and `rotary_damping_n_m_s_rad`, three each along body `i`'s
axes), optional `gravity_m_s2`, `torque_ports` (body indices) and
`balance_tolerance` (default 1e-9: the owner's allowance on a step's
momentum, work and speed balances, one number for the five). Ports:
`force<i>` per body, `heat<e>` per connector, `torque<i>` for the bodies
named. A port of three components is prescribed with an array of three
waveforms (`force_n` in world axes, `torque_n_m` in the body's axes); a
scalar there is refused. The state reported is every body's
`body<i>.position_{x,y,z}_m`, `velocity_{x,y,z}_m_s`,
`angular_velocity_{x,y,z}_rad_s` and `orientation_{w,x,y,z}`, and every
connector's `connector<e>.heat_w` as the mean of the last step. G1, in
`crates/fs-cli/tests/system_command.rs`: `examples/system/damped_pair.json`
against the closed form (velocities and heat to 1e-13, the heat split
25 / 50 / 25 among two heat capacities and a sink, positions against the
owner's own splitting, which differs from the continuous integral by 1.3e-4 m
at that step); a falling body spun by a prescribed torque against `v = -g t`,
`z = z0 - g t^2 / 2`, `omega = tau t / I` and the torque's work; refusals. No
claim: a body's principal axes are its own axes and its centre of mass its
origin; the reference damping is diagonal. Maxwell branches and connector
actuators use `viscoelastic_network`. Both network kinds admit the native
adaptive state accounts below, including temperature-dependent kinetics.
Scalar loads use an explicit `power_map` to connect to the three-component
force ports.

A body of either network may give `solid` in place of `mass_kg` and
`principal_inertia_kg_m2`; either of those beside it is refused. A solid has:
- `pack`: a material card pack, relative to the scene;
- `state`: the card's coordinates as `{name, value, kind}`. In every command
  that reads a `state`, a name no source on the card mentions is refused;
- an optional `selection`;
- a `shape`, centred on the body's origin along its axes: `sphere`
  (`radius_m`), `cuboid` (`sides_m`), `ellipsoid` (`semiaxes_m`) or `cylinder`
  (`radius_m`, `length_m` along z, and `inner_radius_m`, default 0, for a tube).

`system_command/solid.rs` hands the shape's `fs_mbd_material::VolumeMoments`
and the card to `fs_mbd_material::resolve_body`. That function resolves the
density at the declared state and compiles the mass and the principal
inertia. A typed density is an unsupported field. The JSON report adds
`solids`: for each such body, its shape, its pack, card and density-receipt
hashes, the selected claim, the density, the volume, the mass and the
principal inertia. The text report prints each such body's mass and
principal inertia.

G1, in `crates/fs-cli/tests/system_command/solids.rs`, uses
`examples/system/steel_flywheel.json`: a disc made from the AISI 1018
supplier-guide card (compiled from `data/matdb/seed-v1` into
`examples/system/steel1018/`), spun up from rest by 1 N m.
- The density is the card's printed 0.284 lb/in^3, to 1e-12.
- The mass and inertia are the cylinder's at that density, to 1e-15.
- `omega = tau t / I` and the torque's work hold to 1e-13.
- The same body as a tube, a cuboid, a sphere and an ellipsoid matches each
  closed form to 1e-12.
- Ten scenes are refused: a typed mass, inertia or density; an unknown shape;
  another shape's dimension; an inner radius not below the outer; a missing
  dimension; a missing pack; a state off the card; an unknown coordinate kind.

No claim: the density is uniform; the dimensions are those at the declared
state, so there is no thermal expansion; there are no tolerances; the
density's uncertainty is not propagated.

A solid may also give `temperature_k`. The body is then the declared one
freely expanded to that temperature. The path's coordinate is the state's
`T`, or its one `absolute-temperature` coordinate, and only that coordinate
changes. `fs_material::state_point::integrate_isotropic_thermal_expansion`
integrates the card's linear expansion coefficient from the declared
temperature. `fs_mbd_material::thermal::expand_body` scales the shape about
the body origin by `1 + strain` and keeps the mass. The `solids` report adds
`temperature_k`, `reference_temperature_k`, `free_linear_strain`,
`expanded_volume_m3`, `expansion_hash` and `expansion_claim`. `volume_m3`
and `density_kg_m3` stay those of the declared state.

G2, in the same test file, uses `examples/system/glass_flywheel_hot.json`. It
is the same disc in soda-lime silica glass: the NIST SRM 1826b card, compiled
into `examples/system/glass1826b/`, declared at 293.15 K and taken to
373.15 K.
- The density is the certificate's 2548.668 kg/m^3.
- The strain is 9.6e-6 /K times 80 K, to 1e-12.
- The mass bits equal those of the same disc without a temperature.
- The inertia is that disc's times (1 + strain)^2, and the volume its times
  (1 + strain)^3, to 1e-14.
- The spin follows the expanded axial inertia.
- Three scenes are refused: a temperature on the steel card, whose state has
  no absolute-temperature coordinate; a negative temperature; a state that
  claims a known coefficient range the card does not have.

The no-claim line of such a run says the expansion is free and uniform: no
thermal stress, gradient or constraint, and neither the density's nor the
coefficient's uncertainty propagated. The glass card's coefficient carries
the certificate's own warning that no temperature range was stated, so the
scene declares `source-temperature-range-known = 0`.

A `viscoelastic_network` takes the same fields and lowers to
`fs_mbd::component::relaxation::RelaxationNetwork` (the fs-mbd relaxation
owner). A connector may add `branches`, each with `stiffness_n_m` and
`rotary_stiffness_n_m_rad` (three each, never negative), an optional
`relaxation_time_s` (a Maxwell branch; without it the branch never relaxes)
and a starting `extension_m` and `twist_rad` (refused on an axis without
stiffness), and `drive` (`"body"` or `"world"`), which gives the connector an
actuator with ports `drive<e>` (force on its second attachment, `force_n`)
and `couple<e>` (`torque_n_m`), three waveforms each. A branch of stiffness
`k` on an axis is lowered to the owner's factor `sqrt(k)` and an extension
`x` to the memory amplitude `sqrt(k) x`. The report adds
`connector<e>.branch<b>.energy_j`. G1, same test file:
`examples/system/viscoelastic_mount.json` (a pair at rest on a mount whose
branch is stretched by 0.5 m) against the pair's two equations integrated
independently, relative speed, branch energy, heat and the casing's
temperature to 1e-9; the same mount relaxed and pushed by a held 3 N, in
body and in world axes, with the actuator's work on its boundary account to
1e-9 and the two reports equal; refusals. No claim: branch stiffness is
diagonal; a branch is a rate law in its first body's axes, not a spring with
a rest geometry; the owner solves bodies and branches as one dense system
and refuses one too large for it at the first step, not when the scene is
read.

Temperature feedback is composed, not written for a pair. Every scene
`heat_capacity` has a signal output `temperature`, its temperature at the
start of the step (`fs_system::elements::HeatCapacity::publishing`); left
unconnected it changes nothing, and the ten scenes that existed before it
give byte-identical JSON reports with it. `{"signal": port, "to": [ports]}`
copies a signal output to signal inputs. Either network takes a `shift`,
`{"arrhenius": {activation_energy_j_mol, reference_k, valid_k}}` or
`{"wlf": {c1, c2_k, reference_k, valid_k}}`, evaluated by
`fs_material::visco::temperature::TemperatureShift`; each connector then has
a signal input `temperature<e>`. In a `rigid_network` the factor multiplies
each connector's damping form (`ViscousNetwork::temperature_dependent`); in
a `viscoelastic_network` it multiplies the damping and every relaxation time
(`RelaxationNetwork::shifted`). A `temperature<e>` input can instead be held
with `prescribe` and `temperature_k`. G1, same test file:
`examples/system/self_heating_damper.json` against the scheme's exact
recursion (damping held over a step at the step's starting temperature:
relative speed and fluid temperature to 1e-11), the heat equal to the kinetic
energy lost, first-order convergence to the coupled equations (the distance
halves with the step), and the same scene held at 300 K equal to the unshifted
pair to 1e-13; a viscoelastic mount held at 330 K against its two equations
with viscosity and relaxation time both scaled (1e-9); refusals, including a
temperature that leaves the shift's band. No claim: one shift for all
connectors of a network; the feedback is first order in the step; a law is
read once per step at what the signal carries.

Heat generated between bodies. `heat_node` lowers to
`fs_system::elements::HeatNode`: `conductances_w_k` (1 to 64, one per body)
gives ports `body0`, `body1`, ... and `source`. `source` is the node port of
a join (a heater joined to it, or `heat_rate_w` prescribed on it); each
`body<k>` is a member of a join whose node is a heat capacity, or takes a
prescribed `temperature_k`. The element reports `temperature_k`, what the
node's balance gave in the last step. An optional `temperature_k` on the
element is not a state: with a heater on `source` the node's temperature is
solved in a loop, and this is where that solve starts. G1, same test file:
`examples/system/heated_plane.json` (30 W on a plane between a 50 J/K pad at
400 K and a 120 J/K disc at 300 K, 2 and 6 W/K, 400 steps of 0.5 s) against
the midpoint rule for the two bodies with the plane's balance solved
independently each step: both temperatures and the plane's to 1e-9, every
joule of the source in the two bodies; the same device with the heat rate
prescribed on `source`, no heater and no starting temperature, to the same
numbers. Two observations are read from the binary, on the scene cut to one
step and to its last two, and agree with that reference to 1e-9: the pad
cools in the first step (it gives heat up through the plane), and in the
last step the disc takes its share of the heat capacity, 120 / 170, to
2e-3. With `temperature_k` prescribed on `plane.body1` in place of the
disc, the pad at 200 s equals the midpoint rule's closed form for the rate
`G0 G1 / (G0 + G1) / C = 0.03 /s` towards `300 K + P / G1 = 305 K` to
1e-12, the plane between it and 305 K; over 2000 s pad and plane are at
305 K to 1e-9 K after 4000 steps (the kernel refused that run at step 1661
until b96d080056: a junction at rest). The starting temperature: the
scene's reports from 250, 301, 325, 600 and 5000 K, written to one path,
are the same bytes; its loop is linear, and nothing is claimed for a loop
that is not. Nine refusals: seven on reading (exit 3: a scalar, an empty
list, text or a negative number for `conductances_w_k`, an unsupported
field, a starting temperature of zero, two bodies at one body port), a
body port left unconnected (the kernel's, by name, exit 4), and a heater
on `source` with no starting temperature (the scene is admitted and its
first step refused, exit 4, naming the heater's port). No claim: the
conductances are constants; nothing reports the heat each body received
(it is in the ledger's accounts of the bodies).

`nonlinear_capacitor` takes `charge_voltage_curve` as `[charge_c, voltage_v]`
knots and an optional initial `charge_c`; `nonlinear_inductor` takes
`flux_current_curve` as `[flux_wb, current_a]` knots and optional `flux_wb`.
Their single electrical `p` ports receive current and voltage respectively.
Both lower to `fs_system::constitutive` adapters over the existing `fs-phs`
curve owners. The CLI enables the kernel's optional `constitutive` feature.
Curves retain 3–4096 strictly increasing pairs, both polarities and an interior
`(0,0)` datum. Invalid tables or unsupported initial coordinates refuse as
named scene inputs; leaving source support during a step is a kernel refusal.
No extrapolation or parameter fitting occurs. Endpoint probes evaluate the
original voltage/charge or current/flux law; the kernel exchanges their
work-conjugate finite-step means and stores the exact constitutive integrals.
Prescribed current into a nonlinear capacitor increases its charge. The
nonlinear RLC example and binary regressions check independently integrated
charge/flux equations, source work, original storage and delivered Joule heat.
Authored curves confer no material provenance, hysteresis or thermal law.

`enthalpy_body` lowers to the existing
`fs_material::phase::component::UniformEnthalpyBody` with its analytic port
tangent. It takes positive `mass_kg`, initial `specific_enthalpy_j_kg`, an
explicit `phase` (`solid`, `liquid` or `solid-liquid`), and `enthalpy_curve`
with 2–4096 knots `[h_j_kg, temperature_k, liquid_mass_fraction,
bulk_density_kg_m3]`. The material owner admits the complete monotone chart.
Single-phase charts retain their declared phase and strictly increasing
temperature; a solid-liquid chart starts solid, ends liquid, and preserves
isothermal latent intervals. Initial enthalpy is required because temperature
alone cannot locate a state on a latent plateau. Out-of-domain initial states
refuse as named inputs; a step leaving chart support is a kernel refusal.

The `heat` port receives signed heat rate and returns the original chart's
entropy-conjugate finite-step temperature. Its ledger stores `m Δh`, including
latent heat once, and records state rounding as numerical loss. Existing heat
joins, routes, conductances and boundaries connect to this port. Endpoint
reports and samples expose `specific_enthalpy_j_kg`, `temperature_k`,
`liquid_mass_fraction` and `bulk_density_kg_m3`; they do not substitute the
port's finite-step mean for endpoint temperature. Adaptive error control uses
the enthalpy coordinate, so latent storage remains visible even at constant
temperature; derived temperature, fraction and density tolerances refuse.

`examples/system/phase_change_store.json` is an authored equilibrium storage
example, not measured material data. Its law identity hashes the declared
phase and knot values in fixed order; it confers no verified material-card or
pack provenance. No phase kinetics, hysteresis, geometry change or mechanical
expansion is inferred; mass is fixed and pressure-volume work negligible.
G1/G3 real-binary tests in `tests/system_command.rs` check the heating/cooling
energy path through the latent interval, finite-body conductive equilibrium
and its entropy, adaptive storage accounting, and named input/domain refusals.

`layer_conductor` lowers to the owned
`fs_material::thermal::conduction::component::LayerConductor` and its analytic
endpoint tangent. `conductivity_a` and `conductivity_b` each contain 2–4096
`[temperature_k, k_w_m_k]` knots with strictly increasing positive temperature
and positive finite conductivity. The original piecewise-linear conductivity
integrals and contact-jump solve remain the material owner's; the CLI does not
freeze an endpoint conductivity or replace the charts with a fitted constant.

Its required `geometry` is one of `{kind: "planar", distances_m: [a,b],
area_m2}`, `{kind: "cylindrical", radii_m: [a,b], contact_radius_m, length_m}`
or `{kind: "spherical", radii_m: [a,b], contact_radius_m}`. Distances, radii,
area and length must be positive; radial traces must straddle the contact
radius. Each material retains its own temperature support. Optional
`contact_resistance_m2_k_w` defaults to zero and must be finite and nonnegative.
The optional `local_solver` defaults to `max_iterations: 80`,
`absolute_heat_tolerance_w: 1e-9`, and `relative_heat_tolerance: 1e-12`.
Iterations must be an integer in 1–1000 and heat tolerances finite and
nonnegative. These controls bound local heat continuity, independently of the
scene's interface solver and adaptive state-error controls.

Ports `a` and `b` receive temperatures and return opposite heat rates;
`heat_rate_w` reports the last accepted rate from a to b. Layers and contact
store no heat, and require no adaptive state account. The fixed-geometry,
source-free quasisteady model has no internal layer storage, conductivity
extrapolation or inferred phase-dependent transport. Authored tables confer
no material-pack authority. Temperatures outside either original chart refuse during a step.
Binary tests independently check planar, cylindrical and spherical series
resistance with finite contact resistance, an affine-k integral against a
constant-k control, named refusals, and fixed/adaptive composition with thermal
storage. `examples/system/phase_change_conduction.json` uses a finite 2000 J/K
body initially at 400 K to melt the authored store through two nonlinear
layers. Its sampled enthalpy and liquid fraction track latent storage while
the closed graph conserves the finite hot body's lost energy.

An optional top-level `materials` object prepares named, source-backed thermal
laws from existing `NormalizedMaterialCardPack` files. Each entry requires
`pack`, explicit pure `phase` (`solid` or `liquid`), `temperature_axis`,
`temperature_kind`, typed fixed `state`, `temperature_min_k`,
`temperature_max_k`, `reference_specific_enthalpy_j_kg`,
`heat_capacity_property` and `density_property`. Pack paths resolve relative
to the scene's supplied source path. The temperature convention is `legacy`,
`dimensional` or `absolute-temperature`, and must match the original source;
fixed state uses the shared `{name, value, kind}` axis parser and must not
repeat the temperature axis. Cp and density use the original caloric owner's
dimensional property keys. Optional `selection` defaults to
`single-claim-only`; `prefer-observation-backed` is also admitted.

The existing `ResolvedHeatCapacityCurve::try_new_exact` owner integrates
positive piecewise-affine Cp over the declared support and retains the
original density law. Its enthalpy reference is at `temperature_min_k`.
Explicit pure phase is an assumption supplied by the author, not a phase
transition inferred from a card label. Existing static material admission
rejects missing fixed context, hidden dynamic or frequency dependence,
independently varying thermal coordinates, incompatible quantity semantics
and source-domain exits. No extrapolation or frozen initial Cp is introduced.

An `enthalpy_body` may set `material: "name"` in place of both `phase` and
`enthalpy_curve`, retaining its required mass and initial specific enthalpy.
Its original caloric inverse supplies live temperature and density as energy
changes. A declaration may additionally select `conductivity_property`;
`conductivity_kind` defaults to `dimensional` and may explicitly be
`thermal-conductivity` for a semantic static source. Other conventions refuse.
The existing `ResolvedConductionLayer` compiles the original supported k(T)
curve. A `layer_conductor` may then set `materials: ["a", "b"]` in place of
both authored conductivity charts. Each side requires prepared conductivity;
geometry, contact resistance, local controls and the original Kirchhoff
integral solver remain unchanged. Mixing authored and source-backed fields
or naming an unknown material refuses before execution.

A declaration may also select `resistivity_property`, an original
electrical resistivity in ohm m. It is resolved once with
`resolve_conductor_state_with_property` at `temperature_min_k` and the
declared context, under the declaration's selection, and its receipt joins
the material's receipts in the report. An electrical `resistor` or
`resistor_branch` may then name the material with `length_m` and `area_m2`
in place of `resistance_ohm`. It lowers to
`fs_material::conductor::component::OhmicResistor` over the
`MaterialOhmicNode` of that resolution, bound to the declared span and the
element's geometry: `Terminals::Current` for a `resistor` in a loop,
`Terminals::Voltage` for a `resistor_branch`. Its ports and their roles are
the constant forms', so the connections are unchanged. Each trial reads the
card's `rho(T) L / A` at the temperature `heat` receives, from the source
line the node retains; no database is queried during stepping. A
temperature off the span refuses the step. The element is bound to its
material under `material_bindings`. Its report adds `temperature_k`, the
temperature `heat` received in the last step, and `resistance_ohm`, the
node's resistance there. The reports of constant-resistance elements are
unchanged.

The no-claim sentence of a scene with such a resistor names card-backed
resistances beside constant parameters and the resistors' resistivity
among the declared source laws. It ends with the resistor's limits: fixed
length and cross-section, nominal values, refused off the span, and no
thermal expansion, skin effect, contact resistance, heat storage of its own
or propagated resistivity uncertainty. The sentence is rewritten last, so
that every list the earlier rewrites built is there to extend.

Tests in `tests/system_command/ohmic.rs`, on
`examples/system/nickel_wire_heater.json`: a 1 m Nickel 200 wire of 2e-7
m^2 on 1 V for 60 s, heating an `enthalpy_body` of the same card and the
wire's own mass (1.778e-3 kg). The pack in `examples/system/nickel200/` is
the seed card `nickel-200-annealed-special-metals-2006`, compiled by
`xtask matdb-pack` (31277 bytes, two builds byte-identical). Claims declared
before the first run:
- The pack's resistivity curve is the printed table of the seed
  `properties.tsv`, knot for knot.
- After each of the 120 steps the body is within 1e-8 K of a hand backward
  step: the end temperature bisected so that `m c (T1 - T0) = dt V^2 / R`,
  with `R` the printed table's linear interpolation times `L / A`, at the
  logarithmic mean the body's port publishes. The run crosses the 373.15 K
  knot. The reported resistance is the printed table's at the reported
  temperature within 1e-12 relative, and the current is the voltage over
  it. The stored change is `m c (T - T0)` within 1e-7 J, and the ledger
  residual is within 1e-9 J.
- The same wire as a series `resistor` in a current loop with a 0.5 H
  inductance from 4 A: the inductance's lost energy is the body's gain
  within 1e-9 J, and the current decays below 1 A.
- The example through the binary: exit 0, both bindings, the resistivity
  receipt, and the no-claim sentence.
- Refusals, by name: `resistance_ohm` beside `material`; a material without
  a resistivity; an unknown material; an area of zero; a span past the
  card's resistivity (the node's refusal). 40 V, which would carry the wire
  off the span in the first step, is refused at that step (exit 4), and the
  scene's report is unchanged.

The first run refused every one of these scenes at admission: fs-material's
conductor counted the card's provenance flags (`engineering-reference-model
= 1` and the like) as unowned coordinates. fs-material now holds a
validity-only flag that is declared dimensionless and bounded to one value
(its contract, "A card's Ohmic conductor behind resistor ports"). With that,
after 120 steps the body is at 413.94 K, and the wire reads 413.54 K (the
logarithmic mean), 0.7611 ohm and 1.314 A. The stored change is 97.94 J
and the ledger residual 1.8e-15 J. In the loop, 4 A falls to 0.568 A in 40
steps, and the inductance's 3.9193 J is the body's gain within 2.3e-13 J. The
span refusal is the card's own: it has no resistivity claim at 1500 K.

No claim for a card-backed resistor beyond the node's: nominal values with
the card's uncertainty retained but not propagated, fixed geometry, DC
conduction only, and one temperature for the whole conductor. The wire and
its lumped body are adiabatic: no convection, radiation or conduction to a
support.

A declaration may also select a liquid's viscosity: a
`dynamic_viscosity_property` in Pa s, or a `kinematic_viscosity_property`
in m^2/s, whose value times the declaration's `density_property` is then
the viscosity; naming both refuses. The claims are resolved once with
`resolve_material_state_point` at `temperature_min_k` and the declared
context, under the declaration's selection, and their receipts join the
material's. A `hydraulic_resistor` may then name the material with
`radius_m` and `length_m` in place of `resistance_pa_s_m3`. It lowers to
`fs_material::fluid_transport::laminar_pipe::LaminarPipeComponent` over the
`MaterialLaminarPipe` of that resolution, bound to the declared span and the
element's geometry. Its hydraulic ports are `EffortIn`, the constant
branch's roles, so the connections are unchanged, and it has a heat port.
Each trial resolves the same pinned claims through the card at the
temperature `heat` receives: the flow is `pi r^4 dp / (8 mu L)`, and all of
the viscous heat leaves through `heat`. A temperature off the span refuses
the step. The element is bound to its material under `material_bindings`.
Its report adds `temperature_k`, the temperature `heat` received in the last
step, and `viscosity_pa_s`, the card's viscosity there. The reports of
constant-resistance elements are unchanged.

The no-claim sentence of a scene with such a pipe names card-backed pipes
beside constant parameters and the pipes' viscosity among the declared
source laws, and ends with the pipe's limits: fully developed,
incompressible Hagen-Poiseuille flow, laminar by assumption with no Reynolds
number checked, all of its heat at one temperature, and no entrance length,
wall slip, pressure-dependent viscosity, heat storage, heat carried by the
flow or propagated viscosity uncertainty. It is rewritten after the
resistors' sentence.

Tests in `tests/system_command/laminar_pipe.rs`, on
`examples/system/shell_s2_oil_line.json`: a 1 m line of 0.5 mm radius on a
fixed 1e5 Pa for 90 s, carrying Shell Heat Transfer Oil S2 while a 200 W
heater warms an `enthalpy_body` of 0.1 kg of the same card, the well-mixed
inventory of a recirculating loop, into which the line's heat goes too. The
pack in `examples/system/shell_s2/` is the seed card
`shell-heat-transfer-oil-s2-2011`, compiled by `xtask matdb-pack` (16604
bytes, two builds byte-identical). Claims declared before the first run:
- The pack's kinematic-viscosity and density curves are the printed tables
  of the seed `properties.tsv`, knot for knot.
- After each of the 180 steps the reported flow is
  `pi r^4 dp / (8 rho nu L)`, with `rho` and `nu` the printed tables' linear
  interpolation at the reported temperature, within 1e-12 relative; the
  reported viscosity is `rho nu` there and the heat is the flow times the
  drop, both within 1e-12. The reported temperature lies between the oil's
  at the step's two ends, the flow rises at every step, and the run crosses
  the 373.15 K knot inside the span.
- The heater's work is 18000 J within 1e-9 J, the oil's gain is that work
  plus the line's heat within 1e-6 J, and the ledger residual is within
  1e-6 J. The last step's Reynolds number, by hand, is below 500.
- The example through the binary: exit 0, both bindings, the viscosity and
  density receipts, and the no-claim sentence.
- Refusals, by name: `resistance_pa_s_m3` beside `material`; a material
  without a viscosity; one with both; a dynamic viscosity the card does not
  have (the card's `UnknownProperty`); an unknown material; a radius of
  zero. A 2 MW heater, which would carry the oil off the span in the first
  step, is refused at that step (exit 4) with the line named, and the
  scene's report is unchanged.

Two corrections, both to the test, came from the first two runs; every
per-step claim passed in both. A source's `energy_in_j` is the energy into
it, so the heater's work is its negative (-18000 J was reported). And
fs-system's heater books that account as stored energy, so the ledger's
total stored change is the oil's gain less the heater's work: the line's
heat. The oil's gain is now its mass times its specific enthalpy from the
material's datum, and the ledger's total is checked against the line's heat.
With those, after 180 steps the oil is at 398.49 K, and the line read
398.26 K, 3.016e-3 Pa s and 8.137e-7 m^3/s, about seven times the flow at
313.15 K (1.155e-7 m^3/s by hand), at a Reynolds number of 273. The line's heat is 3.5726 J against
the heater's 18000 J, and the ledger residual is 0.

No claim for a card-backed pipe beyond the pipe's: nominal values from four
knots joined linearly as the card states them (Shell's printed table falls
by more than a factor of five in kinematic viscosity between 313.15 K and
373.15 K, so the interpolant is coarse there), fixed geometry, and one
temperature for the whole liquid. The oil and its line are adiabatic.

Preparation admits at most 64 material declarations, 4 MiB per pack and
64 MiB of total raw pack data. Pack decoding, source queries and receipt
construction occur once before stepping; components own the admitted laws,
so changing an external file cannot change an admitted native scene. The
JSON report retains actual normalized pack, exact byte, card and caloric
identities, original selected claims with provenance and uncertainty, and
source-query receipt hashes, context, selected claim and policy. Typed query
axes use the quantity owner's canonical byte descriptors. Filename spelling
does not confer material identity. These are preparation receipts, not new
queries at every trial; they do not create durable run or replay identity.
Reported `uncertainty_propagated` is false: source uncertainty is retained,
and no output uncertainty interval or experimental qualification is inferred.

Prescribed table inputs now pass their event times to the same kernel driver
as component-owned sources. Scalar inputs and slider endpoint spans use their
table's knots; vector and stream inputs use the sorted, deduplicated union
of all coordinates' knots. Both fixed and adaptive intervals end at the next
event, preserving pulse timing and time-varying transmission changes under
coarse requested steps. Constants, sines and one-knot tables have no events;
smooth-input accuracy still depends on the selected step and tolerances.
Regression scenes compare pulse impulse and first moments, vector-input
timing and variable-ratio rotations against independent calculations.

Real-binary regressions in `tests/system_command.rs` independently integrate
affine Cp and k, check evolving density, heating entropy and closed-network
energy/entropy equilibrium, and exercise dimensional and semantic conductivity
sources. They check content identity across renamed files and changed laws,
named source/context/domain refusals, and native rollback at source support.
The fixtures identify their analytic laws as authored synthetic data.

An optional `adaptive` object selects the kernel's checkpoint-based
`step_adaptive` path. It declares `order` (default 1, range 1–32),
`min_step_s` (default 1e-12, positive and no larger than `step_s`),
`max_attempts` (default 32), and `tolerances`. Every dynamic state coordinate
and source `energy_in_j` account needs exactly one `element.state_field`
entry with finite positive `absolute` and finite nonnegative `relative`.
Unknown, omitted, duplicate, derived-voltage/current or stateless accounts
refuse at scene admission. Mass/inertia/linear-inductor coordinates are both
controlled; nonlinear storage uses its actual charge/flux coordinate.

A `gas_volume` gives `mass_kg`, `energy_j`, `volume_m3` and one
`carried<i>_kg` for each carried quantity: the fields of what it holds. (The
report's `carried<i>` are fractions and are not accounts.) A closed
`gas_cavity` gives `volume_m3` and `temperature_k`; its pressure follows from
those two. A cavity with `stream_mass_tolerance_kg` additionally requires
`mass_kg`, `energy_j` and `species<i>_mass_kg` for every species in its
immutable stream catalog. These are native endpoint inventories, not
instantaneous transport rates or mass fractions. `energy_j` is mass times
specific internal energy in the original species' caloric datum, the same
quantity stored by the streaming owner. Independent mass/species accounts
remain mandatory even when a large formation-energy offset dominates this
energy's relative scale. Species accounts retain their identifiers across
active-mixture reordering, depletion and re-entry, measuring an absent
species as zero. No species references are leaked or indexed by a changing
active mixture. The original full-step/two-half-step metric compares these
coordinates with the explicitly declared tolerances; the native transfer,
source admission and conservation audits remain unchanged.

A `conduction_body` gives one account for its whole field: `temperature_k`,
or `specific_enthalpy_j_kg` for a body whose state is specific enthalpy. Its
error is the largest change of a vertex between the full step and the two
half steps; its scale is the largest magnitude of a vertex of the start and
of the refined end. A `modal_structure` gives one account,
`energy_norm_sqrt_j`. Its error is `sqrt(sum_k (dv_k^2 + (w_k dq_k)^2) / 2)`
of the difference of the two ends; its scale is the larger of that norm of
the start and of the refined end. The `w_k` are read from the structure's
model when the scene is built, into one slice leaked once for each structure.

The driver trusts the declared `order` when it grows the step, so a scene
that declares an order above that of a kind it accounts is refused, with
the element's name, its kind, the kind's order and the declared one:
- `conduction_body`: 1. It steps by backward Euler.
- `modal_structure`: 2. Its step is exact for a held force, and a force that
  varies within a step is held, which leaves the coupled step at order 2.
- `gas_volume`: 2, the trapezoidal rule. A closed `gas_cavity` without
  published observations: 2, as measured. A cavity with `publish: true`: 1,
  because feedback reads its accepted start-of-step state.
- Streaming `gas_cavity`: 1. Its native step transports species and enthalpy
  from the initial state, then applies heat and volume work. Declaring order
  2 is refused even if the particular scene happens to exchange no material.

The following original four comparisons were measured with a debug
build of 1afbe6e1e8 (md5 d8958a0070e9adae894d437b78a55166): five fixed
steps, each half the one before, each end state compared with a run at a
much smaller step. The error fell by these factors at each halving:
- two modes driven by a 150 Hz sine force through one attachment: 4.07, 4.02,
  4.01, 4.01; the same two modes pushed by a mass on a spring: 3.75, 3.94,
  3.99, 4.01;
- `steel316_heated_bar.json`: 2.37, 2.26, 2.17, 2.14; the enthalpy bar: 2.01,
  2.02, 2.03, 2.07;
- `pneumatic_cylinder.json`: 5.68, 4.34, 4.08, 4.03; `n2_gas_spring.json`:
  4.00, 4.00, 4.00, 4.01.

Six kinds have no error account. A scene with one is refused under
`adaptive` by the element's name, and the refusal gives the reason:
- `slider`, `friction_interface`, `hertz_patch`, `contact_interface`: the
  force jumps where the element sticks, slips or strikes. An estimate by
  step doubling falls only as the step there, whatever the declared order,
  so these need the event located (bead rc-1109 .5.8), not an account.
- `sliding_interface`: its law's state is an associated type of fs-tribo's
  `TangentialLaw` and is not given as numbers.
- `thermal_timeline`: its cells are born and joined at events, so a full
  step and two half steps compare only past the same events.

Rigid and viscoelastic networks require four vector/rotation accounts per body:
`element.body<i>.position_m`, `velocity_m_s`, `angular_velocity_rad_s` and
`orientation_rad`. Positions and linear velocities are in world axes, and
angular velocities in the body's own axes, evaluated through its original
mass properties. Each viscoelastic branch additionally requires
`element.connector<i>.branch<j>.amplitude_sqrt_j`, covering all six signed
amplitudes in the original material basis, including currently unloaded rows.
A derived branch energy cannot substitute for its memory: opposite amplitudes
store equal energy and produce different forces.

Vector accounts use the Euclidean norm of the coarse/refined difference, with
the larger initial/refined vector length as the relative scale. Rotation uses
the shortest SO(3) angle between coarse and refined quaternions, with the
initial-to-refined angular displacement over this interval as the relative
scale. Quaternion sign changes and the choice of world orientation do not
alter this metric. Only temporary metric copies are normalized; accepted
native state bits stay untouched. Scaled deterministic norms and a chord-based
angle retain small differences without subtracting near-one dot products.
Invalid or unrepresentable metric inputs refuse the trial through the kernel.
The kernel's `ErrorNorm::include_error` combines these physical distances with
the existing scalar accounts, preserving its invalid-data poisoning behavior.

The scalar metric compares accepted coarse/refined checkpoints, scaling each
difference by `absolute + relative * max(|initial|, |refined|)`. Source accounts
use trial work increments relative to the initial checkpoint. The kernel owns
the Richardson divisor, same-end-time checks, retries, cancellation and full
rollback; the CLI adds no integration. It retains the audited two-half-step
solution, counts all trial solves and caps suggested intervals by `step_s`
and the remaining duration. An externally capped final interval alone may
lower that call's minimum to the remaining duration; rejected accuracy trials
cannot shorten it further. An adaptive failure reports the original accepted
time/step with exit 4 (`system-adaptive`), or the cancellation exit for a
cancelled kernel step.

Adaptive JSON adds order, attempts, trial_steps, last_error_norm,
max_error_norm and suggested_dt_s; fixed-mode output is unchanged. The default
order is 1; order 2 is selected only under a smooth second-order model
assumption. Estimates remain conditional at curve knees or discontinuities.
They are local to declared coordinates and source-work increments, not global
error bounds or separate accumulated dissipation tolerances. Physical
energy/entropy audits remain in force.
The analytic loaded-oscillator example tests phase improvement with tighter
tolerances, source-work closure, attempt exhaustion with rollback, named
tolerance refusals and an externally capped final interval below the floor.
`adaptive_suspension.json` and `adaptive_viscoelastic_mount.json` add complete
native body and memory controls. Their regressions compare projected rigid
motion to an independent oscillator and Maxwell evolution to an independent
two-mode solution, check complete-account admission and atomic trial rollback,
and resume both adaptive scenes through separate CLI processes with identical
continued reports. These estimates do not extend adaptive support to the
slider or gas-volume state families.

A `transformer: [effort_in_port, flow_in_port]` connection with finite nonzero
signed `ratio` lowers directly to the kernel's power-preserving transformer.
It may connect distinct power domains and obeys `f_b = -ratio * f_a` and
`e_a = ratio * e_b`; endpoint roles and widths are checked by the kernel.
Parallel RLC and geared-oscillator scenes in `examples/system/` exercise these
paths; `tests/system_command.rs` compares them to independent midpoint
references, including source work, resistor heat and reflected stiffness.

A `power_map: [effort_in_port, flow_in_port]` takes a nested `matrix` with
one row per coefficient of the second port and one column per coefficient
of the first. Exact rectangular shape and finite coefficients are required.
The row-major values lower to `SystemBuilder::power_map`, which owns the
metric adjoint, port admission and power audit. Ordinary ports obey
`f_b = -P f_a` and `e_a = P^T e_b`; coefficients retain their SI conversion
and sign. Heat, stream and signal ports refuse. Rank-deficient maps leave
unmapped directions free. The projected-suspension scene and binary tests
check the three-dimensional owner against an independent oscillator solution,
free transverse motion, signed/scaled maps, energy closure and refusals.
A constant map does not infer geometry or follow a rotating attachment.
`power_map: [[{"port": effort_in_port, "matrix": ...}, ...], flow_in_port]`
maps several effort-in ports onto one flow-in port, each member through
its own matrix (no `matrix` beside the members). It lowers to
`SystemBuilder::power_map_members`: the flow-in port receives
`-sum_k P_k f_k` and each member `P_k^T e_b`. The `hertz_patch` tests use
it from a body's `force0` and `torque0`; a member's shape and a matrix
beside the members are refused.

A `resistance_matrix` element takes `domain` (`translation`, `rotation`,
`electrical` or `hydraulic`) and a finite square `matrix` of 1 to 64 coordinates,
in SI effort per flow (N s/m, N m s/rad, ohm or Pa s/m³). It lowers to the existing
`fs_system::elements::Resistance` with its analytic tangent; the owner
requires exact symmetry and positive definiteness. Its vector port `u`
receives flow and returns `R u`; all absorbed `u^T R u` leaves its mandatory
`heat` port. Prescribed flows follow the existing attachment-flow sign
convention. It has no state or adaptive error account. Last-step probes are
`u<i>.force_n`, `u<i>.torque_n_m`, `u<i>.voltage_v` or `u<i>.pressure_pa`,
plus `heat_w`; before
the first step these are null. `examples/system/anisotropic_damping.json`
connects a full off-diagonal damping tensor to a 3-D rigid body through a
power map and sends its heat to a case. Binary regressions check independently
diagonalized decay modes, position, cross-axis motion, last-step efforts and
all lost kinetic energy against stored heat, translation, rotation and electrical
domains with adaptive stepping, matrix admission and mandatory heat wiring. This is a
constant linear resistance; no temperature or geometry dependence is inferred.

A member of a `join` or `common_effort` list may be written
`{"port": element.port, "ratio": r}`. If any member is, the list lowers to
the kernel's `common_flow_ratios` (or `common_effort_ratios`), with ratio one
for the members written as plain ports: each member sits behind its own
ideal transformer, so one node carries several loads at different ratios and
in different power domains. The node port takes no ratio; a zero ratio, a
heat port or a wrong role is refused by the kernel. Scene:
`examples/system/rack_and_pinion.json`, a pinion inertia with a motor torque
and a bearing directly and a rack's spring, friction and load at the pinion
radius. `tests/system_command.rs` compares it with the midpoint rule for the
pinion's one equation with reflected stiffness and friction (angle to 1e-10
of itself), the motor's work, the load's received work and the heat, and
checks the refusals (a ratio on the node port, a zero ratio, an unknown or
missing field, the same list without ratios).

Gas. `gas_volume` and `restriction` lower to the kernel's `GasVolume` and
`Restriction` (crates/fs-system/CONTRACT.md, streams): a well-mixed volume of
perfect gas with constant heat capacities, and a linear restriction whose
flow carries the enthalpy and carried quantities of the side it leaves. A
volume's `stream` port is a node of a `join`, as its `heat` port is; with
`wall: true` it has a port `p` that joins a mass as a member with the face
area as its ratio. `prescribe` takes `stream` on a volume's stream port (one
waveform each for mass rate, enthalpy rate and every carried rate, into the
volume) and `contents` on a restriction's end held from outside (pressure,
specific enthalpy, carried fractions). A report gives a volume's pressure,
temperature, mass, volume and `carried<i>` fractions, and a restriction's
mass and enthalpy rates over the last step. Under `adaptive` what a volume
holds are error accounts (above). Scene: `examples/system/pneumatic_cylinder.json`, a tank
feeding a cylinder through a valve, with a piston, a spring load, the outside
pressure, a seal and a barrel that takes the seal's heat and exchanges heat
with the chamber's gas. `tests/system_command.rs` compares it with an
independent RK4 integration of the cylinder's seven equations: in mid-stroke
at 0.3 s the errors at steps of 0.2 and 0.1 ms are 3.3e-8 and 8.1e-9 (ratio
4.0), and at 3 s 4.9e-9; no step is shortened; the gas the tank lost is in
the chamber (1e-12), the chamber's volume is the piston's face times its
position, the outside received 1 bar times the swept volume and the gas
holds the spring and the outside pressure. A second test fills a vessel from
a prescribed stream (355.5 K from a 300 K line, the closed form to 1e-10)
and from a supply held at 2 bar through a restriction (2 bar to 1e-9 and
350 K), and checks fourteen refusals. A third runs the cylinder over 0.5 s
with one carried quantity under `adaptive`, every tolerance but the two
volumes' too loose to bind. With one of a volume's four accounts tight alone
(1e-9 of the size of what it measures, against a tenth) the run takes more
accepted steps than with all four loose and rejects a trial: 3342, 4294,
4004 and 3342 steps for mass, energy, volume and carried mass against 200,
when this was written. With all four tight it ends 1.7e-8 from a run at a
fixed step of 20 µs, against 2.4e-6 with all loose. A scene without the
chamber's carried mass is refused by that account's name. Limits: one gas for all joined
volumes, unchecked; constant heat capacities. Source-backed closed and
streaming gas instead use `gas_cavity` below.

`modulated_restriction` lowers to the same native `Restriction` with
`modulated()`: an ideal linear gas valve, with stream ends `a` and `b` and
a dimensionless scalar signal input `opening`. Its definition accepts the
same `conductance_kg_s_pa`, `carried` or `stream_basis` fields as `restriction`.
The mass rate from `a` to `b` is `conductance_kg_s_pa * opening * (p_a - p_b)`;
its enthalpy and carried rates use the donor selected by that pressure
difference, including flow reversal. Zero opening shuts all material and
enthalpy transport; one gives full conductance. The native proposal refuses
nonfinite openings and values outside `[0, 1]` at runtime, before exposing
outputs or accepting a step; it does not clamp the command.

Connect an ordinary signal source or control law to `valve.opening`, or use
`{"prescribe": "valve.opening", "opening": waveform}`. Prescribed opening is
a point sample at the start of each proposed step, held for that step, with
table knots registered as events. A different quantity key is refused at
scene construction. The valve has no stored state or adaptive error account;
its attached storages retain all their required accounts. Its held opening
limits `adaptive.order` to 1, even if the rest of the scene admits order 2.
The native stream law, source identity and ordinary kernel connections own
all transport; the CLI adds no valve-specific integration rule.

Reports give the actual accepted `opening`, `mass_rate_kg_s`,
`enthalpy_rate_w` and `carried<i>_rate_kg_s` in the immutable stream catalog
order, with positive rates from `a` to `b`. Before the first accepted step
these observations are `null`. Ordinary `restriction` retains its existing
two reported rates. Checkpoints include the native modulated-law identity
and the ordinary signal or prescribed-waveform identity. Scene
`examples/system/modulated_n2_stream_exchange.json` switches a source-backed
N2 exchange through shut, full and partial openings, with pressure reversal;
the companion CLI tests check native constitutive rates and donor enthalpy,
mass/species/energy closure, prescribed and connected command parity,
checkpoint continuation and refusal without output mutation. This valve
models linear conductance, not actuator mechanics or a choked nozzle.

`gas_cavity` lowers to `fs_gas::component::GasCavity`: a uniform,
frozen ideal-gas mixture, closed by default, whose calorics and pressure come from canonical
species, NASA-9 and transport packs (`xtask matdb-pack`). The scene gives the
`gas` record (`thermochemical T_K p_Pa mole|mass N species fraction ...`),
one `sources` triple of pack paths per species (relative to the scene),
`volume_m3`, the caloric bracket `temperature_min_k` and `temperature_max_k`,
and optionally `energy_tolerance_j_kg` (1e-7), `max_iterations` (1 to 128),
`insulated`, `publish` (false), and `stream_mass_tolerance_kg`. Port `p` receives the compression flow [m3/s], positive when
the cavity shrinks, and returns the step's work pressure. `prescribe` takes
`flow_m3_s` with that sign, like an accumulator's. As a `join` member
`{"port": "cavity.p", "ratio": area_m2}`, a mass moving the positive way
enlarges the cavity, as with a `gas_volume` wall. Port `heat` (absent when
insulated) is a heat capacity's. The closed owner's discrete-gradient step changes
the entropy only by the heat over its mean temperature. Every step resolves
the packs at its end state, including the transport claims, which no
equation uses. A state outside any card's validity (the seed-v1 N2
transport card holds 75 to 101.325 kPa and 200 to 1000 K) is refused at
admission (exit 3) or by the step that would reach it (exit 4). So is a
bracket that spans two NASA-9 charts (N2's split at 1000 K). Reports give
temperature, pressure, density, volume, mass and specific internal energy.
Under `adaptive` a closed cavity's volume and temperature are error accounts (above). Its
state has fs-gas's codec, three words (volume,
temperature, pressure) on a reference bound whole, so `--checkpoint` saves it:
`tests/system_command/checkpoints.rs` saves `n2_gas_spring.json` at 0.125 s
and resumes it in another process to the report of a run that pauses there,
and its checkpoint is refused by the scene with another gas temperature,
volume or temperature bracket.

`publish: true` opts into the native owner's scalar signal outputs
`pressure` [Pa], `temperature` [K], `mass` [kg] and `volume` [m3]. They read
accepted state at the beginning of a proposed step, including on retries,
and carry no physical energy. Publication works for closed, insulated and
streaming cavities and changes neither their physical port law nor their
state update. The published layout participates in checkpoint identity.
Reports retain the accepted end-state coordinates (`pressure_pa`, etc.);
a controller consumes the start-state signals instead. Published cavities
conservatively limit adaptive order to one.

`examples/system/pressure_regulated_n2.json` composes two source-backed
nitrogen cavities, a pressure reference, an affine feedback law, an explicit
signal limiter and a modulated restriction. The valve command follows measured
receiver pressure through full-open, partial and closed operation. The CLI
regression calculates each command and transport from the old accepted gas
state, checks scheduled reference changes and total inventory/energy closure,
and resumes the same graph through a durable checkpoint. The scene and loader
introduce no controller-specific or gas-specific integration code.

Setting the finite positive `stream_mass_tolerance_kg` opts into the native
owner's material-stream mode. It adds `stream`, carrying mass rate,
enthalpy rate and each catalog species' mass rate, all positive into the
cavity. The owner retains the native species inventory and caloric transfer
solve; the CLI evaluates no gas law. This mode is registered without an
analytic tangent, so the kernel differences its proposal when solving a
loop. `insulated` and streaming are mutually exclusive; prescribe zero
`heat_rate_w` on `heat` for an adiabatic open cavity. The transfer tolerance
does not weaken the kernel's independent total/species mass audits.

A `restriction` or `modulated_restriction` may give
`stream_basis: "cavity.stream"` instead of `carried`. It is built by `Restriction::for_stream` from that declared
stream port, preserving its complete source identity, enthalpy convention
and ordered species coordinates. Referenced cavities are built before such
restrictions, independently of authored element order. The reference names
a streaming `gas_cavity`; an unknown element, another port/kind, a closed
cavity or simultaneous `carried` is refused. The reference declares a basis,
not a connection: ordinary `join`/`common_effort` entries still wire both
restriction ends. The kernel refuses different species catalogs, source
laws, enthalpy references or coordinate orders, even when widths match.

Streaming reports additionally give `energy_j` in the native species datum,
`species<i>_mass_kg` and `mass_fraction<i>`, measured from the accepted inventory in the
original stream catalog order. The JSON element's `stream_species` array
names those coordinates. A depleted species retains its ordinal and reports
zero until it re-enters; active mixture reorderings do not rename accounts.
Total mass and each species' window balance use the existing kernel ledger
coverage and residual fields below. Restrictions carry the donor's enthalpy
and composition in either flow direction. Stream entropy is not carried by
the v0 port, so mass/energy closure is not an entropy or passivity claim.
Streaming adaptive integration uses the common step-doubling driver with
order 1 and the complete volume, temperature, total mass, energy and named
species mass accounts above. The estimates control local temporal error;
they do not certify global trajectory error, reaction physics or a material
law outside its source domain. Caloric solve tolerances must still resolve
the requested state accuracy.

`examples/system/n2_stream_exchange.json` connects two source-backed nitrogen
cavities through an identified restriction. Heating the initially
lower-pressure vessel reverses the material flow. The focused tests in
`tests/system_command/gas.rs` compare every accepted endpoint against native
paired transfer followed by native heat integration, check each species and
total-mass ledger, and compare CLI/library reports. An authored two-species
fixture exercises independent composition coordinates. A checkpoint at
0.375 s resumes in another process to the same complete report, and changed
stream tolerance or source association refuses the old saved state.

`examples/system/adaptive_n2_stream_exchange.json` gives the same source-backed
exchange an explicit error budget. Focused adaptive regressions compare
the trajectory with independent thermochemical equations, require every
inventory account, exercise species-controlled refinement and continuation,
and refuse a declared order above one. These are authored numerical checks;
their execution results must be recorded for the corresponding revision.

Tests in `tests/system_command.rs`, all on the seed N2 packs committed in
`examples/system/n2/`:
- 1 L of N2 heated at fixed volume ends at the temperature the McBride
  (2002) energy integral gives for the heat (to 1e-7 K), with the heat
  boundary's 40 J stored.
- An insulated litre enlarged by 15 % ends on the NASA-9 isentrope (to
  1e-7 K), and its port's work equals the internal energy it lost.
- `examples/system/n2_gas_spring.json`, a 1 kg piston ringing on 0.1 L of N2,
  matches the adiabatic period. The prediction uses the McBride γ at 300 K,
  the second-order amplitude correction (γ + 1)(2γ − 1)a²/48 for p V^γ held,
  and the midpoint step's (w dt)²/12, and agrees to 1e-6. Its ledger closes.
- Under `adaptive`, that device over 0.15 s with every tolerance but the
  cavity's two too loose to bind: its volume tight alone, and its
  temperature tight alone (1e-8 of size against a hundredth), each take
  more accepted steps than both loose and reject a trial (296 and 220 steps
  against 60, when this was written); both tight end 1.4e-6 from a run at a
  fixed step of 25 µs, against 2.8e-5. A scene without the temperature's
  tolerance is refused by that account's name.
- Seven admission refusals (record, missing pack, insulated, iterations,
  unknown field, a start outside the transport card, `adaptive` with no
  tolerance for the cavity's volume) and two run refusals (compression past
  101.325 kPa, a bracket reaching 1000 K).

No claim: the gas chemistry is frozen and ideal, with no reactions,
condensation, real-gas equation of state, internal waves or wall heat capacity.
Material exchange occurs only through explicitly connected or prescribed
stream ports. Transport cards are resolved but do not determine an authored
restriction's conductance. The packs are the seed-v1 cards, so a
scene's states must stay inside their validity.

Stream reports expose the kernel's independently measured inventory accounts.
Each element ledger adds `has_streams`, optional `mass`, and an ordinal
`carried_kg` array of optional accounts. Accounts contain `port_in_kg`,
`stored_change_kg`, `balance_defect_kg` and `audited_steps`; compare that
coverage with the result's `ledger_steps`. Boundaries add signed
`mass_in_kg` and `carried_in_kg`. The `connections` array reports energy,
mass and carried defects under `kernel_index` (kernel declaration order,
excluding prescribed boundaries). Totals add `mass_residual_kg` and the
ordinal `carried_residual_kg` array, directly from the kernel's closure
queries. An unavailable measurement or residual is JSON `null`, never
zero; text reports explicitly say unavailable. A partial account retains
its measured steps but cannot prove whole-window closure. No-stream scenes
have null mass closure and an empty carried array. The kg units apply to
this CLI's gas mass-fraction coordinates; arbitrary kernel coordinates
may use other units. Matching ordinals does not establish species identity.
Binary regressions check a prescribed vessel fill, two distinct carried
fractions through a restriction, boundary delivery, interface defects,
coverage and the absence of a mass claim for a mechanical-only scene.

A heat receiver may be named by several routes. Temperature
inputs joined to a heat capacity, and route sources, start from the initial
temperatures. Examples and their checks: `examples/system/README.md`; tests:
`tests/system_command.rs` (the DC motor scene, electrical, rotational and
thermal, against the monolithic midpoint rule for its two coupled equations,
with a cross-domain join refused by name; an RLC loop ringing down and a
torsion pendulum under a constant torque (the examples `rlc_loop.json` and
`torsion_pendulum.json`) against the same midpoint reference
in their own units; a spring end pulled at +1 m/s moving its mass the way it
is written; the driven oscillator against the
monolithic midpoint rule through the binary, the heated body against its discrete
closed form, the quarter car's road work against motion plus heat and its
70/30 heat split, library and binary byte-identical, eight refusals). No
claim beyond the kernel's: lumped elements with constant parameters or authored
nonlinear electrical storage curves, authored linear modal structures,
fs-thermal enthalpy cells stepped by their owner's explicit rule and
dry friction with authored coefficients or the one cited rosin fit;
no material-card resolution, geometric contact, impact or phase change;
fixed mode has no step-size error control, while
adaptive mode has the scoped numerical estimate described above. The experimental
workflows keep their existing request/result schemas, numerical limits and
exit classes; dispatch does not turn them into ledger-backed `.fsim` solves.
All commands recognize one global `--json` flag, at any position, and reject
duplicates before doing work. The file-driven coupled commands retain native
OS path operands. Project/IR commands keep their UTF-8 grammar, with encoding
refusals rendered in the requested output mode. Both forms of global help
include the experimental workflows and their execution boundary.

`run_with_context` and `run_os_with_context` accept `CommandContext` for host
resources. Cooling UQ and component allocation require an explicit absolute
`cooling_worker` path; help and argument admission require no worker. Without
one, execution returns `cooling-worker-required` and exit 5 before reading
inputs or reserving checkpoints. Relative worker paths return
`cooling-worker-path` and exit 3. The library never relaunches an embedding
host by inferring that it is FrankenSim. The binary supplies its running
image (`/proc/self/exe` on Linux); embedders supply a trusted FrankenSim image
that remains unchanged for the invocation. Child-process watchdogs, output
caps and drain behavior are unchanged. Every sampling/design variant launches
that same worker, and resumable UQ hashes its bytes into the existing model
identity. Checkpoints therefore transfer between the binary and embedded
dispatcher only when they use the same worker bytes, model and sampling plan.
No new checkpoint format or executable-authenticity claim is introduced.

The v0 grammar is intentionally small:

```text
frankensim [--json] validate <project.fsim|project.json>
frankensim [--json] import <project> <source>... <ledger.db> --unit <unit> --max-hole-edges <n>
frankensim [--json] import <project> <source>... <ledger.db> --unit <unit> --step-root <id> --target-h <spacing>
frankensim [--json] solve <project.fsim|project.json> <ledger.db>
frankensim [--json] solve --resume <run-id> <ledger.db>
frankensim [--json] report <run-id>
frankensim [--json] package <run-id>
frankensim [--json] compare <left-run> <right-run> [<ledger.db>]
```

`report` (and `run`) also export `<run>.field.vtu` (driver v33+): the
published tetrahedral mesh with nodal `temperature` and per-cell
`region_label`. The bytes are the conduction stage's retained
`solve-conduction-field-vtu` artifact, which the conduction receipt names as
`field_artifact`, and they are re-hashed on export.
`import` takes one source per project geometry row and binds them in
declaration order; a count mismatch refuses `cli-import-source-count`, and a
swapped pair refuses on the pinned source hash. A faceted-STEP import names
one root entity and takes exactly one source.
`--json` may appear once at any position. Unknown flags, duplicate/missing
operands, mixed mesh/STEP policies, non-integer repair/root values, and
non-finite or non-positive STEP spacing are refused. Project inputs are capped
at 16 MiB before parsing.
`.fsim` selects the s-expression spelling and `.json` the JSON spelling;
unknown extensions are refused rather than guessed. A project file may be laid
out by hand: line breaks, spaces, comments and units are free
(`fs_project::parse_file`), and its project hash is that of the canonical
text, which is what a ledger keeps.

`validate` invokes the strict `fs-project` reader and all of its recognition
and semantic checks. A successful result reports the canonical project hash,
schema version, zero findings, and the exact authority class
`structural-project-admission`.

`report` and `package` execute against a run whose seven stages are all
sealed (an incomplete run refuses `cli-report-run-incomplete` and names the
next stage). Before either verb reads a byte of the retained report or
package, it proves the run by **sealed evidence**: the driver-state chain is
re-attested exactly as resume does (row identity, driver version, exact
lineage edges, intact edge seals, recovered card packs reproducing the run
identity), every retained receipt is re-hashed against the hash the sealed
driver state recorded, and the conduction operation's retained outputs are
taken from the sealed operation itself with their kinds checked. Exports never
replay physics; only `solve --resume` re-executes retained stages, because it
continues computing from the verified state. The report result discloses this
as `"verification":"sealed-evidence"` next to
`"authority":"projection-of-retained-receipts"`. MEASURED 2026-09-02: with the
replay, `report`/`package` on the heatsink example cost twice the solve
(3.4 s of a 4.2 s validation was re-solving conduction).

`compare <left-run> <right-run> <ledger.db>` diffs two completed runs of the
same project by their retained receipts and, like the other export verbs,
never replays physics. Both runs go through the resume loader and the report
receipt binding above; the rows are read from the retained QoI receipt (values,
colours, requirement outcomes, the eight budget terms), the material-resolve
receipt (pack-set root and per-kind card identities), and the seven stage
receipts. A stage row is `unchanged (same receipt)` when the hashes agree,
`unchanged (same inputs; differs only by binding keys)` when the two receipts
differ in no top-level key but `run`, `project_hash`, or `import_op` (which
run, project, and import op the receipt belongs to, not what the stage
computed), and `changed` otherwise; the differing keys are listed so the
reader can see why. A design change (another card pack, limit, fidelity, or
geometry import) is a different canonical project, so the two project hashes
are reported side by side with `same_project` and a changed hash is one of the
rows. The result carries `"authority":"projection-of-retained-receipts"` and a
no-claim: a changed value is a change between two Estimated candidates, not a
verified effect. Refusals: no ledger operand (`cli-export-ledger-required`), a
missing ledger (`cli-export-ledger-missing`), an unknown or incomplete run (the
solve loader's own codes), two runs with no common requirement to diff
against because their QoI names or requirement identities differ
(`cli-compare-project-mismatch`, naming both project hashes), and a receipt
whose shape cannot be read (`cli-compare-receipt-shape`). Comparing a run with
itself reports `changed:false` and no row marked changed. MEASURED 2026-09-02:
the hostile foam twin of the reference project (rebound to a 0.04 W/mK card
under the same chemistry key) shows exactly one material card change, a hotter
maximum with a smaller nominal margin, both verdicts `indeterminate`, and five
of seven stages changed (`import-verify` and `assign` differ only by binding
keys); a merely renamed project shows the hash change and a bit-identical QoI.

### Cooling-network answers in words

Without `--json`, `cooling-network` (with `resistance-design`),
`cooling-network-uq` and `cooling-component-design` print their result in
words, and so does `run` on a network file: the temperature that the file
asks about and where it is, the limit with yes or no and the time at which it
is first seen broken, what a search or a set of varied runs found, and where
the heat goes. At most six walls, air streams, joints or settings are listed.

The words are made from the JSON result alone, after a ledger has kept it.
`--json` output, `explain`, `report` and `package` do not depend on them. A
limit is called broken when the solver recorded a violation or the stored
value is above it. A bound that a search found is rounded to the side on which
the limit holds. A run that stopped before its end is told as that, without an
answer. A document of another kind is printed as it is.

No claim: the words add no error estimate and no verdict that the result does
not hold, and each answer says that the model's own error is not estimated.

### A kitchen's electrical service in words

Without `--json`, `kitchen-service` prints what it writes into
`kitchen_service.json`: the voltage and the power that arrive at each circuit
with everything on, the largest loss first (at most eight circuits), the loss
of each circuit alone, the bolted short-circuit currents and the voltage
unbalance of each panel, and the appliance supplies that differ in the written
request. The words are made from the report alone; the files and the `--json`
output do not depend on them.

No claim: the text compares no voltage with a code, an appliance rating or a
breaker, and says that everything on at once is the worst case, not a day.

### What a change to a kitchen is worth, in words

Without `--json`, `kitchen-whatif` prints after the order of the changes what
the order is based on, its value for the kitchen as it is, and for each change
its value, the difference with better or worse, and the flags it adds or
clears (at most four of each). Without an objective it prints the three numbers
that change most for their size. `kitchen_whatif.json`, `report.html` and the
`--json` output do not depend on the words, and no change is recommended.

### Cooling-network total-enthalpy transient

The experimental `cooling-network <request.json>` binary command admits an
opt-in `transient.enthalpy` storage model in its existing
`frankensim.cooling-network.v1` request. It calls the production
`HeterogeneousEnthalpyBackwardEuler` owner (also for one uniform chart), including
its ambient or closed-enclosure radiation endpoint when requested, and the
existing quasi-steady mixed-air coupling. This command
remains a nominal estimate outside the native `.fsim`/ledger workflow.

The enthalpy object requires explicit Newton/Krylov/backtracking budgets and
one uniform or nodal specific-enthalpy initial state. The original uniform
chart fields remain valid. Alternatively, `materials` supplies 1–256 named
records, each with a positive fixed reference density, 2–4096 equilibrium
chart knots and caller-declared material identity/source; `element_materials`
assigns exactly one name per tetrahedron. These storage assignments are
independent of conductivity and contact material labels. Uniform fields and
the assigned representation cannot be combined. Each enthalpy vertex belongs
to exactly one named record: different charts require separate interface
vertices and an explicit thermal contact, even if their numbers coincide.
No chart blending or temperature-to-enthalpy interface conversion is inferred.

Each chart's optional `phase` is `solid-liquid` by default, preserving the
existing mixed-phase ingress. Explicit `solid` and `liquid` call the material
owner's single-phase constructor: every knot has the corresponding liquid
fraction 0 or 1, and temperature rises strictly with enthalpy. An ordinary
sensible solid therefore needs no fictitious melting endpoint.
It excludes the temperature/capacity initializers and `transient.nonlinear`.
The material owner validates the chart; temperature and phase are evaluated
from accepted specific enthalpy, including unsmoothed latent plateaus. The
declared identity does not mint a source or material-resolution receipt.
Storage is `sum_i m_ref_i h_i`, with tetrahedral reference mass lumped at the
vertices. Phase change never changes that reference mass or adds latent heat
again. Existing conductivity assignments and supported contacts remain in the
spatial operator.

Each uniform or named enthalpy material may also declare `phase_conductivity`
with `law: "linear-liquid-mass-fraction"`, finite positive `solid_multiplier`
and `liquid_multiplier`, and a nonempty `source`. At each nonlinear trial,
each element uses `K_eff = [s_s + (s_l-s_s) f_bar] K_base(T_bar)`, where
`f_bar` and `T_bar` are arithmetic means of its nodal liquid **mass** fractions
and temperatures. The multiplier follows enthalpy material assignments;
the base tensor still follows the independent conductivity assignments,
including their temperature dependence and anisotropy. This caller-declared
phenomenological law does not infer a volume-fraction mixture or material
calibration. An omitted law has unit multiplier. Robin, radiation and contact
transfer laws are not multiplied.

Newton and endpoint adjoints include both `dT/dh` and the direct `df/dh`
conductivity term. Latent enthalpy can therefore affect neighboring
temperatures even when its local `dT/dh` is zero. Fixed/adaptive forward
trajectories, repetition, sizing and supported fixed-grid adjoints use the
same prepared law. The multipliers remain fixed control data; no derivative
with respect to their values is reported. A fraction-slope corner used by a
variable multiplier refuses a classical endpoint derivative, as a
temperature-slope corner already does. The supplied law and source are
retained beside the corresponding output material/chart fields.

Every air-reference and radiative iteration holds the same accepted `h_old`
fixed. Physical time advances only after the full implicit residual, solid
energy, coupling heat and complete endpoint energy gates pass. Radiation uses
the actual endpoint patch mean and remains separate from the air convection
load. Accepted input, air gain, radiation loss and storage enter the window
once. Exhausted work, chart-domain errors or cancellation publish no partial
trajectory. The Newton worst-case inner-column product must fit the existing
linear budget, and `linear_restart <= min(solid vertex count, 256)` also bounds
Krylov workspace; fixed step-count and wall budgets cover the complete invocation.

The final JSON includes `solid_specific_enthalpies_j_kg`,
`solid_liquid_mass_fractions`, existing final temperatures and the scheme
`backward-euler-total-enthalpy`. `transient.enthalpy` retains initial/final
total reference enthalpy and the chart/source/density/control/work declarations.
Assigned charts retain their named `materials`, `element_materials`, and
derived `vertex_materials`; each history observation resolves its own chart.
Each accepted history row also carries specific-enthalpy extrema and a
reference-mass-weighted mean liquid fraction. A new schedule may restart from
the returned nodal enthalpy; no temperature-to-enthalpy inverse is inferred on
a plateau. The forward JSON does not store full nodal history.

On fixed grids, `transient.adjoint` admits `final` or `sampled-peak` objectives
and an explicit `max_checkpoint_bytes`. The dedicated enthalpy tape carries
the physical h cotangent through every earlier step; it never divides by
`dT/dh` on a latent plateau. It binds checked endpoint implicit derivatives
with complete mixed-air and declared ambient or enclosure radiation feedback. Retained
h/temperature/reference checkpoints and control accumulators are charged
before allocation. Reconstruction requires exact accepted h and temperature
bits and rechecks physical residual/energy gates. The cap is not a bound on
all solver workspace. Reverse solves share the original invocation deadline;
failed replay, derivative gates or cancellation publish no partial gradient.
Fixed-count `transient.repeat` retains one chronological tape across every
cycle. Its initial-h derivatives refer only to the original state; each
interval workload, inlet and fan control affects every occurrence. Checkpoint
admission accounts for all retained endpoints, and reverse carry crosses
cycle boundaries without a temperature-to-enthalpy inverse or a cold reset.

The report's initial-state keys are
`dtemperature_dinitial_specific_enthalpies_k_kg_j` and
`dtemperature_duniform_initial_specific_enthalpy_k_kg_j`. Interval
`dtemperature_dpower_multiplier_k` and graph-node-ordered
`dtemperature_dinlet_temperatures` retain the ordinary trajectory conventions.
For an admitted single affinity-scaled fan bank, interval
`dtemperature_dlog_fan_speed_ratio_k` includes uniform air-capacity scaling,
complete solid/air/radiation feedback and supported Reynolds dependence of
convection. Declared scalar HTC has zero speed dependence. A convection card
without an admitted smooth Reynolds derivative leaves the fan derivative
unavailable (`null`), while the complete forward candidate remains usable.
Optional `component_power: true` and `contact_resistance: true` use the same
accepted trajectory and coupled adjoint. Component reports retain the original
consistent-P1 PowerMap footprints, including overlaps and zero-watt components;
interval rows differentiate applied watts at every occurrence of that base
interval. Base-watt rows affect only `power_scale` intervals, leaving explicit
`component_powers_w` overrides fixed. Contact reports differentiate the persistent
log resistance through every earlier endpoint. The source-density pullback and
watt-valued nodal-load multiplier already include the storage discretization;
these contractions add no timestep factor or per-control solve. Their retained
accumulators share `max_checkpoint_bytes`. Missing component footprints or
contact interfaces refuse before trajectory publication. The report keys and
units match the ordinary fixed-capacity trajectory controls.

Charts, reference densities, conductivity, geometry, fan curves, quadratic
loss coefficients, convection law data and radiation controls remain fixed;
contact resistance is fixed unless its sensitivity is explicitly requested.
Material slope corners and validity endpoints refuse classical endpoint derivatives;
plateau interiors are supported. Ties select the existing earliest sampled
maximum/active-vertex branch without claiming a unique derivative.

`transient.power_design` and `transient.fan_speed_design` use the existing
workload- or fan-multiplier sizing searches and are mutually exclusive.
With a sampled-peak adjoint it can use its checked directional sensitivity;
omitting `transient.adjoint` selects the existing derivative-free search.
Fan candidates bind actual scaled speeds into an immutable schedule shared by
forward solves, reports and adjoint replay. Flow and correlated HTC are
recomputed at each candidate; none is frozen at the original speed. Every
candidate restarts from the same initial enthalpy and runs the complete
physical trajectory with residual and energy acceptance before sampled
feasibility is classified. The reported feasible workload or fan schedule applies
to sampled endpoints; no continuous-time peak bound or global optimum is
claimed. `examples/cooling-network/enthalpy-power-sizing.json` is a runnable
synthetic phase-changing request with coupled air and ambient radiation;
`examples/cooling-network/enthalpy-fan-sizing.json` exercises the fan control.

`transient.repeat` admits fixed `cycles` or bounded `until_periodic`, with the
existing `max_total_steps` cap. Actual accepted nodal h and T cross each cycle
boundary. The last-cycle `transient` report remains in local time; cumulative
`repeated_cycles` contains every cycle's energy, accepted work and sampled
peak, including warm-up. Sizing restarts each candidate from the original h
and uses the complete repeated experiment. Periodic stopping requires both
`temperature_tolerance_k` and explicit positive
`specific_enthalpy_tolerance_j_kg`, applied to maximum absolute nodal
start/end differences for the declared consecutive cycles. Temperature
agreement alone cannot establish a settled latent state. Temperature-storage
requests reject the enthalpy tolerance. A failed periodic gate, total-step
budget or cancellation publishes no partial result. Periodic stopping does
not admit adjoints. Optional `repeat.fan_controller` uses the existing hysteretic
controller, sampled from accepted temperature at each cycle start and held
through that cycle. Its multiplier composes once with the prescribed fan
schedule and any outer sizing multiplier; every reachable speed is admitted by
the actual fan bank. Periodic passes require both field residuals and an
unchanged next controller state. The result includes sampled sensor values,
applied multipliers and switch counts. Controller state advances only at cycle
boundaries, never on nonlinear or rejected adaptive trials. Adjoint requests
with hysteretic control explicitly refuse. The synthetic
`enthalpy-controlled-fan.json` example exercises phase storage with closed-loop
cycle-rate fan control.
The cycle-map residual is not distance to an infinite-cycle limit or a bound
on future peaks. The synthetic `enthalpy-repeated-pulse.json` example carries
both latent and sensible storage through three cycles with a global adjoint.

Total-enthalpy schedules also admit `transient.adaptive` with positive
`absolute_tolerance_k` and an explicit positive
`absolute_specific_enthalpy_tolerance_j_kg`, plus the existing
`relative_tolerance`, `minimum_trial_step_s` and `max_trials`.
A complete coupled full step is compared with two coupled half steps. The
maximum normalized discrepancy across every nodal temperature and every nodal
specific enthalpy must pass; relative scales use changes from the old field,
so a reference offset cannot relax acceptance. The second half step starts
from the first half step's h. Only the accepted pair contributes history,
phase summaries, sampled peaks and energy; coarse and rejected trial solves
remain charged to solid work. There is no extrapolation.

The trial ceiling respects both `max_step_s` and each interval's requested
spacing `duration_s / steps`; trials stop at workload/fan events. The minimum
trial step bounds refinement, while shorter interval tails or explicitly
requested spacing remain possible. Both accepted endpoints must fit
`max_steps` and the remaining repeated `max_total_steps` budget before a
trial starts. Trial statistics reset each cycle; `transient.adaptive` describes
the final cycle, while `repeated_cycles` owns cumulative accepted work and
energy. Adaptive forward repetition, periodic stopping and derivative-free
workload/fan sizing use this same h history. Adaptive adjoints explicitly
refuse. The reported `estimated_local_error_ratio` appears only at the second
endpoint of an accepted pair; it is a local endpoint discrepancy estimate,
not a global, midpoint or continuous-time error bound.
`examples/cooling-network/enthalpy-adaptive-pulse.json` supplies a synthetic
mixed sensible/latent field. `tests/cooling_enthalpy/adaptive.rs` adds analytic
plateau/repeated-energy checks, accepted-grid replay and bounded refusal cases.

Prescribed top-level `recirculation` is supported throughout fixed/adaptive
enthalpy trajectories, repeated cycles and workload/fan sizing. Each solid/air
endpoint solves its mixed intake from the current exhaust with the declared
return fractions held fixed. Accepted history reports mixed supply temperatures,
true fresh-air/exhaust heat gain and mixing residuals. The final top-level report
retains the declared topology and full supply/return streams. Separate endpoint,
whole-window and all-cycle gates close stored enthalpy against source energy,
actual fresh makeup/remaining exhaust and net radiative heat. Only
accepted endpoints enter `fresh_exhaust_energy_gain_j` and
`fresh_exhaust_energy_residual_j`; repeated-cycle summaries expose both per-cycle
and cumulative values. Coarse/rejected adaptive trials contribute work only.
Fixed-grid inlet sensitivities refer to fresh makeup and include implicit return
feedback. Return fractions are fixed controls; their transient derivatives or
design remain unsupported. This is instantaneous adiabatic thermal mixing with
an imposed pressure reset, without return-duct hydraulics or air residence time.
`examples/cooling-network/enthalpy-recirculation.json` combines mixed-phase
storage, a prescribed return, component watts and a final-temperature adjoint.

Top-level `radiation.enclosure` admits the same explicit gray emissivities and
reciprocal, closed view-factor matrix as the other cooling paths. Each patch
emits at its P1 area-mean temperature and applies a uniform radiative flux over
its exactly matching convection region. All radiation and mixed-air trials
retain the previous accepted h field. Acceptance reassembles the complete
nonlinear h residual, checks fresh radiosity against applied heat, and closes
stored enthalpy against the original convection and signed enclosure residual.
Only convection enters air transport. Opposite patch exchanges change local h
but cancel from whole-system heat; `radiative_out_w` and accumulated
`radiative_energy_loss_j` are the signed enclosure closure residual, not the sum
of outgoing patch heat. Final patch rows retain both `outward_heat_w` and
`applied_heat_w`. This path composes with adaptive steps, fixed/repeated schedules,
prescribed returns and workload/fan sizing. Fixed-grid history adjoints include
the complete reflected-radiation h Jacobian, including latent zero temperature
slopes and phase-dependent conductivity. Emissivities, view factors and geometry
remain fixed controls. `examples/cooling-network/enthalpy-enclosure.json` and
`tests/cooling_enthalpy/enclosure.rs` supply a synthetic two-patch analytic heat
reference, mixed-phase trajectory finite differences and accepted restart checks.

This CLI consumer admits fixed or adaptive timesteps and fixed reference
densities with uniform or explicitly assigned equilibrium charts. Steady design
and controls outside these two transient searches, time/mesh studies,
and return-fraction design explicitly refuse.
No moving geometry, phase advection,
fluid storage, phase kinetics or inter-step peak/error certificate is claimed.
`tests/cooling_enthalpy.rs` exercises the real binary with independent analytic
nodal/whole-window latent storage, hot/cold reservoir and unchanged air-load
references, endpoint summaries, deterministic replay, restart parity and
unsupported/data/budget/cancellation refusals. Its heterogeneous matching-contact
case checks every nodal reference mass, two distinct latent temperatures,
internal-transfer cancellation and both hot/cold radiative reservoirs against
independent algebra. Single-phase sensible diffusion is compared with an
independent four-node linear solve, and a latent insert/ordinary-solid case
checks joint transport. The fixtures are synthetic:
`examples/cooling-network/enthalpy-phase-pulse.json` and
`examples/cooling-network/enthalpy-contact-materials.json`; requests and numerical
references are documented in `examples/cooling-network/TRANSIENT_COOLING.md`.

### Compile and inspect material cards

`frankensim [--json] material compile <folder> <out>` uses the same
`fs_matdb::compiler` as `xtask matdb-pack`. It reads the folder twice and
publishes a new file only when both passes agree. It never replaces an
existing file. `material check <folder>` checks the source without writing a
pack. `material check <pack>` decodes a file or an installed name and reports
its identity, hash and contents. A name that no installed pack has opens the
card of the `catalog` with that whole file name, as `material find` prints it;
a part of a name is refused with the names it fits.
Successful decoding says nothing about the accuracy of the supplier's numbers.

`material find <property> [above <value>] [below <value>] ... [at <temperature>]
[in <folder>]` lists the material cards and property packs whose published
values keep every limit. It reads the installed packs and the `catalog` folder
beside the program or in the working directory, or only `<folder>`; the same
pack counts once. Without `at` the temperature is 293.15 K. Each value comes
from the evaluator that binds a card to a run, under the conditions its source
fixes. Nothing is extrapolated: a value published within 10 K of the asked
temperature (within a thirtieth of it below 300 K) is shown with the
temperature it was published for, and a farther one is left out. A value whose
source names no temperature counts as one at 293.15 K and says so. A card that
leaves a condition open is named under `needs_a_condition` and not evaluated.
Values of one card appear together only under conditions that agree. A value
whose stated uncertainty or spread from part to part crosses a limit is marked.
The order is that of the first property. An unknown property, a unit of another
kind and a folder without cards are refused. The list is no recommendation and
no statement about materials without a card.

In `--json` output for both `material check` and `material compile`, a
tabulated property row additionally carries `curve.axis`, `curve.axis_unit`,
`curve.interpolation` (`tabulated`, `linear` or `constant`) and
`curve.points_si`. Each pair is the original knot in coherent SI, in
increasing axis order. The row's `unit` applies to the second coordinate.
Scalars and intervals omit `curve`. Reading the knots does not extend a
claim's conditions or permit interpolation between discrete observations.

For property, material-card and interface rows that `discover` can query without
dropping key context, `lookup.kind` names the quantity and `lookup.axes`
gives the valid SI bounds, name, kind and unit of each axis. A `legacy`
axis has no type or unit in this map. For a surface, `sample_si` on the
two independent axes gives a single joint sample. For a curve, use the
abscissa of the desired knot. The lookup descriptor is an input to
discovery. Only discovery resolves competing claims at the requested point.

For an interface, copy `interface_target` into the discovery request's
`target`. It carries both complete material states in contact order.
Keep the same pack and check its texture frames, medium, optional third
body, environment and history. Two packs can share the same pair and
describe different tests. See the [dry ring and block request](../../examples/material-discovery/kowalski-2025-engjl250-gbz12-bronze-dry-interface.json).

For each value, `material` and successful `discover` queries report the
source's `uncertainty` separately from `product_variation`. JSON records
absolute `tolerance_si`, `minimum_si`, `maximum_si`, `standard_deviation_si`,
`specimens` and `batch_scope`. A missing statement is `null`. See the
[tab-separated variation rows](../fs-matdb/CONTRACT.md#material-claims).

`material creep <request.json> <pack> <height> <area> <duration>` runs one
constant-stress solder hold through `fs_thermal::solder_phase_creep`.
Use a local-state discovery request for a single secondary shear or tensile
strain rate. Include units, for example `0.2mm 1mm^2 100s`. The temperature,
stress and specimen conditions select the rate. The last three arguments
describe the modeled joint and loading time, independent of the test fixture.
`frankensim.material-creep.v1` returns SI inputs, the selected rate, strain,
displacement and dissipated work, plus the pack, receipt and history hashes.
This is a steady-rate estimate. It excludes primary creep, rupture, changes
of stress, intermetallic layers and interfacial slip.

`material cycle <request.json> <pack>` accepts the electrical steel
local-state request including volumetric loss. A single recording supplies
paired H and B versus sample index. The explicit three-branch fit uses
pinning fields one, two and three quarters of the declared field limit.
Each fitted slope times the remaining field interval gives its saturation.
`ScalarHysteresis` starts at the positive peak and steps every recorded
H. The preparation ramp does not count as cycle work. Reported B never
drives the replay. The RMS error omits the repeated endpoint.
The `frankensim.material-cycle.v1` result compares the model's irreversible
heat times the frequency with the analyzer's total loss per volume.
The fit is specific to one drive. Do not add its heat to measured loss.

With `--features material-optics`, `material check` and `material compile`
advertise `reflectance` in the JSON `observers` list. The optional
`material reflectance <request.json> <pack>` reads one `discovery.v1`
local-state request, using the same pack and store checks as `discover`.
It requires all nine dimensionless `optical_eta_*nm` and `optical_k_*nm`
pairs, 380–780 nm in 50 nm steps, without model requirements. Partial,
unstated or envelope conditions refuse. [F] The spectral tracer remains
opt-in. This operation calls only `fs_render::conductor::fresnel_conductor`.
It predicts unpolarized power fractions for a smooth, opaque half-space
viewed from a medium of index one. It excludes surface scatter, backing,
oxidation and thin-film interference. The 90 degree entry is the grazing
limit. In `frankensim.material-reflectance.v1` each wavelength retains the
two selected claim hashes, n and k. Its `reflectance` array follows
`angles_deg` from the normal. The report also retains the pack hash.

A requirement budget with a `product-tolerance` envelope reports the
separate `source_uncertainty` and `product_tolerance` contributions inside
`parameters` in the retained budget. Both use the probe unit. It adds the
two estimated widths only on request, at the same authority as the other
corner sweeps. The sweeps omit nonlinear interactions between the two
sources. A missing bound leaves the total unknown even when the other
contribution is measured. A sample deviation or a guaranteed limit alone
does not supply a symmetric tolerance.

See [the supplier example](../../examples/material-discovery/README.md) for
a private measurement, a query and a heatsink run. An existing path takes
precedence over an installed name. A name can identify a file stem, a pack
ID, a material state or a hash. Different matches list their identities and
hashes so the caller can choose. The native kitchen bill records the hashes
of installed food models separately in `food_pack_hashes`.

### Material discovery

`frankensim [--json] discover <request.json> [<pack>...]` reads the five existing
canonical material-data pack families and queries the real in-memory
FrankenSQLite `MaterialStore`. With no paths, it reads `.fsmcdpk`, `.fsmatpk`,
`.fsintpk`, `.fsmodpk`, `.fsspcpk` and `.pack` files in `materials` beside the
program and then in `./materials`. Explicit operands select only the named
packs, files or directories.
`run <request.json>` also opens a `frankensim.discovery.v1` request this way.
The search writes no persistent catalog. The workflow ledger receives the
resolved input paths. Exact copies count once and conflicting pack IDs refuse
the entire search.
Candidates are listed best status first, then by fewest unstated conditions,
then by pack id, independent of file paths.

Request schema `frankensim.discovery.v1` requires these fields:

- `target`: `materials`, explicitly unbound `properties`, or an object with
  ordered `surface_a` and `surface_b` material-state objects. Each state has
  nonempty `chemistry`, `phase`, `process`, and unsigned `revision`.
- `properties`: scalar `{name, unit, kind}` requirements. Units use the
  existing fs-qty grammar; output values use coherent SI. `dimensional` is
  explicit and is never a wildcard for semantic kinds. Supported real-scalar
  kind names include `absolute-temperature`, `temperature-difference`,
  `energy`, `torque`, `pressure`, `stress`, `heat-capacity`, `entropy`, and
  fs-qty's material-convention names. Unsupported kinds, tensor/test-context
  fields, and all other unknown fields refuse. Full tensor/hardness-test
  requirements remain available through the typed store API.
- `models`: `{law, version, pin?}` requirements; version is a positive exact
  integer, and an optional pin is a member-card content hash. No implementation
  or material association is inferred from a name.
- `domain`: `{mode, axes}`. `local-state` axes have `{name, kind, value}`;
  `envelope` axes have `{name, kind, lower, upper}`. Coordinates are quantity
  strings such as `293 K` or `26.85 degC`, normalized by fs-qty. Equal endpoint
  dimensions and ordered values are required; duplicate axes refuse. An
  explicit axis kind of `legacy` requests the source's untyped coordinate
  profile; this cannot prove source-axis units or satisfy a typed coordinate.
  `dimensional` and semantic kinds preserve their exact descriptors.
- `selection`: `single-claim-only` or `prefer-observation-backed`, delegating
  unchanged to the owner. Duplicate property/model requirements refuse, and
  at least one property or model is required.

`discover_paths` accepts an actual `LawRegistry` for embedders. The binary
registers all 16 native version-1 standard constitutive factories of
`fs_material::graph::register_standard_laws`: `neo-hookean-log`,
`mooney-rivlin-decoupled`, `gent-decoupled`, `ogden-decoupled`,
`hgo-dispersed`, `isotropic-linear-elastic`, `prony-viscoelastic-1d`,
`fourier-thermal-conduction`, `sensible-heat-capacity`, `vft-viscosity`,
`stribeck-friction`, `thermal-contact-conductance`,
`linear-ohmic-resistivity`, `langevin-magnetization`, `ideal-gas-eos`, and
`enthalpy-phase-change`. A model requirement of any other law or version
retains its `UnknownLaw` implementation gap; merely loading model data never
enables a law. Model membership, source selection, card and node
domains, and factory admission use the existing store implementation. A
successful report does not initialize state or bind a connected solver graph.

A candidate is `complete` only when each selected source states every requested
condition and the request lies inside it. When every value was found but a
source never mentions a condition, the candidate is `unproven-conditions`: the
JSON result lists those names in `undeclared_axes` and the text line ends with
`conditions-not-stated=...`. Such a value can belong to another grade or
another material, so read the pack's identity before using it.

JSON output (`frankensim.discovery-result.v1`) carries complete/
unproven-conditions/partial/unavailable candidates, exact pack hashes and named
identities, the requested
state profile, property descriptors, selected claims and SI endpoint values,
all property/model gaps, and globally unknown requirements. A property answers
under every accepted spelling (`fs_matdb::canonical_property_name`:
`thermal_conductivity` and `thermal-conductivity` are one property). For each
unknown property, `possible_names` lists the published names it may be short
for, such as `latent-heat-fusion` for `latent-heat`; the text line ends with
`possible-names=...`. No value is taken from them. Gap details retain
the owner's diagnostic and witness; their Debug rendering is explanatory text,
not a stable serialized Rust error type. Text output reports the same candidate
and requirement outcomes. Exit0 means discovery completed, including a report
with gaps or zero candidates. It does not mean the requested simulation is
admitted. Read/encoding/size failures exit3; request, canonical-pack, and store
refusals exit4; malformed CLI grammar exits2.

The request limit is 64 KiB with 64 entries per requirement or axis array.
Up to 32 explicit paths are accepted. Both explicit paths and directory searches
allow 16 MiB per pack and 64 MiB in total, including copies.
Reads enforce actual byte counts as well as file
metadata. Processing is synchronous and bounded by these caps; it has no OS
signal/cancellation integration or peak-memory guarantee. No source TSV parser,
source acquisition, model evaluator, or new catalog schema lives in the CLI.

The actual lead example uses the existing source compiler:

```sh
cargo run -p xtask -- matdb-pack --manifest data/matdb/seed-v1/lead-pure-nbs-c447/manifest.tsv --out /tmp/lead.fsmatpk
cargo run -p xtask -- matdb-pack --manifest data/matdb/seed-v1/lead-fusion-nasa-tp3287/manifest.tsv --out /tmp/lead-fusion.fsmatpk
cargo run -p fs-cli -- --json discover examples/material-discovery/lead-heating.json /tmp/lead.fsmatpk /tmp/lead-fusion.fsmatpk
```

That request explicitly searches unbound properties: the C447 pack combines
point-specific physical values with distinct processed hardness conditions,
so naming it lead does not define a coherent specimen. The requested293–650K
envelope exceeds density's declared293K point. The heat of fusion is found in
the NASA pack, 23223.94J/kg at the requested100kPa; conductivity and specific
heat are published by other lead sources under conditions the request does not
state, and each candidate says which. A local density request at
293K returns the original11340kg/m³ with its selected claim. These checks
verify source transport and declared coverage, not measurements or an operating
heating/melting solver. `tests/discover.rs` exercises the actual binary's
positive named-material result plus domain/semantic/input/model gaps;
`xtask/tests/matdb_pack_cli.rs::g0_cli_lead_heating_discovery_explains_actual_missing_inputs`
uses the real source compiler and the same example request through CLI dispatch.

### Euler cinematic static admission

The `cinematic` command is the stable user membrane for bead
`frankensim-h7xu5.8.1`:

```text
frankensim [--json] cinematic inspect <config.fscine> (--trajectory <artifact>|--run-reduced) [--dry-run]
frankensim [--json] cinematic storyboard <config.fscine> (--trajectory <artifact>|--run-reduced) [--dry-run] <host-resources>
frankensim [--json] cinematic daily <config.fscine> (--trajectory <artifact>|--run-reduced) [--dry-run] <host-resources>
frankensim [--json] cinematic representative-4k-frame <config.fscine> (--trajectory <artifact>|--run-reduced) [--dry-run] <host-resources>
frankensim [--json] cinematic final <config.fscine> (--trajectory <artifact>|--run-reduced) [--dry-run] <host-resources>
frankensim [--json] cinematic resume <config.fscine> (--trajectory <artifact>|--run-reduced) [--dry-run] <host-resources>
frankensim [--json] cinematic verify <config.fscine> --trajectory <artifact> [--dry-run]
frankensim [--json] cinematic mux <config.fscine> --trajectory <artifact> [--dry-run]
```

`<host-resources>` is the complete tuple `--memory-bytes`,
`--free-storage-bytes`, `--wall-time-s`, `--workers`, and
`--paths-per-second`; a partial tuple refuses. Launch modes require it because
their named profile estimate is admitted against caller-declared host
availability. `inspect`, `verify`, and `mux` may omit it and then report
`resource_admission=not-requested`; that is not a host-capability claim.

The command decodes the complete 1 MiB-capped `.fscine` document, binds both
budget references to the exact named profile identity, resolves regular-file
assets relative to the canonical config directory, rejects path escape and
stale bytes, and hashes admitted assets under per-file and aggregate byte
ceilings with cancellation checkpoints. `--trajectory` additionally decodes
the canonical bounded Euler trajectory artifact, checks the configured
trajectory schema version and exact artifact identity, and leaves the artifact
reader to validate its distinct wire-codec version. `--run-reduced` records an
unverified request in the write-free plan; it does not schedule, persist, or
pretend that the campaign has run.

Every successful inspect/plan admission emits deterministic
composition/partition identities, the exact profile and estimate (if
admitted), trajectory verification facts, planned stages, authority, and
no-claim text without physical locator paths. Static admission never creates
the configured artifact root. Until their producer Beads land, non-dry
launch/resume, whole-bundle verify, and mux calls fail closed with the owning
dependency; storyboard/daily execution belongs to `frankensim-h7xu5.8.3`,
representative/final/resume to `.8.2`, verification to `.8.4`, and quarantined
mux to `.8.5`.

### Geometry import

The library surface exposes `RawGeometryLibrary` and
`import_project_geometry`. A raw-source library binds one caller path/label,
byte payload, length unit, repair or STEP root/sampling policy, and optional
named face groups to the strong identity of an exact canonical project geometry
row. Physical labels are provenance only: `.fsim` continues to identify
imported receipt/content rows, never machine-local paths. STL, OBJ, and PLY use
the quarantine/promote route. Strict triangular faceted STEP uses the
caller-selected positive `FACETED_BREP` root, validated unit ID, and finite
positive target spacing, then assigns on the exact repaired soup returned by
the lower topology/SDF handoff. Its retained wrapper preserves the separate
native decoder and tessellation-import receipts without merging their
authority.

The `import` command executes this path for the product reference shape: exactly
one canonical project geometry row, one raw source file, and one SQLite ledger
destination. Mesh callers must explicitly select a hole-repair cap; STEP
callers must explicitly select root and spacing; both supply the source
coordinate unit. Multi-source and named-group adapter construction remain on
the library surface until a bounded source-manifest grammar is ratified.
Project validation and bounded source-file reading finish before the ledger is
opened; format admission and import refusals are then retained in that ledger.
The command derives deterministic execution seed from the project and caps raw
source bytes by both the import default and declared project memory budget.

On success the library atomically retains:

- exact hostile source bytes as input lineage;
- the exact `fs-io` promoted receipt in both an artifact and the Imports
  extension table;
- a deterministic lossless PLY spelling of the promoted finite mesh;
- each `fs-project` assignment report;
- a complete orchestration receipt and terminal successful operation.

Parse, source-hash, parser-version, promotion, and post-promotion assignment
refusals retain all evidence available at the refusal stage and finish one
terminal error operation. Project-admission, resource-envelope, and
pre-cancellation failures occur before ledger side effects.

### FrankenScript executor v0 (`run <program.fs|program.fs.json> <ledger>`)

`run` routes an operand named `*.fs` (s-expression) or `*.fs.json`
(canonical JSON) to `frankenscript::run_program_path` (bead
rc-root-q61wp.38). The executor parses the program, admits it through
`fs_ir::admission::admit` (the only authority for units, budgets, capability
grants and the explicit pillars), re-recognizes the LOWERED canonical program
as a `Study`, and binds every clause statically before anything runs:

- `(let <name> (cooling.project "p.fsim" [:hash "<project hash>"]))` binds a
  project; the hash pin, when present, must equal the project's canonical
  hash, the study seed must equal the project's `seeds.root`, and a declared
  `(budget (wall …) (mem …))` must cover the project's solve-time and memory
  budgets.
- `(cooling.import <project> :sources ("…") :unit "…" :max-hole-edges <n>)`
  (or `:step-root <id> :target-h <length>`), `(cooling.solve <project>
  [:materials (…)] [:interfaces (…)])` and `(cooling.run <project> …)` call
  the same stage drivers as the `import`, `solve` and `run` verbs, in program
  order; the first non-success step stops the program.
- `(study.run "study.fsim" [:budget <n>] [:hash "<blake3 of the file>"])`
  calls the canonical `study` driver (Journey B: the 2-D marquee). The study
  file's `seeds.root` must equal the program seed; its own budgets are
  enforced by the study driver. Study run ids chain through receipts that
  embed wall time, so parity with `frankensim study` is every receipt field
  except `consumed_wall_s`, `predecessor` and the run id.
- `(ascent.optimize "study.fsim" [:budget <n>] [:hash "<blake3 of the file>"])`
  binds the same retained thermal, elasticity (including the `sdf3-study`
  feature), or assembly design producer as `study.run`. Assembly uncertainty
  refuses as `frankenscript-optimization`; generic objective/lever/method
  graphs remain unsupported and receive the file-backed syntax in the fix.
  The numerical method and physical model come from the admitted study file.
- Any other verb or `let` binding refuses as `frankenscript-not-executable`
  ("not executable: verb X has no stage binding"); argument errors refuse as
  `frankenscript-argument`. Admission findings render as `admission-<check>`
  diagnostics (warnings on stderr with `"severity":"warn"`). Every refusal
  happens before a ledger is opened.

Paths resolve against the program's directory; card packs come from the
program (a `--materials`/`--interfaces` flag on a program `run` is a usage
error). The result record carries the study name, the program hash
(`hash_domain("frankensim.frankenscript.program.v0", lowered canonical)`),
each bound project's path and hash, and every executed step's own result
record. `examples/heatsink-fan/heatsink-fan.fs` (Journey A) and
`examples/marquee/bracket-2d.fs` (Journey B) are the tracked programs.

Cooling run identities, physical artifacts and package roots match the direct
command sequence. Program stage claims occupy ledger operations before the
producer runs. Import-verification receipts retain the actual ledger-local
import operation, so their hashes and the report hashes that reference them
can differ. This provenance remains recorded alongside the numerical results.

`plan <program.fs|program.fs.json>` uses the identical admission, argument,
snapshot, pin, feature, and budget checks as execution, returns the ordered
`stages` and `catalog_only_operators`, and never opens a ledger. Both paths
refuse a later unsupported operator before any earlier stage publishes.

All executable stages consume retained inputs: import holds its decoded
project and raw geometry; solve/run hold their decoded project and admitted
card packs; assembly holds source bytes and card packs; studies hold their
prepared numerical models and assets. Repeated source paths reuse the first
snapshot in their producer cache while checking every clause's pin and
allowance. Assets referenced by different study models may be captured
separately during binding. Assembly study
preparation parses the exact source read for its raw-file pin. Distinct
snapshots and producer-owned input copies share one program allowance of
`min(memory / 4, 256 MiB)`. Program source and lowered text are charged too.
The largest full stage memory allowance is reserved alongside all retained
inputs. This intentionally conservative reservation may count active-stage
inputs twice; it is not a measured peak-RSS bound or an atomic filesystem
snapshot. `frankenscript-program-memory` refuses insufficient aggregate room.

`run <program> <ledger> [--steps N] [--resume program-<hash>]` supports
continuation at committed program stage boundaries. `--steps` limits new
stages in this invocation, including zero; completed stages do not consume
the limit. `run_id` binds the canonical lowered program, exact retained input
identities, build metadata, and a streaming digest of the running executable.
Every stage claims its ordinal with the existing ledger's exclusive output
producer seal before execution, then atomically records its output and
cumulative wall charge. Resume validates the entire committed prefix before
new effects, retains completed outputs exactly, and never charges them again.
Changed identities, corrupt or noncontiguous checkpoints, and unfinished
claims refuse as `frankenscript-continuation`. An unfinished claim cannot be
automatically replayed because its child producer may already have published
effects; this is not recovery from arbitrary mid-stage crashes. A stopped
child study may be resumed by its existing study run ID, but the program does
not automatically adopt that separate continuation.

Aggregate measured producer wall time survives continuation. Exhaustion
returns `exit::BUDGET` and `frankenscript-program-wall` at a stage boundary;
each producer still owns its internal numerical stop checks. Binding,
checkpoint I/O, and idle time between invocations are not producer wall time.
Result records include `consumed_wall_s`, `input_bytes`,
`peak_workspace_bytes` (the conservative reserved stage allowance),
`steps_executed`, and `steps_reused`. Text summaries display the same retained
JSON stage results that machine-readable summaries embed.

### Solve orchestration

Native steady contact now consumes the existing source-backed temperature law
when an admitted interface card varies with `T` (solve driver 93). The declared
temperature coordinate is the arithmetic mean of the two independent P1 face
means. Every local query retains the selected claim and manufactured joint
state. Heterogeneous `k(T)`, prescribed boundaries, natural convection and
transported-air responses use the same existing spatial and coupling owners.
Base and uniform spatial ladders rebuild the contact faces on each mesh.

Solve driver 97 routes steady scalar/continuous-curve sources through the
existing complete coupled Newton owner, including heterogeneous bulk and the
contact-temperature feedback in one physical residual and tangent. Tabulated
knots use the source's existing generalized primal tangent; source-domain
trials retain the original Armijo backtracking. Surface laws retain the bounded
contact fixed point. The receipt names the actual algorithm and preserves
Newton damping, true FGMRES residuals, residual callbacks and tangent assemblies.
One complete coupled solve counts as one thermal response. Natural-convection
and transported-air responses warm-start from their last accepted coupled field.

The accepted field passes freshly evaluated physical free-node watt residual
and global heat-balance gates. Published contact fluxes and physical energy
refer to that unchanged field, while `temperature_contact` retains the outer
thermal/Krylov work, both local temperatures, actual resistance and usage
receipt identities. Equal curve endpoints cannot hide interior variation.
Explicit claim pins disambiguate sources without bypassing validity checks.
The later driver sections above extend enclosure radiation and complete
derivatives. Driver 131 additionally admits adaptive goals with prescribed,
natural-convection and transported-air boundaries; driver 132 includes
area-mean ambient radiation and radiation-only traces. Driver 133 adds
closed/open reflected-enclosure goals. Transient adaptive compositions still refuse with
`cli-solve-conduction-contact-composition`.
No frozen-contact inverse or roundoff certificate is published. Constant-contact projects retain their
existing solver and derivative paths. Tests in
`native_contact_adjoint/temperature.rs` exercise real imported projects,
nonlinear bulk conductivity, transported air, independent constant-resistance
brackets and the unsupported-composition refusals.

Solve driver 96 connects the same pinned matching-contact sources to native
constant-capacity transient projects with prescribed temperature, flux or
Robin boundaries. Both time grids use the original initial field and authored
power/boundary switch schedule. Every contact trial retains the unchanged
physical old field; accepted endpoint face temperatures re-query the original
law before the complete nodal joule residual and independent storage/heat
balance can pass. Published interface heat and reservoir reactions come from
that freshly audited endpoint. Internal contact transfer is not another
external heat source.

Solve driver 98 closes scalar/continuous-curve capacity contact inside the
existing complete transient Newton system, including constant-conductivity
bulk. These steps report the actual FGMRES response and consume one thermal
response with its bounded Newton/Krylov/backtracking work. The original selected
face allowance bounds contact tangent assembly. The same source-shape admission
selects steady and transient Newton; surface laws keep their bounded contact
fixed point. Source knots and inward endpoints use the original generalized
primal tangent without relaxing physical source support or strict sensitivity
requirements. The immutable old field, switch-aligned grids and independent
endpoint audits remain shared by both numerical routes.

The existing trajectory records now retain actual contact temperatures,
resistances, source identities and counted thermal/Newton/Krylov work. Contact
responses and per-step source-state rows consume the existing work and memory
allowances. A source-domain exit publishes no completed trajectory. Tests in
`native_contact_adjoint/temperature/transient.rs` cover live versus frozen
contact, time refinement, a scheduled power pulse, source-knot starts, complete
Newton work accounting and late source refusal.
This contact composition still refuses radiation, derived natural/transported-air
convection and trajectory derivatives. Its temporal difference remains Estimated;
it provides no continuous-time peak or continuum error certificate.

Solve driver 99 extends pinned matching-contact scalar and continuous-curve
sources to primary specific-enthalpy trajectories through the native coupled
Newton/FGMRES owner. Driver 102 additionally admits temperature-source surfaces
through the existing bounded physical contact fixed point described below.
The contact-temperature tangent and each regional phase chart share one
endpoint residual. Original reference mass and old enthalpy remain fixed in
every trial; latent heat stays in specific enthalpy alone. Both existing time
grids retain workload and prescribed-boundary switches. Accepted source queries,
contact fluxes, boundary reactions, nodal residual and storage/heat balance
come from the same unchanged physical endpoint. Face-state histories and native
tangent work are admitted against the existing memory and iteration budgets.

The existing initial regional-enthalpy mode therefore supports initially hot
and cold bodies exchanging heat through their live contact law, including a
hot body remaining on a latent plateau while its liquid fraction changes.
`native_contact_adjoint/temperature/transient_storage.rs` covers an independently
known boundary-pulse energy, equivalent capacity/enthalpy storage, unequal initial
temperatures, latent storage and explicit unsupported history derivatives.
Pressure, reference geometry and the selected contact claim stay fixed; phase
fraction does not independently alter the contact law.

Solve driver 100 composes steady source-curve contact with declared area-mean
ambient radiation. Every original radiation response calls the complete
bulk/contact Newton owner, and the unchanged endpoint is independently checked
against newly queried contact resistance and its physical radiative boundary.
Purely radiating bodies can use explicit zero-flux nonradiative boundaries;
initialization does not invent a convection bath to establish an anchor.
Natural-convection and transported-air callbacks reuse this same response;
only original convective heat enters the transported-air balance. The receipt
counts all nested thermal, nonlinear and Krylov work and distinguishes the
last applied-secant Newton history from the full physical endpoint audit.
The radiative composition retains the scalar/continuous-source Newton
admission; unsupported surface tangents refuse rather than freezing the law.

Solve driver 101 extends the same native enthalpy/contact adapter with pointwise
P1 ambient, closed-enclosure and open-enclosure radiation. The original coupled
Newton owners include local emission, reflected irradiation, heterogeneous
conductivity and contact-temperature feedback in one specific-enthalpy residual
and tangent. Reference masses, latent storage and physical old history remain
fixed during every trial. The unchanged accepted endpoint passes the original
independent nodal joule-residual and storage/heat gates. Internal contact and
closed-enclosure exchange do not become external heat; the open enclosure's
declared environment is counted once.

The existing face-pair work and memory admission, source-curve restrictions,
prescribed-boundary histories and physical report fields remain shared with
the nonradiative path. Actual face queries and local radiative heat are retained
at each accepted endpoint, with one coupled Newton response per time step.
`native_contact_adjoint/temperature/enthalpy.rs` covers actual latent melting,
live versus frozen resistance, independent stored-energy balances for all three
radiation models and late source-domain refusal. Area-mean radiation,
natural/transported-air transient feedback and contact trajectory derivatives
remain unsupported for this enthalpy/contact composition.

The library surface exposes `run_solve`, `resume_solve`, `SolveRunId`,
`SolveStage`, `SolveDriverState`, `SolveOutcome`, and `SolveRefusal`. The
`solve` verb wraps them with bounded project I/O and a real monotonic clock.

Run identity is content-derived before any side effect:
`hash_domain("org.frankensim.fs-cli.solve-run.v1", project canonical hash ||
constellation || workspace || root seed || driver version)`. Budgets travel
inside the project hash, so raising a budget starts a new run whose completed
artifacts still deduplicate by content. Driver semantics version 7 binds the
current executable prefix: version 3 added retained card packs and material
resolution, version 4 added flow-network execution, version 5 conditionally
added conduction when the project carries its explicit conduction setup, and
version 6 added exact matching-P1 finite-contact lowering. Version 7
length-frames every variable-width interface-resolution identity field so
distinct declared names cannot collide by shifting delimiters. Older run ids do
not collide with or silently resume under version 7. Every solve
operation carries the 32-byte run identity as its ledger `session` value; the
run's own operations are its index. Resume and import discovery walk globally descending
`visible_op_ids_page_controlled` pages under a first-page high-water mark,
then reconstruct each bounded candidate through
`read_op_fields_controlled`. Retained field hashes are compared with the
fixed operation-content sidecar only after cheap row/IR/Five-Explicits
prefilters; a malformed sidecar on an unrelated row therefore cannot block
discovery. No ledger schema extension is required.

The session capability token is derived from project budgets: wall seconds
from `:solve-time`, memory bytes from `:memory-bytes`, cores pinned to 1
(the slice-1 driver is single-threaded), core-seconds = wall × cores, and one
verb per stage. The driver measures its own wall time (the governor meters
what it is told) and charges the `fs-session` governor after every stage.
Warnings fire at declared consumption fractions (0.5 and 0.9 of the wall
grant); any `Throttled`/`Paused` enforcement stops the run after the current
stage with the honest `budget-exceeded` terminal (exit 6) carrying the
completed stages and their durable artifacts. The partial is never presented
as complete.

The exhausted `:solve-time` diagnostic reports elapsed seconds and the
project limit. A resume retains spent time. A fresh run can use a new limit.
On macOS and Linux, a fresh solve stopped after at least five seconds can
also show process CPU time if the system provides it and it is less than
half the elapsed time after allowing one second for rounding. This hint
covers the whole process and does not change the charge or the run record.

Thermal driver 144 presents the same requirement decision on the exported
page and in the command line. For a satisfied cooling limit the remaining
margin deducts the required reserve and the known error once each.
Unmeasured errors stay visible. Only absolute maximum temperatures and
their limits receive an additional Celsius reading. The material table
shows bound properties and sources, including contact resistance where used.

Stages execute in pinned order: `import-verify`, `assign`,
`material-resolve`, `flow-network`, `conduction`, `qoi`. Each completed stage
is one atomic ledger operation: frozen stage IR, the Five Explicits, the
stage receipt artifact, lineage links, and the sealed driver state. The first
stage additionally retains the exact canonical project source and every
admitted card pack as input lineage. `import-verify` streams every retained
import artifact through the ledger's content-hash verifier (row presence is
not authority), checks the frozen import byte/count envelope against retained
raw, canonical PLY, and canonical assignment-report bytes; `assign` binds
declared targets to that verified evidence; and `material-resolve` builds the
complete card library from the admitted packs, resolves every declared
material and interface binding through `fs_project::resolve_bindings` under
`BindingRequirements::thermal_steady_v1()`, and retains each selected claim's
replayable usage receipt as a `solve-material-usage-receipt` artifact.
`flow-network` lowers the declared fan system and enclosure network to its
interval-certified operating point. `conduction` executes only when
`cooling.conduction` explicitly supplies one interior seed per region and a
partition of physical boundary laws. It replays the retained promoted meshes
and assignments, constructs and audits a labeled tetrahedral volume, binds
region labels to material-card conductivity, distributes declared regional
power, resolves declared matching-P1 contact faces against their interface
cards, solves the heterogeneous steady problem, and retains the canonical
stage receipt, a `solve-conduction-solution` temperature-field artifact, and
interface-resolution evidence when contact is present.
Projects without that optional declaration refuse with
`cli-solve-conduction-undeclared` (exit 4), and a project with no
`temperature-max` requirement refuses at `qoi` with `cli-solve-qoi-undeclared`
(exit 4): project defects named at the stage, not stage gaps. `cli-solve-stage-gap`
(exit 5) is reserved for a stage with no producer at all (none today); such
refusals name their producer bead and are retained as
terminal error operations.
The conduction receipt (schema v6) discloses the PUBLISHED mesh's quality
census (tets, vertices, min dihedral, max radius-edge, sliver and flat-tet
counts), the base mesh's flat-tet repair (found / repaired / unrepaired /
rounds — fs-mesh removes zero-volume tets by edge removal before the audit) and
the recovery budgets and statistics that produced it (memory budget, Steiner
cap and depth, segment/facet recovery rows). Radius-edge is disclosed, not
enforced: constrained refinement is bridge plan B2c. The stage REFUSES
(`cli-solve-conduction-mesh-quality`, exit 4) when a zero-volume tet survives
the repair or the smallest dihedral of any solved rung is below 1° (measured:
the reference heatsink sits at 7.3° after repair, 6.4° on its second uniform
rung); slivers between 1° and 5° solve and are disclosed. The Steiner cap
derives from the declared memory budget with the fixture default as a floor,
so identical inputs at the fixture budget mesh identically.

**The uniform h-ladder** (receipt block `ladder`, driver version 16). When the
project declares `solver.fidelity = "ladder"`, the stage solves the audited base
and then up to two further rungs, each one uniform 1→8 refinement of the
labeled complex (fs-mesh CONTRACT item 16: walls split in place with their
parent facet, labels replicated, volume preserved), taken while the next rung
still fits the declared memory budget (`memory_bytes / 256` tets). When the base
or its first subdivision falls below the dihedral floor, the mesh without the
points added for shape is the base instead, if it passes both; the `richardson`
detail says so. A later rung below the floor ends the ladder with
`"stop":"mesh-quality"`, and the rungs already solved give the answer. Declared
matching-P1 finite contacts are resolved again on every rung: the two
region-owned traces must have exact matching subtriangles, each contained in
its retained source face and covered by the same declared interface/card.
An unbound, ambiguous or nonmatching descendant refuses; no contact is dropped
or replaced by perfect contact. The receipt carries each rung's interface-pair
count and the final field's regenerated interface evidence and heat/jump report.
Other fidelities except `adaptive` solve the base once. Adaptive fidelity has
its own study block, described below. Other single-rung paths
report `"stop":"fidelity-single-rung"`. The block carries one row per rung (tets,
vertices, `h_m = (volume/tets)^(1/3)`, min dihedral, the QoI stage's functional
`t_max_k` — the nodal maximum over the ThermalLimit region — nonlinear and
Krylov iterations, final residual) and a `richardson` estimate over the last
three rungs by the Eça–Hoekstra procedure: `observed-order` (monotone
differences, observed order in [0.5, 2]: GCI half-width `1.25|f3−f2|/(2^p−1)`
and the extrapolated value), `data-range` (anything else three rungs can show:
`3 × (max − min)` of the QoI over the rungs, a bound on the observed variation
rather than an asymptotic estimate), `converged-exactly`, or `single-rung` /
`two-rungs` (no estimate). The published field, temperature range, energy
balance and quality census are the FINEST rung's. Cost is disclosed, not
hidden: three rungs are about seventy base solves (MEASURED 2026-09-02, debug
build, heatsink example: 685 → 5,480 → 43,840 tets in 0.5 s, 7.8 s and 130 s;
T_max 301.99578 → 301.99615 → 301.99610 K, i.e. `data-range`, half-width
1.1 mK), which is why the ladder is a declared study and not the default. The
linear solve's true-residual gate is two decades below the declared
`tolerance-rel` (floor 1e-13); the crate default of 1e-12 refused the second
rung at 1.37e-12 after 1,256 Krylov iterations.

**Adaptive thermal goals** (`solver.fidelity = "adaptive"`, receipt block
`adaptive`). Each candidate mesh is solved, uniformly enriched and solved
again. The enriched goal comparison uses the production residual and actual
transposed Jacobian, including nonlinear `k(T)` terms and fixed finite contact.
Declared independent airflow branches participate through their analytic
wall-to-reference feedback at the flow-network operating point. Each mesh
rebuilds its own wetted areas and card-derived coefficients, closes the primal
exchange, and binds the exact converged Robin references to its adjoint. Both
the enriched field and prolonged coarse field are marched through the same
fine-mesh air model before forming residual differences. The full coupled
transpose residual is checked after a bounded IQN-ILS interface solve; the
primal iteration trace is never differentiated. Branch reference and watt
gates remain independent. The history records branch count, interface work,
residual and tolerance; hydrodynamic feedback and mixing are outside this model.
The reference primal and dual both pass independent residual checks. Adaptive
primal stopping is tightened to satisfy the comparison's residual gate; step
stagnation alone cannot provide an accepted reference. The explicitly observed
linearization remainder is retained, including remaining dual/arithmetic error.
The goal is temperature at the enriched maximum's vertex. The exact owner-change remainder
`I(T_coarse)(v_max) - max(T_coarse)` is retained, so the reported goal remains
the declared region's actual nodal maximum. Acceptance requires both the
absolute dual change plus both absolute remainders and the independently measured
maximum change to fit `accuracy_rel * abs(T_max_coarse)`. This is observed
two-space agreement, not a continuum error bound; it adds no discretization
half-width or Verified authority to the QoI receipt.

When unresolved, incidence-distributed absolute dual residual contributions
mark cells accounting for half their sum. Conforming longest-edge-star
bisection preserves regional labels and source-face ancestry; every resulting
solve still passes the refined-mode 5-degree dihedral floor, and a bisected
candidate whose worst radius-edge ratio exceeds both 2.0 and its uniform
enrichment's own ratio is treated as a quality failure (bisection may not
degrade shape; admission of the Ruppert-refined base itself is dihedral-only
because radius-edge is disclosed, not a P1 element-quality measure). A zero marking
signal requests a global refinement, never success. The receipt retains each
comparison's mesh sizes, contact-pair counts, maximum, quality, primal/dual
residuals, linearization and owner remainders, nonlinear-Jacobian selection,
marked count, actual solved-mesh count, and stopping reason. Memory-derived tet
limits and a 17-primal-solve cap retain the last independently probed candidate
when further work cannot fit. These output counts are not an allocator peak
memory guarantee. Coupled comparisons have at most 32 interface sweeps, each
with the declared inner Krylov budget, and use a 1e-11 K primal reference gate.
Temperature-dependent contact resistance remains refused by material lowering.
An active material kink or invalid temperature span refuses the unique tangent;
there is no frozen-conductivity substitute. Marked and uniform meshes regenerate
the same declared matching contact and boundary/source ownership before solving.
If a marked candidate fails the quality floor, the already solved admissible
global enrichment is reused only when its own next probe fits; the receipt
counts these uniform quality fallbacks. Otherwise the last fully probed field
is retained with `mesh-quality-refinement-budget`. No low-quality candidate is
solved, and unrelated solver/material failures still refuse.

The remaining declared wall budget is checked between numerical operations.
Expiry records `cli-solve-conduction-adaptive-wall-budget` through the ordinary
stage-refusal path; a timing-dependent partial physics receipt is not published.
Prior completed pipeline stages remain recoverable, while unfinished adaptive
conduction restarts. An individual primal or dual solve does not preempt at a
wall deadline. Successful physics receipts replay without a timing cutoff.

The QoI receipt (schema v2) carries the ladder's estimate as the
**Discretization term** — the first measured term of the eight — through
fs-airflow's discretization-receipt seam: `"state":"interval"` with the
half-width in kelvin, the term's provenance role
`thermal-qoi-discretization-receipt`, and a `derivation` naming the method
(`richardson-gci`, `eca-hoekstra-data-range` or `bitwise-agreement`), the
ladder status, order, rung count, refinement ratio, safety factor and the
conduction receipt it was read from.

**Declared-input propagation** (conduction receipt block `propagation`, driver
version 24). When the project declares an envelope and exactly one
temperature-maximum requirement, the conduction stage re-runs flow-network and
conduction at base fidelity for each vertex of the declared interval inputs:
inlet/reference temperature at the envelope bounds crossed with fan-curve
pressure x (1 -/+ declared tolerance) for the Boundary-conditions term; every
card-derived coefficient x (1 -/+ the card's discrepancy allowance), inside
the conjugate fixed point, and every declared coefficient whose clause carries
`:coefficient-error`, for the Model-form term. The card laws retain their
shared discrepancy factor. Each stated coefficient moves independently by
its own relative allowance. These estimates rely on the author's inputs.
The solver crosses every coefficient choice with the distinct fluid and fan
inputs. An incomplete design or a design above eight corners leaves a gap.
The solver retains the worst joint corner,
whose excess over the summed half-widths is added to the boundary term. Each input half-width is
the largest deviation of the region maximum from the base-fidelity nominal;
monotone response per input is assumed and disclosed. A refused vertex, or a
declared (non-card) coefficient without `:coefficient-error`, keeps its term NO-DATA under a specific
reason. Measurement is always negligible (the pipeline ingests no observation
data).

**Published linear solver error** (`solver_algebraic`, driver version 24).
For fixed linear conductivity, Robin references and matching contact, the
Solver-algebraic term now uses the actual published mesh and temperature field,
including an adaptive or ladder endpoint. `fs-conduction` computes outward
residuals and a verified inverse bound. Every competing region vertex is
enclosed using the whole-field bound, so the maximum may relocate without
inheriting an invalid selected-node claim. No second primal or selected-node
dual solve is needed. The receipt retains the maximum interval, residual and
inverse bounds, stability-proposal diagnostics and work counts. Missing inverse
evidence or a finite-range/structural refusal leaves this term NO-DATA. The
residual's evaluation roundoff is already included, not a second independent
uncertainty contribution. This encloses the stored floating-point linear
system only; the engineering term remains Estimated and establishes no
assembly, continuum, material or physical-validation claim. Nonlinear
conductivity and ambient radiation retain the explicitly named
100x tighter base-solve comparison as an estimate, without a linear enclosure
claim. Old driver checkpoints cannot resume into the changed analysis.

**Maximum-goal corrections** (`solver_control`, driver version 25). Each
supported fixed-reference linear mesh solve allocates 10% of `budgets.accuracy_rel` times its
pre-correction temperature rise above the coolest declared reference to
algebraic error. With no declared reference, the basis is explicitly the
pre-correction absolute temperature. This is a frozen requested-accuracy
allocation, not a measured discretization term. The maximum-controlled driver
performs bounded corrections only when the field misses that Kelvin target.
The correction budget is the existing linear iteration cap, with at most two
defect retries and eight iterations between checks; all are retained alongside
actual work, initial/final bounds, the allocation scale and the stop reason.
Every adopted field independently passes the original physical residual gate;
energy, Robin and contact fluxes are recomputed from it. Adaptive comparisons,
ladder rows, roundoff and QoI all consume this accepted field. A rejected
physical candidate preserves the original field and records the failed gate.
Missing inverse evidence, exhausted work, zero/unrepresentable accuracy scales
and unsupported nonlinear models never report goal completion. The
original physical solve still runs; this correction path makes no speedup claim.

**Coupled solid/air maximum error** (`solver_control`, driver version 26).
For temperature-independent conductivity with fixed flow, geometry and heat
transfer coefficients, the actual ordered air paths lower to their full affine
reference law. The published field is checked against `(A - B C) T = b + B d`,
including the contribution of prescribed temperatures and matching contact.
The Solver-algebraic term uses `outward-coupled-linear-maximum-enclosure`; its bound
and inverse include both the complete feedback residual and response-solve
errors. The verified coupled inverse may use whole-state contraction or the
port Schur check. Missing inverse evidence stays NO-DATA with its specific
reason; it never selects a frozen-solid enclosure or a tolerance
comparison. Port, transfer, response-storage, lowering and verification work
are capped, and all response columns share one linear-iteration allowance.
This path analyzes the field already accepted by the physical conjugate solve.
Its `assessment-only` receipt separates response preparation from zero
primal correction work and discloses whether the field meets the requested
accuracy allocation; coupled goal corrections remain unsupported. Preparation
refusals retain unknown response work as `null`, while evaluation refusals keep
work already spent. Missing-bound reasons fit the QoI uncertainty contract,
with full numeric diagnostics retained in `solver_control`. The bound
concerns the stored affine coefficients, excluding their assembly rounding,
exact exponential coefficients, nonlinear physics, hydraulic uncertainty,
discretization and physical validation. Driver identity prevents old receipts
from being resumed under these changed solver-error semantics.

**Verified inverse proposals** (driver version 28). Fixed-linear maximum
analysis can verify a numerical inverse when positive diagonal scaling cannot
establish a bound. The outward `I - A R` check includes every proposed column's
residual and rounding; storage, verification work and the single shared
stability-iteration budget remain bounded. This enables consistent contact
and enriched Robin systems without assuming the proposed inverse is exact.
The additional route admits at most 256 free unknowns and retains NO-DATA
when its structural or verification conditions cannot be established.

**Adaptive algebraic balance** (`solver_control`, driver version 29).
Each supported fixed-linear coarse/enriched comparison now allocates one tenth
of its current prospective Discretization term to the outward sum of both
mesh solutions' maximum-error bounds. The term is still the existing Estimated
`2 * max(abs(estimated_change), abs(measured_change))`, with its assumed
order-one scope. The sum rounds upward and the allowance rounds downward.
If necessary, either rung is corrected toward half the pair allowance.
Every changed field is independently checked against its original physical
residual gate, then prolonged and compared again before marking or stopping.
Each pair permits at most four correction rounds; each rung shares its original
primal-iteration cap across all corrections and permits at most four retarget
calls, with cumulative stability preparation capped by five original allowances.
History records the final bounds, pair allowance, correction rounds, physically
accepted field updates and additional correction iterations. Small fixed-linear
systems can establish a missing inverse using independently verified numerical
inverse columns, with at most 256 free unknowns and explicit storage/traversal
caps; all column solves share the existing stability-preparation allowance. The final `solver_control` uses `measured-adaptive-discretization` and
keeps the last internal correction target separately from the final allowance.
A covered pair with missing bounds, exhausted work or an unattainable allowance
stops as `solver-algebraic-budget` and supplies no Discretization term. It retains
the accepted physical field and its matching solver-error evidence. Unsupported
coupled, nonlinear and radiating models retain their prior adaptive comparison
with an explicit unsupported balance status; this change claims no continuum
bound or new correction support for those models.

The Roundoff term is fs-conduction's componentwise bound
`γ_k Σ|λ_i|(|b_i| + (|A||T|)_i)` on the published solve. It uses the exact
operator behind the field (including a radiating solve's combined partition),
with λ the adjoint at the hottest vertex of the requirement region. Where
natural convection sets a film coefficient, alone or with gray radiation to
fixed surroundings, λ is the pullback of the complete system, in which the
coefficient follows the wall, and the coefficient's own rounding is added.
That pullback admits only a state at the linear tolerance, so such a solve
stops at half of it instead of at the looser declared nonlinear tolerance;
beside a coupled air stream the term stays NO-DATA with the reason. The bound
excludes air-network arithmetic and tracks only assembled magnitudes, not
element-level cancellation, so it is Estimated. Propagation re-solves skip it.
The Parameters term moves each material binding's declared relative
conductivity tolerance (fsim v6) to its bounds as an input of its own,
re-solving at base fidelity with the card's sampled knots scaled over the same
temperature span. Up to three tolerances are solved in every combination of
their bounds (2, 4 or 8 solves) and the half-width is the largest deviation.
More than three are moved one at a time (two solves each) and their largest
deviations are added, which covers the combinations to first order. Declared
joint bands are crossed with those combinations, up to 64 solves; beside more
than three tolerances their largest deviation is added instead. With no
declared tolerance it stays NO-DATA, because the bound cards state no
conductivity uncertainty. The Geometry term moves every exterior boundary
vertex of regions assigned from an artifact that declares a surface offset
(fsim v7) by +/- the offset along its area-weighted outward normal, keeping
the same topology. The nominal lowering therefore stays valid, while the
solve, the source (watts conserved over the perturbed volume) and the
airflow wetted areas use the perturbed geometry. A tet collapsing below a
tenth of its volume refuses, and contact-coupled bodies refuse. While any
term is NO-DATA the verdict stays Estimated / indeterminate and the `no_claim`
text counts the NO-DATA terms. The
report projects the interval term's magnitude into the uncertainty table and
the QoI's `discretization_error`, and renders the ladder rows and estimate as
its convergence section (fs-ladder's vocabulary via fs-report); a single-rung
run shows no study.
A run id whose ops exist in the ledger but none of which is admissible under the
running driver (another driver version, a stage-receipt schema this driver does
not read, a non-deterministic or off-branch op) refuses with
`cli-solve-run-incompatible` (exit 4), listing how many ops were seen and why
each class was rejected; `cli-solve-unknown-run` is reserved for a run id with
no ops at all.

Card packs reach the run through the repeatable `--materials <pack>` and
`--interfaces <pack>` flags. Admission decodes each pack through its own
canonical `fs-matdb` envelope, orders the set by pack root, collapses
byte-identical duplicates, and refuses when two distinct packs reconstruct
one card — the card library is keyed by card identity, so there is no
last-one-wins path. Caller order and caller paths are not semantic: they
never reach the run identity or any receipt. The canonical set root **is**
bound into the run identity, so a different pack set is a different run
rather than a second answer for one run. Because the packs are retained
against the run's first operation, resume recovers them from the ledger
whichever stage was interrupted, and re-deriving the run identity from the
recovered set is what makes that recovery an attestation rather than a
restatement.

Stage checkpoints use the fs-exec **legacy v1** snapshot envelope
deliberately: the v2 envelope's expectation token is in-process-only and its
post-restart authorized resume path is explicitly unfinished (fs-exec
CONTRACT), while the v1 `LegacySnapshotExpectationV1` is reconstructible from
durable fields alone. Sealed `solve-stage-state`/`assembly-stage-state`
checkpoints zero consumption fields and terminal run receipts omit them so
identical `solve` and `run` executions produce bit-identical hashes under
`Ledger::replay_verdict`; cumulative wall/core consumption lives atomically in
`metrics` (`driver.consumed_core_s`, `driver.consumed_wall_s` at
`t = ordinal * 2 + 1` per stage and `t = 101` on terminal). The same
metric-backed invariant (`study.consumed_wall_s` at `t = 1`, omitted from
`ops.budget` and `study-run-receipt`, with idempotent same-ledger rerun
re-attestation) holds across every study driver (`study_thermal`,
`study_uncertainty` including `design`, and `study_elasticity` including all
2-D continuation modes and all four `sdf3` drivers). The
checkpoint hash and `open_expected` prove only bounded codec integrity; public
`SolveDriverState`/`CompletedStage` construction grants no resume authority.

Before opening a governor or publishing progress, resume collects every
retained driver state of the run (bounded checkpoint decode plus shape
validation), then independently re-attests candidates longest prefix first:
the first fully verified prefix wins, an equally long valid competitor refuses
as ambiguous, and strictly shorter candidates are re-attested only when every
longer one failed, because they cannot otherwise affect longest-prefix
selection. `solve --resume` re-attests by replay (each retained stage is
re-executed and its receipt must be bitwise the retained one); the export
verbs re-attest the same chain by sealed evidence (re-hashed receipts, sealed
outputs) and say so. Resume discovery requires the exact supported
solve-stage schema, field order, run, driver version, stage/ordinal pairing,
diagnostic state, and logical clocks before reading that operation's bounded
edge set; unrelated successful same-session operations therefore cannot
obscure a valid checkpoint by carrying a wide output set. A stage-shaped
candidate must then have positive, distinct, increasing operation ids; finite
nonnegative one-core totals (`core_s == wall_s`); exact canonical stage rows,
Five Explicits, deterministic main-branch execution context, and typed
operation-content identity sidecars; complete nontruncated edge sets with the
writer's exact edge-count seal; exact canonical stage receipts; one checkpoint
per stage; and a direct predecessor-checkpoint chain. Stage zero must consume
the exact strictly decoded canonical project and one exact import summary. Its
import operation must carry the exact project, Five Explicits, canonical
versioned IR field order and complete limits/policy shapes (including
named-group arrays), deterministic main-branch context, typed content sidecar,
exact typed edges, and strict whole-input-consumed receipt grammar. Unrelated
successful import operations are rejected by the cheap
row/IR/Five-Explicits prefilter before any bounded edge scan. Import evidence
is capped at 255 sources so the complete worst-case `4*N+1` edge set fits the
ledger's 1024-edge scan. Raw artifacts are streamed under their frozen
per-source/aggregate caps; opaque promotion receipts are streamed under a
4 MiB per-artifact cap. PLY and assignment-report evidence that solve must
parse has a 64 MiB per-artifact cap. Before payload verification, solve
requires the exact nine-line ASCII header emitted by `fs_io::ply::write_ply`
within a 256-byte header window, canonical unsigned vertex/face counts within
the frozen import limits, and a matching number of newline-terminated body
records. Solve then makes two bounded passes over that exact writer grammar:
the first decodes finite vertex coordinates and in-range `u32` triangle
indices; the second requires every numeric token to equal Rust's canonical
writer spelling with exact single spaces and newlines. No generic
`fs_io::ply::read_ply` or full-buffer `write_ply` call remains in solve
verification. Before reading any source payload, solve preflights the checked
total of the summary and every raw,
promotion, PLY, and report artifact against the smaller of the project memory
budget value and a 512 MiB hard admitted-input/work envelope. This is a
deterministic per-candidate resource-admission bound, not a claim that peak
allocations fit within that value. The operations of a run are found by the
ledger's index on the session: what other runs have stored in the same ledger
is not read and does not count. The search for a project's import goes through
the history, the newest first. Either examines at most 8,192
operation IDs, the search for an import in at most 128 64-row pages, and an
invocation charges a single 1 GiB cumulative work ledger. This is a deterministic conservative byte-equivalent
admission/work measure, not exact CPU accounting: controlled
operation/artifact input bytes are charged once, accepted UTF-8 copies and
direct byte-comparison passes add their processed bytes, derived render/receipt
outputs add their exact output bytes, and fixed page rows, sidecars, edge
items, descriptors, and project/entity/assignment items add documented proxy
charges. If captured history continues beyond either cap, or cumulative work
would exceed 1 GiB, solve returns
`cli-solve-work-envelope`; it does not report a false not-found result or
publish a refusal row that would worsen the same history bound. A genuine
candidate outside the separate per-candidate solve envelope produces
`cli-solve-import-envelope`. Competing independently valid longest checkpoints
are ambiguous and refuse rather than winning by row order. Only after this
complete attestation does resume re-charge recorded consumption, so the budget
continues instead of resetting.

## Output and exit contract

### Adaptive 3-D topology study

The 3-D `physics` declaration optionally accepts `:formulation displacement`
or `:formulation bbar` after `:poissons-ratio`. Omission preserves the original
Q1 displacement operator and its Poisson-ratio range `[0, 1/3]`. Explicit
`bbar` selects the existing native physical-cut-volume mean-dilation operator
and admits `[0, 0.4999]`, enabling nearly incompressible design studies without
silently changing their formulation. The declaration participates in canonical
study identity and replay. The same selection reaches bulk, surface-loaded,
embedded-support and mass-backed operators on every initial, correction and
refined grid, including stress and load-space studies. B-bar does not introduce
an independent pressure field or certify continuum stability, incompressibility,
mesh-independent convergence or physical material validity. Focused tests in
`sdf3/loading_tests.rs` check bounded admission, native operator work, legacy
arithmetic and nearly incompressible compliance/volume directional derivatives.

With the `sdf3-study` feature, `study <study.fsim> <ledger.db>` admits the
separate `fsim-sdf3-study :version 1` producer demonstrated by
`examples/marquee/bracket-3d-adaptive.fsim`. It executes the raw implicit-domain
3-D elasticity/SIMP solver with independent SI body loads, a continuation
schedule, goal-guided octree refinement and raw-density transfer. Each new
stage checks compliance and physical-volume directional derivatives and
restores the projected-volume constraint before optimization. Geometry and
Krylov budgets are cumulative; tree, per-solve and cooperative wall budgets
are explicit. A stopped run retains its last accepted solved model.

Sealed receipts use the existing study/report/package routing. Reports export
the retained cell densities, connectivity, physical nodal displacements for
each load, stage histories, gradient discrepancies and two-grid corrections.
Export does not run the optimizer. The package is a structural provenance
envelope; it confers no mechanics certificate. The admitted implicit boundary
is fixed, and comparisons are discrete numerical observations. There is no
continuum bound, optimum, manufacturing or peak-RSS guarantee. Durability is
at invocation completion; optimizer resume and the generic `--budget` override
are explicitly refused. A binary without the feature refuses this producer
with an actionable feature message.

### Fixed-background 3-D minimum-volume stress study

With `sdf3-study`, the same `fsim-sdf3-study :version 1` surface accepts
`(objective :type volume-fraction :sense minimize :unit "1")` with the explicit
`stress-limited-simp` optimizer in `examples/marquee/bracket-3d-stress.fsim`.
It uses `fs_topopt::sdf3::design::StressDesignStudy3` and its exact-discrete
stress adjoints, graph filter, projection and projected augmented Lagrangian.
The initial octree remains fixed; `maximum-level` must equal `initial-level`.
The same independently integrated body, reference-pressure and traction laws,
SI domain and clamp declarations as the compliance study apply.

The limit is the normalized volume-and-load-weighted qp von Mises aggregate,
not a sampled or continuum maximum-stress bound. The report retains both
sampled maxima separately. The density floor must stay above the ersatz-model
stress turnover. Two heterogeneous directional finite differences check the
initial stress and volume derivatives before optimization. These probes and
all optimizer trials spend the declared evaluation and Krylov allowances;
`max-stress-points` bounds the retained point family in one evaluation.

Every accepted update is sealed before further optimization. Accepted AL
iterates may be infeasible, so exports include both the last accepted state
and the least-volume accepted feasible incumbent. Only a converged, feasible
current iterate reports `completed`; iteration/evaluation/linear limits report
`budget-exhausted` with the actual constraint violation and finite retained
fields. KKT residuals apply to the last accepted iterate. `--budget N` caps
updates in this invocation. `report` and `package` export sealed artifacts
without solving. `study --resume study-<receipt-hash> <ledger.db> --budget N`
continues from the accepted optimizer state under the original source and the
same executable. It preserves multipliers, penalty, spectral step, inner
tolerance, previous outer violation, all accepted history and the distinct
least-volume feasible incumbent. Rebuilt geometry and one accepted-endpoint
stress re-solve (two when the incumbent differs) spend the original geometry,
Krylov, wall and evaluation allowances; earlier optimization updates and the
initial gradient gate are not replayed. The physical endpoint responses must
match the retained source before continuation. Reports count restoration
evaluations explicitly. The invocation cap adds updates to the retained count
without extending the original target or any resource allowance. Completed
or target-exhausted receipts return unchanged. Historical receipts without
optimizer state remain exportable but cannot resume. Failed restoration and
work lost after a crash cannot be durably charged; previous checkpoints remain
intact.
The structural evidence package grants no continuum, manufacturing, global
optimality or physical-validation authority.

### Four-bar linkages from target positions

`frankensim study <file.fsim> <ledger.db>` reads a `fsim-study` whose physics is
`four-bar-linkage` and whose capability is `synthesis.four-bar-linkage` (driver
`four-bar-linkage-study-v1`, `study_linkage.rs`). `(positions ...)` lists three to
five `(position :at (x y) :angle a)` of the body to be carried, `(domain :type
planar-linkage ...)` the limits, `(objective ...)` either `:type size :sense
minimize` or `:type transmission-angle :sense maximize`. A clause, keyword or
unit the study does not know is refused by name. `fs_kinematics::synthesis`
does the search; its contract says what each verdict means.

The run identity covers the study's bytes, the solver's answer and the emitted
assemblies, so the same file gives the same run in any ledger. `report` writes
the page with a drawing to scale of every linkage, the same as JSON, and one
`.linkage_N.fsim` for each. A study with the verdict `impossible`, `none-usable`
or `none-found` completes too: it writes the answer and no assembly.

The emitted assembly is ordinary `.fsim`: two bodies on revolute joints and one
`planar-four-bar` interface. The crank is a heavy plate that starts at the crank
speed of the study; the rocker is a thin bar that starts at the speed the
linkage gives it. `coupler_stiffness` is chosen so that the coupler's give stays
near `1e-8` rad at that speed. It is a numerical stiffness, not a property of a
part. The time step leaves at least 5,000 steps between the first position and
the last. The run integrates the rocker's angle from its speed, and that is what
limits how exactly the simulated linkage closes: `tests/linkage_study.rs` holds
it below a millionth of the shortest link at every position.

No claim: forces, clearance, wear, collisions between the links or with
anything else, or the mass of the carried body. There is no probe on the coupler
itself; its position follows from the crank's and the rocker's angle. The search
is one step, so `--resume` only shows the finished run again.

### Fixed-grid 3-D robust load-space minimum-material study

With `sdf3-study`, `fsim-sdf3-study` also admits objective
`dilated-volume-fraction` and optimizer `load-space-limited-simp`. This uses
`fs_topopt::sdf3::robust::envelope::load_space::design::limits::LoadSpaceLimitedDesign3`:
the complete compliance Gram matrix and its checked spectrum cover the authored
zero-centered force ellipsoid `f=Fq`, `||q||_2<=1`. Every basis weight must be
one; force amplitudes and correlations belong to the physical columns.

The minimized objective is dilated material fraction; equilibrium and the
hard compliance cap use eroded material. The smooth spectral constraint does
not relax the physical cap. Initial spectral/material gradients pass the
existing finite-difference gate. Only accepted cap-feasible iterates may become
the least-material incumbent. KKT diagnostics continue to describe the last
accepted AL iterate, which can differ from the exported incumbent.

Geometry, supports, material, physical regions and projection thresholds stay
fixed. The original wall, Krylov and quadrature budgets cover all solves;
`max-optimizer-evaluations` excludes the separately reported initial gradient
probes. Accepted prefixes are committed before further updates and standard
report/package exports contain their actual fields without a re-solve.
`study --resume study-<receipt-hash> <ledger.db> --budget N` restores the shared
projected AL state, preserving its multipliers, spectral step, penalty schedule,
accepted history and least-material feasible incumbent. The original source
and executable are pinned. Geometry is rebuilt and accepted/incumbent responses
are independently re-solved; one or two endpoint evaluations are charged to the
original optimizer allowance, and all geometry/Krylov/wall work is cumulative.
Earlier search updates and the initial gradient experiment are not replayed.
The invocation cap adds updates without extending the original target. Historical
receipts without optimizer checkpoints remain exportable but cannot resume.
Failed restoration and uncheckpointed work lost after a crash cannot be durably
charged; previous results remain intact. Authority remains Estimated, with no
stress, buckling, continuum, mesh-independent optimum, geometric manufacturing
tolerance or experimental-validation claim.

### Fixed-grid 3-D minimum material with self-weight and uncertain loads

With `sdf3-study`, objective `dilated-volume-fraction` and optimizer
`affine-load-space-limited-simp` minimize dilated material under the physical
compliance cap for every `f=f_dead+B*rho_eroded+Fq`, `||q||_2<=1`. The required
`material-acceleration` section supplies full-material density and a common
occupancy-dependent load. Authored body/pressure/traction cases are unit-weight
columns of `F`, carrying their physical amplitudes and correlations. The common
material load is assembled once at eroded occupancy, separately from these
columns. Optional `affine-dead-load` supplies fixed reference preload; omission
retains the zero dead offset.

The optimizer fields are `type`, `initial-density`, `filter-radius-m`,
`max-updates`, `density-floor`, `compliance-limit-j`, `threshold-offset`,
`max-optimizer-evaluations`, `max-backtracks`, `tolerance`, `penal`, `beta`, in
that order. This mode uses the native bounded quadratic-ball maximizer and has
no spectral-temperature field. Reports retain the affine witness, cross terms,
offset, primal/dual gap and numerical residuals; initial full-chain objective
and constraint gradients must pass independent directional checks. Hard or
unresolved maximizers cannot supply a smooth optimization gradient.

Geometry, supports, grid and projection thresholds remain fixed. Eroded
material supplies stiffness and self-weight; dilated material supplies the
objective. With self-weight, erosion is not asserted to be the worst
manufacturing realization. Only accepted physically cap-feasible points enter
the least-material archive; KKT diagnostics describe the last accepted point.
Only convergence at a cap-feasible current point reports `completed`.

`--budget N` caps additional optimizer updates in the invocation. All solves
and gradient probes spend the original Krylov and wall allowances; accepted
results are saved before further optimization. Reports and packages retain
offset, basis and worst displacement fields without a new solve.
`study --resume study-<receipt-hash> <ledger.db> --budget N` restores the accepted
projected AL state, including multipliers, penalty, spectral step, inner
tolerance, prior violation, complete history and the separate least-material
feasible incumbent. The original source and executable remain pinned. Geometry
is rebuilt and the accepted and distinct incumbent responses are re-solved
against the retained checkpoint; all endpoint evaluations spend the original
optimizer, Krylov, geometry and wall allowances. Earlier search updates and
the original gradient experiment are not replayed. The invocation cap adds
updates without extending the original target. Historical receipts without an
optimizer checkpoint remain exportable but refuse resume. Failed restoration
and work lost after a crash cannot be durably charged; previous accepted
results remain intact. The example is
`examples/marquee/bracket-3d-affine-load-space.fsim`. Authority is Estimated,
with no buckling, continuum error, manufacturing tolerance, global
design-optimality, safety or experimental-validation claim. The base form
declares no strength limit; the optional section below adds sampled strength.

### Fixed-volume worst compliance with self-weight and uncertain loads

Objective `(objective :type compliance :sense minimize :unit "J")` with
optimizer `affine-load-space-simp` exposes the native
`AffineLoadSpaceDesignGoal3::WorstCompliance { volume_limit }` through the same
affine study driver. Its ordered optimizer fields are `type`, `initial-density`,
`filter-radius-m`, `max-updates`, `density-floor`, `volume-fraction`,
`compliance-reference-j`, `threshold-offset`, `max-optimizer-evaluations`,
`max-backtracks`, `tolerance`, `penal`, and `beta`.

The finite material cap lies in `(0,1]` and applies to **dilated** volume fraction.
The positive compliance reference normalizes the complete worst-compliance
objective and its gradient; it imposes no physical compliance cap. Eroded
occupancy still supplies stiffness and native material self-weight. Signed
responses and sampled strength retain their original physical bounds and enter
the same conservative joint constraint with the volume cap. Initial infeasibility
is admitted by the existing projected-AL owner; only fully feasible accepted
points enter its lowest-compliance archive. No separate optimizer or sensitivity
implementation is introduced.

The configured native goal travels through initialization, directional gradient
checks, endpoint restoration, raw-control refits, fresh candidate rechecks and
complete enriched-grid assessment. Native checkpoint binding prevents changing
that physical goal during continuation. The report, model and design retain the
goal; selection is `least-compliance-feasible`. Physical objective values use
joules, while `normalized_objective` and AL history use the declared compliance
reference. `compliance_limit_j` and `compliance_feasible` are null in this mode;
the physical base requirement is exposed as `volume_limit_fraction` and
`volume_feasible`. The existing native response, strength and joint feasibility
checks remain decisive. VTU recognizes the goal-bound compliance incumbent.

Assessment gates the normalized compliance objective change with the compliance
change tolerance, independently of the absolute volume-fraction inventory gate.
Every promoted candidate retains the original volume cap and receives its own
full-family finer-grid probe. The prior minimum-material source syntax and
physical semantics remain available. The numerical example is
`examples/marquee/bracket-3d-affine-compliance.fsim`; the same Estimated authority
and continuum, manufacturing, buckling and global-optimality limitations apply.

### Fixed mechanical preload with self-weight and uncertain loads

Both affine design goals accept one optional `affine-dead-load` section after
`material-acceleration` and before `affine-strength`, `affine-responses` or grid
controls. Its ordered fields are `body-n-m3` and `surface`:

```lisp
(affine-dead-load
  :body-n-m3 (0.0 0.0 -0.1)
  :surface (pressure :pa 0.1 :x-fraction (0.5 1.0)))
```

The body vector is a constant reference-volume force density in N/m3. `surface`
accepts `none`, the pressure form above, or
`(traction :pa (0.0 0.0 -0.1) :x-fraction (0.5 1.0))`. Body and surface forces
are summed into one fixed common load, independent of optimized occupancy. They
are never copied into the uncertain columns and do not replace density-dependent
material acceleration. Pressure is inward-positive on the reference normal;
traction uses the authored global vector. Both use the existing retained implicit
surface rules, including cavity walls, restricted to the declared x band.
Clipping-box faces and follower loads are outside this input's semantics.

Body components must be finite with magnitude at most 1e12. A declared surface
law must be finite and nonzero, with a band aligned to the initial octree. The
actual retained patch must not overlap an embedded support. An all-zero body
with `surface none` has the same numerical load as omission. This section is
rejected for non-affine optimizers.

The native reference-load owner integrates the preload on every original,
restored, candidate and enriched grid. Its common displacement includes both
fixed preload and self-weight; the same fields feed compliance, strength and
signed response constraints. Canonical source identity and native endpoint
binding protect the load law during continuation. Model output records the
authored SI law and identifies the combined offset field. The example is
`examples/marquee/bracket-3d-affine-preload.fsim`.

### Joint strength under self-weight and uncertain loads

Both affine design goals accept an optional `affine-strength`
section after `material-acceleration` and any `affine-dead-load`, with these ordered fields:

```lisp
(affine-strength
  :stress-limit-pa 40.0
  :relaxation-power 1.0
  :aggregation-power 8.0
  :max-stress-point-fields 100000
  :joint-sharpness 40.0)
```

The explicit allowable is physical stress data, never inferred from Young's
modulus. Each retained bulk quadrature point maximizes its own affine quadratic
von Mises stress over the complete load ball, including material self-weight.
The native unweighted p-norm conservatively bounds both relaxed and physical
sampled stresses in exact arithmetic. Different points can have different
adverse coefficients; the compliance witness alone does not enforce strength.
This is a sampled, fixed-grid estimate with numerical oracle diagnostics,
not a continuum maximum or floating-point enclosure.

Compliance and strength use the native joint upper aggregate and share the
prepared stiffness and offset/basis primal fields. Stress adjoints factor by
that same field family, using at most the basis dimension plus one solves
regardless of sample count. The initial independent directional audit checks
the complete joint derivative. Only accepted points passing every original
physical cap and the joint aggregate can enter the feasible archive or report
feasible completion; AL stopping tolerances do not relax the caps.

Admission requires a stress cap in `[1e-12,1e15]` Pa, `1 <= q < penal`,
aggregation power in `[2,64]`, and joint sharpness in `[1e-6,1e6]`. The eroded
projected density floor must stay above native ersatz stress foldback; a raw
density floor alone is not sufficient. `max-stress-point-fields` is bounded
by 1,000,000 and counts every sampled point for the common offset and every
uncertain basis field, not just the number of geometric points. It contributes
to the memory admission envelope and is enforced before native sample output
allocation. The source section is refused in other optimizer modes.

Reports retain selected and last-accepted joint constraints, stress aggregates,
sampled maxima, counts, and distinct governing physical and relaxed witnesses
with their load coefficients, positions, stress tensors and oracle residuals.
The sealed design also retains compact per-cell envelope maxima and sample
counts. Continuation preserves the entire strength policy, original gradient
experiment, work allowances and feasible archive, and independently re-solves
both retained endpoints with strength enabled. Changing the load basis,
allowable, relaxation, aggregation or joint sharpness changes the problem and
cannot reuse the old optimizer state. The numerical demonstration is
`examples/marquee/bracket-3d-affine-strength.fsim`; its illustrative allowable
does not certify a physical part.

### Signed displacement, support-force and support-moment limits

The same affine minimum-material mode accepts an optional `affine-responses`
section after `material-acceleration` and any `affine-strength` declaration:

```lisp
(affine-responses
  :sharpness 40.0
  :joint-sharpness 40.0
  :limits (
    (mean-displacement :name "tip-z-lower" :axis z
      :x-fraction (0.5 1.0) :sense at-least :bound-m -0.02 :scale-m 0.02)
    (support-force :name "support-z-upper" :axis z
      :sense at-most :bound-n 2.0 :scale-n 2.0)
    (support-moment :name "support-y-upper" :axis y
      :about-m (0.0 0.0 0.0) :sense at-most :bound-n-m 1.0 :scale-n-m 1.0)))
```

Every original inequality applies to the entire affine load ball. For a scalar
response `y(q)=y0+v^T q`, the adverse upper/lower values are `y0 +/- ||v||`.
The native owner retains that inequality's own coefficients and remeasures
the actual combined field. `at-most` and `at-least` are signed physical bounds;
zero and negative bounds are valid. A two-sided window uses two original
inequalities, each with a positive scale in the same physical unit.

`mean-displacement` integrates a Cartesian component over the selected
reference cut-volume band and divides by its actual retained native volume,
including supported material. The band is fixed independently of optimized
occupancy, aligns to initial octree planes, and must have positive numerical
volume. `support-force` integrates native numerical support traction on the
solid in N; `support-moment` tests that same traction with
`axis cross (position - about_m)` in N*m. These observations require an
authored embedded support and retain its Nitsche-consistent state and direct
material derivatives. Strongly clamped background-box reactions are not
available through these observation kinds.

Response constraints reuse the existing affine primal fields. The native
aggregate uses at most `min(limit_count, basis_count+1)` response adjoints;
only the common offset carries the changing material body-load derivative.
Compliance, responses and optional sampled strength enter one conservative
joint upper aggregate. Every original physical bound and all relevant
aggregates must pass for a design to enter the feasible archive. Exactly
zero response radius supplies no smooth norm gradient, so native smooth
optimization admission refuses such a baseline.

The source admits 1..=64 uniquely named limits. Names contain ASCII letters,
digits, underscores or hyphens, up to 64 bytes. Bounds are finite with
magnitude at most 1e15; scales lie in `[1e-12,1e15]` in their declared unit.
Both sharpness values lie in `[1e-6,1e6]`; when strength also declares
`joint-sharpness`, the values must agree. The memory admission envelope
includes bounded observation storage. Reports preserve original order, signed
bounds, units, observation patches/origins, separate adverse coefficients,
physical extrema, measured witnesses, residuals and complete gradient policy.
Continuation rebuilds the same observations and verifies the native accepted
and incumbent endpoints with all constraints enabled. Changing an observation,
bound, sense, support or moment origin changes the source-bound problem.

`examples/marquee/bracket-3d-affine-responses.fsim` declares a displacement
window, a support-force window and a support-moment upper bound together with
compliance and strength. Its inputs are a numerical demonstration; these
discrete linear-model estimates do not establish continuum serviceability or
support capacity.

### Enriched-grid assessment of the complete affine design

An optional `affine-grid-assessment` section rechecks the selected design
after a retained optimizer slice on a uniformly enriched active grid:

```lisp
(affine-grid-assessment
  :max-transfer-terms 500000
  :compliance-change-tolerance 0.02
  :response-change-tolerance 0.02
  :stress-change-tolerance 0.02
  :inventory-change-tolerance 0.0001)
```

The original physics envelope must allow at least one finer level and its
full uniform leaf allowance. Optimization continues on the initial grid;
assessment refines its active cells once and inherits their already-filtered
eroded and dilated physical occupancy. Each grid reassembles its native
self-weight and reference loads, then independently solves and maximizes the
complete affine load model. It preserves the authored geometry, constitutive
formulation, support and solver policy. Displacement averages use each grid's
own retained cut volume over the same physical observation band; both
normalizers are reported. Support forces and moments are reintegrated through
the same live reaction laws. There is no fine-grid refilter or optimizer step.

A passing `grid_assessment` requires both grids' strict physical compliance,
every signed response and sampled-strength bounds, and the native joint upper
constraint. It separately gates the whole compliance-model change
`||G_f-G_c||_F + 2||h_f-h_c||_2 + |c_f-c_c|`, each normalized signed-response
model change, the native matched-site stress-field and aggregate changes,
and the normalized dilated-inventory objective change. Matching worst values
alone is insufficient. Change tolerances never excuse physical cap excess.
Reports retain coarse/fine values and adverse coefficients, complete original
bound rows, sampled stress evidence, inventory changes, both frozen-witness
DWR decompositions and the adverse-direction switch corrections. These are
numerical two-grid observations, without a continuum or interval-certificate
claim. Sample-count dependence of the strength p-norm can itself prevent a pass.

Transfer terms are bounded by 4,000,000; all four finite change tolerances lie
in `[0,1e6]`, including an exact zero gate. The memory admission envelope
includes the extra operator, transfer, body-map and response/stress storage.
Geometry, Krylov and wall work consume the original cumulative budgets.
Assessment does not consume optimizer trial evaluations or alter the accepted
checkpoint, feasible incumbent or optimization history. A stopped assessment
retains its reason and spent work alongside the valid selected design.

`optimization_status` records the original optimizer outcome independently.
A completed optimizer whose checked design fails assessment reports
`grid-unresolved`; cancellation and budget stops retain their own statuses.
Resume can retry an incomplete assessment after optimization has finished,
without taking another AL step or replaying the initial gradient experiment.
The original source, executable and cumulative budgets still apply, including
the native endpoint verification work required for restoration. Existing design
and VTU fields describe the selected initial-grid design; the assessment is a
separate physical recheck and does not promote a fine-grid optimum. The joint
example is `examples/marquee/bracket-3d-affine-grid-assessment.fsim`.

### Bounded automatic refinement of the complete affine design

An optional final section after `affine-grid-assessment` enables one native
finer-grid redesign:

```lisp
(affine-grid-refinement
  :max-updates 20
  :max-optimizer-evaluations 500)
```

Candidate updates lie in `1..=1024`, and candidate optimizer evaluations in
`2..=10000`. The original grid envelope must admit two further uniform levels:
one for the candidate, another for its final full-family assessment. This mode
admits at most 4096 leaves, while other CLI modes keep their existing 2048-leaf
limit. The conservative memory envelope includes simultaneous refinement,
response, strength, native body-map and correction-ladder storage. The authored
initial level remains the reference for physical regions and observation bands;
the actual working tree determines the numerical hierarchy and exported fields.

A candidate starts only after source convergence or completion of the authored
source update allowance, with a physically feasible selected design and a checked
unresolved assessment. Stalled, penalty-limited, interrupted or failed source
optimization does not authorize a refit. The native preparation owner transfers
literal raw controls and physical region labels, preserves filter/SIMP/material
identity, and rebuilds material acceleration on the actual finer grid. Each grid
reintegrates the original reference loads and response laws, including its own
reference cut-volume normalization. No coarse primal, adjoint or AL state is
prolonged into the candidate optimizer.

The source and candidate have separate explicit AL allowances. `--budget` counts
additional accepted updates across both within one invocation. Geometry, linear
iterations and elapsed time spend the original cumulative physical allowances;
linear solves and preconditioner applications/setup products also retain
cumulative work counters. A retained preparation intent fixes one
candidate identity; completed seed-preparation cost is retained before candidate
gradient admission. Failed gradient admission or restoration can still consume
uncheckpointed work, as described by the existing restoration limitation.

Receipts retain `grid_refinement` context, exact original source marks and the
source receipt. `preparing` retains source AL state; `candidate` retains the
actual finer-grid checkpoint, history, audit and feasible archive. Restoration
reconstructs the bound topology, validates the original source and independently
re-solves the native endpoints. It neither repeats completed AL updates nor
reruns the admitted gradient experiment. The immutable public `design` remains
byte-identical to the source until promotion, while `working_design` binds the
live optimizer fields. Both artifacts are sealed outputs. Reports explicitly
identify the grids of selected, last-accepted and gradient-check evidence.

Only a completed candidate allowance plus a fresh complete-family native check
passing every original physical cap and joint constraint authorizes `promoted`.
Promotion is retained before a fresh candidate-to-finer assessment. An interrupted
final probe can therefore resume without repeating the candidate optimization;
a completed final probe is idempotent on resume. The original source assessment
never substitutes for this probe. One promotion is the CLI bound, not a claim of
grid convergence, cross-grid objective descent or continuum feasibility.
`examples/marquee/bracket-3d-affine-grid-refinement.fsim` demonstrates the input.

### Scientific field export for 3-D studies

`report <study-run> <ledger.db>` also exports `<study-run>.vtu` for the adaptive
SIMP, stress-limited, robust load-space and affine load-space 3-D producers. The generic exporter
uses the sealed selected-design artifact and needs neither original source
files nor a new solve. It retains physical node coordinates, VTK voxel corner
ordering, raw and projected cell densities, cut-cell volumes and the available
displacement fields. Stress exports retain sampled relaxed stress; load-space
exports retain all robust density realizations, basis displacements and the
worst-combination displacement. Affine studies also retain the common
`offset_displacement`, so the complete worst field can be reconstructed from
the retained basis and coefficients. Strength-constrained affine studies add
cell arrays `sampled_physical_stress_envelope` and
`sampled_relaxed_stress_envelope`, in Pa, plus integer `stress_sample_count`.
Each envelope is the maximum over that cell's retained quadrature witnesses;
different points can use different adverse loads. The compliance displacement
is not a simultaneous displacement witness for all exported stress maxima.
Counts distinguish unsampled cells, whose retained envelope entries are zero.
Missing or inconsistent declared strength evidence refuses export rather than
silently dropping the constraint. Older affine designs without strength retain
their existing field layout. The source artifact hash and explicit export
status accompany the path in text and JSON output. No field is invented when
there is no solved baseline or no feasible selected design.

Response-constrained affine studies also export one point-vector array named
`response_displacement_<index>_<name>` for every original signed inequality.
Each is reconstructed in metres from the retained common offset and ordered
basis fields using that limit's own adverse coefficients. Scalar force and
moment bounds remain in N and N*m in the report. The exporter validates source
order, unique names, observation units, signed senses, coefficient dimension,
unit-ball membership and finite superposition. It admits the complete field
expansion against the existing scalar budget before allocating output vectors;
no limit is silently omitted. Existing studies without responses retain their
previous field layout, and export performs no new equilibrium solve.

These cells are the active octree background boxes, not a reconstructed cut
surface or manufactured solid. Export preserves the selected incumbent's
Estimated authority. Bounded allocation and validation reject malformed field
dimensions, nonfinite data and inconsistent voxel geometry.

### Native delivered-power design

The existing command accepts `study examples/native-uncertainty/power-design.fsim design.db [--budget N]`. A `fsim-native-design-study :version 1` declaration maximizes one volumetric region's delivered power using complete native cooling solves. Geometry, materials, contact, solver settings, the initial state and requirements come from the referenced ordinary project. The physical coordinate is delivered watts: a positive authored duty is preserved, and authored watts become delivered watts divided by that duty. A transient schedule that replaces power in the selected region refuses before any candidate; zero duty is not a controllable power source.

The declaration supplies minimum/maximum watts, watt and kelvin tolerances, a total evaluation count, wall allowance, seed, asset paths and the explicit `nondecreasing-temperature-with-power` assumption. The lower endpoint must produce a feasible baseline. A passing upper endpoint is the largest allowed coordinate. Otherwise bisection retains a passing/failing bracket; completion requires both declared tolerances. An observed violation of monotonicity refuses. Each decision uses the original requirement limit minus margin. Steady projects use their native maximum-temperature QoI. Transient projects use the forward receipt's region-bound fine-grid sampled peak, including the original initial state, and retain the final native QoI separately. No adjoint is required.

The `native-cooling-power-design-v1` result retains every actual child run, project hash, QoI and conduction receipt, decision temperature, final temperature, and transient peak time/state. It always retains the highest-power observed feasible project. An infeasible lower endpoint, refused child or observed nonmonotonicity never becomes successful completion; budget exhaustion retains the accepted baseline with exit 6. Reported feasibility is for the declared finite numerical model, not the child's engineering uncertainty verdict, continuous-time safety, a continuum bound or global optimality.

`--budget N` limits additional candidates in one invocation; zero retains the model without solving. `study --resume study-<receipt-hash> design.db` restores the original model, assets and deterministic bracket without reopening source paths or re-solving accepted candidates. Original lifetime evaluation and wall limits persist. `report <study-run> design.db` exports JSON, HTML and the actual selected `.fsim` project when one is feasible; `package` uses the existing retained-artifact export. The package introduces no optimality or physical-error certificate.

### Native fan-speed design

`study examples/native-uncertainty/fan-design.fsim design.db` sizes one named
fan bank through the same ordinary native solve, retained recovery and project
export path. The `fan-speed-ratio` control declares positive dimensionless
bounds and tolerance and the explicit
`nonincreasing-temperature-with-fan-speed` assumption. Each candidate sets an
absolute ratio relative to the unchanged source curve and recomputes its
hydraulic operating point, correlation and conjugate thermal response. Other
banks, power, duties, materials, initial conditions and the requirement remain
unchanged.

The search first evaluates the maximum-speed baseline and refuses if even that
candidate violates the limit minus margin. It then evaluates the minimum
speed, accepting it if feasible, or bisects the infeasible/feasible interval.
Completion requires both ratio and kelvin tolerances; the retained incumbent
is always the lowest-speed observed feasible project. Nonmonotone observations,
failed native solves and exhausted budgets keep their explicit outcomes.
Steady and transient decisions use the same final-temperature and
fine-grid-sampled-peak rules as power sizing, including initial overheating.
Transient sizing, probability observations and nominal calibration share one
peak reader. Every operating case binds its own sealed child, requirement
region, complete fine history and verified final temperature before its peak
can establish feasibility.
The distinct `native-cooling-fan-design-v1` producer binds recovery to the
original fan objective and reports `fan_speed_ratio`, `fan_bank` and
`bracket_width_ratio`. No minimum electrical power/noise, global monotonicity,
continuous-time temperature or physical-safety claim is inferred.

### Native cooling design across finite operating cases

An optional `:operating-cases` list applies the existing fan-speed or delivered-power
search to a fixed set of authored conditions. Each candidate uses the ordinary
native solver for every case; only a complete group contributes its maximum
temperature to the existing monotone bracket and feasible-incumbent selection.
Exact ties retain authored order. Evaluation budgets count declared case
observations, with ordinary native-run cache reuse. A partial group is retained
and resumes at its next missing case; it cannot establish feasibility.

The `native-cooling-fan-case-design-v1` and
`native-cooling-power-case-design-v1` drivers retain raw case observations,
complete candidate maxima and governing-case identity. The selected project is
the actually evaluated governing case at the chosen control. Claims cover only
the authored finite cases, without probabilities, interval robustness or
unlisted-condition guarantees.

### Steady system studies

`study <study.json> <ledger> [--budget N]` accepts
`frankensim.system-study.v1` with a relative `frankensim.system.plane-section.v1`
scene. The [layered wall example](../../examples/system-study/README.md)
gives the input grammar, cost formulas and independent resistance check.
Each of 1–16 independent uniform inputs names an existing numeric scene
path and declares its SI unit. The caller supplies the unit label. The
solver interprets values in the units of the selected field. Scene budgets
are fixed. Select 1–8 named `temperatures_k`, `outward_w_m` or `contact_w_m`
readings. Missing, repeated or incompatible bindings refuse before a run.

`fs-uq` supplies random draws, replicated Latin hypercubes and Jansen
first-order and total Sobol indices. Each solve runs the ordinary `system`
plane-section model once for all readings. Each design uses at least two
samples per repetition and at most 16,384 total solves. The study file is
bounded at 64 KiB and the scene at 1 MiB. Standard errors describe sampling
variability only. No continuum, material uncertainty or safety bounds follow.

The `system-section-study-v1` driver retains both inputs, the solver version
and ordered sample vectors. Resume checks the input bits against the same
sampling design and skips completed physical solves. The file's wall time
is cumulative. A failed solve preserves its ordinal, inputs and the completed
prefix. Final statistics require the complete design. A constant response
with zero sampled variance has no defined Sobol indices. The steady driver
accepts no time series and supplies no implicit time reduction.

### Native cooling probability study

`:qoi "temperature-peak"` selects the requirement region's maximum over the
original initial state and every accepted fine-grid transient state. It reuses
the ordinary native solve and its sealed `sampled_peak` observation; no adjoint
or second trajectory is needed. `temperature-max` retains its final-state
meaning. Both use the base project's unchanged at-most `temperature-max` limit
minus margin. A steady base, missing/incomplete peak, wrong run/region or
inconsistent peak endpoint refuses instead of substituting the final value.
Observation and calibration share one checked selection, binding the earliest
maximizing fine state and the complete retained history to the verified final
temperature. A missing, reordered or contradictory endpoint refuses.
Monte Carlo, replicated QMC/LHS, Sobol sensitivity, Bernoulli compliance and
coordinate-secant mean controls use the selected observable through the same
sampling and retained recovery paths. Nominal-adjoint mean controls request the
native sampled-peak adjoint and bind its selected state, time, value, active
vertex and reverse prefix to the retained forward peak. The deterministic
active branch may be nonunique; its tie count and branch scope are explicit.
These coefficients are frozen before independent probability observations and
serve only as centered mean controls, without claiming a unique maximum
derivative. Existing material and boundary chain rules use the genuine native
coefficients. At an initial peak, future contact influence must be exactly zero.
The adapter still reproduces the sampled interface, card and resistance before
returning zero without requesting a source slope at a valid card knot. A nonempty
reverse prefix retains ordinary source-slope admission.
Raw temperatures, probabilities and compliance decisions remain
unchanged. Reports name the observation explicitly. Peak statistics remain
Estimated: neither the final-field error budget nor a sampled maximum supplies
a continuous-time or continuum upper bound.

`study <study.fsim> <ledger.db> [--budget N]` recognizes
`fsim-uncertainty-study :version 1` and executes the
`native-cooling-uncertainty-v1` producer. The example is
`examples/native-uncertainty/study.fsim`. It binds 1..=32 explicitly independent
uniform inputs to an admitted native cooling project, with 2..=256 fixed-count
Monte Carlo samples and an explicit sampling seed and total wall allowance.
Every accepted observation comes from an ordinary geometry import, material
resolution, staged solve and retained `temperature-max` QoI. Probability support
does not widen the base's operating envelope or card domains, change its solver
policy, or convert an engineering interval into a probability distribution.

Each observation retains its ordinal, parameter values, child run, project hash,
QoI receipt and kelvin value. Only a completed fixed-count study publishes its
mean, sample standard deviation, descriptive standard error, empirical quantiles
and pass fraction against the requirement's limit minus its explicit margin.
Partial, cancelled and refused runs retain accepted observations with
`statistics: null`. A refused physical sample terminates the study at that
ordinal; it is never clipped, counted as a pass, replaced or skipped.

`--budget N` caps additional samples in this invocation; zero admits and retains
the model without evaluating it. `study --resume study-<receipt-hash> <ledger.db>`
loads the bounded statistical checkpoint, verifies accepted child QoIs, and uses
retained project, geometry and card bytes without reopening the source paths.
The original total sample and cooperative wall allowances continue across
resume. Completed and refused terminal receipts return unchanged. Study outputs
are committed together at invocation completion; completed child solve evidence
has its own normal solve-stage durability. Input bytes obey an explicit fraction
of the base memory budget; this is an admission cap, not measured peak RSS.

The existing `report` and `package` verbs export retained study artifacts.
Replay on the same numerical implementation reproduces the completed report;
invocation wall use and checkpoint ancestry remain separate receipt data.
All version-1 statistics are Estimated, advisory descriptions of the declared numerical
input model. They do not supply confidence sequences, optional-stopping
decisions, physical validation, continuum-error certificates or compliance
signoff, and they do not replace the child's engineering uncertainty budget.

Version 2 requires a predeclared `bernoulli-mixture` compliance policy with
required probability, alpha and minimum sample count. The model's raw
`temperature-max <= limit - margin` indicators enter fs-eproc's fixed
Beta(1/2,1/2) likelihood mixture. At or above the declared minimum, a lower
confidence bound at least the target means `meets-probability-target`; an upper
bound strictly below it means `below-probability-target`. Either stops with
`decision-reached`, termination `probability-target`, and exit 0. An unresolved
lifetime sample cap returns `budget-exhausted`, termination
`lifetime-sample-budget`, and exit 6. Resume cannot change the retained policy
or add to the declared lifetime cap. Version-1 bytes and semantics are unchanged.

The version-2 `compliance` report contains both probability-confidence endpoints,
the empirical frequency, policy, count and decision; `statistics` stays null.
All-pass or all-fail samples retain nonzero probability uncertainty. Mathematical
time-uniform coverage requires the declared Bernoulli model; deterministic
floating-point inversion is Estimated and is not an outward-rounded proof.
No mean control variate, QMC-point confidence claim, replacement of failed
samples, physical-error bound or safety-signoff authority is introduced.

Version-3 frozen mean controls also compose with `:method latin-hypercube`
and its explicit replicated layout. Coordinate-secant or nominal-adjoint
calibration finishes before probability observations; its completed probes
and frozen coefficients survive the existing native resume path. Only complete
independent hypercubes enter the controlled mean and between-replicate error.
The raw `lhs` report, retained child temperatures and numerical compliance
remain unchanged. `mean_control.estimate.statistical_unit` explicitly names
`complete-independent-latin-hypercubes`. Neither adjusted samples nor their
errors acquire physical-QoI, confidence-sequence or compliance authority.
See `docs/NATIVE_LATIN_HYPERCUBE.md` for the executable study declarations.

A native study started again from the same file in the same ledger reads the
steps that ledger holds instead of storing them twice. This covers uncertainty
studies, power and fan designs, and the thermal-radii study. The same command
returns the same run and adds no operation; a larger `--budget`, or a start
after a kill, goes on from the held steps, and the finished run is the one an
uninterrupted start gives. Uncertainty and design studies reuse the held child
solves and keep the wall time charged for them. The thermal study computes its
steps again and charges that time to the new start.

For a native transient project, version-3 `nominal-adjoint` mean controls select
the existing final-time accepted-trajectory adjoint. Calibration binds the sealed
run's storage law, final temperature, horizon and fine-grid state count before
using its accumulated derivatives. Power coordinates retain the authored duty;
a workload schedule that replaces static power gives that static coordinate a
zero derivative. Capacity convection coefficients convert the sampled
`dT/dlog(h)` to `dT/dh`; enthalpy convection uses the accumulated absolute
derivative of the original declared law. Natural reservoirs, air branches, fan
banks and radiating surfaces retain their distinct physical identities.
Varying unsupported coordinates refuse with a secant alternative.

Transient initial-state inputs use those same native trajectories. The
`initial-temperature` coordinate for entity `initial-state` changes the original
uniform temperature under constant-capacity storage and consumes the original
uniform-initial-temperature adjoint. `initial-specific-enthalpy` names one
original region in explicit `from-regional-enthalpy` mode and consumes that
region's specific-enthalpy derivative, preserving its material index and
reference density. Neither converts a temperature derivative to an enthalpy
derivative or edits a constitutive chart. Both support final-time and sampled
peak mean calibration; an initial selected peak retains its direct initial-state
sensitivity even though future power and boundary controls have zero influence.
Raw probability samples and existing replay retain their unchanged semantics.
The startup-control regressions use real sampled projects and native solves;
the controls remain local discrete derivatives, with the original chart-knot,
maximum-tie and physical-evidence limits.

Authored storage uncertainty uses the same path. `thermal-capacity-scale`
names `thermal-storage` and scales only the original explicitly declared
constant regional capacities. The native adjoint differentiates a common
multiplier of the sampled capacity matrix at one, so the adapter divides that
coefficient by the actual sampled scale after checking every original region,
source and capacity-times-scale value. `enthalpy-reference-density` consumes
the native absolute density derivative for its exact regional material index
and sampled density in kg/m³. It preserves the stationary geometry and original
h/T chart, initial specific enthalpy, source/card identity and conductivity law.
Both support final and sampled-peak calibration; their coefficients are zero
when the selected peak is the initial state. Positive-support admission and
the original source-law restrictions remain in force for all actual samples.
These are declared engineering controls, not inferred material-card bands.

Both storage modes supply independent uniform prescribed-bath temperatures and
original outward heat-flux densities held through the full selected trajectory.
Calibration checks the exact sampled kelvin or W/m2 value, the original boundary
law, unique target, control scope and fine-grid coverage. Baths additionally
require available independent-control status; shared prescribed vertices cannot
supply independent coordinates. Flux derivatives retain their absolute W/m2
coordinate and outward sign without a second timestep factor or nominal-flux
division. The native mixed-control regression combines contact pressure, power,
bath temperature and heat flux, comparing boundary gradients to fresh physical
finite differences and checking unchanged raw sample statistics plus
source-independent resume of the frozen calibration.
Sampled-peak and steady adjoint requests are never silently reinterpreted as the
final-time objective.

Manufactured contact pressure, thickness, gap and torque also use this native
calibration path for both capacity and enthalpy storage. The calibration view
requests `temperature-final-material-adjoint`, then converts each named
resistance-scale trajectory derivative through the same selected-source chain
rule as steady contact calibration, evaluated at the sampled marginal mean.
The complete final prefix, unit scale, interface identity, unmapped trace and
source claim must agree. Source endpoints, unequal-slope knots and missing
derivatives still refuse; raw physical samples do not acquire an adjoint request.

Raw probability trajectories, compliance and retained temperatures are unchanged.
The frozen mean control and calibration receipt use the existing budget and
source-independent recovery path. The derivative remains a selected numerical
branch and does not certify smoothness at a tied maximum or physical accuracy.
`data/reference-project/cooling-transient-uncertainty.fsim` is a runnable example
with declared power and convection laws over the existing transient model.

### Normalized thermal study

`study <study.fsim|study.json> <ledger.db> [--budget N]` executes the existing
scalar Poisson/CutFEM radius optimizer. The canonical example is
`examples/marquee/thermal-2d.fsim`: unit source, zero temperature on all outer
and hole boundaries, unit square, dimensionless compliance, fixed hole
centers and area equality. The executable reader rejects fields that do not
survive canonical recognition, including ignored geometry or unit declarations.
The separate free-boundary elasticity producer executes the real level-set
optimizer; q61wp.16 remains partial against its broader error-control goals.
It admits 1..=256 steps and mesh levels 2..=6.

A finished single-load `elasticity-2d` study (plain, projected-volume or
projected-stress) states two things about its design, in the receipt, the report
JSON, the HTML report and the text output. Unfinished and multi-load studies
state neither.

`compliance_limit` is a limit no layout of the same area can beat:
`lower_limit_j`, `material_area_m2` and `checked_by`. It is proved for the exact
two-dimensional problem and travels as a claim of the evidence package that
`fs-checker` recomputes from the displacement it carries. If it cannot be
computed, the study still ends normally and the object holds only `refused` with
the reason.

`design_compliance` is the compliance of the design itself, an estimate. The same
bilinear shape is solved on the study's grid and on grids two and four times as
fine (`grids`). With `r` the ratio of the last two steps, taken as 1/4 if less, the steps
still to come add up to `r / (1 - r)` times the last one. `estimate_j` is the
finest value plus that amount, and the amount is also the margin, stated under
`error_terms` as `discretization_cut_cells_and_quadrature_j`: the three are not
separated, because each finer grid also cuts its cells finer, and `quadrature`
says so. `geometry` compares the area the solver integrated on the study's grid
(`integrated_material_area_m2`) with proved bounds on the area of the shape
itself (`material_area_from_m2`, `material_area_to_m2`: pieces of 1/65,536 of the
design box's side that are certainly material, plus those its boundary crosses),
and states how far apart the two can be (`material_area_error_at_most_m2`). The
claim's text and the HTML report repeat it; the text output does not, because the
short form prints study lines to readers whose part is not the unit design box.
`solver_relative_residual_at_most` is the gate every solve passed.
`rounding`, `material_data`, `load` and `two_dimensional_model` are `NO-DATA`. The
package carries the estimate as an estimated claim with the margin as its
dispersion; changing either breaks the claim's hash. `above_limit_percent` holds
both ends of the gap to the limit. Steps that grow, change direction or hardly shrink
(`r` above 4/5, where the steps still to come would exceed four times the last), a refused
grid (`stopped`) and the end of the study's wall time give `estimate_j` null, the
margin `NO-DATA` and no claim. The margin is not a bound: in six test cases it reached
the range of the exact value found by a separate program, covering all of it in
five and part of it in one.

`narrowest_member` is the width of the narrowest member of the finished shape and
a point on its outline (`width_m`, `at_m`, `cells`), read straight across the
member from the level set to `resolution_m`, a tenth of a cell. It is null for a
shape without a member, such as the full plate. The clamped edge does not bound a
member; the other three edges of the plate do. The tip of a pointed corner is no
member; a neck between two openings is one.

`:min-member-width-m W` under `constraints` states a smallest member width for the
plain single-load study. The run is the one without a width until the last quarter
of the declared steps. Then every narrower member is widened or removed, whichever
leaves the smaller compliance at the same area, decided by solving the plate both
ways one member at a time. No hole opens after that. `stated_minimum_m` and
`meets_stated_minimum` compare the measured width with `W`, and the measurement
shares no code with the step that holds it. `W` has to span at least two cells and
at most half the plate; a smaller one is refused with the mesh level that resolves
it. A study that is paused and resumed ends with the same shape. The projected and
multi-load optimizers refuse a width. A width the area cannot
accommodate ends above the area target, which the study reports as
`constraint-unmet`. The choice of members is one pass and not a search over all
combinations.

For the plain or projected-volume single-load `elasticity-2d` producer, append
`(assessment :type elasticity-dwr :max-solves-per-attempt 2)` after the optimizer
section to assess the exact final accepted design. This explicit opt-in requires
at least 256 MiB admitted memory for the coarse/enriched state pair and the
mesh level 2..=5, one below the finest study, because the enriched state is
solved one level finer; level 6 is refused before the run. It authorizes two assessment solves
per attempt, each capped at 60,000 CG iterations with a 1e-12 recomputed
Euclidean relative-residual target. Memory is an admission allowance, not
measured peak RSS. Single-load projected-stress mode still refuses this
assessment request. An explicit weighted-sum load family is supported below.

The final optimizer update is durably retained before assessment starts.
Cancellation and lifetime-wall-budget checks bracket the indivisible DWR phase.
An interrupted attempt preserves the accepted geometry, records elapsed wall
time and leaves assessment pending; a numerical refusal retains its reason and
elapsed charge with `numerical-failure`. Resume can retry assessment on the
already complete optimizer checkpoint without another geometry update. A
completed terminal assessment is reused without solving again. Disabled
assessment leaves existing output unchanged.

The retained report, receipt continuation and HTML expose signed estimated
goal error, absolute cell-indicator sum, coarse/enriched compliance on the
same bilinear geometry, residual contribution breakdown, actual solve
residuals/iterations and geometry identity. Absolute indicator sum is marking
mass, not an interval radius. No certified continuum-error bound, adaptive
optimization, physical validation or optimum is claimed. An unmet material
constraint remains `constraint-unmet` even if error assessment succeeds.

Projected-volume final assessment binds the actual feasible current design,
including the prepared baseline when a bounded search accepts zero updates.
The existing constraint evidence records an optional `optimizer_terminal`
before the assessment starts. This distinguishes a finished
`no-feasible-descent` search from a paused optimizer: cancellation or numerical
refusal can retry only the assessment, without repeating projection, optimizer
recovery solves, candidates or accepted updates. An assessed stalled design
remains `no-feasible-descent`; estimated numerical error does not establish
optimization convergence. Prescribed regions and refinement-origin geometry
are retained unchanged, and the assessment uses the declared final grid.
Disabled assessment omits this terminal marker and preserves existing behavior.

The `final_dwr_assesses_the_retained_design_and_resume_reuses_completed_work`
binary regression exercises numerical reporting and final-checkpoint recovery.
Projected-volume regressions additionally cover a genuinely accepted feasible
endpoint, a zero-update feasible stall, stops before and after the real DWR
phase, retry without search/recovery callbacks, and completed-result reuse.

The existing projected-stress independent-load study also accepts this same
assessment when its aggregate is `weighted-sum`. Its explicit
`:max-solves-per-attempt` must be exactly twice the declared number of load
cases (including the primary case and every zero-weight case), so two cases
require `4`; the native limit of 16 cases caps an attempt at 32 solves.
Cases are assessed sequentially on the unchanged final level set with the
same per-case traction support/vector, material and solver as the optimizer.
The 256 MiB minimum and mesh-level limit 5 apply; only indicator evidence is
retained between cases, not previous displacement systems. Coarse compliance
must reproduce every retained case and the weighted sum bitwise before the
assessment is published. Results retain per-case and weighted coarse/enriched
compliance, signed estimates, absolute indicator mass and residual breakdowns,
plus each actual solver residual and iteration count. Weights are not
probabilities; forces are never summed before equilibrium. Worst-weighted-case
objectives refuse this linear-sum assessment rather than hiding active-case
switches. Compliance DWR does not estimate or certify stress error.

Only an area- and sampled-stress-feasible `completed` or `no-feasible-descent`
endpoint is assessed. A zero-update feasible baseline is eligible. Paused
optimization, exhausted work during stress restoration and infeasible
restoration stalls perform no assessment solves; the latter retain an explicit
assessment refusal with the existing optimizer status. The load-family history
retains its `optimizer_terminal` before assessment, and cancellation is checked
before each two-solve case and before final publication. Each case remains
indivisible. Resumption retries only assessment of the retained endpoint, even
with zero recovery-solve allowance; it neither restarts candidate search nor
re-solves optimizer recovery. Interrupted attempt wall time remains charged,
and completed assessments are reused byte for byte. Numerical assessment
refusals retain the accepted geometry and permit assessment-only retry.

Every accepted transition retains the source, iteration log, exact parametric
geometry, SVG/HTML report, JSON summary and format-9 package in one ledger
transaction. A `study-<receipt-hash>` run ID names that immutable checkpoint.
`report` and `package` accept this ID plus its ledger and export retained bytes
after checking their hashes, kinds and producing-operation lineage. Package
export re-runs the structural checker. A partial study report remains visibly
partial and Estimated; neither a checker pass nor iteration exhaustion proves
an optimum or a guaranteed PDE error bound.

`study --resume <study-run-id> <ledger.db> [--budget N]` uses the returned
`run_id` (`study-<receipt-hash>`), not the stable `receipt.study_id`, and replays the retained prefix
and requires the same trace before advancing. It recharges prior wall use and
also meters replay; it does not reset the original budgets. `--budget N` caps
new iterations in this invocation, while the declared total iteration limit
continues across resume. Replay checks remaining wall time between solves and
refuses with the retained checkpoint if it cannot reconstruct the prefix within
budget. Successful resume charges replay time; an aborted replay publishes no
new checkpoint, so its failed-attempt cost is not durably accumulated.
Wall/core time uses the session governor. The current
memory envelope is admission-only (at least 128 MiB, mesh level at most 5,
at most 32 holes and 256 steps), with no measured RSS enforcement. Cancellation
is polled between bounded transitions through the internal gate seam; the
binary has no OS signal handler. Pre-cancellation publishes no operation.
Budget exhaustion exits 6, cancellation exits 130, and ledger/export failures
cannot report success. A geometry artifact is the exact circle/plate
parameterization, not a sampled SDF grid. Full .20 acceptance remains open.

- stdout carries final result records only;
- stderr carries diagnostics and, for solve in JSON mode, one
  `frankensim.cli.solve-progress.v1` JSON-line per completed stage and per
  budget warning;
- JSON mode emits one complete object per line in deterministic field order;
- text mode emits stable `key=value` result rows and `ERROR`/`FIX` diagnostic
  pairs;
- exit `0` is success, `2` usage, `3` input I/O/encoding/size, `4` project or
  run refusal, `5` unavailable product stage or solve stage gap, `6`
  budget-exceeded honest partial, and `130` explicit cancellation observed
  before publishing a cinematic result. The older solve driver retains its
  existing refusal-class cancellation surface; this bead does not silently
  redefine that separate compatibility boundary.

Diagnostic codes and fix text are machine-facing compatibility surface.
Human prose may improve without changing a code or exit class.

Each machine code maps to exactly ONE exit class regardless of which layer
catches it. In particular the card-pack resource caps
(`cli-solve-card-pack-count`, `cli-solve-card-pack-size`) always exit `3`
(input/resource cap): such invocations match the documented grammar — the
card-pack flags are unbounded repetition — so `2` (usage) would misreport
correct syntax, and the cap is enforced at parse, read, and admission layers
without changing the class (bead p63op).

## Error model

Command-line failures are `Diagnostic` records with stable codes on stderr
plus a result record naming the status. Import failures are
`GeometryImportRefusal` values; solve failures are `SolveRefusal` values
(code, optional stage, what, fix, optional owning-bead dependency, optional
run identity, optional recorded ledger operation). Both refusal families are
retained in the ledger when a ledger is open and the refusal happened inside
a stage; recording failure degrades loudly into the refusal text rather than
silently. Budget exhaustion is not an error: it is a successful
`SolveOutcome` with the `budget-exceeded` status, because the work performed
is real and durable.

Solve refusal codes: `cli-solve-project-invalid`, `cli-solve-budget`,
`cli-solve-session`, `cli-solve-ledger`, `cli-solve-ledger-transaction`,
`cli-solve-import-evidence`, `cli-solve-import-envelope`,
`cli-solve-work-envelope`, `cli-solve-assignment`, `cli-solve-capability`,
`cli-solve-stage-gap`, `cli-solve-conduction-undeclared`, `cli-solve-qoi-undeclared`,
`cli-solve-run-incompatible`, `cli-solve-conduction-mesh-quality`,
`cli-solve-cancelled`, `cli-solve-run-id`,
`cli-solve-unknown-run`, `cli-solve-resume-identity`,
`cli-solve-resume-complete`, `cli-solve-resume-budget`,
`cli-solve-ledger-path`, `cli-solve-ledger-open`, `cli-solve-budget-exceeded`,
`cli-solve-usage`, `cli-solve-card-pack-read`, `cli-solve-card-pack-size`,
`cli-solve-card-pack-count`, `cli-solve-card-pack-source`,
`cli-solve-card-pack-decode`, `cli-solve-card-pack-identity`,
`cli-solve-card-pack-conflict`, `cli-solve-material-nonfinite`,
`cli-solve-material-receipt-envelope`.

The `material-resolve` stage additionally propagates `fs_project::bind`'s own
violation codes verbatim (`project-material-card-unknown`,
`project-material-state-mismatch`, `project-material-unbound-region`,
`project-binding-domain-uncovered`, and the rest of that vocabulary). This is
deliberate: flattening every binding cause into one CLI code would destroy
the diagnostic identity the binding layer already defines.

## Invariants

- Argument order never changes semantic output except for the documented
  position-independent `--json` flag.
- A successful validation has exactly zero `DecodedProject::findings()` and
  no filled-in default. It has a canonicalization receipt exactly when the file
  is laid out differently from its canonical text.
- Every refusal has a non-empty code, message, and suggested fix.
- User-controlled strings are escaped before JSON emission; every JSON record
  is one line.
- No unavailable `report`, `package`, or `compare` invocation writes a run, report, package,
  checkpoint, or ledger artifact. A solve run writes only through its staged
  operations, and a stage the driver cannot execute refuses with retained
  evidence instead of substituting a skeleton stage.
- Solve run identity is derived before any side effect, printed in every
  result record, and bound as the `session` of every operation the run
  writes; the same project in the same workspace always derives the same run.
- Each completed solve stage commits atomically: stage receipt, sealed driver
  state, exact sealed lineage links, and terminal outcome land together or not at all
  (fs-ledger's crash battery is the durability authority).
- The driver state sealed after stage N lists exactly stages 0..=N with their
  positive, distinct, increasing operation ids and receipt hashes. Resume uses
  the unique longest fully re-attested retained prefix; a malformed candidate
  cannot lend authority to its decoded fields, and equally long valid
  competitors refuse as ambiguous.
- The single-core `solve` and `run` stage driver records finite nonnegative
  cumulative consumption with `consumed_core_s == consumed_wall_s` atomically in
  ledger `metrics` (`driver.consumed_core_s`, `driver.consumed_wall_s` at
  `t = ordinal * 2 + 1` per stage op and `t = 101` on the terminal op) while
  keeping sealed stage checkpoints (`consumed_core_s = 0.0`,
  `consumed_wall_s = 0.0`) and terminal run receipts free of wall-clock fields.
  Identical `solve`, `run`, `study_thermal`, `study_uncertainty` (including
  `design`), and `study_elasticity` (2-D and all four `sdf3` drivers)
  executions therefore reproduce bit-identical checkpoint, receipt, and
  `study-<hash>` identities under `Ledger::replay_verdict`, and same-ledger
  reruns of completed runs re-attest and return the retained receipt without
  writing duplicate ops. A non-finite or backward fresh clock refuses before a
  checkpoint or lineage seal is published.
- A pre-cancelled solve publishes nothing; cancellation between stages leaves
  the completed prefix durable and resumable with bit-identical stage
  evidence relative to an uninterrupted run. Cancellation during fresh or
  resume evidence verification returns `cli-solve-cancelled` directly with no
  refusal operation, stage receipt, checkpoint, seal, progress line, or
  terminal-success publication. A zero-stage prefix recommends a fresh retry;
  `--resume` guidance is emitted only after at least one durable stage exists.
- Budget continuity survives resume: recorded consumption metrics are
  re-attested monotonically across the completed prefix (missing or regressing
  driver consumption metrics on deterministic checkpoints refuse with
  `cli-solve-resume-identity`; legacy v1 checkpoints with positive sealed
  consumption remain readable) and re-charged before any new stage runs, so a
  resume that would already be exhausted refuses with `cli-solve-resume-budget`
  rather than resetting the meter.
- Import accepts exactly one source for every exact project geometry row and
  no extras; declaration order, not insertion order, determines retained rows.
- Raw bytes must reproduce the project row's FNV source hook and exact
  `fs-io` parser version before promotion.
- Import refuses a caller-owned ledger transaction so its artifacts,
  extension rows, lineage, and terminal outcome commit or roll back together;
  solve refuses a caller-owned transaction for the same reason.
- Every import and solve operation freezes project-derived units, seed,
  budgets, versions, and capabilities in the ledger Five Explicits. Frozen
  import IR also binds every import/assignment resource limit and, in project
  declaration order, exact source-row identity, source unit, repair cap or
  STEP root and target-spacing bits, and ordered named-group mappings. Caller
  path labels do not enter semantic identity. Frozen solve stage IR binds the
  stage name, ordinal, run identity, project hash, and driver version.
- Solve admission checks frozen raw-source byte caps against streamed actual
  lengths (including checked aggregate addition), assignment request and
  predicate-work caps against the exact project and promoted PLY face counts,
  mesh vertex/face and named-group face-range caps against canonical retained
  PLY, and selected-face totals against canonical retained assignment-report
  rows.
- A STEP success retains both lower receipts and writes/assigns the exact
  repaired soup whose counts and fingerprint appear in the import receipt.
- Caller-supplied named-group face ordinals are never laundered across
  face-removing repair. Duplicate/degenerate removal with non-empty groups
  refuses until an adapter supplies an explicit remap or callers use geometric
  selectors. Orientation-only repair, vertex compaction, and appended hole
  faces preserve existing face ordinals.
- Successful import never truncates assignment results: resolver/report count
  must equal the prepared geometry count.

## Determinism class

Argument parsing, validation formatting, unavailable-stage refusals, and
geometry import identities are pure functions of arguments and input bytes
except for the explicit file/ledger boundaries. They read no clock, RNG,
network, or machine state.

Solve stage receipts, driver-state payloads, run identities, and operation IR
contain no wall-clock values; operations use logical times, so deterministic
stages reproduce identical artifact content hashes across independent runs
and ledgers (conformance-tested). Wall time enters only budget accounting
(the meter and the `wall_s` reporting fields) and is explicitly not identity.
Whether a run ends `completed` or `budget-exceeded` is wall-clock dependent
by design — a budget is a wall phenomenon — but every artifact the run
retains on either path is deterministic.

## Cancellation behavior

Validation is bounded by the 16 MiB CLI input cap but has no asynchronous
cancellation surface.

Geometry import has explicit source-count, per-source-byte, aggregate-byte,
and assignment-work caps. It polls the supplied `fs-exec::Cx` before source
work, per source, before and after promotion, and before ledger publication.
A pre-cancelled attempt publishes nothing. Once the atomic SQLite transaction
begins, the bounded ledger calls finish or roll back; cancellation does not
leave a partial successful operation.

The solve driver owns a caller-supplied `fs-exec::CancelGate`. It polls at
every stage boundary and throughout solve-owned evidence materialization,
stream verification, incremental UTF-8 validation/copy, JSON cursor
advancement, PLY body scanning, canonical payload decoding, writer-token
verification, named-group face-reference and duplicate validation, retained
project comparison, import-IR canonical comparison, and reconstructed
stage-receipt comparison. Solve-owned artifact readers poll at phase entry
before ledger dispatch, before and after every shared controlled tile, and
again after the controlled reader returns before classifying a missing,
stopped, corrupt, or complete result. Byte scans and comparisons use an
input-byte checkpoint cadence no wider than 64 KiB and repeat the current
checkpoint after inspected work before returning a mismatch or parse error.
It also polls after every successful stage body immediately before clock,
charge, or ledger publication. Cancellation returns `cli-solve-cancelled`
directly; it never passes through the retained-refusal writer, so the already
durable prefix is unchanged.

The 64 KiB value is an input-byte checkpoint cadence, not a wall-clock latency
claim. The controlled fs-ledger reader hashes and delivers one shared
at-most-64-KiB tile before invoking solve; a callback break prevents later
tile hashing/delivery. Its SQL engine may already have materialized the
containing storage row of up to 4 MiB. JSON cursors poll at phase entry, at
each crossed fixed boundary, and at the final current position before their
wrapper classifies success or syntax failure. UTF-8 conversion and output
reservation results, byte-comparison mismatches, named-face range failures,
and PLY line/header/payload failures are likewise classified only after the
post-work checkpoint. Import named-group duplicate checks preserve the
writer's face and group order: they reserve each complete duplicate set once,
scan face references in tiles representing at most 64 KiB of `u32` values,
and bound every solve evidence label at 4 KiB. The enclosing operation IR
inherits fs-ledger's guarded `MAX_OP_IR_BYTES` 1 MiB ceiling.

Allocation and the named duplicate-set insertion itself remain bounded opaque
intervals. Retained project parsing through `fs_project::parse_sexpr` is one
opaque call over at most `MAX_PROJECT_BYTES` (16 MiB), bracketed by phase-entry
and completion checkpoints; solve makes no intra-call latency claim for that
lower-layer parser. Canonical import-project rendering and canonical stage
receipt construction are also captured as bounded opaque calls bracketed by
entry/completion checkpoints, followed by tiled byte comparison. State-envelope
decoding is bounded by 4 MiB and bracketed before its result is classified.
The PLY preflight, payload walk, and writer-spelling wrappers each repeat a
bounded post-result checkpoint, including on short malformed input. Canonical
JSON integer and finite-float token widths are capped before standard-library
numeric conversion; the finite writer bound is 327 bytes, including the
negative smallest subnormal. The binary does not yet install an OS signal
handler; gate wiring exists at the library seam and is conformance-tested
there.

## Unsafe boundary

No unsafe code.

## Feature flags

- `cooling-design` (on by default) runs `cooling-network resistance-design
  <model.json> <design.json>`: bounded branch-resistance and optional fan-speed
  sizing against a declared mean or hotspot temperature limit with fs-ascent's
  projected augmented-Lagrangian optimizer. Its `authority` is
  `nominal-estimate`; status `feasible-incumbent` is an independently replayed
  nominally feasible design over every declared case, not optimizer
  convergence; `locally-converged` means the optimizer stopped converged at
  that selected point. Neither status claims a global optimum.
  `--no-default-features` builds refuse the verb by name
  (`cooling-design-feature`). `examples/cooling-network/RESISTANCE_DESIGN.md`
  runs it on tracked inputs.
- `sdf3-study` enables the numerical 3-D compliance and stress-constrained
  study producers described above.
- `thermal-verification` (on by default) computes an explicitly requested
  `temperature-volume-mean-bound` report on native conduction solves. Declare
  exactly one report without an output `:region`; the selected volume is the
  existing `temperature-max` requirement region. The separate mean output
  does not replace or certify that maximum-temperature requirement.
  `examples/verified-mean` runs one end to end on the tracked AA6061 card.

The mean producer bounds the nominal linear PDE on the final published
polyhedral mesh domain using the existing equilibrated primal and dual flux
verifier. It retains the original field, source, boundary data, material cards
and exact pinned property receipts. Constant scalar conductivity is admitted
from an explicitly unconstrained source claim, or from a finite
`ConstantWithinValidity` temperature domain when the retained whole-continuum
slab comparison places the entire continuum temperature range inside that
domain (`docs/FINITE_MATERIAL_MEAN_BOUNDS.md`); flat sampled curves remain
refused. Matching finite-resistance contacts preserve the original paired
faces, independent temperature traces and source query receipts. Their
resistance-weighted temperature jumps enter the existing broken-H1 continuum
majorant; the selected region is bounded in the complete contacted assembly.
Contact resistance must likewise be a constant scalar claim whose source
domain is unconstrained or established by the same whole-continuum
comparison, which then carries the contacts' finite-resistance jumps.
Sampled/state laws, caller-supplied maps and nonmatching contacts require
their own source-validity admission.
Transient, nonlinear, radiation and natural/forced-convection feedback models
require their own bounds and are refused by this producer.
Cell and iteration allowances bound work, and cancellation is cooperative;
no intra-kernel wall-time guarantee is claimed.

A steady solve with a `temperature-max` requirement and at least one powered
surface also computes `hottest_point` in the conduction receipt
(`frankensim.cli.hottest-point-range.v1`): `lower` and `upper` enclose the
hottest temperature of the conduction problem as posed, from four averaging
points and at most 60 surface patches, so a rerun gives the same range. It is
proven on one solved mesh of `cells` cells: the published one or, where that is
too large, the finest smaller one of its ladder, whose shape, heat and film are
the same. Where the part's one material conducts differently at different
temperatures, `varying_conductivity` names the temperature and the conductivity
of the linear problem the proof was made on. The range fills the discretization term (`equilibrated-flux-point-bound`)
with the half-width that covers the range around the reported maximum, unless
the ladder or the adaptive study gives a narrower estimate. The receipt holds
the numbers of the range, not the dual fields behind them, so the range can be
recomputed by a rerun but not checked from the receipt. One air path cooling one surface
is admitted: the heat balance fixes the air's reference temperature whatever the
wall field is, and the shift from the solve's value is added (`air_shift`). So is
still air along one surface under the law of an upright plate: there the heat
balance fixes the surface's mean temperature and with it the film, and the
film's remaining error is added as a shift of the air. Still air along several
surfaces or under another law, radiation, joints, several surfaces cooled by one
air path, volume heat, a varying conductivity beside another material, a range
that ends more than five times as far above the air as the computed hottest
point, and studies whose first mesh already has over 16,384 cells or needs over
half the declared memory give
`status: "no-data"` with the reason; the solve itself is unaffected. The range excludes input tolerances,
the shape's distance from the drawing and the film model, and the verdict stays
Estimated.

The HTML/JSON report projects the producer's Verified nominal numerical
interval as a distinct QoI, while all unknown physical uncertainty stays
unknown. The standalone package retains the exact interval and source
receipt address as an Estimated statement: its existing structural checker
does not independently authenticate or reverify the continuum producer.
Builds without the feature (`--no-default-features`) refuse this output
request by name (`cli-solve-mean-bound-feature`).

Native steady mixed convection is available without a feature flag. Separate
`natural-convection` and `airflow-convection` targets exchange heat through the
same solid on auto, ladder and adaptive fidelities. Every natural
coefficient update encloses a complete existing multi-branch IQN-ILS air
exchange, including its final solid response and decomposition check. The
existing conductivity, matching-contact and ambient-radiation solvers remain
active within each response. This is separate natural reservoirs and forced
air on disjoint boundary patches, not an empirical combined coefficient for
one surface or a buoyancy modification of the flow network.

The outer loop allows at most 80 evaluations; each inner air exchange retains
its 100-iteration cap plus one final solid response. Acceptance requires every
natural h to change by at most 1e-10 relatively and every natural patch's
actual `h(T_wall) A (T_wall-T_ambient)` to match its applied Robin heat within
`max(1e-12 W, 1e-6 * max(|Q_actual|, |Q_applied|))`. Each air branch keeps
its own independent heat gate. Natural reservoir heat and radiation never
enter air enthalpy transport. Heated and cooled Churchill-Chu walls retain
their signed flux; equilibrium and card-domain refusals remain explicit.
Cancellation and the remaining invocation wall budget are checked between
bounded responses; failure publishes no partial conduction field.

The `natural_convection.coupling` receipt records outer/inner work, the admitted
coefficient tolerance, and final coefficient and natural heat discrepancies.
The returned derived boundary is the one actually applied to the published
field. Inner conductivity/radiation work retains its separate existing budgets.
The linear inverse-error certificate is unavailable and the whole-model
tolerance estimate remains. The result retains Estimated authority.

Driver 79 admits adaptive mixed-convection goals, including optional ambient
radiation, on at most 64 uniform Robin traces. Each enriched comparison
re-evaluates the original Churchill-Chu law at both the solved fine field and
prolonged coarse field, and marches both fields through every physical air
path. The existing core FGMRES transpose includes the signed natural
coefficient slope and the full streamwise air-reference Jacobian together;
radiation also differentiates its combined coefficient and weighted reservoir
reference. Natural and forced-air targets must remain distinct. The shared
primal exchange uses the adaptive air-reference gate and tightens the natural
coefficient tolerance below the goal residual tolerance. The independently
reconstructed primal and dual residuals must pass before a comparison can mark
cells or supply the observed discretization estimate.

Nonradiating mixed history rows name `natural-air-full-transpose`; radiating
rows retain `area-mean-radiation-full-transpose`. Both disclose
`air_reference_feedback` and `natural_coefficient_feedback`. The existing
nonlinear and maximum-owner remainders, refinement quality gates and
last-probed-field budget stopping remain active. `cli-solve-conduction-boundary-adaptive`
refuses inconsistent retained boundary laws or insufficient feedback storage.
This is an Estimated two-space comparison, not a continuum bound or a
linear inverse-error certificate. Natural reservoir and radiative heat never
enter the air enthalpy balance.

Driver 63 admits steady mixed nominal adjoints through the existing complete
material/radiation/air transpose. Signed natural wall and ambient coefficient
partials share that operator with stream-wise air-reference feedback; no
coefficient or air reference is frozen for differentiation. The unchanged
accepted field must pass the complete constitutive residual gate. Power,
material, fan-speed, air-inlet and radiation controls use the resulting dual;
the boundary-extended request also includes prescribed-temperature lifts.
These are local Estimated derivatives without inverse or gradient-error
certificates. Two physical re-solve regressions in
`tests/solve/mixed_convection/adjoint.rs` cover both natural heat signs,
smooth conductivity, radiation and the prescribed-temperature lift. `tests/solve/mixed_convection.rs`
supplies signed-reservoir, independent correlation/energy, radiation
composition, adaptive feedback, deterministic replay and unresolved-budget
regressions.

Native transient conduction is available without a feature flag through the
schema-v13 `conduction.transient` declaration. The runnable input and commands
are in `data/reference-project/cooling-transient.fsim` and `TRANSIENT.md`.
Both backward-Euler grids start from the declared initial state; their
combined step cap includes the coarse and nested fine solves. With
`solver.fidelity = "ladder"`, the same cap covers every spatial rung's complete
coarse/fine trajectory; the next refinement stops with `time-step-budget`
before allocating a mesh when the remaining allowance cannot fit both grids.
Each rung independently restarts the original physical initial state and lands
on the same workload switches. The ordinary field, thermal QoIs and requirement
margin describe the final completed mesh's fine final-time state.

The conduction receipt's `ladder.space_time` retains per-rung temporal
estimates and cumulative forward work. Only an observed spatial Richardson
order plus a measured final-mesh temporal difference supplies the additive
Estimated Discretization term. The spatial comparison holds the fine time grid
fixed; the temporal estimate assumes backward-Euler order one. Their sum is
an asymptotic estimate, not a continuum or continuous-time maximum bound.
Partial spatial ladders, unobserved spatial order, bitwise spatial agreement,
or missing temporal evidence leave the full term NO-DATA. A single trajectory
still has unknown spatial error. Transient adaptive refinement remains refused
until its own trajectory goal estimator exists; no steady DWR estimator,
algebraic/roundoff certificate, or input-propagation solve is attached. See the retained step/storage receipts for energy and work.
Bound temperature-dependent conductivity selects the shared endpoint
Newton/FGMRES solve with its full k′(T) tangent. Each accepted endpoint retains
nonlinear work and the joule residual/threshold; material-domain and iteration
failures publish no partial field. The default storage model uses declared
constant capacities. The native driven-face test checks an
independently derived transient balance and a frozen-conductivity twin.

An explicit `transient.enthalpy` selects the shared heterogeneous P1
total-enthalpy solver instead. Each conduction region supplies a bounded
equilibrium chart, fixed reference density, attributed card identity, source
text and initial specific enthalpy. Sensible and latent energy use the same
specific-enthalpy state; no separate latent account or apparent heat capacity
is added. A temperature plateau preserves the declared liquid mass fraction
through its enthalpy coordinate. Pure solid and pure liquid charts are also
admitted. Distinct regional charts require separate interface vertices and a
declared contact law; shared-vertex mixtures are explicitly refused.

Schema v15 permits `:initial-temperature from-regional-enthalpy` for this
storage model. Every body starts from its own declared specific enthalpy,
resolved through its own chart; separate bodies may start at different
temperatures. The historical kelvin quantity remains a uniform-temperature
assertion and must agree with every regional enthalpy. Constant-capacity
storage still requires that quantity. No initial temperature or latent state
is inferred from an ambient reservoir or contact neighbor.

Initial regional temperatures are checked against the sourced base
conductivity before time integration. The enthalpy receipt names
`initial_state`, records the actual initial temperature on every material
row, and uses `initial_temperature_k: null` at the top level for regional
mode. Both grids restart from the same physical enthalpy vector. Matching
contact transfers heat between the bodies without adding an external energy
source. Driver version 62 distinguishes this initialization and receipt
semantics from older retained solves.

Every coarse and fine grid starts from the original regional enthalpies.
Each accepted endpoint uses actual endpoint conductivity and the original
physical old enthalpy throughout Newton, FGMRES and line-search trials. The
shared nonlinear residual and independent joule-energy gate must both pass
before history advances. Prescribed temperature, Neumann/Robin laws, matching contact and
event-aligned regional power schedules remain active. The declared Newton,
backtracking and existing linear allowances bound each response; checked
products and memory estimates include both trajectories and retained evidence.
Cancellation or any failed domain, work or energy gate publishes no partial
conduction field.

`fs-cli-transient-enthalpy-v1` retains the actual material and chart identities,
sources, reference densities, accepted step energy, true nonlinear/Krylov
residuals and work, mass-weighted phase fractions, and final nodal enthalpy,
liquid mass fraction and reference mass. The normal field and report use the
fine-grid final temperature. Coarse/fine enthalpy and phase differences remain
visible even when both temperatures agree on a plateau; equal temperatures
do not become a zero-error temporal claim. This is Estimated fixed-domain
transport, with source attribution rather than authentication of supplied
phase data. Prescribed temperatures require a unique enthalpy on every incident
phase chart; latent-plateau ambiguity and out-of-domain baths refuse. The
original initial enthalpy remains physical history. Fixed endpoint constraints
therefore charge their complete startup storage to the bath once, including
when the whole body is prescribed. Step rows retain both the applied
`dirichlet_in_w` and fresh `physical_dirichlet_in_w`; radiation, natural and
airflow audits use the latter with physical reservoir fluxes and actual air
heat gain. The final solver report counts only free degrees of freedom.
Solve driver 80 binds these bath and constrained-row semantics into both solve
and native uncertainty identities; earlier retained evidence cannot resume
under the changed physical and derivative model.
Native trajectory adjoints are admitted under the scope below. Expansion,
motion and phase kinetics are not inferred.
`data/reference-project/cooling-enthalpy.fsim` and `TRANSIENT.md` give a complete
synthetic melting example through validate/import/solve/report. Driver version
57 separates these semantics from older retained solves.


Native total enthalpy also supports the existing quasi-steady airflow
convection path, with optional sourced ambient radiation. The branch-major
IQN-ILS owner retains the fixed flow, inlet and transport properties. Every
solid, radiation and air trial receives the same accepted old specific
enthalpy; only an accepted time step advances storage.

The last counted solid response retains its applied Robin references. A
separate shared endpoint evaluation uses the air march's updated references
and actual nonlinear radiation. Acceptance requires the complete nodal
residual, physical energy residual and a separate actual-air energy balance.
Air enthalpy gain, off-path convection and radiation each enter storage once.
The standard branch decomposition describes the applied convection; separate
physical reference and flux rows describe the endpoint audit. No additional
solid solve is hidden after acceptance.

The residual target is frozen from the initial enthalpy under explicit
branch-inlet seed references, labeled
`initial-enthalpy-with-branch-inlet-seed-boundary`. This seed is a boundary
guess, not a claim that the old air state is converged. Each air callback
audits that old state at its applied references and tightens both positive
Newton tolerances. Air-reference convergence reserves an independent share
of the nodal residual and joule tolerances. These gates do not replace the
existing independent branch heat checks.

Per-step and aggregate `transient.conjugate` evidence records air iterations,
all solid responses, Newton/Krylov work, radiation trials, direct endpoint
audits, physical energy and actual-air energy. The 100-air-iteration policy
multiplies the radiation and Newton caps in admission; direct audits are
bounded by 102 per step without natural convection. Memory admission includes
air staging, retained per-segment receipts and final inner Newton histories
per accepted endpoint; discarded coupling trials reuse bounded workspace.
Enclosure radiation still refuses. Driver 70 adds enthalpy trajectory
adjoints with the complete natural and air boundary feedback described below.
Driver version 65 separates this physical coupling from older retained solves. `examples/heatsink-fan/heatsink-fan-enthalpy.fsim` is the
native fan-cooled synthetic phase-storage example.

Driver 66 closes separate natural reservoirs inside each native enthalpy/air
callback, including ambient radiation, regional initial states and phase-aware
conductivity. All trials use the same old specific enthalpy. The final audit
uses both actual natural coefficients and updated air references at the last
counted field; the original residual and energy gates remain in force.
Natural-reservoir and radiation heat remain outside branch air transport.
Applied boundary rows stay attached to the returned field and are distinct
from the independently evaluated physical boundary.

Natural work and endpoint audits include all air trials under checked products
of the 100 air, 80 natural and declared radiation/Newton/Krylov limits. Per-step
natural/radiation rows describe the final air trial; trajectory counters include
all trials. The mixed audit limit is 16102 per step, including the seed, every
old-state audit, all natural audits and the final physical audit. The synthetic
`data/reference-project/cooling-enthalpy-airflow.fsim` demonstrates a warm
natural reservoir, a cold radiation reservoir and fan-driven solidification.
The mixed G1/G3 regressions in `tests/solve/transient_enthalpy_conjugate.rs`
check signed heat, integrated latent storage and phase fraction against
independent balances and exercise that input through the native pipeline.
Air storage, fan dynamics and moving phases are not inferred. Native enthalpy
trajectory adjoints are admitted under the scope below.

Driver version 67 admits the existing `temperature-final-adjoint` and
`temperature-sampled-peak-adjoint` report outputs also support native
enthalpy trajectories with prescribed exterior laws and fixed matching
contact. They use the temperature-maximum requirement region and the
completed fine grid; the peak selector includes the initial state and
retains its earliest maximizing branch. Tied maxima are marked explicitly.

Only requested adjoints retain full accepted fine endpoints. Storage
admission includes those checkpoints, source bases, reverse staging and
derivative rows. The heterogeneous shared `linearize_accepted` owner
recomputes physical residual, energy, chart and material smoothness before
each reverse step. Revalidated h, temperature and phase must match their
retained fields. No nonlinear endpoint is re-solved or replaced, and no
primal field or energy total comes from the reverse calculation.

The `fs-cli-native-enthalpy-adjoint-v1` object appears under
`transient.adjoint`. Its controls are initial nodal and regional specific
enthalpy, absolute regional delivered watts per fine interval, interval
source multipliers, and regional reference density plus its uniform
multiplier. The shared source projector is the same one used for forward
power, including zero-baseline regions. Density differentiation changes
fixed reference storage mass while holding the phase chart, conductivity,
contact and geometry fixed; it models no density-driven expansion.
Initial enthalpy gradients are not labeled initial-temperature gradients.

`transient.adjoint.prescribed_temperature` reports independent uniform bath
temperature controls held through the selected trajectory. Each declared
boundary retains its target, nominal kelvin value and
`dtemperature_dprescribed_temperature_k_per_k`. The shared transpose retains
the fixed-node objective and free-node coupling; source, history, density,
conductivity, contact and convection contractions exclude fixed residual
rows while retaining source basis columns that load neighboring free nodes.
Each bath trace vertex contributes once. Declarations sharing prescribed
vertices report an explicit unsupported reason without a numeric derivative.
An initial sampled peak has zero future bath influence. Chart endpoints and
slope-changing branches continue to refuse classical derivatives.
The native prescribed-bath tests compare fully fixed storage and radiation
reactions, a one-free-node P1 recurrence and freshly perturbed trajectories.

The reverse carry remains in h coordinates through latent plateaus;
temperature seeds are pulled back only at the selected objective state.
A selected initial peak uses a checked local chart slope and has zero
future source or density influence. The shared transpose checks its true
residual within the admitted per-solve linear work cap. Reports retain
revalidated endpoint counts, total dual iterations, worst residual and
bounded reverse work. Chart/material derivative corners refuse rather than
inventing a classical gradient. Those history/source/density coordinates hold
prescribed boundary parameters, constitutive laws, phase multipliers, contact,
geometry and the time grid fixed. Additional material and contact coordinates
are supplied by driver 74 under the scope below.
Driver 70 includes full natural-convection and airflow feedback in this
native adjoint path. Driver 68 includes complete ambient-radiation
state feedback. Driver 69 also returns per-surface emissivity and reservoir
temperature controls, with query temperature and source support held fixed. This is a local Estimated
derivative, without a gradient-error, continuous-peak or validation claim.
`data/reference-project/cooling-enthalpy-adjoint.fsim` supplies a synthetic
latent-to-sensible heating example with independent analytic expectations.

For ambient radiation, the heterogeneous shared
`linearize_accepted_storage_with_ambient_radiation` owner revalidates the
original nonlinear residual and energy before retaining the complete
area-mean radiation tangent. The original convection boundary is supplied
once; no converged radiation coefficient is frozen or reapplied. History,
source and regional reference-density controls use the same physical
transpose. Admission additionally bounds `2 * vertices * patches` feedback
entries, at most 64 patches, and one active radiation workspace. The optional
`transient.adjoint.radiation` row records this method, feedback cap and
additional workspace. Capacity-storage radiation adjoints are admitted by driver 75 below.
`tests/solve/transient_enthalpy_radiation_adjoint.rs` covers hot and cold
reservoirs against independent scalar roots and fresh perturbed native
solves, a frozen-secant negative control, latent-to-sensible history and an
initial sampled peak. `cooling-enthalpy-radiation-adjoint.fsim` supplies the
native radiative sensitivity example.

Driver 75 admits ambient-radiation history adjoints for native heat-capacity
storage. Each forward radiation endpoint retains its original physical
residual target alongside the accepted temperature. The reverse pass audits
the actual gray-radiation residual and energy, then binds the same unchanged
field to `C/dt + J(T)` without another primal solve. Complete mean-dependent
coefficient and weighted-reference factors enter the true transpose; the
consistent Robin face trace is preserved. All initial-temperature, regional
absolute-power, common-capacity, original-convection, emissivity and reservoir
controls use the same complete multiplier in watt residual coordinates.
`revalidated_solid_endpoints` counts consumed physical audits; reconstructed
endpoints and reconstruction Krylov iterations are zero. Surface source and
parameter identities use the same `radiation.surfaces` fields described below.
Admission additionally bounds four nodal factors per Robin port, one active
endpoint workspace, aggregate control rows and a scalar target per fine step.
The existing `tests/solve/transient_radiation.rs` checks all seven controls
against independent scalar implicit derivatives and fresh native perturbations
for both radiation heat signs, exact forward-field preservation and zero
future influence at an initial sampled peak. The synthetic
`cooling-radiative-adjoint.fsim` example requests the new native report.

Driver 76 extends native heat-capacity adjoints to the in-domain Churchill-Chu
vertical-plate natural law, alone or with ambient radiation. The actual
coefficient is rebound at the saved Robin wall mean, including signed
wall/ambient and film-density dependence. Combined radiation receives both
coefficient slopes and both weighted-reference terms. Reverse admission uses
the outer natural endpoint's original physical target, never a nested frozen
radiation target, and the same physical energy tolerance. The complete
watt-coordinate multiplier feeds every history, power, capacity and cooling
control without another timestep factor or primal solve.
`transient.adjoint.convection.natural_reservoirs` reports independent target
and ambient identities with `dtemperature_dambient_temperature_k_per_k`;
the parameter changes both the explicit reference and natural coefficient.
Natural ports are omitted from ordinary fixed-Robin control rows. Correlation
data, pressure and geometry remain fixed, and unavailable derivatives at
equilibrium or domain endpoints retain explicit refusal. An initial sampled
peak keeps zero future controls. Storage admission charges one bounded active
natural-law workspace before either grid executes. Existing native natural
tests compare hot/cold histories, with and without radiation, to independent
implicit recurrences and fresh physical-control perturbations. Their unequal
natural/radiative reservoirs exercise both weighted-reference contributions.
`cooling-natural-radiative-adjoint.fsim` supplies a synthetic native example.

Native heat-capacity adjoints also admit quasi-steady airflow, including
multiple segments per branch and composition with distinct natural traces and
shared ambient-radiation traces. The accepted endpoint binds the complete
`C/dt + J(T)` transpose with every upstream air-reference derivative and the
weighted-reference derivative on a radiating air port. The same watt-coordinate
multiplier drives history, regional power, capacity, natural/radiative
parameters, branch inlet temperatures and independent absolute fan-bank speeds;
no extra timestep factor or primal solve enters these contractions.

Air controls use the existing `convection.air_inlets` and `fan_banks` identities
and derivative fields described below. Inlet edits hold the hydraulic density
envelope, pressure and transport properties fixed. Available fan coordinates
include hydraulic flow, heat-capacity rate, smooth in-domain Reynolds/card
dependence and downstream air response. An unavailable bank retains its
identity and explicit unsupported reason throughout the selected prefix;
neither partial derivatives nor substitute zeros are reported. Derived air
ports are omitted from fixed-Robin control rows. Initial sampled peaks have
zero future controls and require no transpose.

Every consumed air endpoint rechecks its actual marched references, complete
physical residual and separate actual-air energy balance against the original
accepted target and joule tolerance. The outer natural target remains
authoritative when it encloses air/radiation. Revalidation preserves the
counted field and applied-operator evidence without replacing either.
Admission bounds 64 Robin ports and 64 fan banks, four nodal feedback factors
per port, the bounded reference/control workspace and the fine target tape
before either integration grid runs. No dense nodal Jacobian is allocated.
Existing `tests/solve/transient_conjugate.rs` adds independent uniform
backward-Euler/exponential-air and Gnielinski/absolute-speed derivatives, fresh
native physical-control probes, unchanged-field and initial-peak checks, and
a nonuniform two-segment air/natural/radiation control direction. Radiation on
the downstream air wall exercises the weighted off-diagonal reference terms.

Driver 69 retains the radiative parameter owner alongside its bound reference
storage. The shared combined pullback solves one complete physical transpose
and contracts h, source, density, emissivity and reservoir controls with that
same multiplier. The native report sums the two surface controls over the
selected prefix; future steps and an initial sampled peak contribute zero.
`transient.adjoint.radiation.surfaces` preserves declaration order and gives
each surface's name, target, nominal emissivity and reservoir temperature,
card and property-usage receipt identities, fixed query temperature,
`dtemperature_demissivity_k` and
`dtemperature_dreservoir_temperature_k_per_k`. Surfaces sharing a card retain
independent coefficients. These controls perturb the absolute model inputs
throughout the trajectory; they do not differentiate the immutable source
record or propagate its uncertainty. Emissivity remains in (0,1], so a nominal
value of one reports only nonpositive feasible increments. Reservoirs require
positive kelvin and may lie outside the wall-property support interval.
The time grid remains fixed; no horizon or time-step control is reported.
Memory admission adds two aggregate arrays, their headers and bounded surface
rows, independent of fine-step count. The existing radiative trajectory tests
compare both controls to independent analytic derivatives and fresh native
solves with new immutable emissivity packs, including latent-to-sensible
history and an initial sampled peak.

Driver 70 completes the native total-enthalpy reverse path for in-domain
Churchill–Chu natural convection and independently supplied quasi-steady air
branches, including their composition with ambient radiation and phase-aware
conductivity. Each consumed checkpoint retains the original forward physical
residual target. The reverse reconstructs actual card coefficients and air
references at the unchanged accepted temperatures, checks the full physical
residual against that retained target, and independently checks both physical
energy and actual-air enthalpy gain with natural/radiative heat kept separate.
No nonlinear solve, history update or convergence-target relaxation occurs.

The shared typed Robin attachment adds the signed natural wall derivative,
including film-density dependence, and the complete branch-major upstream air
reference matrix to the already complete enthalpy/radiation tangent. The same
multiplier contracts initial h, regional watts, reference density and existing
radiative parameters. Capacity-storage natural and airflow adjoints are
admitted under the complete endpoint transpose described above; other natural
cards require their own differentiated constitutive law.
Driver 72 adds physical reservoir, branch-inlet and independent fan-speed
controls under the scope below. Geometry and transport properties are fixed.
`transient.adjoint.convection` names the method, port counts, original-target
rechecks and bounded workspace. Additional low-rank factors are capped by
`4 * vertices * convection_ports`, plus existing radiative factors; at most
64 physical convection ports are admitted. Tests in
`tests/solve/transient_enthalpy_convection_adjoint.rs` compare heated/cooled
natural histories with independent scalar derivatives, forced-air controls
with fresh native finite differences, and mixed natural/two-segment-air/
radiation histories with a coupled finite difference.

Driver 72 accumulates constant-through-trajectory convection parameters with
that same completed joule-residual multiplier, scaled by each endpoint's
duration exactly once. `transient.adjoint.convection.natural_reservoirs`
retains each target, nominal ambient kelvin and
`dtemperature_dambient_temperature_k_per_k`; it includes the explicit
reference and full signed ambient/film-density coefficient partial.
`air_inlets` retains each independently supplied branch, nominal inlet kelvin
and `dtemperature_dinlet_temperature_k_per_k`. This inlet control holds the
hydraulic density envelope, pressure and transport properties fixed and changes
all inlet declarations on that branch consistently.

`fan_banks` retains declaration order, bank identity and nominal speed ratio.
Each available row reports `dtemperature_dspeed_ratio_k` for one absolute bank
speed, including its retained hydraulic flow response, capacity rate,
in-domain Reynolds coefficient derivative and downstream air response.
Series/parallel bank coordinates are independent; other bank speeds, passive
loss geometry and fan-curve data remain fixed. Unsupported coordinates retain
`status: "unsupported"` and their reason, with no partial or substitute zero.
If any consumed endpoint lacks a bank differential, its trajectory row stays
unsupported. An initial selected peak has zero boundary influence.

`control_steps` covers exactly the selected reverse prefix. At most 64 fan
banks are admitted; aggregate arrays and bounded curve scratch are included in
`control_workspace_bytes` before integration, independently of history length.
The coupled enthalpy regressions also compare ambient-only and inlet-only
perturbations, an absolute fan-speed perturbation at a nonunit nominal ratio,
latent-history inlet propagation and a joint mixed natural/inlet/fan/radiation
direction. These tests preserve the physical density envelope during inlet
edits and check explicit unsupported fan-domain endpoint reasons.

Driver 74 also returns `transient.adjoint.material_controls` from the same
complete endpoint multipliers. `conductivity_regions` scales each declared
volume region's whole effective conductivity tensor/curve at one, including
its retained phase multiplier, and reports
`dtemperature_dconductivity_multiplier_k`. The shared enthalpy owner retains
the four local conductive-load entries at the accepted temperature and mean
nodal liquid mass fraction; the existing full state tangent already owns
temperature/phase feedback. Labels aggregate element partials without volume
normalization or merging regions that share a card.

`contact_interfaces` reports `dtemperature_dresistance_multiplier_k` for
one scale on all retained face resistances of each named matching interface.
It preserves resistance maps, independent trace temperatures, consistent P1
mass integration, original card identity and face-pair count. Contact geometry,
pairing and constitutive selection remain fixed. Both coordinate families
hold their positive scales through the selected prefix, with reference value
one (logarithmic reference zero) and kelvin derivative units. Initial selected
peaks have zero material/contact influence. These are model sensitivities,
not absolute property derivatives, card mutations or material uncertainty.
One bounded active element/contact workspace and aggregate report are charged
before integration; no per-step parameter tape or extra transpose is added.

Schema v14 optionally declares a conductivity multiplier for each regional
enthalpy material. `linear-liquid-mass-fraction` interpolates between positive
solid and liquid multipliers at the tetrahedron's mean nodal liquid mass
fraction, then scales its existing sourced tensor at mean nodal temperature.
The common enthalpy owner supplies the full phase derivative in the Newton
tangent, including latent-plateau feedback. Regions without a declaration keep
their base conductivity. The law is explicitly phenomenological: its source
text and values carry Declared authority, without inferring a volume-fraction
mixture or authenticating the supplied property data. Base conductivity support
and original material-query receipts remain in force.
Each material row in the transient receipt retains its optional law, endpoint
multipliers, coordinate and source. Schema v13 migration preserves existing
storage and base conductivity, adding no phase effect. The synthetic
`cooling-enthalpy-phase-conductivity.fsim` example combines the law with
latent storage, convection, radiation and a startup pulse. Driver version 61
separates this transport model from older retained solves.

The enthalpy model also composes with declared ambient gray radiation on its
prescribed Robin patches. The shared radiative enthalpy owner holds physical
old enthalpy fixed through every trial, then reassembles the actual endpoint
residual and checks storage against nonlinear radiative heat. The original
energy tolerance and complete initial-residual target remain the acceptance
gates. Each time row and trajectory energy use source minus Neumann heat,
original convection and signed nonlinear radiation; a hotter reservoir may
supply heat. The ordinary final Robin operator and radiation receipt retain
the accepted applied boundary and its separate convection/radiation split.

Per-step radiation receipts retain physical residual/threshold/energy, applied
and nonlinear heat, source patches and all trial work. The shared owner exposes
Newton histories only for the final inner solve of each accepted time step;
these genuine rows keep that explicit scope. Separate `transient.radiation`
counters include every trial's Newton and Krylov work, and the admitted
step/radiation/Newton/Krylov/backtracking products bound the full trajectory.
Driver version 58 separates this composition from older retained solves.
`data/reference-project/cooling-enthalpy-radiation.fsim` is the synthetic
latent-storage pulse example. The model remains radiation from patch-mean
temperature to fixed reservoirs, without enclosure exchange or pointwise
integration of T(x)^4.

Declared natural convection also composes with spatial enthalpy and optional
ambient radiation. The existing sourced correlation evaluates every candidate
wall state; its original equilibrium and Rayleigh-domain refusals remain.
Every natural, radiation and Newton trial retains the same physical old
specific enthalpy. The new shared endpoint evaluator checks the complete
candidate under updated physical convection and actual nonlinear radiation,
without imposing an adjoint smoothness condition at a phase-chart corner.
Publication requires coefficient convergence, a fixed nodal residual target,
and the original absolute joule-energy gate. The target is fixed from the first
physically evaluated candidate, so a powered ambient start does not require
an undefined equilibrium coefficient. Later inner tolerances tighten.

Both grids count all natural iterations and nested radiation/Newton/Krylov
work; direct endpoint evaluations have a separate bounded allowance. Per-step
and integrated energy use actual physical convection and signed radiation.
The retained final field remains the last counted solid response; its applied
operator is kept distinct from the independently checked physical law. The
normal `natural_convection` receipt retains the actual final card evaluation.
`tests/solve/transient_enthalpy_natural.rs` supplies independent sensible and
latent energy references, both heat directions and refusal-without-field cases.
`data/reference-project/cooling-enthalpy-natural.fsim` demonstrates passive
losses during a synthetic melting run. Driver version 60 separates these
semantics from older retained solves.

The same native declaration also admits ambient gray radiation on its
prescribed Robin patches, using the existing sourced emissivity cards and
`conduction.radiation` controls. Every coupling trial holds the accepted
physical old temperature fixed. Acceptance checks the actual endpoint
area-mean radiation law, full discrete implicit residual and physical
storage-minus-input energy balance; the fixed-node reaction includes its
storage jump. Temperature-dependent conductivity remains evaluated at the
endpoint with its full tangent. Material-domain escape, exhausted coupling
work or cancellation publishes no partial trajectory. Wall-time checks are
cooperative between numerical operations; no intra-kernel wall-time guarantee
is claimed.

Each step's `radiation` object distinguishes frozen-secant applied radiation
from actual nonlinear radiation, and reports the physical residual norm,
threshold, energy residual and prescribed-temperature reaction. Existing step
and common energy fields retain their applied-operator balance. The top-level
conduction `radiation` object retains the complete final fine endpoint and
card/source evidence; `transient.radiation` aggregates both grids' work and
maximum physical energy residual. Linear work caps each solid response
(including all Newton corrections); the radiation cap bounds repeated
responses per outer airflow or natural-convection evaluation (or endpoint
without either). The checked product of outer convection, radiation and
linear caps is the disclosed full endpoint Krylov allowance. Per-step
nonlinear details describe the final inner solve, while radiation and
trajectory counters include all trials. Driver semantics version 55 includes
native natural-convection transients and keeps this behavior separate from
older retained solves.

`data/reference-project/cooling-radiative-pulse.fsim` combines a declared
startup pulse with ambient radiation using the native validate/import/solve
workflow. The model remains area-mean patch radiation to a fixed reservoir;
enclosure exchange, latent storage, coupled air storage, transient adjoints
and continuous-time peak guarantees are not inferred.

Native `airflow-convection` declarations also compose with this solid
trajectory. Existing flow-network operating points, wetted-area lowering,
convection cards and branch-major IQN-ILS exchange are reused. Every air trial
holds the accepted old solid field fixed, including all inner radiation and
conductivity corrections. The endpoint is the last counted solid response
at its retained applied references; the updated air reference does not
trigger another solve. Each branch's own heat gate remains independent.
The raw reference tolerance is additionally bounded by one percent of the
declared energy tolerance divided by `dt * sum(hA)`. An independent endpoint
joule gate replaces on-path Robin heat with actual air enthalpy gain and
retains off-path convection, nonlinear radiation, physical prescribed
reaction and storage. Radiation is excluded from the air budget. The physical
free-residual target is fixed from the initial predictor evaluated at actual
marched air references, including the new prescribed-temperature endpoint lift.
Inner solid tolerances and reference convergence reserve room under that fixed
target. Acceptance audits the counted candidate under its actual air/radiation
law without another primal solve; convergence of the applied-reference exchange
alone cannot admit the endpoint.

Per-step `conjugate` evidence retains the applied references, exchange receipt,
physical residual and its original target, actual-air coupled energy residual
and every nested numerical work count. Each air solve adds exactly two direct
endpoint audits; intermediate reference-load changes use a conservative norm
bound. Nested natural iterations accumulate the air audit count separately
from natural-owned endpoint evaluations.
`transient.conjugate` retains trajectory totals and the full product of the
airflow, radiation and solid-response work caps; `conduction.conjugate`
retains the final fine endpoint. Airflow is quasi-steady at the fixed retained
operating point, with no air storage or fan dynamics. The complete fan-cooled
pulse input is `examples/heatsink-fan/heatsink-fan-pulse.fsim`; its sourced
capacity and fan curve are explicitly synthetic.

Native `natural-convection` also composes with heat storage, endpoint k(T),
matching contact, scheduled power and ambient radiation. It reuses the
existing Churchill–Chu card and signed area-mean wall law. The initial
coefficient guess permits powered startup from ambient; each solved
candidate must satisfy the actual law and its Rayleigh domain. Exact
equilibrium and out-of-domain Rayleigh numbers retain the owner's named
refusals. Driver 64 also admits distinct natural and airflow-convection
boundaries in the same transient, with each natural update enclosing a
complete quasi-steady air exchange.

Every natural trial holds the accepted old field fixed. Acceptance requires
relative h convergence at 1e-10, the full physical free residual and the
original physical joule energy gate. The free-residual target is frozen
after the first physical candidate; later inner solves reserve room for the
outer law discrepancy. The natural loop has at most 80 evaluations. The
checked work admission includes all nested radiation/Newton/Krylov responses
and at most 160 direct endpoint audits. A successful endpoint performs
2*iterations-1 direct audits and retains its last counted solid response;
no post-convergence re-solve is hidden.

Per-step `natural` evidence separates applied and actual coefficients,
convective fluxes, physical residual/threshold, prescribed storage reaction,
radiation, energy and work. The common final energy retains the applied
operator; `conduction.natural` retains the final physical card receipt.
`transient.natural` retains both grids' work, maximum accepted physical
energy residual and fine integrated heat balance.
`data/reference-project/cooling-passive-pulse.fsim` is the complete synthetic
passive pulse input. Its final-time temperature scope remains explicit.

For mixed transient cooling, the outer endpoint evaluator reassembles the
full nodal residual under both the actual natural coefficients and the actual
air-law reference temperatures. It also gates storage against actual branch
air enthalpy, off-path reservoir heat, radiation and the prescribed-node storage
reaction. Each natural trial retains the same accepted old temperature;
coefficient or scalar heat convergence alone cannot admit a field. After the
first candidate, inner air and solid tolerances reserve room under the fixed
physical residual target. The checked work products include all nested natural,
air, radiation and nonlinear responses. The final air row describes its last
natural trial, while trajectory counters include every trial without counting
solid work twice. No air storage or fan dynamics is inferred. The explicit
transient-adjoint report uses the accepted physical target and complete mixed
boundary transpose described above.
Three G1/G3 native regressions in `tests/solve/transient_mixed.rs` compare a
nonuniform P1 endpoint with an independent implicit scalar reference, covering
both natural heat directions, serial air heating, prescribed startup storage,
k(T), radiation, deterministic replay and refusals without partial fields.

Optional `power-schedules` supply absolute delivered watts for named volume
regions, replacing their static `power` rows without applying duty factors
again. Every schedule covers the full horizon with explicit switch times.
The coarse grid lands on the union of all switches; the fine grid bisects
each coarse interval. Both count against the same total step allowance.
Short pulses are therefore integrated even when both former uniform grids
would miss them. The workload receipt retains declarations and integrated
scheduled input, while each numerical step records its actual source watts.
Unscheduled regional and surface heat inputs stay static. Final-time QoIs
and the separate temporal estimate keep their existing scope; no peak between
time nodes or probabilistic workload model is inferred.

Runtime dependencies remain Franken-only.

## Conformance tests

`tests/cli.rs` covers the grammar and all v0 verbs, the FrankenScript
executor (the tracked Journey A program reproduces the `.fsim` verbs' run id,
physical artifacts and package root exactly, and checks report equality after
verifying the ledger-local import lineage difference; unit-error, unbound-verb,
seed, hash-pin and capability falsifiers refuse without opening the ledger; the
JSON twin admits to the same identity; a `study.run` program on the reduced
marquee fixture matches the `study` verb's receipt modulo wall time), stable exit classes,
strict validation success, structural findings with fixes, noncanonical input
refusal, JSON escaping/line discipline, import-policy conflict/numeric
refusals, routing of both admitted import policy shapes into bounded project
I/O, the exact producer-Bead refusal for report/package, and the solve
grammar's ledger-operand requirement.

The shared-dispatch regressions in `tests/cli.rs` cover coupled-command help,
native producer refusals, global JSON flags and missing-worker admission.
`tests/cooling_network.rs` compares actual embedded and binary thermal solves,
including Unix paths that cannot be represented as UTF-8.
`tests/cooling_network_uq.rs` executes actual embedded UQ with an explicitly
selected worker, resumes a binary-produced prefix, and compares completed
results and checkpoint bytes. A changed worker identity refuses before a new
checkpoint is reserved. These are G0/G3/G5 integration checks, not physical
validation or a cross-ISA result claim.

`tests/import.rs` supplies a closed reference tetrahedron and covers G0 retained
lineage, repair of deterministic duplicate/degenerate STL facets, strict
faceted-STEP decoding through topology/SDF handoff, separate nested receipts,
and exact repaired-mesh retention. G3 covers changed source identity, open-mesh
promotion refusal, mis-scaled unit refusal, dangling assignment refusal, and a
clean/dirty re-tessellation pair with identical selector statistics. It also
drills the fail-closed named-group behavior when repair removes faces. G4
covers pre-cancellation with zero publication. G5 covers content-identity
equivalence across independent ledgers and proves that changing exact STEP
sampling bits moves the frozen operation IR and retained summary. Every
recorded case runs the ledger linter.

`tests/solve.rs` covers G0 run-identity determinism and input sensitivity,
the pinned stage order and gap owners, prefix execution with a ledgered
`cli-solve-stage-gap` refusal, and the honest budget-exceeded partial with
warning fractions and refused re-resume. G3 covers missing/mismatched import
evidence, an exact-schema import-summary decoy, a caller-sealed but
non-authoritative state, a canonical higher checkpoint with one substituted
predecessor, `{}` replacements for otherwise exact import limits/policy
objects, isolated per-source and aggregate byte-cap forgeries, a genuine import
outside the project-memory solve envelope, a tiny PLY header with an unknown
zero-property element and a huge declared count, unrelated successful import
and same-run operations wider than the complete edge scan, competing valid
longest checkpoints, unknown run ids, and a corrupted retained project pin
(refused by the ledger's own read-integrity gate before the driver's identity
check — both fail closed). Identity refusals occur before progress or ledger
publication. G4 covers pre-cancellation with zero
publication, every fresh solve-owned evidence phase, a storage-row-spanning
raw artifact, an exact-4-MiB inline promotion receipt stopped after its first
shared 64-KiB controlled tile, extreme finite PLY writer spellings, incremental
UTF-8 and JSON-parser phases, named-group face-range checks, chunked retained
project comparison, resume checkpoint/project/receipt re-attestation, and the
final pre-publication boundary with exact zero publication beyond any already
durable prefix. It also proves a cancelled resume retry reproduces the same stage-receipt
identities as an uninterrupted run. G5 covers identical stage-receipt
identities as an uninterrupted run. G0 additionally lowers the committed
two-region imported fixture through its declared finite-resistance contact,
checks nonzero interface heat transfer and energy closure, and replays the same
receipts on resume. G5 covers identical stage-receipt identities across
independent fresh ledgers. The typed G4 matrices enumerate
61 fresh and 79 resume checkpoints, including entry/intermediate/completion
points around visible-ID pages, controlled candidate fields and text
conversion, operation sidecars, artifact descriptors, edge seals/pages/set
comparisons, the invocation-cached canonical project JSON and Five Explicits,
project validation/identity, entity resolution, source-indexed and stage
assignment derivation, canonical receipt construction, retained-project
parsing, state decoding, both available reconstructed stage receipts, and
order-preserving duplicate work.
Focused unit regressions cover immediate JSON phase entry, final-current
syntax priority, empty/missing evidence dispatch entry, mismatch and invalid
UTF-8 result priority, malformed PLY completion polling, named-face range
priority, exact-4-KiB/cap-plus-one labels, and the exact-1-GiB cumulative-work
boundary whose refused plus-one charge does not advance the meter. A focused
accounting regression proves accepted UTF-8 copies and direct byte comparisons
charge each processed tile once while invalid UTF-8 is not charged as accepted
copy work. Integration regressions cover multi-page unrelated history, the
8,192/8,193 visible-ID boundary, and cancellation/retry through exact-1-MiB
operation fields. A G3
import-IR regression keeps
an intentionally unsorted named-face list unchanged while refusing repeated
faces, repeated group names, and an over-ceiling label with zero stage
publication.

## No-claim boundaries

- FrankenScript binds the cooling pipeline, canonical study driver,
  `assembly.run`, and file-backed `ascent.optimize` (`EXECUTABLE_VERBS`).
  General optimization graphs and `flux.*` remain catalog-only. Its snapshots,
  aggregate reservation/metering, and committed-boundary continuation have
  the limits documented above; no OS resource isolation or mid-stage recovery
  is claimed.
- `validate` proves only canonical structural and dimensional admissibility.
  It does not prove referenced artifacts or material cards exist, a requested
  capability is installed, the project is solvable, or any physical model is
  valid.
- Geometry import binds exact raw bytes, lower-layer receipts, one promoted
  finite tessellation, assignment reports, and their lineage. The legacy FNV
  hook and caller path/label do not authenticate custody, physical/CAD
  sameness, continuum coverage, units, or topology beyond the retained
  lower-layer claims. The summary's `assignment_table` is strictly encoded and
  bounded as part of the retained bytes but is diagnostic rendering, not
  resume authority; typed assignment-report artifacts carry the retained
  assignment evidence.
- Faceted STEP support is limited to fs-io's pinned triangular root-reachable
  resource subset and estimated SDF handoff. It is not full EXPRESS/AP
  interpretation, representation/unit-context discovery, NURBS/surface
  tessellation, component nesting, self-intersection certification, or
  physical/CAD sameness. Named face groups are caller-supplied labels on the
  promoted soup, not independently certified CAD product-structure identity.
- `report`, `package`, and `compare` execute against completed runs and prove
  them by sealed evidence (see the verb section); none of them replays
  physics, and `compare` writes nothing.
- All seven stages execute; a project without an explicit conduction setup or
  without a `temperature-max` requirement refuses at the stage that needs it
  (`cli-solve-conduction-undeclared`, `cli-solve-qoi-undeclared`). The
  conduction path proves only the declared finite-mesh, static
  Dirichlet/Neumann/Robin solve, exact matching-P1 finite contact, and the
  reported algebraic residual and energy balance. It does not authenticate
  source geometry or material claims, establish mesh convergence beyond what a
  declared uniform h-ladder measured on the QoI's nodal maximum (no
  energy-norm or DWR bound), or lower nonmatching or temperature-dependent
  contact. Constant-contact admission checks source curve knots throughout
  the admitted temperature range; equal endpoints cannot hide interior
  resistance variation. Flat supported curves remain usable.
  Unsupported interface models refuse. An `(airflow-convection ...)` law
  couples one flow-network branch to the solid. The named `fs-convection`
  card uses dry-air properties frozen at 300 K. Flat plates use channel
  length. Other catalog correlations use hydraulic diameter.
  A schema-v19 `(tube-bank ...)` instead uses tube outside diameter and
  the limiting gap speed. The bank derives that speed once from the
  branch flow divided by the unobstructed upstream `:flow-area`. The
  conduction receipt records layout, rows, pitches, both speeds, the card
  and its unquantified model discrepancy. The bank adds no pressure loss
  to the network. The reference temperature follows the exponential air
  temperature law over the target's retained exterior area. The solid/air
  fixed point must pass a kelvin convergence test, a scale-free watt
  balance gate, and an `fs-conduction` decomposition cross-check or the
  stage refuses by name (`cli-solve-conduction-airflow-*`). It does not
  close more than one branch, re-evaluate properties or the coefficient at
  film temperature, model recirculation, buoyancy, redistribution, or
  momentum feedback, propagate the flow bracket through the card, or claim
  experimental validation or a maturity level for the exchange.
- `material-resolve` proves that every declared region and interface resolves
  to an admitted card whose selected claim answers the required property at
  every point of the declared temperature range under the owner's continuous
  support and source-selection checks, and it retains that
  claim's replayable usage receipt. It does **not** authenticate the pack
  producer, validate a claim against any external corpus, narrow or replace a
  claim's stated uncertainty, or turn an `Unstated` uncertainty into a bound.
  A pack that decodes is admissible input, not validated data. Perfect
  contact remains refused by the binding layer, so declaring it still fails
  closed. `import-verify` proves
  canonical internal row/receipt/lineage structure, retained content hashes,
  and the documented resource-count consistency only. PLY/report parsing
  checks exact writer grammar, project source/unit/subject ordering, and
  bounded counts; it does not recompute the source FNV/parser admission,
  cross-check or replay promotion/STEP repair-root-spacing policy, authenticate
  lower-layer producers, verify mesh/named-group/request/assignment
  fingerprints, re-run named-group or selector classification, or recompute
  reported areas, volumes, and bounds. It therefore does not prove the
  geometry is watertight, meshable, or physically meaningful. `assign` binds
  declared targets to verified import evidence; it does not re-run selector
  resolution.
- The session opened by the driver uses caller-declared capability evidence
  (`open_session_declared`); no external issuer, grant authentication, or
  revocation policy is claimed. Memory consumption is charged as zero — the
  governor does not sample RSS — so governor/runtime-memory enforcement is
  currently inert while its core-seconds and wall-seconds enforcement is real.
  Separately, the solve import byte-total preflight genuinely refuses evidence
  above the declared memory value used as an admitted-input/work cap; it
  neither measures nor proves peak memory use.
- The governor is in-memory per process; exactly-once submission and durable
  session terminals (`Governor::new_durable`) are not yet wired. Budget
  continuity across resume relies on the recorded consumption in the sealed
  driver state, not on a durable governor.
- Stage-level checkpoints are driver state only. Intra-stage solver
  checkpoints (fs-exec v2 envelopes, fs-ledger solver-checkpoint receipts,
  pause acknowledgement) arrive with the physics stage producers. Migration
  of the driver state to the v2 envelope waits on fs-exec's post-restart
  authorized-resume seam, which its CONTRACT names as unfinished.
- The solve evidence cadence covers controlled visible-ID page progress,
  controlled operation/artifact tiles, guarded text conversion, prehashed
  sidecar checks, bounded descriptors and edge seals/pages, UTF-8 copy, JSON
  cursors, canonical PLY decoding and writer-token comparison, Five-Explicits
  and canonical byte comparison, project/source identity and validation,
  entity resolution, assignment filtering/derivation, named-face ranges,
  duplicate work, and exact edge-set comparison. SQL may materialize one
  guarded operation field of at most 1 MiB before its at-most-64-KiB callback
  slices, one bounded descriptor, or the bounded rows selected for a 64-ID
  page/1,024-edge read; solve claims cancellation and accounting at the API
  entry/callback/result boundaries, not inside the storage engine.
  JSON/PLY cursor advancement is checkpointed, but its already-admitted input
  bytes are not charged again per parser instruction. Standard-library
  allocation, hash-table insertion, guarded text conversion, `parse_sexpr`
  over at most 16 MiB, `findings`, canonical project/Five-Explicits rendering,
  `resolve_entities`, and each bounded receipt-row formatting call remain
  opaque between their pre/post checkpoints; derived render/receipt bytes and
  accepted UTF-8/direct-comparison passes receive the conservative charges
  described above, but no intra-call wall-time latency or peak-allocation
  claim is made. Canonical project JSON and Five Explicits render once per
  fresh invocation; resume caches them by fully attested retained-project
  source hash and fully attests any distinct source before using its own
  result. Lower-layer work outside these calls is not owned by this driver.
- The order-preserving duplicate sets use a fixed standard-library hasher.
  Their membership result is deterministic and their iteration order never
  enters retained output; the implementation does not request a randomized
  set seed.
- Resume attestation proves consistency with this driver's retained canonical
  row/receipt/lineage format. Operation-content sidecars and artifact-edge
  seals detect divergence and post-seal mutation; they are not signatures,
  external producer authentication, or authorization against an actor that can
  manufacture an entirely canonical ledger history through the public ledger
  API. That stronger authority model requires a separately authenticated
  producer capability or signed receipt scheme.
- Deterministic replay is claimed for retained stage artifacts, not for
  enforcement outcomes; kill -9 crash recovery of the ledger is fs-ledger's
  proven claim, and the driver's own kill -9 drill (resume to identical
  content root after a mid-transaction kill) is owed with the first
  physics-bearing stage.

### Native open gray-diffuse cavity radiation

An `:ambient-temperature` in `:enclosure-radiation` declares one explicit
black environment. The supplied matrix contains only physical surfaces;
each row's deficit sees the environment. Binding reuses the original mesh
trace partition and material emissivity claims, admits actual-area reciprocity,
and completes the independent bath equation through `OpenDiffuseEnclosure`.
Rows are not normalized to hide escaped heat and the bath is not a solid node.

Steady patch-mean solves use the shared nonlinear open-enclosure owner and
retain their original conductive/convective initialization anchor. Explicit
`:spatial-model pointwise` with total-enthalpy storage uses the existing
heterogeneous enthalpy Newton solve, including exact local P1 fourth-power
emission and reflected tangent. Finite storage permits vacuum cooling or
heating with zero-flux boundaries and no fictitious convection. Prescribed
Neumann heat, natural/forced convection and radiative environment heat retain
separate energy ownership. Each accepted transient endpoint is independently
checked against its original storage and full nonlinear residual.

Reports expose physical surface heat, independently evaluated
`ambient_absorbed_w`, and `enclosure_energy_closure_w` for surfaces plus bath.
Only original convection heats transported air. The environment temperature
may lie outside the solid emissivity card's support; every radiating solid
temperature still must satisfy that source's validity. User-supplied view
factors are not geometric certification. Pointwise total-enthalpy histories
also expose final-time and selected sampled-peak adjoints through the original
complete reflected tangent. Absolute per-surface emissivities remain distinct
even when they share a card; one shared black-environment temperature control
includes all direct and reflected paths. That control is separate from every
convection/air reservoir, appears once under `radiation.black_environment`,
and uses the same accepted physical multiplier as storage, material, contact
and source controls. The reverse reuses the prepared open radiosity system,
revalidates each unchanged accepted endpoint and contracts parameter partials
without an extra parameter solve. Initial peaks have zero future bath
sensitivity; later peaks reverse only their selected prefix.
Steady nominal maximum/volume-mean adjoints reuse the same complete thermal
linearization with the retained open model. They expose one
`radiation-reservoir-temperature` row named `enclosure-environment`, alongside
independent physical-surface emissivities and the existing source, material,
contact, natural/air and prescribed-temperature controls. The environment is
not a FEM node or a convection port. The unchanged final field, original
convection and authored flux are retained; the bath is an external heat
account. Solve driver 92 binds this added behavior into run identity.
Native uncertainty studies bind that same `radiation-reservoir-temperature`
coordinate through `enclosure-environment`, changing only the explicit open
bath. Transient calibration consumes the matching pointwise enthalpy bath
control over the selected prefix; absent, closed or ambiguous owners refuse.
Driver 117 adds patch-mean open trajectories with declared regional capacity,
including live source contacts. Patch-mean open total-enthalpy histories,
pointwise capacity emission and continuum bounds still refuse explicitly.
The capacity reverse composition above also exposes the complete open bath
and physical-emissivity controls without changing the forward history.
The existing native tests exercise independent reflected heat equations in
both directions and real pointwise vacuum histories with original enthalpy
storage. Native adjoint regressions compare fresh complete trajectories under
both heating and cooling bath perturbations, independent surface-emissivity
changes, selected peaks and opposing bath/convection changes. These numerical
checks do not assert measured material validity.

### Native closed gray-diffuse enclosure radiation

Schema 16 adds optional `:enclosure-radiation (enclosure-radiation ...)` to
the existing conduction declaration. Ordered, named surfaces each select an
existing uniform convective or prescribed-flux boundary and an immutable
hemispherical-total emissivity claim. Driver 88 admits actual zero-flux vacuum
patches as well as finite authored outward heat flux; no artificial convection
coefficient or reservoir is introduced. An explicit square view-factor matrix carries declared
analytic or external-QMC provenance. Native binding uses the actual areas of
the exact selected mesh faces to check row closure and reciprocity on every
uniform mesh rung. Declared provenance is retained; these checks do not
reconstruct visibility or validate that the matrix describes the geometry.

Base and uniform-ladder steady solves call the shared
`fs-conduction::radiation::solve_with_convective_gray_diffuse_enclosure`
owner, retaining heterogeneous `k(T)`, thermal interfaces, prescribed or
card-derived convection, and the existing natural/airflow coupling loops.
Only original convective fluxes enter air transport. Mutual radiative exchange
is retained separately, including applied and freshly evaluated patch heat,
radiosity, closed-enclosure heat balance, source card identities, and the full
nonlinear free residual. The declared heat allowance additionally gates patch
mismatch, radiosity residual and the convection/radiation decomposition.

The native report exposes the radiation model, and QoI propagation retains
the existing radiation-on/off model sensitivity without turning that
comparison into an omitted-physics bound. Driver 84 connects native
total-enthalpy trajectories and complete steady enclosure derivatives;
driver 86 completes both transient storage coordinates and their dynamic
boundary and selected-trajectory derivative paths.

With declared total-enthalpy storage, the native driver binds the same exact
enclosure on every spatial rung and uses
`HeterogeneousEnthalpyBackwardEuler::advance_with_enclosure_radiation`.
Declared regional volumetric capacities instead use
`BackwardEuler::advance_prescribed_with_enclosure_radiation`, preserving
the actual capacity matrix and the full smooth `k(T)` tangent. No density or
phase chart is inferred for capacity storage. Both storage owners share exact
patch binding, reflected radiosity and physical heat decomposition. Every
inner solve keeps the same accepted old temperature or enthalpy. Both independent
time grids include authored workload events, preserve heterogeneous
conductivity, phase multipliers and finite-resistance contact, and count all
radiation/Newton/Krylov work. History advances only after the complete fresh
residual and storage/heat balance pass. Original convection and prescribed
Neumann heat remain external; mutual exchange remains internal. The final
enclosure receipt retains patch heat, reflected radiosity, exact view-factor
identity and physical residuals in joules and watts. The existing spatial
ladder shares one forward-step allowance across all complete trajectories.

Natural-convection and transported-air loops call the same radiation dispatcher
for both storage models. Each outer acceptance independently re-evaluates the
unchanged candidate with fresh radiosity, actual natural coefficients and actual
air references. Only original convection heats the air. Original Neumann heat,
closed internal exchange and prescribed-temperature reaction, including fixed
node storage, remain separate in common trajectory and endpoint energy reports.

Steady `temperature-max-adjoint`, contact variants and the volume-mean
objective use the shared `pullback_gray_diffuse_enclosure` owner. The lab
and native paths share one reflected-radiosity transpose, which feeds the
complete cross-patch tangent into the production material/contact Jacobian.
Original convection controls are restored after the shifted-reference
composition; emissivity partials include reflection. Existing power,
convection, material and contact rows use the same complete dual, and the
existing nominal-adjoint UQ mean control can consume its supported physical
coordinates without changing probability children. Driver 85 binds natural
wall/film slopes and complete transported-air reference feedback into that
same reflected-radiation tangent. Natural reservoir, air inlet and fan speed
controls retain original convection; enclosure radiation does not enter the
air heat ledger. Prescribed-temperature controls use the complete lift,
including fixed vertices in radiating patch means. A shared unchanged-field
convection binder also supplies the ambient coupled and prescribed-lift paths.

Final and sampled-peak trajectory adjoints consume only the selected prefix of
the accepted fine grid. They freshly revalidate every consumed physical state
against its original taped residual and energy targets, then compose the complete
reflected tangent with material, natural and air feedback. Capacity history uses
`C/dt + J(T)` directly; enthalpy history uses its heterogeneous storage and phase
charts. Existing initial-state, regional power, storage, original convection,
material/contact, natural-reservoir, air-inlet and fan controls share that dual;
per-surface absolute emissivity controls use the same shared radiosity transpose.
Future interval controls have zero influence on an earlier selected peak. A true
all-prescribed capacity endpoint retains its exact zero residual target without
inflating the allowance. Requesting derivatives leaves the forward field unchanged.

Driver 133 adds complete steady area-mean enclosure adaptive goals.
Temperature-dependent emissivity, transient and pointwise enclosure adaptation,
and continuum mean bounds retain explicit refusals. The driver never performs a
frozen-enclosure algebraic goal correction or presents its fixed-load linear
roundoff calculation as an enclosure bound. Results remain Estimated.

Driver 88 unifies steady and transient mixed Robin/Neumann exchange. Both
forward owners preserve authored external Neumann watts independently of the
applied internal radiosity load. The native common energy report, dynamic
natural/air residuals and net trajectory input all use that physical account.
A storage-backed enclosure may have zero Robin ports. A steady enclosure still
requires a solvable original conduction problem with a real prescribed or
convective anchor; radiation-only anchoring of disconnected components is
not inferred.

The shared steady/capacity transpose now admits independent flux patches through
`MeanFluxFeedback`: exact P1 outward-flux injections and full-node area means
supply the remaining cross-patch derivatives. Existing Robin reference feedback
retains its arithmetic on all-convection enclosures. Mixed models include each
radiative derivative once, preserve fixed vertices in prescribed-temperature
lifts, restore original convection controls and contract absolute emissivity
through the complete dual. Robin controls and radiation patches have independent
orders and limits; zero controls and more patches than controls are valid.
Retained factor admission covers `4*nodes*Robin_ports + 2*nodes*patches`.
The enthalpy owner already supplies its own complete direct flux tangent in
enthalpy coordinates and consumes the same admitted physical model.

Vacuum regression children cover a closed 9 J pulse, a nonuniform all-flux 14 J
trajectory with both storage models, reflected emissivity/source/initial-state
finite differences, original external heat through natural and transported-air
boundaries, and steady mixed/all-flux cases with a separate prescribed bath.
Schema roundtrips retain finite signed fluxes and reject malformed quantities
or a fixed-temperature law substituted for a radiating patch.

G1/G3/G5 regressions in `tests/solve/radiation_product/enclosure_product.rs`
use an independent two-gray-surface exchange formula, original convection
and source-power balance, actual spatial refinement, deterministic retained
fields/reports, and unequal-area reciprocity refusal. The manufactured
two-patch matrix exercises algebraic enclosure exchange and does not claim
finite-geometry view-factor validation. Additional regressions in
`tests/solve/transient_enclosure.rs` cover original-convection/storage
balance, an independent latent-plateau energy oracle, event-aligned workloads,
cached deterministic replay and shared spatial/time work limits. Its capacity
child compares genuine volumetric storage with independently declared sensible
enthalpy charts, exercises smooth `k(T)` and all dynamic boundary combinations,
and checks the shared spatial/time allowance. Its derivative children exercise
physical finite differences, initial/interior sampled peaks, unchanged forward
fields and mixed natural/air/fan/emissivity controls.
`tests/native_uncertainty/nominal_adjoint/enclosure.rs` exercises native
max/mean physical perturbations, natural reservoir, multisegment air,
nonunit fan-speed and prescribed-temperature controls, and one-probe reuse
by nominal-control probability studies. Shared numerical regressions check both emissivities, nonuniform
source directions, signed goals and the full nonsymmetric transpose.

The runnable native declaration is
`data/reference-project/cooling-enclosure.fsim`. It uses `plate.stl` and the
existing `aa6061.fsmcdpk` and `gray-surface.fsmcdpk` packs through the ordinary
validate/import/solve commands. Its two equal-area patches use a deliberately
manufactured matrix; this example demonstrates the native coupling and does
not supply measured geometry or material validation.

### Explicit pointwise radiation in total-enthalpy transients

A native ambient or closed-enclosure declaration can select
`:spatial-model pointwise`. Omission and explicit `patch-mean` retain the
existing area-mean emission model. Pointwise selection uses the existing
heterogeneous total-enthalpy Newton/FGMRES owner: positive degree-five surface
quadrature integrates the actual local P1 fourth-power emission, and its
analytic tangent enters that same solve. The enclosure owner retains declared
patch-uniform reflected irradiation and the supplied reciprocal view factors.
Mean, minimum and maximum surface temperatures are observations; the mean is
never substituted into the nonlinear emission law.

Each accepted substep and each fresh natural-convection or transported-air
endpoint evaluation uses that same selected radiation owner. The original
old enthalpy, regional phase charts, reference nodal masses, conductivity,
contact and prescribed-temperature reactions remain in the common residual.
Every radiation boundary trial consumes one solid Newton solve, with actual
Newton and Krylov work retained. Original convection alone heats transported
air. Original prescribed Neumann heat stays separate from radiation, including
pointwise enclosure patches declared with a zero or signed heat flux. The
actual enclosure heat closure defect remains in the storage/heat audit.

The final native radiation receipt identifies `spatial_model: "pointwise"`,
the source card/query and emissivity receipt for every surface, integrated
outward heat, surface temperature extrema, and the selected Newton owner.
Enclosure receipts also retain the actual area-mean blackbody emission,
radiosity, irradiation, view-factor identity and signed heat closure. The
trajectory retains original physical residual and joule-energy targets;
pointwise radiation does not create a frozen-radiation history or a shifted
convective reference. Pointwise fields and sampled peaks remain Estimated.
Driver 90 connects native final-time and sampled-peak trajectory adjoints to
the complete pointwise operator. Each selected fine endpoint is freshly audited
against its original physical residual target and energy gate, with the same
old enthalpy, phase charts, reference masses and original convection laws.
The exact local face blocks and reflected patch response supply the true
transpose, including prescribed rows and the full temperature-to-enthalpy
chain. Natural and streamwise-air feedback attach to that same operator.
No endpoint is re-solved to construct a derivative.

Ambient absolute-emissivity and reservoir-temperature partials contract the
same surface quadrature. Closed-enclosure emissivity partials include both
spatially weighted local emission and the prepared reflected irradiation
response; a derivative of the patch mean alone would be incomplete.
The nodal load multiplier is masked on prescribed residual rows and scaled by
the timestep once. Existing source, initial enthalpy, reference-density,
conductivity, contact, prescribed-convection, natural-reservoir, air-inlet,
fan and prescribed-temperature controls consume this complete dual. A selected
initial peak retains zero future boundary controls; later peaks reverse only
their selected prefix. The existing nominal-adjoint uncertainty calibration
can consume its supported physical coordinates without changing raw samples.

The reverse retains one active sparse face/patch operator with checked nodal,
face, patch-matrix and checkpoint-report allowances. Pointwise parameter
contractions reuse the prepared response and add no parameter Krylov or linear
solve. The native work receipt distinguishes that direct contraction from the
area-mean radiosity-transpose lane. Every radiating node must be strictly
inside the retained emissivity claim's temperature support for a classical
derivative; this is not a temperature-dependent emissivity model.

Steady or volumetric-capacity pointwise selection and continuum mean bounds
remain explicitly unsupported until their corresponding owners exist.

Focused product regressions compare ambient heating and cooling with
independent scalar roots, exact triangular fourth moments and reflected
two-surface enclosure heat with a nonuniform native field, vacuum exchange
with separately authored flux and reference storage, and simultaneous latent
storage, natural reservoir heat and transported-air heating. Derivative children
add an independent seven-control scalar backward-Euler recurrence, signed
surface/history perturbations, zero-convection reflected exchange, selected
peak prefixes, mixed air/natural controls and unchanged native forward fields.
The pointwise nominal-control regression also compares independently re-solved
boundary perturbations and unchanged probability samples.

### Forward sampled thermal peak in native transient solves

Every completed native constant-capacity or total-enthalpy transient retains
`transient.sampled_peak` for the same declared temperature-maximum region as
the final-time QoI. Sample zero is the original physical initial state; later
samples are every accepted fine-grid endpoint. Regional initial enthalpy is
mapped through that region's own phase chart before the first boundary update.
The receipt records the value in kelvin, time in seconds, zero-based state
index, sample count, region and `includes_initial: true`. Exact ties retain
the earliest state. It requires no adjoint, additional solve or stored field
trajectory. A late cooled state therefore cannot conceal an earlier measured
overheating event from a design study.

This observation has `Estimated` authority and
`time_scope: "accepted-fine-grid"`; `continuous_time_bound: false` is explicit.
It is not a bound between endpoints, a temporal error estimate for the peak or
a certified design margin. The ordinary final-time QoI and its temporal
comparison remain final-time quantities. Solve driver version 83 separates
retained trajectories with this observation from older cached runs.

Product regressions cover monotonic storage heating, equal-energy early/late
pulses followed by cooling, an initially hot body cooling through contact and
the distinct initial temperature of its initially cold neighbor.

### Shared native transient boundary controls

Driver 91 connects prescribed baths and original outward heat-flux densities
to the accepted-trajectory adjoints. Both capacity and total-enthalpy storage
retain independently named controls throughout the selected final-time or
sampled-peak prefix, with zero future influence at an initial sampled peak.

Capacity baths reuse the conduction owner's complete prescribed-value lift
and the existing enthalpy bath accumulator. The same checked physical dual
includes nonlinear conductivity, matching contact, natural convection,
transported air and ambient or reflected enclosure radiation. Fixed-node
objectives retain their direct term. Row-sum-lumped capacity has no free-to-fixed
mass cross term, so no additional timestep factor or transpose solve is needed.
Shared prescribed vertices retain an unsupported independent-control record.

Both storage modes reuse `MeanFluxFeedback`'s exact named P1 injection basis
for original Neumann controls. `prescribed_heat_flux` records each declared
outward flux in W/m2 and its temperature derivative in K per (W/m2). The complete
masked load multiplier supplies the timestep convention once; positive outward
flux contributes with a negative load sign. Radiation remains separate from the
original prescribed flux even when both act on the same physical trace.

Driver 136 joins declared surface heating to that same boundary-load pullback
for both storage coordinates. `surface_power.sources` retains each original
power-row index, surface name, watts, duty and physical area, with independent
derivatives for delivered watts, declared watts and duty. Multiple rows on one
surface share the original trace while remaining independent controls. The
inward flux normalization uses the same native face measures as the forward
solve, and neither watts nor duty is used as a divisor. The selected complete
dual already includes feedback and timestep scaling; fixed equations and an
initial sampled peak have zero future surface-heating sensitivity.

Workspace allowances are charged before forward execution. These controls
leave the accepted temperature and energy history unchanged, differentiate
the selected discrete objective only, and supply no physical-validation or
continuum certificate. The existing native solve tests include independent
energy and nonuniform-timestep scalar references, fresh physical finite
differences, fixed-node masking and initial-peak controls. Native execution of
the new tests remains unverified in this session: the pinned `asupersync`
dependency compilation was killed before `fs-cli` compiled.

### Native enthalpy convection uncertainty controls

Driver 87 connects declared enthalpy trajectories to native nominal-adjoint
mean calibration for independent prescribed-convection coefficients and
reference temperatures. The calibration consumes the existing complete
accepted-trajectory dual, including declared enclosure exchange, smooth k(T)
and dynamic boundary feedback. It checks the exact sampled original boundary
values and the complete final-time control prefix before consuming absolute
coefficient and reference derivatives. Capacity reports retain their existing
log-coefficient conversion. No second solver, perturbed calibration solve,
new uncertainty input or changed probability observation is introduced.

G1/G3/G5 regressions in
`tests/native_uncertainty/nominal_adjoint/transient/convection.rs` use a
nonlinear conductivity curve, genuine enthalpy and a reflected enclosure.
They compare both calibration coefficients with independent native physical
re-solves, retain identical raw sample projects/statistics and primal fields,
and resume calibration from retained inputs after source files are moved.
These are local discrete mean controls; probability children and their
anytime-valid statistical claims retain their existing owners.


### Source-driven conducting-fluid transient scenes

`electrothermal --transient` admits the existing scene-owned fluid role through
the same native electrical, conductivity, face-flux and backward-Euler storage
owners used by solid scenes. Native source-line admission checks every crossed
breakpoint of the original density and heat-capacity laws over the complete
requested temperature interval. Fluid density must remain constant and match
its original reference claim; fluid and solid heat capacities may vary.
Equal endpoint densities cannot conceal an interior variation; support holes
and claim switching refuse.

The prescribed volume-conservative flow's rho*Q*h_face flux and fluid
m*delta(h) storage therefore share one material law. Local conductivity and
resistivity still refresh at every nonlinear endpoint. Cell mass stays fixed;
physical outflow includes actual boundary advection/conduction and admitted
surface exchange, excluding the temporary storage diagonal. The same scene
and time schemas retain scheduled drives, authored heat, contacts, source
identities and original all-or-nothing trajectory publication. Transient JSON
includes `fluid_reference` (null for all-solid scenes).

`thermal_faces` now exposes positive-kelvin `inflow_temperature_k` and
`backflow_temperature_k` variants, mapped directly to native Inflow and
Outflow. Nonzero prescribed boundary flow requires an open thermal face;
closed thermal rules retain the native refusal. Transient inflow and backflow
temperatures must lie within the admitted source interval. The file-driven
regression uses nonzero through-flow for both steady and transient commands.

This remains prescribed incompressible flow with one fixed-phase fluid,
constant source-supported fluid density, frozen reference viscosity and fixed
geometry. No momentum/pressure solve, phase transition or thermal-expansion
work is inferred. Single-phase charts are scene assumptions, not phase-stability
proofs; timestep refinement is
required. Three new G1/G3/G4 regressions cover an independent control-volume
transient, shared solid/fluid storage, and interior-law/late-state refusals.

## One source caloric chart for fluid storage and transported enthalpy

Electrothermal fluid transients now admit temperature-varying source Cp while
retaining the original single constant-density fluid, fixed cell masses and
prescribed volume-conservative flow. Full source-line queries retain continuous
support, original selected claims and fixed pressure/composition context. Density
must remain constant throughout every crossed segment; positive Cp may vary.
Inlet/backflow temperatures must lie within the same source interval.

The existing ResolvedHeatCapacityCurve supplies BOTH m*delta(h) storage and
rho*Q*h_face transport through the original native heat operator. Each outer
material pass refreshes conductivity/resistivity, storage secants and advective
caloric tangents. Acceptance reassembles the native local storage-and-flux heat
residual at the unchanged candidate, including refreshed limited enthalpy traces
when selected. Final time records retain that same endpoint's native boundary
conduction/advection and physical sinks/radiation with actual chart storage and
accepted Joule heat.

Both steady and transient fluid scenes accept optional
`numerics.energy_convection: "upwind"` (the default) or `"enthalpy-minmod"`.
The latter uses the existing fs-lbm conservative paired source-enthalpy
reconstruction. Each interior face supplies equal and opposite heat to its
two cells. Explicit convection selection on an all-solid scene, or any other
scheme name on this source-caloric path, refuses. JSON and text output identify
the actual choice through `fluid_advection` as
`"source-enthalpy-first-order-upwind"` or `"source-enthalpy-minmod"`; JSON uses
`null` for all-solid scenes.

Source interpolation error, numerical closure and source uncertainty remain
distinct. Flow remains prescribed and constant-density with one assumed stable
phase. Time integration remains first-order backward Euler; the spatial limiter
alone does not establish a universal multidimensional maximum principle.
Variable-density mass transport, momentum/pressure evolution, phase change and
thermal deformation remain outside this model; mesh/time refinement is still
required.

Two new source-Cp regressions compare continuing driven/cooling fields and energy
with independent analytic three-cell equations, check complete source/boundary
support, and retain unchanged inputs/retry. Existing fluid capacity/current and
solid-coupling tests use the unified path. Native Rust regressions are authored
but unrun under the environment's existing memory/build constraint. Read-only
syntax/whitespace checks, independent API/sign review and reference arithmetic
passed; the additional backflow regression and documentation were finalized in
memory when the local disk filled, then published through GitHub.

### Steady source-caloric electrothermal cooling

Steady conducting-fluid scenes now use the same original Cp/enthalpy law and
selected upwind or minmod reconstruction in the native heat operator. One compact
exact chart is prepared over the common explicitly bounded temperature support
of the original Cp and density claims, clipped to their actual source-curve
knots. Missing support,
interior holes or claim switching refuse; density must remain constant over the
whole interval and every inlet/backflow state must be admitted. No numerical
temperature span or reference-Cp replacement is inferred.
Sampled Surface2D laws must continuously cover that whole fixed-context
interval through their declared source cells; no smaller supported component
is inferred.

The existing bounded material iteration refreshes the caloric tangents. Before
acceptance, the native unchanged-state evaluator uses actual source enthalpy,
endpoint conductivity and contact coefficients; the existing radiation owner
refreshes and audits its surface exchange. Original local heat residuals and
boundary accounting therefore describe the same accepted state. The prescribed
flow, reference viscosity and single-phase restrictions remain unchanged.
Focused `steady_source_cp` regressions compare an independent three-cell heat
balance for sources sharing one reference Cp and exercise support/density refusal.

### Transient caloric endpoint acceptance

Solid and conducting-fluid electrothermal steps now reassemble the native
backward-Euler heat residual at the unchanged candidate temperature. The
original source chart supplies exact mass-weighted storage secants relative to
the immutable accepted old time level; conductivity, enthalpy face values,
selected limited reconstructions, contact coefficients and radiation are
refreshed at the candidate. Original local physical heat admission must pass
before the outer material solve returns. This audit performs no additional
Krylov solve. An endpoint residual failure
continues the bounded material iteration with tighter linear tolerances, while
the requested final heat tolerance is preserved. The focused
`transient_caloric_endpoint` regression uses deliberately loose iterate and
integrated-energy allowances and still requires the independent nonlinear
three-cell heating/cooling balance.

The `source_cp_minmod` regression supplies independent five-cell steady and
transient heat balances with nonzero limited face corrections, compares the
upwind field, and checks unchanged-input replay. File-driven coverage exercises
scheme selection, reporting and input refusal. These new endpoint/minmod
regressions are source/syntax checked but unexecuted in the current workspace.

### Compact original-source calorics in application paths

Electrothermal transients and source-caloric liquid CHT now use
`ResolvedHeatCapacityCurve::try_new_exact` when their optional chord-tolerance
field is omitted. Native storage, face tangents and entropy use original caloric
methods, never interpolation of public knot chords. This removes artificial
subdivision from preparation and crossed-interval evaluation; original source
knots, selection, supported domains and resource limits remain authoritative.
Explicit positive chord tolerances preserve their bounded representation and
refusal semantics. Reports expose the actual liquid `chart_knots` or material
`storage_chart_knots`. Independent channel and driven/cooling regressions use
two- and four-knot charts, and native unsteady CHT checks original Cp storage.
These added/extended regressions are syntax checked but unexecuted here.

## Source-defined orthotropic electrothermal transport

The file-driven electrothermal scene may bind three distinct thermal
conductivity property keys from each existing material card to an explicit
signed permutation of the Cartesian grid axes. Each key preserves its exact
quantity schema and full state query. All components are resolved together
at the actual candidate temperature; missing or invalid principal data and
off-grid rotations refuse without a scalar fallback.

The original per-cell conductivity field feeds steady and backward-Euler
heat, directional half-cell/contact resistances and exterior radiation.
Storage still uses the same card's caloric chart and fixed mass; electrical
response remains the original independent scalar law. Isotropic fluid
transport may border orthotropic solids, but a directional fluid role is
refused at admission because its native reference is scalar.

Steady/transient output retains the declared principal keys and axes and
both solved/final [kx, ky, kz] fields. Legacy scalar entries are null when the
three components differ. Source support, all-component nonlinear consistency,
energy admission and atomic output publication remain mandatory.

## Series current over a layered heat path

`frankensim --json electrothermal examples/electrothermal/circuit_board.json --layers`
uses `fs_thermal::pcb_electrothermal`. The `frankensim.electrothermal.layers.v1`
scene specifies a nonnegative DC current in A, a common heat footprint in m²
and a prescribed sink temperature in K. Each named part has a compiled
material card, a typed `state` and one or both roles. Conductors in series
share a trace temperature and specify length and cross-section in SI.
Layers run from trace to sink in array order, with thickness in m and
1 to 64 cells each. The current path and thermal footprint are independent.

`local` evaluates the card at the solved temperature. `fixed-state` holds
the stated properties at their source conditions. Every supplied axis must
apply to the selected claim. Local conductivity must cover both layer faces
as well as cell centres. The through-board direction and thickness must
agree with the selected construction. A card's declared solidus applies
even to a layer carrying no current.

The result reports voltage, resistance, input power, heat rejected, relative
imbalance, interface temperatures, source cards and final property receipts.
This is a steady estimate with ideal interfaces and no lateral spreading.
It cannot establish a current rating or predict melting or joint lifetime.

## Held thermal boundary histories in the cooling product

Native .fsim cooling now lowers sourced prescribed temperature, signed heat
flux and prescribed convection-reference histories through the existing
`ThermalBoundaryHistory` and `TimeSignal::Table(Hold)` owners. Both original
capacity and total-enthalpy marches sample at each interval start. Coarse and
fine grids land on every boundary and power switch; the new value applies to
the following interval. The same step boundary enters existing contact,
radiation, natural-convection and airflow composition on distinct patches.

Declared initial temperature or regional enthalpy stays unchanged, including
the original initial sampled peak. Initial incompatibility and later
prescribed jumps retain the native discrete storage reaction. Sources,
intervals and the sampling convention are retained in the ordinary transient
receipt. No missing tail, interpolated reservoir or fan dynamics are inferred.

Forward uncertainty and design children preserve the declared histories and
observe the real native sampled peak. Coordinates overwritten by a schedule
refuse as static uncertainty controls. Both capacity and total-enthalpy
trajectory adjoints reconstruct the same held boundary at each selected
fine-interval start before the original endpoint, radiation, contact and
convection linearizations. The reverse consumes the original retained T/h
history and preserves its initial state and physical residual targets.

History values and switch times are fixed data in these derivatives. A
scheduled prescribed temperature retains its trace ownership and reports
zero sensitivity to its unused static placeholder, marked
`boundary_history_held_fixed`. A scheduled Robin reference similarly reports
zero static-reference sensitivity and `reference_history_held_fixed`, while
the original h derivative uses the actual reference on each interval.
Scheduled static Neumann coordinates are omitted. Shared prescribed-vertex
ambiguity and constitutive derivative refusals retain their original meaning.

Nominal uncertainty calibration consumes these history-aware derivatives for
the retained physical inputs. Coefficient controls must match the producer's
held-reference marker and the sampled project. Calibration keeps all raw
probability trajectories unchanged, including initial and intermediate peaks;
it does not supply derivatives of schedule amplitudes or switching times.

Focused existing-workflow regressions cover prescribed cycles with exact
storage/reaction energy and initial peaks, signed-flux surface-area energy,
unchanged Robin coefficients, canonical source identity, shared power/boundary
switches, and native probability/calibration consumers. Reverse regressions
compare retained h, power, initial enthalpy, density and conductivity against
independent scalar heat balances and fresh perturbed forward solves, including
ambient radiation and intermediate sampled peaks. All changed Rust
sources passed the pinned formatter's syntax parser through stdin. Native
builds and these regressions were not executed in the full-disk environment.


### Temperature-source surfaces in total-enthalpy trajectories — driver 102

The source-shape admission now selects the existing enthalpy fixed point for
sampled resistance surfaces, while scalar and continuous-curve sources retain
the complete Newton path. Every one of at most 64 contact responses advances the
same original old enthalpy; only the accepted physical endpoint becomes history.
Both prescribed-temperature jumps and Neumann/Robin boundaries use the original
regional charts, reference mass and physical reservoir accounting. The source is
re-queried at the candidate face temperature, and the complete nodal joule
residual and storage/heat balance must both pass before publication.

Contact response, Newton and Krylov counts include every discarded outer trial.
The declared response factor expands the existing work budgets before marching;
retained numerical histories still describe the final inner solve per endpoint.
Latent heat remains in specific enthalpy, and contact heat remains internal.
Pointwise radiation uses the scalar/continuous-curve Newton tangent or the
source-surface fixed point described under driver 105. The transported-air
composition is described under driver 104. Surface-contact trajectory
derivatives remain outside these forward compositions.

The actual CLI regression cases cover source-surface latent-plateau exchange,
curve/surface agreement at fixed pressure, scheduled bath jumps and all-trial
work counts. Their constant-Cp fixtures carry an explicit unused terminal latent
interval so they satisfy the shared phase-chart domain without changing the
simulated storage law. These CLI cases are authored; runtime execution is not
claimed by this change.

### Live contact with total enthalpy and natural convection — driver 103

The existing natural-convection loop now uses the same source-backed contact
responses as prescribed-boundary enthalpy trajectories. Scalar and continuous
curve resistance uses complete contact Newton; temperature-source surfaces use
the existing bounded contact fixed point. Every nested response retains the
original old specific enthalpy. After updating the natural coefficient from the
candidate wall temperature, the driver re-queries contact at that unchanged
candidate and checks its complete nodal joule residual and storage/heat balance
under the updated physical boundary. Optional pointwise radiation uses the
shared contact response selected by source shape, with its independent heat
account; driver 105 adds the source-surface fixed-point response.

Contact heat stays internal, natural-reservoir heat leaves storage once, and
latent fraction comes from primary specific enthalpy. Per-step contact evidence
describes the final physical audit; response, Newton and Krylov totals include
every discarded natural/contact trial. Admission expands the corresponding work
caps before marching. Exact ambient equilibrium and out-of-domain natural cards
retain their explicit refusals. Driver 104 adds transported-air contact
feedback. Capacity-only natural/contact trajectories and contact history
derivatives remain unsupported.

Native regression cases cover curve/surface agreement, evolving latent fraction,
independent natural heat and original-history energy accounting, source-domain
refusal and a widened-source retry. Syntax parsing and whitespace checks were
performed; these native cases require the full dependency build to execute.

### Live contact through transported-air enthalpy feedback — driver 104

The original quasi-steady airflow/IQN-ILS loop now runs contact-aware enthalpy
responses for every air trial. Natural convection on distinct targets composes
through the same nested natural/contact owner. Each seed audit, inner response
and accepted physical audit retains the original old enthalpy and re-evaluates
the pinned source contact at the actual candidate temperature. Scalar and curve
Newton contacts also retain optional pointwise ambient/enclosure radiation;
driver 105 extends that same radiation composition to source-surface fixed
points.

Acceptance checks the unchanged field at the updated air references and natural
coefficients. The physical residual and storage/heat gate both pass, together
with the independent balance using actual branch air enthalpy gain. Forced
convection alone heats air; off-path natural heat and nonlinear radiation are
counted separately and once. Contact, Robin and pointwise-radiation evidence
describes that same final physical audit. Contact response, Newton and Krylov
counts include all rejected air, natural and contact trials, and their admitted
work caps include the full nesting. No extra uncounted endpoint solve is used.
Inner contact fixed points tighten their own physical stopping gate alongside
Newton tolerances so they can satisfy the outer convection allowance.

Capacity-only contact with derived convection, contact history derivatives,
air storage and time-varying flow remain outside this composition. Focused native regression cases exercise these joined
owners; their runtime execution still requires the full dependency build.

### Source-surface contact with pointwise radiation — driver 105

Source-backed resistance surfaces now use the original bounded contact fixed
point with pointwise ambient, closed-enclosure or explicit-bath open-enclosure
radiation. Scalar and continuous-curve sources retain complete contact Newton.
All three radiation modes share the same response and receipt owner through
prescribed boundaries, natural convection and transported-air feedback.

Every contact response advances the same original old enthalpy. The original
heterogeneous enthalpy Newton owner solves local radiation at the candidate
field, then a fresh contact query supplies the complete nodal joule residual
and independent storage/heat gate. Prescribed-node storage enters the reservoir
reaction once. Internal contact and closed reflection are not external heat;
ambient/open radiation stays separate from convection and actual air heat gain.

Contact, Newton and Krylov totals include every discarded nested response.
Pointwise radiation is part of the inner Newton solve rather than a separate
radiation outer iteration; retained Newton history describes the final inner
solve. The current tighter inner-contact gate is preserved under natural and
transported-air feedback. No work cap or acceptance tolerance is relaxed.

The new native endpoint regressions cover independent local radiation moments,
closed/open reflection, nonuniform latent states, enthalpy datum shifts,
prescribed bath jumps, late source refusal and retry. CLI regressions cover the
three radiation modes, natural-convection composition and late source retry;
these CLI cases are syntax-checked but their runtime execution is not claimed.
This slice retains fixed reference geometry/mass, prescribed emissivities and
view factors, and bounded source-support admission. It adds no source-surface
contact tangent, trajectory adjoint or arbitrary fixed-point convergence claim.

### Live contact and natural convection with regional heat capacity — driver 106

The regional-capacity backward-Euler path now composes source-backed contact
with the existing natural-convection owner. Every natural trial solves the
complete capacity/contact response from the same original old temperature.
Scalar and continuous-curve sources retain coupled Newton; source surfaces
retain the bounded contact fixed point. The original declared heat capacities,
conductivity laws, prescribed-boundary jumps and event-aligned workload grids
remain the physical model.

Acceptance re-queries contact at the candidate temperature and checks the full
nodal joule residual and storage/heat balance under the updated natural
coefficient. Published contact and Robin heat describe this same unchanged
candidate. The inner contact and numerical tolerances leave room for the outer
physical gate, and all contact responses, Newton updates, backtracks and Krylov
iterations count toward the complete nested work allowance. Contact transfers
remain internal; natural-reservoir heat is counted once in thermal storage.

The native regressions exercise curve/surface contact, evolving natural heat,
original-history capacity energy and source-domain refusal/retry. This capacity
composition still refuses live contact with radiation, transported air and
trajectory derivatives. Syntax checks do not replace native runtime validation.

### Native adjoints through live source contact — driver 107

Steady prescribed-boundary projects with temperature-dependent matching contact
now support `temperature-max-adjoint` and `temperature-max-contact-adjoint`.
The final rung retains its original pinned sources, exact matching traces and
accepted watt tolerance. `linearize_steady_endpoint` re-queries that unchanged
field, checks its physical residual and heat closure, and supplies the complete
nonsymmetric bulk/contact transpose. Native power, conductivity, heat-flux and
Robin controls all contract that same total adjoint. The contact-extended output
also differentiates each named interface's whole resistance law under a
dimensionless multiplier, preserving independent names and card provenance.

The strict numerical owner refuses nonunique source/material slopes and validity
endpoints. These are local Estimated selected-node derivatives at fixed geometry
and fixed nonthermal contact state. Contact with natural convection, transported
air, radiation, transient history or prescribed-temperature control derivatives
remains outside this adjoint path; none falls back to a frozen contact tangent.

### Live capacity contact through transported air — driver 108

The regional-capacity solver now runs the same source-backed contact response
inside each existing quasi-steady air trial. Mixed natural/forced convection
keeps the original capacity loop ordering: every natural-coefficient trial
encloses a complete air solve, and every inner contact/thermal response receives
the unchanged physical old temperature. Scalar/curve and source-surface contact
retain their Newton and bounded fixed-point owners respectively.

The predictor and final endpoint audits re-query pinned contact laws under
the actual air references. Final natural/air/contact acceptance checks the full
physical residual, storage/heat closure and actual-air enthalpy balance. Off-path
natural reservoir heat never enters the air stream. Contact and Robin outputs
describe the accepted physical candidate; inner numerical evidence remains
attached to its counted response. The full nesting participates in response,
Newton, backtrack and Krylov caps and totals. Inner contact and numerical gates
tighten together to fit the surrounding convection allowance.

Native cases cover curve/surface airflow and mixed natural/forced convection,
independent air heat and capacity storage, and equivalent sensible-enthalpy
trajectories. Live capacity contact with radiation and trajectory derivatives
remains explicitly unsupported. These authored tests require native execution;
formatter parsing alone does not establish runtime correctness.

### Source-surface steady contact with ambient radiation — driver 109

Source-backed resistance surfaces now retain the original bounded steady
contact fixed point inside the existing area-mean ambient-radiation loop.
Scalar/continuous-curve sources keep their complete contact Newton response.
Both compositions share one fresh physical endpoint audit: pinned contact
queries, actual radiative boundary, full nodal watt residual, heat closure and
independent convection/radiation accounting. No artificial convection bath is
added to radiation-only surfaces, and only original convection heats transported
air when that consumer surrounds the shared thermal response.

Every radiation callback and its nested contact, nonlinear and Krylov work is
counted. The reported last numerical solve remains distinct from the fresh
physical audit; no hidden final solve replaces the accepted field. This extends
the admitted physical composition without inventing a unique derivative for
source-surface corners. Steady contact with enclosure/pointwise radiation and
contact/radiation adjoints remain explicitly unsupported.

### Live capacity contact with ambient radiation — driver 110

Regional heat-capacity trajectories now compose source-backed contact with the
existing area-mean ambient gray-radiation owner. Each radiative trial invokes
the complete contact response from the original old temperature. Scalar and
continuous-curve sources retain coupled contact/bulk Newton; source surfaces
retain their bounded contact fixed point. The accepted unchanged field passes
a fresh contact query, radiative boundary evaluation, full nodal joule residual
and separate storage/heat check.

Prescribed, natural-convection and transported-air paths all use that shared
response. Mixed cooling retains natural convection outside the complete air
solve. Each outer audit uses its actual convection coefficients and marched air
references together with freshly queried contact and radiative heat. Internal
contact transfer, natural-reservoir heat, transported-air heat and ambient
radiation retain distinct accounts. Radiation never enters the air heat gain.

Radiation trials and nested contact thermal responses have separate counters;
all Newton updates, backtracks and Krylov work participate in the existing
combined limits. Inner tolerances tighten to meet the surrounding physical
target. The last numerical response remains distinct from the complete physical
audit. This is the existing area-mean emission model, not pointwise radiation.
Capacity contact with reflected enclosures and transient contact adjoints
remain unsupported. The focused native and imported-project regressions require
native execution; formatter parsing alone does not establish runtime correctness.

### Live capacity contact with reflected enclosure radiation — driver 111

Regional heat-capacity trajectories now compose live source-backed contact
with the existing closed gray-diffuse enclosure owner. The original enclosure
iteration evaluates reflected exchange while each thermal response solves the
complete contact law from unchanged old temperature. Scalar and curve sources
retain coupled Newton, and source surfaces retain their bounded fixed point.
Fresh contact queries and reflected patch heat share one full nodal residual
and independent physical storage/heat gate.

The same response serves prescribed, natural-convection and transported-air
boundaries, including mixed cooling. Original prescribed flux, convection and
boundary-node storage remain distinct from internal reflected exchange.
Individual enclosure patches can transfer nonzero heat while their signed
sum remains subject to the existing closure allowance. Neither contact heat
nor internal radiation becomes air-stream heat.

Accepted outer natural/air audits refresh the physical enclosure boundary,
reservoir reactions and convection at the same unchanged field. Retained
applied patch heat and all counted work remain attached to their actual solve.
Enclosure callbacks, nested contact responses, Newton updates, backtracks and
Krylov work keep their separate bounded counts. Later drivers add prescribed
contact-only trajectory adjoints (115) and open-enclosure capacity histories
(117). The capacity reverse composition above adds live-contact enclosure
feedback; pointwise capacity and live-contact ambient radiation derivatives
remain unsupported.
Focused native and imported-project regressions accompany the integration;
syntax checks do not replace their required native execution.

### Live-contact adjoints through natural convection — driver 112

Steady `temperature-max-adjoint` and `temperature-max-contact-adjoint` now
compose source-backed matching contact with the existing Churchill-Chu natural
convection owner. The unchanged accepted temperature is rebound to the original
natural laws and pinned contact sources before the complete physical watt
residual and heat closure are checked. The primal natural iteration tightens
its numerical convergence for these requests; the original physical acceptance
tolerance is preserved.

One true-transpose solve includes heterogeneous bulk K'(T), both independent
contact-temperature partials and the signed natural-coefficient wall feedback.
The original natural-law owner maps ambient controls, including film-temperature
feedback for heated and cooled walls. Power, conductivity, flux, Robin and each
named whole-contact-law multiplier use that same total dual. The reusable
numerical owner also accepts bounded full mean-reference feedback without
introducing a separate solver or changing the accepted temperature field.

Focused regressions compare matching and nonmatching numerical contact
derivatives against independent series physics, and native curve/surface
contact derivatives against power, resistance and natural-ambient perturbations.
Classical derivatives still require unique material and contact slopes. Airflow,
radiation, transient history and prescribed-temperature control derivatives
remain outside this native contact-adjoint composition.

### Closed-enclosure radiation with live contact — driver 113

Steady source-backed contact now composes with closed area-mean gray-diffuse
enclosure radiation. The existing radiosity iteration calls the complete contact
Newton response for scalar/curve sources or the original bounded contact fixed
point for source surfaces. It retains the original heterogeneous conductivity,
independent contact traces, emissivity sources, view factors and boundary laws.
The static-contact and open-enclosure entry points continue to use the same
radiosity loop with their existing solid response.

At the unchanged final temperature, the shared endpoint audit re-queries contact
and radiosity and adds radiative nodal loads directly to the original physical
equations. Those loads enter prescribed-temperature reactions as well as free
rows. Free-node residual, heat closure, per-patch heat mismatch and radiosity
residual all pass the original watt budgets. Only original convection enters
transported air; contact and closed-enclosure exchange remain internal.

Published counters include the initial solid response, every radiation trial
and all nested contact, nonlinear and Krylov work. The final numerical history
continues to describe its applied load; fresh endpoint evidence is reported
separately, with no hidden replacement solve. Driver 116 extends this shared
owner to open cavities; steady pointwise exchange and contact/radiation adjoints
remain unsupported.

### Live-contact adjoints through transported air and mixed convection — driver 114

Selected-node contact adjoints now retain the complete stream-wise air feedback,
including multiple ordered wall segments and mixed natural/forced cooling.
The existing boundary owner physically marches each original air path at the
unchanged accepted wall temperatures, binds its full wall-to-reference map and
re-queries natural coefficients. The existing strict boundary iteration is used
for these requests so the endpoint can satisfy its original physical watt gate.

The same complete bulk/contact/convection transpose supplies source-power,
whole-contact-law, natural-ambient and independent branch-inlet derivatives.
Fan-speed derivatives contract that same total dual through the existing
hydraulic operating-point, heat-transfer and air-capacity owners. Branch and
segment identities remain checked, and natural reservoir heat stays outside the
air march. The contact-extended output adds resistance contractions to the
same accepted field and dual used by the plain selected-node adjoint.

Focused native regressions cover two serial airflow segments and mixed natural
convection with nonlinear conductivity and curve/surface contact sources.
Radiation, transient history, prescribed-temperature controls and adaptive
contact goals still require their own complete derivative compositions.

### Live-contact capacity trajectory adjoints — driver 115

`temperature-final-adjoint` and `temperature-sampled-peak-adjoint` now compose
regional-capacity backward Euler with the original source-backed contact
endpoint derivative. Every selected fine-grid endpoint retains its original
absolute joule residual target. The native conduction owner re-queries its
pinned laws at the unchanged independent traces, checks physical residual and
energy closure, and supplies the complete capacity/bulk/contact transpose.
There is no frozen-contact reconstruction or replacement forward solve.

Source-power, original-temperature, capacity, prescribed-flux and Robin
controls contract that same complete dual. Uniform prescribed-bath controls
also include the full contact transpose at constrained vertices, including the
direct objective term for a selected prescribed node. Thermal histories are
sampled at the original interval starts and held fixed. An initial sampled
peak requires no reverse solve; controls after an earlier selected peak have
zero influence. Sparse contact assembly and bounded FGMRES workspace are
charged before the forward history runs, with the same face cap retained by
the numerical owner. The estimate is not a peak allocator/RSS guarantee.

Imported-project regressions compare curve/surface source laws and nonlinear
bulk transport against fresh full-history perturbations. They check exact
forward-field and energy invariance, prescribed-bath and scheduled-reservoir
controls, selected-prefix accounting and source-corner refusal. Source/material
kinks still refuse classical derivatives. The capacity reverse composition
above adds closed/open area-mean enclosure feedback for prescribed/scheduled
boundaries. Contact with total enthalpy, ambient radiation, natural convection
or transported air and material/contact-scale trajectory controls remain
outside this product composition.

## Shared original-face prescribed-flux gradients

Steady nominal and transient capacity/enthalpy heat-flux controls now consume
`fs_conduction::adjoint::PrescribedFluxControls`. The original physical
nodal-load multiplier supplies state feedback and timestep scaling. Fixed-node
masking and the outward-flux sign are retained, including inward surface power,
per-source duties, and trajectories whose initial peak has no future sensitivity.

Transient controls retain sparse face factors instead of allocating full nodal
basis vectors for every region and a dense zero feedback matrix. Forward and
reverse memory admission use the same face-based estimate. Existing schedule,
radiation and physical-law admission remains in force. The project HeatFlux
schema still authors scalar normal flux; native world-vector derivatives are
available through the conduction owner without adding a second project schema.
Pinned Rust syntax and scoped diff checks passed; compilation and native CLI
regressions were not run in this session.

## Ledger-backed `frankensim run`, `report`, `package`, and `compare` for `frankensim.system.v0` scenes

`frankensim [--json] run <scene.json> <ledger.db>` detects regular `.json` files
(at most 1 MiB) whose top-level `"schema"` is `"frankensim.system.v0"` and routes
them through `system_ledger`:

- Admission runs via `SystemScene::from_bytes` before opening or creating
  `<ledger.db>`; invalid scenes refuse without creating a ledger, and CLI
  `--materials`/`--interfaces` flags refuse with `exit::USAGE` (scenes declare
  packs in their own `materials` object).
- The sealed `fs_system::System` runs deterministically under `Cx` to its
  horizon and projects content-addressed artifacts into `fs_ledger::Ledger`
  inside one atomic transaction with `FiveExplicits`: `system-scene-source`
  (input), `system-result-json`, `system-report-html`, `system-report-json`,
  `system-package` (format-9 `EvidencePackage` carrying `Claim::estimated` only,
  round-tripped and verified by `fs_checker::check` before sealing), and a
  sealed `system-run-receipt` (`frankensim.cli.system-run-receipt.v1`) bound by
  `seal_artifact_output`. Run IDs take the form `system-<receipt-hash>`.
- `<run>.report.html`, `<run>.report.json`, and `<run>.fspkg` are exported next
  to `<ledger.db>` via `write_retained` (idempotent on identical bytes; refuses
  without overwriting differing files).
- `frankensim [--json] report system-<hash> <ledger.db>`,
  `frankensim [--json] package system-<hash> <ledger.db>`, and
  `frankensim [--json] compare system-<left> system-<right> <ledger.db>` verify
  the sealed receipt, lineage edges, and package Merkle root from the ledger
  without replaying physics.
- `run` prints the end state and then the sampled values that went outside the span of
  their first and last sample by more than a hundredth of their range, each with its
  lowest and highest sample and their times (at most 16 in text). JSON has the number of
  samples as `samples` and all rows as `between`. A peak between two samples is not seen; without
  `sample_every` (`sample_every_s` in v0) only the end is known, and the text says so. The text of
  `system` has the same rows.
- No claim: every claim in `system-package` retains `Estimated` authority and
  carries the scene's own `no_claim` scope; structural checker verification
  confirms package integrity only, not physical validation. End-to-end tests
  live in `tests/system_ledger.rs`.

## Adaptive assembly transients

A time plan may replace :dt with all of :dt-initial, :dt-min, :dt-max,
:relative-tol and :order. The three step bounds have time dimensions; the
relative tolerance is in (0, 1), and the declared method order is 1..=32.
The same plan is admitted from s-expressions and their canonical JSON form.

The generic assembly runner binds every lowered component to an explicit
state metric before starting. It covers scalar storage, both coordinates of
lumped Motion, vector state, closed/native gas volume, temperature, mass and
composition, GasContents and its carried masses, sampled-controller memory
and held output, and source-work increments. Stateless elements and exact
signal clocks add no physical coordinate. A state type without a complete
mapping refuses by component name; it is never silently dropped from the
norm. Uniform-step acoustic microphone decimation still requires fixed
stepping.

Each coordinate contributes its coarse/refined difference divided by the
maximum magnitude of its initial, coarse and refined values, then by the
authored relative tolerance. An all-zero coordinate contributes zero; an
empty or nonfinite norm refuses. Source accounts compare the interval's
energy increments so a large historical total cannot hide current error.
No unit-dependent absolute floor is invented. Relative-only control can
require very small steps near a zero crossing. The kernel applies the
Richardson divisor once; the authored order must actually hold for the
selected components, sampled inputs and nonsmooth events. The result is a
local estimate, not a certified global trajectory or QoI error bound.

The full comparison interval respects the authored maximum and the next
declared output time or final horizon. A shorter output/horizon remainder
may be below the normal minimum; an inaccurate interval still refuses when
it cannot be resolved. Kernel source/controller events continue to shorten
trials through the ordinary component driver. Rejected and cancelled trials
restore state, source accounts, clock, warm starts and ledger. The run's
200,000-step guard counts the two retained kernel steps per accepted
adaptive interval. The Run operation records assembly.adaptive.intervals,
assembly.adaptive.attempts, assembly.adaptive.trial_steps and
assembly.adaptive.max_error_norm metrics; discarded trial work contributes
only to work counters, never the physical ledger.

Thermocouple and field probes read retained values at their own absolute
sample ticks. Distinct rates need not be integer multiples; floating-point
coincidences such as the 20 Hz and 30 Hz ticks at 0.3 s share a retained
endpoint. Probe values are not interpolated. An off-grid final horizon
remains in the run trace without becoming an extra regular probe sample.
Timing probes continue to observe crossings on the accepted trace.

A QoI step-halving comparison bisects every actual retained nominal
interval, retaining its midpoint and endpoint, even when adaptivity already
selected a step smaller than half the authored initial step. It also
applies the half-initial-step cap. The comparison retains the same requested
probe ticks and remains an Estimated discretization term. Unrepresentable
midpoints or exhausted refinement budgets produce a named unknown term.

Focused regressions in tests/assembly_run.rs exercise exact heated-body
trajectories, source events, nonmultiple horizons, mixed output rates,
analytic oscillator convergence and the refinement comparison. The helper
unit tests cover unit rescaling, zero/nonfinite coordinates and genuine
refinement of a nonuniform grid.

## Schema introspection (`--help-schema`) and preflight refusal seam (`0vyf4.16`)

`frankensim [--json] --help-schema [<module>]` exposes the single-source-of-truth
`fs_session::ActionableSchema` introspection surface (`preflight_cli`):

- Without `<module>`, prints the sorted list of built-in schema modules
  (`governor`, `preflight`, `step-driver`) on stdout (`exit::SUCCESS`).
- With `<module>`, emits parameter names, types, units, inclusive bounds,
  defaults, and one copy-pasteable minimal example derived directly from code
  constants (`RULE_1_1_MAX_HOST_BYTES`, `RULE_1_1_MAX_THREADS`,
  `RULE_1_1_MAX_WALL_S`, `MAX_LEDGER_SCOPE_BYTES`,
  `DEFAULT_MAX_OVERFLOW_RETRIES`) on stdout (`exit::SUCCESS`, empty stderr).
- Unknown `<module>` values exit with `exit::USAGE`, empty stdout, and a
  deterministic `ActionableRefusal` on stderr suggesting the closest valid
  module name via pure-Rust Damerau–Levenshtein distance.
- `preflight_cli::render_actionable_refusal` and
  `preflight_cli::run_preflight_check` format structured preflight admissions
  and `RULE 1.1` / address-space refusals (`exit::BUDGET`) matching `--json`
  single-line discipline without introducing any new frozen interchange schema
  per `docs/SCHEMA_POLICY.md`.
- No claim: `--help-schema` and `run_preflight_check` surface code-owned
  parameter metadata and host admission estimates; they do not enforce OS
  kernel cgroups or establish physical validity.

## GoodhartGuard Anti-Goodhart Escalation on Assembly Design Studies (bead frankensim-extreal-program-f85xj.6.14.3)

- `study_assembly::goodhart` (`#![forbid(unsafe_code)]`) wires `fs_opt::GoodhartGuard`
  onto every assembly design study outcome (`DesignRunOutcome::goodhart`), emitting
  a deterministic `"goodhart_guard"` object in both the study receipt and JSON
  report, an escaped `Goodhart Guard (Anti-Goodhart Escalation)` section in the
  HTML report, and `goodhart=<status>` in the format-9 `EvidencePackage` claim.
- `rung-k+1` checks constraint feasibility, conservative 8-term requirement
  verdicts, and the anti-Goodhart dominance rule (`discretization + model-form`
  half-width exceeding claimed objective improvement vetoes and demotes evidence
  with `escalation_required = true`).
- `delta-perturbation` executes bounded deterministic box-clamped `±delta`
  (`1e-3` span) robustness probes via `LiveStudyEvaluator` without inflating
  optimizer `evals_used` or exceeding declared evaluation/wall budgets.
- Unregistered `cross-representation` and `estimator-independence` steps remain
  honestly `not-performed`, keeping single-representation design optima at most
  `provisional` (never falsely `cleared`).

## Lossless `.fsim` Input & `--emit-fsim` Lowering on `cooling-cht` and `kitchen-run`

- `workflow_fsim_lowering` is exported publicly on `fs-cli` and wired directly
  into both `frankensim cooling-cht <scene.json|scene.fsim> [--emit-fsim <out.fsim>]`
  and `frankensim kitchen-run <request.json|request.fsim> <out_dir> [--emit-fsim <out.fsim>]`.
- Lowered `.fsim` inputs are lifted through `lift_fsim_to_json` with fail-closed
  schema verification (`cooling-cht-fsim-schema` / `kitchen-run-fsim-schema`) and
  BLAKE3 payload digest verification (`lifting-digest-mismatch`).
- `--emit-fsim` writes canonical lowered `.fsim` S-expression IR via
  `report::write_retained` (idempotent on identical bytes, refuses differing conflicts).

## How long a kitchen command takes, and `--time-limit` (`3gc12.29.79`)

`kitchen-run` and `kitchen-whatif` spend their time in appliance days: one
appliance, one day type, stepped through the day. One command computes each
appliance day once. An option of `kitchen-whatif` runs again only the appliances
its changes touch, and `demand-shave` shares the fitted appliances between its two
months. The answers are the same bytes as when every day is computed again.

A command longer than 10 s says on stderr how long it will take in all, then how
many appliance days are done and how long is left. On a terminal that line is
rewritten; elsewhere there is a line at most every 10 s and about twenty in all.
The pace is that of the days already run on this machine. A day of a kind of
appliance that has not run yet is counted at the average pace of the others, so an
estimate can move when a new kind starts. Nothing is written about a shorter
command, and none of it goes to stdout or into a file.

`--time-limit <seconds>` stops before an appliance day that would end past the
limit. The day that is running is not cut off, so a command can overrun by the
error of that one prediction. A stopped command exits 6 with `status=partial`:

- `kitchen-run` writes what needs no operating month (layout, circuits, gas, hoods
  and the rest) as `frankensim.kitchen_run.partial.v1`, with the parts of
  `operation` it left out in `not_run`.
- `kitchen-whatif` writes the options it finished against the unchanged kitchen as
  `frankensim.kitchen_whatif.partial.v1`, with the others in `not_run` and a
  banner on the page. Stopped before the unchanged kitchen is done, it writes
  nothing and says how long the whole command needs.

A partial result has its own schema name, so no command that reads a full one takes
it, and it is never sealed in a ledger.

No claim: the estimate is not a guarantee. The limit covers appliance days alone;
reading the request, the static screens and writing the files come on top.

Tests: `live::` (the estimate against a clock held by the test, the lines on a
terminal and elsewhere, the limit), `kitchen_ops::` (twin appliances run once),
`kitchen_whatif::` (an option runs only what it changes; a limit among the options),
`tests/kitchen_run.rs` (the program stopped by its limit, and the ignored
measurement `how_long_three_sizes_of_kitchen_take`).

## Kitchen advice from the operator's own numbers (`kitchen-capex`, `3gc12.29.38`)

`demand-shave` and `capex-audit` read the operator's own files and refuse a
field that nothing reads. Every number in their answers comes from `kitchen-run`
on those files; neither has a kitchen, a tariff or a price of its own.

```sh
frankensim kitchen-capex demand-shave crates/fs-cli/tests/kitchen_capex/quick_service_day.json results
frankensim kitchen-capex capex-audit crates/fs-cli/tests/kitchen_capex/purchase.json results
```

`demand-shave <kitchen.json>` takes a `kitchen-run` request with
`operation.schedule` and `operation.startup` (`day_type`, `staff_arrive_s`, and in
`ready_by` the time each appliance must be hot). It runs the month twice, with the
switch-on times in the schedule and with those of the start-up card, and compares
the two bills (`demand_shaver_report.json`, `frankensim.kitchen_switch_on.v1`).
`advice` is:

- `change`: the new times cost less and the month's highest 15 minutes do not
  rise. Only here is `peak_cut_percent` given.
- `keep`: no such times were found. The savings are 0 and the times are the
  operator's own.
- `too-late`: an appliance is not hot when it must be. The change in the bill is
  given, and it is not called a saving.

Every command that reads `operation.schedule` or `operation.tariff` refuses, by
name, a field it does not use in the schedule, a day type, an appliance's day,
the tariff or a price period: a misspelt optional field would otherwise be left
out of the bill without a word. Day types may total at most 31 days per month.

The shared kitchen reader also checks the request, `operation`, the global
and per-fixture `burner_emissions` settings and the assembly objects.
With a schedule, hobs come from `operation.schedule.models`. A standalone
burner estimate can instead use `operation.models` for its gas hobs.
Supplying both maps is an error. Misspelt hob or pot fields and non-text
fuel or burner names are refused before an estimate is produced.
`si_parameters` remains an open table. A rated gas burner without a
`gas_header_id` contributes to no line. The report names each such burner
in `gas_fixtures_without_header` and flags it with `GAS_FIXTURE_WITHOUT_HEADER`.
The list is absent when every rated burner has a gas line.
Each fixture declares one rating. The native request reader refuses a
positive gas burner rating on an electrical circuit or a positive non-gas
rating on a gas header. A separate auxiliary load needs its own rating.

The assembly rejects duplicate IDs within each list, nonpositive appliance
dimensions or vessel wall thickness, reversed hood corners, negative exhaust,
makeup air fractions outside 0–1.2, and invalid cold-room and carrier inputs.
Walk-in setpoints and initial carrier temperatures must exceed 200 K.
`kitchen-motion` rejects negative masses, sizes, durations and rates. Numeric
defaults apply only when the field is absent. The motion, checkup, delivery,
optimizer, cold-room log and rush menu readers also check their field names.

Without a schedule or a start-up card it refuses. Without a tariff the money is
`null`. Typed duties stay where the schedule puts them and are listed in
`left_as_scheduled`. With a tariff the start-up card looks for the times with the
lowest demand and energy charges for the month, and stops when moving no one
appliance by 15, 5, 2 or 1 minutes lowers them (moving two at once is not
tried); a gas demand charge is in both bills but does not steer the
search.

`capex-audit <purchase.json>` takes a `frankensim.kitchen_purchase.v1` file:
`kitchen` (a `kitchen-run` request with a schedule and a tariff), `changes` (a
`kitchen-whatif` change set), optionally `tickets` with `routes` as for
`kitchen-rush`, `horizon_months`, and `prices`, one entry per option by name:
`price`, and optionally `extra_cost_per_month` (repairs, lease, supplies; it may be
negative) and `life_months`. Paths are relative to the file. For each option
`capex_audit_report.json` (`frankensim.kitchen_purchase_audit.v1`) gives the bill
after it, the saving a month, `payback_months` (`null` when it never pays back),
what is left after the shorter of the horizon and its life, the highest price at
which it would still pay (`worth_at_most`), the covers an hour when tickets are
given, and the problems it brings. An option that adds an appliance the bill does
not cover is not judged. Used equipment is judged the same way: its asking price,
the months it has left, its rated power in the change set and what its condition
costs a month.

No claim: the comparison is of energy bills. More sales, less wasted food, labour,
repairs, tax and interest are not in it, except what is typed as
`extra_cost_per_month`, and the report says so. No answer is a forecast of prices
or of trade.

Four more commands work on built-in numbers: `kitchen-capex layout-atlas`,
`kitchen-opt qsr-whatif`, `kitchen-wave4 pilot-t1` and `pilot-t2`. They are not in
the usage lines, and every output says "Demonstration with built-in numbers, not
advice for your kitchen." `qsr-whatif` also writes a surrogate pack, whose format
has no field for the sentence; its files have `.demonstration.` in their names.

Tests: `tests/demand_shaver_and_capex.rs` (two kitchens and two tariffs; the bill
after the advice is typed in; every operating input changed in turn; late, missing
and unused inputs; every output of the four demonstrations).

## One command opens any file (`run <file>`, `3gc12.29.63`)

`frankensim run <file> [<ledger.db>]` reads the first clause of a `.fsim` file or
the `schema` of a JSON file, finds the command that owns it in the table of
`src/open_file.rs`, and parses that command's own line as if it had been typed.
It computes nothing, so the answer, the exit code and the run's identity are that
command's. What was filled in is said in `note:` lines on standard error, or in
added fields with `--json`.

- Without a ledger it uses `frankensim.db` in the working directory. A material
  search takes no ledger argument and follows the `discover` command above.
- `explain study-<hash> [ledger.db]` checks the sealed receipt and the stored
  report against their producing operation. It reads the wall time, the status
  and the progress in samples, evaluations or iterations. JSON keeps the receipt
  and the report under `result`. A paused seismic study has only a checkpoint
  and its report is null. No file is exported and no solve resumes. An incomplete
  study stays incomplete even when reading the ledger succeeded.
- `compare` shows changes in retained figures and stopping conditions for
  two studies of the same kind. Assembly designs retain the comparison of
  the winning choice and work saved.
- Cards an assembly names, and cards and geometry a cooling project pins by hash,
  are looked for in the file's folder, in `packs` inside it and in `packs` beside
  it (`src/beside.rs`). Cards are also sought in `materials` beside the program
  and under the working directory. Assemblies in the checkout can also use
  the example packs. Only a file the input names is taken, and each is listed.
- A short file also finds a card of a release's `catalog` folder, beside the file,
  beside the program or under the working directory, when it writes the card's
  whole name. Built-in cards and `materials` come first. For a part of such a
  name the refusal lists the cards that have it and takes none. `part --material`
  finds the catalog in the same way. It needs no material state, so a property
  table (`FSMATPK`) serves as well as a card, and its refusals list only
  materials with a density at room temperature. If the built-in cards of a name
  state no density, a built-in density card of the same material is read with
  them, and the answer names it. A word that several of these cards share, such
  as `polyethylene`, is refused with each card and its density.
- An assembly with a purely thermal part that is one steady conductance
  (`:fidelity (one-d-field 1)`) is run with `--analysis stationary` when the command
  line names no analysis: a run admits no other for that part.
- A file that needs more than itself, or that holds data and not a problem, is
  refused with what it is and the command it belongs to. An unknown or missing
  schema is refused with the nearest known kind by its fields. Nothing is written.
- A finite-element deck (`.inp`, `.bdf`, `.nas`, `.blk`, `.bulk`, and a `.dat` that
  holds `BEGIN BULK`) goes to the command its step asks for, the files it includes
  read too: `*FREQUENCY` or `SOL 103` to `frequency-deck`, `*HEAT TRANSFER` to
  `heat-deck`, and any other to `static-deck`, which names what it does not take
  (`frankensim-siec3`).
- A command line that is not one file is left as it was.
- `validate` reads kitchens as well as cooling projects (`3gc12.29.36`). It says that
  `kitchen-run` accepts the file, what would be assumed, and which circuits or gas
  supplies are over their limit; it computes nothing, and an operating schedule is
  read only when it runs. Every field that is left out is named at once, for each
  appliance, in words a cook knows with the field's own name behind them;
  `kitchen-run` refuses with the same words. For any other kind of file it names
  the command that checks it.
- Every kitchen command has an example on the help page that runs as it stands. The
  cold room's log is made up (`walk_in_cooler.made_up_log.csv`: the compressor loses
  40 % of its capacity on the tenth day), and so are the fryer's readings (drawn from
  the model for 240 V elements on 208 V, to the whole degree).

Tests: `tests/open_any_file.rs` (the owner's answer byte for byte, one file alone
in a folder solved, kept and explained, cards beside an assembly, a project
imported first, refusals, the examples on the help page) and
`every_shipped_example_is_a_known_kind` in the module.

## A part in a dozen lines (`new`, `run <short file>`, `3gc12.29.66`)

`frankensim new heatsink|slab|wall|pipe|bracket|kitchen <file>` writes a commented example.
`run` and `validate` take it as they take any other file: a file whose first word is a kind in
`KINDS` of `src/short_form.rs` is a short one.

- **What is solved is the full file.** The short one is turned into a project in its exact
  spelling, a shape and a card, written into `<name>-full` beside it, and solved there as if
  that project had been named. `written.b3` in that folder holds the checksum of each file written. A
  file there that somebody changed since is never written over: the short file is refused (exit 3) with
  that file's name, and nothing is written. `--show-full` prints the project and solves nothing. The short
  text is kept in the ledger, and the project names its BLAKE3 hash.
- **The answer stands last** in text output, after the faces and the assumptions, because a terminal
  shows the end. Under it stands the `explain` command of that run (for a bracket, `report`). Text
  leaves out the run's hashes and what it took from earlier runs; `--json` keeps them.
  For a heatsink, the run's requirements and field describe the metal. Read
  `short_file.heatsink` for the decision after the joint, finish and omitted radiation
  are considered. It gives `outcome` (satisfied, violated or indeterminate), `temperature_k`,
  `limit_k`, `required_margin_k` and `known_half_width_k`. A non-null `joint_rise_k` puts
  the temperature and limit at the source. The known width includes any stated
  `joint_half_width_k` and `surface_half_width_k`. A missing width is null, never a measured zero.
- **An error that nobody measured never decides the answer.** A built-in card without a stated error gets
  an assumed one (ten percent for the NASA tables). In a heatsink it is an input of the project; an assembly
  cannot hold it, so a slab stays `not decided`, and the answer says what it would be if the error is no
  larger than assumed, or that the limit would still be in doubt.
- **The shape** comes from sizes (base and straight fins, one closed shell cut along the same
  lines on every face) or from the reader's own closed STL file. Faces are named by side; a
  source of a stated size sits in the middle of the bottom unless its line gives a place. The output gives the area of every
  named face, and `faces.svg` shows them from above and from below.
- **Several sources** (`3gc12.29.93`) are several `heat` lines. `heat 10 W on 12 x 12 mm at 20 x 30 mm` says where the
  middle of a source is, counted from the left front corner of the base, and the output repeats it. Each becomes a heated
  face with its own watts; `insulated bottom` is what is left around them. Two that share a face, one that reaches over the
  edge, and a size beside another side than the bottom are refused with the line. With several sources the answer is for
  the metal: `joint` takes one source and is refused, because each would have a step of its own.
- **Which faces cool.** The air of a fan passes the channels and the tips of the fins; its heat
  transfer coefficient is not put on the bottom, the sides and the ends, which count as insulated.
  That is the safe side. `insulated` with some of `bottom, sides, ends` names the insulated faces,
  and `insulated none` cools every face alike; without that line the assumption comes first in the
  list, with what cooling every face alike would change. A coefficient given in `W/m2K` and a
  part read from an STL file cool every face where no heat enters.
- **A stated coefficient** (`air 20 C, 25 W/m2K, 10 %`, `3gc12.29.97`) may say how far off it is, above 0 and below 100 %.
  It becomes `:coefficient-error` in the project, the part is solved again at both ends, and the answer can be yes or no.
  Without it the answer stays `not decided`, and the list of assumptions says so. A share beside `fan` or `still` is
  refused, because their laws bring their own. No claim: the share is the reader's, and nothing checks it.
- **Nothing is taken silently.** The short heatsink, slab, bracket and kitchen readers check
  the labels and number of values in a setting. For example, a bracket accepts
  `material 70 GPa, poisson 0.3` for Young's modulus and the Poisson ratio. A shear modulus
  in GPa cannot replace Young's modulus. Material cards can still be given by name.
  A named heatsink material can carry one conductivity tolerance after a comma.
  The other readers refuse a percentage after a card name. A bracket load needs
  `over` or `on` for a loaded width. In a kitchen, the bill identifies missing
  power shares and varies only those assumptions, keeping the entered shares fixed.
  What no line says is listed with the value taken, its source,
  the line that would change it, and its worth: a row of the run's own uncertainty budget, or
  the change in the answer when the project is solved again with half and twice the value. Those
  solves use one mesh throughout. A Reynolds number from 2300 to 3000, a name that fits several
  cards and a card that does not cover the run's temperatures are refused with the choices.
  Each line has the words it understands: any other word, and a second value for the same thing, is refused with the
  line's number instead of being passed over. Only names are free: a material, a surface, an appliance, a file.
  Where a card ends inside the run's temperatures, its value at that end is offered as a line with a
  number of the reader's own; how far off that may be is for the reader to say, and nothing is extrapolated without it.
- **Materials.** Fifty-four cards come with the program: aluminium 6061-T6, 2024-T3 and 7075-T6, cast aluminium
  A356-T6, 356-T6, 319-T7 and 206-T6 (one composition and heat treatment each, from 25 C up), pure
  aluminium, pure copper, brass 70/30 and 85/15, magnesium AZ31B, titanium Ti-6Al-4V, mild steel, stainless 303, 304, 316,
  321, 347, 410 and 430 and
  the expanded polystyrene of NIST SRM 1453, the light glass wool of NBS SRM 1451, and dry and damp plywood, corkboard, mineral wool, wood fiberboard and natural
  rubber, each a line through measurements in NIST SRD 81, Douglas fir, southern pine, white pine, spruce, western red
  cedar, red oak and sugar maple across the grain at 12 percent moisture content, from the Wood Handbook, acrylic, rigid PVC, polypropylene, low-density
  polyethylene, PTFE, nylon 6, acetal, PET and unfilled epoxy, each one sample or curve, window glass, the average of
  eleven float glasses, borosilicate glass and fused
  quartz, the curves of NSRDS-NBS 8, and pure silver, gold, tungsten, zinc, tin and lead, the curves of Ho,
  Powell and Liley (1972). The search also includes cards beside the short file and
  in both `materials` folders. A condition that a card gives only one value of (solid, or no pressure stated) is
  written into the full file as `:query-at` and listed with the assumptions. A condition with a
  range is the reader's: `with bulk-density 41 kg/m3`. Without that line the file is refused with
  the condition's name and range.
- **How far off a card's conductivity may be.** The built-in cards have a share of their own, with its source. For any
  other card it is what the card states: a half-width, taken twice where the card gives it with less than 90 percent
  confidence. Only a card that states nothing gets the 10 percent the short form assumes, and the answer says which of
  these it was. A percentage on the `material` line comes before all of them.
- **The temperatures a heatsink's card is asked for** go beyond the run's own, as far as one claim of the card holds: up,
  so that a part far over its limit is told by how much, and down, at most as far below the coldest air as the limit is
  above it, because a coarse mesh can put a strongly cooled corner a little below the air. No claim: a card that starts
  just at the air's temperature; there such a corner still ends the run.
- **A material without a card** is given by its conductivity: `material brick, 0.72 W/(m K), 10 %`, of which
  only the number is needed. It becomes a card in the `<name>-full` folder that holds the number at every
  temperature of the run. The card names the line as its source, its claim points at no observation, and it
  states no uncertainty. The share is the reader's, or 10 % by assumption; as with a built-in card it is an input
  of a heatsink's project and leaves a slab `not decided`, with what would follow if it holds. No claim: how the
  conductivity changes with temperature, which the share has to cover.
- **A part of one's own** (`shape part.stl, mm`; the units are mm, cm, m and in) takes the place of base and fins. The
  solver works in metres, so a file in another unit is written again in metres beside the full project, with every digit
  of the original, and the boxes that pick its faces are in metres too. What the output says stays in the reader's unit.
  No claim: a file whose stated unit is wrong; the areas of its faces in the output show that.
  `shape part.step` takes one solid from a STEP file, in the unit the file states (`3gc12.29.122`). Its round faces are
  meshed within a thousandth of its size (`src/step_part.rs`), the study gets the facets as an STL file in metres, and
  the distance reached is added to `surface-offset-m`. A file with several solids is refused, because it does not say
  what lies between them.
- **The joint between a source and the metal** is one line: `joint 75 um, 1.3 W/(m K), 30 %`, `joint 0.7 cm2K/W, 30 %`
  or, from a data sheet, `joint 0.4 K/W, 10 %`. The heat enters evenly over its face, so the source is hotter than the metal
  under it by the same step everywhere, watts times resistance over area. The limit of the `keep` line then holds for the
  source: the project gets that limit less the step and names it, and the answer gives both temperatures. `explain` and
  `report` speak of the metal. The share is an error of the answer, added to those of the run, and can turn a yes or a no
  into `not decided`. Without a share the answer stays `not decided` and says what would follow if the joint were twice as
  bad. A thickness and a conductivity say nothing about the two faces of a layer; the output says what those of five
  measured greases (NREL/CP-5400-68014) would add. Without the line the answer is for the metal, and the output says what
  75 um of those greases would add. No claim: heat that enters unevenly, spreading inside the chip, a paste that dries out
  or is pumped away.
- **The air of a fan between the fins** (`frankensim-kxrwi`) gets the law of Muzychka and Yovanovich for a rectangular channel
  that the air enters at one speed and one temperature (`convection.rectangular-duct-laminar-cwt-combined-entry`, up to
  Reynolds number 2300). The project states the shape of the passage beside the card,
  `:correlation (rectangular-channel :card "…" :aspect-ratio 0.165)`: the short side over the long one. Until then the law
  was the one for a round pipe with developed flow. On the plate fins that Pires-Fonseca and co-workers measured (2024, gaps of
  1.86 mm, fins 11.3 mm high, Reynolds numbers 820 to 2000) that law gives a thermal resistance 16 to 24 % too high, more
  than the 15 % its card allows; the new one is 3 to 6 % too high. The card allows 20 %: the authors state 15 %, but against
  Shah and London's numbers for a channel twice as high as wide it is up to 18 % high, which is the unsafe side. The test
  `the_combined_entry_relation_meets_a_measured_heatsink_and_the_round_pipe_does_not` of fs-convection holds the comparison.
  A slot slimmer than 1:100 counts as 1:100, where the law is within 6 % of the one between endless plates.
  A `channel` line gives three sizes and no shape, so a part of one's own keeps the law of the round pipe, and the output
  says so. No claim: Reynolds numbers of 2300 to 3000, air that passes above or beside the fins, fins that are cut or wavy.
- **Still air** (`air 20 C, still`) is the project's own `natural-convection` boundary with the law of one upright plate
  (`convection.churchill-chu-vertical-plate`, 20 % by its card) on every cooled face, over the length of the base: the part
  stands upright with its fins running up and down. The coefficient follows from the solved mean wall temperature. Fins
  that stand close together get less than one plate does. Before the solve, the mean temperature follows from the watts and
  the cooled area, and at that temperature the relation of Tari and Mehrtash for whole finned plates (2013, eqs. 25 and 28)
  is held against the law. At 80 % of it or more the law stands, and the output states the share. Below that the project
  gets a coefficient instead, the same on every cooled face, from two published laws, each at the mean rise at which the
  part loses its heat by it. One is that relation. The other is Elenbaas' law for parallel plates (1942) between the fins,
  with the law of one upright plate on all faces outside them. What is taken reaches from 20 % below the lower to 20 % above
  the higher: the project holds the middle and half the width as `:coefficient-error`, so a yes holds at the lower end and a
  no at the higher. The output names both laws, their numbers and the range. The 20 % is what the card of one upright plate
  allows, carried over as an allowance: nobody measured either law for the part at hand. The relation was found for fins 5
  to 25 mm high on plates 250 and 340 mm high; between the fins of 87 ordinary heatsinks 40 to 100 mm high the law of
  parallel plates gives 0.49 to 1.83 times its coefficient. Measured plates 150 to 375 mm high, read from published plots:
  at the 16 points of Leung et al. (1985, 1987) where this range is taken (gaps of 3 to 10 mm), neither a yes nor a no
  would have been wrong. For the plate of Yazicioglu and Yuncu (2007) with gaps of 5.85 mm, heater watts, wall temperature
  and an estimate of what it radiates give 0.83 to 1.03 of the lower law; the convection they print is lower, and Tari and
  Mehrtash call it an underestimate. With wider gaps the law of one plate gives less than Leung et al. measured, whose heat
  is 1.14 to 1.57 times as much and may hold some radiation: a no with a `surface` line can be too strict there. Without a `surface` line radiation is left out and only
  cools. What it could take off at most, as a black box around the part would radiate, is in the output, and a "no" that it
  could turn around is "not decided". A shape from an STL file is refused, because its height and gaps are not known. No
  claim: a part that lies flat, or stands in a case or beside something warm.
- **Radiation** (`surface black anodized`, `clear anodized` or another colour, `black painted`, `white painted`, or
  `surface emissivity 0.85, 10 %`) goes with still air or a stated coefficient, and becomes the project's `radiation` clause
  on every cooled face, to walls as warm as the air. The names stand for the range that NASA RP-1121 (1984) prints for such
  samples straight off the surface at room temperature, 0.02 wider at both ends as it states, and at its lower end 6 % less
  over all directions, which is more than a smooth coating loses by Fresnel's equations. Fins see each other: the walls of
  a channel, and of the corner beside an outer fin, count as one evenly bright gray hollow, `1 / ((1 - e) / (e A) + 1 / B)`,
  where `B` is what of their light gets out by the view factors of a box. The card in the `<name>-full` folder holds the
  emissivity that gives all cooled faces together that radiation; it belongs to the one shape. Against rays traced through
  five finned plates the hollows are 0 to 2 % too bright, so the lower end is taken 2 % lower still. What the range is worth
  in the answer follows from the balance of the mean temperature, and is an error of the answer beside those of the run; a
  `room` range adds walls as cold or as warm as the room gets, because the project moves only the air. No claim: bare metal
  (give its number), metallic paint, sunlight, or a surface whose finish wears off.
- The yes or no on a heatsink comes from three meshes (`ladder`), because one mesh cannot say what
  its own error is.
- **A slab** (width, length, thickness, the temperatures of its two sides, a limit on the heat)
  becomes an assembly of one `one-d-field` part and is solved at rest (`--analysis stationary`).
  The answer is the heat through it in watts. It is the area over the thickness times the integral of
  the conductivity along the card's own straight segments. The short form samples
  the curve in 128 intervals for its representative conductivity and model
  allowance, at least 0.1 % where the range is covered. Sizes use ISO 2768-m.
  The 0.1 K tolerance at each face stays in the full assembly. Boundary
  uncertainty is unmeasured where a corner leaves the card's range. A
  user-supplied constant covers both temperatures including those tolerances.
- **A bracket** (a square plate, a load on the middle of its right side, the share of the plate that
  may stay, a limit on the bend) becomes the design study of `examples/marquee/bracket-2d.fsim`,
  which knows one square of 1 m in plane strain. The plate is in plane stress: the study gets
  `E (1 + 2 v) / (1 + v)^2` and `v / (1 + v)`, and the pressure `p = F / (b L t)` on the share `b` of
  the side `L`. The answer is the mean displacement under the load, `u = C L / (p b)` with the
  study's compliance `C` in joules per metre of thickness; it is the limit of ever finer grids where
  the study found one, otherwise that of the finest grid. The study judges no limit on the bend and nobody
  measured the error of the stiffness and of the two-dimensional model, so the output says "not
  decided" and how much is left. A receipt with a `compliance_limit` also gives the bend that no
  other shape of that much material can go below, rounded down.
- **A kitchen** (a room, appliances by name under the hood and elsewhere, opening and busy hours,
  prices, a limit on the bill) becomes a `kitchen-run` request. A name is looked up in
  `assets/kitchens/specs/equipment_dimensions.tsv`, which gives size, power and connections; a name
  that fits rows of different size or connections is refused with the list, and `at 24 kW` replaces
  the table's power. The two rows stand along the back (north) and the front wall from the left corner; a
  row wider than the room, two rows that meet, and a row no hood of the table covers are refused.
  Each appliance gets a circuit with the smallest standard breaker (NEC 240.6(A)) it loads to at most
  80 %. The answer is the month's bill of `kitchen-run`: rated power times a share of it, for the
  hours of the file, metered in quarters of an hour. Refrigeration runs day and night, on closed days
  too. The share is the file's (`runs 25 %, busy 60 %, cold 40 %`) or an assumption that is tried at
  half and twice its value; it is never computed, so the output says "not decided".

Assumed values that are not measurements of the reader's part: the pressure of a fan without one
(a data sheet of another 40 mm fan), the leak past the channels (one seventh of their opening, as
in `examples/heatsink-fan`), the straight fan curve, and the perfect contact with the source where no `joint` line stands. The
conductivity of the built-in 6061-T6 card is read from MIL-HDBK-5J Figure 3.6.2.0, that of pure
aluminum and pure copper from NASA tables. None of them states an uncertainty; each is
taken 10 % wide, which for 6061-T6 reaches the 167 W/(m K) of many data sheets. Mild steel is NIST's
curve for structural steel, taken 20 % wide as NIST says for an unknown composition. Stainless 303,
304, 321, 347, 410 and 430 are the curves of Ho and Chu (1977). They are taken as wide as the authors say, 5 %
and for 410 12 %, with two exceptions: 304, which answers to 304L too, is taken 15 % wide to reach the lower values
that Argonne gives for 304L, and 430, stated to 7 %, is taken 15 % wide to reach a producer's 25 W/(m K). Stainless 316 was
measured for NASA to 5 % (CR-54151) and is taken 12 % wide, which reaches NIST's curve for 316 up to 300 K, 11 %
higher, and what NIST measured on 316L from 500 K; the same card answers to 316L. 2024-T3, 7075-T6,
AZ31B and Ti-6Al-4V are read from the same handbook's figures and taken 10 % wide, AZ31B 30 % wide because
several suppliers state 96 W/(m K) where the handbook draws 76. The two brasses carry the 10 % that Ho and
others state (1978); they hold no lead, so free-cutting brass is not among them. The 7075 curve starts at 22.9 C, so a run
with colder air is refused with the card's range. A condition
in the `with` line that the chosen card does not have is refused, with the advice to take it out. No claim: radiation with a
fan or of a shape from a file, pulses, fins that are not straight,
or a duct's own friction, whose size is stated. For a slab: the air at its sides (the output says
how much less heat passes if the temperatures are those of the air), heat through its edges,
several layers, or a slab that is still warming up. For a bracket: strength, buckling, twisting,
bolts, its own weight, a load elsewhere or in another direction, and a plate that is not square.
For a kitchen: what the food takes (the appliance models of `kitchen-run` need the food and the full
file), hood fan, make-up air, hot water, light and air conditioning, prices that change with the
hour, and clearances of a building or fire code other than the hood's overhang.

Checked: the short form of `examples/heatsink-fan/heatsink-fan.fsim`, which cools every face
(`insulated none`), has the shipped shape byte for byte and the shipped answer (301.9957 K); that of `heatsink-fan-chip.fsim` has the shipped
triangles but for 16 without an area; that of `srm1453_slab.fsim` has the shipped heat (3.1221 W).
The air speed stated in the assumptions is that of the solver's receipt. Tests: `src/short_form/*` and `tests/short_form.rs`.
A bracket's bend is that of ever finer grids when the study's receipt has them. Otherwise it is that of the study's own
grid, the mesh is named among the errors that nobody measured, and the line says that a coarse grid makes a shape too
stiff. What the card states about its modulus and its Poisson ratio counts among the known errors, as shares of the
bend and of its mesh error: `e / (1 - e)` for a modulus up to `e` off, `d / (1 - v)` for a Poisson ratio up to `d` off.
What the card does not state is named among the errors that nobody measured. A finished run whose report does not hold the number
that was asked for says so in place of the answer.

## Steady heat through walls and pipes (`3gc12.29.100`, `3gc12.29.105`)

`frankensim new wall house.txt` and `frankensim new pipe line.txt` write editable
examples. List layers from inside to outside. Put a `studs` line after the layer
it crosses. Choose a width and spacing or a fraction of the wall. Only one
flat layer may have studs. Its face temperatures are spatial averages, so a
limit on that wall can apply only to heat.

`run` expands either file into `frankensim.layers.v1` plus a drawing in the
adjacent `-full` folder. Expansion, including `--show-full` and short-file
validation, evaluates the stack to identify which part of each material curve
is used and how much each assumption matters. It saves a ledger run only when
asked to run the model. `validate` on full JSON checks the structure and input
ranges without solving. `frankensim layers examples/layers/brick-wall.json`
accepts the same JSON directly. Add `--ledger <file>` to keep that run.

The flat shape uses area in m². A pipe uses length and inner diameter in m.
Each layer specifies thickness in m and conductivity in W/(m K), either a
constant or ordered temperature and conductivity pairs. Both reservoirs
specify temperatures in K and film resistances in m² K/W. Zero resistance
fixes the surface temperature. Contact resistances use the same units and
default to zero. The full file treats these contacts as exact inputs.

`fs_conduction::layered` computes heat flow and both temperatures of every
layer. `frankensim.layers-result.v1` gives the direction, heat magnitude and
transmittance per m² of wall or per m of pipe. `keep` compares `heat` in W or
`inner-face` or `outer-face` in K with `at_most` or `at_least`. Temperature
errors are absolute. Other input errors are fractions. Omitted errors keep
the decision indeterminate. A nominal estimate can hold a material at the
last value on its card outside the stated range. The short file labels the
extension and leaves its conductivity error open.

The budget includes the solver residual, individual effects and joint changes
by kind. For a stud wall it includes half the separation of the parallel path
and isothermal planes calculations about their midpoint. These are limits
for constant conductivities and estimates for varying conductivities.
`joint-variation` adds any remaining width needed by separate resistance bounds
for pipes, possible heat reversal and studs. This is a steady conduction
estimate. It excludes moisture, air leakage, corners, thermal mass, framing
beyond the stated fraction and compliance with any construction standard.

## Natural frequencies from a measurement (`modes <responses.csv> [<expected.csv>]`, `3gc12.29.106`)

`frankensim run <responses.csv> [<expected.csv>]` forwards measured
frequency responses to `modes`. The optional second CSV supplies a
comparison. A standalone table of expected frequencies needs measured
responses before it can be used. `fs_modalid::survey` selects the model
order from the responses alone.

Start the table with `frequency_hz` followed by `<point>_re,<point>_im`
for each channel. Use the same units across channels. Lines beginning
with `#` are comments. The reader skips zero frequency, selects the band
with `--from` and `--to` and rejects invalid numeric or mismatched channel
columns. When `FrfData::mean_delay` is negative the command changes the
sign of each imaginary component and reports the phase convention.
A signal-to-noise ratio below 10 stops the fit with exit code 4.

The result gives frequency, damping and spread for each accepted mode.
It identifies rejected poles, sensitivity to removing them, and the
residual misfit. It flags narrow resonances and early termination.
`frankensim.modes-result.v1` JSON also includes the mode shapes.

For comparison, put one mode per row with `frequency_hz` and optionally
a real shape value for every measured point. Extra shape columns are
ignored. With multiple points and shapes, pairing requires a modal
assurance criterion of at least 0.7. Without shapes or with one point
the frequency threshold is 84.5 cents (about 5%). The command counts
expected modes outside the selected band separately.

Spread is half the difference between the fits to even and odd frequency
lines. It measures sensitivity to sampling and has no confidence level.
Calibration errors shared by both subsets can pass unnoticed. Coincident
modes appear as one. The selection thresholds were fitted to the aluminium
plate in `examples/modes/`. See `fs-modalid/CONTRACT.md` for the calibration
limits. Time histories and UFF files are outside this reader's scope.

`src/modes_command.rs` tests both phase conventions on synthetic data
(G1), comparisons with and without shapes, malformed tables and the
measured plate against thin-plate theory (G2).

## The first questions about a CAD part (`part <file>`, `3gc12.29.120`)

`part <file.step>` or `part <file.stl> --unit <um|mm|cm|m|inch>` reports the
size, the bodies and cavities, volume, surface, balance point and thinnest
wall of a closed part. `--material <card>` or `--density <value>` adds its
weight and its moments of inertia about the balance point, along the axes of
the file. `frankensim run <file>` is the same command. Nothing is kept in a
ledger.

A file that begins with `ISO-10303-21` is read as STEP (`3gc12.29.122`).
`src/step_part.rs` meshes every solid with `fs_io::step_brep` and refines until
the distance bound times the area of the round facets is at most 0.1 % of the
volume, or until a limit of the reader ends it. The answer states the distance
and the share that were reached; the share is a first-order bound. The file
gives the unit, and a different `--unit` is refused. Loose surfaces are left
out. What `fs-io` refuses is refused here with the number of the face or
entity (`cli-part-read`): solids of another kind than `MANIFOLD_SOLID_BREP`
and `BREP_WITH_VOIDS`, mapped items that place a part, and assemblies whose
places are not clear.

The solids of an assembly stand where it puts them (`3gc12.29.140`). Each different
solid is meshed once; the volume, its bound and the facet limit count every place.
The answer names the products that hold solids, each with the number of its places
(`parts` in the JSON). `--only <name>` reads one of them, without the others and
where it stands first; an STL file has no names, so the option is refused there.

The numbers belong to these facets, or to those of the STL file.
`fs_query::MeshMoments` integrates over them, and
`fs_rep_mesh::Bvh` follows a ray from the middle of every facet through the
body it belongs to, with that body's own cavities. Bodies that touch or overlap
do not end each other's rays. The thinnest wall is the shortest of these rays
that ends at a face parallel to its own within 25 degrees; a wall may be thinner
between them. A shorter ray to a face at a larger angle is named by itself, with the
angle: beside an edge where two faces meet it says how fine the facets are. `--wall <length>` counts the facets behind which the wall is
thinner than that, and gives their share of the surface.

- An STL file states no unit. Without `--unit` the command refuses
  (`cli-part-unit`) and shows the span of the file's own numbers.
- A surface is closed when every edge is used as often one way as the other.
  Otherwise there is no volume and no weight (`cli-part-open`); the refusal
  counts the open edges and gives the ends of the first. A body that faces
  the other way than the rest and lies outside them, and a facet that is in
  the file twice, are refused too: the weight would be wrong.
- If all facets face inward they are read turned around, and the answer says
  so. Where two bodies overlap, the volume counts twice, and the answer says
  that too. A surface that cuts through itself is not noticed.
- A card's density is the one published for 293.15 K, or for a temperature
  within 10 K of it. The weight's range is
  the range the source allows for, by its uncertainty and by the spread from
  part to part. A name with several densities, or with none, is refused
  (`cli-part-material`).

JSON is `frankensim.part-result.v1`. Lengths are in the unit of the file;
`volume_m3`, `surface_m2`, `mass_kg` and `inertia_kg_m2` are in SI units.
`src/part_command.rs` tests a box against its closed forms (G1), a turned
part, a part in two units and a hollow one (G3), three supplier parts as STEP
files against their makers' STL files (G2), and the refusals.

### What it does when it is held (`--hold …`, `3gc12.29.137`)

`--frequencies <1 to 20>` asks for the lowest natural frequencies, `--load`
for the movement and the stress under a load, and
`--hold` says what does not move: every flat face in the planes it names
(`z=min`, `x=max`, `x=12`, several with commas; a bare number is in the unit
of the file), or `nothing`. There is no default for it. A plane without a
flat face in it is refused (`cli-part-hold`), with the places of the largest
faces across that axis. Density, Young's modulus and Poisson ratio come from
the card, or from `--density`, `--young` and `--poisson`. A card that lacks
one, and several cards that disagree, are refused (`cli-part-material`).
`--poisson` alone stands for the ratio of the card, which may have none; the
answer says so. Two values of a card that agree in four digits are one.

`src/part_command/solid.rs` meshes the solid between the facets with
`fs-mesh` at a chosen distance between points, raises it to ten-node
tetrahedra and assembles stiffness and consistent mass with `fs-solid`.
Both questions use the same two meshes. For the frequencies
(`vibration.rs`) `fs_modal::slice_window` finds the modes and compares their number with the
count from the signs of a factorization, so none is passed over; a search that
finds fewer is refused, not shown. A part that nothing holds has to have
exactly six motions without bending below its first frequency.

- The weight and the volume need fine facets, a mesh of tetrahedra does not.
  A STEP part with more than 2,000 facets is laid out again for the mesh
  (`step_part::read_coarse`): with the first tolerance of the reader or 3 or
  10 times that, the finest of them that stays under 2,000, and at least 12
  facets round a circle. If the mesher refuses those, the next coarser ones are
  tried before the part is refused. No hole, step or fillet is left out. The answer says
  how many facets it used and how far they lie from the faces at most
  (`mesh_facets`, `mesh_facets_off_m`); the weight stays that of the fine
  ones. An STL file has only its own facets.
- A facet with its three corners on one line has no area, and no tetrahedron
  stands on it. `solid::with_area` turns it and the facet across its longest
  side into two that meet at its middle corner. The surface stays where it is.
- Every answer is computed on two meshes of the same solid, the second with
  points 1.5 times closer. On both, the frequencies lie above those of the
  solid between the facets, up to rounding. The answer states how far the
  finer mesh lowered them, and by how much it changed the farthest movement.
  That is a measure of the error of the mesh, not a bound. Above 3 % the
  answer calls its numbers rough. If the facets are
  so small that the two meshes hardly differ, it says that the error is not
  known (`mesh_error_measured` in the JSON).
- Each mode gives the point that moves most, the direction, and the share of
  the mass that shaking the held faces along x, y and z sets in motion.
- The range of the frequencies follows from the ranges that the card states
  for modulus and density, by the square root of their quotient.
- No claim: damping, large motions, preload, a material that differs by
  direction, a clamp that gives, or anything fastened to the part. Facets
  replace round faces, as in the rest of this command.
- Several bodies, flat pieces of surface, and parts whose mesh would need more
  than 100,000 nodes, or more than 2e11 multiplications in one factorization,
  are refused (`cli-part-solid`).

`--load "200 N along -z on x=max"` spreads a force evenly over the flat faces
in a plane, along an axis of the file; `weight along -z` is the weight of the
part itself. Several stand together with `;` and act at the same time. A load
on a face that is held, or in a plane without a flat face, is refused
(`cli-part-load`), and so is `--hold nothing` with a load. `load.rs` solves
one linear system on each mesh and checks its residual.

- The answer gives the farthest movement with its place and direction, and
  the largest von Mises stress. The stress is that of the elements at their
  corners, averaged over the elements around each corner by volume.
- A held face is an ideal clamp, and at its rim, as at any sharp inner edge,
  the stress of an elastic solid has no upper limit. So the largest stress
  farther from the held nodes than one point distance of the coarser mesh is
  given apart from the largest one nearer to them. A stress that the finer
  mesh changed by more than 10 % is called not settled.
- With a card, the lowest yield strength that it states at room temperature
  is divided by the largest stress found: at so many times this load the part
  yields. If that stress is not settled, the number is an upper limit and the
  answer says `or less`. It names the property and the card. Shear and
  bearing yield are left out. Without a yield strength it says that this
  load is not told.
- A movement above 5 % of the size of the part is called too far for this
  calculation.
- No claim: buckling, creep, fatigue, contact, or a load that is not even.

The tests compare a bar without sideways strain with its exact waves (c / 4 L
with one end held, where 8 / pi^2 of the mass moves, and c / 2 L free), a
slender bar with beam theory, a pulled bar and a bar that hangs under its own
weight with their closed forms, a bar bent at its end with beam theory and
with a solution by polynomials, and a held box through the whole command (G1),
the slowest bending of five free aluminium bars with the frequencies that NASA
measured (G2, `examples/measured-bars/`),
a bar with a thousand times larger one (G3), and check the refusals.

## Whether a finished part fits (`as-built <points.csv>`, `3gc12.29.107`)

`frankensim run <points.csv>` recognizes the design and measurement header
and forwards the file to `as-built`. Both paths use `fs_asbuilt::minimax`
to bound the smallest possible maximum point error over all rigid alignments.

Give each known correspondence a unique `point` name, design coordinates
such as `x_mm,y_mm,z_mm` and measured coordinates such as
`measured_x_inch,measured_y_inch,measured_z_inch`. All design axes share
one unit and all measured axes share one unit. Supported units are `um`,
`mm`, `cm`, `m` and `inch`. A planar pattern may omit both z columns. The
reader rejects unknown or repeated columns, duplicate names, malformed
coordinates and lengths that cannot be represented in the design unit.

For a common unit, use a header such as `point,x,y,measured_x,measured_y`
and give `--unit mm`. An explicit coordinate suffix must agree with that
unit. Bare distances require `--unit`. Distances with a suffix keep their
own unit, so `--tolerance 1um` is also valid for a drawing in millimetres.

`--tolerance` gives the maximum allowed distance from the target position.
For a circular or spherical tolerance zone, use half its diameter.
`--uncertainty` bounds the position error of each measured point. It
defaults to zero. Given tolerance T and uncertainty u, the decision is

- **Fits** if a single alignment places every point within T − u.
- **Does not fit** if the lower bound on the best achievable maximum
  deviation exceeds T + u.
- **Not decided** in the remaining cases.

The command also gives the least-squares result, rotation, translation and
deviations in the design axes. Text lists up to 24 points by severity for
large inputs. JSON (`frankensim.as-built-result.v1`) includes all points.
Completing the calculation returns exit code 0 for any verdict. A hint
about possible unit confusion or mirrored axes never modifies the data.

This checks only the specified correspondences at one common tolerance.
All drawing datums are free. No surface between samples is assessed.
`src/as_built_command.rs` tests a known error in two units (G1), PTB's
twice-measured plate (G2), unit and mirror diagnostics, and invalid inputs.
The PTB example fits within 0.8505 µm even though the worst least-squares
deviation is 1.186 µm. The bound tests live in `fs-asbuilt`.

When either measurement command writes a ledger, it keeps the structured
result even if the terminal shows the shorter text. `report` exports the
same JSON for either display. A decision on a point tolerance applies only
to the listed pairs. Without a tolerance the fit is not assessed. A modal
comparison sets no acceptance limit.

## Steady heat from an Abaqus or CalculiX deck (`heat-deck <deck.inp>`, `frankensim-7wkb2`)

`fs_io::parse_abaqus_inp` reads the deck, with its `*INCLUDE` files put in place as `static-deck`
does (see "Decks split across files" below). `fs_conduction::isoparametric` then finds its steady
temperature field on those elements, integrated by the rules `static-deck` uses for the same shapes
(`frankensim-h7xrc`). The command reads:

- elements of one kind: tetrahedra of 4 nodes (`DC3D4`, `C3D4`) or 10 (`DC3D10`, `C3D10`), or
  hexahedra of 8 (`DC3D8`, `C3D8`) or 20 (`DC3D20`, `C3D20`, `C3D20R`); CalculiX uses the names
  without the D for heat transfer. A `C3D20R` is integrated fully, as a `C3D20` is;
- `*SOLID SECTION`, whose material must have one constant isotropic `*CONDUCTIVITY`;
- `*BOUNDARY` on degree of freedom 11, at any node. Of two temperatures at one node the later holds,
  as in CalculiX: FreeCAD writes the nodes of an edge between a hot and a cold face in both. The
  answer names the first such node, and its JSON lists all of them in `overruled`;
- `*FILM` on an element's faces, with a film coefficient and a sink temperature;
- `*DFLUX`, on an element's faces as a flux into the part, or as `BF`, heat generated in the
  volume of any elements;
- `*CFLUX` on degree of freedom 11, heat put in at a node. Several at one node add up.

Any other card that could change the field is refused by name. That covers other elements, a
transient step or a second step, a temperature table, an orthotropic conductivity, `*RADIATE` and
`*SFILM`. The command also refuses:

- a film or flux on an inner face;
- two different films, fluxes or body fluxes on one face or element (the same one twice counts once);
- a connected piece with neither a prescribed temperature nor a film;
- an element that is flat or turned inside out at one of its points.

Output requests, mechanical properties, structural supports and loads (`*ELASTIC`, `*CLOAD`,
`*DLOAD`, `*BOUNDARY` on displacements), a thermal `*EXPANSION` and `*INITIAL CONDITIONS` cannot
change the steady field. They are named as without effect. A step's `*TEMPERATURE` prescribes
the temperatures the step solves for, so it is refused and `*BOUNDARY` on degree of freedom 11
named instead (`frankensim-extreal-program-f85xj.11.10`). A deck with a `*STATIC` or a coupled
step is refused and pointed to `static-deck`. A face with no condition is insulated, as in Abaqus.

The answer gives the extreme temperatures and their node numbers. It gives the heat through each
prescribed set, taken from the reactions of the assembled operator, and the heat through each
film, face flux, body flux and `*CFLUX`. It also gives the energy balance and the solver residual.
JSON (`frankensim.heat-deck.v2`) adds every nodal temperature. All numbers are in the deck's own
units. The linear solve aims at a relative residual of 1e-12, and one above 1e-9 is no answer.

This is FrankenSim's own solve of the deck on its elements, not the result of the program the
deck was written for. Discretization error is not estimated. `src/heat_deck.rs` tests:

- exact linear fields for a prescribed slab, a film and a surface flux (G1);
- the same film deck in millimetres (G3);
- a body flux against 362.5 at the slab's middle;
- the Abaqus face numbering, through four face areas;
- `examples/heat-deck/fin.inp` against the one-dimensional fin with a convective tip (G2, to
  1e-4) and against an independent numpy assembly (to 1e-8);
- the prescribed slab with stiffness, an expansion, an initial temperature, a clamp, a force and
  gravity added, which gives the same temperatures and names those cards, and is refused once it
  also holds a `*STATIC` step;
- a linear field exact on all five shapes of element, straight and bent, and a quadratic field
  exact on the quadratic ones (G1);
- films and face fluxes on every kind, and the faces of a hexahedron numbered as in Abaqus,
  through six face areas;
- heat put in at nodes and in only some elements;
- fifteen refusals.

## Linear static stress from an Abaqus, CalculiX or Nastran deck (`static-deck <deck.inp|deck.bdf>`, `frankensim-xsdyy`)

`fs_io::parse_abaqus_inp` reads the deck. `fs_solid::linear3` then solves one linear static
problem on its elements: `TetLinearElasticProblem` for linear tetrahedra, `QuadraticTetProblem`
for quadratic ones, `Hex8ElasticProblem` with B-bar on 2 x 2 x 2 points for linear hexahedra,
which is Abaqus's selectively reduced `C3D8`, and `HexElasticProblem` (serendipity HEX20 on
3 x 3 x 3 points) for quadratic ones (`frankensim-extreal-program-f85xj.11.9`). The command reads:

- elements of one kind: tetrahedra `C3D4` or `C3D10`, or hexahedra `C3D8`, `C3D20` or `C3D20R`.
  A `C3D20R` is integrated fully, as a `C3D20` is, which is somewhat stiffer on a coarse mesh
  than Abaqus's reduced 2 x 2 x 2 rule; the answer says so in its text and in the JSON's
  `element_note`. `C3D8R` and `C3D8I` are refused by name, since without hourglass control or
  incompatible modes a brick of eight nodes is far stiffer in bending than Abaqus makes it.
  Every element must turn the way Abaqus requires (a hexahedron's first face anticlockwise seen
  from its fifth corner), and an inside-out or flat one is refused by number;
- `*SOLID SECTION`, whose material must have one constant isotropic `*ELASTIC`. A `*DENSITY`
  is needed only for gravity;
- `*BOUNDARY` on degrees of freedom 1 to 3, with or without a displacement, and the types
  `ENCASTRE`, `PINNED`, `XSYMM`, `YSYMM` and `ZSYMM`. Solid elements have no rotations, so the
  rotations those types hold are named as without effect;
- `*CLOAD` forces on degrees of freedom 1 to 3;
- `*DLOAD` pressures `P1` to `P4` on a tetrahedron and `P1` to `P6` on a hexahedron (its faces
  S1 to S6 as Abaqus numbers them), `GRAV`, the body forces `BX`, `BY` and `BZ`, and `CENTRIF`:
  a steady rotation about an axis, given as the square of the angular speed in radians per unit
  of time, a point on the axis and its unit direction. It pulls each piece of the undeformed part
  away from the axis with density times that square times the distance. How the pull grows as the
  part stretches, and the change it makes to the stiffness, are not in a linear static step.

These loads become nodal forces by quadrature that is exact for the element's own shape
functions: a degree-5 rule on the tetrahedron and a degree-4 rule on its face, and 4 x 4 x 4
Gauss points in a hexahedron and 3 x 3 on its face. Curved quadratic elements are included. A
pressure pushes into the face, as in Abaqus. A rotation's pull grows with position, so its rule is
exact on elements with straight edges and very nearly so on curved ones.

`OP=NEW` stands where it takes nothing away, as in the one step of a deck from PrePoMax or
Abaqus/CAE (`fs-io`'s contract has the rule), and `*SECTION PRINT` is an output request.
`decks_as_prepomax_and_freecad_write_them_have_the_plain_decks_answer` holds both to the plain
deck's answer, bit for bit.

A deck as Abaqus/CAE writes it, its mesh in a `*PART` placed by `*INSTANCE`s, its sets named
through the instance and its pressures on `*SURFACE`s by `*DSLOAD`, is solved as the flat model
`fs-io` makes of it (`frankensim-extreal-program-f85xj.11.12`). An instance's translation and
rotation move its nodes, and the answer numbers nodes and elements as the model does: the first
instance keeps its part's numbers, and a later one is numbered after it. `heat-deck` and
`frequency-deck` read such decks the same way, `*SFILM` and `*DSFLUX` included.

Temperatures strain a part whose material has one constant isotropic `*EXPANSION`, its
coefficient alpha (`frankensim-extreal-program-f85xj.11.10`). A node's temperature change is the
step's `*TEMPERATURE` less its `*INITIAL CONDITIONS, TYPE=TEMPERATURE`, which is zero where the
deck gives none, as in Abaqus. A node the step gives no temperature keeps its initial one, and a
later value for a node replaces an earlier one. The change gives the free strain alpha dT along
x, y and z, and fs-solid's thermal solves, the ones an unheated deck uses with no free strain,
find the stress D (strain - free strain):

- a `C3D4` takes the mean of its corners' changes, which is exact, as its strain is constant;
- the other elements take the change their own shape functions give at each point of
  fs-solid's stiffness rule (`QuadraticThermalStrainField::AtQuadrature`: the collapsed 4 x 4 x 4
  rule of a `C3D10`, 3 x 3 x 3 points of a `C3D20` and 2 x 2 x 2 of a `C3D8`), so a change that
  varies across an element is not replaced by its mean. When no element's nodes differ, one
  state an element carries the same field.

A material without `*EXPANSION` does not expand, and the answer says so. fs-solid records a
state's temperatures in kelvin and a deck's have no unit, so each is recorded as 293.15 plus the
change, and only the strain acts. A change at or below -293.15 is refused, and so is a thermal
strain beyond 0.05. A heated part's strain energy is not half the work of its loads and
supports, as the free strain does work too, and the answer says so. Since a part free to expand
puts nothing on its supports, its unbalanced force is then also measured against the force on
supports that held it fully: E alpha dT over the largest section of the box that bounds it.

A steady `*COUPLED TEMPERATURE-DISPLACEMENT` step, which FreeCAD writes for every thermomechanical
analysis, asks for the temperatures and for the stresses they make (`frankensim-h7xrc`). The
command first finds the steady temperatures from the step's `*BOUNDARY` on degree of freedom 11,
`*FILM`, `*DFLUX` and `*CFLUX`, exactly as `heat-deck` does, and then strains the part by them less
the initial temperatures. Conductivities are constant, contact between surfaces is refused and
displacements are small, so nothing in such a deck lets the displacements change the temperatures,
and solving one after the other is the whole answer. CalculiX's steady `*UNCOUPLED
TEMPERATURE-DISPLACEMENT` asks for the same. A `*TEMPERATURE` in either step is refused, since the
step solves for it, and so is a transient step.

Any other card that could change the answer is refused by name. That covers other elements, a
second step, `NLGEOM`, a temperature table, `*PLASTIC`, moments, heat loads outside a coupled step, temperatures read
from a file (`*TEMPERATURE, FILE=`) or through a section, `OP=NEW` after a condition it would
take away, and, in a step that
changes temperatures, an expansion that is not isotropic or constant. A `*FREQUENCY` step is
refused and pointed to `frequency-deck`. The command also refuses:

- a `GRAV` direction or a `CENTRIF` axis that is not a unit vector, and a `CENTRIF` square below
  zero;
- in a Nastran deck, one node held at two displacements. In an Abaqus or CalculiX deck the later line
  holds, as in CalculiX; the answer names the first such node, and its JSON lists all of them in
  `overruled`;
- a node or element set the deck does not define;
- supports that leave the part free to move, which fs-solid reports as rigid modes.

Output requests and `*PHYSICAL CONSTANTS` are named as without effect, and so are the heat
properties of a material and, when the step changes no temperature, an expansion and the
initial temperatures.

The solve stops at a true relative residual of 1e-8, not fs-solid's default 1e-10. For a part
that bends, the internal forces are far larger than the applied ones, and rounding in `b - Ax`
then holds the residual near 1e-10. In the example cantilever the bound is 1.4e-10, and the best
double-precision answer reaches 4.4e-11. Stopped at 1e-8, Jacobi CG gives the displacements of
a dense solve to within 5e-11 there.

The answer gives:

- the largest displacement and its node;
- the largest element-mean von Mises stress, and the largest and smallest principal stresses,
  with their elements;
- the force each support puts on the part, taken from the assembled operator;
- the resultant of each load;
- the temperature change, with how many nodes it moves and its lowest and highest value;
- the balance of loads and support forces;
- the strain energy beside half the work of the loads and supports;
- the solver's iterations and residual.

JSON (`frankensim.static-deck.v1`) adds every nodal displacement and every element's mean
stress, each material's `expansion` and the `temperature_change` (`null` when nothing changes).
`heat` is `null`, or for a coupled step the whole document `heat-deck` would give, with every node's
temperature and the heat through each condition.
All numbers are in the deck's own units.

This is FrankenSim's small-displacement, linear elastic solve of the deck, not the result of the
program the deck was written for. Stresses are element means. Discretization error is not
estimated. `src/static_deck.rs` tests:

- a bar in tension, held on its three planes of symmetry, exact on linear and quadratic
  tetrahedra and hexahedra; its `C3D20R` twin gives the `C3D20` answer to the bit, with its
  note (G1);
- a quadratic bar hanging under its own weight, exact on `C3D10` and `C3D20` given its exact
  displacement on the held end (G1). Its support carries the weight on `C3D4` and `C3D8` too;
- the load rules: exactness on monomials of degree 5 and 4, the face edge-node table, and
  gravity and pressure on a curved quadratic element against its volume and closed surface. On
  hexahedra, the faces S1 to S6 of the Abaqus manual on the unit cube, and on a curved HEX20 and
  a skewed HEX8 a closed surface and the divergence theorem's volume;
- `examples/static-deck/cantilever.inp` against an independent numpy solve of the same mesh
  (tip displacement, energy and largest von Mises stress, to 1e-6), within 2.2 % of a
  Timoshenko beam (G2);
- a cantilever of four `C3D20` or `C3D8` bricks against an independent numpy solve of the same
  mesh (tip displacement and energy to 1e-6; 6 % below a Timoshenko beam, which finer meshes of
  either element approach), and the same to the bit as a Nastran deck of the same `CHEXA` (G2,
  G3);
- temperatures on all four elements (G1): a bar heated evenly, free to expand as
  alpha dT (x, y, z) without stress; the same bar held at both ends, with the stress -E alpha dT,
  the push E alpha dT A on each end and the energy E (alpha dT)^2 V / 2; and a change that rises
  linearly through it, which bends it without stress, exactly as
  alpha g (x z, y z, (z^2 - x^2 - y^2) / 2) on `C3D10` and `C3D20`, and leaves its supports
  unloaded on every element;
- a coupled step (G1): a bar warmed at one end and held at the start temperature at the other, exact
  on `C3D10` and `C3D20`, and on all four elements the answer of the static deck that names the
  same temperatures, with a pull on it too;
- only the change of temperature acting (G3): 20 to 120 degrees, 0 to 100, and 40 then 100 give
  the same answer to the bit, and an expansion and initial temperatures without a step's
  `*TEMPERATURE` give the unheated answer to the bit and are named;
- a deck in Abaqus/CAE layout (G3): the bar in tension, its mesh in a part, held through the
  instance's sets and pulled by a `*DSLOAD` on a surface of the same faces, gives the flat deck's
  answer to the bit on all four elements, and so does its gravity written with no element set
  against gravity on every element by name. Moved and turned a quarter about z by its instance,
  and clamped, its displacements, load and reaction are the clamped flat bar's turned the same
  way, to 1e-6 of the largest;
- twenty-three refusals and three request refusals.

### Nastran decks (`frankensim-extreal-program-f85xj.11.8`)

A deck whose name ends in `.bdf`, `.dat`, `.nas`, `.blk` or `.bulk` is read by
`fs_io::parse_nastran_bdf`; any other is read as Abaqus. The reader turns what the case control
selects into the conditions the Abaqus reader gives, so the solve, the load rules and the answer
are the ones above. A Nastran deck must be one subcase of `SOL 101`, of:

- `CTETRA` of 4 or 10 grid points or `CHEXA` of 8 or 20, all of one kind. A tetrahedron Nastran
  accepts turned the other way is turned by the reader, and a hexahedron mirrored; a `CHEXA` of
  20 is put in Abaqus's order. A `CHEXA` of 8 is solved as the B-bar brick above, which is not
  how Nastran integrates its own, and the answer says so;
- `PSOLID` and `MAT1` with two of E, G and NU (and RHO for gravity). A property no element names
  gives nothing a material;
- `SPC1`, `SPC` and `SPCADD` as `SPC =` selects them, and `GRID` field PS, on components 1 to 3;
- `FORCE`, `GRAV` and `PLOAD4` on `CTETRA` and `CHEXA` faces (a hexahedron's face is the one on
  which G1 and G34 are opposite corners), and `LOAD` combinations of them, as `LOAD =` selects
  them. `GRAV` accelerates by A times the length of N, which need not be a unit vector;
- temperatures (`frankensim-extreal-program-f85xj.11.11`): the `TEMP` and `TEMPD` of the set
  `TEMPERATURE(LOAD) =` selects (or `TEMP =`, `TEMPERATURE(BOTH) =`), strain each `MAT1` with an
  A by A times the change from the initial temperature: that of the set
  `TEMPERATURE(INITIAL) =` selects, or else the materials' `TREF`. They act as the Abaqus
  temperatures above do. Every grid point needs a temperature in a selected set, and when no
  `TEMPERATURE(INITIAL)` is given, every `MAT1` with an A the same `TREF`, since the solve holds
  one initial temperature per node and not one per material. A deck that breaks either is
  refused by name, and so is `TEMPERATURE(MATERIAL)`.

Titles, output requests, checks, rotations, a `MAT1` thermal expansion with no temperature load,
damping and stress limits, material axes, every set the case control does not select, an
eigenvalue request, and heat properties are named as without effect. Any other card, such as
`SOL 106`, a second subcase, a coordinate system, `MPC`, `RBE2` or `CONM2`, is refused by name,
and so are `TEMP` and `TEMPD` that no `TEMPERATURE(LOAD) =` selects. `GRAV`
becomes the load of the element's own shape functions, which is Nastran's with `PARAM,COUPMASS`
above zero; Nastran's default lumped mass spreads the same weight over the nodes otherwise.
`examples/static-deck/cantilever.bdf` is the example cantilever in small field, its coordinates
in eight columns within 3e-17 m of the Abaqus deck's. The test
`the_nastran_example_gives_the_answer_of_the_abaqus_one` holds its displacements to the Abaqus
deck's within 1e-9 of the largest (G3) and hangs it by `GRAV` with N of length two; five
refusals are tested in Nastran's words. `nastran_hexahedra_give_the_answer_of_the_abaqus_ones`
writes the brick cantilevers above as `CHEXA`, every second one mirrored, with `PLOAD4` by
opposite corners. `nastran_temperature_loads_give_the_answer_of_the_abaqus_ones` heats them too,
evenly from `TREF` by a `TEMPD` and unevenly by a `TEMP` for every grid point from a
`TEMPERATURE(INITIAL)` set that `TREF` does not override, and gets the Abaqus decks' answer to the
bit on `CHEXA` of 8 and 20 (G3), with four refusals.

### Decks split across files (`frankensim-extreal-program-f85xj.11.13`)

`static-deck`, `frequency-deck` and `heat-deck` read a deck whose lines are spread over several
files. An Abaqus `*INCLUDE, INPUT=<file>` line, or a Nastran `INCLUDE '<file>'` (or `INCLUDE
<file>`) whose quoted name may run on over several lines, is replaced by the lines of the file
it names before the deck is read. Abaqus and Nastran read an include the same way, as text put
in place. A name is taken from the folder of the file that includes it. Includes may nest 16
deep, and the deck and all its files together are held to the same 256 MiB. A deck that
includes nothing is read as it stands, to the byte, so its hash does not change.

The ledger keeps the bytes of the file the command was given, not of the files it includes. So
the JSON answer of a deck that includes files ends with `included_files`: each file in the order
it was put in place, with its path from the deck's own folder and the BLAKE3 hash of its bytes
(the hash `b3sum` prints). The answer of a deck that includes nothing is unchanged.

The command refuses, naming the file and line of the include: an `*INCLUDE` with no `INPUT=`, an
unclosed quoted name, a file that cannot be opened, a file that includes itself directly or
through others, and nesting deeper than 16. An included file that is not UTF-8 is refused by its
name, and a deck over the size limit by the deck's name. When the reader cannot read a line that
came from an included file, the refusal names that file and the line's number in it.

`src/static_deck.rs` tests a bar deck split three ways (part of it in a subfolder, one include
inside another, written in mixed case and with a quoted name). Its text is the whole deck's, its
terminal answer is the whole deck's to the byte (G3), and its JSON answer is the whole deck's to
the byte with the two files and their hashes added. The tests also cover: a bad number in an
included file, named by that file and line; a Nastran include whose quoted name runs over two
lines, beside an unquoted one; a deck with no include and CRLF line ends, read to the byte; and
four refusals.

### Answers for a viewer (`--vtu=<file>`, `frankensim-extreal-program-f85xj.11.14`)

`static-deck`, `frequency-deck` and `heat-deck` take `--vtu=<file>` and also write the answer as
an ASCII VTK XML unstructured grid (`fs_viz::vtu`), which ParaView and other viewers open. The
Observatory's **Explore mesh fields** opens it too: it draws quadratic cells by their corners and
shows the stress tensor as six scalar fields (`apps/observatory/MESH_FIELDS.md`). It holds:
- the deck's nodes where the deck puts them;
- its elements as VTK cells in the deck's node order. Abaqus's `C3D4`, `C3D8`, `C3D10` and
  `C3D20` order is VTK's tetrahedron, hexahedron, quadratic tetrahedron and quadratic
  hexahedron order, and Nastran's `CHEXA` is put in Abaqus's order when it is read;
- each element's deck number.

`static-deck` adds each node's displacement and each element's mean stress: six components xx,
yy, zz, xy, yz, zx, VTK's order for a symmetric tensor, and its von Mises stress. After a coupled
step it adds each node's temperature too. `frequency-deck`
adds one vector per mode, its shape scaled as in the JSON answer and named by its number and
frequency (`mode 1 (1.641351e2)`). `heat-deck` adds each node's temperature. The numbers are the
JSON answer's, in the deck's own units.

The option is written with an equals sign because the ledger keeps the bytes of every argument
that names a file. With an equals sign, an earlier result is not taken for an input. The JSON
answer ends with `vtu`: the file as given and the BLAKE3 hash of its bytes. Otherwise it is the
answer of the same solve without the option. The command refuses `--vtu` without an equals sign,
an empty name, the option given twice, and a file it cannot write.

Tests:
- `src/static_deck.rs` writes a bar of C3D10, C3D8 and C3D20 elements. Its displacements, six
  stresses, von Mises stresses and element numbers are the JSON answer's, number for number. Its
  cells are the deck's elements. Each midside node lies at the middle of the edge VTK gives it,
  and the corners turn as VTK's tetrahedron and hexahedron do. The JSON answer is the plain one
  with the file and its hash added. The test also covers five request refusals and a file that
  cannot be written.
- `src/static_deck/frequency.rs` writes four C3D20 bricks with each mode's shape as the JSON
  answer gives it.
- `src/heat_deck.rs` writes the slab's 48 tetrahedra with each node's temperature.

## Natural frequencies from an Abaqus, CalculiX or Nastran deck (`frequency-deck <deck.inp|deck.bdf>`, `frankensim-xsdyy`)

The command reads the deck as `static-deck` does, with the same mesh, materials, supports and
refusals. Every material also needs a `*DENSITY` above zero. The step must be one `*FREQUENCY`.
Its data line gives the number of modes, the lowest frequency of interest and the highest, in
cycles per unit of the deck's time. In the subspace eigensolver's layout
(`EIGENSOLVER=SUBSPACE`) the highest comes second and there is no lowest. A request needs a
number of modes or a highest frequency, and it may ask for at most 100 modes.

`fs_solid::linear3` assembles the reduced stiffness K and the consistent mass M. It uses
`TetLinearElasticProblem::assemble` for `C3D4` and `QuadraticTetProblem::assemble` for `C3D10`,
with a 4 x 4 x 4 rule, exact for a straight element's mass, and `Hex8ElasticProblem::assemble`
(B-bar) for `C3D8` and `HexElasticProblem::assemble` for `C3D20` and `C3D20R`, whose masses
fs-solid integrates on 3 x 3 x 3 points, exact for a straight-sided brick. The answer notes a
`C3D20R` and a Nastran `CHEXA` of 8, as `static-deck`'s does. `fs_modal::slice_window` then finds
the modes of K φ = λ M φ in a window (low, end]. The frequency of each mode is √λ / 2π:

- The window starts at the lowest frequency of interest, or at zero. fs-solid counts the rigid
  motions the supports leave, six for each piece without supports (`frankensim-j9he1`). Rounding
  spreads their zero eigenvalues over about 1e-16 of the largest one, where no count is possible, so
  for a part free to move a window that would start below 1e-12 of the largest ratio of stiffness to
  mass on the diagonals starts there instead. The inertia count of what lies within that distance of
  zero must equal the number of rigid motions. When it does not, some other mode lies too near to
  zero, a hinge between two elements for example, and the deck is refused. Without a lowest frequency
  the rigid motions are the first of the modes asked for, as in Abaqus and CalculiX; the answer says
  how many there are and lists the modes after them.
- The window's end comes from inertia counts, which find no modes. A count is a slice with a
  budget of one Lanczos step: an empty window returns at once, and any other one reports its
  count as `WindowUnresolved`. From zero the search starts at one and a half times the smallest
  Rayleigh quotient of the part moved as a whole along an axis; the lowest eigenvalue lies at or
  below any Rayleigh quotient, so that window holds at least one mode. From above zero it starts at
  twice the window's start, or at a millionth of that largest ratio if this is higher. The window
  grows fourfold while it holds too few modes. Between a window with too few and one with more
  than twice the request plus eight, its end goes to their geometric mean. A highest frequency
  of interest caps the end.
- The modes harvested in the final window are numbered from the part's lowest by
  `below_low`, the inertia count below the window. A free part's modes above a lowest frequency
  are therefore numbered from seven.

Loads, temperatures, with the expansion of any kind and the initial temperatures they act on,
`NLGEOM` and the eigensolver's shift and controls do not change the frequencies of an unloaded
part with constant properties. The command names them as without effect, together with the
cards `static-deck` names. A held degree of freedom is held at zero whatever displacement the deck gives it, as in
an Abaqus frequency step, and the command names such displacements too.

The answer gives each mode's frequency, the interval [√(λ − r), √(λ + r)] / 2π from fs-modal's
M⁻¹-norm residual bound r, and its effective mass along x, y and z: the square of the
participation factor φᵀ M r of the translation r. It also names the node of each mode's largest
motion. Finally it states the share of the movable mass rᵀ M r that the modes found carry along
each axis, with the total mass. JSON (`frankensim.frequency-deck.v1`) adds `rigid_motions`, their
number, and every mode's eigenvalue and residual. It also adds every mode shape, mass-normalized, with its largest
component positive.

This is FrankenSim's modal analysis of the unloaded part with a consistent mass, not the result
of the program the deck was written for. The residual bound and the inertia counts are computed
in floating point, not by interval arithmetic. They come with fs-modal's no-claims: an interval
holds at least one eigenvalue, overlapping intervals are not paired with eigenvalues, and mode
shapes carry no error bound. Discretization error is not estimated, and there is no prestress.
`src/static_deck/frequency.rs` tests:

- `examples/frequency-deck/cantilever.inp` against a dense generalized eigensolve of the same
  stiffness and mass in numpy, to 1e-8 in frequency and 1e-6 in effective mass, for eight
  modes. These are bending in pairs, torsion, which carries no mass along any axis, and
  stretching. The fundamental lies within 1 % above the Euler-Bernoulli beam's (G2);
- a free bar asked for its modes above 1 Hz. They are numbered 7 to 9 and agree with the dense
  solve, and its movable mass is its whole mass (G2). Asked for its first nine, or for three above
  1e-4 or 1e-9 Hz, it gives the same three;
- two bricks that nothing joins, with twelve rigid motions, or six when one of them is held, and two
  joined along one edge only, which turn about it without stiffness and are refused;
- one free node of a tetrahedron, whose frequencies are √(10G/ρ)/2π twice and
  √(10(λ + 2G)/ρ)/2π, and whose three modes carry its whole movable mass, ρV/10, to 1e-10 (G1);
- a held bar against numpy, and scaled. Four times the density halves the frequencies and
  quadruples the effective masses, and four times the modulus doubles the frequencies (G3).
  Ranges by lowest, by highest and in the subspace layout keep the mode numbers, and loads and
  heating change nothing;
- a cantilever of four `C3D20` or `C3D8` bricks against a dense eigensolve of the same
  stiffness and mass in numpy and scipy, to 1e-8 in its four lowest frequencies, near the
  Euler-Bernoulli beam's 163.6 Hz, and the same to the bit as a Nastran deck of the same
  `CHEXA` (G2, G3);
- twelve refusals and two request refusals.

### Nastran decks (`frankensim-extreal-program-f85xj.11.8`)

A Nastran deck is read as `static-deck` reads one, and must be one subcase of `SOL 103`. Its
`METHOD =` selects an `EIGRL`, whose V1, V2 and ND are the lowest and highest frequencies of
interest and the number of modes. A V1 below zero, which decks give to take in the rigid motions
of a free part, asks from zero. The loads and temperatures the case control selects, the `EIGRL`
solver controls and how it scales the mode shapes are named as without effect; the shapes are always
mass-normalized. Nastran lumps the mass unless `PARAM,COUPMASS` is above zero, and this command
always uses the consistent mass. When the deck leaves Nastran to lump it, the answer says so in
the text and in the JSON's `mass.note`. The test
`the_nastran_example_gives_the_frequencies_of_the_abaqus_one` holds the eight frequencies of
`examples/frequency-deck/cantilever.bdf` to the Abaqus deck's within 1e-9 (G3). It also checks
that the deck without `PARAM,COUPMASS,1` gives the same frequencies and the note, that V1 = −1
asks from zero, and that a `TEMPERATURE(LOAD)` gives the same frequencies to the bit and is named.
Five refusals are tested in Nastran's words.

## Sound-quality metrics of a recording (`sound <recording.wav>`, `frankensim-rwpsv`)

`fs_psycho::wav::read_wav` reads the file. It takes integer PCM of 8 to 32 bits or floats of 32
or 64 bits, with any number of channels. A file with more than one channel needs `--channel <n>`.
A WAVE file holds fractions of full scale, not pressures, so the command refuses to run without
one of two calibrations:

- `--pa-per-full-scale <Pa>`: the pressure a full-scale sample stands for;
- `--level <dB>`: the unweighted equivalent level of the whole channel re 20 µPa. The full
  scale is then the one that gives the channel this level.

The pressures go to fs-psycho, and the answer gives:

- the level, rms and peak pressure, and the number of samples at the encoding's largest
  magnitude, a sign of clipping;
- ISO 532-1 stationary loudness in sones and phons, free or diffuse field (`--field`). The
  first 0.5 s is left out when the recording is longer than 1 s;
- DIN 45692 sharpness;
- time-varying loudness: N5 and the largest value;
- Daniel-Weber roughness, the mean of the whole 8192-sample blocks;
- fluctuation strength over the first 131072 samples;
- the ECMA-74 tone-to-noise and prominence ratios, each with its total over the prominent tones
  and every tone it screened.

A metric that the recording does not allow says why, and the others are still given. For
example, ISO 532-1 loudness and sharpness need 48 kHz, and fluctuation strength needs 131072
samples. The command refuses a recording longer than 120 s, a silent channel and a channel the
file does not have. JSON is `frankensim.sound.v1`.

The metrics are of the recording as calibrated. They do not judge how it sounds and do not
replace listening. A level given with `--level` is taken as stated. `src/sound_command.rs` tests:

- a 1 kHz tone at 60 dB, written as 64-bit floats, against the ISO 532-1 reference program's
  loudness of the same samples (to 1e-9, pinned in fs-psycho);
- fs-psycho's two tones in noise against MoSQITo's ECMA-74 tones and ratios (to 1e-9). The same
  file, calibrated by the level the first run measured, gives back the same full scale and the
  same numbers (G3);
- a stereo file measured by channel, where half the amplitude is 6.02 dB less;
- `data/listening/reed-sustained.wav` at a stated 70 dB, as the help page runs it;
- ten request refusals and four recording refusals.

## Resonances of a tube from its bore (`bore <bore.tsv>`, `frankensim-azt5s`)

The file lists the tube from its input end, in either layout of `frankensim.brass-bore.v1`:

- segments: `x0_m x1_m r0_m r1_m`. A segment is a cylinder when its two radii are equal and a
  cone otherwise. Each row starts where the one before ends (to 1 µm), and a `length_m` column
  must agree with `x1_m - x0_m`;
- stations: `x_m` or `x_mm`, with `radius_m`, `radius_mm`, `diameter_m` or `diameter_mm`. A size
  given in two columns must agree (to 1 µm). Two stations at one place make a step in the bore.

Other columns are read past, and lines starting with `#` are comments. fs-duct computes the
input impedance at the first row's end, with Zwikker-Kosten wall losses in Bessel form, which
also hold in narrow tubes. The air comes from fs-material at `--temperature` (20 °C),
`--pressure` (101.325 kPa) and `--humidity` (0 %). `--end` sets the far end:

- `open` (the default): Levine-Schwinger's thin-walled unflanged pipe, below ka 3.83;
- `flanged`: the multimodal flanged-pipe load, below ka 28;
- `closed`: a rigid wall.

The scan runs from `--from` (20 Hz) to `--to`. The default top is 2000 Hz or 99 % of where the
end's load stops holding, whichever is lower; a `--to` beyond that point is refused. The grid has
96 points per octave, or a linear `--step`. Each peak of |Z| on the grid is refined between the
minima on either side by `fs_duct::resonance::refine_response_resonance`, to 1e-8 in frequency
and 1e-4 in half-power width. The answer gives each peak's frequency, |Z|, Q and the nearest note
at A4 = 440 Hz. A peak whose width cannot be measured keeps the grid's estimate of its frequency
and says why it has no Q. The command refines up to 64 peaks and says when there are more. JSON
is `frankensim.bore.v1`.

These are the bore's own resonances. The model has plane waves in cylinders, spherical waves in
cones and losses at smooth rigid walls. The open load assumes the end of a pipe of the mouth's
radius, which a flaring bell only approximates. There are no tone holes, bends, wall vibration,
mouthpiece flow or player, so the peaks are not the pitch a player will sound.
`src/bore_command.rs` tests:

- a 0.5 m tube of 10 mm radius closed at both ends: its peaks against n c / (2L(1 + δ)), with
  the first-order Zwikker-Kosten δ of the same air, to 5e-4, and its Q against (1 + δ) / 2δ to
  3 % (G2). An independent Bessel-form model of the tube agreed to 4e-5 and 1.3 %;
- the repository's trumpet bore
  (`data/instruments/geometry/trumpet-bach-strad37-authored-v1/bore-open.tsv`, open end, up to
  1000 Hz). Peaks 3 to 6 lie within 3 % of the harmonics of half the second peak, the lowest
  lies below 0.85 of that fundamental, and the first seven have a Q;
- one tube written as segments, as stations in metres and as stations in millimetres, read as
  the same duct, and the repository's tuba (68 stations) read whole;
- note names and cents;
- nine request refusals, sixteen file refusals, four scan refusals and a missing file.

## What a finished run says (`3gc12.29.81`)

`study` and `run` end their own text output with a block `result`, and the JSON record has the same numbers.
Only advice on the next step may follow it. They are those of the stored report: what is started twice, or resumed, says
the same, and no verdict is made up while printing.

- The normalized thermal study (`objective` in JSON): the compliance at the start and after the last step,
  and whether the change is larger than the estimated error of the last value. For
  `examples/marquee/thermal-2d.fsim` it is not: 8.4e-5 against 3.1e-4.
- Searches for a flat shape (`free-boundary-elasticity-study-v1`, text): the compliance and the material of the last
  shape as the report stores them, and how many steps were made. It is called neither the best nor within an error.
  Test: `run_answer::tests::a_shape_search_says_what_it_found_and_how_to_go_on`.
- Cooling studies over drawn inputs (`result` in JSON): the mean with its standard error, the share of the
  solves at or below the limit, the stored decision on a required probability with its confidence interval,
  or the share of the variance that each input makes. An undecided probability is called undecided.
- Searches for a power, a fan speed or a schedule: the value found, the temperature it reaches, how far away
  the next value is that fails, or that the search ended at the end of its allowed range.
- A study that is not finished says how many solves are done and what can be done: the `--resume` command,
  or a longer `:wall-time` when the time of its file is used up, because resuming is refused then.

- System scenes (`elements` in JSON): the state of every element at the end, under the names of the report,
  which carry the units. Text shows 16 elements with 8 values each and counts the rest; `explain` has all.
  A scene states no requirement, so nothing is called passed or failed.
- Assemblies (`probes` and `requirements` in JSON): each probe at the end and its range over the run, or the
  natural frequencies and damping ratios; then each requirement with its value, its limit and the stored
  outcome. JSON leaves out the samples.
- Cooling projects (`qois` and `requirements` in JSON): the same line for each requirement, with the margin
  that the project wants to spare, and the quantities that have no requirement. A changed part in a short
  form leaves this block out, because its own answer says it.
  When the boundary term leads the known errors, the answer uses the ambient range and fan
  pressure tolerance recorded in the report. Their contribution is joint. A report without
  that detail keeps the general label for boundary conditions.
- Kitchens (`kitchen-run`, text; the JSON record holds the whole report): how each batch of a recipe is served and how
  the water or food of each appliance came out (at most 12 lines), the month's bill and its lines when the
  file has an operating month, the rated electricity, the fullest circuit, each gas line, every finding as a sentence,
  and the names of what was not computed. The food lines give the coldest load, the worst water loss and the first
  half of the row's `known_gap`. "The checks that ran found nothing wrong" lists those checks and is said
  only of a report without findings. Tests: `run_answer::tests::a_kitchen_says_what_it_found_and_what_it_left_out`,
  `run_answer::tests::a_kitchen_says_how_the_food_and_the_water_come_out`.
- An undecided requirement names the errors that nobody measured and how large they may be before the
  answer changes. It is never printed as a yes.
- `explain` on an assembly or a cooling project ends with this block, with all values. Under the first
  requirement on a quantity it lists what each term of the stored error budget may be worth, the largest
  first, and their sum, and the terms that nobody measured. Text calls the terms by words, such as `the
  physical model`; JSON keeps their names.
- `compare` ends with this block in its text: each value that differs, by how much, and whether that is more
  than the known errors of both runs together; how many values are the same; and what became of each
  requirement. If a run has an error that nobody measured, it names that error and does not judge the
  difference. Margins and error widths of `compare` carry their own `unit`, in text and in JSON.
- Studies over assemblies: the best design with its variables, a variable at the end of its allowed range
  being called that, and the requirements at that design; or the mean, the range of nine cases in ten, and
  the share that keeps the limit with its confidence interval rounded outward. Text only: the receipt in the
  JSON record has these numbers already.

Numbers have four significant digits and absolute temperatures two decimals. The stored ones keep all digits.

The program writes stderr before stdout when a command succeeds, so notes and progress stand above the
result on a screen. When it fails, stderr comes last. A name that belongs to no file, or to a folder, is
refused by `run` and `validate` as `cli-input-read` (exit 3), with up to five input files of that folder, the
most similar names first.

## Your crew in your kitchen (`kitchen-spatial`, `3gc12.29.39`)

`kitchen-spatial run <kitchen.json> <dir>` takes the file `kitchen-run` takes, with the crew in
`operation.crew`, and walks the people through the kitchen. A request with a `preset` still runs one
of the two built-in kitchens; each of them written as a kitchen file gives the same numbers.

```sh
frankensim kitchen-spatial run crates/fs-cli/tests/kitchen_spatial/morning_prep.json results
```

- `people`: a number for each role (`{"prep": 2, "grill": 1}`) or a list of `{id, role, at_mm, facing,
  walking_m_s}`. Without it the cooks of `operation.rush`.
- `work`: a list of jobs `{id, who, at, takes_s}` with, where they apply, `after`, `from_s`, `rests_s`,
  `carries_kg`, `opens_door`, `rack`, `priority`, `leaves`, `meals`. Or `tickets` and `routes`, the two
  files of `kitchen-rush`, with `from_s` and `until_s`: then who does what comes from `kitchen-rush`.
- `stations.<fixture>`: `people` who fit, `stand_mm`, and the `door` that swings into the aisle.
- `walking_m_s`: one number, or `[slowest, fastest]`, which runs both.

An unknown name of a person, a station, a job or a field is refused with the names the file has, and a
job whose cook has no way to its station is refused with the width a person needs. The command writes
`crew_report.json`, `crew_map.svg` (north on top; circles where people wait or get in each other's way,
by seconds) and the replay, and prints a line for the crew as planned and one for each role with one
person more: jobs done, seconds in each other's way by place, metres walked, tickets.

People are circles 0.48 m across that walk on the free floor. Two who meet turn sideways, 0.30 m from
middle to middle, and pass at half pace; somebody who stands about makes room or leaves a doorway that
is needed. That takes 0.79 m between counters. In a narrower aisle, and past a rack, nobody passes; if
that leaves jobs undone the line names the place. The 0.30 m, the half pace, the 0.26 m from a station's
edge and the default 1.35 m/s are assumptions, listed with the answer.

No claim: nobody has compared these waits with a filmed or timed kitchen. The model has no fatigue, no
talk, no trays wider than a person, and food passes from station to station without being carried when
the work comes from tickets. It compares layouts and crews; it does not forecast a service.

Tests: `kitchen_spatial::crew::` (the built-in kitchens as files; twenty random kitchens at 0.9, 1.2 and
1.8 m, where every wider aisle has fewer seconds in each other's way and all jobs get done; an aisle too
narrow for two; wrong names) and `tests/kitchen_spatial_replay.rs` (one file through both commands).

## Kettles, dish boosters and heat lamps (`kitchen-run`, `3gc12.29.40`)

A kitchen's `operation.schedule.models` takes three more kinds, each on an electric resistance
fixture, computed from its dimensions and its input:

```sh
frankensim kitchen-run crates/fs-cli/tests/kitchen_warm/fast_casual_warm_side.json results
```

- `kettle`: a jacketed boiling kettle. `element_w`, the bowl (`diameter_m`, `depth_m`, `capacity_l`,
  the cookware card `surface` of its inside), the jacket (`jacket_height_m`, `metal_kg`,
  `jacket_water_kg`, `jacket_max_k`), `insulation_m`, `insulation_w_m_k`, `skin_emissivity`, `lid`,
  `thermostat_differential_k`, `setpoint_k`, `room_rh`. Its day lists batches of `water`. The row's
  `batches` say when each was filled, its heat-up time and energy, how hot it left and the water it
  lost.
- `dish_booster`: a rinse-water heater. `element_w`, `tank_kg`, `standing_loss_w_k`,
  `thermostat_differential_k`, `setpoint_k`. Its day lists draws of `water`. The row's `draws` give the
  coldest rinse and how many came out below 180 F, the least a hot-water machine may rinse at (FDA Food
  Code 4-501.112; 165 F for a stationary-rack single-temperature machine). One such draw raises the finding
  `HOT_RINSE_BELOW_180F`; whoever has the 165 F machine reads `coldest_out_k` instead.
- `heat_lamp`: a strip lamp over a pass shelf. `element_w`, `element_diameter_m`, `element_length_m`,
  `element_emissivity`, `reflector_absorptivity`, `width_m`, `length_m`, `height_m`, `shelf_sheet_m`,
  `room_rh`. Its day lists food `loads` (one-sided slabs on plates). The row's `held` give each plate's
  centre temperature and water loss when it is taken.

One use of `water` is `at_s`, `for_s`, `kg`, `in_k`; with `repeat_every_s` and `until_s` it repeats.
Uses that overlap, a batch over the kettle's rating, water on any other appliance and food in a kettle
or booster are refused. `kitchen-checkup` has no reading plan for the three and says so.

To compare two limits on the same heater while keeping the installed electrical service
and the rack schedule fixed, run

```sh
frankensim kitchen-whatif crates/fs-cli/tests/kitchen_warm/fast_casual_warm_side.json \
  crates/fs-cli/tests/kitchen_warm/rinse_capacity.changes.json results
```

The objective `bill.day_types[open].appliances[booster-36kw-fc].draws.below_180f` counts draw
means below 180 °F. Check `draws.count` and `draws.water_kg` when comparing schedules.
The count is an estimate and cannot establish sanitation. Each number under `draws`, `batches`,
`held`, `cooked` and `reheated` describes one unit. Numbered loads such as `batches[1].heat_up_s`
follow schedule order starting at one. A missing observation stays absent from the metrics.
Compare like loads at each position.

The kettle's `surface` and the oven's `liner_card` accept all 16 `cookware-*` IDs under
`data/matdb/kitchen-v1/surfaces`. The thermal owner's `PanSurfaceSafetyGate` checks the kettle's
jacket rating and computed wall, the oven's initial and scheduled set points and a named
stockpot's imposed wall temperature. The lining sets the ceiling, including 260 °C for PTFE
and 231.93 °C for tin on copper. An emissivity alone identifies no coating. This check makes
no claim about a hob's pot, local hot spots or the suitability of a vessel for food contact.

For boiling, the surface card supplies wetting, radiation and the Rohsenow coefficients.
The estimate of wall effusivity uses a representative bulk substrate. Chrome uses steel,
porcelain enamel uses cast iron, tin uses copper and polished 304 uses the same bulk 304.
The etched 316L values are the 400 K row of `seed-v1/stainless-316-316l-nasa-cr-54151`.
Brass uses `brass-70-30-c26000-ho-1978` at 300 K, `brass-cuzn30-annealed-dki` density
and the [C26000 heat capacity](https://alloys.copper.org/alloy/C26000) at 68 °F.
Glass and hearth use [SCHOTT BOROFLOAT 33](https://www.schott.com/en-us/products/borofloat/technical-details?tab=7215cd74c0b44122bcb4047da28babde)
and [Kyocera CO220O](https://www.kyocera-fineceramics.de/fileadmin/user_upload/Download/werkstoffdatenblaetter/cordierit/Kyocera_Fineceramics_Europe_CO220O.pdf).
These are screening properties. The model does not resolve coating thickness or hearth porosity.

How it is computed. A kettle's jacket and steel share one temperature. Its wall heats the water by
natural convection, or by the boiling curve of its card where that gives more, and an open bowl loses
heat and vapour from a surface with its own temperature. The thermal owner's
`DishBoosterTankComponent` mixes incoming and stored water at constant tank mass and uses
4,184 J/(kg K). It accounts for the rated electrical input, heat delivered to the rinse
and loss to the room at each step. The reported outlet is a mass-weighted mean for each draw.
The schedule provides watts, so this model predicts no branch current or voltage sag.
A lamp's element
sits at the temperature that gives off its input as radiation through the opening, into the reflector
and into the air; its own heat capacity is left out.

All three are `ungraded`: no published measurement of one was found that states everything the model
needs. What they were held against, with nothing tuned:

- Booster: the recovery its maker prints for four sizes at two temperature rises (Hatco Compact, 12 to
  45 kW) is met at 1.006 to 1.021 times. Those figures look calculated, not measured.
- Kettle: 68 and 136 kg from 15 to 74 C with 15 kW take 1,470 and 2,580 s; the water, steel and jacket
  alone need 1,388 and 2,505 s.
- Lamp: ASHRAE's typical metal-sheath element runs at 1,550 F and radiates 58 % of its input; the model
  gives 996 K (1,333 F) and 78 %. Food under such a lamp may get less than computed.

No claim: an open kettle's evaporation has not been compared with a measurement; stirring, thick
sauces, steam-heated and gas kettles and the short waves of a quartz lamp are not modelled. The kettle
counts its water at 4,200 J/(kg K), 0.3 to 0.4 % more than the steam tables.

Tests: `kitchen_appliance::` (accounts, sizes, boiling dry, refusals), `kitchen_ops::` (an oven with a
PTFE liner) and `tests/kitchen_warm.rs` (one kitchen file with all three, held against the least energy
the water needs; a booster too small for its racks; a plate under a dark lamp).

## Water baths, toasters and air fryers (`kitchen-run`, `3gc12.29.76`)

Three more kinds of `operation.schedule.models`, each electric, each cooking the food `loads` of its day:

```sh
frankensim kitchen-run crates/fs-cli/tests/kitchen_warm/sandwich_counter.json results
```

- `water_bath`: a sous vide tub with a circulator. `element_w`, `tub_width_m`, `tub_length_m`,
  `tub_height_m`, `water_kg`, `wall_m`, `wall_w_m_k`, `skin_emissivity`, `tub_j_k` (what warms with the
  water), `open_share` (0 under a lid, 1 open), `setpoint_k`, `room_rh`.
- `toaster`: pop-up, or a conveyor with `always_on`. `element_w`, `slices` at once, the plane of
  elements beside each face (`plane_width_m`, `plane_height_m`, `gap_m`), the elements
  (`element_diameter_m`, `element_length_m`, `element_emissivity`), `reflector_absorptivity`, the case
  (`case_kg`, `case_m2`, `case_emissivity`), `room_rh`. It has no thermostat: time decides.
- `air_fryer`: `element_w`, `cavity_width_m`, `cavity_depth_m`, `cavity_height_m`, `metal_kg`,
  `insulation_m`, `insulation_w_m_k`, `vent_m3_s`, `food_h_w_m2_k`, `thermostat_differential_k`,
  `setpoint_k`, `room_rh`.

The row's `cooked` gives each load's `kg`, times in and out and `centre_k`. A bath adds
`centre_at_bath_after_s`, the time until the middle is within 0.5 K of the bath; the others add
`water_lost`. `known_gap` says where that machine's food misses a measurement (null: none to compare).
`kitchen-checkup` has no reading plan for the three and says so.

Refused by name: a tub that would run over, a set point within 2 K of the boil, a bath that loses half
its water, one-sided food or more slices than places in a toaster, a toaster set point.

How it is computed. A bath's water is mixed. It loses heat through its walls and, over the open share,
as an open kettle does; food warms by natural convection beside its bag. A toaster's elements, bread,
reflector and case exchange radiation in a slot that room air rises through. An air fryer is a small
convection oven whose air also holds the steam its vent has not carried off yet.

All three are `ungraded`. What they were held against, with nothing fitted to it:

- Bath: 8 L at 165 F in a 75 F room drew 176 W under a lid and 194.5 W under floating balls, from the
  second to the 24th hour (amazingfoodmadeeasy.com); 155 and 179 W compute. The tub's walls and the 9.3 %
  the balls leave open are assumptions.
- Fish in a bath: the middle of 27 mm of mahi-mahi at 55 C was measured at 36.4 C after 10 min and 52.0 C
  after 25 (Baldwin, figure A.1); 29.0 and 48.3 C compute, for a wide slab of cod.
- Air fryer: potato strips at 180 C (Teruel and others 2015) were at about 91 C inside after 3 min and
  boiling from 5.5, with 21 % of their water left after 21 min; 68 to 70 C and 3 % compute. This is a
  fault of the model, not of the inputs (`frankensim-bzueu`): do not read doneness off it.
- Toaster: slices browned alike lost 12.3 to 16.0 % of their weight in "1-2 minutes" (US 6,267,044, which
  gives neither input nor weight); 900 W on two slices lose 6.2 % in
  2 min, 10.8 % in 3 and 14.3 %, the patent's average, after about 3.8.

No claim: browning, the circulator's own losses, heat into the counter, a basket packed so full that air
no longer passes.

Tests: `kitchen_appliance::` (the four comparisons above, energy accounts, larger loads) and
`tests/kitchen_warm.rs` (one kitchen file with all three, thicker food, refusals).

## Microwave ovens (`kitchen-run`, `3gc12.29.41`)

`microwave` is one more kind of `operation.schedule.models`. Its `loads` are the food it heats, its
`settings` power levels between 0 and 1:

- `output_w`: what a litre of water takes in it (IEC 60705), as its data sheet says; `input_w`: its
  electrical input at full power.
- `cavity_width_m`, `cavity_height_m`, `cavity_depth_m`: its inside.
- `underside_share`: waves striking the underside of a dish over those striking its top. 0 is a dish on a
  shelf close over the metal floor, 1 one hung free.
- `room_rh`.

The row's `reheated` gives each load's `kg`, times in and out, `mean_k`, `absorbed_kwh`, `water_lost`,
and, for a one-sided slab at least eight penetration depths wide (about 80 mm in wet food), `coldest_k`,
`hottest_k`, `coldest_at_165f_after_s` (when the last part passes 165 F, FDA Food Code 3-403.11) and
`part_boiled_dry_after_s`. Any other load is heated evenly and says so. `known_gap` says where the
numbers miss a measurement.

How it is computed. The power is shared out between food, walls and feed as in a cavity whose field is
well mixed (`ReverberantOven`, `fs-em`); the source gives what a litre of water needs to take the rated
output. Waves enter the food diffusely from above and the sides, and from below by `underside_share`; a
wide slab is followed in its middle, along its edges and in its corners. Where the power lands in the
depth is one diffuse wave solution through the food's cells, renewed as it warms and dries. Steam opens
its own ways out, at an assumed permeability of 1e-10 m2.

Refused by name: a cavity shorter than a wavelength, an output the input cannot give, food wider than the
floor, more than 64 cells through a slab, a set point (there is no thermostat).

`ungraded`. What it was held against, with nothing fitted to it: 300 g of mashed potato in a 20 mm tray
from 5 C (Budd, Hill and Hooper, https://people.bath.ac.uk/mascjb/new2d.pdf), at 1,000 W and 650 W.

| after | 1 min | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| 1,000 W, water lost, measured [g] | 1.2 | 8.2 | 19.7 | 31.8 | 46.0 |
| computed, `underside_share` 0 | 1.0 | 12.3 | 25.6 | 41.8 | 58.0 |
| computed, `underside_share` 1 | 0.2 | 8.5 | 19.3 | 37.4 | 58.4 |
| 650 W, water lost, measured [g] | 0.4 | 2.9 | 8.1 | 16.9 | 27.1 |
| computed, `underside_share` 0 | 0.5 | 8.5 | 19.3 | 31.2 | 44.7 |
| computed, `underside_share` 1 | 0.2 | 5.1 | 14.0 | 24.6 | 41.8 |

After 5 min it has dried the food too much in both ovens at either share, most in the weaker one. Probes 40
to 60 mm in from the side read 70 to 97 C after 5 min at 1,000 W; the coldest part computes 58 C at a share
of 0 and 99 C at 1.

No claim: where in the oven the field is strong, so a real cold spot can be colder than `coldest_k`; the
three-dimensional cavity solver is not used; turntables, lids, bones, packaging and standing time. Probe
the food.

Tests: `kitchen_appliance::` (the tray above, twice the power, a bowl, refusals) and
`tests/kitchen_warm.rs` (a tray and a bowl through `kitchen-run`).

## A recipe from prep to plate (`kitchen-run`, `3gc12.29.42`)

A kitchen file already lists its `batches` of food and the `gestures` done to them. With
`operation.recipe` the food is followed through them, and the report says when it is served, how warm
it is and what it weighs:

```sh
frankensim kitchen-run crates/fs-cli/tests/kitchen_recipe/fries.json results
```

`operation.recipe` holds `step_s` (at most 10, at most 2 with a fryer), `models` (fixture to appliance,
in the form of `operation.schedule.models`, one unit each) and `batches` (batch to `family`, `shape`:
stick, cylinder, slab, sphere or loaf, `pieces`, `cells`, and `cut_shape` where a gesture cuts it).
A `loaf` is a flattened spheroid: `thickness_mm` is its height, its width follows from the volume,
and anything flatter than one to five is refused.

One food body goes from step to step with its temperature, water and oil. In an appliance it is run by
that appliance's own model; between appliances and on a table it stands in still room air. Gestures run:
`CutOrComminute` on raw food, `LoadVessel`, `TransferStation`, `SetCavity` on a fryer or a dry oven, and
the doors of a holding cabinet. Anything else is refused, naming the gesture and what is missing: a
flip or a stir, a humid oven, a transfer out of the oil shorter than its 20 s drain, food left in an
appliance at the end, a second cut, two batches in one vessel, a threshold not reached in time.

The report's `recipe` section gives each batch its `steps` (state before and after, heat, vapour and oil
that crossed the surface, and what does not add up), the same over the `chain`, and `served`; and each
appliance its electricity and its own energy balance. `recipe` metrics go into `kitchen-whatif`.

Invariants, tested: mass and energy close within 0.1 % over every step and the chain; a wait written as
one gesture or two gives the same numbers; smaller cuts reach 95 C inside sooner.

Everything here is `ungraded`: no published chain of steps was found to hold it against. Known to be
wrong, and printed with the result:

- Bread bakes late and dries too much. An 810 g loaf (Papasidero, Manenti and Pierucci, Journal of Food
  Engineering 147, 2015) in an oven going to 200 C was measured at 97 to 99 C inside after about 25 min
  and computes 95 C after 29.2 (27.9 in half the step, 31.0 on twice the cells). After 40 min it had
  lost 8.9 % of its weight and computes 13.2 % (12.0 to 13.9). Its growth agrees: 51 % measured, 59 %
  computed (46 to 68). The oven's walls and how much of the loaf lay on its tray are not reported: with
  a quarter less heat from the oven it computes 32.1 min and 10.9 %. Every baked dough carries
  `known_gap` and the flag `RECIPE_BREAD_BAKES_LATE_AND_DRIES_OUT` (`frankensim-vnvos`).
- The frying time of fries does not yet match ASTM F1361 (`frankensim-ndz3w`).

No claim: pieces lie apart, so a heap of fries that keeps its own heat and steam is not modelled; pans
and baskets take no heat; food does not change the room's air; cutting loses nothing.

Tests: `tests/kitchen_recipe.rs`. The yeast's rate is held to the gas it was measured to give in
`fs-porous` (`porous_cooking_oracles`).

## From a kitchen's readings to its surrogate and back (`assimilate`, `surrogate`, `3gc12.29.43`)

`surrogate compile` makes a fast stand-in for a walk-in, `surrogate query` asks it, and `assimilate`
holds the kitchen's readings against the model:

```sh
frankensim surrogate compile pack.json kitchen.db
frankensim surrogate query arch-walkin-cooler-stage1-v1.fssurpk hot_pans_count=10 pan_depth_tenths_in=40 \
    prechill_temp_decidegf=900 door_open_min_per_hr=8 evap_capacity_btu_hr=12000
frankensim assimilate readings.json kitchen.db
```

`surrogate compile`, `surrogate govern`, `assimilate`, `assimilate joint` and
`assimilate drift` report unrecognized names with their location and the
accepted fields. The compile scenario determines the accepted inputs.
A reading that names a `metric` takes its prediction from the stored run and
cannot also specify one. Optional text fields reject values of other types.

**The dates of a calibration.** `calibration_expiry_utc` is the operator's to state. `assimilate` runs
without one, says so and gives the age; it never fills one in. After a stated expiry it drops the
maturity to M2. A surrogate needs both dates, is not built after its expiry and does not answer after
it. `as_of_utc` is the time the result is for (default: now).

**Error bars.** They are computed for the kitchen the pack is compiled for: its pans, door, rated
capacity and `measured` values. They say how far the pack may be from its model, not how far the model
may be from the walk-in; the output says that too.

**Measured values in the compile request.** `measured` takes `walkin_ua_w_per_k`,
`gasket_infiltration_cd`, `evaporator_capacity_fraction` and `condenser_fouling_factor`, each as
`{"value": x, "std": s}`. A measured capacity already contains the condenser's dirt, so with both
stated the dirt is not applied again. With only the dirt stated, the capacity it leaves comes from the
R448A cycle at one stated operating point.

**Predictions from a stored run.** With `"kitchen_run": {"request": …, "report": …}` (paths from the
readings file's folder) a reading may name the number it measures as `metric`:
`cold_rooms.rooms[<id>].door_discipline[as_planned].box_peak_k` or `.kwh`. The prediction is the
report's number. Its slope comes from running that room's day with the parameter 10 % lower and higher.
The day is first run unchanged, and a report its request does not give is refused; so is a parameter
the number does not move with, and any other metric.

**A surrogate that no longer fits.** `surrogate compile` keeps its request beside the pack, and
`assimilate` leaves its receipt in the same folder. When a value the pack was compiled with lies
further from the readings than `surrogate_recompile_shift_threshold`, `assimilate` writes
`<archetype>.recompile.json` and prints `recompile_command`. From then on `surrogate query` begins with
"This surrogate is out of date", names the values and repeats the command, and `surrogate compile` from
the old values reports `surrogate=out of date…`. Only values count: compiling again from the old ones
leaves the mark, and compiling from the new ones clears it. `recompile_needs` says what the operator
still has to state, which is an expiry when none is known.

**A measured room in `kitchen-run`.** A cold room may carry
`"measured": {"leak_from_kitchen_w_k": x, "capacity_fraction": f}`: the leak replaces the panels'
computed one, and the fraction scales what the condensing unit delivers at unchanged compressor power.
A fraction is refused with a frosting evaporator, which computes its own loss. Without the block a
report is as before.

No claim: a reading is charged to the one parameter it names. A leak and a weak compressor both cost
kWh and one of them can pass for the other; `kitchen-coldwatch` reads a log of the room's air and tells
them apart. The warmest air of a day says much about the leak and little about the capacity (in the
shipped cooler on a rated unit a fifth less capacity moves it by 0.07 K, a doubled leak by 0.75 K), so
readings of it cannot find a tired compressor.

Tests: `tests/kitchen_calibration.rs` (a doubled leak is planted in a run, four weeks of thermometer
readings find it, the surrogate is marked, compiling from the old values leaves the mark, the printed
command clears it), `tests/surrogate_compile.rs`, `tests/assimilate_cli.rs`.

## How sure a checkup is (`kitchen-checkup`, `3gc12.29.36`)

A checkup fits the input an appliance delivers to a few probe readings. The interval of
the readings alone (`fit.delivered_fraction`) says how well the probe and the clock fix
that number if the heat-up model were exact. The model is not: on the published
preheat of a 17 kW fryer it is 1.6 K off. So the card, the text output and the list of
causes use `fit.delivered_fraction_with_model_error`, which adds that miss, turned into
a fraction of the input by the reading that tells most. The fit, its covariance and the
interval of the readings do not see it, because the published test is held out.

- On the laboratory's own two readings the input is 94.2 % of the nameplate, 93.3 to
  95.0 % from the readings and 91.9 to 96.4 % in all; the laboratory metered 96.2 %.
- A shortfall that no listed cause explains is put down first to the supply, with the
  voltage that would explain it alone (`V = Vr sqrt(fraction)`).
- Where no published test in kelvins grades the heat-up, `not_computed` and the card
  say that the interval counts the readings only.

No claim: one published test is one sample of the model's error, and an appliance that
differs from the tested one may be further off.

Tests: `tests/kitchen_checkup.rs` (the laboratory's preheat inside the interval of the
card) and `epoch_seconds_and_causes` in the module.

## Which input would change the answer (`--what-would-change`, `3gc12.29.65`)

`run` and `solve` of a cooling project take `--what-would-change`. After the
finished run it moves one declared number at a time from its value, solves the
whole project again for each step in the same ledger, and reports how far that
number can move before the answer changes. The answer is `yes` while every
requirement keeps room after the uncertainties that were measured. If some were
not measured the run has not decided, the limits are those of the measured part,
and the output names the missing ones.

- A limit lies between two solves with different answers, each within 1 % of its
  distance from the declared value; both runs are named. The slope only chooses
  where to solve next, and at most 16 solves are spent on one limit.
- When a solve between the two gives no answer (out of time, or outside a card), one
  nearer to the declared value is tried. If the gap still cannot be closed, no limit
  is claimed: the output names the two values it lies between, the place a straight
  line gives, and why the next solve failed (`"finding":"between"`).
- For a `yes` every declared number is tried; for a `no` only those a designer
  chooses, not the surroundings. `--free <input>[=<low>..<high>]` (SI units,
  repeatable) names the inputs instead. Without a range a temperature is searched
  over 100 K and any other number over a factor of 10, inside what the project
  itself allows.
- If no single input is enough, the three that help most are tried two at a time.
- An input that does nothing, one that changes nothing in its range, and one the
  solver no longer accepts are three different findings.
- Assemblies, programs and scenes are refused before they are solved
  (`cli-change-kind`).

No claim: inputs are moved one or two at a time, so nothing is said about all of
them together; that is what an uncertainty study is for. A limit is as good as the
solver and leaves out the terms nobody measured. Only the nearest change in the
direction searched is reported.

Tests: `tests/what_would_change.rs` (a slab whose limits are exact, a slab that
fails and passes after the suggestion, a limit out of reach, refusals, a block that
is too hot) and the search itself on curves in the module.

## Wasserstein DRO-CVaR Risk Aggregation on Assembly Uncertainty Studies

- `study_assembly::dro_cvar` (`#![deny(unsafe_code)]`) is wired directly into
  `persist_uq_study` for empirical assembly uncertainty campaigns (`lhs`, `qmc`,
  `anytime-pass-prob`) with `2 <= samples_completed <= MAX_DRO_CVAR_SAMPLES` (256),
  computing Rockafellar–Uryasev empirical CVaR (`fs-robust::empirical_cvar`),
  Mohajerin Esfahani–Kuhn 1-Wasserstein DRO worst-case CVaR (`fs-uq::tail_risk`),
  discrete Wasserstein primal-dual expectation (`fs-dfo::dro`), and anytime-valid
  `fs-eproc::BettingEProcess` requirement-failure shift monitoring with zero extra
  physics evaluations and zero authority laundering (`headline_color = Estimated`).
- `(uncertainty ...)` accepts an optional `:dro-radius <r>` (`r >= 0`, default `0.0`
  exact empirical limit; negative or non-finite values fail closed at admission).
- Single-point `tangent` linearization and runs outside `2..=256` finite samples
  emit `"dro_cvar": null` honestly without synthesizing samples.

## Host Preflight CLI Subcommand & Latin Hypercube DOE Design Sweeps (`f85xj.6.14.2`)

- `frankensim [--json] preflight [--memory-bytes <N> | --memory-mib <N>] [--threads <N>] [--wall-s <N>]`
  wires `preflight_cli::run_preflight_check` onto live `HostPreflight::from_host()`,
  returning `exit::SUCCESS` with an admission receipt or `exit::BUDGET` with an
  actionable refusal when OS limits or RULE 1.1 caps (16 GiB RAM, 8 threads,
  3600 s wall) are exceeded.
- Assembly design studies admit `(optimizer :method doe :max-iters <N>)` (requiring
  `(allow "fs-uq")`), executing a deterministic space-filling Latin Hypercube sweep
  via `fs_uq::LhsPlan` (`solver_used = "fs-uq-lhs-doe"`) across continuous and
  discrete design variables with exact `--budget` / `--resume` split parity,
  feasible-first `"doe_ranking"` in JSON/receipt/HTML, 8-term `optimum_qoi_budget`,
  and `fs_opt::GoodhartGuard` escalation on the winning DOE candidate.

## Live LDFI Cut-Sets, Card-Aware HDD Shrinking, and Study Galois Prune Telemetry

- `frankensim [--json] run --ldfi-cutsets` executes `assembly_run::ldfi_hdd::analyze_assembly_run_ldfi_cutsets`
  over the retained QoI uncertainty budget, tightest requirement margin, and
  `fs-ledger::explain_why_provenance`, emitting `"ldfi_cutsets"` in JSON mode and
  both `ldfi_cutsets_status=ready_max_k_3` and `ldfi_cutsets=<json>` in text mode.
- `frankensim [--json] run --shrink-counterexample` builds `PackCatalog` from the
  caller's declared `--materials`/`--interfaces` packs and emits `hdd_shrink` in
  both text and JSON stderr diagnostics.
- `frankensim [--json] study --multifidelity-prune` solves each design on a coarse grid or
  time step first and drops it once its error interval lies behind the best design solved in
  full. The intervals are fitted to the study's own refinements. They are heuristic, not a
  proof: `--audit-prune` solves every dropped design in full and counts the wrong ones.
  Dropped designs, their intervals and the order of all solves are kept in the
  `study-multifidelity-race` artifact, and a paused race replays that order, so it goes on
  with the bounds of an unbroken one. The race steers by coarse solves and may therefore end
  at another design than the full search. The two shipped studies: the same fin spacing for
  1.77 times less work, and 3.99995 Hz against 4.000002 Hz (4 Hz asked for) for 1.35 times
  less.

## Operating-Envelope Multi-Scenario Robustness on Assembly Design Studies (`f85xj.6.14.2`, `f85xj.6.14.3`)

- Design studies (`(kind design)`) accept one or more `(scenario "<name>" (set :target (...) :value <qty>) ...)`
  clauses defining operating-envelope cases over targets disjoint from declared design
  variables (validated for target existence and SI dimensions at admission before any
  solve executes; incompatible with `:method adjoint` and `(kind uncertainty)`).
- Every candidate design is evaluated across all declared scenarios (charging
  `scenarios.len()` solves against `max-evals` with exact `--budget` / `--resume` split
  parity); objective and constraints aggregate by worst-case minimax across scenarios,
  recording `"worst_scenario"` and `"scenario_results"` on `best_design` / `doe_ranking`,
  routing `:method auto` to authorized `fs-dfo`.
- `optimum_qoi_budget` and `GoodhartGuard` cover every scenario at the accepted design. The
  scenarios other than the binding one are solved once more for it; that costs time of the
  study and no `max-evals`. Each requirement is answered by the scenario that is worst for it
  (broken before undecided before kept, then the least room after the known errors), and its row
  names that scenario in `"scenario"`. When the time of the study ends first there is no table.
  A scenario whose model-form coverage does not hold refuses the study by name. Decision
  revision `assembly-decision-v12`: earlier results of such studies are computed afresh.

## Native Assembly Run Comparison (`frankensim [--json] compare`)

- `frankensim [--json] compare <left-run> <right-run> <ledger.db>` detects completed
  `(assembly ...)` runs retained via `assembly_run::explain_assembly_run` and projects
  their retained `assembly-probe-series` (`.final` and `.peak` QoIs), `assembly-qoi-budget`
  requirement verdicts/margins, 8-term uncertainty terms (keeping `no-data` as `null`),
  and 6-stage receipt hashes into the exact canonical `compare` JSON/text schema
  (`verification = "retained-assembly-receipts"`) without replaying physics.
- Comparing two assemblies with zero common probe QoIs, or mixing an assembly run with
  a non-assembly run, fails closed with `cli-compare-project-mismatch`.
- Two runs of one command that keeps a single result (a kitchen, a cooling network, a
  board or another physics command) are compared from what the ledger kept: the figures,
  verdicts and findings that differ (JSON `kind` is `result`). Nothing is solved again and
  the changes are not held against the errors of the runs; `no_claim` says so. Two runs of
  different commands are refused with `cli-compare-kind-mismatch`.

## `acnet` verb: the multimode fault peak (FE B-W1-ACNET-14)

`peak_multimode {max_states, max_evaluations, relative_gap}` (nothing is
defaulted) adds `peak_multimode {controls, faults [...]}` to the receipt, one
entry per fault in request order. A request without the block keeps its bytes.
With `fault_preparation`, the entries are of the prepared network, like the
faults themselves.

- An entry has `fault` (its id), `method`, `states`, `slowest_decay_per_s`,
  `steady_residual_relative`, `terminals [{node, current_into_fault}]`,
  `branches` and `elements [{id, currents_into_terminals}]`, and `domain`.
- Each current has `sym_rms_a`, `prefault_rms_a`, `peak_a`, `peak_bound_a`,
  `factor` (null where the steady current is zero), `time_s`,
  `closing_angle_deg`, `numerical` and `evaluations`; or `{indeterminate:
  <reason>}`, as in the phasor receipt.
- Outside the domain the entry is `{fault, not_computed:
  "method_out_of_range", cause, element, domain}`; with more loops than the
  cap, `{fault, not_computed: "unavailable", cause: "state_count", element,
  states, limit, domain}`. Both exit 0.

A block without `faults`, with a missing field or with a count that is not a
non-negative integer is `acnet.input`. A zero count or a gap outside
`[1e-12, 0.1]` is `acnet.bad_multimode_controls`. `tests/acnet_multimode_cli.rs`
holds Counterexample E through the receipt, the prepared network's peak from
its load's prefault current, both `not_computed` forms and each refusal.

It is the peak of the stated linear network, with fs-acnet's no-claims: no AC
decrement, current limit, arc, equipment duty or rating.

## Live Multi-Rung Galois Campaign Calibration & Equivariant Symmetry Quotienting (`study`)

- `run_galois_multifidelity_prune` pairs coarse and fine iterates of two studies. It is a
  library function with tests; no command calls it since the live race above replaced it, and
  there is no `--coarse-study` option.
- `frankensim [--json] study <study.fsim> <ledger.db> --symmetry-quotient <k-fold>`
  (`k >= 2`) always refuses and says why in `"symmetry_quotient"`: `refused_undeclared_cyclic_operator`,
  because no study file can declare that its parts repeat, or `refused_dimension` where the number of
  retained iterates is no multiple of `k`. `solve_symmetric_array_quotient` is a library function with
  tests; no command calls it.
