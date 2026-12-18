# fs-marquee CONTRACT

## Purpose and layer

Layer: L6 (HELM/integration). `fs-marquee` names the P2 marquee study lane:
raw SDF geometry through CutFEM physics, DWR evidence, ledger records, and
renderable artifacts. The default build exposes the smoke-tier study runner for
the raw-SDF/CutFEM/DWR slice. The `marquee` feature remains available as an
explicit opt-out boundary; the full-resolution nightly golden lane remains a
no-claim boundary.

## Public types and semantics

- `MarqueeStatus`: status of the lane. `Disabled` means the optional `marquee`
  feature was disabled. `SmokeRunnerAvailable` is the default and means the
  smoke-tier runner API is available.
- `status()`: deterministic status query derived only from Cargo feature
  configuration.
- `scope_summary()`: static diagnostic text for agents, ledgers, and reports.
- `VERSION`: crate version for provenance stamping.
- With `marquee`: `study::{PlateWithHoles, StudyConfig, StudyReport,
  IterRecord, StudyRunner, StudyAdvance, ThermalSource, TemperatureMap, run_study,
  solve_and_grade_with_source}`.
  `ThermalSource` declares a finite affine load, nonnegative on the unit plate
  and not identically zero. `StudyRunner::new_with_source` uses it in the state,
  compliance, DWR goal and every line-search trial, and binds it into the trace.
  The runner performs a deterministic projected
  radius optimization over circular cooling holes, records per-iteration
  compliance/certificate fields, and returns a replay hash for the smoke trace.

The default build exposes the smoke-tier simulation entrypoint. It performs
in-process CutFEM solves and does not mutate ledgers or the filesystem.

- `study` module (the smoke-tier runner, bead mye.1): `PlateWithHoles`
  (an EXACT parametric SDF with a certified box enclosure — the CutSdf
  containment law), `run_study` (CutFEM state solves, the self-adjoint
  compliance shape gradient `dJ/dr = −∮(∂u/∂n)²` — sign CAUGHT by the
  FD falsifier during development, the drill earning its keep — with an
  area-budget rescale projection), `IterRecord` (compliance, area,
  gradient, the three certificate components, including an algebraic term
  formed only from CutFEM's typed recomputed-Euclidean residual accessor,
  composed color, solver
  iterations), `StudyReport.trace_hash` (the G5 replay witness).

## Invariants

1. The default build makes the smoke-tier marquee study available.
2. Disabling default features prevents the smoke runner from being exposed.
3. Runner inputs are admitted before CutFEM work starts: at least one hole,
   matching center/radius lengths, finite unit-plate centers, positive finite
   radii, finite area target in `(0, 1)`, nonnegative finite step size, and
   finite positive radius bounds.
4. The exposed runner is deterministic for a fixed source tree and machine.
5. Elasticity study imports and resumed checkpoints use `fs-topols`' shared
   complete-traction-support admission. Projected compliance and stress paths
   refuse an absent, cut or uncertain loaded trace before publishing a study;
   holding boundary nodes fixed cannot legitimize an initially missing load.

## Error model

Default status queries are infallible. With `marquee`, invalid study inputs
return `fs_cutfem::CutFemError::InvalidFemInput` before solver work starts.
Study runs return `fs_cutfem::CutFemError` for build/solve failures. Shape-gradient
boundary probes read the solved field only through the canonical
fail-closed `Space::sample_scalar` (bead ay40): missing or non-finite
active nodal evidence surfaces as `InvalidFemInput` instead of a
plausible zero, and the only zero read without evidence is a
certified-Outside classification, mapped explicitly to the homogeneous
Dirichlet exterior value at the use site. Marquee additionally refuses
certificate composition if a future CutFEM solver returns anything other than
a recomputed Euclidean residual.

## Determinism class

D0 for the status API. The smoke runner is deterministic for fixed
inputs and code, but it is not yet a cross-ISA golden-proofed lane.

## Cancellation behavior

The synchronous `StudyRunner` admits and projects once, then `advance` performs
one accepted transition without mutating its previous state on a solver error.
`design`, `iterations`, and `report` expose the retained state. The batch
`run_study` delegates to this same runner. Each evaluation uses one coarse
primal solve and one enriched solve. The homogeneous compliance adjoint is
the primal. Its nodal field also supplies the shape-gradient probes.

By default the runner retains only the accepted gradient and scalar evidence alongside
the design. The next transition starts from these values. For a complete
uninterrupted run, the thermal CLI budgets zero evaluations for zero steps,
one for a stationary study, and at most `1 + 9 × steps` otherwise (initial
design plus bounded Armijo trials). The solver iteration fields describe
the solve that produced each value, including a reused value.

Before stepping, `enable_temperature_map` opts into retaining samples from
the same coarse Q1 solution at uniform cell centers, up to 32 × 32. The
plate SDF masks holes and their rims. `temperature_map` is absent until
the first committed transition. Rejected trials and interruptions leave
the last accepted samples intact. Sampling adds no solve and does not enter
the objective or trace hash. G3 checks every sample against a fresh solve
of the accepted geometry. Sample extrema give no bound on the continuous peak.

`advance_controlled` additionally accepts a continuation callback. It polls
before assembly, between state-solve/goal/DWR phases, for each hole's gradient,
between Armijo trials, per sampled row, and before committing a transition. A false callback
returns `StudyAdvance::Interrupted` with the prior accepted design, trace and
iteration count unchanged. `Advanced` and `Complete` distinguish a committed
transition from an already-finished run. The ordinary `advance` delegates with
an always-true callback and retains its existing boolean API.

The thermal CLI uses these checks for cancellation and wall-budget enforcement,
including during prefix replay. It retains the last accepted state with a
cancelled or budget-exhausted terminal and the observed elapsed charge. Failed
replay leaves the existing durable checkpoint untouched. DWR also polls
before and after the enriched solve. Individual assemblies, linear solves
and indicator integration remain synchronous.

## Unsafe boundary

No unsafe code.

## Feature flags

- `marquee`: enables the smoke-tier raw-SDF/CutFEM/DWR study runner. It is
  enabled by default and may be explicitly disabled for a status-only build.

## Conformance tests

Unit tests check version stamping, default smoke-runner admission,
feature-derived status, and the explicit nightly-golden no-claim boundary. With
`marquee`, tests also check that invalid runner inputs are rejected before
solver work starts, and execute the six marquee falsifiers:
1. `mq_006_falsifier_rung_climb`: Rung climb on the final optimized design at
   level 5 vs level 4 against an estimated DWR error band.
2. `mq_007_falsifier_cross_representation_solid`: Cross-code body-fitted P1
   scalar Poisson assembly checks CutFEM scalar compliance on the final accepted
   geometry with the same load and boundary data. The acceptance band uses
   measured refinement differences, capped at 25% of P1 compliance; a doubled
   one-sided source must fail. This is numerical consistency, not physical validation.
3. `mq_008_falsifier_adjoint_fd_gate_at_stages`: Informative-direction FD gate
   passes at iterates 1, N/2, and N, and rejects sign-flipped adjoint.
4. `mq_009_falsifier_objective_sensitivity_twin`: Physical-load, volume fraction
   and geometry twins change accepted designs. Doubling the state and objective
   source must quadruple compliance on a fixed geometry.
5. `mq_010_falsifier_replay_and_checkpoint_resume`: Replays bit-exact from seed
   and N/2 checkpoint resumes to identical endpoint.
6. `mq_011_falsifier_mutation_proof_monotonicity`: Sign-flipped ascent fails
   Armijo monotonicity check and is rejected.

The `study::controlled_tests` unit tests cover pre-work interruption,
interruption after the state solve, interruption at commit with a retained
prefix, retry/replay equality, and completed-run behavior. The thermal CLI's
`g4_mid_step_*` and `g4_resume_deadline_*` tests exercise deadline accounting,
invalid clocks and interruption during replay. Test presence is not execution
evidence; these additions were not run in the authoring environment.

## No-claim boundaries

- No sphere-traced render output is shipped here.
- No replayable golden ledger is shipped here.
- No full-resolution/nightly golden study lane is shipped here.
- No filesystem/ledger mutation is performed by the smoke runner.
- No performance, convergence beyond the smoke tests, physical-validity beyond
  the estimated DWR/algebraic fields, or rendering-quality claims attach to
  this crate until the full runner and its Gauntlet evidence land.

## No-claim boundaries (study)

- SMOKE tier only: level-4/5 quadtrees, 8-step budgets — the
  full-resolution nightly golden lane and both-ISA runs are the
  remaining P2 exit work, not claims here.
- The composed certificate's headline color is ESTIMATED (DWR constants
  and the conversion from a recomputed Euclidean residual to a goal-error
  contribution are estimates; the recurrence residual itself is never used.
  The refined-reference check passes within a documented 4x effectivity band).
  Equilibrated 2-D
  brackets would upgrade it to Verified — future work.
- The FrankenScript-IR front end and the fs-report notebook are the
  gp3.10/fs-ir integration seams; the study exposes the runner they
  will drive.
- Thermal (Poisson) compliance, not elasticity: the canonical heat-sink
  layout study — the elasticity marquee follows the same seam once
  CutFEM elasticity lands.

## 3-D Adaptive Octree CutFEM Marquee (`study3d`, bead `q61wp.19`)

- With `marquee`, `study3d::{Study3dConfig, Study3dCertificate, Study3dReport, TurntableArtifact3d,
  Verdict3dPolicy, Study3dVerdict, VerdictCheckReport, run_study_3d, render_turntable_sdf3,
  verify_study_3d_verdict}` runs 3-D adaptive octree CutFEM compliance topology optimization via
  `fs_topols::topopt3d::optimize_3d_cantilever`.
- **Same-bytes rendering:** `render_turntable_sdf3` reconstructs `fs_cutfem::sampled3::SampledSdf3`
  from the terminal `OptimizedSdfGrid3d` and traces four cardinal turntable frames using a certified
  outward-rounded Lipschitz bound derived from `SampledSdf3::derivative_enclose`, binding
  `turntable.sdf_digest` to `report.sdf_digest`.
- **Solver-free independent verdict checker:** `verify_study_3d_verdict` consumes only the retained
  `Study3dReport` and `Verdict3dPolicy` with zero solver invocations. It recomputes the BLAKE3
  certificate integrity digest, checks equal-material baseline feasibility and objective reduction,
  validates adjoint FD sign and accuracy, checks Goodhart finer-rung and independent body-fitted CSR
  Q1 cross-solve tolerances, and refuses `CertifiedL3` whenever geometric certification is disabled,
  absent (`Estimated`/`NoData`), or tampered.
- **No-claim boundary:** L3 promotion covers verified discrete residuals, conservative `quad3`
  domain-volume enclosures, exact discrete adjoints, and cross-representation agreement on the
  admitted PDE; it does not claim L4 experimental validation or cross-ISA bitwise identity.

