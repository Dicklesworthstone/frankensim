# Comprehensive Bridge Plan for FrankenSim

> **Plan status (2026-11-24):** Superseded as the active execution plan by convergence epic `frankensim-rc-1109-root-3gc12` (label `reality-check-2026-11-09`); retained as historical September 2026 bridge evidence.

## 2026-12-13 reality check

**A user can now describe, run and optimize a device. The next question is
whether a second engineer can act on the exported result.** A small numerical
residual, a completed search and a decision that survives variation answer
three different questions. Test those distinctions on the existing forced
oscillator, insulating slab and fin channel before adding more model families.

Start with two defects that affect the answer itself. A compiled probability
calculation missed a known percentile. The slab budget can understate the
effect of simultaneous changes. The original 3.35 W limit survives the
arithmetic check, but a closer limit exposes the gap. The numerical examples
below give independent controls for both repairs.

This assessment uses main at `d6e2ccac6cec28d03965265c80fc022aaa11aacf`.
The checkout also contained staged, unstaged and untracked work. The September
plan and December 11 observations below are historical. RC abbreviates
`frankensim-rc-1109-root-3gc12`, Sep abbreviates `frankensim-rc-root-q61wp`
and E abbreviates `frankensim-extreal-program-f85xj`. Other short IDs omit
`frankensim-`. The convergence epic remains the execution plan.

### What changed in two days

All twelve RC.17 tasks closed. The changes include dimensional admission
(`8d94330f62`), study work limits (`042df99f43`), uncertainty semantics
(`b8b2599d0c`), separate incumbent and terminal optimality diagnostics
(`9c4581e413`), and paid-prefix replay (`f19fcb6809`, `3053666497`).
The closure cites 8 study unit, 23 assembly integration and 12 script tests.
It also records split runs of the six studies, a card swap and a forced stop.
These are earlier runs. The defects below concern cases these checks missed.

The gallery now covers **35/35 assembly files** in 34 summary entries. All
61 input hashes and the runner hash in `examples/assemblies/summary-receipt.json`
match the reference commit. The receipt records ten refusals, clean replay and
idempotent resume. Among the 47 recorded outcome fields, including separate
analysis modes and excluding negative drills, **one passes and 46 are
indeterminate**. Only `slab_heat_limit` passes. All 46 lack geometry,
parameter, boundary-condition, model-form and measurement contributions.
Sixteen also lack roundoff and two lack discretization. These counts describe
engineering decisions. A test can pass by correctly withholding a verdict.

### Decisions to repair first

| Priority | Finding and consequence | Smallest useful change and proof |
|---|---|---|
| P0 | The tangent study can return the wrong probability even when the linearized model is exactly right. `study_assembly/engine.rs:4329–4540` switches quadrature at a width ratio of 0.01. Its high-dimensional test checks its inverse against itself. | Condition analytically on the widest uniform where possible. Control the integration error elsewhere or expose it as unavailable. Check probability and quantiles against an independent distribution across the switch. |
| P0 | Two variables with different names can write the same physical input. `spec.rs:1484,2025` checks names. `eval.rs:93–263` overwrites the same slot in declaration order. An optimizer or sampler can pay for a variable that does nothing. | Resolve each target once before evaluation. Reject duplicate physical destinations with both names and the field. Exercise source, geometry, joint, initial-state and discrete-card cases in both orders. |
| P0 | Resolving units can run the flow solver before admission. `spec.rs:455–467,1361` requests metadata before intersecting limits or checking memory. `assembly_run.rs:1922–1930` lowers the model. `fs-system/src/lowering/owners/cht.rs:464–486` creates a private gate and unlimited context, then `fs-lbm/src/conjugate/component.rs:347` calls `simple_flow`. | Determine static probe dimensions without a solve. Admit limits and grants before any numerical work. Charge necessary setup to the caller and propagate cancellation through lower, evaluate and resume. Keep the 32,768-cell ceiling. Count actual solver entries on refused calls. |
| P0 | A structurally sound package can report zero uncertainty without a measurement. `study_assembly/mod.rs:896–928,1134–1171` uses joules of energy imbalance as design dispersion and substitutes zero for missing residual or unavailable sample spread. `fs-package/src/lib.rs:3678–3725` adds that scalar to the error magnitude. | Keep energy balance as a diagnostic. Quantify the named output in its own unit or use the existing unquantified representation. Export the objective sense and target, constraint directions and UQ threshold with the chosen point. Test the decoded package and report without the solver. |
| P1 | The oscillator's search constrains final velocity. Its assembly requirement checks maximum displacement. The latter cannot certify the former. The fin study optimizes peak temperature at variable spacing, outside the quantity and geometry of the sole L4 comparison. | Carry the actual design constraint to the selected-point check. Show which inputs could change the decision and test a changed device. Keep the fin study Estimated and distinguish the validated heat-transfer comparison from a spacing recommendation. |
| P0 | The slab's three separate corner sweeps omit mixed terms by construction (`assembly_run/budget.rs:661–699,1294–1334`). The resulting intervals feed the decisive comparison. Model coverage is checked at the nominal faces. | Enclose simultaneous changes where the physics allows it. Without a bound on the interaction or support for the perturbed state, keep the sensitivity and withhold the joint conclusion. |

### Three independent checks a recipient can repeat

**Probability.** Take independent uniforms on [−1,1] and form
X = U₁ + b(U₂ + … + U₆). Conditional on the last five, the threshold for
the first uniform stays in [−1,1] for |x| ≤ 1 − 5b. Averaging the conditional
probability gives F(x) = (x + 1)/2 throughout that interval. The exact values
in the next table are therefore 0.95 and 0.9 for every row.

| b | Computed F(0.9) | Computed 95th percentile |
|---:|---:|---:|
| 0.00999 | 0.950000000000 | 0.900000000000 |
| 0.01000 | 0.950586944363 | 0.898918765644 |
| 0.01001 | 0.950586931977 | 0.898918771722 |

This is a compiled reproduction of the committed numerical functions in
isolation (`engine.rs:4284–4518`). At b = 0.01 they also give F(1.04) = 1.
The true upper tail is the volume of a simplex of deficits from the six
upper endpoints, 0.01⁶ / (6! × 2 × 0.02⁵) = 2.17014 × 10⁻⁷. A central
shortcut alone leaves that error. The finite Fourier integration at lines
4457–4478 loses the tail. Inverting the same approximate CDF can hide both errors.
The separate question of how accurately the tangent represents the nonlinear
device needs forward evaluations.

**Slab.** The sole recorded pass deserves the closest scrutiny. Use
`examples/assemblies/srm1453_slab.fsim`, its EPS pack and the independent
law in `scripts/e2e/assemblies.sh:402`. At the stated density and temperature,
k = 0.03354385 W/(m K) and Q₀ = k A ΔT / L = 3.122100707 W. Give the
inputs exactly their declared rectangular ranges for this calculation.
Set g = (0.2505/0.25)² × 0.01343/0.01318. The largest geometry effect is
Q₀(g−1), conductivity adds 1.5% and the face difference adds 0.5%.
Include the stated 0.005 W observation allowance once.

| Calculation | Upper value |
|---|---:|
| Separate deviations, Q₀(g + 0.015 + 0.005) + 0.005 W | 3.261501154 W |
| Simultaneous endpoint, Q₀ g × 1.015 × 1.005 + 0.005 W | 3.263179878 W |

Both clear **3.35 W** under that arithmetic. At **3.262 W** the separate
estimate clears the limit and the joint interval straddles it. This is an
analytic counterexample to treating the sum as an enclosure, without a CLI
rerun or a claim that the real board fails. Even holding ΔT fixed leaves
a 0.001079 W geometry–conductivity interaction. Further, the model-form
waiver at `budget.rs:832–856` requires ΔT = 20 K. Independent face variations
reach 19.9 and 20.1 K. Establish the actual dependence or restrict the
claim. The file describes the apparatus tolerances as assumptions.
An expanded uncertainty also needs its stated coverage interpretation.

**Oscillator.** A different device can expose a problem without changing the
physics code. For a step force from rest at t = 0.05 s let β = 4/(2m) and
ω = √(200/m − β²). Then v/F = exp(−βt) sin(ωt)/(mω) and
x/F = [1 − exp(−βt)(cos(ωt) + β sin(ωt)/ω)]/200. The 9 mm target would
take 14.83623 N at nominal mass. The 0.32 m/s cap binds first at
13.70924 N, giving x = 8.31634 mm. Change just the box length in the
description and carry the same unrounded load to the new device.

| Box length | Mass | v at the nominal limiting load | Limiting load |
|---:|---:|---:|---:|
| 99 mm | 1.9305 kg | 0.322926 m/s | 13.58502 N |
| 100 mm | 1.9500 kg | 0.320000 m/s | 13.70924 N |
| 101 mm | 1.9695 kg | 0.317126 m/s | 13.83347 N |

These are predictions for three declared cases. **13.5 N** clears the
velocity test in all three in the analytic model. Require agreement under
step refinement and show lost displacement alongside added clearance. No
continuous robustness, manufacturing distribution or measured performance
follows from three points. A useful second decision can be conditional even
while a physical requirement remains indeterminate.

### Vision checklist and work already owned

The sources here are the README sections on use, architecture, maturity and
limitations, the constitution §§7–16 and addendum, and the domain plans.
Priorities refer to work order. P0–P6 in the constitution describe historical
phases. H abbreviates `frankensim-epic-foundations-huq`. Paths beginning
with a crate name are relative to `crates/`.

| # | User outcome and source | Current assessment | Next evidence and owner |
|---|---|---|---|
| 1 | Build from declared pins, README Quick Start | **Unproven at this revision.** 201 manifests and 201 contracts, 179 native and 22 standalone. A working metadata graph omits standalone execution. | P0 · RC.1.1–.3, .1.5, vxnd3, w6rji. At the pinned revisions count compiled, executed, failed, ignored and excluded targets by feature group. Keep bootstrap and distribution evidence distinct. |
| 2 | Correct, reproducible kernels, §§12–14 | **Partial.** Focused quantity and evidence tests pass. No current dual-ISA determinism or cancellation result here. | P0 · H.21–.22. On each ISA compare one and several workers by exact bits, inject cancellation during a tile, drain and replay. Repeat ledger GC with pinned storage. |
| 3 | Geometry and import, §§7, 16 P1 | **Partial.** Strict faceted STEP and mesh admission exist. `fs-geom/src/sheaf.rs:1–21` explicitly limits the seam claim to samples. | P1 · H.10, E.6.11. Preserve units, groups and edge-specific certificates to the cooling solve. Try opposite winding and a hole between samples against an independent oracle. Time the preview at a stated resolution. |
| 4 | One assembly path, README Command Reference | **Working for retained examples.** Dispatch in `fs-cli/src/lib.rs:398–429` reaches six stages. `fs-ports/src/component.rs` defines v1 and `fs-system/src/system.rs:6505` advances the state. Ledger-backed scenes also have run/report/package/compare tests in `fs-cli/tests/system_ledger.rs:53`. | P0 · RC.11, .18.3. Prove admission before work and consistent probe metadata across file, script and resumed execution. Replace the obsolete AGENTS inventory statement that no CLI runs coupled assemblies. |
| 5 | Composition over pairings, AGENTS operating rules | **Partial.** A separate source count following `xtask/src/enumeration.rs:61–150` found 1,210 matching functions vs 1,200 and 113 traits vs 110 in fs-couple, 425 vs 424 functions in fs-material. The other five counts match. | P1 · RC.8.3, .10.5. Confirm with the native check, move live behavior to existing owners and connections, compare against retained references and keep the ceilings. |
| 6 | Study inputs and work limits, §§9, 11 | **Partial.** Unit checks now exist. Two writers and early numerical lowering remain possible. | P0 · RC.18.2–.3. Require zero solver entries on refusal and equivalent admitted studies in both variable orders. |
| 7 | Credible optimization and UQ, §§8.7–9.9 | **Incorrect on a numerical control.** The tangent CDF fails above. A valid gradient check cannot rule that out. Marginal corner estimates also miss joint changes. | P0 · RC.18.1, .5. Compare against analytic laws, carry missing terms and distinguish a probability model from an enclosure. |
| 8 | A decision at the selected device, README Study | **Partial.** The assembly's evaluation and the study constraints can describe different quantities. | P1 · RC.18.6. Change geometry, check the actual signed velocity margin at the incumbent and compare to the independent solution above. |
| 9 | Portable evidence and revocation, §11 and addendum | **Partial.** Structural checking exists. Dispersion and missing question fields can mislead a recipient. Trusted-root and release-capability checks in fs-checker are separate operations. | P0 · RC.18.4, ext-epic-gov-rjoq.7.4 and .7.6. Decode without a solver, compare the exact question, then try a substituted root, revoked support and altered artifact. |
| 10 | Cooling from an imported device, Journey A | **Partial.** The seven-stage path exists. The registered conduction receipt still predates its producer. A verified mean cannot bound a peak on its own. | P1 · Sep.7, .11, E.6.11. Re-run base and refined solutions, material change and missing-card refusal. Check all eight terms with the same quantity through export. |
| 11 | Experimentally anchored cooling, README L4 | **Working in a narrow domain.** Four mean Nusselt comparisons at fixed geometry pass. Spacing and peak-temperature transfer are unproven. | P1 · RC.17.11 closed the original comparison. RC.18 tests scope at a new width and the value of the design objective. |
| 12 | Shape optimization, §§9, 16 P2 | **Partial.** The raw-SDF example and feature-gated `sdf3-study` path have different scopes. | P1 · H.11, Sep.15, .19. Carry the composed error to the chosen shape, check gradients independently and re-evaluate volume and loads at finer resolution. |
| 13 | State-dependent materials and new domains | **Partial.** Lowering consumes material and interface packs. Static assignment alone cannot prove causal state updates or general mechanism closure. | P1 · RC.11.11, material-reality-ui2if.1.5, .1.8, .8.13, ext-e1-test-battery-2rqi. Heat, unload and change a specimen, check atomicity and operator invalidation. Require independent closure and dry-contact controls before the Geneva progression. |
| 14 | Instruments and music building blocks | **Partial.** All 28 descriptions exist. A kept grade can describe older inputs. Generic engine replacement and perceptual equivalence remain open. | P1 · RC.10.1, .11.14, .12.5, .12.7, .12.8.5. Bind rendered pressure to exact inputs, compare excitation and decay with same-binary controls, then held-out notes, blind Q4 and phrase Q5. |
| 15 | Browser, Flyer and robotics | **Partial.** Real bindings and trajectories exist. `fs-runtime/src/robotics_world.rs:5491,7024,8013` reaches preparation and stepping. Earlier rigid and flex parity has limited revision scope. | P1 · RC.13.1–.4, lhv7v.6, Sep.29, .33. Compare the shipped artifact to native trajectories through contact, perturbations and replay. Separate assistance from unassisted flight and test an output that was never an input. |
| 16 | Kitchen design and native clients | **Partial.** Kitchen Lab executes. `kitchen-claims.json` has 19 ungated rows, zero live defaults. SwiftUI and the Rust bridge need runtime qualification. | P1 · 2scha, jm0o9, hzfis.17, Sep.32, .64, .66. Compare identical appliance inputs, then held-out measurements. Keep the pre-operational boundary. Verify export, motion and accessibility across the three Apple layouts. |
| 17 | Throughput and allocation, §14 | **Unproven today.** The September rebaseline under Sep.28 stands. Five one-thread debug receipts mark the machine axes implausible. | P1 · RC.15.4, H.21. Separate setup, accepted steps and output costs. Compare matched release workloads with a credible bandwidth denominator within owner limits. |
| 18 | Vessel, frame and aircraft, §§15–16 P3–P5 | **Partial with a placeholder.** `fs-flagship-e2e/tests/e2e_battery.rs:272–359` has smoke tests. Ignored MID at 1634 runs a pour and one aircraft refinement. FULL at 1659 calls a 200-member fragility helper checking only the count. | P2 · H.12–.14. Seek independent pour mass and trajectory, frame fragility coverage under stopping, and screened versus refined aircraft ranking. Keep `tests/production_scale.rs:633` separate and respect the resource cap. |
| 19 | Render real outputs and allocate error, §§10–11, 16 P6 | **Unproven across campaigns.** An image or a reduced Euler-disc decay run cannot show physical calibration or better budget allocation. | P2 · 44gd, epic-lumen-qfx, euler-disc-emergent-flagship-t6314, H.15, epic-gauntlet-6nb.7. Render the actual ledger field, compare equal-cost planner and manual choices on the three campaigns, challenge certificates under drift. Keep [M] flagged off absent evidence. |
| 20 | Supported distribution, README maturity | **Unproven.** Of 34 registered capabilities, 16 are L1, 17 L2, zero L3, one L4 and zero L5. | P2 · E.18. Require an install-to-decision demonstration on named platforms, a support owner and a migration period. |


### What the evidence supports

**Cooling.** The new Level C receipt names `eaf9d139020a`, binary
`3fdda0782eb0`. RC.17.11 records 12/12 maturity tests and negative controls.
I recomputed (computed Nu / measured Nu − 1) from the retained points in
`data/vv-corpus/level-c/receipts-v1.jsonl`. For Re 820, 1200, 1600 and
2000 the errors are **+7.59%, +9.81%, +8.08%, +6.49%**. All four are high.
The project allowance is 0.03 + 0.52 × 0.052 + 0.15/Nu + 0.52 × 75/Re.
The narrowest clearance is 2.47 percentage points at 1200. The reported
last-grid mean drift is 0.0249%. Refinement alone is unlikely to explain
the signed discrepancy. Keep that uncertainty visible before ranking designs.

`examples/studies/heatsink_fin_spacing_study.fsim` moves the channel
half-width from an initial 0.93 mm within [0.70, 1.10] mm. At fixed inlet
speed the Reynolds number also changes. Its objective is final peak
temperature. The assembly's cap is a time maximum at the same temperature
as the imposed 313.15 K base. Check whether the ranking survives refinement
and whether that quantity can distinguish useful cooling. If the ranking
does not resolve, state that. A new physical claim needs measurements of
the new quantity at the proposed geometry.

**Existing designs worth reusing.** The cooling-network selector in
`fs-cli/src/uq_command/execute/design.rs:37–133` binds the finite candidate
family, allocates alpha across it and distinguishes qualified from selected
when a preferable candidate is unresolved. The scan study in
`fs-ascent/src/scan_design/constraints/value/scenarios.rs:195–271` retains
each case's residuals and constraint offsets. These are useful precedents
for comparing the three oscillator cases. Keep the descriptive inputs and
generic run path. A weighted mean across cases cannot establish a per-case
limit. The projected response optimizer in `fs-topopt/src/sdf3/response/projected.rs`
and batch probe planner in `fs-assimilate/src/groups/stream/design/batch.rs`
also separate proposed designs or measurements from their actual evaluation.

**Music.** `instrument-claims.json` has 23 green, 49 ungated, one refused
and zero live defaults. Of 2,237 grade records, 177 were kept across 26 of
28 families, 129 tuned and 48 held out. Duduk and snare lack kept rows.
For 47 held-out version-7 rows across 22 families the descriptor counts are
348 within the observed range, 228 outside, 116 without a reference and 18
unvoiced entries marked inapplicable. Recomputing the family directory
hashes using the reference revision's `grade_ledger.py:124–140` over tracked
paths matched **24/177 kept and 6/47 version-7 held-out**. A directory can
change for reasons unrelated to a rendered note. That mismatch limits reuse
of the historical grades. An audible regression would require a listening test.
RC.12.8.5 already addresses the binding. Prioritize a reproducible held-out
phrase on the actual binary over extra tuning on the graded notes.

**Robotics and flight.** The RC.17.12 closure at `57edd8dcec` reports
560 pose and 640 sensor values matching bitwise on the rigid trajectory,
plus 210 pose, 180 sensor and 720 node values on the flex trajectory.
The runtime has changed since. On an existing local Flyer WASM artifact
(`34db5437a949`, build revision unknown), Kitty Hawk Dec 17 at 27 mph
left the rail after 5.033 s with assistance off and on. At 6.133 s the
heights were 2.977 m and 2.751 m respectively. The registry's shortfall
description, the app's 5.37 s statement and these observations need explicit
build, input, gust and ground-effect settings before comparison. See
`fs-flyer-wasm/src/system.rs:972,3487,5470,5659`. This establishes behavior
of that binary only. It cannot establish historical flight accuracy.

**Performance.** The September P0 decision accepted measured GEMM fractions
of 0.39 and 0.33 on the two platforms. The original 0.75 in §14.1 remains
a stretch target. The five retained coupled runs in
`perf-baselines/coupled-workloads/` range from 0.731 s for the piston to
21.399 s for the voxel channel. The piston record counts 14,298.675
allocations per step over the measured workload. Check the counted region
against the warmed driver before interpreting that number as a regression.
A debug run on a loaded machine cannot establish a release speedup.

### Verification boundaries on December 13

| Evidence | Result and scope |
|---|---|
| Source and tracker | Read AGENTS and README in full, surveyed 36 plan, design and specification paths and traced representative implementations, tests, stored results and recent changes. This is a risk-based review. A clean keyword or syntax search for unfinished macros in the driver cannot establish completeness. |
| Cargo | Locked offline metadata resolved 181 workspace members including xtask and 464 packages in the working tree, which also contained untracked fs-kinematics work. The committed inventory has 6,827 test sources under crate test directories, the index had 6,808 and the README listed 6,803. |
| Native focused run | **101/101** across seven integration targets, one job and one test thread. `cargo ltest -j 1 --offline --locked -p fs-qty -p fs-evidence --test conformance --test uncertainty --test useful_bound --test electrical_kinds --test falsify --test balance` under a 110 s timeout. Neither this run nor the isolated CDF reproduction exercised the native CLI. |
| Node on checked-in WASM | **13/13** selected cases. Kitchen Lab engine 5/5, Pocket Watch layout, replay, readouts and convergence 4/4, Steam Turbine engine and worker geometry, power, clock and overload 4/4. No browser interaction, fresh WASM build or Apple device run. |
| Public deployment | The [public build record](https://frankensim.org/fs-wasm/BUILD.json) identifies November 26 revision `c45e5a3723` with an extended lock. Both served JS and WASM SHA-256 values matched it. This checks artifact identity only. |
| Native qualification | DSR recognized the repository. The dry run was stopped at 126 s during index enumeration. The sibling verifier timed out at 30 s. All seven sibling tips descended from and differed from their pins. RCH attempt `30152259505487945` stopped at transfer with exit 120. No current pinned suite, release or full gallery rerun. The root suite receipt records 7,621 passed, 95 failed and 38 ignored on dirty `88b188833608` on August 1. Those results cannot diagnose the present tree. |

**Two records need reconciliation.** RC.17.10 cites binary `69fa2b91bbfe`
and byte agreement with `d4207bf20f`. The retained gallery there and at
the reference revision names `338638293180`. The runner writes the digest
into `source_identity` at lines 113 and 1040. Identical numerical results are
possible. Full byte identity across different embedded digests is not.
Compare the numerical payload and the producer metadata separately on the
next affected run. The README schema table lists project/assembly/ledger
versions 17/1/20. Policy declares 18/2/21 and also lists kitchen v1. The
limitations section denies registered cooling evidence, while the registry
grants the narrow L4 above. Recheck replay and GC at the pins before
repeating old failure claims for closed 4fs7g and f2jag. These corrections
belong to RC.3.2.


### Would closing the existing backlog deliver the vision?

**No.** At intake, Beads held 4,921 issues excluding tombstones. Of these,
2,384 were closed, 1,186 deferred, 1,102 open, 196 in progress and 53
explicitly blocked. The convergence family had 173 closed, 51 open and
13 in progress. Of the last 100 crate-touching commits at the reference
revision, 24 touched fs-runtime, 16 fs-runtime-wasm, 15 fs-control, 11 each
fs-mbd and fs-cli and 9 fs-contact, with overlap. Robotics is landing
quickly. Assign the next available study work to the decision errors above.
There is no defensible finish date from task counts.

The review found broad owners for all 20 goals but no direct open coverage
for the specific counterexamples above. **RC.18** adds the missing work.
The two existing assignments RC.3.2 and RC.8.3 carry the documentation and
enumeration findings. Keep owner-retired Sep.40–.43 deferred. Even a
completed software backlog cannot supply uncollected physical observations,
blind listening outcomes or a support commitment.

| Order | Change → companion check | What must be different for the user |
|---|---|---|
| First | .18.1 → .18.7 | Correct the reproduced probability error. Run the six-input slab tangent with k half-width 0.015 Q₀ in output units, geometry fractional widths 0.015 b and face widths 20 × 0.015 b K. Check against the independent distribution. |
| First | .18.5 → .18.11 | Enclose joint changes or withhold a verdict. For positive products, telescope the changes one factor at a time, bounding each against previously varied factors. Charge each interaction once. Check both inequality directions. |
| First | .18.4 → .18.10 | Export an exact question, signed comparisons and dimensionally meaningful evidence. Change a nonbinding threshold by less than display precision and detect it after decode. |
| First | .18.2 → .18.8 | Identify conflicting writes before a solve, including `velocity-x` and `velocity_x` in `eval.rs:490–515`. Retain independent fields. |
| First | .18.3 → .18.9 | Count actual solver calls on denial, cancellation, partial explanation and restart. At `engine.rs:153–162,856–881` restoring a previous winner can call the physical evaluator outside the search count. Account separately for actual reconstruction and logical evaluations. |
| Then | .18.4 → .18.6, then .18.5 + .18.6 + .18.10 → .18.12 | Compare the oscillator at three lengths on one identified binary. Show the constraint even if the base assembly declares no requirements. Keep the numerical conclusion apart from the physical evidence still missing. |
| Then | .18.3 + .18.4 → .18.13 | Check a changed fin spacing, its operating point and the ranking against refinement. Expose the limit of the original experimental comparison in the exported result. |

Start with **.18.1** for the shortest reproduced failure and **.18.4** for
the most downstream work. Coordinate edits to the admission code shared by
.18.2 and .18.3. The label `reality-check-2026-12-13` has 14 open records
with zero cycles. `br ready` lists the five independent fixes. The filtered
`bv` plan includes their parent as a sixth actionable record and eight
waiting for dependencies. Use the existing assembly and study tests, retain
their refusal cases and compare actual work across interruption. None of
the proposed repairs has been implemented as part of this assessment.

## 2026-12-11 reality check

**FrankenSim can run a described device and optimize it. Can an engineer trust
the resulting decision? Only for a narrower set of questions than the study
interface admits.** Prioritize the decision a user receives over another
device family. The shortest useful demonstration is a constrained oscillator
and an uncertain slab, each taken through a real interruption, report, package
and independent numerical check. Keep the historical September plan below.
The execution record remains in Beads.

**Scope.** Source reference `4384c8563b76405c672d186c0f3609e138180e85` on
shared main. The checkout moved from `44f7fb926d` during inspection and included
peer edits. Observations of the working tree, prior receipts and tests of
existing binaries have different scopes. This review makes no clean-build
claim. In the tables, RC means `frankensim-rc-1109-root-3gc12`, Sep means
`frankensim-rc-root-q61wp`, E means `frankensim-extreal-program-f85xj`.
Other short IDs omit `frankensim-`.

### What can go wrong in today's answer

| Priority | Finding from source | Counterexample and repair | Work and proof |
|---|---|---|---|
| P0 | `fs-cli/src/study_assembly/eval.rs:725–770` uses the numeric target and constraint limit. The UQ comparisons in `engine.rs` also take only the value. The parser retains dimensions, but these comparisons lose them. | Changing the slab limit from 3.35 W to 3.35 K leaves the scalar comparison identical. Resolve each statistic's dimensions before ledger admission, including Hz for beat frequency. Exercise the same refusal through FrankenScript and replay. | RC.17.1 → .17.8 |
| P0 | `engine.rs:781–1023` plans draws separately from the study evaluation limit. The anytime callback has no wall check. `mod.rs:305–309` drops the UQ invocation override. Study memory and grants are recorded while `eval.rs:307–309` carries the model's settings. | Ten QMC draws with two replicates become two groups of eight. With a ten-evaluation cap the plan must change or refuse before starting. Check products for overflow, bound allocations, validate required grants and stop before the next unaffordable evaluation. | RC.17.2 → .17.8 |
| P0 | `engine.rs:1025–1121` evaluates tangent compliance once at the initial point. Mixed card inputs fall out of the propagated variance. A nominal decision, propagated spread and interval half-width are presented as probabilities or standard errors. | For uniform X on [0,2], Y = X, start 0.25 and limit 1, the formula gives mean 0.25 and probability 1. The correct values are 1 and 0.5. Report unavailable statistics explicitly. Propagate all requested inputs or refuse the unsupported combination. | RC.17.3 → .17.9 |
| P1 | `engine.rs:214–226` independently checks the objective but only computes the constraint derivatives. Lines 324–354 can announce KKT convergence without a complementarity test. `mod.rs:351` takes the final residual from the last iterate while the report also presents a separately selected best point. | Verify each derivative against the forward evaluator, including the constraint sign. For minimize (x−2)²/2 subject to x ≤ 1 expect x = 1 and multiplier 1. A positive multiplier on a slack inequality must fail. Identify which point owns each residual and verdict. | RC.17.4 → .17.9 |
| P1 | `engine.rs:265–295` recharges the current evaluation and resets search history on resume. `mod.rs:155–166` only restores a design checkpoint. The oscillator test checks eventual convergence. | Resume after one accepted step and compare with uninterrupted execution at the same cumulative work. Preserve step and penalty history and stochastic prefixes. Compare the physical trace separately from expected differences in ledger lineage. | RC.17.2 → .17.5 → .17.10 |

These are source findings and arithmetic counterexamples. They are independent
of whether the existing examples have passed. An installed CLI reproduction
was unavailable during this review.

### Vision checklist and sequence

The test is the constitution's opening mission and §§13–16, the evidence
addendum, and the narrower owner decisions recorded in AGENTS.md. The
original P0–P6 phase exits remain useful tests even where delivery was
reordered. A row marked partial has working pieces and an unmet exit. The
final column names the next observable outcome and its existing owner.

| # | Goal | Evidence and remaining gap | Next acceptance test |
|---|---|---|---|
| 1 | Reproducible build and distribution | **Unproven at tip.** 179 native + 22 standalone crates. The November census closed g7u99. The only root suite receipt is from August 1, with 7,621 passed, 95 failed and 38 ignored. Those counts cannot diagnose December. | RC.1.1–.3, .1.5, E.13.3 and vxnd3. Run pinned feature groups and standalone targets within host limits. Count excluded and never-built targets separately. Prove the bootstrap from a clean distribution. |
| 2 | Deterministic, cancellable, performant numerics | **Partial.** Sparse and solver artifacts passed focused tests. Five coupled receipts are historical, on a contended debug host. A warm allocation count says nothing about time to solution. | epic-foundations-huq.21, epic-substrate-wf9.13, RC.15.4. Pair bitwise and cancel/drain runs with representative release workloads. Record actual throughput against §14.1 by ISA, shape and memory bandwidth. Do not project eight-core results to a full host. |
| 3 | Geometry to mesh to typed boundary conditions | **Partial.** Strict triangular faceted STEP and caller-declared units and groups reach the import path. Sample agreement in fs-geom cannot establish continuum closure. | E.6.11. Run the STL and STEP controls through quarantine, assignment and cooling. Refuse wrong units, ambiguous topology and unsupported geometry. Keep the original P1 continuum claim separate. |
| 4 | One described device, generic execution | **Partial, substantive.** The old AGENTS table misses the working assembly path. See fs-cli/src/lib.rs dispatch_run, assembly_run.rs:119–151,436,899, fs-system/src/lowering/owners.rs and fs-ports/src/component.rs. The CLI uses fs-system directly. It need not execute the same host wrapper as WASM. | RC.11, .11.11, .17.10. Add a material or geometry perturbation using only data. Check changed probes against an independent law, the energy account, typed refusals, resume and two-ledger replay. |
| 5 | Composition replaces custom pairings | **Partial.** The migration ledger records families and legacy references remain by design. fs-couple exceeds the committed ceiling by 10 functions and 3 traits. | RC.8, .8.3, .10.5. Trace the offending declarations to their callers, reuse owner components or interface laws and preserve the reference outputs. No baseline increase or unapproved removal. |
| 6 | Thermal design decision from a real import | **Partial.** Seven stages exist in solve.rs:869. The base heatsink lacks discretization evidence. The ladder's decision is Estimated. A Verified volume mean is a different quantity from the peak. The conduction receipt at b98d4c1ff predates the producer lane at 7115a1b63c. | Sep.7, .11, E.6.11. Replay base, ladder, changed conductivity, missing card and missing requirement through the same CLI. Compare eight terms, verdict and package with the independent checker. Retain a fresh integrated receipt before restoring L3. |
| 7 | Experimentally anchored thermal prediction | **Working within retained scope.** The four original fin points pass the declared envelopes. Code in the energy and Krylov paths changed after the run. No data here establish peak temperature, pressure loss or a new fin spacing. | RC.17.6 → .17.11. Repeat the four points on three grids and require pointwise agreement, correct binary and data identity. A 12% error at Re 2000 must fail even though the largest allowance elsewhere is 14.46%. |
| 8 | Optimize and quantify uncertainty over a described device | **Partial with decision defects.** Six worked studies and the projected adjoint, derivative-free and sampling routes exist. Closed RC.11.12 reports seven passing tests at the time. The cases above reach beyond their assertions. | RC.17.1–.5 → .17.8–.10. Require both numerical controls and the real CLI. Exercise pressure on the budget, unsupported gradients, changes to cards, checkpoint restart and a solver-free report read. |
| 9 | Synthesize geometry under constraints | **Partial.** Thermal-hole and bracket studies change geometry. The adaptive 3-D path requires sdf3-study. A completed iteration budget cannot establish feasibility or global optimality. | Sep.15, .19, epic-flagships-mye.1. Re-evaluate the chosen design on an independent finer discretization, check load and volume changes, constraints, sensitivity and the gap between optimization and validation. |
| 10 | Evidence survives storage and checking | **Partial.** fs-checker distinguishes check_against_root and check_for_release_with_capabilities. The upstream GC issue f2jag and study timing issue 4fs7g have closure evidence, contrary to the README. That evidence does not establish today's complete ledger health. | epic-foundations-huq.22 and ext-epic-gov-rjoq.7.2–.6. Re-run GC and replay at pins. Test an independently supplied root, changed input, rejected authority and revoked support through the actual consumer. |
| 11 | Material state changes coupled behavior | **Partial.** Material and interface packs, explicit probe units, owner registration and selected contact/thermal transfers exist. They do not imply all properties describe one specimen at every state. | material-reality-ui2if.1.5, .1.8, .8.13 and RC.11.11. Switch a material, heat and cool it, invalidate dependent operators and verify conservation, out-of-domain refusal and a held-out observation. |
| 12 | Instruments emerge from descriptions | **Partial.** 28 description files, 26 families with kept grades. RC.10.1, .11.14 and .12.5 still separate library extraction from replacing bespoke engines. | RC.12.7 and Sep.24. Compare a same-binary control, excitation, loss and held-out notes by family. Require the planned blind equivalence and phrase tests for Q4 and Q5. Keep the clarinet tone-hole study dependent on woodwind lowering. |
| 13 | Browser mechanics and robotics | **Partial.** Actual watch and turbine payloads execute. The flyer site responds. Robotics import, history and contact are real, but the optional binding reaches directly into three owner crates. Neither a model load nor an oracle deck establishes general simulator parity. | RC.13.1–.4, p2rwh, lhv7v.6 and RC.17.7 → .17.12. Preserve features through the runtime API. Compare native and built WASM trajectories and refusal cases. For the Flyer require sourced launch inputs and measured residuals with scripted aids separated. |
| 14 | Kitchen engineering and native clients | **Partial.** Kitchen engine tests exercise real WASM. kitchen-claims.json lists 19/19 rows ungated and zero live defaults. Apple SwiftUI and ios/rust provide source, without fresh device proof here. | 2scha, jm0o9, hzfis.17 and Sep.32, .64, .66. Compare identical appliance inputs through CLI and browser, then held-out measurements. Require snapshot, motion and accessibility checks on all three Apple layouts. |
| 15 | Render and validate full campaigns | **Unproven beyond bounded cases.** The flagship suite explicitly distinguishes smoke from mid/full. The Euler campaign uses reduced decay assumptions and has no physical calibration. | epic-lumen-qfx, epic-flagships-mye.5 and euler-disc-emergent-flagship-t6314. Compare quantities against independent references before raising fidelity. Require held-out experimental data for physical predictions. |
| 16 | Supported product | **Not established.** No L5 entry, supported platform matrix or current release proof was found. | E.18 follows the release and domain qualifications. Require a named owner, a migration promise, documented support period and an install-to-decision demonstration. |

### Evidence behind the decisions

**Do the existing Beads finish the mission? No.** Before this review the
tracker had 1,106 open, 176 in progress, 53 explicitly blocked, 1,186
deferred and 2,313 closed issues, plus 33 tombstones. Of 164 entries under
RC, 132 were closed. Neither those closures nor the number of source files
measures how many users can obtain a sound decision. Of the last 100
crate-touching commits at the reference revision, 50 touched fs-runtime,
30 fs-runtime-wasm and four fs-cli, with overlap. There is substantial
robotics work in flight while the decision issues above lack direct tests.

RC.17 covers the specific gaps I could not match to active work. Start
with .17.1–.3 in the study driver. Sequence edits to the shared engine,
then check constrained optimization and resume. The Level C and WASM repairs
can proceed independently. The filtered December graph has 13 records, seven
actionable including the parent, six waiting on prerequisites and zero cycles.
No projected finish date is credible from this backlog. Completing it still
would not supply experimental specimens, human listening decisions, physical
holdouts or a support commitment. Keep the four owner-retired v1 areas in
Sep.40–.43 deferred. Do not manufacture new assignments for those choices.

**Assembly coverage.** The runner now checks the tracked file set
(`scripts/e2e/assemblies.sh:1026`). Commit `cd849f245f` reports a successful
35-file continuation on binary `44775b5fd2` using 29 prior case outputs.
`examples/assemblies/summary-receipt.json` instead records 22 keys covering
23 files, a clean replay, idempotent resume and ten refusal drills. Of 45
recorded input digests, 44 still match. The changed file is
`fuel_pin_reactivity_step.fsim`; the runner digest also differs. Only 22 of
35 current assembly files therefore have matching bytes in that summary.
This explains the discrepancy without claiming that the other 13 failed.

**Thermal evidence.** Recomputed from the retained points and the digitized
table in `data/vv-corpus/level-c/pires-fonseca-2024`. The source PDF's Table 4
gives the endpoint uncertainties and equation 15 supplies the 0.52 exponent.
The script adds 3% + 0.52 × 5.2% + 0.15/Nu + 0.52 × 75/Re. This is the
project's comparison rule. The paper did not publish those four combined
pointwise limits.

| Reynolds number | Measured Nu | Computed Nu | Absolute relative error | Allowance |
|---:|---:|---:|---:|---:|
| 820 | 3.75 | 4.034698 | 7.59% | 14.46% |
| 1,200 | 4.50 | 4.941601 | 9.81% | 12.29% |
| 1,600 | 5.25 | 5.674237 | 8.08% | 11.00% |
| 2,000 | 5.90 | 6.282864 | 6.49% | 10.20% |

All four overpredict. The mean changes 0.02486% between the last two grids.
The recomputed point hash and recorded binary identity agree across the
corpus and CLI receipts. The producer checks points, but the admission code
in `xtask/src/maturity.rs:919–1009,1269–1301` checks aggregates and the
executed stage separately. The distinction matters when a receipt changes.
The only registered L4 is this cooling-cht comparison at `b39034c040`.
Of 34 registered capabilities, 16 are L1, 17 L2, none L3 and none L5.

**Music.** Of 2,237 rows in `data/instruments/grade-ledger.jsonl`, 2,060
are superseded. Of 177 kept rows, 129 are tuned and 48 held out. On the 47
held-out instrgrade-7 rows from 22 families, the strict tally is 348 inside,
228 outside and 116 without a ruler. The remaining held-out row used
instrgrade-4. The two description directories without kept family rows are
duduk and snare. These are descriptor counts with unequal family weights.
They cannot answer whether a listener can distinguish the recordings.

**Verification on December 11.** Existing executables were run with a single
test thread and bounded time. No source rebuild, fresh CLI gallery, simulator,
release, independent physical experiment or full workspace run is implied.

| Executed artifact | Result |
|---|---|
| `target/debug/deps/fs_sparse-7da26e89104a4367`, `fs_solver-0e333a78becec04d` | 89/89 and 78/78 |
| `fs_fsim-72e3cb023c609e1c`, `fs_runtime-0df03262d2d972ee` | 43/43 and 16/16 |
| `robotics_oracle_deck-ae6f3b6197547e04`, `pawl_catch-0ed42e77f657f373` | 10/10 and 2/2. The latter took 148 s. Neither this nor the solver's initial 70 s timeout is a current-source failure. |
| Node against checked-in WASM | Kitchen Lab wasm_engine 5/5. Watch layout and replay 2/2. Turbine geometry and nominal balance 2/2. Both broader watch and turbine runs timed out at 155 s. |
| Deployed [flagship build record](https://frankensim.org/fs-wasm/BUILD.json) | Both fetched artifact SHA-256 values match the November 26 deployment from c45e5a3723. That build used a separately extended lock. No browser interaction or deployment of the December sources verified. |
| Existing `target/debug/xtask`, separate checks | Passed check-schemas, check-maturity, check-layers, check-deps and check-contracts. Failed check-docs, check-apps and check-enumeration. |

RC.3.2 should refresh the five missing test paths (6,808 versus 6,803),
the project, assembly and ledger versions (18, 2 and 21), the missing kitchen
schema and the conflicting cooling and grade claims. Keep running counts
separate from the generated inventory. RC.3.4 should reconcile older ticket
text with exact new evidence before changing statuses.

`dsr repos info frankensim` succeeded. `dsr quality --tool frankensim --dry-run`
timed out at 45 and 110 seconds without a run log. The full quality lane was
not started. `sbh check --need 20G` refused with 5.9 GiB free.
`scripts/ci/checkout_constellation.sh --verify-only` timed out, including
the retry with the explicit parent. Separate Git ancestry checks found
all seven pins were ancestors of the observed heads. Cleanliness remains
unknown. Use a qualified pinned environment without resetting shared siblings.

| Sibling | Expected pin | Observed head |
|---|---|---|
| asupersync | 7a0f2f55047c | 35f985305401 |
| franken_networkx | ab73033517f4 | cf57d7ea372e |
| franken_numpy | 9b6b5828317d | 4cfec83fc9d1 |
| frankenpandas | 38a4b26fe652 | e8debd283dbf |
| frankenscipy | 44c93c16bd84 | 6639bc6723cb |
| frankensqlite | d5c68ea3ab4a | edc53b778b75 |
| frankentorch | 74df606bd5f1 | 05300d36e211 |

---

## September 2026 bridge plan (historical)

**Status:** refreshed 2026-09-24 against `6c33d6a18` (delta below); previously refreshed 2026-09-04 against `34f9fc0a8d2dc1e03b5d215db13aae76436d889a`. The current execution delta below supersedes the dated September 1–3 status statements; earlier measurements remain historical evidence.
**Inputs:** `docs/REALITY_CHECK_2026-09-01.md` (Phase 1: where the code really is), the steering epic `frankensim-rc-root-q61wp` (.1–.43, label `reality-check-2026-09`), the five owner decisions of 2026-09-01, and the landings of 2026-09-01/02: the report stage and `run`; the finned heatsink solving seven stages; the fs-mesh facet-recovery fix; the A8 gap-table truth fix.
**Purpose:** the Phase 2 document of the reality check — a plan that closes **every** gap between `COMPREHENSIVE_PLAN_FOR_FRANKENSIM.md` (plus its addendum) and the code, granular enough that each item becomes a self-contained bead and no reader needs this document afterwards. The plan is the measuring stick; the code is the ground truth; every item names the code it starts from.

---

## Current execution delta — 2026-09-24 (supersedes the 2026-09-04 delta below)

Phase 1 evidence: `docs/REALITY_CHECK_2026-09-01.md`, section "Refresh — 2026-09-24".
New beads: `frankensim-rc-root-q61wp.67`–`.78` (label `reality-check-2026-09-24`).

**Reading of the gap.** In three weeks, ~1,120 commits added about 239k crate lines. Most of it is
breadth on side surfaces: the `cooling-network` JSON lab, 2-D study variants, and
percussion/grand-piano synthesis. Much of it was committed without being compiled.
Meanwhile the product answer has not moved. The Journey A QoI still reads
`293.363 K, margin 59.79 K, indeterminate, 8 of 8 budget terms NO-DATA`, the same as
on 09-03. The next month's rule is **convergence before breadth**: every change must
either restore verification or turn a NO-DATA budget term into a number on the
product path.

| Order | Bead | What | Why it is first |
|---|---|---|---|
| 0 | .67 | Make the 15 non-compiling targets compile; run the suites they hid | Proof is absent while tests do not build (fs-conduction and fs-couple lib tests, 5 cooling test targets, 1 marquee product bin) |
| 0 | .69 (owner) | Verification lane for the no-Cargo remote committer | Stops the recurrence; `.67` alone would be undone within days |
| 0 | .70 (owner) | One cooling product: `.fsim` pipeline (recommended) vs cooling-network lab | Dictates where `.72`/`.74` land |
| 1 | .68 | Native execution sweep of everything landed unexecuted since 09-13 | The code exists but has no evidence yet |
| 1 | .71 (completes .44) | Discretization term: goal-error adaptivity on the conjugate/interface heatsink; tolerance on the temperature rise | NO-DATA to Estimated number |
| 1 | .73 | Algebraic term = exactly `zᵀr_k` from the existing adjoint; roundoff from an interval residual | Two NO-DATA terms become measured at almost no cost |
| 1 | .72 (extends f85xj.6.7) | Parameters term: `.fsim` uncertainty through real solves; adjoint control variates for the mean; `BernoulliMixtureCs` anytime-valid P(compliance) | Replaces "P = 0.375 from n = 8" with a decision-grade statement |
| 1 | .75 | Marquee convergence: feasible terminal design, binding stress limit, per-iteration FD gate, independent body-fitted elasticity oracle | The 2-D level-set study runs but ends infeasible and reports `completed` |
| 1 | .78 | Re-retain the L3 receipt from a real checkout; refuse receipts from rch-synced or dirty trees | The only L3 fails its own ancestry gate |
| 1 | .77 (owner) | Percussion/piano: sanction, freeze, or move out of fs-couple | A third of recent insertions sit outside tracker, registry, CI and listening |
| 2 | .74 | Port radiation into `.fsim` (the first lab-to-product port) | Physics exists only in the lab |
| 3 | .76 | Consolidate study surfaces (5 bins, ~10 optimizers, 12+ schemas) | Only after `.75` |
| next | .11 (open) | Equilibrated-flux guaranteed bound | Last term before a Verified discretization colour |

**Still not coverable by code:** the `geometry` and `model-form` terms need as-built
and experimental data. They remain honest NO-DATA until the owner supplies measurements.
With the six terms above filled, the QoI verdict becomes a real, if Estimated, decision.

**Frozen until the P0/P1 rows land (recommendation):** new cooling-network features, new
study variants and schemas, and new instrument features. Owner decisions `.70`/`.77`
formalize this.

---

## Execution delta — 2026-09-04 (historical)

The immediate goal is two usable engineering journeys: a cooling decision whose
uncertainty is honestly quantified, and an admitted design study that actually
changes geometry through physics and optimization. Cooling already executes
seven stages and exports retained reports/packages. Rebuilding that pipeline
would waste the progress. The remaining work is in its numerical producers and
in the unshipped study producer.

### Delivery order and ownership

| Order | Existing owner | Landed and preserved | Remaining implementation and direct proof |
|---|---|---|---|
| 1 | q61wp.20, q61wp.16 | Study grammar, tracked example, default scalar CutFEM radius optimizer, Armijo search | Compile the CLI producer against actual APIs; run under budgets/cancellation and retain recoverable iterates. Complete the separately promised free-boundary elasticity topology loop; a scalar radius study is a useful first slice, not that completion. |
| 1 | q61wp.44 | Optional constrained refinement; 5°/2.0 quality checks on refined meshes; uniform ladder | Replace the one-solve `fidelity-adaptive-converged` terminal with a real solve/adjoint/mark/refine loop and an observed stopping condition. Preserve the existing 1° base-mode boundary and report mode-specific quality. |
| 1 | q61wp.17 | Replay, FD, volume-twin and mutation tests | Replace mq_007's unrelated Poisson/elasticity range checks with a matched-PDE independent solve and a quantitative discrepancy gate. Add the actual changed-load twin; geometry changes are not a substitute. |
| 2 | f85xj.6.7 | UQ library primitives and product-plan tests | Wire project uncertainty through repeated real cooling solves, correlation-aware inference, budgeted stop/resume, and report/package projection. `cooling_uq.sh` currently runs only a library test; turn that existing lane into the promised product test. |
| 2 | q61wp.11, related sj31i.25 | Interval serialization and an Estimated grid-ladder term | Implement equilibrated primal/dual flux reconstruction, outward numerical bounds, and a justified transfer to the exact declared QoI. Serialization is not the missing numerical producer. |
| Alongside | q61wp.4, q61wp.33 | README command section and existing maturity/website machinery | Reconcile contradictory product statements and tracked inventory; correct public claim strength before publishing current bundles. Reuse the existing checks. |
| Verification | rnhok; q61wp.39 compatibility follow-up | Earlier compile repairs and retained seven-stage receipt | Finish the existing census and classify current sibling movement. Never roll newer clean siblings backwards. A dry run and an unfinished census cannot close the workspace gate. |

The six closed tasks above with incomplete acceptance (`q61wp.4`, `.11`, `.16`,
`.17`, `.44`, and `f85xj.6.7`) need their original ownership restored, not
duplicate implementation tickets. `q61wp.20` stays with its current lane.
The missing `fs-scene/CONTRACT.md` is a separate bounded contract omission:
document the existing primitive scene behavior and its limits; do not redesign
the crate (`q61wp.65`, blocking the complete-inventory close of `.4`). Frontier
work remains parked under the owner's existing decision. Flux-bound development
does not require adaptive-mesh completion: `.11` relates to `.44` and
`sj31i.25`, but can build and test on a fixed admissible mesh independently.

### Acceptance at the actual mathematical boundary

**Ambition round 1 — make each increment usable.** The first study increment
must let an outsider supply an admitted problem, obtain a changed feasible
design, inspect the actual iteration history, and export it. Keep the scalar
thermal study explicitly named while completing the elasticity/topology
successor; no UI, parser, or default-feature change alone closes Journey B.
Cooling uncertainty must change the user's reported interval or refusal when
the declared uncertainty changes, with deterministic zero-uncertainty and
correlated-input controls. Reuse the seven-stage pipeline and existing tests.

**Ambition round 2 — recover useful work without publishing false success.**
Study and uncertainty drivers must admit resources before allocation, poll at
bounded solver/iteration/sample boundaries, and preserve the last accepted
iterate or completed sample set on cancellation or exhaustion. The terminal
states distinguish converged, budget-exhausted, cancelled and failed. A
failed ledger append, report write, or package write propagates an error;
no ignored `Result` may leave a success record. Resume must reproduce the
uninterrupted result under the same source, problem, seed and budget semantics.
Use the existing ledger and governor; this requires product wiring and focused
fault tests, not a new checkpoint framework.

**Ambition round 3 — make the guarantee composable and useful.** Share the
admitted functional, coefficient, mesh and residual semantics with the existing
`sj31i.25` goal-bound work. The thermal product adapter owns binding that
mathematics to its real receipt; it must not implement a rival general verifier.
Unsupported contact, nonlinear or point-maximum regimes keep an explicit
Estimated result or refusal until their own obligations are discharged. A
tight but wrongly scoped bound is a failure. Report bound width and cost on
named fixtures, and compare adaptation at equal achieved QoI accuracy. Keep
the larger physics ambitions behind their existing consumer and validation
gates; a new mathematical method is worthwhile only if it improves one of
these concrete results.

- **Cooling convergence:** record the measured stopping test, number of solved
  meshes, selected QoI, and memory/accuracy termination. One quality-refined
  solve cannot report goal convergence. DWR efficiency versus uniform is a
  measured target on named fixtures, not a universal quarter-tet theorem.
- **Guaranteed error:** first prove the energy bound on its admitted linear
  problem. A point maximum in 3-D is not a bounded functional of the H1 energy
  norm: a unit-height smooth bump supported in a radius-epsilon ball has
  gradient L2 norm proportional to sqrt(epsilon), while its maximum stays one.
  Therefore an energy bound alone cannot certify `temperature-max`. A bounded
  averaged functional, a justified regularization plus its error, or a separate
  maximum-norm argument must explicitly bridge that gap. Do not rename the QoI
  or promote a frozen-coefficient nonlinear solve without bounding the omitted
  nonlinear residual. Robin/contact, data oscillation, quadrature, algebraic
  residual and rounding obligations remain explicit.
- **Optimization:** compare improvement against a feasible baseline at the
  same material budget and under identical loads. A full-material elasticity
  baseline is not an appropriate mandatory 30% improvement target after
  material removal. Preserve the intended 30-step topology study, and measure
  its useful improvement on a fixed feasible baseline.
- **Independent comparison:** both solvers must represent the same geometry,
  PDE, coefficients, sources, boundary conditions and functional. An actual
  difference must be compared with an independently justified error band.
  Mutating only one solver's load or scale must fail the comparison.
- **Statistical versus numerical evidence:** use exact comparison for a stated
  bitwise replay claim. Statistical testing can characterize sampled failure
  rates under explicit assumptions; it cannot prove universal determinism.
- **Uncertainty:** a declared interval is not a probability law. Missing
  dependence, missing model discrepancy or unresolved solver error keeps the
  decision indeterminate. A small discretization estimate alone cannot make a
  material or safety decision certain.

### Whole-vision coverage

Completing only currently open/in-progress tasks would not fulfill the original
vision: some required work was closed at a smaller scope, some is explicitly
deferred, and empirical validation needs data and execution beyond source code.
Keep the core/addendum, Wright Flyer, music, Apple, Euler, and new-domain
programs distinct. Existing q61wp.18–.19, .29–.38, .46, .49–.54, .64 and their
program roots retain those paths. IGA, turbulence, compressible flow and FMM-VPM
stay retired from v1 under .40–.43. Surrogate neural operators/DEIM/Koopman and
the full scientific-visualization suite remain deferred residual scope of
their original implementation beads, rather than being counted as delivered
by their POD/streamline subsets.

For every delivery, use the existing unit/integration seam plus one real
consumer path. Retain input identity, observed value, tolerance, terminal
reason and artifact location sufficient to diagnose a failure. No new audit
framework, success-count quota, or fabricated completion receipt is required.

### Completed refinement passes — 2026-09-04

1. **Ownership/dependencies:** reused the six original incomplete tasks; created
   only `.65` for the missing scene contract. Changed `.11 → .44` from a block
   to a relation because flux verification can start on a fixed mesh; related
   `.11` to existing `sj31i.25`; made `.4` depend on `.65` for a complete-contract
   claim. Existing implementation assignees were preserved.
2. **Mathematical acceptance:** updated the acceptance fields as well as the
   descriptions, so the exact-QoI, nonlinear residual, feasible optimization
   baseline and real adaptive stopping requirements cannot be overridden by
   the earlier text. A first linear/averaged rung does not silently close the
   broader promised maximum/nonlinear scope.
3. **Tests and product wiring:** specified matched-PDE discrepancy/mutation
   checks, an actual load twin, distinct UQ script modes using real cooling
   solves, and CLI ledger/export failure propagation. Existing unit tests
   remain; library success alone cannot close an end-to-end requirement.
4. **Scope and authority:** named the scalar study as a partial thermal mode,
   required partial terminals to preserve their actual evidence colour, updated
   the schema-v4 truth task, and preserved optional visualization/surrogate
   residuals as deferred. Added the public claim correction to the existing
   website task. No original feature was deleted or declared complete by scope
   reduction.
5. **Final consistency:** re-read the changed statuses/acceptance and checked
   ready/dependency views; found no further change needed within this audited
   task set. `bv --robot-insights --label reality-check-2026-09` and
   `bv --robot-triage` exited 0, with cycles computed and none found in their
   analyzed views. The latter graph had 2,175 nodes and 3,247 edges (data hash
   `7f58f7fc2f050236`). `br ready --limit 0 --json` returned 128 tasks; its
   actionable semantics differ from bv's 305, so those counts are not mixed.

Final full tracker snapshot: 3,364 issues = 1,353 closed + 724 open + 1,185
deferred + 53 in progress + 49 blocked. This is bookkeeping, not a completion
percentage. Phase 1 assessment, Phase 2 bridge, Phase 3a restoration/creation,
three ambition revisions, bead regeneration and five refinement passes have
been performed. Implementation remains on the explicit open/deferred tasks.

## 0. How to read this plan

- **Item IDs** are stable (`A1`, `B4`, …). A bead that implements an item names it. Existing steering beads are cited as `q61wp.N`.
- Every item carries: **goal** (plan section served), **state** (what the code does today, with the file or test that proves it), **work** (what changes), **seams** (what already exists and is reused rather than rebuilt — verified names, not guesses), **falsifier** (the test that fails if the item were faked), **receipt** (what is retained), **logging** (what a failing run must print so it is diagnosable without a debugger), **kill** (when to stop and say so), **depends**, **size** (S = a session, M = days, L = weeks).
- **No claim advances on prose.** An L3, a README fact, a critical-path bead close each resolve to a retained, digest-pinned receipt from an executed lane (§2). That rule is the plan's spine; everything else is work.
- The plan **does not proliferate process**: no new dashboards, analyzers or harnesses beyond the receipt rule and the gates that already exist (`xtask check-*`, the two shell lanes, the G0/G1 CLI battery). Where a lane already exists it is repaired, not duplicated.

## 1. The gap, in one page (state at 2026-09-02 early)

**What the vision promises.** A certified simulation product: a user declares a design study and the product either answers with an evidence colour and an error budget or refuses by name; the continuum geometry → physics → adjoint → optimizer → geometry is demonstrated once, for real; the fluid frontier (NS, LBM, VPM, compressible, turbulence) and the structural frontier (IGA shells) exist at 3-D with G1 ladders; performance meets the §14.1 bars; every claim traces to a receipt.

**What the code delivers, measured.**

| Journey / promise | 2026-09-01 morning | 2026-09-02 early |
|---|---|---|
| `frankensim run` on a real body | stopped at the QoI gap; report/package were fabricated literals | **all seven stages execute on the finned heatsink** (`examples/heatsink-fan`, 108-facet single shell) and on the cooling reference; report HTML + JSON twin + format-9 package sealed in the ledger; `report`/`package` export the retained bytes; `scripts/ci/solve_stage_producers_e2e.sh --profile full` 65/65, `scripts/ci/examples_freshness_e2e.sh` 22/22 |
| Conduction on real geometry | proven only on 4-facet tetrahedra; the heatsink STL was five glued boxes; every comb refused at facet recovery at any budget | fs-mesh facet recovery accepts any coplanar tiling and iterates to a fixed point (`crates/fs-mesh/tests/comb_prism.rs`: one/two/four fins, exact volume, default budget); conduction mesh on the heatsink = 246 vertices in 4.6 s |
| Conjugate solid/air coupling | declared coefficients only | derived Robin rows from the flow-network operating point through `fs-convection` cards with domain gating (Hausen in domain at Re ≈ 1.5 × 10³; energy imbalance 9 × 10⁻¹¹ W; 12 fixed-point iterations) |
| QoI with the 8-term budget | unreachable | executes; all eight terms are honest NO-DATA → Estimated / indeterminate |
| Gap table truth | conduction and QoI were "typed gaps" even when they executed | `gap_dependency` is `None` for every stage; undeclared inputs refuse by name (`cli-solve-conduction-undeclared`, `cli-solve-qoi-undeclared`, exit 4) |
| L3 capabilities | one, falsely certified | **one, legitimately**: `thermal.conduction-solve` at L3 on the retained seven-stage lane receipt (65/65 at 503205c8; commit 974b1cc6), stated in the registry and README as "executes end to end with retained receipts, not converged or validated"; five gates at 0 violations on yto |
| Marquee (P2) | gated, library did not compile | compiles; `mq_004` shows the gradient sign is wrong (q61wp.16 owner) |
| Frontier (NS, 3-D LBM, VPM, compressible, turbulence, IGA) | absent or 2-D | unchanged; IGA / turbulence / compressible / FMM-VPM **retired from v1** by owner decision (q61wp.40–.43); NS gated behind the LBM wedge (q61wp.35) |
| Graph | 2 ready, 83 % blocked, 204 in_progress | 41 ready, 164 in_progress, 1,173 beads deferred to 2026-12-01 |

**Why the gap persisted.** Claims were self-certified prose, and nothing gated scope on a delivered journey. Both mechanisms are being removed: R1 below, and the ordering of this plan (journeys before frontier).

**What remains, by weight.** (i) Journey A *runs* but is not *verified*: the conduction mesh is the recovered surface with no refinement, the budget terms are NO-DATA, there is no independent consumer, no physical anchor, no promotion receipt. (ii) Journey B has a compiling library and a falsified gradient. (iii) Truth repairs are mostly landed and must be closed with evidence, and two new ones were found tonight (A9 fabricated attribution, A12 quality slivers). (iv) Shipped surfaces need done-lines. (v) Performance and constellation decisions need receipts. (vi) The frontier waits for the LBM wedge.

## 2. The one rule and the standing doctrines

**R1 — Claims read receipts.** A capability level, a README fact, or a critical-path close resolves to a retained receipt from an executed lane that names the stages it ran, with digests, on a stated commit. Parts that exist: `spine-e2e-summary.json` (schema `frankensim-spine-e2e-receipt-v1`), `spine-ratchet.json`, `xtask check-maturity` (`receipt_stage_run` requires a top-level `stages` array of `{capability, stage, status:"executed"}` rows), `check-docs` + `doc-facts-inventory.json`, `check-spine-metrics`, `check-suite-receipt`. Delta: the lane emits the `stages` array (`--retain-receipt PATH`, q61wp.13), the DSR quality gate includes a no-run build of every workspace test target (q61wp.1).

**R2 — Falsifier before feature.** Each item names the test that fails if the item is faked: a hostile twin, a permutation injection, a domain-boundary probe, a cross-ISA replay. A feature bead without a falsifier does not close. Tonight's precedent: the tiling criterion looked complete by area and by row count, and the independent winding audit caught the leaked flood anyway — the audit *is* the falsifier.

**R3 — Measured tolerances carry their measurement.** A gate set above a measured floor states the measurement and keeps ~5× headroom (the comb test pins ≤ 600 facet Steiner points against a measured 139); when a fixture is re-dimensioned the measurement is redone in the same commit.

**R4 — Refuse by name, never approximate.** Outside a card's domain, without a declared input, on an open shell: refuse with a code, a message and a fix. Tonight's examples: Gnielinski refusing L/Dh = 5 < 10; the volumetricizer refusing the five-box soup; `report` refusing an unknown run without writing; the undeclared-conduction refusal that replaced a false "waiting for a producer" message.

**R5 — Delete nothing; rewrite in place; park reversibly.** `br defer` with a written un-park criterion is the only portfolio instrument.

**R6 — No process porn.** No new harness, dashboard or registry unless it replaces a Sev-0 mechanism observed in the audit. Existing lanes are repaired.

**R7 — Permutation and order are inputs.** Determinism is bit-for-bit for identical bytes. A permutation of the input (region order, vertex order) is a *different* input and may yield a different mesh; any statement meant to be permutation-invariant is made on geometry or identity, never on indices (fs-mesh CONTRACT §14, tonight's g3 test rework).

### 2.1 Mathematics that buys alpha on the two journeys (each entry names its item and its falsifier)

The substrate already carries exact predicates, intervals, e-processes and deterministic streams; the items below use mathematics from the last sixty years to turn "runs" into "verified" with fewer tets, fewer runs and stronger claims than the textbook path.

1. **Goal-oriented (dual-weighted-residual) mesh adaptation for the QoI — B2.** Becker–Rannacher (2001): refine where the adjoint of the junction-temperature functional weights the residual, not uniformly. fs-conduction has the heat adjoint; fs-dwr exists. Alpha: a converged junction temperature at a fraction of the tets a uniform ladder needs, and an error *indicator* per element that the report can show. Falsifier: on the heatsink, DWR-adapted meshes reach the uniform ladder's fine-rung QoI within the stated tolerance with ≤ ¼ of its tets; the effectivity index is reported and stays in [0.5, 2].
2. **Equilibrated-flux error bound — B6.** Reconstruct an H(div) flux on admitted patches, verify equilibrium and boundary conditions, and enclose the energy error including data oscillation and numerical errors. Transfer to a QoI only after proving that exact functional's bound; the 3-D maximum needs the separate argument specified in the current execution delta. Independent MMS containment and a corrupted-flux refusal test the implementation. Neither coarsening nor refinement is assumed universally monotone.
3. **Conforming-Delaunay termination theory for recovery — B4.** Murphy–Mount–Gable (2001) and Cohen-Steiner–de Verdière–Yvinec (2002): midpoint refinement of segments and facets terminates when the local feature size is bounded below; tonight's tiling acceptance and fixed-point passes are the practical form. Alpha: a stated, checkable reason recovery ends, and a Steiner-count bound proportional to facet area over the square of the local feature size that becomes the budget formula in B3. Falsifier: the corpus bodies' Steiner counts stay under the formula's bound.
4. **Simulation of simplicity for order-canonical meshes — B12.** Edelsbrunner–Mücke (1990): resolve degeneracies by a symbolic perturbation keyed on a canonical *geometric* order (lexicographic coordinates) instead of insertion index, so identical point sets in any order tie-break identically. Alpha: R7 collapses to "identical geometry, identical mesh"; the g3 slot-swap invariant returns. Kill: if the exact audit or the kernel's cavity logic cannot take the keyed perturbation in a week, keep R7.
5. **Sliver exudation and radius-edge refinement — B2.** Cheng–Dey–Edelsbrunner–Facello–Teng (2000) and Shewchuk's Delaunay refinement with protected constraints: `fs_mesh::exude` and `refine` already implement the mechanics; the plan makes them mandatory after carve with a dihedral floor. Falsifier: a forced 1° sliver refuses.
6. **Exact replay and statistical experiments have different gates — B7.** A mismatch directly fails a declared bitwise replay claim. Sampled agreement is reported only for the executed inputs, hosts and schedules. Use e-processes for stochastic design comparisons with an explicit null, sampling model and error allocation; neither sampled agreement nor an e-value proves universal cross-ISA determinism, and no finite replay count guarantees catching a random 1-in-20 fault.
7. **Certified cut quadrature by interval root isolation — D2.** Saye (2015) dimension reduction with roots enclosed by `fs_ivl::newton_roots_bounded` (Krawczyk / Hansen–Sengupta interval Newton): the geometric quadrature error is an enclosure, not an estimate, so the cut-cell term of the marquee certificate is rigorous. Falsifier: sphere-volume enclosure tightens with level; a wrong root box is caught.
8. **Ghost-penalty stabilization — D2/D3.** Burman (2010), Burman–Hansbo (2012): condition-number control on cut cells independent of how the interface cuts them; without it the 3-D marquee's solver counts explode. Falsifier: the condition number stays bounded across a sweep of interface positions on one cell.
9. **Topological derivative with Sobolev-smoothed descent — D1.** Sokołowski–Żochowski (1999), Allaire–Jouve–Toader (2004) level-set method; `fs_adjoint::sobolev_smooth` exists. Falsifier: the adjoint-FD gate per iteration; monotone compliance decrease on the cantilever.
10. **Tropical (max-plus) critical path over the bead graph — E2.** `xtask generate-tropical-path` exists: the P0 re-tier uses zero-slack paths to Journeys A/B rather than centrality. Falsifier: after re-tiering, every P0 lies on a zero-slack path or carries a written reason.
11. **Quasi-Newton coupling acceleration if the fixed point stalls — B5.** Degroote–Bathe–Vierendeels (2009) IQN-ILS; today Aitken (`fs_couple::iterate_aitken`) suffices at 12 iterations. Kill: implement only if a corpus body exceeds the iteration cap.

## 3. Definition of done for v1 (the acceptance test of the whole plan)

An outsider with the repository, the constellation at pins, and one Mac or Linux box can, in order:

1. Build the workspace with zero red test targets (`check-suite-receipt` 0 violations) — A1.
2. Run `frankensim run examples/heatsink-fan/heatsink-fan.fsim ledger.db --materials aa6061.fsmcdpk` and read a report whose junction-temperature QoI carries a colour, an 8-term budget with the discretization and coupling terms **measured**, a mesh-convergence statement over three rungs, and a Verified-colour discretization bound — B2, B5, B6.
3. Re-derive that verdict from the package with the solver-free checker (`fs_checker::check_against_root`) and from the Python client (`python/frankensim/client.py`), and get the same colour — B7.
4. Swap the aluminium card for the foam card and watch the verdict flip; omit `--materials` and watch material-resolve refuse; strip `cooling.conduction` and watch conduction refuse by name — B7, A8.
5. Find `thermal.conduction-solve` at L3 in the maturity registry citing that lane's receipt (B10) and nothing else at L3 without a receipt (A2).
6. Run `frankensim study` on the tracked marquee project and get a topology-optimized design with a composed certificate and a Goodhart rung-climb delta — D1–D3.
7. Read a README whose every quantitative statement is generated from or checked against `doc-facts-inventory.json`, whose quickstart runs the heatsink end to end, and whose capability table matches the registry — A5.
8. Find each unfinished journey requirement on an actionable or explicitly blocked/deferred bead with a real prerequisite and owner boundary — E2. The number of ready beads is not a product acceptance criterion.
9. Find §14.1 either met or re-baselined with dated receipts on the same page — F1, F2.
10. Find every shipped surface (Wright Flyer, instruments, Apple app, website, Euler cinematic) with a done-line and a receipt, or a dated park — H1–H5.

### 3.1 Coverage matrix: every uncovered vision goal from the reality check (§7) → an item or a decision

| Vision goal with no implementing bead (2026-09-01) | Disposition in this plan |
|---|---|
| IGA Kirchhoff–Love shells / NAFEMS suite | retired from v1 (q61wp.40); I5 |
| 3-D CutFEM on octree/VDB | D2, D3 |
| 3-D incompressible NS + saddle preconditioner | gated epic (q61wp.35); I2 after I1 |
| FMM-accelerated VPM | retired (q61wp.43); I5 |
| Turbulence on a mesh; compressible flow | retired (q61wp.41, .42); I5 |
| Field-level FSI / conjugate CFD | I1 (LBM conjugate channel) then I2; B5 is the reduced form that ships now |
| 3-D lifting-surface BEM with wake sheets | H1 decision (Wright Flyer wake promise) |
| Persistent-homology density constraints | D3 stretch (§7 D4), not v1 |
| FrankenScript executor | I4 |
| Direct volume rendering, LIC, Morse–Smale | not v1; README states "staged" (A5) |
| Neural-operator / DEIM / Koopman surrogates | not v1; parked with un-park criterion (E1) |
| Sphere-traced ray-rate, LBM GLUP/s, ≤ 200 µs cancel latency | F1 measurements; F2 restatement |
| QoI stage wiring | landed (A3 closes s2l9v on the receipt) |
| Apple app, website redeploy, WF bundle, WF wake | H3, H4, H1 |
| Music: listening adjudication; product exposure | H2 |
| Cooling: physical example with conduction; an L3 lane that runs conduction | landed (B1); B10 in flight |

## 4. Workstream A — Truth and gates

**A1. Four committed-red test targets + DSR no-run build.** *Goal:* R1. *State:* q61wp.1 in progress; the four targets named in the audit were red 08-23…08-27 and several have since been fixed by other lanes — re-verify at HEAD with `cargo test --workspace --no-run` on the rch lane (root-workspace builds are refused locally; see G2). *Work:* every target builds; the DSR quality gate gains the no-run build; `docs/CI_GATES.md` records the gate line and its expected wall-clock. *Falsifier:* revert one fix locally; the gate refuses. *Receipt:* suite receipt at HEAD, 0 violations. *Logging:* the failing target name and the first compiler error line. *Size:* S–M.

**A2. Receipt rule in check-maturity.** *Goal:* R1. *State:* `xtask/src/maturity.rs::receipt_stage_run` exists and demands a `stages` array; the lane does not yet emit it; L3 count is 0. *Work:* (with q61wp.13) the lane emits `stages` rows from the per-stage status lines it already checks; check-maturity verifies receipt existence, the stage row `executed`, and receipt digest newer than the lane script; refusal text names the missing field. *Falsifier:* an L3 entry citing the old cooling_01 receipt (never ran conduction) fails; an entry citing tonight's receipt without `stages` fails. *Size:* S. *Owner:* NobleLion (in flight).

**A3. Reopened beads closed on code conditions.** *State:* s2l9v reopened; QoI executes; f2jag ready with a live test. *Work:* close s2l9v citing the 65-check lane (stage `qoi` executed) and the driver-version note; leave f2jag to its owner until its three FrankenSQLite tests are green. *Size:* S.

**A4. Fabricated renderers replaced — close with evidence.** *State:* `report.rs`/`package.rs` are ledger-traced exports; the workflow test calls the verbs with operands; `run` chains seven stages; g1 CLI tests pin it. *Work:* close q61wp.3 and q61wp.12 citing the lane and the tests. The stray `cooling_demo_run.fspkg`, `profile_run.fspkg`, `feedface….fspkg` at the repo root are droppings of the old stub verbs: **owner permission required to delete** (R5). *Size:* S.

**A5. README / QUICKSTART / plan §16 truth pass.** *State:* q61wp.4 open. Tonight fixed the command-reference paragraph and three example READMEs; the quickstart steps, the capability table narrative, the schema version (v4), the workspace inventory line and plan §16 remain. *Work:* rewrite "what happens where" around the seven stages and the two named refusals; quickstart runs the heatsink end to end and shows the export paths and the unknown-run refusal; `.fsim` v4; L3 count from the registry; "9 standalone workspaces" → the measured split; plan §16 status column (P0–P3 open, dated); regenerate `doc-facts-inventory.json` and pass `check-docs`. *Falsifier:* `check-docs` 0; a hand run of the quickstart on a clean clone by someone who did not write it. *Depends:* B10 for the L3 line (write "as of <commit>"). *Size:* M.

**A6. Derived registries at HEAD.** *State:* program-metrics and the source manifest regenerate cleanly with the native xtask (the tracked `target/debug/xtask` is a Linux ELF; G4); spine files are NobleLion's for q61wp.13. *Work:* regenerate source manifest + SPDX + program-metrics as the last step of each commit that adds tracked files (they are pure functions of HEAD; stage first because the generators read the index); fix the Info.plist metadata; untrack the fs-cmaes-viz-wasm debug files (owner permission); gate fs-g1-train's serde behind a feature. *Falsifier:* `check-source-manifest`, `check-program-metrics`, `check-spine-metrics` all 0 at HEAD. *Size:* S–M.

**A7. Contact test at HEAD.** *State:* q61wp.6 ready; the g3 undeclared-interface pair is green again (message format fixed tonight); `g0_conduction_stage_executes_declared_card_backed_contact` status must be re-read from tonight's full suite run. *Work:* if red, fix the coincident boundary-slot orientation or the fixture's interface declaration; the test stays the only executable proof of declared contact. *Size:* S–M.

**A8. Gap-table truth — landed 2026-09-02.** `gap_dependency` is `None` for all seven stages; `declaration_gap` refuses undeclared conduction (`cli-solve-conduction-undeclared`) and undeclared QoI (`cli-solve-qoi-undeclared`) at exit 4; fs-cli CONTRACT and the spine ratchet read 7 executing stages. *Close* with the suites and the ratchet regeneration.

**A9. Fabricated attribution in the vertical-profile lane.** *State:* `scripts/ci/e2e_extreal_vertical_profile.sh` synthesizes a "PipelineAttributionReceipt" whose top-three kernels are literal fractions of the solve time (`t_solve * 0.45`, `0.35`, …) with invented arithmetic intensities and roofline regimes. That is a fabricated receipt of exactly the kind the audit found in `report.rs`. *Work:* keep the per-stage wall-clock rows (they can be read from the retained stage receipts' `wall_s`); delete the kernel rows or produce them from a real profiler run with the tool named; the receipt schema gains `measured: true|false` per row and any promotion-context consumer refuses `false`. *Falsifier:* a run with the solve stage stubbed to zero time must not produce kernel rows. *Size:* S.

**A10. Freshness lanes have owners.** *State:* `examples_freshness_e2e.sh` (22 checks) and the vertical-profile script are run by no xtask gate; the G0/G1 CLI battery is the executable proof. *Work:* register the freshness lane in `docs/CI_GATES.md` as a native-binary lane with its expected check count; state that the CLI battery is the gate. No new harness. *Size:* S.

**A11. Marquee gradient sign.** *State:* `fs-marquee` `mq_004` falsifies the gradient sign. *Work:* fix against a finite-difference gate per iteration (D1 prerequisite); the test stays. *Owner:* q61wp.16. *Size:* S.

**A12. Mesh-quality truth in the conduction receipt.** *State:* the conduction receipt records vertices and iterations, not quality; recovery can leave slivers; tonight's ulp-twin adoption removed one class of them. *Work:* the receipt records tets, min dihedral, max radius-edge, recovery statistics; the README's "conduction executes" line states the mesh is unrefined until B2 lands. *Falsifier:* a receipt without the quality fields fails `check-schemas` for the conduction receipt schema. *Size:* S. *Depends:* B3 (same receipt edit).

## 5. Workstream B — Journey A: Cooling 0.1 from "runs" to a legitimate L3

**Target.** `frankensim run examples/heatsink-fan/heatsink-fan.fsim` yields a junction-temperature QoI with a colour, a measured 8-term budget, a report and a checker-accepted package — and an outsider can falsify it in the four ways of §3.

**B1. Heatsink declares conduction — landed.** *State:* v4 project; single-shell 108-facet STL from `examples/heatsink-fan/generate_heatsink_stl.py`; corrected vent arithmetic (0.00072 m²); Hausen developing-flow card in domain at 70 % fan speed; seven stages; freshness lane 22/22. *Remaining:* the cooling-enclosure example gets a real body (its `plate.stl` is a tetrahedron) and the derived law; heated-plate stays the schema tour. *Falsifier:* the freshness lane. *Size:* S–M.

**B2. Mesh size control and quality after recovery (load-bearing).** *Goal:* the QoI is a converged discretization, not a coarse estimate; the refinement is goal-oriented (§2.1 item 1) with a uniform h-ladder as the control. *State:* the conduction mesh is the recovered PLC itself (246 vertices for the heatsink); `fs_mesh::refine` (`RefineOptions { max_radius_edge, max_steiner, split_hull_facets, min_edge_factor }`, worst-first circumcenter insertion, hull-escaping offenders skipped and counted) and `fs_mesh::exude` (sliver perturbation) exist and are not called by the conduction stage. *Work:* after carve-and-label: constrained Delaunay refinement to a target edge length derived from the declared accuracy budget and the geometry's smallest declared feature (default feature/4), with recovered walls protected by the encroachment rule the contract already sketches, then exudation; then a DWR loop (solve → adjoint of the QoI → element indicators → local refinement of the top fraction, walls protected) until the indicator sum is below the accuracy budget or the memory budget stops it; a hard quality floor (min dihedral ≥ 5°, max radius-edge ≤ 2) below which the stage refuses rather than solves; mesh statistics in the receipt (A12). *Seams:* `refine`, `exude`, `VolumetricPolicy`, the audited complex, `fs_conduction::ConductionMesh::new_region_owned`. *Falsifier:* a three-rung h-ladder on the heatsink whose QoI converges monotonically at the P1 rate against a fine reference; a fixture with a forced 1° sliver refuses. *Receipt:* per-rung vertices/tets/min-dihedral/QoI in the lane's JSONL. *Logging:* rung, target h, achieved h, Steiner count, worst dihedral, QoI. *Kill:* if refinement cannot reach the quality floor on the heatsink within the memory budget, the stage refuses and the plan says so — no silent coarse solve. *Depends:* B1. *Size:* M–L. *Landed 2026-09-02 (q61wp.44, SlateOwl):* B2a flat-tet repair by edge removal and B2b the 1° floor (receipt v5); the uniform h-ladder CONTROL: `LabeledTetComplex::refine_uniform` (306a03ef; Bey 1→8, shortest diagonal, walls split in place, Liu–Joe-bounded quality: comb 6.86°→4.738°→4.738°), `solver.fidelity = "ladder"` runs three rungs within the memory budget with the conduction tail factored per rung, receipt v6 carries the rows and an Eça–Hoekstra estimate (observed-order GCI or `data-range` 3×range), the QoI receipt v2 carries it as the FIRST measured budget term through fs-airflow's discretization-receipt seam, the report projects it and renders the convergence section (fs-report's JSON block for it was dead code writing Rust debug text — fixed). Measured on the heatsink (debug): 685/5,480/43,840 tets in 0.5/7.8/130 s; T_max 301.99578/301.99615/301.99610 K → `data-range` half-width 1.1 mK — the QoI moves below the coupling/algebraic noise floor, so the honest estimate is a range bound, not an order. Cost (~70 base solves) is why the ladder is a declared study, not the default. The linear gate now follows `tolerance-rel` (the 1e-12 default refused rung 2). *Still open:* constrained refinement to a target h (WORK 1), the DWR loop (WORK 2), the 5° floor (refined rungs sit at 6.4°), and a P1-rate slab falsifier (needs a QoI that is not already converged at the base).

**B3. Recovery budget from the declared memory budget; receipt fields — landed 2026-09-02 (q61wp.45).** *State:* `recovery_budget(memory_bytes)` derives `max_steiner` with the fixture default as the floor (64 MiB → 32 768); the conduction receipt is schema v4 with `mesh.quality` (tets, vertices, min dihedral, max radius-edge, slivers below 5°, flat tets — `fs_mesh::QualityCensus`, det-routed) and a `recovery` object (memory budget, depth, Steiner cap, segment and facet statistics — `fs_mesh::RecoveryEvidence`); disclosure, not enforcement. **Measured on the four-fin comb: min dihedral 0.000°, 9 flat tets of 722, 301 tets above radius-edge 2** — the input to B2. *Previously:* `solve.rs` derived `max_tets` from `budgets.memory_bytes` and hard-coded `RecoveryOptions::default()`. *Work:* derive `max_steiner` from the same budget with the default as a **floor** (never below today's behaviour); write `max_steiner`, `max_depth`, the memory budget, `FacetRecoveryStats` and segment stats into the conduction receipt so the mesh row is reproducible from the receipt alone. *Falsifier:* a project with a tiny memory budget still recovers the heatsink (floor); the receipt names the budget. *Size:* S.

**B4. Facet recovery for the rest of real geometry.** *State:* triangular facets accept any coplanar tiling; non-triangular loops keep the old path; near-duplicate vertices adopt within the chord tolerance; each pass recomputes the face set (O(tets) per facet-round — fine at 10² facets, not at 10⁴). *Work:* (a) polygonal facet loops with holes through the same tiling test and an exact point-in-polygon on the drop-axis projection; (b) incremental face bookkeeping (maintain the face set across insertions from the kernel's cavity delta); (c) corpus: comb prism (done), plate with a through-hole, enclosure box with vents, a rotated (non-axis-aligned) comb that pins the tolerance path, a 10⁴-facet tessellated cylinder for the complexity gate; (d) recovery statistics in the receipt (B3). *Falsifier:* every corpus body volumetricizes with analytic volume under the default budget; the 10⁴-facet body finishes under a stated wall-clock on the quiet host. *Kill:* a body that needs Steiner points beyond the memory-derived budget refuses with the count. *Size:* M.

**B5. Conjugate coupling falsifiers (extends s93ej.3).** *State:* derived Robin rows, fixed point (12 iterations on the heatsink), energy-balance gate, card-domain refusal with a named negative case. *Work:* the coupling residual becomes its own budget term; a metamorphic pair (fan speed × 1.3 → Re × 1.3 → refusal at the Hausen ceiling or the coefficient change the card's exponent predicts); a permutation injection with two channels fed by two branches (swapping branch names must move per-region heat rates — sum tests are blind to this); cross-ISA replay of the receipt on yto once its disk is freed (G3). If the fixed point ever needs acceleration, `fs_couple::AitkenRelaxation` / `iterate_aitken` exist; IQN-ILS does not and is not promised. *Size:* M.

**B6. Guaranteed discretization bound (q61wp.11).** *State:* open; fs-feec's `whitney` module carries the discrete spaces; fs-conduction has the P1 solve and adjoint; `fs-dwr` exists (API to verify at execution). *Work:* equilibrated-flux a posteriori bound (Braess–Schöberl / Ern–Vohralík) with an RT0 flux reconstruction on the B2 mesh; the QoI's discretization term becomes a Verified-colour bound under the modelled assumptions. *Falsifier:* the bound brackets the fine-reference error on the B2 ladder at every rung; an under-resolved mesh gives a wide bound, never a narrow lie; the bound's efficiency index is reported. *Depends:* B2. *Size:* L.

**B7. Falsifier battery (q61wp.14).** *Work:* (1) independent consumer — `python/frankensim/client.py` runs `run` and reads the verdict; `fs_checker::check_against_root` re-derives the colour from the package without the solver; (2) hostile twins — foam card flips the verdict; missing `--materials` refuses at material-resolve; a duty of 2.0 refuses at validate; stripped conduction refuses at conduction by name; (3) physical anchor — junction temperature vs the Level-A hand calculation (fin efficiency × Hausen h; B9) within the stated budget; (4) determinism — same inputs → same run identity and byte-identical report twin across two ledgers and two ISAs. *Receipt:* one JSONL per falsifier retained by the lane. *Depends:* B2 (anchor tolerance), B5. *Size:* M.

**B8. `compare` verb and recompute skipping.** *State:* `run`, `report`, `package` real; `compare` absent; `fs-recompute` exists. *Work:* `frankensim compare <run-a> <run-b> <ledger>` diffs QoIs, budgets and stage receipts by identity; fs-recompute skips unchanged stages. *Falsifier:* comparing a run with itself is empty; comparing the foam twin lists the flipped verdict and the changed material identity and nothing else. *Size:* M.

**B9. Level-A hand-calc row for the heatsink — landed 2026-09-02 (q61wp.48).** *State:* `thermal-a-heatsink-fin-array-ntu` (fs-vvreg Level-A, family fin): the lumped NTU chain from the retained operating point — C_air = ρ V A c_p, ε = 1 − exp(−h A_w / C_air), T_s = T_in + Q / (C_air ε) — gives **301.982 K**; the solver's retained maximum is 301.996 K (min 301.966 K); the straight-fin tip deficit (η = 0.9947 at k = 167 W/(m K)) is 0.047 K; acceptance atol 0.1 K, rtol 0. This is a same-inputs consistency anchor (same card, same h); the card's own uncertainty (developing-flow correlations ±20 % in h → ±1.6 K) is the budget term B5 measures, not this row's envelope. Cited by B7(3). README counts 20 Level-A rows.

**A13. A run whose ops exist but are inadmissible was reported as "unknown run" — landed 2026-09-02 (q61wp.63).** *State:* the loader now names every discovery predicate and refuses with `cli-solve-run-incompatible` ("8 retained operation(s) … none is admissible under driver version 11: 7 × driver version unsupported; 1 × unknown stage") when ops exist; `cli-solve-unknown-run` only when no op carries the id. The falsifier showed the reproduction ledger had been retained under driver version 10; a same-driver additive receipt bump (B3's v4) does not make old runs inadmissible, so no compatibility rule beyond "a driver bump retires old runs, and the message says so" is needed today. *Open:* a checked-in old-driver fixture for the test suite (the scratch ledger is the only one).

**B8a. Export verbs take 60–130 s on a 7-stage ledger (q61wp.62, CLOSED e26b5428).** *State:* measured in both shell lanes (65 s / 133 s at moderate load; 107 s / 123 s at load 860). *Found:* exports re-solved the physics — the resume validator replayed flow-network, conduction and QoI to compare rebuilt receipts bitwise with the retained ones (3.4 s of a 4.2 s validation on the heatsink). *Landed:* longest-prefix-first validation, one-statement artifact lookups, three-statement op reads (d320fb5b); then `ResumeProof::{Replay, SealedEvidence}` — `solve --resume` still replays, `report`/`package` prove by sealed evidence (receipt re-hash against the sealed driver state, conduction outputs from the sealed op with kinds checked) and disclose `"verification":"sealed-evidence"`. *Measured:* report 0.49 s, package 0.47 s on a ledger whose solve took 6 s; candidate validation 0.24 s (was 3.97 s). *Residual:* the controlled op read still pays a `sqlite_master` identity attestation per call (5 statements, 11 ms per op); cache it behind `PRAGMA schema_version` only if a larger ledger makes it visible.

**B10. The honest lane and the L3 promotion (q61wp.13, in flight).** *Work:* the solve-stage lane retains the receipt with the `stages` array at a stated HEAD, built on yto; `capability-maturity.json` moves `thermal.conduction-solve` to L3 citing that lane + receipt; spine ratchet/metrics and program-metrics regenerate; program-metrics rows (L3 count, error-budget completeness, decision-turnaround) flip from NO-DATA to measured. *Depends:* A2, A8. *Note:* this L3 asserts "the pipeline executes conduction end to end with retained receipts", not "the answer is converged" — B2/B6/B7 are what turn the colour. *Size:* S.

**B11. Transient and multi-region follow-through (after L3).** *State:* fs-conduction has linear transient and adjoint; the CLI has no transient stage; multi-region contact is declared and tested (g3 pair). *Work:* staged transient behind an explicit project flag (extreal 5.11–5.13); the enclosure example with declared contact. *Gate:* only after B10. *Size:* L.

**B12. Order-canonical meshes (research item, not on the promotion path).** *State:* R7 — tilings follow the kernel's index-ordered symbolic perturbation, so region/vertex order changes the mesh. *Work (optional):* a geometric tie-break (Edelsbrunner–Mücke simulation of simplicity keyed on a canonical coordinate order rather than insertion index) so identical geometry in any declaration order yields the same complex. *Falsifier:* the g3 reverse-order test regains the exact slot swap. *Kill:* if the kernel change costs more than a week or breaks the exact audit, keep R7 and the contract sentence. *Size:* M–L.

## 6. Workstream C — Geometry import and the physical corpus

**C1. STEP path parity with STL.** *State:* STEP import exists behind the AP242 minimum slice; the heatsink goes through STL. *Work:* one STEP body (the heatsink as a B-rep) through import → assignment → volumetricization with the same receipt; refuse non-manifold or unit mismatch by name. *Falsifier:* the STEP heatsink's QoI matches the STL heatsink's within the discretization term. *Size:* M.

**C2. Assignment selectors on real bodies.** *State:* half-space and named-group selectors; a chip footprint cannot yet be a region. *Work:* face-set selectors from STEP named faces; overlapping assignments keep refusing. *Size:* M.

**C3. Corpus of tracked bodies.** heatsink (done), enclosure with vents, plate with hole, PCB slab (anisotropic card from f85xj.5.6), rotated comb; each with a generator script, a fingerprint pinned in its `.fsim`, and a row in the freshness lane. *Size:* M (spread).

## 7. Workstream D — Journey B: the P2 marquee, once, for real

**D1. Un-gate and make `run_study` a loop (q61wp.16).** *State:* `fs_marquee::study::run_study` exists; lib compiles; `mq_004` falsifies the gradient sign (A11). *Work:* fix the sign against a finite-difference gate; N iterations of compliance decrease under a volume constraint on the 2-D quadtree CutFEM; level-set update with topological derivative and `fs_adjoint::sobolev_smooth`; DWR certificate per iteration; ledger + golden. Goodhart guard: re-solve the final design one rung finer and on a body-fitted mesh; the certificate carries both deltas. *Falsifier:* the adjoint-FD gate; a run with the sign flipped fails to descend and the test notices. *Kill:* if compliance does not decrease monotonically on the cantilever after the sign fix, stop and report the mechanism. *Size:* M–L.

**D2. Certified 3-D cut quadrature (q61wp.18).** *Work:* Saye-style dimension reduction with roots isolated by `fs_ivl::newton_roots_bounded` (certified `RootBox`es); ghost penalty; assembly via fs-sparse; p-MG/AMG from fs-solver. *Falsifier:* the enclosure of a sphere's volume tightens with the level; a deliberately wrong root box is caught by the interval check. *Size:* L.

**D3. 3-D marquee on `fs_rep_sdf::VdbGrid` (q61wp.19), `frankensim study` verb (q61wp.20), marquee falsifiers (q61wp.17).** Sequence D1 → D2 → D3. **D4 (stretch, not v1):** persistent-homology density constraint on the level set.

## 8. Workstream E — Portfolio and graph

**E1. Parking executed (q61wp.26, done).** Un-park criterion on each root; review date 2026-12-01.
**E2. Graph hygiene (q61wp.27).** 164 in_progress: finished-but-unclosed vs abandoned (close with evidence or release); P0 re-tier to zero-slack beads on the tropical critical path to Journeys A/B (`xtask generate-tropical-path` / `check-tropical-path`); close epics with no live child. *Done when:* `br ready` ≥ 10, every item on a journey path; no in_progress bead > 7 days without a live claim (Agent Mail or a note).
**E3. Bead template hygiene.** Every implementation bead carries goal, falsifier, seams, receipt, logging; beads without a falsifier return to plan space.

## 9. Workstream F — Performance (O2 executed as re-baseline)

**F1. Measurements (q61wp.28).** SpMV with the corrected STREAM denominator on x86; cancel latency measured by the executor's own timer; a citable x86 GEMM row; all on a quiet host with fingerprints.
**F2. §14.1 page.** Bars restated as measured values with dated receipts; original bars kept as stretch with rationale.
**F3. Kernel work (after Journeys A/B are L3).** Batched dense → SIMD-across-elements on fs-soa layouts; all-core GEMM → per-core L2 blocking and two-level packing; 3-D FFT → cache-blocked pencil transposes; each with a roofline receipt and a kill criterion (no more than one week without a measured gain).

## 10. Workstream G — Constellation, build and fleet hygiene

**G1. Constellation advance (q61wp.39).** Seven siblings are strict fast-forwards; advance through the compatibility train, relock, rerun the trust-cone gates; record the per-sibling delta.
**G2. Shared build hygiene.** The global `CARGO_TARGET_DIR` lock serializes every agent; document per-agent private targets; the rch lane stays the default for root-workspace builds; document the exit-144 client kills and server-side survival.
**G3. yto disk.** The verification host is at 100 %; the owner decides deletions (a 66 GB disposable target of mine is listed); until then no yto verification.
**G4. Native tooling.** The tracked `target/debug/xtask` is a Linux ELF on the Mac; document the native build (`cargo lbuild -p xtask` in a private target, 8 s incremental) and the macOS first-exec wedge diagnostic.

## 11. Workstream H — Shipped surfaces: done-lines, not drift

**H1. Wright Flyer (q61wp.29).** Redeploy current dist; measure V-14 on one qualified device; decide the wake promise.
**H2. Music (q61wp.24, .30).** Owner adjudicates the seven listening receipts; one instrument exposed in fs-wasm and the Apple catalog; jet receipts in-tree.
**H3. Apple (q61wp.32).** Metadata restored, XCTests run, three form factors with screenshots.
**H4. Website (q61wp.33).** Redeploy with current fs-wasm.
**H5. Euler cinematic (q61wp.31).** One 1080p daily frame with receipt, or park.

## 12. Workstream I — The frontier, wedge first, with kill criteria

**I1. LBM for the wedge (q61wp.34).** D3Q19 + D3Q7 thermal: promote the ignored release lanes (`cylinder_re100`, `d3q19_battery` bead 84hv, `d3q19_boundaries` bead 40p2) to run in the release profile; Boussinesq conjugate channel as the Level-B reference for the correlation cards Journey A uses (the Hausen Nusselt at Re ≈ 1.5 × 10³ checked against the LBM channel). *Kill:* if the D3Q7 thermal port cannot hold the analytic Poiseuille–Graetz Nusselt within 5 % at a stated resolution, the card stays Level-A-only and the plan says so.
**I2. 3-D incompressible NS (q61wp.35, gated).** Opens only after I1 produces a converged conjugate channel; retire criterion on the epic.
**I3. fs-instrument split (q61wp.37).** fs-couple becomes a coupling crate.
**I4. FrankenScript executor v0 (q61wp.38).** Lower an admitted study to the stage pipeline; otherwise the README says "IR and admission only".
**I5. Retired epics (q61wp.40–.43).** Dated notes in plan and README; un-retire only with a G1 ladder and a consuming journey.

## 13. Sequencing and critical path

```
week 0   A2* A3 A4 A6 A9 A10 A12     (* NobleLion, in flight)   B10*
week 1   B2 B3 B4(a,c)   A5 A7 A11        D1               E2   G1 G4
week 2   B5 B7 B9        C1               D1 loop+golden   F1
week 3   B6  B8          C2               D2               H1 H3 H4
week 4+  B11 B12 C3      D3  I1           F2 F3 (gated)    H2 H5 I3 I4
```
Critical path to the first legitimate L3 (execution claim): A2 → A8 → B10 — days. Critical path to a *verified* answer (the §3 step 2): B2 → B6 → B7 → A5. Journey B: A11 → D1 → D2 → D3. E/F/G/H are parallel and mechanical once decided.

## 14. Risk register

| Risk | Signal | Mitigation |
|---|---|---|
| Sweeper commits half-verified work (it committed tonight's slice mid-verification) | commits under the owner's name minutes after an edit | run suites before editing shared files; note "verified by" in bead closes, not in commit messages |
| Two agents edit the same seam (solve.rs, spine files) | Agent Mail/SendMessage claims | claim before editing; pathspec commits; the receipt-head rule forces sequencing |
| Refinement (B2) blows the memory budget on real bodies | Steiner count vs `max_tets` | refuse with the count; the budget is the project's declaration |
| Verified-colour bound (B6) is not tight enough to be useful | efficiency index ≫ 10 | report the index; the colour is still Verified, the width is honest |
| Marquee never descends after the sign fix | compliance non-monotone | D1 kill criterion; report the mechanism |
| LBM thermal port misses the Graetz check | > 5 % at stated resolution | I1 kill criterion; cards stay Level-A |
| Docs drift again after A5 | `check-docs` red | doc-facts inventory is the only source of numbers |

## 15. Falsification and logging standard (applies to every bead)

- **Falsifier named** in the bead body: the exact command and the expected refusal or delta.
- **Receipt retained**: path, schema, digest; the receipt names the commit and host fingerprint.
- **Logging**: stage, input digests, verdict, budget terms, wall-clock — the lane's JSONL alone must locate a failure.
- **Tolerances measured**: value, source run, headroom factor.
- **No `#[ignore]` on a true defect**; a red test gets an owner bead with the failure text.
- **Kill criterion** for every research-grade item (B12, D1, D2, F3, I1).

## 16. Bead mapping

Existing steering beads carry A1–A7 (q61wp.1–.6), B1/B5/B6/B7/B10 (q61wp.8 closed, .9, .11, .14, .13 closed at 974b1cc6), D1–D3 (q61wp.16–.20), E1–E2 (q61wp.26 closed, .27), F1 (q61wp.28), G1 (q61wp.39), H (q61wp.29–.33), I (q61wp.34–.43; .36 closed). **Beads created from this plan (Phase 3a, 2026-09-02, label `bridge-plan`):** B2 = q61wp.44, B3 (+A12) = .45, B4 = .46, B8 = .47, B9 = .48, B11 = .49, B12 = .50, C1 = .51, C2 = .52, C3 = .53, D4 = .54, E3 = .55, F2 = .56, G2 = .57, G3 = .58 (owner decision), G4 = .59, A9 = .60, A10 = .61; A11 is a note on .16. Dependencies as in §13 (C2→C1, C3→B4, F2→.28, .14→B9 and B2, .11→B2, B11→.13 and B2, D4→.19); no cycles. Refinement rounds R1–R4 live as dated notes on the beads.

### 16.1 Status (generated from the tracker, 2026-09-02)

Steering epic `frankensim-rc-root-q61wp`: closed 18, in_progress 13, open 28. Items are the plan's codes read from each bead's title; `—` marks beads that are not plan items (owner decisions, hygiene). Regenerate rather than hand-edit: `br list --status open --status in_progress --status closed | grep q61wp` and the same title parse.

| Item | Bead | P | Status | Title |
|---|---|---|---|---|
| A9 | q61wp.60 | P1 | closed | A9 Remove the fabricated kernel attribution from scripts/ci/e2e_extreal_vertical_profile.s |
| A10 | q61wp.61 | P2 | closed | A10 Register the examples freshness lane (22 checks) and the vertical-profile lane in docs |
| A13 | q61wp.63 | P1 | closed | A13 export of a run retained under an older receipt schema refuses as unknown-run: name th |
| B2 | q61wp.44 | P0 | in_progress | B2 Goal-oriented mesh refinement + quality floor after recovery (conduction QoI becomes a  |
| B3 | q61wp.45 | P1 | closed | B3 Recovery budget derived from the declared memory budget (default as floor) + recovery s |
| B4 | q61wp.46 | P1 | open | B4 Facet recovery for the rest of real geometry: polygonal loops with holes, incremental f |
| B8 | q61wp.47 | P2 | open | B8 frankensim compare: diff two retained runs by identity (QoIs, budgets, stage receipts)  |
| B8a | q61wp.62 | P1 | closed | B8a report/package export verbs take 60-130 s on a 7-stage ledger: profile load_completed_ |
| B9 | q61wp.48 | P1 | closed | B9 Level-A hand-calculation row for the heatsink (fin efficiency x Hausen developing-flow  |
| B11 | q61wp.49 | P2 | open | B11 Transient conduction stage behind an explicit project flag, and the enclosure example  |
| B12 | q61wp.50 | P3 | open | B12 Order-canonical meshes: geometric simulation-of-simplicity tie-break so identical geom |
| C1 | q61wp.51 | P2 | open | C1 STEP import path parity with STL for the heatsink body: same assignment, volumetricizat |
| C2 | q61wp.52 | P2 | open | C2 Face-set assignment selectors from STEP named faces so a chip footprint can be a region |
| C3 | q61wp.53 | P2 | open | C3 Tracked corpus of physical bodies with generators and freshness-lane rows (enclosure wi |
| D4 | q61wp.54 | P3 | open | D4 (stretch) Persistent-homology density constraint on the marquee level set |
| E3 | q61wp.55 | P2 | in_progress | E3 Bead template hygiene: every implementation bead carries goal, falsifier, seams, receip |
| F2 | q61wp.56 | P2 | open | F2 Plan §14.1 performance page: bars restated as measured values with dated receipts; orig |
| G2 | q61wp.57 | P2 | closed | G2 Shared build hygiene: per-agent private CARGO_TARGET_DIR, rch as the root-workspace def |
| G3 | q61wp.58 | P2 | open | G3 OWNER DECISION: free space on yto (verification host at 100 percent) — which build targ |
| G4 | q61wp.59 | P3 | closed | G4 Native tooling notes: the tracked target/debug/xtask is a Linux ELF on the Mac; documen |
| — | q61wp.1 | P0 | in_progress | Fix four committed-red test targets; add a no-run workspace test build to the DSR quality  |
| — | q61wp.10 | P0 | closed | Wire the QoI stage: extract_thermal_qois → requirement verdict with colour and 8-term budg |
| — | q61wp.11 | P1 | open | Guaranteed equilibrated-flux error bound for the conduction QoI (Verified-colour discretiz |
| — | q61wp.12 | P0 | in_progress | Make report, package, run, compare real: ledger-traced renderers, one-command run |
| — | q61wp.13 | P0 | closed | cooling_01.sh becomes the honest six-stage lane; retain the receipt; promote L3 via the re |
| — | q61wp.14 | P0 | open | Journey A falsifier battery: independent client + checker, hostile twins, hand-calc anchor |
| — | q61wp.15 | P1 | open | JOURNEY B — the P2 marquee un-gated: SDF → CutFEM → adjoint → optimizer → geometry, with c |
| — | q61wp.16 | P1 | in_progress | Un-gate fs-marquee and make run_study a real 2-D level-set topology-optimization loop |
| — | q61wp.17 | P1 | open | Marquee falsifiers: rung climb, body-fitted cross-solve, adjoint-FD, objective twins, repl |
| — | q61wp.18 | P1 | in_progress | Certified 3-D cut quadrature on implicit regions (Saye-style dimension reduction + interva |
| — | q61wp.19 | P2 | open | 3-D marquee on an fs-rep-sdf VDB grid with DWR octree refinement; optimization.marquee-top |
| — | q61wp.2 | P0 | in_progress | Demote thermal.conduction-solve to L2; make check-maturity read the lane receipt for any L |
| — | q61wp.20 | P1 | open | frankensim study verb: run the marquee through the product pipeline with report and packag |
| — | q61wp.21 | P1 | closed | OWNER DECISION: park leapfrog-2026, theorem lanes, machine flagships, Euler lab beads (~1, |
| — | q61wp.22 | P1 | closed | OWNER DECISION: P0 performance bars — fund kernels to the 80 % targets or re-baseline with |
| — | q61wp.23 | P1 | closed | OWNER DECISION: advance constellation.lock to the fast-forwarded sibling heads, or build a |
| — | q61wp.24 | P1 | open | OWNER DECISION: adjudicate the seven retained instrument listening receipts (about 30 minu |
| — | q61wp.25 | P1 | closed | OWNER DECISION: build or retire IGA shells, turbulence, compressible flow, FMM-VPM from v1 |
| — | q61wp.26 | P1 | closed | Execute the parking decision with br defer; write the un-park criterion on each parked roo |
| — | q61wp.27 | P1 | open | Bead-graph hygiene: stale in_progress audit, P0 re-tier via tropical critical path, epic c |
| — | q61wp.28 | P1 | open | P0 measurements: fix SpMV STREAM denominator, measure cancel latency, citable x86 GEMM; cl |
| — | q61wp.29 | P2 | in_progress | Wright Flyer finish-out: redeploy current dist, measure V-14 on a qualified device, decide |
| — | q61wp.3 | P0 | in_progress | fs-cli report.rs/package.rs: replace fabricated literals with declared gaps; de-vacuate th |
| — | q61wp.30 | P2 | open | Expose one gated instrument in fs-wasm and the Apple catalog; budget rows; jet receipts in |
| — | q61wp.31 | P2 | in_progress | Euler cinematic: retain one 1080p daily-fixture frame and one campaign JSONL, or park h7xu |
| — | q61wp.32 | P2 | in_progress | Apple app runtime proof: restore Info.plist metadata, run XCTests, launch on three form fa |
| — | q61wp.33 | P2 | open | Redeploy frankensim.org with current fs-wasm; bring fs-wasm into the suite-receipt univers |
| — | q61wp.34 | P2 | open | Fluids for the wedge: LBM G2 lanes on by default; Boussinesq conjugate channel as Level-B  |
| — | q61wp.35 | P3 | open | GATED EPIC: 3-D incompressible Navier–Stokes with scalable saddle preconditioning (after W |
| — | q61wp.36 | P3 | closed | Execute the retire-or-build decision: dated plan/README edits or gated epics for IGA, turb |
| — | q61wp.37 | P2 | open | Split instrument synthesis out of fs-couple into fs-instrument; fs-couple states its coupl |
| — | q61wp.38 | P2 | open | FrankenScript executor v0: lower admitted studies to the shared stage pipeline (Journeys A |
| — | q61wp.39 | P1 | in_progress | Execute the constellation decision: advance pins via the compatibility train (or build at  |
| — | q61wp.4 | P1 | open | README/QUICKSTART/plan §16 truth pass: L3 count, .fsim v3, verb expectations, workspace in |
| — | q61wp.5 | P1 | in_progress | Clear the five violating xtask gates: manifest, program-metrics, fs-g1-train serde, fs-sim |
| — | q61wp.6 | P0 | closed | Fix failing g0_conduction_stage_executes_declared_card_backed_contact (coincident boundary |
| — | q61wp.7 | P0 | open | JOURNEY A — Cooling 0.1 completes six stages and earns a receipt-backed L3 |
| — | q61wp.8 | P0 | closed | Give heatsink-fan and cooling-enclosure real cooling.conduction sections |
| — | q61wp.9 | P0 | open | Conjugate coupling: branch-fed Robin rows, IQN-ILS fixed point, coupling residual in the b |

## 17. What this plan deliberately does not do

- It does not re-beadify the 880 KB of plans; parked work stays parked until a journey consumes its solver.
- It adds no harness beyond R1 and the gates that exist.
- It deletes nothing; fabricated files are rewritten in place; deletions wait for the owner.
- It does not promise physics that has no solver: retired items stay retired until a G1 ladder exists.

## 18. Round log

- **Round 1 (2026-09-01, late):** first tracked version; superseded §8 of `docs/REALITY_CHECK_2026-09-01.md`; added workstream C and the B2/B3/B4 mesh items; added A8/A9.
- **Landings, execution pass 3 (2026-09-02, 02:45–08:30):** B2a (flat-tet repair by edge removal in `fs-mesh`; comb 9 flat tets → 0, min dihedral 6.4°; conduction receipt v5 with `mesh.quality` and recovery evidence incl. `flat_tets`), B2b (quality floor: a surviving flat tet or min dihedral < 1° refuses `cli-solve-conduction-mesh-quality`), B8a closed (exports 60–130 s → 0.5 s; cause was physics replay on export; `ResumeProof` split, disclosed as `verification`), A13 partial (`cli-solve-run-incompatible` names the count and reason of inadmissible retained operations), truth repair: fs-cli CONTRACT's verb paragraph still claimed `report`/`package` refuse `cli-stage-unavailable` — rewritten. Tropical critical-path artifact repaired (invalid JSON; deferred beads counted as live). **B2 ladder slice (306a03ef + the fs-cli commit that follows):** `refine_uniform` in fs-mesh; `solver.fidelity = "ladder"` runs three uniform rungs, receipt v6 + QoI receipt v2 + report convergence section; the FIRST measured budget term (discretization, 1.1 mK data-range on the heatsink); linear gate follows `tolerance-rel`; fs-report's convergence JSON block (dead code writing Rust debug text) fixed; freshness lane 22 → 33 checks; three more stale no-claim bullets in fs-cli CONTRACT rewritten. **B4 kernel slice (fs-mesh):** the body corpus (`tests/body_corpus.rs`: rotated two-fin comb, plate with a through-hole) found and fixed a Delaunay kernel defect — the coplanar ghost rule's apex `a + n` rounded onto the plane on near-collinear hull slivers, growth repair then swallowed a hull vertex on every rotated body (real CAD is never axis-aligned); plus the audit now checks vertex presence, `recover()` audits first, and the flat-tet repair handles wall-touching and boundary-embedded slivers. Rotated comb: 247 tets, exact volume, no flat tets; the tracked heatsink shell meshes from its bytes; the four-fin shell rotated 35°/21° still refuses (coplanar sliver chains — the next B4 increment; a nine-decimal copy is worse, so STL precision is part of meshability). B2 WORK 1 (constrained refinement) landed as infrastructure with interior-only insertion and measured evidence; wall splitting is opt-in and unclaimed (needs a CDT-consistent facet split).
- **Landings, execution pass 3 continued (2026-09-02, 13:00–20:00) — B4 recovery slice (fs-mesh):** the rotated four-fin shell's "sliver fans" were a symptom. A new per-region closed-tile-surface check (refusal `recovered facet tiles do not close the region surface`) found ONE hole: two facets meeting at a crease tiled their shared segment with different vertex chains (one across the original edge, one through the midpoint minted on it — both passed the per-facet test), the seed flood walked through it, and the audit tripped on an exterior zero-volume tet far away. The edge survived its own midpoint because nearly coplanar HULL layers carry flat tets whose circumspheres are so large that an f64 midpoint a rounding hair off the plane lies outside them (14 such midpoints on that shell). Coplanar tilings then failed because every co-circular quad carries the kernel's zero-volume tet with BOTH triangulations as faces, so "all in-plane faces" is a double cover (one strip reached 4614 sub-triangles). Fixes: tiling free edges must equal the chord chains of every mesh vertex on each facet edge; faces skipping a chain vertex are never tiles; a present own sub-triangle that skips one counts as missing (balanced bisection adopts it — fanning over the chain was a measured dead end: 3393 of 3703 Steiner points on the comb that needs 136); the coplanar tiling is the sheet on one side of the plane (boundary of that side's tets; both sides tried), the historical answer kept byte-identical. Corpus: `heatsink-rotated.stl` tracked and pinned (378 tets, 154 vertices, 98 Steiner, exact volume, two interior flats disclosed); the same shell at f32 precision (what fs-io's STL reader welds) meshes too (727 tets, exact volume); axis-aligned bodies unchanged; fs-mesh and fs-cli suites green. CONTRACT items 20–21. The CLI refusal that remained was resolved in the next entry.
- **Landings, execution pass 3 continued (2026-09-02 23:00 – 2026-09-03 03:00) — B4 closed through the product path:** the crate replayed the CLI's exact point set with an identical recovery trace, so the divergence was after recovery; the probe with reversed triangles reproduced the refusal exactly. Root cause (c17a7906): `fs_rep_mesh::repair::unify_orientation` decided a shell's global orientation from the winding number at the VERTEX centroid, which for a finned body lies in the air, where the winding is a 1e-16 rounding residual of arbitrary sign — the rotated shell was inverted at STL import, and fs-io reports the enclosed volume as |V| so nothing downstream could tell. The vote is now the signed enclosed volume (conformance `rmesh-006` pins both starting orientations of a comb; the supplier-corpus golden changed by one receipt's text only, all eleven shells' decisions unchanged), and fs-cli's `region_specs` orients each region from its own surface's signed volume (4474e5d5). The CLI then stopped at the 1° mesh-quality floor: f32 import precision leaves near-flat slivers (volume 1e-6 of the largest, dihedral 1e-6°) the flat repair never saw. Landed: sliver repair by dihedral with volume-inclusive conservation (4720b6fe, 28 → 2 slivers), needle removal (the stale edge whose chord carries another vertex of the tet) and up to three rounds of Steiner perturbation with rebuild, one vertex per survivor along its own constraint, kept only on strict improvement (ea86edbd, 2 → 0 at f64 and f32). RESULT: `heatsink-fan-rotated.fsim` imports, solves all seven stages and reports; axis-aligned T_max 301.99578 K (713 tets) vs rotated 301.99562 K (704 tets), a 0.16 mK difference on an 8.85 K rise, inside the 1.1 mK discretization bound — the freshness lane's step 9 requires agreement within 1 mK. Also: a HEAD compile break in `fs-mbd` (another agent's module importing the crate's own `Vec3` where `JointModel::revolute` takes `fs_ga::Vec3`) blocked every CLI build and was fixed (63516eda); the NVMe filled to 38 MB free mid-pass and was cleared by the owner (measured command list in memory); the host ran at load 500–1000 for hours, starving builds.
- **Landings, execution pass 3 continued (2026-09-03, 15:30–17:00) — B4 complexity gate and C3 enclosure.** Carried to HEAD inside another agent's tree commit `4836e81d`, whose message is not this work's; the measurements are here. Probing the gate with tessellated cylinders showed the cost was never recovery — at 1280 facets all facets recover with ZERO Steiner points, because the Delaunay already contains the surface — but the flat/sliver repair. It swept a fresh face map per round inside a fixed `0..32` loop, so it stopped after 32 removals however many candidates existed (767 found, 17 removed, 5 s). It now sweeps every candidate against one face map and rebuilds only after a commit; zero-volume tets go first and unbudgeted (sharing one queue with slivers left 53 fatal tets where priority leaves 1) while dihedral slivers share a flip-attempt cap; the Steiner perturbation moves a bounded number of vertices per round and is skipped once more than that many tets survive. Whole pipeline 12 s → 1.3 s on that body. Recorded as a NO-CLAIM (fs-mesh CONTRACT item 24): a co-circular tessellation is not made usable by repair — its census (1373 tets under 5°, radius-edge 1642) is refused by the conduction quality floor and the body needs refinement, not repair. New corpus body for **C3**: a vented enclosure, a box shell whose interior void reaches the outside through a slot so no part of it is a sealed cavity and every wall is a thin feature — 188 facets recovered with a single Steiner point, 1137 tets, exact volume, smallest dihedral 2.0°. Its first draft was non-manifold, which is the reusable lesson for generators: a face carrying a vent edge must subdivide its neighbours' shared edges too, so every face of both boxes is emitted on one shared breakpoint grid. Verified: fs-mesh green in debug (corpus 6/6 in 13.6 s, conformance 26/26) and release, rotated heatsink unchanged at f64 and f32.
- **Landings, execution pass 3 continued (2026-09-03, 17:00–18:10) — B4 item (b), first slice.** Carried to HEAD inside another agent's tree commit `39fa2540`; the measurements are here. `recover_facets_with_points` rebuilt the entire face set once per PENDING FACET inside every pass, so a pass cost O(facets × tets) in map inserts. Nothing about a facet's round changes the mesh unless it inserts a Steiner point, so the pass now carries one face set and refreshes it only after an insertion, and the round-cap trace reuses that set instead of building a second. The shape of the waste, measured on the vented enclosure: 188 facets over 1137 tets with ONE Steiner point inserted, so 188 full face maps were built per pass to observe a mesh that changed once. **No wall-clock claim**: the comparison run landed on a host swinging between load 44 and 692, which inflated fs-mesh conformance from 72 s to 1170 s in the same run, so the effect is recorded as the term removed and must be re-measured on a quiet host before any number is quoted. The full fs-mesh suite is green with the change and every corpus outcome is unchanged. **Process note:** this is the third consecutive increment (`4836e81d`, `39fa2540`, and earlier `df959c71`) carried to HEAD by another agent's tree-wide commit while verification was still running, under a message describing someone else's work. The code was green each time, but a tree-wide sweep cannot know that; it is a standing hazard to HEAD and an owner decision, not something this lane can fix from inside.
- **Landings after round 3 (2026-09-02, 00:00–02:30):** A8 (gap-table truth), A9 (vertical-profile fabrication removed), A10 (lane registration), B3 (+A12: receipt v4 with mesh quality and recovery evidence; measured 0.000° dihedrals and 9 flat tets on the comb), B9 (heatsink NTU anchor 301.982 K vs solver 301.996 K), G2/G4 (build-hygiene section), A5 partial (README command reference, three example READMEs, the quickstart rewritten around the seven stages, the run-id capture, the exports and the three named refusals); q61wp.13 (first receipt-backed L3, NobleLion); closes on evidence: .6, .8, .10, .12 (blocked by 6.9/6.10 owners), .26, .36, .45, .48, .57, .59, .60, .61, s2l9v. New findings filed: A13 (q61wp.63, schema-drift runs reported as unknown), B8a (q61wp.62, 60–130 s exports). Not committed by me and not mine: a locally resolved `Cargo.lock` recording frankensqlite 0.3.15 against the 0.3.14 pin (G1 territory).
- **Round 3 (2026-09-02, early):** added §2.1 — eleven mathematical instruments, each bound to an item and a falsifier (DWR goal adaptation, equilibrated flux, conforming-Delaunay termination, simulation of simplicity, sliver exudation, e-process acceptance, interval-isolated Saye quadrature, ghost penalty, topological derivative, tropical critical path, IQN-ILS as a gated fallback); B2 upgraded to goal-oriented adaptation with the uniform ladder as control; B2's falsifier gains the ≤ ¼-tets and effectivity-index checks.
- **Round 2 (2026-09-02, early):** A8 landed and recorded; verified every cited seam by name (Aitken not IQN-ILS; `newton_roots_bounded`; `VdbGrid`; the Python client path; the LBM release lanes and their beads); added R7 and B12 (order dependence), A11, A12, D4, the coverage matrix (§3.1), kill criteria, the risk register (§14), the receipt-head sequencing with q61wp.13.
