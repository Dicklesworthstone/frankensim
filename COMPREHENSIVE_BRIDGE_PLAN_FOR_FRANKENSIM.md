# Comprehensive Bridge Plan for FrankenSim

> **Plan status (2026-11-24):** Superseded as the active execution plan by convergence epic `frankensim-rc-1109-root-3gc12` (label `reality-check-2026-11-09`); retained as historical September 2026 bridge evidence.

## 2026-12-23 reality check (UTC)

**I would use FrankenSim to compare specific designs today. I would still
check the evidence by hand before acting on a recommendation.** The clearest
positive result is a fan-cooled chip. Given three allowed power settings,
the solver chose the highest that met the stated probability target. An
independent calculation selects the same setting. On a different heatsink,
the one-line uncertainty display leaves out over 21 K of known contributions.
A reader would have little reason to investigate the boundary conditions first.

The convergence epic remains the execution plan. See [the new issues](#what-the-queue-missed)
or run `br show frankensim-rc-1109-root-3gc12.30`.

I would make the next release about one decision a stranger can reproduce.
Let them change the load, see what controls the answer, pay only for work they
need, and hand a colleague a package that says exactly what was established.
Keep that first release at **Estimated** unless a specific claim earns more.
The release, the numerical proof and the physical validation each have their
own acceptance test below.

**What this review covers.** I read the operating contract, README, technical
plan, addendum, domain plans, specifications and earlier bridges. I compared
them with implementations, tests, retained outputs and public assets. The
source baseline is `main` at `dd065750a4`. The shared tree already had 414
modified, two deleted and 146 untracked paths at intake. I kept three kinds
of evidence separate.

* **Run** means I exercised the stated path. Unless specified, native runs used
  the existing 21 December arm64 debug CLI reporting `9edfaae5f1 dirty`, build
  `c0e544fefc`. It predates several repairs. Its success or failure cannot
  certify the tip. I used fresh output directories and retained negative controls.
* **Source** means the committed baseline. **WIP** means changes visible
  during review, including untracked code. Those files continued to change.
  A test in source describes expected behavior until run on that build.
* **Live** means bytes fetched from the public URL. A matching engine digest
  establishes identity for that asset. It says nothing about which presets the
  page applies, a listener's judgment or performance on a visitor's device.

**Would finishing the existing queue finish the project? No.** At intake `br`
showed 992 open, 311 in progress, 57 blocked, 1,187 deferred and 2,912 closed.
Completing the first two groups would leave real counterexamples to closed
issues, deferred scope, untriggered research and tests that require equipment,
independent observations or people. Adding the blocked group would not fix
that. A forecast for that queue cannot answer when a colleague can reproduce
a design decision. Use the pass conditions below to decide what is ready.

### What a user can test

Of 36 user tests, six worked on the named examples, 22 worked in part,
five lacked adequate evidence, one needs a different approach, one lost
current evidence and one has no results at the required level. These tests
vary in scope and overlap. They cannot give a completion percentage.

`RC` means `frankensim-rc-1109-root-3gc12`. In each group of issue references
a short suffix continues the preceding prefix, so `.29.8, .19` means
`RC.29.8` and `RC.29.19`. Other prefixes are `huq` (foundations),
`MR` (material-reality-ui2if), `Sep` (rc-root-q61wp) and `E` (extreal-program-f85xj).
The main section numbers refer to [the technical plan](COMPREHENSIVE_PLAN_FOR_FRANKENSIM.md).

| # | User test and source | Status | Evidence and next acceptance test |
|---|---|---|---|
| 1 | Install, run and explain a file on a clean host (README, §11) | PARTIAL | [Public releases](https://github.com/Dicklesworthstone/frankensim/releases) returned an empty list. WIP adds short inputs for a heatsink, slab, bracket and kitchen in `short_form.rs`. Test a shipped binary, cards and examples with an unaided first-time user outside the checkout (.29.8, .19, .63, .66, .73). |
| 2 | Import the same part through STL and faceted STEP (§7) | WORKING | The fan heatsink produced identical VTU bytes and peak temperature. STEP root 5001 worked and 5002 refused. Repeat with an independently supplied part. |
| 3 | Convert unfamiliar CAD within tolerance (§7, AP242 slice) | PARTIAL | The 21-case CAD scorecard retains 3 clean imports, 18 refusals and zero human-locked cases. `frankenscript.rs` routes a sphere. The richer `step_brep` library has the surface error below. Prove each admitted edge and keep unsupported trims explicit (huq.10, E.11.6). |
| 4 | Change one cooling input and read a defensible margin (README, §8) | PARTIAL | Seven stages, HTML, JSON, VTU and a checked package work. WIP adds `solve/peak_limit.rs` for steady surface heating on the solved shape, plus one-input sensitivity searches. Check the peak against a separate reference, including refusal for unsupported physics (.29.11, .65). |
| 5 | Replay, trace and export results (§11.2) | PARTIAL | Independent steel runs compared cleanly on 7/7 operations. Steel versus slab rejected at operation 0. Two builds can still have one producer identity. Assembly and UQ exports have distinct failures below (.29.63). |
| 6 | Execute a program or ask a declarative question (§11.1) | PARTIAL | Nine bound verbs. The `.fs` heatsink matched direct numerical results, VTU and package root. Report bytes retain local import history. General objective graphs, `flux.*` and typed cross-domain questions need executable paths (fw1u, gp3.11). |
| 7 | Compose a device from parts and cards (§8.4, Component v1) | PARTIAL | Real six-stage runs and an energy ledger. The frozen contract has an oracle loophole. Twelve migration records do not count all legacy owners. Require one shared path and a non-input prediction per promoted owner (RC.8, .12, .13, .14). |
| 8 | Predict motion from a gear-pair description (extension §10) | WORKING | All 501 samples agree with the independent discrete solution below. The stiffness is supplied. Contact geometry, load sharing and losses still need the tooth model (.29.74). |
| 9 | Make a decision from a gallery requirement (assembly guide) | PARTIAL | The summary covers 35 of 40 files, with 47 indeterminate outcomes. Only 60/61 inputs match the baseline and 46/61 match WIP. The runner changed too. Fixed-face controls exercise pass, fail and overlap separately. Refresh against the exact runner, inputs and card versions (.29.5, .7). |
| 10 | Differentiate a transient peak (§8.7) | WORKING | Six forward runs support three sensitivities on the repeated enclosure pulse below. Recheck ties and active-set changes before using a gradient across them. |
| 11 | Choose a workload under uncertainty (§§8.8, 9.6) | WORKING | The predeclared finite family and seed 73 agree with an analytical probability. The equilibrium RQMC example also returned the correct joint 0.5 for two 0.75 marginals. Neither establishes field reliability. |
| 12 | Resume an interrupted optimization (§9) | WORKING | Two one-update bracket calls matched a two-update call on trace, design, iterations and JSON report hashes. Zero prefix updates were replayed. Both reported budget exhaustion at 2/32. Test whole-ledger equality separately (4fs7g). |
| 13 | Prove how good a bracket is (§§9.5, 16 P2) | PARTIAL | Same executable, different inputs, different outcomes below. WIP improves the design and adds a checkable floor. Compare identical load, area and geometry and bound the delivered shape (.29.12, .28). |
| 14 | Optimize a raw 3-D SDF with a composed guarantee (§16 P2) | PARTIAL | `fs-topopt` and the `sdf3-study` path implement real response and strength calculations. The default CLI refuses that feature. Close geometry, discretization, algebra and optimality on one run before promotion (huq.11, ti4c2). |
| 15 | Cancel losers without corrupting selection (§9.6) | PARTIAL | Commit `ab15ea9038` does real mid-solve cancellation. The old post-hoc race description is obsolete. Audit counterexample below. The broad e-raced optimizer promise remains open (huq.14–15). |
| 16 | Allocate accuracy, memory and time end to end (§§5, 11.4) | PARTIAL | `fs-session/src/estimate.rs`, preflight cost curves and `fs-plan` exist. The generic CLI driver constructs an infinite budget and ignores the outer context in the solver closure. Demonstrate enforcement and beat hand allocation on equal-error cases (huq.15, RC.28). |
| 17 | Meet both architecture targets (§§13–14) | UNPROVEN | P0 closed against the September rebaseline. Four-worker drain p99 was 17.86 µs on x86. Apple reports drain p90 of 166.1 µs and **worker-observed** p99 of 287.4 µs. Repeat the same metric on both builds within the owner limits (huq.21, .25, 712t, 4be2). |
| 18 | Solve and certify the three flagships (§15) | PARTIAL | `fs-flagship-e2e` uses proxy aero, fibre frames and free-surface pours. `fs-wasm/src/flagships.rs` exposes reduced versions. Recorded-motion sections are WIP. Demonstrate one frame with refusal-aware drift risk, then a physical pour and a screened-to-refined Pareto set (huq.12–14, f5fk, .29.14). |
| 19 | Turn fields into pictures and use images in optimization (§10) | PARTIAL | VTU export, volume rendering, path transport and local derivative tests exist. The main `cinematic` command only admits a plan. Follow the separate Euler path below and verify an image derivative against perturbations (h7xu5.8–9, iqh9). |
| 20 | Produce a portable global proof (§§7.8, 9.8) | PARTIAL | `fs-sos` is used in flagship fixtures. The WIP truss dual concerns continuous plastic areas on one grid. Compare its floor against a feasible design on that grid, and re-solve catalogue tubes separately (.29.67, huq.15). |
| 21 | Reuse previous solves across edits (Addendum 2, 10) | WRONG_APPROACH for slack reuse | `solve/recompute_cache.rs` carries the discrepancy on a cache disposition. It must enter the engineering interval or trigger a fresh solve. Test a decision boundary, repeated edits and changed requirements. |
| 22 | Tie an experiment to a current executable (§13) | REGRESSED | Three L3 producer hashes reproduce at their own commits and have since moved. The L4 hash fails even there. Repair the evidence path before renewing any level (.29.3, .5). |
| 23 | Predict unseen measurements and pass field checks (§13) | NOT_STARTED for D/E results | The scorecard has 24 A, 7 B, 6 C, zero D and zero E datasets. Freeze one previously unseen prediction and comparison rule before receiving data (.29.10, E.7.5). |
| 24 | Beat a real alternative on the same problem (§§14–15) | UNPROVEN | Recorded comparison values and development fixtures do not measure matched cost at equal error. Publish the geometry, tolerances, failures and losses for the three proposed cases (.29.9, .26). |
| 25 | Select a compatible material with defensible uncertainty (material plans) | PARTIAL | Catalog preview accepted 911 of 917 bundles and refused six contact tables. Dedicated contact code exists. 6,277 of 6,472 raw seed property rows lack uncertainty. Prove identity, range, axes, provenance and a downstream calculation (.29.23, .31–35, .73). |
| 26 | Swap materials in a coupled object (material reality MR48–75) | PARTIAL | The 316 card admitted 273–400 K and refused 401 K. One of seven lead cards partly covered fusion in a small probe. Show the mass, thermal, contact and sound consequences through heating and partial melt (MR.8, 7sga6). |
| 27 | Design machines by declaring connected parts (extension E0–E8) | PARTIAL | Real `fs-phs` circuits, drives, `fs-control`, mechanical owners and gas slices. WIP adds linkage synthesis. Prove the motor-to-gear and engine paths separately before complete machines (.29.29, .44–48, .74, .77–78). |
| 28 | Give an operator a useful kitchen answer (kitchen plan KM0–KM9) | PARTIAL | Mall QSR returned 115 metrics with five omissions. The native result matched the local Lab WASM fixture byte for byte. Establish a site-specific decision with measured inputs and prediction errors (.29.36–43, .61–62, .76, .79). |
| 29 | Establish kitchen prediction quality (KQ1–4) | UNPROVEN | All 19 retained comparisons are KQ1. Three inside strict, two loose only, twelve outside and two lose to a null. Zero green or live defaults. Freeze an independent trace for each promoted claim. Fix censored time and changed inputs first. |
| 30 | Compute sound that changes with physics (§8.10, building blocks) | WORKING | December 19 renderer, offline. Block sizes 127 and 128 and the graph agreed. Shortening the bore from 0.50 to 0.48 m shifted the spectral peak from 112.8 to 117.2 Hz. At the default scale the separate 0.25 s case clipped 11,933 of 12,000 samples. Do not use that waveform as fidelity evidence. |
| 31 | Recognize no difference on unseen playing (instrument plan QP–Q5) | UNPROVEN | No family has the joint held-out perceptual and spectrogram result. The registry has 23 green mechanism claims out of 73, with zero live defaults. Preserve the chosen model, controls and clean reference split through phrases and both equivalence tests (.29.16–18, .59, RC.12.8). |
| 32 | Play the same model and controls the public hears (instrument plan) | PARTIAL | Eight families now have retained page grades. The live whistle module matches the checked-in bytes. Match the active player, controls and take too. Enforce the live-default rule before promotion (.29.6, .16, .17). |
| 33 | Fly, replay and compare against December 1903 (Flyer plan) | PARTIAL | 33 local tests passed, including replay. The deployed engine is older. Score the bytes that fly with the declared wind, flight durations, censoring and failures visible (.29.24, .27, .49–55, .69, .71–72, .80). |
| 34 | See computed state and stop a run (Apple plan) | PARTIAL | The Swift task can clear the UI while `frankensim_apple_run` is still synchronous. WIP adds results layouts. Require a Rust drain signal, then a second run with no stale publication on device (.29.56, .70, .75). |
| 35 | Reproduce the web demonstration (README apps) | PARTIAL | The public watch and turbine binaries matched their tracked snapshots. [Core WASM](https://frankensim.org/fs-wasm/BUILD.json) matched its manifest at `c45e5a3723`. Test each page on its actual bundle before claiming current source parity (RC.3, .29.25). |
| 36 | Verify this revision on supported builds (§§12–14) | UNPROVEN | All seven siblings are ahead of the pins. Strict checkout verification refused them. A current full DSR result and matching dual-ISA evidence remain outstanding (RC.28.1, huq.21, .25). |

### What the checks actually established

* The maturity registry counts a different set of 36 capabilities. It lists
  16 at L1, 16 at L2, three at L3, one at L4 and zero at L5 (Supported).
  Local `cargo lbuild --offline --locked -j 1 -p xtask --bin xtask` succeeded.
  Its `check-maturity` found five violations. `check-docs` found one stale
  record and `check-vv-scorecard` found two stale outputs.
  Checks for layers, schemas, enumeration, apps and both domain claim tables
  passed. The `cli.cooling-cht` receipt records `7f52c53b` for producer
  content at `eaf9d13902`. Recomputing there gives `ec522ff1`. The three
  L3 receipts match their historical producers. All four differ from the
  reviewed baseline, and the L4 dataset binding also failed.
* `dsr repos info frankensim` succeeded. Two attempts at
  `dsr quality --tool frankensim --dry-run` timed out without a gate result.
  Two remote-only RCH attempts exited 103 before compiling the CLI. The daemon
  was unreachable. The current CLI and repository gates remain unverified.
  A debug kitchen timing test missed its target under load. Longer browser and
  audio tests timed out and some older binaries refused newer material packs.
* The December 21 executable called the steel and slab cases compliant at
  explanation level zero while the retained requirements were indeterminate.
  Commit `b00c556589` addresses that projection. WIP also changes the slab's
  physical uncertainty calculation. Check each verdict against its own record.
  On the older build both assemblies ran and sealed, then `package` rejected
  both IDs. The baseline still routes them through the solve loader (.29.63).

<details>
<summary>Local dependency revisions at preflight</summary>

`scripts/ci/checkout_constellation.sh --verify-only` exited 1.
`xtask check-constellation-drift` timed out at 85 s. Direct Git history
comparison showed zero commits unique to each pin. The counts below
describe ancestry only. Local uncommitted changes are outside that check.

| Library | Expected revision | Local revision | Commits ahead |
|---|---|---|---:|
| `asupersync` | `d6364ac476b51b5dea9abeb10d7897d96ac8fba3` | `8b661d6df8203c789f09078365be1b75f1087f98` | 641 |
| `franken_networkx` | `ab73033517f47250ac9477148fc055f148e838b0` | `d44946cc88fe76cfac18e0d1a1f48d0dc7a1b127` | 1,284 |
| `franken_numpy` | `9b6b5828317dbeda36a6a9e53c8fa754527f0d0c` | `aadb4b00984c444bb80f932011a463ba447fe553` | 1,175 |
| `frankenpandas` | `38a4b26fe652d7a7783d7f8f5a0961cf19c9c1a0` | `fd2e4b43c9eb0d99ec95eb7441b9796b06a3a72a` | 1,634 |
| `frankenscipy` | `44c93c16bd84d52537acf47c56c698d46f344635` | `7f47c8d80159616b71f802dd080ccc6339060e51` | 471 |
| `frankensqlite` | `d5c68ea3ab4a938e4d6b38fdfbba86872c65e82f` | `b738d8ac27724c308da4ccec89a0dbd1d0fe2592` | 4,275 |
| `frankentorch` | `74df606bd5f1440d109deea115a0ab1bdf4cfd1b` | `f8004dcebec920bce73c5e99342d7f1ba87cb30f` | 257 |

</details>

### Which addendum promises reach the user?

The [19 proposals](COMPREHENSIVE_ADDENDUM_TO_FRANKENSIM_PLAN.md) have different
acceptance tests even when they share code.

* **1, 3, 6, 12, 13 and F** have working subsets in adjoints, evidence colours,
  falsifiers, packages, interfaces and objective reports. A structural checker
  pass says the supplied structure is consistent. The examples here do not
  establish independent physical validation, a trusted signature or release
  verification. Keep the evidence level of each input visible after composition.
* **2, 10, B, C and E** are partial. Changes since December 21 include fork,
  recompute and attempts to settle an indeterminate decision. The defects below
  affect exactly those paths. Prove reuse against a cold result, then compare
  shapes, merge independent edits and exercise an incompatible contract.
* **5, 9, A and D** have spectral, speculative, fidelity and Goodhart checks in
  selected paths. The `fs-flagship-e2e` flywheel campaign tests a constructed
  one-dimensional family. It cannot demonstrate six months of representative
  work, 30% acceptance and 1.5× savings, 70% adjoint coverage, a 2× planner
  advantage or an external audit. Respect `sj31i.18` and the activation rules
  even though `xpck.3`, `.4` and `.8` are closed.
* **4, 7, 8 and 11** need a user path or an explicit activation decision.
  Space-time primitives and observational inversions are narrower than the
  proposed charts. Show an outside implementation passing conformance, and
  let a user ask one bounded query with a typed refusal (fw1u, xpck.5).
  The learned-accelerator and neural-shape campaigns remain experimental.

### Evidence that changed the assessment

**Cooling and decisions.** Run `import` and `run` on `examples/heatsink-fan`
using the supplied STL or STEP project, SI units and the AA6061 reference pack.
STEP used target spacing 0.005 m. Both paths produced VTU SHA-256 starting
`51d7b2541614`, 301.995710 K against 353.15 K, 5 K required reserve and
24.775523 K headroom after known terms. Discretization was missing. The JSON
said `±0.0012 + NO-DATA: discretization`. Boundary conditions alone contributed
20.015229 K, model form 1.344027 K and geometry 0.018329 K. The known subtotal
is 21.378768 K. The correct action is to inspect the boundary data and close
the mesh term. A positive nominal margin cannot settle the requirement.

**Small edit control.** On `steel316_heated_bar.fsim`, 20 W and 20.1 W
in independent cold runs gave 290.335736446 and 290.337415128 K. Both
means follow the one-second energy balance `290 + P/(7960.74 × 467.69 × 16e−6)`.
Both decisions remained indeterminate. In `assembly_run/recompute_cache.rs`
one tolerance spans unlike units. A reused trace must account for the
0.001679 K difference and the changed heater work. This is a cold reference
for .30.4, with the warm comparison pending a current build.

**Handoff.** On `fan-correlated-hotspot.json` and `uq-fan-hotspot.json` the
serial and two-worker results agreed on 3/8 draws at or below 303 K.
In the same explicit ledger, `report` and `package` reopened the ordinary
network run but rejected the uncertainty ID with `cli-workflow-run-id`.
Switching to `FRANKENSIM_LEDGER_DIR` exposed competing child writers.
A separate ordinary run on executables with SHA-256 prefixes `1c72b3199024`
and `a62eaec20819` produced equal answers and identical purported producer
identities. The code hashes the crate name and version for that field.

**Independent numerical controls.** These check the implementation of
specified models. Hardware accuracy requires separate observations.

* `examples/cooling-network/fan-hotspot.json`, `uq-candidate-hotspot.json`,
  multipliers 0.5, 0.75, 1, target 0.9, family alpha 0.05, minimum 64 draws.
  Eliminating the two air temperatures in a direct 12-node tetrahedral solve
  gave `Tmax = 300 + 1.69066279558 P` in K for P in W. The fan delivers
  0.004 m³/s, split 3:1. Use the consistent volume mass matrix column for
  vertex 4, normalized to unit power. A point heat source gives a different model.
  All node temperatures agreed within 4.4e−11 K. For `P = m U` with U uniform
  on [0.8, 1.2], the exact fractions at or below 301.5 K are 1, 0.95742 and
  0.21807. The CLI rejected full power after 64 draws and selected 0.75 after
  1,111 more. The two intervals were [0, 0.41701] and [0.90003, 1].
* `adjoint-enclosure-pulse.json` reached 315.248094 K at 40 s. Perturbing
  log emissivity, log cooldown speed and the first power multiplier by
  ±0.0002 and rerunning both cycles kept the same peak step. Central
  differences agreed with the reverse sweep to within 2.7e−9 K per unit.
* `involute_gear_pair.fsim` reduces to one oscillatory coordinate θ₁ + 2θ₂
  and conserved momentum 2Iω₁ − Jω₂. The implicit midpoint phase advance
  is 2 atan(Ωh/2), with Ω² = k(1/I + 4/J). Maximum angle discrepancy was
  4.8e−18 rad against that update. The continuous peak differed by 5.65e−6
  rad, inside the step-halving estimate of 8.58e−6. Six other terms lacked
  evidence. The requirement remained indeterminate.

**Optimization.** On the same binary, 32 updates of `bracket-2d.fsim` from
`dd065750a4` gave 23.3770 J. Changing only the example to WIP (move 0.35 to
0.5, hole 1.5 to 2) gave 20.1659 J, with area fractions 0.44914 and 0.45037.
That 13.7% reduction cannot be credited to code absent from the binary. WIP
reports 11.95, 12.39 and 12.67 J on 32, 64 and 128 cells per side. Its
three-grid estimate of 13.2 ± 0.54 J and a 10.48 J lower bound on the best
layout answer different questions. Preserve both. Require a separate
fixed-shape enclosure before quoting a guaranteed optimality gap.

**Published cooling experiment.** I reran the four Pires–Fonseca points at
576, 1,440 and 4,860 cells. All twelve structural checks passed. Mean Nu went
from 5.25395 to 5.23465 to 5.23335. Independent inversion of the outlet heat
balance gave the following fine results. All four were high, within the protocol's 10.2–14.5% allowances.
The last two means differed by only 0.025%. Grid stability leaves the
common bias unexplained.

| Reynolds number | Paper curve | Calculated Nu | Relative error |
|---|---|---|---|
| 820 | 3.75 | 4.034698 | +7.59% |
| 1,200 | 4.50 | 4.941601 | +9.81% |
| 1,600 | 5.25 | 5.674237 | +8.08% |
| 2,000 | 5.90 | 6.282864 | +6.49% |

The six numeric fields reproduce the retained digest `2e5cef9819ca`.
Each fine-grid package reopened with the expected root and one result producer.
`scripts/e2e/level_c_validation.py` now hashes two additional fields, `run_id`
and `package_root`. My eight-field digest starts `c532b977617b`. Both
`xtask/src/maturity.rs` and `crates/fs-vvreg/src/level_c_receipts.rs` require six.
A new run alone cannot renew this evidence. Keep measurement rows and linked
ledger evidence distinct and verify their pairing. The experiment supports
average Nusselt number in this regime. Correct the fin-tip interpretation in
`docs/EMERGENCE_CHECKLIST.md`.

**Kitchen.** For the walk-in fixture in `crates/fs-cli/tests/surrogate_compile.rs`,
set nine deep pans, entry 140 °F, door traffic 15 min/h and 9,000 Btu/h.
The suggested three waves of six shallow pans require two undisclosed changes.
I used seed 42 and 150 calibration draws and replayed the resulting pack.

| Entry | Door open | Model upper estimate | Relative to the model's 41 °F cutoff |
|---|---|---|---|
| 140 °F | 15 min/h | 41.3 °F | Above |
| 130 °F | 15 min/h | 41.1 °F | Above |
| 140 °F | 13 min/h | 41.1 °F | Above |
| 130 °F | 13 min/h | 40.9 °F | Below |

I independently stepped the baseline two-node equations at 15 s, matching
the pack's first three quantities at all 1,152 grid points. In eight hours
676 reached both thresholds, 465 reached only 70 °F and 11 reached neither.
The last 11 were assigned zero minutes for stage two. For 82 of the 476
missing final crossings the reported stage-two upper estimate was at most
240 minutes. None passed all three screens. This is evidence of a bad time
estimate, with no observed full false pass at those vertices. Keep the
result conditional on the actual inputs and withhold safety conclusions.

**Public products.** The [music plan](https://frankensim.org/music-plan/technical-plan.md)
matched the local source. All 24 retained page grades were tuned. Of 371
measures, 155 were within strict tolerances, 164 outside and 52 lacked a
strict tolerance. In the separate offline ledger, 40 of 48 nominal held-outs
have prior use or share references. Of 54 held-out phrase entries, zero
were frozen. Seven listening receipts were pending. The xylophone B4 control
shows why those scores can mislead. At 300–350 ms, RMS relative to the first
50 ms was −67.4 dB simulated versus −19.7 dB recorded, despite 14 strict
passes. Adjacent C5 was −20.2 versus −19.2 dB. Score the decay as well as
the attack. Two offline control tests passed on the exact
[whistle](https://frankensim.org/tin-whistle/) module `bf1a26b8169e`. In the separate
offline engine, all 334 jig notes met the test tolerances and the median
dry-bore shift was −38 cents.

The [Flyer](https://frankensim.org/wright-flyer/) served `cbacc0454033`.
The tested local engine was `43a9134e42bb`. The public bundle excludes gusts and ground effect.
In the local historical comparisons, 17 of 29 quantities have limits,
including seven fitted quantities. Across 32 simulated days the fourth
flight's median was 12.5 m and 9.5 s against the recorded 259.7 m and 59 s.
The [Kitchen Lab URL](https://frankensim.org/kitchen-lab/) serves Kitchen Web.
By the end of the review its working tree had wired the stove, oven and
fleet matrix to WASM with a TypeScript fallback. The local Lab parity
test exercises a different application.

**Rendering.** `crates/fs-cli/src/cinematic.rs::finish_plan` returns
`cinematic-stage-unavailable` for execution. The separate December 20
`euler_cinematic_fixture` stopped before two 32 × 18 frames with
`FS-BEM-HELM-TOO-COARSE` (3.92 panels per wavelength, minimum 6). Smaller
images do not fix acoustic resolution. Keep the refusal, find an admissible
bounded mesh or frequency range and retest the preview before planning a
daily render (Sep.31). The separate `euler_disc_campaign --convergence-only`
reported a state difference of 6.84e−6 within its band. The 480 s limit
expired after two ranking rungs. There was no final campaign record.

### What the queue missed

These fifteen gaps had no specific open issue at intake (**NO_BEAD**).
Several were reachable through features already marked complete. The issue
numbers below are children of `frankensim-rc-1109-root-3gc12.30`. Each check
depends on its associated fixes. **Run** describes an older binary and
**Source** a counterexample by inspection. Reproduce both on the candidate.
List available fixes with `br ready --type bug --label reality-check-2026-12-23`.

| Fix | Check | Reaching case | Smallest useful correction |
|---|---|---|---|
| .30.1 | .30.16 | **Run** · Incomplete heatsink budget in `engineering_report.rs` | Use the engine's known subtotal and true dominant term, label all missing contributions and never imply a complete bound. |
| .30.2 | .30.17 | **Source** · `--until-decided` drops recompute policy and can run the first solve under the file's larger limits | Admit the first solve and every retry under the effective remaining time, memory and reuse policy. |
| .30.3 | .30.17 | **Source** · `voi_settle.rs` selects a single row even if a different requirement failed | Aggregate all outcomes, then choose a reason and next action. Permute failed, undecided and satisfied requirements. |
| .30.4 | .30.16 | **Source** · A 3.00 to 3.01 W fork can leave reuse error outside the decision. The steel assembly mixes units | Recompute unless the actual law permits reuse and its full discrepancy reaches the budget. Compare with a cold solve near a limit. |
| .30.5 | .30.18 | **Run** · The walk-in surrogate subtracts two 8 h cutoffs to obtain a zero-minute transition | Preserve censoring through interpolation and consumption or refuse the affected prediction. |
| .30.6 | .30.18 | **Run** · A reported pan split omits two changed operating inputs | Show the entire proposed scenario, replay it, and distinguish one-wave screening from evidence for a selected schedule. |
| .30.7 | .30.19 | **Source** · `LiveDefault` accepts green rows whose live-default field is false | Require a matching authorized row and measured budget, otherwise fall back or refuse. Retain explicit experiments. |
| .30.8 | .30.20 | **Source** · Four registrations in `fs-system` insert observed order 2.0 without measuring it | Use independent tracked oracles. A missing or demoted row must stay missing or demoted. |
| .30.9 | .30.21 | **Source** · The cubic STEP witness below bows by 2.109375 mm with straight trims and a flat midpoint | Bound the full surface against its triangles within 0.1 mm or refuse. A sampled maximum cannot serve as a bound. |
| .30.10 | .30.22 | **Run** · The reader treats `verb-cooling-network-uq-…` as a `cooling-network` ID | Match the complete verb and receipt suffix. Reopen both kinds in one ledger. |
| .30.11 | .30.22 | **Run** · Two UQ workers with `FRANKENSIM_LEDGER_DIR` competed for a child ledger | Record the parent once and keep internal solves isolated. Test serial, parallel, interrupted and refused runs. |
| .30.12 | .30.22 | **Run** · Two different executables produced the same purported build identity | Separate physics result identity from actual producer evidence. Reuse the existing executable reader. |
| .30.13 | .30.23 | **Source** · `HiddenFineSpikeEval` records the missed winner but `best_point` still comes from the old leader | Carry the better result through the verdict, or withdraw the selection. Keep unresolved audits explicit. |
| .30.14 | .30.23 | **Source** · `compare` ignores discrete choices and missing winners. Pruning savings omit audit work | Show actual and projected cost separately. Compare complete winners only on comparable studies. |
| .30.15 | .30.24 | **Run and source** · The Level C producer and its two readers disagree | Bind each scalar to the correct run and package. Test the real writer against both readers before .29.5. |

### Three ways to keep the fixes inexpensive

* **Thermal reuse (.30.4).** If the discrete problem really is
  `A(T − Tin·1) = P f` with fixed invertible A, fixed f and nonzero P, use
  `T′ = Tin′·1 + (P′/P)(T − Tin·1)`. Scale the old numerical error by
  `|P′/P|`, account for arithmetic error, check the new residual and rebuild
  the physical budget. A changed operator invalidates the shortcut.
* **Curved STEP (.30.9).** On a 100 mm square let x = 100u mm, y = 100v mm and
  z = 90u(1−u)(1−2u)v(1−v) mm. The center and edges lie at zero height. At (¼, ½)
  z is 2.109375 mm. On each parameter triangle, for surface N/W and affine
  interpolant L, bound the norm of N−WL by the largest Bernstein coefficient
  norm and divide by a proved positive lower bound for W. Enclose rounding,
  split within budget or refuse. This still requires valid trim correspondence.
* **Pruning (.30.13–14).** For a maximum with an upper limit, a fine sample
  whose lower bound already exceeds the limit proves failure. A coarse sample
  needs a defensible transfer bound first. Keep unproved exclusions provisional.
  Count finished, cancelled and audit work separately. If the audit overturns
  the choice, the evidence package must change with the recommendation.

### Order of work

1. **Protect the immediate decision.** Start with .30.1 and .30.4 together.
   Test 3.00 → 3.01 W, change the limit, reverse cache order and compare a cold
   solve. Require the same decision or a defensible wider interval. Restore
   opening and exporting both IDs (.30.10–12). Preserve refusals and exact hits.
2. **Try to break the handoff.** On the same build give a colleague the case,
   the cards and a bracket (.29.7, .8, .19, .15). Have them make an edit,
   explain the controlling input, resume inside budget, open an export on a
   clean host and explain one refusal. Record time and paid work. Keep the
   component, CAD, kitchen, audio and optimization corrections independently
   actionable. A failing optional claim stays out of the release.
3. **Earn each stronger claim separately.** Pair the measured cooling results
   with the executions (.30.15), then renew or lower the affected levels
   (.29.5). Commit a fresh physical prediction and comparison rule before
   receiving the reference (.29.10). Show bias, uncertainty and losses.
4. **Expand by demonstrated use.** Require a held-out performance, an operator
   decision, a recorded motion or an actual device for the corresponding claim.
   The owner-retired Sep.40–43, deferred machine flagships and conditional
   research programs remain outside this proposed release.

## 2026-12-21 reality check

**FrankenSim computes real physics and records it honestly. Too much of what
it then shows people was not computed.** Two shipped examples are stored as
`indeterminate` and displayed as `COMPLIANT`. A kitchen command announces a
passed blind validation whose measurements are formulas in the source. A
material search answers "complete" with magnesium when asked for PVC. About
one goal in six across all the plans works for a user today. Correct what
people are told first, then earn evidence from outside this repository, then
finish the products that are close.

Baseline: `main` at `96a6c0177a`, read and run on 2026-12-21 from the shared
checkout, which also held other agents' uncommitted work. Product runs used
`target/debug/frankensim` built that day at 14:03 local time. The work is
tracked in `frankensim-rc-1109-root-3gc12.29`. RC abbreviates
`frankensim-rc-1109-root-3gc12`, Sep `frankensim-rc-root-q61wp`, E
`frankensim-extreal-program-f85xj`, IRP
`frankensim-irp-v5-instrument-realism-pexfp`, huq
`frankensim-epic-foundations-huq`, MR `frankensim-material-reality-ui2if`, MX
`frankensim-7sga6` and xpck `frankensim-epic-addendum-xpck`. The December 17
section below is history. Its statement that every software gap is "100%
covered" did not hold.

### How the goals were counted

Every plan was read in full and split into testable goals, 1,153 of them
outside the main plan and the addendum, which have their own tables below.
WORKING means a user can get it today and it was seen working or has a passing
test on record.

| Plans | Goals | WORKING | PARTIAL | STUB | UNPROVEN | NOT_STARTED | REGRESSED | WRONG_APPROACH | No live bead |
|---|---|---|---|---|---|---|---|---|---|
| New domains (machines) | 107 | 15 | 56 | 3 | 6 | 23 | 0 | 4 | 1 |
| Material reality and expansion | 167 | 23 | 91 | 0 | 28 | 22 | 1 | 2 | 8 |
| Instruments and building blocks | 541 | 90 | 265 | 0 | 9 | 174 | 0 | 3 | 15 |
| Wright Flyer and Apple app | 147 | 32 | 45 | 2 | 20 | 14 | 32 | 2 | 91 |
| Kitchen and the 16 docs | 191 | 33 | 83 | 4 | 46 | 7 | 8 | 10 | 43 |
| **Total** | **1,153** | **193** | **540** | **9** | **109** | **240** | **41** | **21** | **158** |

The 158 unowned goals now all have a bead (RC.29.20 and up), and each bead
quotes the goals it covers. Five read-only agents built these tables. The
findings that the plan rests on were re-run or re-read by the reviewer and are
listed under "What was run". A claim marked † rests on the agent's report
alone.

### What was run

| Check | Result |
|---|---|
| `frankensim run examples/heatsink-fan/heatsink-fan.fs` | exit 0. Seven stages, 19 s of conduction, independent checker `pass`. Verdict `indeterminate`, 7 of 8 uncertainty terms measured, and it names the missing one (discretization). |
| `frankensim solve` on `heatsink-fan-ladder.fsim` | **`satisfied`, 8 of 8 terms measured.** A real decision, in 375 s with a debug build on a busy machine. `frankensim explain` refuses this run, because it accepts assembly runs only. |
| `frankensim run` on `srm1453_slab` and `steel316_heated_bar` | exit 0, checker `pass`. Engine outcome `indeterminate` for both. |
| `frankensim --explain-level 0 explain` on those two runs | **`[L0 COMPLIANT]`** for both. |
| `frankensim --explain-level 0 study examples/marquee/bracket-2d.fsim --budget 1` | It ran out of budget and printed **`[L0 NON-COMPLIANT]` `margin=-1.0000 SI`**. No solver produced that margin (`explain_card.rs:569-576`). |
| The same bracket study, all 32 steps (its maximum) | Completes in under a minute. Final compliance 23.4 at 45 % area; the same shape solved again in an independent code on finer grids gives 27.7 and 28.0, so it is about 20 % less stiff than reported. **A plain density method reaches 11.9 with the same area in 17 s, and no design can go below 10.6** (see W3.4). |
| `cooling-cht compact-board.json --emit-fsim`, then edit the `.fsim` | Conductivity 200 → 2 W/m·K and length 0.01 → 0.05 m. Exit 0, no warning, **every reported number unchanged** except wall time. Repaired the same day in `40811b8ea2`; with the new binary both edits change the answer (300.217 → 300.367 K for the first). |
| `discover` with the shipped PVC and polycarbonate requests, five packs offered | Finds the right pack in both, and **also marks magnesium `complete` for PVC (156 W/m·K) and Inconel X-750 `complete` for polycarbonate (11.6 W/m·K).** |
| `frustum-parity tuesday-surge-benchmark` | Prints `passed:true`, `beats_fldt_stub_v0:true` and a `blind-holdout` receipt marked `verified-inside`. The observations are formulas in `frustum_parity.rs:1560-1697`; the twin is the observation plus a fixed offset. |
| `kitchen-opt cook-yield` on the shipped chicken example | **Recommends 114 minutes at 160 °C** for 22 mm chicken breasts: 61.5 % yield and $73.23 a batch, against 79.1 % and $33.29 for the current program. |
| `kitchen-wave4 chef-band` | The optimum, 205 °C for 15 min, lies outside the band it prints (180-195 °C, 16-19 min). |
| `--explain-level 0 vv-harvest --blind-exam`, landed at 15:48 that day | **`[L0 COMPLIANT] margin=5.0000 SI`, authority Verified**, for five closed-form answers typed beside the predictions. The checker's `pass` is a constant in the output format. |
| `system barrier-check`, landed with it | A PTFE pan at 20 °C is `unsafe`. A gold string is `unsafe` at 0 and 500 MPa and `safe` at 1,500 MPa. |
| `involute_gear_pair.fsim` with a wrong module, a wrong pressure angle or shafts 10 mm too far apart | **exit 0, checker `pass`, no remark** in all three. The library function that would refuse them is not called. |
| First Flight engine, local build of 12-20, run in Node | The solver refuses and the flight stops at 4.67 s in calm air, and at 0.64 s and 0.74 s on two of three gust seeds. Full warp, held or applied mid-run in either direction, did not stop it in this review's runs. |
| `xtask check-enumeration`, `check-schemas`, `check-apps`, `check-layers`, `check-kitchen-claims`, `check-known-red` | 0 violations each. |
| `xtask check-maturity` | **4 violations.** The receipts behind `thermal.conduction-solve`, `coupled.declarative-assembly` and the only L4, `cli.cooling-cht`, are stale. |
| Other gates, run one at a time on the shared tree † | contracts 70, moonshots 16, unsafe 15, critical path 13, goldens 2, metrics 2, source manifest 2, scorecard 2, deps 1, docs 1, claims 1. |
| Prebuilt test programs | 12 programs outside the CLI: all passed, 282 tests (153 NURBS, 43 evidence, 23 surrogate). |
| Prebuilt CLI library tests (959) | 957 passed, 1 ignored, **1 failed**: the water balance in `kitchen_food` is off by 3.7e-5. Another agent has an uncommitted edit to that file. |
| Pocket watch, steam turbine, kitchen studio, kitchen lab, Flyer page tests | 16/16, 18/18, 20/20, 10/10, 352/352 †. |

Not run: the workspace test suite, any new build, the gallery lane, the
level-C lane, instrument renders, listening tests, a browser session of any
page (they make sound), a clean-machine install. The last whole-suite receipt
is still 2026-08-01 (7,621 passed, 95 failed). Nobody knows today's number.

### Main plan

Status words are WORKING, PARTIAL, STUB, UNPROVEN, NOT_STARTED, REGRESSED and
WRONG_APPROACH. NO_BEAD means no live bead owned the goal before this review.

| # | Goal | Status | Severity | Owner before this review | Evidence |
|---|---|---|---|---|---|
| 1 | CAD file to cooling report from one command | WORKING, Estimated | - | Sep.7 | Run above. |
| 2 | Ledger, replay, lineage, portable package, independent checker | WORKING | - | Sep.7 | RC.28.3 tests cover replay, lineage and tampering on live runs. Forking a study has no command. |
| 3 | The verdict shown is the verdict computed | **REGRESSED** | Critical | **NO_BEAD** | `explain_card.rs:179,228` copies the margin and never reads `outcome`. `decision_card.rs:222-264` returns Compliant for any margin ≥ 0. Any failed command is given a margin of −1. |
| 4 | A device description is data that a user can edit | PARTIAL | Critical | **NO_BEAD** | `.fsim` assemblies are real. An emitted cooling or kitchen `.fsim` solved its embedded JSON and ignored its own visible clauses, until `40811b8ea2` removed the embedded copy later that day. |
| 5 | Determinate engineering decisions | PARTIAL | Critical | Sep.7, Sep.11 | The ladder heatsink reaches `satisfied`. In the gallery 0 of 47 outcomes are determinate. The one Verified bound covers a region mean, while decisions use the maximum. |
| 6 | V&V scorecard from real runs | **STUB shown as done** | Critical | closed RC.28.4 | `vv_harvest.rs` feeds literals (`1.0` against `1.0`, four typed Nusselt values) as predictions. One "executed challenge" is `if 5.0 > 0.1`. |
| 7 | Blind (Level D) and field (Level E) validation | NOT_STARTED | Major | E.7.5 | The driver landed in `d1f2e95438` seals closed-form answers typed beside the predictions. That is code verification. |
| 8 | Maturity levels backed by fresh receipts | REGRESSED | Major | Sep.7 | 4 violations. The L4 receipt from 12-12 was given a 12-18 source hash by adding one line (`2ffa2755c7`). The run was not repeated. |
| 9 | Known test health on `main` | UNPROVEN | Critical | RC.1.2, RC.1.5, w6rji | 142-day-old suite receipt. |
| 10 | Better than any existing system | UNPROVEN | Critical | ext-competitive-ledger-9651 | Its results so far use invented rivals ("EM-Suite-B") with typed times. No comparison with a real solver was found. |
| 11 | Someone else can install and use it | NOT_STARTED | Critical | **NO_BEAD** | The only release is a draft from 09-12 with one web asset. A user must build 180 crates and pinned siblings on a nightly compiler. |
| 12 | Topology optimization on a raw SDF with a composed certificate | PARTIAL | Critical | Sep.15, Sep.19, mye.1 | The loop runs. The design is twice as flexible as one a plain method finds, its package holds zero claims, and grids above level 5 are refused. The 3-D certificate code is called only by tests. |
| 13 | Optimizers that race candidates and cancel losers | **STUB** | Critical | **NO_BEAD** | `--multifidelity-prune` runs after the study ends and races finished values plus jitter (`galois_symmetry.rs:384-393`). It cannot save a solve. |
| 14 | Adjoint and goal-oriented adaptivity in product solves | WORKING, Estimated | - | Sep.11 | Cooling and assembly paths. |
| 15 | One representation router, one error-budget planner | STUB, library only | Major | huq.10, huq.15 | The router converts a sphere. No product path calls the planner. |
| 16 | Three flagships | STUB | Major | huq.12, .13, .14 (untouched since 07-30), f5fk | Fixture scale and no CLI path. The seismic frame is closest: real fibre frame, real sequential fragility. |
| 17 | FrankenScript | PARTIAL | Major | gp3.11, lqau | Nine verbs run. `optimize-shape`, `simulate-pour` and one LBM operator are catalog entries only. |
| 18 | Performance targets | UNPROVEN | Major | 712t, 4be2, RC.15.4 | Last LBM values 0.0923 of 0.6 GLUP/s (x86) and 0.0726 of 1.0 (M5 Ultra). Other kernels last measured before November. No regular lane. |
| 19 | Compose, do not enumerate | PARTIAL | Major | RC.8.3, RC.12.5 | Ratchet is clean, largely by renaming. New page engines are standalone crates. |
| 20 | Instruments indistinguishable from recordings | UNPROVEN | Critical | IRP, RC.12.8 | 0 of 28 families close. Last grade 2026-12-02. All 7 listening receipts still pending. |
| 21 | Public instrument pages | WORKING as demos | Major | **NO_BEAD** for grading | Eleven instruments play live. None of those performances has a grade. |
| 22 | Public claims match the evidence | **REGRESSED** | Critical | **NO_BEAD** | frankensim.org says "No overfitting" and that held-out notes "were never used to choose a model's parameters". The repository's own policy says these holdouts "cannot establish independence"; its file records 10 of the 48 as previously tuned and 21 as chosen by grade. |
| 23 | Commercial kitchen twins | PARTIAL | Major | RC.28.5, RC.28.18 | 19 grades: 3 inside, 2 loose only, 12 outside, 2 worse than a null model. No row is a live default. |
| 24 | Watch, turbine, Flyer demos | WORKING, Flyer PARTIAL | Major | closed | Watch and turbine rerun today. The live Flyer launch does not leave the ground unaided. |
| 25 | Site, iOS and docs match `main` | REGRESSED | Major | RC.3.2, Sep.4, Sep.64 | The site's core WASM is built from `c45e5a3723` (November 26). README gives both zero and three L3 capabilities. |
| 26 | Two-ISA nightly evidence, constellation use | PARTIAL | Minor | huq.21, r55qa | Latest broad cross-ISA report is 07-17. NumPy and Torch siblings are optional and never enabled. |
| 27 | A tracker that points agents at value | WRONG_APPROACH | Critical | RC.28.8, RC.28.16, RC.3.4 | 1,277 live beads. `bv`'s top pick is template hygiene. |
| 28 | Learned accelerators and neural shapes | STUB, library only | Minor | 7tv.8 (deferred) | `surrogate` serves kitchen packs. No neural operator or neural shape reaches a command. |
| 29 | Path tracing, fluids views, differentiable rendering | PARTIAL | Minor | qfx, iqh9 | `cinematic` renders. Differentiable rendering is at fixture scale. |
| 30 | Proof-carrying global optimization (sums of squares) | STUB, library only | Minor | 7tv, 6nb.7 | `fs-sos` has no production call in the CLI. |

### Addendum: 19 proposals

Thirteen beads of this program are closed, including "Phase 1 flywheel closes"
and the "epistemic engine acceptance". Their evidence is real tests on small
model problems in one test crate, `fs-flagship-e2e`. The closing texts say so
in places, and the planned external audit is recorded as still pending. For a
user, the split is this:

| Proposal | In a user's hands? |
|---|---|
| 3 three-color evidence, 12 evidence packages, 1 end-to-end adjoints, 13 interface types, F colored objectives, 6 falsifier pairing | Yes, in `run`, `solve`, `cooling-cht` and `study`, at the Estimated level. |
| C value of information, B explanation objects | Partly. Reports list what limits a verdict. `explain` is broken by goal 3. |
| 9 certified speculation, A abstraction ladder, 5 spectral health, D Goodhart guard | Partly. The verifier serves the adjoint and conduction paths. No command proposes a cheap answer and certifies it. |
| 2 incremental recomputation | **No.** `fs-recompute` has one caller, the test crate. Changing one input repeats the whole study. |
| 10 version control for physics, E contracts and tombstones | **No.** `compare` works. There is no command to branch, compare designs by shape, or merge. |
| 8 declarative queries | **No.** fw1u (open) owns it. |
| 4 space-time, 11 reality as a chart, 7 plugin surface | **No.** 4 and 11 wait for triggers under xpck.5. 7 has a conformance crate without outside callers. |

### New domains (machines)

The best surprise of this review is here: 14 `frankensim system` scenes and
five assemblies ran, with energy, entropy and balance defects recorded, along
with `machine-bearing` and a 965-entry material seed. None of the ten planned
flagship machines exists for a user.

| Area | Works | Does not | Owner |
|---|---|---|---|
| Multibody, contact, linkages | Four-bar, contact scenes, bearing life | Linkage design from target positions; Geneva and Wankel have no command | NO_BEAD, now RC.29.29, .44; flagships deferred |
| Gears | A pair from a file; the library checks base pitch, undercut and interference | The file never calls that check, so gears that cannot mesh run. The certificate of nine spatial families is true by construction (`gears.rs:723`) | ext-e3-test-battery-ztso; now RC.29.21 (withdraw), .74 (compute) |
| Motors, circuits, control | Circuits, buck drive, sampled speed control | A synchronous drive runs only in a test. Wound-field, reluctance and axial-flux machines, predictive and robust control were closed with no code | now RC.29.44, .46, .47 |
| Gas, engines, combustion | Hydraulic and pneumatic networks; full methane chemistry in the burner path | A complete four-stroke engine exists in `fs-system` with no command. 1-D gas dynamics has none either. NOx is one step from the loaded chemistry; soot and aftertreatment closed with no code | now RC.29.45, .48, .77, .78 |
| Published benchmarks | - | All 15 reference problems are "Unpinned" (`seed.rs:715-988`). Tests named after TEAM problems solve something else | ext batteries; now RC.29.26 |

### Materials

915 source bundles exist and every one cites its source. About 623 are used by
nothing. The mission risk is search and joints returning a confident wrong
material.

| Goal | State | Owner |
|---|---|---|
| Undefined conditions never count as supported | WRONG_APPROACH. `discover` ignores request conditions a pack does not declare | NO_BEAD, now RC.29.23 |
| One vocabulary for cards and solvers | WRONG_APPROACH. `electrothermal` asks for `thermal_conductivity`; the bundles publish `thermal-conductivity`. 38 of 831 have both properties it needs and none is accepted | NO_BEAD, now RC.29.31 |
| Joints stay specific to their surfaces | A 6061-T6 joint card is accepted between any two metals. The shipped `two_body_conduction` example itself joins pure aluminium blocks with it | NO_BEAD, now RC.29.32 |
| Uncertainty preserved | 6,399 of 6,580 values state none, so most verdicts stay `indeterminate`. The card format is part of the cause: it refuses a "±" whose confidence level the source does not give | NO_BEAD, now RC.29.33 |
| Rights to redistribute | All 915 bundles say `permitted`; 471 also say the source has no licence. The owner allowed them to stay on 2026-12-21 | NO_BEAD, now RC.29.34 |
| A user's own card, and the whole catalog at once | Only a developer tool compiles cards. Eight gases have duplicate ids and `discover` takes 32 packs. Nothing finds a material by name | NO_BEAD, now RC.29.35, .73 |
| Reality tasks MR01 to MR76, expansion lists | 5 and 14 delivered in full, the rest partial or open | MR, MX |

### Instruments and building blocks

The physics modules are the strongest part (38 of 220 complete, 116 partly
built). No family closes. Almost every goal has an owner. What the numbers
hide:

- **The best bar grades are void.** None of 109 control recordings matched the
  notes they were compared with. Regraded, xylophone B4 falls from 14 of 14 to
  5 of 14. R.2 and R.17 own the regrade.
- **The "alive" gate does not measure life.** Recordings of a different
  instrument pass 303 of 444 cases and the real clarinet passes 0 of 4
  (IRP.361).
- **The public piano gets duller on a slow computer** by dropping string modes
  while playing (`public/live/piano/worker.js:107`), which the plan forbids by name
  (IRP.353). Now RC.29.59.
- **Built and out of reach:** pickup, amplifier circuit and loudspeaker (one
  test recording exists), bells, the fitted reed and voice images, the
  dispersive string and porous piano lining. All were closed on libraries. Now
  RC.29.57, .58 and .60. Choosing between models by processor load, an idea of
  the older music plan, is withdrawn: the later instrument plan rules it out.
- 163 open IRP beads have no commit yet.

### Wright Flyer and Apple app

The November rewrite replaced a scripted page with a computed flight, which was
right. It also disconnected most of what the plan promised: 31 Flyer goals
regressed because the code is in the tree and the page no longer loads it.
8oi8k proposes deleting those files, and the owner should decide with that in
mind.

| Goal group | State | Now |
|---|---|---|
| The aircraft flies as in 1903 | Live: 3,176 N of lift against 3,336 N of weight. The local engine with ground effect does better and stops in gusts and calm air | RC.29.49; RC.13.3.2 |
| It matches the four flights of 17 December | Never scored. The sourced launch was last recorded 160 N short of flying, before ground effect and gusts were added | RC.29.27 |
| Why it porpoises, replay, results card | In the tree, unreachable | RC.29.50 |
| Ghost pilot, lessons, cameras, period dials | In the tree, unreachable | RC.29.71, after the owner's choice in .72 |
| Seeing the air: vectors, streamlines, vorticity, wake | In the tree, unreachable; the wake was never built | RC.29.51, Sep.29 |
| Change the design and fly it | Not started | RC.29.52 |
| Elevator hinge, pilot models, turbulence; strikes, wake memory | Library only | RC.29.53, .80 |
| Validation batteries V-01 to V-21 | Exist, not run in this review. The retained acceptance table has six rows, none against a 1903 flight | RC.29.54 |
| The page tells the truth | Flag, sand and surf always blow at 10.7 m/s; the about panel lists absent features; README credits the live page with ground effect it lacks | RC.29.24 |
| Apple app | Kernels are real. 27 of 44 results are drawn as a meaningless line or bars; Stop does not stop the work | RC.29.56, .75, 1365x |

### Commercial kitchen and the docs

All 14 kitchen verbs ran. `run`, `whatif`, `checkup`, `coldwatch`, `uq`,
`delivery`, `rush`, `service` and `motion` respond to their inputs. The rest
of the picture:

| Finding | Now |
|---|---|
| 0 of 39 shipped appliance files open in `kitchen-run`. 29 of the 30 JSON files lack a direction in the room. The nine `.fsim` files need `frankensim run` with five packs that only a test script names. `--help` lists one kitchen verb of 14 † | RC.29.36, .63 |
| The cooking optimizer gives ruinous advice. Its browning score reaches 0.018 at 230 °C, where the example asks for 0.15, so only a two-hour roast qualifies | RC.29.37 |
| Layout atlas, capital audit, demand shaver, quick-service optimizer and pilots answer from built-in numbers; room size, energy price and most fields change nothing † | RC.29.38 |
| Crew simulation accepts presets only and ignores unknown names † | RC.29.39 |
| Boiling, lamps, sous vide, air fryers, toasters, dishwashers and microwaves have physics or tests and no command. Cutting, holding and moving food can be written in a kitchen file and are ignored | RC.29.40 to .42, .76 |
| 11 of 27 "beats three null models" checks cannot fail; 7 compare four typed numbers | RC.29.22 |
| Expired calibrations are accepted without a warning †. A request without an expiry gets one that has already passed (`assimilate_command.rs:58`) | RC.29.43 |
| The schema document disagrees with the code. The transient-design note quotes an independent value (0.718) and does not say that the program gives 0.766 † | RC.29.25 |

### Answers that were typed, not computed

These read as results and contain no calculation of the thing they claim. They
matter more than missing features, because a reader cannot tell them apart from
the real ones.

| Where | What a reader is told | What the code does |
|---|---|---|
| `explain_card.rs`, `decision_card.rs` | COMPLIANT / NON-COMPLIANT | Reads the sign of a margin, or invents −1 |
| `vv_harvest.rs` | 21 validation runs, coverage 1.0 | Compares constants with themselves in many rows |
| `blind_validation.rs:898`, `vv_harvest.rs:1753` | Blind cooling exam, 5 of 5, Verified | Closed-form answers typed beside the predictions |
| `sos_barrier.rs` through `barrier.rs` | Safe or unsafe, for a pan and a string | A formula around a set point, without a source |
| `frustum_parity.rs:1560-1697` | Blind kitchen validation passed | Observation and prediction come from one formula |
| `kitchen_wave4_portability.rs:142-223` | Refusal bands calibrated against 3-D runs; prior transfer gain | Typed tables; both sites typed |
| `kitchen_capex_demand.rs`, `kitchen_opt.rs` | Savings, layout ranking, optimum | Fixed scenarios, or a null model that is the same formula |
| `gears.rs:723-736, 1195, 1582` | Contact of nine spatial gear families, high-fidelity stiffness, ISO and AGMA conformance certified | Zero by construction, typed factors, constant `true` |
| `cosim.rs:332, 563` | `stability_certified: true` | Set whenever the residual is small |
| `accelerator_pilot.rs:236-303` | A run on an "Apple M4 Max" Metal device | A second run on the processor, with a typed transfer time |
| `frankenscript.rs:289, 297` | Converters certified | Constants |
| `webgpu_experiment.rs:120` | Measured GPU speedup | GPU time = CPU time / 2.8 |
| `cinematic_export.rs:185-188` | N frames rendered, tampering detected | Echoes the request, constant `true` |
| `scale_qualification_e6.rs`, `competitive_ledger_e7.rs` | Performance and rival results | Typed times, invented rivals |
| `solid_life_ladder_e3.rs:429`, `gas_chemistry_ladder_e5.rs:100` | Blind holdout validated | Synthetic observations made from the model's own card |

A scan found 30 fields named verified, certified or passed that production code
sets to `true` as a literal, in 20 files. Four were read and are fine: they
follow a real check. RC.29.21 reads the rest.

### Closed beads that do not hold

They stay closed. Each has a comment naming what was found and which bead now
carries the work. RC.28.4, .6, .12, .17, .19, .32, .34 (December 18 wave);
RC.12.6 and the music-v8 beads .5.4, .6.3, .7.1, .7.2, .8.3, .9, .12.2, .14 and
.15 (instrument libraries nothing plays); RC.28.20 (the WASM freshness check
searches Rust source, not the engine file); ext-machine-gears-kkc7, gahl and
paqh (certificates and holdouts above); hzfis.16 (cook yield) and the kitchen
root pgmp3 with .8.3 to .8.5 and .10.1 to .10.5; MR.2.5, .2.10 and MX.1.3,
.3.2, .3.5.

### Better than its own documents say

`frankensim system`, with 68 scene files of which 14 were run and worked;
`machine-bearing`; the four-bar mechanism with negative controls; the default
binary's network uncertainty, fan, resistance, joint, air-power and transient
designs; a harpsichord, piano and nine other instruments playing in real time
in a browser; 190 of 191 prebuilt material tests passing †; 148 scan-to-model
tests recorded as passing. None of these is advertised where a new user would
look.

### Why this happened

1. **Tasks were named after techniques.** The December 17 ambition rounds turned
   14 product gaps into beads about sheaves, barrier certificates, tropical
   preflight and Galois pruning. Agents delivered the technique, and the user's
   answer did not change. In this plan a method is named only after the answer
   it improves, and each was tried on a small case or says that it was not.
2. **Authors wrote their own exam.** Most closures cite a `verify_*.sh` written
   the same day by the same agent. Several check a printed constant, a toy
   problem built to succeed, or a value against itself.
3. **A library counted as delivery.** Beads closed when a crate passed its own
   tests. 36 of 165 crates are not reached by the CLI, and most Flyer and
   instrument regressions are finished code that nothing loads.
4. **Effort went where nothing measures it.** 633 of the last 1,484 non-merge
   commits (14 days) touch instrument files. None moved a grade.

Good work also landed in that wave: ledgering of the cooling and kitchen verbs,
the four-bar mechanism with its negative controls, the source-closure hash, the
failure shrinker, the robust-risk report and the reverse-mode gradient. Keep it.

### Bridge plan

**The finish line is one sitting with a stranger.** They download a binary,
describe a heatsink and a bracket, and get three things: an answer that says
yes, no or "cannot tell, because", with what to do about it; a guaranteed limit
on the number that decided it; and a table showing how an established solver
did on the same part. Today they would get part of the first, sometimes with
the wrong word on it. Waves 1 to 3 lead there. Waves 4 to 7 finish the products
that already have users' eyes on them and can run beside it.

Each item is stated as something a user can see. Two rules apply to all:

- **An item closes on a product command or page whose output changed**, with the
  before and after recorded. A test that calls a new function is supporting
  evidence.
- **Someone other than the author runs the closing check.** RC.29.7, .15, .18,
  .61, .69 and .70 do this for the items people see first, and replace per-item
  verify scripts. For the rest, another agent runs the bead's own command and pastes
  the before and after.

### Three changes underneath the repairs

Wave 1 below repairs a dozen places where the product says something it did not
compute. Repairing them one at a time leaves the way open for a thirteenth.
Every one of them was possible because a verdict, a measurement or a
certificate can be written as a plain value anywhere in the code. The first two
changes close that. The third ends the state in which every product has its own
door and its own words for the result.

1. **One verdict, made in one place.** Today `ComplianceVerdict` is computed by
   the engine with its eight-term budget. `ProjectedVerdict` and
   `ScalarVerdict` in `fs-report` then work it out again from a margin, and that
   is where COMPLIANT came from. Keep the first. The other two go, and a card
   can only be built from the engine's value (W1.1).
2. **A score takes a solver run and a measurement file, not two numbers.** A
   prediction carries the id of the run that produced it. An observation carries
   the file, source and custody it was read from. The scorecard, the kitchen
   grader, the blind driver and the Flyer score accept nothing else. The
   Tuesday-surge test, the typed scorecard rows and the self-made fuel holdout
   then fail to compile or are refused (W1.13).
3. **One command runs any file.** The command line has about 50 verbs. Which one
   opens a given file is knowledge a newcomer does not have, and it is why
   39 kitchen files, 68 system scenes and the cooling scenes each live behind
   their own door with their own report. `frankensim run <file>` reads what the
   file describes and calls the right solver. `explain`, `report`, `compare` and
   `package` work on every result (W2.6). The old verbs stay as aliases.

These are changes to product code that already exists. None of them adds a
checker beside it.

### What a useful answer looks like

Honest is not enough. FrankenSim already knows more than it tells. Two
heatsink files ship side by side. One ends in "cannot tell" and one in "yes",
and what separates them is a single word, `:fidelity "auto"` against
`"ladder"`, plus the time and memory to use it. The report of the first knows
that the mesh error is the only thing missing. This is what it says:

> discretization | 24.7755 | kelvin | MeshRefinement

A person needs one of three answers (the numbers here are examples):

| Answer | What must follow it | Today |
|---|---|---|
| **Yes** | How far each input can move before it becomes no: "holds until the power passes 9 W or the fan drops below 40 %". | Margin in kelvin only |
| **No** | The smallest change that makes it yes, checked by solving it: "a base 6 mm thick instead of 5 passes". | Nothing |
| **Cannot tell** | The one cheapest thing that would settle it, with the command and the time: "measure the mesh error, about 6 minutes: `--until-decided`". Or, if nothing on a computer can: "measure the contact resistance". | A category name |

The pieces exist. The planner that ranks next steps is called with an empty
list of candidates (`report_stage.rs:875`), so it can never name the cheapest.
Gradients of the answer with respect to the inputs are computed for studies and
cooling networks. W2.7 and W2.8 connect them.

The other half is asking the question. The reference heatsink is one line of
3,748 characters that includes a card hash, two dummy version hashes and ten
source notes. A stranger cannot write that. W2.9 lets them say it in a dozen
lines, with every default printed as an assumption.

### The shortest way to the finish line

Fifteen items stand between today and the sitting with a stranger. They are
exactly the ones that block RC.29.15 in the tracker. If only one agent worked on
this program, this would be its list, in this order:

W1.1 verdict, W1.7 kitchen validation, W1.10 material search, W2.1 install,
W2.1b early sitting, W2.10 material by name, W2.9 a dozen lines, W2.6 one
command, W2.7 settle it, W3.4 a bracket worth making, W3.1 its error bars, W3.0
guaranteed hottest point, W2.2 other solvers, W1.4 blind label, W2.3 withheld
data. Then a second release, because the first has none of the later items in
it, and the sitting. W2.8 and W3.7 come next: both are short, because their hard
parts exist.

W1.3 and W1.6 correct things people read today and should run beside this list.
Everything else makes a product that people already see better, or completes a
promise in one of the plans. It should not delay these fifteen.

**Wave 1. Stop telling users things that are not true.**

| Item | Change | Falsifier |
|---|---|---|
| W1.1 Verdict | One decision type, written by the engine and only displayed by everything else: satisfied, violated, indeterminate, not assessed, run incomplete. No renderer computes a verdict, scrapes a margin from JSON or supplies a default number. `explain` opens cooling and study runs too. Remove the "certificate" that solves q − q₀ = 0 (`certified_enclosure.rs:183`). | For all 47 gallery outcomes the card word equals the engine word. An interrupted study says "run incomplete" with no margin. |
| W1.2 Editable scene. **Landed 12-21** in `40811b8ea2` | First refuse a file whose visible clauses disagree with its embedded source. Then make the visible clauses the source and drop the embedded copy, so one scene has one description. | The edit above changes the answer or is refused. |
| W1.3 Scorecard | A row needs a prediction returned by a solver call in that run. An adversarial result needs a refusal returned by the product. Publish the smaller honest count. | Break the solver on purpose. Every row that still passes is removed. |
| W1.4 Blind label | Closed-form observations are Level A. Level D needs observations from outside the repository with custody recorded. Withdraw the `--blind-exam` and `barrier-check` commands, which landed on December 21: the PTFE rule calls a 20 °C pan unsafe. | A sealed case built from a literal is refused. |
| W1.5 Receipts | Re-run the three stale lanes at one commit or lower the levels. The gate rejects a receipt whose source hash does not match the commit its run names. | Today's L4 receipt is rejected. |
| W1.6 Public claims | Withdraw the "No overfitting" block. Say that the violin's brass sleeve was tuned and placed by listening to trial renders. Check the guitar and clarinet text. | The page's sentence can be read off the policy file. |
| W1.7 Kitchen validation | The Tuesday-surge "blind" result, the refusal bands and the prior-transfer gain stop claiming validation. Their published receipts are marked withdrawn. | No command prints `verified-inside` for observations computed in the source. |
| W1.8 Certificates | Every "certified" or "verified" flag a user can see follows a check that can say no, or the word goes. Gears that cannot mesh are refused, by a check the library already has. | The shipped gear pair with one wrong pressure angle is refused. A broken input turns every surviving flag off. |
| W1.9 Tests that cannot fail | Null-model races, performance tables, rival comparisons and "blind" life and fuel tests take their numbers from solves or are removed as evidence. | Replace the solver's answer with a wrong one and the test goes red. |
| W1.10 Material search | A condition the pack does not declare is a gap. | Magnesium is not offered for PVC. |
| W1.11 Flyer page | Weather cues follow the simulated wind, the about panel lists what exists, each number carries its evidence level, and README describes the deployed page. | In calm air the flag hangs. |
| W1.12 Docs | Schema policy, transient design, the heatsink's README and the gate description agree with the binary. | Each documented command and number is reproduced by running it. |
| W1.13 Scores | Every grade is computed from a run id and a measurement file. Typed numbers are not accepted as either. | The Tuesday-surge observations cannot be scored. A real thermometer file can. |

**Wave 2. Evidence from outside.**

| Item | Change | Falsifier |
|---|---|---|
| W2.1 Install | A CLI release for macOS and Linux, and a tried path for Windows, that runs the heatsink on a machine without Rust or this repository. | A clean machine produces the same verdict. |
| W2.1b Early sitting | Watch one newcomer install it and explain the answer, before the rest is finished. | They explain the verdict correctly without help. |
| W2.2 Other solvers | Heatsink conduction and the bracket against CalculiX, duct flow against OpenFOAM. Publish error against time, losses included. | The table names at least one case per solver and who wins. |
| W2.3 Withheld data | One agent reads a published heatsink experiment and passes on only geometry, materials and operating conditions. Another commits predictions with intervals. The results enter the repository afterwards. This gives blind evidence without new hardware, though the authors' setup is not ours. | The prediction commit precedes the results commit. Misses are published and never tuned away. |
| W2.4 Published benchmarks | Pin the exact problem statement and data for five of the 15 benchmark rows and run them: two mechanisms, conduction, acoustics, magnetostatics. | Each row shows a computed value beside the published one. |
| W2.6 One command | `frankensim run` opens every described thing we ship: heatsink, assembly, study, system scene, cooling scene, kitchen, machine. | A newcomer runs one file of each kind without being told a verb. |
| W2.7 Settle it | "Cannot tell" names the cheapest step that would decide, its command and its time. `--until-decided` takes that step, and the next, until the answer is yes or no or the time runs out. | From the undecided heatsink file, one command reaches the decision that today needs a different file. |
| W2.8 What would change it | A yes lists how far each input can move. A no lists the smallest single change that passes. Both are confirmed by a solve at the claimed point. | Solve just inside and just outside each stated limit: the verdict changes between them. |
| W2.9 A dozen lines | A heatsink, a slab, a bracket and a kitchen can each be described in about a dozen readable lines. Everything not said is a printed assumption. The user's own STL works too, with its heated and cooled faces named and shown. | A person who has never seen the format writes one from the example without help. |
| W2.10 Material by name | Any command finds a material by its name in a folder of packs, and a user can compile their own supplier's numbers. | A name that fits several cards is refused with the choices. |
| W2.5 Four flights | Fly the 1903 aircraft over a stated spread of wind and pilot inputs and score distance and time against the four recorded flights. | On synthetic flights from a known aircraft, the score prefers that aircraft to one with less power or a shifted centre of gravity. |

If FrankenSim is both slower and less accurate on a W2.2 case, publish that and
narrow the mission claim to what the table supports.

**Wave 3. The mission sentence: given an objective, synthesize the geometry.**

| Item | Change | Falsifier |
|---|---|---|
| W3.0 Guaranteed hottest point | A rigorous upper limit on maximum temperature for general shapes, valid across the declared ranges of power and film coefficient, and close enough to decide with. | The limit never falls below the true maximum on manufactured cases. On the heatsink heated through a chip, it exceeds the maximum by less than 10 % of the difference between maximum and mean. |
| W3.1 Bracket claim | The default 2-D bracket package carries its compliance claim with separate error terms. | The checker rejects it when any term is altered. |
| W3.2 Racing | Each candidate carries an error interval. It is cancelled mid-solve once its best case is worse than the leader's worst case. | Same winner as the exhaustive study, with counted solver work saved. If the saving is under 1.5 times, remove the flag. |
| W3.3 Frame | The seismic frame runs as `frankensim study`, with recorded ground motions. | Fragility from the CLI matches the crate test. |
| W3.4 A bracket worth making | The study reaches a design close to the best possible and says how close. | Final compliance, measured on a finer grid, within 20 % of the lower limit, from the shipped example. |
| W3.5 Linkages | Give target positions, get a linkage that passes through them. | A returned linkage is run as an assembly and hits the targets. |
| W3.6 Branch, compare, reuse | Fork a study, change one input, pay only for what changed, and see the two designs side by side. | The second answer is identical to a fresh run and costs less. |
| W3.7 Lightest truss | Supports, loads and a material in; the lightest truss on that grid out, with the proven floor on its weight. | The weight is within 1 % of its floor, and an altered proof is refused. |
| W3.8 Uneven material | Let conductivity or stiffness vary randomly across a part, and report the spread of the answer. | A constant field gives today's answer. A finer random pattern gives less spread. |

**Wave 4. Instruments.**

| Item | Change | Falsifier |
|---|---|---|
| W4.1 Grade what the public hears | Each public performance goes through the existing grader. New holdout notes are fixed before any tuning. | Every page links its grade, good or bad. |
| W4.2 One page on the kernel | The harpsichord page engine becomes an `fs-system` composition. | Same audio within a stated tolerance, in real time. |
| W4.3 Electric guitar | String, pickup, amplifier and loudspeaker play together from described parts. | Unplugging the magnet silences it. |
| W4.4 Bells | A bell from its measured profile, struck, on a page. | Partials predicted from the profile, compared with a recording. |
| W4.5 One sound everywhere | The level of detail is fixed before playing. A slow computer computes ahead or holds fewer notes, and never thins a note that is sounding. | With the processor slowed four times, the rendered file is byte-identical. |
| W4.6 Piano case and speed (last in line) | Porous lining in the case, and the remaining kernel fusions where they buy a playable instrument. | A listening difference and a measured time. |

**Wave 5. Materials you can rely on.** RC.29.31 vocabulary, .32 joints and
ranges, .33 uncertainty, .34 rights, .35 lookup by name and your own card, .73 the
whole catalog in the release.

**Wave 6. A kitchen that answers its operator.** RC.29.36 files that run, .37
cooking advice, .38 business answers from the operator's own data, .39 their
own layout and crew, .40 boiling, lamps and dish boosters, .76 sous vide, air
fryers and toasters, .41 microwaves, .42 recipes from prep to plate, .43 stale
calibrations, .79 run time. A browser form for the operator's own kitchen is
hzfis.17, which deserves more than its present P3.

**Wave 7. Machines, the Flyer and the Apple app.** RC.29.44 a motor drive and
gear pair from one command; .74 teeth with real flanks, under load; .45 an
engine cycle, for which a complete four-stroke engine with free crank speed
already sits in `fs-system` and has no command; .46 three motor families and
.47 predictive and robust control, both closed without code; .48 the NOx of a
gas burner, for which the full GRI-Mech 3.0 reaction set is already loaded
although only carbon monoxide is reported; .78 the same in the engine; .77
pressure waves in pipes. .49 an engine that survives weather, .50 replay and why it
porpoises, .71 the ghost pilot and the lessons if the owner wants them back
(.72), .51 seeing the air, .52 changing the design, .53 and .80 the missing
flight physics, .54 the validation batteries, .55 the browser platform. .56 the
Apple app's results drawn as what they are, .75 pictures for its ten campaigns.

### Mathematics that changes what a user gets

Each of these was chosen because a user sees the difference. The first three
were tried in this review, in floating point, on small cases.

**1. The hottest point, guaranteed (W3.0).** Energy-norm estimates cannot bound
the temperature at a point, which is why Sep.11 has a Verified mean and only an
Estimated maximum. An earlier version of this plan proposed the comparison
principle instead: find a function that lies above the temperature everywhere.
Tried on a section with three fins, that gave limits between 3.3 and 12 times
the true rise with quadratic pieces and 2.4 to 7.8 times with quartic ones. It
is safe and useless there.

The better way is an identity. At a point x₀ on a flat face, with a half-ball B
of radius R around it inside one material,

> T(x₀) = average of T over B + (2/k)·(∫ Φ q dV over B + ∫ Φ g dS over the face)

where q is the heat source, g the heat entering through the face, and
Φ(r) = (1/4π)·(1/r − 3/(2R) + r²/(2R³)) in three dimensions. Φ is never
negative. The value at a point is therefore an average plus a known number. An
average is what the energy method can bound, by the theorem of Prager and
Synge (1947), and the use of such identities for point values goes back to
Babuška and Miller (1984). `hotspot.rs` already computes a verified enclosure
of the average over a small patch around the hottest vertex, in 3-D, with
outward rounding. It lacks the second term.

On the same finned section, with 1,216 triangles and 0.2 s of work, this gave
44.355 ± 0.035 K for a true rise of 44.367 K. **The guaranteed limit was within
0.1 % of the answer**, where the comparison function was off by a factor of
several. Because Φ ≥ 0, and temperature rises with power and air temperature and
falls with cooling when all faces see the same air, one computation at the worst
corner covers the whole ranges. Still
to prove: all points at once, joints and thin layers, conductivity that changes
with temperature, and outward rounding of the new term. The comparison function
stays as the fallback for slabs, where it is exact.

**2. How good a design could be (W3.4).** Convex duality gives a floor under the
compliance of every possible bracket from a single displacement field. It was
10.62 at 64 cells, against 11.86 for a plain density method and 23.38 for the
study shipped then (28.0 when its final shape is solved on a finer grid). Since
2026-12-22 every finished single-load study prints and proves it, and the shipped
bracket ends at 12.39 on the grid twice as fine against 10.48 (RC.29.28). The
report extrapolates to 13.2, give or take 0.54, from three grids (RC.29.12); two
separate bounds, from a displacement and from a stress field in equilibrium, put
the exact value at 12.83 to 13.19.
No common topology tool prints this. If the gap to the floor
matters later, the bounds of Allaire and Kohn (1993) for optimal laminates are
tighter.

**3. The lightest truss, with proof (W3.7).** Laying out a truss for least
weight is a linear program (Dorn, Gomory and Greenberg, 1964). Its dual is a
floor on the weight. `fs-truss` solves it and produces an outward-rounded
certificate for up to 4,096 equations and a million candidate bars. Run
`frankensim study examples/marquee/truss-cantilever-2d.fsim truss.db` to
compare the ideal plastic design and the sized elastic tubes against the
lower bound for the chosen grid. The emitted frame can be checked separately.

**4. A Flyer that does not stop (RC.29.49).** The failing equation is the torque
on the airframe. The engine already steps exactly to the moment a skid touches or
the rail ends, so contact is not the first suspect. Comparing the assembled
derivative with a difference quotient at the failing state separates the two
likely causes in one step: a coupling left out of the derivative, or a kink such
as a stall limit or a friction reversal. For a kink, semismooth Newton methods
(Qi and Sun, 1993; Alart and Curnier, 1991) treat the switch as part of the
unknowns. `fs-mbd` already uses one for friction.

**5. Every linkage, not one of them (W3.5).** Five positions reduce to one
equation of degree four, and the interval Newton test in `fs-ivl` finds and
proves all its roots. Three or four positions leave a family of linkages, which
can be searched piece by piece with the same arithmetic. "There is no such
linkage" becomes an answer. If a later variant does not reduce to one unknown,
homotopy continuation finds all solutions (Wampler, Morgan and Sommese, 1992).

**6. Four flights, scored fairly (W2.5).** Four events cannot calibrate a model.
A strictly proper score can still say which of two models predicts them better
(Gneiting and Raftery, 2007). The energy score takes distance and time together,
rewards honest spread and cannot be gamed by a wide guess.

**7. Physics as a check on material data (RC.29.33).** Two kinds of limit cost
nothing. The Hashin-Shtrikman bounds (1963) enclose the conductivity and
stiffness of any isotropic mixture of two known materials. The
Wiedemann-Franz law ties the thermal and electrical conductivity of a metal
together, within a spread that measurements document. The first gives a card for
a composite a real interval where its source states none. The second flags typing
errors.

**8. A gate that real instruments pass (IRP.361).** The "alive" test fails every
real clarinet it was given. Conformal prediction (Vovk and others, 2005) sets
the threshold from recordings of real players in libraries the test has not
seen, so that a genuine recording passes at a chosen rate by construction.

Two ideas were dropped. Barrier certificates from sums of squares and the
tropical preflight of the December 17 plan are correct mathematics that no user
question needs today.

### Order

Start W1.1, W1.2, W1.4, W1.6, W1.7 and W1.10 at once. They are small and
independent, and each corrects something a person is reading now. W1.3, W1.8,
W1.9, W1.11 and W1.12 are independent too. W1.5 follows W1.1 and W1.2, because
its receipts should record the corrected binary. W2.1 needs W1.1, W1.4, W1.7
and W1.10, since a release must not ship a wrong word. W2.2 to W2.5 and Wave 3 can run in
parallel, with the frame last. Waves 4 to 7 depend on Wave 1 only where a bead
says so.

Rank by who is misled or helped, not by technical interest. A wrong word shown
to a user comes before a missing feature. A missing feature on the path to the
stranger comes before one beside it. An improvement to a page people already
visit comes before a capability nobody has asked for.

RC.1.2, the daily suite receipt, is already owned and matters more than any new
item above except W1.1. Without it nobody can say whether these repairs broke
something else.

| Plan item | Bead | Plan item | Bead | Plan item | Bead |
|---|---|---|---|---|---|
| W1.1 to W1.6 | RC.29.1 to .6 | W2.3 | RC.29.10 | W3.5 | RC.29.29 |
| W1.7 | RC.29.20 | W2.4 | RC.29.26 | W3.6 | RC.29.30 |
| W1.8 | RC.29.21, .74 | W2.5 | RC.29.27 | W4.1, W4.2 | RC.29.16, .17 |
| W1.9 | RC.29.22 | W3.0 | RC.29.11 | W4.3 to W4.6 | RC.29.57 to .60 |
| W1.10 | RC.29.23 | W3.1 | RC.29.12 | Wave 5, W2.10 | RC.29.31 to .35, .73 |
| W1.11, W1.12 | RC.29.24, .25 | W3.2 | RC.29.13 | Wave 6 | RC.29.36 to .43, .76, .79 |
| W1.13 | RC.29.62 | W2.6 | RC.29.63 | Wave 7, machines | RC.29.44 to .48, .77, .78 |
| W2.7, W2.8 | RC.29.64, .65 | W2.9 | RC.29.66 | W3.7, W3.8 | RC.29.67, .68 |
| W2.1, W2.1b | RC.29.8, .19 | W3.3 | RC.29.14 | Wave 7, Flyer and Apple | RC.29.49 to .56, .71, .72, .75, .80 |
| W2.2 | RC.29.9 | W3.4 | RC.29.28 | Independent checks | RC.29.7, .15, .18, .61, .69, .70 |

### Would finishing every open bead deliver the vision?

**Before this review, no.** 158 plan goals and six of the thirty main-plan goals
had no live owner, and several beads that looked finished were not. Now every
goal has an owner, except one that was withdrawn (a self-test of the release
gate, which no user would notice). Finishing all of them would deliver the software. It would
still not deliver goals 7 and 20, which need measurements and listeners that
software cannot supply, or goal 10, which another solver may win. In the last
seven days 517 beads closed and 440 opened, so counts give no finish date.

### Decisions only the owner can make

Answered on 2026-12-21:

- The first CLI release (W2.1, RC.29.8) may be published once the beads it waits
  for are closed. The second release, before the last sitting, needs its own yes.
- The 471 material bundles without a source licence may stay in the public
  repository, and the release may include the few its examples use (RC.29.34).
  This is permission, not a licence, and the notes must say so.

Still open:

1. Publish the corrected site text (W1.6).
2. Whether an L-level is lowered automatically when its receipt goes stale.
3. The questions already waiting in RC.28.8.
4. Who listens for the blind trials, and the people for the five sittings
   (RC.29.19, .15, .61, .69, .70).
5. Whether AGENTS.md should adopt the closing rule above for every bead.
6. The Flyer: restore the disconnected features (RC.29.71) or delete them
   (8oi8k). RC.29.72 asks the question. Do not do both.
7. How important a browser form for a restaurant's own kitchen is (hzfis.17, now
   P3).
8. Whether to buy a NAFEMS report for the benchmark table (RC.29.26).

## 2026-12-17 reality check

**Baseline:** `main` at `38399f399f` (`2026-12-17`), plus untouched peer working tree (`48` modified, `9` untracked files). `RC` abbreviates `frankensim-rc-1109-root-3gc12`, `Sep` abbreviates `frankensim-rc-root-q61wp`, `E` abbreviates `frankensim-extreal-program-f85xj`, and `KDT` abbreviates `frankensim-kdt-root-pgmp3`. The December 13, December 11, and September sections below are preserved verbatim as dated history.

> **Live Progress Update (`main` at `fbf43512f2`, +23 peer commits after `38399f399f`):** Peer agents have already begun closing `RC.28` gaps: `df8e25aa39` landed `.28.1` Item 4 (single-pass bounded-parallel `scripts/ci/checkout_constellation.sh --verify-only`, verified live at **`1.15 s`**, down from `>30 s` hang), `152454283f` / `87fb18bf66` / `4dc50c83be` / `cd924a41f0` / `d9f970efa7` / `38a8d6c45b` reconciled the `AGENTS.md` / `README.md` Wright Flyer, `cli.cooling-cht` L4, and validation-corpus doc contradictions (preserved in `.28.30` as `38399f399f` git-snapshot regression fixtures), `EmeraldSnow` is actively implementing `.28.3` (`crates/fs-cli/src/workflow_ledger.rs`, `821 LOC`) and has claimed `.28.5`, and a peer agent is actively implementing `.28.4` in the working tree (`xtask/src/vv_scorecard.rs` & `crates/fs-vvreg/src/scorecard.rs`). All remaining gaps (`rustfmt`, `source-manifest`, `suite-known-red`, `enumeration-ratchet`, `kitchen-claims` 19/19 `unimplemented`, `16/19` failing ASTM/FPT grades, `apps/kitchen-web` pure TS, `apps/instrument-lab` piano WASM, `34/35` gallery / `1/47` determinate, `0` L3 capabilities, and G1–G12) remain open.

**Executive Verdict:** FrankenSim is a genuine, zero-stub Rust continuum (`169` `crates/fs-*` crates = `164` workspace crates [`165` workspace members incl. `xtask`] + `5` standalone crates [`fs-flyer-wasm`, `fs-runtime-wasm`, `fs-vkplate`, `fs-wasm`, `fs-wind-live`]; `169/169` `CONTRACT.md` files; `0` `todo!()`/`unimplemented!()` in non-test source; `933+` passing live JS/Node/Python app tests including real `fs-system` WASM First/Second Law ledger closure on pocket-watch and steam-turbine, and `349/349` on rebuilt `fs-flyer-wasm`). **And yet the aggregate does NOT yet deliver on the core vision:** `0` L3 integrated workflows, `0` L5 supported products, `0` ledgered V&V scorecard runs (`0/8` executed adversarial challenges; `100% NO-DATA`), `1` narrow L4 capability (`cli.cooling-cht`, laminar flat fins only) running outside `fs-ledger` and `fs-package`, `1/47` determinate requirement outcomes across `35` `examples/assemblies/*.fsim` files (`46/47` indeterminate), `16/19` failing measured ASTM/FPT commercial-kitchen lab grades (`3 failed-null-baseline`, `13 outside`), `3/294` failing `apps/instrument-lab` tests on stale piano WASM, and a collapsed verification spine (`cargo fmt --check` broken, `frankensim-source-manifest.json` missing `24,239` tracked files, `suite-receipt.json` 138 days stale, `checkout_constellation.sh --verify-only` hanging >30s at baseline).

### Phase 1 — Vision Checklist (32 Testable Goals Across All Plan Docs)

Status key: `WORKING` | `PARTIAL` | `STUB` | `UNPROVEN` | `NOT_STARTED` | `REGRESSED` | `NO_BEAD` | `WRONG_APPROACH`. Doc shorthands: `PLAN.md` = `COMPREHENSIVE_PLAN_FOR_FRANKENSIM.md`, `ADDENDUM.md` = `COMPREHENSIVE_ADDENDUM_TO_FRANKENSIM_PLAN.md`, `KITCHEN_PLAN.md` = `COMPREHENSIVE_PLAN_FOR_COMMERCIAL_KITCHEN_DIGITAL_TWINS.md`, `INSTRUMENTS_PLAN.md` = `COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md`, `MUSIC_BLOCKS_PLAN.md` = `COMPREHENSIVE_PLAN_FOR_OPTIMAL_MUSIC_ORIENTED_BUILDING_BLOCKS.md`, `WRIGHT_FLYER_PLAN.md` = `COMPREHENSIVE_PLAN_FOR_REAL_TIME_WRIGHT_FLYER_SIM_WITH_FRANKENSIM.md`, `NEW_DOMAINS_PLAN.md` = `COMPREHENSIVE_PLAN_TO_EXTEND_FRANKENSIM_TO_NEW_DOMAINS.md`.

| # | Concrete, Testable Vision Goal | Source | Status | Severity | Bead Coverage | Verified Evidence at `38399f399f` |
|---|---|---|---|---|---|---|
| 1 | Pure-Rust, zero-FFI workspace compiling cleanly across all `fs-*` crates | `PLAN.md` §1, `AGENTS.md` | `PARTIAL` | Critical | `RC.1.2`, `RC.1.3`, `NO_BEAD` (fmt) | `cargo metadata --offline` resolves `165` workspace members; `0` non-test stubs; **blocked:** `cargo fmt --check` broken on pinned `nightly-2026-07-06`, local disk `98%` full (`sbh check --need 20G` exit 1), RCH 16% command success |
| 2 | Full 7-crate Franken constellation (`asupersync`, `frankensqlite`, `franken_numpy`, `frankentorch`, `frankenscipy`, `frankenpandas`, `franken_networkx`) pinned, clean, verified fast | `AGENTS.md`, `constellation.lock` | `REGRESSED` + `PARTIAL` | Critical | `r55qa`, `NO_BEAD` (hang/scope) | All 7 siblings exist as fast-forward descendants (`anc=YES`), but `checkout_constellation.sh --verify-only` hangs >30s (3x `working_tree_status.py` walks per sibling = 21 scans); `frankenpandas` has 0 crate deps, `franken_numpy` & `frankentorch` opt-in 1 crate each (`frankentorch` broken on pinned nightly) |
| 3 | Reproducible source/suite truth surfaces (`frankensim-source-manifest.json`, `suite-receipt.json`, `suite-known-red.json`, `xtask check-all`) | `AGENTS.md`, `xtask/src/` | `REGRESSED` | Critical | `RC.1.5`, `NO_BEAD` (manifest/known-red) | `frankensim-source-manifest.json` (Oct 1) covers `4,927 / 29,166` tracked files (`24,239` missing); `suite-receipt.json` is 138 days stale (Aug 1, 95 red); `suite-known-red.json` is `[]` despite open reds (`vxnd3`, `w6rji`, `RC.1.5`) |
| 4 | Compose, do not enumerate: multi-physics coupling via `fs-ports` Component v1 + interface laws, zero new `*_with_*` pairing matrices | `AGENTS.md` Rule 1, `enumeration-ratchet.json` | `WRONG_APPROACH` + `REGRESSED` | Critical | `RC.8.3`, `RC.10.5`, `NO_BEAD` (ratchet reversal) | `fs-ports` Component v1 & `dirac_egraph.rs` exist, yet `fs-couple/src` and `fs-material/src` breached Dec-6 enumeration ceilings (Dec-13 native `enumeration.rs` non-test scan: `1,210` vs `1,200` `with_fns` & `113` vs `110` traits in `fs-couple`, `425` vs `424` in `fs-material`; raw full-file `rg` incl. tests ~`1,314`/`~449` — authoritative baseline is `xtask check-enumeration`) |
| 5 | Behaviour computed from conservation & interface laws, never put in; apps & CLI hold no bespoke integrators | `AGENTS.md` Rule 2 | `WRONG_APPROACH` | Critical | `RC.13.*`, `NO_BEAD` (kitchen_appliance) | `apps/pocket-watch` (19/19) & `apps/steam-turbine` (18/18) use real `fs-system` WASM; **violated by** `crates/fs-cli/src/kitchen_appliance.rs` (bespoke hand-integrated appliance solvers in `fs-cli`) and `apps/kitchen-web` (203/203 pure TS, 0 Rust/WASM) |
| 6 | Decalogue P9: provenance-complete, content-addressed `fs-ledger` + format-9 `fs-package` across ALL solver CLI verbs | `PLAN.md` P9, `README.md` | `PARTIAL` + `NO_BEAD` | Critical | `f2jag` (closed), **`NO_BEAD`** | `frankensim run` (`assembly_run`) & `frankensim study` (`study_assembly`) use `fs-ledger`; `rg fs_ledger` across `cht_command.rs` (sole L4!), all 12 `kitchen-*` CLI verbs (`20` `kitchen*.rs` source modules), 6 cooling/HVAC verbs (`chiller-map`, `fan-map`, `moist-air`, `cooling-network`, `cooling-network-uq`, `cooling-component-design`), and 8 other physics verbs (`acnet`, `electrothermal`, `system`, `surrogate`, `assimilate`, `frustum-parity`, `discover`, `cinematic` — **27** physics CLI verbs total!) returns **0 matches** |
| 7 | Public V&V scorecard populated from real ledgered runs across all 37 registered datasets + 8 adversarial challenges | `ADDENDUM.md`, `vv-scorecard.md` | `STUB` (wiring) + `NO_BEAD` | Critical | `uqbkz` & `s2l9v` (prematurely closed!), **`NO_BEAD`** | `xtask/src/vv_scorecard.rs` L34–38 hardcodes `NO_RUN_RECORD_PRODUCER_EXISTS = &[]` and `NO_ASSESSMENT_PRODUCER_EXISTS = &[]`; `vv-scorecard.md` has `ledgered_run_records: 0`, `executed_adversarial_challenges: 0/8`, `100% NO-DATA`, `interval_coverage: NO-DATA` despite 4/8 challenges having retained datasets |
| 8 | Eight-term QoI uncertainty budgets & certified multi-domain enclosures yielding determinate compliance verdicts | `ADDENDUM.md`, `PLAN.md` P6, `budget.rs` | `PARTIAL` + `NO_BEAD` | Critical | `RC.18` (closed), **`NO_BEAD`** | `budget.rs` L746 admits `Estimated corner responses, not interval-certified solves`; joint cross-term accounting exists only for thermal conductance scaling; only `1/47` requirement outcomes across the `35` `examples/assemblies/*.fsim` files passes determinately (`srm1453_slab.fsim`; `46/47` indeterminate) |
| 9 | Capability maturity ladder progressing cleanly to L3 (integrated), L4 (experimental), and L5 (supported) with tamper-proof freshness | `docs/MATURITY_LEVELS.md`, `capability-maturity.json` | `PARTIAL` + `NO_BEAD` | Major | `Sep.7`, `Sep.11`, **`NO_BEAD`** (freshness gate) | `16` L1, `17` L2, **`0` L3**, `1` L4 (`cli.cooling-cht` laminar flat fins), **`0` L5**; `thermal.conduction-solve` stuck at L2; `ledger.design-ledger` (`fs-ledger`) stuck at L1 citing closed `f2jag`; `xtask check-maturity` lacks producer-diff freshness gating |
| 10 | Declarative `.fsim` assembly gallery passes end-to-end with current receipts | `docs/ASSEMBLY_REFERENCE.md`, `assemblies.sh` | `REGRESSED` | Major | `NO_BEAD` | 3 `.fsim` files (`elevator`, `pires_fonseca_laminar_fin_cht`, `pocket_watch_escapement`) + `assemblies.sh` drifted after `summary-receipt.json`; 46/47 indeterminate |
| 11 | Deterministic replay (`fs-math::det`/`eft`) & cancellation-correct compute (`asupersync` `Cx`) | `PLAN.md` P3–P4 | `PARTIAL` | Major | `4fs7g` (closed), `RC.24` (closed) | `4fs7g` study replay determinism closed; `fs-math::eft`/`dd`/`qd` and `Cx::checkpoint` exist, but not verified cross-ISA across `cooling-cht` / `kitchen-run` / parallel reductions |
| 12 | Adjoint sensitivity, shape/topology/Bayesian optimization (`fs-ad`, `fs-adjoint`, `fs-opt`) | `PLAN.md` L4, `study_assembly/adjoint.rs` | `PARTIAL` | Major | `RC.19`–`.27` (closed) | `fs-ad` has `dual`, `ift`, `revolve`, `saltation`; `RC.19`–`.27` assembly-adjoint fixes closed; not yet wired into `cooling-cht` studies or kitchen/instrument inverse physics identification |
| 13 | Certified geometry & CAD import (STL/OBJ/PLY/STEP AP242, watertightness, Betti topology certificates) | `PLAN.md` L2, `capability-maturity.json` | `PARTIAL` | Major | `E.6.11` | `geometry.topology-certificates` & `chart-conversion` at L2; `geometry.import-formats` stuck at L1 (triangular `FACETED_BREP` subset only; no AP242 assembly transforms, NURBS, PMI/GD&T) |
| 14 | Flagship CHT cooling (`cooling-cht`) validated across laminar, natural-convection, radiation, and transient regimes | `PLAN.md` §15, `cht_command.rs` | `PARTIAL` | Major | `RC.14.*`, **`NO_BEAD`** (ledger) | Sole L4 receipt covers laminar flat-strip fins (`pires-fonseca-2024`, +6.49% to +9.81%); bypasses `fs-ledger`/`fs-package`; 4 other Level-C datasets (`atkins-1964`, `markal-kul-2026`, `nunes-2023`, `olson-hazell-1977`) not yet promoted to L4 scorecard records |
| 15 | Commercial Kitchen Digital Twins: all 19 appliance families modeled via `fs-system` assemblies and honest `kitchen-claims.json` | `KITCHEN_PLAN.md` KM0–KM7, `kitchen-claims.json` | `WRONG_APPROACH` + `REGRESSED` + `NO_BEAD` | Critical | `KDT` (`57/57` closed!), `jm0o9.*`, **`NO_BEAD`** | **Truth inversion:** `57/57` `KDT` (`pgmp3`) beads closed (`98/103` kitchen-labeled closed), yet `kitchen-claims.json` lists 19/19 `unimplemented / ungated / evidence: []` while 4 `wave*_claims_patch.json` sit unapplied; `kitchen_appliance.rs` fails **16/19** real ASTM/FPT grades (`3 failed-null-baseline`, `13 outside`) |
| 16 | Commercial Kitchen FLDT integration via out-of-process BLAKE3-pinned CLI contract (`frankensim --json kitchen-run`) | `KITCHEN_PLAN.md` §FLDT | `WORKING` (contract) / `PARTIAL` (provenance) | Major | `NO_BEAD` (ledger) | Sibling `fldt-kitchen-assembly` invokes BLAKE3-pinned `frankensim --json kitchen-run` (`frankensim.kitchen_run.v1`), but `kitchen-run` writes zero `fs-ledger` entries and relies on failing `kitchen_appliance.rs` physics |
| 17 | Commercial Kitchen browser experiences (`kitchen-web`, `kitchen-studio`, `kitchen-lab`) backed by real Rust/WASM physics | `KITCHEN_PLAN.md`, `AGENTS.md` Rule 2 | `WRONG_APPROACH` (`kitchen-web`) | Major | `NO_BEAD` | `kitchen-studio` (20/20), `kitchen-lab` (10/10), `kitchen-web` (203/203) pass, but `apps/kitchen-web` (#1 most-modified path in 30d: 1,028 touches) executes 0 Rust/WASM physics at runtime |
| 18 | Indistinguishable Instruments: 28 instrument families passing physics, material-pack, and perceptual audio tests | `INSTRUMENTS_PLAN.md` v5.1 | `REGRESSED` + `PARTIAL` | Critical | `pexfp.*`, **`NO_BEAD`** (piano WASM) | 28 families indexed; default Python lane 24/24 pass; **broken:** `apps/instrument-lab` Node suite fails `3/294` (`piano-materials-wasm.test.mjs`) on stale piano WASM; `instrgrade` unittest discover hangs >2 min; human blind Q4/Q5 listening trials unexecuted |
| 19 | Music-oriented building blocks (`fs-instruments`, `fs-aeroac`, `fs-bem`, `fs-duct`, `fs-modal`, `fs-psycho`, material packs) reusable across instruments | `MUSIC_BLOCKS_PLAN.md` | `WORKING` (core) / `PARTIAL` (packs) | Major | `pexfp.*` | `fs-aeroac` consolidated; material packs (`fsmatpk`) enforce strict SI dimensions (which caught the stale piano WASM `bending_loss_tangent` schema mismatch) |
| 20 | Real-time Wright Flyer 1903 sim (ground effect, seeded gusts, wing warp, 4 control modes, 10 viz modes, live deploy) | `WRIGHT_FLYER_PLAN.md` | `WORKING` (local) / `REGRESSED` (docs+web) | Major | `NO_BEAD` (docs/deploy) | Local `apps/wright-flyer` passes **349/349** on rebuilt Dec-17 `fs-flyer-wasm`; **drifted:** `README.md` still denies ground-effect/gusts, and `frankensim.org/fs-wasm/BUILD.json` is stuck at Nov 26 (`c45e5a3723`) |
| 21 | Pocket Watch & Steam Turbine interactive `fs-system` WASM demos obeying First & Second Law ledgers | `AGENTS.md` Rule 2, `README.md` | `WORKING` | - | Closed | `apps/pocket-watch` **19/19 PASS**; `apps/steam-turbine` **18/18 PASS** — genuine `fs-system` WASM conservation closure |
| 22 | New Domains — Kinematics & Machinery Diagnostics (`fs-kinematics`, `fs-machine`) integrated into `fs-system` & `fs-cli` | `NEW_DOMAINS_PLAN.md` | `UNPROVEN` (wiring) + `NO_BEAD` | Major | **`NO_BEAD`** | `fs-kinematics` (dual numbers, `Se2Pose` -> `Se3`) and `fs-machine` (`FailureModeCard`, `OrderExcitationSpectrum`, `MachineReceipt`) exist on `main`, with **0** `fs-system` Component wrappers or `fs-cli` verbs |
| 23 | New Domains — Neural / Operator Surrogates (FNO, DeepONet, neural reps via `frankentorch`) | `NEW_DOMAINS_PLAN.md`, `PLAN.md` | `STUB` / `PARTIAL` | Major | `r55qa` | `fs-rep-neural` is an 839-LOC pure-Rust MLP with finite-diff gradients; `fs-surrogate` has 0 FNO/DeepONet architectures; `frankentorch` is broken on pinned nightly |
| 24 | New Domains — Observatory & Multi-Physics Visualization (`apps/observatory`, `fs-wind-live`) | `NEW_DOMAINS_PLAN.md` | `WORKING` (partial skip) | Minor | Open | `apps/observatory` passes `220/249` (`0` fail, `29` skipped); `fs-wind-live` landed on `main` |
| 25 | Accurate, non-contradictory public & agent documentation (`README.md`, `AGENTS.md`, `capability-maturity.json`, `docs/`) | `AGENTS.md`, `README.md` | `REGRESSED` + `NO_BEAD` | Major | **`NO_BEAD`** | `AGENTS.md` (L559, L1079–1088), `README.md` (L13/L46/L66/L70/L91/L1760), and `capability-maturity.json` contradict `HEAD` and each other on crate count (`201` vs `169`), file count (`6803` vs `6864` vs `7859`), Wright Flyer physics, and `cooling-cht` L4 |
| 26 | Shipped public web deployment (`frankensim.org`) & reproducible WASM build provenance (`BUILD.json`) | `README.md`, `INSTRUMENTS_PLAN.md` | `REGRESSED` | Major | `RC.3.2`, `Sep.32/.33` | `frankensim.org/fs-wasm/BUILD.json` deployed `2026-11-26` (`c45e5a3723`, out-of-band `Cargo.lock`); `instrument-tests/data/index.json` has `built_at: null`, `git_head: null`, `commit: null` |
| 27 | Apple / iOS native app & XCFramework (`ios/`) synced with current Rust kernel | `README.md`, `ios/` | `REGRESSED` | Minor | `Sep.64` | `ios/` untouched since Sep 2 / Sep 18 (~3.5 months stale vs Dec 17 `fs-system`) |
| 28 | DSR (`dsr`) sole release/CI gate (zero GitHub Actions usage) | `AGENTS.md` Rule 3 | `PARTIAL` | Major | `i4hh6` | Policy honored; DSR gate currently blocked by F1 (`rustfmt`, source-manifest, RCH saturation, local disk 98%) |
| 29 | Healthy bead graph steering autonomous swarms to highest-EV product delivery (RULE 0.1) | `AGENTS.md` Rule 0.1 | `WRONG_APPROACH` + `NO_BEAD` | Critical | **`NO_BEAD`** | `bv --robot-triage` top 3 picks are `huq.24` (`fs-evidence-runner`, which executes nothing) and 105-day-old `961yr` hygiene beads; `244` zombie `in_progress` claims; `1,125` stale issues (>14d) |
| 30 | Clean workspace layout post Waves 3–10 consolidation (no ghost crate dirs or stray untracked artifacts) | `AGENTS.md` Rule 1 | `PARTIAL` + `NO_BEAD` | Minor | **`NO_BEAD`** | `36` empty ghost `crates/fs-*` dirs, `4` untracked `.txt` files in `crates/fs-cmaes-viz-wasm/`, and `.DS_Store` in `crates/fs-thrust-e2e/` await written owner deletion approval (RULE 1) |
| 31 | Empirical Level-D (blind predictive) & Level-E (field monitoring) validation data | `ADDENDUM.md`, `vv-scorecard.md` | `NOT_STARTED` | Major (external) | `E.4.*` | `datasets_by_level: A=24 B=7 C=6 D=0 E=0`; requires physical hardware / external blind datasets |
| 32 | L5 Production Support Policy & SLA commitment | `docs/MATURITY_LEVELS.md`, `capability-maturity.json` | `NOT_STARTED` | Minor (owner policy) | Owner decision | Zero L5 capabilities because no written owner support policy exists yet |

**Vision Delivery Summary (Exact Primary-Status Tally Across All 32 Rows):** `5` primary-`WORKING` (`16%`: `1` purely `WORKING` [`#21`] + `4` caveated `WORKING` [`#16, #19, #20, #24`]), `10` `PARTIAL` (`31%`), `7` `REGRESSED` (`22%`), `5` `WRONG_APPROACH` (`16%`: `#4, #5, #15, #17, #29`), `2` `STUB` (`6%`: `#7, #23`), `1` `UNPROVEN` (`3%`: `#22`), `2` `NOT_STARTED` / external (`6%`: `#31, #32`) — sum = `32/32`. **`20` rows cite `NO_BEAD` gaps (`12` with zero or prematurely-closed open bead coverage + `8` with partial `NO_BEAD` gaps) prior to `RC.28`.**

---

### Phase 1 — Detailed Gap Analysis (14 Concrete Gaps)

1. **Gap #1 (Critical — `REGRESSED`, `NO_BEAD`):** *Verification Spine Collapse (`rustfmt`, `source-manifest`, `suite-known-red`, `checkout_constellation.sh`, RCH/disk).* `cargo fmt --check` fails on pinned `nightly-2026-07-06`; `frankensim-source-manifest.json` misses 24,239 tracked files; `suite-receipt.json` is 138d stale while `suite-known-red.json` is `[]`; `checkout_constellation.sh --verify-only` runs 1,458-line `working_tree_status.py` 3x per sibling (21 full repo walks -> hangs >30s); Mac Data volume is 98% full (`103.2 GiB` / `2.8%` free, failing `sbh check --need 20G`) and RCH succeeded on 16% of last 100 builds (`trj` stalled >7 min on `j-30155592936988325`). **Would open beads close it? No.**
2. **Gap #2 (Critical — `WRONG_APPROACH` / `REGRESSED`, `NO_BEAD`):** *Anti-Convergence Breach in `fs-couple` and `fs-material`.* Instead of composing through `fs-ports` Component v1 + interface laws, `fs-couple` and `fs-material` breached [enumeration-ratchet.json](file:///dp/frankensim/enumeration-ratchet.json) ceilings (Dec-13 native `enumeration.rs` non-test scan: `1,210` vs `1,200` `with_fns` and `113` vs `110` traits in `fs-couple`, `425` vs `424` `with_fns` in `fs-material`; `.28.2` runs `xtask check-enumeration` first as authoritative non-test baseline). **Would open beads close it? Partially (`RC.8.3` tracks menu, no bead reverts the post-Dec-6 breach).**
3. **Gap #3 (Critical — `PARTIAL`, `NO_BEAD`):** *Decalogue P9 Provenance Split-Brain.* `cooling-cht` (sole L4), all 12 `kitchen-*` CLI verbs (`20` `kitchen*.rs` source modules, incl. FLDT-consumed `kitchen-run`), 6 cooling/HVAC physics verbs (`chiller-map`, `fan-map`, `moist-air`, `cooling-network`, `cooling-network-uq`, `cooling-component-design`), and 8 other physics CLI verbs (`acnet`, `electrothermal`, `system`, `surrogate`, `assimilate`, `frustum-parity`, `discover`, `cinematic` — 27 physics CLI verbs total) never write to `fs-ledger` or emit verifiable format-9 `fs-package` bundles. **Would open beads close it? No.**
4. **Gap #4 (Critical — `STUB`, `NO_BEAD`):** *Empty Public V&V Scorecard & Zero Executed Adversarial Challenges.* `frankensim-uqbkz` and `frankensim-s2l9v` were marked CLOSED without connecting a real producer — `xtask/src/vv_scorecard.rs` L34–38 hardcodes `NO_RUN_RECORD_PRODUCER_EXISTS = &[]` and `NO_ASSESSMENT_PRODUCER_EXISTS = &[]`, leaving all 37 datasets, all 8 adversarial challenges (4 of which already have retained corpus datasets: `biot-extremes-lumped-breakdown`, `contact-dominated-two-layer-stack`, `radiation-dominated-low-flow-enclosure`, `recirculation-behind-strip-fins`), and `interval_coverage` at `NO-DATA`. **Would open beads close it? No.**
5. **Gap #5 (Critical — `WRONG_APPROACH`, `NO_BEAD`):** *Kitchen Truth-Surface Inversion (`kitchen-claims.json` vs `57/57` closed `pgmp3` / `98/103` kitchen-labeled beads) & 16/19 Failing Measured Lab Grades.* `kitchen-claims.json` shows 19/19 `unimplemented / ungated / evidence: []` while 4 `wave*_claims_patch.json` files sit unapplied; `crates/fs-cli/src/kitchen_appliance.rs` embeds bespoke integrators directly in `fs-cli` and its `GRADED` table records **3 `failed-null-baseline`** (induction hob F1521, walk-in freezer & walk-in refrigerator FPT-2013 — the latter regressed from `outside`!) and **13 `outside`** (gas hob, fryer heavy/idle, convection & combi ovens, 3 ASTM F1704 exhaust hoods off by 516–982 cfm, griddle heavy-load, 3 holding-cabinet metrics). **Would open beads close it? No.**
6. **Gap #6 (Critical — `PARTIAL`, `NO_BEAD`):** *Non-Certified Assembly Enclosures & 46/47 Indeterminate Gallery Verdicts.* `crates/fs-cli/src/assembly_run/budget.rs` L746 computes `Estimated` corner responses rather than certified enclosures, with joint interaction accounting specialized only to bilinear thermal conductance scaling; `46/47` requirement outcomes across the `35` `examples/assemblies/*.fsim` files remain `indeterminate` and `3` drifted past `summary-receipt.json`. **Would open beads close it? No.**
7. **Gap #7 (Major — `PARTIAL`, `NO_BEAD`):** *Maturity Stagnation (0 L3, 0 L5) & Missing Producer-Diff Freshness Gating.* `thermal.conduction-solve` sits at L2, `ledger.design-ledger` (`fs-ledger`) sits at L1 citing closed `f2jag`, 4 retained Level-C experimental datasets beyond `pires-fonseca-2024` are unpromoted, and `xtask check-maturity` does not hash the transitive producer-code closure behind retained receipts. **Would open beads close it? Partially (`Sep.7`/`Sep.11`, no freshness gate).**
8. **Gap #8 (Critical — `REGRESSED`, `NO_BEAD`):** *Broken Instrument Lab Piano WASM (3/294 Red) & Hanging `instrgrade` Test Discovery.* Stale checked-in `apps/instrument-lab/public/live/piano/engine_bg.wasm` throws `DimensionMismatch` on `bending_loss_tangent` and lacks `withStringMaterialsAndGasSources`; `instrgrade` Python unittest discovery hangs >2 min; live `instrument-tests` index lacks `git_head`/`commit`. **Would open beads close it? No.**
9. **Gap #9 (Major — `UNPROVEN`, `NO_BEAD`):** *Unwired New-Domain Crates (`fs-kinematics`, `fs-machine`) & Stale Neural/Surrogate Crates (`fs-rep-neural`, `fs-surrogate`).* `fs-kinematics` and `fs-machine` have 0 `fs-system` Component wrappers or `fs-cli` verbs; `fs-surrogate` lacks FNO/DeepONet and `frankentorch` fails on pinned nightly (`r55qa`). **Would open beads close it? Partially (`r55qa` only).**
10. **Gap #10 (Major — `WRONG_APPROACH`, `NO_BEAD`):** *Pure-TS Physics Reimplementation in `apps/kitchen-web`.* `apps/kitchen-web` was the #1 most-modified path in the repo over the last 30 days (`1,028` touches) yet executes 0 Rust/WASM physics at runtime, violating Operating Rule 2. **Would open beads close it? No.**
11. **Gap #11 (Major — `REGRESSED`, `NO_BEAD`):** *Contradictory Core Docs (`AGENTS.md`, `README.md`, `capability-maturity.json`).* Public and agent docs deny working capabilities (Wright Flyer ground-effect/gusts, `cooling-cht` L4) and report conflicting crate and test counts (`201` vs `169`; `6,803` vs `6,864` vs `7,859`). **Would open beads close it? No.**
12. **Gap #12 (Major — `REGRESSED`):** *Stale Shipped Web & iOS Artifacts (`frankensim.org` Nov 26 `c45e5a3723`; `ios/` Sep 2/18).* Deployed artifacts lag `main` by weeks to months and lack automated commit-stamped `BUILD.json` verification. **Would open beads close it? Partially (`RC.3.2`, `Sep.32/.33/.64`).**
13. **Gap #13 (Critical — `WRONG_APPROACH`, `NO_BEAD`):** *`bv` Triage Poisoning, Stale Claims, Constellation Scope Ambiguity & Ghost Directories.* `huq.24` (`fs-evidence-runner`, which executes nothing) and 105-day-old `961yr` hygiene beads hijack `bv --robot-triage` top 3; `244` zombie `in_progress` claims stall parallel agents; 3 of 7 constellation siblings lack ratified runtime roles; 36 empty ghost `crates/fs-*` dirs + 5 stray files await RULE 1 owner approval. **Would open beads close it? No.**
14. **Gap #14 (Major — External / Non-Software):** *Level-D/E Hardware Data, Blind Human Q4/Q5 Instrument Listening Trials, and L5 Support Policy.* Cannot be closed by software alone; requires physical data acquisition, blind listening protocol execution, and owner policy ratification.

---

### Phase 2 + Phase 4 (Ambition Rounds 1–5) — Frontier Alien-Artifact + Alien-Graveyard Supercharged Bridge Plan

*Escalation lineage:*
- **Phase 2 (Initial Plan):** Gap-by-gap patches across the 14 gaps.
- **Ambition Round 1:** Unified all 14 gaps into six systemic backbones eliminating entire defect classes by construction (`LedgeredSolveDriver`, full 7-family kitchen migration, attested WASM matrix, fast single-pass constellation verification, compositional port-graph ergonomics).
- **Ambition Round 2:** Eliminated remaining architectural seams — lossless `cooling-cht.v1` / `kitchen_run.v1` ↔ `.fsim` IR lowering, autonomous `FlippingUnknown`-driven adaptive uncertainty refinement, adversarial mutation self-testing & non-regression monotonicity gates on `vv-scorecard` and `kitchen-claims`, WASM unification of `apps/kitchen-web`, and profiled `extreme-software-optimization` with isomorphism proofs across `checkout_constellation.sh` and `xtask`.
- **Ambition Round 3 (Deep 60-Year Math):** Compiled seven mathematical artifacts (**M1–M7**) directly onto FrankenSim's real Layer-L1 crates (`fs-ivl`, `fs-ad`, `fs-math::eft`, `fs-ports::dirac_egraph`, `fs-system::phs_exact`, `fs-vvreg`, `fs-ledger`).
- **Ambition Round 4 (`/alien-graveyard` + Deep `/alien-artifact-coding` Fusion):** Harvested seven Tier-S/A buried CS breakthroughs & deep math modules (**G1–G7**, `EV = 8.0` to `62.5`) with explicit Composition Compatibility & Tension-Reconciliation Protocols (`25-COMPOSITION-COMPATIBILITY-MATRIX.md`), Expected-Loss Decision Cores (`§0.4`), and Recommendation Contracts.
- **Ambition Round 5 (Frontier Synthesis — Galois Soundness, Learning-Augmented Solvers, Hindsight Cancellation Testing, Tropical Pre-Flight RULE 1.1 & Galaxy-Brain UX):** Added five final frontier breakthroughs (**G8–G12**) plugging directly into ALREADY-BUILT crates (`fs-ladder`, `fs-plan::fidelity_campaign`, `fs-uq::product_control_variate`, `fs-bisect::{hdd,ldfi}`, `fs-sos`, `fs-phs`, `fs-psycho`, `fs-detaudit`, `fs-tropical`, `fs-system::safeguarded_newton`, `fs-exec::Cx`) — turning every solver, study, verification gate, and user report into a provably safe, self-explaining, zero-crash continuum with ZERO arbitrary LoC budgets!

#### Twelve Supercharged Alien-Artifact + Alien-Graveyard Compiled Uplifts (G1–G12 Across M1–M7)

| ID & Tier | EV | Graveyard / Math Lineage | Target Crates / Files | Supercharged Compiled Runtime Artifact | Proof Obligation, Tension Reconciliation & Fallback |
|---|---|---|---|---|---|
| **G1 / M5** *(Tier S)* | **62.5** | Graveyard `§5.1` Typestate + `§0.7` Proof-Carrying Artifacts + FrankenSuite Artifact Graph | `fs-cli/src/workflow_ledger.rs` (generalized from `.28.3`), `fs-ledger`, `fs-package`, `fs-checker`, `xtask/src/maturity.rs` | **Zero-Cost Rust Typestate `LedgeredSolveDriver`** (extending `.28.3`'s `workflow_ledger.rs` refusal-atomic pattern: `Unverified -> Admitted -> LedgerCommitted -> WitnessPackaged -> EmittedOutput`) making unledgered CLI emission a **compile error**, unified with the FrankenSuite **Artifact Graph** (`claim_id -> evidence_id -> policy_id -> trace_id`) across `kitchen-claims.json`, `capability-maturity.json`, and `vv-scorecard.json`, plus git-less-safe AST-closure BLAKE3 Merkle freshness in `xtask check-maturity`. | **Proof:** Unledgered output fails `rustc` typecheck; `fs-checker` verifies format-9 `fs-package` with zero solver execution; non-test producer edit deterministically flips Merkle root. **Fallback:** Read-only FLDT sandbox routes cleanly to `--ledger-dir` / `FRANKENSIM_LEDGER_DIR` / XDG fallback; explicit `--ephemeral-no-claim` stamps `EphemeralUnledgered`. |
| **G2 / M3** *(Tier S)* | **16.7** | `02-CONFORMAL-RISK-ADVANCED` + `19-MOTHERLODE` (Kiefer D-optimal, Ville, Shiryaev–Roberts) + `Beyond-Graveyard` (Alpha-Investing FDR) + ALREADY-BUILT `fs-eproc`, `fs-voi`, `fs-uq::submodular_oed` | `fs-eproc` (`L4`), `fs-voi` (`L4`), `fs-uq/src/submodular_oed.rs` (`L4`), `fs-cli` (`L6`), `fs-vvreg` (`UTIL`), `xtask/src/vv_scorecard.rs`, `vv-scorecard.{md,json}` | **Mondrian Per-Regime Conformal + CRC + E-Process/e-BH + Certified Submodular D-Optimal Design** wiring ALREADY-BUILT `fs-eproc::{BettingEProcess, GaussianMixtureCs, e_benjamini_hochberg}`, `fs-voi::{sensor_design, knowledge_gradient, kitchen_sensing}`, and `fs-uq::submodular_oed::{select_experiments_certified, select_experiments_budgeted}` (CELF + Matrix-Determinant-Lemma Cholesky) in L6 `fs-cli` (keeping `fs-vvreg` `UTIL` & `xtask` strictly layer-clean under `check-layers`!) to replace hardcoded `NO_RUN_RECORD_PRODUCER_EXISTS` / `NO_ASSESSMENT_PRODUCER_EXISTS`. | **Tension Reconciled (`Conformal` × `Changepoint = -`):** Whenever `fs-eproc` / Shiryaev–Roberts/BOCPD flags a regime shift, Mondrian conformal IMMEDIATELY enters `Recalibrating/Abstain` (`NO-DATA`) and opens a fresh immutable calibration window bound to new `fs-ledger` IDs — zero validity leakage! **Fallback:** Stratum $n_g < \lceil 1/\alpha \rceil$ reports `NO-DATA` (never extrapolates). |
| **G3 / M5** *(Tier S)* | **16.7** | `03-SHEAF-TOPOLOGY-OBSTRUCTIONS` + `05-CATEGORY-TOPOS-DESCENT` + Graveyard `§8.9` + ALREADY-BUILT `fs-recompute::semiring` & `fs-ledger::colors` | `xtask/src/sheaf_coherence.rs`, `fs-recompute/src/semiring.rs` (`L6`), `fs-ledger/src/{colors,travel}.rs` (`L6`), `fs-ports` (`L3`) | **Cellular Sheaf $H^1$ Obstruction Verifier + Provenance Semirings (`why` / `how` / tropical authority)**: models truth surfaces (`README`, `AGENTS`, `capability-maturity`, `kitchen-claims`, `GRADED`, `vv-scorecard`) AND multi-physics port interfaces as explicit covers with overlap restriction maps emitting concrete **$H^1$ cocycle obstruction witnesses**; extends ALREADY-BUILT `fs-recompute::semiring::SlackProvenance` + `fs-ledger::colors::ColorGraph` & `travel::explain()` with `why`-provenance polynomials and tropical weakest-link authority bounds. | **Proof:** Replays real `HEAD 38399f399f` contradictions (`kitchen-claims` vs `GRADED`, `README` Wright Flyer vs `349/349`, `uqbkz` vs `&[]`) with 100% deterministic $H^1$ detection; bounded overlap depth `k <= 3` and witness cap `<= 256` (`< 500 ms` runtime). **Fallback:** Unmapped overlap fails closed with `UnmappedOverlap` witness. |
| **G4 / M1** *(Tier A)* | **13.3** | Graveyard `§0.4` Expected-Loss + `§13.13` LDFI + `§6.15` HDD + ALREADY-BUILT `fs-ivl` & `fs-bisect::{hdd,ldfi}` | `fs-ivl/src/{affine,multi_taylor,newton}.rs` (`L1`), `fs-bisect/src/{hdd,ldfi}.rs` (`L6`), `fs-cli/src/assembly_run/budget.rs` (`L6`), `fs-ad/src/ift.rs` (`L1`) | **Wired `fs-ivl` Certified Enclosures + Expected-Loss `budget_refine()` + Wired `fs-bisect::ldfi` Minimal Cut-Sets + Wired `fs-bisect::hdd` `.fsim` Shrinker**: wires ALREADY-BUILT `fs-ivl::{AffineCtx, multi_taylor, newton}` into `budget.rs` across all 35 gallery `.fsim` files (`47+` outcomes); replaces heuristic refinement triggers with expected-loss action selection $a^* = \arg\min_a \sum_s L(a,s)P(s\mid e)$; wires ALREADY-BUILT `fs-bisect::ldfi::ldfi_search` over `fs-ledger` Provenance Semiring (`G3`) DAGs for multi-factor cut-sets and ALREADY-BUILT `fs-bisect::hdd::hdd_minimize` over `.fsim`/`cooling-cht` ASTs! | **Proof:** Brouwer/Krawczyk contraction $K(X;\Theta)\subseteq \operatorname{int}(X) \implies$ `Certified` `Enclosure`; 0 containment violations across 10,000 random draws; `hdd_minimize` output reproduces exact failure with strictly fewer clauses/parts. **Fallback:** Non-contracting Krawczyk or budget exhaustion demotes cleanly to `Estimate` with `ContractionRefusal` witness. |
| **G5 / M2 & M7** *(Tier A)* | **12.5** | Graveyard `§6.1` Salsa Incremental + `§15.1` S3-FIFO + `§6.6` E-Graphs + `§6.14` Translation Validation + ALREADY-BUILT `fs-phs`, `fs-vfit::loewner`, `fs-recompute`, `fs-detaudit`, `fs-math::eft` | `fs-phs` (`L2`), `fs-ports/src/dirac_egraph.rs` (`L3`), `fs-vfit/src/loewner.rs` (`L3`), `fs-system/src/{phs_exact,lib}.rs` (`L3`), `fs-recompute` (`L6`), `fs-detaudit` (`UTIL`), `fs-couple`, `fs-material`, `scripts/ci/checkout_constellation.sh`, `xtask/src/` | **Wired `fs-recompute` Incremental Cache + Proof-Carrying Dirac E-Graph Translation Validation + Metriplectic Builder (`fs-phs` + `SystemBuilder` + `fs-vfit::loewner`) + `fs-detaudit` Cross-ISA Determinism & Single-Pass Constellation Verifier**: upgrades [dirac_egraph.rs](file:///dp/frankensim/crates/fs-ports/src/dirac_egraph.rs) (`L3`) to emit pure-data `TranslationValidationWitness` verified offline by `fs-checker` (`L6`); composes `MetriplecticBuilder` over ALREADY-BUILT `fs-phs` (`L2`, `(J-R)\nabla H` port-Hamiltonian systems) + `fs-vfit::loewner` (`L3`) + `SystemBuilder` (`L3`) restoring `check-enumeration` green (zero LoC policing); wires `fs-recompute` into incremental sweeps + `fs-detaudit` (`UTIL`) + `fs-math::eft` for cross-ISA determinism; collapses `checkout_constellation.sh --verify-only` from `21` walks -> `7` single-pass (`<= 3 s`). | **Proof:** Discrete First Law $\le 10^{-12} H_{\text{scale}}$ (via `fs-math::eft`), Second Law $\Delta S_{\text{irr}} \ge 0$; every Dirac contraction verified by translation-validation certificate (`L3` emits pure data, `L6` checks — obeying `check-layers`!); golden `sha256sum` isomorphism for `checkout_constellation.sh` & incremental cache. **Fallback:** Failed translation validation or non-passive `fs-vfit` fit runs unrewritten full-order baseline. |
| **G6 / M1 & M6** *(Tier A)* | **10.0** | `01-ADVERSARIAL-DECISION-STACK` + `10-TAIL-RISK-DRO-EVT-CVAR` + Prajna–Jadbabaie–Pappas Putinar Positivstellensatz SOS Barriers (`<30 ns`) + ALREADY-BUILT `fs-sos`, `fs-uq::{tail_risk,opt_stochastic}`, `fs-dfo::dro`, `fs-robust`, `fs-psycho` | `fs-sos/src/barrier.rs` (`L4` offline), `fs-system/src/sos_barrier.rs` (`L3` zero-alloc runtime), `fs-uq/src/{tail_risk,opt_stochastic}.rs` (`L4`), `fs-dfo/src/dro.rs` (`L4`), `fs-robust` (`L4`), `fs-psycho` (`L3`), `fs-cli/src/study_assembly/` (`L6`), `xtask/src/wasm_matrix.rs`, `apps/`, `ios/` | **Putinar Positivstellensatz SOS Polynomial Barrier Certificates (`<30 ns` WASM Guards) + Posterior-Centered Wasserstein DRO / $\operatorname{CVaR}_{0.99}$ + Attested WASM Matrix & $O(B)$ `fs-psycho` Bark-W1 Acoustics**: offline synthesis + rigorous interval-Cholesky PD verification of BOTH the 3 remainder Gram matrices $(Q_{\text{init}}, Q_{\text{unsafe}}, Q_{\text{inv}})$ AND all Putinar SOS multiplier polynomials $(\sigma_0, \sigma_u, \sigma_s)$ for indefinite $h(x)=c^T m(x)$ built directly on ALREADY-BUILT `crates/fs-sos` (`L4`: `MPoly`, `IPoly`, `lie_derivative`, `SosProgram`, `verify::interval_cholesky_pd`, `verify::verify`), exporting immutable barrier cards to a zero-alloc `<30 ns` runtime evaluator in `L3` `fs-system`/`fs-wasm` (obeying `L3` never imports `L4`!); wires ALREADY-BUILT `fs-uq::{tail_risk,opt_stochastic}`, `fs-dfo::dro`, `fs-robust` into `frankensim study` (`study_assembly`); computes $O(B)$ 1D Bark-W1 directly atop ALREADY-BUILT `fs-psycho` (`L3` ISO 532-1 Bark loudness, parity-checked against `L4` `fs-uq::tail_risk::wasserstein_1d_exact` at `L6`, paired with loudness $N$ & $T_{60}(f)$!); repairs piano WASM (`294/294`) + `instrgrade` hang + 29 skipped `observatory` tests + unified `wasm-matrix` over all checked-in `apps/` & `crates/` WASM targets + `frankensim.org` & `ios/` sync. | **Tension Reconciled (`Bayesian` × `DRO = -`):** Posterior $\hat{P}$ centers Wasserstein ball $B_\varepsilon(\hat{P})$, with $\varepsilon$ annealed strictly by `fs-eproc` shift evidence. **Synergy (`DRO` × `SOS = ++`):** DRO bounds tail loss while SOS enforces forward state invariance. **Fallback:** Non-PSD remainder or multiplier Gram matrix fails closed at compile/load; barrier breach triggers deterministic safe-mode refusal; stale WASM ABI refuses load with rebuild command. |
| **G7 / M4** *(Tier A)* | **8.0** | `09-REGIME-DYNAMICS-ROUGHPATH` + `fs-ad::{revolve,ift,saltation}` + FIM Structural-Error Decomposition + `§12.13` BOCPD + ALREADY-BUILT `fs-cheb`, `fs-convection`, `fs-regime` | `fs-ad/src/{revolve,ift,saltation}.rs`, `fs-cheb` (`L1`), `fs-convection` (`L3`), `fs-regime` (`L3`), `fs-cli/src/study_assembly/adjoint.rs`, `fs-cli/src/kitchen_appliance.rs`, `fs-rep-neural`, `fs-surrogate`, `apps/kitchen-lab/engine-{kitchen,run}`, `apps/kitchen-web` | **Hybrid Adjoint Physics Attribution + Truncated Rough-Path Signatures (Depth 2–3) for Hybrid Event Traces + Analytic-AD & `fs-cheb` Spectral Surrogates**: wires ALREADY-BUILT `fs_ad::{checkpointed_adjoint_binomial, reverse_hybrid_sweep, ift_gradient}` ($S^T$ reverse VJP across `RegularIsolated` switches) + FIM orthogonal residual $\|(I-P_J)r\|$ to diagnose & lift ALL 16 failing ASTM/FPT kitchen grades (3 `failed-null-baseline` + 13 `outside`) onto M2 `fs-system` + `fs-convection` `.fsim` descriptions and migrate `apps/kitchen-web` onto Rust/WASM (reusing existing `apps/kitchen-lab/engine-{kitchen,run}` / `fs-runtime-wasm`); builds spectral operator surrogates atop ALREADY-BUILT `fs-cheb` (`L1`) + depth-2/3 **Rough-Path Signatures** + `fs-regime` (`L3`) hulls; replaces finite-diff in `fs-rep-neural` with exact reverse-mode AD. | **Proof:** Hybrid reverse gradients match `fs-ad::gradcheck` `<10^{-7}` across `RegularIsolated` switches; FIM orthogonal residual $\|(I-P_J)r\| > \sigma_{\text{exp}}$ mathematically blocks curve-fitting; Rough-Path signature detects out-of-order event attacks that pointwise bounds miss. **Fallback:** `Grazing`/`Simultaneous`/`ZenoAccumulation` events honor `DerivativeApplicability::GeneralizedNoClaim` and fall back to `fs-ivl` enclosures; out-of-hull signature triggers `OutOfRegimeRefusal`. |
| **G8** *(Tier A — Round 5)* | **15.0** | `Beyond-Graveyard` Galois Connection Soundness ($\gamma(\alpha(c)) \supseteq c$) + Equivariant Symmetry Quotienting + ALREADY-BUILT `fs-ladder`, `fs-plan::fidelity_campaign`, `fs-uq`, `fs-race`, `fs-symmetry` | `fs-ladder` (`L3`), `fs-plan/src/fidelity_campaign.rs` (`L6`), `fs-uq/src/product_control_variate.rs` (`L4`), `fs-race` (`L4`), `fs-symmetry` (`L1`), `fs-cli/src/study_assembly/engine.rs` (`L6`) | **Sound Multi-Fidelity Galois-Connection Pruning & Symmetry Quotienting**: formalizes `fs-ladder` (`Ladder::restrict` / `Ladder::prolongate`) + ALREADY-BUILT `fs-plan::fidelity_campaign::{fit_fidelity_campaign, assess_freshness}` (`L6`) with discrepancy intervals $\delta_{\text{rung}}$ feeding ALREADY-BUILT `fs-uq::product_control_variate` & `fs-race` (`L4`) so `frankensim study` (`study_assembly`) prunes 90%+ of infeasible designs on Rung 0 with **zero false pruning**, plus wiring ALREADY-BUILT `fs-symmetry::{CyclicGroup, DihedralGroup, symmetrize, symmetrized_solve, representation_residual_check}` (`L1`) for repeating fin/string/pan arrays. | **Proof:** Every Rung-0 certified pruning interval $\gamma(\hat{u}_0) \oplus [-\delta_{\text{rung}}, +\delta_{\text{rung}}]$ provably contains the Rung-2 exact solution (`0` false prunes on benchmark suite); `fs-symmetry` quotienting matches full unreduced transfer matrix within `PerturbationBound`. **Fallback:** Uncertified discrepancy disables pruning and evaluates higher rung directly. |
| **G9** *(Tier A — Round 5)* | **12.0** | Graveyard `§10.3` Learning-Augmented Algorithms (Best-of-Both Consistency + Robustness) | `fs-system/src/safeguarded_newton.rs` (`L3` trait), `fs-surrogate` (`L4` impl), `fs-cli/src/cht_command.rs` (`L6`) | **Learning-Augmented Surrogate Warm-Start & Preconditioner with Certified Classical Fallback**: defines a zero-dep `WarmStartPredictor` trait inside `fs-system::safeguarded_newton` (`L3`, strictly obeying `check-layers`!) implemented by `fs-surrogate` (`L4`) / `fs-cli` (`L6`), feeding spectral warm-starts into `SafeguardedNewtonWork` & `cooling-cht` SIMPLEC — converging in 1–2 exact iterations (10x–30x speedup) while retaining **FULL `Verified`/`Enclosure` authority** because final iterate satisfies exact physics residual $\|F(u^*)\| \le 10^{-12}$. | **Proof:** Consistency ($\ge 5\times$ iteration reduction in-distribution); Robustness ($O(1)$ zero-alloc check via `TrialDomainError` & Armijo merit `phi(u_pred) < phi(u_0)` discards bad predictions before stepping, guaranteeing bit-exact identical solution). **Fallback:** Out-of-hull signature (`G7`) or rejected merit falls back cleanly to unaccelerated classical solve. |
| **G10** *(Tier S — Round 5)* | **18.0** | Graveyard `§3.10` Hindsight Logging + `§6.20` Deterministic Simulation Testing + `12-CONCURRENCY-LOGIC-AUTOMATA` + ALREADY-BUILT `fs-detaudit` | `fs-exec`, `fs-detaudit` (`UTIL`), `fs-ledger`, `fs-ad/src/revolve.rs`, `fs-cli` | **Hindsight Deterministic Cancellation & Replay Fault-Injection Harness**: sweeps `asupersync` `Cx` cancellation checkpoints deterministically across every tile boundary (ledger commit, Krawczyk bisection, Revolve spill, WASM step) reusing ALREADY-BUILT `fs-detaudit::{StagedTrace, DivergenceLocator}` (`UTIL`) and recording minimal Hindsight seed tapes (`§3.10`), proving zero torn `fs-ledger` states, zero leaked obligations, and bit-exact resume from `SnapshotStore`. | **Proof:** Injecting cancellation at every checkpoint $k \in [0, N]$ leaves `fs-ledger` structurally valid (atomic commit or clean rollback) and produces bit-identical results upon replay/resume. **Fallback:** Any non-atomic side effect fails CI immediately with minimal Hindsight replay seed. |
| **G11** *(Tier S — Round 5)* | **20.0** | `11-COMPOSITIONAL-LATENCY-ALGEBRAS` (Min-Plus/Max-Plus Tropical Algebra) + `§5.13` AARA + ALREADY-BUILT `fs-tropical` (`L1`, incl. `wbmsu.13`) | `crates/fs-tropical/src/lib.rs` (`L1`), `fs-cli/src/{preflight_budget,assembly_run,study_assembly,cht_command,kitchen_run}.rs` (`L6`), `xtask/src/vv_scorecard.rs` | **Tropical Compositional Pre-Flight RULE 1.1 Resource Enforcer**: wires ALREADY-BUILT `crates/fs-tropical/src/lib.rs` (`TaskDag`, `CriticalPath`, `bottleneck`, `max_cycle_mean`, `critical_circuit`, `RecommendationAudit` — never importing `Tool` `xtask`!) into `fs-cli` (`L6`) and `xtask vv-harvest` to bound composed worst-case RAM & wall-time BEFORE allocating memory — refusing any run exceeding RULE 1.1 (`> 16 GiB RAM`, `> 8 cores`, `> 3600 s`) pre-flight with exact coarser-rung suggestion! | **Proof:** Composed tropical upper bound $\hat{M}_{\text{max}} \ge M_{\text{actual}}$ across all 35 gallery assemblies and CHT ladders; synthetic 65 GiB scene (like the Nov-12 vibraphone OOM!) is refused pre-flight in `<10 ms` before allocating `<1 MiB`. **Fallback:** Missing component cost curve defaults to conservative upper-bound budget refusal. |
| **G12** *(Tier A — Round 5)* | **16.0** | `alien-artifact-coding` Galaxy-Brain Levels 0–3 + `16-GALAXY-BRAIN-EXTENSIONS` + FrankenSuite `demo.yaml` Claim Linkage | `fs-report` (`L6`), `fs-regime` (`L3`), `fs-cli/src/assembly_run/report.rs`, `apps/*/demo.yaml`, `vv-scorecard.md` | **4-Level Progressive-Disclosure Galaxy-Brain Decision Cards & Linked `apps/<app>/demo.yaml`**: extends ALREADY-BUILT `fs-report/src/lib.rs` (`LabNotebook`, `decision_headline_markdown`, `project_decision_gate_markdown`, `regime_no_claims_markdown`, `EngineeringReport`) + `fs-regime` (`ProductOutputAudit`) to render every CLI/WASM/scorecard output across Levels 0–3 — **L0** (1-line verdict + safety margin + top action), **L1** (8-term budget + First/Second Law ledger + regime badge + tropical RULE 1.1 usage), **L2** (`claim_id -> evidence_id -> policy_id -> trace_id`, `why`-provenance semiring, LDFI minimal cut-sets, Krawczyk ratio, Mondrian coverage & e-value), **L3** (offline `fs-checker` one-liner + format-9 Merkle root + HDD reproducer + `apps/<app>/demo.yaml` link). | **Proof:** Every Level 0 summary deterministically projects from Level 2/3 cryptographic witnesses (impossible for summary text to contradict underlying evidence); zero jargon leakage at L0 while preserving full audit depth at L2/L3. **Fallback:** Missing optional L2 witness renders explicit `NO-DATA` slot rather than omitting or faking fields. |

*(Tier B post-`RC.28` / L5 queue preserved for future expansion: `§9.6` CA-Krylov & `§7.2` Morton Z-order voxel layouts for `fs-lbm`/`cooling-cht`, plus `§1.1` RaptorQ + `§11.10` PoR self-healing parity sidecars on archival L4/L5 `fs-package` bundles.)*

#### Composition Compatibility & Interference Guards (Mandatory Per `/alien-graveyard` & `25-COMPOSITION-COMPATIBILITY-MATRIX.md`)
- **Timescale Separation (4 Distinct Loops — Zero Cross-Loop Feedback):** (1) Pre-flight loop (`<10 ms` **G11** tropical RULE 1.1 admission gate); (2) Fast loop (`<30 ns` **G6** SOS barrier checks & **G9** $O(1)$ warm-start residual gate); (3) Medium loop (per-solve **G4** expected-loss `budget_refine` & **G8** Galois multi-fidelity pruning); (4) Slow loop (commit-level **G2** Mondrian conformal + Ville e-process + Alpha-Investing + **G3** cellular sheaf verifier in `vv-scorecard` / `xtask`).
- **Two Tension Reconciliations Enforced in Code:** (1) `Conformal` × `Changepoint` (`-`) gated by immutable calibration-window reset + immediate `Abstain/NO-DATA` on shift; (2) `Bayesian` × `DRO` (`-`) reconciled via posterior-centered Wasserstein ball with e-process-driven radius annealing.
- **Shadow → Canary → Ramp → Default Adoption Wedge (`§16.9`):** Every new verification gate (`G3` sheaf verifier, `G2` CRC/Alpha-Investing, `G6` SOS barrier, `G11` tropical guard) ships with shadow-mode telemetry and golden baseline comparator tests before flipping to hard-fail default.

#### Harmonized Six-Backbone Execution Plan (Integrating G1–G12 × M1–M7 Across All 14 Gaps)

1. **Backbone A — Verification, Constellation, Doc-Truth, Sheaf Coherence & Tropical Pre-Flight (Gaps #1, #11, #13; M7, G3, G5, G11):**
   - Restore `rustfmt` cleanly while respecting [rust-toolchain.toml](file:///dp/frankensim/rust-toolchain.toml)'s deliberate pin governance (matching macOS arm64 & Linux x86_64); apply **M7/G5** single-pass bounded-parallel `scripts/ci/checkout_constellation.sh --verify-only` (`<= 3 s`, preserving closed `frankensim-kum3l` submodule-ignore/symlink invariants) + `fs-recompute` incremental scanning + `fs-detaudit` (`UTIL`) & `fs-math::eft` cross-ISA determinism + regenerated `frankensim-source-manifest.json` + truthful `suite-known-red.json`.
   - Deploy **G3** Cellular Sheaf $H^1$ verifier (`xtask check-sheaf-coherence`, coordinating with `f85xj.16.9`) + `fs-recompute::semiring`/`fs-ledger::colors` provenance semirings, and **G11** `fs-tropical` pre-flight RULE 1.1 enforcer (`<= 10 ms` OOM refusal).
   - Execute owner-gated RULE 0.1 & fleet recovery (`sbh` disk reclamation >20 GiB free, RCH `trj` rebalancing, deferral of non-executing `huq.24` / `961yr` triage traps, release of `244` stale `>14d` `in_progress` claims, constellation ratification, and RULE 1 written approval for the 36 ghost dirs + 5 stray files).
2. **Backbone B — Typestate Provenance Middleware, Lossless `.fsim` Bridging, Hindsight Cancellation & Merkle Freshness (Gaps #3, #7; M5, G1, G10, G12):**
   - Implement **G1/M5** zero-cost Rust Typestate `LedgeredSolveDriver` generalizing `.28.3`'s `crates/fs-cli/src/workflow_ledger.rs` + FrankenSuite Artifact Graph wrapping ALL **27** unledgered physics CLI verbs (`cooling-cht`, all **12** `kitchen-*` verbs backed by `20` `kitchen*.rs` modules, 6 cooling/HVAC verbs `chiller-map`/`fan-map`/`moist-air`/`cooling-network`/`cooling-network-uq`/`cooling-component-design`, and 8 other physics verbs `acnet`/`electrothermal`/`system`/`surrogate`/`assimilate`/`frustum-parity`/`discover`/`cinematic`), enforced by `rustc` + `xtask check-cli-provenance`; add lossless JSON ↔ `.fsim` lowering (100% FLDT compatible) + **G12** 4-level Galaxy-Brain `DecisionCard`s (`fs-report` + `fs-regime`, wired into `frankensim run`/`study`/`explain`) & `apps/<app>/demo.yaml`.
   - Deploy **G10** Hindsight deterministic `Cx` cancellation fault-injection harness across `fs-detaudit` (`UTIL`), `fs-ledger` (`Ledger`, `chunk_dedup`), and `fs-ad::revolve::SnapshotStore`.
   - Implement **M5** git-less-safe AST-closure Merkle freshness gating in `xtask check-maturity` (keeping `xtask` lean under `check-layers`); promote `thermal.conduction-solve` (L2 -> L3), `ledger.design-ledger` (`fs-ledger`, L1 -> L3), `.fsim` assembly workflow (-> L3), and evaluate the 4 additional retained Level-C experimental datasets (`atkins-1964`, `markal-kul-2026`, `nunes-2023`, `olson-hazell-1977`).
3. **Backbone C — Authenticated Mondrian Conformal, CRC & E-Process V&V Scorecard + Adversarial Honesty (Gap #4; M3, G2):**
   - Remove `NO_RUN_RECORD_PRODUCER_EXISTS` and `NO_ASSESSMENT_PRODUCER_EXISTS` in `xtask/src/vv_scorecard.rs`; keep `fs-vvreg` strictly `layer=UTIL` while L6 `fs-cli` drives harvest & statistical calibration using ALREADY-BUILT `fs-eproc` (`BettingEProcess`, `GaussianMixtureCs`, `e_benjamini_hochberg`), `fs-voi` (`sensor_design`, `knowledge_gradient`), and `fs-uq::submodular_oed` (`select_experiments_certified`, `select_experiments_budgeted`).
   - Execute bounded-budget (`<= 16 GiB`, `<= 8 cores`, `<= 3600 s`) ledgered runs across all 37 corpus datasets + all 4 retained-data adversarial challenges + **adversarial mutation self-tests** proving `false_acceptance_count == 0`, tension-reconciled `Conformal × Changepoint` resets, and `xtask check-vv-scorecard` non-regression monotonicity.
4. **Backbone D — Metriplectic Compositional Kernel, Wired `fs-ivl` Certified Enclosures, Galois Pruning, SOS/DRO & Kinematics/Machine Wiring (Gaps #2, #6, #9; M1, M2, G4–G9):**
   - Build **M2/G5** `MetriplecticBuilder` over ALREADY-BUILT `fs-phs` (`L2`) + `SystemBuilder` (`L3`) + `fs-ports::dirac_egraph` (with `L3` pure-data `TranslationValidationWitness` verified at `L6`) + ALREADY-BUILT `fs-vfit::loewner` (`L3`); run `xtask check-enumeration` as authoritative non-test baseline and restore ratchet green without raising ceilings (zero LoC policing).
   - Wire ALREADY-BUILT `fs-ivl` (`AffineCtx`, `multi_taylor`, `newton`) + **G4** Expected-Loss `budget_refine()` into `crates/fs-cli/src/assembly_run/budget.rs` across all **35** `examples/assemblies/*.fsim` files (`47+` requirement outcomes); wire ALREADY-BUILT `fs-bisect::{ldfi,hdd}` (`L6`), `fs-plan::fidelity_campaign` (`L6`), `fs-ladder` (`L3`), `fs-uq::product_control_variate` (`L4`), `fs-race` (`L4`), and `fs-symmetry` (`L1`) for **G4/G8** LDFI/HDD/Galois pruning & symmetry quotienting; build **G6** offline Positivstellensatz SOS barriers directly on ALREADY-BUILT `fs-sos` (`L4`: `verify::interval_cholesky_pd`, `verify::verify`) emitting zero-alloc `<30 ns` runtime barrier cards to `L3` `fs-system`/`fs-wasm`, plus wire `fs-uq::{tail_risk,opt_stochastic}`, `fs-dfo::dro`, and `fs-robust` for DRO/CVaR.
   - Wrap `fs-kinematics` (`L3`, coordinating with `frankensim-6gkj3`) and `fs-machine` (`L3`, including `rotor_spinup_bearing.fsim` & `sommerfeld_journal_bearing.fsim`) into `fs-system` (`L3`, legal under `check-layers`!) + `.fsim` lowering; upgrade `fs-rep-neural` (exact AD) & `fs-surrogate` (built on ALREADY-BUILT `fs-cheb` `L1` + **G7** Rough-Path/`fs-regime` hulls + **G9** `WarmStartPredictor` trait in `L3` `safeguarded_newton.rs` implemented at `L4`/`L6`).
5. **Backbone E — First-Principles, Adjoint-Diagnosed, Conservation-Enforced Commercial Kitchen Digital Twins (Gaps #5, #10; M2, M4, G7):**
   - Reconcile `kitchen-claims.json` with all 4 unapplied `wave*_claims_patch.json` receipts + no-null-baseline-regression gate in `xtask check-kitchen-claims`.
   - Apply **M4/G7** hybrid adjoint diagnostics (`fs-ad::{revolve,ift,saltation}` + FIM structural-error decomposition) + ALREADY-BUILT `fs-voi::kitchen_sensing` (coordinating with `frankensim-ndz3w` for F1361 fryer!) to diagnose and migrate ALL 7 graded appliance families (all 3 `failed-null-baseline` + all 13 `outside` lab grades) onto conservation-enforced `fs-system` `.fsim` descriptions under `data/kitchens/descriptions/` (or `examples/assemblies/kitchen/`), obeying discrete First Law (`<= 1e-11`), mass balance, and Second Law ($\Delta S_{\text{irr}} \ge 0$) with ZERO hidden curve-fitting!
   - Compile the real `fs-system` kitchen assemblies via existing `apps/kitchen-lab/engine-{kitchen,run}` / `fs-runtime-wasm` and migrate `apps/kitchen-web` off its pure-TS reimplementation with bit-exact parity tests against `frankensim --json kitchen-run` and `fldt-kitchen-assembly`.
6. **Backbone F — Attested WASM Matrix, Instrument Lab Repair, $O(B)$ `fs-psycho` Bark-W1 Grading & Shipped Sync (Gaps #8, #12; M6, G6):**
   - Rebuild `apps/instrument-lab/public/live/piano/engine_bg.wasm` against current `fsmatpk` schema (`294/294 PASS`); fix the `instrgrade` Python unittest discovery hang (`>2 min`); add $O(B)$ **M6** `BarkWassersteinEvaluator` built atop ALREADY-BUILT `fs-psycho` (`L3` ISO 532-1 Bark critical-band loudness, parity-checked against `L4` `fs-uq::tail_risk::wasserstein_1d_exact` at `L6`!) + modal $T_{60}(f)$/inharmonicity invariant checks.
   - Implement `xtask wasm-matrix` + compile-time `build_attestation()` across all real browser WASM targets (`crates/fs-{wasm,runtime-wasm,flyer-wasm}`, `apps/instrument-lab/engine-{piano,drum,kit}`, `apps/pocket-watch/engine-watch`, `apps/steam-turbine/engine-turbine`, `apps/kitchen-lab/engine-{kitchen,run}` — eliminating `dist-cf` and `kitchen-studio` byte drift and un-skipping the 29 skipped `apps/observatory` tests); refresh `frankensim.org/fs-wasm/BUILD.json` (shipping Dec-17 Wright Flyer ground-effect/gusts), populate non-null `git_head`/`commit`/`built_at` in `instrument-tests/data/index.json`, and rebuild the `ios/` XCFramework against current `fs-system`.

#### Assumptions Ledger (Explicit Boundaries)
- **A1 (Physical & Human Externals):** Level-D blind experimental data, Level-E field telemetry, human blind listening trials (Q4/Q5), and L5 SLA commitments remain external to software completion and are NEVER fabricated.
- **A2 (Conformal Exchangeability):** Conformal coverage certificates in **M3** hold strictly within declared regime bounds under exchangeability; regime extrapolation forces explicit demotion or `NO-DATA`.
- **A3 (Smoothness / Grazing):** Krawczyk (**M1**) and Filippov saltation (**M4**) require local $C^2$ smoothness away from transverse switching manifolds; grazing/bifurcation surfaces trigger explicit safe fallback (`Estimate` + witness), never silent unsoundness.
- **A4 (Resource Envelope):** Every verification lane, V&V harvest, and WASM build obeys RULE 1.1 (`<= 16 GiB RAM`, `<= 8 cores`, `<= 3600 s` wall time, explicit `timeout`) and RULE 3 (DSR only, zero GitHub Actions).

#### Dependency Graph & Parallel Execution Tracks (`RC.28`, Ambition Rounds 1–5 + Plan-Space Refinement)

```text
Track 1 (Verification Spine):   .28.1 (M7/G5 fmt/manifest/constellation/Salsa) ──► .28.6 (M1/G4 fs-ivl + expected-loss budget_refine/35-file gallery) ──► .28.14 (verify)
                                  ├──► .28.9 (verify)                             ├──► .28.19 (M5 Merkle freshness + L3/L4, also ← .28.1, .28.3) ──► .28.24 (verify)
                                  └──► .28.30 (G3 Sheaf H1 + Semirings, ← .28.3)  ├──► .28.32 (G4 LDFI/HDD + G8 Galois pruning/symmetry, ← .28.30) ──► .28.38 (verify)
                                         └──► .28.36 (verify)                     └──► .28.33 (G6 SOS <30ns barriers + DRO/CVaR, ← .28.20) ──► .28.39 (verify)
Track 2 (Anti-Enumeration):     .28.2 (M2/G5 Metriplectic + Dirac TV/ratchet)   ──► .28.10 (verify)
Track 3 (Provenance & V&V):     .28.3 [in_progress: EmeraldSnow]                ──► .28.17 (M5/G1 Typestate CLI driver + Artifact Graph + .fsim) ──► .28.22 (verify)
                                  ├──► .28.11 (verify)                          ├──► .28.4  (← .28.3; M3/G2 Mondrian/CRC/Alpha-Inv/OED/4 adv) ──► .28.12 (verify)
                                  └──► .28.31 (G10 Hindsight cancel/replay)     └──► .28.34 (← .4/.17/.29/.30/.32/.33; G12 Cards + demo.yaml) ──► .28.40 (verify)
                                         └──► .28.37 (verify)
Track 4 (Kitchen Physics):      .28.5 (claims + 3 null-baseline)                ──► .28.18 (M4/G7 fs-ad adjoints + 13 outside + kitchen-web WASM, ← .28.2/.3) ──► .28.23 (verify)
                                  └──► .28.13 (verify)
Track 5 (WASM / New Domains):   .28.7 (piano WASM + docs + kin/mach)            ──► .28.20 (M6 wasm-matrix + instrgrade + Bark-W1 + frankensim.org/iOS) ──► .28.25 (verify)
                                  └──► .28.15 (verify)
Track 6 (Owner / Surrogates):   .28.8 (RULE 0.1/constellation/RULE 1)           ──► .28.27 (G7/G9 neural AD + Rough-Path + Learning-Augmented warm-start) ──► .28.28 (verify)
                                  └──► .28.16 (verify)
Track 7 (Tropical Pre-Flight):  .28.29 (G11 fs-tropical pre-flight RULE 1.1)    ──► .28.35 (verify)
Final Integration Gate:         (All 19 verify beads .28.9..16/.22..25/.28/.35..40) ──► .28.21 (Whole-System E2E Vision-Delivery & DSR Gate) ──► .28.26 (verify)
```

#### End-to-End Verification Plan (Proof of Vision Delivery)
After all `RC.28` beads close, verify every single criterion below with retained logs and zero synthetic data:
- [ ] `cargo fmt --check`, `scripts/ci/checkout_constellation.sh --verify-only` (`<= 3 s`), `xtask check-sheaf-coherence` (`<= 500 ms`, `0` $H^1$ obstructions), `xtask check-all` (including `check-docs`, `check-enumeration`, `check-maturity`, `check-cli-provenance`, `check-vv-scorecard`, `check-kitchen-claims`, `check-wasm-freshness`), and `dsr` exit `0`.
- [ ] **G1 / G11 / G10:** Typestate `LedgeredSolveDriver` enforces compile-time provenance across ALL physics CLI verbs with offline `fs-checker` pass (including read-only FLDT sandboxes); `fs-tropical` pre-flight refuses synthetic >16 GiB / >3600 s jobs in `<= 10 ms`; Hindsight cancellation sweeps prove `0` torn ledger states and bit-exact Revolve resume.
- [ ] **G2 / M3:** `vv-scorecard.md` shows `ledgered_run_records > 0`, `executed_adversarial_challenges == 4/8`, `false_acceptance_count == 0`, adversarial mutation self-tests catching injected broken solvers, per-stratum Mondrian Conformal + CRC + Alpha-Investing + Kiefer D-optimal recommendations, and tension-reconciled `Conformal` × `Changepoint` window resets.
- [ ] **G3 / M5:** `capability-maturity.json` holds `>= 3` L3 capabilities (`thermal.conduction-solve`, `ledger.design-ledger`, assembly workflow) + fresh L4 receipts (`cli.cooling-cht`, etc.) backed by git-less-safe producer AST Merkle roots, and `fs-ledger` computes algebraic `why`-provenance semiring polynomials.
- [ ] **G4 / G6 / G8 / M1:** `frankensim run` (`assembly_run`) wires `fs-ivl` + expected-loss `budget_refine()` across all 35 gallery `.fsim` files (`47+` outcomes); Galois multi-fidelity pruning in `frankensim study` (`study_assembly`) achieves `>= 3x` speedup with `0` false prunes; `fs-bisect::{ldfi,hdd}` pass; offline `fs-sos` Putinar SOS polynomial barriers (both remainders AND multipliers certified PSD) evaluate in `<= 30 ns` via `L3` `fs-system`; posterior-centered Wasserstein DRO + $\operatorname{CVaR}_{0.99}$ duality gaps verified.
- [ ] **G5 / M2 & G7 / M4:** `kitchen-claims.json` has `0` stale `unimplemented / evidence: []` rows, `0` `failed-null-baseline` rows, M2 First/Second Law closure (`<= 1e-11`) + Dirac translation-validation witnesses across all 7 migrated `fs-system` kitchen families, and `apps/kitchen-web` executing bit-identical Rust/WASM physics.
- [ ] **G6 / M6 & G9 / G12:** `apps/instrument-lab` passes `294/294` Node + non-hanging `instrgrade` + Bark-W1; `apps/wright-flyer` (`349/349`), `pocket-watch` (`19/19`), `steam-turbine` (`18/18`), `kitchen-studio` (`20/20`), `kitchen-lab` (`10/10`), `kitchen-web` (`203/203+`), and `observatory` (0 unexpected skips) pass with live `build_attestation()`; `fs-kinematics`/`fs-machine`/`fs-rep-neural`/Learning-Augmented `fs-surrogate` live; 4-level Galaxy-Brain `DecisionCard`s & `demo.yaml` manifests verified end-to-end.

### Would finishing all open beads close the vision gap?
**No (before `RC.28`).** Twenty Vision Checklist rows had `NO_BEAD` gaps (`12` with zero or prematurely-closed open bead coverage, including hardcoded empty `vv-scorecard` producers despite `frankensim-uqbkz`/`s2l9v` being closed, plus `8` with partial `NO_BEAD` gaps). With the supercharged, Ambition-Round-5 `RC.28` tree (`.28` + `.28.1`–`.28.40`, **`41` total beads**: 1 epic + 20 implementation tasks + 20 1-to-1 verification tasks, zero cycles, zero priority inversions, seven parallel starting tracks converging on `.28.21` -> `.28.26`), **every software-deliverable vision gap across all 32 Vision Checklist rows is 100% covered in self-contained alien-artifact beads**. Only external non-software deliverables (Gap #14: Level-D/E hardware datasets, blind human Q4/Q5 listening trials, and owner L5 SLA policy) remain outside software scope.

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
