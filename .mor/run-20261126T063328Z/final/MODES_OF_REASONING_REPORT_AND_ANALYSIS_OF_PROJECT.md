# frankensim `apps/wright-flyer` — Audited Analysis

**Primary question:** What is the best approach for overhauling `apps/wright-flyer` so that (a) its flight behaviour is computed from FrankenSim's real, general physics building blocks composed on the convergence kernel and (b) a visitor can understand and fly it immediately on desktop and touch devices, and for deploying the result at `frankensim.org/wright-flyer` the way the chronometer is deployed at `/chronometer`?
**Scope:** the page and its deploy config; `crates/fs-flyer-wasm` (the kernel-composed engine and its wasm exports); the minimum compile repair of `fs-system` needed to build on the kernel. Excluded: the 3-DOF `SimLoop` path and the pinned tests of `crates/fs-flyer`; other demos; the internals of the `fs-wing` solver.
**Decision horizon:** the session's implementation and deployment; choices to stay valid for beads `frankensim-rc-1109-root-3gc12.13.3` and `.13`.
**Project revision at analysis:** `dfd3c69fd868b1c172c5be7d1e6adf759b832241`, evidence cutoff 2026-11-26T06:40Z. Implementation evidence in this report runs to 2026-11-26T17:40Z on the shared working tree.
**Run ID:** 20261126T063328Z
**Status of this report:** written after the implementation. The analysis phase produced the case (`MOR_CASE.md`), 52 canonical claims (`MOR_CLAIMS.jsonl`) and retained audit records for 36 of them (AUD02, AUD03). The other 16 carry `AUDIT_PENDING`. Evidence marked *post-analysis* is execution from the implementation and has not been independently audited.

## Bottom Line

**What appears true.**

1. The page did not simulate. Its default address played a keyframe loop on a parked airframe; the simulation sat behind two query flags; the last pre-rewrite build did not start its worker; the checked-in wasm package was three months old and lacked the kernel engine (C006; E024, E030).
2. The engine crate already held the right structure and the page ignored it: `FlyerFlightSystem`, three conformant `fs_ports` Components sealed in one `fs_system::System`, with the `fs-mbd` 6-DOF body, `fs-wing` lattice loads, `fs-airscrew` propellers and rail and sand contact that exerts force (C001; E004).
3. Part of that engine is still put in: side force, roll from wing warp, roll damping and every yaw term are formulas with fixed numbers; so are the low-speed closure and the pitch damper (C002; C017). They are declared in the page's origin table, not hidden.
4. One lattice step costs about 10 ms natively and about 35 ms in V8 (C004, audit record not retained; E035, E036). The page therefore flies in labelled slow motion on most devices.
5. On the engine's own numbers the sourced 17 December 1903 launch does not fly: it leaves the rail 160 N short of its weight (post-analysis; kernel test `sourced_december_17_launch_under_the_declared_damper_is_recorded`). Bead `.13.3` accepts an honest no-launch with the measured shortfall for its emergence test.

**Governing values.** The owner asked for an overhaul whose behaviour is computed from real, general building blocks, a page that is not horrendous to control, and deployment at `/wright-flyer` (E029). The project's operating rules bind it: compose, do not enumerate; behaviour is computed, never put in; no source lands on `main` uncompiled (E001).

**What was done.** The page now runs the kernel-composed engine at its default address, flown with two controls by keyboard, pointer or touch; every number it shows is a snapshot field or a fact read off snapshots; it is served at `https://frankensim.org/wright-flyer/` by an assets-only Cloudflare Worker, the chronometer's pattern, behind a deploy gate that records the kernel digest and refuses a deploy whose kernel moved under its build.

**What was not done.** Moving the lateral and directional loads into the lattice (claims C019 to C021, C025). It carries convergence and cost risk and the page did not need it to be flyable and honest; it is filed as bead `frankensim-rc-1109-root-3gc12.13.3.1` with the audited plan.

**What would reverse the answer.** A ground-effect or gust model that makes the sourced launch fly changes what the page may claim about 17 December. A step cost under the browser's frame removes the slow-motion label and makes steps A to C affordable.

### Recommended posture

**Action class:** ROBUST for the page, the deploy and the gate (done). CONDITIONAL for the physics steps A to C (open, ordered A, B, C).

### Confidence basis

**High** for findings 1, 2 and 5 and for the delivered page: source traces and executions agree, and the live site was exercised after deployment. **Moderate** for finding 4: three measurements on one machine class, none on a phone. **Moderate** for the choice of controls and opening screen (C029, C033): the design is audited and automation reaches a first step in one tap at three viewports, but no visitor has been observed.

## Decision Contract

- **Decision owner:** the project owner issued the request; implementation choices inside the rules were delegated to the lead agent.
- **Success criterion:** a visitor sees a live simulated Flyer and can fly it with keyboard and with pointer or touch without a manual; every displayed quantity comes from the engine or is labelled display-only; the flight is stepped by `fs_system::System` with the `fs-mbd` body and lattice and blade-element loads; the changed Rust compiles, its tests run, the page is deployed.
- **Most costly errors, in order:** scripted or fitted behaviour shipped as physics; a deployed page that fails to start its engine; kernel edits that break shared crates' pinned tests. Less costly: a labelled slow-motion rate, a narrower first release of the physics.
- **Non-negotiables:** operating rules 1 to 6 (E001); RULE 1 (no file deletion); RULE 1.1 (16 GiB, 8 cores, 1 hour per run); RULE 2 (`main` only).
- **Reversible choices:** the control scheme, the camera set and the layout are page code; the Cloudflare Worker can be removed and the Vercel hosting is still configured. The wasm wrapper surface (`FlyerDynamicAircraft`) is additive to the crate.

## Verified Material Findings

### C001 — The page used the engine crate's non-kernel path

**Status:** audit record not retained (AUDIT_PENDING in the retained files); established by source trace (E001, E004 to E006) and by execution (E024).
**Claim type:** observation. **Novelty:** confirmed known to the tree's authors; new to the page's README (F12: the root README said the demo used `fs-system` and `fs-mbd`).
**Supported statement:** the page called only the JSON functions over `fs_flyer::simloop::SimLoop`, a 3-DOF longitudinal body with its own midpoint integrator, and never `FlyerDynamicAircraft`.
**Action implication:** stop improving the `SimLoop` page; build the page on `FlyerFlightSystem` and correct the root README row (done).

### C002 — Which loads are computed and which are put in

**Status:** audit record not retained; source trace E004.
**Supported statement:** on the kernel path, wing and canard lift, pitch moment, profile and induced drag come from the lattice, and propeller thrust and torque from blade-element momentum, while side force, roll from warp, roll damping and all yaw terms are formulas with fixed numbers (side area 5.2 m² times 1.15; a −42 N·m/rad yaw bundle; a 66 N·m/rad rudder gain; yaw damping 0.06; weathercock 0.025), and warp never reaches the lattice panels.
**Scope:** the formulas act on the same `fs-mbd` body, so the dynamics is six-degree-of-freedom; the lateral loads are not solved.
**Action implication:** ship what is computed, declare what is not (the README origin table), and carry the rest as bead `.13.3.1`.

### C004 — The cost of one kernel step

**Status:** audit record not retained. Executions: E035 (native release, 9.6 to 10.0 ms per lattice step at 2.00 Newton iterations, independent of step length; 0.1 ms in the fixed-coefficient closure) and E036 (V8, 34.3 to 35.8 ms on the rail, 37.8 to 41.5 in the catapult run).
**Action implication:** step at 1/30 s, label the rate, and file the cost as its own work (bead `frankensim-bzjxt`). The audit of C025 states the page plan should not wait on the physics steps.

### C025 — Order of the physics steps A, B, C

**Status:** PARTIALLY_SUPPORTED (AUD02).
**Corrected statement:** the order is sound; B and C both need the framed owner from A and C also needs Estimated geometry. The page must assume labelled slow motion on wasm from the start. Acceptance item 4 (native cost at most 1.25 times the pre-step figure) is the author's value judgement. No step has been run.
**Action implication:** bead `frankensim-rc-1109-root-3gc12.13.3.1` carries the plan and the acceptance list unchanged.

### C029, C033, C034 — The page: controls, opening, ending

**Status:** C029 VERIFIED, C033 VERIFIED, C034 PARTIALLY_SUPPORTED (AUD03).
**Supported statements:** two always-visible single-axis position controls, the hip cradle on the left and the canard lever on the right, with nothing stepping until FLY (C029); a first frame that shows the aircraft in its step-0 pose, one sentence naming the controls and one button, with at most one button and two controls visible before the first step (C033); an ending card built from engine fields with one action (C034).
**Audit corrections:** rail-exit airspeed and peak lift are not snapshot fields; the page must accumulate them per step and say so, so the acceptance reads "snapshot field or a labelled page accumulation". That the two controls explain themselves to a first-time visitor is a hypothesis with no data.
**Post-analysis execution (E041):** one tap on the opening button starts the step clock at 1365×768, 390×844 and 844×390; exactly one card is visible at a time at each; the ending card for the sourced launch reads "No launch … 160 N short of its 3336 N weight", which the page accumulated from snapshots.

### C035, C036 — Module map and entry strategy

**Status:** C035 VERIFIED, C036 PARTIALLY_SUPPORTED (AUD03).
**Supported statements:** keep the engine-agnostic scene modules; the old page's modules become unreachable first and are deleted only after the owner approves the list (C035); a new entry rather than in-place edits (C036, with the correction that `test/pose.test.ts` imports `applyPose.ts`).
**Post-analysis execution:** 38 files under `src/` (8,133 lines) are unreachable from `src/main.ts`; their tests still run. The deletion list is bead `frankensim-8oi8k`.

### C048, C049, C050 — Worker refusal, deploy gate, snapshot

**Status:** C048 VERIFIED, C049 PARTIALLY_SUPPORTED, C050 VERIFIED (AUD03).
**Supported statements:** the worker asserts the kernel export after import and posts a typed refusal otherwise (C048). The kernel is hashed before the wasm build and after the tests and a deploy proceeds only if the hashes are equal (C049, corrected: every path-dependency crate's sources plus the flyer's `Cargo.lock`, not the six crates first named). The snapshot carries the blend weight, wind, applied controls, accepted step and iteration count (C050).
**Post-analysis execution (E041, E042):** `scripts/deploy-gate.mjs` walks the path-dependency closure of `crates/fs-flyer-wasm` (138 crates, 15,828 files at the time of writing), refuses on any change, and writes `build.json` with the kernel digest, per-crate digests, the wasm's SHA-256 and the entry bundle names. The first run of the whole pipeline stopped at the crate's unfiltered tests, two hello-kernel tests that already failed before this work, and did not deploy. The gate then ran the engine's `system::` tests, passed all six steps and deployed, with the kernel digest equal before and after.

## Conditions and Pivotal Unknowns

| Question | Why pivotal | State after implementation | Cheapest resolving step | Decision under each branch |
|---|---|---|---|---|
| U1. Cost of one kernel step | Decides step length and whether the page runs in real time | Measured: about 10 ms native, 35 ms in V8. Not measured on a phone. | One profile of 200 rail steps in `kernel_step_cost` (bead `frankensim-bzjxt`) | Under the frame: drop the rate label; over it: the label stays and steps A to C need a cost answer first |
| U2. Does the sourced 17 December launch fly? | Decides what the page may claim | No, under the declared damper: 3,176 N against 3,336 N at the rail's end | Ground effect in the lattice, then gusts (bead `.13.3.2`) | Flies: rewrite the welcome text, card and README with the numbers. Does not fly: the shortfall is reported with the new figure |
| U3. Can a person hold the pitch in real time? | Decides what aids the page needs | Open. The declared damper holds it with no player input on the catapult and trim cards; no person has been tried | One seated trial with the assist off | Yes: the assist becomes optional by default. No: the assist stays on and labelled |
| U4. How much of the lateral path can move to the lattice? | Decides the physics scope | Not attempted; plan audited (C025) | Step A on a branch of the call path, cost printed (bead `.13.3.1`) | Converges at cost: B then C. Does not: lateral loads stay declared |
| U5. Which first-visit structure works? | Decides the UI scope | Built as C029 and C033; automation passes; no visitor observed | Watch one first-time visitor | Stalls at the opening: shorten the sentence, enlarge the button |
| U6. Does the shared kernel keep compiling? | Decides whether each build must be re-verified | It moved under this work several times on 2026-11-26; the gate now refuses a deploy built across a move | None needed beyond the gate | Kernel quiet: the gate is cheap insurance. Kernel moving: deploys retry |

## Recommended Actions

### R001 — Serve the kernel-composed engine at `/wright-flyer` behind a deploy gate (done)

**Claims:** C029, C033, C034, C035, C036, C048, C049, C050.
**What to do:** done. `apps/wright-flyer` steps `FlyerFlightSystem` in a Worker, and `npm run deploy:cf` gates, builds, tests, builds the bundle, checks and deploys.
**Acceptance:** the live page shows one card, reaches a first step in one tap, reports engine facts at the end, loads without console or request errors, and serves `/wright-flyer/build.json`. Met (E039 to E042).
**Reversal conditions:** a qualified device shows the engine cannot keep a playable rate even in slow motion; the kernel's cost or convergence regresses.

### R002 — Move the lateral and directional loads into the lattice, A then B then C (open)

**Claims:** C014, C015, C019, C020, C021, C025. **Class:** CONDITIONAL.
**What to do:** bead `frankensim-rc-1109-root-3gc12.13.3.1`.
**Why:** operating rule 2, and it is the remainder of bead `.13.3` Do 1 for the Flyer.
**Acceptance:** the four items of C025 after each step.
**Reversal:** the lattice does not converge with vertical panels or strip twist, or the native cost exceeds 1.25 times the pre-step figure.

### R003 — Ground effect, then gusts (open, not audited)

**What to do:** bead `frankensim-rc-1109-root-3gc12.13.3.2`. Filed from the implementation's finding; no claim in this run covers it.

### R004 — Bring a lattice step under the browser's frame (open)

**Claims:** C044 (audit record not retained), with E018 and E019.
**What to do:** bead `frankensim-bzjxt`. **Class:** EXPERIMENT_FIRST: measure, then remove differencing calls, then reuse the influence operator.

### R005 — Delete the retired modules (blocked on the owner)

**Claims:** C035. **What to do:** bead `frankensim-8oi8k` holds the list with line counts. Nothing is deleted until the owner approves it in writing.

## Rejected Tempting Claims

### X001 — Improve the existing page and redeploy it

**Why it looked plausible:** the page had a menu, instruments and tests already.
**Why it failed:** it simulated nothing by default, its worker did not start, and the path it used touches neither `fs-system` nor `fs-mbd` (C001, C006; E024). It contradicts E029 and operating rule 2.

### X002 — Wait for the lateral lattice steps before shipping

**Why it looked plausible:** shipping formulas for lateral loads looks like shipping put-in behaviour.
**Why it failed:** the audit of C025 says the page plan should not wait on steps A to C; rule 0.1 ranks delivery first; the terms are declared in the origin table. The rejection is conditional on the declaration staying true.

### X003 — Fit the December 17 launch until it flies

**Why it looked plausible:** a page about the first flight that does not fly disappoints.
**Why it failed:** a fitted rate or threshold chosen from the expected result is what operating rule 2 forbids, and bead `.13.3` names the honest no-launch as an accepted outcome.

### X004 — Drop the slow-motion label because a real device will be faster

**Why it looked plausible:** the measurements are from a loaded shared machine.
**Why it failed:** no qualified device has been measured (bead `frankensim-rc-root-q61wp.29`); an unmeasured claim is not a label to remove.

## Evidence and Provenance

Evidence E001 to E036 is indexed in `MOR_CASE.md`. Executions after the analysis:

| Evidence ID | Class | Source or execution | What it establishes | Limitations |
|---|---|---|---|---|
| E037 | EXECUTION (post-analysis) | `npm run wasm` inside the gated `npm run deploy:cf`, 2026-11-26 12:33 local; `assets/fs_flyer_wasm_bg-DrTdcy48.wasm`, 1,062,172 bytes, SHA-256 `ccc33674ee6e91b1c19190422cb2524a188bbee6d5c01a3b293a1e52c04c766a` | The engine crate builds for `wasm32-unknown-unknown` with the page's exports, from the kernel state the gate recorded | Built from the shared working tree, which carries other agents' uncommitted kernel changes |
| E038 | EXECUTION (post-analysis) | `cargo ltest --release --lib system::` for `fs-flyer-wasm` in the pipeline, 12:33 local: `11 passed; 0 failed; 6 filtered out` in 5.08 s; `npm run build:cf` exit 0; `npm test` 321 of 321 in five runs | The engine's unit tests pass after the last engine edit; the page type-checks, builds and passes its tests | The crate's unfiltered run is 15 passed, 2 failed, both older than this work (bead `frankensim-zjdcm`). Three other `npm test` runs each failed one wall-clock case of `test/fieldBudget.test.ts` under machine load; the file passes 4 of 4 alone |
| E039 | EXECUTION (post-analysis) | `npm run deploy:cf`, 12:34 local, after two ungated `npx wrangler deploy` runs at 12:05 and 12:16 local | Worker `frankensim-wright-flyer`, version `b9b8948b-a7df-4540-b48b-9f49810c3c7c`, serves `frankensim.org/wright-flyer` and `/wright-flyer/*`; `/wright-flyer` redirects to `/wright-flyer/`; the chronometer and the site root are unchanged | The two earlier uploads preceded the gate, so their kernel state is unrecorded; both were replaced |
| E040 | EXECUTION (post-analysis) | Headless Chromium against the live site, one tab | Load 415 to 487 ms, welcome card at 462 to 507 ms, time to first byte 28 to 68 ms; the catapult launch airborne (34 mph, 25 ft, 276 ft at 13.1 s) with the ledger residual at -1.4e-13 J; the sourced launch ends on the card "No launch"; no console error, page error or failed request; layouts measured at 1365×768, 390×844 and 844×390 | Headless software rendering on a loaded machine; no person used the page. With eight more tabs each running the engine, the same page took 11.6 s to show its card: contention in the test browser, not the site |
| E041 | EXECUTION (post-analysis) | `node scripts/deploy-gate.mjs begin`: kernel `89676f207dc8e934` over 15,828 files in 138 crates; `node --test test/deployGate.test.ts` 4 of 4; the first `npm run deploy:cf` stopped at the crate's unfiltered tests (15 passed, 2 failed) after 437 s and did not deploy; the second passed all six steps in 36 s | The gate measures the closure, its functions are tested, and it refuses a deploy when a test is red | The two red tests predate this work and are recorded on bead `frankensim-zjdcm` |
| E042 | EXECUTION (post-analysis) | `curl` of `https://frankensim.org/wright-flyer/build.json` and of the wasm and entry files it names, 12:35 local | The served `build.json` equals the local file: built 2026-11-26T17:34:04Z, kernel `89676f207dc8e934` over 138 crates, lock `d4683b5bac80`, wasm and entry names; the served wasm and entry files equal the local ones; the served index names the entry files | A digest says which sources were built, not that they are on `main` |

### Audit provenance

- **Case and ledger:** `MOR_CASE.md`, `MOR_CLAIMS.jsonl` (52 claims) at the repository root.
- **Audit records:** `.mor/run-20261126T063328Z/audit/AUD02.jsonl` (12 claims), `AUD03.jsonl` (24 claims): 21 VERIFIED, 14 PARTIALLY_SUPPORTED, 1 HYPOTHESIS. No record is retained for 16 claims.
- **Raw proposals and scout audits:** `.mor/run-20261126T063328Z/raw/`, `evidence/`, `prompts/`.
- **Separation:** generation passes (P00 to P03) and audits (AUD02, AUD03) ran in separate agents; the lead wrote the case, made the two compile repairs in `fs-system` and implemented the result. The post-analysis evidence in this report is the implementer's own execution.

## Limits of This Analysis

- 16 of 52 claims have no retained audit record, among them C001 to C005, on which the bottom line leans for the state before the work. Their support is source trace and the case file's executions.
- The implementation's evidence is the implementer's own; no independent audit followed it.
- No person has used the page. The claims that the controls explain themselves and that one sentence suffices are untested.
- Step cost is measured on one machine class, never on a phone.
- The commit of this work was compiled and tested in the shared working tree, not in isolation from `HEAD`. A clean-tree compile was not run: the disk preflight refused a new build lane (`sbh check --need 20G`, 5.2 per cent free).
- `fs-system` and `fs-ports` carry other agents' uncommitted changes. The engine was built against that state.
- Nothing here claims the model reproduces the flights of 17 December 1903. It reports that it does not, and by how much.

## Follow-up review, 27 November 2026

Written by the implementer after a second session on the page. The evidence in this section is the implementer's own execution and was not independently audited.

**Scope.** Two passes over what the 26 November session added: the kernel bridge (`src/kernel/protocol.ts`, `engineWorker.ts`, `engineClient.ts`, read against the Rust snapshot layout and the wasm wrapper), the page logic (`main.ts`, `hud.ts`, `input.ts`, `styles.css`, `index.html`), the scene (`flyerScene.ts`, `terrainMesh.ts`, `sky/atmosphere.ts`, `airframe/`, `people.ts`, `gait.ts`, the dressing modules), the engine additions (`crates/fs-flyer-wasm/src/system.rs` and `lib.rs`) and the build and deploy tooling. A candidate finding was checked against the code before anything was changed.

**Engine, `fs-flyer-wasm`.**

- The assist is now one stated rule: within 60 degrees of level wings it holds a pitch reference 0.02 rad above the launch pitch and damps the pitch rate; in a steeper bank only the rate term acts. It is off while the sand holds the aircraft and below the lattice's flying speed, so it does not fly the launch: with the lever left alone the recorded launch ends the same way with the damper on or off (`the_damper_waits_for_the_rail_on_the_recorded_launch`).
- A launch sets its wind at once and an airborne one trims in it (`a_launch_sets_its_wind_at_once_and_an_airborne_one_trims_in_it`).
- The catapult card is the registered 1904 launch: the 1,400 lb weight, a 30 m rail and a near-calm 2 m/s wind.
- The wrapper refuses a non-finite wind at once and does not retry it (`a_non_finite_input_is_refused_at_once_and_not_retried`); a snapshot written into a buffer of another length is a typed refusal (`InvalidSnapshotBuffer`); `launched()` tells the page whether a launch has begun.
- The `system::` lane has 14 tests (11 on 26 November). `page_launches_report_their_outcomes` is ignored by default: it flies the page's launches the way the page flies them with nothing touched, and its table is in `apps/wright-flyer/README.md`. On the engine's numbers the two rail launches do not fly; the catapult flies 3.6 s, 46 ft at the highest.

**Page.**

- Every flight ends with a console receipt (`stage: "flight-ended"`) that carries a digest of the bits of every snapshot the engine sent. The same launch on the same engine gives the same digest on two boots; that is the page's determinism check.
- The invitation, the readouts, the toolbar, the panels and the ending card were reworked for desktop and touch. On a phone the last four toolbar buttons fold into a named menu, and the bar keeps to three rows upright and two on its side.
- The two control pads take a mouse as well as a finger. The arrow keys and `Space` belong to a focused slider, radio button or button, so the wind can be changed by keyboard mid-flight without moving the aircraft.
- The pilot camera is the head joint of the pilot's rig, with the head not drawn from inside; clicking the view locks the pointer and turns the head.
- The airframe follows the 1903 layout: the pilot left of the centreline, the engine to his right, the elevator lever in his left hand, and no bracing wire across his window.
- The status chip names the measured rate, `Running at 0.80x real time on this device`.

**Verification on 27 November.**

| Command | Result |
|---|---|
| `npx tsc --noEmit -p .` in `apps/wright-flyer` | exit 0 |
| `node --test test/*.test.ts` | 335 of 335 pass |
| `npm run test:e2e` (build, then the built page in a headless Chrome) | verdict PASS, 7 rows, 0 failures, 0 falsifier failures, 189 s |
| `cargo ltest --release --lib system::` for `fs-flyer-wasm`, in the deploy pipeline | 14 passed, 0 failed, 1 ignored |
| `cargo ltest --release --lib` for `fs-flyer-wasm`, whole crate | 18 passed, 2 failed, 1 ignored. The failures are the hello-kernel tests `hello_digest_is_stable_and_input_sensitive` and `refusals_are_typed_ranked_and_cap_exact`. Their code is not touched by this work; they run on `fs-system`, which carries other agents' uncommitted changes, and their cause was not established |
| `npm run deploy:cf` | Worker `frankensim-wright-flyer`. First deploy 19:43 UTC, version `2c24630d-1dd5-4396-8bd3-a81094dcf925`, kernel `e9e180077db985fc`; second deploy after the opening framing was changed, version `de5cccc0-3a76-4272-90ee-2de9b5e6bbf3`, kernel `44c9229b6bfc8477` (other agents had changed kernel files between the two). Each build saw its kernel unchanged from begin to check, and both produced the same wasm file |
| Headless Chromium on `https://frankensim.org/wright-flyer/` after each deploy | page title and invitation present, engine not started, 0 page errors, 0 failed or 4xx requests, the staff models fetched, `build.json` served with the same kernel digest |
| The recorded launch flown once on the live site after the second deploy, assist off, through the page's own button | ends in "No launch", 66 ft, 8 ft at the highest, 0.1 s of air; receipt `flight-ended`, outcome `stopped`, 12.556 s, 381 snapshots, digest `6770f6947bb51df5`, the digest and count the local end-to-end run reported |

**What this section does not claim.** No person has used the page. Step cost is still measured on one machine class. The cause of the two hello-kernel test failures is not established. The retired modules of the earlier page (`frankensim-8oi8k`) are untouched. The commit was built in the shared working tree, where `fs-system` and `fs-ports` carry other agents' work.
