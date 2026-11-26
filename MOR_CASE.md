# MOR Case

Run ID: 20261126T063328Z. Project: frankensim, revision `dfd3c69fd868b1c172c5be7d1e6adf759b832241` (working tree shared with other agents; transient state is marked). Evidence cutoff: 2026-11-26T06:40Z.

## Decision Contract

- **Primary question.** What is the best approach for overhauling `apps/wright-flyer` so that (a) its flight behaviour is computed from FrankenSim's real, general physics building blocks composed on the convergence kernel and (b) a visitor can understand and fly it immediately on desktop and touch devices, and for deploying the result at `frankensim.org/wright-flyer` the way the chronometer is deployed at `/chronometer`? The owner then asked that the approach be implemented and deployed in this session.
- **Decision owner and authority.** The project owner issued the request (E029) and approved the project operating rules (E001). Implementation choices inside those rules are delegated to the lead agent.
- **Horizon.** This session's implementation and deployment. Architecture choices should stay valid for the convergence epic items `.13.3` (E012) and `.13` (E012, E022).
- **Scope.** `apps/wright-flyer` (page, sim bridge, deploy config), `crates/fs-flyer-wasm` (the kernel-composed engine and its wasm exports), the minimum compile repair of `fs-system` needed to build anything on the kernel, and `crates/fs-flyer` only where a load owner must change.
- **Exclusions.** Rewriting the 3-DOF `SimLoop` path and the 92 pinned test files of `crates/fs-flyer`; other demos; the internals of the `fs-wing` solver; the link in the sibling site repository (a separate decision).
- **Success criterion.** A visitor at `frankensim.org/wright-flyer` sees a live simulated Flyer and can fly it with keyboard and with pointer or touch, without reading a manual first. Every displayed quantity comes from the engine or is labelled display-only. The flight is stepped by `fs_system::System` with the `fs-mbd` rigid body and lattice/blade-element loads. The changed Rust compiles, its tests run, and the page is deployed.
- **Loss function (most costly first).** (1) Shipping scripted or fitted behaviour as physics, which contradicts the owner's stated purpose (E029) and the project rule "behaviour is computed, never put in" (E001). (2) A deployed page that fails to start its engine, as the current build does (E024). (3) Physics or kernel edits that break pinned tests of shared crates. Less costly: fewer instrument tiles, a smaller feature set, a labelled slow-motion rate on weak devices, a narrower first release of the physics.

## Project Identity and Non-Negotiables

- FrankenSim is a Rust workspace whose purpose is that geometry, physics, evidence and provenance travel together; "a result can carry dimensional meaning, numerical method, solver status ... without crossing an untyped boundary" (`README.md` design sections, read in full by the lead).
- Operating rules approved 2026-11-09 (E001):
  1. Compose, do not enumerate: coupled capability lands only as a Component, a connection or interface law, or a description plus an oracle test; no new pairing module or `*_with_*` entry point.
  2. Behaviour is computed, never put in: no rate, amplitude, threshold, event time or loss chosen from the expected result; a value fitted to an answer is named as fitted, with its source, in the card that holds it. An app describes the device, sets inputs, steps the engine and reads probes; a demo that integrates nothing says so.
  3. Source that was never compiled does not land on `main`; compile every touched crate on the touched feature sets and run the tests added or changed; commands and results go in the commit message.
  4. No write-back of a partially read large file.
  5. Deletion during migration needs the owner's written approval of the list (RULE 1: no file deletion at all without an explicit command in the session).
  6. Renders are compared only between runs of the same binary.
- RULE 0.1: process work (beads, audits, manifests) exists only to support delivery and must not displace it.
- RULE 1.1: no run on any host may use more than 16 GiB RAM, 8 cores or 1 hour of wall time; builds and tests count.
- RULE 2: `main` only; no branches, worktrees or scratch clones; coordination is by Agent Mail reservations and beads.
- Machine rules (E021): Cargo builds are offloaded to the rch fleet unless the documented local aliases are used with a private target; build output goes on the build SSD; disk preflight before heavy lanes.

## Deployment and Use Context

- `frankensim.org` is proxied through Cloudflare. The chronometer is an assets-only Cloudflare Worker named `frankensim-chronometer` with the two zone routes `frankensim.org/chronometer` and `/chronometer/*`, serving `apps/pocket-watch/dist-cf`, built by `vite build --base /chronometer/ --outDir dist-cf/chronometer` (E010). The chronometer's wasm package is built locally with `cargo lbuild --target wasm32-unknown-unknown --release` and `wasm-bindgen --target web`, and is committed to git (E022).
- The flyer is deployed today on Vercel (project `wright-flyer`, `https://wright-flyer.vercel.app/`) from a prebuilt `dist/`; it has no Cloudflare config and no base path, and `src/heroModel.ts:42,45` hardcodes absolute `/draco/` and `/models/...` URLs (E011, E022). `https://frankensim.org/wright-flyer` returned 404 on 2026-11-26 (E022).
- The audience is a visitor to a public demo site who has not read the README. There is no analytics, support data or documented user research for this page in the tree (E022: the UI audit found none).

## Evidence Index

Paths are relative to the repository root. Four read-only scout reports with file:line citations are stored under `.mor/run-20261126T063328Z/evidence/`; the scouts had no shell and executed nothing.

| ID | Class | Source | What it establishes |
|---|---|---|---|
| E001 | ARTIFACT | `AGENTS.md` (project), operating rules 1-6, RULE 0.1, RULE 1, RULE 1.1, RULE 2 | Non-negotiable project rules |
| E002 | ARTIFACT | `README.md:144-145` capability matrix rows `demos.pocket-watch`, `demos.wright-flyer` | Both demos are registered L1. The flyer row says the demo uses "fs-system and fs-mbd" |
| E003 | ARTIFACT | `apps/wright-flyer/README.md:21-87` | What the page runs, the origin table, what is not modelled, "the December 17 runs end on the rail" |
| E004 | ARTIFACT | `crates/fs-flyer-wasm/src/system.rs` (lead read in full, 2242 lines) | Kernel-composed 6-DOF system and its tests (details below) |
| E005 | ARTIFACT | `crates/fs-flyer-wasm/src/lib.rs:485-877` | wasm exports: JSON `SimLoop` functions `:503-652`; class `FlyerDynamicAircraft` `:785-877` |
| E006 | ARTIFACT | `apps/wright-flyer/src/sim/engineFacade.ts:32-104`, `sim/simWorker.ts:36-89` (scout-cited) | The page calls only `flyer_engine_init*`, `flyer_engine_step`, digest and checkpoint |
| E007 | ARTIFACT | `apps/wright-flyer/src/main.ts:45-208` (menu), `:272-274`, `:521` (scout-cited) | Simulation only with `?sim=1`; human control only with `mode=human` |
| E008 | ARTIFACT | `apps/wright-flyer/src/instruments.ts` `:79`, `:127`, `:170`, `:200`, `:272`, `:347`, `:454`, `:494` (scout-cited) | Instrument tiles labelled ILLUSTRATION/APPROX or built from no engine input |
| E009 | ARTIFACT | `apps/wright-flyer/src/airframe/applyPose.ts:30-43`, `src/flyerScene.ts:695-697` (scout-cited) | The default page plays a 12 s keyframe loop; the airframe never translates |
| E010 | ARTIFACT | `apps/pocket-watch/package.json:10-15`, `apps/pocket-watch/cloudflare/{wrangler.jsonc,_headers,.assetsignore}` (lead read) | Chronometer build and deploy recipe |
| E011 | ARTIFACT | `apps/wright-flyer/vercel.json`, `.vercel/project.json`, `package.json:12`, `.gitignore` (lead read); `frankensim_website/lib/content.ts:42` (scout-cited) | Flyer's current hosting and the site's link to it |
| E012 | ARTIFACT | Beads `frankensim-rc-1109-root-3gc12.13.3`, `.13`, `.13.2` (lead read `.13.3` title via `br list`; full text in the kernel audit) | Planned convergence work and its emergence test |
| E013 | ARTIFACT | Bead `frankensim-wf-root-guzez.15` (lead read via `br show`) | Instruments must not fabricate evidence; open with four in-progress children last updated 2026-10-24 |
| E014 | ARTIFACT | `crates/fs-wing/src/nonlinear.rs:1-345` (lead read) | `MAX_ITERATIONS = 600`, `GAMMA_TOL = 1e-10`; comment: full wing+canard system converges at about 0.94 per iteration, "needing ~370 iterations"; `InfluenceOperator::build` `:162`; `solve_nonlinear*` `:216-365` |
| E015 | ARTIFACT | `crates/fs-wing/src/lib.rs:36-484` (lead read) | `SurfaceId::Vertical` `:63-74`; horseshoe vortex with trailing legs along the stream direction `:126-166`; linear solve with per-panel incident flow `:249-434` |
| E016 | ARTIFACT | `crates/fs-flyer/src/aircraft.rs:1-333`, `:500-990` (lead read) | `wright_openloop_v1` `:157-199`; `layout` `:526-603`; `force_buildup*` `:612-978` with freestream `[V cos a, 0, V sin a]` `:780-784`; `PlaneCirculatoryLoads::add` refuses `Vertical` `:284`; induced drag is the classical per-plane formula `:296-330` |
| E017 | ARTIFACT | `crates/fs-system/src/lib.rs:113-126`, `src/system.rs:4448-4458` before repair (lead read) | `lib.rs` re-exported twelve names with no definition in the crate; `system.rs:4453` referenced the module `safeguarded_newton` that `lib.rs` no longer declares. Both files uncommitted; mtimes 2026-11-25 10:38 and 2026-11-24 23:39 |
| E018 | ARTIFACT | Bead `frankensim-89y9b.12` title (lead read via `br list`) | Turbine engine: `System::step` costs 3.2 ms per 20 ms step with steam components differenced, no `PortTangent` |
| E019 | ARTIFACT | `crates/fs-system/CONTRACT.md:2962` (scout-cited) | Kernel step cost stated as 21 to 160 times hand-written code in measured cases |
| E020 | ARTIFACT | `crates/fs-ports/CONTRACT.md:92-99` (scout-cited) | A passing conformance check says a component keeps its own accounts, nothing about the accuracy of its physics |
| E021 | ARTIFACT | `~/.cargo/config.toml` aliases; `docs/CI_GATES.md:400-431`; machine `AGENTS.md` (lead read) | `lcheck`/`ltest`/`lbuild` are documented local aliases for a private target; build output belongs on the build SSD; `sbh check --need 20G` before heavy lanes |
| E022 | ARTIFACT | `.mor/run-20261126T063328Z/evidence/{FlyerPhysicsAudit,ChronometerDeployAudit,FlyerUIAudit,KernelAndBeadsAudit}.md` | Four cited audits: hand-set quantity ledger, deploy recipe, 22 UX defects, kernel and building-block survey |
| E023 | EXECUTION | 2026-11-26, headless Chromium 1365x768, screenshot of `https://frankensim.org/chronometer/` | Chronometer layout: top readout bar, left icon rail, right tool panel, centred object, one welcome card with two buttons, bottom tab bar |
| E024 | EXECUTION | 2026-11-26, `apps/wright-flyer/dist` (built 2026-11-24 17:45 local) served by `vite preview` on `127.0.0.1:4179` | Default URL: sepia menu modal over a blurred scene (3 mode cards, 12 buttons, a key list). `?sim=1`: banner "SIM WORKER DID NOT START — showing the scripted attract demo. Reload to retry." Console, page-error and request-failure listeners captured nothing; `crossOriginIsolated` true; `simWorker-DBy0F55A.js` was requested |
| E025 | EXECUTION | 2026-11-26T06:25:48Z, `cargo test --manifest-path crates/fs-flyer-wasm/Cargo.toml -j 8 --no-run` through the rch shim | Refused, exit 103: "remote required; refusing local fallback (no admissible workers: insufficient_total_slots=5,hard_preflight=11,active_project_exclusion=1,os_gate_excluded=1) — retryable" |
| E026 | EXECUTION | 2026-11-26, `sbh check --need 20G` | Exit 1. Internal Data volume free 296.3 GB (7.41%); build SSD free 18.9 GB (0.47%), status critical |
| E027 | EXECUTION | 2026-11-26T06:27:59Z, `cargo lcheck --manifest-path crates/fs-flyer-wasm/Cargo.toml --target wasm32-unknown-unknown -j 4`, private target on the SSD | Exit 101: `could not compile fs-system (lib) due to 2 previous errors` — E0432 at `lib.rs:117`, E0433 at `system.rs:4453` |
| E028 | EXECUTION | 2026-11-26, same `cargo lcheck` after the lead's repair of E017 | Exit 0, "Finished dev profile ... in 25.46s". Log: `.mor/run-20261126T063328Z/repro/lcheck-wasm32-after-kernel-repair.log` |
| E034 | EXECUTION | 2026-11-26T06:40:24Z, `cargo ltest --manifest-path crates/fs-flyer-wasm/Cargo.toml --release -j 4 --lib -- --nocapture --test-threads=1` (local alias, default target `crates/fs-flyer-wasm/target`) | 9 passed, 2 failed in 8.42 s. All five kernel-system tests pass. The December 17 test printed: `lifted_on_rail=false ... rail_exit_Vair=14.75 m/s, peak_lift_on_rail=3143.1 N (weight=3336.2 N, shortfall=193.1 N), peak_thrust=697.8 N, peak_h=2.66 m, x_end=22.99 m, airborne_after_rail=true, touched_sand=false, ledger_res=2.560e-12 J`. The two failures are the pre-existing hello-kernel golden digest (`lib.rs:963`, bead `frankensim-zjdcm`) and `refusals_are_typed_ranked_and_cap_exact` (`lib.rs:990`) |
| E035 | EXECUTION | 2026-11-26, `cargo lbuild --release --example kernel_step_cost` then the binary, native release, aarch64 macOS | About 9.6 to 10.0 ms per kernel step on the rail and 8.9 to 9.0 ms in level flight while the lattice runs, independent of step length (1/120, 1/60, 1/30 s), with 2.00 Newton iterations per step; 0.1 ms per step in the fixed-coefficient closure on the sand. Without a pilot the catapult run is refused at t = 1.83 s (`NotConverged`, worst `airframe.force`, residual 48582 N; pitch -0.319 rad, pitch rate -1.10 rad/s, alpha -0.166 rad, lift -2218 N) and at t = 2.30 s with the 1/30 s step (worst `airframe.torque`, skids on sand). The December 17 run without a pilot is at x = 23.38 m, h = 3.39 m after 12 s at 1/30 s. Log: `.mor/run-20261126T063328Z/repro/kernel_step_cost-native-release.log` |
| E036 | EXECUTION | 2026-11-26T07:00:03Z, `npm run wasm` in `apps/wright-flyer` (`cargo lbuild --release --target wasm32-unknown-unknown`, fat LTO, `wasm-bindgen 0.2.128`), then a Node v26.8.1 arm64 (V8) probe calling `FlyerDynamicAircraft.advance(dt, 1)` on the built wasm | Build exit 0 in 3 min 45 s; wasm 1,052,790 bytes. 34.3 to 35.8 ms per kernel step on the rail at 1/120, 1/60 and 1/30 s; 37.8 to 41.5 ms per step in the catapult run. Probe: `.mor/run-20261126T063328Z/repro/wasm-step-cost.mjs`, log `repro/wasm-step-cost.log` |
| E029 | OWNER_FACT | The owner's message in this session | "dramatically overhaul and improve the wright flyer app ... deploy it as frankensim.org/wright-flyer similar to how frankensim.org/chronometer is deployed. The current controls and UI/UX ... is truly horrendous. The physics compiled to wasm is also very much not in line with the purpose and spirit of frankensim, which is to use REALISTIC and ACCURATE physics building blocks that are abstract and general and REAL. Use ... modes-of-reasoning-project-analysis to help come up with the best approach, then implement it all carefully and deploy." |
| E030 | ARTIFACT | `apps/wright-flyer/src/wasm-pkg/` listing and `fs_flyer_wasm.d.ts` (scout-cited; lead saw dates 2026-08-21) | The built wasm package is three months old, has 13 exports, and lacks `FlyerDynamicAircraft` |
| E031 | ARTIFACT | `apps/pocket-watch/README.md:8-73` (lead read) | Chronometer origin classes: core solve, component model, scripted; seven conformant Components sealed into one `fs_system::System` |

## Directly Observed Facts

F1. Two flight paths exist in the engine crate (E004, E005):
   - JSON functions wrapping `fs_flyer::simloop::SimLoop`: 3-DOF longitudinal body plus a reduced roll/yaw pair with its own midpoint integrator; this is the only path the page uses (E006).
   - `FlyerDynamicAircraft`, wrapping `FlyerFlightSystem`: `fs_mbd::component::RigidBody` (6-DOF, energy-momentum midpoint) + `FlyerAeroPropulsionComponent` + `FlyerRailSkidContactComponent`, sealed with `SystemBuilder`, joined by `common_flow`, heat-routed to two sinks, stepped by `System::step` (E004 `:1505-1713`). The page does not use it; the built wasm lacks it (E030).

F2. Inside `FlyerAeroPropulsionComponent::propose` (E004 `:702-977`):
   - Longitudinal loads come from `OpenLoopDesign::force_buildup` (lattice over 2 wing planes and 2 canard planes, blade-element propellers coupled through the slipstream, parasite drag ledger, shaft drive) with the level-flight gravity term removed (`:795-805`).
   - A smoothstep blend into a low-speed closure with fixed coefficients 3.8, 6.0, 52.0, `k_t = 0.34`, `k_q = 0.088`, rotational damping 45, 22, 55 applies outside the lattice domain (`:756-792`).
   - Lateral and directional loads are formulas with fixed numbers: side area 5.2 m² times 1.15, roll moment from warp `q S b cl_a twist / 3`, roll damping, yaw from a −42 N·m/rad bundle, a 66 N·m/rad rudder gain on the warp command, yaw damping 0.06 and weathercock 0.025 (`:807-853`). Wing warp enters only through `ReducedAeroelasticWarp` in that roll-moment formula; it does not twist the lattice panels.

F3. `FlyerRailSkidContactComponent` exerts force: four launch-truck points on a unilateral rail spring with rolling resistance, four skid points on a sand spring with regularized Coulomb friction, optional catapult potential; no terminate-on-contact and no position clamp (E004 `:105-171`, `:1142-1407`).

F4. The kernel system has five unit tests, including three emergence tests: skid landing to rest by friction with ledger closure, wing-warp roll with 1901-versus-1903 yaw sign, the 1904 catapult launch, and the 1903-12-17 launch "or measured shortfall" (E004 `:1836-2242`). They run at 40 or 60 Hz step lengths with fixed-gain pitch dampers in the test loop.

F5. The lattice solver's nonlinear closure is a Picard iteration to a circulation tolerance of 1e-10 with a cap of 600; the full wing+canard system needs about 370 iterations (E014). `force_buildup` rebuilds the influence operator and runs the coupled propeller-wing solve on every call (E016 `:778-840`).

F6. `fs-wing` panels carry a surface id that includes `Vertical`, a normal and a per-strip `twist_rad`; the influence matrix is built per call with trailing legs along the reference stream (E014, E015). The flyer's build-up refuses `Vertical` surfaces and passes a planar freestream (E016).

F7. `fs-system` in the shared tree did not compile from 2026-11-25 10:38 until the lead's repair (E017, E027, E028). `fs-system` and `fs-ports` carry uncommitted changes from other agents (+2999 lines over 16 files, plus untracked modules and tests); no Agent Mail reservation was held on `fs-system/src/lib.rs` (E025-era check).

F8. The current page: simulation only behind `?sim=1`, human control only behind `mode=human`; a default keyframe loop on a parked airframe; 11 instrument tiles of which 5 take no engine input and 6 invent the displayed quantity; `I` double-bound; `J` advertised but unbound; no pause, time scale, on-screen flight control, or restart button for touch; 22 defects listed with citations (E007, E008, E009, E022).

F9. The currently built `dist/` does not start its simulation worker (E024), and the checked-out wasm package it would be built from is three months old (E030).

F10. The chronometer deploy is one assets-only Worker per app with zone routes and a Vite base path; the flyer has none of that and hardcodes absolute asset URLs (E010, E011).

F11. Remote compile is refused at present (E025); local aliases are documented for a private target (E021); both disks are below their `sbh` thresholds (E026).

F12. `README.md:145` describes the flyer demo as using `fs-system` and `fs-mbd`; the page steps the `SimLoop` path, which uses neither (E002, E003, E006).

## Executions and Reproductions

| Command | Result | Evidence |
|---|---|---|
| Headless screenshot of `https://frankensim.org/chronometer/` | Rendered; layout as in E023 | E023 |
| `cargo ltest --release --lib -- --nocapture --test-threads=1` for `fs-flyer-wasm` | 9 passed, 2 pre-existing failures; all kernel-system tests pass; December 17 numbers printed | E034 |
| `kernel_step_cost` example, native release | 9-10 ms per lattice step at 2 Newton iterations; 0.1 ms per closure step; uncontrolled runs refused within 2.3 s | E035 |
| `wasm-step-cost.mjs` on the built wasm in Node (V8) | 34-42 ms per lattice step | E036 |
| `cargo lcheck ... --target wasm32-unknown-unknown -j 4` before repair | Exit 101 (2 errors in `fs-system`) | E027 |
| Same after repair | Exit 0 | E028 |
| `cargo ltest --release --lib -- --nocapture --test-threads=1` for `fs-flyer-wasm` | Running at case time; result to be appended as E034 | pending |

## Owner Facts, Values, and Authorities

- The owner wants the app overhauled, not patched: new controls and UI/UX, physics "in line with the purpose and spirit of frankensim", deployed at `/wright-flyer` (E029).
- The owner approved "compose, do not enumerate" and "behaviour is computed, never put in" as the operating rules (E001).
- The owner's bead `.13.3` asks for the flyer as "fs-mbd 6-DOF body with aero loads as a Component; rail and skid contact with friction cards on the non-smooth tier; wind as a declared field; lateral dynamics from the same body", removal or labelling of scripted attract modes, and names the emergence test: "the 1903-12-17 first flight (about 120 ft in 12 s into a 27 mph wind) from the sourced configuration, or an honest no-launch with the measured shortfall in thrust or lift filed as a physics gap" (E012).
- The owner's bead RC0b requires every displayed value to derive from a real simulator input or be visibly and programmatically marked as illustration, and to carry no pass, badge, digest or maturity semantics (E013).
- The owner's machine rules cap every run at 16 GiB RAM, 8 cores and 1 hour, and forbid file deletion without an explicit command in the session (E001, E021).

## Known Limitations and Negative Evidence

- On the `SimLoop` path the sourced December 17 scenario ends `RailEndWithoutLift` at tick 978, and a test pins it (E003). This is prior negative evidence that the sourced configuration flies; whether it holds on the kernel path is unknown (U2).
- The kernel path's own December 17 test accepts three outcomes: lift before the rail end, airborne climb after the rail end, or settling onto the skids (E004 `:2222-2235`). Its printed numbers were not yet observed at case time.
- The kernel is 21 to 160 times slower than hand-written stepping in measured cases (E019) and cost 3.2 ms per 20 ms step for the turbine engine (E018).
- The lattice closure needs about 370 Picard iterations per solve for the four-plane system (E014), and the influence operator is rebuilt on every call (E016).
- Induced drag is a declared classical estimate with `e = 0.7`; added mass is not assembled (E016, E003).
- The shared kernel crates are mid-refactor by other agents and did not compile for about 15 hours (E017, F7).
- There is no user research, telemetry or support record for the page (E022).

## Assumptions Requiring Validation

- A1: The kernel path can be stepped fast enough in a single-threaded wasm Worker for a playable page, at some step length and possibly a labelled slow-motion rate. (U1)
- A2: Lattice-based lateral loads (warp as strip twist, a vertical rudder surface, a six-component wrench) converge in this solver and produce the expected signs. (U4)
- A3: A reader of the page can infer how to fly from two lines of on-screen text plus visible controls. (U5)
- A4: The owner prefers a narrower but real first release over a broader one that keeps fitted lateral formulas. (Value; follows E029 and E001, not separately confirmed.)
- A5: `frankensim.org` stays proxied through Cloudflare and the deploying wrangler identity stays authorised (uploads succeeded up to 2026-11-24, E022).

## Pivotal Unknowns

- **U1. Runtime cost of one kernel step on the rail and in the air**, native release and wasm. Decides the step length, whether tangents are required, and whether the page must run in labelled slow motion.
- **U2. Does the sourced December 17 configuration lift off the 60 ft rail on the kernel path?** Decides whether the historical mode can be offered as a flight or must be presented as a measured shortfall, and which conditions the free-flight mode starts from.
- **U3. Can a person hold the pitch of this aircraft in real time?** Decides what computed aids (a stabilising controller on signal ports, a labelled time scale) are needed for the human mode.
- **U4. How much of the lateral load path can move from fixed formulas to the lattice inside this change without breaking pinned tests?** Decides the physics scope.
- **U5. Which first-visit structure and control scheme works on desktop and touch without a manual?** Decides the UI scope.
- **U6. Will the shared kernel keep compiling while other agents edit it?** Decides whether the flyer build must be re-verified before commit and deploy.

## Source Access

Lead agent: full shell, editor and browser. Scouts: read-only, no shell. Local Cargo is available through the documented aliases with a private target on the build SSD; the rch fleet refused offload at the time of the run (E025).
