RESULT_STATUS: MATERIAL_INCREMENT

## WHAT I CHECKED
`MOR_CASE.md` and the four audit reports it indexes (E001-E031), the full text of `crates/fs-flyer-wasm/src/system.rs`, `crates/fs-wing/src/{lib.rs,nonlinear.rs}`, `crates/fs-flyer/src/aircraft.rs:1-333,500-990`, `crates/fs-flyer-wasm/src/lib.rs:485-877`, and the lead's own executions E023-E028, E034, E035. No new source beyond those was inspected for this baseline.

## CANDIDATE CLAIMS

**B-1 · observation.** The engine crate holds two flight paths and the page uses the one without the kernel: JSON functions over `fs_flyer::simloop::SimLoop` (3-DOF longitudinal body plus a reduced roll/yaw pair, own integrator) and the unused `FlyerDynamicAircraft` over `FlyerFlightSystem` (`fs_mbd::component::RigidBody`, `FlyerAeroPropulsionComponent`, `FlyerRailSkidContactComponent` on `fs_system::System`).
Scope: working tree at the case revision. Evidence: E004, E005, E006, E030. Inference: direct reading. Assumptions: none. Defeater check: another page module could import `FlyerDynamicAircraft`; `rg` over `apps/wright-flyer/src` by the UI audit found none (E022). Resolution: reversed by a page import of the class. Materiality: critical, it decides whether the overhaul is a re-wiring or a new engine. Uncertainty: low.

**B-2 · observation.** In the kernel path, longitudinal loads, propeller thrust and torque come from the lattice and blade-element owners, while sideforce, roll from warp, roll damping, all yaw terms and the low-speed closure are fixed numbers in `system.rs:756-853`; wing warp does not reach the lattice panels.
Evidence: E004, E016. Defeater check: `ReducedAeroelasticWarp` is a registered aeroelastic model, but its output feeds only the roll-moment formula (`system.rs:818-841`). NONE_IDENTIFIED_AFTER_BOUNDED_CHECK of `system.rs` and `aircraft.rs:526-603`. Materiality: critical for the owner's stated purpose. Uncertainty: low.

**B-3 · observation.** After a two-part repair of `fs-system` the kernel engine type-checks for `wasm32-unknown-unknown` and its five kernel-system unit tests pass natively in release.
Evidence: E027, E028, E034. Assumptions: the repair (dropping twelve undefined re-exports; a local constant for the guard's halvings) preserves the other authors' intent. Defeater check: the two remaining failures are the hello-kernel golden digest and a step-cap assertion, both outside the kernel path (`lib.rs:963`, `:990`). Materiality: high, it is the precondition of the whole approach. Uncertainty: low for the tree at run time; U6 for later edits.

**B-4 · observation.** One kernel step costs 9.6 to 10.0 ms natively in release while the lattice runs, independent of step length, at 2.00 Newton iterations; it costs 0.1 ms in the fixed-coefficient closure.
Evidence: E035. Assumptions: one machine, one run per regime. Defeater check: the default release profile (no LTO); a fat-LTO build was not yet measured. Materiality: critical, it bounds the step rate. Uncertainty: low for native; the wasm cost is not yet measured.

**B-5 · observation.** On the kernel path the sourced December 17 configuration does not lift before the rail end (peak lift 3143 N against 3336 N weight, a 193 N shortfall at 14.75 m/s airspeed), then is airborne one second after leaving the rail; without a pilot the catapult run is refused by the solver within 2.3 s.
Evidence: E034, E035. Inference: the page cannot open on an uncontrolled launch. Assumptions: no ground effect in the model (E003). Defeater check: with a fixed-gain pitch damper the unit tests fly (`system.rs:2082-2149`). Materiality: critical for the opening mode and for the assist. Uncertainty: moderate; one run each.

**B-6 · observation.** The current page runs no simulation at its default address, places real simulation behind two query flags, and shows eleven instrument tiles of which none is an engine result; 22 further defects are cited.
Evidence: E007, E008, E009, E022, E024. Materiality: critical for the owner's "truly horrendous" judgement (E029). Uncertainty: low.

**B-7 · observation.** The chronometer is deployed as one assets-only Cloudflare Worker with two zone routes and a Vite base path; the flyer has no such config and hardcodes two absolute asset URLs.
Evidence: E010, E011, E022. Materiality: high, it is the deploy path. Uncertainty: low.

**B-8 · observation.** `fs-system` and `fs-ports` are mid-refactor by other agents with uncommitted changes and untracked modules, and `fs-system` did not compile for about fifteen hours before the repair.
Evidence: E017, E027, F7. Materiality: high, any flyer build can be broken by an unrelated edit before commit. Uncertainty: low for the past; U6 for the future.

**V-1 · value.** The owner wants behaviour computed from real general building blocks, a page that is not horrendous to control, and deployment at `/wright-flyer` like the chronometer; the project rules forbid values fitted to an answer unless they are named as fitted, and require compiled, tested source before a push.
Authority: E029, E001, E012, E013. Competing value: none in scope; RULE 0.1 bounds process work. Resolution: re-read if the owner adds a constraint. Materiality: governs every recommendation. Uncertainty: none on attribution.

**Q-1 · question (U1).** What does one kernel step cost inside the browser's wasm, and does fat LTO change it? Why pivotal: with about 10 ms natively, a 1/30 s step fits real time on a fast machine only if wasm stays under about 30 ms. Cheapest resolving step: time `advance` in Node and in the page with the built wasm. Decision under each branch: under 30 ms, step at 1/30 s in real time and interpolate the pose; above it, label a slower-than-real-time rate or cut per-step cost.

**Q-2 · question (U2/U3).** Can a person, or a declared damper, hold the pitch of this aircraft from the rail? Why pivotal: it decides whether the opening is a launch or an already-flying start, and whether an assist is on by default. Cheapest resolving step: run the launch with the test damper exported from the engine and record the trajectory; then a human trial in the page. Branch: if the damper flies the sourced launch, assist on by default with the sourced configuration; if not, open in the air.

**Q-3 · question (U4).** Does the lattice converge with warped wing strips, a vertical rudder pair and sideslip, and do the signs come out as physics requires? Why pivotal: it decides whether lateral loads can stop being fixed formulas in this change. Cheapest resolving step: one prototype call with twisted strips and `Vertical` panels, checked for sign and linearity.

**Q-4 · question (U5).** Which first-visit structure lets a visitor fly in one action on desktop and touch? Cheapest resolving step: P02's options audited against the honesty rules, then a headless first-visit check of the built page at a desktop and a phone viewport.

## NEW EVIDENCE
None beyond E023-E035 already in `MOR_CASE.md`.
