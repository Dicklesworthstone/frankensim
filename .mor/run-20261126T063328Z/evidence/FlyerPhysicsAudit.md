# fs-flyer / fs-flyer-wasm: findings

Path aliases: `F/` = `crates/fs-flyer/src/`, `W/` = `crates/fs-flyer-wasm/src/`, `T/` = `crates/fs-flyer/tests/`.

**Bottom line.** The page steps `fs_flyer::simloop::SimLoop`: a 2-D longitudinal body plus a separate reduced roll/yaw pair, with its own midpoint integrator and state. `fs-flyer` has no `fs-ports`/`fs-system` dependency and no `impl Component`. A real 6-DOF `fs_system::System` composition exists, but only in `W/system.rs`. It is exported only through the `FlyerDynamicAircraft` class, which the stale built `wasm-pkg` lacks and the worker never calls.

## 1. Size and shape

**fs-flyer/src:** 119 files, 44,596 lines. Top level is 44 files, 17,341 lines (`F/lib.rs:21-64` declares 44 modules):

| file | ln | file | ln | file | ln | file | ln |
|---|---|---|---|---|---|---|---|
| simloop.rs | 1288 | aircraft.rs | 1233 | lib.rs | 759 | sweptevents.rs | 706 |
| replayenv.rs | 572 | augmented.rs | 560 | addedmass.rs | 448 | spine.rs | 444 |
| fieldsvc.rs | 837 | propcoupling.rs | 837 | pilot.rs | 435 | hinference.rs | 416 |
| lateral.rs | 459 | replay_identity.rs | 463 | dragledger.rs | 418 | perception.rs | 383 |
| hcampaign.rs | 363 | sections.rs | 361 | refereeharness.rs | 361 | addedmasspanel.rs | 332 |
| replay.rs | 331 | longitudinal.rs | 317 | canardmech.rs | 311 | partitioned.rs | 296 |
| freecontrol.rs | 283 | campaign.rs | 283 | prelaunch.rs | 275 | horchestrator.rs | 262 |
| atmosphere.rs | 255 | equilibrate.rs | 255 | aerowarp.rs | 249 | robustopt.rs | 243 |
| effectowners.rs | 234 | adapter.rs | 214 | bemscreen.rs | 213 | checkpoint.rs | 209 |
| rail.rs | 197 | registryaudit.rs | 197 | referee.rs | 194 | cinematic_export.rs | 190 |
| contact.rs | 179 | webgpu_experiment.rs | 172 | abcompare.rs | 164 | assist.rs | 143 |

Sub-directories are 75 files, 27,255 lines: spine/ 8,564 (21) · partitioned/ 4,938 (12) · simloop/ 4,818 (15) · atmosphere/ 3,187 (8) · propcoupling/ 2,192 (5) · addedmass/ 1,546 (4) · dragledger/ 706 (2) · fieldsvc/ 671 (2) · perception/ 219 (1) · bin/ 218 (5) · lateral/ 196 (1).

```
fs-flyer/src
├ simloop/{motion, heave, spatial_wind{material{profile}}}
├ spine/rotors/{geared, passive{impulse},
│   propulsion{drive, dynamic{unsteady, first_harmonic, blade_wash},
│              passive{dynamic{first_harmonic}, wake}, surfaces, swirl{wake}, unsteady{gust}, incident}}
├ partitioned/{articulated{aerodynamics, actuation{contact}, contact{systems},
│              impact{mechanics, friction{constrained}}, stops}, coupled}
├ addedmass/{articulated{affine}, hinged, joint}   ├ atmosphere/{mann_flight{unsteady}, mann_wake}
├ propcoupling/{spatial, disk_wash, swirl{wake{streamtube}}}   ├ dragledger/{reynolds, spatial}
├ fieldsvc/wake{tree}   ├ lateral/gust   ├ perception/deferred   └ bin/ (5 probes)
fs-flyer-wasm/src: lib.rs (js module :485+), engine, system, ring, archive, fieldlease (W/lib.rs:25-30)
```

**fs-flyer-wasm/src:** 6 files, 4,676 lines: system.rs 2242 · lib.rs 1039 · engine.rs 486 · ring.rs 368 · archive.rs 315 · fieldlease.rs 226. Tests are 4 files, 1,236 lines.

**fs-flyer/tests:** 92 files, 38,423 lines.

**Manifests.**
- `fs-flyer`: L4, workspace-inherited version/edition, no `[lib]`, features or profile (`crates/fs-flyer/Cargo.toml:1-42`). Deps are 19 `fs-*` path crates, including fs-mbd (:20), fs-wing (:24), fs-airscrew (:25), fs-atmo (:26); fs-ports and fs-system are absent (:13-32).
- `fs-flyer-wasm`: its own `[workspace]` (:11) with its own `Cargo.lock` (2,259 lines). `crate-type = ["cdylib","rlib"]` (:15), no features or profile. `wasm-bindgen` is under `cfg(target_arch="wasm32")` only, with asupersync `wasm-browser-prod` and `getrandom/wasm_js` (:37-42). `unsafe_code = "forbid"` (:44).
- References: `fs-flyer = { path = "../fs-flyer" }` (:23), siblings `../fs-*`, and asupersync at `../../../asupersync` (sibling repo). `fs-flyer` is a member of the root workspace (`Cargo.toml:159`).

## 2. wasm exports and stepping

All exports live in `mod js` and return or take JSON `String` envelopes; there is no typed-array or SharedArrayBuffer export (`wasm_bindgen` appears only in `W/lib.rs`).

| Export | Signature | Meaning | Line |
|---|---|---|---|
| `flyer_engine_init` | (seed u64, rho, headwind, mode u32, member u32, rail_m, max_ticks u64, assist, catapult) → String | Start a `SimLoop` lifecycle | W/lib.rs:503 |
| `flyer_engine_init_spatial_wind` | same + distributed, z0, disp, ref-h, σ, L, adv, `&[f64]` τ | Opt-in evolving wind | :538 |
| `flyer_engine_init_material_air` | (seed, T, p, RH, …same wind args) | Density from moist-air model | :586 |
| `flyer_engine_step` | (has_input, lever_n, warp_rad) → String | One 1/120 s tick, the frame | :636 |
| `flyer_engine_digest` / `flyer_engine_checkpoint` | () → String | Chained blake3 digest / hex checkpoint | :643 / :652 |
| `flyer_det_probe`, `flyer_buildup_probe`, `flyer_buildup_spread`, `flyer_bemt_probe`, `flyer_trim_trace` | () → String | Bit-level determinism probes | :660-696 |
| `flyer_selftest`, `flyer_field_selftest` | () → String | Golden self-tests | :675 / :704 |
| `flyer_hello_spin`, `flyer_aero_step`, `flyer_hello_digest` | (Ixx..Izz, q0, ω0[, τ], dt, steps) | Hello-kernel CG2 spin | :711 / :731 / :761 |
| `FlyerDynamicAircraft` | class | 6-DOF `fs_system` handle | :785 |
| └ `new`, `huffman_catapult`, `skid_landing_sandbox` | constructors | Scenario cards | :793 / :802 / :811 |
| └ `set_controls` | (δc, warp, throttle, wx, wy, wz) | Inputs, clamped | :829 |
| └ `advance`, `snapshot_json` | (dt ≤ 0.05, steps ≤ 10 000) → JSON | Step and read 6-DOF state | :860 / :877 |

**Stepping (the path the browser uses).**
- **Tick.** `dt = 1/PERCEPTION_HZ` = 1/120 s (`F/simloop.rs:959`). `SimLoop::step` → `step_inner` (`F/simloop.rs:903`, `:916`).
- **State.** x, h, u, w, q, θ, canard (δ, δ̇), ω_prop, warp (`F/simloop.rs:269-299`), plus lateral {φ, p, ψ, r} (`F/lateral.rs:61-70`), plus perception, pilot and OU state. The snapshot is 14 floats (`F/simloop.rs:111`, `:1237-1262`).
- **Order per tick.** OU advance → perception → control law → canard mechanism → start loads (`F/simloop.rs:1045`) → rail or airborne.
- **Integrator.** Airborne uses `motion::midpoint_stage` (`F/simloop/motion.rs:50`, called `F/simloop/spatial_wind.rs:894`), a second load solve (:951), then `motion::finish_midpoint` (`motion.rs:75`, `:958`). The terminal fallback is `held_load_step` (`motion.rs:130`).
- **Substeps.** None. There are two load evaluations per tick, with an inner prop–wing Picard loop capped at 12 corrections (`F/propcoupling.rs:77-82`).
- **Frame.** `flyer_engine_step` returns JSON with tick, phase, x_m, h_m, u_mps, w_mps, q_rad_s, theta_rad, p/phi/r/psi, dc_rad, warp_rad, omega_prop_rad_s, gust_w_mps, assist_active, assist_dc_rad (`W/engine.rs:123-150`). The worker calls init, step, digest and checkpoint (`apps/wright-flyer/src/sim/simWorker.ts:88-89`, `:282`).

## 3. Scripted versus computed

The full list is in the ledger. Three README rows are slightly off:
- **Rudder.** The 66 N·m/rad gain multiplies the loaded twist, not the warp command, and has no dynamic-pressure scaling (`F/lateral.rs:346`).
- **Engine.** The rating also assumes an ideal transmission (η = 1.0) and zero bearing drag (`crates/fs-airscrew/src/drive.rs:149-150`).
- **Gusts.** Both the mode amplitudes and the correlation times are hand-set, as is the modal weight (`F/simloop.rs:347-349`, `:973`).

## 4. General building blocks

- **fs-wing VLM: used.** `InfluenceOperator::build(panels, freestream, rho)` (`crates/fs-wing/src/nonlinear.rs:162`) is called in `force_buildup_impl` (`F/aircraft.rs:785`).
  - 40 panels: 2 wing planes × 8 span × 2 chord (`F/aircraft.rs:196-197`), plus 2 canard planes × 4 × 1 (:556).
  - It is rebuilt on every force build-up, so twice per airborne tick.
  - The nonlinear solve is `solve_nonlinear` (`nonlinear.rs:216`); forces are per-panel Kutta–Joukowsky.
  - Induced drag is the classical CL²/(πAR·e) formula with e = 0.7 (`F/aircraft.rs:296-320`, `:175`).
- **fs-airscrew BEMT: used.** `bemt_solve(&rotor, rho, v_axial, omega)` (`crates/fs-airscrew/src/lib.rs:248`); `ShaftDrive::wright_reference` (`drive.rs:143`). Prop speed is a torque-balance state.
- **fs-atmo: kernel only.** The default path uses just `fs_atmo::ou::{OuMode, StationaryOuPath, STATIONARY_ANCHOR_TICK}` (`F/simloop.rs:45`). The Mann field and log law are behind opt-in constructors (`F/simloop.rs:52-53`).
- **fs-mbd: not on the SimLoop path.** `LongitudinalMotion` is `{position_m:[x,h], ground_mps, theta, q}` (`F/simloop/motion.rs:11-16`). Pitch inertia is the scalar 392 (`F/longitudinal.rs:30`); roll and yaw inertias are declared constants (`F/lateral.rs:39`, `:43`).
- **fs-system / fs-ports: not used by fs-flyer.** A grep for `impl Component for|fs_ports|fs_system` over `F/` finds nothing.
- **The 6-DOF composition exists in the wasm crate.** `FlyerFlightSystem::new` (`W/system.rs:1505`):
  - airframe is `fs_mbd::component::RigidBody`, "stepped by the energy-momentum midpoint rule" (`crates/fs-mbd/src/component.rs:100-102`), with Ixx ≈ 802.8, Iyy 392, Izz 1040 (`W/system.rs:353-355`);
  - nodes "airframe", "aero_propulsion", "rail_skid_contact" (:1529-1541);
  - `impl Component` at :686 and :1142;
  - `system.step` (:1702), max_iterations 32 (:1635-1638).

**Contract text.**
- `crates/fs-ports/src/component.rs:1533-1537`: "The mandatory tier: a pure step from an accepted state to a candidate. The system owns every state. `propose` reads the accepted state and writes a candidate slot; nothing is published until every component of the system has proposed and admitted."
- `crates/fs-ports/CONTRACT.md:106-108`: "`Component` is mandatory: ports, class, `stored_energy_j`, `limit_dt_s`, `next_event_s`, `propose`, `admit`."

## 5. Gravity, momentum and "plant" corrections

- **Momentum.** The integrator advances world ground momentum instead of body-airspeed transport with Euler, which "creates kinetic energy even at zero force" (`F/simloop/motion.rs:1-4`; CONTRACT.md:1475-1479).
- **Gravity.** `force_buildup` adds level-flight gravity mg(−sin α, 0, cos α) (`F/aircraft.rs:958-962`). `nongravity_acceleration` removes it and `world_acceleration` applies −g once in world vertical (`motion.rs:112-130`). The contract says "apply vertical world gravity once, independent of angle of attack, pitch attitude or a gust" (`crates/fs-flyer/CONTRACT.md:1480-1483`).
- **Rail and loads.** A physically stationary rail state and midpoint translation/pitch/rotor loads replaced "tick-start flight loads and the spurious launch velocity" (`T/simloop_battery.rs:614-619`; CONTRACT.md:1449-1467, 1484-1491).
- **"Plant corrections".** The literal phrase does not appear in CONTRACT.md. It maps to "Pilot member 3 retains its registered gains. Its earlier crash-class calibration predates these momentum/gravity corrections and is no longer a validation claim for the current plant" (CONTRACT.md:1495-1499) and `F/pilot.rs:104-128` ("retained without retuning").

## 6. CONTRACT.md no-claim boundaries

Verbatim, `crates/fs-flyer/CONTRACT.md:1751-1768`:

> - The published inertias are a single-lineage reconstruction; agreement inside the band is a CROSS-CHECK of our decomposition, not a validation of either lineage.
> - The derived panel's aerodynamic formulas are documented simple models (two-surface, no interference, thin plate). Their divergence from the Culick neutral point (3.9% c) is recorded data. Real stability claims are V-02a territory (E4.6a) and need the full aero model.
> - The hinge-moment gradient is a SIGN/SHAPE device over the E1.5 prior; its quantitative level inherits the Estimated ceiling (A7a promotion path).
> - The lateral state uses `ReducedAeroelasticWarp` and `ReducedLateralBuildUp`, with declared inertia and rudder-moment constants. It supports bank/heading presentation and reduced control-response claims; it is not a six-DOF structural-margin, post-stall, or calibrated-history claim.
> - No aerodynamic force model lives here; sections are fs-airfoil, planform effects are fs-wing.

Pilot-predates-plant text is at CONTRACT.md:1495-1499 (quoted in section 5) and `F/pilot.rs:104-128`.

## 7. Tests

Top-level files (purpose from each file's first doc line):

| file | purpose | file | purpose |
|---|---|---|---|
| simloop_battery (648) | lifecycle engine | design_battery (417) | mass/CG/inertia panel |
| aircraft_battery (952) | force build-up, trim | sections_battery (157) | section trend holdouts |
| section_surface_stages (414) | custom section planes | dragledger_battery (889) | parasite ledger |
| propcoupling_battery (863) | prop–airframe coupling | propcoupling_continuation (210) | branch continuation |
| aerowarp_battery (284) | loaded twist | lateral_battery (533) | reduced lateral |
| distributed_lateral (241) | turbulence loads to roll/yaw | canardmech_battery (414) | canard mechanism |
| freecontrol_battery (311) | free-control response | equilibrate_battery (237) | tick-0 equilibration |
| perception_battery (249) | perception model | pilot_battery (487) | pilot model |
| assist_battery (216) | with/without assist | rail_battery (256) | unilateral rail |
| contact_battery (262) | 1-D skid landing | contactreplay_battery (406) | contact replay |
| prelaunch_battery (164) | terrain queries | sweptevents_battery (477) | swept-volume events |
| v02a_battery (265) | longitudinal gate | augmented_battery (468) | eigensolver checks |
| bemscreen_battery (189) | screening preset | effectowners_battery (120) | effect-owner record |
| campaign_battery (95) | selection campaign | checkpoint_battery (176) | checkpoint state |
| replay_battery (247) | ring-window replay | replayenv_battery (317) | envelope round-trip |
| abcompare_battery (145) | A/B receipts | registry_freeze (106) | registry guard |
| robustopt_battery (108) | robust optimisation | hinference_battery (262) | H-07 inference |
| hcampaign_battery (218) | pilot campaign | horchestrator_battery (234) | stage pipeline |
| referee_battery (257) | discrepancy referee | refereeharness_battery (176) | referee harness |
| registryaudit_battery (200) | registry audit | fieldsvc_battery (519) | field service |
| fieldsvc_wake (530) | wake fields | cinematic_export_battery (67) | cinematic export |
| webgpu_experiment_battery (87) | WebGPU experiment | capsprobe_tmp (21) | diagnostic probe |
| addedmass_battery (591) | joint added mass | addedmass_hinged (350) | hinged strip inertia |
| addedmass_articulated (421) | articulated fluid inertia | addedmasspanel_battery (239) | cross-term panel |
| addedmass_uniform_flow (683) | uniform-flow inertia | spine_battery (466) | six-DoF spine |
| adapter_battery (162) | fs-mbd adapter | acceleration_observation (542) | point acceleration cues |
| partitioned_battery (400) | integrator clauses | partitioned_articulated (599) | dry/fluid partitioned |
| partitioned_coupled (376) | coupled fluid/body | rotor_spine (974) | rotor momentum |
| dynamic_propulsion (461) | evolving blade/wake | geared_drive (620) | geared drive |
| geared_propulsion (1455) | ideal gears | harmonic_propulsion (1082) | wake memory |
| oblique_propulsion (262) | oblique blades | passive_propulsion (916) | compliant shafts |
| spatial_propulsion (707) | spatial disk geometry | swirl_propulsion (393) | swirl loads |
| swirl_wake (625) | swirl wake | mann_flight (344) | coherent gusts |
| native_surface_wrench (552) | canted/vertical sections | | |

Eleven nested files sit under partitioned_articulated/, addedmass_uniform_flow/, mann_flight/, passive_propulsion/, rotor_spine/, swirl_wake/ and harmonic_propulsion/.

**`original_dec17_reference_reports_the_corrected_rail_shortfall`** (`T/simloop_battery.rs:412-457`) runs `dec17_scenario(1903, mode)` for FixedControls, Historical(2) and Historical(3). It pins:
- phase is never Airborne, and vertical ground velocity s·u − c·w stays below 2e-12 (:424-431);
- terminal `RailEndWithoutLift` (:435) at tick 978 (:436), with x_end in [18.3, 18.34) m (:437) and no envelope refusal (:438);
- the FixedControls digest `85b6bb15…e1ad` (:444-446).

CONTRACT.md:1497-1499 still says tick 975 and ≈18.314 m; the test and README say 978.

## 8. Not modelled — where each is absent

- **Ground effect.** `fs_wing::images::CertifiedGround` is referenced only in `F/campaign.rs:25`, `:134`. Neither `layout` nor `force_buildup_impl` builds images (`F/aircraft.rs:526-611`, `:737-985`).
- **Added mass.** "noncirculatory terms are NOT assembled here" (`F/aircraft.rs:26-27`). No `addedmass` reference exists in `F/simloop.rs` or `F/simloop/`.
- **Sideslip and banked translation.** Freestream is `[V cos α, 0.0, V sin α]` (`F/aircraft.rs:780`), and `LateralState` has no sideslip (`F/lateral.rs:61-70`). It is declared out of scope at `F/simloop.rs:25`, `:29` and `F/lateral.rs:208`.
- **Skid contact.** The run ends when h ≤ 0 and h is set to 0 (`F/simloop.rs:1156-1158`; `F/simloop/spatial_wind.rs:898-927`, `:967-978`). The skid/sand model in `F/contact.rs:1-15` (`ContactParams` :34) is not referenced by the sim loop.

## 9. Build path

- **Build files.** Neither crate has a `build.rs` or a crate-local `.cargo/config`. The root config sets `rustflags = ["-Z","threads=4"]` (`.cargo/config.toml:42-43`); [INFERENCE] this also applies to the wasm-pack cargo run.
- **Invocation.** `wasm-pack build ../../crates/fs-flyer-wasm --target web --release --out-dir ../../apps/wright-flyer/src/wasm-pkg` (`apps/wright-flyer/package.json:12`). Target `wasm32-unknown-unknown` (`crates/fs-flyer-wasm/CONTRACT.md:9-11`). No CI workflow mentions flyer.
- **Built artifacts.** `src/wasm-pkg` exists and is gitignored (`apps/wright-flyer/.gitignore:3`): `fs_flyer_wasm_bg.wasm` 204.3 KB, `fs_flyer_wasm.js` 12.3 KB, d.ts 5.0 KB, all "3mo ago". `dist/assets` has `fs_flyer_wasm_bg-CjO4jHqw.wasm` 204.3 KB, 1 day old, and a 4.4 KB glue file.
- **The wasm-pkg is stale.** Its d.ts lists 13 exports and lacks `flyer_engine_checkpoint`, the two extra init functions and `FlyerDynamicAircraft` (`apps/wright-flyer/src/wasm-pkg/fs_flyer_wasm.d.ts`). [INFERENCE] The dist wasm is a copy of it.
- **The chronometer deploy differs.**
  - It builds with `cargo lbuild --target wasm32-unknown-unknown --release` plus `wasm-bindgen --target web` (`apps/pocket-watch/package.json:15`), with `engine-watch/.cargo/config.toml`.
  - It deploys with `build:cf` / `deploy:cf` (:10-11) to a Cloudflare assets Worker on routes `frankensim.org/chronometer` and `frankensim.org/chronometer/*` (`apps/pocket-watch/cloudflare/wrangler.jsonc:10`, `:15-16`), with vite `--base /chronometer/`.
  - The flyer has only `vercel.json` with a prebuilt `dist` (`apps/wright-flyer/vercel.json:30-33`). It has no `cloudflare/` directory, no wrangler config and no `/wright-flyer` base.

## Scripted-vs-computed ledger

| Hand-set quantity | Where | Value | Existing general owner |
|---|---|---|---|
| Rudder yaw gain | F/simloop.rs:118; W/system.rs:58 | 66 N·m/rad ("Estimated") | Rudder as a VLM surface: `InfluenceOperator::build` (fs-wing nonlinear.rs:162) |
| Induced-yaw bundle | F/lateral.rs:57, :343 | −42 N·m/rad at q_ref 76.8 Pa | VLM strips; `distributed_lateral_loads` (F/lateral/gust.rs:79) |
| Lateral model | F/lateral.rs:160-163 | S 51.0, b 12.29, clα 5.5, arm 1/3 | VLM; fs-mbd 6-DOF |
| Roll damping form | F/lateral.rs:274-281 | q/2·S·b·clα·¼·(b/4) | VLM |
| Yaw damping | F/lateral.rs:350 | 0.06 | unknown |
| Roll, yaw, pitch inertia | F/lateral.rs:39, :43; F/longitudinal.rs:30 | 340.2·(12.29/8)² ≈ 802.8; ×4; 392.0 | `FlyerDesign::mass_build_up` (F/lib.rs:450), `rigid_body` (:284) |
| Rotor inertia | F/simloop/spatial_wind.rs:855, :1091 | 1.6 kg·m² | unknown |
| Lateral step | F/lateral.rs:428-459 | `held_rate_step`, closed form, held coefficients | fs-system step; `fs_time::lie::rigid_body_torque_step` |
| Lateral envelope caps | F/lateral.rs:47, :50 | φ 1.2 rad, r 1.5 rad/s | guard |
| Warp compliance, slack, lag | F/aerowarp.rs:101, :105-106 | 6.0e-5 rad/(N·m) ×16; 0.035 rad; 0.12 s | unknown (fs-plate, fs-feec not read) |
| Warp basis | F/aerowarp.rs:92-104 | linear root→tip; clα 2π | VLM `StripSpec::twist_rad` (fs-wing nonlinear.rs:65) |
| Warp and lever clamps | F/simloop.rs:1020, :1001, :1016 | ±0.148 rad; ±220 N | travel limit |
| Pilot gains | F/pilot.rs:79-90, :95-96, :100-102, :125-127 | k_θ 1.6/2.4/1.0/0.55; k_q 1.2/1.8/0.8/0.25; 1200; 110; 0.5; 0.3; 12/18/6 ticks; 0.08 s; remnant 1.5 N, 0.002 rad | none (fs-control not read) |
| Perception cues | F/perception.rs:62-82 | delays 18/10/6 ticks; τ 0.06/0.04/0.08 s; remnant 0.002/0.004/0.02 | none |
| Fixed-control hold law | F/simloop.rs:998-999; F/equilibrate.rs:167-168 | 3000 N/rad, 180 N·s/rad | unknown |
| **Canard hinge moment** | F/simloop.rs:1022 | **0.0** | `fs_wing::hinge::hinge_load` (fs-wing hinge.rs:100) |
| Canard mechanism | F/canardmech.rs:63-73 | I 6.0; lever 0.35; Coulomb 2.0; viscous 0.8; reg 0.02; stop ±30°; k 4000; c 80; axis 40% c | fs-mbd articulated + fs-contact (used in F/partitioned/, not wired) |
| Gust spectrum | F/simloop.rs:347-349 | 8 modes; σ 0.35+0.05i; τ 1.2+0.5i s | fs-atmo Mann `FixedStepMannField`, `FlatSiteLogLaw` (already behind `init_with_spatial_wind`) |
| Gust coupling | F/simloop.rs:973, :1038-1042 | Σa·0.12/(1+i), as Δα | same |
| Airspeed floor, α clamp | F/simloop.rs:979, :1044 | 0.1 m/s; ±0.55 rad | fs-airfoil domain |
| ω and q clamps | F/simloop/spatial_wind.rs:781-782 | [10.5, 119.5]; ±2.9 | fs-airscrew domain |
| Scenario | F/simloop.rs:198-207 | ρ 1.294, 11 m/s, 18.3 m, 2400 ticks | `fs_atmo::DEC17_AIR` (fs-atmo lib.rs:354); `GasState::try_new_moist_air` (W/engine.rs) |
| Rail height, friction | F/simloop.rs:79, :76 | 2.4 m; μ 0.05 | fs-contact / fs-tribo |
| Rail release | F/simloop.rs:1076-1081 | tick-start upward load ≥ m·g | unilateral contact: `FlyerRailSkidContactComponent` (W/system.rs:1112) |
| Rail motion, rail end | F/simloop/spatial_wind.rs:1084-1094 | Euler, no-reverse clamp; x > rail → terminal | fs-system midpoint |
| Landing | F/simloop.rs:1156-1158 | h ≤ 0 → `GroundContact` | `F/contact.rs:34`; fs-contact |
| Gravity strip | F/aircraft.rs:958-962; F/simloop/motion.rs:112-130 | level-flight gravity added, then removed | fs-mbd `RigidBody` (W/system.rs:1510) |
| Section closure | F/sections.rs:27-30 | blend 0.30–0.45 rad | fs-airfoil tables (data-blocked, :10-13) |
| Design constants | F/aircraft.rs:173-176, :180-190 | camber 0.05; cd0 0.015; e 0.7; CG [−0.594, 0, −0.6]; disk centres | e from a resolved wake (fs-vpm) |
| Rotor table, panels | F/aircraft.rs:117-152, :196-197, :556 | R 1.2954; 6 stations; 8×2 and 4×1 | geometry input; numerical choice |
| Engine rating | fs-airscrew/src/drive.rs:143-151 | 8948 W, 1025 rpm, 23:8, η 1.0, drag 0 | unknown |
| BEMT section law | fs-airscrew/src/lib.rs:217-225, :269, :275 | cd0 0.012+0.8α²; blend at 0.25 rad | fs-airfoil |
| Coupling solver | F/propcoupling.rs:77-82 | ω₀ 0.5; clamp 0.10–0.80; cap 12; tol 5e-3 | fs-solver; fs-system Newton |
| Trim, preroll | F/simloop.rs:358-360; F/aircraft.rs:48 | 960 ticks; start [13.0, 0.06, 0.1, 45]; 40 iterations | numerical |
| Parasite ledger | F/dragledger.rs:127-175 | 7 components, hand area/Cd | unknown |
| Assist, catapult | F/assist.rs:38-43; F/simloop.rs:95-98 | 1.5, 2.0, 0.3; 2073 N over 14.6 m | aid; unknown |
| 6-DOF closure | W/system.rs:756, :766-771, :777-788, :809-815, :834-852 | k_q 0.088; k_t 0.34; drag 3.8/6.0/52.0; rot. damping 45/22/55; side 5.2 m²·1.15; yaw 0.06; weathercock 0.025 | VLM with a sideslip surface |
| 6-DOF card | W/system.rs:355-380 | Izz 1040; rail k 60 000, c 3500; sand k 35 000, c 4500, μ 0.55 | fs-material (not read) |

**Could come from an existing general owner:**
- 6-DOF body and composition: `fs_mbd::component::RigidBody` with `fs_system::System`, already assembled at `W/system.rs:1505-1541`.
- VLM on rudder and wing warp, and hinge moment: `fs_wing::nonlinear`, `fs_wing::hinge::hinge_load`.
- Ground effect: `fs_wing::images::CertifiedGround`.
- Added mass: `F/addedmass.rs:237` and `F/addedmass/hinged.rs:228`.
- Contact: `F/contact.rs`, fs-contact, and `FlyerRailSkidContactComponent`.
- Gusts and air: the fs-atmo Mann field and `GasState`.
- Inertia: `FlyerDesign::mass_build_up`.

**No general owner seen:** engine rating, pilot and perception gains, warp compliance, the parasite ledger, sand and rail numbers, the −42 N·m/rad induced-yaw bundle, and the 0.06 yaw damping.