RESULT_STATUS: MATERIAL_INCREMENT

## WHAT I CHECKED

Static reads and greps only; nothing executed. Kernel: `crates/fs-flyer-wasm/src/system.rs` (all), `lib.rs:440-903`; `crates/fs-system/src/system.rs:196-345, 570-640, 1985-2065, 3430-3660, 3857-4000, 4216-4548, 4640-4830`, `system/modes.rs:1-78`, `diagnostics.rs:55-153`; `crates/fs-mbd/src/component.rs:284-319`; `crates/fs-flyer/src/aircraft.rs:612-1000`, `aerowarp.rs:155-249`, `simloop.rs:990-1046`; `crates/fs-airscrew/src/drive.rs:139-218`; flyer `Cargo.toml`, `Cargo.lock:2059-2093`. Page: `src/sim/{simWorker,simClient,snapshotView,resultsCard,captions}.ts`, `protocol.ts:159-213`, `transport/schedule.ts`, `gauges.ts`, `hud.ts`, `landingScore.ts`, `qos.ts`, `capability.ts`, `heroModel.ts`, `menu.ts`, `missions/flights.ts`, `airframe/applyPose.ts`, `main.ts:268-735`, `flyerScene.ts:640-763`, `wasm-pkg/fs_flyer_wasm.js:300-425`, `index.html`, `vite.config.ts`, `vercel.json`, `package.json`, `.gitignore`, `dist/index.html`, `dist/assets`. Pocket-watch `cloudflare/*`, `package.json`, `vite.config.ts`. Audits E022. Hand arithmetic on the closure formulas.

## CANDIDATE CLAIMS

**A8-1 · deductive · lift depends on engine state at any airspeed**
- Statement: throttle 0 in flight sends `w_om` to 0; the closure replaces the lattice and lift becomes `0.5·ρ·v·52·w`: about 0.45–0.74 kN at 13 m/s for α 0.08–0.13 rad, against 3.34 kN of weight.
- Scope: kernel path; this session.
- Evidence: E004; `system.rs:1608`, `:899-903`, `:769-772`, `:872-873`, `:779`; `aircraft.rs:757`.
- Inference: ω falls through 12.5→10.8 rad/s; the closure has no lattice lift.
- Assumptions: finite ω_trim; no other lift source.
- Alternative check: NONE_IDENTIFIED_AFTER_BOUNDED_CHECK (`propose` read whole).
- Resolution: `airborne_trim_cruise(true)`, throttle 0, 60 Hz, 6 s, log `lift_n`. Above 2.5 kN refutes; below 0.8 kN confirms.
- Materiality: high, loss (1); one input away if the UI has a throttle.
- Uncertainty: α_trim unobserved.

**A8-2 · deductive · past the α band controls and lateral loads are dead; the flag mislabels blends**
- Statement: at |α| ≥ 0.54 rad `w_a` = 0 at any speed and the closure ignores canard and warp. From 0.45 to 0.54 rad lift is a mix whose closure part has about a fifth of the lattice slope. `used_weissinger_bemt` is true for any blend weight above 1e-12.
- Scope: kernel path.
- Evidence: `system.rs:768`, `:775-792`, `:870-882`, `:1428-1482`.
- Inference: a stall or hard pull ends control authority; a "lattice" tile shows closure-dominated numbers.
- Assumptions: CLα ≈ 5 for the ratio.
- Alternative check: the lattice admits |α| < 0.6 (`aircraft.rs:753`), so `fs-flyer` does not force the cut. NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Resolution: trim cruise, δc +0.55 for 4 s at 60 Hz then −0.55; no pitch answer once |α| ≥ 0.54 confirms.
- Materiality: high (U3).
- Uncertainty: departure α unobserved.

**A8-3 · observation · threshold ledger** (`system.rs`)

| Lines | Threshold | Class |
|---|---|---|
| `:724`, `lib.rs:851` | warp ±0.148 rad | physical travel limit (`pilot.rs:88`) |
| `:723`, `lib.rs:850` | canard ±0.55 rad | numerical: 1.5° past the ±30° stop (`canardmech.rs:69`) |
| `:766-767`, `:771` | v_xz 1.6–2.4, u 0.6–1.4 m/s; \|q\| 2.0–2.7 rad/s | numerical |
| `:768`, `:769-770` | α 0.45–0.54 rad; ω 10.8–12.5 and 114–118 rad/s | numerical (A8-1, A8-2) |
| `:775-792` | 3.8/6.0/52.0, 0.34, 0.088, 45/22/55 | put in; name on card |
| `:814-853` | 5.2·1.15, 5.5, −42, 66, 0.06, 0.025 | fitted, documented (E022) |
| `:1340-1343` | release at 2 cm clear or x > L+1 m; one-way | modelling switch |
| `:55`, `:1097-1102` | rail drops 3 m per m² past the end | put in: fictitious ramp |
| `:373`, `:1329`, `:839`, `:851` | friction 0.05 m/s; guideway 4000; 1 m/s floor | numerical; no static friction, so creep ≈ 0.05·atanh(F/μN) |
| `:752` to `:1612` shaft | ω ≥ 0, torque ≥ 0 | declared one-way law (`drive.rs:178`) |
| `:930`, `:1367`, `:1245`, `:1321` | dissipation and normal force ≥ 0 | numerical; physical |
| `:346-350` | trim fallback | silent fixed fallback |
| `:1151` | contact `Class::Smooth` | bead wants the non-smooth tier (audit `:227`) |

- Scope and horizon: kernel path as committed.
- Inference: three of these are physical; the rest must be named on the page.
- Assumptions: none.
- Alternative check: each line read in source. NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Resolution (creep row): `skid_landing_sandbox(6, 0.15)` to rest, then wind −12 m/s for 60 s; log `pos_world_m[0]`.
- Materiality: medium.
- Uncertainty: drag on parked skids not computed.

**A8-4 · observation with one hypothesis · rail switch, rest state, Dec-17 test**
- Statement: `rail_released` sets when all four truck points end a step ≥ 2 cm clear, and resets only via a new aircraft. At rest in the 27 mph headwind the lattice runs from step 1 and lift ≈ mg(12.07/V_trim)², so liftoff is kite-like if V_trim is within 1–2 m/s of 12.07 [HYPOTHESIS]. The Dec-17 test passes on lift, climb after the rail end, or settling on skids, under a hand-set damper that acts only after release.
- Scope: `kitty_hawk_dec17_1903()`.
- Evidence: E004, E012; `system.rs:1340-1343`, `:385-387`, `:2177-2183`, `:2223-2235`; `KernelAndBeadsAudit.md:229`.
- Inference: a green test is not the bead's emergence test.
- Assumptions: V_trim unobserved.
- Alternative check: `x_end > 18 m` forces a full roll only when nothing lifts. NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Resolution: read E034's `x_lo`, `t_lo`, `rail_exit_Vair`, `shortfall`.
- Materiality: high (U2).
- Uncertainty: hypothesis untested.

**A8-5 · deductive · `advance` on a refused or shortened step**
- Statement: on the first refusal `advance(dt, n)` returns a bare error string with no snapshot; earlier steps stay published and the refusing step changes nothing. A step `System` shortens is taken silently, so `time_s` can sit below n·dt with no flag.
- Scope: `lib.rs:860-873`.
- Evidence: E005; `system.rs:1683-1712`; `fs-system/src/system.rs:582-594`, `:4640-4650`, `:4715-4724`.
- Inference: the page shows a stale frame, or freezes on jargon via `refuseStep` (`simWorker.ts:62-68`); a tick clock runs ahead.
- Assumptions: none.
- Alternative check: single code path. NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Resolution: `advance(0.05, 40)` across a skid impact; on error read `snapshot_json().steps`; assert `time_s == n·dt`.
- Materiality: medium.
- Uncertainty: refusals on a human-flown path untested.

**A8-6 · deductive · cost structure**
- Statement: each Newton iteration re-differences every unknown input with one perturbed `propose`; the Flyer components have no tangent and call a cold `force_buildup`. A step costs at least 7 lattice solves per iteration, against 2 per SimLoop tick: at 60 Hz and 3 iterations about 1260 solves/s against 240. `advance` drops `iterations`.
- Scope: lattice regime.
- Evidence: E016, E019; `fs-system/src/system.rs:2014-2027`, `:4223-4366`, `:3460-3537`, `:2285`; `system/modes.rs:27-48`; `diagnostics.rs:103-111`; `system.rs:686-975`, `:797`.
- Inference: as stated.
- Assumptions: 12 unknown columns.
- Alternative check: default policy `Auto` selects `InterfaceNewton`, not fixed point. NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Resolution: native `step_diagnosed` (`fs-system/src/system.rs:3151`) at 1/40 and 1/60 s; 3 or fewer evaluations per step refutes.
- Materiality: high (S2, U1).
- Uncertainty: wall time unmeasured.

**A8-7 · observation · page values with no engine source after the move**
- Statement: tick clocks over 120 (`snapshotView.ts:185`, `resultsCard.ts:114`, `simClient.ts:23`, `captions.ts:72`); "[Verified] Rail run: 60 ft launch rail" on the first snapshot (`captions.ts:63-64`); SimLoop terminal words (`snapshotView.ts:192-210`, `landingScore.ts:58`); "REPLAY IDENTICAL — digest" (`main.ts:384`) with no kernel digest; a now-false origin table (`menu.ts:132-175`) and an 11 m/s Dec-17 wind (`protocol.ts:177`) against the card's 12.07 (`system.rs:359`); unsourced redlines (`gauges.ts:139,153`); warp drawn at 5 % (`applyPose.ts:18-19`) and the rudder at 0 while `n_rudder` acts (`snapshotView.ts:155`, `system.rs:845-849`). The snapshot carries no wind, applied controls or force vector (`system.rs:1428-1482`).
- Scope: current page.
- Evidence: E007, E008, E013.
- Inference: each is a number, label or vector the engine did not produce.
- Assumptions: these modules are kept.
- Alternative check: labelled items (ILLUSTRATION, APPROX) comply. NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Resolution: after the move, grep the bundle for `/120`, `Verified`, `CERTIFIED`.
- Materiality: high (S1, RC0b).
- Uncertainty: depends on what survives.

**A8-8 · observation · base path, MIME, isolation**
- Statement: `src/` and `index.html` hold three root-relative URLs: `heroModel.ts:42`, `:45`, `index.html:459`. Vite rewrote the third in the current build (`dist/index.html:8`) and bakes the base into worker and wasm URLs (`dist/assets/index-n9xNZ4g4.js:4912`). Only `?hero=1` breaks, and silently (`heroModel.ts:28-30`). The glue falls back to `WebAssembly.instantiate` with a warning when the MIME is wrong (`fs_flyer_wasm.js:340-360`). The chronometer's `_headers:1-2` sets no COOP/COEP, so every visitor would run the postMessage path under a permanent "compatibility mode" warning (`simClient.ts:254-266`, `capability.ts:34-37`).
- Scope: `--base /wright-flyer/`, assets Worker.
- Evidence: E010, E011.
- Inference: the page works without both headers.
- Assumptions: assets stay same-origin.
- Alternative check: grep for `/`-strings, `new URL`, `fetch(` found no others. NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Resolution: build, grep output for `"/draco/`; `curl -sI` the wasm and the document.
- Materiality: low to medium.
- Uncertainty: Cloudflare's MIME default unobserved.

**A8-9 · observation · stale pkg fails silently; recipe needs two edits**
- Statement: `void handleInit(msg)` (`simWorker.ts:335-336`) awaits the import uncaught (`:64-68`); a pkg missing an export throws there and nothing is posted, and in human mode no watchdog fires (`main.ts:693-707`). [INFERENCE] Consistent with E024. The lock pins wasm-bindgen 0.2.127 (`Cargo.lock:2087-2088`) against CLI 0.2.128 (deploy audit §6); `npm run wasm` uses wasm-pack and bare cargo (`package.json:12`), not `lbuild` (E021).
- Scope: build and boot.
- Evidence: E024, E030; `apps/pocket-watch/package.json:15`.
- Inference: the chronometer's bindgen step needs equal versions [INFERENCE].
- Assumptions: worker rejections do not reach the parent `error` event.
- Alternative check: Vite fails loudly only when the pkg is absent (`.gitignore:3`). NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Resolution: load `/?sim=1` with the stale pkg; hook `unhandledrejection`; run `wasm-bindgen --version`.
- Materiality: high (loss 2).
- Uncertainty: E024's cause inferred.

**A8-10 · recommendation · fail loudly in the worker**
- Statement: after import, assert the kernel class exists and post a typed `worker` refusal otherwise; catch `handleInit` and `unhandledrejection`.
- Supporting beliefs: A8-9. Attributed values: E029; loss (2).
- Cost: about 15 lines. Reversible: yes. Alternatives: commit the pkg as the chronometer does (E022).
- Reversal: drop once the pkg is committed and typed.
- Acceptance test: a stale pkg shows a "wasm package stale" banner within 1 s.

**A8-11 · recommendation · gate the deploy on kernel content**
- Statement: hash `crates/{fs-system,fs-ports,fs-mbd,fs-wing,fs-flyer,fs-flyer-wasm}/src` and the flyer `Cargo.lock` before the wasm build and after the tests; deploy only if equal; cite both in the commit message (E001 rule 3).
- Supporting beliefs: F7, E017, E027, U6. Attributed values: E001.
- Cost: two commands. Reversible: yes. Alternatives: a shared Agent Mail reservation (advisory).
- Reversal: drop when the kernel is quiet.
- Acceptance test: deploy log shows equal hashes.

**A8-12 · design option · widen the snapshot**
- Need: blend weight, wind, applied controls, accepted dt, iterations (A8-1, A8-2, A8-5, A8-7).
- Mechanism: add them to `snapshot_json`; return `steps_done` with an `advance` error.
- Constraints: no physics change.
- Breakpoints: `lib.rs:868-871`; tests reading `used_weissinger_bemt`.
- Cheapest prototype: a native test printing them for the A8-1 and A8-2 cases.
- Promotion threshold: a tile can say "closure" or "blend" from the number alone.
- Retirement threshold: drop the weight field if the closure goes.

## NEW EVIDENCE

Not indexed in `MOR_CASE.md`:
- `crates/fs-system/src/system.rs:582-594, 1985-2065, 2285, 3151, 3430-3660, 3857-4000, 4216-4548, 4640-4830`
- `crates/fs-system/src/system/modes.rs:27-48`
- `crates/fs-system/src/diagnostics.rs:84-153`
- `crates/fs-mbd/src/component.rs:318-319`
- `crates/fs-airscrew/src/drive.rs:139-218`
- `crates/fs-flyer/src/aerowarp.rs:155-249`
- `crates/fs-flyer-wasm/src/lib.rs:785-877`
- `crates/fs-flyer-wasm/Cargo.toml:37-42`
- `crates/fs-flyer-wasm/Cargo.lock:2087-2088`
- `apps/wright-flyer/src/sim/{simWorker,simClient,captions,snapshotView,resultsCard}.ts`
- `apps/wright-flyer/src/protocol.ts:159-213`, `transport/schedule.ts`
- `apps/wright-flyer/src/{gauges,hud,landingScore,qos,capability,heroModel,menu}.ts`
- `apps/wright-flyer/src/missions/flights.ts`, `airframe/applyPose.ts`
- `apps/wright-flyer/src/wasm-pkg/fs_flyer_wasm.js:300-425`
- `apps/wright-flyer/.gitignore`
- `apps/wright-flyer/dist/index.html:8`
- `apps/wright-flyer/dist/assets/index-n9xNZ4g4.js:4912`
- `apps/pocket-watch/vite.config.ts`

## NULL OR BLOCKED RESULT

Boundaries that hold after analysis:
- **No SharedArrayBuffer.** The transport falls back and works (A8-8).
- **Background tab.** Catch-up is bounded at 3 ticks with re-anchoring (`schedule.ts:27-75`). This holds if the page calls `advance(dt, 1)` per tick and clocks read `time_s`. The slowed rate is unlabelled.
- **Large sideslip.** The lattice never sees it (`system.rs:797` takes `v_xz` and α); lateral loads are the documented formulas.
- **Warp fallback** `Err(_) => 0.0` (`system.rs:829`). Unreachable: `w_v` implies `v_xz` > 1.6 so `q_dyn` > 0, and 0.148 < π/4 (`aerowarp.rs:162-181`).
- **`state-invalid`** (`aircraft.rs:764`). Unreachable through the bands: every band edge sits inside the guard.
- **Shaft-drive fallback** (`system.rs:1613`). Unreachable: inputs are clamped and finite.
- **Second-Law refusal.** Hand-sampled closure cases were dissipative; not exhaustively searched.

Missing evidence: E034's printed line, and one timed native and wasm step. Cheapest step: run the checks in A8-1 and A8-6.