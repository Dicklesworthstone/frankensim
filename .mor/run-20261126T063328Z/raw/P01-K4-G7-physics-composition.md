RESULT_STATUS: MATERIAL_INCREMENT

## WHAT I CHECKED

Path aliases: `W` = `crates/fs-flyer-wasm/src/system.rs`; `A` = `crates/fs-flyer/src/aircraft.rs`; `P`, `S`, `I` = `crates/fs-flyer/src/spine/rotors/propulsion{.rs,/surfaces.rs,/incident.rs}`; `N` = `crates/fs-wing/src/nonlinear.rs`; `§` = `crates/fs-wing/src/nonlinear/section.rs`; `T` = `crates/fs-flyer/tests/native_surface_wrench.rs`; `PC` = `crates/fs-ports/src/component.rs`.

- Read in full: `W`, `fs-wing/src/{lib,nonlinear,wrench,hinge,images}.rs`, `§`, `fs-flyer/src/{aircraft,aerowarp,lateral,canardmech}.rs`, `lateral/gust.rs`, `fs-airscrew/src/drive.rs`, `T`.
- Read in part: `sections.rs:1-300`, `contact.rs` and `rail.rs` heads, `freecontrol.rs:1-140`, `partitioned/articulated(.rs)` and `articulated/aerodynamics.rs` heads, `PC:1425-1760`, `fs-flyer/src/lib.rs:56-300,626-720`, `propulsion.rs`, `propcoupling.rs`, `data/wright-flyer/flyer-reference.json`, the kernel audit, `FlyerPhysicsAudit.md`.
- Greps: kernel-path names in `fs-flyer-wasm/tests` (only `SimLoop` hits), `hinge_load*` callers, `solve_nonlinear_with_panel_incident` callers, warp travel 0.148.
- Not inspected: fs-atmo, fs-dcontact, fs-tribo, `dragledger/spatial.rs`, kernel Newton accounting.
- Nothing was executed. No cost or test outcome was observed; E034 is still pending.

## CANDIDATE CLAIMS

**P01-1 · observation · `StripSpec::twist_rad` can carry wing warp without changing the influence operator.**
- Evidence: `geometry_hash` covers panel corners, normal, width and freestream only (N:138-150). Twist is read only by the section closure (N:649, N:800) and must be finite (N:424). `LiftingSurfaces` already adds a control as twist, "a polar control, not panel articulation" (S:22-23, S:153-172).
- Sign and distribution: `basis = -y_frac`, positive on the left half, "+δw = +roll = right wing down", linear root to tip, 16 strips as two planes of 8 (aerowarp.rs:92-104). This is `layout`'s wing strip order (A:583-592). Loaded twist is at :193.
- Both planes: yes in the model. The repo's patent transcript says the cables "twist the upper and lower wings simultaneously" (`data/wright-flyer/patent/us-821393-transcript.md:43`).
- Inference: the operator, its condition estimate and its LU are unchanged; only the Picard fixed point moves.
- Alternative check: the stale-operator hint says warp "changed it" (N:386). Against the hash payload that is stale wording. Otherwise NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Resolution: a solve with warp twist returns the same `condition_est` and converges. Reversed if `nonlinear-did-not-converge` appears with twist but not without.
- Materiality: high; roll control becomes computable with no fs-wing change. Uncertainty: the sign chain is read, not run.

**P01-2 · observation · the owner for 3-D flow and vertical surfaces is `GearedPropulsion` + `LiftingSurfaces`, not `force_buildup`.**
- `force_buildup_impl` refuses `SurfaceId::Vertical` via `PlaneCirculatoryLoads::add` (A:284, A:876).
- It takes a planar freestream (A:780-784), adds only pitch-rate velocity (A:809-810) and keeps only `m_y` (A:885, A:927).
- The kernel component reads only `force_n[0]`, `force_n[2]` and `moment_y_nm` (W:803-805).
- Call path: `GearedPropulsion::new_spatial(design, &assembly, mounts).with_lifting_surfaces(&LiftingSurfaces::new(panels, strips, properties, groups))?.evaluate(&state, inputs, &wind_world, warm)` (P:258, P:335-341, S:62, S:302).
- Every strip and disk receives `R⁻¹(V − wind) + ω × arm` (I:80-91, P:320-324).
- The coupled solve is `spatial::coupled_step_with_section_frames` (P:489), which calls `solve_nonlinear_with_section_frames` (propcoupling.rs:529).
- Moments accumulate about the CG (P:689). Shaft torque is a separate port (P:783). Drag groups stop a vertical surface's drag cancelling (S:31-41).
- Admission: sideslip of any size while each strip's chordwise flow is positive (§:145-157); p, q, r at every strip, with both chord rows sharing one sample (P:635).
- Per-panel velocities exist only in `solve_nonlinear_with_panel_incident` (N:339), used by the articulated lane (`partitioned/articulated/aerodynamics.rs:253-260`), not by `GearedPropulsion`.
- What `T` proves: one 6-strip × 2-row surface, `velocity [12.0, 2.3, 0.7]`, `omega [0.015, -0.01, 0.02]`, cant 0.65 and π/2. Force matches an independent quadrature to 3e-8 N and moment to 6e-8 N·m, with "vertical sideforce must oppose positive lateral flow" (T:122-123, T:351-373). It also proves rotation objectivity (T:409) and ownership refusals (T:459).
- Limits of that proof: its oracle reuses the solver's accepted `gamma` and strip velocities, so it validates load assembly, not circulation physics. It is not the Flyer layout.
- No owner read computes differential induced drag (S:31-41; lateral/gust.rs:7-9) or noncirculatory rate terms (A:26-27; hinge.rs:5-10).
- Alternative check: NONE_IDENTIFIED_AFTER_BOUNDED_CHECK (callers of `hinge_load*`, the framed and panel-incident entries, `force_buildup`).
- Resolution: a Flyer-layout solve with sideslip converges with the signs above. Reversed if vertical panels push Picard to its 600 cap (N:43).
- Materiality: high. Uncertainty: nothing run.

**P01-3 · deductive · the kernel's lateral formulas disagree with their declared owners.**
- Roll control: kernel `q·S·b·5.5·Θ/3` (W:834) against `LateralModel::wright_v1` with `arm_factor·0.5` (lateral.rs:162-163, :268-273) is 2×. The twist normalisation is the same (W:818-830; simloop.rs:1126-1130).
- Roll damping: kernel `b/4` (W:835-840) against reduced `0.25·b/4` (lateral.rs:276-281) is 4×.
- Yaw: weathercock `0.025·q·S·b·β` is 1206 N·m/rad at 76.8 Pa (W:52, W:852). The rudder term `66·(q/76.8)·δw` is 26.4 N·m/rad of rudder angle at the verified slaving 2.5 (W:58, W:845-846; `flyer-reference.json:191`). One surface's lift × arm must give both derivatives: ratio 45.7. No other weathercock source exists, because the legacy parasite ledger is one isotropic line (A:193; dragledger.rs:196-250).
- Sideforce: `5.2 m² × 1.15` (W:814-815) is 3.7× the ledger's 1.61 m² (dragledger.rs:127-175), which the framed owner already supplies under sideslip.
- Engine-off: below 10.8 rad/s propeller speed the whole load model becomes the fixed closure, which has no canard term (W:769, W:774-790).
- Alternative check: the factors could be deliberate. No comment says so (W:57-58, W:322). Reversed by any record sourcing them.
- Materiality: high (E001 rule 2). Uncertainty: arithmetic from source; not measured.

**P01-4 · observation · classification of hand-set numbers, and what `.13.3` still finds.**
- Sourced in the repo: warp travel ±0.148 rad (pilot.rs:88); rudder slaving 2.5 and area 1.86 m² (dossier; verified and tunable-with-provenance); engine rating (drive.rs `wright_reference`); mass, rail length, headwind (W:353-376).
- Declared Estimated in card docs: Ixx, Izz, propeller inertia, rail and sand stiffness, damping, μ, v_reg (W:270-337).
- Numerical policy: blend edges (W:766-772), each inside the `force_buildup` refusal domain (A:751-759); Picard cap and tolerance (N:43-49); Newton config (W:1636-1638).
- Unsourced and outside the card: −42, 66, 5.2 × 1.15, 0.06, 0.025, closure 3.8/6.0/52.0, 0.34, 0.088, 45/22/55 (W:57-58, :756, :777-788, :814-815, :850-852). Also the guideway 4000 N·s/m (W:1329) and rail-drop curvature 6 /m (W:55, W:1100-1103).
- Whether each was fitted to an outcome is not recorded. Rule 2 requires naming them as fitted with their source.
- One has target language: warp compliance "set for ~0.78 cruise effectiveness" (aerowarp.rs:86).
- Still in the kernel path:
  - control clamps (W:723-724; `lib.rs:850-852`) with zero slew; the declared 0.12 s warp lag (aerowarp.rs:106) is never applied;
  - silent fallbacks: warp refusal becomes zero twist (W:829); drive refusal becomes zero torque and `.max(0.0)` (W:1611-1613), although drive.rs:43-44 says negative torque is never clipped; trim failure becomes constants (W:349);
  - a dissipation floor with zero numerical loss (W:927-930, :971, :1367);
  - the `rail_released` latch (W:1340-1343);
  - a fictitious surface curving down past the rail end that carries the truck up to 1 m further (W:1100-1103);
  - contact declared `Class::Smooth` with tanh friction (W:1151), not the non-smooth tier.
- Not found: terminate-on-contact, position clamps. The test pilot's clamp (W:2109, :2180-2182) is harness.

**P01-5 · design_option · Step A: point the kernel component's lattice call at the framed owner on the registered four-plane layout.**
- Need: sideslip, three rates, vertical panels, a full wrench.
- Mechanism: the path in P01-2, with the layout built in the component.
- Constraints: it refuses stopped props (P:579-580) and CG airspeed ≤ 1 m/s (P:603), so the low-speed closure stays and must be named. Spatial wash replaces legacy wash, so longitudinal numbers move. `wright_openloop_v1()` carries `CANDIDATE_A` (A:195), whose schedule "stalls just above tol (measured 1.23e-3 at the Dec-17 rail state)" (propcoupling.rs:59, :71), while `T` selects B (T:76-81).
- Breakpoints: `PropAirframeCouplingDidNotConverge`, `incident-flow-invalid`, ledger thresholds (W:2014, :2073, :2145, :2237), cost per step.
- Prototype: a unit test evaluating both owners at trim with zero sideslip and rates, printing lift, drag, thrust, My, Newton iterations and wall time.
- Promotion: five kernel tests pass unchanged; cost recorded.
- Retirement: A refuses on the rail and B is not adopted as named policy.

**P01-6 · design_option · Step B: warp as per-strip loaded twist on both wing planes; delete `l_warp` and `l_damp`.**
- Need: roll control and roll damping computed. Mechanism: P01-1.
- Constraints: `controlled_strips` has one scalar control (S:153), so strips are rebuilt per step or given a per-strip channel. Noncirculatory roll damping stays absent (A:26-27).
- Breakpoints: roll sign; the `phi > 0.01` threshold at 0.5 s (W:2055), with a control moment about half of today's [INFERENCE]; Picard cap.
- Prototype: at trim with δw = 0.08 and p = ±0.05 rad/s, print lattice roll moment against the deleted formulas.
- Promotion: sign right, ledger closed, W:2055-2068 pass.
- Retirement: `nonlinear-did-not-converge` with twist, or the pinned threshold fails.

**P01-7 · design_option · Step C: rudder as `SurfaceId::Vertical` panels with twist 2.5·δw, 2.756 m aft of the CG (F/lib.rs:220-225, :676-680); delete `n_rudder`, `n_weathercock`, `n_damp`, `fy`; keep −42, named as declared.**
- Need: sideforce, weathercock and yaw damping computed.
- Constraints: vertical position and spacing of the twin surfaces are not registered; moment authority grows tens of times [INFERENCE].
- Breakpoints: the 1901/1903 yaw signs (W:2061-2068); yaw divergence; Picard cap.
- Prototype: β = ±0.05, r = ±0.05, δw = ±0.08; print N_β, N_r, N_δw.
- Promotion: sideforce opposes v, N_β > 0, N_r < 0, both yaw signs hold.
- Retirement: yaw divergence or ledger failure.

**P01-8 · design_option · Step E (optional): one-degree-of-freedom canard hinge Component.**
- Need: replace the ±0.55 clamp and zero-order slew with stops, friction, inertia and a lever-force input.
- Mechanism: `hinge_load_with_incident` (hinge.rs:131) on `coupled.gamma` and strip velocities, plus `CanardMechanism::step` (canardmech.rs:172-262, :63-73).
- Ports: rotational EffortIn (torque in, mean rate out; the `engine_drive` pattern W:661-666); `SignalIn` lever force; `SignalOut` δ joined by `SystemBuilder::signal` (`fs-system/src/system.rs:1511`; PC:830); `heat`.
- State: `MechState`. Energy: ½Iδ̇² plus stop-spring potential computed by the component; discretisation error as signed `numerical_loss_j` (PC:1459-1461); the aero side debits M·δ̇.
- Constraints: one chord row on the canard fixes the pressure arm (A:556). The hinge axis is 40% in the mechanism (canardmech.rs:72) and 37.5% in the registry (F/lib.rs:673). The stop spring switches class (PC:1431-1444). The articulated lane claims no exact finite-step conservation (`partitioned/articulated.rs:8-11`).
- Prototype: `check_component`, then a constant-M step that closes energy within tolerance.
- Promotion: lattice hinge moment is restoring at the admitted axis band and kernel tests still close the ledger.
- Retirement: Newton iterations per step exceed the budget measured in A.

**P01-9 · question · which record owns the rudder's vertical position and twin-surface spacing?**
- Cheapest step: grep the dossier. If absent, register Estimated geometry in `FlyerDynamicCard`.

**P01-10 · question · does `CANDIDATE_A` converge along the kernel path's Dec-17 rail run, and what does one step cost?**
- Cheapest step: read E034 and print `StepReport` iterations and wall time in the existing tests.

**P01-11 · recommendation · order A → B → C, with E only if A's measured cost leaves budget.**
- Supporting beliefs: owners exist with pinned tests (P01-2); the fixed formulas are inconsistent with their own owners (P01-3); E001 rule 2 and loss item 1.
- Attributed values: general, real blocks (E029); a narrower real release is preferred (A4).
- Cost: no fs-wing change; fs-flyer unchanged unless a per-strip channel is added. The kernel path has no digest pins: its five unit tests assert signs, inequalities and ledger closure (W:1932-2239), and `fs-flyer-wasm/tests` exercise only `SimLoop` (engine_battery.rs:8).
- Reversibility: each step deletes constants in one file.
- Alternatives: keep the fixed tier and ship the page on the current kernel path, acceptable only with every constant named as fitted. An unpowered lattice needs a new fs-flyer entry, because `additional_wrench` is `pub(super)` (S:175).
- Alternative check: the competent null was examined and rejected on P01-2 and P01-3. Its defeater stands: if step cost breaks real time on wasm (U1), narrow to labelling.
- Reversal conditions: any step's retirement threshold; the kernel stops compiling (U6).
- Acceptance test, after each step:
  1. the five kernel unit tests pass with unchanged thresholds;
  2. `system.rs` no longer holds 66, 5.2, 1.15, 0.06, 0.025 or 45/22/55 outside fields documented as declared or fitted with source, and −42 only in one such field;
  3. new sign tests pass (roll opposes p, sideforce opposes v, rudder N_β > 0);
  4. native cost per step is printed and is at most 1.25× the pre-step figure (a proposed threshold, a value judgement).

## NEW EVIDENCE

- P:258, :320-324, :335-341, :489, :579-580, :603-604, :622, :635, :689, :783; S:22-23, :31-41, :62, :153, :175, :250, :302; I:80-91.
- T:76-81, :122-123, :351-373, :409, :459.
- N:138-150, :339, :386, :424, :649, :800; §:145-157; hinge.rs:131.
- A:193, :284, :556, :583-592, :780-784, :809-810, :876, :885, :924; propcoupling.rs:59, :71, :77, :529.
- F/lib.rs:220-225, :673-674, :676-680; lateral.rs:162-163, :268-281, :343-349; aerowarp.rs:86, :92-106, :193; canardmech.rs:63-73, :172-262; dragledger.rs:127-175, :196-250; pilot.rs:88; drive.rs:43-44.
- `data/wright-flyer/flyer-reference.json:191`; `data/wright-flyer/patent/us-821393-transcript.md:43`.
- W:52-59, :349, :723-724, :766-772, :774-790, :803-805, :814-815, :818-830, :834-852, :855, :927-930, :971, :1100-1103, :1151, :1329, :1340-1343, :1367, :1611-1613, :1636-1638; `fs-flyer-wasm/src/lib.rs:850-852`.
- PC:830, :1431-1444, :1454-1481, :1537, :1637, :1706; `fs-system/src/system.rs:1511`.
- `partitioned/articulated.rs:8-11`; `partitioned/articulated/aerodynamics.rs:253-260`.