**Method note.** This agent has no shell tool, so `br`/`bv` could not be run. Part (b) was read directly from `.beads/beads.db` and `.beads/issues.jsonl` (export time 2026-11-26T06:02:43Z), and the cycle check is a proxy, not `bv` output.

## Headline findings

- **A kernel-based 6-DOF Flyer already exists and the browser app does not use it.** `FlyerFlightSystem` (`crates/fs-flyer-wasm/src/system.rs:1486`) seals `fs_mbd::component::RigidBody`, `FlyerAeroPropulsionComponent` (`:625`) and `FlyerRailSkidContactComponent` (`:1112`) on `fs_system::System`; all three pass `check_component` (`:1839-1930`). The wasm wrapper is `FlyerDynamicAircraft` (`lib.rs:787`).
- **The app calls only `flyer_engine_init*` / `flyer_engine_step`** (`apps/wright-flyer/src/sim/engineFacade.ts:32-104`, `simWorker.ts:36-89`), which wrap `fs_flyer::simloop::SimLoop`, the path bead `.13.3` criticises.
- **The chronometer precedent is a hand-built graph, not an assembly file.** It is `SystemBuilder` code in the engine crate with six app-owned Components plus one reused `ModalStructure`.
- **Kernel step cost:** "21 to 160 times" hand-written code in measured cases (`crates/fs-system/CONTRACT.md:2962`). This is a real-time risk for a VLM+BEMT loop at 120 Hz.

## (a) Building blocks

### 1. `crates/fs-ports` — Component contract v0

- **Version:** `COMPONENT_CONTRACT_VERSION: u16 = 0` (`src/component.rs:97`). It may change until five kernel slices pass (`CONTRACT.md:81-84`).
- **Mandatory trait** `Component` (`component.rs:1537`):
  - Associated types `State: Clone` (owned by the system) and `Error`.
  - `ports() -> &[PortSpec]` (`:1544`), `class() -> Class` (`:1547`), `stored_energy_j(&State)` (`:1552`).
  - `propose(old, dt_s, inputs, new, outputs, cx) -> Result<Proposal, Error>` (`:1637`): pure, writes the whole candidate slot, polls `cx`.
  - `admit(old, new, &Receipt)` (`:1649`).
  - Defaulted: `stored_mass_kg` (`:1558`), `limit_dt_s` (`:1609`), `next_event_s` (`:1615`), `end_of_step` (`:1626`), snapshot codec `STATE_CHARTER`/`encode_state`/`decode_state`/`identity_words` (`:1665-1687`).
- **Receipt and proposal types:** `Receipt { stored_change_j, dissipated_j, numerical_loss_j, entropy_generated_j_per_k, energy_tolerance_j, residual, tolerance }` (`:1454`); `Proposal::{Step(Receipt), Shorten{dt_s}}` (`:1499`); `Class::{ExactLinear, Smooth, Monotone1d, NonSmooth}` (`:1431`).
- **Optional tiers:** `PortTangent` (jvp/vjp, `:1706`), `LoadLine` (`line_ports`, `line_ends`, `propose_on_line`, `:1760`), `StageResidual` (`:1841`). Each requires `Component`, pinned by three `compile_fail` doctests.
- **Port types:**
  - `PortSpec::power(id, kind, role, width)` (`:639`), plus `heat`, `heat_field`, `field_power`, `stream` (`:768`), `signal_in` (`:807`), `signal_out` (`:830`).
  - `PortRole::{EffortIn, FlowIn, SignalIn, SignalOut}` (`:366`).
  - `Carrier::{Power, Heat, Signal, Stream}` (`:101`).
  - `PortKind` has seven kinds, including `MechanicalForceVelocity` and `RotationalTorqueAngularVelocity` (`src/lib.rs:52`).
  - `PortLayout::new(&[PortSpec])` (`component.rs:1185`) fixes input/output vector order.
- **Conformance kit** (`src/component/conformance.rs`):

  | Check | Line |
  |---|---|
  | `check_component` | 124 |
  | `check_load_line` | 369 |
  | `check_port_tangent` | 613 |
  | `check_exact_linear` | 719 |
  | `check_time_reversal` | 943 |
  | `check_unit_rescaling` | 1196 |
  | `check_stage_residual` | 1399 |
  | `check_temporal_order` | 1711 |
  | `check_zero_alloc_propose` | 2010 |

- **What conformance requires** (`CONTRACT.md:301-370`):
  - Bitwise purity, including with a stale candidate slot.
  - An error when `cx` is pre-cancelled.
  - First law via `audit_step` (`component.rs:2922`): `sum(port energy in) = stored_change + numerical_loss` within the owner's tolerance.
- **No claim:** no whole-system passivity, stability or convergence; "a passing conformance check says a component keeps its own accounts; it says nothing about the accuracy of its physics" (`CONTRACT.md:92-99`, `:371`).

### 2. `crates/fs-system` — kernel

- **Builder** (`src/system.rs`): `SystemBuilder::new` (`:624`), then:
  - `add(name, component, state) -> NodeId` (`:658`), `add_with_tangent` (`:676`), `add_on_line` (`:708`).
  - `port(node, id) -> PortRef` (`:786`).
  - Connections: `common_effort` (`:1016`), `common_flow` (`:1040`), `bond` (`:1118`), `transformer` (`:1164`), `signal` (`:1506`), `heat_route`.
  - `boundary(port, BoundaryFn)` (`:1520`), `scheduled_boundary` (`:1536`), `seal() -> System` (`:1570`).
- **Coupled step:** `System::step(dt_max_s, &Cx) -> Result<StepReport, SystemError>` (`:4645`). It negotiates dt through `limit_dt_s`/events, Newton-solves looped interface inputs, audits, then publishes atomically.
- **Integrator options:**
  - The kernel integrates nothing; each Component's `propose` is its own step.
  - Newton settings: `set_config(SolveConfig{relative_tolerance, absolute_tolerance, max_iterations, max_shortenings, interface_energy_tolerance})` (`:182`, `:2974`).
  - Error control: `step_adaptive(dt_max, AdaptiveConfig, metric: FnMut(&Checkpoint,&Checkpoint,&Checkpoint)->f64, cx)` (`src/adaptive.rs:312`).
- **Probes:** `state::<S>(node) -> Option<&S>` (`:3301`), `last_input(port)`/`last_output(port)` (`:3332`/`:3338`), `last_allowance` (`:3351`), `ledger()` (`:3269`), `time_s`/`steps`, `checkpoint`/`restore` (`:2908`/`:2931`).
- **No claim:** no accuracy for any component (`CONTRACT.md:2890`); no multirate stepping; one load-line component per loop (`:2935`); slow step (`:2962`).
- **Description path:** `LoweringRegistry::lower(&DraftAssembly, &CardStore) -> LoweredSystem{system, plan, causalization_audit, receipt, node_map, part_ports}` (`src/lowering.rs:2693`, `:2509`). `register_kernel_defaults` (`:3403`) registers only lumped rigid/spring/thermal parts.

### 3. `apps/pocket-watch/engine-watch` (package `fs-pocket-watch`, own `[workspace]`)

**21 fs deps:** fs-alloc, fs-blake3, fs-exec, fs-math, fs-qty, fs-ports, fs-system, fs-material, fs-thermochem, fs-convection, fs-plate, fs-vkplate, fs-tribo, fs-contact, fs-modal, fs-nlmodal, fs-duct, fs-aeroac, fs-psycho, fs-eproc, fs-render. All 21 are imported in `src/`.

**Files (13,829 lines):** `system.rs` 3714, `multiphysics.rs` 3133, `horology.rs` 2062, `escapement.rs` 1893, `materials.rs` 1107, `lib.rs` 1055, `acoustics.rs` 898, `matdb_src.rs` 167.

**Components:**
- Owns six, all in `system.rs`: `ElectrothermalArcComponent` (`:248`), `MagneticsComponent` (`:498`), `MainspringBarrelComponent` (`:1072`, tangent `:1129`), `GoingTrainComponent` (`:1258`, `:1321`), `EscapementBalanceComponent` (`:1754`, `:1891`), `ThermalContinuumComponent` (`:2076`).
- Reuses one: `fs_nlmodal::component::ModalStructure`, built by `build_watch_modal_structure()` (`:2222`).

**wasm exports:** `PocketWatchSim` (`lib.rs:62`) with `new`, `reset`, `wind_crown`, setters, `step(dt_s)` (≤10 ms slices, `:278`), `render_audio_block`, `snapshot`, `escapement_state`, `timegrapher_drain`, `ledger_*`, `state_digest_hex`. The app calls these from `apps/pocket-watch/src/main.ts:7,123,133,1249,1923`.

```rust
let mut b = SystemBuilder::new();                               // system.rs:2376
let n = b.add("arc", ElectrothermalArcComponent::new(), init_arc)?;      // :2377
let n = b.add_with_tangent("barrel", barrel_comp.clone(), init_barrel)?; // :2385
let p = |b: &mut _, n, id| b.port(n, id);                        // :2401
b.bond(p(n_barrel,"shaft"), p(n_train,"in"))?;                   // :2447
b.bond(p(n_train,"out"), p(n_escapement,"drive"))?;
b.signal(p(n_arc,"arc_out"), p(n_magnetics,"arc_out"))?;         // :2451
b.heat_route(p_heat, &[(p_thermal, 1.0)], None, RouteTemperature::Fixed(T_REF_K))?; // :2468
let ctrl = Rc::clone(&controls);
b.boundary(p_port, Box::new(move |_t0, _dt, out: &mut [f64]| { out[0] = ctrl.borrow().inputs.x; }))?;
let mut system = b.seal()?;                                     // :2672
system.set_config(SolveConfig { relative_tolerance: 1e-11, absolute_tolerance: 1e-15,
    max_iterations: 16, max_shortenings: 32, interface_energy_tolerance: 1e-9 });
// per slice (step_slice, :2729): seed guesses, then inside an ArenaPool scope
let report = system.step(dt_s, &cx)?;                           // :2743
// probes: self.system.state::<EscapementBalanceState>(self.n_escapement)  // :2767
```

Inputs flow through `Rc<RefCell<BenchControls>>` closures; inter-slice coupling is re-synced only after an accepted step (`:2748`).

**Deploy precedent:** `npm run wasm` (`cargo lbuild --target wasm32-unknown-unknown --release` then `wasm-bindgen --target web --out-dir src/wasm-pkg`), `build:cf` (`vite build --base /chronometer/`), then `wrangler deploy --config cloudflare/wrangler.jsonc` (assets-only Worker, routes `frankensim.org/chronometer/*`) (`apps/pocket-watch/package.json:10-15`, `cloudflare/wrangler.jsonc`). The flyer currently ships `vercel.json` with COOP/COPE headers.

### 4. `crates/fs-mbd` — rigid bodies

- **Representation** (`src/lib.rs`):
  - `MassProperties::new(mass, com, principal_inertia)` (`:589`) enforces the triangle inequality; also `from_principal_frame` (`:625`) and `from_inertia_tensor` (`:642`).
  - `RigidBodyState { Pose, linear_momentum_world, angular_momentum_body }` (`:819`).
  - `UnitQuaternion` (`:269`, body→world), `Wrench { force_world, torque_body }` (`:1701`), `Gravity::new(acceleration_world)` (`:1728`).
- **Frames:** generic world/body. NED is the caller's choice: the flyer passes `(0,0,g)` and uses frd-body-v1 (`fs-wing/src/lib.rs:20`).
- **Integrators** on `RigidBodyIntegrator` (`:1814`): `step` (energy-momentum midpoint, `:1902`), `step_cayley` (`:1926`), `step_symplectic` (`:2036`), `step_verlet_with(endpoint_load)` (`:2070`), `step_kick_drift` (`:2099`).
- **6-DOF with external load on the kernel:** `component::RigidBody::new(integrator, props)` (`src/component.rs:114`). Ports `force` (world) and `torque` (body), both EffortIn width 3 (`:126-131`), `Class::Smooth`, `propose` at `:329`. No analytic tangent (`CONTRACT.md:47-49`).
- **Point loads:** `spatial_loads::step_spatial(state, props, &PreparedSpatialLoads, dt)` (`src/spatial_loads.rs:369`).
- **Joints:** `JointKind` and `JointModel::{revolute, prismatic, helical}` (`src/articulated.rs:533-587`), `free_floating_forward_dynamics` (`:1405`), `assembly::RigidAssembly` (`src/assembly.rs:116`).
- **Networks:** `ViscousNetwork` (`src/component/network.rs:401`), `RelaxationNetwork` (`src/component/relaxation.rs:811`).
- **No claim:** no contact, constraint or collision in `RigidBody`; torque is held in the body frame (`CONTRACT.md:47-49`, `:146-150`).

### 5. `crates/fs-wing` — lifting surfaces

- **Linear solve:** `solve_weissinger_linear(panels, freestream_mps, rho) -> SolveReport` (`src/lib.rs:231`). Inputs are `Panel { surface, a, b, ctrl, normal, width_m }` (`:79`), capped at `MAX_PANELS = 512` (`:36`). Outputs are `gamma` per panel, `condition_est`, `surface_lift_n`, `total_lift_n`, `total_force_n` (`:170`).
- **Spatially varying inflow:** `solve_weissinger_linear_with_incident` (`:249`).
- **Production path:** `nonlinear::solve_nonlinear(op, panels, strips, freestream, rho, closure: Fn(idx, α_eff)->(cl, regime), strip_du_axial, warm_start) -> NonlinearReport` (`src/nonlinear.rs:216`). Variants at `:254`, `:299`, `:339`. The report adds `branch_id`, `regimes`, `alpha_eff_rad` (`:88`).
- **Moments:** `wrench::CirculatoryWrenchAccumulator` (`src/wrench.rs:37`) gives the full 6-component circulatory wrench about an origin; `hinge::hinge_load_with_incident` for the canard.
- **Ground:** `images::CertifiedGround { z_m, certificate_slope, certificate_rms_m }` (`src/images.rs:33`), gated by `CERT_MAX_SLOPE = 0.005` and `CERT_MAX_RMS_M = 1.2` (`:19-21`); `solve_weissinger_ground` (`:105`); `smoothed_plane` (`src/lib.rs:32`).
- **Unsteady:** `prescribedwake` (`lib.rs:28`, prescribed, never free) and `rom::assemble_a1_lti` (reduced-time LTI, `CONTRACT.md:56`). `dynamic_inflow` lives in fs-airscrew.
- **Airfoil data:** not in this crate; it enters through the caller's closure (fs-airfoil). Added mass is excluded here and owned by fs-flyer (`src/hinge.rs:5-10`).
- **No claim:** the linear solve is a fixture/debug mode, never a fallback; flat-plate panels; trailing legs are straight; the condition number is an estimate (`CONTRACT.md:347-357`).

### 6. `crates/fs-airscrew` — BEMT

- `bemt_solve(&Rotor, rho, V_axial, omega) -> BemtSolution` (`src/lib.rs:248`).
- **Needs:** `Rotor { radius_m, n_blades, camber_ratio, stations: Vec<BladeStation{r_over_r, chord_m, beta_rad}> }` (`:64-83`, ≤64 stations). No external polars: the section law is built in, as attached thin airfoil blended to the separated flat plate (`:221`).
- **Returns:** `thrust_n`, `torque_nm`, `ct`, `cq`, `j`, `power: BemtPower{shaft, thrust, induced, profile_drag, residual}`, per-station receipts (`:168-212`).
- **Drive:** `drive::ShaftDrive::new(rated_power_w, rated_engine_speed, engine_to_prop_ratio, transmission_efficiency, prop_viscous_drag_nms)` (`src/drive.rs:22`, `:82`), `wright_reference()`, `evaluate(omega, command) -> DriveOperatingPoint` (`:37`).
- **Extras:** `dynamic_inflow` (uniform and first-harmonic), `oblique`, `swirl` (`lib.rs:25-27`).
- **No claim:** the 1903 radial table is an estimated reconstruction; small-swirl approximation; flat-torque engine curve; no airframe coupling (`CONTRACT.md:187-198`).

### 7. `crates/fs-atmo` — atmosphere

- `FlatSiteLogLaw` (`src/lib.rs:77`), `TurbulenceField::build(seed, n_modes, sigma, length, u_adv)` / `sample` (`:254`, `:323`).
- `Atmosphere::sample_air_state(x, y, h, tick) -> AirState{velocity_mps, grad, rho, mu, T, p}` (`:429`). Density is a scenario constant: `DEC17_AIR` ρ = 1.294 (`:354`).
- **Mann-class tensor:** `mann::mann_tensor`, `stress_integrals` (`src/mann.rs:150`, `:211`); `mann_field::{MannSpectralModel, HomogeneousMannField}` (`src/mann_field.rs:102`, `:410`).
- **OU:** `ou::StationaryOuPath` (exact-discrete, `CONTRACT.md:222-229`); `EvolvingTurbulenceField` (`src/evolving.rs:35`).
- **Standard atmosphere:** not in fs-atmo. It is `fs_material::gas::atmosphere::StandardAtmosphere1976::at_geometric_altitude` (`crates/fs-material/src/gas/atmosphere.rs:50`, `:86`), already used by fs-flyer (`src/atmosphere.rs:16`).
- **Dryden:** only as a scenario ensemble spectrum, `fs_scenario::SpectrumModel::Dryden` (`crates/fs-scenario/src/ensemble.rs:43`). No Dryden/Von-Kármán flight gust filter found in the top-level sources of `crates/*/src/*.rs` (not exhaustive).
- **No claim:** neutral stability only; no measured gust traces; the static field carries no statistical claim (`CONTRACT.md:310-327`).

### 8. 3-D unsteady options

- `fs-vpm::filament3d::FilamentWake::new/shed/induced_velocity` (`src/filament3d.rs:229`, `:263`, `:472`) is a 3-D connected-filament wake shed from a lifting line, with `farfield3d` multipoles.
- `fs-bem` has `panel3d` (source-only Neumann, no lift or wake), `panel2d` (Hess–Smith with Kutta) and `wake2d` (`src/lib.rs:7-22`).
- `fs-ornith` is a 2-D sectional screen, "without a thrust… or unsteady pressure/load prediction" (`CONTRACT.md:96-98`).
- Biplane-plus-canard interference therefore comes from fs-wing's influence matrix (`CONTRACT.md:17`); no free 3-D unsteady lifting surface exists as a kernel Component.

### 9. `crates/fs-scenario`

- `.fsim` is the canonical s-expression project syntax (`crates/fs-cli/src/lib.rs:1004`), used for thermal and study projects.
- The kernel's assembly description is `scenario-assembly-v1` (`src/assembly.rs:21-23`, `AssemblyDescription::from_bytes` `:731`), extended by `DraftAssemblyInput` (`src/assembly/draft.rs:803`) and `DraftAssembly::admit(input, &Scenario)` (`:1238`). It covers `DraftPartKind::RigidBody`, `JointKind`, probes and controllers.
- No `.fsim` names an aircraft: `flyer|wright|aircraft|biplane` has zero hits in `crates/fs-scenario`, `examples` and `engine-watch`. The `data/` hits are flyer dossiers, not assemblies.

### 10. Existing Component owners relevant to an aircraft

| Owner | Location |
|---|---|
| `RigidBody` | `crates/fs-mbd/src/component.rs:284` |
| `ViscousNetwork` | `crates/fs-mbd/src/component/network.rs:401` |
| `RelaxationNetwork` | `crates/fs-mbd/src/component/relaxation.rs:811` |
| `FlyerAeroPropulsionComponent` | `crates/fs-flyer-wasm/src/system.rs:686` |
| `FlyerRailSkidContactComponent` | `crates/fs-flyer-wasm/src/system.rs:1142` |
| `GoddardAirframeComponent` (+ tangent) | `crates/fs-goddard-wasm/src/system.rs:920`, `:986` |
| `ModalStructure` | `crates/fs-nlmodal/src/component.rs:516` |
| `GasCavity` | `crates/fs-gas/src/component.rs:653` |
| `ContactInterface` (+ LoadLine) | `crates/fs-dcontact/src/component.rs:384`, `:478` |
| `HertzPatchInterface` | `crates/fs-tribo/src/sliding_patch/component.rs:441` |
| `FrictionInterface` | `crates/fs-tribo/src/tangential/component.rs:1597` |
| `Mass`/`Spring`/`Damper`/`Force` | `crates/fs-system/src/elements.rs:585`, `:885`, `:1029`, `:1393` |

The flyer force ports are `FlowIn` width 3: they receive the body's velocity, return the effort, and join through `common_flow` (`system.rs:1578-1582`). No Component exists in fs-wing, fs-airscrew, fs-atmo, fs-vpm, fs-bem or fs-flyer itself.

## (b) Beads

### 1. Open issues matching the terms (24 found)

| Id | P | Title |
|---|---|---|
| `frankensim-rc-1109-root-3gc12` | 0 | REALITY CHECK 2026-11-09 — compose, don't enumerate: one kernel, one description path, one truth surface (epic) |
| `…3gc12.4` | 1 | Demo claim integrity: remove fabricated core-crate usage and label where each demo's behaviour comes from |
| `…3gc12.11.9` | 1 | One runtime binding for browsers and native apps: load, set inputs, step, read probes |
| `…3gc12.13` / `.13.2` / `.13.3` / `.13.5` | 1/1/2/2 | Demos-as-semblies epic, watch, flyer, app lint |
| `frankensim-wf-root-guzez` | 1 | Wright Flyer real-time browser sim — program root (epic) |
| `frankensim-wf-root-guzez.15` | 0 | RC0b: Wright FIELD INSTRUMENTS must not fabricate evidence or experiment outputs |
| `frankensim-wf-root-guzez.15.5` | 0 | RC0b: Browser falsifiers cover all FIELD INSTRUMENTS consumers |
| `frankensim-zjdcm` | 3 | fs-flyer-wasm selftest golden mismatch (native aarch64 digest) |
| `frankensim-rc-root-q61wp.33` | 2 | Redeploy frankensim.org with current fs-wasm |
| `frankensim-span3` | 3 | frankensim.org /e2e intermittent page error |
| `frankensim-epic-foundations-huq.15.1` | 1 | Generate frankensim.org capability claims from checked evidence |

The remaining 13 are instrument-realism (IRP) and kitchen (KDT) items that match only on "deploy" or "watch".

Bead `.4` names the chronometer engine's fabricated usage at commit `64818ed980`. Its markers (`VERSION.is_empty`, `AitkenRelaxation::new`, `cheb_budget_deg`) are absent in the current tree, though the bead is still open.

### 2. Epic `frankensim-rc-1109-root-3gc12` (P0)

Its rule: a coupled capability lands only as a Component, a connection law, or a description plus an oracle test.

`.13.x`, all open:

| Id | P | Title |
|---|---|---|
| `.13` | 1 | Demos are assemblies with a generic binding (epic) |
| `.13.1` | 1 | Otis safety elevator as the first demo assembly |
| `.13.2` | 1 | Pocket watch as an assembly |
| `.13.3` | 2 | Flyer and robots |
| `.13.4` | 2 | Remaining demos: port to assemblies or relabel as kinematic illustrations |
| `.13.5` | 2 | App lint: no state-update arithmetic in app crates |

`.14.x`:

| Id | Status | Title |
|---|---|---|
| `.14` | open | Oracle ladder for coupled physics (epic) |
| `.14.1` | in_progress | An order test for every Component and interface law |
| `.14.2` | open | Coupled benchmark ladder with asserting bands, run from assembly files |
| `.14.3` | open | Measured data as a gate and the first L4 receipt |
| `.14.4` | closed | `LinearOp::apply_transpose` bug |

**`.13.3` (P2, open), full description:**

> **Why.** These demos wrap real solves in bespoke edges. Flyer: real Weissinger lattice and blade-element propellers (fs-flyer/src/aircraft.rs:785), but a local 3-DOF midpoint integrator (simloop/motion.rs:54), a lateral model with unsourced constants (`-42.0`, inertia x4, lateral.rs:43-57), ground contact as `if self.h_m <= 0.0 -> Ended` (simloop.rs:1156), a formula gust, and a scripted attract mode; the default 1903 scenario never takes off, which the test asserts honestly. G1: real articulated-body dynamics and Hunt-Crossley feet, but obstacles end the rollout (g1_walking.rs:1313). Arm: collisions undone by step halving, table as a clamp with 0.82 / 0.72 decay (manipulation.rs:717, :1226).
>
> **Do.** 1. Flyer: fs-mbd 6-DOF body with aero loads as a Component; rail and skid contact with friction cards on the non-smooth tier; wind as a declared field; lateral dynamics from the same body, removing the separate model. 2. Robots: obstacle, table and object contacts as contact pairs that exert force; controllers on signal ports only. 3. Remove scripted attract modes or label them as replay of a recorded run.
>
> **Emergence tests.** Flyer: the 1903-12-17 first flight (about 120 ft in 12 s into a 27 mph wind) from the sourced configuration, or an honest no-launch with the measured shortfall in thrust or lift filed as a physics gap. Arm: an object pushed across the table stops by friction work equal to its kinetic energy.
>
> **Accept.** No terminate-on-contact, clamp or backtrack remains in these demos.

**`.13.2` (P1, open), full description:**

> **Why.** The app is the newest showcase and its model is composed in the app (state at commit 64818ed980): 12 thermal nodes (multiphysics.rs:62), a balance at a fixed reference rate scaled by modifiers (`NOMINAL_FREQ_HZ = 2.5`, horology.rs:23-28), thresholds such as `b_esc_mt > 22.0` for magnetic pinning (multiphysics.rs:2048), fixed exponentials for demagnetisation and shock (multiphysics.rs:760-768), and a block that touches core crates by version constant (lib.rs:340-400). It calls core leaf laws (material, friction, modal) but couples them in app code. Uncommitted edits on 2026-11-09 are moving it to a balance with a back-solved hairspring length and k(T), I(T); re-read before starting. It already names real material cards (spring steel, Ti-6Al-4V, sapphire, beryllium copper, watch oil, N42 magnet), which is the right instinct.
>
> **Do.** 1. Parts from parametric generators: mainspring (spiral strip), barrel and train (gears with tooth contact or gear-mesh relations by fidelity), escape wheel, pallet fork with jewel faces, balance with rim and screws, hairspring (spiral rod at reduced or full rung), plates and case as thermal solids. 2. Interfaces from cards: pallet-tooth and pivot friction with oil as third body (viscosity from temperature), impact loss at locking, thermal contacts. 3. Fields and environment: conduction through parts, applied magnet as a source for fs-em with eddy and magnetisation laws, gravity orientation. 4. Tick sound: impact forces drive plate modes radiated to a microphone probe (the chain slice D runs). 5. Heating and cooling inputs are heat sources on surfaces; melting uses the phase-change law from the gold card.
>
> **Emergence tests.** Beat frequency follows from the declared hairspring geometry and balance inertia (the hairspring length is geometry, set by regulation or a design study, not a rate constant in code); amplitude from the balance of escapement impulse and losses; rate change per kelvin from E(T) and expansion cards against the closed form and published magnitudes for steel-brass against compensated alloys; isochronism error against amplitude; stopping when oil viscosity rises at low temperature.
>
> **Accept.** `apps/pocket-watch` has no physics module; removing a card changes behaviour in the predicted direction.

### 3. `frankensim-wf-root-guzez` (P1 epic, open)

The root names the plan `COMPREHENSIVE_PLAN_FOR_REAL_TIME_WRIGHT_FLYER_SIM_WITH_FRANKENSIM.md`, phases E0–E10. E1–E10 are closed. Open or in-progress children:

| Id | Status | P | Title |
|---|---|---|---|
| `.1` | open | 1 | E0: Program setup (epic) |
| `.1.9` | in_progress | 1 | E0.9: Replay schema + archive/trust freeze |
| `.1.9.2` | in_progress | 2 | E0.9b: Archive provisioning (PROCUREMENT-BLOCKED) |
| `.15` | open | 0 | RC0b: instruments must not fabricate evidence |
| `.15.1`–`.15.4` | in_progress | 0 | RC0b repair children |
| `.15.5` | open | 0 | RC0b browser falsifiers |

Labels: `wright-flyer` (7 issues), `reality-check-2026-10-24` (7), `bridge-plan` (7).

### 4. `bv` insights and plan

Not run. Proxy on the stored graph (1,894 open→open `blocks` edges, 735 blocked open issues): no mutual-block pairs, no cycle within about four hops among open issues, none within about twelve hops of any flyer or kernel-epic node. Longer cycles are unchecked.

## Composition pattern to follow

1. **Body.** Reuse `fs_mbd::component::RigidBody::new(RigidBodyIntegrator::new(Gravity::new(ned_g)), MassProperties::from_inertia_tensor(..))`, added with `SystemBuilder::add`.
2. **Load owners as Components.** Each declares `FlowIn` power ports of width 3 (`PortSpec::power(.., MechanicalForceVelocity | RotationalTorqueAngularVelocity, FlowIn, 3)`). It receives mean velocity and rates and returns force and torque, per `FlyerAeroPropulsionComponent` (`crates/fs-flyer-wasm/src/system.rs:640-673`). Wind, engine drive and pilot controls are boundary inputs.
3. **Join.** `b.common_flow(airframe.force, &[aero.airframe_force, contact.airframe_force])` and the same for torque (`system.rs:1578-1582`); `heat_route` every dissipation to a named `heat_sink`.
4. **Seal and step.** `b.seal()`, `set_config(SolveConfig{..})`, then per tick build a `Cx` in an `ArenaPool` scope and call `system.step(dt_s, &cx)`.
5. **Probe.** `system.state::<RigidBodyState>(n)`, `last_output(port)`, `ledger().energy_residual_j()`. Pack a flat snapshot in the wasm wrapper, as `FlyerDynamicSnapshot` (`system.rs:1428`, `:1717`) and `PocketWatchSim::snapshot` do.
6. **Assembly file.** For `.13`'s end state, describe the aircraft as a `DraftAssemblyInput`, lower it with `LoweringRegistry::lower`, and serve it through the generic binding of `.11.9` (open; not implemented).