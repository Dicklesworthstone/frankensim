# Chronomètre Souverain · Calibre FS-1903 Tourbillon (`apps/pocket-watch`)

This is an interactive 3D and WebAssembly demo of a one-minute tourbillon pocket watch. It draws its properties from
sourced material cards in `data/matdb/seed-v1`. You can heat the watch with a torch, pour liquid nitrogen on it,
flood it with oil, strike it with a high-voltage Paschen plasma arc or capacitor zap, bring a magnet near it, shock it,
and listen to it through a movable microphone.

**Where the behaviour comes from.** The watch is assembled and stepped on FrankenSim's **convergence architecture**
(`fs-ports` + `fs-system` + `fs-nlmodal` + `fs-plate` + `fs-exec` + `fs-alloc`). Seven independently conformant
`fs-ports` `Component`s are sealed into one [`fs_system::System`](engine-watch/src/system.rs):

1. `ElectrothermalArcComponent` (`Class::Smooth`) — Paschen's-law air breakdown (`V_bd(p, d)` transitioning to vacuum field emission), `1.0 µF` capacitor-bank discharge (`112.5 J` at `15 kV`) and continuous ballast-limited arc, localized Joule anode/cathode heating, Ampere transient magnetic pulse, and Holm escapement micro-spot-welding (sheared by a `500 g` drop shock).
2. `MagneticsComponent` (`Class::Smooth`) — N42 dipole field superposed with HV-arc Ampere pulses, soft-steel lever torque, play-operator remanence, and 50 Hz AC degaussing.
3. `MainspringBarrelComponent` (`Class::Smooth` + analytical `PortTangent`) — closed-form energy-conserving barrel spring, winding crown work, and bridle slip.
4. `GoingTrainComponent` (`Class::Smooth` + analytical `PortTangent`) — 4,680:1 four-stage Buckingham mesh-efficiency rotational transformer.
5. `EscapementBalanceComponent` (`Class::Smooth` + `PortTangent`) — Swiss lever escapement (`fs_contact` + `fs_tribo`) and Glucydur balance oscillator with physical curb-pin hairspring strip lengths, continuous Hamrock–Dowson / Stribeck pallet lubrication, brass-slump train bind, balance/hairspring thermal warp, coked oil varnish friction, and Holm arc-weld locking.
6. `fs_nlmodal::component::ModalStructure` (`Class::Smooth` + `PortTangent`, built from `fs_plate::shell::modes_shell`) — FEM-certified 18k gold Bassine case-shell flexural resonator (`[4346.62, 5161.94, 6391.18] Hz`).
7. `ThermalContinuumComponent` (`Class::Smooth`) — operator-split 64 × 64 enthalpy finite-volume thermal continuum with both 18k gold and C36000 brass fusion plateaus, high-temperature brass/Glucydur/hairspring creep & warp, shallow-layer molten-gold and oil flow (temperature-dependent surface tension + Marangoni flow), Pennzane oil flash-point vaporization & coking, Hasselman sapphire crystal thermal-shock fracture, LN₂ pool boiling, spatial frost, and oxide growth.

Each simulation slice executes atomically under `fs_exec::Cx` cancellation and a persistent `fs_alloc::ArenaPool`:
`fs_system::System` solves the `barrel ↔ train ↔ escapement` mechanical power loop, routes all six mechanical,
structural, and electrical-arc dissipation channels (`barrel`, `train`, `escapement`, `balance`, `case`, `arc`) into
`ThermalContinuum` via `Carrier::Heat` `HeatRoute`s, exchanges heat with four external bench reservoirs
(`propane_flame`, `ln2_bath`, `bench_ambient`, `arc_plasma_air`), and closes First- and Second-Law accounts in
double-double `fs_system::Ledger` precision.

All internal movement bridges, gears, mainplate, dial, and balance components share a live GPU continuum deformation
and shading pass driven directly by the 64 × 64 Rust PDE grid (thermal expansion, creep/melt gravity sag, blackbody
incandescence, full-watch IR false color, spatial frost crystals, amber oil pool heightfield & coked varnish, Voronoi
shattered sapphire crystal, warped balance wheel & drooping hairspring, and 3D Paschen plasma arc).

## Quick Start

```bash
cd apps/pocket-watch
npm run wasm            # Rebuilds the legacy Rust -> WASM engine (engine-watch)
npm run wasm:assembly   # Builds generic fs-runtime-wasm + stages pocket_watch_escapement.fsim & 3 packs into public/assembly/
npm test                # Runs the engine-watch Node WASM tests, and holds the page's experiment texts against that engine
npm run test:assembly   # Runs the generic fs-runtime-wasm Node tests (zero engine-watch code)
npm run build           # Typechecks (tsc --noEmit) and builds the production Vite bundle
npm run dev             # Launches the interactive 3D lab (?engine=assembly runs the core .fsim kernel)
```

## Origin of each subsystem

In `?engine=assembly` the timegrapher and scene use the balance angle (`turn`)
and angular velocity (`spin`, rad/s) from the same solver step, including the
initial state. If an older staged assembly lacks `spin`, restage the assembly
assets with `npm run wasm:assembly`.

The rate of the untouched watch swings by about 7 s/day either way, once per turn of the tourbillon
cage, because the balance is a little out of poise and the cage turns it through gravity. Over a full
turn the swing averages out. The status pill therefore judges the mean over the last cage turn
(60 s), which the timegrapher takes from the beats at its two ends. The engine's `cosc_e_value()`
reads the rate over 12 s and counts each swing against the watch, so the page does not show it.

The sapphire law takes the temperature spread of the whole movement for the crystal's own, and its
boiling term holds two fitted numbers (120 W and 0.45). In the page's experiments the flame alone
sets the crack; the nitrogen adds nothing.

The table uses three classes:
- **core solve**: a FrankenSim crate advances, composes, or solves the subsystem.
- **component model**: an `fs-ports` `Component` in `engine-watch` advances the domain state inside `fs_system::System`, calling the listed FrankenSim crates for leaf physics and solvers.
- **scripted**: fixed constants, thresholds, or waveforms set it.

All Rust engine files are in [`engine-watch/src`](engine-watch/src).

| Subsystem | Origin | Where | FrankenSim crates it calls |
|---|---|---|---|
| Coupled-system stepping, checkpoints, conservation ledger | **core solve** (atomic `propose`/`admit`/`publish`, 5-block Tarjan SCC, double-double First/Second-Law ledger, heat-routed dissipation) | `system.rs`: `WatchSystem` | `fs_system`, `fs_ports`, `fs_exec`, `fs_alloc` |
| High-voltage Paschen arc, capacitor zap & Holm welding | **component model** (Paschen's-law `V_bd(p, d)` + vacuum field emission, `1.0 µF` cap bank, localized Joule heat to `thermal.arc_heat`, Ampere transient field to `magnetics`, Holm micro-spot-weld to `escapement`) | `system.rs`: `ElectrothermalArcComponent`; `materials.rs`: `paschen_breakdown_voltage_v` | `fs_ports`, `fs_system` |
| Case shell eigenmodes & structural resonator | **core solve** (FEM Bassine shell eigenmodes + nonlinear modal structural component) | `acoustics.rs`: `bassine_shell_spectrum`; `system.rs`: `build_watch_modal_structure` | `fs_plate::shell` (`generate_bell_shell`, `assemble_shell`, `modes_shell`), `fs_nlmodal` (`ModalStructure`) |
| Mainspring torque, let-down, and crown winding | **component model** (closed-form energy-conserving spring + analytical `PortTangent`; 30-tooth click & bridle-slip acoustic triggers) | `system.rs`: `MainspringBarrelComponent`; `horology.rs`: `Mainspring` | `fs_ports`, `fs_system` |
| Going train, tourbillon cage | **component model** (4,680:1 rotational power transformer + analytical `PortTangent`, routing forward & recoil mesh losses to `thermal.train_heat`) | `system.rs`: `GoingTrainComponent`; `horology.rs` | `fs_ports`, `fs_system` |
| Swiss lever escapement: lock, impulse, drop | **component model** with FrankenSim contact solve on each step and continuous Hamrock–Dowson / Stribeck / cryogenic vitrification pallet lubrication driven by live oil viscosity | `system.rs`: `EscapementBalanceComponent`; `escapement.rs`; `horology.rs`: `pallet_friction_coefficients` | `fs_contact` (`solve_normal_impacts`, `solve_isotropic_coulomb_impulse`), `fs_tribo` (`FrictionLaw::Stribeck`), `fs_ports` |
| Balance and hairspring | **component model** (the beat rate follows from the strip's active length, its section, the material cards and the balance's inertia. The two lengths in `FACTORY_HAIRSPRING_ACTIVE_LENGTH_M` are **fitted to the rate**: `Horology::regulate` trimmed each one on a test bench until the watch kept 18,000 vph, as a watchmaker regulates a watch) | `horology.rs`: `hairspring_k`, `balance_inertia`, `FACTORY_HAIRSPRING_ACTIVE_LENGTH_M` | `fs_ports` |
| Rate, beat error, COSC verdict | **component model** + **core solve** (e-value from FrankenSim) | `horology.rs`: `fit_rate`, `update_measurements` | `fs_eproc` (`BettingEProcess`) |
| Heat flow: torch, liquid nitrogen, conduction, routed mechanical & arc heat | **component model** (operator-split 64 × 64 enthalpy finite volumes with 18k gold & C36000 brass fusion plateaus + pointwise semi-implicit surface solve; receives all 6 mechanical/acoustic/arc `Carrier::Heat` ports and exchanges with 4 bench heat sinks) | `system.rs`: `ThermalContinuumComponent`; `multiphysics.rs` | `fs_convection`, `fs_material` (air state, sublimation), `fs_ports`, `fs_system` |
| Brass creep/melt, Glucydur/hairspring warp, sapphire shock & oil coking | **component model** (C36000 brass fusion/slump, balance & hairspring thermal/Joule warp, Hasselman `σ = E α ΔT / (1 − ν)` sapphire crystal fracture, Pennzane flash-point vaporization & varnish coking) | `multiphysics.rs`, `horology.rs`, `materials.rs` | — |
| Torch footprint | scripted (fixed film coefficient and 2,250 K flame temperature over a 2D Gaussian footprint, accounted as `propane_flame` heat sink) | `multiphysics.rs`: `torch_at` | — |
| Liquid-nitrogen boiling | **component model** (Rohsenow, Zuber, and Berenson pool-boiling curve with precomputed flux + slope, accounted as `ln2_bath` heat sink) | `multiphysics.rs`: `BoilingTable`, `ln2_boiling_flux` | — |
| Rim expansion, hairspring modulus E(T) | **component model** from material cards & handbook coefficients | `horology.rs`: `balance_inertia`, `hairspring_k`; `materials.rs` | — |
| Oxide films & incandescence | **component model** (parabolic Arrhenius growth) + FrankenSim thin-film optics & blackbody incandescence (display only) | `materials.rs`, `multiphysics.rs` | `fs_render` |
| Gold case melting and shallow-layer gold/oil flow | **component model** (18k solidus/liquidus enthalpy + virtual-pipe shallow-layer flow with live temperature-dependent `surface_tension(T)` and Marangoni thermocapillary head gradients) | `multiphysics.rs`: `flow_liquids`, `pipe_substep`; `materials.rs` | — |
| Oil viscosity & pivot drag | **component model** (Vogel–Fulcher–Tammann viscosity + Petroff/Coulomb pivot drag) | `materials.rs`, `horology.rs` | `fs_tribo` (`JournalGeometry`) |
| Oil bridges between hairspring coils | scripted stiffening factor | `horology.rs` | — |
| Magnet: field, eddy braking, lever torque, remanence | **component model** (N42 dipole + play-operator remanence + 50 Hz decaying AC degauss waveform) | `system.rs`: `MagneticsComponent`; `multiphysics.rs`, `horology.rs`, `materials.rs` | `fs_ports` |
| Shock | **component model** (half-sine impulse integrated in the movement; direction and case spin are scripted) | `horology.rs`: `apply_mechanical_shock`, `add_shock_loads` | — |
| Beat sound, torch audio, and microphone | **core solve** (single unified `ModalAcousticTimeModel` anchored on FEM `fs_plate::shell` case modes, Zener TED, Stokes air damping, and `fs_duct` aperture impedance; clamped `1/r` microphone transfer) | `acoustics.rs`: `WatchAcousticSynth` | `fs_modal`, `fs_plate`, `fs_material`, `fs_vkplate`, `fs_duct`, `fs_aeroac` |
| Loudness meter | **core solve** (ITU-R BS.1770 K-weighting filter tables) | `acoustics.rs` | `fs_psycho` |
| Card-backed escapement assembly (generic binding, `.11.9`/`.13.2`, `?engine=assembly`) | **core solve** (`examples/assemblies/pocket_watch_escapement.fsim` + 3 real material/interface packs driven through `fs-runtime-wasm` with dynamic `SnapshotDescriptor` lookup, live 323 K / 473 K / 293 K card regimes, live `WindowLedgerTotals`, and zero `engine-watch` code; hands/going-train/tourbillon angles in the 3D scene are display-only projections of emergent beats; legacy torch/LN₂/HV/magnet/mic bench tools are inactive in this mode) | `src/assemblyRuntime.mjs`, `src/assemblyWatchAdapter.mjs`, `tools/build-runtime-wasm.sh`, `test/pocketWatchAssembly.test.mjs`, `src/main.ts` (`?engine=assembly`) | `fs_runtime_wasm`, `fs_runtime`, `fs_system` |

## Not modelled

- The motion works (12:1 hour train) and the power-reserve differential. The moonphase angle comes from time alone.
- Sub-cell spatial thermal variation inside individual horological parts (routed mechanical dissipation is distributed evenly across each part's mapped 64 × 64 cells).
- Full 3D acoustic boundary-element radiation from the exterior case surface (microphone gain uses a clamped `1/r` law over the FEM shell spectrum and duct aperture impedance).
