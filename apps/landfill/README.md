# Landfill: a compactor, a walking floor, gulls, trees and a gas flare

The physics behind the machines on [franken-waste.com](https://franken-waste.com). The page lives in the FrankenWaste
repository and draws what this engine computes. `engine-landfill/` is a standalone Cargo workspace that builds to
WebAssembly. Its only FrankenSim dependency is `fs-runtime` with the `landfill` feature.
The page supplies dimensions, commands, seeds and elapsed seconds. The binding returns
the same flat arrays and grid probes to the drawing code.

A 56-tonne tipped-wheel compactor works a lift of municipal waste, lane by lane. Sinkage, wheel slip, density after each
pass, engine speed, fuel, cylinder pressures and ground pressure are results. So are a trailer's pace as it empties and the
order its slats move in, a gull's stroke angle and body bob, a tree's frequency and lean, and an enclosed flare's damper
opening, spare air, gas residence time and flame height.

## Where each part's behavior comes from

**Core solve** means a FrankenSim library computes the result. **Scripted** marks a
prescribed input or change of scene. The table lists the library that owns each calculation.

| Part | Origin | Where | FrankenSim crates |
|---|---|---|---|
| Two frames, rocking axle, four wheels, blade and crankshaft | core solve | `compactor::machine` | fs-system, fs-mbd, fs-ga |
| Compression, rebound, rate loss and shear under the tips | core solve, one column per cell | `compactor::fresh_waste` | fs-system, fs-mbd (`compressible_ground`) |
| Diesel torque, engine friction, torque converter, gear losses, open differentials | core solve | `Compactor::advance` | fs-system, fs-mbd |
| Steering and blade cylinders with pump flow and relief limits | core solve | `Operator`, `SignalLimiter` | fs-system |
| Direction, throttle, steering and blade commands from accepted position and speed | core solve | `compactor::controls` | fs-system |
| Raising the machine at the start of a lift | scripted, 0.55 times the fresh thickness before settling | `Compactor::advance` | fs-system |
| Lumps in the loose lift | scripted, seeded surface noise | `compactor::lumps` | fs-system |
| Three slat groups, oil, load and sliding friction | core solve | `Unload` | fs-runtime, fs-mbd (`slat_floor`) |
| Gull stroke, incidence, twist, body bob, power and sink at a given airspeed | core solve, quasi-steady strips trimmed for least power | `Gull::flight` | fs-runtime, fs-wing (`flapping`) |
| A gull's beats a second and how far it draws its wings in | input | the page | none |
| Gear tooth flanks used to check the drawn teeth | core solve | `landfill::flank` | fs-runtime, fs-machine |
| First bending mode of a tapered stem carrying its own weight | core solve | `Tree::mode` | fs-runtime, fs-modal (`standing_column`) |
| Wind, upwind shelter and Mann turbulence averaged over each crown | core solve | `Air` and `Stand` | fs-runtime, fs-atmo |
| Crown drag and sway under a held force | core solve | `Stand::step` | fs-runtime, fs-modal (`time`) |
| Constant-enthalpy equilibrium over seven species | core solve | `Flare::new` | fs-runtime, fs-thermochem |
| Temperature control, draft, damper opening and residence time | core solve, steady balance | `FlareControl`, `Flare::hold` | fs-system, fs-runtime |
| Flame height for each burner by Heskestad's correlation | core solve | `Flare::flame_m` | fs-runtime, fs-convection |

## Inputs, and which are fitted

From a published specification sheet for a machine of this class (Cat 836K, AEHQ7077): operating mass, engine
displacement, gross power, peak torque, high idle, travel speeds, articulation and oscillation limits, cylinder bores,
relief pressure and pump flow. The engine is not a model of that machine and carries none of its parts drawings.

| Value | Status |
|---|---|
| Reference stress of fresh waste, 700 Pa | **fitted** so that a layer spread by a dozer starts at 237 kg/m³ (400 lb/yd³) |
| Compression ratio, cohesion and friction of fresh waste | mid-range published values (Sowers 1973; Kavazanjian 2001) |
| Torque converter capacity | **fitted** so that full throttle stalls near 1,600 rpm |
| Torque converter curve, gear efficiency 0.88, turbine inertia | typical of the class, not measured on a machine |
| Torque curve between the sheet's points | a smooth curve through them |
| Masses of the separate parts | estimates that add up to the sheet's mass |
| Engine friction | Heywood (1988), chapter 13 |
| Stiffness of pine stems | Supplied per tree. The regression fixture uses 0.44 × 9.7 GPa, **fitted** to Moore and Maguire (2004). |
| Damping of a stem, 0.045 of critical | Moore and Maguire (2004), upper end for conifers |
| Crown drag and how it falls as each kind of crown folds | Rudnicki, Mitchell and Novak (2004) for conifers; Vollsinger and others (2005) for hardwoods |
| Strength and size of the gusts, from the friction velocity and the height | Mann (1998), fitted by him to neutral surface-layer spectra |
| Wind recovery behind trees over 15 tree heights | Fitted to windbreak speeds in University of Nebraska EC1763 (2006), figure 2 |
| Default roughness length of the country, 0.5 m | "very rough" in Davenport and others (2000) |
| Walking floor: cylinder bore and stroke, 110 L/min, 210 bar | KEITH's operation manual |
| Walking floor: rod, moving mass of a group, all friction coefficients, side pressure, oil volume and stiffness | assumed |
| Gull: beats a second | field counts, Blake (Condor 50, 1948) |
| Gull: body drag | Pennycuick, Åkesson and Hedenström (2013) |
| Gull: span kept on the upstroke, wing mass, section lift and drag | assumed |
| Flare set point, 1,144 K | the 1,600 °F that permits ask for |

## Wind at the site

`Trees.atSite(trees, speed10m, roughnessMetres, seed)` sets the roughness
length of the terrain **upwind** of the stand. Use the same 13 values per
tree as in `new Trees(trees, speed10m, seed)`. The latter assumes 0.5 m.
Both use wind speed in m/s at 10 m. The roughness changes the mean wind
at the crown and the gusts. Neighbouring trees provide additional shelter.
The stand updates alternate trees each frame, summing the actual elapsed
seconds across frames even when the display rate varies.

## Tests

Time steps must be finite and nonnegative. A zero step leaves the state unchanged.
The runtime splits elapsed time into 1/240 s compactor ticks and catches up by at most
0.1 s per frame. The binding tests compare the first five seconds of motion, the
first three lane changes through the fresh lift at 36.5 s, unloading time,
seeded tree tips, a steady flare and two gull trims with the pre-migration FrankenWaste
WASM module (SHA-256 prefix `fac6f85bdc25`). These are regression checks. They do
not establish field accuracy.

```bash
rch exec --require-remote -- cargo test -j 1 --locked --manifest-path apps/landfill/engine-landfill/Cargo.toml --lib -- --test-threads=1
rch exec --require-remote -- cargo test -j 1 --locked -p fs-system -p fs-runtime --features fs-runtime/landfill --lib -- landfill:: --test-threads=1
rch exec --require-remote -- cargo test -j 1 --locked -p fs-modal --lib standing_column -- --test-threads=1
rch exec --require-remote -- cargo test -j 1 --locked -p fs-atmo --lib -- mann_field canopy --test-threads=1
rch exec --require-remote -- cargo test -j 1 --locked -p fs-mbd -p fs-wing --test slat_floor --test flapping -- --test-threads=1
```

These check quantities that nothing put in:

- The four wheels together carry the machine's weight. The two rear contact moments
  balance about the rocking axle, even when off-centre tips carry different loads.
  The blade cylinders hold the blade below the relief pressure.
- Each pass over a lane leaves it denser by less than the pass before, the wheels slip without spinning, and the engine
  does more work than the waste absorbs.
- The converter never gives out more power than it takes.
- The walking floor empties a full trailer in 2% less to 12% more than the time at the maker's greatest recommended speed.
- Gulls of two sizes sweep an angle within 35% of what Nudds, Taylor and Thomas (2004) found for birds of their span, and the
  muscles give what the air and the climb take, within 1%.
- Gusts come out within 30% of what Panofsky and Dutton (1984) give for neutral air, along, across and up.
- In those gusts a tree rocks within 15% of its own frequency, read off the spectrum of its acceleration.
- The flare keeps its gas at least 0.6 s, with 5 to 16% oxygen left. Methane in 1.05 times its air burns between 2,120
  and 2,230 K.

## What it does not claim

- Densities are for one generic fresh waste. They have not been compared with a field compaction trial.
- The waste is a grid of separate columns: it does not push sideways into its neighbors or creep between passes.
- The trailer's load is one rigid block that rests evenly on every slat. It does not crumble, arch or pile up at the doors.
- The gull is for cruising flight. Hovering, take-off and landing are outside the law, which refuses speeds below stall.
- Trees bend in their first mode only and do not touch each other. The
  20 m pine fixture gives 0.193 Hz against 0.281 Hz from the pooled pine
  regression and about 5 m mean lean at 10 m/s. Both miss their targets
  (frankensim-u2s51). The rough-site tip ratio of 0.61 also exceeds the
  test's range. The [wind tunnel study, figure 3](https://cdn.forestresearch.gov.uk/1996/03/fctp016.pdf)
  reports base moments on model spruce downwind of farmland. It does not
  establish a limit for tip displacement on these pines.
- The flare is a set of steady states. It has no ignition, flicker or controller dynamics, and it predicts no emissions.

## Build

```bash
rch exec --require-remote -- cargo build -j 1 --locked --target wasm32-unknown-unknown --manifest-path apps/landfill/engine-landfill/Cargo.toml
```

FrankenWaste binds the module with `bun src/landfill-engine.ts <module>` in its `web/` folder.
