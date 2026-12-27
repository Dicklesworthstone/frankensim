# Devices described as data

Each top-level JSON file describes a device by its elements and port
connections. A `frankensim.system.v0` scene takes SI numbers. In
`frankensim.system.v1`, dimensional quantities carry units. Run one with

    frankensim system examples/system/quarter_car.json
    frankensim --json system examples/system/quarter_car.json

`frankensim system --help` lists the elements, their ports and the
connections. Nothing in the CLI integrates anything: the scene is lowered to
a `fs_system::System` and stepped by the composition kernel, and the report
is the kernel's state and its energy and entropy ledger.

### Drive a fingertip through contact and release

    frankensim --json system examples/system/electric_fingertip.json
    frankensim --json system examples/system/dielectric_fingertip.json

Both scenes apply two current pulses to a 9 g pad facing a separate 1 g
load across a 0.1 mm gap. A negative prescribed current charges the film.
Follow `film.charge_c` to 75 and 100 µC. Read `-load.position_m` for travel
in the pushing direction. After each push, look for zero `tip.reaction_n`
with `tip.closure_m` below 0.0001 m while the load still moves.

The contact law uses a measured or assumed point on the force curve. Here
5 N at 0.25 mm penetration sets the coefficient for exponent 1.5. The
force and penetration in `solve` are search limits.

The fixed-area capacitor has a separate return spring. The expanding
`dielectric_layer` includes its own return in `film.net_force_n`. At the
reference gap the same charge gives twice the fixed-area pull. Divide
both charging and discharging currents in the second scene by √2 to
compare at equal blocked force. These ideal models give no material,
voltage or sound rating.

The [contact tests](../../crates/fs-cli/tests/system_command/contact.rs)
compare peak **load travel** in each 100 ms window against an independent
two-mass calculation (RK4, 5 µs). The 0.25 ms report samples can miss a peak.

| Film and drive | First pulse | Second pulse |
|---|---:|---:|
| Fixed area, original currents | 0.969 mm | 1.757 mm |
| Expanding, same charge | 1.537 mm | 2.365 mm |
| Expanding, same blocked force | 0.844 mm | 1.399 mm |

Matching the blocked force reverses the ordering. At fixed charge the
expanding film's electrical pull falls as the gap closes, and its elastic
return grows faster than the linear spring's.

### Rain and drainage

    frankensim --json system examples/system/runoff.json

The nine square metres start dry. The storm supplies 0.45 kg/s for five
seconds over the whole grid. A point inflow adds 0.5 kg/s for three seconds.
Together they deliver 3.75 litres. Each cell lists bed elevation in metres,
depth in metres and the two discharges per unit width in m²/s, with x varying
fastest. The roughness and drain curve are illustrative.

Compare `volume_m3` with the accumulated `roof.outlet_m3_s` discharge.
`below_spill_m3` is the portion below the lowest path to an exit. Here the
central square can hold a litre below its millimetre-high sill. The depth
and speed probes show where the rest is moving. Evaporation is excluded.

### Steady heat flow through a wall section

    frankensim --json system examples/system/steady/plane_section.json

This separate `frankensim.system.plane-section.v1` example solves a steady
boundary-value problem. It has no time steps or checkpoints. It reproduces
the geometry of [ISO 10211 case 2](https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.thermal_bridge_2d_composite_structure/thermal_bridge_2d_composite_structure.html).
Read `temperatures_k` at the nine named probes and `outward_w_m` for the
heat leaving each exterior segment per metre of wall. The sum of the
signed exterior flows should be close to zero. Use `--validate` to check
the input and mesh budget before solving.

### String and bridge

Run the reduced string, bridge and body example with

    frankensim --json system examples/system/string_bridge_contact.json

An accelerating belt drives one string coordinate through a dry slider. The
bridge has its own inertia and couples the string to one body coordinate.
The slider sticks and then slips near 23.4 ms. The slider and body damper
report separate dissipated energies and both feed the same heat capacity.

## Pause and resume a run

Save an accepted prefix, including sampled history and adaptive step memory:

    frankensim --json system examples/system/adaptive_oscillator.json --until 0.5 --checkpoint prefix.fssnap

Keep the `checkpoint.resume_root` from that report independently of the saved
file. Continue with the same scene contents and executable:

    frankensim --json system examples/system/adaptive_oscillator.json --resume prefix.fssnap --resume-root <saved-root>

`--until` is an absolute simulated time within the scene's original duration;
zero saves the admitted initial state. A resumed run can stop and save another
prefix by adding a later `--until` and a new `--checkpoint` destination. Existing
files are never overwritten. Stopping inside a proposed step adds a numerical
step boundary; resuming preserves the accepted state and its continuation.
`--until` alone still cuts that step, so a saved and resumed run reports what a
run that pauses there reports. Only with `--whole-steps` added, which stops at
the end of the first step that ends at or after `--until`, does it report what
a run with no pause reports.
Checkpoint files and restored sample histories are each bounded to 64 MiB.
An element whose owner does not provide a native state codec refuses saving
instead of omitting its state. Every scene in this directory saves and
resumes, `damped_pair_lining.json` with its `thermal_timeline` and
`n2_gas_spring.json` with its `gas_cavity` included.
This includes support for authored or material-card-backed `enthalpy_body`
and `layer_conductor` laws; keep referenced material packs unchanged when
resuming. A `carreau_pipe` saves and resumes as well; its law is part of the
scene. `rigid_network` saves every body's exact pose and momenta;
`viscoelastic_network` also saves every Maxwell branch's full elastic memory.
Their Arrhenius and WLF calibrations are bound in full, so self-heating
feedback continues under the original temperature law. For example, the same
save/resume commands work with `self_heating_damper.json` and
`viscoelastic_mount.json` at `--until 0.125`.

| scene | what it shows | checked against (crates/fs-cli/tests/system_command.rs) |
|---|---|---|
| `driven_oscillator.json` | a mass on a spring and damper, driven by a sine force; the damper heats a housing that loses heat to a fixed ambient | the monolithic midpoint rule for the same oscillator |
| `adaptive_oscillator.json` | a loaded oscillator chooses shorter intervals to meet explicit coordinate and source-work tolerances | the analytic oscillation phase, tolerance refinement and work from the accepted displacement |
| `adaptive_suspension.json` | a three-dimensional rigid carriage coupled to a projected spring, with explicit tolerances for its motion and rotation | the analytic projected oscillator and free transverse motion, with improved phase at tighter tolerances |
| `adaptive_viscoelastic_mount.json` | a preloaded Maxwell mount with adaptive control of both rigid bodies and all six memory amplitudes | the independent two-mode motion and memory solution, routed heat, and durable continuation |
| `heated_body.json` | a 30 W heater in a body that loses heat through a wall to 293.15 K | the closed-form discrete approach to 308.15 K |
| `heated_plane.json` | 30 W generated on a plane of no heat capacity (`heat_node`) between a 50 J/K pad at 400 K and a 120 J/K disc at 300 K, joined to the plane by 2 and 6 W/K: no fraction is given, the heat divides by where the two temperatures put the plane | the midpoint rule for the two bodies and the plane's balance, solved independently each step: both temperatures and the plane's to 1e-9, every joule in the two bodies; the same device with the heat rate prescribed on the plane |
| `phase_change_store.json` | 1 kg of an authored solid-liquid store (`enthalpy_body` with an enthalpy curve of four knots: sensible from 290 K, a 200 kJ/kg latent interval at 300 K, sensible above; not a measured material) heated by a 10 kW `heater` for 24 s | `h = Q t / m` at each of the 13 samples to 1e-7 J/kg, the temperature to 1e-10 K (300 K across the latent interval) and the liquid fraction to 1e-12; the store gains the heater's 240 kJ to 1e-7 J (`an_enthalpy_body_heats_through_latent_storage_without_an_apparent_capacity`) |
| `phase_change_conduction.json` | a 2000 J/K body at 400 K melts 1 kg of the same store through a `layer_conductor`: two planar layers of 10 and 20 mm over 0.1 m^2, each conductivity an authored table of temperature, with 0.002 m^2 K/W of contact resistance between them | at every sample the heat the body has lost is the store's enthalpy to 1e-5 J (the layers and the contact store none); above 20 kJ/kg the store stays at 300 K to 1e-10 K with the liquid fraction `(h - 20 kJ/kg) / 200 kJ/kg` to 1e-12; it ends between 0.75 and 0.9 liquid, and the ledger closes to 1e-5 J (`nonlinear_layers_heat_a_finite_phase_change_store_and_close_every_sample_energy`) |
| `friction_belt.json` | a block follows a slowly accelerating belt by static friction, breaks away when the acceleration exceeds the static limit, and catches it again as the lining warms | independent constant-acceleration segments: 3 m/s final speed, 2.875 m travel, 3 J of frictional heat and 12 J supplied by the belt |
| `stribeck_block.json` | a 2 kg block thrown at 3 m/s on a Stribeck lining (`friction_interface`, a dry law of fs-tribo): the coefficient is 0.35 at 3 m/s and grows toward 0.5 as the block slows; all 9 J become the lining's heat | the stopping distance from Simpson's rule on the law's own integral, the error falling about fourfold when the step halves; heat equal to the initial kinetic energy |
| `dragged_lining.json` | a Stribeck lining (`sliding_interface`) dragged at a prescribed 0.5 m/s under 40 N; its heat warms a 20 J/K pad that loses heat through a wall to 293.15 K | the law's traction mu(0.5) N along the slip and its work; the pad against the midpoint rule's closed recursion to 1e-10 K; the pad's heat plus the wall's equal to the work |
| `spun_puck.json` | a 0.5 kg puck (`rigid_network`) sliding at 2 m/s and spinning at 100 rad/s on a 1 cm `hertz_patch` under 5 N, mapped from its force and torque ports; its heat warms the ice | the last step's force and moment against a quadrature of local Coulomb friction over the Hertz pressure to 1e-3; both below their pure-slide and pure-spin values; the lost kinetic energy equal to the ice's heat |
| `bowed_mode.json` | one undamped 2 Hz mode of a string (`modal_structure`) rubbed by a bow (the interface's prescribed end) at 0.1 m/s through Coulomb friction (`friction_interface` reading the end of the string's flow): kinetic friction pushes the mode until it catches the bow, then it rides stuck | the closed forms: the catch at `sin w t1 = V w / Fk` and the heat of the slide; stuck, the position as the held effort gives it, `2 V tan(w s / 2) / w` per step of length `s` (2.2e-7 m past the continuous ride at 0.2 s, the held force's work on that gap booked as the interface's numerical loss); a 0.5 m/s bow, never caught, against the sliding solution |
| `two_slabs.json` | two 30 mm steel-like slabs at 400 K and 300 K (`conduction_body`, fs-conduction's backward-Euler finite-element body on a 4 x 2 x 2 box grid) exchange heat through a 0.5 W/K wall at their facing ends | the energy across the wall against the one-dimensional plane-wall series, at second order on 4 and 8 cells |
| [refrigerated_pan.json](refrigerated_pan.json) and [freezer_pan.json](freezer_pan.json) | One eighth of a 305 × 508 × 76 mm water pan with three insulated symmetry planes. Each exposed face exchanges heat with air at 10 W/(m² K) using its area mean. Keep the [water pack](../assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk) at its sibling path. | Check the three heat rates against area × film coefficient × temperature drop. Integrate the end-of-step rates over 200 s steps and compare with the octant's stored energy change. The [Observatory guide](../../apps/observatory/README.md) describes mesh sensitivity. No freezing or food safety prediction. |
| `two_slabs_trace.json` | the same two slabs joined face to face by a `trace_contact`: each facing end is a trace (one temperature and one heat load for every vertex of the face) and the heat crosses at fs-conduction's interface points through 8e-4 m^2 K/W, which is declared in the scene and not measured (the 0.5 W/K wall over the 20 x 20 mm face) | the energy across the contact and the least and greatest temperature of each slab and each contact face against fs-conduction's own matching contact on one mesh, within 1e-9 J and 1e-9 K on 4 and 8 cells |
| `two_slabs_mapped.json` | the same with the second slab meshed 3 x 3 across against 2 x 2, so the two faces do not match: `mapped` gives the budgets of fs-conduction's common refinement of the two faces; the 8e-4 m^2 K/W is again declared, not measured | the same quantities against fs-conduction's own non-matching contact on one mesh, within 1e-9 J and 1e-9 K on 4 and 8 cells |
| `two_blocks_atkins.json` | two 30 x 20 x 20 mm blocks at 305 K and 290 K joined by a `trace_contact` whose resistance is read from a measured card: the bare 6061-T6 joint of Atkins (NASA, 1964; lathe-cut faces of 0.30 um RMS, in vacuum) at 313 kPa and 297.5 K, from the pack in `atkins1964/`. The blocks' conductivity (167 W/m K) and volumetric heat capacity (2.4192e6 J/m^3 K) are declared in the scene, not measured and not from a card, and nothing checks that the blocks are the card's two surfaces | the reported resistance against the table the source prints, at 313 kPa, at 1123 kPa and midway between 70 kPa and 313 kPa, within 1e-12; and the run against the same scene with the printed 3.1606e-4 m^2 K/W typed in, within 1e-9 J and 1e-9 K |
| `two_blocks_atkins_following.json` | the blocks of `two_blocks_atkins.json` with a contact that follows its card: the card's `T` takes the mean of the two traces' temperatures and the card is asked at every interface point in every step. That card's resistance does not vary with temperature inside its span (289.35 K to 305.85 K), so no resistance moves; following adds the refusal of a state off the card | the run against `two_blocks_atkins.json`, within 1e-9 J and 1e-9 K; the two reported resistances against the declared one, within 1e-12; and block a from 330 K (faces' mean 310 K) refused at its first step with matdb's reason |
| `steel316_heated_bar.json` | a 40 x 20 x 20 mm bar of generic 316 stainless steel at 290 K, 20 W into one end for 60 s. Its conductivity is not typed: the bar names the scene material `steel316`, the NASA/TP-2010-216435 card in `steel316/`, whose k(T) rises from 12.99 W/m K at 273 K through 13.46 at 300 K to 15.14 at 400 K, and the bar steps by fs-conduction's Newton solve. The volumetric heat capacity is declared, the table's density times its specific heat at 300 K (3.7232e6 J/m^3 K), not the card's curve | the field's least and greatest temperature after each of 30 steps against fs-conduction stepping the same box with the source's printed table, equal to the bit; the 1200 J put in is stored, and the hot end passes the 300 K knot without leaving the table; 2000 W, which would carry the end past 400 K, is refused at the first step |
| `steel316_blocks_trace.json` | the slabs and declared 8e-4 m^2 K/W contact of `two_slabs_trace.json`, each slab of the same `steel316` card's k(T) with the bar's declared heat capacity, from 390 K and 290 K: both bodies step by fs-conduction's Newton solve and meet trace to trace | the energy across the contact and the least and greatest temperature of each slab and each contact face against fs-conduction's own contact on one mesh stepped by its Newton endpoint with the printed table, within 1e-6 J and 1e-6 K on 4 and 8 cells, and the same with slab b 3 x 3 across through the mapped contact; slab b from 300 K, a knot of the table, is refused at the first step |
| `steel316_enthalpy_bar.json` | the bar of `steel316_heated_bar.json` with no declared heat capacity: its heat capacity, density and conductivity are all the `steel316` card's. fs-conduction's enthalpy owner stores specific enthalpy on the chart of the card's Cp(T) (456.39 J/kg K at 273 K, 467.69 at 300 K, 502.87 at 400 K), and each node's mass is fixed by the card's density at 290 K, `reference_temperature_k` | the field's least and greatest temperature after each of 30 steps against fs-conduction's enthalpy owner prepared from the same card on the same box, equal to the bit; the reported density is the printed table's at 290 K; the 1200 J put in is stored; 2000 W is refused at the first step |
| `nickel_wire_heater.json` | a 1 m Nickel 200 wire of 2e-7 m^2 cross-section (`resistor_branch`) on a fixed 1 V for 60 s, its Joule heat into an `enthalpy_body` of the wire's own mass (the card's 8890 kg/m^3 times its volume). Its resistance is not typed: the wire names the scene material `nickel200`, the Special Metals SMC-061 card in `nickel200/`, whose resistivity rises from 9.6e-8 ohm m at 293.15 K through 1.30e-7 at 373.15 K to 1.85e-7 at 473.15 K, and fs-material's Ohmic node reads it again at the temperature the wire's heat port receives | the body's temperature after each of 120 steps against a hand backward step of the printed table at the logarithmic mean the body's port publishes, within 1e-8 K; the run crosses the 373.15 K knot; the reported resistance is the printed table's at the reported temperature; the same wire as a series `resistor` in a current loop turns the inductance's lost energy into the body's gain; 40 V is refused at the first step |
| `shell_s2_oil_line.json` | a 1 m line of 0.5 mm radius (`hydraulic_resistor`) on a fixed 1e5 Pa for 90 s, carrying Shell Heat Transfer Oil S2 while a 200 W `heater` warms an `enthalpy_body` of 0.1 kg of the same oil, the well-mixed inventory of a recirculating loop; the line's viscous heat goes into it too. Its resistance is not typed: the line names the scene material `s2oil`, Shell's May 2011 data sheet in `shell_s2/`, whose kinematic viscosity falls from 2.5e-5 m^2/s at 313.15 K through 4.7e-6 at 373.15 K to 1.1e-6 at 473.15 K, times its density there, and fs-material's laminar pipe reads it again at the temperature the line's heat port receives | the flow after each of 180 steps against `pi r^4 dp / (8 rho nu L)` from the printed tables at the reported temperature, within 1e-12 relative; the flow rises at every step and the run crosses the 373.15 K knot; the oil's stored change is the heater's work plus the line's heat; the last step's Reynolds number, by hand, is below 500; a 2 MW heater is refused at the first step |
| `struck_mode.json` | a 10 g stick at 2 m/s strikes one undamped 200 Hz mode (`modal_structure`, seen as 50 g at the strike) through a Hertz contact (`contact_interface`, fs-dcontact's power law `K x^1.5` reading the end of the mode's flow): the stick bounces back and the mode rings | the stick's, the mode's and the contact's energies against the stick's 0.02 J, to the settled reactions' defect per contact |
| `torsion_pendulum.json` | a 0.002 kg m^2 wheel (`inertia`) on a `torsion_spring` of 5 N m/rad, turned from rest by a constant 0.4 N m (`torque`) | the midpoint rule for the same shaft over 5000 steps: the speed and the twist to 1e-9 of their scale; the wheel's angle is minus the wire's twist to 1e-12 rad and stays between 0 and twice torque / stiffness; the motor's work is the stored energy to 1e-10 of scale (`an_rlc_loop_and_a_driven_torsion_pendulum_follow_the_same_law_in_their_own_units`) |
| `dc_motor.json` | a DC motor across three domains: a 12 V supply, winding inductance and resistance in a current loop, a gyrator to a rotor with a viscous bearing, and both heats into one case | the monolithic midpoint rule for the two coupled equations, the supply's energy against stored energy plus heat |
| `rlc_loop.json` | a `capacitor` of 1e-4 F charged to 1e-3 C rings down through a 0.01 H `inductor` and a 2 ohm `resistor`, whose heat warms 1 J/K of air | the midpoint rule for the same loop over 2000 steps: the current to 1e-9 of its peak scale and the charge to 1e-9 of the first charge; the energy the loop has lost, more than half of the first, is the air's heat to 1e-10 of the first energy (the same test as `torsion_pendulum.json`) |
| `parallel_rlc.json` | a current source drives a capacitor, inductor and resistor in parallel; all Joule heat warms the case | independent coupled voltage/current equations, source work, electrical storage and heat |
| `nonlinear_rlc.json` | the same topology with voltage-dependent capacitance and flux-dependent inductance, crossing both curves' knees | independent charge/flux differential equations, original constitutive energies and Joule heat |
| [m19_discharge.json](m19_discharge.json) | A nonlinear coil discharges into 2 Ω. The resistor heats a 0.1 J/K case. | [Fourteen M19 points](../../docs/MATERIAL_DATA_INVENTORY.md#electrical-steel-and-magnet-conditions), independent integrals for elapsed time and magnetic energy, reversed current and support refusal in `apps/observatory/tests/system-runner.test.mjs`. |
| [solder_reflow.json](solder_reflow.json) | Heat three 14 mg samples from 440 K at 0.25 W each. Compare SAC305 and two Sn63Pb37 solid heat capacities. | At each time the input energy determines the solid, two-phase or liquid state from the [heating charts](../../docs/MATERIAL_DATA_INVENTORY.md#solder-heating-comparison). |
| [solder_solidification.json](solder_solidification.json) | Cool the three samples from 500 K on a shared block. The [14 mg data](../../docs/MATERIAL_DATA_INVENTORY.md#solder-solidification) give the latent heat released on cooling. | The block gains the samples' lost energy. The recorded heat through each link determines the sample temperature and remaining liquid fraction. |
| [thermal_coupon.json](thermal_coupon.json) | A 30 mW heat input on one face of a 2 mm slab. [Sn63Pb37](../material-discovery/solder-sn63pb37-lloyd-1995.json) starts at 306.95 K, with conductivity and volume heat capacity held fixed. | The Observatory system test compares both face temperatures with the insulated-slab cosine series at three [measured states](../../docs/MATERIAL_DATA_INVENTORY.md#heat-flow-through-solid-and-liquid-sn63pb37) and checks the 0.09 J energy change. |
| [steel_loss_calorimeter.json](steel_loss_calorimeter.json) | [50PN-470 sample loss](../material-discovery/steel-50pn470-kang-ahn-2026.json) at 0.6 T and 60 Hz heats an illustrative 0.5 J/K fixture connected to a 293.15 K bath. | `apps/observatory/tests/system-runner.test.mjs` checks each temperature against `ΔT = (P/G)(1 − exp(−Gt/C))` at 60 and 400 Hz and refuses the gap at 150 Hz. Constant measured watts, no feedback or inferred sample temperature. |
| `battery_discharge.json` | a `battery` with a flat 12 V open-circuit curve (illustrative values, not a measured cell): 3600 C behind a 0.05 ohm series resistance and a 0.02 ohm / 100 F polarization pair on a 1 F bus, at 0.9 state of charge, discharging into a 1.93 ohm `resistor_branch` for 10 s, each resistance heating its own body | the stationary discharge in closed form at i = 12 V / 2 ohm: the remaining charge and state of charge, both capacitor charges, the polarization, bus and terminal voltages, the terminal current, the cell's two heat rates R i^2 and the three bodies' temperatures 300 K + R i^2 t / C, to 1e-9 of scale; the ledger closes to 1e-9 J (`a_flat_battery_holds_its_stationary_discharge_and_heats_each_body_by_its_resistance`) |
| `transformer_coupled_loops.json` | a `kirchhoff_circuit` netlist: 10 V on port 0 across the primary of a 2:1 ideal transformer whose secondary drives a 1 ohm resistor and a 2 H inductor, coupled by a 1 H mutual inductance to a 3 H inductor closed through 0.5 ohm; each resistor heats a 40 J/K body | the midpoint rule for the two coupled loop currents, solved independently over 100 steps of 0.1 s: both flux linkages, the source current (the secondary's mean current over the ratio), the second loop's heat rate and both bodies' temperatures, to 1e-9 of scale; the ledger closes to 1e-9 J (`coupled_inductors_behind_a_transformer_follow_the_midpoint_rule`) |
| `motor_drive_buck.json` | a `motor_drive` (illustrative values): a battery on a sloped open-circuit curve, 11 V empty to 12.6 V full, feeds through a lead a four-switch converter run as a synchronous buck at half duty (5 ms period, with the switches' output capacitances) and a motor whose rotor (0.4 kg m^2) and stator (0.8 kg m^2) are both free, from 30 and 2 rad/s, for 0.7 s; every heat port is held at 300 K | no torque acts on either shaft, so the two momenta sum to their start to 1e-12 while the drive turns the shafts apart; the reported speeds and relative speed are the momenta over the inertias to 1e-9; the ledger closes to 1e-9 J (`free_shafts_keep_their_momentum_through_a_switching_program`) |
| `engine_one_cylinder.json` | one cylinder of a four-stroke engine (`engine_cylinder`, illustrative values for a 0.5 L spark-ignition cylinder: 86 mm by 86 mm, 10:1, 1.2 kJ of fuel heat a cycle) turns a 0.2 kg m^2 `inertia` against two `rotary_damper`s, its bearings and a generator, for 0.6 s; written with units (`frankensim.system.v1`). The burn is a Wiebe curve the file gives, not a computed flame. Change `compression_ratio` and run it again to see what it does to `last_cycle_efficiency`; `cylinder.volume_m3` and `cylinder.pressure_pa` of the samples are the pressure-volume loop | efficiency below the ideal `1 - r^(1 - gamma)` and rising from 6:1 to 10:1 in both models; other scenes in `tests/system_command/engine.rs` check the Otto and diesel formulas and fs-system's own engine. No measured engine is compared; species and emissions are not modelled |
| `engine_methane_emissions.json` | the same cylinder burning methane, with 1 kJ of fuel heat a cycle: `closed_cycle.emissions` adds fs-gas's finite-rate GRI-Mech 3.0 NO and NO2 at the lean mixture whose burn releases that heat in the charge (an equivalence ratio between 0.55 and 1; the 1.2 kJ of the other example would be near stoichiometric once the charge warms), with one burned zone and with four. Change `burn_start` to see what spark timing does to `emissions.no_ppm` | the burn releases the declared heat at the mixture a hand calculation gives; a later spark gives less NO; NO stays above its equilibrium value where the exhaust opens; nitrogen atoms balance (`tests/system_command/engine.rs`). Ungraded: no measured engine map is compared; soot is not computed |
| `synchronous_drive_gears.json` | a battery, a three-phase inverter and a synchronous motor under speed and current control (`synchronous_drive`, illustrative values) turn a 0.05 kg m^2 shaft and a brake through steel gears with 20 and 40 teeth (`gear_pair`, stiffness from the ISO 1996 method C card) for 3 s, on a rubber motor mount; written with units. Battery, power stage, motor, gearbox and brake each warm by the heat that goes into them. To try other gears, replace `pack` by the teeth, sizes and a `mesh_stiffness` of your own | output at half the motor's speed and twice its torque; the energy the battery and the other stores give up is the work and heat reported; `tests/system_command/synchronous_drive.rs` also doubles the ratio and holds the output still, which runs the motor into its 8 A limit. No measured motor is compared; resistances do not change as the parts warm |
| `hydraulic_accumulator.json` | an `accumulator` of 1e-9 m^3/Pa holding 0.2 L (200 kPa) is fed 0.1 L/s by a `flow_source` and drains through a `hydraulic_resistor` of 1e9 Pa s/m^3 to a far end held at zero pressure; the resistor's heat warms 50 J/K of oil | the midpoint rule for `C p' = J - p / R` over 2000 steps: the pressure and the volume to 1e-9 of their size; the supplied work, the resistor's heat and the oil's stored heat to 1e-9; the store's volume and pressure, the drain's flow, heat rate and heat, the supply's energy and the oil's temperature equal, bit for bit, those of the electrical scene with the same values (`an_accumulator_drains_through_a_hydraulic_resistor_as_the_electrical_node_does`) |
| `carreau_pipe.json` | a shear-thinning liquid (an illustrative Carreau-Yasuda law, no measured material) driven through a 5 mm pipe by 10 kPa; all of the viscous heat warms the liquid's 0.2 J/K, whose Arrhenius shift thins it, so the flow rises as it warms | the Rabinowitsch-Mooney integral of the same law at the temperature the pipe read, to 1e-7; supply work = pipe heat = the liquid's stored heat |
| `geared_oscillator.json` | an ideal 2.5:1 transformer couples a mass to an anchored spring | reflected stiffness `ratio² × stiffness`, the midpoint oscillation phase and conserved energy |
| `projected_suspension.json` | a real 3-D rigid body suspended by a scalar spring along an oblique direction through a rectangular power map | the projected oscillator, free transverse motion, signed/scaled transmissions and energy closure |
| `anisotropic_damping.json` | a 3-D rigid body slowed by a full damping tensor; off-diagonal terms induce transverse motion and every lost joule heats the case | independently diagonalized decay modes, position, last-step forces and kinetic-to-thermal energy transfer |
| `port_hamiltonian_oscillator.json` | the driven oscillator written as port-Hamiltonian matrices and stepped by the exact held-input owner of fs-system; its damping work warms a case | the closed form of `m q'' + c q' + k q = F` to 1e-12 of scale after 500 steps (2e-16 measured), where the element-built oscillator is about 3e-6 m off; supplied work = stored energy + heat to 1e-12 J |
| `rack_and_pinion.json` | one pinion inertia carrying a motor torque and a bearing directly, and a rack's spring, friction and load through the pinion radius: three members of one join, each behind its own ratio | the midpoint rule for the pinion's one equation with the reflected stiffness and friction; motor work, the load's received work and the heat |
| `variable_transmission.json` | a 0.02 kg m^2 rotor at 1 rad/s and a 400 N/m spring extended 10 mm, joined by an ideal transformer (`modulated_transformer`) whose ratio is a prescribed signal: it falls from 0.02 to 0 in the first 0.5 s, stays 0 until 1 s, and falls to -0.02 by 2 s | an independent integration of the same ratio, one rotation in energy coordinates for each of the 512 steps: the rotor's angle and speed, the spring's extension and the transformer's last ratio, effort and flow to 1e-10; the 0.03 J of rotor and spring kept to 1e-11 J with no dissipation (`a_signal_modulated_transmission_matches_the_changing_ratio_rotation`) |
| `pneumatic_cylinder.json` | a 2 l tank of air at 6 bar feeds a cylinder through a valve; the piston pushes a spring and the outside pressure out by 104 mm; the tank cools to 281 K as it empties, the chamber warms to 325 K as it fills and gives heat to the barrel, which also takes the seal's friction | an independent RK4 integration of the cylinder's seven equations (4.9e-9 at 3 s, second order in mid-stroke), conservation of the gas, and the force balance at rest |
| `n2_gas_spring.json` | a 1 kg piston rings on 0.1 L of insulated N2 (`gas_cavity`, the gas of the seed McBride NASA-9 and species packs in `n2/`) held at 90 kPa by 90 N | the adiabatic period from the NASA-9 γ at 300 K with its amplitude and step corrections, to 1e-6; the ledger closes |
| `damped_pair.json` | two rigid bodies in three dimensions closing at 2 m/s on a viscous connector, stepped by the fs-mbd network owner (`rigid_network`); a quarter of the connector's heat warms a shell, half an oil bath, the rest goes to the air | the closed form: each momentum decays as `exp(-0.7 t)`, the heat is `2 (1 - exp(-1.4 t))` J, split 25 / 50 / 25 |
| `damped_pair_lining.json` | the damped pair with all of its connector heat routed into the first of three steel cells of 5 J/K (`thermal_timeline`, the fs-thermal enthalpy timeline), joined in a row by 1 W/K: the heat enters the first cell and spreads along the lining | the closed form: the lining stores the pair's heat `2 (1 - exp(-1.4 t))` J to 1e-9 J, the cells warmest first |
| `viscoelastic_mount.json` | two rigid bodies at rest on a mount with viscous damping and one Maxwell branch stretched by 0.5 m (`viscoelastic_network`, the fs-mbd relaxation owner): the stored 0.21 J sets the bodies moving and heats the casing | the pair's own two equations integrated independently: relative speed, branch energy and heat |
| `steel_flywheel.json` | a steel disc 200 mm across and 20 mm thick whose mass and inertia are not typed: it is a `solid`, a cylinder of the AISI 1018 supplier-guide card in `steel1018/` (7861 kg/m³), so it weighs 4.94 kg with 0.0247 kg m² about its axis; 1 N m spins it up from rest for 1 s | the card's printed 0.284 lb/in³; the cylinder's mass and inertia at that density; `omega = tau t / I`, 40.5 rad/s, and the torque's 20.2 J of work, all of it stored; the same body as a tube, a cuboid, a sphere and an ellipsoid against their closed forms (tests/system_command/solids.rs) |
| `glass_flywheel_hot.json` | the same disc in soda-lime silica glass (the NIST SRM 1826b card in `glass1826b/`, 2548.668 kg/m³ at 293.15 K), 1.60 kg, given `temperature_k` 373.15: the disc freely expanded by the card's 9.6e-6 /K over the 80 K rise, so its inertia about the axis grows by 0.154 % to 0.00802 kg m² while its mass stays put; 1 N m for 1 s spins it to 124.7 rad/s | the certificate's density; the strain 7.68e-4; mass bits equal to the cold disc's; the inertia scaled by (1 + strain)^2 and the volume by (1 + strain)^3; the spin of the expanded disc; refusals for a temperature on a state with no temperature coordinate, a negative temperature and a coefficient off its card (tests/system_command/solids.rs) |
| `self_heating_damper.json` | the damped pair with all of its heat in 1 J/K of damper fluid, whose temperature thins the damper by an Arrhenius shift: the damping falls to 0.81 of its value as the fluid warms by 0.93 K | the exact recursion of the scheme (damping held over each step at the temperature the step began with) to 1e-11, and first-order convergence to the coupled differential equations |
| `quarter_car.json` | a car body and wheel on a suspension spring and shock absorber, a tyre spring driven over a 30 mm bump; 70 % of the shock's heat warms it, the rest goes to the air | the ledger: road work = mechanical energy + heat, and the 70/30 split |

## Compare engine-out NOx at two spark timings

Run `frankensim system examples/system/engine_methane_nox.json`. Change
`burn_start` from `-20 deg` to `-5 deg` and repeat. The prescribed speed
is 2500 rpm. Compare the work per cycle and the one-zone and four-zone
wet ppm at 140° past combustion TDC. Use `--json` before `system` for
`elements[].emissions.trace` with crank angle, zone temperatures,
finite-rate NO and NO₂, and equilibrium NO. A zero zone temperature marks
gas that has yet to burn. This optional chemistry can take much longer
than the shaft calculation.

In `closed_cycle.emissions` set `fuel` to `methane` or `natural_gas`.
Give natural gas a `composition` in mole fractions, for example
`{"methane":0.935,"ethane":0.035,"propane":0.007,"nitrogen":0.015,"carbon_dioxide":0.008}`.
Set `zones` from 2 to 12 and `egr_mass_fraction` from 0 to 0.35.
Use a fuelled Wiebe burn, a wall temperature and at least one full
four-stroke cycle. The comparison takes the observed charge temperature
and last cycle's mean shaft speed. A stated `equivalence_ratio` from
0.55 to 1.55 gives the gas model its own energy. `fuel_energy_per_cycle`
still drives the shaft. To infer the lean mixture from that heat instead,
omit `equivalence_ratio` as in `engine_methane_emissions.json`.

The example also supplies `closed_cycle.pt_rh_temperature`. Try 350 K
and 750 K with `equivalence_ratio` set to 1.05. Compare `emissions.nox_ppm`
and `emissions.outlet_nox_ppm` before and after the fitted Pt-Rh catalyst.
Its conversion uses the multi-zone inlet. The temperature stays fixed.
Omit `pt_rh_temperature` to report only the engine. These results are
ungraded. The model does not compute soot, catalyst warm-up or a measured
tailpipe rating.

## Dry friction and prescribed motion

`friction_belt.json` puts a 2 kg block on a belt under 20 N of normal
force. The static coefficient is 0.5 and the kinetic coefficient is 0.2.
At first the belt accelerates at 4 m/s², requiring 8 N, so the block stays
stuck. The second ramp needs 16 N, exceeding the 10 N static limit; the
block slips with 4 N of friction. Once the belt holds 3 m/s, the block
catches it at 1.25 s. At 1.5 s the block has travelled 2.875 m, the lining
has received 3 J and warmed by 0.06 K, and the belt has supplied 12 J.
These are outputs of the coupled equations, not inputs in the scene.

The `slider` has power ports `a` and `b` and a thermal port `heat`.
`slip_m_s`, when needed initially, is velocity at `a` minus velocity at
`b`; it must agree with the connected bodies' initial velocities. Zero
starts stuck. The report gives the same physical slip, a numeric `stuck`
flag (1 or 0), force on side `a`, and the last step's heat rate.

An accelerating prescribed end needs both its step mean and endpoints.
`velocity_source` publishes those through `p` and the signal `span`.
The slider declares `"prescribed_ends": ["b"]`, creating `span_b`, and
the scene connects the belt to `friction.b` and its signal to `span_b`.
A direct boundary can instead prescribe `velocity_m_s` on the end and
the same waveform on its span; the span takes endpoint values. A direct
boundary publishes no event schedule, so its table knots must align with
steps; `velocity_source` lets the kernel land on those knots. An untold
prescribed end is held during each step. Error-controlled stepping does
not cover sliders; use a fixed `step_s`. Coefficients and normal force
are constant authored inputs. This is ideal dry friction without contact
geometry, impact or material-card claims, and switching steps are first
order.

`stribeck_block.json` uses `friction_interface` instead, which steps a dry
law of fs-tribo: `coulomb`, `velocity_dependent`, `stribeck`, `hyperbolic`,
`shifted_power`, or the measured rosin fit by its name,
`"rosin_woodhouse_galluzzo_2025_eq13"`. Its ports and `slip_m_s` read as
the slider's. The law's coefficient here is 0.2, plus 0.3 decaying as a
Gaussian of the speed over 0.5 m/s, plus 0.05 per m/s. The block stops where
`(m / N) ∫ v / μ(v) dv` from 0 to 3 m/s puts it: each sliding step takes
the law's traction at the step's mean slip, and the step the stop falls in
is shortened to end at it. A moving surface under a `friction_interface`,
such as a belt, is a prescribed end (`{"prescribe": "friction.b",
"velocity_m_s": 1.0}`) or a `velocity_source` joined to the end. A
`friction_interface` has no span; either end is held over each step, so
give an accelerating end short steps. Fixed `step_s` only.

`bowed_mode.json` rubs a `modal_structure` with one. A modal structure
steps its modes exactly under the effort held over a step, so the end of
its flow does not follow the midpoint relation; each attachment tells that
end, and the interface reads it on the side it names in `reads_ends`
(`["a"]` here). The kernel wires the end input and refuses an interface
beside such a neighbour that does not read it. The string's modes,
damping and mode-shape weights are authored; nothing is solved from its
geometry.

A `modal_structure` can instead give a lumped `network`: a stiffness
and a mass over its degrees of freedom, and optional Rayleigh damping
`[a, b]`. fs-nlmodal solves its modes, and the attachments and the
`start` are written per degree of freedom:

```json
"chain": {"kind": "modal_structure", "sample_rate_hz": 1000,
          "network": {"stiffness": [[600.0, -200.0], [-200.0, 200.0]],
                      "mass": [[1.0, 0.0], [0.0, 0.5]],
                      "rayleigh": [0.5, 0.001]},
          "start": {"displacement": [0.0, 0.01]},
          "attachments": {"tip": {"domain": "translation",
                                  "weights": [[0.0, 1.0]]}}}
```

`dragged_lining.json` uses `sliding_interface`: the same laws, with the
motion prescribed instead of solved. A lining is dragged at a constant
`slip_rate_m_s` of [0.3, 0.4] m/s under 40 N, and nothing in the scene
moves. The interface turns that motion's work into heat on its `heat`
port, joined to the pad as a heater would be, and reports the traction
from its signal output `traction`. The work is the interface's own
account, so the ledger closes with the pad's heat and the wall's.

[`sliding_work.json`](sliding_work.json) holds a ring and block at 120 N
and 0.5 m/s for an illustrative ten seconds of steady sliding. The
[dry interface](../../data/matdb/seed-v1/kowalski-2025-engjl250-gbz12-bronze-dry-interface/interface.tsv)
gives μ = 0.186 at the end of a 1,200 s test. The friction force is
22.32 N. Multiplying by 5 m gives 111.6 J, enough to raise the ideal
20 J/K receiver by 5.58 K. Neither the heat capacity nor its starting
temperature is a measurement of the test fixture. The Coulomb law needs
a static coefficient, set equal to the kinetic value here. Nonzero imposed
slip never calls on it. This example predicts no breakaway threshold.

`spun_puck.json` rubs a rigid body on a `hertz_patch`: one circular patch
whose slip and spin friction fs-tribo solves together. Its `wrench` port
takes `[v_x, v_y, radius_m w]`, the patch's slip and its radius times its
spin. A `power_map` of members builds that from the puck's `force0` (its
velocity) and `torque0` (its spin), each through its own matrix, negated
because the map hands the patch minus the mapped flow:

```json
{"power_map": [[{"port": "puck.force0",
                 "matrix": [[-1, 0, 0], [0, -1, 0], [0, 0, 0]]},
                {"port": "puck.torque0",
                 "matrix": [[0, 0, 0], [0, 0, 0], [0, 0, -0.01]]}],
               "patch.wrench"]}
```

The patch sits at the puck's centre of mass, so its force does not tip
the puck; a contact arm `r` adds `r x t1` and `r x t2` to the torque
port's rows. A spinning patch slides more easily, and a sliding one spins
more easily, than either alone. The run stops before the puck does: a
step in which the slip or the spin would reverse is refused.

## Rigid bodies from a physics owner

`damped_pair.json` is the first scene whose element is not a lumped law of
`fs_system::elements` but a physics owner behind the Component contract: a
`rigid_network` lowers to `fs_mbd::component::network::ViscousNetwork`, which
steps rigid bodies in three dimensions and their viscous connectors with the
fs-mbd owner's own splitting. Its ports carry three components: `force<i>`
takes the world force on body `i` and `torque<i>` (for the bodies named in
`torque_ports`) the torque in that body's axes, each prescribed with an array
of three waveforms; `heat<e>` is routed like a damper's heat. The report
gives every body's position, velocity, orientation and angular velocity and
every connector's mean heat rate over the last step. Both network types can
use error-controlled stepping with the complete native accounts described
below; `adaptive_suspension.json` demonstrates a rigid carriage and spring.

A body can be described instead of weighed. In `steel_flywheel.json` the
body gives a `solid` with three parts:
- a card pack;
- the card's coordinates (`state`, written as the material-discovery
  examples write them);
- a shape, centred on the body's origin along its axes: `sphere`
  (`radius_m`), `cuboid` (`sides_m`), `ellipsoid` (`semiaxes_m`) or
  `cylinder` (`radius_m`, `length_m` along the body's z, and `inner_radius_m`
  for a tube).

The mass and the principal inertia are the shape's closed-form volume
moments times the density that the card gives at that state, compiled by
`fs_mbd_material::resolve_body`. A `mass_kg`, a `principal_inertia_kg_m2` or
a density beside a solid is refused. For each such body, the report's
`solids` gives the pack, card and density-receipt hashes, the density, the
volume, the mass and the inertia. The pack in `steel1018/` was compiled from
the seed card by
`cargo run -p xtask -- matdb-pack --manifest data/matdb/seed-v1/steel-1018-onlinemetals-reference/manifest.tsv --material-state "AISI 1018 carbon steel, UNS G10180" solid "cold-finished bar" 0 --out steel-1018.fsmcdpk`
(27115 bytes; two builds were byte-identical).

A solid may add `temperature_k`, as `glass_flywheel_hot.json` does. The body
is then freely expanded from the state's temperature to that one, by the
card's linear expansion coefficient integrated along the way, and keeps its
mass. The state needs a `T` or exactly one `absolute-temperature`
coordinate, and nothing else in it changes. The report's `solids` adds the
two temperatures, the strain, the expanded volume and the expansion's receipt
hashes. The seed manifest maps the certificate's coefficient to
`linear_thermal_expansion_coefficient`, the name fs-material's expansion path
reads. The pack in `glass1826b/` was compiled from the seed card by
`cargo run -p xtask -- matdb-pack --manifest data/matdb/seed-v1/glass-soda-lime-srm-1826b-nist/manifest.tsv --material-state "Soda-lime silica glass SRM 1826b" solid "NIST SRM 1826b certified specimen" 0 --out glass-srm-1826b.fsmcdpk`
(4080 bytes; two builds were byte-identical).

A `trace_contact` takes its resistance from a card in the same way:
`pack`, a compiled interface pack beside the scene, and `state`, the point
the card is read at, in place of `resistance_m2_k_w` and `source`
(`two_blocks_atkins.json`). The card is read once: the resistance does not
follow the faces' temperatures unless the contact says so (below). The
Atkins card's two axes,
`normal_pressure` and `T`, are plain coordinates in pascal and kelvin, so
the state gives them with the kind `legacy`. The report's `card` member
gives the pack, card, claim and receipt hashes, the state and the
resistance. The pack in `atkins1964/` was compiled from the seed card by
`cargo run -p xtask -- matdb-pack --manifest data/matdb/seed-v1/atkins-1964-al6061t6-lathe-0p30um-vacuum-interface/manifest.tsv --out al6061t6-lathe-0p30um-vacuum.fsintpk`
(6753 bytes; two builds were byte-identical).

`two_blocks_atkins_following.json` is that scene with `"follows": "T"` on
the contact: the card's coordinate `T` takes the mean of the two traces'
temperatures at each interface point, and the card is asked there, and at
every pair of facing trace points, in every step, with `state` as the
reference point the contact is built at. The Atkins claim is a curve over
`normal_pressure` alone; `T` is only in its validity, 289.35 K to
305.85 K. So no resistance moves in this scene and its numbers are the
read-once example's. What following adds here is the check: a step in
which the card is asked outside that span is refused with matdb's reason,
where the read-once contact goes on with the declared value. The report
adds `min_resistance_m2_k_w` and `max_resistance_m2_k_w` over the
interface points at the last step's end. No committed card's contact
resistance varies with temperature; the moving resistance in the tests is
a card authored for them, and it is named as authored there.

A `conduction_body` takes its conductivity from a card through the scene's
`materials` section: `material` names a material whose declaration has a
`conductivity_property`, in place of `conductivity_w_m_k`
(`steel316_heated_bar.json`). The body takes that material's k(T) curve
over the declared span, `temperature_min_k` to `temperature_max_k`, and the
start temperature must lie on it. A curve that varies steps on
fs-conduction's Newton path, `ConductionBody::temperature_dependent`, under
`newton` (`max_iterations`, `residual_rtol`, `residual_atol_j`; by default
the owner's 32, 1e-10 and 1e-10 J). A step that would carry any point off
the curve is refused, and the scene does not move. With
`volumetric_heat_capacity_j_m3_k` declared, only the conductivity comes
from the card, because the owner stepping the body holds its heat capacity
fixed. Its ports and traces are any body's, so two such bodies meet
through a `trace_contact` (`steel316_blocks_trace.json`). A body that omits
`volumetric_heat_capacity_j_m3_k` takes the card's heat capacity and
density as well (`steel316_enthalpy_bar.json`): fs-conduction's enthalpy
owner stores specific enthalpy on the chart of the card's Cp(T), each
node's mass is the card's density at `reference_temperature_k` times its
volume, fixed for the run, and a `trace_contact` refuses it. The report
binds each to its material under `material_bindings`. The NASA card names its properties and
state coordinates as the seed manifest maps them (`thermal-conductivity`,
`source-generic-316-identity`, ...). The pack in `steel316/` was compiled
from the seed card by
`cargo run -p xtask -- matdb-pack --manifest data/matdb/seed-v1/stainless-316-nasa-tp216435/manifest.tsv --material-state "Type 316 stainless steel, generic" solid "unspecified product form and heat treatment" 0 --out stainless-316-nasa.fsmcdpk`
(15569 bytes; two builds were byte-identical).

An electrical `resistor` or `resistor_branch` takes its resistance from a
card the same way: `material` names a material whose declaration has a
`resistivity_property`, with `length_m` and `area_m2` in place of
`resistance_ohm` (`nickel_wire_heater.json`). The resistivity is resolved
once at `temperature_min_k` and the declared state, and fs-material's Ohmic
node, `MaterialOhmicNode` behind `OhmicResistor`, reads the card's
`rho(T) L / A` again at the temperature the heat port receives in every
trial, so the wire's resistance follows whatever heats it. A temperature
outside the declared span is refused, never extrapolated. The report adds
the temperature the heat port received in the last step and the resistance
there, and lists the resistivity's receipt with the material's. Fixed
geometry: no thermal expansion, skin effect or contact resistance. The pack
in `nickel200/` was compiled from the seed card by
`cargo run -p xtask -- matdb-pack --manifest data/matdb/seed-v1/nickel-200-annealed-special-metals-2006/manifest.tsv --material-state "Nickel 200, UNS N02200" solid "annealed" 0 --out nickel-200-annealed.fsmcdpk`
(31277 bytes; two builds were byte-identical).

A `hydraulic_resistor` takes its resistance from a card too: `material`
names a liquid whose declaration has a `dynamic_viscosity_property`, or a
`kinematic_viscosity_property` (the viscosity is then that times the
declaration's `density_property`), with `radius_m` and `length_m` in place
of `resistance_pa_s_m3` (`shell_s2_oil_line.json`). The claims are resolved
once at `temperature_min_k` and the declared state, and fs-material's
laminar pipe, `MaterialLaminarPipe` behind `LaminarPipeComponent`, resolves
them again at the temperature the heat port receives in every trial: the
flow is `pi r^4 dp / (8 mu L)` with the card's viscosity there, and all of
the viscous heat leaves through `heat`. A temperature outside the declared
span is refused, never extrapolated. The report adds the temperature the
heat port received in the last step and the viscosity there, and lists the
viscosity's receipts with the material's. Laminar flow is assumed, not
checked: no Reynolds number, entrance length or wall slip. The pack in
`shell_s2/` was compiled from the seed card by
`cargo run -p xtask -- matdb-pack --manifest data/matdb/seed-v1/shell-heat-transfer-oil-s2-2011/manifest.tsv --material-state "Shell Heat Transfer Oil S2" liquid "May 2011 typical mineral heat-transfer oil; aged oil excluded" 0 --out shell-heat-transfer-oil-s2-2011.fsmcdpk`
(16604 bytes; two builds were byte-identical).

`viscoelastic_mount.json` uses the second fs-mbd owner,
`fs_mbd::component::relaxation::RelaxationNetwork`, through a
`viscoelastic_network`. Its connectors may carry Maxwell `branches`: a
stiffness on each axis, a `relaxation_time_s` (without one the branch never
relaxes) and a starting `extension_m` or `twist_rad`. A branch is a rate law
in its first body's axes: it stores the integral of the relative velocity
it has seen, less what has relaxed, and is not a spring with a rest
geometry. The report adds each branch's stored energy,
`connector<e>.branch<b>.energy_j`. A connector with `"drive": "body"` or
`"world"` has an actuator: ports `drive<e>` and `couple<e>` take the force
and couple it holds on the connector's second attachment, three waveforms
each, in the first body's axes or in world axes, and the work it does is
that boundary's account in the ledger.

`damped_pair_lining.json` gives the pair's heat to a second physics owner:
a `thermal_timeline` lowers to `fs_thermal::component::ThermalTimeline`,
the enthalpy timeline of fs-thermal, whose cells, links and boundaries are
stepped by that owner's explicit rule. Each cell named in `ports` has a heat
port `cell<id>`, joined or routed to like a heat capacity's `heat`. A
boundary that exchanges heat (a film, a reservoir or a source) needs the
port `environment`, whose temperature is prescribed and not read; its
ledger row is the heat that crossed the boundaries. `events` make and break
links and replace boundaries at later times; every cell is born at the
start. Fixed `step_s` only; the kernel also cuts steps to the owner's
stability bound and to event times. No checkpoint codec.

## Heat generated between bodies

`heated_plane.json` puts a heat source on a `heat_node`: a thermal node that
stores nothing, joined to each of its bodies by a conductance
(`conductances_w_k`, one per body; ports `body0`, `body1`, ...), with a port
`source` for the heat put into the node. Its temperature is fixed by its
balance, `T = (P + sum G_k T_k) / sum G_k`, and each body receives
`G_k (T - T_k)`. A hot body therefore gives heat up through the node while a
cold one takes the source's and its neighbour's, with no fraction written
anywhere. This is the plane a sliding interface generates its heat on, a
thin heater between two parts, or a glue line.

- Join each `body<k>` to a `heat_capacity` (or prescribe its
  `temperature_k`), and join a `heater` to `source` or prescribe
  `heat_rate_w` there. With `plane.body1` prescribed at 300 K in place of
  the disc, the pad settles at `300 K + P / G1 = 305 K`, where it exchanges
  nothing, and goes on stepping there.
- `temperature_k` on the element is optional and is not a state. With a
  heater on `source` the node's temperature is solved in a loop, and this is
  where that solve starts. Every part of this scene's loop is linear, and
  its report is the same to the byte from 250, 301, 325, 600 and 5000 K; in
  a loop with a part that is not linear the result would depend on the
  start within the solve's tolerance. Without it such a scene is admitted
  and its first step refused (exit 4), naming the heater's port.
- The node reports `temperature_k`: what its balance gave in the last step.

## Temperature feedback

`self_heating_damper.json` closes a loop between two owners with nothing
written for the pair: the damper's heat warms a `heat_capacity`, and that
temperature sets the damper's viscosity.

- Every `heat_capacity` has a signal output `temperature`: its temperature at
  the start of the step. `{"signal": "fluid.temperature", "to": [ports]}`
  copies it to signal inputs.
- A network with a `shift` has one signal input `temperature<e>` per
  connector. The shift is `a_T = tau(T) / tau_ref` from the fs-material
  owner, as `{"arrhenius": {activation_energy_j_mol, reference_k, valid_k}}`
  or `{"wlf": {c1, c2_k, reference_k, valid_k}}`; a temperature outside
  `valid_k` refuses the step. In a `rigid_network` it multiplies each
  connector's damping; in a `viscoelastic_network` it multiplies the damping
  and every relaxation time, and leaves the stiffnesses alone.
- A `temperature<e>` input can also be held from outside with
  `{"prescribe": port, "temperature_k": T}`, for an isothermal run away from
  the reference temperature.

The damping is held over each step at the temperature the step began with,
so the feedback is first order in the step: halving `step_s` halves the
distance to the solution of the coupled equations. The heat itself is still
accounted exactly by the ledger at any step.

## Error-controlled stepping

`adaptive_oscillator.json` starts with a maximum interval of 0.5 s and asks
the kernel to choose the interval from explicit tolerances. Its 1 kg mass and
4 N/m spring oscillate about the 0.1 m equilibrium set by a 0.4 N force. The
frequency is therefore 2 rad/s. Tightening the tolerances improves the phase
relative to this independent analytic solution while the energy ledger still
closes.

The optional top-level `adaptive` object supplies `order`, `min_step_s`,
`max_attempts` and a `tolerances` object keyed by `element.state_field`:

```json
"adaptive": {
  "order": 2,
  "min_step_s": 1e-12,
  "max_attempts": 32,
  "tolerances": {
    "block.position_m": {"absolute": 1e-5, "relative": 0},
    "block.velocity_m_s": {"absolute": 1e-5, "relative": 0},
    "spring.extension_m": {"absolute": 1e-5, "relative": 0},
    "drive.energy_in_j": {"absolute": 1e-6, "relative": 0}
  }
}
```

Every dynamic coordinate needs its own tolerance: both coordinates of a mass,
inertia or linear inductor; spring extension or capacitor charge; nonlinear
inductor flux; thermal-body temperature; and each source's `energy_in_j`.
Source tolerances apply to work during the trial interval, so earlier supplied
energy does not loosen a later interval's budget. Derived voltage/current
probes and stateless last-step means cannot substitute for those coordinates.
Absolute tolerances are positive in the named field's SI units; relative
tolerances are finite and nonnegative.

A `gas_volume` needs `mass_kg`, `energy_j` and `volume_m3`, and
`carried<i>_kg` for each quantity its gas carries. A `gas_cavity` needs
`volume_m3` and `temperature_k`. A `conduction_body` needs one account for
its whole field: `temperature_k`, or `specific_enthalpy_j_kg` if its state
is specific enthalpy. A `modal_structure` needs one, `energy_norm_sqrt_j`.

The declared `order` may not exceed 1 in a scene with a `conduction_body`,
nor 2 in a scene with a `modal_structure`, a `gas_volume` or a `gas_cavity`.
Those are the orders of their own steps, and a scene that declares more is
refused with the element's name. So `two_slabs_trace.json` can run under
`adaptive` at order 1 with a tolerance for `a.temperature_k` and for
`b.temperature_k`, and at order 2 it is refused by body `a`.

Six kinds have no error account, and a scene with one is refused under
`adaptive` with the reason: a `slider`, a `friction_interface`, a
`hertz_patch` and a `contact_interface`, whose force jumps where they stick,
slip or strike; a `sliding_interface`; and a `thermal_timeline`. Run those
with a fixed `step_s`.

For a `rigid_network` or `viscoelastic_network`, declare these accounts for
every body, prefixed by its element name:

| Account | Error controlled | Absolute unit |
|---|---|---|
| `body<i>.position_m` | difference of the complete world-position vectors | m |
| `body<i>.velocity_m_s` | difference of the complete world-velocity vectors | m/s |
| `body<i>.angular_velocity_rad_s` | difference of body-frame angular-velocity vectors | rad/s |
| `body<i>.orientation_rad` | shortest rotation between coarse and refined orientations | rad |
| `connector<i>.branch<j>.amplitude_sqrt_j` | difference of all six signed amplitudes of each viscoelastic branch | square root of J |

For example, the mount's first branch needs
`mount.connector0.branch0.amplitude_sqrt_j`. Its energy alone is insufficient:
opposite memory amplitudes have the same energy and different force responses.
All bodies and all branches need their accounts, even if some coordinates
start at zero. `adaptive_viscoelastic_mount.json` provides a complete example.
Vector errors use vector lengths for relative scaling. Rotation uses angular
motion during the trial interval, so its tolerance does not depend on the
world frame or a quaternion's sign. State quaternions are never renormalized by
the error controller. Temperature feedback still requires the order of the
complete coupled method; the start-of-step feedback examples use order 1.

The driver compares a full step with two half steps and retains the audited
two-half-step solution when its normalized estimate is at most one. Each
scalar coordinate uses `absolute + relative * max(|initial|, |refined|)` as
its scale; vector and rotation accounts use the scales above. The maximum
normalized coarse/refined difference is divided by `2^order - 1`.
The default order is 1; choose order 2 only for a smooth second-order model,
as in this oscillator. Estimates remain conditional at curve knees and
discontinuous inputs; a lower order assumption does not establish an error
bound there. These are local estimates, not global trajectory bounds.

The `step_s` ceiling still applies. Only an externally capped final interval
may be smaller than `min_step_s`; its own accuracy retries cannot reduce that
interval further. Rejected trials contribute no accepted state, source work
or ledger entries. JSON reports an `adaptive` object with the order, total
attempts and trial steps, last/maximum accepted normalized error, and the next
suggested interval. The ordinary step count includes the two accepted half
steps per adaptive interval. Error control covers the declared coordinates
and source-work increments; heat and interface balances retain their separate
ledger audits. Omitting `adaptive` preserves fixed-step behavior and output.

## Parallel electrical networks

`parallel_rlc.json` uses a `node_capacitor` as the common-voltage node. An
explicit `common_effort` connection joins its `p` port to the inductor,
`resistor_branch` and `current_source`. The resistor branch's other terminal
is grounded by prescribing `voltage_v: 0`. Its `heat` port must also be
connected; the example routes every joule to the case.

`node_capacitor.charge_c` is the charge on the node, so its endpoint voltage is
`charge_c / capacitance_f`. Current is positive into each component, including
the source: the negative source waveform in the example supplies
`0.4 + 0.2 sin(2π × 3t + 0.3)` amperes to the node. The existing `capacitor`
and `resistor` elements remain the forms used in series current loops.

## Nonlinear electrical storage

`nonlinear_rlc.json` supplies a `nonlinear_capacitor` with a
`charge_voltage_curve` of `[charge_c, voltage_v]` pairs, and a
`nonlinear_inductor` with a `flux_current_curve` of `[flux_wb, current_a]`
pairs. These are illustrative authored laws, with no measured-material claim.
The capacitor's differential capacitance falls from 0.01 F to 0.005 F beyond
0.02 C in either polarity. The inductor's differential inductance falls from
0.05 H to 0.025 H beyond 0.05 Wb. The initial state excites both regions, and
the resistor's heat flows into the case while the current source supplies
0.05 A.

Each curve needs 3–4096 knots, with both coordinates strictly increasing and
an interior `(0,0)` knot. The existing `fs-phs` constitutive owner retains the
knots and exact piecewise integrals. The capacitor stores `integral V dq` and
the inductor `integral I d(flux)`. A local differential capacitance or
inductance multiplied by a squared endpoint value is not their energy.
States outside the supplied curve support refuse by name; the curves never
extrapolate or clamp. They do not model hysteresis, dielectric loss or
temperature dependence.

Both elements have a single `p` port. The capacitor receives entering current
and stores `charge_c`; the inductor receives voltage and stores `flux_wb`.
Their reported `voltage_v` and `current_a` are endpoint constitutive values.
The kernel uses integral mean efforts for work during a finite step, retaining
energy when a step crosses knots. The original constant `capacitor`,
`node_capacitor` and `inductor` scene forms keep their existing conventions.

## Liquid circuits

The parallel forms carry a liquid as well, with volume, flow and pressure in
place of charge, current and voltage: an `accumulator`
(`capacitance_m3_pa`, `volume_m3`) sets the pressure of a `common_effort`
node, a `hydraulic_resistor` (`resistance_pa_s_m3`) passes
`(p_a - p_b) / R` and sends its heat out of `heat`, a `flow_source`
(`flow_m3_s`, positive into the source) supplies or draws flow, and a
`pressure` source (`pressure_pa`) holds a node's pressure. A far end is
held with `{"prescribe": port, "pressure_pa": 0}`. These are the same kernel
elements as the electrical ones; a scene in either set of names gives the
same numbers. `hydraulic_accumulator.json` is the first three of them around
one node.

`carreau_pipe.json` runs the fs-material laminar pipe of a Carreau-Yasuda
liquid. Its viscosity at the shift's reference temperature is
`mu_inf + (mu_0 - mu_inf) (1 + (time_constant_s rate)^a)^((n - 1) / a)`; the
owner solves the stress over the radius for the flow, so the pipe is a
nonlinear resistance between `a` and `b`. Its `heat` port reads the liquid's
temperature and returns all of the viscous heat; the `shift` (Arrhenius or
WLF, as for a network) multiplies the viscosity, and with
`"shift_mode": "vertical-and-rate"` also the rate the curve is read at.
Joined to a `heat_capacity`, the heat warms the liquid and the warmer liquid
flows faster, solved within each step. The law in the example is
illustrative, not a measured liquid. The pipe holds no liquid and has no
inertia, entrance loss or turbulence; a wall rate above
`maximum_wall_rate_per_s` or outside `rate_support_per_s`, or a temperature
outside the shift's `valid_k`, refuses the step.

## Gas in volumes

`pneumatic_cylinder.json` has two `gas_volume` elements and a `restriction`
between them. A volume holds a perfect gas (a gas constant and a heat
capacity ratio, here air) and is the node its streams meet at:

```json
{"join": ["tank.stream", "valve.a"]},
{"join": ["chamber.stream", "valve.b"]}
```

The valve passes `conductance × (p_a − p_b)` kg/s. What crosses carries the
enthalpy of the side it leaves, so the gas arriving in the chamber brings
the tank's `c_p T` with it and the chamber warms as it fills (to 325 K in
mid-stroke) while the tank cools as it expands (to 281 K). Nothing in the
scene says so. Several restrictions may meet at one volume; two volumes do
not join directly.

The chamber has `"wall": true`, which gives it a port `p`: the pressure on a
moving wall. It joins the piston as a member with the face area as its ratio,
beside the outside pressure (a constant force), the load spring and the seal:

```json
{"join": ["piston.p", {"port": "chamber.p", "ratio": 2.0e-3},
          "outside.p", "load.a", "seal.a"]}
```

A volume's `heat` port is a node like a heat capacity's: here a film
conductance joins the chamber's gas to the barrel, which also takes the
seal's friction heat. The tank is insulated (`heat_rate_w: 0`).

A volume may carry other quantities with its gas (`"carried": [0.2, 0.0]`,
mass fractions, and `"carried": 2` on each restriction): they move with the
flow by the same rule. From outside, `{"prescribe": "vessel.stream",
"stream": [mass rate, enthalpy rate, carried rates...]}` feeds a volume, and
`{"prescribe": "inlet.a", "contents": [pressure, specific enthalpy,
fractions...]}` holds a restriction's far end at a supply's state.

All joined volumes must hold the same gas; this is not checked. The gas has
constant heat capacities. A very small volume between restrictions forces
small steps: no more than about twice its mass can pass through it in one.

`n2_gas_spring.json` uses a `gas_cavity` instead: 0.1 L of N2 at 300 K and
90 kPa whose heat capacities, pressure and the states it may reach come
from cited sources. These are the seed species, McBride (2002) NASA-9 and
Lemmon (2004) transport cards, compiled by `xtask matdb-pack` into the packs
in `n2/`. The cavity is insulated, and 90 N on a 1 kg piston of 10 cm²
holds it at rest; the piston starts at 5 cm/s and rings at the adiabatic
frequency, with γ from the NASA-9 heat capacity at 300 K. A mass moving the
positive way enlarges the cavity, and a prescribed `flow_m3_s` on `p` is the
compression flow (positive shrinks it). The cavity is closed and frozen
(no reactions, condensation or leakage). Every step resolves the packs at
its end state, so a run that leaves a card's validity (the transport card's
75 to 101.325 kPa here) is refused at that step. The caloric bracket must
stay inside one NASA-9 chart (below 1000 K for N2).

## Ideal transformers

`geared_oscillator.json` connects the mass's effort-input port to the spring's
flow-input port. A ratio `n` enforces `flow_b = -n × flow_a` and
`effort_a = n × effort_b`, conserving interface power. It reflects the
spring's stiffness by `n²`. The initial spring extension is `-n` times the
mass position, and reversing the signed ratio reverses that extension.
This ideal transformer has no losses, backlash or contact dynamics.

A transformer joins two ports. When one node carries several loads at
different ratios, write the ratio on the member of the join instead:

```json
{"join": ["pinion.p", "motor.p", "bearing.a",
          {"port": "rack_spring.a", "ratio": 0.02},
          {"port": "rack_friction.a", "ratio": 0.02},
          {"port": "load.p", "ratio": 0.02}]}
```

`rack_and_pinion.json` is this join. The pinion's inertia sets the angular
velocity `w`. A member with ratio `r` receives the flow `-r w` (here the
rack's velocity for a radius of 0.02 m) and its effort returns to the node
multiplied by `r`, so a 4000 N/m spring is felt as `r² k = 1.6` N m/rad
and a -12 N load as -0.24 N m. Members without a ratio share the node's
flow unchanged. Members may be in other power domains than the node; heat
ports take no ratio, and neither does the node port. The pinion settles at
`(0.6 - 0.24) / 1.6 = 0.225` rad, 4.5 mm of rack travel. The same form
works in a `common_effort` list.

## Rectangular power maps

`projected_suspension.json` connects a 2 kg rigid body to an 18 N/m scalar
spring along the fixed world direction `[0.6, -0.8, 0]`:

```json
{"power_map": ["carriage.force0", "spring.a"], "matrix": [[0.6, -0.8, 0.0]]}
```

Rows follow the second port and columns the first. The spring receives minus
the projected velocity; its force returns through the transpose, preserving
virtual work. Its initial extension is minus the projected position. The
body oscillates along that direction and moves freely in the perpendicular
plane. Doubling the map reflects four times the stiffness; entries are not
normalized. Matrices must have the exact port widths and finite entries.
Heat, stream and signal ports refuse. A fixed matrix neither tracks a
rotating attachment direction nor infers geometry.

## Matrix resistance and damping

`anisotropic_damping.json` starts a 2 kg body moving in the x-z plane and
applies the damping matrix `[[4, 1, 0], [1, 4, 0], [0, 0, 2]]` N s/m through
an identity power map. The off-diagonal terms produce a y velocity despite
zero initial y motion. Its independent decay rates are 2.5/s and 1.5/s along
the two diagonals in the x-y plane, and 1/s along z. Every joule removed from
motion warms the 10 J/K case, starting at 300 K.

The `resistance_matrix` element declares `domain` as `translation`,
`rotation` or `electrical` and a square `matrix` of 1 to 64 coordinates.
Coefficients are respectively in N s/m, N m s/rad or ohm. The existing
resistance owner requires finite entries, exact symmetry and positive
definiteness. Its `u` port receives the vector flow and returns the vector
effort; its `heat` port must be routed or prescribed. Last-step probes
`u0.force_n`, `u1.force_n`, ... (or `torque_n_m` / `voltage_v` for the other
domains) and `heat_w` report the accepted mean response. The element stores
no energy and needs no adaptive state tolerance. These are authored constant
coefficients, with no material or temperature law inferred.

## Port-Hamiltonian matrices

`port_hamiltonian_oscillator.json` writes the driven oscillator as matrices
over `x = [momentum, displacement]`: `energy` is `[[1/m, 0], [0, k]]`,
`structure` `[[0, -1], [1, 0]]`, `dissipation` puts `c` on the momentum row,
and `input` takes the force into the momentum. A held 2 N force drives it
from rest, and the dissipated work warms a 10 J/K case.

The element is the exact held-input owner of fs-system: for an input held
over a step, the step is exact. After 500 steps of 1 ms its state agrees with
the closed form of `m q'' + c q' + k q = F` to about 2e-16 (the test asserts
1e-12 of scale), while the same oscillator built from `mass`, `spring` and
`damper` (the midpoint rule) is about 3e-6 m off. The supplied work, the stored energy and the case's heat
close to 1e-12 J. Inputs that come from other elements are the kernel's step
means, so a coupled scene is not exact.

`energy`, `structure` and `dissipation` are n by n with n from 1 to 64:
`energy` and `dissipation` symmetric positive semidefinite, `structure` skew.
`input` has one column per port. Each port names a `domain` (`translation`,
`rotation` or `electrical`) and a `role`: an `effort_in` port takes an effort
and returns the step mean of its output as a flow; a `flow_in` port takes a
flow and returns an effort. A one-state `flow_in` element with `energy`
`[[k]]` and zero `structure` and `dissipation` follows a `spring` under the
same end motion. Reports give `x0`, `x1`, ..., each port's returned mean
(`p.velocity_m_s` here) and `heat_w`; adaptive runs name `oscillator.x0`,
`oscillator.x1`, ... as state tolerances. The storage is quadratic only. The
element's state is saved by `--checkpoint` and resumed.
