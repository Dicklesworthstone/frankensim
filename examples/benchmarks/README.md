# Coupled Benchmark Ladder (`examples/benchmarks/`, bead `frankensim-rc-1109-root-3gc12.14.2`)

Asserting multi-rung coupled physics benchmarks run directly from `.fsim`
assembly files through `frankensim run` on fresh SQLite ledgers. Every case
runs a 3-rung refinement ladder, compares against an independent closed-form
or high-order quadrature reference, derives its acceptance band from the
method's error estimate (Richardson / discrete step bound — never fitted to
the first result), and emits a JSONL receipt recording the ladder, observed
convergence order, deviation, machine fingerprint, and `plan_hash`.

Run with:

```bash
bash scripts/e2e/coupled_benchmarks.sh --prebuilt-binary target/debug/frankensim
```

Retained JSONL receipts for all 9 green coupled benchmarks (one per case plus
`summary.json`) live in `examples/benchmarks/receipts/`.

## Green Coupled Benchmarks (9 cases)

| Case | Assembly | Physics Coupling | Reference & Method-Derived Band |
| --- | --- | --- | --- |
| `hertz_sphere_elastic` | `examples/benchmarks/hertz_sphere_elastic.fsim` | Rigid sphere + Hertz nonlinear contact (`carya-ovata` on PET) | Hertz–Landau–Lifshitz exact $\delta_{\max}$, $\tau_c$, $e = 1$; 2nd-order Richardson band + $2.5\Delta t$ contact-duration bound |
| `hertz_sphere_inelastic` | `examples/benchmarks/hertz_sphere_inelastic.fsim` | Rigid sphere + Hunt–Crossley lossy Hertz contact ($e = 0.8$) | Exact restitution $e = 0.8$ and dissipated kinetic energy; 2nd-order Richardson band |
| `adiabatic_gas_piston_finite_amp` | `examples/benchmarks/adiabatic_gas_piston_finite_amp.fsim` | Rigid steel piston + adiabatic real-gas `N2` cavity (finite amplitude) | Linear Rüchhardt modal $f_0$ + exact NASA-9 real-gas isentropic Gauss–Chebyshev period integral $T(E)$; 2nd-order Richardson band |
| `stick_slip_oscillator` | `examples/assemblies/block_on_belt.fsim` | Elastic oscillator + dry Coulomb/static friction (`Katsivardi 2025`) | Exact analytical limit-cycle period $T_{\text{exact}}$ and cycle friction work; $\Delta t$ event-capture bound across 3 rungs |
| `nonmatching_fe_thermal_contact` | `examples/assemblies/nonmatching_thermal_pair.fsim` | Two 3-D P1 FE pure-Al slabs on non-matching cross grids + `Atkins 1964` contact ($\mathrm{Bi} = 14.23$) | Exact 1-D Robin eigenfunction series ($b_n \tan b_n = \mathrm{Bi}$); monotonic 3-rung space+time convergence, positive verified entropy |
| `two_body_thermal_contact` | `examples/assemblies/two_body_conduction.fsim` | Heated pure-Al slab + `Atkins 1964` contact resistance + cold slab | Exact closed-form 2-body transient $T_{\text{hot}}(t), T_{\text{cold}}(t)$ and enthalpy balance; 2nd-order Richardson band |
| `thermo_mech_oscillator` | `examples/assemblies/thermo_mech_slider.fsim` | Forced damped oscillator + dissipative heating + 1st-order thermocouple | Exact analytical displacement, dissipated thermal energy, and thermocouple lag; 2nd-order Richardson band |
| `viscous_shear_film` | `examples/assemblies/shear_film_pair.fsim` | Counter-rotating aluminum discs + `Dowfrost PG50` shear film + split thermal cells | Exact viscous spin-down $\omega(t) = \omega_0 e^{-t/\tau}$ and split thermal cell heat; exact exponential propagator machine-precision + $2\,\mathrm{ulp}(T)$ heat bound across 3 rungs |
| `drum_cavity_radiation` | `examples/assemblies/drum_strike.fsim` | Hickory Hertz strike + 2 modal Mylar heads + `N2` cavity + baffled microphone radiation | Exact acoustic TOF arrival + 3-rung `24/48/96 kHz` Richardson self-convergence of cavity-coupled resonant and batter RMS baffled pressure |

## Named `.14.2` Wishlist Owners (Now Wired via `.11.18`)

All seven `.14.2` wishlist items now have frozen `fs-ports::Component` v1
owners, `LoweringRegistry` entries, verified analytical/numerical oracles
(`owner_component_oracles` 17/17 PASS), and tracked `.fsim` gallery assemblies
verified end-to-end through `frankensim --json run` (6/6 stages,
`checker: "pass"`). Their multi-rung `.14.2` receipt ladders have not yet been
added to `scripts/e2e/coupled_benchmarks.sh`:

| Wishlist Case | Wired Gallery Assembly & Verified Owner (`.11.18`) |
| --- | --- |
| Joule-heated wire with $R(T)$ (runaway threshold) | `examples/assemblies/joule_heated_wire.fsim` (`OhmicResistor`, `owners::ohmic`, `observed_order = 2.000024`) |
| Neumann–Stefan melting front position | `examples/assemblies/neumann_stefan_melting_front.fsim` (`PorousBody1d` Stefan mode, `owners::porous`, `observed_order = 2.008407`) |
| Zener thermoelastic damping peak of a beam | `examples/assemblies/zener_thermoelastic_beam.fsim` (`ZenerThermoelasticBeam`, `owners::thermoelastic`, `observed_order = 1.999183`) |
| Luikov conjugate plate | `examples/assemblies/luikov_conjugate_plate.fsim` (`PorousBody1d` Luikov mode, `owners::porous`, `observed_order = 1.992309`) |
| Sommerfeld journal bearing load capacity | `examples/assemblies/sommerfeld_journal_bearing.fsim` (`JournalBearing`, `owners::journal`, `observed_order = 2.000417`) |
| Eddy-current brake torque–speed curve | `examples/assemblies/eddy_current_brake.fsim` (`EddyCurrentBrake`, `owners::eddy_brake`, `observed_order = 2.000510`) |
| Turek–Hron FSI | `examples/assemblies/turek_hron_fsi.fsim` (`ChannelFsi2d`, `owners::fsi`, Poiseuille `observed_order = 2.145968`, asymmetric flag deflection `6.942e-5 m` vs centered `1.655e-17 m`) |

## No-Claim Boundary

All benchmark receipts carry `authority: "Estimate-only"`: they prove
convergence, conservation closure, and agreement with analytical/quadrature
solutions of the stated equations on real primary-source material cards, not
Level-C experimental validation (which belongs to `.14.3` / `fs-vvreg`).
