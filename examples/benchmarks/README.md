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

## Named Physics / Lowering Gaps (Honest Non-Claim)

The remaining `.14.2` wishlist items are explicitly filed as missing `fs-system`
owner/lowering gaps rather than faked or band-widened:

| Wishlist Case | Missing Owner / Lowering Gap |
| --- | --- |
| Joule-heated wire with $R(T)$ (runaway threshold) | No `.fsim` electrical-thermal $R(T)$ resistor owner wired into `fs-system` lowering yet (`fs-phs` `ThermalResistor` is library-only) |
| Neumann–Stefan melting front position | No moving-front phase-change Stefan owner lowered from `.fsim` yet |
| Zener thermoelastic damping peak of a beam | No coupled thermoelastic beam/shell Component lowered from `.fsim` yet |
| Luikov conjugate plate | No coupled heat-and-moisture / conjugate boundary-layer owner lowered from `.fsim` yet |
| Sommerfeld journal bearing load capacity | `fs-tribo::journal` is not yet wired as a lowered `.fsim` interface family |
| Eddy-current brake torque–speed curve | No `fs-em` electromagnetic eddy-current owner lowered from `.fsim` yet |
| Turek–Hron FSI | Blocked on a field-fluid (`fs-lbm` / CFD) `Component` on `fs-ports` |

## No-Claim Boundary

All benchmark receipts carry `authority: "Estimate-only"`: they prove
convergence, conservation closure, and agreement with analytical/quadrature
solutions of the stated equations on real primary-source material cards, not
Level-C experimental validation (which belongs to `.14.3` / `fs-vvreg`).
