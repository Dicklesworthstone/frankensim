# Assembly Gallery (`examples/assemblies/`)

Tracked `.fsim` assembly files that run directly through `frankensim run` with
measured `fs-matdb` card packs and independent closed-form analytical oracles.
No physics behavior is tuned to the expected answer; every parameter is declared
in the `.fsim` file or queried from a measured card with provenance.

## Assemblies and Expected Emergence

| Assembly | Measured cards | Modes | Expected emergence & independent closed-form oracle |
| --- | --- | --- | --- |
| [`a500_tubes.fsim`](a500_tubes.fsim) | [A500 Grade C round tubes](../../docs/MATERIAL_DATA_INVENTORY.md#bending-two-a500-grade-c-round-tubes), separate reference density | Transient | Two cantilevers under the same 250 N step. With `k = 3 E I / L³` and tip mass `ρ A L / 2`, peak tip travel approaches `2 P / k`, or 31.25 and 1.84 mm. |
| [`a615_tension.fsim`](a615_tension.fsim) | [Gerdau #3 and #5 bars](../../docs/MATERIAL_DATA_INVENTORY.md#tension-in-two-sizes-of-grade-60-rebar), A36 slider fixture | Transient | Same input speed and length. Peak extension `v₀ sqrt(m L / (E A))` is 0.450 and 0.268 mm. Elastic tension only. |
| [`a572_stiffness.fsim`](a572_stiffness.fsim) | [A572 steel at 25 and 600 °C, A36 slider fixture](../../docs/MATERIAL_DATA_INVENTORY.md#stiffness-and-strength-of-two-structural-steels) | Transient | Two gauge sections as springs, each moving a 97.57 kg slider. `sqrt(E A / (L m)) / (2 π)` is 358.84 Hz cold and 225.57 Hz hot. The sliders reached 2.22 and 3.53 µm, the inverse of the two frequencies. |
| [`adhesive_heat.fsim`](adhesive_heat.fsim) | [2216 epoxy, RTV167 silicone, 8329TCF epoxy](../../docs/MATERIAL_DATA_INVENTORY.md#adhesive-and-sealant-layers) | Stationary | Layers 0.5 mm thick and 20 mm square, 1 K apart. `k A ΔT / L` gives 0.315, 0.167 and 0.800 W. |
| [`concrete_panels.fsim`](concrete_panels.fsim) | [Dry normal concrete, sintered aggregate, expanded clay](../../docs/MATERIAL_DATA_INVENTORY.md#heat-through-normal-and-lightweight-concrete) | Stationary | Panels of 1 m² and 200 mm, 1 K apart. `k A ΔT / L` gives 9.40, 6.95 and 5.10 W. |
| [`firepanel_motion.fsim`](firepanel_motion.fsim) | [Fermacell Firepanel A1, 12.5 mm](../../docs/MATERIAL_DATA_INVENTORY.md#a-board-with-a-declared-density-tolerance) | Transient | A 12 N push on 15 kg of board. `F t / m` gives 0.400 m/s after 0.5 s and `F t² / (2 m)` gives 0.100 m. The 0.41 m/s requirement stays indeterminate: five error terms are unmeasured. |
| [`fryer_charge.fsim`](fryer_charge.fsim) | Heat transfer oil, 316 steel, A36 anchor, [declared film resistance](../contact-pair/README.md) | Transient | 17.4 kW into 22.68 kg of oil in a 2 mm steel vat. After 400 s the oil is at 435.48 K and the vat at 326.33 K. A separate integration of both heat balances gives 435.48 K for the oil. No thermostat, food or insulation. |
| [`insulation_panels.fsim`](insulation_panels.fsim) | [PUR, XPS, cellulose, NIST glass fiber and EPS boards, mineral wool](../../docs/MATERIAL_DATA_INVENTORY.md#insulation-before-and-after-conditioning) | Stationary | Six separate panels, each with its own size and faces. `k A ΔT / L` gives 0.7308, 0.6001, 0.0179, 2.9730, 3.1221 and 0.6826 W. |
| [`limestone_heat.fsim`](limestone_heat.fsim) | [Madera limestone, four core depths](../../docs/MATERIAL_DATA_INVENTORY.md#soil-moisture-and-rock-cores) | Stationary | Coupons 100 mm square and 50 mm thick, 8 K apart. `k A ΔT / L` gives 5.232, 5.712, 4.912 and 6.896 W from 704 m down to 778 m. |
| [`masonry_panels.fsim`](masonry_panels.fsim) | [Cement paste, two bricks, mortar, two wallboards](../../docs/MATERIAL_DATA_INVENTORY.md#brick-and-wallboard) | Stationary | Panels of 1 m², 1 K apart. `k A ΔT / L` gives 8.675 W for the paste, 7.200 and 2.900 W for the bricks, 41.750 W for the mortar, 10.000 and 8.750 W for the boards. |
| [`metal_heat.fsim`](metal_heat.fsim) | [Ti-6Al-4V, AZ31B, tungsten, silver, gold](../../docs/MATERIAL_DATA_INVENTORY.md#heat-through-five-metals) | Stationary | Cubes of 10 mm with faces at 300.5 and 299.5 K. `A / L` times the integral of `k(T)` gives 0.0730, 0.7600, 1.7400, 4.2900 and 3.1700 W. |
| [`nylon_acetal_slabs.fsim`](nylon_acetal_slabs.fsim) | [PA6, PA66, POM-C](../../docs/MATERIAL_DATA_INVENTORY.md#compare-nylon-moisture-states-and-acetal-stock) | Stationary | Slabs of 100 cm² and 5 mm, 1 K apart. `k A ΔT / L` gives 0.66, 0.66 and 0.78 W. |
| [`oak_heat.fsim`](oak_heat.fsim) | [Oak sapwood, untreated and after two borate treatments](../../docs/MATERIAL_DATA_INVENTORY.md#heat-after-borate-treatment) | Stationary | Samples of 20 × 50 × 100 mm, 1 K apart. `k A ΔT / L` gives 0.04259 W untreated, 0.04347 W with borax and 0.04565 W with boric acid. |
| [`paper_and_b_flute.fsim`](paper_and_b_flute.fsim) | [140 g/m² kraft liner, B-flute board](../../docs/MATERIAL_DATA_INVENTORY.md#heat-through-packaging-paper-and-b-flute-board) | Stationary | Squares of 100 mm, 1 K apart. The liner passes 5.1724 W (`k A ΔT / L`), the corrugated board 0.1639 W (`A ΔT / R`). |
| [`pavement_heat.fsim`](pavement_heat.fsim) | [Petroleum bitumen, compacted hot mix](../../docs/MATERIAL_DATA_INVENTORY.md#heat-through-bitumen-and-compacted-asphalt) | Stationary | Samples of 100 mm square and 50 mm, faces at 35 and 25 °C. `A / L` times the integral of `k(T)` gives 0.3362 W for the binder and 3.5525 W for the mix. |
| [`pet_pmma_slabs.fsim`](pet_pmma_slabs.fsim) | [PET, cast PMMA](../../docs/MATERIAL_DATA_INVENTORY.md#compare-pet-machining-stock-and-cast-pmma-sheet) | Stationary | Slabs of 100 cm² and 5 mm, 1 K apart. `k A ΔT / L` gives 0.62 and 0.38 W. |
| [`red_pine_bending.fsim`](red_pine_bending.fsim) | [Red pine, untreated and at three treatment pressures](../../docs/MATERIAL_DATA_INVENTORY.md#pressure-treated-red-pine) | Transient | A 100 N step at the middle of a 356 mm span. An undamped beam overshoots to twice `P L³ / (48 E I)`: 0.646, 0.629, 0.642, 0.636 mm. |
| [`silicon_cantilevers.fsim`](silicon_cantilevers.fsim) | [Silicon (100) device layer, two cuts](../../docs/MATERIAL_DATA_INVENTORY.md#silicon-beams-cut-in-two-directions) | Transient | A 5 µN step on beams of 1 mm. The tip peaks at `2 P L³ / (3 E I)`: 2.047 µm along [010] and 1.542 µm along the stiffer [011]. |
| [`soil_heat.fsim`](soil_heat.fsim) | [Coarse sand, gravel, clay](../../docs/MATERIAL_DATA_INVENTORY.md#soil-moisture-and-rock-cores) | Stationary | Layers of 1 m² and 100 mm, 1 K apart. Dry to wet, `k A ΔT / L` rises from 3.243 to 27.287 W in sand, 2.317 to 28.583 W in gravel and 7.463 to 18.720 W in clay. |
| [`timber_strips.fsim`](timber_strips.fsim) | [Cross-laminated timber of three and five layers](../../docs/MATERIAL_DATA_INVENTORY.md#cross-laminated-timber-strips) | Transient | A 10 N step on 5 m strips. The tip peaks near `2 P L³ / (3 E I)`: 4.44 mm along the face grain and 44.87 mm across it with three layers, 5.22 and 17.93 mm with five. |
| [`tungsten_beam.fsim`](tungsten_beam.fsim) | [Fully dense tungsten](../../docs/MATERIAL_DATA_INVENTORY.md#bending-and-heating-of-fully-dense-tungsten) | Transient | A 100 mm cantilever struck to 1 m/s at the tip. It swings 2.16 mm at 73.5 Hz, within 0.2% of the Euler-Bernoulli frequency, and its bending loss warms it by 20.4 µK in 0.1 s. |
| [`wood_panels.fsim`](wood_panels.fsim) | [Plywood, OSB, particleboard](../../docs/MATERIAL_DATA_INVENTORY.md#heat-and-bending-in-wood-panels) | Stationary | Seven panels of 1 m², 18 to 32 mm thick, 1 K apart. `k A ΔT / L` runs from 3.394 W (dry plywood, 32 mm) to 9.444 W (birch plywood, 18 mm). |
| `forced_oscillator.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`rho = 7800 kg/m^3`, box `0.1 x 0.05 x 0.05 m` -> `m = 1.95 kg`) | `transient`, `modal`, `harmonic`, `stationary` | 1-DOF damped oscillator (`k = 200 N/m`, `c = 4 N*s/m`, constant `F = 10 N`). Modal: `omega_n = sqrt(k/m) = 10.12739367 rad/s`, damped `f_d = omega_n*sqrt(1 - zeta^2)/(2*pi) = 1.60353769 Hz`, `zeta = c/(2*sqrt(k*m)) = 0.10127394` (`<= 1e-9`). Harmonic (`1, 2, 5 Hz`, spring root-velocity input -> spring extension): `|H(i*w)| = |(c + i*m*w)/(k - m*w^2 + i*c*w)|` (`<= 1e-9`). Stationary: `|x_eq| = F/k = 0.05 m`, `v_eq = 0` (`<= 1e-9`). Transient (`50` steps, `dt = 1 ms`): underdamped step response `x(t), v(t)` (`<= 1e-5 m`, `<= 1e-4 m/s`) and energy residual `<= 1e-12 J`. |
| `two_body_conduction.fsim` | `packs/aluminum-pure-thermal-nbs-c447.fsmcdpk` (`rho = 2700 kg/m^3`, `c_p = 945.584 J/(kg*K)`) + `../system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk` | `transient` | Two pure-Al blocks of distinct size (`0.06 x 0.05 x 0.05 m` -> `C_h = 382.96152 J/K`; `0.04 x 0.05 x 0.05 m` -> `C_c = 255.30768 J/K`) sharing a `0.0025 m^2` contact face at `P = 313 kPa` (`R'' = 3.1606e-4 m^2*K/W`, `G = A/R'' = 7.909890527 W/K`), `500 W` heater on `hot` for `5.0 s` (`dt = 0.05 s`). Both blocks remain inside the Atkins validity window (`289.35..305.85 K`). Exact two-lump exponential `T_hot(t), T_cold(t)` (`<= 1e-4 K`) and total enthalpy conservation `|C_h*(T_h - T_0) + C_c*(T_c - T_0) - Q*t| <= 1e-8 J`. |
| `thermo_mech_slider.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`m = 1.95 kg`, `c_p = 486 J/(kg*K)` -> `C = 947.7 J/K`) | `transient` | Coupled thermo-mechanical damped slider (`k = 400 N/m`, `c = 12 N*s/m`, `F(t) = 5 + 15*sin(2*pi*3*t + 0.25) N`, `horizon = 0.05 s`, `dt = 1 ms`) where viscous damping heats the body and a thermocouple lags raw temperature (`tau = 5 ms`). Closed-form forced damped oscillator `x(t), v(t)` (`<= 1e-5 m`, `<= 1e-4 m/s`), exact step-mean midpoint-quadrature energy identity `|E_mech + E_th - W_ext| <= 1e-9 J` and `|E_th - Q_damp| <= 1e-9 J`, and discrete lag filter on `slider_temp` (`<= 1e-12 K`). |
| `shear_film_pair.fsim` | `packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk` (`rho = 2700 kg/m^3`, `c_p = 945.584 J/(kg*K)`, `sensible-heat` law valid `288.15..298.15 K`) + `packs/dowfrost-pg50-40-60c.fsmcdpk` (`mu = 3.10 mPa*s` at `313.15 K`) | `transient` | Two free pure-Al discs (`r = 0.05 m`, `h = 0.01 m` -> `m = 0.21205750 kg`, `I_z = m*r^2/2 = 2.6507188e-4 kg*m^2`) stacked across a PG50 shear film (`gap = 0.1 mm`, full face `A = pi*r^2`), counter-rotating at `10 rad/s` each about their shared axis as in a parallel-plate rheometer. The film lowers to `c_t = mu*J/gap` with `J = A^2/(2*pi)` (`3.0434179e-4 N*m*s`). `0.7` and `0.2` of its heat go to two insulated pure-Al cells (`20.4246144 J/K`, declared `293.15 K`), and the rest to `unallocated`. Free-pair exponential (the spin axis joins the centres, so the film has no lever): dissipated `= (1/2)*(I_z/2)*(20 rad/s)^2*(1 - exp(-4*c_t*t/I_z))` (`<= 1e-12` relative, `0.026238761 J` at `t = 1 s`). Window ledger, each `<= 1e-12` of dissipated: cells' stored change `0.9x`, `unallocated` `0.1x`, the network's stored change `-1x`, energy residual and numerical loss; environment exactly `0`. Probes: each disc's `angular-velocity-z` `= +-10 rad/s * exp(-2*c_t*t/I_z)` (`<= 1e-12` relative; the spin decays at half the energy's rate, so about `10 %` of it is left at `t = 1 s`), and each cell's `C*(T - 293.15 K)` is its share of the closed-form heat within `2*ulp(T)*C`, two roundings at `T`'s size, from each sample's own `T`. |
| `srm1453_slab.fsim` | `packs/eps-nist-srm1453-2013.fsmcdpk` (NIST SRM 1453 / SP 260-175 `Surface2D` `lambda(Tm, rho)`, `1.5 %` relative half-width at `95 %`, `k = 2`) | `stationary` | 1-D steady conduction across a single SRM 1453 board thickness `0.01343 x 0.25 x 0.25 m` (SP 260-175 Table 8 certification thickness `13.43 mm`, within Table 2 production range `[12.86, 13.88] mm`; `:fidelity (one-d-field 1)`, `T_hot = 307.15 K`, `T_cold = 287.15 K`, `Tm = 297.15 K`, `rho = 41 kg/m^3`, `dT = 20 K`). Closed-form Fourier heat rate `Q = k * (0.25*0.25/0.01343) * 20 = 3.122100707371556 W` (`<= 1e-12` relative), `stationary.residual_norm = 0`. The declared 3.35 W limit has 0.2279 W of nominal clearance. The simultaneous upper endpoint with the declared conductivity, geometry and face variations and 0.005 W observation error is 3.26318 W. The independent face variations span 19.9 to 20.1 K, while the source measured only 20 K. If the board never conducts less as it gets warmer, the card's values on either side bound what that adds: 0.0018 W. All eight terms then have a number and together stay under the limit, so the verdict is **pass**. With faces fixed at 307.15 K and 287.15 K and only ambient temperature varied, the controls at 3.35, 2.95 and 3.20 W respectively pass, fail and straddle the interval. These apparatus tolerances are assumptions. |
| `two_mass_chain.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`rho = 7800 kg/m^3`: boxes `0.1 x 0.05 x 0.05 m` -> `m1 = 1.95 kg`, `0.06 x 0.05 x 0.05 m` -> `m2 = 1.17 kg`) | `transient`, `modal`, `stationary` | **Added as a file only: nothing in `crates/` changed for it.** Two steel blocks in a chain, the inner joined to the root and the outer to the inner by prismatic joints (`k1 = 200 N/m`, `c1 = 4 N*s/m`; `k2 = 150 N/m`, `c2 = 3 N*s/m`), with a constant `10 N` on the outer block from rest. The damping is stiffness-proportional (`c = 0.02 k`), so the undamped modes decouple: `omega^2` are the roots of `m1*m2*w^4 - (m1*k2 + m2*(k1 + k2))*w^2 + k1*k2 = 0` (`omega_1 = 7.16114874 rad/s`, `omega_2 = 16.01281538 rad/s`) and `zeta_i = 0.02*omega_i/2`. Modal: each mode's `natural_rad_s`, `frequency_hz` (damped) and `damping_ratio`, reported once per conjugate eigenvalue (`<= 1e-9`). Stationary: the joint extensions `-F/k1 = -0.05 m` and `-F/k2 = -0.0667 m`, both velocities zero (`<= 1e-9`). Transient (`1000` steps, `dt = 1 ms`): both positions against the exact modal superposition (`<= 5e-6 m`), and again at `dt = 0.5 ms`: the error falls by `4` (`3.9..4.1`), the integrator's second order; energy residual `<= 1e-12 J`. |
| `gas_pressure_regulator.fsim` | `packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk` | `transient` | An insulated nitrogen cylinder starts at 90 kPa and 300 K. A proportional regulator samples pressure at 256 Hz and commands a compression volume rate towards 93 kPa. The 4096 Hz probes report temperature [K], absolute pressure [Pa], volume [m³], and total internal energy [J] in the material caloric datum. The Python integration oracle checks the sampled adiabatic temperature law with γ = 1.4 near 300 K, held controller commands, pressure approaching its setpoint, ideal-gas inventory, and compression-work/energy balance. |
| `gas_piston.fsim` | `packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk` (measures dilute-gas `N2` molar mass & NASA-9 ideal-gas heat capacity, McBride et al. 2002, plus dilute-gas viscosity/thermal conductivity, Lemmon & Jacobsen 2004) + `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (measures solid steel music-wire mass density `7800 kg/m^3`, Heptonstall LIGO P1400229; `0.1 m` cube -> `m = 7.8 kg`) | `modal`, `transient` | Insulated (adiabatic) closed `N2` `GasCavity` (`r = 0.15 m`, `h = 0.20 m`, `T0 = 300 K`, `p0 = 90 kPa`) coupled to a translating steel piston through a card-less `piston-face` (`common_flow_ratios`) with explicit exterior ambient pressure force `-p0*pi*r^2 = -6361.725123519331 N` (no hidden ambient force). Modal: ideal-gas adiabatic Rüchardt frequency `f_ad = sqrt(gamma(T0)*p0*A^2/(m*V0))/(2*pi)` (`<= 1e-6` relative, `damping_ratio <= 1e-6`) plus eight-term verdict table on `ruchardt_freq >= 11.5 Hz` (declared illustrative limit). Transient: rest equilibrium holds (`|v| <= 1e-11 m/s`, `|T - 300 K| <= 1e-11 K`, energy residual `<= 1e-12 J`, eight-term verdict table on `gas_temp_max <= 310 K`); a `+500 N` compression step matches an independent adiabatic RK4 ODE (`<= 5e-6 m`, `<= 1e-4 m/s`, `<= 2e-3 K`, energy residual `<= 1e-9 J`). The finite-`G` ambient-bath thermal-wall cubic check stays in `crates/fs-system/tests/gas_cavity_slice.rs` and `crates/fs-cli/tests/assembly_run.rs` rather than the gallery because no measured gas-to-wall heat-transfer card is in `seed-v1` (Atkins 1964 measures solid-solid 6061-T6 contact resistance in vacuum). |
| `block_on_belt.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`0.05 x 0.05 x 0.02564102564102564 m` -> `m = 0.5 kg`) + `packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk` (Katsivardi et al. 2025, *Materials* 18(12):2730, CC BY 4.0, ASTM D1894 sliding-sled Table 3: pure PLA circular pattern on dry metallic plate at `N = 5 N`, `v = 0.0025 m/s`, `mu_s = 0.371`, `mu_k = 0.195`) | `transient` | Non-smooth Coulomb stick-slip oscillator (device design spring `k = 1000 N/m`, `N = 5 N` as printed for the 500 g weight, constant belt speed `v = 0.0025 m/s`, `dt = 1 ms`, `horizon = 3.6 s`; neither side has thermal physics so all friction heat routes to ambient under `default: no thermal side; all heat to ambient`). Closed-form stick-slip period `T_exact = 2*d/v + 2*(pi - atan(omega*d/v))/omega = 0.777085244 s` (`d = (mu_s - mu_k)*N/k = 0.88 mm`, `omega = sqrt(k/m) = 44.72135955 rad/s`): every measured cycle period is within `< dt` (step-boundary breakaway/re-catch by `Slider` design); average dissipated work per cycle matches `W_cyc = mu_k*N*v*T_exact = 1.894145 mJ` within `dt/T_exact` plus closure; peak slip speed matches `v + sqrt(v^2 + (d*omega)^2) = 41.9 mm/s` (`16.8 x v`; peak block speed `39.4 mm/s`); ambient heat equals dissipated work (`<= 1e-12` rel), energy residual `<= 1e-12 J`, and `block_pos_cap <= 0.005 m` (declared illustrative limit) emits an eight-term verdict table (`indeterminate`, Estimate-only). |
| `rubber_mount_creep_288k.fsim`, `rubber_mount_creep_298k.fsim` | `packs/rouleau-2015-self-adhesive-rubber-shear.fsintpk` (Rouleau, Pirk, Pluymers and Desmet 2015, J. Aerosp. Technol. Manag. 7(2) 200-208: a self-adhesive synthetic rubber in DMA double shear, Table 1's generalized Maxwell fit at `Tr = 20 C`, `G0 = 0.15 MPa` and 12 branches `G_k`, `tau_k`, with WLF `C1 = 9.23`, `C2 = 141.2 K`; each stiffness is `k = G * 2A/h = G * (1/11) m` for the source's two `10 x 10 mm` samples at their nominal `2.2 mm`; the specimen is shear-only, so the card states axis `x` and leaves the other five axes unstated, `0` with a receipt each) + `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (boxes `0.1 x 0.05 x 0.05 m` -> `1.95 kg` and `0.05 m` cube -> `0.975 kg`) + `packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk` (`0.05 m` chamber cube, `C = 319.1346 J/K`) | `transient` | Creep of the rubber mount between two free steel boxes: `drive_x` holds `0.1 N` from relaxed rest (every branch's and the equilibrium spring's displacement declared `0 m`), and all of the mount's heat goes to the aluminium chamber cell, whose temperature shifts the branch times by `a_T`: `2.1819` at `288.15 K` and `0.49373` at `298.0 K`. The two temperatures are bounded by the aluminium card's `sensible-heat` band `288.15..298.15 K`, not by the source's TTSP range `-30..30 C` (`298.0 K` leaves room for the cell's warming); a colder pair needs a sensible-heat card with a wider band. Two `0.25 s` steps per run (`0.5 s` of creep, against `a_T*tau_1` of `0.71 s` and `0.16 s`), exact at their ends: the owner advances the velocities and the 13 stated `x` memories as one exponential a step, and each unstated axis's memory (`0` here) by its own branch's exact decay. The two runs take `7.9 s` and `6.4 s` in a debug build on one core and `2.1 s` and `1.0 s` in release; before bead `frankensim-ks7e6` took the unstated axes out of the exponential they took `185 s` and `195 s`, and `13.4 s` and `12.4 s`. Oracle: the moving box's `velocity-x` at each step end against `exp(A dt)` of the relative system `[v, e_eq, e_1..e_12, 1]` in 50-digit decimal (`<= 1e-9` of its largest value), and each of three planted mutations (equilibrium spring dropped, `a_T = 1`, `tau_1` and `tau_2` swapped) misses by `>= 100x` that. Window ledger: drive work `F*u`, dissipated `W - E` and the network's net port energy `E` (memory plus relative kinetic energy), each `<= 1e-8` relative; `unallocated` exactly `0`; the cell's `C*(T - T0)` is the dissipated heat within `2*ulp(T)*C`; energy residual `<= 1e-18 J`. The cell's warming moves `a_T` by `<= 1e-9` of itself, reported per run. |
| `servo_mass.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`0.1 m` cube -> `m = 7.8 kg`) | `transient` | A free steel cube pushed by a constant `-12 N` and held at `0.05 m` by a declared PID position controller (`kp = 72 N/m`, `ki = 36 N/(m*s)`, `kd = 38.4 N*s/m`) sampled at `16 Hz`, its command held over the four `1/64 s` steps of each sample. Oracle: the same discrete loop written out (at sample `k`, `e = r - x`, `S += e`, `u = kp*e + ki*T*S + kd*(e - e_prev)/T`, then four midpoint steps of the free body under `u - 12 N`): position and velocity at all `769` samples (`<= 1e-12`). After `12 s` the integral term holds the push and the body is within `1e-4 m` of the setpoint (without that term it would settle at `r + push/kp = -0.1167 m`); energy residual `<= 1e-12 J`. |
| `thermostat_pair.fsim` | the cards of `two_body_conduction.fsim` (`C_h = 382.96152 J/K`, `C_c = 255.30768 J/K`, `G = 7.909890527 W/K`) | `transient` | The aluminium pair of `two_body_conduction.fsim` with its `500 W` heater replaced by a declared PI thermostat on `hot` (`kp = 200 W/K`, `ki = 40 W/(K*s)`, setpoint `303.15 K`) sampled at `16 Hz`. The law commands a heater behind a limiter at `0 W`, so `hot` is heated but never cooled; `cold` warms only through the contact. Oracle: the same loop written out (at sample `k`, `e = r - T_h`, `S += e`, `P = max(kp*e + ki*T*S, 0)`, then four midpoint steps of the two-lump conduction pair under `P`, with `C_h`, `C_c` and `G` read from the receipt): both temperatures at all `3841` steps (`<= 1e-9 K`), with `95` samples clamped at `0 W` (a heater that could cool would differ by `0.066 K`). The heat delivered is all in the two blocks (`<= 1e-6 J`), `hot` ends within `0.02 K` of the setpoint after `60 s`, and both blocks stay inside the Atkins validity window (`289.35..305.85 K`, peak `304.71 K`). |
| `diaphragm_pressure_step.fsim` | `../../crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk` (PET) | `transient` | After a 1 Pa step the taut film rang at `290 Hz`. Sound first reached the microphones at 0.75 m and 1.5 m in frames `104` and `209` (counting from zero), within one frame of the travel time. |
| `diaphragm_pickups.fsim` | Same PET film | `transient` | Adding two opposing cardioids recovered pressure and subtracting them recovered the figure-eight signal. Both peak errors were below `1e-12 Pa` across `1536 frames` at the same point. |
| `diaphragm_gas_spring.fsim` | Same PET film and `packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk` | `transient` | A sealed nitrogen chamber raised the frequency to `490 Hz`. The largest pressure change was `1.30 Pa`. The gas adds stiffness as the volume changes. |
| `pneumatic_coupling.fsim` | Two of the same PET films and the same nitrogen pack | `transient` | Equal 0.03 N drives gave `290 Hz` with unchanged gas pressure. Reversing one drive gave `628 Hz` and a peak pressure change of `1.50 Pa`. Each film seals one end of the cell. |
| `drum_strike.fsim` | `../../crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk` (DuPont Mylar PET film, Matsuzawa 1959 viscoelastic bending loss) + `../../crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk` (shagbark hickory, FPL GTR-282, 12% MC) + `packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk` (dilute `N2`, McBride 2002 / Lemmon 2004) | `transient` | Two-head Mylar drum (`r = 0.1778 m`, `h = 0.25 mm`, `T = 2500 N/m`, 3 modal coordinates each) coupled across a sealed `N2` `GasCavity` (`h = 0.3556 m`, `p0 = 90 kPa`, explicit exterior ambient face forces `+-8938.319931279862 N`) struck by a shagbark-hickory tip (`r = 15 mm`, `v0 = -2 m/s`, Hertz contact at `x = 0.0889 m`, `gap = 0.2 mm`) with two baffled-pressure microphones (`mb`, `mr`) at `(0.08, 0.05, 0.35) m` (`48 kHz`, `5 ms`). Oracle: receipted dry-air exterior medium (`293.15 K`, `90 kPa`), strict causal acoustic silence before `floor(0.35/c * 48000)`, arrival onset against `(gap/v0 + 0.35/c) * 48000` (`<= 2` samples), opposite arrival signs (`mb < 0`, `mr > 0`), exact `f32` and `<= 1e-10 Pa` `f64` parity with `fs-runtime` and `fs-runtime-wasm`, and closed window ledger (`<= 1e-10 J`). Cross-check against `fs-couple` `LinearImpactSystem` + `BaffledPressure` (`engine-drum`) lives in `crates/fs-cli/tests/modal_drum_engine_equiv.rs` (`<= 1.25 * pred_nl = 1.221e-3`). |
| `steel316_heated_bar.fsim` | `../system/steel316/stainless-316-nasa.fsmcdpk` (NASA/TP-2010-216435, Table 23) | `transient` | A 20 W heater supplies 20 J to an insulated 40 × 20 × 20 mm bar. The FE model uses the tabulated scalar conductivity isotropically over 273–400 K. Its density and specific heat stay at the 300 K reference. The capacitance-weighted mean rises by `20 / (7960.74 × 467.69 × 0.000016)` K. The source reports no specimen-specific measurements or uncertainty. |
| `nonmatching_thermal_pair.fsim` | `packs/aluminum-pure-thermal-nbs-c447.fsmcdpk` (`rho = 2700 kg/m^3`, `c_p = 945.584 J/(kg*K)`, `k = 218 W/(m*K)` at `293.15 K`, held) + `../system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk` (`P = 7696 kPa`, Table II run 28 knot: `R'' = 3.0946e-5 m^2*K/W`, valid `289.35..305.85 K`) | `transient` | Two abutting `0.048 x 0.024 x 0.024 m` pure-Al slabs (`305 K` vs `290 K`, insulated outer walls, `Bi = 2*L/(k*R'') = 14.23`) lowered via `owners::conduction` onto owned P1 `ConductionBody` meshes with strictly non-matching cross grids (`4x2x2`, 9 trace vertices vs `6x3x3`, 16 trace vertices) joined by `mapped_contact` (`144` overlap quadrature points, `G = A/R'' = 18.613068 W/K`) over `2.7 s` (`54` steps, `Fo = 0.100063`). Oracle: closed-form 1-D Robin series (`b_n tan b_n = Bi`, `Q_exact = 156.317 J`): FE crossed heat matches within `<= 1.2e-2` of initial excess (`8.62e-3`, while a 2-lump model misses by `46.4%`, `53.8x` worse); exact enthalpy conservation `|Q_hot - Q_cold| <= 1e-9 J`; window ledger energy residual `<= 1e-12 J`; verified positive entropy generation (`0.01957 J/K`, every node `> 0`); both slabs remain strictly inside Atkins' `[289.35, 305.85] K` window. |
| `elevator.fsim` | `packs/steel-a36-onlinemetals-reference.fsmcdpk` (OnlineMetals A36 guide: `rho = 7805.73 kg/m^3`, `E = 1.9995e11 Pa`, `nu = 0.26`; every part is a box of it -> platform `M = 1.951 kg`, pawl `J = rho*V*(ly^2 + lz^2)/12 = 1.988e-6 kg*m^2`) + `packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk` (`3 mm`, `1.05 m` -> `K = E f d^2/L = 1.709e5 N/m`) + `packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk` (`mu_s = 0.371`, `mu_k = 0.195`) | `transient` | The safety catch of fs-system's `tests/pawl_catch.rs` (O3b): the platform hangs on a rope tied to a leaf-sprung pawl `5 mm` beside its pin, the rope's torque holding the pawl on a retract stop (a pressed start, `:initial-closure`). A latch frees the rope's fitting at step 32 (`2^-15 s`); the rail's shoes break away, the pawl swings out to its strut, and the platform falls at `a = g - mu_k N/M` onto the second of four tooth plates (Hertz `K = (4/3) E* sqrt(R)`), caught `FIRST + PITCH - ARM (1 - cos 0.3) = 1.807 mm` below its start plus the plate's penetration. Oracle: still before the cut; a second difference of `a dt^2` every step from the rope's slack to the catch (the implicit midpoint); caught within `DEPTH/4` past the plate's top, under the `1.9 mm` requirement. fs-runtime's `tests/elevator.rs` steps it beside the hand-built catch at `dt` and `dt/2`: the same event steps and arrest step, the receipts O3b's constants |
| `balance_hairspring.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`E = 2.12e11 Pa`, Heptonstall et al. LIGO P1400229 Section III.A; `rho = 7800 kg/m^3`) | `transient` | A square steel balance (`10 x 10 x 1 mm` -> `I = rho*V*(lx^2 + ly^2)/12 = 1.3e-8 kg*m^2`) on a revolute staff whose `:spring` mounts a flat spiral hairspring part of the same wire (`12` turns from `0.5` to `2.5 mm`, blade `50 um` thick and `0.3 mm` high -> `k = E*h*t^3/(12*2*pi*r_mean*turns) = 5.8578e-6 N*m/rad`). Released at zero twist turning `80 rad/s`, it swings `w0/omega = 3.7687 rad` (`216` degrees) each way at `omega/(2*pi) = 3.3784 Hz`, about `24 300` beats an hour. Oracle: the implicit midpoint's exact rotation, `theta_n = (w0/omega)*sin(n*phi)` with `phi = 2*atan(omega*dt/2)` (`dt = 1 ms`, all `1001` samples within `64*eps*(n+1)*w0/omega`), the first negative sample at step `ceil(pi/phi) = 149`, the spring's `young_modulus` parameter read from the card (`matdb_claim`), and energy residual `<= 1e-12 J`. |
| `pocket_watch_escapement.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`E = 2.12e11 Pa`, `rho = 7800 kg/m^3`) + `packs/shell-heat-transfer-oil-s2-2011.fsmcdpk` (Shell Heat Transfer Oil S2, May 2011 TDS at `323.15 K`: `rho = 843.5 kg/m^3`, `nu = 2.162e-5 m^2/s`, `mu = 0.01823 Pa*s`) + `packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk` (Bougoffa et al. 2024, *Tribologia* 41(3-4):16-36, CC BY 4.0: `mu_k = 0.24` at `323.15 K`, `0.39` at `473.15 K`) | `transient` | Self-sustaining card-backed pocket-watch escapement composing the `balance_hairspring` oscillator (`I = 1.30e-8 kg*m^2`, `k = 5.858e-6 N*m/rad`, `f0 = 3.3784 Hz`) with a lubricated pivot `shear-film` (`A = 6 mm^2`, `h = 5 um` -> `c_theta = mu*J/h = 2.089e-8 N*m*s/rad`, `zeta = 0.0379`, zero hard-coded damping) and a Swiss-lever `anchor-escapement` (`tau_e = 25 uN*m`, `lift = 0.45 rad`, `draw = 0.15 rad`, `eta = 0.5906` from Bougoffa `mu = 0.24`). Started at half equilibrium velocity (`16.7 rad/s`), the escapement pumps the balance from `1.027 rad` up to its emergent steady-state amplitude `A* = 1.580 rad` (closed form `1.5739 rad`, `0.37%` diff), exhibits the Airy (1826) negative impulse-asymmetry rate shift (`3.363 Hz`, `-0.46%` vs `f0`), closes energy to `<= 1e-12 J` (`-5.36e-20 J`), and responds in the predicted direction to higher Bougoffa pallet friction (`473.15 K`, `mu = 0.39` -> `1.212 rad` vs `1.203 rad` closed form) and cooler Shell S2 pivot oil (`293.15 K`, `5.87x` higher viscosity -> `0.682 rad`). |
| `gas_piston_double_acting.fsim` | `packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk` (McBride et al. 2002 NASA-9 `N2`, Lemmon & Jacobsen 2004) + `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`0.1 m` cube -> `m = 7.8 kg`) | `modal`, `transient` | **Added as a file only (zero Rust changes); completes Slice B double-acting gas piston.** One rigid steel piston between two identical insulated `N2` `GasCavity` chambers (`r = 0.15 m`, `h = 0.20 m`, `T0 = 300 K`, `p0 = 90 kPa`) via opposing `piston-face` interfaces (`:sign 1` on `gas_left`, `:sign -1` on `gas_right`). Static chamber pressures cancel identically (`+p0*A - p0*A = 0`), so zero external force holds exact rest equilibrium (`|v| <= 1e-11 m/s`, `|T - 300 K| <= 1e-11 K`, energy residual `<= 1e-12 J`). Modal: double-acting adiabatic Rüchardt frequency `f_double = sqrt(2)*f_single = sqrt(2*gamma(T0)*p0*A^2/(m*V0))/(2*pi) = 17.004017 Hz` (`<= 1e-6` relative, `damping_ratio <= 1e-6`) plus eight-term verdict on `double_ruchardt_freq >= 16.0 Hz`. Transient (`+500 N` drive, `horizon = 0.02 s`, `dt = 0.5 ms`): opposing chambers oscillate in antiphase with emergent nonlinear adiabatic warming/cooling asymmetry (`gas_right` peaks `> 305 K` while `gas_left` drops `< 295 K`), matching an independent 2-chamber NASA-9 RK4 ODE (`<= 5e-6 m`, `<= 2.5e-4 m/s`, `<= 2e-3 K` on both chambers), energy residual `<= 1e-9 J` (`1.16e-14 J`), and eight-term verdict on `gas_right_temp_max <= 310 K`. |
| `joule_heated_wire.fsim` | `../system/nickel200/nickel-200-annealed.fsmcdpk` (Special Metals Nickel 200 UNS N02200 annealed: `rho = 8890 kg/m^3`, `c_p = 456 J/(kg*K)`, live linear `rho_e(T)` from `9.6e-8 Ohm*m` at `293.15 K` to `1.30e-7 Ohm*m` at `373.15 K`) | `transient` | Electro-thermal Joule-heated Nickel 200 wire (`L = 1 m`, `r = 0.2523 mm`, `A = 2e-7 m^2`, driven at `1 V` for `60 s` via `owners::ohmic` -> `OhmicResistor` + `HeatCapacity`). Live `R(T) = rho_e(T)*L/A` refresh reduces power as the wire heats (`dR/dT > 0`), matching the exact closed-form `R(T)` integral to `5.3e-13 K`, closing the window energy ledger (`<= 1e-12 J`), and refusing outside `[293.15, 1273.15] K`. Oracle: `owner_component_oracles::ohmic_resistor_joule_heating_and_runaway_order` (`observed_order = 2.000024`). |
| `sommerfeld_journal_bearing.fsim` | `packs/aluminum-pure-thermal-nbs-c447.fsmcdpk` (`rho = 2700 kg/m^3`, `c_p = 945.584 J/(kg*K)`) + `packs/shell-heat-transfer-oil-s2-2011.fsmcdpk` (Shell Heat Transfer Oil S2, May 2011 TDS, live `mu(T) = rho(T)*nu(T)` over `[293.15, 473.15] K`) | `transient` | Hydrodynamic cylindrical journal bearing (`R = 25 mm`, `L = 40 mm`, `c = 50 um`, `epsilon = 0.6`) lowered via `owners::journal` onto `fs_tribo::journal::component::JournalBearing` using `JournalGeometry::resistance_factor_m3` and the exact Sommerfeld (1904) full-film multiplier `M(epsilon) = 2(1 + 2*epsilon^2)/((2 + epsilon^2)*sqrt(1 - epsilon^2))`. Live thermo-hydrodynamic `mu(T)` thinning slows deceleration as viscous heat warms the aluminum housing (`heat-route`), refusing above `473.15 K`. Oracle: `owner_component_oracles::sommerfeld_journal_bearing_conformance_order_live_card_and_lowering` (`observed_order = 2.000417`). |
| `eddy_current_brake.fsim` | `../system/nickel200/nickel-200-annealed.fsmcdpk` (Special Metals Nickel 200 UNS N02200 annealed: `rho = 8890 kg/m^3`, `c_p = 456 J/(kg*K)`, live `rho_e(T)` over `[293.15, 1273.15] K`) | `transient` | 2-D FEEC motional eddy-current brake rail (`0.16 x 0.10 x 0.004 m`, `v_0 = 30 m/s`, `B_z = 0.6 T` over `0.06 x 0.05 m` pole) lowered via `owners::eddy_brake` onto `fs_em::conduction::eddy_brake_component::EddyCurrentBrake`. Solves `PlanarConduction::solve_with_motion` once at lowering time on an odd-`y`-symmetric half-plate mesh for exact FEEC `G_em` and emergent Smythe/Cadwell return-path factor `alpha_feec` (zero fitted constants), then refreshes `sigma(T) = 1/rho_e(T)` live as Joule heating warms the plate (thermal fade). Oracle: `owner_component_oracles::eddy_current_brake_feec_order_live_card_and_lowering` (`observed_order = 2.000510`). |
| `luikov_conjugate_plate.fsim` | `../system/steel316/stainless-316-nasa.fsmcdpk` (NASA/TP-2010-216435 Type 316: `rho = 7960.74 kg/m^3`, `c_p = 467.69 J/(kg*K)`, `k = 13.4 W/(m*K)` at `300 K`) | `transient` | 1-D Luikov coupled heat-and-moisture slab (`0.04 x 0.10 x 0.10 m`, `:fidelity (one-d-field 16)`, `D_m = 4e-6 m^2/s`, Soret `delta_T = 0.005 K^-1`, `X_0 = 0.20`, `400 W` outer-face heater, insulated inner face, impermeable gas boundary) lowered via `owners::porous` onto `fs_porous::component::PorousBody1d`. Heating the outer face drives a thermal gradient and Soret moisture migration toward the cooler interior while conserving total moisture mass and closing the energy ledger. Oracle: `owner_component_oracles::luikov_porous_body_order2_and_lowering` (`observed_order = 1.992309`). |
| `neumann_stefan_melting_front.fsim` | `packs/water-liquid-iapws-sr6-08.fsmcdpk` (IAPWS SR6-08(2011) liquid water at `283.15 K`, `0.1 MPa`: `rho = 999.70 kg/m^3`, `c_p = 4195.14 J/(kg*K)`, `k = 0.5788 W/(m*K)`) | `transient` | 1-D Neumann (1860) Stefan freezing front (`0.06 x 0.10 x 0.10 m`, `:fidelity (one-d-field 64)`, `L_f = 333.6 kJ/kg`, `T_m = 273.15 K`, `0.25 K` C^2 mushy width, ice Ih `c_p = 2100 J/(kg*K)`, `k = 2.20 W/(m*K)`, high-Biot convective walls `h = 50 kW/(m^2*K)` at `253.15 K` and `283.15 K` over `180 s`) lowered via `owners::porous` onto `PorousBody1d` + conservative `Conductance` baths. Oracle: `owner_component_oracles::neumann_stefan_melting_front_order2_and_lowering` (`s_num = 5.92 mm` vs exact Neumann `6.24 mm`, `observed_order = 2.008407`, mass & enthalpy closure `<= 1e-11`, latent-heat ablation `> 30%`). |
| `zener_thermoelastic_beam.fsim` | `packs/aluminum-2024-t3-nasa-tn-d6448.fsmcdpk` (NASA TN D-6448 Shieh 1971 Al 2024-T3 at `300 K`: `E = 72.4 GPa`, `nu = 0.33`, `alpha = 23e-6 /K`, `rho = 2705 kg/m^3`, `c_p = 840 J/(kg*K)`, `k = 126 W/(m*K)`) | `transient` | Zener (1937) / Lifshitz-Roukes (2000) thermoelastic bending ring-down on a `98 x 10 x 1 mm` Al 2024-T3 cantilever tuned to the Zener Debye peak (`f_1 ~ 87.0 Hz ~ f_0 = 87.1 Hz`, `Q_peak = 2.531e-3`) lowered via `owners::thermoelastic` onto `ZenerThermoelasticBeam` + `Mass` + `HeatCapacity` (`linear_core_cached = true`). Mechanical bending energy dissipates strictly into beam heating (`> 5%` over `0.1 s`), closing energy `<= 1e-12 J` with strictly positive entropy. Oracle: `owner_component_oracles::zener_thermoelastic_beam_loss_peak_order2_and_lowering` (`observed_order = 1.999183`). |
| `pires_fonseca_laminar_fin_cht.fsim` | `packs/aluminum-pure-thermal-nbs-c447.fsmcdpk` (NBS C447 pure Al bulk `rho = 2700 kg/m^3`, `c_p = 945.584 J/(kg*K)`, Pires-Fonseca 2024 Table 1 fin alloy `k = 200 W/(m*K)`, ambient air `18 C`) | `transient` | Periodic half-channel and aluminum fin (`90 x 1.36 x 11.3 mm`, `b = 1.86 mm`, `t = 0.86 mm`, `:fidelity (lattice-boltzmann :dx 0.0075m)`, `12x(4+2)x8`, `Re = 1200`, `T_base = 40 C`). `fin_peak_temp` reads the hottest cell in K. `base_power` reads watts entering this half-pitch through the base, including transient storage. The Level C comparison covers steady average Nusselt number at fixed geometry. The owner agrees with standalone `cooling-cht` within relative `1e-10` at four laminar points (`Re = 820..2000`), stays within 9.82% of the Re 1200 measurement on Rung 2 (`27x(9+3)x15`), and refuses `Re > 2000`. See `owner_component_oracles::voxel_cht_l4_pires_fonseca_equiv_and_order1` (`observed_order = 1.034352` for backward Euler) and the [fin study](../studies/README.md#interpreting-the-fin-search). |
| `turek_hron_fsi.fsim` | `packs/water-liquid-iapws-sr6-08.fsmcdpk` (IAPWS SR6-08 liquid water `rho = 999.7 kg/m^3` at `283.15 K, 0.1 MPa`, with declared Turek-Hron FSI-1 benchmark `nu = 1e-3 m^2/s`, `Re = 20`) | `transient` | 2-D D2Q9 laminar channel fluid-structure interaction (`1.23 x 0.41 x 1.0 m`, `:fidelity (lattice-boltzmann :dx 0.0205m)`, `tau = 0.53`, off-center rigid cylinder `(0.20, 0.20) m`, `r = 0.05 m`, trailing elastic cantilever flag `0.35 x 0.02 m`, `E = 1.4 MPa`, `rho_s = 1000 kg/m^3`) lowered via `owners::fsi` onto `fs_lbm::core2::component::ChannelFsi2d` bidirectionally coupled on `common_flow` to the fundamental Euler-Bernoulli cantilever mode (`Mass` + `Spring` + `Damper`). Off-center hydrodynamic asymmetry drives emergent flag tip deflection (`6.942e-5 m` vs centered symmetry ablation `1.655e-17 m`), closes energy to `-4.61e-17 J`, and generates strictly positive viscous entropy. Oracle: `owner_component_oracles::turek_hron_fsi_poiseuille_and_two_way_coupling_oracle` (Poiseuille `observed_order = 2.145968`, viscous dissipation within `0.18%` of `12 mu U^2 L / H`). |
| `double_pendulum.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`rho = 7800 kg/m^3` at `293.15 K`) | `transient` | Compound planar steel double pendulum (`0.02 x 0.02 x 0.50 m` upper rod at `q1 = 0.6 rad` and `0.02 x 0.02 x 0.40 m` lower rod at `q2 = -0.4 rad`, revolute hinges about `+Y` in the X-Z plane under `earth-lab-air` gravity along `-Z`, `horizon = 2.0 s`, `dt = 0.5 ms`) lowered whole by `owners.mbd.articulated-tree` onto `fs_mbd::component::articulated::ArticulatedTreeComponent` (RKMK4). Link masses and inertias derive directly from box dimensions and card density. |
| `articulated_arm_7dof.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`rho = 7800 kg/m^3` at `293.15 K`) | `transient` | 7-DOF anthropomorphic steel manipulator arm with alternating Z/Y/Z/Y/Z/Y/Z revolute cylinder links, viscous joint damping, and unilateral elastic joint travel limits (`:limits`, `horizon = 0.5 s`, `dt = 1 ms`), lowered whole by `owners.mbd.articulated-tree` onto `ArticulatedTreeComponent`. |
| `fuel_pin_reactivity_step.fsim` | `packs/uo2-solid-fink2000-iaea1496.fsmcdpk` (Fink 2000 UO2 at `600 K`, 95% TD) + `packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk` (SPERT-III E-Core / Keepin 1957 6-group `beta = 0.0065` / ENDF/B-VIII.0 MT458 / ANSI/ANS-5.1-1979) + `packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk` | `transient` | Lumped VERA 17x17 UO2 fuel-pin axial segment (`r_fo = 4.096 mm`, `h = 0.10 m`, `T0 = 600 K`, `P0 = 300 W`, `horizon = 130 s`, `dt = 0.05 s`) coupled via the VERA/Dittus-Boelter gap-clad-film thermal resistance card (`r_co = 4.750 mm`) to subcooled PWR coolant at `573.15 K`, `15.513 MPa`. Lowered onto `fs_nuclear::component::PointReactor` + `HeatCapacity` with Doppler reactivity feedback; no equilibrium power or temperature is stated. |
| `fuel_pin_fe_centreline.fsim` | `packs/uo2-solid-fink2000-iaea1496.fsmcdpk` + `packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk` + `packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk` | `transient` | 3-D P1 finite-element VERA 17x17 UO2 fuel-pin axial segment (`r_fo = 4.096 mm`, `h = 0.10 m`, 95% TD, `horizon = 20 s`, `dt = 0.25 s`, coolant `573.15 K`, `15.513 MPa`) driven by uniform volumetric fission heat from `PointReactor` via `ConductionBody`'s `PatchPort::Volume("fission")`, with Doppler reactivity feedback evaluated at the P1 volume-mean temperature. |
| `rotor_spinup_bearing.fsim` | `packs/basswood-american-fpl-gtr282.fsmcdpk` (FPL-GTR-282, 12% MC) + `packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk` (SAND80-2114 `Re` `1e4..1e7`) + `packs/aluminum-pure-thermal-nbs-c447.fsmcdpk` + `packs/shell-heat-transfer-oil-s2-2011.fsmcdpk` | `transient` | Two-blade American basswood rotor (`R = 0.4 m`, `R_hub = 0.08 m`, NACA 0012 sections, initial spin `45 rad/s`, constant `1.0 N*m` shaft torque, `horizon = 3.0 s`, `dt = 5 ms`) mounted on a revolute spindle in an eccentric hydrodynamic journal bearing lubricated by Shell Heat Transfer Oil S2 inside a pure-Al housing (`RotorComponent` + `JournalBearing`). No speed, thrust, or temperature rise is prescribed. |
| `glider_phugoid.fsim` | `packs/balsa-fpl-gtr282.fsmcdpk` (FPL-GTR-282, 12% MC) + `packs/aluminum-pure-thermal-nbs-c447.fsmcdpk` + `packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk` (SAND80-2114 `Re` `1e4..1e7`) | `transient` | Free-flight ballasted balsa slope glider (`0.48 m` fuselage, `1.00 m` tapered NACA 0012 main wing at `+3.5 deg`, horizontal tailplane at `-3.5 deg` / `+0.04 m` offset, pure-Al nose ballast, launched at `21.5 m/s` from `z = 100 m` in still `earth-lab-air`, `horizon = 32.0 s`, `dt = 0.04 s`) lowered onto 6-DOF `RigidBody` + `LiftingSurfaceComponent`. No trim speed, glide angle, or phugoid period is stated. |
| `involute_gear_pair.fsim` | `packs/steel-a36-onlinemetals-reference.fsmcdpk` + `packs/iso1996-method-c-spur-20t-40t.fsintpk` (ISO 6336:1996 Method C, `c_gamma = 20 N/(mm*um)`, driver-referred `mesh_stiffness = 105962.67 N*m/rad`) | `transient` | External 20T/40T A36 steel involute spur gear pair (`m = 2 mm`, face width `15 mm`, pressure angle `20 deg`, standard centre distance `60 mm`, bores `4 mm` / `6 mm`; pinion launched at `20 rad/s` into a stationary wheel, `horizon = 1 ms`, `dt = 2 us`). No speed ratio, mesh frequency, or angular-momentum invariant is prescribed; verified with `pinion_turn_bound <= 0.02 rad` in `scripts/e2e/assemblies.sh`. |
| `planar_four_bar_linkage.fsim` | `packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk` (`rho = 7800 kg/m^3`; crank and rocker are each a `0.08 x 0.08 x 0.02 m` plate -> `I = 1.06496e-3 kg*m^2`) + `packs/aluminum-pure-thermal-nbs-c447.fsmcdpk` (the monitored housing) + `packs/iso1996-method-c-spur-20t-40t.fsintpk` + `packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk` (the cards the two interfaces cite) | `transient` | Grashof crank-rocker (ground `0.24 m`, crank `0.08 m`, coupler `0.20 m`, rocker `0.18 m`) with the crank launched at `12 rad/s` from `0.6 rad`, a `2000 N*m/rad` coupler and `0.005 N*m*s/rad` of drag at the rocker's pivot (`horizon = 0.2 s`, `dt = 2 ms`). No rocker motion is declared. Oracle: the vector loop `l2 e^(i th2) + l3 e^(i th3) = l1 + l4 e^(i th4)` closed by the law of cosines. The crank turns `2.1658 rad` and the rocker swings `0.7135 rad` against the loop's `0.7139 rad`, inside the `0.0088 rad` of twist the launch energy could store in the coupler; spin, twist and pivot heat add up to the launch energy within `1e-11` of it at every step, and the other assembly branch of the same links fails both (`crates/fs-runtime/tests/planar_four_bar_linkage.rs`). |

### Material Card Disclosure (`two_body_conduction.fsim`)

The bulk heat capacities use elemental aluminum from NBS Circular C447 Table 67
(`aluminum-pure-nbs-c447`), whereas the vacuum contact-resistance curve is
Atkins (1964) Table II runs 23-28 measured on lathe-cut 6061-T6 aluminum alloy
faces (`6061-T6 aluminum alloy`). Both parts are aluminum so only the alloy
differs between bulk and surface cards; this mismatch is disclosed rather than
masked under a single material label.

**One-way film (`shear_film_pair.fsim`):** `mu` is read once at the declared `313.15 K`
and held; it does not follow the film's temperature, and the receipt marks that key `held`.

**Material card & model disclosures (`block_on_belt.fsim`):** bulk mass is sized to the
500 g dead weight from `steel-music-wire-ligo-p1400229` (`0.05 x 0.05 x 0.02564102564102564 m`
-> `m = 0.5 kg`; the PLA sample's own mass is neglected, and `N = 5 N` follows Section 2.5.1's
printed rounding of `0.5 kg * g = 4.90 N`). Friction values `mu_s = 0.371` and `mu_k = 0.195`
come from Katsivardi et al. (2025) Table 3 (3D circle geometric pattern, not Table 2; `n = 3`,
printed `+/- 0.006` and `+/- 0.003` are undefined in the source -> `UncertaintyModel::Unstated`).
Unstated in Section 2.5.1: counterface metallic-plate alloy/finish and test temperature/humidity
(Section 2.5.2's ball-on-disk conditions are not carried over). Model assumptions: `k = 1000 N/m`
is the device's design choice rather than a tribometer property; `mu_s` is the first peak from rest
(Section 3.4.1) reused at every re-stick; `mu_k` was measured at `2.5 mm/s` and is held constant
(one-way, marked `held` in the receipt) even though relative slip speed peaks near `41.9 mm/s` (`v + sqrt(v^2 + (d*omega)^2) = 16.8 x v`)
with no rate data; and because nothing measured a heat partition between the PLA sample and plate,
neither side declares thermal physics so all friction heat routes to ambient
(`default: no thermal side; all heat to ambient`).

**Pressure actuator (`diaphragm_pressure_step.fsim`).** A 0.1 m radius,
0.1 mm thick film carries 800 N/m of tension. The net load on the face
is the differential pressure times the disk area. The first circular
membrane mode predicts `f = j sqrt(T/(ρ h))/(2πR)` and a volume acceleration
amplitude `4F/(j² ρ h)`, where `j` is the first positive zero of J₀ and
`ρ h` is the film mass per unit area. At axial distance `d`, the far-field
pressure amplitude is this acceleration times `ρ_air/(2πd)`. The runtime
test checks frequency within 3%, pressure within 5% and the first nonzero
sample within one frame of geometric arrival at 0.75 m and 1.5 m.
These checks apply to the fundamental in dry air. The model omits fluid
reaction, higher modes and enclosure reflections.

The four diaphragm rows report rounded results from the lab's WebAssembly
runtime. Each run took 6,144 mechanical steps at 192 kHz and read 1,536
microphone frames at 48 kHz. Frequency comes from rising zero crossings
after the first 10 ms. For the sealed cases, the chamber starts at 90 kPa
and its pressure is uniform. Motion together leaves the volume unchanged.
Opposed motion doubles the gas contribution to the squared frequency.
The [runtime tests](../../crates/fs-runtime/tests/runtime_core.rs) check
travel time and pickup identities. The [lab tests](../../apps/instrument-lab/tests/drum-assembly-runtime.test.mjs)
check the sealed frequencies to 3%, the pressure-volume relation and
reciprocity when the driving face changes.

**Material card & model disclosures (`drum_strike.fsim`):** Mylar PET film
(`crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk`) and
shagbark hickory (`crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk`)
are reused in place alongside `packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk`.
Damping is viscoelastic film bending loss only (no air loading, radiation backreaction,
or rim loss); the `AcousticMicrophone` probes evaluate the one-way baffled-pressure
Rayleigh integral in dry exterior air (`293.15 K`, `90 kPa`, no shell diffraction or
room reflections); exterior ambient pressure on both heads is declared explicitly as
`+-8938.319931279862 N` (`90 kPa * pi * r^2`) with no hidden ambient force.

**Material card & model disclosures (`nonmatching_thermal_pair.fsim`):** Reuses
`packs/aluminum-pure-thermal-nbs-c447.fsmcdpk` (elemental aluminum at `293.15 K`)
and `examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk` (6061-T6 alloy
lathe-cut vacuum contact at `P = 7696 kPa`, Table II run 28) with the same disclosed
bulk-vs-alloy distinction as `two_body_conduction.fsim`. Bulk `rho`, `c_p`, and `k`
are queried once at `293.15 K` and held constant (receipted as `.held`) over
`[290, 305] K`; no temperature-dependent `k(T)`, `Cp(T)`, or `R''(T)` is claimed.

**Material card & model disclosures (`elevator.fsim`):** The A36 values are a supplier
guide's printed numbers (the card says so: an engineering reference model, no matched
specimens, test temperature and method unstated), not a test of this steel. Katsivardi et al.
(2025) measured PLA on a metal plate at one point, `N = 5 N` and `2.5 mm/s`; the shoes press
with that `N`, but the platform slides up to `0.18 m/s` at the catch, and `mu_k` is held there
with no rate data. The Hertz laws are declared modelling choices with no source: tip radii
`5 mm` (plates) and `0.5 m` (stops), and restitutions `0.8` at `0.18 m/s` (a plate, near the
speed it is struck at) and `0.05` at `0.4 m/s` (a stop, nearly plastic, near the heel's speed
at the strut), from which `chi` follows (Hunt-Crossley). The rope is vertical with its steel
lumped in the fitting, an A36 box of `25 g` (the rope's metallic steel is `26 g`); the pawl's
mass does not move with the platform (no coupled mass matrix), and its tip has no friction.
Every heat goes to ambient sinks. The Hertz contacts declare O3b's reaction tolerance,
`:force-tolerance 1e-9N`: at `dt / 2` the strut's force cannot settle to the default `1e-12 N`.

## Reproducing the Tracked Card Packs

The material and interface packs under `examples/assemblies/packs/` are built deterministically
from `data/matdb/seed-v1/` via `xtask matdb-pack`:

```bash
cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/steel-music-wire-string-heptonstall-ligo-p1400229/manifest.tsv \
  --material-state "steel-music-wire-ligo-p1400229" "solid" "drawn untreated music wire" 0 \
  --out examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/aluminum-pure-thermal-nbs-c447/manifest.tsv \
  --material-state "aluminum-pure-nbs-c447" "solid" "elemental aluminum, NBS C447 Table 67" 0 \
  --out examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/aluminum-pure-thermal-nbs-c447/manifest.tsv \
  --material-state "aluminum-pure-nbs-c447" "solid" "elemental aluminum, NBS C447 Table 67, sensible-heat law" 0 \
  --models data/matdb/seed-v1/aluminum-pure-sensible-heat-nbs-c447/manifest.tsv \
  --out examples/assemblies/packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/dowfrost-pg50-40-60c/manifest.tsv \
  --material-state "dowfrost-pg50" "liquid" "inhibited DOWFROST aqueous solution, 50 volume percent propylene glycol, Dow 2007 guide" 0 \
  --out examples/assemblies/packs/dowfrost-pg50-40-60c.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/eps-nist-srm1453-2013/manifest.tsv \
  --material-state "eps-nist-srm1453-2013" "solid" "expanded polystyrene thermal insulation board, NIST SRM 1453 (SP 260-175)" 0 \
  --out examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/nitrogen-transport-lemmon2004/manifest.tsv \
  --models data/matdb/seed-v1/nitrogen-nasa9-mcbride2002/manifest.tsv \
  --species data/matdb/seed-v1/nitrogen/manifest.tsv \
  --material-state N2 gas dilute-ideal-gas 0 \
  --out examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/wire-rope-6x19m-fc-aisi-us4887422-pfeifer/manifest.tsv \
  --material-state "wire-rope-6x19m-fc" "solid" "6x19M-FC wire rope, AISI 8x19G elevator modulus" 0 \
  --out examples/assemblies/packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/steel-a36-onlinemetals-reference/manifest.tsv \
  --material-state "steel-a36-onlinemetals" "solid" "hot-rolled A36 structural steel, OnlineMetals supplier-guide reference" 0 \
  --out examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/katsivardi-2025-pla-metal-dry-air-interface/manifest.tsv \
  --out examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/rouleau-2015-self-adhesive-rubber-shear-interface/manifest.tsv \
  --out examples/assemblies/packs/rouleau-2015-self-adhesive-rubber-shear.fsintpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/stainless-304-nist-cryogenic/manifest.tsv \
  --material-state "stainless-304-nist-cryogenic" "solid" "304 stainless steel UNS S30400, NIST cryogenic thermal, elastic and expansion fits" 0 \
  --out examples/assemblies/packs/stainless-304-nist-cryogenic.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/invar-fe36ni-nist-thermal-reference/manifest.tsv \
  --material-state "invar-fe36ni-nist-thermal-reference" "solid" "Invar Fe-36Ni UNS K93600, NIST thermal, elastic and expansion fits" 0 \
  --out examples/assemblies/packs/invar-fe36ni-nist-thermal-reference.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/beryllium-copper-c17200-ngk-reference/manifest.tsv \
  --material-state "beryllium-copper-c17200-ngk-reference" "solid" "UNS C17200 beryllium copper, NGK Metals physical-property reference at 293.15 K" 0 \
  --out examples/assemblies/packs/beryllium-copper-c17200-ngk-reference.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/beryllium-copper-nist-thermal-reference/manifest.tsv \
  --material-state "beryllium-copper-nist-thermal-reference" "solid" "beryllium copper, NIST cryogenic thermal and relative-expansion fits" 0 \
  --out examples/assemblies/packs/beryllium-copper-nist-thermal-reference.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/shell-heat-transfer-oil-s2-2011/manifest.tsv \
  --material-state "shell-heat-transfer-oil-s2-2011" "liquid" "Shell Heat Transfer Oil S2, May 2011 TDS typical physical properties 0..200 C" 0 \
  --out examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil-interface/manifest.tsv \
  --out examples/assemblies/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/water-liquid-iapws-sr6-08/manifest.tsv \
  --material-state "water-liquid-iapws-sr6-08" "liquid" "IAPWS SR6-08(2011) liquid water at 0.1 MPa" 0 \
  --out examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/aluminum-2024-t3-nasa-tn-d6448/manifest.tsv \
  --material-state "aluminum-2024-t3-nasa-tn-d6448" "solid" "Al 2024-T3, NASA TN D-6448 Shieh (1971)" 0 \
  --out examples/assemblies/packs/aluminum-2024-t3-nasa-tn-d6448.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/air-dry-ussa1976/manifest.tsv \
  --material-state "air-dry-ussa1976" "gas" "Dry air, U.S. Standard Atmosphere 1976" 0 \
  --out examples/assemblies/packs/air-dry-ussa1976.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/uo2-solid-fink2000-iaea1496/manifest.tsv \
  --material-state "uo2-solid-fink2000-iaea1496" "solid" "Unirradiated stoichiometric solid UO2, Fink (2000) / IAEA-TECDOC-1496" 0 \
  --out examples/assemblies/packs/uo2-solid-fink2000-iaea1496.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/point-reactor-spert3-ecore-u235-thermal/manifest.tsv \
  --material-state "point-reactor-spert3-ecore-u235-thermal" "solid" "SPERT-III E-Core 4.80 wt% U-235 thermal point-reactor parameters, Keepin 1957, ENDF/B-VIII.0 MT458, ANS-5.1-1979" 0 \
  --out examples/assemblies/packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/pwr-uo2-pin-to-coolant-vera-dittus-boelter-interface/manifest.tsv \
  --out examples/assemblies/packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/airfoil-naca0012-sheldahl-klimas-1981/manifest.tsv \
  --material-state "airfoil-naca0012-sheldahl-klimas-1981" "solid" "NACA 0012 symmetrical airfoil section, Sheldahl & Klimas (1981) SAND80-2114 Table 2, 0..180 deg, Re 1e4..1e7" 0 \
  --out examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk

cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/airfoil-naca2412-naca-tr824/manifest.tsv \
  --material-state "airfoil-naca2412-naca-tr824" "solid" "NACA 2412 cambered airfoil section (24-in smooth chord), Abbott, von Doenhoff & Stivers (1945) NACA TR-824 p. 136, Re 3.1e6..8.9e6" 0 \
  --out examples/assemblies/packs/airfoil-naca2412-naca-tr824.fsmcdpk
```

The third pack has the second one's claims plus the `sensible-heat` model, so
its thermal-only solids lower to the owners' thermal timeline; the two-body file
keeps the second pack and its lumped lowering.

The thermal contact interface pack is reused in place from
`examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk`
(built from `data/matdb/seed-v1/atkins-1964-al6061t6-lathe-0p30um-vacuum-interface/`).

## Running the End-to-End Lane

```bash
scripts/e2e/assemblies.sh --artifact-dir /tmp/frankensim-assemblies-e2e \
  --prebuilt-binary target/debug/frankensim
```

Omit `--prebuilt-binary` on a clean git tree to build and run directly from
committed sources.

## Scope & No-Claim Boundary

- **Requirement verdicts & eight-term QoI budgets:** Every gallery `.fsim`
  run (all 16 tracked assemblies across every executed analysis mode)—including
  `shear_film_pair.fsim` (`cell_temp_limit <= 294 K`), `gas_piston.fsim`
  (`ruchardt_freq >= 11.5 Hz` on modal `modal.frequency_hz`, `gas_temp_max <= 310 K`
  on transient `gas_temp`), `gas_piston_double_acting.fsim`
  (`double_ruchardt_freq >= 16.0 Hz` on modal `modal.frequency_hz`,
  `gas_right_temp_max <= 310 K` on transient `gas_right_temp`),
  `block_on_belt.fsim` (`block_pos_cap <= 0.005 m`),
  `two_mass_chain.fsim` (`mode2_freq >= 2.0 Hz`, `outer_eq_ext >= -0.08 m`,
  `outer_pos_limit <= 0.25 m`), `rubber_mount_creep_{288k,298k}.fsim`
  (`chamber_temp_limit <= 298.15 K`), `servo_mass.fsim`
  (`setpoint_final_cap <= 0.06 m`), `thermostat_pair.fsim`
  (`hot_atkins_window <= 305.85 K`), `drum_strike.fsim`
  (`batter_mic_peak <= 100 Pa`), `nonmatching_thermal_pair.fsim`
  (`hot_temp_window <= 305.85 K`), `balance_hairspring.fsim`
  (`swing_cap <= 4.5 rad`), and all four `forced_oscillator.fsim` modes
  (`pos_limit`, `mode1_freq >= 1.5 Hz`, `harm_peak <= 0.25 s`,
  `eq_extension >= -0.06 m`; all declared limits (illustrative))—ends with a
  populated eight-term verdict table checked by `scripts/e2e/assemblies.sh`.
  Nominal values come from the declared step/analysis run, discretization comes
  from `2 * |stat(dt) - stat(dt/2)|` (bounding the closed-form errors:
  `2.01e-7 >= 1.34e-7 m` on `forced_oscillator`, `1.68e-6 >= 1.12e-6 K` on
  `two_body_conduction`; halved linearisation/probe step on modal, harmonic,
  and `dim > 0` stationary), modal roundoff uses the verified Wilkinson
  eigenpair bound (`(||A x - lambda x|| + 16*n*eps*||A||_F)/|y^H x|`, falling
  back to `NO-DATA` for repeated/defective modes or `dim > 64`), rotational
  angle (`rad`) roundoff uses mounted `torsional_stiffness`, and roundoff stays
  `NO-DATA` where no verified conversion exists (harmonic, `dim > 0`
  stationary, free-body position, far-field microphone pressure, or FE slab).
  Built-in state/transfer probe units come from each component's
  declared state/port dimensions; requirements on untyped `"SI"` probes refuse by
  name. Gallery cards other than SRM 1453 carry `UncertaintyModel::Unstated`, so
  those verdicts remain `indeterminate` (`Estimate`-only). For `srm1453_slab.fsim`,
  the 3.35 W design limit and apparatus tolerances are declared assumptions.
  The SRM 1453 expanded uncertainty includes the 1-D guarded-hot-plate apparatus
  contribution under the certificate conditions (SP 260-175 Eq. (17), sec. 7.2,
  Eq. (8) and A1.3.2). Independent face tolerances allow a temperature difference
  of 19.9 to 20.1 K, while the source covers only 20 K. The model-form term
  bounds the difference (0.0018 W) from the card's values around both faces,
  assuming the board never conducts less as it gets warmer. The verdict is `pass`.
  The separate fixed-face control varies ambient temperature alone among the
  boundary inputs and reports `pass` at 3.35 W.
- **Heatsink-as-assembly (gallery item 6):** `examples/heatsink-fan/heatsink-fan.fsim`
  is not yet expressible as a `.fsim` assembly because it requires STL geometry
  ingestion, non-lumped CHT/conduction fidelity, and 3-D field QoIs beyond the
  current lumped assembly lowering path.
- **Authority:** These runs provide **Estimate-only** numerical, conservation,
  determinism, and provenance verification against closed-form analytical
  oracles; they make no experimental or physical-validation claim.
