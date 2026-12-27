# CONTRACT: fs-couple

> **Layout (restored 2026-11-09).** This contract is an index plus part files. Once this file grew
> past 1 MiB (1,048,576 bytes), some commits replaced the whole contract with their one new
> section; no edit below that size ever did. The cause has not been identified: the cutting commits
> are ordinary multi-file commits, so a tool that cannot read past 1 MiB and then writes the file
> whole is the likely kind of cause.
> This file was cut to a single section 18 times between 2026-10-30 and 2026-11-09; the text written before 2026-11-05 19:45 (2.3 MB) was absent from then until this restore.
>
> - All earlier contract text is in `contracts/part-NN.md`, unchanged. A higher part number is newer;
>   inside a part, sections are newest first, as they were in the single file.
> - Add a new section under "New sections" below, newest first.
> - There is no size limit on this file or on the parts (owner ruling, 2026-11-09). If a tool shows
>   you this file empty or cut short, do not write it back whole: add your section with a patch, and
>   check that `git diff --stat` shows no large deletion here before you commit.
> - The ten required sections are in the parts named under their headings below.

## New sections (newest first)

### Porous wall lining on a rigid cavity (`render::plate::impact::cavity::lining`)

`CavityWallLining` puts a rigid-backed porous layer on chosen rigid faces of a
rectangular cavity (`vibroacoustic::RectangularWalls`, never the moving top).
The layer is the existing rigid-frame JCA(L) diffusive realization
(`fs_material::porous::diffusive::PorousDiffusive`) on a staggered
one-dimensional slab of 1 to 32 slices (16 by default). No porous law is
reimplemented and nothing is fitted to acoustic targets. The layer meets the
cavity's pressure modes through the exact wall Gram matrix of the cosine basis
(`vibroacoustic::rectangular_cavity_wall_gram`), one skew-symmetric port per
wall channel. `CavityCoupling::attach_wall_lining` accepts one lining on an
unlined, neck-free basis of matching mode count without external compression
memory, and refuses anything else.

The time-domain exchange (`prepare_exchange`) advances cavity and lining by
implicit midpoint. The viscous and thermal arms reduce to positive
resistances, so each step stores energy reversibly and dissipates a
nonnegative amount, and uniform compression stays sealed at DC. `energy()`
includes the lining's stored energy; `lining_energy()` reports it alone.
`impedance` and `dynamic_stiffness` refuse a lined cavity and name
`VibroacousticModel::with_cavity_boundary_admittance` for harmonic work.

Tests: `tests/cavity_porous_lining.rs` (the slab against the exact JCA(L)
surface admittance, the wall Gram matrix against exact areas, passivity,
energy closure and the sealed DC mode). No claim covers more than one layer per
cavity, non-rectangular cavities, a vibrating frame, or agreement of a lined
render with a measured instrument.

### Pressure reflection at a coupling boundary

`fs_duct::reflectance::ReflectionPlan` owns the inverse harmonic transform
for scalar driving points, modal matrices and regional orifice transfers.
Matrix assembly checks cancellation between entries. The matrix and outlet
paths reuse scratch only on the same grid. Coupling still selects the
window and ladder, folds the scalar and modal precursors, imposes the
outlet delays and tests the resulting gains. A successful transform
alone gives no guarantee of a passive line or converged resonance.
This change leaves the wind taper and its grid dependence unchanged.

### Vocal tract changes and rejected glottal samples

`TractVoice::morph_step` uses the supplied medium for both the characteristic
line and the volume-flow impedance. It carries the newest outgoing samples
that fit the new line and recomputes its returning pressure before committing
the chart. G3/G5 `vt_005` compares a gas change with direct initialization
and checks that an unchanged, sounding tract retains its waves.

The one-mass glottal valve refuses mucosal delays above 8,192 samples
(64 KiB of values). Two-mass and body-cover valves model phase mechanically.
An invalid pressure or impedance, or a refused fixed-line push, leaves
fold coordinates, gap history, channel momentum and force counts unchanged
(G0 `gl_032`, `gl_033`). A failed crossfade still follows the moving
line's poison rule. These checks cover the fold step, without a rollback
guarantee for a subsequent upstream airway commit.

### Optional side-port covers and jet receptivity (frankensim-0vpl7)

The `(duct ...)` clause accepts `:cover-radius` and `:rim-width` as
a pair of lengths. These give the moving disk radius and the radial width
of the supporting rim. Both apply to every outlet. The default retains the
free termination. The device passes the independent opening fractions to
`fs_duct::live_duct` for the air load. See its contract for the height
approximation and limits. G3 `g3_partial_vent_reads_both_disk_dimensions`
exercises invalid pairs and the inlet pressure response to partial opening.

The `(jet-edge ...)` clause accepts `:receptivity total` (default) or
`:receptivity oscillatory`. In the second case only fluctuating transverse
velocity perturbs the sheet, following the distinction between mean flow
and acoustic velocity in [Terrien et al., Acoustics 2012](https://www.lam.jussieu.fr/Publications/Conferences/Acoustics_2012_Terrien.pdf#page=3).
Our uncalibrated approximation replaces the leaky integral `1/(s + w)`
by `s/(s + w/2)²`, using the same `w = 2π × 55 rad/s`. It rejects a
constant bias while retaining the first two high-frequency terms. It
omits static jet deflection by steady crossflow. G1
`g1_receptivity_rejects_steady_drift_after_the_step_transient` in
`fs-aeroac` checks convergence to the analytic unit step and decay to zero.

### Rate-free omitted-relaxation bound (`OmissionBound::RateFree`, `frankensim-irp-v5-instrument-realism-pexfp.371`)

`air_path::OmissionBound` now distinguishes `OmissionBound::RateFree { db }` (label
`"rate-free"`) from `OmissionBound::StandardAirConvention { db }` (label
`"standard-air-convention"`), with `air_path::relaxation_omission_for_medium` and
`air_path::relaxation_omission_for_record` backed by
`fs_material::relaxation::rate_free_vibrational_bound` (zero enumeration-ratchet additions):

- **Selection:** Explicit species records (`GasRecord::Mixture` or `GasRecord::Thermochemical`)
  whose present species all appear in `known_species_vibrational_modes` receive
  `OmissionBound::RateFree { db }` (covering Stokes-Kirchhoff plus the exact multi-reservoir
  complex-`c_v` relaxation envelope). `GasRecord::Legacy` records and mixtures containing any
  unlisted species retain `OmissionBound::StandardAirConvention { db }`.
- **Receipt propagation:** `air_path::input::observer_filter` attaches the record-aware omission
  bound whenever `StokesKirchhoff` or `Lossless` is selected, and `music_render` plate provenance
  JSON (`plate_input.rs`) emits `omission_bound_kind`, `omission_bound_db`,
  `molecular_omission_standard_air_convention_db`, and `omission_scope` naming which label applies.

### Harmonic balance and continuation on scalar port graphs (`frankensim-irp-v5-instrument-realism-pexfp.175`)

`port_graph::PortGraphOrbit` implements `fs_orbit::OrbitProblem` and
`fs_orbit::ContinuableProblem` over any closed scalar `PortGraph` without
`Dirac` junctions. Nodes are partitioned into pointwise-in-time real nonlinear
islands (`bind_island`) and frequency-domain linear transfer ports
(`bind_linear_port`); junction signs (`CommonEffort` / `CommonFlow`) and
optional positive per-junction coordinate/row scales assemble `P(s) X_n = G_n`
directly from the graph's declared schemas.

- **Exact parity & threshold reporting:** `build_reed_bore_orbit` binds a
  quasistatic `fs_phs` Bernoulli reed island and a `fs_duct` Bessel TMM bore
  admittance over a 2-node `PortGraph` (disclosing `DEFAULT_DC_FLOOR_HZ = 1.0`
  for the open-pipe `Z(0) -> 0` limit). `linear_hopf_threshold`,
  `hb_existence_threshold`, and `reed_thresholds` report Hopf onset, nonlinear
  HB orbit existence, W1a `ReedBoreVoice` port-graph TD onset/extinction sweeps,
  harmonic/time-step ladder bounds, and hysteresis widths.
- **Explicit no-claims & refusals:** Dynamic/complex islands refuse explicitly
  (`bind_complex_island` and `mass_kg > 0` return
  `JunctionRefusal::Invalid("complex_island_unadjudicated")`) until the
  `exp(+i omega t)` vs `exp(-i omega t)` convention (DEF-01) is adjudicated for
  graph-assembled dynamic islands. `Dirac` junctions, non-scalar ports, unbound
  nodes, and non-positive scales refuse cleanly; harmonic balance remains an
  acceleration and cross-check, never the sole Q1 time-domain acceptance gate.
- **Verification (`tests/port_graph_orbit.rs`):** `<= 1e-12` relative parity
  against hand-written `ReedHb` orbit coefficients and threshold, N = 5/9/13
  harmonic-truncation convergence, W1a TD onset/extinction and hysteresis
  comparison, complex-island refusal, and harmonic cap+1 refusal.

### Floating rigid-body multi-span termination junction (`frankensim-wcoys`)

`floating_termination::FloatingTermination` couples `N >= 1` tensioned waveguide spans
(cables, belt spans, suspended platform tendons, or instrument afterlengths) to a single
suspended 6-DOF rigid body whose spatial inertia is validated and owned by
`fs_mbd::articulated::SpatialInertia` (`[angular, linear]` ordering about reference origin `O`)
and whose traveling-wave terminals obey `fs_vfit::waveguide::network::WaveguideNetwork`'s
simultaneous scattering algebra (`f_k = a_k + b_k = 2 a_k - Z_k v_k`, `b_k = a_k - Z_k v_k`).

- **Power-preserving kinematics:** Attachment `k` at body-frame offset `r_k` with unit
  polarization `e_k` defines Jacobian row `g_k = [r_k x e_k, e_k]`, mapping rigid-body
  velocity `v` to simultaneous attachment velocity `v_k = g_k . v` and pulling back span
  forces `f` into spatial wrench `w_spans = sum_k f_k g_k = [tau_O, F_O]`. Instantaneous
  power is preserved identically (`w_spans . v == sum_k f_k v_k`).
- **Exact midpoint passivity:** Implicit midpoint integration over `dt > 0` solves the
  constant SPD `6 x 6` operator `A = (2/dt) M + C + (dt/2) K + G^T Z G` via a diagonally
  equilibrated Cholesky factor computed once at construction. Every accepted step satisfies
  `dT_body + dV_body + D_body - W_spans_into_body - W_ext == 0` to floating-point roundoff,
  guarantees monotonic total-energy decay under passive damping (`C >= 0`, passive far-end
  terminations), and recovers independent fixed reflections (`b_k -> +a_k`, zero cross-talk)
  at rate `O(1/alpha)` as support stiffness `K = alpha K_0 -> infinity`.
- **Atomic multi-span composition & receiver seam:** `step_waveguide_pair`,
  `step_waveguide_networks`, and `step_single_network` validate clocks/impedances and preview
  all waveguide networks before advancing any wave buffer or rigid-body state.
  `evaluate_measured_velocity` and `external_load_line` expose measured-velocity kinematics
  and the exact simultaneous 6-DOF Thevenin load line `(v_free, A^{-1})` before connecting
  any acoustic receiver.
- **Verification (`tests/floating_termination.rs`):** Opposite-displacement force cancellation
  and analytic couple torque on symmetric eccentric lines, in-phase force / zero-torque and
  cross-span work exchange, lossless conservation and damped passive decay on 3-D asymmetric
  4-span cable saddles, rigid-support stiffness sweep to fixed reflections, measured-velocity
  and closed-loop simultaneous receiver feedback closure, `SO(3)` rotation invariance, hostile
  refusals, atomic rollback on preview failure, and bitwise determinism.
- **Scope limits (no-claims):** Linearized small-displacement rigid-body kinematics about the
  reference pose; finite large-angle `SE(3)` geometric stiffness, gyroscopic `omega x (I omega)`
  torque, unilateral slack/lift-off, and acoustic radiation receivers remain outside this claim.

### Scalar port-graph residuals and analytic tangents (pexfp.164)

`port_graph::JunctionProblem` binds each node's `PortTangent` and accepted
state for one positive step. It implements `fs_solver::FallibleNonlinearProblem`.
There is one unknown per common-effort or common-flow junction in declaration
order. Every endpoint receives that variable and returns its conjugate.
Binding checks local port order, identifiers, role, kind, SI dimensions and
scalar pairing. Field, stream, signal, heat and Dirac bindings are outside
this interface.

The graph uses outward flow. Components count power into the owner. Thus
the signed gather B applies the law sign for effort inputs and its negative
for flow inputs. The residual sums −Bᵀ f(Bx) and the Jacobian action sums
−Bᵀ Df(Bx) Bv in node order. A refused or cancelled evaluation leaves the
destination untouched. Trials never publish component state. Even a
converged interface solve requires separate step admission.

G1/G3 `port_graph_tangents` checks three modal banks against a direct solve
and central differences, a nonlinear capacitor across a constitutive knot,
and signed storage and cancellation. This covers matrix-free interface
equations only. The local reed–bore schedule is unchanged. Full-state Schur
elimination, thermal faces and an accepted global step remain outside this
claim.

### Glottal cycle and spectrum support (frankensim-5r4d5)

For an admitted pitch, `GlottalQois` counts intervals between upward mean
crossings. Fewer than three intervals or any interval outside 60–140% of
the initial YIN period leaves jitter undefined. Equal periods can give a
measured zero. Spectral slope needs at least two of the six fitted harmonics
above the numerical and residual floor. G0 and G1 cover both decisions.

`vw_003` renders both folds on the same /u/ tract and round-trips a fresh
D21 receipt in memory. Both rows include the support counts, fitted peaks
and residual RMS. Jitter and slope enter the comparison independently when
both folds support them. The rationale retains one-sided observations.
The stored decision remains historical. This fixture measures neither an
onset threshold nor perceived voice quality.

### Open flute jet feedback (.20.31)

Optional `jet_feedback acoustic PATH_M` before `jet_length_domain`
estimates the through-flow of a free lip jet on a fixed open fingering.
The one-way length follows the bore to the first open vent, including its
chimney. Two successive moving averages use the rounded round-trip time
at the source sound speed. One period rejects the standing harmonics of
an ideal open cylinder. The second average reduces first-order leakage
from detuning. This is an approximation for a branched, lossy instrument.
There is no claim of a measured separation of steady and acoustic flow.

Only accepted velocities through the **previous** step enter this
estimate. The current trial and the committed jet see the same subtraction.
The onset seed, physical inlet flow, loss laws and work accounting are
unchanged. Each averaging stage stores one round trip of f64 velocities,
bounded by the existing convection history length. The history continues
through rests. The original full-flow feedback remains the default.
G3 `g3_acoustic_feedback_changes_the_jet_independent_of_audio_blocks`
checks limits, response and partition invariance.

### Projected flute edge (.20.29)

Optional `jet_edge ellipse INCIDENCE_RAD` after the window and any
`jet_forcing_area`, before `jet_length_domain`, uses the mouth aperture
rectangle as the bounding box of a planar elliptical rim. The free jet
must fit along the hole and use `jet_cut_width station`, zero relative tilt
and fixed incidence in [0, π/2). For half axes a across and b along, the
outside offset at z increases by a sin(incidence) (1 − √(1 − (z/b)²)).
Eight Gauss–Legendre nodes average the cut across the current span.
The same split at zero displacement supplies the lumped momentum baseline.
With `momentum_drive bickley-profile`, each node uses its local flow
fraction f to compute the change from its own rest momentum. Only then
are the pressures averaged. Each strip satisfies 0 ≤ dJ/dQ ≤ ρU and
its cut increases with deflection. The positive quadrature weights
therefore preserve the same bound for the implicit mouth solve.

G3 `g3_elliptical_edge_preserves_the_flat_limit_and_moves_the_split`
checks the zero-incidence limit, pressure change, block partition and
work balance for both drives. The quadrature is approximate, particularly for wide jets
and narrow shear layers. All slices share one station response and delay.
The acoustic load remains fixed. No measured rim shape or timbre claim.

### Free lip jet height (.20.28)

An optional `jet_height_min H_MIN_M` immediately after `jet_length_domain`
prepares a free Kutta sheet for a length-valued `jet-height` track. The
flue height is the upper bound and reference. The span covers the full
rectangle of allowed distances and heights in X = W/(0.75 h). Narrowing
the jet shortens its memory in physical time. The reference history ring
therefore still suffices at the declared minimum speed. Each interval
keeps its own convective advance. The cut, swing, flux and noise use the
current height, while the bore, window, forcing area and reaction stay fixed.
The v2 and v3 aperture headers give cold widths before controls. Only v3
also records the accepted cut flow at every frame.

This is a fixed-reference-Re similarity approximation for slow lip motion.
It neglects moving-wall work, the adjustment of the base profile in flight
and changes in the stability operator with Reynolds number. G3
`g3_height_moves_the_free_sheet_and_preserves_earlier_flow` checks a common
prefix, held control, changed pressure, block invariance and acoustic work.
It supplies no measured register or timbre claim.

### Accepted flue pressures and work (.20.10)

`music_render wind INPUT OUT --aperture-flows FILE --mouth-work` records
the network flue's accepted samples as aperture flows v3. The named little
endian f64 fields follow the v2 aperture and labium values on each mechanical
step. The solver flow is positive into the bore, opposite to the outward
mouth observation. The total drive is `jet_pa + noise_pa`. Subtract
`volume_pa` from `jet_pa` to isolate the added momentum pressure.
Multiply each series pressure by inlet flow and step duration for work.
The mouth takes signed storage change, radiation, contraction and numerical
loss. The bore receives the rest and reports its own storage change, losses
and exchanges at coupled and driven ports. Energy fields are joules per
step. A negative instantaneous inlet work can return stored energy.

G3 `g3_mouth_work_observes_the_accepted_network_without_changing_pressure`
checks observer neutrality, signs and time-domain balance. The observation
does not assign work to frequencies or model the player's metabolic work.

### Free flute jet span and preparation domain (.20.8, .20.9)

For a forced lip jet over an embouchure, a `jet_length_domain NEAR_M FAR_M`
row before `control_source` or `controls` fixes the cold response interval.
The cut-up and all sampled distances must fit. This keeps the spreading
boundary common to a held note and a later excursion. The legacy inferred
span still depends on the full schedule when the row is omitted.

The `jet-width` track (`jet_width` path, `length-m`) changes the span H of
the free sheet at fixed height. Both volume and momentum use the same H,
so an increased area scales flow without multiplying the exit speed.
Width enters the existing cut derivative and feedback solve on the control
tick. The acoustic window, contraction, forcing area and load remain fixed.
There is no windway, moving side-wall work, transverse edge correction or
transport delay for changes in H. G3 comparisons in `jet_length_track`
cover a common prefix, a held control and a changed pressure waveform.
These controls carry no claim of measured octave thresholds or realism.

### Forced jet operating pressure (IRP.20.1, supersedes the peak convention in part 05)

Network and DG inputs accept `jet_response forced-bickley SPACING WINDOW
[exit kutta|measured] [reference-pa P]`. P in Pa fixes the response Reynolds
number and exit profile. Supply an independent operating point for a sampled
attack. Without P the initial positive pressure or first positive target
sets the reference. A single rise and hold keeps its old reference. Earlier
multi-target cards can sound different. To reproduce the old calibration,
declare its former maximum explicitly. Peak admission still applies, including
the measured-exit and windway bounds. The sampled pressure drives the original
variable-speed clock. There is no claim of instantaneous Reynolds adaptation.
G3 `g3_forced_jet_pressure_prefix` tests compare attacks before a later
crescendo and check that the two responses then separate.

### Governance moved to `fs-govern` and misplaced mechanisms moved to `fs-mbd` (`frankensim-rc-1109-root-3gc12.10.3`)

- **Governance relocated out of `fs-couple`:** `selector` (1,130 lines) and `bakeoff`
  (697 lines) — pure `fs-blake3`-only claim/menu/bake-off receipt governance containing zero
  physics — now live in Layer `UTIL` `crates/fs-govern/src/{selector,bakeoff}.rs` and are
  re-exported at `fs_couple::{selector,bakeoff}` under `frozen-audio-unreached` for backwards
  compatibility. The old files in `crates/fs-couple/src/{selector,bakeoff}.rs` are retained as
  3-line uncompiled archival stubs pending owner written deletion approval under `AGENTS.md`
  RULE 1 (net `-1,821` lines and `-2` `*Error` types in `fs-couple/src`).
- **Mechanism elements relocated out of `fs-time` to `fs-mbd` as Components:**
  `fs_mbd::component::mechanisms::{CompliantGearMesh, BacklashMesh, DryClutch}` implement
  zero-allocation `fs_ports::Component` v1 rotational gear compliance, finite-gap asymmetric
  backlash (with compression-only flank dashpots and exact discrete-gradient energy closure),
  and finite-capacity dry shaft friction clutches (`crates/fs-system/tests/mechanism_components.rs`).
- **Pack-split architecture decision record (`.10.3` Do 1–2):**
  1. The universal composition kernel is already split out into Layer `L3` `crates/fs-system/`
     (established at `4763fba7cb`), with domain-specific commercial kitchen Components already
     split out into standalone `crates/fs-kitchen/` (`.10.6`).
  2. Per Owner Ruling 2026-11-11 (`.6.1`/`.9.1`) and 2026-11-13 (`.10.5`), the retained
     legacy pairing corpus in `fs-couple` is segregated intact to `legacy/fs-couple` rather than
     shattered into legacy pairing packs, while live acoustic/instrument Components land under
     `.12.5` in their L3 physics owners (`fs-nlmodal`, `fs-plate`, `fs-duct`, `fs-bem`, `fs-gas`).

### Field-fluid and exotic coupling dispositions (`frankensim-rc-1109-root-3gc12.9.6`)

Every module in the `.9.6` field-fluid and exotic coupling scope has a recorded disposition
(cross-referenced in `docs/MIGRATION_MOVED_SYMBOLS.tsv` and
`data/validation/migration_ledger.jsonl`):

| Module | Lines | Triage class | Disposition | Replacement / Rationale |
| --- | ---: | --- | --- | --- |
| `piezoelectric` | 10,757 | `I` | **Migrated** (`retained_as_oracle`) | `fs_material::piezoelectric::component::PiezoTransducer` (`Class::ExactLinear`, `PortTangent`, 0 warm allocs, IEEE Std 176 `f_s`/`f_p`/`k_33^2`, order `1.998982`, shunt harvesting) in `crates/fs-system/tests/electrical_family_migration.rs`. |
| `speaker` | 4,172 | `U` | **Migrated** (`retained_as_oracle`) | Pure 3-domain `fs-system` graph (`Gyrator` + `Mass` + `Spring` + `Damper` + `Force` + `HeatCapacity` + `common_flow_ratios`), verified against sealed-box `f_c` and vented Helmholtz bass-reflex twin-peak/notch Thiele-Small `|Z(jw)|` oracles in `crates/fs-system/tests/electrical_family_migration.rs`. |
| `cavitation` | 15,527 | `U` | **Frozen** (`.8.4` `frozen-cavitation`) | Zero live assemblies, benchmarks, or production consumers; frozen under non-default feature until an assembly needs it. |
| `rocket_blowdown` | 15,369 | `U` | **Frozen** (`.8.4` `frozen-rocket-fluids`) | Zero live assemblies or production consumers; frozen under non-default feature. |
| `shock_loading` | 3,971 | `U` | **Frozen** (`.8.4` `experimental-shock-loading`) | Zero live assemblies or production consumers; frozen under non-default feature. |
| `superfluid` | 2,724 | `U` | **Frozen** (`.8.4` `superfluid`) | Zero live assemblies or production consumers; frozen under non-default feature. |
| `phs_orbit` | 29,944 | `U` | **Frozen** (`.8.4` `frozen-orbit`) | Zero live assemblies or production consumers; periodic-orbit analysis belongs to `fs-orbit` once adopted by a live assembly. |
| `nsf_dg` | 17,964 | `I` | **Retained pending `.12.5`** | General field-fluid coupling is served by `fs_lbm::conjugate::component::VoxelChtDomain` and `fs_lbm::core2::component::ChannelFsi2d`; `nsf_dg` remains solely for in-crate wind-instrument acoustic coupling until `.12.5` ports acoustic engines onto kernel Components. |
| `dg_port` | 17,316 | `I` | **Retained pending `.12.5`** | Port adapter for `nsf_dg` wind-instrument coupling; retained without extension until `.12.5`. |
| `mm_line` | 6,706 | `I` | **Retained pending `.12.5`** | Multi-mode duct line coupled to `nsf_dg`/`acoustic_realize`; retained without extension until `.12.5`. |

No frozen or pending-`.12.5` module may be extended with new coupling or `*_with_*` entry points.
No files are deleted per Owner Ruling 2026-11-11.

### Frozen unreached coupling modules (`frankensim-rc-1109-root-3gc12.8.4`)

All 64 `U`-class modules from `docs/coupling-triage/triage.tsv` (229,670 lines with zero external
production consumers outside their own tests/examples) are gated behind non-default opt-in features
and **frozen**:

- **Freeze rule:** No new public or `*_with_*` entry points may be added to any frozen module.
  Changes are limited to compile repairs and migration onto `fs-ports::Component` v1 owners. A
  module leaves this freeze only when an assembly or live entry point uses its migrated `Component`
  replacement. No files are deleted by this freeze.
- **Feature map** (all newly gated groups also enabled together by `--features frozen-unreached`
  for the nightly feature matrix):
  - `frozen-orbit`: `phs_orbit`, `phs_power_resonance`.
  - `frozen-moisture-porous`: `moisture`, `porous_heating`, `porous_momentum`.
  - `frozen-rocket-fluids`: `rocket_blowdown`, `molecular_exchange`, `liquid_gas`,
    `material_immersed`, `liquid_momentum`, `free_surface_wall`, `nsf_thermal`,
    `bulk_viscous_heating`, `liquid_transfer`, `prescribed_gas`, `molecular_heating`, `solid_gas`,
    `molecular_shear`.
  - `frozen-cavitation` (also implied by `cavitation`): `cavitation`.
  - `frozen-thermo-solids`: `tribothermal`, `laminate_thermal`, `plate_impact`,
    `rigid_damping_heat`, `assembly_harmonic`, `strip_enthalpy`, `elastic_reflection`,
    `shell_plastic_enthalpy`, `frame_enthalpy`, `membrane_thermal`, `cut_thermoelastic`,
    `electrostatic`, `incandescent`, `plate_sustained`, `solid_rational`,
    `compact_wall_radiation`, `planar_induction`, `body_assembly`, `thermovisco_dynamics`,
    `spatial_induction_vibration`, `bem_pole_response`, `sheet_plate`.
  - `frozen-scenario-adapters`: `scenario_pressure`, `scenario_magnetic`,
    `scenario_open_boundary`, `scenario_velocity`, `scenario_sensor`, `scenario_wall_velocity`,
    `scenario_electric`.
  - `frozen-audio-unreached`: `speaker`, `pickup`, `selector`, `description`, `cinematic_stem`,
    `bakeoff`, `traveling_wave_line`.
  - Already gated behind dedicated non-default features (retained unchanged and frozen):
    `nuclear-thermal` (`fission`, `radioactive`), `rod-dynamics` (`rod_motion`),
    `laminar-enthalpy` (`laminar_enthalpy`, `stokes_motion`), `experimental-stokes-motion`
    (`stokes_motion`), `layered-wave-heating` (`layered_wave_heating`), `ionized-wave-heating`
    (`ionized_wave_heating`), `experimental-shock-loading` (`shock_loading`), and `superfluid`
    (`superfluid`).
- **Measured default build & check reduction (`--jobs 4`, warm deps):**
  - Default `fs-couple` lib warnings dropped from `15,991` to `11,829` (`-26.0%`); single-crate
    `lcheck --lib` dropped `65.86 s` (`--features frozen-unreached`) to `64.70 s` (default);
    `legacy_regression` (90+ legacy test modules) and 15 unreached test submodules no longer compile
    on default `cargo lcheck -p fs-couple --tests` (`55.77 s` combined across `fs-material` +
    `fs-flux` + `fs-couple` default `--tests` vs `268.45 s` for `fs-couple --features frozen-unreached --tests`).

### Sparse pressure on shared curved radiation facets

`cavity_modal::interior::exterior::SparseRadiatingInterior` binds original FE
pressure to exact matching outward BEM facets, including curved patches.
The native exterior uses the signed area mean of the FE trace on each facet.
Both sides use the same geometric support areas to convert the complete
exterior load to work-conjugate pressure and volume flow. The sparse Robin
factor and the existing modal closure are retained per frequency. The
response recovers every original pressure coordinate and audits driven flow,
exterior pressure, radiation work, and separate isothermal wall work.

`PreparedExteriorRadiation` shares the immutable native matrix and aperture
bank across sparse pressure models on the same exterior surface. Reuse
checks the exterior gas density and sound speed and the ordered aperture
shapes, reference points and normals. Pressure coordinates, wall models
and wave references are prepared for each interior.

`prepare_exterior_sweep` accepts a positive, increasing frequency list in Hz
and shares the Galerkin preparation for the entire list. Each returned handle
selects one frequency through `source_row()`. The handles and pressure
closures share the original `source()` artifact, including its band
declaration. Every requested row must pass exterior passivity admission.

`bind_galerkin_exterior` reuses rows of an existing Galerkin artifact on the
same geometry, ordered traces, gas and angular refinement. It accepts an
increasing list of exact frequencies and rechecks reciprocity and passivity
on each selected matrix. It retains the original band and its diagnostics for
the ordinary sparse pressure and work solve.

`prepare_exterior_with_multipoles` accepts a qualified compact aperture
provider for a single harmonic frequency. It shares the same retained
artifact, signed geometric-area conversion, sparse Robin closure, and
power audit. An unqualified frequency or mismatched exterior uses the
supplied Galerkin budget and the same exterior passivity admission.
Compact qualification measures the full impedance matrix. Relative
radiated-power accuracy for weakly radiating modes requires its own check.

`SparseRadiatingInterior::new_projected` binds independently triangulated
openings through a declared outward orthographic chart for each mode. It
integrates signed P1 traces over their overlap with the original exterior
panels. The transfer uses physical FE area for flux and physical BEM area
for the resulting panel mean. The existing geometric-area normalization
and the transpose of that velocity map give conjugate pressure work.
Each chart requires two facing sheets with complete interior coverage.
The caller supplies the maximum surface gap and triangle-pair work.
Sparse pressure bindings admit up to 256 interior ports, subject to the
declared projection and sparse factor budgets.

`SparseRadiatingInterior::new_projected_transverse` appends two affine
modes per selected mean opening and preserves the original feed and mean
coordinates. A positive per-facet constant trace defines the projected
flux measure. Centered, orthogonal chart directions have unit RMS in
that measure and integrate to zero net flow. The expanded bank goes
through the same signed transfer, native load, full sparse pressure solve,
and work audit. Projection and pressure budgets cover all modes.

`cavity_modal::interior::exterior::causal::BoundCausalRadiation::new_projected`
uses those same charts for the training and interleaved validation matrices.
It retains the original FE velocity profiles and native BEM force coordinates
through the exact time step, including signed modes with zero net flow.
The declared clock, native causality and fit checks, and original passivity
reports govern preparation for each independently meshed surface.

### Contact-loss heat on the kernel impact graph (`rc-1109 .6.4`)

`ImpactGraph` admits the obstacle's existing Hunt–Crossley loss and routes
`ContactInterface::heat` to a named `contact_heat` sink at the caller's
`heat_sink_k`. The contact owner retains its original discrete potential,
non-attractive reaction, heat and entropy receipts; the graph adds only the
declared thermal route. Frame dissipation includes this sink and each body's
sink. Zero contact loss retains the original ports, connections and arithmetic.
This supersedes the older impact-graph entry's refusal of internal loss.

`tests/impact_graph.rs` compares lossy strikes with `LinearImpactSystem`,
checks the contact heat against an independent power-law potential secant on
loading and unloading, and checks stored energy plus exported heat, entropy
and warm-step allocations. One contact point between two graph parts remains
the admitted topology. There is no inferred body heat partition or
temperature-dependent force law; the sink temperature sets entropy only.

### Resolved finite-reservoir inventory

The resolved reservoir retains streamed mass and sensible energy with the
existing double-double arithmetic. Its pressure and temperature still come
from the original material law in binary64. The owner audits the rounded
material endpoint against the conserved inventory using the declared mass
and energy tolerances. Small transfers accumulate until the material state
can respond, and the frame reports the conserved increments even when two
rounded endpoints agree. The flow exchange and any subsequent heat or
midpoint volume work remain private until the fluid, duct, and reservoir
accept together.

### Rigid closure work and loss

When the opening coordinate lands at its rigid stop, the contact solve
returns the landing mean velocity and the force implied by the residual
impulse. The dynamic aperture uses this velocity for swept flow and actuator
work. The exact block uses the constrained held force for Maxwell memory and
viscous loss. The step dissipates the work absorbed by the stop during closure
and the kinetic energy removed when the endpoint is brought to rest.

### Physical force program attachment

The scalar, paired, two-sided and loaded DG performance owners implement
`PlateForceHost`. Each admits a blade's original plate, mechanical clock
and remaining control budget. The common attachment compiles the force
program and publishes its complete schedule in one operation. Existing
builder methods call the same attachment.

### Paired valve port account

The paired aperture publishes two fluid pressure/flux ports and independent
force/velocity ports for its two blades. The accepted-window account uses
the source flow after removing the separate coupled body flow, and the same
mean velocities used for native blade work. Refused trials leave the last
window intact. The native work acceptance tolerance also bounds the port
audit, with a roundoff allowance for the separately integrated transfers.

### Shared valve wall transaction

The uniform tube, aperture network, paired network, and two-sided valve
hosts use the same `ValveWall` preview and accept interface. Each wall
retains its typed provisional state and its original force projection.
The connected acoustic host keeps its checks and commits the wall only
after the acoustic candidate is accepted. The existing fixed-width
two-sided controls adapt to the wall's ordered force slice.

### Uniform valve gap condensation

The uniform modal opening and independent paired blades share one gap solve
in `bernoulli_aperture::uniform`. The shared solve owns the free trial,
bracket expansion, endpoint and midpoint acceptance order, and evaluation
count. Each mechanical reduction retains its pressure projection,
floating-point summation order, and documented refusal messages. The
profiled paired interface continues to solve the spatial blade equations.

### Reed–bore port graph

`PortGraphBuilder` namespaces owner-local port IDs in declaration order and
admits a closed topology through `JunctionSchema`. Endpoints may appear in
one junction each. The original coordinates, orientation, roles, and clock
must agree under the existing junction admission rules.

`ReedBoreVoice::enable_port_graph` binds the two scalar pressure/volume-flow
ends to a common-effort junction. Its schedule reads the characteristic
response, solves the original same-sample reed junction, advances the bore
once and commits the existing observers in order. Both entry points share
those stages and the original priming state. Block cancellation uses the
render context's existing gate. The accepted bore transfer and loss are
audited by the FIR owner.

The `reed-graph` fixture exercises graph scheduling with the same inputs as
`reed`. The music lane compares both native WAVs byte for byte against each
other and uses the existing reed golden. The executable schedule covers this
two-node scalar junction. Other graph topologies can use schema admission.

### Exact physical resistance witness for continuous DG joint coupling (`dg_port::continuous::network`, `render::schedule::force::coupled::exact::dg`)

- `DgContinuousNetwork` carries projected physical dissipation source rows
  `resistance_source_rows` (`W * P` on multi-branch star junctions, preserving
  `P (-sym(L)) P = (W P)^T (W P)`), sourced from
  `fs_duct::DgContinuous::resistance_source_rows`.
- `PreparedJointDg::new` constructs the duct `PortHamiltonian` with an exact
  `fs_phs::ResistanceWitness::try_from_source_rows` after checking that the
  source Gram matrix agrees with `-sym(A)` within floating-point roundoff,
  preserving exact rank-deficient diffusion nullspaces without eigensolving
  `-sym(A)` (fixes the four `cavity_modal::shared::dg::exact` reds tracked in
  `frankensim-twmo6`).

### Dynamic aperture accepted-step port audit

`DynamicAperture` publishes its accepted storage change, slit and structural
dissipation, and separately integrated pressure and mechanical work through
`PortedModule`. The first-law limit is `1e-10` times the sum of the magnitudes
of final storage, storage change, dissipation, differential pressure work,
and mechanical work. A binary64 allowance of `16 ε` times the sum of the
absolute pressure-port transfers covers their separate rounding. The
manufactured distributed-contact fixture checks the ledger with both
midpoint and exact-ZOH mechanics. The audit does not change stepping and
does not certify downstream bore or plate storage.

### Instrument preset cards and provenance classification (`glottis`, `turbulence_noise`, `tract`, `examples/grand_piano`)

- Hardcoded numeric physical preset tables and scalar constants for the Steinway Model D piano scale/hammer/damping/board-damping (`examples/grand_piano/steinway_scale.rs`, `steinway_d.rs`) and voice vocal-fold, turbulence-curve, and 10-tube vowel models (`src/glottis.rs`, `src/turbulence_noise.rs`, `src/tract.rs`) are loaded via `OnceLock` / `LazyLock` from `frankensim.instrument-preset.v1` TSV cards under `data/instruments/descriptions/` (`piano/steinway-d-rt0425.preset.tsv`, `voice/ishizaka-flanagan-1972.preset.tsv`, `voice/stevens-shadle-1985.preset.tsv`, `voice/assaneo-2011-vowels.preset.tsv`).
- Every row carries one of the six canonical provenance classes (`measured-with-source`, `derived-from-physics`, `empirical-whole-instrument-law`, `borrowed-from-specimen`, `hand-set`, `fitted-to-recording`), indexed in `data/instruments/provenance-table.json` with explicit specimen-mismatch disclosures and replacement beads, and registered in `data/instruments/ledger.tsv`.
- Verified in `crates/fs-couple/tests/preset_cards.rs` (bit-for-bit IEEE-754 reproduction via `to_bits()`, schema and canonical provenance audit over all five cards, specimen-mismatch & replacement-bead linkage checks, ledger registration checks, and automated engine-source audits).

### Unified exterior-observer Component adapter (`exterior_observer`)

- `exterior_observer::ExteriorRadiationComponent` lowers any KYP-certified passive
  `fs_bem::exterior_observer::ExteriorLoadRealization` onto a drop-in `Component`
  (`Class::Smooth`, `EndOfStep::Midpoint`, scalar or field-width `FlowIn` mechanical
  power ports plus mandatory `heat` outlet carrying exact nonnegative outgoing
  radiated acoustic power `-P_rad`), `PortTangent` (analytic midpoint LU `jvp` and
  transposed `vjp` including exact KYP power-port gradients), and `StageResidual`
  (`unknowns`, `initial_guess`, `residual`, `jvp_z`, `vjp_z`, and `accept`).
- Stored near-field reactive energy `H(x) = 1/2 x^T P x >= 0` and outgoing radiated
  power `P_rad = 1/2 [x_mid; u]^T K(P) [x_mid; u] >= 0` close First- and Second-Law
  energy accounting to machine roundoff on every midpoint step with Higham quadratic
  rounding floor bounds.
- Verified in `crates/fs-couple/tests/exterior_observer.rs` (full `fs-ports`
  conformance kit `check_component`, `check_port_tangent`, `check_stage_residual`,
  state codec, and `identity_words` on both scalar and field-width ports; lossless
  vibrating baffled membrane coupled to cached full-order and reduced-order
  `ExteriorRadiationComponent` loads inside `fs_system::System`).

### Multi-rung solid fidelity Component bridge (`solid_fidelity`) and sparse PHS Higham rounding bound (`sparse_phs`)

- `solid_fidelity::solid_rung_component` lowers any `fs_solid::craig_bampton::ReducedSolidBlock`
  (`Rigid`, `Reduced`, or `FullFe`) directly onto `SparsePortHamiltonianComponent` (`Component` +
  `PortTangent` + `StageResidual`), preserving identical power ports and `heat` outlet across rungs so
  live capped runs and full-FE references execute on the exact same `fs_system::System` topology.
- `sparse_phs::SparsePortHamiltonianComponent::build_receipt` includes the `O(nnz)` Higham quadratic-form
  cancellation magnitude `0.5 * |x|^T |Q| |x|` for both endpoint states in its arithmetic rounding floor,
  preventing false `EndpointEnergy` rejections on stiff finite-element stiffness operators while preserving
  exact First- and Second-Law accounting.
- Verified in `crates/fs-couple/tests/solid_fidelity.rs` (cantilever full conformance + live `Reduced -> FullFe`
  energy-conserving handover inside `fs_system::System`; watch hairspring coupled to balance inertia at two
  rungs with measured mobility and time-domain discrepancy; Sitka spruce guitar top at a live DOF-capped rung
  vs `FullFe` with disclosed discrepancy) and `crates/fs-couple/tests/sparse_phs.rs`.

### Constitutive-graph and sparse port-Hamiltonian Component adapters (`constitutive_graph`, `sparse_phs`)

- `constitutive_graph::MaterialGraphResidual::jacobian_transpose_apply` computes exact
  reverse-mode transposed residual Jacobian actions via `ConstitutiveGraph::adjoint`.
- `constitutive_graph::ConstitutiveGraphComponent` adapts a `ConstitutiveGraph` and optional
  closed algebraic feedback equations onto `Component` (`Class::Smooth`, typed `SignalIn` /
  `SignalOut` ports with checked `fs_qty::Dims`, state codec and full parameter `identity_words`),
  `PortTangent` (exact forward and reverse-mode Implicit Function Theorem via matrix-free FGMRES
  on `linearize` and `adjoint`), and `StageResidual` (`unknowns`, `initial_guess`, `residual`,
  `jvp_z`, exact reverse-mode `vjp_z`, and `accept`). Tested in `crates/fs-couple/tests/constitutive_graph.rs`.
- `sparse_phs::SparsePortHamiltonianComponent` adapts `fs_phs::sparse::SparsePortHamiltonian`
  onto `Component` (`Class::Smooth`, `EndOfStep::Midpoint`, `m` scalar power ports plus mandatory
  `heat` outlet, state codec and CSR `identity_words`), `PortTangent` (matrix-free primal and
  transposed sparse FGMRES solves for `M(dt)` and `M(dt)^T`), and `StageResidual` (exact
  midpoint `residual`, `jvp_z`, `vjp_z`, and `accept`), with zero dense `n x n` allocation.
  Tested in `crates/fs-couple/tests/sparse_phs.rs` against dense `fs_phs::step`, the full
  conformance kit (`check_component`, `check_port_tangent`, `check_stage_residual`), and a
  256-state sparse chain coupled to `HeatCapacity` inside `fs_system::System`.

### Moisture slab as a shared scalar-diffusion instance (`moisture::shared_diffusion`)

`MoistureSlab::to_diffusion_operator`, `MoistureSlab::advance_shared_diffusion`,
and `MoistureSlab::advance_shared_sdirk2` lower the dry-basis moisture slab
(`StorageLaw::Linear` with `capacity_per_m3 = rho_dry`, `FluxLaw` with
`K(M) = rho_dry * D(M)` under harmonic or Kirchhoff averaging, and
Dirichlet/Robin/sealed boundary conditions) onto the canonical
`fs_thermal::diffusion::ScalarDiffusionOperator` (`DiffusionCarrier::Moisture`)
and execute on `fs_thermal::diffusion::finite_cell`. Boundary, source and unit
semantics are owned by `crates/fs-thermal/CONTRACT.md` ("Canonical scalar
diffusion operator and finite-cell discretisation"): canonical face fluxes are
outward (`kg/s`), opposite in sign to legacy `MoistureStepReport::boundary_water_kg`
(inward `kg`). Regression coverage in
`crates/fs-couple/tests/legacy/moisture/shared_diffusion.rs` checks agreement
with the legacy slab across Dirichlet, sealed, finite surface-exchange Robin,
implicit nonlinear harmonic `D(M)`, and degenerate Kirchhoff `D(0) = 0` wetting.
### The bows' omitted modes compose with geometric stretching and longitudinal waves (`MultipleTrial::stage`, `NonlinearInternalStorage::numerical_loss_j`)

`with_friction_residual_ports` binds the bows' omitted-mode compliance `G` on their fixed ports (the example's `bow-residual-flexibility exact-static-green`). It
refused any bound nonlinear storage, so the all-options violin cards were staged without the record (bead frankensim-zrvrx). No omitted endpoint velocity is
involved: the tail is a static compliance on the ports' tractions, storing `F G F / 2` at the tractions `F` and declaring `dF G dF / 2` a step as numerical loss,
which the linear ledger (`stage_multiple_once`) books. The nonlinear trial's joint balance lacked both terms: `MultipleTrial::stage` took its internal storage from
the shear layers, Mindlin contacts and series drives only, and `stage_with_nonlinear`'s starting energy left the tail out.

With the tail bound, the starting energy now adds `FrictionResidual::energy_j` at the accepted tractions, and each trial's internal storage adds the frame's
`friction_residual_energy_j` at its staged tractions and carries `friction_residual_loss_j` in the new field `NonlinearInternalStorage::numerical_loss_j`. `iterate`
adds that loss to the balance and to the energy scale, each only when it is nonzero, so a step without the tail keeps its bits. Beside fixed stops bound with the
same residual flexibility (a9c5f2e777), the stops' own tail and the stop/bow cross part `-R G_sb t` were already in the trial's contact energy
(`ObstacleSet::energy`, and the staged frames), so the joint form closes once the bow block is added. `admit_friction_residual` now refuses bound nonlinear material
histories instead of any nonlinear storage; histories bound after the tail keep their own refusal (`with_mapped_material_histories`). Moving maps, Mindlin contacts
and dry-interface source histories are refused as before. The old clause also refused a fiber ribbon with axial-transverse strain, which is bound before the tail
like the string's strain laws; the bank's `with_bow_residual_flexibility` now refuses that ribbon by name ("bow residual flexibility does not carry nonlinear
fiber strain"), since the tail has not been assessed against it.

Three approximations are stated in the docs of `with_friction_residual_ports` and `with_bow_residual_flexibility` and in the example's README. The tail's compliance
stays the static tension's while the tension moves. The nonlinear reaction acts on the retained modes only. The tail's own deflection adds nothing to the string's
stretch. The record order is unchanged: `bow-residual-flexibility` goes right after `residual-flexibility` and before the strain-law record, and the other order
does not parse. The README no longer lists fixed normal stops, the quasistatic `bow_compliance` ribbon or linear receiving fibers as refused: the stops are
admitted since a9c5f2e777, the fibers since 80e7fea8a3, and the bin's `quasistatic_hair_and_omitted_string_bending_compose_without_retuning` composes the ribbon
with the tail.

Evidence (2026-11-21: a `git archive` export of 925f971b6e with the six files, `--locked --offline --jobs 2`, tests at one thread with CI's
`RUST_MIN_STACK=33554432`). Three tests in the bin's tests/residual.rs play 1-sample blocks of `bowed()` with `longitudinal-waves`, and hold every step to the
nonlinear owner with `|energy_residual_j| <= energy_tolerance_j` and the bow storage to the bound tail's `t G t / 2`. On a point bow
(`the_bow_tail_beside_longitudinal_waves_closes_every_nonlinear_step_and_changes_the_sound`) the tail's loss exceeds the step's tolerance on 120 of 256 steps and
its storage moves past it on 134. Beside a fixed stop held at 0.5 N from the static preload (`..._a_held_stop_and_longitudinal_waves_closes_the_joint_form_every_step`)
the counts are 97 and 116, with the cross part past the tolerance on 137. On all--violin-B6's quasistatic `bow_compliance` ribbon over three cells
(`..._a_compliant_ribbon_and_longitudinal_waves_closes_every_nonlinear_step`, a 3 x 3 tail) they are 93 and 126, with a series hair dashpot dissipating on 187. No
frame field holds the hair springs' storage, so that test reads it only through the dissipation. Without the record, each card sounds different.
`cargo test -p fs-couple --bin material_strings -- tests::residual::`: 12 passed. Five changes fail these tests:
- the tail's storage and loss out of the nonlinear balance: all three refused for their energy balance at sample 69;
- only the loss out: the same, each residual half the first change's, as a step from zero traction has `dF = F`;
- the old refusal of any nonlinear storage: all three refused at bind;
- the cross part out of the starting energy: the held stop, at sample 70;
- the bank's fiber-strain refusal removed: `material_multi_bow`'s
  `fiber_ribbon::residual::receiving_residual_uses_source_string_tail_without_replacing_fiber_or_bridge_work`.

In the same run the base and the package fail the same tests of `modal_multi_friction` (1 of 38, bead frankensim-kva2b), `material_string_nonlinear` (7 of 49) and
`material_multi_bow` (11 of 116; both bead frankensim-5telw). The bin's `fibers`, `shear_layers`, `normal_sources`, `nonlinear` and `longitudinal` modules (91
tests) and `material_string_torsion`'s `polarization::` (26) pass on the package. Clippy, paired by place with the base: `iterate` grows from 192 to 195 lines, the
storage struct gains `struct_field_names` (all its fields end in `_j`), and the bin's tests gain one `range_plus_one`. Viola D4 at `--workers 7`, a card that
does not take this lane, on this package's binary (md5 aeeac387) against one built from 925f971b6e's source (39e992ed): the first 89472 frames, all that this
package's 600 s render wrote, are byte-equal; both computed their shell modes (BrightOsprey's P8K and P7C, 2026-11-21), at different times, so they give no
timing. Not tested: geometric stretching beside the tail, and linear receiving fibers under a card (only the library's `material_multi_bow` tests).

### The held air force's rounding bound is computed only past the tolerance (`upper_rows::held_force_defect`); `losses` continues the kept state sums

With two-way air, `advance` holds each step's two port forces, the one the mechanics were held at and the one the air's own step implies, to
`max(0, max_i(|a_i - b_i| - r_i)) <= 1e-9 force_scale`, `r_i` being each port's rounding bound on the difference (`air::PreparedAir::force_rounding`, eedf0d9e6c).
Each `r_i` is `2 gamma` times a sum of absolute values, so at least zero, and the rounded `|a_i - b_i| - r_i` is at most `|a_i - b_i|`: when the plain defect
`max(0, max_i |a_i - b_i|)` is within the tolerance, the bounded one is too. `advance` now computes the bounds only when the plain defect exceeds the tolerance, and then
holds the bounded defect, the same fold as before. On 302bf89e06's binary at all--violin-B6's size (52 ports, 1360 poles) `force_rounding` was under 433 of the
main thread's 5282 samples (8.2 %; MagentaBadger's zo7/samp-all-B6-p6.txt, 2026-11-21): a sum over each port's row of z and one over every pole's coupling row.

This changes which steps are refused in one case. `force_rounding`'s layout checks are the ones `air::PreparedAir::advance` has made on the same step before it, and
its drives are `advance`'s, so the only refusals of its own are the overflows of its sums of absolute values. A step whose forces agree within the tolerance without
the bound is now admitted without computing it, so a step whose bound would overflow is no longer refused for that; it is still held to the exchange's energy closure,
as every step is. Every other step is refused or admitted as before.

`losses`, which `exact::stage` calls after every step, summed each port's row whole over z (`air::PreparedAir::port_increments` without kept sums). It now takes the
increments as `propagate` does (`port_increments`): each row continued from its kept sum over the state's columns, whose bits are the whole sum's (`upper_rows::row_from`,
the section below). Its z is `advance`'s last, the start state under the held input, and `exact::stage` forms no product between `advance` and `losses`, so the sums
are the ones the step's product kept; on another state they are computed and kept first. No value changes.

Evidence. `a_held_force_defect_computes_its_bounds_only_past_the_tolerance_and_refuses_as_with_them` (tests/upper_row_forms.rs) holds `held_force_defect` to the fold
that always computes the bounds, in 600 cases of 1 to 9 forces from 1e-300 to 1e12 (the second equal, a few units in the last place off, or 1e-6 off; bounds zero or up
to twice each difference), each at the tolerances 0, the plain defect less one unit in its last place, the plain defect, half and twice it: the same refusal in every
case, the bounds computed exactly when the plain defect exceeds the tolerance, and then the bounded defect's bits. It also holds the change above: an error of the
bounds is returned past the tolerance and not met within it. `a_mode_resting_on_a_preload_steps_under_the_air_from_its_first_increments`, eedf0d9e6c's test in
exact/prepared/air_tests.rs (the lib test crate, which does not build under the memory guard), now runs in `coupled_damping_update` too: on some of its steps the
forces differ past the tolerance without their bounds, so those steps compute them, and all 480 steps are admitted with their energy closed. Four changes fail these
tests: the skip inverted and the bounds always computed fail the first (bounds computed for a plain defect within the tolerance), and the inverted skip also has a
step of the preload test refused as "prepared air exchange residual"; all bounds zero has a step of the preload test refused the same way; and `losses` taking the
increments of a z without the held force fails two tests of `coupled_damping_update`, `intrinsic_refresh_preserves_warm_maxwell_and_radiation_history` and the
preload test, each with a step refused as "prepared independent loss channels disagree with total". `upper_row_forms`, `coupled_damping_update`,
`coupled_coefficient_update`, `coupled_impulse`, `modal_material_composition` and `measured_string_bank` pass at one test thread (47 tests). Clippy on the lib and
test crates: the package's four files keep their warnings, place for place. Viola D4 at `--workers 7`, a card without air, on this package's binary against
302bf89e06's (md5 948ea2d8): the first 72064 frames, all that the earlier render wrote, are byte-equal; this package's render computed its shell modes, the
earlier one read them from a store (BrightOsprey's P7C and P6A, 2026-11-21). The two renders ran at different times, so they give no timing. The viola Db4
control renders md5 fa81fa11cac8cb645d68d729ddd7b502 on both binaries (P7C).

Not tested: a step whose bound overflows while its forces agree (no test target builds one).

### The air's port sums continue the sums the product keeps for its state (`upper_rows::state_sums`, `upper_rows::row_from`)

With two-way air (`air::PreparedAir`) a step summed each source mode's transition row `2 mode` over the whole `z`, `3 n + arms` terms a port, on the calling thread:
in each `propagate` (`predict_free`'s and `advance`'s), on the held input before the air force, and once more in `advance`, on the final `z`. `z = [D q, v, memory | u]`
puts the state's `2 n + arms` columns first and the held force after them, and the air force changes only `u`, so each of these `z` has the product's state columns
as its prefix. A port's row sum is the product's own left-to-right sum over that row, so it is the row's sum over the state's columns continued over the `n` columns
of the held force.

`propagate` now takes every product row's sum over its state's columns from `state_sums`: the kept ones when the operator holds that state's (the slot of the
`upper_rows::product_from` section below), else computed and kept, on the product's threads with the product's split, the work the product on that state would
do moments later. `row_from` continues a port's row from its row's kept sum over the held force's columns in column order, and the product continues from the same
sums. `advance` takes each port's increment from the propagated end state, `endpoint[2 mode] - x[2 mode]`: the product's entry on the final `z`, divided by the mode's
weight, less the start displacement, which is what `port_increments` computed on that `z`, each value checked when `propagate` formed it. So every increment has its
bits, and no refusal moves: the checks `advance` no longer makes could refuse only values `propagate` had already passed. Under a poisoned lock the port rows are
summed whole as before; `losses`, which `exact::stage` calls after every step, still summed them whole (the section above continues them). `force_rounding` is
unchanged: it computes its drives from the increments `advance` passes it, the ones the air steps with, and carries nothing from one call to the next, so no drive it
reads can belong to another step's increments.

On more than one product thread, a `propagate` on a state the operator does not hold now starts the product's threads twice, once to keep the state's sums and once
for the product's held-force columns; on one thread it starts none.

Evidence. `a_row_continued_from_a_states_kept_sums_has_the_bits_of_a_plain_product` (tests/upper_row_forms.rs) holds `row_from` on `state_sums` to one plain
left-to-right sum a row, bit for bit, in the sides, rows and states of the `product_from` test: under three forces on one state whose sums `state_sums` kept, with the
product that continues from them; then on states that differ in the last bit of one entry, whose sums the product kept and `state_sums` reads. The sums are kept on
1, 2, 3 and 7 threads in turn. Each of six changes fails it: the continuation from 0.0; the held force's columns skipped; the kept key's bits not compared; the rows
after the last whole block not kept; the other threads reading the first run's rows; the other threads never run. `coupled_damping_update` (its prepared
radiation history, within 2e-10 of a reference integration) and `coupled_impulse` step prepared systems with air through both paths. Two more changes fail
`coupled_damping_update`, whose prepared step with air in `intrinsic_refresh_preserves_warm_maxwell_and_radiation_history` is then refused as "prepared air exchange
residual": `advance` taking each port's increment from its end velocity, and a port's row continued from the next row's kept sum.
Viola D4 at `--workers 7`, a card without air, on this package's binary against 745573d861's (md5 465807fd): the first 72064 frames, all that this package's render
wrote, are byte-equal; the viola Db4 control renders md5 fa81fa11cac8cb645d68d729ddd7b502 on both (BrightOsprey's P6A, 2026-11-21). The two D4 renders ran one after
the other, so they give no timing.
A render with two-way air (a material-strings card has it with `body-radiation bem` or `skin`; `rayleigh` refuses a prepared bank): `bakeK--thermo--violin-B6`,
whose log lists its `two_way_load_port` rows, renders all 4800 frames byte-equal, md5 1d24eaf7b2cd783140918d51d48194df, on this package's binary (md5 948ea2d8)
and on 8f5dba030d's (md5 d0fa4ad5), so across every commit from 8f5dba030d to 302bf89e06. The run on this package's binary read its skin load from a store; the
one on 8f5dba030d's computed it (MagentaBadger's chains 87 and 95, 2026-11-20 and 2026-11-21).

Not tested: a system's port sums on more than one thread (no test target has a side of 1024).

### The stage's strains and loads and the prepared storage's chains share the step's threads (`relaxation::arms::arm_chains_on`)

At viola D4's size (side 5433, 3627 arms, `--workers 7`) the stage of the material arms (`stage_material_state`) and the prepared operator's storage
(`hamiltonian_direct`) ran their chains on one thread while the step's products ran on seven. `arm_chains_on` shares the arms out to `threads` threads, the calling
thread among them, by contiguous runs of whole blocks of eight, the last run also the arms after the last whole block, and returns the chains in arm order. Each chain
is computed by one thread exactly as `arm_chains` computes it, so it has its own fold's bits on every thread count. The threads are the step's (`step_threads` of the
declared workers and the side), at most one per 256 arms, so a side under 1024 or a stage of 256 arms or fewer runs on one thread as before.

`staged_arms` takes the strains from `arm_chains_on`, and the mismatches and the storage follow on the calling thread in arm order up to the first that refuses, as
before. The forces of the arms before it are then shared out by contiguous runs of force entries, each entry taking every arm's load in arm order: the loop's
subtractions in the loop's order, with no check while they run. A force that leaves the finite range never returns to it, so each run checks its entries once, at the
end. If one is not finite, the forces are put back and staged again on the calling thread in the loop's order with every force checked, which refuses where the loop
refused with the same forces staged. `hamiltonian_direct` takes its mismatches from `arm_chains_on` and adds their squares in arm order on the calling thread. Neither
polls the cancel gate, on any thread count; a thread that panics panics again on the calling thread.

Evidence. `tests/material_arms.rs` holds `arm_chains_on` on 1, 2, 3 and 7 threads to each arm's fold, bit for bit, for 0, 1, 7, 8, 9, 17 and 40 arms at strides
1 and 2: runs of whole blocks, runs that end in the arms after the last block, and a run of the last arm alone. It holds the stage on 1, 2, 3 and 7 threads to the
loop it replaced (the test's `plain_stage`) on 19 arms of 9 modes in every case of the `relaxation::arms` section below: the same storage, forces and refusals.
Each of seven changes fails it: the other threads' chains dropped; every run of forces reading the first run's entries; no second staging after a force that is
not finite; the refusal dropped; the forces never checked; the other runs of forces never run; the other runs' flags ignored.
Viola D4 at `--workers 7` on this package's binary against 8b5c194869's (md5 f395d944): the first 107776 frames, all that the base's render wrote, are byte-equal;
the viola Db4 control renders md5 fa81fa11cac8cb645d68d729ddd7b502 on both (BrightOsprey's P5A and P6A, 2026-11-21). The two D4 renders ran one after the other,
so they give no timing.

Not tested: a system's stage or storage on more than one thread (no test target has a side of 1024).

### The arms' storage of a staged state is summed once (`CoupledModalSystem::material_energy_j`)

The total energy of an accepted state (`total_energy_direct`, once per accepted state through the operator's memo) summed every arm's strain over the modes again
(`stored_energy`), though the stage that produced the state had just summed the same chains. `stage_material_state` now keeps the storage it returns with the state
words it read: each mode's displacement, then each arm's memory, written only once `staged_arms` has returned Ok. `material_energy_j` serves it to a state whose words
have those bits, and otherwise sums as before. The two sums are the same arithmetic since `relaxation::arms`: each strain `sqrt(k) b_0 q_0 + ..` from +0.0 in mode
order, its mismatch `strain - z`, then `m^2 / 2` from +0.0 in arm order, with the same `det::sqrt`; a stage that returned Ok had every chain finite at its end, so
every partial sum `stored_energy` checks was finite too. A served storage therefore has the bits of the computed one, and the same refusals. `publish_staged`
publishes the stage's words: the candidates are restored from the endpoint (`restore_states` keeps the states it checks) and the candidate memory was copied from it.

The kept storage is a function of the kept words and of each arm's stiffness and projection only. The relaxation times' exchange (`coefficients/rates.rs`) swaps the
arms but changes only their relaxation times, so it leaves the kept storage right. The arm update (`relaxation.rs`) is the one writer of stiffness and projection; it
lengthens the memory, so no kept words can match afterwards, and it drops the kept storage as well. The equilibrium initializations publish a state without the stage,
with new displacements, and so are summed. Not covered: no public path reaches a state whose displacements equal the kept ones while its memory differs, so no test
can tell the key's memory words or the arm update's drop from their absence.

Evidence. `the_storage_a_stage_kept_is_served_only_to_a_state_with_its_bits` (tests/coupled_coefficient_update.rs) holds the storage to a plain fold, bit for bit,
after each of four steps, and after a step refused at the total energy once its arms were staged, which keeps the storage of a state that is never published.
Viola D4 at `--workers 7` on this package's binary against cd9470f858's (md5 a7b940e5): the first 108288 frames, the base's whole wav, are byte-equal; the viola Db4 control renders md5 fa81fa11cac8cb645d68d729ddd7b502 on both (BrightOsprey's P4A, 2026-11-21). The two D4 renders ran at different loads, so they give no timing.

### The Maxwell arms' chains advance eight arms together (`relaxation::arms`)

The stage of the material arms (`stage_material_state`) and the prepared operator's storage of a state (`hamiltonian_direct`) each summed one arm's chain over the
modes, then the next arm's. `arm_chains` advances each whole block of eight arms' chains together, its rows and scales held in arrays of eight, each chain from its own
start in mode order; the arms after the last whole eight are each a fold of their own. So each chain has the bits of its own fold, and one arm's additions do not wait
on another's. The prepared storage's mismatch is the chain `-z + c_0 q_0 + ..` (scale 1.0, and `1.0 * c` is `c`); a strain is the chain `sqrt(k) b_0 q_0 + ..` from
+0.0 over the projection's displacement entries. The arms' storage (`stored_energy`) keeps its loop: it reads the same projections, and at viola D4's size eight chains
at a time were no faster there.

The stage summed every entry of a projection, velocities included, and checked every partial sum. It now adds the displacement entries only and checks no term. The
admission keeps only projections whose velocity entries are +0 or -0, and the stage's modal energy has refused any velocity that is not finite before the arms are
staged, so each velocity term was +0 or -0, and a chain from +0.0 is never -0: adding it changed no bit. A chain that leaves the finite range never returns to it, so
the mismatch is then not finite either, and its check refuses the same arm, with the forces of the arms before it staged and none of its own. The storage, each
mismatch and each force are checked as before.

Evidence. `tests/material_arms.rs` holds `arm_chains` to each arm's fold, bit for bit, for 0 to 17 arms of rows shorter and longer than the modes reach, at strides 1
and 2; and the stage to HEAD's loop on 19 arms of 9 modes: the same storage and forces for velocities of every finite size and for displacements all +0 and -0, and
the same refusal and forces for an arm in the first, second or last block whose strain overflows, turns NaN or is kept as +inf, or whose fourth force overflows. Viola
D4 (side 5433, 3627 arms) at `--workers 7` steps at 11.819 ms a frame against 13.263 ms on ff90289e26 (1500 s each, one after the other), its first 113408 frames
byte-equal; the viola Db4 control card renders the same wav (md5).

### A loss sweep's three forms share the step's threads (`upper_rows::upper_row_forms_from`)

The sweep by rows computed its forms (component, connection, material) one after another on one thread. `upper_row_forms_from` takes them together and shares their
rows out to the step's threads (`step_threads`: one below a side of 1024, otherwise the declared workers up to 256), the calling thread among them, in one
`std::thread::scope` a sweep. Each thread takes a run of whole blocks of eight rows, cut where the upper triangle's entries before it reach an equal share, and runs every
form over its rows: the state's columns into the kept sums when the state's key is not held, then the force's columns. A row adds the same terms in the same order
whichever thread runs it, and the calling thread adds the rows in row order, so each form keeps its bits for every thread count. One thread opens no scope.

A Gramian without its copy by blocks now refuses before any form is computed; the copies are made with the Gramians, so only an operator built wrong meets that. The
forms' refusals are read in the serial order as before. Under a poisoned lock the sums are kept for that sweep only, which adds what a whole row's pass adds.

Evidence. `tests/upper_row_forms.rs` holds the three forms on 1, 2, 3 and 7 threads to the plain loop of the form's order, bit for bit, at sides 1, 7, 9, 61 and 100 and
states of none, half and all of the entries, for a sweep that computes the state's sums and one that continues them under another force. Viola D4 (side 5433) at
`--workers 7` steps at 12.031 ms a frame against 17.175 ms on 8fa3491d19 (1500 s each, one after the other), its first 87552 frames byte-equal; the viola Db4 control
card renders the same wav (md5), and the violin A4 control card, rendered beside 8fa3491d19's, the same first 178944 frames.

Not tested: a thread that panics (the scope joins the others and then panics).

### A skin load's sweep kept frequency by frequency (`SkinLoadStore::frequencies`)

`SkinLoadStore` gains a provided method, `frequencies`, which is None by default. A store that returns a `fs_bem::modal_loading::SweepFrequencyStore` there
receives each frequency's boundary solve of a skin load's sweep under `sweep_frequency_key`, the loading identity and the frequency's index, as soon as that
frequency is solved. The next sweep on the same store reads a kept frequency in place of solving it. A bake stopped part way, at a run's time limit for example,
therefore resumes from the frequencies it solved. The reciprocity and passivity admissions, the diagnostics, the fit and every gate run on the kept bits as on a
fresh solve's. The `.skin-load` entry a resumed bake keeps is therefore the one-run bake's, byte for byte: each of its fields is a function of the owner, which is
prepared again; a fold of the kept checks in frequency order; or a function of the kept impedance rows. A frequency whose row refuses stays kept, since `assess`
is a function of the kept bits, so a resumed bake refuses at once. A frequency entry that does not decode completely refuses, and nothing is solved behind it.
`ShellBemReport::frequencies_loaded` counts the frequencies read. The whole-grid entry is still found first, so a kept load reads no frequency. The example's
`SetupDir` keeps them as `.skin-frequency` files in the `--skin-load-store` directory, through the same synced temporary and hard link as every entry. It prints
`skin_frequencies_loaded`, and `skin_load_store_keeps` names `skin-frequency` beside `skin-load`.

### An assembled body's modal solve kept between renders (`MaterialShellAssembly::reduce_with_modal_damping`'s `store`)

`reduce_with_modal_damping` and `ReciprocalStringBank::from_material_shell_assembly_prepared` take an optional store, the `SkinLoadStore` that skin loads use;
`reduce` and `from_material_shell_assembly` pass none. With a store, the tied pencil's solve is keyed by blake3 over its own inputs: both matrices (their dimensions,
each row's columns and the bits of its values), the window, and the `SliceOptions` by their `Debug` text, which names every field and writes each finite `f64` so
that it reads back to the same bits. A key the store holds is read back; any other is solved and kept. Each mode of the window (its place, λ, residual, interval and
every coordinate's bits) is kept under a key made from the solve's key and its place, and then the report's own numbers under the solve's key, so that this head
exists only once every mode it counts was kept. A keep encodes, and a load decodes, one mode's entry at a time beside the report. Every entry carries the solve's key
and ends in a hash of every preceding byte. An entry that is damaged, short, missing or another solve's, or whose length is not the pencil's order, refuses (`kept
shell modes are damaged, incomplete or another solve's`), and nothing is solved behind it. The rest of the reduction reads the same modes, so a kept solve gives
every bit of the image a solve gives. Only the bank's constructor reduces its body, so no rebuild solves again. `MaterialShellAssemblyImage::kept_modes` gives the
key and whether the solve was read. The key cannot see a change to the eigensolver, so a store holds the solves of one build; the example names each file with the
executable's hash.

The example's `--skin-load-store DIR` now applies after the card is parsed. It keeps `.shell-modes` entries for a v4 body, and skin loads only for a performance
with `body-radiation skin`; with neither it refuses. A render, a body response and a loaded response print `shell_modes_store_entry`, `shell_modes_loaded` and
`skin_load_store_keeps` (`shell-modes` alone without a skin load).

Evidence. `tests/material_string_bank/shell/assembly.rs` reduces a one-part body without a store, into an empty store and from it: `kept_modes` is `None`, then
`(key, false)`, then `(key, true)`; the modes, force ports, damping and intervals are the same bits all three times, the read adds no entry, another window has
another key, and a flipped head byte, a mode cut to 8 bytes, a removed mode and another solve's head under the key each refuse. Two control cards, each rendered
by one binary beside its own store-free render at the same time, give the same wav bytes and the same log but for the store's line: viola D♭4 (261 modes of
57,876 coordinates, 120,881,039 bytes) keeps its solve in 436.39 s against 432.48 s and reads it in 295.05 s against 400.91 s; double bass A1 at 3 workers (1,104
modes of 55,098 coordinates, 486,776,978 bytes) keeps it in 1230.13 s against 1219.92 s and reads it in 483.72 s against 1119.75 s, at 2.43 GiB of peak memory
against 3.36 GiB.

Not tested: a store that fails to write, and a render stopped while it keeps a solve. Such a stop leaves the solve without its head, so the next render solves again; the example's store hard-links each entry from a synced temporary, so a stop leaves no short file under an entry's name.

### The prepared step reads its rows from copies by blocks of eight (`upper_rows::UpperBlocks`, `upper_rows::RowBlocks`)

The loss sweep by rows and the prepared product advance eight consecutive rows together, each with its own sum. In a row-major square the eight entries of one
column lie a row apart, so each column took eight scalar loads. Each kernel now reads a copy in which they lie together. `UpperBlocks` holds a Gramian's upper triangle by
blocks of eight rows: the block's own square of eight rows and columns, row by row, with +0.0 below its diagonal and past the side; then, for a whole block, each column
right of it as eight entries. `RowBlocks` holds the transition's computed rows the same way over every column, and the rows after the last whole block as they are. A row
starts from the same value and adds the same terms in the same order as before, so every sum keeps its bits: the copies change where an entry is read, not what is added.

`sum_by_rows` makes the Gramians' copies once it has held them to their transposes. The first product makes the transition's (a `OnceLock`), on one thread or more. The
row-major arrays stay: `apply` reads the transition under a poisoned lock, the chain's sweep reads the Gramians, and the energy identity's check reads both when the
operator is prepared; once an operator sums by rows, its sweep only asks whether each Gramian exists. A Gramian's copy is about half its bytes: 64 entries a block,
and eight a column right of each whole block, which is `s² / 2 + 4 s`
entries at a side `s` of whole blocks; the transition's is `product_rows` rows of the side. The admission (`admit_with_memory`) is unchanged: it counts `losses + 128`
squares of the side, and the copies add at most about two and a half (half of each of three Gramians and a transition of every row). A scratch build printed each copy's
bytes: the viola Db4 control card (338 modes, side 1014) holds two Gramian copies of 4,146,424 bytes and the transition's of 5,483,712; the violin D4 card with longitudinal
waves and the violin A4 control card (586 modes, side 1758) 12,420,448 twice and 16,483,008. The guitar F5 control card (379 modes, side 1137, 8 workers), the cello D3
control card (795 modes, side 2385, 7 workers) and the double-bass E1 control card (641 modes, side 1923, 7 workers) run their products on threads, and held no transition
copy while a product on threads kept no sums: 5,209,080, 22,832,088 and 14,855,560 bytes twice. That is about 1.67 squares of the side on the first three cards and was
about 1.0 on the last three, which now also make the transition's copy of `product_rows` rows of the side.

No path writes the arrays a copy holds once the copy exists. Their fields are private to `exact/prepared.rs`, where the one method of `PreparedNetwork` that takes
`&mut self` is `sum_by_rows`, which writes `upper_blocks`, `sums_by_rows` and the energy memo. Every other change builds a new operator, which makes its own copies and
starts with no kept sums, and replaces the old one whole. A changed link law, changed relaxation times or more material arms, a radiation load and a constant-loss binding
go through `preparation::prepare` (`coefficients.rs:342`, `relaxation.rs:223`, `radiation.rs:118`, `coupled.rs:591`), which calls `sum_by_rows` on the new operator when
the system sums by rows (`preparation.rs:124-129`). A prepared budget is bound through `prepare` too (`coupled.rs:540-545`), and `with_time_propagation` binds it after a
`StructureFirst` build (`coupled.rs:567`); the bank then asks for sums by rows (`bowed_string/runtime/reciprocal/bank.rs:396` and `:417`). The friction owner's network for
added components is a new system (`coupled/contact/friction/nonlinear.rs:505-506`) that takes the order of the one it replaces (`:508-509`).

Evidence. `tests/upper_row_forms.rs` gives the kernels the copies and holds them to the plain loops over the row-major square, bit for bit, at sides 1, 7, 8, 9, 16, 17 and
100 (whole blocks, a partial one, and 67 rows of side 100); a square whose lower triangle is moved has a copy with the same form. `tests/coupled_coefficient_update.rs`: a
system that sweeps and multiplies under one law and then takes another has, for the next three samples, the frames and the state bits of a system constructed with the
second law. Rendered beside 2819b9ab89's binary at the same time, each with the same frames and the same log: the viola Db4 control card takes 450.54 s against 533.46 s,
its wav byte-equal to the reference; the violin D4 card with longitudinal waves steps in 4.956 ms a frame against 6.296 ms over 600 s (the 67,712 frames both wrote), and
the violin A4 control card in 5.722 ms against 7.364 ms (52,864 frames).

Not tested: a material Gramian's copy against a reference in a system test; an operator whose declared workers change between its products, so that its copy is made
after products on threads.

### A loss sweep continues from the sums kept for its state (`upper_rows::upper_row_form_from`)

The sweeps of one sample share their state and differ in the held force, as its products do: a card with longitudinal waves computes about three a sample, one for each
nonlinear trial. A row of a loss form sums its columns right of the diagonal from left to right, and `z = [D q, v, memory | u]` has the state's `2 n + arms` entries
first. For each Gramian of the sweep by rows (component, connection, material) the operator keeps, for the last state it swept, every row's sum and magnitude over the
state's columns, with the bits of the state's entries (`upper_rows::StateForms`). A sweep whose state has the kept bits in every entry continues each row over the held
force's `n` columns; any other sweep computes the state's sums first and keeps them. With no arms a continued form adds 2.5 n² terms where the whole form adds 4.5 n².

The kernel is one pass over a range of columns (`rows_extended`): it adds to each row its terms for the columns of the range right of its diagonal, in the form's order
(the columns inside the row's block of eight, then the columns a whole block shares). Two passes over adjoining ranges add what one pass over their union adds, in its
order. `upper_row_form` is the pass over all the columns, and the continued form is the pass over the state's columns, kept, and then the pass over the force's. So a row
adds the same terms in the same order either way, the rows are added in row order as before, and each form keeps its bits.

The sums belong to one operator and live in it, as a product's kept sums do: every preparation builds a new operator, which starts with none, and a changed law that
keeps the scale `D` keeps the key. The slots are behind one mutex, held for the three forms of a sweep; a poisoned lock sums every row whole. The chain's sweep, which a
system that does not sum by rows computes, keeps nothing and is as it was.

Evidence. `tests/upper_row_forms.rs` holds the continued form to the plain loop of the form's order, bit for bit, at sides 1, 7, 8, 9, 16, 17 and 100, with a state of
0, 7, 8, 9, two thirds of the side, all but one and all of the entries: under three forces on one state, then on states that differ in the first entry or in the last,
by its last bit and by a half (one bit of one term can vanish in a row's sum, and a key that ignored the entry would then go unseen). The whole form is held to the same
loop by the test it had. `tests/coupled_coefficient_update.rs`: a refused step sweeps at a state, the law changes to one with the same own stiffnesses and another
coupling, and the next three steps have the frames of a system that never swept under the first law.

Not tested: a material Gramian's kept sums in a system test (the system test has no memory arm, and the kernel's test sums no particular Gramian).

### A bank built without its operator and prepared once (`ModalPreparation::StructureFirst`, `ReciprocalStringBank::with_time_propagation`)

A prepared bank computes a whole operator at its construction and again at every rebuild (the series exponential, a dense product for each doubling, the same again for
the finer check, and two products a level for each loss Gramian, all of side `3 n + arms`), and the friction owner takes its held-force line from that operator at once. A
card with residual flexibility builds two operators and a card that adds axial modes three, and only the last is ever stepped.

`ModalPreparation::StructureFirst(budget)` builds the complete bank as `HarmonicOnly` does, without a time propagator, and admits it as `Prepared` does. Every
construction and rebuild runs what a prepared construction runs before it computes its operator, in its order: the held-load pressure preparation, its reserve, and the
operator's mode, byte and work admission (`PreparedModalBudget::admit_structure`, which `PreparedNetwork::new` runs before it allocates). The harmonic admission follows.
Without an air bank its figures are the smaller ones (about 12 n² entries against at least 1152 n², 9 n³ terms against at least 27 n³ times 272); its one stricter limit
is 1024 modes. Air poles count toward that limit and enter its workspace squared, 8 (n + poles)² entries, where a prepared air bank's grow linearly: beside more than
about 11 n poles its bytes can refuse first. `material_strings` binds no air bank before the call. A system keeps its choice, so its rebuilds are admitted the same way.

`with_time_propagation` is the step from there to playback: a cold harmonic-only owner gains its propagator from the budget it holds.
- `CoupledModalSystem::with_time_propagation` hands the budget to the cold budget binding (`with_prepared_linear_propagation`), which prepares one operator and its
  pressure preparation from the system's present structure by `preparation::prepare`, the function that prepares a system constructed prepared.
- `FrictionModalSystem::with_time_propagation` then computes the held-force line, which a harmonic-only owner leaves at zero.
- `ReciprocalStringBank::with_time_propagation` then opts in to sums by rows and records the bank as prepared.

Each refuses a started owner and one that is not harmonic-only, so a second call is refused.

`material_strings` builds a playback's bank this way when the card's `prepared-linear` budget allows at most `MAX_HARMONIC_UNKNOWNS` (1024) modes, the capacity of a
harmonic-only construction. A larger budget is constructed prepared, as before. The call comes after the builders that only rebuild structure (residual flexibility, bridge
interfaces, body connections, cylinder gas loading, geometric stretching, longitudinal waves, material memory) and before computed radiation and the multi-bow conversion,
which treat a prepared bank and a harmonic-only one differently (`bank/radiation/rayleigh.rs`, `bank/radiation/bem.rs`, `contact/friction/multiple.rs`). The builders
before it read components and their states, memory, the port, pressure weights, the interface and the frequency bound, which is structure. None reads a response, a
compliance or the held-force line.

What changes for a refused card. A budget that cannot hold the bank's operator is refused where it was and with the words it had: by the constructor or by the rebuild
that first passes it, for its mode count, its bytes, its work or the pressure preparation's share. What moves is a refusal of the operator's own computation (a memory
arm that is not a passive Maxwell arm, a transition or a loss integral that fails its check, the energy identity, a held-force line that is not positive, a storage that
cannot be summed by rows): the call reports it, with the same words, where the constructor or a rebuild did. A builder that runs in between and refuses is heard first.

Evidence. `tests/material_string_nonlinear/bank/longitudinal.rs`: for five builders (none, cylinder gas loading, residual flexibility, geometric stretching, longitudinal
waves) a bank constructed structure-first, taken through the builder and then given the call sums by rows, records the choice, computes the same product rows and has,
over 48 bowed samples, the frames and the states of the bank constructed prepared and taken through the same builder; a second call is refused.
`tests/coupled_coefficient_update.rs`: two oscillators whose pressure has a quadrature part, joined by links with rest extensions. Built structure-first with a budget of
one byte, of too few bytes for the operator, of one term of work or of one mode, the system is refused with the words of the prepared construction. Built with room and
given the call, it has the 64 frames of the system constructed prepared, the pressure about its held equilibrium among them; a system constructed prepared, or already
given the call, is refused. The viola Db4 control card renders the same wav and the same log, every line. That card with a work budget of 1,000,000 prints the refusal
it printed (`Network(Budget { .. })`).

Not tested by a test of its own: the bridge-interface, body-connection, memory and cavity builders on a structure-first bank. The example's own tests reach the call with
some of them: its test files for torsion, bending and axial memory and for body relaxation set a `prepared-linear` budget of 64 modes. A budget above 1024 modes is
constructed prepared and runs no line of this section.

### A prepared product continues from the sums kept for its state (`upper_rows::product_from`)

The products of one sample share their state and differ in the held force: `z = [D q, v, memory | u]`, the state's `2 n + arms` entries first. A row's sum runs over the
columns in order, so its terms over the state's columns are the same for each of those products. The operator keeps them: for the last state it multiplied by, each
computed row's sum over the state's columns, with the bits of the state's entries (`upper_rows::StateSums`). A product whose state has the kept bits in every entry starts
each row from its kept sum and adds the held force's `n` columns. Any other product computes the state's sums first and keeps them. Either way a row adds the terms of one
left-to-right sum in that sum's order, so each entry keeps its bits, and a row that leaves the finite range is refused as before.

The sums belong to one operator and live in it. Every preparation (a changed link law, changed relaxation times, a radiation load, more material arms) builds a new
operator, which starts with none. The key alone would not tell two operators apart: it is the scaled state, and a changed law that keeps each mode's own stiffness keeps
the scale `D`.

The slot is behind a mutex, as the energy memo is, and a product holds it from the comparison to the last row. Two threads that multiplied by one operator would wait for
one another, and each would get the plain product's bits whichever state's sums it found. A product takes `apply`'s thread count (more than one from a side of 1024
with more than one declared worker) and cuts its rows as `apply` does: contiguous runs of whole blocks of eight, the last run also the rows after the last whole block,
one a thread, the calling thread's first. Each run reads and writes only its own rows' sums. The sums are one a row under one key, so no run's kept range can belong to
another split: either the key is the product's state and every run continues from its rows' sums, or every run computes its rows' sums over the state's columns and
the product keeps the new key. A product on another thread count than the last therefore reads the same sums. Under a poisoned lock `apply` computes the product as
before and keeps nothing. No product polls the cancel gate, on any thread count.

Evidence. `tests/upper_row_forms.rs` holds `product_from` to one plain left-to-right sum a row, bit for bit, at sides 1, 7, 8, 9, 16, 17 and 100: on all the rows of a
square and on its first two thirds; with no state, a third of the columns, all but the last and all of them; under three forces on one state; then on a state that
differs in the last bit of its first entry and on one that differs in the last bit of its last. The products take 1, 2, 3 and 7 threads in turn, so each runs on another
count than the one before it, on the same state or not, and the splits include runs of whole blocks, runs that end in the rows after the last block, and a run of those
rows alone. `tests/coupled_coefficient_update.rs`: a refused step multiplies at a state, the law changes to one with the same own stiffnesses and another coupling, and
the next three steps have the bits of a system that never multiplied under the first law. The viola Db4 control card, and the violin D4 card with longitudinal waves
over the first 900 s of its render, write the same frames as before. Viola D4 (side 5433), whose products run on seven threads at `--workers 7`, renders its first
115456 frames byte-equal to cd9470f858's and steps at 11.036 ms a frame, against 11.819 ms for cd9470f858's binary in that commit's own run at a like load (1500 s
each); the viola Db4 control card, whose products run on one thread, renders the same wav again (md5).

Not tested: a system's product on more than one thread (no test target has a side of 1024).

### The prepared operator's product stops before the held force's rows (`CoupledModalSystem::prepared_product_rows`)

A prepared operator multiplies its transition by `z = [D q, v, memory | u]` (`exact/prepared.rs`). The transition's side is `3 n + arms`: the state's `2 n + arms` rows,
then one row for each entry of the held force `u`. The generator's rows of the held force are zero, so those rows of the transition are the identity's and their product is
`u` again. No caller reads it: `propagate` reads the first `2 n + arms` entries of the product, `response` each mode's displacement entry, and `velocity_response` each
mode's displacement and velocity entries. When an operator is prepared, `upper_rows::identity_rows` holds the last `n` rows to the identity's bit for bit: 1.0 on the
row's own column and +0.0 on every other. If they are, the product computes the state's rows only (two thirds of the terms when there are no arms). If one bit differs, it
computes every row as before. Each entry of the product is its own row's sum in column order, on any number of threads, so the entries that are read keep their bits.
A row that is left out could refuse only a `z` that is not finite. `state_vector` refuses such an `x` or `u` before any product, and every row that is kept would refuse
such a `z` too (a zero entry times an infinity is not a number).

Evidence. `tests/upper_row_forms.rs` holds `identity_rows` at sides 1, 7, 8, 9, 16, 17 and 100, with the held rows starting at the first row, at the middle and at the
last: true on the identity's rows under mixed rows; false with the one moved by a unit in its last place, with a zero made the smallest positive number, with the negative
zero, and at a wrong side; a row before the first held row is not read. `prepared_product_rows()` reports the count on the system and on the two friction owners; only
tests call it. `tests/coupled_coefficient_update.rs`: a prepared system of two modes computes 4 of its 6 rows before and after a changed link law, and 5 of 7 with one
material arm; without the prepared operator it is `None`. `tests/measured_string_bank.rs`: a prepared bank computes two rows a mode and one a material arm.
The viola Db4 control card renders the same wav and the same log as before.

Not tested: that the product does stop (no value shows it; the render times do); the fall back to every row through a system (no public call builds a transition whose
held rows are not the identity's; a build with one such entry planted computed 6 of 6 rows and passed every other test of its target).

### The prepared operator's storage by rows, and the dashpot norms it holds (`CoupledModalSystem::with_sums_by_rows`)

`with_upper_row_losses` and `sums_losses_by_upper_rows` are now `with_sums_by_rows` and `sums_by_rows`: one opt-in sets two orders. The first is the loss sweep's, described
in the section below. The second is the order of the operator's storage (`PreparedNetwork::hamiltonian`). By default that is one chain over each mode's kinetic term and
its `n` terms `0.5 q_i K_ij q_j`. By rows, `s_i` is the sum of `K_ij q_j` over every column in column order, eight rows advance together, and the rows are added in row
order as `0.5 v_i v_i + 0.5 q_i s_i` (`upper_rows::row_storage`); the material arms follow as before. The whole square is read. `mechanical_stiffness` adds a link as
`k * c_i * c_j`, which is `(k c_i) c_j` at (i, j) and `(k c_j) c_i` at (j, i), so the stiffness need not equal its transpose bit for bit and no half of it is relied on.

The storage differs from the chain's in its last bits. It is only compared, in two places that refuse. `advance` holds `(after - before) + dissipated - supplied` to 1e-11
of the largest of its terms. `exact::stage` hands the start state's storage to the bound on each link's force, which is held to `maximum_abs_connection_force_n`. No state,
path, sub-step count or scale reads it. `material_strings` prints `energy_order=rows` after `loss_order=upper-rows`.

The dashpot norm is not an opt-in and changes no bit. That bound takes the norm of the column a link's dashpot acts along: the damping column of a constant-loss link, the
link's own column otherwise. A step computed it for every link at every sample. The prepared operator computes it once for every link when it is prepared
(`prepared::column_norm`, the step's expression) and the bound reads it there; an owner without the prepared operator computes it in the step as before.
`connection_dashpot_column` and `connection_dashpot_norm` return the column and the held norm (`None` without the prepared operator). Only the test calls them.

Evidence. `tests/upper_row_forms.rs` holds `row_storage` to a plain loop of its order bit for bit and to the chain within 1e-13, at sides 1, 7, 8, 9, 16, 17 and 100, on
stiffnesses built as `mechanical_stiffness` builds them; from side 7 each differs from its transpose. `tests/coupled_coefficient_update.rs`: the two-orders test of the
section below runs both orders; on a fixture with one constant-loss link the held norm of every link has the bits of `det::sqrt` of its column's squares before and after
a changed law, and the constant-loss link's norm moves with the law. The viola Db4 and viola E3 control cards render the same wav, and the same log lines but for the added
`energy_order=rows`. A scratch build that ran both orders on those renders found the largest residual at 0.35 % and 0.37 % of its tolerance by rows (1.4 % with the chain's
storage) and the largest force bound at 0.90 % and 1.40 % of its limit in either order.

Not tested: which order the storage ran in through a system. No public value reads the storage; the oracle holds the kernel, and the opt-in is the flag whose loss half
the two-orders test observes. In the scratch build 437,162 of viola Db4's 438,751 evaluations of the storage, and 437,087 of viola E3's 438,751, had other bits in the two
orders. Not covered: the two transition products of a step.

### The prepared operator's loss sweep by rows over the upper triangle (`CoupledModalSystem::with_sums_by_rows`)

A step of a prepared operator evaluates three loss quadratics `z^T W z`: component, summed connection and material. By default each is one chain of additions over the whole
square in row-major order. `CoupledModalSystem::with_sums_by_rows` changes the order for that system. Every loss Gramian is exactly symmetric, so row `i` contributes
`z_i (W_ii z_i + 2 s_i)`, where `s_i` is the sum of `W_ij z_j` over the columns `j > i` in column order; eight rows advance together and the rows are added in row order
(`exact/prepared/upper_rows.rs`). That is half the terms and no single chain. The order is a function of the side alone, takes no thread count and runs on one thread. The
three losses differ from the chain's in their last bits. In a step of the linear operator, and under the friction owners, whose balances only refuse, the states, the
observer pressure and the stored energies do not read them and keep their bits. The trials of a system with nonlinear potentials are the exception: the paragraph on them
is below. The per-link port ledger and the air poles' forms keep the chain.

The opt-in is refused after the first sample, without the prepared operator, and when a loss Gramian differs from its transpose in any bit: the order never reads the lower
triangle. The system holds the order. `preparation::prepare` applies it to every operator prepared for the system afterwards (a changed link law, changed relaxation times, a
radiation load, more material arms) and holds each new operator's Gramians to their transposes again. `sums_by_rows()` reports it.

The bowed-string bank opts in whenever its operator is prepared: in `assemble_sources`, the one function of the bank's code that constructs a network, and in
`ReciprocalStringBank::with_prepared_linear_propagation`. Two builders add components through the friction owner instead, and it constructs the new network itself
(`FrictionModalSystem::with_internal_components_and_connections`): `with_longitudinal_waves_selected`, which the three other `with_longitudinal_waves` builders and the
`longitudinal-waves` row of `material_strings` reach, and `with_tensioned_fiber_ribbon`, which its `bow_fibers` row reaches. That network takes the order of the one it
replaces: by rows when that one summed by rows, the chain when it did not. `material_strings` prints `loss_order=upper-rows` for a bank that sums by rows. No other owner
opts in, and their losses keep the chain's bits.

A system with nonlinear potentials bound to it (a bank's longitudinal waves bind them through `with_mapped_nonlinear_potentials`) solves each sample by trials, and there
one more comparison reads the losses. `NonlinearFrictionState::iterate` accepts a trial when its force residual is within tolerance and its energy balance is within
`energy_absolute_tolerance_j + energy_relative_tolerance * scale`; the balance holds the staged frame's losses. A trial over that tolerance is iterated again, and a step
whose trials run out with the force residual within its tolerance is refused as an energy imbalance. So the order of the losses could change a state only at a sample whose
balance stands within the two orders' difference of that tolerance.

Evidence. `tests/upper_row_forms.rs` compiles the kernel's file a second time (the file names nothing of its crate). At sides 1, 7, 8, 9, 16, 17 and 100, on mixed-sign
Gramians, it holds the kernel to a plain loop of the same order bit for bit and to the chain within 1e-13, and holds `bitwise_symmetric` to one unit in the last place of one
lower entry, to 0.0 against -0.0 and to a wrong side. `tests/coupled_coefficient_update.rs`: two prepared systems that differ only in the order hold the same states,
pressure and stored energy bit for bit over 400 samples, through a changed link law at sample 200; their connection losses agree within 1e-13 and have other bits before and
after the change; the refusals. `tests/measured_string_bank.rs` and `tests/material_string_bank/shell/coating.rs` assert the order on a bank prepared after its construction
and on one constructed prepared. `tests/material_string_nonlinear/bank/longitudinal.rs` and `tests/material_string_relaxation/fiber_ribbon.rs` assert it on a prepared bank
before and after its axial modes, and a fiber ribbon's cells, are added; `tests/material_string_relaxation.rs` asserts that a bank without the prepared operator has not
chosen it after its axial modes are added. The viola Db4 and viola E3 control cards render the same wav as before, and the same log lines but for the added `loss_order=upper-rows`.
The violin D4 card with longitudinal waves, stopped 900 s into its render, has written the same frames as it did with the chain, and its log has both order lines.

Not tested: the refusal of an asymmetric Gramian through a system (no public call builds one); the component and material channels of a system (the fixture has neither
loss); sides from 1024, where the default order may run each Gramian on its own thread. Not covered: the two transition products of a step, which are most of what is
left of a string render's step. The prepared Hamiltonian is the section above.

### One evaluation of a coupled network's total energy for each accepted state (`CoupledModalSystem::total_energy_j`)

A step asks `CoupledModalSystem::total_energy_j` for the energy of its accepted state more than once: `exact::stage` asks, the candidate's gates ask, and a friction or contact
owner asks before it stages. The time-domain operator (`exact::ExactNetwork`) now keeps the last evaluation with the words it read from the state: each mode's displacement and
velocity, then the material memory, then the radiation state. A request whose words have the same bits is served the kept value. That value is the one the evaluation returns
for those words, so no reported number changes. One state is kept. A refusal is not kept. A system with no time-domain operator evaluates every request.
`CoupledModalSystem::total_energy_evaluations()` counts the evaluations since the operator was prepared, served requests excluded. It exists to observe the memo; nothing
physical and no receipt reads it.

The constants the evaluation reads are not in the key: the modes' frequencies, the link columns and laws, the relaxation branches and the radiation model. They are the inputs
of `preparation::prepare`, and the memo is a field of the operator prepared from them. Every place that replaces one of them installs, in the same function, the operator
prepared from the new ones (grep of the non-test files under `render/schedule/force/coupled` at 372d94a611): `new_with_columns_inner`, `with_prepared_linear_propagation`,
`with_constant_loss_connections`, `with_radiation_load`, `with_additional_material_relaxation`, `install_connection_coefficients`, and `exchange` of
`coefficients/rates.rs`, which swaps the models, the branches and the operator together. The link columns are written by the constructor only, and fs-modal's
`ModalAcousticTimeModel` has no method that changes a mode. A new place that changed one of these without installing its operator would be served the energy of the constants
before.

Evidence. `tests/modal_multi_tangential.rs`: over 60 steps of the two-contact owner, which asks once before the network's stage asks twice, the network evaluates its energy
once for each accepted state. `tests/modal_material_composition.rs`: an arm with a zero projection relaxes while the one mode stays at rest, so its memory is the only state
word that moves; the energy asked after each of 8 steps is the one before times `exp(-2 dt / tau)`. Existing tests guard the rest: `tests/coupled_coefficient_update.rs` asserts
the energy change across a changed link law on an unchanged state, and `tests/coupled_impulse.rs` moves velocities alone. A memo that never serves makes the first test
count 180 evaluations for its 60 steps, three a step. The viola Db4 control card (432000 samples at 144 kHz) renders the same wav and the same log lines as before.

Not tested: the radiation state moving alone (a cold attach starts it at zero, and it then moves only with a mode); the system with no time-domain operator. Not covered: the
other energy evaluations of a step (`PreparedNetwork::hamiltonian` has its own memo) and the loss sweep, about half of that card's time for a step.

### The linear impact description on the composition kernel (`render::plate::impact::graph`, feature `kernel`)

`ImpactGraph::new` takes the inputs `LinearImpactSystem::new` takes (bodies, contacts, volumes, config) and a sink temperature, declares them as a graph on fs-system
and seals it. A body that no volume touches is an fs-nlmodal `ModalStructure`. Each set of bodies that volumes join is one fs-system `ExactPortHamiltonianComponent`, with
storage `diag(omega^2) + sum k c c^T` over its interleaved `(q, p)` (`k = K A^2 / V`, `c` the signed modal areas over `A`, the module's volume spring) and each mode's rate on
its momentum. The one contact point is an fs-dcontact `ContactInterface` on the load line between the two parts its row touches; each part takes it through its port
`contact`, weighted by minus the row at end `a` and plus the row at end `b`, and every part publishes its ends. Each part's heat goes to a sink at the given temperature.
`step` reads its frame from the kernel's ledger: stored energy is the build's plus the ledger's stored change, dissipation the sinks' heat over the step, the residual the
step's change of the uncorrected first-law residual. `state` holds the interleaved coordinates in the description's order, so a caller rebuilds (a catch, a launch) from it
as it does from the module's.

Refused by name: a nonlinear body; more than one contact point (distributed or several contacts); a contact row that does not join exactly two parts; a contact with
internal loss (`ContactInterface` has no heat port); a sink temperature that is not positive; a step the kernel shortens. Not declared: dampers, external generalized
forces, the module's energy ceiling. Feature `kernel` (`dep:fs-system`, `fs-system/phs`, `fs-dcontact/component`) is off by default; a build without it compiles none of this.

Evidence (`tests/impact_graph.rs`, required-features `kernel`): the second graph of `tests/drum_strike_graph.rs` (a stick strikes a two-mode head joined by its air to a
second two-mode head), here declared from the module's own inputs. First touch at sample 11, 4 strikes; every coordinate within -270.84 dB of its full scale of the module's
run (the hand-built graph's figure); stored energy within 8.3e-17 J of the module's (start 1.28e-2 J), summed residual -4.3e-18 J, heat equal to the module's to ten digits;
after a catch, both rebuilt from their own head states, within -270.01 dB; no allocation in a warm step; the refusals above. Used by engine-drum's `"mechanics":"kernel"`.
Not covered: radiation, several contacts, dampers, speed (engine-drum's bench).

### The nonlinear bore with its own gas (`bore_gas` beside `mouth_load`)

A card may now give the nonlinear bore (`bore nonlinear`) a gas of its own inside and a different room outside (MB 24783). `bore_gas`, the gas the bore, cup and lip hold,
stands beside `mouth_load modal` on `bore nonlinear` (it used to be refused there, as it needs the room named by the flanged load): the record must be `thermochemical` with its
packs, because the nonlinear bore evolves the `bore_gas` row's own NASA-9 laws (the gas source, the wall gas, the duct fill state); the `ambient` row is then the room, which the
kernel of `mouth_load` names as its exterior (the two-gas flanged law of fs-duct, with the BORE gas's characteristic impedance as the kernel's reference, which is the bore end's
own), and which the receiver and the observer keep; the `ambient` row may be any gas. Refused by name: `bore_gas` on `bore nonlinear` without `mouth_load` (a baffled-piston end would
radiate into the bore gas), a `bore_gas` that is not `thermochemical` on `bore nonlinear`, a static pressure other than the ambient's, and `modal_baffle` beside `bore nonlinear`
(the multimodal bank is the linear route's). Without the row nothing changes: equal gases give the same kernel bit for bit (fs-duct tests, digests read on the unchanged builder), and
a card without `bore_gas` renders the same bytes (the digest of a 2400-sample nonlinear render, piston end and `mouth_load` end, was read on the unchanged sources and on the changed ones
on one host and compiler; the values are in the commit message).

What it does not do, and what it costs: the receiver is still the baffled-piston integral of the plane mouth flow (not the finite-distance integral over every mouth mode of the linear
route); the load is the plane-mode equivalent of the flanged load, which sits sharp of the multimodal bore above about 400 Hz on the tenor trombone (fs-duct contract); above the evaluated
top the realized load is the bore gas's characteristic impedance where the radiation resistance tends to the exterior's: 1.3 % for the 27 C saturated breath state against dry 20 C air
(`rho c` 408.03 against 413.28 Pa s/m, a reflection of 0.64 % in amplitude), and the realized load's worst error against the two-gas load between its bins is 3.98e-4 `Z_inf` up to
3.6 kHz of a 4 kHz claim (fs-duct test, gases of that `rho c` ratio); and the walls carry their own 128-pole memory, not the linear bore's.

### Reed opening tap

`ReedBoreVoice::record_reed_opening` and `ReedPerformance::record_reed_opening` give a massive reed an opt-in tap: at the end of every solver sample one text line `y v` (the blade's opening in metres and velocity in m/s, as the closure stop and the lay see them) goes to a caller-supplied writer. It reads state after the step and changes no audio sample (test `reed_trace_tests`: the pressure bits with and without the tap are equal, and with the stop on `y` never goes below zero, with `closure_stop off` it can). The `music_render wind` command routes the existing `--aperture-flows FILE` to it on a `frankensim-reed-performance-v1` file (`--labium` stays flue-only); on any other file type the flag keeps its earlier meaning and refusals.

### The reed-noise row against the print's power (measured)

A held, passive reed (damping ratio 30, it cannot oscillate) on an 8 m cylinder (radius 6.935 mm; the characteristic-line ladder refuses this card at 9, 10, 15 and 25 m) with the blow held at 1800 Pa was run with `constriction_noise` on and off, and the outgoing wave p+ read in the window of samples 800 to 2200 (the first reflection returns at 2239), where the bore carries only the wave the slit launches. The print gives, per direction, W = K(St)^2 A dp^2 / (4 rho c) (Oldham and Ukpoho as printed in Guedel, AIVC CR02 eq. 3), an outgoing wave of rms K dp / 2 with dp the static drop across the slit (1368 Pa here). Measured per third octave from 630 to 8000 Hz (12 bands) the row's wave is below that by 6.0, 13.5, 8.2, 9.1, 7.4, 10.9, 7.9, 9.0, 11.4, 9.3, 8.9 and 9.7 dB, band mean 9.29 dB (6.3 dB if the printed power is the total over both sides of the duct, which is not settled). The likely reason is that the row is a series pressure source on a slit whose small-signal impedance is a few times the bore's, so the launched wave is only part of the source (not measured separately). The test that measured it (`noise_power_tests`, band mean within 1.5 dB) fails by that amount and is not part of this change; it returns when the print's definition (one- or two-sided power, a dipole force or a monopole volume source) is settled. No row, value or engine path changes.

### Reed residual flow as a card row

Almeida, Vergez and Causse 2007 (JASA 121(1) 536-546), Sec. III.1 and Fig. 9, measure a natural cane oboe reed on an
artificial mouth: the flow "first stabilises at a certain minimum value" instead of vanishing at the beating pressure
("very hard to completely close the reed"; "narrow channels remaining between the two blades ... behaving like rigid
capillary ducts"), and Fig. 10 shows a 1/2 power dependence of that residual flow. The engine's reed flow went to exactly zero
at zero opening. The reed card now accepts `residual_flow AREA_M2` right after `closure_stop` (or `contraction`,
`staple_recovery`, `slit_length`, the reed row), before `tongue_contact`, for a massive reed on the inviscid law (refused with
`slit_length` and with `staple_recovery`). The jet area becomes `C_c w max(h, 0) + AREA` (`C_c` the `contraction` value, else 1): the
voice hands the junction the opening `max(h, 0) + AREA / (C_c w)` through the existing flow-opening argument of
`step_with_junction`, so no kernel and no function signature changes; the blade's mechanics, lay contact and closure stop keep
the blade opening `h` alone. The row has no default and carries a measured quantity: one reed's Fig. 9 read at 450 dpi gives
0.094 to 0.100 mm^2 (mean 0.097e-6 m^2, 22 to 27 ml/s at 32 to 47 kPa), about 3 % of that reed's fitted rest area, and it is
one reed's. A card without the row renders as before, bit for bit (the flow-opening argument is unchanged when the voice has no
residual). `ReedBoreVoice::set_residual_flow_area` and `residual_flow_area_m2` are the voice-level switch. Tests (G0 to G2):
`render::schedule::reed::residual_flow_tests`.

`AREA` is the contracted JET area, with discharge coefficient 1: a shut reed passes `AREA sqrt(2 dp / rho)` and the junction sees the floor opening `AREA / (C_c w)`, 27.3 um for 9.33e-8 m^2 on a 5.6 mm reed with `C_c` 0.611 (`AREA / w` would be 16.7 um). A shut reed with no row takes the junction's exact closed-valve branch (`characteristic_junction_with_recovery`, `a == 0`); any positive `AREA`, however small, takes the general branch, which reproduces it to rounding (about 1e-16 relative). So a vanishing area agrees with no row to rounding and not bit for bit: `g1` pins it at 1e-20 (the pressure within 1e-9 of the peak), and on the Bb4 oboe card `residual_flow 1e-300` moves the first closure by 1.5e-21 m and leaves the clip level equal to five digits (3185.7 LSB, rms of 1 to 2 s). Measured on that card (rest jet area 1.222 mm^2, blow 7.4 kPa, rho 1.2 assumed): 9.33e-8 m^2 is 7.64 % of the rest jet area, 11 to 12 % of the mean flow, and cancels 30 % of the reed's quasi-static negative slope (reed -2.317e-9, leak +7.0e-10 m^3/s/Pa). It raises the oscillation threshold. Clip level (rms of 1 to 2 s) in dB against AREA 0: heavy-reed Bb4 at 7.4 kPa 0, -0.25, -0.76, -1.57, -2.45 for AREA 0, 1e-8, 3e-8, 6e-8, 9.33e-8; F4 heavy reed at 6.865 kPa 0, -0.20, -0.56 and silent at 9.33e-8; light reed (7.69e-6 kg, damping ratio 0.32) Bb4 at 7.4 kPa 0, -0.21, -0.66, -1.03 (4.5e-8) and silent at 6e-8, where the same card sounds at blows of 8.5, 9.5 and 10.5 kPa (-0.36, -0.14, -0.97 dB): the leak raises the blowing pressure the reed needs to start, and a card that holds a leak the print names says so.

### Reed closure stop as a card row

Commit a857c6f17 made the reed step's rigid closure stop at zero opening unconditional (a reed that the free implicit
midpoint solve would carry below zero opening ends the step at exactly zero with end velocity 0; no restitution is printed
for a reed on its lay). The reed card now accepts `closure_stop on|off` right after `contraction` (or `staple_recovery`,
`slit_length`, the reed row), before `tongue_contact`, for a massive reed. `on` is the default and a card without the row
renders as before, bit for bit (`step_with_contact_response` still passes the stop). `off` selects
`OpeningPropagator::MidpointFree`, the same implicit midpoint step without the stop, so a reed that goes below zero keeps that
opening and the lay contact alone closes it; a step whose free solution stays at or above zero is the same step either way.
The row carries no value: it is an A/B selection, not a physical claim. `ReedBoreVoice::set_closure_stop` and `closure_stop`
are the voice-level switch (massive reed, voice not advanced). The loaded finite-gas path keeps passing `false` as before.
Tests (G0, G1): `render::schedule::reed::closure_stop_tests`.

### A prescribed-flow step of the DG port load

`DgPortLoad::step(volume_flow_m3_s)` advances the load alone by one sample
under a prescribed bore volume flow: the crate-private trial of
`preview_step`, accepted at once. It adds no numerics and no state; a refusal
publishes nothing, as for the trial. It is the public counterpart of
`step_with_mouth_flow` for a load with no driven mouth, and it exists so that
a test outside the crate can march the load as its own reference:
`tests/dg_finite_gas/molecular.rs` called the crate-private trial and the
`dg_finite_gas` target did not compile from 2026-10-29 until 2026-11-10. No
claim: unlike `step_with_mouth_flow` it takes no cancellation gate, and it is
not a coupling path (nonlinear participants keep using the trial).

### Thick isotropic wall: Lame above thickness/radius 0.05

`LocalMaterialWall::base_patch` (graph, DG and acoustic-cell walls all pass through it) keeps the
membrane expressions at thickness/radius <= 0.05, bit for bit. Above that an ISOTROPIC wall takes
Lame's thick cylinder (Timoshenko and Goodier, thick-walled cylinder under internal pressure; free
outer face; plane stress for a stress-free axial restraint, plane strain for a strain-fixed one):
the stiffness per inner area is `p / u(a)` and the surface density is the kinetic energy of the same
radial field `u = A r + B / r` per inner area (a Rayleigh estimate, below the through-thickness
resonances). The Poisson ratio is the wall's own resolved material's; the Kelvin-Voigt resistance and
Maxwell arms scale with `stiffness / E` as before. An ORTHOTROPIC wall over the limit is still
refused. At the gate for nu = 1/3 the two laws differ by 4.06 % in stiffness and 0.68 % in mass
(stress-free), 4.82 % and 0.12 % (strain-fixed); the tests carry those amounts in their names.
This replaces the refusal `local membrane wall requires positive geometry and thickness/radius <= 0.05`
for isotropic walls (test `g3_the_same_input_over_a_twentieth_of_the_radius_now_takes_the_thick_wall_law`).

### Adaptive laminar enthalpy and external hydraulic continuation

`LaminarEnthalpy::advance_windkessel_adaptive` reuses the original coupled
BDF1 coarse/two-fine controller. Coarse and first-half solves borrow the same
accepted flow/compliance history; the second half borrows the actual first-half
pair. Rejected comparisons advance no external state. The existing ordinary,
Boussinesq and driven entries retain their original semantics and leave the
new optional hydraulic observations empty. No second time controller or
extrapolated physical field is introduced.

An explicit hydraulic norm joins the original caloric, velocity and work
criteria. It checks each port's compliance and added pressure, actual integrated
native Q, separate C/L storage, and signed plus resolved-magnitude resistor,
reservoir and port work. Signed and magnitude Q*dt*depth throughput have their
own cubic-metre tolerance, so equal endpoint flow cannot conceal different
transported volume. Pressure scaling removes the held reservoir offset and
uses the start compliance/Ohmic state; it invents no initial acceleration.
Storage changes and errors use difference of squares before dimensional
multiplication. All spans and local corrections come from the original
first-order controller, including exact target clipping and one-ULP cap tails.

Only accepted fine receipts contribute compensated per-port work and signed/
absolute transported volume totals. Initial Q is independently obtained from
the original accepted BDM edge transport; initial/final C*x²/2 and L*Q²/2
changes use the paired physical states and declared depth. Each port and their
aggregate must satisfy port work minus reservoir work, both resistor losses,
both storage changes and the separate native BDF defect within the explicit
window allowance. This external-circuit identity does not add heat, replace
the independent native caloric balance, or certify whole-system passivity.

All coarse/rejected work consumes the shared native-step and thermal-endpoint
ceilings. Source, material, momentum, stream and thermal refusals remain
terminal. Cancellation or a failed final circuit account rejects the complete
window, including any internally accepted prefix. The final step's retained
compliance coordinates continue with the returned original velocity and clock.
Circuit parameters/references and physical boundary data remain held; this
entry adds no scheduled circuit events or Boussinesq/load combination.

Native regression definitions cover symmetric compliance discharge with zero
fluid/thermal change, hydraulic-only refinement and an independent accepted BE
recurrence; signed equilibrium all-port plug transport and exact work/storage;
nonzero resistor losses excluded from heat; decimal target completion; and
late source, work-budget and cancellation rollback after an accepted prefix.
All seven changed Rust files passed the pinned parser, formatter and
`rustfmt --check`. Bounded independent source review found no paired-history
or accounting blocker. Full native FEM/thermal compilation and these native
integration test executions remain unverified in the current partial restored
environment; no runtime pass is inferred from those checks.

## Parts

| Part | Bytes | `##` sections | First (newest) section | Last (oldest) section |
|---|---|---|---|---|
| [`contracts/part-08.md`](contracts/part-08.md) | 449466 | 145 | Driven full-curve Hertz friction with original thermal sources | CST/DKT hereditary material memory on the original modal basis |
| [`contracts/part-07.md`](contracts/part-07.md) | 442691 | 141 | Thermal porous follower pressure through enthalpy feedback | Electrical contact heat in thermally live actuator supports |
| [`contracts/part-06.md`](contracts/part-06.md) | 446940 | 130 | Complete material and acoustic memory in exponential impact | Shared material cavitation, films and bubble acoustic history |
| [`contracts/part-05.md`](contracts/part-05.md) | 420894 | 27 | Finite solvent heat during gas absorption and exsolution | Conformance tests |
| [`contracts/part-04.md`](contracts/part-04.md) | 449410 | 65 | No-claim boundaries | Live gas changes through the shared acoustic port |
| [`contracts/part-03.md`](contracts/part-03.md) | 444523 | 95 | Finite thermochemical feedback through the complete acoustic load | Nonlinear spatial current with complete material heat exchange |
| [`contracts/part-02.md`](contracts/part-02.md) | 425077 | 113 | Source-resolved Hertz islands on shared finite thermal cells — v0 | Complete sliding-film layer heat on the impact clock |
| [`contracts/part-01.md`](contracts/part-01.md) | 285661 | 57 | Generalized-Newtonian film resistance in impact mechanics | Native joint friction with finite-cell thermal feedback |

## Purpose and layer

Full text: [`contracts/part-05.md`](contracts/part-05.md), under the same heading.

## Public types and semantics

Full text: [`contracts/part-05.md`](contracts/part-05.md), under the same heading.

## Invariants

Full text: [`contracts/part-05.md`](contracts/part-05.md), under the same heading.

## Error model

Full text: [`contracts/part-05.md`](contracts/part-05.md), under the same heading.

## Determinism class

Full text: [`contracts/part-05.md`](contracts/part-05.md), under the same heading.

## Cancellation behavior

Full text: [`contracts/part-05.md`](contracts/part-05.md), under the same heading.

## Unsafe boundary

Full text: [`contracts/part-05.md`](contracts/part-05.md), under the same heading.

## Feature flags

Full text: [`contracts/part-05.md`](contracts/part-05.md), under the same heading.

## Conformance tests

Full text: [`contracts/part-05.md`](contracts/part-05.md), under the same heading.

## No-claim boundaries

Full text: [`contracts/part-04.md`](contracts/part-04.md), under the same heading.
