# CONTRACT: fs-acnet

## Purpose and layer

`fs-acnet` is a Layer `L3` (`FLUX`) domain-general physics crate: the
phase-frame multi-conductor AC phasor network solver (FS-K1, landed for
franken_electrician bead B-W0-ACNET-01). It solves the linear sinusoidal
steady state of a network of named nodes and elements at one frequency:
node voltages, per-terminal element currents and per-element complex power.
`solve_nonlinear` adds the nonlinear steady state with ZIP loads
(B-W1-ACNET-04A slices 1 and 2): fixed-point current injection with
Anderson acceleration on one stored factor, then Newton with an Armijo
line search on the load's own law. `trace_load_family` (B-W1-ACNET-04B)
traces the load family from no load by pseudo-arclength continuation. It
reports the stated network's steady state on the family's upper-voltage
branch (`branch_id: upper_voltage_continuation`), or the family's nose
(`fold_indicated`) when that comes first.

The `line` module holds FS-K3, the per-unit-length impedance of
nonmagnetic round conductors (B-W1-LINE-01). It has the kernels (partial
inductances of straight segments, the skin-effect internal impedance, and
the series impedance matrix that `Series` stamps), and straight bundle
segments built on them, with caller-stated stranding, arrangement helpers
and the bundle-current-imbalance diagnostic.

Layer compliance: `layer = "L3"`. Runtime dependencies are restricted to the
Franken constellation (`fs-qty`, `fs-math`, `fs-la`, `fs-exec`,
`fs-evidence`, `fs-sparse` (L1) for the sparse factor, and `fs-phs` (L2) for
the certified Bessel ratio of the skin effect), with zero external runtime
crates. Dev-only: `fs-alloc` (test
execution contexts).

## Public types and semantics

- `NetworkSpec { frequency_hz, convention, reference, nodes, elements }`.
  Node and element order is irrelevant; results are sorted by name and id.
- `PhasorConvention { time_sign, amplitude }` (FS-K2 markers from
  `fs_qty::semantic`). `PhasorConvention::ACNET` is RMS with `exp(+j w t)`;
  it is the only accepted convention.
- `ElementKind`: every variant is one configuration of the single terminal
  law `I_into = Y_term * V - J`:
  - `Impedance { a, b, z }` (z nonzero, ohm);
  - `Series { from, to, z, shunt_half }`: `k <= 16` conductors, `k x k`
    row-major series impedance with mutual coupling, optional `Y/2` shunt
    admittance at each end to the reference; terminals `from` then `to`;
  - `TheveninSource { pos, neg, emf, z }`: `V_pos - V_neg = emf - z I_out`;
  - `IdealSource { pos, neg, emf }`: Dirichlet constraint; `neg` must lie in
    the reference node group in this landing;
  - `CurrentSource { from, to, current }`: fixed complex phasor (linear);
  - `IdealConnection { a, b }` and `Switch { a, b, closed }`: closed ties are
    merged exactly by union-find; open switches are absent.
  - `ZipLoad { a, b, v_ref_v, s_ref_va, zip_p, zip_q, v_min_v }`
    (B-W1-ACNET-04A): with `V = V_a - V_b` and `u = |V| / v_ref_v` it
    absorbs `S = P0 (zp0 u^2 + zp1 u + zp2) + j Q0 (zq0 u^2 + zq1 u + zq2)`,
    `s_ref_va = P0 + j Q0`. Each share triple (constant impedance, current,
    power) is finite and sums to 1 (within `1e-9`), `v_ref_v` is finite
    and positive, and `0 < v_min_v < v_ref_v`. The current term is a
    constant current magnitude `|S_I| / v_ref_v` at the fixed displacement
    `arg S_I`, so its angle follows the terminal voltage; it is never a
    fixed phasor (`CurrentSource`) [R17]. Only `solve_nonlinear` admits
    it; `assemble`, `factor`, `solve` and `solve_constraint_stamped`
    refuse it as `NonlinearElement`.
  - `CurrentLimitedSource { pos, neg, s_va, i_limit_a }` (B-W1-ACNET-13
    slice 3, GO (c)): with `V = V_pos - V_neg` it delivers `I =
    conj(s_va / V)` out of `pos` (constant PQ) while `|I| <= i_limit_a`,
    and `I` scaled to `i_limit_a` with its angle kept beyond (proportional
    limiting; no reactive priority). The limit is active when `|s_va| /
    |V| > i_limit_a`, below the knee `|s_va| / i_limit_a`. `s_va` is
    finite and nonzero, `i_limit_a` finite and positive. At 0 V the
    limited current's angle is undefined
    (`CurrentLimitedSourceAngleUndefined`). It is a source law, not an
    inverter response envelope (B-W2-INV-ENV). Only `solve_nonlinear`
    admits it, which stamps no admittance for it and injects its whole
    current; the linear entry points refuse it as `NonlinearElement`, and
    `trace_load_family` as `Unsupported` (the family scales ZIP loads
    alone). `ElementKind::is_nonlinear()` is true for it and for
    `ZipLoad`.
  - `CoupledUnit(CoupledUnit { s_rated_va, windings, leakage,
    magnetizing })` (B-W1-ACNET-03 slice 1): the windings of one magnetic
    core. Each `Winding { id, pos, neg, v_rated_v, tap }` is a two-terminal
    port whose per-unit base is `V_k = v_rated_v * tap`. Each pair of
    windings has exactly one `LeakagePair { windings, r_pct, x_pct, base:
    TestBase { s_va, taps, reference_temperature_c } }`: the short-circuit
    `%Z` measured on `base.s_va` at `base.taps`, converted exactly to the
    unit's rating (`z = (r + jx) / 100 * s_rated_va / s_va`).
    `magnetizing: Option<Magnetizing { winding, g_pct, b_pct }>` adds the
    shunt `(g - jb) / 100` per unit on that winding. The stamp is
    `Y = S C^T (A^T Zb^-1 A + Y_m) C` with `Zb_ij = (z_0i + z_0j - z_ij) / 2`,
    `A = [-1 | I]` and `C_k,pos = +1 / V_k`, `C_k,neg = -1 / V_k`. It is
    symmetric bit for bit (`Zb^-1` is symmetrized after the inverse).
    Terminals are each winding's `[pos, neg]` in declaration order, at most
    `MAX_WINDINGS` (16) windings. Windings connect only magnetically: the
    island check treats each winding as its own galvanic block (see gauge
    islands below).
    `passivity(element)` reports `LeakagePassivity { resistance,
    reactance, negative_pairs }`: the minimum eigenvalue of `Re Zb` and of
    `Im Zb` (cyclic Jacobi) against `LEAKAGE_PSD_REL_TOL * max|Zb|`, and
    each pair whose real or imaginary per-unit value is negative.
    `stamped_pairs(element)` returns each pair as stamped (`StampedPair {
    windings, z_pu, r_pct, x_pct, base }`): its per-unit value on the
    unit's rating, and its declared `%R`, `%X` and test base (power, taps,
    reference temperature) echoed.
    `assemble`, `factor`, `solve`, `thevenin`, `fault`, `x_over_r` and
    `peak_equivalent_xr` admit a non-passive unit; `solve_nonlinear` and
    `trace_load_family` refuse it (`NonPassiveLeakage`).
- `SequenceSource { lines [3], neutral, emf_v [3], z1_ohm, z2_ohm, z0_ohm }`
  (FE B-W1-STUDY-03) and `elements(id) -> Result<SequenceSourceElements
  { elements, star, neutral_ohm }, AcNetError>`: a three-phase four-wire
  source with its own zero-sequence impedance, as three `TheveninSource`s
  `{id}.a`, `{id}.b`, `{id}.c` behind `Z1` that meet at the internal node
  `{id}.s`, and the `Impedance` `{id}.n` of `(Z0 - Z1)/3` from there to the
  neutral. The caller declares the node. It is exact for every `Z0`, zero
  included, and linear in both impedances, so `x_over_r` reads
  `(2 X1 + X0)/(2 R1 + R0)` for a line-to-neutral fault at its terminals.
  With `Z0 = Z1` (to `1e-12` of `|Z1|`) there is no star point and no neutral
  branch. `z2_ohm` must equal `z1_ohm`. `Z0` below `Z1` makes the neutral
  branch's resistance or reactance negative, and `peak_multimode` answers
  `OutOfRange` with that branch's id.
- `ThreePhaseBank { s_rated_va, high, low, clock, core, r_pct, x_pct, base,
  magnetizing }` (B-W1-ACNET-03 slice 2) and `elements(id) ->
  Result<BankElements { elements, notes }, AcNetError>`: a two-winding
  three-phase unit as three `CoupledUnit` cores `{id}.a`, `{id}.b`, `{id}.c`
  (windings `H` and `X`). Each `BankSide { lines, connection, v_line_v,
  tap }` is `Connection::Wye { neutral }` or `Connection::Delta`; the
  neutral's grounding is the network's. In 30-degree steps modulo 12, core
  `k` carries the high winding `(H_k, N)` at `-4k` or `(H_k, H_{k-1})` at
  `-4k - 1`, and the low winding is the one option at that angle for the
  low phase `p` at `-4p - clock`: wye `(X_p, n)` or `(n, X_p)` (`+6`),
  delta `(X_p, X_{p+1})` (`+1`) or `(X_p, X_{p-1})` (`-1`). Each core
  carries `s_rated_va / 3`; a wye winding is rated `v_line_v / sqrt 3`, a
  delta winding `v_line_v`; the `%Z` on the three-phase `base` is each
  core's on `base.s_va / 3`. `core: CoreType` is `SinglePhase` (no note),
  `ThreeLimb` (refused without zero-sequence data, `MissingInput { input:
  "zero_sequence_magnetizing" }`), `FiveLimb` (`FIVE_LIMB_NOTE`) or `Shell`
  (`SHELL_NOTE`). The refusal is plan §6.3.1's and §6.3.3's, for the units
  whose zero-sequence flux has no path in the core, whatever their
  connections: beside a delta the missing path only makes a ground fault
  larger, and stamping single-phase cores would leave that out. The other two
  have the path. They are computed with the zero-sequence impedance of a bank
  of single-phase units, and each note says so. `BankMagnetizing { side, g_pct, b_pct, zero_sequence }`
  puts the same branch on every core's `H` or `X` winding. With
  `zero_sequence: Some(ZeroSequenceMagnetizing { r_pct, x_pct })`
  (B-W1-ACNET-11; refused for `SinglePhase`) the cores carry none, and the
  coupled branch `{id}.m` across that side's three windings has self
  impedance `(Z_m0 + 2 Z_m1) / 3` and mutual `(Z_m0 - Z_m1) / 3`, with
  `ZERO_SEQUENCE_NOTE`; a three-limb bank is then computed.
- `CentreTappedUnit { s_rated_va, high, v_high_v, high_tap, low: [X1, X2,
  X3], v_half_v, low_tap, r_pct, x_pct, base, halves, magnetizing }`
  (B-W1-ACNET-03 slice 3) and `element(id) -> Result<Element,
  AcNetError>`: one coupled unit with windings `H` (`high[0]` to
  `high[1]`), `X1X2` (`X1` to `X2`) and `X2X3` (`X2` to `X3`), each half
  rated `v_half_v`; `r_pct` and `x_pct` are the nameplate (`H` to `X1-X3`,
  `X2` open) on `base`. `halves: Option<HalfWinding>` is the caller's:
  `Declared { h_x1x2, h_x2x3, x1x2_x2x3 }`, each a `HalfPair { r_pct,
  x_pct, base }` on its own test base, or `Factors { x1x2, x2x3 }`, each
  `HalfFactors { k_r, k_x }`, which gives each half's pair `(k_R R%, k_X
  X%)` on the nameplate's base and the half-to-half pair from the
  nameplate relation `Z_ab = 2 (Z_Ha + Z_Hb) - 4 Z_full` (taps: the low
  test tap for both halves), so the series halves reproduce `Z_full`.
  `None` is refused (`MissingInput { input: "half_winding_impedance" }`).
  No factor, range end or default is chosen here.
- Every `NetworkReport` whose network holds a coupled unit names
  `COUPLED_UNIT_PREDICATE`
  (`coupled_unit.r_at_stated_reference_temperature`) among its domain
  predicates: each pair's resistance holds at its test base's reference
  temperature, echoed and never corrected.
- Gauge islands: a galvanic component that holds no known voltage but that
  windings link (directly or through other such components) to one that
  does is solved with its first node by name held at 0 V. Its row of KCL
  is the sum of its other rows, so every voltage difference inside it and
  every current is exact; its node voltages are relative to that gauge
  node, and `NetworkReport::gauge_islands` lists each island as
  `GaugeIsland { gauge, nodes }` (`AssembledNetwork::gauge_islands()`
  too). `solve_constraint_stamped` holds the same node. The public
  `thevenin` refuses a terminal in an island, `x_over_r` and
  `peak_equivalent_xr` refuse a driving point to the reference in one or
  across an island's boundary, and `fault` refuses a branch across a
  boundary (`IslandCommonMode { node, gauge }`); a driving point or fault
  branch between two nodes of one island is computed. A current source
  across a boundary is refused at assembly (`IslandCommonMode`), since
  nothing returns its current. A component linked to nothing energized,
  not even magnetically, is solved the same way (FE B-W1-ACNET-13, the
  plan's `floating_gauge{island}`; it was the `FloatingIsland` refusal
  before): `GaugeIsland::link` is `IslandLink::Isolated` (`Windings` for
  one that windings link), every refusal above guards it alike. With no
  source inside it, every voltage and current in it is exactly zero. A
  report with an island of either link names `FLOATING_GAUGE_PREDICATE`
  (`topology.floating_island_gauge_fixed`) in place of
  `topology.no_floating_island`. The nonlinear trace from no load
  refuses an isolated island of the no-load network that a ZIP load joins
  to a node outside it (`Unsupported`), since that island has no state at
  load factor 0.
- `InductionMotor { lines, stator_ohm, magnetizing_ohm, rotor_ohm, slip }`
  (FE B-W1-ACNET-04C, plan §6.3.1), stamped by `ElementKind::InductionMotor`:
  a three-phase motor as its exact per-phase circuit at a stated slip,
  `Z(s) = Z_stator + Z_m || (R_2 / s + j X_2)`. The slip is from -1 to 1 but
  not 0; below 0 the rotor turns faster than its field and generates. The
  negative-sequence field
  meets the rotor at slip `2 - s`, so `Z_1 = Z(s)` and `Z_2 = Z(2 - s)`, and
  with no neutral lead there is no zero sequence. Between the lines the
  admittance is circulant and, unless `s = 1`, not symmetric, so
  a solve with one reports `Symmetry::Nonsymmetric`, which is not an error.
  - `lines` are in the motor's own rotation: a supply turning the other way
    is all negative sequence to it.
  - `operation(id, report)` gives both sequence impedances and the line
    currents' components, the rotor loss of each sequence
    (`3 |I_2|^2 R_2`), and `converted_w`, `(1 - s)` of the positive less the
    negative sequence's air-gap power.
  - It is linear, and the network's own solve, Thevenin and nonlinear paths
    take it. `FactoredNetwork::fault` and `x_over_r` refuse it, because a
    running motor feeds a fault and this circuit would not show it;
    `prepare_fault` replaces it (below).
  - `fault_impedance_ohm()` is `Z_stator + Z_m || j X_2`: the circuit while
    the rotor flux has not changed yet.
- `carry_shaft_loads(spec, &ShaftLoadControls { motors, power_tol_w,
  max_solves, solve }, cx) -> ShaftLoadReport` (FE fe-ld65) finds the slip of
  each named `InductionMotor` from the power it converts, `ShaftLoad {
  element, converted_w }`: shaft load plus friction and windage, constant at
  any speed. The slip those motors state is not used; any other motor keeps
  its own.
  - Every motor starts next to synchronous speed. Each round solves the
    network and gives each motor the smallest slip that converts its load at
    the sequence voltages found. The search is on the near side of the
    largest power, so the larger slip that converts the same power beyond it
    is never the answer.
  - It ends when every converted power, read from the solved network, is
    within `power_tol_w` of its load. The report holds each `slip` and
    `converted_w`, `solves`, the network at those slips and its steady state.
  - A load no slip converts is `ShaftLoadCause::BeyondLargestPower`, with the
    most the motor converts at the last voltages found. The search ends at
    the slip of the largest power on a balanced supply; with a negative
    sequence the largest power is at a slightly larger slip, and a load
    between the two is reported as beyond it.
  - It does not say that a motor starts, recovers after a dip or runs stably.
- `hold_voltage(spec, &RegulatedGenerator { id, lines [3], neutral, set_line_v,
  rated_line_v, z2_ohm, z0_ohm, capability }, &VoltageHoldControls {
  voltage_tol_v, max_solves, solve, shaft_loads }, cx) -> VoltageHoldReport` (FE
  B-W2-GEN.1): the steady state of a network whose one source is a
  three-phase four-wire generator with a voltage regulator. Its
  positive-sequence terminal voltage is at the set value, phase a at angle
  zero, and `V2 = -Z2 I2`, `V0 = -Z0 I0`.
  - `RegulatedGenerator::elements()` gives the elements the network holds: a
    `SequenceSource` with `Z2` for its `Z1`. With the EMF solved for, that
    impedance does not change the terminals; it keeps the network reciprocal.
    The EMF found is not the machine's internal voltage.
  - Each round multiplies the EMF by `set / V1`. A linear network takes two
    solves. The first EMF is above the set voltage by the drop of the full
    derated current.
  - `GeneratorCapability { apparent_va, power_w }` is the datasheet's, derated
    for the site by the caller. The first limits the largest line current,
    `apparent_va / (sqrt(3) rated_line_v)`; the second the active power.
    Nothing here derates. Above either one the limit is active and no
    voltage is reported.
  - `shaft_loads` finds the slips of motors that state a power, as
    `carry_shaft_loads`, with the voltage held at every set of slips.
  - It does not say what the machine does in a motor start, a fault, a dip or
    a recovery, at a harmonic, or beside another source.
- `start_motors(spec, &RegulatedGenerator, &WoundFieldMachine, &MotorStartStudy {
  starting, watched, reactance, hold }, cx) -> MotorStartReport` (FE
  B-W2-GEN.3): the voltage while the motors in `starting` stand still at slip 1.
  - The state before is `hold_voltage` without them. Its EMF `V1 + j X I1` stays
    behind `X`, which is `X'd` or `X''d`. `V2 = -Z2 I2` and `V0 = -Z0 I0`. Motors
    that ran keep their slips.
  - `step_va` is what the starting motors take at standstill and the machine's
    rated voltage. With the datasheet's `dip_curve` the terminals are at the
    curve's dip for that step when it is deeper; `basis` says which governs.
  - `dips` has the voltage before and during at each starting motor (positive
    sequence, line to neutral) and at each watched motor or load.
- `run_dynamics(spec, &RmsDynamics { motors, generator, regulators, disconnected,
  events, watched, state_of_charge, controls }, cx) -> DynamicsReport` (FE
  B-W2-ACNET-RMS.3, plan §6.11 FS-K9): the course of shaft speeds, one generator
  set and regulator taps, with the network solved at every moment.
  - The start is declared: each motor at its element's slip, the taps of the
    elements, `disconnected` left out, and the generator in the steady state that
    holds its set voltage. A static stall bracket is no start.
  - `events` connect or disconnect an element or give a source another EMF, by
    rising time. A motor starts by being connected; a disconnected one coasts.
  - A motor's torque is `p / w_field (P_2+ / s - P_2- / (2 - s))` from its element's
    own rotor losses. `w_field` follows the generator's speed, and the network's
    reactances do not.
  - The generator's EMF is corrected until the network's current is the one the
    rotor's states give at the terminal voltage, within `emf_tol_v`.
  - `fs_time::rk45_adaptive_controlled` integrates with an error per step below
    `tolerance` of each state's rated value. Samples, events and taps fall on step
    ends. A relay reads the voltage of the last sample.
  - An event or a tap has a sample before and one after it, at the same time.
    `dips` and `generator_dip` are the lowest of the samples.
  - A state that leaves its model's range ends the run as
    `DynamicsEnd::LeftDomain`. A network without a solution is the refusal
    `DynamicsStopped`, which holds the solver's own error and no label.
  - `state_of_charge` is recorded and changes nothing.
- `assess_stability(spec, &RmsDynamics, &StabilityControls { initial,
  settled_over_s, settled_within }, cx) -> StabilityAssessment` (FE
  B-W2-ACNET-RMS.4, plan §6.11): one `run_dynamics` from a declared start, and
  where it went. No other function here says anything about dynamic stability.
  - `InitialState::Equilibrium` finds the slips at which every connected motor's
    torque is its load's, by Newton's method from the slips the elements state,
    within `tolerance` rated speeds per second. It needs an event. One that lies
    beyond a motor's largest torque, where more slip gives less torque than the
    load asks, is refused. `Carried` takes the slips as they are.
  - `Settles { to_equilibrium }`: over the last `settled_over_s`, after the last
    event and longer than every tap delay, no tap moved and every state of what
    is connected stayed within `settled_within` of its rated value.
  - `LeavesDomain { variable, element, time_s, value }`: a state left its model's
    range, or a connected motor rests under its load from `time_s` to the horizon
    (`STALLED`). One that rests and starts again has not stalled.
  - `DoesNotSettle { state_at_horizon }` otherwise.
  - A network without a solution stays the refusal of `run_dynamics`. An answer is
    about this start and these events alone.
- `share_load(spec, &[ParallelGenerator { generator, droop: Option<Droop {
  no_load_hz, hz_per_w, v_per_var }> }], &LoadShareControls { voltage_tol_v,
  frequency_tol_hz, max_iterations, solve, shaft_loads }, cx) -> LoadShareReport`
  (FE B-W2-GEN.2): the steady state of two to `MAX_PARALLEL_GENERATORS` (8)
  regulated generators and no other source. One frequency
  `no_load_hz - hz_per_w P` holds for all, and each machine's positive-sequence
  voltage between lines is `set_line_v - v_per_var Q`. `P` and `Q` are out of its
  terminals, three phases together.
  - `V2 = -Z2 I2` and `V0 = -Z0 I0` hold for each machine, so an unbalanced
    current splits by impedance and not by droop.
  - Newton on the EMFs and the frequency, from every EMF at its set voltage, with
    a halved step while the largest difference does not fall. Motors that state a
    power carry it. The first machine's phase a is at angle zero.
  - The network's reactances stay those of its own frequency.
- `generator_fault(&PreparedFault, &RegulatedGenerator, &WoundFieldMachine,
  &GeneratorFaultStudy { branches, field, voltage_tol_v }, cx) ->
  GeneratorFaultReport` (FE B-W2-GEN.2): the current a wound-field generator
  feeds into a fault, over time. The machine is the datasheet model of fs-phs.
  - At once it is `E'' = V1 + j X''d I1` behind `X''d`; between the two decays
    `E'` behind `X'd`; at last the field voltage the excitation keeps up behind
    `Xd`. `V2 = -Z2 I2` and `V0 = -Z0 I0` throughout. Each state records its EMF
    and reactance, and the last one its `SustainedBasis`: `PrefaultField`,
    `DatasheetCurrent`, `RegulatedVoltage` or `ShuntCollapse`.
  - `FaultField::Held` is the classical decrement. With `FaultField::Excited` a
    PMG or AREP machine sustains the datasheet's current for its time, and
    `GeneratorFaultReport::current` gives `None` after it. A shunt machine
    collapses at a bolted fault at its terminals; elsewhere it needs
    `shunt_ceiling_v`.
  - `GeneratorDecrement::weights(t)` are the shares of the first and last state
    in every phasor at `t`. They follow the rotor's state equation with the
    terminal voltage the network gives, so `T''d` and `T'd` themselves apply
    only at the terminals.
  - In `FaultRegime::FirstCycle` motors may feed the fault too, and only the
    first state is given.
- `solve_island(spec, &GridFormingInverter { id, system, lines, neutral,
  line_to_neutral_v, continuous_a, surge, dc }, &IslandControls { duration_s,
  solve, shaft_loads }, cx) -> IslandSolution` (FE B-W2-PV.2): the steady state of
  a network that one inverter carries. Each of its lines is an ideal source to
  the neutral (`GridFormingInverter::elements()`).
  - The limit is the largest datasheet current that lasts at least as long as
    the demand: `continuous_a`, or a `SurgeFigure { current_a, duration_s }`.
    A line current above it is `SourceCurrentLimitExceeded { element, demand_a,
    limit, duration_s }`: a finding with no voltage. The current is never cut to
    fit and no dip is given.
  - `dc: DcSupply { available_w, efficiency }` is the array's or battery's
    power. More active power than it has is `SourcePowerExceeded`.
  - Grid-following inverters may stand in the island. Another source of voltage
    or current may not.
- `GridFollowingInverter { id, pos, neg, setpoint_va, current_limit_a, dc }`
  (FE B-W2-PV.2): `element()` is a `CurrentLimitedSource` whose active power is
  the smaller of the setpoint's and the DC side's, and `state(&NetworkReport)`
  says which of the two limits holds it in a solution.
- `inject_harmonics(spec, fundamental, &HarmonicStudy { spectra, passive,
  background, domain }, element_at, cx) -> HarmonicReport` (FE B-W1-HARM-01,
  FS-K8a, plan §6.10 tier H0) solves the harmonic currents of the network
  whose steady state is `fundamental`.
  - A `HarmonicSpectrum` makes its load (a ZIP load, an impedance or a current
    source) a prescribed current from its first terminal to its second at each
    stated order. Magnitudes are `per_fundamental`, `per_total_rms`,
    `per_rated` or amperes. Angles are from the fundamental of the voltage
    across the load's own terminals or of its own current (`AngleReference`,
    `fundamental_voltage` or `fundamental_current`): with `theta` that angle,
    the load draws `I_h exp(j (h theta + theta_h))`.
  - Every ZIP load and current source is named, in `spectra` (an empty
    spectrum draws no harmonic current) or, for a ZIP load, in `passive`,
    which scales the impedance of its operating point as `R + j X` in series
    or in parallel.
  - At order `h`, `element_at_order` holds resistances and scales reactances;
    `element_at` may give an element's own value at the frequency instead.
    EMFs are zero but for a stated `BackgroundVoltage`. A motor of slip `s` is
    the same element at slip `1 - (1 - s) / h`, which gives its backward field
    `1 + (1 - s) / h`.
  - Each result is a `HarmonicQuantity`: a phasor when every contribution's
    angle is known, else the bound `|sum_known H I| + sum_unknown |H| |I|` over
    the network's own transfer gains `H`, the largest value over independent
    unknown angles. An angle without a reference and any angle of an order that
    is not whole are unknown. The plain sum of injected magnitudes is never
    reported.
  - `orders` has every element's terminal currents, `totals` its RMS over the
    fundamental and every order and, for a series branch without shunt or
    resistive coupling, `sum_h |I_h|^2 R(h)` of each conductor, and `loads` the
    harmonic voltages, distortion and driving-point impedance at each load that
    injects.
  - The domain is checked on the solved network: no peak of the impedance an
    injecting load sees within `band_orders` of an order it injects, at
    `band_samples` frequencies, and its harmonic voltages within the two
    limits. Outside it nothing is reported.
  - `inject_harmonics_with_losses(.., element_at, loss_at, cx)` also takes the
    losses of a series branch whose conductors heat in each other's current
    (`LossAt`; `SegmentImpedance::conductor_loss_forms()` of a line with the
    proximity effect). `heating_w` is then their sum over the fundamental and
    every order: exact where the angles of an order are known, else an upper
    bound for it.
- Step voltage regulators (FE B-W1-ACNET-10, plan §6.3.1 "Regulated
  two-ports"):
  - `ElementKind::StepRegulator(StepRegulator { source, load, common,
    ratio_per_step, tap, z_ohm })` is an autotransformer at a stated tap:
    `V_load - V_common = a (V_source - V_common) - z I_out` and
    `I_in = a I_out`, with `a = 1 + tap ratio_per_step`. It is linear and
    symmetric, and its three terminals are one galvanic block. Fault,
    Thevenin, X/R and both peak studies take it at that tap. `common` may be
    a neutral or, for an open or closed delta, another phase.
  - `settle_regulators(spec, &RegulationControls { regulators,
    max_tap_changes, solve }, cx) -> RegulationReport` finds the taps. Each
    `RegulatorControl { element, tap_min, tap_max, setpoint_v, bandwidth_v,
    line_drop_ohm }` holds `|V_load - V_common - line_drop_ohm I_out|` within
    `bandwidth_v / 2` of `setpoint_v`. Nothing is defaulted.
  - From the taps the elements state, the regulator farthest outside its band
    (in bandwidths, then by id) moves one tap toward it, and the network is
    solved again, until each is in its band or at the limit that stops it.
    A regulator inside its band stays, so the tap reached can depend on the
    one it starts from.
  - The report gives each regulator's `tap_start`, `tap`, `ratio`, `position`
    (`Within`, `AtMinimum`, `AtMaximum`), `relay_v`, `regulated_v` and
    `in_band`; the network at those taps, for any later study; and its steady
    state.
  - Taps that return to a set they left are refused as
    `RegulatorCause::Hunting`, naming each regulator that moves and between
    which taps; so is running out of `max_tap_changes`.

- `search_steady_states(spec, search, controls, shaft)` (FE fe-o2mj): the distinct
  steady states Newton reaches from the linear solve and from the linear
  solves with each named ZIP load in turn stamped `START_SCALE` (100) times
  heavier and lighter, `2 n + 1` starts for `n <= MAX_STATE_SEARCH_LOADS` (32)
  loads. Three constant-power loads on one floating point have two states, the
  roots of `sum conj(S_i / (E_i - s)) = 0`; `solve_nonlinear` and
  `trace_load_family` each return one. Two results are one state when no
  node's voltage differs by more than `distinct_voltage_v`, the caller's.
  `unsolved` lists each start that reached no reportable state, with its
  refusal: `ConstantPowerBelowMinimumVoltage` there means a state exists
  outside that load's model. With `shaft`, `spec` is a network that
  `carry_shaft_loads` settled, and each state's motors are given the slips that
  carry their loads at its own voltages; a state in which one cannot is
  `unsolved` with `ShaftLoadNotCarried`. It does not show that there are no other states,
  which one occurs, or that any is dynamically stable.
- `solve_stall_states(spec, motors, controls)` (FE B-W1-ACNET-04C, plan
  §6.3.1): the self-consistent stall states of a network whose motors stall
  below one voltage and run again only at a higher one. A `StallModel` names
  the ZIP load that is the motor while it runs and gives `stall_below_v`,
  `reaccelerate_at_v` and the `locked_rotor_ohm` that replaces the load, under
  its own id, while it is stalled. A stalled set is self-consistent when every
  stalled motor is below its reacceleration voltage and every running one is
  at or above its stall voltage, in the nonlinear steady state of the network
  with that set stalled.
  - `StallPath::Bracket`: from every motor stalled, releasing those that reach
    their reacceleration voltage, and from every motor running, stalling those
    below their stall voltage. Where a stall raises no terminal voltage, every
    self-consistent set lies between the two ends, and the sets between them
    are enumerated over the motors on which they differ.
  - The bracket is used only when the network has no capacitance and no
    current-limited source, and no stall raised the terminal voltage of a
    motor or ZIP load along either iteration, or for any motor stalled alone
    or released alone. The last two are needed: two like motors on opposite
    legs of a shared neutral stay balanced along both iterations, while one
    stalled alone raises the other's voltage and holds itself up.
  - `StallPath::JointEnumeration { because }` otherwise: every set of the
    motors, up to `enumeration_cap` of them (at most
    `MAX_STALL_ENUMERATION`, 10), with `because` naming the condition that
    failed.
  - `enumeration_closed` is false when the cap was reached or a candidate had
    no computed steady state; each of those is in `unsolved` with its refusal.
    `least_stalled` and `most_stalled` index the states whose stalled set lies
    in, or holds, every other's, where there is one.
  - `StallControls::trace` (FE B-W1-STUDY-05) follows every candidate up from
    no load with `trace_load_family` instead of solving it from a linear start.
    Each state is then on the upper-voltage branch of its own load family, with
    `BranchId::UpperVoltageContinuation`. A candidate whose family folds first is
    in `unsolved` with `FoldBeforeDemand`.
  - `cascade` (the plan's `stall_cascade_indicated`) lists each motor at or
    above its stall voltage with every motor running, and below it with the
    others of a returned state stalled and itself still running. A motor whose
    comparison needs a state that was not solved is in `cascade_not_computed`.

- `island_report(spec, prefault)` (FE B-W1-ACNET-05, plan §6.3.1 "Islanded
  solves"): what a network's switching leaves behind. An open conductor is
  an open `Switch` or an absent element; the solve needs nothing more.
  - `de_energized`: each node set that no source reaches, conductively or
    through any declared element's coupling (a mutual term, a winding). With
    the reference held at 0 V the network's equations separate into one
    block per coupled set, so such a set's voltages and currents are exactly
    zero. `COUPLING_INCLUDED` and `COUPLING_EXCLUDED` state what that zero
    covers and does not. A set names its gauge nodes, and the open switches
    between it and the rest. A set reached only by a mutual term is not
    de-energized: its induced voltage is solved.
  - `StoredEnergy` is of a de-energized set's capacitors: an impedance or an
    uncoupled `Series` conductor of negative reactance (the net series
    reactance as one capacitor) and a `Series` element's `shunt_half`
    susceptance. Conductors that an element does not couple are apart: each
    counts in the set it is in, and so do conductors that have only one tied
    to the reference in common (the phases of a cable with a bonded screen).
    `prefault` is the caller's
    solve of the same nodes before the switching; the energy is the largest
    the set held at one instant of that steady cycle,
    `(v^H C v + |v^T C v|) / 2` for RMS phasors `v`. It is no upper bound on
    what stayed behind: poles clear at successive current zeros, which leaves
    twice as much in an ungrounded three-phase bank. Without `prefault` it is
    `NotComputed { missing_input: "prefault_state" }`, and so it is for a
    capacitor with no voltage across it there (up to 1e-9 of the network's
    highest; the coupled conductors of one element are judged together): in a
    dead set or on an open end, a steady state says nothing of the direct
    voltage a still earlier one left. One that a closed switch shorted held
    none, but the voltages do not tell it from those. No capacitor is
    ever called uncharged. A ZIP load of negative vars states no capacitance,
    and none is worked out for conductors coupled by reactances that are not
    of coils alone or by indefinite susceptances:
    `NotComputed { missing_input: "element_capacitance" }`. The energy is of
    the stated capacitances: a detuning coil in the same impedance leaves
    only the net reactance stated, and the capacitor held more (7.5 % more
    at 7 % detuning). It is never reported as discharged.
  - `ungrounded`: each energized gauge island (the plan's
    `ungrounded_subnetwork{island, likely_cause}`), a finding beside the
    gauge-fixed solve. Its cause is `OpenSwitch` (open switches between it
    and other nodes) or else `NoBond` (the sources and coupled units that
    feed it). A declared path to the reference, however high its impedance,
    is an earth reference: the island is gone, and quantities against the
    reference are computed.
- Rank loss (FE B-W1-ACNET-13, plan §6.3.1 step 3): after
  canonicalization and gauge fixing, the nodal matrix (`solve`, `factor`,
  `solve_constraint_stamped`) or a fault's `Z_F + A^T Z_bus A` that is
  singular is refused as `NumericalRankLoss(RankLoss)` or
  `FaultRankLoss(RankLoss)`. Singular means a pivot exactly zero
  (`ConditionMethod::ExactZeroPivot`, `condition_estimate` infinite) or a
  1-norm condition estimate above `CONDITION_LIMIT` = 2^53, the
  reciprocal of the unit roundoff (`ConditionMethod::HagerHigham1Norm`:
  Higham's estimate on the matrix's own LU factor, fs-la
  `LuComplex::condition_1`, a lower bound on κ₁; LAPACK xGESVX's
  singular-to-working-precision test). The matrix is not equilibrated
  first, so rows whose scales differ by about 2^53 are refused too.
  `RankLoss::terminals` are the nodes (for a fault, its branches'
  terminals) on which the near-null vector carries at least 1e-6 of its
  largest magnitude. That vector comes from three steps of inverse
  iteration on the factor, or on the factor of the matrix shifted by
  `u·‖A‖₁` when a pivot was exactly zero.
  `lossless_resonance_suspected` holds when no part dissipates in that
  mode: the parts are each element's stamp (`Re uᴴYu`), or each fault
  impedance and the network the fault sees. Their summed |Re| must be at
  most 1e-9 of their summed magnitude. Parts are taken one by one, so a
  negative resistance cancelling a positive one is not read as lossless.
  The estimate is computed on every factor, a few extra solves; it changes
  no solution bit.
- `assemble(&NetworkSpec) -> Result<AssembledNetwork, AcNetError>`: the
  validated, merged, reduced nodal system (`matrix()`, `rhs()`,
  `unknowns()`, `unknown_nodes(u)`), exposed for conformance inspection.
- `solve(&NetworkSpec, &Cx) -> Result<NetworkReport, AcNetError>`: the
  node-merging solve (model `linear-phasor-nodal-v1`). `NetworkReport`
  carries node voltages, `ElementResult`s (`ElementCurrents::Computed`
  currents INTO the element per terminal, or `Indeterminate(reason)`),
  `power_absorbed = sum_t V_t conj(I_t)` (P + jQ, Q > 0 inductive),
  `Residuals` (KCL, power balance), checked `Symmetry`, `merged_groups`,
  `unknowns`, `BackendKind::DenseLu`, an evidence `Color` and a
  `ResultDomain` (model, checked predicates, separate uncertainty
  components).
- `solve_constraint_stamped(&NetworkSpec, &Cx)`: the same network with
  nothing merged (B-W1-ACNET-02 slice 1, model `linear-phasor-mna-v1`).
  The unknowns are every node voltage but the reference's, plus one current
  per ideal constraint of a spanning forest of the constraint graph, in the
  modified nodal system `[[Y, B], [B^T, 0]] [V; I] = [J; d]` (`d` is a
  source's EMF, zero for a tie). It runs `assemble` first, so it refuses
  exactly what `solve` refuses, plus `TooLarge` when the stamped system
  exceeds `DENSE_N_MAX`.
- `IndeterminateReason`: `IdealLoop` (a tie on a loop of ties),
  `ParallelIdealSources` (an ideal constraint on a loop through an ideal
  source), `BoltedLoop` (a constraint on a loop that holds a bolted fault
  branch) and `FaultAcrossIdealConnection` (a bolted branch whose
  terminals are one node group already).
- `factor(&NetworkSpec, &Cx) -> Result<FactoredNetwork, AcNetError>`
  (B-W1-ACNET-02 slice 2): `assemble` plus the LU factorization, kept.
  `solve` is `factor(spec, cx)?.solve(cx)`.
  - `FactoredNetwork::solve(&Cx)`: the steady state from the stored
    factor, bitwise equal to `solve`, however often it is called.
  - `FactoredNetwork::thevenin(&[String], &Cx) -> Result<TheveninAtBus,
    AcNetError>`: at up to `MAX_CONDUCTORS` terminal nodes (any order,
    the reference allowed), `TheveninAtBus { terminals, v_open, z_ohm }`.
    `v_open` is each terminal's steady-state voltage. `z_ohm` is `k x k`
    row-major: `z_ohm[i*k + j]` is the voltage at terminal `i` per ampere
    injected into terminal `j` and returned through the reference, in the
    dead network (ideal sources shorted, every EMF and current-source
    current zero). One solve with the stored factor per distinct unknown
    group among the terminals.
  - `FactoredNetwork::fault(&[FaultBranch], &Cx) -> Result<FaultReport,
    AcNetError>` (slice 3): up to `MAX_CONDUCTORS` branches
    `FaultBranch { id, from, to, z_ohm }` between declared nodes (either
    may be the reference), bolted when `z_ohm` is exactly zero, applied
    by compensation in incidence form. With `A` the kept branches'
    incidence over the unknown groups (column `e_p - e_q`, a held group's
    entry dropped), `W = Z_bus A` is one solve per column with the stored
    factor, `I_F = (Z_F + A^T W)^-1 (V_pre[p] - V_pre[q])` over full group
    voltages, and `V = V_pre - W I_F`. Bolted branches are canonicalized
    first (Invariants). `FaultReport` gives:
    - `method` `compensation_incidence`, `fault_model`
      `as_declared(fixed_linear)` and `no_claim`;
    - `branches`: each branch's currents into `from` and `to` (KCL's over
      the constraint graph for a bolted one, `Indeterminate` on a loop)
      and absorbed power (zero for a bolted one);
    - `terminals`: each distinct terminal node, in the order first named,
      with `TerminalCurrent` into the fault there: the sum over its
      branches; for a terminal whose branches are on a bolted loop, KCL
      over everything else at the node; at the reference, minus the
      others' sum;
    - `diagnoses`: each dropped bolted branch as `RedundantConstraint
      { branch, terminals, kind }`, `kind` `Loop` or
      `FaultAcrossIdealConnection`;
    - `columns` kept, `branch_law_max_abs` (`|V_from - V_to - Z_F I|` over
      every branch) and `network`, the post-fault `NetworkReport`: every
      voltage and element current (the return-path split among neutral,
      EGC, raceway and bonds), with the fault branches in KCL and the
      power balance. Its model is `linear-phasor-fault-compensation-v1`,
      and its predicates add `fault.fixed_linear_as_declared`.
  - `FactoredNetwork::assembled()`: the system it factored.
  - `factor_with_backend(&NetworkSpec, BackendKind, &Cx)`: `factor` by a
    stated backend (B-W1-ACNET-09). `factor` itself takes `DenseLu` up to
    `DENSE_N_MAX` unknown node groups and `SparseLdlt` above, and so does
    everything built on it. `SparseLdlt` factors the real symmetric embedding
    `[[B, C], [C, -B]]` of `Y = B + iC` with `fs-sparse`'s threshold-pivoted
    `LDL^T`. The order is AMD on the graph of `Y`, each node then expanded to
    an adjacent pair, so the fill is that of eliminating `Y`. Every solve
    takes one step of iterative refinement.
  - `FactoredNetwork::sparse_factor()` and `NetworkReport::sparse_factor`:
    `SparseFactorStats`, the fill, the `1 x 1` and `2 x 2` pivots and the
    delayed ones; `None` on the dense backend. A sparse report's estimator
    has `sparse-ldlt` where the dense one has `dense-lu`.
    `AssembledNetwork::matrix()` is empty for a sparse assembly;
    `sparse_matrix()` is the `SparseMatrix`.
  - Routing (B-W1-ACNET-16): the backend follows the size and the symmetry of
    the assembled matrix alone. A transformer's clock number is gone once its
    bank is turned into coupled units, and windings of every connection
    assemble symmetric.
    `AssembledNetwork::nonreciprocal_elements()` and
    `NetworkReport::nonreciprocal_elements` name the elements whose own stamp
    is not symmetric (`InductionMotor` at a slip other than 1, a `Series` with
    a nonsymmetric `Z`, such as a complex-ratio equivalent), and
    `SparseNonsymmetric` repeats them. They choose no backend: one whose
    asymmetry falls on a held node leaves the matrix symmetric.
  - `FactoredNetwork::reuse_for(&NetworkSpec, &Cx) -> Result<&Self,
    AcNetError>` (FE B-W1-ACNET-13 slice 4, GO (f)): this factor, for a
    presented network that assembles to exactly the values it factored.
    The presented network is assembled again (one assembly, never a
    factorization) and compared with the factored assembly, value for
    value (`f64` equality): the frequency, the structure (the nodes, the
    reference, the ties and closed switches, the gauge islands, the
    element ids) and each element's stamped values in id order.
    Declaration order is not a change, since assembly takes the elements
    in id order. Any difference is `FactoredValuesMismatch { change }`,
    with `ValueChange` `Frequency { factored_hz, presented_hz }`,
    `Structure`, or `Element { id }` (the first element whose stamp
    differs: an impedance, a resistance at another temperature, a tap, a
    source's EMF or impedance). Nothing is refactored or updated (no
    Woodbury correction, which is B-W1-ACNET-09 or later, and no
    assembly reuse); a changed network needs a new `factor`. The verb
    always factors its request.
- Fault-model preparation (FE B-W1-ACNET-13 slices 2 and 3, plan §6.3.1
  [R04]): `prepare_fault(&NetworkSpec, &FaultPreparation, &Cx) ->
  Result<PreparedFault, AcNetError>`. The caller declares
  `FaultPreparation { regime, prefault, loads, motors, controls }`:
  - `regime: FaultRegime` (`FirstCycle`, `Interrupting`, `TimeDelayed`,
    `Steady`; `name()` gives `first_cycle` and so on);
  - `prefault: Prefault`: `Solved(NonlinearControls)` is the declared
    network's steady state (`solve_nonlinear` when it holds a ZIP load or
    a current-limited source, `solve` otherwise); `NoLoad` is the network
    with every ZIP load and current-limited source removed, at the
    voltages its other sources' EMFs state;
  - `loads`: each ZIP load that is not a motor, as
    `LoadFaultModel { element, representation }` with
    `LoadRepresentation` `ConstantImpedanceAtPrefault`, `Omitted` or
    `Kept`;
  - `motors`: `MotorFaultModel { element, z_subtransient_ohm }`, the
    element being the ZIP load that is the motor's running load, or an
    `InductionMotor`, whose impedance is per phase;
  - `controls`: each current-limited source's limit, as
    `ControlFaultModel { element, state, justification }` with
    `ControlState` `Frozen` or `Solved` (GO (a)). A current limit acts
    inside every regime, so `Frozen` is refused.

  Every ZIP load, `InductionMotor` and current-limited source takes exactly
  one declaration; nothing is defaulted. An `InductionMotor` is a motor, or
  a load that is `Omitted`. `NoLoad` removes it too.
  `PreparedFault { regime, prefault, prefault_state, elements, network }`
  records, for each declared element in order, a `PreparedElement
  { element, representation, justification }`:
  - a linear element is `AsDeclared` and stamped unchanged (a source is
    its voltage behind impedance, §5.5, in every regime);
  - a constant-impedance load is `ConstantImpedanceAtPrefault { v_pre,
    z_ohm }` with `z_ohm = v_pre / I(v_pre)` from its own law at its
    prefault voltage (under `NoLoad`, the voltage with every load
    removed), stamped as an `Impedance` with the load's id; a load
    drawing nothing there has `z_ohm: None` and is left open (absent);
  - an omitted load is absent; a kept load is stamped as declared;
  - a motor is `Subtransient { v_pre, i_pre, emf, z_ohm }`:
    `i_pre = -I(v_pre)` is the current it delivers out of `a` (zero under
    `NoLoad`), `emf = v_pre + z_ohm i_pre`, stamped as a `TheveninSource`
    from `a` to `b` with the load's id. The prepared network therefore
    holds the prefault state at the motor's terminals;
  - an `InductionMotor` is `SubtransientMotor { v_pre, i_pre, emf, z_ohm,
    star, sources }`: the same in each phase, `v_pre` from its line to the
    mean of the three, as `TheveninSource`s `<id>.a`, `<id>.b` and `<id>.c`
    from its lines to an added node `<id>.star`. Both sequences meet
    `z_ohm`; nothing else joins the star node, so there is no zero
    sequence. A name already in use is refused (`BadFaultPreparation`);
  - a current-limited source is `CurrentLimited { v_pre, i_pre,
    limit_active_at_prefault, state, declared_justification }`, stamped
    as declared: `i_pre` is the current it delivers out of `pos` (zero,
    and the limit inactive, under `NoLoad`, which removed it), and the
    limit is active at prefault when `|s_va| / |v_pre| > i_limit_a`.

  `PreparedFault::nonlinear_elements()` lists the kept loads and the
  current-limited sources, and `PreparedFault::factor(&Cx)` is `factor`
  of the prepared network, from which `FactoredNetwork::fault` computes
  one-shot compensation. It refuses a network with any of them
  (`OutsideCompensationDomain`): compensation is exact only on a fixed
  linear network.
- The nonlinear fault solve (FE B-W1-ACNET-13 slice 3, GO (c)):
  `PreparedFault::solve_fault(&[FaultBranch], &NonlinearControls, &Cx) ->
  Result<NonlinearFaultReport, AcNetError>` inserts each branch (at most
  `MAX_CONDUCTORS`) into the prepared network as an element with its id,
  an `Impedance` or, when `z_ohm` is exactly zero, an `IdealConnection`,
  and solves the faulted steady state with `solve_nonlinear` under the
  controls. It is exact for every element of the prepared network, linear
  or not, to the stated tolerances, and is never reported as one-shot
  compensation. On a linear prepared network it equals compensation.
  `NonlinearFaultReport` holds:
  - `method`: `NONLINEAR_FAULT_METHOD`,
    `nonlinear_fault(direct_insertion; fixed_point_anderson,
    newton_armijo)`; `regime`; and `no_claim`:
    `NONLINEAR_FAULT_NO_CLAIM`, which states the current-limited source's
    domain (constant-PQ, proportional limiting; not an inverter response
    envelope, and never the current available to operate a protective
    device) and that dynamic stability is not assessed;
  - `branches`: each fault branch as an `ElementResult`, in the order
    given;
  - `limits`: each current-limited source's `LimitState { element,
    voltage, current, unlimited_a, limit_a, active }` in declaration
    order: `current` is delivered out of `pos`, `unlimited_a = |s_va| /
    |V|`, and `active` is `unlimited_a > limit_a`;
  - `steady_state`: the `NonlinearReport`, with the stage and the
    fixed-point and Newton iteration counts that reached it.
- `line` (FS-K3 kernels), SI units throughout:
  - `RoundSegment { axis: Filament { start, end }, radius_m }`: a straight
    round conductor; positive current flows from `start` to `end`.
  - `partial_self_inductance(length_m, radius_m)`,
    `partial_mutual_inductance(&a, &b)` and
    `partial_inductance_matrix(&[RoundSegment])` [H]: Neumann's formula for
    straight parallel filaments at the geometric mean distance of the two
    current sheets. That is the axis distance for side-by-side conductors
    (`d >= r_a + r_b`), and `max(r_a, r_b)` for a conductor with itself and
    for coaxial pieces. Perpendicular segments have zero mutual inductance.
  - `internal_impedance_per_metre(radius_m, resistivity_ohm_m, frequency_hz)`
    [ohm/m]: `R_dc / F(a sqrt(w mu0 / rho))`, with `F` from
    `fs_phs::zwikker_kosten_f` (the exact Bessel solution of a round solid
    conductor, certified for arguments in `[1e-6, 1e6]`).
  - `series_impedance_matrix(&segments, &resistivity_ohm_m, frequency_hz)`
    [ohm]: `j w L + diag(l_i Z_int,i)`, row-major, ready for `Series`.
  - `MU_0_H_PER_M` is the classical `4 pi x 1e-7`.
  - `segment_impedance(&[BundleConductor], length_m, frequency_hz)`: one
    straight segment of a bundle. Each `BundleConductor` has a
    cross-section `position_m`, an outer metal `radius_m`, the
    `resistivity_ohm_m` the caller resolved from its card at the operating
    temperature, and an optional `Stranding { area_eff_m2, gmr_factor }`.
    The result is a `SegmentImpedance` with:
    - the `k x k` `z_ohm`;
    - each conductor's `r_dc_ohm`: `rho l / (pi r^2)` when solid, and
      `rho l / A_eff` when stranded;
    - the stranding each conductor was computed with;
    - `per_metre()`;
    - `series_element(id, from, to)`, which gives one coupled `Series`
      element with no shunt.
    A route is stamped as one segment per maximal straight run.
  - A solid conductor gets the exact Bessel internal impedance. A
    stranded conductor gets:
    - its self term at the GMR `k r`, which holds the low-frequency
      internal inductance;
    - the skin-effect resistance of the equal-area solid conductor.
    The frequency dependence of the stranded conductor's internal
    inductance is not modelled.
  - Arrangement helpers. They give positions only; there is no default
    arrangement, and twisting (lay) is not modelled.
    - `touching_pitch(d, t) = d + 2t`;
    - `flat_positions(n, s)`;
    - `triplexed_positions(s)`: an equilateral triangle;
    - `cradled_positions(s, D)`: three conductors on the bottom of a
      round raceway, touching the wall and each other. It is refused
      when `D < s (1 + 2/sqrt 3)`.
  - `bundle_current_imbalance(&currents)`: `|sum i_k| / max |i_k|` over one
    segment's conductor currents. It is 0 when the bundle closes, and
    `None` when every current is zero or any is non-finite.
  - `segment_impedance_with(&[BundleConductor], length_m, frequency_hz,
    ProximityModel)`: the same with a stated proximity model.
    `segment_impedance` is `NotModelled`. `Multipole` adds the reaction of
    straight, parallel, round conductors on each other:
    - every conductor's field in orders `n >= 1`, answered by
      `I_(n+1)(x) / I_(n-1)(x)`, `x = a sqrt(j w mu0 / rho)`, solved together
      for the whole bundle. The order doubles from 4 until the impedance
      moves by at most `1e-8` of the DC resistances;
    - the skin effect is order zero and does not change;
    - it is computed for infinitely long conductors and added over the
      segment's length;
    - a stranded conductor counts as one round conductor of its outer
      radius and its DC resistance;
    - `proximity_loss_w(&currents)` gives each conductor's loss through it.
      The losses add up to the power that the added impedance takes;
    - refused: an argument `a sqrt(w mu0 / rho)` above 1e3
      (`ProximityOutsideRange`), more than 64 conductors (`TooMany`), and an
      effect that order 64 does not resolve (`ProximityNotResolved`), which
      is bare conductors that touch or nearly touch.
  - Labels, as `(key, value)` in FE's vocabulary.
    `SegmentImpedance::labels()` gives `proximity: not_modelled` and
    `ac_resistance: skin_only`, or `proximity: multipole` and
    `ac_resistance: skin_and_proximity`; and
    `inter_segment_coupling: not_stamped`.
    `internal_inductance_model(i)` gives `bessel_exact` (solid) or
    `gmr_low_frequency` (stranded).
  - `remote_return_bound(id, a, b, R)`: a declared remote return as a
    purely resistive `Impedance`, labelled
    `remote_return_inductance: bound_resistive_only`.
  - `gmd_validity(&currents, tolerance)`: the GMD validity check of one
    solved segment.
    - `Closes` when the imbalance is at most the tolerance.
    - `LeavesBundle` otherwise. A check that needs the loop inductance is
      then `unsupported_configuration(remote_return_inductive_coupling)`
      until B-W2-LINE-REMOTE.
    - `NoCurrent` when every current is zero.
  - `SegmentImpedance::solved_gmd_validity(&currents, largest_voltage_v,
    tolerance)`: the same check of a solve's currents, where currents all at
    or below `idle_current_a(largest_voltage_v)` are `NoCurrent`. That level
    is what `IDLE_CURRENT_ROUNDINGS` = 1024 roundings of the network's
    largest node voltage drive through the segment's own impedance. A solve
    leaves a few of them in a segment without a load, and those currents
    close on nothing.

- `solve_nonlinear(&NetworkSpec, &NonlinearControls, &Cx) ->
  Result<NonlinearReport, AcNetError>` (B-W1-ACNET-04A slices 1 and 2,
  model `nonlinear-phasor-zip-v1`; the estimator names the accepting
  stage: `fs-acnet/fixed-point-anderson-dense-lu-v1` or
  `fs-acnet/newton-armijo-real-dense-lu-v1`).
  - `NonlinearControls { voltage_tol_v, power_tol_va,
    fixed_point_max_iterations, anderson_depth, newton_max_iterations }`:
    all required, no defaults. The tolerances are finite and positive;
    `fixed_point_max_iterations <= MAX_FIXED_POINT_ITERATIONS` (10,000; 0
    skips the stage, so Newton starts from the linear solve);
    `anderson_depth <= MAX_ANDERSON_DEPTH` (8; 0 is the plain fixed
    point); `1 <= newton_max_iterations <= MAX_NEWTON_ITERATIONS` (100).
  - The iteration matrix is the nodal matrix with each ZIP load stamped as
    `y_ref = conj(S0) / v_ref^2`, factored once. The fixed-point map is
    `G(x) = Y^-1 (rhs + b(x))`, where `b` injects `y_ref V - I(V)` at each
    load's `a` terminal and its negative at `b`. It starts from
    `x_0 = Y^-1 rhs`. Anderson mixing (type II) takes real coefficients
    over `R^(2n)`, because a constant-power current conjugates the
    voltage. The coefficients come from modified Gram-Schmidt, which drops
    a dependent column (`1e-10` relative). A non-finite mixed step falls
    back to `G(x)`.
  - An iterate is accepted when both its update is at most
    `voltage_tol_v` and `max |V_g| |F_g(x)|` is at most `power_tol_va`,
    over the unknown groups. `F(x) = Y x - rhs - b(x)` is computed from
    the matrix. The fixed point's update is `max |G(x) - x|`; Newton's is
    its full step `max |dx|`. The reported point is that `x`.
  - Meeting both tolerances is not enough where rounding hides the loads.
    `F(x)` holds each load as `y_ref V` less an injection, so far above
    `v_ref` those terms swamp the load's own current. Three constant-power
    loads on one floating point gave `F = 0` at 1e10 V, where the currents
    miss balance by all 3,300 VA of load. A point is refused
    (`UnresolvedBalance`) when `EPSILON` times the terms of a row of `F`,
    times that group's voltage, exceeds one percent of the loads' power, or
    where a load's squared voltage overflows and its law gives 0 A. One
    function holds the rule for Newton and the continuation's corrector.
  - Newton runs when the fixed point meets the tolerances at no iterate
    within its cap (from its last iterate), and when it settles at a point
    that puts a load with a constant-current or constant-power share below
    its `v_min_v` (from that point: the settle is on the floored
    extension, not the law). Newton evaluates the law itself, unfloored.
    It solves `J dx = -F(x)` in real form (`2n` unknowns, because a
    constant-current or constant-power current is real-linear in the
    voltage, not complex-analytic), with the analytic derivative
    `dI = a dV + b conj(dV)` of each load and a dense `fs-la` LU. The step
    `x + t dx` is taken at the first `t = 1, 1/2, ...` (at most 30
    halvings) where the law is defined and `||F||^2` falls to at most
    `(1 - 2e-4 t)` of its value (Armijo).
  - When Newton fails from the fixed point's last iterate, or accepts a
    point below a load's `v_min_v`, it runs once more from the linear solve
    `x_0`. A point reached that way sets `restarted_from_linear_solve`, and
    `newton_iterations` counts that second run. When the second run is
    refused too, the first refusal is returned unchanged.
  - `NonlinearReport` gives:
    - `network`: the `NetworkReport` at the point. A ZIP load's currents
      and power are its law's there, and the KCL and power balance are
      recomputed from every element's law;
    - `stage` (`FixedPoint` or `Newton`), `fixed_point_iterations` (map
      evaluations, the accepted one included when the fixed point
      accepted) and `newton_iterations` (Jacobian factorizations, the
      accepted one included; 0 when the fixed point accepted);
    - `controls` as given, and the achieved `achieved_voltage_update_v` and
      `achieved_power_mismatch_va`;
    - the separate labels `branch_id: Undetermined` (no continuation
      traced it) and `dynamic_stability: NotAssessed`. A report exists
      only when the tolerances are met at its point (`equilibrium_found`).
  - The predicates replace `elements.linear_single_frequency` with
    `elements.linear_or_zip_single_frequency`, and add
    `nonlinear.update_and_power_mismatch_within_tolerance` and
    `zip.current_and_power_shares_at_or_above_v_min`.

- `trace_load_family(&NetworkSpec, &NonlinearControls,
  &ContinuationControls, &Cx) -> Result<ContinuationOutcome, AcNetError>`
  (B-W1-ACNET-04B slice 1; model `nonlinear-phasor-zip-v1`, estimator
  `fs-acnet/pseudo-arclength-continuation-real-dense-lu-v1`).
  - The family: every ZIP load's law times the load factor `l` (its
    `s_ref_va` times `l`; shares, `v_ref_v` and `v_min_v` unchanged), from
    `l = 0` (the network without its ZIP loads) to `l = 1` (the stated
    network). Every other element is held as stated. Current sources are
    held too: a fixed phasor can inject as well as draw. `LoadFamily
    { scaled_zip_loads, held_current_sources }` names both by id, sorted,
    and `LoadFamily::label()` names only what moved:
    `loads_scaled_from_no_load{zip}` (`{}` without ZIP loads), followed by
    `;held{current_source}` when the network has one.
  - `ContinuationControls { initial_step, min_step, max_step, max_steps,
    nose_load_factor_tol }`: all required, no defaults. The steps are
    finite, positive and `min_step <= initial_step <= max_step`;
    `1 <= max_steps <= MAX_CONTINUATION_STEPS` (10,000); the tolerance is
    finite and in `(0, 1)`. The corrector uses `NonlinearControls`'
    tolerances and `newton_max_iterations`; its fixed-point fields are
    checked and otherwise unused. Invalid values are
    `BadNonlinearControls`, and each continuation reason starts with
    `continuation`.
  - The trace works on `F(x, l) = Y x - rhs - b(x, l)`, where `b` injects
    `y_ref V - l I(V)`. That is the iteration matrix of `solve_nonlinear`,
    and at `l = 1` the residual is that function's, bit for bit. It runs
    in real form, in the dimensionless variables `(x / v_scale, l)`.
    `v_scale` is the largest node-group `|V|` at no load (1 V when every
    one is 0).
  - The no-load member is solved first, by Newton with `l` held at 0.
  - Each step predicts along the unit tangent and corrects by Newton on the
    bordered system `[J_x v_scale, dF/dl; r t^T]`:
    - `J_x` is the analytic Jacobian with each law scaled by `l`;
    - `dF/dl` is the sum of each load's law current, signed by terminal;
    - the last row holds the step's arclength constraint, weighted by `r`,
      the largest absolute entry of `J_x v_scale` at no load. Every row
      then scales alike under both per-unit relations, so the pivot order,
      and with it every bit of the trace, is unchanged by a power-of-two
      transform.
    A corrector accepts an iterate when the update and the power mismatch
    meet the tolerances, as Newton does. A failed corrector halves the
    step, and an accepted step doubles it, up to `max_step`. The tangent
    solves the bordered system with the previous tangent as its last row,
    then is normalized, so its orientation carries over.
  - `ContinuationOutcome::Reached(ContinuationReport { steady_state,
    family, trace })`. An accepted step whose load factor passes 1 while
    its tangent still rises is followed by a landing: Newton with `l`
    held at exactly 1, from the chord between the two points. The landed
    point's tangent must still rise. `steady_state` is a `NonlinearReport`
    with:
    - stage `Continuation`, `newton_iterations` the landing's, and 0
      fixed-point iterations;
    - `branch_id: UpperVoltageContinuation` and `dynamic_stability:
      NotAssessed`;
    - the predicate `continuation.load_factor_rising_from_no_load` added.
  - `ContinuationOutcome::Fold(FoldIndicated)`: an accepted step whose
    tangent's load-factor component is not positive has passed a fold.
    - The step is bisected along its arclength. The nose is located when
      the vertex of the parabola through the bracket's three equally
      spaced points exceeds their largest load factor by at most
      `nose_load_factor_tol` (relative). The branch is a parabola in the
      load factor there, so the nose's voltage is located only to about
      the square root of that distance. On App. B.10 at 1.05 `P_max`,
      `1e-11` gives `7.4e-12` relative in the load factor and `1.6e-4` V.
    - The reported nose is that computed point, with:
      - `nose_load_factor` (below 1);
      - `critical_node`, the unknown group with the largest component of
        the tangent's voltage part (the Jacobian's null vector there);
      - `nose_voltage_v`, its `|V|`;
      - `network`: the family member at the nose, every node's phasor, the
        ZIP loads drawing `nose_load_factor` times their law, with the
        predicate `continuation.family_member_at_nose_load_factor`;
      - the achieved values, `dynamic_stability: NotAssessed`, the family
        and the trace.
    - A fold is an `Ok` outcome, never an error and never
      `NonConvergence`.
    - When a rising bisection point reaches `l >= 1`, the requested level
      lies before the nose, and the trace lands there instead.
  - `TraceStats { accepted_steps, rejected_steps, corrector_iterations,
    bisections, v_scale_v }` reports the work. `corrector_iterations`
    counts every corrector run: the no-load solve, the steps, the
    bisections and the landing.

- Symmetrical components and voltage unbalance (B-W1-ACNET-06 slice 1),
  pure functions on phasors in the crate's convention:
  - `Rotation::{Abc, Acb}`: the caller states the phase rotation (`Abc`:
    `b` lags `a` by 120°); there is no default.
  - `sequence_components([X_a, X_b, X_c], rotation) ->
    SequenceComponents { zero, positive, negative }` for any three
    phasors, voltages or currents. With `a = 1∠120°` (`(-1/2, sqrt(3)/2)`,
    each the nearest binary64), `Abc` gives `X_0 = (X_a + X_b + X_c)/3`,
    `X_1 = (X_a + a X_b + a^2 X_c)/3` and `X_2 = (X_a + a^2 X_b + a X_c)/3`;
    `Acb` exchanges `X_1` and `X_2`.
  - `voltage_unbalance([V_a, V_b, V_c], rotation) -> VoltageUnbalance`
    takes the three line voltages to any common reference and works on
    their line-to-line set `[V_a - V_b, V_b - V_c, V_c - V_a]` only, so the
    reference cancels and no line-to-neutral figure is formed. It reports:
    - `line_to_line_v`, `magnitudes_v` and `average_v`;
    - `max_deviation_ratio`: the largest `| |V_i| - average |` over the
      average (the maximum-deviation definition);
    - `sequences`, the line-to-line set's components (`zero` is zero to
      rounding, since the set closes);
    - `negative_sequence_ratio`: `|V_2| / |V_1|` of the line-to-line set.
    Both definitions come together, as ratios (not percent). Neither is
    compared with any limit: a limit is the caller's data. A
    `negative_sequence_ratio` above 1 means the set turns the other way
    from the stated rotation.
  - Current unbalance has no separate metric.
- X/R at a driving point, both ways (B-W1-ACNET-06 slice 2):
  `x_over_r(spec, &DrivingPoint, cx) -> DrivingPointXr`.
  - `DrivingPoint::ToReference(p)` or `Between(p, q)`. Its impedance
    `z_ohm` comes from the declared network's Thevenin columns: `Z_pp`, or
    `(Z_pp + Z_qq) - (Z_pq + Z_qp)`.
  - `complex_thevenin`: `X_th / R_th` of `z_ohm`, with line shunt
    admittance included (`COMPLEX_THEVENIN_DOMAIN`). When `R_th` is zero,
    or the ratio overflows, it is `Err(ComplexXrUndefined::ZeroResistance)`.
  - `separate_rx`: `SeparateRx { r_sep_ohm, x_sep_ohm, x_over_r,
    shorted_in_r_network, shorted_in_x_network }` from the
    separate-R/separate-X reduction (FE §6.3.1, `SEPARATE_RX_DOMAIN`). The
    two lists name, in sorted id order, the elements whose part was exactly
    zero and so became a short in that reduced network, so the literal
    reading below stays auditable: a caller refuses when an element it did
    not mean to short appears there.
    `R_sep` is the driving-point resistance of the network with every
    element's reactance set to zero, and `X_sep` the driving-point
    reactance with every element's resistance set to zero. Each reduced
    network is built element for element:
    - an impedance keeps `Re z` (or `j Im z`);
    - a series branch keeps its matrix's parts entrywise and drops
      `shunt_half` (excluded, as the domain says);
    - a Thevenin source keeps its EMF and the part of its impedance;
    - an exactly zero part becomes an ideal connection;
    - ideal sources, current sources, ideal connections and switches are
      kept as declared.
    Each reduced network is reduced by the same factor and Thevenin code.
    By the definition, a zeroed element away from the driving point is a
    short in its reduced network. A caller who wants an element left out
    (a static load, say) leaves it out of the network.
  - Where the ratio does not exist it is `Err(SeparateRxUndefined { part,
    cause, culprit })`, FE's `not_computed(separate_rx_undefined{element})`,
    never a fallback:
    - `part` is `Resistance` or `Reactance`, the reduced network that
      gives no value (the resistance network is tried first);
    - `cause`:
      - `ShortedAtDrivingPoint`: its driving-point part is exactly zero;
      - `NotSeparable`: a multi-conductor series branch whose part is
        entirely zero, or whose part matrix is singular;
      - `Refused(e)`: the reduced network was refused, for example a
        zeroed part across an ideal source;
      - `RatioOverflow`;
    - `culprit`: `SplitCulprit::Element(id)` names the first zeroed
      element, in sorted id order, whose declared form restored in that
      reduced network ends a structural failure there (assembly refuses
      it, or the driving point is in a held group or one group). Otherwise
      it is `SplitCulprit::DrivingPoint`: a failure that is not
      structural (a numerical zero or rank loss), several elements
      together, or a driving point already shorted in the declared
      network. `NotSeparable` names its series branch.
  - A ZIP load or a current-limited source makes the declared network
    nonlinear: the call is refused (`NonlinearElement`) before either
    ratio, since its Thevenin network needs fault-model preparation
    (B-W1-ACNET-13): `prepare_fault`'s network, with no load kept and no
    current-limited source, is linear and is taken.
- The equivalent-X/R peak factor `peak_equivalent_xr` (B-W1-ACNET-06
  slice 3):
  - `single_rl_peak_factor(x_over_r) -> Result<f64, PeakFactorUndefined>`
    is `κ(ρ)`, the first-peak factor of a single R–L branch with X/R `ρ`,
    at the worst closing angle and from zero initial current, per unit of
    its steady peak `√2·I_sym`. It is the maximum over `x = ωt > 0` of the
    closing-angle-reduced amplitude
    `√(1 − 2·cos x·e^(−x/ρ) + e^(−2x/ρ))`, reached at the one root `x*`
    in `(φ, φ + π/2)` (`φ = atan ρ`) of `ρ·sin x + cos x = e^(−x/ρ)`. It
    is found by bisection on `u = x − φ` to adjacent doubles (at most 200
    halvings) and returned as `sin(x* − φ) + sin φ·e^(−x*/ρ)`.
    - `κ(0) = 1`, and `1 + e^(−π/ρ) ≤ κ < 2`. The lower bound is the
      half-cycle approximation. In double precision κ rounds to 1 at very
      small X/R (0.01 and below) and to 2 at very large X/R (1e300).
    - It refuses a non-finite ratio (`NonFiniteRatio`) and a negative one
      (`NegativeRatio`: a capacitive driving point, outside the R–L
      model).
  - `peak_equivalent_xr(spec, &DrivingPoint, cx) -> PeakEquivalentXr
    {xr, i_sym_a, label, complex_thevenin, separate_rx}`:
    - `xr` is `x_over_r`'s result, from the same factorization;
    - `i_sym_a` is `|V_open| / |Z|` of a bolted fault at the driving point
      (`V_p − V_q` and `(Z_pp + Z_qq) − (Z_pq + Z_qp)` between two nodes),
      `None` where it is not finite;
    - each of `complex_thevenin` and `separate_rx` (AmberCedar's (e): both
      computed definitions, each labelled) is `PeakFactor {x_over_r,
      factor, peak_a}`, with `peak_a = κ·√2·I_sym`. It is
      `Err(PeakFactorUndefined)` where its X/R is not computed
      (`RatioNotComputed`), the X/R is negative (`NegativeRatio`), or the
      current is not finite (`NoFiniteCurrent`).
  - `label` (one for both factors; it says nothing where no factor is
    computed):
    - `PeakLabel::ExactSingleRl`, `label()` `"exact(single_rl)"`: the
      network is one R–L model with that initialization. Every current in
      it then decays with the one time constant from zero, so `κ` is its
      fault current's first-peak factor. The conditions:
      - no series branch with nonzero line shunt admittance;
      - no current source;
      - every nonzero impedance entry has one X/R: each impedance, each
        Thevenin source's impedance and every entry of a series matrix,
        mutual terms included. For every pair,
        `|X_i·R_j − X_j·R_i| ≤ 1e-12·max(|X_i·R_j|, |X_j·R_i|)`
        (`SINGLE_RL_RATIO_TOLERANCE`, AmberCedar's (d));
      - zero prefault current: every current of every impedance element in
        the declared network's steady state is at most `1e-12·I_sym`
        (`SINGLE_RL_PREFAULT_TOLERANCE`).
    - `PeakLabel::EstimateSingleRlEquivalent(reason)`, `label()`
      `"estimate(single_rl_equivalent)"`: otherwise. `reason` is the first
      condition, in the order above, that fails, naming the first element
      that fails it in sorted id order: `ShuntAdmittance{element}`,
      `CurrentSource{element}`, `SeveralRatios{first, second}` (the first
      failing pair over entries in sorted id order, a matrix's entries in
      row-major order; one series matrix can be named twice), or
      `PrefaultCurrent{element}` (also where a current is not determined).
  - App. B.16 shows it can be 26.6 % low on a network of two ratios, which
    is why it is labelled an estimate there. `peak_multimode` is the peak of
    such a network itself.
- The multimode fault peak `peak_multimode` (B-W1-ACNET-14, FE §6.3.1,
  Counterexample E):
  - `peak_multimode(spec, fault, &MultimodeControls { max_states,
    max_evaluations, relative_gap }, cx) -> MultimodeOutcome`. Nothing is
    defaulted. For a prepared fault, `spec` is `PreparedFault::network`.
  - `Computed(MultimodePeak)` holds a `PeakCurrent` for the current into the
    fault at each of its nodes (`terminals`: the phase conductors' fault
    currents), for each fault branch and for each element's terminals. A
    current the phasor solve leaves `Indeterminate` stays so, with the same
    reason.
  - `CurrentPeak`: `sym_rms_a`, `prefault_rms_a`, `peak_a`, `peak_bound_a`,
    `factor = peak_a / (sqrt(2) sym_rms_a)`, `time_s`, `closing_angle_rad`
    (added to every source's stated phase at closing) and
    `steady_residual_a`. Each current has its own time and angle. The peak
    is over all time from the instant of closing on, that instant included,
    where the current is still the one before the fault.
  - The network is the declared one, in its own steady state until all fault
    branches close at once. Every element is a constant `R` and `L = X/w`,
    mutual terms included. A coupled unit is one branch per winding under
    its ampere-turn balance; its core loss and its magnetizing reactance are
    two branches across their winding. A step regulator is two such windings
    of `1 : a` turns, at its stated tap.
  - The decay rates come from `X v = nu (R + X) v` over the network's loops
    (Cholesky, then `jacobi_eigh`), so that a loop with no inductance needs
    no special case. The closing angle is removed exactly: the largest value
    over it is `sqrt(2) |Z(x)|`.
  - The search over time is branch and bound (`bounded_search{
    time_grid_refined}`). No instantaneous value at any time or angle is
    above `peak_bound_a`, up to `steady_residual_a`. If `max_evaluations`
    runs out, the bound still holds and is wider.
    `CurrentPeak::numerical_relative` is that gap plus the residual.
  - `OutOfRange { element, cause }` is a value, not an error: `NonlinearLoad`,
    `CurrentLimitedSource`, `InductionMotor`, `CurrentSource`,
    `ShuntAdmittance`, `CapacitiveReactance`, `NegativeResistance`,
    `NotReciprocal`, `NotPassive`, or `StateCount { states, limit }` for more
    loops than `max_states` or `admit_jacobi_eigh` allows.

## Invariants

- Ideal connections are exact: merged nodes share one unknown and report
  bitwise-identical voltages. They are never modelled as small resistances.
- Ideal connections, closed switches and ideal sources are the edges of
  one constraint graph over the nodes. KCL fixes an edge's current exactly
  when the edge is a bridge of that graph: it then carries the total that
  the far side draws into ordinary elements, and is reported `Computed`.
  An edge on a loop is `Indeterminate`: `IdealLoop` when the loop holds
  only ties, `ParallelIdealSources` when it holds an ideal source (two
  sources on one group, or a source across the reference group). The
  classification depends on the graph alone, so both solves report the
  same edges as determined.
- A tie's absorbed power is exactly zero (no voltage across it), whether
  its current is determined or not. An ideal source with an indeterminate
  current has no power, and the power balance is not claimed.
- Both solves give the same voltages, currents and powers on the same
  network to rounding (held at `1e-11` relative in conformance).
- Factor identity: a `FactoredNetwork` owns its assembled matrix and the
  factor of exactly those values, and neither can change. Any change to
  the network (impedance, temperature, frequency, tap, switch state,
  source representation) is a new `factor` call, never a reuse of a stale
  factor: `reuse_for` refuses a presented network whose assembled values
  differ (`FactoredValuesMismatch`).
- Thevenin: a terminal in a held group (the reference's, or one an ideal
  source holds) has an exactly zero row and column in `z_ohm`. Terminals
  merged by ideal connections have bitwise-identical rows, columns and
  open-circuit voltages. A reciprocal network gives a symmetric `z_ohm`
  to rounding; a nonreciprocal one need not.
- Fault canonicalization, before any solve: union-find over the node
  groups joins each bolted branch's terminals, with every held group (the
  reference's, each ideal source's) starting as its own class at its held
  voltage. In declared order, a bolted branch whose terminals are one
  group already is `redundant_constraint{fault_across_ideal_connection}`:
  it is dropped everywhere, and the network result is the unfaulted one.
  One whose terminals are one class already, or two held classes whose
  voltages agree (`EMF_REL_TOL`), is `redundant_constraint{loop}`: it is
  dropped from `A`, and the members of its loop are
  `Indeterminate(BoltedLoop)`, never resolved by a tiny impedance. One
  joining held classes whose voltages differ is refused. Every other
  bolted branch, and every impedance branch, is a column of `A`, so `A`'s
  columns are independent. A loop authored pairwise (L1-L2, L2-N, N-L1)
  therefore has the columns, voltages and terminal currents of the one
  three-terminal fault.
- Compensation equals inserting the fault branches as elements (a bolted
  one as an ideal connection) and solving, to rounding, and neither needs
  a symmetric matrix. A fault never changes its factor: faults from one
  factor are bitwise equal to faults from fresh factors.
- An exactly symmetric series `Z` yields an exactly symmetric stamp (the
  inverse is symmetrized), so reciprocal networks assemble to a bitwise
  symmetric matrix. Symmetry is checked from the assembly, never inferred
  from element labels.
- Results are invariant under any reordering of nodes and elements
  (bitwise-identical report).
- Every successful result is `Color::Estimated` with infinite dispersion
  (no spread claim); it is never `Verified`.
- Nonlinear steady state:
  - A ZIP load that is all constant impedance injects exactly zero, so a
    network of them, or one without ZIP loads, is accepted at its first
    map evaluation with an update of exactly zero. Without ZIP loads, its
    voltages, element results and residuals are bitwise those of `solve`.
  - Below `v_min_v`, a fixed-point iterate evaluates the constant-current
    and constant-power shares as the constant admittances they have at
    `v_min_v`. The law is then continuous there and defined at 0 V. A
    reported point never uses that extension: a settle on it goes to
    Newton, which evaluates the law, and an accepted point that puts a
    load with either share nonzero below `v_min_v` is refused.
  - Only a Newton failure is `NonConvergence`; the fixed point alone never
    ends in it. Non-convergence is a refusal, never read as voltage
    collapse or as the absence of an equilibrium.
  - Per-unit homogeneity (plan §6.3.5 O3): under a complete transform of
    either relation by a power of two (every quantity of the
    preconditions table, tolerances included), the result is bitwise the
    mapped one, with the same stage and iteration counts, and a refusal
    names the same load at the mapped voltage. It is tested at `2^±1`
    and `2^±20`, so a threshold stated in absolute volts, amperes, ohms
    or volt-amperes shows as a failure.
- Continuation:
  - `BranchId::UpperVoltageContinuation` comes only from a trace that
    reached `l = 1` from no load with its tangent's load-factor component
    positive at every accepted point and at the landed one. Every
    `solve_nonlinear` result stays `Undetermined`.
  - `fold_indicated` is reported only when the nose comes before the stated
    level, at a `nose_load_factor` below 1. On App. B.10 that means only
    beyond `P_max`.
  - The `v_min_v` check covers every accepted point below the stated
    level, the landed point and the nose. The first of these that puts a
    load with a constant-current or constant-power share below its
    `v_min_v` is refused: the family left the law's declared domain.
  - Per-unit homogeneity holds for the trace too. The continuation
    controls are dimensionless and unchanged by the transform, and the
    tolerances map as for `solve_nonlinear`. Under either relation by a
    power of two:
    - the outcome is the same;
    - `nose_load_factor`, `critical_node` and the trace's counts are
      bitwise equal, and `v_scale_v`, `nose_voltage_v` and every
      reported quantity are bitwise mapped.
    The arclength row's weight `r` is what makes relation 2
    (`Z x s^2`) bitwise: without it, the network rows scale by `1/s`
    while the row does not, and partial pivoting reorders at `2^20`.
- `line`: the partial inductance matrix is exactly symmetric (each pair is
  computed once). Every pair uses the same filament kernel, and Neumann's
  integral is bilinear, so splitting a run into coupled pieces leaves the
  total unchanged to round-off. A segment pair that is neither parallel nor
  perpendicular is refused, never approximated.
- `sequence`: with `a` and `a^2` exact conjugates and `C64`'s products
  sign-symmetric, the functions commute bitwise with:
  - scaling every phasor by a power of two (results scale, ratios stay);
  - multiplying every phasor by `j` or `-1`;
  - conjugating every phasor while flipping the stated rotation (the
    components are conjugated).
  A neutral shift (one phasor added to all three lines) changes
  `voltage_unbalance` only by the rounding of the differences, and not at
  all when they are exact. Relabelling the phases cyclically, or swapping
  two while flipping the rotation, changes the ratios only by rounding.
- `x_over_r` is bitwise invariant under element order and under the
  order of `Between`'s two nodes, and `Between(p, reference)` equals
  `ToReference(p)`. Scaling every impedance by a power of two (and every
  shunt admittance by its inverse) scales `z_ohm`, `R_sep` and `X_sep`
  bitwise and leaves both ratios bitwise unchanged.
- `peak_equivalent_xr` is bitwise invariant under element order. Scaling
  every impedance by `2^k` (shunt admittance by `2^-k`) scales `i_sym_a`
  and both `peak_a` by `2^-k` bitwise, and leaves the factors and the label
  bitwise unchanged. Scaling every EMF by `2^k` scales `i_sym_a` and both
  `peak_a` by `2^k` bitwise, and leaves the rest unchanged.
- `peak_multimode`: `peak_a <= peak_bound_a`; every offset decays or stays
  (no loop gains energy); the result is bitwise invariant under element
  order; its steady state equals the compensation solve's within
  `MULTIMODE_STEADY_TOLERANCE` of the largest current, or it is refused.

## Error model

Every refusal is a typed `AcNetError` variant; no input is approximated or
silently repaired: invalid frequency, convention mismatch (time sign or
amplitude), empty or duplicate names, unknown reference or node, non-finite
values, zero impedance, degenerate elements (self-loops), bad series shape,
singular series impedance, floating (untouched) node, a quantity on a
gauge island (either link) that depends on its common-mode voltage
(`IslandCommonMode`), inconsistent or shorted ideal sources, unsupported
configurations (ideal source not referenced to the reference group), size
caps (`MAX_NODES`, `MAX_ELEMENTS`, `MAX_CONDUCTORS`), more than
`DENSE_N_MAX` unknowns where a dense matrix is needed (a stated `DenseLu`,
`solve_constraint_stamped`, Newton's Jacobian, `trace_load_family`), a sparse
factor past `SPARSE_FACTOR_BYTES_MAX` or its other caps (each `TooLarge`), a
nonsymmetric matrix on the sparse backend (`SparseNonsymmetric`, naming the
worst entry's nodes and the nonsymmetric elements; it is never symmetrized),
numerical rank loss with its `RankLoss` (for example an exactly or
nearly resonant lossless path), non-finite solution, and cancellation. A Thevenin request
naming an undeclared node is `UnknownTerminal`, and one past
`MAX_CONDUCTORS` terminals is `TooLarge`. A fault branch with an empty or
repeated id, an undeclared or coincident terminal, or a non-finite
impedance is refused (`EmptyName`, `DuplicateElement`, `UnknownNode`,
`DegenerateElement`, `NonFinite`), and a fault past `MAX_CONDUCTORS`
branches is `TooLarge`. A bolted branch between held voltages that differ
(across an ideal source, or between two of different EMF) is
`InconsistentIdealSource` naming the branch. `Z_F + A^T Z_bus A`
singular after canonicalization, exactly or to working precision, is
`FaultRankLoss`, never read as a short.

A coupled unit refuses with:
- `BadCoupledUnit { element, reason, windings }`: fewer than two windings,
  an empty or repeated winding id, a winding whose two terminals are one
  node, a non-positive `s_rated_va`, `v_rated_v`, `tap`, `base.s_va` or
  base tap, a pair naming an unknown winding or one winding twice, two
  entries for one pair, a pair with no entry (naming the two windings),
  or a magnetizing branch that names an unknown winding or is negative or
  zero in both parts;
- `LeakageOffTestTap { element, windings, operating, test }`: a pair whose
  windings do not operate at the taps its `%Z` was measured on. No tap
  correction is applied;
- `SingularLeakage { element }`: `Zb` has no inverse (for example every
  pair at zero `%Z`);
- `NonFinite`, `UnknownNode`, `TooLarge` (past `MAX_WINDINGS`), as for
  every element;
- `NonPassiveLeakage { element, part, min_eigenvalue, negative_pairs }`:
  from `solve_nonlinear` and `trace_load_family` only, for a unit whose
  `Re Zb` or `Im Zb` has an eigenvalue below `-LEAKAGE_PSD_REL_TOL *
  max|Zb|`. `part` is the first failing part (resistance first).

`ThreePhaseBank::elements` refuses with `EmptyName { what: "bank" }`,
`NonFinite` or `BadCoupledUnit` (element `id`: a non-positive rating,
line voltage or tap; a clock number above 11; a clock whose parity the
connections cannot give, since wye-wye and delta-delta take even clocks
and wye-delta and delta-wye odd ones; a side naming one node twice), and
`MissingInput` for a three-limb bank without zero-sequence data. Each
core's own description is checked where it is stamped.

`CentreTappedUnit::element` refuses with `EmptyName { what: "centre-tapped
unit" }`, `NonFinite` (a nameplate `%R` or `%X`, a rating, voltage, tap or
factor) or `BadCoupledUnit` (a non-positive rating, voltage, tap or
factor; low terminals naming one node twice), and `MissingInput {
input: "half_winding_impedance" }` without half-winding data. The unit's
own description (pair values, operating taps against test taps,
magnetizing) is checked where it is stamped.

An induction motor refuses with `BadInductionMotor { element, reason }`:
two lines that are one node, a value that is not finite, a negative stator
part or core loss, a magnetizing reactance or rotor resistance that is not
positive, or a slip of 0 or outside -1 to 1. `operation` refuses with it too when the
report has no computed currents of its three lines. `FactoredNetwork::fault` and
`x_over_r` on a network that holds one refuse with `Unsupported` naming the
first by id.

`carry_shaft_loads` refuses with `BadShaftLoad { element, reason }` for a load
that names no induction motor or one twice, or is not finite and positive; with
`BadShaftLoadControls` for a tolerance that is not positive or `max_solves`
outside `1..=MAX_SHAFT_LOAD_SOLVES` (200); with `ShaftLoadNotCarried { cause }`;
and with any refusal of the solve at a slip on the way.

`hold_voltage` refuses with `MissingInput { derated_capability }` for a
generator that states none; with `GeneratorLimitActive { element, load,
capability }` for a load above it at the set voltage; with
`BadRegulatedGenerator { element, reason }` for a value out of range, a network
that does not hold the generator's elements or has another source, and shorted
terminals; with `BadInductionMotor` for a motor beyond its slip of largest
power, which is starting or stalled; with `BadVoltageHoldControls` for a
tolerance that is not positive or `max_solves` outside
`1..=MAX_VOLTAGE_HOLD_SOLVES` (100); with `GeneratorVoltageNotHeld` when the
solves run out; and with any refusal of a solve on the way.

`start_motors` refuses with `BadMotorStart { element, reason }` for a starting
motor that is not one at slip 1, one with a shaft load, a datasheet of another
voltage or frequency, and a watched element with no voltage; with
`StepBeyondDipCurve` when the datasheet's curve ends below the step; with
`MotorStartNotSolved` when the solves run out; and with the refusals of
`hold_voltage` for the state before the start.

`run_dynamics` refuses with `BadDynamics { element, reason }` for a motor without
a shaft or a shaft without a motor, an element it does not know, an event outside
the horizon, and controls out of range; with `BadRegulatedGenerator` for another
source beside a generator; with `MachineNotMatched` when no EMF gives the rotor's
terminal voltage; with `DynamicsOutOfSolves` when the solves run out; and with
`DynamicsStopped { time_s, cause }` when the network has no solution at a moment,
`cause` being the solver's own refusal. A state outside its model's range is no
refusal: the report ends there.

`assess_stability` refuses with `BadDynamics` for an equilibrium start without an
event and for a settled time that is not after the last event or not longer than
every tap delay; with `EquilibriumNotFound { element, reason }` when no slips near
the stated ones balance the motors, or those that do lie beyond a motor's largest
torque; and with the refusals of `run_dynamics`.

`share_load` refuses with `UnsupportedConfiguration { what, elements }`,
`what` being `parallel_grid_forming_without_droop`, when a machine states no
droop; with `GeneratorLimitActive` for the first machine whose share is above its
capability; with `BadLoadShare { element, reason }` for a number of machines, a
droop or a control out of range and for two machines of one id; with
`LoadShareNotSettled` when no step comes closer or the steps run out; and with
the refusals of `hold_voltage` for a machine, a network or a motor.

`generator_fault` refuses with `BadGeneratorFault { element, reason }` for a
datasheet of another voltage or frequency, a prefault voltage that is not the
set one, another source after the first cycle, a network that loads the machine
as a capacitor would, and a state that misses `voltage_tol_v`; with
`MissingInput { shunt_field_ceiling }` as above; with
`OutsideCompensationDomain` for a kept load or a current-limited source; and
with any refusal of a solve on the way.

`solve_island` refuses with `SourceCurrentLimitExceeded` and
`SourcePowerExceeded` as above; with `BadInverter { element, reason }` for a
value out of range, a duration that is not positive, more than
`MAX_SURGE_FIGURES` (16) figures or one not above the continuous current, a
network that does not hold the inverter's elements, and another source of
voltage or current; and with any refusal of a solve on the way.
`GridFollowingInverter` refuses with `BadInverter` for a DC side without power
or with an efficiency outside `(0, 1]`, and for a report that does not hold it.

`inject_harmonics` refuses with `BadHarmonicStudy { element, reason }` for a
study it cannot apply (an order of 0, 1, below 1, above 100 or stated twice; a
magnitude or angle out of range; a spectrum stated against a fundamental
current that is zero; an element named twice or of the wrong kind; domain
values out of range; no order at all); with `MissingInput { harmonic_model }`
for a ZIP load or current source the study does not name; with
`HarmonicInjectionDomain { element, cause }` outside its domain; with
`Unsupported` for a current-limited source, a capacitive series branch and an
inductive shunt; and with any refusal of a solve at an order or band sample.

A step regulator refuses with `BadStepRegulator { element, reason }`: two
terminals that are one node, a step that is not finite and positive, a ratio
that is not positive, or an impedance that is not finite, is zero or has a
negative part. `settle_regulators` refuses with `BadRegulatorControl {
element, reason }` for a control that names no step regulator or one twice, tap
limits that cross or leave out the stated tap, a setpoint or bandwidth that is
not finite and positive, or a line drop that is not finite; with
`BadTapChangeLimit` outside `1..=MAX_TAP_CHANGES` (10000); with
`RegulatorNonConvergence { cause }`; and with any refusal of the solve at a tap
on the way. `x_over_r` has no `separate_rx` where a regulator's impedance has
no part of that kind, since a ratio with no impedance is not an element.

`solve_stall_states` refuses with `BadStallModel { element, reason }`: an id
that names no ZIP load or is given twice, no motor at all, voltages not finite,
positive and in order, a stall voltage below the load's `v_min_v`, or a
locked-rotor impedance that is not finite, is zero or has negative resistance.
More than `MAX_STALL_MOTORS` (32) is `TooLarge`, and a control out of range is
`BadNonlinearControls`. A candidate state that does not solve is not an error;
it is reported in `unsolved`, except that when no state solves the refusal is
that of the network with every motor running. Where a trace found a fold
(`FoldBeforeDemand { nose_load_factor, critical_node }`) the report has no state
instead.

`prepare_fault` refuses with `BadFaultPreparation { element, reason }`
for a declaration naming no element, a load or motor declaration naming
an element that is not a ZIP load, a control declaration naming one that
is not a current-limited source, an element declared twice, a motor whose
`z_subtransient_ohm` is not finite, is zero or has negative resistance,
or a current limit declared `Frozen`; `MissingInput { input:
"fault_representation" }` for a ZIP load or current-limited source with
no declaration; `MissingInput { input: "decrement_data" }` for a motor in
any regime but `FirstCycle`, before the prefault solve (no multiplier
stands in for the machine's decrement); `BadZipLoad` or
`BadCurrentLimitedSource` for an invalid law, even one omitted;
`ConstantPowerBelowMinimumVoltage` for a load with a
constant-current or constant-power share whose prefault voltage is below
its `v_min_v` (only `NoLoad` can put it there); and with the prefault
solve's own errors, including `Cancelled`. `PreparedFault::factor`
refuses with `OutsideCompensationDomain { elements }`, naming the kept
loads and current-limited sources, and otherwise with `factor`'s errors.
`PreparedFault::solve_fault` refuses more than `MAX_CONDUCTORS` branches
(`TooLarge`), and otherwise with `solve_nonlinear`'s errors on the
faulted network: a branch id already used (`DuplicateElement`), an
unknown node, a self-loop, a non-finite impedance, non-convergence, a
kept load below its minimum, a current-limited source at 0 V
(`CurrentLimitedSourceAngleUndefined`, a bolted fault at its
terminals) and `Cancelled`.

`FactoredNetwork::reuse_for` refuses with `FactoredValuesMismatch {
change }` for a presented network whose assembled values differ from the
factored ones, and otherwise with `assemble`'s errors on the presented
network (`NonlinearElement` for a ZIP load or current-limited source, for
example) and `Cancelled`.

The nonlinear steady state refuses with:
- `NonlinearElement`: a ZIP load or current-limited source given to a
  linear entry point;
- `BadZipLoad`: a non-positive `v_ref_v`, `v_min_v` outside
  `(0, v_ref_v)`, or a share triple that is non-finite or does not sum to
  1;
- `BadCurrentLimitedSource { element, reason }`: an `i_limit_a` that is
  not finite and positive, a zero `s_va`, or a knee `|s_va| / i_limit_a`
  that is not a finite positive voltage (`NonFinite { field: "s_va" }`
  for a non-finite `s_va`);
- `CurrentLimitedSourceAngleUndefined { element, voltage_v }`: a
  current-limited source at 0 V (below `1e-9` times its knee), where its
  limited current's angle is undefined. Nothing is reported;
- `NonFinite { field: "s_ref_va" }`, `DegenerateElement`, `UnknownNode`:
  as for every two-terminal element;
- `BadNonlinearControls`: a control out of range;
- `BadSequenceSource { element, reason }`: a value that is not finite, a
  zero `Z1`, a negative resistance, a `Z2` other than `Z1`, or lines and a
  neutral that are not four different nodes;
- `BadStateSearch { element, reason }`: a search that names no load, one
  twice, or one that is not a ZIP load with a nonzero power, or whose
  `distinct_voltage_v` is not finite or is below `voltage_tol_v`;
- `NonConvergence { stage, cause, fixed_point_iterations,
  newton_iterations, worst_node, mismatch }`: Newton met both tolerances
  at no iterate. `stage` is `Newton`; `cause` is `IterationCap`,
  `LineSearchStall` (no step in 30 halvings met the Armijo decrease),
  `SingularJacobian` (no pivot, or a non-finite step) or
  `UnresolvedBalance` (both tolerances met, but only where rounding hides
  the loads; `mismatch` is then that rounding). `worst_node` is the
  first sorted node of the group with the largest power mismatch at the
  last Newton iterate. This is a numerical failure, not a physical
  finding, and nothing reads it as collapse;
- `ConstantPowerBelowMinimumVoltage { element, voltage_v, v_min_v }`:
  Newton accepted a point of the law that puts a load with a nonzero
  constant-current or constant-power share below its `v_min_v`, where its
  law is not declared to hold; or Newton would start with such a load at
  exactly 0 V (`voltage_v` 0), where the law is undefined. Nothing is
  reported. The code covers the constant-current share too.

The trace (`trace_load_family`) refuses with:
- `BadNonlinearControls`: either set of controls out of range;
- `Unsupported { element: None, .. }`: a node or node group that only ZIP
  loads connect. The network without its ZIP loads leaves it unconnected,
  so the family has no state at load factor 0;
- `Unsupported { element: Some(id), .. }`: a current-limited source (the
  family scales ZIP loads alone);
- `ConstantPowerBelowMinimumVoltage`: the first checked point below a
  load's `v_min_v` (see Invariants);
- `NonConvergence { stage: Continuation, cause, fixed_point_iterations: 0,
  newton_iterations, worst_node, mismatch }`: a trace that fails without
  a fold. `newton_iterations` counts every corrector iteration, and
  `worst_node` and `mismatch` are those of the last corrector iterate
  evaluated. The causes:
  - `StepBelowMinimum`: the step halved below `min_step`; a nose bracket
    that cannot meet its tolerance within 60 bisections; or a requested
    level within that tolerance of the nose, where the landing cannot
    separate the upper point;
  - `IterationCap`: `max_steps` steps tried;
  - `SingularJacobian` or `IterationCap` from a failed no-load or
    bisection corrector.
  This is a numerical failure, as for Newton.

Beyond a network's loadability (App. B.10 above `P_max`), the load's law
has no equilibrium, but the floored extension always has a fixed point
below `v_min_v`, because a constant-impedance load always has one. The
plain fixed point is repelled by it; Anderson can settle on it given
enough iterations. Either way Newton then runs on the law, and its line
search stalls near the least residual: `NonConvergence` naming stage
`Newton`. It is never read as collapse or as proof that no equilibrium
exists; locating the fold is continuation's (`trace_load_family`).

The `line` kernels refuse with a typed `LineError`:
- non-finite or non-positive input;
- mismatched list lengths;
- `UnsupportedConfiguration`, in FE's vocabulary
  `unsupported_configuration(what)`: `segment_angle` (neither parallel nor
  perpendicular), or `axis_offset_below_radii` (parallel axes closer than
  the sum of the radii, without axial overlap);
- intersecting conductors;
- a skin-effect argument outside the Bessel ratio's tested range
  `[1e-6, 1e6]` (the refusal text carries none of L-5's claim words: FE
  passes it through to its outputs);
- more than `MAX_LINE_SEGMENTS`;
- `InvalidStranding`: an area beyond the outer circle, or a GMR factor
  above one;
- `UnsupportedArrangement`: `cradled_does_not_fit`;
- for `gmd_validity`, a non-positive tolerance or a non-finite current;
- for `remote_return_bound`, a non-positive resistance.

`SequenceError` refuses the sequence functions' undefined cases:
- `NonFinite { index }`: the first non-finite phasor;
- `NonFiniteResult`: a line-to-line voltage, a magnitude sum, a component
  or a ratio overflowed;
- `ZeroAverage`: the three lines are at one potential, so no deviation
  ratio exists;
- `NoPositiveSequence`: the line-to-line set's `V_1` is exactly zero, so no
  negative-sequence ratio exists.

`x_over_r` refuses with the declared network's own errors (from `factor`
and `thevenin`, including `NonlinearElement` and `UnknownTerminal`) and
`Cancelled`. A ratio that does not exist is an `Ok` result with an `Err`
field (`ComplexXrUndefined`, `SeparateRxUndefined`), never an
`AcNetError`.

`peak_equivalent_xr` refuses as `x_over_r` does, and with
`FactoredNetwork::solve`'s errors from the prefault solve. A factor that
does not exist is an `Err(PeakFactorUndefined)` field, never an
`AcNetError`. `single_rl_peak_factor` returns `PeakFactorUndefined`
directly.

`peak_multimode` refuses with `BadMultimodeControls`; with the errors of
`factor`, `FactoredNetwork::solve` and `FactoredNetwork::fault`; with
`TooLarge` when the loop elimination exceeds fs-la's dense work cap; and with
`MultimodeInconsistent { relative }` when its steady state and the
compensation solve's disagree. A network outside its domain is the
`OutOfRange` outcome.

## Determinism class

Bitwise deterministic for a given input on a given ISA: canonical sorted
assembly order, deterministic union-find roots, and the `fs-la` complex LU,
whose factors are bit-identical for every declared worker count. The sparse
backend is sequential with index-ordered ties. No hashing, threading or time
source affects the numbers. The two backends agree to rounding, not bit for
bit; the unknown count alone picks one.

## Cancellation behavior

`solve` and `solve_constraint_stamped` poll `Cx::checkpoint` before
assembly, after the solve and before building the report; `factor` before
assembly; every solve from a `FactoredNetwork` (the steady state, each
Thevenin column and each fault column) after it; a fault also before its
report. `solve_nonlinear` polls before assembly, inside the
factorization, in and after every fixed-point solve, before and after
every Newton factorization, and at every line-search trial, so a request
during either stage ends it at the next poll. `trace_load_family` polls
before assembly, inside the factorization and the no-load start's solve,
at every step, at every corrector iteration (before its factorization)
and at every bisection, and before each report. The Newton factorization
(`fs_la::factor::lu`) itself has no poll: a request during one is seen
when it returns. All of them pass
`Cx::is_cancel_requested` into the `fs-la`
factorization and solve, which poll at every pivot and solve row,
including the fault's small dense solve; between two polls at most one block's
update runs, about 64 (n - k)^2 complex updates shared by the workers. The sparse backend passes it into
the ordering, the symbolic and the numeric factorization, and polls before
each solve, which itself has no poll. Cancellation returns
`AcNetError::Cancelled` and publishes no partial result. `prepare_fault`
polls through its prefault solve (`solve` or `solve_nonlinear`); the
preparation after it is one pass over the elements.
`PreparedFault::solve_fault` polls through its `solve_nonlinear`.
`FactoredNetwork::reuse_for` polls before its assembly.

The sequence functions take no `Cx`: each is a fixed number of operations
on three phasors.
`x_over_r` polls in every factorization and solve of the declared and
reduced networks, and before each element the refusal search restores.
`peak_equivalent_xr` polls in the same places, in the prefault solve, and
once per impedance entry in the ratio check. `single_rl_peak_factor`
takes no `Cx`: it does at most 200 halvings. `peak_multimode` polls in the
solves it starts from, once per branch in the loop elimination, inside the
Cholesky factor, around the eigensolver and between currents. The
eigensolver itself does not poll: `max_states` bounds it.

## Unsafe boundary

None. The crate inherits the workspace `unsafe_code = "deny"` lint and
contains no `unsafe`.

## Feature flags

None.

## Dense factor cost (B-W1-ACNET-08)

Dense factors use fs-la's blocked elimination on the threads declared by
`with_lu_workers` (one if undeclared; the `acnet` verb declares up to four). The
bits are those of the row-by-row elimination for every worker count. Medians of
five factors of a full complex symmetric matrix, optimized build, one shared
64-CPU x86-64 host, 2026-12-22 (`tests/dense_bench.rs`):

| n | row by row [s] | blocked, 1 worker [s] | blocked, 4 workers [s] |
| ---: | ---: | ---: | ---: |
| 500 | 0.093 | 0.068 | 0.032 |
| 1,000 | 0.731 | 0.523 | 0.183 |
| 2,000 | 6.104 | 4.146 | 1.264 |
| 4,000 | not run | 32.98 | 9.086 |

`DENSE_N_MAX` stays 2,048: a nonlinear solve factors many times, and each
doubling costs about eight times as much. These times describe that host and gate
nothing.

## Conformance tests

`tests/harmonic.rs` (FE B-W1-HARM-01): 21 A of 3rd harmonic on the neutral of
three loads that draw 7 A each, and 9.90 A, 14.0 A and 0 A for two loads on one
phase under the two angle references and a planted wrong sign (FE App. B.8); a
load between two lines; one source into a known impedance; the bound for unknown
angles against the largest current over a grid of angles on a network whose gains
exceed one, where the plain sum falls short; a delta winding that keeps the 3rd
out of its lines and passes the 5th; a motor at the 5th and 7th against its
circuit; the four normalizations; background voltage; heating with held and with
supplied resistance; and each refusal.

`tests/harmonic_oracle.rs` (B-W1-ACNET-07), four networks of R, L, C and M at
50, 60 and 400 Hz against `fs_phs::harmonic`:

- node voltages, branch currents and source powers agree within the relative
  bounds of `tests/oracle_tolerances.json`, each recorded there with its
  basis; a bound above 1e-9 or without a basis fails the suite;
- the harmonic model uses `exp(-i w t)` and peaks, so each value is conjugated
  and divided by the square root of two, once, through `fs_qty::semantic`;
  leaving out either half fails the comparison, and an amplitude mistake made
  on both voltage and current shows in the power;
- the coupled loop matches its closed form, and a reversed mutual inductance
  does not.

Agreement shows that two solvers of the same linear equations agree on these
networks. It is no evidence about an installation.

`tests/routing.rs` (B-W1-ACNET-16), backend selection from the assembled
matrix:

- `Dyn1`, `Dyn11`, `YNd1`, `YNd11`, `Yd1` and `Yd11` units with a solidly
  grounded, impedance-grounded and ungrounded neutral: both backends agree on
  the steady state and on line-to-ground faults on each side, the matrix is
  symmetric, and the line voltages are displaced by 30 degrees times the clock
  number;
- every odd clock number takes dense LU below `DENSE_N_MAX` and the sparse
  factor above it, against the same network with its chain of impedances
  lumped;
- a complex-ratio equivalent takes dense LU, against its closed form; the
  sparse factor refuses it, stated or past `DENSE_N_MAX`, and names it; with
  its nonsymmetric entry on a held node the matrix is symmetric and both take
  it.

`tests/sparse.rs` (B-W1-ACNET-09) generates seeded radial four-wire networks
with explicit neutral and grounding conductors:

- both backends on about 400 unknowns, radial and looped: the steady state,
  driving-point impedances and a bolted fault;
- 5,000 buses, about 20,000 unknowns, against an elimination of the tree that
  forms no nodal matrix; the same with ZIP loads by the fixed-point stage; a
  planted load change the comparison sees; a rerun bit for bit;
- measured growth of pivot-free elimination at X/R of 1, 10, 100 and 10^4, at
  most 3 without capacitors, and the solve's backward error with and without
  a capacitor bank;
- planted: a nonsymmetric matrix, a singular one refused as dense LU refuses
  it, Newton and the traced family past `DENSE_N_MAX`, a stated `DenseLu` past
  it, and cancellation.

`tests/configurations.rs` (B-W1-ACNET-11) builds the remaining transformer
configurations from coupled units and ordinary elements, each against a
closed form: open delta, open wye-open delta, high-leg delta, Scott-T, a
zigzag grounding unit, a buck-boost autotransformer, a three-limb wye-wye unit
with its stated zero-sequence impedance, and a derived system's ground fault
with a solid, high-resistance, impedance, absent and corner ground. Planted: a
reversed delta winding, a teaser with the wrong turns, a miswired zigzag, a
three-limb unit without its data, and that data on single-phase units.

`tests/conformance.rs` logs one JSONL verdict per case:

- O1 closed-form oracles computed independently of the nodal solve: voltage
  divider; radial feeder path-sum drop; mutual-coupling induced voltage on
  an open conductor; 120/240 split-phase leg and neutral currents; lost
  neutral shift by Millman's theorem (sound and failing neutral); unbalanced
  three-phase wye star point, line and neutral currents, and the balanced
  star point at the neutral; Thevenin terminal voltage and source power;
  the currents of a tie chain (each tie carries the loads beyond it, with
  the sign of a tie laid against the chain); a source whose negative is
  bonded to the reference returning its load through the bond; parallel
  bonds `IdealLoop` with the tie beyond them computed.
- O0 structural invariants: passivity (every impedance absorbs P >= 0), KCL
  and power-balance closure, bitwise symmetry of a reciprocal assembly and
  detection of a nonreciprocal one, permutation invariance (both solves),
  exact merging, open and closed switches, parallel ideal sources.
- O0 merging equals stamping on five networks: a 120/240 service with its
  main bonding jumper and a subpanel with separate neutral and ground bar
  under an insulation fault (the MBJ carries exactly the EGC current), a
  line with shunt admittance and a bonded source (the bond returns the
  charging current), parallel bonds and a tie triangle joined by a bridge,
  parallel ideal sources, and a mutually coupled pair.
- Thevenin (slice 2):
  - O1: a divider's driving point `z1 || z2` behind `120 z2 / (z1 + z2)`,
    with exact zero rows for the held terminals; App. B.1's switchboard
    (an ideal source behind the transformer's reactance on each phase) at
    41,837, 45,229 and 47,490 A (IEEE C57.12.00 regime) and 46,486 and
    48,810 A (UL 1561), and with the X''d = 0.17 pu motor group as a
    Thevenin source at 52,450, 55,842 and 58,634 A. Each is checked
    against the closed form to `1e-12`, and within 1 A of B.1's
    printed value.
  - O0: on a nonreciprocal network, each column equals the voltage change
    of a solve with one ampere inserted at that terminal; merged terminals
    give identical rows and columns; Thevenin's theorem with loads
    attached, `V = (I + Z Y_L)^-1 V_open`, equals the loaded solve; one
    factor gives bitwise-equal repeated solves and Thevenin calls, equal
    to `solve`; a reciprocal network's matrix is symmetric.
- Faults (slice 3):
  - O1 on a hand-built 120/240 V split-phase source (two ideal 120 V legs
    on a common neutral, per-leg and neutral impedances, an MBJ, and a
    subpanel whose N bar is not the reference): L1-L2, L1-N, L2-N, L1-EGC
    and L1-N through 0.5 ohm, each the EMF over its loop's series
    impedance; the L1-EGC return split between the EGC and a parallel
    raceway inversely to their impedances, with the MBJ carrying all of
    it; the impedance branch absorbing `Rf |I|^2`.
  - O1 App. B.1 by fault: all eight corner values on every phase, from a
    three-phase fault authored pairwise (AB, BC, CA, with CA redundant),
    equal to the three-terminal fault (AB, BC), from a line-to-ground
    fault, and from a three-phase-to-ground fault with a redundant AB
    closing a loop through the reference (the reference's share is minus
    the phases', zero to rounding).
  - O0: compensation equals insertion on the split-phase service with
    loads and a raceway (L1-L2, L1-N, L2-N, L1-EGC, an impedance fault, a
    bolted plus impedance pair, L1 to ground at the service) and on a
    nonreciprocal network (to ground, inter-terminal, impedance, mixed).
    Canonicalization: the pairwise loop (one `Loop` diagnosis, all three
    `BoltedLoop`, the three-terminal fault's voltages bitwise), a repeated
    branch, a fault across the MBJ (the unfaulted result, bitwise), and
    a branch between two equal ideal sources (`Loop`). Four faults from
    one factor equal fresh factors bitwise, and the factor's steady state
    is unchanged. Every fault case checks its branch laws, labels, KCL and
    power balance.
- Planted negatives for every refusal class, each refused the same way by
  both solves; the stamped system past `DENSE_N_MAX` where the merged one
  fits; an unknown and too many Thevenin terminals; every malformed fault
  branch, a bolted branch across an ideal source and between two sources
  of different EMF, a fault impedance that cancels the driving point
  (`FaultRankLoss`); and cancellation of both solves, of Thevenin columns
  and of a fault after the factor exists.
- Rank loss (FE B-W1-ACNET-13 slice 1), each case's `RankLoss` checked
  field by field:
  - an exactly resonant LC tank is `NumericalRankLoss` by
    `ExactZeroPivot` on `[a]`, lossless, in both solves;
  - the same tank one ulp off resonance (`y = -j 2^-53` S) against
    100 S is `HagerHigham1Norm` past `CONDITION_LIMIT`, on `[a]` and
    lossless, in both solves;
  - a negative-resistance fault cancelling a resistive driving point is
    `FaultRankLoss` on `[gnd, mid]`, not lossless;
  - an inductor's `j2` ohm against a `-j2` ohm fault, with no ideal source
    anywhere (plan §6.3.5 R04), is `FaultRankLoss` on `[gnd, mid]` with
    the lossless hint, never `InconsistentIdealSource`.
- An isolated island (R07 gauge): the island `p-q` driven by a current
  source inside it solves with `p` at 0 V and `V_q - V_p = I Z` (`1e-12`),
  `IslandLink::Isolated` and `FLOATING_GAUGE_PREDICATE`, and the stamped
  solve agrees. The same island gauged at its other node (renamed to sort
  last) gives the same line-to-line voltage, currents and powers to
  `1e-12`. Thevenin at `q`, a fault from `q` to the reference or from `p`
  to the energized part, and a current source from the reference into `q`
  are `IslandCommonMode`. A bolted fault from `p` to `q` carries `I` in at
  `q` and out at `p`.

`tests/line_kernels.rs` logs one JSONL verdict per case:

- O1 oracles independent of the kernel code:
  - Neumann's double integral for parallel filaments (inner integral in
    closed form, outer by composite Gauss-Legendre), including antiparallel
    pairs and exact zero for perpendicular pairs;
  - Grover's straight round wire at low frequency;
  - an independent power series of `J0` and `J1` of complex argument, the
    low-frequency `rv^4 / 192` and `mu0 / (8 pi)` limits, and the
    third-order Hankel asymptote at high frequency;
  - GMD loop forms for symmetric two- and three-wire bundles whose
    currents close;
  - Grover's rectangle from four separately stamped sides, through an
    fs-acnet solve. A planted negative drops the opposite sides' mutuals
    and must fail.
  - Segmentation invariance at 1, 3 and 10 coupled pieces, and through
    `Series` solves at 1, 3 and 8 pieces. Dropping the inter-piece mutuals
    drifts by the predicted `(n - 1)(D - r) mu0 / pi`.
- O3: exact symmetry, homogeneity in length, positive definiteness
  (Cholesky), and reactance linear in frequency.
- Planted negatives for every `LineError` class. The skin-range refusal's
  text says "tested Bessel range" and holds none of L-5's claim words.

`tests/line_bundle.rs` logs one JSONL verdict per case:

- O1: App. B.3's branch-circuit drop (12 AWG copper, 30 m one way, 20 A)
  through an fs-acnet solve:
  - at the DC limit, against `I 2 l rho / A` for resistivities spanning
    the copper and aluminum conductor cards;
  - at 60 Hz, against the skin-effect `rv^4 / 192` rise and the two-wire
    loop inductance.
- O3, coupled parallel conductors (two per pole):
  - mirror- and rotation-symmetric arrangements split the current
    equally;
  - a grouped arrangement does not at 60 Hz, but does at the DC limit;
  - reordering the conductors permutes the currents.
- O0:
  - the imbalance diagnostic equals `|I_remote| / max |i|` when a fault
    returns partly through a remote bond;
  - a segment equals the kernel matrix of its explicit segments;
  - typed refusals.
- Stranding:
  - stated as the solid conductor (`A_eff = pi r^2`,
    `GMR = e^(-1/4) r`), it reproduces the Bessel path up to
    `(mu0/2 pi)(g - r)` and the skin change of internal inductance;
  - a stranded pair's resistance is `rho l / A_eff`, also through a
    solve;
  - its loop inductance is the two-wire form at the GMR;
  - a triplexed balanced set has the three-wire form.
- Arrangement helpers:
  - flat spacings;
  - the cradle on its circle, with touching neighbours;
  - the cradle's fit limit, and its refusal below it.
- Planted negatives for the stranding and arrangement refusals.
- Labels and the GMD validity check:
  - every segment's labels, and each conductor's internal-inductance
    model;
  - the remote-return bound is purely resistive and labelled;
  - App. B.3's closing pair passes the check;
  - a fault returning partly through a remote bond stamped as the bound
    fails it, with the imbalance equal to `|I_remote| / max |i|`;
  - zero currents give `NoCurrent`, and the refusals are typed;
  - eight unloaded segments beside a loaded one give `NoCurrent`, where
    their currents alone read as leaving the bundle, and a one-sided
    current above the idle level is judged.

`tests/nonlinear.rs` (B-W1-ACNET-04A slices 1 and 2) logs one JSONL
verdict per case:
- O1, App. B.10 (120 V behind 0.3 + j0.1 ohm, PF 0.9 lagging):
  - the quartic's closed form against the printed values: `P_max`
    10,288.706904 W to `1e-6` W, and the nose 60.125561207 V and the roots
    73.535697240 V and 46.702881510 V at 0.95 `P_max`, each to `1e-9` V;
  - a constant-power ZIP load at 0.95 `P_max` reaches the upper root to
    `1e-9` V, with Anderson depth 0, 3 and 5. It absorbs `S` to `1e-9`
    relative, and the achieved values, the labels and the KCL closure
    from element laws hold; depths 3 and 5 take fewer iterations than 0;
  - the same load reaches the same root to `1e-9` V by Newton, in at most
    8 Newton iterations, from a fixed point capped at 3 plain iterations
    and from the linear start (no fixed point);
  - a constant-impedance load is the voltage divider to `1e-12` relative,
    and equals the linear solve with the same impedance, in one map
    evaluation with an update of exactly 0; Newton from the linear start
    accepts it at its first iteration;
  - a constant-current load is the closed form
    `|V| = -Re w + sqrt(Vs^2 - (Im w)^2)`, `w = Z I0 e^(-j phi)`, with
    `|I| = I0` and its displacement `arg S`;
  - a mixed ZIP load (zip_p 0.3/0.3/0.4, zip_q 0.5/0.2/0.3) is the upper
    root of `Vs |V| = | |V|^2 + Z conj(S(|V|)) |`, found by bisection, by
    the fixed point and by Newton from the linear start;
  - a line-to-line constant-power load between two unknown nodes, fed
    from +-120 V legs, is the two-bus quartic with 240 V behind `2 Z`, by
    both stages.
- [R17]: rotating the source by 30 degrees rotates the
  constant-current-magnitude solution, while a fixed phasor of the same
  current moves `|V|` by more than 1 V.
- O0: a network without ZIP loads is the linear solve, bitwise, by the
  fixed point and by Newton (accepted at its first iteration).
- Acceptance needs both tolerances: with one loose (1 kVA, or 1 V) and the
  other tight, each stage still ends with both achieved values within
  their tolerances, at B.10's upper root (to `1e-6` V).
- Refusals:
  - each linear entry point refuses a ZIP load (`NonlinearElement`);
  - each invalid model and control;
  - App. B.10 at 1.05 and 1.2 `P_max` is `NonConvergence` (stage
    `Newton`, `LineSearchStall`) naming `bus`, after fixed points at
    depths 0 and 3 capped at 200 and with no fixed point. At 1.2 `P_max`
    with the 10,000-iteration cap, Anderson settles on the floored
    extension below `v_min_v` (30 V) before the cap, and Newton continues
    from that settle to the same refusal;
  - at 0.95 `P_max` with `v_min_v` 80 V, the fixed point settles on the
    floored extension (78.24 V); Newton continues on the law to the upper
    root itself, which is refused as `ConstantPowerBelowMinimumVoltage`
    at its voltage (to `1e-9` V), while a constant-impedance load has no
    floor.
- G5: repeated and reordered (nodes and elements reversed) runs are
  bitwise equal.
- G4: a request before the call returns `Cancelled`. So does one made
  during the fixed point, and one made during Newton, on a 201-unknown
  ladder beyond `P_max`:
  - fixed point, at depth 0 (whose only fixed point repels the plain
    iteration), each run then given one Newton iteration: solves capped
    at 1 and 50 are timed (`t1` holds the factorization and that Newton
    iteration), and the request is made `t1 + 2 (t50 - t1)` into a solve
    at the 10,000-iteration cap, about 100 iterations past that time. It
    must end within `t50` of the request (a solve that skipped the
    fixed-point polls would run seconds, to Newton's first poll);
  - Newton from the linear start: solves capped at 1 and 3 Newton
    iterations are timed, and the request is made halfway between them
    into a solve at the 100-iteration cap, which uncancelled runs past 3
    iterations to its stall. It must end within `t3` of the request.
- The Jacobian (unit test) matches central differences of the law's
  residual on a network with line-to-neutral and line-to-line loads, and
  each load's derivative matches central differences in three
  directions.

`tests/nonlinear_o3.rs` (B-W1-ACNET-04A slice 3) logs one JSONL verdict
per case, at both stages: the fixed point (Anderson depth 3, capped at
200, then Newton) and Newton from the linear start.
- O3 per-unit scaling, both relations of §6.3.5. Relation 1 is `V x s,
  Z x s`: currents unchanged, power `x s`. Relation 2 is `V x s,
  Z x s^2`: currents `x 1/s`, power unchanged. The network has every
  element kind but the switch: an ideal and a Thevenin source, a mesh, a
  coupled two-conductor series branch with shunt admittance, an ideal tie
  and a current draw, and ZIP loads that are mixed, constant-current,
  constant-power and Z+P. The transform scales every quantity of the
  preconditions table that 04A has: source EMFs, impedances, shunt
  admittances, current sources, each ZIP load's `v_ref_v`, `s_ref_va` and
  `v_min_v`, and both tolerances.
  - At `s = 2`, `1/2`, `2^20` and `2^-20`, every voltage, current, power,
    residual and achieved value is bitwise the mapped one, with the same
    stage and iteration counts. The far scales expose any absolute
    threshold.
  - At `s = 1/120` and `13.8`, voltages, currents and powers agree to
    `1e-10` relative.
  - App. B.10's `v_min_v` 80 V refusal at `s = 2` names the same load, at
    exactly twice the voltage and minimum, under both relations.
- Negative controls, each logged "invalid transform, not a solver
  failure": App. G's "V x s, Z x s^2, currents unchanged" (the complete
  transform at `s = 2` halves every current); and the transform leaving
  `v_min_v` unscaled (at `s = 2` the refusal at 73.5 V becomes an
  accepted 147.1 V).
- Load monotonicity, restricted (C066, R18.5). A test-side predicate is
  asserted before the run: one ideal source at the reference, impedances
  resistive or lagging, line-to-neutral ZIP loads that are resistive or
  lagging with nonnegative shares, no other element kinds, and a radial
  series network. On a radial 240 V feeder with a lateral, raising every
  load by `k` = 0.25, 0.5, 0.75, 1 and 1.25 at fixed shares and power
  factor lowers every `|V|` strictly. A capacitor bank, a leading load
  and a loop are each excluded by the predicate, never failed.
- Three-phase, 120 V phases behind App. B.10's impedance:
  - a balanced four-wire Y of B.10 loads at 0.95 `P_max` (neutral
    0.2 + j0.05 ohm) is B.10 per phase: each `|V_LN|` is the upper root to
    `1e-9` V, the phases are 120 degrees apart to `1e-9` V, and the
    neutral current is at most `1e-9` of the phase current;
  - a balanced delta of constant-power loads at 0.9 `P_max` each is its
    per-phase equivalent: `|V_LL|` is `sqrt(3)` times B.10's upper root
    at that power, to `1e-9` V, and each leg absorbs `S` to `1e-9`
    relative;
  - with one phase loaded, the neutral current equals that phase's
    current to `1e-9` relative;
  - an unbalanced four-wire case (constant-power, mixed and
    constant-current loads at 0.4, 0.25 and 0.15 `P_max`) has no closed
    form, and none is claimed: both stages close KCL and power balance to
    `1e-9` relative, agree on every node voltage to `1e-9` V, the neutral
    carries the three load currents to `1e-9` relative, and the load
    neutral shifts by more than 0.1 V.

`tests/continuation.rs` (B-W1-ACNET-04B slice 1) logs one JSONL verdict
per case. O1 is App. B.10's quartic, computed in the test (P_max
10,288.706904 W, nose 60.125561207 V, roots 73.535697240 V and
46.702881510 V at 0.95 `P_max`). The controls are tolerances `1e-11` V
and `1e-7` VA, steps 0.05 (from `1e-9` to 0.2), at most 500 steps, and a
nose tolerance of `1e-11`.
- At 1.05 `P_max` the outcome is `fold_indicated`:
  - `nose_load_factor` is `1/1.05` to `1e-6` relative, and
    `nose_voltage_v` is the nose to `1e-3` V, at `critical_node` `bus`;
  - the member's load absorbs `nose_load_factor` times the stated power to
    `1e-9` relative;
  - with the labels, the family `loads_scaled_from_no_load{zip}` and the
    trace's work.
- At 0.95 `P_max` the outcome is `Reached` at the upper root to `1e-9` V,
  never the lower root, with:
  - `upper_voltage_continuation`, `not_assessed`, stage `Continuation`;
  - the estimator and the predicate;
  - agreement with `solve_nonlinear` to `1e-9` V, which stays
    `undetermined`.
- A sweep of 0.90, 0.99, 0.999, 1.001, 1.05 and 1.5 `P_max` reaches the
  upper root below `P_max` and folds at `1/f` above it.
- `v_min_v` 80 V at 0.95 `P_max` is refused at the first checked point
  below it: the landed upper root with the default steps, and an accepted
  point between 80 V and the root with 0.002 steps.
- A network without ZIP loads traces to its linear steady state (to
  `1e-12` relative) with the family `loads_scaled_from_no_load{}`.
- A current source is held and named (`;held{current_source}`), and the
  result agrees with `solve_nonlinear`.
- A two-bus radial feeder reaches `solve_nonlinear`'s point at its stated
  loads. At ten times them it folds, naming its far bus.
- Also covered:
  - a node only ZIP loads connect is `Unsupported`;
  - a corrector capped at 2 iterations with steps fixed at 0.5 is
    `StepBelowMinimum`;
  - `max_steps` 2 is `IterationCap`;
  - every invalid control is refused;
  - a cancelled gate is `Cancelled`;
  - two runs give equal outcomes.
- Unit tests (`src/continuation.rs`):
  - `dF/dl` and the load-factor-scaled Jacobian match central
    differences, and at `l = 1` the residual is `solve_nonlinear`'s bit
    for bit;
  - the family label names only what moved.

`tests/continuation_metamorphic.rs` (B-W1-ACNET-04B slice 2) logs one
JSONL verdict per case, with the slice-1 controls:
- O3: both relations at `s = 2`, `1/2`, `2^20` and `2^-20`, each bitwise
  the mapped base (Invariants). The three bases:
  - 04A slice 3's scaling network reached at its stated loads;
  - that network folded at eight times its loads (`v_min_v` 20 V);
  - App. B.10 folded at 1.05 `P_max`.
- A balanced four-wire Y of App. B.10 loads (neutral 0.2 + j0.05 ohm):
  - at 1.05 `P_max` it folds at `1/1.05` to `1e-6` relative, with every
    `|V_LN|` at B.10's nose to `1e-3` V and a phase bus as
    `critical_node`;
  - at 0.95 `P_max` it reaches B.10's upper root on every phase to
    `1e-9` V.
- A two-load radial 240 V feeder at ten times its loads folds at the
  oracle's load factor to `1e-6` relative, and at its voltage to `1e-3` V,
  naming the far bus. The oracle bisects the load multiple 60 times
  between 1, where `solve_nonlinear` (Newton from the linear start, at
  most 100 iterations) reaches an equilibrium, and 10, where it does not.
  It never traces.
- Cancellation latency, on App. B.10 at 1.2 `P_max` with a 40-rung ladder
  hung off the source (43 unknowns), with steps of 0.02:
  - traces capped at 2 and 8 steps are timed, and uncapped the trace runs
    past 8 steps to its fold;
  - a request halfway between the two capped times must end the trace
    within the time of six steps.
- No report says `unverified`, and none uses L-5's claim words
  (`verified`, `compliant`, `certified`, `guaranteed`, `safe`,
  `complete`) as a whole token, case-insensitive.
  - The reports scanned are every kind the nonlinear and continuation
    paths return: the linear steady state, both `solve_nonlinear` stages,
    both trace outcomes, and every refusal kind (Debug and Display).
  - No source file of the crate contains `unverified` in any case.
  - The line kernels' skin-range refusal is outside these paths; its text
    is checked in `tests/line_kernels.rs`.

`tests/sequence.rs` logs one JSONL verdict per case (B-W1-ACNET-06 slice 1):
- balanced sets of both rotations at four magnitudes and angles are all
  positive sequence when stated correctly, and all negative when stated
  the other way (`1e-15` of the magnitude);
- sets synthesized from chosen zero, positive and negative components, of
  both rotations, recover them (`1e-15` of the largest);
- a balanced wye's line-to-line magnitudes are `sqrt(3)` times its line
  magnitude, and on 25 sets (24 generated, one with an open phase) the
  line-to-line components are
  `(1 - a^2)` and `(1 - a)` times the line set's own, with the same ratio
  (`1e-14`);
- two oracles that use magnitudes only:
  - a 13-14-15 triangle of line-to-line voltages (lines at `(0, 0)`,
    `(14k, 0)` and `(5k, 12k)`) has average `14k` and
    `max_deviation_ratio` 1/14 (`4e-16`); its `negative_sequence_ratio` in
    the reading below 1 equals the closed form `sqrt((1 - r)/(1 + r))`,
    `r = sqrt(3 - 6 beta)`, `beta = sum |V|^4 / (sum |V|^2)^2` from the
    exact integers (`1e-13`), and the two readings are reciprocals;
  - on the same 25 sets (ratios 0.0149 and above) the ratio equals that
    closed form within its own rounding, `1e-15 / ratio^2` relative;
- the sizing's hand examples: line-to-line magnitudes 480, 470 and
  460 V give `max_deviation_ratio` 10/470 (`1e-13`) and the closed-form
  `negative_sequence_ratio` (`1e-12`): 2.1277 % and 2.4576 %, with
  `|V_1|` 469.929 V and `|V_2|` 11.549 V. The set `277∠0`, `260∠-120`,
  `277∠120` has `X_0 = 17/3∠60`, `X_1 = 814/3` and `X_2 = 17/3∠-60`
  (`1e-12` V);
- the bitwise relations under Invariants on 25 sets and both rotations (350
  relations) and an exact neutral shift; the rounding relations on the
  same sets (`1e-13`);
- every refusal, including a positive-sequence sum that underflows to zero
  at the smallest subnormal, and no refusal text says `unverified` or
  uses L-5's claim words.

`tests/xr.rs` logs one JSONL verdict per case (B-W1-ACNET-06 slice 2):
- App. B.16, two ideal sources feeding `f` through `Z1 = 1 + j0.1` and
  `Z2 = 0.1 + j2`:
  - `z_ohm` equals `Z1 Z2 / (Z1 + Z2)` (`1e-14`) and B.16's
    `0.731494662 + j0.430782918`;
  - the complex X/R equals that formula's ratio and B.16's 0.588908;
  - `R_sep = 1/11`, `X_sep = 2/21` and the separate X/R `22/21`
    (`1e-14`);
- closed forms where both definitions agree:
  - a Thevenin source and one series branch, `0.13 / 0.11`;
  - a coupled two-conductor loop between its ends, `Z11 + Z22 - Z12 -
    Z21 = 0.35 + j0.45`, `9/7`;
  - a meshed network whose every element is `R (1 + 3j)`, 3 both ways at
    three nodes (`1e-13`);
- a series branch's `shunt_half` changes `z_ohm` and the complex ratio and
  leaves the separate result bitwise unchanged, and the two domain strings
  say so;
- a reactor and two resistive loads at an upstream bus: the reactor shorts
  it in the resistance network and the loads in the reactance network
  (`R_sep` 0.05, `X_sep` 0.2), listed sorted (`a_reactor`; `c_load`,
  `m_load`) whatever the declared order, and the lists are empty where
  nothing is zeroed (App. B.16, one path);
- the bitwise relations under Invariants, on the meshed network at three
  nodes (`2^±1`, `2^±20`, the element order reversed) and both of
  `Between`'s orders and the reference;
- the refusals, as `SeparateRxUndefined` with the complex ratio still
  computed:
  - a reactor at the driving point (resistance network) and a resistor
    there (reactance network), each named;
  - two reactors in parallel there, which name the driving point;
  - two in series, where the first in sorted id order is named, not the
    first declared;
  - a pure-reactance tie between `Between`'s nodes;
  - a two-conductor branch without resistance, and one whose resistance
    matrix is singular (`NotSeparable`);
  - a source without resistance at its own terminal;
- where the declared network decides:
  - a bolted driving point gives `ZeroResistance`, and its separate
    refusal names the driving point;
  - a lossless path gives `ZeroResistance`, with the reactor named;
  - a resistor across an ideal source is `Refused(InconsistentIdealSource)`
    in the reactance network, with the resistor named;
- a ZIP load (`NonlinearElement`), an unknown driving-point node
  (`UnknownTerminal`) and a cancelled context (`Cancelled`); no domain
  string or result says `unverified` or uses L-5's claim words.

`tests/peak.rs` logs one JSONL verdict per case (B-W1-ACNET-06 slice 3):
- App. B.16's single R–L factors 1.241760572, 1.477393064 and
  1.856621909 at X/R 2, 4 and 20, each within `1e-9`;
- the half-cycle approximation, 1.208 at X/R 2, falls below the factor by
  more than 0.03;
- Counterexample E's single equivalent (X/R of `Z1 ‖ Z2`) gives
  1.014579196 (`1e-9`);
- the factor against a direct maximization of the closing-angle-reduced
  amplitude: the standard library's functions, a 20,000-point grid and
  golden-section refinement, at X/R 0.05, 0.3, 1, 2, 4, 20 and 100, to
  `1e-13` relative. A grid over the closing angle itself at X/R 2 never
  exceeds the factor (`1e-12`) and comes within `1e-4` of it;
- the bounds: `κ(0) = κ(−0) = 1`. Over a sweep from X/R 1e-3 to 1e6,
  `1 + e^(−π/ρ) ≤ κ < 2`, and κ increases wherever it exceeds 1 in double
  precision. κ is in `[2 − 1e-9, 2]` at 1e12, 1e300 and `f64::MAX`. NaN
  and +∞ give `NonFiniteRatio`; −1e-300 and −2 give `NegativeRatio`;
- `exact(single_rl)`:
  - a Thevenin source, a feeder and a line all at X/R 4 give both factors
    κ(4), `I_sym = 277 / (0.17·√17)` and `peak_a = κ·√2·I_sym` (`1e-14`).
    Each factor is bitwise κ of its own reported X/R;
  - two sources 30° apart that only the fault joins (`Between`) give
    `I_sym = 2 sin 15° / (1.5·√17)`;
  - in-phase sources carry no prefault current;
- the ratio tolerance from both sides: two paths whose X/R differ by
  `1e-13` are exact, by `1e-11` `SeveralRatios{z1, z2}`;
- the estimate reasons:
  - App. B.16 gives `SeveralRatios{z1, z2}` and
    `"estimate(single_rl_equivalent)"`, with 1.014579196 and κ(22/21);
  - a line with shunt admittance gives `ShuntAdmittance{line}`;
  - a current source gives `CurrentSource{inj}`;
  - `SeveralRatios{a_early, src}`, named in sorted order rather than
    declared order;
  - a series matrix whose mutual terms have another X/R gives
    `SeveralRatios{cable2, cable2}`;
  - a load carrying prefault current gives `PrefaultCurrent{feed}`;
- `xr` equals `x_over_r`'s result. A lossless path has no ratio and no
  factor (`RatioNotComputed`), a capacitive driving point gives
  `NegativeRatio`, and a driving point shorted in the declared network has
  no `i_sym_a`;
- the bitwise relations under Invariants, on three networks (exact,
  App. B.16, a prefault-loaded one) at `2^±1` and `2^±20`;
- a ZIP load (`NonlinearElement`), an unknown node (`UnknownTerminal`) and
  a cancelled context (`Cancelled`). The domain string, both labels and
  three results contain no `unverified` and none of L-5's claim words.

`tests/coupled.rs` logs one JSONL verdict per case (B-W1-ACNET-03 slices 1,
2 and 3):
- O1, a two-winding 25 kVA 7,200/240 V unit at 2 % and X/R 3 on an
  infinite bus: the open secondary is at 240 V and a bolted secondary
  fault is `240 / Z` (5,208.33 A) to `1e-12`;
- App. B.2b on the centre-tapped model (H, X1-X2, X2-X3, X2 bonded), the
  half-to-half pair from the nameplate (`Z_ab = 2 (Z_Ha + Z_Hb) - 4
  Z_full`): at the point-to-point factors (R x 1.5, X x 1.2) and X/R 0.5,
  1, 1.5, 2, 3, 5, `I_LL` is 5,208.33 A, `I_LN` its closed form to `1e-12`,
  and `Z_LN` and `I_LN / I_LL` match the table (1.384, 1.472, 1.539, 1.580,
  1.622, 1.649); 8,015 A at X/R 1.5; `I_LN` is `2 I_LN / I_LL` times the
  full-winding method's 2,604 A; halves at X x 0.90 and X x 1.20 give their
  own L1-N and L2-N (11,177.7 A and 9,119.8 A); halves at 1.0/0.90 give
  `I_LN / I_LL = 2 / 0.9`, 11,574 A, and at the -10 % `%Z`, 1.05 pu corner
  6,076 A and 13,503 A;
- passivity: halves at 1.0/0.90 fail in the reactance part (minimum
  eigenvalue `-0.2 X`, half-to-half pair `-0.4 X`) and pass on the singular
  boundary in the resistance part; point-to-point halves pass; bifilar
  halves (1.0/1.0) pass at the boundary. `solve_nonlinear` and
  `trace_load_family` refuse the 1.0/0.90 unit, naming the pair; the
  point-to-point unit solves;
- the stamp: no asymmetric entry in a three-winding unit with taps and
  magnetizing (`ComplexSymmetric { max_asym_rel: 0 }`); the same `%Z` on
  twice the test power and twice the `%Z` gives every node voltage bit for
  bit; ampere-turn balance `sum I_k V_k` equals the magnetizing current
  times `V_H`, and each winding's two terminal currents cancel;
- taps and magnetizing: an open secondary at tap 1.025 is at 246 V, the
  primary draws `S (g - jb) / (100 V)`, and the pair measured at tap 1.0
  is `LeakageOffTestTap` naming both windings and both tap pairs;
- gauge islands: the unit's secondary grounded nowhere, with a rated
  resistive load, is one island (gauge `X1`); the load current is `240 /
  (Z_leak + Z_load)` to `1e-12`, `X1` is exactly 0 V and the
  constraint-stamped solve agrees; `thevenin` at `X1` or `X2`, a bolted
  fault from `X2` to the reference or from `X1` to the primary, `x_over_r`
  from `X2` to the reference and a current source from the reference into
  `X2` are `IslandCommonMode`; across `X1-X2` the driving point is `Z_leak
  || Z_load` and a bolted fault is `240 / Z_leak`, each to `1e-12`; a unit
  with both windings ungrounded and no source is two isolated islands
  (gauges `H1` and `X1`) with every voltage and current exactly zero when
  it has a magnetizing branch, and `NumericalRankLoss` on `H2` and `X2`
  (not lossless) without one, since leakage alone is rank one over the
  two gauged windings;
- App. B.1 on a 2,000 kVA, 13.8 kV delta / 480 V grounded-wye Dyn1 bank of
  single-phase cores on an infinite bus, reactive `%Z`: the three-phase
  bolted fault is 41,837 A at 5.75 %, 45,229 A at 5.319 %, 47,491 A at
  5.319 % and 1.05 pu (C57.12.00 regime inputs), 46,486 A and 48,810 A at
  5.175 % (UL 1561 regime inputs), each its closed form `pu I_FL / z` to
  `1e-9`; the line-to-ground fault equals it; with a 1,500 kVA motor group
  (`X''d` 0.17 pu, no-load prefault) 52,450 A, 55,842 A and 58,634 A;
- every clock number with every connection pair: the 24 admitted ones put
  the open-circuit low side at `-120 p - 30 clock` degrees (line to
  neutral) or `+30` more (line to line) at rated magnitude to `1e-12`,
  with the low side a gauge island and the assembled matrix
  `ComplexSymmetric`; the 24 others and clock 12 are refused; the Dyn1 and
  YNd1 cores carry the documented windings, and a YNyn0 bank's cores carry
  a third of the rating and test base at `V / sqrt 3`;
- YNd1 and Dd0 with the delta secondary ungrounded: a three-phase fault
  across its lines (as fault branches, and as ideal connections whose
  currents come from KCL) is 41,837 A, the constraint-stamped solve agrees,
  and a ground fault there is `IslandCommonMode`;
- core types: three-limb without zero-sequence data is `MissingInput`, with
  or without a delta; five-limb and shell carry their note and the stamp of
  the single-phase bank;
- seven malformed banks, each refused with its typed error;
- zero sequence (slice 3): a zero-sequence voltage added to a Dyn1 bank's
  high-side sources moves no low-side voltage, and through YNyn0 it
  arrives at the turns ratio to `1e-12`; a line-to-ground fault at `X1`
  leaves Dyn1's high-side line currents with no zero sequence (`H2`
  carries nothing, `H1` and `H3` the fault at the core's ratio), and
  through YNyn0 a third of it returns at the turns ratio;
- the centre-tapped builder (slice 3): its factors form is the explicit
  B.2b model above bit for bit (point-to-point, 1.0/0.90 and 0.90/1.20
  halves) and takes each pair's own test taps (1.025/0.975 stamps); for
  any factors the 240 V fault is `240 / |Z_full|` (5,208.33 A) to
  `1e-12`; with factors and corner as inputs it gives App. B.2b's 11,574
  A, 6,076 A, 13,503 A and the point-to-point 10,127 A, each its closed
  form to `1e-12`; declared halves on their own test bases (one on half
  the rating, one at 75 C) stamp the factors form's values bit for bit,
  echo each base, and give unequal L1-N and L2-N faults at their closed
  forms; no half-winding data is `MissingInput`, and seven malformed
  units and an off-test-tap unit are refused;
- the echo (slice 3): a Dyn1 core's one pair echoes `%R`, `%X` and a third
  of the bank's test base, and every nodal and constraint-stamped report
  of a network with a coupled unit names `COUPLED_UNIT_PREDICATE`, a
  network without one does not;
- X/R and the peak: a two-winding unit is X/R 3 both ways and
  `exact(single_rl)`; with magnetizing on the faulted side it is
  `ShuntAdmittance{t1}`, the complex ratio moves (3.0003) and the separate
  ratio is the unmagnetized one bit for bit; three
  pairs of different X/R give `SeveralRatios{t1, t1}`; the 1.0/0.90 unit
  and a zero-R unit are `not_separable` in the resistance network, naming
  the unit;
- sixteen malformed units, each refused with its typed error, and no
  refusal text holds an L-5 claim word.

`tests/prepare.rs` (B-W1-ACNET-13 slice 2) logs one JSONL verdict per
case, on App. B.1's switchboard (phase a: 277 V behind the 2,000 kVA
unit's 5.75 %) with its 1,500 kVA motor group (`X''d` 0.17 pu) declared
as a motor on a 500 kVA, 0.85 PF constant-impedance running load:
- O1, no-load prefault: `E''` is the source EMF, `i_pre` is zero, and
  the bolted current by compensation is `E/z_T + E''/z''` (`1e-12`),
  B.1's printed 52,450 A to the ampere; the record lists `v`, `x`, `m`
  in order, the linear two `AsDeclared`, every justification non-empty;
- O1, solved prefault: `v_pre`, `i_pre` and `E'' = v_pre + z'' i_pre`
  equal the closed-form divider (`1e-12`); the prepared network solves
  back to `v_pre` and the running current; the bolted current is
  `E/z_T + E''/z''` and both it and the motor's share are below the
  no-load case's;
- a constant-power load beside the group: as an impedance it draws its
  declared `S` at `v_pre` (`1e-12`) and the prepared network solves back
  to `v_pre`; omitted, it is absent; kept, it is stamped as declared and
  `factor` is `OutsideCompensationDomain` naming it; an idle load is
  left open (`z_ohm: None`);
- O0: compensation on the prepared network equals direct insertion of a
  `0.01 + j0.002` ohm fault, voltage and element currents (`1e-12`);
- refusals, each typed: an undeclared load; a motor in each of the three
  later regimes (`decrement_data`), refused before the prefault solve
  (with cancellation already requested, the refusal is still
  `decrement_data`, not `Cancelled`); an unknown element, a non-ZIP
  element, a load declared twice, a load declared as a load and a motor;
  a motor `z''` zero, NaN or with negative resistance; a constant-power
  load below its minimum under `NoLoad`; cancellation before the
  prefault solve;
- no justification or refusal text holds an L-5 claim word (14 texts).

`tests/nonlinear_fault.rs` (B-W1-ACNET-13 slice 3) logs one JSONL verdict
per case, on B.1's phase a with a 100 kW + 20 kvar current-limited source
limited to 400 A at the bus (knee 254.95 V):
- R04: the solved prefault records the source delivering `S` at `v_pre`
  (`1e-9`), its limit inactive (367.37 A). A fault through 0.002 ohm at
  the bus activates the limit (unlimited current over three times the
  limit), and the bus voltage equals the closed form of KCL with the
  limited current `k V / |V|`, `k = i_limit_a conj(s_va) / |s_va|`
  (`1e-9`): `r = |V|` solves `|r Y - k| = |E / z_T|`. The branch current
  is `V / z_f`. The same source as a linear Thevenin equivalent (same
  prefault state, `j0.2` ohm) by one-shot compensation delivers
  1,535.30 A, above the limit, at a different bus voltage;
  compensation on the prepared network is `OutsideCompensationDomain`
  naming the source;
- an inactive limit (a bolted fault behind `0.1 + j0.05` ohm) delivers
  `S` (`1e-9`), and KCL at the bus closes;
- the kink: behind `0.03 + j0.015` ohm the limit is active, 1.1 % over
  the knee, and behind `0.035 + j0.0175` ohm inactive, 0.4 % under it
  (both chosen with an independent scalar iteration). Each is solved by
  the fixed point and by Newton alone (`fixed_point_max_iterations` 0),
  which must report its own stage and a nonzero count (Newton at most 4:
  quadratic convergence on the limited law's exact Jacobian takes 3 on
  each side, where a wrong one took 6 or 7), and each meets the law: the
  closed form on the active side, `S` on the other;
- a kept constant-power load absorbs its declared `S` at its faulted
  voltage (`1e-9`); as a constant impedance at prefault it absorbs over
  1 % less; on that linear prepared network the nonlinear fault solve
  equals compensation, voltage and branch current (`1e-9`, O0);
- under `NoLoad` the source's record has `v_pre` the source EMF and
  `i_pre` zero, and the same fault meets the closed form;
- refusals, each typed: a bolted fault at the source's terminals
  (`CurrentLimitedSourceAngleUndefined`); a frozen limit; an undeclared
  source; the source declared as a load, as a motor, or twice; a control
  on an impedance; a zero or NaN limit and a zero `s_va`; `solve` and
  `trace_load_family` given the source; more than `MAX_CONDUCTORS`
  branches; a branch id already used; cancellation;
- the method and domain labels, and no label, justification or refusal
  text holds an L-5 claim word (10 texts).

`tests/factor_reuse.rs` (B-W1-ACNET-13 slice 4) logs one JSONL verdict
per case, on B.1's phase a feeding a 30 m two-conductor copper segment
(`segment_impedance`, resistivity `1.724e-8` ohm m at 20 °C):
- the same network, cloned or rebuilt from the same inputs, reuses the
  factor, and a far-end bolted fault from it is bitwise the fault from a
  fresh factor; a reordered declaration reuses it too, with the same
  bitwise result;
- the segment at 90 °C (resistivity by the linear coefficient 0.00393 per
  kelvin, test input) is `Element { id: "seg" }`, and the stale factor's
  fault current differs from a fresh factor's;
- the frequency (60 to 50 Hz, named before the segment's moved
  reactance), the source's EMF, an impedance, a coupled unit's tap (its
  pair restated at the new tap), the source as a Thevenin equivalent, a
  closed switch and an added element are each refused, typed;
- a presented network with a ZIP load is `NonlinearElement`;
  cancellation; no refusal text holds an L-5 claim word.

`tests/islands.rs` (FE B-W1-ACNET-05), one JSONL verdict per case:

- The lost service neutral (App. B.2, and B.2a at 25 and 1 ohm, nominal and
  at 1.05 pu), against the closed divider to `1e-12` and the appendix's
  printed volts and amperes; a delta load with one phase open, whose free
  terminal is the midpoint of the other two.
- R07: an isolating unit's ungrounded secondary is an ungrounded subnetwork
  with no bond, or with the opened bond switch as its cause; Thevenin at its
  terminal is `IslandCommonMode`. Equal 1 Mohm paths from each line give it
  an earth reference: the lines stand at plus and minus half the line
  voltage, and Thevenin there is computed.
- A dead bus behind an open breaker holds `V^2 / (w X_c)` in its capacitor;
  without the earlier solve that is a missing input, and an inductor in its
  place stores nothing. A balanced delta bank holds `1.5 C V_LL^2`, half the
  sum of its capacitors' own largest values. A branch's shunt admittance
  counts at both ends.
- A conductor coupled by a mutual term to an energized one is not dead; with
  the term removed it is. A unit behind an open primary switch is one dead
  set that names its floating side.
- The neutral-current falsifier (App. B.6): zero for three equal loads, and
  one phase's current for one and for two loaded phases.

`tests/motor.rs` (FE B-W1-ACNET-04C), one JSONL verdict per case:

- A 460 V motor behind a line against its circuit written again in the test:
  locked rotor, running at 2.2 % slip (18.89 A at -33.68 degrees, computed
  apart from this code), a supply with 3 % negative sequence and a common
  part, one line open, and a supply turning backwards.
- At 3 % negative-sequence voltage it draws 24 % negative-sequence current.
  Planted: the balanced equivalent, `Z_1` in every phase, shows 3 %.
- The power absorbed is the stator, core and rotor losses and the converted
  power, to `1e-9`, with and without core loss.
- Each malformed motor, and each fault study of a sound one, is refused.

`tests/stall.rs` (FE B-W1-ACNET-04C), one JSONL verdict per case:

- One motor's two states against the closed divider, and six in-band motors
  on a feeder against all 64 sets, solved one by one in the test.
- Planted for the bracket: two motors on a shared neutral and a switched
  capacitor, where the iterations alone would miss states, are enumerated,
  with the reason.
- A motor dragged below its stall voltage by its neighbours' stall is a
  cascade; a state with no equilibrium is named and leaves the enumeration
  open; each malformed model is refused, and cancellation is honoured.
- Followed up from no load, the feeder has the same states with the branch
  named, a state whose family folds is unsolved with the nose, and a network
  with a fold in every state has a report without one.

`tests/sequence_source.rs` (FE B-W1-STUDY-03), one JSONL verdict per case,
for `Z0` zero, below `Z1` at another angle, equal to it and above it:

- bolted three-phase, line-to-line, line-to-neutral and two-line-to-neutral
  faults at the terminals against the sequence formulas; the line-to-neutral
  fault is 1.5 times the three-phase one at `Z0 = 0` and equal to it at
  `Z0 = Z1`;
- an unbalanced load on a neutral that is not the reference, against the
  stated terminal law, and the same source as ideal EMFs behind its coupled
  3 x 3 matrix;
- X/R both ways, the multimode refusal and each refusal of a malformed source.

`tests/regulated_generator.rs` (FE B-W2-GEN.1), one JSONL verdict per case:

- a balanced load swept from a tenth of the derated power to just below it,
  at the set voltage in two solves, and the limit active just above it; the
  same machine behind the EMF of the first load does not hold the voltage;
- each of the two limits active without the other;
- a line-to-neutral and a line-to-line load against the sequence networks
  solved by hand, and constant-power loads against `conj(S / V)`;
- a loaded motor at the slip it has on ideal sources, and one at standstill
  refused;
- each refusal of a generator, a network and the controls.

`tests/motor_start.rs` (FE B-W2-GEN.3), one JSONL verdict per case:

- the dip behind `X'd` and `X''d` against the closed form, with a load that ran
  before and a feeder to the motor, and against the regulated terminals;
- a datasheet curve that is deeper, one that is not, and one that ends below the
  step;
- a load of constant power and a motor that runs at its load;
- each malformed start.

`tests/droop.rs` (FE B-W2-GEN.2), one JSONL verdict per case:

- two machines on one bus against the closed form of their droops, with an
  impedance load, a constant-power load and a motor that carries its load;
- the negative sequence of an unbalanced load split by impedance;
- two machines with a line between them, each on its droop, and the power balance
  from the node voltages;
- the refusal without a droop, a share above the capability, each malformed value,
  a third source and too few steps.

`tests/generator_fault.rs` (FE B-W2-GEN.2), one JSONL verdict per case:

- a bolted three-phase fault at the terminals against the classical decrement at
  once, after a cycle, after 0.1 s and at last; behind a reactance against
  fs-phs's state equation integrated in fourth-order steps;
- line-to-line and line-to-neutral faults against the sequence formulas;
- PMG and AREP at the datasheet's current for its time and at the regulator's
  voltage in a far fault; a shunt machine that collapses, asks for its ceiling
  and holds with one that is high enough;
- a loaded machine whose motor feeds the fault in the first cycle and not later;
- each refusal.

`tests/inverter.rs` (FE B-W2-PV.2), one JSONL verdict per case:

- a motor at standstill behind a feeder, against its impedances by hand: the
  voltages where the figure for the start's duration covers it, and the demand
  and limit without a voltage where it lasts longer or two motors start;
- an unbalanced split-phase load against Ohm's law, and the same load with a DC
  side just above and just below it;
- a loaded motor that finds its slip on the island;
- a grid-following inverter at its current limit, at its array's power, free of
  both, and beside a grid-forming one that it relieves or charges;
- each refusal of a value and a network.

`tests/multimode.rs` (FE B-W1-ACNET-14), one JSONL verdict per case:

- Counterexample E against App. B.16: 1.381321159, where the single-branch
  factor of the same network is 1.014579196; the single R-L factors
  1.241760572, 1.477393064 and 1.856621909 at X/R 2, 4 and 20, and the
  bisection of `single_rl_peak_factor` from X/R 1e-3 to 1e4.
- Three sources of unequal X/R and angle with a load, each current against
  its closed form on a 1e-4 rad grid. The load peaks at the instant of
  closing.
- Two mutually coupled conductors into a fault impedance, against fs-phs's
  matrix exponential of the hand-written loop equations: equal at the
  reported time and angle, and exceeded at none of 48 closing angles.
- A coupled unit with a core branch and a load against its equivalent
  circuit; a line-to-line fault on an ungrounded winding; a loop with no
  resistance and one with no inductance; a balanced fault's three closing
  angles; a ring of bolted branches; element order.
- Each cause outside the domain, planted beside a network without it; the
  state cap, bad controls, cancellation, and a search cut short, whose bound
  still holds.

## No-claim boundaries

Harmonic results are of prescribed currents on a linear network (tier H0): the
loads do not respond to the harmonic voltages, a resistance the caller did not
supply at the harmonic frequency is held, and a resonance narrower than the
spacing of the band samples can be missed.

A small residual shows only that the linear algebra closed. Nothing here is
evidence that any real installation's impedances, ratings or topology are
right (a configuration of units is not evidence that a real bank is so
connected, or that a grounding is permitted), that the linear single-frequency model applies (no saturation,
arcing, transients or temperature dependence), or that any
design is acceptable under any code or listing. Fault-model preparation
applies the caller's declared representations and the stated `E''`
formula; it is not evidence that a constant-impedance or subtransient
representation is right for any real load or machine, and it prepares
motors for the first cycle only. Decrement data for later regimes,
frozen or solved controls under the fault and the nonlinear fault solve are
later landings (B-W1-ACNET-13 and after) and are refused, never approximated. A coupled unit is the
declared pairwise `%Z` stamped at one frequency: no saturation, inrush,
core loss beyond the stated linear shunt, zero-sequence magnetizing path
or temperature correction of resistance (it is used at its stated
reference temperature). It chooses no half-winding factors, tolerance
corners or taps; those are the caller's. A centre-tapped unit's factors
form makes the half-to-half pair consistent with the nameplate; that is
a property of the model, not evidence of any real unit's half-winding
impedances. A three-phase bank is three independent cores: a five-limb or
a shell unit is stamped that way with a note, which models no coupling
between its limbs, and a three-limb unit needs its zero-sequence data. A
gauge island's voltages are relative to its gauge node; no
ground-referenced quantity is reported for it. A gauge island is a set
of nodes with no path to the reference or an ideal source (a shunt matrix
whose rows sum to zero, up to 1e-12 of their terms, is none), linked by
windings or by nothing, not an islanded study (a network section on its
own sources). An isolated island with no source inside it is reported at
zero, which discharges nothing: `island_report` gives what its capacitors
held before the switching, from the caller's solve of that state. When that
energy leaves is a transient question, not answered here. A de-energized
set's zero is of the declared network: a voltage induced through a coupling
nobody declared is not claimed to be zero. A likely cause is read from the
declared switches and feeders, not a diagnosis of an installation.
An induction motor is one cage with constant parameters: no deep-bar or
double-cage effect, saturation, skew, friction or windage. A current at a
stated slip is not evidence of how a real motor settles under unbalance. In a
prepared fault its EMFs are those of the first cycle and do not decay, and its
impedance is the stated one or the circuit's, not a measured one. Stall
states are a static envelope over self-consistent states: not which of them
occurs, how long one lasts, or whether it is dynamically stable, and the
voltages and locked-rotor impedance they rest on are the caller's.
`RankLoss` is a numerical refusal, not a physical diagnosis: its
condition estimate is a lower bound (never a certified one), its
terminals are where the computed near-null vector is large, and
`lossless_resonance_suspected` is a hint. A nonlinear
steady state is an equilibrium that meets the stated tolerances
(`equilibrium_found`). It says whether it lies on a traced branch
(`branch_id: undetermined` from `solve_nonlinear`), and
nothing about whether it is dynamically stable (`dynamic_stability:
not_assessed`) or whether a real load follows a ZIP law. A
`NonConvergence` refusal says only that this iteration did not settle,
never that no equilibrium exists. `upper_voltage_continuation` names the
branch of one family, traced from no load with every ZIP load scaled
together and every other element held; it is not a stability claim.
`fold_indicated` is a fold of that one family. It claims neither a
dynamic collapse nor that no other admissible operating state serves the
load (no W1 method establishes `global_nonexistence`). Two folds within
one step are not resolved: `max_step` bounds the step. A requested level
within the nose tolerance of the nose may be reported as a fold, or
refused. A fault result is one-shot compensation of the network as
declared (`as_declared(fixed_linear)`): it is exact only if every element
is fixed and linear, its prefault state is the declared network's own
steady state, and it claims no time regime, decrement, arcing fault,
protective-device action or equipment duty. A Thevenin equivalent is the linear
network's own, at its one frequency: an ideal source in it is an infinite
bus, a Thevenin source's impedance is whatever the caller stated (a
motor's X''d among them), and `|V_open / Z|` is a bolted-fault current only
within that model. It says nothing about decrement, time regime or
equipment duty. An ideal constraint's
`Computed` current is what KCL forces through an ideal element; a real
bond, jumper or switch has impedance, and how current divides around a
loop of real bonds is a question for their impedances, which this crate
answers only when they are stated as elements.

The sequence functions are ratios of phasors. They do not say what
unbalance any machine or load tolerates, and they compare nothing with a
limit: a limit, and which definition it uses, is the caller's.

Both X/R values are ratios of one linear network's impedances at its one
frequency. Neither says which definition a code or listing procedure needs
(FE's call), nor anything about a peak, decrement, time regime or device
duty. A separate-R/X refusal is a statement about the reduction, never a
physical finding about the network.

`peak_equivalent_xr` is a single-branch factor applied to a linear network
at one frequency, from zero prefault current. `exact(single_rl)` says only
that the network is that model under its declared initialization. It is
never the multimode peak (`peak_multimode`), a device current (FS-K21a), or
a listing or test-standard multiplying factor (FE's), and it says nothing
about time regimes, AC decrement or protective-device duty.

`peak_multimode` is the peak of the declared linear network, whose `R` and
`L` are constant at their values at the solve frequency, with every source
at a fixed magnitude and one shared closing angle. It has no AC decrement,
current limit, capacitance, core saturation or inrush, arc, staggered pole
closing or protective-device action. It is not a device's let-through or
test current (FS-K21a), a rating, or a finding about equipment. Its bound
covers the search and the steady residual, not the rounding of the decay
rates, which is not enclosed.

The `line` kernels assume straight, round, nonmagnetic conductors with
current uniform along each segment. Their AC resistance is skin-only unless
the caller asks for the proximity effect (`ProximityModel::Multipole`), which
is compared with the 1915 measurements of Kennelly, Laws and Pierce on solid
copper wires, and with no measurement of stranded ones. The GMD substitution
leaves an end correction of order `r / l`. Segments of one route are not
coupled to each other: per-segment stamps hold for a bundle whose currents
close inside it, and `bundle_current_imbalance` reports how far a solve is
from that. A return outside the bundle needs inter-segment coupling
(B-W2-LINE-REMOTE). This crate takes resistivity as a number and never
reads a material card. Stranding factors and arrangements are the
caller's statements, never defaults. The GMD validity tolerance is the
caller's too. Several things live in fs-cli's `acnet` verb, in its `line`
and `remote_return` element kinds:
- card resolution at the operating temperature;
- App. B.3 at each card point, and the refusals outside each card's span;
- the descriptor-level refusals: magnetic raceway, random in conduit and
  undeclared remote-return geometry.
fs-cli's CONTRACT documents them.
