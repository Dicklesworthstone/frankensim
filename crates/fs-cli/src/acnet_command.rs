//! `frankensim acnet <network.json>`: the linear AC phasor network solve
//! (fs-acnet, FS-K1) behind a file-driven JSON interface.
//!
//! The request must declare its phasor convention; any convention other
//! than RMS `exp(+j w t)` is refused (`acnet.convention_mismatch`), never
//! converted silently. Complex values are `[re, im]` pairs in SI units.
//!
//! A `line` element is an FS-K3 bundle segment. Its resistivities come from
//! the `--materials` card packs at each conductor's stated material state.
//! A `remote_return` element is a declared return outside the bundle,
//! stamped as a labelled resistive bound (see [`line`]).
//!
//! `thevenin` and `faults` ask for Thevenin equivalents and faults on the
//! network, all from one factorization, and a `subtransient_source` is a
//! machine's X''d on its own basis (see [`study`]).
//!
//! `xr` asks for X/R and the single R-L peak at driving points, and
//! `unbalance` for the voltage unbalance of three line voltages in the
//! receipt's steady state (see [`derived`]). A request without either
//! block keeps its receipt byte for byte.
//!
//! A `zip_load` element and the request's `nonlinear` block of solver
//! controls give the nonlinear steady state (see [`nonlinear`]). A request
//! without the block keeps the v1 receipt and diagnostics byte for byte.
//! The `continuation` block, beside it, traces the load family from no load
//! instead (see [`continuation`]); a request without it keeps its receipt
//! byte for byte.
//!
//! `coupled_unit`, `three_phase_bank` and `centre_tapped_unit` elements are
//! fs-acnet's coupled units, read into its own builders (see [`coupled`]).
//! A request without one keeps its receipt byte for byte.
//!
//! A `sequence_source` element is fs-acnet's three-phase source with its own
//! zero-sequence impedance (see [`sequence_source`]).
//!
//! A `regulated_generator` element is fs-acnet's three-phase machine whose
//! regulator holds its terminal voltage (see [`generator`]).
//!
//! A `grid_forming_inverter` element holds the voltages of an island up to a
//! current, and a `grid_following_inverter` delivers a power beside a source
//! that sets the voltage (see [`inverter`]).
//!
//! A `current_limited_source` element is fs-acnet's constant-PQ source with
//! a current limit, which needs the `nonlinear` block (see [`nonlinear`]).
//! The `peak_multimode` block adds each fault's multimode peak currents
//! (`multimode.rs`).
//!
//! The `regulation` block settles the taps of the network's step regulators
//! first (`regulator.rs`); every other block is then of the settled network.
//! The `shaft_loads` block does the same for the slips of motors that state
//! the power they convert (`shaft.rs`).
//!
//! The `fault_preparation` block prepares the network for its `faults`: each
//! load's, motor's and limit's fault representation, declared, and the
//! faults by one-shot compensation or, outside its domain, by the nonlinear
//! fault solve (see [`prepare`]). A request without either keeps its
//! receipt byte for byte.
//!
//! The `islands` block adds fs-acnet's report of the node sets no source
//! reaches and of the islands with no path to the reference (see
//! [`islands`]). A request without it keeps its receipt byte for byte.
//!
//! The `stall` block asks for the self-consistent stall states of a network
//! with motors, in place of its one steady state (see [`stall`]). Beside
//! `continuation` it follows each of them up from no load.
//!
//! The `steady_states` block adds the distinct steady states that Newton
//! reaches from several stated starts (see [`states`]). A request without it
//! keeps its receipt byte for byte.
//!
//! The `thermal` block finds the temperatures of the conductors whose cables,
//! raceways and surroundings it states; every other block is then of the
//! network at those temperatures (see [`thermal`]). A request without it keeps
//! its receipt byte for byte.
//!
//! The `harmonics` block adds the harmonic currents that stated loads draw,
//! solved at every order they state (see [`harmonic`]). A request without it
//! keeps its receipt byte for byte.

mod continuation;
mod coupled;
mod derived;
mod dynamics;
pub(crate) mod extremum;
mod generator;
mod generator_fault;
mod harmonic;
mod inverter;
mod islands;
mod line;
mod load_share;
mod motor;
mod motor_start;
mod multimode;
mod nonlinear;
mod prepare;
mod regulator;
mod sequence_source;
mod shaft;
mod stall;
mod states;
mod study;
mod thermal;

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read as _;

use crate::json_read::JsonValue as J;
use crate::{CommandOutput, exit};
use fs_acnet::{
    AcNetError, BackendKind, ContinuationControls, ContinuationOutcome, Element, ElementCurrents,
    ElementKind, ElementResult, FaultPreparation, FoldIndicated, IndeterminateReason,
    NetworkReport, NetworkSpec, NonlinearControls, PhasorConvention, Symmetry, UncertaintyState,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;
use fs_qty::semantic::{PhasorAmplitude, PhasorTimeSign};

const RESULT_SCHEMA: &str = "frankensim.cli.result.v1";
const DIAGNOSTIC_SCHEMA: &str = "frankensim.acnet.diagnostic.v1";
const REQUEST_SCHEMA: &str = "frankensim.acnet.request.v1";
const MAX_INPUT_BYTES: u64 = 16 * 1024 * 1024;
const NO_CLAIM: &str = "Linear single-frequency phasor solve of the stated network. Small residuals show the linear algebra closed; they are not evidence that the impedances, topology or model match any installation, nor any code or listing finding.";
const KINDS: [&str; 21] = [
    "impedance",
    "series",
    "line",
    "remote_return",
    "thevenin_source",
    "sequence_source",
    "regulated_generator",
    "grid_forming_inverter",
    "grid_following_inverter",
    "subtransient_source",
    "ideal_source",
    "current_source",
    "ideal_connection",
    "switch",
    "zip_load",
    "current_limited_source",
    "coupled_unit",
    "three_phase_bank",
    "centre_tapped_unit",
    "induction_motor",
    "step_regulator",
];

const HELP: &str = "frankensim acnet <network.json> [--materials <card.fsmcdpk>]...\n\nSolves the sinusoidal steady state of a phasor network (fs-acnet): linear, or nonlinear\nwith ZIP loads or current-limited sources.\nRequest fields: schema (\"frankensim.acnet.request.v1\"), frequency_hz,\nconvention {time_sign: \"plus_j_omega_t\"|\"minus_i_omega_t\", amplitude: \"rms\"|\"peak\"},\nreference, nodes [names], elements [{id, kind, ...}], tolerances?, thevenin?, faults?, xr?,\nunbalance?, nonlinear?, continuation?, fault_preparation?, islands?, stall?, steady_states?, peak_multimode?,\nregulation?, shaft_loads?, thermal?, harmonics?.\nKinds: impedance {a, b, z}; series {from, to, z (k*k), shunt_half?};\nline {from, to, length_m, raceway, arrangement, conductors, proximity? (not_modelled|multipole)};\nremote_return {a, b, resistance_ohm, geometry};\nthevenin_source {pos, neg, emf, z}; ideal_source {pos, neg, emf};\nsubtransient_source {pos, neg, x_d_pp_pu, base_kva, base_v}: z = j x base_v^2 / (1000 base_kva),\n  E'' = the no-load prefault voltage across it (as_declared);\ncurrent_source {from, to, current}; ideal_connection {a, b}; switch {a, b, closed};\nzip_load {a, b, v_ref_v, s_ref_va, zip_p [z, i, p], zip_q [z, i, p], v_min_v}: every field required.\ncurrent_limited_source {pos, neg, s_va, i_limit_a}: delivers s_va out of pos with |I| at most\n  i_limit_a (proportional limiting); not an inverter response envelope; needs nonlinear.\ncoupled_unit {s_rated_va, windings [{id, pos, neg, v_rated_v, tap}], leakage [{windings [a, b],\n  r_pct, x_pct, base {s_va, taps [a, b], reference_temperature_c}}], magnetizing? {winding,\n  g_pct, b_pct}}: one core, every pair's %Z on its own test base;\nthree_phase_bank {s_rated_va, high, low, clock (0-11), core (single_phase | three_limb |\n  five_limb | shell), r_pct, x_pct, base, magnetizing? {side (high | low), g_pct, b_pct,\n  zero_sequence? {r_pct, x_pct}}}, each side {lines [3], connection (wye, with neutral | delta),\n  v_line_v, tap}: cores {id}.a, .b, .c, and with zero_sequence their shared branch {id}.m; a\n  three_limb wye-wye bank without it is refused (acnet.missing_input);\ncentre_tapped_unit {s_rated_va, high [2], v_high_v, high_tap, low [X1, X2, X3], v_half_v,\n  low_tap, r_pct, x_pct, base, halves, magnetizing?}: windings H, X1X2 and X2X3; halves is\n  {declared {h_x1x2, h_x2x3, x1x2_x2x3: {r_pct, x_pct, base}}} or {factors {x1x2, x2x3: {k_r,\n  k_x}}}; without halves it is refused (acnet.missing_input, input half_winding_impedance).\n  fs-acnet checks every value; nothing is defaulted. A receipt with a coupled unit adds\n  coupled_units (each pair as stamped: z_pu on the unit's rating beside its r_pct, x_pct and\n  base; leakage_passive), banks (cores, notes) and gauge_islands ({gauge, nodes, link}: voltages\n  relative to the gauge node; link windings or isolated). A receipt whose network has an\n  isolated island (no path to the reference or an ideal source) adds gauge_islands alone.\nsequence_source {lines [a, b, c], neutral, emf_v [3], z1_ohm, z2_ohm, z0_ohm}: three EMFs behind\n  Z1 and (Z0 - Z1)/3 in the neutral, exact for any z0_ohm; z2_ohm must equal z1_ohm\n  (acnet.bad_sequence_source). The receipt adds sequence_sources.\nregulated_generator {lines [a, b, c], neutral, set_line_v, rated_line_v, z2_ohm, z0_ohm,\n  derated {apparent_va, power_w}}, with the block voltage_hold {voltage_tol_v, max_solves}: the\n  network's one source, a machine whose regulator holds the positive-sequence terminal voltage at\n  set_line_v. derated is its capability at the site; without it acnet.missing_input. A load\n  above it is acnet.generator_limit_active, with no voltage. The receipt adds\n  regulated_generator. A steady state only: motors must run, and a study of another state or\n  frequency beside it is acnet.unsupported.\n  Two to eight of them state droop {no_load_hz, hz_per_w, v_per_var} and take the block\n  load_share {voltage_tol_v, frequency_tol_hz, max_iterations} instead: one frequency, and each\n  voltage by its reactive power. Without a droop acnet.unsupported_configuration.\n  motor_start {datasheet {...}, starting, elements, reactance transient|subtransient} beside\n  voltage_hold: the named motors at slip 1 on the EMF of the state without them, behind X'd or\n  X''d, or at the datasheet's dip_curve when that is deeper. The receipt adds the dip at each.\ndynamics {motors [{element, pole_pairs, inertia_kg_m2, load_torque_nm [[rad/s, N m]]}],\n  generator?, regulators?, disconnected, events [{time_s, connect|disconnect|source, emf_v?}],\n  watched, state_of_charge?, initial_states [{id, from equilibrium|carried, slips?}],\n  settled {over_s, within}, horizon_s, sample_s, tolerance, emf_tol_v, max_solves}: the course\n  of the motors' speeds, a generator set and the taps from each start. The receipt adds the\n  samples, the dips and dynamic_stability assessed: settles, does_not_settle or leaves_domain.\n  The other outputs are of the network at the first start and stay not_assessed.\n  generator_fault {datasheet {...}, field held|excited, shunt_field_ceiling_v?, voltage_tol_v,\n  times_s, elements} beside faults and fault_preparation: the generator behind X''d, then X'd,\n  then what its excitation (shunt, PMG, AREP) keeps up behind Xd. Each fault gives the states\n  chosen and the currents of its branches and of the named elements at each time; null past the\n  datasheet's sustained time.\ngrid_forming_inverter {system single_phase_2wire|split_phase_3wire|wye_4wire, lines, neutral,\n  line_to_neutral_v, continuous_a, surge [{current_a, duration_s}], dc?}, with the block\n  island {duration_s: a number, or null for ever}: the network's one source of voltage. A line\n  current above the datasheet's figure that lasts duration_s is\n  acnet.source_current_limit_exceeded with the demand and the limit, and no voltage. The\n  receipt adds island.\ngrid_following_inverter {pos, neg, setpoint_va, current_limit_a, dc?}: delivers setpoint_va up to\n  its current limit; needs the nonlinear block. The receipt's grid_following_inverters say\n  whether the current or the DC side limits each.\n  dc {efficiency, available_w | array {card, modules_per_string, strings, cell_temperature_k,\n  irradiance_w_m2}}: card as pv-array takes it. More active power than an island's dc has is\n  acnet.source_power_exceeded.\ninduction_motor {lines [a, b, c], stator_ohm, magnetizing_ohm, rotor_ohm, slip}: the per-phase\n  circuit at the solve frequency, lines in the motor's own rotation, slip from -1 to 1 but not 0 (1 is a\n  locked rotor); its negative-sequence impedance is at slip 2 - s. The receipt adds motors\n  {id, slip, both sequence impedances and currents, rotor losses, converted_w}. converted_w in\n  place of slip has the slip solved for that power (shaft_loads). A fault study of a\n  motor needs fault_preparation, and xr without it refuses one.\nstep_regulator {source, load, common, ratio_per_step, tap, z_ohm}: an autotransformer of ratio\n  1 + tap ratio_per_step from source to load, both to common, with z_ohm on the load side.\n  Linear at its stated tap; regulation settles the tap.\nnonlinear {voltage_tol_v, power_tol_va, fixed_point_max_iterations, anderson_depth,\n  newton_max_iterations}: required with a zip_load or current_limited_source, nothing\n  defaulted; the fixed point (Anderson), then Newton (Armijo); the receipt adds nonlinear\n  {stage, iteration counts, controls, achieved values, equilibrium_found, branch_id,\n  dynamic_stability}. With faults it needs fault_preparation; it cannot be combined with\n  thevenin or a subtransient_source, nor with xr.\ncontinuation {initial_step, min_step, max_step, max_steps, nose_load_factor_tol}: only with the\n  nonlinear block, nothing defaulted; traces the load family from no load (every zip_load\n  scaled, current sources held) instead of solving directly. Exit 0 for both outcomes, named\n  by continuation.outcome: reached (the nonlinear receipt with stage continuation and\n  branch_id upper_voltage_continuation, plus continuation {family, trace, controls}), or\n  fold_indicated (no steady state of the stated network: continuation {nose_load_factor,\n  nose_voltage_v, critical_node, ..., nose_network}, the family member at the nose).\nthevenin [{id, terminals [nodes, at most 16]}]: v_open and the k*k z_ohm (rows).\nfaults [{id, branches [{id, from, to, z_ohm?}]}]: z_ohm omitted or [0, 0] is bolted;\n  each fault by compensation from one factor (method compensation_incidence,\n  fault_model as_declared(fixed_linear)), with terminal currents, branches,\n  redundant-constraint diagnoses and the post-fault voltages and element currents.\nfault_preparation {regime (first_cycle | interrupting | time_delayed | steady), prefault\n  (solved | no_load), loads [{element, representation (constant_impedance_at_prefault |\n  omitted | kept)}], motors [{element (the motor's zip_load or\n  induction_motor), z_subtransient_ohm}],\n  controls [{element, state (solved | frozen), justification}]}: every zip_load and\n  current_limited_source declared, nothing defaulted; needs faults, and refuses thevenin,\n  subtransient_source and continuation. An induction_motor is a motor, or a load that is\n  omitted; impedance \"constant_rotor_flux\" in place of z_subtransient_ohm takes the one its\n  circuit has while the rotor flux is unchanged. It becomes three sources {id}.a, {id}.b and\n  {id}.c to a node {id}.star. The faults and xr are of the prepared network, the faults by\n  compensation when it is linear, else solved with the branches inserted (each limit\n  active or not); the receipt adds fault_preparation {regime, prefault,\n  prefault_node_voltages, elements, route, no_claim}.\nxr [{id, at [p] | [p, q]}]: X/R at the driving point (p to the reference, or p to q) both\n  ways, complex_thevenin (X_th / R_th) and separate_rx (X_sep / R_sep, with the elements each\n  reduction shorted), and peak_equivalent_xr: each ratio's single R-L first-peak factor and\n  peak_a = factor sqrt(2) i_sym_a of a bolted fault there, labelled exact(single_rl) or\n  estimate(single_rl_equivalent) with its reason. A ratio or factor that does not exist is\n  {not_computed: <why>}, exit 0; each entry factors the network again.\npeak_multimode {max_states, max_evaluations, relative_gap}: needs faults, nothing defaulted; for each\n  fault, the largest instantaneous current of every element, fault branch and fault terminal, over\n  all time from closing and one closing angle shared by all sources, from the R-L network's own\n  modes and its prefault currents. Each has sym_rms_a, prefault_rms_a, peak_a, peak_bound_a (no\n  value is above it), factor = peak_a / (sqrt(2) sym_rms_a), time_s and closing_angle_deg. A\n  capacitance, a negative resistance, a current source, a kept nonlinear load or limit, and an\n  induction_motor are {not_computed: method_out_of_range, cause, element}; more loops than\n  max_states is {not_computed: unavailable}; exit 0 for both. The other peak is xr's\n  peak_equivalent_xr, of one equivalent branch.\nunbalance [{id, lines [a, b, c], rotation: abc | acb}]: the line-to-line set of the three line\n  voltages in the receipt's steady state, its magnitudes, max_deviation_ratio,\n  negative_sequence_ratio and sequences; {not_computed: no_steady_state} on a fold.\nislands {before_switching? [{id, closed}]}: de_energized (each node set no source reaches, with\n  its open_switches, the coupling its zero covers and excludes, and stored_energy) and\n  ungrounded_subnetworks (each energized island with no path to the reference, its likely_cause;\n  earth_referenced is not_computed). before_switching names each switch that was in the other\n  position before; stored_energy is solved in that state, and without it a set that holds a\n  capacitor says {not_computed, missing_input: prefault_state}. Not with continuation or\n  fault_preparation.\nregulation {regulators [{element (a step_regulator), tap_min, tap_max, setpoint_v, bandwidth_v,\n  line_drop_ohm}], max_tap_changes (1-10000)}: nothing defaulted ([0, 0] for no line-drop\n  compensation). From the stated taps, the regulator farthest outside its band moves one tap at a\n  time until each holds |V_load - V_common - line_drop_ohm I_out| within bandwidth_v / 2 of\n  setpoint_v, or is at the limit that stops it. Every other block, faults included, is then of the\n  network at those taps. The receipt adds regulation (each tap, at_limit, relay_v, regulated_v,\n  in_band). Taps that repeat, or outlast max_tap_changes, are refused\n  (acnet.regulator_non_convergence). Not with stall, continuation or subtransient_source.\nsteady_states {loads [zip_load ids], distinct_voltage_v}: only with the nonlinear block. Adds the\n  distinct steady states Newton reaches from the linear solve and from the solves with each named\n  load made 100 times heavier and lighter: states [{start, solve fields, unbalance}], reported_state (the\n  top-level one's index, or null), unsolved. exhaustive is always false. Not with\n  fault_preparation, islands, stall, regulation or harmonics; with shaft_loads each state has its own slips.\nshaft_loads {power_tol_w, max_solves (1-200)}: required with an induction_motor that states\n  converted_w (shaft load plus friction and windage, W, three phases), nothing defaulted. Each\n  such motor gets the smallest slip that converts its power within power_tol_w at the voltages\n  of the solved network; every other block is then of the network at those slips. The receipt\n  adds shaft_loads (each load_w, slip, converted_w). A power the motor cannot convert, or too\n  few solves, is refused (acnet.shaft_load_not_carried). Not with regulation, stall,\n  continuation or subtransient_source.\nthermal {enabled: true, temperature_tolerance_k, max_iterations (1-1000), damping (0-1],\n  cable {temperature_tolerance_k, max_solves, temperature_range_k [2]}, air_properties\n  [{temperature_k, conductivity_w_m_k, kinematic_viscosity_m2_s, thermal_diffusivity_m2_s}],\n  installations [{id, air_k, gravity_m_s2, exposure, emissivity, raceway?, uncertainty,\n  cables [{id, element (an impedance or series), conductor, length_m, conductor_diameter_m,\n  conductor_conductivity_w_m_k, layers, resistance_ohm_per_m [[K, ohm/m]], added_w_per_m}]}]}:\n  the conductor temperatures that agree with the currents. A conductor's resistance comes from\n  its cables, so its element states none. exposure is {kind: enclosed, surroundings_k} or\n  {kind: rooftop, sky_k, roof_k, sky_view, irradiance_w_m2, absorptivity, wind?}. Every other\n  block is then of the network at the estimate. The receipt adds thermal {estimate, upper,\n  bases, iteration_gain, controls}; upper takes every uncertainty row at its warmer end, and a\n  row left out is acnet.missing_input. iteration_gain describes the iteration only, and one\n  that does not settle is acnet.numerical_nonconvergence. Not with regulation, shaft_loads,\n  voltage_hold, continuation, steady_states, stall, islands, harmonics or\n  subtransient_source.\nharmonics {loads [{element, angle_reference? (fundamental_voltage | fundamental_current),\n  magnitude_normalization (per_fundamental | per_total_rms | per_rated | absolute_amperes),\n  rated_current_a (with per_rated), spectrum [{order, magnitude, angle_deg?}]}],\n  passive_loads? [{element (a zip_load), model (series | parallel)}],\n  background? [{element (a source), order, voltage_v, angle_deg?}],\n  domain {thd_v_max, individual_v_max, band_orders, band_samples (odd, 5-65),\n  nonlinear_share_screen?}}: harmonic current injection, tier H0. Each load draws its spectrum\n  from the linear network at every stated order (above 1, to 100). Every zip_load and\n  current_source is named, an empty spectrum meaning that it draws none. The receipt adds\n  harmonics: every element's currents at each order and its RMS over all, each series branch's\n  heating_w, and each load's harmonic voltages. {phasor: [re, im]} has every angle known;\n  {bound: m} is the largest magnitude over the unknown ones. A resonance within band_orders of\n  an injected order, or a voltage limit passed, is refused (acnet.harmonic_injection_domain).\n  Not with thevenin, faults, xr, continuation, fault_preparation, islands, stall,\n  peak_multimode, remote_return or subtransient_source.\nstall {motors [{element (a zip_load), stall_below_v, reaccelerate_at_v, locked_rotor_ohm}],\n  enumeration_cap (1-10)}: only with the nonlinear block, nothing defaulted; the network's\n  self-consistent stall states in place of one steady state. A motor below stall_below_v stays\n  on the network as its locked_rotor_ohm until its voltage reaches reaccelerate_at_v. stall.states\n  has each state's stalled motors, terminal voltages and solve fields; path is bracket, or\n  joint_enumeration with its reason; enumeration_closed is false at the cap or with an unsolved\n  state; stall_cascade_indicated lists each motor that others' stall pulls below its stall\n  voltage. With continuation each state is followed up from no\n  load, so it names its branch, and one whose loads meet a fold first is unsolved\n  (acnet.fold_before_demand). Not with fault_preparation, islands or unbalance.\nA line is one straight FS-K3 bundle segment (the from/to order is the conductor order):\n  raceway: none | nonmetallic (magnetic and nonmagnetic_metallic are refused);\n  arrangement {kind: explicit | flat | triplexed | cradled, pitch_m | insulation_thickness_m,\n    raceway_inner_diameter_m (cradled)}; random_in_conduit is refused;\n  conductors [{radius_m, position_m [x, y] (explicit only), stranding? {area_eff_m2, gmr_factor},\n    material {card: <64-hex card content hash>, state: [{name, value, kind}]}}].\nEach conductor's resistivity is resolved from its card, supplied with --materials, at its\nstated state; nothing is defaulted. A request with a line states\ntolerances {bundle_current_imbalance} for the GMD validity check.\nA remote_return is stamped as its resistance with zero mutual coupling, labelled\nremote_return_inductance: bound_resistive_only; its geometry {path_length_m,\ndistance_from_bundle_m} is required.\nComplex values are [re, im] in V, A, ohm, S (RMS). Only RMS plus_j_omega_t is computed;\nany other declared convention is refused.\nExit codes: 0 ok, 2 usage, 3 input, 4 refused, 130 cancelled.\n";

struct Failure {
    exit_code: u8,
    code: String,
    message: String,
}

fn bad(message: impl Into<String>) -> Failure {
    Failure {
        exit_code: exit::INPUT,
        code: "acnet.input".into(),
        message: message.into(),
    }
}

/// A request the verb understood and refuses to compute (exit 4).
fn refused(code: &str, message: impl Into<String>) -> Failure {
    Failure {
        exit_code: exit::REFUSED,
        code: code.into(),
        message: message.into(),
    }
}

fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `2^53`: from this magnitude up, not every integer is a binary64 value, and
/// strict canonical JSON refuses the number in every spelling (franken-building
/// `EmitStrict`, `canonical.number_out_of_range`; its `ReadShared` readers
/// refuse `[2^53, 1e21)`).
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

/// Shortest round-trip JSON number for the report field at `path`.
///
/// JSON has no non-finite numbers, and `null` in a number's place would be a
/// silent coercion, so a non-finite value refuses the whole run
/// (`acnet.non_finite_report`, exit 4) and nothing is written to stdout.
/// A finite value whose magnitude is at or above `2^53` refuses the run the
/// same way (`acnet.report_out_of_range`): strict canonical-JSON readers and
/// emitters refuse it, and rounding it to fit would change the number.
/// Negative zero is written as `0.0`: its sign carries nothing here, and
/// strict canonical-JSON readers refuse `-0.0`.
fn num(v: f64, path: &str) -> Result<String, Failure> {
    if !v.is_finite() {
        return Err(refused(
            "acnet.non_finite_report",
            format!("report field {path} is {v}, which JSON cannot carry; the run is refused"),
        ));
    }
    if v.abs() >= TWO_POW_53 {
        return Err(refused(
            "acnet.report_out_of_range",
            format!(
                "report field {path} is {v:?}, at or above 2^53 in magnitude; the run is refused"
            ),
        ));
    }
    let v = if v == 0.0 { 0.0 } else { v };
    Ok(format!("{v:?}"))
}

fn complex(z: C64, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "[{},{}]",
        num(z.re, &format!("{path}[0]"))?,
        num(z.im, &format!("{path}[1]"))?
    ))
}

fn complex_array(values: &[C64], path: &str) -> Result<String, Failure> {
    let items = values
        .iter()
        .enumerate()
        .map(|(t, &z)| complex(z, &format!("{path}[{t}]")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!("[{}]", items.join(",")))
}

/// `null` when the solve could not attribute the power (indeterminate
/// currents), otherwise `{p_w, q_var}`.
fn absorbed_power(s: Option<C64>, path: &str) -> Result<String, Failure> {
    match s {
        None => Ok("null".into()),
        Some(s) => Ok(format!(
            "{{\"p_w\":{},\"q_var\":{}}}",
            num(s.re, &format!("{path}.p_w"))?,
            num(s.im, &format!("{path}.q_var"))?
        )),
    }
}

fn object<'a>(value: &'a J, allowed: &[&str], path: &str) -> Result<&'a [(String, J)], Failure> {
    let fields = value
        .as_object()
        .ok_or_else(|| bad(format!("{path} must be an object")))?;
    for (key, _) in fields {
        if !allowed.contains(&key.as_str()) {
            return Err(bad(format!(
                "{path}: unknown field {key:?}; allowed: {}",
                allowed.join(", ")
            )));
        }
    }
    Ok(fields)
}

fn field<'a>(value: &'a J, key: &str, path: &str) -> Result<&'a J, Failure> {
    value
        .get(key)
        .ok_or_else(|| bad(format!("{path}: missing required field {key}")))
}

fn string(value: &J, key: &str, path: &str) -> Result<String, Failure> {
    field(value, key, path)?
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| bad(format!("{path}.{key} must be a string")))
}

fn strings(value: &J, key: &str, path: &str) -> Result<Vec<String>, Failure> {
    let items = field(value, key, path)?
        .as_array()
        .ok_or_else(|| bad(format!("{path}.{key} must be an array of strings")))?;
    items
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| bad(format!("{path}.{key} must contain only strings")))
        })
        .collect()
}

fn parse_complex(value: &J, what: &str) -> Result<C64, Failure> {
    let pair = value
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| bad(format!("{what} must be [re, im]")))?;
    match (pair[0].as_f64(), pair[1].as_f64()) {
        (Some(re), Some(im)) => Ok(C64::new(re, im)),
        _ => Err(bad(format!("{what} must be [re, im] numbers"))),
    }
}

fn complex_field(value: &J, key: &str, path: &str) -> Result<C64, Failure> {
    parse_complex(field(value, key, path)?, &format!("{path}.{key}"))
}

fn complex_list(value: &J, key: &str, path: &str) -> Result<Vec<C64>, Failure> {
    field(value, key, path)?
        .as_array()
        .ok_or_else(|| bad(format!("{path}.{key} must be an array of [re, im]")))?
        .iter()
        .enumerate()
        .map(|(i, v)| parse_complex(v, &format!("{path}.{key}[{i}]")))
        .collect()
}

/// Closest known kind by edit distance, for did-you-mean diagnostics.
fn suggest(kind: &str) -> Option<&'static str> {
    fn distance(a: &str, b: &str) -> usize {
        let b: Vec<char> = b.chars().collect();
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        for (i, ca) in a.chars().enumerate() {
            let mut cur = vec![i + 1];
            for (j, &cb) in b.iter().enumerate() {
                let sub = prev[j] + usize::from(ca != cb);
                cur.push(sub.min(prev[j + 1] + 1).min(cur[j] + 1));
            }
            prev = cur;
        }
        prev[b.len()]
    }
    KINDS
        .iter()
        .map(|k| (distance(kind, k), *k))
        .min()
        .filter(|(d, _)| *d <= 4)
        .map(|(_, k)| k)
}

fn parse_element(value: &J, index: usize) -> Result<Element, Failure> {
    let path = format!("elements[{index}]");
    let kind = string(value, "kind", &path)?;
    let allowed: &[&str] = match kind.as_str() {
        "impedance" => &["id", "kind", "a", "b", "z"],
        "series" => &["id", "kind", "from", "to", "z", "shunt_half"],
        "thevenin_source" => &["id", "kind", "pos", "neg", "emf", "z"],
        "ideal_source" => &["id", "kind", "pos", "neg", "emf"],
        "current_source" => &["id", "kind", "from", "to", "current"],
        "ideal_connection" => &["id", "kind", "a", "b"],
        "switch" => &["id", "kind", "a", "b", "closed"],
        other => {
            let hint =
                suggest(other).map_or_else(String::new, |k| format!("; did you mean {k:?}?"));
            return Err(bad(format!(
                "{path}.kind {other:?} is not one of {}{hint}",
                KINDS.join(", ")
            )));
        }
    };
    object(value, allowed, &path)?;
    let id = string(value, "id", &path)?;
    let s = |key| string(value, key, &path);
    let kind = match kind.as_str() {
        "impedance" => ElementKind::Impedance {
            a: s("a")?,
            b: s("b")?,
            z: complex_field(value, "z", &path)?,
        },
        "series" => ElementKind::Series {
            from: strings(value, "from", &path)?,
            to: strings(value, "to", &path)?,
            z: complex_list(value, "z", &path)?,
            shunt_half: match value.get("shunt_half") {
                Some(_) => Some(complex_list(value, "shunt_half", &path)?),
                None => None,
            },
        },
        "thevenin_source" => ElementKind::TheveninSource {
            pos: s("pos")?,
            neg: s("neg")?,
            emf: complex_field(value, "emf", &path)?,
            z: complex_field(value, "z", &path)?,
        },
        "ideal_source" => ElementKind::IdealSource {
            pos: s("pos")?,
            neg: s("neg")?,
            emf: complex_field(value, "emf", &path)?,
        },
        "current_source" => ElementKind::CurrentSource {
            from: s("from")?,
            to: s("to")?,
            current: complex_field(value, "current", &path)?,
        },
        "ideal_connection" => ElementKind::IdealConnection {
            a: s("a")?,
            b: s("b")?,
        },
        _ => ElementKind::Switch {
            a: s("a")?,
            b: s("b")?,
            closed: match field(value, "closed", &path)? {
                J::Bool(b) => *b,
                _ => return Err(bad(format!("{path}.closed must be a boolean"))),
            },
        },
    };
    Ok(Element { id, kind })
}

fn parse_convention(value: &J) -> Result<PhasorConvention, Failure> {
    object(value, &["time_sign", "amplitude"], "convention")?;
    let time_sign = match string(value, "time_sign", "convention")?.as_str() {
        "plus_j_omega_t" => PhasorTimeSign::PlusJOmegaT,
        "minus_i_omega_t" => PhasorTimeSign::MinusIOmegaT,
        other => {
            return Err(bad(format!(
                "convention.time_sign {other:?} is not plus_j_omega_t or minus_i_omega_t"
            )));
        }
    };
    let amplitude = match string(value, "amplitude", "convention")?.as_str() {
        "rms" => PhasorAmplitude::Rms,
        "peak" => PhasorAmplitude::Peak,
        other => {
            return Err(bad(format!(
                "convention.amplitude {other:?} is not rms or peak"
            )));
        }
    };
    Ok(PhasorConvention {
        time_sign,
        amplitude,
    })
}

/// A parsed request: the network, its lines, its studies, its derived
/// outputs, and the nonlinear and continuation controls when the request
/// has the blocks.
/// What the verb built from a request's elements and reports beside the
/// solve: its lines and remote returns, and its three-phase banks.
struct Built {
    lines: line::Lines,
    banks: coupled::Banks,
    sources: sequence_source::Sources,
    hold: Option<generator::Hold>,
    generator_fault: Option<generator_fault::GeneratorFault>,
    island: Option<inverter::Island>,
    following: Vec<inverter::Following>,
    thermal: Option<thermal::Thermal>,
    dynamics: Option<dynamics::Dynamics>,
    /// The receipt's `regulation`, `shaft_loads`, `regulated_generator`,
    /// `load_share`, `motor_start`, `island`, `thermal` or `dynamics` object and
    /// a comma, once the taps, the slips, the EMF, the temperatures or the start
    /// are settled; empty without any of them.
    settled: String,
}

type Request = (
    NetworkSpec,
    Built,
    study::Studies,
    derived::Derived,
    Option<NonlinearControls>,
    Option<ContinuationControls>,
    Option<FaultPreparation>,
    Option<islands::Islands>,
    Option<stall::Stall>,
    Option<fs_acnet::RegulationControls>,
    Option<fs_acnet::ShaftLoadControls>,
    Option<fs_acnet::HarmonicStudy>,
);

fn parse_request(text: &str, cards: &line::Cards) -> Result<Request, coupled::Rejected> {
    let root = J::parse(text).map_err(|e| bad(e.to_string()))?;
    parse_root(&root, cards)
}

#[allow(clippy::too_many_lines)] // one step per request block
fn parse_root(root: &J, cards: &line::Cards) -> Result<Request, coupled::Rejected> {
    object(
        root,
        &[
            "schema",
            "frequency_hz",
            "convention",
            "reference",
            "nodes",
            "elements",
            "tolerances",
            "thevenin",
            "faults",
            "xr",
            "unbalance",
            "nonlinear",
            "continuation",
            "fault_preparation",
            "islands",
            "stall",
            "steady_states",
            "peak_multimode",
            "regulation",
            "shaft_loads",
            "voltage_hold",
            "load_share",
            "motor_start",
            "dynamics",
            "generator_fault",
            "island",
            "thermal",
            "harmonics",
        ],
        "request",
    )?;
    let schema = string(root, "schema", "request")?;
    if schema != REQUEST_SCHEMA {
        return Err(bad(format!(
            "request.schema {schema:?} is not {REQUEST_SCHEMA:?}"
        ))
        .into());
    }
    dynamics::admit(root)?;
    let frequency_hz = field(root, "frequency_hz", "request")?
        .as_f64()
        .ok_or_else(|| bad("request.frequency_hz must be a number"))?;
    let mut lines = line::Lines::default();
    line::parse_tolerances(root, &mut lines)?;
    let items = field(root, "elements", "request")?
        .as_array()
        .ok_or_else(|| bad("request.elements must be an array"))?;
    let mut elements = Vec::with_capacity(items.len());
    let mut studies = study::Studies::default();
    let mut banks = coupled::Banks::default();
    let mut sources = sequence_source::Sources::default();
    let mut machines = Vec::new();
    let mut inverters = inverter::Inverters::default();
    let mut loads = Vec::new();
    for (i, e) in items.iter().enumerate() {
        let element = match e.get("kind").and_then(J::as_str) {
            Some("line") => line::parse_line(e, i, frequency_hz, cards, &mut lines)?,
            Some("remote_return") => line::parse_remote_return(e, i, &mut lines)?,
            Some("subtransient_source") => {
                let (element, source) = study::parse_subtransient(e, i)?;
                studies.subtransient.push(source);
                element
            }
            Some("zip_load") => nonlinear::parse_zip_load(e, i)?,
            Some("current_limited_source") => nonlinear::parse_current_limited_source(e, i)?,
            Some("coupled_unit") => coupled::parse_coupled_unit(e, i)?,
            Some("induction_motor") => motor::parse(e, i, &mut loads)?,
            Some("step_regulator") => regulator::parse_element(e, i)?,
            Some("centre_tapped_unit") => coupled::parse_centre_tapped(e, i)?,
            Some("sequence_source") => {
                elements.extend(sequence_source::parse(e, i, &mut sources)?);
                continue;
            }
            Some("regulated_generator") => {
                elements.extend(generator::parse(e, i, &mut machines)?);
                continue;
            }
            Some("grid_forming_inverter") => {
                elements.extend(inverter::parse_forming(e, i, &mut inverters)?);
                continue;
            }
            Some("grid_following_inverter") => inverter::parse_following(e, i, &mut inverters)?,
            Some("three_phase_bank") => {
                elements.extend(coupled::parse_bank(e, i, &mut banks)?);
                continue;
            }
            _ => parse_element(e, i)?,
        };
        elements.push(element);
    }
    line::check(&lines)?;
    study::parse_studies(root, &mut studies)?;
    let mut derived = derived::parse(root)?;
    let prepared = root.get("fault_preparation").is_some();
    let controls = nonlinear::parse_controls(root, &elements, &studies.requested(), prepared)?;
    if controls.is_some() && derived.has_xr() {
        return Err(refused(
            "acnet.unsupported",
            "xr with the nonlinear block: X/R and peak_equivalent_xr are of the linear network's driving-point impedance, and fs-acnet refuses a zip_load there; this verb does not linearize a nonlinear steady state",
        )
        .into());
    }
    let continuation = continuation::parse(root, controls.is_some())?;
    let preparation = prepare::parse(
        root,
        &studies.requested(),
        continuation.is_some(),
        controls,
        &elements,
    )?;
    let islands = islands::parse(
        root,
        &[
            (continuation.is_some(), "continuation", false),
            (preparation.is_some(), "fault_preparation", false),
            (
                !studies.subtransient.is_empty(),
                "a subtransient_source",
                true,
            ),
        ],
    )?;
    let present = |name| (root.get(name).is_some(), name);
    let stall = stall::parse(
        root,
        controls,
        continuation,
        &[
            present("fault_preparation"),
            present("islands"),
            present("unbalance"),
        ],
    )?;
    derived.states = states::parse(
        root,
        controls.is_some(),
        &[
            present("fault_preparation"),
            present("islands"),
            present("stall"),
            present("regulation"),
        ],
    )?;
    let regulation = regulator::parse(
        root,
        controls,
        &[
            (
                stall.is_some(),
                "stall: the settled taps would differ between the stall states",
            ),
            (
                continuation.is_some(),
                "continuation: the taps would change along the load family; settle them first, then trace with the settled taps as stated ones",
            ),
            (
                !studies.subtransient.is_empty(),
                "a subtransient_source: its voltage is not known before the taps are settled",
            ),
        ],
    )?;
    let again = "the slips would have to be solved again at each of its states";
    let shaft_loads = shaft::parse(
        root,
        loads,
        controls,
        &[
            (regulation.is_some(), "regulation", again),
            (stall.is_some(), "stall", again),
            (continuation.is_some(), "continuation", again),
            (
                !studies.subtransient.is_empty(),
                "a subtransient_source",
                "its voltage is not known before the slips are solved",
            ),
        ],
    )?;
    if let Some(search) = &mut derived.states {
        search.shaft_loads.clone_from(&shaft_loads);
    }
    let harmonics = harmonic::parse(
        root,
        &[
            (
                lines.has_remote_return(),
                "a remote_return",
                "it has no inductance here, so it would take harmonic current off a neutral that it does not take in fact",
            ),
            (
                !studies.subtransient.is_empty(),
                "a subtransient_source",
                "it stands for a machine in a fault's first cycle",
            ),
        ],
    )?;
    let subtransient = !studies.subtransient.is_empty();
    let (dynamics, machines) = dynamics::parse(root, machines, controls, subtransient)?;
    // A held voltage and the slips are solved together.
    let hold = generator::hold(root, machines, controls, shaft_loads.as_ref())?;
    let (island, following) = inverter::island(root, inverters, controls, shaft_loads.as_ref())?;
    let shaft_loads = shaft_loads.filter(|_| hold.is_none() && island.is_none());
    let generator_fault =
        generator_fault::parse(root, hold.as_ref().and_then(generator::Hold::generator))?;
    let thermal = thermal::parse(root, controls, !studies.subtransient.is_empty())?;
    let mut nodes = strings(root, "nodes", "request")?;
    nodes.extend(sources.stars());
    nodes.extend(hold.iter().flat_map(generator::Hold::stars));
    nodes.extend(dynamics.as_ref().and_then(dynamics::Dynamics::star));
    let spec = NetworkSpec {
        frequency_hz,
        convention: parse_convention(field(root, "convention", "request")?)?,
        reference: string(root, "reference", "request")?,
        nodes,
        elements,
    };
    derived::check_nodes(&derived, &spec.nodes)?;
    let built = Built {
        lines,
        banks,
        sources,
        hold,
        generator_fault,
        island,
        following,
        thermal,
        dynamics,
        settled: String::new(),
    };
    Ok((
        spec,
        built,
        studies,
        derived,
        controls,
        continuation,
        preparation,
        islands,
        stall,
        regulation,
        shaft_loads,
        harmonics,
    ))
}

fn error_code(e: &AcNetError) -> &'static str {
    match e {
        AcNetError::InvalidFrequency { .. } => "acnet.invalid_frequency",
        AcNetError::ConventionMismatch { .. } => "acnet.convention_mismatch",
        AcNetError::EmptyName { .. } => "acnet.empty_name",
        AcNetError::DuplicateNode { .. } => "acnet.duplicate_node",
        AcNetError::DuplicateElement { .. } => "acnet.duplicate_element",
        AcNetError::UnknownReference { .. } => "acnet.unknown_reference",
        AcNetError::UnknownNode { .. } => "acnet.unknown_node",
        AcNetError::NonFinite { .. } => "acnet.non_finite",
        AcNetError::ZeroImpedance { .. } => "acnet.zero_impedance",
        AcNetError::DegenerateElement { .. } => "acnet.degenerate_element",
        AcNetError::BadSeriesShape { .. } => "acnet.bad_series_shape",
        AcNetError::SingularSeriesImpedance { .. } => "acnet.singular_series_impedance",
        AcNetError::FloatingNode { .. } => "acnet.floating_node",
        AcNetError::InconsistentIdealSource { .. } => "acnet.inconsistent_ideal_source",
        AcNetError::Unsupported { .. } => "acnet.unsupported",
        AcNetError::TooLarge { .. } => "acnet.too_large",
        AcNetError::SparseNonsymmetric { .. } => "acnet.sparse_nonsymmetric",
        AcNetError::NumericalRankLoss(_) | AcNetError::FaultRankLoss(_) => {
            "acnet.numerical_rank_loss"
        }
        AcNetError::NonFiniteSolution => "acnet.non_finite_solution",
        AcNetError::UnknownTerminal { .. } => "acnet.unknown_terminal",
        AcNetError::BadZipLoad { .. } => "acnet.bad_zip_load",
        AcNetError::BadCurrentLimitedSource { .. } => "acnet.bad_current_limited_source",
        AcNetError::NonlinearElement { .. } => "acnet.nonlinear_element",
        AcNetError::BadNonlinearControls { .. } => "acnet.bad_nonlinear_controls",
        AcNetError::BadShaftLoad { .. } => "acnet.bad_shaft_load",
        AcNetError::BadShaftLoadControls { .. } => "acnet.bad_shaft_load_controls",
        AcNetError::ShaftLoadNotCarried { .. } => "acnet.shaft_load_not_carried",
        AcNetError::BadStepRegulator { .. } => "acnet.bad_step_regulator",
        AcNetError::BadRegulatorControl { .. } => "acnet.bad_regulator_control",
        AcNetError::BadTapChangeLimit { .. } => "acnet.bad_tap_change_limit",
        AcNetError::RegulatorNonConvergence { .. } => "acnet.regulator_non_convergence",
        AcNetError::BadStallModel { .. } => "acnet.bad_stall_model",
        AcNetError::FoldBeforeDemand { .. } => "acnet.fold_before_demand",
        AcNetError::BadStateSearch { .. } => "acnet.bad_state_search",
        AcNetError::NonConvergence { .. } => "acnet.non_convergence",
        AcNetError::ConstantPowerBelowMinimumVoltage { .. } => {
            "acnet.constant_power_below_minimum_voltage"
        }
        AcNetError::CurrentLimitedSourceAngleUndefined { .. } => {
            "acnet.current_limited_source_angle_undefined"
        }
        AcNetError::BadCoupledUnit { .. } => "acnet.bad_coupled_unit",
        AcNetError::BadSequenceSource { .. } => "acnet.bad_sequence_source",
        AcNetError::BadInverter { .. } => "acnet.bad_inverter",
        AcNetError::BadGeneratorFault { .. } => "acnet.bad_generator_fault",
        AcNetError::UnsupportedConfiguration { .. } => "acnet.unsupported_configuration",
        AcNetError::BadMotorStart { .. } => "acnet.bad_motor_start",
        AcNetError::StepBeyondDipCurve { .. } => "acnet.step_beyond_dip_curve",
        AcNetError::MotorStartNotSolved { .. } => "acnet.motor_start_not_solved",
        AcNetError::BadDynamics { .. } => "acnet.bad_dynamics",
        AcNetError::DynamicsStopped { cause, .. } => error_code(cause),
        AcNetError::EquilibriumNotFound { .. } => "acnet.equilibrium_not_found",
        AcNetError::DynamicsOutOfSolves { .. } => "acnet.dynamics_out_of_solves",
        AcNetError::MachineNotMatched { .. } => "acnet.machine_not_matched",
        AcNetError::BadLoadShare { .. } => "acnet.bad_load_share",
        AcNetError::LoadShareNotSettled { .. } => "acnet.load_share_not_settled",
        AcNetError::SourceCurrentLimitExceeded { .. } => "acnet.source_current_limit_exceeded",
        AcNetError::SourcePowerExceeded { .. } => "acnet.source_power_exceeded",
        AcNetError::BadRegulatedGenerator { .. } => "acnet.bad_regulated_generator",
        AcNetError::BadVoltageHoldControls { .. } => "acnet.bad_voltage_hold_controls",
        AcNetError::GeneratorVoltageNotHeld { .. } => "acnet.generator_voltage_not_held",
        AcNetError::GeneratorLimitActive { .. } => "acnet.generator_limit_active",
        AcNetError::BadInductionMotor { .. } => "acnet.bad_induction_motor",
        AcNetError::LeakageOffTestTap { .. } => "acnet.leakage_off_test_tap",
        AcNetError::SingularLeakage { .. } => "acnet.singular_leakage",
        AcNetError::NonPassiveLeakage { .. } => "acnet.non_passive_leakage",
        AcNetError::MissingInput { .. } => "acnet.missing_input",
        AcNetError::BadFaultPreparation { .. } => "acnet.bad_fault_preparation",
        AcNetError::OutsideCompensationDomain { .. } => "acnet.outside_compensation_domain",
        AcNetError::FactoredValuesMismatch { .. } => "acnet.factored_values_mismatch",
        AcNetError::IslandCommonMode { .. } => "acnet.island_common_mode",
        AcNetError::BadMultimodeControls { .. } => "acnet.bad_multimode_controls",
        AcNetError::MultimodeInconsistent { .. } => "acnet.multimode_inconsistent",
        AcNetError::BadHarmonicStudy { .. } => "acnet.bad_harmonic_study",
        AcNetError::HarmonicInjectionDomain { .. } => "acnet.harmonic_injection_domain",
        AcNetError::Cancelled => "acnet.cancelled",
    }
}

/// The receipt's `indeterminate` string for a current KCL leaves free.
fn indeterminate_code(reason: IndeterminateReason) -> &'static str {
    match reason {
        IndeterminateReason::IdealLoop => "ideal_loop",
        IndeterminateReason::ParallelIdealSources => "parallel_ideal_sources",
        IndeterminateReason::BoltedLoop => "bolted_loop",
        IndeterminateReason::FaultAcrossIdealConnection => "fault_across_ideal_connection",
    }
}

fn uncertainty(u: UncertaintyState, path: &str) -> Result<String, Failure> {
    Ok(match u {
        UncertaintyState::Unknown => "{\"state\":\"unknown\"}".into(),
        UncertaintyState::NotApplicable => "{\"state\":\"not_applicable\"}".into(),
        UncertaintyState::NotStated => "{\"state\":\"not_stated\"}".into(),
        UncertaintyState::RelativeEstimate(v) => format!(
            "{{\"state\":\"relative_estimate\",\"value\":{}}}",
            num(v, &format!("{path}.value"))?
        ),
    })
}

/// `null` only for a quantity the solve did not compute (`None`).
fn opt(v: Option<f64>, path: &str) -> Result<String, Failure> {
    v.map_or_else(|| Ok("null".into()), |x| num(x, path))
}

/// `[{node, v, magnitude, angle_deg}, ...]`, every node of `r`.
fn voltages_json(r: &NetworkReport, path: &str) -> Result<String, Failure> {
    let mut out = String::from("[");
    for (i, n) in r.node_voltages.iter().enumerate() {
        let sep = if i == 0 { "" } else { "," };
        let path = format!("{path}[{i}]");
        let _ = write!(
            out,
            "{sep}{{\"node\":{},\"v\":{},\"magnitude\":{},\"angle_deg\":{}}}",
            quote(&n.node),
            complex(n.voltage, &format!("{path}.v"))?,
            num(n.voltage.abs(), &format!("{path}.magnitude"))?,
            num(
                n.voltage.im.atan2(n.voltage.re).to_degrees(),
                &format!("{path}.angle_deg")
            )?
        );
    }
    out.push(']');
    Ok(out)
}

/// `"currents_into_terminals":..,"indeterminate":..,"power_absorbed":..` of
/// the element result at `path`.
fn element_fields(e: &ElementResult, path: &str) -> Result<String, Failure> {
    let (currents, indeterminate) = match &e.currents {
        ElementCurrents::Computed(c) => (
            complex_array(c, &format!("{path}.currents_into_terminals"))?,
            "null".to_string(),
        ),
        ElementCurrents::Indeterminate(reason) => {
            ("null".to_string(), quote(indeterminate_code(*reason)))
        }
    };
    let power = absorbed_power(e.power_absorbed, &format!("{path}.power_absorbed"))?;
    Ok(format!(
        "\"currents_into_terminals\":{currents},\"indeterminate\":{indeterminate},\"power_absorbed\":{power}"
    ))
}

/// `[{id, currents_into_terminals, indeterminate, power_absorbed}, ...]`.
fn elements_json(elements: &[ElementResult], path: &str) -> Result<String, Failure> {
    let mut out = String::from("[");
    for (i, e) in elements.iter().enumerate() {
        let sep = if i == 0 { "" } else { "," };
        let _ = write!(
            out,
            "{sep}{{\"id\":{},{}}}",
            quote(&e.id),
            element_fields(e, &format!("{path}[{i}]"))?
        );
    }
    out.push(']');
    Ok(out)
}

/// The evidence estimator of `r` (always `Estimated`).
fn estimator(r: &NetworkReport) -> &str {
    match &r.evidence {
        fs_evidence::Color::Estimated { estimator, .. } => estimator.as_str(),
        _ => "unexpected",
    }
}

/// The result-domain predicates of `r`, as a JSON array.
fn predicates_json(r: &NetworkReport) -> String {
    let items = r
        .domain
        .predicates
        .iter()
        .map(|p| quote(p))
        .collect::<Vec<_>>()
        .join(",");
    format!("[{items}]")
}

/// `{kcl_max_abs_a, kcl_relative, power_balance_abs_va, power_balance_relative}`.
fn residuals_json(r: &NetworkReport, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "{{\"kcl_max_abs_a\":{},\"kcl_relative\":{},\"power_balance_abs_va\":{},\"power_balance_relative\":{}}}",
        num(r.residuals.kcl_max_abs, &format!("{path}.kcl_max_abs_a"))?,
        num(r.residuals.kcl_relative, &format!("{path}.kcl_relative"))?,
        opt(
            r.residuals.power_balance_abs,
            &format!("{path}.power_balance_abs_va")
        )?,
        opt(
            r.residuals.power_balance_relative,
            &format!("{path}.power_balance_relative")
        )?,
    ))
}

/// The receipt. `studies` is the rendered `subtransient_sources`,
/// `thevenin` and `faults` fields (and the `nonlinear` and `continuation`
/// objects), then any `xr` and `unbalance` arrays, each followed by a comma.
fn render(
    spec: &NetworkSpec,
    r: &NetworkReport,
    built: &Built,
    cards: &line::Cards,
    studies: &str,
    no_claim: &str,
) -> Result<String, Failure> {
    Ok(format!(
        "{}{}{studies}\"no_claim\":{}}}\n",
        head(spec)?,
        network_fields(r, spec, built, cards, "")?,
        quote(no_claim),
    ))
}

/// The receipt's opening fields through `convention`, ending with a comma.
fn head(spec: &NetworkSpec) -> Result<String, Failure> {
    Ok(format!(
        "{{\"schema\":{},\"command\":\"acnet\",\"status\":\"ok\",\"frequency_hz\":{},\"convention\":{{\"time_sign\":\"plus_j_omega_t\",\"amplitude\":\"rms\"}},",
        quote(RESULT_SCHEMA),
        num(spec.frequency_hz, "frequency_hz")?,
    ))
}

/// `backend`, and for a sparse solve the fill and pivots of its factor.
fn backend_json(r: &NetworkReport) -> String {
    let name = match r.backend {
        BackendKind::DenseLu => "dense_lu",
        BackendKind::SparseLdlt => "sparse_ldlt",
    };
    let factor = r.sparse_factor.map_or_else(String::new, |s| {
        format!(
            ",\"sparse_factor\":{{\"nnz_matrix\":{},\"nnz_l\":{},\"pivots_1x1\":{},\"pivots_2x2\":{},\"pivots_delayed\":{}}}",
            s.nnz_matrix, s.nnz_l, s.pivots_1x1, s.pivots_2x2, s.pivots_delayed
        )
    });
    format!("\"backend\":\"{name}\"{factor}")
}

/// The solve fields of `r`, from `node_voltages` through `domain`, the
/// line fields and any coupled-unit fields of `spec`, ending with a comma.
/// `prefix` leads each field path a refusal names.
fn network_fields(
    r: &NetworkReport,
    spec: &NetworkSpec,
    built: &Built,
    cards: &line::Cards,
    prefix: &str,
) -> Result<String, Failure> {
    settled_network_fields(r, spec, built, &built.settled, cards, prefix)
}

/// [`network_fields`] with `settled` for `built`'s own: another state of
/// the network has other slips.
fn settled_network_fields(
    r: &NetworkReport,
    spec: &NetworkSpec,
    built: &Built,
    settled: &str,
    cards: &line::Cards,
    prefix: &str,
) -> Result<String, Failure> {
    let mut out = format!(
        "\"node_voltages\":{},\"elements\":{}",
        voltages_json(r, &format!("{prefix}node_voltages"))?,
        elements_json(&r.elements, &format!("{prefix}elements"))?,
    );
    let (sym_class, sym_rel) = match r.symmetry {
        Symmetry::ComplexSymmetric { max_asym_rel } => ("complex_symmetric", max_asym_rel),
        Symmetry::Nonsymmetric { max_asym_rel, .. } => ("nonsymmetric", max_asym_rel),
    };
    let list = |names: &[String]| {
        let names: Vec<_> = names.iter().map(|n| quote(n)).collect();
        format!("[{}]", names.join(","))
    };
    let nonreciprocal = if r.nonreciprocal_elements.is_empty() {
        String::new()
    } else {
        let names = list(&r.nonreciprocal_elements);
        format!(",\"nonreciprocal_elements\":{names}")
    };
    let groups = r
        .merged_groups
        .iter()
        .map(|g| list(g))
        .collect::<Vec<_>>()
        .join(",");
    let u = &r.domain.uncertainty;
    let line_fields = line::render(&built.lines, r, cards)?;
    let coupled_fields = coupled::render(&built.banks, spec, r, prefix)?;
    let motor_fields =
        motor::render(spec, r, prefix)? + &sequence_source::render(&built.sources, prefix)?;
    let motor_fields = motor_fields + &inverter::render(&built.following, r, prefix)?;
    let _ = write!(
        out,
        ",\"residuals\":{},\"symmetry\":{{\"class\":\"{sym_class}\",\"max_asym_rel\":{}{nonreciprocal}}},\"merged_groups\":[{groups}],\"unknowns\":{},{},\"evidence\":{{\"color\":\"estimated\",\"estimator\":{},\"uncertainty_state\":\"unknown\"}},\"domain\":{{\"model\":{},\"predicates\":{},\"uncertainty\":{{\"numerical\":{},\"parameter_variability\":{},\"measurement\":{},\"model_discrepancy\":{}}}}},{line_fields}{coupled_fields}{motor_fields}{settled}",
        residuals_json(r, &format!("{prefix}residuals"))?,
        num(sym_rel, &format!("{prefix}symmetry.max_asym_rel"))?,
        r.unknowns,
        backend_json(r),
        quote(estimator(r)),
        quote(r.domain.model),
        predicates_json(r),
        uncertainty(
            u.numerical,
            &format!("{prefix}domain.uncertainty.numerical")
        )?,
        uncertainty(
            u.parameter_variability,
            &format!("{prefix}domain.uncertainty.parameter_variability")
        )?,
        uncertainty(
            u.measurement,
            &format!("{prefix}domain.uncertainty.measurement")
        )?,
        uncertainty(
            u.model_discrepancy,
            &format!("{prefix}domain.uncertainty.model_discrepancy")
        )?,
    );
    Ok(out)
}

fn diagnostic(failure: &Failure, json_mode: bool) -> CommandOutput {
    diagnostic_carrying(failure, "", json_mode)
}

/// The diagnostic, with `fields` (each preceded by a comma) after the
/// message in JSON mode.
fn diagnostic_carrying(failure: &Failure, fields: &str, json_mode: bool) -> CommandOutput {
    let stderr = if json_mode {
        format!(
            "{{\"schema\":{},\"code\":{},\"message\":{}{fields}}}\n",
            quote(DIAGNOSTIC_SCHEMA),
            quote(&failure.code),
            quote(&failure.message)
        )
    } else {
        format!("{}: {}\n", failure.code, failure.message)
    };
    CommandOutput {
        exit_code: failure.exit_code,
        stdout: String::new(),
        stderr,
    }
}

/// `<request.json>` followed by any number of `--materials <pack>` pairs.
fn arguments(args: &[OsString]) -> Result<(&OsString, Vec<OsString>), Failure> {
    let usage = || Failure {
        exit_code: exit::USAGE,
        code: "acnet.usage".into(),
        message: HELP.into(),
    };
    let (request, rest) = args.split_first().ok_or_else(usage)?;
    if request.to_str().is_some_and(|s| s.starts_with("--")) {
        return Err(usage());
    }
    let mut materials = Vec::with_capacity(rest.len() / 2);
    let mut rest = rest.iter();
    while let Some(flag) = rest.next() {
        match rest.next() {
            Some(pack) if flag == "--materials" => materials.push(pack.clone()),
            _ => return Err(usage()),
        }
    }
    Ok((request, materials))
}

#[allow(clippy::too_many_lines)] // one receipt per kind of request
pub(super) fn run(args: &[OsString], json_mode: bool) -> CommandOutput {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        let stdout = if json_mode {
            format!(
                "{{\"schema\":{},\"command\":\"acnet\",\"status\":\"ok\",\"help\":{}}}\n",
                quote(RESULT_SCHEMA),
                quote(HELP)
            )
        } else {
            HELP.into()
        };
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout,
            stderr: String::new(),
        };
    }
    let (request, materials) = match arguments(args) {
        Ok(parsed) => parsed,
        Err(f) => return diagnostic(&f, json_mode),
    };
    let mut text = String::new();
    let read = File::open(std::path::Path::new(request))
        .and_then(|f| f.take(MAX_INPUT_BYTES + 1).read_to_string(&mut text));
    if let Err(e) = read {
        return diagnostic(&bad(e.to_string()), json_mode);
    }
    if text.len() as u64 > MAX_INPUT_BYTES {
        return diagnostic(&bad("request exceeds 16 MiB"), json_mode);
    }
    let cards = match line::Cards::admit(&materials) {
        Ok(cards) => cards,
        Err(f) => return diagnostic(&f, json_mode),
    };
    let (
        mut spec,
        mut built,
        studies,
        derived,
        controls,
        continuation,
        preparation,
        islands,
        stall,
        regulation,
        shaft_loads,
        harmonics,
    ) = match parse_request(&text, &cards) {
        Ok(parsed) => parsed,
        Err(coupled::Rejected::Failure(f)) => return diagnostic(&f, json_mode),
        Err(coupled::Rejected::Built(e)) => {
            return diagnostic_carrying(
                &solve_failure(&e, None),
                &coupled::refusal_fields(&e),
                json_mode,
            );
        }
    };
    if let Some(regulation) = &regulation {
        match regulator::settle(&spec, regulation) {
            Ok((settled, fields)) => (spec, built.settled) = (settled, fields),
            Err(r) => return diagnostic_carrying(&r.failure, &r.fields, json_mode),
        }
    }
    if let Some(hold) = &built.hold {
        match generator::settle(&spec, hold) {
            Ok((settled, fields)) => (spec, built.settled) = (settled, fields),
            Err(r) => return diagnostic_carrying(&r.failure, &r.fields, json_mode),
        }
    }
    if let Some(island) = &built.island {
        match inverter::settle(&spec, island) {
            Ok((settled, fields)) => (spec, built.settled) = (settled, fields),
            Err(r) => return diagnostic_carrying(&r.failure, &r.fields, json_mode),
        }
    }
    if let Some(loads) = &shaft_loads {
        match shaft::settle(&spec, loads) {
            Ok((settled, fields)) => (spec, built.settled) = (settled, fields),
            Err(r) => return diagnostic_carrying(&r.failure, &r.fields, json_mode),
        }
    }
    if let Some(thermal) = &built.thermal {
        match thermal::settle(&spec, thermal) {
            Ok((settled, fields)) => (spec, built.settled) = (settled, fields),
            Err(r) => return diagnostic_carrying(&r.failure, &r.fields, json_mode),
        }
    }
    if let Some(dynamics) = &built.dynamics {
        match dynamics::settle(&spec, dynamics) {
            Ok((start, fields)) => (spec, built.settled) = (start, fields),
            Err(r) => return diagnostic_carrying(&r.failure, &r.fields, json_mode),
        }
    }
    if let Some(study) = &harmonics {
        let controls = controls.as_ref();
        return match harmonic::receipt(&spec, study, controls, &built, &cards, &derived) {
            Ok(stdout) => respond(Ok(stdout), json_mode),
            Err(r) => diagnostic_carrying(&r.failure, &r.fields, json_mode),
        };
    }
    if let Some(stall) = &stall {
        let states =
            in_cx(|cx| fs_acnet::solve_stall_states(&spec, &stall.motors, &stall.controls, cx));
        return match states {
            Ok(r) => respond(
                stall::receipt(&spec, &r, &stall.controls, &built, &cards),
                json_mode,
            ),
            Err(e) => nonlinear_diagnostic(&e, json_mode),
        };
    }
    if let Some(p) = &preparation {
        let receipt = prepare::receipt(
            &spec,
            p,
            controls.as_ref(),
            &studies,
            &built,
            &cards,
            &derived,
        );
        return match receipt {
            Ok(stdout) => respond(Ok(stdout), json_mode),
            Err(r) => diagnostic_carrying(&r.failure, &r.fields, json_mode),
        };
    }
    if let Some(controls) = controls {
        let derived = &derived;
        if let Some(c) = continuation {
            return continuation_receipt(&spec, &controls, &c, &built, &cards, derived, json_mode);
        }
        let islands = islands.as_ref();
        return nonlinear_receipt(
            &spec, &controls, &built, &cards, derived, islands, json_mode,
        );
    }
    let receipt = in_cx(|cx| {
        let s = study::solve(spec, &studies, cx)?;
        let fields = study::render(&studies, &s)?;
        let xr = derived::xr_fields(&derived, &s.spec, cx)?;
        let unbalance = derived::unbalance_fields(&derived, Some(&s.report))?;
        let multimode = multimode::fields(derived.multimode(), &s.spec, studies.faults(), cx)?;
        let islands = match &islands {
            Some(i) => i.render(&s.spec, |earlier| fs_acnet::solve(earlier, cx))?,
            None => String::new(),
        };
        render(
            &s.spec,
            &s.report,
            &built,
            &cards,
            &format!("{fields}{xr}{unbalance}{multimode}{islands}"),
            NO_CLAIM,
        )
    });
    respond(receipt, json_mode)
}

/// The verb's execution stream (every solve).
const STREAM: StreamKey = StreamKey {
    seed: 0,
    kernel_id: 4100,
    tile: 0,
    iteration: 0,
};

/// The most threads the verb's dense factors use.
const MAX_WORKERS: usize = 4;

/// `f` run in the verb's execution context.
fn in_cx<T>(f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let gate = CancelGate::new();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(MAX_WORKERS));
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            STREAM,
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        fs_acnet::with_lu_workers(workers, || f(&cx))
    })
}

/// The receipt on stdout (exit 0), or its diagnostic.
fn respond(receipt: Result<String, Failure>, json_mode: bool) -> CommandOutput {
    match receipt {
        Ok(stdout) => CommandOutput {
            exit_code: exit::SUCCESS,
            stdout,
            stderr: String::new(),
        },
        Err(failure) => diagnostic(&failure, json_mode),
    }
}

/// The diagnostic of a nonlinear or continuation refusal: a
/// `non_convergence` or `constant_power_below_minimum_voltage` refusal
/// carries its typed fields.
fn nonlinear_diagnostic(e: &AcNetError, json_mode: bool) -> CommandOutput {
    diagnostic_carrying(
        &solve_failure(e, None),
        &nonlinear::refusal_fields(e),
        json_mode,
    )
}

/// The nonlinear steady state's receipt, or its diagnostic.
fn nonlinear_receipt(
    spec: &NetworkSpec,
    controls: &NonlinearControls,
    built: &Built,
    cards: &line::Cards,
    derived: &derived::Derived,
    islands: Option<&islands::Islands>,
    json_mode: bool,
) -> CommandOutput {
    let report = match in_cx(|cx| fs_acnet::solve_nonlinear(spec, controls, cx)) {
        Ok(report) => report,
        Err(e) => return nonlinear_diagnostic(&e, json_mode),
    };
    let receipt = nonlinear::render(&report).and_then(|fields| {
        let unbalance = derived::unbalance_fields(derived, Some(&report.network))?;
        let islands = match islands {
            Some(i) => i.render(spec, |earlier| {
                in_cx(|cx| fs_acnet::solve_nonlinear(earlier, controls, cx)).map(|r| r.network)
            })?,
            None => String::new(),
        };
        let found = states::fields(spec, derived, controls, Some(&report.network), built, cards)?;
        render(
            spec,
            &report.network,
            built,
            cards,
            &format!("{fields}{unbalance}{islands}{found}"),
            nonlinear::no_claim(spec),
        )
    });
    respond(receipt, json_mode)
}

/// The traced load family's receipt (exit 0 for either outcome), or its
/// diagnostic.
fn continuation_receipt(
    spec: &NetworkSpec,
    controls: &NonlinearControls,
    c: &ContinuationControls,
    built: &Built,
    cards: &line::Cards,
    derived: &derived::Derived,
    json_mode: bool,
) -> CommandOutput {
    let outcome = match in_cx(|cx| fs_acnet::trace_load_family(spec, controls, c, cx)) {
        Ok(outcome) => outcome,
        Err(e) => return nonlinear_diagnostic(&e, json_mode),
    };
    let receipt = match &outcome {
        ContinuationOutcome::Reached(r) => nonlinear::render(&r.steady_state).and_then(|fields| {
            let traced = continuation::render_reached(r, c)?;
            let unbalance = derived::unbalance_fields(derived, Some(&r.steady_state.network))?;
            let found = states::fields(
                spec,
                derived,
                controls,
                Some(&r.steady_state.network),
                built,
                cards,
            )?;
            render(
                spec,
                &r.steady_state.network,
                built,
                cards,
                &format!("{fields}{traced}{unbalance}{found}"),
                continuation::REACHED_NO_CLAIM,
            )
        }),
        ContinuationOutcome::Fold(f) => fold_receipt(spec, f, controls, c, built, cards, derived),
    };
    respond(receipt, json_mode)
}

/// A fold's receipt: no steady state of the stated network at its top
/// level, and the nose member's solve fields under
/// `continuation.nose_network`. Each `unbalance` entry is `not_computed`
/// `no_steady_state`; none is read from the nose member.
fn fold_receipt(
    spec: &NetworkSpec,
    f: &FoldIndicated,
    controls: &NonlinearControls,
    c: &ContinuationControls,
    built: &Built,
    cards: &line::Cards,
    derived: &derived::Derived,
) -> Result<String, Failure> {
    let network = network_fields(&f.network, spec, built, cards, "continuation.nose_network.")?;
    let nose = network.strip_suffix(',').unwrap_or(&network);
    Ok(format!(
        "{}{}{}{}\"no_claim\":{}}}\n",
        head(spec)?,
        continuation::render_fold(f, controls, c, nose)?,
        derived::unbalance_fields(derived, None)?,
        states::fields(spec, derived, controls, None, built, cards)?,
        quote(continuation::FOLD_NO_CLAIM),
    ))
}

/// The diagnostic for an fs-acnet refusal; `context` names the study or
/// step it came from.
fn solve_failure(e: &AcNetError, context: Option<&str>) -> Failure {
    Failure {
        exit_code: if matches!(e, AcNetError::Cancelled) {
            exit::CANCELLED
        } else {
            exit::REFUSED
        },
        code: error_code(e).into(),
        message: context.map_or_else(|| e.to_string(), |c| format!("{c}: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::{TWO_POW_53, num};

    fn written(v: f64) -> Option<String> {
        num(v, "x").ok()
    }

    fn refusal(v: f64) -> Option<String> {
        num(v, "x").err().map(|f| f.code)
    }

    #[test]
    fn report_numbers_stay_below_two_pow_53() {
        assert_eq!(
            written(TWO_POW_53 - 1.0).as_deref(),
            Some("9007199254740991.0")
        );
        assert_eq!(
            written(1.0 - TWO_POW_53).as_deref(),
            Some("-9007199254740991.0")
        );
        assert_eq!(written(-0.0).as_deref(), Some("0.0"));
        for v in [TWO_POW_53, -TWO_POW_53, 1e16, 1e21, -1e300, f64::MAX] {
            assert_eq!(
                refusal(v).as_deref(),
                Some("acnet.report_out_of_range"),
                "{v:?}"
            );
        }
        for v in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(
                refusal(v).as_deref(),
                Some("acnet.non_finite_report"),
                "{v:?}"
            );
        }
    }
}
