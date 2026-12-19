//! Harmonic-balance and continuation interface (`fs_orbit::OrbitProblem` +
//! `fs_orbit::ContinuableProblem`) over an admitted [`PortGraph`].
//!
//! Nonlinear nodes contribute pointwise time-domain island evaluations; linear
//! nodes contribute harmonic-domain transfer matrices `H(s)` assembled through
//! the graph's declared junction schemas and sign laws.
//!
//! Sign convention disclosure: `fs_duct` uses `exp(-i omega t)` while
//! `fs_orbit` synthesizes `exp(+i omega t)`. Real quasistatic islands are
//! insensitive to this conjugation choice; dynamic/complex islands refuse
//! explicitly via [`PortGraphOrbit::bind_complex_island`] until DEF-01 is
//! adjudicated.

use super::{JunctionRefusal, NodeId, PortGraph};
use crate::render::ReedBoreVoice;
use crate::thin_plate::PlateBank;
use fs_duct::{Duct, LossModel, Termination, impedance_peaks, impedance_sweep, input_impedance};
use fs_material::gas::GasState;
use fs_math::c64::C64;
use fs_orbit::autonomous::{
    AutonomousContinuationBudget, AutonomousContinuationError, AutonomousScales,
    continue_autonomous_branch,
};
use fs_orbit::{
    ContinuableProblem, HbAnchor, HbBudget, HbOrbit, IslandPhaseEvent, OrbitError, OrbitProblem,
    solve_hb, solve_hb_seeded,
};
use fs_ports::{JunctionLaw, PortValueShape, StableId};
use fs_scenario::BeatingReed;

const TAU: f64 = core::f64::consts::TAU;

/// Disclosed DC floor frequency [Hz] for open-pipe admittances whose exact
/// `Z(0) -> 0` makes the raw DC admittance singular (DEF-14).
pub const DEFAULT_DC_FLOOR_HZ: f64 = 1.0;

/// Pointwise real time-domain callback for a nonlinear island node:
/// `(t, parameter, local_inputs, local_outputs)`.
pub type IslandEval<'g> = Box<dyn Fn(f64, f64, &[f64], &mut [f64]) + 'g>;

/// Optional phase-event generator for a nonlinear island node: given the
/// scalar continuation parameter, returns `(local_port_index, physical_value)`
/// branch-switching thresholds for split-quadrature AFT.
pub type PhaseEventsEval<'g> = Box<dyn Fn(f64) -> Vec<(usize, f64)> + 'g>;

/// Frequency-domain linear transfer callback for a linear port node:
/// given `(s, parameter)`, returns row-major `k x k` complex matrix `H(s)`
/// mapping the node's `k` local inputs to its `k` local outputs.
pub type LinearPortEval<'g> = Box<dyn Fn(C64, f64) -> Vec<C64> + 'g>;

enum OrbitNode<'g> {
    Island {
        rows: Vec<(usize, f64)>,
        eval: IslandEval<'g>,
        phase_events: Option<PhaseEventsEval<'g>>,
    },
    LinearPort {
        rows: Vec<(usize, f64)>,
        eval: LinearPortEval<'g>,
    },
}

/// Harmonic-balance and continuation problem assembled from an admitted
/// [`PortGraph`].
///
/// Unknowns follow junction declaration order (`dim = graph.junctions().len()`),
/// optionally nondimensionalized by positive per-junction `state_scales` and
/// `row_scales`. Linear nodes assemble `P(s)` and nonlinear island nodes
/// assemble `G(t, x)` for the balance `P(s) X_n = G_n`.
pub struct PortGraphOrbit<'g> {
    graph: &'g PortGraph,
    parameter_id: StableId,
    parameter_value: f64,
    autonomous: bool,
    state_scales: Vec<f64>,
    row_scales: Vec<f64>,
    nodes: Vec<Option<OrbitNode<'g>>>,
}

impl<'g> PortGraphOrbit<'g> {
    /// Allocate an orbit problem over a closed scalar [`PortGraph`].
    ///
    /// Refuses empty graphs, `Dirac` junctions, or non-finite initial parameter
    /// values. Every node must be bound once before calling [`Self::validate`].
    pub fn new(
        graph: &'g PortGraph,
        parameter_id: StableId,
        initial_parameter: f64,
    ) -> Result<Self, JunctionRefusal> {
        if !initial_parameter.is_finite() {
            return Err(JunctionRefusal::Invalid("non_finite_parameter"));
        }
        let d = graph.junctions.len();
        if d == 0 {
            return Err(JunctionRefusal::Invalid("empty_graph"));
        }
        if graph
            .junctions
            .iter()
            .any(|j| matches!(j.law(), JunctionLaw::Dirac { .. }))
        {
            return Err(JunctionRefusal::Invalid("dirac_junction"));
        }
        Ok(Self {
            graph,
            parameter_id,
            parameter_value: initial_parameter,
            autonomous: true,
            state_scales: vec![1.0; d],
            row_scales: vec![1.0; d],
            nodes: (0..graph.slots.len()).map(|_| None).collect(),
        })
    }

    /// Set positive per-junction coordinate and residual scales so harmonic
    /// balance unknowns `x_r = physical_r / state_scales[r]` and rows
    /// `row_scales[r] * balance_r` remain O(1).
    pub fn set_junction_scales(
        &mut self,
        state_scales: Vec<f64>,
        row_scales: Vec<f64>,
    ) -> Result<(), JunctionRefusal> {
        let d = self.graph.junctions.len();
        if state_scales.len() != d || row_scales.len() != d {
            return Err(JunctionRefusal::Invalid("scale_length_mismatch"));
        }
        if state_scales.iter().any(|&s| !s.is_finite() || s <= 0.0)
            || row_scales.iter().any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(JunctionRefusal::Invalid("non_positive_scale"));
        }
        self.state_scales = state_scales;
        self.row_scales = row_scales;
        Ok(())
    }

    /// Configure whether the assembled orbit problem is autonomous (unknown
    /// period) or externally forced. Defaults to `true`.
    pub const fn set_autonomous(&mut self, autonomous: bool) {
        self.autonomous = autonomous;
    }

    /// Typed identifier of the scalar continuation parameter.
    #[must_use]
    pub const fn parameter_id(&self) -> &StableId {
        &self.parameter_id
    }

    /// Current scalar continuation parameter value.
    #[must_use]
    pub const fn parameter(&self) -> f64 {
        self.parameter_value
    }

    /// Bind a real, pointwise-in-time nonlinear island node.
    pub fn bind_island(
        &mut self,
        id: NodeId,
        eval: IslandEval<'g>,
        phase_events: Option<PhaseEventsEval<'g>>,
    ) -> Result<(), JunctionRefusal> {
        let rows = self.extract_node_rows(id)?;
        let slot = self
            .nodes
            .get_mut(id.0)
            .ok_or(JunctionRefusal::Invalid("unknown_node"))?;
        if slot.is_some() {
            return Err(JunctionRefusal::Invalid("duplicate_node"));
        }
        *slot = Some(OrbitNode::Island {
            rows,
            eval,
            phase_events,
        });
        Ok(())
    }

    /// Explicitly refuse dynamic/complex nonlinear islands until the
    /// `exp(+i omega t)` vs `exp(-i omega t)` conjugation convention (DEF-01)
    /// is adjudicated for graph-assembled dynamic islands.
    pub fn bind_complex_island(&mut self, id: NodeId) -> Result<(), JunctionRefusal> {
        if id.0 >= self.nodes.len() {
            return Err(JunctionRefusal::Invalid("unknown_node"));
        }
        Err(JunctionRefusal::Invalid("complex_island_unadjudicated"))
    }

    /// Bind a frequency-domain linear port node returning row-major `k x k`
    /// complex transfer entries `H(s)` in the node's declared local port order.
    pub fn bind_linear_port(
        &mut self,
        id: NodeId,
        eval: LinearPortEval<'g>,
    ) -> Result<(), JunctionRefusal> {
        let rows = self.extract_node_rows(id)?;
        let slot = self
            .nodes
            .get_mut(id.0)
            .ok_or(JunctionRefusal::Invalid("unknown_node"))?;
        if slot.is_some() {
            return Err(JunctionRefusal::Invalid("duplicate_node"));
        }
        *slot = Some(OrbitNode::LinearPort { rows, eval });
        Ok(())
    }

    /// Verify that every graph node is bound, both island and linear-port
    /// partitions are non-empty, and linear port responses have valid shape
    /// and finite entries at a reference Laplace point.
    pub fn validate(&self) -> Result<(), JunctionRefusal> {
        let mut islands = 0usize;
        let mut linear_ports = 0usize;
        for node in &self.nodes {
            match node {
                None => return Err(JunctionRefusal::Invalid("unbound_node")),
                Some(OrbitNode::Island { .. }) => islands += 1,
                Some(OrbitNode::LinearPort { rows, eval }) => {
                    linear_ports += 1;
                    let k = rows.len();
                    let h = eval(C64::new(0.0, TAU), self.parameter_value);
                    if h.len() != k * k || h.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
                    {
                        return Err(JunctionRefusal::Invalid("invalid_linear_port_matrix"));
                    }
                }
            }
        }
        if islands == 0 || linear_ports == 0 {
            return Err(JunctionRefusal::Invalid("incomplete_orbit_partition"));
        }
        Ok(())
    }

    fn extract_node_rows(&self, id: NodeId) -> Result<Vec<(usize, f64)>, JunctionRefusal> {
        let links = self
            .graph
            .slots
            .get(id.0)
            .ok_or(JunctionRefusal::Invalid("unknown_node"))?;
        let mut rows = Vec::with_capacity(links.len());
        for (local_port, &(row, endpoint)) in links.iter().enumerate() {
            let junction = &self.graph.junctions[row];
            let schema = &junction.ports()[endpoint];
            if schema.shape() != PortValueShape::Scalar {
                return Err(JunctionRefusal::IncompatiblePort(id, local_port));
            }
            let sign = match junction.law() {
                JunctionLaw::CommonEffort { flow_signs } => flow_signs[endpoint],
                JunctionLaw::CommonFlow { effort_signs } => effort_signs[endpoint],
                JunctionLaw::Dirac { .. } => {
                    return Err(JunctionRefusal::Invalid("dirac_junction"));
                }
            };
            rows.push((row, f64::from(sign)));
        }
        Ok(rows)
    }
}

impl OrbitProblem for PortGraphOrbit<'_> {
    fn dim(&self) -> usize {
        self.graph.junctions.len()
    }

    fn island(&self, t: f64, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for node in self.nodes.iter().flatten() {
            let OrbitNode::Island { rows, eval, .. } = node else {
                continue;
            };
            let k = rows.len();
            if k <= 8 {
                let mut local_in = [0.0; 8];
                let mut local_out = [0.0; 8];
                for (i, &(row, _)) in rows.iter().enumerate() {
                    local_in[i] = x[row] * self.state_scales[row];
                }
                eval(t, self.parameter_value, &local_in[..k], &mut local_out[..k]);
                for (i, &(row, sign)) in rows.iter().enumerate() {
                    out[row] += sign * local_out[i] * self.row_scales[row];
                }
            } else {
                let mut local_in = vec![0.0; k];
                let mut local_out = vec![0.0; k];
                for (i, &(row, _)) in rows.iter().enumerate() {
                    local_in[i] = x[row] * self.state_scales[row];
                }
                eval(t, self.parameter_value, &local_in, &mut local_out);
                for (i, &(row, sign)) in rows.iter().enumerate() {
                    out[row] += sign * local_out[i] * self.row_scales[row];
                }
            }
        }
    }

    fn island_phase_events(&self) -> Vec<IslandPhaseEvent> {
        let mut events = Vec::new();
        for node in self.nodes.iter().flatten() {
            let OrbitNode::Island {
                rows,
                phase_events: Some(event_gen),
                ..
            } = node
            else {
                continue;
            };
            for (local_port, physical_value) in event_gen(self.parameter_value) {
                if let Some(&(row, _)) = rows.get(local_port) {
                    events.push(IslandPhaseEvent {
                        coordinate: row,
                        value: physical_value / self.state_scales[row],
                    });
                }
            }
        }
        events
    }

    fn port(&self, s: C64) -> Vec<C64> {
        let d = self.graph.junctions.len();
        let mut matrix = vec![C64::ZERO; d * d];
        for node in self.nodes.iter().flatten() {
            let OrbitNode::LinearPort { rows, eval } = node else {
                continue;
            };
            let k = rows.len();
            let h = eval(s, self.parameter_value);
            for (a, &(row_a, sign_a)) in rows.iter().enumerate() {
                for (b, &(row_b, _)) in rows.iter().enumerate() {
                    let scale = sign_a * self.row_scales[row_a] * self.state_scales[row_b];
                    matrix[row_a * d + row_b] =
                        matrix[row_a * d + row_b] + h[a * k + b].scale(scale);
                }
            }
        }
        matrix
    }

    fn autonomous(&self) -> bool {
        self.autonomous
    }
}

impl ContinuableProblem for PortGraphOrbit<'_> {
    fn set_parameter(&mut self, lambda: f64) {
        self.parameter_value = lambda;
    }
}

/// Time-domain sweep controls for threshold and convergence-ladder validation.
#[derive(Clone, Debug)]
pub struct TdSweepConfig {
    /// Sample-rate ladder [Hz] (ascending; e.g. `[48_000, 96_000, 192_000]`).
    pub sample_rates_hz: Vec<u32>,
    /// Render duration [s] per onset candidate.
    pub onset_duration_s: f64,
    /// Hard-blowing priming duration [s] before stepping down in extinction sweeps.
    pub extinction_prime_s: f64,
    /// Post-step hold duration [s] for each extinction candidate.
    pub extinction_hold_s: f64,
    /// High blowing pressure [Pa] guaranteed to speak (seed for HB descent & TD extinction).
    pub hard_blowing_pa: f64,
    /// Lower bracket [Pa] for onset/extinction bisection.
    pub min_pressure_pa: f64,
    /// Relative bisection resolution target (e.g. `0.0025` for 0.25 %).
    pub bisection_rel_tol: f64,
    /// Sustained-tail RMS floor [Pa] matching `hb_gates.rs`.
    pub tail_rms_floor_pa: f64,
    /// Minimum ratio `rms(tail) / rms(mid)` to rule out a decaying transient.
    pub tail_to_mid_ratio: f64,
    /// Harmonic-truncation ladder orders (ascending; e.g. `[5, 9, 13]`).
    pub harmonics_ladder: Vec<usize>,
    /// Disclosed DC admittance floor frequency [Hz] (DEF-14).
    pub dc_floor_hz: f64,
}

impl TdSweepConfig {
    /// Standard M5.6-W1 ladder defaults (48/96/192 kHz, N = 5/9/13, 0.25 % bisection).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            sample_rates_hz: vec![48_000, 96_000, 192_000],
            onset_duration_s: 0.50,
            extinction_prime_s: 0.15,
            extinction_hold_s: 0.40,
            hard_blowing_pa: 1_500.0,
            min_pressure_pa: 200.0,
            bisection_rel_tol: 0.0025,
            tail_rms_floor_pa: 1.0,
            tail_to_mid_ratio: 0.8,
            harmonics_ladder: vec![5, 9, 13],
            dc_floor_hz: DEFAULT_DC_FLOOR_HZ,
        }
    }
}

/// How harmonic-balance autonomous branch continuation terminated while
/// locating the periodic-orbit existence threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThresholdEnding {
    /// Converged orbits along the branch shrank to zero oscillation amplitude
    /// at the supercritical Hopf point.
    HopfCollapse,
    /// Parameter decreased along the branch and then reversed past a minimum
    /// with nontrivial oscillation amplitude (subcritical saddle-node fold).
    FoldTurnaround,
    /// Continuation stopped before reaching Hopf collapse or a confirmed fold
    /// turnaround (Newton stall, singular Jacobian, step-budget exhaustion, or
    /// hitting the search floor). The reported threshold is an upper bound on
    /// the true existence threshold only.
    StalledUpperBound,
}

/// Result of [`hb_existence_threshold`]: minimum nontrivial parameter verified
/// along the continued periodic branch together with how continuation ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExistenceThreshold {
    /// Lowest parameter value where a converged nontrivial periodic orbit was
    /// verified along the continued branch. Exact existence threshold when
    /// `ending` is [`ThresholdEnding::HopfCollapse`] or
    /// [`ThresholdEnding::FoldTurnaround`]; upper bound only when
    /// [`ThresholdEnding::StalledUpperBound`].
    pub threshold: f64,
    /// How branch continuation terminated.
    pub ending: ThresholdEnding,
    /// Scaled AC RMS amplitude of the final converged orbit on the branch.
    pub final_ac_rms: f64,
    /// Number of accepted continuation steps beyond the initial seed pair.
    pub steps_taken: usize,
}

/// Complete HB-versus-TD threshold and hysteresis report for a [`PortGraph`].
#[derive(Clone, Debug)]
pub struct ThresholdReport {
    /// Linearized small-signal Hopf instability threshold [Pa] from the graph's `OrbitProblem`.
    pub hopf_pa: f64,
    /// Lowest-pressure nontrivial HB periodic orbit [Pa] at the finest harmonic rung.
    pub existence_pa: f64,
    /// How continuation terminated at the finest harmonic rung.
    pub existence_ending: ThresholdEnding,
    /// TD oscillation onset threshold from rest [Pa] at the finest sample rate.
    pub td_onset_pa: f64,
    /// TD extinction threshold stepping down from a sounding state [Pa] at the finest sample rate.
    pub td_extinction_pa: f64,
    /// HB hysteresis width `hopf_pa - existence_pa` [Pa].
    pub hb_hysteresis_pa: f64,
    /// TD hysteresis width `td_onset_pa - td_extinction_pa` [Pa].
    pub td_hysteresis_pa: f64,
    /// Measured HB harmonic-truncation delta `|p_prev - p_finest|` [Pa].
    pub hb_truncation_bound_pa: f64,
    /// Measured TD time-step delta across the finest two sample rates [Pa].
    pub td_dt_bound_pa: f64,
    /// Bisection half-width [Pa] at the finest TD rung.
    pub bisection_half_width_pa: f64,
    /// Combined bound `(hb_trunc + td_dt + bisection_hw) / td_onset_pa`.
    pub combined_bound_rel: f64,
    /// Evaluated harmonic truncation ladder orders.
    pub harmonics: Vec<usize>,
    /// HB existence threshold [Pa] at each harmonic order.
    pub harmonic_thresholds_pa: Vec<f64>,
    /// Continuation ending recorded at each harmonic order.
    pub harmonic_endings: Vec<ThresholdEnding>,
    /// Evaluated TD sample rates [Hz].
    pub sample_rates_hz: Vec<u32>,
    /// TD onset threshold [Pa] at each sample rate.
    pub td_onset_ladder_pa: Vec<f64>,
    /// Disclosed DC admittance floor frequency [Hz].
    pub dc_floor_hz: f64,
}

/// Assemble a quasistatic reed + Bessel TMM bore [`PortGraphOrbit`] directly
/// over a 2-node [`PortGraph`] (`node 0` = reed island, `node 1` = bore port).
///
/// Uses the exact same Bernoulli quasistatic aperture law (`fs_phs`) and Bessel
/// TMM input impedance (`fs_duct`) as `ReedBoreVoice`, nondimensionalized by
/// `state_scale = closing_pressure_pa` and `row_scale = zc / closing_pressure_pa`.
pub fn build_reed_bore_orbit<'g>(
    graph: &'g PortGraph,
    duct: Duct,
    gas: GasState,
    reed: BeatingReed,
    termination: Termination,
    dc_floor_hz: f64,
) -> Result<PortGraphOrbit<'g>, JunctionRefusal> {
    if graph.slots.len() != 2 || graph.junctions.len() != 1 {
        return Err(JunctionRefusal::Invalid(
            "expected_two_node_single_junction_graph",
        ));
    }
    if reed.mass_kg > 0.0 {
        return Err(JunctionRefusal::Invalid("complex_island_unadjudicated"));
    }
    if !dc_floor_hz.is_finite() || dc_floor_hz <= 0.0 {
        return Err(JunctionRefusal::Invalid("dc_floor_hz"));
    }
    let Some(first_seg) = duct.segments.first() else {
        return Err(JunctionRefusal::Invalid("empty_duct"));
    };
    let inlet_radius = first_seg.inlet_radius();
    if !inlet_radius.is_finite() || inlet_radius <= 0.0 {
        return Err(JunctionRefusal::Invalid("inlet_radius"));
    }
    let zc = gas.density * gas.sound_speed / (core::f64::consts::PI * inlet_radius * inlet_radius);
    let p_close = reed.closing_pressure_pa;
    if !p_close.is_finite() || p_close <= 0.0 {
        return Err(JunctionRefusal::Invalid("closing_pressure_pa"));
    }
    let param_id = StableId::new("reed/blowing_pressure_pa")
        .map_err(|_| JunctionRefusal::Invalid("parameter_id"))?;
    let mut orbit = PortGraphOrbit::new(graph, param_id, reed.blowing_pressure_pa)?;
    orbit.set_junction_scales(vec![p_close], vec![zc / p_close])?;

    let rest_opening_m = reed.rest_opening_m;
    let width_m = reed.width_m;
    let rho = gas.density;
    let island_eval: IslandEval<'g> = Box::new(move |_t, pm, inputs, outputs| {
        let p = inputs[0];
        let dp = pm - p;
        let h = fs_phs::quasistatic_aperture_opening(rest_opening_m, p_close, dp);
        outputs[0] = fs_phs::bernoulli_volume_flow(width_m, h, dp, rho);
    });
    let phase_events: PhaseEventsEval<'g> = Box::new(move |pm| vec![(0, pm), (0, pm - p_close)]);
    orbit.bind_island(NodeId(0), island_eval, Some(phase_events))?;

    let omega_floor = TAU * dc_floor_hz;
    let port_eval: LinearPortEval<'g> = Box::new(move |s, _pm| {
        let omega = s.im.abs().max(omega_floor);
        let z = input_impedance(&duct, &gas, omega, LossModel::Bessel, termination)
            .map_or(C64::new(f64::NAN, f64::NAN), |r| r.impedance);
        vec![z.recip()]
    });
    orbit.bind_linear_port(NodeId(1), port_eval)?;
    orbit.validate()?;
    Ok(orbit)
}

/// First fundamental resonance `Im Z = 0` [rad/s] of a duct via TMM sweep.
pub fn bore_first_resonance(
    duct: &Duct,
    gas: &GasState,
    termination: Termination,
) -> Result<f64, OrbitError> {
    let sweep = impedance_sweep(
        duct,
        gas,
        TAU * 80.0,
        TAU * 700.0,
        6_000,
        LossModel::Bessel,
        termination,
    )
    .map_err(|_| OrbitError::BadParameter {
        what: "bore_impedance_sweep",
    })?;
    let peaks = impedance_peaks(&sweep);
    peaks
        .first()
        .map(|&idx| sweep[idx].omega)
        .ok_or(OrbitError::BadParameter {
            what: "no_bore_resonance_peak",
        })
}

/// Small-signal linear Hopf stability threshold for a 1-D autonomous
/// [`PortGraphOrbit`] at resonance `omega_res`, bisecting `Re(P(i omega_res)) -
/// d(island)/dx(x_eq)` across `[lo_param, hi_param]`.
pub fn linear_hopf_threshold(
    orbit: &mut PortGraphOrbit<'_>,
    omega_res: f64,
    lo_param: f64,
    hi_param: f64,
    rel_tol: f64,
) -> Result<f64, OrbitError> {
    if orbit.dim() != 1
        || !omega_res.is_finite()
        || omega_res <= 0.0
        || !lo_param.is_finite()
        || !hi_param.is_finite()
        || lo_param >= hi_param
        || !rel_tol.is_finite()
        || rel_tol <= 0.0
    {
        return Err(OrbitError::BadParameter {
            what: "linear_hopf_threshold",
        });
    }
    let saved = orbit.parameter();
    let damping_margin = |o: &mut PortGraphOrbit<'_>, param: f64| -> Result<f64, OrbitError> {
        o.set_parameter(param);
        let p_res = o.port(C64::new(0.0, omega_res))[0];
        let p_dc = o.port(C64::ZERO)[0].re;
        if !p_res.re.is_finite() || !p_dc.is_finite() {
            return Err(OrbitError::BadParameter {
                what: "non_finite_port_response",
            });
        }
        // Solve P_dc * x_eq = island(0, x_eq) near x_eq = 0 via damped fixed point.
        let mut x_eq = 0.0_f64;
        if p_dc.abs() > 1.0e-12 {
            let mut g = [0.0];
            for _ in 0..32 {
                o.island(0.0, &[x_eq], &mut g);
                let next = g[0] / p_dc;
                if (next - x_eq).abs() <= 1.0e-14 * (1.0 + x_eq.abs()) {
                    x_eq = next;
                    break;
                }
                x_eq = 0.5 * (x_eq + next);
            }
        }
        let eps = 1.0e-6;
        let (mut gp, mut gm) = ([0.0], [0.0]);
        o.island(0.0, &[x_eq + eps], &mut gp);
        o.island(0.0, &[x_eq - eps], &mut gm);
        let slope = (gp[0] - gm[0]) / (2.0 * eps);
        Ok(p_res.re - slope)
    };
    let mut lo = lo_param;
    let mut hi = hi_param;
    let f_lo = damping_margin(orbit, lo)?;
    let f_hi = damping_margin(orbit, hi)?;
    if !(f_lo > 0.0 && f_hi < 0.0) {
        orbit.set_parameter(saved);
        return Err(OrbitError::BadParameter {
            what: "hopf_bracket_no_sign_change",
        });
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if (hi - lo) <= rel_tol * mid.abs().max(1.0e-12) {
            orbit.set_parameter(saved);
            return Ok(mid);
        }
        if damping_margin(orbit, mid)? > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    orbit.set_parameter(saved);
    Ok(0.5 * (lo + hi))
}

fn orbit_ac_rms(orbit: &HbOrbit) -> f64 {
    let mut sum_sq = 0.0_f64;
    for row in &orbit.coeffs {
        for c in row.iter().skip(1) {
            sum_sq += 2.0 * (c.re * c.re + c.im * c.im);
        }
    }
    fs_math::det::sqrt(sum_sq)
}

fn solve_smooth_seed(
    orbit: &mut PortGraphOrbit<'_>,
    omega_guess: f64,
    param: f64,
    budget: &HbBudget,
    guesses: &[f64],
) -> Result<HbOrbit, OrbitError> {
    orbit.set_parameter(param);
    let anchor = HbAnchor::Autonomous { omega_guess };
    let seed_budget = HbBudget {
        deflate_equilibrium: true,
        ..*budget
    };
    let mut last_err = OrbitError::BadParameter {
        what: "hb_seed_failed",
    };
    for &guess in guesses {
        match solve_hb(orbit, anchor, guess, &seed_budget) {
            Ok(o) if orbit_ac_rms(&o) > 1.0e-3 => return Ok(o),
            Ok(_) => {
                last_err = OrbitError::TrivialCollapse;
            }
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

/// Lowest-parameter nontrivial periodic orbit on [`PortGraphOrbit`] via
/// pseudo-arclength autonomous branch continuation
/// (`fs_orbit::continue_autonomous_branch`).
///
/// Seeds two smooth small-amplitude orbits just above the linearized Hopf
/// threshold (when available) so continuation enters the branch cleanly without
/// colliding with beating/grazing corners, then marches along the branch in the
/// decreasing-amplitude direction.
///
/// Always reports how continuation terminated via [`ExistenceThreshold::ending`]:
/// - [`ThresholdEnding::HopfCollapse`]: converged orbits shrank to zero
///   oscillation amplitude with a linear Hopf point bracketed in the search;
/// - [`ThresholdEnding::FoldTurnaround`]: the branch decreased in parameter and
///   then reversed past its minimum with nontrivial amplitude (saddle-node fold);
/// - [`ThresholdEnding::StalledUpperBound`]: continuation stopped before either
///   ending was witnessed by a converged orbit (solver stall, singular
///   Jacobian, step-budget exhaustion, or hitting `min_param`); the returned
///   `threshold` is an upper bound only.
pub fn hb_existence_threshold(
    orbit: &mut PortGraphOrbit<'_>,
    omega_guess: f64,
    start_param: f64,
    min_param: f64,
    budget: &HbBudget,
) -> Result<ExistenceThreshold, OrbitError> {
    if !omega_guess.is_finite()
        || omega_guess <= 0.0
        || !start_param.is_finite()
        || !min_param.is_finite()
        || start_param <= min_param
    {
        return Err(OrbitError::BadParameter {
            what: "hb_existence_threshold",
        });
    }
    let saved = orbit.parameter();
    let d = orbit.dim();
    let span = (start_param - min_param).max(1.0);
    let hopf_opt = if d == 1 {
        linear_hopf_threshold(orbit, omega_guess, min_param, start_param, 1.0e-9).ok()
    } else {
        None
    };
    // A Newton solve can approach the trivial branch even when the search
    // interval excludes onset. Small amplitude alone cannot identify a Hopf point.
    let collapse_ending = if hopf_opt.is_some() {
        ThresholdEnding::HopfCollapse
    } else {
        ThresholdEnding::StalledUpperBound
    };

    // Build two nearby distinct-parameter seeds on the periodic branch, ordered
    // so the initial tangent points toward smaller oscillation amplitude.
    let mut seed_pair: Option<((f64, HbOrbit), (f64, HbOrbit))> = None;
    if let Some(hopf) = hopf_opt {
        for &(d_hi, d_lo) in &[
            (60.0_f64, 30.0_f64),
            (30.0, 12.0),
            (100.0, 50.0),
            (160.0, 80.0),
        ] {
            let p_hi = (hopf + d_hi).min(start_param);
            let p_lo = (hopf + d_lo).min(start_param);
            if p_hi <= p_lo + 1.0e-6 {
                continue;
            }
            let guesses = [0.22_f64, 0.14, 0.35, 0.08, 0.50];
            if let Ok(orb_hi) = solve_smooth_seed(orbit, omega_guess, p_hi, budget, &guesses) {
                let anchor_hi = HbAnchor::Autonomous {
                    omega_guess: orb_hi.omega,
                };
                orbit.set_parameter(p_lo);
                let orb_lo_res =
                    solve_hb_seeded(orbit, anchor_hi, orb_hi.packed_seed(&anchor_hi), budget)
                        .or_else(|_| {
                            solve_smooth_seed(orbit, orb_hi.omega, p_lo, budget, &guesses)
                        });
                if let Ok(orb_lo) = orb_lo_res
                    && orbit_ac_rms(&orb_lo) > 1.0e-3
                {
                    if orbit_ac_rms(&orb_lo) <= orbit_ac_rms(&orb_hi) {
                        seed_pair = Some(((p_hi, orb_hi), (p_lo, orb_lo)));
                    } else {
                        seed_pair = Some(((p_lo, orb_lo), (p_hi, orb_hi)));
                    }
                    break;
                }
            }
        }
    }
    if seed_pair.is_none() {
        let guesses = [0.6_f64, 0.35, 0.20, 0.14, 0.08];
        let orb0 = match solve_smooth_seed(orbit, omega_guess, start_param, budget, &guesses) {
            Ok(o) => o,
            Err(e) => {
                orbit.set_parameter(saved);
                return Err(e);
            }
        };
        let p1 = (start_param - (0.02 * span).clamp(5.0, 30.0)).max(min_param);
        let anchor0 = HbAnchor::Autonomous {
            omega_guess: orb0.omega,
        };
        orbit.set_parameter(p1);
        let orb1 = match solve_hb_seeded(orbit, anchor0, orb0.packed_seed(&anchor0), budget) {
            Ok(o) => o,
            Err(e) => {
                orbit.set_parameter(saved);
                return Err(e);
            }
        };
        seed_pair = Some(((start_param, orb0), (p1, orb1)));
    }
    let ((mut prev_p, mut prev_orb), (mut curr_p, mut curr_orb)) =
        seed_pair.expect("seed_pair initialized");

    let seed_start_p = prev_p.max(curr_p);
    let mut min_seen = prev_p.min(curr_p);
    let mut saw_param_drop = curr_p < prev_p - 1.0e-3;
    let param_scale = (0.20 * span).clamp(100.0, 500.0);
    // Keep `fs_orbit`'s internal oscillation floor well below `hopf_amp_tol` so
    // a supercritical branch reaches `HopfCollapse` on a converged orbit rather
    // than hitting `TrivialCollapse` / `ContinuationExhausted`.
    let min_osc = 5.0e-4_f64;
    let hopf_amp_tol = 5.0e-3_f64;
    let fold_turnaround_pa = 2.0_f64;
    let cont_budget = AutonomousContinuationBudget {
        harmonics: budget.harmonics,
        steps: 1,
        max_newton: budget.max_newton.clamp(20, 1024),
        max_attempts_per_step: 16,
        step_sizes: [0.04, 1.0e-5, 0.08],
        tolerance: budget.tolerance.clamp(1.0e-12, 1.0e-6),
        minimum_oscillation: min_osc,
        maximum_unknowns: 2048,
        maximum_payload_bytes: 64 * 1024 * 1024,
        maximum_residual_evaluations: 250_000,
        scales: AutonomousScales {
            states: vec![1.0; d],
            equations: vec![1.0; d],
            angular_frequency: omega_guess,
            parameter: param_scale,
        },
    };

    let mut ending = ThresholdEnding::StalledUpperBound;
    let mut steps_taken = 0usize;
    let mut final_ac_rms = orbit_ac_rms(&curr_orb);
    if final_ac_rms <= hopf_amp_tol {
        orbit.set_parameter(saved);
        return Ok(ExistenceThreshold {
            threshold: min_seen,
            ending: collapse_ending,
            final_ac_rms,
            steps_taken,
        });
    }

    const MAX_STEPS: usize = 200;
    'outer: while steps_taken < MAX_STEPS {
        if (prev_p - curr_p).abs() <= 1.0e-12 * param_scale {
            ending = ThresholdEnding::StalledUpperBound;
            break;
        }
        let curr_amp = orbit_ac_rms(&curr_orb);
        // Take small multi-step chunks while well away from amplitude zero so
        // vertical folds are rounded inside one continuation call (without
        // needing distinct seed parameters at the fold nose), and single
        // amplitude-scaled steps near a Hopf point.
        let chunk_steps = if curr_amp > 0.04 {
            4.min(MAX_STEPS - steps_taken)
        } else {
            1
        };
        let step_init = (0.30 * curr_amp).clamp(5.0e-4, 0.04);
        let step_budget = AutonomousContinuationBudget {
            steps: chunk_steps,
            step_sizes: [step_init, 1.0e-5, step_init.max(0.04)],
            ..cont_budget.clone()
        };
        let branch = match continue_autonomous_branch(
            orbit,
            [(prev_p, &prev_orb), (curr_p, &curr_orb)],
            &step_budget,
            || false,
        ) {
            Ok(b) => b,
            Err(
                AutonomousContinuationError::Numerical(
                    OrbitError::TrivialCollapse
                    | OrbitError::ContinuationExhausted { .. }
                    | OrbitError::NewtonStalled { .. }
                    | OrbitError::SingularJacobian,
                )
                | AutonomousContinuationError::Invalid(_),
            ) => {
                ending = ThresholdEnding::StalledUpperBound;
                break;
            }
            Err(AutonomousContinuationError::Numerical(e)) => {
                orbit.set_parameter(saved);
                return Err(e);
            }
            Err(_) => {
                ending = ThresholdEnding::StalledUpperBound;
                break;
            }
        };

        for next_pt in branch.points.iter().skip(2) {
            let next_p = next_pt.parameter;
            let next_amp = orbit_ac_rms(&next_pt.orbit);
            if !next_p.is_finite() || next_p < min_param {
                ending = ThresholdEnding::StalledUpperBound;
                break 'outer;
            }
            steps_taken += 1;
            final_ac_rms = next_amp;
            if next_amp > min_osc && next_p < min_seen {
                min_seen = next_p;
                if min_seen < seed_start_p - 1.0e-3 {
                    saw_param_drop = true;
                }
            }
            let turning_up = next_p > curr_p;
            prev_p = curr_p;
            prev_orb = curr_orb;
            curr_p = next_p;
            curr_orb = next_pt.orbit.clone();

            if next_amp <= hopf_amp_tol {
                ending = collapse_ending;
                break 'outer;
            }
            // Confirmed subcritical saddle-node fold turnaround on a converged orbit.
            if saw_param_drop
                && turning_up
                && next_amp > 2.0 * hopf_amp_tol
                && next_p > min_seen + fold_turnaround_pa
            {
                ending = ThresholdEnding::FoldTurnaround;
                break 'outer;
            }
            if hopf_opt.is_some_and(|h| next_p > h + 250.0) {
                ending = ThresholdEnding::StalledUpperBound;
                break 'outer;
            }
        }
    }

    orbit.set_parameter(saved);
    Ok(ExistenceThreshold {
        threshold: min_seen,
        ending,
        final_ac_rms,
        steps_taken,
    })
}

fn rms(window: &[f64]) -> f64 {
    if window.is_empty() {
        return 0.0;
    }
    let mean_sq = window.iter().map(|v| v * v).sum::<f64>() / window.len() as f64;
    fs_math::det::sqrt(mean_sq)
}

fn is_sounding_tail(signal: &[f64], floor_pa: f64, ratio: f64) -> bool {
    let n = signal.len();
    if n < 3 {
        return false;
    }
    let mid = rms(&signal[n / 3..2 * n / 3]);
    let tail = rms(&signal[2 * n / 3..]);
    tail > floor_pa && tail > ratio * mid
}

fn realize_cached_line(
    duct: &Duct,
    gas: &GasState,
    termination: Termination,
    sample_rate_hz: u32,
    line_samples: usize,
) -> Result<
    (
        fs_vfit::discretize::DelayedFilter,
        crate::driving_point::LineRealization,
    ),
    OrbitError,
> {
    let Some(first_seg) = duct.segments.first() else {
        return Err(OrbitError::BadParameter { what: "empty_duct" });
    };
    let r = first_seg.inlet_radius();
    let zc = gas.density * gas.sound_speed / (core::f64::consts::PI * r * r);
    crate::driving_point::characteristic_line_realized_with_ladder(
        duct,
        gas,
        termination,
        sample_rate_hz,
        line_samples,
        zc,
        None,
        None,
        None,
    )
    .map_err(|_| OrbitError::BadParameter {
        what: "td_line_realize",
    })
}

fn build_cached_voice(
    duct: &Duct,
    gas: &GasState,
    reed: BeatingReed,
    sample_rate_hz: u32,
    cached_line: &(
        fs_vfit::discretize::DelayedFilter,
        crate::driving_point::LineRealization,
    ),
) -> Result<ReedBoreVoice, OrbitError> {
    let mut voice = ReedBoreVoice::with_line(
        duct,
        gas,
        reed,
        PlateBank::default(),
        1.0,
        sample_rate_hz,
        |_| Ok((cached_line.0.clone(), cached_line.1.clone())),
    )
    .map_err(|_| OrbitError::BadParameter {
        what: "td_voice_init",
    })?;
    voice
        .enable_port_graph()
        .map_err(|_| OrbitError::BadParameter {
            what: "td_port_graph_enable",
        })?;
    Ok(voice)
}

fn td_speaks_from_rest(
    duct: &Duct,
    gas: &GasState,
    reed_base: BeatingReed,
    sample_rate_hz: u32,
    duration_s: f64,
    pm_pa: f64,
    cfg: &TdSweepConfig,
    cached_line: &(
        fs_vfit::discretize::DelayedFilter,
        crate::driving_point::LineRealization,
    ),
) -> Result<bool, OrbitError> {
    let mut reed = reed_base;
    reed.blowing_pressure_pa = pm_pa;
    let total = (duration_s * f64::from(sample_rate_hz)) as usize;
    let mut voice = build_cached_voice(duct, gas, reed, sample_rate_hz, cached_line)?;
    let mut out = vec![0.0; total];
    voice
        .step_block(&mut out)
        .map_err(|_| OrbitError::BadParameter {
            what: "td_voice_step",
        })?;
    Ok(is_sounding_tail(
        &out,
        cfg.tail_rms_floor_pa,
        cfg.tail_to_mid_ratio,
    ))
}

fn td_survives_extinction(
    duct: &Duct,
    gas: &GasState,
    reed_base: BeatingReed,
    sample_rate_hz: u32,
    pm_pa: f64,
    cfg: &TdSweepConfig,
    cached_line: &(
        fs_vfit::discretize::DelayedFilter,
        crate::driving_point::LineRealization,
    ),
) -> Result<bool, OrbitError> {
    let mut reed = reed_base;
    reed.blowing_pressure_pa = cfg.hard_blowing_pa;
    let prime_n = (cfg.extinction_prime_s * f64::from(sample_rate_hz)) as usize;
    let hold_n = (cfg.extinction_hold_s * f64::from(sample_rate_hz)) as usize;
    let mut voice = build_cached_voice(duct, gas, reed, sample_rate_hz, cached_line)?;
    let mut prime_buf = vec![0.0; prime_n];
    voice
        .step_block(&mut prime_buf)
        .map_err(|_| OrbitError::BadParameter {
            what: "td_extinction_prime_step",
        })?;
    voice.set_blowing_pressure(pm_pa);
    let mut hold_buf = vec![0.0; hold_n];
    voice
        .step_block(&mut hold_buf)
        .map_err(|_| OrbitError::BadParameter {
            what: "td_extinction_hold_step",
        })?;
    Ok(is_sounding_tail(
        &hold_buf,
        cfg.tail_rms_floor_pa,
        cfg.tail_to_mid_ratio,
    ))
}

fn bisect_td_predicate(
    lo_silent: f64,
    hi_sounding: f64,
    hint: Option<(f64, f64)>,
    rel_tol: f64,
    mut speaks: impl FnMut(f64) -> Result<bool, OrbitError>,
) -> Result<(f64, f64), OrbitError> {
    let (mut lo, mut hi) = if let Some((h_lo, h_hi)) = hint {
        let clamped_lo = h_lo.clamp(lo_silent, hi_sounding);
        let clamped_hi = h_hi.clamp(lo_silent, hi_sounding);
        if clamped_lo < clamped_hi && !speaks(clamped_lo)? && speaks(clamped_hi)? {
            (clamped_lo, clamped_hi)
        } else {
            if speaks(lo_silent)? || !speaks(hi_sounding)? {
                return Err(OrbitError::BadParameter {
                    what: "td_bisection_bracket",
                });
            }
            (lo_silent, hi_sounding)
        }
    } else {
        if speaks(lo_silent)? || !speaks(hi_sounding)? {
            return Err(OrbitError::BadParameter {
                what: "td_bisection_bracket",
            });
        }
        (lo_silent, hi_sounding)
    };
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let half_width = 0.5 * (hi - lo);
        if half_width <= rel_tol * mid.abs().max(1.0e-12) {
            return Ok((mid, half_width));
        }
        if speaks(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok((0.5 * (lo + hi), 0.5 * (hi - lo)))
}

/// Compute HB Hopf + existence thresholds on `PortGraphOrbit` and compare
/// against W1a time-domain onset and extinction sweeps on the exact same
/// reed-bore graph and cards.
pub fn reed_thresholds(
    graph: &PortGraph,
    duct: &Duct,
    gas: &GasState,
    reed: BeatingReed,
    termination: Termination,
    budget: &HbBudget,
    td: &TdSweepConfig,
) -> Result<ThresholdReport, OrbitError> {
    if td.harmonics_ladder.len() < 2
        || td.sample_rates_hz.is_empty()
        || !td.bisection_rel_tol.is_finite()
        || td.bisection_rel_tol <= 0.0
    {
        return Err(OrbitError::BadParameter {
            what: "td_sweep_config",
        });
    }
    let mut orbit =
        build_reed_bore_orbit(graph, duct.clone(), *gas, reed, termination, td.dc_floor_hz)
            .map_err(|_| OrbitError::BadParameter {
                what: "port_graph_orbit_build",
            })?;
    let omega_res = bore_first_resonance(duct, gas, termination)?;
    let hopf_pa = linear_hopf_threshold(
        &mut orbit,
        omega_res,
        td.min_pressure_pa,
        td.hard_blowing_pa,
        1.0e-9,
    )?;

    let mut harmonic_thresholds_pa = Vec::with_capacity(td.harmonics_ladder.len());
    let mut harmonic_endings = Vec::with_capacity(td.harmonics_ladder.len());
    for &n_harm in &td.harmonics_ladder {
        let rung_budget = HbBudget {
            harmonics: n_harm,
            ..*budget
        };
        let res = hb_existence_threshold(
            &mut orbit,
            omega_res,
            td.hard_blowing_pa,
            td.min_pressure_pa,
            &rung_budget,
        )?;
        harmonic_thresholds_pa.push(res.threshold);
        harmonic_endings.push(res.ending);
    }
    let existence_pa = *harmonic_thresholds_pa
        .last()
        .ok_or(OrbitError::BadParameter {
            what: "empty_harmonics_ladder",
        })?;
    let existence_ending = *harmonic_endings.last().ok_or(OrbitError::BadParameter {
        what: "empty_harmonics_ladder",
    })?;
    let prev_hb = harmonic_thresholds_pa[harmonic_thresholds_pa.len() - 2];
    let hb_truncation_bound_pa = (existence_pa - prev_hb).abs();

    let finest_rate = *td.sample_rates_hz.last().ok_or(OrbitError::BadParameter {
        what: "empty_sample_rates",
    })?;
    let mut td_onset_ladder_pa = Vec::with_capacity(td.sample_rates_hz.len());
    let mut last_half_width = 0.0_f64;
    let mut finest_line = None;
    for (idx, &rate) in td.sample_rates_hz.iter().enumerate() {
        let onset_n = (td.onset_duration_s * f64::from(rate)) as usize;
        let ext_n = ((td.extinction_prime_s + td.extinction_hold_s) * f64::from(rate)) as usize;
        let line_n = if idx + 1 == td.sample_rates_hz.len() {
            onset_n.max(ext_n)
        } else {
            onset_n
        };
        let cached = realize_cached_line(duct, gas, termination, rate, line_n)?;
        let hint = td_onset_ladder_pa
            .last()
            .copied()
            .map(|prev| (prev - 80.0, prev + 80.0))
            .or_else(|| Some((hopf_pa - 120.0, hopf_pa + 160.0)));
        let (onset, hw) = bisect_td_predicate(
            td.min_pressure_pa,
            td.hard_blowing_pa,
            hint,
            td.bisection_rel_tol,
            |pm| td_speaks_from_rest(duct, gas, reed, rate, td.onset_duration_s, pm, td, &cached),
        )?;
        td_onset_ladder_pa.push(onset);
        last_half_width = hw;
        if idx + 1 == td.sample_rates_hz.len() {
            finest_line = Some(cached);
        }
    }
    let td_onset_pa = *td_onset_ladder_pa.last().ok_or(OrbitError::BadParameter {
        what: "empty_sample_rates",
    })?;
    let td_dt_bound_pa = if td_onset_ladder_pa.len() >= 2 {
        (td_onset_pa - td_onset_ladder_pa[td_onset_ladder_pa.len() - 2]).abs()
    } else {
        0.0
    };

    let finest_cached = finest_line.expect("finest sample rate realized");
    let ext_hint = Some((existence_pa - 160.0, td_onset_pa + 80.0));
    let (td_extinction_pa, ext_hw) = bisect_td_predicate(
        td.min_pressure_pa,
        td.hard_blowing_pa,
        ext_hint,
        td.bisection_rel_tol,
        |pm| td_survives_extinction(duct, gas, reed, finest_rate, pm, td, &finest_cached),
    )?;
    let bisection_half_width_pa = last_half_width.max(ext_hw);
    let combined_bound_rel =
        (hb_truncation_bound_pa + td_dt_bound_pa + bisection_half_width_pa) / td_onset_pa;

    Ok(ThresholdReport {
        hopf_pa,
        existence_pa,
        existence_ending,
        td_onset_pa,
        td_extinction_pa,
        hb_hysteresis_pa: hopf_pa - existence_pa,
        td_hysteresis_pa: td_onset_pa - td_extinction_pa,
        hb_truncation_bound_pa,
        td_dt_bound_pa,
        bisection_half_width_pa,
        combined_bound_rel,
        harmonics: td.harmonics_ladder.clone(),
        harmonic_thresholds_pa,
        harmonic_endings,
        sample_rates_hz: td.sample_rates_hz.clone(),
        td_onset_ladder_pa,
        dc_floor_hz: td.dc_floor_hz,
    })
}
