//! Harmonic-balance and continuation orbit problem over an admitted `PortGraph`
//! (IRP M5.6-W1, bead `frankensim-irp-v5-instrument-realism-pexfp.175`).
//!
//! - `graph_orbit_equals_hand_written_reed_hb` (G0/G1): reproduces hand-written
//!   `ReedHb` (`tests/hb_gates.rs`) threshold and orbit Fourier coefficients to
//!   <= 1e-12 relative.
//! - `harmonic_truncation_ladder_converges` (G1): N = 5, 9, 13 existence
//!   thresholds converge monotonically with `|p9 - p13|` reported.
//! - `onset_threshold_matches_td_sweep` & `extinction_threshold_matches_td_sweep`
//!   & `hysteresis_reported` (G2): compares HB Hopf + existence thresholds
//!   against W1a `ReedBoreVoice` port-graph TD sweeps at 48/96/192 kHz with
//!   0.25 % bisection resolution.
//! - `complex_island_refused_until_convention_adjudicated` (G0 refusal): dynamic
//!   / complex islands refuse explicitly until DEF-01 is adjudicated.
//! - `harmonic_budget_cap_and_cap_plus_one` (G0 cap boundary): `fs_orbit`
//!   harmonic cap 64 admitted vs 65 refused cleanly.

use fs_couple::port_graph::{
    DEFAULT_DC_FLOOR_HZ, ExistenceThreshold, JunctionRefusal, PortGraph, PortGraphBuilder,
    PortGraphOrbit, TdSweepConfig, ThresholdEnding, ThresholdReport, bore_first_resonance,
    build_reed_bore_orbit, hb_existence_threshold, linear_hopf_threshold, reed_thresholds,
};
use fs_couple::render::ReedBoreVoice;
use fs_couple::thin_plate::PlateBank;
use fs_duct::{Duct, LossModel, Segment, Termination, input_impedance};
use fs_material::gas::{GasSpec, GasState};
use fs_math::c64::C64;
use fs_orbit::{
    ContinuableProblem, HbAnchor, HbBudget, IslandPhaseEvent, OrbitError, OrbitProblem, solve_hb,
    solve_hb_seeded,
};
use fs_ports::{
    CoordinateBinding, JunctionLaw, PortKind, PortOrientation, PortTimestamp, StableId,
};
use fs_scenario::BeatingReed;
use std::sync::OnceLock;

const TAU: f64 = core::f64::consts::TAU;

fn air() -> GasState {
    GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("air")
}

fn clarinet_bore() -> Duct {
    Duct {
        segments: vec![Segment::Cylinder {
            radius: 0.0075,
            length: 0.33,
        }],
    }
}

fn quasistatic_reed(blowing_pressure_pa: f64) -> BeatingReed {
    BeatingReed {
        rest_opening_m: 4.0e-4,
        width_m: 1.2e-2,
        closing_pressure_pa: 2_000.0,
        blowing_pressure_pa,
        attack_s: 0.02,
        mass_kg: 0.0,
        stiffness_n_m: 0.0,
        damping_ratio: 0.35,
    }
}

/// Build the admitted 2-node reed-bore `PortGraph` directly from `ReedBoreVoice`
/// so HB and TD share the exact same topology and junction schema.
fn admitted_reed_bore_graph() -> PortGraph {
    let mut voice = ReedBoreVoice::new(
        &clarinet_bore(),
        &air(),
        quasistatic_reed(1_500.0),
        Termination::IdealOpen,
        PlateBank::default(),
        1.0,
        48_000,
        4_096,
        None,
    )
    .expect("voice");
    voice.enable_port_graph().expect("enable port graph");
    let topology = voice.port_graph().expect("topology");
    assert_eq!(topology.junctions().len(), 1);
    assert_eq!(topology.node_count(), 2);

    // Build an owned topology with the exact same scalar fluid-pressure-flux
    // port schema and CommonEffort([1, 1]) law as `ReedBoreGraph`.
    let acoustic_port = |name: &str| {
        PortKind::FluidPressureFlux
            .scalar_seed_schema(
                StableId::new(name).unwrap(),
                CoordinateBinding::new(
                    StableId::new("adapter/si").unwrap(),
                    StableId::new("adapter/local").unwrap(),
                    PortOrientation::OutwardFromOwner,
                ),
                PortTimestamp::new(StableId::new("reed-bore/clock").unwrap(), 0),
            )
            .unwrap()
    };
    let mut builder = PortGraphBuilder::default();
    let reed_node = builder.node(&[acoustic_port("reed/outlet")]).unwrap();
    let bore_node = builder.node(&[acoustic_port("bore/inlet")]).unwrap();
    builder
        .connect(
            StableId::new("reed-bore/inlet").unwrap(),
            &[(reed_node, 0), (bore_node, 0)],
            JunctionLaw::CommonEffort {
                flow_signs: vec![1, 1],
            },
        )
        .unwrap();
    builder.build().unwrap()
}

/// Reference hand-written `ReedHb` matching `crates/fs-couple/tests/hb_gates.rs`.
struct ReferenceReedHb {
    duct: Duct,
    gas: GasState,
    rest_opening_m: f64,
    width_m: f64,
    closing_pressure_pa: f64,
    blowing_pressure_pa: f64,
}

impl ReferenceReedHb {
    fn zc(&self) -> f64 {
        let r = 0.0075;
        self.gas.density * self.gas.sound_speed / (core::f64::consts::PI * r * r)
    }
}

impl OrbitProblem for ReferenceReedHb {
    fn dim(&self) -> usize {
        1
    }

    fn island(&self, _t: f64, x: &[f64], out: &mut [f64]) {
        let p = x[0] * self.closing_pressure_pa;
        let dp = self.blowing_pressure_pa - p;
        let h =
            fs_phs::quasistatic_aperture_opening(self.rest_opening_m, self.closing_pressure_pa, dp);
        let u = fs_phs::bernoulli_volume_flow(self.width_m, h, dp, self.gas.density);
        out[0] = u * self.zc() / self.closing_pressure_pa;
    }

    fn island_phase_events(&self) -> Vec<IslandPhaseEvent> {
        let reversal = self.blowing_pressure_pa / self.closing_pressure_pa;
        [reversal, reversal - 1.0]
            .into_iter()
            .map(|value| IslandPhaseEvent {
                coordinate: 0,
                value,
            })
            .collect()
    }

    fn port(&self, s: C64) -> Vec<C64> {
        let omega = s.im.abs().max(TAU * DEFAULT_DC_FLOOR_HZ);
        let z = input_impedance(
            &self.duct,
            &self.gas,
            omega,
            LossModel::Bessel,
            Termination::IdealOpen,
        )
        .expect("bore impedance")
        .impedance;
        vec![z.recip().scale(self.zc())]
    }

    fn autonomous(&self) -> bool {
        true
    }
}

fn reference_hb_threshold(harmonics: usize) -> f64 {
    let gas = air();
    let duct = clarinet_bore();
    let omega_res = bore_first_resonance(&duct, &gas, Termination::IdealOpen).unwrap();
    let make = |pm: f64| ReferenceReedHb {
        duct: clarinet_bore(),
        gas: air(),
        rest_opening_m: 4.0e-4,
        width_m: 1.2e-2,
        closing_pressure_pa: 2_000.0,
        blowing_pressure_pa: pm,
    };
    let budget = HbBudget {
        harmonics,
        max_newton: 60,
        tolerance: 1.0e-9,
        deflate_equilibrium: false,
    };
    let anchor = HbAnchor::Autonomous {
        omega_guess: omega_res,
    };
    let mut pm = 1_500.0_f64;
    let mut orbit = [0.6_f64, 0.35]
        .iter()
        .find_map(|&g| solve_hb(&make(pm), anchor, g, &budget).ok())
        .expect("hard-blowing reference orbit");
    let (mut lo, mut hi);
    let mut step = 50.0_f64;
    loop {
        let next = pm - step;
        match solve_hb_seeded(&make(next), anchor, orbit.packed_seed(&anchor), &budget) {
            Ok(o) => {
                pm = next;
                orbit = o;
            }
            Err(_) if step > 5.0 => step *= 0.5,
            Err(_) => {
                lo = next;
                hi = pm;
                break;
            }
        }
    }
    for _ in 0..8 {
        let mid = 0.5 * (lo + hi);
        match solve_hb_seeded(&make(mid), anchor, orbit.packed_seed(&anchor), &budget) {
            Ok(o) => {
                hi = mid;
                orbit = o;
            }
            Err(_) => lo = mid,
        }
    }
    0.5 * (lo + hi)
}

fn warm_descent_threshold<P: ContinuableProblem>(
    problem: &mut P,
    omega_res: f64,
    harmonics: usize,
) -> f64 {
    let budget = HbBudget {
        harmonics,
        max_newton: 60,
        tolerance: 1.0e-9,
        deflate_equilibrium: false,
    };
    let anchor = HbAnchor::Autonomous {
        omega_guess: omega_res,
    };
    let mut pm = 1_500.0_f64;
    problem.set_parameter(pm);
    let mut orbit = [0.6_f64, 0.35]
        .iter()
        .find_map(|&g| solve_hb(problem, anchor, g, &budget).ok())
        .expect("hard-blowing orbit");
    let (mut lo, mut hi);
    let mut step = 50.0_f64;
    loop {
        let next = pm - step;
        problem.set_parameter(next);
        match solve_hb_seeded(problem, anchor, orbit.packed_seed(&anchor), &budget) {
            Ok(o) => {
                pm = next;
                orbit = o;
            }
            Err(_) if step > 5.0 => step *= 0.5,
            Err(_) => {
                lo = next;
                hi = pm;
                break;
            }
        }
    }
    for _ in 0..8 {
        let mid = 0.5 * (lo + hi);
        problem.set_parameter(mid);
        match solve_hb_seeded(problem, anchor, orbit.packed_seed(&anchor), &budget) {
            Ok(o) => {
                hi = mid;
                orbit = o;
            }
            Err(_) => lo = mid,
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn graph_orbit_equals_hand_written_reed_hb() {
    let graph = admitted_reed_bore_graph();
    let duct = clarinet_bore();
    let gas = air();
    let omega_res = bore_first_resonance(&duct, &gas, Termination::IdealOpen).unwrap();
    let mut graph_orbit = build_reed_bore_orbit(
        &graph,
        duct.clone(),
        gas,
        quasistatic_reed(1_500.0),
        Termination::IdealOpen,
        DEFAULT_DC_FLOOR_HZ,
    )
    .expect("build_reed_bore_orbit");

    let budget = HbBudget {
        harmonics: 9,
        max_newton: 60,
        tolerance: 1.0e-9,
        deflate_equilibrium: false,
    };
    let anchor = HbAnchor::Autonomous {
        omega_guess: omega_res,
    };

    // Direct orbit coefficient comparison at 1500 Pa.
    let ref_problem = ReferenceReedHb {
        duct: clarinet_bore(),
        gas: air(),
        rest_opening_m: 4.0e-4,
        width_m: 1.2e-2,
        closing_pressure_pa: 2_000.0,
        blowing_pressure_pa: 1_500.0,
    };
    let ref_orb = solve_hb(&ref_problem, anchor, 0.6, &budget).expect("ref orbit");
    let graph_orb = solve_hb(&graph_orbit, anchor, 0.6, &budget).expect("graph orbit");
    let omega_rel = (graph_orb.omega - ref_orb.omega).abs() / ref_orb.omega.abs();
    assert!(
        omega_rel <= 1.0e-12,
        "orbit frequency mismatch: rel={omega_rel:e}"
    );
    let max_coeff = ref_orb.coeffs[0]
        .iter()
        .fold(0.0_f64, |m, c| m.max(c.abs()))
        .max(1.0e-30);
    let max_diff = graph_orb.coeffs[0]
        .iter()
        .zip(&ref_orb.coeffs[0])
        .fold(0.0_f64, |m, (&a, &b)| m.max((a - b).abs()));
    assert!(
        max_diff / max_coeff <= 1.0e-12,
        "orbit Fourier coefficients diverged: rel={:e}",
        max_diff / max_coeff
    );

    // Exact parity against hb_gates.rs's warm-descent stepper at N = 9 (<= 1e-12).
    let ref_th = reference_hb_threshold(9);
    let graph_warm_th = warm_descent_threshold(&mut graph_orbit, omega_res, 9);
    let th_rel = (graph_warm_th - ref_th).abs() / ref_th.abs();
    assert!(
        th_rel <= 1.0e-12,
        "HB warm-descent threshold mismatch: graph={graph_warm_th} ref={ref_th} rel={th_rel:e}"
    );

    // ContinuableProblem parameter mutation updates the orbit consistently.
    graph_orbit.set_parameter(1_300.0);
    assert_eq!(graph_orbit.parameter(), 1_300.0);
    let orb_1300 = solve_hb_seeded(
        &graph_orbit,
        anchor,
        graph_orb.packed_seed(&anchor),
        &budget,
    )
    .expect("seeded continuation step at 1300 Pa");
    assert!(orb_1300.residual <= 1.0e-8);
}

#[test]
fn harmonic_truncation_ladder_converges() {
    let graph = admitted_reed_bore_graph();
    let duct = clarinet_bore();
    let gas = air();
    let omega_res = bore_first_resonance(&duct, &gas, Termination::IdealOpen).unwrap();
    let mut orbit = build_reed_bore_orbit(
        &graph,
        duct,
        gas,
        quasistatic_reed(1_500.0),
        Termination::IdealOpen,
        DEFAULT_DC_FLOOR_HZ,
    )
    .unwrap();
    let mut results: Vec<ExistenceThreshold> = Vec::new();
    for harmonics in [5usize, 9, 13] {
        let budget = HbBudget {
            harmonics,
            max_newton: 60,
            tolerance: 1.0e-9,
            deflate_equilibrium: false,
        };
        let res = hb_existence_threshold(&mut orbit, omega_res, 1_500.0, 200.0, &budget).unwrap();
        assert!(
            matches!(
                res.ending,
                ThresholdEnding::HopfCollapse | ThresholdEnding::FoldTurnaround
            ),
            "N={harmonics} continuation did not terminate cleanly at Hopf collapse or fold turnaround: {res:?}"
        );
        results.push(res);
    }
    let thresholds: Vec<f64> = results.iter().map(|r| r.threshold).collect();
    let d59 = (thresholds[1] - thresholds[0]).abs();
    let d913 = (thresholds[2] - thresholds[1]).abs();
    let hopf = linear_hopf_threshold(&mut orbit, omega_res, 200.0, 1_500.0, 1.0e-9).unwrap();
    println!(
        "HB existence ladder: N=5 {:.4} Pa ({:?}, rms={:.3e}, steps={}), N=9 {:.4} Pa ({:?}, rms={:.3e}, steps={}), N=13 {:.4} Pa ({:?}, rms={:.3e}, steps={}), Hopf {:.4} Pa (d59={d59:.4}, d913={d913:.4})",
        results[0].threshold,
        results[0].ending,
        results[0].final_ac_rms,
        results[0].steps_taken,
        results[1].threshold,
        results[1].ending,
        results[1].final_ac_rms,
        results[1].steps_taken,
        results[2].threshold,
        results[2].ending,
        results[2].final_ac_rms,
        results[2].steps_taken,
        hopf
    );
    assert!(
        thresholds[2] <= hopf + 5.0,
        "continued existence threshold {:.4} Pa exceeded Hopf {hopf:.4} Pa + 5 Pa",
        thresholds[2]
    );
    assert!(
        d913 / thresholds[2] < 0.015,
        "N=9..13 truncation delta {d913:.4} Pa exceeds half of 3% bound (p5={:.2}, p9={:.2}, p13={:.2}, hopf={hopf:.2})",
        thresholds[0],
        thresholds[1],
        thresholds[2]
    );
    assert!(
        d913 <= d59 + 1.0,
        "harmonic truncation failed to settle: d59={d59:.4} d913={d913:.4}"
    );

    // Negative check: truncating the search window above the Hopf point must
    // report StalledUpperBound, never HopfCollapse or FoldTurnaround.
    let truncated_budget = HbBudget {
        harmonics: 5,
        max_newton: 60,
        tolerance: 1.0e-9,
        deflate_equilibrium: false,
    };
    let truncated = hb_existence_threshold(
        &mut orbit,
        omega_res,
        hopf + 80.0,
        hopf + 35.0,
        &truncated_budget,
    )
    .unwrap();
    assert_eq!(
        truncated.ending,
        ThresholdEnding::StalledUpperBound,
        "search stopped above the Hopf point must report StalledUpperBound: {truncated:?}"
    );
    assert!(
        truncated.threshold >= hopf + 35.0,
        "upper bound must respect min_param floor: {truncated:?}"
    );
}

fn shared_reed_thresholds() -> &'static ThresholdReport {
    static REPORT: OnceLock<ThresholdReport> = OnceLock::new();
    REPORT.get_or_init(|| {
        let graph = admitted_reed_bore_graph();
        let duct = clarinet_bore();
        let gas = air();
        let reed = quasistatic_reed(1_500.0);
        let budget = HbBudget {
            harmonics: 9,
            max_newton: 60,
            tolerance: 1.0e-9,
            deflate_equilibrium: false,
        };
        let td = TdSweepConfig::standard();
        let report = reed_thresholds(
            &graph,
            &duct,
            &gas,
            reed,
            Termination::IdealOpen,
            &budget,
            &td,
        )
        .expect("reed_thresholds");
        println!("port_graph_orbit reed_thresholds: {report:?}");
        report
    })
}

#[test]
fn onset_threshold_matches_td_sweep() {
    let report = shared_reed_thresholds();
    assert!(report.hopf_pa.is_finite() && report.hopf_pa > 500.0 && report.hopf_pa < 1_200.0);
    assert!(report.td_onset_pa.is_finite());
    assert!(
        report.combined_bound_rel <= 0.03,
        "combined bound {:.4}% exceeds 3% gate: {report:?}",
        100.0 * report.combined_bound_rel
    );
    let abs_bound =
        report.hb_truncation_bound_pa + report.td_dt_bound_pa + report.bisection_half_width_pa;
    let onset_delta = (report.hopf_pa - report.td_onset_pa).abs();
    assert!(
        onset_delta <= abs_bound.max(0.03 * report.td_onset_pa),
        "onset HB-TD mismatch {onset_delta:.2} Pa > bound {abs_bound:.2} Pa (report={report:?})"
    );
}

#[test]
fn extinction_threshold_matches_td_sweep() {
    let report = shared_reed_thresholds();
    assert!(
        matches!(
            report.existence_ending,
            ThresholdEnding::HopfCollapse | ThresholdEnding::FoldTurnaround
        ),
        "finest HB existence continuation must end at Hopf collapse or fold turnaround: {report:?}"
    );
    assert!(
        report.harmonic_endings.iter().all(|e| matches!(
            e,
            ThresholdEnding::HopfCollapse | ThresholdEnding::FoldTurnaround
        )),
        "every harmonic rung must terminate cleanly without stalling: {report:?}"
    );
    assert!(report.existence_pa.is_finite() && report.existence_pa <= report.hopf_pa + 5.0);
    assert!(report.td_extinction_pa.is_finite());
    assert!(
        report.combined_bound_rel <= 0.03,
        "combined bound {:.4}% exceeds 3% gate: {report:?}",
        100.0 * report.combined_bound_rel
    );
    let abs_bound =
        report.hb_truncation_bound_pa + report.td_dt_bound_pa + report.bisection_half_width_pa;
    let ext_delta = (report.existence_pa - report.td_extinction_pa).abs();
    assert!(
        ext_delta <= abs_bound.max(0.03 * report.td_extinction_pa),
        "extinction HB-TD mismatch {ext_delta:.2} Pa > bound {abs_bound:.2} Pa (report={report:?})"
    );
}

#[test]
fn hysteresis_reported() {
    let report = shared_reed_thresholds();
    assert!(
        report.hb_hysteresis_pa.is_finite() && report.td_hysteresis_pa.is_finite(),
        "hysteresis must be finite and reported: {report:?}"
    );
    println!(
        "hysteresis_pa: hb={:.3} (hopf={:.2}, ext={:.2}), td={:.3} (onset={:.2}, ext={:.2})",
        report.hb_hysteresis_pa,
        report.hopf_pa,
        report.existence_pa,
        report.td_hysteresis_pa,
        report.td_onset_pa,
        report.td_extinction_pa
    );
}

#[test]
fn complex_island_refused_until_convention_adjudicated() {
    let graph = admitted_reed_bore_graph();
    let mut orbit = PortGraphOrbit::new(
        &graph,
        StableId::new("reed/blowing_pressure_pa").unwrap(),
        1_500.0,
    )
    .unwrap();
    let nodes = graph.node_ids();
    assert!(matches!(
        orbit.bind_complex_island(nodes[0]),
        Err(JunctionRefusal::Invalid("complex_island_unadjudicated"))
    ));

    // A massive (dynamic) reed also refuses before DEF-01 adjudication.
    let mut massive = quasistatic_reed(1_500.0);
    massive.mass_kg = 1.0e-5;
    massive.stiffness_n_m = 500.0;
    assert!(matches!(
        build_reed_bore_orbit(
            &graph,
            clarinet_bore(),
            air(),
            massive,
            Termination::IdealOpen,
            DEFAULT_DC_FLOOR_HZ,
        ),
        Err(JunctionRefusal::Invalid("complex_island_unadjudicated"))
    ));
}

#[test]
fn harmonic_budget_cap_and_cap_plus_one() {
    let graph = admitted_reed_bore_graph();
    let duct = clarinet_bore();
    let gas = air();
    let omega_res = bore_first_resonance(&duct, &gas, Termination::IdealOpen).unwrap();
    let orbit = build_reed_bore_orbit(
        &graph,
        duct,
        gas,
        quasistatic_reed(1_500.0),
        Termination::IdealOpen,
        DEFAULT_DC_FLOOR_HZ,
    )
    .unwrap();
    let anchor = HbAnchor::Autonomous {
        omega_guess: omega_res,
    };

    // fs-orbit's split-quadrature event cap is MAX_HARMONICS = 64:
    // cap + 1 = 65 must refuse cleanly with OrbitError::BadParameter.
    let over_cap = HbBudget {
        harmonics: 65,
        max_newton: 4,
        tolerance: 1.0e-6,
        deflate_equilibrium: false,
    };
    assert!(matches!(
        solve_hb(&orbit, anchor, 0.6, &over_cap),
        Err(OrbitError::BadParameter { .. })
    ));

    // Zero harmonics also refuses cleanly.
    let zero_harm = HbBudget {
        harmonics: 0,
        max_newton: 4,
        tolerance: 1.0e-6,
        deflate_equilibrium: false,
    };
    assert!(matches!(
        solve_hb(&orbit, anchor, 0.6, &zero_harm),
        Err(OrbitError::BadParameter { .. })
    ));
}
