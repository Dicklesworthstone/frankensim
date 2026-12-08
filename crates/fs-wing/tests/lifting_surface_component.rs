//! Conformance, exact `PortTangent`, zero-allocation `propose`, elliptic-wing
//! span-efficiency self-convergence oracle, biplane interference, pitch-damping
//! sign, shadow-pose fidelity, and refusal tests for
//! `fs_wing::component::LiftingSurfaceComponent` (`3gc12.11.20.3`).

#![cfg(feature = "component")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::PI;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_zero_alloc_propose,
};
use fs_ports::component::{Component, PortTangent, Proposal};
use fs_wing::component::{
    ControlSurfaceMap, GroundFrame, LOAD_ALPHA_RAD, LOAD_BETA_RAD, LOAD_DRAG_N, LOAD_LIFT_N,
    LiftingSurfaceComponent, LiftingSurfaceConfig, LiftingSurfaceError, LiftingSurfaceState,
    SectionModel, SectionSample, ThinAirfoilSection, WorldGroundPlane,
    quat_right_cayley_canonical, quat_right_exp,
};
use fs_wing::images::GroundPlane;
use fs_wing::nonlinear::StripSpec;
use fs_wing::prepared::{GenericPanel, GenericSurface};

// ---------------------------------------------------------------------------
// Thread-local allocation counter (isolates measured thread from libtest)
// ---------------------------------------------------------------------------

struct CountingAllocator;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
// SAFETY: Thin delegation to `std::alloc::System` with thread-local `const` TLS counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.with(Cell::get) {
            ALLOCS.with(|c| c.set(c.get() + 1));
        }
        // SAFETY: forwarded unchanged to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged to System.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK.with(Cell::get) {
            ALLOCS.with(|c| c.set(c.get() + 1));
        }
        // SAFETY: forwarded unchanged to System.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn measure_allocs(f: &mut dyn FnMut()) -> usize {
    ALLOCS.with(|c| c.set(0));
    TRACK.with(|t| t.set(true));
    f();
    TRACK.with(|t| t.set(false));
    ALLOCS.with(Cell::get)
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2026,
                kernel_id: 2030,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn build_rectangular_surface(
    surface_index: usize,
    x_qc: f64,
    z_m: f64,
    span_m: f64,
    chord_m: f64,
    n_span: usize,
    chord_rows: usize,
    twist_rad: f64,
    panels: &mut Vec<GenericPanel>,
    strips: &mut Vec<StripSpec>,
) {
    let dy = span_m / (n_span as f64);
    let row_chord = chord_m / (chord_rows as f64);
    for k in 0..n_span {
        let y0 = -0.5 * span_m + (k as f64) * dy;
        let y1 = y0 + dy;
        let ym = 0.5 * (y0 + y1);
        let mut indices = Vec::with_capacity(chord_rows);
        for r in 0..chord_rows {
            let x_le_row = (x_qc + 0.25 * chord_m) - (r as f64) * row_chord;
            let x_bound = x_le_row - 0.25 * row_chord;
            let x_ctrl = x_le_row - 0.75 * row_chord;
            let idx = panels.len();
            panels.push(GenericPanel {
                surface_index,
                a: [x_bound, y0, z_m],
                b: [x_bound, y1, z_m],
                ctrl: [x_ctrl, ym, z_m],
                normal: [0.0, 0.0, -1.0],
                width_m: dy,
            });
            indices.push(idx);
        }
        strips.push(StripSpec {
            panel_indices: indices,
            chord_m,
            twist_rad,
        });
    }
}

fn build_elliptic_wing(
    span_m: f64,
    aspect_ratio: f64,
    n_span: usize,
) -> (Vec<GenericSurface>, Vec<GenericPanel>, Vec<StripSpec>, f64) {
    let area_m2 = span_m * span_m / aspect_ratio;
    let c_root = 4.0 * span_m / (PI * aspect_ratio);
    let surfaces = vec![GenericSurface::new(0, "elliptic_wing")];
    let mut panels = Vec::with_capacity(n_span);
    let mut strips = Vec::with_capacity(n_span);
    for k in 0..n_span {
        let th0 = PI * (k as f64) / (n_span as f64);
        let th1 = PI * ((k + 1) as f64) / (n_span as f64);
        let y0 = -0.5 * span_m * th0.cos();
        let y1 = -0.5 * span_m * th1.cos();
        let ym = 0.5 * (y0 + y1);
        let dy = y1 - y0;
        let eta = (2.0 * ym) / span_m;
        let chord = c_root * (1.0 - eta * eta).max(1.0e-8).sqrt();
        panels.push(GenericPanel {
            surface_index: 0,
            a: [0.0, y0, 0.0],
            b: [0.0, y1, 0.0],
            ctrl: [-0.5 * chord, ym, 0.0],
            normal: [0.0, 0.0, -1.0],
            width_m: dy,
        });
        strips.push(StripSpec {
            panel_indices: vec![k],
            chord_m: chord,
            twist_rad: 0.0,
        });
    }
    (surfaces, panels, strips, area_m2)
}

/// Custom smooth Reynolds-dependent section to prove exact `dcl/dRe`, `dcd/dRe`, `dcm/dRe`
/// tangents in `PortTangent`.
#[derive(Clone, Copy, Debug)]
struct ReDependentSection;

impl SectionModel for ReDependentSection {
    fn eval(
        &self,
        _strip: usize,
        alpha_rad: f64,
        reynolds: f64,
    ) -> Result<SectionSample, fs_wing::Refusal> {
        let re_ref = 1.0e6_f64;
        let ratio = reynolds / re_ref;
        let slope = 2.0 * PI * (1.0 + 0.02 * ratio.ln());
        let dslope_dre = 2.0 * PI * 0.02 / reynolds;
        let cl = slope * (alpha_rad + 0.03);
        let cd = 0.012 + 0.004 / ratio.sqrt() + 0.25 * alpha_rad * alpha_rad;
        let dcd_dre = -0.002 / (ratio * ratio.sqrt() * re_ref);
        let cm = -0.05 * (1.0 + 0.01 * ratio.ln()) - 0.04 * alpha_rad;
        let dcm_dre = -0.0005 / reynolds;
        Ok(SectionSample {
            cl,
            cd,
            cm,
            dcl_dalpha: slope,
            dcl_dre: dslope_dre * (alpha_rad + 0.03),
            dcd_dalpha: 0.5 * alpha_rad,
            dcd_dre,
            dcm_dalpha: -0.04,
            dcm_dre,
        })
    }

    fn append_identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x5245_4445_5053_4543);
    }
}

#[test]
fn static_assert_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LiftingSurfaceComponent<ThinAirfoilSection>>();
    assert_send_sync::<LiftingSurfaceComponent<ReDependentSection>>();
    assert_send_sync::<LiftingSurfaceState>();
}

#[test]
fn conformance_port_tangent_and_zero_alloc_propose() {
    // 2-row wing + 1-row aft horizontal tail with elevator control + optional incident wash port
    // and smooth Reynolds-dependent cambered section polar (plus stall-blended ThinAirfoilSection).
    let surfaces = vec![
        GenericSurface::new(0, "main_wing"),
        GenericSurface::new(1, "tail"),
    ];
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    build_rectangular_surface(0, 0.2, 0.0, 6.0, 0.8, 6, 2, 0.02, &mut panels, &mut strips);
    let tail_start = strips.len();
    build_rectangular_surface(
        1,
        -3.5,
        -0.2,
        2.2,
        0.45,
        4,
        1,
        -0.01,
        &mut panels,
        &mut strips,
    );
    let n_strips = strips.len();

    let mut cfg = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    cfg.cg_m = [0.05, 0.0, 0.02];
    cfg.controls = vec![ControlSurfaceMap {
        name: "elevator".into(),
        strip_gains: (tail_start..n_strips).map(|s| (s, 0.85)).collect(),
    }];
    cfg.enable_incident_port = true;

    let comp = LiftingSurfaceComponent::new(
        surfaces.clone(),
        panels.clone(),
        &strips,
        ReDependentSection,
        cfg,
    )
    .expect("construct ReDependent LiftingSurfaceComponent");

    // Non-trivial tilted initial attitude, nonzero wind, nonzero angular rate, elevator & wash.
    let q0 = [0.98, 0.07, -0.14, 0.11];
    let state = comp.initial_state([10.0, -2.0, -50.0], q0, None).unwrap();
    let stale = comp
        .initial_state(
            [99.0, 88.0, 77.0],
            [1.0, 0.0, 0.0, 0.0],
            Some(vec![1.5; n_strips]),
        )
        .unwrap();

    let mut inputs = vec![
        -24.0, -1.2, -1.8, // body_force: -v_mid_world
        -0.08, -0.12, 0.05, // body_torque: -omega_mid_body
        2.5, -0.7, 0.4,    // wind: +v_wind_world
        288.15, // heat: T_amb [K]
        -0.04,  // control[0]: elevator [rad]
    ];
    for s in 0..n_strips {
        inputs.push(0.3 * ((s as f64) * 0.2).sin());
        inputs.push(-0.15);
        inputs.push(0.25 * ((s as f64) * 0.3).cos());
    }

    let case = Case {
        state: &state,
        stale: &stale,
        dt_s: 0.02,
        inputs: &inputs,
    };

    with_cx(|cx| {
        check_component(&comp, &case, cx).expect("check_component passed");
        check_port_tangent(&comp, &case, 1.0e-5, 1.0e-7, cx).expect("check_port_tangent passed");
        check_zero_alloc_propose(&comp, &case, 3, 20, measure_allocs, cx)
            .expect("check_zero_alloc_propose passed");

        // Tight direct adjoint dot-product identity <J u, v> == <u, J^T v>.
        let u: Vec<f64> = (0..inputs.len())
            .map(|i| ((i as f64) * 0.73 + 0.1).sin())
            .collect();
        let v: Vec<f64> = (0..14).map(|i| ((i as f64) * 1.17 - 0.3).cos()).collect();
        let mut ju = vec![0.0_f64; 14];
        let mut jtv = vec![0.0_f64; inputs.len()];
        comp.jvp(&state, 0.02, &inputs, &u, &mut ju, cx).unwrap();
        comp.vjp(&state, 0.02, &inputs, &v, &mut jtv, cx).unwrap();
        let lhs: f64 = ju.iter().zip(&v).map(|(a, b)| a * b).sum();
        let rhs: f64 = u.iter().zip(&jtv).map(|(a, b)| a * b).sum();
        let rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            rel < 1.0e-13,
            "adjoint identity mismatch: {lhs} vs {rhs} (rel={rel:e})"
        );
    });

    // Also verify smooth C^2 stall-blended ThinAirfoilSection right inside the stall window!
    let stalled_section = ThinAirfoilSection {
        camber_ratio: 0.03,
        cd0: 0.014,
        cd_alpha2: 0.35,
        alpha_cd_min_rad: 0.0,
        include_cm: true,
        stall_window_rad: Some((0.20, 0.42)),
        max_abs_alpha_rad: 1.4,
        re_domain: (1.0e4, 1.0e8),
    };
    stalled_section.validate().unwrap();
    let comp_stall = LiftingSurfaceComponent::new(
        surfaces,
        panels,
        &strips,
        stalled_section,
        LiftingSurfaceConfig::new(1.225, 1.789e-5),
    )
    .unwrap();
    let s0 = comp_stall
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let s_stale = comp_stall
        .initial_state([1.0; 3], [1.0, 0.0, 0.0, 0.0], Some(vec![-2.0; n_strips]))
        .unwrap();
    let alpha_stall = 0.29_f64;
    let speed = 18.0_f64;
    let stall_inputs = [
        -speed * alpha_stall.cos(),
        0.0,
        -speed * alpha_stall.sin(),
        0.0,
        -0.05,
        0.0,
        0.0,
        0.0,
        0.0,
        290.0,
    ];
    let stall_case = Case {
        state: &s0,
        stale: &s_stale,
        dt_s: 0.01,
        inputs: &stall_inputs,
    };
    with_cx(|cx| {
        check_component(&comp_stall, &stall_case, cx).expect("stall check_component");
        check_port_tangent(&comp_stall, &stall_case, 1.0e-5, 1.0e-7, cx)
            .expect("stall check_port_tangent");
        check_zero_alloc_propose(&comp_stall, &stall_case, 2, 10, measure_allocs, cx)
            .expect("stall zero alloc");
    });
}

#[test]
fn elliptic_wing_ar16_span_efficiency_and_self_convergence_oracle() {
    let span_m = 16.0_f64;
    let ar = 16.0_f64;
    let rho = 1.225_f64;
    let mu = 1.789e-5_f64;
    let v_mag = 20.0_f64;
    let alpha = 0.05_f64;
    let q_dyn = 0.5 * rho * v_mag * v_mag;
    let sec = ThinAirfoilSection::inviscid_symmetric(1.0e3, 1.0e9);

    let mut efficiencies = Vec::new();
    let mut cdi_vals = Vec::new();
    for &n_span in &[16_usize, 32, 64] {
        let (surfaces, panels, strips, area_m2) = build_elliptic_wing(span_m, ar, n_span);
        let mut cfg = LiftingSurfaceConfig::new(rho, mu);
        // Align body-frame straight wake with stream for clean Trefftz-plane elliptic oracle.
        cfg.wake_dir_body = [alpha.cos(), 0.0, alpha.sin()];
        let comp = LiftingSurfaceComponent::new(surfaces, panels, &strips, sec, cfg).unwrap();
        let old = comp
            .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
            .unwrap();
        let mut new = old.clone();
        let inputs = [
            -v_mag * alpha.cos(),
            0.0,
            -v_mag * alpha.sin(),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            288.15,
        ];
        let mut out = [0.0_f64; 14];
        let prop = with_cx(|cx| comp.propose(&old, 0.01, &inputs, &mut new, &mut out, cx)).unwrap();
        let Proposal::Step(rec) = prop else {
            panic!("expected Proposal::Step");
        };
        let lift = out[10 + LOAD_LIFT_N];
        let drag = out[10 + LOAD_DRAG_N];
        assert!((out[10 + LOAD_ALPHA_RAD] - alpha).abs() < 1.0e-14);
        assert!(out[10 + LOAD_BETA_RAD].abs() < 1.0e-14);
        assert!(lift > 0.0 && drag > 0.0);
        let cl = lift / (q_dyn * area_m2);
        let cdi = drag / (q_dyn * area_m2);
        let span_eff = (cl * cl) / (PI * ar * cdi);
        assert_eq!(rec.stored_change_j, 0.0);
        assert!((rec.dissipated_j - drag * v_mag * 0.01).abs() < 1.0e-11);
        assert_eq!(rec.numerical_loss_j, 0.0);
        efficiencies.push(span_eff);
        cdi_vals.push(cdi);
    }

    let order_cdi = ((cdi_vals[0] - cdi_vals[1]).abs() / (cdi_vals[1] - cdi_vals[2]).abs()).log2();
    let order_e = ((efficiencies[0] - efficiencies[1]).abs()
        / (efficiencies[1] - efficiencies[2]).abs())
    .log2();
    eprintln!(
        "[3gc12.11.20.3-oracle] AR={ar} e(16,32,64)={efficiencies:?} cdi={cdi_vals:?} order_e={order_e:.6} order_cdi={order_cdi:.6}"
    );
    assert!(
        (efficiencies[2] - 1.0).abs() < 0.03,
        "span efficiency at N=64 must be within 3% of 1.0, got {}",
        efficiencies[2]
    );
    assert!(
        order_cdi > 0.8 && order_e > 0.8,
        "expected monotone spanwise self-convergence order > 0.8, got order_cdi={order_cdi:.4}, order_e={order_e:.4}"
    );
}

#[test]
fn biplane_interference_and_pitch_damping_sign_and_control_authority() {
    let rho = 1.225_f64;
    let mu = 1.789e-5_f64;
    let sec = ThinAirfoilSection {
        camber_ratio: 0.0,
        cd0: 0.010,
        cd_alpha2: 0.2,
        alpha_cd_min_rad: 0.0,
        include_cm: false,
        stall_window_rad: None,
        max_abs_alpha_rad: 1.2,
        re_domain: (1.0e3, 1.0e9),
    };

    // 1. Isolated monoplane vs stacked biplane sharing one influence matrix.
    let mut mp = Vec::new();
    let mut ms = Vec::new();
    build_rectangular_surface(0, 0.0, 0.0, 8.0, 1.0, 10, 1, 0.0, &mut mp, &mut ms);
    let mono = LiftingSurfaceComponent::new(
        vec![GenericSurface::new(0, "lower")],
        mp.clone(),
        &ms,
        sec,
        LiftingSurfaceConfig::new(rho, mu),
    )
    .unwrap();
    let mut bp = mp;
    let mut bs = ms;
    build_rectangular_surface(1, 0.0, -1.2, 8.0, 1.0, 10, 1, 0.0, &mut bp, &mut bs);
    let biplane = LiftingSurfaceComponent::new(
        vec![
            GenericSurface::new(0, "lower"),
            GenericSurface::new(1, "upper"),
        ],
        bp,
        &bs,
        sec,
        LiftingSurfaceConfig::new(rho, mu),
    )
    .unwrap();

    let v = 18.0_f64;
    let alpha = 0.06_f64;
    let inputs = [
        -v * alpha.cos(),
        0.0,
        -v * alpha.sin(),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        288.15,
    ];
    let mut out_m = [0.0_f64; 14];
    let mut out_b = [0.0_f64; 14];
    let sm = mono
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let sb = biplane
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    with_cx(|cx| {
        mono.propose(&sm, 0.01, &inputs, &mut sm.clone(), &mut out_m, cx)
            .unwrap();
        biplane
            .propose(&sb, 0.01, &inputs, &mut sb.clone(), &mut out_b, cx)
            .unwrap();
    });
    let gap_factor = out_b[10 + LOAD_LIFT_N] / (2.0 * out_m[10 + LOAD_LIFT_N]);
    assert!(
        gap_factor > 0.65 && gap_factor < 0.96,
        "emergent biplane gap factor out of physical Munk band: {gap_factor:.4}"
    );

    // 2. Wing + aft tail pitch damping sign (d(tau_y)/d(q) < 0) & elevator sign.
    let mut wp = Vec::new();
    let mut ws = Vec::new();
    build_rectangular_surface(0, 0.0, 0.0, 8.0, 1.0, 8, 1, 0.0, &mut wp, &mut ws);
    let tail0 = ws.len();
    build_rectangular_surface(1, -4.0, 0.0, 2.5, 0.5, 4, 1, 0.0, &mut wp, &mut ws);
    let mut cfg = LiftingSurfaceConfig::new(rho, mu);
    cfg.controls = vec![ControlSurfaceMap {
        name: "elevator".into(),
        strip_gains: (tail0..ws.len()).map(|s| (s, 1.0)).collect(),
    }];
    let glider = LiftingSurfaceComponent::new(
        vec![
            GenericSurface::new(0, "wing"),
            GenericSurface::new(1, "tail"),
        ],
        wp,
        &ws,
        sec,
        cfg,
    )
    .unwrap();
    let sg = glider
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let base_in = [-v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15, 0.0];
    let q_in = [-v, 0.0, 0.0, 0.0, -0.15, 0.0, 0.0, 0.0, 0.0, 288.15, 0.0]; // omega_y = +0.15 rad/s (nose up)
    let elev_in = [-v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15, 0.05]; // +elevator (more tail lift -> nose down)
    let (mut o0, mut oq, mut oe) = ([0.0; 14], [0.0; 14], [0.0; 14]);
    let mut dq_out = [0.0; 14];
    // d(omega_y) = +1 corresponds to d(inputs[4]) = -1 because body_torque receives -omega_mid.
    let d_in_q = [0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    with_cx(|cx| {
        glider
            .propose(&sg, 0.01, &base_in, &mut sg.clone(), &mut o0, cx)
            .unwrap();
        glider
            .propose(&sg, 0.01, &q_in, &mut sg.clone(), &mut oq, cx)
            .unwrap();
        glider
            .propose(&sg, 0.01, &elev_in, &mut sg.clone(), &mut oe, cx)
            .unwrap();
        glider
            .jvp(&sg, 0.01, &base_in, &d_in_q, &mut dq_out, cx)
            .unwrap();
    });
    assert!(
        oq[4] - o0[4] < -10.0,
        "nose-up pitch rate must generate stabilizing nose-down tau_y < 0, got {}",
        oq[4] - o0[4]
    );
    assert!(
        dq_out[4] < -50.0,
        "exact jvp d(tau_y)/dq must be strictly negative, got {}",
        dq_out[4]
    );
    assert!(
        oe[4] - o0[4] < -10.0,
        "positive aft-tail incidence must yield nose-down torque, got {}",
        oe[4] - o0[4]
    );
}

#[test]
fn shadow_pose_matches_exact_exp_and_cayley_and_refusals() {
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    build_rectangular_surface(0, 0.0, 0.0, 4.0, 0.5, 4, 1, 0.0, &mut panels, &mut strips);
    let sec = ThinAirfoilSection::inviscid_symmetric(1.0e3, 1.0e9);

    // Constructor refusals for missing/invalid fluid properties.
    assert!(matches!(
        LiftingSurfaceComponent::new(
            vec![GenericSurface::new(0, "w")],
            panels.clone(),
            &strips,
            sec,
            LiftingSurfaceConfig::new(0.0, 1.8e-5),
        ),
        Err(LiftingSurfaceError::Invalid(_))
    ));
    assert!(matches!(
        LiftingSurfaceComponent::new(
            vec![GenericSurface::new(0, "w")],
            panels.clone(),
            &strips,
            sec,
            LiftingSurfaceConfig::new(1.225, -1.0e-5),
        ),
        Err(LiftingSurfaceError::Invalid(_))
    ));

    let comp = LiftingSurfaceComponent::new(
        vec![GenericSurface::new(0, "w")],
        panels,
        &strips,
        sec,
        LiftingSurfaceConfig::new(1.225, 1.8e-5),
    )
    .unwrap();
    let q0 = [0.96, 0.0, 0.28, 0.0];
    let old = comp.initial_state([1.0, 2.0, 3.0], q0, None).unwrap();
    let mut next = old.clone();
    let mut out = [0.0; 14];
    let dt = 0.05_f64;

    // 1. Symmetric wing at zero alpha, zero omega -> tau_body == 0 -> exact right_exp path.
    let v_b = [15.0, 0.0, 0.0];
    let v_w = fs_wing::component::quat_rotate_b2w(old.orientation, v_b);
    let in_zero_tau = [
        -v_w[0], -v_w[1], -v_w[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15,
    ];
    with_cx(|cx| comp.propose(&old, dt, &in_zero_tau, &mut next, &mut out, cx)).unwrap();
    assert_eq!(out[3..6], [0.0, 0.0, 0.0]);
    assert_eq!(
        next.orientation,
        quat_right_exp(old.orientation, [0.0, 0.0, 0.0]).unwrap()
    );

    // 2. Nonzero roll rate -> nonzero roll-damping torque -> exact right_cayley path (bitwise).
    let omega = [0.4, 0.0, 0.0];
    let in_roll = [
        -v_w[0], -v_w[1], -v_w[2], -omega[0], -omega[1], -omega[2], 0.0, 0.0, 0.0, 288.15,
    ];
    with_cx(|cx| comp.propose(&old, dt, &in_roll, &mut next, &mut out, cx)).unwrap();
    assert!(out[3] < 0.0, "roll damping tau_x must oppose +p");
    let expected_cayley =
        quat_right_cayley_canonical(old.orientation, [omega[0] * dt, 0.0, 0.0]).unwrap();
    assert_eq!(
        next.orientation.map(f64::to_bits),
        expected_cayley.map(f64::to_bits)
    );

    // 3. Reversed chordwise flow and non-positive heat temperature refuse cleanly.
    let in_rev = [v_w[0], v_w[1], v_w[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
    let err_rev = with_cx(|cx| comp.propose(&old, dt, &in_rev, &mut next, &mut out, cx))
        .expect_err("reversed flow refuses");
    assert!(matches!(
        err_rev,
        LiftingSurfaceError::ReversedChordwiseFlow { .. }
    ));

    let in_cold = [-v_w[0], -v_w[1], -v_w[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let err_t = with_cx(|cx| comp.propose(&old, dt, &in_cold, &mut next, &mut out, cx))
        .expect_err("T_amb=0 refuses");
    assert!(matches!(
        err_t,
        LiftingSurfaceError::TemperatureOutOfDomain(_)
    ));

    // 4. Negative remainder within tolerance goes to numerical_loss_j (never clamped to 0),
    //    and exceeding tolerance refuses as NegativeDissipation.
    let mut cfg_inc = LiftingSurfaceConfig::new(1.225, 1.8e-5);
    cfg_inc.enable_incident_port = true;
    cfg_inc.negative_power_tolerance_w = 500.0;
    let mut p2 = Vec::new();
    let mut s2 = Vec::new();
    build_rectangular_surface(0, 0.0, 0.0, 4.0, 0.5, 4, 1, 0.0, &mut p2, &mut s2);
    let comp_inc = LiftingSurfaceComponent::new(
        vec![GenericSurface::new(0, "w")],
        p2.clone(),
        &s2,
        sec,
        cfg_inc,
    )
    .unwrap();
    let s0_inc = comp_inc
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    // Strong upward incident gust (+z in FRD) creates forward thrust along +x (negative P_mech_in).
    let mut gust_in = vec![-15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
    for _ in 0..4 {
        gust_in.extend_from_slice(&[0.0, 0.0, 1.2]);
    }
    let prop_gust =
        with_cx(|cx| comp_inc.propose(&s0_inc, 0.01, &gust_in, &mut s0_inc.clone(), &mut out, cx))
            .unwrap();
    let Proposal::Step(rec_g) = prop_gust else {
        panic!("expected Step");
    };
    assert_eq!(out[9], 0.0);
    assert_eq!(rec_g.dissipated_j, 0.0);
    assert!(
        rec_g.numerical_loss_j < 0.0,
        "negative remainder must be recorded in numerical_loss_j, not clamped: {}",
        rec_g.numerical_loss_j
    );

    // Same gust with tight tolerance must refuse!
    let mut cfg_strict = LiftingSurfaceConfig::new(1.225, 1.8e-5);
    cfg_strict.enable_incident_port = true;
    cfg_strict.negative_power_tolerance_w = 1.0e-9;
    let comp_strict =
        LiftingSurfaceComponent::new(vec![GenericSurface::new(0, "w")], p2, &s2, sec, cfg_strict)
            .unwrap();
    let err_neg = with_cx(|cx| {
        comp_strict.propose(&s0_inc, 0.01, &gust_in, &mut s0_inc.clone(), &mut out, cx)
    })
    .expect_err("large negative dissipation must refuse");
    assert!(matches!(
        err_neg,
        LiftingSurfaceError::NegativeDissipation { .. }
    ));
}

fn ground_wing(
    frame: GroundFrame,
    ground: GroundPlane,
    cg_m: [f64; 3],
) -> LiftingSurfaceComponent<ThinAirfoilSection> {
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    // Two chordwise rows expose stale circulation ratios as well as stale downwash.
    build_rectangular_surface(0, 0.0, 0.0, 4.0, 0.7, 6, 2, 0.03, &mut panels, &mut strips);
    let mut config = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    config.ground = Some(ground);
    config.ground_frame = frame;
    config.cg_m = cg_m;
    let section = ThinAirfoilSection {
        cd0: 0.03,
        ..ThinAirfoilSection::inviscid_symmetric(1.0e3, 1.0e9)
    };
    LiftingSurfaceComponent::new(
        vec![GenericSurface::new(0, "ground_wing")],
        panels,
        &strips,
        section,
        config,
    )
    .unwrap()
}

#[test]
fn world_ground_reposes_height_and_rotated_cg_against_body_plane() {
    let world = ground_wing(
        GroundFrame::World,
        GroundPlane::horizontal(0.0, 0.0, 0.0),
        [0.0; 3],
    );
    let inputs = [-16.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
    let mut lift = [0.0; 3];
    with_cx(|cx| {
        for (i, height) in [0.35, 0.8, 4.0].into_iter().enumerate() {
            let body = ground_wing(
                GroundFrame::Body,
                GroundPlane::horizontal(height, 0.0, 0.0),
                [0.0; 3],
            );
            let old = world
                .initial_state([7.0, -3.0, -height], [1.0, 0.0, 0.0, 0.0], None)
                .unwrap();
            let mut world_out = [0.0; 14];
            let mut body_out = [0.0; 14];
            world
                .propose(&old, 0.025, &inputs, &mut old.clone(), &mut world_out, cx)
                .unwrap();
            body.propose(&old, 0.025, &inputs, &mut old.clone(), &mut body_out, cx)
                .unwrap();
            for (actual, expected) in world_out.iter().zip(body_out) {
                assert!((actual - expected).abs() <= 5.0e-11 * (1.0 + expected.abs()));
            }
            lift[i] = world_out[10 + LOAD_LIFT_N];
        }
    });
    assert!(
        lift[0] > lift[1] && lift[1] > lift[2],
        "ground lift must relax with altitude: {lift:?}"
    );

    // Independent analytic roll transform: R_x(phi)^T e_z = [0, sin(phi), cos(phi)].
    // The nonzero CG is essential: the shadow position locates the CG, not the panel origin.
    let phi = 0.12_f64;
    let cg = [0.25, -0.15, 0.20];
    let position = [3.0, -2.0, -1.3];
    let normal_body = [0.0, phi.sin(), phi.cos()];
    let world_plane = GroundPlane::horizontal(0.2, 0.001, 0.02);
    let body_plane = GroundPlane {
        normal: normal_body,
        offset_m: 0.2 - position[2] + normal_body[1] * cg[1] + normal_body[2] * cg[2],
        ..world_plane
    };
    let world = ground_wing(GroundFrame::World, world_plane, cg);
    let body = ground_wing(GroundFrame::Body, body_plane, cg);
    let orientation = [(0.5 * phi).cos(), (0.5 * phi).sin(), 0.0, 0.0];
    let old = world.initial_state(position, orientation, None).unwrap();
    let velocity = fs_wing::component::quat_rotate_b2w(old.orientation, [16.0, 0.2, 1.0]);
    let inputs = [
        -velocity[0],
        -velocity[1],
        -velocity[2],
        -0.04,
        0.03,
        -0.02,
        0.0,
        0.0,
        0.0,
        288.15,
    ];
    let mut world_out = [0.0; 14];
    let mut body_out = [0.0; 14];
    with_cx(|cx| {
        world
            .propose(&old, 0.02, &inputs, &mut old.clone(), &mut world_out, cx)
            .unwrap();
        body.propose(&old, 0.02, &inputs, &mut old.clone(), &mut body_out, cx)
            .unwrap();
    });
    for (actual, expected) in world_out.iter().zip(body_out) {
        assert!(
            (actual - expected).abs() <= 5.0e-10 * (1.0 + expected.abs()),
            "rotated CG plane: {actual} != {expected}"
        );
    }
}

#[test]
fn world_ground_keeps_exact_input_tangents_and_component_conformance() {
    let component = ground_wing(
        GroundFrame::World,
        GroundPlane::horizontal(0.0, 0.0, 0.0),
        [0.1, 0.0, 0.05],
    );
    let old = component
        .initial_state([0.0, 0.0, -1.5], [0.998, 0.03, 0.05, 0.0], None)
        .unwrap();
    let stale = component
        .initial_state([1.0, 2.0, -0.8], [1.0, 0.0, 0.0, 0.0], Some(vec![2.0; 6]))
        .unwrap();
    let inputs = [-18.0, -0.3, -1.0, -0.03, 0.02, -0.01, 0.5, 0.1, 0.0, 288.15];
    let case = Case {
        state: &old,
        stale: &stale,
        dt_s: 0.02,
        inputs: &inputs,
    };
    with_cx(|cx| {
        // Includes stale-candidate independence, cancellation and the energy/entropy audit.
        check_component(&component, &case, cx).unwrap();
        check_port_tangent(&component, &case, 1.0e-5, 1.0e-7, cx).unwrap();
        let direction: Vec<f64> = (0..inputs.len())
            .map(|i| (0.73 * i as f64 + 0.1).sin())
            .collect();
        let cotangent: Vec<f64> = (0..14).map(|i| (1.17 * i as f64 - 0.3).cos()).collect();
        let mut jvp = [0.0; 14];
        let mut vjp = [0.0; 10];
        component
            .jvp(&old, 0.02, &inputs, &direction, &mut jvp, cx)
            .unwrap();
        component
            .vjp(&old, 0.02, &inputs, &cotangent, &mut vjp, cx)
            .unwrap();
        let lhs: f64 = jvp.iter().zip(&cotangent).map(|(a, b)| a * b).sum();
        let rhs: f64 = direction.iter().zip(vjp).map(|(a, b)| a * b).sum();
        assert!(
            (lhs - rhs).abs() <= 1.0e-13 * lhs.abs().max(rhs.abs()).max(1.0),
            "world-ground transpose: {lhs} != {rhs}"
        );
    });
}

#[test]
fn world_ground_reuses_moving_workspace_and_replays_after_refusal() {
    let component = ground_wing(
        GroundFrame::World,
        GroundPlane::horizontal(0.0, 0.0, 0.0),
        [0.0; 3],
    );
    let mut old = component
        .initial_state([0.0, 0.0, -0.6], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let mut candidate = old.clone();
    // The aircraft climbs at 1 m/s through an upward 2 m/s wind: incidence stays positive.
    let inputs = [-16.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 288.15];
    let mut outputs = [0.0; 14];
    with_cx(|cx| {
        // First step writes into `old.clone()`'s workspace and second into `initial_state`'s:
        // neither cold path may allocate on its first `propose`.
        let allocations = measure_allocs(&mut || {
            for _ in 0..14 {
                component
                    .propose(&old, 0.02, &inputs, &mut candidate, &mut outputs, cx)
                    .unwrap();
                std::mem::swap(&mut old, &mut candidate);
            }
        });
        assert_eq!(
            allocations, 0,
            "moving ground must pre-size and reuse its matrices and row-ratio buffers from step 1"
        );
        assert!(old.position_world[2] < -0.85);

        let mut encoded = Vec::new();
        assert!(component.encode_state(&old, &mut encoded));
        let mut decoded = component.decode_state(&encoded).unwrap();
        assert_eq!(old, decoded);
        let mut replay_candidate = decoded.clone();
        let mut replay_outputs = [0.0; 14];
        component
            .propose(&old, 0.02, &inputs, &mut candidate, &mut outputs, cx)
            .unwrap();
        let replay_allocs_cloned = measure_allocs(&mut || {
            component
                .propose(
                    &decoded,
                    0.02,
                    &inputs,
                    &mut replay_candidate,
                    &mut replay_outputs,
                    cx,
                )
                .unwrap();
        });
        assert_eq!(
            replay_allocs_cloned, 0,
            "first propose after decode_state().clone() must not allocate"
        );
        assert_eq!(outputs.map(f64::to_bits), replay_outputs.map(f64::to_bits));
        assert_eq!(candidate, replay_candidate);
        let mut replay_outputs_step2 = [0.0; 14];
        let replay_allocs_decoded = measure_allocs(&mut || {
            component
                .propose(
                    &replay_candidate,
                    0.02,
                    &inputs,
                    &mut decoded,
                    &mut replay_outputs_step2,
                    cx,
                )
                .unwrap();
        });
        assert_eq!(
            replay_allocs_decoded, 0,
            "first propose into decoded state's workspace must not allocate"
        );

        let mut below = old.clone();
        below.position_world[2] = 0.1;
        let below_before = below.clone();
        let candidate_before = candidate.clone();
        let mut refused_outputs = [12345.0; 14];
        let refusal = component
            .propose(
                &below,
                0.02,
                &inputs,
                &mut candidate,
                &mut refused_outputs,
                cx,
            )
            .unwrap_err();
        assert!(
            matches!(refusal, LiftingSurfaceError::Wing(ref error) if error.code == "aircraft-below-ground")
        );
        assert_eq!(below, below_before);
        assert_eq!(candidate, candidate_before);
        assert_eq!(refused_outputs, [12345.0; 14]);
        component
            .propose(
                &old,
                0.02,
                &inputs,
                &mut candidate,
                &mut refused_outputs,
                cx,
            )
            .unwrap();
        assert_eq!(
            refused_outputs.map(f64::to_bits),
            replay_outputs.map(f64::to_bits)
        );
        assert_eq!(candidate, replay_candidate);
    });
}

#[test]
fn world_ground_accepts_admitted_quaternion_norm_drift_without_allocating() {
    let component = ground_wing(
        GroundFrame::World,
        GroundPlane::horizontal(0.0, 0.0, 0.0),
        [0.0; 3],
    );
    // 10 deg pitch rotated quaternion scaled so |q|^2 = 1 + 5e-7 (inside verify_state's 1e-6
    // tolerance, whereas unnormalized quat_rotate_w2b would push |n|^2 past GroundPlane's 1e-9).
    let half = 0.087_266_462_599_716_47_f64; // 5 deg
    let unit_q = [half.cos(), 0.0, half.sin(), 0.0];
    let drift_scale = (1.0_f64 + 5.0e-7).sqrt();
    let drifted_q = unit_q.map(|c| c * drift_scale);

    let exact_state = component
        .initial_state([0.0, 0.0, -1.2], unit_q, None)
        .unwrap();
    let mut drifted_state = exact_state.clone();
    drifted_state.orientation = drifted_q;
    let mut encoded = Vec::new();
    assert!(component.encode_state(&drifted_state, &mut encoded));
    let decoded_drifted = component.decode_state(&encoded).unwrap();
    let mut exact_cand = exact_state.clone();
    let mut drifted_cand = decoded_drifted.clone();
    let inputs = [-16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
    let mut exact_out = [0.0; 14];
    let mut drifted_out = [0.0; 14];

    with_cx(|cx| {
        component
            .propose(&exact_state, 0.02, &inputs, &mut exact_cand, &mut exact_out, cx)
            .unwrap();
        let allocs = measure_allocs(&mut || {
            component
                .propose(
                    &decoded_drifted,
                    0.02,
                    &inputs,
                    &mut drifted_cand,
                    &mut drifted_out,
                    cx,
                )
                .unwrap();
        });
        assert_eq!(allocs, 0);
        for (a, b) in exact_out.iter().zip(&drifted_out) {
            let scale = a.abs().max(1.0);
            assert!(
                (a - b).abs() <= 1.0e-5 * scale,
                "drifted quaternion load diverged: exact={a} drifted={b}"
            );
        }
    });
}

#[test]
fn world_ground_start_pose_sampling_has_first_order_impulse_convergence() {
    let total_time = 0.8;
    let initial_height = 0.4;
    let inputs = [-16.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 288.15];
    with_cx(|cx| {
        // Independent fixed-plane solves integrated by composite Simpson quadrature.
        // The prescribed climb has height h(t) = initial_height + t exactly.
        let quadrature_intervals = 64;
        let mut reference_impulse = 0.0;
        for i in 0..=quadrature_intervals {
            let t = total_time * i as f64 / quadrature_intervals as f64;
            let body = ground_wing(
                GroundFrame::Body,
                GroundPlane::horizontal(initial_height + t, 0.0, 0.0),
                [0.0; 3],
            );
            let state = body
                .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
                .unwrap();
            let mut outputs = [0.0; 14];
            body.propose(&state, 0.0, &inputs, &mut state.clone(), &mut outputs, cx)
                .unwrap();
            let weight = if i == 0 || i == quadrature_intervals {
                1.0
            } else if i % 2 == 0 {
                2.0
            } else {
                4.0
            };
            reference_impulse -= weight * outputs[2];
        }
        reference_impulse *= total_time / (3.0 * quadrature_intervals as f64);

        let component = ground_wing(
            GroundFrame::World,
            GroundPlane::horizontal(0.0, 0.0, 0.0),
            [0.0; 3],
        );
        let mut errors = [0.0; 3];
        for (level, steps) in [8, 16, 32].into_iter().enumerate() {
            let dt = total_time / steps as f64;
            let mut old = component
                .initial_state([0.0, 0.0, -initial_height], [1.0, 0.0, 0.0, 0.0], None)
                .unwrap();
            let mut candidate = old.clone();
            let mut impulse = 0.0;
            for _ in 0..steps {
                let mut outputs = [0.0; 14];
                component
                    .propose(&old, dt, &inputs, &mut candidate, &mut outputs, cx)
                    .unwrap();
                impulse -= outputs[2] * dt;
                std::mem::swap(&mut old, &mut candidate);
            }
            assert!((old.position_world[2] + initial_height + total_time).abs() < 1.0e-12);
            errors[level] = (impulse - reference_impulse).abs();
        }
        assert!(
            errors[0] > errors[1] && errors[1] > errors[2],
            "ground impulse must refine: {errors:?}"
        );
        let order = (errors[1] / errors[2]).log2();
        assert!(
            (0.8..1.2).contains(&order),
            "declared first-order moving geometry: order={order}, errors={errors:?}"
        );
    });
}

#[test]
fn world_ground_plane_matches_static_image_tangent_and_zero_alloc() {
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    build_rectangular_surface(0, 0.0, 0.0, 10.0, 1.5, 8, 1, 0.08, &mut panels, &mut strips);
    let sec = ThinAirfoilSection {
        camber_ratio: 0.04,
        cd0: 0.02,
        cd_alpha2: 0.0,
        alpha_cd_min_rad: 0.0,
        include_cm: true,
        stall_window_rad: Some((0.30, 0.45)),
        max_abs_alpha_rad: 1.4,
        re_domain: (1.0e2, 1.0e9),
    };
    let h_m = 2.4;

    let mut cfg_free = LiftingSurfaceConfig::new(1.294, 1.74e-5);
    cfg_free.cg_m = [0.0, 0.0, 0.0];
    let comp_free = LiftingSurfaceComponent::new(
        vec![GenericSurface::new(0, "w")],
        panels.clone(),
        &strips,
        sec,
        cfg_free,
    )
    .unwrap();

    let mut cfg_static = LiftingSurfaceConfig::new(1.294, 1.74e-5);
    cfg_static.ground = Some(GroundPlane::horizontal(h_m, 0.0, 0.0));
    let comp_static = LiftingSurfaceComponent::new(
        vec![GenericSurface::new(0, "w")],
        panels.clone(),
        &strips,
        sec,
        cfg_static,
    )
    .unwrap();

    let mut cfg_world = LiftingSurfaceConfig::new(1.294, 1.74e-5);
    cfg_world.world_ground = Some(WorldGroundPlane {
        normal_world: [0.0, 0.0, 1.0],
        offset_world_m: 0.0,
        certificate_slope: 0.0,
        certificate_rms_m: 0.0,
        clearance_floor_m: 0.60,
        clearance_band_m: 0.20,
    });
    let comp_world = LiftingSurfaceComponent::new(
        vec![GenericSurface::new(0, "w")],
        panels,
        &strips,
        sec,
        cfg_world,
    )
    .unwrap();

    // Level flight at altitude h_m (NED z = -h_m) with zero vertical velocity: world ground matches static ground.
    let s_free = comp_free.initial_state([0.0, 0.0, -h_m], [1.0, 0.0, 0.0, 0.0], None).unwrap();
    let s_stat = comp_static.initial_state([0.0, 0.0, -h_m], [1.0, 0.0, 0.0, 0.0], None).unwrap();
    let s_wrld = comp_world.initial_state([0.0, 0.0, -h_m], [1.0, 0.0, 0.0, 0.0], None).unwrap();
    let inputs_level = [-13.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 277.0];
    let (mut o_free, mut o_stat, mut o_wrld) = ([0.0; 14], [0.0; 14], [0.0; 14]);
    let (mut n_free, mut n_stat, mut n_wrld) = (s_free.clone(), s_stat.clone(), s_wrld.clone());
    with_cx(|cx| {
        comp_free.propose(&s_free, 0.01, &inputs_level, &mut n_free, &mut o_free, cx).unwrap();
        comp_static.propose(&s_stat, 0.01, &inputs_level, &mut n_stat, &mut o_stat, cx).unwrap();
        comp_world.propose(&s_wrld, 0.01, &inputs_level, &mut n_wrld, &mut o_wrld, cx).unwrap();
    });
    for k in 0..14 {
        assert!(
            (o_wrld[k] - o_stat[k]).abs() <= 1.0e-12 * (1.0 + o_stat[k].abs()),
            "slot {k}: world={} vs static={}",
            o_wrld[k],
            o_stat[k]
        );
    }
    // Wieselsberger AR=6.67 at h/b=0.24 predicts ~+4% lift gain from reduced downwash.
    let lift_ratio = o_wrld[10 + LOAD_LIFT_N] / o_free[10 + LOAD_LIFT_N];
    assert!(
        (1.03..=1.06).contains(&lift_ratio),
        "ground effect at h/b=0.24 must increase lift by ~4% (Wieselsberger): ratio={lift_ratio:.5} ground={} free={}",
        o_wrld[10 + LOAD_LIFT_N],
        o_free[10 + LOAD_LIFT_N]
    );

    // Pitched + descending + pitching state: exact PortTangent conformance and 0 warm allocs (propose + jvp).
    let half_th: f64 = 0.04;
    let s_dyn = comp_world
        .initial_state([0.0, 0.0, -2.0], [half_th.cos(), 0.0, half_th.sin(), 0.0], None)
        .unwrap();
    let s_stale = comp_world
        .initial_state([12.0, -3.0, -9.0], [1.0, 0.0, 0.0, 0.0], Some(vec![0.9; strips.len()]))
        .unwrap();
    let inputs_dyn = [-13.0, -0.4, -0.8, -0.1, -0.15, 0.05, -2.0, 0.0, 0.0, 277.0];
    let case = Case {
        state: &s_dyn,
        stale: &s_stale,
        dt_s: 0.02,
        inputs: &inputs_dyn,
    };
    with_cx(|cx| {
        check_component(&comp_world, &case, cx).expect("world ground check_component");
        check_port_tangent(&comp_world, &case, 1.0e-5, 1.0e-6, cx)
            .expect("world ground check_port_tangent");
        check_zero_alloc_propose(&comp_world, &case, 3, 20, measure_allocs, cx)
            .expect("world ground zero-alloc propose");
        let mut d_in = [0.0; 10];
        d_in[2] = 1.0;
        let mut d_out = [0.0; 14];
        comp_world.jvp(&s_dyn, 0.02, &inputs_dyn, &d_in, &mut d_out, cx).unwrap();
        let jvp_allocs = measure_allocs(&mut || {
            comp_world.jvp(&s_dyn, 0.02, &inputs_dyn, &d_in, &mut d_out, cx).unwrap();
        });
        assert_eq!(jvp_allocs, 0, "warm jvp must not heap-allocate");

        // Post-checkpoint restore must pre-size dynamic ground buffers so even the
        // very first propose (no warmup calls) performs zero heap allocations.
        let mut encoded = Vec::new();
        assert!(comp_world.encode_state(&s_dyn, &mut encoded));
        let restored = comp_world.decode_state(&encoded).expect("decode world ground state");
        let mut restored_next = restored.clone();
        let mut restored_out = [0.0; 14];
        let first_restore_allocs = measure_allocs(&mut || {
            comp_world
                .propose(&restored, 0.02, &inputs_dyn, &mut restored_next, &mut restored_out, cx)
                .unwrap();
        });
        assert_eq!(
            first_restore_allocs, 0,
            "first propose after decode_state must not heap-allocate"
        );
    });
}
