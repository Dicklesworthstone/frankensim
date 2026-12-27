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
    ControlSurfaceMap, GroundFrame, InducedAngle, LOAD_ALPHA_RAD, LOAD_BETA_RAD, LOAD_DRAG_N,
    LOAD_LIFT_N, LiftingSurfaceComponent, LiftingSurfaceConfig, LiftingSurfaceError,
    LiftingSurfaceState, LowSpeedClosure, SectionModel, SectionSample, ThinAirfoilSection,
    ThinCamber, WorldGroundPlane, quat_right_cayley_canonical, quat_right_exp, quat_rotate_b2w,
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
        camber: ThinCamber::parabolic(0.03),
        cd0: 0.014,
        cd_alpha2: 0.35,
        alpha_cd_min_rad: 0.0,
        include_cm: true,
        stall_turn_rad: Some(0.20),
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

/// A second wing takes the same share of the lift slope from a biplane as in the lattice of `solve_weissinger_linear`,
/// which has several rows of vortices along the chord and no section rule. Gap one chord, as on the Flyer.
#[test]
fn a_biplane_loses_the_lift_slope_a_fine_lattice_says() {
    let section = ThinAirfoilSection {
        camber: ThinCamber::parabolic(0.0),
        cd0: 0.0,
        cd_alpha2: 0.0,
        alpha_cd_min_rad: 0.0,
        include_cm: false,
        stall_turn_rad: None,
        max_abs_alpha_rad: 1.2,
        re_domain: (1.0e3, 1.0e9),
    };
    let (rho, v, alpha) = (1.225, 18.0_f64, 0.02_f64);
    let flight = [v * alpha.cos(), 0.0, v * alpha.sin()];
    let stack = |planes: usize, along_span: usize, rows: usize| {
        let (mut panels, mut strips) = (Vec::new(), Vec::new());
        for plane in 0..planes {
            build_rectangular_surface(
                plane,
                0.0,
                -(plane as f64),
                6.4,
                1.0,
                along_span,
                rows,
                0.0,
                &mut panels,
                &mut strips,
            );
        }
        (panels, strips)
    };
    let of_component = |planes: usize| {
        let (panels, strips) = stack(planes, 24, 1);
        let wing = LiftingSurfaceComponent::new(
            (0..planes)
                .map(|k| GenericSurface::new(k, format!("plane {k}")))
                .collect(),
            panels,
            &strips,
            section,
            LiftingSurfaceConfig::new(rho, 1.789e-5),
        )
        .unwrap();
        let mut inputs = [0.0; 10];
        inputs[..3].copy_from_slice(&flight.map(|u| -u));
        inputs[9] = 288.15;
        let state = wing
            .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
            .unwrap();
        let mut out = [0.0; 14];
        with_cx(|cx| {
            wing.propose(&state, 0.01, &inputs, &mut state.clone(), &mut out, cx)
                .unwrap()
        });
        out[10 + LOAD_LIFT_N]
    };
    let of_lattice = |planes: usize| {
        let panels: Vec<fs_wing::Panel> = stack(planes, 24, 8)
            .0
            .iter()
            .map(|p| fs_wing::Panel {
                surface: if p.surface_index == 0 {
                    fs_wing::SurfaceId::WingLower
                } else {
                    fs_wing::SurfaceId::WingUpper
                },
                a: p.a,
                b: p.b,
                ctrl: p.ctrl,
                normal: p.normal,
                width_m: p.width_m,
            })
            .collect();
        fs_wing::solve_weissinger_linear(&panels, flight, rho)
            .unwrap()
            .total_lift_n
    };
    let ours = of_component(2) / (2.0 * of_component(1));
    let lattice = of_lattice(2) / (2.0 * of_lattice(1));
    println!(
        "lift slope of a biplane as a share of two single wings: {ours:.4}, fine lattice {lattice:.4}"
    );
    assert!(
        (ours / lattice - 1.0).abs() < 0.04,
        "{ours} against {lattice}"
    );
    assert!(lattice < 0.85, "the second wing matters: {lattice}");
}

#[test]
fn biplane_interference_and_pitch_damping_sign_and_control_authority() {
    let rho = 1.225_f64;
    let mu = 1.789e-5_f64;
    let sec = ThinAirfoilSection {
        camber: ThinCamber::parabolic(0.0),
        cd0: 0.010,
        cd_alpha2: 0.2,
        alpha_cd_min_rad: 0.0,
        include_cm: false,
        stall_turn_rad: None,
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
        camber: ThinCamber::parabolic(0.04),
        cd0: 0.02,
        cd_alpha2: 0.0,
        alpha_cd_min_rad: 0.0,
        include_cm: true,
        stall_turn_rad: Some(0.20),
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

fn assert_jvp_vjp_adjoint_identity<S: SectionModel>(
    comp: &LiftingSurfaceComponent<S>,
    state: &LiftingSurfaceState,
    dt_s: f64,
    inputs: &[f64],
    cx: &Cx<'_>,
) {
    let n_in = inputs.len();
    let n_out: usize = comp.ports().iter().map(|p| p.output_width()).sum();
    let d_in: Vec<f64> = (0..n_in)
        .map(|i| (((i as f64) * 1.732_050_8).sin()) * 0.37 + 0.11)
        .collect();
    let bar_out: Vec<f64> = (0..n_out)
        .map(|i| (((i as f64) * 2.236_068).cos()) * 0.43 - 0.07)
        .collect();
    let mut d_out = vec![0.0; n_out];
    let mut bar_in = vec![0.0; n_in];
    comp.jvp(state, dt_s, inputs, &d_in, &mut d_out, cx)
        .expect("jvp finite");
    comp.vjp(state, dt_s, inputs, &bar_out, &mut bar_in, cx)
        .expect("vjp finite");
    assert!(d_out.iter().all(|v| v.is_finite()), "jvp non-finite: {d_out:?}");
    assert!(bar_in.iter().all(|v| v.is_finite()), "vjp non-finite: {bar_in:?}");
    let lhs: f64 = bar_out.iter().zip(&d_out).map(|(a, b)| a * b).sum();
    let rhs: f64 = bar_in.iter().zip(&d_in).map(|(a, b)| a * b).sum();
    let scale = lhs.abs().max(rhs.abs()).max(1.0);
    assert!(
        (lhs - rhs).abs() <= 1.0e-12 * scale,
        "adjoint identity <y, Jx> == <J^T y, x> failed: lhs={lhs} rhs={rhs} diff={}",
        (lhs - rhs).abs()
    );
}

#[test]
fn low_speed_closure_kitty_hawk_calm_wind_rail_launch_and_slipstream_wash() {
    // Exact calm-wind Dec 17 1903 Kitty Hawk rail-launch state from 3gc12.11.20.10.
    let rho = 1.2942;
    let mu = 1.721e-5;
    let t_amb = 274.3;
    let pitch = -0.013_133_710_002_357_463_f64;
    let half_pitch = 0.5 * pitch;
    let q_rail = [half_pitch.cos(), 0.0, half_pitch.sin(), 0.0];
    let pos_rail = [0.0, 0.0, -2.386];
    let delta_canard = 0.1377;

    let mut panels = Vec::new();
    let mut strips = Vec::new();
    // 6-strip main wing (inboard strips 2, 3 sit in propeller slipstream) + 2-strip canard.
    build_rectangular_surface(0, 0.0, 0.0, 12.29, 1.98, 6, 1, 0.05, &mut panels, &mut strips);
    build_rectangular_surface(1, 3.0, 0.2, 3.66, 0.76, 2, 1, 0.0, &mut panels, &mut strips);
    let surfaces = vec![GenericSurface::new(0, "wing"), GenericSurface::new(1, "canard")];
    let sec = ThinAirfoilSection {
        camber: ThinCamber::parabolic(0.05),
        cd0: 0.02,
        cd_alpha2: 0.15,
        alpha_cd_min_rad: 0.02,
        include_cm: true,
        stall_turn_rad: Some(0.20),
        max_abs_alpha_rad: 1.4,
        re_domain: (100.0, 5.0e7),
    };
    let controls = vec![ControlSurfaceMap {
        name: "canard".to_string(),
        strip_gains: vec![(6, 1.0), (7, 1.0)],
    }];

    // Default LowSpeedClosure::Refuse must preserve strict zero-airspeed refusal.
    let mut cfg_refuse = LiftingSurfaceConfig::new(rho, mu);
    cfg_refuse.controls = controls.clone();
    let comp_refuse = LiftingSurfaceComponent::new(
        surfaces.clone(),
        panels.clone(),
        &strips,
        sec,
        cfg_refuse,
    )
    .unwrap();
    let s_refuse = comp_refuse.initial_state(pos_rail, q_rail, None).unwrap();
    let mut s_refuse_next = s_refuse.clone();
    let mut out_refuse = [0.0; 14];
    let calm_inputs = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, t_amb, delta_canard,
    ];
    with_cx(|cx| {
        let err = comp_refuse
            .propose(
                &s_refuse,
                1.0 / 30.0,
                &calm_inputs,
                &mut s_refuse_next,
                &mut out_refuse,
                cx,
            )
            .unwrap_err();
        assert_eq!(
            err,
            LiftingSurfaceError::Invalid("relative airspeed must be strictly positive")
        );
    });

    // Opt-in SeparatedFlatPlate admits exact zero-airspeed rail launch across all timesteps.
    let mut cfg_sep = LiftingSurfaceConfig::new(rho, mu);
    cfg_sep.controls = controls.clone();
    cfg_sep.low_speed_closure = LowSpeedClosure::SeparatedFlatPlate;
    let comp_sep = LiftingSurfaceComponent::new(
        surfaces.clone(),
        panels.clone(),
        &strips,
        sec,
        cfg_sep,
    )
    .unwrap();
    let s0 = comp_sep.initial_state(pos_rail, q_rail, None).unwrap();
    let s_stale = comp_sep
        .initial_state(pos_rail, q_rail, Some(vec![3.5; strips.len()]))
        .unwrap();
    with_cx(|cx| {
        for dt in [1.0 / 30.0, 1.0 / 60.0, 1.0 / 120.0, 1.0 / 240.0] {
            let mut next = s0.clone();
            let mut out = [99.0; 14];
            let Proposal::Step(receipt) = comp_sep
                .propose(&s_stale, dt, &calm_inputs, &mut next, &mut out, cx)
                .expect("calm-wind rail launch admitted")
            else {
                panic!("expected step proposal");
            };
            assert!(out.iter().all(|&v| v == 0.0), "quiescent outputs must vanish: {out:?}");
            assert_eq!(receipt.dissipated_j, 0.0);
            assert_eq!(receipt.numerical_loss_j, 0.0);
            // Braking-to-rest from non-zero warm-start circulation must reset gamma_anchor to 0.
            assert!(
                next.gamma_anchor.iter().all(|&g| g == 0.0),
                "quiescent step must zero stale gamma_anchor: {:?}",
                next.gamma_anchor
            );
            assert_eq!(next.position_world, pos_rail);
        }

        // Galilean invariance: moving together with wind (v_mid == v_wind != 0) gives zero load
        // and advances shadow position by dt * v_wind.
        let v_wind = [5.0, -2.0, 0.3];
        let galilean_inputs = [
            -v_wind[0], -v_wind[1], -v_wind[2], 0.0, 0.0, 0.0, v_wind[0], v_wind[1], v_wind[2],
            t_amb, delta_canard,
        ];
        let mut next_gal = s0.clone();
        let mut out_gal = [99.0; 14];
        comp_sep
            .propose(&s0, 0.1, &galilean_inputs, &mut next_gal, &mut out_gal, cx)
            .unwrap();
        assert!(out_gal.iter().all(|&v| v == 0.0));
        for k in 0..3 {
            assert!(
                (next_gal.position_world[k] - (pos_rail[k] + 0.1 * v_wind[k])).abs() <= 1.0e-14
            );
        }

        let case = Case {
            state: &s0,
            stale: &s_stale,
            dt_s: 1.0 / 30.0,
            inputs: &calm_inputs,
        };
        check_component(&comp_sep, &case, cx).expect("quiescent check_component");
        check_zero_alloc_propose(&comp_sep, &case, 2, 10, measure_allocs, cx)
            .expect("quiescent zero-alloc propose");
    });

    // Mixed calm-wind + inboard propeller slipstream wash with reciprocal incident power port:
    // inboard strips 2 & 3 are Lifting (`u_c = 4 m/s`, `Re ~ 6e5`), outboard & canard are Quiescent.
    let mut cfg_wash = LiftingSurfaceConfig::new(rho, mu);
    cfg_wash.controls = controls;
    cfg_wash.enable_incident_power_port = true;
    cfg_wash.low_speed_closure = LowSpeedClosure::SeparatedFlatPlate;
    let comp_wash =
        LiftingSurfaceComponent::new(surfaces, panels, &strips, sec, cfg_wash).unwrap();
    let sw0 = comp_wash.initial_state(pos_rail, q_rail, None).unwrap();
    let sw_stale = comp_wash
        .initial_state(pos_rail, q_rail, Some(vec![2.0; strips.len()]))
        .unwrap();
    let mut wash_inputs = vec![0.0; 10 + 1 + 3 * strips.len()];
    wash_inputs[9] = t_amb;
    wash_inputs[10] = delta_canard;
    for s in [2usize, 3usize] {
        wash_inputs[11 + 3 * s] = 4.0;
    }
    with_cx(|cx| {
        let mut next = sw0.clone();
        let mut out = vec![0.0; 14 + 3 * strips.len()];
        let Proposal::Step(receipt) = comp_wash
            .propose(&sw_stale, 1.0 / 30.0, &wash_inputs, &mut next, &mut out, cx)
            .expect("mixed calm-wind slipstream admitted")
        else {
            panic!("expected step proposal");
        };
        assert!(out[10 + LOAD_LIFT_N] > 10.0, "prop-washed inboard wing must lift: {}", out[10 + LOAD_LIFT_N]);
        assert!(out[10 + LOAD_DRAG_N] > 0.0, "prop-washed inboard wing must have drag: {}", out[10 + LOAD_DRAG_N]);
        assert_eq!(out[10 + LOAD_ALPHA_RAD], 0.0);
        assert_eq!(out[10 + LOAD_BETA_RAD], 0.0);
        assert!(receipt.dissipated_j > 0.0, "slipstream drag must dissipate positive power");
        assert!(out[9] < 0.0, "heat output must be -P_diss < 0");
        // Unwashed strips stay strictly quiescent (zero circulation and zero incident effort).
        for s in [0usize, 1, 4, 5, 6, 7] {
            assert_eq!(next.gamma_anchor[s], 0.0);
            assert_eq!(&out[14 + 3 * s..14 + 3 * (s + 1)], &[0.0, 0.0, 0.0]);
        }
        // Washed strips have non-zero lifting circulation and positive opposing incident effort.
        for s in [2usize, 3] {
            assert!(next.gamma_anchor[s] < 0.0);
            assert!(out[14 + 3 * s] > 0.0, "incident effort (-F_x) opposes +x wash");
        }
        let case = Case {
            state: &sw0,
            stale: &sw_stale,
            dt_s: 1.0 / 30.0,
            inputs: &wash_inputs,
        };
        check_component(&comp_wash, &case, cx).expect("mixed slipstream check_component");
        check_zero_alloc_propose(&comp_wash, &case, 2, 10, measure_allocs, cx)
            .expect("mixed slipstream zero-alloc propose");
    });
}

#[test]
fn low_speed_closure_analytic_rayleigh_kirchhoff_and_blasius_oracles() {
    let rho = 1.225;
    let mu = 1.789e-5;
    let span = 4.0;
    let chord = 1.2;
    let area = span * chord;
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    build_rectangular_surface(0, 0.0, 0.0, span, chord, 4, 1, 0.0, &mut panels, &mut strips);
    let mut cfg = LiftingSurfaceConfig::new(rho, mu);
    cfg.low_speed_closure = LowSpeedClosure::SeparatedFlatPlate;
    let sec = ThinAirfoilSection::inviscid_symmetric(1.0e4, 1.0e7);
    let comp = LiftingSurfaceComponent::new(
        vec![GenericSurface::new(0, "plate")],
        panels,
        &strips,
        sec,
        cfg,
    )
    .unwrap();
    let state = comp
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();

    const FPP0: f64 = 0.332_057_336_215_196_30;
    with_cx(|cx| {
        // 1. Pure normal flow (alpha = 90 deg, u_c = 0, u_n = +V -> F along -up_dir = -z):
        // Rayleigh-Kirchhoff exact C_N(90 deg) = 2*pi/(4 + pi).
        let v_n = 3.5;
        let in_normal = [0.0, 0.0, -v_n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
        let mut next = state.clone();
        let mut out = [0.0; 14];
        comp.propose(&state, 0.01, &in_normal, &mut next, &mut out, cx)
            .unwrap();
        let cn_90 = (2.0 * PI) / (4.0 + PI);
        let expected_fz = -0.5 * rho * v_n * v_n * area * cn_90;
        assert!(out[0].abs() <= 1.0e-14 && out[1].abs() <= 1.0e-14);
        assert!(
            (out[2] - expected_fz).abs() <= 1.0e-12 * expected_fz.abs(),
            "Rayleigh-Kirchhoff 90 deg drag mismatch: got={} expected={expected_fz}",
            out[2]
        );

        // 2. Pure reversed axial flow (u_c = -V, u_n = 0): exact double-sided Blasius friction.
        let v_rev = 2.0;
        let in_rev = [v_rev, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
        comp.propose(&state, 0.01, &in_rev, &mut next, &mut out, cx)
            .unwrap();
        let re_rev = rho * v_rev * chord / mu;
        let cd_blasius = (8.0 * FPP0) / re_rev.sqrt();
        let expected_fx = 0.5 * rho * v_rev * v_rev * area * cd_blasius; // opposes v_loc = [-v_rev, 0, 0]
        assert!(
            (out[0] - expected_fx).abs() <= 1.0e-12 * expected_fx.abs(),
            "Blasius reversed axial drag mismatch: got={} expected={expected_fx}",
            out[0]
        );
        assert!(out[1].abs() <= 1.0e-14 && out[2].abs() <= 1.0e-14);

        // 3. Sub-re_min creeping forward flow (Re = 100 < re_min = 1e4): exact Blasius friction.
        let v_creep = 100.0 * mu / (rho * chord);
        let in_creep = [-v_creep, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
        comp.propose(&state, 0.01, &in_creep, &mut next, &mut out, cx)
            .unwrap();
        let expected_creep_fx = -0.5 * rho * v_creep * v_creep * area * ((8.0 * FPP0) / 100.0_f64.sqrt());
        assert!(
            (out[0] - expected_creep_fx).abs() <= 1.0e-12 * expected_creep_fx.abs(),
            "Sub-re_min Blasius drag mismatch: got={} expected={expected_creep_fx}",
            out[0]
        );
        assert!(next.gamma_anchor.iter().all(|&g| g == 0.0));

        // 4. Oblique reversed 3-D flow: exact sum of Rayleigh-Kirchhoff + Blasius, strictly passive.
        let v_ob = [-1.8, 1.1, 2.4]; // v_rel_b
        let in_ob = [-v_ob[0], -v_ob[1], -v_ob[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
        let Proposal::Step(rec) = comp
            .propose(&state, 0.02, &in_ob, &mut next, &mut out, cx)
            .unwrap()
        else {
            panic!("expected step");
        };
        let v_eff = (v_ob[0] * v_ob[0] + v_ob[2] * v_ob[2]).sqrt();
        let expected_fn = -(PI * rho * area * v_eff * v_eff * v_ob[2]) / (4.0 * v_eff + PI * v_ob[2].abs());
        let vt = (v_ob[0] * v_ob[0] + v_ob[1] * v_ob[1]).sqrt();
        let kt = (4.0 * FPP0) * area * (rho * mu / chord).sqrt();
        let exp_f = [-kt * vt.sqrt() * v_ob[0], -kt * vt.sqrt() * v_ob[1], expected_fn];
        for k in 0..3 {
            assert!(
                (out[k] - exp_f[k]).abs() <= 1.0e-12 * (1.0 + exp_f[k].abs()),
                "axis {k}: got={} expected={}",
                out[k],
                exp_f[k]
            );
        }
        assert!(rec.dissipated_j > 0.0 && rec.numerical_loss_j == 0.0);
    });
}

#[test]
fn low_speed_closure_bit_parity_identity_and_preserves_high_re_and_alpha_refusals() {
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    build_rectangular_surface(0, 0.0, 0.0, 10.0, 1.5, 6, 1, 0.05, &mut panels, &mut strips);
    let surfaces = vec![GenericSurface::new(0, "w")];
    let sec = ThinAirfoilSection {
        camber: ThinCamber::parabolic(0.03),
        cd0: 0.015,
        cd_alpha2: 0.1,
        alpha_cd_min_rad: 0.0,
        include_cm: true,
        stall_turn_rad: None,
        max_abs_alpha_rad: 0.35,
        re_domain: (1.0e4, 5.0e6),
    };
    let cfg_refuse = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    let mut cfg_sep = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    cfg_sep.low_speed_closure = LowSpeedClosure::SeparatedFlatPlate;

    let comp_refuse =
        LiftingSurfaceComponent::new(surfaces.clone(), panels.clone(), &strips, sec, cfg_refuse)
            .unwrap();
    let comp_sep = LiftingSurfaceComponent::new(surfaces, panels, &strips, sec, cfg_sep).unwrap();

    // Identity words must distinguish SeparatedFlatPlate from Refuse.
    let mut id_refuse = Vec::new();
    let mut id_sep = Vec::new();
    comp_refuse.identity_words(&mut id_refuse);
    comp_sep.identity_words(&mut id_sep);
    assert_ne!(id_refuse, id_sep);

    let s_ref = comp_refuse
        .initial_state([0.0, 0.0, -5.0], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let s_sep = comp_sep
        .initial_state([0.0, 0.0, -5.0], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let cruise_inputs = [-20.0, -0.5, -1.2, 0.05, -0.02, 0.01, 0.0, 0.0, 0.0, 288.15];
    with_cx(|cx| {
        let mut n_ref = s_ref.clone();
        let mut n_sep = s_sep.clone();
        let mut o_ref = [0.0; 14];
        let mut o_sep = [0.0; 14];
        comp_refuse
            .propose(&s_ref, 0.02, &cruise_inputs, &mut n_ref, &mut o_ref, cx)
            .unwrap();
        comp_sep
            .propose(&s_sep, 0.02, &cruise_inputs, &mut n_sep, &mut o_sep, cx)
            .unwrap();
        // 0-ULP bit parity when all strips are in the attached lifting domain.
        assert_eq!(o_ref.map(f64::to_bits), o_sep.map(f64::to_bits));
        assert_eq!(n_ref, n_sep);

        // High-Re (Re > re_max = 5e6) must STILL refuse under SeparatedFlatPlate.
        let high_re_in = [-80.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
        let err_re = comp_sep
            .propose(&s_sep, 0.02, &high_re_in, &mut n_sep, &mut o_sep, cx)
            .unwrap_err();
        assert!(
            matches!(err_re, LiftingSurfaceError::Wing(ref r) if r.code == "reynolds-outside-domain"),
            "expected reynolds-outside-domain, got {err_re:?}"
        );

        // High-alpha forward flight (u_c > 0, Re in domain, |alpha| > 0.35 rad) must STILL refuse.
        let high_alpha_in = [-15.0, 0.0, -12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];
        let err_alpha = comp_sep
            .propose(&s_sep, 0.02, &high_alpha_in, &mut n_sep, &mut o_sep, cx)
            .unwrap_err();
        assert!(
            matches!(err_alpha, LiftingSurfaceError::Wing(ref r) if r.code == "alpha-outside-domain"),
            "expected alpha-outside-domain, got {err_alpha:?}"
        );
    });
}

#[test]
fn low_speed_closure_port_tangent_jvp_fd_and_vjp_adjoint_identities() {
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    build_rectangular_surface(0, 0.0, 0.0, 8.0, 1.5, 4, 1, 0.04, &mut panels, &mut strips);
    let surfaces = vec![GenericSurface::new(0, "w")];
    let sec = ThinAirfoilSection {
        camber: ThinCamber::parabolic(0.03),
        cd0: 0.02,
        cd_alpha2: 0.12,
        alpha_cd_min_rad: 0.0,
        include_cm: true,
        stall_turn_rad: None,
        max_abs_alpha_rad: 1.4,
        re_domain: (1.0e4, 1.0e8),
    };
    let mut cfg = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    cfg.low_speed_closure = LowSpeedClosure::SeparatedFlatPlate;
    cfg.enable_incident_power_port = true;
    cfg.controls = vec![ControlSurfaceMap {
        name: "aileron".to_string(),
        strip_gains: vec![(0, 1.0), (3, -1.0)],
    }];
    let comp = LiftingSurfaceComponent::new(surfaces, panels, &strips, sec, cfg).unwrap();
    let half = 0.05_f64;
    let state = comp
        .initial_state([0.0, 0.0, -3.0], [half.cos(), 0.0, half.sin(), 0.0], None)
        .unwrap();
    let stale = comp
        .initial_state([1.0, 2.0, -4.0], [1.0, 0.0, 0.0, 0.0], Some(vec![1.5; 4]))
        .unwrap();
    let n_in = 10 + 1 + 3 * strips.len();

    with_cx(|cx| {
        // 1. Reversed oblique 3-D flow (all strips SeparatedFlatPlate, omega != 0).
        let mut in_rev = vec![0.0; n_in];
        in_rev[0..6].copy_from_slice(&[2.4, -0.7, -1.5, 0.12, -0.08, 0.05]);
        in_rev[9] = 288.15;
        in_rev[10] = 0.04;
        in_rev[11..14].copy_from_slice(&[-0.3, 0.4, 0.2]);
        let case_rev = Case {
            state: &state,
            stale: &stale,
            dt_s: 0.02,
            inputs: &in_rev,
        };
        check_port_tangent(&comp, &case_rev, 1.0e-6, 1.0e-6, cx)
            .expect("reversed oblique check_port_tangent");

        // 2. Sub-re_min forward flow (u_c > 0, Re < 1e4 -> SeparatedFlatPlate).
        let mut in_subre = vec![0.0; n_in];
        in_subre[0..3].copy_from_slice(&[-0.04, 0.01, -0.02]);
        in_subre[9] = 288.15;
        let case_subre = Case {
            state: &state,
            stale: &stale,
            dt_s: 0.02,
            inputs: &in_subre,
        };
        check_port_tangent(&comp, &case_subre, 1.0e-7, 1.0e-5, cx)
            .expect("sub-re_min check_port_tangent");

        // 3a. Exact u_c = 0 crossflow with non-zero spanwise velocity (smooth C^inf in vt,
        // C^1 Rayleigh-Kirchhoff across u_c = 0).
        let mut in_cross_span = vec![0.0; n_in];
        in_cross_span[1] = -1.5; // v_rel_b = [0, 1.5, 3.0]
        in_cross_span[2] = -3.0;
        in_cross_span[9] = 288.15;
        let s_id = comp
            .initial_state([0.0, 0.0, -3.0], [1.0, 0.0, 0.0, 0.0], None)
            .unwrap();
        let case_cross_span = Case {
            state: &s_id,
            stale: &stale,
            dt_s: 0.02,
            inputs: &in_cross_span,
        };
        check_port_tangent(&comp, &case_cross_span, 1.0e-6, 1.0e-6, cx)
            .expect("exact u_c = 0 oblique crossflow check_port_tangent");

        // 3b. Exact pure normal flow (u_c = 0, vt = 0, stream = [0, 0, 1]):
        // `loads[LOAD_LIFT_N]` sits at the vertical-wind gimbal lock (`up_raw = 0`), while
        // all force, torque, heat, drag, angle, and incident-effort outputs are smooth C^{1,1/2}
        // with zero Blasius tangent at vt = 0. Verify exact adjoint identity across all outputs
        // and central-FD match on every non-gimbal-lock output.
        let mut in_cross = vec![0.0; n_in];
        in_cross[2] = -3.0;
        in_cross[9] = 288.15;
        assert_jvp_vjp_adjoint_identity(&comp, &s_id, 0.02, &in_cross, cx);
        let eps_n = 1.0e-8;
        for dir_idx in [0usize, 1, 2, 4, 11, 13] {
            let mut d = vec![0.0; n_in];
            d[dir_idx] = 1.0;
            let mut jvp_col = vec![0.0; 14 + 3 * strips.len()];
            comp.jvp(&s_id, 0.02, &in_cross, &d, &mut jvp_col, cx)
                .unwrap();
            let mut in_p = in_cross.clone();
            let mut in_m = in_cross.clone();
            in_p[dir_idx] += eps_n;
            in_m[dir_idx] -= eps_n;
            let (mut out_p, mut out_m) = (vec![0.0; jvp_col.len()], vec![0.0; jvp_col.len()]);
            let (mut np, mut nm) = (s_id.clone(), s_id.clone());
            comp.propose(&s_id, 0.02, &in_p, &mut np, &mut out_p, cx)
                .unwrap();
            comp.propose(&s_id, 0.02, &in_m, &mut nm, &mut out_m, cx)
                .unwrap();
            for k in 0..jvp_col.len() {
                if k == 10 + LOAD_LIFT_N {
                    continue;
                }
                let fd = (out_p[k] - out_m[k]) / (2.0 * eps_n);
                let scale = fd.abs().max(jvp_col[k].abs()).max(1.0);
                assert!(
                    (jvp_col[k] - fd).abs() <= 5.0e-5 * scale,
                    "pure-normal FD mismatch at input {dir_idx}, output {k}: jvp={} fd={fd}",
                    jvp_col[k]
                );
            }
        }

        // 4a. Exact u_n = 0 sub-re_min forward axial flow (away from atan2(-x) branch cut):
        // Kirchhoff's `4 v + pi |u_n|` is C^{1,1} at u_n = 0 (continuous first derivative,
        // bounded jump in second derivative), so check_port_tangent's fixed eps^(1/3) step
        // has O(h) ~ 1.5e-5 FD truncation error; also prove direct step refinement at h = 1e-8
        // converges to < 1e-7 across u_n = 0.
        let mut in_fwd_axial = vec![0.0; n_in];
        in_fwd_axial[0] = -0.05; // v_rel_b = [+0.05, 0, 0], Re_c ~ 5.1e3 < re_min = 1e4
        in_fwd_axial[9] = 288.15;
        let case_fwd_axial = Case {
            state: &s_id,
            stale: &stale,
            dt_s: 0.02,
            inputs: &in_fwd_axial,
        };
        check_port_tangent(&comp, &case_fwd_axial, 1.0e-4, 1.0e-4, cx)
            .expect("exact u_n = 0 forward sub-re_min axial check_port_tangent");
        {
            let mut d = vec![0.0; n_in];
            d[2] = 1.0; // pure normal perturbation across u_n = 0
            let mut jvp_col = vec![0.0; 14 + 3 * strips.len()];
            comp.jvp(&s_id, 0.02, &in_fwd_axial, &d, &mut jvp_col, cx)
                .unwrap();
            let h_fine = 1.0e-8;
            let mut in_p = in_fwd_axial.clone();
            let mut in_m = in_fwd_axial.clone();
            in_p[2] += h_fine;
            in_m[2] -= h_fine;
            let (mut out_p, mut out_m) = (vec![0.0; jvp_col.len()], vec![0.0; jvp_col.len()]);
            let (mut np, mut nm) = (s_id.clone(), s_id.clone());
            comp.propose(&s_id, 0.02, &in_p, &mut np, &mut out_p, cx)
                .unwrap();
            comp.propose(&s_id, 0.02, &in_m, &mut nm, &mut out_m, cx)
                .unwrap();
            let fd_fz = (out_p[2] - out_m[2]) / (2.0 * h_fine);
            assert!(
                (jvp_col[2] - fd_fz).abs() <= 1.0e-6,
                "fine h=1e-8 u_n=0 normal tangent mismatch: jvp={} fd={fd_fz}",
                jvp_col[2]
            );
        }

        // 4b. Exact u_n = 0 reversed axial flow (v_rel_b = [-3, 0, 0]): `loads[LOAD_ALPHA_RAD]`
        // sits on the `atan2(+-0, -3) = +-pi` branch cut while all 25 other outputs are C^1
        // and the unwrapped angle tangent is `dalpha = (vx * dvz) / vx^2 = dvz / (-3)`.
        let mut in_axial = vec![0.0; n_in];
        in_axial[0] = 3.0;
        in_axial[9] = 288.15;
        assert_jvp_vjp_adjoint_identity(&comp, &s_id, 0.02, &in_axial, cx);
        let eps_a = 1.0e-6;
        for dir_idx in [0usize, 1, 2, 4, 11, 13] {
            let mut d = vec![0.0; n_in];
            d[dir_idx] = 1.0;
            let mut jvp_col = vec![0.0; 14 + 3 * strips.len()];
            comp.jvp(&s_id, 0.02, &in_axial, &d, &mut jvp_col, cx)
                .unwrap();
            if dir_idx == 2 {
                // input[2] = -v_z => dv_z = -1 => dalpha = (-1) / (-3) = +1/3.
                assert!((jvp_col[10 + LOAD_ALPHA_RAD] - (1.0 / 3.0)).abs() <= 1.0e-14);
            }
            let mut in_p = in_axial.clone();
            let mut in_m = in_axial.clone();
            in_p[dir_idx] += eps_a;
            in_m[dir_idx] -= eps_a;
            let (mut out_p, mut out_m) = (vec![0.0; jvp_col.len()], vec![0.0; jvp_col.len()]);
            let (mut np, mut nm) = (s_id.clone(), s_id.clone());
            comp.propose(&s_id, 0.02, &in_p, &mut np, &mut out_p, cx)
                .unwrap();
            comp.propose(&s_id, 0.02, &in_m, &mut nm, &mut out_m, cx)
                .unwrap();
            for k in 0..jvp_col.len() {
                if k == 10 + LOAD_ALPHA_RAD {
                    continue;
                }
                let fd = (out_p[k] - out_m[k]) / (2.0 * eps_a);
                let scale = fd.abs().max(jvp_col[k].abs()).max(1.0);
                assert!(
                    (jvp_col[k] - fd).abs() <= 1.0e-5 * scale,
                    "reversed-axial FD mismatch at input {dir_idx}, output {k}: jvp={} fd={fd}",
                    jvp_col[k]
                );
            }
        }

        // 5. Mixed regime: strip 0 & 1 Lifting (strong +x wash), strip 2 SeparatedFlatPlate (-x wash),
        // strip 3 SeparatedFlatPlate (sub-re_min) with global v_rel != 0.
        let mut in_mixed = vec![0.0; n_in];
        in_mixed[0..6].copy_from_slice(&[-0.02, 0.01, -0.01, 0.02, -0.01, 0.03]);
        in_mixed[9] = 288.15;
        in_mixed[10] = 0.06;
        in_mixed[11..14].copy_from_slice(&[8.0, 0.2, 0.5]); // strip 0 Lifting
        in_mixed[14..17].copy_from_slice(&[6.5, -0.1, 0.3]); // strip 1 Lifting
        in_mixed[17..20].copy_from_slice(&[-2.0, 0.4, -0.8]); // strip 2 SeparatedFlatPlate
        // strip 3 stays sub-re_min SeparatedFlatPlate
        let case_mixed = Case {
            state: &state,
            stale: &stale,
            dt_s: 0.02,
            inputs: &in_mixed,
        };
        check_port_tangent(&comp, &case_mixed, 1.0e-6, 1.0e-5, cx)
            .expect("mixed Lifting + SeparatedFlatPlate check_port_tangent");

        // Warm jvp and vjp in mixed regime must not heap-allocate.
        let d_in = vec![0.1; n_in];
        let mut d_out = vec![0.0; 14 + 3 * strips.len()];
        let bar_out = vec![0.2; 14 + 3 * strips.len()];
        let mut bar_in = vec![0.0; n_in];
        comp.jvp(&state, 0.02, &in_mixed, &d_in, &mut d_out, cx)
            .unwrap();
        comp.vjp(&state, 0.02, &in_mixed, &bar_out, &mut bar_in, cx)
            .unwrap();
        let jvp_allocs = measure_allocs(&mut || {
            comp.jvp(&state, 0.02, &in_mixed, &d_in, &mut d_out, cx)
                .unwrap();
        });
        let vjp_allocs = measure_allocs(&mut || {
            comp.vjp(&state, 0.02, &in_mixed, &bar_out, &mut bar_in, cx)
                .unwrap();
        });
        assert_eq!(jvp_allocs, 0, "warm mixed-regime jvp must not allocate");
        assert_eq!(vjp_allocs, 0, "warm mixed-regime vjp must not allocate");

        // 6. Calm-wind (`v_rel_mag == 0`) with mixed Lifting (strip 0, 1) + Quiescent (strip 2, 3):
        // verify exact <y, Jx> == <J^T y, x> AND central-FD match on control & incident tangents
        // plus all non-loads force/torque/heat/incident-effort outputs across velocity perturbations.
        let mut in_calm_wash = vec![0.0; n_in];
        in_calm_wash[9] = 288.15;
        in_calm_wash[10] = 0.05;
        in_calm_wash[11..14].copy_from_slice(&[5.0, 0.0, 0.2]);
        in_calm_wash[14..17].copy_from_slice(&[4.0, 0.1, -0.1]);
        assert_jvp_vjp_adjoint_identity(&comp, &s_id, 0.02, &in_calm_wash, cx);

        // Quiescent strips have Blasius ||v_t||^(3/2) drag (C^{1,1/2}, exact derivative 0 at v=0),
        // so use eps = 1e-8 where k_t * sqrt(eps) ~ 3e-6 < 1e-5.
        let eps = 1.0e-8;
        for dir_idx in [0usize, 3, 10, 11, 13] {
            let mut d = vec![0.0; n_in];
            d[dir_idx] = 1.0;
            let mut jvp_col = vec![0.0; 14 + 3 * strips.len()];
            comp.jvp(&s_id, 0.02, &in_calm_wash, &d, &mut jvp_col, cx)
                .unwrap();
            let mut in_p = in_calm_wash.clone();
            let mut in_m = in_calm_wash.clone();
            in_p[dir_idx] += eps;
            in_m[dir_idx] -= eps;
            let (mut out_p, mut out_m) = (vec![0.0; jvp_col.len()], vec![0.0; jvp_col.len()]);
            let (mut np, mut nm) = (s_id.clone(), s_id.clone());
            comp.propose(&s_id, 0.02, &in_p, &mut np, &mut out_p, cx)
                .unwrap();
            comp.propose(&s_id, 0.02, &in_m, &mut nm, &mut out_m, cx)
                .unwrap();
            for k in 0..jvp_col.len() {
                // Only wind-axis loads[10..14] have a unit-sphere discontinuity at v_rel == 0
                // when v_rel itself is perturbed (dir_idx == 0).
                if dir_idx == 0 && (10..14).contains(&k) {
                    continue;
                }
                let fd = (out_p[k] - out_m[k]) / (2.0 * eps);
                let scale = fd.abs().max(jvp_col[k].abs()).max(1.0);
                assert!(
                    (jvp_col[k] - fd).abs() <= 1.0e-5 * scale,
                    "calm-wind FD mismatch at input {dir_idx}, output {k}: jvp={} fd={fd}",
                    jvp_col[k]
                );
            }
        }
    });
}

/// Force, moment, power and loads, then the reaction on the wash at each of the 8 strips.
const STALLING_WING_OUTPUTS: usize = 14 + 3 * 8;

/// A 12 m wing of 8 strips with a cambered, stalling section, as the Flyer's planes use.
fn stalling_wing(
    angle: InducedAngle,
    include_cm: bool,
) -> LiftingSurfaceComponent<ThinAirfoilSection> {
    let (mut panels, mut strips) = (Vec::new(), Vec::new());
    build_rectangular_surface(
        0,
        0.3,
        0.0,
        12.0,
        1.98,
        8,
        1,
        0.03,
        &mut panels,
        &mut strips,
    );
    let sec = ThinAirfoilSection {
        camber: ThinCamber::parabolic(0.05),
        cd0: 0.02,
        cd_alpha2: 0.0,
        alpha_cd_min_rad: 0.0,
        include_cm,
        stall_turn_rad: Some(0.20),
        max_abs_alpha_rad: 3.0,
        re_domain: (1.0e4, 5.0e7),
    };
    let mut cfg = LiftingSurfaceConfig::new(1.294, 1.72e-5);
    cfg.low_speed_closure = LowSpeedClosure::SeparatedFlatPlate;
    cfg.induced_angle = angle;
    // The wash does work on the wing, so the wing reports what it takes from each strip's wash.
    cfg.enable_incident_power_port = true;
    cfg.controls = vec![ControlSurfaceMap {
        name: "warp".to_string(),
        strip_gains: vec![(0, 1.0), (7, -1.0)],
    }];
    LiftingSurfaceComponent::new(
        vec![GenericSurface::new(0, "wing")],
        panels,
        &strips,
        sec,
        cfg,
    )
    .unwrap()
}

/// Inputs for a wing moving at `velocity` and turning at `omega` in still air, with one control and no wash.
fn flight(velocity: [f64; 3], omega: [f64; 3], warp: f64) -> Vec<f64> {
    let mut inputs = vec![0.0; 10 + 1 + 3 * 8];
    for i in 0..3 {
        inputs[i] = -velocity[i];
        inputs[3 + i] = -omega[i];
    }
    inputs[9] = 288.15;
    inputs[10] = warp;
    inputs
}

/// Through the stall and out again, level and with full warp, each solve starting from the last one: the lift
/// is found at every angle, stops growing at the stall, and ends as the pressure on a flat plate.
#[test]
fn a_wing_has_a_lift_at_every_angle_through_the_stall() {
    let comp = stalling_wing(InducedAngle::Exact, true);
    let speed = 13.0;
    let q_s = 0.5 * 1.294 * speed * speed * 12.0 * 1.98;
    with_cx(|cx| {
        for warp in [0.0, 0.2] {
            let mut state = comp
                .initial_state([0.0, 0.0, -50.0], [1.0, 0.0, 0.0, 0.0], None)
                .unwrap();
            let mut most_after_stall = 0.0_f64;
            for step in (0..=140).chain((0..140).rev()) {
                let alpha = 0.01 * f64::from(step);
                let velocity = [speed * alpha.cos(), 0.0, speed * alpha.sin()];
                let inputs = flight(velocity, [0.0; 3], warp);
                let mut next = state.clone();
                let mut out = vec![0.0; STALLING_WING_OUTPUTS];
                comp.propose(&state, 1.0e-6, &inputs, &mut next, &mut out, cx)
                    .unwrap_or_else(|e| panic!("warp {warp}, angle {alpha:.2} rad: {e:?}"));
                state = next;
                let lift = out[10 + LOAD_LIFT_N];
                assert!(lift.is_finite());
                if (60..=70).contains(&step) {
                    most_after_stall = most_after_stall.max(lift);
                }
                if step == 120 && warp == 0.0 {
                    // Fully separated: a plate's pressure force 1.98 q S sin(alpha), seen along the lift axis.
                    let plate = 1.98 * q_s * alpha.sin() * alpha.cos();
                    assert!(
                        (lift - plate).abs() < 0.5 * plate,
                        "lift {lift:.0} N, flat plate {plate:.0} N"
                    );
                }
            }
            // Prandtl's wing of this aspect ratio, never stalling, at the least of these angles.
            let attached = q_s * core::f64::consts::TAU * (0.6 + 0.1) / (1.0 + 2.0 * 1.98 / 12.0);
            assert!(
                most_after_stall < 0.4 * attached,
                "warp {warp}: lift {most_after_stall:.0} N after the stall, {attached:.0} N without one"
            );
        }
    });
}

/// The section's stall joins thin-airfoil lift to a plate's pressure without a cliff: near smooth entry it is the
/// one, broadside the other, and in between the lift never falls as steeply as neighbouring strips could zigzag on.
#[test]
fn the_lift_of_a_stalling_section_reaches_a_plateau() {
    let turn = 8.0_f64.to_radians();
    let sec = ThinAirfoilSection {
        camber: ThinCamber::parabolic(0.05),
        stall_turn_rad: Some(turn),
        max_abs_alpha_rad: 3.0,
        ..ThinAirfoilSection::inviscid_symmetric(1.0e4, 5.0e7)
    };
    let at = |alpha: f64| sec.eval(0, alpha, 1.0e6).unwrap();
    let entry = at(sec.camber.smooth_entry_rad);
    let thin = core::f64::consts::TAU * (sec.camber.smooth_entry_rad - sec.camber.zero_lift_rad);
    assert!((entry.cl - thin).abs() < 1.0e-12, "{} {thin}", entry.cl);
    let broadside = at(core::f64::consts::FRAC_PI_2);
    assert!(
        broadside.cl.abs() < 1.0e-12 && (broadside.cd - 1.98).abs() < 1.0e-12,
        "{broadside:?}"
    );
    let mut steepest = 0.0_f64;
    for k in -600..=600 {
        let alpha = 0.1 * f64::from(k) * core::f64::consts::PI / 180.0;
        let here = at(alpha);
        steepest = steepest.min(here.dcl_dalpha);
        let h = 1.0e-5;
        let (up, down) = (at(alpha + h), at(alpha - h));
        for (slope, high, low) in [
            (here.dcl_dalpha, up.cl, down.cl),
            (here.dcd_dalpha, up.cd, down.cd),
            (here.dcm_dalpha, up.cm, down.cm),
        ] {
            let difference = (high - low) / (2.0 * h);
            // The plate's moment has a kink where it lies along the stream.
            assert!(
                (slope - difference).abs() < 1.0e-6 || alpha.abs() < 2.0 * h,
                "at {alpha}: {slope} {difference}"
            );
        }
    }
    println!("steepest fall of the lift {steepest:.2} per radian");
    assert!((-2.0..-0.5).contains(&steepest), "{steepest}");
}

/// A wing almost at rest whose middle strips stand in a propeller's wash. The strips beside the wash meet their
/// neighbours' downwash with almost no speed of their own.
#[test]
fn a_wing_at_rest_partly_in_wash_has_a_lift() {
    let mut inputs = flight([0.3, 0.0, 0.0], [0.0; 3], 0.2);
    for strip in 2..6 {
        inputs[11 + 3 * strip] = 9.0;
    }
    let comp = stalling_wing(InducedAngle::Exact, true);
    let state = comp
        .initial_state([0.0, 0.0, -50.0], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let (mut next, mut out) = (state.clone(), vec![0.0; STALLING_WING_OUTPUTS]);
    with_cx(|cx| {
        comp.propose(&state, 1.0e-3, &inputs, &mut next, &mut out, cx)
            .expect("the summed velocity always has an angle");
    });
    // The washed 6 m x 1.98 m at 9.3 m/s carries q S = 665 N times a lift coefficient below 2 pi * 0.2.
    let upward = -out[2];
    println!("lift of the wing at rest partly in wash {upward} N");
    assert!((50.0..850.0).contains(&upward), "{upward} N");
}

/// The two forms of the induced angle differ only at second order in `w / V`.
#[test]
fn both_induced_angles_agree_where_the_downwash_is_small() {
    with_cx(|cx| {
        let lift = |angle, above_zero_lift: f64| {
            let comp = stalling_wing(angle, false);
            let state = comp
                .initial_state([0.0, 0.0, -50.0], [1.0, 0.0, 0.0, 0.0], None)
                .unwrap();
            // Zero lift lies at -2 f/c - twist = -0.13 rad.
            let pitch = above_zero_lift - 0.13;
            let velocity = [15.0 * pitch.cos(), 0.0, 15.0 * pitch.sin()];
            let inputs = flight(velocity, [0.0; 3], 0.0);
            let (mut next, mut out) = (state.clone(), vec![0.0; STALLING_WING_OUTPUTS]);
            comp.propose(&state, 1.0e-6, &inputs, &mut next, &mut out, cx)
                .unwrap();
            out[10 + LOAD_LIFT_N]
        };
        let gap = |alpha| {
            let small = lift(InducedAngle::Small, alpha);
            ((lift(InducedAngle::Exact, alpha) - small) / small).abs()
        };
        assert!(gap(0.08) < 5.0e-3, "{:e}", gap(0.08));
        assert!(gap(0.02) < 5.0e-3, "{:e}", gap(0.02));
    });
}

/// The section's pitching moment turns the wing, but the wing takes no work from still air through it.
#[test]
fn the_pitching_moment_of_a_turning_section_does_no_net_work() {
    let velocity = [12.0, 0.7, 1.1];
    let omega = [0.4, -0.9, 0.3];
    with_cx(|cx| {
        let mount = |include_cm| {
            let comp = stalling_wing(InducedAngle::Exact, include_cm);
            let state = comp
                .initial_state([0.0, 0.0, -50.0], [1.0, 0.0, 0.0, 0.0], None)
                .unwrap();
            let inputs = flight(velocity, omega, 0.1);
            let (mut next, mut out) = (state.clone(), vec![0.0; STALLING_WING_OUTPUTS]);
            comp.propose(&state, 1.0e-6, &inputs, &mut next, &mut out, cx)
                .unwrap();
            out
        };
        let (with, without) = (mount(true), mount(false));
        let change: Vec<f64> = (0..6).map(|i| with[i] - without[i]).collect();
        let couple = change[4] * omega[1];
        let net: f64 = (0..3)
            .map(|i| change[i] * velocity[i] + change[3 + i] * omega[i])
            .sum();
        assert!(couple.abs() > 100.0, "the couple alone does {couple} W");
        assert!(
            net.abs() < 1.0e-3 * couple.abs(),
            "net {net} W, the couple alone {couple} W"
        );
    });
}

/// Forward and reverse derivatives with the exact angle on a turning, partly washed wing: before, in and after
/// the stall.
#[test]
fn exact_induced_angle_port_tangent_matches_differences() {
    let comp = stalling_wing(InducedAngle::Exact, true);
    let half = 0.05_f64;
    let state = comp
        .initial_state([0.0, 0.0, -30.0], [half.cos(), 0.0, half.sin(), 0.0], None)
        .unwrap();
    let stale = comp
        .initial_state([1.0, 2.0, -4.0], [1.0, 0.0, 0.0, 0.0], Some(vec![1.5; 8]))
        .unwrap();
    with_cx(|cx| {
        for alpha in [0.05_f64, 0.36, 0.9] {
            let velocity = [13.0 * alpha.cos(), 0.4, 13.0 * alpha.sin()];
            let mut inputs = flight(velocity, [0.12, -0.08, 0.05], 0.04);
            inputs[11 + 3 * 3] = -4.0;
            let case = Case {
                state: &state,
                stale: &stale,
                dt_s: 0.02,
                inputs: &inputs,
            };
            check_port_tangent(&comp, &case, 1.0e-6, 1.0e-5, cx)
                .unwrap_or_else(|e| panic!("angle {alpha}: {e:?}"));
        }
    });
}

#[test]
fn pure_lateral_crosswind_jvp_and_vjp_avoid_polar_singularity_nan() {
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    build_rectangular_surface(0, 0.0, 0.0, 6.0, 1.2, 4, 1, 0.03, &mut panels, &mut strips);
    let surfaces = vec![GenericSurface::new(0, "w")];
    let sec = ThinAirfoilSection {
        camber: ThinCamber::parabolic(0.02),
        cd0: 0.015,
        cd_alpha2: 0.1,
        alpha_cd_min_rad: 0.0,
        include_cm: false,
        stall_turn_rad: None,
        max_abs_alpha_rad: 1.4,
        re_domain: (1.0e4, 1.0e8),
    };

    // Case A: default LowSpeedClosure::Refuse with pure lateral global v_rel_b = [0, 5, 0]
    // plus forward incident wash so all strips stay in the attached Lifting regime.
    let mut cfg_refuse = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    cfg_refuse.enable_incident_port = true;
    let comp_refuse =
        LiftingSurfaceComponent::new(surfaces.clone(), panels.clone(), &strips, sec, cfg_refuse)
            .unwrap();
    let s_ref = comp_refuse
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let mut in_ref = vec![0.0; 10 + 3 * strips.len()];
    in_ref[1] = -5.0; // v_rel_b = [0, +5, 0] -> v_xz2 == 0
    in_ref[9] = 288.15;
    for s in 0..strips.len() {
        in_ref[10 + 3 * s] = 10.0;
    }

    // Case B: SeparatedFlatPlate with pure lateral crosswind v_rel_b = [0, 5, 0] and zero wash.
    let mut cfg_sep = LiftingSurfaceConfig::new(1.225, 1.789e-5);
    cfg_sep.low_speed_closure = LowSpeedClosure::SeparatedFlatPlate;
    let comp_sep = LiftingSurfaceComponent::new(surfaces, panels, &strips, sec, cfg_sep).unwrap();
    let s_sep = comp_sep
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let in_sep = [0.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 288.15];

    with_cx(|cx| {
        let d_in_ref = vec![0.3; in_ref.len()];
        let mut d_out_ref = [0.0; 14];
        comp_refuse
            .jvp(&s_ref, 0.02, &in_ref, &d_in_ref, &mut d_out_ref, cx)
            .expect("pure lateral crosswind jvp must not NaN");
        assert_eq!(d_out_ref[10 + LOAD_ALPHA_RAD], 0.0);
        assert_eq!(d_out_ref[10 + LOAD_BETA_RAD], 0.0);
        assert_jvp_vjp_adjoint_identity(&comp_refuse, &s_ref, 0.02, &in_ref, cx);

        let d_in_sep = [0.2, 0.4, -0.3, 0.05, -0.05, 0.02, 0.1, -0.1, 0.05, 0.0];
        let mut d_out_sep = [0.0; 14];
        comp_sep
            .jvp(&s_sep, 0.02, &in_sep, &d_in_sep, &mut d_out_sep, cx)
            .expect("pure spanwise separated jvp must not NaN");
        assert_eq!(d_out_sep[10 + LOAD_ALPHA_RAD], 0.0);
        assert_eq!(d_out_sep[10 + LOAD_BETA_RAD], 0.0);
        assert_jvp_vjp_adjoint_identity(&comp_sep, &s_sep, 0.02, &in_sep, cx);
    });
}

/// A 10 m biplane without profile drag, two rows to a plane, over the ground.
fn biplane_near_ground() -> LiftingSurfaceComponent<ThinAirfoilSection> {
    let (mut panels, mut strips) = (Vec::new(), Vec::new());
    for (surface, z) in [(0, 0.0), (1, -1.8)] {
        build_rectangular_surface(
            surface,
            0.0,
            z,
            10.0,
            2.0,
            8,
            2,
            0.05,
            &mut panels,
            &mut strips,
        );
    }
    let mut config = LiftingSurfaceConfig::new(1.25, 1.789e-5);
    config.cg_m = [-0.5, 0.0, -0.9];
    config.induced_angle = InducedAngle::Exact;
    config.world_ground = Some(WorldGroundPlane {
        normal_world: [0.0, 0.0, 1.0],
        offset_world_m: 0.0,
        certificate_slope: 0.0,
        certificate_rms_m: 0.0,
        clearance_floor_m: 0.0,
        clearance_band_m: 0.0,
    });
    LiftingSurfaceComponent::new(
        vec![
            GenericSurface::new(0, "lower"),
            GenericSurface::new(1, "upper"),
        ],
        panels,
        &strips,
        ThinAirfoilSection::inviscid_symmetric(1.0e3, 1.0e9),
        config,
    )
    .unwrap()
}

/// The air a wing reports is the air its loads come from: density times the circulation of each bound
/// segment, crossed with the wind that segment meets, adds up to the force the component returns. The speed
/// of flight alone does not give that force: each plane flies in the other's wash and in the ground's.
#[test]
fn the_air_of_a_biplane_near_the_ground_carries_its_loads() {
    let wing = biplane_near_ground();
    let (position, pitch) = ([3.0, -2.0, -2.6], 0.04_f64);
    let orientation = [(0.5 * pitch).cos(), 0.0, (0.5 * pitch).sin(), 0.0];
    let (velocity, omega, wind) = ([13.0, 0.6, -0.3], [0.2, 0.1, -0.05], [-2.0, 0.0, 0.1]);
    let state = wing.initial_state(position, orientation, None).unwrap();
    let mut inputs = vec![0.0; 10];
    for i in 0..3 {
        inputs[i] = -velocity[i];
        inputs[3 + i] = -omega[i];
        inputs[6 + i] = wind[i];
    }
    inputs[9] = 288.15;
    let (mut next, mut out) = (state.clone(), vec![0.0; 14]);
    with_cx(|cx| wing.propose(&state, 1.0e-9, &inputs, &mut next, &mut out, cx)).unwrap();

    let air = wing
        .air()
        .unwrap()
        .at(position, orientation, &next.gamma_anchor)
        .unwrap();
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let force = |with_vortices: bool| {
        let mut sum = [0.0; 3];
        for &(a, b, circulation) in air.bound() {
            let middle: [f64; 3] = std::array::from_fn(|i| 0.5 * (a[i] + b[i]));
            let arm: [f64; 3] = std::array::from_fn(|i| middle[i] - [-0.5, 0.0, -0.9][i]);
            let at = air.to_world(middle);
            let turning = quat_rotate_b2w(orientation, cross(omega, arm));
            let own = if with_vortices {
                air.velocity_world(at, 0.0)
            } else {
                [0.0; 3]
            };
            let met: [f64; 3] =
                std::array::from_fn(|i| wind[i] + own[i] - velocity[i] - turning[i]);
            let (a, b) = (air.to_world(a), air.to_world(b));
            let part = cross(met, std::array::from_fn(|i| b[i] - a[i]));
            for i in 0..3 {
                sum[i] += 1.25 * circulation * part[i];
            }
        }
        sum
    };
    let apart = |f: [f64; 3]| (0..3).map(|i| (f[i] - out[i]).powi(2)).sum::<f64>().sqrt();
    let size = (0..3).map(|i| out[i].powi(2)).sum::<f64>().sqrt();
    println!(
        "reported {:?} N, from the air {:?} N, from the flight speed {:?} N",
        &out[..3],
        force(true),
        force(false)
    );
    assert!(out[2] < -500.0, "it lifts: {} N", out[2]);
    assert!(
        apart(force(true)) < 1.0e-6 * size,
        "{} of {size} N",
        apart(force(true))
    );
    assert!(
        apart(force(false)) > 0.02 * size,
        "{} of {size} N",
        apart(force(false))
    );

    // A point goes to the panels and back.
    let there = air.to_world(air.to_panels([1.0, 2.0, -3.0]));
    assert!(
        (there[2] + 3.0).abs() + (there[0] - 1.0).abs() < 1.0e-12,
        "{there:?}"
    );
}

/// Air is neither made nor lost away from the vortex lines, none of it goes through the ground, and behind a
/// lifting wing it sinks while beyond the tips it rises. A core changes the flow near a line only.
#[test]
fn the_air_of_a_biplane_keeps_its_volume_and_stays_above_the_ground() {
    let wing = biplane_near_ground();
    let position = [0.0, 0.0, -4.0];
    let level = [1.0, 0.0, 0.0, 0.0];
    let state = wing.initial_state(position, level, None).unwrap();
    let mut inputs = vec![0.0; 10];
    inputs[0] = -13.0;
    inputs[9] = 288.15;
    let (mut next, mut out) = (state.clone(), vec![0.0; 14]);
    with_cx(|cx| wing.propose(&state, 1.0e-9, &inputs, &mut next, &mut out, cx)).unwrap();
    let air = wing
        .air()
        .unwrap()
        .at(position, level, &next.gamma_anchor)
        .unwrap();
    for at in [
        [-6.0, 0.4, -4.2],
        [2.0, 3.0, -5.0],
        [-3.0, 6.5, -3.0],
        [-1.0, -2.0, -1.0],
    ] {
        let h = 1.0e-3;
        let (mut sources, mut size) = (0.0, 0.0_f64);
        for i in 0..3 {
            let (mut above, mut below) = (at, at);
            above[i] += h;
            below[i] -= h;
            let (up, down) = (
                air.velocity_world(above, 0.0),
                air.velocity_world(below, 0.0),
            );
            sources += (up[i] - down[i]) / (2.0 * h);
            size = size.max(((up[i] - down[i]) / (2.0 * h)).abs());
        }
        assert!(size > 1.0e-3, "the flow varies at {at:?}: {size} 1/s");
        assert!(sources.abs() < 1.0e-5, "{sources:e} 1/s at {at:?}");
        let (sharp, soft) = (air.velocity_world(at, 0.0), air.velocity_world(at, 0.1));
        for i in 0..3 {
            assert!(
                (sharp[i] - soft[i]).abs() < 0.1,
                "{sharp:?} {soft:?} at {at:?}"
            );
        }
    }
    for (x, y) in [(-8.0, 0.0), (0.0, 4.0), (1.0, -7.0)] {
        let through = air.velocity_world([x, y, 0.0], 0.0);
        assert!(through[2].abs() < 1.0e-12, "{through:?} through the ground");
        assert!(
            through[0].abs() + through[1].abs() > 1.0e-3,
            "{through:?} along it"
        );
    }
    let (behind, beside) = (
        air.velocity_world([-8.0, 0.6, -4.9], 0.0)[2],
        air.velocity_world([-8.0, 7.0, -4.9], 0.0)[2],
    );
    assert!(
        behind > 0.1,
        "the air behind the wings sinks at {behind} m/s"
    );
    assert!(
        beside < -0.02,
        "beyond the tips it rises at {} m/s",
        -beside
    );

    let field = wing.air().unwrap();
    assert!(field.at(position, level, &[0.0; 3]).is_err());
    assert!(
        field
            .at(position, [2.0, 0.0, 0.0, 0.0], &next.gamma_anchor)
            .is_err()
    );
    assert!(
        field
            .at([f64::NAN, 0.0, 0.0], level, &next.gamma_anchor)
            .is_err()
    );
    let fixed = ground_wing(
        GroundFrame::World,
        GroundPlane::horizontal(0.0, 0.0, 0.0),
        [0.0; 3],
    );
    assert!(
        fixed.air().is_err(),
        "a prepared ground plane is refused, not left out"
    );
}
