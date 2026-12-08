//! Contact family migration onto the frozen `fs-ports::Component` v1 kernel
//! (bead `frankensim-rc-1109-root-3gc12.9.3`).
//!
//! Exercises all four legacy `fs-couple` contact families on one `fs-system`
//! composition kernel:
//! 1. Cohesive-zone bilinear fracture (`fs_material::cohesive::component::CohesiveZone`,
//!    1-D normal and 3-D mixed-mode) with explicit fracture-energy heat routing
//!    and exact work-conjugate effort across initiation/failure kinks;
//! 2. Source-bound JKR adhesive sphere contact (`fs_contact::normal_patch::adhesive::component::JkrAdhesion`)
//!    with pull-off, displacement-controlled spinodal snap-out, snap-in/snap-out
//!    heat dissipation, and exact hysteresis loop work == thermal rise;
//! 3. Adhesive friction + snap-heat composition (`JkrAdhesion.repulsive_n` ->
//!    `Slider::loaded_by_signal` + shared `HeatCapacity`) proving friction
//!    persists at zero and tensile net normal loads while attached and vanishes
//!    upon snap-out;
//! 4. Inelastic Hunt--Crossley impact + Coulomb friction + dual-body thermal
//!    sharing (`ContactInterface::publishing_reaction` + `Slider::loaded_by_signal`
//!    + two `HeatCapacity` bodies linked by `Conductance`).
//!
//! Runs with a thread-local counting `GlobalAlloc` so warm-step zero-allocation
//! is asserted directly on the new components too.

use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
use std::cell::Cell;
use std::f64::consts::PI;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::interface_binding::{
    ADHESION_ENERGY_DIMS, ADHESION_ENERGY_PROPERTY, BoundNormalInterfaceState,
    bind_dry_interface_system_card, bind_isotropic_elastic_interface, bind_normal_interface_state,
};
use fs_contact::normal_patch::adhesive::component::{JkrAdhesion, JkrAdhesionState};
use fs_contact::normal_patch::adhesive::{JkrBranch, JkrEnvelope, SourceJkrSphereContact};
use fs_dcontact::Obstacle;
use fs_dcontact::component::{ContactInterface, ContactSolve, ContactState};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialCard, MaterialStateId,
    PropertyClaim, PropertyKey, PropertyValue, Provenance, QueryPoint, SurfaceSpec, SystemContext,
    UncertaintyModel,
};
use fs_material::cohesive::BilinearCohesive;
use fs_material::cohesive::component::{CohesiveZone, CohesiveZoneState};
use fs_material::state_point::{
    MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
    resolve_interface_state_point, resolve_isotropic_solid_state_point,
};
use fs_ports::component::Component;
use fs_ports::component::conformance::{
    Case, check_component, check_load_line, check_zero_alloc_propose,
};
use fs_qty::{Density, Dims, Pressure};
use fs_system::elements::{
    Conductance, FlowSource, Force, HeatCapacity, Mass, Motion, Slider, Slip, SourceAccount,
    Waveform,
};
use fs_system::{SolveConfig, SystemBuilder};
use fs_tribo::InputAuthority;

struct Counting;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    if TRACKING.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
    }
}

fn allocations_of(f: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    ALLOCATIONS.with(Cell::get)
}

// SAFETY: pure forwarding wrapper over `std::alloc::System` with lock-free
// thread-local counting that never allocates or inspects delegated memory.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { SystemAllocator.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { SystemAllocator.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: pointer and layout came from the system allocator.
        unsafe { SystemAllocator.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: pointer, layout, and new_size forwarded unchanged.
        unsafe { SystemAllocator.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 93,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn provenance(tag: &str) -> Provenance {
    Provenance {
        source: format!("contact-family-migration fixture: {tag}"),
        license: "CC0-1.0".into(),
        artifact: None,
    }
}

fn scalar_claim(name: &str, value: f64, dims: Dims) -> PropertyClaim {
    PropertyClaim {
        key: PropertyKey::new(name, dims),
        value: PropertyValue::Scalar { value, dims },
        validity: ValidityDomain::unconstrained().with("T", 280.0, 320.0),
        uncertainty: UncertaintyModel::Unstated,
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        observations: vec![],
        provenance: provenance(name),
    }
}

fn synthetic_solid(name: &str, density: f64, young_pa: f64) -> MaterialCard {
    let mut claims = ClaimSet::new();
    for (key, value, dims) in [
        ("density", density, Density::DIMS),
        ("young_modulus", young_pa, Pressure::DIMS),
        ("poisson_ratio", 0.25, Dims::NONE),
        ("yield_stress", 1.0e10, Pressure::DIMS),
    ] {
        claims
            .insert_claim(scalar_claim(key, value, dims))
            .expect("valid solid claim");
    }
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: name.into(),
            phase: "solid".into(),
            process: "contact-migration-fixture".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .expect("valid solid card")
}

fn bound_jkr_interface(adhesion_j_m2: f64) -> BoundNormalInterfaceState {
    let a = synthetic_solid("elastomer-A", 1100.0, 1.0e7);
    let b = synthetic_solid("elastomer-B", 2000.0, 2.0e7);
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(scalar_claim(
            ADHESION_ENERGY_PROPERTY,
            adhesion_j_m2,
            ADHESION_ENERGY_DIMS,
        ))
        .expect("valid adhesion claim");
    let card = InterfaceSystemCard::assemble(
        SurfaceSpec {
            material: a.id().clone(),
            texture_frame: "surface-a".into(),
        },
        SurfaceSpec {
            material: b.id().clone(),
            texture_frame: "surface-b".into(),
        },
        SystemContext {
            medium: "dry".into(),
            third_body: None,
            environment: "laboratory".into(),
            history: "virgin".into(),
        },
        claims,
        vec![],
    )
    .expect("valid interface card");
    let query = QueryPoint::new().with("T", 293.15).expect("valid query");
    let sa =
        resolve_isotropic_solid_state_point(&a, &query, MaterialPropertySelection::SingleClaimOnly)
            .expect("resolve solid a");
    let sb =
        resolve_isotropic_solid_state_point(&b, &query, MaterialPropertySelection::SingleClaimOnly)
            .expect("resolve solid b");
    let dry = bind_dry_interface_system_card(&card, InputAuthority::SyntheticFixture)
        .expect("bind dry interface");
    let elastic =
        bind_isotropic_elastic_interface(&dry, &sa, &sb).expect("bind isotropic elastic interface");
    let interface = resolve_interface_state_point(
        &card,
        &query,
        &[ScalarPropertyRequirement::try_new(
            ADHESION_ENERGY_PROPERTY,
            ADHESION_ENERGY_DIMS,
            ScalarAdmissibility::NonNegative,
        )
        .expect("valid req")],
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("resolve interface state point");
    bind_normal_interface_state(&elastic, &interface).expect("bind normal interface state")
}

fn make_jkr_contact() -> SourceJkrSphereContact {
    let normal = bound_jkr_interface(0.05);
    SourceJkrSphereContact::new(
        normal,
        0.01,
        1.0e-9,
        JkrEnvelope {
            maximum_indentation_m: 1.0e-5,
            half_space_depth_m: 0.1,
            layer_thickness_m: 0.1,
            maximum_patch_to_radius: 0.1,
            maximum_patch_to_depth: 0.1,
            maximum_patch_to_layer: 0.1,
            maximum_nominal_strain: 0.1,
            maximum_repulsive_pressure_to_yield: 0.1,
            maximum_process_zone_to_patch: 0.01,
            minimum_tabor_parameter: 5.0,
        },
    )
    .expect("valid JKR sphere contact")
}

fn make_bilinear_law() -> BilinearCohesive {
    // k = 2e11 Pa/m, sigma_c = 10 MPa => delta_0 = 5e-5 m
    // G_c = 1500 J/m^2 => delta_f = 2 G_c / sigma_c = 3e-4 m > delta_0
    // max separation = 1e-3 m >= delta_f
    BilinearCohesive::new(2.0e11, 1.0e7, 1500.0, 4.0e11, 1.0e-3).expect("valid bilinear law")
}

fn hold_zero(b: &mut SystemBuilder, port: fs_system::PortRef) {
    b.boundary(port, Box::new(|_, _, v: &mut [f64]| v.fill(0.0)))
        .expect("hold zero boundary");
}

#[test]
fn cohesive_zone_1d_and_3d_conformance_and_zero_alloc() {
    let law = make_bilinear_law();
    let cz1 = CohesiveZone::normal(law.clone(), 1.0e-4, 0.75, 1.0e-9).expect("1-D cohesive zone");
    let cz3 = CohesiveZone::spatial(law, 1.0e-4, 0.60, 1.0e-9).expect("3-D cohesive zone");

    assert!(CohesiveZone::STATE_CHARTER.is_some());

    // Build states across elastic, softening, failed, and compressed regimes.
    let s_bonded = cz1.bonded_state();
    let mut s_soft = s_bonded;
    let mut s_failed = s_bonded;
    let mut out1 = [0.0; 5];
    with_cx(1, |cx| {
        // Step into softening (delta = 1.5e-4 m in [delta_0=5e-5, delta_f=3e-4]).
        cz1.propose(&s_bonded, 1.0e-3, &[0.15, 0.0, 300.0], &mut s_soft, &mut out1, cx)
            .expect("softening step");
        // Step past complete failure (delta = 4.0e-4 m > delta_f=3e-4).
        cz1.propose(&s_soft, 1.0e-3, &[0.25, 0.0, 300.0], &mut s_failed, &mut out1, cx)
            .expect("failure step");
    });
    assert!(cz1.damage_at(&s_soft).unwrap() > 0.0 && cz1.damage_at(&s_soft).unwrap() < 1.0);
    assert!((cz1.damage_at(&s_failed).unwrap() - 1.0).abs() <= 1.0e-15);

    // 1-D conformance across all regimes.
    let in_el = [0.02, 0.0, 300.0];
    let in_on = [0.15, 0.0, 300.0];
    let in_un = [-0.05, 0.0, 305.0];
    let in_fa = [0.25, 0.0, 305.0];
    let in_co = [-0.50, 0.0, 310.0];
    let cases_1d = [
        Case {
            state: &s_bonded,
            stale: &s_soft,
            dt_s: 1.0e-3,
            inputs: &in_el, // elastic tension
        },
        Case {
            state: &s_bonded,
            stale: &s_failed,
            dt_s: 1.0e-3,
            inputs: &in_on, // crosses onset kink
        },
        Case {
            state: &s_soft,
            stale: &s_bonded,
            dt_s: 1.0e-3,
            inputs: &in_un, // elastic unloading from damaged state
        },
        Case {
            state: &s_soft,
            stale: &s_bonded,
            dt_s: 1.0e-3,
            inputs: &in_fa, // crosses complete-failure kink
        },
        Case {
            state: &s_failed,
            stale: &s_soft,
            dt_s: 1.0e-3,
            inputs: &in_co, // post-failure compressive reclosure
        },
    ];
    with_cx(3, |cx| {
        for (idx, case) in cases_1d.iter().enumerate() {
            check_component(&cz1, case, cx)
                .unwrap_or_else(|e| panic!("1-D CohesiveZone case {idx} conformance failed: {e:?}"));
            check_load_line(&cz1, case, &[0.0, 0.0, 0.0, 0.0], cx)
                .unwrap_or_else(|e| panic!("1-D CohesiveZone case {idx} load-line(0) failed: {e:?}"));
            check_load_line(&cz1, case, &[1.0e-5, 0.0, 0.0, 0.0], cx)
                .unwrap_or_else(|e| panic!("1-D CohesiveZone case {idx} load-line(c) failed: {e:?}"));
            check_zero_alloc_propose(&cz1, case, 2, 10, |f| allocations_of(f), cx)
                .unwrap_or_else(|e| panic!("1-D CohesiveZone case {idx} zero-alloc failed: {e:?}"));
        }
    });

    // 3-D mixed-mode conformance across opening, shear, softening, and compression.
    let s3_bonded = cz3.bonded_state();
    let mut s3_soft = s3_bonded;
    let mut out3 = [0.0; 9];
    with_cx(2, |cx| {
        cz3.propose(
            &s3_bonded,
            1.0e-3,
            &[0.10, 0.12, -0.04, 0.0, 0.0, 0.0, 300.0],
            &mut s3_soft,
            &mut out3,
            cx,
        )
        .expect("3-D softening step");
    });
    let in3_a = [0.02, 0.01, -0.01, 0.0, 0.0, 0.0, 300.0];
    let in3_b = [0.12, 0.15, -0.05, 0.0, 0.0, 0.0, 300.0];
    let in3_c = [-0.15, -0.05, 0.02, 0.0, 0.0, 0.0, 305.0];
    let cases_3d = [
        Case {
            state: &s3_bonded,
            stale: &s3_soft,
            dt_s: 1.0e-3,
            inputs: &in3_a,
        },
        Case {
            state: &s3_bonded,
            stale: &s3_soft,
            dt_s: 1.0e-3,
            inputs: &in3_b,
        },
        Case {
            state: &s3_soft,
            stale: &s3_bonded,
            dt_s: 1.0e-3,
            inputs: &in3_c,
        },
    ];
    with_cx(4, |cx| {
        for (idx, case) in cases_3d.iter().enumerate() {
            check_component(&cz3, case, cx)
                .unwrap_or_else(|e| panic!("3-D CohesiveZone case {idx} conformance failed: {e:?}"));
            check_zero_alloc_propose(&cz3, case, 2, 10, |f| allocations_of(f), cx)
                .unwrap_or_else(|e| panic!("3-D CohesiveZone case {idx} zero-alloc failed: {e:?}"));
        }
    });

    // State codec round-trip and invalid-state rejection.
    let mut words = Vec::new();
    assert!(cz1.encode_state(&s_soft, &mut words));
    assert_eq!(cz1.decode_state(&words), Some(s_soft));
    words[0] ^= 1;
    assert_eq!(cz1.decode_state(&words), None);
}

#[test]
fn cohesive_zone_fracture_heat_partition_and_3d_parity_on_system() {
    let law = make_bilinear_law();
    let area = 2.5e-4; // m^2 -> total fracture energy A * G_c = 0.375 J
    let expected_total_gc_j = area * law.fracture_energy_j_m2();

    // Test both beta = 1.0 (full thermal) and beta = 0.6 (partial thermal/nonthermal split).
    for heat_fraction in [1.0_f64, 0.6_f64] {
        // Schedule:
        // [0.0, 0.01): pull to 1.5e-4 m (softening, d in (0, 1))
        // [0.01, 0.02): unload to 0.5e-4 m (zero fracture heat!)
        // [0.02, 0.03): reload to 1.5e-4 m (zero fracture heat!)
        // [0.03, 0.05): pull to 4.5e-4 m (complete failure past 3.0e-4 m)
        // [0.05, 0.06): compress to -0.5e-4 m (reclosure, zero fracture heat!)
        let drive_wave = Waveform::held_table(vec![
            (0.0, 0.015),
            (0.01, -0.010),
            (0.02, 0.010),
            (0.03, 0.015),
            (0.05, -0.050),
            (0.06, 0.0),
        ])
        .expect("valid cohesive waveform");

        let cz = CohesiveZone::normal(law.clone(), area, heat_fraction, 1.0e-9).expect("valid CZ");
        let cap_j_k = 10.0;
        let t0_k = 300.0;

        let mut b = SystemBuilder::new();
        let drive = b
            .add_with_tangent("drive", FlowSource::new(drive_wave), SourceAccount::default())
            .unwrap();
        let zone = b.add_on_line("cz", cz.clone(), cz.bonded_state()).unwrap();
        let sink = b
            .add_with_tangent("sink", HeatCapacity::new(cap_j_k).unwrap(), t0_k)
            .unwrap();

        let p = |b: &SystemBuilder, node, name| b.port(node, name).unwrap();
        // Hold `a` at zero and drive `b` with FlowSource(+v): `b` receives `-v`,
        // so `flow_a - flow_b = +v`, opening the bond positively.
        let za = p(&b, zone, "a");
hold_zero(&mut b, za);
        b.bond(p(&b, drive, "p"), p(&b, zone, "b")).unwrap();
        let heat_port = p(&b, zone, "heat");
        b.common_effort(p(&b, sink, "heat"), &[heat_port]).unwrap();

        let mut system = b.seal().unwrap();
        system.guess(heat_port, &[t0_k]);

        let dt_s = 1.0e-3;
        let mut t_after_softening = t0_k;
        let mut t_after_unload_reload = t0_k;
        let mut t_after_failure = t0_k;
        with_cx(10, |cx| {
            for step in 1..=60 {
                let _ = system.step(dt_s, cx).expect("cohesive step");
                assert!(
                    system.ledger().energy_residual_j().abs() <= 1.0e-12,
                    "step {step} energy residual {}",
                    system.ledger().energy_residual_j()
                );
                let temp: f64 = *system.state(sink).unwrap();
                if step == 10 {
                    t_after_softening = temp;
                } else if step == 30 {
                    t_after_unload_reload = temp;
                } else if step == 50 {
                    t_after_failure = temp;
                }
            }
        });

        let final_temp: f64 = *system.state(sink).unwrap();
        let final_cz: CohesiveZoneState = *system.state(zone).unwrap();
        let final_src: SourceAccount = *system.state(drive).unwrap();

        // Elastic unloading/reloading and post-failure compression release ZERO heat.
        assert!(
            (t_after_unload_reload - t_after_softening).abs() <= 1.0e-14,
            "unload/reload must produce zero heat: delta_T = {}",
            t_after_unload_reload - t_after_softening
        );
        assert!(
            (final_temp - t_after_failure).abs() <= 1.0e-14,
            "post-failure compression must produce zero heat: delta_T = {}",
            final_temp - t_after_failure
        );

        // Complete failure reached, and exact fracture energy split verified.
        assert!((cz.damage_at(&final_cz).unwrap() - 1.0).abs() <= 1.0e-15);
        let thermal_heat_j = cap_j_k * (final_temp - t0_k);
        let ledger_dissipated_j = system.ledger().total_dissipated_j();
        let expected_heat_j = heat_fraction * expected_total_gc_j;
        let expected_nonthermal_j = (1.0 - heat_fraction) * expected_total_gc_j;
        assert!(
            (ledger_dissipated_j - expected_heat_j).abs() <= 1.0e-13 * expected_total_gc_j,
            "beta={heat_fraction}: ledger dissipated {ledger_dissipated_j} vs expected {expected_heat_j}"
        );
        assert!(
            (thermal_heat_j - expected_heat_j).abs() <= 1.0e-11 * expected_total_gc_j,
            "beta={heat_fraction}: heat {thermal_heat_j} vs expected {expected_heat_j}"
        );
        assert!(
            (final_cz.nonthermal_energy_j - expected_nonthermal_j).abs()
                <= 1.0e-12 * expected_total_gc_j,
            "beta={heat_fraction}: nonthermal {} vs expected {expected_nonthermal_j}",
            final_cz.nonthermal_energy_j
        );

        // First-law closure: mechanical work delivered by drive == elastic compression
        // energy + nonthermal surface energy + thermal rise.
        let drive_work_j = -final_src.energy_in_j;
        let cz_stored_j = cz.stored_energy_j(&final_cz).unwrap();
        assert!(
            (drive_work_j - (cz_stored_j + thermal_heat_j)).abs() <= 1.0e-12,
            "global balance defect: drive={drive_work_j}, cz_stored={cz_stored_j}, heat={thermal_heat_j}"
        );
        assert!(system.ledger().entropy_generated_j_per_k() > 0.0);
    }

    // 3-D mixed normal+shear parity against direct `BilinearCohesive::trial`.
    let cz3 = CohesiveZone::spatial(law.clone(), area, 0.8, 1.0e-9).expect("valid 3-D CZ");
    let path = [
        [3.0e-5, 2.0e-5, -1.0e-5],
        [9.0e-5, 8.0e-5, -3.0e-5],
        [6.0e-5, 4.0e-5, -1.0e-5],
        [2.2e-4, 2.0e-4, -8.0e-5],
        [-2.0e-5, 1.0e-4, 0.0],
    ];
    let mut point = law.bonded_point();
    let mut state = cz3.bonded_state();
    let mut out = [0.0; 9];
    let dt_s = 1.0e-3;
    with_cx(11, |cx| {
        for next_jump in path {
            let direct = point.trial(next_jump, 1.0e-9).expect("direct trial");
            let v = [
                (next_jump[0] - state.jump_m[0]) / dt_s,
                (next_jump[1] - state.jump_m[1]) / dt_s,
                (next_jump[2] - state.jump_m[2]) / dt_s,
            ];
            let mut next_state = state;
            cz3.propose(
                &state,
                dt_s,
                &[v[0], v[1], v[2], 0.0, 0.0, 0.0, 300.0],
                &mut next_state,
                &mut out,
                cx,
            )
            .expect("3-D propose");
            assert!((cz3.damage_at(&next_state).unwrap() - direct.point.damage()).abs() <= 1.0e-15);
            assert!(
                (next_state.dissipated_j_m2 - direct.point.dissipated_j_m2()).abs() <= 1.0e-12
            );
            let t_comp = cz3.traction_pa(&next_state).unwrap();
            for k in 0..3 {
                assert!((t_comp[k] - direct.traction_pa[k]).abs() <= 1.0e-6);
            }
            point = direct.point;
            state = next_state;
        }
    });

    // Dynamic Mass + Force + CohesiveZone + HeatCapacity coupled loop on System.
    let cz_dyn = CohesiveZone::normal(law.clone(), 1.0e-4, 1.0, 1.0e-9).expect("dynamic CZ");
    let mut b = SystemBuilder::new();
    let mass = b
        .add_with_tangent(
            "mass",
            Mass::new(0.25).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    // Peak bond force is sigma_c * area = 1e7 * 1e-4 = 1000 N; pull with 1500 N to break it.
    let pull = b
        .add_with_tangent(
            "pull",
            Force::new(Waveform::constant(1500.0).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let zone = b
        .add_on_line("zone", cz_dyn.clone(), cz_dyn.bonded_state())
        .unwrap();
    let sink = b
        .add_with_tangent("sink", HeatCapacity::new(50.0).unwrap(), 300.0)
        .unwrap();
    let p = |b: &SystemBuilder, node, name| b.port(node, name).unwrap();
    let za = p(&b, zone, "a");
hold_zero(&mut b, za);
    b.common_flow(
        p(&b, mass, "p"),
        &[p(&b, pull, "p"), p(&b, zone, "b")],
    )
    .unwrap();
    let h = p(&b, zone, "heat");
    b.common_effort(p(&b, sink, "heat"), &[h]).unwrap();
    let mut system = b.seal().unwrap();
    system.guess(h, &[300.0]);
    with_cx(12, |cx| {
        for _ in 0..150 {
            let _ = system.step(5.0e-6, cx).expect("dynamic cohesive step");
            assert!(system.ledger().energy_residual_j().abs() <= 1.0e-10);
        }
    });
    let st: CohesiveZoneState = *system.state(zone).unwrap();
    let t_end: f64 = *system.state(sink).unwrap();
    assert!(
        (cz_dyn.damage_at(&st).unwrap() - 1.0).abs() <= 1.0e-15,
        "1500 N dynamic pull must fracture 1000 N bond"
    );
    let dyn_heat_j = 50.0 * (t_end - 300.0);
    assert!(
        (dyn_heat_j - 1.0e-4 * law.fracture_energy_j_m2()).abs() <= 1.0e-9,
        "dynamic fracture heat {dyn_heat_j} vs A*G_c {}",
        1.0e-4 * law.fracture_energy_j_m2()
    );
}

#[test]
fn jkr_adhesion_conformance_zero_alloc_and_snap_hysteresis_loop() {
    let contact = make_jkr_contact();
    let jkr = JkrAdhesion::new(contact.clone());
    assert!(JkrAdhesion::STATE_CHARTER.is_some());

    let delta_s = contact.minimum_attached_indentation_m();
    let s_det = jkr.detached_state(-1.0e-6).unwrap();
    let s_att = jkr.attached_state(2.0e-6).unwrap();
    let s_near_spinodal = jkr.attached_state(0.5 * delta_s).unwrap();

    // Conformance across detached motion, snap-in, attached loading, tension, and snap-out.
    let jin_det = [2.0e-4, 0.0, 293.15];
    let jin_in = [2.5e-3, 0.0, 293.15];
    let jin_att = [1.0e-3, 0.0, 293.15];
    let jin_out = [-2.0e-3, 0.0, 293.15];
    let cases = [
        Case {
            state: &s_det,
            stale: &s_att,
            dt_s: 1.0e-3,
            inputs: &jin_det, // still detached
        },
        Case {
            state: &s_det,
            stale: &s_att,
            dt_s: 1.0e-3,
            inputs: &jin_in, // crosses delta=0 -> snap-in
        },
        Case {
            state: &s_att,
            stale: &s_det,
            dt_s: 1.0e-3,
            inputs: &jin_att, // attached compression
        },
        Case {
            state: &s_near_spinodal,
            stale: &s_det,
            dt_s: 1.0e-3,
            inputs: &jin_out, // crosses delta_s -> snap-out
        },
    ];
    with_cx(19, |cx| {
        for (idx, case) in cases.iter().enumerate() {
            check_component(&jkr, case, cx)
                .unwrap_or_else(|e| panic!("JkrAdhesion case {idx} conformance failed: {e:?}"));
            check_load_line(&jkr, case, &[0.0, 0.0, 0.0, 0.0], cx)
                .unwrap_or_else(|e| panic!("JkrAdhesion case {idx} load-line(0) failed: {e:?}"));
            check_load_line(&jkr, case, &[1.0e-3, 0.0, 0.0, 0.0], cx)
                .unwrap_or_else(|e| panic!("JkrAdhesion case {idx} load-line(c) failed: {e:?}"));
            check_zero_alloc_propose(&jkr, case, 2, 10, |f| allocations_of(f), cx)
                .unwrap_or_else(|e| panic!("JkrAdhesion case {idx} zero-alloc failed: {e:?}"));
        }
    });

    // State codec round-trip and tag/bounds checks.
    let mut words = Vec::new();
    assert!(jkr.encode_state(&s_att, &mut words));
    assert_eq!(jkr.decode_state(&words), Some(s_att));
    words[0] ^= 1;
    assert_eq!(jkr.decode_state(&words), None);

    // Closed approach -> compress -> retract -> snap-out hysteresis loop on System.
    // Start detached at delta = -1.5e-6 m:
    //   [0.0, 0.04): advance at +1.5e-4 m/s -> delta = +4.5e-6 m (snaps in at t = 0.01 s)
    //   [0.04, 0.08): retract at -1.5e-4 m/s -> delta = -1.5e-6 m (passes pull-off, snaps out at delta_s)
    let v = 1.5e-4;
    let drive_wave = Waveform::held_table(vec![(0.0, v), (0.04, -v), (0.08, 0.0)]).unwrap();
    let cap_j_k = 1.0e-3;
    let t0_k = 293.15;

    let mut b = SystemBuilder::new();
    let drive = b
        .add_with_tangent("drive", FlowSource::new(drive_wave), SourceAccount::default())
        .unwrap();
    let adh = b
        .add_on_line("jkr", jkr.clone(), jkr.detached_state(-1.5e-6).unwrap())
        .unwrap();
    let sink = b
        .add_with_tangent("sink", HeatCapacity::new(cap_j_k).unwrap(), t0_k)
        .unwrap();
    let p = |b: &SystemBuilder, node, name| b.port(node, name).unwrap();
    let aa = p(&b, adh, "a");
    hold_zero(&mut b, aa);
    b.bond(p(&b, drive, "p"), p(&b, adh, "b")).unwrap();
    let h = p(&b, adh, "heat");
    b.common_effort(p(&b, sink, "heat"), &[h]).unwrap();

    let mut system = b.seal().unwrap();
    system.guess(h, &[t0_k]);

    let dt_s = 2.0e-4; // delta step = 3e-8 m (~1/20 of |delta_s|)
    let mut min_force_n = f64::INFINITY;
    let mut snap_in_heat_j = 0.0;
    let mut snap_out_heat_j = 0.0;
    let mut prev_branch = JkrBranch::Detached;
    let mut prev_temp = t0_k;

    with_cx(20, |cx| {
        for _ in 0..400 {
            let _ = system.step(dt_s, cx).expect("JKR hysteresis step");
            assert!(
                system.ledger().energy_residual_j().abs() <= 1.0e-15,
                "JKR step energy residual {}",
                system.ledger().energy_residual_j()
            );
            let st: JkrAdhesionState = *system.state(adh).unwrap();
            let temp: f64 = *system.state(sink).unwrap();
            let d_heat = cap_j_k * (temp - prev_temp);
            if st.reaction_n < min_force_n {
                min_force_n = st.reaction_n;
            }
            match (prev_branch, st.contact.branch()) {
                (JkrBranch::Detached, JkrBranch::Attached) => snap_in_heat_j += d_heat,
                (JkrBranch::Attached, JkrBranch::Detached) => snap_out_heat_j += d_heat,
                _ => {
                    assert!(
                        d_heat.abs() <= 1.0e-18,
                        "smooth JKR step must deposit zero heat, got {d_heat}"
                    );
                }
            }
            prev_branch = st.contact.branch();
            prev_temp = temp;
        }
    });

    let final_st: JkrAdhesionState = *system.state(adh).unwrap();
    let final_src: SourceAccount = *system.state(drive).unwrap();
    let final_temp: f64 = *system.state(sink).unwrap();

    // Returned to detached start position.
    assert_eq!(final_st.contact.branch(), JkrBranch::Detached);
    assert!((final_st.contact.indentation_m() - (-1.5e-6)).abs() <= 1.0e-14);

    // Closed-form JKR analytical oracle checks:
    let w = contact.normal_state().adhesion_energy_j_per_m2();
    let r = contact.effective_radius_m();
    let expected_pull_off_n = -1.5 * PI * w * r;
    assert!(
        (min_force_n - expected_pull_off_n).abs() <= 1.0e-3 * expected_pull_off_n.abs(),
        "minimum tensile force {min_force_n} vs analytical -3/2 pi W R = {expected_pull_off_n}"
    );
    assert!(
        (contact.spinodal_pull_off_n() - (-5.0 / 6.0 * PI * w * r)).abs() <= 1.0e-15,
        "spinodal force formula"
    );

    let expected_snap_in_j = -contact.evaluate_attached(0.0).unwrap().reversible_energy_j;
    let expected_snap_out_j = 2.4 * contact.energy_scale_j();
    let expected_loop_j = expected_snap_in_j + expected_snap_out_j;

    // Temperature subtraction `cap * (T_after - T_before)` around 293.15 K has
    // 1-ULP quantization `cap * 293.15 * f64::EPSILON ~= 5.7e-17 J`; check both
    // the exact double-double ledger dissipation (<= 1e-13 rel) and the
    // temperature-derived heat rise (<= 1e-15 J, i.e., ~1e-8 rel of 2.5 nJ).
    let ledger_dissipated_j = system.ledger().total_dissipated_j();
    assert!(
        (ledger_dissipated_j - expected_loop_j).abs() <= 1.0e-13 * expected_loop_j,
        "ledger hysteresis {ledger_dissipated_j} vs expected {expected_loop_j}"
    );
    assert!(
        (snap_in_heat_j - expected_snap_in_j).abs() <= 1.0e-15,
        "snap-in heat {snap_in_heat_j} vs expected {expected_snap_in_j}"
    );
    assert!(
        (snap_out_heat_j - expected_snap_out_j).abs() <= 1.0e-15,
        "snap-out heat {snap_out_heat_j} vs expected {expected_snap_out_j}"
    );

    let total_heat_j = cap_j_k * (final_temp - t0_k);
    let total_work_j = -final_src.energy_in_j;
    assert!(
        (total_heat_j - expected_loop_j).abs() <= 1.0e-15,
        "thermal rise {total_heat_j} vs snap hysteresis {expected_loop_j}"
    );
    assert!(
        (total_work_j - expected_loop_j).abs() <= 1.0e-13 * expected_loop_j,
        "mechanical loop work {total_work_j} vs expected hysteresis {expected_loop_j}"
    );
    assert!(system.ledger().entropy_generated_j_per_k() > 0.0);
}

#[test]
fn adhesive_jkr_loaded_slider_and_tribothermal_inelastic_impact_composition() {
    // -------------------------------------------------------------------------
    // Composition A: JkrAdhesion.repulsive_n -> Slider::loaded_by_signal +
    // shared HeatCapacity (replaces fs-couple/src/friction_heat/adhesive/snap/*).
    // -------------------------------------------------------------------------
    let contact = make_jkr_contact();
    let jkr = JkrAdhesion::new(contact.clone());
    // Approach from detached (-4e-7 m) across delta=0 (snap-in) up to +6e-7 m,
    // then retract into negative tensile indentation (still attached, net force < 0
    // yet repulsive_n > 0!) and finally past delta_s (snap-out to detached).
    let normal_wave = Waveform::held_table(vec![
        (0.0, 2.0e-4),   // 0..0.005s: -4e-7 -> +6e-7 (snaps in at t=0.002s)
        (0.005, -2.0e-4), // 0.005..0.015s: +6e-7 -> -1.4e-6 (tensile & snap-out)
        (0.015, 0.0),
    ])
    .unwrap();
    let slider_mass_kg = 5.0e-4;
    let v0_t = 0.05; // m/s tangential slide
    let cap_j_k = 1.0;
    let t0_k = 300.0;

    let mut b = SystemBuilder::new();
    let drive = b
        .add_with_tangent(
            "normal_drive",
            FlowSource::new(normal_wave),
            SourceAccount::default(),
        )
        .unwrap();
    let adh = b
        .add_on_line("jkr", jkr.clone(), jkr.detached_state(-4.0e-7).unwrap())
        .unwrap();
    let body_t = b
        .add_with_tangent(
            "body_t",
            Mass::new(slider_mass_kg).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: v0_t,
            },
        )
        .unwrap();
    let friction = b
        .add_on_line(
            "slider",
            Slider::loaded_by_signal(0.4, 0.3).unwrap(),
            Slip::sliding(-v0_t),
        )
        .unwrap();
    let sink = b
        .add_with_tangent("sink", HeatCapacity::new(cap_j_k).unwrap(), t0_k)
        .unwrap();

    let p = |b: &SystemBuilder, node, name| b.port(node, name).unwrap();
    let aa = p(&b, adh, "a");
    hold_zero(&mut b, aa);
    b.bond(p(&b, drive, "p"), p(&b, adh, "b")).unwrap();
    let fb = p(&b, friction, "b");
    hold_zero(&mut b, fb);
    b.bond(p(&b, friction, "a"), p(&b, body_t, "p")).unwrap();
    b.signal(p(&b, adh, "repulsive_n"), p(&b, friction, "normal_n"))
        .unwrap();
    let h_jkr = p(&b, adh, "heat");
    let h_fric = p(&b, friction, "heat");
    b.common_effort(p(&b, sink, "heat"), &[h_jkr, h_fric])
        .unwrap();

    let mut system = b.seal().unwrap();
    system.guess(h_jkr, &[t0_k]);
    system.guess(h_fric, &[t0_k]);
    system.set_config(SolveConfig {
        absolute_tolerance: 1.0e-14,
        ..SolveConfig::default()
    });

    let dt_s = 1.0e-4;
    let mut v_before_snap_in = v0_t;
    let mut dv_during_tensile_adhesion = 0.0;
    let mut v_at_snap_out = v0_t;
    let mut snapped_out = false;
    let mut prev_v = v0_t;

    with_cx(30, |cx| {
        for step in 1..=160 {
            let _ = system.step(dt_s, cx).expect("adhesive slider step");
            assert!(
                system.ledger().energy_residual_j().abs() <= 1.0e-12,
                "adhesive slider step {step} residual {}",
                system.ledger().energy_residual_j()
            );
            let m: Motion = *system.state(body_t).unwrap();
            let st: JkrAdhesionState = *system.state(adh).unwrap();
            if step == 15 {
                // Still detached at t = 0.0015 s (delta = -1e-7 m < 0)
                assert_eq!(st.contact.branch(), JkrBranch::Detached);
                v_before_snap_in = m.velocity_m_s;
            }
            if st.contact.branch() == JkrBranch::Attached && st.reaction_n < 0.0 {
                // Attached under NET TENSILE load: repulsive_n > 0 still produces friction!
                dv_during_tensile_adhesion += prev_v - m.velocity_m_s;
            }
            if step > 50 && !snapped_out && st.contact.branch() == JkrBranch::Detached {
                snapped_out = true;
                v_at_snap_out = m.velocity_m_s;
            }
            prev_v = m.velocity_m_s;
        }
    });

    let final_m: Motion = *system.state(body_t).unwrap();
    let final_src: SourceAccount = *system.state(drive).unwrap();
    let final_temp: f64 = *system.state(sink).unwrap();

    // 1. Detached coasting -> zero deceleration before snap-in.
    assert!(
        (v_before_snap_in - v0_t).abs() <= 1.0e-15,
        "detached body must coast freely: {v_before_snap_in} vs {v0_t}"
    );
    // 2. Adhesive friction persisted under negative (tensile) net normal load!
    assert!(
        dv_during_tensile_adhesion > 1.0e-5,
        "adhesive friction must decelerate mass even under tensile net normal load, dv={dv_during_tensile_adhesion}"
    );
    // 3. After snap-out, body coasts freely again.
    assert!(snapped_out, "contact must snap out on retraction");
    assert!(
        (final_m.velocity_m_s - v_at_snap_out).abs() <= 1.0e-14,
        "post-snap-out body must coast freely: {} vs {v_at_snap_out}",
        final_m.velocity_m_s
    );
    // 4. Exact global energy closure (normal drive + tangential KE loss == snap heat + friction heat).
    let ke_loss_j = 0.5 * slider_mass_kg * (v0_t * v0_t - final_m.velocity_m_s * final_m.velocity_m_s);
    let normal_work_j = -final_src.energy_in_j;
    let total_heat_j = cap_j_k * (final_temp - t0_k);
    assert!(
        (total_heat_j - (ke_loss_j + normal_work_j)).abs() <= 1.0e-12,
        "adhesive friction energy mismatch: heat={total_heat_j}, ke_loss={ke_loss_j}, normal_work={normal_work_j}"
    );
    assert!(system.ledger().entropy_generated_j_per_k() > 0.0);

    // -------------------------------------------------------------------------
    // Composition B: Oblique Hunt--Crossley inelastic impact + Coulomb friction
    // + dual-body conductive thermal sharing (replaces inelastic_impact +
    // legacy/tribothermal).
    // -------------------------------------------------------------------------
    let mass_kg = 0.5;
    let vn0 = 0.6; // approaching obstacle (positive closure rate)
    let vt0 = 0.8; // tangential velocity
    let gap_m = 2.0e-4;
    let obstacle = Obstacle::new(
        vec![-1.0],
        1,
        1,
        vec![gap_m],
        vec![1.0],
        2.0e7, // Hertz stiffness N/m^1.5
        1.5,
        "inelastic-floor".into(),
    )
    .expect("valid obstacle")
    .with_internal_loss(0.35) // Hunt-Crossley internal loss coefficient [s/m]
    .expect("valid Hunt-Crossley loss");
    let solve = ContactSolve {
        max_iterations: 100,
        maximum_force_n: 1.0e6,
        maximum_penetration_m: 5.0e-3,
        force_absolute_tolerance_n: 1.0e-9,
        force_relative_tolerance: 1.0e-12,
    };
    let impact = ContactInterface::new(obstacle, solve)
        .unwrap()
        .publishing_reaction()
        .unwrap();

    let c1 = 20.0;
    let c2 = 30.0;
    let t_init = 300.0;

    let mut b2 = SystemBuilder::new();
    let body_n = b2
        .add_with_tangent(
            "body_n",
            Mass::new(mass_kg).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: vn0,
            },
        )
        .unwrap();
    let body_t2 = b2
        .add_with_tangent(
            "body_t",
            Mass::new(mass_kg).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: vt0,
            },
        )
        .unwrap();
    let wall = b2
        .add_on_line("wall", impact, ContactState::at(0.0))
        .unwrap();
    let slide = b2
        .add_on_line(
            "slide",
            Slider::loaded_by_signal(0.35, 0.30).unwrap(),
            Slip::sliding(-vt0),
        )
        .unwrap();
    let thermal_1 = b2
        .add_with_tangent("thermal_1", HeatCapacity::new(c1).unwrap(), t_init)
        .unwrap();
    let thermal_2 = b2
        .add_with_tangent("thermal_2", HeatCapacity::new(c2).unwrap(), t_init)
        .unwrap();
    let bridge = b2
        .add_with_tangent("bridge", Conductance::new(5.0).unwrap(), ())
        .unwrap();

    let p2 = |b: &SystemBuilder, node, name| b.port(node, name).unwrap();
    // Normal impact: `body_n` drives `wall.b` so closure grows at `+vn`
    // (`wall.a` held at 0, `wall.b` receives `-vn` => `flow_a - flow_b = +vn`).
    let wa = p2(&b2, wall, "a");
    hold_zero(&mut b2, wa);
    b2.bond(p2(&b2, wall, "b"), p2(&b2, body_n, "p")).unwrap();
    // Tangential friction loaded live by `wall.reaction_n`.
    let sb = p2(&b2, slide, "b");
    hold_zero(&mut b2, sb);
    b2.bond(p2(&b2, slide, "a"), p2(&b2, body_t2, "p")).unwrap();
    b2.signal(p2(&b2, wall, "reaction_n"), p2(&b2, slide, "normal_n"))
        .unwrap();
    // Thermal network: impact + friction heat enter `thermal_1`, conducting into `thermal_2`.
    let hw = p2(&b2, wall, "heat");
    let hs = p2(&b2, slide, "heat");
    let hba = p2(&b2, bridge, "a");
    let hbb = p2(&b2, bridge, "b");
    b2.common_effort(p2(&b2, thermal_1, "heat"), &[hw, hs, hba])
        .unwrap();
    b2.common_effort(p2(&b2, thermal_2, "heat"), &[hbb])
        .unwrap();

    let mut sys2 = b2.seal().unwrap();
    sys2.guess(hw, &[t_init]);
    sys2.guess(hs, &[t_init]);
    sys2.guess(hba, &[t_init]);
    sys2.guess(hbb, &[t_init]);
    sys2.set_config(SolveConfig {
        absolute_tolerance: 1.0e-14,
        ..SolveConfig::default()
    });

    let dt2 = 2.0e-5;
    let mut peak_reaction_n = 0.0_f64;
    let mut t_free_flight = t_init;
    with_cx(31, |cx| {
        for step in 1..=350 {
            let _ = sys2.step(dt2, cx).expect("oblique inelastic impact step");
            assert!(
                sys2.ledger().energy_residual_j().abs() <= 1.0e-11,
                "oblique impact step {step} residual {}",
                sys2.ledger().energy_residual_j()
            );
            let st: ContactState = *sys2.state(wall).unwrap();
            peak_reaction_n = peak_reaction_n.max(st.reaction_n);
            if step == 10 {
                // Still crossing the 0.2 mm gap at 0.6 m/s (t = 0.2 ms < 0.333 ms).
                assert_eq!(st.reaction_n, 0.0);
                t_free_flight = *sys2.state(thermal_1).unwrap();
            }
        }
    });

    let mn: Motion = *sys2.state(body_n).unwrap();
    let mt: Motion = *sys2.state(body_t2).unwrap();
    let wc: ContactState = *sys2.state(wall).unwrap();
    let t1_end: f64 = *sys2.state(thermal_1).unwrap();
    let t2_end: f64 = *sys2.state(thermal_2).unwrap();

    // Free flight produced zero heat; impact rebounded inelastically and decelerated tangential slip.
    assert!((t_free_flight - t_init).abs() <= 1.0e-15);
    assert!(peak_reaction_n > 10.0, "impact must generate large normal reaction");
    assert!(
        mn.velocity_m_s < 0.0 && mn.velocity_m_s.abs() < vn0,
        "Hunt-Crossley rebound must reverse and lose normal speed: vn_end = {}",
        mn.velocity_m_s
    );
    assert!(
        wc.closure_m < gap_m,
        "body must have separated after rebound: closure = {}",
        wc.closure_m
    );
    assert!(
        mt.velocity_m_s < vt0,
        "impact-loaded friction must decelerate tangential velocity: {} vs {vt0}",
        mt.velocity_m_s
    );
    assert!(
        t1_end > t2_end && t2_end > t_init,
        "heat must enter thermal_1 and conduct into thermal_2: t1={t1_end}, t2={t2_end}"
    );

    // Exact global first-law conservation across normal KE, tangential KE, and both thermal bodies.
    let e_init = 0.5 * mass_kg * (vn0 * vn0 + vt0 * vt0);
    let e_final_mech = 0.5 * mass_kg * (mn.velocity_m_s * mn.velocity_m_s + mt.velocity_m_s * mt.velocity_m_s);
    let heat_total_j = c1 * (t1_end - t_init) + c2 * (t2_end - t_init);
    assert!(
        ((e_init - e_final_mech) - heat_total_j).abs() <= 1.0e-11,
        "oblique impact first-law defect: lost_ke={}, heat={heat_total_j}",
        e_init - e_final_mech
    );
    assert!(sys2.ledger().entropy_generated_j_per_k() > 0.0);
}
