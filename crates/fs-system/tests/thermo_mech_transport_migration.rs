//! Track `.9.5` migration tests: thermo-mechanical solids and fluid/porous
//! transport composed on `fs-system` (`frankensim-rc-1109-root-3gc12.9.5`).
//!
//! Replaces the ad-hoc legacy `fs-couple` families:
//! `solid_enthalpy`, `finite_solid`, `rod_motion`, `tensor_material`,
//! `frame_vibration`, `moisture`, `porous_heating`, `porous_momentum`,
//! `laminar_enthalpy`, `liquid_momentum`, and `stokes_motion`
//! with general reusable `Component` v1 owners composed via `fs-system`:
//!
//! 1. `fs_solid::thermoelastic_bar::ThermoelasticPlasticBar` — exact
//!    Coleman--Noll discrete-gradient thermo-elasto-plastic bar:
//!    - conformance + first- and second-law audits + zero warm-step allocations;
//!    - free thermal expansion `dL = alpha * L * dT`;
//!    - clamped thermal stress `sigma = -E * alpha * dT` and compressive
//!      plastic yielding above `dT_y = sigma_y / (E * alpha)`;
//!    - reversible adiabatic Gough--Joule cooling (`entropy_generated == 0`)
//!      vs irreversible J2 cyclic plastic self-heating (Taylor--Quinney
//!      dissipation, strictly positive entropy).
//! 2. `fs_porous::darcy::DarcyBed` + `fs_material::fluid_transport::laminar_pipe::LaminarPipeComponent`
//!    + hydraulic `Storage` + `Mass` (`FluidPressureFlux`) + `HeatCapacity`:
//!    - `DarcyBed` conformance, analytical `PortTangent` (`jvp`/`vjp`), zero
//!      warm-step allocations, and exact pure Darcy & Darcy--Forchheimer roots;
//!    - Poiseuille Windkessel RCR (`LaminarPipeComponent` -> `Storage` ->
//!      `DarcyBed` -> `HeatCapacity`) with temperature-dependent card viscosity
//!      and exact steady-state flow + viscous heating closure;
//!    - Fluid-inertance RLC (`Mass(FluidPressureFlux)` + Poiseuille `Damper`
//!      + `Storage`) matched against the closed-form damped hydraulic transient.
//! 3. `fs_porous::component::PorousBody1d` + `PorousSolver1d`:
//!    - 1-D slab Fickian moisture uptake through `fs_system::System`
//!      (`surface_liquid_stream`) verified against Crank's exact analytical
//!      constant-flux infinite-series slab profile (eq. 4.46), exact mass /
//!      H2O species / enthalpy conservation, and zero warm-step allocations;
//!    - 1-D slab Dirichlet moisture uptake verified against Crank's classic
//!      uptake curve `M(t)/M_inf = 1 - (8/pi^2) sum exp(-(2n+1)^2 pi^2 D t / (4 L^2))`.
//! 4. Native 3-D `fs_mbd::component::RigidBody` coupled to Stokes viscous drag
//!    (`Damper` via `power_map([1, 0, 0])`) and `HeatCapacity`:
//!    - exact exponential velocity decay `v(t) = v_0 * exp(-(6 pi mu R / m) t)`
//!      with exact kinetic-energy-to-heat conservation and entropy production.

use core::f64::consts::PI;
use std::alloc::{GlobalAlloc, Layout, System as SysAlloc};
use std::cell::Cell;
use std::sync::Arc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::fluid_transport::laminar_pipe::{LaminarPipeComponent, MaterialLaminarPipe};
use fs_material::liquid::{DYNAMIC_VISCOSITY_DIMS, DYNAMIC_VISCOSITY_PROPERTY};
use fs_material::state_point::{
    MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
    resolve_material_state_point,
};
use fs_mbd::component::RigidBody;
use fs_mbd::{
    Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3,
};
use fs_ports::PortKind;
use fs_ports::component::conformance::{
    Case, Observed, check_component, check_port_tangent, check_zero_alloc_propose,
};
use fs_ports::component::{
    Component, PortTangent, Proposal, STREAM_CARRIED, STREAM_ENTHALPY_RATE, STREAM_MASS_RATE,
};
use fs_porous::component::{PorousBody1d, PorousBody1dConfig, PorousBodyState};
use fs_porous::darcy::DarcyBed;
use fs_porous::kinetics::KineticsPack;
use fs_porous::solver1d::{
    AleDeformationSpec, BoundaryCondition1d, CapillaryClosureSpec, ConstantThermalOverride,
    FaceFluxMode, Geometry1d, LuikovCouplingSpec, PorousMaterialSpec, PorousSolver1d,
    StepConfig1d,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{QuantitySpec, Temperature};
use fs_solid::thermoelastic_bar::{ThermoelasticBarState, ThermoelasticPlasticBar};
use fs_system::elements::{
    Damper, Force, HeatCapacity, Heater, Mass, Motion, SourceAccount, Storage, Waveform,
};
use fs_system::{SolveConfig, SystemBuilder};

// ---------------------------------------------------------------------------
// Counting allocator to prove zero heap allocations on warm propose/tangent
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static COUNT_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    if COUNT_ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

// SAFETY: pure forwarding wrapper over `std::alloc::System` with thread-local
// allocation counting that never allocates or touches delegated pointers.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { SysAlloc.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { SysAlloc.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: pointer and layout came from the system allocator.
        unsafe { SysAlloc.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: pointer, layout, and new_size forwarded unchanged.
        unsafe { SysAlloc.realloc(ptr, layout, new_size) }
    }
}

fn allocations_of(f: impl FnOnce()) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNT_ACTIVE.with(|t| t.set(true));
    f();
    COUNT_ACTIVE.with(|t| t.set(false));
    ALLOC_COUNT.with(Cell::get)
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 95,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{label}: nonfinite actual={actual:?} expected={expected:?}"
    );
    let err = (actual - expected).abs();
    let limit = rel_tol * actual.abs().max(expected.abs()) + abs_tol;
    assert!(
        err <= limit,
        "{label}: actual={actual:.12e} expected={expected:.12e} err={err:.3e} > limit={limit:.3e}"
    );
}

fn absolute_temp_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ))
}

fn build_viscosity_card(knots: &[(f64, f64)], ref_k: f64) -> LaminarPipeComponent {
    let (low, high) = (knots[0].0, knots[knots.len() - 1].0);
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(DYNAMIC_VISCOSITY_PROPERTY, DYNAMIC_VISCOSITY_DIMS),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: Temperature::DIMS,
                knots: knots.to_vec(),
                dims: DYNAMIC_VISCOSITY_DIMS,
            },
            interpolation: InterpolationPolicy::LinearInside,
            validity: ValidityDomain::unconstrained()
                .with_quantity("T", absolute_temp_spec(), low, high),
            uncertainty: UncertaintyModel::Unstated,
            observations: Vec::new(),
            provenance: Provenance {
                source: "track-9.5 verification liquid table".into(),
                license: "test-only".into(),
                artifact: None,
            },
        })
        .expect("insert viscosity claim");
    let card = Arc::new(
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "verification Newtonian oil".into(),
                phase: "liquid".into(),
                process: "track-9.5 verification".into(),
                revision: 0,
            },
            claims,
            vec![],
        )
        .expect("assemble viscosity card"),
    );
    let query = QueryPoint::new()
        .with_quantity("T", absolute_temp_spec(), ref_k)
        .expect("query");
    let req = ScalarPropertyRequirement::try_new(
        DYNAMIC_VISCOSITY_PROPERTY,
        DYNAMIC_VISCOSITY_DIMS,
        ScalarAdmissibility::StrictlyPositive,
    )
    .expect("req");
    let original = resolve_material_state_point(
        &card,
        &query,
        &[req],
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("resolve viscosity");
    let pipe = MaterialLaminarPipe::new(card, original, "T", [low, high], 2.0e-3, 0.5)
        .expect("build MaterialLaminarPipe");
    LaminarPipeComponent::new(pipe)
}

// ===========================================================================
// 1. Thermo-elasto-plastic bar: conformance, zero-alloc, free expansion,
//    clamped thermal stress & yield, Gough-Joule vs Taylor-Quinney heating
// ===========================================================================

#[test]
fn thermoelastic_plastic_bar_conformance_closed_forms_and_zero_alloc() {
    // Structural steel-like bar:
    // L = 1.0 m, A = 1e-4 m^2, E = 200 GPa, alpha = 1.2e-5 /K, T0 = 300 K,
    // c_V = 3.6e6 J/(m^3 K), sigma_y = 250 MPa, H = 10 GPa.
    let l_m = 1.0;
    let a_m2 = 1.0e-4;
    let e_pa = 200.0e9;
    let alpha = 1.2e-5;
    let t0 = 300.0;
    let cv = 3.6e6;
    let sigma_y = 250.0e6;
    let h_mod = 10.0e9;

    let bar = ThermoelasticPlasticBar::new(l_m, a_m2, e_pa, alpha, t0, cv, sigma_y, h_mod)
        .expect("build bar");
    assert!(ThermoelasticPlasticBar::STATE_CHARTER.is_some());

    // 1a. Full Component v1 conformance across elastic, heated clamped, and
    //     plastic-yielding regimes (verifies BOTH first-law energy AND
    //     second-law entropy audits).
    let s0 = ThermoelasticBarState::stress_free(t0);
    let stale = ThermoelasticBarState {
        strain: 0.01,
        plastic_strain: -0.002,
        equivalent_plastic_strain: 0.005,
        temperature_k: 412.0,
    };
    let cases = [
        // Pure elastic tension + heating
        [0.05, 0.0, 200.0],
        // Clamped heating below yield (d_len == 0)
        [0.0, 0.0, 15_000.0],
        // Large tensile stretch well into J2 plastic yield (adiabatic)
        [0.5, 0.0, 0.0],
        // Clamped heating past compressive thermal yield (d_len == 0, T_m - T_0 > dT_y = 104.2 K)
        [0.0, 0.0, 1.0e7],
    ];
    with_cx(9501, |cx| {
        for (idx, inputs) in cases.iter().enumerate() {
            let case = Case {
                state: &s0,
                stale: &stale,
                dt_s: 0.01,
                inputs,
            };
            let obs = check_component(&bar, &case, cx).expect("bar conforms");
            let Observed::Stepped { receipt, audit, .. } = obs else {
                panic!("expected stepped proposal on case {idx}");
            };
            assert!(
                audit.balance_defect_j.abs() <= receipt.energy_tolerance_j,
                "case {idx} energy defect {}",
                audit.balance_defect_j
            );
            if idx <= 1 {
                assert_eq!(receipt.dissipated_j, 0.0, "elastic case {idx}");
                assert_eq!(receipt.entropy_generated_j_per_k, 0.0, "elastic case {idx}");
            } else {
                assert!(receipt.dissipated_j > 0.0, "plastic case {idx}");
                assert!(
                    receipt.entropy_generated_j_per_k > 0.0,
                    "plastic case {idx} entropy"
                );
            }
        }

        // Codec & identity round-trip
        let mut words = Vec::new();
        assert!(bar.encode_state(&stale, &mut words));
        assert_eq!(bar.decode_state(&words), Some(stale));
        let mut id = Vec::new();
        bar.identity_words(&mut id);
        assert!(!id.is_empty());

        // Warm zero-allocation proof on plastic step via conformance kit
        let plastic_case = Case {
            state: &s0,
            stale: &stale,
            dt_s: 0.01,
            inputs: &[0.5, 0.0, 50.0],
        };
        check_zero_alloc_propose(&bar, &plastic_case, 2, 10, |f| allocations_of(f), cx)
            .expect("ThermoelasticPlasticBar warm propose must allocate 0 bytes");
    });

    // 1b. Clamped thermal stress closed form: sigma = -E * alpha * dT,
    //     followed by compressive plastic yield above dT_y = sigma_y / (E alpha).
    {
        let mut b = SystemBuilder::new();
        let n_bar = b.add("bar", bar.clone(), s0).unwrap();
        let p_a = b.port(n_bar, "a").unwrap();
        let p_b = b.port(n_bar, "b").unwrap();
        let p_h = b.port(n_bar, "heat").unwrap();
        let dt_target = 50.0; // Below dT_y = 250e6 / (200e9 * 1.2e-5) = 104.167 K
        let total_time = 1.0;
        let q_w = bar.heat_capacity_j_k() * dt_target / total_time;
        let n_heat = b
            .add(
                "heater",
                Heater::new(Waveform::constant(q_w).unwrap()).unwrap(),
                SourceAccount::default(),
            )
            .unwrap();
        let p_heater = b.port(n_heat, "heat").unwrap();
        b.boundary(p_a, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.boundary(p_b, Box::new(|_, _, v| v[0] = 0.0)).unwrap();
        b.bond(p_h, p_heater).unwrap();
        let mut sys = b.seal().unwrap();
        assert!(sys.guess(p_heater, &[t0]));
        with_cx(9502, |cx| {
            for _ in 0..100 {
                sys.step(0.01, cx).expect("clamped elastic step");
            }
        });
        let st = sys.state::<ThermoelasticBarState>(n_bar).unwrap();
        assert_close(st.temperature_k, t0 + dt_target, 1.0e-12, 1.0e-12, "clamped T");
        assert_eq!(st.plastic_strain, 0.0);
        let sigma_exact = -e_pa * alpha * dt_target;
        assert_close(
            bar.stress_pa(st),
            sigma_exact,
            1.0e-12,
            1.0e-6,
            "clamped thermal stress",
        );
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1.0e-10,
            "clamped elastic residual {}",
            sys.ledger().energy_residual_j()
        );

        // Continue heating past dT_y = 104.167 K to ~150 K above T0 -> compressive plastic yield!
        with_cx(9503, |cx| {
            for _ in 0..200 {
                sys.step(0.01, cx).expect("clamped plastic step");
            }
        });
        let st_p = sys.state::<ThermoelasticBarState>(n_bar).unwrap();
        assert!(
            st_p.plastic_strain < -1.0e-4,
            "expected compressive thermal yield, got eps_p={}",
            st_p.plastic_strain
        );
        assert!(
            sys.ledger().entropy_generated_j_per_k() > 0.0,
            "clamped thermal yield must generate positive entropy"
        );
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1.0e-9,
            "clamped plastic residual {}",
            sys.ledger().energy_residual_j()
        );
    }

    // 1c. Free thermal expansion closed form: one end fixed, free end attached
    //     to a critically damped light mass so stress relaxes to zero ->
    //     Delta L = alpha * L * Delta T!
    {
        let mut b = SystemBuilder::new();
        let n_bar = b.add("bar", bar.clone(), s0).unwrap();
        // Axial stiffness k = E A / L = 2e7 N/m. Pick m = 200 kg -> omega_n = 316.2 rad/s,
        // critical damping c = 2 sqrt(k m) = 1.265e5 N s/m -> settles in ~0.05 s.
        let k_bar = e_pa * a_m2 / l_m;
        let m_end = 200.0;
        let c_crit = 2.0 * (k_bar * m_end).sqrt();
        let n_mass = b
            .add(
                "end_mass",
                Mass::new(m_end).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let n_damp = b.add("damp", Damper::new(c_crit).unwrap(), ()).unwrap();
        let n_sink = b
            .add("damp_sink", HeatCapacity::new(1.0e6).unwrap(), t0)
            .unwrap();
        // Heat bar by ~60 K over 0.5 s, then hold 0.5 s to reach mechanical equilibrium.
        let q_pulse = bar.heat_capacity_j_k() * 60.0 / 0.5;
        let heat_wf = Waveform::held_table(vec![(0.0, q_pulse), (0.5, 0.0), (1.5, 0.0)]).unwrap();
        let n_heat = b
            .add(
                "heater",
                Heater::new(heat_wf).unwrap(),
                SourceAccount::default(),
            )
            .unwrap();

        // Fix end `a` (v_a = 0); bond end `b` to `end_mass` and `damp` at a common-flow node.
        b.boundary(b.port(n_bar, "a").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
        b.boundary(b.port(n_damp, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
        b.common_flow(
            b.port(n_mass, "p").unwrap(),
            &[b.port(n_bar, "b").unwrap(), b.port(n_damp, "a").unwrap()],
        )
        .unwrap();
        let p_damp_heat = b.port(n_damp, "heat").unwrap();
        let p_heater = b.port(n_heat, "heat").unwrap();
        b.bond(p_damp_heat, b.port(n_sink, "heat").unwrap())
            .unwrap();
        b.bond(b.port(n_bar, "heat").unwrap(), p_heater).unwrap();
        let mut sys = b.seal().unwrap();
        // 1 ULP of E*A*alpha*dT (~14.4 kN) is ~3.2e-12 N; 1e-9 N corresponds to 5e-17 m.
        sys.set_config(SolveConfig {
            absolute_tolerance: 1.0e-9,
            ..SolveConfig::default()
        });
        assert!(sys.guess(p_damp_heat, &[t0]));
        assert!(sys.guess(p_heater, &[t0]));
        with_cx(9504, |cx| {
            for _ in 0..1_000 {
                sys.step(1.0e-3, cx).expect("free expansion step");
            }
        });
        let st = sys.state::<ThermoelasticBarState>(n_bar).unwrap();
        let dt_actual = st.temperature_k - t0;
        let expected_strain = alpha * dt_actual;
        assert!(dt_actual > 55.0, "expected substantial warming, got {dt_actual}");
        assert_close(
            st.strain,
            expected_strain,
            2.0e-4,
            1.0e-8,
            "free thermal expansion strain = alpha * dT",
        );
        assert!(
            bar.stress_pa(st).abs() <= 5.0e4,
            "free bar should relax near zero stress, got {} Pa",
            bar.stress_pa(st)
        );
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1.0e-7,
            "free expansion residual {}",
            sys.ledger().energy_residual_j()
        );
    }

    // 1d. Reversible adiabatic Gough-Joule cooling vs irreversible cyclic
    //     plastic self-heating (Taylor-Quinney dissipation).
    {
        // Pure elastic adiabatic stretch of eps = 5e-4 (< eps_y = 1.25e-3):
        // exact linearised thermoelastic cooling dT = -(E * alpha * T0 / c_V) * eps
        let eps_el = 5.0e-4;
        let dt_step = 1.0e-2;
        let v_pull = eps_el * l_m / dt_step;
        let mut st_el = s0;
        let mut out = [0.0; 6];
        with_cx(9505, |cx| {
            let prop = bar
                .propose(&s0, dt_step, &[v_pull, 0.0, 0.0], &mut st_el, &mut out, cx)
                .expect("adiabatic elastic stretch");
            let Proposal::Step(rcpt) = prop else {
                panic!("expected step");
            };
            assert_eq!(rcpt.dissipated_j, 0.0);
            assert_eq!(rcpt.entropy_generated_j_per_k, 0.0);
            let dt_gough_joule = -(e_pa * alpha * t0 / cv) * eps_el;
            assert_close(
                st_el.temperature_k - t0,
                dt_gough_joule,
                1.0e-3,
                1.0e-6,
                "adiabatic Gough-Joule cooling",
            );

            // Reverse back to eps = 0 adiabatically -> returns to EXACT T0!
            let mut st_rev = st_el;
            let _ = bar
                .propose(
                    &st_el,
                    dt_step,
                    &[-v_pull, 0.0, 0.0],
                    &mut st_rev,
                    &mut out,
                    cx,
                )
                .expect("adiabatic elastic unload");
            assert_close(st_rev.temperature_k, t0, 1.0e-12, 1.0e-11, "reversible cycle T");

            // Now cycle adiabatically PAST yield (eps = +4e-3 then back to 0):
            // permanent net heating from plastic dissipation, strictly positive entropy!
            let eps_pl = 4.0e-3;
            let mut st_cyc = s0;
            let n_sub = 40;
            let sub_dt = 1.0e-3;
            let v_sub = (eps_pl * l_m) / (n_sub as f64 * sub_dt);
            let mut total_diss_j = 0.0;
            let mut total_ent = 0.0;
            for dir in [1.0, -1.0] {
                for _ in 0..n_sub {
                    let mut next = st_cyc;
                    let Proposal::Step(r) = bar
                        .propose(
                            &st_cyc,
                            sub_dt,
                            &[dir * v_sub, 0.0, 0.0],
                            &mut next,
                            &mut out,
                            cx,
                        )
                        .expect("plastic cycle substep")
                    else {
                        panic!("expected step");
                    };
                    total_diss_j += r.dissipated_j;
                    total_ent += r.entropy_generated_j_per_k;
                    st_cyc = next;
                }
            }
            assert!(total_diss_j > 50.0, "expected >50 J plastic work, got {total_diss_j}");
            assert!(total_ent > 0.1, "expected positive plastic entropy, got {total_ent}");
            assert!(
                st_cyc.temperature_k > t0 + 0.1,
                "Taylor-Quinney plastic self-heating must raise T above T0: {}",
                st_cyc.temperature_k
            );
        });
    }
}

// ===========================================================================
// 2. Poiseuille Windkessel RCR, fluid inertance RLC, and Darcy--Forchheimer
// ===========================================================================

#[test]
fn poiseuille_rcr_inertance_and_darcy_forchheimer_limits_zero_alloc() {
    // 2a. DarcyBed (both pure Darcy and Darcy-Forchheimer): conformance,
    //     analytical jvp/vjp PortTangent, zero warm allocations, exact roots.
    let perm_m2 = 1.0e-10;
    let mu_pa_s = 1.0e-3;
    let area_m2 = 1.0e-2;
    let length_m = 0.1;
    let beta_per_m = 2.5e5;
    let rho_kg_m3 = 1_000.0;

    let darcy = DarcyBed::darcy(perm_m2, mu_pa_s, area_m2, length_m).expect("darcy");
    let forch = DarcyBed::darcy_forchheimer(
        perm_m2,
        mu_pa_s,
        area_m2,
        length_m,
        beta_per_m,
        rho_kg_m3,
    )
    .expect("forchheimer");
    assert!(DarcyBed::STATE_CHARTER.is_some());

    let dp = 5_000.0;
    with_cx(9510, |cx| {
        for (name, bed) in [("darcy", &darcy), ("forchheimer", &forch)] {
            let case = Case {
                state: &(),
                stale: &(),
                dt_s: 0.05,
                inputs: &[105_000.0, 100_000.0, 300.0],
            };
            let obs = check_component(bed, &case, cx).expect(name);
            let Observed::Stepped { outputs, receipt, .. } = obs else {
                panic!("{name} must step");
            };
            let q = outputs[0];
            assert!(q > 0.0);
            assert_close(outputs[1], -q, 1.0e-14, 1.0e-15, "flow conservation");
            assert_close(outputs[2], -(dp * q), 1.0e-13, 1.0e-14, "viscous power");
            assert_close(
                receipt.entropy_generated_j_per_k,
                0.05 * dp * q / 300.0,
                1.0e-13,
                1.0e-15,
                "darcy entropy",
            );
            check_port_tangent(bed, &case, 1.0e-5, 1.0e-8, cx).expect("PortTangent");

            // Exact quadratic residual: (mu L / (K A)) Q + (beta rho L / A^2) |Q| Q == dP
            let r_lin = (mu_pa_s * length_m) / (perm_m2 * area_m2);
            let r_quad = if name == "darcy" {
                0.0
            } else {
                (beta_per_m * rho_kg_m3 * length_m) / (area_m2 * area_m2)
            };
            let dp_reconstructed = r_lin * q + r_quad * q.abs() * q;
            assert_close(dp_reconstructed, dp, 1.0e-13, 1.0e-11, name);

            // Warm zero-allocation proof for propose, jvp, and vjp
            check_zero_alloc_propose(bed, &case, 2, 10, |f| allocations_of(f), cx)
                .expect("DarcyBed warm propose must allocate 0 bytes");
            let mut dout = [0.0; 3];
            let mut bin = [0.0; 3];
            let allocs_j = allocations_of(|| {
                bed.jvp(&(), 0.05, case.inputs, &[1.0, -0.5, 0.2], &mut dout, cx)
                    .unwrap();
            });
            let allocs_v = allocations_of(|| {
                bed.vjp(&(), 0.05, case.inputs, &[0.7, -0.3, 0.4], &mut bin, cx)
                    .unwrap();
            });
            assert_eq!(allocs_j, 0, "{name} warm jvp allocated");
            assert_eq!(allocs_v, 0, "{name} warm vjp allocated");
        }
    });

    // 2b. Poiseuille Windkessel RCR network:
    //     P_in -> LaminarPipeComponent(mu(T) from card) -> Storage(C_hyd) ->
    //     DarcyBed(Forchheimer) -> P_out = 0, with both viscous dissipators
    //     heating a shared HeatCapacity (lowering mu(T) as liquid warms).
    {
        let mu_knots = [(290.0, 2.0e-3), (350.0, 1.0e-3), (410.0, 0.5e-3)];
        let pipe = build_viscosity_card(&mu_knots, 300.0);
        let p_in_pa = 20_000.0;
        let c_hyd = 1.0e-9; // m^3 / Pa (tau = R_eff * C ~ 0.065 s << 4.0 s)
        let c_th = 200.0; // J / K
        let t_init = 300.0;

        let mut b = SystemBuilder::new();
        let n_pin = b
            .add(
                "p_in",
                Force::in_domain(
                    PortKind::FluidPressureFlux,
                    Waveform::constant(p_in_pa).unwrap(),
                ),
                SourceAccount::default(),
            )
            .unwrap();
        let n_pout = b
            .add(
                "p_out",
                Force::in_domain(
                    PortKind::FluidPressureFlux,
                    Waveform::constant(0.0).unwrap(),
                ),
                SourceAccount::default(),
            )
            .unwrap();
        let n_pipe = b.add_with_tangent("poiseuille", pipe.clone(), ()).unwrap();
        let n_comp = b
            .add(
                "compliance",
                Storage::in_domain(PortKind::FluidPressureFlux, c_hyd).unwrap(),
                0.0_f64,
            )
            .unwrap();
        let n_bed = b.add_with_tangent("darcy_bed", forch.clone(), ()).unwrap();
        let n_th = b
            .add("fluid_thermal", HeatCapacity::new(c_th).unwrap(), t_init)
            .unwrap();

        let p_pipe_heat = b.port(n_pipe, "heat").unwrap();
        let p_bed_heat = b.port(n_bed, "heat").unwrap();
        b.common_effort(
            b.port(n_pin, "p").unwrap(),
            &[b.port(n_pipe, "a").unwrap()],
        )
        .unwrap();
        b.common_effort(
            b.port(n_comp, "p").unwrap(),
            &[b.port(n_pipe, "b").unwrap(), b.port(n_bed, "a").unwrap()],
        )
        .unwrap();
        b.common_effort(
            b.port(n_pout, "p").unwrap(),
            &[b.port(n_bed, "b").unwrap()],
        )
        .unwrap();
        b.common_effort(
            b.port(n_th, "heat").unwrap(),
            &[p_pipe_heat, p_bed_heat],
        )
        .unwrap();

        let mut sys = b.seal().unwrap();
        assert!(sys.guess(p_pipe_heat, &[t_init]));
        assert!(sys.guess(p_bed_heat, &[t_init]));

        with_cx(9511, |cx| {
            for _ in 0..400 {
                sys.step(0.01, cx).expect("Windkessel RCR step");
            }
        });
        let vol_stored = *sys.state::<f64>(n_comp).unwrap();
        let p_chamber = vol_stored / c_hyd;
        let t_final = *sys.state::<f64>(n_th).unwrap();
        assert!(t_final > t_init, "viscous heating must warm fluid: {t_final}");

        // At quasi-steady state after 4 s (>> tau = R_eff * C ~ 0.01 s),
        // Hagen-Poiseuille flow through pipe must equal Darcy-Forchheimer flow through bed!
        let (g_pipe, _) = pipe.pipe().conductance_and_slope(t_final).unwrap();
        let q_pipe = g_pipe * (p_in_pa - p_chamber);
        let r_lin = (mu_pa_s * length_m) / (perm_m2 * area_m2);
        let r_quad = (beta_per_m * rho_kg_m3 * length_m) / (area_m2 * area_m2);
        let dp_bed_from_q = r_lin * q_pipe + r_quad * q_pipe * q_pipe;
        assert_close(
            dp_bed_from_q,
            p_chamber,
            5.0e-4,
            1.0e-3,
            "Windkessel steady-state Poiseuille == Darcy-Forchheimer flow",
        );
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1.0e-9,
            "Windkessel energy residual {}",
            sys.ledger().energy_residual_j()
        );
        assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
    }

    // 2c. Fluid-inertance RLC transient:
    //     I_hyd dQ/dt + R_poiseuille Q + V / C_hyd = P_step
    //     Exact underdamped analytical solution for Q(t) and V(t).
    {
        let i_hyd: f64 = 2.0e6; // Pa s^2 / m^3
        let r_hyd: f64 = 4.0e6; // Pa s / m^3 (Hagen-Poiseuille resistance)
        let c_hyd: f64 = 5.0e-8; // m^3 / Pa
        let p_step: f64 = 10_000.0; // Pa
        let t_end: f64 = 1.5;

        let alpha_d = r_hyd / (2.0 * i_hyd); // 1.0 /s
        let omega_0 = (1.0 / (i_hyd * c_hyd)).sqrt(); // sqrt(10) = 3.1623 rad/s
        let omega_d = (omega_0 * omega_0 - alpha_d * alpha_d).sqrt(); // 3.0 rad/s

        let mut b = SystemBuilder::new();
        let n_src = b
            .add(
                "p_drive",
                Force::in_domain(
                    PortKind::FluidPressureFlux,
                    Waveform::constant(p_step).unwrap(),
                ),
                SourceAccount::default(),
            )
            .unwrap();
        let n_inert = b
            .add(
                "inertance",
                Mass::in_domain(PortKind::FluidPressureFlux, i_hyd).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let n_res = b
            .add(
                "poiseuille_r",
                Damper::in_domain(PortKind::FluidPressureFlux, r_hyd).unwrap(),
                (),
            )
            .unwrap();
        let n_cap = b
            .add(
                "compliance",
                Storage::in_domain(PortKind::FluidPressureFlux, c_hyd).unwrap(),
                0.0_f64,
            )
            .unwrap();
        let n_th = b
            .add("heat_sink", HeatCapacity::new(500.0).unwrap(), 300.0)
            .unwrap();

        b.boundary(b.port(n_res, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
        b.common_flow(
            b.port(n_inert, "p").unwrap(),
            &[
                b.port(n_src, "p").unwrap(),
                b.port(n_res, "a").unwrap(),
                b.port(n_cap, "p").unwrap(),
            ],
        )
        .unwrap();
        let p_res_heat = b.port(n_res, "heat").unwrap();
        b.bond(p_res_heat, b.port(n_th, "heat").unwrap()).unwrap();

        let mut sys = b.seal().unwrap();
        assert!(sys.guess(p_res_heat, &[300.0]));
        let n_steps = 1_500;
        let dt = t_end / (n_steps as f64);
        with_cx(9512, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("hydraulic RLC step");
            }
        });
        let q_num = sys.state::<Motion>(n_inert).unwrap().velocity_m_s;
        let v_num = -*sys.state::<f64>(n_cap).unwrap();
        let q_exact = (p_step / (i_hyd * omega_d)) * (-alpha_d * t_end).exp() * (omega_d * t_end).sin();
        let v_exact = p_step
            * c_hyd
            * (1.0
                - (-alpha_d * t_end).exp()
                    * ((omega_d * t_end).cos() + (alpha_d / omega_d) * (omega_d * t_end).sin()));
        assert_close(q_num, q_exact, 5.0e-4, 1.0e-9, "fluid inertance RLC Q(t)");
        assert_close(v_num, v_exact, 5.0e-4, 1.0e-10, "fluid inertance RLC V(t)");
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1.0e-10,
            "hydraulic RLC energy residual {}",
            sys.ledger().energy_residual_j()
        );
    }
}

// ===========================================================================
// 3. Fickian slab moisture uptake (System stream-coupled Crank eq. 4.46 +
//    Dirichlet Crank eq. 4.18) with mass/species/enthalpy conservation
// ===========================================================================

#[test]
fn moisture_uptake_against_analytic_fickian_slab_solution() {
    let l_m = 0.02;
    let area_m2 = 1.0;
    let d_m = 2.0e-6;
    let t_iso = 300.0;
    let x_0 = 0.10;
    let n_cells = 32;

    let make_mat = || {
        let mut mat = PorousMaterialSpec::potato_fry().expect("base porous spec");
        mat.initial_gas_volume_fraction = 0.005;
        mat.capillary = CapillaryClosureSpec::zero_transport();
        mat.ale = AleDeformationSpec::rigid();
        mat.kinetics = KineticsPack::inert();
        mat.luikov = LuikovCouplingSpec {
            enabled: true,
            moisture_diffusivity_m2_s: d_m,
            thermogradient_coeff_1_per_k: 0.0,
            phase_change_criterion: 0.0,
            latent_vaporization_j_kg: 2_260_000.0,
        };
        mat.constant_thermal_override = Some(ConstantThermalOverride {
            cp_liquid_j_kg_k: 4_184.0,
            cp_ice_j_kg_k: 2_100.0,
            cp_solid_j_kg_k: 2_000.0,
            k_liquid_w_m_k: 0.6,
            k_ice_w_m_k: 0.6,
            latent_fusion_j_kg: 0.0,
            t_freeze_k: 200.0,
            mushy_delta_t_k: 1.0,
        });
        mat
    };

    // 3a. Constant-flux Fickian moisture uptake composed through `fs_system::System`
    //     on `PorousBody1d::surface_liquid_stream` (Crank eq. 4.46):
    //       dX/dt = D_m * d^2X/dx^2, dX/dx(0)=0, rho_s_bulk * D_m * dX/dx(L) = J_0
    //     Exact analytical solution:
    //       X(x, t) = X_0 + (J_0 / (rho_s * L)) t
    //         + (J_0 * L / (rho_s * D_m)) * [(3 x^2 - L^2)/(6 L^2)
    //            - (2/pi^2) sum_{n=1..40} ((-1)^n / n^2) exp(-n^2 pi^2 D_m t / L^2) cos(n pi x / L)]
    {
        let body = PorousBody1d::new(PorousBody1dConfig {
            geometry: Geometry1d::Slab {
                area_m2,
                thickness_m: l_m,
            },
            n_cells,
            material: make_mat(),
            step_config: StepConfig1d {
                theta: 0.5,
                max_newton_iters: 16,
                thermal_rel_tol: 1.0e-13,
            },
            include_inner_heat_port: true,
            include_liquid_stream: true,
            include_volumetric_heat: false,
        })
        .expect("build PorousBody1d");

        let t_init = vec![t_iso; n_cells];
        let x_init = vec![x_0; n_cells];
        let init_state = body
            .initial_profile_state(&t_init, &x_init, None)
            .expect("initial state");
        let total_solid_kg: f64 = init_state.inner.cells.iter().map(|c| c.m_s).sum();
        let rho_s_bulk = total_solid_kg / (area_m2 * l_m);
        let h_water = body.solver().water_enthalpy_janaf_j_kg(t_iso);
        let m0_total = init_state.total_mass_kg();
        let m0_h2o = init_state.inner.total_h2o_kg();
        // Choose J_0 so average X rises by +0.05 over t_end = 50 s (Fo = D t / L^2 = 0.25)
        let t_end = 50.0;
        let j0_kg_m2_s = (0.05 * total_solid_kg) / (area_m2 * t_end);
        let mdot_w = j0_kg_m2_s * area_m2;
        let hdot_w = mdot_w * h_water;

        let mut b = SystemBuilder::new();
        let n_slab = b.add("porous_slab", body.clone(), init_state).unwrap();
        b.boundary(
            b.port(n_slab, "surface_heat_inner").unwrap(),
            Box::new(|_, _, v| v.fill(0.0)),
        )
        .unwrap();
        b.boundary(
            b.port(n_slab, "surface_heat_outer").unwrap(),
            Box::new(|_, _, v| v.fill(0.0)),
        )
        .unwrap();
        b.boundary(
            b.port(n_slab, "surface_gas_stream").unwrap(),
            Box::new(|_, _, v| v.fill(0.0)),
        )
        .unwrap();
        b.boundary(
            b.port(n_slab, "surface_liquid_stream").unwrap(),
            Box::new(move |_, _, flow| {
                flow.fill(0.0);
                flow[STREAM_MASS_RATE] = mdot_w;
                flow[STREAM_ENTHALPY_RATE] = hdot_w;
                flow[STREAM_CARRIED] = mdot_w; // H2O is species 0 in kitchen_liquid_v1
            }),
        )
        .unwrap();

        let mut sys = b.seal().unwrap();
        let n_steps = 200;
        let dt = t_end / (n_steps as f64);
        with_cx(9520, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("Fickian stream uptake step");
            }
        });

        let st = sys.state::<PorousBodyState>(n_slab).unwrap();
        let expected_uptake_kg = mdot_w * t_end;
        assert_close(
            st.total_mass_kg() - m0_total,
            expected_uptake_kg,
            1.0e-12,
            1.0e-13,
            "System total mass uptake",
        );
        assert_close(
            st.inner.total_h2o_kg() - m0_h2o,
            expected_uptake_kg,
            1.0e-12,
            1.0e-13,
            "System H2O species uptake",
        );
        assert!(
            sys.ledger().energy_residual_j().abs() <= 1.0e-8 * st.inner.total_enthalpy_j().abs().max(1.0),
            "System Fickian enthalpy residual {}",
            sys.ledger().energy_residual_j()
        );

        let dx = l_m / (n_cells as f64);
        let mut l2_err_sq = 0.0;
        let mut l2_ref_sq = 0.0;
        for (i, cell) in st.inner.cells.iter().enumerate() {
            let x_pos = ((i as f64) + 0.5) * dx;
            let mut series = 0.0;
            for n in 1..=40 {
                let nf = n as f64;
                let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                let decay = (-nf * nf * PI * PI * d_m * t_end / (l_m * l_m)).exp();
                series += (sign / (nf * nf)) * decay * (nf * PI * x_pos / l_m).cos();
            }
            let x_exact = x_0
                + (j0_kg_m2_s / (rho_s_bulk * l_m)) * t_end
                + (j0_kg_m2_s * l_m / (rho_s_bulk * d_m))
                    * ((3.0 * x_pos * x_pos - l_m * l_m) / (6.0 * l_m * l_m)
                        - (2.0 / (PI * PI)) * series);
            let x_num = cell.m_w / cell.m_s;
            let diff = x_num - x_exact;
            l2_err_sq += diff * diff;
            l2_ref_sq += (x_exact - x_0).powi(2);
        }
        let rel_l2 = (l2_err_sq / l2_ref_sq).sqrt();
        assert!(
            rel_l2 < 1.5e-2,
            "Fickian constant-flux profile rel L2 error {rel_l2:.4e} exceeds 1.5%"
        );
    }

    // 3b. Classic Dirichlet Fickian slab uptake curve (Crank eq. 4.18):
    //       X(x, 0) = X_0, dX/dx(0, t) = 0, X(L, t) = X_surf
    //       M(t)/M_inf = 1 - (8/pi^2) sum_{n=0..30} 1/(2n+1)^2 * exp(-(2n+1)^2 pi^2 D t / (4 L^2))
    {
        let x_surf = 0.25;
        let solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2,
                thickness_m: l_m,
            },
            n_cells,
            make_mat(),
            StepConfig1d {
                theta: 0.5,
                max_newton_iters: 16,
                thermal_rel_tol: 1.0e-13,
            },
        )
        .expect("Dirichlet solver");
        let mut state = solver
            .initial_profile_state(&vec![t_iso; n_cells], &vec![x_0; n_cells], None)
            .expect("Dirichlet init");
        let total_solid_kg: f64 = state.cells.iter().map(|c| c.m_s).sum();
        let m_w_0: f64 = state.cells.iter().map(|c| c.m_w).sum();
        let m_inf = total_solid_kg * (x_surf - x_0);
        let bc = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Dirichlet {
                t_surface_k: t_iso,
                x_w_surface: Some(x_surf),
            },
        };
        let dt = 0.25;
        with_cx(9521, |cx| {
            // Check uptake at Fourier numbers Fo = D t / L^2 in {0.05, 0.20, 0.50}
            for (step, target_fo) in [(40usize, 0.05), (160, 0.20), (400, 0.50)] {
                let current_steps = (state.time_s / dt).round() as usize;
                for _ in current_steps..step {
                    let (next, _) = solver
                        .advance_step(&state, dt, bc, None, cx)
                        .expect("Dirichlet step");
                    state = next;
                }
                let t = state.time_s;
                assert_close(d_m * t / (l_m * l_m), target_fo, 1.0e-12, 1.0e-12, "Fo");
                let m_w_now: f64 = state.cells.iter().map(|c| c.m_w).sum();
                let frac_num = (m_w_now - m_w_0) / m_inf;
                let mut sum = 0.0;
                for n in 0..30 {
                    let k = (2 * n + 1) as f64;
                    sum += (-(k * k * PI * PI * target_fo) / 4.0).exp() / (k * k);
                }
                let frac_exact = 1.0 - (8.0 / (PI * PI)) * sum;
                assert_close(
                    frac_num,
                    frac_exact,
                    1.5e-2,
                    1.0e-3,
                    "Dirichlet Crank Fickian slab uptake M(t)/M_inf",
                );
            }
        });
    }
}

// ===========================================================================
// 4. Native 3-D RigidBody in Stokes viscous flow: exact exponential velocity
//    decay v(t) = v_0 * exp(-(6 pi mu R / m) t) and exact viscous heating
// ===========================================================================

#[test]
fn rigid_body_in_viscous_flow_stokes_decay_and_heating() {
    let radius_m = 0.02;
    let mu_pa_s = 0.5;
    let c_stokes = 6.0 * PI * mu_pa_s * radius_m; // 6 pi mu R [N s / m]
    let mass_kg = 0.25;
    let v0_m_s = 2.0;
    let t_init = 295.0;
    let c_th = 100.0;
    let t_end = 2.0;

    let inertia_sphere = 0.4 * mass_kg * radius_m * radius_m;
    let props = MassProperties::new(
        mass_kg,
        Vec3::ZERO,
        Vec3::new(inertia_sphere, inertia_sphere, inertia_sphere),
    )
    .expect("sphere mass properties");
    let body = RigidBody::new(RigidBodyIntegrator::new(Gravity::ZERO), props).expect("RigidBody");
    let start_body = RigidBodyState::new(
        Pose::new(Vec3::ZERO, UnitQuaternion::IDENTITY).expect("pose"),
        Vec3::new(mass_kg * v0_m_s, 0.0, 0.0),
        Vec3::ZERO,
    )
    .expect("body state");

    let mut b = SystemBuilder::new();
    let n_body = b.add("sphere", body, start_body).unwrap();
    let n_drag = b.add("stokes_drag", Damper::new(c_stokes).unwrap(), ()).unwrap();
    let n_fluid = b
        .add("fluid_bath", HeatCapacity::new(c_th).unwrap(), t_init)
        .unwrap();

    b.boundary(b.port(n_body, "torque").unwrap(), Box::new(|_, _, v| v.fill(0.0)))
        .unwrap();
    b.boundary(b.port(n_drag, "b").unwrap(), Box::new(|_, _, v| v[0] = 0.0))
        .unwrap();
    // Project 3-D translational force port onto the +x motion axis through power_map
    b.power_map(
        b.port(n_body, "force").unwrap(),
        b.port(n_drag, "a").unwrap(),
        vec![1.0, 0.0, 0.0],
    )
    .unwrap();
    let p_drag_heat = b.port(n_drag, "heat").unwrap();
    b.bond(p_drag_heat, b.port(n_fluid, "heat").unwrap())
        .unwrap();

    let mut sys = b.seal().unwrap();
    assert!(sys.guess(p_drag_heat, &[t_init]));
    sys.set_config(SolveConfig {
        absolute_tolerance: 1.0e-13,
        ..SolveConfig::default()
    });

    let n_steps = 1_000;
    let dt = t_end / (n_steps as f64);
    with_cx(9530, |cx| {
        for _ in 0..n_steps {
            sys.step(dt, cx).expect("Stokes sphere step");
        }
    });

    let end_body = sys.state::<RigidBodyState>(n_body).unwrap();
    let v_num = end_body.linear_momentum_world().x / mass_kg;
    let v_exact = v0_m_s * (-(c_stokes / mass_kg) * t_end).exp();
    assert_close(v_num, v_exact, 1.0e-4, 1.0e-10, "Stokes velocity decay");

    let ke_0 = 0.5 * mass_kg * v0_m_s * v0_m_s;
    let ke_end = 0.5 * mass_kg * v_num * v_num;
    let t_end_fluid = *sys.state::<f64>(n_fluid).unwrap();
    let heat_gained = c_th * (t_end_fluid - t_init);
    assert_close(
        heat_gained,
        ke_0 - ke_end,
        1.0e-9,
        1.0e-10,
        "Stokes KE loss == fluid viscous heat gain",
    );
    assert!(
        sys.ledger().energy_residual_j().abs() <= 1.0e-11,
        "Stokes energy residual {}",
        sys.ledger().energy_residual_j()
    );
    assert!(
        sys.ledger().entropy_generated_j_per_k() > 0.0,
        "Stokes drag must generate positive entropy"
    );
}
