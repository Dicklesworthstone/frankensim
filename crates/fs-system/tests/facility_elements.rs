//! G0/G3 conformance, conservation, and physics tests for KM6.1b:
//! 9 reusable T1/T2 dynamic, safety interlock, and electrical/gas utility
//! network `Component`s in `fs-thermal::facility`.

#![allow(clippy::float_cmp)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det;
use fs_ports::StableId;
use fs_ports::component::conformance::{Case, check_component, check_port_tangent};
use fs_ports::component::{
    Component, ENTHALPY_REF_IIR_273K, ENTHALPY_REF_JANAF_298K_FORMATION, PortLayout, PortTangent,
    Proposal, SpeciesId, StreamBasis, StreamQuantity, kitchen_gas_v1, kitchen_liquid_v1,
    refrigerant_v1,
};
use fs_system::SystemBuilder;
use fs_thermal::facility::{
    BreakerPanelComponent, BreakerPanelState, DryBoilCutoff, DryBoilState, EnthalpyDatumAdapter,
    GasFuel, GasManifoldComponent, GasManifoldState, H2O_IF97_TO_JANAF_298K_J_KG, HighLimitState,
    HighLimitThermostat, INCHES_WC_TO_PA, KitchenElementError, ModulatedConductance,
    NG_THERMS_PER_M3, PourValve, StreamBasisEmbedder, UL197_FRYER_HIGH_LIMIT_K,
    UtilityDemandMeterComponent, UtilityDemandMeterState,
};
use fs_system::elements::{GasContents, GasVolume, HeatCapacity};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 61,
                kernel_id: 12,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn sq(name: &str) -> StreamQuantity {
    StreamQuantity::SpeciesMass(SpeciesId::new(name).expect("valid species"))
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:e}, expected={expected:e}, diff={:e}, tol={tol:e}",
        (actual - expected).abs()
    );
}

// ===========================================================================
// 1. ModulatedConductance: G0 conformance, tangent, u=0 regularity, System loop
// ===========================================================================

#[test]
fn modulated_conductance_passes_conformance_zero_u_jacobian_and_coupled_system() {
    let cond = ModulatedConductance::new(45.0).expect("G_max");
    let inputs_mid = [450.0, 320.0, 0.6];
    with_cx(|cx| {
        let case = Case {
            state: &(),
            stale: &(),
            dt_s: 0.1,
            inputs: &inputs_mid,
        };
        check_component(&cond, &case, cx).expect("ModulatedConductance conformance");
        check_port_tangent(&cond, &case, 1.0e-7, 1.0e-9, cx)
            .expect("ModulatedConductance PortTangent");

        // Exact u = 0.0 zero-conductance Jacobian regularity & entropy = 0 check.
        let inputs_zero = [450.0, 320.0, 0.0];
        let mut out = [f64::NAN; 2];
        let proposal = cond
            .propose(&(), 0.2, &inputs_zero, &mut (), &mut out, cx)
            .expect("propose at u=0");
        assert_eq!(out, [0.0, 0.0]);
        let Proposal::Step(receipt) = proposal else {
            panic!("expected Proposal::Step");
        };
        assert_eq!(receipt.entropy_generated_j_per_k, 0.0);

        // Smooth non-singular JVP at u = 0: dQ/dT = 0, dQ/du = G_max * (T_a - T_b) = 45 * 130 = 5850 W.
        let mut d_out = [f64::NAN; 2];
        cond.jvp(&(), 0.2, &inputs_zero, &[1.0, -1.0, 0.0], &mut d_out, cx)
            .expect("jvp dT at u=0");
        assert_eq!(d_out, [0.0, 0.0]);
        cond.jvp(&(), 0.2, &inputs_zero, &[0.0, 0.0, 1.0], &mut d_out, cx)
            .expect("jvp du at u=0");
        assert_close(d_out[0], 45.0 * 130.0, 1.0e-12, "dQ_a/du at u=0");
        assert_close(d_out[1], -45.0 * 130.0, 1.0e-12, "dQ_b/du at u=0");

        // VJP adjoint identity <bar_y, J dx> == <J^T bar_y, dx> at u = 0.
        let mut bar_in = [f64::NAN; 3];
        cond.vjp(&(), 0.2, &inputs_zero, &[1.0, -0.5], &mut bar_in, cx)
            .expect("vjp at u=0");
        assert_close(bar_in[0], 0.0, 1.0e-15, "bar_Ta at u=0");
        assert_close(bar_in[1], 0.0, 1.0e-15, "bar_Tb at u=0");
        assert_close(bar_in[2], 45.0 * 130.0 * 1.5, 1.0e-12, "bar_u at u=0");

        // Planted negative: u outside [0, 1] or T <= 0 refused.
        assert!(matches!(
            cond.propose(&(), 0.1, &[400.0, 300.0, 1.2], &mut (), &mut out, cx),
            Err(KitchenElementError::Parameter { .. })
        ));
        assert!(matches!(
            cond.propose(&(), 0.1, &[0.0, 300.0, 0.5], &mut (), &mut out, cx),
            Err(KitchenElementError::Parameter { .. })
        ));
    });

    // Coupled System test: two HeatCapacity bodies joined through ModulatedConductance
    // (u = 0 for first half -> zero heat transfer; u = 1 for second half -> exact conservation).
    let mut builder = SystemBuilder::new();
    let hot = builder
        .add_with_tangent("hot", HeatCapacity::new(500.0).expect("C"), 450.0)
        .expect("hot");
    let cold = builder
        .add_with_tangent("cold", HeatCapacity::new(500.0).expect("C"), 300.0)
        .expect("cold");
    let link = builder
        .add_with_tangent("link", ModulatedConductance::new(25.0).expect("G"), ())
        .expect("link");
    builder
        .bond(
            builder.port(hot, "heat").expect("p"),
            builder.port(link, "a").expect("p"),
        )
        .expect("bond a");
    builder
        .bond(
            builder.port(cold, "heat").expect("p"),
            builder.port(link, "b").expect("p"),
        )
        .expect("bond b");
    builder
        .boundary(
            builder.port(link, "u").expect("u"),
            Box::new(|t0, _dt, v| {
                v[0] = if t0 < 1.0 { 0.0 } else { 1.0 };
            }),
        )
        .expect("boundary u");
    let mut sys = builder.seal().expect("seal");
    assert!(sys.guess(sys.port(link, "a").expect("a"), &[450.0]));
    assert!(sys.guess(sys.port(link, "b").expect("b"), &[300.0]));

    with_cx(|cx| {
        sys.step(0.5, cx).expect("step u=0");
        assert_close(
            *sys.state::<f64>(hot).expect("T"),
            450.0,
            1.0e-12,
            "isolated hot",
        );
        assert_close(
            *sys.state::<f64>(cold).expect("T"),
            300.0,
            1.0e-12,
            "isolated cold",
        );
        sys.step(0.5, cx).expect("step 2 u=0");
        sys.step(1.0, cx).expect("step u=1");
        let t_hot = *sys.state::<f64>(hot).expect("T");
        let t_cold = *sys.state::<f64>(cold).expect("T");
        assert!(t_hot < 450.0 && t_cold > 300.0, "heat transferred when u=1");
        assert_close(t_hot + t_cold, 750.0, 1.0e-11, "total energy conserved");
        assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-11);
        assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
    });
}

// ===========================================================================
// 2. PourValve: G0 conformance, tangent, and coupled GasVolume stream test
// ===========================================================================

#[test]
fn pour_valve_passes_conformance_tangent_and_stream_system_conservation() {
    let liq_valve = PourValve::identified(1.0e-4, kitchen_liquid_v1().expect("liq")).expect("pv");
    let layout = PortLayout::new(liq_valve.ports()).expect("layout");
    // Use moderate pressure scale so uniform finite-difference step keeps u in [0, 1].
    let mut inputs = vec![0.0; layout.input_len()];
    let w = 2 + 8; // mass/p, h, 8 liquid species
    inputs[0] = 160.0; // p_a
    inputs[1] = 220.0; // h_a
    inputs[2] = 0.75; // H2O
    inputs[3] = 0.25; // C2H5OH (wine!)
    inputs[w] = 100.0; // p_b
    inputs[w + 1] = 180.0; // h_b
    inputs[w + 2] = 1.0; // H2O
    inputs[2 * w] = 0.5; // u = 0.5

    with_cx(|cx| {
        let case = Case {
            state: &(),
            stale: &(),
            dt_s: 0.25,
            inputs: &inputs,
        };
        check_component(&liq_valve, &case, cx).expect("PourValve conformance");
        check_port_tangent(&liq_valve, &case, 1.0e-7, 1.0e-9, cx).expect("PourValve tangent");

        // Closed valve (u = 0) produces zero flow.
        let mut closed_in = inputs.clone();
        closed_in[2 * w] = 0.0;
        let mut out = vec![f64::NAN; layout.output_len()];
        liq_valve
            .propose(&(), 0.25, &closed_in, &mut (), &mut out, cx)
            .expect("closed valve");
        assert!(out.iter().all(|&v| v == 0.0));
    });

    // Coupled System test: two GasVolumes connected via PourValve (unidentified 2 species).
    let mut builder = SystemBuilder::new();
    let gas_a = GasVolume::new(287.0, 1.4, 2).expect("gas_a");
    let gas_b = GasVolume::new(287.0, 1.4, 2).expect("gas_b");
    let state_a = GasContents {
        mass_kg: 2.0,
        energy_j: 2.0 * (287.0 / 0.4) * 350.0,
        volume_m3: 1.0,
        carried_kg: vec![1.5, 0.5],
    };
    let state_b = GasContents {
        mass_kg: 1.0,
        energy_j: 1.0 * (287.0 / 0.4) * 300.0,
        volume_m3: 1.0,
        carried_kg: vec![0.4, 0.6],
    };
    let va = builder.add_with_tangent("a", gas_a, state_a).expect("a");
    let vb = builder.add_with_tangent("b", gas_b, state_b).expect("b");
    let valve = builder
        .add_with_tangent("valve", PourValve::new(2.0e-7, 2).expect("v"), ())
        .expect("valve");
    builder
        .bond(
            builder.port(va, "stream").expect("s"),
            builder.port(valve, "a").expect("a"),
        )
        .expect("bond a");
    builder
        .bond(
            builder.port(vb, "stream").expect("s"),
            builder.port(valve, "b").expect("b"),
        )
        .expect("bond b");
    builder
        .boundary(
            builder.port(va, "heat").expect("h"),
            Box::new(|_, _, v| v[0] = 0.0),
        )
        .expect("ha");
    builder
        .boundary(
            builder.port(vb, "heat").expect("h"),
            Box::new(|_, _, v| v[0] = 0.0),
        )
        .expect("hb");
    builder
        .boundary(
            builder.port(valve, "u").expect("u"),
            Box::new(|_, _, v| v[0] = 0.8),
        )
        .expect("bu");
    let mut sys = builder.seal().expect("seal");
    with_cx(|cx| {
        for _ in 0..5 {
            sys.step(0.1, cx).expect("stream pour step");
        }
        let m_a = sys.state::<GasContents>(va).expect("a").mass_kg;
        let m_b = sys.state::<GasContents>(vb).expect("b").mass_kg;
        assert!(
            m_a < 2.0 && m_b > 1.0,
            "mass poured from high-p a to low-p b"
        );
        assert_close(m_a + m_b, 3.0, 1.0e-12, "stream total mass conserved");
        assert!(sys.ledger().mass_residual_kg().expect("m").abs() <= 1.0e-12);
        assert!(sys.ledger().carried_residual(0).expect("c0").abs() <= 1.0e-12);
        assert!(sys.ledger().carried_residual(1).expect("c1").abs() <= 1.0e-12);
        assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-9);
    });
}

// ===========================================================================
// 3 & 4. StreamBasisEmbedder & EnthalpyDatumAdapter: roundtrip & mismatch refusal
// ===========================================================================

#[test]
fn stream_basis_embedder_and_enthalpy_datum_adapter_conserve_roundtrip_and_refuse_mismatches() {
    let dry_air = StreamBasis::new(
        StableId::new("dry-air-v1").expect("id"),
        StableId::new(ENTHALPY_REF_JANAF_298K_FORMATION).expect("ref"),
        vec![sq("N2"), sq("O2")],
    )
    .expect("dry air");
    let gas = kitchen_gas_v1().expect("gas");
    let embedder = StreamBasisEmbedder::new(1.0e-5, dry_air.clone(), gas.clone()).expect("emb");
    let layout = PortLayout::new(embedder.ports()).expect("layout");
    assert_eq!(layout.carried_len(), 9);

    // Vector embed + project roundtrip (N2 -> slot 4, O2 -> slot 3 in kitchen_gas_v1).
    let embedded = embedder.embed_vector(&[0.77, 0.23]).expect("embed");
    assert_eq!(embedded.len(), 9);
    assert_eq!(embedded[4], 0.77);
    assert_eq!(embedded[3], 0.23);
    assert_eq!(embedded[0], 0.0);
    let projected = embedder.project_vector(&embedded).expect("project");
    assert_eq!(projected, vec![0.77, 0.23]);

    // Planted negative: projecting nonzero absent species (H2O at slot 0) fails closed!
    let mut bad_sup = embedded.clone();
    bad_sup[0] = 0.05;
    assert!(matches!(
        embedder.project_vector(&bad_sup),
        Err(KitchenElementError::ReverseFlowAbsentSpecies {
            superset_slot: 0,
            ..
        })
    ));

    // Planted negative: incompatible enthalpy datum refused at construction.
    let bad_datum_sub = StreamBasis::new(
        StableId::new("r290-sub").expect("id"),
        StableId::new(ENTHALPY_REF_IIR_273K).expect("iir"),
        vec![sq("N2")],
    )
    .expect("sub");
    assert!(matches!(
        StreamBasisEmbedder::new(1.0e-5, bad_datum_sub, gas.clone()),
        Err(KitchenElementError::DatumMismatch { .. })
    ));

    // Planted negative: species absent from superset refused at construction.
    let bad_species = refrigerant_v1("R290").expect("R290");
    let r290_janaf = StreamBasis::new(
        StableId::new("r290-janaf").expect("id"),
        StableId::new(ENTHALPY_REF_JANAF_298K_FORMATION).expect("janaf"),
        bad_species.quantities().to_vec(),
    )
    .expect("b");
    assert!(matches!(
        StreamBasisEmbedder::new(1.0e-5, r290_janaf, gas),
        Err(KitchenElementError::StreamBasis(_))
    ));

    // Conformance + tangent + reverse-flow refusal for StreamBasisEmbedder.
    let mut emb_in = vec![0.0; layout.input_len()];
    // Port 0 (`subset`, width 4): p=1.02e5, h=1.0e5, N2=0.77, O2=0.23
    emb_in[0] = 1.02e5;
    emb_in[1] = 1.0e5;
    emb_in[2] = 0.77;
    emb_in[3] = 0.23;
    // Port 1 (`superset`, width 11): p=1.00e5, h=0.9e5, N2=0.77 at local 4, O2=0.23 at local 3
    emb_in[4] = 1.00e5;
    emb_in[5] = 0.9e5;
    emb_in[6 + 3] = 0.23;
    emb_in[6 + 4] = 0.77;

    with_cx(|cx| {
        let case = Case {
            state: &(),
            stale: &(),
            dt_s: 0.1,
            inputs: &emb_in,
        };
        check_component(&embedder, &case, cx).expect("StreamBasisEmbedder conformance");
        check_port_tangent(&embedder, &case, 1.0e-7, 1.0e-9, cx)
            .expect("StreamBasisEmbedder tangent");

        // Reverse flow with nonzero H2O on superset side fails closed!
        let mut rev_in = emb_in.clone();
        rev_in[0] = 0.99e5;
        rev_in[4] = 1.01e5;
        rev_in[6] = 0.02; // H2O absent from dry_air
        let mut out = vec![0.0; layout.output_len()];
        assert!(matches!(
            embedder.propose(&(), 0.1, &rev_in, &mut (), &mut out, cx),
            Err(KitchenElementError::ReverseFlowAbsentSpecies {
                superset_slot: 0,
                ..
            })
        ));
    });

    // EnthalpyDatumAdapter: IF97 <-> JANAF exact roundtrip + conformance + mismatch refusal.
    let fwd = EnthalpyDatumAdapter::if97_to_janaf_h2o().expect("if97->janaf");
    let rev = fwd.inverse().expect("janaf->if97");
    let h_if97 = 419_100.0; // saturated liquid water at 100 C [J/kg]
    let h_janaf = fwd.convert_specific_enthalpy(h_if97).expect("fwd");
    assert_close(
        h_janaf,
        h_if97 + H2O_IF97_TO_JANAF_298K_J_KG,
        1.0e-9,
        "IF97 -> JANAF shift",
    );
    let h_back = rev.convert_specific_enthalpy(h_janaf).expect("rev");
    assert_close(h_back, h_if97, 1.0e-8, "IF97 <-> JANAF roundtrip");

    // Verify enthalpy-rate roundtrip.
    let m_dot = 0.05;
    let h_dot_janaf = fwd
        .convert_enthalpy_rate(m_dot, m_dot * h_if97)
        .expect("rate fwd");
    let h_dot_back = rev
        .convert_enthalpy_rate(m_dot, h_dot_janaf)
        .expect("rate rev");
    assert_close(h_dot_back, m_dot * h_if97, 1.0e-8, "rate roundtrip");

    // Planted negative: datum mismatch on verify_bases refused.
    let if97_basis = StreamBasis::new(
        StableId::new("water-if97").expect("id"),
        StableId::new("iapws-if97-273.16K").expect("if97"),
        vec![sq("H2O")],
    )
    .expect("if97");
    let liq = kitchen_liquid_v1().expect("liq");
    fwd.verify_bases(&if97_basis, &liq).expect("matching bases");
    assert!(matches!(
        fwd.verify_bases(&liq, &if97_basis),
        Err(KitchenElementError::DatumMismatch { .. })
    ));

    with_cx(|cx| {
        let case = Case {
            state: &(),
            stale: &(),
            dt_s: 0.5,
            inputs: &[0.05, h_if97],
        };
        check_component(&fwd, &case, cx).expect("EnthalpyDatumAdapter conformance");
        check_port_tangent(&fwd, &case, 1.0e-7, 1.0e-6, cx).expect("EnthalpyDatumAdapter tangent");
    });
}

// ===========================================================================
// 5 & 6. HighLimitThermostat (UL 197 450 F) & DryBoilCutoff: hysteresis,
//        next_event_s landing accuracy, conformance, and state codecs
// ===========================================================================

#[test]
fn high_limit_thermostat_ul197_latching_deadband_next_event_and_codec() {
    assert_close(
        UL197_FRYER_HIGH_LIMIT_K,
        505.372_222_222_222_2,
        1.0e-9,
        "450 F in K",
    );

    // 1. UL 197 latching fryer cutoff.
    let ul197 = HighLimitThermostat::ul197_fryer_latching().expect("ul197");
    let mut state = HighLimitState::healthy(450.0).expect("s0");
    let stale = HighLimitState {
        tripped: true,
        last_temp_k: 999.0,
        temp_rate_k_s: -50.0,
        trip_count: 99,
    };

    with_cx(|cx| {
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s: 1.0,
            inputs: &[460.0],
        };
        check_component(&ul197, &case, cx).expect("HighLimitThermostat conformance");
        check_port_tangent(&ul197, &case, 1.0e-7, 1.0e-9, cx).expect("HighLimitThermostat tangent");

        // Ramp at +10 K/s from 450 K -> 460 K in 1 s.
        let mut next = stale.clone();
        let mut out = [0.0; 2];
        ul197
            .propose(&state, 1.0, &[460.0], &mut next, &mut out, cx)
            .expect("step 1");
        assert_eq!(out, [1.0, 0.0]);
        state = next;

        // Exact next_event_s prediction: (505.372222... - 460.0) / 10.0 = 4.537222... s!
        let dt_to_trip = ul197.next_event_s(&state).expect("crossing predicted");
        assert_close(
            dt_to_trip,
            (UL197_FRYER_HIGH_LIMIT_K - 460.0) / 10.0,
            1.0e-12,
            "exact UL197 crossing time",
        );

        // Land exactly on trip temperature using predicted dt_to_trip.
        let mut tripped_state = stale.clone();
        ul197
            .propose(
                &state,
                dt_to_trip,
                &[460.0 + 10.0 * dt_to_trip],
                &mut tripped_state,
                &mut out,
                cx,
            )
            .expect("step to trip");
        assert!(tripped_state.tripped);
        assert_eq!(tripped_state.trip_count, 1);
        assert_eq!(out, [0.0, 1.0]);

        // Cooling down to 350 K does NOT reset a latching UL 197 thermostat!
        let mut cooled = stale.clone();
        ul197
            .propose(&tripped_state, 10.0, &[350.0], &mut cooled, &mut out, cx)
            .expect("cooled latch");
        assert!(cooled.tripped);
        assert_eq!(out, [0.0, 1.0]);

        // Codec roundtrip.
        let mut words = Vec::new();
        assert!(ul197.encode_state(&cooled, &mut words));
        assert_eq!(ul197.decode_state(&words), Some(cooled));
    });

    // 2. Deadband hysteretic thermostat (trip 480 K, reset 460 K).
    let db = HighLimitThermostat::deadband(480.0, 460.0).expect("deadband");
    assert!(matches!(
        HighLimitThermostat::deadband(480.0, 480.0),
        Err(KitchenElementError::Parameter { .. })
    ));
    with_cx(|cx| {
        let mut s = HighLimitState::healthy(470.0).expect("s");
        let mut n = s.clone();
        let mut out = [0.0; 2];
        // Cross above 480 K -> trips.
        db.propose(&s, 1.0, &[485.0], &mut n, &mut out, cx)
            .expect("trip");
        assert!(n.tripped);
        s = n.clone();
        // Cool to 470 K (inside deadband 460..480) -> stays tripped, predicts reset crossing!
        db.propose(&s, 1.0, &[470.0], &mut n, &mut out, cx)
            .expect("cool");
        assert!(n.tripped);
        let dt_reset = db.next_event_s(&n).expect("reset crossing");
        assert_close(dt_reset, 10.0 / 15.0, 1.0e-12, "deadband reset crossing");
        s = n.clone();
        // Cool to 460 K -> resets cleanly.
        db.propose(&s, dt_reset, &[460.0], &mut n, &mut out, cx)
            .expect("reset");
        assert!(!n.tripped);
        assert_eq!(out, [1.0, 0.0]);
    });
}

#[test]
fn dry_boil_cutoff_hysteresis_next_event_conformance_and_codec() {
    let cutoff = DryBoilCutoff::new(0.25, 0.60, 415.0, 385.0, false).expect("cutoff");
    let mut state = DryBoilState::healthy(2.0, 373.0).expect("s0");
    let stale = DryBoilState {
        tripped: true,
        diagnostic_code: 3,
        last_mass_kg: 99.0,
        mass_rate_kg_s: 12.0,
        last_temp_k: 900.0,
        temp_rate_k_s: -8.0,
    };

    with_cx(|cx| {
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s: 1.0,
            inputs: &[1.5, 375.0],
        };
        check_component(&cutoff, &case, cx).expect("DryBoilCutoff conformance");
        check_port_tangent(&cutoff, &case, 1.0e-7, 1.0e-9, cx).expect("DryBoilCutoff tangent");

        let mut next = stale.clone();
        let mut out = [0.0; 2];
        // Boil off at -0.5 kg/s (from 2.0 -> 1.5 in 1 s), T rising +2 K/s (373 -> 375 K).
        cutoff
            .propose(&state, 1.0, &[1.5, 375.0], &mut next, &mut out, cx)
            .expect("boil step");
        assert_eq!(out, [1.0, 0.0]);
        state = next;

        // Low-mass crossing: (1.5 - 0.25) / 0.5 = 2.5 s (earlier than temp crossing 20 s!).
        let dt_evt = cutoff.next_event_s(&state).expect("mass crossing");
        assert_close(dt_evt, 2.5, 1.0e-12, "earliest dry-boil event");

        // Land at low mass -> trips with diagnostic_code == 1 (low_mass).
        let mut tripped = stale.clone();
        cutoff
            .propose(&state, dt_evt, &[0.25, 380.0], &mut tripped, &mut out, cx)
            .expect("trip");
        assert!(tripped.tripped);
        assert_eq!(tripped.diagnostic_code, 1);
        assert_eq!(out, [0.0, 1.0]);

        // Codec roundtrip.
        let mut words = Vec::new();
        assert!(cutoff.encode_state(&tripped, &mut words));
        assert_eq!(cutoff.decode_state(&words), Some(tripped));
    });
}

// ===========================================================================
// 7. BreakerPanelComponent: 1-phase vs 3-phase (sqrt(3)*V*I*0.80), NEC 210.20,
//    voltage sag, inverse-time I^2*t trip, NaN/phase refusal, conformance & codec
// ===========================================================================

#[test]
fn breaker_panel_single_vs_three_phase_nec21020_i2t_trip_and_codec() {
    // Planted negative: phases must be 1 or 3.
    assert!(matches!(
        BreakerPanelComponent::new(2, 208.0, 200.0, 0.01, 2, 1.0e5, 8.0, 60.0),
        Err(KitchenElementError::InvalidPhases { phases: 2 })
    ));

    let p1 = BreakerPanelComponent::new(1, 208.0, 200.0, 0.015, 3, 5.0e4, 8.0, 60.0).expect("1ph");
    let p3 = BreakerPanelComponent::new(3, 208.0, 200.0, 0.015, 3, 5.0e4, 8.0, 60.0).expect("3ph");

    // Exact NEC 210.20 continuous load ratings:
    //   1-phase: V * I * 0.80 = 208 * 200 * 0.80 = 33,280 W
    //   3-phase: sqrt(3) * V * I * 0.80 = 57,642.65087589... W (fixes FLDT's -42.3% bug!)
    assert_close(
        p1.nec_210_20_continuous_limit_w(),
        208.0 * 200.0 * 0.80,
        1.0e-11,
        "1-phase NEC 210.20",
    );
    assert_close(
        p3.nec_210_20_continuous_limit_w(),
        det::sqrt(3.0) * 208.0 * 200.0 * 0.80,
        1.0e-10,
        "3-phase NEC 210.20",
    );
    assert_close(
        p3.nec_210_20_continuous_limit_w() / p1.nec_210_20_continuous_limit_w(),
        det::sqrt(3.0),
        1.0e-12,
        "3ph/1ph ratio == sqrt(3)",
    );

    let state0 = BreakerPanelState::closed(208.0).expect("s0");
    let stale = BreakerPanelState {
        thermal_memory_a2_s: 9999.0,
        tripped: true,
        nec_warning: true,
        bus_voltage_v: 12.0,
        last_total_current_a: 777.0,
    };

    with_cx(|cx| {
        // Conformance + tangent at interior normal load (120 A across 3 branches).
        let case = Case {
            state: &state0,
            stale: &stale,
            dt_s: 1.0,
            inputs: &[40.0, 50.0, 30.0],
        };
        check_component(&p3, &case, cx).expect("BreakerPanelComponent conformance");
        check_port_tangent(&p3, &case, 1.0e-7, 1.0e-7, cx).expect("BreakerPanelComponent tangent");

        // NEC 210.20 80% warning: 170 A > 160 A (= 0.80 * 200 A), below 200 A trip rating.
        let mut s_warn = stale.clone();
        let mut out = [0.0; 5];
        p3.propose(&state0, 1.0, &[60.0, 60.0, 50.0], &mut s_warn, &mut out, cx)
            .expect("warn step");
        assert!(s_warn.nec_warning);
        assert!(!s_warn.tripped);
        assert_eq!(out[3], 1.0);
        assert_eq!(out[4], 0.0);
        // Verify voltage sag: V_bus = 208 - sqrt(3) * 0.015 * 170.
        assert_close(
            out[0],
            208.0 - det::sqrt(3.0) * 0.015 * 170.0,
            1.0e-12,
            "3-phase voltage sag",
        );

        // Sustained overload at 250 A (> 200 A): excess I^2 - I_r^2 = 62500 - 40000 = 22500 A^2.
        // Thermal trip threshold = 50,000 A^2 s -> exact trip time = 50000 / 22500 = 2.2222... s!
        let mut s_cur = state0.clone();
        p3.propose(
            &s_cur,
            1.0,
            &[100.0, 100.0, 50.0],
            &mut s_warn,
            &mut out,
            cx,
        )
        .expect("overload 1s");
        assert!(!s_warn.tripped);
        assert_close(
            s_warn.thermal_memory_a2_s,
            22_500.0,
            1.0e-9,
            "I^2 t after 1 s",
        );
        let dt_rem = p3.next_event_s(&s_warn).expect("remaining trip time");
        assert_close(
            dt_rem,
            27_500.0 / 22_500.0,
            1.0e-12,
            "exact inverse-time remaining",
        );

        // Advance past threshold -> deterministic trip_event = 1.0 and zero bus power!
        s_cur = s_warn.clone();
        p3.propose(
            &s_cur,
            dt_rem + 1.0e-6,
            &[100.0, 100.0, 50.0],
            &mut s_warn,
            &mut out,
            cx,
        )
        .expect("trip step");
        assert!(s_warn.tripped);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[2], 0.0);
        assert_eq!(out[4], 1.0);

        // Planted negative: NaN or negative branch current refused.
        assert!(matches!(
            p3.propose(
                &state0,
                1.0,
                &[f64::NAN, 10.0, 10.0],
                &mut s_warn,
                &mut out,
                cx
            ),
            Err(KitchenElementError::Parameter { .. })
        ));
        assert!(matches!(
            p3.propose(&state0, 1.0, &[-5.0, 10.0, 10.0], &mut s_warn, &mut out, cx),
            Err(KitchenElementError::Parameter { .. })
        ));

        // State codec roundtrip.
        let mut words = Vec::new();
        assert!(p3.encode_state(&s_warn, &mut words));
        assert_eq!(p3.decode_state(&words), Some(s_warn));
    });
}

// ===========================================================================
// 8. UtilityDemandMeterComponent: exact 15-min (900 s) rolling window pulse
//    train + 60 s 36 kW booster spike + conformance & codec
// ===========================================================================

#[test]
fn utility_demand_meter_exact_15min_rolling_window_booster_spike_conformance_and_codec() {
    let meter = UtilityDemandMeterComponent::standard_15min().expect("meter");
    assert_eq!(meter.window_s(), 900.0);

    let mut state = UtilityDemandMeterState::zero();
    let stale = UtilityDemandMeterState {
        window_segments: vec![(12.0, 99.0)],
        rolling_demand_kw: 77.0,
        peak_demand_kw: 88.0,
        cumulative_kwh: 66.0,
        cumulative_gas_m3: 55.0,
        cumulative_gas_therms: 44.0,
    };

    with_cx(|cx| {
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s: 30.0,
            inputs: &[25.0, 0.01],
        };
        check_component(&meter, &case, cx).expect("UtilityDemandMeter conformance");
        check_port_tangent(&meter, &case, 1.0e-7, 1.0e-9, cx).expect("UtilityDemandMeter tangent");

        let mut next = stale.clone();
        let mut out = [0.0; 5];

        // Phase 1: 900 s (15 min) steady 10.0 kW kitchen baseload + 0.005 m^3/s NG (in 30 s steps).
        for _ in 0..30 {
            meter
                .propose(&state, 30.0, &[10.0, 0.005], &mut next, &mut out, cx)
                .expect("base step");
            state = next.clone();
        }
        assert_close(out[0], 10.0, 1.0e-12, "steady 15-min rolling demand");
        assert_close(out[1], 10.0, 1.0e-12, "steady peak demand");
        assert_close(out[2], 2.5, 1.0e-12, "10 kW * 0.25 h = 2.5 kWh");
        assert_close(out[3], 4.5, 1.0e-12, "0.005 m^3/s * 900 s = 4.5 m^3");
        assert_close(out[4], 4.5 * NG_THERMS_PER_M3, 1.0e-12, "therms");

        // Phase 2: 60 s dish-pit 36.0 kW booster heater spike (total = 46.0 kW) in two 30 s steps.
        // Analytical 15-min rolling avg = (840 * 10 + 60 * 46) / 900 = 12.4 kW!
        for _ in 0..2 {
            meter
                .propose(&state, 30.0, &[46.0, 0.005], &mut next, &mut out, cx)
                .expect("booster step");
            state = next.clone();
        }
        assert_close(
            out[0],
            12.4,
            1.0e-12,
            "60 s 36 kW booster spike rolling avg",
        );
        assert_close(out[1], 12.4, 1.0e-12, "new peak latched at 12.4 kW");

        // Phase 3: 840 s back at 10.0 kW -> spike is still inside the 900 s trailing window!
        for _ in 0..28 {
            meter
                .propose(&state, 30.0, &[10.0, 0.0], &mut next, &mut out, cx)
                .expect("post-spike inside window");
            state = next.clone();
        }
        assert_close(
            out[0],
            12.4,
            1.0e-12,
            "spike still fully inside 900 s window",
        );

        // Phase 4: another 30 s at 10.0 kW -> half the 60 s spike exits window -> 11.2 kW!
        meter
            .propose(&state, 30.0, &[10.0, 0.0], &mut next, &mut out, cx)
            .expect("half spike exits");
        state = next.clone();
        assert_close(out[0], 11.2, 1.0e-12, "half spike exited -> 11.2 kW");
        assert_close(out[1], 12.4, 1.0e-12, "peak demand remains 12.4 kW");

        // Phase 5: final 30 s at 10.0 kW -> spike completely exited -> 10.0 kW!
        meter
            .propose(&state, 30.0, &[10.0, 0.0], &mut next, &mut out, cx)
            .expect("spike exited");
        state = next.clone();
        assert_close(out[0], 10.0, 1.0e-12, "spike fully exited -> 10.0 kW");
        assert_close(out[1], 12.4, 1.0e-12, "peak stays 12.4 kW");

        // Codec roundtrip including window_segments.
        let mut words = Vec::new();
        assert!(meter.encode_state(&state, &mut words));
        assert_eq!(meter.decode_state(&words), Some(state));
    });
}

#[test]
fn utility_meter_latches_interior_peak_and_differentiates_the_active_window() {
    let meter = UtilityDemandMeterComponent::standard_15min().expect("meter");
    with_cx(|cx| {
        let step = |old: &UtilityDemandMeterState, dt_s, kw| {
            let mut new = UtilityDemandMeterState::zero();
            meter
                .propose(old, dt_s, &[kw, 0.0], &mut new, &mut [0.0; 5], cx)
                .unwrap();
            new
        };

        // At t=900 s the window contains 600 s at 12 kW and 300 s at 6 kW.
        // When the first segment begins to expire, the average falls again.
        let old = step(&UtilityDemandMeterState::zero(), 600.0, 12.0);
        for dt_s in [600.0, 900.0, 1_800.0] {
            let coarse = step(&old, dt_s, 6.0);
            let at_peak = step(&old, 300.0, 6.0);
            let refined = step(&at_peak, dt_s - 300.0, 6.0);
            assert_close(coarse.peak_demand_kw, 10.0, 1.0e-12, "peak at t=900");
            assert_eq!(coarse, refined);

            let case = Case {
                state: &old,
                stale: &coarse,
                dt_s,
                inputs: &[6.0, 0.01],
            };
            check_port_tangent(&meter, &case, 1.0e-7, 1.0e-8, cx).expect("interior peak tangent");
            let mut jv = [0.0; 5];
            meter
                .jvp(&old, dt_s, case.inputs, &[1.0, 0.0], &mut jv, cx)
                .unwrap();
            assert_close(jv[1], 300.0 / 900.0, 1.0e-12, "peak sensitivity");
        }
    });
}

// ===========================================================================
// 9. GasManifoldComponent: monotonic Darcy-Weisbach pressure drop & burner BTU
//    droop across 1..6 parallel valves (NG 7"->4" W.C. & LPG 11"->10" W.C.)
// ===========================================================================

#[test]
fn gas_manifold_monotonic_darcy_weisbach_pressure_drop_and_btu_droop_ng_and_lpg() {
    // 6 commercial appliance branches on an undersized 3/4" (20.93 mm ID), 18 m black-steel header:
    // Each branch ~45 kW (~153,000 BTU/hr) at 4" W.C. (995.36 Pa):
    //   Q_branch = 45e3 / 38.3e6 = 0.001175 m^3/s => kv = Q / sqrt(995.36) = 3.724e-5
    let ng_kv = vec![3.724e-5; 6];
    let ng = GasManifoldComponent::standard(GasFuel::NaturalGas, 0.020_93, 18.0, ng_kv)
        .expect("ng manifold");
    let ng_s0 = GasManifoldState::quiescent(4.0).expect("s0");
    let ng_stale = GasManifoldState {
        manifold_pressure_pa: 123.0,
        header_pressure_drop_pa: 456.0,
        total_flow_m3_s: 9.0,
        cumulative_gas_m3: 88.0,
        btu_droop_fraction: 0.5,
    };

    with_cx(|cx| {
        // Conformance + tangent in active droop regime (all 6 valves at 0.5).
        let case = Case {
            state: &ng_s0,
            stale: &ng_stale,
            dt_s: 1.0,
            inputs: &[0.5; 6],
        };
        check_component(&ng, &case, cx).expect("GasManifold NG conformance");
        check_port_tangent(&ng, &case, 1.0e-5, 1.0e-7, cx).expect("GasManifold NG tangent");

        // Sweep 0..=6 parallel valves open and verify strictly monotonic header
        // pressure drop and non-decreasing BTU droop as valves open!
        let mut prev_drop_wc = -1.0_f64;
        let mut prev_p_man_wc = 100.0_f64;
        let mut prev_branch_power = f64::INFINITY;
        let mut last_state = ng_s0.clone();

        for open_count in 1..=6 {
            let mut valves = [0.0; 6];
            for slot in valves.iter_mut().take(open_count) {
                *slot = 1.0;
            }
            let mut next = ng_stale.clone();
            let mut out = [0.0; 10];
            ng.propose(&ng_s0, 1.0, &valves, &mut next, &mut out, cx)
                .expect("ng sweep");
            let p_man_wc = out[0];
            let drop_wc = out[1];
            let branch_0_w = out[4];

            assert!(
                drop_wc > prev_drop_wc,
                "header pressure drop must increase monotonically: open={open_count}, {drop_wc} <= {prev_drop_wc}"
            );
            assert!(
                p_man_wc <= prev_p_man_wc + 1.0e-12,
                "manifold pressure must not rise as more valves open"
            );
            assert!(
                branch_0_w <= prev_branch_power + 1.0e-9,
                "single-burner BTU power must droop or stay flat as parallel valves open"
            );
            prev_drop_wc = drop_wc;
            prev_p_man_wc = p_man_wc;
            prev_branch_power = branch_0_w;
            last_state = next;
        }
        // At full 6-branch firing (~270 kW nominal on 3/4" x 18 m header),
        // header drop exceeds 3" W.C. margin (7" - 4") so real BTU droop occurs!
        assert!(
            prev_drop_wc > 3.0,
            "6-branch load on 3/4\" header must exceed 3\" W.C. margin, got {prev_drop_wc:.3}\" W.C."
        );
        assert!(
            prev_p_man_wc < 4.0,
            "manifold pressure must droop below 4.0\" W.C., got {prev_p_man_wc:.3}\" W.C."
        );
        assert!(
            last_state.btu_droop_fraction > 0.05,
            "real burner BTU droop expected, got {:.4}",
            last_state.btu_droop_fraction
        );

        // State codec roundtrip.
        let mut words = Vec::new();
        assert!(ng.encode_state(&last_state, &mut words));
        assert_eq!(ng.decode_state(&words), Some(last_state));
    });

    // LPG preset: 11" W.C. supply regulated to 10" W.C. manifold (only 1" W.C. headroom!).
    // Each branch ~50 kW at 10" W.C. (2488.4 Pa): Q = 50e3 / 93.2e6 = 5.365e-4 => kv = 1.075e-5.
    let lpg_kv = vec![1.075e-5; 6];
    let lpg = GasManifoldComponent::standard(GasFuel::PropaneLpg, 0.020_93, 25.0, lpg_kv)
        .expect("lpg manifold");
    let lpg_s0 = GasManifoldState::quiescent(10.0).expect("lpg s0");
    assert_close(
        lpg_s0.manifold_pressure_pa,
        10.0 * INCHES_WC_TO_PA,
        1.0e-12,
        "LPG 10\" W.C.",
    );

    with_cx(|cx| {
        let mut next = lpg_s0.clone();
        let mut out_1 = [0.0; 10];
        let mut out_6 = [0.0; 10];
        lpg.propose(
            &lpg_s0,
            1.0,
            &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &mut next,
            &mut out_1,
            cx,
        )
        .expect("lpg 1 valve");
        lpg.propose(&lpg_s0, 1.0, &[1.0; 6], &mut next, &mut out_6, cx)
            .expect("lpg 6 valves");
        assert!(
            out_6[1] > out_1[1],
            "LPG header pressure drop increases with 6 valves"
        );
        assert!(
            out_6[0] < out_1[0],
            "LPG manifold droops below 10\" W.C. under 6-branch load: 1-valve={:.3}, 6-valve={:.3}",
            out_1[0],
            out_6[0]
        );
        assert!(
            out_6[4] < out_1[4],
            "LPG branch 0 power droops under 6-branch load"
        );
    });
}

#[test]
fn external_lowering_plugin_registers_kitchen_interface_outside_fs_system() {
    use fs_system::lowering::owners::facility::{
        KITCHEN_MODULATED_CONDUCTANCE_FAMILY, MODULATED_CONDUCTANCE_COMPONENT,
        register_facility_components as register_kitchen_components,
    };
    use fs_system::lowering::{InterfaceKindTag, InterfaceLoweringKey, LoweringRegistry};

    let mut registry = LoweringRegistry::new();
    register_kitchen_components(&mut registry)
        .expect("external fs-kitchen plugin must register cleanly into LoweringRegistry");

    let key = InterfaceLoweringKey::new(
        InterfaceKindTag::ThermalContact,
        KITCHEN_MODULATED_CONDUCTANCE_FAMILY,
    );
    assert!(
        registry.registered_interface_keys().contains(&&key),
        "expected external kitchen-modulated-conductance interface slot in LoweringRegistry"
    );
    let slot = format!("interface:{key}");
    let comps = registry
        .declared_components()
        .get(&slot)
        .expect("declared component entry for external kitchen interface");
    assert_eq!(comps, &[MODULATED_CONDUCTANCE_COMPONENT.to_owned()]);
    assert!(
        registry
            .oracle_table()
            .require_validated(MODULATED_CONDUCTANCE_COMPONENT)
            .is_ok(),
        "external kitchen component oracle row must be validated"
    );
}

#[test]
fn product_registry_lowers_both_modulated_conductance_families_by_default() {
    use fs_system::lowering::owners::facility::{
        KITCHEN_MODULATED_CONDUCTANCE_FAMILY, MODULATED_CONDUCTANCE_COMPONENT,
        MODULATED_CONDUCTANCE_FAMILY,
    };
    use fs_system::lowering::owners::try_register_owner_defaults;
    use fs_system::lowering::{InterfaceKindTag, InterfaceLoweringKey, LoweringRegistry};

    // The registry fs-cli and fs-runtime build: kernel defaults plus owners.
    let mut registry = LoweringRegistry::with_kernel_defaults();
    let row = registry
        .oracle_table()
        .require_validated_type::<ModulatedConductance>()
        .expect("conductance evidence must exist before registration")
        .clone();
    try_register_owner_defaults(&mut registry)
        .expect("owner defaults, facility included, must register cleanly");
    assert_eq!(
        registry.oracle_table().get(MODULATED_CONDUCTANCE_COMPONENT),
        Some(&row)
    );
    for family in [
        MODULATED_CONDUCTANCE_FAMILY,
        KITCHEN_MODULATED_CONDUCTANCE_FAMILY,
    ] {
        let key = InterfaceLoweringKey::new(InterfaceKindTag::ThermalContact, family);
        assert!(
            registry.registered_interface_keys().contains(&&key),
            "the product registry must lower {family} without an external plugin"
        );
        let comps = registry
            .declared_components()
            .get(&format!("interface:{key}"))
            .expect("declared component entry for the facility interface");
        assert_eq!(comps, &[MODULATED_CONDUCTANCE_COMPONENT.to_owned()]);
    }
}
