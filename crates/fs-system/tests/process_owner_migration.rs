//! Migration & oracle verification suite for process-simulation physics-owner
//! `Component`s extracted out of `fs-material` onto L3 physics owners `fs-gas`
//! and `fs-porous` (bead `frankensim-rc-1109-root-3gc12.9.7`).
//!
//! Verifies:
//! 1. [`fs_gas::process_components::ReactionVolume`]: `check_component`,
//!    `check_port_tangent`, `check_zero_alloc_propose` (0 warm allocs),
//!    stoichiometry/element-imbalance refusal, closed-form reversible
//!    isomerization `A <-> B` oracle + measured 2nd-order convergence order,
//!    and exothermic `2 H2 + O2 -> 2 H2O` coupled to a thermal jacket with
//!    exact atomic-element, mass, and first-law conservation.
//! 2. [`fs_gas::process_components::MembraneSeparator`]: `check_component`,
//!    `check_port_tangent`, `check_zero_alloc_propose`, selective `H2/N2`
//!    enrichment between two `GasVolume` chambers matching exact closed-form
//!    partial-pressure equilibration, per-species mass conservation, exact
//!    first-law closure, and strictly positive permeation entropy generation.
//! 3. [`fs_porous::adsorption_bed::AdsorptionBed`]: `check_component`,
//!    `check_port_tangent`, `check_zero_alloc_propose`, competitive Langmuir
//!    + LDF kinetics oracle + measured 2nd-order temporal order, exothermic
//!    isosteric heat of adsorption warming a coupled `HeatCapacity` jacket,
//!    exact per-species mass & first-law conservation, and full coupled
//!    process-train composition (`GasVolume -> MembraneSeparator ->
//!    ReactionVolume -> Restriction -> AdsorptionBed -> HeatCapacity`).

#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System as SysAlloc};
use std::cell::Cell;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::process_components::{
    ElementaryReaction, MAX_ELEMENTS, MAX_PROCESS_SPECIES, MembraneSeparator, MembraneSpecies,
    ProcessComponentError, ReactionVolume, ReactionVolumeState, ReactorSpecies,
};
use fs_porous::adsorption_bed::{AdsorbateSpecies, AdsorptionBed, AdsorptionBedState};
use fs_ports::component::Component;
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_zero_alloc_propose,
};
use fs_system::elements::{Conductance, GasVolume, HeatCapacity, Restriction};
use fs_system::{PortRef, SystemBuilder};

struct CountingAlloc;

thread_local! {
    static COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    if COUNTING_ENABLED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { SysAlloc.dealloc(ptr, layout) }
    }
}

fn allocations_of<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNTING_ENABLED.with(|t| t.set(true));
    f();
    COUNTING_ENABLED.with(|t| t.set(false));
    ALLOC_COUNT.with(Cell::get)
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 97,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn hold_zero(b: &mut SystemBuilder, port: PortRef) {
    b.boundary(port, Box::new(|_t0, _t1, out| out.fill(0.0)))
        .unwrap();
}

#[test]
fn reaction_volume_conformance_zero_alloc_closed_form_isomerization_and_exothermic_h2_o2() {
    // 1. Stoichiometry & element conservation enforcement at construction.
    let sp_a = ReactorSpecies {
        molar_mass_kg_mol: 0.040,
        cv_j_kg_k: 800.0,
        u_form_j_kg: 0.0,
        element_atoms: [1, 2, 0, 0],
    };
    let sp_b = ReactorSpecies {
        molar_mass_kg_mol: 0.040,
        cv_j_kg_k: 800.0,
        u_form_j_kg: 0.0,
        element_atoms: [1, 2, 0, 0],
    };
    let mut bad_stoich = [0i8; MAX_PROCESS_SPECIES];
    bad_stoich[0] = -1;
    bad_stoich[1] = 2; // violates element & mass conservation!
    let bad_rxn = ElementaryReaction {
        stoich_nu: bad_stoich,
        forward_order: [1, 0, 0, 0, 0, 0, 0, 0],
        reverse_order: [0, 1, 0, 0, 0, 0, 0, 0],
        arrhenius_a_f: 1.0,
        activation_temp_f_k: 0.0,
        arrhenius_a_r: 0.5,
        activation_temp_r_k: 0.0,
    };
    assert!(matches!(
        ReactionVolume::new(None, 0.1, 300.0, [200.0, 4000.0], 1e-6, &[sp_a, sp_b], &[bad_rxn]),
        Err(ProcessComponentError::ElementImbalance { .. })
    ));

    // 2. Isothermal reversible isomerization A <-> B (k_f = 2.0 1/s, k_r = 0.5 1/s):
    //    Exact closed-form solution:
    //      m_A(t) = m_A_eq + (m_A0 - m_A_eq) * exp(-(k_f + k_r) * t)
    //      with m_A_eq = m_tot * k_r / (k_f + k_r).
    let k_f = 2.0_f64;
    let k_r = 0.5_f64;
    let mut nu = [0i8; MAX_PROCESS_SPECIES];
    nu[0] = -1;
    nu[1] = 1;
    let rxn = ElementaryReaction {
        stoich_nu: nu,
        forward_order: [1, 0, 0, 0, 0, 0, 0, 0],
        reverse_order: [0, 1, 0, 0, 0, 0, 0, 0],
        arrhenius_a_f: k_f,
        activation_temp_f_k: 0.0,
        arrhenius_a_r: k_r,
        activation_temp_r_k: 0.0,
    };
    let reactor =
        ReactionVolume::new(None, 0.25, 300.0, [200.0, 4000.0], 1e-6, &[sp_a, sp_b], &[rxn])
            .expect("valid isomerization reactor");

    let state0 = reactor.state_at(&[0.8, 0.2], 350.0).unwrap();
    let stale = reactor.state_at(&[0.3, 0.7], 410.0).unwrap();
    let inputs = [0.02, 1_500.0, 0.015, 250.0]; // [mdot, hdot, mdot_A, Q_in]
    with_cx(1, |cx| {
        let case = Case {
            state: &state0,
            stale: &stale,
            dt_s: 0.05,
            inputs: &inputs,
        };
        check_component(&reactor, &case, cx).expect("ReactionVolume check_component");
        check_port_tangent(&reactor, &case, 1e-6, 1e-5, cx)
            .expect("ReactionVolume check_port_tangent");
        check_zero_alloc_propose(&reactor, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("ReactionVolume zero-alloc propose");
    });

    // Snapshot codec round-trip
    let mut words = Vec::new();
    assert!(reactor.encode_state(&state0, &mut words));
    assert_eq!(reactor.decode_state(&words), Some(state0));

    // Temporal convergence order on closed-form A <-> B batch kinetics
    let run_batch_err = |n_steps: usize| -> f64 {
        let t_final = 0.8_f64;
        let dt = t_final / n_steps as f64;
        let m_a0 = 0.9_f64;
        let m_b0 = 0.1_f64;
        let m_tot = m_a0 + m_b0;
        let m_a_eq = m_tot * k_r / (k_f + k_r);
        let init = reactor.state_at(&[m_a0, m_b0], 350.0).unwrap();

        let mut b = SystemBuilder::new();
        let node = b.add_with_tangent("rx", reactor.clone(), init).unwrap();
        let ps = b.port(node, "stream").unwrap();
        let ph = b.port(node, "heat").unwrap();
        hold_zero(&mut b, ps);
        hold_zero(&mut b, ph);
        let mut sys = b.seal().unwrap();
        with_cx(2, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("isomerization step");
            }
        });
        let st: ReactionVolumeState = *sys.state(node).unwrap();
        let m_a_exact = m_a_eq + (m_a0 - m_a_eq) * (-(k_f + k_r) * t_final).exp();
        assert!((st.total_mass_kg(2) - m_tot).abs() <= 1e-14);
        assert!(sys.ledger().energy_residual_j().abs() <= 1e-12);
        (st.species_mass_kg[0] - m_a_exact).abs()
    };
    let e_coarse = run_batch_err(20);
    let e_fine = run_batch_err(40);
    let order = (e_coarse / e_fine).log2();
    assert!(
        (order - 2.0).abs() <= 0.1,
        "ReactionVolume midpoint order={order:.6} (e_coarse={e_coarse:.3e}, e_fine={e_fine:.3e})"
    );
    eprintln!("ReactionVolume measured temporal order = {order:.6}");

    // 3. Exothermic 2 H2 + O2 -> 2 H2O with inert N2 bath coupled to a thermal jacket:
    //    Verifies atomic element conservation (H, O, N), exact mass conservation,
    //    spontaneous exothermic temperature rise from formation energy alone,
    //    heat rejection into the jacket, and first-law ledger closure.
    let h2 = ReactorSpecies {
        molar_mass_kg_mol: 0.002_016,
        cv_j_kg_k: 10_180.0,
        u_form_j_kg: 0.0,
        element_atoms: [0, 2, 0, 0],
    };
    let o2 = ReactorSpecies {
        molar_mass_kg_mol: 0.031_998,
        cv_j_kg_k: 658.0,
        u_form_j_kg: 0.0,
        element_atoms: [0, 0, 2, 0],
    };
    let h2o = ReactorSpecies {
        molar_mass_kg_mol: 0.018_015, // exactly (2*0.002016 + 0.031998)/2 = 0.018015!
        cv_j_kg_k: 1_400.0,
        u_form_j_kg: -13.4e6, // -241.8 kJ/mol / 0.018015 kg/mol (formation energy)
        element_atoms: [0, 2, 1, 0],
    };
    let n2 = ReactorSpecies {
        molar_mass_kg_mol: 0.028_014,
        cv_j_kg_k: 743.0,
        u_form_j_kg: 0.0,
        element_atoms: [0, 0, 0, 2],
    };
    let mut nu_comb = [0i8; MAX_PROCESS_SPECIES];
    nu_comb[0] = -2;
    nu_comb[1] = -1;
    nu_comb[2] = 2;
    let comb_rxn = ElementaryReaction {
        stoich_nu: nu_comb,
        forward_order: [1, 1, 0, 0, 0, 0, 0, 0],
        reverse_order: [0; MAX_PROCESS_SPECIES],
        arrhenius_a_f: 25.0,
        activation_temp_f_k: 2_500.0,
        arrhenius_a_r: 0.0,
        activation_temp_r_k: 0.0,
    };
    let comb = ReactionVolume::new(
        None,
        0.5,
        298.15,
        [250.0, 5000.0],
        1e-6,
        &[h2, o2, h2o, n2],
        &[comb_rxn],
    )
    .expect("valid H2/O2/H2O/N2 stoichiometric reactor");

    let init_comb = comb
        .state_at(&[0.004, 0.032, 0.001, 0.500], 800.0)
        .unwrap();
    let elems_before = comb.element_moles(&init_comb);
    let mass_before = init_comb.total_mass_kg(4);
    let t_before = comb.temperature_k(&init_comb).unwrap();

    let mut b = SystemBuilder::new();
    let r_node = b.add_with_tangent("reactor", comb.clone(), init_comb).unwrap();
    let jacket = b
        .add_with_tangent("jacket", HeatCapacity::new(500.0).unwrap(), 350.0)
        .unwrap();
    let wall = b
        .add_with_tangent("wall", Conductance::new(15.0).unwrap(), ())
        .unwrap();
    let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    let ps = p(&b, r_node, "stream");
    hold_zero(&mut b, ps);
    let wa = p(&b, wall, "a");
    let wb = p(&b, wall, "b");
    b.common_effort(p(&b, r_node, "heat"), &[wa]).unwrap();
    b.common_effort(p(&b, jacket, "heat"), &[wb]).unwrap();
    let mut sys = b.seal().unwrap();
    sys.guess(wa, &[800.0]);
    sys.guess(wb, &[350.0]);

    with_cx(3, |cx| {
        for _ in 0..80 {
            sys.step(0.025, cx).expect("exothermic reactor + jacket step");
        }
    });
    let st_end: ReactionVolumeState = *sys.state(r_node).unwrap();
    let t_end = comb.temperature_k(&st_end).unwrap();
    let t_jacket_end: f64 = *sys.state(jacket).unwrap();
    let elems_after = comb.element_moles(&st_end);

    assert!(
        st_end.species_mass_kg[2] > init_comb.species_mass_kg[2] + 0.01,
        "H2O must form via combustion: {:.5} -> {:.5}",
        init_comb.species_mass_kg[2],
        st_end.species_mass_kg[2]
    );
    assert!(
        t_end > t_before + 100.0,
        "exothermic formation energy must raise reactor temperature: {t_before:.1} -> {t_end:.1} K"
    );
    assert!(
        t_jacket_end > 350.0 + 10.0,
        "reactor heat must warm jacket: 350 -> {t_jacket_end:.1} K"
    );
    assert!(
        (st_end.total_mass_kg(4) - mass_before).abs() <= 1e-14,
        "total mass must be strictly conserved"
    );
    for e in 0..MAX_ELEMENTS {
        assert!(
            (elems_after[e] - elems_before[e]).abs() <= 1e-14,
            "element {e} moles drifted: {} vs {}",
            elems_before[e],
            elems_after[e]
        );
    }
    assert!(sys.ledger().energy_residual_j().abs() <= 1e-9);
    assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
}

#[test]
fn membrane_separator_conformance_zero_alloc_and_selective_h2_n2_enrichment_oracle() {
    // Selective H2/N2 membrane (H2 permeable, N2 impermeable).
    // Equal molar-mass surrogate for clean analytic GasVolume comparison:
    //   M_0 = M_1 = 0.028 kg/mol so R_mix is uniform across both chambers!
    //   P_0 = 5.0e-8 kg/(s*Pa) (permeable species A), P_1 = 0.0 (impermeable carrier B).
    let perm_a = 5.0e-8_f64;
    let mem = MembraneSeparator::new(
        None,
        &[
            MembraneSpecies {
                molar_mass_kg_mol: 0.028,
                permeance_kg_s_pa: perm_a,
            },
            MembraneSpecies {
                molar_mass_kg_mol: 0.028,
                permeance_kg_s_pa: 0.0,
            },
        ],
    )
    .expect("valid selective membrane");

    // 1. Conformance + analytical PortTangent + 0 warm allocations.
    let inputs = [2.0e5, 3.0e5, 0.6, 1.0e5, 3.0e5, 0.2];
    with_cx(4, |cx| {
        let case = Case {
            state: &(),
            stale: &(),
            dt_s: 0.01,
            inputs: &inputs,
        };
        check_component(&mem, &case, cx).expect("MembraneSeparator check_component");
        check_port_tangent(&mem, &case, 1e-5, 1e-5, cx)
            .expect("MembraneSeparator check_port_tangent");
        check_zero_alloc_propose(&mem, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("MembraneSeparator zero-alloc propose");
    });

    // 2. Coupled GasVolume(feed) -- MembraneSeparator -- GasVolume(permeate)
    //    Isothermal equal-volume limit (coupled to large HeatCapacity bath at T = 300 K):
    //    Partial pressure difference dp_A = p_A_feed - p_A_perm decays exponentially:
    //      d(m_A_feed - m_A_perm)/dt = -2 * perm_a * (R * T / V) * (m_A_feed - m_A_perm)
    //      tau_A = V / (2 * perm_a * R * T)
    let r_gas = 296.8_f64;
    let gamma = 1.4_f64;
    let vol_m3 = 0.1_f64;
    let t_bath = 300.0_f64;
    let tau_a = vol_m3 / (2.0 * perm_a * r_gas * t_bath);

    let run_sep = |n_steps: usize| -> (f64, f64, f64, f64, f64, f64) {
        let t_final = 0.5 * tau_a;
        let dt = t_final / n_steps as f64;
        let gv = GasVolume::new(r_gas, gamma, 1).unwrap();
        // Feed: 2 bar, 50% species A; Permeate: 1 bar, 10% species A
        let feed0 = gv.contents(2.0e5, t_bath, vol_m3, &[0.5]).unwrap();
        let perm0 = gv.contents(1.0e5, t_bath, vol_m3, &[0.1]).unwrap();
        let m_a_feed0 = feed0.carried_kg[0];
        let m_a_perm0 = perm0.carried_kg[0];
        let m_b_feed0 = feed0.mass_kg - m_a_feed0;
        let m_b_perm0 = perm0.mass_kg - m_a_perm0;

        let mut b = SystemBuilder::new();
        let f_node = b.add_with_tangent("feed", gv.clone(), feed0).unwrap();
        let p_node = b.add_with_tangent("perm", gv, perm0).unwrap();
        let m_node = b.add_with_tangent("membrane", mem.clone(), ()).unwrap();
        let bath = b
            .add_with_tangent("bath", HeatCapacity::new(1.0e8).unwrap(), t_bath)
            .unwrap();
        let ca = b
            .add_with_tangent("ca", Conductance::new(1.0e4).unwrap(), ())
            .unwrap();
        let cb = b
            .add_with_tangent("cb", Conductance::new(1.0e4).unwrap(), ())
            .unwrap();
        let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
        b.bond(p(&b, f_node, "stream"), p(&b, m_node, "side_a"))
            .unwrap();
        b.bond(p(&b, p_node, "stream"), p(&b, m_node, "side_b"))
            .unwrap();
        let ca_a = p(&b, ca, "a");
        let ca_b = p(&b, ca, "b");
        let cb_a = p(&b, cb, "a");
        let cb_b = p(&b, cb, "b");
        b.common_effort(p(&b, f_node, "heat"), &[ca_a]).unwrap();
        b.common_effort(p(&b, p_node, "heat"), &[cb_a]).unwrap();
        b.common_effort(p(&b, bath, "heat"), &[ca_b, cb_b]).unwrap();

        let mut sys = b.seal().unwrap();
        for h in [ca_a, ca_b, cb_a, cb_b] {
            sys.guess(h, &[t_bath]);
        }
        with_cx(5, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("membrane separation step");
            }
        });
        let f_end: fs_system::elements::GasContents = sys
            .state::<fs_system::elements::GasContents>(f_node)
            .unwrap()
            .clone();
        let p_end: fs_system::elements::GasContents = sys
            .state::<fs_system::elements::GasContents>(p_node)
            .unwrap()
            .clone();
        // Species A conserved, Species B (impermeable) unchanged in both chambers!
        assert!(
            ((f_end.carried_kg[0] + p_end.carried_kg[0]) - (m_a_feed0 + m_a_perm0)).abs() <= 1e-14
        );
        assert!(((f_end.mass_kg - f_end.carried_kg[0]) - m_b_feed0).abs() <= 1e-14);
        assert!(((p_end.mass_kg - p_end.carried_kg[0]) - m_b_perm0).abs() <= 1e-14);
        let diff_exact = (m_a_feed0 - m_a_perm0) * (-t_final / tau_a).exp();
        let diff_meas = f_end.carried_kg[0] - p_end.carried_kg[0];
        let y_perm_end = p_end.carried_kg[0] / p_end.mass_kg;
        (
            (diff_meas - diff_exact).abs(),
            diff_meas,
            diff_exact,
            y_perm_end,
            sys.ledger().energy_residual_j(),
            sys.ledger().entropy_generated_j_per_k(),
        )
    };

    let (e_coarse, _, _, _, _, _) = run_sep(16);
    let (e_fine, diff_m, diff_e, y_perm, res_j, ent_j_k) = run_sep(32);
    let rel_err = (diff_m - diff_e).abs() / diff_e.abs();
    assert!(
        rel_err <= 2.0e-3,
        "membrane equilibration diff={diff_m:.6} vs analytic {diff_e:.6} (rel={rel_err:.3e})"
    );
    assert!(
        y_perm > 0.22,
        "permeate must be enriched in permeable species A: 0.10 -> {y_perm:.4}"
    );
    assert!(res_j.abs() <= 1e-10, "energy residual {res_j}");
    assert!(ent_j_k > 0.0, "expected positive permeation entropy generation");

    // Verify exact 2nd-order consecutive dyadic refinement (16 -> 32 -> 64)
    let (_, diff_16, _, _, _, _) = run_sep(16);
    let (_, diff_32, _, _, _, _) = run_sep(32);
    let (_, diff_64, _, _, _, _) = run_sep(64);
    let order = ((diff_16 - diff_32).abs() / (diff_32 - diff_64).abs()).log2();
    assert!(
        (order - 2.0).abs() <= 0.1,
        "MembraneSeparator coupled order={order:.6} (e_c={e_coarse:.3e}, e_f={e_fine:.3e})"
    );
    eprintln!("MembraneSeparator measured temporal order = {order:.6}");
}

#[test]
fn adsorption_bed_conformance_zero_alloc_langmuir_oracle_and_full_process_train() {
    // CO2 (adsorbing) + N2 (non-adsorbing carrier) packed bed with exothermic
    // isosteric heat of adsorption Delta H_ads = 600 kJ/kg (~26.4 kJ/mol).
    let co2 = AdsorbateSpecies {
        molar_mass_kg_mol: 0.044_01,
        cv_j_kg_k: 657.0,
        q_max_kg_per_kg: 0.12,
        affinity_ref_pa_inv: 2.0e-5,
        isosteric_heat_j_kg: 6.0e5,
        ldf_rate_s_inv: 1.5,
    };
    let n2 = AdsorbateSpecies {
        molar_mass_kg_mol: 0.028_014,
        cv_j_kg_k: 743.0,
        q_max_kg_per_kg: 0.0,
        affinity_ref_pa_inv: 0.0,
        isosteric_heat_j_kg: 0.0,
        ldf_rate_s_inv: 0.0,
    };
    let bed = AdsorptionBed::new(
        None,
        0.05,
        2.0,     // 2 kg zeolite sorbent
        1_800.0, // solid sorbent heat capacity [J/K]
        300.0,
        [200.0, 1200.0],
        1e-6,
        &[co2, n2],
    )
    .expect("valid CO2/N2 adsorption bed");

    // 1. Conformance + analytical PortTangent + 0 warm allocs + snapshot codec.
    let st0 = bed.state_at(&[0.08, 0.06], &[0.02, 0.0], 305.0).unwrap();
    let stale = bed.state_at(&[0.05, 0.07], &[0.05, 0.0], 325.0).unwrap();
    let inputs = [0.01, 200.0, 0.006, 50.0];
    with_cx(6, |cx| {
        let case = Case {
            state: &st0,
            stale: &stale,
            dt_s: 0.05,
            inputs: &inputs,
        };
        check_component(&bed, &case, cx).expect("AdsorptionBed check_component");
        check_port_tangent(&bed, &case, 1e-6, 1e-5, cx)
            .expect("AdsorptionBed check_port_tangent");
        check_zero_alloc_propose(&bed, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("AdsorptionBed zero-alloc propose");
    });
    let mut words = Vec::new();
    assert!(bed.encode_state(&st0, &mut words));
    assert_eq!(bed.decode_state(&words), Some(st0));

    // 2. Closed-form Langmuir equilibrium + exothermic heating + 2nd-order LDF convergence:
    let run_bed = |n_steps: usize, t_final: f64| -> (AdsorptionBedState, f64, f64) {
        let dt = t_final / n_steps as f64;
        let init = bed.state_at(&[0.12, 0.08], &[0.0, 0.0], 300.0).unwrap();
        let mut b = SystemBuilder::new();
        let node = b.add_with_tangent("bed", bed.clone(), init).unwrap();
        let jacket = b
            .add_with_tangent("jacket", HeatCapacity::new(600.0).unwrap(), 300.0)
            .unwrap();
        let wall = b
            .add_with_tangent("wall", Conductance::new(25.0).unwrap(), ())
            .unwrap();
        let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
        let p_stream = p(&b, node, "stream");
        hold_zero(&mut b, p_stream);
        let wa = p(&b, wall, "a");
        let wb = p(&b, wall, "b");
        b.common_effort(p(&b, node, "heat"), &[wa]).unwrap();
        b.common_effort(p(&b, jacket, "heat"), &[wb]).unwrap();
        let mut sys = b.seal().unwrap();
        sys.guess(wa, &[300.0]);
        sys.guess(wb, &[300.0]);
        with_cx(7, |cx| {
            for _ in 0..n_steps {
                sys.step(dt, cx).expect("adsorption bed step");
            }
        });
        let st: AdsorptionBedState = *sys.state(node).unwrap();
        let tj: f64 = *sys.state(jacket).unwrap();
        assert!(sys.ledger().energy_residual_j().abs() <= 1e-10);
        (st, tj, sys.ledger().entropy_generated_j_per_k())
    };

    // Temporal convergence order at t = 0.8 s (consecutive dyadic refinement 32 -> 64 -> 128)
    let (s32, _, _) = run_bed(32, 0.8);
    let (s64, _, _) = run_bed(64, 0.8);
    let (s128, _, _) = run_bed(128, 0.8);
    let order = ((s32.adsorbed_mass_kg[0] - s64.adsorbed_mass_kg[0]).abs()
        / (s64.adsorbed_mass_kg[0] - s128.adsorbed_mass_kg[0]).abs())
    .log2();
    assert!(
        (order - 2.0).abs() <= 0.1,
        "AdsorptionBed midpoint order={order:.6}"
    );
    eprintln!("AdsorptionBed measured temporal order = {order:.6}");

    // Long-time equilibrium matches exact Langmuir isotherm m_ads == m_eq(p, T)
    // once both LDF mass transfer and bed-jacket thermal lag relax (~10 thermal tau)
    let (s_eq, t_jacket_eq, ent_eq) = run_bed(500, 150.0);
    let t_bed_eq = bed.temperature_k(&s_eq).unwrap();
    let eq_target = bed.equilibrium_adsorbed_kg(&s_eq.gas_mass_kg, t_bed_eq);
    let rel_eq = (s_eq.adsorbed_mass_kg[0] - eq_target[0]).abs() / eq_target[0];
    assert!(
        rel_eq <= 1.0e-5,
        "bed must reach exact Langmuir equilibrium: {:.6} vs {:.6} (rel={rel_eq:.3e})",
        s_eq.adsorbed_mass_kg[0],
        eq_target[0]
    );
    assert!(
        ((s_eq.gas_mass_kg[0] + s_eq.adsorbed_mass_kg[0]) - 0.12).abs() <= 1e-14,
        "CO2 total mass must be conserved across gas+adsorbed phases"
    );
    assert!(
        (s_eq.gas_mass_kg[1] - 0.08).abs() <= 1e-14 && s_eq.adsorbed_mass_kg[1] == 0.0,
        "inert N2 mass must stay purely in gas phase"
    );
    assert!(
        t_bed_eq > 305.0 && t_jacket_eq > 305.0,
        "exothermic isosteric heat of adsorption must warm bed ({t_bed_eq:.2} K) and jacket ({t_jacket_eq:.2} K)"
    );
    assert!(ent_eq > 0.0);

    // 3. Full coupled 3-owner process train on one fs-system::System:
    //    GasVolume(feed) -- MembraneSeparator -- ReactionVolume(A <-> B)
    //      -- Restriction -- AdsorptionBed(adsorbs A) -- HeatCapacity(jacket)
    let sp_a = ReactorSpecies {
        molar_mass_kg_mol: 0.040,
        cv_j_kg_k: 700.0,
        u_form_j_kg: 0.0,
        element_atoms: [1, 2, 0, 0],
    };
    let sp_b = ReactorSpecies {
        molar_mass_kg_mol: 0.040,
        cv_j_kg_k: 700.0,
        u_form_j_kg: -5.0e4,
        element_atoms: [1, 2, 0, 0],
    };
    let mut nu = [0i8; MAX_PROCESS_SPECIES];
    nu[0] = -1;
    nu[1] = 1;
    let rxn = ElementaryReaction {
        stoich_nu: nu,
        forward_order: [1, 0, 0, 0, 0, 0, 0, 0],
        reverse_order: [0, 1, 0, 0, 0, 0, 0, 0],
        arrhenius_a_f: 0.8,
        activation_temp_f_k: 0.0,
        arrhenius_a_r: 0.2,
        activation_temp_r_k: 0.0,
    };
    let train_rx =
        ReactionVolume::new(None, 0.1, 300.0, [200.0, 2000.0], 1e-6, &[sp_a, sp_b], &[rxn])
            .unwrap();
    let train_mem = MembraneSeparator::new(
        None,
        &[
            MembraneSpecies {
                molar_mass_kg_mol: 0.040,
                permeance_kg_s_pa: 2.0e-8,
            },
            MembraneSpecies {
                molar_mass_kg_mol: 0.040,
                permeance_kg_s_pa: 5.0e-9,
            },
        ],
    )
    .unwrap();
    let train_bed = AdsorptionBed::new(
        None,
        0.1,
        1.0,
        1_000.0,
        300.0,
        [200.0, 2000.0],
        1e-6,
        &[
            AdsorbateSpecies {
                molar_mass_kg_mol: 0.040,
                cv_j_kg_k: 700.0,
                q_max_kg_per_kg: 0.08,
                affinity_ref_pa_inv: 1.0e-5,
                isosteric_heat_j_kg: 2.0e5,
                ldf_rate_s_inv: 1.0,
            },
            AdsorbateSpecies {
                molar_mass_kg_mol: 0.040,
                cv_j_kg_k: 700.0,
                q_max_kg_per_kg: 0.0,
                affinity_ref_pa_inv: 0.0,
                isosteric_heat_j_kg: 0.0,
                ldf_rate_s_inv: 0.0,
            },
        ],
    )
    .unwrap();

    let gv = GasVolume::new(207.86, 1.3, 1).unwrap();
    let feed0 = gv.contents(2.5e5, 320.0, 0.1, &[0.8]).unwrap();
    let rx0 = train_rx.state_at(&[0.08, 0.08], 310.0).unwrap();
    let bed0 = train_bed.state_at(&[0.04, 0.08], &[0.0, 0.0], 300.0).unwrap();
    let total_mass_init = feed0.mass_kg + rx0.total_mass_kg(2) + bed0.total_mass_kg(2);

    let mut b = SystemBuilder::new();
    let n_feed = b.add_with_tangent("feed", gv, feed0).unwrap();
    let n_mem = b.add_with_tangent("mem", train_mem, ()).unwrap();
    let n_rx = b.add_with_tangent("rx", train_rx.clone(), rx0).unwrap();
    let n_orif = b
        .add_with_tangent("orifice", Restriction::new(1.0e-7, 1).unwrap(), ())
        .unwrap();
    let n_bed = b.add_with_tangent("bed", train_bed.clone(), bed0).unwrap();
    let n_sink = b
        .add_with_tangent("jacket", HeatCapacity::new(2_000.0).unwrap(), 300.0)
        .unwrap();
    let n_c = b
        .add_with_tangent("c_rx", Conductance::new(10.0).unwrap(), ())
        .unwrap();
    let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();

    // Stream train: feed <-> mem <-> rx <-> orifice <-> bed
    b.bond(p(&b, n_feed, "stream"), p(&b, n_mem, "side_a"))
        .unwrap();
    b.common_effort(
        p(&b, n_rx, "stream"),
        &[p(&b, n_mem, "side_b"), p(&b, n_orif, "a")],
    )
    .unwrap();
    b.bond(p(&b, n_bed, "stream"), p(&b, n_orif, "b")).unwrap();
    let p_feed_h = p(&b, n_feed, "heat");
    let p_bed_h = p(&b, n_bed, "heat");
    hold_zero(&mut b, p_feed_h);
    hold_zero(&mut b, p_bed_h);
    let ca = p(&b, n_c, "a");
    let cb = p(&b, n_c, "b");
    b.common_effort(p(&b, n_rx, "heat"), &[ca]).unwrap();
    b.common_effort(p(&b, n_sink, "heat"), &[cb]).unwrap();

    let mut sys = b.seal().unwrap();
    sys.guess(ca, &[310.0]);
    sys.guess(cb, &[300.0]);
    with_cx(8, |cx| {
        for _ in 0..40 {
            sys.step(0.05, cx).expect("coupled process train step");
        }
    });
    let f_end: fs_system::elements::GasContents = sys
        .state::<fs_system::elements::GasContents>(n_feed)
        .unwrap()
        .clone();
    let rx_end: ReactionVolumeState = *sys.state(n_rx).unwrap();
    let bed_end: AdsorptionBedState = *sys.state(n_bed).unwrap();
    let total_mass_end = f_end.mass_kg + rx_end.total_mass_kg(2) + bed_end.total_mass_kg(2);
    assert!(
        (total_mass_end - total_mass_init).abs() <= 1e-13,
        "3-owner process train total mass conserved: {total_mass_init} vs {total_mass_end}"
    );
    assert!(
        bed_end.adsorbed_mass_kg[0] > 1e-3,
        "downstream bed must adsorb species A from process train"
    );
    assert!(
        sys.ledger().energy_residual_j().abs() <= 1e-9,
        "3-owner process train first-law residual: {}",
        sys.ledger().energy_residual_j()
    );
}
