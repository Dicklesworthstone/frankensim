//! Gas & liquid-gas family migration onto the frozen `fs-ports::Component` v1
//! kernel (bead `frankensim-rc-1109-root-3gc12.9.4`: `cavity_phs`,
//! `finite_gas_thermal`, `liquid_gas`, `molecular_exchange`).
//!
//! Proves all `.9.4` acceptance requirements on ONE `fs-system` composition
//! kernel with zero `*_with_*` pairing entry points and zero warm-step heap
//! allocations:
//! 1. `LiquidPool` and `StefanPhaseTransfer` (`fs-gas::phase_exchange`) pass
//!    `check_component`, `check_zero_alloc_propose` (0 warm allocs), state
//!    codec round-trip, and boiling refusal across evaporation, saturation
//!    equilibrium, and condensation regimes;
//! 2. Isothermal (`P V = const`) and adiabatic (`P V^gamma = const`) gas-piston
//!    limits emerge from one graph differing only by whether wall `Conductance`
//!    is attached;
//! 3. Evaporation + evaporative cooling AND condensation + latent warming with
//!    continuous reversal through zero (`mdot < 0 -> 0 -> mdot > 0`) preserve
//!    exact total mass, volatile species mass, stagnant carrier mass, and
//!    total enthalpy across `LiquidPool`, `StefanPhaseTransfer`, and `GasVolume`;
//! 4. Multi-cavity `Restriction::for_gas` flow reversal through zero AND full
//!    composable liquid-gas-piston-wall graph (replacing the 24
//!    `advance_liquid_*_with_*` entry points) close mass, species, energy, and
//!    entropy ledgers simultaneously.

use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
use std::cell::Cell;
use std::sync::Arc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::phase_exchange::{
    LiquidPool, LiquidPoolState, PhaseExchangeError, StefanPhaseTransfer,
};
use fs_ports::component::conformance::{Case, check_component, check_zero_alloc_propose};
use fs_ports::component::{Component, StreamQuantity};
use fs_ports::StableId;
use fs_qty::Dims;
use fs_system::elements::{
    Conductance, Damper, FlowSource, Force, GasContents, GasVolume, HeatCapacity, Heater, Mass,
    Motion, Restriction, SourceAccount, Spring, Waveform,
};
use fs_system::{PortRef, SystemBuilder};
use fs_thermal::evaporation::{
    EvaporationError, EvaporationLaw, EvaporationProperties, MOLAR_GAS_CONSTANT,
};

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
                kernel_id: 94,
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
    b.boundary(port, Box::new(|_, _, v: &mut [f64]| v.fill(0.0)))
        .expect("hold zero boundary");
}

/// Clausius-Clapeyron pure-water evaporation law over `[273.15, 373.15] K`.
///
/// Exact saturation pressure `p_sat(T) = p_ref * exp((h_fg * M_v / R) * (1/T_ref - 1/T))`
/// with exact analytic derivative `dp_sat/dT = p_sat * (h_fg * M_v / (R * T^2))`.
#[derive(Clone, Copy)]
struct WaterClausiusClapeyron;

impl WaterClausiusClapeyron {
    const T_REF_K: f64 = 300.0;
    const P_REF_PA: f64 = 3536.0; // water vapor pressure at 300 K
    const H_FG_J_KG: f64 = 2.437e6; // latent heat of vaporization at 300 K
    const RHO_L_KG_M3: f64 = 996.5;
    const MOLAR_MASS_H2O: f64 = 0.018_015_28;
    const MOLAR_MASS_N2: f64 = 0.028_013_4;
}

impl EvaporationLaw for WaterClausiusClapeyron {
    fn temperature_range_k(&self) -> [f64; 2] {
        [273.15, 373.15]
    }

    fn properties(&self, temperature_k: f64) -> Result<EvaporationProperties, EvaporationError> {
        let [t_min, t_max] = self.temperature_range_k();
        if !temperature_k.is_finite() || temperature_k < t_min || temperature_k > t_max {
            return Err(EvaporationError::TemperatureOutOfRange {
                temperature_k,
                minimum_k: t_min,
                maximum_k: t_max,
            });
        }
        let coeff = Self::H_FG_J_KG * Self::MOLAR_MASS_H2O / MOLAR_GAS_CONSTANT;
        let p_sat = Self::P_REF_PA * (coeff * (1.0 / Self::T_REF_K - 1.0 / temperature_k)).exp();
        let dp_dt = p_sat * coeff / (temperature_k * temperature_k);
        Ok(EvaporationProperties {
            saturation_pressure_pa: p_sat,
            saturation_pressure_derivative_pa_k: dp_dt,
            latent_heat_j_kg: Self::H_FG_J_KG,
            liquid_density_kg_m3: Self::RHO_L_KG_M3,
            molar_mass_kg_mol: Self::MOLAR_MASS_H2O,
        })
    }
}

fn two_species_quantities() -> Vec<StreamQuantity> {
    let mass_dims = Dims([0, 1, 0, 0, 0, 0]);
    vec![
        StreamQuantity::Named {
            id: StableId::new("h2o_mass").unwrap(),
            dimensions: mass_dims,
        },
        StreamQuantity::Named {
            id: StableId::new("n2_mass").unwrap(),
            dimensions: mass_dims,
        },
    ]
}

fn gas_state(
    r_gas: f64,
    gamma: f64,
    pressure_pa: f64,
    volume_m3: f64,
    temp_k: f64,
    y_h2o: f64,
) -> GasContents {
    let mass_kg = pressure_pa * volume_m3 / (r_gas * temp_k);
    let c_v = r_gas / (gamma - 1.0);
    let energy_j = mass_kg * c_v * temp_k;
    GasContents {
        mass_kg,
        energy_j,
        volume_m3,
        carried_kg: vec![mass_kg * y_h2o, mass_kg * (1.0 - y_h2o)],
    }
}

#[test]
fn liquid_pool_and_stefan_phase_transfer_conformance_and_zero_alloc() {
    let r_gas = 296.8;
    let gamma = 1.4;
    let c_p_gas = gamma * r_gas / (gamma - 1.0);
    let gas = GasVolume::identified(r_gas, gamma, two_species_quantities()).unwrap();
    let basis = gas.ports()[0].stream_basis().cloned();

    let h_ref_liq = c_p_gas * 300.0 - WaterClausiusClapeyron::H_FG_J_KG;
    let pool = LiquidPool::new(
        basis.clone(),
        2,
        0,
        4182.0,
        300.0,
        h_ref_liq,
        101_325.0,
        [273.15, 373.15],
        1.0e-5,
    )
    .expect("valid LiquidPool");
    assert!(LiquidPool::STATE_CHARTER.is_some());

    let xfer = StefanPhaseTransfer::new(
        Arc::new(WaterClausiusClapeyron),
        0x5741_5445_5201,
        basis,
        vec![
            WaterClausiusClapeyron::MOLAR_MASS_H2O,
            WaterClausiusClapeyron::MOLAR_MASS_N2,
        ],
        0,
        0.05,
        0.02,
        15.0,
    )
    .expect("valid StefanPhaseTransfer");
    assert!(StefanPhaseTransfer::STATE_CHARTER.is_some());

    // 1. LiquidPool conformance + zero-alloc + codec round-trip.
    let s0 = pool.state_at(0.5, 305.0).unwrap();
    let s_stale = pool.state_at(0.3, 295.0).unwrap();
    let h_v = pool.specific_enthalpy_j_kg(305.0) + WaterClausiusClapeyron::H_FG_J_KG;
    let mdot_evap = -1.0e-4;
    let in_evap = [mdot_evap, mdot_evap * h_v, mdot_evap, 0.0, 25.0];
    let in_cond = [1.0e-4, 1.0e-4 * h_v, 1.0e-4, 0.0, -10.0];
    with_cx(1, |cx| {
        for (idx, inputs) in [in_evap, in_cond].iter().enumerate() {
            let case = Case {
                state: &s0,
                stale: &s_stale,
                dt_s: 0.1,
                inputs,
            };
            check_component(&pool, &case, cx)
                .unwrap_or_else(|e| panic!("LiquidPool case {idx} conformance failed: {e:?}"));
            check_zero_alloc_propose(&pool, &case, 2, 10, |f| allocations_of(f), cx)
                .unwrap_or_else(|e| panic!("LiquidPool case {idx} zero-alloc failed: {e:?}"));
        }
    });
    let mut words = Vec::new();
    assert!(pool.encode_state(&s0, &mut words));
    assert_eq!(pool.decode_state(&words), Some(s0));
    words[0] ^= 1;
    assert_eq!(pool.decode_state(&words), None);

    // 2. StefanPhaseTransfer conformance + zero-alloc across evaporation,
    //    exact equilibrium (p_v == p_sat), and condensation + boiling refusal!
    let p_sat_300 = WaterClausiusClapeyron.properties(300.0).unwrap().saturation_pressure_pa;
    let x_eq = p_sat_300 / 101_325.0;
    let m_h2o = WaterClausiusClapeyron::MOLAR_MASS_H2O;
    let m_n2 = WaterClausiusClapeyron::MOLAR_MASS_N2;
    let y_eq = (x_eq * m_h2o) / (x_eq * m_h2o + (1.0 - x_eq) * m_n2);

    // Inputs layout: [liq_p, liq_h, liq_y0, liq_y1, gas_p, gas_h, gas_y0, gas_y1, T_s, T_g]
    let xfer_evap = [101_325.0, h_ref_liq, 1.0, 0.0, 101_325.0, c_p_gas * 305.0, 0.005, 0.995, 310.0, 305.0];
    let xfer_eq = [101_325.0, h_ref_liq, 1.0, 0.0, 101_325.0, c_p_gas * 300.0, y_eq, 1.0 - y_eq, 300.0, 300.0];
    let xfer_cond = [101_325.0, h_ref_liq, 1.0, 0.0, 101_325.0, c_p_gas * 315.0, 0.06, 0.94, 290.0, 315.0];
    with_cx(2, |cx| {
        let mut out = [0.0; 10];
        for (idx, inputs) in [xfer_evap, xfer_eq, xfer_cond].iter().enumerate() {
            let case = Case {
                state: &(),
                stale: &(),
                dt_s: 0.1,
                inputs,
            };
            check_component(&xfer, &case, cx)
                .unwrap_or_else(|e| panic!("StefanPhaseTransfer case {idx} conformance failed: {e:?}"));
            check_zero_alloc_propose(&xfer, &case, 2, 10, |f| allocations_of(f), cx)
                .unwrap_or_else(|e| panic!("StefanPhaseTransfer case {idx} zero-alloc failed: {e:?}"));
        }
        // Check flux signs directly: evap > 0, eq ~= 0, cond < 0.
        xfer.propose(&(), 0.1, &xfer_evap, &mut (), &mut out, cx).unwrap();
        assert!(out[0] > 0.0, "evaporation flux must be positive: {}", out[0]);
        xfer.propose(&(), 0.1, &xfer_eq, &mut (), &mut out, cx).unwrap();
        assert!(out[0].abs() <= 1.0e-12, "equilibrium flux must vanish: {}", out[0]);
        xfer.propose(&(), 0.1, &xfer_cond, &mut (), &mut out, cx).unwrap();
        assert!(out[0] < 0.0, "condensation flux must be negative: {}", out[0]);

        // Boiling refusal: gas total pressure below p_sat(T_s) refuses cleanly.
        let xfer_boil = [101_325.0, h_ref_liq, 1.0, 0.0, 2000.0, c_p_gas * 320.0, 0.0, 1.0, 320.0, 320.0];
        assert!(matches!(
            xfer.propose(&(), 0.1, &xfer_boil, &mut (), &mut out, cx),
            Err(PhaseExchangeError::Evaporation(EvaporationError::Boiling { .. }))
        ));
    });
}

#[test]
fn isothermal_and_adiabatic_gas_piston_limits() {
    let r_gas = 287.05;
    let gamma = 1.4;
    let p0 = 101_325.0;
    let v0 = 1.0e-3;
    let t0 = 300.0;
    let area = 1.0e-2;
    // Compress quasi-statically by 20% over 0.2 s: dV = -2e-4 m^3 => V1 = 0.8 * V0.
    // Piston speed v_piston = (2e-4 / area) / 0.2 = 0.1 m/s.
    let v_piston = 0.1;

    // One graph builder parameterized ONLY by whether the wall Conductance is present!
    let run_limit = |isothermal: bool| {
        let mut b = SystemBuilder::new();
        let gas = b
            .add_with_tangent(
                "gas",
                GasVolume::new(r_gas, gamma, 0).unwrap().with_wall(),
                GasContents {
                    mass_kg: p0 * v0 / (r_gas * t0),
                    energy_j: (p0 * v0 / (r_gas * t0)) * (r_gas / (gamma - 1.0)) * t0,
                    volume_m3: v0,
                    carried_kg: vec![],
                },
            )
            .unwrap();
        // FlowSource outputs `+v_piston` into itself -> transformer(-area) delivers
        // compression flow `+area * v_piston` into `gas.p` (`f_b = -ratio * f_a` => ratio = -area)!
        let drive = b
            .add_with_tangent(
                "drive",
                FlowSource::new(Waveform::constant(v_piston).unwrap()),
                SourceAccount::default(),
            )
            .unwrap();
        let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
        let gs = p(&b, gas, "stream");
        hold_zero(&mut b, gs);
        b.transformer(p(&b, drive, "p"), p(&b, gas, "p"), -area)
            .unwrap();

        let bath_node = if isothermal {
            let bath = b
                .add_with_tangent("bath", HeatCapacity::new(1.0e8).unwrap(), t0)
                .unwrap();
            let wall = b
                .add_with_tangent("wall", Conductance::new(500.0).unwrap(), ())
                .unwrap();
            b.common_effort(p(&b, gas, "heat"), &[p(&b, wall, "a")])
                .unwrap();
            b.common_effort(p(&b, bath, "heat"), &[p(&b, wall, "b")])
                .unwrap();
            Some((bath, p(&b, wall, "a"), p(&b, wall, "b")))
        } else {
            let gh = p(&b, gas, "heat");
            hold_zero(&mut b, gh);
            None
        };

        let mut sys = b.seal().unwrap();
        if let Some((_, ha, hb)) = bath_node {
            sys.guess(ha, &[t0]);
            sys.guess(hb, &[t0]);
        }
        with_cx(10, |cx| {
            for _ in 0..400 {
                sys.step(5.0e-4, cx).expect("compression step");
            }
        });
        let end: GasContents = sys.state::<GasContents>(gas).unwrap().clone();
        let c_v = r_gas / (gamma - 1.0);
        let t_end = end.energy_j / (end.mass_kg * c_v);
        let p_end = end.mass_kg * r_gas * t_end / end.volume_m3;
        assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-12);
        if isothermal {
            assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
        }
        (end.volume_m3, p_end, t_end)
    };

    // Adiabatic limit: P V^gamma == P0 V0^gamma, T / T0 == (V0 / V)^(gamma - 1).
    let (v_ad, p_ad, t_ad) = run_limit(false);
    let expected_v1 = 0.8 * v0;
    assert!((v_ad - expected_v1).abs() <= 1.0e-12);
    let p_ad_exact = p0 * (v0 / v_ad).powf(gamma);
    let t_ad_exact = t0 * (v0 / v_ad).powf(gamma - 1.0);
    assert!(
        (p_ad - p_ad_exact).abs() <= 1.0e-4 * p_ad_exact,
        "adiabatic pressure {p_ad} vs exact {p_ad_exact}"
    );
    assert!(
        (t_ad - t_ad_exact).abs() <= 1.0e-4 * t_ad_exact,
        "adiabatic temperature {t_ad} vs exact {t_ad_exact}"
    );

    // Isothermal limit: P V == P0 V0, T ~= T0.
    let (v_iso, p_iso, t_iso) = run_limit(true);
    assert!((v_iso - expected_v1).abs() <= 1.0e-12);
    let p_iso_exact = p0 * (v0 / v_iso);
    assert!(
        (p_iso - p_iso_exact).abs() <= 2.0e-3 * p_iso_exact,
        "isothermal pressure {p_iso} vs exact {p_iso_exact}"
    );
    assert!(
        (t_iso - t0).abs() <= 0.5,
        "isothermal temperature {t_iso} vs bath {t0}"
    );
}

#[test]
fn evaporation_and_condensation_reversal_mass_species_and_enthalpy_balance() {
    let r_gas = 296.8;
    let gamma = 1.4;
    let c_p_gas = gamma * r_gas / (gamma - 1.0);
    let h_ref_liq = c_p_gas * 300.0 - WaterClausiusClapeyron::H_FG_J_KG;

    // -------------------------------------------------------------------------
    // Phase A: Dry nitrogen over warm liquid water (315 K), adiabatic walls:
    //          Evaporation cools the liquid purely via enthalpy conservation,
    //          increases gas water vapor mass, and preserves exact total mass,
    //          H2O mass, N2 mass, and total enthalpy.
    // -------------------------------------------------------------------------
    let gas_comp = GasVolume::identified(r_gas, gamma, two_species_quantities()).unwrap();
    let basis = gas_comp.ports()[0].stream_basis().cloned();
    let pool_comp = LiquidPool::new(
        basis.clone(),
        2,
        0,
        4182.0,
        300.0,
        h_ref_liq,
        101_325.0,
        [273.15, 373.15],
        1.0e-5,
    )
    .unwrap();
    let xfer_comp = StefanPhaseTransfer::new(
        Arc::new(WaterClausiusClapeyron),
        0x5741_5445_5202,
        basis.clone(),
        vec![
            WaterClausiusClapeyron::MOLAR_MASS_H2O,
            WaterClausiusClapeyron::MOLAR_MASS_N2,
        ],
        0,
        0.10, // 0.1 m^2 exposed pool surface
        0.05, // 0.05 m/s mass transfer coefficient
        5.0,  // 5 W/(m^2 K) sensible film conductance
    )
    .unwrap();

    let liq_init = pool_comp.state_at(0.20, 315.0).unwrap();
    let gas_init = gas_state(r_gas, gamma, 101_325.0, 0.5, 315.0, 0.0); // 100% dry N2

    let mut b = SystemBuilder::new();
    let liq = b.add("liq", pool_comp.clone(), liq_init).unwrap();
    let gas = b.add("gas", gas_comp.clone(), gas_init.clone()).unwrap();
    let xfer = b.add("xfer", xfer_comp, ()).unwrap();
    let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    b.bond(p(&b, liq, "stream"), p(&b, xfer, "liquid")).unwrap();
    b.bond(p(&b, gas, "stream"), p(&b, xfer, "gas")).unwrap();
    let hl = p(&b, xfer, "liquid_heat");
    let hg = p(&b, xfer, "gas_heat");
    b.common_effort(p(&b, liq, "heat"), &[hl]).unwrap();
    b.common_effort(p(&b, gas, "heat"), &[hg]).unwrap();

    let x_liq = p(&b, xfer, "liquid");
    let x_gas = p(&b, xfer, "gas");
    let mut sys = b.seal().unwrap();
    sys.guess(x_liq, &[101_325.0, pool_comp.specific_enthalpy_j_kg(315.0), 1.0, 0.0]);
    sys.guess(x_gas, &[101_325.0, c_p_gas * 315.0, 0.0, 1.0]);
    sys.guess(hl, &[315.0]);
    sys.guess(hg, &[315.0]);
    with_cx(20, |cx| {
        for _ in 0..80 {
            sys.step(0.05, cx).expect("evaporation step");
        }
    });

    let liq_end: LiquidPoolState = *sys.state(liq).unwrap();
    let gas_end: GasContents = sys.state::<GasContents>(gas).unwrap().clone();
    let t_liq_end = pool_comp.temperature_k(&liq_end).unwrap();
    let evap_mass = liq_init.mass_kg - liq_end.mass_kg;

    assert!(evap_mass > 1.0e-4, "dry gas must evaporate water: {evap_mass} kg");
    assert!(
        t_liq_end < 314.0,
        "evaporative cooling must lower liquid temperature: T_end = {t_liq_end}"
    );
    // Exact species, total mass, and total enthalpy conservation!
    assert!(
        (gas_end.carried_kg[0] - evap_mass).abs() <= 1.0e-13,
        "evaporated H2O mass {} vs gas H2O gain {}",
        evap_mass,
        gas_end.carried_kg[0]
    );
    assert!(
        (gas_end.carried_kg[1] - gas_init.carried_kg[1]).abs() <= 1.0e-14,
        "stagnant carrier N2 mass must stay constant"
    );
    assert!(sys.ledger().mass_residual_kg().unwrap().abs() <= 1.0e-14);
    assert!(sys.ledger().carried_residual(0).unwrap().abs() <= 1.0e-14);
    assert!(sys.ledger().carried_residual(1).unwrap().abs() <= 1.0e-14);
    assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-10);
    assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);

    // -------------------------------------------------------------------------
    // Phase B: Condensation -> zero crossing -> evaporation reversal!
    //          Start with humid gas (y_H2O = 0.04 => p_v ~= 6200 Pa) over cold
    //          liquid at 290 K (p_sat(290 K) ~= 1900 Pa < p_v => CONDENSATION!),
    //          then heat the liquid pool past the dew point (~310 K) so
    //          p_sat(T_s) rises above p_v and mass transfer REVERSES cleanly
    //          through zero into EVAPORATION!
    // -------------------------------------------------------------------------
    let xfer_rev = StefanPhaseTransfer::new(
        Arc::new(WaterClausiusClapeyron),
        0x5741_5445_5203,
        basis,
        vec![
            WaterClausiusClapeyron::MOLAR_MASS_H2O,
            WaterClausiusClapeyron::MOLAR_MASS_N2,
        ],
        0,
        0.10,
        0.04,
        2.0,
    )
    .unwrap();
    let liq_cold = pool_comp.state_at(0.05, 290.0).unwrap();
    let gas_humid = gas_state(r_gas, gamma, 101_325.0, 0.8, 320.0, 0.04);

    let mut b2 = SystemBuilder::new();
    let liq2 = b2.add("liq", pool_comp.clone(), liq_cold).unwrap();
    let gas2 = b2.add("gas", gas_comp, gas_humid).unwrap();
    let xfer2 = b2.add("xfer", xfer_rev, ()).unwrap();
    // Apply 3000 W heater after t = 1.0 s to drive liquid from 290 K past dew point (~310 K -> 325 K).
    let heater = b2
        .add_with_tangent(
            "heater",
            Heater::new(
                Waveform::held_table(vec![(0.0, 0.0), (1.0, 3000.0), (4.0, 3000.0)]).unwrap(),
            )
            .unwrap(),
            SourceAccount::default(),
        )
        .unwrap();
    let p2 = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    b2.bond(p2(&b2, liq2, "stream"), p2(&b2, xfer2, "liquid"))
        .unwrap();
    b2.bond(p2(&b2, gas2, "stream"), p2(&b2, xfer2, "gas"))
        .unwrap();
    let hl2 = p2(&b2, xfer2, "liquid_heat");
    let hg2 = p2(&b2, xfer2, "gas_heat");
    let hh2 = p2(&b2, heater, "heat");
    b2.common_effort(p2(&b2, liq2, "heat"), &[hl2, hh2]).unwrap();
    b2.common_effort(p2(&b2, gas2, "heat"), &[hg2]).unwrap();

    let x2_liq = p2(&b2, xfer2, "liquid");
    let x2_gas = p2(&b2, xfer2, "gas");
    let mut sys2 = b2.seal().unwrap();
    sys2.guess(x2_liq, &[101_325.0, pool_comp.specific_enthalpy_j_kg(290.0), 1.0, 0.0]);
    sys2.guess(x2_gas, &[101_325.0, c_p_gas * 320.0, 0.04, 0.96]);
    sys2.guess(hl2, &[290.0]);
    sys2.guess(hh2, &[290.0]);
    sys2.guess(hg2, &[320.0]);

    let mut max_liq_mass = liq_cold.mass_kg;
    let mut saw_condensation = false;
    let mut saw_evaporation_after = false;
    let mut prev_m = liq_cold.mass_kg;
    with_cx(21, |cx| {
        for _ in 0..80 {
            // 4.0 s total
            sys2.step(0.05, cx).expect("condensation-to-evaporation step");
            let st: LiquidPoolState = *sys2.state(liq2).unwrap();
            if st.mass_kg > prev_m + 1.0e-9 {
                saw_condensation = true;
            }
            if saw_condensation && st.mass_kg < prev_m - 1.0e-9 {
                saw_evaporation_after = true;
            }
            max_liq_mass = max_liq_mass.max(st.mass_kg);
            prev_m = st.mass_kg;
        }
    });
    assert!(saw_condensation, "cold liquid in humid gas must first condense");
    assert!(
        saw_evaporation_after,
        "heating liquid past dew point must reverse flux smoothly through zero into evaporation"
    );
    assert!(max_liq_mass > liq_cold.mass_kg + 1.0e-5);
    assert!(sys2.ledger().mass_residual_kg().unwrap().abs() <= 1.0e-13);
    assert!(sys2.ledger().carried_residual(0).unwrap().abs() <= 1.0e-13);
    assert!(sys2.ledger().carried_residual(1).unwrap().abs() <= 1.0e-13);
    assert!(sys2.ledger().energy_residual_j().abs() <= 1.0e-9);
}

#[test]
fn multi_cavity_stream_flow_reversal_through_zero_and_piston_coupled_evaporation() {
    let r_gas = 296.8;
    let gamma = 1.4;
    let c_p_gas = gamma * r_gas / (gamma - 1.0);
    let h_ref_liq = c_p_gas * 300.0 - WaterClausiusClapeyron::H_FG_J_KG;

    // -------------------------------------------------------------------------
    // 4a. Multi-cavity stream network with sinusoidal moving wall driving
    //     bi-directional flow reversal through zero across `Restriction::for_gas`.
    // -------------------------------------------------------------------------
    let cav_a_comp = GasVolume::identified(r_gas, gamma, two_species_quantities())
        .unwrap()
        .with_wall();
    let cav_b_comp = GasVolume::identified(r_gas, gamma, two_species_quantities()).unwrap();
    let restr_comp = Restriction::for_gas(2.0e-7, &cav_b_comp).unwrap();

    let mut b = SystemBuilder::new();
    let cav_a = b
        .add_with_tangent(
            "cav_a",
            cav_a_comp,
            gas_state(r_gas, gamma, 100_000.0, 2.0e-3, 300.0, 0.02),
        )
        .unwrap();
    let cav_b = b
        .add_with_tangent(
            "cav_b",
            cav_b_comp,
            gas_state(r_gas, gamma, 100_000.0, 2.0e-3, 300.0, 0.005),
        )
        .unwrap();
    let valve = b.add_with_tangent("valve", restr_comp, ()).unwrap();
    // Cosine wall velocity -> sinusoidal volume swing symmetrically above AND below V0,
    // driving pressure and mass flow cleanly across zero in both directions!
    let osc = b
        .add_with_tangent(
            "osc",
            FlowSource::new(
                Waveform::sine(0.2, 10.0, std::f64::consts::FRAC_PI_2, 0.0).unwrap(),
            ),
            SourceAccount::default(),
        )
        .unwrap();

    let p = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    b.bond(p(&b, cav_a, "stream"), p(&b, valve, "a")).unwrap();
    b.bond(p(&b, cav_b, "stream"), p(&b, valve, "b")).unwrap();
    let ha = p(&b, cav_a, "heat");
    let hb = p(&b, cav_b, "heat");
    hold_zero(&mut b, ha);
    hold_zero(&mut b, hb);
    b.transformer(p(&b, osc, "p"), p(&b, cav_a, "p"), -0.05)
        .unwrap();

    let va = p(&b, valve, "a");
    let vb = p(&b, valve, "b");
    let mut sys = b.seal().unwrap();
    sys.set_config(fs_system::SolveConfig {
        absolute_tolerance: 1.0e-14,
        ..fs_system::SolveConfig::default()
    });
    sys.guess(va, &[105_000.0, c_p_gas * 300.0, 0.02, 0.98]);
    sys.guess(vb, &[100_000.0, c_p_gas * 300.0, 0.005, 0.995]);
    let mut saw_a_to_b = false;
    let mut saw_b_to_a = false;
    let mut prev_mb = sys.state::<GasContents>(cav_b).unwrap().mass_kg;
    with_cx(30, |cx| {
        for _ in 0..200 {
            sys.step(1.0e-3, cx).expect("reversing stream step");
            let mb = sys.state::<GasContents>(cav_b).unwrap().mass_kg;
            if mb > prev_mb + 1.0e-9 {
                saw_a_to_b = true;
            }
            if mb < prev_mb - 1.0e-9 {
                saw_b_to_a = true;
            }
            prev_mb = mb;
        }
    });
    assert!(saw_a_to_b && saw_b_to_a, "flow must reverse cleanly through zero in both directions");
    assert!(sys.ledger().mass_residual_kg().unwrap().abs() <= 1.0e-14);
    assert!(sys.ledger().carried_residual(0).unwrap().abs() <= 1.0e-14);
    assert!(sys.ledger().carried_residual(1).unwrap().abs() <= 1.0e-14);
    assert!(sys.ledger().energy_residual_j().abs() <= 1.0e-11);
    assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);

    // -------------------------------------------------------------------------
    // 4b. Full composable liquid-gas-piston-wall graph (demonstrating how all
    //     24 `advance_liquid_*_with_*` combinations collapse to ONE graph family):
    //     LiquidPool + StefanPhaseTransfer + GasVolume::with_wall + dynamic
    //     Mass piston + Spring + Damper + wall HeatCapacity + Conductance!
    // -------------------------------------------------------------------------
    let cav_p_comp = GasVolume::identified(r_gas, gamma, two_species_quantities())
        .unwrap()
        .with_wall();
    let basis = cav_p_comp.ports()[0].stream_basis().cloned();
    let pool_p_comp = LiquidPool::new(
        basis.clone(),
        2,
        0,
        4182.0,
        300.0,
        h_ref_liq,
        101_325.0,
        [273.15, 373.15],
        1.0e-5,
    )
    .unwrap();
    let xfer_p_comp = StefanPhaseTransfer::new(
        Arc::new(WaterClausiusClapeyron),
        0x5741_5445_5204,
        basis,
        vec![
            WaterClausiusClapeyron::MOLAR_MASS_H2O,
            WaterClausiusClapeyron::MOLAR_MASS_N2,
        ],
        0,
        0.08,
        0.04,
        10.0,
    )
    .unwrap();

    let area_p = 1.0e-2;
    let p_atm = 101_325.0;
    let mut b2 = SystemBuilder::new();
    let liq = b2
        .add("liq", pool_p_comp.clone(), pool_p_comp.state_at(0.15, 330.0).unwrap())
        .unwrap();
    let gas = b2
        .add(
            "gas",
            cav_p_comp,
            gas_state(r_gas, gamma, p_atm, 2.0e-3, 300.0, 0.0),
        )
        .unwrap();
    let xfer = b2.add("xfer", xfer_p_comp, ()).unwrap();
    let piston = b2
        .add_with_tangent(
            "piston",
            Mass::new(0.5).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let spring = b2
        .add_with_tangent("spring", Spring::new(500.0, 0.0).unwrap(), 0.0_f64)
        .unwrap();
    let damper = b2
        .add_with_tangent("damper", Damper::new(15.0).unwrap(), ())
        .unwrap();
    // Ambient atmospheric force `-p_atm * area_p` opposing cavity pressure so
    // the piston starts in exact mechanical equilibrium at P = p_atm.
    let amb = b2
        .add_with_tangent(
            "amb",
            Force::new(Waveform::constant(-p_atm * area_p).unwrap()),
            SourceAccount::default(),
        )
        .unwrap();
    let wall_body = b2
        .add_with_tangent("wall_body", HeatCapacity::new(100.0).unwrap(), 300.0)
        .unwrap();
    let wall_g = b2
        .add_with_tangent("wall_g", Conductance::new(5.0).unwrap(), ())
        .unwrap();

    let p2 = |b: &SystemBuilder, n, name| b.port(n, name).unwrap();
    b2.bond(p2(&b2, liq, "stream"), p2(&b2, xfer, "liquid"))
        .unwrap();
    b2.bond(p2(&b2, gas, "stream"), p2(&b2, xfer, "gas"))
        .unwrap();
    // Positive piston velocity expands the cavity (`f_gas_p = -area_p * v_piston`)
    // and receives `+area_p * P_gas`: `common_flow_ratios` puts `gas.p` at ratio `area_p`!
    b2.common_flow_ratios(
        p2(&b2, piston, "p"),
        &[
            (p2(&b2, gas, "p"), area_p),
            (p2(&b2, amb, "p"), 1.0),
            (p2(&b2, spring, "a"), 1.0),
            (p2(&b2, damper, "a"), 1.0),
        ],
    )
    .unwrap();
    let sp_b = p2(&b2, spring, "b");
    let dm_b = p2(&b2, damper, "b");
    hold_zero(&mut b2, sp_b);
    hold_zero(&mut b2, dm_b);

    let hl = p2(&b2, xfer, "liquid_heat");
    let hg = p2(&b2, xfer, "gas_heat");
    let hwa = p2(&b2, wall_g, "a");
    let hwb = p2(&b2, wall_g, "b");
    let hd = p2(&b2, damper, "heat");
    b2.common_effort(p2(&b2, liq, "heat"), &[hl]).unwrap();
    b2.common_effort(p2(&b2, gas, "heat"), &[hg, hwa]).unwrap();
    b2.common_effort(p2(&b2, wall_body, "heat"), &[hwb, hd])
        .unwrap();

    let xp_liq = p2(&b2, xfer, "liquid");
    let xp_gas = p2(&b2, xfer, "gas");
    let mut sys2 = b2.seal().unwrap();
    sys2.set_config(fs_system::SolveConfig {
        absolute_tolerance: 1.0e-14,
        ..fs_system::SolveConfig::default()
    });
    sys2.guess(xp_liq, &[p_atm, pool_p_comp.specific_enthalpy_j_kg(330.0), 1.0, 0.0]);
    sys2.guess(xp_gas, &[p_atm, c_p_gas * 300.0, 0.0, 1.0]);
    sys2.guess(hl, &[330.0]);
    sys2.guess(hg, &[300.0]);
    sys2.guess(hwa, &[300.0]);
    sys2.guess(hwb, &[300.0]);
    sys2.guess(hd, &[300.0]);

    with_cx(31, |cx| {
        for _ in 0..100 {
            sys2.step(2.0e-3, cx)
                .expect("coupled liquid-gas-piston-wall step");
        }
    });

    let pm: Motion = *sys2.state(piston).unwrap();
    let gas_p_end: GasContents = sys2.state::<GasContents>(gas).unwrap().clone();
    let wall_t_end: f64 = *sys2.state(wall_body).unwrap();
    assert!(
        gas_p_end.carried_kg[0] > 1.0e-5,
        "evaporation must inject H2O into moving-piston cavity"
    );
    assert!(
        pm.position_m > 1.0e-4,
        "evaporative pressurization + heating must push piston outward: x = {}",
        pm.position_m
    );
    assert!(wall_t_end > 300.0, "wall + damper must warm thermal sink");
    assert!(sys2.ledger().mass_residual_kg().unwrap().abs() <= 1.0e-14);
    assert!(sys2.ledger().carried_residual(0).unwrap().abs() <= 1.0e-14);
    assert!(sys2.ledger().carried_residual(1).unwrap().abs() <= 1.0e-14);
    assert!(sys2.ledger().energy_residual_j().abs() <= 1.0e-10);
    assert!(sys2.ledger().entropy_generated_j_per_k() > 0.0);
}
