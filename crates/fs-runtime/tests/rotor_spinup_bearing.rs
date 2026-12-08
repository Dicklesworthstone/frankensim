//! End-to-end emergence tests for `examples/assemblies/rotor_spinup_bearing.fsim`
//! (bead `frankensim-rc-1109-root-3gc12.11.20.8`):
//!
//! 1. **Steady speed:** `Omega_ss = (-c + sqrt(c^2 + 4*K*Q)) / (2*K)` within 1%, where
//!    `K = Q_aero(Omega_ss) / Omega_ss^2` comes from an independent uniform-disk steady
//!    solve matching `RotorInflowMode::DynamicInflow` (`T = 2*rho*A*v_i^2`, directly
//!    reading the SAND80-2114 NACA 0012 `.fsmcdpk` card via `fs-matdb` without calling
//!    `fs-airscrew` or `fs-airfoil`), and `c` is Petroff's `2*pi*mu*r_i^3*L/c_r * M(eps)`
//!    (plus exact annular Couette `4*pi*mu*L*r_i^2*r_o^2/(r_o^2 - r_i^2) * M(eps)`) at
//!    the run's reported oil temperature `T_final` from `shell-heat-transfer-oil-s2-2011`.
//! 2. **Spin-up:** matches an independent coupled RK4 quadrature of
//!    `(J*dOmega/dt, m_a*dv_i/dt, C_th*dT/dt)` over the full horizon, a 1-DOF quasi-steady
//!    inflow quadrature `J*dOmega/dt = Q - c(T)*Omega - Q_aero_ss(Omega)`, and the exact
//!    closed-form Riccati trajectory on a window where `K` and `c` vary by less than 1%.
//! 3. **Oil heating:** as viscous dissipation warms Shell S2 oil, `mu(T)` falls and
//!    `Omega` rises both past the cold-oil steady equilibrium in the baseline run and
//!    strictly above a high-heat-capacity near-isothermal housing variant.
//! 4. **Thrust:** the `AssemblyRuntime` `rotor_thrust` (and `rotor_aero_torque` /
//!    `rotor_inflow`) probes match the independent uniform-disk steady solve at `Omega_ss`.
//! 5. **Ledger:** `W_drive == dKE_shaft + dE_inflow + Q_bearing + Q_aero` (and the kernel
//!    window ledger residual) closes to `<= 1e-9` relative.
//! 6. **Replay & domain guard:** independent runs are bit-for-bit identical across all
//!    probes (`to_bits()` + BLAKE3), and starting from rest or below `Re = 1e4` refuses.

#![cfg(feature = "aero-slices")]
#![deny(unsafe_code)]

use core::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_matdb::{NormalizedMaterialCardPack, PropertyValue};
use fs_runtime::AssemblyRuntime;
use fs_scenario::assembly::draft::StepPolicy;
use fs_system::elements::Motion;
use fs_system::lowering::ParameterSource;
use fs_system::lowering::owners::register_owner_defaults;
use fs_system::{LoweredSystem, LoweringRegistry};

const FSIM_REL: &str = "examples/assemblies/rotor_spinup_bearing.fsim";
const BASSWOOD_PACK_REL: &str = "examples/assemblies/packs/basswood-american-fpl-gtr282.fsmcdpk";
const NACA0012_PACK_REL: &str =
    "examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk";
const ALUM_PACK_REL: &str = "examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk";
const OIL_PACK_REL: &str = "examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk";

// Declared assembly geometry / drive constants from rotor_spinup_bearing.fsim.
const RADIUS_M: f64 = 0.4;
const HUB_RADIUS_M: f64 = 0.08;
const N_BLADES: f64 = 2.0;
const N_STATIONS: usize = 8;
const CHORD_TABLE: [(f64, f64); 3] = [(0.2, 0.055), (0.6, 0.070), (1.0, 0.045)];
const TWIST_DEG_TABLE: [(f64, f64); 3] = [(0.2, 18.0), (0.6, 12.0), (1.0, 8.0)];

const R_INNER_M: f64 = 0.025;
const CLEARANCE_M: f64 = 0.0001;
const R_OUTER_M: f64 = R_INNER_M + CLEARANCE_M;
const BEARING_LENGTH_M: f64 = 0.06;
const ECCENTRICITY_RATIO: f64 = 0.5;
const Q_DRIVE_NM: f64 = 1.0;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn load_pack_bytes(root: &Path) -> [Vec<u8>; 4] {
    [
        fs::read(root.join(BASSWOOD_PACK_REL)).expect("read basswood pack"),
        fs::read(root.join(NACA0012_PACK_REL)).expect("read naca0012 pack"),
        fs::read(root.join(ALUM_PACK_REL)).expect("read aluminum pack"),
        fs::read(root.join(OIL_PACK_REL)).expect("read shell s2 oil pack"),
    ]
}

fn interp_linear(knots: &[(f64, f64)], x: f64) -> f64 {
    assert!(!knots.is_empty(), "empty knot table");
    if x <= knots[0].0 {
        return knots[0].1;
    }
    let last = knots.len() - 1;
    if x >= knots[last].0 {
        return knots[last].1;
    }
    for pair in knots.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        if x <= x1 {
            let t = (x - x0) / (x1 - x0);
            return y0 + (y1 - y0) * t;
        }
    }
    knots[last].1
}

fn interp_log_re(knots: &[(f64, f64)], re: f64) -> f64 {
    assert!(
        re >= knots[0].0 && re <= knots[knots.len() - 1].0,
        "Re={re} outside [{}, {}]",
        knots[0].0,
        knots[knots.len() - 1].0
    );
    let lr = re.log10();
    for pair in knots.windows(2) {
        let ((r0, y0), (r1, y1)) = (pair[0], pair[1]);
        if re <= r1 {
            let t = (lr - r0.log10()) / (r1.log10() - r0.log10());
            return y0 + (y1 - y0) * t;
        }
    }
    knots[knots.len() - 1].1
}

/// Independent reader over `airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk`
/// (does not share code with `fs-airfoil` or `fs-airscrew`).
struct IndependentNaca0012 {
    stall_pos_rad: Vec<(f64, f64)>,
    stall_neg_rad: Vec<(f64, f64)>,
    cl_slices: Vec<(f64, Vec<(f64, f64)>)>,
    cd_slices: Vec<(f64, Vec<(f64, f64)>)>,
}

impl IndependentNaca0012 {
    fn from_pack_bytes(bytes: &[u8]) -> Self {
        let pack = NormalizedMaterialCardPack::from_bytes(bytes).expect("decode naca0012 pack");
        let card = pack.card();
        let mut cl_slices = Vec::new();
        let mut cd_slices = Vec::new();

        let get_curve = |prop: &str| {
            let claims = card.claims().claims_for(prop);
            assert_eq!(claims.len(), 1, "expected 1 curve for {prop}");
            match &claims[0].1.value {
                PropertyValue::Curve { knots, .. } => knots.clone(),
                other => panic!("expected curve for {prop}, got {other:?}"),
            }
        };
        let stall_pos_rad = get_curve("section_stall_angle_positive");
        let stall_neg_rad = get_curve("section_stall_angle_negative");
        for (_, claim) in card.claims().claims_for("section_lift_coefficient") {
            if let PropertyValue::Curve { knots, .. } = &claim.value {
                let b = claim
                    .validity
                    .bound("reynolds_number")
                    .expect("cl slice reynolds_number bound");
                cl_slices.push((b.0, knots.clone()));
            }
        }
        for (_, claim) in card.claims().claims_for("section_profile_drag_coefficient") {
            if let PropertyValue::Curve { knots, .. } = &claim.value {
                let b = claim
                    .validity
                    .bound("reynolds_number")
                    .expect("cd slice reynolds_number bound");
                cd_slices.push((b.0, knots.clone()));
            }
        }
        cl_slices.sort_by(|a, b| a.0.total_cmp(&b.0));
        cd_slices.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(cl_slices.len(), 11, "SAND80-2114 has 11 Re lift slices");
        assert_eq!(cd_slices.len(), 11, "SAND80-2114 has 11 Re drag slices");
        assert!(!stall_pos_rad.is_empty() && !stall_neg_rad.is_empty());
        Self {
            stall_pos_rad,
            stall_neg_rad,
            cl_slices,
            cd_slices,
        }
    }

    fn eval_slices(slices: &[(f64, Vec<(f64, f64)>)], alpha_abs: f64, re: f64) -> f64 {
        assert!(
            alpha_abs.is_finite() && (0.0..=PI).contains(&alpha_abs),
            "|alpha|={alpha_abs} outside [0, pi]"
        );
        assert!(
            re >= slices[0].0 && re <= slices[slices.len() - 1].0,
            "Re={re} outside table"
        );
        let lr = re.log10();
        for pair in slices.windows(2) {
            let ((r0, k0), (r1, k1)) = (&pair[0], &pair[1]);
            if re <= *r1 {
                let t = (lr - r0.log10()) / (r1.log10() - r0.log10());
                let v0 = interp_linear(k0, alpha_abs);
                let v1 = interp_linear(k1, alpha_abs);
                return v0 + (v1 - v0) * t;
            }
        }
        interp_linear(&slices[slices.len() - 1].1, alpha_abs)
    }

    fn cl_cd(&self, alpha_rad: f64, re: f64) -> (f64, f64) {
        let s_pos = interp_log_re(&self.stall_pos_rad, re);
        let s_neg = interp_log_re(&self.stall_neg_rad, re);
        let a_abs = alpha_rad.abs();
        let cd = Self::eval_slices(&self.cd_slices, a_abs, re);
        let cl = if alpha_rad >= s_neg && alpha_rad <= s_pos {
            2.0 * PI * alpha_rad
        } else {
            let raw = Self::eval_slices(&self.cl_slices, a_abs, re);
            if alpha_rad < 0.0 { -raw } else { raw }
        };
        (cl, cd)
    }
}

/// Independent Shell Heat Transfer Oil S2 `mu(T) = rho(T) * nu(T)` reader.
struct IndependentOil {
    rho_knots: Vec<(f64, f64)>,
    nu_knots: Vec<(f64, f64)>,
}

impl IndependentOil {
    fn from_pack_bytes(bytes: &[u8]) -> Self {
        let pack = NormalizedMaterialCardPack::from_bytes(bytes).expect("decode oil pack");
        let read_curve = |prop: &str| {
            let claims = pack.card().claims().claims_for(prop);
            assert_eq!(claims.len(), 1, "expected 1 oil curve for {prop}");
            match &claims[0].1.value {
                PropertyValue::Curve { knots, .. } => knots.clone(),
                other => panic!("expected oil curve for {prop}, got {other:?}"),
            }
        };
        let rho_knots = read_curve("density");
        let nu_knots = read_curve("kinematic_viscosity");
        assert_eq!(rho_knots.len(), 4);
        assert_eq!(nu_knots.len(), 4);
        Self {
            rho_knots,
            nu_knots,
        }
    }

    fn dynamic_viscosity(&self, temp_k: f64) -> f64 {
        assert!((273.15..=473.15).contains(&temp_k), "T={temp_k} K out of oil domain");
        interp_linear(&self.rho_knots, temp_k) * interp_linear(&self.nu_knots, temp_k)
    }
}

/// Exact Sommerfeld (1904) full-film eccentric bearing torque multiplier `M(eps)`.
fn sommerfeld_multiplier(eps: f64) -> f64 {
    let e2 = eps * eps;
    2.0 * (1.0 + 2.0 * e2) / ((2.0 + e2) * (1.0 - e2).sqrt())
}

/// Independent blade-element loads `(thrust_n, torque_nm)` at uniform induced velocity `v_i`.
fn independent_uniform_loads(
    polar: &IndependentNaca0012,
    rho_air: f64,
    mu_air: f64,
    omega: f64,
    v_i: f64,
) -> (f64, f64) {
    let r_hub_f = HUB_RADIUS_M / RADIUS_M;
    let dr_f = (1.0 - r_hub_f) / (N_STATIONS as f64);
    let dr_m = dr_f * RADIUS_M;
    let mut thrust = 0.0;
    let mut torque = 0.0;
    for i in 0..N_STATIONS {
        #[allow(clippy::cast_precision_loss)]
        let u = r_hub_f + (i as f64 + 0.5) * dr_f;
        let r = u * RADIUS_M;
        let chord = interp_linear(&CHORD_TABLE, u);
        let beta_rad = interp_linear(&TWIST_DEG_TABLE, u).to_radians();
        let u_tan = omega * r;
        let u_mag = v_i.hypot(u_tan);
        let re = rho_air * u_mag * chord / mu_air;
        let phi = v_i.atan2(u_tan);
        let alpha = beta_rad - phi;
        let (cl, cd) = polar.cl_cd(alpha, re);
        let q_dyn = 0.5 * rho_air * u_mag * u_mag;
        let (sp, cp) = phi.sin_cos();
        thrust += N_BLADES * q_dyn * chord * (cl * cp - cd * sp) * dr_m;
        torque += N_BLADES * q_dyn * chord * r * (cl * sp + cd * cp) * dr_m;
    }
    (thrust, torque)
}

/// Independent uniform-disk momentum equilibrium solver for `DynamicInflow` hover:
/// `T_aero(Omega, v_i) = 2 * rho * pi * R^2 * v_i^2`.
fn independent_steady_hover(
    polar: &IndependentNaca0012,
    rho_air: f64,
    mu_air: f64,
    omega: f64,
) -> (f64, f64, f64) {
    let k_mom = 2.0 * rho_air * PI * RADIUS_M * RADIUS_M;
    let mut lo = 0.0_f64;
    let mut hi = (omega * RADIUS_M * 0.5).max(1.0);
    while independent_uniform_loads(polar, rho_air, mu_air, omega, hi).0 > k_mom * hi * hi {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let (t, _) = independent_uniform_loads(polar, rho_air, mu_air, omega, mid);
        if t > k_mom * mid * mid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let v_i = 0.5 * (lo + hi);
    let (thrust, torque) = independent_uniform_loads(polar, rho_air, mu_air, omega, v_i);
    assert!(
        (thrust - k_mom * v_i * v_i).abs() < 1e-11 * thrust.max(1.0),
        "uniform-disk bisection did not converge: T={thrust}, mom={}",
        k_mom * v_i * v_i
    );
    (v_i, thrust, torque)
}

fn find_param(lowered: &LoweredSystem, part_name: &str, param: &str) -> f64 {
    lowered
        .receipt
        .components
        .iter()
        .find(|c| c.part_name == part_name)
        .unwrap_or_else(|| panic!("missing component receipt `{part_name}`"))
        .parameter_sources
        .iter()
        .find(|p| p.parameter == param)
        .unwrap_or_else(|| panic!("missing parameter `{param}` on `{part_name}`"))
        .value
}

fn find_iface_param(lowered: &LoweredSystem, iface_name: &str, param: &str) -> f64 {
    lowered
        .receipt
        .interfaces
        .iter()
        .find(|i| i.interface_name == iface_name)
        .unwrap_or_else(|| panic!("missing interface receipt `{iface_name}`"))
        .parameter_sources
        .iter()
        .find(|p| p.parameter == param)
        .unwrap_or_else(|| panic!("missing parameter `{param}` on interface `{iface_name}`"))
        .value
}

fn lower_source(source: &str, pack_slices: &[&[u8]]) -> (LoweredSystem, f64, usize) {
    let catalog = PackCatalog::from_raw_bytes(pack_slices).expect("build pack catalog");
    let admitted = admit_assembly_source(source.as_bytes(), &catalog).expect("admit rotor_spinup_bearing");
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);
    let lowered = reg
        .lower(&admitted.draft, &admitted.card_store)
        .expect("lower rotor_spinup_bearing");
    let tp = &admitted.draft.input().time_plan;
    let StepPolicy::Fixed { dt } = tp.step_policy else {
        panic!("expected fixed step policy");
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (tp.horizon.value / dt.value).round() as usize;
    (lowered, dt.value, steps)
}

#[test]
fn rotor_spinup_bearing_emergence_steady_quadrature_riccati_heating_thrust_ledger() {
    let root = repo_root();
    let source = fs::read_to_string(root.join(FSIM_REL)).expect("read rotor_spinup_bearing.fsim");
    let packs = load_pack_bytes(&root);
    let pack_slices: Vec<&[u8]> = packs.iter().map(Vec::as_slice).collect();

    let polar = IndependentNaca0012::from_pack_bytes(&packs[1]);
    let oil = IndependentOil::from_pack_bytes(&packs[3]);

    // Lower via kernel registry to verify full provenance & inspect exact ledger accounts.
    let (mut lowered, dt_s, steps) = lower_source(&source, &pack_slices);
    let rotor_rec = lowered
        .receipt
        .components
        .iter()
        .find(|c| c.part_name == "rotor")
        .expect("rotor receipt");
    let inflow_mode_p = rotor_rec
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "rotor.inflow_mode")
        .expect("rotor.inflow_mode receipted");
    assert!(
        matches!(
            &inflow_mode_p.source,
            ParameterSource::DeclaredAssemblyField { field, .. }
                if field.contains("RotorInflowMode::DynamicInflow")
        ),
        "expected DynamicInflow receipt, got {:?}",
        inflow_mode_p.source
    );
    let rho_blade_p = rotor_rec
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "density")
        .expect("basswood density receipted");
    assert!(
        matches!(rho_blade_p.source, ParameterSource::MatDbClaim { .. }),
        "expected matdb_claim for basswood density"
    );
    assert!((rho_blade_p.value - 414.4).abs() < 1e-9);

    let rho_air = find_param(&lowered, "rotor", "air.density");
    let mu_air = find_param(&lowered, "rotor", "air.dynamic_viscosity");
    let j_spin = find_param(&lowered, "rotor", "inertia_z");
    let c_th_housing = find_param(&lowered, "housing", "heat_capacity");
    let m_eps_rec = find_iface_param(&lowered, "bearing", "sommerfeld_multiplier");
    let m_eps = sommerfeld_multiplier(ECCENTRICITY_RATIO);
    assert!((m_eps_rec - m_eps).abs() < 1e-12);

    let shaft_node = *lowered.node_map.get("rotor").expect("rotor shaft node");
    let housing_node = *lowered.node_map.get("housing").expect("housing node");
    let rotor_aero_node = *lowered
        .node_map
        .get("aero.rotor.rotor")
        .expect("rotor aero node");
    let loads_port = lowered
        .system
        .port(rotor_aero_node, "loads")
        .expect("loads port");

    let theta_0 = lowered.system.state::<Motion>(shaft_node).unwrap().position_m;
    let omega_0 = lowered.system.state::<Motion>(shaft_node).unwrap().velocity_m_s;
    let temp_0 = *lowered.system.state::<f64>(housing_node).unwrap();

    // Run lowered system across the full 3.0 s horizon.
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let mut omega_hist = Vec::with_capacity(steps + 1);
    let mut temp_hist = Vec::with_capacity(steps + 1);
    let mut inflow_hist = Vec::with_capacity(steps + 1);
    let mut thrust_hist = Vec::with_capacity(steps + 1);
    let mut torque_hist = Vec::with_capacity(steps + 1);
    omega_hist.push(omega_0);
    temp_hist.push(temp_0);
    inflow_hist.push(0.0);
    thrust_hist.push(0.0);
    torque_hist.push(0.0);

    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0x52,
                kernel_id: 208,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        for s in 0..steps {
            lowered
                .system
                .step(dt_s, &cx)
                .unwrap_or_else(|e| panic!("step {s} failed: {e}"));
            let m = lowered.system.state::<Motion>(shaft_node).unwrap();
            let t_h = *lowered.system.state::<f64>(housing_node).unwrap();
            let loads = lowered.system.last_output(loads_port);
            omega_hist.push(m.velocity_m_s);
            temp_hist.push(t_h);
            thrust_hist.push(loads[0]);
            torque_hist.push(loads[1]);
            inflow_hist.push(loads[2]);
        }
    });
    let theta_f = lowered.system.state::<Motion>(shaft_node).unwrap().position_m;
    let omega_f = *omega_hist.last().unwrap();
    let temp_f = *temp_hist.last().unwrap();
    let thrust_f = *thrust_hist.last().unwrap();
    let torque_f = *torque_hist.last().unwrap();
    let inflow_f = *inflow_hist.last().unwrap();

    // Also run the exact same .fsim through AssemblyRuntime to verify all 5 named probes.
    let mut rt =
        AssemblyRuntime::load(source.as_bytes(), &pack_slices, None).expect("AssemblyRuntime load");
    let mut probe_buf = vec![0.0_f64; 5];
    for s in 0..steps {
        rt.step(dt_s)
            .unwrap_or_else(|e| panic!("runtime step {s} failed: {e:?}"));
    }
    let n_read = rt.read_probes(&mut probe_buf).expect("read probes");
    assert_eq!(n_read, 5);
    assert_eq!(probe_buf[0].to_bits(), omega_f.to_bits(), "rotor_spin probe mismatch");
    assert_eq!(probe_buf[1].to_bits(), thrust_f.to_bits(), "rotor_thrust probe mismatch");
    assert_eq!(probe_buf[2].to_bits(), torque_f.to_bits(), "rotor_aero_torque probe mismatch");
    assert_eq!(probe_buf[3].to_bits(), inflow_f.to_bits(), "rotor_inflow probe mismatch");
    assert_eq!(probe_buf[4].to_bits(), temp_f.to_bits(), "housing_temp probe mismatch");

    // -----------------------------------------------------------------------
    // 1. Steady speed: Omega_ss = (-c + sqrt(c^2 + 4*K*Q)) / (2*K) within 1%.
    // -----------------------------------------------------------------------
    let (v_i_ss, thrust_ss, q_aero_ss) =
        independent_steady_hover(&polar, rho_air, mu_air, omega_f);
    let k_ss = q_aero_ss / (omega_f * omega_f);
    let mu_oil_f = oil.dynamic_viscosity(temp_f);
    let petroff_geom = 2.0 * PI * R_INNER_M.powi(3) * BEARING_LENGTH_M / CLEARANCE_M * m_eps;
    let couette_geom = 4.0
        * PI
        * BEARING_LENGTH_M
        * R_INNER_M
        * R_INNER_M
        * R_OUTER_M
        * R_OUTER_M
        / (R_OUTER_M * R_OUTER_M - R_INNER_M * R_INNER_M)
        * m_eps;
    let c_petroff = petroff_geom * mu_oil_f;
    let c_couette = couette_geom * mu_oil_f;

    let omega_ss_petroff = (-c_petroff + (c_petroff * c_petroff + 4.0 * k_ss * Q_DRIVE_NM).sqrt())
        / (2.0 * k_ss);
    let omega_ss_couette = (-c_couette + (c_couette * c_couette + 4.0 * k_ss * Q_DRIVE_NM).sqrt())
        / (2.0 * k_ss);
    let err_petroff = (omega_f - omega_ss_petroff).abs() / omega_ss_petroff;
    let err_couette = (omega_f - omega_ss_couette).abs() / omega_ss_couette;

    // Confirm neither aerodynamic drag nor bearing drag is degenerate/negligible.
    let bearing_share = (c_couette * omega_f) / Q_DRIVE_NM;
    let aero_share = q_aero_ss / Q_DRIVE_NM;
    assert!(
        bearing_share > 0.15 && aero_share > 0.50,
        "expected mixed bearing+aero load: bearing_share={bearing_share:.3}, aero_share={aero_share:.3}"
    );
    assert!(
        err_petroff < 0.01,
        "Omega_final={omega_f:.4} vs Petroff*M(eps) Omega_ss={omega_ss_petroff:.4} (rel err={err_petroff:.4e} >= 1%)"
    );
    assert!(
        err_couette < 0.005,
        "Omega_final={omega_f:.4} vs Couette*M(eps) Omega_ss={omega_ss_couette:.4} (rel err={err_couette:.4e} >= 0.5%)"
    );

    // -----------------------------------------------------------------------
    // 2. Spin-up: (a) coupled RK4 quadrature over full horizon,
    //             (b) 1-DOF quasi-steady inflow quadrature after startup,
    //             (c) exact Riccati closed form on a nearly-constant-(K,c) window.
    // -----------------------------------------------------------------------
    let m_apparent = (8.0 / 3.0) * rho_air * RADIUS_M.powi(3);
    let k_mom = 2.0 * rho_air * PI * RADIUS_M * RADIUS_M;
    let rhs_3 = |w: f64, vi: f64, temp: f64| -> (f64, f64, f64) {
        let c = couette_geom * oil.dynamic_viscosity(temp);
        let (t_n, q_nm) = independent_uniform_loads(&polar, rho_air, mu_air, w, vi);
        let dw = (Q_DRIVE_NM - c * w - q_nm) / j_spin;
        let dvi = (t_n - k_mom * vi * vi) / m_apparent;
        let dtemp = (c * w * w) / c_th_housing;
        (dw, dvi, dtemp)
    };
    let (mut w_q, mut vi_q, mut t_q) = (omega_0, 0.0, temp_0);
    let sub = 4usize;
    let h = dt_s / (sub as f64);
    let mut max_rel_omega_3 = 0.0_f64;
    let mut max_abs_temp_3 = 0.0_f64;
    for s in 0..steps {
        for _ in 0..sub {
            let (k1w, k1v, k1t) = rhs_3(w_q, vi_q, t_q);
            let (k2w, k2v, k2t) = rhs_3(w_q + 0.5 * h * k1w, vi_q + 0.5 * h * k1v, t_q + 0.5 * h * k1t);
            let (k3w, k3v, k3t) = rhs_3(w_q + 0.5 * h * k2w, vi_q + 0.5 * h * k2v, t_q + 0.5 * h * k2t);
            let (k4w, k4v, k4t) = rhs_3(w_q + h * k3w, vi_q + h * k3v, t_q + h * k3t);
            w_q += (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);
            vi_q += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
            t_q += (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        }
        let rel_w = (omega_hist[s + 1] - w_q).abs() / w_q;
        max_rel_omega_3 = max_rel_omega_3.max(rel_w);
        max_abs_temp_3 = max_abs_temp_3.max((temp_hist[s + 1] - t_q).abs());
    }
    assert!(
        max_rel_omega_3 < 1.5e-3,
        "full-horizon coupled RK4 quadrature max rel omega error = {max_rel_omega_3:.4e}"
    );
    assert!(
        max_abs_temp_3 < 5.0e-3,
        "full-horizon coupled RK4 quadrature max abs temp error = {max_abs_temp_3:.4e} K"
    );

    // 1-DOF quasi-steady-inflow quadrature of I*dOmega/dt = Q - c(T)*Omega - Q_aero(Omega)
    // from t = 0.25 s (after initial dynamic inflow buildup) to t = 3.0 s.
    let i_start_1d = (0.25 / dt_s).round() as usize;
    let mut w_1d = omega_hist[i_start_1d];
    let mut max_rel_omega_1d = 0.0_f64;
    for s in i_start_1d..steps {
        let t_a = temp_hist[s];
        let t_b = temp_hist[s + 1];
        let t_m = 0.5 * (t_a + t_b);
        let f = |w: f64, temp: f64| {
            let c = couette_geom * oil.dynamic_viscosity(temp);
            let (_, _, q_a) = independent_steady_hover(&polar, rho_air, mu_air, w);
            (Q_DRIVE_NM - c * w - q_a) / j_spin
        };
        let k1 = f(w_1d, t_a);
        let k2 = f(w_1d + 0.5 * dt_s * k1, t_m);
        let k3 = f(w_1d + 0.5 * dt_s * k2, t_m);
        let k4 = f(w_1d + dt_s * k3, t_b);
        w_1d += (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        let rel = (omega_hist[s + 1] - w_1d).abs() / w_1d;
        max_rel_omega_1d = max_rel_omega_1d.max(rel);
    }
    assert!(
        max_rel_omega_1d < 5.0e-3,
        "1-DOF quadrature max rel omega error = {max_rel_omega_1d:.4e}"
    );

    // Exact closed-form Riccati check on a spin-up window [0.60 s, 0.90 s] where K and c vary modestly.
    let i_r0 = (0.60 / dt_s).round() as usize;
    let i_r1 = (0.90 / dt_s).round() as usize;
    let k_r0 = independent_steady_hover(&polar, rho_air, mu_air, omega_hist[i_r0]).2
        / (omega_hist[i_r0] * omega_hist[i_r0]);
    let k_r1 = independent_steady_hover(&polar, rho_air, mu_air, omega_hist[i_r1]).2
        / (omega_hist[i_r1] * omega_hist[i_r1]);
    let c_r0 = couette_geom * oil.dynamic_viscosity(temp_hist[i_r0]);
    let c_r1 = couette_geom * oil.dynamic_viscosity(temp_hist[i_r1]);
    let dk_rel = (k_r1 - k_r0).abs() / k_r0;
    let dc_rel = (c_r1 - c_r0).abs() / c_r0;
    assert!(
        dk_rel < 0.01 && dc_rel < 0.01,
        "Riccati window drift too large: dK/K={dk_rel:.4}, dc/c={dc_rel:.4}"
    );
    let k_mid = 0.5 * (k_r0 + k_r1);
    let c_mid = 0.5 * (c_r0 + c_r1);
    let disc = (c_mid * c_mid + 4.0 * k_mid * Q_DRIVE_NM).sqrt();
    let r_plus = (-c_mid + disc) / (2.0 * k_mid);
    let r_minus = (-c_mid - disc) / (2.0 * k_mid);
    let w_r0 = omega_hist[i_r0];
    let ratio_0 = (w_r0 - r_plus) / (w_r0 - r_minus);
    let mut max_rel_riccati = 0.0_f64;
    for s in i_r0..=i_r1 {
        #[allow(clippy::cast_precision_loss)]
        let tau_s = (s - i_r0) as f64 * dt_s;
        let e = (-disc * tau_s / j_spin).exp();
        let w_ric = (r_plus - r_minus * ratio_0 * e) / (1.0 - ratio_0 * e);
        max_rel_riccati = max_rel_riccati.max((omega_hist[s] - w_ric).abs() / w_ric);
    }
    assert!(
        max_rel_riccati < 5.0e-3,
        "Riccati closed-form max rel error = {max_rel_riccati:.4e}"
    );

    // -----------------------------------------------------------------------
    // 3. Oil heating sign test: T rises, mu falls, Omega climbs strictly above
    //    both the cold-oil 313.15 K equilibrium and a near-isothermal variant.
    // -----------------------------------------------------------------------
    assert!(
        temp_hist.windows(2).all(|w| w[1] > w[0]),
        "housing oil temperature must rise strictly monotonically"
    );
    let delta_t = temp_f - temp_0;
    assert!(delta_t > 2.5, "expected visible oil heating (>2.5 K), got {delta_t:.3} K");
    let mu_oil_0 = oil.dynamic_viscosity(temp_0);
    assert!(
        mu_oil_f < mu_oil_0 * 0.95,
        "expected >5% oil viscosity drop: mu0={mu_oil_0:.6}, muf={mu_oil_f:.6}"
    );
    // Solve exact cold-oil fixed point `cold_c * w + Q_aero_ss(w) = Q_DRIVE_NM` via bisection
    // (including Reynolds dependence of Q_aero_ss(w) at the cold steady speed).
    let cold_c = couette_geom * mu_oil_0;
    let (mut w_lo, mut w_hi) = (45.0_f64, 300.0_f64);
    for _ in 0..70 {
        let w_m = 0.5 * (w_lo + w_hi);
        let (_, _, q_m) = independent_steady_hover(&polar, rho_air, mu_air, w_m);
        if cold_c * w_m + q_m < Q_DRIVE_NM {
            w_lo = w_m;
        } else {
            w_hi = w_m;
        }
    }
    let omega_ss_cold = 0.5 * (w_lo + w_hi);
    assert!(
        omega_f > omega_ss_cold,
        "oil heating must push Omega_f={omega_f:.4} strictly above cold equilibrium {omega_ss_cold:.4}"
    );

    // Compare directly against a 1000x larger thermal-mass housing (near-isothermal oil).
    let cold_src = source.replace(
        "(box 0.03m 0.03m 0.01m)",
        "(box 0.3m 0.3m 0.1m)",
    );
    assert_ne!(cold_src, source);
    let mut rt_cold = AssemblyRuntime::load(cold_src.as_bytes(), &pack_slices, None)
        .expect("load near-isothermal variant");
    for s in 0..steps {
        rt_cold
            .step(dt_s)
            .unwrap_or_else(|e| panic!("cold step {s} failed: {e:?}"));
    }
    let mut cold_buf = vec![0.0_f64; 5];
    rt_cold.read_probes(&mut cold_buf).expect("read cold probes");
    let omega_f_cold = cold_buf[0];
    let temp_f_cold = cold_buf[4];
    assert!(temp_f_cold - temp_0 < 0.05, "near-isothermal housing rose by {}", temp_f_cold - temp_0);
    assert!(temp_f > temp_f_cold + 2.5);
    assert!(
        oil.dynamic_viscosity(temp_f) < oil.dynamic_viscosity(temp_f_cold)
            && omega_f > omega_f_cold + 0.5,
        "oil heating sign test failed: hot=({temp_f:.2} K, {omega_f:.4} rad/s) vs cold=({temp_f_cold:.2} K, {omega_f_cold:.4} rad/s)"
    );

    // -----------------------------------------------------------------------
    // 4. Thrust probe (plus torque & inflow probes) match independent steady solve.
    // -----------------------------------------------------------------------
    let thrust_rel_err = (thrust_f - thrust_ss).abs() / thrust_ss;
    let torque_rel_err = (torque_f - q_aero_ss).abs() / q_aero_ss;
    let inflow_rel_err = (inflow_f - v_i_ss).abs() / v_i_ss;
    assert!(
        thrust_f > 5.0 && thrust_rel_err < 1.0e-2,
        "thrust probe={thrust_f:.4} N vs steady={thrust_ss:.4} N (rel={thrust_rel_err:.4e})"
    );
    assert!(
        torque_rel_err < 1.0e-2,
        "aero torque probe={torque_f:.4} N*m vs steady={q_aero_ss:.4} N*m (rel={torque_rel_err:.4e})"
    );
    assert!(
        inflow_rel_err < 1.0e-2,
        "inflow probe={inflow_f:.4} m/s vs steady={v_i_ss:.4} m/s (rel={inflow_rel_err:.4e})"
    );

    // -----------------------------------------------------------------------
    // 5. Energy ledger: W_drive == dKE_shaft + dE_inflow + Q_bearing + Q_aero <= 1e-9 rel.
    // -----------------------------------------------------------------------
    let ledger = lowered.system.ledger();
    let w_drive = Q_DRIVE_NM * (theta_f - theta_0);
    let dke_shaft = 0.5 * j_spin * (omega_f * omega_f - omega_0 * omega_0);
    let de_inflow = 0.5 * m_apparent * inflow_f * inflow_f;
    let q_bearing = c_th_housing * (temp_f - temp_0);
    let q_aero = ledger.sink_heat_j();

    assert!(w_drive > 100.0, "expected substantial drive work, got {w_drive}");
    assert!(dke_shaft > 10.0 && de_inflow > 0.5 && q_bearing > 50.0 && q_aero > 100.0);
    let manual_res = (w_drive - (dke_shaft + de_inflow + q_bearing + q_aero)).abs();
    let manual_rel = manual_res / w_drive;
    assert!(
        manual_rel <= 1.0e-9,
        "manual 5-term ledger mismatch: rel={manual_rel:.3e} (W={w_drive:.6}, dKE={dke_shaft:.6}, dEinflow={de_inflow:.6}, Qbrg={q_bearing:.6}, Qaero={q_aero:.6})"
    );
    let kernel_rel = ledger.energy_residual_j().abs() / w_drive;
    assert!(
        kernel_rel <= 1.0e-9,
        "kernel window ledger residual rel={kernel_rel:.3e} (abs={:.3e} J)",
        ledger.energy_residual_j()
    );
    assert_eq!(ledger.numerical_loss_j(), 0.0);
    // Constant effort sources in non-boundary lowering book drive work as `-W_drive`
    // inside `stored_change_j` (or `+W_drive` in `boundary_energy_in_j` when boundary-backed).
    let net_work_in_j =
        ledger.boundary_energy_in_j() + (dke_shaft + de_inflow + q_bearing - ledger.stored_change_j());
    assert!(
        (net_work_in_j - w_drive).abs() / w_drive <= 1.0e-12,
        "ledger net drive work {net_work_in_j} vs Q*dtheta={w_drive} (boundary_in={}, stored_change={})",
        ledger.boundary_energy_in_j(),
        ledger.stored_change_j(),
    );
    assert!(
        (ledger.stored_change_j() + q_aero - ledger.boundary_energy_in_j()).abs() / w_drive <= 1.0e-12,
        "stored_change + sink_heat - boundary_in mismatch: stored={}, sink={}, bnd={}",
        ledger.stored_change_j(),
        q_aero,
        ledger.boundary_energy_in_j(),
    );
    println!(
        "rotor_spinup_bearing OK: omega_f={omega_f:.4} rad/s (petroff_ss={omega_ss_petroff:.4} err={err_petroff:.4e}, couette_ss={omega_ss_couette:.4} err={err_couette:.4e}), T_f={temp_f:.3} K (dT={delta_t:.3} K, cold_omega={omega_f_cold:.4}), thrust_f={thrust_f:.4} N (ss={thrust_ss:.4} err={thrust_rel_err:.4e}), rk4_3={max_rel_omega_3:.4e}, rk4_1d={max_rel_omega_1d:.4e}, riccati={max_rel_riccati:.4e} (dK={dk_rel:.4e}, dc={dc_rel:.4e}), ledger_manual_rel={manual_rel:.3e}, ledger_kernel_rel={kernel_rel:.3e}, brg_share={bearing_share:.3}, aero_share={aero_share:.3}"
    );
}

#[test]
fn rotor_spinup_bearing_bitwise_replay_and_low_reynolds_refusal() {
    let root = repo_root();
    let source = fs::read_to_string(root.join(FSIM_REL)).expect("read rotor_spinup_bearing.fsim");
    let packs = load_pack_bytes(&root);
    let pack_slices: Vec<&[u8]> = packs.iter().map(Vec::as_slice).collect();

    let run_hash_and_trace = || {
        let mut rt = AssemblyRuntime::load(source.as_bytes(), &pack_slices, None).expect("load");
        let mut raw = Vec::with_capacity(601 * 5 * 8);
        let mut buf = [0.0_f64; 5];
        rt.read_probes(&mut buf).expect("read t=0");
        for v in buf {
            raw.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let mut last = buf;
        for _ in 0..600 {
            rt.step(0.005).expect("step");
            rt.read_probes(&mut buf).expect("read");
            for v in buf {
                raw.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            last = buf;
        }
        (hash_bytes(&raw), last)
    };
    let (h1, last1) = run_hash_and_trace();
    let (h2, last2) = run_hash_and_trace();
    assert_eq!(h1, h2, "replay trace BLAKE3 digest differed");
    for k in 0..5 {
        assert_eq!(last1[k].to_bits(), last2[k].to_bits(), "lane {k} differed");
    }

    // Starting below Re = 10^4 (5 rad/s) must refuse on the section card's Reynolds domain.
    let low_re_src = source.replace("45rad/s", "5rad/s");
    assert_ne!(low_re_src, source);
    let mut rt_low = AssemblyRuntime::load(low_re_src.as_bytes(), &pack_slices, None)
        .expect("low-Re lowers before step domain refusal");
    let err_low = rt_low.step(0.005).expect_err("expected Reynolds domain refusal");
    assert!(
        err_low.message.contains("station-section-domain")
            && err_low.message.contains("admitted domain [10000"),
        "refusal for 5rad/s should cite SAND80-2114 Reynolds domain, got: {err_low:?}"
    );

    // Starting from rest (0 rad/s) sits on the Omega >= 0 rotor boundary and must also refuse
    // cleanly (either reversed-speed Jacobian probe or section Reynolds domain).
    let rest_src = source.replace("45rad/s", "0rad/s");
    assert_ne!(rest_src, source);
    let mut rt_rest = AssemblyRuntime::load(rest_src.as_bytes(), &pack_slices, None)
        .expect("0 rad/s lowers before step domain refusal");
    let err_rest = rt_rest.step(0.005).expect_err("expected from-rest refusal");
    assert!(
        err_rest.message.contains("aero.rotor.rotor")
            && (err_rest.message.contains("outside normal rotor domain")
                || err_rest.message.contains("station-section-domain")),
        "refusal for 0rad/s should originate from aero.rotor.rotor domain check, got: {err_rest:?}"
    );
}
