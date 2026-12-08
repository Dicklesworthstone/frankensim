//! Integration and schema conformance tests for the three compiled nuclear
//! packs introduced under bead `frankensim-rc-1109-root-3gc12.11.21.2`:
//! - `examples/assemblies/packs/uo2-solid-fink2000-iaea1496.fsmcdpk`
//! - `examples/assemblies/packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk`
//! - `examples/assemblies/packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk`

#![deny(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use fs_matdb::nuclear::{
    DELAYED_ENERGY_SOURCE_DECAY_HEAT_GROUPS, NUCLEAR_PROPERTY_SCHEMA, nuclear_property_key,
    validate_nuclear_property_key,
};
use fs_matdb::{
    NormalizedInterfacePack, NormalizedMaterialCardPack, PropertyKey, QueryPoint, SelectionPolicy,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};

const EV_J: f64 = 1.602_176_634e-19;
const MEV_J: f64 = 1.602_176_634e-13;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn temp_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ))
}

fn pressure_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(QuantityKind::Pressure, ValueForm::Static))
}

fn pt_temp(t_k: f64) -> QueryPoint {
    QueryPoint::new()
        .with_quantity("temperature", temp_spec(), t_k)
        .expect("valid temperature point")
}

fn pt_temp_td(t_k: f64, td: f64) -> QueryPoint {
    pt_temp(t_k)
        .with_quantity(
            "theoretical_density_fraction",
            QuantitySpec::dimensional(Dims::NONE),
            td,
        )
        .expect("valid TD point")
}

fn pt_index(axis: &str, idx: f64) -> QueryPoint {
    QueryPoint::new()
        .with_quantity(axis, QuantitySpec::dimensional(Dims::NONE), idx)
        .expect("valid discrete index point")
}

fn pt_temp_pressure(t_k: f64, p_pa: f64) -> QueryPoint {
    pt_temp(t_k)
        .with_quantity("pressure", pressure_spec(), p_pa)
        .expect("valid pressure point")
}

fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let scale = expected.abs().max(1.0e-30);
    let rel = (actual - expected).abs() / scale;
    assert!(
        actual.is_finite() && rel <= rel_tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, rel_err={rel:.3e} > {rel_tol:.3e}"
    );
}

#[test]
fn nuclear_schema_round_trip_and_negative_refusals() {
    for spec in NUCLEAR_PROPERTY_SCHEMA {
        let key = nuclear_property_key(spec.name).expect("registered key constructs");
        assert_eq!(key.name(), spec.name);
        assert_eq!(key.dims(), spec.dims);
        validate_nuclear_property_key(&key).expect("canonical key validates");
    }

    // Wrong dimensions must be rejected.
    let bad_dims = PropertyKey::new("prompt_neutron_generation_time", Dims([0, 0, -1, 0, 0, 0]));
    assert!(validate_nuclear_property_key(&bad_dims).is_err());

    // Dimension-only temperature must be rejected for absolute-temperature feedback T_ref.
    let bad_kind = PropertyKey::new(
        "fission_feedback_reference_temperature",
        Dims([0, 0, 0, 1, 0, 0]),
    );
    assert!(validate_nuclear_property_key(&bad_kind).is_err());

    // TemperatureDifference semantic kind must also be rejected for absolute T_ref.
    let diff_temp = PropertyKey::with_quantity(
        "fission_feedback_reference_temperature",
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::TemperatureDifference,
            ValueForm::Static,
        )),
    );
    assert!(validate_nuclear_property_key(&diff_temp).is_err());

    // Peak/RMS ValueForm must be rejected for static absolute T_ref.
    let peak_temp = PropertyKey::with_quantity(
        "fission_feedback_reference_temperature",
        QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Peak,
        )),
    );
    assert!(validate_nuclear_property_key(&peak_temp).is_err());

    // Unexpected semantic kind (e.g. Torque sharing Energy dims) must be rejected on dimension-only entries.
    let torque_as_energy = PropertyKey::with_quantity(
        "fission_energy_prompt_deposited",
        QuantitySpec::semantic(SemanticType::new(QuantityKind::Torque, ValueForm::Static)),
    );
    assert!(validate_nuclear_property_key(&torque_as_energy).is_err());

    // Unknown property name must be rejected.
    let unknown = PropertyKey::new("unregistered_nuclear_knob", Dims::NONE);
    assert!(validate_nuclear_property_key(&unknown).is_err());
}

#[test]
fn uo2_fink2000_pack_loads_matches_iaea1496_tables_and_refuses_out_of_domain() {
    let path = repo_root().join("examples/assemblies/packs/uo2-solid-fink2000-iaea1496.fsmcdpk");
    let bytes = fs::read(&path).expect("read UO2 pack");
    let pack = NormalizedMaterialCardPack::from_bytes(&bytes).expect("decode UO2 pack");
    assert_eq!(pack.to_bytes(), bytes, "UO2 pack encode round-trip exact");
    let verified = NormalizedMaterialCardPack::from_bytes_verified(pack.content_hash(), &bytes)
        .expect("verified UO2 decode");
    assert_eq!(verified.content_hash(), pack.content_hash());

    let claims = pack.claims_pack().claims();
    let mut claim_count = 0usize;
    for (_, claim) in claims.claims_ordered() {
        claim_count += 1;
        validate_nuclear_property_key(&claim.key)
            .unwrap_or_else(|e| panic!("invalid UO2 claim key {}: {e}", claim.key.name()));
        assert!(!claim.provenance.source.trim().is_empty());
        assert!(!claim.provenance.license.trim().is_empty());
    }
    assert_eq!(claim_count, 7);

    let m_uo2 = claims
        .query("molar_mass", &pt_temp(298.15), SelectionPolicy::SingleClaimOnly)
        .expect("molar mass")
        .evidence
        .value
        .value;
    assert_rel_close(m_uo2, 0.270_027_7, 1.0e-12, "UO2 molar mass");

    // Cross-check printed IAEA-TECDOC-1496 tables (p. 115 density: 10.96, 10.73, 10.31, 9.56 Mg/m^3; pp. 27-29 Cp; p. 91 k).
    for &(t_k, expected_rho_100) in &[(298.15, 10960.0), (1000.0, 10730.0), (2000.0, 10310.0), (3120.0, 9560.0)] {
        let rho_100 = claims
            .query("density", &pt_temp_td(t_k, 1.0), SelectionPolicy::SingleClaimOnly)
            .expect("100% TD density")
            .evidence
            .value
            .value;
        let rho_95 = claims
            .query("density", &pt_temp_td(t_k, 0.95), SelectionPolicy::SingleClaimOnly)
            .expect("95% TD density")
            .evidence
            .value
            .value;
        assert_rel_close(rho_100, expected_rho_100, 1.5e-3, "UO2 100% TD density");
        assert_rel_close(rho_95, 0.95 * rho_100, 1.0e-9, "UO2 95% TD density ratio");
    }

    for &(t_k, expected_cp_molar) in &[(298.15, 63.4), (600.0, 78.9), (1000.0, 84.2), (2000.0, 100.6), (3120.0, 214.0)] {
        let cp_mol = claims
            .query("molar_heat_capacity", &pt_temp(t_k), SelectionPolicy::SingleClaimOnly)
            .expect("molar Cp")
            .evidence
            .value
            .value;
        let cp_kg = claims
            .query("specific_heat_capacity", &pt_temp(t_k), SelectionPolicy::SingleClaimOnly)
            .expect("specific cp")
            .evidence
            .value
            .value;
        assert_rel_close(cp_mol, expected_cp_molar, 2.0e-3, "UO2 molar Cp");
        assert_rel_close(cp_kg, cp_mol / m_uo2, 1.0e-8, "UO2 cp = Cp / M");
    }

    for &(t_k, expected_k_95, expected_k_100) in &[
        (300.0, 7.59, 8.65),
        (1000.0, 3.47, 3.87),
        (2000.0, 2.06, 2.24),
        (3120.0, 2.99, 3.16),
    ] {
        let k_95 = claims
            .query(
                "thermal_conductivity",
                &pt_temp_td(t_k, 0.95),
                SelectionPolicy::SingleClaimOnly,
            )
            .expect("95% TD k")
            .evidence
            .value
            .value;
        let k_100 = claims
            .query(
                "thermal_conductivity",
                &pt_temp_td(t_k, 1.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .expect("100% TD k")
            .evidence
            .value
            .value;
        assert_rel_close(k_95, expected_k_95, 5.0e-3, "UO2 95% TD k");
        assert_rel_close(k_100, expected_k_100, 5.0e-3, "UO2 100% TD k");
        assert!(k_100 > k_95, "100% TD conductivity exceeds 95% TD at {t_k} K");
    }

    // Out-of-domain refusals: below 298.15 K, above 3120 K, unsupported TD, missing TD.
    assert!(claims.query("density", &pt_temp_td(250.0, 0.95), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("density", &pt_temp_td(3200.0, 0.95), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("density", &pt_temp_td(600.0, 0.90), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("density", &pt_temp(600.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("specific_heat_capacity", &pt_temp(298.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("specific_heat_capacity", &pt_temp(3121.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("thermal_conductivity", &pt_temp_td(3200.0, 1.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("thermal_conductivity", &pt_temp_td(1000.0, 0.97), SelectionPolicy::SingleClaimOnly).is_err());
}

#[test]
fn point_reactor_spert3_pack_loads_no_delayed_double_count_and_refuses_out_of_domain() {
    let path = repo_root()
        .join("examples/assemblies/packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk");
    let bytes = fs::read(&path).expect("read point-reactor pack");
    let pack = NormalizedMaterialCardPack::from_bytes(&bytes).expect("decode point-reactor pack");
    assert_eq!(pack.to_bytes(), bytes, "point-reactor pack encode round-trip exact");
    let verified = NormalizedMaterialCardPack::from_bytes_verified(pack.content_hash(), &bytes)
        .expect("verified point-reactor decode");
    assert_eq!(verified.content_hash(), pack.content_hash());

    let claims = pack.claims_pack().claims();
    let mut claim_count = 0usize;
    for (_, claim) in claims.claims_ordered() {
        claim_count += 1;
        validate_nuclear_property_key(&claim.key)
            .unwrap_or_else(|e| panic!("invalid PR claim key {}: {e}", claim.key.name()));
        assert!(!claim.provenance.source.trim().is_empty());
        assert!(!claim.provenance.license.trim().is_empty());
    }
    assert_eq!(claim_count, 23);

    // Keepin (1957) 6-group delayed neutrons.
    let beta_tot = claims
        .query(
            "delayed_neutron_total_fraction",
            &pt_temp(533.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("beta total")
        .evidence
        .value
        .value;
    assert_rel_close(beta_tot, 0.0065, 1.0e-15, "Keepin beta total");

    let mut sum_a = 0.0;
    let mut sum_beta = 0.0;
    let mut prev_lam = 0.0;
    for g in 1..=6 {
        let p = pt_index("delayed_group", f64::from(g));
        let a_i = claims
            .query("delayed_neutron_relative_yield", &p, SelectionPolicy::SingleClaimOnly)
            .expect("a_i")
            .evidence
            .value
            .value;
        let b_i = claims
            .query("delayed_neutron_group_fraction", &p, SelectionPolicy::SingleClaimOnly)
            .expect("beta_i")
            .evidence
            .value
            .value;
        let lam_i = claims
            .query("delayed_neutron_decay_constant", &p, SelectionPolicy::SingleClaimOnly)
            .expect("lambda_i")
            .evidence
            .value
            .value;
        assert_rel_close(b_i, a_i * beta_tot, 1.0e-12, "beta_i = a_i * beta");
        assert!(lam_i > prev_lam, "Keepin decay constants strictly increase");
        prev_lam = lam_i;
        sum_a += a_i;
        sum_beta += b_i;
    }
    assert_rel_close(sum_a, 1.0, 1.0e-15, "sum(a_i) == 1");
    assert_rel_close(sum_beta, beta_tot, 1.0e-15, "sum(beta_i) == beta");

    // SPERT-III E-Core prompt generation time, beta_eff, Doppler laws, and inventory.
    let lambda_gen = claims
        .query(
            "prompt_neutron_generation_time",
            &pt_temp(600.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("Lambda")
        .evidence
        .value
        .value;
    assert_rel_close(lambda_gen, 1.8015e-5, 1.0e-12, "SPERT-III Lambda");

    let beta_eff = claims
        .query(
            "effective_delayed_neutron_fraction",
            &pt_temp(600.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("beta_eff")
        .evidence
        .value
        .value;
    assert_rel_close(beta_eff, 0.00745, 1.0e-12, "SPERT-III beta_eff");

    let alpha_lin = claims
        .query(
            "fuel_temperature_reactivity_coefficient_linear",
            &pt_temp(600.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("alpha_lin")
        .evidence
        .value
        .value;
    let alpha_log = claims
        .query(
            "fuel_temperature_reactivity_coefficient_logarithmic",
            &pt_temp(600.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("alpha_log")
        .evidence
        .value
        .value;
    let t_ref_key = nuclear_property_key("fission_feedback_reference_temperature")
        .expect("t_ref canonical key");
    let t_ref = claims
        .query_typed(&t_ref_key, &pt_temp(600.0), SelectionPolicy::SingleClaimOnly)
        .expect("T_ref typed query")
        .evidence
        .value
        .value;
    assert_rel_close(t_ref, 533.0, 1.0e-15, "SPERT-III T_ref");
    // Untyped query on semantic temperature property must refuse.
    assert!(
        claims
            .query(
                "fission_feedback_reference_temperature",
                &pt_temp(600.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    // Both fitted Doppler laws match exact SPERT-III Table 7 endpoint reactivity change 533 -> 1200 K.
    let expected_drho = 1.0 / 1.00790 - 1.0 / 0.99518;
    assert!(alpha_lin < 0.0 && alpha_log < 0.0);
    assert_rel_close(alpha_lin * (1200.0 - t_ref), expected_drho, 1.0e-12, "linear Doppler chord");
    assert_rel_close(alpha_log * (1200.0 / t_ref).ln(), expected_drho, 1.0e-12, "log Doppler chord");

    let enrich = claims
        .query("u235_mass_enrichment", &pt_temp(533.0), SelectionPolicy::SingleClaimOnly)
        .expect("enrichment")
        .evidence
        .value
        .value;
    let u_mass = claims
        .query("core_total_uranium_mass", &pt_temp(533.0), SelectionPolicy::SingleClaimOnly)
        .expect("total U mass")
        .evidence
        .value
        .value;
    let u235_mass = claims
        .query("core_u235_mass", &pt_temp(533.0), SelectionPolicy::SingleClaimOnly)
        .expect("U-235 mass")
        .evidence
        .value
        .value;
    assert_rel_close(enrich, 0.0480, 1.0e-15, "SPERT-III enrichment");
    assert_rel_close(u235_mass / u_mass, enrich, 1.0e-3, "57.6 / 1200.6 ~= 0.0480");

    // ENDF/B-VIII.0 MF1/MT458 energy split & explicit delayed-energy ownership flag.
    let e_prompt = claims
        .query("fission_energy_prompt_deposited", &pt_temp(533.0), SelectionPolicy::SingleClaimOnly)
        .expect("prompt deposited")
        .evidence
        .value
        .value;
    let e_beta = claims
        .query("fission_energy_delayed_beta", &pt_temp(533.0), SelectionPolicy::SingleClaimOnly)
        .expect("EB")
        .evidence
        .value
        .value;
    let e_gamma = claims
        .query("fission_energy_delayed_gamma", &pt_temp(533.0), SelectionPolicy::SingleClaimOnly)
        .expect("EGD")
        .evidence
        .value
        .value;
    let e_del_mt458 = claims
        .query(
            "fission_energy_delayed_recoverable_mt458",
            &pt_temp(533.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("EB+EGD")
        .evidence
        .value
        .value;
    let e_nu = claims
        .query("fission_energy_escaped_neutrino", &pt_temp(533.0), SelectionPolicy::SingleClaimOnly)
        .expect("ENU")
        .evidence
        .value
        .value;
    let e_rec = claims
        .query(
            "fission_energy_total_recoverable_mt458",
            &pt_temp(533.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("ER")
        .evidence
        .value
        .value;
    let e_tot = claims
        .query("fission_energy_total_q_mt458", &pt_temp(533.0), SelectionPolicy::SingleClaimOnly)
        .expect("ET")
        .evidence
        .value
        .value;
    let source_flag = claims
        .query(
            "fission_energy_delayed_source_flag",
            &pt_temp(533.0),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("delayed source flag")
        .evidence
        .value
        .value;
    assert_eq!(source_flag, DELAYED_ENERGY_SOURCE_DECAY_HEAT_GROUPS);
    assert_rel_close(e_beta + e_gamma, e_del_mt458, 1.0e-13, "EB + EGD == MT458 delayed");
    assert_rel_close(e_prompt + e_del_mt458, e_rec, 1.0e-6, "prompt + MT458 delayed ~= ER");
    assert_rel_close(e_rec + e_nu, e_tot, 1.0e-13, "ER + ENU == ET");
    assert_rel_close(e_tot, 2.028_270e8 * EV_J, 1.0e-12, "ET = 202.827 MeV");

    // ANSI/ANS-5.1-1979 23-group decay heat & group sum vs MT458 delayed (no double counting).
    let mut sum_decay_j = 0.0;
    for k in 1..=23 {
        let p = pt_index("decay_group", f64::from(k));
        let alpha_k = claims
            .query("decay_heat_group_alpha", &p, SelectionPolicy::SingleClaimOnly)
            .expect("alpha_k")
            .evidence
            .value
            .value;
        let lam_k = claims
            .query("decay_heat_group_lambda", &p, SelectionPolicy::SingleClaimOnly)
            .expect("lambda_k")
            .evidence
            .value
            .value;
        assert!(alpha_k > 0.0 && lam_k > 0.0);
        sum_decay_j += alpha_k / lam_k;
    }
    let recorded_sum_j = claims
        .query("decay_heat_group_energy_sum", &pt_temp(533.0), SelectionPolicy::SingleClaimOnly)
        .expect("decay energy sum")
        .evidence
        .value
        .value;
    assert_rel_close(sum_decay_j, recorded_sum_j, 1.0e-12, "sum(alpha_k/lambda_k)");
    assert_rel_close(recorded_sum_j / MEV_J, 13.182_580_146_7, 1.0e-9, "ANS-5.1-1979 13.1826 MeV");
    // Distinct from MT458 delayed (12.83 MeV, +2.748% vintage diff); prompt + decay != prompt + decay + MT458.
    let rel_diff_mt458 = (recorded_sum_j - e_del_mt458) / e_del_mt458;
    assert!((rel_diff_mt458 - 0.027_480_9).abs() < 1.0e-4);

    // Out-of-domain & discrete fractional-group refusals.
    assert!(claims.query("prompt_neutron_generation_time", &pt_temp(532.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("prompt_neutron_generation_time", &pt_temp(1201.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("fuel_temperature_reactivity_coefficient_linear", &pt_temp(400.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("fuel_temperature_reactivity_coefficient_logarithmic", &pt_temp(1300.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("delayed_neutron_group_fraction", &pt_index("delayed_group", 0.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("delayed_neutron_group_fraction", &pt_index("delayed_group", 7.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("delayed_neutron_group_fraction", &pt_index("delayed_group", 1.5), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("decay_heat_group_alpha", &pt_index("decay_group", 0.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("decay_heat_group_alpha", &pt_index("decay_group", 24.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("decay_heat_group_alpha", &pt_index("decay_group", 2.5), SelectionPolicy::SingleClaimOnly).is_err());
}

#[test]
fn pwr_pin_to_coolant_interface_pack_loads_closes_series_resistance_and_refuses_out_of_domain() {
    let path = repo_root()
        .join("examples/assemblies/packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk");
    let bytes = fs::read(&path).expect("read PWR interface pack");
    let pack = NormalizedInterfacePack::from_bytes(&bytes).expect("decode PWR interface pack");
    assert_eq!(pack.to_bytes(), bytes, "interface pack encode round-trip exact");
    let verified = NormalizedInterfacePack::from_bytes_verified(pack.content_hash(), &bytes)
        .expect("verified interface decode");
    assert_eq!(verified.content_hash(), pack.content_hash());

    let claims = pack.claims_pack().claims();
    let mut claim_count = 0usize;
    for (_, claim) in claims.claims_ordered() {
        claim_count += 1;
        validate_nuclear_property_key(&claim.key)
            .unwrap_or_else(|e| panic!("invalid interface claim key {}: {e}", claim.key.name()));
        assert!(!claim.provenance.source.trim().is_empty());
        assert!(!claim.provenance.license.trim().is_empty());
    }
    assert_eq!(claim_count, 5);

    let pt_op = pt_temp_pressure(573.15, 15.5e6);
    let h_gap = claims
        .query("fuel_clad_gap_conductance", &pt_op, SelectionPolicy::SingleClaimOnly)
        .expect("h_gap")
        .evidence
        .value
        .value;
    let h_clad_600 = claims
        .query("cladding_wall_conductance", &pt_temp(600.0), SelectionPolicy::SingleClaimOnly)
        .expect("h_clad(600K)")
        .evidence
        .value
        .value;
    let h_film = claims
        .query("coolant_film_conductance", &pt_op, SelectionPolicy::SingleClaimOnly)
        .expect("h_film")
        .evidence
        .value
        .value;
    let u_overall = claims
        .query("pin_to_coolant_overall_conductance", &pt_op, SelectionPolicy::SingleClaimOnly)
        .expect("U")
        .evidence
        .value
        .value;
    let r_overall = claims
        .query(
            "area-specific-thermal-contact-resistance",
            &pt_op,
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("R")
        .evidence
        .value
        .value;

    assert_rel_close(h_gap, 5678.3, 1.0e-12, "VERAIn default h_gap");
    let (r_fo, r_ci, r_co) = (0.004_096_f64, 0.004_180_f64, 0.004_750_f64);
    assert_rel_close(
        h_clad_600,
        15.67 / (r_co * (r_co / r_ci).ln()),
        1.0e-8,
        "Zircaloy-4 h_clad at 600 K",
    );
    let expected_r = (r_co / r_fo) / h_gap + 1.0 / h_clad_600 + 1.0 / h_film;
    assert_rel_close(r_overall, expected_r, 1.0e-8, "series thermal resistance R");
    assert_rel_close(u_overall, 1.0 / r_overall, 1.0e-8, "U == 1 / R");

    // Out-of-domain temperature and pressure refusals (single-phase subcooled window).
    assert!(claims.query("pin_to_coolant_overall_conductance", &pt_temp_pressure(564.0, 15.5e6), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("pin_to_coolant_overall_conductance", &pt_temp_pressure(601.0, 15.5e6), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("pin_to_coolant_overall_conductance", &pt_temp_pressure(573.15, 14.9e6), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("pin_to_coolant_overall_conductance", &pt_temp_pressure(573.15, 16.1e6), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("cladding_wall_conductance", &pt_temp(499.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(claims.query("cladding_wall_conductance", &pt_temp(701.0), SelectionPolicy::SingleClaimOnly).is_err());
}
