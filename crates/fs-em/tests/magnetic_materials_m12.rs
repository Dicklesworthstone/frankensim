//! Real compiled-pack magnetic material consumer & non-transfer tests for
//! electrical steel (M19), sintered NdFeB (N42), and sintered ferrite (Y30)
//! (`frankensim-7sga6.1.12` / M12).
//!
//! Reads the actual committed `data/matdb/seed-v1/` decks from disk, parses
//! them into `fs_matdb::MaterialCard` + verified `NormalizedMaterialCardPack`
//! artifacts, verifies strict cross-product non-transfer & incomplete-pack
//! refusals, and drives real `fs-em` field/loss/machine consumers:
//! - `PlanarNonlinearMagnetostatics` on the 14-point NASA-TN-D-8184 M19 B-H curve
//! - `TorrentM19LossAdapter` + `LossOwnershipLedger` on Cogent M290-50A (0.5 mm)
//! - `PlanarMagnetostatics` + `audit_planar_demagnetization` + Wave 7
//!   `AxialFluxMachine` on Jinshan N42 (25 C vs 120 C hot demag) and Y30
//!   ferrite (20 C vs -40 C cold demag).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use fs_em::force::audit::{DemagnetizationStatus, audit_planar_demagnetization};
use fs_em::loss::{
    LossError, LossMechanism, LossOwnershipLedger, LossOwnershipReceipt, LossResolution,
    WaveformClass,
};
use fs_em::machines::axial_flux::{AxialFluxCrossSection, AxialFluxGeometry};
use fs_em::magnetic_packs::{
    ElectricalSteelBhAdapter, MU_0_H_PER_M, MagneticPackError, TorrentM19LossAdapter,
    build_explicit_recoil_material, extract_magnet_endpoint,
};
use fs_em::planar::nonlinear::{
    IsotropicMagneticMaterial, NonlinearMagneticControls, PlanarNonlinearMagnetostatics,
};
use fs_em::planar::permanent::{PlanarMagneticMaterial, PlanarRecoilMaterial};
use fs_em::planar::PlanarMagnetostatics;
use fs_evidence::ValidityDomain;
use fs_feec::weighted::WeightedAssemblyLimits;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, UncertaintyModel,
};
use fs_material::field_storage::permanent::{
    FIELD_STRENGTH_DIMS, FLUX_DENSITY_DIMS, ResolvedRecoilMaterial,
};
use fs_material::field_storage::{MAGNETIC_PERMEABILITY_DIMS, MAGNETIC_PERMEABILITY_PROPERTY};
use fs_material::state_point::{
    MaterialPropertySelection, ResolvedMaterialStatePoint, ScalarAdmissibility,
    ScalarPropertyRequirement, resolve_material_state_point,
};
use fs_qty::{Dims, QuantitySpec, Temperature};
use fs_rep_mesh::{Metric2, TriComplex2};
use fs_solver::CheckedCgConfig;

fn seed_v1_dir(slug: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/matdb/seed-v1")
        .join(slug)
}

/// Convert a unit string from `material-tsv-v1` into `(scale_to_si, offset_to_si, Dims)`.
fn parse_unit(unit: &str) -> (f64, f64, Dims) {
    match unit {
        "1" => (1.0, 0.0, Dims::NONE),
        "%" => (0.01, 0.0, Dims::NONE),
        "m" => (1.0, 0.0, Dims([1, 0, 0, 0, 0, 0])),
        "Hz" => (1.0, 0.0, Dims([0, 0, -1, 0, 0, 0])),
        "K" => (1.0, 0.0, Temperature::DIMS),
        "degC" => (1.0, 273.15, Temperature::DIMS),
        "K-1" => (1.0, 0.0, Dims([0, 0, 0, -1, 0, 0])),
        "T" => (1.0, 0.0, FLUX_DENSITY_DIMS),
        "mT" => (1.0e-3, 0.0, FLUX_DENSITY_DIMS),
        "A/m" => (1.0, 0.0, FIELD_STRENGTH_DIMS),
        "kA/m" => (1.0e3, 0.0, FIELD_STRENGTH_DIMS),
        "W" => (1.0, 0.0, Dims([2, 1, -3, 0, 0, 0])),
        "m^3" => (1.0, 0.0, Dims([3, 0, 0, 0, 0, 0])),
        "W/kg" => (1.0, 0.0, Dims([2, 0, -3, 0, 0, 0])),
        "kJ/m3" | "kJ/m^3" => (1.0e3, 0.0, Dims([-1, 1, -2, 0, 0, 0])),
        "J/m3" | "J/m^3" => (1.0, 0.0, Dims([-1, 1, -2, 0, 0, 0])),
        other => panic!("unsupported unit `{other}` in seed-v1 magnetic deck"),
    }
}

/// Parse a real committed `data/matdb/seed-v1/<slug>/{manifest.tsv,properties.tsv}`
/// directly into an immutable `fs_matdb::MaterialCard`.
fn load_seed_v1_card(slug: &str) -> MaterialCard {
    let dir = seed_v1_dir(slug);
    let manifest = std::fs::read_to_string(dir.join("manifest.tsv"))
        .unwrap_or_else(|e| panic!("missing manifest for {slug}: {e}"));
    let properties = std::fs::read_to_string(dir.join("properties.tsv"))
        .unwrap_or_else(|e| panic!("missing properties.tsv for {slug}: {e}"));

    let mut pack_id = String::new();
    let mut citation = String::new();
    let mut license = String::new();
    for line in manifest.lines().skip(1) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 2 {
            match cols[0] {
                "pack_id" => pack_id = cols[1].to_string(),
                "citation" => citation = cols[1].to_string(),
                "license" => license = cols[1].to_string(),
                _ => {}
            }
        }
    }

    struct PendingClaim {
        key: PropertyKey,
        value: PropertyValue,
        interpolation: InterpolationPolicy,
        validity: ValidityDomain,
        obs_desc: String,
    }

    let mut obs_map: BTreeMap<String, String> = BTreeMap::new();
    let mut pending: BTreeMap<String, PendingClaim> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();

    for line in properties.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        match cols[0] {
            "observation" => {
                obs_map.insert(cols[1].to_string(), format!("{}; {}", cols[3], citation));
            }
            "scalar" => {
                let claim_id = cols[1].to_string();
                let obs_id = cols[2];
                let prop_name = cols[3];
                let raw_val: f64 = cols[4].parse().expect("scalar value");
                let (scale, offset, dims) = parse_unit(cols[5]);
                let val_si = raw_val * scale + offset;
                pending.insert(
                    claim_id.clone(),
                    PendingClaim {
                        key: PropertyKey::new(prop_name, dims),
                        value: PropertyValue::Scalar {
                            value: val_si,
                            dims,
                        },
                        interpolation: InterpolationPolicy::ConstantWithinValidity,
                        validity: ValidityDomain::unconstrained(),
                        obs_desc: obs_map
                            .get(obs_id)
                            .cloned()
                            .unwrap_or_else(|| citation.clone()),
                    },
                );
                order.push(claim_id);
            }
            "curve" => {
                let claim_id = cols[1].to_string();
                let obs_id = cols[2];
                let prop_name = cols[3];
                let abscissa = cols[4].to_string();
                let (x_scale, x_off, x_dims) = parse_unit(cols[5]);
                let (y_scale, y_off, y_dims) = parse_unit(cols[6]);
                let knots: Vec<(f64, f64)> = cols[7]
                    .split(',')
                    .map(|pair| {
                        let (xs, ys) = pair.split_once(':').expect("x:y pair");
                        let x: f64 = xs.parse().expect("knot x");
                        let y: f64 = ys.parse().expect("knot y");
                        (x * x_scale + x_off, y * y_scale + y_off)
                    })
                    .collect();
                pending.insert(
                    claim_id.clone(),
                    PendingClaim {
                        key: PropertyKey::new(prop_name, y_dims),
                        value: PropertyValue::Curve {
                            abscissa,
                            abscissa_dims: x_dims,
                            knots,
                            dims: y_dims,
                        },
                        interpolation: InterpolationPolicy::TabulatedOnly,
                        validity: ValidityDomain::unconstrained(),
                        obs_desc: obs_map
                            .get(obs_id)
                            .cloned()
                            .unwrap_or_else(|| citation.clone()),
                    },
                );
                order.push(claim_id);
            }
            "validity" => {
                let claim_id = cols[1];
                let axis = cols[2];
                let lo_raw: f64 = cols[3].parse().expect("validity lo");
                let hi_raw: f64 = cols[4].parse().expect("validity hi");
                let (scale, offset, dims) = parse_unit(cols[5]);
                let lo = lo_raw * scale + offset;
                let hi = hi_raw * scale + offset;
                if let Some(entry) = pending.get_mut(claim_id) {
                    let spec = QuantitySpec::dimensional(dims);
                    entry.validity = entry.validity.clone().with_quantity(axis, spec, lo, hi);
                }
            }
            _ => {}
        }
    }

    let mut claims = ClaimSet::new();
    for id in order {
        let p = pending.remove(&id).expect("pending claim");
        claims
            .insert_claim(PropertyClaim {
                key: p.key,
                value: p.value,
                validity: p.validity,
                interpolation: p.interpolation,
                uncertainty: UncertaintyModel::Unstated,
                observations: vec![],
                provenance: Provenance {
                    source: p.obs_desc,
                    license: license.clone(),
                    artifact: None,
                },
            })
            .unwrap_or_else(|e| panic!("insert claim {id} in {slug}: {e:?}"));
    }

    MaterialCard::assemble(
        MaterialStateId {
            chemistry: pack_id,
            phase: "solid".into(),
            process: slug.to_string(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap_or_else(|e| panic!("assemble MaterialCard {slug}: {e:?}"))
}

fn linear_magnetic_material(name: &str, mu_h_m: f64) -> ResolvedMaterialStatePoint {
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new(MAGNETIC_PERMEABILITY_PROPERTY, MAGNETIC_PERMEABILITY_DIMS),
            value: PropertyValue::Scalar {
                value: mu_h_m,
                dims: MAGNETIC_PERMEABILITY_DIMS,
            },
            validity: ValidityDomain::unconstrained().with_quantity(
                "T",
                QuantitySpec::dimensional(Temperature::DIMS),
                200.0,
                600.0,
            ),
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            uncertainty: UncertaintyModel::Unstated,
            observations: vec![],
            provenance: Provenance {
                source: format!("linear magnetic reference ({name})"),
                license: "CC0-1.0".into(),
                artifact: None,
            },
        })
        .expect("linear claim");
    let card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: name.into(),
            phase: "solid".into(),
            process: "linear-reference".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .expect("linear card");
    let pt = QueryPoint::new()
        .with_quantity("T", QuantitySpec::dimensional(Temperature::DIMS), 300.0)
        .expect("pt");
    let req = [ScalarPropertyRequirement::try_new(
        MAGNETIC_PERMEABILITY_PROPERTY,
        MAGNETIC_PERMEABILITY_DIMS,
        ScalarAdmissibility::StrictlyPositive,
    )
    .expect("req")];
    resolve_material_state_point(&card, &pt, &req, MaterialPropertySelection::SingleClaimOnly)
        .expect("resolve linear material")
}

/// Build a simple `n x n` unit-square 2D triangle mesh and its boundary vertex indices.
fn unit_square_mesh(n: usize) -> (TriComplex2, Vec<usize>) {
    let mut verts = Vec::new();
    let mut boundary_verts = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let idx = verts.len();
            verts.push([(i as f64) / (n as f64), (j as f64) / (n as f64)]);
            if i == 0 || i == n || j == 0 || j == n {
                boundary_verts.push(idx);
            }
        }
    }
    let mut faces = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let v00 = (j * (n + 1) + i) as u32;
            let v10 = v00 + 1;
            let v01 = ((j + 1) * (n + 1) + i) as u32;
            let v11 = v01 + 1;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    let mesh = TriComplex2::from_indexed_triangles(
        "m12-unit-square",
        verts,
        faces,
        Metric2::planar(1.0).expect("planar metric"),
    )
    .expect("mesh");
    (mesh, boundary_verts)
}

#[test]
fn m19_nasa_tn_d_8184_nonlinear_bh_solver_and_cross_deck_non_fusion() {
    let nasa_card = load_seed_v1_card("nasa-tn-d-8184-m19-material-deck");
    let adapter = ElectricalSteelBhAdapter::from_material_card(&nasa_card)
        .expect("NASA-TN-D-8184 M19 B-H curve");
    assert_eq!(adapter.knots_h_b().len(), 14);
    assert!(adapter.uses_linear_origin_closure());

    // Exact reproduction of all 14 NASA-TN-D-8184 Figure 10 knots & saturation physics:
    // permeability peaks in the knee region (~0.93 T, mu_r ~ 5370) and saturates at 1.798 T (mu_r ~ 196).
    for &(h_expected, b_t) in adapter.knots_h_b() {
        let h_eval = adapter.eval_h_at_b(b_t).expect("in-domain knot");
        assert!(
            (h_eval - h_expected).abs() <= 1.0e-9 * h_expected.max(1.0),
            "knot inversion mismatch at B={b_t}: {h_eval} vs {h_expected}"
        );
    }
    let mu_r_knee = adapter.knot_relative_permeability(4).expect("0.93 T");
    let mu_r_sat = adapter.knot_relative_permeability(13).expect("1.798 T");
    println!(
        "M19 NASA-TN-D-8184: B_range={:?} T, mu_r(0.93T)={mu_r_knee:.1}, mu_r(1.80T)={mu_r_sat:.1}",
        adapter.tabulated_b_range_t()
    );
    assert!(mu_r_knee > 4_000.0 && mu_r_sat < 250.0);

    // Out-of-domain refusal above B_max = 1.798 T and below 0 T.
    assert!(matches!(
        adapter.eval_h_at_b(1.85),
        Err(MagneticPackError::OutOfDomain { .. })
    ));
    assert!(matches!(
        adapter.eval_h_at_b(-0.01),
        Err(MagneticPackError::OutOfDomain { .. })
    ));

    // Real nonlinear FEEC magnetostatics solve on the NASA-TN-D-8184 M19 curve:
    // uniform boundary potential A_z = -B_0 * x induces B = (0, B_0) inside the core!
    let rev_m19 = adapter
        .build_reversible_material(300.0)
        .expect("ReversibleMagneticMaterial");
    let (mesh, boundary_verts) = unit_square_mesh(4);
    let n_faces = mesh.faces().len();
    let n_verts = mesh.vertices().len();
    let b_target = 1.40;
    let h_expected = adapter.eval_h_at_b(b_target).expect("H(1.40 T)");
    let boundary_values: Vec<(usize, f64)> = boundary_verts
        .iter()
        .map(|&v| (v, -b_target * mesh.vertices()[v][0]))
        .collect();
    let mats = vec![IsotropicMagneticMaterial::Reversible(rev_m19); n_faces];
    let problem = PlanarNonlinearMagnetostatics::new(
        mesh,
        mats,
        WeightedAssemblyLimits {
            max_cells: 10_000,
            max_dofs: 30_000,
            max_triplets: 100_000,
        },
        &mut || false,
    )
    .expect("PlanarNonlinearMagnetostatics");

    let zero_j = vec![0.0; n_faces];
    // Start Newton from a curved interior potential strictly inside the NASA-TN-D-8184
    // [0, 1.798 T] envelope (matching boundary values identically, perturbed inside)
    // so Newton genuinely solves the nonlinear M19 saturation PDE.
    let pi = core::f64::consts::PI;
    let initial_a: Vec<f64> = (0..n_verts)
        .map(|v| {
            let [x, y] = problem.mesh().vertices()[v];
            -b_target * x + 0.04 * fs_math::det::sin(pi * x) * fs_math::det::sin(pi * y)
        })
        .collect();
    let controls = NonlinearMagneticControls {
        absolute_residual_tolerance_a_m: 1.0e-10,
        relative_residual_tolerance: 1.0e-9,
        max_newton_iterations: 40,
        max_backtracks: 30,
        linear: CheckedCgConfig {
            tolerance: 1.0e-12,
            max_iterations: 1_000,
            max_corrections: 2,
        },
    };
    let field = problem
        .solve(&zero_j, &boundary_values, &initial_a, controls, &mut || false)
        .expect("nonlinear M19 FEEC solve");
    let max_b_err = field
        .magnetic_flux_density_t()
        .iter()
        .map(|b| (b[0].hypot(b[1]) - b_target).abs())
        .fold(0.0_f64, f64::max);
    let max_h_err = field
        .magnetic_field_a_m()
        .iter()
        .map(|h| (h[0].hypot(h[1]) - h_expected).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "M19 nonlinear FEEC @ B=1.40 T: H_expected={h_expected:.2} A/m, max_B_err={max_b_err:.2e} T, max_H_err={max_h_err:.2e} A/m"
    );
    assert!(max_b_err < 1.0e-11, "flux density mismatch {max_b_err}");
    assert!(max_h_err < 1.0e-7, "nonlinear H(B) mismatch {max_h_err}");

    // Cross-product non-fusion guard: mixing NASA-TN-D-8184 curve with Tempel 24N208 rating MUST refuse!
    let tempel_card = load_seed_v1_card("nasa-cr-4538-tempel-24n208-m19");
    let mut fused_claims = nasa_card.claims().clone();
    for (_, c) in tempel_card.claims().claims_ordered() {
        let _ = fused_claims.insert_claim(c.clone());
    }
    let fused_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "illegally-fused-m19".into(),
            phase: "solid".into(),
            process: "fused".into(),
            revision: 0,
        },
        fused_claims,
        vec![],
    )
    .expect("assembled fused card");
    assert!(matches!(
        ElectricalSteelBhAdapter::from_material_card(&fused_card),
        Err(MagneticPackError::CrossProductFusionRefused { .. })
    ));
}

#[test]
fn m19_torrent_2018_core_loss_envelope_ledger_and_product_distinction() {
    let torrent_card = load_seed_v1_card("torrent-2018-m19-steinmetz-inputs");
    let loss = TorrentM19LossAdapter::from_material_card(&torrent_card)
        .expect("Torrent 2018 Cogent M19 M290-50A loss card");
    assert_eq!(loss.frequency_range_hz(), [50.0, 1_000.0]);
    assert_eq!(loss.flux_density_range_t(), [0.1, 1.5]);
    assert!((loss.sheet_thickness_m() - 0.0005).abs() <= 1.0e-12);

    // EN 10106 M290-50A verification at 50 Hz, 1.5 T, rho = 7650 kg/m^3 -> ~2.91 W/kg (M290 = 2.90 W/kg!).
    let b_50hz = loss
        .evaluate_point(50.0, 1.5, WaveformClass::Sinusoidal, 7_650.0)
        .expect("50 Hz 1.5 T");
    println!(
        "Cogent M290-50A (0.50mm) @ 50 Hz, 1.5 T: P_h={:.3} W/kg, P_e={:.3} W/kg, P_tot={:.3} W/kg",
        b_50hz.hysteresis_w_kg, b_50hz.eddy_w_kg, b_50hz.total_w_kg
    );
    assert!(
        (b_50hz.total_w_kg - 2.90).abs() / 2.90 < 0.02,
        "M290-50A total loss at 50 Hz 1.5 T should match ~2.90 W/kg, got {:.3}",
        b_50hz.total_w_kg
    );

    // Gauge comparison across distinct M19 decks (non-transfer proof):
    // 0.50 mm M290-50A at 400 Hz, 1.0 T has much higher eddy loss (~50.6 W/kg) than
    // NASA-TN-D-8184's thinner 0.014 in (0.3556 mm) lamination (20.72 W/kg).
    let b_400hz = loss
        .evaluate_point(400.0, 1.0, WaveformClass::Sinusoidal, 7_650.0)
        .expect("400 Hz 1.0 T");
    let nasa_card = load_seed_v1_card("nasa-tn-d-8184-m19-material-deck");
    let nasa_400hz_w_kg = nasa_card
        .claims()
        .claims_ordered()
        .find_map(|(_, c)| {
            (c.key.name() == "specific_core_loss").then_some(match c.value {
                PropertyValue::Scalar { value, .. } => value,
                _ => 0.0,
            })
        })
        .expect("NASA 400 Hz reference");
    println!(
        "M19 gauge non-transfer @ 400 Hz, 1.0 T: Cogent 0.50mm={:.2} W/kg vs NASA 0.356mm={nasa_400hz_w_kg:.2} W/kg",
        b_400hz.total_w_kg
    );
    assert!(b_400hz.total_w_kg > 1.8 * nasa_400hz_w_kg);

    // Out-of-domain & waveform refusals.
    assert!(matches!(
        loss.evaluate_point(25.0, 1.0, WaveformClass::Sinusoidal, 7_650.0),
        Err(MagneticPackError::OutOfDomain {
            axis: "frequency_hz",
            ..
        })
    ));
    assert!(matches!(
        loss.evaluate_point(60.0, 1.7, WaveformClass::Sinusoidal, 7_650.0),
        Err(MagneticPackError::OutOfDomain {
            axis: "peak_flux_density_t",
            ..
        })
    ));
    assert!(matches!(
        loss.evaluate_point(60.0, 1.0, WaveformClass::PwmWithHarmonics, 7_650.0),
        Err(MagneticPackError::WaveformRefused { .. })
    ));

    // PO-2 LossOwnershipLedger non-double-counting: if classical eddy loss is field-resolved
    // on `stator_core`, recording modelled hysteresis succeeds while recording modelled eddy refuses!
    let (hyst_rcpt, eddy_rcpt) = loss
        .build_split_ownership_receipts("stator_core", "m290_50a", 1.2e-3, &b_50hz)
        .expect("split receipts");
    let mut ledger = LossOwnershipLedger::new(1.0e-9).expect("ledger");
    ledger
        .record(LossOwnershipReceipt {
            loss_id: "field_eddy".into(),
            region_id: "stator_core".into(),
            mechanism: LossMechanism::CoreEddy,
            resolved_or_modelled: LossResolution::ResolvedFieldPhysics,
            upstream_debit_w: 11.2,
            thermal_credit_w: 11.2,
            exclusions: vec!["modelled_core_eddy_excluded".into()],
        })
        .expect("resolved eddy");
    ledger.record(hyst_rcpt).expect("modelled hysteresis complements resolved eddy");
    assert!(matches!(
        ledger.record(eddy_rcpt),
        Err(LossError::DoubleCountedLoss { .. })
    ));
}

#[test]
fn n42_and_y30_grade_only_refusal_hot_vs_cold_demag_and_axial_flux_torque() {
    let jinshan_n42 = load_seed_v1_card("jinshan-n42-pristine-temperature");
    let ngyc_n42 = load_seed_v1_card("ngyc-n42-sintered-nickel-coated");
    let sjolund_y30 = load_seed_v1_card("sjolund-2020-y30-catalog-model-inputs");
    let kim_y30 = load_seed_v1_card("kim-baek-2026-y30-afcp-demagnetization");

    // 1. Grade-name / catalog-only packs MUST be refused by ResolvedRecoilMaterial::resolve
    // because measured recoil permeability and parallel/transverse bounds are absent.
    let pt_25c = QueryPoint::new()
        .with_quantity("T", QuantitySpec::dimensional(Temperature::DIMS), 298.15)
        .expect("pt");
    for (name, card) in [
        ("jinshan-n42", &jinshan_n42),
        ("ngyc-n42", &ngyc_n42),
        ("sjolund-y30", &sjolund_y30),
    ] {
        assert!(
            ResolvedRecoilMaterial::resolve(card, &pt_25c, MaterialPropertySelection::SingleClaimOnly)
                .is_err(),
            "incomplete catalog/endpoint pack `{name}` MUST be refused for recoil execution"
        );
    }

    // 2. Jinshan N42 real measured temperature endpoints (25 C vs 120 C) + out-of-domain refusal at 150 C.
    let n42_25c = extract_magnet_endpoint(&jinshan_n42, 298.15).expect("N42 @ 25 C");
    let n42_120c = extract_magnet_endpoint(&jinshan_n42, 393.15).expect("N42 @ 120 C");
    assert!(extract_magnet_endpoint(&jinshan_n42, 423.15).is_err(), "150 C must refuse");
    assert!((n42_25c.remanence_t - 1.275).abs() <= 1.0e-9);
    assert!((n42_120c.remanence_t - 1.118).abs() <= 1.0e-9);
    assert!(n42_120c.intrinsic_coercivity_a_m < 0.45 * n42_25c.intrinsic_coercivity_a_m);

    // 3. Y30 ferrite real endpoints + Kim & Baek (2026) opposite thermal demag direction (-40 C >> 20 C).
    let y30_20c = extract_magnet_endpoint(&sjolund_y30, 293.15).expect("Y30 @ 20 C");
    assert!((y30_20c.remanence_t - 0.385).abs() <= 1.0e-9);
    let kim_demag = |temp_k: f64| -> f64 {
        kim_y30
            .claims()
            .claims_ordered()
            .find_map(|(_, c)| {
                if c.key.name() == "application_model_maximum_demagnetization_fraction" {
                    if let Some((lo, hi)) = c.validity.bound("temperature") {
                        if temp_k >= lo - 1e-6 && temp_k <= hi + 1e-6 {
                            if let PropertyValue::Scalar { value, .. } = c.value {
                                return Some(value);
                            }
                        }
                    }
                }
                None
            })
            .expect("Kim-Baek demag")
    };
    let y30_demag_20c = kim_demag(293.15);
    let y30_demag_m40c = kim_demag(233.15);
    println!(
        "N42 hot weakening: Br={:.3}->{:.3} T, Hcj={:.1}->{:.1} kA/m; Y30 cold weakening: demag(20C)={:.2}% -> demag(-40C)={:.2}%",
        n42_25c.remanence_t,
        n42_120c.remanence_t,
        n42_25c.intrinsic_coercivity_a_m * 1e-3,
        n42_120c.intrinsic_coercivity_a_m * 1e-3,
        y30_demag_20c * 100.0,
        y30_demag_m40c * 100.0
    );
    assert!(y30_demag_m40c > 10.0 * y30_demag_20c);

    // 4. Planar magnetostatics + demagnetization audit on Jinshan N42 (25 C SAFE vs 120 C BREACHED):
    // Under a strong opposing field H_opp = -520 kA/m (below 25 C knee -864 kA/m, beyond 120 C knee -370 kA/m),
    // the exact same field solve passes at 25 C and flags KneeBreached when audited at 120 C!
    let n42_recoil_25c = build_explicit_recoil_material(
        &n42_25c,
        "jinshan-n42-25c",
        1.05,
        -0.90 * n42_25c.intrinsic_coercivity_a_m,
        2.0e6,
        1.0e6,
        "sintered NdFeB standard mu_r_rec=1.05, reversible knee at 0.90*Hcj(25C)",
    )
    .expect("recoil 25C");
    let n42_recoil_120c = build_explicit_recoil_material(
        &n42_120c,
        "jinshan-n42-120c",
        1.05,
        -0.90 * n42_120c.intrinsic_coercivity_a_m,
        2.0e6,
        1.0e6,
        "sintered NdFeB standard mu_r_rec=1.05, reversible knee at 0.90*Hcj(120C)",
    )
    .expect("recoil 120C");

    let (mesh, boundary_verts) = unit_square_mesh(4);
    let n_faces = mesh.faces().len();
    let h_opposing = -520_000.0;
    let b_y = n42_recoil_25c.remanence_t() + n42_recoil_25c.permeability_h_m() * h_opposing;
    let bcs: Vec<(usize, f64)> = boundary_verts
        .iter()
        .map(|&v| (v, -b_y * mesh.vertices()[v][0]))
        .collect();
    let mats: Vec<PlanarMagneticMaterial> = (0..n_faces)
        .map(|_| {
            PlanarMagneticMaterial::Recoil(
                PlanarRecoilMaterial::new(n42_recoil_25c.clone(), [0.0, 1.0]).expect("orient"),
            )
        })
        .collect();
    let prob = PlanarMagnetostatics::new_with_material_models(
        mesh,
        mats,
        WeightedAssemblyLimits {
            max_cells: 10_000,
            max_dofs: 30_000,
            max_triplets: 100_000,
        },
        &mut || false,
    )
    .expect("PlanarMagnetostatics");

    let cg_linear = CheckedCgConfig {
        tolerance: 1.0e-12,
        max_iterations: 1_000,
        max_corrections: 2,
    };
    let field = prob
        .solve(&vec![0.0; n_faces], &bcs, cg_linear, &mut || false)
        .expect("solve N42 field");

    let audit_25c = audit_planar_demagnetization(&field, None, Some(298.15), &mut || false)
        .expect("audit 25C");
    let audit_120c =
        audit_planar_demagnetization(&field, Some(&n42_recoil_120c), Some(393.15), &mut || false)
            .expect("audit 120C");
    println!(
        "N42 demag audit @ H=-520 kA/m: 25C={:?} (margin={:.1} kA/m), 120C={:?} (margin={:.1} kA/m)",
        audit_25c.status,
        audit_25c.min_margin_a_m * 1e-3,
        audit_120c.status,
        audit_120c.min_margin_a_m * 1e-3
    );
    assert_eq!(audit_25c.status, DemagnetizationStatus::WithinRecoilEnvelope);
    assert!(matches!(
        audit_120c.status,
        DemagnetizationStatus::KneeBreached { .. }
    ));

    // 5. Wave 7 AxialFluxCrossSection on real Jinshan N42 (25 C vs 120 C):
    // (a) On the standard 6 mm / 1.5 mm airgap Gieras AFPM at 10 A load, 25 C N42
    //     operates safely while 120 C N42 (above standard N42's 80 C class, Hcj=411 kA/m)
    //     genuinely breaches its reversible recoil envelope at the pole corners!
    let mut geom_std = AxialFluxGeometry::gieras_single_stator_afpm_benchmark();
    geom_std.n_radial_slices = 1;
    geom_std.circumferential_divisions = 48;
    let air = linear_magnetic_material("air-gap", MU_0_H_PER_M);
    let core = linear_magnetic_material("m19-linear-core", 1_000.0 * MU_0_H_PER_M);
    let cg = CheckedCgConfig {
        tolerance: 1.0e-11,
        max_iterations: 4_000,
        max_corrections: 4,
    };
    let afpm_std_25c = AxialFluxCrossSection::new(
        geom_std.clone(),
        air.clone(),
        core.clone(),
        n42_recoil_25c.clone(),
    )
    .expect("afpm std 25C");
    let afpm_std_120c = AxialFluxCrossSection::new(
        geom_std.clone(),
        air.clone(),
        core.clone(),
        n42_recoil_120c.clone(),
    )
    .expect("afpm std 120C");
    let std_25c = afpm_std_25c
        .solve_slice(0, 0.0, 10.0, cg.clone(), &mut || false)
        .expect("standard AFPM must solve safely on Jinshan N42 at 25 C");
    let std_120c_err = afpm_std_120c
        .solve_slice(0, 0.0, 10.0, cg.clone(), &mut || false)
        .expect_err("standard 6mm N42 AFPM at 120 C / 10 A must refuse recoil-envelope breach");
    println!(
        "AFPM standard 6mm/1.5mm @ 10A: 25C tau={:.3} N*m (safe), 120C refused as expected: {std_120c_err}",
        std_25c.coenergy_torque_nm
    );
    assert!(std_25c.coenergy_torque_nm.abs() > 0.5);

    // (b) High-permeance ferrite-safe AFPM geometry (9 mm magnet, 1.5 mm airgap, 0.92 pole arc
    //     to avoid sharp inter-pole corner demagnetization of ceramic ferrite) comparing real
    //     Jinshan N42 (25 C, Br=1.275 T) vs real Sjolund Y30 ferrite (20 C, Br=0.385 T) at I_q = 2 A:
    //     both operate strictly inside their room-temperature recoil envelopes, and rare-earth N42
    //     delivers ~3.3x the torque of Y30 ferrite in the identical motor geometry (tracking Br ratio).
    let y30_recoil_20c = build_explicit_recoil_material(
        &y30_20c,
        "sjolund-y30-20c",
        1.053_158,
        -0.90 * y30_20c.intrinsic_coercivity_a_m,
        1.0e6,
        5.0e5,
        "Sjolund 2020 Y30 ferrite model mu_r=1.053158, reversible knee at 0.90*Hcj(20C)",
    )
    .expect("Y30 recoil 20C");
    let mut geom_ferrite = geom_std;
    geom_ferrite.magnet_thickness_m = 0.009;
    geom_ferrite.magnet_arc_ratio = 0.92;
    let afpm_n42_ferrite_frame =
        AxialFluxCrossSection::new(geom_ferrite.clone(), air.clone(), core.clone(), n42_recoil_25c)
            .expect("afpm N42 ferrite frame");
    let afpm_y30_20c =
        AxialFluxCrossSection::new(geom_ferrite, air, core, y30_recoil_20c).expect("afpm Y30 20C");
    let res_n42_2a = afpm_n42_ferrite_frame
        .solve_slice(0, 0.0, 2.0, cg.clone(), &mut || false)
        .expect("AFPM Jinshan N42 @ 2 A");
    let res_y30_2a = afpm_y30_20c
        .solve_slice(0, 0.0, 2.0, cg, &mut || false)
        .expect("AFPM Sjolund Y30 @ 2 A");
    let tau_n42 = res_n42_2a.coenergy_torque_nm;
    let tau_y30 = res_y30_2a.coenergy_torque_nm;
    let ratio = tau_y30 / tau_n42;
    let br_ratio = y30_20c.remanence_t / n42_25c.remanence_t;
    println!(
        "AFPM N42 vs Y30 @ q=2A: N42={tau_n42:.3} N*m (Maxwell={:.3}), Y30={tau_y30:.3} N*m (Maxwell={:.3}), ratio={ratio:.4} (Br ratio={br_ratio:.4})",
        res_n42_2a.maxwell_torque_nm, res_y30_2a.maxwell_torque_nm
    );
    assert!(
        tau_n42 > 2.5 * tau_y30 && (ratio - br_ratio).abs() < 0.12,
        "AFPM Y30/N42 torque ratio should track Br ratio (~{br_ratio:.4}), got {ratio:.4}"
    );
}
