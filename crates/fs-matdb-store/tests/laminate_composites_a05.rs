//! Full-stack A05 (`frankensim-7sga6.5.5`) E2E verification executed against
//! committed `data/matdb/seed-v1/` GFRP & CFRP laminate decks:
//!   - `cfrp-im7-8552-tape-ncamp-cam-rp-2009-015` (NCAMP Hexcel IM7/8552 UD CFRP, RTD)
//!   - `gfrp-mtm45-1-6781-s2-ncamp-2013` (NCAMP ACG MTM45-1/6781 S-2 Glass GFRP, CTD/RTD/ETW1/ETW2)
//!   - `g10cr-nist-cryogenic` (NIST G-10CR woven glass-epoxy directional expansion reference)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_plate::laminate` (CLT `[A,B,D]`, rotation, layup change, native DKT FEM modal solve,
//!    hot-wet GFRP degradation, Poisson sensitivity bracket, and domain/cure/conditioning refusals).

#![deny(unsafe_code)]

use std::f64::consts::{FRAC_PI_4, PI};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_blake3::ContentHash;
use fs_matdb::{
    MaterialStateId, NormalizedMaterialCardPack, NormalizedPack, PropertyKey, QueryPoint,
    SelectionPolicy,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_plate::directional_panel::navier_ss_orthotropic_mode_hz;
use fs_plate::laminate::{
    DENSITY_DIMS, LaminateError, LaminateLayup, LaminateResultants, MODULUS_DIMS,
    PackScalarBinding, PlyStrengthMode, PoissonProvenance, SourcedPlyBinding,
    SourcedPoissonBinding, resolve_ply_from_pack, resolve_ply_sensitivity_bracket,
};
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, SliceOptions, assemble, modes};
use fs_qty::{Dims, QuantitySpec};
use fs_thermal::building_envelope::semantic_absolute_temperature_spec as abs_temp_spec;
use fs_thermal::pcb_electrothermal::evaluate_rebased_directional_expansion;

const CFRP_IM7: &str = "cfrp-im7-8552-tape-ncamp-cam-rp-2009-015";
const GFRP_S2: &str = "gfrp-mtm45-1-6781-s2-ncamp-2013";
const G10CR: &str = "g10cr-nist-cryogenic";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn xtask_bin() -> PathBuf {
    let bin = workspace_root().join("target/debug/xtask");
    assert!(
        bin.is_file(),
        "expected built xtask binary at {} for matdb-pack compilation",
        bin.display()
    );
    bin
}

fn scratch_dir(tag: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-a05-laminates-{tag}-{}-{nonce}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create scratch dir");
    dir
}

fn compile_pack(scratch: &Path, slug: &str) -> NormalizedPack {
    let root = workspace_root();
    let out = scratch.join(format!("{slug}.fsmatpk"));
    let run = Command::new(xtask_bin())
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out)
        .env("CARGO_WORKSPACE_DIR", &root)
        .current_dir(&root)
        .output()
        .expect("run xtask matdb-pack");
    assert!(
        run.status.success(),
        "matdb-pack failed for {slug}: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(&out).expect("read pack");
    let decoded = NormalizedPack::from_bytes(&bytes).expect("decode pack");
    let verified = NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify pack");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), slug);
    verified
}

fn build_reopened_a05_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("a05-laminates.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [CFRP_IM7, GFRP_S2, G10CR];
    let expected: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut catalog = Vec::with_capacity(slugs.len());
        let mut hashes = Vec::with_capacity(slugs.len());
        for slug in slugs {
            let raw = compile_pack(&dir, slug);
            let card = NormalizedMaterialCardPack::new(
                MaterialStateId {
                    chemistry: format!("source-pack:{slug}"),
                    phase: "solid".into(),
                    process: "a05-composite-laminate".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest A05 bundle");
        let _seal = store.seal_corpus().expect("seal corpus");
        hashes
    };
    let reopened = MaterialStore::open(&db_str).expect("reopen store");
    reopened.require_sealed().expect("store sealed");
    for (slug, hash) in expected {
        reopened.verify_index(slug).expect("verify index");
        let loaded = reopened.load_catalog_pack(slug).expect("load pack");
        assert_eq!(loaded.content_hash(), hash);
    }
    reopened
}

fn load_pack(store: &MaterialStore, pack_id: &str) -> NormalizedPack {
    match store.load_catalog_pack(pack_id).expect("load pack") {
        CatalogPack::MaterialCard(cp) => cp.claims_pack().clone(),
        CatalogPack::Properties(p) => p,
        other => panic!("expected material pack for {pack_id}, got {other:?}"),
    }
}

fn dimless(mut p: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(name, val) in pairs {
        p = p
            .with_quantity(name, QuantitySpec::dimensional(Dims::NONE), val)
            .expect("dimless");
    }
    p
}

fn gfrp_coupon(family: u8, wet: bool) -> QueryPoint {
    let (plies, fiber, min_t, max_t) = match family {
        1 => (12.0, 0.4742, 0.000_259_08, 0.000_271_78),
        2 => (12.0, 0.4628, 0.000_254, 0.000_266_7),
        3 => (8.0, 0.4615, 0.000_254, 0.000_271_78),
        _ => panic!("only coupon families 1..=3 exist"),
    };
    let p = dimless(
        QueryPoint::new(),
        &[
            ("source-mtm45-1-6781-35rc", 1.0),
            ("source-cure-cycle-mh", 1.0),
            ("source-measured-not-normalized", 1.0),
            ("source-coupon-family", f64::from(family)),
            ("source-ply-count", plies),
            ("source-fiber-volume", fiber),
            ("source-dry-condition", if wet { 0.0 } else { 1.0 }),
            ("source-wet-equilibrium", if wet { 1.0 } else { 0.0 }),
            ("source-density-test-temperature-known", 0.0),
        ],
    )
    .with_quantity(
        "source-cured-ply-thickness-min",
        QuantitySpec::dimensional(LENGTH_DIMS),
        min_t,
    )
    .unwrap()
    .with_quantity(
        "source-cured-ply-thickness-max",
        QuantitySpec::dimensional(LENGTH_DIMS),
        max_t,
    )
    .unwrap()
    .with_quantity(
        "source-conditioning-temperature",
        abs_temp_spec(),
        344.261_111_111_111_06,
    )
    .unwrap();
    if wet {
        dimless(p, &[("source-conditioning-relative-humidity", 0.85)])
    } else {
        p
    }
}

fn gfrp_binding_at(pack: &NormalizedPack, label: &str, temp_k: f64, wet: bool) -> SourcedPlyBinding {
    let q_warp = gfrp_coupon(1, wet)
        .with_quantity("temperature", abs_temp_spec(), temp_k)
        .unwrap();
    let q_fill = gfrp_coupon(2, wet)
        .with_quantity("temperature", abs_temp_spec(), temp_k)
        .unwrap();
    let q_shear = gfrp_coupon(3, wet)
        .with_quantity("temperature", abs_temp_spec(), temp_k)
        .unwrap();
    SourcedPlyBinding {
        label: label.to_string(),
        pack: pack.clone(),
        e1: PackScalarBinding {
            key: PropertyKey::new("tensile-modulus-warp", MODULUS_DIMS),
            query: q_warp.clone(),
        },
        e2: PackScalarBinding {
            key: PropertyKey::new("tensile-modulus-fill", MODULUS_DIMS),
            query: q_fill.clone(),
        },
        g12: PackScalarBinding {
            key: PropertyKey::new("shear-modulus-in-plane", MODULUS_DIMS),
            query: q_shear.clone(),
        },
        nu12: SourcedPoissonBinding::UnmeasuredInPack,
        density: PackScalarBinding {
            key: PropertyKey::new("source-group-density", DENSITY_DIMS),
            query: gfrp_coupon(1, false),
        },
        transverse_shear: None,
        thermal_expansion: None,
        axis1_tensile_strength: Some(PackScalarBinding {
            key: PropertyKey::new("tensile-strength-warp", MODULUS_DIMS),
            query: q_warp,
        }),
        axis2_tensile_strength: Some(PackScalarBinding {
            key: PropertyKey::new("tensile-strength-fill", MODULUS_DIMS),
            query: q_fill,
        }),
        shear_stress_02_percent_offset: Some(PackScalarBinding {
            key: PropertyKey::new("shear-stress-at-0.2-percent-offset", MODULUS_DIMS),
            query: q_shear.clone(),
        }),
        shear_stress_5_percent_strain: Some(PackScalarBinding {
            key: PropertyKey::new("shear-stress-at-5-percent-strain", MODULUS_DIMS),
            query: q_shear,
        }),
        selection: SelectionPolicy::SingleClaimOnly,
    }
}

#[test]
fn a05_store_reopen_cfrp_im7_8552_layup_rotation_dkt_fem_and_deterministic_replay() {
    let store = build_reopened_a05_store("cfrp-im7");
    let registry = LawRegistry::new();

    // 1. SQL discover() NCAMP IM7/8552 CFRP at RTD (295 K):
    let q_rtd = QueryPoint::new().with("temperature", 295.0).unwrap();
    let disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("young_modulus_longitudinal", MODULUS_DIMS),
                    PropertyKey::new("young_modulus_transverse", MODULUS_DIMS),
                    PropertyKey::new("shear_modulus_in_plane", MODULUS_DIMS),
                    PropertyKey::new("nu_lr", Dims::NONE),
                    PropertyKey::new("density", DENSITY_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_rtd.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover CFRP IM7/8552");
    assert!(
        disc.candidates
            .iter()
            .any(|c| c.pack.pack_id == CFRP_IM7 && c.status == DiscoveryStatus::Complete)
    );

    let cfrp_pack = load_pack(&store, CFRP_IM7);
    let binding = SourcedPlyBinding {
        label: "NCAMP Hexcel IM7/8552 RTD".into(),
        pack: cfrp_pack.clone(),
        e1: PackScalarBinding {
            key: PropertyKey::new("young_modulus_longitudinal", MODULUS_DIMS),
            query: q_rtd.clone(),
        },
        e2: PackScalarBinding {
            key: PropertyKey::new("young_modulus_transverse", MODULUS_DIMS),
            query: q_rtd.clone(),
        },
        g12: PackScalarBinding {
            key: PropertyKey::new("shear_modulus_in_plane", MODULUS_DIMS),
            query: q_rtd.clone(),
        },
        nu12: SourcedPoissonBinding::Measured {
            key: PropertyKey::new("nu_lr", Dims::NONE),
            query: q_rtd.clone(),
        },
        density: PackScalarBinding {
            key: PropertyKey::new("density", DENSITY_DIMS),
            query: q_rtd,
        },
        transverse_shear: None,
        thermal_expansion: None,
        axis1_tensile_strength: None,
        axis2_tensile_strength: None,
        shear_stress_02_percent_offset: None,
        shear_stress_5_percent_strain: None,
        selection: SelectionPolicy::SingleClaimOnly,
    };
    let ply = resolve_ply_from_pack(&binding).expect("resolve NCAMP CFRP ply");
    assert_eq!(ply.poisson_provenance, PoissonProvenance::MeasuredFromPack);
    assert_eq!(ply.receipt_hashes.len(), 5);

    // 2. Compare three distinct laminate layups of equal thickness (8 plies * 0.184 mm = 1.472 mm):
    //   - [0]_8 unidirectional
    //   - [0_2/90_2]_S cross-ply (outer 0-deg)
    //   - [90_2/0_2]_S cross-ply (outer 90-deg, rotated 90 deg)
    //   - [0/+45/-45/90]_S quasi-isotropic
    let t_ply = 0.000_184;
    let ud = LaminateLayup::uniform_material_from_degrees(&ply, t_ply, &[0.0; 8]).unwrap();
    let cp_0 = LaminateLayup::uniform_material_from_degrees(
        &ply,
        t_ply,
        &[0.0, 0.0, 90.0, 90.0, 90.0, 90.0, 0.0, 0.0],
    )
    .unwrap();
    let cp_90 = cp_0.rotated(PI * 0.5).unwrap();
    let qi = LaminateLayup::uniform_material_from_degrees(
        &ply,
        t_ply,
        &[0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0],
    )
    .unwrap();
    let qi_replay = LaminateLayup::uniform_material_from_degrees(
        &ply,
        t_ply,
        &[0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0],
    )
    .unwrap();
    assert_eq!(qi.laminate_identity, qi_replay.laminate_identity);

    // Quasi-isotropic [0/+45/-45/90]_S membrane stiffness is isotropic (E_x == E_y ~ 61.9 GPa)
    // and invariant under +45 deg rotation, while UD drops sharply off-axis at 45 deg!
    let eff_qi = qi.effective_moduli().unwrap();
    let eff_qi_45 = qi.rotated(FRAC_PI_4).unwrap().effective_moduli().unwrap();
    assert!((eff_qi.ex_membrane_pa - eff_qi.ey_membrane_pa).abs() / eff_qi.ex_membrane_pa < 1.0e-12);
    assert!((eff_qi.ex_membrane_pa - eff_qi_45.ex_membrane_pa).abs() / eff_qi.ex_membrane_pa < 1.0e-12);
    let ud_ex_45 = ply.off_axis_young_modulus_pa(FRAC_PI_4).unwrap();
    assert!(ud_ex_45 < 0.25 * eff_qi.ex_membrane_pa);

    // 3. Drive real fs-plate native DKT FEM modal solver on a 0.30 m x 0.15 m rectangular panel:
    let (a, b) = (0.30, 0.15);
    let sec_cp0 = cp_0.to_plate_section().expect("cp0 PlateSection");
    let sec_cp90 = cp_90.to_plate_section().expect("cp90 PlateSection");
    let nav_cp0 = navier_ss_orthotropic_mode_hz(&sec_cp0, a, b, 1, 1).unwrap();
    let nav_cp90 = navier_ss_orthotropic_mode_hz(&sec_cp90, a, b, 1, 1).unwrap();

    let mesh = PlateMesh::rectangle(a, b, 14, 10);
    let boundary = PlateMesh::rectangle_boundary(14, 10);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let m0 = assemble(&mesh, &sec_cp0, &boundary, &[], &opts).expect("assemble cp0");
    let m90 = assemble(&mesh, &sec_cp90, &boundary, &[], &opts).expect("assemble cp90");
    let w0 = 2.0 * PI * nav_cp0;
    let w90 = 2.0 * PI * nav_cp90;
    let rep0 = modes(&m0, (0.5 * w0 * w0, 1.5 * w0 * w0), &SliceOptions::default()).unwrap();
    let rep90 = modes(&m90, (0.5 * w90 * w90, 1.5 * w90 * w90), &SliceOptions::default()).unwrap();
    let fem_cp0 = rep0.modes[0].lambda.sqrt() / (2.0 * PI);
    let fem_cp90 = rep90.modes[0].lambda.sqrt() / (2.0 * PI);
    assert!((fem_cp0 - nav_cp0).abs() / nav_cp0 < 0.03);
    assert!((fem_cp90 - nav_cp90).abs() / nav_cp90 < 0.03);
    assert!(fem_cp90 > 1.80 * fem_cp0, "expected fem_cp90/fem_cp0 > 1.80, got {}", fem_cp90 / fem_cp0);
    assert!(((fem_cp90 / fem_cp0) - (nav_cp90 / nav_cp0)).abs() < 0.05);

    // 4. Out-of-domain temperature (320 K > 299.82 K RTD ceiling) MUST refuse!
    let mut bad_binding = binding;
    bad_binding.e1.query = QueryPoint::new().with("temperature", 320.0).unwrap();
    assert!(matches!(
        resolve_ply_from_pack(&bad_binding),
        Err(LaminateError::MatDbRefused { .. })
    ));

    println!(
        "A05 NCAMP IM7/8552 CFRP: UD E1={:.1}GPa E45={:.1}GPa | QI Ex={:.1}GPa | DKT f11 [0/90]_2S={fem_cp0:.1}Hz (nav={nav_cp0:.1}Hz) vs rotated 90deg={fem_cp90:.1}Hz (nav={nav_cp90:.1}Hz)",
        ud.effective_moduli().unwrap().ex_membrane_pa * 1e-9,
        ud_ex_45 * 1e-9,
        eff_qi.ex_membrane_pa * 1e-9
    );
}

#[test]
fn a05_store_reopen_gfrp_s2_glass_dry_vs_hot_wet_bracket_expansion_and_refusals() {
    let store = build_reopened_a05_store("gfrp-s2");
    let gfrp_pack = load_pack(&store, GFRP_S2);
    let g10cr_pack = load_pack(&store, G10CR);

    // 1. RTD dry (75 F = 297.0389 K) vs ETW2 hot-wet (250 F = 394.2611 K, 85% RH):
    let rtd_bind = gfrp_binding_at(&gfrp_pack, "S2-Glass/MTM45-1 RTD", 297.038_888_888_888_9, false);
    let etw2_bind = gfrp_binding_at(&gfrp_pack, "S2-Glass/MTM45-1 ETW2", 394.261_111_111_111_06, true);

    // Single-point resolve_ply_from_pack MUST refuse because nu_12 is unmeasured in NCAMP pack!
    assert!(matches!(
        resolve_ply_from_pack(&rtd_bind),
        Err(LaminateError::MissingPoissonRatio { .. })
    ));

    // Explicit sensitivity bracket nu_12 in [0.10, 0.20] for woven 8HS S-2 glass fabric:
    let (rtd_lo, rtd_hi) = resolve_ply_sensitivity_bracket(&rtd_bind, 0.10, 0.20).expect("RTD bracket");
    let (etw_lo, etw_hi) = resolve_ply_sensitivity_bracket(&etw2_bind, 0.10, 0.20).expect("ETW2 bracket");

    // Verify real hot-wet stiffness and shear-modulus degradation (exceeds bracket width!):
    let t_ply = 0.000_265; // nominal cured 6781 fabric ply thickness
    let layup_rtd_lo = LaminateLayup::uniform_material_from_degrees(&rtd_lo, t_ply, &[0.0, 45.0, -45.0, 0.0, 0.0, -45.0, 45.0, 0.0]).unwrap();
    let layup_rtd_hi = LaminateLayup::uniform_material_from_degrees(&rtd_hi, t_ply, &[0.0, 45.0, -45.0, 0.0, 0.0, -45.0, 45.0, 0.0]).unwrap();
    let layup_etw_lo = LaminateLayup::uniform_material_from_degrees(&etw_lo, t_ply, &[0.0, 45.0, -45.0, 0.0, 0.0, -45.0, 45.0, 0.0]).unwrap();
    let layup_etw_hi = LaminateLayup::uniform_material_from_degrees(&etw_hi, t_ply, &[0.0, 45.0, -45.0, 0.0, 0.0, -45.0, 45.0, 0.0]).unwrap();

    let eff_rtd_lo = layup_rtd_lo.effective_moduli().unwrap();
    let eff_rtd_hi = layup_rtd_hi.effective_moduli().unwrap();
    let eff_etw_lo = layup_etw_lo.effective_moduli().unwrap();
    let eff_etw_hi = layup_etw_hi.effective_moduli().unwrap();
    assert!(eff_etw_hi.ex_membrane_pa < eff_rtd_lo.ex_membrane_pa);
    assert!(eff_etw_hi.gxy_membrane_pa < eff_rtd_lo.gxy_membrane_pa);
    assert!(etw_lo.g12_pa < 0.55 * rtd_lo.g12_pa, "hot-wet G12 drops nearly in half");

    // 2. Compatible loading-mode checks under pure tension N_x = 120 kN/m on RTD vs ETW2:
    let load = LaminateResultants {
        force_n_m: [120_000.0, 0.0, 0.0],
        moment_n: [0.0, 0.0, 0.0],
    };
    let st_rtd = layup_rtd_lo.solve_midplane(&load, None).unwrap();
    let rec_rtd = layup_rtd_lo.recover_ply_stresses(&load, None, &st_rtd).unwrap();
    assert!(rec_rtd.max_force_equilibrium_err_n_m < 1.0e-7);
    let u_rtd_warp = layup_rtd_lo
        .check_ply_mode_utilization(&rec_rtd.plies[0], PlyStrengthMode::Axis1Tension)
        .unwrap();
    let u_rtd_sh02 = layup_rtd_lo
        .check_ply_mode_utilization(&rec_rtd.plies[1], PlyStrengthMode::InPlaneShearOffset02Percent)
        .unwrap();

    let st_etw = layup_etw_lo.solve_midplane(&load, None).unwrap();
    let rec_etw = layup_etw_lo.recover_ply_stresses(&load, None, &st_etw).unwrap();
    let u_etw_warp = layup_etw_lo
        .check_ply_mode_utilization(&rec_etw.plies[0], PlyStrengthMode::Axis1Tension)
        .unwrap();
    // Hot-wet strength drops ~30% so utilization increases markedly under identical load:
    assert!(u_etw_warp > 1.35 * u_rtd_warp);
    assert!(u_rtd_sh02 > 0.0);

    // 3. Verify compressive load is refused against tension-only warp strength:
    let comp_load = LaminateResultants {
        force_n_m: [-120_000.0, 0.0, 0.0],
        moment_n: [0.0, 0.0, 0.0],
    };
    let st_comp = layup_rtd_lo.solve_midplane(&comp_load, None).unwrap();
    let rec_comp = layup_rtd_lo.recover_ply_stresses(&comp_load, None, &st_comp).unwrap();
    assert!(matches!(
        layup_rtd_lo.check_ply_mode_utilization(&rec_comp.plies[0], PlyStrengthMode::Axis1Tension),
        Err(LaminateError::UnsupportedStrengthMode { .. })
    ));

    // 4. Directional thermal expansion check on NIST G-10CR glass-epoxy (normal vs warp):
    let q_exp = dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-pressure-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-cure-known", 0.0),
            ("source-fiber-volume-fraction-known", 0.0),
            ("source-resin-formulation-known", 0.0),
        ],
    );
    let exp_normal = evaluate_rebased_directional_expansion(
        &g10cr_pack,
        "linear-expansion-normal-relative-to-293k",
        &q_exp,
        ("temperature", Some(abs_temp_spec())),
        293.0,
        150.0,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("G10CR normal expansion");
    let exp_warp = evaluate_rebased_directional_expansion(
        &g10cr_pack,
        "linear-expansion-warp-relative-to-293k",
        &q_exp,
        ("temperature", Some(abs_temp_spec())),
        293.0,
        150.0,
        SelectionPolicy::SingleClaimOnly,
    )
    .expect("G10CR warp expansion");
    // Normal-to-fabric resin-dominated contraction is >2.5x larger than warp fiber-dominated contraction!
    assert!(exp_normal.rebased_strain.abs() > 2.5 * exp_warp.rebased_strain.abs());

    // 5. Conditioning, cure-cycle, and ply-count refusals on GFRP NCAMP pack:
    // (a) Hot-DRY (394.26 K with dry=1, wet=0) is unmeasured -> MUST refuse!
    let hot_dry = gfrp_binding_at(&gfrp_pack, "bad-hot-dry", 394.261_111_111_111_06, false);
    assert!(matches!(
        resolve_ply_sensitivity_bracket(&hot_dry, 0.10, 0.20),
        Err(LaminateError::MatDbRefused { .. })
    ));
    // (b) Wrong cure cycle (source-cure-cycle-mh = 0) -> MUST refuse!
    let mut bad_cure = rtd_bind.clone();
    bad_cure.e1.query = dimless(bad_cure.e1.query, &[("source-cure-cycle-mh", 0.0)]);
    assert!(matches!(
        resolve_ply_sensitivity_bracket(&bad_cure, 0.10, 0.20),
        Err(LaminateError::MatDbRefused { .. })
    ));
    // (c) Wrong ply count (16 instead of 12) -> MUST refuse!
    let mut bad_ply = rtd_bind;
    bad_ply.e1.query = dimless(bad_ply.e1.query, &[("source-ply-count", 16.0)]);
    assert!(matches!(
        resolve_ply_sensitivity_bracket(&bad_ply, 0.10, 0.20),
        Err(LaminateError::MatDbRefused { .. })
    ));

    println!(
        "A05 NCAMP MTM45-1/6781 S-2 Glass GFRP: RTD Ex=[{:.2},{:.2}]GPa G12={:.2}GPa -> ETW2(250F/wet) Ex=[{:.2},{:.2}]GPa G12={:.2}GPa | warp_util {:.3}->{:.3} | G10CR dEps(293->150K) normal={:.5} warp={:.5}",
        eff_rtd_lo.ex_membrane_pa * 1e-9,
        eff_rtd_hi.ex_membrane_pa * 1e-9,
        rtd_lo.g12_pa * 1e-9,
        eff_etw_lo.ex_membrane_pa * 1e-9,
        eff_etw_hi.ex_membrane_pa * 1e-9,
        etw_lo.g12_pa * 1e-9,
        u_rtd_warp,
        u_etw_warp,
        exp_normal.rebased_strain,
        exp_warp.rebased_strain
    );
}
