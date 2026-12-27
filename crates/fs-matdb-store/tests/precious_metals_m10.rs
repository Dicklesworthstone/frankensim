//! Full-stack M10 (`frankensim-7sga6.1.10`) E2E verification executed against
//! committed `data/matdb/seed-v1/` gold & silver material decks:
//!   - `silver-pure-smith-fickett-nist1995` (NIST single-crystal C11/C12/C44, polycrystal E/nu, Table 8 Cp/h/s)
//!   - `silver-pure-wrap-nist1995` (NIST derived isotropic shear modulus G & density at 293.15 K)
//!   - `silver-pure-nbs-c447` (NBS C447 hard-drawn Ag E/nu/rho + Table 67 k/Cp/alpha)
//!   - `silver-drawn-hard-uts-nbs-c101` (NBS C101 hard-drawn Ag UTS 353 MPa)
//!   - `silver-electroplate-cherneva2010` (Cherneva 2010 20 um electroplated Ag film E/nu/yield)
//!   - `silver-pure-ho-1972` (Ho et al. 1972 pure Ag k(T), 200..1000 K)
//!   - `silver-solid-nbs1989-thermochemistry` (NBS 1989 Ag(cr) M, Delta_f H^0, Delta_f G^0, S^0)
//!   - `gold-pure-nbs-c447` (NBS C447 Au annealed/cast/cold-rolled strengths, E/nu/rho, Table 67 k/Cp/alpha)
//!   - `gold-pure-ho-1972` (Ho et al. 1972 pure Au k(T), 200..1200 K)
//!   - `gold-14k-px0314` (PX0314 cold-worked 14k gold alloy mechanical/thermal comparison)
//!   - `gold-solid-nbs1989-thermochemistry` (NBS 1989 Au(cr) M, Delta_f H^0, Delta_f G^0, S^0)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_plate::laminate` (`OrthotropicPlySpec::from_cubic_crystal_001_wafer` single-crystal
//!    `(001)` Ag wafer `<100>` vs `<110>` Zener `A = 3.04` DKT FEM modal shift, pure Au vs 14k Au
//!    DKT FEM modal comparison, and `Au / Ag` bimetallic thermal bow against Timoshenko exact!)
//! -> `fs_thermal::building_envelope` (Ho 1972 nonlinear Kirchhoff steady Ag vs Au conduction,
//!    SDIRK2 transient Au/Ag thermal slab conservation & replay, missing-`Cp` transient refusal)
//! -> Cross-source thermodynamic checks (Born/bulk modulus identity `(C11+2C12)/3 == B_s`,
//!    Smith-Fickett Table 8 `integral Cp dT == h` and `integral Cp/T dT == s`, cross-check
//!    against NBS 1989 `S^0 / M`, plus optical/electrical/pressure/specimen/wire-diameter refusals).

#![deny(unsafe_code)]

use std::f64::consts::{FRAC_PI_4, PI};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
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
    CTE_DIMS, LaminateLayup, LaminateResultants, OrthotropicPlySpec, PlyLayer, PlyModeLimits,
    PoissonProvenance,
};
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, Pressure, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig,
    LayerHeatCapacitySource, SPECIFIC_HEAT_DIMS, THERMAL_CONDUCTIVITY_DIMS, WallFaceBoundary,
    semantic_absolute_temperature_spec as abs_temp_spec, semantic_thermal_conductivity_key,
    solve_steady_layered_wall, solve_transient_layered_wall,
};
use fs_thermal::pcb_electrothermal::ELECTRICAL_RESISTIVITY_DIMS;

const AG_SF95: &str = "silver-pure-smith-fickett-nist1995";
const AG_WRAP: &str = "silver-pure-wrap-nist1995";
const AG_C447: &str = "silver-pure-nbs-c447";
const AG_C101: &str = "silver-drawn-hard-uts-nbs-c101";
const AG_PLATE: &str = "silver-electroplate-cherneva2010";
const AG_HO: &str = "silver-pure-ho-1972";
const AG_THERMO: &str = "silver-solid-nbs1989-thermochemistry";
const AU_C447: &str = "gold-pure-nbs-c447";
const AU_HO: &str = "gold-pure-ho-1972";
const AU_14K: &str = "gold-14k-px0314";
const AU_THERMO: &str = "gold-solid-nbs1989-thermochemistry";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const SPEC_ENERGY_DIMS: Dims = Dims([2, 0, -2, 0, 0, 0]);
const MOLAR_MASS_DIMS: Dims = Dims([0, 1, 0, 0, 0, -1]);
const MOLAR_ENERGY_DIMS: Dims = Dims([2, 1, -2, 0, 0, -1]);
const MOLAR_ENTROPY_DIMS: Dims = Dims([2, 1, -2, -1, 0, -1]);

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
    let stamp_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-m10-precious-metals-{tag}-{}-{stamp_ns}-{seq}",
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
    let verified =
        NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes).expect("verify pack");
    assert_eq!(verified.to_bytes(), bytes);
    assert_eq!(verified.pack_id(), slug);
    verified
}

fn build_reopened_m10_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("m10-precious-metals.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        AG_SF95, AG_WRAP, AG_C447, AG_C101, AG_PLATE, AG_HO, AG_THERMO, AU_C447, AU_HO, AU_14K,
        AU_THERMO,
    ];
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
                    process: "m10-precious-metals".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest M10 bundle");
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
    match store.load_catalog_pack(pack_id).expect("load card") {
        CatalogPack::MaterialCard(card) => card.claims_pack().clone(),
        other => panic!("expected MaterialCard for {pack_id}, got {other:?}"),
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

fn pressure_spec() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(QuantityKind::Pressure, ValueForm::Static))
}

fn query_verified(pack: &NormalizedPack, key: &PropertyKey, point: &QueryPoint) -> (f64, ContentHash) {
    let ans = pack
        .claims()
        .query_typed(key, point, SelectionPolicy::SingleClaimOnly)
        .unwrap_or_else(|e| panic!("query {:?} on {} failed: {e}", key, pack.pack_id()));
    pack.claims()
        .verify_receipt(&ans.receipt)
        .expect("verify receipt");
    (ans.evidence.value.value, ans.receipt.content_hash())
}

fn sf95_cubic_query(temp_k: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-pressure-known", 0.0),
            ("source-measurement-frequency-known", 0.0),
            ("engineering-reference-model", 1.0),
        ],
    )
    .with_quantity("T", abs_temp_spec(), temp_k)
    .expect("sf95 T")
}

fn sf95_caloric_query(temp_k: f64) -> QueryPoint {
    dimless(QueryPoint::new(), &[("engineering-reference-model", 1.0)])
        .with_quantity("T", abs_temp_spec(), temp_k)
        .expect("caloric T")
        .with_quantity("p", QuantitySpec::dimensional(Pressure::DIMS), 101_000.0)
        .expect("caloric p")
}

fn nbs1989_query(temp_k: f64, pressure_pa: f64, specimen_qualified: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-standard-state", 1.0),
            ("source-elemental-reference-nbs1989", 1.0),
            ("source-phase-solid", 1.0),
            ("source-pure-species", 1.0),
            ("engineering-reference-model", 1.0),
            ("source-specimen-qualified", specimen_qualified),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .expect("nbs1989 T")
    .with_quantity("pressure", pressure_spec(), pressure_pa)
    .expect("nbs1989 P")
}

fn solve_plate_f11(sec: &PlateSection, a_m: f64, b_m: f64, nx: usize, ny: usize) -> (f64, f64) {
    let nav = navier_ss_orthotropic_mode_hz(sec, a_m, b_m, 1, 1).expect("navier f11");
    let mesh = PlateMesh::rectangle(a_m, b_m, nx, ny);
    let boundary = PlateMesh::rectangle_boundary(nx, ny);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let sys = assemble(&mesh, sec, &boundary, &[], &opts).expect("assemble plate");
    let w = 2.0 * PI * nav;
    let fem = modes(&sys, (0.5 * w * w, 1.5 * w * w), &SliceOptions::default())
        .expect("plate modes")
        .modes[0]
        .lambda
        .sqrt()
        / (2.0 * PI);
    (fem, nav)
}

#[test]
fn m10_store_reopen_silver_cubic_anisotropy_dkt_fem_and_precious_metal_mechanics() {
    let store = build_reopened_m10_store("cubic-mechanics");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds both Ho 1972 pure-metal conductivity packs at 300 K
    //    and both NBS 1989 thermochemistry packs at standard state (298.15 K, 1 bar).
    let disc_ho = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![semantic_thermal_conductivity_key("thermal-conductivity")],
                models: vec![],
                domain: DiscoveryDomain::LocalState(
                    QueryPoint::new()
                        .with_quantity("temperature", abs_temp_spec(), 300.0)
                        .unwrap(),
                ),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Ho 1972 Au/Ag");
    let mut ho_ids: Vec<&str> = disc_ho
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    ho_ids.sort_unstable();
    assert_eq!(ho_ids, vec![AU_HO, AG_HO]);

    let disc_th = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("molar-mass", MOLAR_MASS_DIMS),
                    PropertyKey::new("standard-molar-entropy", MOLAR_ENTROPY_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(nbs1989_query(298.15, 100_000.0, 0.0)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover NBS 1989 Au/Ag");
    let mut th_ids: Vec<&str> = disc_th
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    th_ids.sort_unstable();
    assert_eq!(th_ids, vec![AU_THERMO, AG_THERMO]);

    // 2. Single-crystal Silver (001) cubic elastic anisotropy from Smith & Fickett (NIST 1995):
    //    C11 = 123.99 GPa, C12 = 93.67 GPa, C44 = 46.12 GPa at 300 K -> Zener A = 3.042!!
    let p_sf95 = load_pack(&store, AG_SF95);
    let p_wrap = load_pack(&store, AG_WRAP);
    let p_ag_c447 = load_pack(&store, AG_C447);
    let p_ag_c101 = load_pack(&store, AG_C101);
    let p_ag_plate = load_pack(&store, AG_PLATE);
    let p_au_c447 = load_pack(&store, AU_C447);
    let p_au_14k = load_pack(&store, AU_14K);

    let q_300 = sf95_cubic_query(300.0);
    let (c11, h1) = query_verified(&p_sf95, &PropertyKey::new("cubic_adiabatic_c11", Pressure::DIMS), &q_300);
    let (c12, h2) = query_verified(&p_sf95, &PropertyKey::new("cubic_adiabatic_c12", Pressure::DIMS), &q_300);
    let (c44, h3) = query_verified(&p_sf95, &PropertyKey::new("cubic_adiabatic_c44", Pressure::DIMS), &q_300);
    let (b_s, _) = query_verified(&p_sf95, &PropertyKey::new("adiabatic_bulk_modulus", Pressure::DIMS), &q_300);
    // Exact cubic bulk modulus identity B_s = (C11 + 2 C12) / 3:
    let b_calc = (c11 + 2.0 * c12) / 3.0;
    assert!((b_calc - b_s).abs() / b_s < 1.0e-3);

    let (rho_ag, h4) = query_verified(
        &p_sf95,
        &PropertyKey::new("density", DENSITY_DIMS),
        &QueryPoint::new()
            .with_quantity("T", abs_temp_spec(), 293.15)
            .unwrap(),
    );
    let zener_ag = OrthotropicPlySpec::zener_anisotropy_ratio(c11, c12, c44).expect("Ag Zener A");
    assert!(
        (zener_ag - 3.0422).abs() < 1e-3,
        "unexpected single-crystal Ag Zener ratio at 300 K: {zener_ag}"
    );

    let ag_wafer = OrthotropicPlySpec::from_cubic_crystal_001_wafer(
        "Ag(001) 300K Smith-Fickett NIST 1995".into(),
        AG_SF95.into(),
        c11,
        c12,
        c44,
        rho_ag,
        None,
        vec![h1, h2, h3, h4],
    )
    .expect("construct Ag(001) ply");
    let e_100 = ag_wafer.e1_pa;
    let e_110 = ag_wafer.off_axis_young_modulus_pa(FRAC_PI_4).expect("E_<110>");
    // Because Ag has Zener A = 3.04, E_<110> (~84.1 GPa) is ~1.92x stiffer than E_<100> (~43.7 GPa)!
    assert!(
        e_110 / e_100 > 1.90 && e_110 / e_100 < 1.95,
        "Ag <110>/<100> modulus ratio: {:.4}",
        e_110 / e_100
    );

    // Native fs-plate DKT FEM modal comparison of <100> vs <110> 0.40 mm Ag(001) crystal strip:
    let layup_100 = LaminateLayup::uniform_material_from_degrees(&ag_wafer, 0.0004, &[0.0]).unwrap();
    let layup_110 = layup_100.rotated(FRAC_PI_4).unwrap();
    let sec_100 = layup_100.to_plate_section().expect("Ag <100> plate section");
    let sec_110 = layup_110.to_plate_section().expect("Ag <110> plate section");
    let (f100, nav100) = solve_plate_f11(&sec_100, 0.04, 0.01, 12, 4);
    let (f110, nav110) = solve_plate_f11(&sec_110, 0.04, 0.01, 12, 4);
    assert!((f100 - nav100).abs() / nav100 < 0.03);
    assert!((f110 - nav110).abs() / nav110 < 0.03);
    assert!(
        f110 > 1.11 * f100,
        "Ag <110> plate bending mode must be >11% higher than <100>: {f100:.1} vs {f110:.1} Hz"
    );
    assert!(((f110 / f100) - (nav110 / nav100)).abs() < 0.015);

    // 3. Cross-check polycrystalline Ag shear modulus (`silver-pure-wrap-nist1995`) vs
    //    Smith-Fickett Table 1 isotropic (E=82.5 GPa, nu=0.364) and work-hardening spectrum:
    let q_293 = QueryPoint::new()
        .with_quantity("T", abs_temp_spec(), 293.0)
        .unwrap();
    let q_29315 = QueryPoint::new()
        .with_quantity("T", abs_temp_spec(), 293.15)
        .unwrap();
    let (e_ag_poly, _) = query_verified(&p_sf95, &PropertyKey::new("young_modulus", Pressure::DIMS), &q_293);
    let (nu_ag_poly, _) = query_verified(&p_sf95, &PropertyKey::new("poisson_ratio", Dims::NONE), &q_293);
    let q_wrap = QueryPoint::new().with("T", 293.15).unwrap();
    let (g_wrap, _) = query_verified(&p_wrap, &PropertyKey::new("shear_modulus", Pressure::DIMS), &q_wrap);
    let g_from_enu = e_ag_poly / (2.0 * (1.0 + nu_ag_poly));
    assert!((g_wrap - g_from_enu).abs() / g_wrap < 0.003);

    // Thin-film electroplated Ag (20 um, yield 200 MPa) vs bulk hard-drawn Ag UTS (353 MPa):
    let q_plate = dimless(QueryPoint::new(), &[("test_temperature_known", 0.0)]);
    let (h_plate, _) = query_verified(&p_ag_plate, &PropertyKey::new("ply_thickness", LENGTH_DIMS), &q_plate);
    let (y_plate, _) = query_verified(&p_ag_plate, &PropertyKey::new("yield_strength", Pressure::DIMS), &q_plate);
    let (uts_ag_hard, _) = query_verified(
        &p_ag_c101,
        &PropertyKey::new("ultimate_tensile_strength_drawn_hard", Pressure::DIMS),
        &q_29315,
    );
    assert!((h_plate - 20.0e-6).abs() < 1e-12);
    assert!(uts_ag_hard > y_plate && (uts_ag_hard * 1e-6 - 353.0394).abs() < 1e-3);

    // 4. Gold metallurgical & DKT FEM modal comparison: pure Au (NBS C447) vs 14k Au (PX0314)!
    let (rho_au, _) = query_verified(&p_au_c447, &PropertyKey::new("density", DENSITY_DIMS), &q_29315);
    let (e_au, _) = query_verified(&p_au_c447, &PropertyKey::new("young_modulus", Pressure::DIMS), &q_29315);
    let (nu_au, _) = query_verified(&p_au_c447, &PropertyKey::new("poisson_ratio", Dims::NONE), &q_29315);
    let q_au_wire = q_29315
        .clone()
        .with_quantity("wire_diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.00127)
        .unwrap();
    let (uts_au_cold, _) = query_verified(
        &p_au_c447,
        &PropertyKey::new("ultimate_tensile_strength_cold_rolled_wire", Pressure::DIMS),
        &q_au_wire,
    );
    let (uts_au_sheet, _) = query_verified(
        &p_au_c447,
        &PropertyKey::new("ultimate_tensile_strength_annealed_sheet", Pressure::DIMS),
        &q_29315,
    );
    assert!(uts_au_cold > 1.75 * uts_au_sheet);

    let q_14k = QueryPoint::new().with("T", 293.15).unwrap();
    let (rho_14k, _) = query_verified(&p_au_14k, &PropertyKey::new("density", DENSITY_DIMS), &q_14k);
    let (e_14k, _) = query_verified(&p_au_14k, &PropertyKey::new("young_modulus", Pressure::DIMS), &q_14k);
    let (nu_14k, _) = query_verified(&p_au_14k, &PropertyKey::new("poisson_ratio", Dims::NONE), &q_14k);
    let (uts_14k, _) = query_verified(&p_au_14k, &PropertyKey::new("tensile_strength_cold_worked", Pressure::DIMS), &q_14k);
    assert!(uts_14k > 4.5 * uts_au_cold, "14k cold-worked alloy (1000 MPa) >> pure Au wire (216 MPa)");

    let sec_au = PlateSection::isotropic(e_au, nu_au, 0.002, rho_au).unwrap();
    let sec_14k = PlateSection::isotropic(e_14k, nu_14k, 0.002, rho_14k).unwrap();
    let (f_au, nav_au) = solve_plate_f11(&sec_au, 0.20, 0.15, 8, 6);
    let (f_14k, nav_14k) = solve_plate_f11(&sec_14k, 0.20, 0.15, 8, 6);
    assert!((f_au - nav_au).abs() / nav_au < 0.02);
    assert!((f_14k - nav_14k).abs() / nav_14k < 0.02);
    // 14k gold is lighter (13600 vs 19300) and stiffer (80 vs 71 GPa) -> > 1.20x higher f11!
    assert!(f_14k > 1.20 * f_au);

    // 5. Unsymmetric Au / Ag bimetallic thermal bow (NBS C447, Delta T = +100 K) vs exact Timoshenko!
    let (alpha_au, ha1) = query_verified(
        &p_au_c447,
        &PropertyKey::new("linear_thermal_expansion_coefficient", CTE_DIMS),
        &q_29315,
    );
    let (rho_ag_c447, _) = query_verified(&p_ag_c447, &PropertyKey::new("density", DENSITY_DIMS), &q_29315);
    let (e_ag_c447, _) = query_verified(&p_ag_c447, &PropertyKey::new("young_modulus", Pressure::DIMS), &q_29315);
    let (nu_ag_c447, _) = query_verified(&p_ag_c447, &PropertyKey::new("poisson_ratio", Dims::NONE), &q_29315);
    let (alpha_ag, ha2) = query_verified(
        &p_ag_c447,
        &PropertyKey::new("linear_thermal_expansion_coefficient", CTE_DIMS),
        &q_29315,
    );
    let mk_iso_ply = |label: &str, pack: &str, e: f64, nu: f64, rho: f64, a: f64, h: ContentHash| {
        OrthotropicPlySpec {
            label: label.into(),
            source_pack_id: pack.into(),
            e1_pa: e,
            e2_pa: e,
            nu12: nu,
            poisson_provenance: PoissonProvenance::MeasuredFromPack,
            g12_pa: e / (2.0 * (1.0 + nu)),
            density_kg_m3: rho,
            transverse_shear_pa: Some((e / (2.0 * (1.0 + nu)), e / (2.0 * (1.0 + nu)))),
            thermal_expansion_per_k: Some((a, a)),
            mode_limits: PlyModeLimits::default(),
            receipt_hashes: vec![h],
        }
    };
    let au_ply = mk_iso_ply("Au NBS-C447", AU_C447, e_au, nu_au, rho_au, alpha_au, ha1);
    let ag_ply = mk_iso_ply("Ag NBS-C447", AG_C447, e_ag_c447, nu_ag_c447, rho_ag_c447, alpha_ag, ha2);
    let h_layer = 0.0005;
    let bimetal = LaminateLayup::from_plies(vec![
        PlyLayer { spec: au_ply, thickness_m: h_layer, angle_rad: 0.0 },
        PlyLayer { spec: ag_ply, thickness_m: h_layer, angle_rad: 0.0 },
    ])
    .expect("Au/Ag bimetallic layup");
    let free = LaminateResultants::default();
    let st = bimetal
        .solve_midplane(&free, Some(100.0))
        .expect("solve Au/Ag thermal bow");
    let audit = bimetal
        .recover_ply_stresses(&free, Some(100.0), &st)
        .expect("audit Au/Ag thermal stress equilibrium");
    assert!(audit.max_force_equilibrium_err_n_m < 1e-6);
    assert!(audit.max_moment_equilibrium_err_n < 1e-9);
    // Exact biaxial Timoshenko formula for equal-thickness h_layer layers (m = 1, (1+m)^2 = 4,
    // total thickness h = 2*h_layer, biaxial modulus E'_i = E_i / (1 - nu_i)):
    let eb_au = e_au / (1.0 - nu_au);
    let eb_ag = e_ag_c447 / (1.0 - nu_ag_c447);
    let n_rat = eb_au / eb_ag;
    let kappa_timoshenko =
        24.0 * (alpha_ag - alpha_au) * 100.0 / (2.0 * h_layer * (14.0 + n_rat + 1.0 / n_rat));
    assert!(
        (st.curvature_1_m[0].abs() - kappa_timoshenko).abs() / kappa_timoshenko < 1e-10,
        "Au/Ag bimetallic curvature ({:.6}/m) must match exact biaxial Timoshenko ({kappa_timoshenko:.6}/m)",
        st.curvature_1_m[0]
    );

    println!(
        "m10_mechanics: Ag_Zener={zener_ag:.3} Ag_f11(<100>/<110>)={f100:.1}/{f110:.1}Hz Au/14k_f11={f_au:.1}/{f_14k:.1}Hz AuAg_bow={:.4}/m",
        st.curvature_1_m[0]
    );
}

#[test]
fn m10_thermal_kirchhoff_caloric_thermochemistry_and_refusals() {
    let store = build_reopened_m10_store("thermal-thermo");
    let p_au_ho = load_pack(&store, AU_HO);
    let p_ag_ho = load_pack(&store, AG_HO);
    let p_au_c447 = load_pack(&store, AU_C447);
    let p_ag_c447 = load_pack(&store, AG_C447);
    let p_sf95 = load_pack(&store, AG_SF95);
    let p_au_th = load_pack(&store, AU_THERMO);
    let p_ag_th = load_pack(&store, AG_THERMO);

    let k_sem = semantic_thermal_conductivity_key("thermal-conductivity");
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());

    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xA10,
                kernel_id: 0xA10,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let cfg = EnvelopeSolveConfig::default();

        // 1. Ho 1972 nonlinear Kirchhoff steady slabs (300 K -> 900 K, L = 20 mm): Ag conducts ~1.39x Au!
        let solve_ho = |pack: &NormalizedPack| {
            let layers = vec![EnvelopeLayerSpec {
                name: pack.pack_id().into(),
                thickness_m: 0.02,
                cells: 24,
                pack: pack.clone(),
                conductivity_key: k_sem.clone(),
                capacity_source: LayerHeatCapacitySource::SteadyOnly,
                base_query: QueryPoint::new(),
                temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            }];
            let sol = solve_steady_layered_wall(
                &layers,
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: 900.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
                &cfg,
                &cx,
            )
            .expect("steady Ho 1972 slab");
            let n = 400usize;
            let dt = 600.0 / (n as f64);
            let mut integral = 0.0;
            for i in 0..n {
                let tm = 300.0 + (i as f64 + 0.5) * dt;
                let qt = QueryPoint::new()
                    .with_quantity("temperature", abs_temp_spec(), tm)
                    .unwrap();
                integral += query_verified(pack, &k_sem, &qt).0 * dt;
            }
            let q_ref = integral / 0.02;
            let err = (sol.indoor_flux_w_m2 - q_ref).abs() / q_ref;
            assert!(err < 2e-4, "{} Kirchhoff err {err:.3e}", pack.pack_id());
            (sol.indoor_flux_w_m2, err)
        };
        let (q_au, err_au) = solve_ho(&p_au_ho);
        let (q_ag, err_ag) = solve_ho(&p_ag_ho);
        assert!(q_ag / q_au > 1.35 && q_ag / q_au < 1.44);

        // Missing Cp/rho refusal on Ho 1972 conductivity-only pack:
        let ho_tr_err = solve_transient_layered_wall(
            &[EnvelopeLayerSpec {
                name: "gold-ho-transient".into(),
                thickness_m: 0.01,
                cells: 4,
                pack: p_au_ho.clone(),
                conductivity_key: k_sem.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: QueryPoint::new(),
                temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            }],
            1.0,
            &[300.0; 4],
            0.1,
            4,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 400.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 300.0 },
                )
            },
            &cfg,
            &cx,
        )
        .expect_err("Ho 1972 gold lacks Cp/rho -> must refuse transient solve");
        assert!(matches!(
            ho_tr_err,
            BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
        ));

        // 2. SDIRK2 transient bilayer (NBS C447 pure Au | pure Ag evaluated at fixed 293.15 K
        //    reference properties with temperature_axis=None so validity is strictly honored):
        let q_29315 = QueryPoint::new()
            .with_quantity("T", abs_temp_spec(), 293.15)
            .unwrap();
        let k_dim = PropertyKey::new("thermal_conductivity", THERMAL_CONDUCTIVITY_DIMS);
        let cap_c447 = LayerHeatCapacitySource::DensityTimesSpecificHeat {
            density_key: PropertyKey::new("density", DENSITY_DIMS),
            specific_heat_key: PropertyKey::new("specific_heat_capacity", SPECIFIC_HEAT_DIMS),
        };
        let tr_layers = vec![
            EnvelopeLayerSpec {
                name: "gold-c447".into(),
                thickness_m: 0.005,
                cells: 5,
                pack: p_au_c447.clone(),
                conductivity_key: k_dim.clone(),
                capacity_source: cap_c447.clone(),
                base_query: q_29315.clone(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
            EnvelopeLayerSpec {
                name: "silver-c447".into(),
                thickness_m: 0.005,
                cells: 5,
                pack: p_ag_c447.clone(),
                conductivity_key: k_dim,
                capacity_source: cap_c447,
                base_query: q_29315.clone(),
                temperature_axis: None,
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            },
        ];
        let tr1 = solve_transient_layered_wall(
            &tr_layers,
            1.0,
            &[293.15; 10],
            0.05,
            8,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 343.15 },
                    WallFaceBoundary::Dirichlet { temperature_k: 293.15 },
                )
            },
            &cfg,
            &cx,
        )
        .expect("SDIRK2 Au/Ag bilayer");
        let tr2 = solve_transient_layered_wall(
            &tr_layers,
            1.0,
            &[293.15; 10],
            0.05,
            8,
            |_t| {
                (
                    WallFaceBoundary::Dirichlet { temperature_k: 343.15 },
                    WallFaceBoundary::Dirichlet { temperature_k: 293.15 },
                )
            },
            &cfg,
            &cx,
        )
        .expect("replay SDIRK2 Au/Ag bilayer");
        assert_eq!(tr1.final_temperatures_k, tr2.final_temperatures_k);
        assert!(tr1.max_step_relative_energy_err < 1e-10);
        assert!(
            (tr1.cumulative_stored_change_j
                - (tr1.cumulative_indoor_energy_j - tr1.cumulative_outdoor_energy_j))
                .abs()
                < 1e-5
        );

        // 3. Smith-Fickett Table 8 cryogenic caloric consistency (10..300 K at 101 kPa):
        //    integral Cp dT == h(300) - h(10) AND integral Cp/T dT == s(300) - s(10)!
        let cp_key = PropertyKey::new("specific-heat-capacity-cp", SPECIFIC_HEAT_DIMS);
        let h_key = PropertyKey::new("specific-enthalpy-relative-to-0-k", SPEC_ENERGY_DIMS);
        let s_key = PropertyKey::new("specific-entropy", SPECIFIC_HEAT_DIMS);
        let h10 = query_verified(&p_sf95, &h_key, &sf95_caloric_query(10.0)).0;
        let h300 = query_verified(&p_sf95, &h_key, &sf95_caloric_query(300.0)).0;
        let s10 = query_verified(&p_sf95, &s_key, &sf95_caloric_query(10.0)).0;
        let s300 = query_verified(&p_sf95, &s_key, &sf95_caloric_query(300.0)).0;
        let n_cal = 580usize;
        let dt_cal = 290.0 / (n_cal as f64);
        let mut dh_int = 0.0;
        let mut ds_int = 0.0;
        for i in 0..n_cal {
            let tm = 10.0 + (i as f64 + 0.5) * dt_cal;
            let cp = query_verified(&p_sf95, &cp_key, &sf95_caloric_query(tm)).0;
            dh_int += cp * dt_cal;
            ds_int += (cp / tm) * dt_cal;
        }
        assert!((dh_int - (h300 - h10)).abs() / (h300 - h10) < 0.005);
        assert!((ds_int - (s300 - s10)).abs() / (s300 - s10) < 0.005);

        // 4. Cross-source thermodynamic validation: NBS 1989 Ag(cr) S^0 / M vs Smith-Fickett Table 8!
        let q_std = nbs1989_query(298.15, 100_000.0, 0.0);
        let m_au = query_verified(&p_au_th, &PropertyKey::new("molar-mass", MOLAR_MASS_DIMS), &q_std).0;
        let m_ag = query_verified(&p_ag_th, &PropertyKey::new("molar-mass", MOLAR_MASS_DIMS), &q_std).0;
        let hf_au = query_verified(&p_au_th, &PropertyKey::new("standard-molar-formation-enthalpy", MOLAR_ENERGY_DIMS), &q_std).0;
        let gf_au = query_verified(&p_au_th, &PropertyKey::new("standard-molar-formation-gibbs-energy", MOLAR_ENERGY_DIMS), &q_std).0;
        let s0_au = query_verified(&p_au_th, &PropertyKey::new("standard-molar-entropy", MOLAR_ENTROPY_DIMS), &q_std).0;
        let s0_ag = query_verified(&p_ag_th, &PropertyKey::new("standard-molar-entropy", MOLAR_ENTROPY_DIMS), &q_std).0;
        assert_eq!(hf_au, 0.0);
        assert_eq!(gf_au, 0.0);
        assert!(m_au > 1.8 * m_ag && s0_au > s0_ag);
        let s_ag_nbs_specific = s0_ag / m_ag; // J/(kg K) at 298.15 K
        let s_ag_sf_298 = query_verified(&p_sf95, &s_key, &sf95_caloric_query(298.15)).0;
        assert!(
            (s_ag_nbs_specific - s_ag_sf_298).abs() / s_ag_nbs_specific < 0.003,
            "NBS 1989 S^0/M ({s_ag_nbs_specific:.2}) must agree with Smith-Fickett Table 8 ({s_ag_sf_298:.2})"
        );

        // 5. Optical, electrical, standard-state, and wire-diameter refusals:
        // (a) No optical refractive-index / extinction or electrical-resistivity authority on
        //     pure bulk mechanical/thermal Au/Ag decks (no copper substitution!):
        for (pack, q) in [(&p_au_c447, q_29315.clone()), (&p_ag_c447, q_29315.clone())] {
            assert!(
                pack.claims()
                    .query_typed(
                        &PropertyKey::new("refractive-index", Dims::NONE),
                        &q,
                        SelectionPolicy::SingleClaimOnly,
                    )
                    .is_err(),
                "{} must refuse unmodeled optical refractive-index",
                pack.pack_id()
            );
            assert!(
                pack.claims()
                    .query_typed(
                        &PropertyKey::new("electrical-resistivity", ELECTRICAL_RESISTIVITY_DIMS),
                        &q,
                        SelectionPolicy::SingleClaimOnly,
                    )
                    .is_err(),
                "{} must refuse unmodeled electrical-resistivity",
                pack.pack_id()
            );
        }
        // (b) NBS 1989 thermochemistry refuses 1 atm (101325 Pa != 1 bar) and specimen-qualified=1:
        assert!(
            p_au_th
                .claims()
                .query_typed(
                    &PropertyKey::new("standard-molar-entropy", MOLAR_ENTROPY_DIMS),
                    &nbs1989_query(298.15, 101_325.0, 0.0),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );
        assert!(
            p_ag_th
                .claims()
                .query_typed(
                    &PropertyKey::new("standard-molar-entropy", MOLAR_ENTROPY_DIMS),
                    &nbs1989_query(298.15, 100_000.0, 1.0),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );
        // (c) Smith-Fickett cubic curves refuse 350 K > 300 K; Au C447 UTS refuses wrong wire diameter:
        assert!(
            p_sf95
                .claims()
                .query_typed(
                    &PropertyKey::new("cubic_adiabatic_c11", Pressure::DIMS),
                    &sf95_cubic_query(350.0),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );
        assert!(
            p_au_c447
                .claims()
                .query_typed(
                    &PropertyKey::new("ultimate_tensile_strength_annealed_rod", Pressure::DIMS),
                    &q_29315
                        .with_quantity("wire_diameter", QuantitySpec::dimensional(LENGTH_DIMS), 0.005)
                        .unwrap(),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );

        println!(
            "m10_thermal: q_Au={q_au:.0} q_Ag={q_ag:.0}W/m2 ({:.3}x, errs={err_au:.2e}/{err_ag:.2e}) Ag_dH_int={dh_int:.1}J/kg Ag_S0_NBS={s_ag_nbs_specific:.2} vs SF95={s_ag_sf_298:.2}J/kgK",
            q_ag / q_au
        );
    });
}
