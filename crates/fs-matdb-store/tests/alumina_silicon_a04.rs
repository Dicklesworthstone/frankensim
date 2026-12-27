//! Full-stack A04 (`frankensim-7sga6.5.4`) E2E verification executed against
//! committed `data/matdb/seed-v1/` alumina & silicon material decks:
//!   - `silicon-cubic-25c-nasa-rp1057` (NASA RP-1057 6x6 cubic stiffness tensor at 25 C)
//!   - `silicon-high-purity-thermal-reference` (Ho 1972 k(T) & NASA 2002 Cp(T), 250..1685 K)
//!   - `silicon-nist-thermal-expansion-reference` (NIST linear thermal expansion, 13..600 K)
//!   - `alumina-sintered-995-nist-munro-1997` (NIST SRD 150 / Munro 1997 99.5% alpha-Al2O3)
//!   - `alumina-alpha-nist-shomate-caloric` (NIST-JANAF alpha-Al2O3 Shomate Cp, 298..2327 K)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_material::state_point::resolve_elastic_tensor_state_point`
//! -> `fs_plate::laminate` (cubic `(001)` wafer `<100>` vs `<110>` DKT FEM modal anisotropy &
//!    unsymmetric `[Al2O3 / Si]` bimetallic thermal bow)
//! -> `fs_thermal::building_envelope` (nonlinear steady & SDIRK2 transient `Si / Al2O3` heat
//!    spreader, Munro `293.2..773.1 K` heat-capacity gap refusal, and NIST-JANAF Shomate caloric
//!    enthalpy/entropy integration).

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
    SelectionPolicy, UncertaintyModel,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_material::state_point::{MaterialPropertySelection, resolve_elastic_tensor_state_point};
use fs_plate::directional_panel::navier_ss_orthotropic_mode_hz;
use fs_plate::laminate::{
    CTE_DIMS, DENSITY_DIMS, LaminateError, LaminateLayup, LaminateResultants, MODULUS_DIMS,
    OrthotropicPlySpec, PlyLayer, PlyModeLimits, PoissonProvenance,
};
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, SliceOptions, assemble, modes};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, EnvelopeLayerSpec, EnvelopeSolveConfig, LayerHeatCapacitySource,
    SPECIFIC_HEAT_DIMS, WallFaceBoundary, semantic_absolute_temperature_spec as abs_temp_spec,
    semantic_thermal_conductivity_key, solve_steady_layered_wall, solve_transient_layered_wall,
};

const SI_CUBIC: &str = "silicon-cubic-25c-nasa-rp1057";
const SI_THERMAL: &str = "silicon-high-purity-thermal-reference";
const SI_CTE: &str = "silicon-nist-thermal-expansion-reference";
const ALUMINA_MUNRO: &str = "alumina-sintered-995-nist-munro-1997";
const ALUMINA_SHOMATE: &str = "alumina-alpha-nist-shomate-caloric";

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
        "frankensim-a04-alumina-silicon-{tag}-{}-{nonce}-{seq}",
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

fn build_reopened_a04_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("a04-alumina-silicon.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [SI_CUBIC, SI_THERMAL, SI_CTE, ALUMINA_MUNRO, ALUMINA_SHOMATE];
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
                    process: "a04-alumina-silicon".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest A04 bundle");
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

fn load_card(store: &MaterialStore, pack_id: &str) -> NormalizedMaterialCardPack {
    match store.load_catalog_pack(pack_id).expect("load card") {
        CatalogPack::MaterialCard(card) => card,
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

fn si_cte_query(temp_k: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-family-nist-silicon", 1.0),
            ("source-processing-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-specimens-matched", 0.0),
            ("source-orientation-known", 1.0),
            ("source-product-form-known", 0.0),
            ("source-coefficient-length-convention-known", 0.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .expect("si cte T")
}

fn alumina_munro_query(temp_k: f64) -> QueryPoint {
    dimless(QueryPoint::new(), &[("source-sintered-alumina-995", 1.0)])
        .with_quantity("temperature", abs_temp_spec(), temp_k)
        .expect("munro T")
}

fn alumina_shomate_query(temp_k: f64, pressure_pa: f64, specimen_qualified: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-standard-state", 1.0),
            ("source-phase-alumina-alpha", 1.0),
            ("source-fit-branch", 1.0),
            ("engineering-reference-model", 1.0),
            ("source-specimen-qualified", specimen_qualified),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .expect("shomate T")
    .with_quantity("source-standard-pressure", pressure_spec(), pressure_pa)
    .expect("shomate P")
}

#[test]
fn a04_store_reopen_silicon_cubic_anisotropy_dkt_fem_and_alumina_bilayer_thermal_bow() {
    let store = build_reopened_a04_store("cubic-bilayer");
    let registry = LawRegistry::new();

    // 1. SQL discover() finds high-purity silicon and sintered alumina thermal packs.
    let q_si_th = dimless(QueryPoint::new(), &[("source-high-purity", 1.0)])
        .with_quantity("temperature", abs_temp_spec(), 300.0)
        .unwrap();
    let disc_si = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    semantic_thermal_conductivity_key("thermal-conductivity"),
                    PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS),
                    PropertyKey::new("density", DENSITY_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_si_th),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Si thermal");
    assert!(
        disc_si
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == SI_THERMAL && c.status == DiscoveryStatus::Complete)
    );

    // 2. Resolve full 6x6 cubic stiffness tensor from `silicon-cubic-25c-nasa-rp1057`.
    let si_cubic_card = load_card(&store, SI_CUBIC);
    let claims = si_cubic_card.card().claims();
    let mut entries: [[Option<PropertyKey>; 6]; 6] =
        core::array::from_fn(|_| core::array::from_fn(|_| None));
    for (_, claim) in claims.claims_ordered() {
        if let Some(component) = claim.key.elastic_component() {
            let (row, col) = component.indices();
            assert!(entries[row][col].replace(claim.key.clone()).is_none());
            assert!(matches!(claim.uncertainty, UncertaintyModel::Unstated));
        }
    }
    let keys = entries.map(|row| row.map(|e| e.expect("explicit 6x6 tensor entry")));
    let q_si_25c = dimless(QueryPoint::new(), &[("source-pressure-known", 0.0)])
        .with_quantity("T", abs_temp_spec(), 298.15)
        .unwrap();
    let si_state = resolve_elastic_tensor_state_point(
        si_cubic_card.card(),
        &q_si_25c,
        &keys,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("resolve Si 6x6 cubic tensor");
    assert_eq!(si_state.resolved().properties().len(), 37);
    let mut si_receipts = Vec::with_capacity(38);
    for prop in si_state.resolved().properties() {
        claims
            .verify_receipt(&prop.answer().receipt)
            .expect("verify Si tensor receipt");
        si_receipts.push(prop.answer().receipt.content_hash());
    }

    // Also pull sourced NIST silicon CTE at 298.15 K (~2.57e-6 K^-1).
    let si_cte_pack = load_card(&store, SI_CTE).claims_pack().clone();
    let cte_key = PropertyKey::new("linear-thermal-expansion-coefficient", CTE_DIMS);
    let si_cte_ans = si_cte_pack
        .claims()
        .query_typed(
            &cte_key,
            &si_cte_query(298.15),
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("query NIST Si CTE");
    si_cte_pack
        .claims()
        .verify_receipt(&si_cte_ans.receipt)
        .expect("verify Si CTE receipt");
    let si_alpha = si_cte_ans.evidence.value.value;
    assert!(
        (si_alpha - 2.57e-6).abs() < 0.10e-6,
        "unexpected NIST Si CTE at 298.15 K: {si_alpha}"
    );
    si_receipts.push(si_cte_ans.receipt.content_hash());

    // Build cubic (001) Si wafer ply from resolved 6x6 tensor -> check Zener & <110>/<100> ratio.
    let c = si_state.stiffness_pa();
    let zener = OrthotropicPlySpec::zener_anisotropy_ratio(c[0][0], c[0][1], c[3][3])
        .expect("Zener A");
    assert!((zener - 1.5635).abs() < 1.0e-3);
    let si_ply = OrthotropicPlySpec::from_resolved_cubic_elastic_tensor(
        "Si(001) 25C NASA RP-1057".into(),
        SI_CUBIC.into(),
        c,
        si_state.density_kg_m3(),
        Some((si_alpha, si_alpha)),
        si_receipts,
    )
    .expect("construct Si(001) ply");
    let e_100 = si_ply.e1_pa;
    let e_110 = si_ply.off_axis_young_modulus_pa(FRAC_PI_4).expect("E_<110>");
    assert!((e_100 * 1e-9 - 130.18).abs() < 0.1);
    assert!((e_110 * 1e-9 - 169.10).abs() < 0.1);

    // 3. Native fs-plate DKT FEM modal comparison of <100> vs <110> (45 deg) 525 um Si wafer strip.
    let t_si = 0.000_525;
    let layup_100 = LaminateLayup::uniform_material_from_degrees(&si_ply, t_si, &[0.0]).unwrap();
    let layup_110 = layup_100.rotated(FRAC_PI_4).unwrap();
    let sec_100 = layup_100.to_plate_section().expect("sec <100>");
    let sec_110 = layup_110.to_plate_section().expect("sec <110>");
    let (a, b) = (0.06, 0.015);
    let nav_100 = navier_ss_orthotropic_mode_hz(&sec_100, a, b, 1, 1).unwrap();
    let nav_110 = navier_ss_orthotropic_mode_hz(&sec_110, a, b, 1, 1).unwrap();
    let mesh = PlateMesh::rectangle(a, b, 14, 6);
    let boundary = PlateMesh::rectangle_boundary(14, 6);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let m100 = assemble(&mesh, &sec_100, &boundary, &[], &opts).unwrap();
    let m110 = assemble(&mesh, &sec_110, &boundary, &[], &opts).unwrap();
    let w100 = 2.0 * PI * nav_100;
    let w110 = 2.0 * PI * nav_110;
    let f100 = modes(&m100, (0.5 * w100 * w100, 1.5 * w100 * w100), &SliceOptions::default())
        .unwrap()
        .modes[0]
        .lambda
        .sqrt()
        / (2.0 * PI);
    let f110 = modes(&m110, (0.5 * w110 * w110, 1.5 * w110 * w110), &SliceOptions::default())
        .unwrap()
        .modes[0]
        .lambda
        .sqrt()
        / (2.0 * PI);
    assert!((f100 - nav_100).abs() / nav_100 < 0.03);
    assert!((f110 - nav_110).abs() / nav_110 < 0.03);
    assert!(
        f110 > 1.04 * f100,
        "crystal rotation <100>-><110> must stiffen wafer: f100={f100:.2}Hz f110={f110:.2}Hz"
    );
    assert!(
        ((f110 / f100) - (nav_110 / nav_100)).abs() < 0.015,
        "DKT <110>/<100> ratio {:.4} drifted from Navier {:.4}",
        f110 / f100,
        nav_110 / nav_100
    );

    // 4. Resolve Munro 99.5% sintered alpha-Al2O3 at 293.15 K and assemble unsymmetric [Al2O3 / Si] bilayer.
    let munro_pack = load_card(&store, ALUMINA_MUNRO).claims_pack().clone();
    let q_munro_20c = alumina_munro_query(293.15);
    let e_al = munro_pack
        .claims()
        .query_typed(
            &PropertyKey::new("young-modulus", MODULUS_DIMS),
            &q_munro_20c,
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("Munro E");
    let g_al = munro_pack
        .claims()
        .query_typed(
            &PropertyKey::new("shear-modulus", MODULUS_DIMS),
            &q_munro_20c,
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("Munro G");
    let nu_al = munro_pack
        .claims()
        .query_typed(
            &PropertyKey::new("poisson-ratio", Dims::NONE),
            &q_munro_20c,
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("Munro nu");
    let rho_al = munro_pack
        .claims()
        .query_typed(
            &PropertyKey::new("density", DENSITY_DIMS),
            &q_munro_20c,
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("Munro rho");
    let q_munro_cte = dimless(QueryPoint::new(), &[("source-sintered-alumina-995", 1.0)])
        .with_quantity("source-reference-temperature", abs_temp_spec(), 273.15)
        .unwrap()
        .with_quantity("source-range-end-temperature", abs_temp_spec(), 293.15)
        .unwrap();
    let cte_al = munro_pack
        .claims()
        .query_typed(
            &PropertyKey::new("mean-linear-thermal-expansion-coefficient", CTE_DIMS),
            &q_munro_cte,
            SelectionPolicy::SingleClaimOnly,
        )
        .expect("Munro mean CTE");
    for ans in [&e_al, &g_al, &nu_al, &rho_al, &cte_al] {
        munro_pack.claims().verify_receipt(&ans.receipt).unwrap();
    }
    let e_al_val = e_al.evidence.value.value;
    let g_al_val = g_al.evidence.value.value;
    let nu_al_val = nu_al.evidence.value.value;
    // Check isotropic elastic consistency G ~= E / (2 (1 + nu)) within 0.2%:
    let g_iso = e_al_val / (2.0 * (1.0 + nu_al_val));
    assert!((g_al_val - g_iso).abs() / g_iso < 0.002);
    let alpha_al_val = cte_al.evidence.value.value;
    assert!(alpha_al_val > 1.7 * si_alpha, "Al2O3 CTE (4.6e-6) > Si CTE (2.57e-6)");

    let al_ply = OrthotropicPlySpec {
        label: "Sintered 99.5% Al2O3 20C (Munro 1997)".into(),
        source_pack_id: ALUMINA_MUNRO.into(),
        e1_pa: e_al_val,
        e2_pa: e_al_val,
        nu12: nu_al_val,
        poisson_provenance: PoissonProvenance::MeasuredFromPack,
        g12_pa: g_al_val,
        density_kg_m3: rho_al.evidence.value.value,
        transverse_shear_pa: Some((g_al_val, g_al_val)),
        thermal_expansion_per_k: Some((alpha_al_val, alpha_al_val)),
        mode_limits: PlyModeLimits::default(),
        receipt_hashes: vec![
            e_al.receipt.content_hash(),
            g_al.receipt.content_hash(),
            nu_al.receipt.content_hash(),
            rho_al.receipt.content_hash(),
            cte_al.receipt.content_hash(),
        ],
    };

    // Unsymmetric ceramic-on-silicon bilayer [Al2O3 (0.635 mm) / Si(001) (0.525 mm)]:
    let bilayer = LaminateLayup::from_plies(vec![
        PlyLayer {
            spec: al_ply,
            thickness_m: 0.000_635,
            angle_rad: 0.0,
        },
        PlyLayer {
            spec: si_ply,
            thickness_m: t_si,
            angle_rad: 0.0,
        },
    ])
    .expect("build [Al2O3/Si] bilayer");
    assert!(!bilayer.is_symmetric());
    assert!(matches!(
        bilayer.to_plate_section(),
        Err(LaminateError::UnsymmetricLaminateForPlateSection { .. })
    ));

    // Free-edge bimetallic thermal bow under delta_T = +100 K (Al2O3 expands more than Si!):
    let free = LaminateResultants::default();
    let st1 = bilayer.solve_midplane(&free, Some(100.0)).expect("thermal bow");
    let st2 = bilayer.solve_midplane(&free, Some(100.0)).expect("replay bow");
    assert_eq!(st1.strain0, st2.strain0);
    assert_eq!(st1.curvature_1_m, st2.curvature_1_m);
    assert!(st1.relative_residual < 1.0e-13);
    assert!(st1.curvature_1_m[0].abs() > 0.15, "nonzero bimetallic bow expected");
    assert!(
        (st1.curvature_1_m[0] - st1.curvature_1_m[1]).abs() / st1.curvature_1_m[0].abs() < 1.0e-12,
        "cubic (001) + isotropic Al2O3 thermal bow is equibiaxial (kappa_x == kappa_y)"
    );
    let audit = bilayer
        .recover_ply_stresses(&free, Some(100.0), &st1)
        .expect("recover bilayer stresses");
    assert!(audit.max_force_equilibrium_err_n_m < 1.0e-6);
    assert!(audit.max_moment_equilibrium_err_n < 1.0e-9);

    // 5. Domain, doping/electrical, and condition refusals:
    let q_si_ood = dimless(QueryPoint::new(), &[("source-pressure-known", 0.0)])
        .with_quantity("T", abs_temp_spec(), 350.0)
        .unwrap();
    assert!(
        resolve_elastic_tensor_state_point(
            si_cubic_card.card(),
            &q_si_ood,
            &keys,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err(),
        "25 C silicon cubic stiffness must refuse 350 K extrapolation"
    );
    let q_si_bad_p = dimless(QueryPoint::new(), &[("source-pressure-known", 1.0)])
        .with_quantity("T", abs_temp_spec(), 298.15)
        .unwrap();
    assert!(
        resolve_elastic_tensor_state_point(
            si_cubic_card.card(),
            &q_si_bad_p,
            &keys,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err()
    );
    // Refusal of wrong material identity flag on Munro alumina:
    let q_bad_al = dimless(QueryPoint::new(), &[("source-sintered-alumina-995", 0.0)])
        .with_quantity("temperature", abs_temp_spec(), 293.15)
        .unwrap();
    assert!(
        munro_pack
            .claims()
            .query_typed(
                &PropertyKey::new("young-modulus", MODULUS_DIMS),
                &q_bad_al,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    // Refusal of electrical conductivity / carrier doping on elemental silicon & alumina packs:
    let si_th_pack = load_card(&store, SI_THERMAL).claims_pack().clone();
    assert!(
        si_th_pack
            .claims()
            .query_typed(
                &PropertyKey::new("electrical-conductivity", Dims([-3, -1, 3, 0, 2, 0])),
                &dimless(QueryPoint::new(), &[("source-high-purity", 1.0)])
                    .with_quantity("temperature", abs_temp_spec(), 300.0)
                    .unwrap(),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "elemental silicon pack must refuse unmodeled electrical conductivity / doping"
    );
    assert!(
        munro_pack
            .claims()
            .query_typed(
                &PropertyKey::new("electrical-conductivity", Dims([-3, -1, 3, 0, 2, 0])),
                &q_munro_20c,
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );

    println!(
        "a04_cubic_bilayer: Zener={zener:.4} E_<100>={:.2}GPa E_<110>={:.2}GPa f11_<100>={f100:.1}Hz f11_<110>={f110:.1}Hz bow_kappa={:.4}/m force_err={:.2e}",
        e_100 * 1e-9,
        e_110 * 1e-9,
        st1.curvature_1_m[0],
        audit.max_force_equilibrium_err_n_m
    );
}

#[test]
fn a04_si_alumina_nonlinear_thermal_stack_shomate_caloric_and_munro_gap_refusal() {
    let store = build_reopened_a04_store("thermal-caloric");
    let si_th = load_card(&store, SI_THERMAL).claims_pack().clone();
    let munro = load_card(&store, ALUMINA_MUNRO).claims_pack().clone();
    let shomate = load_card(&store, ALUMINA_SHOMATE).claims_pack().clone();
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let t_axis = Some(("temperature".to_string(), Some(abs_temp_spec())));
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
    let cx = Cx::new(
        &gate,
        arena,
        StreamKey {
            seed: 0xA04,
            kernel_id: 0xA04,
            tile: 0,
            iteration: 0,
        },
        Budget::INFINITE,
        ExecMode::Deterministic,
    );
    let cfg = EnvelopeSolveConfig::default();

    // 1. High-flux steady nonlinear Si (2 mm) / Al2O3 (5 mm) heat spreader across 320..620 K.
    // Both k_Si(T) and k_Al2O3(T) drop steeply with temperature!
    let steady_layers = vec![
        EnvelopeLayerSpec {
            name: "silicon-die".into(),
            thickness_m: 0.002,
            cells: 6,
            pack: si_th.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: dimless(QueryPoint::new(), &[("source-high-purity", 1.0)]),
            temperature_axis: t_axis.clone(),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 1.0e-5,
        },
        EnvelopeLayerSpec {
            name: "alumina-substrate".into(),
            thickness_m: 0.005,
            cells: 10,
            pack: munro.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: dimless(QueryPoint::new(), &[("source-sintered-alumina-995", 1.0)]),
            temperature_axis: t_axis.clone(),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        },
    ];
    let q_in = 8.0e5; // 80 W/cm^2 power-electronics heat flux
    let steady1 = solve_steady_layered_wall(
        &steady_layers,
        1.0e-4,
        WallFaceBoundary::HeatFlux {
            inward_flux_w_m2: q_in,
        },
        WallFaceBoundary::Dirichlet {
            temperature_k: 320.0,
        },
        &cfg,
        &cx,
    )
    .expect("steady nonlinear Si/Al2O3 heat spreader");
    let steady2 = solve_steady_layered_wall(
        &steady_layers,
        1.0e-4,
        WallFaceBoundary::HeatFlux {
            inward_flux_w_m2: q_in,
        },
        WallFaceBoundary::Dirichlet {
            temperature_k: 320.0,
        },
        &cfg,
        &cx,
    )
    .expect("replay steady");
    assert_eq!(steady1.cell_temperatures_k, steady2.cell_temperatures_k);
    assert!(steady1.indoor_surface_temp_k > 480.0 && steady1.indoor_surface_temp_k < 650.0);
    // Nonlinear k(T) drops significantly below room-temperature values (148 and 33 W/m/K):
    assert!(steady1.layers[0].k_effective_w_m_k < 100.0);
    assert!(steady1.layers[1].k_effective_w_m_k < 26.0);
    assert!(steady1.max_interface_flux_defect_w_m2 / q_in < 1.0e-11);

    // 2. Deliberate Munro Cp gap refusal: between 293.2 K and 773.1 K Munro has NO Cp claim.
    // Requesting transient Auto capacity at T_init = 400 K MUST fail closed!
    let transient_layers = vec![
        EnvelopeLayerSpec {
            name: "silicon-die".into(),
            thickness_m: 0.002,
            cells: 4,
            pack: si_th.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: dimless(QueryPoint::new(), &[("source-high-purity", 1.0)]),
            temperature_axis: t_axis.clone(),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        },
        EnvelopeLayerSpec {
            name: "alumina-substrate".into(),
            thickness_m: 0.005,
            cells: 6,
            pack: munro.clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::Auto,
            base_query: dimless(QueryPoint::new(), &[("source-sintered-alumina-995", 1.0)]),
            temperature_axis: t_axis,
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        },
    ];
    let err_gap = solve_transient_layered_wall(
        &transient_layers,
        1.0e-4,
        &[400.0; 10],
        0.05,
        4,
        |_t| {
            (
                WallFaceBoundary::Dirichlet {
                    temperature_k: 450.0,
                },
                WallFaceBoundary::Dirichlet {
                    temperature_k: 400.0,
                },
            )
        },
        &cfg,
        &cx,
    )
    .expect_err("Munro 293.2..773.1 K Cp gap must refuse transient solve");
    assert!(matches!(
        err_gap,
        BuildingEnvelopeError::MatDbRefused { .. }
            | BuildingEnvelopeError::MissingHeatCapacityForTransient { .. }
    ));

    // 3. Valid high-temperature transient overlap [800 K, 1000 K]: BOTH Si and Munro Al2O3 have
    // full k(T), rho(T), Cp(T) curves -> SDIRK2 succeeds with exact First-Law conservation!
    let tr1 = solve_transient_layered_wall(
        &transient_layers,
        1.0e-4,
        &[800.0; 10],
        0.10,
        10,
        |_t| {
            (
                WallFaceBoundary::Dirichlet {
                    temperature_k: 950.0,
                },
                WallFaceBoundary::Dirichlet {
                    temperature_k: 800.0,
                },
            )
        },
        &cfg,
        &cx,
    )
    .expect("high-T Si/Al2O3 transient SDIRK2");
    let tr2 = solve_transient_layered_wall(
        &transient_layers,
        1.0e-4,
        &[800.0; 10],
        0.10,
        10,
        |_t| {
            (
                WallFaceBoundary::Dirichlet {
                    temperature_k: 950.0,
                },
                WallFaceBoundary::Dirichlet {
                    temperature_k: 800.0,
                },
            )
        },
        &cfg,
        &cx,
    )
    .expect("replay transient");
    assert_eq!(tr1.final_temperatures_k, tr2.final_temperatures_k);
    assert!(tr1.cumulative_relative_energy_err < 1.0e-12);
    assert!(tr1.cumulative_stored_change_j > 0.0);

    // 4. Continuous NIST-JANAF Shomate caloric integration (300 K -> 1000 K) on
    // `alumina-alpha-nist-shomate-caloric` + explicit standard-state & phase refusals.
    let cp_key = PropertyKey::new("specific-heat-capacity", SPECIFIC_HEAT_DIMS);
    let n_steps = 140usize;
    let (t0, t1) = (300.0_f64, 1000.0_f64);
    let dt = (t1 - t0) / (n_steps as f64);
    let mut dh_j_kg = 0.0_f64;
    let mut ds_j_kg_k = 0.0_f64;
    let mut prev_t = t0;
    let mut prev_cp = {
        let ans = shomate
            .claims()
            .query_typed(
                &cp_key,
                &alumina_shomate_query(t0, 100_000.0, 0.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .expect("Shomate Cp(300 K)");
        shomate.claims().verify_receipt(&ans.receipt).unwrap();
        ans.evidence.value.value
    };
    assert!((prev_cp - 777.5076).abs() < 0.05);
    for i in 1..=n_steps {
        let cur_t = t0 + (i as f64) * dt;
        let ans = shomate
            .claims()
            .query_typed(
                &cp_key,
                &alumina_shomate_query(cur_t, 100_000.0, 0.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .expect("Shomate Cp(T)");
        let cur_cp = ans.evidence.value.value;
        dh_j_kg += 0.5 * (prev_cp + cur_cp) * (cur_t - prev_t);
        ds_j_kg_k += 0.5 * (prev_cp / prev_t + cur_cp / cur_t) * (cur_t - prev_t);
        prev_t = cur_t;
        prev_cp = cur_cp;
    }
    // NIST-JANAF alpha-Al2O3 H(1000K)-H(300K) ~= 77.96 kJ/mol / 0.1019613 kg/mol ~= 764.6 kJ/kg:
    assert!(
        (dh_j_kg * 1e-3 - 764.6).abs() < 5.0,
        "Shomate Delta H(300->1000 K) out of NIST-JANAF range: {:.2} kJ/kg",
        dh_j_kg * 1e-3
    );
    assert!(ds_j_kg_k > 1_200.0 && ds_j_kg_k < 1_350.0);

    // Refusals on Shomate pack: specimen_qualified=1, off-standard pressure 2 bar, liquidus OOD 2400 K.
    for bad in [
        alumina_shomate_query(500.0, 100_000.0, 1.0),
        alumina_shomate_query(500.0, 200_000.0, 0.0),
        alumina_shomate_query(2400.0, 100_000.0, 0.0),
    ] {
        assert!(
            shomate
                .claims()
                .query_typed(&cp_key, &bad, SelectionPolicy::SingleClaimOnly)
                .is_err()
        );
    }

    println!(
        "a04_thermal_caloric: T_hot={:.1}K Si_keff={:.1} Al2O3_keff={:.1} tr_err={:.2e} Shomate_dH={:.1}kJ/kg dS={:.1}J/kg/K",
        steady1.indoor_surface_temp_k,
        steady1.layers[0].k_effective_w_m_k,
        steady1.layers[1].k_effective_w_m_k,
        tr1.cumulative_relative_energy_err,
        dh_j_kg * 1e-3,
        ds_j_kg_k
    );
    });
}
