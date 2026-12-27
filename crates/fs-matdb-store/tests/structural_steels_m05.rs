//! Full-stack M05 (`frankensim-7sga6.1.5`) E2E verification executed against
//! committed `data/matdb/seed-v1/` structural steel and reinforcing bar decks:
//!   - `steel-a572-grade50-millplate-ssab-reference` (ASTM A572 Gr50 mill-plate spec minima)
//!   - `steel-a572-grade50-rate-murray2020` (Murray 2020 A572 Gr50 dynamic rate cohort)
//!   - `steel-a500-grade-c-hss-sti-2021` (ASTM A500 GrC cold-formed HSS spec minima)
//!   - `rebar-a615-grade60-zhao2016-m1` (Zhao 2016 ASTM A615 Gr60 rebar, Mfr 1, #5/#8/#11)
//!   - `rebar-a615-grade60-zhao2016-m4` (Zhao 2016 ASTM A615 Gr60 rebar, Mfr 4, #5/#8/#11)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> real structural consumers:
//!    - Compact beam/HSS plastic bending moment (`M_p = Z_x * F_y`) comparing A572 spec min,
//!      A500 GrC cold-formed HSS spec min, and Murray 2020 dynamic rate elevation (`0.00002..2 s^-1`)
//!    - ACI 318 Whitney rectangular stress-block reinforced concrete flexural capacity
//!      (`M_n = A_s * f_y * (d - a / 2)`) treating A615 Grade 60 rebar strictly as a discrete
//!      tensile constituent (never homogenized concrete) across M1 vs M4 and US bars #5/#8/#11
//!    - Native `fs_material::plastic::{J2Plasticity, reduction::UniaxialJ2}` cyclic axial
//!      loading -> post-yield hardening -> elastic unloading -> reverse yielding (Bauschinger
//!      effect) with exact First-Law elastic/hardening/dissipation work balance (`advance_with_energy`)
//!    - Strict specification-minimum vs measured-cohort separation, missing elastic/thermal
//!      refusals, non-knot rate/bar-number refusals, and out-of-domain geometry refusals.

#![deny(unsafe_code)]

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
use fs_material::elastic::IsotropicElastic;
use fs_material::fiber::Uniaxial;
use fs_material::graph::LawRegistry;
use fs_material::plastic::J2Plasticity;
use fs_material::plastic::energy::EnergyTolerances;
use fs_material::plastic::reduction::UniaxialJ2;
use fs_qty::{Dims, Pressure, QuantitySpec};

const A572_SSAB: &str = "steel-a572-grade50-millplate-ssab-reference";
const A572_RATE: &str = "steel-a572-grade50-rate-murray2020";
const A500_HSS: &str = "steel-a500-grade-c-hss-sti-2021";
const A615_M1: &str = "rebar-a615-grade60-zhao2016-m1";
const A615_M4: &str = "rebar-a615-grade60-zhao2016-m4";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const RATE_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
const K_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);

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
        "frankensim-m05-structural-steels-{tag}-{}-{stamp_ns}-{seq}",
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

fn build_reopened_m05_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("m05-structural-steels.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [A572_SSAB, A572_RATE, A500_HSS, A615_M1, A615_M4];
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
                    process: "m05-structural-steels".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest M05 bundle");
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

fn query_verified(pack: &NormalizedPack, name: &str, dims: Dims, point: &QueryPoint) -> f64 {
    let key = PropertyKey::new(name, dims);
    let ans = pack
        .claims()
        .query_typed(&key, point, SelectionPolicy::SingleClaimOnly)
        .unwrap_or_else(|e| panic!("query {name} on {} failed: {e}", pack.pack_id()));
    pack.claims()
        .verify_receipt(&ans.receipt)
        .expect("verify receipt");
    ans.evidence.value.value
}

fn a572_ssab_query(thickness_m: f64, width_m: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-specification-minimum", 1.0),
            ("source-mill-plate", 1.0),
            ("source-transverse-tension", 1.0),
            ("source-test-temperature-known", 0.0),
        ],
    )
    .with_quantity("plate-thickness", QuantitySpec::dimensional(LENGTH_DIMS), thickness_m)
    .expect("plate thickness")
    .with_quantity("plate-width", QuantitySpec::dimensional(LENGTH_DIMS), width_m)
    .expect("plate width")
}

fn a572_rate_query(rate_s: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-murray2020-a572-cohort", 1.0),
            ("source-test-temperature-known", 0.0),
            ("source-room-temperature", 1.0),
        ],
    )
    .with_quantity("source-target-strain-rate", QuantitySpec::dimensional(RATE_DIMS), rate_s)
    .expect("target rate")
}

fn a500_hss_query(revision_year: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-specification-minimum", 1.0),
            ("source-a500-grade-c", 1.0),
            ("source-cold-formed-hss", 1.0),
            ("source-astm-revision-year", revision_year),
            ("source-test-temperature-known", 0.0),
        ],
    )
}

fn rebar_query(manufacturer: f64, bar_number: f64) -> QueryPoint {
    dimless(
        QueryPoint::new(),
        &[
            ("source-us-bar-number", bar_number),
            ("source-manufacturer-code", manufacturer),
            ("source-zhao2016-a615-grade60-cohort", 1.0),
            ("source-straight-unbent-bar", 1.0),
            ("source-experimental-strain-aging", 0.0),
            ("source-test-temperature-known", 0.0),
            ("source-test-rate-known", 0.0),
        ],
    )
    .with_quantity("gauge-length", QuantitySpec::dimensional(LENGTH_DIMS), 0.2032)
    .expect("rebar gauge length")
}

/// ACI 318 Whitney rectangular stress-block nominal flexural strength for a singly
/// reinforced concrete beam treating steel rebar strictly as a discrete tensile
/// constituent (never an isotropic homogenized concrete replacement).
/// Returns `(m_n_n_m, tension_force_n, neutral_axis_ratio_c_over_d, equilibrium_err_n)`.
fn whitney_rc_beam_flexural_capacity(
    b_m: f64,
    d_m: f64,
    fc_prime_pa: f64,
    beta_1: f64,
    steel_area_m2: f64,
    fy_pa: f64,
) -> (f64, f64, f64, f64) {
    let t_s = steel_area_m2 * fy_pa;
    let a = t_s / (0.85 * fc_prime_pa * b_m);
    let c_c = 0.85 * fc_prime_pa * a * b_m;
    let c = a / beta_1;
    let m_n = t_s * (d_m - 0.5 * a);
    (m_n, t_s, c / d_m, (c_c - t_s).abs())
}

#[test]
fn m05_store_reopen_a572_a500_a615_discovery_rate_elevation_and_rebar_flexural_capacity() {
    let store = build_reopened_m05_store("discovery-flexure");
    let registry = LawRegistry::new();

    // 1. SQL discover() cleanly distinguishes ASTM A572 Gr50 mill-plate vs A500 GrC HSS
    //    vs Murray measured cohort vs Zhao rebar (zero grade/form conflation!).
    let spec_props = vec![
        PropertyKey::new("tensile-yield-strength-specified-minimum", Pressure::DIMS),
        PropertyKey::new("tensile-strength-specified-minimum", Pressure::DIMS),
    ];
    let disc_a572 = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: spec_props.clone(),
                models: vec![],
                domain: DiscoveryDomain::LocalState(a572_ssab_query(0.0127, 2.0)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover A572 spec min");
    let complete_a572: Vec<&str> = disc_a572
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_a572, vec![A572_SSAB]);

    let disc_a500 = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: spec_props,
                models: vec![],
                domain: DiscoveryDomain::LocalState(a500_hss_query(2021.0)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover A500 HSS spec min");
    let complete_a500: Vec<&str> = disc_a500
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_a500, vec![A500_HSS]);

    let disc_rebar = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("tensile-yield-strength-mean", Pressure::DIMS),
                    PropertyKey::new("tensile-strength-mean", Pressure::DIMS),
                    PropertyKey::new("uniform-elongation-mean", Dims::NONE),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(rebar_query(1.0, 8.0)),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover A615 rebar M1 #8");
    let complete_rebar: Vec<&str> = disc_rebar
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_rebar, vec![A615_M1]);

    // 2. Specified-minimum comparison: A572 Gr50 plate vs A500 GrC cold-formed HSS.
    let p_a572 = load_pack(&store, A572_SSAB);
    let p_a572_rate = load_pack(&store, A572_RATE);
    let p_a500 = load_pack(&store, A500_HSS);
    let p_m1 = load_pack(&store, A615_M1);
    let p_m4 = load_pack(&store, A615_M4);

    let q_a572 = a572_ssab_query(0.0127, 2.0);
    let fy_a572_min = query_verified(&p_a572, "tensile-yield-strength-specified-minimum", Pressure::DIMS, &q_a572);
    let fu_a572_min = query_verified(&p_a572, "tensile-strength-specified-minimum", Pressure::DIMS, &q_a572);
    assert!((fy_a572_min * 1e-6 - 344.737_864_658).abs() < 1e-6);
    assert!((fu_a572_min * 1e-6 - 448.159_224_056).abs() < 1e-6);

    // Gauge-length dependence of specified elongation (2 in = 19% > 8 in = 16%).
    let q_a572_e2 = dimless(q_a572.clone(), &[("source-additional-elongation-adjustments", 0.0)])
        .with_quantity("gauge-length", QuantitySpec::dimensional(LENGTH_DIMS), 0.0508)
        .unwrap();
    let q_a572_e8 = dimless(q_a572, &[("source-additional-elongation-adjustments", 0.0)])
        .with_quantity("gauge-length", QuantitySpec::dimensional(LENGTH_DIMS), 0.2032)
        .unwrap();
    let el_2in = query_verified(&p_a572, "elongation-at-break-specified-minimum", Dims::NONE, &q_a572_e2);
    let el_8in = query_verified(&p_a572, "elongation-at-break-specified-minimum", Dims::NONE, &q_a572_e8);
    assert!((el_2in - 0.19).abs() < 1e-12);
    assert!((el_8in - 0.16).abs() < 1e-12);
    assert!(el_2in > el_8in);

    let q_a500 = a500_hss_query(2021.0);
    let fy_a500_min = query_verified(&p_a500, "tensile-yield-strength-specified-minimum", Pressure::DIMS, &q_a500);
    let fu_a500_min = query_verified(&p_a500, "tensile-strength-specified-minimum", Pressure::DIMS, &q_a500);
    assert!((fy_a500_min - fy_a572_min).abs() < 1e-6, "both Gr50 / GrC share 50 ksi yield min");
    assert!((fu_a500_min * 1e-6 - 427.474_952_176).abs() < 1e-6);
    assert!(fu_a500_min < fu_a572_min, "A500 GrC HSS 62 ksi UTS < A572 Gr50 plate 65 ksi UTS");

    // 3. Murray 2020 A572 Gr50 rate-dependent tension sweep across all 5 discrete knots.
    let rates = [0.00002_f64, 0.002, 0.05, 0.2, 2.0];
    let mut upper_yields = Vec::with_capacity(rates.len());
    let mut ultimates = Vec::with_capacity(rates.len());
    let mut total_coupons = 0.0_f64;
    for &r in &rates {
        let qr = a572_rate_query(r);
        let uy = query_verified(&p_a572_rate, "tensile-upper-yield-strength-mean", Pressure::DIMS, &qr);
        let ut = query_verified(&p_a572_rate, "tensile-strength-mean", Pressure::DIMS, &qr);
        let sd_y = query_verified(
            &p_a572_rate,
            "tensile-upper-yield-strength-reported-standard-deviation",
            Pressure::DIMS,
            &qr,
        );
        let cnt = query_verified(&p_a572_rate, "source-test-count", Dims::NONE, &qr);
        assert!(sd_y > 0.0 && cnt >= 5.0);
        assert!(ut > uy);
        total_coupons += cnt;
        upper_yields.push(uy);
        ultimates.push(ut);
    }
    assert!((total_coupons - 32.0).abs() < 1e-12);
    for w in upper_yields.windows(2) {
        assert!(w[1] > w[0], "upper yield must rise strictly with strain rate: {w:?}");
    }
    for w in ultimates.windows(2) {
        assert!(w[1] > w[0], "UTS must rise strictly with strain rate: {w:?}");
    }
    let q_static = a572_rate_query(0.00002);
    let ly_static = query_verified(&p_a572_rate, "tensile-lower-yield-strength-mean", Pressure::DIMS, &q_static);
    let el_static = query_verified(&p_a572_rate, "elongation-after-fracture-mean", Dims::NONE, &q_static);
    let ra_static = query_verified(&p_a572_rate, "reduction-of-area-mean", Dims::NONE, &q_static);
    assert!(ly_static > fy_a572_min && ly_static < upper_yields[0]);
    assert!((el_static - 0.278).abs() < 1e-12 && (ra_static - 0.651).abs() < 1e-12);

    // Compact beam plastic bending capacity M_p = Z_x * F_y (W12x26 Z_x = 6.096e-4 m^3)
    // vs HSS8x8x3/8 (Z_x = 5.42e-4 m^3): verify dynamic increase factor DIF_y = 1.3577.
    let z_w12 = 6.096e-4;
    let z_hss = 5.42e-4;
    let mp_a572_spec = z_w12 * fy_a572_min;
    let mp_a572_static_ly = z_w12 * ly_static;
    let mp_a572_2s_uy = z_w12 * upper_yields[4];
    let mp_a500_spec = z_hss * fy_a500_min;
    let dif_y = upper_yields[4] / upper_yields[0];
    assert!((dif_y - 1.3577).abs() < 1e-3);
    assert!(mp_a572_static_ly > 1.17 * mp_a572_spec);
    assert!(mp_a572_2s_uy > 1.66 * mp_a572_spec);
    assert!(mp_a500_spec > 180.0e3);

    // 4. ASTM A615 Grade 60 rebar (Zhao 2016 M1 vs M4 across US bar sizes #5, #8, #11):
    //    ACI 318 Whitney rectangular stress-block RC flexural capacity.
    let bars: [(f64, f64); 3] = [(5.0, 1.99e-4), (8.0, 5.09e-4), (11.0, 1.006e-3)];
    let (b_m, d_m, fc_pa, beta1) = (0.30, 0.50, 28.0e6, 0.85);
    let mut mn_m1 = [0.0_f64; 3];
    let mut mn_m4 = [0.0_f64; 3];
    let mut fy_m1_all = [0.0_f64; 3];
    let mut fy_m4_all = [0.0_f64; 3];
    for (idx, &(bar_no, area_one_bar)) in bars.iter().enumerate() {
        for (mfr, pack, mn_slot, fy_slot) in [
            (1.0, &p_m1, &mut mn_m1[idx], &mut fy_m1_all[idx]),
            (4.0, &p_m4, &mut mn_m4[idx], &mut fy_m4_all[idx]),
        ] {
            let qr = rebar_query(mfr, bar_no);
            let fy = query_verified(pack, "tensile-yield-strength-mean", Pressure::DIMS, &qr);
            let fu = query_verified(pack, "tensile-strength-mean", Pressure::DIMS, &qr);
            let eu = query_verified(pack, "uniform-elongation-mean", Dims::NONE, &qr);
            let ef = query_verified(pack, "elongation-at-fracture-mean", Dims::NONE, &qr);
            let rep_ratio = query_verified(pack, "reported-tensile-to-yield-strength-ratio", Dims::NONE, &qr);
            assert!(ef > eu && eu > 0.10);
            assert!(
                ((fu / fy) - rep_ratio).abs() < 0.01,
                "reported T/Y {rep_ratio} must match fu/fy={:.4}",
                fu / fy
            );
            // 3 reinforcing bars in tension zone (discrete reinforcement constituent).
            let (m_n, _t_s, c_over_d, eq_err) =
                whitney_rc_beam_flexural_capacity(b_m, d_m, fc_pa, beta1, 3.0 * area_one_bar, fy);
            assert!(eq_err < 1e-8, "concrete-steel axial equilibrium defect: {eq_err}");
            assert!(c_over_d > 0.05 && c_over_d < 0.45, "c/d={c_over_d:.3}");
            *mn_slot = m_n;
            *fy_slot = fy;
        }
    }
    // M4 exhibits strong bar-size strength reduction (#5: 553 MPa -> #8: 470 MPa -> #11: 439 MPa)
    // whereas M1 is nearly size-invariant (~434-439 MPa).
    assert!(fy_m4_all[0] > 1.25 * fy_m4_all[2], "M4 #5 >> #11 bar-size effect");
    assert!((fy_m1_all[0] - fy_m1_all[2]).abs() / fy_m1_all[0] < 0.015);
    // Despite identical Grade 60 designation, 3x#5 M4 beam delivers > 25% higher M_n than M1!
    let m4_vs_m1_bar5 = mn_m4[0] / mn_m1[0];
    assert!(
        m4_vs_m1_bar5 > 1.25 && m4_vs_m1_bar5 < 1.28,
        "M4/M1 #5 flexural ratio: {m4_vs_m1_bar5:.4}"
    );

    println!(
        "m05_flexure: A572_min={:.1}MPa A500_UTS={:.1}MPa DIF_y(2/s)={dif_y:.4} Mp_spec={:.1}kNm Mp_2s={:.1}kNm RC_Mn(#5 M1/M4)={:.1}/{:.1}kNm ({m4_vs_m1_bar5:.3}x)",
        fy_a572_min * 1e-6,
        fu_a500_min * 1e-6,
        mp_a572_spec * 1e-3,
        mp_a572_2s_uy * 1e-3,
        mn_m1[0] * 1e-3,
        mn_m4[0] * 1e-3
    );
}

#[test]
fn m05_uniaxial_j2_loading_unloading_hardening_work_balance_and_refusals() {
    let store = build_reopened_m05_store("j2-refusals");
    let p_a572 = load_pack(&store, A572_SSAB);
    let p_a572_rate = load_pack(&store, A572_RATE);
    let p_a500 = load_pack(&store, A500_HSS);
    let p_m1 = load_pack(&store, A615_M1);
    let p_m4 = load_pack(&store, A615_M4);

    // 1. Native fs-material UniaxialJ2 elastoplastic loading -> hardening -> elastic unloading
    //    -> reverse yielding & Bauschinger effect on sourced A615 Gr60 M1 #8 and M4 #5 rebar!
    //    NOTE: Zhao 2016 reports yield, UTS and uniform elongation (no E/nu); we declare an
    //    explicit structural-steel elastic backbone (E=200 GPa, nu=0.30) and secant hardening
    //    modulus H = (f_u - f_y) / (eps_u - f_y / E) as explicit model parameters.
    let elastic = IsotropicElastic::new(200.0e9, 0.30, 0.05).expect("steel elastic backbone");
    let q_m1_8 = rebar_query(1.0, 8.0);
    let fy_m1 = query_verified(&p_m1, "tensile-yield-strength-mean", Pressure::DIMS, &q_m1_8);
    let fu_m1 = query_verified(&p_m1, "tensile-strength-mean", Pressure::DIMS, &q_m1_8);
    let eu_m1 = query_verified(&p_m1, "uniform-elongation-mean", Dims::NONE, &q_m1_8);
    let h_m1 = (fu_m1 - fy_m1) / (eu_m1 - fy_m1 / elastic.youngs);

    let iso_law = UniaxialJ2::new(J2Plasticity::new(elastic.clone(), fy_m1, h_m1).unwrap()).unwrap();
    let mixed_law = UniaxialJ2::new(
        J2Plasticity::new_mixed(elastic.clone(), fy_m1, 0.3 * h_m1, 0.7 * h_m1).unwrap(),
    )
    .unwrap();
    let tols = EnergyTolerances {
        energy_j_m3: 1.0e-3,
        yield_pa: 1.0e-3,
    };

    // Run identical cyclic strain protocol twice for bit-identical determinism check:
    // elastic load -> plastic load -> further hardening -> elastic unload -> compression reversal.
    let run_cycle = |law: &UniaxialJ2| {
        let eps_y = fy_m1 / elastic.youngs;
        let path = [
            0.5 * eps_y, // elastic
            2.5 * eps_y, // plastic yield + hardening
            5.0 * eps_y, // deeper hardening
            3.5 * eps_y, // elastic unloading (stress stays positive or near zero)
            1.5 * eps_y, // further elastic unloading into compression
            -4.0 * eps_y, // reverse plastic yielding in compression
        ];
        let mut st = law.initial_state();
        let mut eps_prev = 0.0_f64;
        let mut total_work = 0.0_f64;
        let mut total_phys_diss = 0.0_f64;
        let mut total_num_diss = 0.0_f64;
        let mut last_stored = 0.0_f64;
        let mut stresses = Vec::with_capacity(path.len());
        let mut tangents = Vec::with_capacity(path.len());
        let mut step_phys = Vec::with_capacity(path.len());
        for &eps in &path {
            let inc = law
                .advance_with_energy(eps_prev, &st, eps, tols)
                .expect("J2 advance_with_energy");
            let resp = law.response(eps, &st);
            assert!(
                inc.energy.residual_j_m3.abs() < 1.0e-6,
                "First-Law energy balance residual too large: {}",
                inc.energy.residual_j_m3
            );
            assert!(inc.energy.physical_dissipation_j_m3 >= -1e-12);
            assert!(inc.energy.numerical_dissipation_j_m3 >= -1e-12);
            assert!((inc.stress_pa[0] - resp.stress_pa).abs() < 1e-4);
            total_work += inc.energy.mechanical_work_j_m3;
            total_phys_diss += inc.energy.physical_dissipation_j_m3;
            total_num_diss += inc.energy.numerical_dissipation_j_m3;
            last_stored = inc.energy.final_state.total_j_m3();
            stresses.push(resp.stress_pa);
            tangents.push(resp.tangent_pa);
            step_phys.push(inc.energy.physical_dissipation_j_m3);
            st = resp.state;
            eps_prev = eps;
        }
        let global_balance = (total_work - last_stored - total_phys_diss - total_num_diss).abs();
        assert!(global_balance < 1.0e-5, "global work balance error: {global_balance}");
        (stresses, tangents, step_phys, st, total_work, total_phys_diss, last_stored)
    };

    let iso_a = run_cycle(&iso_law);
    let iso_b = run_cycle(&iso_law);
    assert_eq!(iso_a.0, iso_b.0, "J2 stresses must replay bit-identically");
    assert_eq!(iso_a.1, iso_b.1, "J2 tangents must replay bit-identically");

    let expected_ep_tangent = elastic.youngs * h_m1 / (elastic.youngs + h_m1);
    // Step 0: purely elastic -> tangent == E, zero dissipation.
    assert!((iso_a.1[0] - elastic.youngs).abs() / elastic.youngs < 1e-12);
    assert_eq!(iso_a.2[0], 0.0);
    // Steps 1 & 2: monotonic plastic hardening -> tangent == E*H/(E+H), stress rises above f_y.
    assert!((iso_a.1[1] - expected_ep_tangent).abs() / expected_ep_tangent < 1e-12);
    assert!((iso_a.1[2] - expected_ep_tangent).abs() / expected_ep_tangent < 1e-12);
    assert!(iso_a.0[2] > iso_a.0[1] && iso_a.0[1] > fy_m1);
    assert!(iso_a.2[1] > 0.0 && iso_a.2[2] > 0.0);
    // Step 3: elastic unloading -> tangent returns to E, zero plastic dissipation!
    assert!((iso_a.1[3] - elastic.youngs).abs() / elastic.youngs < 1e-12);
    assert_eq!(iso_a.2[3], 0.0);
    // Step 5: reverse plastic yielding in compression!
    assert!((iso_a.1[5] - expected_ep_tangent).abs() / expected_ep_tangent < 1e-12);
    assert!(iso_a.0[5] < -fy_m1 && iso_a.2[5] > 0.0);

    // Bauschinger check: mixed isotropic/Prager matches isotropic monotonically (steps 0..2),
    // yet yields EARLIER (smaller |sigma|) upon compression reversal (step 5)!
    let mix = run_cycle(&mixed_law);
    for k in 0..=2 {
        assert!((mix.0[k] - iso_a.0[k]).abs() < 1e-4, "monotonic equivalence failed at {k}");
    }
    assert!(
        mix.0[5].abs() < iso_a.0[5].abs(),
        "Bauschinger effect: mixed kinematic hardening must yield at lower |sigma| on reversal ({:.1} vs {:.1} MPa)",
        mix.0[5] * 1e-6,
        iso_a.0[5] * 1e-6
    );

    // Also verify M4 #5 yields at much higher peak stress than M1 #8 at the same strain.
    let q_m4_5 = rebar_query(4.0, 5.0);
    let fy_m4 = query_verified(&p_m4, "tensile-yield-strength-mean", Pressure::DIMS, &q_m4_5);
    let fu_m4 = query_verified(&p_m4, "tensile-strength-mean", Pressure::DIMS, &q_m4_5);
    let eu_m4 = query_verified(&p_m4, "uniform-elongation-mean", Dims::NONE, &q_m4_5);
    let h_m4 = (fu_m4 - fy_m4) / (eu_m4 - fy_m4 / elastic.youngs);
    let m4_law = UniaxialJ2::new(J2Plasticity::new(elastic, fy_m4, h_m4).unwrap()).unwrap();
    let s_m4_peak = m4_law.response(0.01, &m4_law.initial_state()).stress_pa;
    let s_m1_peak = iso_law.response(0.01, &iso_law.initial_state()).stress_pa;
    assert!(s_m4_peak > 1.22 * s_m1_peak);

    // 2. Comprehensive domain, semantics, and missing-authority refusals:
    // (a) Measured-mean vs specified-minimum separation:
    assert!(
        p_a572
            .claims()
            .query_typed(
                &PropertyKey::new("tensile-yield-strength-mean", Pressure::DIMS),
                &a572_ssab_query(0.0127, 2.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "SSAB spec-min pack must refuse measured-mean yield query"
    );
    assert!(
        p_a572_rate
            .claims()
            .query_typed(
                &PropertyKey::new("tensile-yield-strength-specified-minimum", Pressure::DIMS),
                &a572_rate_query(0.00002),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "Murray cohort pack must refuse specified-minimum query"
    );
    assert!(
        p_m1.claims()
            .query_typed(
                &PropertyKey::new("tensile-yield-strength-specified-minimum", Pressure::DIMS),
                &rebar_query(1.0, 8.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "Zhao rebar cohort pack must refuse specified-minimum query"
    );

    // (b) Missing elastic/thermal authority (no hidden universal steel defaults):
    for (pack, q) in [
        (&p_a572, a572_ssab_query(0.0127, 2.0)),
        (&p_a500, a500_hss_query(2021.0)),
        (&p_m1, rebar_query(1.0, 8.0)),
    ] {
        assert!(
            pack.claims()
                .query_typed(
                    &PropertyKey::new("young-modulus", Pressure::DIMS),
                    &q,
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err(),
            "{} must refuse unmodeled young-modulus",
            pack.pack_id()
        );
        assert!(
            pack.claims()
                .query_typed(
                    &PropertyKey::new("thermal-conductivity", K_DIMS),
                    &q,
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err(),
            "{} must refuse unmodeled thermal-conductivity",
            pack.pack_id()
        );
    }

    // (c) Tabulated non-knot strain rate (0.01 s^-1) and non-knot rebar size (#7):
    assert!(
        p_a572_rate
            .claims()
            .query_typed(
                &PropertyKey::new("tensile-upper-yield-strength-mean", Pressure::DIMS),
                &a572_rate_query(0.01),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "Murray tabulated rate groups must refuse interpolated 0.01 s^-1"
    );
    assert!(
        p_m1.claims()
            .query_typed(
                &PropertyKey::new("tensile-yield-strength-mean", Pressure::DIMS),
                &rebar_query(1.0, 7.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "Zhao tabulated bar numbers must refuse #7 between #5 and #8"
    );

    // (d) Wrong manufacturer code, wrong ASTM revision year, out-of-domain plate thickness/width:
    assert!(
        p_m1.claims()
            .query_typed(
                &PropertyKey::new("tensile-yield-strength-mean", Pressure::DIMS),
                &rebar_query(4.0, 8.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    assert!(
        p_a500
            .claims()
            .query_typed(
                &PropertyKey::new("tensile-yield-strength-specified-minimum", Pressure::DIMS),
                &a500_hss_query(2018.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err()
    );
    assert!(
        p_a572
            .claims()
            .query_typed(
                &PropertyKey::new("tensile-yield-strength-specified-minimum", Pressure::DIMS),
                &a572_ssab_query(0.15, 2.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "plate thickness 150 mm > 101.6 mm max must refuse"
    );
    assert!(
        p_a572
            .claims()
            .query_typed(
                &PropertyKey::new("tensile-yield-strength-specified-minimum", Pressure::DIMS),
                &a572_ssab_query(0.0127, 1.0),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_err(),
        "plate width 1.0 m < 1.524 m min must refuse"
    );

    println!(
        "m05_j2: M1#8_H={:.2}GPa peak_iso={:.1}MPa rev_iso={:.1}MPa rev_mix={:.1}MPa work={:.1}kJ/m3 diss={:.1}kJ/m3 M4#5_peak={:.1}MPa",
        h_m1 * 1e-9,
        iso_a.0[2] * 1e-6,
        iso_a.0[5] * 1e-6,
        mix.0[5] * 1e-6,
        iso_a.4 * 1e-3,
        iso_a.5 * 1e-3,
        s_m4_peak * 1e-6
    );
}
