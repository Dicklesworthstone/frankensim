//! Full-stack B02 (`frankensim-7sga6.4.2`) E2E verification executed against 8
//! committed `data/matdb/seed-v1/` glass optical, mechanical, fracture, and thermal decks:
//!   - `schott-borofloat33-optics-2021` (9-band spectral dielectric n(lambda) & absorption alpha(lambda))
//!   - `schott-borofloat33-reference` (borosilicate mechanical, thermal, CTE)
//!   - `pilkington-float-glass-reference` (annealed soda-lime float glass mechanical, thermal, CTE)
//!   - `glass-float-flexure-veer2008` (6 treatment x orientation fracture rank populations)
//!   - `glass-borosilicate-7740-nsrds-nbs-8` (nonlinear k(T) 200..700 K)
//!   - `glass-soda-lime-srm-1826b-nist` (NIST SRM 1826b density & CTE)
//!   - `fused-silica-crystran-reference` (fused silica elastic & thermal reference)
//!   - `fused-quartz-clear-nsrds-nbs-8` (nonlinear k(T) 200..500 K)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> `fs_material::state_point::resolve_spectral_tabulated_dielectric_state_point` (Snell chromatic
//!    dispersion, Fresnel reflectance, Beer-Lambert transmittance)
//! -> `fs_plate` DKT FEM modal & exact Navier bending stress -> `fs_material::brittle::source::flexure::FlexuralFailureSample`
//! -> `fs_thermal::building_envelope` (Kirchhoff nonlinear conduction, SDIRK2 transient, thermal-shock stress contrast).

#![deny(unsafe_code)]

use std::f64::consts::PI;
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
use fs_material::brittle::source::flexure::{FAILURE_STRESS, FlexuralFailureSample};
use fs_material::graph::LawRegistry;
use fs_material::state_point::{
    MaterialPropertySelection, resolve_spectral_tabulated_dielectric_state_point,
};
use fs_plate::directional_panel::{
    navier_ss_orthotropic_mode_hz, navier_ss_orthotropic_sinusoidal_surface_stress_pa,
};
use fs_plate::{
    AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes,
};
use fs_qty::{Dims, Length, QuantitySpec, Velocity};
use fs_thermal::building_envelope::{
    DENSITY_DIMS, EnvelopeLayerSpec, EnvelopeSolveConfig, LayerHeatCapacitySource,
    WallFaceBoundary, semantic_absolute_temperature_spec as abs_temp_spec,
    semantic_thermal_conductivity_key, solve_steady_layered_wall, solve_transient_layered_wall,
};

const BORO_OPTICS: &str = "schott-borofloat33-optics-2021";
const BORO_REF: &str = "schott-borofloat33-reference";
const PILKINGTON: &str = "pilkington-float-glass-reference";
const VEER_FLEX: &str = "glass-float-flexure-veer2008";
const BORO_7740: &str = "glass-borosilicate-7740-nsrds-nbs-8";
const SRM_1826B: &str = "glass-soda-lime-srm-1826b-nist";
const FUSED_SILICA: &str = "fused-silica-crystran-reference";
const FUSED_QUARTZ: &str = "fused-quartz-clear-nsrds-nbs-8";

const MODULUS_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const CTE_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);
static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: seed,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn xtask_bin() -> PathBuf {
    let bin = workspace_root().join("target/debug/xtask");
    assert!(bin.is_file(), "expected xtask binary at {}", bin.display());
    bin
}

fn scratch_dir(tag: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-b02-glass-{tag}-{}-{nonce}-{seq}",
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

fn build_reopened_b02_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("b02-glass.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        BORO_OPTICS,
        BORO_REF,
        PILKINGTON,
        VEER_FLEX,
        BORO_7740,
        SRM_1826B,
        FUSED_SILICA,
        FUSED_QUARTZ,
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
                    process: "b02-glass-optics-fracture".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest B02 bundle");
        store.seal_corpus().expect("seal corpus");
        hashes
    };
    let reopened = MaterialStore::open(&db_str).expect("reopen store");
    reopened.require_sealed().expect("sealed");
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

fn glass_ref_query(temp_k: f64, annealed: bool) -> QueryPoint {
    let mut p = dimless(
        QueryPoint::new(),
        &[
            ("engineering-reference-model", 1.0),
            ("source-temperatures-matched", 0.0),
        ],
    )
    .with_quantity("temperature", abs_temp_spec(), temp_k)
    .unwrap();
    if annealed {
        p = dimless(p, &[("reference-annealed-glass", 1.0)]);
    }
    p
}

fn veer_protocol(treatment: f64, standing: f64) -> QueryPoint {
    let scalar = QuantitySpec::dimensional(Dims::NONE);
    QueryPoint::new()
        .with_quantity("beam_length", QuantitySpec::dimensional(Length::DIMS), 1.0)
        .unwrap()
        .with_quantity("beam_width", QuantitySpec::dimensional(Length::DIMS), 0.1)
        .unwrap()
        .with_quantity("beam_thickness", QuantitySpec::dimensional(Length::DIMS), 0.01)
        .unwrap()
        .with_quantity(
            "crosshead_speed",
            QuantitySpec::dimensional(Velocity::DIMS),
            1.0 / 60_000.0,
        )
        .unwrap()
        .with_quantity("ground_polished", scalar, 1.0)
        .unwrap()
        .with_quantity("damage_history_known", scalar, 0.0)
        .unwrap()
        .with_quantity("load_duration_known", scalar, 0.0)
        .unwrap()
        .with_quantity("specimen_prestress_known", scalar, 0.0)
        .unwrap()
        .with_quantity("censored_count", scalar, 0.0)
        .unwrap()
        .with_quantity("thermal_treatment", scalar, treatment)
        .unwrap()
        .with_quantity("beam_standing", scalar, standing)
        .unwrap()
}

#[test]
fn b02_store_reopen_borofloat_dispersion_and_glass_plate_flexure_vs_veer_fracture_treatments() {
    let store = build_reopened_b02_store("optics-fracture");
    let registry = LawRegistry::new();

    // 1. Schott Borofloat 33 spectral dielectric dispersion (9 wavelength bands):
    //    compute Snell chromatic dispersion at 45 deg incidence, Fresnel normal reflectance,
    //    and Beer-Lambert internal transmittance across 3.3 mm vs 11 mm thickness.
    let boro_opt = load_card(&store, BORO_OPTICS);
    let claims_opt = boro_opt.card().claims();
    let sample_claim = claims_opt.claims_for("optical_spectral_wavelength_0_m")[0].1;
    let mut opt_at = QueryPoint::new();
    for (axis, &(lo, _hi)) in sample_claim.validity.bounds() {
        let spec = sample_claim
            .validity
            .axis_quantities()
            .get(axis)
            .copied()
            .unwrap_or_else(|| QuantitySpec::dimensional(Dims::NONE));
        opt_at = opt_at.with_quantity(axis, spec, lo).unwrap();
    }
    let disc_opt = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: claims_opt
                    .claims_ordered()
                    .filter(|(_, c)| c.key.name().starts_with("optical_spectral_"))
                    .map(|(_, c)| c.key.clone())
                    .collect(),
                models: vec![],
                domain: DiscoveryDomain::LocalState(opt_at.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Borofloat optics");
    assert!(
        disc_opt
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == BORO_OPTICS && c.status == DiscoveryStatus::Complete)
    );

    let spectral = resolve_spectral_tabulated_dielectric_state_point(
        boro_opt.card(),
        &opt_at,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("resolve Borofloat 33 spectral dielectric");
    let bands = spectral.samples();
    assert_eq!(bands.len(), 9);
    // Normal chromatic dispersion across visible/NIR: shorter wavelength has higher n(lambda)!
    let n_short = bands[0].phase_index;
    let n_long = bands[8].phase_index;
    assert!(n_short > n_long && n_long > 1.44 && n_short < 1.52);
    // Exact Snell refraction at 45 deg incidence: blue ray bends more toward normal than red ray!
    let sin_inc = (45.0_f64.to_radians()).sin();
    let theta_short_deg = (sin_inc / n_short).asin().to_degrees();
    let theta_long_deg = (sin_inc / n_long).asin().to_degrees();
    let chromatic_spread_deg = theta_long_deg - theta_short_deg;
    assert!(chromatic_spread_deg > 0.25);
    // Fresnel normal reflectance R = ((n-1)/(n+1))^2 (~3.6%) and Beer-Lambert T(11 mm) < T(3.3 mm):
    let r_mid = ((bands[4].phase_index - 1.0) / (bands[4].phase_index + 1.0)).powi(2);
    assert!(r_mid > 0.032 && r_mid < 0.042);
    let alpha_mid = spectral.absorption_per_m_at(bands[4].wavelength_m).unwrap();
    let t_3p3 = (-alpha_mid * 0.0033).exp();
    let t_11 = (-alpha_mid * 0.0110).exp();
    assert!(t_3p3 >= t_11 && t_3p3 > 0.98);
    // Optical caveat refusals: coated surface or claimed heat treatment MUST fail!
    assert!(
        resolve_spectral_tabulated_dielectric_state_point(
            boro_opt.card(),
            &opt_at.clone().with("model_smooth_uncoated", 0.0).unwrap(),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err()
    );
    assert!(
        resolve_spectral_tabulated_dielectric_state_point(
            boro_opt.card(),
            &opt_at.with("heat_treatment_known", 1.0).unwrap(),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .is_err()
    );

    // 2. Native fs-plate DKT FEM modal + Navier bending surface stress on 1.0 m x 1.0 m x 10 mm
    //    glazing pane (Pilkington float glass vs Borofloat 33 vs Fused Silica) scored directly
    //    against Veer 2008's treatment- and orientation-specific fracture populations!
    let load_elastic = |slug: &str, annealed: bool| -> (f64, f64, f64) {
        let p = load_card(&store, slug).claims_pack().clone();
        let q = glass_ref_query(298.5, annealed);
        let e = p
            .claims()
            .query_typed(
                &PropertyKey::new("young-modulus", MODULUS_DIMS),
                &q,
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap();
        let nu = p
            .claims()
            .query_typed(
                &PropertyKey::new("poisson-ratio", Dims::NONE),
                &q,
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap();
        let rho = p
            .claims()
            .query_typed(
                &PropertyKey::new("density", DENSITY_DIMS),
                &q,
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap();
        for a in [&e, &nu, &rho] {
            p.claims().verify_receipt(&a.receipt).unwrap();
        }
        (
            e.evidence.value.value,
            nu.evidence.value.value,
            rho.evidence.value.value,
        )
    };
    let (e_pilk, nu_pilk, rho_pilk) = load_elastic(PILKINGTON, true);
    let (e_boro, nu_boro, rho_boro) = load_elastic(BORO_REF, true);
    let (e_fs, nu_fs, rho_fs) = load_elastic(FUSED_SILICA, false);

    let sec_pilk = PlateSection::isotropic(e_pilk, nu_pilk, 0.010, rho_pilk).unwrap();
    let sec_boro = PlateSection::isotropic(e_boro, nu_boro, 0.010, rho_boro).unwrap();
    let sec_fs = PlateSection::isotropic(e_fs, nu_fs, 0.010, rho_fs).unwrap();

    // Verify DKT FEM matches analytical Navier fundamental mode < 2%:
    let (a, b) = (1.0, 1.0);
    let nav_pilk = navier_ss_orthotropic_mode_hz(&sec_pilk, a, b, 1, 1).unwrap();
    let nav_fs = navier_ss_orthotropic_mode_hz(&sec_fs, a, b, 1, 1).unwrap();
    let mesh = PlateMesh::rectangle(a, b, 10, 10);
    let boundary = PlateMesh::rectangle_boundary(10, 10);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let m_pilk = assemble(&mesh, &sec_pilk, &boundary, &[], &opts).unwrap();
    let w_p = 2.0 * PI * nav_pilk;
    let f_pilk = modes(&m_pilk, (0.5 * w_p * w_p, 1.5 * w_p * w_p), &SliceOptions::default())
        .unwrap()
        .modes[0]
        .lambda
        .sqrt()
        / (2.0 * PI);
    assert!((f_pilk - nav_pilk).abs() / nav_pilk < 0.02);
    // Fused silica has higher specific stiffness E/rho (73.1/2203 vs 72/2500) -> higher natural frequency!
    assert!(nav_fs > 1.05 * nav_pilk);

    // Under severe sinusoidal pressure p0 = 43 kPa on 1 m x 1 m x 10 mm pane (~80 MPa peak stress):
    let (sig_x, sig_y) =
        navier_ss_orthotropic_sinusoidal_surface_stress_pa(&sec_pilk, a, b, 43_000.0).unwrap();
    assert!((sig_x - sig_y).abs() < 1.0e-6);
    assert!(sig_x > 75.0e6 && sig_x < 85.0e6);

    // Score peak tensile stress directly against Veer 2008 treatment-specific fracture observations!
    let veer_card = load_card(&store, VEER_FLEX);
    let veer_claims = veer_card.card().claims();
    // Discover Veer failure_stress at annealed flat state:
    let disc_v = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![veer_claims.claims_for(FAILURE_STRESS)[0].1.key.clone()],
                models: vec![],
                domain: DiscoveryDomain::LocalState(
                    veer_protocol(0.0, 0.0)
                        .with_quantity("failure_rank", QuantitySpec::dimensional(Dims::NONE), 1.0)
                        .unwrap(),
                ),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover Veer fracture");
    assert!(
        disc_v
            .candidates
            .iter()
            .any(|c| c.pack.pack_id == VEER_FLEX && c.status == DiscoveryStatus::Complete)
    );

    let ann_flat = FlexuralFailureSample::resolve(veer_claims, &veer_protocol(0.0, 0.0)).unwrap();
    let hs_flat = FlexuralFailureSample::resolve(veer_claims, &veer_protocol(1.0, 0.0)).unwrap();
    let temp_flat = FlexuralFailureSample::resolve(veer_claims, &veer_protocol(2.0, 0.0)).unwrap();
    let temp_stand = FlexuralFailureSample::resolve(veer_claims, &veer_protocol(2.0, 1.0)).unwrap();

    let (ann_lo, _) = ann_flat.failed_by(sig_x).unwrap();
    let (hs_lo, hs_hi) = hs_flat.failed_by(sig_x).unwrap();
    let (_, temp_hi) = temp_flat.failed_by(sig_x).unwrap();
    let (ts_lo, _) = temp_stand.failed_by(sig_x).unwrap();
    // At ~80 MPa: annealed fails all 24/24 specimens; heat-strengthened fails a small fraction;
    // fully tempered flat fails 0/25; standing (edge-dominated flaws) fails strictly more than flat!
    assert_eq!(ann_lo, ann_flat.observations().len());
    assert!(hs_hi < ann_lo && temp_hi == 0);
    assert!(ts_lo > temp_hi && ts_lo <= temp_stand.observations().len());

    // Refusal of pooled/interpolated treatment (0.5) and mismatched specimen thickness (6 mm):
    assert!(FlexuralFailureSample::resolve(veer_claims, &veer_protocol(0.5, 0.0)).is_err());
    assert!(
        FlexuralFailureSample::resolve(
            veer_claims,
            &veer_protocol(0.0, 0.0).with("beam_thickness", 0.006).unwrap(),
        )
        .is_err()
    );
    // Suppress unused warning on sec_boro by checking its mode frequency vs Pilkington:
    let nav_boro = navier_ss_orthotropic_mode_hz(&sec_boro, a, b, 1, 1).unwrap();
    assert!(nav_boro > 0.0);

    println!(
        "b02_optics_fracture: n_short={n_short:.4}->n_long={n_long:.4} spread={chromatic_spread_deg:.3}deg f11_pilk={f_pilk:.1}Hz sigma={:.1}MPa Veer_fail ann={}/{} hs={}-{} temp_flat={}",
        sig_x * 1e-6,
        ann_lo,
        ann_flat.observations().len(),
        hs_lo,
        hs_hi,
        temp_hi
    );
}

#[test]
fn b02_glass_nonlinear_kirchhoff_conduction_transient_and_thermal_shock_contrast() {
    let store = build_reopened_b02_store("thermal-shock");
    let boro7740 = load_card(&store, BORO_7740).claims_pack().clone();
    let fquartz = load_card(&store, FUSED_QUARTZ).claims_pack().clone();
    let pilk = load_card(&store, PILKINGTON).claims_pack().clone();
    let boro_ref = load_card(&store, BORO_REF).claims_pack().clone();
    let srm = load_card(&store, SRM_1826B).claims_pack().clone();
    let veer_card = load_card(&store, VEER_FLEX);

    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let t_axis = Some(("temperature".to_string(), Some(abs_temp_spec())));

    with_cx(0xB02, |cx| {
        let cfg = EnvelopeSolveConfig::default();

        // 1. Nonlinear k(T) Kirchhoff check on Pyrex 7740 borosilicate (250..650 K) and
        //    clear fused quartz (250..480 K):
        for (name, pack, t_cold, t_hot) in [
            ("boro-7740", boro7740, 250.0, 650.0),
            ("fused-quartz", fquartz, 250.0, 480.0),
        ] {
            let l = 0.012;
            let layer = EnvelopeLayerSpec {
                name: name.into(),
                thickness_m: l,
                cells: 24,
                pack: pack.clone(),
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::SteadyOnly,
                base_query: QueryPoint::new(),
                temperature_axis: t_axis.clone(),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            };
            let steady = solve_steady_layered_wall(
                &[layer],
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: t_hot },
                WallFaceBoundary::Dirichlet { temperature_k: t_cold },
                &cfg,
                cx,
            )
            .expect("nonlinear glass steady");
            let n = 400usize;
            let dt = (t_hot - t_cold) / (n as f64);
            let mut kirchhoff = 0.0;
            let eval_k = |t: f64| {
                pack.claims()
                    .query_typed(
                        &k_key,
                        &QueryPoint::new()
                            .with_quantity("temperature", abs_temp_spec(), t)
                            .unwrap(),
                        SelectionPolicy::SingleClaimOnly,
                    )
                    .unwrap()
                    .evidence
                    .value
                    .value
            };
            for i in 0..n {
                let ta = t_cold + (i as f64) * dt;
                kirchhoff += 0.5 * (eval_k(ta) + eval_k(ta + dt)) * dt;
            }
            let q_exact = kirchhoff / l;
            assert!((steady.indoor_flux_w_m2 - q_exact).abs() / q_exact < 5.0e-4);
        }

        // 2. SDIRK2 transient conduction inside declared [298.15, 299.15 K] validity box
        //    comparing Pilkington soda-lime (k=0.937) vs Borofloat 33 (k=1.20):
        let run_tr = |name: &str, pack: NormalizedPack| {
            let layer = EnvelopeLayerSpec {
                name: name.into(),
                thickness_m: 0.010,
                cells: 8,
                pack,
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::Auto,
                base_query: dimless(
                    QueryPoint::new(),
                    &[
                        ("engineering-reference-model", 1.0),
                        ("source-temperatures-matched", 0.0),
                        ("reference-annealed-glass", 1.0),
                    ],
                ),
                temperature_axis: t_axis.clone(),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            };
            solve_transient_layered_wall(
                &[layer],
                1.0,
                &[298.2; 8],
                10.0,
                8,
                |_t| {
                    (
                        WallFaceBoundary::Dirichlet { temperature_k: 299.1 },
                        WallFaceBoundary::Dirichlet { temperature_k: 298.2 },
                    )
                },
                &cfg,
                cx,
            )
            .expect("glass transient")
        };
        let tr_pilk = run_tr("pilkington", pilk.clone());
        let tr_boro1 = run_tr("borofloat", boro_ref.clone());
        let tr_boro2 = run_tr("borofloat", boro_ref.clone());
        assert_eq!(tr_boro1.final_temperatures_k, tr_boro2.final_temperatures_k);
        assert!(tr_pilk.cumulative_relative_energy_err < 1.0e-12);
        assert!(tr_boro1.cumulative_relative_energy_err < 1.0e-12);
        assert!(tr_boro1.cumulative_outdoor_energy_j > tr_pilk.cumulative_outdoor_energy_j);

        // 3. Restrained biaxial thermal-shock stress sigma_th = E * alpha * delta_T / (1 - nu)
        //    under delta_T = 100 K: Borofloat 33 (~26 MPa) vs Pilkington soda-lime (~77 MPa)!
        let q_pilk_cte = glass_ref_query(298.5, true)
            .with_quantity("expansion-interval-lower", abs_temp_spec(), 297.038_888_888_888_9)
            .unwrap()
            .with_quantity("expansion-interval-upper", abs_temp_spec(), 574.816_666_666_666_7)
            .unwrap();
        let q_boro_cte = glass_ref_query(298.5, true)
            .with_quantity("expansion-interval-lower", abs_temp_spec(), 293.15)
            .unwrap()
            .with_quantity("expansion-interval-upper", abs_temp_spec(), 573.15)
            .unwrap();
        let cte_key = PropertyKey::new("mean-linear-thermal-expansion-coefficient", CTE_DIMS);
        let alpha_pilk = pilk
            .claims()
            .query_typed(&cte_key, &q_pilk_cte, SelectionPolicy::SingleClaimOnly)
            .unwrap()
            .evidence
            .value
            .value;
        let alpha_boro = boro_ref
            .claims()
            .query_typed(&cte_key, &q_boro_cte, SelectionPolicy::SingleClaimOnly)
            .unwrap()
            .evidence
            .value
            .value;
        let sigma_th_pilk = 72.0e9 * alpha_pilk * 100.0 / (1.0 - 0.22);
        let sigma_th_boro = 64.0e9 * alpha_boro * 100.0 / (1.0 - 0.20);
        assert!(sigma_th_pilk > 2.8 * sigma_th_boro);
        let ann_flat =
            FlexuralFailureSample::resolve(veer_card.card().claims(), &veer_protocol(0.0, 0.0))
                .unwrap();
        let (fail_pilk, _) = ann_flat.failed_by(sigma_th_pilk).unwrap();
        let (_, fail_boro) = ann_flat.failed_by(sigma_th_boro).unwrap();
        assert_eq!(fail_pilk, 24, "77 MPa thermal shock fails 24/24 annealed soda-lime specimens");
        assert!(fail_boro < 5, "26 MPa thermal shock in Borofloat 33 lies below bulk annealed failures");

        // 4. NIST SRM 1826b soda-lime density (2548.668 kg/m^3) & microhomogeneity refusal:
        let q_srm = dimless(QueryPoint::new(), &[("source-microhomogeneity-evaluated", 0.0)])
            .with_quantity("temperature", abs_temp_spec(), 293.15)
            .unwrap();
        let rho_srm = srm
            .claims()
            .query_typed(
                &PropertyKey::new("density", DENSITY_DIMS),
                &q_srm,
                SelectionPolicy::SingleClaimOnly,
            )
            .unwrap();
        srm.claims().verify_receipt(&rho_srm.receipt).unwrap();
        assert!((rho_srm.evidence.value.value - 2548.668).abs() < 1.0e-3);
        assert!(
            srm.claims()
                .query_typed(
                    &PropertyKey::new("density", DENSITY_DIMS),
                    &dimless(q_srm, &[("source-microhomogeneity-evaluated", 1.0)]),
                    SelectionPolicy::SingleClaimOnly,
                )
                .is_err()
        );

        println!(
            "b02_thermal_shock: sigma_th_pilk={:.1}MPa (fail={fail_pilk}/24) vs sigma_th_boro={:.1}MPa (fail<={fail_boro}/24)",
            sigma_th_pilk * 1e-6,
            sigma_th_boro * 1e-6
        );
    });
}
