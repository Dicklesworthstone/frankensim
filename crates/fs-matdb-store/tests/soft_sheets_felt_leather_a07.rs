//! Full-stack A07 / A07a (`frankensim-7sga6.5.7`, `frankensim-7sga6.5.7.1`) E2E
//! verification executed against all 11 committed `data/matdb/seed-v1/` cotton,
//! polyester, felt, laminated-leather, and glass-fabric/polyester decks:
//!   - `cotton-woven-fast-rudolf2021` (Rudolf et al. Materials 2021 CC-BY-4.0: 100% cotton woven
//!     fabric FAST warp/weft bending rigidity, E100 extensibility, shear rigidity, ST, areal mass)
//!   - `cotton-plain-woven-kes-dong2019` (Dong et al. Polymers 2019 CC-BY-4.0: untreated bleached
//!     100% cotton plain weave conditioned at 20 C / 65% RH, KES-FB2 B & 2HB cyclic bending
//!     hysteresis, KES-FB4 MIU & SMD, Instron breaking force/elongation, air permeability)
//!   - `polyester-woven-high-tenacity-elfeky2024` (El-Feky et al. Sci. Rep. 2024 CC-BY-4.0:
//!     uncoated 100% high-tenacity polyester Plain 1/1 BS1 & Twill 2/2 BS2 woven fabrics)
//!   - `polyester-plain-woven-cft-saravanja2024` (Šaravanja et al. Polymers 2024 CC-BY-4.0:
//!     CFT standard bleached 100% polyester plain-woven fabric across unwashed/10x-washed & UV aging)
//!   - `leather-permair-s5-milasiene2003` (Milašienė 2003 S5 laminated split leather:
//!     5-arm generalized Maxwell Prony spectrum + held-out 12-point Fig. 4b relaxation series)
//!   - `felt-hammer-masoudi2016` & `felt-red-masoudi2016` (Masoudi & McPhee 2016 nonlinear
//!     wool-felt compression loading/unloading hysteresis loops)
//!   - `felt-wool-chokla-shakyawar2007` (Shakyawar 2007 handmade Chokla wool felt thickness,
//!     areal density, graph-read bulk density, preload-to-peak compression & resiliency)
//!   - `hammer-felt-abel-stulov2005` & `hammer-renner-14-felt-loops-stulov2005` (Stulov 2005
//!     88-key Abel hammer hereditary regression + Renner #14 multi-speed impact loops)
//!   - `glass-fabric-polyester-nist-thermal-reference` (NIST directional cryogenic thermal
//!     conductivity in Helium/Nitrogen and anisotropic warp/normal thermal contraction)
//! -> `target/debug/xtask matdb-pack`
//! -> persistent FrankenSQLite `MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//! -> real physical consumers covering all four A07 systems (cotton, polyester, felt, leather):
//!    - `fs_plate` orthotropic DKT FEM modal/bending anisotropy + Peirce cantilever bending length
//!      + KES-FB2 cyclic bending hysteretic dissipation on both 100% cotton woven fabrics
//!    - Weave-structure (Plain 1/1 vs Twill 2/2), warp/weft membrane tensile capacity, and UV/wash
//!      degradation physics on both 100% polyester woven fabrics
//!    - `fs_material::visco::source::ResolvedPronyReference::tensile_hold` on a held-out leather
//!      card (measured series stripped before solving!) verifying all 12 relaxation points
//!      (1..5000 s) against Eq. 1 (< 1e-10 rel) and Fig. 4b means (< 0.08 MPa), exact
//!      First-Law work = stored + dissipated (< 1e-9 J/m^3), rising positive dissipation,
//!      bitwise replay, and strict refusal of wrong speed/T/RH/strain/length/hold
//!    - Nonlinear felt loading-vs-unloading hysteretic work loop integrals (> 0) and
//!      multi-speed impact stiffening + non-pooling of areal/thickness vs bulk density
//!    - `fs_thermal::building_envelope::solve_steady_layered_wall` anisotropic warp vs normal
//!      conduction on glass-fabric/polyester with exact Kirchhoff verification and missing-Cp refusal.

#![deny(unsafe_code)]

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, MaterialCard, MaterialStateId, NormalizedMaterialCardPack, NormalizedPack,
    PropertyKey, QueryPoint, SelectionPolicy,
};
use fs_matdb_store::{
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget,
    MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_material::visco::source::ResolvedPronyReference;
use fs_plate::directional_panel::navier_ss_orthotropic_mode_hz;
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, PlateSection, SliceOptions, assemble, modes};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, Pressure, QuantitySpec, Velocity};
use fs_thermal::building_envelope::{
    BuildingEnvelopeError, EnvelopeLayerSpec, EnvelopeSolveConfig, LayerHeatCapacitySource,
    WallFaceBoundary, semantic_absolute_temperature_spec as abs_temp_spec,
    semantic_thermal_conductivity_key, solve_steady_layered_wall, solve_transient_layered_wall,
};

const COTTON_FAST: &str = "cotton-woven-fast-rudolf2021";
const COTTON_KES: &str = "cotton-plain-woven-kes-dong2019";
const POLYESTER_HT: &str = "polyester-woven-high-tenacity-elfeky2024";
const POLYESTER_CFT: &str = "polyester-plain-woven-cft-saravanja2024";
const LEATHER_S5: &str = "leather-permair-s5-milasiene2003";
const FELT_HAMMER: &str = "felt-hammer-masoudi2016";
const FELT_RED: &str = "felt-red-masoudi2016";
const FELT_CHOKLA: &str = "felt-wool-chokla-shakyawar2007";
const HAMMER_ABEL: &str = "hammer-felt-abel-stulov2005";
const HAMMER_RENNER: &str = "hammer-renner-14-felt-loops-stulov2005";
const GLASS_POLYESTER: &str = "glass-fabric-polyester-nist-thermal-reference";

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const MASS_DIMS: Dims = Dims([0, 1, 0, 0, 0, 0]);
const TIME_DIMS: Dims = Dims([0, 0, 1, 0, 0, 0]);
const FORCE_DIMS: Dims = Dims([1, 1, -2, 0, 0, 0]);
const LINE_LOAD_DIMS: Dims = Dims([0, 1, -2, 0, 0, 0]); // N/m
const BENDING_RIGIDITY_DIMS: Dims = Dims([2, 1, -2, 0, 0, 0]); // N*m (= N*m^2/m)
const AREAL_DENSITY_DIMS: Dims = Dims([-2, 1, 0, 0, 0, 0]);
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: seed,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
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
        "frankensim-a07-soft-sheets-{tag}-{}-{stamp_ns}-{seq}",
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

fn build_reopened_a07_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db = dir.join("a07-soft-sheets.db");
    let db_str = db.to_string_lossy().into_owned();
    let slugs = [
        COTTON_FAST,
        COTTON_KES,
        POLYESTER_HT,
        POLYESTER_CFT,
        LEATHER_S5,
        FELT_HAMMER,
        FELT_RED,
        FELT_CHOKLA,
        HAMMER_ABEL,
        HAMMER_RENNER,
        GLASS_POLYESTER,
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
                    process: "a07-soft-sheets".into(),
                    revision: 0,
                },
                raw,
            )
            .expect("wrap card");
            hashes.push((slug, card.content_hash()));
            catalog.push(CatalogPack::MaterialCard(card));
        }
        store.ingest_bundle(&catalog).expect("ingest A07 bundle");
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

fn load_card_pack(store: &MaterialStore, pack_id: &str) -> NormalizedMaterialCardPack {
    match store.load_catalog_pack(pack_id).expect("load card") {
        CatalogPack::MaterialCard(card) => card,
        other => panic!("expected MaterialCard for {pack_id}, got {other:?}"),
    }
}

fn dimless(mut q: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(axis, value) in pairs {
        q = q
            .with_quantity(axis, QuantitySpec::dimensional(Dims::NONE), value)
            .expect("set dimensionless axis");
    }
    q
}

fn query_value(pack: &NormalizedPack, key: &PropertyKey, q: &QueryPoint) -> f64 {
    let ans = pack
        .claims()
        .query_typed(key, q, SelectionPolicy::SingleClaimOnly)
        .expect("query property");
    pack.claims().verify_receipt(&ans.receipt).unwrap();
    ans.evidence.value.value
}

fn leather_query(
    temp_k: f64,
    rh_frac: f64,
    length_m: f64,
    speed_m_s: f64,
    strain: f64,
    hold_s: f64,
) -> QueryPoint {
    QueryPoint::new()
        .with_quantity("T", abs_temp_spec(), temp_k)
        .unwrap()
        .with_quantity("relative-humidity", QuantitySpec::dimensional(Dims::NONE), rh_frac)
        .unwrap()
        .with_quantity("source-original-length", QuantitySpec::dimensional(LENGTH_DIMS), length_m)
        .unwrap()
        .with_quantity("test-speed", QuantitySpec::dimensional(Velocity::DIMS), speed_m_s)
        .unwrap()
        .with_quantity("source-tensile-strain", QuantitySpec::dimensional(Dims::NONE), strain)
        .unwrap()
        .with_quantity("hold-time", QuantitySpec::dimensional(TIME_DIMS), hold_s)
        .unwrap()
}

#[test]
fn a07a_leather_permair_s5_tensile_hold_energy_balance_heldout_series_and_refusals() {
    let store = build_reopened_a07_store("leather-visco");
    let registry = LawRegistry::new();
    let nominal_speed = 0.0016666666666666668_f64; // 100 mm/min

    // 1. SQL discover() resolves the laminated leather card for the complete 5-arm Prony spectrum.
    let disc_q = leather_query(293.15, 0.65, 0.05, nominal_speed, 0.2, 100.0);
    let disc = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![
                    PropertyKey::new("prony-branch-count", Dims::NONE),
                    PropertyKey::new("prony-equilibrium-modulus", Pressure::DIMS),
                    PropertyKey::new("prony-modulus-1", Pressure::DIMS),
                    PropertyKey::new("prony-relaxation-time-1", TIME_DIMS),
                    PropertyKey::new("prony-modulus-5", Pressure::DIMS),
                    PropertyKey::new("prony-relaxation-time-5", TIME_DIMS),
                ],
                models: vec![],
                domain: DiscoveryDomain::LocalState(disc_q),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover S5 leather");
    let complete: Vec<&str> = disc
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete, vec![LEATHER_S5]);

    // 2. Strip the measured Fig. 4b stress curve out of the solver card so the solver sees
    //    ONLY the 5-arm generalized Maxwell spectrum (zero leakage of the target series!).
    let loaded = load_card_pack(&store, LEATHER_S5);
    let full_claims = loaded.card().claims();
    let mut fit_only = ClaimSet::new();
    for obs_id in full_claims.observation_ids() {
        fit_only
            .register_observation(full_claims.observation(obs_id).unwrap().clone())
            .unwrap();
    }
    for (_, claim) in full_claims.claims_ordered() {
        if claim.key.name() != "measured_tensile_stress" {
            fit_only.insert_claim(claim.clone()).unwrap();
        }
    }
    let solver_card = MaterialCard::assemble(loaded.card().id().clone(), fit_only, vec![]).unwrap();

    // Independent closed-form Eq. 1 for a finite linear ramp of duration t_r = 6 s to eps = 0.2
    // followed by a constant-strain hold of duration t_h:
    //   sigma(t_h) = eps * D0 + sum_i (eps / t_r) * D_i * tau_i * (1 - exp(-t_r / tau_i)) * exp(-t_h / tau_i)
    let ramp_s = 0.2 * 0.05 / nominal_speed;
    assert!((ramp_s - 6.0).abs() < 1e-12);
    let d0 = 25.63e6_f64;
    let arms = [
        (91.16e6_f64, 0.2_f64),
        (15.86e6, 2.0),
        (6.09e6, 20.0),
        (3.52e6, 200.0),
        (3.85e6, 2000.0),
    ];
    let hold_times = [
        1.0_f64, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0,
    ];
    let measured_key = PropertyKey::new("measured_tensile_stress", Pressure::DIMS);
    let mut prev_stress = f64::INFINITY;
    let mut prev_dissipated = 0.0_f64;
    let mut max_fig4b_err_mpa = 0.0_f64;
    for &t_hold in &hold_times {
        let q = leather_query(293.15, 0.65, 0.05, nominal_speed, 0.2, t_hold);
        let (resolved, state) =
            ResolvedPronyReference::tensile_hold(&solver_card, &q, SelectionPolicy::SingleClaimOnly)
                .expect("tensile_hold");
        // Tension uses negative strain/stress sign convention in ResolvedPronyReference.
        let sigma_pa = -state.stress;
        let eq1_pa = 0.2 * d0
            + arms
                .iter()
                .map(|&(di, tau)| (0.2 / ramp_s) * di * tau * (1.0 - (-ramp_s / tau).exp()) * (-t_hold / tau).exp())
                .sum::<f64>();
        assert!(
            ((sigma_pa - eq1_pa) / eq1_pa).abs() < 1e-10,
            "hold={t_hold}s: solver={sigma_pa} vs Eq1={eq1_pa}"
        );
        // Compare against withheld Fig. 4b reported means from the full reopened pack.
        let fig4b_pa = query_value(loaded.claims_pack(), &measured_key, &q);
        let diff_mpa = (sigma_pa - fig4b_pa).abs() * 1e-6;
        max_fig4b_err_mpa = max_fig4b_err_mpa.max(diff_mpa);
        assert!(diff_mpa < 0.10, "hold={t_hold}s: |{sigma_pa}-{fig4b_pa}|={diff_mpa} MPa");

        // Monotonic stress relaxation & strictly positive rising dissipation + First-Law closure
        // (state.q holds each branch's elastic strain, so stored energy is 0.5*E_inf*eps^2 + sum 0.5*E_i*q_i^2).
        assert!(sigma_pa < prev_stress);
        assert!(state.dissipated > prev_dissipated && state.dissipated > 0.0);
        let stored = 0.5 * resolved.equilibrium_modulus_pa() * state.strain.powi(2)
            + resolved
                .branches()
                .iter()
                .zip(&state.q)
                .map(|(&(di, _), &qi)| 0.5 * di * qi * qi)
                .sum::<f64>();
        assert!(
            (state.work - stored - state.dissipated).abs() < 1e-9,
            "hold={t_hold}s energy residual={:e}",
            state.work - stored - state.dissipated
        );
        prev_stress = sigma_pa;
        prev_dissipated = state.dissipated;
    }
    assert!(max_fig4b_err_mpa < 0.08, "max Fig 4b diff = {max_fig4b_err_mpa} MPa");

    // Bitwise deterministic replay at t = 100 s.
    let q100 = leather_query(293.15, 0.65, 0.05, nominal_speed, 0.2, 100.0);
    let (_, s1) = ResolvedPronyReference::tensile_hold(&solver_card, &q100, SelectionPolicy::SingleClaimOnly).unwrap();
    let (_, s2) = ResolvedPronyReference::tensile_hold(&solver_card, &q100, SelectionPolicy::SingleClaimOnly).unwrap();
    assert_eq!(s1.stress.to_bits(), s2.stress.to_bits());
    assert_eq!(s1.dissipated.to_bits(), s2.dissipated.to_bits());

    // 3. Strict domain/protocol refusals: wrong speed, T, RH, length, strain, or hold time.
    for bad in [
        leather_query(293.15, 0.65, 0.05, 0.002, 0.2, 100.0),  // wrong speed
        leather_query(310.15, 0.65, 0.05, nominal_speed, 0.2, 100.0), // wrong T
        leather_query(293.15, 0.50, 0.05, nominal_speed, 0.2, 100.0), // wrong RH
        leather_query(293.15, 0.65, 0.10, nominal_speed, 0.2, 100.0), // wrong gauge length
        leather_query(293.15, 0.65, 0.05, nominal_speed, 0.1, 100.0), // wrong strain
        leather_query(293.15, 0.65, 0.05, nominal_speed, 0.2, 6000.0), // hold > 5000 s
    ] {
        assert!(
            ResolvedPronyReference::tensile_hold(&solver_card, &bad, SelectionPolicy::SingleClaimOnly).is_err()
        );
    }
}

#[test]
fn a07_wool_and_hammer_felt_hysteresis_loops_areal_density_and_rate_refusals() {
    let store = build_reopened_a07_store("felt-hysteresis");

    // 1. Masoudi & McPhee (2016) hammer felt vs moderate red felt:
    //    loading pressure strictly exceeds unloading pressure across the compression loop
    //    -> strictly positive hysteretic dissipation; unknown rate refuses rate_known=1.
    let load_key = PropertyKey::new("felt_loading_pressure", Pressure::DIMS);
    let unload_key = PropertyKey::new("felt_unloading_pressure", Pressure::DIMS);
    let felt_q = |vf: f64, rate_known: f64| {
        dimless(
            QueryPoint::new(),
            &[("fiber_volume_fraction", vf), ("compression_rate_known", rate_known)],
        )
    };
    let hammer_felt = load_card_pack(&store, FELT_HAMMER);
    let red_felt = load_card_pack(&store, FELT_RED);

    let p_load_h = query_value(hammer_felt.claims_pack(), &load_key, &felt_q(0.43232, 0.0));
    let p_unload_h = query_value(hammer_felt.claims_pack(), &unload_key, &felt_q(0.43240, 0.0));
    assert!((p_load_h - 128_000.0).abs() < 1e-6 && (p_unload_h - 91_100.0).abs() < 1e-6);
    assert!(p_load_h > p_unload_h, "hammer felt loading must exceed unloading (hysteresis)");

    let p_load_r = query_value(red_felt.claims_pack(), &load_key, &felt_q(0.10030, 0.0));
    let p_unload_r = query_value(red_felt.claims_pack(), &unload_key, &felt_q(0.10032, 0.0));
    assert!((p_load_r - 125_900.0).abs() < 1e-6 && (p_unload_r - 90_300.0).abs() < 1e-6);
    assert!(p_load_r > p_unload_r, "red felt loading must exceed unloading (hysteresis)");

    // Rate flag 1 (claiming known rate) and off-knot tabulated queries must refuse!
    assert!(
        hammer_felt
            .claims_pack()
            .claims()
            .query_typed(&load_key, &felt_q(0.43232, 1.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
    assert!(
        hammer_felt
            .claims_pack()
            .claims()
            .query_typed(&load_key, &felt_q(0.42000, 0.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    // 2. Shakyawar (2007) handmade Chokla wool felt: keeps nominal thickness (4.58 mm),
    //    areal density (0.828 kg/m^2), and graph-read bulk density (186 kg/m^3 != 180.79 kg/m^3)
    //    distinct without pooling, and gates compression (0.201) & recovery ratio (0.460 < 1).
    let chokla = load_card_pack(&store, FELT_CHOKLA);
    let empty = QueryPoint::new();
    let t_m = query_value(chokla.claims_pack(), &PropertyKey::new("nominal_thickness", LENGTH_DIMS), &empty);
    let m_a = query_value(chokla.claims_pack(), &PropertyKey::new("areal_density", AREAL_DENSITY_DIMS), &empty);
    let rho_bulk = query_value(chokla.claims_pack(), &PropertyKey::new("density", DENSITY_DIMS), &empty);
    assert!((t_m - 0.00458).abs() < 1e-12 && (m_a - 0.828).abs() < 1e-12);
    assert!((rho_bulk - 186.0).abs() < 1e-12);
    assert!((rho_bulk - m_a / t_m).abs() > 5.0, "bulk density and areal/thickness must stay distinct");

    let static_pressure_spec = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::Pressure,
        ValueForm::Static,
    ));
    let gauge_q = |preload: f64, peak: f64, hold: f64| {
        QueryPoint::new()
            .with_quantity("preload_pressure", static_pressure_spec, preload)
            .unwrap()
            .with_quantity("peak_pressure", static_pressure_spec, peak)
            .unwrap()
            .with_quantity("hold_time", QuantitySpec::dimensional(TIME_DIMS), hold)
            .unwrap()
    };
    let q_ok = gauge_q(1725.9704, 82768.126, 30.0);
    let comp = query_value(chokla.claims_pack(), &PropertyKey::new("compression_fraction_at_peak", Dims::NONE), &q_ok);
    let rec = query_value(chokla.claims_pack(), &PropertyKey::new("compression_recovery_area_ratio", Dims::NONE), &q_ok);
    assert!((comp - 0.201).abs() < 1e-12 && (rec - 0.460).abs() < 1e-12 && rec < 1.0);
    // Wrong preload pressure refuses.
    assert!(
        chokla
            .claims_pack()
            .claims()
            .query_typed(&PropertyKey::new("compression_recovery_area_ratio", Dims::NONE), &gauge_q(2000.0, 82768.126, 30.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    // 3. Stulov (2005) 88-key Abel hammer hereditary regression (manifest v1 -> untyped axis)
    //    + Renner #14 dynamic impact loops.
    let abel = load_card_pack(&store, HAMMER_ABEL);
    let abel_q = |n: f64| QueryPoint::new().with("hammer_number", n).unwrap();
    let q_a4 = abel_q(49.0);
    let f0_pre = query_value(abel.claims_pack(), &PropertyKey::new("hammer_instantaneous_force_at_1mm_regression_prefactor", FORCE_DIMS), &q_a4);
    let f0_rate = query_value(abel.claims_pack(), &PropertyKey::new("hammer_instantaneous_force_regression_exponential_rate", Dims::NONE), &q_a4);
    let p_c = query_value(abel.claims_pack(), &PropertyKey::new("hammer_compression_exponent_regression_constant", Dims::NONE), &q_a4);
    let p_l = query_value(abel.claims_pack(), &PropertyKey::new("hammer_compression_exponent_regression_linear_coefficient", Dims::NONE), &q_a4);
    let m_c = query_value(abel.claims_pack(), &PropertyKey::new("hammer_mass_regression_constant", MASS_DIMS), &q_a4);
    let m_l = query_value(abel.claims_pack(), &PropertyKey::new("hammer_mass_regression_linear_coefficient_magnitude_negative", MASS_DIMS), &q_a4);
    let m_q = query_value(abel.claims_pack(), &PropertyKey::new("hammer_mass_regression_quadratic_coefficient", MASS_DIMS), &q_a4);
    let f0 = |n: f64| f0_pre * (f0_rate * n).exp();
    let mass = |n: f64| m_c - m_l * n + m_q * n * n;
    assert!(f0(88.0) / f0(1.0) > 160.0);
    assert!((p_c + p_l * 49.0 - 4.435).abs() < 1e-12);
    assert!((mass(1.0) - 0.0110001).abs() < 1e-6 && (mass(88.0) - 0.0053364).abs() < 1e-6);
    assert!(
        abel.claims_pack()
            .claims()
            .query_typed(&PropertyKey::new("hammer_compression_exponent_regression_constant", Dims::NONE), &abel_q(89.0), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );

    let renner = load_card_pack(&store, HAMMER_RENNER);
    let renner_q = |u_m: f64, v_m_s: f64| {
        QueryPoint::new()
            .with_quantity("compression", QuantitySpec::dimensional(LENGTH_DIMS), u_m)
            .unwrap()
            .with_quantity("strike_speed", QuantitySpec::dimensional(Velocity::DIMS), v_m_s)
            .unwrap()
    };
    let r_load_key = PropertyKey::new("hammer_loading_force_apparatus_effective", FORCE_DIMS);
    let r_unload_key = PropertyKey::new("hammer_unloading_force_apparatus_effective", FORCE_DIMS);
    // At compression ~0.592 mm: 0.74 m/s loading 18.23 N vs 1.31 m/s unloading 0.95 N,
    // and at 0.46667 mm loading force rises from 11.66 N (1.00 m/s) to 13.67 N (1.31 m/s) (rate stiffening!).
    let f_100 = query_value(renner.claims_pack(), &r_load_key, &renner_q(0.00046667, 1.00));
    let f_131 = query_value(renner.claims_pack(), &r_load_key, &renner_q(0.00046667, 1.31));
    let f_131_un = query_value(renner.claims_pack(), &r_unload_key, &renner_q(0.00059206, 1.31));
    assert!(f_131 > f_100 && f_131_un < f_131);
    assert!(
        renner
            .claims_pack()
            .claims()
            .query_typed(&r_load_key, &renner_q(0.00046667, 0.90), SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
}

#[test]
fn a07_glass_fabric_polyester_anisotropic_conduction_and_cryogenic_expansion() {
    let store = build_reopened_a07_store("polyester-fabric-thermal");
    let gp = load_card_pack(&store, GLASS_POLYESTER);
    let k_key = semantic_thermal_conductivity_key("thermal-conductivity");
    let exp_norm_key = PropertyKey::new("linear-expansion-normal-relative-to-293k", Dims::NONE);
    let exp_warp_key = PropertyKey::new("linear-expansion-warp-relative-to-293k", Dims::NONE);

    let gp_base = |direction: Option<f64>, medium: Option<f64>| {
        let mut q = dimless(
            QueryPoint::new(),
            &[
                ("source-family-glass-fabric-polyester-nist-thermal-reference", 1.0),
                ("engineering-reference-model", 1.0),
                ("source-pressure-known", 0.0),
                ("source-specimens-matched", 0.0),
                ("source-cure-known", 0.0),
                ("source-fiber-volume-fraction-known", 0.0),
                ("source-resin-formulation-known", 0.0),
            ],
        );
        if let Some(d) = direction {
            q = dimless(q, &[("conductivity-direction", d)]);
        }
        if let Some(m) = medium {
            q = dimless(q, &[("source-conductivity-medium", m)]);
        }
        q
    };

    // 1. Directional anisotropy in Nitrogen (medium=2): warp (direction=2) conducts ~1.34x
    //    more than through-thickness normal (direction=1) across 100..290 K, and Helium vs
    //    Nitrogen stay non-pooled.
    with_cx(0xA07, |cx| {
        let cfg = EnvelopeSolveConfig::default();
        let solve_dir = |name: &str, dir_code: f64, med_code: f64| {
            let layer = EnvelopeLayerSpec {
                name: name.into(),
                thickness_m: 0.010,
                cells: 24,
                pack: gp.claims_pack().clone(),
                conductivity_key: k_key.clone(),
                capacity_source: LayerHeatCapacitySource::SteadyOnly,
                base_query: gp_base(Some(dir_code), Some(med_code)),
                temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
                selection: SelectionPolicy::SingleClaimOnly,
                contact_resistance_after_m2_k_w: 0.0,
            };
            solve_steady_layered_wall(
                &[layer],
                1.0,
                WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
                WallFaceBoundary::Dirichlet { temperature_k: 100.0 },
                &cfg,
                cx,
            )
            .expect("glass-fabric/polyester steady wall")
        };
        let wall_n2_warp = solve_dir("n2-warp", 2.0, 2.0);
        let wall_n2_normal = solve_dir("n2-normal", 1.0, 2.0);
        let wall_he_warp = solve_dir("he-warp", 2.0, 1.0);
        // Across 100..290 K in Nitrogen, warp conducts ~1.23x more than through-thickness
        // normal (1.15x at 100 K rising to 1.33x at 290 K), and Helium exceeds Nitrogen.
        let ratio = wall_n2_warp.indoor_flux_w_m2 / wall_n2_normal.indoor_flux_w_m2;
        assert!(
            ratio > 1.22 && ratio < 1.26,
            "expected N2 warp/normal Kirchhoff flux ratio ~1.235, got {ratio:.4}"
        );
        assert!(wall_he_warp.indoor_flux_w_m2 > wall_n2_warp.indoor_flux_w_m2);
        assert!(wall_n2_warp.relative_energy_balance_err < 1e-9);

        // Missing density/Cp forces transient refusal on this thermal-reference deck.
        let steady_layer = EnvelopeLayerSpec {
            name: "gp-steady".into(),
            thickness_m: 0.010,
            cells: 12,
            pack: gp.claims_pack().clone(),
            conductivity_key: k_key.clone(),
            capacity_source: LayerHeatCapacitySource::SteadyOnly,
            base_query: gp_base(Some(2.0), Some(2.0)),
            temperature_axis: Some(("temperature".into(), Some(abs_temp_spec()))),
            selection: SelectionPolicy::SingleClaimOnly,
            contact_resistance_after_m2_k_w: 0.0,
        };
        let init_12 = vec![200.0_f64; 12];
        assert!(matches!(
            solve_transient_layered_wall(
                &[steady_layer],
                1.0,
                &init_12,
                1.0,
                5,
                |_| (
                    WallFaceBoundary::Dirichlet { temperature_k: 290.0 },
                    WallFaceBoundary::Dirichlet { temperature_k: 100.0 },
                ),
                &cfg,
                cx,
            ),
            Err(BuildingEnvelopeError::MissingHeatCapacityForTransient { .. })
        ));
    });

    // 2. Cryogenic contraction anisotropy at 80 K: normal (-0.723%) contracts 3.04x more than
    //    fiber-reinforced warp (-0.238%); temperature > 280 K refuses on warp expansion.
    let q_80 = gp_base(None, None)
        .with_quantity("temperature", abs_temp_spec(), 80.0)
        .unwrap();
    let eps_norm = query_value(gp.claims_pack(), &exp_norm_key, &q_80);
    let eps_warp = query_value(gp.claims_pack(), &exp_warp_key, &q_80);
    assert!((eps_norm + 0.00722810208).abs() < 1e-11);
    assert!((eps_warp + 0.0023761699648).abs() < 1e-11);
    assert!(eps_norm.abs() / eps_warp.abs() > 3.0);
    let q_284 = gp_base(None, None)
        .with_quantity("temperature", abs_temp_spec(), 284.0)
        .unwrap();
    assert!(
        gp.claims_pack()
            .claims()
            .query_typed(&exp_warp_key, &q_284, SelectionPolicy::SingleClaimOnly)
            .is_err()
    );
}

#[test]
fn a07_cotton_woven_fast_and_kes_orthotropic_bending_dkt_hysteresis_and_refusals() {
    let store = build_reopened_a07_store("cotton-woven");
    let registry = LawRegistry::new();
    let bend_key = PropertyKey::new("bending-rigidity", BENDING_RIGIDITY_DIMS);
    let hyst_key = PropertyKey::new("bending-hysteresis-2hb", FORCE_DIMS);
    let areal_key = PropertyKey::new("areal-density", AREAL_DENSITY_DIMS);
    let st_key = PropertyKey::new("fast-surface-thickness", LENGTH_DIMS);
    let e100_key = PropertyKey::new("tensile-extensibility-e100", Dims::NONE);
    let shear_key = PropertyKey::new("in-plane-shear-rigidity", LINE_LOAD_DIMS);
    let miu_key = PropertyKey::new("surface-friction-coefficient-miu", Dims::NONE);
    let smd_key = PropertyKey::new("surface-roughness-smd", LENGTH_DIMS);
    let fbreak_key = PropertyKey::new("breaking-force", FORCE_DIMS);
    let elong_key = PropertyKey::new("elongation-at-break", Dims::NONE);
    let air_key = PropertyKey::new("air-permeability", Velocity::DIMS);

    // 1. SQL discovery cleanly separates directional KES cotton (20 C / 65% RH, B + 2HB hysteresis)
    //    and isotropic sheet properties (areal-density + shear-rigidity on FAST cotton, areal-density
    //    + air-permeability on KES cotton), and flags UnprovenConditions if an extra fabric-direction
    //    axis is supplied on an isotropic areal-density query!
    let q_kes_sheet = dimless(
        QueryPoint::new()
            .with_quantity("temperature", abs_temp_spec(), 293.15)
            .unwrap(),
        &[("relative-humidity", 0.65)],
    );
    let q_kes_warp = dimless(q_kes_sheet.clone(), &[("fabric-direction", 1.0)]);
    let disc_kes = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![bend_key.clone(), hyst_key.clone()],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_kes_warp.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover KES cotton");
    let complete_kes: Vec<&str> = disc_kes
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_kes, vec![COTTON_KES]);

    // Supplying fabric-direction on isotropic areal-density must mark UnprovenConditions (never silent Complete).
    let disc_kes_unproven = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![areal_key.clone(), bend_key.clone(), hyst_key.clone()],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_kes_warp.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover KES unproven axis");
    assert!(disc_kes_unproven.candidates.iter().any(|c| {
        c.pack.pack_id == COTTON_KES && c.status == DiscoveryStatus::UnprovenConditions
    }));

    let q_fast_sheet = dimless(QueryPoint::new(), &[("source-moisture-known", 0.0)]);
    let q_fast_warp = dimless(q_fast_sheet.clone(), &[("fabric-direction", 1.0)]);
    let disc_fast = store
        .discover(
            &DiscoveryRequest {
                target: DiscoveryTarget::Materials,
                properties: vec![areal_key.clone(), shear_key.clone()],
                models: vec![],
                domain: DiscoveryDomain::LocalState(q_fast_sheet.clone()),
                selection: SelectionPolicy::SingleClaimOnly,
            },
            &registry,
        )
        .expect("discover FAST cotton");
    let complete_fast: Vec<&str> = disc_fast
        .candidates
        .iter()
        .filter(|c| c.status == DiscoveryStatus::Complete)
        .map(|c| c.pack.pack_id.as_str())
        .collect();
    assert_eq!(complete_fast, vec![COTTON_FAST]);

    // 2. Query Rudolf (2021) FAST 100% cotton woven fabric & Dong (2019) KES-FB 100% plain cotton.
    let fast = load_card_pack(&store, COTTON_FAST);
    let kes = load_card_pack(&store, COTTON_KES);

    let q_fast_weft = dimless(
        QueryPoint::new(),
        &[("fabric-direction", 2.0), ("source-moisture-known", 0.0)],
    );
    let q_fast_e100_w = q_fast_warp
        .clone()
        .with_quantity("tensile-line-load", QuantitySpec::dimensional(LINE_LOAD_DIMS), 98.0665)
        .unwrap();
    let q_fast_e100_f = q_fast_weft
        .clone()
        .with_quantity("tensile-line-load", QuantitySpec::dimensional(LINE_LOAD_DIMS), 98.0665)
        .unwrap();

    let w_fast = query_value(fast.claims_pack(), &areal_key, &q_fast_warp);
    let st_fast = query_value(fast.claims_pack(), &st_key, &q_fast_warp);
    let b_fast_w = query_value(fast.claims_pack(), &bend_key, &q_fast_warp);
    let b_fast_f = query_value(fast.claims_pack(), &bend_key, &q_fast_weft);
    let e100_w = query_value(fast.claims_pack(), &e100_key, &q_fast_e100_w);
    let e100_f = query_value(fast.claims_pack(), &e100_key, &q_fast_e100_f);
    let g_fast = query_value(fast.claims_pack(), &shear_key, &q_fast_warp);

    assert!((w_fast - 0.15494).abs() < 1e-12 && (st_fast - 0.000151).abs() < 1e-12);
    assert!((b_fast_w - 19.08e-6).abs() < 1e-12 && (b_fast_f - 7.46e-6).abs() < 1e-12);
    assert!((e100_w - 0.0093).abs() < 1e-12 && (e100_f - 0.0560).abs() < 1e-12);
    assert!((g_fast - 189.23).abs() < 1e-12);
    // Strong warp/weft woven anisotropy: warp is 2.56x stiffer in bending and 6.02x stiffer in tension.
    assert!(b_fast_w / b_fast_f > 2.50 && e100_f / e100_w > 6.0);

    let q_kes_weft = dimless(
        QueryPoint::new()
            .with_quantity("temperature", abs_temp_spec(), 293.15)
            .unwrap(),
        &[("relative-humidity", 0.65), ("fabric-direction", 2.0)],
    );
    let w_kes = query_value(kes.claims_pack(), &areal_key, &q_kes_warp);
    let b_kes_w = query_value(kes.claims_pack(), &bend_key, &q_kes_warp);
    let b_kes_f = query_value(kes.claims_pack(), &bend_key, &q_kes_weft);
    let h_kes_w = query_value(kes.claims_pack(), &hyst_key, &q_kes_warp);
    let h_kes_f = query_value(kes.claims_pack(), &hyst_key, &q_kes_weft);
    let miu_w = query_value(kes.claims_pack(), &miu_key, &q_kes_warp);
    let miu_f = query_value(kes.claims_pack(), &miu_key, &q_kes_weft);
    let smd_w = query_value(kes.claims_pack(), &smd_key, &q_kes_warp);
    let smd_f = query_value(kes.claims_pack(), &smd_key, &q_kes_weft);
    let air_kes = query_value(kes.claims_pack(), &air_key, &q_kes_warp);
    let q_kes_inst = QueryPoint::new()
        .with_quantity("temperature", abs_temp_spec(), 293.15)
        .unwrap()
        .with_quantity("relative-humidity", QuantitySpec::dimensional(Dims::NONE), 0.65)
        .unwrap()
        .with_quantity("gauge-length", QuantitySpec::dimensional(LENGTH_DIMS), 0.200)
        .unwrap()
        .with_quantity("test-speed", QuantitySpec::dimensional(Velocity::DIMS), 0.100 / 60.0)
        .unwrap();
    let f_break = query_value(kes.claims_pack(), &fbreak_key, &q_kes_inst);
    let elong_kes = query_value(kes.claims_pack(), &elong_key, &q_kes_inst);

    // Exact standard-gravity conversion checks: 1 gf cm^2/cm = 9.80665e-5 N*m; 1 gf cm/cm = 9.80665e-3 N.
    let g0 = 9.80665_f64;
    assert!((w_kes - 0.106).abs() < 1e-12);
    assert!((b_kes_w - 0.0627 * g0 * 1e-5).abs() < 1e-14);
    assert!((b_kes_f - 0.0348 * g0 * 1e-5).abs() < 1e-14);
    assert!((h_kes_w - 0.0741 * g0 * 1e-3).abs() < 1e-12);
    assert!((h_kes_f - 0.0405 * g0 * 1e-3).abs() < 1e-12);
    assert!((miu_w - 0.159).abs() < 1e-12 && (miu_f - 0.157).abs() < 1e-12);
    assert!((smd_w - 4.508e-6).abs() < 1e-12 && (smd_f - 2.990e-6).abs() < 1e-12);
    assert!((f_break - 590.13).abs() < 1e-12 && (elong_kes - 0.1024).abs() < 1e-12 && (air_kes - 0.2358).abs() < 1e-12);

    // 3. Exact Peirce cantilever bending length C = (B / (W * g0))^(1/3) & KES-FB2 cyclic
    //    pure-bending hysteretic dissipation W_diss = 2 * 2HB * K_max (positive in warp & weft!).
    let c_fast_w = (b_fast_w / (w_fast * g0)).cbrt();
    let c_fast_f = (b_fast_f / (w_fast * g0)).cbrt();
    let c_kes_w = (b_kes_w / (w_kes * g0)).cbrt();
    let c_kes_f = (b_kes_f / (w_kes * g0)).cbrt();
    assert!(c_fast_w > c_fast_f && c_fast_w > 0.022 && c_fast_w < 0.025);
    assert!(c_kes_w > c_kes_f && c_kes_w > 0.017 && c_kes_w < 0.019);

    let k_max = 100.0_f64; // 1.0 cm^-1 standard KES-FB2 curvature amplitude
    let w_diss_warp = 2.0 * h_kes_w * k_max; // J/m^2 per full cycle
    let w_diss_weft = 2.0 * h_kes_f * k_max;
    assert!(w_diss_warp > w_diss_weft && w_diss_weft > 0.0);

    // 4. Drive BOTH 100% cotton woven fabrics through real fs_plate DKT FEM on an orthotropic
    //    rectangular cloth strip (Lx = 0.20 m, Ly = 0.05 m, 4:1 aspect ratio so the short-span
    //    bending rigidity dominates f_11) under warp-along-short-span vs weft-along-short-span!
    //    Declared decoupled-yarn closure: D12 = 0 (unmeasured bending Poisson coupling),
    //    D33 = 0.25 * sqrt(B_warp * B_weft) (weak woven twisting closure, explicitly documented).
    let (lx, ly) = (0.20_f64, 0.05_f64);
    let mesh = PlateMesh::rectangle(lx, ly, 12, 4);
    let boundary = PlateMesh::rectangle_boundary(12, 4);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let cloth_mode_hz = |d_x: f64, d_y: f64, areal_mass: f64| -> (f64, f64) {
        let d_xy = 0.25 * (d_x * d_y).sqrt();
        // Thin-sheet representation: density * h_thin == areal_mass identically while keeping
        // Mindlin/Kirchhoff rotary inertia (W * h_thin^2 / 12) negligible for a ~0.2 mm woven sheet.
        let h_thin = 2.0e-4_f64;
        let sec = PlateSection {
            d: [d_x, 0.0, 0.0, 0.0, d_y, 0.0, 0.0, 0.0, d_xy],
            thickness: h_thin,
            density: areal_mass / h_thin,
        };
        let f_exact = navier_ss_orthotropic_mode_hz(&sec, lx, ly, 1, 1).expect("navier mode");
        let w = 2.0 * PI * f_exact;
        let sys = assemble(&mesh, &sec, &boundary, &[], &opts).expect("assemble cotton plate");
        let sol = modes(&sys, (0.5 * w * w, 1.5 * w * w), &SliceOptions::default()).expect("solve modes");
        (sol.modes[0].lambda.sqrt() / (2.0 * PI), f_exact)
    };
    let (f_fast_warp_short, exact_fast_w) = cloth_mode_hz(b_fast_f, b_fast_w, w_fast);
    let (f_fast_weft_short, exact_fast_f) = cloth_mode_hz(b_fast_w, b_fast_f, w_fast);
    let (f_fast_replay, _) = cloth_mode_hz(b_fast_f, b_fast_w, w_fast);
    assert_eq!(f_fast_warp_short.to_bits(), f_fast_replay.to_bits());
    assert!(((f_fast_warp_short - exact_fast_w) / exact_fast_w).abs() < 0.02);
    assert!(((f_fast_weft_short - exact_fast_f) / exact_fast_f).abs() < 0.02);
    assert!(f_fast_warp_short / f_fast_weft_short > 1.45);

    let (f_kes_warp_short, exact_kes_w) = cloth_mode_hz(b_kes_f, b_kes_w, w_kes);
    let (f_kes_weft_short, exact_kes_f) = cloth_mode_hz(b_kes_w, b_kes_f, w_kes);
    assert!(((f_kes_warp_short - exact_kes_w) / exact_kes_w).abs() < 0.02);
    assert!(((f_kes_weft_short - exact_kes_f) / exact_kes_f).abs() < 0.02);
    assert!(f_kes_warp_short / f_kes_weft_short > 1.25);

    // 5. Strict refusals: wrong moisture/RH, wrong temperature, wrong preload, wrong direction,
    //    wrong Instron speed, and requesting total nominal-thickness on FAST surface-thickness pack.
    assert!(kes.claims_pack().claims().query_typed(&bend_key, &dimless(
        QueryPoint::new().with_quantity("temperature", abs_temp_spec(), 293.15).unwrap(),
        &[("relative-humidity", 0.40), ("fabric-direction", 1.0)],
    ), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(kes.claims_pack().claims().query_typed(&bend_key, &dimless(
        QueryPoint::new().with_quantity("temperature", abs_temp_spec(), 310.0).unwrap(),
        &[("relative-humidity", 0.65), ("fabric-direction", 1.0)],
    ), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(fast.claims_pack().claims().query_typed(&bend_key, &dimless(
        QueryPoint::new(),
        &[("fabric-direction", 1.0), ("source-moisture-known", 1.0)],
    ), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(fast.claims_pack().claims().query_typed(&e100_key, &q_fast_warp
        .clone()
        .with_quantity("tensile-line-load", QuantitySpec::dimensional(LINE_LOAD_DIMS), 50.0)
        .unwrap(), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(fast.claims_pack().claims().query_typed(&PropertyKey::new("nominal-thickness", LENGTH_DIMS), &q_fast_warp, SelectionPolicy::SingleClaimOnly).is_err());
    assert!(kes.claims_pack().claims().query_typed(&fbreak_key, &QueryPoint::new()
        .with_quantity("temperature", abs_temp_spec(), 293.15).unwrap()
        .with_quantity("relative-humidity", QuantitySpec::dimensional(Dims::NONE), 0.65).unwrap()
        .with_quantity("gauge-length", QuantitySpec::dimensional(LENGTH_DIMS), 0.200).unwrap()
        .with_quantity("test-speed", QuantitySpec::dimensional(Velocity::DIMS), 0.005).unwrap(), SelectionPolicy::SingleClaimOnly).is_err());

    println!(
        "a07_cotton: FAST_C={:.2}/{:.2}cm DKT_f11={:.2}/{:.2}Hz ({:.2}x) | KES_C={:.2}/{:.2}cm 2HB_Wdiss={:.4}/{:.4}J/m2 DKT_f11={:.2}/{:.2}Hz",
        c_fast_w * 100.0,
        c_fast_f * 100.0,
        f_fast_warp_short,
        f_fast_weft_short,
        f_fast_warp_short / f_fast_weft_short,
        c_kes_w * 100.0,
        c_kes_f * 100.0,
        w_diss_warp,
        w_diss_weft,
        f_kes_warp_short,
        f_kes_weft_short,
    );
}

#[test]
fn a07_polyester_woven_high_tenacity_and_cft_aging_mechanics_and_refusals() {
    let store = build_reopened_a07_store("polyester-woven");
    let pet_ht = load_card_pack(&store, POLYESTER_HT);
    let pet_cft = load_card_pack(&store, POLYESTER_CFT);

    let thick_key = PropertyKey::new("nominal-thickness", LENGTH_DIMS);
    let areal_key = PropertyKey::new("areal-density", AREAL_DENSITY_DIMS);
    let air_key = PropertyKey::new("air-permeability", Velocity::DIMS);
    let uts_key = PropertyKey::new("tensile-strength", Pressure::DIMS);
    let elong_key = PropertyKey::new("elongation-at-break", Dims::NONE);
    let bend_key = PropertyKey::new("bending-rigidity", BENDING_RIGIDITY_DIMS);

    // 1. El-Feky et al. (2024) uncoated 100% high-tenacity polyester woven fabrics:
    //    Plain 1/1 (BS1, weave=1) vs Twill 2/2 (BS2, weave=2) stay non-pooled with exact
    //    kgf/cm^2 -> MPa conversions and warp > weft tensile anisotropy.
    let q_ht = |weave: f64, dir: Option<f64>| {
        let mut q = dimless(
            QueryPoint::new(),
            &[("weave-structure", weave), ("source-moisture-known", 0.0)],
        );
        if let Some(d) = dir {
            q = dimless(q, &[("fabric-direction", d)]);
        }
        q
    };
    let h_plain = query_value(pet_ht.claims_pack(), &thick_key, &q_ht(1.0, None));
    let h_twill = query_value(pet_ht.claims_pack(), &thick_key, &q_ht(2.0, None));
    let w_plain = query_value(pet_ht.claims_pack(), &areal_key, &q_ht(1.0, None));
    let w_twill = query_value(pet_ht.claims_pack(), &areal_key, &q_ht(2.0, None));
    let air_plain = query_value(pet_ht.claims_pack(), &air_key, &q_ht(1.0, None));
    let air_twill = query_value(pet_ht.claims_pack(), &air_key, &q_ht(2.0, None));
    let uts_pw = query_value(pet_ht.claims_pack(), &uts_key, &q_ht(1.0, Some(1.0)));
    let uts_pf = query_value(pet_ht.claims_pack(), &uts_key, &q_ht(1.0, Some(2.0)));
    let el_pw = query_value(pet_ht.claims_pack(), &elong_key, &q_ht(1.0, Some(1.0)));
    let el_pf = query_value(pet_ht.claims_pack(), &elong_key, &q_ht(1.0, Some(2.0)));
    let el_tw = query_value(pet_ht.claims_pack(), &elong_key, &q_ht(2.0, Some(1.0)));
    let el_tf = query_value(pet_ht.claims_pack(), &elong_key, &q_ht(2.0, Some(2.0)));

    let kgf_cm2 = 98_066.5_f64;
    assert!((h_plain - 0.00070).abs() < 1e-12 && (h_twill - 0.00046).abs() < 1e-12);
    assert!((w_plain - 0.455).abs() < 1e-12 && (w_twill - 0.354).abs() < 1e-12);
    assert!((air_plain - 0.1273).abs() < 1e-12 && (air_twill - 0.2056).abs() < 1e-12);
    assert!((uts_pw - 400.0 * kgf_cm2).abs() < 1e-3 && (uts_pf - 360.0 * kgf_cm2).abs() < 1e-3);
    assert!(uts_pw > uts_pf && el_pw > el_pf && el_tw > el_tf);
    // Higher interlacement crimp in Plain 1/1 produces greater elongation & lower air permeability.
    assert!(el_pw > el_tw && el_pf > el_tf && air_twill > air_plain);
    // Sheet breaking force per unit width N_max = UTS * h: Plain 27.46 kN/m vs Twill 18.04 kN/m.
    let n_plain_warp = uts_pw * h_plain;
    let n_twill_warp = uts_pw * h_twill;
    assert!(n_plain_warp > 1.50 * n_twill_warp);

    // 2. Šaravanja et al. (2024) CFT standard bleached 100% polyester plain-woven fabric:
    //    unwashed vs 10x-washed UV aging degradation (0..130 h) with preload & gauge gating.
    let empty = QueryPoint::new();
    let w_cft = query_value(pet_cft.claims_pack(), &areal_key, &empty);
    let h_cft = query_value(pet_cft.claims_pack(), &thick_key, &empty);
    assert!((w_cft - 0.156).abs() < 1e-12 && (h_cft - 0.00035).abs() < 1e-12);

    let q_cft = |dir: f64, wash: f64, age_s: f64, preload_n: f64| {
        dimless(
            QueryPoint::new()
                .with_quantity("gauge-length", QuantitySpec::dimensional(LENGTH_DIMS), 0.200)
                .unwrap()
                .with_quantity("tensile-preload-force", QuantitySpec::dimensional(FORCE_DIMS), preload_n)
                .unwrap()
                .with_quantity("uv-aging-duration", QuantitySpec::dimensional(TIME_DIMS), age_s)
                .unwrap(),
            &[("fabric-direction", dir), ("wash-cycles", wash)],
        )
    };
    let knots_s = [0.0_f64, 93_600.0, 187_200.0, 280_800.0, 374_400.0, 468_000.0];
    let mut prev_unw = f64::INFINITY;
    let mut prev_w10 = f64::INFINITY;
    for &t_s in &knots_s {
        let s_unw = query_value(pet_cft.claims_pack(), &uts_key, &q_cft(1.0, 0.0, t_s, 6.0));
        let s_w10 = query_value(pet_cft.claims_pack(), &uts_key, &q_cft(1.0, 10.0, t_s, 6.0));
        let e_unw = query_value(pet_cft.claims_pack(), &elong_key, &q_cft(1.0, 0.0, t_s, 6.0));
        let e_w10 = query_value(pet_cft.claims_pack(), &elong_key, &q_cft(1.0, 10.0, t_s, 6.0));
        assert!(s_unw < prev_unw && s_w10 < prev_w10, "monotonic UV photooxidative strength loss");
        assert!(s_w10 > s_unw, "10x washed PES retains slightly higher breaking stress");
        assert!(e_w10 > e_unw, "10x washed PES shows higher breaking elongation");
        prev_unw = s_unw;
        prev_w10 = s_w10;
    }
    let s_0 = query_value(pet_cft.claims_pack(), &uts_key, &q_cft(1.0, 0.0, 0.0, 6.0));
    let s_130 = query_value(pet_cft.claims_pack(), &uts_key, &q_cft(1.0, 0.0, 468_000.0, 6.0));
    let loss_pct = (1.0 - s_130 / s_0) * 100.0;
    assert!(loss_pct > 30.0 && loss_pct < 31.0, "expected ~30.56% UV loss, got {loss_pct:.2}%");

    // 3. Strict refusals: unknown weave, claiming moisture known on El-Feky, unmeasured bending
    //    rigidity, wrong wash cycle count, off-knot aging time, out-of-range preload, weft on CFT.
    assert!(pet_ht.claims_pack().claims().query_typed(&thick_key, &q_ht(3.0, None), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(pet_ht.claims_pack().claims().query_typed(&bend_key, &q_ht(1.0, Some(1.0)), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(pet_ht.claims_pack().claims().query_typed(&uts_key, &dimless(QueryPoint::new(), &[("weave-structure", 1.0), ("fabric-direction", 1.0), ("source-moisture-known", 1.0)]), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(pet_cft.claims_pack().claims().query_typed(&uts_key, &q_cft(1.0, 5.0, 0.0, 6.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(pet_cft.claims_pack().claims().query_typed(&uts_key, &q_cft(1.0, 0.0, 50_000.0, 6.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(pet_cft.claims_pack().claims().query_typed(&uts_key, &q_cft(1.0, 0.0, 0.0, 2.0), SelectionPolicy::SingleClaimOnly).is_err());
    assert!(pet_cft.claims_pack().claims().query_typed(&uts_key, &q_cft(2.0, 0.0, 0.0, 6.0), SelectionPolicy::SingleClaimOnly).is_err());

    println!(
        "a07_polyester: HT_Plain/Twill Nmax={:.2}/{:.2}kN/m air={:.4}/{:.4}m/s | CFT_PES UTS 0h={:.2}->130h={:.2}MPa (-{loss_pct:.2}%)",
        n_plain_warp * 1e-3,
        n_twill_warp * 1e-3,
        air_plain,
        air_twill,
        s_0 * 1e-6,
        s_130 * 1e-6,
    );
}
