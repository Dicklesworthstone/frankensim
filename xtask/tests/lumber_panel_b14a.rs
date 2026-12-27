//! Full-stack B14a (`frankensim-7sga6.4.14.1`) E2E verification:
//! real `data/matdb/seed-v1/` B03 lumber & B04 plywood/OSB product decks
//!   -> `xtask matdb-pack` (double-pass deterministic compiler)
//!   -> persistent FrankenSQLite `fs_matdb_store::MaterialStore` (ingest -> seal -> close -> reopen -> discover -> load)
//!   -> `fs_solid::TetLinearElasticProblem` (3-D oriented continuum orthotropic FEM at 0°, 45°, 90°)
//!   -> `fs_plate` DKT orthotropic thin-plate modes (Navier analytical reference + rotation invariance)
//!   -> `fs_plate::directional_panel::DirectionalPanelStrip` (B04 plywood/OSB major vs minor bending,
//!      Timoshenko rolling shear, fixed-geometry vs fixed-mass policies, and 2-D continuum plate refusal).

#![deny(unsafe_code)]

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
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
    CatalogPack, DiscoveryDomain, DiscoveryRequest, DiscoveryStatus, DiscoveryTarget, MaterialStore,
};
use fs_material::graph::LawRegistry;
use fs_material::state_point::{
    MaterialPropertySelection, OrthotropicElasticStatePoint, OrthotropicRequirementSet,
    PoissonReciprocityRule, ReferenceRatioOrthotropicStatePoint,
    resolve_orthotropic_elastic_state_point_from_reference_ratios,
};
use fs_modal::SliceOptions;
use fs_plate::directional_panel::{
    DENSITY_DIMS, DirectionalPanelBinding, DirectionalPanelError, DirectionalPanelStrip,
    LumberPlatePlane, MODULUS_DIMS, PanelSizingPolicy, lumber_plate_section_from_resolved_state,
    navier_ss_orthotropic_mode_hz, navier_ss_orthotropic_sinusoidal_deflection_m,
};
use fs_plate::{AssemblyOptions, EdgeSupport, PlateMesh, assemble, modes};
use fs_qty::{Dims, QuantitySpec};
use fs_solid::{
    TetAssemblyBudget, TetElasticMaterial, TetLinearElasticProblem, TetMaterialField,
};

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "frankensim-b14a-{tag}-{}-{nonce}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("create fresh scratch dir");
    dir
}

fn compile_seed_pack(scratch: &Path, slug: &str) -> NormalizedPack {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    let out_path = scratch.join(format!("{slug}.fsmatpk"));
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["matdb-pack", "--manifest"])
        .arg(root.join(format!("data/matdb/seed-v1/{slug}/manifest.tsv")))
        .arg("--out")
        .arg(&out_path)
        .env("CARGO_WORKSPACE_DIR", root)
        .current_dir(root)
        .output()
        .expect("spawn xtask matdb-pack");
    assert!(
        output.status.success(),
        "xtask matdb-pack failed for {slug}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out_path).expect("read compiled pack bytes");
    let decoded = NormalizedPack::from_bytes(&bytes).expect("decode pack");
    let pack = NormalizedPack::from_bytes_verified(decoded.content_hash(), &bytes)
        .expect("verify pack hash");
    assert_eq!(pack.to_bytes(), bytes);
    assert_eq!(pack.pack_id(), slug);
    pack
}

fn with_dimless(mut p: QueryPoint, pairs: &[(&str, f64)]) -> QueryPoint {
    for &(name, value) in pairs {
        p = p
            .with_quantity(name, QuantitySpec::dimensional(Dims::NONE), value)
            .expect("dimless axis");
    }
    p
}

const B14A_SLUGS: &[&str] = &[
    "douglas-fir-coast-fpl-gtr282",
    "pine-loblolly-fpl-gtr282",
    "wisa-spruce-plywood-18mm-upm001-2026",
    "wisa-birch-plywood-18mm-upm007-2026",
    "smartply-strongdeck-osb4-30mm-reference",
];

fn build_reopened_wood_store(tag: &str) -> MaterialStore {
    let dir = scratch_dir(tag);
    let db_path = dir.join("b14a-wood.db");
    let db_str = db_path.to_string_lossy().into_owned();

    let expected_hashes: Vec<(&str, ContentHash)> = {
        let store = MaterialStore::open(&db_str).expect("open store");
        let mut hashes = Vec::with_capacity(B14A_SLUGS.len());
        for &slug in B14A_SLUGS {
            let pack = compile_seed_pack(&dir, slug);
            if slug.ends_with("-fpl-gtr282") {
                let card = NormalizedMaterialCardPack::new(
                    MaterialStateId {
                        chemistry: format!("source-pack:{slug}"),
                        phase: "clear wood".into(),
                        process: "FPL-GTR-282 ch5 12% MC".into(),
                        revision: 0,
                    },
                    pack,
                )
                .expect("material card pack");
                hashes.push((slug, card.content_hash()));
                store
                    .ingest_bundle(&[CatalogPack::MaterialCard(card)])
                    .expect("ingest lumber card");
            } else {
                hashes.push((slug, pack.content_hash()));
                store.ingest_pack(&pack).expect("ingest panel pack");
            }
        }
        store.seal_corpus().expect("seal corpus");
        hashes
    };

    let reopened = MaterialStore::open(&db_str).expect("reopen store");
    reopened.require_sealed().expect("sealed");
    for (slug, hash) in expected_hashes {
        reopened.verify_index(slug).expect("verify index");
        if slug.ends_with("-fpl-gtr282") {
            let CatalogPack::MaterialCard(loaded) =
                reopened.load_catalog_pack(slug).expect("load lumber card")
            else {
                panic!("expected MaterialCard for {slug}");
            };
            assert_eq!(loaded.content_hash(), hash);
        } else {
            let loaded = reopened.load_pack(slug).expect("load panel pack");
            assert_eq!(loaded.content_hash(), hash);
        }
    }
    reopened
}

fn resolve_lumber_full3d(
    store: &MaterialStore,
    slug: &str,
    mc_fraction: f64,
) -> Result<OrthotropicElasticStatePoint, String> {
    let CatalogPack::MaterialCard(loaded) =
        store.load_catalog_pack(slug).map_err(|e| format!("{e:?}"))?
    else {
        return Err(format!("expected MaterialCard for {slug}"));
    };
    let at = if slug == "douglas-fir-coast-fpl-gtr282" {
        with_dimless(QueryPoint::new(), &[("moisture_content", mc_fraction)])
    } else {
        with_dimless(
            QueryPoint::new(),
            &[
                ("moisture-content", mc_fraction),
                ("clear-specimen", 1.0),
                ("source-test-temperature-known", 0.0),
            ],
        )
    };
    let res = resolve_orthotropic_elastic_state_point_from_reference_ratios(
        loaded.card(),
        &at,
        MaterialPropertySelection::SingleClaimOnly,
        0.01,
        OrthotropicRequirementSet::Full3d,
        PoissonReciprocityRule::MajorRatios,
    )
    .map_err(|e| format!("{e:?}"))?;
    for prop in res.resolved().properties() {
        loaded
            .card()
            .claims()
            .verify_receipt(&prop.answer().receipt)
            .map_err(|e| format!("receipt verification failed: {e:?}"))?;
    }
    match res {
        ReferenceRatioOrthotropicStatePoint::Full3d(state) => Ok(state),
        _ => Err("expected Full3d orthotropic state".to_string()),
    }
}

fn wisa_spruce_query(parallel_flag: Option<f64>, thickness_m: f64, ply_count: f64) -> QueryPoint {
    let mut p = with_dimless(
        QueryPoint::new(),
        &[
            ("source-grade-wisa-spruce-plywood-18mm-upm001-2026", 1.0),
            ("ply-count", ply_count),
            ("surface-is-coated", 0.0),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-is-declared-value", 1.0),
            ("source-specimens-matched", 0.0),
        ],
    )
    .with_quantity(
        "nominal-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        thickness_m,
    )
    .expect("thickness");
    if let Some(par) = parallel_flag {
        p = with_dimless(p, &[("load-parallel-to-face-grain", par)]);
    }
    p
}

fn wisa_birch_query(parallel_flag: Option<f64>, thickness_m: f64, ply_count: f64) -> QueryPoint {
    let mut p = with_dimless(
        QueryPoint::new(),
        &[
            ("source-grade-wisa-upm007-2026", 1.0),
            ("ply-count", ply_count),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
            ("source-pressure-known", 0.0),
            ("source-is-declared-value", 1.0),
        ],
    )
    .with_quantity(
        "nominal-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        thickness_m,
    )
    .expect("thickness");
    if let Some(par) = parallel_flag {
        p = with_dimless(p, &[("load-parallel-to-face-grain", par)]);
    }
    p
}

fn smartply_osb4_query(thickness_m: f64) -> QueryPoint {
    with_dimless(
        QueryPoint::new(),
        &[
            ("source-product-smartply-strongdeck", 1.0),
            ("source-temperature-known", 0.0),
            ("source-moisture-condition-known", 0.0),
        ],
    )
    .with_quantity(
        "nominal-thickness",
        QuantitySpec::dimensional(LENGTH_DIMS),
        thickness_m,
    )
    .expect("thickness")
}

/// Independent 3-D rotated orthotropic stress from strain in world frame
/// given principal-to-world rotation matrix `q` (columns are L, R, T axes in world).
fn independent_rotated_ortho_stress(
    law: &fs_material::OrthotropicElastic,
    q: [[f64; 3]; 3],
    strain_world: [[f64; 3]; 3],
) -> [[f64; 3]; 3] {
    // Rotate strain to material principal frame: eps_loc = Q^T eps_world Q.
    let mut eps_loc = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let mut sum = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    sum += q[i][a] * strain_world[i][j] * q[j][b];
                }
            }
            eps_loc[a][b] = sum;
        }
    }
    // Apply exact orthotropic 3-D stiffness in material frame using fs-material's
    // tensor-shear Voigt convention [11, 22, 33, 12, 23, 31] where c[3..6] = 2*G.
    let eps_vec = [
        eps_loc[0][0],
        eps_loc[1][1],
        eps_loc[2][2],
        eps_loc[0][1],
        eps_loc[1][2],
        eps_loc[0][2],
    ];
    let c = law.stiffness();
    let mut sig_vec = [0.0_f64; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for j in 0..6 {
            s += c[i][j] * eps_vec[j];
        }
        sig_vec[i] = s;
    }
    let sig_loc = [
        [sig_vec[0], sig_vec[3], sig_vec[5]],
        [sig_vec[3], sig_vec[1], sig_vec[4]],
        [sig_vec[5], sig_vec[4], sig_vec[2]],
    ];
    // Rotate stress back to world frame: sig_world = Q sig_loc Q^T.
    let mut sig_world = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut sum = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    sum += q[i][a] * sig_loc[a][b] * q[j][b];
                }
            }
            sig_world[i][j] = sum;
        }
    }
    sig_world
}

#[test]
fn b14a_b03_lumber_3d_oriented_continuum_solid_source_and_rotated_frames() {
    let store = build_reopened_wood_store("solid3d");
    let df_state = resolve_lumber_full3d(&store, "douglas-fir-coast-fpl-gtr282", 0.12)
        .expect("Douglas-fir 12% MC");
    let pine_state =
        resolve_lumber_full3d(&store, "pine-loblolly-fpl-gtr282", 0.12).expect("Loblolly 12% MC");

    let nodes = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let tets = [[0, 1, 2, 3]];
    let gradients = [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    // Impose uniform uniaxial x-strain eps_xx = 1e-4 on unit reference tetrahedron (V = 1/6 m^3).
    let eps = 1.0e-4;
    let displacement = [0.0, 0.0, 0.0, eps, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let strain_world = [[eps, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];

    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());

    let run_species = |label: &str, state: &OrthotropicElasticStatePoint| -> [f64; 3] {
        let mut energies = [0.0_f64; 3];
        // Rotate grain L in the world x-z (L-T) plane: 0° (L along x), 45° (off-axis), 90° (T along x).
        for (idx, angle) in [0.0_f64, FRAC_PI_4, FRAC_PI_2].into_iter().enumerate() {
            let (s, c) = angle.sin_cos();
            // Columns are (L, R, T) expressed in world (x, y, z):
            // at 0°: L=(1,0,0), R=(0,1,0), T=(0,0,1)
            // at 90°: L=(0,0,1), R=(0,1,0), T=(-1,0,0) -> x-load pulls along T!
            let q = [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]];
            let mat = TetElasticMaterial::try_from_resolved_orthotropic_state(
                state,
                q,
                ContentHash([0xB4; 32]),
            )
            .expect("oriented orthotropic tet material");
            let problem = TetLinearElasticProblem {
                nodes_m: &nodes,
                tetrahedra: &tets,
                materials: TetMaterialField::Uniform(&mat),
                fixed_dofs: &[],
                budget: TetAssemblyBudget::standard(),
            };
            let assembly = pool.scope(|arena| {
                let cx = Cx::new(
                    &gate,
                    arena,
                    StreamKey {
                        seed: 2026_1401,
                        kernel_id: idx as u64,
                        tile: 0,
                        iteration: 0,
                    },
                    Budget::INFINITE,
                    ExecMode::Deterministic,
                );
                let first = problem.assemble(&cx).expect("assemble 3d ortho tet");
                let second = problem.assemble(&cx).expect("deterministic repeat");
                assert_eq!(first.stiffness.to_dense(), second.stiffness.to_dense());
                first
            });

            // Exact mass consistency: V_tet = 1/6 m^3.
            let expected_mass = state.density_kg_m3() / 6.0;
            assert!(
                (assembly.total_mass_kg - expected_mass).abs() < 1.0e-12 * expected_mass,
                "{label} mass mismatch"
            );

            let k_dense = assembly.stiffness.to_dense();
            let force: [f64; 12] = core::array::from_fn(|i| {
                (0..12).map(|j| k_dense[i * 12 + j] * displacement[j]).sum()
            });
            let expected_stress = independent_rotated_ortho_stress(state.law(), q, strain_world);
            for (node, grad) in gradients.iter().enumerate() {
                for comp in 0..3 {
                    let f_exp: f64 = (0..3)
                        .map(|j| expected_stress[comp][j] * grad[j] / 6.0)
                        .sum();
                    assert!(
                        (force[3 * node + comp] - f_exp).abs() < 1.0e-6,
                        "{label} angle={angle} node={node} comp={comp}: got {} vs exp {f_exp}",
                        force[3 * node + comp]
                    );
                }
            }
            let energy: f64 = displacement
                .iter()
                .zip(force)
                .map(|(u, f)| 0.5 * u * f)
                .sum();
            let expected_energy = eps * expected_stress[0][0] / 12.0;
            assert!(
                (energy - expected_energy).abs() <= 1.0e-12 * expected_energy.abs().max(1.0),
                "{label} angle={angle}: energy {energy} vs {expected_energy}"
            );
            // At 45 deg off-axis, shear-extension coupling sigma_xz must be strictly nonzero!
            if idx == 1 {
                assert!(
                    expected_stress[0][2].abs() > 1.0e4,
                    "{label} 45 deg off-axis shear coupling missing"
                );
            }
            println!(
                "b14a_solid3d: species={label} angle_deg={:.0} mass_kg={:.3} sigma_xx_kPa={:.2} sigma_xz_kPa={:.2} energy_J={:.6}",
                angle.to_degrees(),
                assembly.total_mass_kg,
                expected_stress[0][0] * 1.0e-3,
                expected_stress[0][2] * 1.0e-3,
                energy
            );
            energies[idx] = energy;
        }
        energies
    };

    let df_e = run_species("douglas-fir-coast", &df_state);
    let pine_e = run_species("pine-loblolly", &pine_state);

    // 0° (along grain L) is ~16-19x stiffer in constrained uniaxial strain than 90° (transverse T).
    assert!(df_e[0] > 15.0 * df_e[2], "Douglas-fir L/T strain energy ratio must exceed 15x");
    assert!(pine_e[0] > 10.0 * pine_e[2], "Loblolly pine L/T strain energy ratio must exceed 10x");
    // Douglas-fir is stiffer along grain (0°), while Loblolly pine is stiffer transversely (90°).
    assert!(df_e[0] > pine_e[0]);
    assert!(pine_e[2] > df_e[2]);
}

#[test]
fn b14a_b03_lumber_orthotropic_dkt_plate_modes_and_fixed_geometry_vs_fixed_mass() {
    let store = build_reopened_wood_store("plate-dkt");
    let df_state = resolve_lumber_full3d(&store, "douglas-fir-coast-fpl-gtr282", 0.12)
        .expect("Douglas-fir");
    let pine_state =
        resolve_lumber_full3d(&store, "pine-loblolly-fpl-gtr282", 0.12).expect("Loblolly");

    // 1. Square plate 90° rotation invariance on Douglas-fir (0.40 m x 0.40 m x 12 mm).
    let sq_mesh = PlateMesh::rectangle(0.40, 0.40, 12, 12);
    let sq_bnd = PlateMesh::rectangle_boundary(12, 12);
    let opts = AssemblyOptions {
        pretension: 0.0,
        support: EdgeSupport::SimplySupported,
    };
    let df_sq_0 = lumber_plate_section_from_resolved_state(
        &df_state,
        LumberPlatePlane::LongitudinalTangential,
        0.012,
        0.0,
    )
    .expect("sq 0");
    let df_sq_90 = lumber_plate_section_from_resolved_state(
        &df_state,
        LumberPlatePlane::LongitudinalTangential,
        0.012,
        FRAC_PI_2,
    )
    .expect("sq 90");
    let f11_sq_ref = navier_ss_orthotropic_mode_hz(&df_sq_0, 0.40, 0.40, 1, 1).expect("navier sq");
    let w_sq = 2.0 * PI * f11_sq_ref;
    let m_sq_0 = assemble(&sq_mesh, &df_sq_0, &sq_bnd, &[], &opts).expect("asm sq 0");
    let m_sq_90 = assemble(&sq_mesh, &df_sq_90, &sq_bnd, &[], &opts).expect("asm sq 90");
    let r_sq_0 = modes(&m_sq_0, (0.5 * w_sq * w_sq, 1.5 * w_sq * w_sq), &SliceOptions::default())
        .expect("modes sq 0");
    let r_sq_90 = modes(
        &m_sq_90,
        (0.5 * w_sq * w_sq, 1.5 * w_sq * w_sq),
        &SliceOptions::default(),
    )
    .expect("modes sq 90");
    let f_sq_0 = r_sq_0.modes[0].lambda.sqrt() / (2.0 * PI);
    let f_sq_90 = r_sq_90.modes[0].lambda.sqrt() / (2.0 * PI);
    assert!(
        (f_sq_0 - f_sq_90).abs() / f_sq_0 < 1.0e-11,
        "square plate fundamental must be invariant under 90 deg rotation: {f_sq_0} vs {f_sq_90}"
    );

    // 2. Rectangular 0.60 m x 0.30 m plate: compare Douglas-fir vs Loblolly at 0° and 90°
    // under FixedGeometry (h = 12 mm) and FixedArealMass (m_areal = 6.5 kg/m^2).
    let (a, b) = (0.60, 0.30);
    let rect_mesh = PlateMesh::rectangle(a, b, 16, 12);
    let rect_bnd = PlateMesh::rectangle_boundary(16, 12);

    let solve_rect = |state: &OrthotropicElasticStatePoint, h_m: f64, angle: f64| -> (f64, f64, f64) {
        let sec = lumber_plate_section_from_resolved_state(
            state,
            LumberPlatePlane::LongitudinalTangential,
            h_m,
            angle,
        )
        .expect("rect sec");
        let f_navier = navier_ss_orthotropic_mode_hz(&sec, a, b, 1, 1).expect("navier");
        let w_navier = navier_ss_orthotropic_sinusoidal_deflection_m(&sec, a, b, 1000.0)
            .expect("sinusoidal w");
        let model = assemble(&rect_mesh, &sec, &rect_bnd, &[], &opts).expect("asm rect");
        let omega = 2.0 * PI * f_navier;
        let rep = modes(
            &model,
            (0.5 * omega * omega, 1.5 * omega * omega),
            &SliceOptions::default(),
        )
        .expect("modes rect");
        let f_fem = rep.modes[0].lambda.sqrt() / (2.0 * PI);
        let rel = (f_fem - f_navier).abs() / f_navier;
        assert!(rel < 0.03, "DKT vs Navier error {rel:.4}");
        (f_fem, f_navier, w_navier)
    };

    let (df_f0, df_n0, df_w0) = solve_rect(&df_state, 0.012, 0.0);
    let (df_f90, df_n90, df_w90) = solve_rect(&df_state, 0.012, FRAC_PI_2);
    let (pine_f0, pine_n0, _pine_w0) = solve_rect(&pine_state, 0.012, 0.0);
    let (pine_f90, pine_n90, _pine_w90) = solve_rect(&pine_state, 0.012, FRAC_PI_2);

    // Fixed areal mass = 6.5 kg/m^2: Douglas-fir gets thicker (12.09 mm) than denser Loblolly (11.38 mm).
    let (df_fm90, _, _) = solve_rect(&df_state, 6.5 / df_state.density_kg_m3(), FRAC_PI_2);
    let (pine_fm90, _, _) = solve_rect(&pine_state, 6.5 / pine_state.density_kg_m3(), FRAC_PI_2);

    println!(
        "b14a_lumber_plate: sq_inv=({f_sq_0:.2},{f_sq_90:.2})Hz | DF_0={df_f0:.2}Hz(nav={df_n0:.2}) DF_90={df_f90:.2}Hz(nav={df_n90:.2}, w0/w90={:.2}) | Pine_0={pine_f0:.2}Hz(nav={pine_n0:.2}) Pine_90={pine_f90:.2}Hz(nav={pine_n90:.2}) | FixedMass_90: DF={df_fm90:.2}Hz Pine={pine_fm90:.2}Hz",
        df_w0 / df_w90
    );

    assert!(df_f90 > 2.2 * df_f0);
    assert!(pine_f90 > 2.0 * pine_f0);
    // At fixed areal mass, lighter & stiffer-along-L Douglas-fir beats Loblolly on the 90° grain-short-span mode.
    assert!(df_fm90 > 1.12 * pine_fm90);
}

#[test]
fn b14a_b04_plywood_and_osb_directional_bending_and_2d_continuum_refusal() {
    let store = build_reopened_wood_store("panels");

    let spruce_strip = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "WISA-Spruce 18mm 7-ply".to_string(),
        pack: store
            .load_pack("wisa-spruce-plywood-18mm-upm001-2026")
            .expect("load spruce"),
        nominal_thickness_m: 0.018,
        major_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        major_modulus_query: wisa_spruce_query(Some(1.0), 0.018, 7.0),
        minor_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        minor_modulus_query: wisa_spruce_query(Some(0.0), 0.018, 7.0),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: wisa_spruce_query(None, 0.018, 7.0),
        planar_shear_modulus: None,
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("resolve WISA-Spruce");

    let birch_strip = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "WISA-Birch 18mm 13-ply".to_string(),
        pack: store
            .load_pack("wisa-birch-plywood-18mm-upm007-2026")
            .expect("load birch"),
        nominal_thickness_m: 0.018,
        major_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        major_modulus_query: wisa_birch_query(Some(1.0), 0.018, 13.0),
        minor_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        minor_modulus_query: wisa_birch_query(Some(0.0), 0.018, 13.0),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: wisa_birch_query(None, 0.018, 13.0),
        planar_shear_modulus: None,
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("resolve WISA-Birch");

    let osb_strip = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "SmartPly StrongDeck OSB/4 30mm".to_string(),
        pack: store
            .load_pack("smartply-strongdeck-osb4-30mm-reference")
            .expect("load osb4"),
        nominal_thickness_m: 0.030,
        major_modulus_key: PropertyKey::new("bending-moe-major-mean", MODULUS_DIMS),
        major_modulus_query: smartply_osb4_query(0.030),
        minor_modulus_key: PropertyKey::new("bending-moe-minor-mean", MODULUS_DIMS),
        minor_modulus_query: smartply_osb4_query(0.030),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: smartply_osb4_query(0.030),
        planar_shear_modulus: Some((
            PropertyKey::new("planar-shear-modulus-mean", MODULUS_DIMS),
            smartply_osb4_query(0.030),
        )),
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect("resolve SmartPly OSB/4");

    // 1. All three B04 1-D bending cards MUST refuse 2-D continuum plate promotion.
    for strip in [&spruce_strip, &birch_strip, &osb_strip] {
        let err = strip
            .try_into_2d_plate_section(0.0)
            .expect_err("1-D panel datasheet must not fabricate G12/nu12 for 2-D continuum plate");
        assert!(matches!(
            err,
            DirectionalPanelError::InsufficientConstantsFor2DPlate { .. }
        ));
    }

    // 2. Compare 0.80 m span x 0.20 m width under 500 N center load (FixedGeometry).
    let r_spruce = spruce_strip
        .evaluate_strip_bending(0.80, 0.20, 500.0, PanelSizingPolicy::FixedGeometry)
        .expect("spruce geo");
    let r_birch = birch_strip
        .evaluate_strip_bending(0.80, 0.20, 500.0, PanelSizingPolicy::FixedGeometry)
        .expect("birch geo");
    let r_osb = osb_strip
        .evaluate_strip_bending(0.80, 0.20, 500.0, PanelSizingPolicy::FixedGeometry)
        .expect("osb geo");

    // 3. Also compare Spruce vs Birch at FixedArealMass = 10.0 kg/m^2.
    let m_spruce = spruce_strip
        .evaluate_strip_bending(
            0.80,
            0.20,
            500.0,
            PanelSizingPolicy::FixedArealMass {
                target_areal_mass_kg_m2: 10.0,
            },
        )
        .expect("spruce fixed-mass");
    let m_birch = birch_strip
        .evaluate_strip_bending(
            0.80,
            0.20,
            500.0,
            PanelSizingPolicy::FixedArealMass {
                target_areal_mass_kg_m2: 10.0,
            },
        )
        .expect("birch fixed-mass");

    for rep in [&r_spruce, &r_birch, &r_osb, &m_spruce, &m_birch] {
        assert!(rep.major.relative_energy_defect < 1.0e-14);
        assert!(rep.minor.relative_energy_defect < 1.0e-14);
        println!(
            "b14a_panel: label='{}' h={:.1}mm areal={:.2}kg/m2 E_ratio={:.3} d_maj={:.3}mm d_min={:.3}mm f1_maj={:.2}Hz f1_min={:.2}Hz shear_maj={:?}",
            rep.label,
            rep.effective_thickness_m * 1e3,
            rep.areal_mass_kg_m2,
            rep.modulus_anisotropy_ratio,
            rep.major.total_deflection_m * 1e3,
            rep.minor.total_deflection_m * 1e3,
            rep.major.eb_fundamental_hz,
            rep.minor.eb_fundamental_hz,
            rep.major.shear_deflection_m.map(|v| v * 1e3)
        );
    }

    // Ply layup anisotropy ordering: 13-ply Birch (1.35) < 7-ply Spruce (2.13) < OSB/4 (2.70).
    assert!(r_birch.modulus_anisotropy_ratio < r_spruce.modulus_anisotropy_ratio);
    assert!(r_spruce.modulus_anisotropy_ratio < r_osb.modulus_anisotropy_ratio);
    // At equal thickness (18 mm), 13-ply Birch is stiffer than 7-ply Spruce along both axes.
    assert!(r_birch.major.total_deflection_m < r_spruce.major.total_deflection_m);
    assert!(r_birch.minor.total_deflection_m < r_spruce.minor.total_deflection_m);
    // At equal areal mass (10 kg/m^2), lighter Spruce gets thicker (h^3 advantage!) and deflects LESS along major axis!
    assert!(
        m_spruce.major.total_deflection_m < m_birch.major.total_deflection_m,
        "at fixed areal mass, lower-density WISA-Spruce must out-stiffen denser WISA-Birch along major axis"
    );
    // SmartPly OSB/4 carries measured planar rolling shear G_r = 40 MPa -> explicit Timoshenko shear deflection present.
    assert!(r_osb.major.shear_deflection_m.expect("OSB shear") > 0.0);
    assert!(r_spruce.major.shear_deflection_m.is_none());
    assert!(r_birch.major.shear_deflection_m.is_none());
}

#[test]
fn b14a_wrong_grade_layup_thickness_and_moisture_refusals() {
    let store = build_reopened_wood_store("refusals");
    let registry = LawRegistry::new();

    // 1. SQL discovery on reopened store admits WISA-Spruce 18 mm 7-ply parallel bending
    // and rejects wrong thickness (24 mm) / wrong ply count (5).
    let bend_key = PropertyKey::new("bending-modulus", MODULUS_DIMS);
    let ok_req = DiscoveryRequest {
        target: DiscoveryTarget::Properties,
        properties: vec![bend_key.clone()],
        models: Vec::new(),
        domain: DiscoveryDomain::LocalState(wisa_spruce_query(Some(1.0), 0.018, 7.0)),
        selection: SelectionPolicy::SingleClaimOnly,
    };
    let ok_rep = store.discover(&ok_req, &registry).expect("discover ok");
    let spruce_row = ok_rep
        .candidates
        .iter()
        .find(|c| c.pack.pack_id == "wisa-spruce-plywood-18mm-upm001-2026")
        .expect("spruce in discovery");
    assert_eq!(spruce_row.status, DiscoveryStatus::Complete);

    let wrong_ply_req = DiscoveryRequest {
        target: DiscoveryTarget::Properties,
        properties: vec![bend_key],
        models: Vec::new(),
        domain: DiscoveryDomain::LocalState(wisa_spruce_query(Some(1.0), 0.018, 5.0)),
        selection: SelectionPolicy::SingleClaimOnly,
    };
    let wrong_ply_rep = store
        .discover(&wrong_ply_req, &registry)
        .expect("discover wrong ply");
    let spruce_wrong_ply = wrong_ply_rep
        .candidates
        .iter()
        .find(|c| c.pack.pack_id == "wisa-spruce-plywood-18mm-upm001-2026")
        .expect("spruce in wrong-ply report");
    assert_ne!(spruce_wrong_ply.status, DiscoveryStatus::Complete);

    // 2. Wrong moisture contents on 12% MC lumber packs must refuse.
    for slug in ["douglas-fir-coast-fpl-gtr282", "pine-loblolly-fpl-gtr282"] {
        for bad_mc in [0.11, 0.15, 0.20, 12.0] {
            assert!(
                resolve_lumber_full3d(&store, slug, bad_mc).is_err(),
                "{slug} must refuse moisture_content={bad_mc}"
            );
        }
    }

    // 3. Wrong ply count, wrong thickness, and wrong grade on B04 panels must refuse.
    let spruce_pack = store
        .load_pack("wisa-spruce-plywood-18mm-upm001-2026")
        .expect("load spruce");
    let birch_pack = store
        .load_pack("wisa-birch-plywood-18mm-upm007-2026")
        .expect("load birch");
    let osb_pack = store
        .load_pack("smartply-strongdeck-osb4-30mm-reference")
        .expect("load osb");

    // Wrong ply count (5 instead of 7) on WISA-Spruce.
    let err_ply = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "wrong-ply".into(),
        pack: spruce_pack.clone(),
        nominal_thickness_m: 0.018,
        major_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        major_modulus_query: wisa_spruce_query(Some(1.0), 0.018, 5.0),
        minor_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        minor_modulus_query: wisa_spruce_query(Some(0.0), 0.018, 5.0),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: wisa_spruce_query(None, 0.018, 5.0),
        planar_shear_modulus: None,
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect_err("wrong ply count must refuse");
    assert!(matches!(err_ply, DirectionalPanelError::MatDbRefused { .. }));

    // Wrong thickness (24 mm instead of 18 mm) on WISA-Spruce.
    let err_thick = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "wrong-thickness".into(),
        pack: spruce_pack,
        nominal_thickness_m: 0.024,
        major_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        major_modulus_query: wisa_spruce_query(Some(1.0), 0.024, 7.0),
        minor_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        minor_modulus_query: wisa_spruce_query(Some(0.0), 0.024, 7.0),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: wisa_spruce_query(None, 0.024, 7.0),
        planar_shear_modulus: None,
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect_err("wrong thickness must refuse");
    assert!(matches!(err_thick, DirectionalPanelError::MatDbRefused { .. }));

    // Wrong grade (querying Birch pack with Spruce grade axis).
    let err_grade = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "wrong-grade".into(),
        pack: birch_pack,
        nominal_thickness_m: 0.018,
        major_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        major_modulus_query: wisa_spruce_query(Some(1.0), 0.018, 7.0),
        minor_modulus_key: PropertyKey::new("bending-modulus", MODULUS_DIMS),
        minor_modulus_query: wisa_spruce_query(Some(0.0), 0.018, 7.0),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: wisa_spruce_query(None, 0.018, 7.0),
        planar_shear_modulus: None,
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect_err("wrong grade must refuse");
    assert!(matches!(err_grade, DirectionalPanelError::MatDbRefused { .. }));

    // Wrong thickness (18 mm instead of 30 mm) on SmartPly OSB/4.
    let err_osb_thick = DirectionalPanelStrip::resolve(&DirectionalPanelBinding {
        label: "wrong-osb-thickness".into(),
        pack: osb_pack,
        nominal_thickness_m: 0.018,
        major_modulus_key: PropertyKey::new("bending-moe-major-mean", MODULUS_DIMS),
        major_modulus_query: smartply_osb4_query(0.018),
        minor_modulus_key: PropertyKey::new("bending-moe-minor-mean", MODULUS_DIMS),
        minor_modulus_query: smartply_osb4_query(0.018),
        density_key: PropertyKey::new("density", DENSITY_DIMS),
        density_query: smartply_osb4_query(0.018),
        planar_shear_modulus: None,
        in_plane_shear_modulus: None,
        in_plane_poisson_ratio: None,
        selection: SelectionPolicy::SingleClaimOnly,
    })
    .expect_err("wrong OSB thickness must refuse");
    assert!(matches!(
        err_osb_thick,
        DirectionalPanelError::MatDbRefused { .. }
    ));
}
