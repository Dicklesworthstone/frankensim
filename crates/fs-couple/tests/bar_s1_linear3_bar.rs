//! Bar-S1 (.266), G0/G1/G2: existing TET10 solid (P1 kept as a reported
//! locking diagnostic), certified modal slicer, Burton--Miller radiation and
//! material Hertz owners composed as fixture data.
//!
//! This is module evidence, never a reconstruction of the Iowa specimen.
//! Geometry and longitudinal material data reuse `xylophone_bar.rs`. Unknown
//! rosewood transverse constants are an explicitly bounded, correlated set of
//! three hardwood-ratio scenarios, NOT measurements of rosewood or probability
//! draws. Material loss, supports, resonator, acoustic back-loading and the
//! mallet shaft are absent. The lossless render is a diagnostic scenario;
//! neither its decay nor its modal/narrow-band truncation is qualified.
//! Native execution and grading belong to the central Linux lane.

use fs_bem::helmholtz::{Formulation, Medium, exterior_pressure_at_points, solve_radiation_batch};
use fs_bem::panel3d::SpherePanels;
use fs_couple::modal_acoustic_time::broadband::{
    BroadbandModalControls, BroadbandModalError, BroadbandModalObserver, ModalTransferSamples,
};
use fs_couple::modal_acoustic_time::{
    ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel, ModalAcousticWorkspace,
};
use fs_exec::Cx;
use fs_material::OrthotropicElastic;
use fs_material::gas::GasState;
use fs_material::gas_species::input::read_gas_state;
use fs_math::{c64::C64, det};
use fs_modal::{
    ModePair, SliceOptions, SliceReport, WindowPlan, eigh_gen_dense, slice_window,
    slice_windows_refined,
};
use fs_solid::linear3::tet10::{
    BoundaryProjection, QuadraticTetProblem, TET10_EDGES, TetQuadrature, promote_p1_to_p2,
    tet10_shapes,
};
use fs_solid::linear3::{
    TetAssemblyBudget, TetElasticAssembly, TetElasticError, TetElasticMaterial,
    TetLinearElasticProblem, TetMaterialField,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const L: f64 = 0.38;
const W: f64 = 0.038;
const T: f64 = 0.018;
const RHO: f64 = 750.0; // Authored Estimate, NOT SG-derived 12% MC density.
const TAU: f64 = core::f64::consts::TAU;
const BEAM_TOL: f64 = 0.01;
const ET_DB5_HZ: f64 = 554.365_261_953_744_2;
const RECEIVER: [f64; 3] = [0.114, 0.20, 1.0];
const RATE: u32 = 48_000;
const FULL_SCALE_PA: f64 = 0.1;
// Four rungs allow two independently observed orders. No historical rung is
// substituted. Long native qualification: the last has 147456 P1 tetrahedra.
const RUNGS: [usize; 4] = [1, 2, 4, 8];
// DEF-08: P1 tetrahedra lock in bending, so the beam cross-check is gated on
// TET10 (M1.3-W1a). The finest rung has 18432 quadratic tetrahedra; rung 3 is
// not nested in rung 2, so orders use the actual h ratios.
const TET10_RUNGS: [usize; 4] = [1, 2, 3, 4];
// A mode whose whole bound |p| + u stays below this fraction of the strongest
// mode's receiver pressure (per unit modal velocity, i.e. per unit kinetic
// energy) is a near-null radiator: relative error is undefined as |p| -> 0,
// so it is BOUNDED against the dominant scale, never claimed resolved. The
// prism's torsion-1 is a near-cancelled quadrupole: |p| falls 3x per rung.
const NEAR_NULL_FRACTION: f64 = 0.1;
// Formal order 1: separation is detected on the substep grid and the mallet
// uses explicit symplectic Euler; the modal body step itself is exact.
const SUBSTEPS: [u32; 4] = [2, 4, 8, 16];
const FMAX: f64 = 4_500.0;
const KINDS: [&str; 5] = [
    "vertical-1",
    "vertical-2",
    "vertical-3",
    "torsion-1",
    "lateral-1",
];
static SERIAL: Mutex<()> = Mutex::new(());
static UNIFORM: OnceLock<Ladder> = OnceLock::new();
static UNIFORM_TET10: OnceLock<Ladder> = OnceLock::new();
static UNDERCUT: OnceLock<Ladder> = OnceLock::new();
static RADIATION: OnceLock<RadiationLadder> = OnceLock::new();
static AMBIENT: OnceLock<GasState> = OnceLock::new();

/// The declared ambient gas: the shipped reference record, read through the
/// shared gas-record owner. Every Bar-S1 radiation solve, receiver and time
/// of flight reads it; nothing here assumes an air constant.
fn ambient() -> &'static GasState {
    AMBIENT.get_or_init(|| gas_record(include_str!("../examples/dry-air-20c.gas")))
}

fn gas_record(text: &str) -> GasState {
    read_gas_state(&mut text.split_ascii_whitespace(), None).expect("gas record resolves")
}

fn medium() -> Medium {
    Medium::from(ambient())
}

const ROSEWOOD: &str =
    include_str!("../../../data/matdb/seed-v1/rosewood-indian-fpl-gtr282/properties.tsv");
const HONDURAS: &str =
    include_str!("../../../data/matdb/seed-v1/mahogany-honduras-fpl-gtr282/properties.tsv");
const AFRICAN: &str =
    include_str!("../../../data/matdb/seed-v1/mahogany-african-fpl-gtr282/properties.tsv");
const WALNUT: &str =
    include_str!("../../../data/matdb/seed-v1/walnut-black-fpl-gtr282/properties.tsv");

/// Measured rosewood-bar loss constants, one `scalar` row each (Chaigne and
/// Doutaut 1997, JASA 101(1) 539, Table I and Eqs. 18-19).
const ROSEWOOD_LOSS: &str = include_str!(
    "../../../data/instruments/descriptions/bars/rosewood-loss-chaigne-doutaut1997.tsv"
);

/// The one measured wooden mallet head (Doutaut and Chaigne 1994, J. Phys. IV C5-613): a boxwood
/// head striking a rosewood bar. Its Hertz contact card and equivalent mass are a declared SURROGATE
/// for the rosewood mallets of the graded recording (`xylophone.rosewood.mf`), whose heads are not
/// described anywhere open.
const BOXWOOD_CONTACT_PACK: &str = "contact-boxwood-mallet-on-rosewood-bar-doutaut-chaigne1994";
const BOXWOOD_CONTACT: &str = include_str!(
    "../../../data/matdb/seed-v1/contact-boxwood-mallet-on-rosewood-bar-doutaut-chaigne1994/contact.tsv"
);
const BOXWOOD_MALLET: &str = include_str!(
    "../../../data/matdb/seed-v1/mallet-boxwood-rosewood-bar-doutaut-chaigne-jp4-1994/properties.tsv"
);

fn scalar(pack: &str, property: &str) -> f64 {
    let row = pack.lines().find_map(|line| {
        let fields: Vec<_> = line.split('\t').collect();
        (fields.first() == Some(&"scalar") && fields.get(3) == Some(&property))
            .then(|| fields[4].parse::<f64>().expect("source scalar"))
    });
    row.unwrap_or_else(|| panic!("required source property missing: {property}"))
}

/// Chaigne and Doutaut measured the free decay of rosewood-bar partials with a
/// laser vibrometer and fitted the amplitude decay rate 1/tau_d = a0 + a2 f^2
/// (Eq. 18), with a0 = gamma_B / 2 and a2 = 2 pi^2 eta (Eq. 19). For a partial
/// of angular frequency w the equivalent modal damping ratio is
/// zeta = (a0 + a2 f^2) / w. The constants belong to THEIR bar (E 21.3 GPa,
/// 1015 kg/m3), so applying them to this one is a declared scenario.
fn modal_damping_ratio(f_hz: f64) -> f64 {
    let pi = core::f64::consts::PI;
    let a0 = scalar(ROSEWOOD_LOSS, "fluid_damping_gamma_b") / 2.0;
    let a2 = 2.0 * pi * pi * scalar(ROSEWOOD_LOSS, "viscoelastic_constant_eta");
    (a0 + a2 * f_hz * f_hz) / (TAU * f_hz)
}

fn young() -> f64 {
    scalar(ROSEWOOD, "young_modulus_longitudinal") * 1e6
}

fn law(pack: &str) -> OrthotropicElastic {
    let e = young();
    OrthotropicElastic::new(
        [
            e,
            e * scalar(pack, "er_over_el"),
            e * scalar(pack, "et_over_el"),
        ],
        [
            scalar(pack, "nu_lr"),
            scalar(pack, "nu_lt"),
            scalar(pack, "nu_rt"),
        ],
        [
            e * scalar(pack, "glr_over_el"),
            e * scalar(pack, "grt_over_el"),
            e * scalar(pack, "glt_over_el"),
        ],
        1e-3, // Declared small-strain domain, not a measured failure strain.
    )
    .expect("complete source-ratio scenario must be SPD")
}

fn material(pack: &str) -> TetElasticMaterial {
    let source = format!("{ROSEWOOD}\n{pack}\ndensity-authored-estimate={RHO}");
    let identity = fs_blake3::hash_domain(
        "org.frankensim.bar-s1.material-scenario.v1",
        source.as_bytes(),
    );
    TetElasticMaterial::try_new_oriented_orthotropic(
        RHO,
        &law(pack),
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        identity.0,
        fs_blake3::hash_domain("org.frankensim.bar-s1.axes.LRT.v1", b"x=L,y=R,z=T").0,
    )
    .expect("oriented source scenario")
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = fs_exec::CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 266,
                kernel_id: 266,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Same record shape for each numerical check; detail is a JSON object made
/// only from finite measured values, fixture data and explicit refusal codes.
fn row(case: &str, axis: &str, verdict: &str, detail: &str, started: Instant) {
    println!(
        "{{\"suite\":\"bar-s1\",\"case\":\"{case}\",\"axis\":\"{axis}\",\"fixture\":\"rosewood-prism-plus-declared-undercut\",\"source\":\"FPL-GTR-282 ch5; xylophone_bar.rs\",\"verdict\":\"{verdict}\",\"elapsed_s\":{},\"detail\":{detail}}}",
        started.elapsed().as_secs_f64()
    );
}

#[derive(Clone, Copy, Debug)]
struct Design {
    depth: f64,
    scale: f64,
}

impl Design {
    const PRISM: Self = Self {
        depth: 0.0,
        scale: 1.0,
    };

    /// A smooth, declared maker's cut on the lower face, over the middle 60%.
    /// Depth is solved on the 3-D pencil; no recording enters construction.
    fn point(self, u: [f64; 3]) -> [f64; 3] {
        let a = ((u[0] - 0.5) / 0.3).abs();
        let cut = if a < 1.0 {
            self.depth * (1.0 - a * a).powi(2)
        } else {
            0.0
        };
        [
            L * u[0] * self.scale,
            W * (u[1] - 0.5) * self.scale,
            T * (-0.5 + cut + u[2] * (1.0 - cut)) * self.scale,
        ]
    }
}

struct Mesh {
    nodes: Vec<[f64; 3]>,
    tets: Vec<[usize; 4]>,
    counts: [usize; 3],
}

fn mesh(counts: [usize; 3], design: Design) -> Mesh {
    let (complex, nodes) = fs_conduction::fixtures::structured_tets(counts, &|i, j, k| {
        design.point([
            i as f64 / counts[0] as f64,
            j as f64 / counts[1] as f64,
            k as f64 / counts[2] as f64,
        ])
    });
    Mesh {
        nodes,
        tets: complex.tets.iter().map(|t| t.map(|i| i as usize)).collect(),
        counts,
    }
}

fn assemble(mesh: &Mesh, mat: &TetElasticMaterial, cx: &Cx<'_>) -> TetElasticAssembly {
    TetLinearElasticProblem {
        nodes_m: &mesh.nodes,
        tetrahedra: &mesh.tets,
        materials: TetMaterialField::Uniform(mat),
        fixed_dofs: &[],
        budget: TetAssemblyBudget::standard(),
    }
    .assemble(cx)
    .expect("free-free P1 assembly")
}

fn options() -> SliceOptions {
    SliceOptions {
        max_lanczos: 2048,
        max_restarts: 48,
        ritz_tol: 1e-13,
        mass_diagonal_equilibration: true,
        ..SliceOptions::default()
    }
}

fn slice(a: &TetElasticAssembly, low_hz: f64, high_hz: f64) -> SliceReport {
    slice_window(
        &a.stiffness,
        &a.mass,
        ((TAU * low_hz).powi(2), (TAU * high_hz).powi(2)),
        &options(),
    )
    .expect("certified complete frequency window")
}

fn hz(m: &ModePair) -> f64 {
    m.lambda.max(0.0).sqrt() / TAU
}

fn hz_error(m: &ModePair) -> f64 {
    let f = hz(m);
    ((m.interval.1.max(0.0).sqrt() / TAU - f).abs())
        .max((f - m.interval.0.max(0.0).sqrt() / TAU).abs())
}

/// Cross-section translation distinguishes the two bending families; torsion
/// is checked independently by its normalized overlap with a rigid twist of
/// the end section. Frequencies alone never assign the mode labels.
fn classify(mesh: &Mesh, modes: &[ModePair]) -> [usize; 5] {
    let [_, ny, nz] = mesh.counts;
    let end = (ny + 1) * (nz + 1);
    let mut vertical = Vec::new();
    let mut lateral = Vec::new();
    let mut torsion = Vec::new();
    for (i, m) in modes.iter().enumerate() {
        let mut mean = [0.0; 3];
        let mut rms = 0.0;
        let mut twist = 0.0;
        let mut twist_norm = 0.0;
        let mut weight = 0.0;
        for node in 0..end {
            let j = node / (nz + 1);
            let k = node % (nz + 1);
            let w = (if j == 0 || j == ny { 0.5 } else { 1.0 })
                * (if k == 0 || k == nz { 0.5 } else { 1.0 });
            let u: [f64; 3] = core::array::from_fn(|c| m.phi[3 * node + c]);
            for c in 0..3 {
                mean[c] += w * u[c];
            }
            let p = mesh.nodes[node];
            twist += w * (-p[2] * u[1] + p[1] * u[2]);
            twist_norm += w * (p[1] * p[1] + p[2] * p[2]);
            rms += w * u.iter().map(|v| v * v).sum::<f64>();
            weight += w;
        }
        mean = mean.map(|v| v / weight);
        let amplitude = (rms / weight).sqrt();
        if mean[2].abs() > 0.3 * amplitude && mean[2].abs() > 2.0 * mean[1].abs() {
            vertical.push(i);
        } else if mean[1].abs() > 0.3 * amplitude && mean[1].abs() > 2.0 * mean[2].abs() {
            lateral.push(i);
        } else if twist.abs() > 0.6 * (twist_norm * rms).sqrt() {
            torsion.push(i);
        }
    }
    assert!(
        vertical.len() >= 3 && !lateral.is_empty() && !torsion.is_empty(),
        "window lacks shape-identified families: vertical={vertical:?}, lateral={lateral:?}, torsion={torsion:?}"
    );
    [
        vertical[0],
        vertical[1],
        vertical[2],
        torsion[0],
        lateral[0],
    ]
}

struct Rung {
    h: f64,
    n_tets: usize,
    frequencies: [f64; 5],
    eigen_errors: [f64; 5],
}

struct Ladder {
    design: Design,
    rungs: Vec<Rung>,
    mesh: Mesh,
    modes: Vec<ModePair>,
    selected: [usize; 5],
    rigid_projectors: Vec<f64>,
}

fn strike_node(mesh: &Mesh) -> usize {
    let [nx, ny, nz] = mesh.counts;
    assert_eq!(nx % 4, 0);
    assert_eq!(ny % 2, 0);
    ((nx / 4) * (ny + 1) + ny / 2) * (nz + 1) + nz
}

/// Canonical phase for reproducible pressure comparisons and the render.
fn canonical_phase(modes: &mut [ModePair]) {
    for m in modes {
        let at = m
            .phi
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        if m.phi[at] < 0.0 {
            for v in &mut m.phi {
                *v = -*v;
            }
        }
    }
}

/// Preserve all six free-body coordinates in contact. Dropping them would
/// spuriously anchor a nominally free-free bar. The analytic affine fields
/// are M-orthonormalized on the actual assembled body, including the cut.
/// `nodes` are the assembly's nodes (the TET10 mid-edge nodes included).
fn rigid_projectors(mesh: &Mesh, nodes: &[[f64; 3]], a: &TetElasticAssembly) -> Vec<f64> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut mass_basis: Vec<Vec<f64>> = Vec::new();
    let mut scratch = vec![0.0; a.free_dofs.len()];
    let mut projections = Vec::new();
    for axis in 0..6 {
        let mut field: Vec<f64> = nodes
            .iter()
            .flat_map(|&[x, y, z]| match axis {
                0 => [1.0, 0.0, 0.0],
                1 => [0.0, 1.0, 0.0],
                2 => [0.0, 0.0, 1.0],
                3 => [0.0, -z, y],
                4 => [z, 0.0, -x],
                _ => [-y, x, 0.0],
            })
            .collect();
        for _ in 0..2 {
            for (b, mb) in basis.iter().zip(&mass_basis) {
                let dot: f64 = field.iter().zip(mb).map(|(x, y)| x * y).sum();
                for (x, y) in field.iter_mut().zip(b) {
                    *x -= dot * y;
                }
            }
        }
        a.mass.spmv(&field, &mut scratch);
        let norm = field
            .iter()
            .zip(&scratch)
            .map(|(x, y)| x * y)
            .sum::<f64>()
            .sqrt();
        assert!(norm.is_finite() && norm > 0.0);
        for x in &mut field {
            *x /= norm;
        }
        a.mass.spmv(&field, &mut scratch);
        let check: f64 = field.iter().zip(&scratch).map(|(x, y)| x * y).sum();
        assert!((check - 1.0).abs() < 1e-10);
        projections.push(-field[3 * strike_node(mesh) + 2]);
        basis.push(field);
        mass_basis.push(scratch.clone());
    }
    projections
}

fn calculate_ladder(design: Design, bar: &str) -> Ladder {
    with_cx(|cx| {
        let mat = material(HONDURAS);
        let mut rows = Vec::new();
        let mut last = None;
        for r in RUNGS {
            let started = Instant::now();
            cx.checkpoint().expect("cancel before rung");
            let mesh = mesh([24 * r, 2 * r, r], design);
            let a = assemble(&mesh, &mat, cx);
            let mut report = slice(&a, 20.0, FMAX / design.scale);
            canonical_phase(&mut report.modes);
            let selected = classify(&mesh, &report.modes);
            let frequencies = selected.map(|i| hz(&report.modes[i]));
            let eigen_errors = selected.map(|i| hz_error(&report.modes[i]));
            let h = (L / (24 * r) as f64)
                .max(W / (2 * r) as f64)
                .max(T / r as f64)
                * design.scale;
            row(
                "structural-rung",
                "h",
                "pass",
                &format!(
                    "{{\"bar_id\":\"{bar}\",\"rung_h_m\":{h},\"n_tets\":{},\"free_dofs\":{},\"f_modes_hz\":{frequencies:?},\"eigen_uncertainty_hz\":{eigen_errors:?},\"factor_peak_bytes\":{},\"factor_nnz_l\":{},\"window_hz\":[20,{}],\"inertia_count\":{}}}",
                    mesh.tets.len(),
                    a.free_dofs.len(),
                    report.stats.factor_peak_bytes,
                    report.stats.factor_nnz_l,
                    FMAX / design.scale,
                    report.expected
                ),
                started,
            );
            rows.push(Rung {
                h,
                n_tets: mesh.tets.len(),
                frequencies,
                eigen_errors,
            });
            let rigid = if r == RUNGS[3] {
                rigid_projectors(&mesh, &mesh.nodes, &a)
            } else {
                Vec::new()
            };
            last = Some((mesh, report.modes, selected, rigid));
        }
        let (mesh, modes, selected, rigid_projectors) = last.unwrap();
        Ladder {
            design,
            rungs: rows,
            mesh,
            modes,
            selected,
            rigid_projectors,
        }
    })
}

fn uniform() -> &'static Ladder {
    UNIFORM.get_or_init(|| calculate_ladder(Design::PRISM, "A-uniform"))
}

/// Boundary mid-edge nodes land on the exact declared surface. The undercut
/// face is curved, so straight midpoints would leave a P1 geometry error
/// under the quadratic field; on the prism this is the identity.
struct DesignSurface(Design);

impl Design {
    fn reference(self, p: [f64; 3]) -> [f64; 3] {
        let u0 = p[0] / (L * self.scale);
        let a = ((u0 - 0.5) / 0.3).abs();
        let cut = if a < 1.0 {
            self.depth * (1.0 - a * a).powi(2)
        } else {
            0.0
        };
        [
            u0,
            p[1] / (W * self.scale) + 0.5,
            (p[2] / (T * self.scale) + 0.5 - cut) / (1.0 - cut),
        ]
    }
}

impl BoundaryProjection for DesignSurface {
    /// x and y are linear in the reference coordinates, so a boundary-edge
    /// midpoint keeps the exact reference average along the face; only its
    /// face coordinate moves off the face (by the cut's sag, ~1e-3 in u),
    /// and is snapped back to the nearest face of the reference box.
    fn project(&self, p: [f64; 3]) -> Result<[f64; 3], TetElasticError> {
        let mut u = self.0.reference(p);
        let axis = (0..3)
            .min_by(|&a, &b| u[a].min(1.0 - u[a]).total_cmp(&u[b].min(1.0 - u[b])))
            .unwrap();
        u[axis] = if u[axis] < 0.5 { 0.0 } else { 1.0 };
        Ok(self.0.point(u))
    }
}

/// The P1 mesh promoted to TET10 on the existing quadratic owner. Promotion
/// keeps the P1 node IDs, so `classify`, the strike node and the BEM vertex
/// map read the same vertex DOFs as on P1.
fn tet10_assemble(
    mesh: &Mesh,
    design: Design,
    mat: &TetElasticMaterial,
    cx: &Cx<'_>,
) -> (Vec<[f64; 3]>, usize, TetElasticAssembly) {
    let surface = DesignSurface(design);
    let (nodes, elements) = promote_p1_to_p2(&mesh.nodes, &mesh.tets, Some(&surface), cx)
        .expect("P1 to TET10 promotion");
    let a = QuadraticTetProblem {
        nodes_m: &nodes,
        elements: &elements,
        materials: TetMaterialField::Uniform(mat),
        fixed_dofs: &[],
        budget: TetAssemblyBudget::standard(),
        // Affine minima: stiffness degree 2, consistent mass degree 4.
        quadrature: TetQuadrature {
            stiffness_points_per_dir: 3,
            mass_points_per_dir: 4,
        },
    }
    .assemble(cx)
    .expect("free-free TET10 assembly");
    (nodes, elements.len(), a)
}

/// TET10 counterpart of [`calculate_ladder`] on rungs [`TET10_RUNGS`].
fn calculate_tet10_ladder(design: Design, bar: &str) -> Ladder {
    with_cx(|cx| {
        let mat = material(HONDURAS);
        let mut rows = Vec::new();
        let mut last = None;
        for r in TET10_RUNGS {
            let started = Instant::now();
            cx.checkpoint().expect("cancel before rung");
            let mesh = mesh([24 * r, 2 * r, r], design);
            let (nodes, n_tets, a) = tet10_assemble(&mesh, design, &mat, cx);
            let mut report = slice(&a, 20.0, FMAX / design.scale);
            canonical_phase(&mut report.modes);
            let selected = classify(&mesh, &report.modes);
            let frequencies = selected.map(|i| hz(&report.modes[i]));
            let eigen_errors = selected.map(|i| hz_error(&report.modes[i]));
            let h = (L / (24 * r) as f64)
                .max(W / (2 * r) as f64)
                .max(T / r as f64)
                * design.scale;
            row(
                "structural-rung",
                "h",
                "pass",
                &format!(
                    "{{\"bar_id\":\"{bar}\",\"element\":\"TET10\",\"rung_h_m\":{h},\"n_tets\":{n_tets},\"free_dofs\":{},\"f_modes_hz\":{frequencies:?},\"eigen_uncertainty_hz\":{eigen_errors:?},\"factor_peak_bytes\":{},\"factor_nnz_l\":{},\"window_hz\":[20,{}],\"inertia_count\":{}}}",
                    a.free_dofs.len(),
                    report.stats.factor_peak_bytes,
                    report.stats.factor_nnz_l,
                    FMAX / design.scale,
                    report.expected
                ),
                started,
            );
            rows.push(Rung {
                h,
                n_tets,
                frequencies,
                eigen_errors,
            });
            let rigid = if r == *TET10_RUNGS.last().unwrap() {
                rigid_projectors(&mesh, &nodes, &a)
            } else {
                Vec::new()
            };
            last = Some((mesh, report.modes, selected, rigid));
        }
        let (mesh, modes, selected, rigid_projectors) = last.unwrap();
        Ladder {
            design,
            rungs: rows,
            mesh,
            modes,
            selected,
            rigid_projectors,
        }
    })
}

fn uniform_tet10() -> &'static Ladder {
    UNIFORM_TET10.get_or_init(|| calculate_tet10_ladder(Design::PRISM, "A-uniform"))
}

/// Exact free-free Timoshenko characteristic equations, split into parity
/// about the midpoint. Dimensionless lambda = rho*A*omega²*L⁴/(E*I),
/// r=I/(A*L²), s=E*I/(kappa*G*A*L²). The coupled ODE gives
/// y²+lambda*(r+s)*y+r*s*lambda²-lambda=0, y=alpha²,-beta².
/// M=0 and V=0 at both ends give the determinants below. kappa=5/6
/// is the declared rectangular-section energy correction, not a fit.
fn beam_frequencies(shear: f64, rotary: f64) -> [f64; 3] {
    let characteristic = |q: f64, even: bool| {
        let lambda = q.powi(4);
        let sum = lambda * (rotary + shear);
        let disc = (sum * sum + 4.0 * (lambda - rotary * shear * lambda * lambda)).sqrt();
        let alpha = (2.0 * (lambda - rotary * shear * lambda * lambda) / (disc + sum)).sqrt();
        let beta = (0.5 * (disc + sum)).sqrt();
        let a = alpha * (beta * beta - rotary * lambda);
        let b = beta * (alpha * alpha + rotary * lambda);
        if even {
            a * det::sin(beta / 2.0) + b * det::cos(beta / 2.0) * det::tanh(alpha / 2.0)
        } else {
            a * det::cos(beta / 2.0) * det::tanh(alpha / 2.0) - b * det::sin(beta / 2.0)
        }
    };
    let mut roots = Vec::new();
    for even in [true, false] {
        let mut lo = 0.2;
        for j in 1..=1800 {
            let hi = 0.2 + j as f64 * 0.01;
            if characteristic(lo, even) * characteristic(hi, even) < 0.0 {
                let (mut a, mut b) = (lo, hi);
                for _ in 0..64 {
                    let mid = (a + b) / 2.0;
                    if characteristic(a, even) * characteristic(mid, even) <= 0.0 {
                        b = mid;
                    } else {
                        a = mid;
                    }
                }
                roots.push((a + b) / 2.0);
            }
            lo = hi;
        }
    }
    roots.sort_by(f64::total_cmp);
    assert!(roots.len() >= 3);
    core::array::from_fn(|i| {
        roots[i].powi(2) * (young() * T * T / (12.0 * RHO)).sqrt() / (TAU * L * L)
    })
}

fn beam_for(pack: &str) -> [f64; 3] {
    let mat = law(pack);
    let rotary = T * T / (12.0 * L * L);
    beam_frequencies(young() * rotary / ((5.0 / 6.0) * mat.g[2]), rotary)
}

struct Estimate {
    orders: [f64; 2],
    limit_hz: f64,
    uncertainty_hz: f64,
    asymptotic: bool,
}

fn estimate(ladder: &Ladder, mode: usize) -> Estimate {
    let f: Vec<_> = ladder.rungs.iter().map(|r| r.frequencies[mode]).collect();
    let differences = [f[0] - f[1], f[1] - f[2], f[2] - f[3]];
    let orders = core::array::from_fn(|i| {
        det::ln((differences[i] / differences[i + 1]).abs()) / det::ln(2.0)
    });
    // Only the final THREE rungs support the asymptotic claim. The coarse
    // diagnostic order is retained so P1 locking stays visible in the log.
    let asymptotic = differences.iter().all(|d| *d > 0.0)
        && orders[1].is_finite()
        && (1.7..=2.3).contains(&orders[1])
        && ladder.rungs[3].eigen_errors[mode] + ladder.rungs[2].eigen_errors[mode]
            < 0.1 * differences[2];
    let correction = differences[2] / 3.0;
    let eig = ladder.rungs[3].eigen_errors[mode] + ladder.rungs[2].eigen_errors[mode] / 3.0;
    Estimate {
        orders,
        limit_hz: f[3] - correction,
        // Conservative diagnostic Richardson allowance, not a certified bound.
        uncertainty_hz: 2.0 * correction.abs() + eig,
        asymptotic,
    }
}

fn h_pow(h: f64, p: f64) -> f64 {
    det::exp(p * det::ln(h))
}

/// Observed order from three rungs with arbitrary refinement ratios: the root
/// p of (f0-f1)/(f1-f2) = (h0^p-h1^p)/(h1^p-h2^p). The right side increases
/// with p for h0 > h1 > h2; outside the [0.25, 12] bracket there is no order.
fn observed_order(h: [f64; 3], f: [f64; 3]) -> f64 {
    let target = (f[0] - f[1]) / (f[1] - f[2]);
    let ratio = |p: f64| (h_pow(h[0], p) - h_pow(h[1], p)) / (h_pow(h[1], p) - h_pow(h[2], p));
    let (mut lo, mut hi) = (0.25, 12.0);
    if !(target.is_finite() && ratio(lo) <= target && target <= ratio(hi)) {
        return f64::NAN;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if ratio(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// TET10 counterpart of [`estimate`]: formal eigenfrequency order 2p = 4,
/// the canonical owner's admitted band [3.5, 4.3] (fs-solid tet10 benchmarks),
/// and Richardson at the formal order with the actual final h ratio.
fn tet10_estimate(rungs: &[Rung], mode: usize) -> Estimate {
    let f: Vec<_> = rungs.iter().map(|r| r.frequencies[mode]).collect();
    let h: Vec<_> = rungs.iter().map(|r| r.h).collect();
    let orders = [
        observed_order([h[0], h[1], h[2]], [f[0], f[1], f[2]]),
        observed_order([h[1], h[2], h[3]], [f[1], f[2], f[3]]),
    ];
    let last = f[2] - f[3];
    let weight = h_pow(h[3], 4.0) / (h_pow(h[2], 4.0) - h_pow(h[3], 4.0));
    let correction = last * weight;
    let [e2, e3] = [rungs[2].eigen_errors[mode], rungs[3].eigen_errors[mode]];
    let asymptotic = f.windows(2).all(|w| w[0] > w[1])
        && (3.5..=4.3).contains(&orders[1])
        && e2 + e3 < 0.1 * last;
    Estimate {
        orders,
        limit_hz: f[3] - correction,
        // Same diagnostic Richardson allowance as P1, not a certified bound.
        uncertainty_hz: 2.0 * correction.abs() + e3 + (e2 + e3) * weight,
        asymptotic,
    }
}

#[test]
fn uniform_prism_3d_ladder_converges_to_free_free_beam_theory() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p1 = uniform();
    let tet10 = uniform_tet10();
    let timoshenko = beam_for(HONDURAS);
    let eb = beam_frequencies(0.0, 0.0);
    for mode in 0..3 {
        let started = Instant::now();
        // The P1 ladder is reported against its formal order 2, never gated:
        // at 147456 tetrahedra it is still locking (DEF-08).
        let locked = estimate(p1, mode);
        row(
            "uniform-prism-P1-locking-diagnostic",
            KINDS[mode],
            if locked.asymptotic { "pass" } else { "refused" },
            &format!(
                "{{\"element\":\"P1\",\"observed_order\":{:?},\"formal_order\":2,\"extrapolated_hz\":{},\"oracle_hz\":{},\"route\":\"TET10:M1.3-W1a\"}}",
                locked.orders, locked.limit_hz, timoshenko[mode]
            ),
            started,
        );
        let est = tet10_estimate(&tet10.rungs, mode);
        let error = (est.limit_hz / timoshenko[mode] - 1.0).abs();
        row(
            "uniform-prism-vs-free-free-Timoshenko",
            KINDS[mode],
            if est.asymptotic && error <= BEAM_TOL {
                "pass"
            } else {
                "fail"
            },
            &format!(
                "{{\"element\":\"TET10\",\"rungs\":{TET10_RUNGS:?},\"f_hz\":{:?},\"observed_order\":{:?},\"formal_order\":4,\"order_band\":[3.5,4.3],\"extrapolated_hz\":{},\"oracle_hz\":{},\"euler_bernoulli_hz\":{},\"relative_error\":{error},\"tolerance\":{BEAM_TOL},\"numerical_uncertainty_hz\":{}}}",
                tet10
                    .rungs
                    .iter()
                    .map(|r| r.frequencies[mode])
                    .collect::<Vec<_>>(),
                est.orders,
                est.limit_hz,
                timoshenko[mode],
                eb[mode],
                est.uncertainty_hz
            ),
            started,
        );
        assert!(
            timoshenko[mode] < eb[mode],
            "shear/rotary inertia LOWER the bending branch; bead's 'above' is a sign typo"
        );
        assert!(
            est.asymptotic,
            "TET10 pre-asymptotic orders {:?}; no convergence claim",
            est.orders
        );
        assert!(
            error <= BEAM_TOL,
            "vertical {}: 3-D {} vs analytic Timoshenko {} (frozen 1%)",
            mode + 1,
            est.limit_hz,
            timoshenko[mode]
        );
    }
}

#[test]
fn timoshenko_oracle_has_euler_bernoulli_limit_and_live_shear_rotary_axes() {
    let started = Instant::now();
    let r = T * T / (12.0 * L * L);
    let s = young() * r / ((5.0 / 6.0) * law(HONDURAS).g[2]);
    let eb = beam_frequencies(0.0, 0.0);
    let shear = beam_frequencies(s, 0.0);
    let rotary = beam_frequencies(0.0, r);
    let both = beam_frequencies(s, r);
    let scale = (young() * T * T / (12.0 * RHO)).sqrt() / (TAU * L * L);
    for mode in 0..3 {
        let q = (eb[mode] / scale).sqrt();
        let cosh = (det::exp(q) + det::exp(-q)) / 2.0;
        assert!((det::cos(q) - 1.0 / cosh).abs() < 1e-12);
        assert!(shear[mode] < eb[mode] && rotary[mode] < eb[mode]);
        assert!(both[mode] < shear[mode].min(rotary[mode]));
    }
    row(
        "analytic-beam-oracle-controls",
        "shear-and-rotary",
        "pass",
        &format!(
            "{{\"euler_bernoulli_hz\":{eb:?},\"shear_only_hz\":{shear:?},\"rotary_only_hz\":{rotary:?},\"Timoshenko_hz\":{both:?},\"characteristic_residual_tolerance\":1e-12}}"
        ),
        started,
    );
}

#[test]
fn free_free_bar_has_six_rigid_modes_below_1_hz() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    with_cx(|cx| {
        let mesh = mesh([6, 1, 1], Design::PRISM);
        let a = assemble(&mesh, &material(HONDURAS), cx);
        let modes = eigh_gen_dense(
            &a.stiffness.to_dense(),
            &a.mass.to_dense(),
            a.free_dofs.len(),
        )
        .unwrap();
        assert_eq!(
            modes
                .iter()
                .filter(|m| m.lambda.abs().sqrt() / TAU < 1.0)
                .count(),
            6
        );
        assert!(hz(&modes[6]) > 100.0);
        row(
            "six-rigid-modes",
            "boundary-condition",
            "pass",
            "{\"observed\":6,\"oracle\":6,\"tolerance_hz\":1}",
            started,
        );
    });
}

#[test]
fn slice_window_matches_dense_oracle_on_coarse_rung() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    with_cx(|cx| {
        let mesh = mesh([6, 1, 1], Design::PRISM);
        let a = assemble(&mesh, &material(HONDURAS), cx);
        let dense = eigh_gen_dense(
            &a.stiffness.to_dense(),
            &a.mass.to_dense(),
            a.free_dofs.len(),
        )
        .unwrap();
        // Compare the first ten elastic modes. The six near-zero eigenvalues
        // are checked separately: relative error at zero is undefined.
        let high = 0.5 * (hz(&dense[15]) + hz(&dense[16]));
        let actual = slice(&a, 1.0, high);
        assert_eq!(actual.modes.len(), 10);
        for (i, (got, oracle)) in actual.modes.iter().zip(&dense[6..16]).enumerate() {
            let error = (got.lambda / oracle.lambda - 1.0).abs();
            assert!(error <= 1e-9, "elastic mode {i}: {error:e}");
        }
        row(
            "sparse-vs-dense-first-ten-elastic",
            "eigensolver",
            "pass",
            "{\"mode_count\":10,\"tolerance_relative_eigenvalue\":1e-9}",
            started,
        );
    });
}

#[test]
fn mode_window_cap_is_live() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    with_cx(|cx| {
        let mesh = mesh([6, 1, 1], Design::PRISM);
        let a = assemble(&mesh, &material(HONDURAS), cx);
        let dense = eigh_gen_dense(
            &a.stiffness.to_dense(),
            &a.mass.to_dense(),
            a.free_dofs.len(),
        )
        .unwrap();
        let lower = 0.5 * (hz(&dense[6]) + hz(&dense[7]));
        let upper = 0.5 * (hz(&dense[7]) + hz(&dense[8]));
        assert_eq!(slice(&a, 1.0, lower).expected, 1);
        assert_eq!(slice(&a, 1.0, upper).expected, 2);
        // SliceOptions has a Lanczos WORK cap, not a number-of-modes cap.
        // Both an exactly exhausted one-step budget and the additional mode
        // refuse, rather than publishing a shortened certified window.
        let limited = SliceOptions {
            max_lanczos: 1,
            ..options()
        };
        for high in [lower, upper] {
            assert!(matches!(
                slice_window(
                    &a.stiffness,
                    &a.mass,
                    ((TAU * 1.0).powi(2), (TAU * high).powi(2)),
                    &limited
                ),
                Err(fs_modal::ModalError::WindowUnresolved { .. })
            ));
        }
        row(
            "window-and-work-cap-live",
            "mode-window",
            "pass",
            "{\"window_mode_counts\":[1,2],\"max_lanczos\":1,\"refused_counts\":[1,2]}",
            started,
        );
    });
}

/// The design is solved on the locking-free TET10 owner at rung 3. On the
/// coarse P1 grid that solved it before, shear locking lifted the
/// fundamental, so the converged bar sounded about 330 cents under Db5.
const DESIGN_GRID: [usize; 3] = [72, 6, 3];

/// A design solved by an earlier run of the bisection below, as
/// `depth=<f64>` and `scale=<f64>` lines in the file named by
/// BAR_S1_DESIGN_CACHE. Never trusted unchecked: see `tune_design`.
fn cached_design() -> Option<(f64, f64)> {
    let path = std::env::var_os("BAR_S1_DESIGN_CACHE")?;
    let text = std::fs::read_to_string(path).expect("readable design cache");
    let value = |key: &str| -> f64 {
        text.lines()
            .find_map(|line| line.strip_prefix(key))
            .unwrap_or_else(|| panic!("design cache lacks {key}"))
            .trim()
            .parse()
            .expect("design cache number")
    };
    Some((value("depth="), value("scale=")))
}

fn tune_design() -> Design {
    with_cx(|cx| {
        let mat = material(HONDURAS);
        let evaluate = |depth: f64| {
            let design = Design { depth, scale: 1.0 };
            let mesh = mesh(DESIGN_GRID, design);
            let (_, _, a) = tet10_assemble(&mesh, design, &mat, cx);
            let report = slice(&a, 20.0, FMAX);
            let ids = classify(&mesh, &report.modes);
            (
                hz(&report.modes[ids[1]]) / hz(&report.modes[ids[0]]),
                hz(&report.modes[ids[0]]),
            )
        };
        if let Some((depth, scale)) = cached_design() {
            // Accepted only after ONE fresh TET10 solve reproduces the 1:3
            // ratio and the Db5 fundamental that fixed `scale`.
            let started = Instant::now();
            let (ratio, fundamental) = evaluate(depth);
            assert!(
                (ratio / 3.0 - 1.0).abs() < 1e-4,
                "cached design no longer gives 1:3: {ratio}"
            );
            assert!(
                (fundamental / ET_DB5_HZ / scale - 1.0).abs() < 1e-9,
                "cached scale no longer reproduces the Db5 fundamental: {fundamental}"
            );
            row(
                "synthetic-undercut-construction",
                "cut-depth",
                "pass",
                &format!(
                    "{{\"bar_id\":\"B-undercut\",\"depth_fraction\":{depth},\"uniform_scale\":{scale},\"design_cache\":\"reused; re-verified by one TET10 solve\",\"achieved_design_grid_ratio\":{ratio},\"design_grid\":{DESIGN_GRID:?},\"same_specimen\":false}}"
                ),
                started,
            );
            return Design { depth, scale };
        }
        let (mut lo, mut hi) = (0.0, 0.85);
        let left = evaluate(lo).0 - 3.0;
        let right = evaluate(hi).0 - 3.0;
        assert!(
            left * right < 0.0,
            "declared cut family must bracket 1:3: {left}, {right}"
        );
        for _ in 0..18 {
            cx.checkpoint().expect("cancel between construction solves");
            let mid = (lo + hi) / 2.0;
            if (evaluate(mid).0 - 3.0).signum() == left.signum() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let depth = (lo + hi) / 2.0;
        let (ratio, fundamental) = evaluate(depth);
        assert!((ratio / 3.0 - 1.0).abs() < 1e-4, "model-based design solve");
        // Uniform geometric scaling changes every eigenfrequency by 1/scale,
        // preserving ratios and orthotropic material axes exactly.
        let design = Design {
            depth,
            scale: fundamental / ET_DB5_HZ,
        };
        row(
            "synthetic-undercut-construction",
            "cut-depth",
            "pass",
            &format!(
                "{{\"bar_id\":\"B-undercut\",\"profile\":\"(1-((x/L-0.5)/0.3)^2)^2 on central 60 percent\",\"depth_fraction\":{depth},\"uniform_scale\":{},\"targeted_ratio\":3,\"achieved_design_grid_ratio\":{ratio},\"targeted_et_note\":\"Db5\",\"target_hz\":{ET_DB5_HZ},\"design_grid\":{DESIGN_GRID:?},\"design_element\":\"TET10\",\"target_is_not_validation\":true,\"same_specimen\":false}}",
                design.scale
            ),
            Instant::now(),
        );
        design
    })
}

fn undercut() -> &'static Ladder {
    UNDERCUT.get_or_init(|| calculate_tet10_ladder(tune_design(), "B-undercut"))
}

#[test]
fn undercut_bar_ladder_reports_modes_with_uncertainty() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ladder = undercut();
    let mut qualified = true;
    for (mode, kind) in KINDS.iter().enumerate() {
        let started = Instant::now();
        let est = tet10_estimate(&ladder.rungs, mode);
        let f = ladder.rungs.last().unwrap().frequencies[mode];
        let cents = 1200.0 * det::ln(1.0 + est.uncertainty_hz / f) / det::ln(2.0);
        let admitted = est.asymptotic && cents <= 1.0;
        if mode < 2 {
            qualified &= admitted;
        }
        row(
            "undercut-modal-uncertainty",
            kind,
            if admitted { "pass" } else { "refused" },
            &format!(
                "{{\"bar_id\":\"B-undercut\",\"element\":\"TET10\",\"f_hz\":{f},\"extrapolated_hz\":{},\"observed_order\":{:?},\"formal_order\":4,\"order_band\":[3.5,4.3],\"uncertainty_hz\":{},\"uncertainty_cents\":{cents},\"tolerance_cents\":1,\"uncertainty_kind\":\"Richardson estimate plus eigen residual; not certified\",\"asymptotic\":{},\"route\":\"{}\"}}",
                est.limit_hz,
                est.orders,
                est.uncertainty_hz,
                est.asymptotic,
                if admitted {
                    "TET10-qualified-numerical-band-only"
                } else {
                    "finer TET10 rung"
                }
            ),
            started,
        );
        assert!(est.uncertainty_hz.is_finite() && est.uncertainty_hz > 0.0);
        // A rejected one-cent band is explicitly allowed by DONE(b). It must
        // never be represented as a qualified render by the script/metadata.
        if !admitted {
            assert!(cents > 1.0 || !est.asymptotic);
        }
    }
    // The design target is reported against the extrapolated fundamental; it
    // is a construction target, never a validation.
    let fundamental = tet10_estimate(&ladder.rungs, 0).limit_hz;
    row(
        "undercut-band",
        "h",
        if qualified { "pass" } else { "refused" },
        &format!(
            "{{\"targeted_partials\":[1,2],\"ratio_target\":3,\"finest_ratio\":{},\"extrapolated_fundamental_hz\":{fundamental},\"target_hz\":{ET_DB5_HZ},\"fundamental_cents_vs_target\":{},\"route\":\"finer TET10 rung when refused\"}}",
            ladder.rungs[3].frequencies[1] / ladder.rungs[3].frequencies[0],
            1200.0 * det::ln(fundamental / ET_DB5_HZ) / det::ln(2.0)
        ),
        Instant::now(),
    );
}

#[test]
fn undercut_ratio_disclosed_in_fixture_metadata() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    assert_eq!(young(), 13.53e9);
    assert!(
        !ROSEWOOD.contains("\ter_over_el\t"),
        "if rosewood data land, replace this scenario policy explicitly"
    );
    // Bounds are the extrema of this predeclared correlated scenario SET.
    // They are not independent Cartesian parameter draws or species coverage.
    let properties = [
        "er_over_el",
        "et_over_el",
        "glr_over_el",
        "grt_over_el",
        "glt_over_el",
        "nu_lr",
        "nu_lt",
        "nu_rt",
    ];
    for property in properties {
        let values = [HONDURAS, AFRICAN, WALNUT].map(|pack| scalar(pack, property));
        let min = values.into_iter().fold(f64::INFINITY, f64::min);
        let max = values.into_iter().fold(f64::NEG_INFINITY, f64::max);
        assert!(min.is_finite() && min > 0.0 && max >= min);
        row(
            "transverse-material-scenario-envelope",
            property,
            "pass",
            &format!(
                "{{\"scenario_values\":{values:?},\"bounds\":[{min},{max}],\"source\":\"FPL-GTR-282 tables5-1,5-2: Honduras mahogany, African mahogany, black walnut\",\"rosewood_coverage_claim\":false,\"unit\":\"1\"}}"
            ),
            started,
        );
    }
    let beam = [HONDURAS, AFRICAN, WALNUT].map(beam_for);
    row(
        "material-uncertainty-not-random",
        "transverse-constants",
        "pass",
        &format!(
            "{{\"beam_hz_by_correlated_scenario\":{beam:?},\"nominal_scenario\":\"Honduras mahogany ratios applied to Indian rosewood E_L\",\"density_kg_m3\":{RHO},\"density_authority\":\"authored Estimate\",\"wood_loss\":\"unknown:M8-W2c\",\"receiver_m\":{RECEIVER:?},\"receiver_authority\":\"single declared observation prior; not measured Iowa microphone\",\"targeted_ratio\":3,\"same_specimen\":false}}"
        ),
        started,
    );
    for pack in [HONDURAS, AFRICAN, WALNUT] {
        material(pack);
    }
}

/// The six parametric boundary faces of the same Kuhn mesh. Each quad uses
/// its low/low--high/high diagonal. Orientation is checked using the fixed
/// face-normal component (also valid on the curved lower undercut face).
fn boundary(mesh: &Mesh) -> Vec<[usize; 3]> {
    let counts = mesh.counts;
    let index = |q: [usize; 3]| (q[0] * (counts[1] + 1) + q[1]) * (counts[2] + 1) + q[2];
    let mut faces = Vec::new();
    for axis in 0..3 {
        let other: Vec<_> = (0..3).filter(|&a| a != axis).collect();
        for high in [false, true] {
            for i in 0..counts[other[0]] {
                for j in 0..counts[other[1]] {
                    let mut q = [0; 3];
                    q[axis] = if high { counts[axis] } else { 0 };
                    q[other[0]] = i;
                    q[other[1]] = j;
                    let a = index(q);
                    q[other[0]] += 1;
                    let b = index(q);
                    q[other[1]] += 1;
                    let c = index(q);
                    q[other[0]] -= 1;
                    let d = index(q);
                    for mut face in [[a, b, c], [a, c, d]] {
                        let p = face.map(|v| mesh.nodes[v]);
                        let ab: [f64; 3] = core::array::from_fn(|k| p[1][k] - p[0][k]);
                        let ac: [f64; 3] = core::array::from_fn(|k| p[2][k] - p[0][k]);
                        let normal_component = ab[(axis + 1) % 3] * ac[(axis + 2) % 3]
                            - ab[(axis + 2) % 3] * ac[(axis + 1) % 3];
                        if (normal_component > 0.0) != high {
                            face.swap(1, 2);
                        }
                        faces.push(face);
                    }
                }
            }
        }
    }
    faces
}

/// Hold the finest structural field fixed while changing the BEM mesh.
fn surface_and_shapes(ladder: &Ladder, counts: [usize; 3]) -> (SpherePanels, Vec<Vec<f64>>) {
    let modes: Vec<&ModePair> = ladder.selected.iter().map(|&m| &ladder.modes[m]).collect();
    surface_for(ladder.design, &ladder.mesh, &modes, counts)
}

/// Evaluate a fixed TET10 mode in the same reference chart used by `mesh`.
/// The structured tetrahedra follow the chain of decreasing fractional
/// coordinates. Ties lie on a shared face, so either adjacent trace agrees.
fn trace_weights(
    fine: [usize; 3],
    u: [f64; 3],
    midpoints: &std::collections::BTreeMap<[usize; 2], usize>,
) -> Vec<(usize, f64)> {
    let index = |[i, j, k]: [usize; 3]| (i * (fine[1] + 1) + j) * (fine[2] + 1) + k;
    let x: [f64; 3] = core::array::from_fn(|a| u[a] * fine[a] as f64);
    let mut cell = core::array::from_fn(|a| (x[a] as usize).min(fine[a] - 1));
    let t: [f64; 3] = core::array::from_fn(|a| x[a] - cell[a] as f64);
    let mut axes = [0, 1, 2];
    axes.sort_by(|&a, &b| t[b].total_cmp(&t[a]));
    let [a, b, c] = axes.map(|i| t[i]);
    let (weights, _) = tet10_shapes([1.0 - a, a - b, b - c, c]);
    let mut nodes = [0; 10];
    nodes[0] = index(cell);
    for (j, axis) in axes.into_iter().enumerate() {
        cell[axis] += 1;
        nodes[j + 1] = index(cell);
    }
    for (e, [i, j]) in TET10_EDGES.into_iter().enumerate() {
        nodes[e + 4] = midpoints[&[nodes[i], nodes[j]]];
    }
    nodes
        .into_iter()
        .zip(weights)
        .filter(|&(_, w)| w != 0.0)
        .collect()
}

/// [`surface_and_shapes`] for any list of finest-rung modes.
fn surface_for(
    design: Design,
    finest: &Mesh,
    modes: &[&ModePair],
    counts: [usize; 3],
) -> (SpherePanels, Vec<Vec<f64>>) {
    let coarse = mesh(counts, design);
    let faces = boundary(&coarse);
    let vertices = (0..coarse.nodes.len())
        .map(|node| {
            let k = node % (counts[2] + 1);
            let j = node / (counts[2] + 1) % (counts[1] + 1);
            let i = node / ((counts[1] + 1) * (counts[2] + 1));
            [i, j, k]
        })
        .collect();
    trace_surface(
        design,
        finest,
        modes,
        counts,
        vertices,
        faces,
        &coarse.nodes,
    )
}

/// A staggered grid avoids the long cell diagonals of a rectangular
/// triangulation. The same row runs across each corner of the undercut.
/// Integer chart coordinates keep both symmetry planes and all seams exact.
fn band_surface(
    design: Design,
    finest: &Mesh,
    modes: &[&ModePair],
) -> (SpherePanels, Vec<Vec<f64>>) {
    const DEN: [usize; 3] = [168, 20, 10];
    let line = |r: usize, x| match r {
        0..=5 => [x, 10 + 2 * r, 0],
        6..=10 => [x, 20, 2 * (r - 5)],
        _ => [x, 20 - 2 * (r - 10), 10],
    };
    let mut quarter = Vec::new();
    for r in 0..15 {
        let plain = |i: usize| line(r + r % 2, 84 + 2 * i);
        let shifted = |i: usize| line(r + 1 - r % 2, (83 + 2 * i).clamp(84, 168));
        let mut add = |mut t: [[usize; 3]; 3]| {
            if r % 2 == 1 {
                t.swap(1, 2);
            }
            quarter.push(t);
        };
        for i in 0..42 {
            add([plain(i), shifted(i + 1), plain(i + 1)]);
        }
        for i in 0..=42 {
            add([plain(i), shifted(i), shifted(i + 1)]);
        }
    }
    // Each end cell is a four-triangle fan, keeping every edge short.
    for y in (10..20).step_by(2) {
        for z in (0..10).step_by(2) {
            let corners = [
                [168, y, z],
                [168, y + 2, z],
                [168, y + 2, z + 2],
                [168, y, z + 2],
            ];
            for i in 0..4 {
                quarter.push([[168, y + 1, z + 1], corners[i], corners[(i + 1) % 4]]);
            }
        }
    }
    let mut indices = std::collections::BTreeMap::new();
    let mut vertices = Vec::new();
    let mut nodes = Vec::new();
    let mut faces = Vec::new();
    for image in 0..4 {
        for t in &quarter {
            let mut face = t.map(|v| {
                let mut u = v;
                let mut p = design.point(core::array::from_fn(|a| v[a] as f64 / DEN[a] as f64));
                p[0] -= 0.5 * L * design.scale;
                for a in 0..2 {
                    if image & (1 << a) != 0 {
                        u[a] = DEN[a] - u[a];
                        p[a] = -p[a];
                    }
                }
                *indices.entry(u).or_insert_with(|| {
                    vertices.push(u);
                    nodes.push(p);
                    nodes.len() - 1
                })
            });
            if image == 1 || image == 2 {
                face.swap(1, 2);
            }
            faces.push(face);
        }
    }
    // Every directed edge has exactly one oppositely oriented neighbour.
    let mut edges = std::collections::BTreeSet::new();
    for &[a, b, c] in &faces {
        for edge in [(a, b), (b, c), (c, a)] {
            assert!(edges.insert(edge));
        }
    }
    assert!(edges.iter().all(|&(a, b)| edges.contains(&(b, a))));
    trace_surface(design, finest, modes, DEN, vertices, faces, &nodes)
}

#[test]
fn staggered_bar_resolves_the_band_and_preserves_quadratic_trace() {
    let design = Design {
        depth: 0.23,
        scale: 0.78,
    };
    let grid = mesh([12, 2, 1], design);
    let nodes = with_cx(|cx| {
        promote_p1_to_p2(&grid.nodes, &grid.tets, Some(&DesignSurface(design)), cx)
            .unwrap()
            .0
    });
    let field = |x: f64, y: f64| [x * x, x * y, 1.0 + y * y];
    let mode = ModePair {
        phi: nodes.iter().flat_map(|v| field(v[0], v[1])).collect(),
        lambda: 1.0,
        residual: 0.0,
        interval: (1.0, 1.0),
    };
    let (s, trace) = band_surface(design, &grid, &[&mode]);
    assert_eq!(s.centroids().len(), 5500);
    assert!(
        medium().sound_speed / (RECEIVER_BAND_HZ * s.resolution_length())
            >= fs_bem::helmholtz::MIN_PANELS_PER_WAVELENGTH
    );
    for ((t, normal), &actual) in s
        .triangles()
        .unwrap()
        .iter()
        .zip(s.normals())
        .zip(&trace[0])
    {
        let expected = t
            .iter()
            .map(|p| {
                let v = field(p[0] + 0.5 * L * design.scale, p[1]);
                (0..3).map(|i| v[i] * normal[i]).sum::<f64>()
            })
            .sum::<f64>()
            / 3.0;
        assert!((expected - actual).abs() < 1e-14);
    }
    let volume = s
        .centroids()
        .iter()
        .zip(s.normals())
        .zip(s.areas())
        .map(|((x, n), a)| x[0] * n[0] * a)
        .sum::<f64>();
    let exact = L * W * T * design.scale.powi(3) * (1.0 - 0.6 * 8.0 / 15.0 * design.depth);
    assert!((volume / exact - 1.0).abs() < 1e-3);
}

fn trace_surface(
    design: Design,
    finest: &Mesh,
    modes: &[&ModePair],
    counts: [usize; 3],
    vertices: Vec<[usize; 3]>,
    faces: Vec<[usize; 3]>,
    nodes: &[[f64; 3]],
) -> (SpherePanels, Vec<Vec<f64>>) {
    let surface =
        SpherePanels::from_triangles(faces.iter().map(|f| f.map(|v| nodes[v])).collect()).unwrap();
    let fine = finest.counts;
    let nested = fine.iter().zip(counts).all(|(a, b)| a % b == 0);
    let mut midpoints = std::collections::BTreeMap::new();
    if !nested {
        let (_, elements) = with_cx(|cx| {
            promote_p1_to_p2(
                &finest.nodes,
                &finest.tets,
                Some(&DesignSurface(design)),
                cx,
            )
            .expect("original TET10 connectivity")
        });
        for element in elements {
            for (e, [i, j]) in TET10_EDGES.into_iter().enumerate() {
                let mut edge = [element[i], element[j]];
                edge.sort_unstable();
                midpoints.insert(edge, element[e + 4]);
            }
        }
    }
    let map: Vec<_> = vertices
        .into_iter()
        .map(|[i, j, k]| {
            if nested {
                let v = ((i * fine[0] / counts[0]) * (fine[1] + 1) + j * fine[1] / counts[1])
                    * (fine[2] + 1)
                    + k * fine[2] / counts[2];
                vec![(v, 1.0)]
            } else {
                let u = core::array::from_fn(|a| [i, j, k][a] as f64 / counts[a] as f64);
                trace_weights(fine, u, &midpoints)
            }
        })
        .collect();
    let shapes = modes
        .iter()
        .map(|mode| {
            faces
                .iter()
                .zip(surface.normals())
                .map(|(face, normal)| {
                    face.iter()
                        .map(|&v| {
                            (0..3)
                                .map(|c| {
                                    map[v]
                                        .iter()
                                        .map(|&(n, w)| w * mode.phi[3 * n + c])
                                        .sum::<f64>()
                                        * normal[c]
                                })
                                .sum::<f64>()
                        })
                        .sum::<f64>()
                        / 3.0
                })
                .collect()
        })
        .collect();
    (surface, shapes)
}

struct RadiationLadder {
    pressures: [[C64; 5]; 3],
    panel_counts: [[usize; 3]; 5],
    refinements: [[usize; 3]; 5],
}

fn radiation() -> &'static RadiationLadder {
    RADIATION.get_or_init(|| {
        let ladder = undercut();
        let mut pressures = [[C64::ZERO; 5]; 3];
        let mut panel_counts = [[0; 3]; 5];
        let mut refinements = [[1, 2, 4]; 5];
        // Keep every admitted rung. Only when the first mesh fails acoustic
        // resolution, extend that mode to 6x (5472 panels). The next
        // doubling to 8x would exceed the dense operator's 8192-panel cap.
        for r in [1, 2, 4, 6] {
            if !refinements.iter().any(|rs| rs.contains(&r)) {
                continue;
            }
            let started = Instant::now();
            let (surface, shapes) = surface_and_shapes(ladder, [12 * r, 2 * r, r]);
            for mode in 0..5 {
                let Some(slot) = refinements[mode].iter().position(|&step| step == r) else {
                    continue;
                };
                let omega = TAU * ladder.rungs[3].frequencies[mode];
                // Unit generalized modal velocity, NOT displacement. H has
                // units Pa s/(m sqrt(kg)); physical exp(-iwt) velocity of a
                // unit displacement is -i*w*phi, and the corresponding
                // displacement transfer is therefore -i*w*H.
                let velocity: Vec<_> = shapes[mode].iter().map(|&phi| C64::from_re(phi)).collect();
                let result = fs_bem::helmholtz::with_dense_workers(4, || {
                    solve_radiation_batch(&surface, omega / medium().sound_speed,
                        medium(), &[velocity.as_slice()], Formulation::BurtonMiller)
                });
                let solved = match result {
                    Err(fs_bem::helmholtz::HelmholtzError::TooCoarse { panels_per_wavelength }) if r == 1 => {
                        row("Burton-Miller-modal-receiver", KINDS[mode], "refuse",
                            &format!("{{\"panel_count\":{},\"panels_per_wavelength\":{panels_per_wavelength}}}", surface.centroids().len()), started);
                        refinements[mode] = [2, 4, 6];
                        continue;
                    }
                    other => other.expect("resolved modal radiation"),
                };
                panel_counts[mode][slot] = surface.centroids().len();
                let p = &mut pressures[slot];
                p[mode] = exterior_pressure_at_points(&surface, &solved[0], medium(), &[RECEIVER]).unwrap()[0];
                assert!(p[mode].re.is_finite() && p[mode].im.is_finite());
                let displacement = p[mode] * C64::new(0.0, -omega);
                row("Burton-Miller-modal-receiver", KINDS[mode], "pass", &format!(
                    "{{\"bar_id\":\"B-undercut\",\"panel_count\":{},\"frequency_hz\":{},\"p_receiver_pa_per_unit_modal_velocity\":[{},{}],\"p_receiver_pa_per_unit_modal_displacement\":[{},{}],\"receiver_m\":{RECEIVER:?},\"formulation\":\"BurtonMiller\",\"panels_per_wavelength\":{}}}",
                    surface.centroids().len(), omega / TAU, p[mode].re, p[mode].im,
                    displacement.re, displacement.im, solved[0].panels_per_wavelength), started);
            }
        }
        assert!(panel_counts.iter().flatten().all(|&n| n > 0));
        RadiationLadder { pressures, panel_counts, refinements }
    })
}

/// .362: the bar's radiation follows the declared gas. On one common mesh, the
/// receiver pressure of each mode per unit modal velocity is rho-linear to
/// 1e-12 at equal c (0.7 atm), as the linear BEM requires at fixed k. CO2 and
/// 80/20 He-O2 move k as well; the bar is not compact (kL near 3 even for the
/// first mode), so their receiver levels are printed, not ordered. The
/// shipped record still gives Medium::air() bit for bit, so the existing
/// renders are unchanged.
#[test]
fn bar_radiation_follows_the_declared_gas() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    let air = Medium::air();
    assert_eq!(
        (medium().density.to_bits(), medium().sound_speed.to_bits()),
        (air.density.to_bits(), air.sound_speed.to_bits())
    );
    let ladder = undercut();
    // The shortest wavelength is vertical-3 in CO2. Restrict the original
    // 96 × 8 × 4 vertices by strides 3, 2, 2 so even the longest triangle
    // edge resolves that wavelength. Use identical panels for every gas.
    let (surface, shapes) = surface_and_shapes(ladder, [32, 4, 2]);
    let gases = [
        ("reference", *ambient()),
        ("0.7 atm", gas_record("293.15 70927.5 0")),
        ("CO2", gas_record("mixture 293.15 101325 mole 1 CO2 1")),
        (
            "He-O2",
            gas_record("mixture 293.15 101325 mole 2 He 0.8 O2 0.2"),
        ),
    ];
    let mut receiver = Vec::new();
    for (_, gas) in &gases {
        let medium = Medium::from(gas);
        let p: Vec<C64> = (0..5)
            .map(|mode| {
                let omega = TAU * ladder.rungs[3].frequencies[mode];
                let velocity: Vec<_> = shapes[mode].iter().map(|&phi| C64::from_re(phi)).collect();
                let solved = solve_radiation_batch(
                    &surface,
                    omega / medium.sound_speed,
                    medium,
                    &[velocity.as_slice()],
                    Formulation::BurtonMiller,
                )
                .unwrap();
                exterior_pressure_at_points(&surface, &solved[0], medium, &[RECEIVER]).unwrap()[0]
            })
            .collect();
        receiver.push(p);
    }
    let ratio = gases[1].1.density / gases[0].1.density;
    assert_eq!(gases[1].1.sound_speed, gases[0].1.sound_speed);
    for mode in 0..5 {
        let (p, thin) = (receiver[0][mode], receiver[1][mode]);
        assert!(
            (thin - p.scale(ratio)).abs() <= 1e-12 * p.abs(),
            "{}: {p:?} {thin:?}",
            KINDS[mode]
        );
        row(
            "gas-follows-record",
            KINDS[mode],
            "pass",
            &format!(
                "{{\"panel_count\":{},\"p_receiver_abs\":{{\"reference\":{},\"0.7 atm\":{},\"CO2\":{},\"He-O2\":{}}},\"rho\":[{},{},{},{}],\"c\":[{},{},{},{}],\"time_of_flight_s\":{}}}",
                surface.centroids().len(),
                p.abs(),
                thin.abs(),
                receiver[2][mode].abs(),
                receiver[3][mode].abs(),
                gases[0].1.density,
                gases[1].1.density,
                gases[2].1.density,
                gases[3].1.density,
                gases[0].1.sound_speed,
                gases[1].1.sound_speed,
                gases[2].1.sound_speed,
                gases[3].1.sound_speed,
                (RECEIVER[0].powi(2) + RECEIVER[1].powi(2) + RECEIVER[2].powi(2)).sqrt()
                    / medium().sound_speed
            ),
            started,
        );
    }
}

#[test]
fn bem_panel_ladder_converges_modal_radiated_pressure() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let radiation = radiation();
    let finest = radiation.pressures.last().unwrap();
    let dominant = finest.iter().map(|p| p.abs()).fold(0.0, f64::max);
    for (mode, kind) in KINDS.iter().enumerate() {
        let started = Instant::now();
        let p: Vec<_> = radiation.pressures.iter().map(|r| r[mode]).collect();
        let differences: Vec<f64> = p.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let [d0, d1] = [differences[0], differences[1]];
        let r = radiation.refinements[mode];
        assert!(
            d0.is_finite() && d1.is_finite() && d0 > d1 && d1 > 0.0,
            "{kind} complex receiver pressure must converge: {p:?}; differences {differences:?}"
        );
        // Complex differences retain phase. For unequal spacings invert
        // |P0-P1|/|P1-P2| = (h0^p-h1^p)/(h1^p-h2^p) with h proportional to 1/r.
        let (order, uncertainty) = if r == [1, 2, 4] {
            (det::ln(d0 / d1) / det::ln(2.0), d1 / (d0 / d1 - 1.0))
        } else {
            let h = r.map(|n| 1.0 / n as f64);
            let order = observed_order(h, [d0, 0.0, -d1]);
            assert!(
                order.is_finite(),
                "{kind} has no observed order on {r:?}: {differences:?}"
            );
            (order, d1 / (h_pow(h[1] / h[2], order) - 1.0))
        };
        let bound = finest[mode].abs() + uncertainty;
        // A mode that is not resolved to 10% of itself may still be claimed
        // as a near-null radiator, only if its whole bound |p| + u lies under
        // the near-null threshold; the same 10% band then applies to that
        // threshold scale. A resolved mode is never downgraded to a bound.
        let resolved = uncertainty <= 0.1 * finest[mode].abs();
        let near_null = !resolved && bound <= NEAR_NULL_FRACTION * dominant;
        let (scale, claim) = if near_null {
            (
                NEAR_NULL_FRACTION * dominant,
                "near-null radiator: bounded, not resolved",
            )
        } else {
            (finest[mode].abs(), "resolved")
        };
        let relative = uncertainty / scale;
        row(
            "panel-pressure-convergence",
            kind,
            if relative <= 0.1 { "pass" } else { "fail" },
            &format!(
                "{{\"panel_counts\":{:?},\"differences_pa_per_unit_modal_velocity\":{differences:?},\"observed_order\":{order},\"uncertainty_pa_per_unit_modal_velocity\":{uncertainty},\"claim\":\"{claim}\",\"gate_scale_pa_per_unit_modal_velocity\":{scale},\"dominant_pa_per_unit_modal_velocity\":{dominant},\"near_null_fraction\":{NEAR_NULL_FRACTION},\"bound_pa_per_unit_modal_velocity\":{bound},\"relative_uncertainty\":{relative},\"tolerance_relative\":0.1,\"uncertainty_kind\":\"three-rung Richardson estimate; phase retained\"}}",
                radiation.panel_counts[mode]
            ),
            started,
        );
        assert!(
            relative <= 0.1,
            "{kind} ({claim}) receiver uncertainty {relative} of {scale}; refine panels, do not loosen"
        );
    }
}

/// Ideal elastic silicone head. Johnston et al., JMM24(2014)035017,
/// doi:10.1088/0960-1317/24/3/035017, table1: 25C-cured Sylgard184
/// E=1.32 +/-0.07 MPa (reported spread, not a confidence interval).
/// https://researchprofiles.herts.ac.uk/files/13511316/906746.pdf
/// nu=0.49 in the DECLARED [0.45,0.499] near-incompressible design
/// interval; the paper does not measure nu. Radius, mass, speed are authored
/// fixture inputs, not an Iowa mallet identification. Rate loss is unknown.
const HEAD_E: f64 = 1.32e6;
const HEAD_NU: f64 = 0.49;
const HEAD_R: f64 = 0.008;
const HEAD_MASS: f64 = 0.002;
const STROKE: f64 = 0.10;

fn hertz_interface() -> fs_tribo::InterfaceSystemRef {
    fs_tribo::InterfaceSystemRef::new(
        "bar-s1:ideal-silicone-head/target",
        "first-strike",
        "Johnston2014:table1-E; declared nu interval; elastic-only diagnostic",
        fs_tribo::InputAuthority::Estimated,
        fs_tribo::InterfaceMedium::Dry,
    )
    .unwrap()
}

fn hertz_law(e: f64, nu: f64) -> fs_tribo::HertzSpherePlane {
    fs_tribo::HertzSpherePlane {
        effective_radius: HEAD_R,
        reduced_modulus: e / (1.0 - nu * nu),
    }
}

fn head_modulus_relative_uncertainty() -> f64 {
    let nominal = hertz_law(HEAD_E, HEAD_NU).reduced_modulus;
    [1.25e6, 1.39e6]
        .into_iter()
        .flat_map(|e| {
            [0.45, 0.499].map(move |nu| (hertz_law(e, nu).reduced_modulus / nominal - 1.0).abs())
        })
        .fold(0.0, f64::max)
}

fn force(
    law: fs_tribo::HertzSpherePlane,
    interface: &fs_tribo::InterfaceSystemRef,
    indentation: f64,
) -> f64 {
    law.response(interface, indentation.max(0.0))
        .expect("material-derived Hertz force")
        .normal_force_n
}

fn closed_contact_time(law: fs_tribo::HertzSpherePlane) -> (f64, f64) {
    let delta = det::pow(
        15.0 * HEAD_MASS * STROKE * STROKE / (16.0 * law.reduced_modulus * HEAD_R.sqrt()),
        0.4,
    );
    (2.94 * delta / STROKE, delta)
}

/// Independent time integration of the existing force owner. The oracle
/// only selects the work grid; it never supplies a force or a trajectory.
fn rigid_impact(law: fs_tribo::HertzSpherePlane, steps: usize) -> (f64, f64) {
    let interface = hertz_interface();
    let (oracle, _) = closed_contact_time(law);
    let h = oracle / steps as f64;
    let (mut x, mut v) = (0.0, STROKE);
    let mut f = force(law, &interface, x);
    for step in 0..2 * steps {
        let old = x;
        v -= 0.5 * h * f / HEAD_MASS;
        x += h * v;
        f = force(law, &interface, x);
        v -= 0.5 * h * f / HEAD_MASS;
        if x <= 0.0 && step > 0 {
            let tc = h * (step as f64 + old / (old - x));
            return (tc, (v * v / (STROKE * STROKE) - 1.0).abs());
        }
    }
    panic!("Hertz impact failed to separate within its declared work cap");
}

#[test]
fn material_hertz_mallet_contact_time_matches_closed_form() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use fs_contact::normal_patch::*;
    let started = Instant::now();
    let law = hertz_law(HEAD_E, HEAD_NU);
    let (oracle, delta) = closed_contact_time(law);
    let request = NormalPatchRequest {
        identity: NormalPatchIdentity {
            model_id: "bar-s1-Hertz".into(),
            source_id: "Johnston2014:table1; authored ideal head".into(),
            state_id: "elastic-only".into(),
        },
        interface: hertz_interface(),
        law: NormalPatchLaw::HertzSpherePlane {
            effective_radius_m: HEAD_R,
            reduced_modulus_pa: law.reduced_modulus,
        },
        geometry: NormalPatchGeometry::SpherePlane,
        indentation_m: delta,
        indentation_rate_m_per_s: 0.0,
        step_s: oracle / 2048.0,
        line_load_n_per_m: 0.0,
        applicability: ApplicabilityInput {
            half_space_depth_m: 1.0,
            layer_thickness_m: 1.0,
            yield_strength_pa: 3.0e6,
            characteristic_rate_m_per_s: STROKE,
            temperature_k: 293.15,
            adhesion_energy_j_per_m2: 0.0,
        },
        limits: ApplicabilityLimits {
            max_patch_to_radius: 0.2,
            max_strain: 0.2,
            max_patch_to_depth: 0.1,
            max_patch_to_layer: 0.1,
            max_pressure_to_yield: 0.1,
            max_rate_ratio: 1.0,
            min_temperature_k: 290.0,
            max_temperature_k: 300.0,
        },
        uncertainty: InputUncertainty {
            radius_relative: 0.0,
            modulus_relative: head_modulus_relative_uncertainty(),
            load_relative: 0.0,
        },
    };
    // The applicability numbers describe this ideal rigid-target exercise,
    // not a claim of a measured yield surface or an actual bar contact patch.
    let NormalPatchReceipt::Point(receipt) = request.evaluate().unwrap() else {
        panic!("point law")
    };
    let reference_force = force(law, &hertz_interface(), delta);
    assert!((receipt.normal_force_n / reference_force - 1.0).abs() < 1e-12);
    for steps in [512, 1024, 2048] {
        let (actual, energy_error) = rigid_impact(law, steps);
        let relative = (actual / oracle - 1.0).abs();
        row(
            "Hertz-rigid-target-contact-time",
            "time-step",
            if relative <= 0.01 { "pass" } else { "fail" },
            &format!(
                "{{\"steps_per_contact\":{steps},\"contact_time_s\":{actual},\"oracle_s\":{oracle},\"delta_max_m\":{delta},\"relative_error\":{relative},\"tolerance\":0.01,\"rebound_energy_relative_error\":{energy_error},\"E_pa\":{HEAD_E},\"E_reported_spread_pa\":70000,\"nu\":{HEAD_NU},\"nu_declared_bounds\":[0.45,0.499],\"radius_m\":{HEAD_R},\"mass_kg\":{HEAD_MASS},\"stroke_m_s\":{STROKE},\"stroke_authority\":\"declared\"}}"
            ),
            started,
        );
        assert!(
            relative <= 0.01,
            "frozen 1% Hertz contact-time gate: {relative}"
        );
        assert!(energy_error < 2e-5, "elastic rebound energy {energy_error}");
    }
    // Retain epistemic input envelope, separate from numerical error.
    let times: Vec<_> = [1.25e6, 1.39e6]
        .into_iter()
        .flat_map(|e| [0.45, 0.499].map(move |nu| closed_contact_time(hertz_law(e, nu)).0))
        .collect();
    row(
        "Hertz-input-envelope",
        "material",
        "pass",
        &format!(
            "{{\"contact_time_s_scenarios\":{times:?},\"source\":\"Johnston et al 2014 doi:10.1088/0960-1317/24/3/035017 table1\",\"elastic_idealization\":true,\"viscoelastic_loss\":\"unknown\"}}"
        ),
        started,
    );
}

fn projector(ladder: &Ladder) -> Vec<f64> {
    // Fixed maker/player station, exactly a grid node on every rung.
    let node = strike_node(&ladder.mesh);
    ladder
        .selected
        .iter()
        .map(|&m| -ladder.modes[m].phi[3 * node + 2])
        .collect()
}

/// SPD comparison floor: lambda_min(C) >= 1/||S||_infinity for symmetric
/// compliance S in the work-conjugate Mandel basis. An isotropic comparison
/// half-space with C=floor*I has nu=0, E=floor. Variational monotonicity then
/// bounds local half-space compliance by 1/floor. This is NOT a proof about
/// finite-body truncation, head viscoelasticity, or the actual Iowa contact.
fn local_wood_compliance_ratio() -> f64 {
    let mut ratio: f64 = 0.0;
    let head_max = hertz_law(1.39e6, 0.499).reduced_modulus;
    for pack in [HONDURAS, AFRICAN, WALNUT] {
        let m = law(pack);
        let [a, b, c] = m.e;
        let [ab, ac, bc] = m.nu;
        let norm = [
            (1.0 + ab.abs() + ac.abs()) / a,
            (1.0 + bc.abs()) / b + ab.abs() / a,
            1.0 / c + ac.abs() / a + bc.abs() / b,
            1.0 / (2.0 * m.g[0]),
            1.0 / (2.0 * m.g[1]),
            1.0 / (2.0 * m.g[2]),
        ]
        .into_iter()
        .fold(0.0, f64::max);
        ratio = ratio.max(head_max * norm);
    }
    ratio
}

fn render(
    ladder: &Ladder,
    transfer: [C64; 5],
    substeps: u32,
    local_compliance_ratio: f64,
) -> (Vec<f64>, f64) {
    render_with(ladder, transfer, substeps, local_compliance_ratio, false)
}

/// `rosewood_loss` selects the measured rosewood-bar decay law for the five
/// elastic modes; `false` is the explicit lossless scenario.
fn render_with(
    ladder: &Ladder,
    transfer: [C64; 5],
    substeps: u32,
    local_compliance_ratio: f64,
    rosewood_loss: bool,
) -> (Vec<f64>, f64) {
    let mut law = hertz_law(HEAD_E, HEAD_NU);
    law.reduced_modulus /= 1.0 + local_compliance_ratio;
    let interface = hertz_interface();
    let silicone = |overlap: f64| force(law, &interface, overlap);
    let stroke = Stroke {
        mass: HEAD_MASS,
        speed: STROKE,
        force: &silicone,
    };
    let (samples, contact_time, _) =
        render_stroke(ladder, transfer, substeps, rosewood_loss, &stroke);
    (samples, contact_time)
}

/// The audible reference ceilings except the displacement one. The bar has no
/// supports, so after a hard stroke its six free coordinates drift without
/// bound over a six-second render (about 0.2 m sqrt(kg)/s after 2.1 m/s). The
/// drift does not radiate (rigid transfers are zero) and the contact has ended.
fn strike_budget() -> ModalAcousticTimeBudget {
    ModalAcousticTimeBudget {
        maximum_abs_displacement_m_sqrt_kg: 100.0,
        ..ModalAcousticTimeBudget::audible_reference()
    }
}

/// One strike: the head's equivalent mass, its approach speed, and the normal
/// contact force as a function of head-bar overlap (zero when apart).
struct Stroke<'a> {
    mass: f64,
    speed: f64,
    force: &'a dyn Fn(f64) -> f64,
}

/// The strike shared by every head: point-mass head, contact at the strike
/// node, five elastic modes plus the six rigid ones. Returns the pressure
/// history, the first separation time and the peak contact force.
fn render_stroke(
    ladder: &Ladder,
    transfer: [C64; 5],
    substeps: u32,
    rosewood_loss: bool,
    stroke: &Stroke<'_>,
) -> (Vec<f64>, f64, f64) {
    let mut modes: Vec<_> = (0..5)
        .map(|mode| ModalAcousticMode {
            angular_frequency_rad_s: TAU * ladder.rungs[3].frequencies[mode],
            // Lossless unless the caller selects the sourced rosewood law; head
            // loss stays UNKNOWN either way. Do not promote the zero to measured
            // damping or qualified decay.
            damping_ratio: if rosewood_loss {
                modal_damping_ratio(ladder.rungs[3].frequencies[mode])
            } else {
                0.0
            },
            pressure_per_modal_velocity: transfer[mode],
        })
        .collect();
    modes.extend(ladder.rigid_projectors.iter().map(|_| ModalAcousticMode {
        angular_frequency_rad_s: 0.0,
        damping_ratio: 0.0,
        pressure_per_modal_velocity: C64::ZERO,
    }));
    let mut body = ModalAcousticTimeModel::try_new_with_free_coordinates(
        RATE * substeps,
        modes,
        strike_budget(),
    )
    .unwrap();
    let mut phi = projector(ladder);
    phi.extend_from_slice(&ladder.rigid_projectors);
    let mut workspace = ModalAcousticWorkspace::new(&body);
    let mut forces = vec![0.0; phi.len()];
    let h = 1.0 / f64::from(RATE * substeps);
    let (mut position, mut speed) = (0.0, stroke.speed);
    let mut detached = false;
    let mut contact_time = 0.0;
    let mut peak_force: f64 = 0.0;
    let mut samples = Vec::with_capacity(6 * RATE as usize);
    for sample in 0..6 * RATE as usize {
        let mut pressure = 0.0;
        for substep in 0..substeps {
            let displacement: f64 = body
                .states()
                .iter()
                .zip(&phi)
                .map(|(s, p)| s.displacement_m_sqrt_kg * p)
                .sum();
            let overlap = position - displacement;
            if !detached && overlap < 0.0 && speed < 0.0 {
                detached = true;
                contact_time = (sample as f64 * f64::from(substeps) + f64::from(substep)) * h;
            }
            let load = if detached {
                0.0
            } else {
                (stroke.force)(overlap)
            };
            peak_force = peak_force.max(load);
            for (f, p) in forces.iter_mut().zip(&phi) {
                *f = p * load;
            }
            let frame = body
                .step_into(&forces, &mut workspace)
                .expect("material strike on 3-D modes");
            pressure = frame.observer_pressure_pa;
            speed -= h * load / stroke.mass;
            position += h * speed;
        }
        samples.push(pressure);
    }
    assert!(detached && contact_time > 0.0);
    (samples, contact_time, peak_force)
}

fn artifact_dir() -> Option<PathBuf> {
    std::env::var_os("BAR_S1_OUT_DIR").map(PathBuf::from)
}

fn write_artifacts(
    out: &Path,
    ladder: &Ladder,
    transfer: [C64; 5],
    signal: &[f64],
    contact_time: f64,
) {
    std::fs::create_dir_all(out).unwrap();
    // A fixed physical pressure scale, never inferred from the signal peak.
    let (wav, clipped) = fs_couple::pcm_wav::encode_pcm16_wav(signal, RATE, FULL_SCALE_PA).unwrap();
    assert_eq!(
        clipped, 0,
        "increase declared physical range explicitly if needed"
    );
    assert!(
        wav[44..].iter().any(|b| *b != 0),
        "pressure must survive fixed-scale PCM quantization"
    );
    let hash = fs_blake3::hash_domain("org.frankensim.music-render.wav.v1", &wav).to_hex();
    std::fs::write(out.join("bar-s1-after.wav"), wav).unwrap();
    // The bare near-null radiator is quiet: report how many PCM16 steps the
    // signal spans, and keep the same pressure history at float32 precision.
    let lsb = FULL_SCALE_PA / f64::from(i16::MAX);
    let rms = (signal.iter().map(|p| p * p).sum::<f64>() / signal.len() as f64).sqrt();
    let peak = signal.iter().fold(0.0_f64, |m, p| m.max(p.abs()));
    println!(
        "{{\"suite\":\"bar-s1-resolution\",\"pcm16_lsb_pa\":{lsb},\"rms_pa\":{rms},\"peak_pa\":{peak},\"rms_lsb\":{},\"peak_lsb\":{}}}",
        rms / lsb,
        peak / lsb
    );
    let f32_wav = fs_couple::pcm_wav::high_resolution::encode_pressure_wav(
        signal,
        RATE,
        1,
        FULL_SCALE_PA,
        fs_couple::pcm_wav::high_resolution::Encoding::Float32,
    )
    .unwrap();
    std::fs::write(out.join("bar-s1-after-f32.wav"), f32_wav).unwrap();
    let finest = &ladder.rungs[3];
    let est = tet10_estimate(&ladder.rungs, 0);
    let p: Vec<_> = transfer.iter().map(|p| [p.re, p.im]).collect();
    let band = (0..2).all(|mode| {
        let e = tet10_estimate(&ladder.rungs, mode);
        e.asymptotic
            && 1200.0 * det::ln(1.0 + e.uncertainty_hz / finest.frequencies[mode]) / det::ln(2.0)
                <= 1.0
    });
    let metadata = format!(
        "{{\"bar_id\":\"B-undercut\",\"rung_h_m\":{},\"n_tets\":{},\"f_modes_hz\":{:?},\"observed_order\":{:?},\"panel_count\":{},\"panel_counts_by_mode\":{:?},\"p_receiver_pa\":{p:?},\"contact_time_s\":{contact_time},\"wav_blake3\":\"{hash}\",\"sample_rate_hz\":{RATE},\"full_scale_pa\":{FULL_SCALE_PA},\"clipped_samples\":0,\"rigid_contact_coordinates\":6,\"direct_rigid_acceleration_radiation\":\"not modelled\",\"grader_json_path\":\"data/instruments/grades/bars/bar-s1-after.json\",\"before_db\":28.4,\"after_db\":null,\"targeted_ratio\":3,\"targeted_et_note\":\"Db5\",\"cut_depth_fraction\":{},\"uniform_geometry_scale\":{},\"same_specimen\":false,\"element\":\"TET10\",\"numerical_one_cent_band\":{},\"band_refusal_route\":\"finer TET10 rung\",\"wood_loss\":\"unknown:M8-W2c\",\"decay_prediction\":\"unknown\",\"radiation_feedback\":false,\"supports\":false,\"resonator\":false,\"mallet\":\"ideal elastic silicone sphere; no shaft; unknown rate loss\",\"material_scenario\":\"Indian rosewood E_L with bounded correlated hardwood transverse-ratio scenarios\",\"receiver_m\":{RECEIVER:?},\"observer\":\"narrow-band modal transfer at five retained elastic poles\",\"acceptance\":false}}\n",
        finest.h,
        finest.n_tets,
        finest.frequencies,
        est.orders,
        radiation().panel_counts.iter().map(|n| n[2]).max().unwrap(),
        radiation().panel_counts.map(|n| n[2]),
        ladder.design.depth,
        ladder.design.scale,
        band
    );
    std::fs::write(out.join("bar-s1-render.json"), metadata).unwrap();
}

#[test]
fn bar_s1_material_strike_radiated_render_replays_and_time_axis_is_live() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    let ladder = undercut();
    let transfer = *radiation().pressures.last().unwrap();
    // Typed here: inferred from its use below, it overflows the trait search
    // on macOS, where objc2's `Retained` also implements `IntoIterator`.
    let mut last: Option<(f64, Vec<f64>)> = None;
    let mut differences = Vec::new();
    for substeps in SUBSTEPS {
        let (signal, contact) = render(ladder, transfer, substeps, 0.0);
        if let Some((_, previous)) = &last {
            let energy: f64 = signal.iter().map(|p| p * p).sum();
            let error: f64 = signal
                .iter()
                .zip(previous)
                .map(|(a, b): (&f64, &f64)| (a - b).powi(2))
                .sum();
            let relative = (error / energy).sqrt();
            assert!(
                relative.is_finite() && relative > 0.0,
                "time axis must be live"
            );
            differences.push(relative);
        }
        row(
            "coupled-mallet-modal-pressure-render",
            "time-substep",
            "pass",
            &format!(
                "{{\"substeps\":{substeps},\"samples\":{},\"contact_time_s\":{contact},\"decay\":\"unknown; lossless diagnostic scenario\",\"acceptance\":false}}",
                signal.len()
            ),
            started,
        );
        last = Some((contact, signal));
    }
    let orders: Vec<f64> = differences
        .windows(2)
        .map(|d| det::ln(d[0] / d[1]) / det::ln(2.0))
        .collect();
    let finest_order = *orders.last().unwrap();
    assert!(
        differences.windows(2).all(|d| d[1] < d[0])
            && *differences.last().unwrap() < 0.01
            && (0.7..=1.3).contains(&finest_order),
        "strike time ladder needs refinement: {differences:?}, orders {orders:?} vs formal 1"
    );
    let (contact, signal) = last.unwrap();
    let finest = *SUBSTEPS.last().unwrap();
    let (replay, replay_contact) = render(ladder, transfer, finest, 0.0);
    assert_eq!(contact.to_bits(), replay_contact.to_bits());
    assert!(
        signal
            .iter()
            .zip(&replay)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "same-host exact replay"
    );
    assert!(
        signal.iter().any(|v| v.abs() > 1e-7),
        "radiation is an actual pressure observation"
    );
    let local_ratio = local_wood_compliance_ratio();
    assert!(
        local_ratio < 0.01,
        "local half-space rigidity needs a finer contact model"
    );
    let change = |other: &[f64]| {
        (signal
            .iter()
            .zip(other)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / signal.iter().map(|p| p * p).sum::<f64>())
        .sqrt()
    };
    let (softest, _) = render(ladder, transfer, finest, local_ratio);
    let contact_material_effect = change(&softest);
    // The rigid-wood idealization is admitted only while its bound stays an
    // order of magnitude under the receiver change that the DECLARED head
    // input envelope (Johnston E spread x nu interval) already carries. An
    // absolute waveform band would demand more of this omission than of the
    // inputs: the lossless six-second receiver is phase-sensitive at 2.6 kHz.
    let nominal = hertz_law(HEAD_E, HEAD_NU).reduced_modulus;
    let head_envelope_effects = [(1.25e6, 0.45), (1.39e6, 0.499)].map(|(e, nu)| {
        let softening = nominal / hertz_law(e, nu).reduced_modulus - 1.0;
        change(&render(ladder, transfer, finest, softening).0)
    });
    let envelope = head_envelope_effects[0].min(head_envelope_effects[1]);
    let dominance = contact_material_effect / envelope;
    // Liveness: ten times the compliance bound must fail the same gate.
    let planted = change(&render(ladder, transfer, finest, 10.0 * local_ratio).0) / envelope;
    assert!(planted > 0.1, "compliance gate is not live: {planted}");
    let verdict = if dominance <= 0.1 { "pass" } else { "fail" };
    row(
        "local-contact-compliance-endpoint",
        "material",
        verdict,
        &format!(
            "{{\"local_half_space_compliance_ratio_bound\":{local_ratio},\"receiver_relative_l2_endpoint_change\":{contact_material_effect},\"head_envelope_receiver_relative_l2_changes\":{head_envelope_effects:?},\"omission_to_input_envelope_ratio\":{dominance},\"tolerance_ratio\":0.1,\"planted_10x_ratio\":{planted},\"finite_body_contact_qualified\":false}}"
        ),
        started,
    );
    assert!(
        dominance <= 0.1,
        "finite-head/wood compliance endpoint needs a fuller contact model: {dominance}"
    );
    if let Some(out) = artifact_dir() {
        write_artifacts(&out, ladder, transfer, &signal, contact);
    }
    row(
        "render-replay-and-time-convergence",
        "time",
        "pass",
        &format!(
            "{{\"substeps\":{SUBSTEPS:?},\"relative_l2_differences\":{differences:?},\"observed_orders\":{orders:?},\"formal_order\":1,\"order_band\":[0.7,1.3],\"tolerance_relative_l2\":0.01,\"replay_bits_equal\":true,\"contact_time_s\":{contact},\"acceptance\":false}}"
        ),
        started,
    );
}

/// Same strike, same radiation, but the five elastic modes decay by the
/// measured rosewood law. Float32 output only: the bar radiates at a few LSB of
/// the fixed PCM16 scale used by the lossless render.
#[test]
fn bar_s1_rosewood_loss_scenario_render_replays_and_decays() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    let ladder = undercut();
    let transfer = *radiation().pressures.last().unwrap();
    // The damped note puts more weight on the attack. Resolve its timing
    // independently of the six-second lossless comparison.
    let substeps = [8, 16, 32, 64];
    let mut differences = Vec::new();
    let (mut signal, mut contact) = render_with(ladder, transfer, substeps[0], 0.0, true);
    for &steps in &substeps[1..] {
        let (next, time) = render_with(ladder, transfer, steps, 0.0, true);
        assert_eq!(signal.len(), next.len());
        let energy = next.iter().map(|p| p * p).sum::<f64>();
        let change = next
            .iter()
            .zip(&signal)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>();
        differences.push((change / energy).sqrt());
        (signal, contact) = (next, time);
    }
    let time_axis = *differences.last().unwrap();
    let (replay, replay_contact) =
        render_with(ladder, transfer, *substeps.last().unwrap(), 0.0, true);
    assert_eq!(contact.to_bits(), replay_contact.to_bits());
    assert_eq!(signal.len(), replay.len());
    assert!(
        signal
            .iter()
            .zip(&replay)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "same-host exact replay"
    );
    assert!(
        differences.windows(2).all(|w| w[1] < w[0]) && time_axis < 0.01,
        "strike time step needs refinement: {differences:?}"
    );
    let rate = RATE as usize;
    let rms = |from: usize, to: usize| {
        (signal[from..to].iter().map(|p| p * p).sum::<f64>() / (to - from) as f64).sqrt()
    };
    let (early, late) = (rms(0, rate / 4), rms(rate, signal.len()));
    assert!(
        early > 0.0 && late < 1e-3 * early,
        "loss law must damp the note"
    );
    let frequencies = ladder.rungs[3].frequencies;
    let zetas: Vec<f64> = frequencies
        .iter()
        .map(|&f| modal_damping_ratio(f))
        .collect();
    let rates: Vec<f64> = frequencies
        .iter()
        .zip(&zetas)
        .map(|(&f, &zeta)| zeta * TAU * f)
        .collect();
    if let Some(out) = artifact_dir() {
        std::fs::create_dir_all(&out).unwrap();
        let wav = fs_couple::pcm_wav::high_resolution::encode_pressure_wav(
            &signal,
            RATE,
            1,
            FULL_SCALE_PA,
            fs_couple::pcm_wav::high_resolution::Encoding::Float32,
        )
        .unwrap();
        let hash = fs_blake3::hash_domain("org.frankensim.music-render.wav.v1", &wav).to_hex();
        std::fs::write(out.join("bar-s1-loss-f32.wav"), wav).unwrap();
        let cache =
            std::env::var("BAR_S1_DESIGN_CACHE").map_or("null".to_owned(), |p| format!("\"{p}\""));
        let metadata = format!(
            "{{\"bar_id\":\"B-undercut\",\"f_modes_hz\":{frequencies:?},\"damping_ratio\":{zetas:?},\"amplitude_decay_rate_per_s\":{rates:?},\"loss_law\":\"1/tau_d = a0 + a2 f^2, a0 = gamma_B/2, a2 = 2 pi^2 eta; Chaigne and Doutaut 1997 JASA 101(1) 539 Table I rosewood bar, Eqs. 18-19\",\"loss_is_scenario\":\"constants measured on another rosewood bar (E 21.3 GPa, 1015 kg/m3); mallet head loss unknown\",\"design_depth\":{},\"design_scale\":{},\"design_cache\":{cache},\"contact_time_s\":{contact},\"substeps\":{substeps:?},\"relative_l2_differences\":{differences:?},\"time_axis_relative_l2\":{time_axis},\"early_rms_pa_first_quarter_s\":{early},\"late_rms_pa_after_1_s\":{late},\"wav_blake3\":\"{hash}\",\"sample_rate_hz\":{RATE},\"full_scale_pa\":{FULL_SCALE_PA},\"encoding\":\"float32\",\"receiver_m\":{RECEIVER:?},\"observer\":\"narrow-band modal transfer at five retained elastic poles, Burton-Miller\",\"supports\":false,\"resonator\":false,\"same_specimen\":false,\"acceptance\":false}}\n",
            ladder.design.depth, ladder.design.scale
        );
        std::fs::write(out.join("bar-s1-loss-render.json"), metadata).unwrap();
    }
    row(
        "rosewood-loss-scenario-render",
        "loss",
        "pass",
        &format!(
            "{{\"damping_ratio\":{zetas:?},\"amplitude_decay_rate_per_s\":{rates:?},\"substeps\":{substeps:?},\"relative_l2_differences\":{differences:?},\"time_axis_relative_l2\":{time_axis},\"early_rms_pa\":{early},\"late_rms_pa\":{late},\"contact_time_s\":{contact},\"acceptance\":false}}"
        ),
        started,
    );
}

/// Player strike speeds of the boxwood-surrogate renders. No open source
/// measures the strike speed of an mf xylophone stroke (hunt
/// corpus/hunt/bars-mallets.md section 3); the one measured mallet impact is
/// 2.1 m/s (Doutaut and Chaigne 1994, p. C5-615, dynamic not stated). The
/// declared range spans it downward and stays inside the contact card's
/// velocity validity. It is a PLAYER input, never chosen against the recording.
const PLAYER_SPEEDS_M_S: [f64; 3] = [0.5, 1.0, 2.1];
/// Fixed before any grade: the nominal render uses the one measured speed.
const NOMINAL_SPEED_M_S: f64 = 2.1;
/// One-at-a-time factors on K and on the head mass at the nominal speed.
const SENSITIVITY: [f64; 2] = [0.5, 2.0];
/// A 0.16 ms contact spans about eight output samples: finer substeps than the
/// 3 ms silicone strike needed.
const BOXWOOD_SUBSTEPS: [u32; 3] = [16, 32, 64];

/// The silicone head is replaced by the measured boxwood head as a SURROGATE
/// for the recording's rosewood mallets: power law F = K delta^alpha from the
/// contact card, the card's equivalent mass, the sourced rosewood loss law,
/// a declared player-speed sweep and one-at-a-time K and mass sensitivity.
/// The bar keeps five shape-selected modes below 3.2 kHz, so a strike click
/// above them cannot appear yet; that is the next step, not this one.
#[test]
fn bar_s1_boxwood_mallet_surrogate_renders_speed_and_sensitivity_sweeps() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    let card = fs_matdb::ContactLawCard::parse(BOXWOOD_CONTACT_PACK, BOXWOOD_CONTACT)
        .expect("boxwood contact card");
    let mass = scalar(BOXWOOD_MALLET, "mallet_equivalent_mass");
    let ladder = undercut();
    let transfer = *radiation().pressures.last().unwrap();
    let strike = |k: f64, m: f64, v: f64, substeps: u32| {
        let law = |overlap: f64| {
            if overlap > 0.0 {
                k * det::pow(overlap, card.alpha)
            } else {
                0.0
            }
        };
        let stroke = Stroke {
            mass: m,
            speed: v,
            force: &law,
        };
        render_stroke(ladder, transfer, substeps, true, &stroke)
    };
    // Doutaut and Chaigne Eq. 3 against an immovable target (reduced mass = head).
    let rigid_contact = |k: f64, m: f64, v: f64| 3.21 * det::pow(m * m / (k * k * v), 0.2);
    let relative = |a: &[f64], b: &[f64]| {
        (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>()
            / b.iter().map(|y| y * y).sum::<f64>())
        .sqrt()
    };
    let k = card.k_n_per_m_alpha;

    // Time axis at the nominal stroke, then same-host replay.
    let ladder_renders: Vec<_> = BOXWOOD_SUBSTEPS
        .iter()
        .map(|&s| strike(k, mass, NOMINAL_SPEED_M_S, s))
        .collect();
    let differences: Vec<f64> = ladder_renders
        .windows(2)
        .map(|w| relative(&w[0].0, &w[1].0))
        .collect();
    let finest = *BOXWOOD_SUBSTEPS.last().unwrap();
    let (nominal, nominal_contact, nominal_peak) = ladder_renders.last().unwrap().clone();
    let (replay, replay_contact, _) = strike(k, mass, NOMINAL_SPEED_M_S, finest);
    assert_eq!(nominal_contact.to_bits(), replay_contact.to_bits());
    assert!(
        nominal
            .iter()
            .zip(&replay)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "same-host exact replay"
    );
    assert!(
        differences.windows(2).all(|d| d[1] < d[0]) && *differences.last().unwrap() < 0.01,
        "boxwood strike time ladder needs refinement: {differences:?}"
    );
    row(
        "boxwood-surrogate-time-ladder",
        "time-substep",
        "pass",
        &format!(
            "{{\"substeps\":{BOXWOOD_SUBSTEPS:?},\"relative_l2_differences\":{differences:?},\"tolerance_relative_l2\":0.01,\"replay_bits_equal\":true,\"contact_time_s\":{nominal_contact},\"acceptance\":false}}"
        ),
        started,
    );

    // Player-speed sweep: every stroke must lie inside the card's identified regime.
    let mut sweep = Vec::new();
    for v in PLAYER_SPEEDS_M_S {
        let (signal, contact, peak) = if v.to_bits() == NOMINAL_SPEED_M_S.to_bits() {
            (nominal.clone(), nominal_contact, nominal_peak)
        } else {
            strike(k, mass, v, finest)
        };
        card.lookup(peak, v)
            .expect("player stroke inside the boxwood card's validity");
        let rigid = rigid_contact(k, mass, v);
        row(
            "boxwood-surrogate-speed",
            "player-speed",
            "pass",
            &format!(
                "{{\"speed_m_s\":{v},\"contact_time_s\":{contact},\"rigid_target_eq3_contact_time_s\":{rigid},\"peak_force_n\":{peak},\"k_n_per_m_alpha\":{k},\"alpha\":{},\"mass_kg\":{mass},\"acceptance\":false}}",
                card.alpha
            ),
            started,
        );
        sweep.push((v, signal, contact, peak, rigid));
    }
    // Hertz scaling: faster strokes are shorter and harder.
    assert!(
        sweep.windows(2).all(|w| w[1].2 < w[0].2 && w[1].3 > w[0].3),
        "contact time must fall and peak force rise with speed"
    );
    assert!(
        nominal_contact > 0.0 && nominal_contact < 1e-3,
        "a hard wooden head separates in well under a millisecond: {nominal_contact}"
    );

    // One-at-a-time sensitivity at the nominal speed (hypothetical heads, not cards).
    let mut sensitivity = Vec::new();
    for factor in SENSITIVITY {
        for (input, kk, mm) in [("k", k * factor, mass), ("mass", k, mass * factor)] {
            let (signal, contact, peak) = strike(kk, mm, NOMINAL_SPEED_M_S, finest);
            let change = relative(&signal, &nominal);
            row(
                "boxwood-surrogate-sensitivity",
                input,
                "pass",
                &format!(
                    "{{\"factor\":{factor},\"k_n_per_m_alpha\":{kk},\"mass_kg\":{mm},\"contact_time_s\":{contact},\"peak_force_n\":{peak},\"receiver_relative_l2_change\":{change},\"inside_card_validity\":{},\"acceptance\":false}}",
                    card.lookup(peak, NOMINAL_SPEED_M_S).is_ok()
                ),
                started,
            );
            sensitivity.push((input, factor, signal, contact, peak, change));
        }
    }
    // Liveness of both inputs: a stiffer head is shorter, a heavier head longer.
    let contact_of = |input: &str, factor: f64| {
        sensitivity
            .iter()
            .find(|s| s.0 == input && s.1.to_bits() == factor.to_bits())
            .map(|s| s.3)
            .unwrap()
    };
    assert!(contact_of("k", 2.0) < nominal_contact && nominal_contact < contact_of("k", 0.5));
    assert!(contact_of("mass", 0.5) < nominal_contact && nominal_contact < contact_of("mass", 2.0));

    if let Some(out) = artifact_dir() {
        std::fs::create_dir_all(&out).unwrap();
        let write = |name: &str, signal: &[f64], detail: String| {
            let wav = fs_couple::pcm_wav::high_resolution::encode_pressure_wav(
                signal,
                RATE,
                1,
                FULL_SCALE_PA,
                fs_couple::pcm_wav::high_resolution::Encoding::Float32,
            )
            .unwrap();
            let hash = fs_blake3::hash_domain("org.frankensim.music-render.wav.v1", &wav).to_hex();
            std::fs::write(out.join(format!("{name}-f32.wav")), wav).unwrap();
            let metadata = format!(
                "{{\"render\":\"{name}\",{detail},\"head\":\"SURROGATE: boxwood head of Doutaut and Chaigne 1994 (J. Phys. IV C5-613) for the recording's rosewood mallets\",\"contact_card\":\"{BOXWOOD_CONTACT_PACK}\",\"alpha\":{},\"loss_law\":\"Chaigne and Doutaut 1997 rosewood-bar law, a scenario (another bar)\",\"modes\":\"five shape-selected elastic modes below 3.2 kHz plus six rigid\",\"observer\":\"narrow-band modal transfer at the five elastic poles, Burton-Miller\",\"design_depth\":{},\"design_scale\":{},\"wav_blake3\":\"{hash}\",\"sample_rate_hz\":{RATE},\"full_scale_pa\":{FULL_SCALE_PA},\"encoding\":\"float32\",\"receiver_m\":{RECEIVER:?},\"supports\":false,\"resonator\":false,\"same_specimen\":false,\"acceptance\":false}}\n",
                card.alpha, ladder.design.depth, ladder.design.scale
            );
            std::fs::write(out.join(format!("{name}-render.json")), metadata).unwrap();
        };
        for (v, signal, contact, peak, rigid) in &sweep {
            let role = if v.to_bits() == NOMINAL_SPEED_M_S.to_bits() {
                "nominal"
            } else {
                "speed-sweep"
            };
            write(
                &format!("bar-s1-boxwood-v{v}"),
                signal,
                format!(
                    "\"role\":\"{role}\",\"speed_m_s\":{v},\"speed_authority\":\"player input; 2.1 m/s measured by Doutaut and Chaigne 1994, the rest a declared range\",\"k_n_per_m_alpha\":{k},\"mass_kg\":{mass},\"contact_time_s\":{contact},\"rigid_target_eq3_contact_time_s\":{rigid},\"peak_force_n\":{peak}"
                ),
            );
        }
        for (input, factor, signal, contact, peak, change) in &sensitivity {
            write(
                &format!("bar-s1-boxwood-sens-{input}-x{factor}"),
                signal,
                format!(
                    "\"role\":\"sensitivity\",\"input\":\"{input}\",\"factor\":{factor},\"speed_m_s\":{NOMINAL_SPEED_M_S},\"contact_time_s\":{contact},\"peak_force_n\":{peak},\"receiver_relative_l2_change_vs_nominal\":{change}"
                ),
            );
        }
    }
}

/// TET10 rung of the cheap contact check: [48, 4, 2] cells, no BEM.
const CHECK_RUNG: usize = 2;
/// Substeps per output sample of the contact check (a 0.16 ms contact spans
/// about 490 steps).
const CHECK_SUBSTEPS: u32 = 64;

/// Per-mode energy right after separation, contact time and peak force of one
/// stroke on lossless modes with zero transfers: excitation only, no sound.
fn strike_energies(
    frequencies: &[f64],
    phi: &[f64],
    free: usize,
    stroke: &Stroke<'_>,
) -> (f64, f64, Vec<f64>) {
    let mut modes: Vec<_> = frequencies
        .iter()
        .map(|&f| ModalAcousticMode {
            angular_frequency_rad_s: TAU * f,
            damping_ratio: 0.0,
            pressure_per_modal_velocity: C64::ZERO,
        })
        .collect();
    modes.extend((0..free).map(|_| ModalAcousticMode {
        angular_frequency_rad_s: 0.0,
        damping_ratio: 0.0,
        pressure_per_modal_velocity: C64::ZERO,
    }));
    let mut body = ModalAcousticTimeModel::try_new_with_free_coordinates(
        RATE * CHECK_SUBSTEPS,
        modes,
        strike_budget(),
    )
    .unwrap();
    let mut workspace = ModalAcousticWorkspace::new(&body);
    let mut forces = vec![0.0; phi.len()];
    let h = 1.0 / f64::from(RATE * CHECK_SUBSTEPS);
    let (mut position, mut speed) = (0.0, stroke.speed);
    let mut peak: f64 = 0.0;
    // Work cap: 20 ms of contact, far above either head.
    for step in 0..(RATE * CHECK_SUBSTEPS / 50) {
        let displacement: f64 = body
            .states()
            .iter()
            .zip(phi)
            .map(|(s, p)| s.displacement_m_sqrt_kg * p)
            .sum();
        let overlap = position - displacement;
        if step > 0 && overlap < 0.0 && speed < 0.0 {
            let energies: Vec<f64> = body.states()[..frequencies.len()]
                .iter()
                .zip(frequencies)
                .map(|(s, &f)| {
                    let w = TAU * f;
                    0.5 * (s.velocity_m_sqrt_kg_per_s.powi(2)
                        + (w * s.displacement_m_sqrt_kg).powi(2))
                })
                .collect();
            return (f64::from(step) * h, peak, energies);
        }
        let load = (stroke.force)(overlap);
        peak = peak.max(load);
        for (f, p) in forces.iter_mut().zip(phi) {
            *f = p * load;
        }
        body.step_into(&forces, &mut workspace)
            .expect("contact check on 3-D modes");
        speed -= h * load / stroke.mass;
        position += h * speed;
    }
    panic!("stroke failed to separate within its declared work cap");
}

/// WhiteAnchor 5292: before any long render, check the measured boxwood head
/// on one coarse rung of the designed bar (cached design, no radiation). At
/// the measured 2.1 m/s it prints the contact time and peak force beside
/// Doutaut and Chaigne's measured 0.16 ms and their Eq. 3 for the reduced mass
/// of head and bar (the bar's rigid-body mass at the strike point), and the
/// per-mode excitation change against the silicone head, at its own 0.10 m/s
/// and at the same 2.1 m/s. Numbers only; no grade, no audio.
#[test]
fn boxwood_contact_on_coarse_rung_against_measured_duration_and_silicone_levels() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    let design = tune_design();
    let card = fs_matdb::ContactLawCard::parse(BOXWOOD_CONTACT_PACK, BOXWOOD_CONTACT)
        .expect("boxwood contact card");
    let mass = scalar(BOXWOOD_MALLET, "mallet_equivalent_mass");
    let measured = scalar(BOXWOOD_MALLET, "measured_contact_duration");
    let speed = scalar(BOXWOOD_MALLET, "initial_mallet_velocity");
    let k = card.k_n_per_m_alpha;
    with_cx(|cx| {
        let mat = material(HONDURAS);
        let mesh = mesh([24 * CHECK_RUNG, 2 * CHECK_RUNG, CHECK_RUNG], design);
        let (nodes, _, a) = tet10_assemble(&mesh, design, &mat, cx);
        let mut report = slice(&a, 20.0, FMAX / design.scale);
        canonical_phase(&mut report.modes);
        let selected = classify(&mesh, &report.modes);
        let rigid = rigid_projectors(&mesh, &nodes, &a);
        let node = strike_node(&mesh);
        let frequencies: Vec<f64> = selected.iter().map(|&m| hz(&report.modes[m])).collect();
        let mut phi: Vec<f64> = selected
            .iter()
            .map(|&m| -report.modes[m].phi[3 * node + 2])
            .collect();
        // Free-body mobility at the strike point: 1/M = sum of squared rigid projections.
        let bar_mass = 1.0 / rigid.iter().map(|p| p * p).sum::<f64>();
        phi.extend_from_slice(&rigid);
        let silicone_law = hertz_law(HEAD_E, HEAD_NU);
        let interface = hertz_interface();
        let silicone = |overlap: f64| force(silicone_law, &interface, overlap);
        let boxwood = |overlap: f64| {
            if overlap > 0.0 {
                k * det::pow(overlap, card.alpha)
            } else {
                0.0
            }
        };
        let strike = |m: f64, v: f64, law: &dyn Fn(f64) -> f64| {
            strike_energies(
                &frequencies,
                &phi,
                rigid.len(),
                &Stroke {
                    mass: m,
                    speed: v,
                    force: law,
                },
            )
        };
        let (t_box, f_box, e_box) = strike(mass, speed, &boxwood);
        let (t_sil, f_sil, e_sil) = strike(HEAD_MASS, STROKE, &silicone);
        let (t_sil_fast, f_sil_fast, e_sil_fast) = strike(HEAD_MASS, speed, &silicone);
        card.lookup(f_box, speed)
            .expect("measured stroke inside the boxwood card");
        let mu = mass * bar_mass / (mass + bar_mass);
        let eq3 = |m: f64| 3.21 * det::pow(m * m / (k * k * speed), 0.2);
        let hertz_peak = |m: f64| det::pow(k, 0.4) * det::pow(1.25 * m * speed * speed, 0.6);
        let db = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter()
                .zip(b)
                .map(|(x, y)| 10.0 * det::ln(x / y) / det::ln(10.0))
                .collect()
        };
        row(
            "boxwood-contact-coarse-rung",
            "contact",
            "pass",
            &format!(
                "{{\"rung\":{CHECK_RUNG},\"n_tets\":{},\"substeps\":{CHECK_SUBSTEPS},\"f_modes_hz\":{frequencies:?},\"kinds\":{KINDS:?},\"bar_rigid_mass_at_strike_kg\":{bar_mass},\"head_mass_kg\":{mass},\"reduced_mass_kg\":{mu},\"speed_m_s\":{speed},\"measured_contact_s\":{measured},\"eq3_contact_reduced_mass_s\":{},\"eq3_contact_rigid_target_s\":{},\"simulated_contact_s\":{t_box},\"simulated_peak_force_n\":{f_box},\"hertz_peak_force_reduced_mass_n\":{},\"silicone_contact_s_at_0_10\":{t_sil},\"silicone_peak_force_n_at_0_10\":{f_sil},\"silicone_contact_s_at_2_1\":{t_sil_fast},\"silicone_peak_force_n_at_2_1\":{f_sil_fast},\"mode_energy_change_db_vs_silicone_render\":{:?},\"mode_energy_change_db_vs_silicone_same_speed\":{:?},\"acceptance\":false}}",
                mesh.tets.len(),
                eq3(mu),
                eq3(mass),
                hertz_peak(mu),
                db(&e_box, &e_sil),
                db(&e_box, &e_sil_fast)
            ),
            started,
        );
        assert!(t_box > 0.0 && t_box < 1e-3 && t_sil > t_box);
        assert!(
            e_box
                .iter()
                .chain(&e_sil)
                .all(|e| e.is_finite() && *e > 0.0)
        );
    });
}

/// Step D: the receiver band is the grader's (apps/instrument-lab/tools/instrgrade/descriptors.py,
/// ERB_FMAX_HZ = 16000). Every elastic mode of the designed bar below it is retained.
const RECEIVER_BAND_HZ: f64 = 16_000.0;
/// Lower edge of the elastic window: above the six rigid modes, below the first elastic one.
const ELASTIC_LOW_HZ: f64 = 20.0;
/// Ordered slicing windows across the band. Limit simultaneous factors
/// independently of the number of frequency intervals.
const BAND_WINDOWS: usize = 8;
/// Parallel BEM frequency solves.
const BEM_THREADS: usize = 2;
/// Transfer training grid: log-spaced to the split, then a linear step that keeps
/// several samples per period of the path-difference ripple across a 0.3 m bar.
const GRID_LOW_HZ: f64 = 50.0;
const GRID_SPLIT_HZ: f64 = 2_000.0;
const GRID_PER_OCTAVE: f64 = 6.0;
const GRID_STEP_HZ: f64 = 250.0;
/// Observer fit orders tried; the lowest inside the budget is used.
const FIT_ORDERS: [usize; 3] = [16, 32, 48];
/// Declared held-out relative error budget of the broadband fit.
const FIT_BUDGET: f64 = 0.05;
/// Substep ladder of the band render.
const BAND_SUBSTEPS: [u32; 3] = [8, 16, 32];

static BAND: OnceLock<BandModes> = OnceLock::new();
static BAND_RADIATION: OnceLock<BandRadiation> = OnceLock::new();

/// Every elastic mode of the designed bar in the receiver band, on each TET10 rung.
struct BandModes {
    design: Design,
    rung_h: Vec<f64>,
    rung_frequencies: Vec<Vec<f64>>,
    rung_eigen_errors: Vec<Vec<f64>>,
    mesh: Mesh,
    modes: Vec<ModePair>,
    rigid_projectors: Vec<f64>,
}

fn band_options() -> SliceOptions {
    let mut o = options();
    // A window holds a few modes: a bounded Krylov budget per window.
    o.max_lanczos = 512;
    // The finest rung's factor is 248 MB. Bound each worker separately.
    o.ldlt.max_factor_bytes = Some(1 << 30);
    o
}

fn band_modes() -> &'static BandModes {
    BAND.get_or_init(|| {
        let design = tune_design();
        with_cx(|cx| {
            let mat = material(HONDURAS);
            let edges: Vec<f64> = (0..=BAND_WINDOWS)
                .map(|i| {
                    ELASTIC_LOW_HZ
                        + (RECEIVER_BAND_HZ - ELASTIC_LOW_HZ) * i as f64 / BAND_WINDOWS as f64
                })
                .collect();
            let plan = WindowPlan {
                windows: edges
                    .windows(2)
                    .map(|w| ((TAU * w[0]).powi(2), (TAU * w[1]).powi(2)))
                    .collect(),
                threads: 3,
                maximum_windows: BAND_WINDOWS,
                maximum_bytes: 14 << 30,
                maximum_relative_halfwidth: 1e-8,
                coordinates: None,
            };
            let (mut rung_h, mut rung_frequencies, mut rung_eigen_errors) =
                (Vec::new(), Vec::new(), Vec::new());
            let mut last = None;
            for r in TET10_RUNGS {
                let started = Instant::now();
                cx.checkpoint().expect("cancel before rung");
                let mesh = mesh([24 * r, 2 * r, r], design);
                let (nodes, n_tets, a) = tet10_assemble(&mesh, design, &mat, cx);
                let report = slice_windows_refined(&a.stiffness, &a.mass, &plan, &band_options(), cx)
                    .expect("certified band windows");
                let (nnz, wall) = (report.symbolic_nnz_l, report.receipt.wall_s);
                let mut modes: Vec<ModePair> =
                    report.reports.into_iter().flat_map(|w| w.modes).collect();
                canonical_phase(&mut modes);
                let frequencies: Vec<f64> = modes.iter().map(hz).collect();
                let errors: Vec<f64> = modes.iter().map(hz_error).collect();
                let h = (L / (24 * r) as f64)
                    .max(W / (2 * r) as f64)
                    .max(T / r as f64)
                    * design.scale;
                row(
                    "band-structural-rung",
                    "h",
                    "pass",
                    &format!(
                        "{{\"bar_id\":\"B-undercut\",\"element\":\"TET10\",\"rung_h_m\":{h},\"n_tets\":{n_tets},\"free_dofs\":{},\"band_hz\":[{ELASTIC_LOW_HZ},{RECEIVER_BAND_HZ}],\"windows\":{BAND_WINDOWS},\"max_relative_halfwidth\":{},\"mode_count\":{},\"f_modes_hz\":{frequencies:?},\"eigen_uncertainty_hz\":{errors:?},\"symbolic_nnz_l\":{nnz},\"slice_wall_s\":{wall}}}",
                        a.free_dofs.len(),
                        report.receipt.maximum_relative_halfwidth,
                        frequencies.len()
                    ),
                    started,
                );
                rung_h.push(h);
                rung_frequencies.push(frequencies);
                rung_eigen_errors.push(errors);
                if r == *TET10_RUNGS.last().unwrap() {
                    let rigid = rigid_projectors(&mesh, &nodes, &a);
                    last = Some((mesh, modes, rigid));
                }
            }
            let (mesh, modes, rigid_projectors) = last.unwrap();
            BandModes {
                design,
                rung_h,
                rung_frequencies,
                rung_eigen_errors,
                mesh,
                modes,
                rigid_projectors,
            }
        })
    })
}

/// Mode-by-mode TET10 Richardson over the three finest rungs, matched by rank in
/// frequency (crossing modes would mismatch), when those rungs hold the same
/// number of band modes; `None` otherwise.
fn band_estimates(b: &BandModes) -> Option<Vec<Estimate>> {
    let n = b.rung_frequencies.len();
    let count = b.modes.len();
    if b.rung_frequencies[n - 3..].iter().any(|f| f.len() != count) {
        return None;
    }
    Some(
        (0..count)
            .map(|m| {
                let f = |i: usize| b.rung_frequencies[i][m];
                let (h1, h2, h3) = (b.rung_h[n - 3], b.rung_h[n - 2], b.rung_h[n - 1]);
                let orders = [
                    f64::NAN,
                    observed_order([h1, h2, h3], [f(n - 3), f(n - 2), f(n - 1)]),
                ];
                let last = f(n - 2) - f(n - 1);
                let weight = h_pow(h3, 4.0) / (h_pow(h2, 4.0) - h_pow(h3, 4.0));
                let correction = last * weight;
                let (e2, e3) = (b.rung_eigen_errors[n - 2][m], b.rung_eigen_errors[n - 1][m]);
                Estimate {
                    orders,
                    limit_hz: f(n - 1) - correction,
                    uncertainty_hz: 2.0 * correction.abs() + e3 + (e2 + e3) * weight,
                    asymptotic: f(n - 3) > f(n - 2)
                        && f(n - 2) > f(n - 1)
                        && (3.5..=4.3).contains(&orders[1])
                        && e2 + e3 < 0.1 * last,
                }
            })
            .collect(),
    )
}

/// Computed broadband receiver transfers of every band mode (Pa s/(m sqrt(kg)),
/// exp(-iwt)), plus the BEM panel ladder where the coarser surface is admitted.
struct BandRadiation {
    samples: ModalTransferSamples,
    panel_counts: [usize; 3],
    /// [Hz, max over modes of |H_fine - H_middle| / max over modes of |H_fine|].
    ladder_change: Vec<[f64; 2]>,
    /// Panels per wavelength of the fine surface at the top training frequency.
    top_panels_per_wavelength: f64,
}

/// Training grid and an independent held-out grid inside it (Hz).
fn band_grid() -> (Vec<f64>, Vec<f64>) {
    let mut training = Vec::new();
    let mut f = GRID_LOW_HZ;
    while f < GRID_SPLIT_HZ {
        training.push(f);
        f *= det::pow(2.0, 1.0 / GRID_PER_OCTAVE);
    }
    let mut f = GRID_SPLIT_HZ;
    while f <= RECEIVER_BAND_HZ {
        training.push(f);
        f += GRID_STEP_HZ;
    }
    let held = training
        .windows(2)
        .step_by(4)
        .map(|w| det::sqrt(w[0] * w[1]))
        .collect();
    (training, held)
}

/// Receiver pressure of every field at one frequency, or `None` when the surface
/// is below the BEM panels-per-wavelength floor there.
fn band_solve(
    surface: &SpherePanels,
    shapes: &[Vec<f64>],
    hz: f64,
    center_x: Option<f64>,
) -> Option<(Vec<C64>, f64)> {
    let fields: Vec<Vec<C64>> = shapes
        .iter()
        .map(|s| s.iter().map(|&v| C64::from_re(v)).collect())
        .collect();
    let refs: Vec<&[C64]> = fields.iter().map(Vec::as_slice).collect();
    let k = TAU * hz / medium().sound_speed;
    let mut receiver = RECEIVER;
    let solved = if let Some(x) = center_x {
        receiver[0] -= x;
        fs_bem::helmholtz::solve_radiation_batch_reflected(surface, k, medium(), &refs, [0, 1])
    } else {
        solve_radiation_batch(surface, k, medium(), &refs, Formulation::BurtonMiller)
    };
    match solved {
        Ok(solved) => {
            let ppw = solved[0].panels_per_wavelength;
            let p = solved
                .iter()
                .map(|s| exterior_pressure_at_points(surface, s, medium(), &[receiver]).unwrap()[0])
                .collect();
            Some((p, ppw))
        }
        Err(fs_bem::helmholtz::HelmholtzError::TooCoarse { .. }) => None,
        Err(e) => panic!("band BEM solve at {hz} Hz: {e}"),
    }
}

fn band_radiation() -> &'static BandRadiation {
    BAND_RADIATION.get_or_init(|| {
        let started = Instant::now();
        let b = band_modes();
        let modes: Vec<&ModePair> = b.modes.iter().collect();
        let coarse = surface_for(b.design, &b.mesh, &modes, [24, 4, 2]);
        let middle = surface_for(b.design, &b.mesh, &modes, [48, 8, 4]);
        let fine = band_surface(b.design, &b.mesh, &modes);
        let panel_counts = [&coarse, &middle, &fine].map(|s| s.0.centroids().len());
        assert!(panel_counts[2] <= fs_bem::helmholtz::MAX_DENSE_PANELS);
        let top_ppw = medium().sound_speed / (RECEIVER_BAND_HZ * fine.0.resolution_length());
        assert!(top_ppw >= fs_bem::helmholtz::MIN_PANELS_PER_WAVELENGTH,
            "fine mesh resolves {RECEIVER_BAND_HZ} Hz with only {top_ppw} panels per wavelength");
        let (training, held) = band_grid();
        let all: Vec<f64> = training.iter().chain(&held).copied().collect();
        eprintln!("band radiation {panel_counts:?} panels, {top_ppw} ppw, {} frequencies", all.len());
        let next = AtomicUsize::new(0);
        let results: Vec<Mutex<Option<BandSolve>>> = all.iter().map(|_| Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..BEM_THREADS {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, AtomicOrdering::Relaxed);
                        if i >= all.len() {
                            break;
                        }
                        let solved = fs_bem::helmholtz::with_dense_workers(4, || {
                            let hz = all[i];
                            let (p, ppw) = band_solve(&fine.0, &fine.1, hz, Some(0.5 * L * b.design.scale))
                                .expect("fine BEM surface admitted");
                            let previous = [&coarse, &middle].map(|s| band_solve(&s.0, &s.1, hz, None).map(|(p, _)| p));
                            (p, previous, ppw)
                        });
                        *results[i].lock().unwrap() = Some(solved);
                        if i % 10 == 0 {
                            eprintln!("band radiation index {i} at {:.2}s", started.elapsed().as_secs_f64());
                        }
                    }
                });
            }
        });
        let solved: Vec<BandSolve> = results
            .into_iter()
            .map(|m| m.into_inner().unwrap().expect("every frequency solved"))
            .collect();
        let rigid = b.rigid_projectors.len();
        let row_of = |p: &[C64]| -> Vec<C64> {
            p.iter().copied().chain(std::iter::repeat_n(C64::ZERO, rigid)).collect()
        };
        let mut original_change = Vec::new();
        let mut ladder_change = Vec::new();
        for (&hz, (p_fine, [coarse, middle], _)) in all.iter().zip(&solved) {
            let change = |a: &[C64], b: &[C64]| {
                let scale = a.iter().map(|p| p.abs()).fold(0.0, f64::max);
                assert!(scale > 0.0 && scale.is_finite());
                a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| (*a - *b).abs())
                    .fold(0.0, f64::max)
                    / scale
            };
            if let Some(mid) = middle {
                ladder_change.push([hz, change(p_fine, mid)]);
                if let Some(low) = coarse {
                    original_change.push([hz, change(mid, low)]);
                }
            }
        }
        assert!(!original_change.is_empty() && original_change.len() < ladder_change.len());
        let modes_total = b.modes.len() + rigid;
        let mut per_mode = vec![Vec::with_capacity(training.len()); modes_total];
        for (p_fine, _, _) in &solved[..training.len()] {
            for (column, value) in per_mode.iter_mut().zip(row_of(p_fine)) {
                column.push(value);
            }
        }
        let held_out = held
            .iter()
            .zip(&solved[training.len()..])
            .map(|(&hz, (p_fine, _, _))| (TAU * hz, row_of(p_fine)))
            .collect();
        // The declared delay is the earliest possible arrival: the receiver's
        // distance to the bar's bounding box. The fitted remainder stays causal.
        let extent = [L * b.design.scale, W * b.design.scale, T * b.design.scale];
        let nearest = [
            RECEIVER[0].clamp(0.0, extent[0]),
            RECEIVER[1].clamp(-0.5 * extent[1], 0.5 * extent[1]),
            RECEIVER[2].clamp(-0.5 * extent[2], 0.5 * extent[2]),
        ];
        let distance = det::sqrt((0..3).map(|i| (RECEIVER[i] - nearest[i]).powi(2)).sum::<f64>());
        let producer = ladder_change.iter().chain(&original_change).map(|c| c[1]).fold(0.0, f64::max);
        // Retain the actual complex samples even if a later fit refuses.
        // A diagnostic export is never read back by the acceptance test.
        if let Some(out) = artifact_dir() {
            use std::io::Write;
            std::fs::create_dir_all(&out).unwrap();
            let file = std::fs::File::create(out.join("bar-s1-band-transfers.csv")).unwrap();
            let mut csv = std::io::BufWriter::new(file);
            writeln!(csv, "grid,omega_rad_s,mode,real,imag,delay_s").unwrap();
            for (i, (&hz, (p, _, _))) in all.iter().zip(&solved).enumerate() {
                let grid = if i < training.len() { "train" } else { "held" };
                for (mode, value) in row_of(p).iter().enumerate() {
                    writeln!(csv, "{grid},{},{mode},{},{},{}", TAU * hz,
                        value.re, value.im, distance / medium().sound_speed).unwrap();
                }
            }
            csv.flush().unwrap();
        }
        let top = solved[training.len() - 1].2;
        row(
            "band-radiation",
            "bem",
            "pass",
            &format!(
                "{{\"panel_counts\":{panel_counts:?},\"training_hz\":{training:?},\"held_out_hz\":{held:?},\"coarse_to_middle\":{original_change:?},\"ladder_change\":{ladder_change:?},\"coarse_admitted_up_to_hz\":{},\"top_panels_per_wavelength\":{top},\"propagation_delay_s\":{},\"formulation\":\"BurtonMiller\",\"rigid_transfers\":\"zero: direct rigid-body radiation not modelled\"}}",
                original_change.iter().map(|c| c[0]).fold(0.0, f64::max),
                distance / medium().sound_speed
            ),
            started,
        );
        BandRadiation {
            samples: ModalTransferSamples {
                source_id: format!(
                    "fs-bem:BurtonMiller:bar-s1-B-undercut:{}-panels:receiver-{RECEIVER:?}",
                    fine.0.centroids().len()
                ),
                omega_rad_s: training.iter().map(|&f| TAU * f).collect(),
                per_mode,
                held_out,
                propagation_delay_s: distance / medium().sound_speed,
                producer_relative_error_estimate: producer,
            },
            panel_counts,
            ladder_change,
            top_panels_per_wavelength: top,
        }
    })
}

/// Receiver pressures on the fine and both admitted earlier meshes, plus fine ppw.
type BandSolve = (Vec<C64>, [Option<Vec<C64>>; 2], f64);

fn band_controls(order: usize) -> BroadbandModalControls {
    BroadbandModalControls {
        fit_order: order,
        fit_iterations: 32,
        delay_kernel_half_len: 32,
        max_held_out_rel_error: FIT_BUDGET,
    }
}

/// The band body: every band mode with the sourced rosewood loss law, plus the six free coordinates.
fn band_body(b: &BandModes, rate: u32) -> ModalAcousticTimeModel {
    let mut modes: Vec<_> = b
        .modes
        .iter()
        .map(|m| ModalAcousticMode {
            angular_frequency_rad_s: TAU * hz(m),
            damping_ratio: modal_damping_ratio(hz(m)),
            pressure_per_modal_velocity: C64::ZERO,
        })
        .collect();
    modes.extend(b.rigid_projectors.iter().map(|_| ModalAcousticMode {
        angular_frequency_rad_s: 0.0,
        damping_ratio: 0.0,
        pressure_per_modal_velocity: C64::ZERO,
    }));
    ModalAcousticTimeModel::try_new_with_free_coordinates(rate, modes, strike_budget()).unwrap()
}

/// The strike of [`render_stroke`] on the band body, heard through the broadband
/// observer driven by the same held modal forces. Returns the pressure history,
/// contact time, peak force and the fit's held-out error.
fn render_band(
    b: &BandModes,
    radiation: &BandRadiation,
    order: usize,
    substeps: u32,
    stroke: &Stroke<'_>,
) -> (Vec<f64>, f64, f64, f64) {
    let rate = RATE * substeps;
    let body = band_body(b, rate);
    let (mut observer, report) =
        BroadbandModalObserver::build(&body, &radiation.samples, band_controls(order), rate)
            .expect("band observer");
    let node = strike_node(&b.mesh);
    let mut phi: Vec<f64> = b.modes.iter().map(|m| -m.phi[3 * node + 2]).collect();
    phi.extend_from_slice(&b.rigid_projectors);
    let mut forces = vec![0.0; phi.len()];
    let h = 1.0 / f64::from(rate);
    let (mut position, mut speed) = (0.0, stroke.speed);
    let (mut detached, mut contact_time, mut peak_force) = (false, 0.0, 0.0_f64);
    let mut samples = Vec::with_capacity(6 * RATE as usize);
    for sample in 0..6 * RATE as usize {
        let mut pressure = 0.0;
        for substep in 0..substeps {
            // The observer commits this same mechanical step with each
            // accepted acoustic sample. Read its pre-step contact state.
            let displacement: f64 = observer
                .model()
                .states()
                .iter()
                .zip(&phi)
                .map(|(s, p)| s.displacement_m_sqrt_kg * p)
                .sum();
            let overlap = position - displacement;
            if !detached && overlap < 0.0 && speed < 0.0 {
                detached = true;
                contact_time = (sample as f64 * f64::from(substeps) + f64::from(substep)) * h;
            }
            let load = if detached {
                0.0
            } else {
                (stroke.force)(overlap)
            };
            peak_force = peak_force.max(load);
            for (f, p) in forces.iter_mut().zip(&phi) {
                *f = p * load;
            }
            pressure = observer.step(&forces).expect("broadband observation");
            speed -= h * load / stroke.mass;
            position += h * speed;
        }
        samples.push(pressure);
    }
    assert!(detached && contact_time > 0.0);
    (
        samples,
        contact_time,
        peak_force,
        report.held_out_max_rel_error,
    )
}

/// Step D (p9.md): every elastic mode of the designed bar below the receiver band,
/// the sourced loss law on each, broadband Burton-Miller radiation through the
/// existing broadband modal observer, and the boxwood mallet SURROGATE at the
/// player speeds; the silicone head on the same model for comparison. Supports,
/// resonator and head loss are still absent.
#[test]
fn bar_s1_band_modes_broadband_boxwood_render() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let started = Instant::now();
    let b = band_modes();
    let estimates = band_estimates(b);
    let frequencies: Vec<f64> = b.modes.iter().map(hz).collect();
    let damping: Vec<f64> = frequencies
        .iter()
        .map(|&f| modal_damping_ratio(f))
        .collect();
    let (uncertainty_cents, non_asymptotic): (Vec<f64>, Vec<usize>) =
        estimates.as_ref().map_or((Vec::new(), Vec::new()), |e| {
            (
                e.iter()
                    .zip(&frequencies)
                    .map(|(e, f)| 1200.0 * det::ln(1.0 + e.uncertainty_hz / f) / det::ln(2.0))
                    .collect(),
                e.iter()
                    .enumerate()
                    .filter(|(_, e)| !e.asymptotic)
                    .map(|(i, _)| i)
                    .collect::<Vec<_>>(),
            )
        });
    let counts: Vec<usize> = b.rung_frequencies.iter().map(Vec::len).collect();
    row(
        "band-modes",
        "h",
        if estimates.is_some() {
            "pass"
        } else {
            "refuse"
        },
        &format!(
            "{{\"rung_mode_counts\":{counts:?},\"f_modes_hz\":{frequencies:?},\"damping_ratio\":{damping:?},\"richardson_uncertainty_cents\":{uncertainty_cents:?},\"non_asymptotic_modes\":{non_asymptotic:?},\"matching\":\"rank in frequency\"}}"
        ),
        started,
    );
    let radiation = band_radiation();
    let rate = RATE * BAND_SUBSTEPS[0];
    let body = band_body(b, rate);
    let mut admitted = None;
    for order in FIT_ORDERS {
        match BroadbandModalObserver::build(&body, &radiation.samples, band_controls(order), rate) {
            Ok((_, report)) => {
                let error = report.held_out_max_rel_error;
                assert!(error.is_finite() && error <= FIT_BUDGET);
                admitted.get_or_insert(order);
                row(
                    "band-fit-orders",
                    "fit",
                    "pass",
                    &format!(
                        "{{\"order\":{order},\"held_out_max_rel_error\":{error},\"budget\":{FIT_BUDGET}}}"
                    ),
                    started,
                );
            }
            Err(e @ (BroadbandModalError::Fit(_) | BroadbandModalError::HeldOut { .. })) => {
                row(
                    "band-fit-orders",
                    "fit",
                    "refuse",
                    &format!("{{\"order\":{order},\"reason\":\"{e:?}\",\"budget\":{FIT_BUDGET}}}"),
                    started,
                );
            }
            Err(e) => panic!("band observer setup at order {order}: {e}"),
        }
    }
    let order = admitted.expect("no broadband fit satisfied the held-out budget");

    let card = fs_matdb::ContactLawCard::parse(BOXWOOD_CONTACT_PACK, BOXWOOD_CONTACT)
        .expect("boxwood contact card");
    let mass = scalar(BOXWOOD_MALLET, "mallet_equivalent_mass");
    let k = card.k_n_per_m_alpha;
    let boxwood = |overlap: f64| {
        if overlap > 0.0 {
            k * det::pow(overlap, card.alpha)
        } else {
            0.0
        }
    };
    let silicone_law = hertz_law(HEAD_E, HEAD_NU);
    let interface = hertz_interface();
    let silicone = |overlap: f64| force(silicone_law, &interface, overlap);
    let finest = *BAND_SUBSTEPS.last().unwrap();
    // (name, role, boxwood head?, speed, substeps)
    let mut jobs: Vec<(String, &str, bool, f64, u32)> = BAND_SUBSTEPS
        .iter()
        .map(|&s| {
            (
                format!("time-s{s}"),
                "time-ladder",
                true,
                NOMINAL_SPEED_M_S,
                s,
            )
        })
        .collect();
    jobs.push(("replay".into(), "replay", true, NOMINAL_SPEED_M_S, finest));
    for v in PLAYER_SPEEDS_M_S {
        if v.to_bits() != NOMINAL_SPEED_M_S.to_bits() {
            jobs.push((format!("boxwood-v{v}"), "speed-sweep", true, v, finest));
        }
    }
    jobs.push((
        "silicone-v0.1".into(),
        "silicone-comparison",
        false,
        STROKE,
        finest,
    ));
    let renders: Vec<(Vec<f64>, f64, f64, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .iter()
            .map(|(_, _, wooden, v, s)| {
                let (boxwood, silicone) = (&boxwood, &silicone);
                scope.spawn(move || {
                    let stroke = if *wooden {
                        Stroke {
                            mass,
                            speed: *v,
                            force: boxwood,
                        }
                    } else {
                        Stroke {
                            mass: HEAD_MASS,
                            speed: *v,
                            force: silicone,
                        }
                    };
                    render_band(b, radiation, order, *s, &stroke)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let ladder: Vec<&Vec<f64>> = renders[..BAND_SUBSTEPS.len()]
        .iter()
        .map(|r| &r.0)
        .collect();
    let relative = |a: &[f64], c: &[f64]| {
        (a.iter().zip(c).map(|(x, y)| (x - y) * (x - y)).sum::<f64>()
            / c.iter().map(|y| y * y).sum::<f64>())
        .sqrt()
    };
    let differences: Vec<f64> = ladder
        .windows(2)
        .map(|w| relative(w[0].as_slice(), w[1].as_slice()))
        .collect();
    let nominal = &renders[BAND_SUBSTEPS.len() - 1];
    let replay = &renders[BAND_SUBSTEPS.len()];

    if let Some(out) = artifact_dir() {
        std::fs::create_dir_all(&out).unwrap();
        for ((name, role, wooden, v, s), (signal, contact, peak, held)) in jobs.iter().zip(&renders)
        {
            if *role == "replay" || (*role == "time-ladder" && *s != finest) {
                continue;
            }
            let wav = fs_couple::pcm_wav::high_resolution::encode_pressure_wav(
                signal,
                RATE,
                1,
                FULL_SCALE_PA,
                fs_couple::pcm_wav::high_resolution::Encoding::Float32,
            )
            .unwrap();
            let hash = fs_blake3::hash_domain("org.frankensim.music-render.wav.v1", &wav).to_hex();
            let stem = if *role == "time-ladder" {
                format!("bar-s1-band-boxwood-v{v}")
            } else {
                format!("bar-s1-band-{name}")
            };
            std::fs::write(out.join(format!("{stem}-f32.wav")), wav).unwrap();
            let head = if *wooden {
                "SURROGATE: boxwood head of Doutaut and Chaigne 1994 (J. Phys. IV C5-613) for the recording's rosewood mallets, contact card K 4.1e8 N/m^1.5, 11.2 g"
            } else {
                "previous silicone sphere (Johnston 2014 E), 2 g, for comparison"
            };
            let metadata = format!(
                "{{\"render\":\"{stem}\",\"role\":\"{}\",\"head\":\"{head}\",\"speed_m_s\":{v},\"contact_time_s\":{contact},\"peak_force_n\":{peak},\"substeps\":{s},\"band_hz\":[{ELASTIC_LOW_HZ},{RECEIVER_BAND_HZ}],\"band_modes\":{},\"f_modes_hz\":{frequencies:?},\"damping_ratio\":{damping:?},\"loss_law\":\"Chaigne and Doutaut 1997 rosewood-bar law on every mode, a scenario (another bar; torsion and lateral modes included)\",\"richardson_uncertainty_cents\":{uncertainty_cents:?},\"observer\":\"broadband BroadbandModalObserver, fit order {order}, held-out max relative error {held}\",\"bem_panels\":{:?},\"bem_ladder_change\":{:?},\"bem_top_panels_per_wavelength\":{},\"time_axis_relative_l2\":{differences:?},\"design_depth\":{},\"design_scale\":{},\"wav_blake3\":\"{hash}\",\"sample_rate_hz\":{RATE},\"full_scale_pa\":{FULL_SCALE_PA},\"encoding\":\"float32\",\"receiver_m\":{RECEIVER:?},\"rigid_body_radiation\":false,\"supports\":false,\"resonator\":false,\"same_specimen\":false,\"acceptance\":false}}\n",
                if *role == "time-ladder" {
                    "nominal"
                } else {
                    *role
                },
                frequencies.len(),
                radiation.panel_counts,
                radiation.ladder_change,
                radiation.top_panels_per_wavelength,
                b.design.depth,
                b.design.scale
            );
            std::fs::write(out.join(format!("{stem}-render.json")), metadata).unwrap();
        }
    }
    for ((name, role, wooden, v, s), (_, contact, peak, held)) in jobs.iter().zip(&renders) {
        row(
            "band-render",
            role,
            "pass",
            &format!(
                "{{\"render\":\"{name}\",\"boxwood\":{wooden},\"speed_m_s\":{v},\"substeps\":{s},\"contact_time_s\":{contact},\"peak_force_n\":{peak},\"held_out_max_rel_error\":{held},\"acceptance\":false}}"
            ),
            started,
        );
        if *wooden {
            card.lookup(*peak, *v)
                .expect("boxwood stroke inside the card's validity");
        }
    }
    assert!(
        nominal
            .0
            .iter()
            .zip(&replay.0)
            .all(|(a, c)| a.to_bits() == c.to_bits()),
        "same-host exact replay"
    );
    assert!(
        differences.windows(2).all(|d| d[1] < d[0]) && *differences.last().unwrap() < 0.01,
        "band strike time ladder needs refinement: {differences:?}"
    );
    assert!(nominal.1 > 0.0 && nominal.1 < 1e-3);
    assert!(
        estimates.is_some(),
        "the three finest rungs disagree on the band mode count: {counts:?}"
    );
    assert!(
        renders.iter().all(|r| r.3.is_finite() && r.3 <= FIT_BUDGET),
        "broadband fit outside its declared budget at a render clock"
    );
}
