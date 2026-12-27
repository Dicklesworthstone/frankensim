//! Planar nonlinear frame analysis with DISTRIBUTED PLASTICITY (plan §15.2
//! step 3: "fiber-section beam-columns … nonlinear time history").
//!
//! ## Element: force-based beam-column (Spacone–Filippou–Taucer 1996)
//!
//! In the corotational BASIC system an element carries basic forces
//! `q = [N, Mᵢ, Mⱼ]` and basic deformations `v = [Δ, θᵢ, θⱼ]`. Equilibrium is
//! interpolated EXACTLY: the section forces at `ξ = x/L` are
//! `D(ξ) = b(ξ) q = [N, (ξ − 1)Mᵢ + ξMⱼ]`, so there is no displacement
//! shape-function error and one element per member resolves spreading
//! plasticity. Sections (fiber or elastic) sit at Gauss–Lobatto points (a
//! point at each end, where hinges form). State determination is the
//! iterative scheme of Neuenhofer & Filippou (J. Struct. Eng. 1997): from
//! the committed state, alternate the element compatibility correction
//! `Δq = F⁻¹(v − ∫bᵀd)` with section Newton corrections
//! `Δd = f_s (b q − D_r(d))` until compatibility AND section equilibrium
//! hold; the element tangent is `K_b = F⁻¹`,
//! `F = ∫ bᵀ f_s b dx`. For an elastic prismatic member this reproduces the
//! exact Euler–Bernoulli flexibility in one pass. Source-bound transverse shear
//! adds `F_s = (GA L)⁻¹ [0,1,1] [0,1,1]ᵀ` through the same state determination,
//! with GA the section's explicitly corrected shear stiffness.
//!
//! ## Geometry
//!
//! - [`Geometry::Linear`]: small displacements (`v = B₀ u`).
//! - [`Geometry::Corotational`]: exact large rigid-body rotations of the
//!   chord (Crisfield), with the consistent geometric stiffness
//!   `N zzᵀ/Lₙ + (Mᵢ + Mⱼ)(rzᵀ + zrᵀ)/Lₙ²`; chord angles are unwrapped against
//!   the committed angle so members may rotate past ±π.
//!
//! ## Analyses
//!
//! Load-controlled and displacement-controlled (pushover) static Newton,
//! modal periods (massless DOFs statically condensed), and implicit
//! Newmark-β dynamics under uniform base acceleration with Rayleigh damping
//! and an energy ledger (input, kinetic, damping, internal work).
//!
//! Determinism: fixed traversal order, dense LU with partial pivoting, no
//! threads — bit-identical for the same input on the same build/ISA.
//!
//! Members use Euler–Bernoulli kinematics unless explicitly constructed with
//! [`Frame2d::add_material_shear_element`], which includes Timoshenko shear.
//! No-claim: no warping/torsion or out-of-plane buckling; reference-configuration inertia;
//! no element-level shear failure, bond-slip, or joint panel flexibility;
//! the corotational strains are small (large rotation, small strain).

// Dense structural kernels index `[row][col]` by design.
#![allow(clippy::needless_range_loop)]

use crate::SolidError;
use crate::fiber::{Section, SectionState};
use fs_material::section::ConcentricElasticSection;

/// Physical-time permanent creep on the original fiber-section frame solver.
pub mod creep;

/// Executable `fs-ports::Component` v1 adapter for planar elastic/dynamic frames and trusses.
#[cfg(feature = "component")]
pub mod component;

/// Strain-life observation on accepted native static and inertial fiber states.
pub mod fatigue;

/// Irreversible ductile initiation on accepted native metal-fiber histories.
pub mod ductile;

/// Progressive length-scaled ductile fibers in native frame equilibrium and motion.
pub mod ductile_damage;

/// Source-bound axial/bending tensile limits on accepted material-frame forces.
pub mod strength;

/// Source-integrated expansion on the native elastic frame and reference mass.
pub mod thermal;
pub use thermal::{FrameThermalSection, FrameThermalSectionResponse};

/// Source-bound laminated beams with thermal curvature and axial/bending coupling.
pub mod laminate_thermal;
pub use laminate_thermal::{FrameLaminateSection, FrameLaminateSectionResponse};

/// Full forced resonance of the original elastic frame and its material losses.
pub mod harmonic;

// One original M/C/K assembly for forced and free linear resonance.
mod linear;
/// Complete damped native frame spectrum under exp(s t).
pub mod poles;

/// Native frame resonance with all physical boundary-load states and constraints.
pub mod coupled;

/// Original layer Maxwell memory in the same native coupled AC/pole operator.
pub mod relaxation;

mod mass;
pub use mass::{FrameInertiaProfile, FrameMassFormulation};
mod shear;
pub use shear::FrameShearResponse;
mod impulse;
pub use impulse::FrameImpulse;
mod normal_impact;
pub use normal_impact::{FrameNormalContact, FrameNormalImpact, FrameNormalImpactError};
mod frictional_impact;
pub use frictional_impact::{FrameFrictionalContact, FrameFrictionalImpact, FrameFrictionalImpactError};
/// Sustained planar normal/Coulomb forces through original Newmark motion.
pub mod sustained;
mod modes;
pub use modes::{FrameModalAnalysis, FrameMode, FrameModeStatus};
mod viscosity;
pub use viscosity::{
    FrameMaterialDamping, FrameViscousHeatFractions, FrameViscousPort, FrameViscousSection,
};
mod reference_kinematics;
pub use reference_kinematics::{FrameReferenceKinematics, FrameReferenceStrainMeasures};

/// A section constitutive model for frame elements.
#[derive(Debug, Clone)]
pub enum SectionModel {
    /// Linear elastic `N = EA·ε₀`, `M = EI·κ`.
    Elastic {
        /// Axial rigidity.
        ea: f64,
        /// Flexural rigidity.
        ei: f64,
    },
    /// Frozen-temperature layer expansion and elastic response, retaining the
    /// shared material law instead of replacing it by a stress-free EA/EI pair.
    ThermalElastic(FrameThermalSection),
    /// Narrow free-sided elastic laminate on its original mass-centroid axis.
    LaminateThermal(FrameLaminateSection),
    /// A fiber section (fs-material uniaxial laws per fiber).
    Fiber(Section),
}

impl SectionModel {
    /// Checked constitutive response used by the nonlinear frame solve. Native
    /// J2 fibers retain their full-tensor small-strain bound under chord rotation.
    pub fn try_respond(&self, eps0: f64, kappa: f64) -> Result<SectionState, SolidError> {
        match self {
            Self::Fiber(section) => section.try_respond(eps0, kappa),
            Self::ThermalElastic(section) => section.respond(eps0, kappa),
            Self::LaminateThermal(section) => section.respond(eps0, kappa),
            Self::Elastic { .. } => Ok(self.respond(eps0, kappa)),
        }
    }

    /// Response at `(ε₀, κ)` from the committed state (pure).
    #[must_use]
    pub fn respond(&self, eps0: f64, kappa: f64) -> SectionState {
        match self {
            SectionModel::Elastic { ea, ei } => SectionState {
                n: ea * eps0,
                m: ei * kappa,
                tangent: [[*ea, 0.0], [0.0, *ei]],
            },
            SectionModel::Fiber(s) => s.respond(eps0, kappa),
            SectionModel::ThermalElastic(s) => s.respond(eps0, kappa).unwrap_or(SectionState {
                n: f64::NAN,
                m: f64::NAN,
                tangent: [[f64::NAN; 2]; 2],
            }),
            SectionModel::LaminateThermal(s) => s.respond(eps0, kappa).unwrap_or(SectionState {
                n: f64::NAN,
                m: f64::NAN,
                tangent: [[f64::NAN; 2]; 2],
            }),
        }
    }

    /// Commit the state at `(ε₀, κ)`.
    pub fn commit(&mut self, eps0: f64, kappa: f64) {
        if let SectionModel::Fiber(s) = self {
            s.commit(eps0, kappa);
        }
    }
}

/// Geometric transformation of the element chord.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Geometry {
    /// Small-displacement theory.
    Linear,
    /// Exact chord rotation (large displacement, small strain).
    Corotational,
}

/// Gauss–Lobatto abscissae on `[0, 1]` and weights (sum 1).
fn lobatto(np: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let (t, w): (Vec<f64>, Vec<f64>) = match np {
        3 => (vec![-1.0, 0.0, 1.0], vec![1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0]),
        4 => {
            let a = 1.0 / 5.0f64.sqrt();
            (
                vec![-1.0, -a, a, 1.0],
                vec![1.0 / 6.0, 5.0 / 6.0, 5.0 / 6.0, 1.0 / 6.0],
            )
        }
        5 => {
            let a = (3.0f64 / 7.0).sqrt();
            (
                vec![-1.0, -a, 0.0, a, 1.0],
                vec![0.1, 49.0 / 90.0, 32.0 / 45.0, 49.0 / 90.0, 0.1],
            )
        }
        6 => {
            let (a, b) = (0.765_055_323_929_464_7, 0.285_231_516_480_645_1);
            let (wa, wb) = (0.378_474_956_297_847, 0.554_858_377_035_486_3);
            (
                vec![-1.0, -a, -b, b, a, 1.0],
                vec![1.0 / 15.0, wa, wb, wb, wa, 1.0 / 15.0],
            )
        }
        7 => {
            let (a, b) = (0.830_223_896_278_567, 0.468_848_793_470_714_2);
            let (wa, wb) = (0.276_826_047_361_565_9, 0.431_745_381_209_862_7);
            (
                vec![-1.0, -a, -b, 0.0, b, a, 1.0],
                vec![1.0 / 21.0, wa, wb, 256.0 / 525.0, wb, wa, 1.0 / 21.0],
            )
        }
        _ => return None,
    };
    Some((
        t.iter().map(|x| 0.5 * (x + 1.0)).collect(),
        w.iter().map(|x| 0.5 * x).collect(),
    ))
}

/// Converged element state: basic forces, basic tangent, section
/// deformations.
type BasicState = ([f64; 3], [[f64; 3]; 3], Vec<(f64, f64)>);

/// Global internal force, dense tangent, and per-element trials.
type Assembled = (Vec<f64>, Vec<f64>, Vec<ElementTrial>);

/// Committed element state.
#[derive(Debug, Clone)]
struct ElementCommit {
    q: [f64; 3],
    d: Vec<(f64, f64)>,
    alpha: f64,
}

/// A force-based beam-column between two nodes.
#[derive(Debug, Clone)]
pub struct FrameElement {
    /// Start node.
    pub i: usize,
    /// End node.
    pub j: usize,
    /// Mean reference mass per unit length. Graded members retain their complete
    /// original endpoint profile in the frame mass owner.
    pub mass_per_length: f64,
    /// Cross-section mass moment per length about the out-of-plane centroidal
    /// axis [kg m]. Kept separate from the centerline's orbital inertia.
    rotary_inertia_per_length: f64,
    reference_inertia_profile: Option<FrameInertiaProfile>,
    material_section: Option<ConcentricElasticSection>,
    laminate_thermal: Option<std::sync::Arc<laminate_thermal::FrameLaminateBinding>>,
    transverse_shear: Option<shear::ShearElement>,
    viscous_section: Option<FrameViscousSection>,
    sections: Vec<SectionModel>,
    xi: Vec<f64>,
    w: Vec<f64>,
    l0: f64,
    cos0: f64,
    sin0: f64,
    commit: ElementCommit,
}

/// One element's trial state at a global configuration.
#[derive(Debug, Clone)]
struct ElementTrial {
    q: [f64; 3],
    kb: [[f64; 3]; 3],
    d: Vec<(f64, f64)>,
    alpha: f64,
    /// Global internal force (6) and tangent (6×6).
    p: [f64; 6],
    k: [[f64; 6]; 6],
}

fn inv2(t: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let scale = t[0][0].abs() + t[1][1].abs();
    let mut det = t[0][0] * t[1][1] - t[0][1] * t[1][0];
    let floor = 1e-14 * scale * scale;
    if det.abs() < floor.max(f64::MIN_POSITIVE) {
        det = floor
            .max(f64::MIN_POSITIVE)
            .copysign(if det == 0.0 { 1.0 } else { det });
    }
    [
        [t[1][1] / det, -t[0][1] / det],
        [-t[1][0] / det, t[0][0] / det],
    ]
}

fn inv3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let c = |a: usize, b: usize, c2: usize, d: usize| m[a][b] * m[c2][d] - m[a][d] * m[c2][b];
    Some([
        [
            c(1, 1, 2, 2) / det,
            -c(0, 1, 2, 2) / det,
            c(0, 1, 1, 2) / det,
        ],
        [
            -c(1, 0, 2, 2) / det,
            c(0, 0, 2, 2) / det,
            -c(0, 0, 1, 2) / det,
        ],
        [
            c(1, 0, 2, 1) / det,
            -c(0, 0, 2, 1) / det,
            c(0, 0, 1, 1) / det,
        ],
    ])
}

impl FrameElement {
    /// Basic flexibility interpolation `b(ξ)`: rows (N, M), columns (N, Mᵢ, Mⱼ).
    fn b(xi: f64) -> [[f64; 3]; 2] {
        [[1.0, 0.0, 0.0], [0.0, xi - 1.0, xi]]
    }

    /// Element state determination for trial basic deformations `v`: the
    /// direct iteration from the committed state, falling back to
    /// sub-incrementing `v_c → v` in 2, 4, … 64 substeps (each substep
    /// starting from the previous substep's converged trial state) when the
    /// direct iteration fails — the standard remedy at fiber load reversals.
    fn basic_state(&self, v: [f64; 3]) -> Result<BasicState, SolidError> {
        let first = match self.iterate(self.commit.q, self.commit.d.clone(), v) {
            Ok(s) => return Ok(s),
            Err(e) => e,
        };
        let vc = self.committed_deformation();
        let mut parts = 2usize;
        while parts <= 64 {
            let mut state: Option<BasicState> = None;
            let mut ok = true;
            for k in 1..=parts {
                let t = k as f64 / parts as f64;
                let vk = [
                    vc[0] + t * (v[0] - vc[0]),
                    vc[1] + t * (v[1] - vc[1]),
                    vc[2] + t * (v[2] - vc[2]),
                ];
                let (q0, d0) = match &state {
                    Some((q, _, d)) => (*q, d.clone()),
                    None => (self.commit.q, self.commit.d.clone()),
                };
                if let Ok(s) = self.iterate(q0, d0, vk) {
                    state = Some(s);
                } else {
                    ok = false;
                    break;
                }
            }
            if let (true, Some(s)) = (ok, state) {
                return Ok(s);
            }
            parts *= 2;
        }
        Err(first)
    }

    /// Basic deformations implied by the committed section deformations.
    fn committed_deformation(&self) -> [f64; 3] {
        let mut v = [0.0; 3];
        for (p, &(e0, k0)) in self.commit.d.iter().enumerate() {
            let b = Self::b(self.xi[p]);
            let wl = self.w[p] * self.l0;
            for a in 0..3 {
                v[a] += wl * (b[0][a] * e0 + b[1][a] * k0);
            }
        }
        if let Some(shear) = &self.transverse_shear {
            let rotation = shear.flexibility * (self.commit.q[1] + self.commit.q[2]);
            v[1] += rotation;
            v[2] += rotation;
        }
        v
    }

    /// Neuenhofer–Filippou iteration from a given element state: Newton on
    /// section equilibrium `b(ξ) q = s(d)` and compatibility `v = ∫ bᵀ d`.
    /// The basic-force correction removes the residual deformations
    /// `r = ∫ bᵀ f_s (b q − s)` of the current section unbalance, so every
    /// corrected state is compatible and the section corrections are the
    /// Newton ones. The start need not be balanced: after a law change (a new
    /// temperature) the committed `q` no longer equals the sections' forces.
    #[allow(clippy::too_many_lines)]
    fn iterate(
        &self,
        q0: [f64; 3],
        d0: Vec<(f64, f64)>,
        v: [f64; 3],
    ) -> Result<BasicState, SolidError> {
        let l = self.l0;
        let np = self.xi.len();
        let mut q = q0;
        let mut d = d0;
        let vnorm = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let mut history = Vec::new();
        for _ in 0..100 {
            // Section responses, flexibilities, element flexibility and v_r.
            let mut f = [[0.0; 3]; 3];
            let mut vr = [0.0; 3];
            let mut resp = Vec::with_capacity(np);
            for p in 0..np {
                let s = self.sections[p].try_respond(d[p].0, d[p].1)?;
                let fs = if matches!(
                    &self.sections[p],
                    SectionModel::ThermalElastic(_) | SectionModel::LaminateThermal(_)
                ) {
                    // EA and EI have different dimensions; an EA-based
                    // determinant floor would invent rigidity for thin beams.
                    ductile_damage::section_flexibility(s.tangent).map_err(|_| {
                        SolidError::MaterialRefused {
                            what: "thermal frame section flexibility is singular or unrepresentable".into(),
                        }
                    })?
                } else if matches!(&self.sections[p], SectionModel::Fiber(section)
                    if section.fibers.iter().any(|fiber| matches!(fiber.law, crate::fiber::FiberLaw::DuctileJ2(_))))
                {
                    ductile_damage::section_flexibility(s.tangent)?
                } else {
                    inv2(s.tangent)
                };
                let b = Self::b(self.xi[p]);
                let wl = self.w[p] * l;
                for a in 0..3 {
                    vr[a] += wl * (b[0][a] * d[p].0 + b[1][a] * d[p].1);
                    for c in 0..3 {
                        let mut acc = 0.0;
                        for r in 0..2 {
                            for s2 in 0..2 {
                                acc += b[r][a] * fs[r][s2] * b[s2][c];
                            }
                        }
                        f[a][c] += wl * acc;
                    }
                }
                resp.push((s, fs));
            }
            if let Some(shear) = &self.transverse_shear {
                let rotation = shear.flexibility * (q[1] + q[2]);
                for a in 1..3 {
                    vr[a] += rotation;
                    for c in 1..3 {
                        f[a][c] += shear.flexibility;
                    }
                }
            }
            let kb = inv3(f).ok_or_else(|| SolidError::InternalInvariant {
                what: "singular element flexibility".into(),
            })?;
            // Section unbalance at the current q, and its residual
            // deformations integrated over the element.
            let mut unbal = 0.0f64;
            let mut dscale = 1.0f64;
            let mut roundoff_scale = 0.0f64;
            let mut residual = [0.0; 3];
            for p in 0..np {
                let b = Self::b(self.xi[p]);
                let dn = b[0][0] * q[0];
                let dm = b[1][1] * q[1] + b[1][2] * q[2];
                let (s, fs) = resp[p];
                let (rn, rm) = (dn - s.n, dm - s.m);
                let (re, rk) = (fs[0][0] * rn + fs[0][1] * rm, fs[1][0] * rn + fs[1][1] * rm);
                let wl = self.w[p] * l;
                for a in 0..3 {
                    residual[a] += wl * (b[0][a] * re + b[1][a] * rk);
                }
                unbal = unbal.max((dn - s.n).abs()).max((dm - s.m).abs());
                dscale = dscale.max(dn.abs()).max(dm.abs());
                for row in s.tangent {
                    roundoff_scale = roundoff_scale
                        .max(row[0].abs() * d[p].0.abs() + row[1].abs() * d[p].1.abs());
                }
            }
            let dv: Vec<f64> = (0..3).map(|a| v[a] - vr[a]).collect();
            let dvn = dv.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            history.push(dvn);
            // At complete plastic unloading, stress subtracts retained
            // plastic strain while endpoint force approaches zero. Propagate
            // strain roundoff through the actual section tangent; the strict
            // relative force and independent compatibility gates still apply.
            let force_tolerance = 1e-12 * dscale + 64.0 * f64::EPSILON * roundoff_scale;
            if dvn <= 1e-15 + 1e-13 * vnorm
                && force_tolerance.is_finite()
                && unbal <= force_tolerance
            {
                return Ok((q, kb, d));
            }
            // Compatibility correction net of the residual deformations, then
            // section corrections: Σ wL bᵀ d + shear rotation then equals v.
            for a in 0..3 {
                q[a] += (0..3)
                    .map(|c| kb[a][c] * (dv[c] - residual[c]))
                    .sum::<f64>();
            }
            for p in 0..np {
                let b = Self::b(self.xi[p]);
                let dn = b[0][0] * q[0];
                let dm = b[1][1] * q[1] + b[1][2] * q[2];
                let (s, fs) = resp[p];
                let (rn, rm) = (dn - s.n, dm - s.m);
                d[p].0 += fs[0][0] * rn + fs[0][1] * rm;
                d[p].1 += fs[1][0] * rn + fs[1][1] * rm;
            }
        }
        Err(SolidError::NewtonStalled { history })
    }
}

/// A planar frame model.
#[derive(Debug, Clone)]
pub struct Frame2d {
    nodes: Vec<[f64; 2]>,
    elements: Vec<FrameElement>,
    fixed: Vec<bool>,
    nodal_mass: Vec<f64>,
    point_mass: Vec<f64>,
    mass_formulation: FrameMassFormulation,
    geometry: Geometry,
    u: Vec<f64>,
    vel: Vec<f64>,
    acc: Vec<f64>,
    rayleigh_reference_stiffness: Option<Vec<f64>>,
}

/// One static step record.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticStep {
    /// Load factor reached.
    pub lambda: f64,
    /// Displacements (3 per node: ux, uy, θ).
    pub u: Vec<f64>,
    /// Newton iterations used.
    pub iterations: usize,
}

/// Rayleigh damping `C = a₀M + a₁K₀`. The frame retains the tangent `K₀`
/// from the first admitted transient initialization across subsequent records.
/// This is an authored proportional model, not a material loss law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rayleigh {
    /// Mass-proportional coefficient.
    pub a0: f64,
    /// Initial-stiffness-proportional coefficient.
    pub a1: f64,
}

impl Rayleigh {
    /// Coefficients giving damping ratio `zeta` at circular frequencies
    /// `w1` and `w2`.
    #[must_use]
    pub fn from_modes(zeta: f64, w1: f64, w2: f64) -> Rayleigh {
        Rayleigh {
            a0: zeta * 2.0 * w1 * w2 / (w1 + w2),
            a1: zeta * 2.0 / (w1 + w2),
        }
    }
}

/// A dynamic analysis record.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicHistory {
    /// Times.
    pub t: Vec<f64>,
    /// Displacements per step (3 per node).
    pub u: Vec<Vec<f64>>,
    /// Base shear (sum of horizontal reactions) per step.
    pub base_shear: Vec<f64>,
    /// Cumulative external work (relative formulation), including any sustained load.
    pub input_energy: Vec<f64>,
    /// Kinetic energy.
    pub kinetic_energy: Vec<f64>,
    /// Cumulative damping dissipation.
    pub damping_energy: Vec<f64>,
    /// Cumulative work of the original source-bound axial/bending viscosities.
    /// This is a part of `damping_energy`, not additional dissipated energy.
    pub material_damping_energy: Vec<f64>,
    /// Cumulative work of the separately authored Rayleigh mechanism.
    /// This is a part of `damping_energy`, not additional dissipated energy.
    pub rayleigh_damping_energy: Vec<f64>,
    /// Cumulative internal work (recoverable strain + hysteretic).
    pub internal_work: Vec<f64>,
    /// Newton iterations per step.
    pub iterations: Vec<usize>,
}

impl DynamicHistory {
    /// Largest relative energy-balance error `|E_in − (E_k − E_k0) − E_d − E_int|`
    /// over the record, normalized by the peak input energy.
    #[must_use]
    pub fn energy_balance_error(&self) -> f64 {
        let initial_kinetic = self.kinetic_energy.first().copied().unwrap_or(0.0);
        let peak = self
            .input_energy
            .iter()
            .fold(0.0f64, |m, e| m.max(e.abs()))
            .max(f64::MIN_POSITIVE);
        (0..self.t.len())
            .map(|k| {
                (self.input_energy[k]
                    - (self.kinetic_energy[k] - initial_kinetic)
                    - self.damping_energy[k]
                    - self.internal_work[k])
                    .abs()
            })
            .fold(0.0, f64::max)
            / peak
    }
}

/// The original full damping operators and unpublished reference tangent.
/// Both continuous initialization and instantaneous impulses use this owner.
struct DampingPreparation {
    new_reference: Option<Vec<f64>>,
    rayleigh_matrix: Vec<f64>,
    material_damping: Option<FrameMaterialDamping>,
    cmat: Vec<f64>,
}

/// An original material endpoint prepared by the native thermal trajectory.
/// Private: callers cannot substitute arbitrary force or acceleration histories.
struct DynamicInitialState<'a> {
    internal_force: &'a [f64],
    acceleration: &'a [f64],
}

/// Newton acceptance: the force residual meets `tol`, or the iteration has
/// reached the round-off floor — a correction negligible against the solved
/// coordinate (displacement or acceleration) while within `floor_tol`.
fn newton_done(rn: f64, tol: f64, floor_tol: f64, du_norm: f64, u_norm: f64) -> bool {
    rn <= tol || (rn <= floor_tol && du_norm <= 1e-13 * u_norm.max(1e-30))
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

/// The same bounded backtracking policy for displacement and acceleration
/// coordinates. The trial callback assembles the actual physical position.
fn backtrack<C: FnMut() -> Result<(), SolidError>>(
    state: &[f64],
    correction: &[f64],
    rn: f64,
    checkpoint: &mut C,
    mut trial: impl FnMut(&[f64], &mut C) -> Result<(Assembled, f64), SolidError>,
) -> Result<(Vec<f64>, Assembled), SolidError> {
    let mut alpha = 1.0f64;
    let mut last_err = None;
    for _ in 0..10 {
        checkpoint()?;
        let candidate: Vec<f64> = state
            .iter()
            .zip(correction)
            .map(|(a, b)| a + alpha * b)
            .collect();
        match trial(&candidate, checkpoint) {
            Ok((asm, residual)) => {
                if residual < rn || alpha <= 1.0 / 512.0 {
                    return Ok((candidate, asm));
                }
            }
            Err(e) => last_err = Some(e),
        }
        alpha *= 0.5;
    }
    Err(last_err.unwrap_or(SolidError::NewtonStalled { history: vec![rn] }))
}

/// Dense LU solve (partial pivoting). `None` if singular.
fn lu_solve(a: &[f64], n: usize, b: &[f64]) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut x = b.to_vec();
    let scale = m.iter().fold(0.0f64, |s, v| s.max(v.abs()));
    if !(scale > 0.0) {
        return None;
    }
    for col in 0..n {
        let mut piv = col;
        for r in (col + 1)..n {
            if m[r * n + col].abs() > m[piv * n + col].abs() {
                piv = r;
            }
        }
        if m[piv * n + col].abs() <= 1e-15 * scale {
            return None;
        }
        if piv != col {
            for k in 0..n {
                m.swap(col * n + k, piv * n + k);
            }
            x.swap(col, piv);
        }
        let dg = m[col * n + col];
        for r in (col + 1)..n {
            let f = m[r * n + col] / dg;
            if f == 0.0 {
                continue;
            }
            for k in col..n {
                m[r * n + k] -= f * m[col * n + k];
            }
            x[r] -= f * x[col];
        }
    }
    for r in (0..n).rev() {
        let mut s = x[r];
        for k in (r + 1)..n {
            s -= m[r * n + k] * x[k];
        }
        x[r] = s / m[r * n + r];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

impl Frame2d {
    /// An empty frame with the given geometric transformation.
    #[must_use]
    pub fn new(geometry: Geometry) -> Frame2d {
        Self::with_mass_formulation(geometry, FrameMassFormulation::Lumped)
    }

    /// Create a frame with a fixed element-inertia formulation. Consistent mass
    /// uses the original geometry and Euler–Bernoulli interpolation, including
    /// supplied cross-section rotary inertia (Rayleigh beam kinematics). It
    /// does not rotate with a deformed chord.
    #[must_use]
    pub fn with_mass_formulation(
        geometry: Geometry,
        mass_formulation: FrameMassFormulation,
    ) -> Frame2d {
        Frame2d {
            nodes: Vec::new(),
            elements: Vec::new(),
            fixed: Vec::new(),
            nodal_mass: Vec::new(),
            point_mass: Vec::new(),
            mass_formulation,
            geometry,
            u: Vec::new(),
            vel: Vec::new(),
            acc: Vec::new(),
            rayleigh_reference_stiffness: None,
        }
    }

    /// Add a node; returns its index.
    pub fn add_node(&mut self, x: f64, y: f64) -> usize {
        self.reset_rayleigh_reference();
        self.nodes.push([x, y]);
        self.fixed.extend([false; 3]);
        self.nodal_mass.extend([0.0; 3]);
        self.point_mass.extend([0.0; 3]);
        self.u.extend([0.0; 3]);
        self.vel.extend([0.0; 3]);
        self.acc.extend([0.0; 3]);
        self.nodes.len() - 1
    }

    /// Freeze requested DOFs (`[ux, uy, θ]`) at their current displacement.
    ///
    /// Their accepted velocity and acceleration are set to zero. Adding a
    /// support after motion is a kinematic boundary reset, not a resolved
    /// impact or an impulse/work receipt. False entries retain existing support
    /// conditions and do not alter the corresponding state.
    pub fn fix(&mut self, node: usize, dofs: [bool; 3]) {
        for k in 0..3 {
            if dofs[k] {
                let d = 3 * node + k;
                self.fixed[d] = true;
                self.vel[d] = 0.0;
                self.acc[d] = 0.0;
            }
        }
    }

    /// Remove the supports of the requested DOFs (`[ux, uy, θ]`), the
    /// counterpart of [`Self::fix`], which only adds them.
    ///
    /// A released DOF keeps its accepted displacement, velocity and
    /// acceleration; [`Self::fix`] set the last two to zero when the support
    /// was added. Its support reaction is not carried over, so the next step
    /// resolves the new equilibrium; removing a support is a boundary change,
    /// not a work receipt. False entries retain existing support conditions.
    pub fn release(&mut self, node: usize, dofs: [bool; 3]) {
        for (k, &free) in dofs.iter().enumerate() {
            if free {
                self.fixed[3 * node + k] = false;
            }
        }
    }

    /// Add a lumped mass to a node's translational DOFs.
    pub fn add_mass(&mut self, node: usize, mass: f64) {
        self.nodal_mass[3 * node] += mass;
        self.nodal_mass[3 * node + 1] += mass;
        self.point_mass[3 * node] += mass;
        self.point_mass[3 * node + 1] += mass;
    }

    /// Add a force-based element with `np` Gauss–Lobatto sections built by
    /// `make_section`; returns its index. This raw-coefficient path specifies
    /// centerline mass only, with zero cross-section rotary inertia. Use
    /// [`Self::add_element_with_rotary_inertia`] when the section mass moment is
    /// known, or [`Self::add_material_element`] to derive it from source layers.
    ///
    /// # Errors
    /// [`SolidError::InvalidInput`] for unknown nodes, coincident nodes, an
    /// unsupported `np` (3..=7), or non-finite mass.
    pub fn add_element(
        &mut self,
        i: usize,
        j: usize,
        np: usize,
        mass_per_length: f64,
        make_section: &dyn Fn() -> SectionModel,
    ) -> Result<usize, SolidError> {
        self.add_element_with_rotary_inertia(i, j, np, mass_per_length, 0.0, make_section)
    }

    /// Add a member with explicit centerline mass [kg/m] and cross-section
    /// rotary inertia per length [kg m]. The latter is `integral(rho*y^2 dA)`
    /// about the section's out-of-plane centroidal axis, not `rho*A*L^2/12`:
    /// centerline orbital inertia is already integrated by the mass owner.
    ///
    /// Consistent mass integrates the squared derivative of the cubic Hermite
    /// transverse velocity, retaining its translation/rotation cross terms.
    /// Lumped mass places half the section spin inventory at each endpoint.
    /// Neither path supplies shear deformation or finite-rotation inertia.
    ///
    /// # Errors
    /// Invalid geometry, nodes, section count or negative/nonrepresentable
    /// inertia. Positive rotary inertia requires positive line mass. Refusal
    /// leaves the frame unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn add_element_with_rotary_inertia(
        &mut self,
        i: usize,
        j: usize,
        np: usize,
        mass_per_length: f64,
        rotary_inertia_per_length: f64,
        make_section: &dyn Fn() -> SectionModel,
    ) -> Result<usize, SolidError> {
        self.add_element_with_reference_inertia(
            i,
            j,
            np,
            mass_per_length,
            rotary_inertia_per_length,
            None,
            make_section,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn add_element_with_reference_inertia(
        &mut self,
        i: usize,
        j: usize,
        np: usize,
        mass_per_length: f64,
        rotary_inertia_per_length: f64,
        reference_inertia_profile: Option<FrameInertiaProfile>,
        make_section: &dyn Fn() -> SectionModel,
    ) -> Result<usize, SolidError> {
        if i >= self.nodes.len() || j >= self.nodes.len() || i == j {
            return Err(SolidError::InvalidInput {
                what: format!("element nodes ({i}, {j}) invalid"),
            });
        }
        let (xi, w) = lobatto(np).ok_or_else(|| SolidError::InvalidInput {
            what: format!("{np} Lobatto points unsupported (3..=7)"),
        })?;
        if !(mass_per_length.is_finite() && mass_per_length >= 0.0)
            || !rotary_inertia_per_length.is_finite()
            || rotary_inertia_per_length < 0.0
            || (reference_inertia_profile.is_none()
                && mass_per_length == 0.0
                && rotary_inertia_per_length != 0.0)
        {
            return Err(SolidError::InvalidInput {
                what: "line mass and sectional rotary inertia must be finite and nonnegative; spin requires mass".into(),
            });
        }
        let (a, b) = (self.nodes[i], self.nodes[j]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l0 = dx.hypot(dy);
        if !l0.is_finite() || l0 <= 0.0 {
            return Err(SolidError::InvalidInput {
                what: "element length must be finite and positive".into(),
            });
        }
        let inventory = match reference_inertia_profile {
            Some(profile) => profile.nodal_inventory(l0)?,
            None => {
                let half = 0.5 * mass_per_length * l0;
                let half_spin = 0.5 * rotary_inertia_per_length * l0;
                [[half, half_spin]; 2]
            }
        };
        if inventory.iter().any(|&[mass, spin]| {
            !mass.is_finite()
                || !spin.is_finite()
                || (mass_per_length > 0.0 && mass <= 0.0)
                || (rotary_inertia_per_length > 0.0 && spin <= 0.0)
        })
            || [i, j].iter().enumerate().any(|(end, &node)| {
                let [mass, spin] = inventory[end];
                [mass, mass, spin]
                    .iter()
                    .enumerate()
                    .any(|(axis, value)| {
                        let current = self.nodal_mass[3 * node + axis];
                        !current.is_finite() || current < 0.0 || !(current + value).is_finite()
                    })
            })
        {
            return Err(SolidError::InvalidInput {
                what: "member and accumulated nodal inertia must be representable".into(),
            });
        }
        for (end, node) in [i, j].into_iter().enumerate() {
            self.nodal_mass[3 * node] += inventory[end][0];
            self.nodal_mass[3 * node + 1] += inventory[end][0];
            self.nodal_mass[3 * node + 2] += inventory[end][1];
        }
        self.elements.push(FrameElement {
            i,
            j,
            mass_per_length,
            rotary_inertia_per_length,
            reference_inertia_profile,
            material_section: None,
            laminate_thermal: None,
            transverse_shear: None,
            viscous_section: None,
            sections: (0..np).map(|_| make_section()).collect(),
            commit: ElementCommit {
                q: [0.0; 3],
                d: vec![(0.0, 0.0); np],
                alpha: 0.0,
            },
            xi,
            w,
            l0,
            cos0: dx / l0,
            sin0: dy / l0,
        });
        self.reset_rayleigh_reference();
        Ok(self.elements.len() - 1)
    }

    /// Add a perfectly bonded circular or concentric layered member using its
    /// original source-resolved section. The common section owner supplies
    /// `EA = sum(E A)`, `EI = sum(E I)`, line mass `sum(rho A)`, and sectional
    /// rotary inertia per length `sum(rho I)` together;
    /// there are no independently authored stiffness or mass overrides.
    ///
    /// Every layer's source bundle and physical state remain attached to the
    /// element. Static equilibrium, gravity through [`Self::inertial_forces`],
    /// modes and Newmark dynamics use the same original frame solver. Layers
    /// may differ in material and temperature; no average material is invented.
    /// The selected state describes a new stress-free reference specimen, not
    /// a live temperature update, free expansion or material-exchange event.
    ///
    /// Elastic coefficients use the shared material policy at their retained
    /// typed environment and have no explicit frequency restriction. Unowned
    /// mechanical/rate dependence refuses; a sampled frequency response or bounded
    /// frequency claim needs a separately band-limited dynamics model.
    /// Existing planar Euler–Bernoulli and reference-inertia limits apply.
    ///
    /// # Errors
    /// Unsupported source dependence, invalid geometry or Lobatto count, or
    /// unrepresentable member/nodal mass. Refusal leaves the frame unchanged.
    pub fn add_material_element(
        &mut self,
        i: usize,
        j: usize,
        np: usize,
        section: ConcentricElasticSection,
    ) -> Result<usize, SolidError> {
        let mut rotary_inertia_per_length = 0.0;
        for (index, geometry) in section.layer_integrals().iter().enumerate() {
            let properties = section.elastic_source_properties(index).map_err(|error| {
                SolidError::MaterialRefused {
                    what: error.to_string(),
                }
            })?;
            for property in properties {
                let name = property.requirement().name();
                let refused = || SolidError::MaterialRefused {
                    what: format!(
                        "frame layer {index} property {name} needs a frozen elastic coefficient without a frequency restriction"
                    ),
                };
                if !property.is_constant_at_fixed_environment()
                    || property
                        .angular_frequency_band_rad_s()
                        .map_err(|_| refused())?
                        .is_some()
                {
                    return Err(refused());
                }
            }
            let contribution = geometry.density_kg_m3() * geometry.second_moment_m4();
            rotary_inertia_per_length += contribution;
            if !contribution.is_finite()
                || contribution <= 0.0
                || !rotary_inertia_per_length.is_finite()
            {
                return Err(SolidError::MaterialRefused {
                    what: format!(
                        "frame layer {index} has unrepresentable sectional rotary inertia"
                    ),
                });
            }
        }
        // Check the values before the original mutating constructor. It keeps
        // the reference mass in both nodal and consistent representations, so
        // neither may receive an overflowing or underflowed material inventory.
        let [Some(a), Some(b)] = [self.nodes.get(i), self.nodes.get(j)] else {
            return Err(SolidError::InvalidInput {
                what: format!("element nodes ({i}, {j}) invalid"),
            });
        };
        let length = (b[0] - a[0]).hypot(b[1] - a[1]);
        let mass = section.line_density_kg_m() * length;
        let half = 0.5 * section.line_density_kg_m() * length;
        if !length.is_finite()
            || length <= 0.0
            || !mass.is_finite()
            || half <= 0.0
            || [i, j].iter().any(|&node| {
                [0, 1].iter().any(|&axis| {
                    let current = self.nodal_mass[3 * node + axis];
                    !current.is_finite() || current < 0.0 || !(current + half).is_finite()
                })
            })
        {
            return Err(SolidError::InvalidInput {
                what: "material frame needs finite positive length and representable member/nodal mass".into(),
            });
        }
        let make_section = || SectionModel::Elastic {
            ea: section.axial_stiffness_n(),
            ei: section.bending_stiffness_n_m2(),
        };
        let element = self.add_element_with_rotary_inertia(
            i,
            j,
            np,
            section.line_density_kg_m(),
            rotary_inertia_per_length,
            &make_section,
        )?;
        self.elements[element].material_section = Some(section);
        Ok(element)
    }

    /// Original immutable source/geometry bundle for a material-defined member.
    /// Raw-coefficient members and unknown element indices return `None`.
    #[must_use]
    pub fn material_section(&self, element: usize) -> Option<&ConcentricElasticSection> {
        self.elements.get(element)?.material_section.as_ref()
    }

    /// Number of DOFs (3 per node).
    #[must_use]
    pub fn ndof(&self) -> usize {
        3 * self.nodes.len()
    }

    /// Number of original members, including every material/section family.
    /// Coupled owners use this count to require a complete physical inventory.
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.elements.len()
    }

    /// Committed displacements.
    #[must_use]
    pub fn displacements(&self) -> &[f64] {
        &self.u
    }

    /// Committed generalized velocities relative to the base. Each node stores
    /// `(v_x, v_y, angular_velocity)` in m/s, m/s and rad/s.
    #[must_use]
    pub fn velocities(&self) -> &[f64] {
        &self.vel
    }

    /// Committed generalized accelerations relative to the base. Each node
    /// stores `(a_x, a_y, angular_acceleration)` in m/s², m/s² and rad/s².
    #[must_use]
    pub fn accelerations(&self) -> &[f64] {
        &self.acc
    }

    /// Committed basic forces `[N, Mᵢ, Mⱼ]` of an element.
    #[must_use]
    pub fn element_forces(&self, e: usize) -> [f64; 3] {
        self.elements[e].commit.q
    }

    /// Committed section deformations `(ε₀, κ)` of an element.
    #[must_use]
    pub fn section_deformations(&self, e: usize) -> &[(f64, f64)] {
        &self.elements[e].commit.d
    }

    fn element_trial(&self, e: &FrameElement, u: &[f64]) -> Result<ElementTrial, SolidError> {
        let dofs = [
            3 * e.i,
            3 * e.i + 1,
            3 * e.i + 2,
            3 * e.j,
            3 * e.j + 1,
            3 * e.j + 2,
        ];
        // Remove the common translation before rotating or adding the
        // reference chord. Forming `L*c + u_j - u_i` first can discard the
        // entire strain-carrying chord at large absolute translations. Keep
        // nodal rotations: their difference from the chord angle is bending.
        let ue = [
            0.0,
            0.0,
            u[dofs[2]],
            u[dofs[3]] - u[dofs[0]],
            u[dofs[4]] - u[dofs[1]],
            u[dofs[5]],
        ];
        let (c, s, ln, alpha) = match self.geometry {
            Geometry::Linear => (e.cos0, e.sin0, e.l0, 0.0),
            Geometry::Corotational => {
                let dx = e.l0.mul_add(e.cos0, ue[3]);
                let dy = e.l0.mul_add(e.sin0, ue[4]);
                let ln = dx.hypot(dy);
                if !ln.is_finite() || ln <= 0.0 {
                    return Err(SolidError::InvalidInput {
                        what: "current frame chord must have finite positive length".into(),
                    });
                }
                let (c, s) = (dx / ln, dy / ln);
                // Rigid chord rotation relative to the initial chord,
                // unwrapped to the branch nearest the committed angle.
                let raw = (e.cos0 * s - e.sin0 * c).atan2(e.cos0 * c + e.sin0 * s);
                let two_pi = 2.0 * std::f64::consts::PI;
                let k = ((e.commit.alpha - raw) / two_pi).round();
                (c, s, ln, raw + k * two_pi)
            }
        };
        let r = [-c, -s, 0.0, c, s, 0.0];
        let z = [s, -c, 0.0, -s, c, 0.0];
        let mut bmat = [[0.0; 6]; 3];
        bmat[0] = r;
        for k in 0..6 {
            bmat[1][k] = -z[k] / ln;
            bmat[2][k] = -z[k] / ln;
        }
        bmat[1][2] += 1.0;
        bmat[2][5] += 1.0;
        let v = match self.geometry {
            Geometry::Linear => {
                let mut v = [0.0; 3];
                for a in 0..3 {
                    v[a] = (0..6).map(|k| bmat[a][k] * ue[k]).sum();
                }
                v
            }
            Geometry::Corotational => [ln - e.l0, ue[2] - alpha, ue[5] - alpha],
        };
        let (q, kb, d) = e.basic_state(v)?;
        let mut p = [0.0; 6];
        let mut k = [[0.0; 6]; 6];
        for a in 0..6 {
            p[a] = (0..3).map(|m| bmat[m][a] * q[m]).sum();
            for b in 0..6 {
                let mut acc = 0.0;
                for m in 0..3 {
                    for n in 0..3 {
                        acc += bmat[m][a] * kb[m][n] * bmat[n][b];
                    }
                }
                k[a][b] = acc;
            }
        }
        if self.geometry == Geometry::Corotational {
            let mm = (q[1] + q[2]) / (ln * ln);
            for a in 0..6 {
                for b in 0..6 {
                    k[a][b] += q[0] / ln * z[a] * z[b] + mm * (r[a] * z[b] + z[a] * r[b]);
                }
            }
        }
        Ok(ElementTrial {
            q,
            kb,
            d,
            alpha,
            p,
            k,
        })
    }

    /// Internal force vector, tangent (dense row-major) and element trials.
    fn assemble(&self, u: &[f64]) -> Result<Assembled, SolidError> {
        self.assemble_controlled(u, &mut || Ok(()))
    }

    fn assemble_controlled(
        &self,
        u: &[f64],
        checkpoint: &mut impl FnMut() -> Result<(), SolidError>,
    ) -> Result<Assembled, SolidError> {
        let n = self.ndof();
        let mut f = vec![0.0; n];
        let mut kg = vec![0.0; n * n];
        let mut trials = Vec::with_capacity(self.elements.len());
        for e in &self.elements {
            checkpoint()?;
            let t = self.element_trial(e, u)?;
            let dofs = [
                3 * e.i,
                3 * e.i + 1,
                3 * e.i + 2,
                3 * e.j,
                3 * e.j + 1,
                3 * e.j + 2,
            ];
            for a in 0..6 {
                f[dofs[a]] += t.p[a];
                for b in 0..6 {
                    kg[dofs[a] * n + dofs[b]] += t.k[a][b];
                }
            }
            trials.push(t);
        }
        Ok((f, kg, trials))
    }

    fn commit_trials(&mut self, trials: Vec<ElementTrial>) {
        for (e, t) in self.elements.iter_mut().zip(trials) {
            for (p, &(e0, k0)) in t.d.iter().enumerate() {
                e.sections[p].commit(e0, k0);
            }
            e.commit = ElementCommit {
                q: t.q,
                d: t.d,
                alpha: t.alpha,
            };
            let _ = t.kb;
        }
    }

    /// Solve `K Δu = r` on the free DOFs (fixed DOFs get zero).
    fn solve_free(&self, k: &[f64], r: &[f64]) -> Option<Vec<f64>> {
        let n = self.ndof();
        let free: Vec<usize> = (0..n).filter(|&d| !self.fixed[d]).collect();
        let nf = free.len();
        let mut kf = vec![0.0; nf * nf];
        for (a, &da) in free.iter().enumerate() {
            for (b, &db) in free.iter().enumerate() {
                kf[a * nf + b] = k[da * n + db];
            }
        }
        let rf: Vec<f64> = free.iter().map(|&d| r[d]).collect();
        let x = lu_solve(&kf, nf, &rf)?;
        let mut out = vec![0.0; n];
        for (a, &d) in free.iter().enumerate() {
            out[d] = x[a];
        }
        Some(out)
    }

    fn free_norm(&self, r: &[f64]) -> f64 {
        r.iter()
            .enumerate()
            .filter(|(d, _)| !self.fixed[*d])
            .fold(0.0f64, |m, (_, v)| m.max(v.abs()))
    }

    /// Backtracking line search along `du` on the residual norm returned by
    /// `residual`: the first step length in 1, ½, … that decreases the norm
    /// below `rn`, or the smallest tried (2⁻⁹) so Newton can still leave a
    /// kink. Fiber laws are non-smooth at reversals and at the concrete
    /// tension cut-off (zero tangent at zero strain), where full Newton steps
    /// overshoot and cycle.
    fn line_search_controlled(
        &self,
        u: &[f64],
        du: &[f64],
        rn: f64,
        residual: impl Fn(&[f64], &Assembled) -> f64,
        checkpoint: &mut impl FnMut() -> Result<(), SolidError>,
    ) -> Result<(Vec<f64>, Assembled), SolidError> {
        backtrack(u, du, rn, checkpoint, |ut, checkpoint| {
            let asm = self.assemble_controlled(ut, checkpoint)?;
            let norm = residual(ut, &asm);
            Ok((asm, norm))
        })
    }

    /// Load-controlled static analysis: apply `load` (one entry per DOF) in
    /// `steps` equal increments of the load factor, Newton at each.
    ///
    /// # Errors
    /// [`SolidError::NewtonStalled`] if an increment fails to converge
    /// (refine `steps`); [`SolidError::InvalidInput`] on a wrong-length load.
    pub fn static_load(
        &mut self,
        load: &[f64],
        steps: usize,
    ) -> Result<Vec<StaticStep>, SolidError> {
        self.require_untimed_materials()?;
        self.static_load_controlled(load, steps, &mut || Ok(()))
    }

    /// Native load-controlled equilibrium with cancellation inside the original
    /// assembly, Newton and line-search work. Like [`Self::static_load`], completed
    /// load increments remain accepted if a later increment fails or cancels.
    /// A coupled transaction should therefore solve on its private frame trial.
    pub fn static_load_with_cx(
        &mut self,
        load: &[f64],
        steps: usize,
        cx: &fs_exec::Cx<'_>,
    ) -> Result<Vec<StaticStep>, SolidError> {
        self.require_untimed_materials()?;
        self.static_load_controlled(load, steps, &mut || {
            cx.checkpoint().map_err(|_| SolidError::Cancelled)
        })
    }

    fn static_load_controlled(
        &mut self,
        load: &[f64],
        steps: usize,
        checkpoint: &mut impl FnMut() -> Result<(), SolidError>,
    ) -> Result<Vec<StaticStep>, SolidError> {
        self.static_load_observed(load, steps, checkpoint, &mut |_| Ok(()))
    }

    fn static_load_observed(
        &mut self,
        load: &[f64],
        steps: usize,
        checkpoint: &mut impl FnMut() -> Result<(), SolidError>,
        accepted: &mut (impl FnMut(&Self) -> Result<(), SolidError> + ?Sized),
    ) -> Result<Vec<StaticStep>, SolidError> {
        checkpoint()?;
        let n = self.ndof();
        if load.len() != n || steps == 0 {
            return Err(SolidError::InvalidInput {
                what: "load vector length must equal ndof and steps ≥ 1".into(),
            });
        }
        let pref = load.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1.0);
        let mut out = Vec::with_capacity(steps);
        for step in 1..=steps {
            checkpoint()?;
            let lambda = step as f64 / steps as f64;
            let p: Vec<f64> = load.iter().map(|v| lambda * v).collect();
            let mut u = self.u.clone();
            let mut history = Vec::new();
            let mut done = None;
            let (mut f, mut k, mut trials) = self.assemble_controlled(&u, checkpoint)?;
            for it in 0..60 {
                checkpoint()?;
                let r: Vec<f64> = (0..n).map(|d| p[d] - f[d]).collect();
                let rn = self.free_norm(&r);
                history.push(rn);
                if rn <= 1e-9 * pref {
                    done = Some((it, trials));
                    break;
                }
                let du = self
                    .solve_free(&k, &r)
                    .ok_or_else(|| SolidError::NewtonStalled {
                        history: history.clone(),
                    })?;
                if newton_done(rn, 1e-9 * pref, 1e-6 * pref, inf_norm(&du), inf_norm(&u)) {
                    done = Some((it, trials));
                    break;
                }
                let residual = |_: &[f64], a: &Assembled| -> f64 {
                    let rr: Vec<f64> = (0..n).map(|d| p[d] - a.0[d]).collect();
                    self.free_norm(&rr)
                };
                let (ut, asm) = self.line_search_controlled(&u, &du, rn, residual, checkpoint)?;
                u = ut;
                (f, k, trials) = asm;
            }
            let Some((iterations, trials)) = done else {
                return Err(SolidError::NewtonStalled { history });
            };
            checkpoint()?;
            self.u = u;
            self.commit_trials(trials);
            accepted(self)?;
            out.push(StaticStep {
                lambda,
                u: self.u.clone(),
                iterations,
            });
        }
        Ok(out)
    }

    /// Displacement-controlled static analysis (pushover): scale the
    /// reference load pattern `pattern` so DOF `control` reaches each of
    /// `targets` in turn (bordered Newton; captures softening branches a
    /// load-controlled run cannot).
    ///
    /// # Errors
    /// [`SolidError`] on bad input or a non-converging increment.
    pub fn displacement_control(
        &mut self,
        pattern: &[f64],
        control: usize,
        targets: &[f64],
    ) -> Result<Vec<StaticStep>, SolidError> {
        self.require_untimed_materials()?;
        self.displacement_control_observed(
            pattern, control, targets, &mut || Ok(()), &mut |_| Ok(()),
        )
    }

    fn displacement_control_observed(
        &mut self,
        pattern: &[f64],
        control: usize,
        targets: &[f64],
        checkpoint: &mut impl FnMut() -> Result<(), SolidError>,
        accepted: &mut (impl FnMut(&Self) -> Result<(), SolidError> + ?Sized),
    ) -> Result<Vec<StaticStep>, SolidError> {
        checkpoint()?;
        let n = self.ndof();
        if pattern.len() != n || control >= n || self.fixed[control] {
            return Err(SolidError::InvalidInput {
                what: "pattern length, or control DOF free and in range".into(),
            });
        }
        let pref = pattern.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1.0);
        let mut lambda = 0.0f64;
        let mut out = Vec::with_capacity(targets.len());
        for &target in targets {
            checkpoint()?;
            let mut u = self.u.clone();
            let mut history = Vec::new();
            let mut done = None;
            for it in 0..60 {
                let (f, k, trials) = self.assemble_controlled(&u, checkpoint)?;
                let r: Vec<f64> = (0..n).map(|d| lambda * pattern[d] - f[d]).collect();
                let rn = self.free_norm(&r);
                let gap = target - u[control];
                history.push(rn + gap.abs());
                if rn <= 1e-9 * pref * lambda.abs().max(1.0)
                    && gap.abs() <= 1e-12 * (1.0 + target.abs())
                {
                    done = Some((it, trials));
                    break;
                }
                let ut = self
                    .solve_free(&k, pattern)
                    .ok_or_else(|| SolidError::NewtonStalled {
                        history: history.clone(),
                    })?;
                let ur = self
                    .solve_free(&k, &r)
                    .ok_or_else(|| SolidError::NewtonStalled {
                        history: history.clone(),
                    })?;
                if ut[control].abs() < 1e-300 {
                    return Err(SolidError::NewtonStalled { history });
                }
                let dl = (gap - ur[control]) / ut[control];
                let step: Vec<f64> = (0..n).map(|d| ur[d] + dl * ut[d]).collect();
                let scale = pref * lambda.abs().max(1.0);
                if gap.abs() <= 1e-12 * (1.0 + target.abs())
                    && newton_done(
                        rn,
                        1e-9 * scale,
                        1e-6 * scale,
                        inf_norm(&step),
                        inf_norm(&u),
                    )
                {
                    done = Some((it, trials));
                    break;
                }
                lambda += dl;
                for d in 0..n {
                    u[d] += step[d];
                }
            }
            let Some((iterations, trials)) = done else {
                return Err(SolidError::NewtonStalled { history });
            };
            checkpoint()?;
            self.u = u;
            self.commit_trials(trials);
            accepted(self)?;
            out.push(StaticStep {
                lambda,
                u: self.u.clone(),
                iterations,
            });
        }
        Ok(out)
    }

    /// Free DOFs carrying mass (the dynamic DOFs) and the massless free ones.
    fn mass_partition(&self, mass: &mass::MassMatrix) -> (Vec<usize>, Vec<usize>) {
        let n = self.ndof();
        let free: Vec<usize> = (0..n).filter(|&d| !self.fixed[d]).collect();
        let massive = free
            .iter()
            .copied()
            .filter(|&d| mass.entry(d, d) > 0.0)
            .collect();
        let massless = free
            .iter()
            .copied()
            .filter(|&d| mass.entry(d, d) <= 0.0)
            .collect();
        (massive, massless)
    }

    // A compressed/softening reference tangent can be indefinite even with
    // nonnegative Rayleigh coefficients. Test the actual free-coordinate C,
    // not K alone: mass damping may legitimately restore nonnegative work.
    fn admit_damping_matrix(&self, matrix: &[f64]) -> Result<(), SolidError> {
        let invalid = || SolidError::InvalidInput {
            what: "frame damping has a negative or unresolved dissipative direction".into(),
        };
        let n = self.ndof();
        let free: Vec<usize> = (0..n).filter(|&i| !self.fixed[i]).collect();
        let mut active = Vec::with_capacity(free.len());
        for &i in &free {
            let diagonal = matrix[i * n + i];
            if diagonal < 0.0 {
                return Err(invalid());
            }
            if diagonal == 0.0 {
                // A PSD matrix's zero diagonal implies an exactly zero row.
                if free
                    .iter()
                    .any(|&j| matrix[i * n + j] != 0.0 || matrix[j * n + i] != 0.0)
                {
                    return Err(invalid());
                }
            } else {
                active.push((i, diagonal.sqrt()));
            }
        }
        let dimension = active.len();
        if dimension == 0 {
            return Ok(());
        }
        // Congruence scaling removes coordinate units and disparate diagonal
        // magnitudes. The shift is ONLY an arithmetic sign-resolution allowance
        // in this scratch factorization; physical forces and work use the
        // original unshifted C. Semidefinite/rigid directions remain legal.
        let tolerance = 64.0 * f64::EPSILON * dimension as f64;
        let mut scaled = vec![0.0; dimension * dimension];
        for (i, &(row, sr)) in active.iter().enumerate() {
            scaled[i * dimension + i] = 1.0 + tolerance;
            for (j, &(column, sc)) in active[..i].iter().enumerate() {
                let lower = matrix[row * n + column] / sr / sc;
                let upper = matrix[column * n + row] / sr / sc;
                if !lower.is_finite()
                    || !upper.is_finite()
                    || (lower - upper).abs() > tolerance * lower.abs().max(upper.abs()).max(1.0)
                {
                    return Err(invalid());
                }
                let value = 0.5 * lower + 0.5 * upper;
                scaled[i * dimension + j] = value;
                scaled[j * dimension + i] = value;
            }
        }
        fs_la::factor::cholesky(&scaled, dimension)
            .map(|_| ())
            .map_err(|_| invalid())
    }

    /// Explicitly choose a new reference tangent for the next admitted
    /// transient initialization. This changes the authored stiffness-proportional
    /// damping model; it does not reset displacement, velocity or material history.
    ///
    /// Ordinary continuation, cloning and static loading retain the original
    /// reference. Adding a node or a member invalidates it automatically because
    /// the structural operator changes. New point masses enter the current
    /// mass-proportional term; added supports restrict the same full reference.
    pub fn reset_rayleigh_reference(&mut self) {
        self.rayleigh_reference_stiffness = None;
    }

    fn prepare_damping(
        &self,
        m: &mass::MassMatrix,
        damping: Rayleigh,
        dt: f64,
    ) -> Result<DampingPreparation, SolidError> {
        if !dt.is_finite()
            || dt <= 0.0
            || !damping.a0.is_finite()
            || damping.a0 < 0.0
            || !damping.a1.is_finite()
            || damping.a1 < 0.0
        {
            return Err(SolidError::InvalidInput {
                what: "frame dynamics requires a finite positive continuation clock and nonnegative finite Rayleigh coefficients".into(),
            });
        }
        let n = self.ndof();
        // Capture once, after any static preload. Reassembling this tangent
        // on every call changes physical damping when a nonlinear record is
        // split or resumed after a failed step.
        let new_reference = if self.rayleigh_reference_stiffness.is_none() {
            Some(self.assemble(&self.u)?.1)
        } else {
            None
        };
        let k0 = self
            .rayleigh_reference_stiffness
            .as_ref()
            .or(new_reference.as_ref())
            .expect("existing or newly assembled Rayleigh reference");
        let rayleigh_matrix: Vec<f64> = (0..n * n)
            .map(|idx| {
                let (i, j) = (idx / n, idx % n);
                damping.a1 * k0[idx] + damping.a0 * m.entry(i, j)
            })
            .collect();
        let material_damping = self.material_damping_operator()?;
        if let Some(operator) = &material_damping {
            operator.admit_timestep(dt)?;
        }
        let material_matrix = material_damping.as_ref().map(FrameMaterialDamping::entries);
        let cmat: Vec<f64> = rayleigh_matrix
            .iter()
            .enumerate()
            .map(|(i, value)| value + material_matrix.as_ref().map_or(0.0, |matrix| matrix[i]))
            .collect();
        if cmat.iter().any(|value| !value.is_finite()) {
            return Err(SolidError::InvalidInput {
                what: "combined frame damping is unrepresentable".into(),
            });
        }
        if damping.a1 > 0.0 {
            self.admit_damping_matrix(&cmat)?;
        }
        Ok(DampingPreparation {
            new_reference,
            rayleigh_matrix,
            material_damping,
            cmat,
        })
    }

    /// Implicit Newmark-β (average acceleration, γ = ½, β = ¼) response to a
    /// uniform base acceleration record `ground` (sampled every `dt`) acting
    /// along the global direction `(dir_x, dir_y)`, with authored Rayleigh
    /// damping and any attached source-derived section viscosity. Displacements
    /// are RELATIVE to the base. Material and Rayleigh losses remain separate.
    /// No sustained nodal load is applied: use [`Self::newmark_with_load`] to
    /// retain gravity or another static preload during the record.
    ///
    /// # Errors
    /// [`SolidError::NewtonStalled`] if a step fails (reduce `dt`).
    pub fn newmark(
        &mut self,
        ground: &[f64],
        dt: f64,
        dir: (f64, f64),
        damping: Rayleigh,
    ) -> Result<DynamicHistory, SolidError> {
        self.newmark_with_load(ground, dt, dir, damping, &vec![0.0; self.ndof()])
    }

    /// Advance a base-acceleration record while retaining the supplied constant
    /// nodal load (one entry per DOF), such as the gravity load passed to
    /// [`Self::static_load`]. The relative-motion equation is
    /// `M a + C v + f_int(u) = sustained_load − M r a_ground`.
    /// The supplied load enters the initial acceleration, every nonlinear step,
    /// and the external-work ledger. It is never inferred from the current
    /// displacement or material state. Existing displacement and material history
    /// are retained; static equilibrium is not recomputed by this method.
    /// Attached material viscosity enters the full physical damping matrix;
    /// it is never replaced by a fitted independent damping ratio per mode.
    /// Its source-band and linear-model admission occurs before state changes.
    /// Stiffness-proportional damping is admitted on the actual free-coordinate
    /// damping matrix, including mass and material loss. Negative directions
    /// beyond a scaled floating-point tolerance are refused, never clipped.
    /// The initial tangent used by Rayleigh damping is retained across calls,
    /// including clones and retries after an accepted partial record. Splitting
    /// a nonlinear record therefore does not change the damping operator.
    /// Use [`Self::reset_rayleigh_reference`] to request a different reference;
    /// subsequent changes in stiffness are otherwise confined to internal force.
    ///
    /// # Errors
    /// [`SolidError::InvalidInput`] for a wrong-length or non-finite sustained
    /// load, or an invalid time step; [`SolidError::NewtonStalled`] if a step fails.
    #[allow(clippy::too_many_lines)]
    pub fn newmark_with_load(
        &mut self,
        ground: &[f64],
        dt: f64,
        dir: (f64, f64),
        damping: Rayleigh,
        sustained_load: &[f64],
    ) -> Result<DynamicHistory, SolidError> {
        self.require_untimed_materials()?;
        self.newmark_with_load_observed(
            ground, dt, dir, damping, sustained_load, &mut || Ok(()), &mut |_| Ok(()),
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn newmark_with_load_observed(
        &mut self,
        ground: &[f64],
        dt: f64,
        dir: (f64, f64),
        damping: Rayleigh,
        sustained_load: &[f64],
        checkpoint: &mut impl FnMut() -> Result<(), SolidError>,
        accepted: &mut (impl FnMut(&Self) -> Result<(), SolidError> + ?Sized),
    ) -> Result<DynamicHistory, SolidError> {
        self.newmark_with_load_initialized(
            ground, dt, dir, damping, sustained_load, None, checkpoint, accepted,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn newmark_with_load_initialized(
        &mut self,
        ground: &[f64],
        dt: f64,
        dir: (f64, f64),
        damping: Rayleigh,
        sustained_load: &[f64],
        original: Option<DynamicInitialState<'_>>,
        checkpoint: &mut impl FnMut() -> Result<(), SolidError>,
        accepted: &mut (impl FnMut(&Self) -> Result<(), SolidError> + ?Sized),
    ) -> Result<DynamicHistory, SolidError> {
        checkpoint()?;
        let n = self.ndof();
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SolidError::InvalidInput {
                what: "time step must be finite and positive".into(),
            });
        }
        if sustained_load.len() != n || sustained_load.iter().any(|v| !v.is_finite()) {
            return Err(SolidError::InvalidInput {
                what: "sustained load must have one finite entry per DOF".into(),
            });
        }
        if ground
            .iter()
            .chain([dir.0, dir.1, damping.a0, damping.a1].iter())
            .any(|v| !v.is_finite())
            || damping.a0 < 0.0
            || damping.a1 < 0.0
        {
            return Err(SolidError::InvalidInput {
                what: "frame requires finite forcing and nonnegative finite authored Rayleigh coefficients".into(),
            });
        }
        let newmark = fs_time::NewmarkParameters::AVERAGE_ACCELERATION;
        let (velocity_weight, position_weight) = newmark.effective_mass_weights(dt);
        if !position_weight.is_finite() {
            return Err(SolidError::InvalidInput {
                what: "Newmark time-step weights must be representable".into(),
            });
        }
        let m = self.reference_mass()?;
        let infl: Vec<f64> = (0..n)
            .map(|d| match d % 3 {
                0 => dir.0,
                1 => dir.1,
                _ => 0.0,
            })
            .collect();
        let mass_influence: Vec<f64> = (0..n).map(|d| m.row_action(d, &infl)).collect();
        let DampingPreparation {
            new_reference,
            rayleigh_matrix,
            material_damping,
            cmat,
        } = self.prepare_damping(&m, damping, dt)?;
        let material_matrix = material_damping.as_ref().map(FrameMaterialDamping::entries);
        let cv = |v: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|i| (0..n).map(|j| cmat[i * n + j] * v[j]).sum())
                .collect()
        };
        let pext = |ag: f64| -> Vec<f64> {
            (0..n)
                .map(|d| sustained_load[d] - mass_influence[d] * ag)
                .collect()
        };
        let fref = (0..n)
            .map(|d| mass_influence[d].abs())
            .fold(0.0f64, f64::max)
            * ground.iter().fold(0.0f64, |a, g| a.max(g.abs()))
            + sustained_load.iter().fold(0.0f64, |a, p| a.max(p.abs()))
            + 1.0;
        let mut hist = DynamicHistory {
            t: vec![0.0],
            u: vec![self.u.clone()],
            base_shear: vec![0.0],
            input_energy: vec![0.0],
            kinetic_energy: vec![m.kinetic_energy(&self.vel)],
            damping_energy: vec![0.0],
            material_damping_energy: vec![0.0],
            rayleigh_damping_energy: vec![0.0],
            internal_work: vec![0.0],
            iterations: vec![0],
        };
        // Consistent initial acceleration on massive DOFs.
        let f0 = if let Some(start) = &original {
            if start.internal_force.len() != n
                || start.acceleration.len() != n
                || start
                    .internal_force
                    .iter()
                    .chain(start.acceleration)
                    .any(|x| !x.is_finite())
            {
                return Err(SolidError::InvalidInput {
                    what: "original Newmark endpoint must retain finite native force and acceleration".into(),
                });
            }
            start.internal_force.to_vec()
        } else {
            self.assemble_controlled(&self.u, checkpoint)?.0
        };
        let p0 = pext(ground.first().copied().unwrap_or(0.0));
        let c0 = cv(&self.vel);
        let initial_force: Vec<f64> = (0..n).map(|d| p0[d] - c0[d] - f0[d]).collect();
        let initial_acceleration = if let Some(start) = original {
            start.acceleration.to_vec()
        } else {
            m.acceleration(&initial_force, &self.fixed)?
        };
        // Failed admission must not establish a reference for a future run.
        // Once initialization succeeds, retain it even if a later step fails.
        if let Some(stiffness) = new_reference {
            self.rayleigh_reference_stiffness = Some(stiffness);
        }
        self.acc = initial_acceleration;
        hist.base_shear[0] = (0..n)
            .filter(|&d| self.fixed[d] && d % 3 == 0)
            .map(|d| p0[d] - m.row_action(d, &self.acc) - c0[d] - f0[d])
            .sum();
        let mut f_prev = f0;
        let mut p_prev = p0;
        let mut c_prev = c0;
        for step in 1..ground.len() {
            checkpoint()?;
            let p1 = pext(ground[step]);
            let (u0, v0, a0) = (self.u.clone(), self.vel.clone(), self.acc.clone());
            let mut acc = a0.clone();
            let mut history = Vec::new();
            let mut done = None;
            // Acceleration is the nonlinear unknown; neither its residual nor
            // its accepted value subtracts absolute positions or divides by h².
            let increment = |acc: &[f64], d: usize| {
                newmark.displacement_increment_fma(v0[d], a0[d], acc[d], dt)
            };
            let position =
                |acc: &[f64]| -> Vec<f64> { (0..n).map(|d| u0[d] + increment(acc, d)).collect() };
            let velocity = |acc: &[f64]| -> Vec<f64> {
                (0..n)
                    .map(|d| v0[d] + newmark.velocity_increment_fma(a0[d], acc[d], dt))
                    .collect()
            };
            let dyn_residual = |acc: &[f64], f: &[f64]| -> Vec<f64> {
                let cvel = cv(&velocity(acc));
                (0..n)
                    .map(|d| p1[d] - m.row_action(d, acc) - cvel[d] - f[d])
                    .collect()
            };
            let mut u = position(&acc);
            let mut assembled = self.assemble_controlled(&u, checkpoint);
            if !assembled.as_ref().is_ok_and(|(f, k, _)| {
                f.iter().chain(k).all(|v| v.is_finite())
                    && dyn_residual(&acc, f).iter().all(|v| v.is_finite())
            }) {
                // A large explicit predictor can leave the material/geometric
                // domain even when the implicit endpoint is well inside it.
                // Use the old-position Newmark seed in that case. This local
                // ratio only selects an iterate; accepted acceleration still
                // solves force equilibrium without absolute-position subtraction.
                for d in 0..n {
                    acc[d] = -v0[d] / (newmark.beta * dt)
                        - ((0.5 - newmark.beta) / newmark.beta) * a0[d];
                }
                u = position(&acc);
                assembled = self.assemble_controlled(&u, checkpoint);
            }
            let (mut f, mut kt, mut trials) = assembled?;
            for it in 0..60 {
                checkpoint()?;
                let r = dyn_residual(&acc, &f);
                if r.iter().any(|value| !value.is_finite()) {
                    return Err(SolidError::NewtonStalled { history });
                }
                let rn = self.free_norm(&r);
                history.push(rn);
                if rn <= 1e-9 * fref {
                    let vel = velocity(&acc);
                    let cvel = cv(&vel);
                    done = Some((it, trials, f, vel, cvel));
                    break;
                }
                let mut keff = kt;
                for value in &mut keff {
                    *value *= position_weight;
                }
                m.add_scaled(&mut keff, 1.0);
                for i in 0..n {
                    for j in 0..n {
                        keff[i * n + j] += velocity_weight * cmat[i * n + j];
                    }
                }
                let da = self
                    .solve_free(&keff, &r)
                    .ok_or_else(|| SolidError::NewtonStalled {
                        history: history.clone(),
                    })?;
                if newton_done(rn, 1e-9 * fref, 1e-6 * fref, inf_norm(&da), inf_norm(&acc)) {
                    let vel = velocity(&acc);
                    let cvel = cv(&vel);
                    done = Some((it, trials, f, vel, cvel));
                    break;
                }
                let (at, asm) = backtrack(&acc, &da, rn, checkpoint, |at, checkpoint| {
                    let asm = self.assemble_controlled(&position(at), checkpoint)?;
                    let residual = dyn_residual(at, &asm.0);
                    let norm = if residual.iter().all(|v| v.is_finite()) {
                        self.free_norm(&residual)
                    } else {
                        f64::INFINITY
                    };
                    Ok((asm, norm))
                })?;
                acc = at;
                u = position(&acc);
                (f, kt, trials) = asm;
            }
            let Some((iters, trials, f, vel, cvel)) = done else {
                return Err(SolidError::NewtonStalled { history });
            };
            // Energy increments (trapezoidal over the step).
            // Use the same resolved kinematic increment for force work, even
            // when adding it to an absolute displacement rounds it away.
            let du: Vec<f64> = (0..n).map(|d| increment(&acc, d)).collect();
            let e_in = 0.5 * (0..n).map(|d| du[d] * (p_prev[d] + p1[d])).sum::<f64>();
            let e_int = 0.5 * (0..n).map(|d| du[d] * (f_prev[d] + f[d])).sum::<f64>();
            let e_d = 0.5 * (0..n).map(|d| du[d] * (c_prev[d] + cvel[d])).sum::<f64>();
            let e_material = material_matrix.as_ref().map_or(0.0, |matrix| {
                0.5 * (0..n)
                    .map(|i| {
                        du[i]
                            * (0..n)
                                .map(|j| matrix[i * n + j] * (v0[j] + vel[j]))
                                .sum::<f64>()
                    })
                    .sum::<f64>()
            });
            let e_rayleigh = if material_matrix.is_none() {
                e_d
            } else {
                0.5 * (0..n)
                    .map(|i| {
                        du[i]
                            * (0..n)
                                .map(|j| rayleigh_matrix[i * n + j] * (v0[j] + vel[j]))
                                .sum::<f64>()
                    })
                    .sum::<f64>()
            };
            let kin = m.kinetic_energy(&vel);
            let base: f64 = (0..n)
                .filter(|&d| self.fixed[d] && d % 3 == 0)
                .map(|d| p1[d] - m.row_action(d, &acc) - cvel[d] - f[d])
                .sum();
            checkpoint()?;
            self.u = u;
            self.vel = vel;
            self.acc = acc;
            self.commit_trials(trials);
            accepted(self)?;
            let last = hist.t.len() - 1;
            hist.t.push(step as f64 * dt);
            hist.u.push(self.u.clone());
            hist.base_shear.push(base);
            hist.input_energy.push(hist.input_energy[last] + e_in);
            hist.kinetic_energy.push(kin);
            hist.damping_energy.push(hist.damping_energy[last] + e_d);
            hist.material_damping_energy
                .push(hist.material_damping_energy[last] + e_material);
            hist.rayleigh_damping_energy
                .push(hist.rayleigh_damping_energy[last] + e_rayleigh);
            hist.internal_work.push(hist.internal_work[last] + e_int);
            hist.iterations.push(iters);
            f_prev = f;
            p_prev = p1;
            c_prev = cvel;
        }
        Ok(hist)
    }
}

#[cfg(test)]
mod damping_admission_tests {
    use super::{Frame2d, Geometry};

    #[test]
    fn g0_semidefinite_damping_keeps_zero_modes_and_coordinate_scaling() {
        let mut frame = Frame2d::new(Geometry::Linear);
        frame.add_node(0.0, 0.0);
        // Rank-one loss with an exactly undamped coordinate. Congruence
        // rescales the active coordinates by 200 orders without changing sign.
        for scale in [1.0_f64, 1e100] {
            let c = [
                4.0 / scale / scale,
                2.0,
                0.0,
                2.0,
                scale * scale,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            frame.admit_damping_matrix(&c).unwrap();
            let mut indefinite = c;
            indefinite[1] = 2.1;
            indefinite[3] = 2.1;
            assert!(frame.admit_damping_matrix(&indefinite).is_err());
        }
        frame.admit_damping_matrix(&[0.0; 9]).unwrap();
        for bad in [
            [-1e-250, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0, 0.0],
        ] {
            assert!(frame.admit_damping_matrix(&bad).is_err());
        }
    }
}

#[cfg(test)]
mod strain_objectivity_tests {
    use super::{ElementTrial, Frame2d, Geometry, SectionModel};

    fn oblique_frame(geometry: Geometry) -> Frame2d {
        let mut frame = Frame2d::new(geometry);
        frame.add_node(0.0, 0.0);
        frame.add_node(1.3 * 0.37_f64.cos(), 1.3 * 0.37_f64.sin());
        frame
            .add_element(0, 1, 3, 0.0, &|| SectionModel::Elastic {
                ea: 2.1e9,
                ei: 2.1e5,
            })
            .unwrap();
        frame
    }

    fn same_physical_response(expected: &ElementTrial, actual: &ElementTrial) {
        // Equal represented relative motion must reach identical constitutive
        // states, forces and tangents, even under a large rigid translation.
        assert_eq!(actual.d, expected.d);
        assert_eq!(actual.q, expected.q);
        assert_eq!(actual.kb, expected.kb);
        assert_eq!(actual.p, expected.p);
        assert_eq!(actual.k, expected.k);
        assert_eq!(actual.alpha, expected.alpha);
    }

    #[test]
    fn rigid_translation_creates_no_frame_strain_or_force() {
        for geometry in [Geometry::Linear, Geometry::Corotational] {
            let frame = oblique_frame(geometry);
            let e = &frame.elements[0];
            let reference = frame.element_trial(e, &[0.0; 6]).unwrap();
            for translation in [1e6, 2.0_f64.powi(48), 1e100] {
                let motion = [
                    translation,
                    -translation,
                    0.0,
                    translation,
                    -translation,
                    0.0,
                ];
                let translated = frame.element_trial(e, &motion).unwrap();
                same_physical_response(&reference, &translated);
                assert_eq!(translated.q, [0.0; 3]);
                assert_eq!(translated.d, vec![(0.0, 0.0); 3]);
            }
        }
    }

    #[test]
    fn strained_frame_response_is_invariant_under_superposed_translation() {
        // Dyadic increments remain exactly represented at this translation;
        // no solver can recover deformation lost when inputs were rounded.
        let translation = 2.0_f64.powi(40);
        let motion = [0.0, 0.0, 1.0 / 64.0, 1.0 / 16.0, 1.0 / 32.0, -1.0 / 128.0];
        let translated = [
            translation,
            -translation,
            motion[2],
            translation + motion[3],
            -translation + motion[4],
            motion[5],
        ];
        for geometry in [Geometry::Linear, Geometry::Corotational] {
            let frame = oblique_frame(geometry);
            let e = &frame.elements[0];
            let reference = frame.element_trial(e, &motion).unwrap();
            assert!(
                reference
                    .d
                    .iter()
                    .any(|&(strain, curvature)| { strain.abs() > 1e-6 && curvature.abs() > 1e-6 })
            );
            let shifted = frame.element_trial(e, &translated).unwrap();
            same_physical_response(&reference, &shifted);
        }
    }

    #[test]
    fn corotational_frame_rejects_collapsed_chord_before_constitutive_update() {
        let mut frame = Frame2d::new(Geometry::Corotational);
        frame.add_node(0.0, 0.0);
        frame.add_node(1.0, 0.0);
        frame
            .add_element(0, 1, 3, 0.0, &|| SectionModel::Elastic { ea: 7.0, ei: 3.0 })
            .unwrap();
        let e = &frame.elements[0];
        assert!(
            frame
                .element_trial(e, &[0.0, 0.0, 0.0, -1.0, 0.0, 0.0])
                .is_err()
        );
        for invalid in [f64::INFINITY, f64::NAN] {
            assert!(
                frame
                    .element_trial(e, &[0.0, 0.0, 0.0, invalid, 0.0, 0.0])
                    .is_err()
            );
        }
    }
}
