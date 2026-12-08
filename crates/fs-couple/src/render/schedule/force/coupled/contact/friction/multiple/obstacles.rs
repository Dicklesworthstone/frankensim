//! Independent compliant obstacles and prescribed-load friction on ONE network.
//!
//! Normal closure x=N^T q applies -N R; a driven friction port applies +B F.
//! Both mixed responses are retained, including every bilateral body reaction.
//! The original normal potential/secant, normal root, friction root and modal
//! transition own the physics. This module supplies their joint coordinates,
//! not a second contact law or time integrator. By default these reactions are
//! independent of bow loads; explicit `normal_load` bindings use a reaction as
//! the corresponding tangential law's normal load in this SAME joint solve.

use super::*;
use super::super::super::{
    Bracket, ModalContact, ModalContactConfig, ZeroStorage, bracket_reaction, contact_column, extension,
    force_tolerance, law_force,
};
use crate::render::schedule::force::coupled::extension_terms;
use crate::render::schedule::force::coupled::equilibrium::solve_joint;
use fs_contact::normal_patch::source::SourcePointContact;
use fs_dcontact::{ContactStorage, OpeningContactStep};
use fs_phs::Storage;

/// Prescribed normal support translation with work-conjugate reactions.
pub mod motion;
/// Prescribed attachment motion with a discrete product-rule work balance.
pub mod geometry;

/// Admission for optional normal contacts in the existing joint friction solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrictionObstacleConfig {
    /// At most 32 normal contacts, with at most 64 normal + friction ports.
    pub max_contacts: usize,
    /// Conservative combined setup bound: s*(n*(k+2)+(k+1)^2)+n*s^2,
    /// where s is normal + friction ports, n modes and k bilateral links.
    /// This includes existing friction setup; it is not an incremental allowance.
    /// Sparse condensed support maps add at most n*q terms for q normals.
    pub max_setup_terms: usize,
}

/// Actual normal law and energy on the same endpoint as every friction port.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrictionObstacleFrame {
    /// Applied nonnegative reaction [N], with modal load -N R. A changing
    /// attachment uses the mean of its two endpoint columns for this load.
    pub normal_force_n: f64,
    /// Original unilateral potential at the accepted endpoint [J].
    pub stored_energy_j: f64,
    /// Original nonadhesive contact loss over the complete step [J].
    pub dissipation_j: f64,
    /// Positive endpoint penetration [m]; zero means separated or touching.
    pub penetration_m: f64,
    /// Applied minus constitutive reaction at the ACTUAL endpoint [N].
    pub constitutive_residual_n: f64,
    /// This contact's absolute-plus-relative residual allowance [N].
    pub force_tolerance_n: f64,
    /// Accepted support translation from its authored reference [m]. Positive
    /// opens the gap; the original source law and its clearance are unchanged.
    pub support_offset_m: f64,
    /// Work supplied by changing the attachment map, R delta_N^T mean_q [J].
    /// Zero for a contact that only translates along its fixed normal.
    pub attachment_work_j: f64,
    /// Total prescribed geometry work: attachment_work - R delta_offset [J].
    pub actuator_work_j: f64,
    /// This contact's share of the omitted modes' static storage, R_i (G R)_i / 2 [J].
    /// Zero unless a residual compliance is bound. Beside a friction-port residual it
    /// also carries the joint form's cross part with the port tractions t, -R_i (G_sb t)_i.
    pub residual_energy_j: f64,
    /// This contact's share of the declared numerical loss, dR_i (G dR)_i / 2 [J], where dR is
    /// the change of the held reactions over the step. Zero unless a residual compliance is bound.
    /// Beside a friction-port residual it also carries -dR_i (G_sb dt)_i.
    pub residual_loss_j: f64,
}

impl MultiFrictionModalSystem {
    /// Bind independent compliant stops/obstacles before any physical sample.
    /// All initial vibration and contact potential are retained and budgeted;
    /// this is not a nonlinear static-equilibrium solve. Each original obstacle
    /// may carry its existing material contact receipt. No new source authority
    /// or friction law is inferred from its coefficients or normal reaction.
    ///
    /// A zero right-hand shape denotes a fixed support. A nonzero right-hand
    /// shape receives the reciprocal reaction on its existing body. Supports
    /// retain their spatial stations unless `with_obstacle_geometry_motion` is
    /// admitted. `with_obstacle_motion` additionally admits normal support
    /// translation; both changes account for their actual actuator work.
    /// Every normal and friction law is checked together before publication.
    /// Bounded coordinate sweeps can refuse; convergence for arbitrary strong
    /// coupling/nonmonotone friction and rigid-contact limits is not promised.
    ///
    /// Empty input is an exact no-op. A nonempty set binds once, at sample zero.
    /// Bound geometric storage retains these same contact trials, including
    /// initial/final potential, loss and support work in the joint DG balance.
    /// Released-friction preload solves these same stationary potentials jointly
    /// with any bound conservative material/geometric storage.
    /// Existing linear bandwidth checks are not a nonlinear anti-aliasing proof.
    pub fn with_obstacles(self, contacts: Vec<(ModalContact, ModalContactConfig)>,
        limits: FrictionObstacleConfig, gate: &CancelGate) -> Result<Self, ModalFrictionError>
    {
        self.bind_obstacles(contacts, None, limits, gate)
    }

    /// Bind omitted-mode normal compliance while retaining both contact
    /// participants and a sparse collection of signed support maps per contact.
    ///
    /// The complete closure and reciprocal force map is
    /// `left - right + sum(correction)`. A string support Schur complement can
    /// therefore load its bridge without replacing the actual receiving body.
    /// All normal/normal and normal/friction responses use that complete map.
    /// The producer must derive corrections and the row-major compliance from
    /// the same omitted spectrum; no new force law or receiving mass is added.
    ///
    /// This is one initial binding, with the fixed-map restrictions and separate
    /// numerical-loss accounting of `with_obstacle_residual_compliance`.
    /// Local attachments returned by `obstacle` retain the contact participants;
    /// `obstacle_normal_column` exposes the complete retained map.
    /// Each contact needs one collection, possibly empty. Its original retained
    /// component indices must be unique and ascending; combine same-body rows
    /// before binding. The original n*q support-setup bound therefore still holds.
    pub fn with_obstacle_residual_ports_and_corrections(self,
        contacts: Vec<(ModalContact, ModalContactConfig)>, corrections: Vec<Vec<ModalAttachment>>,
        compliance: Vec<f64>, limits: FrictionObstacleConfig, gate: &CancelGate,
    ) -> Result<Self, ModalFrictionError> {
        if contacts.is_empty() {
            return Err(invalid("condensed obstacle binding needs nonempty original contacts").into());
        }
        self.bind_obstacles(contacts, Some(&corrections), limits, gate)?
            .with_obstacle_residual_compliance(compliance, gate)
    }

    fn bind_obstacles(mut self, contacts: Vec<(ModalContact, ModalContactConfig)>,
        corrections: Option<&[Vec<ModalAttachment>]>, limits: FrictionObstacleConfig,
        gate: &CancelGate) -> Result<Self, ModalFrictionError>
    {
        poll(Some(gate))?;
        if corrections.is_some_and(|maps| maps.len() != contacts.len()) {
            return Err(invalid("condensed obstacles need one support-map collection per contact").into());
        }
        if contacts.is_empty() { return Ok(self); }
        if self.friction_residual.is_some() {
            return Err(invalid("normal contacts need joint normal/tangential omitted-mode cross-compliance").into());
        }
        if self.samples_rendered() != 0 || self.obstacles.is_some() {
            return Err(invalid("friction obstacles bind once before the first physical sample").into());
        }
        let set = ObstacleSet::new(&self, contacts, corrections, limits, gate)?;
        let energy = finite(self.core.total_energy_j()? + set.energy(self.components())?)?;
        limit("initial energy including friction obstacles", energy,
            self.core.network.config.maximum_total_energy_j)?;
        poll(Some(gate))?;
        self.obstacles = Some(set);
        Ok(self)
    }

    /// Retain source-bound normal laws and their full applicability envelopes.
    ///
    /// Bind selected obstacle indices before playback. The original obstacle must
    /// be the same unit-point Hertz/Hunt--Crossley law as its source; coefficients
    /// cannot override material resolution. The source's bulk/interface state and
    /// local relative curvature remain frozen. Moving geometry changes the
    /// contact coordinates and work, not that declared local contact model.
    ///
    /// Initial motion, both candidate indentations, the ACTUAL secant loss rate
    /// and sample duration must be admitted. Mathematical root iterates do not
    /// publish state; the completed mechanical candidate is checked before any
    /// normal, friction, thermal, geometry or clock publication. Static preload
    /// retains the existing penetration ceiling, bounded by the same envelope.
    pub fn with_obstacle_sources(mut self, sources: Vec<(usize, SourcePointContact)>,
        gate: &CancelGate) -> Result<Self, ModalFrictionError>
    {
        poll(Some(gate))?;
        if sources.is_empty() { return Ok(self); }
        if self.samples_rendered() != 0 {
            return Err(invalid("normal material sources bind before the first physical sample").into());
        }
        let set = self.obstacles.as_ref()
            .ok_or_else(|| invalid("normal material sources require bound obstacles"))?;
        let velocities: Vec<_> = self.components().iter().flat_map(|m|
            m.states().iter().map(|s| s.velocity_m_sqrt_kg_per_s)).collect();
        let accepted = if set.has_residual() { set.accepted_reactions() } else { Vec::new() };
        for (entry, (index, source)) in sources.iter().enumerate() {
            poll(Some(gate))?;
            let point = set.points.get(*index)
                .ok_or_else(|| invalid("normal material source names an absent obstacle"))?;
            if point.source.is_some() || sources[..entry].iter().any(|(prior, _)| prior == index) {
                return Err(invalid("each normal material source binds once").into());
            }
            let law = &point.contact.law;
            if law.stiffness().to_bits() != source.stiffness_n_per_m_3_2().to_bits()
                || law.alpha().to_bits() != 1.5_f64.to_bits()
                || law.weights() != [1.0]
                || law.internal_loss().to_bits() != source.dissipation_s_per_m().to_bits()
                || point.config.maximum_penetration_m > source.envelope().maximum_indentation_m {
                return Err(invalid("normal obstacle law and penetration ceiling must retain the material source").into());
            }
            let mut x = extension(self.components(), &point.column, 0.0)?;
            // A released preload may already have deflected the omitted modes
            // at sample zero. Source admission uses the accepted physical closure,
            // never the retained displacement alone or a failed trial's scratch.
            if set.has_residual() { x = finite(x-set.lag(*index, &accepted)?)?; }
            let offset = set.motion.as_ref().map_or(0.0, |m| m.accepted[*index]);
            x = finite(x-offset)?;
            source.validate_kinematics(point.penetration(x)?, dot(&point.column, &velocities)?,
                self.sample_period_s()).map_err(ModalCouplingError::ContactMaterial)?;
        }
        poll(Some(gate))?;
        let set = self.obstacles.as_mut().expect("validated obstacle set");
        for (index, source) in sources { set.points[index].source = Some(source); }
        Ok(self)
    }

    /// Complete immutable source receipts for a material-bound normal contact.
    #[must_use]
    pub fn obstacle_source(&self, index: usize) -> Option<&SourcePointContact> {
        self.obstacles.as_ref()?.points.get(index)?.source.as_ref()
    }

    /// Bind the static compliance of modes the network does NOT retain, among the
    /// bound obstacles, once and before the first sample (pexfp.299).
    ///
    /// `compliance` is row-major q x q [m/N], symmetric and positive semidefinite:
    /// entry (i, j) is obstacle i's closure under a unit reaction of obstacle j
    /// through the omitted modes. Each closure then reads x = N^T q - G R. The
    /// omitted modes respond quasi-statically to each step's held reactions, so
    /// the joint solve adds G to the dynamic compliance and the ledger stores
    /// R G R / 2. Over a step whose reactions change by dR, dR G dR / 2 >= 0
    /// leaves the mechanics: that is reported as declared NUMERICAL loss, apart
    /// from every contact's constitutive loss. The bound producer owns G.
    ///
    /// Two obstacles whose rows of the complete joint compliance are exactly
    /// opposed (a pinching pair at one station) act through one net force. A
    /// coordinate sweep between them converges at rate (kA/(1+kA))^2 per sweep,
    /// which G makes slow, so the pair is solved together on its net force.
    ///
    /// A released static preload settles the same closures, in series with G,
    /// and the first step holds its reactions. A load that projects only on the
    /// retained modes does not deflect the omitted ones, in either path.
    ///
    /// Prescribed translation along a fixed contact map composes through
    /// `with_obstacle_motion`: closure is N^T q - G R - s and the original
    /// support supplies -R delta_s. Either binding order retains the same
    /// response, residual storage and separately reported numerical loss.
    /// Moving attachment maps still refuse; their omitted-mode response is not
    /// supplied by this fixed compliance.
    ///
    /// Bound nonlinear storage on fixed supports keeps both: its static preload
    /// settles each trial's closures in series with G, and its steps book
    /// R G R / 2 and dR G dR / 2 in the same transaction. G stays the static
    /// compliance it was bound with; nothing rebuilds it while the nonlinear
    /// storage moves. Nonlinear storage beside a prescribed translation refuses,
    /// in either binding order: that combination is not verified.
    pub fn with_obstacle_residual_compliance(mut self, compliance: Vec<f64>, gate: &CancelGate)
        -> Result<Self, ModalFrictionError>
    {
        poll(Some(gate))?;
        if self.samples_rendered() != 0 {
            return Err(invalid("obstacle residual compliance binds once, before playback").into());
        }
        if self.core.has_nonlinear_potentials() && self.obstacles.as_ref().is_some_and(|set| set.motion.is_some()) {
            return Err(invalid("obstacle residual compliance does not carry nonlinear storage beside moving supports").into());
        }
        let set = self.obstacles.as_mut()
            .ok_or_else(|| invalid("obstacle residual compliance requires bound obstacles"))?;
        if set.residual.is_some() || set.geometry.is_some() {
            return Err(invalid("obstacle residual compliance binds once, on fixed attachment maps").into());
        }
        let q = set.points.len();
        if compliance.len() != q*q || compliance.iter().any(|g| !g.is_finite()) {
            return Err(invalid("obstacle residual compliance needs one finite entry per obstacle pair").into());
        }
        let mut largest = 0.0_f64;
        for i in 0..q {
            if compliance[i*q+i] < 0.0 {
                return Err(invalid("obstacle residual compliance must be positive semidefinite").into());
            }
            largest = largest.max(compliance[i*q+i]);
            for j in 0..i {
                if compliance[i*q+j].to_bits() != compliance[j*q+i].to_bits() {
                    return Err(invalid("obstacle residual compliance must be exactly symmetric").into());
                }
            }
        }
        let (eigenvalues, _) = fs_la::eigen::jacobi_eigh(&compliance, q);
        if eigenvalues.iter().any(|&l| !(l >= -1e-12*largest)) {
            return Err(invalid("obstacle residual compliance must be positive semidefinite").into());
        }
        for (a, g) in set.nn.iter_mut().zip(&compliance) { *a = finite(*a+g)?; }
        let mut paired = vec![false; q];
        let mut blocks = Vec::with_capacity(q);
        for i in 0..q {
            if paired[i] { continue; }
            let partner = (i+1..q).find(|&j| !paired[j] && opposed(&set.nn, q, i, j));
            paired[i] = true;
            match partner {
                Some(j) => { paired[j] = true; blocks.push(Block::Pair(i, j)); },
                None => blocks.push(Block::Single(i)),
            }
        }
        set.residual = Some(Residual { compliance, blocks, cross: None });
        poll(Some(gate))?;
        Ok(self)
    }

    /// Number of independent normal obstacles, not the prescribed bow loads.
    #[must_use]
    pub fn obstacle_count(&self) -> usize { self.obstacles.as_ref().map_or(0, |o| o.points.len()) }

    /// Bound residual compliance among the obstacles, row-major [m/N], if any.
    #[must_use]
    pub fn obstacle_residual_compliance(&self) -> Option<&[f64]> {
        self.obstacles.as_ref()?.residual.as_ref().map(|r| r.compliance.as_slice())
    }

    /// Bound omitted-mode compliance between the obstacles and the friction ports,
    /// row-major q x p [m/N]: obstacle k's closure under a unit traction of port j.
    /// Present only when a friction-port residual binds beside these obstacles.
    #[must_use]
    pub fn obstacle_port_residual_compliance(&self) -> Option<&[f64]> {
        self.obstacles.as_ref()?.cross().map(|cross| cross.compliance.as_slice())
    }

    /// Obstacle pairs solved together on their net force, in input indices.
    #[must_use]
    pub fn obstacle_pairs(&self) -> Vec<(usize, usize)> {
        self.obstacles.as_ref().and_then(|o| o.residual.as_ref()).map_or_else(Vec::new, |r|
            r.blocks.iter().filter_map(|b| match *b { Block::Pair(i, j) => Some((i, j)), Block::Single(_) => None })
                .collect())
    }

    /// Original geometry, law and its optional source receipt, in input order.
    #[must_use]
    pub fn obstacle(&self, index: usize) -> Option<&ModalContact> {
        self.obstacles.as_ref()?.points.get(index).map(|p| &p.contact)
    }

    /// Last jointly accepted normals; a rejected trial cannot change this slice.
    #[must_use]
    pub fn last_obstacle_frames(&self) -> Option<&[FrictionObstacleFrame]> {
        if !self.accepted { return None; }
        Some(&self.obstacles.as_ref()?.accepted)
    }
}

// gamma_n = n u / (1 - n u), u = 2^-53 (Higham, Accuracy and Stability of Numerical Algorithms,
// 2nd ed., sec. 3.1): the relative bound on n rounded operations. A sum of n terms with magnitude
// sum S is wrong by at most gamma_n S (sec. 4.2). Zero (no floor) where n u is not small.
fn gamma(n: usize) -> f64 {
    let nu = n as f64 * (f64::EPSILON/2.0);
    if nu < 0.5 { nu/(1.0 - nu) } else { 0.0 }
}

// The terms a stop's closure is a sum of: their count and the sum of their magnitudes.
#[derive(Clone, Copy)]
struct Terms { scale: f64, count: usize }

struct NormalPoint {
    contact: ModalContact,
    source: Option<SourcePointContact>,
    config: ModalContactConfig,
    column: Vec<f64>,
    storage: ContactStorage,
    law: OpeningContactStep,
    old: f64,
    free: f64,
    iterations: usize,
}
impl NormalPoint {
    fn energy(&self, x: f64) -> Result<f64, ModalCouplingError> {
        let energy = finite(self.storage.hamiltonian(&[-x, 0.0]))?;
        if energy < 0.0 { return Err(invalid("obstacle potential must be nonnegative")); }
        Ok(energy)
    }
    // The stationary potential's derivative at closure x: no dashpot, no step.
    fn static_force(&self, x: f64) -> Result<f64, ModalCouplingError> {
        let mut gradient = [0.0; 2];
        self.storage.gradient(&[-x, 0.0], &mut gradient);
        let force = finite(-gradient[0])?;
        if force < 0.0 { return Err(invalid("static normal reaction cannot be attractive")); }
        Ok(force)
    }
    fn penetration(&self, x: f64) -> Result<f64, ModalCouplingError> {
        let penetration = finite(x-self.contact.law.gaps()[0])?.max(0.0);
        limit("friction obstacle penetration", penetration, self.config.maximum_penetration_m)?;
        Ok(penetration)
    }
    fn check_source(&self, x: f64, dt: f64) -> Result<(), ModalCouplingError> {
        if let Some(source) = &self.source {
            // Closure includes the source gap, support translation and moving
            // participation map. This is exactly law_force's dissipative rate,
            // including separated-to-contact and contact-to-separated steps.
            let rate = finite(finite(x-self.old)?/dt)?;
            for endpoint in [self.old, x] {
                source.validate_kinematics(self.penetration(endpoint)?, rate, dt)
                    .map_err(ModalCouplingError::ContactMaterial)?;
            }
        }
        Ok(())
    }
    // `share` of the declared tolerance bounds the residual: all of it at the
    // actual endpoint, half of it on a prediction solved with headroom.
    fn check(&self, reaction: f64, x: f64, terms: Terms, dt: f64, share: f64) -> Result<(f64, f64, f64), ModalCouplingError> {
        self.check_counted(reaction, x, terms, dt, share, self.iterations)
    }
    // The force the closure `x` cannot resolve. The closure is a cancelling sum of
    // `terms.count` terms whose magnitudes add to `terms.scale` = S, so each evaluation of
    // it is wrong by at most gamma_n S (Higham, Accuracy and Stability of Numerical
    // Algorithms, 2nd ed., sec. 4.2), not by a multiple of its own, possibly tiny, result.
    // The root solve and this check evaluate it along different paths (a few terms in one,
    // every modal term in the other), so the two endpoints differ by at most twice that
    // bound, and the law's slope turns the difference into force. This is a worst-case
    // bound, not a typical error. Zero where the law cannot be read on both sides of x, so
    // a refusal there stands exactly as before.
    fn force_floor(&self, x: f64, terms: Terms, dt: f64) -> f64 {
        let step = (1e-4*(x - self.contact.law.gaps()[0]).abs()).max(1e-12);
        let (Ok((above, _)), Ok((below, _))) =
            (law_force(&self.law, self.old, x + step, dt), law_force(&self.law, self.old, x - step, dt))
        else { return 0.0 };
        let slope = ((above - below)/(2.0*step)).abs();
        if slope.is_finite() { 2.0*gamma(terms.count)*terms.scale*slope } else { 0.0 }
    }
    // `check`, naming `iterations` as the root work behind `reaction` in a refusal.
    // A residual past the share of the tolerance is still accepted when it is within
    // what the closure can resolve there (`force_floor`); the tolerance then
    // reported is the one the residual was held to.
    fn check_counted(&self, reaction: f64, x: f64, terms: Terms, dt: f64, share: f64, iterations: usize)
        -> Result<(f64, f64, f64), ModalCouplingError>
    {
        let (expected, elastic) = law_force(&self.law, self.old, x, dt)?;
        let mut tolerance = force_tolerance(reaction, expected, self.config)?;
        let residual = finite(reaction-expected)?;
        if residual.abs() > share*tolerance {
            let floor = self.force_floor(x, terms, dt);
            if residual.abs() > share*tolerance + floor {
                return Err(ModalCouplingError::ContactSolve { residual_n: residual,
                    tolerance_n: share*tolerance + floor, iterations });
            }
            tolerance += floor;
        }
        // Exactly the original nonadhesive constitutive loss, not a new damper
        // or a residual disguised as physical dissipation.
        let loss = finite((expected-elastic)*finite(x-self.old)?)?;
        if loss < 0.0 { return Err(invalid("obstacle loss must not create energy")); }
        Ok((loss, residual, tolerance))
    }
}

// The stop's bracketed root at held friction (`solve_contact`), except where
// floating-point bisection is exhausted before the target is met. The closure is
// `free - C r`, a difference of numbers of the size of the free deflection, so a
// target below ulp(free) dF/dx (the headroom solve tightens it eightfold, and a
// declared tolerance can sit there itself) cannot be met by any reaction. The best
// iterate goes on to the stop's own check at the actual endpoint, as the static
// equilibrium's does, and is refused there unless it passes. A spent iteration
// budget and every evaluation error still refuse here.
fn solve_stop(law: &OpeningContactStep, x0: f64, free: f64, compliance: f64, dt: f64,
    config: ModalContactConfig, gate: Option<&CancelGate>) -> Result<(f64, usize), ModalCouplingError>
{
    let evaluate = |reaction: f64| -> Result<(f64, f64), ModalCouplingError> {
        poll(gate)?;
        let x = finite(free - compliance*reaction)?;
        let (expected, _) = law_force(law, x0, x, dt)?;
        Ok((finite(reaction-expected)?, force_tolerance(reaction, expected, config)?))
    };
    match bracket_reaction(evaluate, config)? {
        Bracket::Root { reaction, iterations } | Bracket::Exhausted { best: reaction, iterations, .. } =>
            Ok((reaction, iterations)),
    }
}

// The magnitude of the terms of `dot(a, b)`: what rounds the sum, however small it ends.
fn abs_dot(a: &[f64], b: &[f64]) -> Result<f64, ModalCouplingError> {
    a.iter().zip(b).try_fold(0.0, |sum, (a, b)| finite(sum + (a*b).abs()))
}

/// The stops condensed at held friction (see `ObstacleSet::condensed`).
pub(super) struct CondensedStops {
    /// Each stop's reaction [N].
    pub reactions: Vec<f64>,
    /// Each port's slip shift `T R` on the bank's line [m].
    pub shift: Vec<f64>,
    /// `dR_k/dt_j`, row-major q x p.
    pub dreactions: Vec<f64>,
    /// `d(T R)_i/dt_j`, row-major p x p [m/N].
    pub dshift: Vec<f64>,
}

pub(in super::super) struct ObstacleSet {
    points: Vec<NormalPoint>,
    limits: FrictionObstacleConfig,
    // Both mixed directions are evaluated; do not assume numerical symmetry.
    // tn_end is tn's endpoint-line twin, b_i^T v(n_j) dt, for ports that stick
    // on their end velocity (8060).
    nn: Vec<f64>, nt: Vec<f64>, tn: Vec<f64>, tn_end: Vec<f64>,
    reactions: Vec<f64>, friction_ports: usize,
    staged: Vec<FrictionObstacleFrame>, accepted: Vec<FrictionObstacleFrame>,
    motion: Option<motion::MotionState>,
    geometry: Option<geometry::GeometryState>,
    absolute_work_j: f64,
    // The prediction and the propagated endpoint are rounded along different
    // paths. A step whose actual endpoint missed is solved once more with
    // headroom: tighter roots and a prediction within half the tolerance.
    headroom: bool,
    endpoint_missed: bool,
    residual: Option<Residual>,
}

// Omitted-mode static compliance among the contacts, already added to nn.
struct Residual {
    compliance: Vec<f64>,
    blocks: Vec<Block>,
    cross: Option<Cross>,
}
// The omitted modes' stop/port block, bound with the ports' own residual
// (`bind_port_cross`): G_sb [m/N], row-major q x p, stop k's closure under a
// unit traction of port j, already added to nt and, transposed, to tn. Closure
// is N^T q - G_ss R + G_sb t, so the stops also hold the tractions it is read at.
struct Cross {
    compliance: Vec<f64>,
    staged: Vec<f64>,
    accepted: Vec<f64>,
}
#[derive(Clone, Copy)]
enum Block { Single(usize), Pair(usize, usize) }

// Exactly opposed 2x2 block of the complete joint compliance A: x_i = f_i - a(R_i - R_j)
// and x_j = f_j + a(R_i - R_j). Bitwise, so a pair is never formed from rounding.
fn opposed(a: &[f64], q: usize, i: usize, j: usize) -> bool {
    let d = a[i*q+i];
    d > 0.0 && a[j*q+j].to_bits() == d.to_bits()
        && a[i*q+j].to_bits() == (-d).to_bits() && a[j*q+i].to_bits() == (-d).to_bits()
}

impl ObstacleSet {
    /// Stationary potential and its reciprocal generalized reaction. Mathematical
    /// trial positions do not publish contact histories or dynamic reports.
    /// Physical source/force/penetration limits apply to the accepted candidate;
    /// an unconstrained trial need not itself be a realizable initial condition.
    ///
    /// With residual compliance G each closure reads x = N^T q - s - G R at the
    /// reactions R it settles at this q (the linear preload's fixed point, here
    /// at a fixed q, by the same joint solve), and the omitted modes store
    /// R G R / 2. Their deflection is stationary, so the generalized reaction
    /// stays -N R. A trial whose settled reaction would pass a contact's force
    /// ceiling refuses, and the descent shrinks it. Returns the stored energy and,
    /// with G only, those settled reactions, which the first step holds.
    pub(in super::super) fn static_response(&self, q: &[f64], reaction: &mut [f64],
        admit: bool, dt: f64, max_sweeps: usize, gate: &CancelGate)
        -> Result<(f64, Vec<f64>), ModalCouplingError>
    {
        let mut free = Vec::with_capacity(self.points.len());
        for (i, point) in self.points.iter().enumerate() {
            poll(Some(gate))?;
            let offset = self.motion.as_ref().map_or(0.0, |motion| motion.accepted[i]);
            free.push(finite(dot(&point.column, q)? - offset)?);
        }
        let settled = match &self.residual {
            Some(residual) => {
                let mut settled = vec![0.0; free.len()];
                solve_joint(&residual.compliance, &free, |i| self.points[i].config,
                    |i, x| self.points[i].static_force(x), max_sweeps, &mut settled, Some(gate))?;
                settled
            },
            None => Vec::new(),
        };
        let mut energy = 0.0;
        for (i, point) in self.points.iter().enumerate() {
            poll(Some(gate))?;
            let mut x = free[i];
            if self.residual.is_some() {
                let lag = self.lag(i, &settled)?;
                x = finite(x-lag)?;
                energy = finite(energy+0.5*settled[i]*lag)?;
            }
            let force = point.static_force(x)?;
            if admit {
                limit("static contact force", force, point.config.maximum_force_n)?;
                let penetration = point.penetration(x)?;
                if let Some(source) = &point.source {
                    source.validate_kinematics(penetration, 0.0, dt)
                        .map_err(ModalCouplingError::ContactMaterial)?;
                }
            }
            energy = finite(energy + point.energy(x)?)?;
            for (value, shape) in reaction.iter_mut().zip(&point.column) {
                *value = finite(*value - shape * force)?;
            }
        }
        Ok((energy, settled))
    }
    // The first step holds a nonlinear static preload's settled reactions, as it
    // holds the linear preload's: the omitted modes keep their deflection.
    pub(super) fn hold_static_reactions(&mut self, settled: &[f64]) {
        if self.residual.is_none() { return; }
        debug_assert_eq!(settled.len(), self.accepted.len());
        for (frame, reaction) in self.accepted.iter_mut().zip(settled) { frame.normal_force_n = *reaction; }
    }
    pub(super) const fn has_residual(&self) -> bool { self.residual.is_some() }
    // Closure lag of contact i through the omitted modes under reactions `r`: (G r)_i.
    fn lag(&self, i: usize, reactions: &[f64]) -> Result<f64, ModalCouplingError> {
        match &self.residual {
            Some(residual) => { let q = self.points.len(); dot(&residual.compliance[i*q..(i+1)*q], reactions) },
            None => Ok(0.0),
        }
    }
    fn accepted_reactions(&self) -> Vec<f64> { self.accepted.iter().map(|f| f.normal_force_n).collect() }
    fn cross(&self) -> Option<&Cross> { self.residual.as_ref()?.cross.as_ref() }
    // Closure gain of contact i through the omitted modes under port tractions
    // `tractions`: (G_sb t)_i. Zero without the stop/port block.
    fn cross_gain(&self, i: usize, tractions: &[f64]) -> Result<f64, ModalCouplingError> {
        match self.cross() {
            Some(cross) => { let p = self.friction_ports; dot(&cross.compliance[i*p..(i+1)*p], tractions) },
            None => Ok(0.0),
        }
    }
    // Whether the friction ports' own residual may bind beside these contacts:
    // each carries its residual compliance and none moves.
    pub(super) fn fixed_residual(&self) -> bool {
        self.residual.is_some() && self.motion.is_none() && self.geometry.is_none()
    }
    pub(super) fn has_port_cross(&self) -> bool { self.cross().is_some() }
    // Port `port`'s slip through the omitted modes under the ACCEPTED reactions,
    // (G_bs R_old)_port. The prediction's free slip subtracts it while tn carries
    // G_bs R, so the port sees G_bs dR. Zero without the stop/port block.
    pub(super) fn held_cross_slip(&self, port: usize) -> Result<f64, ModalCouplingError> {
        let Some(cross) = self.cross() else { return Ok(0.0) };
        let p = self.friction_ports;
        self.accepted.iter().enumerate()
            .try_fold(0.0, |sum, (k, frame)| finite(sum + cross.compliance[k*p+port]*frame.normal_force_n))
    }
    // The staged change of that slip at the held reactions, (G_bs (R - R_old))_port.
    pub(super) fn cross_slip_increment(&self, port: usize) -> Result<f64, ModalCouplingError> {
        let Some(cross) = self.cross() else { return Ok(0.0) };
        let p = self.friction_ports;
        let now = self.reactions.iter().enumerate()
            .try_fold(0.0, |sum, (k, &reaction)| finite(sum + cross.compliance[k*p+port]*reaction))?;
        finite(now - self.held_cross_slip(port)?)
    }
    // Bind the omitted modes' stop/port block beside the ports' own residual,
    // after the ports took their condensed maps. tn, tn_end and nt are recomputed
    // from those maps exactly as at binding; then nt gains G_sb and tn its
    // transpose. tn_end is not read on the held-displacement line a port
    // residual selects. Fixed contacts with their own residual only, once.
    pub(super) fn bind_port_cross(&mut self, network: &CoupledModalSystem, ports: &[Point],
        compliance: Vec<f64>, gate: &CancelGate) -> Result<(), ModalCouplingError>
    {
        let q = self.points.len(); let p = ports.len();
        if p != self.friction_ports || compliance.len() != q*p || compliance.iter().any(|g| !g.is_finite()) {
            return Err(invalid("stop/port residual compliance needs one finite entry per stop and port"));
        }
        if !self.fixed_residual() || self.has_port_cross() {
            return Err(invalid("stop/port residual compliance binds once, beside fixed stops with their own residual"));
        }
        let (mut nt, mut tn, mut tn_end) = (vec![0.0; q*p], vec![0.0; p*q], vec![0.0; p*q]);
        for j in 0..q {
            let response = network_response(network, &self.points[j].column, gate)?;
            let velocity = network_velocity_response(network, &self.points[j].column, gate)?;
            for i in 0..p {
                poll(Some(gate))?;
                tn[i*q+j] = dot(&ports[i].column, &response)?;
                tn_end[i*q+j] = finite(dot(&ports[i].column, &velocity)?*network.dt)?;
            }
        }
        for j in 0..p {
            let response = network_response(network, &ports[j].column, gate)?;
            for i in 0..q { poll(Some(gate))?; nt[i*p+j] = dot(&self.points[i].column, &response)?; }
        }
        for k in 0..q {
            for j in 0..p {
                let g = compliance[k*p+j];
                nt[k*p+j] = finite(nt[k*p+j]+g)?;
                tn[j*q+k] = finite(tn[j*q+k]+g)?;
            }
        }
        poll(Some(gate))?;
        self.nt = nt; self.tn = tn; self.tn_end = tn_end;
        let residual = self.residual.as_mut().ok_or_else(|| invalid("stop/port residual lost its stop residual"))?;
        residual.cross = Some(Cross { compliance, staged: vec![0.0; p], accepted: vec![0.0; p] });
        Ok(())
    }
    // Both contacts of an exactly opposed pair on their net force D = R_i - R_j.
    // h(D) = D - L_i(f_i - a D) + L_j(f_j + a D) rises with slope at least one, so
    // [min(0, -h(0)), max(0, -h(0))] brackets the root, as in the scalar owner.
    // Accepts once both laws hold at the closures their OWN reactions imply.
    fn solve_pair(&self, i: usize, j: usize, f_i: f64, f_j: f64, dt: f64, gate: Option<&CancelGate>)
        -> Result<(f64, f64, usize), ModalCouplingError>
    {
        let q = self.points.len();
        let a = self.nn[i*q+i];
        let (pi, pj) = (&self.points[i], &self.points[j]);
        let share = if self.headroom { 0.125 } else { 0.5 };
        let reactions = |d: f64| -> Result<(f64, f64), ModalCouplingError> {
            poll(gate)?;
            let (ri, _) = law_force(&pi.law, pi.old, finite(f_i-a*d)?, dt)?;
            let (rj, _) = law_force(&pj.law, pj.old, finite(f_j+a*d)?, dt)?;
            Ok((ri, rj))
        };
        let settled = |ri: f64, rj: f64| -> Result<bool, ModalCouplingError> {
            let net = finite(ri-rj)?;
            let (ei, _) = law_force(&pi.law, pi.old, finite(f_i-a*net)?, dt)?;
            let (ej, _) = law_force(&pj.law, pj.old, finite(f_j+a*net)?, dt)?;
            Ok((ri-ei).abs() <= share*force_tolerance(ri, ei, pi.config)?
                && (rj-ej).abs() <= share*force_tolerance(rj, ej, pj.config)?)
        };
        let (r0i, r0j) = reactions(0.0)?;
        let h0 = finite(r0j-r0i)?;
        if settled(r0i, r0j)? { return Ok((r0i, r0j, 0)); }
        let (mut lo, mut hi) = if h0 < 0.0 { (0.0, -h0) } else { (-h0, 0.0) };
        let iterations = pi.config.max_iterations.max(pj.config.max_iterations);
        let (mut ri, mut rj) = (r0i, r0j);
        for iteration in 1..=iterations {
            let mid = f64::midpoint(lo, hi);
            (ri, rj) = reactions(mid)?;
            if settled(ri, rj)? { return Ok((ri, rj, iteration)); }
            if mid == lo || mid == hi { break; }
            if finite(mid-(ri-rj))? < 0.0 { lo = mid; } else { hi = mid; }
        }
        let net = finite(ri-rj)?;
        let (expected, _) = law_force(&pi.law, pi.old, finite(f_i-a*net)?, dt)?;
        Err(ModalCouplingError::ContactSolve { residual_n: finite(ri-expected)?,
            tolerance_n: share*force_tolerance(ri, expected, pi.config)?, iterations })
    }
    // Only the joint friction owner reads these current trial reactions. An
    // accepted public report is deliberately not used as a one-sample delay.
    pub(super) fn normal_reaction(&self, index: usize) -> Option<f64> {
        self.reactions.get(index).copied()
    }
    pub(super) fn has_staged_compression(&self, index: usize) -> bool {
        self.points.get(index).zip(self.staged.get(index)).is_some_and(|(point, frame)| {
            point.old > point.contact.law.gaps()[0] && frame.penetration_m > 0.0
        })
    }
    // Whether the last stage refused at an actual endpoint; reading clears it.
    pub(super) fn take_endpoint_miss(&mut self) -> bool { std::mem::take(&mut self.endpoint_missed) }
    pub(super) fn set_headroom(&mut self, headroom: bool) { self.headroom = headroom; }
    fn new(system: &MultiFrictionModalSystem, contacts: Vec<(ModalContact, ModalContactConfig)>,
        corrections: Option<&[Vec<ModalAttachment>]>,
        limits: FrictionObstacleConfig, gate: &CancelGate) -> Result<Self, ModalCouplingError>
    {
        let q = contacts.len(); let p = system.points.len(); let s = p+q;
        if !(1..=32).contains(&limits.max_contacts) || q > limits.max_contacts || s > 64 {
            return Err(invalid("normal/friction port count exceeds the declared joint dimensions"));
        }
        let network = &system.core.network; let n = network.mode_count(); let k = network.columns.len();
        let terms = n.checked_mul(k+2).and_then(|v| v.checked_add((k+1)*(k+1)))
            .and_then(|v| v.checked_mul(s))
            .and_then(|v| n.checked_mul(s*s).and_then(|w| v.checked_add(w)))
            .and_then(|v| if corrections.is_some() {
                n.checked_mul(q).and_then(|w| v.checked_add(w))
            } else { Some(v) })
            .ok_or_else(|| invalid("normal/friction setup work overflows"))?;
        if terms > limits.max_setup_terms { return Err(invalid("normal/friction setup exceeds max_setup_terms")); }
        let mut points = Vec::with_capacity(q);
        for (index, (contact, config)) in contacts.into_iter().enumerate() {
            poll(Some(gate))?;
            let mut column = contact_column(network, &contact, config)?;
            if let Some(corrections) = corrections {
                super::residual::add_support_corrections(network, &mut column, &corrections[index], gate)?;
            }
            let old = extension(network.components(), &column, 0.0)?;
            let law = OpeningContactStep::new(&contact.law, -old).map_err(ModalCouplingError::ContactLaw)?;
            let storage = ContactStorage::new(Box::new(ZeroStorage), 1, vec![contact.law.clone()])
                .map_err(ModalCouplingError::ContactLaw)?;
            let point = NormalPoint { contact, source: None, config, column, storage, law, old, free: old, iterations: 0 };
            point.penetration(old)?; point.energy(old)?;
            points.push(point);
        }
        let mut nn = vec![0.0; q*q]; let mut nt = vec![0.0; q*p]; let mut tn = vec![0.0; p*q];
        let mut tn_end = vec![0.0; p*q];
        for j in 0..q {
            let response = network_response(network, &points[j].column, gate)?;
            let velocity = network_velocity_response(network, &points[j].column, gate)?;
            for i in 0..q { poll(Some(gate))?; nn[i*q+j] = dot(&points[i].column, &response)?; }
            for i in 0..p {
                poll(Some(gate))?;
                tn[i*q+j] = dot(&system.points[i].column, &response)?;
                tn_end[i*q+j] = finite(dot(&system.points[i].column, &velocity)?*network.dt)?;
            }
            if nn[j*q+j] <= 0.0 { return Err(invalid("normal obstacle needs positive network compliance")); }
        }
        for j in 0..p {
            let response = network_response(network, &system.points[j].column, gate)?;
            for i in 0..q { poll(Some(gate))?; nt[i*p+j] = dot(&points[i].column, &response)?; }
        }
        Ok(Self { points, limits, nn, nt, tn, tn_end, reactions: vec![0.0; q], friction_ports: p,
            staged: vec![FrictionObstacleFrame::default(); q], accepted: vec![FrictionObstacleFrame::default(); q],
            motion: None, geometry: None, absolute_work_j: 0.0, headroom: false, endpoint_missed: false,
            residual: None })
    }
    pub(super) fn energy(&self, models: &[ModalAcousticTimeModel]) -> Result<f64, ModalCouplingError> {
        let mut total = 0.0;
        let accepted = if self.residual.is_some() { self.accepted_reactions() } else { Vec::new() };
        for (i, point) in self.points.iter().enumerate() {
            let mut x = extension(models, &point.column, 0.0)?;
            if let Some(motion) = &self.motion { x = finite(x-motion.accepted[i])?; }
            if self.residual.is_some() {
                // The omitted modes still hold the accepted reactions' static deflection.
                let lag = self.lag(i, &accepted)?;
                x = finite(x-lag)?;
                total = finite(total+0.5*accepted[i]*lag)?;
            }
            if let Some(cross) = self.cross() {
                // And the accepted tractions' deflection, with the joint form's cross part -R G_sb t.
                let gain = self.cross_gain(i, &cross.accepted)?;
                x = finite(x+gain)?;
                total = finite(total-accepted[i]*gain)?;
            }
            total = finite(total+point.energy(x)?)?;
        }
        Ok(total)
    }
    // Reuse the original stationary potential and inverse stiffness. Dynamic
    // secants/compliances are not static constitutive laws. No new root solver,
    // artificial settling interval or discarded startup vibration is introduced.
    pub(super) fn initialize_equilibrium(&mut self,
        network: &mut super::super::super::super::CoupledModalSystem,
        external: &[f64], max_sweeps: usize, gate: &CancelGate,
    ) -> Result<f64, ModalCouplingError> {
        poll(Some(gate))?;
        let contacts: Vec<_> = self.points.iter()
            .map(|point| (point.contact.clone(), point.config)).collect();
        let config = super::super::super::multiple::MultiContactConfig {
            max_contacts: self.limits.max_contacts, max_sweeps,
            max_setup_terms: self.limits.max_setup_terms,
        };
        // The original owner publishes only after checking all contacts, total
        // stored energy and actual force balance. Dynamic prepare() reconstructs
        // its disposable secants from the newly accepted state on the next step.
        // No dynamic report or sample is fabricated by this initial condition.
        let Some(residual) = &self.residual else {
            return network.initialize_contact_equilibrium(external, &contacts, config, gate);
        };
        // The omitted modes settle too, on the dynamic steps' complete columns and G.
        let columns: Vec<_> = self.points.iter().map(|point| point.column.clone()).collect();
        let (energy, reactions) = network.initialize_condensed_contact_equilibrium(external, &contacts,
            &columns, &residual.compliance, config, gate)?;
        // `prepare` and `energy` hold the omitted modes' deflection from these. A
        // published report still waits for a sample (`last_obstacle_frames`).
        for (frame, reaction) in self.accepted.iter_mut().zip(reactions) { frame.normal_force_n = reaction; }
        Ok(energy)
    }
    pub(super) fn prepare(&mut self, old_q: &[f64], free_delta: &[f64], offsets: Option<&[f64]>, gate: Option<&CancelGate>)
        -> Result<(), ModalCouplingError>
    {
        // Closure lag through omitted modes, held from the accepted reactions.
        let lags = match &self.residual {
            Some(residual) => {
                let accepted = self.accepted_reactions();
                (0..self.points.len()).map(|i| match &residual.cross {
                    // The accepted tractions' omitted-mode deflection is held too.
                    Some(cross) => finite(self.lag(i, &accepted)? - self.cross_gain(i, &cross.accepted)?),
                    None => self.lag(i, &accepted),
                }).collect::<Result<Vec<_>, _>>()?
            },
            None => Vec::new(),
        };
        self.reactions.fill(0.0);
        if let Some(motion) = &mut self.motion {
            motion.candidate.copy_from_slice(offsets.unwrap_or(&motion.accepted));
        }
        for (i, point) in self.points.iter_mut().enumerate() {
            poll(gate)?;
            point.old = dot(&point.column, old_q)?;
            if let Some(geometry) = &mut self.geometry {
                if geometry.moving[i] {
                    point.free = finite(dot(&geometry.end_columns[i], old_q)?
                        + dot(&geometry.end_columns[i], free_delta)?)?;
                    geometry.start_transport[i] = dot(&geometry.change_columns[i], old_q)?;
                } else {
                    point.free = finite(point.old+dot(&point.column, free_delta)?)?;
                }
            } else {
                point.free = finite(point.old+dot(&point.column, free_delta)?)?;
            }
            if !lags.is_empty() {
                // The accepted closure includes the held omitted-mode deflection.
                // The free endpoint has no reaction yet: nn already adds G R
                // during the solve. Both endpoints then use their own support
                // offsets below, exactly as the final energy/work stage does.
                point.old = finite(point.old-lags[i])?;
            }
            if let Some(motion) = &self.motion {
                point.old = finite(point.old-motion.accepted[i])?;
                point.free = finite(point.free-motion.candidate[i])?;
            }
            point.law = OpeningContactStep::new(&point.contact.law, -point.old).map_err(ModalCouplingError::ContactLaw)?;
            point.iterations = 0;
        }
        Ok(())
    }
    pub(super) fn sweep(&mut self, friction: &[f64], dt: f64, gate: Option<&CancelGate>)
        -> Result<(), ModalCouplingError>
    {
        let mut reactions = std::mem::take(&mut self.reactions);
        let mut used = vec![0; self.points.len()];
        let swept = self.sweep_reactions(friction, &mut reactions, &mut used, dt, gate);
        self.reactions = reactions;
        for (point, used) in self.points.iter_mut().zip(used) { point.iterations += used; }
        swept
    }
    // One coordinate sweep of the stops' own bracketed roots at held friction,
    // in place on `reactions`, counting each stop's root iterations in `used`.
    fn sweep_reactions(&self, friction: &[f64], reactions: &mut [f64], used: &mut [usize], dt: f64,
        gate: Option<&CancelGate>) -> Result<(), ModalCouplingError>
    {
        let q = self.points.len(); let p = self.friction_ports;
        if let Some(residual) = &self.residual {
            for &block in &residual.blocks {
                poll(gate)?;
                let (i, j) = match block { Block::Pair(i, j) => (i, j), Block::Single(i) => (i, i) };
                // Free closure under friction and every contact OUTSIDE this block.
                let mut frees = [0.0; 2];
                for (slot, k) in [i, j].into_iter().enumerate() {
                    let mut free = finite(self.points[k].free+dot(&self.nt[k*p..(k+1)*p], friction)?)?;
                    for m in 0..q { if m != i && m != j { free = finite(free-self.nn[k*q+m]*reactions[m])?; } }
                    frees[slot] = free;
                }
                if i == j {
                    let point = &self.points[i];
                    let mut config = point.config;
                    if self.headroom {
                        if config.force_absolute_tolerance_n*0.125 > 0.0 { config.force_absolute_tolerance_n *= 0.125; }
                        if config.force_relative_tolerance*0.125 > 0.0 { config.force_relative_tolerance *= 0.125; }
                    }
                    let (reaction, iterations) = solve_stop(&point.law, point.old, frees[0], self.nn[i*q+i], dt, config, gate)?;
                    reactions[i] = reaction; used[i] += iterations;
                } else {
                    let (ri, rj, iterations) = self.solve_pair(i, j, frees[0], frees[1], dt, gate)?;
                    for (k, r) in [(i, ri), (j, rj)] {
                        let limit = self.points[k].config.maximum_force_n;
                        if r > limit {
                            return Err(ModalCouplingError::Budget { what: "contact normal force", value: r, limit });
                        }
                        reactions[k] = r; used[k] += iterations;
                    }
                }
            }
            return Ok(());
        }
        for i in 0..q {
            poll(gate)?;
            let mut free = finite(self.points[i].free+dot(&self.nt[i*p..(i+1)*p], friction)?)?;
            for j in 0..q { if j != i { free = finite(free-self.nn[i*q+j]*reactions[j])?; } }
            let point = &self.points[i];
            let mut config = point.config;
            if self.headroom {
                // As in the plain multi-contact owner: a tighter coordinate root
                // leaves room, and acceptance keeps the ORIGINAL caps.
                if config.force_absolute_tolerance_n*0.125 > 0.0 { config.force_absolute_tolerance_n *= 0.125; }
                if config.force_relative_tolerance*0.125 > 0.0 { config.force_relative_tolerance *= 0.125; }
            }
            let (reaction, iterations) = solve_stop(&point.law, point.old, free, self.nn[i*q+i], dt, config, gate)?;
            reactions[i] = reaction; used[i] += iterations;
        }
        Ok(())
    }
    // The held reactions' shift of a port's free slip, on that port's own line.
    pub(super) fn slip_shift(&self, port: usize, endpoint: bool) -> Result<f64, ModalCouplingError> {
        let q = self.points.len();
        let map = if endpoint { &self.tn_end } else { &self.tn };
        dot(&map[port*q..(port+1)*q], &self.reactions)
    }
    // True only when every friction/stop map entry is exactly zero, with no
    // tolerance: the stops then neither feel the friction nor shift its slip.
    pub(super) fn friction_decoupled(&self) -> bool {
        self.nt.iter().chain(&self.tn).chain(&self.tn_end).all(|&coupling| coupling == 0.0)
    }
    pub(super) fn check_prediction(&self, friction: &[f64], dt: f64, gate: Option<&CancelGate>)
        -> Result<(), ModalCouplingError>
    {
        self.check_reactions(friction, &self.reactions, None, dt, gate)
    }
    // The stops' own check of `reactions` at held friction. `used` replaces each
    // stop's sweep iteration count in a refusal when another solve produced them.
    fn check_reactions(&self, friction: &[f64], reactions: &[f64], used: Option<&[usize]>, dt: f64,
        gate: Option<&CancelGate>) -> Result<(), ModalCouplingError>
    {
        let q = self.points.len(); let p = self.friction_ports;
        for (i, point) in self.points.iter().enumerate() {
            poll(gate)?;
            let x = finite(finite(point.free+dot(&self.nt[i*p..(i+1)*p], friction)?)?
                - dot(&self.nn[i*q..(i+1)*q], reactions)?)?;
            // The terms that sum to x: free, the p friction terms and the q reaction terms, plus the
            // two further additions that join them.
            let scale = finite(point.free.abs() + abs_dot(&self.nt[i*p..(i+1)*p], friction)?
                + abs_dot(&self.nn[i*q..(i+1)*q], reactions)?)?;
            let iterations = used.map_or(point.iterations, |used| used[i]);
            point.check_counted(reactions[i], x, Terms { scale, count: p + q + 2 },
                dt, if self.headroom { 0.5 } else { 1.0 }, iterations)?;
        }
        Ok(())
    }
    /// The stops condensed at held friction `friction`, for the active-set rescue
    /// of a bank whose stops are coupled to its ports (MagentaBadger 12431).
    ///
    /// The reactions are the stops' own: the same bracketed coordinate roots as
    /// the joint sweep, swept from zero at FIXED friction until the stops' own
    /// check passes, at most `max_sweeps` times. No other stop solver is used,
    /// so the clipped law's kink at contact onset meets a bracket, not a Newton
    /// step. A stop that does not pass returns its own refusal. Starting from
    /// zero makes the reactions a function of `friction` alone. The gate is not
    /// polled here: the rescue polls before and after its walk, as it does for
    /// the plain line.
    ///
    /// With `D = diag(phi')`, each stop law's slope at its closure by a forward
    /// difference of that law alone, the reactions' derivative is
    /// `dR/dt = (I + D Nn)^-1 D Nt`, and the shift `T R` of the ports' slips
    /// (`T` = `tn_end` on the endpoint line, else `tn`) moves by `T dR/dt`.
    pub(super) fn condensed(&self, friction: &[f64], endpoint: bool, dt: f64, max_sweeps: usize)
        -> Result<CondensedStops, ModalCouplingError>
    {
        let q = self.points.len(); let p = self.friction_ports;
        let mut reactions = vec![0.0; q];
        let mut used = vec![0; q];
        let mut refusal = None;
        for _ in 0..max_sweeps.max(1) {
            self.sweep_reactions(friction, &mut reactions, &mut used, dt, None)?;
            refusal = self.check_reactions(friction, &reactions, Some(&used), dt, None).err();
            if refusal.is_none() { break; }
        }
        if let Some(error) = refusal { return Err(error); }
        let mut response = vec![0.0; q*q];
        let mut drive = vec![0.0; q*p];
        for (k, point) in self.points.iter().enumerate() {
            let x = finite(finite(point.free+dot(&self.nt[k*p..(k+1)*p], friction)?)?
                - dot(&self.nn[k*q..(k+1)*q], &reactions)?)?;
            let h = 1e-7*x.abs().max(point.old.abs()).max(1e-12);
            let (at, _) = law_force(&point.law, point.old, x, dt)?;
            let (above, _) = law_force(&point.law, point.old, finite(x+h)?, dt)?;
            let slope = finite((above-at)/h)?;
            for m in 0..q { response[k*q+m] = finite(slope*self.nn[k*q+m] + if k == m { 1.0 } else { 0.0 })?; }
            for j in 0..p { drive[k*p+j] = finite(slope*self.nt[k*p+j])?; }
        }
        let mut dreactions = vec![0.0; q*p];
        for j in 0..p {
            let column: Vec<f64> = (0..q).map(|k| drive[k*p+j]).collect();
            let w = super::active_set::dense_solve(&response, &column, q)
                .ok_or_else(|| invalid("condensed stop response I + D Nn is singular"))?;
            for k in 0..q { dreactions[k*p+j] = finite(w[k])?; }
        }
        let map = if endpoint { &self.tn_end } else { &self.tn };
        let mut shift = vec![0.0; p];
        let mut dshift = vec![0.0; p*p];
        for i in 0..p {
            shift[i] = dot(&map[i*q..(i+1)*q], &reactions)?;
            for j in 0..p {
                let mut moved = 0.0;
                for k in 0..q { moved = finite(moved + map[i*q+k]*dreactions[k*p+j])?; }
                dshift[i*p+j] = moved;
            }
        }
        Ok(CondensedStops { reactions, shift, dreactions, dshift })
    }
    // Adopt reactions solved outside the sweep, by the coupled rescue only.
    pub(super) fn set_reactions(&mut self, reactions: &[f64]) { self.reactions.copy_from_slice(reactions); }
    pub(super) fn add_forces(&self, forces: &mut [f64], gate: Option<&CancelGate>) -> Result<(), ModalCouplingError> {
        for (i, (point, &reaction)) in self.points.iter().zip(&self.reactions).enumerate() {
            poll(gate)?;
            let column = self.geometry.as_ref().filter(|g| g.moving[i])
                .map_or(&point.column, |g| &g.force_columns[i]);
            if reaction != 0.0 { for (f, b) in forces.iter_mut().zip(column) { *f = finite(*f-b*reaction)?; } }
        }
        Ok(())
    }
    // `friction` holds the ports' tractions of this same step: with the stop/port
    // block they deflect each closure through the omitted modes as well.
    pub(super) fn stage(&mut self, models: &[ModalAcousticTimeModel], friction: &[f64], dt: f64,
        gate: Option<&CancelGate>) -> Result<(f64, f64, f64, f64), ModalCouplingError>
    {
        let (mut energy, mut loss) = (0.0, 0.0);
        let (mut work, mut absolute_work) = (0.0, 0.0);
        // Change of the held reactions over this step, for the declared numerical loss.
        let change = match &self.residual {
            Some(_) => self.reactions.iter().zip(&self.accepted).map(|(r, f)| finite(r-f.normal_force_n))
                .collect::<Result<Vec<_>, _>>()?,
            None => Vec::new(),
        };
        // And of the held tractions, for the cross part of that loss.
        let moved = match self.residual.as_mut().and_then(|residual| residual.cross.as_mut()) {
            Some(cross) => {
                if friction.len() != cross.staged.len() {
                    return Err(invalid("staged friction tractions do not match the stop/bow cross compliance"));
                }
                cross.staged.copy_from_slice(friction);
                Some(friction.iter().zip(&cross.accepted).map(|(t, a)| finite(t-a)).collect::<Result<Vec<_>, _>>()?)
            },
            None => None,
        };
        for (i, point) in self.points.iter().enumerate() {
            poll(gate)?;
            let (residual_energy_j, residual_loss_j, lag) = if self.residual.is_some() {
                let lag = self.lag(i, &self.reactions)?;
                (finite(0.5*self.reactions[i]*lag)?, finite(0.5*change[i]*self.lag(i, &change)?)?, lag)
            } else { (0.0, 0.0, 0.0) };
            // This contact's share of the joint form's cross part: -R_i (G_sb t)_i
            // stored, -dR_i (G_sb dt)_i of declared numerical loss.
            let (residual_energy_j, residual_loss_j, gain) = match &moved {
                Some(moved) => {
                    let gain = self.cross_gain(i, friction)?;
                    (finite(residual_energy_j-self.reactions[i]*gain)?,
                        finite(residual_loss_j-change[i]*self.cross_gain(i, moved)?)?, gain)
                },
                None => (residual_energy_j, residual_loss_j, 0.0),
            };
            let (mut x, attachment_work_j) = if let Some(geometry) = &self.geometry {
                if geometry.moving[i] {
                    let transport = finite(0.5 * finite(geometry.start_transport[i]
                        + extension(models, &geometry.change_columns[i], 0.0)?)?)?;
                    (extension(models, &geometry.end_columns[i], 0.0)?, finite(self.reactions[i]*transport)?)
                } else { (extension(models, &point.column, 0.0)?, 0.0) }
            } else { (extension(models, &point.column, 0.0)?, 0.0) };
            if self.residual.is_some() { x = finite(x-lag)?; }
            if moved.is_some() { x = finite(x+gain)?; }
            let (support_offset_m, translation_work_j) = if let Some(motion) = &self.motion {
                x = finite(x-motion.candidate[i])?;
                let distance = finite(motion.candidate[i]-motion.accepted[i])?;
                (motion.candidate[i], finite(-self.reactions[i]*distance)?)
            } else { (0.0, 0.0) };
            let actuator_work_j = if attachment_work_j == 0.0 { translation_work_j }
                else { finite(translation_work_j+attachment_work_j)? };
            let penetration_m = point.penetration(x)?;
            // The staged closure is a sum over every modal term, less the lag and the support
            // offset: n products and two further subtractions.
            let column = match &self.geometry { Some(g) if g.moving[i] => &g.end_columns[i], _ => &point.column };
            let scale = finite(extension_terms(models, column, 0.0)? + lag.abs()
                + self.motion.as_ref().map_or(0.0, |motion| motion.candidate[i].abs()))?;
            let scale = if moved.is_some() { finite(scale+gain.abs())? } else { scale };
            let modal_terms = models.iter().map(|m| m.states().len()).sum::<usize>().min(column.len());
            let terms = Terms { scale, count: modal_terms + 2 + usize::from(moved.is_some()) };
            let (dissipation_j, constitutive_residual_n, force_tolerance_n) = match point.check(self.reactions[i], x, terms, dt, 1.0) {
                Ok(checked) => checked,
                Err(error) => {
                    self.endpoint_missed = matches!(error, ModalCouplingError::ContactSolve { .. });
                    return Err(error);
                },
            };
            let stored_energy_j = point.energy(x)?;
            energy = finite(energy+stored_energy_j)?; loss = finite(loss+dissipation_j)?;
            work = finite(work+actuator_work_j)?;
            absolute_work = finite(absolute_work+translation_work_j.abs()+attachment_work_j.abs())?;
            self.staged[i] = FrictionObstacleFrame { normal_force_n: self.reactions[i], stored_energy_j,
                dissipation_j, penetration_m, constitutive_residual_n, force_tolerance_n,
                support_offset_m, attachment_work_j, actuator_work_j, residual_energy_j, residual_loss_j };
        }
        self.absolute_work_j = absolute_work;
        Ok((energy, loss, work, absolute_work))
    }
    // Omitted-mode storage and declared numerical loss of the staged step [J].
    pub(super) fn staged_residual_j(&self) -> Result<(f64, f64), ModalCouplingError> {
        let mut sums = (0.0, 0.0);
        for frame in &self.staged {
            sums = (finite(sums.0+frame.residual_energy_j)?, finite(sums.1+frame.residual_loss_j)?);
        }
        Ok(sums)
    }
    // Run only on the selected COMPLETE mechanical/thermal candidate, never
    // inside the coordinate roots, outer strain iteration or thermal Jacobian.
    pub(super) fn validate_sources(&self, models: &[ModalAcousticTimeModel], dt: f64,
        gate: Option<&CancelGate>) -> Result<(), ModalCouplingError> {
        for (i, point) in self.points.iter().enumerate() {
            if point.source.is_none() { continue; }
            poll(gate)?;
            let column = self.geometry.as_ref().filter(|g| g.moving[i])
                .map_or(&point.column, |g| &g.end_columns[i]);
            let mut x = extension(models, column, 0.0)?;
            if self.residual.is_some() { x = finite(x-self.lag(i, &self.reactions)?)?; }
            if let Some(cross) = self.cross() { x = finite(x+self.cross_gain(i, &cross.staged)?)?; }
            if let Some(motion) = &self.motion { x = finite(x-motion.candidate[i])?; }
            point.check_source(x, dt)?;
        }
        Ok(())
    }
    pub(super) fn publish(&mut self) {
        self.accepted.copy_from_slice(&self.staged);
        if let Some(cross) = self.residual.as_mut().and_then(|residual| residual.cross.as_mut()) {
            cross.accepted.copy_from_slice(&cross.staged);
        }
        if let Some(motion) = &mut self.motion { motion.accepted.copy_from_slice(&motion.candidate); }
        if let Some(geometry) = &self.geometry {
            for (point, endpoint) in self.points.iter_mut().zip(&geometry.end_columns) {
                point.column.copy_from_slice(endpoint);
            }
        }
    }
    // Scale from individual physical supplies, not their possibly cancelling
    // net sum. Read only staged reports from this SAME joint contact solve.
    pub(super) fn staged_absolute_work_j(&self) -> Result<f64, ModalCouplingError> {
        finite(self.absolute_work_j)
    }
}

#[cfg(test)]
mod tests;
