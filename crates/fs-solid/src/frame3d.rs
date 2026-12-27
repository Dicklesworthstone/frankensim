//! Linear three-dimensional frames: arbitrary graphs of prismatic members.
//!
//! The member stiffness and its axial-force tangent are the original `fs_plate`
//! Timoshenko kernel, the sparse solve is `fs_sparse`, and linearized buckling
//! is [`crate::stability`]. This module owns the frame around them: end
//! releases and springs, rigid end offsets, supports with prescribed motion,
//! member loads and free strains, exact recovery along each member, and the
//! classification of what a singular or soft stiffness means.
//!
//! ```text
//! Frame3dModel --Frame3d::new--> Frame3d --analyze--> FrameAnalysis --solve(case)--> StaticOutcome
//! ```
//!
//! One factorization serves every load case. A structure that cannot carry load
//! is an outcome ([`TerminationClass`]), not an error, and it returns no
//! displacements. Nothing is regularized to make a solve succeed.
//!
//! # Conventions
//!
//! Coherent SI. Node DOFs are `[ux, uy, uz, rx, ry, rz]` in global axes. Member
//! axes run from end i to end j along x, with z the part of `section_z` normal
//! to the member. Strains are small and members are straight and prismatic.
//!
//! # No claim
//!
//! Section warping, lateral-torsional and torsional buckling, imperfections,
//! second-order effects, plasticity and dynamics are absent. Buckling results
//! list the excluded modes and never claim a complete spectrum.

mod classify;
mod element;
mod recover;
mod through;

pub use classify::{
    ClassificationPolicy, ClassificationReceipt, ConstraintDefectKind, DeclaredScales,
    DiagnosticUncertainty, LagrangeConstraints, LinearClassification, LinearOperator,
    MAX_REPORTED_MODES, MechanismKind, NullMode, TerminationClass, classify_linear,
};
pub use element::ReleasedNullDirection;
pub use fs_plate::shell::stiffened::BeamSection;
pub use fs_plate::shell::stiffened::timoshenko::{BeamKind, ShearAreas};
pub use recover::{Extrema, Extremum, MemberResponse, SectionQuantity, Station};
pub use through::ThroughMembers;

use crate::SolidError;
use crate::stability::buckling_loads;
use classify::{Factored, classify_and_factor};
use element::{Element, FreeStrain, LocalLoad, V12, cross, mat_vec, norm, transpose_vec};
use fs_blake3::{ContentHash, hash_domain};
use fs_la::eigen::jacobi_eigh;
use fs_sparse::{Coo, Csr};

const TRANSFORM_DOMAIN: &str = "org.frankensim.fs-solid.frame3d-condensation.v1";

/// A released motion counts as loaded above this fraction of the member's own
/// load. It separates a real load from the roundoff of rotating a load that is
/// perpendicular to the motion.
const RELEASED_LOAD_TOL: f64 = 1e-12;

fn invalid(what: &str) -> SolidError {
    SolidError::InvalidInput { what: what.into() }
}

/// Connection of one member-end DOF to its node, in member axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EndDof {
    /// Moves with the node.
    Rigid,
    /// Transmits nothing.
    Released,
    /// Linear spring [N/m or N m/rad], finite and positive.
    Spring(f64),
}

/// Six rigid end DOFs.
pub const RIGID_END: [EndDof; 6] = [EndDof::Rigid; 6];

/// A straight prismatic member.
#[derive(Debug, Clone, Copy)]
pub struct Member {
    /// End i and end j nodes.
    pub nodes: [usize; 2],
    /// Rigid arms from each node to the member end, in global axes [m].
    pub offsets_m: [[f64; 3]; 2],
    /// Centroidal section in SI.
    pub section: BeamSection,
    /// Beam theory.
    pub kind: BeamKind,
    /// Direction that fixes the member z axis.
    pub section_z: [f64; 3],
    /// End connections, ordered `[x, y, z, rx, ry, rz]` in member axes.
    pub ends: [[EndDof; 6]; 2],
}

/// Fixed DOFs of a node. A load case may prescribe their motion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Support {
    /// Supported node.
    pub node: usize,
    /// Fixed DOFs in global axes.
    pub fixed: [bool; 6],
}

/// Linear springs from a node to the ground, in global axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundSpring {
    /// Supported node.
    pub node: usize,
    /// Stiffness per DOF [N/m, N m/rad]; zero where there is none.
    pub stiffness: [f64; 6],
}

/// Geometry, members and supports.
#[derive(Debug, Clone, Default)]
pub struct Frame3dModel {
    /// Node positions [m].
    pub nodes_m: Vec<[f64; 3]>,
    /// Members.
    pub members: Vec<Member>,
    /// Supports, at most one per node.
    pub supports: Vec<Support>,
    /// Ground springs, at most one set per node and never on a fixed DOF.
    pub springs: Vec<GroundSpring>,
}

/// Axes in which a member load is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadAxes {
    /// Member x, y, z.
    Member,
    /// Global x, y, z.
    Global,
}

/// Loads applied along a member. Positions run from end i of the deformable
/// length, and distributed loads are per metre of member.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MemberLoad {
    /// A concentrated force and moment.
    Point {
        /// Loaded member.
        member: usize,
        /// Axes of the components.
        axes: LoadAxes,
        /// Position [m].
        at_m: f64,
        /// Force [N].
        force_n: [f64; 3],
        /// Moment [N m].
        moment_nm: [f64; 3],
    },
    /// A constant force per length over part of the member.
    Uniform {
        /// Loaded member.
        member: usize,
        /// Axes of the components.
        axes: LoadAxes,
        /// Start [m].
        from_m: f64,
        /// End [m], or the end of the member.
        to_m: Option<f64>,
        /// Force per length [N/m].
        force_n_per_m: [f64; 3],
    },
}

impl MemberLoad {
    const fn member(&self) -> usize {
        match self {
            Self::Point { member, .. } | Self::Uniform { member, .. } => *member,
        }
    }
}

/// Force and moment at a node, in global axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodalLoad {
    /// Loaded node.
    pub node: usize,
    /// Force [N].
    pub force_n: [f64; 3],
    /// Moment [N m].
    pub moment_nm: [f64; 3],
}

/// Imposed motion of one supported DOF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrescribedDisplacement {
    /// Supported node.
    pub node: usize,
    /// DOF, 0 to 5; it must be fixed by a [`Support`].
    pub dof: usize,
    /// Motion [m or rad].
    pub value: f64,
}

/// Uniform free strain of a member, such as heating or shrinkage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemberEigenstrain {
    /// Strained member.
    pub member: usize,
    /// Free axial strain.
    pub axial: f64,
    /// Free axial strain per metre along member y [1/m].
    pub gradient_y: f64,
    /// Free axial strain per metre along member z [1/m].
    pub gradient_z: f64,
}

/// Actions that occur together.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoadCase {
    /// Nodal forces.
    pub nodal: Vec<NodalLoad>,
    /// Member loads.
    pub member: Vec<MemberLoad>,
    /// Support motions.
    pub prescribed: Vec<PrescribedDisplacement>,
    /// Free strains, at most one per member.
    pub eigenstrain: Vec<MemberEigenstrain>,
}

impl LoadCase {
    /// The simultaneous sum of factored cases, as one case to solve directly.
    /// Section extrema of a combination are not combinations of extrema, so they
    /// have to come from the combined state.
    #[must_use]
    pub fn combination<'a>(parts: impl IntoIterator<Item = (f64, &'a Self)>) -> Self {
        let mut out = Self::default();
        for (factor, case) in parts {
            let scale = |v: [f64; 3]| v.map(|x| factor * x);
            out.nodal.extend(case.nodal.iter().map(|load| NodalLoad {
                node: load.node,
                force_n: scale(load.force_n),
                moment_nm: scale(load.moment_nm),
            }));
            out.member.extend(case.member.iter().map(|load| {
                let mut load = *load;
                match &mut load {
                    MemberLoad::Point {
                        force_n, moment_nm, ..
                    } => {
                        *force_n = scale(*force_n);
                        *moment_nm = scale(*moment_nm);
                    }
                    MemberLoad::Uniform { force_n_per_m, .. } => {
                        *force_n_per_m = scale(*force_n_per_m);
                    }
                }
                load
            }));
            for motion in &case.prescribed {
                let value = factor * motion.value;
                match out
                    .prescribed
                    .iter_mut()
                    .find(|p| (p.node, p.dof) == (motion.node, motion.dof))
                {
                    Some(same) => same.value += value,
                    None => out
                        .prescribed
                        .push(PrescribedDisplacement { value, ..*motion }),
                }
            }
            for strain in &case.eigenstrain {
                let mut scaled = *strain;
                scaled.axial *= factor;
                scaled.gradient_y *= factor;
                scaled.gradient_z *= factor;
                match out
                    .eigenstrain
                    .iter_mut()
                    .find(|e| e.member == strain.member)
                {
                    Some(same) => {
                        same.axial += scaled.axial;
                        same.gradient_y += scaled.gradient_y;
                        same.gradient_z += scaled.gradient_z;
                    }
                    None => out.eigenstrain.push(scaled),
                }
            }
        }
        out
    }
}

/// Names one DOF of the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DofRef {
    /// A node DOF in global axes.
    Node {
        /// Node index.
        node: usize,
        /// 0 to 5.
        dof: usize,
    },
    /// A member-end DOF in member axes, separate from its node by a release.
    MemberEnd {
        /// Member index.
        member: usize,
        /// 0 for end i, 1 for end j.
        end: usize,
        /// 0 to 5.
        dof: usize,
    },
}

/// How the released DOFs of one member were eliminated.
#[derive(Debug, Clone, PartialEq)]
pub struct CondensationReceipt {
    /// Member with released or sprung ends.
    pub member: usize,
    /// Coordinates condensed through an invertible block.
    pub condensed: Vec<DofRef>,
    /// Unrestrained rigid motions, with the work the load does on each.
    pub null_directions: Vec<ReleasedNullDirection>,
    /// Digest of the transformation shared by the stiffness, the load and any
    /// condensed geometric stiffness.
    pub transformation: ContentHash,
}

/// Reaction of a support on the frame, in global axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reaction {
    /// Supported node.
    pub node: usize,
    /// Force and moment `[Fx, Fy, Fz, Mx, My, Mz]`; zero on unsupported DOFs.
    pub force: [f64; 6],
}

/// Resultants of everything acting on the frame, about one point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalanceReceipt {
    /// Point about which moments are taken [m].
    pub reference_m: [f64; 3],
    /// Resultant of nodal and member loads `[F, M]`.
    pub applied: [f64; 6],
    /// Resultant of supports and ground springs `[F, M]`.
    pub reactions: [f64; 6],
    /// `|sum F|` over the sum of force magnitudes, which includes the forces
    /// that would hold the free strains.
    pub force_error: f64,
    /// `|sum M|` over the sum of moment magnitudes, likewise.
    pub moment_error: f64,
}

impl BalanceReceipt {
    /// The same resultants about another point. The errors are unchanged: they
    /// describe the solution, not the point chosen to report it.
    #[must_use]
    pub fn about(&self, point_m: [f64; 3]) -> Self {
        let arm: [f64; 3] = core::array::from_fn(|a| self.reference_m[a] - point_m[a]);
        let carry = |r: [f64; 6]| {
            let extra = cross(arm, [r[0], r[1], r[2]]);
            core::array::from_fn(|i| if i < 3 { r[i] } else { r[i] + extra[i - 3] })
        };
        Self {
            reference_m: point_m,
            applied: carry(self.applied),
            reactions: carry(self.reactions),
            ..*self
        }
    }
}

/// Energy audit of a linear static case (Clapeyron), kept apart from balance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyReceipt {
    /// Half the work of applied forces on their displacements [J].
    pub applied_work: f64,
    /// Half the work of reactions on prescribed support motion [J].
    pub support_work: f64,
    /// Half the work of section forces on free strains [J].
    pub free_strain_work: f64,
    /// Energy stored in members, end springs and ground springs [J].
    pub strain_energy: f64,
    /// `|applied + support - free strain - stored|` over their sizes and the
    /// energy that fully held free strains would store.
    pub error: f64,
}

/// Response to one load case.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameSolution {
    /// Node displacements and rotations, in global axes.
    pub displacements: Vec<[f64; 6]>,
    /// Support reactions, in the order of the model's supports.
    pub reactions: Vec<Reaction>,
    /// Ground-spring forces on the frame, in the order of the model's springs.
    pub spring_reactions: Vec<Reaction>,
    /// Section forces and displacements of every member.
    pub members: Vec<MemberResponse>,
    /// Relative residual of the solved equations.
    pub residual: f64,
    /// Force and moment balance.
    pub balance: BalanceReceipt,
    /// Energy balance.
    pub energy: EnergyReceipt,
}

/// Outcome of one load case.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticOutcome {
    /// Class of this case. DOF indices refer to [`Frame3d::unknowns`].
    pub class: TerminationClass,
    /// Members with released or sprung ends.
    pub condensation: Vec<CondensationReceipt>,
    /// Present only when the class admits a response.
    pub solution: Option<FrameSolution>,
}

/// Treatment of released member ends in a buckling pencil.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PencilReduction {
    /// Released and sprung ends stay independent unknowns.
    KeepReleasedDofs,
    /// Guyan condensation: the static transformation is applied to the
    /// geometric stiffness too. Load factors are upper estimates.
    GuyanCondensation,
}

/// Buckling modes the present geometric stiffness cannot represent.
pub const BUCKLING_MODES_EXCLUDED: [&str; 3] =
    ["torsional", "flexural_torsional", "lateral_torsional"];

/// Linearized buckling about one solved base case.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameBuckling {
    /// Positive multipliers of the base case, ascending.
    pub load_factors: Vec<f64>,
    /// Node displacements of each mode.
    pub modes: Vec<Vec<[f64; 6]>>,
    /// Residual of each eigenpair in the original pencil.
    pub relative_residuals: Vec<f64>,
    /// Always [`BUCKLING_MODES_EXCLUDED`].
    pub modes_excluded: [&'static str; 3],
    /// Always `not_certified`: a lower mode may have been missed.
    pub spectrum_completeness: &'static str,
    /// Compressed members with both end rotations released in a bending plane.
    /// One element cannot resolve their own buckling, so subdivide them.
    pub under_resolved_member_buckling: Vec<usize>,
    /// Members whose axial force varies along the length. The tangent used its
    /// mean, so subdivide where the variation matters.
    pub averaged_axial_force: Vec<usize>,
    /// Treatment of released ends.
    pub reduction: PencilReduction,
}

/// An assembled frame.
pub struct Frame3d {
    model: Frame3dModel,
    elements: Vec<Element>,
    /// Stiffness on all node DOFs, ground springs included.
    stiffness: Csr,
    /// Stiffness on the free node DOFs.
    reduced: Csr,
    free: Vec<usize>,
    position: Vec<Option<usize>>,
    unknowns: Vec<DofRef>,
    candidates: Vec<(MechanismKind, Vec<f64>)>,
}

/// A frame with its stiffness classified and, when possible, factored.
pub struct FrameAnalysis<'a> {
    frame: &'a Frame3d,
    /// Classification of the stiffness, independent of any load.
    pub classification: LinearClassification,
    factored: Option<Factored>,
}

impl Frame3d {
    /// Validate and assemble a model.
    ///
    /// # Errors
    /// Out-of-range indices, non-finite numbers, a degenerate member, a repeated
    /// support or a spring on a fixed DOF.
    pub fn new(model: Frame3dModel) -> Result<Self, SolidError> {
        let count = model.nodes_m.len();
        if count == 0 || model.members.is_empty() {
            return Err(invalid("a frame needs nodes and members"));
        }
        if model.nodes_m.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("a node position is not finite"));
        }
        let mut elements = Vec::with_capacity(model.members.len());
        for (index, member) in model.members.iter().enumerate() {
            let named = |error: SolidError| match error {
                SolidError::InvalidInput { what } => invalid(&format!("member {index}: {what}")),
                other => other,
            };
            if member.nodes.iter().any(|&n| n >= count) || member.nodes[0] == member.nodes[1] {
                return Err(invalid(&format!(
                    "member {index} needs two distinct existing nodes"
                )));
            }
            if member.offsets_m.iter().flatten().any(|x| !x.is_finite()) {
                return Err(invalid(&format!(
                    "member {index} has a non-finite end offset"
                )));
            }
            elements.push(Element::new(member, &model.nodes_m).map_err(named)?);
        }
        let mut fixed = vec![false; 6 * count];
        let mut seen = vec![false; count];
        for support in &model.supports {
            if support.node >= count || std::mem::replace(&mut seen[support.node], true) {
                return Err(invalid(
                    "a support names a missing node or one already supported",
                ));
            }
            fixed[6 * support.node..6 * support.node + 6].copy_from_slice(&support.fixed);
        }
        let mut grounded = vec![0.0; 6 * count];
        let mut seen = vec![false; count];
        for spring in &model.springs {
            if spring.node >= count || std::mem::replace(&mut seen[spring.node], true) {
                return Err(invalid(
                    "a ground spring names a missing node or one already sprung",
                ));
            }
            for (dof, &k) in spring.stiffness.iter().enumerate() {
                let at = 6 * spring.node + dof;
                if !(k.is_finite() && k >= 0.0) || (k > 0.0 && fixed[at]) {
                    return Err(invalid(
                        "a ground spring must be finite, nonnegative and on a free DOF",
                    ));
                }
                grounded[at] = k;
            }
        }

        let mut coo = Coo::with_capacity(6 * count, 6 * count, 144 * elements.len() + 6 * count);
        for (member, element) in model.members.iter().zip(&elements) {
            let k = element::congruence(&element.condensed, &element.kinematic);
            for i in 0..12 {
                for j in 0..12 {
                    coo.push(
                        6 * member.nodes[i / 6] + i % 6,
                        6 * member.nodes[j / 6] + j % 6,
                        k[12 * i + j],
                    );
                }
            }
        }
        for (at, &k) in grounded.iter().enumerate() {
            coo.push(at, at, k);
        }
        let stiffness = coo.assemble();
        let free: Vec<usize> = (0..6 * count).filter(|&i| !fixed[i]).collect();
        let mut position = vec![None; 6 * count];
        for (at, &i) in free.iter().enumerate() {
            position[i] = Some(at);
        }
        let reduced = restrict(&stiffness, &free, &position);
        let mut unknowns: Vec<DofRef> = free
            .iter()
            .map(|&i| DofRef::Node {
                node: i / 6,
                dof: i % 6,
            })
            .collect();
        for (member, element) in elements.iter().enumerate() {
            unknowns.extend((0..12).filter_map(|i| {
                element
                    .null
                    .iter()
                    .any(|n| n.vector[i] != 0.0)
                    .then(|| end_dof(member, i))
            }));
        }
        let candidates = candidate_motions(&model, &fixed, &grounded, &free, &position, &stiffness);
        Ok(Self {
            model,
            elements,
            stiffness,
            reduced,
            free,
            position,
            unknowns,
            candidates,
        })
    }

    /// The assembled model.
    #[must_use]
    pub const fn model(&self) -> &Frame3dModel {
        &self.model
    }

    /// The DOF behind each index of a [`TerminationClass`]: the free node DOFs,
    /// then the member-end DOFs that a release leaves unrestrained. A mode vector
    /// may stop short of the member-end entries, which are then zero.
    #[must_use]
    pub fn unknowns(&self) -> &[DofRef] {
        &self.unknowns
    }

    /// Stiffness on the free node DOFs, in the order of [`Self::unknowns`].
    #[must_use]
    pub const fn stiffness(&self) -> &Csr {
        &self.reduced
    }

    /// Deformable length of a member [m].
    #[must_use]
    pub fn member_length_m(&self, member: usize) -> f64 {
        self.elements[member].length
    }

    /// Classify and factor the stiffness once for any number of load cases.
    ///
    /// # Errors
    /// Invalid scales or thresholds, or a resource refusal of the factorization.
    pub fn analyze(
        &self,
        scales: &DeclaredScales,
        policy: &ClassificationPolicy,
    ) -> Result<FrameAnalysis<'_>, SolidError> {
        let rotational: Vec<bool> = self.free.iter().map(|i| i % 6 >= 3).collect();
        let (classification, factored) = classify_and_factor(
            &LinearOperator {
                stiffness: &self.reduced,
                constraints: None,
                rotational: &rotational,
                candidates: &self.candidates,
            },
            scales,
            policy,
        )?;
        Ok(FrameAnalysis {
            frame: self,
            classification,
            factored,
        })
    }
}

fn end_dof(member: usize, i: usize) -> DofRef {
    DofRef::MemberEnd {
        member,
        end: i / 6,
        dof: i % 6,
    }
}

fn restrict(k: &Csr, free: &[usize], position: &[Option<usize>]) -> Csr {
    let mut coo = Coo::with_capacity(free.len(), free.len(), k.nnz());
    for (row, &i) in free.iter().enumerate() {
        let (cols, values) = k.row(i);
        for (&col, &v) in cols.iter().zip(values) {
            if let Some(at) = position[col] {
                coo.push(row, at, v);
            }
        }
    }
    coo.assemble()
}

/// Motions that are null when nothing resists them: rigid motions of each
/// connected body that its supports allow, and the free spin of single nodes.
fn candidate_motions(
    model: &Frame3dModel,
    fixed: &[bool],
    grounded: &[f64],
    free: &[usize],
    position: &[Option<usize>],
    stiffness: &Csr,
) -> Vec<(MechanismKind, Vec<f64>)> {
    let count = model.nodes_m.len();
    let mut body: Vec<usize> = (0..count).collect();
    fn root(body: &mut [usize], mut i: usize) -> usize {
        while body[i] != i {
            body[i] = body[body[i]];
            i = body[i];
        }
        i
    }
    for member in &model.members {
        let (a, b) = (
            root(&mut body, member.nodes[0]),
            root(&mut body, member.nodes[1]),
        );
        body[a.max(b)] = a.min(b);
    }
    let owner: Vec<usize> = (0..count).map(|i| root(&mut body, i)).collect();
    let mut out = Vec::new();

    for first in (0..count).filter(|&i| owner[i] == i) {
        let nodes: Vec<usize> = (0..count).filter(|&i| owner[i] == first).collect();
        if nodes.len() < 2 {
            continue;
        }
        let centre: [f64; 3] = core::array::from_fn(|a| {
            nodes.iter().map(|&n| model.nodes_m[n][a]).sum::<f64>() / nodes.len() as f64
        });
        let arm =
            |n: usize| -> [f64; 3] { core::array::from_fn(|a| model.nodes_m[n][a] - centre[a]) };
        let size = nodes.iter().map(|&n| norm(arm(n))).fold(0.0, f64::max);
        // Motion of one DOF under the six rigid modes; rotations of 1/size.
        let row = |n: usize, dof: usize| -> [f64; 6] {
            core::array::from_fn(|mode| {
                let mut axis = [0.0; 3];
                axis[mode % 3] = 1.0;
                match (mode < 3, dof < 3) {
                    (true, true) => axis[dof],
                    (true, false) => 0.0,
                    (false, true) => cross(axis, arm(n))[dof] / size,
                    (false, false) => axis[dof - 3] / size,
                }
            })
        };
        let mut gram = [0.0; 36];
        for &n in &nodes {
            for dof in 0..6 {
                if fixed[6 * n + dof] || grounded[6 * n + dof] > 0.0 {
                    let mut r = row(n, dof);
                    if dof >= 3 {
                        r = r.map(|v| v * size);
                    }
                    for i in 0..6 {
                        for j in 0..6 {
                            gram[6 * i + j] += r[i] * r[j];
                        }
                    }
                }
            }
        }
        let trace: f64 = (0..6).map(|i| gram[7 * i]).sum();
        let (values, vectors) = jacobi_eigh(&gram, 6);
        for (mode, value) in values.iter().enumerate() {
            if *value > 1e-14 * trace {
                continue;
            }
            let mut motion = vec![0.0; free.len()];
            for &n in &nodes {
                for dof in 0..6 {
                    if let Some(at) = position[6 * n + dof] {
                        let r = row(n, dof);
                        motion[at] = (0..6).map(|i| r[i] * vectors[6 * i + mode]).sum();
                    }
                }
            }
            out.push((MechanismKind::RigidBody, motion));
        }
    }

    for node in 0..count {
        let turns: Vec<usize> = (3..6)
            .map(|d| 6 * node + d)
            .filter(|&i| !fixed[i] && stiffness.get(i, i) > 0.0)
            .collect();
        let n = turns.len();
        if n < 2 {
            continue;
        }
        let unit: Vec<f64> = turns
            .iter()
            .map(|&i| stiffness.get(i, i).sqrt().recip())
            .collect();
        let block: Vec<f64> = (0..n * n)
            .map(|at| {
                let (i, j) = (at / n, at % n);
                stiffness.get(turns[i], turns[j]) * unit[i] * unit[j]
            })
            .collect();
        let (values, vectors) = jacobi_eigh(&block, n);
        for (mode, value) in values.iter().enumerate() {
            if *value > 1e-12 {
                continue;
            }
            let mut motion = vec![0.0; free.len()];
            for (row, &i) in turns.iter().enumerate() {
                if let Some(at) = position[i] {
                    motion[at] = unit[row] * vectors[n * row + mode];
                }
            }
            out.push((MechanismKind::OrphanCoordinate, motion));
        }
    }
    out
}

/// Member loads of one case, in member axes.
struct Applied {
    loads: Vec<Vec<LocalLoad>>,
    free: Vec<FreeStrain>,
    equivalent: Vec<V12>,
}

/// Running resultant of forces about a point, with the magnitudes that went in.
struct Resultant {
    reference: [f64; 3],
    total: [f64; 6],
    size: [f64; 2],
}

impl Resultant {
    fn new(reference: [f64; 3]) -> Self {
        Self {
            reference,
            total: [0.0; 6],
            size: [0.0; 2],
        }
    }

    fn add(&mut self, at: [f64; 3], force: [f64; 3], moment: [f64; 3]) {
        let arm = core::array::from_fn(|a| at[a] - self.reference[a]);
        let turn = cross(arm, force);
        for a in 0..3 {
            self.total[a] += force[a];
            self.total[3 + a] += turn[a] + moment[a];
        }
        self.size[0] += norm(force);
        self.size[1] += norm(turn) + norm(moment);
    }
}

impl FrameAnalysis<'_> {
    /// Solve one load case.
    ///
    /// # Errors
    /// Loads on missing members, nodes or unsupported DOFs, or non-finite input.
    pub fn solve(&self, case: &LoadCase) -> Result<StaticOutcome, SolidError> {
        let frame = self.frame;
        let applied = self.applied(case)?;
        let mut displacement = self.prescribed(case)?;
        let (condensation, mut modes) = self.condensation(&applied);
        let mut class = self.classification.class.clone();
        if !modes.is_empty() {
            if let TerminationClass::Mechanism { modes: structural } = class {
                modes.extend(structural);
            }
            modes.truncate(MAX_REPORTED_MODES);
            class = TerminationClass::Mechanism { modes };
        }
        let admits_response = matches!(
            class,
            TerminationClass::Converged | TerminationClass::NearMechanism { .. }
        );
        let solution = match &self.factored {
            Some(factored) if admits_response => {
                let load = self.node_loads(case, &applied);
                let mut product = vec![0.0; load.len()];
                frame.stiffness.spmv(&displacement, &mut product);
                let rhs: Vec<f64> = frame.free.iter().map(|&i| load[i] - product[i]).collect();
                let (free, residual) = factored.solve(&frame.reduced, &rhs);
                for (&i, u) in frame.free.iter().zip(free) {
                    displacement[i] = u;
                }
                Some(self.respond(case, &applied, &displacement, residual))
            }
            // Every DOF is held, so the supports alone set the displacements.
            None if admits_response && frame.free.is_empty() => {
                Some(self.respond(case, &applied, &displacement, 0.0))
            }
            _ => None,
        };
        Ok(StaticOutcome {
            class,
            condensation,
            solution,
        })
    }

    fn applied(&self, case: &LoadCase) -> Result<Applied, SolidError> {
        let frame = self.frame;
        let count = frame.elements.len();
        let mut loads: Vec<Vec<LocalLoad>> = vec![Vec::new(); count];
        for load in &case.member {
            let member = load.member();
            let element = frame
                .elements
                .get(member)
                .ok_or_else(|| invalid("a member load names a missing member"))?;
            loads[member].push(element.local_load(load)?);
        }
        let mut free = vec![FreeStrain::default(); count];
        let mut seen = vec![false; count];
        for strain in &case.eigenstrain {
            if strain.member >= count || std::mem::replace(&mut seen[strain.member], true) {
                return Err(invalid(
                    "a free strain names a missing member or one already strained",
                ));
            }
            if ![strain.axial, strain.gradient_y, strain.gradient_z]
                .iter()
                .all(|v| v.is_finite())
            {
                return Err(invalid("a free strain is not finite"));
            }
            // Bending strain is -y theta_z' + z theta_y'.
            free[strain.member] = FreeStrain {
                axial: strain.axial,
                curvature: [strain.gradient_z, -strain.gradient_y],
            };
        }
        for load in &case.nodal {
            if load.node >= frame.model.nodes_m.len()
                || load
                    .force_n
                    .iter()
                    .chain(&load.moment_nm)
                    .any(|v| !v.is_finite())
            {
                return Err(invalid(
                    "a nodal load must be finite and name an existing node",
                ));
            }
        }
        let equivalent = (0..count)
            .map(|i| frame.elements[i].equivalent_load(&frame.model.members[i], &loads[i], free[i]))
            .collect();
        Ok(Applied {
            loads,
            free,
            equivalent,
        })
    }

    fn prescribed(&self, case: &LoadCase) -> Result<Vec<f64>, SolidError> {
        let mut out = vec![0.0; self.frame.position.len()];
        let mut seen = vec![false; out.len()];
        for motion in &case.prescribed {
            let at = 6 * motion.node + motion.dof;
            if motion.node >= self.frame.model.nodes_m.len()
                || motion.dof >= 6
                || !motion.value.is_finite()
                || self.frame.position[at].is_some()
                || std::mem::replace(&mut seen[at], true)
            {
                return Err(invalid(
                    "a prescribed displacement must be finite, given once, and on a fixed DOF",
                ));
            }
            out[at] = motion.value;
        }
        Ok(out)
    }

    /// Receipts for every released member, and null modes that carry load.
    fn condensation(&self, applied: &Applied) -> (Vec<CondensationReceipt>, Vec<NullMode>) {
        let frame = self.frame;
        let (mut receipts, mut loaded) = (Vec::new(), Vec::new());
        for (member, element) in frame.elements.iter().enumerate() {
            if element.internal.is_empty() && element.null.is_empty() {
                continue;
            }
            let work = element.null_work(&applied.loads[member], &applied.equivalent[member]);
            let mut directions = Vec::with_capacity(work.len());
            for (null, (load_work, load_scale)) in element.null.iter().zip(work) {
                directions.push(ReleasedNullDirection {
                    motion: (0..12)
                        .filter(|&i| null.vector[i] != 0.0)
                        .map(|i| (end_dof(member, i), null.vector[i]))
                        .collect(),
                    gauge: end_dof(member, null.gauge),
                    load_work,
                    load_scale,
                });
                if load_work.abs() > RELEASED_LOAD_TOL * load_scale {
                    let mut vector = vec![0.0; frame.unknowns.len()];
                    let mut dofs = Vec::new();
                    for (at, unknown) in frame.unknowns.iter().enumerate() {
                        for i in 0..12 {
                            if null.vector[i] != 0.0 && *unknown == end_dof(member, i) {
                                vector[at] = null.vector[i];
                                dofs.push(at);
                            }
                        }
                    }
                    loaded.push(NullMode {
                        kind: MechanismKind::RigidBody,
                        dofs,
                        vector,
                        residual: 0.0,
                    });
                }
            }
            let bytes: Vec<u8> = element
                .transform
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            receipts.push(CondensationReceipt {
                member,
                condensed: element
                    .internal
                    .iter()
                    .map(|&i| end_dof(member, i))
                    .collect(),
                null_directions: directions,
                transformation: hash_domain(TRANSFORM_DOMAIN, &bytes),
            });
        }
        (receipts, loaded)
    }

    fn node_loads(&self, case: &LoadCase, applied: &Applied) -> Vec<f64> {
        let frame = self.frame;
        let mut out = vec![0.0; frame.position.len()];
        for load in &case.nodal {
            for a in 0..3 {
                out[6 * load.node + a] += load.force_n[a];
                out[6 * load.node + 3 + a] += load.moment_nm[a];
            }
        }
        for ((member, element), f) in frame
            .model
            .members
            .iter()
            .zip(&frame.elements)
            .zip(&applied.equivalent)
        {
            let global = transpose_vec(&element.kinematic, &transpose_vec(&element.transform, f));
            for (i, value) in global.iter().enumerate() {
                out[6 * member.nodes[i / 6] + i % 6] += value;
            }
        }
        out
    }

    #[allow(clippy::too_many_lines)]
    fn respond(
        &self,
        case: &LoadCase,
        applied: &Applied,
        displacement: &[f64],
        residual: f64,
    ) -> FrameSolution {
        let frame = self.frame;
        let model = &frame.model;
        let load = self.node_loads(case, applied);
        let mut product = vec![0.0; load.len()];
        frame.stiffness.spmv(displacement, &mut product);

        let at = |node: usize| -> [f64; 6] { core::array::from_fn(|i| displacement[6 * node + i]) };
        let reactions: Vec<Reaction> = model
            .supports
            .iter()
            .map(|s| Reaction {
                node: s.node,
                force: core::array::from_fn(|i| {
                    if s.fixed[i] {
                        product[6 * s.node + i] - load[6 * s.node + i]
                    } else {
                        0.0
                    }
                }),
            })
            .collect();
        let spring_reactions: Vec<Reaction> = model
            .springs
            .iter()
            .map(|s| Reaction {
                node: s.node,
                force: core::array::from_fn(|i| -s.stiffness[i] * displacement[6 * s.node + i]),
            })
            .collect();

        let mut members = Vec::with_capacity(model.members.len());
        let mut stored = 0.0;
        let mut free_strain_work = 0.0;
        let mut member_work = 0.0;
        for (index, (member, element)) in model.members.iter().zip(&frame.elements).enumerate() {
            let nodes: V12 =
                core::array::from_fn(|i| displacement[6 * member.nodes[i / 6] + i % 6]);
            let node_side = mat_vec(&element.kinematic, &nodes);
            let equivalent = &applied.equivalent[index];
            let homogeneous = mat_vec(&element.transform, &node_side);
            let particular = element.particular(equivalent);
            let ends: V12 = core::array::from_fn(|i| homogeneous[i] + particular[i]);
            let response = recover::recover(
                index,
                member,
                element,
                &ends,
                equivalent,
                &applied.loads[index],
                applied.free[index],
            );
            stored += response.strain_energy(member)
                + 0.5
                    * (0..12)
                        .map(|i| element.springs[i] * (ends[i] - node_side[i]).powi(2))
                        .sum::<f64>();
            free_strain_work += 0.5 * response.free_strain_work(applied.free[index]);
            member_work += 0.5 * response.load_work(&applied.loads[index]);
            members.push(response);
        }

        let reference = model.nodes_m[0];
        let mut loads = Resultant::new(reference);
        let mut supports = Resultant::new(reference);
        let split = |f: &[f64; 6]| ([f[0], f[1], f[2]], [f[3], f[4], f[5]]);
        let mut nodal_work = 0.0;
        for nodal in &case.nodal {
            loads.add(model.nodes_m[nodal.node], nodal.force_n, nodal.moment_nm);
            let u = at(nodal.node);
            nodal_work += 0.5
                * (0..3)
                    .map(|a| nodal.force_n[a] * u[a] + nodal.moment_nm[a] * u[3 + a])
                    .sum::<f64>();
        }
        for (element, local) in frame.elements.iter().zip(&applied.loads) {
            let place = |x: f64| -> [f64; 3] {
                core::array::from_fn(|a| element.start[a] + x * element.axes[0][a])
            };
            for load in local {
                match *load {
                    LocalLoad::Point { at, force, moment } => {
                        loads.add(
                            place(at),
                            element.to_global(force),
                            element.to_global(moment),
                        );
                    }
                    LocalLoad::Uniform { from, to, force } => loads.add(
                        place(0.5 * (from + to)),
                        element.to_global(force.map(|f| f * (to - from))),
                        [0.0; 3],
                    ),
                }
            }
        }
        let mut support_work = 0.0;
        for reaction in &reactions {
            let (force, moment) = split(&reaction.force);
            supports.add(model.nodes_m[reaction.node], force, moment);
            let u = at(reaction.node);
            support_work += 0.5 * (0..6).map(|i| reaction.force[i] * u[i]).sum::<f64>();
        }
        for (reaction, spring) in spring_reactions.iter().zip(&model.springs) {
            let (force, moment) = split(&reaction.force);
            supports.add(model.nodes_m[reaction.node], force, moment);
            let u = at(reaction.node);
            stored += 0.5
                * (0..6)
                    .map(|i| spring.stiffness[i] * u[i] * u[i])
                    .sum::<f64>();
        }
        // What it would take to hold every free strain. These forces balance each
        // other, but the solution's rounding is relative to them.
        let mut held = Resultant::new(reference);
        let mut held_energy = 0.0;
        for ((member, element), free) in
            model.members.iter().zip(&frame.elements).zip(&applied.free)
        {
            let s = member.section;
            let force = [s.young_pa * s.area_m2 * free.axial, 0.0, 0.0];
            let moment = [
                0.0,
                s.young_pa * s.iy_m4 * free.curvature[0],
                s.young_pa * s.iz_m4 * free.curvature[1],
            ];
            for x in [0.0, element.length] {
                held.add(
                    core::array::from_fn(|a| element.start[a] + x * element.axes[0][a]),
                    element.to_global(force),
                    element.to_global(moment),
                );
            }
            held_energy += 0.5
                * element.length
                * (force[0] * free.axial
                    + moment[1] * free.curvature[0]
                    + moment[2] * free.curvature[1]);
        }
        let miss: [f64; 6] = core::array::from_fn(|i| loads.total[i] + supports.total[i]);
        let relative = |error: f64, size: f64| if size > 0.0 { error / size } else { error };
        let applied_work = nodal_work + member_work;
        let energy_size =
            applied_work.abs() + support_work.abs() + free_strain_work.abs() + stored + held_energy;
        FrameSolution {
            displacements: (0..model.nodes_m.len()).map(at).collect(),
            reactions,
            spring_reactions,
            members,
            residual,
            balance: BalanceReceipt {
                reference_m: reference,
                applied: loads.total,
                reactions: supports.total,
                force_error: relative(
                    norm([miss[0], miss[1], miss[2]]),
                    loads.size[0] + supports.size[0] + held.size[0],
                ),
                moment_error: relative(
                    norm([miss[3], miss[4], miss[5]]),
                    loads.size[1] + supports.size[1] + held.size[1],
                ),
            },
            energy: EnergyReceipt {
                applied_work,
                support_work,
                free_strain_work,
                strain_energy: stored,
                error: relative(
                    (applied_work + support_work - free_strain_work - stored).abs(),
                    energy_size,
                ),
            },
        }
    }

    /// Lowest positive buckling multipliers of a solved base case.
    ///
    /// Solves `(K + lambda K_G) phi = 0` with the member axial forces of `base`.
    /// Bending of the members between nodes is resolved by the mesh: use at
    /// least four elements for each compressed member.
    ///
    /// # Errors
    /// A base case from another frame, no compressed member, a member free to
    /// swing under axial force, or a refusal of the eigensolver.
    pub fn buckling(
        &self,
        base: &FrameSolution,
        count: usize,
        steps: usize,
        reduction: PencilReduction,
    ) -> Result<FrameBuckling, SolidError> {
        let frame = self.frame;
        let model = &frame.model;
        if base.members.len() != model.members.len()
            || base.displacements.len() != model.nodes_m.len()
        {
            return Err(invalid("the base case was not solved on this frame"));
        }
        let axial: Vec<(f64, f64)> = base
            .members
            .iter()
            .map(MemberResponse::axial_mean_and_spread)
            .collect();
        let largest = axial.iter().map(|(n, _)| n.abs()).fold(0.0, f64::max);
        let matters = |n: f64| n.abs() > 1e-9 * largest;
        if !axial.iter().any(|(n, _)| *n < 0.0 && matters(*n)) {
            return Err(invalid(
                "the base case compresses no member, so nothing can buckle",
            ));
        }

        let keep = reduction == PencilReduction::KeepReleasedDofs;
        let extra: usize = if keep {
            frame.elements.iter().map(|e| e.internal.len()).sum()
        } else {
            0
        };
        let nodes = frame.free.len();
        let size = nodes + extra;
        let mut k = Coo::with_capacity(size, size, 324 * frame.elements.len());
        let mut kg = Coo::with_capacity(size, size, 324 * frame.elements.len());
        let mut next = nodes;
        let (mut under_resolved, mut averaged) = (Vec::new(), Vec::new());
        for (index, (member, element)) in model.members.iter().zip(&frame.elements).enumerate() {
            let (force, spread) = axial[index];
            let force = if matters(force) { force } else { 0.0 };
            if force != 0.0
                && element
                    .null
                    .iter()
                    .any(|n| n.gauge % 6 != 0 && n.gauge % 6 != 3)
            {
                return Err(invalid(&format!(
                    "member {index} carries axial force but its releases let it swing freely"
                )));
            }
            let released = |i: usize| member.ends[i / 6][i % 6] == EndDof::Released;
            if force < 0.0 && ((released(4) && released(10)) || (released(5) && released(11))) {
                under_resolved.push(index);
            }
            if force != 0.0 && spread > 1e-6 * force.abs() {
                averaged.push(index);
            }

            // Element-end displacement = map * (node DOFs, kept internal DOFs).
            let internal: &[usize] = if keep { &element.internal } else { &[] };
            let width = 12 + internal.len();
            let mut map = vec![0.0; 12 * width];
            for i in 0..12 {
                for j in 0..12 {
                    map[width * i + j] = if keep {
                        // A released row belongs to its own unknown, not the node.
                        if member.ends[i / 6][i % 6] == EndDof::Rigid {
                            element.kinematic[12 * i + j]
                        } else {
                            0.0
                        }
                    } else {
                        (0..12)
                            .map(|m| element.transform[12 * i + m] * element.kinematic[12 * m + j])
                            .sum()
                    };
                }
            }
            for (slot, &i) in internal.iter().enumerate() {
                map[width * i + 12 + slot] = 1.0;
            }
            let places: Vec<Option<usize>> = (0..12)
                .map(|i| frame.position[6 * member.nodes[i / 6] + i % 6])
                .chain((0..internal.len()).map(|slot| Some(next + slot)))
                .collect();
            next += internal.len();
            let geometric = element.geometric(member, force)?;
            for a in 0..width {
                let Some(row) = places[a] else { continue };
                for b in a..width {
                    let Some(col) = places[b] else { continue };
                    let (mut elastic, mut stress) = (0.0, 0.0);
                    for i in 0..12 {
                        let left = map[width * i + a];
                        if left == 0.0 {
                            continue;
                        }
                        for j in 0..12 {
                            let both = left * map[width * j + b];
                            elastic += both * element.stiffness[12 * i + j];
                            stress += both * geometric[12 * i + j];
                        }
                    }
                    for (i, spring) in element.springs.iter().enumerate() {
                        let slip = |c: usize| {
                            let node = if c < 12 {
                                element.kinematic[12 * i + c]
                            } else {
                                0.0
                            };
                            map[width * i + c] - node
                        };
                        elastic += spring * slip(a) * slip(b);
                    }
                    k.push(row, col, elastic);
                    kg.push(row, col, stress);
                    if a != b {
                        k.push(col, row, elastic);
                        kg.push(col, row, stress);
                    }
                }
            }
        }
        for spring in &model.springs {
            for (dof, &stiffness) in spring.stiffness.iter().enumerate() {
                if let Some(at) = frame.position[6 * spring.node + dof] {
                    k.push(at, at, stiffness);
                }
            }
        }
        let map: Vec<Option<usize>> = (0..size).map(Some).collect();
        let found = buckling_loads(&k.assemble(), &kg.assemble(), &map, count, steps)?;
        let modes = found
            .modes
            .iter()
            .map(|mode| {
                (0..model.nodes_m.len())
                    .map(|node| {
                        core::array::from_fn(|i| {
                            frame.position[6 * node + i].map_or(0.0, |at| mode[at])
                        })
                    })
                    .collect()
            })
            .collect();
        Ok(FrameBuckling {
            load_factors: found.loads,
            modes,
            relative_residuals: found.relative_residuals,
            modes_excluded: BUCKLING_MODES_EXCLUDED,
            spectrum_completeness: "not_certified",
            under_resolved_member_buckling: under_resolved,
            averaged_axial_force: averaged,
            reduction,
        })
    }
}
