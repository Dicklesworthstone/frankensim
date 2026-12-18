//! Geometrically exact Cosserat / Simo-Reissner rod dynamics on `SO(3)`/`SE(3)`.
//!
//! Extends the single native Cosserat rod owner (`crate::rod`) with:
//! - exact Simo-Tarnow-Doblaré (1995) / Gonzalez (2000) energy-momentum
//!   conserving Lie-group time integration (`step_energy_momentum`), using
//!   canonical `fs_ga::So3` exponential updates and exact Noether-balanced
//!   segment resultants so total energy, linear momentum, and spatial angular
//!   momentum are conserved to Newton/machine tolerance in free flight;
//! - exact analytical Lie-group curved/nonuniform statics (`solve_static`);
//! - exact analytical tangent stiffness and lumped inertia assembly in sparse
//!   `fs_sparse::Csr` format (`linearize_about`);
//! - banded LU linear solves (`kl, ku <= 11`, `O(N)` per Newton iteration);
//! - explicit `omega_max * dt` admission checks, segment caps, canonical-frame
//!   validation, cooperative `fs_exec::Cx` cancellation, and atomic refusal on
//!   Newton stall (never accepting a best stalled iterate).

use crate::SolidError;
use crate::rod::derivatives::analytic::{Kinematics, add, array, hat, scale, vadd, vector, vsub};
use crate::rod::reference::{
    MAX_DYNAMIC_ROD_SEGMENTS, RodReference, ValidatedReference, admit_canonical_frame,
    relative_strains_validated, strain_energy_validated, validate_so3_canonical,
};
use crate::rod::{Rod, RodSection, group_error};
use fs_exec::Cx;
use fs_ga::{
    Mat3, So3, So3Tangent, Vec3, so3_left_jacobian_inverse, so3_right_jacobian,
    so3_right_jacobian_inverse,
};
use fs_material::section::ConcentricShearSection;
use fs_math::det;
use fs_sparse::{Coo, Csr};

/// Maximum Newton iterations permitted by any [`NewtonBudget`].
pub const MAX_ROD_NEWTON_ITERS: usize = 128;

/// Strict margin below π for a single step's nodal rotation vector `||theta||`.
const STEP_ROTATION_CUT_MARGIN_RAD: f64 = 1e-4;

/// Segment-wise translational and rotary inertia per unit reference arc length.
#[derive(Clone, Debug, PartialEq)]
pub struct RodInertia {
    /// Mass per unit reference length `rho * A` [kg/m], one entry per segment.
    pub line_density_kg_m: Vec<f64>,
    /// Principal rotary inertia per unit reference length `[rho*J1, rho*I2, rho*I3]`
    /// [kg·m] in body axes, one entry per segment.
    pub rotary_kg_m: Vec<[f64; 3]>,
}

impl RodInertia {
    /// Construct uniform inertia across `segments` segments.
    ///
    /// # Errors
    /// Refuses zero/oversized segment count or non-positive/non-finite inertia.
    pub fn try_uniform(
        segments: usize,
        line_density_kg_m: f64,
        rotary_kg_m: [f64; 3],
    ) -> Result<Self, SolidError> {
        if segments == 0 || segments > MAX_DYNAMIC_ROD_SEGMENTS {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "rod inertia requires 1..={MAX_DYNAMIC_ROD_SEGMENTS} segments"
                ),
            });
        }
        let candidate = Self {
            line_density_kg_m: vec![line_density_kg_m; segments],
            rotary_kg_m: vec![rotary_kg_m; segments],
        };
        candidate.validate(segments)?;
        Ok(candidate)
    }

    /// Derive consistent translational (`rho * A`) and circular-section rotary
    /// inertia (`[2*rho*I, rho*I, rho*I]`) directly from a source-bound
    /// [`ConcentricShearSection`].
    ///
    /// # Errors
    /// Refuses zero/oversized segment counts or unrepresentable layer integrals.
    pub fn try_from_concentric_section(
        segments: usize,
        section: &ConcentricShearSection,
    ) -> Result<Self, SolidError> {
        if segments == 0 || segments > MAX_DYNAMIC_ROD_SEGMENTS {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "rod inertia requires 1..={MAX_DYNAMIC_ROD_SEGMENTS} segments"
                ),
            });
        }
        let line_density = section.elastic().line_density_kg_m();
        let mut rho_i = 0.0;
        for layer in section.elastic().layer_integrals() {
            let contrib = layer.density_kg_m3() * layer.second_moment_m4();
            if !contrib.is_finite() || contrib <= 0.0 {
                return Err(SolidError::InvalidInput {
                    what: "concentric section rotary inertia integral is unrepresentable".into(),
                });
            }
            rho_i += contrib;
        }
        Self::try_uniform(segments, line_density, [2.0 * rho_i, rho_i, rho_i])
    }

    pub(crate) fn validate(&self, segments: usize) -> Result<(), SolidError> {
        if self.line_density_kg_m.len() != segments || self.rotary_kg_m.len() != segments {
            return Err(SolidError::InvalidInput {
                what: "rod inertia length does not match segment count".into(),
            });
        }
        for (seg, (&rho_a, &rot)) in self
            .line_density_kg_m
            .iter()
            .zip(&self.rotary_kg_m)
            .enumerate()
        {
            if !rho_a.is_finite()
                || rho_a <= 0.0
                || rot.iter().any(|&v| !v.is_finite() || v <= 0.0)
            {
                return Err(SolidError::InvalidInput {
                    what: format!(
                        "rod segment {seg} requires finite strictly positive line density and rotary inertia"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Compute lumped nodal translational masses `[kg]` and body-frame principal
    /// rotary inertias `[kg·m^2]` by half-segment integration over `reference`.
    pub(crate) fn lumped_nodal(
        &self,
        valid: &ValidatedReference,
    ) -> Result<(Vec<f64>, Vec<[f64; 3]>), SolidError> {
        let segs = valid.segment_lengths_m.len();
        self.validate(segs)?;
        let nodes = segs + 1;
        let mut mass = vec![0.0; nodes];
        let mut rot = vec![[0.0; 3]; nodes];
        for seg in 0..segs {
            let half_l = 0.5 * valid.segment_lengths_m[seg];
            let dm = half_l * self.line_density_kg_m[seg];
            let dr = [
                half_l * self.rotary_kg_m[seg][0],
                half_l * self.rotary_kg_m[seg][1],
                half_l * self.rotary_kg_m[seg][2],
            ];
            for node in [seg, seg + 1] {
                mass[node] += dm;
                for c in 0..3 {
                    rot[node][c] += dr[c];
                }
            }
        }
        if mass.iter().any(|&m| !m.is_finite() || m <= 0.0)
            || rot.iter().flatten().any(|&j| !j.is_finite() || j <= 0.0)
        {
            return Err(SolidError::InvalidInput {
                what: "lumped nodal rod inertia is unrepresentable".into(),
            });
        }
        Ok((mass, rot))
    }
}

/// Newton solver budget and convergence tolerances tied to energy closure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewtonBudget {
    /// Maximum Newton iterations per step (`1..=MAX_ROD_NEWTON_ITERS`).
    pub max_iters: usize,
    /// Physical force/couple residual norm tolerance.
    pub residual_tol: f64,
    /// Relative per-step energy-balance tolerance budget (`<= 0` disables only
    /// on pure statics; dynamics requires `> 0`).
    pub energy_tol_rel: f64,
    /// Maximum backtracking halvings per Newton iteration.
    pub max_line_search: usize,
}

impl Default for NewtonBudget {
    fn default() -> Self {
        Self {
            max_iters: 32,
            residual_tol: 1e-11,
            energy_tol_rel: 1e-10,
            max_line_search: 12,
        }
    }
}

impl NewtonBudget {
    fn validate(&self, require_energy_tol: bool) -> Result<(), SolidError> {
        if self.max_iters == 0
            || self.max_iters > MAX_ROD_NEWTON_ITERS
            || !self.residual_tol.is_finite()
            || self.residual_tol <= 0.0
            || !self.energy_tol_rel.is_finite()
            || (require_energy_tol && self.energy_tol_rel <= 0.0)
            || self.max_line_search == 0
            || self.max_line_search > 32
        {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "invalid rod NewtonBudget (max_iters in 1..={MAX_ROD_NEWTON_ITERS}, positive tolerances required)"
                ),
            });
        }
        Ok(())
    }
}

/// Per-node kinematic boundary conditions (`true` = constrained/fixed DOF).
///
/// Translational constraints act in world `[x, y, z]` coordinates; rotational
/// constraints act in the start-of-step nodal body frame `[theta_1, theta_2, theta_3]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RodBoundary {
    /// Fixed world-position flags `[x, y, z]` per node.
    pub fixed_position: Vec<[bool; 3]>,
    /// Fixed body-rotation flags `[rx, ry, rz]` per node.
    pub fixed_rotation: Vec<[bool; 3]>,
}

impl RodBoundary {
    /// Completely unconstrained (free-free) rod.
    #[must_use]
    pub fn free(nodes: usize) -> Self {
        Self {
            fixed_position: vec![[false; 3]; nodes],
            fixed_rotation: vec![[false; 3]; nodes],
        }
    }

    /// Cantilever clamped at node `0` (all 6 DOFs fixed), all other nodes free.
    #[must_use]
    pub fn clamped_root(nodes: usize) -> Self {
        let mut bc = Self::free(nodes);
        if nodes > 0 {
            bc.fixed_position[0] = [true; 3];
            bc.fixed_rotation[0] = [true; 3];
        }
        bc
    }

    /// Pinned at both endpoints (`node 0` and `node N-1` fixed in translation).
    /// When `fix_end_torsion` is `true`, axial rotation `theta_1` is also fixed
    /// at both endpoints so torsional rigid-body drift is prevented.
    #[must_use]
    pub fn pinned_pinned(nodes: usize, fix_end_torsion: bool) -> Self {
        let mut bc = Self::free(nodes);
        if nodes >= 2 {
            bc.fixed_position[0] = [true; 3];
            bc.fixed_position[nodes - 1] = [true; 3];
            if fix_end_torsion {
                bc.fixed_rotation[0][0] = true;
                bc.fixed_rotation[nodes - 1][0] = true;
            }
        }
        bc
    }

    fn validate_and_free_dofs(&self, nodes: usize) -> Result<Vec<usize>, SolidError> {
        if self.fixed_position.len() != nodes || self.fixed_rotation.len() != nodes {
            return Err(SolidError::InvalidInput {
                what: "rod boundary length does not match node count".into(),
            });
        }
        let mut free = Vec::with_capacity(6 * nodes);
        for node in 0..nodes {
            for c in 0..3 {
                if !self.fixed_position[node][c] {
                    free.push(6 * node + c);
                }
            }
            for c in 0..3 {
                if !self.fixed_rotation[node][c] {
                    free.push(6 * node + 3 + c);
                }
            }
        }
        Ok(free)
    }
}

/// Time-stepping options and admission guards for [`DynamicRod::step_energy_momentum`].
#[derive(Clone, Debug, PartialEq)]
pub struct RodDynamicsOptions {
    /// Time step `dt` [s] (must be finite and strictly positive).
    pub dt_s: f64,
    /// Newton solver iteration/tolerance budget.
    pub newton: NewtonBudget,
    /// Maximum admitted spectral step parameter `omega_max * dt` (dimensionless).
    /// Steps exceeding this bound are refused before Newton begins.
    pub omega_dt_bound: f64,
    /// Caller-declared segment cap (`1..=MAX_DYNAMIC_ROD_SEGMENTS`).
    pub segment_cap: usize,
    /// Boundary constraints applied during the step.
    pub boundary: RodBoundary,
}

impl RodDynamicsOptions {
    /// Default options for a clamped cantilever rod of `nodes` nodes.
    #[must_use]
    pub fn clamped_default(dt_s: f64, nodes: usize) -> Self {
        Self {
            dt_s,
            newton: NewtonBudget::default(),
            omega_dt_bound: 100.0,
            segment_cap: MAX_DYNAMIC_ROD_SEGMENTS,
            boundary: RodBoundary::clamped_root(nodes),
        }
    }
}

/// Complete dynamic state of a Cosserat rod: positions, canonical `SO(3)`
/// frames, nodal world velocities, and nodal body-frame angular velocities.
#[derive(Clone, Debug)]
pub struct RodState {
    /// Spatial pose and section carrier.
    pub rod: Rod,
    /// Nodal translational velocity `v_a` in world coordinates [m/s].
    pub velocity_m_s: Vec<[f64; 3]>,
    /// Nodal angular velocity `Omega_a` in body coordinates [rad/s]
    /// (`R_dot = R * hat(Omega)`).
    pub body_angular_velocity: Vec<[f64; 3]>,
}

impl RodState {
    /// Create a zero-velocity state from an existing [`Rod`].
    #[must_use]
    pub fn at_rest(rod: Rod) -> Self {
        let nodes = rod.positions.len();
        Self {
            rod,
            velocity_m_s: vec![[0.0; 3]; nodes],
            body_angular_velocity: vec![[0.0; 3]; nodes],
        }
    }

    /// Create a zero-velocity state positioned at a [`RodReference`].
    ///
    /// # Errors
    /// Refuses invalid reference geometry.
    pub fn from_reference(
        reference: &RodReference,
        section: RodSection,
    ) -> Result<Self, SolidError> {
        let valid = reference.validate_with_cap(MAX_DYNAMIC_ROD_SEGMENTS)?;
        let nodes = reference.node_count();
        let rod = Rod {
            positions: reference.positions_m.clone(),
            frames: reference.frames.clone(),
            l0: valid.segment_lengths_m[0],
            section,
        };
        Ok(Self {
            rod,
            velocity_m_s: vec![[0.0; 3]; nodes],
            body_angular_velocity: vec![[0.0; 3]; nodes],
        })
    }

    /// Validate state dimensions, finiteness, and canonical `SO(3)` frames.
    ///
    /// # Errors
    /// Refuses mismatched lengths, non-finite values, or non-canonical frames.
    pub fn validate(&self, expected_nodes: usize) -> Result<(), SolidError> {
        if self.rod.positions.len() != expected_nodes
            || self.rod.frames.len() != expected_nodes
            || self.velocity_m_s.len() != expected_nodes
            || self.body_angular_velocity.len() != expected_nodes
        {
            return Err(SolidError::InvalidInput {
                what: "rod dynamic state lengths do not match reference node count".into(),
            });
        }
        if self.rod.positions.iter().flatten().any(|v| !v.is_finite())
            || self.velocity_m_s.iter().flatten().any(|v| !v.is_finite())
            || self
                .body_angular_velocity
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(SolidError::InvalidInput {
                what: "rod dynamic state contains non-finite numbers".into(),
            });
        }
        for &frame in &self.rod.frames {
            validate_so3_canonical(frame)?;
        }
        Ok(())
    }

    /// Deterministic little-endian binary checkpoint of the complete dynamic
    /// state (exact IEEE-754 bit preservation for G5 checkpoint/resume replay).
    #[must_use]
    pub fn to_checkpoint_bytes(&self) -> Vec<u8> {
        let nodes = self.rod.positions.len();
        let mut out = Vec::with_capacity(8 + 5 * 8 + nodes * 13 * 8);
        out.extend_from_slice(&(nodes as u64).to_le_bytes());
        for val in [
            self.rod.l0,
            self.rod.section.ea,
            self.rod.section.ga,
            self.rod.section.gj,
            self.rod.section.ei,
        ] {
            out.extend_from_slice(&val.to_le_bytes());
        }
        for a in 0..nodes {
            for v in self.rod.positions[a] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let q = self.rod.frames[a].as_quat();
            for v in [q.w, q.x, q.y, q.z] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in self.velocity_m_s[a] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in self.body_angular_velocity[a] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Restore a [`RodState`] bitwise from [`Self::to_checkpoint_bytes`],
    /// validating canonical quaternions and finite values.
    ///
    /// # Errors
    /// Refuses truncated buffers, oversized node counts, or non-canonical frames.
    pub fn from_checkpoint_bytes(bytes: &[u8]) -> Result<Self, SolidError> {
        let read_f64 = |slice: &[u8], off: &mut usize| -> Result<f64, SolidError> {
            let end = off.checked_add(8).ok_or_else(|| SolidError::InvalidInput {
                what: "rod checkpoint offset overflow".into(),
            })?;
            if end > slice.len() {
                return Err(SolidError::InvalidInput {
                    what: "rod checkpoint buffer truncated".into(),
                });
            }
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&slice[*off..end]);
            *off = end;
            Ok(f64::from_le_bytes(arr))
        };
        if bytes.len() < 8 {
            return Err(SolidError::InvalidInput {
                what: "rod checkpoint header truncated".into(),
            });
        }
        let mut n_arr = [0u8; 8];
        n_arr.copy_from_slice(&bytes[0..8]);
        let nodes = usize::try_from(u64::from_le_bytes(n_arr)).map_err(|_| {
            SolidError::InvalidInput {
                what: "rod checkpoint node count out of range".into(),
            }
        })?;
        if nodes < 2 || nodes - 1 > MAX_DYNAMIC_ROD_SEGMENTS {
            return Err(SolidError::InvalidInput {
                what: "rod checkpoint node count outside admitted range".into(),
            });
        }
        let mut off = 8usize;
        let l0 = read_f64(bytes, &mut off)?;
        let ea = read_f64(bytes, &mut off)?;
        let ga = read_f64(bytes, &mut off)?;
        let gj = read_f64(bytes, &mut off)?;
        let ei = read_f64(bytes, &mut off)?;
        let mut positions = Vec::with_capacity(nodes);
        let mut frames = Vec::with_capacity(nodes);
        let mut velocity_m_s = Vec::with_capacity(nodes);
        let mut body_angular_velocity = Vec::with_capacity(nodes);
        for _ in 0..nodes {
            positions.push([
                read_f64(bytes, &mut off)?,
                read_f64(bytes, &mut off)?,
                read_f64(bytes, &mut off)?,
            ]);
            let q = [
                read_f64(bytes, &mut off)?,
                read_f64(bytes, &mut off)?,
                read_f64(bytes, &mut off)?,
                read_f64(bytes, &mut off)?,
            ];
            frames.push(admit_canonical_frame(q)?);
            velocity_m_s.push([
                read_f64(bytes, &mut off)?,
                read_f64(bytes, &mut off)?,
                read_f64(bytes, &mut off)?,
            ]);
            body_angular_velocity.push([
                read_f64(bytes, &mut off)?,
                read_f64(bytes, &mut off)?,
                read_f64(bytes, &mut off)?,
            ]);
        }
        if off != bytes.len() {
            return Err(SolidError::InvalidInput {
                what: "rod checkpoint buffer has trailing bytes".into(),
            });
        }
        let state = Self {
            rod: Rod {
                positions,
                frames,
                l0,
                section: RodSection { ea, ga, gj, ei },
            },
            velocity_m_s,
            body_angular_velocity,
        };
        state.validate(nodes)?;
        Ok(state)
    }
}

/// Concentrated force and moment applied to a single named node (termination
/// or interior port hook).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodalLoad {
    /// Target node index (`0..node_count`).
    pub node: usize,
    /// Applied world-frame force [N].
    pub force_world_n: [f64; 3],
    /// Applied moment [N·m] (in world coordinates if `moment_in_world_frame`
    /// is `true`, otherwise follower moment in the node's body frame).
    pub moment_nm: [f64; 3],
    /// Coordinate convention for `moment_nm`.
    pub moment_in_world_frame: bool,
}

/// External loads acting on a rod during a static solve or dynamic time step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RodLoads {
    /// Concentrated nodal forces and couples (accumulated if multiple entries
    /// target the same node).
    pub nodal: Vec<NodalLoad>,
    /// Uniform world-frame gravity acceleration [m/s^2].
    pub gravity_m_s2: [f64; 3],
}

impl RodLoads {
    /// Zero external loads (free flight).
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Single concentrated load at the tip (`node = nodes - 1`).
    #[must_use]
    pub fn tip(
        nodes: usize,
        force_world_n: [f64; 3],
        moment_nm: [f64; 3],
        moment_in_world_frame: bool,
    ) -> Self {
        Self {
            nodal: vec![NodalLoad {
                node: nodes.saturating_sub(1),
                force_world_n,
                moment_nm,
                moment_in_world_frame,
            }],
            gravity_m_s2: [0.0; 3],
        }
    }

    fn validate(&self, nodes: usize) -> Result<(), SolidError> {
        if self.gravity_m_s2.iter().any(|v| !v.is_finite()) {
            return Err(SolidError::InvalidInput {
                what: "rod gravity acceleration must be finite".into(),
            });
        }
        for load in &self.nodal {
            if load.node >= nodes
                || load.force_world_n.iter().any(|v| !v.is_finite())
                || load.moment_nm.iter().any(|v| !v.is_finite())
            {
                return Err(SolidError::InvalidInput {
                    what: "rod nodal load index out of range or contains non-finite value".into(),
                });
            }
        }
        Ok(())
    }
}

/// Conservation and convergence receipt emitted by every accepted
/// [`DynamicRod::step_energy_momentum`] step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RodStepReceipt {
    /// Total mechanical energy `T + V` at end of step [J].
    pub energy_j: f64,
    /// Kinetic energy `T` at end of step [J].
    pub kinetic_energy_j: f64,
    /// Elastic strain energy `V` at end of step [J].
    pub potential_energy_j: f64,
    /// Total world linear momentum `P = sum m_a v_a` [kg·m/s].
    pub linear_momentum: [f64; 3],
    /// Total spatial angular momentum about origin
    /// `J = sum (r_a x m_a v_a + R_a J_a Omega_a)` [kg·m^2/s].
    pub angular_momentum: [f64; 3],
    /// Number of Newton iterations required for convergence.
    pub newton_iters: usize,
    /// Final Euclidean physical residual norm.
    pub residual: f64,
    /// Discrete external mechanical work done over the step [J].
    pub work_in_j: f64,
    /// Admitted spectral step product `omega_max * dt` checked before stepping.
    pub max_omega_dt: f64,
}

/// Geometrically exact Cosserat / Simo-Reissner dynamic rod model combining
/// curved/nonuniform reference geometry, per-segment stiffnesses, and inertia.
#[derive(Clone, Debug)]
pub struct DynamicRod {
    reference: RodReference,
    valid: ValidatedReference,
    sections: Vec<RodSection>,
    inertia: RodInertia,
    nodal_mass: Vec<f64>,
    nodal_rotary: Vec<[f64; 3]>,
}

impl DynamicRod {
    /// Construct a uniform-section dynamic rod on `reference` with `inertia`.
    ///
    /// # Errors
    /// Refuses invalid reference geometry, non-positive stiffnesses, or
    /// incompatible inertia.
    pub fn try_new(
        reference: RodReference,
        section: RodSection,
        inertia: RodInertia,
    ) -> Result<Self, SolidError> {
        let segs = reference.segment_count();
        Self::try_from_sections(reference, vec![section; segs], inertia)
    }

    /// Construct a heterogeneous dynamic rod with per-segment sections on
    /// `reference`.
    ///
    /// # Errors
    /// Refuses invalid reference geometry, section counts, non-positive
    /// stiffnesses, or incompatible inertia.
    pub fn try_from_sections(
        reference: RodReference,
        sections: Vec<RodSection>,
        inertia: RodInertia,
    ) -> Result<Self, SolidError> {
        let valid = reference.validate_with_cap(MAX_DYNAMIC_ROD_SEGMENTS)?;
        let segs = valid.segment_lengths_m.len();
        if sections.len() != segs {
            return Err(SolidError::InvalidInput {
                what: "rod section count does not match reference segment count".into(),
            });
        }
        for (seg, s) in sections.iter().enumerate() {
            if ![s.ea, s.ga, s.gj, s.ei]
                .iter()
                .all(|&v| v.is_finite() && v > 0.0)
            {
                return Err(SolidError::InvalidInput {
                    what: format!(
                        "rod segment {seg} requires finite strictly positive EA, GA, GJ, EI"
                    ),
                });
            }
        }
        let (nodal_mass, nodal_rotary) = inertia.lumped_nodal(&valid)?;
        Ok(Self {
            reference,
            valid,
            sections,
            inertia,
            nodal_mass,
            nodal_rotary,
        })
    }

    /// Access the stress-free reference configuration.
    #[must_use]
    pub const fn reference(&self) -> &RodReference {
        &self.reference
    }

    /// Access per-segment stiffnesses.
    #[must_use]
    pub fn sections(&self) -> &[RodSection] {
        &self.sections
    }

    /// Access per-segment inertia properties.
    #[must_use]
    pub const fn inertia(&self) -> &RodInertia {
        &self.inertia
    }

    /// Number of nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.reference.node_count()
    }

    /// Number of segments.
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.reference.segment_count()
    }

    /// Elastic strain energy [J] of `state`.
    ///
    /// # Errors
    /// Refuses invalid state dimensions or non-canonical frames.
    pub fn potential_energy(&self, state: &RodState) -> Result<f64, SolidError> {
        state.validate(self.node_count())?;
        strain_energy_validated(
            &self.valid,
            &state.rod.positions,
            &state.rod.frames,
            &self.sections,
        )
    }

    /// Kinetic energy `T = sum_a (0.5 m_a |v_a|^2 + 0.5 Omega_a^T J_a Omega_a)` [J].
    ///
    /// # Errors
    /// Refuses invalid state dimensions or non-finite values.
    pub fn kinetic_energy(&self, state: &RodState) -> Result<f64, SolidError> {
        state.validate(self.node_count())?;
        let mut ke = 0.0;
        for a in 0..self.node_count() {
            let v = state.velocity_m_s[a];
            let w = state.body_angular_velocity[a];
            let j = self.nodal_rotary[a];
            ke += 0.5 * self.nodal_mass[a] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            ke += 0.5 * (j[0] * w[0] * w[0] + j[1] * w[1] * w[1] + j[2] * w[2] * w[2]);
        }
        if !ke.is_finite() {
            return Err(SolidError::InvalidInput {
                what: "rod kinetic energy is not finite".into(),
            });
        }
        Ok(ke)
    }

    /// Total world linear momentum `P = sum_a m_a v_a` [kg·m/s].
    ///
    /// # Errors
    /// Refuses invalid state dimensions.
    pub fn linear_momentum(&self, state: &RodState) -> Result<[f64; 3], SolidError> {
        state.validate(self.node_count())?;
        let mut p = [0.0; 3];
        for a in 0..self.node_count() {
            let m = self.nodal_mass[a];
            let v = state.velocity_m_s[a];
            p[0] += m * v[0];
            p[1] += m * v[1];
            p[2] += m * v[2];
        }
        Ok(p)
    }

    /// Total spatial angular momentum about the world origin
    /// `J = sum_a (r_a x (m_a v_a) + R_a J_a Omega_a)` [kg·m^2/s].
    ///
    /// # Errors
    /// Refuses invalid state dimensions or frame failures.
    pub fn angular_momentum(&self, state: &RodState) -> Result<[f64; 3], SolidError> {
        state.validate(self.node_count())?;
        let mut j_tot = [0.0; 3];
        for a in 0..self.node_count() {
            let m = self.nodal_mass[a];
            let r = vector(state.rod.positions[a]);
            let p = vector(state.velocity_m_s[a]).scale(m);
            let orbital = r.cross(p);
            let j_body = Vec3::new(
                self.nodal_rotary[a][0] * state.body_angular_velocity[a][0],
                self.nodal_rotary[a][1] * state.body_angular_velocity[a][1],
                self.nodal_rotary[a][2] * state.body_angular_velocity[a][2],
            );
            let spin = state.rod.frames[a].rotate(j_body).map_err(group_error)?;
            j_tot[0] += orbital.x + spin.x;
            j_tot[1] += orbital.y + spin.y;
            j_tot[2] += orbital.z + spin.z;
        }
        Ok(j_tot)
    }

    /// Assemble exact analytical Lie-group internal gradient (world force +
    /// body-frame torque at every node) and optional sparse tangent stiffness
    /// matrix `K_t` on the free DOFs declared by `boundary`.
    ///
    /// Uses `Kinematics::linearize` directly on every segment with exact
    /// curved/nonuniform reference strain offsets `(s0, phi0)`.
    ///
    /// # Errors
    /// Refuses invalid states, segment rotations at the `SO(3)` cut, or
    /// non-finite entries.
    pub fn assemble_static_tangent(
        &self,
        positions_m: &[[f64; 3]],
        frames: &[So3],
        boundary: &RodBoundary,
        include_tangent: bool,
    ) -> Result<(Vec<[f64; 6]>, Option<Csr>), SolidError> {
        let nodes = self.node_count();
        if positions_m.len() != nodes || frames.len() != nodes {
            return Err(SolidError::InvalidInput {
                what: "rod configuration length does not match reference node count".into(),
            });
        }
        for &frame in frames {
            validate_so3_canonical(frame)?;
        }
        let free = boundary.validate_and_free_dofs(nodes)?;
        let n_free = free.len();
        let mut row_of = vec![usize::MAX; 6 * nodes];
        for (idx, &dof) in free.iter().enumerate() {
            row_of[dof] = idx;
        }
        let mut grad = vec![[0.0; 6]; nodes];
        let mut coo = include_tangent.then(|| Coo::with_capacity(n_free, n_free, 144 * self.segment_count()));
        for seg in 0..self.segment_count() {
            let l0 = self.valid.segment_lengths_m[seg];
            let (s0, phi0) = self.valid.ref_kinematics[seg];
            let kin = Kinematics::from_nodes(positions_m, frames, l0, seg)?;
            let (g_raw, k_raw) = kin.strains();
            let s_cur = [g_raw[0] + 1.0, g_raw[1], g_raw[2]];
            let dg = [s_cur[0] - s0[0], s_cur[1] - s0[1], s_cur[2] - s0[2]];
            let dk = [
                k_raw[0] - phi0[0] / l0,
                k_raw[1] - phi0[1] / l0,
                k_raw[2] - phi0[2] / l0,
            ];
            let sec = self.sections[seg];
            let resp = kin.linearize(
                Vec3::new(sec.ea * dg[0], sec.ga * dg[1], sec.ga * dg[2]),
                Vec3::new(sec.gj * dk[0], sec.ei * dk[1], sec.ei * dk[2]),
                [sec.ea, sec.ga, sec.ga],
                [sec.gj, sec.ei, sec.ei],
                include_tangent,
            )?;
            let pair = [seg, seg + 1];
            for (side, &node) in pair.iter().enumerate() {
                for c in 0..6 {
                    grad[node][c] += resp.gradient[side][c];
                }
            }
            if let (Some(coo_mat), Some(local_k)) = (&mut coo, &resp.tangent) {
                for r_local in 0..12 {
                    let r_dof = 6 * pair[r_local / 6] + (r_local % 6);
                    let r_idx = row_of[r_dof];
                    if r_idx == usize::MAX {
                        continue;
                    }
                    for c_local in 0..12 {
                        let c_dof = 6 * pair[c_local / 6] + (c_local % 6);
                        let c_idx = row_of[c_dof];
                        if c_idx != usize::MAX {
                            let val = local_k[r_local][c_local];
                            if val != 0.0 {
                                coo_mat.push(r_idx, c_idx, val);
                            }
                        }
                    }
                }
            }
        }
        if grad.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SolidError::InvalidInput {
                what: "rod analytical static gradient is not finite".into(),
            });
        }
        let csr = coo.map(|c| c.assemble());
        Ok((grad, csr))
    }

    /// Assemble exact sparse analytical tangent stiffness `K_t` and lumped
    /// diagonal inertia matrix `M` on the free DOFs declared by `boundary`,
    /// suitable for generalized eigenanalysis `(K_t, M)` of small-amplitude
    /// modes about a prestressed or curved equilibrium `state`.
    ///
    /// # Errors
    /// Refuses invalid states, non-canonical frames, or segment rotations near
    /// the `SO(3)` cut.
    pub fn linearize_about(
        &self,
        state: &RodState,
        boundary: &RodBoundary,
    ) -> Result<(Csr, Csr), SolidError> {
        state.validate(self.node_count())?;
        let (_, k_opt) = self.assemble_static_tangent(
            &state.rod.positions,
            &state.rod.frames,
            boundary,
            true,
        )?;
        let k_csr = k_opt.ok_or_else(|| SolidError::InternalInvariant {
            what: "linearize_about expected tangent CSR".into(),
        })?;
        let free = boundary.validate_and_free_dofs(self.node_count())?;
        let n_free = free.len();
        let mut m_coo = Coo::with_capacity(n_free, n_free, n_free);
        for (idx, &dof) in free.iter().enumerate() {
            let node = dof / 6;
            let comp = dof % 6;
            let entry = if comp < 3 {
                self.nodal_mass[node]
            } else {
                self.nodal_rotary[node][comp - 3]
            };
            m_coo.push(idx, idx, entry);
        }
        Ok((k_csr, m_coo.assemble()))
    }

    /// Compute a conservative deterministic Gershgorin upper bound on the
    /// maximum linearized angular frequency `omega_max` [rad/s] of `(K_t, M)`
    /// at `state` under `boundary`.
    ///
    /// # Errors
    /// Propagates linearization refusals.
    pub fn max_angular_frequency_rad_s(
        &self,
        state: &RodState,
        boundary: &RodBoundary,
    ) -> Result<f64, SolidError> {
        let (k_csr, m_csr) = self.linearize_about(state, boundary)?;
        let n = k_csr.nrows();
        if n == 0 {
            return Ok(0.0);
        }
        let mut inv_sqrt_m = vec![0.0; n];
        for i in 0..n {
            let m_ii = m_csr.get(i, i);
            if !m_ii.is_finite() || m_ii <= 0.0 {
                return Err(SolidError::InvalidInput {
                    what: "non-positive diagonal inertia in spectral frequency bound".into(),
                });
            }
            inv_sqrt_m[i] = 1.0 / det::sqrt(m_ii);
        }
        // Symmetric Gershgorin upper bound on M^{-1/2} K_sym M^{-1/2}:
        // lambda_max <= max_i sum_j |K_ij| / sqrt(m_i m_j).
        let mut lambda_max = 0.0f64;
        for i in 0..n {
            let mut row_abs = 0.0;
            let (cols, vals) = k_csr.row(i);
            for (&j, &val) in cols.iter().zip(vals) {
                row_abs += val.abs() * inv_sqrt_m[i] * inv_sqrt_m[j];
            }
            if row_abs > lambda_max {
                lambda_max = row_abs;
            }
        }
        let omega = det::sqrt(lambda_max.max(0.0));
        if !omega.is_finite() {
            return Err(SolidError::InvalidInput {
                what: "rod spectral frequency bound is not finite".into(),
            });
        }
        Ok(omega)
    }

    /// Solve geometrically exact curved/nonuniform Cosserat rod statics under
    /// load stepping using exact analytical Lie-group tangents (`Kinematics::linearize`)
    /// and banded LU factorization.
    ///
    /// Atomic on failure: returns a fresh converged [`Rod`] and per-load-step
    /// physical residual norms without mutating `initial`.
    ///
    /// # Errors
    /// Refuses invalid loads, budgets, non-canonical frames, cancellation, or
    /// stalled Newton iterations.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn solve_static(
        &self,
        initial: &Rod,
        loads: &RodLoads,
        boundary: &RodBoundary,
        load_steps: usize,
        newton: &NewtonBudget,
        cx: &Cx<'_>,
    ) -> Result<(Rod, Vec<f64>), SolidError> {
        cx.checkpoint().map_err(|_| SolidError::Cancelled)?;
        let nodes = self.node_count();
        if initial.positions.len() != nodes || initial.frames.len() != nodes {
            return Err(SolidError::InvalidInput {
                what: "initial rod length does not match reference node count".into(),
            });
        }
        for &f in &initial.frames {
            validate_so3_canonical(f)?;
        }
        if load_steps == 0 || load_steps > 256 {
            return Err(SolidError::InvalidInput {
                what: "rod static load_steps must be in 1..=256".into(),
            });
        }
        newton.validate(false)?;
        loads.validate(nodes)?;
        let free = boundary.validate_and_free_dofs(nodes)?;
        let n_free = free.len();
        if n_free == 0 {
            return Ok((initial.clone(), vec![0.0; load_steps]));
        }
        let mut row_of = vec![usize::MAX; 6 * nodes];
        for (idx, &dof) in free.iter().enumerate() {
            row_of[dof] = idx;
        }
        let (kl, ku) = free_dof_bandwidth(&row_of, self.segment_count());
        let l_scale = self.reference.total_length_m().max(1e-12);
        let mut current = initial.clone();
        let mut finals = Vec::with_capacity(load_steps);

        for step in 1..=load_steps {
            let factor = step as f64 / load_steps as f64;
            let mut history = Vec::new();
            let mut converged = false;

            for _iter in 0..newton.max_iters {
                cx.checkpoint().map_err(|_| SolidError::Cancelled)?;
                let (mut grad, _) = self.assemble_static_tangent(
                    &current.positions,
                    &current.frames,
                    boundary,
                    false,
                )?;
                subtract_static_loads(
                    &mut grad,
                    &current.frames,
                    &self.nodal_mass,
                    loads,
                    factor,
                )?;
                let res: Vec<f64> = free.iter().map(|&dof| grad[dof / 6][dof % 6]).collect();
                let rn = euclidean_norm(&res);
                history.push(rn);
                if !rn.is_finite() {
                    return Err(SolidError::NewtonStalled { history });
                }
                if rn <= newton.residual_tol {
                    converged = true;
                    break;
                }

                // Assemble analytical banded Jacobian + world-moment load tangent.
                let (_, k_opt) = self.assemble_static_tangent(
                    &current.positions,
                    &current.frames,
                    boundary,
                    true,
                )?;
                let k_csr = k_opt.ok_or_else(|| SolidError::InternalInvariant {
                    what: "missing analytical static tangent".into(),
                })?;
                let mut band = BandedMatrix::new(n_free, kl, ku);
                for r in 0..n_free {
                    let (cols, vals) = k_csr.row(r);
                    for (&c, &val) in cols.iter().zip(vals) {
                        band.add(r, c, val);
                    }
                }
                add_static_world_moment_tangent(
                    &mut band,
                    &row_of,
                    &current.frames,
                    loads,
                    factor,
                )?;
                let piv = band.factor_in_place()?;
                let mut delta: Vec<f64> = res.iter().map(|&v| -v).collect();
                band.solve(&piv, &mut delta);
                let corr_norm = scaled_correction_norm(&free, &delta, l_scale);
                if !corr_norm.is_finite() {
                    return Err(SolidError::NewtonStalled { history });
                }

                let mut alpha = 1.0f64;
                let mut accepted = false;
                let mut trial_corr = vec![0.0; n_free];
                for _ls in 0..newton.max_line_search {
                    cx.checkpoint().map_err(|_| SolidError::Cancelled)?;
                    let Some(trial) = apply_static_increment(&current, &free, &delta, alpha)?
                    else {
                        alpha *= 0.5;
                        continue;
                    };
                    let Ok((mut t_grad, _)) = self.assemble_static_tangent(
                        &trial.positions,
                        &trial.frames,
                        boundary,
                        false,
                    ) else {
                        alpha *= 0.5;
                        continue;
                    };
                    if subtract_static_loads(
                        &mut t_grad,
                        &trial.frames,
                        &self.nodal_mass,
                        loads,
                        factor,
                    )
                    .is_err()
                    {
                        alpha *= 0.5;
                        continue;
                    }
                    for (dst, &dof) in trial_corr.iter_mut().zip(&free) {
                        *dst = t_grad[dof / 6][dof % 6];
                    }
                    let trn = euclidean_norm(&trial_corr);
                    let improves = if trn.is_finite() && trn <= newton.residual_tol {
                        true
                    } else if trn.is_finite() {
                        band.solve(&piv, &mut trial_corr);
                        let t_corr_norm = scaled_correction_norm(&free, &trial_corr, l_scale);
                        t_corr_norm.is_finite() && t_corr_norm < corr_norm
                    } else {
                        false
                    };
                    if improves {
                        current = trial;
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    return Err(SolidError::NewtonStalled { history });
                }
            }

            if !converged {
                return Err(SolidError::NewtonStalled { history });
            }
            finals.push(*history.last().unwrap_or(&0.0));
        }

        Ok((current, finals))
    }

    /// Advance `state` by one step `opts.dt_s` using the Simo-Tarnow-Doblaré /
    /// Gonzalez exact energy-momentum conserving Lie-group scheme on `SE(3)`.
    ///
    /// Guarantees (for converged steps):
    /// - exact conservation of total energy `(T + V) - work_in` within Newton
    ///   tolerance (`<= opts.newton.energy_tol_rel`);
    /// - exact conservation of linear momentum `P` and spatial angular momentum
    ///   `J` to machine precision when external loads vanish;
    /// - strict `SE(3)` objectivity under arbitrary superposed rigid motions;
    /// - atomic non-mutation on any refusal (cap exceeded, `omega_max * dt`
    ///   exceeded, non-canonical frame, cancellation, or Newton stall).
    ///
    /// # Errors
    /// Returns typed [`SolidError`] on any admission refusal, cancellation, or
    /// non-convergent Newton iterate.
    #[allow(clippy::too_many_lines)]
    pub fn step_energy_momentum(
        &self,
        state: &RodState,
        loads: &RodLoads,
        opts: &RodDynamicsOptions,
        cx: &Cx<'_>,
    ) -> Result<(RodState, RodStepReceipt), SolidError> {
        cx.checkpoint().map_err(|_| SolidError::Cancelled)?;
        let nodes = self.node_count();
        let segs = self.segment_count();
        if opts.segment_cap == 0 || opts.segment_cap > MAX_DYNAMIC_ROD_SEGMENTS {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "rod dynamics segment_cap must be in 1..={MAX_DYNAMIC_ROD_SEGMENTS}"
                ),
            });
        }
        if segs > opts.segment_cap {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "rod segment count {segs} exceeds declared dynamics segment_cap {}",
                    opts.segment_cap
                ),
            });
        }
        if !opts.dt_s.is_finite()
            || opts.dt_s <= 0.0
            || !opts.omega_dt_bound.is_finite()
            || opts.omega_dt_bound <= 0.0
        {
            return Err(SolidError::InvalidInput {
                what: "rod dynamics requires finite positive dt_s and omega_dt_bound".into(),
            });
        }
        opts.newton.validate(true)?;
        state.validate(nodes)?;
        loads.validate(nodes)?;
        let free = opts.boundary.validate_and_free_dofs(nodes)?;
        let n_free = free.len();

        // Explicit spectral step admission gate (plan §3.3.4).
        let omega_max = self.max_angular_frequency_rad_s(state, &opts.boundary)?;
        let max_omega_dt = omega_max * opts.dt_s;
        if !max_omega_dt.is_finite() || max_omega_dt > opts.omega_dt_bound {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "rod step dt={:.3e} s violates omega_max*dt bound: {:.6e} > {:.6e} (omega_max={:.6e} rad/s)",
                    opts.dt_s, max_omega_dt, opts.omega_dt_bound, omega_max
                ),
            });
        }

        // Precompute start-of-step segment strains & energies once per step.
        let mut seg_start = Vec::with_capacity(segs);
        let mut v_start_total = 0.0;
        for seg in 0..segs {
            let (dg0, dk0) = relative_strains_validated(
                &self.valid,
                &state.rod.positions,
                &state.rod.frames,
                seg,
            )?;
            let v0 = 0.5
                * self.valid.segment_lengths_m[seg]
                * self.sections[seg].twice_energy_per_length(dg0, dk0);
            v_start_total += v0;
            let relative = state.rod.frames[seg]
                .inverse()
                .compose(state.rod.frames[seg + 1])
                .map_err(group_error)?;
            let half = So3::exp(relative.log().scale(0.5)).map_err(group_error)?;
            seg_start.push(SegmentStart {
                dg0,
                dk0,
                relative,
                half,
            });
        }
        let ke_start = self.kinetic_energy(state)?;
        let energy_start = ke_start + v_start_total;
        if !energy_start.is_finite() {
            return Err(SolidError::InvalidInput {
                what: "initial rod energy is not finite".into(),
            });
        }
        let energy_closes = |end: f64, work: f64| {
            let scale = energy_start.abs().max(end.abs()).max(work.abs()).max(1.0);
            end.is_finite()
                && work.is_finite()
                && ((end - energy_start) - work).abs() <= opts.newton.energy_tol_rel * scale
        };

        if n_free == 0 {
            let receipt = RodStepReceipt {
                energy_j: energy_start,
                kinetic_energy_j: ke_start,
                potential_energy_j: v_start_total,
                linear_momentum: self.linear_momentum(state)?,
                angular_momentum: self.angular_momentum(state)?,
                newton_iters: 0,
                residual: 0.0,
                work_in_j: 0.0,
                max_omega_dt,
            };
            return Ok((state.clone(), receipt));
        }

        let mut row_of = vec![usize::MAX; 6 * nodes];
        for (idx, &dof) in free.iter().enumerate() {
            row_of[dof] = idx;
        }
        let (kl, ku) = free_dof_bandwidth(&row_of, segs);
        let h = opts.dt_s;

        // Initial velocity predictor: dr_a = h * v_a^n, theta_a = h * Omega_a^n (clipped safely below pi).
        let mut dr = vec![[0.0; 3]; nodes];
        let mut theta = vec![[0.0; 3]; nodes];
        for a in 0..nodes {
            for c in 0..3 {
                if !opts.boundary.fixed_position[a][c] {
                    dr[a][c] = h * state.velocity_m_s[a][c];
                }
                if !opts.boundary.fixed_rotation[a][c] {
                    theta[a][c] = h * state.body_angular_velocity[a][c];
                }
            }
            let th_norm = vec3_norm(theta[a]);
            let max_init_angle = 0.5 * core::f64::consts::PI;
            if th_norm > max_init_angle {
                let s = max_init_angle / th_norm;
                for v in &mut theta[a] {
                    *v *= s;
                }
            }
        }

        let mut history = Vec::new();
        let mut converged = false;
        let mut cached_factor: Option<(BandedMatrix, Vec<usize>)> = None;
        let mut prev_rn = f64::INFINITY;
        let l_scale = self.reference.total_length_m().max(1e-12);

        for iter in 0..opts.newton.max_iters {
            cx.checkpoint().map_err(|_| SolidError::Cancelled)?;
            let eval = self.evaluate_em_residual(state, &seg_start, loads, &dr, &theta, h)?;
            let res: Vec<f64> = free
                .iter()
                .map(|&dof| eval.residual[dof / 6][dof % 6])
                .collect();
            let rn = euclidean_norm(&res);
            history.push(rn);
            if !rn.is_finite() {
                return Err(SolidError::NewtonStalled { history });
            }
            let energy_end = eval.kinetic_energy_j + eval.potential_energy_j;
            if rn <= opts.newton.residual_tol && energy_closes(energy_end, eval.work_in_j) {
                converged = true;
                break;
            }

            // Reassemble banded Jacobian on iter 0 or whenever modified-Newton
            // contraction slows down below 4x per iteration.
            let need_refactor = cached_factor.is_none() || rn > 0.25 * prev_rn;
            if need_refactor {
                let mut band =
                    self.assemble_em_jacobian(state, &seg_start, loads, &dr, &theta, h, &row_of, n_free, kl, ku)?;
                let piv = band.factor_in_place()?;
                cached_factor = Some((band, piv));
            }
            let (band, piv) = cached_factor
                .as_ref()
                .expect("cached banded factorization present");
            let mut delta: Vec<f64> = res.iter().map(|&v| -v).collect();
            band.solve(piv, &mut delta);
            let corr_norm = scaled_correction_norm(&free, &delta, l_scale);
            if !corr_norm.is_finite() {
                return Err(SolidError::NewtonStalled { history });
            }

            // Backtracking line search keeping rotations strictly inside the
            // Cayley / SO(3)-Log principal ball.
            let mut alpha = 1.0f64;
            let mut accepted = false;
            for _ls in 0..opts.newton.max_line_search {
                cx.checkpoint().map_err(|_| SolidError::Cancelled)?;
                let mut dr_trial = dr.clone();
                let mut th_trial = theta.clone();
                let mut angle_ok = true;
                for (&dof, &inc) in free.iter().zip(&delta) {
                    let node = dof / 6;
                    let comp = dof % 6;
                    if comp < 3 {
                        dr_trial[node][comp] += alpha * inc;
                    } else {
                        th_trial[node][comp - 3] += alpha * inc;
                    }
                }
                for a in 0..nodes {
                    if vec3_norm(th_trial[a]) >= core::f64::consts::PI - STEP_ROTATION_CUT_MARGIN_RAD
                    {
                        angle_ok = false;
                        break;
                    }
                }
                if !angle_ok {
                    alpha *= 0.5;
                    continue;
                }
                let Ok(t_eval) =
                    self.evaluate_em_residual(state, &seg_start, loads, &dr_trial, &th_trial, h)
                else {
                    alpha *= 0.5;
                    continue;
                };
                let t_res: Vec<f64> = free
                    .iter()
                    .map(|&dof| t_eval.residual[dof / 6][dof % 6])
                    .collect();
                let trn = euclidean_norm(&t_res);
                if trn.is_finite() && (trn < rn || trn <= opts.newton.residual_tol) {
                    dr = dr_trial;
                    theta = th_trial;
                    accepted = true;
                    break;
                }
                // Check frozen-Jacobian correction decrease if physical residual
                // is mixed-scale (stiff axial vs soft bending).
                if trn.is_finite() {
                    let mut t_corr = t_res;
                    band.solve(piv, &mut t_corr);
                    let t_corr_norm = scaled_correction_norm(&free, &t_corr, l_scale);
                    if t_corr_norm.is_finite() && t_corr_norm < corr_norm {
                        dr = dr_trial;
                        theta = th_trial;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                // If modified Newton stalled with a cached factorization, try
                // once with a fresh exact Jacobian before refusing.
                if !need_refactor {
                    cached_factor = None;
                    prev_rn = f64::INFINITY;
                    continue;
                }
                return Err(SolidError::NewtonStalled { history });
            }
            prev_rn = rn;
        }

        if !converged {
            return Err(SolidError::NewtonStalled { history });
        }

        // Construct accepted end-of-step state atomically.
        let final_eval = self.evaluate_em_residual(state, &seg_start, loads, &dr, &theta, h)?;
        let mut next_positions = Vec::with_capacity(nodes);
        let mut next_frames = Vec::with_capacity(nodes);
        let mut next_vel = Vec::with_capacity(nodes);
        let mut next_omega = Vec::with_capacity(nodes);
        for a in 0..nodes {
            next_positions.push([
                state.rod.positions[a][0] + dr[a][0],
                state.rod.positions[a][1] + dr[a][1],
                state.rod.positions[a][2] + dr[a][2],
            ]);
            let r_next = state.rod.frames[a]
                .body_plus(So3Tangent::new(vector(theta[a])))
                .map_err(group_error)?;
            next_frames.push(r_next);
            let mut v_next = [0.0; 3];
            let mut w_next = [0.0; 3];
            let w_body = cayley_vec(theta[a])?;
            for c in 0..3 {
                v_next[c] = if opts.boundary.fixed_position[a][c] {
                    0.0
                } else {
                    (2.0 / h) * dr[a][c] - state.velocity_m_s[a][c]
                };
                w_next[c] = if opts.boundary.fixed_rotation[a][c] {
                    0.0
                } else {
                    (2.0 / h) * w_body[c] - state.body_angular_velocity[a][c]
                };
            }
            next_vel.push(v_next);
            next_omega.push(w_next);
        }
        let next_state = RodState {
            rod: Rod {
                positions: next_positions,
                frames: next_frames,
                l0: state.rod.l0,
                section: state.rod.section,
            },
            velocity_m_s: next_vel,
            body_angular_velocity: next_omega,
        };
        next_state.validate(nodes)?;
        let ke_end = self.kinetic_energy(&next_state)?;
        let pe_end = self.potential_energy(&next_state)?;
        // Publishing rounds the increments back into world positions. The
        // caller's stored state must close the same budget as the Newton trial.
        if !energy_closes(ke_end + pe_end, final_eval.work_in_j) {
            return Err(SolidError::NewtonStalled { history });
        }
        let final_res_vec: Vec<f64> = free
            .iter()
            .map(|&dof| final_eval.residual[dof / 6][dof % 6])
            .collect();
        let receipt = RodStepReceipt {
            energy_j: ke_end + pe_end,
            kinetic_energy_j: ke_end,
            potential_energy_j: pe_end,
            linear_momentum: self.linear_momentum(&next_state)?,
            angular_momentum: self.angular_momentum(&next_state)?,
            newton_iters: history.len().saturating_sub(1),
            residual: euclidean_norm(&final_res_vec),
            work_in_j: final_eval.work_in_j,
            max_omega_dt,
        };
        Ok((next_state, receipt))
    }

    fn evaluate_em_residual(
        &self,
        state: &RodState,
        seg_start: &[SegmentStart],
        loads: &RodLoads,
        dr: &[[f64; 3]],
        theta: &[[f64; 3]],
        h: f64,
    ) -> Result<EmResidualEval, SolidError> {
        let nodes = self.node_count();
        let mut residual = vec![[0.0; 6]; nodes];
        let mut ke_end = 0.0;
        let mut w_body_all = Vec::with_capacity(nodes);

        // 1. Exact nodal translational and rotational inertia pulled back to
        //    start-of-step body frame R_a^n.
        for a in 0..nodes {
            let m = self.nodal_mass[a];
            let v0 = state.velocity_m_s[a];
            let v1 = [
                (2.0 / h) * dr[a][0] - v0[0],
                (2.0 / h) * dr[a][1] - v0[1],
                (2.0 / h) * dr[a][2] - v0[2],
            ];
            for c in 0..3 {
                residual[a][c] += (m / h) * (v1[c] - v0[c]);
            }
            ke_end += 0.5 * m * (v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);

            let w_body = cayley_vec(theta[a])?;
            w_body_all.push(w_body);
            let om0 = state.body_angular_velocity[a];
            let om1 = [
                (2.0 / h) * w_body[0] - om0[0],
                (2.0 / h) * w_body[1] - om0[1],
                (2.0 / h) * w_body[2] - om0[2],
            ];
            let j = self.nodal_rotary[a];
            ke_end += 0.5 * (j[0] * om1[0] * om1[0] + j[1] * om1[1] * om1[1] + j[2] * om1[2] * om1[2]);

            let exp_th = So3::exp(So3Tangent::new(vector(theta[a]))).map_err(group_error)?;
            let pi1_in_0 = exp_th
                .rotate(Vec3::new(j[0] * om1[0], j[1] * om1[1], j[2] * om1[2]))
                .map_err(group_error)?;
            let pi0_in_0 = Vec3::new(j[0] * om0[0], j[1] * om0[1], j[2] * om0[2]);
            residual[a][3] += (pi1_in_0.x - pi0_in_0.x) / h;
            residual[a][4] += (pi1_in_0.y - pi0_in_0.y) / h;
            residual[a][5] += (pi1_in_0.z - pi0_in_0.z) / h;
        }

        // 2. Exact Noether-balanced Gonzalez discrete-gradient segment forces & torques.
        let mut pe_end = 0.0;
        for seg in 0..self.segment_count() {
            let (seg_r, v1) = segment_em_residual(
                self.valid.segment_lengths_m[seg],
                self.valid.ref_kinematics[seg],
                self.sections[seg],
                state.rod.positions[seg],
                state.rod.frames[seg],
                state.rod.positions[seg + 1],
                state.rod.frames[seg + 1],
                &seg_start[seg],
                dr[seg],
                theta[seg],
                dr[seg + 1],
                theta[seg + 1],
            )?;
            pe_end += v1;
            for c in 0..6 {
                residual[seg][c] += seg_r[0][c];
                residual[seg + 1][c] += seg_r[1][c];
            }
        }

        // 3. External gravity and concentrated nodal loads + exact discrete work.
        let mut work_in_j = 0.0;
        let g = loads.gravity_m_s2;
        if g[0] != 0.0 || g[1] != 0.0 || g[2] != 0.0 {
            for a in 0..nodes {
                let m = self.nodal_mass[a];
                for c in 0..3 {
                    let fg = m * g[c];
                    residual[a][c] -= fg;
                    work_in_j += dr[a][c] * fg;
                }
            }
        }
        for load in &loads.nodal {
            let a = load.node;
            for c in 0..3 {
                residual[a][c] -= load.force_world_n[c];
                work_in_j += dr[a][c] * load.force_world_n[c];
            }
            let moment_in_0 = if load.moment_in_world_frame {
                state.rod.frames[a]
                    .inverse()
                    .rotate(vector(load.moment_nm))
                    .map_err(group_error)?
            } else {
                let half_rot = So3::exp(So3Tangent::new(vector(theta[a]).scale(0.5)))
                    .map_err(group_error)?;
                half_rot
                    .rotate(vector(load.moment_nm))
                    .map_err(group_error)?
            };
            let m0 = array(moment_in_0);
            for c in 0..3 {
                residual[a][3 + c] -= m0[c];
                work_in_j += w_body_all[a][c] * m0[c];
            }
        }

        if residual.iter().flatten().any(|v| !v.is_finite())
            || !ke_end.is_finite()
            || !pe_end.is_finite()
            || !work_in_j.is_finite()
        {
            return Err(SolidError::InvalidInput {
                what: "rod dynamic residual is not finite".into(),
            });
        }

        Ok(EmResidualEval {
            residual,
            kinetic_energy_j: ke_end,
            potential_energy_j: pe_end,
            work_in_j,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_em_jacobian(
        &self,
        state: &RodState,
        seg_start: &[SegmentStart],
        loads: &RodLoads,
        dr: &[[f64; 3]],
        theta: &[[f64; 3]],
        h: f64,
        row_of: &[usize],
        n_free: usize,
        kl: usize,
        ku: usize,
    ) -> Result<BandedMatrix, SolidError> {
        let mut band = BandedMatrix::new(n_free, kl, ku);
        let nodes = self.node_count();

        // 1. Exact analytical 6x6 nodal inertia Jacobian.
        for a in 0..nodes {
            let trans_diag = 2.0 * self.nodal_mass[a] / (h * h);
            for c in 0..3 {
                let r = row_of[6 * a + c];
                if r != usize::MAX {
                    band.add(r, r, trans_diag);
                }
            }
            let (w_body, dw_dtheta) = cayley_vec_and_jacobian(theta[a])?;
            let om0 = state.body_angular_velocity[a];
            let om1 = [
                (2.0 / h) * w_body[0] - om0[0],
                (2.0 / h) * w_body[1] - om0[1],
                (2.0 / h) * w_body[2] - om0[2],
            ];
            let j = self.nodal_rotary[a];
            let pi1 = Vec3::new(j[0] * om1[0], j[1] * om1[1], j[2] * om1[2]);
            let exp_mat = So3::exp(So3Tangent::new(vector(theta[a])))
                .map_err(group_error)?
                .matrix();
            let jr = so3_right_jacobian(So3Tangent::new(vector(theta[a]))).map_err(group_error)?;
            let mut j_dw = Mat3::zero();
            for r_i in 0..3 {
                for c_i in 0..3 {
                    j_dw.m[3 * r_i + c_i] = (2.0 / h) * j[r_i] * dw_dtheta.m[3 * r_i + c_i];
                }
            }
            let gyro = hat(pi1).compose(jr);
            let inner = add(j_dw, scale(gyro, -1.0));
            let rot_jac = scale(exp_mat.compose(inner), 1.0 / h);
            for r_i in 0..3 {
                let r_idx = row_of[6 * a + 3 + r_i];
                if r_idx == usize::MAX {
                    continue;
                }
                for c_i in 0..3 {
                    let c_idx = row_of[6 * a + 3 + c_i];
                    if c_idx != usize::MAX {
                        band.add(r_idx, c_idx, rot_jac.m[3 * r_i + c_i]);
                    }
                }
            }
        }

        // 2. Exact element-local 12x12 Jacobian for each decoupled segment (O(N) total).
        for seg in 0..self.segment_count() {
            let l0 = self.valid.segment_lengths_m[seg];
            let ref_k = self.valid.ref_kinematics[seg];
            let sec = self.sections[seg];
            let pair = [seg, seg + 1];
            let mut local_k = [[0.0; 12]; 12];
            for col in 0..12 {
                let side = col / 6;
                let comp = col % 6;
                let c_dof = 6 * pair[side] + comp;
                if row_of[c_dof] == usize::MAX {
                    continue;
                }
                let eps = if comp < 3 {
                    1e-6 * l0.max(1e-3)
                } else {
                    1e-6
                };
                let (mut dra_p, mut tha_p, mut drb_p, mut thb_p) =
                    (dr[seg], theta[seg], dr[seg + 1], theta[seg + 1]);
                let (mut dra_m, mut tha_m, mut drb_m, mut thb_m) =
                    (dr[seg], theta[seg], dr[seg + 1], theta[seg + 1]);
                match (side, comp < 3) {
                    (0, true) => {
                        dra_p[comp] += eps;
                        dra_m[comp] -= eps;
                    }
                    (0, false) => {
                        tha_p[comp - 3] += eps;
                        tha_m[comp - 3] -= eps;
                    }
                    (1, true) => {
                        drb_p[comp] += eps;
                        drb_m[comp] -= eps;
                    }
                    (1, false) => {
                        thb_p[comp - 3] += eps;
                        thb_m[comp - 3] -= eps;
                    }
                    _ => {}
                }
                let (rp, _) = segment_em_residual(
                    l0,
                    ref_k,
                    sec,
                    state.rod.positions[seg],
                    state.rod.frames[seg],
                    state.rod.positions[seg + 1],
                    state.rod.frames[seg + 1],
                    &seg_start[seg],
                    dra_p,
                    tha_p,
                    drb_p,
                    thb_p,
                )?;
                let (rm, _) = segment_em_residual(
                    l0,
                    ref_k,
                    sec,
                    state.rod.positions[seg],
                    state.rod.frames[seg],
                    state.rod.positions[seg + 1],
                    state.rod.frames[seg + 1],
                    &seg_start[seg],
                    dra_m,
                    tha_m,
                    drb_m,
                    thb_m,
                )?;
                let inv_2eps = 0.5 / eps;
                for s_row in 0..2 {
                    for c_row in 0..6 {
                        local_k[6 * s_row + c_row][col] = (rp[s_row][c_row] - rm[s_row][c_row]) * inv_2eps;
                    }
                }
            }
            for r_local in 0..12 {
                let r_idx = row_of[6 * pair[r_local / 6] + (r_local % 6)];
                if r_idx == usize::MAX {
                    continue;
                }
                for c_local in 0..12 {
                    let c_idx = row_of[6 * pair[c_local / 6] + (c_local % 6)];
                    if c_idx != usize::MAX {
                        band.add(r_idx, c_idx, local_k[r_local][c_local]);
                    }
                }
            }
        }

        // 3. Exact tangent of follower body moments `-Exp(0.5 * theta_a) * m_body`.
        for load in &loads.nodal {
            if load.moment_in_world_frame {
                continue;
            }
            let a = load.node;
            let half_th = vector(theta[a]).scale(0.5);
            let half_rot = So3::exp(So3Tangent::new(half_th)).map_err(group_error)?.matrix();
            let jr_half = so3_right_jacobian(So3Tangent::new(half_th)).map_err(group_error)?;
            // d(-Exp(0.5*theta) m)/dtheta = +0.5 * Exp(0.5*theta) * hat(m) * J_r(0.5*theta).
            let load_jac = scale(
                half_rot.compose(hat(vector(load.moment_nm))).compose(jr_half),
                0.5,
            );
            for r_i in 0..3 {
                let r_idx = row_of[6 * a + 3 + r_i];
                if r_idx == usize::MAX {
                    continue;
                }
                for c_i in 0..3 {
                    let c_idx = row_of[6 * a + 3 + c_i];
                    if c_idx != usize::MAX {
                        band.add(r_idx, c_idx, load_jac.m[3 * r_i + c_i]);
                    }
                }
            }
        }

        Ok(band)
    }
}

struct SegmentStart {
    dg0: [f64; 3],
    dk0: [f64; 3],
    relative: So3,
    half: So3,
}

struct EmResidualEval {
    residual: Vec<[f64; 6]>,
    kinetic_energy_j: f64,
    potential_energy_j: f64,
    work_in_j: f64,
}

/// Core exact energy-momentum conserving segment law on `SO(3)` / `SE(3)`.
///
/// Returns `[node_a_residual, node_b_residual]` (world force + start-of-step
/// body-frame torque at each endpoint) and the segment elastic energy at `t_{n+1}`.
#[allow(clippy::too_many_arguments)]
fn segment_em_residual(
    l0: f64,
    ref_kinematics: ([f64; 3], [f64; 3]),
    sec: RodSection,
    r_a0: [f64; 3],
    rot_a0: So3,
    r_b0: [f64; 3],
    rot_b0: So3,
    start: &SegmentStart,
    dr_a: [f64; 3],
    theta_a: [f64; 3],
    dr_b: [f64; 3],
    theta_b: [f64; 3],
) -> Result<([[f64; 6]; 2], f64), SolidError> {
    let (s_ref, phi_ref) = ref_kinematics;
    let (dg_0, dk_0) = (start.dg0, start.dk0);
    let advance_a = So3::exp(So3Tangent::new(vector(theta_a))).map_err(group_error)?;
    let advance_b = So3::exp(So3Tangent::new(vector(theta_b))).map_err(group_error)?;
    let rot_a1 = rot_a0.compose(advance_a).map_err(group_error)?;
    // Update AᵀB in the body frame. Forming both world rotations first
    // needlessly couples a small relative turn to the global orientation.
    let relative = advance_a
        .inverse()
        .compose(start.relative)
        .and_then(|r| r.compose(advance_b))
        .map_err(group_error)?;

    // Accumulate both rotation and translation in strain coordinates. Adding
    // dr to world positions first can erase Newton corrections in stiff rods.
    let dr_ba = vsub(vector(dr_b), vector(dr_a));
    let kin_1 = Kinematics::from_chord(dr_ba, l0, rot_a1, relative.log())?;
    let s0 = vadd(vector(s_ref), vector(dg_0));
    let ds = kin_1.local_chord_increment(s0, start.half, advance_a)?;
    let dg_1 = array(vadd(vector(dg_0), ds));
    let (_, k1_raw) = kin_1.strains();
    let dk_1 = [
        k1_raw[0] - phi_ref[0] / l0,
        k1_raw[1] - phi_ref[1] / l0,
        k1_raw[2] - phi_ref[2] / l0,
    ];
    let v_seg_1 = 0.5 * l0 * sec.twice_energy_per_length(dg_1, dk_1);

    // Midpoint configuration for Noether-exact spatial angular momentum balance.
    let r_bam = vadd(vsub(vector(r_b0), vector(r_a0)), dr_ba.scale(0.5));
    let rot_am = rot_a0
        .body_plus(So3Tangent::new(vector(theta_a).scale(0.5)))
        .map_err(group_error)?;
    let rot_bm = rot_b0
        .body_plus(So3Tangent::new(vector(theta_b).scale(0.5)))
        .map_err(group_error)?;
    let phi_m = rot_bm.body_minus(rot_am).map_err(group_error)?;
    let phi_m_angle = phi_m.angular.norm();
    if !phi_m_angle.is_finite()
        || phi_m_angle >= core::f64::consts::PI * (1.0 - 64.0 * f64::EPSILON)
    {
        return Err(SolidError::InvalidInput {
            what: "rod midpoint segment rotation crossed SO(3) logarithm cut".into(),
        });
    }
    let half_m = So3::exp(phi_m.scale(0.5)).map_err(group_error)?;
    let mid_frame = rot_am.compose(half_m).map_err(group_error)?;
    let b_a = scale(so3_left_jacobian_inverse(phi_m).map_err(group_error)?, -1.0);
    let b_b = so3_right_jacobian_inverse(phi_m).map_err(group_error)?;
    let j_half = so3_right_jacobian(phi_m.scale(0.5)).map_err(group_error)?;
    let half_t = half_m.matrix().transpose();
    let t_a = add(half_t, scale(j_half.compose(b_a), 0.5));
    let t_b = scale(j_half.compose(b_b), 0.5);

    let r_am_mat = rot_am.matrix();
    let r_bm_mat = rot_bm.matrix();
    let mid_mat = mid_frame.matrix();
    let mid_t = mid_mat.transpose();
    let alpha_a_raw = r_am_mat.compose(t_a.transpose()).compose(mid_t);
    let alpha_b_raw = r_bm_mat.compose(t_b.transpose()).compose(mid_t);
    // Symmetrized exact partition of unity: alpha_a + alpha_b == I_3 to 0 ULP.
    let ident = Mat3 {
        m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    };
    let alpha_a = scale(add(alpha_a_raw, add(ident, scale(alpha_b_raw, -1.0))), 0.5);
    let alpha_b = add(ident, scale(alpha_a, -1.0));

    // Midpoint material stress resultants (exact discrete gradient of quadratic V).
    let dg_avg = [
        0.5 * (dg_0[0] + dg_1[0]),
        0.5 * (dg_0[1] + dg_1[1]),
        0.5 * (dg_0[2] + dg_1[2]),
    ];
    let dk_avg = [
        0.5 * (dk_0[0] + dk_1[0]),
        0.5 * (dk_0[1] + dk_1[1]),
        0.5 * (dk_0[2] + dk_1[2]),
    ];
    let n_mat = Vec3::new(sec.ea * dg_avg[0], sec.ga * dg_avg[1], sec.ga * dg_avg[2]);
    let m_mat = Vec3::new(sec.gj * dk_avg[0], sec.ei * dk_avg[1], sec.ei * dk_avg[2]);
    let n0 = mid_mat.apply(n_mat);
    let m_map = scale(
        add(
            r_bm_mat.compose(b_b.transpose()),
            scale(r_am_mat.compose(b_a.transpose()), -1.0),
        ),
        0.5,
    );
    let m0 = m_map.apply(m_mat);

    // Objective finite-rotation Rodrigues/Cayley discrete strain increments.
    let w_a_body = cayley_vec(theta_a)?;
    let w_b_body = cayley_vec(theta_b)?;
    let w_a_sp = rot_a0.rotate(vector(w_a_body)).map_err(group_error)?;
    let w_b_sp = rot_b0.rotate(vector(w_b_body)).map_err(group_error)?;
    let w_mid = vadd(
        alpha_a.transpose().apply(w_a_sp),
        alpha_b.transpose().apply(w_b_sp),
    );
    let d1 = vsub(dr_ba, w_mid.cross(r_bam));
    let d2 = vsub(w_b_sp, w_a_sp);

    // Exact Gonzalez objective discrete-gradient projection preserving both
    // linear & angular momentum identically while matching V(n+1) - V(n).
    let eta1 = d1.scale(1.0 / l0);
    let eta2 = d2;
    // For the quadratic section law ΔV is exactly midpoint stress times
    // strain increment. Subtracting two prestressed energies before dividing
    // by the small projection denominator amplifies their rounding errors.
    let dk = vsub(vector(dk_1), vector(dk_0));
    let energy_change = l0 * (n_mat.dot(ds) + m_mat.dot(dk));
    let delta_v = energy_change - (n0.dot(d1) + m0.dot(d2));
    let denom = eta1.dot(eta1) + eta2.dot(eta2);
    let (n_alg, m_alg) = if denom > 1e-30 {
        let coeff = delta_v / denom;
        (
            vadd(n0, eta1.scale(coeff / l0)),
            vadd(m0, eta2.scale(coeff)),
        )
    } else {
        (n0, m0)
    };

    // Nodal spatial forces & torques, pulled back to start-of-step body frames.
    let f_a = n_alg.scale(-1.0);
    let f_b = n_alg;
    let cross_rn = r_bam.cross(n_alg);
    let t_a_world = vsub(m_alg.scale(-1.0), alpha_a.apply(cross_rn));
    let t_b_world = vsub(m_alg, alpha_b.apply(cross_rn));
    let t_a_body0 = rot_a0.inverse().rotate(t_a_world).map_err(group_error)?;
    let t_b_body0 = rot_b0.inverse().rotate(t_b_world).map_err(group_error)?;

    let out = [
        [f_a.x, f_a.y, f_a.z, t_a_body0.x, t_a_body0.y, t_a_body0.z],
        [f_b.x, f_b.y, f_b.z, t_b_body0.x, t_b_body0.y, t_b_body0.z],
    ];
    Ok((out, v_seg_1))
}

/// Cayley / Rodrigues vector `w = (tan(||theta||/2) / (||theta||/2)) * theta`.
fn cayley_vec(theta: [f64; 3]) -> Result<[f64; 3], SolidError> {
    let z = theta[0] * theta[0] + theta[1] * theta[1] + theta[2] * theta[2];
    if !z.is_finite() {
        return Err(SolidError::InvalidInput {
            what: "rod rotation increment is non-finite".into(),
        });
    }
    let sigma = if z < 1e-4 {
        1.0 + z * (1.0 / 12.0 + z * (1.0 / 120.0 + z * (17.0 / 20160.0)))
    } else {
        let angle = det::sqrt(z);
        if angle >= core::f64::consts::PI - STEP_ROTATION_CUT_MARGIN_RAD {
            return Err(SolidError::InvalidInput {
                what: "rod step rotation reached Cayley/SO(3) cut at pi".into(),
            });
        }
        let half = 0.5 * angle;
        let (s, c) = det::no_fma::sin_cos(half);
        (s / c) / half
    };
    Ok([sigma * theta[0], sigma * theta[1], sigma * theta[2]])
}

/// Exact Cayley vector `w` and its 3x3 analytical Jacobian `dw / dtheta`.
fn cayley_vec_and_jacobian(theta: [f64; 3]) -> Result<([f64; 3], Mat3), SolidError> {
    let z = theta[0] * theta[0] + theta[1] * theta[1] + theta[2] * theta[2];
    if !z.is_finite() {
        return Err(SolidError::InvalidInput {
            what: "rod rotation increment is non-finite".into(),
        });
    }
    let (sigma, dsigma_over_theta) = if z < 1e-4 {
        (
            1.0 + z * (1.0 / 12.0 + z * (1.0 / 120.0 + z * (17.0 / 20160.0))),
            1.0 / 6.0 + z * (1.0 / 30.0 + z * (17.0 / 3360.0)),
        )
    } else {
        let angle = det::sqrt(z);
        if angle >= core::f64::consts::PI - STEP_ROTATION_CUT_MARGIN_RAD {
            return Err(SolidError::InvalidInput {
                what: "rod step rotation reached Cayley/SO(3) cut at pi".into(),
            });
        }
        let half = 0.5 * angle;
        let (s, c) = det::no_fma::sin_cos(half);
        let t = s / c;
        let sigma = t / half;
        let dsigma_over_theta = (1.0 + t * t - sigma) / z;
        (sigma, dsigma_over_theta)
    };
    let w = [sigma * theta[0], sigma * theta[1], sigma * theta[2]];
    let mut jac = Mat3::zero();
    for r in 0..3 {
        for c in 0..3 {
            let diag = if r == c { sigma } else { 0.0 };
            jac.m[3 * r + c] = diag + dsigma_over_theta * theta[r] * theta[c];
        }
    }
    Ok((w, jac))
}

fn subtract_static_loads(
    grad: &mut [[f64; 6]],
    frames: &[So3],
    nodal_mass: &[f64],
    loads: &RodLoads,
    factor: f64,
) -> Result<(), SolidError> {
    let g = loads.gravity_m_s2;
    if g[0] != 0.0 || g[1] != 0.0 || g[2] != 0.0 {
        for (a, &m) in nodal_mass.iter().enumerate() {
            for c in 0..3 {
                grad[a][c] -= factor * m * g[c];
            }
        }
    }
    for load in &loads.nodal {
        let a = load.node;
        for c in 0..3 {
            grad[a][c] -= factor * load.force_world_n[c];
        }
        let body_m = if load.moment_in_world_frame {
            array(
                frames[a]
                    .inverse()
                    .rotate(vector(load.moment_nm))
                    .map_err(group_error)?,
            )
        } else {
            load.moment_nm
        };
        for c in 0..3 {
            grad[a][3 + c] -= factor * body_m[c];
        }
    }
    Ok(())
}

fn add_static_world_moment_tangent(
    band: &mut BandedMatrix,
    row_of: &[usize],
    frames: &[So3],
    loads: &RodLoads,
    factor: f64,
) -> Result<(), SolidError> {
    for load in &loads.nodal {
        if !load.moment_in_world_frame {
            continue;
        }
        let a = load.node;
        let body_m = frames[a]
            .inverse()
            .rotate(vector(load.moment_nm))
            .map_err(group_error)?;
        // For body/right update R exp(delta), d(-R^T M)/ddelta = -hat(R^T M).
        let tang = scale(hat(body_m), -factor);
        for r_i in 0..3 {
            let r_idx = row_of[6 * a + 3 + r_i];
            if r_idx == usize::MAX {
                continue;
            }
            for c_i in 0..3 {
                let c_idx = row_of[6 * a + 3 + c_i];
                if c_idx != usize::MAX {
                    band.add(r_idx, c_idx, tang.m[3 * r_i + c_i]);
                }
            }
        }
    }
    Ok(())
}

fn apply_static_increment(
    base: &Rod,
    free: &[usize],
    delta: &[f64],
    alpha: f64,
) -> Result<Option<Rod>, SolidError> {
    let mut trial = base.clone();
    let mut rot_inc = vec![[0.0; 3]; base.positions.len()];
    for (&dof, &d) in free.iter().zip(delta) {
        let node = dof / 6;
        let comp = dof % 6;
        let val = alpha * d;
        if !val.is_finite() {
            return Ok(None);
        }
        if comp < 3 {
            trial.positions[node][comp] += val;
        } else {
            rot_inc[node][comp - 3] += val;
        }
    }
    for (node, inc) in rot_inc.into_iter().enumerate() {
        if inc[0] != 0.0 || inc[1] != 0.0 || inc[2] != 0.0 {
            if vec3_norm(inc) >= core::f64::consts::PI - STEP_ROTATION_CUT_MARGIN_RAD {
                return Ok(None);
            }
            trial.frames[node] = trial.frames[node]
                .body_plus(So3Tangent::new(vector(inc)))
                .map_err(group_error)?;
        }
    }
    Ok(Some(trial))
}

fn free_dof_bandwidth(row_of: &[usize], segments: usize) -> (usize, usize) {
    let mut kl = 0usize;
    let mut ku = 0usize;
    for seg in 0..segments {
        let pair = [seg, seg + 1];
        let mut active = [usize::MAX; 12];
        let mut count = 0usize;
        for &node in &pair {
            for c in 0..6 {
                let idx = row_of[6 * node + c];
                if idx != usize::MAX {
                    active[count] = idx;
                    count += 1;
                }
            }
        }
        for i in 0..count {
            for j in 0..count {
                if active[i] > active[j] {
                    kl = kl.max(active[i] - active[j]);
                } else {
                    ku = ku.max(active[j] - active[i]);
                }
            }
        }
    }
    (kl, ku)
}

fn vec3_norm(v: [f64; 3]) -> f64 {
    det::hypot(det::hypot(v[0], v[1]), v[2])
}

fn euclidean_norm(v: &[f64]) -> f64 {
    let mut acc = 0.0;
    for &x in v {
        acc = det::hypot(acc, x);
    }
    acc
}

fn scaled_correction_norm(free: &[usize], delta: &[f64], l_scale: f64) -> f64 {
    let mut acc = 0.0;
    for (&dof, &d) in free.iter().zip(delta) {
        let s = if dof % 6 < 3 { d / l_scale } else { d };
        acc = det::hypot(acc, s);
    }
    acc
}

/// Compact column-major banded matrix with LAPACK `DGBTRF`/`DGBTRS` partial
/// pivoting (`O(n * kl * (kl + ku))` factorization and solve).
pub(crate) struct BandedMatrix {
    n: usize,
    kl: usize,
    ku: usize,
    ld: usize,
    data: Vec<f64>,
}

impl BandedMatrix {
    pub(crate) fn new(n: usize, kl: usize, ku: usize) -> Self {
        let ld = 2 * kl + ku + 1;
        Self {
            n,
            kl,
            ku,
            ld,
            data: vec![0.0; n * ld],
        }
    }

    #[inline]
    fn offset(&self, row: usize, col: usize) -> usize {
        let band_row = self.kl + self.ku + row - col;
        col * self.ld + band_row
    }

    pub(crate) fn add(&mut self, row: usize, col: usize, val: f64) {
        debug_assert!(row <= col + self.kl && col <= row + self.ku);
        let idx = self.offset(row, col);
        self.data[idx] += val;
    }

    pub(crate) fn factor_in_place(&mut self) -> Result<Vec<usize>, SolidError> {
        let mut piv = vec![0usize; self.n];
        let diag_band = self.kl + self.ku;
        for k in 0..self.n {
            let i_max = (k + self.kl).min(self.n.saturating_sub(1));
            let mut p = k;
            let mut max_abs = self.data[k * self.ld + diag_band].abs();
            for i in (k + 1)..=i_max {
                let v = self.data[k * self.ld + diag_band + (i - k)].abs();
                if v > max_abs {
                    max_abs = v;
                    p = i;
                }
            }
            if !max_abs.is_finite() || max_abs < 1e-300 {
                return Err(SolidError::SolveFailed {
                    iters: k,
                    rel_residual: f64::INFINITY,
                });
            }
            piv[k] = p;
            let j_max = (k + self.ku + self.kl).min(self.n.saturating_sub(1));
            if p != k {
                for j in k..=j_max {
                    let a = j * self.ld + (diag_band + k - j);
                    let b = j * self.ld + (diag_band + p - j);
                    self.data.swap(a, b);
                }
            }
            let diag = self.data[k * self.ld + diag_band];
            for i in (k + 1)..=i_max {
                let mult_idx = k * self.ld + diag_band + (i - k);
                let m = self.data[mult_idx] / diag;
                self.data[mult_idx] = m;
                if m != 0.0 {
                    for j in (k + 1)..=j_max {
                        let ukj = self.data[j * self.ld + (diag_band + k - j)];
                        let aij = j * self.ld + (diag_band + i - j);
                        self.data[aij] -= m * ukj;
                    }
                }
            }
        }
        Ok(piv)
    }

    pub(crate) fn solve(&self, piv: &[usize], rhs: &mut [f64]) {
        let diag_band = self.kl + self.ku;
        for k in 0..self.n {
            let p = piv[k];
            if p != k {
                rhs.swap(k, p);
            }
            let bk = rhs[k];
            let i_max = (k + self.kl).min(self.n.saturating_sub(1));
            for i in (k + 1)..=i_max {
                rhs[i] -= self.data[k * self.ld + diag_band + (i - k)] * bk;
            }
        }
        for k in (0..self.n).rev() {
            let j_max = (k + self.ku + self.kl).min(self.n.saturating_sub(1));
            let mut sum = rhs[k];
            for j in (k + 1)..=j_max {
                sum -= self.data[j * self.ld + (diag_band + k - j)] * rhs[j];
            }
            rhs[k] = sum / self.data[k * self.ld + diag_band];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banded_lu_matches_dense_lu_with_partial_pivoting() {
        let n = 30;
        let kl = 11;
        let ku = 11;
        let mut dense = vec![0.0; n * n];
        let mut band = BandedMatrix::new(n, kl, ku);
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            rhs[i] = det::no_fma::sin((i as f64) * 0.37 - 1.2);
            for j in i.saturating_sub(kl)..=(i + ku).min(n - 1) {
                let mut val = (((i * 7 + j * 13) % 19) as f64 - 9.0) * 0.13;
                if i == j {
                    val += 0.25; // deliberately small diagonal to force row swaps
                }
                dense[i * n + j] = val;
                band.add(i, j, val);
            }
        }
        let lu = fs_la::factor::lu(&dense, n).unwrap();
        let mut x_dense = rhs.clone();
        lu.solve(&mut x_dense);

        let piv = band.factor_in_place().unwrap();
        let mut x_band = rhs;
        band.solve(&piv, &mut x_band);

        for i in 0..n {
            assert!(
                (x_band[i] - x_dense[i]).abs() < 1e-12 * x_dense[i].abs().max(1.0),
                "entry {i}: band={} dense={}",
                x_band[i],
                x_dense[i]
            );
        }
    }

    #[test]
    fn cayley_jacobian_matches_centered_fd() {
        for scale_ang in [0.0, 1e-6, 1e-3, 0.2, 1.4, 2.8] {
            let th = [0.36 * scale_ang, -0.48 * scale_ang, 0.8 * scale_ang];
            let (_, jac) = cayley_vec_and_jacobian(th).unwrap();
            let eps = 1e-6;
            for col in 0..3 {
                let mut p = th;
                let mut m = th;
                p[col] += eps;
                m[col] -= eps;
                let wp = cayley_vec(p).unwrap();
                let wm = cayley_vec(m).unwrap();
                for row in 0..3 {
                    let fd = (wp[row] - wm[row]) / (2.0 * eps);
                    assert!(
                        (jac.m[3 * row + col] - fd).abs() < 1e-7 * jac.m[3 * row + col].abs().max(1.0),
                        "scale={scale_ang} ({row},{col}): {} != {fd}",
                        jac.m[3 * row + col]
                    );
                }
            }
        }
    }
}
