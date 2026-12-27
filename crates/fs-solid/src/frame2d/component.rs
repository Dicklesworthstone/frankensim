//! Executable Component v1 wrapper (`fs_ports::component::Component`) for
//! [`Frame2d`] planar elastic frames and trusses (`frankensim-rc-1109-root-3gc12.29.67`,
//! shared with `.29.14`).
//!
//! # Physics & Conservation
//! - Wraps the real force-based beam-column solver [`Frame2d`] directly (`Geometry::Linear`
//!   or `Geometry::Corotational`, Euler–Bernoulli Gauss–Lobatto sections, Newmark average
//!   acceleration with Rayleigh damping).
//! - External nodal loads and uniform seismic base excitation enter through explicit
//!   work-conjugate `PortKind::Mechanical` power ports (`load`, `base`) so wire energy
//!   matches `p_ext · (u_1 - u_0)` identically.
//! - Static mode (`Frame2dComponentMode::Static`): solves `Frame2d::static_load_with_cx`
//!   under the stepped load `e_load * p_unit`. For linear elastic frames, constant-effort
//!   work satisfies `W_in - ΔU = 1/2 (u_1 - u_0)^T K (u_1 - u_0) >= 0` identically across
//!   loading, holding, and unloading steps. The step to equilibrium discards this
//!   work numerically. The elastic model has no mechanism that converts it to heat.
//! - Dynamic mode (`Frame2dComponentMode::Dynamic`): advances one Newmark average-acceleration
//!   step via `Frame2d::newmark_with_load_observed`, conserving
//!   `Δ(U + T) + D_Rayleigh = W_load + W_base` to roundoff for linear elastic frames and
//!   converging at order 2 in `dt`.

#![forbid(unsafe_code)]

use core::fmt;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};

use super::{Frame2d, Geometry, Rayleigh, SectionModel};
use crate::SolidError;

const FRAME2D_CODEC_TAG: u64 = 0x4652_4D32_4443_0001; // "FRM2DC\0\x01"

/// Per-member cross-section, material, and stress-limit definition for [`Frame2dComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct Frame2dMemberSpec {
    /// Start node index (`0..nodes.len()`).
    pub node_i: usize,
    /// End node index (`0..nodes.len()`, distinct from `node_i`).
    pub node_j: usize,
    /// Cross-sectional area `A` [m²] (strictly positive).
    pub area_m2: f64,
    /// Second moment of area `I` [m⁴] (strictly positive).
    pub inertia_m4: f64,
    /// Extreme-fiber half-depth `c` [m] for bending stress `|M| * c / I` (`>= 0`;
    /// `0.0` evaluates axial stress only, `outer_diameter / 2` evaluates outer-wall fiber stress).
    pub outer_fiber_m: f64,
    /// Young's modulus `E` [Pa] (strictly positive).
    pub young_modulus_pa: f64,
    /// Mass density `rho` [kg/m³] (strictly positive).
    pub density_kg_m3: f64,
    /// Optional allowable stress limit [Pa] (strictly positive when set) used for
    /// dimensionless utilization ratio reporting (`combined_stress / allowable`).
    pub allowable_stress_pa: Option<f64>,
    /// Number of Gauss–Lobatto integration sections along the member (`3..=7`).
    pub lobatto_points: usize,
}

/// Nodal support condition `[fix_x, fix_y, fix_theta]` for [`Frame2dComponent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame2dSupportSpec {
    /// Supported node index (`0..nodes.len()`).
    pub node: usize,
    /// Constrained DOFs `[ux, uy, theta]`.
    pub fixed: [bool; 3],
}

/// Stepping mode of [`Frame2dComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Frame2dComponentMode {
    /// Quasistatic load-controlled equilibrium via [`Frame2d::static_load_with_cx`].
    Static {
        /// Number of load increments per step (`>= 1`).
        load_steps: usize,
    },
    /// Implicit average-acceleration Newmark-β dynamics with Rayleigh damping.
    Dynamic {
        /// Mass- and stiffness-proportional damping coefficients `(a0, a1)`.
        rayleigh: Rayleigh,
        /// Ground-motion influence direction `(dx, dy)` (typically `[1.0, 0.0]`).
        ground_dir: [f64; 2],
    },
}

/// Complete immutable specification of a [`Frame2dComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct Frame2dComponentSpec {
    /// Small-displacement (`Linear`) or large-rotation (`Corotational`) kinematics.
    pub geometry: Geometry,
    /// Planar node coordinates `[x, y]` [m].
    pub nodes: Vec<[f64; 2]>,
    /// Structural members connecting pairs of nodes.
    pub members: Vec<Frame2dMemberSpec>,
    /// Boundary constraints.
    pub supports: Vec<Frame2dSupportSpec>,
    /// Optional lumped translational nodal masses [kg] (empty or length `nodes.len()`).
    pub nodal_masses_kg: Vec<f64>,
    /// Optional reference nodal load pattern `[Fx_N, Fy_N, Mz_Nm]` (empty or length `nodes.len()`).
    pub nodal_loads: Vec<[f64; 3]>,
    /// Static equilibrium or dynamic Newmark-β stepping.
    pub mode: Frame2dComponentMode,
}

/// Typed refusal for [`Frame2dComponent`] construction and stepping.
#[derive(Debug, Clone, PartialEq)]
pub enum Frame2dComponentError {
    /// Invalid specification, state, or port vector.
    Invalid(String),
    /// Underlying [`Frame2d`] numerical or input refusal.
    Solid(SolidError),
    /// Cooperative cancellation via [`Cx`].
    Cancelled,
}

impl fmt::Display for Frame2dComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "Frame2dComponent invalid input: {msg}"),
            Self::Solid(err) => write!(f, "Frame2dComponent solver error: {err:?}"),
            Self::Cancelled => f.write_str("Frame2dComponent cancelled"),
        }
    }
}

impl std::error::Error for Frame2dComponentError {}

impl From<SolidError> for Frame2dComponentError {
    fn from(err: SolidError) -> Self {
        match err {
            SolidError::Cancelled => Self::Cancelled,
            other => Self::Solid(other),
        }
    }
}

/// Accepted state of [`Frame2dComponent`], owned by the composition kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame2dComponentState {
    /// Nodal generalized displacements `[ux_0, uy_0, theta_0, ...]`.
    pub u: Vec<f64>,
    /// Nodal generalized velocities `[vx_0, vy_0, omega_0, ...]`.
    pub vel: Vec<f64>,
    /// Nodal generalized accelerations `[ax_0, ay_0, alpha_0, ...]`.
    pub acc: Vec<f64>,
    /// Elapsed component time [s].
    pub time_s: f64,
    /// Peak member axial stress `max_e |N_e| / A_e` [Pa].
    pub max_axial_stress_pa: f64,
    /// Peak member combined axial+bending fiber stress `max_e (|N_e|/A_e + max(|Mi|,|Mj|)*c_e/I_e)` [Pa].
    pub max_combined_stress_pa: f64,
    /// Peak dimensionless stress utilization `max_e (combined_stress_e / allowable_e)` (0 when no limit set).
    pub max_stress_ratio: f64,
    /// Peak nodal translational displacement `max_n hypot(ux, uy)` [m].
    pub max_displacement_m: f64,
    /// Peak member transverse chord drift ratio `max_e |(u_j - u_i) · n_perp| / L_e` [1].
    pub max_drift_ratio: f64,
    /// Per-member axial force `N_e` [N] (positive tension).
    pub element_axial_forces_n: Vec<f64>,
    /// Per-member end bending moments `[M_i, M_j]` [N·m].
    pub element_end_moments_nm: Vec<[f64; 2]>,
    /// Per-member combined fiber stress [Pa].
    pub element_combined_stresses_pa: Vec<f64>,
}

/// Planar structural frame/truss component backed by [`Frame2d`].
#[derive(Debug, Clone)]
pub struct Frame2dComponent {
    spec: Frame2dComponentSpec,
    base_frame: Frame2d,
    load_unit: Vec<f64>,
    load_reference_magnitude_n: f64,
    base_unit: Vec<f64>,
    base_effective_mass_kg: f64,
    total_mass_kg: f64,
    member_lengths_m: Vec<f64>,
    ports: Vec<PortSpec>,
}

fn check_pos(val: f64, name: &str) -> Result<(), Frame2dComponentError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(Frame2dComponentError::Invalid(format!(
            "{name} must be finite and strictly positive, got {val}"
        )));
    }
    Ok(())
}

fn check_nonneg(val: f64, name: &str) -> Result<(), Frame2dComponentError> {
    if !val.is_finite() || val < 0.0 {
        return Err(Frame2dComponentError::Invalid(format!(
            "{name} must be finite and nonnegative, got {val}"
        )));
    }
    Ok(())
}

fn port_id(name: &'static str) -> StableId {
    StableId::new(name).expect("static Frame2dComponent port id is valid")
}

impl Frame2dComponent {
    /// Construct and validate a [`Frame2dComponent`] from its specification.
    ///
    /// # Errors
    /// Returns [`Frame2dComponentError`] if geometry, sections, supports, masses,
    /// loads, or damping parameters are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn new(spec: Frame2dComponentSpec) -> Result<Self, Frame2dComponentError> {
        if spec.nodes.len() < 2 {
            return Err(Frame2dComponentError::Invalid(
                "frame requires at least 2 nodes".to_owned(),
            ));
        }
        if spec.members.is_empty() {
            return Err(Frame2dComponentError::Invalid(
                "frame requires at least 1 member".to_owned(),
            ));
        }
        for (idx, &[x, y]) in spec.nodes.iter().enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(Frame2dComponentError::Invalid(format!(
                    "node {idx} coordinates must be finite"
                )));
            }
        }
        if !spec.nodal_masses_kg.is_empty() && spec.nodal_masses_kg.len() != spec.nodes.len() {
            return Err(Frame2dComponentError::Invalid(
                "nodal_masses_kg must be empty or match nodes.len()".to_owned(),
            ));
        }
        if !spec.nodal_loads.is_empty() && spec.nodal_loads.len() != spec.nodes.len() {
            return Err(Frame2dComponentError::Invalid(
                "nodal_loads must be empty or match nodes.len()".to_owned(),
            ));
        }
        match spec.mode {
            Frame2dComponentMode::Static { load_steps } => {
                if load_steps == 0 {
                    return Err(Frame2dComponentError::Invalid(
                        "Static load_steps must be >= 1".to_owned(),
                    ));
                }
            }
            Frame2dComponentMode::Dynamic {
                rayleigh,
                ground_dir,
            } => {
                check_nonneg(rayleigh.a0, "rayleigh.a0")?;
                check_nonneg(rayleigh.a1, "rayleigh.a1")?;
                if !ground_dir[0].is_finite() || !ground_dir[1].is_finite() {
                    return Err(Frame2dComponentError::Invalid(
                        "ground_dir must be finite".to_owned(),
                    ));
                }
            }
        }

        let mut frame = Frame2d::new(spec.geometry);
        for &[x, y] in &spec.nodes {
            frame.add_node(x, y);
        }
        for (idx, sup) in spec.supports.iter().enumerate() {
            if sup.node >= spec.nodes.len() {
                return Err(Frame2dComponentError::Invalid(format!(
                    "support {idx} references out-of-range node {}",
                    sup.node
                )));
            }
            frame.fix(sup.node, sup.fixed);
        }

        let mut total_mass_kg = 0.0;
        for (idx, &m) in spec.nodal_masses_kg.iter().enumerate() {
            check_nonneg(m, "nodal_mass_kg")?;
            if m > 0.0 {
                frame.add_mass(idx, m);
                total_mass_kg += m;
            }
        }

        let mut member_lengths_m = Vec::with_capacity(spec.members.len());
        for (idx, m) in spec.members.iter().enumerate() {
            if m.node_i >= spec.nodes.len() || m.node_j >= spec.nodes.len() || m.node_i == m.node_j
            {
                return Err(Frame2dComponentError::Invalid(format!(
                    "member {idx} has invalid endpoints ({}, {})",
                    m.node_i, m.node_j
                )));
            }
            check_pos(m.area_m2, "member.area_m2")?;
            check_pos(m.inertia_m4, "member.inertia_m4")?;
            check_nonneg(m.outer_fiber_m, "member.outer_fiber_m")?;
            check_pos(m.young_modulus_pa, "member.young_modulus_pa")?;
            check_pos(m.density_kg_m3, "member.density_kg_m3")?;
            if let Some(lim) = m.allowable_stress_pa {
                check_pos(lim, "member.allowable_stress_pa")?;
            }
            if !(3..=7).contains(&m.lobatto_points) {
                return Err(Frame2dComponentError::Invalid(format!(
                    "member {idx} lobatto_points must be in 3..=7, got {}",
                    m.lobatto_points
                )));
            }
            let a = spec.nodes[m.node_i];
            let b = spec.nodes[m.node_j];
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            check_pos(len, "member length")?;
            member_lengths_m.push(len);

            let ea = m.young_modulus_pa * m.area_m2;
            let ei = m.young_modulus_pa * m.inertia_m4;
            let rho_a = m.density_kg_m3 * m.area_m2;
            check_pos(ea, "EA")?;
            check_pos(ei, "EI")?;
            check_pos(rho_a, "rho*A")?;
            total_mass_kg += rho_a * len;
            frame.add_element(m.node_i, m.node_j, m.lobatto_points, rho_a, &|| {
                SectionModel::Elastic { ea, ei }
            })?;
        }

        let ndof = frame.ndof();
        let mut raw_load = vec![0.0; ndof];
        for (n_idx, f) in spec.nodal_loads.iter().enumerate() {
            for k in 0..3 {
                if !f[k].is_finite() {
                    return Err(Frame2dComponentError::Invalid(format!(
                        "nodal_loads[{n_idx}][{k}] must be finite"
                    )));
                }
                raw_load[3 * n_idx + k] = f[k];
            }
        }
        let load_norm = raw_load.iter().map(|v| v * v).sum::<f64>().sqrt();
        let (load_unit, load_reference_magnitude_n) = if load_norm > 0.0 {
            (
                raw_load.iter().map(|v| v / load_norm).collect(),
                load_norm,
            )
        } else {
            (vec![0.0; ndof], 0.0)
        };

        // Effective base-excitation mass pattern M * r along `ground_dir` (Dynamic mode).
        let (base_unit, base_effective_mass_kg) = match spec.mode {
            Frame2dComponentMode::Static { .. } => (vec![0.0; ndof], 0.0),
            Frame2dComponentMode::Dynamic { ground_dir, .. } => {
                let mass_mat = frame.reference_mass()?;
                let infl: Vec<f64> = (0..ndof)
                    .map(|d| match d % 3 {
                        0 => ground_dir[0],
                        1 => ground_dir[1],
                        _ => 0.0,
                    })
                    .collect();
                let mut m_infl = vec![0.0; ndof];
                for d in 0..ndof {
                    if !frame.fixed[d] {
                        m_infl[d] = mass_mat.row_action(d, &infl);
                    }
                }
                let m_norm = m_infl.iter().map(|v| v * v).sum::<f64>().sqrt();
                if m_norm > 0.0 {
                    (m_infl.iter().map(|v| v / m_norm).collect(), m_norm)
                } else {
                    (vec![0.0; ndof], 0.0)
                }
            }
        };

        let one = core::num::NonZeroUsize::MIN;
        let ports = vec![
            PortSpec::power(
                port_id("load"),
                PortKind::MechanicalForceVelocity,
                PortRole::EffortIn,
                one,
            )
            .expect("valid mechanical effort-in port"),
            PortSpec::power(
                port_id("base"),
                PortKind::MechanicalForceVelocity,
                PortRole::EffortIn,
                one,
            )
            .expect("valid mechanical effort-in port"),
            PortSpec::signal_out(port_id("max_axial_stress"), one),
            PortSpec::signal_out(port_id("max_combined_stress"), one),
            PortSpec::signal_out(port_id("max_stress_ratio"), one),
            PortSpec::signal_out(port_id("max_displacement"), one),
            PortSpec::signal_out(port_id("max_drift"), one),
            PortSpec::signal_out(port_id("strain_energy"), one),
        ];

        Ok(Self {
            spec,
            base_frame: frame,
            load_unit,
            load_reference_magnitude_n,
            base_unit,
            base_effective_mass_kg,
            total_mass_kg,
            member_lengths_m,
            ports,
        })
    }

    /// Reference load effort magnitude [N] corresponding to 1.0x the declared `nodal_loads`.
    #[must_use]
    pub const fn reference_load_magnitude_n(&self) -> f64 {
        self.load_reference_magnitude_n
    }

    /// Effective seismic base mass `||M r||_2` [kg] (0 in `Static` mode).
    #[must_use]
    pub const fn base_effective_mass_kg(&self) -> f64 {
        self.base_effective_mass_kg
    }

    /// Total structural + lumped mass [kg].
    #[must_use]
    pub const fn total_mass_kg(&self) -> f64 {
        self.total_mass_kg
    }

    /// Reference specification.
    #[must_use]
    pub const fn spec(&self) -> &Frame2dComponentSpec {
        &self.spec
    }

    /// Number of DOFs (`3 * nodes.len()`).
    #[must_use]
    pub fn ndof(&self) -> usize {
        self.base_frame.ndof()
    }

    /// Rest state (zero displacement, velocity, acceleration, stresses).
    #[must_use]
    pub fn rest_state(&self) -> Frame2dComponentState {
        let ndof = self.ndof();
        let nm = self.spec.members.len();
        Frame2dComponentState {
            u: vec![0.0; ndof],
            vel: vec![0.0; ndof],
            acc: vec![0.0; ndof],
            time_s: 0.0,
            max_axial_stress_pa: 0.0,
            max_combined_stress_pa: 0.0,
            max_stress_ratio: 0.0,
            max_displacement_m: 0.0,
            max_drift_ratio: 0.0,
            element_axial_forces_n: vec![0.0; nm],
            element_end_moments_nm: vec![[0.0; 2]; nm],
            element_combined_stresses_pa: vec![0.0; nm],
        }
    }

    /// Construct a valid initial state at prescribed displacements `u` and velocities `vel`
    /// (fixed DOFs must be zero), populating consistent member forces and stress observations.
    ///
    /// # Errors
    /// Refuses mismatched lengths, non-finite values, or non-zero values on fixed DOFs.
    pub fn state_from_kinematics(
        &self,
        u: Vec<f64>,
        vel: Vec<f64>,
        time_s: f64,
    ) -> Result<Frame2dComponentState, Frame2dComponentError> {
        let ndof = self.ndof();
        if u.len() != ndof || vel.len() != ndof || !time_s.is_finite() {
            return Err(Frame2dComponentError::Invalid(
                "initial u/vel length mismatch or non-finite time_s".to_owned(),
            ));
        }
        let mut frame = self.base_frame.clone();
        for d in 0..ndof {
            if !u[d].is_finite() || !vel[d].is_finite() {
                return Err(Frame2dComponentError::Invalid(
                    "initial displacement/velocity must be finite".to_owned(),
                ));
            }
            if frame.fixed[d] && (u[d] != 0.0 || vel[d] != 0.0) {
                return Err(Frame2dComponentError::Invalid(format!(
                    "fixed DOF {d} must have zero initial displacement and velocity"
                )));
            }
        }
        let (_, _, trials) = frame.assemble(&u)?;
        frame.u = u;
        frame.vel = vel;
        frame.acc = vec![0.0; ndof];
        frame.commit_trials(trials);
        Ok(self.extract_state(&frame, time_s))
    }

    fn validate_state(&self, state: &Frame2dComponentState) -> Result<(), Frame2dComponentError> {
        let ndof = self.ndof();
        let nm = self.spec.members.len();
        if state.u.len() != ndof
            || state.vel.len() != ndof
            || state.acc.len() != ndof
            || state.element_axial_forces_n.len() != nm
            || state.element_end_moments_nm.len() != nm
            || state.element_combined_stresses_pa.len() != nm
        {
            return Err(Frame2dComponentError::Invalid(
                "Frame2dComponentState vector length mismatch".to_owned(),
            ));
        }
        if !state.time_s.is_finite()
            || !state.max_axial_stress_pa.is_finite()
            || !state.max_combined_stress_pa.is_finite()
            || !state.max_stress_ratio.is_finite()
            || !state.max_displacement_m.is_finite()
            || !state.max_drift_ratio.is_finite()
            || !state.u.iter().all(|v| v.is_finite())
            || !state.vel.iter().all(|v| v.is_finite())
            || !state.acc.iter().all(|v| v.is_finite())
        {
            return Err(Frame2dComponentError::Invalid(
                "Frame2dComponentState contains non-finite values".to_owned(),
            ));
        }
        for d in 0..ndof {
            if self.base_frame.fixed[d] && (state.u[d] != 0.0 || state.vel[d] != 0.0) {
                return Err(Frame2dComponentError::Invalid(format!(
                    "fixed DOF {d} has non-zero state displacement or velocity"
                )));
            }
        }
        Ok(())
    }

    /// Exact elastic strain energy `sum_e [N_e^2 L / (2 EA) + L / (6 EI) * (Mi^2 - Mi*Mj + Mj^2)]`
    /// evaluated purely from nodal displacements `u` through `Frame2d::assemble`.
    fn strain_energy_of(&self, u: &[f64]) -> Result<f64, Frame2dComponentError> {
        let (_, _, trials) = self.base_frame.assemble(u)?;
        let mut energy = 0.0;
        for (idx, trial) in trials.iter().enumerate() {
            let m = &self.spec.members[idx];
            let l = self.member_lengths_m[idx];
            let ea = m.young_modulus_pa * m.area_m2;
            let ei = m.young_modulus_pa * m.inertia_m4;
            let [n, mi, mj] = trial.q;
            let u_axial = 0.5 * n * n * l / ea;
            let u_bend = (l / (6.0 * ei)) * (mi * mi - mi * mj + mj * mj);
            energy += u_axial + u_bend;
        }
        if !energy.is_finite() || energy < 0.0 {
            return Err(Frame2dComponentError::Invalid(
                "frame strain energy is non-finite or negative".to_owned(),
            ));
        }
        Ok(energy)
    }

    fn kinetic_energy_of(&self, vel: &[f64]) -> Result<f64, Frame2dComponentError> {
        if matches!(self.spec.mode, Frame2dComponentMode::Static { .. }) {
            return Ok(0.0);
        }
        let mass = self.base_frame.reference_mass()?;
        let t = mass.kinetic_energy(vel);
        if !t.is_finite() || t < 0.0 {
            return Err(Frame2dComponentError::Invalid(
                "frame kinetic energy is non-finite or negative".to_owned(),
            ));
        }
        Ok(t)
    }

    fn extract_state(&self, frame: &Frame2d, time_s: f64) -> Frame2dComponentState {
        let nm = self.spec.members.len();
        let mut axial_forces = Vec::with_capacity(nm);
        let mut end_moments = Vec::with_capacity(nm);
        let mut combined_stresses = Vec::with_capacity(nm);
        let mut max_axial_stress_pa = 0.0_f64;
        let mut max_combined_stress_pa = 0.0_f64;
        let mut max_stress_ratio = 0.0_f64;
        let mut max_drift_ratio = 0.0_f64;

        for (idx, m) in self.spec.members.iter().enumerate() {
            let [n, mi, mj] = frame.element_forces(idx);
            axial_forces.push(n);
            end_moments.push([mi, mj]);
            let sigma_axial = n.abs() / m.area_m2;
            let sigma_bend = if m.outer_fiber_m > 0.0 {
                mi.abs().max(mj.abs()) * m.outer_fiber_m / m.inertia_m4
            } else {
                0.0
            };
            let sigma_comb = sigma_axial + sigma_bend;
            combined_stresses.push(sigma_comb);
            max_axial_stress_pa = max_axial_stress_pa.max(sigma_axial);
            max_combined_stress_pa = max_combined_stress_pa.max(sigma_comb);
            if let Some(lim) = m.allowable_stress_pa {
                max_stress_ratio = max_stress_ratio.max(sigma_comb / lim);
            }

            let a = self.spec.nodes[m.node_i];
            let b = self.spec.nodes[m.node_j];
            let l = self.member_lengths_m[idx];
            let nx = -(b[1] - a[1]) / l;
            let ny = (b[0] - a[0]) / l;
            let dux = frame.u[3 * m.node_j] - frame.u[3 * m.node_i];
            let duy = frame.u[3 * m.node_j + 1] - frame.u[3 * m.node_i + 1];
            let drift = (dux * nx + duy * ny).abs() / l;
            max_drift_ratio = max_drift_ratio.max(drift);
        }

        let mut max_displacement_m = 0.0_f64;
        for n_idx in 0..self.spec.nodes.len() {
            let disp = frame.u[3 * n_idx].hypot(frame.u[3 * n_idx + 1]);
            max_displacement_m = max_displacement_m.max(disp);
        }

        Frame2dComponentState {
            u: frame.u.clone(),
            vel: frame.vel.clone(),
            acc: frame.acc.clone(),
            time_s,
            max_axial_stress_pa,
            max_combined_stress_pa,
            max_stress_ratio,
            max_displacement_m,
            max_drift_ratio,
            element_axial_forces_n: axial_forces,
            element_end_moments_nm: end_moments,
            element_combined_stresses_pa: combined_stresses,
        }
    }
}

impl Component for Frame2dComponent {
    type State = Frame2dComponentState;
    type Error = Frame2dComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-solid::frame2d::component::Frame2dComponent",
        state_family: "frame2d-component-state-v1",
        schema_grammar: "time_s f64 [s]; u[3*N] f64; vel[3*N] f64; acc[3*N] f64",
        codec_grammar: "u64 tag, u64 ndof, time_s bits, then u, vel, acc IEEE-754 f64 words",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        self.validate_state(state)?;
        let u_e = self.strain_energy_of(&state.u)?;
        let t_e = self.kinetic_energy_of(&state.vel)?;
        let total = u_e + t_e;
        if !total.is_finite() {
            return Err(Frame2dComponentError::Invalid(
                "stored energy overflowed".to_owned(),
            ));
        }
        Ok(total)
    }

    fn stored_mass_kg(&self, state: &Self::State) -> Result<Option<f64>, Self::Error> {
        self.validate_state(state)?;
        Ok(Some(self.total_mass_kg))
    }

    #[allow(clippy::too_many_lines)]
    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint()
            .map_err(|_| Frame2dComponentError::Cancelled)?;
        check_pos(dt_s, "dt_s")?;
        self.validate_state(old)?;
        let &[e_load, e_base] = inputs else {
            return Err(Frame2dComponentError::Invalid(
                "Frame2dComponent expects 2 inputs [load_effort_n, base_effort_n]".to_owned(),
            ));
        };
        if outputs.len() != 8 || !e_load.is_finite() || !e_base.is_finite() {
            return Err(Frame2dComponentError::Invalid(
                "Frame2dComponent invalid port inputs or output slice length".to_owned(),
            ));
        }

        let ndof = self.ndof();
        let load_vec: Vec<f64> = self.load_unit.iter().map(|&u| e_load * u).collect();
        let stored_old = self.stored_energy_j(old)?;

        let (candidate, v_load, v_base, dissipated_j, numerical_loss_j, strain_energy_new) =
            match self.spec.mode {
                Frame2dComponentMode::Static { load_steps } => {
                    let mut trial = self.base_frame.clone();
                    trial.static_load_with_cx(&load_vec, load_steps, cx)?;
                    // Force zero on fixed DOFs cleanly.
                    for d in 0..ndof {
                        if trial.fixed[d] {
                            trial.u[d] = 0.0;
                        }
                    }
                    let u_strain_new = self.strain_energy_of(&trial.u)?;
                    let du_dot_load: f64 = self
                        .load_unit
                        .iter()
                        .zip(trial.u.iter().zip(&old.u))
                        .map(|(&p, (&u1, &u0))| p * (u1 - u0))
                        .sum();
                    let v_load = du_dot_load / dt_s;
                    let w_in = dt_s * e_load * v_load;
                    let delta_u = u_strain_new - stored_old;
                    // The port holds the final effort throughout the displacement.
                    // Account for its difference from elastic work as a signed
                    // stepping error, including when we release a loaded frame.
                    let num_loss = w_in - delta_u;
                    let cand = self.extract_state(&trial, old.time_s + dt_s);
                    (cand, v_load, 0.0, 0.0, num_loss, u_strain_new)
                }
                Frame2dComponentMode::Dynamic {
                    rayleigh,
                    ground_dir,
                } => {
                    let mut trial = self.base_frame.clone();
                    let (_, _, init_trials) = trial.assemble(&old.u)?;
                    trial.u = old.u.clone();
                    trial.vel = old.vel.clone();
                    trial.acc = old.acc.clone();
                    trial.commit_trials(init_trials);

                    let a_g = if self.base_effective_mass_kg > 0.0 {
                        -e_base / self.base_effective_mass_kg
                    } else {
                        0.0
                    };
                    let hist = trial.newmark_with_load_observed(
                        &[a_g, a_g],
                        dt_s,
                        (ground_dir[0], ground_dir[1]),
                        rayleigh,
                        &load_vec,
                        &mut || cx.checkpoint().map_err(|_| SolidError::Cancelled),
                        &mut |_| Ok(()),
                    )?;
                    let u_strain_new = self.strain_energy_of(&trial.u)?;
                    let t_new = self.kinetic_energy_of(&trial.vel)?;
                    let stored_new = u_strain_new + t_new;
                    let du_dot_load: f64 = self
                        .load_unit
                        .iter()
                        .zip(trial.u.iter().zip(&old.u))
                        .map(|(&p, (&u1, &u0))| p * (u1 - u0))
                        .sum();
                    let du_dot_base: f64 = self
                        .base_unit
                        .iter()
                        .zip(trial.u.iter().zip(&old.u))
                        .map(|(&p, (&u1, &u0))| p * (u1 - u0))
                        .sum();
                    let v_load = du_dot_load / dt_s;
                    let v_base = du_dot_base / dt_s;
                    let w_in = dt_s * (e_load * v_load + e_base * v_base);
                    let diss = hist.damping_energy.last().copied().unwrap_or(0.0).max(0.0);
                    let num_loss = w_in - (stored_new - stored_old) - diss;
                    let cand = self.extract_state(&trial, old.time_s + dt_s);
                    (cand, v_load, v_base, diss, num_loss, u_strain_new)
                }
            };

        let stored_new = self.stored_energy_j(&candidate)?;
        let stored_change_j = stored_new - stored_old;
        if ![
            v_load,
            v_base,
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            strain_energy_new,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(Frame2dComponentError::Invalid(
                "Frame2dComponent step quantities overflowed".to_owned(),
            ));
        }

        outputs[0] = v_load;
        outputs[1] = v_base;
        outputs[2] = candidate.max_axial_stress_pa;
        outputs[3] = candidate.max_combined_stress_pa;
        outputs[4] = candidate.max_stress_ratio;
        outputs[5] = candidate.max_displacement_m;
        outputs[6] = candidate.max_drift_ratio;
        outputs[7] = strain_energy_new;

        let scale = stored_old.abs()
            + stored_new.abs()
            + (dt_s * e_load * v_load).abs()
            + (dt_s * e_base * v_base).abs()
            + dissipated_j.abs()
            + 1.0e-30;
        let energy_tolerance_j = 512.0 * f64::EPSILON * scale + 1.0e-12;
        *new = candidate;
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        words.push(FRAME2D_CODEC_TAG);
        words.push(self.ndof() as u64);
        words.push(state.time_s.to_bits());
        words.extend(state.u.iter().map(|v| v.to_bits()));
        words.extend(state.vel.iter().map(|v| v.to_bits()));
        words.extend(state.acc.iter().map(|v| v.to_bits()));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        let ndof = self.ndof();
        if words.len() != 3 + 3 * ndof || words[0] != FRAME2D_CODEC_TAG || words[1] != ndof as u64 {
            return None;
        }
        let time_s = f64::from_bits(words[2]);
        let u: Vec<f64> = words[3..3 + ndof]
            .iter()
            .map(|&w| f64::from_bits(w))
            .collect();
        let vel: Vec<f64> = words[3 + ndof..3 + 2 * ndof]
            .iter()
            .map(|&w| f64::from_bits(w))
            .collect();
        let acc: Vec<f64> = words[3 + 2 * ndof..3 + 3 * ndof]
            .iter()
            .map(|&w| f64::from_bits(w))
            .collect();
        let mut state = self.state_from_kinematics(u, vel, time_s).ok()?;
        if !acc.iter().all(|v| v.is_finite()) {
            return None;
        }
        state.acc = acc;
        self.validate_state(&state).ok()?;
        Some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(FRAME2D_CODEC_TAG);
        words.push(match self.spec.geometry {
            Geometry::Linear => 0,
            Geometry::Corotational => 1,
        });
        words.push(self.spec.nodes.len() as u64);
        for &[x, y] in &self.spec.nodes {
            words.push(x.to_bits());
            words.push(y.to_bits());
        }
        words.push(self.spec.members.len() as u64);
        for m in &self.spec.members {
            words.push(m.node_i as u64);
            words.push(m.node_j as u64);
            words.push(m.area_m2.to_bits());
            words.push(m.inertia_m4.to_bits());
            words.push(m.outer_fiber_m.to_bits());
            words.push(m.young_modulus_pa.to_bits());
            words.push(m.density_kg_m3.to_bits());
            words.push(m.allowable_stress_pa.unwrap_or(0.0).to_bits());
            words.push(m.lobatto_points as u64);
        }
        words.push(self.spec.supports.len() as u64);
        for s in &self.spec.supports {
            words.push(s.node as u64);
            let mask = u64::from(s.fixed[0])
                | (u64::from(s.fixed[1]) << 1)
                | (u64::from(s.fixed[2]) << 2);
            words.push(mask);
        }
        words.extend(self.load_unit.iter().map(|v| v.to_bits()));
        words.push(self.load_reference_magnitude_n.to_bits());
        match self.spec.mode {
            Frame2dComponentMode::Static { load_steps } => {
                words.push(0);
                words.push(load_steps as u64);
            }
            Frame2dComponentMode::Dynamic {
                rayleigh,
                ground_dir,
            } => {
                words.push(1);
                words.push(rayleigh.a0.to_bits());
                words.push(rayleigh.a1.to_bits());
                words.push(ground_dir[0].to_bits());
                words.push(ground_dir[1].to_bits());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
    use fs_ports::component::conformance::{Case, check_component};

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let key = StreamKey {
                seed: 1,
                kernel_id: 2967,
                tile: 0,
                iteration: 0,
            };
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx)
        })
    }

    #[test]
    fn static_cantilever_matches_euler_bernoulli_and_passes_conformance() {
        let l = 2.0;
        let e = 200.0e9;
        let a = 1.0e-3;
        let i = 4.0e-6;
        let c = 0.05;
        let p = -1_000.0; // downward tip load [N]
        let comp = Frame2dComponent::new(Frame2dComponentSpec {
            geometry: Geometry::Linear,
            nodes: vec![[0.0, 0.0], [l, 0.0]],
            members: vec![Frame2dMemberSpec {
                node_i: 0,
                node_j: 1,
                area_m2: a,
                inertia_m4: i,
                outer_fiber_m: c,
                young_modulus_pa: e,
                density_kg_m3: 7850.0,
                allowable_stress_pa: Some(250.0e6),
                lobatto_points: 3,
            }],
            supports: vec![Frame2dSupportSpec {
                node: 0,
                fixed: [true, true, true],
            }],
            nodal_masses_kg: vec![],
            nodal_loads: vec![[0.0, 0.0, 0.0], [0.0, p, 0.0]],
            mode: Frame2dComponentMode::Static { load_steps: 1 },
        })
        .expect("build cantilever component");

        with_cx(|cx| {
            let rest = comp.rest_state();
            let mut next = rest.clone();
            let mut out = [0.0; 8];
            let prop = comp
                .propose(
                    &rest,
                    1.0,
                    &[comp.reference_load_magnitude_n(), 0.0],
                    &mut next,
                    &mut out,
                    cx,
                )
                .expect("propose static step");
            let Proposal::Step(loaded) = prop else {
                panic!("static cantilever requested a shorter loading step");
            };

            let expected_tip = p * l.powi(3) / (3.0 * e * i);
            let expected_moment = p.abs() * l;
            let expected_stress = expected_moment * c / i;
            let expected_energy = 0.5 * p.abs() * expected_tip.abs();
            assert!(
                (next.u[4] - expected_tip).abs() <= 1.0e-12 * expected_tip.abs(),
                "tip deflection {} vs exact {}",
                next.u[4],
                expected_tip
            );
            assert!(
                (next.max_combined_stress_pa - expected_stress).abs() <= 1.0e-9 * expected_stress,
                "combined stress {} vs exact {}",
                next.max_combined_stress_pa,
                expected_stress
            );
            assert!(
                (out[7] - expected_energy).abs() <= 1.0e-12 * expected_energy,
                "strain energy {} vs exact {}",
                out[7],
                expected_energy
            );

            let tol = 1.0e-12 * expected_energy;
            assert_eq!(loaded.dissipated_j, 0.0);
            assert!((loaded.stored_change_j - expected_energy).abs() <= tol);
            assert!((loaded.numerical_loss_j - expected_energy).abs() <= tol);

            // Holding the tip adds no work. Upon release the effort is zero
            // and the static projection discards the remaining strain energy.
            let mut after = next.clone();
            for (load, lost) in [
                (comp.reference_load_magnitude_n(), 0.0),
                (0.0, expected_energy),
            ] {
                let Proposal::Step(receipt) = comp
                    .propose(&next, 1.0, &[load, 0.0], &mut after, &mut out, cx)
                    .expect("static step from equilibrium")
                else {
                    panic!("static cantilever requested a shorter step");
                };
                assert_eq!(receipt.dissipated_j, 0.0);
                assert!((receipt.stored_change_j + lost).abs() <= tol);
                assert!((receipt.numerical_loss_j - lost).abs() <= tol);
                assert!((load * out[0]).abs() <= tol);
            }

            // Full frozen Component v1 conformance audit (purity, cancellation, energy, mass, codec).
            let stale = comp
                .state_from_kinematics(vec![0.0, 0.0, 0.0, 1e-4, -2e-3, 1e-3], vec![0.0; 6], 9.0)
                .unwrap();
            let case = Case {
                state: &rest,
                stale: &stale,
                dt_s: 1.0,
                inputs: &[comp.reference_load_magnitude_n(), 0.0],
            };
            check_component(&comp, &case, cx).expect("Frame2dComponent static conformance");

            // Codec roundtrip.
            let mut words = Vec::new();
            assert!(comp.encode_state(&next, &mut words));
            let decoded = comp.decode_state(&words).expect("decode state");
            assert_eq!(decoded.u, next.u);
        });
    }

    #[test]
    fn dynamic_sdof_column_converges_at_second_order_to_closed_form_cosine() {
        // Massless column (negligible bar density) + lumped tip mass m -> exact SDOF
        // cantilever with natural frequency omega = sqrt(3 E I / (m L^3)).
        let l: f64 = 3.0;
        let e = 200.0e9;
        let i = 1.0e-5;
        let a = 1.0e-2;
        let m_tip: f64 = 1_000.0;
        let k_exact = 3.0 * e * i / l.powi(3);
        let omega = (k_exact / m_tip).sqrt();
        let t_end = 0.25 * (2.0 * core::f64::consts::PI / omega); // quarter period

        let comp = Frame2dComponent::new(Frame2dComponentSpec {
            geometry: Geometry::Linear,
            nodes: vec![[0.0, 0.0], [0.0, l]],
            members: vec![Frame2dMemberSpec {
                node_i: 0,
                node_j: 1,
                area_m2: a,
                inertia_m4: i,
                outer_fiber_m: 0.05,
                young_modulus_pa: e,
                density_kg_m3: 1.0e-6, // negligible distributed mass vs 1000 kg tip mass
                allowable_stress_pa: Some(250.0e6),
                lobatto_points: 3,
            }],
            supports: vec![Frame2dSupportSpec {
                node: 0,
                fixed: [true, true, true],
            }],
            nodal_masses_kg: vec![0.0, m_tip],
            nodal_loads: vec![],
            mode: Frame2dComponentMode::Dynamic {
                rayleigh: Rayleigh { a0: 0.0, a1: 0.0 },
                ground_dir: [1.0, 0.0],
            },
        })
        .expect("build dynamic column");

        with_cx(|cx| {
            // Initial static cantilever shape under unit tip horizontal displacement u0 = 0.01 m:
            // theta_tip = -3 * u0 / (2 * L) so tip moment is zero (pure fundamental cantilever mode).
            let u0 = 0.01;
            let theta0 = -1.5 * u0 / l;
            let init = comp
                .state_from_kinematics(vec![0.0, 0.0, 0.0, u0, 0.0, theta0], vec![0.0; 6], 0.0)
                .expect("initial cantilever shape");

            // Conformance check on dynamic step.
            let stale = comp.rest_state();
            check_component(
                &comp,
                &Case {
                    state: &init,
                    stale: &stale,
                    dt_s: t_end / 16.0,
                    inputs: &[0.0, 0.0],
                },
                cx,
            )
            .expect("Frame2dComponent dynamic conformance");

            let exact_u = u0 * (omega * t_end).cos();
            let mut errors = Vec::new();
            for n_steps in [16_usize, 32, 64] {
                let dt = t_end / n_steps as f64;
                let mut st = init.clone();
                let mut next = init.clone();
                let mut out = [0.0; 8];
                for _ in 0..n_steps {
                    comp.propose(&st, dt, &[0.0, 0.0], &mut next, &mut out, cx)
                        .expect("dynamic step");
                    std::mem::swap(&mut st, &mut next);
                }
                errors.push((st.u[3] - exact_u).abs());
            }
            let order_1 = (errors[0] / errors[1]).log2();
            let order_2 = (errors[1] / errors[2]).log2();
            assert!(
                (order_2 - 2.0).abs() <= 0.05,
                "expected Newmark 2nd-order convergence, got orders ({order_1:.4}, {order_2:.4}), errors={errors:?}"
            );
        });
    }
}
