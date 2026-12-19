//! Single tensioned strip bridging two or more independently moving supports.
//!
//! One prestressed Euler--Bernoulli continuum (mass-normalized pinned sine
//! modes) coupled to a shared rigid carrier with translational mass `M_tot`
//! and rotary inertia `I_tot` about the strip midpoint `x = L/2`. Every
//! support contact draws linear and angular momentum from this SAME moving
//! body, never duplicating inertial followers across overlapping supports.
//!
//! Kinematics at interior station `x = s L`, lever arm `r = (s - 1/2) L`:
//! `W(x, t) = Y(t) + r * theta(t) + sum_n phi_n(x) * q_n(t)`.
//! Because `Gamma_n = integral(mu * phi_n)` couples only to odd modes and
//! `Lambda_n = integral(mu * r * phi_n)` couples only to even modes, the
//! coupled mass matrix splits into two exact arrowhead blocks inverted in
//! `O(N_modes)`. Unilateral normal separation is solved by exact active-set
//! Cholesky QP on the symmetric positive-definite joint mobility matrix,
//! guaranteeing exact zero tensile reaction after lift and exact discrete
//! mechanical work, linear momentum, and angular momentum closure.

use super::{FiberDirection, FiberRibbonError, TensionedFiberRibbon};
use fs_math::det;

/// Rigid carrier inertia and optional end-support mounting for a shared strip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripCarrierInertia {
    /// Additional rigid carrier mass beyond the strip's own mass [kg].
    pub extra_mass_kg: f64,
    /// Additional carrier rotary inertia about `x = L/2` beyond `M L^2 / 12` [kg m^2].
    pub extra_inertia_kg_m2: f64,
    /// Optional carrier translational spring stiffness to ground [N/m].
    pub translation_stiffness_n_m: f64,
    /// Optional carrier translational viscous damping [N s/m].
    pub translation_damping_n_s_m: f64,
    /// Optional carrier rotational spring stiffness about `x = L/2` [N m/rad].
    pub rotation_stiffness_n_m_rad: f64,
    /// Optional carrier rotational viscous damping about `x = L/2` [N m s/rad].
    pub rotation_damping_n_m_s_rad: f64,
    /// When true, the carrier holds `Y = 0` and `theta = 0` rigidly (pinned ends).
    pub pinned_ends: bool,
}

impl StripCarrierInertia {
    /// Rigidly held pinned strip ends (`Y = 0`, `theta = 0`).
    #[must_use]
    pub const fn pinned() -> Self {
        Self {
            extra_mass_kg: 0.0,
            extra_inertia_kg_m2: 0.0,
            translation_stiffness_n_m: 0.0,
            translation_damping_n_s_m: 0.0,
            rotation_stiffness_n_m_rad: 0.0,
            rotation_damping_n_m_s_rad: 0.0,
            pinned_ends: true,
        }
    }

    /// Free-floating tensioned strip with its own exact mass `M` and rotary inertia `M L^2 / 12`.
    #[must_use]
    pub const fn free_strip() -> Self {
        Self {
            extra_mass_kg: 0.0,
            extra_inertia_kg_m2: 0.0,
            translation_stiffness_n_m: 0.0,
            translation_damping_n_s_m: 0.0,
            rotation_stiffness_n_m_rad: 0.0,
            rotation_damping_n_m_s_rad: 0.0,
            pinned_ends: false,
        }
    }

    /// Free-floating strip carried by a rigid backing/stick/carriage of extra mass and inertia.
    #[must_use]
    pub const fn free_body(extra_mass_kg: f64, extra_inertia_kg_m2: f64) -> Self {
        Self {
            extra_mass_kg,
            extra_inertia_kg_m2,
            translation_stiffness_n_m: 0.0,
            translation_damping_n_s_m: 0.0,
            rotation_stiffness_n_m_rad: 0.0,
            rotation_damping_n_m_s_rad: 0.0,
            pinned_ends: false,
        }
    }

    /// Strip carried by a spring/damper-mounted carriage with full translational and rotational balance.
    #[must_use]
    pub const fn mounted(
        extra_mass_kg: f64,
        extra_inertia_kg_m2: f64,
        translation_stiffness_n_m: f64,
        translation_damping_n_s_m: f64,
        rotation_stiffness_n_m_rad: f64,
        rotation_damping_n_m_s_rad: f64,
    ) -> Self {
        Self {
            extra_mass_kg,
            extra_inertia_kg_m2,
            translation_stiffness_n_m,
            translation_damping_n_s_m,
            rotation_stiffness_n_m_rad,
            rotation_damping_n_m_s_rad,
            pinned_ends: false,
        }
    }

    pub(crate) fn validate(self) -> Result<(), FiberRibbonError> {
        let vals = [
            self.extra_mass_kg,
            self.extra_inertia_kg_m2,
            self.translation_stiffness_n_m,
            self.translation_damping_n_s_m,
            self.rotation_stiffness_n_m_rad,
            self.rotation_damping_n_m_s_rad,
        ];
        if vals.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(FiberRibbonError::Invalid(
                "carrier inertia, stiffness and damping must be finite and nonnegative",
            ));
        }
        Ok(())
    }
}

/// Joint static compliance and discrete-step velocity mobility of ONE strip
/// evaluated simultaneously across `k >= 1` moving support stations.
#[derive(Clone, Debug, PartialEq)]
pub struct JointContactCompliance {
    /// Moving interior station fractions `s_i in (0, 1)` along the strip span.
    pub station_fractions: Vec<f64>,
    /// Lever arms `r_i = (s_i - 0.5) * L` about the strip midpoint [m].
    pub lever_arms_m: Vec<f64>,
    /// Row-major `k x k` static elastic compliance `sum_n phi_n(s_i) phi_n(s_j) / omega_n^2` [m/N].
    pub static_elastic_m_n: Vec<f64>,
    /// Row-major `k x k` elastic modal velocity mobility `sum_n m_n phi_n(s_i) phi_n(s_j)` [m/(s*N)].
    pub elastic_mobility_m_s_n: Vec<f64>,
    /// Row-major `k x k` shared rigid-translation mobility `alpha_i alpha_j / S_Y` [m/(s*N)].
    pub translation_mobility_m_s_n: Vec<f64>,
    /// Row-major `k x k` shared rigid-rotation mobility `beta_i beta_j / S_theta` [m/(s*N)].
    pub rotation_mobility_m_s_n: Vec<f64>,
    /// Row-major `k x k` complete strip midpoint velocity mobility `Y_strip` [m/(s*N)].
    pub velocity_mobility_m_s_n: Vec<f64>,
    /// Row-major `k x k` complete strip step displacement compliance `dt * Y_strip` [m/N].
    pub step_compliance_m_n: Vec<f64>,
    /// Effective translational coupling weights `alpha_i = 1 - (2/dt) sum_{odd} Gamma_n m_n phi_n(s_i)`.
    pub translation_effective_weights: Vec<f64>,
    /// Effective rotational lever arms `beta_i = r_i - (2/dt) sum_{even} Lambda_n m_n phi_n(s_i)` [m].
    pub rotation_effective_arms_m: Vec<f64>,
    /// Translational Schur-complement impedance `S_Y` [N s/m] (`INFINITY` when pinned).
    pub translation_impedance_n_s_m: f64,
    /// Rotational Schur-complement impedance `S_theta` [N m s/rad] (`INFINITY` when pinned).
    pub rotation_impedance_n_m_s_rad: f64,
    /// Discrete time step `dt` [s] used for the midpoint mobility.
    pub dt_s: f64,
}

impl JointContactCompliance {
    /// Number of simultaneously resolved contact stations on this strip.
    #[must_use]
    pub fn contact_count(&self) -> usize {
        self.station_fractions.len()
    }

    /// Entry `(i, j)` of the strip velocity mobility matrix [m/(s*N)].
    #[must_use]
    pub fn velocity_mobility(&self, i: usize, j: usize) -> f64 {
        let k = self.station_fractions.len();
        self.velocity_mobility_m_s_n[i * k + j]
    }

    /// Entry `(i, j)` of the strip step displacement compliance matrix [m/N].
    #[must_use]
    pub fn step_compliance(&self, i: usize, j: usize) -> f64 {
        let k = self.station_fractions.len();
        self.step_compliance_m_n[i * k + j]
    }

    /// Entry `(i, j)` of the strip static elastic compliance matrix [m/N].
    #[must_use]
    pub fn static_elastic(&self, i: usize, j: usize) -> f64 {
        let k = self.station_fractions.len();
        self.static_elastic_m_n[i * k + j]
    }

    /// Solve unilateral normal separation `Y_joint R - c = w >= 0, R >= 0, R^T w = 0`
    /// where `Y_joint = Y_strip + diag(support_mobilities_m_s_n)`.
    pub fn solve_unilateral_reactions(
        &self,
        support_mobilities_m_s_n: &[f64],
        closing_velocities_m_s: &[f64],
    ) -> Result<UnilateralContactSolution, FiberRibbonError> {
        let k = self.station_fractions.len();
        if support_mobilities_m_s_n.len() != k || closing_velocities_m_s.len() != k {
            return Err(FiberRibbonError::Invalid(
                "support mobilities and closing velocities must match contact count",
            ));
        }
        if support_mobilities_m_s_n
            .iter()
            .any(|y| !y.is_finite() || *y < 0.0)
            || closing_velocities_m_s.iter().any(|v| !v.is_finite())
        {
            return Err(FiberRibbonError::Invalid(
                "support mobilities must be nonnegative finite and closing velocities finite",
            ));
        }
        let mut joint = self.velocity_mobility_m_s_n.clone();
        for (i, &y_sup) in support_mobilities_m_s_n.iter().enumerate() {
            joint[i * k + i] += y_sup;
        }
        let (reactions_n, opening_velocities_m_s) =
            solve_spd_unilateral_lcp(&joint, closing_velocities_m_s, k)?;
        let reaction_sum_n = reactions_n.iter().sum();
        let reaction_moment_n_m = reactions_n
            .iter()
            .zip(&self.lever_arms_m)
            .map(|(r, arm)| r * arm)
            .sum();
        let active_count = reactions_n.iter().filter(|&&r| r > 0.0).count();
        Ok(UnilateralContactSolution {
            reactions_n,
            opening_velocities_m_s,
            reaction_sum_n,
            reaction_moment_n_m,
            active_count,
        })
    }
}

/// Exact complementarity solution for unilateral normal contact across supports.
#[derive(Clone, Debug, PartialEq)]
pub struct UnilateralContactSolution {
    /// Nonnegative normal reactions `R_i >= 0` [N]; exact `0.0` on lifted supports.
    pub reactions_n: Vec<f64>,
    /// Post-contact opening velocities `w_i = (Y R - c)_i >= 0` [m/s]; `R_i * w_i == 0`.
    pub opening_velocities_m_s: Vec<f64>,
    /// Net normal reaction force `sum_i R_i` [N].
    pub reaction_sum_n: f64,
    /// Net reaction moment `sum_i (x_i - L/2) R_i` about the strip midpoint [N m].
    pub reaction_moment_n_m: f64,
    /// Number of contacts bearing strictly positive load (`R_i > 0`).
    pub active_count: usize,
}

/// Per-support kinematic and impedance input for one discrete step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportContactInput {
    /// Interior contact station fraction `s_i in (0, 1)` along the strip span.
    pub station_fraction: f64,
    /// Unloaded support surface velocity in `+y` (positive moves away from the strip) [m/s].
    pub support_free_velocity_m_s: f64,
    /// Support passive one-port mobility `Y_sup >= 0` (`0.0` for rigid roller, `1/(2Z)` for string) [m/(s*N)].
    pub support_mobility_m_s_n: f64,
    /// Optional local drive force applied to the strip at this station in `+y` [N].
    pub local_drive_n: f64,
}

/// External loads applied to the shared strip and its carrier during one step.
#[derive(Clone, Copy, Debug)]
pub struct StripStepDrive<'a> {
    /// External vertical force on the carrier/strip in `+y` [N].
    pub carrier_force_n: f64,
    /// External torque on the carrier/strip about midpoint `x = L/2` [N m].
    pub carrier_torque_n_m: f64,
    /// External point loads `(station_fraction, force_n)` applied directly on the strip.
    pub point_loads: &'a [(f64, f64)],
}

impl Default for StripStepDrive<'_> {
    fn default() -> Self {
        Self {
            carrier_force_n: 0.0,
            carrier_torque_n_m: 0.0,
            point_loads: &[],
        }
    }
}

/// Complete accepted mechanical state, reactions and energy ledger of one step.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiSupportStepFrame {
    /// Nonnegative unilateral support reactions [N]; exact `0.0` after separation.
    pub reactions_n: Vec<f64>,
    /// End-of-step support clearances `g_i >= 0` [m]; exact `0.0` while bearing.
    pub gaps_m: Vec<f64>,
    /// End-of-step laboratory strip displacements `W(x_i, t^{k+1})` [m].
    pub contact_displacements_m: Vec<f64>,
    /// Midpoint laboratory strip velocities at the contacts [m/s].
    pub contact_velocities_m_s: Vec<f64>,
    /// Total normal reaction `sum_i R_i` [N].
    pub reaction_sum_n: f64,
    /// Total reaction moment `sum_i (x_i - L/2) R_i` about the strip midpoint [N m].
    pub reaction_moment_n_m: f64,
    /// Carrier midpoint translation `Y` [m].
    pub carrier_displacement_m: f64,
    /// Carrier midpoint velocity `V` [m/s].
    pub carrier_velocity_m_s: f64,
    /// Carrier rotation angle `theta` [rad].
    pub carrier_angle_rad: f64,
    /// Carrier angular velocity `Omega` [rad/s].
    pub carrier_angular_velocity_rad_s: f64,
    /// Total coupled kinetic energy `0.5 * v^T M v` [J].
    pub kinetic_energy_j: f64,
    /// Total elastic + carrier mounting potential energy `0.5 * z^T K z` [J].
    pub potential_energy_j: f64,
    /// External work done by carrier forces, torques, point loads and local drives [J].
    pub external_work_j: f64,
    /// Prescribed station-sweep work `sum_i R_i * (W(x_i^{new}, t^k) - W(x_i^{old}, t^k))` [J].
    pub sweep_work_j: f64,
    /// Mechanical work transferred into passive/moving supports `sum_i R_i dt (v_free + Y_sup R_i)` [J].
    pub support_transfer_work_j: f64,
    /// Viscous dissipation in strip modes and carrier dampers [J].
    pub viscous_dissipation_j: f64,
    /// Impact dissipation from closing nonzero gaps `sum_i R_i * g_i^{old}` [J].
    pub impact_dissipation_j: f64,
    /// Discrete mechanical energy residual `Delta(K+V) + D_visc + D_impact + W_sup - W_ext - W_sweep` [J].
    pub energy_residual_j: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct SupportSeat {
    gap_m: f64,
    last_displacement_m: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
struct StripMode {
    k_rad_m: f64,
    omega2: f64,
    damping_rad_s: f64,
    gamma: f64,
    lambda: f64,
    mobility: f64,
    q: f64,
    v: f64,
}

/// Single tensioned Euler--Bernoulli strip resolving `k >= 1` moving supports.
#[derive(Clone, Debug)]
pub struct MultiSupportStrip {
    dt_s: f64,
    length_m: f64,
    strip_mass_kg: f64,
    tension_n: f64,
    bending_stiffness_n_m2: f64,
    scale: f64,
    carrier: StripCarrierInertia,
    total_mass_kg: f64,
    total_inertia_kg_m2: f64,
    s_y: f64,
    s_theta: f64,
    y_m: f64,
    v_m_s: f64,
    theta_rad: f64,
    omega_rad_s: f64,
    modes: Vec<StripMode>,
    seats: Vec<SupportSeat>,
}

impl MultiSupportStrip {
    /// Construct a multi-support strip directly from a validated `TensionedFiberRibbon`
    /// at its native sample period. Uses the whole bundle's mass, total prestress,
    /// total `EI`, and exact modal losses.
    pub fn from_ribbon(
        ribbon: &TensionedFiberRibbon,
        direction: FiberDirection,
        carrier: StripCarrierInertia,
        support_count: usize,
    ) -> Result<Self, FiberRibbonError> {
        Self::from_ribbon_step(
            ribbon,
            direction,
            carrier,
            support_count,
            ribbon.cell_model().sample_period_s(),
        )
    }

    /// Construct a multi-support strip from a validated `TensionedFiberRibbon` at an
    /// explicit positive discrete step `dt_s` [s].
    pub fn from_ribbon_step(
        ribbon: &TensionedFiberRibbon,
        direction: FiberDirection,
        carrier: StripCarrierInertia,
        support_count: usize,
        dt_s: f64,
    ) -> Result<Self, FiberRibbonError> {
        carrier.validate()?;
        if support_count == 0 {
            return Err(FiberRibbonError::Invalid(
                "multi-support strip requires at least one support seat",
            ));
        }
        let geom = ribbon.geometry();
        let res = ribbon.resolution();
        let mass_kg = ribbon.mass_kg();
        let (start, count, ei_total, tension_n) = match direction {
            FiberDirection::Axial => (
                0,
                res.axial_modes,
                0.0,
                ribbon.axial_material().elastic().axial_stiffness_n() * geom.fiber_count as f64,
            ),
            FiberDirection::Normal => (
                res.axial_modes,
                res.transverse_modes,
                ribbon.bending_material().elastic().bending_stiffness_n_m2()
                    * geom.fiber_count as f64,
                geom.tension_n,
            ),
        };
        let cell_modes = ribbon.cell_model().modes();
        let mut omegas = Vec::with_capacity(count);
        let mut dampings = Vec::with_capacity(count);
        for mode in &cell_modes[start..start + count] {
            omegas.push(mode.angular_frequency_rad_s);
            dampings.push(2.0 * mode.damping_ratio * mode.angular_frequency_rad_s);
        }
        Self::from_modal_spectrum(
            dt_s,
            geom.length_m,
            mass_kg,
            tension_n,
            ei_total,
            &omegas,
            &dampings,
            carrier,
            support_count,
        )
    }

    /// Construct a prestressed Euler--Bernoulli multi-support strip from SI parameters.
    /// Useful for belt-over-roller, cable-over-sheave, and tool fixtures without a string bank.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        sample_rate_hz: f64,
        length_m: f64,
        mass_kg: f64,
        tension_n: f64,
        bending_stiffness_n_m2: f64,
        damping_ratio: f64,
        mode_count: usize,
        carrier: StripCarrierInertia,
        support_count: usize,
    ) -> Result<Self, FiberRibbonError> {
        carrier.validate()?;
        if !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
            || !length_m.is_finite()
            || length_m <= 0.0
            || !mass_kg.is_finite()
            || mass_kg <= 0.0
            || !tension_n.is_finite()
            || tension_n < 0.0
            || !bending_stiffness_n_m2.is_finite()
            || bending_stiffness_n_m2 < 0.0
            || (tension_n == 0.0 && bending_stiffness_n_m2 == 0.0)
            || !damping_ratio.is_finite()
            || damping_ratio < 0.0
            || mode_count == 0
            || support_count == 0
        {
            return Err(FiberRibbonError::Invalid(
                "strip requires positive rate/length/mass, positive tension or EI, nonnegative damping and nonzero modes/supports",
            ));
        }
        let dt_s = 1.0 / sample_rate_hz;
        let mu = mass_kg / length_m;
        let mut omegas = Vec::with_capacity(mode_count);
        let mut dampings = Vec::with_capacity(mode_count);
        for n in 1..=mode_count {
            let k = n as f64 * core::f64::consts::PI / length_m;
            let omega2 = (tension_n + bending_stiffness_n_m2 * k * k) * k * k / mu;
            if !omega2.is_finite() || omega2 <= 0.0 {
                return Err(FiberRibbonError::Invalid(
                    "strip modal frequency is unrepresentable",
                ));
            }
            let omega = omega2.sqrt();
            omegas.push(omega);
            dampings.push(2.0 * damping_ratio * omega);
        }
        Self::from_modal_spectrum(
            dt_s,
            length_m,
            mass_kg,
            tension_n,
            bending_stiffness_n_m2,
            &omegas,
            &dampings,
            carrier,
            support_count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_modal_spectrum(
        dt_s: f64,
        length_m: f64,
        mass_kg: f64,
        tension_n: f64,
        bending_stiffness_n_m2: f64,
        omegas_rad_s: &[f64],
        dampings_rad_s: &[f64],
        carrier: StripCarrierInertia,
        support_count: usize,
    ) -> Result<Self, FiberRibbonError> {
        if !dt_s.is_finite()
            || dt_s <= 0.0
            || omegas_rad_s.is_empty()
            || omegas_rad_s.len() != dampings_rad_s.len()
        {
            return Err(FiberRibbonError::Invalid(
                "invalid time step or modal spectrum for multi-support strip",
            ));
        }
        let two_over_dt = 2.0 / dt_s;
        let half_dt = 0.5 * dt_s;
        let sqrt_2m = (2.0 * mass_kg).sqrt();
        let scale = (2.0 / mass_kg).sqrt();
        let strip_inertia = mass_kg * length_m * length_m / 12.0;
        let total_mass_kg = mass_kg + carrier.extra_mass_kg;
        let total_inertia_kg_m2 = strip_inertia + carrier.extra_inertia_kg_m2;
        if !total_mass_kg.is_finite()
            || total_mass_kg <= 0.0
            || !total_inertia_kg_m2.is_finite()
            || total_inertia_kg_m2 <= 0.0
        {
            return Err(FiberRibbonError::Invalid(
                "total strip/carrier mass or inertia is unrepresentable",
            ));
        }
        let mut modes = Vec::with_capacity(omegas_rad_s.len());
        let mut sum_gamma2_m = 0.0;
        let mut sum_lambda2_m = 0.0;
        for (idx, (&omega, &c_n)) in omegas_rad_s.iter().zip(dampings_rad_s).enumerate() {
            let n = idx + 1;
            if !omega.is_finite() || omega <= 0.0 || !c_n.is_finite() || c_n < 0.0 {
                return Err(FiberRibbonError::Invalid(
                    "modal frequencies must be positive finite and damping nonnegative finite",
                ));
            }
            let omega2 = omega * omega;
            let denom = two_over_dt + c_n + half_dt * omega2;
            let mobility = 1.0 / denom;
            if !mobility.is_finite() || mobility <= 0.0 {
                return Err(FiberRibbonError::Invalid(
                    "modal step mobility is unrepresentable",
                ));
            }
            let (gamma, lambda) = if n % 2 == 1 {
                (2.0 * sqrt_2m / (n as f64 * core::f64::consts::PI), 0.0)
            } else {
                (
                    0.0,
                    -length_m * sqrt_2m / (n as f64 * core::f64::consts::PI),
                )
            };
            sum_gamma2_m += gamma * gamma * mobility;
            sum_lambda2_m += lambda * lambda * mobility;
            modes.push(StripMode {
                k_rad_m: n as f64 * core::f64::consts::PI / length_m,
                omega2,
                damping_rad_s: c_n,
                gamma,
                lambda,
                mobility,
                q: 0.0,
                v: 0.0,
            });
        }
        let (s_y, s_theta) = if carrier.pinned_ends {
            (f64::INFINITY, f64::INFINITY)
        } else {
            let a_y = two_over_dt * total_mass_kg
                + carrier.translation_damping_n_s_m
                + half_dt * carrier.translation_stiffness_n_m;
            let a_theta = two_over_dt * total_inertia_kg_m2
                + carrier.rotation_damping_n_m_s_rad
                + half_dt * carrier.rotation_stiffness_n_m_rad;
            let sy = a_y - two_over_dt * two_over_dt * sum_gamma2_m;
            let st = a_theta - two_over_dt * two_over_dt * sum_lambda2_m;
            if !sy.is_finite() || sy <= 0.0 || !st.is_finite() || st <= 0.0 {
                return Err(FiberRibbonError::Invalid(
                    "strip carrier Schur complement is not positive definite",
                ));
            }
            (sy, st)
        };
        Ok(Self {
            dt_s,
            length_m,
            strip_mass_kg: mass_kg,
            tension_n,
            bending_stiffness_n_m2,
            scale,
            carrier,
            total_mass_kg,
            total_inertia_kg_m2,
            s_y,
            s_theta,
            y_m: 0.0,
            v_m_s: 0.0,
            theta_rad: 0.0,
            omega_rad_s: 0.0,
            modes,
            seats: vec![SupportSeat::default(); support_count],
        })
    }

    /// Time step [s].
    #[must_use]
    pub const fn sample_period_s(&self) -> f64 {
        self.dt_s
    }
    /// Strip span length [m].
    #[must_use]
    pub const fn length_m(&self) -> f64 {
        self.length_m
    }
    /// Strip continuum mass [kg] (excluding carrier extra mass).
    #[must_use]
    pub const fn strip_mass_kg(&self) -> f64 {
        self.strip_mass_kg
    }
    /// Total translating mass `M_strip + extra_mass_kg` [kg].
    #[must_use]
    pub const fn total_mass_kg(&self) -> f64 {
        self.total_mass_kg
    }
    /// Total rotary inertia about `x = L/2`, `M L^2 / 12 + extra_inertia_kg_m2` [kg m^2].
    #[must_use]
    pub const fn total_inertia_kg_m2(&self) -> f64 {
        self.total_inertia_kg_m2
    }
    /// Axial prestress `T` [N].
    #[must_use]
    pub const fn tension_n(&self) -> f64 {
        self.tension_n
    }
    /// Flexural rigidity `EI` [N m^2].
    #[must_use]
    pub const fn bending_stiffness_n_m2(&self) -> f64 {
        self.bending_stiffness_n_m2
    }
    /// Number of retained sine modes.
    #[must_use]
    pub fn mode_count(&self) -> usize {
        self.modes.len()
    }
    /// Number of tracked support contact seats.
    #[must_use]
    pub fn support_count(&self) -> usize {
        self.seats.len()
    }
    /// Carrier translational and rotational configuration.
    #[must_use]
    pub const fn carrier(&self) -> StripCarrierInertia {
        self.carrier
    }
    /// Current carrier midpoint translation `Y` [m] and angle `theta` [rad].
    #[must_use]
    pub const fn carrier_pose(&self) -> (f64, f64) {
        (self.y_m, self.theta_rad)
    }
    /// Current carrier midpoint velocity `V` [m/s] and angular velocity `Omega` [rad/s].
    #[must_use]
    pub const fn carrier_velocity(&self) -> (f64, f64) {
        (self.v_m_s, self.omega_rad_s)
    }

    /// Exact laboratory linear momentum `P_Y = M_tot V + sum_{odd} Gamma_n v_n` [kg m/s].
    #[must_use]
    pub fn linear_momentum_kg_m_s(&self) -> f64 {
        let modal: f64 = self.modes.iter().map(|m| m.gamma * m.v).sum();
        self.total_mass_kg * self.v_m_s + modal
    }

    /// Exact laboratory angular momentum about `x = L/2`, `L_theta = I_tot Omega + sum_{even} Lambda_n v_n` [kg m^2/s].
    #[must_use]
    pub fn angular_momentum_kg_m2_s(&self) -> f64 {
        let modal: f64 = self.modes.iter().map(|m| m.lambda * m.v).sum();
        self.total_inertia_kg_m2 * self.omega_rad_s + modal
    }

    /// Exact coupled kinetic and potential energies `(K, V)` [J].
    #[must_use]
    pub fn energy_j(&self) -> (f64, f64) {
        let mut modal_k = 0.0;
        let mut modal_v = 0.0;
        let mut gamma_v = 0.0;
        let mut lambda_v = 0.0;
        for m in &self.modes {
            modal_k += 0.5 * m.v * m.v;
            modal_v += 0.5 * m.omega2 * m.q * m.q;
            gamma_v += m.gamma * m.v;
            lambda_v += m.lambda * m.v;
        }
        let kinetic = modal_k
            + 0.5 * self.total_mass_kg * self.v_m_s * self.v_m_s
            + 0.5 * self.total_inertia_kg_m2 * self.omega_rad_s * self.omega_rad_s
            + self.v_m_s * gamma_v
            + self.omega_rad_s * lambda_v;
        let potential = modal_v
            + 0.5 * self.carrier.translation_stiffness_n_m * self.y_m * self.y_m
            + 0.5 * self.carrier.rotation_stiffness_n_m_rad * self.theta_rad * self.theta_rad;
        (kinetic, potential)
    }

    /// Set the initial or reset clearance `g_i >= 0` [m] for support `index`.
    pub fn set_seat_gap_m(&mut self, index: usize, gap_m: f64) -> Result<(), FiberRibbonError> {
        let seat = self
            .seats
            .get_mut(index)
            .ok_or(FiberRibbonError::Invalid("support seat index out of range"))?;
        if !gap_m.is_finite() || gap_m < 0.0 {
            return Err(FiberRibbonError::Invalid(
                "support clearance must be finite and nonnegative",
            ));
        }
        seat.gap_m = gap_m;
        seat.last_displacement_m = None;
        Ok(())
    }

    /// Clear support `index`'s seated history (e.g. commanded lift/retake).
    pub fn release_seat(&mut self, index: usize) -> Result<(), FiberRibbonError> {
        let seat = self
            .seats
            .get_mut(index)
            .ok_or(FiberRibbonError::Invalid("support seat index out of range"))?;
        *seat = SupportSeat::default();
        Ok(())
    }

    /// Current clearance `g_i >= 0` [m] of support `index`.
    #[must_use]
    pub fn seat_gap_m(&self, index: usize) -> Option<f64> {
        self.seats.get(index).map(|s| s.gap_m)
    }

    /// Laboratory transverse deflection `W(x) = Y + (x - L/2) theta + sum_n phi_n(x) q_n` [m].
    pub fn deflection_m(&self, station_fraction: f64) -> Result<f64, FiberRibbonError> {
        validate_station(station_fraction)?;
        let r = (station_fraction - 0.5) * self.length_m;
        let mut w = self.y_m + r * self.theta_rad;
        for (idx, m) in self.modes.iter().enumerate() {
            let n = (idx + 1) as f64;
            let phi = self.scale * det::sin(n * core::f64::consts::PI * station_fraction);
            w += phi * m.q;
        }
        Ok(w)
    }

    /// Internal Euler--Bernoulli bending moment `M_b(x) = -EI w''(x) = EI sum_n k_n^2 phi_n(x) q_n` [N m].
    pub fn bending_moment_n_m(&self, station_fraction: f64) -> Result<f64, FiberRibbonError> {
        validate_station(station_fraction)?;
        let mut moment = 0.0;
        for (idx, m) in self.modes.iter().enumerate() {
            let n = (idx + 1) as f64;
            let phi = self.scale * det::sin(n * core::f64::consts::PI * station_fraction);
            moment += self.bending_stiffness_n_m2 * m.k_rad_m * m.k_rad_m * phi * m.q;
        }
        Ok(moment)
    }

    /// Total transverse internal moment `M_tot(x) = -EI w''(x) + T w(x)` [N m].
    pub fn transverse_moment_n_m(&self, station_fraction: f64) -> Result<f64, FiberRibbonError> {
        validate_station(station_fraction)?;
        let mut moment = 0.0;
        for (idx, m) in self.modes.iter().enumerate() {
            let n = (idx + 1) as f64;
            let phi = self.scale * det::sin(n * core::f64::consts::PI * station_fraction);
            moment += (self.bending_stiffness_n_m2 * m.k_rad_m * m.k_rad_m + self.tension_n)
                * phi
                * m.q;
        }
        Ok(moment)
    }

    /// Evaluate the exact `k x k` joint static compliance and dynamic velocity mobility
    /// at arbitrary moving stations `station_fractions` along this single strip.
    pub fn joint_compliance(
        &self,
        station_fractions: &[f64],
    ) -> Result<JointContactCompliance, FiberRibbonError> {
        if station_fractions.is_empty() {
            return Err(FiberRibbonError::Invalid(
                "joint compliance requires at least one contact station",
            ));
        }
        for &s in station_fractions {
            validate_station(s)?;
        }
        let k = station_fractions.len();
        let n_modes = self.modes.len();
        let two_over_dt = 2.0 / self.dt_s;
        let mut lever_arms_m = Vec::with_capacity(k);
        let mut shapes = vec![0.0; k * n_modes];
        let mut alpha = vec![0.0; k];
        let mut beta = vec![0.0; k];
        for (i, &s) in station_fractions.iter().enumerate() {
            let r = (s - 0.5) * self.length_m;
            lever_arms_m.push(r);
            let mut sum_odd = 0.0;
            let mut sum_even = 0.0;
            for (m_idx, m) in self.modes.iter().enumerate() {
                let phi = self.scale
                    * det::sin((m_idx + 1) as f64 * core::f64::consts::PI * s);
                shapes[i * n_modes + m_idx] = phi;
                sum_odd += m.gamma * m.mobility * phi;
                sum_even += m.lambda * m.mobility * phi;
            }
            if self.carrier.pinned_ends {
                alpha[i] = 0.0;
                beta[i] = 0.0;
            } else {
                alpha[i] = 1.0 - two_over_dt * sum_odd;
                beta[i] = r - two_over_dt * sum_even;
            }
        }
        let inv_sy = if self.carrier.pinned_ends {
            0.0
        } else {
            1.0 / self.s_y
        };
        let inv_st = if self.carrier.pinned_ends {
            0.0
        } else {
            1.0 / self.s_theta
        };
        let mut static_elastic_m_n = vec![0.0; k * k];
        let mut elastic_mobility_m_s_n = vec![0.0; k * k];
        let mut translation_mobility_m_s_n = vec![0.0; k * k];
        let mut rotation_mobility_m_s_n = vec![0.0; k * k];
        let mut velocity_mobility_m_s_n = vec![0.0; k * k];
        let mut step_compliance_m_n = vec![0.0; k * k];
        for i in 0..k {
            for j in i..k {
                let mut c_stat = 0.0;
                let mut y_el = 0.0;
                for (m_idx, m) in self.modes.iter().enumerate() {
                    let prod = shapes[i * n_modes + m_idx] * shapes[j * n_modes + m_idx];
                    c_stat += prod / m.omega2;
                    y_el += prod * m.mobility;
                }
                let y_tr = alpha[i] * alpha[j] * inv_sy;
                let y_rot = beta[i] * beta[j] * inv_st;
                let y_tot = y_el + y_tr + y_rot;
                let c_step = self.dt_s * y_tot;
                for &(r_idx, c_idx) in &[(i, j), (j, i)] {
                    let idx = r_idx * k + c_idx;
                    static_elastic_m_n[idx] = c_stat;
                    elastic_mobility_m_s_n[idx] = y_el;
                    translation_mobility_m_s_n[idx] = y_tr;
                    rotation_mobility_m_s_n[idx] = y_rot;
                    velocity_mobility_m_s_n[idx] = y_tot;
                    step_compliance_m_n[idx] = c_step;
                }
            }
        }
        Ok(JointContactCompliance {
            station_fractions: station_fractions.to_vec(),
            lever_arms_m,
            static_elastic_m_n,
            elastic_mobility_m_s_n,
            translation_mobility_m_s_n,
            rotation_mobility_m_s_n,
            velocity_mobility_m_s_n,
            step_compliance_m_n,
            translation_effective_weights: alpha,
            rotation_effective_arms_m: beta,
            translation_impedance_n_s_m: self.s_y,
            rotation_impedance_n_m_s_rad: self.s_theta,
            dt_s: self.dt_s,
        })
    }

    /// Advance the single strip across `contacts.len() == self.support_count()`
    /// independently moving unilateral supports, solving all reactions, gaps,
    /// translational momentum and rotational balance simultaneously in one step.
    pub fn step_contacts(
        &mut self,
        drive: &StripStepDrive<'_>,
        contacts: &[SupportContactInput],
    ) -> Result<MultiSupportStepFrame, FiberRibbonError> {
        let k = self.seats.len();
        if contacts.len() != k {
            return Err(FiberRibbonError::Invalid(
                "contact input length must match multi-support seat count",
            ));
        }
        if !drive.carrier_force_n.is_finite() || !drive.carrier_torque_n_m.is_finite() {
            return Err(FiberRibbonError::Invalid(
                "carrier force and torque must be finite",
            ));
        }
        for &(s_p, f_p) in drive.point_loads {
            validate_station(s_p)?;
            if !f_p.is_finite() {
                return Err(FiberRibbonError::Invalid("point load must be finite"));
            }
        }
        for c in contacts {
            validate_station(c.station_fraction)?;
            if !c.support_free_velocity_m_s.is_finite()
                || !c.support_mobility_m_s_n.is_finite()
                || c.support_mobility_m_s_n < 0.0
                || !c.local_drive_n.is_finite()
            {
                return Err(FiberRibbonError::Invalid(
                    "support contact velocity/drive must be finite and mobility nonnegative",
                ));
            }
        }

        let (k_before, v_before) = self.energy_j();
        let n_modes = self.modes.len();
        let two_over_dt = 2.0 / self.dt_s;

        // Precompute contact mode shapes and lever arms at the new stations.
        let mut lever_arms = Vec::with_capacity(k);
        let mut shapes = vec![0.0; k * n_modes];
        for (i, c) in contacts.iter().enumerate() {
            lever_arms.push((c.station_fraction - 0.5) * self.length_m);
            for m_idx in 0..n_modes {
                shapes[i * n_modes + m_idx] = self.scale
                    * det::sin((m_idx + 1) as f64 * core::f64::consts::PI * c.station_fraction);
            }
        }

        // Assemble generalized external forces (carrier + point loads + local contact drives).
        let mut f_y = drive.carrier_force_n;
        let mut f_theta = drive.carrier_torque_n_m;
        let mut f_modal = vec![0.0; n_modes];
        for &(s_p, p) in drive.point_loads {
            f_y += p;
            f_theta += (s_p - 0.5) * self.length_m * p;
            for (m_idx, fm) in f_modal.iter_mut().enumerate() {
                let phi = self.scale * det::sin((m_idx + 1) as f64 * core::f64::consts::PI * s_p);
                *fm += phi * p;
            }
        }
        for (i, c) in contacts.iter().enumerate() {
            if c.local_drive_n != 0.0 {
                f_y += c.local_drive_n;
                f_theta += lever_arms[i] * c.local_drive_n;
                for (m_idx, fm) in f_modal.iter_mut().enumerate() {
                    *fm += shapes[i * n_modes + m_idx] * c.local_drive_n;
                }
            }
        }

        // Assemble free midpoint RHS b = (2/dt) M v^k - K z^k + f_ext.
        let mut b_modal = vec![0.0; n_modes];
        let mut gamma_v_sum = 0.0;
        let mut lambda_v_sum = 0.0;
        let mut gamma_m_b = 0.0;
        let mut lambda_m_b = 0.0;
        for (m_idx, m) in self.modes.iter().enumerate() {
            let b_n = two_over_dt * (m.v + m.gamma * self.v_m_s + m.lambda * self.omega_rad_s)
                - m.omega2 * m.q
                + f_modal[m_idx];
            b_modal[m_idx] = b_n;
            gamma_v_sum += m.gamma * m.v;
            lambda_v_sum += m.lambda * m.v;
            gamma_m_b += m.gamma * m.mobility * b_n;
            lambda_m_b += m.lambda * m.mobility * b_n;
        }
        let (v_free_y, v_free_theta) = if self.carrier.pinned_ends {
            (0.0, 0.0)
        } else {
            let b_y = two_over_dt * (self.total_mass_kg * self.v_m_s + gamma_v_sum)
                - self.carrier.translation_stiffness_n_m * self.y_m
                + f_y;
            let b_theta = two_over_dt * (self.total_inertia_kg_m2 * self.omega_rad_s + lambda_v_sum)
                - self.carrier.rotation_stiffness_n_m_rad * self.theta_rad
                + f_theta;
            (
                (b_y - two_over_dt * gamma_m_b) / self.s_y,
                (b_theta - two_over_dt * lambda_m_b) / self.s_theta,
            )
        };
        let mut v_free_modal = vec![0.0; n_modes];
        for (m_idx, m) in self.modes.iter().enumerate() {
            v_free_modal[m_idx] = m.mobility
                * (b_modal[m_idx]
                    - two_over_dt * m.gamma * v_free_y
                    - two_over_dt * m.lambda * v_free_theta);
        }

        // Build exact joint mobility and closing velocity vector at new stations.
        let mut alpha = vec![0.0; k];
        let mut beta = vec![0.0; k];
        let mut sweep_m = vec![0.0; k];
        let mut closing = vec![0.0; k];
        for (i, c) in contacts.iter().enumerate() {
            let mut sum_odd = 0.0;
            let mut sum_even = 0.0;
            let mut w_old_at_new = self.y_m + lever_arms[i] * self.theta_rad;
            let mut wdot_free = v_free_y + lever_arms[i] * v_free_theta;
            for (m_idx, m) in self.modes.iter().enumerate() {
                let phi = shapes[i * n_modes + m_idx];
                sum_odd += m.gamma * m.mobility * phi;
                sum_even += m.lambda * m.mobility * phi;
                w_old_at_new += phi * m.q;
                wdot_free += phi * v_free_modal[m_idx];
            }
            if !self.carrier.pinned_ends {
                alpha[i] = 1.0 - two_over_dt * sum_odd;
                beta[i] = lever_arms[i] - two_over_dt * sum_even;
            }
            let prev_w = self.seats[i].last_displacement_m.unwrap_or(w_old_at_new);
            sweep_m[i] = w_old_at_new - prev_w;
            closing[i] = wdot_free - c.support_free_velocity_m_s
                + (sweep_m[i] - self.seats[i].gap_m) / self.dt_s;
        }
        let inv_sy = if self.carrier.pinned_ends {
            0.0
        } else {
            1.0 / self.s_y
        };
        let inv_st = if self.carrier.pinned_ends {
            0.0
        } else {
            1.0 / self.s_theta
        };
        let mut joint_y = vec![0.0; k * k];
        for i in 0..k {
            for j in i..k {
                let mut y_el = 0.0;
                for (m_idx, m) in self.modes.iter().enumerate() {
                    y_el += shapes[i * n_modes + m_idx]
                        * shapes[j * n_modes + m_idx]
                        * m.mobility;
                }
                let mut val = y_el + alpha[i] * alpha[j] * inv_sy + beta[i] * beta[j] * inv_st;
                if i == j {
                    val += contacts[i].support_mobility_m_s_n;
                }
                joint_y[i * k + j] = val;
                joint_y[j * k + i] = val;
            }
        }

        // Exact unilateral normal separation LCP on the joint mobility matrix.
        let (reactions_n, opening_v) = solve_spd_unilateral_lcp(&joint_y, &closing, k)?;

        // Advance the SINGLE shared strip + carrier state ONCE under all reactions.
        let (dv_y, dv_theta) = if self.carrier.pinned_ends {
            (0.0, 0.0)
        } else {
            let sum_alpha_r: f64 = alpha.iter().zip(&reactions_n).map(|(a, r)| a * r).sum();
            let sum_beta_r: f64 = beta.iter().zip(&reactions_n).map(|(b, r)| b * r).sum();
            (-sum_alpha_r * inv_sy, -sum_beta_r * inv_st)
        };
        let v_mid_y = v_free_y + dv_y;
        let v_mid_theta = v_free_theta + dv_theta;
        let mut v_mid_modal = vec![0.0; n_modes];
        for (m_idx, m) in self.modes.iter().enumerate() {
            let mut r_proj = 0.0;
            for (i, &r_i) in reactions_n.iter().enumerate() {
                r_proj += shapes[i * n_modes + m_idx] * r_i;
            }
            v_mid_modal[m_idx] = v_free_modal[m_idx]
                - m.mobility
                    * (r_proj
                        + two_over_dt * m.gamma * dv_y
                        + two_over_dt * m.lambda * dv_theta);
        }

        // Commit midpoint update to carrier and modes.
        if !self.carrier.pinned_ends {
            self.y_m += self.dt_s * v_mid_y;
            self.v_m_s = 2.0 * v_mid_y - self.v_m_s;
            self.theta_rad += self.dt_s * v_mid_theta;
            self.omega_rad_s = 2.0 * v_mid_theta - self.omega_rad_s;
        }
        let mut viscous_dissipation_j = self.dt_s
            * (self.carrier.translation_damping_n_s_m * v_mid_y * v_mid_y
                + self.carrier.rotation_damping_n_m_s_rad * v_mid_theta * v_mid_theta);
        let mut external_work_j = if self.carrier.pinned_ends {
            0.0
        } else {
            self.dt_s * (f_y * v_mid_y + f_theta * v_mid_theta)
        };
        for (m_idx, m) in self.modes.iter_mut().enumerate() {
            let vm = v_mid_modal[m_idx];
            m.q += self.dt_s * vm;
            m.v = 2.0 * vm - m.v;
            viscous_dissipation_j += self.dt_s * m.damping_rad_s * vm * vm;
            external_work_j += self.dt_s * f_modal[m_idx] * vm;
        }

        // Update seats and compute exact work accounts.
        let mut gaps_m = Vec::with_capacity(k);
        let mut contact_displacements_m = Vec::with_capacity(k);
        let mut contact_velocities_m_s = Vec::with_capacity(k);
        let mut sweep_work_j = 0.0;
        let mut support_transfer_work_j = 0.0;
        let mut impact_dissipation_j = 0.0;
        let mut reaction_sum_n = 0.0;
        let mut reaction_moment_n_m = 0.0;
        for (i, c) in contacts.iter().enumerate() {
            let r_i = reactions_n[i];
            let old_gap = self.seats[i].gap_m;
            let new_gap = if r_i > 0.0 {
                0.0
            } else {
                (self.dt_s * opening_v[i]).max(0.0)
            };
            let mut w_new = self.y_m + lever_arms[i] * self.theta_rad;
            let mut w_vel = v_mid_y + lever_arms[i] * v_mid_theta;
            for (m_idx, m) in self.modes.iter().enumerate() {
                let phi = shapes[i * n_modes + m_idx];
                w_new += phi * m.q;
                w_vel += phi * v_mid_modal[m_idx];
            }
            self.seats[i] = SupportSeat {
                gap_m: new_gap,
                last_displacement_m: Some(w_new),
            };
            gaps_m.push(new_gap);
            contact_displacements_m.push(w_new);
            contact_velocities_m_s.push(w_vel);
            reaction_sum_n += r_i;
            reaction_moment_n_m += lever_arms[i] * r_i;
            sweep_work_j += r_i * sweep_m[i];
            support_transfer_work_j +=
                r_i * self.dt_s * (c.support_free_velocity_m_s + c.support_mobility_m_s_n * r_i);
            impact_dissipation_j += r_i * old_gap;
        }

        let (kinetic_energy_j, potential_energy_j) = self.energy_j();
        let energy_residual_j = (kinetic_energy_j + potential_energy_j)
            - (k_before + v_before)
            + viscous_dissipation_j
            + impact_dissipation_j
            + support_transfer_work_j
            - external_work_j
            - sweep_work_j;

        Ok(MultiSupportStepFrame {
            reactions_n,
            gaps_m,
            contact_displacements_m,
            contact_velocities_m_s,
            reaction_sum_n,
            reaction_moment_n_m,
            carrier_displacement_m: self.y_m,
            carrier_velocity_m_s: self.v_m_s,
            carrier_angle_rad: self.theta_rad,
            carrier_angular_velocity_rad_s: self.omega_rad_s,
            kinetic_energy_j,
            potential_energy_j,
            external_work_j,
            sweep_work_j,
            support_transfer_work_j,
            viscous_dissipation_j,
            impact_dissipation_j,
            energy_residual_j,
        })
    }
}

/// Exact analytical Green's function `G(x, xi)` [m/N] of a simply supported
/// prestressed Euler--Bernoulli beam (`EI w'''' - T w'' = delta(x - xi)`,
/// `w(0) = w(L) = w''(0) = w''(L) = 0`). Handles pure cable (`EI = 0`), pure
/// beam (`T = 0`), and general prestressed beams without hyperbolic overflow.
pub fn analytic_prestressed_beam_compliance(
    length_m: f64,
    tension_n: f64,
    bending_stiffness_n_m2: f64,
    x_m: f64,
    xi_m: f64,
) -> Result<f64, FiberRibbonError> {
    validate_analytic_inputs(length_m, tension_n, bending_stiffness_n_m2, x_m, xi_m)?;
    let (a, b) = if x_m <= xi_m { (x_m, xi_m) } else { (xi_m, x_m) };
    let m_stat = a * (length_m - b) / length_m;
    if bending_stiffness_n_m2 == 0.0 {
        return Ok(m_stat / tension_n);
    }
    if tension_n == 0.0 {
        return Ok(a
            * (length_m - b)
            * (length_m * length_m - a * a - (length_m - b) * (length_m - b))
            / (6.0 * bending_stiffness_n_m2 * length_m));
    }
    let lambda = (tension_n / bending_stiffness_n_m2).sqrt();
    let lam_l = lambda * length_m;
    if lam_l < 1e-3 {
        // Stable Taylor limit around T = 0 to avoid catastrophic cancellation in (M_stat - M_b)/T.
        let g0 = a
            * (length_m - b)
            * (length_m * length_m - a * a - (length_m - b) * (length_m - b))
            / (6.0 * bending_stiffness_n_m2 * length_m);
        return Ok(g0);
    }
    let m_b = analytic_prestressed_beam_moment(
        length_m,
        tension_n,
        bending_stiffness_n_m2,
        x_m,
        xi_m,
    )?;
    Ok(((m_stat - m_b) / tension_n).max(0.0))
}

/// Exact analytical bending moment `M_b(x; xi) = -EI G''(x, xi)` [N m / N = m]
/// of a simply supported prestressed Euler--Bernoulli beam under a unit point
/// load at `xi`. Uses decaying exponentials so arbitrarily large `lambda * L`
/// never overflows.
pub fn analytic_prestressed_beam_moment(
    length_m: f64,
    tension_n: f64,
    bending_stiffness_n_m2: f64,
    x_m: f64,
    xi_m: f64,
) -> Result<f64, FiberRibbonError> {
    validate_analytic_inputs(length_m, tension_n, bending_stiffness_n_m2, x_m, xi_m)?;
    let (a, b) = if x_m <= xi_m { (x_m, xi_m) } else { (xi_m, x_m) };
    let m_stat = a * (length_m - b) / length_m;
    if bending_stiffness_n_m2 == 0.0 {
        return Ok(0.0);
    }
    if tension_n == 0.0 {
        return Ok(m_stat);
    }
    let lambda = (tension_n / bending_stiffness_n_m2).sqrt();
    let lam_l = lambda * length_m;
    if lam_l < 1e-4 {
        return Ok(m_stat);
    }
    // sinh(lam*a) * sinh(lam*(L-b)) / (lam * sinh(lam*L)) in overflow-free decaying form.
    let e1 = (-lambda * (b - a)).exp();
    let e2 = (-lambda * (a + b)).exp();
    let e3 = (-lambda * (2.0 * length_m - a - b)).exp();
    let e4 = (-lambda * (2.0 * length_m - b + a)).exp();
    let denom = 2.0 * lambda * (1.0 - (-2.0 * lam_l).exp());
    Ok(((e1 - e2 - e3 + e4) / denom).max(0.0))
}

/// Exact active-set Cholesky QP solver for the SPD unilateral complementarity
/// problem `M r - c = w >= 0`, `r >= 0`, `r^T w = 0`.
///
/// Minimizes the strictly convex quadratic `0.5 r^T M r - c^T r` over `r >= 0`.
/// Inactive contacts receive exact `0.0` (zero tensile reaction).
pub fn solve_spd_unilateral_lcp(
    matrix: &[f64],
    rhs: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>), FiberRibbonError> {
    if n == 0 || matrix.len() != n * n || rhs.len() != n {
        return Err(FiberRibbonError::Invalid(
            "LCP requires nonempty square matrix matching rhs length",
        ));
    }
    if matrix.iter().any(|v| !v.is_finite()) || rhs.iter().any(|v| !v.is_finite()) {
        return Err(FiberRibbonError::Invalid(
            "LCP matrix and rhs must be finite",
        ));
    }
    // Fast exact closed forms for k = 1 and k = 2.
    if n == 1 {
        let a = matrix[0];
        if a <= 0.0 {
            return Err(FiberRibbonError::Invalid(
                "LCP diagonal mobility must be strictly positive",
            ));
        }
        let r0 = (rhs[0] / a).max(0.0);
        let w0 = if r0 > 0.0 { 0.0 } else { (-rhs[0]).max(0.0) };
        return Ok((vec![r0], vec![w0]));
    }
    if n == 2 {
        let (a, cross, b) = (matrix[0], 0.5 * (matrix[1] + matrix[2]), matrix[3]);
        let det = a * b - cross * cross;
        if a <= 0.0 || b <= 0.0 || det <= 0.0 {
            return Err(FiberRibbonError::Invalid(
                "2x2 joint mobility matrix must be symmetric positive definite",
            ));
        }
        let (u, v) = (rhs[0], rhs[1]);
        let (r0, r1) = if u <= 0.0 && v <= 0.0 {
            (0.0, 0.0)
        } else if u > 0.0 && v <= cross * (u / a) {
            (u / a, 0.0)
        } else if v > 0.0 && u <= cross * (v / b) {
            (0.0, v / b)
        } else {
            let x0 = (b * u - cross * v) / det;
            let x1 = (a * v - cross * u) / det;
            if x0 > 0.0 && x1 > 0.0 {
                (x0, x1)
            } else if u / a >= v / b && u > 0.0 {
                (u / a, 0.0)
            } else if v > 0.0 {
                (0.0, v / b)
            } else {
                (0.0, 0.0)
            }
        };
        let w0 = if r0 > 0.0 {
            0.0
        } else {
            (a * r0 + cross * r1 - u).max(0.0)
        };
        let w1 = if r1 > 0.0 {
            0.0
        } else {
            (cross * r0 + b * r1 - v).max(0.0)
        };
        return Ok((vec![r0, r1], vec![w0, w1]));
    }

    // General n >= 3 Lawson--Hanson active-set QP on strictly convex SPD objective.
    let mut r = vec![0.0; n];
    let mut active = vec![false; n];
    let rhs_scale = rhs.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
    let dual_tol = 1e-13 * rhs_scale;
    let max_outer = n.saturating_mul(n).saturating_mul(8).max(32);
    let mut w = vec![0.0; n];

    for _outer in 0..max_outer {
        // Gradient w = M r - c.
        let mut best_idx = None;
        let mut best_val = -dual_tol;
        for i in 0..n {
            let mut sum = -rhs[i];
            for j in 0..n {
                sum += matrix[i * n + j] * r[j];
            }
            w[i] = sum;
            if !active[i] && sum < best_val {
                best_val = sum;
                best_idx = Some(i);
            }
        }
        let Some(enter) = best_idx else {
            for i in 0..n {
                if active[i] && r[i] > 0.0 {
                    w[i] = 0.0;
                } else {
                    r[i] = 0.0;
                    w[i] = w[i].max(0.0);
                }
            }
            return Ok((r, w));
        };
        active[enter] = true;

        for _inner in 0..max_outer {
            let idx: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
            if idx.is_empty() {
                r.fill(0.0);
                break;
            }
            let s_sub = cholesky_solve_subset(matrix, rhs, n, &idx)?;
            if s_sub.iter().all(|&v| v > 0.0) {
                r.fill(0.0);
                for (&i, &v) in idx.iter().zip(&s_sub) {
                    r[i] = v;
                }
                break;
            }
            let mut alpha = 1.0_f64;
            for (&i, &s_i) in idx.iter().zip(&s_sub) {
                if s_i <= 0.0 {
                    let denom = r[i] - s_i;
                    if denom > 0.0 {
                        alpha = alpha.min(r[i] / denom);
                    } else {
                        alpha = 0.0;
                    }
                }
            }
            let mut removed_any = false;
            for (&i, &s_i) in idx.iter().zip(&s_sub) {
                let r_prev = r[i];
                let r_next = r_prev + alpha * (s_i - r_prev);
                let hit_bound = s_i <= 0.0
                    && (alpha == 0.0 || r_next <= 1e-13 * r_prev.abs().max(s_i.abs()));
                if r_next <= 0.0 || hit_bound {
                    r[i] = 0.0;
                    active[i] = false;
                    removed_any = true;
                } else {
                    r[i] = r_next;
                }
            }
            if !removed_any {
                // Force drop the most nonpositive trial entry to guarantee progress.
                let drop = idx
                    .iter()
                    .zip(&s_sub)
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(&i, _)| i)
                    .expect("nonempty active set");
                r[drop] = 0.0;
                active[drop] = false;
            }
        }
    }
    Err(FiberRibbonError::Invalid(
        "unilateral active-set LCP did not converge",
    ))
}

fn cholesky_solve_subset(
    matrix: &[f64],
    rhs: &[f64],
    n: usize,
    idx: &[usize],
) -> Result<Vec<f64>, FiberRibbonError> {
    let m = idx.len();
    let mut lower = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = 0.5 * (matrix[idx[i] * n + idx[j]] + matrix[idx[j] * n + idx[i]]);
            for p in 0..j {
                sum -= lower[i * m + p] * lower[j * m + p];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(FiberRibbonError::Invalid(
                        "joint contact compliance matrix is not strictly positive definite",
                    ));
                }
                lower[i * m + i] = sum.sqrt();
            } else {
                lower[i * m + j] = sum / lower[j * m + j];
            }
        }
    }
    let mut y = vec![0.0; m];
    for i in 0..m {
        let mut sum = rhs[idx[i]];
        for j in 0..i {
            sum -= lower[i * m + j] * y[j];
        }
        y[i] = sum / lower[i * m + i];
    }
    let mut x = vec![0.0; m];
    for i in (0..m).rev() {
        let mut sum = y[i];
        for j in (i + 1)..m {
            sum -= lower[j * m + i] * x[j];
        }
        x[i] = sum / lower[i * m + i];
    }
    Ok(x)
}

fn validate_station(s: f64) -> Result<(), FiberRibbonError> {
    if !s.is_finite() || !(0.0 < s && s < 1.0) {
        return Err(FiberRibbonError::Invalid(
            "contact station fraction must lie strictly inside (0, 1)",
        ));
    }
    Ok(())
}

fn validate_analytic_inputs(
    length_m: f64,
    tension_n: f64,
    bending_stiffness_n_m2: f64,
    x_m: f64,
    xi_m: f64,
) -> Result<(), FiberRibbonError> {
    if !length_m.is_finite()
        || length_m <= 0.0
        || !tension_n.is_finite()
        || tension_n < 0.0
        || !bending_stiffness_n_m2.is_finite()
        || bending_stiffness_n_m2 < 0.0
        || (tension_n == 0.0 && bending_stiffness_n_m2 == 0.0)
        || !x_m.is_finite()
        || !xi_m.is_finite()
        || !(0.0..=length_m).contains(&x_m)
        || !(0.0..=length_m).contains(&xi_m)
    {
        return Err(FiberRibbonError::Invalid(
            "analytic prestressed beam requires positive length, positive tension or EI, and coordinates in [0, L]",
        ));
    }
    Ok(())
}
