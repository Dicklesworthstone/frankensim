//! Multi-opening single-chamber momentum transport: common compression and
//! zero-frequency counterflow/circulation coordinates in one reciprocal closure.
//!
//! Two or more vents on a single chamber span:
//! - One common (compression) coordinate carrying net outward volume flux
//!   `Q_com = sum_j Q_j`, coupled to the chamber's adiabatic bulk stiffness
//!   `K_comp = rho * c^2 / V` and every moving wall's signed volume projection;
//! - `M - 1` difference (counterflow / circulation) coordinates with exact
//!   zero net volume flux (`sum_j Q_j = 0`), zero uniform compression, finite
//!   kinetic energy `0.5 * Q^T L Q`, physical bore viscous dissipation
//!   `Q^T R Q`, and reciprocal coupling to asymmetric interior standing waves
//!   and moving walls.
//!
//! Discarding the zero-frequency circulation eigenvector omits both kinetic
//! storage in opposite-opening flow and viscous exchange between Helmholtz
//! compression and circulation when openings are non-identical (`R_i/L_i != R_j/L_j`).
//! All `M` opening coordinates remain active in `CoupledModalSystem`'s exact
//! state-space exponential, using the same outward-volume sign convention and
//! pressure-work projection as `cavity_modal`.
//!
//! End inertia is separated explicitly through [`EndInertiaOwner`] so solved
//! `fs-feec` interior multiports and `fs-bem` exterior aperture impedances are
//! never double-counted with compact half-space end corrections.

use super::shared::CavitySurface;
use super::{
    invalid, neck_viscothermal_resistance, network_invalid, orifice_viscous_resistance,
};
use crate::acoustic_realize::AcousticRealizeError;
use crate::modal_acoustic_time::{
    ModalAcousticMode, ModalAcousticState, ModalAcousticTimeBudget, ModalAcousticTimeModel,
};
use crate::render::plate::impact::radiation::Model as RadiationModel;
use crate::render::schedule::force::coupled::{
    CoupledModalFrame, CoupledModalSystem, ModalColumnConnection, ModalCouplingConfig,
    ModalCouplingError,
};
use fs_exec::CancelGate;
use fs_material::gas::GasState;
use fs_math::{c64::C64, det};
use fs_scenario::NeckEnd;

#[cfg(feature = "resolved-spatial")]
use fs_bem::helmholtz::aperture::ApertureImpedance;
#[cfg(feature = "resolved-spatial")]
use fs_feec::acoustics::helmholtz::multiport::InteriorMultiport;
#[cfg(feature = "resolved-spatial")]
use fs_la::eigen_complex::lu_complex_with_cancel;

/// Explicit ownership of one side's near-field end inertia at a chamber opening.
/// Prevents double-counting local end corrections alongside solved `fs-feec`
/// interior fields or `fs-bem` exterior aperture impedances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EndInertiaOwner {
    /// Unresolved half-space end correction from `fs_phs::neck_end_correction`.
    Compact(NeckEnd),
    /// Interior inertia is owned by a resolved `fs-feec` interior field; local inner end is `0.0`.
    SolvedInterior,
    /// Exterior inertia is owned by a resolved `fs-bem` exterior load; local outer end is `0.0`.
    SolvedExterior,
    /// Only the unresolved high-wavenumber residual `total - resolved >= 0` is kept locally.
    Residual {
        /// Total local end acoustic inertance [kg/m^4].
        total_inertance_kg_m4: f64,
        /// Portion already carried by resolved modes/BEM [kg/m^4], must not exceed `total`.
        resolved_inertance_kg_m4: f64,
    },
}

impl EndInertiaOwner {
    fn local_inertance_kg_m4(
        self,
        area_m2: f64,
        gas: &GasState,
    ) -> Result<f64, AcousticRealizeError> {
        match self {
            Self::Compact(end) => {
                let radius = det::sqrt(area_m2 / core::f64::consts::PI);
                let flange = match end {
                    NeckEnd::Flanged => fs_phs::MouthFlange::Flanged,
                    NeckEnd::Unflanged => fs_phs::MouthFlange::Unflanged,
                };
                let delta = fs_phs::neck_end_correction(radius, flange)
                    .map_err(|e| AcousticRealizeError::Nonlinear(e.to_string()))?;
                let val = gas.density * delta / area_m2;
                if !val.is_finite() || val < 0.0 {
                    return Err(invalid("compact opening end inertance is unrepresentable"));
                }
                Ok(val)
            }
            Self::SolvedInterior | Self::SolvedExterior => Ok(0.0),
            Self::Residual {
                total_inertance_kg_m4,
                resolved_inertance_kg_m4,
            } => {
                if !total_inertance_kg_m4.is_finite()
                    || !resolved_inertance_kg_m4.is_finite()
                    || total_inertance_kg_m4 < 0.0
                    || resolved_inertance_kg_m4 < 0.0
                {
                    return Err(invalid(
                        "residual end inertance bounds must be finite and nonnegative",
                    ));
                }
                if resolved_inertance_kg_m4 > total_inertance_kg_m4 {
                    return Err(invalid(
                        "resolved end inertance exceeds total end inertance (negative residual refused)",
                    ));
                }
                Ok(total_inertance_kg_m4 - resolved_inertance_kg_m4)
            }
        }
    }
}

/// Physical geometry, end-inertia ownership, and viscous bore resistance of one chamber opening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChamberOpening {
    /// Open cross-sectional area `S_j` [m^2].
    pub area_m2: f64,
    /// Physical bore depth through the wall/plate `L_j` [m].
    pub bore_length_m: f64,
    /// Ownership of inner (chamber-side) end inertia.
    pub inner_end: EndInertiaOwner,
    /// Ownership of outer (exterior-side) end inertia.
    pub outer_end: EndInertiaOwner,
    /// Physical bore acoustic resistance `R_bore` [Pa s/m^3] (`>= 0`).
    pub bore_resistance_pa_s_m3: f64,
}

impl ChamberOpening {
    /// Circular opening with exact `fs-duct` Bessel viscothermal bore resistance at `omega_rad_s`.
    pub fn circular_bessel(
        radius_m: f64,
        bore_length_m: f64,
        inner_end: EndInertiaOwner,
        outer_end: EndInertiaOwner,
        gas: &GasState,
        omega_rad_s: f64,
    ) -> Result<Self, AcousticRealizeError> {
        validate_positive_circle(radius_m, bore_length_m)?;
        let bore_resistance_pa_s_m3 =
            neck_viscothermal_resistance(gas, radius_m, bore_length_m, omega_rad_s)?;
        Ok(Self {
            area_m2: core::f64::consts::PI * radius_m * radius_m,
            bore_length_m,
            inner_end,
            outer_end,
            bore_resistance_pa_s_m3,
        })
    }

    /// Circular opening with thin-plate sharp-edged orifice viscous resistance
    /// (Brandao & Schnitzer 2020) at `omega_rad_s`.
    pub fn circular_orifice(
        radius_m: f64,
        bore_length_m: f64,
        inner_end: EndInertiaOwner,
        outer_end: EndInertiaOwner,
        gas: &GasState,
        omega_rad_s: f64,
    ) -> Result<Self, AcousticRealizeError> {
        validate_positive_circle(radius_m, bore_length_m)?;
        let bore_resistance_pa_s_m3 =
            orifice_viscous_resistance(gas, radius_m, bore_length_m, omega_rad_s)?;
        Ok(Self {
            area_m2: core::f64::consts::PI * radius_m * radius_m,
            bore_length_m,
            inner_end,
            outer_end,
            bore_resistance_pa_s_m3,
        })
    }

    /// Circular opening with caller-declared bore resistance (e.g. `0.0` lossless reference).
    pub fn circular_loss(
        radius_m: f64,
        bore_length_m: f64,
        inner_end: EndInertiaOwner,
        outer_end: EndInertiaOwner,
        bore_resistance_pa_s_m3: f64,
    ) -> Result<Self, AcousticRealizeError> {
        validate_positive_circle(radius_m, bore_length_m)?;
        if !bore_resistance_pa_s_m3.is_finite() || bore_resistance_pa_s_m3 < 0.0 {
            return Err(invalid(
                "opening bore resistance must be finite and nonnegative",
            ));
        }
        Ok(Self {
            area_m2: core::f64::consts::PI * radius_m * radius_m,
            bore_length_m,
            inner_end,
            outer_end,
            bore_resistance_pa_s_m3,
        })
    }

    /// Acoustic inertance of the physical bore barrel alone: `rho * L_j / S_j` [kg/m^4].
    #[must_use]
    pub fn bore_inertance_kg_m4(&self, gas: &GasState) -> f64 {
        gas.density * self.bore_length_m / self.area_m2
    }

    /// Total local acoustic inertance: bore barrel + inner local end + outer local end [kg/m^4].
    pub fn local_inertance_kg_m4(&self, gas: &GasState) -> Result<f64, AcousticRealizeError> {
        self.validate()?;
        let bore = self.bore_inertance_kg_m4(gas);
        let inner = self.inner_end.local_inertance_kg_m4(self.area_m2, gas)?;
        let outer = self.outer_end.local_inertance_kg_m4(self.area_m2, gas)?;
        let total = bore + inner + outer;
        if !total.is_finite() || total <= 0.0 {
            return Err(invalid("opening local inertance must be positive finite"));
        }
        Ok(total)
    }

    fn validate(&self) -> Result<(), AcousticRealizeError> {
        if !self.area_m2.is_finite()
            || self.area_m2 <= 0.0
            || !self.bore_length_m.is_finite()
            || self.bore_length_m <= 0.0
            || !self.bore_resistance_pa_s_m3.is_finite()
            || self.bore_resistance_pa_s_m3 < 0.0
        {
            return Err(invalid(
                "chamber opening requires positive finite area/bore and nonnegative resistance",
            ));
        }
        Ok(())
    }
}

/// One spatial interior standing acoustic mode (e.g. an 824 Hz cross-chamber
/// dipole wave from `fs-feec`) coupled reciprocally to openings and moving walls.
///
/// Normalized so `(1/V) integral(psi_r^2 dV) = 1`. Realized in `CoupledModalSystem`
/// with exact impedance `Z_r(s) = s(K_r + s D_r)/(s^2 + 2 zeta_r omega_r s + omega_r^2) phi_r phi_r^T`,
/// giving zero DC stiffness/resistance (`Z_r(0) = 0`), exact interior added mass
/// at low frequencies, passive resonance at `omega_r`, and reciprocal wall work.
#[derive(Clone, Debug, PartialEq)]
pub struct ChamberStandingMode {
    /// Undamped angular eigenfrequency `omega_r > 0` [rad/s].
    pub angular_frequency_rad_s: f64,
    /// Modal damping ratio `zeta_r >= 0` (wall thermoviscous/bulk damping).
    pub damping_ratio: f64,
    /// Dimensionless mean pressure trace `phi_{r,j} = (1/S_j) integral_{S_j} psi_r dA`
    /// at each opening `j`, in opening order. Opposite signs drive counterflow.
    pub opening_traces: Vec<f64>,
    /// Signed wall pressure-work projection `integral_{wall} psi_r w_s.n dA` [m^2/sqrt(kg)]
    /// in flattened surface-mode order. Empty means rigid walls for this standing mode.
    pub surface_projections: Vec<f64>,
}

/// Orthonormal `m x m` Helmert change-of-basis matrix `T` (row-major) whose
/// column `0` is the common (net-volume) direction `1/sqrt(m) * [1, ..., 1]^T`
/// and whose columns `1..m` span the exact zero-net-flux circulation subspace.
///
/// Satisfies `T^T T = I_m` exactly; for `m = 2`, column 0 is `(1, 1)/sqrt(2)`
/// and column 1 is `(1, -1)/sqrt(2)`.
pub fn common_difference_basis(opening_count: usize) -> Result<Vec<f64>, AcousticRealizeError> {
    if opening_count < 2 {
        return Err(invalid(
            "common/difference coordinates require at least two chamber openings",
        ));
    }
    let m = opening_count;
    let mut t = vec![0.0; m * m];
    let inv_root_m = det::sqrt(m as f64).recip();
    for row in 0..m {
        t[row * m] = inv_root_m;
    }
    for col in 1..m {
        let k = col as f64;
        let norm = det::sqrt(k * (k + 1.0));
        for row in 0..col {
            t[row * m + col] = 1.0 / norm;
        }
        t[col * m + col] = -k / norm;
    }
    Ok(t)
}

/// Physical observation of a multi-opening chamber at an accepted time step.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiOpeningObservation {
    /// Outward volume displacement `U_j` of each opening [m^3].
    pub opening_displacements_m3: Vec<f64>,
    /// Outward volume flow `Q_j` of each opening [m^3/s].
    pub opening_flows_m3_s: Vec<f64>,
    /// Net outward volume displacement across all openings `sum_j U_j` [m^3].
    pub common_displacement_m3: f64,
    /// Net outward volume flux across all openings `sum_j Q_j` [m^3/s].
    pub common_flow_m3_s: f64,
    /// Projections of `Q` onto the `M - 1` orthonormal zero-net-flux counterflow modes [m^3/s].
    pub difference_flows_m3_s: Vec<f64>,
    /// Sum of moving-surface outward volume displacements [m^3].
    pub surface_volume_change_m3: f64,
    /// Sum of moving-surface outward volume rates [m^3/s].
    pub surface_volume_rate_m3_s: f64,
    /// Total net chamber volume increase `surface + sum_j U_j` [m^3].
    pub net_volume_change_m3: f64,
    /// Uniform internal pressure increment `p_0 = -(rho c^2 / V) * net_volume_change` [Pa].
    pub uniform_pressure_increment_pa: f64,
    /// Uniform compression potential energy `0.5 * (rho c^2 / V) * net_volume_change^2` [J].
    pub compression_energy_j: f64,
    /// Total kinetic energy of all openings `0.5 * Q^T L Q` [J].
    pub opening_kinetic_energy_j: f64,
    /// Kinetic energy in the `L`-orthogonal common (Helmholtz) component `0.5 * L_par * Q_com^2` [J].
    pub common_kinetic_energy_j: f64,
    /// Kinetic energy in the `L`-orthogonal zero-net-flux circulation state `K_open - K_com` [J].
    pub circulation_kinetic_energy_j: f64,
}

/// Single chamber bridging `M >= 2` openings, optional moving wall surfaces,
/// and optional spatial interior standing modes in ONE `CoupledModalSystem`.
///
/// Preserves common compression and all `M - 1` zero-frequency circulation states
/// simultaneously without discarding zero eigenvectors.
pub struct MultiOpeningCavity {
    volume_m3: f64,
    gas: GasState,
    openings: Vec<ChamberOpening>,
    inertance_kg_m4: Vec<f64>,
    b_open: Vec<f64>,
    helmholtz_flow_share: Vec<f64>,
    parallel_inertance_kg_m4: f64,
    compression_stiffness_pa_m3: f64,
    common_diff_basis: Vec<f64>,
    surface_volume_shapes: Vec<f64>,
    surface_modes: usize,
    opening_component: usize,
    standing_mode_count: usize,
    system: CoupledModalSystem,
    external: Vec<f64>,
    radiation_attached: bool,
}

impl MultiOpeningCavity {
    /// Construct a multi-opening chamber in `CoupledModalSystem`'s exact state-space propagator.
    ///
    /// - `mutual_inertance_kg_m4`: optional symmetric `M x M` off-diagonal/extra
    ///   inertance matrix added to `diag(local_inertance)`. Total `L` must be SPD.
    /// - `surfaces`: `0..=64` moving wall/shell modal components with outward volume shapes.
    /// - `standing_modes`: optional spatial interior modes (e.g. 824 Hz dipole wave).
    /// - `initial_flows_m3_s`: initial outward volume flow `Q_j(0)` at each opening
    ///   (e.g. equal flow `[Q, Q]` or opposite counterflow `[Q, -Q]`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        volume_m3: f64,
        gas: GasState,
        openings: Vec<ChamberOpening>,
        mutual_inertance_kg_m4: Option<&[f64]>,
        surfaces: Vec<CavitySurface>,
        standing_modes: Vec<ChamberStandingMode>,
        sample_rate_hz: u32,
        initial_flows_m3_s: &[f64],
        opening_budget: ModalAcousticTimeBudget,
        config: ModalCouplingConfig,
        gate: &CancelGate,
    ) -> Result<Self, ModalCouplingError> {
        if gate.is_requested() {
            return Err(ModalCouplingError::Cancelled);
        }
        gas.validate_coherence()
            .map_err(|_| network_invalid("multi-opening chamber requires a coherent gas state"))?;
        if !volume_m3.is_finite() || volume_m3 <= 0.0 {
            return Err(network_invalid(
                "multi-opening chamber requires finite positive volume",
            ));
        }
        let m = openings.len();
        if !(2..=32).contains(&m) {
            return Err(network_invalid(
                "multi-opening chamber requires 2..=32 openings",
            ));
        }
        if initial_flows_m3_s.len() != m || initial_flows_m3_s.iter().any(|q| !q.is_finite()) {
            return Err(network_invalid(
                "initial opening flows must be finite and match opening count",
            ));
        }
        if surfaces.len() > 64 {
            return Err(network_invalid(
                "multi-opening chamber supports at most 64 moving surfaces",
            ));
        }
        let mut inertance = vec![0.0; m * m];
        for (j, op) in openings.iter().enumerate() {
            let l_loc = op
                .local_inertance_kg_m4(&gas)
                .map_err(|_| network_invalid("invalid chamber opening geometry or end inertia"))?;
            inertance[j * m + j] = l_loc;
        }
        if let Some(mutual) = mutual_inertance_kg_m4 {
            if mutual.len() != m * m || mutual.iter().any(|v| !v.is_finite()) {
                return Err(network_invalid(
                    "mutual inertance must be a finite m x m row-major matrix",
                ));
            }
            for i in 0..m {
                for j in (i + 1)..m {
                    let diff = (mutual[i * m + j] - mutual[j * m + i]).abs();
                    let scale = mutual[i * m + j]
                        .abs()
                        .max(mutual[j * m + i].abs())
                        .max(1.0);
                    if diff > 1e-10 * scale {
                        return Err(network_invalid(
                            "mutual inertance matrix must be symmetric",
                        ));
                    }
                }
            }
            for (dst, &src) in inertance.iter_mut().zip(mutual) {
                *dst += src;
            }
        }
        // Cholesky factor L = G G^T so q_open = G^T U has exact unit modal mass
        // and B_open = G^{-T} maps q_open -> U (exact volume-flow pullback).
        let g = cholesky_lower(&inertance, m)?;
        let g_inv = invert_lower(&g, m)?;
        // B_open = G^{-T}: entry (j, c) = g_inv[c * m + j].
        let mut b_open = vec![0.0; m * m];
        for j in 0..m {
            for c in 0..m {
                b_open[j * m + c] = g_inv[c * m + j];
            }
        }
        // Compute parallel inertance L_par = (1^T L^{-1} 1)^{-1} = ||G^{-1} 1||^{-2}.
        let mut ones_g_inv = vec![0.0; m];
        for r in 0..m {
            let mut sum = 0.0;
            for c in 0..=r {
                sum += g_inv[r * m + c];
            }
            ones_g_inv[r] = sum;
        }
        let inv_l_par: f64 = ones_g_inv.iter().map(|v| v * v).sum();
        if !inv_l_par.is_finite() || inv_l_par <= 0.0 {
            return Err(network_invalid(
                "parallel chamber inertance is unrepresentable",
            ));
        }
        let parallel_inertance_kg_m4 = 1.0 / inv_l_par;
        // Exact Helmholtz flow share w = L_par * L^{-1} 1 = L_par * G^{-T} (G^{-1} 1)
        // so Q_circ = Q - Q_com * w is L-orthogonal to Q_com without subtraction roundoff.
        let mut helmholtz_flow_share = vec![0.0; m];
        for j in 0..m {
            let mut sum = 0.0;
            for c in 0..m {
                sum += b_open[j * m + c] * ones_g_inv[c];
            }
            helmholtz_flow_share[j] = parallel_inertance_kg_m4 * sum;
        }
        let compression_stiffness_pa_m3 = gas.density * gas.sound_speed * gas.sound_speed / volume_m3;
        if !compression_stiffness_pa_m3.is_finite() || compression_stiffness_pa_m3 <= 0.0 {
            return Err(network_invalid(
                "chamber compression stiffness is unrepresentable",
            ));
        }

        let surface_modes = surfaces
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.model.modes().len()))
            .ok_or_else(|| network_invalid("surface mode count overflow"))?;
        let standing_mode_count = standing_modes.len();
        let total_modes = surface_modes
            .checked_add(m)
            .and_then(|v| v.checked_add(standing_mode_count))
            .ok_or_else(|| network_invalid("multi-opening mode count overflow"))?;
        if total_modes > config.max_modes {
            return Err(network_invalid(
                "multi-opening chamber exceeds declared mode budget",
            ));
        }

        let mut models = Vec::with_capacity(surfaces.len() + 1 + usize::from(standing_mode_count > 0));
        let mut surface_volume_shapes = Vec::with_capacity(surface_modes);
        for surf in surfaces {
            if gate.is_requested() {
                return Err(ModalCouplingError::Cancelled);
            }
            if surf.outward_volume_shapes.len() != surf.model.modes().len()
                || surf.outward_volume_shapes.iter().any(|v| !v.is_finite())
            {
                return Err(network_invalid(
                    "surface outward volume shapes must be finite and match surface modes",
                ));
            }
            surface_volume_shapes.extend_from_slice(&surf.outward_volume_shapes);
            models.push(surf.model);
        }

        // Opening component: M free unit-mass coordinates (omega = 0) so BOTH
        // common compression and all M - 1 zero-frequency circulation states live
        // in the exact state-space propagator without discarding any zero mode.
        let opening_component = models.len();
        let mut open_model = ModalAcousticTimeModel::try_new_with_free_coordinates(
            sample_rate_hz,
            vec![
                ModalAcousticMode {
                    angular_frequency_rad_s: 0.0,
                    damping_ratio: 0.0,
                    pressure_per_modal_velocity: C64::ZERO,
                };
                m
            ],
            opening_budget,
        )
        .map_err(|source| ModalCouplingError::Component {
            component: opening_component,
            source,
        })?;
        // Initial velocity in unit-mass coordinates: q_dot = G^T Q(0).
        let mut open_states = Vec::with_capacity(m);
        for c in 0..m {
            let mut v = 0.0;
            for j in c..m {
                v += g[j * m + c] * initial_flows_m3_s[j];
            }
            if !v.is_finite() {
                return Err(network_invalid(
                    "initial opening modal velocity is unrepresentable",
                ));
            }
            open_states.push(ModalAcousticState {
                displacement_m_sqrt_kg: 0.0,
                velocity_m_sqrt_kg_per_s: v,
            });
        }
        open_model
            .restore_states(&open_states)
            .map_err(|source| ModalCouplingError::Component {
                component: opening_component,
                source,
            })?;
        models.push(open_model);

        // Optional interior standing-wave fluid oscillator component.
        if standing_mode_count > 0 {
            let standing_comp = models.len();
            let standing_model = ModalAcousticTimeModel::try_new_with_free_coordinates(
                sample_rate_hz,
                vec![
                    ModalAcousticMode {
                        angular_frequency_rad_s: 0.0,
                        damping_ratio: 0.0,
                        pressure_per_modal_velocity: C64::ZERO,
                    };
                    standing_mode_count
                ],
                opening_budget,
            )
            .map_err(|source| ModalCouplingError::Component {
                component: standing_comp,
                source,
            })?;
            models.push(standing_model);
        }

        // Build exact ModalColumnConnections:
        // 1. Uniform chamber compression spring: K_comp * (a^T q_s + sum_j U_j)^2 / 2.
        let mut links = Vec::with_capacity(1 + m + standing_mode_count);
        let mut comp_col = vec![0.0; total_modes];
        comp_col[..surface_modes].copy_from_slice(&surface_volume_shapes);
        for c in 0..m {
            let mut sum = 0.0;
            for j in 0..m {
                sum += b_open[j * m + c];
            }
            comp_col[surface_modes + c] = sum;
        }
        links.push(ModalColumnConnection {
            column: comp_col,
            stiffness_n_m: compression_stiffness_pa_m3,
            damping_n_s_m: 0.0,
            rest_extension_m: 0.0,
        });

        // 2. Per-opening physical viscous bore resistance dashpots: R_j * Q_j^2.
        for (j, op) in openings.iter().enumerate() {
            if op.bore_resistance_pa_s_m3 > 0.0 {
                let mut col = vec![0.0; total_modes];
                for c in 0..m {
                    col[surface_modes + c] = b_open[j * m + c];
                }
                links.push(ModalColumnConnection {
                    column: col,
                    stiffness_n_m: 0.0,
                    damping_n_s_m: op.bore_resistance_pa_s_m3,
                    rest_extension_m: 0.0,
                });
            }
        }

        // 3. Spatial interior standing modes (zero DC stiffness/resistance, exact
        //    added mass at low omega, passive resonance at omega_r, reciprocal wall work).
        let sqrt_k_comp = det::sqrt(compression_stiffness_pa_m3);
        for (r_idx, mode) in standing_modes.iter().enumerate() {
            if gate.is_requested() {
                return Err(ModalCouplingError::Cancelled);
            }
            if !mode.angular_frequency_rad_s.is_finite()
                || mode.angular_frequency_rad_s <= 0.0
                || !mode.damping_ratio.is_finite()
                || mode.damping_ratio < 0.0
                || mode.opening_traces.len() != m
                || mode.opening_traces.iter().any(|v| !v.is_finite())
            {
                return Err(network_invalid(
                    "standing mode needs positive frequency, nonnegative damping and finite opening traces",
                ));
            }
            if !mode.surface_projections.is_empty()
                && (mode.surface_projections.len() != surface_modes
                    || mode.surface_projections.iter().any(|v| !v.is_finite()))
            {
                return Err(network_invalid(
                    "standing mode surface projections must be empty or match flattened surface modes",
                ));
            }
            let alpha_r = mode.angular_frequency_rad_s / sqrt_k_comp;
            let d_r = 2.0 * mode.damping_ratio * compression_stiffness_pa_m3
                / mode.angular_frequency_rad_s;
            if !alpha_r.is_finite() || alpha_r <= 0.0 || !d_r.is_finite() || d_r < 0.0 {
                return Err(network_invalid(
                    "standing mode realization coefficients are unrepresentable",
                ));
            }
            let mut col = vec![0.0; total_modes];
            if !mode.surface_projections.is_empty() {
                col[..surface_modes].copy_from_slice(&mode.surface_projections);
            }
            for c in 0..m {
                let mut sum = 0.0;
                for j in 0..m {
                    sum += mode.opening_traces[j] * b_open[j * m + c];
                }
                col[surface_modes + c] = sum;
            }
            col[surface_modes + m + r_idx] = -alpha_r;
            links.push(ModalColumnConnection {
                column: col,
                stiffness_n_m: compression_stiffness_pa_m3,
                damping_n_s_m: d_r,
                rest_extension_m: 0.0,
            });
        }

        if links.len() > config.max_connections {
            return Err(network_invalid(
                "multi-opening chamber exceeds declared connection budget",
            ));
        }

        let system = CoupledModalSystem::new_with_columns(models, links, config, gate)?;
        let common_diff_basis = common_difference_basis(m)
            .map_err(|_| network_invalid("common/difference basis construction failed"))?;
        let cavity = Self {
            volume_m3,
            gas,
            openings,
            inertance_kg_m4: inertance,
            b_open,
            helmholtz_flow_share,
            parallel_inertance_kg_m4,
            compression_stiffness_pa_m3,
            common_diff_basis,
            surface_volume_shapes,
            surface_modes,
            opening_component,
            standing_mode_count,
            system,
            external: vec![0.0; total_modes],
            radiation_attached: false,
        };
        cavity.observe()?;
        Ok(cavity)
    }

    /// Attach a passive multiport exterior radiation model whose ports cover the
    /// supplied `surface_modes` followed by ALL `M` openings in physical outward
    /// volume-flow coordinates [m^3/s] (effort = pressure [Pa]).
    ///
    /// Refuses unless every opening declares `EndInertiaOwner::SolvedExterior`
    /// (so outer end inertia is never double-counted with compact end corrections).
    pub fn attach_exterior_radiation(
        mut self,
        model: &RadiationModel,
        surface_ports: &[usize],
        maximum_poles: usize,
        gate: &CancelGate,
    ) -> Result<Self, ModalCouplingError> {
        if gate.is_requested() {
            return Err(ModalCouplingError::Cancelled);
        }
        model
            .validate()
            .map_err(|_| network_invalid("invalid exterior multiport radiation model"))?;
        let m = self.openings.len();
        if self.radiation_attached {
            return Err(network_invalid(
                "exterior radiation model is already attached to this chamber",
            ));
        }
        if self
            .openings
            .iter()
            .any(|op| !matches!(op.outer_end, EndInertiaOwner::SolvedExterior))
        {
            return Err(network_invalid(
                "attaching exterior radiation requires EndInertiaOwner::SolvedExterior on every opening to avoid double-counting outer end inertia",
            ));
        }
        if surface_ports.iter().any(|&idx| idx >= self.surface_modes)
            || surface_ports.len() + m != model.ports
        {
            return Err(network_invalid(
                "exterior radiation port count must equal surface_ports + opening_count",
            ));
        }
        let mut source_modes = Vec::with_capacity(surface_ports.len() + m);
        source_modes.extend_from_slice(surface_ports);
        for c in 0..m {
            source_modes.push(self.surface_modes + c);
        }
        // Pull back opening volume-flow couplings by B_open^T:
        // c_modal[c] = sum_j c_physical[j] * B_open[j, c].
        let mut pulled = model.clone();
        let open_start = surface_ports.len();
        for pole in &mut pulled.poles {
            if gate.is_requested() {
                return Err(ModalCouplingError::Cancelled);
            }
            let phys = pole.coupling[open_start..open_start + m].to_vec();
            for c in 0..m {
                let mut val = 0.0;
                for j in 0..m {
                    val += phys[j] * self.b_open[j * m + c];
                }
                if !val.is_finite() {
                    return Err(network_invalid(
                        "exterior opening pressure/flow pullback overflows",
                    ));
                }
                pole.coupling[open_start + c] = val;
            }
        }
        self.system = self
            .system
            .with_radiation_load(&pulled, &source_modes, maximum_poles, gate)?;
        self.radiation_attached = true;
        Ok(self)
    }

    /// Advance one exact coupled step. `surface_force` supplies generalized modal
    /// forces [N/sqrt(kg)] in flattened surface order; `exterior_opening_pressures_pa`
    /// supplies incident exterior pressures [Pa] (positive acting INWARD, matching
    /// `SharedCavity::step`) on each opening.
    pub fn step(
        &mut self,
        surface_force: &[f64],
        exterior_opening_pressures_pa: &[f64],
        gate: &CancelGate,
    ) -> Result<&CoupledModalFrame, ModalCouplingError> {
        if gate.is_requested() {
            return Err(ModalCouplingError::Cancelled);
        }
        let m = self.openings.len();
        if surface_force.len() != self.surface_modes
            || surface_force.iter().any(|v| !v.is_finite())
            || exterior_opening_pressures_pa.len() != m
            || exterior_opening_pressures_pa.iter().any(|p| !p.is_finite())
        {
            return Err(network_invalid(
                "step requires finite surface forces and one finite exterior pressure per opening",
            ));
        }
        self.external.fill(0.0);
        self.external[..self.surface_modes].copy_from_slice(surface_force);
        // Exact pressure-work pullback: f_open = -B_open^T p_ext (positive pressure acts inward).
        for c in 0..m {
            let mut f_c = 0.0;
            for j in 0..m {
                f_c -= self.b_open[j * m + c] * exterior_opening_pressures_pa[j];
            }
            if !f_c.is_finite() {
                return Err(network_invalid("opening exterior pressure force overflows"));
            }
            self.external[self.surface_modes + c] = f_c;
        }
        self.system.step_under_gate(&self.external, gate)?;
        Ok(self.system.last_frame().expect("step accepted"))
    }

    /// Observe per-opening flows/displacements, common compression, and exact
    /// `L`-orthogonal zero-net-flux circulation state and kinetic storage.
    pub fn observe(&self) -> Result<MultiOpeningObservation, ModalCouplingError> {
        let m = self.openings.len();
        let mut surface_vol = 0.0;
        let mut surface_rate = 0.0;
        let mut flat_idx = 0;
        for comp in &self.system.components()[..self.opening_component] {
            for state in comp.states() {
                let shape = self.surface_volume_shapes[flat_idx];
                surface_vol += shape * state.displacement_m_sqrt_kg;
                surface_rate += shape * state.velocity_m_sqrt_kg_per_s;
                flat_idx += 1;
            }
        }
        let open_states = self.system.components()[self.opening_component].states();
        let mut opening_displacements_m3 = vec![0.0; m];
        let mut opening_flows_m3_s = vec![0.0; m];
        let mut opening_kinetic_energy_j = 0.0;
        for c in 0..m {
            let v_c = open_states[c].velocity_m_sqrt_kg_per_s;
            opening_kinetic_energy_j += 0.5 * v_c * v_c;
        }
        for j in 0..m {
            let mut u_j = 0.0;
            let mut q_j = 0.0;
            for c in 0..m {
                let b = self.b_open[j * m + c];
                u_j += b * open_states[c].displacement_m_sqrt_kg;
                q_j += b * open_states[c].velocity_m_sqrt_kg_per_s;
            }
            opening_displacements_m3[j] = u_j;
            opening_flows_m3_s[j] = q_j;
        }
        let common_displacement_m3: f64 = opening_displacements_m3.iter().sum();
        let common_flow_m3_s: f64 = opening_flows_m3_s.iter().sum();
        let mut difference_flows_m3_s = Vec::with_capacity(m - 1);
        for col in 1..m {
            let mut proj = 0.0;
            for j in 0..m {
                proj += self.common_diff_basis[j * m + col] * opening_flows_m3_s[j];
            }
            difference_flows_m3_s.push(proj);
        }
        let net_volume_change_m3 = surface_vol + common_displacement_m3;
        let uniform_pressure_increment_pa = -self.compression_stiffness_pa_m3 * net_volume_change_m3;
        let compression_energy_j =
            0.5 * self.compression_stiffness_pa_m3 * net_volume_change_m3 * net_volume_change_m3;
        let common_kinetic_energy_j =
            0.5 * self.parallel_inertance_kg_m4 * common_flow_m3_s * common_flow_m3_s;
        // Direct quadratic form 0.5 * Q_circ^T L Q_circ avoids catastrophic cancellation
        // when K_open ≈ K_com in pure Helmholtz motion.
        let mut q_circ = vec![0.0; m];
        for j in 0..m {
            q_circ[j] = opening_flows_m3_s[j] - common_flow_m3_s * self.helmholtz_flow_share[j];
        }
        let mut circulation_kinetic_energy_j = 0.0;
        for i in 0..m {
            let mut lq = 0.0;
            for j in 0..m {
                lq += self.inertance_kg_m4[i * m + j] * q_circ[j];
            }
            circulation_kinetic_energy_j += 0.5 * q_circ[i] * lq;
        }
        let circulation_kinetic_energy_j = circulation_kinetic_energy_j.max(0.0);

        let obs = MultiOpeningObservation {
            opening_displacements_m3,
            opening_flows_m3_s,
            common_displacement_m3,
            common_flow_m3_s,
            difference_flows_m3_s,
            surface_volume_change_m3: surface_vol,
            surface_volume_rate_m3_s: surface_rate,
            net_volume_change_m3,
            uniform_pressure_increment_pa,
            compression_energy_j,
            opening_kinetic_energy_j,
            common_kinetic_energy_j,
            circulation_kinetic_energy_j,
        };
        if [
            obs.common_displacement_m3,
            obs.common_flow_m3_s,
            obs.surface_volume_change_m3,
            obs.surface_volume_rate_m3_s,
            obs.net_volume_change_m3,
            obs.uniform_pressure_increment_pa,
            obs.compression_energy_j,
            obs.opening_kinetic_energy_j,
            obs.common_kinetic_energy_j,
            obs.circulation_kinetic_energy_j,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err(network_invalid("multi-opening observation overflow"));
        }
        Ok(obs)
    }

    /// Rigid-wall multi-opening Helmholtz angular frequency `sqrt((1^T L^{-1} 1) / C)` [rad/s].
    #[must_use]
    pub fn helmholtz_omega_rad_s(&self) -> f64 {
        det::sqrt(self.compression_stiffness_pa_m3 / self.parallel_inertance_kg_m4)
    }

    /// Effective parallel inertance `L_par = (1^T L^{-1} 1)^{-1}` [kg/m^4].
    #[must_use]
    pub const fn parallel_inertance_kg_m4(&self) -> f64 {
        self.parallel_inertance_kg_m4
    }

    /// Row-major `M x M` total opening inertance matrix `L` [kg/m^4].
    #[must_use]
    pub fn inertance_matrix_kg_m4(&self) -> &[f64] {
        &self.inertance_kg_m4
    }

    /// Chamber volume [m^3].
    #[must_use]
    pub const fn volume_m3(&self) -> f64 {
        self.volume_m3
    }

    /// Coherent chamber gas state.
    #[must_use]
    pub const fn gas(&self) -> &GasState {
        &self.gas
    }

    /// Opening declarations in port order.
    #[must_use]
    pub fn openings(&self) -> &[ChamberOpening] {
        &self.openings
    }

    /// Number of retained spatial interior standing modes.
    #[must_use]
    pub const fn standing_mode_count(&self) -> usize {
        self.standing_mode_count
    }

    /// Underlying coupled modal network (read-only).
    #[must_use]
    pub fn network(&self) -> &CoupledModalSystem {
        &self.system
    }
}

/// Frequency-domain harmonic power partition of a composed multi-opening chamber.
#[cfg(feature = "resolved-spatial")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiOpeningPowerAudit {
    /// Total cycle-mean drive power `0.5 * Re(Q^H P_drive)` [W].
    pub input_power_w: f64,
    /// Cycle-mean power absorbed by the `fs-feec` interior `0.5 * Re(Q^H Z_int Q)` [W].
    pub interior_power_w: f64,
    /// Cycle-mean viscous dissipation in the opening bores `0.5 * Re(Q^H Z_bore Q)` [W].
    pub bore_power_w: f64,
    /// Cycle-mean power radiated into the `fs-bem` exterior `0.5 * Re(Q^H Z_ext Q)` [W].
    pub exterior_power_w: f64,
    /// Exact closure residual `input - (interior + bore + exterior)` [W].
    pub closure_residual_w: f64,
}

/// Composed frequency-domain multi-opening impedance row (`exp(-i omega t)`,
/// outward volume flow coordinates [m^3/s], pressures [Pa]) uniting `fs-feec`
/// interior multiports, physical bore series impedance, and `fs-bem` exterior
/// aperture impedance with non-double-counted end inertia.
#[cfg(feature = "resolved-spatial")]
#[derive(Clone, Debug, PartialEq)]
pub struct MultiOpeningImpedanceRow {
    /// Evaluation frequency [Hz].
    pub frequency_hz: f64,
    /// Angular frequency `2 pi f` [rad/s].
    pub omega_rad_s: f64,
    /// Number of coupled openings `M >= 2`.
    pub opening_count: usize,
    /// Verified opening areas [m^2] matching interior FE and exterior BEM ports.
    pub port_areas_m2: Vec<f64>,
    /// Row-major `M x M` interior impedance from `fs-feec`, conjugated to `exp(-i omega t)` [Pa s/m^3].
    pub z_interior_pa_s_m3: Vec<C64>,
    /// Row-major `M x M` local bore resistance & local non-double-counted inertance [Pa s/m^3].
    pub z_bore_pa_s_m3: Vec<C64>,
    /// Row-major `M x M` exterior impedance from `fs-bem` in `exp(-i omega t)` [Pa s/m^3].
    pub z_exterior_pa_s_m3: Vec<C64>,
    /// Row-major `M x M` total series impedance `Z_int + Z_bore + Z_ext` [Pa s/m^3].
    pub z_total_pa_s_m3: Vec<C64>,
    /// Row-major `M x M` total impedance rotated into common (index 0) and difference (1..M) basis.
    pub z_common_difference_pa_s_m3: Vec<C64>,
    /// Measured reciprocity defect `||Z_tot - Z_tot^T||_F / ||Z_tot||_F`.
    pub reciprocity_defect: f64,
}

#[cfg(feature = "resolved-spatial")]
impl MultiOpeningImpedanceRow {
    /// Solve `Z_total * Q = P_drive` for outward volume flows `Q` [m^3/s].
    pub fn solve_flows(
        &self,
        drive_pressures_pa: &[C64],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<C64>, AcousticRealizeError> {
        let m = self.opening_count;
        if drive_pressures_pa.len() != m
            || drive_pressures_pa
                .iter()
                .any(|p| !p.re.is_finite() || !p.im.is_finite())
        {
            return Err(invalid(
                "harmonic flow solve requires one finite complex drive pressure per opening",
            ));
        }
        let lu = lu_complex_with_cancel(&self.z_total_pa_s_m3, m, cancelled)
            .map_err(|_| invalid("multi-opening total impedance matrix is singular or cancelled"))?;
        let mut flows = drive_pressures_pa.to_vec();
        lu.solve(&mut flows);
        if flows.iter().any(|q| !q.re.is_finite() || !q.im.is_finite()) {
            return Err(invalid("multi-opening impedance back-substitution overflowed"));
        }
        Ok(flows)
    }

    /// Audit exact reciprocal cycle-mean power closure for any complex outward flow vector `Q`.
    pub fn power_audit(
        &self,
        outward_flows_m3_s: &[C64],
    ) -> Result<MultiOpeningPowerAudit, AcousticRealizeError> {
        let m = self.opening_count;
        if outward_flows_m3_s.len() != m
            || outward_flows_m3_s
                .iter()
                .any(|q| !q.re.is_finite() || !q.im.is_finite())
        {
            return Err(invalid(
                "power audit requires one finite complex outward flow per opening",
            ));
        }
        let quad_re = |mat: &[C64]| -> f64 {
            let mut sum = 0.0;
            for i in 0..m {
                let mut row_val = C64::ZERO;
                for j in 0..m {
                    row_val = row_val + mat[i * m + j] * outward_flows_m3_s[j];
                }
                sum += (outward_flows_m3_s[i].conj() * row_val).re;
            }
            0.5 * sum
        };
        let input_power_w = quad_re(&self.z_total_pa_s_m3);
        let interior_power_w = quad_re(&self.z_interior_pa_s_m3);
        let bore_power_w = quad_re(&self.z_bore_pa_s_m3);
        let exterior_power_w = quad_re(&self.z_exterior_pa_s_m3);
        let closure_residual_w =
            input_power_w - (interior_power_w + bore_power_w + exterior_power_w);
        Ok(MultiOpeningPowerAudit {
            input_power_w,
            interior_power_w,
            bore_power_w,
            exterior_power_w,
            closure_residual_w,
        })
    }
}

/// Compose an `fs-feec` [`InteriorMultiport`] and an `fs-bem` [`ApertureImpedance`]
/// row across `M >= 2` openings with physical bore impedance and non-double-counted
/// end inertia, preserving exact port areas, signs, and common/difference coordinates.
#[cfg(feature = "resolved-spatial")]
pub fn compose_interior_exterior_impedance(
    interior: &InteriorMultiport,
    exterior: &ApertureImpedance,
    exterior_row: usize,
    openings: &[ChamberOpening],
    gas: &GasState,
    area_relative_tolerance: f64,
    cancelled: &dyn Fn() -> bool,
) -> Result<MultiOpeningImpedanceRow, AcousticRealizeError> {
    let row = exterior
        .rows
        .get(exterior_row)
        .ok_or_else(|| invalid("exterior aperture row index out of range"))?;
    let m = openings.len();
    if m < 2 || interior.port_mode_count() != m || exterior.apertures != m {
        return Err(invalid(
            "interior multiport, exterior aperture impedance, and openings must share the same M >= 2 port count",
        ));
    }
    if !area_relative_tolerance.is_finite() || area_relative_tolerance <= 0.0 {
        return Err(invalid("area matching tolerance must be positive finite"));
    }
    // Verify identical port areas and outward signs across FE interior, BEM exterior, and openings.
    let fe_areas = interior.port_areas_m2();
    for j in 0..m {
        let s = openings[j].area_m2;
        if (fe_areas[j] - s).abs() > area_relative_tolerance * s
            || (exterior.volume_gains[j] - s).abs() > area_relative_tolerance * s
        {
            return Err(invalid(
                "interior FE area, exterior BEM volume gain, and opening area must match in both magnitude and positive outward sign",
            ));
        }
    }
    let z_ext = exterior
        .acoustic(exterior_row)
        .map_err(|_| invalid("exterior aperture acoustic conversion failed"))?;
    let frequency_hz = row.omega / core::f64::consts::TAU;
    compose_resolved_matrices(
        interior,
        &z_ext,
        frequency_hz,
        openings,
        gas,
        area_relative_tolerance,
        cancelled,
    )
}

/// Compose an `fs-feec` [`InteriorMultiport`] with a baffled multi-piston mechanical
/// impedance matrix (e.g. from `fs_bem::helmholtz::aperture::baffled_piston_array_impedance`,
/// `[N s/m]` in `exp(-i omega t)`), dividing by `S_i S_j` to obtain acoustic `[Pa s/m^3]`
/// with exact area/sign consistency and zero double-counted end inertia.
#[cfg(feature = "resolved-spatial")]
pub fn compose_interior_baffled_impedance(
    interior: &InteriorMultiport,
    baffled_mechanical_z_n_s_m: &[C64],
    frequency_hz: f64,
    openings: &[ChamberOpening],
    gas: &GasState,
    area_relative_tolerance: f64,
    cancelled: &dyn Fn() -> bool,
) -> Result<MultiOpeningImpedanceRow, AcousticRealizeError> {
    let m = openings.len();
    if m < 2 || baffled_mechanical_z_n_s_m.len() != m * m {
        return Err(invalid(
            "baffled impedance composition requires M >= 2 openings and an M x M matrix",
        ));
    }
    let mut z_ext = vec![C64::ZERO; m * m];
    for i in 0..m {
        for j in 0..m {
            let scale = 1.0 / (openings[i].area_m2 * openings[j].area_m2);
            z_ext[i * m + j] = baffled_mechanical_z_n_s_m[i * m + j].scale(scale);
        }
    }
    compose_resolved_matrices(
        interior,
        &z_ext,
        frequency_hz,
        openings,
        gas,
        area_relative_tolerance,
        cancelled,
    )
}

#[cfg(feature = "resolved-spatial")]
fn compose_resolved_matrices(
    interior: &InteriorMultiport,
    z_exterior_pa_s_m3: &[C64],
    frequency_hz: f64,
    openings: &[ChamberOpening],
    gas: &GasState,
    area_relative_tolerance: f64,
    cancelled: &dyn Fn() -> bool,
) -> Result<MultiOpeningImpedanceRow, AcousticRealizeError> {
    gas.validate_coherence()
        .map_err(|e| AcousticRealizeError::Ambient(e.to_string()))?;
    let m = openings.len();
    if m < 2 || interior.port_mode_count() != m || z_exterior_pa_s_m3.len() != m * m {
        return Err(invalid(
            "resolved composition requires matching M >= 2 interior, exterior, and opening counts",
        ));
    }
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return Err(invalid("composition frequency must be positive finite"));
    }
    let fe_areas = interior.port_areas_m2();
    for j in 0..m {
        openings[j].validate()?;
        if matches!(openings[j].inner_end, EndInertiaOwner::Compact(_)) {
            return Err(invalid(
                "compact inner end correction cannot be combined with a solved fs-feec interior multiport (would double-count inner end inertia)",
            ));
        }
        if matches!(openings[j].outer_end, EndInertiaOwner::Compact(_)) {
            return Err(invalid(
                "compact outer end correction cannot be combined with a solved fs-bem exterior load (would double-count outer end inertia)",
            ));
        }
        if (fe_areas[j] - openings[j].area_m2).abs()
            > area_relative_tolerance * openings[j].area_m2
        {
            return Err(invalid(
                "interior FE port area disagrees with declared opening area",
            ));
        }
    }
    // Evaluate fs-feec interior impedance (exp(+i omega t), inward flow) and
    // conjugate once to exp(-i omega t) so P_int = -Z_int Q_out matches fs-bem.
    let z_fe_pos = interior
        .impedance(frequency_hz, cancelled)
        .map_err(|_| invalid("fs-feec interior multiport impedance evaluation failed"))?;
    let z_interior_pa_s_m3: Vec<C64> = z_fe_pos.into_iter().map(C64::conj).collect();

    let omega_rad_s = core::f64::consts::TAU * frequency_hz;
    let mut z_bore_pa_s_m3 = vec![C64::ZERO; m * m];
    for (j, op) in openings.iter().enumerate() {
        let l_loc = op.local_inertance_kg_m4(gas)?;
        // Under exp(-i omega t), mass load has negative imaginary part: R - i omega L.
        z_bore_pa_s_m3[j * m + j] = C64::new(op.bore_resistance_pa_s_m3, -omega_rad_s * l_loc);
    }

    let mut z_total_pa_s_m3 = vec![C64::ZERO; m * m];
    for idx in 0..(m * m) {
        z_total_pa_s_m3[idx] =
            z_interior_pa_s_m3[idx] + z_bore_pa_s_m3[idx] + z_exterior_pa_s_m3[idx];
    }

    // Rotate Z_total into orthonormal common (0) + difference (1..m) coordinates: T^T Z_tot T.
    let t = common_difference_basis(m)?;
    let mut z_common_difference_pa_s_m3 = vec![C64::ZERO; m * m];
    for a in 0..m {
        for b in 0..m {
            let mut sum = C64::ZERO;
            for i in 0..m {
                let t_ia = t[i * m + a];
                if t_ia == 0.0 {
                    continue;
                }
                for j in 0..m {
                    let t_jb = t[j * m + b];
                    if t_jb != 0.0 {
                        sum = sum + z_total_pa_s_m3[i * m + j].scale(t_ia * t_jb);
                    }
                }
            }
            z_common_difference_pa_s_m3[a * m + b] = sum;
        }
    }

    // Measure reciprocity defect ||Z - Z^T||_F / ||Z||_F without repairing.
    let mut diff_sq = 0.0;
    let mut norm_sq = 0.0;
    for i in 0..m {
        for j in 0..m {
            let z_ij = z_total_pa_s_m3[i * m + j];
            let z_ji = z_total_pa_s_m3[j * m + i];
            let d = z_ij - z_ji;
            diff_sq += d.re * d.re + d.im * d.im;
            norm_sq += z_ij.re * z_ij.re + z_ij.im * z_ij.im;
        }
    }
    let reciprocity_defect = if norm_sq > 0.0 {
        det::sqrt(diff_sq / norm_sq)
    } else {
        0.0
    };

    Ok(MultiOpeningImpedanceRow {
        frequency_hz,
        omega_rad_s,
        opening_count: m,
        port_areas_m2: openings.iter().map(|o| o.area_m2).collect(),
        z_interior_pa_s_m3,
        z_bore_pa_s_m3,
        z_exterior_pa_s_m3: z_exterior_pa_s_m3.to_vec(),
        z_total_pa_s_m3,
        z_common_difference_pa_s_m3,
        reciprocity_defect,
    })
}

fn validate_positive_circle(radius_m: f64, bore_length_m: f64) -> Result<(), AcousticRealizeError> {
    if !radius_m.is_finite()
        || radius_m <= 0.0
        || !bore_length_m.is_finite()
        || bore_length_m <= 0.0
    {
        return Err(invalid(
            "circular chamber opening requires positive finite radius and bore length",
        ));
    }
    Ok(())
}

fn cholesky_lower(matrix: &[f64], n: usize) -> Result<Vec<f64>, ModalCouplingError> {
    let mut lower = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (matrix[i * n + j] + matrix[j * n + i]);
            for k in 0..j {
                sum -= lower[i * n + k] * lower[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(network_invalid(
                        "multi-opening inertance matrix must be strictly positive definite",
                    ));
                }
                lower[i * n + i] = det::sqrt(sum);
            } else {
                lower[i * n + j] = sum / lower[j * n + j];
            }
        }
    }
    Ok(lower)
}

fn invert_lower(lower: &[f64], n: usize) -> Result<Vec<f64>, ModalCouplingError> {
    let mut inv = vec![0.0; n * n];
    for col in 0..n {
        for row in col..n {
            let mut sum = if row == col { 1.0 } else { 0.0 };
            for k in col..row {
                sum -= lower[row * n + k] * inv[k * n + col];
            }
            let val = sum / lower[row * n + row];
            if !val.is_finite() {
                return Err(network_invalid(
                    "multi-opening inertance Cholesky inverse is unrepresentable",
                ));
            }
            inv[row * n + col] = val;
        }
    }
    Ok(inv)
}
