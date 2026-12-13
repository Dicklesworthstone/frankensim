//! Lubrication ladder (`frankensim-ext-tribo-lubrication-e1ob`, `e3.tribology_lubrication`):
//!
//! 1. **Thermal-viscous `fs-matdb` bridge:** resolves dynamic viscosity `mu(T, p)`,
//!    optional Barus pressure-viscosity `alpha`, and lubricant density `rho` with
//!    full [`fs_matdb::PropertyUsageReceipt`] retention and strict validity enforcement.
//! 2. **1-D Reynolds slider & journal closed-form + finite-volume solvers:**
//!    exact analytical inclined-slider and full-Sommerfeld benchmarks plus a
//!    mass-conserving Elrod–Adams cavitation finite-volume journal solver
//!    (`p >= p_c`, `0 <= theta <= 1`, `(p - p_c)(1 - theta) = 0`) emitting per-cell
//!    and global mass conservation ledgers and explicit starvation/breakdown refusals.
//! 3. **Mixed / boundary load-sharing model card & continuous Stribeck curve:**
//!    smooth `C^1` Tallian-lambda transition across `Boundary -> Mixed -> Hydrodynamic`,
//!    emitting the neutral [`LubricatedInterfaceReceipt`] (traction/state/tangents)
//!    and delegating flash temperature & heat partition directly to `fs-tribo`'s
//!    shared dry-baseline thermal owners so tribo-thermal audits close identically.
//! 4. **Hamrock–Dowson EHL correlations (Appendix-D: NASA-TP-1342):**
//!    point and line film-thickness correlations (`h_min`, `h_cen`) with mandatory
//!    named dimensionless-group validity enforcement (`U`, `G`, `W`, `k`) and explicit
//!    `LubricationAuthority::ValidatedCorrelation` ceiling (never `Verified`).
//! 5. **Gear / bearing surface-damage model cards:**
//!    Blok flash-temperature scuffing, Tallian-lambda micropitting, and ISO 281 /
//!    Lundberg–Palmgren subsurface pitting life cards.

#![forbid(unsafe_code)]

use core::fmt;

use fs_matdb::{
    MatDbError, MaterialAnswer, MaterialCard, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_math::det;
use fs_qty::Dims;

use crate::{
    DissipationStep, FlashTemperatureEstimate, FlashTemperatureInput, HeatPartition,
    InputAuthority, InputProvenance, SurfaceThermalProperties, TriboError,
    flash_temperature_with_provenance, nonnegative_finite, positive_finite,
};

const VISCOSITY_DIMS: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const INV_PRESSURE_DIMS: Dims = Dims([1, -1, 2, 0, 0, 0]);
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);

/// Maximum cell count for 1-D finite-volume Reynolds slider/journal solves.
pub const MAX_REYNOLDS_1D_CELLS: usize = 2_048;

/// Authority level of a lubrication calculation or correlation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LubricationAuthority {
    /// Closed-form or discrete PDE solution with verified balance residuals (not a continuum bound).
    DiscretePhysicsEstimate,
    /// Regime-bounded empirical/semi-analytic correlation (e.g. NASA-TP-1342 Hamrock–Dowson).
    ValidatedCorrelation,
    /// Engineering life/damage screening model card (scuffing, micropitting, pitting).
    EstimatedModelCard,
}

/// Active physical lubrication regime classified by film thickness, Tallian lambda, and cavitation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LubricationRegime {
    /// Load carried predominantly by solid asperities (`lambda <= lambda_boundary`).
    Boundary,
    /// Load shared continuously between solid asperities and hydrodynamic film.
    Mixed,
    /// Full fluid film separation (`lambda >= lambda_hydrodynamic`) without elastic flattening.
    Hydrodynamic,
    /// High-pressure elastohydrodynamic film (Hamrock–Dowson regime).
    Elastohydrodynamic,
    /// Mass-conserving cavitating or partially starved fluid film (`min_theta < 1`).
    StarvedCavitation,
}

/// Typed refusal surface for lubricated contact, Reynolds films, cavitation, EHL, and damage cards.
#[derive(Debug, Clone, PartialEq)]
pub enum LubricationError {
    /// Underlying `fs-matdb` lookup refusal (extrapolation, missing claim, ambiguity).
    MatDb(MatDbError),
    /// Underlying `fs-tribo` dry-baseline thermal or validation refusal.
    Tribo(TriboError),
    /// Invalid, non-finite, or out-of-range geometric/physical parameter.
    InvalidInput(&'static str),
    /// Queried lubricant property had mismatched SI dimensions.
    InvalidPropertyDims {
        /// Property name.
        property: &'static str,
        /// Expected coherent SI dimensions.
        expected: Dims,
        /// Dimensions present on card.
        found: Dims,
    },
    /// Film collapsed below minimum admissible gap or ruptured due to supply starvation.
    StarvationOrBreakdown {
        /// Diagnostic reason code.
        reason: &'static str,
        /// Observed minimum gap [m] or supply pressure/fraction.
        observed: f64,
        /// Admissible threshold.
        threshold: f64,
    },
    /// Elrod–Adams active-set cavitation solver exhausted iterations before closing mass balance.
    CavitationNonconvergence {
        /// Iterations executed.
        iterations: usize,
        /// Maximum per-cell steady mass-flux residual [kg/s].
        max_mass_defect_kg_s: f64,
    },
    /// A dimensionless EHL group fell outside the correlation's calibrated validity domain.
    DimensionlessGroupOutOfRange {
        /// Named dimensionless group (`"U"`, `"G"`, `"W"`, or `"k"`).
        group: &'static str,
        /// Computed dimensionless value.
        observed: f64,
        /// Calibrated inclusive interval `[min, max]`.
        allowed_range: [f64; 2],
    },
    /// Pressure exceeded the Barus viscosity envelope or linear incompressibility ceiling.
    PressureEnvelopeExceeded {
        /// Observed peak pressure [Pa].
        observed_pa: f64,
        /// Maximum admitted pressure [Pa].
        maximum_pa: f64,
    },
    /// Cooperative cancellation was observed before completion; zero partial state published.
    Cancelled,
}

impl fmt::Display for LubricationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lubrication error: {self:?}")
    }
}

impl std::error::Error for LubricationError {}

impl From<MatDbError> for LubricationError {
    fn from(value: MatDbError) -> Self {
        Self::MatDb(value)
    }
}

impl From<TriboError> for LubricationError {
    fn from(value: TriboError) -> Self {
        Self::Tribo(value)
    }
}

/// Source-bound lubricant rheological properties resolved from an immutable `fs-matdb::MaterialCard`.
#[derive(Debug, Clone)]
pub struct ResolvedLubricantState {
    /// Dynamic viscosity at the queried temperature/reference pressure [Pa s].
    pub dynamic_viscosity_pa_s: f64,
    /// Optional Barus pressure-viscosity coefficient `alpha` [1/Pa].
    pub pressure_viscosity_alpha_per_pa: Option<f64>,
    /// Optional liquid density `rho` [kg/m^3].
    pub density_kg_m3: Option<f64>,
    /// Reference pressure [Pa] at which `dynamic_viscosity_pa_s` was queried.
    pub reference_pressure_pa: f64,
    /// Maximum pressure [Pa] admitted for Barus exponential evaluation.
    pub max_admitted_pressure_pa: f64,
    /// Complete `fs-matdb` provenance/query answer for dynamic viscosity.
    pub viscosity_answer: MaterialAnswer,
    /// Complete `fs-matdb` provenance/query answer for Barus `alpha` (if present).
    pub alpha_answer: Option<MaterialAnswer>,
    /// Complete `fs-matdb` provenance/query answer for density (if present).
    pub density_answer: Option<MaterialAnswer>,
    /// True when the viscosity claim carries explicit non-`Unstated` uncertainty and observations.
    pub validated_viscosity_claim: bool,
}

impl ResolvedLubricantState {
    /// Resolve lubricant dynamic viscosity (mandatory) and optional Barus `alpha` + density
    /// from an immutable `fs-matdb::MaterialCard` at `query` (`T`, `p`).
    pub fn from_matdb(
        card: &MaterialCard,
        query: &QueryPoint,
        policy: SelectionPolicy,
        reference_pressure_pa: f64,
        max_admitted_pressure_pa: f64,
    ) -> Result<Self, LubricationError> {
        nonnegative_finite(reference_pressure_pa, "reference_pressure_pa")?;
        positive_finite(max_admitted_pressure_pa, "max_admitted_pressure_pa")?;
        if max_admitted_pressure_pa < reference_pressure_pa {
            return Err(LubricationError::InvalidInput(
                "max_admitted_pressure_pa must be >= reference_pressure_pa",
            ));
        }
        let claims = card.claims();
        let viscosity_answer = claims.query("dynamic_viscosity", query, policy)?;
        if viscosity_answer.evidence.value.dims != VISCOSITY_DIMS {
            return Err(LubricationError::InvalidPropertyDims {
                property: "dynamic_viscosity",
                expected: VISCOSITY_DIMS,
                found: viscosity_answer.evidence.value.dims,
            });
        }
        let dyn_visc = viscosity_answer.evidence.value.value;
        positive_finite(dyn_visc, "dynamic_viscosity")?;
        let validated_viscosity_claim = viscosity_answer.receipt.observation_backed
            && !matches!(
                viscosity_answer.evidence.value.uncertainty,
                UncertaintyModel::Unstated
            );

        let alpha_answer = if claims
            .registered_quantity("pressure_viscosity_coefficient")
            .is_some()
        {
            let ans = claims.query("pressure_viscosity_coefficient", query, policy)?;
            if ans.evidence.value.dims != INV_PRESSURE_DIMS {
                return Err(LubricationError::InvalidPropertyDims {
                    property: "pressure_viscosity_coefficient",
                    expected: INV_PRESSURE_DIMS,
                    found: ans.evidence.value.dims,
                });
            }
            nonnegative_finite(ans.evidence.value.value, "pressure_viscosity_coefficient")?;
            Some(ans)
        } else {
            None
        };

        let density_answer = if claims.registered_quantity("density").is_some() {
            let ans = claims.query("density", query, policy)?;
            if ans.evidence.value.dims != DENSITY_DIMS {
                return Err(LubricationError::InvalidPropertyDims {
                    property: "density",
                    expected: DENSITY_DIMS,
                    found: ans.evidence.value.dims,
                });
            }
            positive_finite(ans.evidence.value.value, "density")?;
            Some(ans)
        } else {
            None
        };

        Ok(Self {
            dynamic_viscosity_pa_s: dyn_visc,
            pressure_viscosity_alpha_per_pa: alpha_answer
                .as_ref()
                .map(|a| a.evidence.value.value),
            density_kg_m3: density_answer.as_ref().map(|a| a.evidence.value.value),
            reference_pressure_pa,
            max_admitted_pressure_pa,
            viscosity_answer,
            alpha_answer,
            density_answer,
            validated_viscosity_claim,
        })
    }

    /// Evaluate pressure-corrected Barus viscosity `mu(p) = mu_0 * exp(alpha * (p - p_ref))`
    /// strictly inside `[0, max_admitted_pressure_pa]`.
    pub fn viscosity_at_pressure_pa(&self, pressure_pa: f64) -> Result<f64, LubricationError> {
        if !pressure_pa.is_finite() || pressure_pa < 0.0 {
            return Err(LubricationError::InvalidInput(
                "pressure_pa must be finite and non-negative",
            ));
        }
        if pressure_pa > self.max_admitted_pressure_pa {
            return Err(LubricationError::PressureEnvelopeExceeded {
                observed_pa: pressure_pa,
                maximum_pa: self.max_admitted_pressure_pa,
            });
        }
        let alpha = self.pressure_viscosity_alpha_per_pa.unwrap_or(0.0);
        if alpha == 0.0 {
            return Ok(self.dynamic_viscosity_pa_s);
        }
        let exponent = alpha * (pressure_pa - self.reference_pressure_pa);
        if !exponent.is_finite() || exponent > 30.0 {
            return Err(LubricationError::PressureEnvelopeExceeded {
                observed_pa: pressure_pa,
                maximum_pa: self.max_admitted_pressure_pa,
            });
        }
        let mu = self.dynamic_viscosity_pa_s * det::exp(exponent);
        positive_finite(mu, "barus_dynamic_viscosity")?;
        Ok(mu)
    }
}

/// Geometry and operating inputs for a 1-D inclined plane slider bearing (`h_1 > h_2 > 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliderBearingSpec {
    /// Bearing length in sliding direction `L` [m].
    pub length_m: f64,
    /// Bearing width perpendicular to sliding `B` [m].
    pub width_m: f64,
    /// Inlet film thickness `h_1` [m].
    pub inlet_gap_m: f64,
    /// Outlet film thickness `h_2` [m] (`< inlet_gap_m`).
    pub outlet_gap_m: f64,
    /// Sliding speed `U` [m/s] (`> 0`).
    pub sliding_speed_m_s: f64,
    /// Dynamic viscosity `mu` [Pa s] (`> 0`).
    pub viscosity_pa_s: f64,
    /// Ambient boundary gauge pressure at inlet and outlet [Pa].
    pub ambient_pressure_pa: f64,
    /// Minimum admissible film thickness below which film breakdown refuses [m].
    pub minimum_admissible_gap_m: f64,
}

impl SliderBearingSpec {
    /// Validate geometry, physical signs, and minimum gap clearance.
    pub fn validate(&self) -> Result<(), LubricationError> {
        positive_finite(self.length_m, "length_m")?;
        positive_finite(self.width_m, "width_m")?;
        positive_finite(self.inlet_gap_m, "inlet_gap_m")?;
        positive_finite(self.outlet_gap_m, "outlet_gap_m")?;
        positive_finite(self.sliding_speed_m_s, "sliding_speed_m_s")?;
        positive_finite(self.viscosity_pa_s, "viscosity_pa_s")?;
        nonnegative_finite(self.ambient_pressure_pa, "ambient_pressure_pa")?;
        positive_finite(self.minimum_admissible_gap_m, "minimum_admissible_gap_m")?;
        if self.inlet_gap_m <= self.outlet_gap_m {
            return Err(LubricationError::InvalidInput(
                "converging slider requires inlet_gap_m > outlet_gap_m",
            ));
        }
        if self.outlet_gap_m < self.minimum_admissible_gap_m {
            return Err(LubricationError::StarvationOrBreakdown {
                reason: "slider_outlet_gap_below_minimum_admissible",
                observed: self.outlet_gap_m,
                threshold: self.minimum_admissible_gap_m,
            });
        }
        Ok(())
    }

    /// Film thickness `h(x)` at position `x in [0, L]` [m].
    #[must_use]
    pub fn gap_at_m(&self, x_m: f64) -> f64 {
        self.inlet_gap_m - (self.inlet_gap_m - self.outlet_gap_m) * (x_m / self.length_m)
    }
}

/// Exact analytical 1-D inclined-slider Reynolds solution (G1 oracle).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliderBearingClosedForm {
    /// Exact hydrodynamic load capacity `W` [N].
    pub load_n: f64,
    /// Exact moving-runner friction force `F` [N].
    pub friction_force_n: f64,
    /// Exact volumetric throughput `Q` [m^3/s].
    pub volume_flow_m3_s: f64,
    /// Exact peak gauge pressure `p_max - p_amb` [Pa].
    pub peak_gauge_pressure_pa: f64,
    /// Axial coordinate `x_max` of peak pressure [m].
    pub peak_pressure_x_m: f64,
    /// Exact viscous dissipation power `P = F * U` [W].
    pub viscous_power_w: f64,
}

/// Evaluate exact analytical 1-D incompressible inclined-slider Reynolds closed forms.
pub fn solve_slider_closed_form(
    spec: SliderBearingSpec,
) -> Result<SliderBearingClosedForm, LubricationError> {
    spec.validate()?;
    let h1 = spec.inlet_gap_m;
    let h2 = spec.outlet_gap_m;
    let dh = h1 - h2;
    let mu = spec.viscosity_pa_s;
    let u = spec.sliding_speed_m_s;
    let l = spec.length_m;
    let b = spec.width_m;
    let ratio = h1 / h2;
    let ln_r = det::ln(ratio);

    let load_n = (6.0 * mu * u * b * l * l / (dh * dh)) * (ln_r - 2.0 * dh / (h1 + h2));
    // Moving runner wall shear tau_x(z=0) = mu*U/h + (h/2)*dp/dx => integral gives exact factor:
    let friction_force_n =
        (mu * u * b * l / dh) * (4.0 * ln_r - 6.0 * dh / (h1 + h2));
    let volume_flow_m3_s = u * b * h1 * h2 / (h1 + h2);
    // Peak pressure occurs at h_m = 2 h1 h2 / (h1 + h2).
    let h_m = 2.0 * h1 * h2 / (h1 + h2);
    let x_m = l * (h1 - h_m) / dh;
    let k = dh / h2;
    let peak_gauge_pressure_pa =
        (6.0 * mu * u * l / (h2 * h2)) * (k / (4.0 * (1.0 + k) * (2.0 + k)));
    let viscous_power_w = friction_force_n * u;

    Ok(SliderBearingClosedForm {
        load_n,
        friction_force_n,
        volume_flow_m3_s,
        peak_gauge_pressure_pa,
        peak_pressure_x_m: x_m,
        viscous_power_w,
    })
}

/// Exact gauge pressure `p(x) - p_amb` [Pa] of the 1-D inclined plane slider at `x in [0, L]`.
pub fn slider_closed_form_pressure_pa(
    spec: SliderBearingSpec,
    x_m: f64,
) -> Result<f64, LubricationError> {
    spec.validate()?;
    if !x_m.is_finite() || x_m < 0.0 || x_m > spec.length_m {
        return Err(LubricationError::InvalidInput("x_m must lie in [0, length_m]"));
    }
    let h = spec.gap_at_m(x_m);
    let h1 = spec.inlet_gap_m;
    let h2 = spec.outlet_gap_m;
    let h_m = 2.0 * h1 * h2 / (h1 + h2);
    let p_gauge = 6.0 * spec.viscosity_pa_s * spec.sliding_speed_m_s * spec.length_m
        / (h1 - h2)
        * ((1.0 / h) - 0.5 * h_m / (h * h) - (1.0 / h1) + 0.5 * h_m / (h1 * h1));
    Ok(spec.ambient_pressure_pa + p_gauge)
}

/// Finite-volume 1-D Reynolds slider solution with cell-level flux conservation receipts.
#[derive(Debug, Clone, PartialEq)]
pub struct SliderBearingFvSolution {
    /// Cell-center x coordinates [m].
    pub x_m: Vec<f64>,
    /// Cell-center absolute pressures [Pa].
    pub pressure_pa: Vec<f64>,
    /// Integrated normal load [N].
    pub load_n: f64,
    /// Integrated moving-runner friction force [N].
    pub friction_force_n: f64,
    /// Discrete inlet volumetric flow rate [m^3/s].
    pub volume_flow_m3_s: f64,
    /// Maximum per-cell volumetric flux balance residual [m^3/s].
    pub max_cell_flux_defect_m3_s: f64,
    /// Viscous dissipation power [W].
    pub viscous_power_w: f64,
    /// Authority tag (`DiscretePhysicsEstimate`).
    pub authority: LubricationAuthority,
}

/// Solve the 1-D incompressible Reynolds equation on `n_cells` uniform finite volumes via
/// exact Thomas tridiagonal elimination (`d/dx (h^3/(12 mu) dp/dx) = (U/2) dh/dx`).
pub fn solve_slider_fv(
    spec: SliderBearingSpec,
    n_cells: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SliderBearingFvSolution, LubricationError> {
    if cancelled() {
        return Err(LubricationError::Cancelled);
    }
    spec.validate()?;
    if n_cells < 4 || n_cells > MAX_REYNOLDS_1D_CELLS {
        return Err(LubricationError::InvalidInput(
            "n_cells must lie in 4..=MAX_REYNOLDS_1D_CELLS",
        ));
    }
    let dx = spec.length_m / n_cells as f64;
    let mut x_m = Vec::with_capacity(n_cells);
    for i in 0..n_cells {
        x_m.push((i as f64 + 0.5) * dx);
    }
    // Face conductances C_f = h_f^3 / (12 * mu * dist_f), with boundary faces at half-cell distance dx/2.
    let mut cond = Vec::with_capacity(n_cells + 1);
    let mut h_face = Vec::with_capacity(n_cells + 1);
    for f in 0..=n_cells {
        let xf = f as f64 * dx;
        let hf = spec.gap_at_m(xf);
        let dist = if f == 0 || f == n_cells { 0.5 * dx } else { dx };
        h_face.push(hf);
        cond.push(hf * hf * hf / (12.0 * spec.viscosity_pa_s * dist));
    }

    // Assemble symmetric positive-definite tridiagonal system for gauge pressure pg = p - p_amb:
    // -(C_{i+1/2} (pg_{i+1} - pg_i) - C_{i-1/2} (pg_i - pg_{i-1})) = (U/2) * (h_{i-1/2} - h_{i+1/2})
    // => (C_{i-1/2} + C_{i+1/2}) pg_i - C_{i-1/2} pg_{i-1} - C_{i+1/2} pg_{i+1} = (U/2) * (h_{i-1/2} - h_{i+1/2})
    let mut lower = vec![0.0_f64; n_cells];
    let mut diag = vec![0.0_f64; n_cells];
    let mut upper = vec![0.0_f64; n_cells];
    let mut rhs = vec![0.0_f64; n_cells];
    for i in 0..n_cells {
        if cancelled() {
            return Err(LubricationError::Cancelled);
        }
        diag[i] = cond[i] + cond[i + 1];
        if i > 0 {
            lower[i] = -cond[i];
        }
        if i + 1 < n_cells {
            upper[i] = -cond[i + 1];
        }
        rhs[i] = 0.5 * spec.sliding_speed_m_s * (h_face[i] - h_face[i + 1]);
    }

    // Exact Thomas algorithm (strictly diagonally dominant SPD tridiagonal).
    for i in 1..n_cells {
        let m = lower[i] / diag[i - 1];
        diag[i] -= m * upper[i - 1];
        rhs[i] -= m * rhs[i - 1];
    }
    let mut pg = vec![0.0_f64; n_cells];
    pg[n_cells - 1] = rhs[n_cells - 1] / diag[n_cells - 1];
    for i in (0..n_cells - 1).rev() {
        pg[i] = (rhs[i] - upper[i] * pg[i + 1]) / diag[i];
    }

    // Verify per-cell volume-flux conservation q_{i+1/2} - q_{i-1/2} == 0 independently!
    let mut face_q = Vec::with_capacity(n_cells + 1);
    for f in 0..=n_cells {
        let p_left = if f == 0 { 0.0 } else { pg[f - 1] };
        let p_right = if f == n_cells { 0.0 } else { pg[f] };
        let q = spec.width_m
            * (0.5 * spec.sliding_speed_m_s * h_face[f] - cond[f] * (p_right - p_left));
        face_q.push(q);
    }
    let mut max_defect = 0.0_f64;
    for i in 0..n_cells {
        max_defect = max_defect.max((face_q[i + 1] - face_q[i]).abs());
    }

    let mut load_n = 0.0_f64;
    let mut friction_n = 0.0_f64;
    let mut pressure_pa = Vec::with_capacity(n_cells);
    for i in 0..n_cells {
        let p_abs = spec.ambient_pressure_pa + pg[i];
        pressure_pa.push(p_abs);
        load_n += pg[i] * dx * spec.width_m;
        let hc = spec.gap_at_m(x_m[i]);
        let p_left = if i == 0 { 0.0 } else { 0.5 * (pg[i - 1] + pg[i]) };
        let p_right = if i + 1 == n_cells {
            0.0
        } else {
            0.5 * (pg[i] + pg[i + 1])
        };
        let dp_dx = (p_right - p_left) / dx;
        let tau = spec.viscosity_pa_s * spec.sliding_speed_m_s / hc + 0.5 * hc * dp_dx;
        friction_n += tau * dx * spec.width_m;
    }

    Ok(SliderBearingFvSolution {
        x_m,
        pressure_pa,
        load_n,
        friction_force_n: friction_n,
        volume_flow_m3_s: face_q[0],
        max_cell_flux_defect_m3_s: max_defect,
        viscous_power_w: friction_n * spec.sliding_speed_m_s,
        authority: LubricationAuthority::DiscretePhysicsEstimate,
    })
}

/// Geometry and operating conditions for a 1-D circumferential hydrodynamic journal bearing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JournalBearingSpec {
    /// Journal radius `R` [m].
    pub radius_m: f64,
    /// Axial bearing length `L` [m].
    pub length_m: f64,
    /// Radial clearance `c` [m].
    pub radial_clearance_m: f64,
    /// Eccentricity ratio `epsilon in [0, 1)`.
    pub eccentricity_ratio: f64,
    /// Journal angular speed `omega` [rad/s] (`> 0`).
    pub angular_speed_rad_s: f64,
    /// Lubricant dynamic viscosity at reference/cavitation pressure `mu` [Pa s].
    pub viscosity_pa_s: f64,
    /// Lubricant liquid density `rho` [kg/m^3].
    pub density_kg_m3: f64,
    /// Absolute supply-groove pressure at `theta = 0` [Pa].
    pub supply_pressure_pa: f64,
    /// Absolute cavitation rupture/reformation pressure `p_c` [Pa].
    pub cavitation_pressure_pa: f64,
    /// Supply-groove incoming liquid fraction `theta_supply in (0, 1]` (1.0 when pressurized).
    pub supply_liquid_fraction: f64,
    /// Minimum admissible film thickness below which breakdown refuses [m].
    pub minimum_admissible_gap_m: f64,
}

impl JournalBearingSpec {
    /// Validate physical dimensions, eccentricity, cavitation bounds, and minimum film gap.
    pub fn validate(&self) -> Result<(), LubricationError> {
        positive_finite(self.radius_m, "radius_m")?;
        positive_finite(self.length_m, "length_m")?;
        positive_finite(self.radial_clearance_m, "radial_clearance_m")?;
        nonnegative_finite(self.eccentricity_ratio, "eccentricity_ratio")?;
        if self.eccentricity_ratio >= 1.0 {
            return Err(LubricationError::StarvationOrBreakdown {
                reason: "journal_eccentricity_contact_collapse",
                observed: self.eccentricity_ratio,
                threshold: 1.0,
            });
        }
        positive_finite(self.angular_speed_rad_s, "angular_speed_rad_s")?;
        positive_finite(self.viscosity_pa_s, "viscosity_pa_s")?;
        positive_finite(self.density_kg_m3, "density_kg_m3")?;
        nonnegative_finite(self.supply_pressure_pa, "supply_pressure_pa")?;
        nonnegative_finite(self.cavitation_pressure_pa, "cavitation_pressure_pa")?;
        positive_finite(self.minimum_admissible_gap_m, "minimum_admissible_gap_m")?;
        if !self.supply_liquid_fraction.is_finite()
            || self.supply_liquid_fraction <= 0.0
            || self.supply_liquid_fraction > 1.0
        {
            return Err(LubricationError::InvalidInput(
                "supply_liquid_fraction must lie in (0, 1]",
            ));
        }
        if self.supply_pressure_pa < self.cavitation_pressure_pa {
            return Err(LubricationError::StarvationOrBreakdown {
                reason: "supply_pressure_below_cavitation_pressure",
                observed: self.supply_pressure_pa,
                threshold: self.cavitation_pressure_pa,
            });
        }
        if self.supply_pressure_pa > self.cavitation_pressure_pa
            && (self.supply_liquid_fraction - 1.0).abs() > 1.0e-12
        {
            return Err(LubricationError::InvalidInput(
                "pressurized supply groove above p_c must be fully flooded (theta = 1)",
            ));
        }
        let h_min = self.radial_clearance_m * (1.0 - self.eccentricity_ratio);
        if h_min < self.minimum_admissible_gap_m {
            return Err(LubricationError::StarvationOrBreakdown {
                reason: "journal_minimum_film_below_admissible_gap",
                observed: h_min,
                threshold: self.minimum_admissible_gap_m,
            });
        }
        Ok(())
    }

    /// Surface sliding velocity `U = R * omega` [m/s].
    #[must_use]
    pub fn surface_speed_m_s(&self) -> f64 {
        self.radius_m * self.angular_speed_rad_s
    }

    /// Local film thickness `h(phi) = c * (1 + epsilon * cos(phi))` [m].
    #[must_use]
    pub fn gap_at_angle_m(&self, phi_rad: f64) -> f64 {
        self.radial_clearance_m * (1.0 + self.eccentricity_ratio * det::cos(phi_rad))
    }
}

/// Exact analytical Full-Sommerfeld (`2*pi` non-cavitating) long-bearing solution (G1 oracle).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FullSommerfeldClosedForm {
    /// Exact hydrodynamic normal load `W` (purely perpendicular to line of centers) [N].
    pub load_n: f64,
    /// Exact attitude angle (`pi / 2` for full Sommerfeld) [rad].
    pub attitude_angle_rad: f64,
    /// Exact journal friction torque `T` [N m].
    pub friction_torque_nm: f64,
    /// Exact viscous power dissipation `P = T * omega` [W].
    pub viscous_power_w: f64,
    /// Minimum gauge pressure drop relative to `p(0)` [Pa].
    pub min_relative_pressure_pa: f64,
}

/// Evaluate exact analytical Full-Sommerfeld (`2*pi` unruptured) long journal bearing closed forms.
pub fn solve_journal_full_sommerfeld_closed_form(
    spec: JournalBearingSpec,
) -> Result<FullSommerfeldClosedForm, LubricationError> {
    spec.validate()?;
    let r = spec.radius_m;
    let l = spec.length_m;
    let c = spec.radial_clearance_m;
    let e = spec.eccentricity_ratio;
    let mu = spec.viscosity_pa_s;
    let omega = spec.angular_speed_rad_s;
    let one_m_e2 = 1.0 - e * e;
    let sqrt_one_m_e2 = det::sqrt(one_m_e2);

    // Exact Sommerfeld (1904) long-bearing load:
    // W = 12 * pi * mu * omega * L * R^3 / c^2 * e / ((2 + e^2) * sqrt(1 - e^2))
    let load_n = 12.0 * core::f64::consts::PI * mu * omega * l * r * r * r / (c * c)
        * (e / ((2.0 + e * e) * sqrt_one_m_e2));
    // Exact Sommerfeld (1904) journal friction torque:
    // T = 2 * pi * mu * omega * L * R^3 / c * 2 * (1 + 2 e^2) / ((2 + e^2) * sqrt(1 - e^2))
    let friction_torque_nm = 2.0 * core::f64::consts::PI * mu * omega * l * r * r * r / c
        * (2.0 * (1.0 + 2.0 * e * e) / ((2.0 + e * e) * sqrt_one_m_e2));
    // Exact pressure extrema occur at cos(phi_ext) = -3*e / (2 + e^2):
    let cos_ext = -3.0 * e / (2.0 + e * e);
    let sin_ext = det::sqrt((1.0 - cos_ext * cos_ext).max(0.0));
    let p_amp = 6.0 * mu * omega * (r / c) * (r / c) * e * sin_ext * (2.0 + e * cos_ext)
        / ((2.0 + e * e) * (1.0 + e * cos_ext).powi(2));

    Ok(FullSommerfeldClosedForm {
        load_n,
        attitude_angle_rad: 0.5 * core::f64::consts::PI,
        friction_torque_nm,
        viscous_power_w: friction_torque_nm * omega,
        min_relative_pressure_pa: -p_amp,
    })
}

/// Numerical controls for the periodic Elrod–Adams mass-conserving journal solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JournalCavitationControls {
    /// Number of circumferential finite-volume cells (`8..=MAX_REYNOLDS_1D_CELLS`).
    pub n_cells: usize,
    /// Maximum projected Gauss-Seidel / active-set sweeps.
    pub max_iterations: usize,
    /// Maximum allowed per-cell steady mass-flux imbalance [kg/s].
    pub mass_flux_tolerance_kg_s: f64,
    /// Minimum admissible mean liquid fill fraction before declaring starvation breakdown.
    pub minimum_mean_fill_fraction: f64,
}

impl Default for JournalCavitationControls {
    fn default() -> Self {
        Self {
            n_cells: 96,
            max_iterations: 40_000,
            mass_flux_tolerance_kg_s: 1.0e-10,
            minimum_mean_fill_fraction: 0.15,
        }
    }
}

/// Complete Elrod–Adams mass-conserving 1-D journal bearing solution and mass-balance receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct JournalBearingSolution {
    /// Cell-center circumferential angles `phi_i in [0, 2*pi)` [rad].
    pub angles_rad: Vec<f64>,
    /// Cell-center film thicknesses `h_i` [m].
    pub film_thickness_m: Vec<f64>,
    /// Cell-center absolute pressures `p_i >= p_c` [Pa].
    pub pressure_pa: Vec<f64>,
    /// Cell-center Elrod–Adams liquid fill fractions `theta_i in [0, 1]`.
    pub liquid_fraction: Vec<f64>,
    /// Net radial load component `W_r` along line of centers (`-cos(phi)`) [N].
    pub radial_load_n: f64,
    /// Net tangential load component `W_t` perpendicular to line of centers (`sin(phi)`) [N].
    pub tangential_load_n: f64,
    /// Total hydrodynamic load magnitude `hypot(W_r, W_t)` [N].
    pub total_load_n: f64,
    /// Attitude angle `atan2(W_t, W_r)` [rad].
    pub attitude_angle_rad: f64,
    /// Moving-journal friction torque `T` [N m].
    pub friction_torque_nm: f64,
    /// Viscous power dissipation `P = T * omega` [W].
    pub viscous_power_w: f64,
    /// Minimum film thickness `c * (1 - epsilon)` [m].
    pub minimum_film_thickness_m: f64,
    /// Peak absolute pressure [Pa].
    pub peak_pressure_pa: f64,
    /// Steady circumferential mass flow rate across the active film [kg/s].
    pub circumferential_mass_flow_kg_s: f64,
    /// Maximum per-cell steady mass-flux residual `|m_{i+1/2} - m_{i-1/2}|` [kg/s]
    /// over all non-supply cells (exact Elrod–Adams mass conservation ledger!).
    pub max_cell_mass_defect_kg_s: f64,
    /// Maximum complementarity violation `max_i |(p_i - p_c) * (1 - theta_i)|` [Pa].
    pub max_complementarity_defect_pa: f64,
    /// Number of cells in the cavitated zone (`theta_i < 1 - 1e-9`).
    pub cavitated_cell_count: usize,
    /// First angle where cavitation begins (`None` if fully flooded `2*pi` Sommerfeld).
    pub rupture_angle_rad: Option<f64>,
    /// Angle where film reforms to full liquid (`None` if no cavitation).
    pub reformation_angle_rad: Option<f64>,
    /// Minimum liquid fraction across all cells.
    pub min_liquid_fraction: f64,
    /// Active lubrication regime (`Hydrodynamic` if fully flooded, `StarvedCavitation` if cavitated).
    pub regime: LubricationRegime,
    /// Solver iterations executed.
    pub iterations: usize,
    /// Authority tag (`DiscretePhysicsEstimate`).
    pub authority: LubricationAuthority,
}

/// Solve the steady 1-D periodic Elrod–Adams mass-conserving journal bearing equations:
///
/// ```text
/// d/dx ( -rho * h^3 / (12 * mu) * dp/dx + (U / 2) * rho * h * theta ) = 0
/// p >= p_c,   0 <= theta <= 1,   (p - p_c) * (1 - theta) = 0
/// ```
/// with a supply groove pinned at cell `0` (`phi = 0`, `p_0 = p_supply`, `theta_0 = theta_supply`).
/// Enforces exact per-cell mass conservation across the cavitation rupture AND reformation fronts!
pub fn solve_journal_elrod_adams(
    spec: JournalBearingSpec,
    controls: JournalCavitationControls,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<JournalBearingSolution, LubricationError> {
    if cancelled() {
        return Err(LubricationError::Cancelled);
    }
    spec.validate()?;
    if controls.n_cells < 8
        || controls.n_cells > MAX_REYNOLDS_1D_CELLS
        || controls.max_iterations == 0
        || !controls.mass_flux_tolerance_kg_s.is_finite()
        || controls.mass_flux_tolerance_kg_s <= 0.0
        || !controls.minimum_mean_fill_fraction.is_finite()
        || !(0.0..=1.0).contains(&controls.minimum_mean_fill_fraction)
    {
        return Err(LubricationError::InvalidInput(
            "invalid JournalCavitationControls",
        ));
    }

    let n = controls.n_cells;
    let dphi = 2.0 * core::f64::consts::PI / n as f64;
    let dx = spec.radius_m * dphi;
    let u = spec.surface_speed_m_s();
    let rho = spec.density_kg_m3;
    let l = spec.length_m;
    let mu = spec.viscosity_pa_s;
    let pc = spec.cavitation_pressure_pa;

    let mut angles_rad = Vec::with_capacity(n);
    let mut h_cell = Vec::with_capacity(n);
    let mut c_face = Vec::with_capacity(n); // Poiseuille conductance on face i+1/2 [kg / (s Pa)]
    let mut a_couette = Vec::with_capacity(n); // Upwind Couette coefficient on cell i: (U/2)*rho*L*h_i [kg/s]
    for i in 0..n {
        let phi = i as f64 * dphi;
        let hi = spec.gap_at_angle_m(phi);
        angles_rad.push(phi);
        h_cell.push(hi);
        a_couette.push(0.5 * u * rho * l * hi);
        let phi_f = (i as f64 + 0.5) * dphi;
        let hf = spec.gap_at_angle_m(phi_f);
        c_face.push(rho * l * hf * hf * hf / (12.0 * mu * dx));
    }

    // State per cell: gauge pressure above cavitation pg_i = p_i - p_c >= 0 and liquid fraction theta_i in [0, 1].
    // Pin supply groove at cell 0 (phi = 0, maximum clearance).
    let mut pg = vec![(spec.supply_pressure_pa - pc).max(0.0); n];
    let mut theta = vec![spec.supply_liquid_fraction; n];

    // Exact Elrod-Adams finite-volume steady mass balance on every interior cell i in 1..n:
    //   m_{i+1/2} - m_{i-1/2} = 0
    // where with positive sliding U > 0 (upwind from left cell):
    //   m_{i+1/2} = a_couette[i] * theta[i] - c_face[i] * (pg[i+1] - pg[i])
    //   m_{i-1/2} = a_couette[i-1] * theta[i-1] - c_face[i-1] * (pg[i] - pg[i-1])
    // Rearranging for (pg[i], theta[i]):
    //   (c_face[i] + c_face[i-1]) * pg[i] + a_couette[i] * theta[i]
    //     = c_face[i] * pg[i+1] + c_face[i-1] * pg[i-1] + a_couette[i-1] * theta[i-1] =: rhs_i!
    // Look at the EXACT unique complementarity update for cell i:
    //   Let rhs_i = c_face[i]*pg[next] + c_face[prev]*pg[prev] + a_couette[prev]*theta[prev].
    //   - If rhs_i > a_couette[i]: full-film branch -> theta[i] = 1.0, pg[i] = (rhs_i - a_couette[i]) / (c_face[i] + c_face[prev]) > 0!
    //   - Else: cavitated branch -> pg[i] = 0.0, theta[i] = (rhs_i / a_couette[i]).clamp(0.0, 1.0)!
    // This operator is a strict monotone M-matrix complementarity update, unconditionally stable and mass-conserving!
    let mut iters = 0usize;
    let mut max_defect = f64::INFINITY;
    let omega_sor = 1.55_f64;

    for iter in 1..=controls.max_iterations {
        if iter % 256 == 0 && cancelled() {
            return Err(LubricationError::Cancelled);
        }
        iters = iter;
        for i in 1..n {
            let prev = i - 1;
            let next = if i + 1 == n { 0 } else { i + 1 };
            let c_l = c_face[prev];
            let c_r = c_face[i];
            let rhs = c_r * pg[next] + c_l * pg[prev] + a_couette[prev] * theta[prev];
            if rhs > a_couette[i] {
                let pg_gs = (rhs - a_couette[i]) / (c_l + c_r);
                let pg_next = (1.0 - omega_sor) * pg[i] + omega_sor * pg_gs;
                if pg_next > 0.0 {
                    pg[i] = pg_next;
                    theta[i] = 1.0;
                } else {
                    pg[i] = 0.0;
                    theta[i] = (rhs / a_couette[i]).clamp(0.0, 1.0);
                }
            } else {
                pg[i] = 0.0;
                theta[i] = (rhs / a_couette[i]).clamp(0.0, 1.0);
            }
        }
        if iter % 64 == 0 || iter == controls.max_iterations {
            max_defect = 0.0;
            for i in 1..n {
                let prev = i - 1;
                let next = if i + 1 == n { 0 } else { i + 1 };
                let m_right = a_couette[i] * theta[i] - c_face[i] * (pg[next] - pg[i]);
                let m_left = a_couette[prev] * theta[prev] - c_face[prev] * (pg[i] - pg[prev]);
                max_defect = max_defect.max((m_right - m_left).abs());
            }
            if max_defect <= controls.mass_flux_tolerance_kg_s {
                break;
            }
        }
    }

    if !max_defect.is_finite() || max_defect > controls.mass_flux_tolerance_kg_s {
        return Err(LubricationError::CavitationNonconvergence {
            iterations: iters,
            max_mass_defect_kg_s: max_defect,
        });
    }

    // Check starvation breakdown floor.
    let mean_theta = theta.iter().sum::<f64>() / n as f64;
    if mean_theta < controls.minimum_mean_fill_fraction {
        return Err(LubricationError::StarvationOrBreakdown {
            reason: "journal_mean_liquid_fill_below_starvation_floor",
            observed: mean_theta,
            threshold: controls.minimum_mean_fill_fraction,
        });
    }

    // Compute pressure QoIs, complementarity defect, rupture/reformation angles, load, and torque.
    let mut pressure_pa = Vec::with_capacity(n);
    let mut peak_p = 0.0_f64;
    let mut max_comp = 0.0_f64;
    let mut cav_count = 0usize;
    let mut min_theta = 1.0_f64;
    let mut rupture_angle = None;
    let mut reform_angle = None;
    let mut w_r = 0.0_f64;
    let mut w_t = 0.0_f64;
    let mut friction_force_n = 0.0_f64;

    for i in 0..n {
        let p_abs = pc + pg[i];
        pressure_pa.push(p_abs);
        peak_p = peak_p.max(p_abs);
        max_comp = max_comp.max((pg[i] * (1.0 - theta[i])).abs());
        min_theta = min_theta.min(theta[i]);
        let prev = if i == 0 { n - 1 } else { i - 1 };
        let is_cav = theta[i] < 1.0 - 1.0e-7;
        let prev_cav = theta[prev] < 1.0 - 1.0e-7;
        if is_cav {
            cav_count += 1;
        }
        // Detect periodic full-film -> cavitated rupture and cavitated -> full-film reformation fronts:
        if !prev_cav && is_cav && rupture_angle.is_none() {
            rupture_angle = Some(angles_rad[i]);
        }
        if prev_cav && !is_cav && reform_angle.is_none() {
            reform_angle = Some(angles_rad[i]);
        }

        // Net force on journal: W_r = -int p cos(phi) R L dphi, W_t = int p sin(phi) R L dphi.
        let p_rel = p_abs - pc;
        let area = spec.radius_m * l * dphi;
        w_r -= p_rel * det::cos(angles_rad[i]) * area;
        w_t += p_rel * det::sin(angles_rad[i]) * area;

        // Effective wall shear on journal: in cavitated zone, viscous Couette shear scales by liquid fraction theta[i],
        // and dp/dx = 0; in full-film zone, theta = 1 and tau = mu * U / h + (h / 2) * dp/dx.
        let next = if i + 1 == n { 0 } else { i + 1 };
        let dp_dx = (pg[next] - pg[prev]) / (2.0 * dx);
        let tau = theta[i] * (mu * u / h_cell[i]) + 0.5 * h_cell[i] * dp_dx;
        friction_force_n += tau * area;
    }

    let total_load_n = w_r.hypot(w_t);
    let attitude_angle_rad = det::atan2(w_t, w_r);
    let friction_torque_nm = friction_force_n * spec.radius_m;
    let viscous_power_w = friction_torque_nm * spec.angular_speed_rad_s;
    let m_flow_0 = a_couette[0] * theta[0] - c_face[0] * (pg[1] - pg[0]);
    let regime = if cav_count > 0 {
        LubricationRegime::StarvedCavitation
    } else {
        LubricationRegime::Hydrodynamic
    };

    Ok(JournalBearingSolution {
        angles_rad,
        film_thickness_m: h_cell,
        pressure_pa,
        liquid_fraction: theta,
        radial_load_n: w_r,
        tangential_load_n: w_t,
        total_load_n,
        attitude_angle_rad,
        friction_torque_nm,
        viscous_power_w,
        minimum_film_thickness_m: spec.radial_clearance_m * (1.0 - spec.eccentricity_ratio),
        peak_pressure_pa: peak_p,
        circumferential_mass_flow_kg_s: m_flow_0,
        max_cell_mass_defect_kg_s: max_defect,
        max_complementarity_defect_pa: max_comp,
        cavitated_cell_count: cav_count,
        rupture_angle_rad: rupture_angle,
        reformation_angle_rad: reform_angle,
        min_liquid_fraction: min_theta,
        regime,
        iterations: iters,
        authority: LubricationAuthority::DiscretePhysicsEstimate,
    })
}

/// Declared load-sharing model card for smooth Stribeck `Boundary -> Mixed -> Hydrodynamic`
/// lubrication transitions.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadSharingModelCard {
    /// Named model-card identifier & provenance.
    pub card_id: String,
    /// Tallian lambda below which contact is pure boundary (`f_asp = 1`, e.g. `0.5..=1.0`).
    pub lambda_boundary: f64,
    /// Tallian lambda above which contact is pure hydrodynamic (`f_asp = 0`, e.g. `3.0..=4.0`).
    pub lambda_hydrodynamic: f64,
    /// Boundary asperity friction coefficient `mu_boundary` (> 0).
    pub boundary_mu: f64,
    /// Composite RMS surface roughness `sigma_rms = hypot(Rq_a, Rq_b)` [m].
    pub composite_roughness_m: f64,
    /// Authority class (`EstimatedModelCard` or `ValidatedCorrelation`).
    pub authority: LubricationAuthority,
}

impl LoadSharingModelCard {
    /// Validate card bounds and physical positivity.
    pub fn validate(&self) -> Result<(), LubricationError> {
        if self.card_id.trim().is_empty() {
            return Err(LubricationError::InvalidInput(
                "LoadSharingModelCard requires non-empty card_id",
            ));
        }
        nonnegative_finite(self.lambda_boundary, "lambda_boundary")?;
        positive_finite(self.lambda_hydrodynamic, "lambda_hydrodynamic")?;
        if self.lambda_hydrodynamic <= self.lambda_boundary {
            return Err(LubricationError::InvalidInput(
                "lambda_hydrodynamic must exceed lambda_boundary",
            ));
        }
        positive_finite(self.boundary_mu, "boundary_mu")?;
        positive_finite(self.composite_roughness_m, "composite_roughness_m")?;
        if matches!(self.authority, LubricationAuthority::DiscretePhysicsEstimate) {
            return Err(LubricationError::InvalidInput(
                "LoadSharingModelCard cannot claim DiscretePhysicsEstimate authority",
            ));
        }
        Ok(())
    }

    /// Smooth `C^2` quintic Hermite asperity load-sharing fraction `f_asp(lambda) in [0, 1]`
    /// and its exact derivative `df_asp / d(lambda) <= 0`.
    #[must_use]
    pub fn asperity_share_and_slope(&self, lambda: f64) -> (f64, f64) {
        if lambda <= self.lambda_boundary {
            (1.0, 0.0)
        } else if lambda >= self.lambda_hydrodynamic {
            (0.0, 0.0)
        } else {
            let span = self.lambda_hydrodynamic - self.lambda_boundary;
            let s = (lambda - self.lambda_boundary) / span;
            // Quintic smoothstep: 1 - (10 s^3 - 15 s^4 + 6 s^5) is C^2 smooth with zero slope at endpoints!
            let s2 = s * s;
            let s3 = s2 * s;
            let f_asp = 1.0 - s3 * (10.0 - 15.0 * s + 6.0 * s2);
            let df_ds = -30.0 * s2 * (1.0 - s) * (1.0 - s);
            (f_asp.clamp(0.0, 1.0), df_ds / span)
        }
    }
}

/// Input state for evaluating a lubricated interface point on the mixed/Stribeck ladder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedLubricationInput {
    /// Applied total normal load `W` [N] (`> 0`).
    pub normal_load_n: f64,
    /// Relative sliding speed `U` [m/s] (`> 0`).
    pub sliding_speed_m_s: f64,
    /// Current minimum hydrodynamic film thickness `h_min` [m] (`> 0`).
    pub film_thickness_m: f64,
    /// Nominal wetted contact area `A` [m^2] (`> 0`).
    pub contact_area_m2: f64,
    /// Traverse contact length for Blok flash-temperature dwell time `t = L / U` [m] (`> 0`).
    pub traverse_length_m: f64,
    /// Dynamic viscosity at the operating temperature/pressure `mu` [Pa s] (`> 0`).
    pub viscosity_pa_s: f64,
    /// Optional thermal properties of surface A for dry-baseline heat partition & flash temperature.
    pub surface_a_thermal: Option<SurfaceThermalProperties>,
    /// Optional thermal properties of surface B for dry-baseline heat partition & flash temperature.
    pub surface_b_thermal: Option<SurfaceThermalProperties>,
}

/// Neutral lubricated interface-state receipt embedded by `fs-contact` and `fs-machine`
/// without reaching into film internals.
#[derive(Debug, Clone, PartialEq)]
pub struct LubricatedInterfaceReceipt {
    /// Active regime (`Boundary`, `Mixed`, or `Hydrodynamic`).
    pub regime: LubricationRegime,
    /// Tallian specific film thickness `lambda = h_min / sigma_rms`.
    pub lambda_ratio: f64,
    /// Asperity load-sharing fraction `f_asp in [0, 1]`.
    pub asperity_load_fraction: f64,
    /// Normal load carried by solid asperities `W_asp` [N].
    pub asperity_load_n: f64,
    /// Normal load carried by hydrodynamic fluid film `W_film` [N].
    pub film_load_n: f64,
    /// Tangential boundary asperity friction force [N].
    pub asperity_friction_n: f64,
    /// Tangential hydrodynamic viscous shear force [N].
    pub film_viscous_friction_n: f64,
    /// Total tangential friction force `F_asp + F_film` [N].
    pub total_friction_n: f64,
    /// Effective friction coefficient `total_friction_n / normal_load_n`.
    pub effective_mu: f64,
    /// Analytical tangent `d(total_friction) / d(sliding_speed)` at fixed film thickness [N s/m].
    pub d_friction_d_speed_n_s_m: f64,
    /// Analytical tangent `d(total_friction) / d(film_thickness)` at fixed speed & load [N/m].
    pub d_friction_d_film_n_m: f64,
    /// Total frictional power dissipated `F_total * U` [W].
    pub total_dissipated_power_w: f64,
    /// Heat partition consistent with `fs-tribo`'s dry-baseline convention.
    pub heat_partition: HeatPartition,
    /// Flash-temperature candidate computed through `fs-tribo`'s shared dry-baseline owner.
    pub flash_temperature: FlashTemperatureEstimate,
    /// Work-partitioned dissipation closure for 1-second unit reference energy [J].
    pub unit_time_dissipation: DissipationStep,
    /// Model-card authority class.
    pub authority: LubricationAuthority,
}

/// Evaluate mixed/boundary/hydrodynamic traction, load sharing, analytical tangents, and
/// dry-baseline-consistent heat partition & flash temperature at a lubricated contact point.
pub fn evaluate_mixed_lubrication(
    card: &LoadSharingModelCard,
    input: MixedLubricationInput,
) -> Result<LubricatedInterfaceReceipt, LubricationError> {
    card.validate()?;
    positive_finite(input.normal_load_n, "normal_load_n")?;
    positive_finite(input.sliding_speed_m_s, "sliding_speed_m_s")?;
    positive_finite(input.film_thickness_m, "film_thickness_m")?;
    positive_finite(input.contact_area_m2, "contact_area_m2")?;
    positive_finite(input.traverse_length_m, "traverse_length_m")?;
    positive_finite(input.viscosity_pa_s, "viscosity_pa_s")?;

    let lambda = input.film_thickness_m / card.composite_roughness_m;
    let (f_asp, df_dlam) = card.asperity_share_and_slope(lambda);
    let f_film = 1.0 - f_asp;
    let regime = if lambda <= card.lambda_boundary {
        LubricationRegime::Boundary
    } else if lambda >= card.lambda_hydrodynamic {
        LubricationRegime::Hydrodynamic
    } else {
        LubricationRegime::Mixed
    };

    let asperity_load_n = f_asp * input.normal_load_n;
    let film_load_n = f_film * input.normal_load_n;
    let asperity_friction_n = card.boundary_mu * asperity_load_n;
    let viscous_coeff = input.viscosity_pa_s * input.contact_area_m2 / input.film_thickness_m;
    let film_viscous_friction_n = f_film * viscous_coeff * input.sliding_speed_m_s;
    let total_friction_n = asperity_friction_n + film_viscous_friction_n;
    let effective_mu = total_friction_n / input.normal_load_n;

    // Exact partial derivatives for implicit contact/machine Newton assembly.
    let d_friction_d_speed_n_s_m = f_film * viscous_coeff;
    let df_dh = df_dlam / card.composite_roughness_m;
    let d_friction_d_film_n_m = card.boundary_mu * input.normal_load_n * df_dh
        + (-df_dh * viscous_coeff - f_film * viscous_coeff / input.film_thickness_m)
            * input.sliding_speed_m_s;

    let total_dissipated_power_w = total_friction_n * input.sliding_speed_m_s;

    // Reuse dry-baseline HeatPartition + flash_temperature_candidate + DissipationStep directly!
    let heat_partition = match (input.surface_a_thermal, input.surface_b_thermal) {
        (Some(a), Some(b)) => HeatPartition::semi_infinite_surfaces(a, b)?,
        _ => HeatPartition::new(0.5, 0.5, 0.0)?,
    };
    let flash_in = FlashTemperatureInput::new(
        total_dissipated_power_w,
        heat_partition,
        input.contact_area_m2,
        input.traverse_length_m,
        input.sliding_speed_m_s,
        input.surface_a_thermal,
        input.surface_b_thermal,
    )?;
    let provenance = InputProvenance {
        source_id: card.card_id.clone(),
        authority: InputAuthority::Estimated,
    };
    let flash_temperature = flash_temperature_with_provenance(provenance, flash_in)?;
    let unit_time_dissipation = DissipationStep::from_work(total_dissipated_power_w, heat_partition)?;

    Ok(LubricatedInterfaceReceipt {
        regime,
        lambda_ratio: lambda,
        asperity_load_fraction: f_asp,
        asperity_load_n,
        film_load_n,
        asperity_friction_n,
        film_viscous_friction_n,
        total_friction_n,
        effective_mu,
        d_friction_d_speed_n_s_m,
        d_friction_d_film_n_m,
        total_dissipated_power_w,
        heat_partition,
        flash_temperature,
        unit_time_dissipation,
        authority: card.authority,
    })
}

/// Calibrated dimensionless-group validity bounds for Hamrock–Dowson EHL correlations
/// (Appendix-D reference: NASA-TP-1342, Hamrock & Dowson 1977/1981).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamrockDowsonValidityBounds {
    /// Admissible dimensionless speed parameter `U = mu_0 u_e / (E' R_x)`.
    pub speed_u_range: [f64; 2],
    /// Admissible dimensionless material parameter `G = alpha E'`.
    pub material_g_range: [f64; 2],
    /// Admissible dimensionless load parameter `W = F / (E' R_x^2)` (point) or `F / (L E' R_x)` (line).
    pub load_w_range: [f64; 2],
    /// Admissible ellipticity parameter `k = 1.0339 (R_y / R_x)^0.636` (point contact).
    pub ellipticity_k_range: [f64; 2],
}

impl Default for HamrockDowsonValidityBounds {
    fn default() -> Self {
        Self {
            speed_u_range: [1.0e-13, 1.0e-8],
            material_g_range: [1_000.0, 8_000.0],
            load_w_range: [1.0e-9, 1.0e-4],
            ellipticity_k_range: [1.0, 8.0],
        }
    }
}

/// Inputs for Hamrock–Dowson elliptical point-contact EHL film thickness (NASA-TP-1342).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamrockDowsonPointInput {
    /// Normal contact force `F_n` [N].
    pub normal_load_n: f64,
    /// Entrainment velocity `u_e = 0.5 * (u_1 + u_2)` [m/s].
    pub entrainment_speed_m_s: f64,
    /// Atmospheric/inlet dynamic viscosity `mu_0` [Pa s].
    pub inlet_viscosity_pa_s: f64,
    /// Barus pressure-viscosity coefficient `alpha` [1/Pa].
    pub pressure_viscosity_alpha_per_pa: f64,
    /// Effective reduced elastic modulus `E' = 2 / ((1-nu1^2)/E1 + (1-nu2^2)/E2)` [Pa].
    pub effective_modulus_pa: f64,
    /// Effective radius of curvature in rolling direction `R_x` [m].
    pub radius_x_m: f64,
    /// Effective radius of curvature transverse to rolling `R_y` [m] (`>= R_x`).
    pub radius_y_m: f64,
}

/// Inputs for Dowson–Higginson / Hamrock–Jacobson line-contact EHL film thickness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamrockDowsonLineInput {
    /// Normal load per unit roller/gear-face length `w' = F_n / L` [N/m].
    pub load_per_unit_length_n_m: f64,
    /// Entrainment velocity `u_e` [m/s].
    pub entrainment_speed_m_s: f64,
    /// Inlet dynamic viscosity `mu_0` [Pa s].
    pub inlet_viscosity_pa_s: f64,
    /// Barus pressure-viscosity coefficient `alpha` [1/Pa].
    pub pressure_viscosity_alpha_per_pa: f64,
    /// Effective reduced elastic modulus `E'` [Pa].
    pub effective_modulus_pa: f64,
    /// Effective radius of curvature in rolling direction `R_x` [m].
    pub radius_x_m: f64,
}

/// Audited EHL film-thickness correlation receipt with all named dimensionless groups logged.
#[derive(Debug, Clone, PartialEq)]
pub struct HamrockDowsonReceipt {
    /// Appendix-D provenance tag (`"NASA-TP-1342-point"` or `"Hamrock-Jacobson-line"`).
    pub provenance_pin: &'static str,
    /// Dimensionless speed parameter `U`.
    pub speed_u: f64,
    /// Dimensionless material parameter `G`.
    pub material_g: f64,
    /// Dimensionless load parameter `W`.
    pub load_w: f64,
    /// Dimensionless ellipticity parameter `k` (`None` for line contact).
    pub ellipticity_k: Option<f64>,
    /// Minimum EHL film thickness `h_min` [m].
    pub minimum_film_thickness_m: f64,
    /// Central EHL film thickness `h_cen` [m].
    pub central_film_thickness_m: f64,
    /// Regime tag (`Elastohydrodynamic`).
    pub regime: LubricationRegime,
    /// Bounded authority (`ValidatedCorrelation`, never `Verified`).
    pub authority: LubricationAuthority,
}

fn check_group(
    group: &'static str,
    observed: f64,
    allowed_range: [f64; 2],
) -> Result<(), LubricationError> {
    if !allowed_range[0].is_finite()
        || !allowed_range[1].is_finite()
        || allowed_range[0] <= 0.0
        || allowed_range[0] > allowed_range[1]
    {
        return Err(LubricationError::InvalidInput(
            "Hamrock-Dowson validity bounds must be finite positive intervals [min, max]",
        ));
    }
    if !observed.is_finite() || observed < allowed_range[0] || observed > allowed_range[1] {
        return Err(LubricationError::DimensionlessGroupOutOfRange {
            group,
            observed,
            allowed_range,
        });
    }
    Ok(())
}

/// Evaluate Hamrock–Dowson elliptical point-contact EHL minimum and central film thicknesses
/// (NASA-TP-1342), refusing strictly if any dimensionless group `(U, G, W, k)` leaves `bounds`.
pub fn evaluate_hamrock_dowson_point(
    input: HamrockDowsonPointInput,
    bounds: HamrockDowsonValidityBounds,
) -> Result<HamrockDowsonReceipt, LubricationError> {
    positive_finite(input.normal_load_n, "normal_load_n")?;
    positive_finite(input.entrainment_speed_m_s, "entrainment_speed_m_s")?;
    positive_finite(input.inlet_viscosity_pa_s, "inlet_viscosity_pa_s")?;
    positive_finite(
        input.pressure_viscosity_alpha_per_pa,
        "pressure_viscosity_alpha_per_pa",
    )?;
    positive_finite(input.effective_modulus_pa, "effective_modulus_pa")?;
    positive_finite(input.radius_x_m, "radius_x_m")?;
    positive_finite(input.radius_y_m, "radius_y_m")?;
    if input.radius_y_m < input.radius_x_m {
        return Err(LubricationError::InvalidInput(
            "Hamrock-Dowson point correlation requires radius_y_m >= radius_x_m",
        ));
    }

    let u = input.inlet_viscosity_pa_s * input.entrainment_speed_m_s
        / (input.effective_modulus_pa * input.radius_x_m);
    let g = input.pressure_viscosity_alpha_per_pa * input.effective_modulus_pa;
    let w = input.normal_load_n / (input.effective_modulus_pa * input.radius_x_m * input.radius_x_m);
    let k = 1.0339 * det::pow(input.radius_y_m / input.radius_x_m, 0.636);

    check_group("U", u, bounds.speed_u_range)?;
    check_group("G", g, bounds.material_g_range)?;
    check_group("W", w, bounds.load_w_range)?;
    check_group("k", k, bounds.ellipticity_k_range)?;

    let h_min_dimless = 3.63
        * det::pow(u, 0.68)
        * det::pow(g, 0.49)
        * det::pow(w, -0.073)
        * (1.0 - det::exp(-0.68 * k));
    let h_cen_dimless = 2.69
        * det::pow(u, 0.67)
        * det::pow(g, 0.53)
        * det::pow(w, -0.067)
        * (1.0 - 0.61 * det::exp(-0.73 * k));

    Ok(HamrockDowsonReceipt {
        provenance_pin: "NASA-TP-1342-point",
        speed_u: u,
        material_g: g,
        load_w: w,
        ellipticity_k: Some(k),
        minimum_film_thickness_m: h_min_dimless * input.radius_x_m,
        central_film_thickness_m: h_cen_dimless * input.radius_x_m,
        regime: LubricationRegime::Elastohydrodynamic,
        authority: LubricationAuthority::ValidatedCorrelation,
    })
}

/// Evaluate Hamrock–Jacobson / Dowson–Higginson line-contact EHL film thickness,
/// refusing strictly if any dimensionless group `(U, G, W)` leaves `bounds`.
pub fn evaluate_hamrock_dowson_line(
    input: HamrockDowsonLineInput,
    bounds: HamrockDowsonValidityBounds,
) -> Result<HamrockDowsonReceipt, LubricationError> {
    positive_finite(input.load_per_unit_length_n_m, "load_per_unit_length_n_m")?;
    positive_finite(input.entrainment_speed_m_s, "entrainment_speed_m_s")?;
    positive_finite(input.inlet_viscosity_pa_s, "inlet_viscosity_pa_s")?;
    positive_finite(
        input.pressure_viscosity_alpha_per_pa,
        "pressure_viscosity_alpha_per_pa",
    )?;
    positive_finite(input.effective_modulus_pa, "effective_modulus_pa")?;
    positive_finite(input.radius_x_m, "radius_x_m")?;

    let u = input.inlet_viscosity_pa_s * input.entrainment_speed_m_s
        / (input.effective_modulus_pa * input.radius_x_m);
    let g = input.pressure_viscosity_alpha_per_pa * input.effective_modulus_pa;
    let w = input.load_per_unit_length_n_m / (input.effective_modulus_pa * input.radius_x_m);

    check_group("U", u, bounds.speed_u_range)?;
    check_group("G", g, bounds.material_g_range)?;
    check_group("W", w, bounds.load_w_range)?;

    let h_min_dimless = 1.714 * det::pow(u, 0.694) * det::pow(g, 0.568) * det::pow(w, -0.128);
    let h_cen_dimless = 2.922 * det::pow(u, 0.692) * det::pow(g, 0.470) * det::pow(w, -0.166);

    Ok(HamrockDowsonReceipt {
        provenance_pin: "Hamrock-Jacobson-line",
        speed_u: u,
        material_g: g,
        load_w: w,
        ellipticity_k: None,
        minimum_film_thickness_m: h_min_dimless * input.radius_x_m,
        central_film_thickness_m: h_cen_dimless * input.radius_x_m,
        regime: LubricationRegime::Elastohydrodynamic,
        authority: LubricationAuthority::ValidatedCorrelation,
    })
}

/// Gear / bearing surface-damage screening cards (Blok scuffing, ISO/TS 6336-22 micropitting,
/// and ISO 281 / Lundberg–Palmgren subsurface pitting life).
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceDamageModelCard {
    /// Card identifier & test-method provenance.
    pub card_id: String,
    /// Blok critical contact scuffing temperature `T_scuff_crit` [K].
    pub scuffing_critical_temp_k: f64,
    /// Minimum permissible Tallian specific film thickness `lambda_perm` for micropitting resistance.
    pub micropitting_min_lambda: f64,
    /// Reference endurance contact stress `sigma_H_lim` at `reference_cycles` [Pa].
    pub pitting_reference_stress_pa: f64,
    /// Reference cycle count `N_ref` (e.g., `1e7` cycles).
    pub pitting_reference_cycles: f64,
    /// S-N contact-stress life exponent `p` (e.g., `9.0` for steel rolling/gear contacts).
    pub pitting_stress_exponent: f64,
}

/// Screened surface-damage risk and life margins for gear/bearing life consumers.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceDamageReceipt {
    /// Peak contact temperature `T_bulk + delta_T_flash` [K].
    pub contact_temperature_k: f64,
    /// Blok scuffing temperature margin `T_scuff_crit - T_contact` [K] (`< 0` = scuffing risk).
    pub scuffing_margin_k: f64,
    /// True if peak contact temperature remains below the scuffing threshold.
    pub scuffing_admitted: bool,
    /// Micropitting safety factor `lambda / lambda_perm`.
    pub micropitting_safety_factor: f64,
    /// True if `lambda >= lambda_perm`.
    pub micropitting_admitted: bool,
    /// Estimated `L_10` subsurface pitting cycle life (with film-lambda life factor `a_iso`).
    pub pitting_l10_cycles: f64,
    /// Bounded authority (`EstimatedModelCard`).
    pub authority: LubricationAuthority,
}

impl SurfaceDamageModelCard {
    /// Evaluate scuffing, micropitting, and subsurface pitting life margins from bulk temperature,
    /// flash-temperature rise, Tallian lambda, and Hertzian peak contact pressure.
    pub fn evaluate(
        &self,
        bulk_temp_k: f64,
        flash_temp_rise_k: f64,
        lambda_ratio: f64,
        hertz_peak_pressure_pa: f64,
    ) -> Result<SurfaceDamageReceipt, LubricationError> {
        if self.card_id.trim().is_empty() {
            return Err(LubricationError::InvalidInput("empty surface damage card_id"));
        }
        positive_finite(self.scuffing_critical_temp_k, "scuffing_critical_temp_k")?;
        positive_finite(self.micropitting_min_lambda, "micropitting_min_lambda")?;
        positive_finite(self.pitting_reference_stress_pa, "pitting_reference_stress_pa")?;
        positive_finite(self.pitting_reference_cycles, "pitting_reference_cycles")?;
        positive_finite(self.pitting_stress_exponent, "pitting_stress_exponent")?;
        positive_finite(bulk_temp_k, "bulk_temp_k")?;
        nonnegative_finite(flash_temp_rise_k, "flash_temp_rise_k")?;
        positive_finite(lambda_ratio, "lambda_ratio")?;
        positive_finite(hertz_peak_pressure_pa, "hertz_peak_pressure_pa")?;

        let contact_temperature_k = bulk_temp_k + flash_temp_rise_k;
        let scuffing_margin_k = self.scuffing_critical_temp_k - contact_temperature_k;
        let micropitting_safety_factor = lambda_ratio / self.micropitting_min_lambda;
        // Bounded ISO-281-style lubrication film-life factor a_iso(lambda) in [0.15, 2.5].
        let a_iso = (0.15 + 2.35 * (lambda_ratio / (lambda_ratio + 1.2))).clamp(0.15, 2.5);
        let stress_ratio = self.pitting_reference_stress_pa / hertz_peak_pressure_pa;
        let pitting_l10_cycles =
            a_iso * self.pitting_reference_cycles * det::pow(stress_ratio, self.pitting_stress_exponent);
        if !pitting_l10_cycles.is_finite() || pitting_l10_cycles <= 0.0 {
            return Err(LubricationError::InvalidInput(
                "pitting_l10_cycles overflowed representable finite range",
            ));
        }

        Ok(SurfaceDamageReceipt {
            contact_temperature_k,
            scuffing_margin_k,
            scuffing_admitted: scuffing_margin_k > 0.0,
            micropitting_safety_factor,
            micropitting_admitted: micropitting_safety_factor >= 1.0,
            pitting_l10_cycles,
            authority: LubricationAuthority::EstimatedModelCard,
        })
    }
}
