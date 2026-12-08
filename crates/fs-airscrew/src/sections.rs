//! Propeller section laws evaluated at the actual blade-relative Reynolds number.
//!
//! The original [`Rotor`] is the declared Estimated analytic model. A prepared
//! binding adds source-owned lift and drag residuals from the existing
//! `fs-airfoil` tables to that same baseline. Tables stay immutable and retain
//! their original provenance, regime partition and applicability domains.

use fs_airfoil::polar::SectionPolar;
use fs_airfoil::table::{CoefficientTable, SurfaceKind};
use fs_math::det;

use crate::{Refusal, Rotor, refuse};

/// Geometry and local section law consumed by the original rotor force owner.
///
/// Geometry must remain the same for a complete solve. Section coefficients
/// are wind-axis lift and profile drag, evaluated without clipping incidence
/// or silently replacing an unavailable law. Implementations should be pure:
/// a nonlinear station solve can query several trial states before acceptance.
pub trait RotorInput {
    /// Original immutable radial geometry.
    fn geometry(&self) -> &Rotor;

    /// Section `(cl, cd)` at one actual local relative velocity.
    ///
    /// `station_index` selects the chord in [`Self::geometry`]. Density and
    /// relative speed are the SAME values used in the blade dynamic pressure.
    /// A force owner checks finite lift and nonnegative finite profile drag.
    fn section_cl_cd(
        &self,
        station_index: usize,
        alpha_rad: f64,
        density_kg_m3: f64,
        relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal>;

    /// Optional explicit hub-radius ratio `r_hub / R` in `[0, stations[0].r_over_r)`.
    ///
    /// When `None` (default), callers preserve legacy `0.8 * stations[0].r_over_r`
    /// root placement bit-for-bit.
    fn hub_radius_ratio(&self) -> Option<f64> {
        None
    }
}

impl RotorInput for Rotor {
    fn geometry(&self) -> &Rotor {
        self
    }

    fn section_cl_cd(
        &self,
        _station_index: usize,
        alpha_rad: f64,
        _density_kg_m3: f64,
        _relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal> {
        crate::section_cl_cd(alpha_rad, self.camber_ratio)
    }
}

/// Prepared propeller lift/drag residuals and the air's dynamic viscosity.
///
/// Each table is a residual relative to the ORIGINAL `fs-airscrew` attached /
/// separated blend, including its declared profile-drag baseline. Tables are
/// evaluated at `(alpha, log10(Re), delta=0)` and added to that baseline without
/// blending away their data. `Re = rho |U_relative| chord / mu`; the velocity
/// includes the induction selected by the enclosing force/flow owner.
///
/// A single binding uses one viscosity and one section dataset over its radial
/// geometry. Source metadata can identify roughness or specimen condition; no
/// roughness correction, compressibility or measured calibration is invented.
#[derive(Clone, Copy, Debug)]
pub struct PreparedRotorSections<'a> {
    rotor: &'a Rotor,
    lift_residual: &'a CoefficientTable,
    drag_residual: &'a CoefficientTable,
    dynamic_viscosity_pa_s: f64,
}

impl<'a> PreparedRotorSections<'a> {
    /// Bind already authored source tables, validating them once.
    ///
    /// Tables must have `SurfaceKind::Prop` and respectively `cl-residual` and
    /// `cd-residual` channels. Native coefficient-difference constraints and
    /// native shared-face continuity (absolute tolerance `1e-10`) remain
    /// authoritative. No fitting, projection or widening occurs here.
    ///
    /// # Errors
    /// Original rotor/airfoil/table refusals; `rotor-section-invalid` for
    /// invalid viscosity, wrong surface/channel or malformed table storage.
    pub fn new(
        rotor: &'a Rotor,
        lift_residual: &'a CoefficientTable,
        drag_residual: &'a CoefficientTable,
        dynamic_viscosity_pa_s: f64,
    ) -> Result<Self, Refusal> {
        rotor.admit()?;
        if !dynamic_viscosity_pa_s.is_finite() || dynamic_viscosity_pa_s <= 0.0 {
            return Err(invalid("dynamic viscosity must be finite and positive"));
        }
        // The selected baseline is the native airfoil's admitted camber model.
        fs_airfoil::thin_airfoil(0.0, rotor.camber_ratio, 6.0).map_err(from_airfoil)?;
        admit_table(lift_residual, "cl-residual")?;
        admit_table(drag_residual, "cd-residual")?;
        Ok(Self {
            rotor,
            lift_residual,
            drag_residual,
            dynamic_viscosity_pa_s,
        })
    }

    /// Unchanged lift residual, including its source and convention binding.
    #[must_use]
    pub const fn lift_residual(&self) -> &CoefficientTable {
        self.lift_residual
    }

    /// Unchanged drag residual, including its source and convention binding.
    #[must_use]
    pub const fn drag_residual(&self) -> &CoefficientTable {
        self.drag_residual
    }

    /// Dynamic viscosity [Pa s] used with every local relative velocity.
    #[must_use]
    pub const fn dynamic_viscosity_pa_s(&self) -> f64 {
        self.dynamic_viscosity_pa_s
    }
}

impl RotorInput for PreparedRotorSections<'_> {
    fn geometry(&self) -> &Rotor {
        self.rotor
    }

    fn section_cl_cd(
        &self,
        station_index: usize,
        alpha_rad: f64,
        density_kg_m3: f64,
        relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal> {
        let Some(station) = self.rotor.stations.get(station_index) else {
            return Err(section_invalid(
                "station index is outside the prepared rotor",
            ));
        };
        if !density_kg_m3.is_finite()
            || density_kg_m3 <= 0.0
            || !relative_speed_mps.is_finite()
            || relative_speed_mps <= 0.0
        {
            return Err(section_invalid(
                "local density and relative speed must be finite and positive",
            ));
        }
        let reynolds =
            density_kg_m3 * relative_speed_mps * station.chord_m / self.dynamic_viscosity_pa_s;
        let log10_re = det::ln(reynolds) / core::f64::consts::LN_10;
        fs_airfoil::admit_query(alpha_rad, log10_re)?;
        let query = [alpha_rad, log10_re, 0.0];
        let delta_cl = self.lift_residual.eval_strict(query)?;
        let delta_cd = self.drag_residual.eval_strict(query)?;
        let (baseline_cl, baseline_cd) = crate::section_cl_cd(alpha_rad, self.rotor.camber_ratio)?;
        let cl = baseline_cl + delta_cl;
        let cd = baseline_cd + delta_cd;
        if !cl.is_finite() || !cd.is_finite() || cd < 0.0 {
            return Err(section_invalid(
                "the selected residuals produce nonfinite lift or negative/nonfinite profile drag",
            ));
        }
        Ok((cl, cd))
    }
}

/// Shared [`SectionPolar`] adapter implementing [`RotorInput`] at each blade
/// station's actual local Reynolds number `Re = rho * |U_relative| * chord / mu`
/// (bead `frankensim-rc-1109-root-3gc12.11.20.1`).
///
/// The legacy analytic [`Rotor`] baseline remains unchanged. Out-of-domain
/// local Reynolds numbers or angles of attack return the polar's typed
/// [`fs_airfoil::Refusal`] directly without clamping or extrapolation.
#[derive(Clone, Copy, Debug)]
pub struct PolarRotorSections<'a> {
    rotor: &'a Rotor,
    polar: &'a SectionPolar,
    dynamic_viscosity_pa_s: f64,
}

impl<'a> PolarRotorSections<'a> {
    /// Bind a validated [`Rotor`] geometry to a shared [`SectionPolar`] and fluid
    /// dynamic viscosity [Pa*s].
    ///
    /// # Errors
    /// Returns rotor admission refusals or `rotor-section-invalid` when viscosity
    /// is non-finite or non-positive.
    pub fn new(
        rotor: &'a Rotor,
        polar: &'a SectionPolar,
        dynamic_viscosity_pa_s: f64,
    ) -> Result<Self, Refusal> {
        rotor.admit()?;
        if !dynamic_viscosity_pa_s.is_finite() || dynamic_viscosity_pa_s <= 0.0 {
            return Err(invalid("dynamic viscosity must be finite and positive"));
        }
        Ok(Self {
            rotor,
            polar,
            dynamic_viscosity_pa_s,
        })
    }

    /// Borrow the underlying shared section polar.
    #[must_use]
    pub const fn polar(&self) -> &SectionPolar {
        self.polar
    }

    /// Dynamic viscosity [Pa*s] used to compute local blade-station Reynolds numbers.
    #[must_use]
    pub const fn dynamic_viscosity_pa_s(&self) -> f64 {
        self.dynamic_viscosity_pa_s
    }
}

impl RotorInput for PolarRotorSections<'_> {
    fn geometry(&self) -> &Rotor {
        self.rotor
    }

    fn section_cl_cd(
        &self,
        station_index: usize,
        alpha_rad: f64,
        density_kg_m3: f64,
        relative_speed_mps: f64,
    ) -> Result<(f64, f64), fs_airfoil::Refusal> {
        let Some(station) = self.rotor.stations.get(station_index) else {
            return Err(section_invalid(
                "station index is outside the prepared rotor",
            ));
        };
        if !density_kg_m3.is_finite()
            || density_kg_m3 <= 0.0
            || !relative_speed_mps.is_finite()
            || relative_speed_mps <= 0.0
        {
            return Err(section_invalid(
                "local density and relative speed must be finite and positive",
            ));
        }
        let reynolds =
            density_kg_m3 * relative_speed_mps * station.chord_m / self.dynamic_viscosity_pa_s;
        let coeff = self.polar.eval(alpha_rad, reynolds)?;
        if !coeff.cl.is_finite() || !coeff.cd.is_finite() || coeff.cd < 0.0 {
            return Err(section_invalid(
                "section polar returned nonfinite lift or negative/nonfinite profile drag",
            ));
        }
        Ok((coeff.cl, coeff.cd))
    }
}

fn admit_table(table: &CoefficientTable, channel: &'static str) -> Result<(), Refusal> {
    if table.kind != SurfaceKind::Prop || table.channel != channel {
        return Err(invalid(
            "section tables must be Prop cl-residual and cd-residual channels",
        ));
    }
    // Publicly constructed tables need structurally valid storage BEFORE the
    // native constraint/continuity evaluators index coefficients. The source
    // owner still admits axes and enforces every physical shape constraint.
    for patch in &table.patches {
        for axis in &patch.surface.axes {
            axis.admit().map_err(from_airfoil)?;
        }
        if patch.surface.coef.len() != patch.surface.n_total()
            || !patch.surface.coef.iter().all(|value| value.is_finite())
            || patch
                .surface
                .constraints
                .iter()
                .any(|constraint| constraint.axis >= 3)
        {
            return Err(invalid(
                "section table coefficient storage or constraint axis is invalid",
            ));
        }
    }
    table.validate(1e-10).map_err(from_airfoil)
}

fn from_airfoil(source: fs_airfoil::Refusal) -> Refusal {
    Refusal {
        code: source.code,
        message: source.message,
        ranked_repairs: source.ranked_repairs,
    }
}

fn invalid(message: &str) -> Refusal {
    refuse(
        "rotor-section-invalid",
        message.into(),
        "supply positive viscosity and valid source-bound propeller lift/drag residual tables",
    )
}

fn section_invalid(message: &str) -> fs_airfoil::Refusal {
    fs_airfoil::Refusal {
        code: "rotor-section-invalid",
        message: message.into(),
        ranked_repairs: vec![
            "supply an admitted local propeller section state and physical coefficient data".into(),
        ],
    }
}
