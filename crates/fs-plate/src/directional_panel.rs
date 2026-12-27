//! Sourced directional lumber and structural-panel (plywood / OSB) structural
//! adapters (`frankensim-7sga6.4.14.1`, B14a).
//!
//! # Data-Authority & Model-Boundary Contract
//!
//! - **Full orthotropic lumber** (e.g. FPL GTR-282 clear wood with all 9 elastic
//!   constants `E_L, E_R, E_T, G_LR, G_LT, G_RT, nu_LR, nu_LT, nu_RT` and
//!   density at declared moisture content) binds directly to a full 2-D
//!   continuum [`PlateSection`] at any in-plane grain orientation `angle_rad`
//!   via [`lumber_plate_section_from_resolved_state`], preserving exact
//!   bending-twisting transformation (`D_mesh = T^T D_material T`).
//! - **1-D directional structural panels** (plywood and OSB product cards that
//!   declare major- and minor-axis bending moduli `E_major`, `E_minor`, density
//!   `rho`, nominal thickness, and optionally rolling/planar shear `G_planar`,
//!   without measuring in-plane twisting shear `G_12` or Poisson ratio `nu_12`)
//!   drive [`DirectionalPanelStrip`] for exact 1-D Euler-Bernoulli / Timoshenko
//!   directional strip bending and modal response. Calling
//!   [`DirectionalPanelStrip::try_into_2d_plate_section`] on a 1-D bending-only
//!   panel explicitly refuses with
//!   [`DirectionalPanelError::InsufficientConstantsFor2DPlate`] rather than
//!   fabricating `G_12` or `nu_12` or using a surrogate shell to claim a 2-D
//!   continuum plate solution.
//! - **Explicit geometry vs mass policies:** [`PanelSizingPolicy`] records
//!   whether comparisons hold geometry fixed (`FixedGeometry`) or areal mass
//!   fixed (`FixedArealMass`). All arithmetic is deterministic (`fs_math::det`,
//!   zero `.powi`, `.powf`, or `.mul_add`) and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;

use fs_blake3::ContentHash;
use fs_matdb::{NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy};
use fs_material::state_point::OrthotropicElasticStatePoint;
use fs_math::det;
use fs_qty::Dims;

use crate::{PlateError, PlateSection};

/// Exact SI dimensions for elastic/shear modulus `[Pa = m^-1 kg s^-2]`.
pub const MODULUS_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);

/// Exact SI dimensions for mass density `[kg / m^3 = m^-3 kg]`.
pub const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);

/// Standard rectangular cross-section Timoshenko shear correction factor `5/6`.
pub const RECTANGULAR_SHEAR_KAPPA: f64 = 5.0 / 6.0;

/// Typed refusal surface for sourced lumber and directional panel calculations.
#[derive(Debug, Clone, PartialEq)]
pub enum DirectionalPanelError {
    /// Invalid, non-finite, or non-positive geometry, load, or angle parameter.
    InvalidInput(&'static str),
    /// Compiled `fs-matdb` pack refused a property query (wrong moisture, ply
    /// count, thickness, grade, ambiguity, or missing claim).
    MatDbRefused {
        /// Source pack identifier.
        pack_id: String,
        /// Requested property name.
        property: String,
        /// Underlying refusal message from `fs-matdb`.
        reason: String,
    },
    /// Evaluated `fs-matdb` property did not carry required SI dimensions.
    DimensionsMismatch {
        /// Property name.
        property: String,
        /// Expected SI dimensions.
        expected: Dims,
        /// Observed SI dimensions.
        observed: Dims,
    },
    /// Evaluated physical property was non-finite or non-positive.
    NonPositiveProperty {
        /// Property role.
        property: &'static str,
        /// Observed value.
        value: f64,
    },
    /// Attempted to promote a 1-D bending-only structural panel card into a 2-D
    /// continuum orthotropic plate without sourced in-plane shear `G_12` and
    /// Poisson ratio `nu_12`.
    InsufficientConstantsFor2DPlate {
        /// Source pack identifier.
        pack_id: String,
        /// Exact missing constant(s) preventing a continuum 2-D plate claim.
        missing: &'static str,
    },
    /// Underlying `fs-plate` section or assembly refusal.
    Plate(PlateError),
}

impl From<PlateError> for DirectionalPanelError {
    fn from(err: PlateError) -> Self {
        Self::Plate(err)
    }
}

impl fmt::Display for DirectionalPanelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "directional panel error: {self:?}")
    }
}

impl std::error::Error for DirectionalPanelError {}

/// Which principal material plane of a 3-D orthotropic clear-wood lumber state
/// forms the mid-plane `(axis 1, axis 2)` of a 2-D plate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LumberPlatePlane {
    /// Flat-sawn / longitudinal-tangential plane: `(E_L, E_T, nu_LT, G_LT)`.
    LongitudinalTangential,
    /// Quarter-sawn / longitudinal-radial plane: `(E_L, E_R, nu_LR, G_LR)`.
    LongitudinalRadial,
}

/// Bind a resolved 3-D orthotropic lumber state (from
/// `fs_material::state_point::resolve_orthotropic_elastic_state_point_from_reference_ratios`)
/// into a continuum 2-D [`PlateSection`] on the declared material plane, with
/// grain axis `L` rotated counterclockwise by `grain_angle_rad` from mesh `+x`
/// toward `+y`.
///
/// # Errors
/// Refuses non-positive/non-finite thickness or angle, or an inadmissible
/// orthotropic section via [`PlateSection::orthotropic_plane_stress_at_angle`].
pub fn lumber_plate_section_from_resolved_state(
    state: &OrthotropicElasticStatePoint,
    plane: LumberPlatePlane,
    thickness_m: f64,
    grain_angle_rad: f64,
) -> Result<PlateSection, DirectionalPanelError> {
    if !thickness_m.is_finite() || thickness_m <= 0.0 {
        return Err(DirectionalPanelError::InvalidInput(
            "thickness_m must be finite and positive",
        ));
    }
    if !grain_angle_rad.is_finite() {
        return Err(DirectionalPanelError::InvalidInput(
            "grain_angle_rad must be finite",
        ));
    }
    let law = state.law();
    // fs-material OrthotropicElastic axis order: e = [E_L, E_R, E_T],
    // nu = [nu_LR, nu_LT, nu_RT], g = [G_LR, G_RT, G_LT].
    let (e1, e2, nu12, g12) = match plane {
        LumberPlatePlane::LongitudinalRadial => (law.e[0], law.e[1], law.nu[0], law.g[0]),
        LumberPlatePlane::LongitudinalTangential => (law.e[0], law.e[2], law.nu[1], law.g[2]),
    };
    let sec = PlateSection::orthotropic_plane_stress_at_angle(
        e1,
        e2,
        nu12,
        g12,
        thickness_m,
        state.density_kg_m3(),
        grain_angle_rad,
    )?;
    Ok(sec)
}

/// Exact analytical Navier simply-supported natural frequency `f_{m,n}` [Hz]
/// for a specially orthotropic (`D16 = D26 = 0`) rectangular plate of size
/// `a_m x b_m`.
///
/// ```text
///   f_{m,n} = (pi / 2) * sqrt( (D11 (m/a)^4 + 2 (D12 + 2 D33) (m/a)^2 (n/b)^2 + D22 (n/b)^4) / (rho h) )
/// ```
///
/// # Errors
/// Refuses non-positive dimensions, zero mode indices, or non-specially-orthotropic
/// sections (`|D16|` or `|D26|` > `1e-12 * max(D11, D22)`).
pub fn navier_ss_orthotropic_mode_hz(
    section: &PlateSection,
    a_m: f64,
    b_m: f64,
    m: usize,
    n: usize,
) -> Result<f64, DirectionalPanelError> {
    if !a_m.is_finite() || a_m <= 0.0 || !b_m.is_finite() || b_m <= 0.0 {
        return Err(DirectionalPanelError::InvalidInput(
            "plate dimensions a_m and b_m must be finite and positive",
        ));
    }
    if m == 0 || n == 0 {
        return Err(DirectionalPanelError::InvalidInput(
            "Navier mode indices m and n must be >= 1",
        ));
    }
    let scale = section.d[0].abs().max(section.d[4].abs()).max(1.0);
    if section.d[2].abs() > 1.0e-12 * scale || section.d[5].abs() > 1.0e-12 * scale {
        return Err(DirectionalPanelError::InvalidInput(
            "Navier closed-form formula requires specially orthotropic section (D16 = D26 = 0)",
        ));
    }
    let ma = (m as f64) / a_m;
    let nb = (n as f64) / b_m;
    let ma2 = ma * ma;
    let nb2 = nb * nb;
    let d11 = section.d[0];
    let d12 = section.d[1];
    let d22 = section.d[4];
    let d33 = section.d[8];
    let num = d11 * ma2 * ma2 + 2.0 * (d12 + 2.0 * d33) * ma2 * nb2 + d22 * nb2 * nb2;
    let areal_mass = section.density * section.thickness;
    if !num.is_finite() || num <= 0.0 || !areal_mass.is_finite() || areal_mass <= 0.0 {
        return Err(DirectionalPanelError::InvalidInput(
            "invalid Navier numerator or areal mass",
        ));
    }
    Ok(0.5 * PI * det::sqrt(num / areal_mass))
}

/// Exact analytical Navier simply-supported center deflection `w_max` [m]
/// under sinusoidal transverse pressure `p(x, y) = p0 * sin(pi x / a) * sin(pi y / b)`.
///
/// # Errors
/// Same admission checks as [`navier_ss_orthotropic_mode_hz`], plus finite `p0_pa`.
pub fn navier_ss_orthotropic_sinusoidal_deflection_m(
    section: &PlateSection,
    a_m: f64,
    b_m: f64,
    p0_pa: f64,
) -> Result<f64, DirectionalPanelError> {
    if !p0_pa.is_finite() {
        return Err(DirectionalPanelError::InvalidInput(
            "pressure amplitude p0_pa must be finite",
        ));
    }
    let f11 = navier_ss_orthotropic_mode_hz(section, a_m, b_m, 1, 1)?;
    let omega11 = 2.0 * PI * f11;
    let areal_mass = section.density * section.thickness;
    // Since omega11^2 = pi^4 * [D11/a^4 + 2(D12+2D33)/(a^2 b^2) + D22/b^4] / (rho h),
    // the denominator equals areal_mass * omega11^2 identically.
    Ok(p0_pa / (areal_mass * omega11 * omega11))
}

/// Exact analytical Navier extreme-fiber bending stresses `(sigma_xx_max, sigma_yy_max)` [Pa]
/// at the center `(a/2, b/2)` of a simply-supported specially orthotropic (or isotropic)
/// rectangular plate under sinusoidal transverse pressure
/// `p(x, y) = p0 * sin(pi x / a) * sin(pi y / b)`.
///
/// ```text
///   M_xx(a/2, b/2) = w_max * pi^2 * (D11 / a^2 + D12 / b^2)
///   M_yy(a/2, b/2) = w_max * pi^2 * (D12 / a^2 + D22 / b^2)
///   sigma_max      = 6 * M / h^2
/// ```
///
/// # Errors
/// Same admission checks as [`navier_ss_orthotropic_sinusoidal_deflection_m`].
pub fn navier_ss_orthotropic_sinusoidal_surface_stress_pa(
    section: &PlateSection,
    a_m: f64,
    b_m: f64,
    p0_pa: f64,
) -> Result<(f64, f64), DirectionalPanelError> {
    let w_max = navier_ss_orthotropic_sinusoidal_deflection_m(section, a_m, b_m, p0_pa)?;
    let pi2 = PI * PI;
    let inv_a2 = 1.0 / (a_m * a_m);
    let inv_b2 = 1.0 / (b_m * b_m);
    let m_xx = w_max * pi2 * (section.d[0] * inv_a2 + section.d[1] * inv_b2);
    let m_yy = w_max * pi2 * (section.d[1] * inv_a2 + section.d[4] * inv_b2);
    let inv_section_mod = 6.0 / (section.thickness * section.thickness);
    Ok((m_xx * inv_section_mod, m_yy * inv_section_mod))
}

/// Explicit comparison sizing policy for directional panel strips.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PanelSizingPolicy {
    /// Hold physical strip thickness equal to the panel's declared nominal thickness.
    FixedGeometry,
    /// Scale strip thickness to `target_areal_mass_kg_m2 / rho` so two panels
    /// are compared at identical areal mass `[kg / m^2]`.
    FixedArealMass {
        /// Target areal mass `[kg / m^2]` (`> 0`).
        target_areal_mass_kg_m2: f64,
    },
}

/// Explicit property/query binding to extract a 1-D directional panel strip
/// (`E_major`, `E_minor`, `density`, optional `G_planar`) from a compiled
/// `fs-matdb::NormalizedPack`.
#[derive(Debug, Clone)]
pub struct DirectionalPanelBinding {
    /// Human-readable product label.
    pub label: String,
    /// Compiled material pack.
    pub pack: NormalizedPack,
    /// Declared nominal panel thickness `[m]` (`> 0`).
    pub nominal_thickness_m: f64,
    /// Exact typed key for major-axis (`0°`) bending modulus `[Pa]`.
    pub major_modulus_key: PropertyKey,
    /// Query point for major-axis (`0°`) bending modulus.
    pub major_modulus_query: QueryPoint,
    /// Exact typed key for minor-axis (`90°`) bending modulus `[Pa]`.
    pub minor_modulus_key: PropertyKey,
    /// Query point for minor-axis (`90°`) bending modulus.
    pub minor_modulus_query: QueryPoint,
    /// Exact typed key for panel bulk density `[kg / m^3]`.
    pub density_key: PropertyKey,
    /// Query point for panel bulk density.
    pub density_query: QueryPoint,
    /// Optional rolling / planar shear modulus `(key, query)` `[Pa]` when the
    /// product card actually declares it (e.g. SmartPly OSB/4 `40 MPa`).
    pub planar_shear_modulus: Option<(PropertyKey, QueryPoint)>,
    /// Optional in-plane shear modulus `(key, query)` `[Pa]` (only present if a
    /// panel card actually measures 2-D in-plane twisting shear `G_12`).
    pub in_plane_shear_modulus: Option<(PropertyKey, QueryPoint)>,
    /// Optional in-plane Poisson ratio `(key, query)` `[1]` (only present if a
    /// panel card actually measures `nu_12`).
    pub in_plane_poisson_ratio: Option<(PropertyKey, QueryPoint)>,
    /// Selection policy forwarded to `fs-matdb`.
    pub selection: SelectionPolicy,
}

fn eval_panel_scalar(
    pack: &NormalizedPack,
    key: &PropertyKey,
    query: &QueryPoint,
    selection: SelectionPolicy,
    expected_dims: Dims,
    role: &'static str,
) -> Result<(f64, ContentHash), DirectionalPanelError> {
    let ans = pack
        .claims()
        .query_typed(key, query, selection)
        .map_err(|err| DirectionalPanelError::MatDbRefused {
            pack_id: pack.pack_id().to_string(),
            property: key.name().to_string(),
            reason: format!("{err}"),
        })?;
    let sample = &ans.evidence.value;
    if sample.dims != expected_dims {
        return Err(DirectionalPanelError::DimensionsMismatch {
            property: key.name().to_string(),
            expected: expected_dims,
            observed: sample.dims,
        });
    }
    if !sample.value.is_finite() || sample.value <= 0.0 {
        return Err(DirectionalPanelError::NonPositiveProperty {
            property: role,
            value: sample.value,
        });
    }
    Ok((sample.value, ans.receipt.content_hash()))
}

/// Resolved 1-D directional structural panel strip backed by a compiled
/// `fs-matdb::NormalizedPack`.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectionalPanelStrip {
    /// Caller label.
    pub label: String,
    /// Compiled pack identifier.
    pub pack_id: String,
    /// Canonical BLAKE3 hash of the compiled pack.
    pub pack_hash: ContentHash,
    /// Declared nominal thickness `[m]`.
    pub nominal_thickness_m: f64,
    /// Major-axis (`0°`) bending modulus `E_major` `[Pa]`.
    pub e_major_pa: f64,
    /// Minor-axis (`90°`) bending modulus `E_minor` `[Pa]`.
    pub e_minor_pa: f64,
    /// Bulk density `rho` `[kg / m^3]`.
    pub density_kg_m3: f64,
    /// Optional rolling / planar shear modulus `G_planar` `[Pa]`.
    pub g_planar_pa: Option<f64>,
    /// Optional measured 2-D in-plane shear modulus `G_12` `[Pa]`.
    pub g_in_plane_pa: Option<f64>,
    /// Optional measured 2-D in-plane Poisson ratio `nu_12` `[1]`.
    pub nu_in_plane: Option<f64>,
    /// Usage receipt hash for `E_major`.
    pub major_receipt_hash: ContentHash,
    /// Usage receipt hash for `E_minor`.
    pub minor_receipt_hash: ContentHash,
    /// Usage receipt hash for `density`.
    pub density_receipt_hash: ContentHash,
    /// Usage receipt hash for `G_planar`, if declared.
    pub planar_shear_receipt_hash: Option<ContentHash>,
}

/// Single-axis (`Major` or `Minor`) 3-point bending and fundamental vibration
/// result for a simply-supported directional panel strip.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StripAxisResponse {
    /// Effective bending modulus `E` `[Pa]`.
    pub modulus_pa: f64,
    /// Bending rigidity `E * I = E * b * h^3 / 12` `[N * m^2]`.
    pub bending_rigidity_n_m2: f64,
    /// Euler-Bernoulli center deflection `F L^3 / (48 E I)` `[m]`.
    pub eb_deflection_m: f64,
    /// Timoshenko rolling-shear center deflection `F L / (4 kappa G_r A)` `[m]`,
    /// present ONLY when the compiled pack declares `G_planar`.
    pub shear_deflection_m: Option<f64>,
    /// Total center deflection `eb_deflection_m + shear_deflection_m.unwrap_or(0.0)` `[m]`.
    pub total_deflection_m: f64,
    /// External work `0.5 * F * total_deflection_m` `[J]`.
    pub external_work_j: f64,
    /// Internal elastic strain energy `U_bend + U_shear` `[J]`.
    pub strain_energy_j: f64,
    /// Relative work-energy conservation defect `|W - U| / max(|W|, 1e-30)`.
    pub relative_energy_defect: f64,
    /// Euler-Bernoulli simply-supported fundamental natural frequency `[Hz]`.
    pub eb_fundamental_hz: f64,
    /// Timoshenko shear-corrected fundamental natural frequency `[Hz]`, present
    /// ONLY when `G_planar` is declared on the compiled pack.
    pub timoshenko_fundamental_hz: Option<f64>,
}

/// Complete Major vs Minor directional strip comparison report.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectionalStripReport {
    /// Product label.
    pub label: String,
    /// Compiled pack identifier.
    pub pack_id: String,
    /// Compiled pack BLAKE3 hash.
    pub pack_hash: ContentHash,
    /// Sizing policy applied.
    pub sizing_policy: PanelSizingPolicy,
    /// Effective strip thickness used `[m]`.
    pub effective_thickness_m: f64,
    /// True if `effective_thickness_m` matches the pack's declared nominal thickness.
    pub matches_declared_thickness: bool,
    /// Strip span `L` `[m]`.
    pub span_m: f64,
    /// Strip width `b` `[m]`.
    pub width_m: f64,
    /// Applied center point load `F` `[N]`.
    pub center_load_n: f64,
    /// Areal mass `rho * effective_thickness_m` `[kg / m^2]`.
    pub areal_mass_kg_m2: f64,
    /// Total strip mass `rho * b * effective_thickness_m * L` `[kg]`.
    pub strip_mass_kg: f64,
    /// Major-axis (`0°`, parallel to face grain / major strand axis) response.
    pub major: StripAxisResponse,
    /// Minor-axis (`90°`, perpendicular to face grain / minor strand axis) response.
    pub minor: StripAxisResponse,
    /// Stiffness anisotropy ratio `E_major / E_minor`.
    pub modulus_anisotropy_ratio: f64,
    /// Deflection ratio `delta_minor / delta_major`.
    pub deflection_anisotropy_ratio: f64,
    /// Fundamental frequency ratio `f1_major / f1_minor`.
    pub frequency_anisotropy_ratio: f64,
}

impl DirectionalPanelStrip {
    /// Resolve all declared directional strip properties from a compiled
    /// `fs-matdb::NormalizedPack`.
    ///
    /// # Errors
    /// Refuses missing/out-of-domain claims, unit mismatches, or non-positive
    /// geometry/properties.
    pub fn resolve(binding: &DirectionalPanelBinding) -> Result<Self, DirectionalPanelError> {
        if binding.label.trim().is_empty() {
            return Err(DirectionalPanelError::InvalidInput(
                "panel label must be non-empty",
            ));
        }
        if !binding.nominal_thickness_m.is_finite() || binding.nominal_thickness_m <= 0.0 {
            return Err(DirectionalPanelError::InvalidInput(
                "nominal_thickness_m must be finite and positive",
            ));
        }

        let (e_major_pa, major_receipt_hash) = eval_panel_scalar(
            &binding.pack,
            &binding.major_modulus_key,
            &binding.major_modulus_query,
            binding.selection,
            MODULUS_DIMS,
            "major_bending_modulus",
        )?;
        let (e_minor_pa, minor_receipt_hash) = eval_panel_scalar(
            &binding.pack,
            &binding.minor_modulus_key,
            &binding.minor_modulus_query,
            binding.selection,
            MODULUS_DIMS,
            "minor_bending_modulus",
        )?;
        let (density_kg_m3, density_receipt_hash) = eval_panel_scalar(
            &binding.pack,
            &binding.density_key,
            &binding.density_query,
            binding.selection,
            DENSITY_DIMS,
            "density",
        )?;

        let (g_planar_pa, planar_shear_receipt_hash) =
            if let Some((ref key, ref query)) = binding.planar_shear_modulus {
                let (val, hash) = eval_panel_scalar(
                    &binding.pack,
                    key,
                    query,
                    binding.selection,
                    MODULUS_DIMS,
                    "planar_shear_modulus",
                )?;
                (Some(val), Some(hash))
            } else {
                (None, None)
            };

        let g_in_plane_pa = if let Some((ref key, ref query)) = binding.in_plane_shear_modulus {
            let (val, _) = eval_panel_scalar(
                &binding.pack,
                key,
                query,
                binding.selection,
                MODULUS_DIMS,
                "in_plane_shear_modulus",
            )?;
            Some(val)
        } else {
            None
        };

        let nu_in_plane = if let Some((ref key, ref query)) = binding.in_plane_poisson_ratio {
            let ans = binding
                .pack
                .claims()
                .query_typed(key, query, binding.selection)
                .map_err(|err| DirectionalPanelError::MatDbRefused {
                    pack_id: binding.pack.pack_id().to_string(),
                    property: key.name().to_string(),
                    reason: format!("{err}"),
                })?;
            let sample = &ans.evidence.value;
            if sample.dims != Dims::NONE {
                return Err(DirectionalPanelError::DimensionsMismatch {
                    property: key.name().to_string(),
                    expected: Dims::NONE,
                    observed: sample.dims,
                });
            }
            if !sample.value.is_finite() {
                return Err(DirectionalPanelError::InvalidInput(
                    "in_plane_poisson_ratio must be finite",
                ));
            }
            Some(sample.value)
        } else {
            None
        };

        Ok(Self {
            label: binding.label.clone(),
            pack_id: binding.pack.pack_id().to_string(),
            pack_hash: binding.pack.content_hash(),
            nominal_thickness_m: binding.nominal_thickness_m,
            e_major_pa,
            e_minor_pa,
            density_kg_m3,
            g_planar_pa,
            g_in_plane_pa,
            nu_in_plane,
            major_receipt_hash,
            minor_receipt_hash,
            density_receipt_hash,
            planar_shear_receipt_hash,
        })
    }

    /// Attempt to promote this panel strip into a 2-D continuum orthotropic
    /// [`PlateSection`] at `angle_rad`.
    ///
    /// **Fail-closed contract:** refuses with
    /// [`DirectionalPanelError::InsufficientConstantsFor2DPlate`] whenever the
    /// compiled panel card lacks measured in-plane shear modulus `G_12` or
    /// Poisson ratio `nu_12`. Never invents missing 2-D elastic constants.
    ///
    /// # Errors
    /// Returns [`DirectionalPanelError::InsufficientConstantsFor2DPlate`] for
    /// 1-D bending-only plywood/OSB cards, or [`DirectionalPanelError::Plate`]
    /// if the constants violate positive-definiteness.
    pub fn try_into_2d_plate_section(
        &self,
        angle_rad: f64,
    ) -> Result<PlateSection, DirectionalPanelError> {
        let Some(g12) = self.g_in_plane_pa else {
            return Err(DirectionalPanelError::InsufficientConstantsFor2DPlate {
                pack_id: self.pack_id.clone(),
                missing: "in-plane twisting shear modulus G_12 (cannot claim 2-D continuum plate from 1-D bending strip data)",
            });
        };
        let Some(nu12) = self.nu_in_plane else {
            return Err(DirectionalPanelError::InsufficientConstantsFor2DPlate {
                pack_id: self.pack_id.clone(),
                missing: "in-plane Poisson ratio nu_12 (cannot claim 2-D continuum plate from 1-D bending strip data)",
            });
        };
        let sec = PlateSection::orthotropic_plane_stress_at_angle(
            self.e_major_pa,
            self.e_minor_pa,
            nu12,
            g12,
            self.nominal_thickness_m,
            self.density_kg_m3,
            angle_rad,
        )?;
        Ok(sec)
    }

    /// Evaluate Major (`0°`) vs Minor (`90°`) simply-supported 3-point bending
    /// and fundamental vibration response for a strip of `span_m x width_m`
    /// under `center_load_n` [N] using `sizing_policy`.
    ///
    /// # Errors
    /// Refuses non-positive/non-finite span, width, load, or target areal mass.
    pub fn evaluate_strip_bending(
        &self,
        span_m: f64,
        width_m: f64,
        center_load_n: f64,
        sizing_policy: PanelSizingPolicy,
    ) -> Result<DirectionalStripReport, DirectionalPanelError> {
        if !span_m.is_finite() || span_m <= 0.0 {
            return Err(DirectionalPanelError::InvalidInput(
                "span_m must be finite and positive",
            ));
        }
        if !width_m.is_finite() || width_m <= 0.0 {
            return Err(DirectionalPanelError::InvalidInput(
                "width_m must be finite and positive",
            ));
        }
        if !center_load_n.is_finite() || center_load_n <= 0.0 {
            return Err(DirectionalPanelError::InvalidInput(
                "center_load_n must be finite and positive",
            ));
        }

        let effective_thickness_m = match sizing_policy {
            PanelSizingPolicy::FixedGeometry => self.nominal_thickness_m,
            PanelSizingPolicy::FixedArealMass {
                target_areal_mass_kg_m2,
            } => {
                if !target_areal_mass_kg_m2.is_finite() || target_areal_mass_kg_m2 <= 0.0 {
                    return Err(DirectionalPanelError::InvalidInput(
                        "target_areal_mass_kg_m2 must be finite and positive",
                    ));
                }
                target_areal_mass_kg_m2 / self.density_kg_m3
            }
        };

        let area_section = width_m * effective_thickness_m;
        let inertia_m4 =
            width_m * effective_thickness_m * effective_thickness_m * effective_thickness_m / 12.0;
        let linear_mass = self.density_kg_m3 * area_section;
        let l2 = span_m * span_m;
        let l3 = l2 * span_m;

        let eval_axis = |e_pa: f64| -> StripAxisResponse {
            let ei = e_pa * inertia_m4;
            let eb_deflection_m = center_load_n * l3 / (48.0 * ei);
            let shear_deflection_m = self.g_planar_pa.map(|g_r| {
                center_load_n * span_m / (4.0 * RECTANGULAR_SHEAR_KAPPA * g_r * area_section)
            });
            let total_deflection_m = eb_deflection_m + shear_deflection_m.unwrap_or(0.0);
            let external_work_j = 0.5 * center_load_n * total_deflection_m;
            // Internal elastic strain energy:
            //   U_bend = integral_0^L M(x)^2 / (2 EI) dx = F^2 L^3 / (96 EI) = 0.5 * F * delta_eb
            //   U_shear = integral_0^L V(x)^2 / (2 kappa G_r A) dx = F^2 L / (8 kappa G_r A) = 0.5 * F * delta_shear
            let u_bend = (center_load_n * center_load_n * l3) / (96.0 * ei);
            let u_shear = self.g_planar_pa.map_or(0.0, |g_r| {
                (center_load_n * center_load_n * span_m)
                    / (8.0 * RECTANGULAR_SHEAR_KAPPA * g_r * area_section)
            });
            let strain_energy_j = u_bend + u_shear;
            let relative_energy_defect =
                (external_work_j - strain_energy_j).abs() / external_work_j.abs().max(1.0e-30);

            let eb_fundamental_hz = (0.5 * PI / l2) * det::sqrt(ei / linear_mass);
            let timoshenko_fundamental_hz = self.g_planar_pa.map(|g_r| {
                let shear_ratio = (PI * PI * ei) / (RECTANGULAR_SHEAR_KAPPA * g_r * area_section * l2);
                eb_fundamental_hz / det::sqrt(1.0 + shear_ratio)
            });

            StripAxisResponse {
                modulus_pa: e_pa,
                bending_rigidity_n_m2: ei,
                eb_deflection_m,
                shear_deflection_m,
                total_deflection_m,
                external_work_j,
                strain_energy_j,
                relative_energy_defect,
                eb_fundamental_hz,
                timoshenko_fundamental_hz,
            }
        };

        let major = eval_axis(self.e_major_pa);
        let minor = eval_axis(self.e_minor_pa);
        let matches_declared_thickness =
            (effective_thickness_m - self.nominal_thickness_m).abs()
                <= 1.0e-12 * self.nominal_thickness_m;

        Ok(DirectionalStripReport {
            label: self.label.clone(),
            pack_id: self.pack_id.clone(),
            pack_hash: self.pack_hash,
            sizing_policy,
            effective_thickness_m,
            matches_declared_thickness,
            span_m,
            width_m,
            center_load_n,
            areal_mass_kg_m2: self.density_kg_m3 * effective_thickness_m,
            strip_mass_kg: linear_mass * span_m,
            modulus_anisotropy_ratio: self.e_major_pa / self.e_minor_pa,
            deflection_anisotropy_ratio: minor.total_deflection_m / major.total_deflection_m,
            frequency_anisotropy_ratio: major.eb_fundamental_hz / minor.eb_fundamental_hz,
            major,
            minor,
        })
    }
}
