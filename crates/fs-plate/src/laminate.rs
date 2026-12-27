//! Sourced multi-ply Classical Laminate Theory (CLT) and First-Order Shear
//! Deformation (FSDT) laminate homogenizer and structural consumer
//! (`frankensim-7sga6.5.5` A05 GFRP/CFRP laminates & `frankensim-7sga6.4.7` B07
//! LVL/glulam/CLT engineered wood laminates).
//!
//! # Physics & Provenance Discipline
//!
//! - **Exact Classical Laminate Theory (`[A, B, D]`):** integrates each ply's
//!   rotated plane-stress reduced stiffness `Q_bar(theta) = T(theta)^T Q T(theta)`
//!   through the laminate thickness `z in [-h/2, +h/2]` using cancellation-free
//!   midpoint formulas `A = sum t_k Q_bar_k`, `B = sum t_k z_m,k Q_bar_k`,
//!   `D = sum t_k (z_m,k^2 + t_k^2 / 12) Q_bar_k`, matching `fs-plate`'s exact
//!   Voigt curvature sign convention (`k_material = T k_mesh`).
//! - **No silent Poisson-ratio defaults:** packs that omit `nu_12` (for example
//!   NCAMP MTM45-1/6781 S-2 glass fabric) are **refused** by
//!   [`resolve_ply_from_pack`] when a single-point orthotropic continuum ply is
//!   requested. Callers may either bind a measured `nu_12` claim (e.g. NCAMP
//!   Hexcel IM7/8552 CFRP `nu_lr = 0.316`) or request an explicit sensitivity
//!   bracket via [`resolve_ply_sensitivity_bracket`] over a caller-declared
//!   admissible `[nu12_min, nu12_max]` interval.
//! - **No silent unsymmetric plate reduction:** converting a laminate into a
//!   continuum 2-D [`PlateSection`] for DKT FEM bending/modal analysis succeeds
//!   only for symmetric laminates (`||B|| == 0` to roundoff) and refuses
//!   unsymmetric layups with [`LaminateError::UnsymmetricLaminateForPlateSection`].
//! - **Compatible loading-mode checks only:** strength-ratio checks operate
//!   strictly on explicitly measured loading modes (e.g. axis-1 tension,
//!   axis-2 tension, 0.2%-offset shear, 5%-strain shear) and refuse compression
//!   or unmeasured failure modes rather than inventing a universal laminate
//!   failure law.
//! - **Deterministic & safe:** `#![forbid(unsafe_code)]`, deterministic
//!   `fs_math::det` trigonometry/roots, zero `HashMap`, zero `.unwrap()`.

#![forbid(unsafe_code)]

use core::fmt;

use fs_blake3::{ContentHash, hash_bytes};
use fs_matdb::{NormalizedPack, PropertyKey, QueryPoint, SelectionPolicy};
use fs_material::state_point::OrthotropicElasticStatePoint;
use fs_math::det;
use fs_qty::Dims;

use crate::directional_panel::LumberPlatePlane;
use crate::{PlateError, PlateSection};

/// Exact SI dimensions for elastic/shear modulus and stress `[Pa = m^-1 kg s^-2]`.
pub const MODULUS_DIMS: Dims = Dims([-1, 1, -2, 0, 0, 0]);

/// Exact SI dimensions for mass density `[kg / m^3 = m^-3 kg]`.
pub const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);

/// Exact SI dimensions for linear thermal expansion coefficient `[K^-1]`.
pub const CTE_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);

/// Default Reissner-Mindlin rectangular shear correction factor `5 / 6`.
pub const DEFAULT_FSDT_SHEAR_KAPPA: f64 = 5.0 / 6.0;

/// Typed refusal surface for sourced multi-ply laminate construction and solves.
#[derive(Debug, Clone, PartialEq)]
pub enum LaminateError {
    /// Non-finite, non-positive, or empty geometry/layup/load parameter.
    InvalidInput(&'static str),
    /// Compiled `fs-matdb` pack refused a property query (wrong temperature,
    /// conditioning/moisture, cure cycle, ply count, fiber volume, ambiguity, or
    /// missing claim).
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
    /// Evaluated physical property violated its positivity/finiteness domain.
    InvalidPropertyValue {
        /// Property role.
        property: &'static str,
        /// Observed value.
        value: f64,
    },
    /// Ply reduced stiffness violates thermodynamic definiteness
    /// (`1 - nu12 * nu21 <= 0` where `nu21 = nu12 * E2 / E1`).
    IndefiniteReducedStiffness {
        /// Ply label.
        ply_label: String,
        /// Observed `1 - nu12 * nu21`.
        denominator: f64,
    },
    /// Attempted to resolve a single-point continuum orthotropic ply without a
    /// measured `nu_12` claim (refusing silent default Poisson ratio).
    MissingPoissonRatio {
        /// Source pack identifier.
        pack_id: String,
    },
    /// Attempted to convert an unsymmetric laminate (`B != 0`) directly into a
    /// uncoupled pure-bending 2-D [`PlateSection`].
    UnsymmetricLaminateForPlateSection {
        /// Relative coupling norm `||B||_F / sqrt(||A||_F * ||D||_F)`.
        relative_coupling_norm: f64,
    },
    /// Requested FSDT transverse/rolling-shear stiffness when one or more plies
    /// do not declare `(G13, G23)`.
    MissingTransverseShearModulus {
        /// Zero-based ply index lacking transverse shear moduli.
        ply_index: usize,
        /// Ply label.
        ply_label: String,
    },
    /// Requested thermal resultant or thermal-expansion solve when one or more
    /// plies do not declare `(alpha_1, alpha_2)`.
    MissingThermalExpansion {
        /// Zero-based ply index lacking directional CTE.
        ply_index: usize,
        /// Ply label.
        ply_label: String,
    },
    /// Linear 6x6 `[A, B; B, D]` or 3x3 stiffness solve encountered a singular
    /// or ill-conditioned matrix.
    SingularStiffnessMatrix(&'static str),
    /// Requested a ply stress-limit check for a loading mode that was not
    /// measured on that ply (or had opposite sign, e.g. compression against a
    /// tension-only measurement).
    UnsupportedStrengthMode {
        /// Ply label.
        ply_label: String,
        /// Explanation of the missing or incompatible strength mode.
        reason: &'static str,
    },
    /// Underlying `fs-plate` section error.
    Plate(PlateError),
}

impl From<PlateError> for LaminateError {
    fn from(err: PlateError) -> Self {
        Self::Plate(err)
    }
}

impl fmt::Display for LaminateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "laminate error: {self:?}")
    }
}

impl std::error::Error for LaminateError {}

/// Optional measured loading-mode limits on a ply. Each entry preserves its
/// distinct physical meaning; strain-limited or offset shear stresses are never
/// relabeled as ultimate shear failure strengths.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PlyModeLimits {
    /// Measured axis-1 (longitudinal / warp) tensile strength `[Pa]`.
    pub axis1_tensile_strength_pa: Option<f64>,
    /// Measured axis-2 (transverse / fill) tensile strength `[Pa]`.
    pub axis2_tensile_strength_pa: Option<f64>,
    /// Measured in-plane shear stress at 0.2% offset `[Pa]` (not ultimate failure).
    pub shear_stress_02_percent_offset_pa: Option<f64>,
    /// Measured in-plane shear stress at 5% engineering strain `[Pa]` (not ultimate failure).
    pub shear_stress_5_percent_strain_pa: Option<f64>,
}

/// Explicitly named loading mode for compatible ply stress-ratio checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlyStrengthMode {
    /// Positive `sigma_1 > 0` compared only against measured axis-1 tensile strength.
    Axis1Tension,
    /// Positive `sigma_2 > 0` compared only against measured axis-2 tensile strength.
    Axis2Tension,
    /// `|tau_12|` compared only against measured 0.2%-offset shear stress.
    InPlaneShearOffset02Percent,
    /// `|tau_12|` compared only against measured 5%-strain shear stress.
    InPlaneShearAt5PercentStrain,
}

/// Declared provenance of `nu_12` on a resolved ply.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PoissonProvenance {
    /// Directly evaluated from a compiled `fs-matdb` claim.
    MeasuredFromPack,
    /// Explicit caller-declared sensitivity-envelope endpoint (never a silent default).
    ExplicitSensitivityEndpoint {
        /// Lower bound of the declared sensitivity interval.
        nu12_min: f64,
        /// Upper bound of the declared sensitivity interval.
        nu12_max: f64,
    },
}

/// Complete, validated orthotropic plane-stress lamina properties in the ply's
/// principal material frame `(1, 2, 12)`.
#[derive(Debug, Clone, PartialEq)]
pub struct OrthotropicPlySpec {
    /// Human-readable material/condition label.
    pub label: String,
    /// Source pack identifier (or `"direct"` when constructed analytically).
    pub source_pack_id: String,
    /// Principal axis-1 (fiber / warp / major grain) modulus `E_1` `[Pa]`.
    pub e1_pa: f64,
    /// Principal axis-2 (transverse / fill / cross grain) modulus `E_2` `[Pa]`.
    pub e2_pa: f64,
    /// Major in-plane Poisson ratio `nu_12` (`nu_21 = nu_12 * E_2 / E_1`).
    pub nu12: f64,
    /// Provenance of `nu_12`.
    pub poisson_provenance: PoissonProvenance,
    /// In-plane shear modulus `G_12` `[Pa]`.
    pub g12_pa: f64,
    /// Mass density `rho` `[kg / m^3]`.
    pub density_kg_m3: f64,
    /// Optional out-of-plane / rolling shear moduli `(G_13, G_23)` `[Pa]` for FSDT.
    pub transverse_shear_pa: Option<(f64, f64)>,
    /// Optional directional linear thermal expansion `(alpha_1, alpha_2)` `[K^-1]`.
    pub thermal_expansion_per_k: Option<(f64, f64)>,
    /// Optional measured compatible loading-mode limits.
    pub mode_limits: PlyModeLimits,
    /// Content hashes of every `fs-matdb` receipt used to construct this ply.
    pub receipt_hashes: Vec<ContentHash>,
}

impl OrthotropicPlySpec {
    /// Dimensionless Zener cubic elastic anisotropy ratio
    /// `A = 2 * C_44 / (C_11 - C_12)`. Equals `1.0` for an isotropic solid and
    /// `~1.5635` for single-crystal silicon at 25 °C.
    pub fn zener_anisotropy_ratio(
        c11_pa: f64,
        c12_pa: f64,
        c44_pa: f64,
    ) -> Result<f64, LaminateError> {
        if !c11_pa.is_finite()
            || !c12_pa.is_finite()
            || !c44_pa.is_finite()
            || c11_pa <= 0.0
            || c44_pa <= 0.0
            || c11_pa - c12_pa <= 0.0
            || c11_pa + 2.0 * c12_pa <= 0.0
        {
            return Err(LaminateError::InvalidInput(
                "cubic constants (C11, C12, C44) must satisfy Born stability: C11>0, C44>0, C11-C12>0, C11+2*C12>0",
            ));
        }
        Ok((2.0 * c44_pa) / (c11_pa - c12_pa))
    }

    /// Construct a `(001)` cubic-crystal wafer ply aligned with `[100]`/`[010]`
    /// axes from Born-stable cubic stiffness constants `(C11, C12, C44)` `[Pa]`
    /// and mass density `[kg / m^3]`.
    ///
    /// Exact plane-stress reduction (`sigma_33 = 0`):
    /// - `E_<100> = (C11 - C12) * (C11 + 2 C12) / (C11 + C12)`
    /// - `nu_<100> = C12 / (C11 + C12)`
    /// - `G_<100> = C44`, `G_13 = G_23 = C44`
    ///
    /// Rotating this ply by `45 deg` (`FRAC_PI_4`) via [`LaminateLayup::rotated`]
    /// yields the exact `<110>` crystallographic wafer response.
    #[allow(clippy::too_many_arguments)]
    pub fn from_cubic_crystal_001_wafer(
        label: String,
        source_pack_id: String,
        c11_pa: f64,
        c12_pa: f64,
        c44_pa: f64,
        density_kg_m3: f64,
        thermal_expansion_per_k: Option<(f64, f64)>,
        receipt_hashes: Vec<ContentHash>,
    ) -> Result<Self, LaminateError> {
        let _zener = Self::zener_anisotropy_ratio(c11_pa, c12_pa, c44_pa)?;
        let c11_plus_c12 = c11_pa + c12_pa;
        if !c11_plus_c12.is_finite() || c11_plus_c12 <= 0.0 {
            return Err(LaminateError::InvalidInput("C11 + C12 must be positive"));
        }
        let e_100 = (c11_pa - c12_pa) * (c11_pa + 2.0 * c12_pa) / c11_plus_c12;
        let nu_100 = c12_pa / c11_plus_c12;
        let spec = Self {
            label,
            source_pack_id,
            e1_pa: e_100,
            e2_pa: e_100,
            nu12: nu_100,
            poisson_provenance: PoissonProvenance::MeasuredFromPack,
            g12_pa: c44_pa,
            density_kg_m3,
            transverse_shear_pa: Some((c44_pa, c44_pa)),
            thermal_expansion_per_k,
            mode_limits: PlyModeLimits::default(),
            receipt_hashes,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Verify exact cubic symmetry on a resolved 6x6 stiffness matrix
    /// (Voigt order `xx, yy, zz, yz, zx, xy` from
    /// `fs_material::state_point::resolve_elastic_tensor_state_point`) and
    /// reduce it to a `(001)` wafer ply. Refuses non-cubic or asymmetric matrices.
    pub fn from_resolved_cubic_elastic_tensor(
        label: String,
        source_pack_id: String,
        stiffness_pa: &[[f64; 6]; 6],
        density_kg_m3: f64,
        thermal_expansion_per_k: Option<(f64, f64)>,
        receipt_hashes: Vec<ContentHash>,
    ) -> Result<Self, LaminateError> {
        let c11 = stiffness_pa[0][0];
        let c12 = stiffness_pa[0][1];
        let c44 = stiffness_pa[3][3];
        if !c11.is_finite() || c11 <= 0.0 {
            return Err(LaminateError::InvalidInput(
                "cubic stiffness matrix C11 must be finite and positive",
            ));
        }
        let tol = 1.0e-12 * c11;
        for row in 0..6 {
            for col in 0..6 {
                let expected = if row < 3 && col < 3 {
                    if row == col { c11 } else { c12 }
                } else if row == col {
                    c44
                } else {
                    0.0
                };
                if !stiffness_pa[row][col].is_finite()
                    || (stiffness_pa[row][col] - expected).abs() > tol
                {
                    return Err(LaminateError::InvalidInput(
                        "6x6 elastic stiffness tensor does not satisfy cubic crystal symmetry",
                    ));
                }
            }
        }
        Self::from_cubic_crystal_001_wafer(
            label,
            source_pack_id,
            c11,
            c12,
            c44,
            density_kg_m3,
            thermal_expansion_per_k,
            receipt_hashes,
        )
    }

    /// Construct an orthotropic ply (including true out-of-plane / rolling
    /// shear `(G_13, G_23)`) from a resolved 3-D orthotropic timber state
    /// (`fs_material::state_point::OrthotropicElasticStatePoint`) on the
    /// declared mid-plane (`LongitudinalTangential` for flat-sawn CLT/glulam or
    /// `LongitudinalRadial` for quarter-sawn laminations).
    pub fn from_resolved_orthotropic_state(
        label: String,
        source_pack_id: String,
        state: &OrthotropicElasticStatePoint,
        plane: LumberPlatePlane,
        thermal_expansion_per_k: Option<(f64, f64)>,
        receipt_hashes: Vec<ContentHash>,
    ) -> Result<Self, LaminateError> {
        let law = state.law();
        // fs-material OrthotropicElastic axis order: e = [E_L, E_R, E_T],
        // nu = [nu_LR, nu_LT, nu_RT], g = [G_LR, G_RT, G_LT].
        let (e1, e2, nu12, g12, g13, g23) = match plane {
            LumberPlatePlane::LongitudinalTangential => {
                (law.e[0], law.e[2], law.nu[1], law.g[2], law.g[0], law.g[1])
            }
            LumberPlatePlane::LongitudinalRadial => {
                (law.e[0], law.e[1], law.nu[0], law.g[0], law.g[2], law.g[1])
            }
        };
        let spec = Self {
            label,
            source_pack_id,
            e1_pa: e1,
            e2_pa: e2,
            nu12,
            poisson_provenance: PoissonProvenance::MeasuredFromPack,
            g12_pa: g12,
            density_kg_m3: state.density_kg_m3(),
            transverse_shear_pa: Some((g13, g23)),
            thermal_expansion_per_k,
            mode_limits: PlyModeLimits::default(),
            receipt_hashes,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validate finiteness, positivity, and thermodynamic reduced-stiffness
    /// definiteness (`1 - nu_12 * nu_21 > 0`).
    pub fn validate(&self) -> Result<(), LaminateError> {
        if self.label.trim().is_empty() {
            return Err(LaminateError::InvalidInput("ply label must be non-empty"));
        }
        for (name, val) in [
            ("e1_pa", self.e1_pa),
            ("e2_pa", self.e2_pa),
            ("g12_pa", self.g12_pa),
            ("density_kg_m3", self.density_kg_m3),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(LaminateError::InvalidPropertyValue {
                    property: name,
                    value: val,
                });
            }
        }
        if !self.nu12.is_finite() {
            return Err(LaminateError::InvalidPropertyValue {
                property: "nu12",
                value: self.nu12,
            });
        }
        let nu21 = self.nu12 * (self.e2_pa / self.e1_pa);
        let denom = 1.0 - self.nu12 * nu21;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(LaminateError::IndefiniteReducedStiffness {
                ply_label: self.label.clone(),
                denominator: denom,
            });
        }
        if let Some((g13, g23)) = self.transverse_shear_pa {
            if !g13.is_finite() || g13 <= 0.0 {
                return Err(LaminateError::InvalidPropertyValue {
                    property: "g13_pa",
                    value: g13,
                });
            }
            if !g23.is_finite() || g23 <= 0.0 {
                return Err(LaminateError::InvalidPropertyValue {
                    property: "g23_pa",
                    value: g23,
                });
            }
        }
        if let Some((a1, a2)) = self.thermal_expansion_per_k {
            if !a1.is_finite() {
                return Err(LaminateError::InvalidPropertyValue {
                    property: "alpha1_per_k",
                    value: a1,
                });
            }
            if !a2.is_finite() {
                return Err(LaminateError::InvalidPropertyValue {
                    property: "alpha2_per_k",
                    value: a2,
                });
            }
        }
        for (name, opt) in [
            ("axis1_tensile_strength_pa", self.mode_limits.axis1_tensile_strength_pa),
            ("axis2_tensile_strength_pa", self.mode_limits.axis2_tensile_strength_pa),
            (
                "shear_stress_02_percent_offset_pa",
                self.mode_limits.shear_stress_02_percent_offset_pa,
            ),
            (
                "shear_stress_5_percent_strain_pa",
                self.mode_limits.shear_stress_5_percent_strain_pa,
            ),
        ] {
            if let Some(v) = opt {
                if !v.is_finite() || v <= 0.0 {
                    return Err(LaminateError::InvalidPropertyValue {
                        property: name,
                        value: v,
                    });
                }
            }
        }
        Ok(())
    }

    /// Principal-axis plane-stress reduced stiffness matrix `Q` (3x3 symmetric,
    /// row-major `[Q11, Q12, 0, Q12, Q22, 0, 0, 0, Q66]`).
    pub fn reduced_stiffness_q(&self) -> Result<[f64; 9], LaminateError> {
        self.validate()?;
        let nu21 = self.nu12 * (self.e2_pa / self.e1_pa);
        let denom = 1.0 - self.nu12 * nu21;
        let q11 = self.e1_pa / denom;
        let q22 = self.e2_pa / denom;
        let q12 = self.nu12 * self.e2_pa / denom;
        let q66 = self.g12_pa;
        if [q11, q22, q12, q66].iter().any(|v| !v.is_finite()) {
            return Err(LaminateError::InvalidInput(
                "reduced stiffness matrix Q overflowed",
            ));
        }
        Ok([q11, q12, 0.0, q12, q22, 0.0, 0.0, 0.0, q66])
    }

    /// Engineering strain transformation matrix `T(angle_rad)` satisfying
    /// `eps_material = T * eps_mesh`, matching `PlateSection::orthotropic_plane_stress_at_angle`.
    pub fn strain_transform_t(angle_rad: f64) -> Result<[[f64; 3]; 3], LaminateError> {
        if !angle_rad.is_finite() {
            return Err(LaminateError::InvalidInput(
                "ply angle_rad must be finite",
            ));
        }
        let (s, c) = if angle_rad == 0.0 {
            (0.0, 1.0)
        } else {
            det::sin_cos(angle_rad)
        };
        let cc = c * c;
        let ss = s * s;
        let cs = c * s;
        Ok([
            [cc, ss, cs],
            [ss, cc, -cs],
            [-2.0 * cs, 2.0 * cs, cc - ss],
        ])
    }

    /// Transformed reduced stiffness `Q_bar(angle_rad) = T^T Q T` (3x3 symmetric,
    /// row-major) in the mesh `(x, y, xy)` frame.
    pub fn transformed_stiffness_q_bar(&self, angle_rad: f64) -> Result<[f64; 9], LaminateError> {
        let q = self.reduced_stiffness_q()?;
        if angle_rad == 0.0 {
            return Ok(q);
        }
        let t = Self::strain_transform_t(angle_rad)?;
        let mut q_bar = [0.0; 9];
        for i in 0..3 {
            for j in i..3 {
                let mut acc = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        acc += t[a][i] * q[3 * a + b] * t[b][j];
                    }
                }
                q_bar[3 * i + j] = acc;
                q_bar[3 * j + i] = acc;
            }
        }
        if q_bar.iter().any(|v| !v.is_finite()) {
            return Err(LaminateError::InvalidInput(
                "transformed reduced stiffness Q_bar overflowed",
            ));
        }
        Ok(q_bar)
    }

    /// Exact 1-D off-axis uniaxial engineering tensile modulus `E_x(theta)`
    /// computed directly from compliance `(Q_bar^{-1})_{11}^{-1}`:
    /// `1/E_x(theta) = c^4/E1 + (1/G12 - 2*nu12/E1)*s^2*c^2 + s^4/E2`.
    pub fn off_axis_young_modulus_pa(&self, angle_rad: f64) -> Result<f64, LaminateError> {
        self.validate()?;
        if !angle_rad.is_finite() {
            return Err(LaminateError::InvalidInput("angle_rad must be finite"));
        }
        let (s, c) = if angle_rad == 0.0 {
            (0.0, 1.0)
        } else {
            det::sin_cos(angle_rad)
        };
        let c2 = c * c;
        let s2 = s * s;
        let inv_ex = (c2 * c2) / self.e1_pa
            + (1.0 / self.g12_pa - 2.0 * self.nu12 / self.e1_pa) * s2 * c2
            + (s2 * s2) / self.e2_pa;
        if !inv_ex.is_finite() || inv_ex <= 0.0 {
            return Err(LaminateError::InvalidInput(
                "off-axis compliance is non-positive or non-finite",
            ));
        }
        Ok(1.0 / inv_ex)
    }
}

/// How `nu_12` is supplied when binding a ply from a compiled `fs-matdb` pack.
#[derive(Debug, Clone)]
pub enum SourcedPoissonBinding {
    /// Query a measured `nu_12` claim directly from the pack.
    Measured {
        /// Exact typed property key for `nu_12` (`Dims::NONE`).
        key: PropertyKey,
        /// Exact query point for `nu_12`.
        query: QueryPoint,
    },
    /// No measured `nu_12` exists in the pack. Calling [`resolve_ply_from_pack`]
    /// returns [`LaminateError::MissingPoissonRatio`]; callers must instead use
    /// [`resolve_ply_sensitivity_bracket`] with an explicit admissible interval.
    UnmeasuredInPack,
}

/// Optional binding for one `(PropertyKey, QueryPoint)` pair inside a pack.
#[derive(Debug, Clone)]
pub struct PackScalarBinding {
    /// Exact typed property key.
    pub key: PropertyKey,
    /// Exact state query point.
    pub query: QueryPoint,
}

/// Explicit binding extracting an orthotropic ply from a compiled
/// `fs_matdb::NormalizedPack` with zero implicit defaults.
#[derive(Debug, Clone)]
pub struct SourcedPlyBinding {
    /// Human-readable material & condition label.
    pub label: String,
    /// Compiled material pack.
    pub pack: NormalizedPack,
    /// Principal axis-1 (longitudinal / warp) modulus binding `[Pa]`.
    pub e1: PackScalarBinding,
    /// Principal axis-2 (transverse / fill) modulus binding `[Pa]`.
    pub e2: PackScalarBinding,
    /// In-plane shear modulus `G_12` binding `[Pa]`.
    pub g12: PackScalarBinding,
    /// Major Poisson ratio `nu_12` binding (or explicit `UnmeasuredInPack`).
    pub nu12: SourcedPoissonBinding,
    /// Density binding `[kg / m^3]`.
    pub density: PackScalarBinding,
    /// Optional transverse/rolling shear bindings `(G_13, G_23)` `[Pa]`.
    pub transverse_shear: Option<(PackScalarBinding, PackScalarBinding)>,
    /// Optional directional CTE bindings `(alpha_1, alpha_2)` `[K^-1]` (may live
    /// in a separate sourced thermal-expansion pack if matched explicitly by the caller).
    pub thermal_expansion: Option<(NormalizedPack, PackScalarBinding, PackScalarBinding)>,
    /// Optional measured axis-1 tensile strength binding `[Pa]`.
    pub axis1_tensile_strength: Option<PackScalarBinding>,
    /// Optional measured axis-2 tensile strength binding `[Pa]`.
    pub axis2_tensile_strength: Option<PackScalarBinding>,
    /// Optional measured 0.2%-offset shear stress binding `[Pa]`.
    pub shear_stress_02_percent_offset: Option<PackScalarBinding>,
    /// Optional measured 5%-strain shear stress binding `[Pa]`.
    pub shear_stress_5_percent_strain: Option<PackScalarBinding>,
    /// Selection policy forwarded to `fs-matdb`.
    pub selection: SelectionPolicy,
}

fn query_pack_scalar(
    pack: &NormalizedPack,
    binding: &PackScalarBinding,
    selection: SelectionPolicy,
    expected_dims: Dims,
    role: &'static str,
    require_positive: bool,
) -> Result<(f64, ContentHash), LaminateError> {
    let ans = pack
        .claims()
        .query_typed(&binding.key, &binding.query, selection)
        .map_err(|err| LaminateError::MatDbRefused {
            pack_id: pack.pack_id().to_string(),
            property: binding.key.name().to_string(),
            reason: err.to_string(),
        })?;
    if ans.evidence.value.dims != expected_dims {
        return Err(LaminateError::DimensionsMismatch {
            property: binding.key.name().to_string(),
            expected: expected_dims,
            observed: ans.evidence.value.dims,
        });
    }
    let v = ans.evidence.value.value;
    if !v.is_finite() || (require_positive && v <= 0.0) {
        return Err(LaminateError::InvalidPropertyValue {
            property: role,
            value: v,
        });
    }
    pack.claims()
        .verify_receipt(&ans.receipt)
        .map_err(|err| LaminateError::MatDbRefused {
            pack_id: pack.pack_id().to_string(),
            property: binding.key.name().to_string(),
            reason: format!("receipt verification failed: {err}"),
        })?;
    Ok((v, ans.receipt.content_hash()))
}

struct CommonPlyFields {
    e1_pa: f64,
    e2_pa: f64,
    g12_pa: f64,
    density_kg_m3: f64,
    transverse_shear_pa: Option<(f64, f64)>,
    thermal_expansion_per_k: Option<(f64, f64)>,
    mode_limits: PlyModeLimits,
    receipt_hashes: Vec<ContentHash>,
}

fn resolve_common_ply_fields(binding: &SourcedPlyBinding) -> Result<CommonPlyFields, LaminateError> {
    let mut receipts = Vec::with_capacity(12);
    let (e1_pa, r) = query_pack_scalar(
        &binding.pack,
        &binding.e1,
        binding.selection,
        MODULUS_DIMS,
        "e1_pa",
        true,
    )?;
    receipts.push(r);
    let (e2_pa, r) = query_pack_scalar(
        &binding.pack,
        &binding.e2,
        binding.selection,
        MODULUS_DIMS,
        "e2_pa",
        true,
    )?;
    receipts.push(r);
    let (g12_pa, r) = query_pack_scalar(
        &binding.pack,
        &binding.g12,
        binding.selection,
        MODULUS_DIMS,
        "g12_pa",
        true,
    )?;
    receipts.push(r);
    let (density_kg_m3, r) = query_pack_scalar(
        &binding.pack,
        &binding.density,
        binding.selection,
        DENSITY_DIMS,
        "density_kg_m3",
        true,
    )?;
    receipts.push(r);

    let transverse_shear_pa = match &binding.transverse_shear {
        Some((b13, b23)) => {
            let (g13, r1) = query_pack_scalar(
                &binding.pack,
                b13,
                binding.selection,
                MODULUS_DIMS,
                "g13_pa",
                true,
            )?;
            let (g23, r2) = query_pack_scalar(
                &binding.pack,
                b23,
                binding.selection,
                MODULUS_DIMS,
                "g23_pa",
                true,
            )?;
            receipts.push(r1);
            receipts.push(r2);
            Some((g13, g23))
        }
        None => None,
    };

    let thermal_expansion_per_k = match &binding.thermal_expansion {
        Some((cte_pack, ba1, ba2)) => {
            let (a1, r1) = query_pack_scalar(
                cte_pack,
                ba1,
                binding.selection,
                CTE_DIMS,
                "alpha1_per_k",
                false,
            )?;
            let (a2, r2) = query_pack_scalar(
                cte_pack,
                ba2,
                binding.selection,
                CTE_DIMS,
                "alpha2_per_k",
                false,
            )?;
            receipts.push(r1);
            receipts.push(r2);
            Some((a1, a2))
        }
        None => None,
    };

    let mut mode_limits = PlyModeLimits::default();
    if let Some(b) = &binding.axis1_tensile_strength {
        let (v, r) = query_pack_scalar(
            &binding.pack,
            b,
            binding.selection,
            MODULUS_DIMS,
            "axis1_tensile_strength_pa",
            true,
        )?;
        receipts.push(r);
        mode_limits.axis1_tensile_strength_pa = Some(v);
    }
    if let Some(b) = &binding.axis2_tensile_strength {
        let (v, r) = query_pack_scalar(
            &binding.pack,
            b,
            binding.selection,
            MODULUS_DIMS,
            "axis2_tensile_strength_pa",
            true,
        )?;
        receipts.push(r);
        mode_limits.axis2_tensile_strength_pa = Some(v);
    }
    if let Some(b) = &binding.shear_stress_02_percent_offset {
        let (v, r) = query_pack_scalar(
            &binding.pack,
            b,
            binding.selection,
            MODULUS_DIMS,
            "shear_stress_02_percent_offset_pa",
            true,
        )?;
        receipts.push(r);
        mode_limits.shear_stress_02_percent_offset_pa = Some(v);
    }
    if let Some(b) = &binding.shear_stress_5_percent_strain {
        let (v, r) = query_pack_scalar(
            &binding.pack,
            b,
            binding.selection,
            MODULUS_DIMS,
            "shear_stress_5_percent_strain_pa",
            true,
        )?;
        receipts.push(r);
        mode_limits.shear_stress_5_percent_strain_pa = Some(v);
    }

    Ok(CommonPlyFields {
        e1_pa,
        e2_pa,
        g12_pa,
        density_kg_m3,
        transverse_shear_pa,
        thermal_expansion_per_k,
        mode_limits,
        receipt_hashes: receipts,
    })
}

/// Resolve a complete, single-point orthotropic ply directly from a compiled
/// `fs-matdb` pack. Explicitly refuses packs without a measured `nu_12`
/// (`LaminateError::MissingPoissonRatio`) instead of substituting a default.
pub fn resolve_ply_from_pack(
    binding: &SourcedPlyBinding,
) -> Result<OrthotropicPlySpec, LaminateError> {
    let mut common = resolve_common_ply_fields(binding)?;
    let (nu12, r_nu) = match &binding.nu12 {
        SourcedPoissonBinding::Measured { key, query } => query_pack_scalar(
            &binding.pack,
            &PackScalarBinding {
                key: key.clone(),
                query: query.clone(),
            },
            binding.selection,
            Dims::NONE,
            "nu12",
            false,
        )?,
        SourcedPoissonBinding::UnmeasuredInPack => {
            return Err(LaminateError::MissingPoissonRatio {
                pack_id: binding.pack.pack_id().to_string(),
            });
        }
    };
    common.receipt_hashes.push(r_nu);
    let spec = OrthotropicPlySpec {
        label: binding.label.clone(),
        source_pack_id: binding.pack.pack_id().to_string(),
        e1_pa: common.e1_pa,
        e2_pa: common.e2_pa,
        nu12,
        poisson_provenance: PoissonProvenance::MeasuredFromPack,
        g12_pa: common.g12_pa,
        density_kg_m3: common.density_kg_m3,
        transverse_shear_pa: common.transverse_shear_pa,
        thermal_expansion_per_k: common.thermal_expansion_per_k,
        mode_limits: common.mode_limits,
        receipt_hashes: common.receipt_hashes,
    };
    spec.validate()?;
    Ok(spec)
}

/// Resolve an explicit lower/upper Poisson-ratio sensitivity bracket
/// `(ply_at_nu_min, ply_at_nu_max)` for a pack that measures `E1, E2, G12`
/// without measuring `nu_12` (e.g. NCAMP MTM45-1/6781 S-2 glass fabric).
///
/// Both endpoints are explicitly tagged with
/// [`PoissonProvenance::ExplicitSensitivityEndpoint`] and checked for
/// thermodynamic reduced-stiffness definiteness (`1 - nu12 * nu21 > 0`).
pub fn resolve_ply_sensitivity_bracket(
    binding: &SourcedPlyBinding,
    nu12_min: f64,
    nu12_max: f64,
) -> Result<(OrthotropicPlySpec, OrthotropicPlySpec), LaminateError> {
    if !nu12_min.is_finite() || !nu12_max.is_finite() || nu12_min > nu12_max {
        return Err(LaminateError::InvalidInput(
            "sensitivity bracket requires finite nu12_min <= nu12_max",
        ));
    }
    let common = resolve_common_ply_fields(binding)?;
    let provenance = PoissonProvenance::ExplicitSensitivityEndpoint { nu12_min, nu12_max };
    let build = |nu12: f64, suffix: &str| -> Result<OrthotropicPlySpec, LaminateError> {
        let spec = OrthotropicPlySpec {
            label: format!("{} ({suffix})", binding.label),
            source_pack_id: binding.pack.pack_id().to_string(),
            e1_pa: common.e1_pa,
            e2_pa: common.e2_pa,
            nu12,
            poisson_provenance: provenance,
            g12_pa: common.g12_pa,
            density_kg_m3: common.density_kg_m3,
            transverse_shear_pa: common.transverse_shear_pa,
            thermal_expansion_per_k: common.thermal_expansion_per_k,
            mode_limits: common.mode_limits,
            receipt_hashes: common.receipt_hashes.clone(),
        };
        spec.validate()?;
        Ok(spec)
    };
    Ok((build(nu12_min, "nu_min")?, build(nu12_max, "nu_max")?))
}

/// One physical ply layer inside a [`LaminateLayup`], ordered from bottom
/// (`z = -h/2`) to top (`z = +h/2`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlyLayer {
    /// Material properties of this ply.
    pub spec: OrthotropicPlySpec,
    /// Cured ply thickness `[m]` (`> 0`).
    pub thickness_m: f64,
    /// Fiber/warp orientation `angle_rad` counterclockwise from mesh `+x` toward `+y`.
    pub angle_rad: f64,
}

/// Effective engineering moduli of a symmetric laminate (`B == 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveLaminateModuli {
    /// Effective in-plane membrane Young's modulus along mesh `x` `[Pa]`.
    pub ex_membrane_pa: f64,
    /// Effective in-plane membrane Young's modulus along mesh `y` `[Pa]`.
    pub ey_membrane_pa: f64,
    /// Effective in-plane membrane shear modulus `G_xy` `[Pa]`.
    pub gxy_membrane_pa: f64,
    /// Effective in-plane membrane Poisson ratio `nu_xy`.
    pub nuxy_membrane: f64,
    /// Effective flexural Young's modulus along mesh `x` `[Pa]`.
    pub ex_flexural_pa: f64,
    /// Effective flexural Young's modulus along mesh `y` `[Pa]`.
    pub ey_flexural_pa: f64,
    /// Effective flexural twisting shear modulus `G_xy,f` `[Pa]`.
    pub gxy_flexural_pa: f64,
}

/// FSDT transverse / rolling-shear stiffness matrix `[A55, A45; A45, A44]`
/// `[N/m]` with explicit shear correction factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransverseShearStiffness {
    /// `A_55` (mesh `xz` transverse shear stiffness) `[N/m]`.
    pub a55_n_m: f64,
    /// `A_44` (mesh `yz` transverse shear stiffness) `[N/m]`.
    pub a44_n_m: f64,
    /// `A_45` (off-axis `xz-yz` coupling stiffness) `[N/m]`.
    pub a45_n_m: f64,
    /// Explicit shear correction factor `kappa_s` used in `A_s = kappa_s * sum t_k Q_s,k`.
    pub shear_correction_factor: f64,
}

/// Mechanical and/or thermal mid-plane resultants `[N_x, N_y, N_xy]` `[N/m]` and
/// `[M_x, M_y, M_xy]` `[N]`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LaminateResultants {
    /// In-plane membrane force resultants `[N_x, N_y, N_xy]` `[N/m]`.
    pub force_n_m: [f64; 3],
    /// Bending/twisting moment resultants `[M_x, M_y, M_xy]` `[N*m/m = N]`.
    pub moment_n: [f64; 3],
}

/// Solved mid-plane strain `[eps_x0, eps_y0, gamma_xy0]` and curvature
/// `[kappa_x, kappa_y, kappa_xy]` `[1/m]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaminateMidplaneState {
    /// Mid-plane engineering strains `[eps_x0, eps_y0, gamma_xy0]`.
    pub strain0: [f64; 3],
    /// Mid-plane curvatures `[kappa_x, kappa_y, kappa_xy]` `[1/m]`.
    pub curvature_1_m: [f64; 3],
    /// Relative residual `||K x - f||_2 / max(||f||_2, 1.0)` of the 6x6 solve.
    pub relative_residual: f64,
}

/// Recovered stress/strain state at the bottom and top surfaces of one ply.
#[derive(Debug, Clone, PartialEq)]
pub struct PlyStressRecovery {
    /// Zero-based ply index from bottom (`-h/2`) to top (`+h/2`).
    pub ply_index: usize,
    /// Ply label.
    pub ply_label: String,
    /// Ply angle `[rad]`.
    pub angle_rad: f64,
    /// Bottom coordinate `z_bot` `[m]`.
    pub z_bottom_m: f64,
    /// Top coordinate `z_top` `[m]`.
    pub z_top_m: f64,
    /// Mesh-frame stress `[sigma_x, sigma_y, tau_xy]` `[Pa]` at `z_bottom_m`.
    pub stress_mesh_bottom_pa: [f64; 3],
    /// Mesh-frame stress `[sigma_x, sigma_y, tau_xy]` `[Pa]` at `z_top_m`.
    pub stress_mesh_top_pa: [f64; 3],
    /// Principal material-frame stress `[sigma_1, sigma_2, tau_12]` `[Pa]` at `z_bottom_m`.
    pub stress_material_bottom_pa: [f64; 3],
    /// Principal material-frame stress `[sigma_1, sigma_2, tau_12]` `[Pa]` at `z_top_m`.
    pub stress_material_top_pa: [f64; 3],
    /// Principal material-frame mechanical strain `[eps_1, eps_2, gamma_12]` at `z_bottom_m`.
    pub mech_strain_material_bottom: [f64; 3],
    /// Principal material-frame mechanical strain `[eps_1, eps_2, gamma_12]` at `z_top_m`.
    pub mech_strain_material_top: [f64; 3],
}

/// Complete ply stress recovery plus integrated resultant equilibrium audit.
#[derive(Debug, Clone, PartialEq)]
pub struct LaminateRecoveryAudit {
    /// Per-ply stresses and strains from bottom to top.
    pub plies: Vec<PlyStressRecovery>,
    /// Integrated resultant `[N_x, N_y, N_xy]` `[N/m]` from recovered ply stresses.
    pub integrated_force_n_m: [f64; 3],
    /// Integrated moment `[M_x, M_y, M_xy]` `[N]` from recovered ply stresses.
    pub integrated_moment_n: [f64; 3],
    /// Maximum absolute force-resultant integration error `[N/m]`.
    pub max_force_equilibrium_err_n_m: f64,
    /// Maximum absolute moment-resultant integration error `[N]`.
    pub max_moment_equilibrium_err_n: f64,
}

/// Validated multi-ply Classical Laminate Theory stackup with exact `[A, B, D]`
/// matrices, mass/rotary-inertia moments, optional FSDT transverse shear
/// stiffness, and deterministic content identity.
#[derive(Debug, Clone, PartialEq)]
pub struct LaminateLayup {
    /// Ordered plies from bottom (`z = -h/2`) to top (`z = +h/2`).
    pub plies: Vec<PlyLayer>,
    /// Total laminate thickness `h = sum t_k` `[m]`.
    pub total_thickness_m: f64,
    /// Total areal mass `sum rho_k t_k` `[kg / m^2]`.
    pub areal_mass_kg_m2: f64,
    /// Thickness-averaged effective density `areal_mass / total_thickness` `[kg / m^3]`.
    pub effective_density_kg_m3: f64,
    /// Exact rotary inertia moment `I_2 = sum rho_k t_k (z_m^2 + t_k^2 / 12)` `[kg]`.
    pub rotary_inertia_kg: f64,
    /// Extensional stiffness matrix `A` (3x3 symmetric, row-major) `[N / m]`.
    pub a_n_m: [f64; 9],
    /// Bending-extension coupling matrix `B` (3x3 symmetric, row-major) `[N]`.
    pub b_n: [f64; 9],
    /// Bending stiffness matrix `D` (3x3 symmetric, row-major) `[N * m]`.
    pub d_n_m: [f64; 9],
    /// Relative symmetry coupling metric `||B||_F / sqrt(||A||_F * ||D||_F)`.
    pub relative_coupling_norm: f64,
    /// Optional FSDT transverse/rolling-shear stiffness when all plies provide `(G13, G23)`.
    pub transverse_shear: Option<TransverseShearStiffness>,
    /// Deterministic BLAKE3 identity over all ply hashes, properties, thicknesses, and angles.
    pub laminate_identity: ContentHash,
}

impl LaminateLayup {
    /// Assemble a validated multi-ply laminate from ordered plies (`bottom -> top`),
    /// using [`DEFAULT_FSDT_SHEAR_KAPPA`] (`5/6`) when all plies provide `(G13, G23)`.
    pub fn from_plies(plies: Vec<PlyLayer>) -> Result<Self, LaminateError> {
        Self::from_plies_with_shear_factor(plies, DEFAULT_FSDT_SHEAR_KAPPA)
    }

    /// Assemble a validated multi-ply laminate with an explicit FSDT transverse
    /// shear correction factor `shear_correction_factor > 0`.
    pub fn from_plies_with_shear_factor(
        plies: Vec<PlyLayer>,
        shear_correction_factor: f64,
    ) -> Result<Self, LaminateError> {
        if plies.is_empty() {
            return Err(LaminateError::InvalidInput(
                "laminate layup requires at least one ply",
            ));
        }
        if !shear_correction_factor.is_finite() || shear_correction_factor <= 0.0 {
            return Err(LaminateError::InvalidInput(
                "shear_correction_factor must be finite and positive",
            ));
        }
        let mut total_thickness_m = 0.0;
        for ply in &plies {
            ply.spec.validate()?;
            if !ply.thickness_m.is_finite() || ply.thickness_m <= 0.0 {
                return Err(LaminateError::InvalidInput(
                    "each ply thickness_m must be finite and positive",
                ));
            }
            if !ply.angle_rad.is_finite() {
                return Err(LaminateError::InvalidInput(
                    "each ply angle_rad must be finite",
                ));
            }
            total_thickness_m += ply.thickness_m;
        }
        if !total_thickness_m.is_finite() || total_thickness_m <= 0.0 {
            return Err(LaminateError::InvalidInput(
                "total laminate thickness must be finite and positive",
            ));
        }

        let mut a = [0.0; 9];
        let mut b = [0.0; 9];
        let mut d = [0.0; 9];
        let mut areal_mass = 0.0;
        let mut rotary_inertia = 0.0;
        let all_have_tshear = plies.iter().all(|p| p.spec.transverse_shear_pa.is_some());
        let mut a55 = 0.0;
        let mut a44 = 0.0;
        let mut a45 = 0.0;

        let mut z_bot = -0.5 * total_thickness_m;
        for ply in &plies {
            let t = ply.thickness_m;
            let z_mid = z_bot + 0.5 * t;
            let i_local = t * (z_mid * z_mid + (t * t) / 12.0);
            let q_bar = ply.spec.transformed_stiffness_q_bar(ply.angle_rad)?;
            for idx in 0..9 {
                a[idx] += t * q_bar[idx];
                b[idx] += (t * z_mid) * q_bar[idx];
                d[idx] += i_local * q_bar[idx];
            }
            areal_mass += ply.spec.density_kg_m3 * t;
            rotary_inertia += ply.spec.density_kg_m3 * i_local;

            if all_have_tshear {
                if let Some((g13, g23)) = ply.spec.transverse_shear_pa {
                    let (s, c) = if ply.angle_rad == 0.0 {
                        (0.0, 1.0)
                    } else {
                        det::sin_cos(ply.angle_rad)
                    };
                    let cc = c * c;
                    let ss = s * s;
                    let cs = c * s;
                    a55 += t * (cc * g13 + ss * g23);
                    a44 += t * (ss * g13 + cc * g23);
                    a45 += t * cs * (g13 - g23);
                }
            }
            z_bot += t;
        }

        // Enforce exact symmetry on off-diagonal pairs.
        for mat in [&mut a, &mut b, &mut d] {
            let m01 = 0.5 * (mat[1] + mat[3]);
            let m02 = 0.5 * (mat[2] + mat[6]);
            let m12 = 0.5 * (mat[5] + mat[7]);
            mat[1] = m01;
            mat[3] = m01;
            mat[2] = m02;
            mat[6] = m02;
            mat[5] = m12;
            mat[7] = m12;
        }

        let norm_a = frobenius_3x3(&a);
        let norm_b = frobenius_3x3(&b);
        let norm_d = frobenius_3x3(&d);
        let denom_scale = det::sqrt((norm_a * norm_d).max(1.0e-300));
        let relative_coupling_norm = norm_b / denom_scale;

        let transverse_shear = if all_have_tshear {
            Some(TransverseShearStiffness {
                a55_n_m: shear_correction_factor * a55,
                a44_n_m: shear_correction_factor * a44,
                a45_n_m: shear_correction_factor * a45,
                shear_correction_factor,
            })
        } else {
            None
        };

        let laminate_identity = hash_layup(&plies, &a, &b, &d);

        Ok(Self {
            plies,
            total_thickness_m,
            areal_mass_kg_m2: areal_mass,
            effective_density_kg_m3: areal_mass / total_thickness_m,
            rotary_inertia_kg: rotary_inertia,
            a_n_m: a,
            b_n: b,
            d_n_m: d,
            relative_coupling_norm,
            transverse_shear,
            laminate_identity,
        })
    }

    /// Build a uniform-material layup from ply angles in **degrees** (convenience
    /// helper for standard aerospace/structural stacking sequences such as
    /// `[0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]`).
    pub fn uniform_material_from_degrees(
        spec: &OrthotropicPlySpec,
        ply_thickness_m: f64,
        angles_deg: &[f64],
    ) -> Result<Self, LaminateError> {
        let deg_to_rad = core::f64::consts::PI / 180.0;
        let plies = angles_deg
            .iter()
            .map(|&deg| PlyLayer {
                spec: spec.clone(),
                thickness_m: ply_thickness_m,
                angle_rad: deg * deg_to_rad,
            })
            .collect();
        Self::from_plies(plies)
    }

    /// Return a new [`LaminateLayup`] with every ply rotated counterclockwise by
    /// `delta_angle_rad` in the plate plane.
    pub fn rotated(&self, delta_angle_rad: f64) -> Result<Self, LaminateError> {
        if !delta_angle_rad.is_finite() {
            return Err(LaminateError::InvalidInput(
                "delta_angle_rad must be finite",
            ));
        }
        let shear_factor = self
            .transverse_shear
            .map(|ts| ts.shear_correction_factor)
            .unwrap_or(DEFAULT_FSDT_SHEAR_KAPPA);
        let plies = self
            .plies
            .iter()
            .map(|p| PlyLayer {
                spec: p.spec.clone(),
                thickness_m: p.thickness_m,
                angle_rad: p.angle_rad + delta_angle_rad,
            })
            .collect();
        Self::from_plies_with_shear_factor(plies, shear_factor)
    }

    /// True if bending-extension coupling `B` is zero within numerical tolerance
    /// (`relative_coupling_norm <= 1e-12`).
    pub fn is_symmetric(&self) -> bool {
        self.relative_coupling_norm <= 1.0e-12
    }

    /// Access the FSDT transverse/rolling-shear stiffness matrix, or return a
    /// typed refusal naming the first ply missing `(G13, G23)`.
    pub fn fsdt_transverse_shear_stiffness(&self) -> Result<TransverseShearStiffness, LaminateError> {
        if let Some(ts) = self.transverse_shear {
            return Ok(ts);
        }
        for (idx, ply) in self.plies.iter().enumerate() {
            if ply.spec.transverse_shear_pa.is_none() {
                return Err(LaminateError::MissingTransverseShearModulus {
                    ply_index: idx,
                    ply_label: ply.spec.label.clone(),
                });
            }
        }
        Err(LaminateError::InvalidInput(
            "transverse shear stiffness unavailable",
        ))
    }

    /// Convert a **symmetric** laminate directly into a validated continuum 2-D
    /// [`PlateSection`] preserving the full `[D]` matrix (including `D16, D26`
    /// bend-twist coupling) for native DKT FEM static & modal solves.
    ///
    /// # Errors
    /// Refuses unsymmetric laminates (`B != 0`) with
    /// [`LaminateError::UnsymmetricLaminateForPlateSection`].
    pub fn to_plate_section(&self) -> Result<PlateSection, LaminateError> {
        if !self.is_symmetric() {
            return Err(LaminateError::UnsymmetricLaminateForPlateSection {
                relative_coupling_norm: self.relative_coupling_norm,
            });
        }
        let section = PlateSection {
            d: self.d_n_m,
            thickness: self.total_thickness_m,
            density: self.effective_density_kg_m3,
        };
        // Validate SPD & symmetry via fs-plate's public invariant check (mesh test
        // via isotropic/orthotropic helper is private; replicate exact congruence check).
        validate_spd_3x3(&section.d)?;
        Ok(section)
    }

    /// Compute effective membrane and flexural engineering moduli of a symmetric
    /// laminate from `A^{-1} / h` and `12 D^{-1} / h^3`.
    pub fn effective_moduli(&self) -> Result<EffectiveLaminateModuli, LaminateError> {
        if !self.is_symmetric() {
            return Err(LaminateError::UnsymmetricLaminateForPlateSection {
                relative_coupling_norm: self.relative_coupling_norm,
            });
        }
        let a_inv = invert_3x3(&self.a_n_m)?;
        let d_inv = invert_3x3(&self.d_n_m)?;
        let h = self.total_thickness_m;
        let h3_over_12 = (h * h * h) / 12.0;
        let ex_mem = 1.0 / (h * a_inv[0]);
        let ey_mem = 1.0 / (h * a_inv[4]);
        let gxy_mem = 1.0 / (h * a_inv[8]);
        let nuxy_mem = -a_inv[1] / a_inv[0];
        let ex_flex = 1.0 / (h3_over_12 * d_inv[0]);
        let ey_flex = 1.0 / (h3_over_12 * d_inv[4]);
        let gxy_flex = 1.0 / (h3_over_12 * d_inv[8]);
        Ok(EffectiveLaminateModuli {
            ex_membrane_pa: ex_mem,
            ey_membrane_pa: ey_mem,
            gxy_membrane_pa: gxy_mem,
            nuxy_membrane: nuxy_mem,
            ex_flexural_pa: ex_flex,
            ey_flexural_pa: ey_flex,
            gxy_flexural_pa: gxy_flex,
        })
    }

    /// Compute thermal force and moment resultants `[N^T; M^T]` induced by a
    /// uniform temperature change `delta_t_k` `[K]` across the laminate.
    ///
    /// # Errors
    /// Refuses if any ply omits directional `(alpha_1, alpha_2)`.
    pub fn thermal_resultants(&self, delta_t_k: f64) -> Result<LaminateResultants, LaminateError> {
        if !delta_t_k.is_finite() {
            return Err(LaminateError::InvalidInput("delta_t_k must be finite"));
        }
        let mut n_th = [0.0; 3];
        let mut m_th = [0.0; 3];
        let mut z_bot = -0.5 * self.total_thickness_m;
        for (idx, ply) in self.plies.iter().enumerate() {
            let (a1, a2) = ply.spec.thermal_expansion_per_k.ok_or_else(|| {
                LaminateError::MissingThermalExpansion {
                    ply_index: idx,
                    ply_label: ply.spec.label.clone(),
                }
            })?;
            let q = ply.spec.reduced_stiffness_q()?;
            let eps_th_mat = [a1 * delta_t_k, a2 * delta_t_k, 0.0];
            let sigma_th_mat = mat3_vec(&q, &eps_th_mat);
            let t = OrthotropicPlySpec::strain_transform_t(ply.angle_rad)?;
            let sigma_th_mesh = mat3_transpose_vec(&t, &sigma_th_mat);
            let h_k = ply.thickness_m;
            let z_mid = z_bot + 0.5 * h_k;
            for c in 0..3 {
                n_th[c] += h_k * sigma_th_mesh[c];
                m_th[c] += (h_k * z_mid) * sigma_th_mesh[c];
            }
            z_bot += h_k;
        }
        Ok(LaminateResultants {
            force_n_m: n_th,
            moment_n: m_th,
        })
    }

    /// Solve the coupled 6x6 Classical Laminate Theory system
    /// `[A, B; B, D] [eps0; kappa] = [N_mech + N^T; M_mech + M^T]`.
    ///
    /// Pass `delta_t_k = None` for pure mechanical loading (does not require CTE),
    /// or `delta_t_k = Some(dt)` for coupled thermo-mechanical loading.
    pub fn solve_midplane(
        &self,
        mechanical: &LaminateResultants,
        delta_t_k: Option<f64>,
    ) -> Result<LaminateMidplaneState, LaminateError> {
        for v in mechanical
            .force_n_m
            .iter()
            .chain(mechanical.moment_n.iter())
        {
            if !v.is_finite() {
                return Err(LaminateError::InvalidInput(
                    "mechanical force and moment resultants must be finite",
                ));
            }
        }
        let thermal = match delta_t_k {
            Some(dt) => self.thermal_resultants(dt)?,
            None => LaminateResultants::default(),
        };
        let mut k6 = [[0.0; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                k6[i][j] = self.a_n_m[3 * i + j];
                k6[i][3 + j] = self.b_n[3 * i + j];
                k6[3 + i][j] = self.b_n[3 * i + j];
                k6[3 + i][3 + j] = self.d_n_m[3 * i + j];
            }
        }
        let rhs = [
            mechanical.force_n_m[0] + thermal.force_n_m[0],
            mechanical.force_n_m[1] + thermal.force_n_m[1],
            mechanical.force_n_m[2] + thermal.force_n_m[2],
            mechanical.moment_n[0] + thermal.moment_n[0],
            mechanical.moment_n[1] + thermal.moment_n[1],
            mechanical.moment_n[2] + thermal.moment_n[2],
        ];
        let (sol, rel_res) = solve_6x6(&k6, &rhs)?;
        Ok(LaminateMidplaneState {
            strain0: [sol[0], sol[1], sol[2]],
            curvature_1_m: [sol[3], sol[4], sol[5]],
            relative_residual: rel_res,
        })
    }

    /// Recover ply-by-ply stresses and mechanical strains at bottom and top of
    /// every ply, and audit exact through-thickness resultant equilibrium against
    /// `mechanical`.
    pub fn recover_ply_stresses(
        &self,
        mechanical: &LaminateResultants,
        delta_t_k: Option<f64>,
        state: &LaminateMidplaneState,
    ) -> Result<LaminateRecoveryAudit, LaminateError> {
        let mut plies_out = Vec::with_capacity(self.plies.len());
        let mut n_int = [0.0; 3];
        let mut m_int = [0.0; 3];
        let mut z_bot = -0.5 * self.total_thickness_m;

        for (idx, ply) in self.plies.iter().enumerate() {
            let h_k = ply.thickness_m;
            let z_top = z_bot + h_k;
            let q = ply.spec.reduced_stiffness_q()?;
            let t = OrthotropicPlySpec::strain_transform_t(ply.angle_rad)?;
            let eps_th_mat = match delta_t_k {
                Some(dt) => {
                    let (a1, a2) = ply.spec.thermal_expansion_per_k.ok_or_else(|| {
                        LaminateError::MissingThermalExpansion {
                            ply_index: idx,
                            ply_label: ply.spec.label.clone(),
                        }
                    })?;
                    [a1 * dt, a2 * dt, 0.0]
                }
                None => [0.0, 0.0, 0.0],
            };

            let eval_at_z = |z: f64| -> ([f64; 3], [f64; 3], [f64; 3]) {
                let eps_mesh = [
                    state.strain0[0] + z * state.curvature_1_m[0],
                    state.strain0[1] + z * state.curvature_1_m[1],
                    state.strain0[2] + z * state.curvature_1_m[2],
                ];
                let eps_tot_mat = mat3_vec_arr(&t, &eps_mesh);
                let eps_mech_mat = [
                    eps_tot_mat[0] - eps_th_mat[0],
                    eps_tot_mat[1] - eps_th_mat[1],
                    eps_tot_mat[2] - eps_th_mat[2],
                ];
                let sigma_mat = mat3_vec(&q, &eps_mech_mat);
                let sigma_mesh = mat3_transpose_vec(&t, &sigma_mat);
                (sigma_mesh, sigma_mat, eps_mech_mat)
            };

            let (sig_mesh_bot, sig_mat_bot, eps_mech_bot) = eval_at_z(z_bot);
            let (sig_mesh_top, sig_mat_top, eps_mech_top) = eval_at_z(z_top);

            // Exact trapezoidal integration of linear sigma(z) and quadratic z*sigma(z)
            // over [z_bot, z_top]:
            //   integral sigma dz = (h_k / 2) * (s_bot + s_top)
            //   integral z sigma dz = (h_k / 6) * (s_bot * (2 z_bot + z_top) + s_top * (z_bot + 2 z_top))
            for c in 0..3 {
                n_int[c] += 0.5 * h_k * (sig_mesh_bot[c] + sig_mesh_top[c]);
                m_int[c] += (h_k / 6.0)
                    * (sig_mesh_bot[c] * (2.0 * z_bot + z_top)
                        + sig_mesh_top[c] * (z_bot + 2.0 * z_top));
            }

            plies_out.push(PlyStressRecovery {
                ply_index: idx,
                ply_label: ply.spec.label.clone(),
                angle_rad: ply.angle_rad,
                z_bottom_m: z_bot,
                z_top_m: z_top,
                stress_mesh_bottom_pa: sig_mesh_bot,
                stress_mesh_top_pa: sig_mesh_top,
                stress_material_bottom_pa: sig_mat_bot,
                stress_material_top_pa: sig_mat_top,
                mech_strain_material_bottom: eps_mech_bot,
                mech_strain_material_top: eps_mech_top,
            });
            z_bot = z_top;
        }

        let mut max_n_err: f64 = 0.0;
        let mut max_m_err: f64 = 0.0;
        for c in 0..3 {
            max_n_err = max_n_err.max((n_int[c] - mechanical.force_n_m[c]).abs());
            max_m_err = max_m_err.max((m_int[c] - mechanical.moment_n[c]).abs());
        }

        Ok(LaminateRecoveryAudit {
            plies: plies_out,
            integrated_force_n_m: n_int,
            integrated_moment_n: m_int,
            max_force_equilibrium_err_n_m: max_n_err,
            max_moment_equilibrium_err_n: max_m_err,
        })
    }

    /// Evaluate the dimensionless stress-to-limit utilization ratio for a single
    /// ply under an explicitly compatible measured loading mode (`ratio < 1.0`
    /// is below the measured limit). Explicitly refuses unmeasured modes or
    /// compressive stress checked against a tension-only limit.
    pub fn check_ply_mode_utilization(
        &self,
        recovery: &PlyStressRecovery,
        mode: PlyStrengthMode,
    ) -> Result<f64, LaminateError> {
        let ply = self
            .plies
            .get(recovery.ply_index)
            .ok_or(LaminateError::InvalidInput("ply_index out of range"))?;
        let limits = &ply.spec.mode_limits;
        match mode {
            PlyStrengthMode::Axis1Tension => {
                let limit = limits.axis1_tensile_strength_pa.ok_or_else(|| {
                    LaminateError::UnsupportedStrengthMode {
                        ply_label: ply.spec.label.clone(),
                        reason: "axis-1 tensile strength is not measured on this ply",
                    }
                })?;
                let s_min = recovery.stress_material_bottom_pa[0]
                    .min(recovery.stress_material_top_pa[0]);
                let s_max = recovery.stress_material_bottom_pa[0]
                    .max(recovery.stress_material_top_pa[0]);
                if s_min < -1.0e-9 * limit {
                    return Err(LaminateError::UnsupportedStrengthMode {
                        ply_label: ply.spec.label.clone(),
                        reason: "compressive sigma_1 cannot be checked against a tension-only strength limit",
                    });
                }
                Ok(s_max.max(0.0) / limit)
            }
            PlyStrengthMode::Axis2Tension => {
                let limit = limits.axis2_tensile_strength_pa.ok_or_else(|| {
                    LaminateError::UnsupportedStrengthMode {
                        ply_label: ply.spec.label.clone(),
                        reason: "axis-2 tensile strength is not measured on this ply",
                    }
                })?;
                let s_min = recovery.stress_material_bottom_pa[1]
                    .min(recovery.stress_material_top_pa[1]);
                let s_max = recovery.stress_material_bottom_pa[1]
                    .max(recovery.stress_material_top_pa[1]);
                if s_min < -1.0e-9 * limit {
                    return Err(LaminateError::UnsupportedStrengthMode {
                        ply_label: ply.spec.label.clone(),
                        reason: "compressive sigma_2 cannot be checked against a tension-only strength limit",
                    });
                }
                Ok(s_max.max(0.0) / limit)
            }
            PlyStrengthMode::InPlaneShearOffset02Percent => {
                let limit = limits.shear_stress_02_percent_offset_pa.ok_or_else(|| {
                    LaminateError::UnsupportedStrengthMode {
                        ply_label: ply.spec.label.clone(),
                        reason: "0.2%-offset shear stress limit is not measured on this ply",
                    }
                })?;
                let tau = recovery.stress_material_bottom_pa[2]
                    .abs()
                    .max(recovery.stress_material_top_pa[2].abs());
                Ok(tau / limit)
            }
            PlyStrengthMode::InPlaneShearAt5PercentStrain => {
                let limit = limits.shear_stress_5_percent_strain_pa.ok_or_else(|| {
                    LaminateError::UnsupportedStrengthMode {
                        ply_label: ply.spec.label.clone(),
                        reason: "5%-strain shear stress limit is not measured on this ply",
                    }
                })?;
                let tau = recovery.stress_material_bottom_pa[2]
                    .abs()
                    .max(recovery.stress_material_top_pa[2].abs());
                Ok(tau / limit)
            }
        }
    }

    /// Exact 1-D simply-supported FSDT (Timoshenko/shear-deformable) center
    /// deflection `[m]` of a wide strip of span `span_m` under uniform pressure
    /// `pressure_pa` along mesh `x` (`D_11` bending + `A_55` transverse/rolling
    /// shear):
    ///
    /// ```text
    ///   w_center = (5 * p * L^4) / (384 * D_eff_x) + (p * L^2) / (8 * A_55)
    /// ```
    ///
    /// where `D_eff_x = 1 / (D^{-1})_{11}` for a symmetric laminate (`B == 0`).
    /// Explicitly refuses unsymmetric laminates or laminates lacking `(G13, G23)`.
    pub fn fsdt_strip_center_deflection_m(
        &self,
        span_m: f64,
        pressure_pa: f64,
    ) -> Result<(f64, f64, f64), LaminateError> {
        if !span_m.is_finite() || span_m <= 0.0 || !pressure_pa.is_finite() {
            return Err(LaminateError::InvalidInput(
                "span_m must be finite/positive and pressure_pa must be finite",
            ));
        }
        if !self.is_symmetric() {
            return Err(LaminateError::UnsymmetricLaminateForPlateSection {
                relative_coupling_norm: self.relative_coupling_norm,
            });
        }
        let ts = self.fsdt_transverse_shear_stiffness()?;
        let d_inv = invert_3x3(&self.d_n_m)?;
        let d_eff_x = 1.0 / d_inv[0];
        let l2 = span_m * span_m;
        let w_bend = (5.0 * pressure_pa * l2 * l2) / (384.0 * d_eff_x);
        let w_shear = (pressure_pa * l2) / (8.0 * ts.a55_n_m);
        Ok((w_bend + w_shear, w_bend, w_shear))
    }
}

fn frobenius_3x3(m: &[f64; 9]) -> f64 {
    let mut sum = 0.0;
    for &v in m {
        sum += v * v;
    }
    det::sqrt(sum)
}

fn validate_spd_3x3(d: &[f64; 9]) -> Result<(), LaminateError> {
    if d.iter().any(|v| !v.is_finite()) || [d[0], d[4], d[8]].iter().any(|v| *v <= 0.0) {
        return Err(LaminateError::SingularStiffnessMatrix(
            "3x3 stiffness matrix diagonal must be finite and positive",
        ));
    }
    let s = [det::sqrt(d[0]), det::sqrt(d[4]), det::sqrt(d[8])];
    let a = d[1] / (s[0] * s[1]);
    let b = d[2] / (s[0] * s[2]);
    let c = d[5] / (s[1] * s[2]);
    let pivot = 1.0 - a * a;
    if !(pivot > 0.0) {
        return Err(LaminateError::SingularStiffnessMatrix(
            "3x3 stiffness matrix failed 2x2 Cholesky definiteness check",
        ));
    }
    let l = (c - a * b) / det::sqrt(pivot);
    if !(1.0 - b * b - l * l > 0.0) {
        return Err(LaminateError::SingularStiffnessMatrix(
            "3x3 stiffness matrix failed 3x3 Cholesky definiteness check",
        ));
    }
    Ok(())
}

fn mat3_vec(m: &[f64; 9], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn mat3_vec_arr(m: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_transpose_vec(m: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

fn invert_3x3(m: &[f64; 9]) -> Result<[f64; 9], LaminateError> {
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = -(m[3] * m[8] - m[5] * m[6]);
    let c02 = m[3] * m[7] - m[4] * m[6];
    let det_m = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if !det_m.is_finite() || det_m.abs() <= 1.0e-300 {
        return Err(LaminateError::SingularStiffnessMatrix(
            "3x3 laminate stiffness matrix is singular",
        ));
    }
    let inv_det = 1.0 / det_m;
    let c10 = -(m[1] * m[8] - m[2] * m[7]);
    let c11 = m[0] * m[8] - m[2] * m[6];
    let c12 = -(m[0] * m[7] - m[1] * m[6]);
    let c20 = m[1] * m[5] - m[2] * m[4];
    let c21 = -(m[0] * m[5] - m[2] * m[3]);
    let c22 = m[0] * m[4] - m[1] * m[3];
    let out = [
        c00 * inv_det,
        c10 * inv_det,
        c20 * inv_det,
        c01 * inv_det,
        c11 * inv_det,
        c21 * inv_det,
        c02 * inv_det,
        c12 * inv_det,
        c22 * inv_det,
    ];
    if out.iter().any(|v| !v.is_finite()) {
        return Err(LaminateError::SingularStiffnessMatrix(
            "3x3 laminate stiffness inverse overflowed",
        ));
    }
    Ok(out)
}

/// Deterministic diagonally equilibrated 6x6 Gaussian elimination with partial
/// pivoting (balancing `[N/m]` A-blocks against `[N*m]` D-blocks which differ by
/// ~`h^2 ~ 1e-6`!).
fn solve_6x6(k: &[[f64; 6]; 6], rhs: &[f64; 6]) -> Result<([f64; 6], f64), LaminateError> {
    let mut scale = [0.0; 6];
    for i in 0..6 {
        let diag = k[i][i].abs();
        if !diag.is_finite() || diag <= 0.0 {
            return Err(LaminateError::SingularStiffnessMatrix(
                "6x6 [A,B;B,D] matrix has non-positive diagonal",
            ));
        }
        scale[i] = 1.0 / det::sqrt(diag);
    }
    // Symmetric equilibration: K_hat = S K S, b_hat = S b, x = S y.
    let mut a = [[0.0; 7]; 6];
    for i in 0..6 {
        for j in 0..6 {
            a[i][j] = scale[i] * k[i][j] * scale[j];
        }
        a[i][6] = scale[i] * rhs[i];
    }

    for col in 0..6 {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for row in (col + 1)..6 {
            let v = a[row][col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = row;
            }
        }
        if !pivot_val.is_finite() || pivot_val <= 1.0e-14 {
            return Err(LaminateError::SingularStiffnessMatrix(
                "6x6 equilibrated [A,B;B,D] matrix is singular or ill-conditioned",
            ));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for row in (col + 1)..6 {
            let factor = a[row][col] / piv;
            a[row][col] = 0.0;
            for j in (col + 1)..7 {
                a[row][j] -= factor * a[col][j];
            }
        }
    }

    let mut y = [0.0; 6];
    for i in (0..6).rev() {
        let mut sum = a[i][6];
        for j in (i + 1)..6 {
            sum -= a[i][j] * y[j];
        }
        y[i] = sum / a[i][i];
        if !y[i].is_finite() {
            return Err(LaminateError::SingularStiffnessMatrix(
                "6x6 [A,B;B,D] back-substitution overflowed",
            ));
        }
    }

    let mut x = [0.0; 6];
    for i in 0..6 {
        x[i] = scale[i] * y[i];
    }

    // Residual in equilibrated norm (dimensionally uniform across N/m and N).
    let mut res_sq = 0.0;
    let mut rhs_sq = 0.0;
    for i in 0..6 {
        let mut kx_i = 0.0;
        for j in 0..6 {
            kx_i += k[i][j] * x[j];
        }
        let r_hat = scale[i] * (kx_i - rhs[i]);
        let b_hat = scale[i] * rhs[i];
        res_sq += r_hat * r_hat;
        rhs_sq += b_hat * b_hat;
    }
    let rel_res = det::sqrt(res_sq) / det::sqrt(rhs_sq).max(1.0);
    Ok((x, rel_res))
}

fn hash_layup(plies: &[PlyLayer], a: &[f64; 9], b: &[f64; 9], d: &[f64; 9]) -> ContentHash {
    let mut bytes = Vec::with_capacity(256 + plies.len() * 128);
    bytes.extend_from_slice(b"fs-plate::laminate::v1");
    bytes.extend_from_slice(&(plies.len() as u64).to_le_bytes());
    for ply in plies {
        bytes.extend_from_slice(&(ply.spec.source_pack_id.len() as u64).to_le_bytes());
        bytes.extend_from_slice(ply.spec.source_pack_id.as_bytes());
        for v in [
            ply.spec.e1_pa,
            ply.spec.e2_pa,
            ply.spec.nu12,
            ply.spec.g12_pa,
            ply.spec.density_kg_m3,
            ply.thickness_m,
            ply.angle_rad,
        ] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&(ply.spec.receipt_hashes.len() as u64).to_le_bytes());
        for h in &ply.spec.receipt_hashes {
            bytes.extend_from_slice(h.as_bytes());
        }
    }
    for mat in [a, b, d] {
        for &v in mat {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    hash_bytes(&bytes)
}
