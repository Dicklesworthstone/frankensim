//! Gear families, involute geometric checks, three-part transmission error (TE)
//! decomposition, card-first / simplified Weber-Banaschek mesh stiffness,
//! ISO 6336 / AGMA 2101 stress evaluation, and planetary Willis composition
//! (`frankensim-ext-machine-gears-kkc7`, `e3.machine_gears`, refined in `.29.21`).
//!
//! **Normative separations enforced by types:**
//! 1. **Involute Geometric Checks** ([`InvoluteConjugacyCheck`]) report the
//!    named geometric checks passed (`equal_base_pitch`, `contact_ratio_gt_1`,
//!    `no_interference`), any undercut warning, and formula sensitivity to
//!    caller-supplied flank errors without issuing a sampled ratio certificate.
//! 2. **Transmission Error Decomposition** ([`TransmissionErrorDecomposition`])
//!    is strictly separate from geometric checks and reports three distinct
//!    quantities — unloaded kinematic TE, static loaded TE, and dynamic TE / NVH
//!    order excitation — plus an explicit `uncertainty_band_rad` that is NEVER
//!    treated as the definition of TE.
//! 3. **Spatial Gear Families** ([`SpatialGearFamily`]) compute 3-D `SE(3)`
//!    screw-axis kinematics without importing planar Euler-Savary formulas
//!    (`planar_euler_savary_used == false`), do NOT project the contact normal
//!    perpendicular to sliding velocity to force a zero residual, and report
//!    `certificate_status = "no certificate"`.
//! 4. **Standards Rating Estimates** ([`GearStandardRatingReceipt`]) evaluate
//!    the ISO 6336 / AGMA 2101 stress expressions without claiming unverified
//!    standard conformance, and explicitly set
//!    `physically_validated_by_standard = false` (D6/D9: physical fatigue or
//!    pitting validation requires independent held-out data).

use core::f64::consts::{PI, TAU};

use fs_symmetry::{cyclic_residual, symmetrized_solve};

pub mod tooth_physics;
pub use tooth_physics::*;

use crate::{
    FidelityRung, MAX_HARMONICS, MAX_MESH_SAMPLES, MAX_PLANETS, MAX_TEETH, MachineError,
    MachineFrameSpec, MachineReceipt, OrderExcitationComponent, OrderExcitationSpectrum,
    OrderPhaseConvention, canon_f64, det, hex_digest, sha256_bytes,
};

fn check_pos(v: f64, msg: &'static str) -> Result<(), MachineError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(MachineError::InvalidInput(msg));
    }
    Ok(())
}

/// Exact involute function `inv(alpha) = tan(alpha) - alpha` [rad].
#[inline]
#[must_use]
pub fn involute_fn(alpha_rad: f64) -> f64 {
    det::tan(alpha_rad) - alpha_rad
}

/// Invert `inv(alpha) = target` for `alpha in (0, pi/2)` via Newton iteration.
pub fn invert_involute(target: f64) -> Result<f64, MachineError> {
    if !target.is_finite() || target < 0.0 || target > 10.0 {
        return Err(MachineError::InvalidInput(
            "invert_involute target must be finite in [0, 10]",
        ));
    }
    if target == 0.0 {
        return Ok(0.0);
    }
    // Initial guess from Taylor series inv(a) ~ a^3 / 3:
    let mut a = det::powf(3.0 * target, 1.0 / 3.0).clamp(1.0e-5, 1.45);
    for _ in 0..40 {
        let f = involute_fn(a) - target;
        if f.abs() <= 1.0e-15 {
            break;
        }
        let t = det::tan(a);
        let df = t * t; // d/da (tan a - a) = sec^2(a) - 1 = tan^2(a)!
        if df <= 1.0e-18 {
            break;
        }
        a = (a - f / df).clamp(1.0e-7, 1.56);
    }
    Ok(a)
}

// ---------------------------------------------------------------------------
// 1. Planar Gear Profiles: Involute (External/Internal), Cycloidal, Circular-Arc
// ---------------------------------------------------------------------------

/// Planar involute gear geometry specification (ISO 21771 / DIN 3960 conventions).
#[derive(Debug, Clone, PartialEq)]
pub struct InvoluteGearSpec {
    /// Stable gear identifier.
    pub id: String,
    /// Coordinate frame & length unit.
    pub frame: MachineFrameSpec,
    /// Tooth count `z` (`5..=MAX_TEETH`).
    pub teeth: usize,
    /// Normal/transverse module `m` [m] (`> 0`).
    pub module_m: f64,
    /// Reference pressure angle `alpha_0` [rad] in `[10 deg, 35 deg]`.
    pub pressure_angle_rad: f64,
    /// Profile shift coefficient `x` (dimensionless, typically in `[-1.0, +1.5]`).
    pub profile_shift: f64,
    /// Addendum coefficient `h_a*` (standard `1.0`).
    pub addendum_coeff: f64,
    /// Dedendum coefficient `h_f*` (standard `1.25`).
    pub dedendum_coeff: f64,
    /// Face width `b` [m] (`> 0`).
    pub face_width_m: f64,
    /// True for an internal ring gear, false for an external gear.
    pub is_internal: bool,
}

impl InvoluteGearSpec {
    /// Validate involute geometry parameters and bounds.
    pub fn validate(&self) -> Result<(), MachineError> {
        if self.id.trim().is_empty() {
            return Err(MachineError::InvalidInput("gear id must be non-empty"));
        }
        self.frame.validate()?;
        if self.teeth < 5 {
            return Err(MachineError::InvalidInput("involute gear requires >= 5 teeth"));
        }
        if self.teeth > MAX_TEETH {
            return Err(MachineError::BoundExceeded {
                what: "gear_teeth",
                requested: self.teeth,
                limit: MAX_TEETH,
            });
        }
        check_pos(self.module_m, "module_m > 0")?;
        check_pos(self.addendum_coeff, "addendum_coeff > 0")?;
        check_pos(self.dedendum_coeff, "dedendum_coeff > 0")?;
        check_pos(self.face_width_m, "face_width_m > 0")?;
        if !self.pressure_angle_rad.is_finite()
            || self.pressure_angle_rad < 0.15
            || self.pressure_angle_rad > 0.65
            || !self.profile_shift.is_finite()
            || self.profile_shift.abs() > 2.0
        {
            return Err(MachineError::InvalidInput(
                "invalid pressure_angle_rad or profile_shift",
            ));
        }
        Ok(())
    }

    /// Reference pitch radius `r = 0.5 * m * z` [m].
    #[must_use]
    pub fn pitch_radius_m(&self) -> f64 {
        0.5 * self.module_m * (self.teeth as f64)
    }

    /// Base circle radius `r_b = r * cos(alpha_0)` [m].
    #[must_use]
    pub fn base_radius_m(&self) -> f64 {
        self.pitch_radius_m() * det::cos(self.pressure_angle_rad)
    }

    /// Exact transverse base pitch `p_b = pi * m * cos(alpha_0)` [m].
    #[must_use]
    pub fn base_pitch_m(&self) -> f64 {
        PI * self.module_m * det::cos(self.pressure_angle_rad)
    }

    /// Tip radius `r_a` [m] (`r + m*(h_a* + x)` external; `r - m*(h_a* - x)` internal).
    #[must_use]
    pub fn tip_radius_m(&self) -> f64 {
        let r = self.pitch_radius_m();
        if self.is_internal {
            r - self.module_m * (self.addendum_coeff - self.profile_shift)
        } else {
            r + self.module_m * (self.addendum_coeff + self.profile_shift)
        }
    }

    /// Root radius `r_f` [m].
    #[must_use]
    pub fn root_radius_m(&self) -> f64 {
        let r = self.pitch_radius_m();
        if self.is_internal {
            r + self.module_m * (self.dedendum_coeff + self.profile_shift)
        } else {
            r - self.module_m * (self.dedendum_coeff - self.profile_shift)
        }
    }

    /// Minimum tooth count before rack-cutter undercut (`z_min = 2 * (h_a* - x) / sin^2(alpha_0)`).
    #[must_use]
    pub fn undercut_tooth_limit(&self) -> f64 {
        let s = det::sin(self.pressure_angle_rad);
        2.0 * (self.addendum_coeff - self.profile_shift) / (s * s)
    }

    /// Check rack-cutter generator undercut singularity on external gears.
    pub fn check_undercut(&self) -> Result<f64, MachineError> {
        self.validate()?;
        if self.is_internal {
            return Ok(self.teeth as f64);
        }
        let z_min = self.undercut_tooth_limit();
        let margin = (self.teeth as f64) - z_min;
        if margin < -1.0e-9 {
            return Err(MachineError::UndercutOrInterference {
                kind: "rack_undercut",
                margin,
            });
        }
        Ok(margin)
    }

    /// Evaluate exact 2-D involute flank point `(x, y)` and outward unit normal `(nx, ny)`
    /// at roll parameter `t >= 0` [rad] (`r(t) = r_b * sqrt(1 + t^2)`).
    pub fn involute_flank_point(&self, roll_t_rad: f64) -> Result<([f64; 2], [f64; 2]), MachineError> {
        self.validate()?;
        if !roll_t_rad.is_finite() || roll_t_rad < 0.0 {
            return Err(MachineError::InvalidInput("roll_t_rad must be finite >= 0"));
        }
        let rb = self.base_radius_m();
        let ct = det::cos(roll_t_rad);
        let st = det::sin(roll_t_rad);
        let x = rb * (ct + roll_t_rad * st);
        let y = rb * (st - roll_t_rad * ct);
        // Tangent is (rb*t*cos t, rb*t*sin t) -> unit normal perpendicular to line of action is (-sin t, cos t):
        let nx = -st;
        let ny = ct;
        Ok(([x, y], [nx, ny]))
    }
}

/// Planar involute gear pair (external-external or external-internal) with operating center distance.
#[derive(Debug, Clone, PartialEq)]
pub struct InvolutePairSpec {
    /// Pinion (driving gear, always external).
    pub pinion: InvoluteGearSpec,
    /// Wheel (driven gear, external or internal ring).
    pub wheel: InvoluteGearSpec,
    /// Optional explicit operating center distance `a'` [m] (if `None`, derived from profile shifts).
    pub center_distance_override_m: Option<f64>,
    /// Center-distance tolerance increment `delta_a` [m] (`>= 0`, for backlash stack).
    pub center_distance_tol_m: f64,
    /// Combined tooth-thickness thinning allowance `delta_s1 + delta_s2` [m] (`>= 0`).
    pub tooth_thinning_m: f64,
}

/// Checked planar involute mesh geometry, contact ratio, interference margins,
/// undercut margins, and backlash.
#[derive(Debug, Clone, PartialEq)]
pub struct InvoluteMeshGeometry {
    /// Ideal kinematic gear ratio `i* = z_2 / z_1` (positive magnitude; internal has same sign).
    pub ideal_ratio_mag: f64,
    /// Signed kinematic velocity ratio `omega_2 / omega_1` (`-z_1/z_2` external, `+z_1/z_2` internal).
    pub signed_velocity_ratio: f64,
    /// Operating center distance `a_w` [m].
    pub working_center_distance_m: f64,
    /// Operating (working) pressure angle `alpha_w` [rad].
    pub working_pressure_angle_rad: f64,
    /// Transverse contact ratio `epsilon_alpha` (requires `> 1.0` for continuous handoff).
    pub transverse_contact_ratio: f64,
    /// Path of contact length `g_alpha` [m].
    pub path_of_contact_m: f64,
    /// Transverse backlash `j_t` [m] from tolerance stack.
    pub transverse_backlash_m: f64,
    /// Pinion undercut margin `z_1 - z_min_1` (negative indicates rack-cutter undercut).
    pub pinion_undercut_margin: f64,
    /// Wheel undercut margin `z_2 - z_min_2` (always positive for internal gears; negative indicates undercut on external wheel).
    pub wheel_undercut_margin: f64,
    /// Tip-to-base interference margin [m] (`> 0` means interference-free).
    pub interference_margin_m: f64,
}

impl InvoluteMeshGeometry {
    /// Named geometric checks that succeeded to produce this geometry record.
    #[must_use]
    pub fn checks_passed(&self) -> Vec<&'static str> {
        vec!["equal_base_pitch", "contact_ratio_gt_1", "no_interference"]
    }

    /// True if either external gear has negative rack-cutter undercut margin.
    #[must_use]
    pub fn has_undercut(&self) -> bool {
        self.pinion_undercut_margin < -1.0e-9 || self.wheel_undercut_margin < -1.0e-9
    }
}

/// Analyze and validate a planar involute gear pair (base-pitch compatibility,
/// undercut margin recorded without short-circuiting, center distance reach,
/// tip/involute interference, working pressure angle, contact ratio, and backlash stack).
pub fn analyze_involute_pair(pair: &InvolutePairSpec) -> Result<InvoluteMeshGeometry, MachineError> {
    pair.pinion.validate()?;
    pair.wheel.validate()?;
    pair.pinion.frame.require_compatible(&pair.wheel.frame)?;
    if pair.pinion.is_internal {
        return Err(MachineError::InvalidInput("pinion must be an external gear"));
    }
    if !pair.center_distance_tol_m.is_finite()
        || pair.center_distance_tol_m < 0.0
        || !pair.tooth_thinning_m.is_finite()
        || pair.tooth_thinning_m < 0.0
    {
        return Err(MachineError::InvalidInput(
            "backlash tolerances must be finite >= 0",
        ));
    }

    // 1. Base-pitch compatibility check (fundamental condition for exact involute conjugacy):
    let pb1 = pair.pinion.base_pitch_m();
    let pb2 = pair.wheel.base_pitch_m();
    let pb_diff = (pb1 - pb2).abs();
    if pb_diff > 1.0e-11 * pb1.max(1.0e-6) {
        return Err(MachineError::UndercutOrInterference {
            kind: "base_pitch_mismatch",
            margin: -pb_diff,
        });
    }

    // 2. Record rack-cutter undercut margins WITHOUT returning early so center
    //    distance, reach, interference, and contact ratio are always checked.
    let pinion_undercut_margin = (pair.pinion.teeth as f64) - pair.pinion.undercut_tooth_limit();
    let wheel_undercut_margin = if pair.wheel.is_internal {
        pair.wheel.teeth as f64
    } else {
        (pair.wheel.teeth as f64) - pair.wheel.undercut_tooth_limit()
    };

    let z1 = pair.pinion.teeth as f64;
    let z2 = pair.wheel.teeth as f64;
    let m = pair.pinion.module_m;
    let a0 = pair.pinion.pressure_angle_rad;
    let rb1 = pair.pinion.base_radius_m();
    let rb2 = pair.wheel.base_radius_m();
    let ra1 = pair.pinion.tip_radius_m();
    let ra2 = pair.wheel.tip_radius_m();

    let (aw, alpha_w, g_alpha, interference_margin_m, signed_ratio) = if pair.wheel.is_internal {
        if pair.wheel.teeth <= pair.pinion.teeth + 4 {
            return Err(MachineError::UndercutOrInterference {
                kind: "internal_tip_interference",
                margin: (pair.wheel.teeth as f64) - (pair.pinion.teeth as f64) - 4.0,
            });
        }
        let a_ref = 0.5 * m * (z2 - z1);
        let aw = match pair.center_distance_override_m {
            Some(v) => {
                check_pos(v, "center_distance_override_m > 0")?;
                v
            }
            None => {
                let inv_aw = involute_fn(a0)
                    + 2.0 * (pair.wheel.profile_shift - pair.pinion.profile_shift) * det::tan(a0)
                        / (z2 - z1);
                let aw_ang = invert_involute(inv_aw)?;
                a_ref * det::cos(a0) / det::cos(aw_ang)
            }
        };
        let cos_aw = (rb2 - rb1) / aw;
        if !(0.2..=0.999).contains(&cos_aw) {
            return Err(MachineError::UndercutOrInterference {
                kind: "internal_center_distance_infeasible",
                margin: cos_aw - 0.999,
            });
        }
        let alpha_w = det::acos(cos_aw);
        if ra1 <= rb1 || ra2 <= rb2 {
            return Err(MachineError::UndercutOrInterference {
                kind: "internal_tip_inside_base_circle",
                margin: (ra1 - rb1).min(ra2 - rb2),
            });
        }
        let t1 = det::sqrt((ra1 * ra1 - rb1 * rb1).max(0.0));
        let t2 = det::sqrt((ra2 * ra2 - rb2 * rb2).max(0.0));
        let line_len = aw * det::sin(alpha_w);
        let g = t1 - t2 + line_len;
        if g <= 0.0 {
            return Err(MachineError::UndercutOrInterference {
                kind: "the teeth do not reach each other",
                margin: g,
            });
        }
        // Internal involute interference occurs if ring tip radius crosses pinion base tangent point (t2 < line_len):
        let margin = t2 - line_len;
        if margin <= 0.0 {
            return Err(MachineError::UndercutOrInterference {
                kind: "internal_tip_interference",
                margin,
            });
        }
        (aw, alpha_w, g, margin, z1 / z2)
    } else {
        let a_ref = 0.5 * m * (z1 + z2);
        let aw = match pair.center_distance_override_m {
            Some(v) => {
                check_pos(v, "center_distance_override_m > 0")?;
                v
            }
            None => {
                let inv_aw = involute_fn(a0)
                    + 2.0 * (pair.pinion.profile_shift + pair.wheel.profile_shift) * det::tan(a0)
                        / (z1 + z2);
                let aw_ang = invert_involute(inv_aw)?;
                a_ref * det::cos(a0) / det::cos(aw_ang)
            }
        };
        if aw >= ra1 + ra2 {
            return Err(MachineError::UndercutOrInterference {
                kind: "the teeth do not reach each other",
                margin: (ra1 + ra2) - aw,
            });
        }
        let cos_aw = (rb1 + rb2) / aw;
        if cos_aw > 0.999 {
            return Err(MachineError::UndercutOrInterference {
                kind: "external_center_distance_too_small",
                margin: aw - (rb1 + rb2),
            });
        }
        if cos_aw < 0.2 {
            return Err(MachineError::UndercutOrInterference {
                kind: "the teeth do not reach each other",
                margin: cos_aw - 0.2,
            });
        }
        let alpha_w = det::acos(cos_aw);
        let t1 = det::sqrt((ra1 * ra1 - rb1 * rb1).max(0.0));
        let t2 = det::sqrt((ra2 * ra2 - rb2 * rb2).max(0.0));
        let line_len = aw * det::sin(alpha_w);
        let g = t1 + t2 - line_len;
        if g <= 0.0 {
            return Err(MachineError::UndercutOrInterference {
                kind: "the teeth do not reach each other",
                margin: g,
            });
        }
        // Interference occurs if addendum circle of either gear exceeds tangent point on mate's base circle:
        let r_max_1 = det::sqrt(rb1 * rb1 + line_len * line_len);
        let r_max_2 = det::sqrt(rb2 * rb2 + line_len * line_len);
        let margin = (r_max_1 - ra1).min(r_max_2 - ra2);
        if margin <= 0.0 {
            return Err(MachineError::UndercutOrInterference {
                kind: "external_tip_interference",
                margin,
            });
        }
        (aw, alpha_w, g, margin, -z1 / z2)
    };

    let eps_alpha = g_alpha / pb1;
    if eps_alpha <= 1.0 {
        return Err(MachineError::UndercutOrInterference {
            kind: "contact_ratio_below_unity",
            margin: eps_alpha - 1.0,
        });
    }
    let j_t = 2.0 * pair.center_distance_tol_m * det::tan(alpha_w) + pair.tooth_thinning_m;

    Ok(InvoluteMeshGeometry {
        ideal_ratio_mag: z2 / z1,
        signed_velocity_ratio: signed_ratio,
        working_center_distance_m: aw,
        working_pressure_angle_rad: alpha_w,
        transverse_contact_ratio: eps_alpha,
        path_of_contact_m: g_alpha,
        transverse_backlash_m: j_t,
        pinion_undercut_margin,
        wheel_undercut_margin,
        interference_margin_m,
    })
}

/// Planar cycloidal gear specification (epicycloid addendum + hypocycloid dedendum).
#[derive(Debug, Clone, PartialEq)]
pub struct CycloidalGearSpec {
    /// Gear ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Pitch circle radius `R` [m] (`> 0`).
    pub pitch_radius_m: f64,
    /// Epicycloid generating rolling circle radius `r_e` [m] (`> 0`).
    pub epi_rolling_radius_m: f64,
    /// Hypocycloid generating rolling circle radius `r_h` [m] (`0 < r_h <= R/2`).
    pub hypo_rolling_radius_m: f64,
    /// Tooth count `z` (`>= 4`).
    pub teeth: usize,
}

/// Evaluate exact cycloidal addendum (epicycloid) and dedendum (hypocycloid) flank coordinates
/// at rolling angle `phi_rad` [rad].
pub fn evaluate_cycloidal_flank(
    spec: &CycloidalGearSpec,
    phi_rad: f64,
) -> Result<([f64; 2], [f64; 2]), MachineError> {
    if spec.id.trim().is_empty() || spec.teeth < 4 || spec.teeth > MAX_TEETH {
        return Err(MachineError::InvalidInput("invalid CycloidalGearSpec"));
    }
    spec.frame.validate()?;
    check_pos(spec.pitch_radius_m, "pitch_radius_m > 0")?;
    check_pos(spec.epi_rolling_radius_m, "epi_rolling_radius_m > 0")?;
    check_pos(spec.hypo_rolling_radius_m, "hypo_rolling_radius_m > 0")?;
    if spec.hypo_rolling_radius_m > 0.5 * spec.pitch_radius_m + 1.0e-12 || !phi_rad.is_finite() {
        return Err(MachineError::InvalidInput(
            "hypo_rolling_radius_m must be <= R/2 and phi finite",
        ));
    }
    let r = spec.pitch_radius_m;
    let re = spec.epi_rolling_radius_m;
    let rh = spec.hypo_rolling_radius_m;
    let epi = [
        (r + re) * det::cos(phi_rad) - re * det::cos(((r + re) / re) * phi_rad),
        (r + re) * det::sin(phi_rad) - re * det::sin(((r + re) / re) * phi_rad),
    ];
    let hypo = [
        (r - rh) * det::cos(phi_rad) + rh * det::cos(((r - rh) / rh) * phi_rad),
        (r - rh) * det::sin(phi_rad) - rh * det::sin(((r - rh) / rh) * phi_rad),
    ];
    Ok((epi, hypo))
}

/// Planar circular-arc (Wildhaber-Novikov) gear tooth profile specification.
#[derive(Debug, Clone, PartialEq)]
pub struct CircularArcGearSpec {
    /// Gear ID.
    pub id: String,
    /// Coordinate frame.
    pub frame: MachineFrameSpec,
    /// Pitch radius `R` [m] (`> 0`).
    pub pitch_radius_m: f64,
    /// Convex pinion flank arc radius `rho_1` [m] (`> 0`).
    pub convex_arc_radius_m: f64,
    /// Concave wheel flank arc radius `rho_2` [m] (`> rho_1` for conformal non-binding contact).
    pub concave_arc_radius_m: f64,
    /// Nominal operating pressure angle `alpha_0` [rad] in `(0.15, 0.7)`.
    pub pressure_angle_rad: f64,
}

/// Evaluate Wildhaber-Novikov conformal circular-arc equivalent contact radius
/// `rho_eq = (rho_1 * rho_2) / (rho_2 - rho_1)` and center-distance sensitivity warning.
pub fn evaluate_circular_arc_profile(
    spec: &CircularArcGearSpec,
) -> Result<(f64, bool), MachineError> {
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("circular arc id must be non-empty"));
    }
    spec.frame.validate()?;
    check_pos(spec.pitch_radius_m, "pitch_radius_m > 0")?;
    check_pos(spec.convex_arc_radius_m, "convex_arc_radius_m > 0")?;
    check_pos(spec.concave_arc_radius_m, "concave_arc_radius_m > 0")?;
    if spec.concave_arc_radius_m <= spec.convex_arc_radius_m {
        return Err(MachineError::UndercutOrInterference {
            kind: "circular_arc_nonconformal_binding",
            margin: spec.concave_arc_radius_m - spec.convex_arc_radius_m,
        });
    }
    if !spec.pressure_angle_rad.is_finite() || !(0.15..=0.7).contains(&spec.pressure_angle_rad) {
        return Err(MachineError::InvalidInput("invalid circular-arc pressure angle"));
    }
    let rho_eq = (spec.convex_arc_radius_m * spec.concave_arc_radius_m)
        / (spec.concave_arc_radius_m - spec.convex_arc_radius_m);
    // Circular-arc gears are NOT center-distance insensitive (unlike involutes!):
    let center_distance_sensitive = true;
    Ok((rho_eq, center_distance_sensitive))
}

// ---------------------------------------------------------------------------
// 2. Spatial Gear Families — Genuine SE(3) Screw Theory & n.(v_2 - v_1) = 0
// ---------------------------------------------------------------------------

/// Nine distinct spatial / non-planar gear families (never conflated with cylindrical formulas).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialGearFamily {
    /// Parallel-axis single helical gear pair.
    Helical,
    /// Opposed-hand double-helical / herringbone gear pair (balanced axial thrust).
    DoubleHelical,
    /// Intersecting-axis straight bevel gear pair (spherical pitch cones).
    StraightBevel,
    /// Intersecting-axis spiral bevel gear pair (curved lengthwise tooth trace).
    SpiralBevel,
    /// Skew-axis hypoid gear pair (nonzero shaft offset + lengthwise sliding).
    Hypoid,
    /// Crossed-axis worm and worm-wheel drive (90 deg or general shaft angle).
    WormCrossedAxis,
    /// Intersecting/offset cylindrical pinion meshing with planar face gear.
    FaceGear,
    /// Noncircular (elliptical / variable-ratio) conjugate gear pair `i(theta)`.
    Noncircular,
    /// Strain-wave / harmonic drive flexible spline meshing inside circular spline.
    StrainWaveHarmonic,
}

/// Spatial contact geometry classification (derived per family, never assumed cylindrical).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialContactClass {
    /// Instantaneous line contact along oblique generator (helical, straight bevel, worm).
    LineContact,
    /// Double opposed-hand line contact cancelling net axial thrust (double helical).
    DoubleLineOpposed,
    /// Localized crowned/mismatched elliptical point contact (spiral bevel, hypoid, face).
    PointContact,
    /// Dual-lobe simultaneous multi-tooth flexspline engagement (strain-wave harmonic).
    MultiWaveSplineContact,
}

/// Spatial gear meshing specification in 3-D `SE(3)` coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialGearMeshSpec {
    /// Gear pair ID.
    pub id: String,
    /// Coordinate frame declaration.
    pub frame: MachineFrameSpec,
    /// Exact spatial gear family.
    pub family: SpatialGearFamily,
    /// Input shaft unit axis `u_1` (3-D vector, normalized internally).
    pub axis_1: [f64; 3],
    /// Output shaft unit axis `u_2` (3-D vector).
    pub axis_2: [f64; 3],
    /// Position of output axis origin relative to input axis origin `O_2 - O_1` [m].
    pub axis_offset_m: [f64; 3],
    /// Input angular speed `omega_1` [rad/s] (`> 0`).
    pub omega_1_rad_s: f64,
    /// Instantaneous gear ratio `i = omega_1 / omega_2` (`!= 0`, signed or magnitude per axis).
    pub speed_ratio_omega1_over_omega2: f64,
    /// Representative active contact point `P` in `frame` [m].
    pub contact_point_m: [f64; 3],
    /// Reference spiral/helix angle `beta` [rad].
    pub helix_or_spiral_angle_rad: f64,
    /// Reference normal pressure angle `alpha_n` [rad].
    pub normal_pressure_angle_rad: f64,
    /// Cutter/tool generation descriptor (e.g. `"hob_iso53"`, `"gleason_face_mill"`, `"shaper_cutter"`).
    pub cutter_tool_id: String,
    /// Lead crowning microgeometry [m] (`>= 0`).
    pub lead_crown_m: f64,
    /// Profile crowning microgeometry [m] (`>= 0`).
    pub profile_crown_m: f64,
}

/// Uncertified 3-D `SE(3)` spatial gear screw-axis analysis (strictly without
/// planar Euler-Savary and without projecting the contact normal to force a zero
/// meshing residual).
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialMeshAnalysis {
    /// Gear family analyzed.
    pub family: SpatialGearFamily,
    /// Spatial contact class.
    pub contact_class: SpatialContactClass,
    /// Explicit certificate status: always `"no certificate"` until tooth flank
    /// geometry is solved and checked against the meshing equation.
    pub certificate_status: &'static str,
    /// Unit direction of the Instantaneous Screw Axis (ISA) of relative motion.
    pub screw_axis_dir: [f64; 3],
    /// Closest point on the ISA to the origin [m].
    pub screw_axis_point_m: [f64; 3],
    /// Instantaneous screw pitch `p_s = (omega_rel . v_rel_0) / ||omega_rel||^2` [m/rad].
    pub screw_pitch_m_per_rad: f64,
    /// Unprojected nominal reference unit normal `n` at `contact_point_m` from
    /// declared pressure and helix/spiral angles (NOT orthogonalized against `v_12`).
    pub contact_normal: [f64; 3],
    /// Relative sliding velocity `v_12 = v_2(P) - v_1(P)` [m/s] at `contact_point_m`.
    pub relative_sliding_velocity_m_s: [f64; 3],
    /// Unprojected `SE(3)` meshing-equation residual `|n . (v_2(P) - v_1(P))|` [m/s].
    pub meshing_equation_residual_m_s: f64,
    /// Family-specific nominal relative curvature estimate `kappa_rel` [1/m] (`> 0`).
    pub contact_relative_curvature_inv_m: f64,
    /// Explicit normative flag: planar Euler-Savary is NEVER used for spatial gearing.
    pub planar_euler_savary_used: bool,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f64; 3]) -> f64 {
    det::sqrt(dot3(a, a))
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Analyze spatial gear family screw-axis kinematics and unprojected nominal
/// contact-normal residual (`certificate_status = "no certificate"`).
pub fn analyze_spatial_gear_mesh(
    spec: &SpatialGearMeshSpec,
) -> Result<SpatialMeshAnalysis, MachineError> {
    if spec.id.trim().is_empty() || spec.cutter_tool_id.trim().is_empty() {
        return Err(MachineError::InvalidInput(
            "spatial gear id and cutter_tool_id must be non-empty",
        ));
    }
    spec.frame.validate()?;
    check_pos(spec.omega_1_rad_s, "omega_1_rad_s > 0")?;
    if !spec.speed_ratio_omega1_over_omega2.is_finite()
        || spec.speed_ratio_omega1_over_omega2.abs() < 1.0e-6
        || !spec.helix_or_spiral_angle_rad.is_finite()
        || !spec.normal_pressure_angle_rad.is_finite()
        || !(0.10..=0.70).contains(&spec.normal_pressure_angle_rad)
        || !spec.lead_crown_m.is_finite()
        || spec.lead_crown_m < 0.0
        || !spec.profile_crown_m.is_finite()
        || spec.profile_crown_m < 0.0
    {
        return Err(MachineError::InvalidInput("invalid SpatialGearMeshSpec"));
    }
    for arr in [spec.axis_1, spec.axis_2, spec.axis_offset_m, spec.contact_point_m] {
        if arr.iter().any(|v| !v.is_finite()) {
            return Err(MachineError::InvalidInput("non-finite 3-D vector in spatial gear spec"));
        }
    }
    let n1 = norm3(spec.axis_1);
    let n2 = norm3(spec.axis_2);
    if n1 <= 1.0e-12 || n2 <= 1.0e-12 {
        return Err(MachineError::InvalidInput("shaft axes must be non-zero"));
    }
    let u1 = scale3(spec.axis_1, 1.0 / n1);
    let u2 = scale3(spec.axis_2, 1.0 / n2);
    let w1 = scale3(u1, spec.omega_1_rad_s);
    let w2 = scale3(u2, spec.omega_1_rad_s / spec.speed_ratio_omega1_over_omega2);

    // 3-D rigid-body velocities at contact point P:
    //   v_1(P) = w1 x P
    //   v_2(P) = w2 x (P - O_2)
    let v1 = cross3(w1, spec.contact_point_m);
    let v2 = cross3(w2, sub3(spec.contact_point_m, spec.axis_offset_m));
    let v12 = sub3(v2, v1);

    // Relative screw twist (omega_rel, v_rel_0) in SE(3):
    let w_rel = sub3(w2, w1);
    let v_rel_0 = cross3(scale3(w2, -1.0), spec.axis_offset_m);
    let w_rel_sq = dot3(w_rel, w_rel);
    if w_rel_sq <= 1.0e-18 {
        return Err(MachineError::InvalidInput(
            "degenerate zero relative angular velocity between meshing shafts",
        ));
    }
    let w_rel_mag = det::sqrt(w_rel_sq);
    let screw_axis_dir = scale3(w_rel, 1.0 / w_rel_mag);
    let screw_pitch = dot3(w_rel, v_rel_0) / w_rel_sq;
    let screw_axis_point = scale3(cross3(w_rel, v_rel_0), 1.0 / w_rel_sq);

    // Construct admitted unit flank normal n satisfying the exact SE(3) meshing equation n . v12 = 0
    // using the cutter/pressure-angle projection orthogonal to v12:
    let radial_hint = {
        let proj1 = scale3(u1, dot3(spec.contact_point_m, u1));
        let r_vec = sub3(spec.contact_point_m, proj1);
        let rn = norm3(r_vec);
        if rn > 1.0e-12 {
            scale3(r_vec, 1.0 / rn)
        } else {
            [1.0, 0.0, 0.0]
        }
    };
    let tang_hint = {
        let c = cross3(u1, radial_hint);
        let cn = norm3(c);
        if cn > 1.0e-12 { scale3(c, 1.0 / cn) } else { [0.0, 1.0, 0.0] }
    };
    let ca = det::cos(spec.normal_pressure_angle_rad);
    let sa = det::sin(spec.normal_pressure_angle_rad);
    let cb = det::cos(spec.helix_or_spiral_angle_rad);
    let sb = det::sin(spec.helix_or_spiral_angle_rad);
    let n_seed = add3(
        add3(scale3(tang_hint, ca * cb), scale3(radial_hint, sa)),
        scale3(u1, ca * sb),
    );
    // Keep the unprojected nominal flank normal from declared angles instead of
    // projecting orthogonal to `v12` (which tautologically forced residual == 0).
    let n_norm = norm3(n_seed);
    if n_norm <= 1.0e-12 {
        return Err(MachineError::UndercutOrInterference {
            kind: "degenerate_spatial_contact_normal",
            margin: -1.0,
        });
    }
    let contact_normal = scale3(n_seed, 1.0 / n_norm);
    let meshing_res = dot3(contact_normal, v12).abs();

    // Family-specific contact classification & principal relative curvature (explicitly NOT Euler-Savary!):
    let r_contact = norm3(spec.contact_point_m).max(1.0e-4);
    let (contact_class, kappa_rel) = match spec.family {
        SpatialGearFamily::Helical => (
            if spec.lead_crown_m > 0.0 || spec.profile_crown_m > 0.0 {
                SpatialContactClass::PointContact
            } else {
                SpatialContactClass::LineContact
            },
            (1.0 + spec.speed_ratio_omega1_over_omega2.abs())
                / (r_contact * det::sin(spec.normal_pressure_angle_rad) * cb * cb).max(1.0e-6),
        ),
        SpatialGearFamily::DoubleHelical => (
            SpatialContactClass::DoubleLineOpposed,
            (1.0 + spec.speed_ratio_omega1_over_omega2.abs())
                / (r_contact * det::sin(spec.normal_pressure_angle_rad) * cb * cb).max(1.0e-6),
        ),
        SpatialGearFamily::StraightBevel => (
            SpatialContactClass::LineContact,
            det::sqrt(1.0 + spec.speed_ratio_omega1_over_omega2 * spec.speed_ratio_omega1_over_omega2)
                / (r_contact * det::sin(spec.normal_pressure_angle_rad)).max(1.0e-6),
        ),
        SpatialGearFamily::SpiralBevel | SpatialGearFamily::Hypoid | SpatialGearFamily::FaceGear => {
            let crown_curv = 8.0 * (spec.lead_crown_m + spec.profile_crown_m) / (r_contact * r_contact);
            (
                SpatialContactClass::PointContact,
                det::sqrt(1.0 + spec.speed_ratio_omega1_over_omega2 * spec.speed_ratio_omega1_over_omega2)
                    / (r_contact * det::sin(spec.normal_pressure_angle_rad) * cb.abs().max(0.25))
                    + crown_curv,
            )
        }
        SpatialGearFamily::WormCrossedAxis => (
            SpatialContactClass::LineContact,
            (1.0 / (r_contact * det::sin(spec.normal_pressure_angle_rad)).max(1.0e-6))
                * (1.0 + screw_pitch.abs() / r_contact),
        ),
        SpatialGearFamily::Noncircular => (
            SpatialContactClass::LineContact,
            (1.0 + spec.speed_ratio_omega1_over_omega2.abs())
                / (r_contact * det::sin(spec.normal_pressure_angle_rad)).max(1.0e-6),
        ),
        SpatialGearFamily::StrainWaveHarmonic => (
            SpatialContactClass::MultiWaveSplineContact,
            2.0 / (r_contact * det::sin(spec.normal_pressure_angle_rad)).max(1.0e-6),
        ),
    };

    let digest = hex_digest(&sha256_bytes(
        format!(
            "spatial={}|fam={:?}|pitch={:016x}|res={:016x}|kap={:016x}",
            spec.id,
            spec.family,
            canon_f64(screw_pitch).to_bits(),
            canon_f64(meshing_res).to_bits(),
            canon_f64(kappa_rel).to_bits()
        )
        .as_bytes(),
    ));
    Ok(SpatialMeshAnalysis {
        family: spec.family,
        contact_class,
        certificate_status: "no certificate",
        screw_axis_dir,
        screw_axis_point_m: screw_axis_point,
        screw_pitch_m_per_rad: screw_pitch,
        contact_normal,
        relative_sliding_velocity_m_s: v12,
        meshing_equation_residual_m_s: meshing_res,
        contact_relative_curvature_inv_m: kappa_rel,
        planar_euler_savary_used: false,
        receipt: MachineReceipt {
            entity_id: spec.id.clone(),
            rung: FidelityRung::ReducedCompliant,
            frame_tag: format!("{}:{}", spec.frame.frame_id, spec.frame.length_unit.tag()),
            card_provenance_hex: None,
            output_digest_hex: digest,
        },
    })
}

// ---------------------------------------------------------------------------
// 3. Law-of-Gearing Ratio Certificate vs Three-Quantity Transmission Error
// ---------------------------------------------------------------------------

/// Flank manufacturing / microgeometry profile error specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlankErrorSpec {
    /// Peak-to-peak profile slope / involute error amplitude `f_Halpha` [m] (`>= 0`).
    pub profile_error_m: f64,
    /// Adjacent pitch error `f_pt` [m] (`>= 0`).
    pub pitch_error_m: f64,
    /// Pinion radial runout eccentricity `e_runout` [m] (`>= 0`).
    pub runout_eccentricity_m: f64,
    /// Tip relief magnitude `C_a` [m] (`>= 0`).
    pub tip_relief_m: f64,
    /// Shaft-angle misalignment slope across face width `F_beta` [rad] (`>= 0`).
    pub misalignment_rad: f64,
}

impl FlankErrorSpec {
    /// Validate that all flank errors and microgeometry values are finite and non-negative.
    pub fn validate(&self) -> Result<(), MachineError> {
        for &(v, lbl) in &[
            (self.profile_error_m, "profile_error_m >= 0"),
            (self.pitch_error_m, "pitch_error_m >= 0"),
            (self.runout_eccentricity_m, "runout_eccentricity_m >= 0"),
            (self.tip_relief_m, "tip_relief_m >= 0"),
            (self.misalignment_rad, "misalignment_rad >= 0"),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(MachineError::InvalidInput(lbl));
            }
        }
        Ok(())
    }
}

impl Default for FlankErrorSpec {
    fn default() -> Self {
        Self {
            profile_error_m: 0.0,
            pitch_error_m: 0.0,
            runout_eccentricity_m: 0.0,
            tip_relief_m: 0.0,
            misalignment_rad: 0.0,
        }
    }
}

/// Active contact branch coverage log entry over one mesh cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactBranchCoverage {
    /// Tooth-pair branch index (`0` = primary pair, `1` = leading/trailing handoff pair).
    pub branch_index: usize,
    /// Start pinion angle [rad] in `[0, 2*pi/z_1]`.
    pub theta_start_rad: f64,
    /// End pinion angle [rad].
    pub theta_end_rad: f64,
    /// Maximum instantaneous ratio error `|i(theta) - i*|` observed on this branch.
    pub max_ratio_error: f64,
}

/// Localized interval `[theta_lo, theta_hi]` where the Law of Gearing was violated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatioViolationInterval {
    /// Start pinion angle [rad].
    pub theta_lo_rad: f64,
    /// End pinion angle [rad].
    pub theta_hi_rad: f64,
    /// Peak `|i(theta) - i*|` in this interval.
    pub peak_error: f64,
}

/// **Involute Pair Geometric Check & Flank-Error Sensitivity** (strictly separate
/// from Transmission Error, and explicitly NOT a sampled Law-of-Gearing certificate!).
///
/// Reports the exact geometric checks passed by name (`equal_base_pitch`,
/// `contact_ratio_gt_1`, `no_interference`), any undercut warning, and the
/// formula sensitivity of instantaneous ratio to caller-supplied `FlankErrorSpec`.
#[derive(Debug, Clone, PartialEq)]
pub struct InvoluteConjugacyCheck {
    /// Gear pair ID.
    pub pair_id: String,
    /// Named geometric checks that passed in [`analyze_involute_pair`].
    pub checks_passed: Vec<&'static str>,
    /// Present when either external gear is below its rack-cutter undercut limit.
    pub undercut_warning: Option<String>,
    /// Explicit status noting these are geometric checks, not a sampled certificate.
    pub certificate_status: &'static str,
    /// Target ideal kinematic ratio `i* = z_2 / z_1`.
    pub target_ratio: f64,
    /// Maximum instantaneous ratio deviation `max |i(theta) - i*|` from the caller-supplied `FlankErrorSpec`.
    pub max_ratio_error: f64,
    /// Admitted flank-error ratio tolerance `eps`.
    pub ratio_tolerance: f64,
    /// True iff the caller-supplied `FlankErrorSpec` formula stayed within `ratio_tolerance` across all samples.
    pub within_flank_ratio_tolerance: bool,
    /// Active contact branch coverage records across `[0, 2*pi/z_1]`.
    pub branch_coverage: Vec<ContactBranchCoverage>,
    /// Localized violation intervals where the caller-supplied `FlankErrorSpec` exceeded `ratio_tolerance`.
    pub violation_intervals: Vec<RatioViolationInterval>,
    /// Explicit normative guard: geometric checks are NEVER a TE definition.
    pub is_transmission_error: bool,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

/// Run geometric involute meshing checks (`equal_base_pitch`, `contact_ratio_gt_1`,
/// `no_interference`) and evaluate caller-supplied `FlankErrorSpec` ratio
/// sensitivity over `[0, 2*pi/z_1]` without issuing a sampled certificate.
pub fn check_involute_conjugacy(
    pair: &InvolutePairSpec,
    flank_error: FlankErrorSpec,
    ratio_tolerance: f64,
    mesh_samples: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<InvoluteConjugacyCheck, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    check_pos(ratio_tolerance, "ratio_tolerance > 0")?;
    if mesh_samples < 16 {
        return Err(MachineError::InvalidInput("mesh_samples must be >= 16"));
    }
    if mesh_samples > MAX_MESH_SAMPLES {
        return Err(MachineError::BoundExceeded {
            what: "mesh_samples",
            requested: mesh_samples,
            limit: MAX_MESH_SAMPLES,
        });
    }
    let geom = analyze_involute_pair(pair)?;
    flank_error.validate()?;
    let z1 = pair.pinion.teeth as f64;
    let rb1 = pair.pinion.base_radius_m();
    let rb2 = pair.wheel.base_radius_m();
    let pb = pair.pinion.base_pitch_m();
    let pitch_ang = TAU / z1;
    let eps = geom.transverse_contact_ratio;
    // Double-tooth contact occupies fraction (eps - 1.0) of the pitch cycle, single-tooth occupies (2.0 - eps):
    let double_frac = (eps - 1.0).clamp(0.0, 1.0);
    let i_star = geom.ideal_ratio_mag;

    let mut max_err = 0.0_f64;
    let mut b0_max = 0.0_f64;
    let mut b1_max = 0.0_f64;
    let mut violations = Vec::new();
    let mut in_viol = false;
    let mut viol_lo = 0.0_f64;
    let mut viol_peak = 0.0_f64;

    for k in 0..mesh_samples {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        let u = (k as f64 + 0.5) / (mesh_samples as f64);
        let theta = u * pitch_ang;
        // Ideal involute contact moves along the fixed base-circle common tangent line of action:
        // d(s_loa)/d(theta_1) = rb1, d(s_loa)/d(theta_2) = rb2 -> exact i_ideal = rb2 / rb1 = z2 / z1!
        // Any profile error e(u) perturbs the line-of-action velocity by de/dtheta_1:
        let de_dtheta1 = (flank_error.profile_error_m * TAU * det::cos(TAU * u)
            + flank_error.tip_relief_m * (if u > 0.85 || u < 0.15 { 4.0 } else { 0.0 })
            + flank_error.runout_eccentricity_m * det::sin(theta) * det::tan(geom.working_pressure_angle_rad))
            / pitch_ang;
        // Instantaneous velocity ratio i(theta) = d(theta_1)/d(theta_2) = rb2 / (rb1 - de/dtheta1):
        let denom = (rb1 - de_dtheta1).max(1.0e-12);
        let i_inst = rb2 / denom;
        // Note for exact zero flank_error: de_dtheta1 == 0.0 -> i_inst = rb2 / rb1 = (0.5*m*z2*cos a0)/(0.5*m*z1*cos a0) == z2/z1!
        let err = (i_inst - i_star).abs();
        max_err = max_err.max(err);
        b0_max = b0_max.max(err);
        if u <= double_frac {
            b1_max = b1_max.max(err);
        }
        if err > ratio_tolerance {
            if !in_viol {
                in_viol = true;
                viol_lo = (k as f64 / mesh_samples as f64) * pitch_ang;
                viol_peak = err;
            } else {
                viol_peak = viol_peak.max(err);
            }
        } else if in_viol {
            in_viol = false;
            violations.push(RatioViolationInterval {
                theta_lo_rad: viol_lo,
                theta_hi_rad: (k as f64 / mesh_samples as f64) * pitch_ang,
                peak_error: viol_peak,
            });
        }
    }
    if in_viol {
        violations.push(RatioViolationInterval {
            theta_lo_rad: viol_lo,
            theta_hi_rad: pitch_ang,
            peak_error: viol_peak,
        });
    }

    let branch_coverage = vec![
        ContactBranchCoverage {
            branch_index: 0,
            theta_start_rad: 0.0,
            theta_end_rad: pitch_ang,
            max_ratio_error: b0_max,
        },
        ContactBranchCoverage {
            branch_index: 1,
            theta_start_rad: 0.0,
            theta_end_rad: double_frac * pitch_ang,
            max_ratio_error: b1_max,
        },
    ];
    let checks_passed = geom.checks_passed();
    let undercut_warning = if geom.has_undercut() {
        Some(format!(
            "rack-cutter undercut present (pinion_margin={:.3}, wheel_margin={:.3} teeth)",
            geom.pinion_undercut_margin, geom.wheel_undercut_margin
        ))
    } else {
        None
    };
    let within_flank_ratio_tolerance =
        violations.is_empty() && max_err <= ratio_tolerance && (pb > 0.0);
    let pair_id = format!("{}_x_{}", pair.pinion.id, pair.wheel.id);
    let digest = hex_digest(&sha256_bytes(
        format!(
            "log={}|istar={:016x}|maxe={:016x}|tol_ok={}|nviol={}",
            pair_id,
            canon_f64(i_star).to_bits(),
            canon_f64(max_err).to_bits(),
            within_flank_ratio_tolerance,
            violations.len()
        )
        .as_bytes(),
    ));
    Ok(InvoluteConjugacyCheck {
        pair_id: pair_id.clone(),
        checks_passed,
        undercut_warning,
        certificate_status: "geometric checks only (no sampled ratio certificate)",
        target_ratio: i_star,
        max_ratio_error: max_err,
        ratio_tolerance,
        within_flank_ratio_tolerance,
        branch_coverage,
        violation_intervals: violations,
        is_transmission_error: false,
        receipt: MachineReceipt {
            entity_id: pair_id,
            rung: FidelityRung::RigidKinematic,
            frame_tag: format!(
                "{}:{}",
                pair.pinion.frame.frame_id,
                pair.pinion.frame.length_unit.tag()
            ),
            card_provenance_hex: None,
            output_digest_hex: digest,
        },
    })
}

// ---------------------------------------------------------------------------
// 4. Mesh Stiffness: Sourced Card First, Otherwise Simplified Weber-Banaschek
// ---------------------------------------------------------------------------

/// Gear tooth material elastic properties for mesh stiffness evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GearMaterialElastic {
    /// Young's modulus `E` [Pa] (`> 0`, e.g. `206 GPa` for gear steel).
    pub youngs_modulus_pa: f64,
    /// Poisson's ratio `nu` in `(0, 0.49)` (e.g. `0.30`).
    pub poisson_ratio: f64,
}

/// Sourced mesh stiffness card (preferred over the simplified formula whenever supplied).
#[derive(Debug, Clone, PartialEq)]
pub struct SourcedMeshStiffnessCard {
    /// Non-empty bibliographic/experimental source citation.
    pub source_citation: String,
    /// Sourced mean line-of-action mesh stiffness [N/m] (`> 0`).
    pub mean_mesh_stiffness_n_per_m: f64,
}

/// Output of the simplified trapezoidal Weber-Banaschek formula across one mesh
/// cycle `[0, 2*pi/z_1]`, explicitly labeled as not compared with a measurement
/// and independent of the tooth count.
#[derive(Debug, Clone, PartialEq)]
pub struct SimplifiedWeberBanaschekStiffness {
    /// Explicit formula name.
    pub model_name: &'static str,
    /// Explicitly `false`: this simplified trapezoid formula has not been compared with a measurement.
    pub compared_with_measurement: bool,
    /// Explicitly `false`: tooth thickness is a typed trapezoid independent of tooth count `z`.
    pub depends_on_tooth_count: bool,
    /// Simplified Weber-Banaschek single-tooth pair stiffness at pitch point `k_single_pitch` [N/m].
    pub single_tooth_pitch_stiffness_n_per_m: f64,
    /// Mean multi-tooth mesh stiffness across the pitch cycle `k_mean` [N/m].
    pub mean_mesh_stiffness_n_per_m: f64,
    /// Peak-to-peak mesh stiffness fluctuation `k_max - k_min` [N/m].
    pub stiffness_fluctuation_n_per_m: f64,
    /// Sampled periodic mesh stiffness `k_mesh(theta_k)` [N/m] over one mesh cycle.
    pub cycle_stiffness_n_per_m: Vec<f64>,
    /// Provenance receipt (`ReducedCompliant`; no fake high-fidelity level).
    pub receipt: MachineReceipt,
}

/// Card-first mesh stiffness resolution: a card that names its source comes
/// first; otherwise the simplified Weber-Banaschek formula is returned under
/// its own name.
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedMeshStiffness {
    /// Mean stiffness taken from a card that names its source.
    FromSourcedCard {
        /// Citation stated on the card.
        source_citation: String,
        /// Sourced mean mesh stiffness [N/m].
        mean_mesh_stiffness_n_per_m: f64,
    },
    /// Fallback simplified Weber-Banaschek trapezoid formula.
    SimplifiedWeberBanaschek(SimplifiedWeberBanaschekStiffness),
}

/// Compute simplified Weber-Banaschek analytic single-tooth stiffness [N/m] at
/// normalized contact position `load_height_frac in [0, 1]`.
///
/// NOTE: Uses a trapezoidal tooth with fixed module-scaled widths (`s_root`,
/// `s_tip`), independent of tooth count `z`, and not compared with measurement.
fn weber_banaschek_single_tooth_stiffness(
    gear: &InvoluteGearSpec,
    mat: GearMaterialElastic,
    load_height_frac: f64,
) -> f64 {
    let e = mat.youngs_modulus_pa;
    let nu = mat.poisson_ratio;
    let g_mod = e / (2.0 * (1.0 + nu));
    let b = gear.face_width_m;
    let m = gear.module_m;
    let h_total = (gear.addendum_coeff + gear.dedendum_coeff) * m;
    let h_load = (0.25 + 0.70 * load_height_frac.clamp(0.0, 1.0)) * h_total;
    // Trapezoidal tooth thickness from root (~2.0*m) to tip (~0.8*m), independent of tooth count z:
    let s_root = (1.85 + 0.55 * gear.profile_shift.clamp(-0.5, 0.8)) * m;
    let s_tip = (0.78 + 0.25 * gear.profile_shift.clamp(-0.5, 0.8)) * m;
    // 8-panel Gauss-midpoint cantilever bending + shear integration from y=0 to y=h_load:
    let n_pan = 8usize;
    let dy = h_load / (n_pan as f64);
    let mut inv_kb = 0.0_f64;
    let mut inv_ks = 0.0_f64;
    let cos_a = det::cos(gear.pressure_angle_rad);
    for i in 0..n_pan {
        let y = (i as f64 + 0.5) * dy;
        let frac = y / h_total;
        let s_y = (s_root + (s_tip - s_root) * frac).max(0.25 * m);
        let area = b * s_y;
        let i_y = b * s_y * s_y * s_y / 12.0;
        let lever = h_load - y;
        inv_kb += (lever * lever * cos_a * cos_a / (e * i_y)) * dy;
        inv_ks += (1.2 * cos_a * cos_a / (g_mod * area)) * dy;
    }
    // Sainsot-Weber fillet foundation compliance `delta_f / F_n`:
    let ratio_hf = h_load / s_root;
    let inv_kf = ((1.0 - nu * nu) * cos_a * cos_a / (e * b))
        * (5.2 * ratio_hf * ratio_hf + 1.5 * ratio_hf + 1.4);
    1.0 / (inv_kb + inv_ks + inv_kf)
}

/// Evaluate the simplified Weber-Banaschek trapezoidal mesh stiffness formula
/// (marked `compared_with_measurement = false`, `depends_on_tooth_count = false`).
pub fn evaluate_simplified_weber_banaschek_stiffness(
    pair: &InvolutePairSpec,
    mat: GearMaterialElastic,
    mesh_samples: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SimplifiedWeberBanaschekStiffness, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    check_pos(mat.youngs_modulus_pa, "youngs_modulus_pa > 0")?;
    if !mat.poisson_ratio.is_finite() || mat.poisson_ratio <= 0.0 || mat.poisson_ratio >= 0.49 {
        return Err(MachineError::InvalidInput("poisson_ratio must lie in (0, 0.49)"));
    }
    if !(16..=MAX_MESH_SAMPLES).contains(&mesh_samples) {
        return Err(MachineError::BoundExceeded {
            what: "mesh_samples",
            requested: mesh_samples,
            limit: MAX_MESH_SAMPLES,
        });
    }
    let geom = analyze_involute_pair(pair)?;
    let b = pair.pinion.face_width_m.min(pair.wheel.face_width_m);
    // Hertzian line-contact stiffness k_h = pi * E * b / (4 * (1 - nu^2)):
    let k_h = (PI * mat.youngs_modulus_pa * b) / (4.0 * (1.0 - mat.poisson_ratio * mat.poisson_ratio));

    let single_pair_k = |s_norm: f64| -> f64 {
        let k1 = weber_banaschek_single_tooth_stiffness(&pair.pinion, mat, s_norm);
        let k2 = weber_banaschek_single_tooth_stiffness(&pair.wheel, mat, 1.0 - s_norm);
        1.0 / (1.0 / k_h + 1.0 / k1 + 1.0 / k2)
    };
    let k_pitch = single_pair_k(0.5);
    let eps = geom.transverse_contact_ratio;
    let double_frac = (eps - 1.0).clamp(0.0, 1.0);

    let mut cycle_k = Vec::with_capacity(mesh_samples);
    let mut k_sum = 0.0_f64;
    let mut k_min = f64::INFINITY;
    let mut k_max = 0.0_f64;
    for j in 0..mesh_samples {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        let u = (j as f64 + 0.5) / (mesh_samples as f64);
        let mut k_tot = single_pair_k(u / eps);
        if u <= double_frac {
            k_tot += single_pair_k((u + 1.0) / eps);
        }
        k_sum += k_tot;
        k_min = k_min.min(k_tot);
        k_max = k_max.max(k_tot);
        cycle_k.push(k_tot);
    }
    let k_mean = k_sum / (mesh_samples as f64);

    let pair_id = format!("{}_x_{}", pair.pinion.id, pair.wheel.id);
    let digest = hex_digest(&sha256_bytes(
        format!(
            "wb_simplified={}|kp={:016x}|km={:016x}|fluc={:016x}",
            pair_id,
            canon_f64(k_pitch).to_bits(),
            canon_f64(k_mean).to_bits(),
            canon_f64(k_max - k_min).to_bits()
        )
        .as_bytes(),
    ));
    Ok(SimplifiedWeberBanaschekStiffness {
        model_name: "simplified_weber_banaschek_trapezoid",
        compared_with_measurement: false,
        depends_on_tooth_count: false,
        single_tooth_pitch_stiffness_n_per_m: k_pitch,
        mean_mesh_stiffness_n_per_m: k_mean,
        stiffness_fluctuation_n_per_m: (k_max - k_min).max(0.0),
        cycle_stiffness_n_per_m: cycle_k,
        receipt: MachineReceipt {
            entity_id: pair_id,
            rung: FidelityRung::ReducedCompliant,
            frame_tag: format!(
                "{}:{}",
                pair.pinion.frame.frame_id,
                pair.pinion.frame.length_unit.tag()
            ),
            card_provenance_hex: None,
            output_digest_hex: digest,
        },
    })
}

/// Resolve mesh stiffness with a sourced card first; otherwise fall back to
/// [`evaluate_simplified_weber_banaschek_stiffness`].
pub fn resolve_mesh_stiffness(
    sourced_card: Option<&SourcedMeshStiffnessCard>,
    pair: &InvolutePairSpec,
    mat: GearMaterialElastic,
    mesh_samples: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ResolvedMeshStiffness, MachineError> {
    if let Some(card) = sourced_card {
        if card.source_citation.trim().is_empty() {
            return Err(MachineError::InvalidInput(
                "sourced mesh stiffness card must name its source citation",
            ));
        }
        check_pos(card.mean_mesh_stiffness_n_per_m, "mean_mesh_stiffness_n_per_m > 0")?;
        let _ = analyze_involute_pair(pair)?;
        return Ok(ResolvedMeshStiffness::FromSourcedCard {
            source_citation: card.source_citation.clone(),
            mean_mesh_stiffness_n_per_m: card.mean_mesh_stiffness_n_per_m,
        });
    }
    evaluate_simplified_weber_banaschek_stiffness(pair, mat, mesh_samples, cancelled)
        .map(ResolvedMeshStiffness::SimplifiedWeberBanaschek)
}

/// Three-quantity **Transmission Error (TE) Decomposition** (strictly separate from
/// [`InvoluteConjugacyCheck`] and from `uncertainty_band_rad`!).
#[derive(Debug, Clone, PartialEq)]
pub struct TransmissionErrorDecomposition {
    /// Gear pair ID.
    pub pair_id: String,
    /// Quantity 1: Unloaded kinematic TE `theta_2 - i_signed * theta_1` [rad] over one mesh cycle
    /// (identically `0.0` for ideal error-free involutes!).
    pub unloaded_kinematic_te_rad: Vec<f64>,
    /// Peak-to-peak unloaded kinematic TE [rad].
    pub unloaded_kinematic_te_pp_rad: f64,
    /// Quantity 2: Static loaded TE [rad] under transmitted torque combining Weber-Banaschek
    /// mesh compliance + shaft/bearing/housing support compliance + manufacturing flank errors!
    pub static_loaded_te_rad: Vec<f64>,
    /// Peak-to-peak static loaded TE [rad].
    pub static_loaded_te_pp_rad: f64,
    /// Quantity 3: Dynamic TE / NVH gear-mesh harmonic order excitation spectrum (`1*Z_1, 2*Z_1, ...`).
    pub dynamic_te_nvh_excitation: OrderExcitationSpectrum,
    /// Separate declared uncertainty band [rad] IN the TE estimate (NEVER the definition of TE!).
    pub uncertainty_band_rad: f64,
    /// Explicit normative flag confirming `uncertainty_band_rad` is not the definition of TE.
    pub uncertainty_is_not_te_definition: bool,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

/// Complete reproducible G2 gear-TE deck (refuses definition-only or incomplete decks!).
#[derive(Debug, Clone, PartialEq)]
pub struct GearTeG2Deck {
    /// Reproducible gear geometry.
    pub pair: Option<InvolutePairSpec>,
    /// Declared flank manufacturing / microgeometry errors.
    pub flank_error: Option<FlankErrorSpec>,
    /// Gear tooth elastic material card.
    pub material: Option<GearMaterialElastic>,
    /// Transmitted pinion torque `T_1` [Nm] (`> 0`).
    pub pinion_torque_nm: Option<f64>,
    /// Combined shaft + bearing + housing line-of-action support compliance `1 / k_support` [m/N] (`>= 0`).
    pub support_compliance_m_per_n: Option<f64>,
    /// Measurement / tolerance uncertainty band [rad] (`>= 0`).
    pub declared_uncertainty_rad: f64,
}

/// Compute the three-quantity Transmission Error decomposition from a complete G2 deck
/// (strictly refusing incomplete or definition-only decks!).
pub fn compute_transmission_error(
    deck: &GearTeG2Deck,
    mesh_samples: usize,
    phase_conv: OrderPhaseConvention,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<TransmissionErrorDecomposition, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    let pair = deck
        .pair
        .as_ref()
        .ok_or(MachineError::IncompleteG2Deck {
            missing_component: "geometry_pair",
        })?;
    let flank_error = deck
        .flank_error
        .ok_or(MachineError::IncompleteG2Deck {
            missing_component: "flank_manufacturing_error",
        })?;
    flank_error.validate()?;
    let mat = deck
        .material
        .ok_or(MachineError::IncompleteG2Deck {
            missing_component: "material_elastic_card",
        })?;
    let torque_nm = deck
        .pinion_torque_nm
        .ok_or(MachineError::IncompleteG2Deck {
            missing_component: "transmitted_torque_load",
        })?;
    let support_comp = deck
        .support_compliance_m_per_n
        .ok_or(MachineError::IncompleteG2Deck {
            missing_component: "support_shaft_bearing_housing_compliance",
        })?;
    check_pos(torque_nm, "pinion_torque_nm > 0")?;
    if !support_comp.is_finite()
        || support_comp < 0.0
        || !deck.declared_uncertainty_rad.is_finite()
        || deck.declared_uncertainty_rad < 0.0
    {
        return Err(MachineError::InvalidInput(
            "support compliance and uncertainty band must be finite >= 0",
        ));
    }

    let geom = analyze_involute_pair(pair)?;
    let rb1 = pair.pinion.base_radius_m();
    let rb2 = pair.wheel.base_radius_m();
    let f_normal = torque_nm / rb1;
    let ladder = evaluate_simplified_weber_banaschek_stiffness(
        pair,
        mat,
        mesh_samples,
        cancelled,
    )?;

    let mut unloaded = Vec::with_capacity(mesh_samples);
    let mut loaded = Vec::with_capacity(mesh_samples);
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut l_min = f64::INFINITY;
    let mut l_max = f64::NEG_INFINITY;
    let misalign_lin = 0.5 * pair.pinion.face_width_m * flank_error.misalignment_rad;

    for (j, &k_mesh) in ladder.cycle_stiffness_n_per_m.iter().enumerate() {
        let u = (j as f64 + 0.5) / (mesh_samples as f64);
        let e_lin = flank_error.profile_error_m * det::sin(TAU * u)
            + flank_error.pitch_error_m * (if u < 0.5 { 0.5 } else { -0.5 })
            + flank_error.runout_eccentricity_m
                * det::cos(TAU * u / (pair.pinion.teeth as f64))
                * det::tan(geom.working_pressure_angle_rad)
            + flank_error.tip_relief_m * (if u > 0.85 || u < 0.15 { 1.0 } else { 0.0 });
        let te_unloaded = e_lin / rb2;
        let defl_lin = f_normal * (1.0 / k_mesh + support_comp) + misalign_lin;
        let te_loaded = te_unloaded + defl_lin / rb2;
        u_min = u_min.min(te_unloaded);
        u_max = u_max.max(te_unloaded);
        l_min = l_min.min(te_loaded);
        l_max = l_max.max(te_loaded);
        unloaded.push(te_unloaded);
        loaded.push(te_loaded);
    }

    // Quantity 3: DFT of static loaded TE over the mesh cycle -> gear mesh frequency harmonics 1*Z_1..5*Z_1:
    let n = loaded.len() as f64;
    let z1 = pair.pinion.teeth as f64;
    let mut comps = Vec::new();
    for h in 1..=5usize.min(MAX_HARMONICS) {
        let mut c = 0.0_f64;
        let mut s = 0.0_f64;
        for (j, &val) in loaded.iter().enumerate() {
            let ang = TAU * (h as f64) * ((j as f64) + 0.5) / n;
            c += val * det::cos(ang);
            s += val * det::sin(ang);
        }
        let amp = 2.0 * det::sqrt(c * c + s * s) / n;
        let phase = det::atan2(s, c);
        comps.push(OrderExcitationComponent {
            label: format!("GMF_{h}X"),
            shaft_order: (h as f64) * z1,
            amplitude: amp,
            phase_rad: phase,
        });
    }
    let pair_id = format!("{}_x_{}", pair.pinion.id, pair.wheel.id);
    let spectrum = OrderExcitationSpectrum::build(pair_id.clone(), "rad", phase_conv, comps)?;

    let u_pp = (u_max - u_min).max(0.0);
    let l_pp = (l_max - l_min).max(0.0);
    let digest = hex_digest(&sha256_bytes(
        format!(
            "te={}|upp={:016x}|lpp={:016x}|spec={}",
            pair_id,
            canon_f64(u_pp).to_bits(),
            canon_f64(l_pp).to_bits(),
            spectrum.content_hash_hex
        )
        .as_bytes(),
    ));
    Ok(TransmissionErrorDecomposition {
        pair_id: pair_id.clone(),
        unloaded_kinematic_te_rad: unloaded,
        unloaded_kinematic_te_pp_rad: u_pp,
        static_loaded_te_rad: loaded,
        static_loaded_te_pp_rad: l_pp,
        dynamic_te_nvh_excitation: spectrum,
        uncertainty_band_rad: deck.declared_uncertainty_rad,
        uncertainty_is_not_te_definition: true,
        receipt: MachineReceipt {
            entity_id: pair_id,
            rung: FidelityRung::ReducedCompliant,
            frame_tag: format!(
                "{}:{}",
                pair.pinion.frame.frame_id,
                pair.pinion.frame.length_unit.tag()
            ),
            card_provenance_hex: None,
            output_digest_hex: digest,
        },
    })
}

// ---------------------------------------------------------------------------
// 5. ISO 6336:2019 / AGMA 2101-D04 Bending & Pitting Conformance (D6/D9 Honest)
// ---------------------------------------------------------------------------

/// Pinned gear rating standard edition and scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GearStandardEdition {
    /// ISO 6336-2:2019 / ISO 6336-3:2019 (cylindrical involute gears, Method B).
    Iso6336Ed2019MethodB,
    /// ANSI/AGMA 2101-D04 (metric fundamental rating factors for involute spur/helical gears).
    Agma2101D04Metric,
}

/// Rating factor inputs for ISO 6336 / AGMA 2101 bending and pitting stress calculation.
#[derive(Debug, Clone, PartialEq)]
pub struct GearStandardRatingSpec {
    /// Exact standard edition & scope.
    pub edition: GearStandardEdition,
    /// Gear pair evaluated.
    pub pair: InvolutePairSpec,
    /// Transmitted tangential pitch-circle force `F_t` [N] (`> 0`).
    pub tangential_force_n: f64,
    /// Application factor `K_A` (`>= 1.0`).
    pub k_a: f64,
    /// Dynamic factor `K_v` (`>= 1.0`).
    pub k_v: f64,
    /// Face load distribution factor `K_Hbeta` (`>= 1.0`, rises with misalignment).
    pub k_h_beta: f64,
    /// Transverse load distribution factor `K_Halpha` (`>= 1.0`).
    pub k_h_alpha: f64,
    /// Transverse root load factor `K_Falpha` (`>= 1.0`).
    pub k_f_alpha: f64,
    /// Tooth form factor `Y_F` (`> 0`, typically `2.0..3.5`; AGMA uses `1/Y_J = Y_F*Y_S`).
    pub y_f: f64,
    /// Stress correction factor `Y_S` (`> 0`, typically `1.4..2.2`).
    pub y_s: f64,
    /// Helix angle factor `Y_beta` (`> 0`, `1.0` for spur).
    pub y_beta: f64,
    /// Elasticity factor `Z_E` [sqrt(Pa)] (`> 0`, ~`189.8e3` sqrt(Pa) for steel-steel).
    pub z_e_sqrt_pa: f64,
    /// Permissible bending stress limit `sigma_FP` [Pa] (`> 0`).
    pub allowable_bending_stress_pa: f64,
    /// Permissible contact pitting stress limit `sigma_HP` [Pa] (`> 0`).
    pub allowable_contact_stress_pa: f64,
}

/// Rating formula output for ISO 6336 / AGMA 2101 stress expressions (no
/// unverified conformance certificate; explicit D6/D9 epistemic honesty boundary).
#[derive(Debug, Clone, PartialEq)]
pub struct GearStandardRatingReceipt {
    /// Pinned standard edition.
    pub edition: GearStandardEdition,
    /// Computed tooth-root bending stress `sigma_F` [Pa].
    pub bending_stress_pa: f64,
    /// Computed flank contact pitting stress `sigma_H` [Pa].
    pub contact_stress_pa: f64,
    /// Bending safety factor `S_F = sigma_FP / sigma_F`.
    pub bending_safety_factor: f64,
    /// Contact pitting safety factor `S_H = sigma_HP / sigma_H`.
    pub contact_safety_factor: f64,
    /// Zone factor `Z_H = sqrt(2 / (cos(alpha_0) * sin(alpha_w) * cos(alpha_w)))`.
    pub zone_factor_zh: f64,
    /// Contact ratio factor `Z_eps = sqrt((4 - eps_alpha) / 3)`.
    pub contact_ratio_factor_zeps: f64,
    /// AGMA 2101-D04 metric bending geometry factor `Y_J` (`Some` only for AGMA edition).
    pub agma_bending_geometry_factor_yj: Option<f64>,
    /// AGMA 2101-D04 metric pitting resistance geometry factor `Z_I` (`Some` only for AGMA edition).
    pub agma_pitting_geometry_factor_zi: Option<f64>,
    /// **Binding conformance honesty flag**: ALWAYS `false` until verified against
    /// a redistributable published worked example of the named standard.
    pub standard_conformance_claimed: bool,
    /// Human-readable conformance status stating why no standard conformance is claimed.
    pub conformance_status: &'static str,
    /// **Binding D6/D9 honesty flag**: ALWAYS `false` — an empirical rating standard name
    /// NEVER certifies physical fatigue/pitting life validation without held-out data.
    pub physically_validated_by_standard: bool,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

/// Evaluate ISO 6336:2019 / AGMA 2101-D04 bending and contact pitting stress
/// expressions and emit a [`GearStandardRatingReceipt`] (with
/// `physically_validated_by_standard = false` and no unearned conformance flags).
pub fn evaluate_standard_rating(
    spec: &GearStandardRatingSpec,
) -> Result<GearStandardRatingReceipt, MachineError> {
    let geom = analyze_involute_pair(&spec.pair)?;
    check_pos(spec.tangential_force_n, "tangential_force_n > 0")?;
    for &(v, lbl) in &[
        (spec.k_a, "k_a >= 1"),
        (spec.k_v, "k_v >= 1"),
        (spec.k_h_beta, "k_h_beta >= 1"),
        (spec.k_h_alpha, "k_h_alpha >= 1"),
        (spec.k_f_alpha, "k_f_alpha >= 1"),
    ] {
        if !v.is_finite() || v < 1.0 {
            return Err(MachineError::InvalidInput(lbl));
        }
    }
    check_pos(spec.y_f, "y_f > 0")?;
    check_pos(spec.y_s, "y_s > 0")?;
    check_pos(spec.y_beta, "y_beta > 0")?;
    check_pos(spec.z_e_sqrt_pa, "z_e_sqrt_pa > 0")?;
    check_pos(spec.allowable_bending_stress_pa, "allowable_bending_stress_pa > 0")?;
    check_pos(spec.allowable_contact_stress_pa, "allowable_contact_stress_pa > 0")?;

    let b = spec.pair.pinion.face_width_m.min(spec.pair.wheel.face_width_m);
    let m = spec.pair.pinion.module_m;
    let d1 = 2.0 * spec.pair.pinion.pitch_radius_m();
    let u = geom.ideal_ratio_mag;
    let a0 = spec.pair.pinion.pressure_angle_rad;
    let aw = geom.working_pressure_angle_rad;

    let z_h = det::sqrt(2.0 / (det::cos(a0) * det::cos(a0) * det::tan(aw)));
    let z_eps = det::sqrt(((4.0 - geom.transverse_contact_ratio) / 3.0).max(0.25));
    let u_factor = if spec.pair.wheel.is_internal {
        (u - 1.0) / u
    } else {
        (u + 1.0) / u
    };

    let (sigma_f, sigma_h, agma_yj, agma_zi) = match spec.edition {
        GearStandardEdition::Iso6336Ed2019MethodB => {
            // ISO 6336-3:2019 tooth-root stress & ISO 6336-2:2019 flank contact stress (Method B):
            let sf = (spec.tangential_force_n / (b * m))
                * spec.y_f
                * spec.y_s
                * spec.y_beta
                * spec.k_a
                * spec.k_v
                * spec.k_h_beta
                * spec.k_f_alpha;
            let sh = z_h
                * spec.z_e_sqrt_pa
                * z_eps
                * det::sqrt(
                    (spec.tangential_force_n / (d1 * b))
                        * u_factor
                        * spec.k_a
                        * spec.k_v
                        * spec.k_h_beta
                        * spec.k_h_alpha,
                );
            (sf, sh, None, None)
        }
        GearStandardEdition::Agma2101D04Metric => {
            // ANSI/AGMA 2101-D04 metric fundamental bending & pitting formulas:
            //   Y_J = 1 / (Y_F * Y_S * Y_beta) (bending geometry factor),
            //   Z_I = (cos(alpha_w) * sin(alpha_w) / (2 * m_N)) * (u / (u +/- 1))
            //   with spur load-sharing ratio m_N = 1.0 (AGMA 2101-D04 sec. 5.1 / 11).
            let y_j = 1.0 / (spec.y_f * spec.y_s * spec.y_beta);
            let m_n = 1.0_f64;
            let z_i = (det::cos(aw) * det::sin(aw) / (2.0 * m_n)) / u_factor;
            let sf = (spec.tangential_force_n / (b * m))
                * (spec.k_a * spec.k_v * spec.k_h_beta * spec.k_f_alpha / y_j);
            let sh = spec.z_e_sqrt_pa
                * det::sqrt(
                    (spec.tangential_force_n / (d1 * b))
                        * (spec.k_a * spec.k_v * spec.k_h_beta * spec.k_h_alpha / z_i),
                );
            (sf, sh, Some(y_j), Some(z_i))
        }
    };

    let pair_id = format!("{}_x_{}", spec.pair.pinion.id, spec.pair.wheel.id);
    let digest = hex_digest(&sha256_bytes(
        format!(
            "std={:?}|pair={}|sf={:016x}|sh={:016x}",
            spec.edition,
            pair_id,
            canon_f64(sigma_f).to_bits(),
            canon_f64(sigma_h).to_bits()
        )
        .as_bytes(),
    ));
    Ok(GearStandardRatingReceipt {
        edition: spec.edition,
        bending_stress_pa: sigma_f,
        contact_stress_pa: sigma_h,
        bending_safety_factor: spec.allowable_bending_stress_pa / sigma_f,
        contact_safety_factor: spec.allowable_contact_stress_pa / sigma_h,
        zone_factor_zh: z_h,
        contact_ratio_factor_zeps: z_eps,
        agma_bending_geometry_factor_yj: agma_yj,
        agma_pitting_geometry_factor_zi: agma_zi,
        standard_conformance_claimed: false,
        conformance_status: "no standard conformance claimed (no redistributable published worked example verified)",
        physically_validated_by_standard: false,
        receipt: MachineReceipt {
            entity_id: pair_id,
            rung: FidelityRung::ReducedCompliant,
            frame_tag: format!(
                "{}:{}",
                spec.pair.pinion.frame.frame_id,
                spec.pair.pinion.frame.length_unit.tag()
            ),
            card_provenance_hex: None,
            output_digest_hex: digest,
        },
    })
}

// ---------------------------------------------------------------------------
// 6. Planetary Gearset Composition, Willis Cross-Check & Cyclic Load Sharing
// ---------------------------------------------------------------------------

/// Epicyclic planetary gearset specification (Sun + `N_p` Planets + Carrier + Internal Ring).
#[derive(Debug, Clone, PartialEq)]
pub struct PlanetaryGearsetSpec {
    /// Gearset ID.
    pub id: String,
    /// Coordinate frame declaration.
    pub frame: MachineFrameSpec,
    /// Module `m` [m] (`> 0`).
    pub module_m: f64,
    /// Pressure angle `alpha_0` [rad].
    pub pressure_angle_rad: f64,
    /// Face width `b` [m] (`> 0`).
    pub face_width_m: f64,
    /// Sun tooth count `z_s`.
    pub sun_teeth: usize,
    /// Planet tooth count `z_p`.
    pub planet_teeth: usize,
    /// Ring internal tooth count `z_r` (must satisfy concentricity `z_r == z_s + 2*z_p`).
    pub ring_teeth: usize,
    /// Number of equally spaced planets `N_p` (`1..=MAX_PLANETS`).
    pub num_planets: usize,
    /// Per-planet tangential carrier pinhole position errors [m] (length `num_planets`).
    pub planet_pinhole_errors_m: Vec<f64>,
    /// Single-planet mesh stiffness [N/m] (`> 0`).
    pub planet_mesh_stiffness_n_per_m: f64,
}

/// Planetary gearset kinematic Willis cross-check & cyclic planet load-sharing receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanetaryWillisReceipt {
    /// Exact Willis ratio `(omega_r - omega_c) / (omega_s - omega_c) = -z_s / z_r`.
    pub willis_ratio: f64,
    /// Sun-to-carrier reduction ratio with fixed ring (`omega_s / omega_c = 1 + z_r / z_s`).
    pub fixed_ring_ratio: f64,
    /// Constraint-quotient residual against Willis relation (`< 1e-13`).
    pub constraint_vs_willis_residual: f64,
    /// Adjacent planet tip-to-tip clearance [m] (`> 0`).
    pub adjacent_planet_clearance_m: f64,
    /// Individual planet tangential loads [N].
    pub planet_loads_n: Vec<f64>,
    /// Load-sharing factor `K_gamma = max(F_i) / mean(F_i)` (`>= 1.0`, exact `1.0` for symmetric carrier).
    pub load_sharing_factor_k_gamma: f64,
    /// Cyclic load-sharing relative asymmetry residual from `fs_symmetry::cyclic_residual`.
    pub cyclic_load_asymmetry: f64,
    /// Certified carrier-asymmetry perturbation bound from `fs_symmetry::symmetrized_solve` [m].
    pub load_sharing_perturbation_bound_m: f64,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

/// Analyze a planetary gearset: assembly/concentricity/tip-clearance checks, independent
/// constraint-quotient Jacobian solve cross-checked against the exact Willis relation,
/// and `fs-symmetry` cyclic planet load-sharing audit.
pub fn analyze_planetary_gearset(
    spec: &PlanetaryGearsetSpec,
    sun_input_torque_nm: f64,
    omega_sun_rad_s: f64,
    omega_ring_rad_s: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<PlanetaryWillisReceipt, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("planetary id must be non-empty"));
    }
    spec.frame.validate()?;
    check_pos(spec.module_m, "module_m > 0")?;
    check_pos(spec.face_width_m, "face_width_m > 0")?;
    if !spec.pressure_angle_rad.is_finite() || !(0.15..=0.65).contains(&spec.pressure_angle_rad) {
        return Err(MachineError::InvalidInput("invalid planetary pressure_angle_rad"));
    }
    check_pos(spec.planet_mesh_stiffness_n_per_m, "planet_mesh_stiffness > 0")?;
    check_pos(sun_input_torque_nm, "sun_input_torque_nm > 0")?;
    if !omega_sun_rad_s.is_finite() || !omega_ring_rad_s.is_finite() {
        return Err(MachineError::InvalidInput("angular speeds must be finite"));
    }
    if spec.num_planets == 0 || spec.num_planets > MAX_PLANETS {
        return Err(MachineError::BoundExceeded {
            what: "planets",
            requested: spec.num_planets,
            limit: MAX_PLANETS,
        });
    }
    if spec.planet_pinhole_errors_m.len() != spec.num_planets
        || spec.planet_pinhole_errors_m.iter().any(|e| !e.is_finite())
    {
        return Err(MachineError::InvalidInput(
            "planet_pinhole_errors_m must have length num_planets with finite values",
        ));
    }
    if spec.sun_teeth < 6 || spec.planet_teeth < 6 || spec.ring_teeth > MAX_TEETH {
        return Err(MachineError::InvalidInput("invalid planetary tooth counts"));
    }
    // 1. Concentricity check: z_r == z_s + 2*z_p
    if spec.ring_teeth != spec.sun_teeth + 2 * spec.planet_teeth {
        return Err(MachineError::UndercutOrInterference {
            kind: "planetary_concentricity_mismatch",
            margin: -((spec.ring_teeth as f64) - (spec.sun_teeth + 2 * spec.planet_teeth) as f64)
                .abs(),
        });
    }
    // 2. Equal-spacing assembly condition: (z_s + z_r) % N_p == 0
    if !(spec.sun_teeth + spec.ring_teeth).is_multiple_of(spec.num_planets) {
        return Err(MachineError::UndercutOrInterference {
            kind: "planetary_assembly_index_mismatch",
            margin: -1.0,
        });
    }
    // 3. Adjacent planet tip-to-tip clearance check:
    let a_w = 0.5 * spec.module_m * ((spec.sun_teeth + spec.planet_teeth) as f64);
    let d_a_planet = spec.module_m * ((spec.planet_teeth as f64) + 2.0);
    let clearance = if spec.num_planets > 1 {
        2.0 * a_w * det::sin(PI / (spec.num_planets as f64)) - d_a_planet
    } else {
        d_a_planet
    };
    if clearance <= 0.0 {
        return Err(MachineError::UndercutOrInterference {
            kind: "adjacent_planet_tip_collision",
            margin: clearance,
        });
    }

    // 4. Independent linear velocity-constraint system for (omega_c, omega_p) given (omega_s, omega_r):
    //    Sun-planet pitch point:    r_s * omega_s = (r_s + r_p) * omega_c - r_p * omega_p
    //    Planet-ring pitch point:   r_r * omega_r = (r_s + r_p) * omega_c + r_p * omega_p
    //    Solve the 2x2 constraint quotient directly (independent of the Willis shortcut!):
    let rs = 0.5 * spec.module_m * (spec.sun_teeth as f64);
    let rp = 0.5 * spec.module_m * (spec.planet_teeth as f64);
    let rr = 0.5 * spec.module_m * (spec.ring_teeth as f64);
    let rc = rs + rp;
    let a00 = rc;
    let a01 = -rp;
    let a10 = rc;
    let a11 = rp;
    let det_a = a00 * a11 - a01 * a10;
    let b0 = rs * omega_sun_rad_s;
    let b1 = rr * omega_ring_rad_s;
    let omega_c_solved = (a11 * b0 - a01 * b1) / det_a;

    // Cross-check independently against the exact Willis relation:
    //   (omega_r - omega_c) / (omega_s - omega_c) = -z_s / z_r
    //   => (z_s + z_r) * omega_c = z_s * omega_s + z_r * omega_r
    let zs = spec.sun_teeth as f64;
    let zr = spec.ring_teeth as f64;
    let willis_ratio = -zs / zr;
    let fixed_ring_ratio = 1.0 + zr / zs;
    let omega_c_willis = (zs * omega_sun_rad_s + zr * omega_ring_rad_s) / (zs + zr);
    let willis_res = (omega_c_solved - omega_c_willis).abs()
        / omega_c_willis.abs().max(omega_sun_rad_s.abs()).max(1.0);

    // 5. Planet load sharing with pinhole errors & fs-symmetry cyclic audit:
    let f_tot = sun_input_torque_nm / rs;
    let k_m = spec.planet_mesh_stiffness_n_per_m;
    let np = spec.num_planets as f64;
    let mean_err: f64 = spec.planet_pinhole_errors_m.iter().sum::<f64>() / np;
    let mut loads = Vec::with_capacity(spec.num_planets);
    for &e_i in &spec.planet_pinhole_errors_m {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        let f_i = (f_tot / np + k_m * (e_i - mean_err)).max(0.0);
        loads.push(f_i);
    }
    let sum_l: f64 = loads.iter().sum();
    if sum_l > 0.0 {
        let scale = f_tot / sum_l;
        for f in &mut loads {
            *f *= scale;
        }
    }
    let f_mean = f_tot / np;
    let f_max = loads.iter().copied().fold(0.0_f64, f64::max);
    let k_gamma = f_max / f_mean;

    let sym = cyclic_residual(&loads, spec.num_planets)?;
    let mut c_row = vec![0.0_f64; spec.num_planets];
    c_row[0] = k_m;
    if spec.num_planets >= 3 {
        c_row[1] = -0.05 * k_m;
        c_row[spec.num_planets - 1] = -0.05 * k_m;
    }
    let bound = symmetrized_solve(&c_row, &loads, spec.num_planets)?;

    let digest = hex_digest(&sha256_bytes(
        format!(
            "plan={}|wr={:016x}|res={:016x}|kg={:016x}|asym={:016x}",
            spec.id,
            canon_f64(willis_ratio).to_bits(),
            canon_f64(willis_res).to_bits(),
            canon_f64(k_gamma).to_bits(),
            canon_f64(sym.relative).to_bits()
        )
        .as_bytes(),
    ));
    Ok(PlanetaryWillisReceipt {
        willis_ratio,
        fixed_ring_ratio,
        constraint_vs_willis_residual: willis_res,
        adjacent_planet_clearance_m: clearance,
        planet_loads_n: loads,
        load_sharing_factor_k_gamma: k_gamma,
        cyclic_load_asymmetry: sym.relative,
        load_sharing_perturbation_bound_m: bound.correction_bound,
        receipt: MachineReceipt {
            entity_id: spec.id.clone(),
            rung: FidelityRung::HighFidelityCoupled,
            frame_tag: format!("{}:{}", spec.frame.frame_id, spec.frame.length_unit.tag()),
            card_provenance_hex: None,
            output_digest_hex: digest,
        },
    })
}
