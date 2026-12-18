//! Generic attached thin-airfoil to separated flat-plate section blend
//! shared by lifting-surface and propeller-airframe coupling solvers.

use fs_math::det;
use fs_wing::nonlinear::StripRegime;

/// Shared quasi-steady section regime for the aircraft's existing Estimated
/// thin-airfoil/flat-plate model. Both force channels must use the same weight
/// at the same solved effective incidence, including twist and induction.
fn separated_weight(alpha_rad: f64) -> (f64, StripRegime) {
    let magnitude = alpha_rad.abs();
    if magnitude <= 0.30 {
        (0.0, StripRegime::Attached)
    } else if magnitude < 0.45 {
        let t = (magnitude - 0.30) / 0.15;
        (t * t * (3.0 - 2.0 * t), StripRegime::Blended)
    } else {
        (1.0, StripRegime::Separated)
    }
}

pub fn section_lift(alpha_rad: f64, camber: f64) -> (f64, StripRegime) {
    let (weight, regime) = separated_weight(alpha_rad);
    let attached = core::f64::consts::TAU * (alpha_rad + 2.0 * camber);
    if regime == StripRegime::Attached {
        return (attached, regime);
    }
    let separated = fs_airfoil::FLAT_PLATE_CD90 * det::sin(alpha_rad) * det::cos(alpha_rad);
    if regime == StripRegime::Separated {
        (separated, regime)
    } else {
        (attached * (1.0 - weight) + separated * weight, regime)
    }
}

/// Non-lifting profile plus separated pressure drag, without induced drag.
/// The existing flat-plate normal force Cn=Cd90*sin(alpha), Ca=0 transforms
/// to Cd=Cd90*sin²(alpha). This must accompany its separated lift channel:
/// leaving the attached Cd in place discards the plate's pressure work.
pub fn section_profile_drag(alpha_rad: f64, attached_cd: f64) -> f64 {
    let (weight, regime) = separated_weight(alpha_rad);
    if regime == StripRegime::Attached {
        return attached_cd;
    }
    let sin_alpha = det::sin(alpha_rad);
    let separated = fs_airfoil::FLAT_PLATE_CD90 * sin_alpha * sin_alpha;
    if regime == StripRegime::Separated {
        separated
    } else {
        attached_cd * (1.0 - weight) + separated * weight
    }
}

/// Quarter-chord pitching moment from the same attached/separated section
/// model as lift and profile drag. The separated normal force acts at
/// x_cp/c = 0.25 + 0.25*(1 - cos(alpha)), as in fs-airfoil's flat plate;
/// using the attached camber couple after separation would leave the force
/// at the wrong chordwise station. The caller supplies the accepted effective
/// incidence, including twist and induction exactly once.
pub fn section_quarter_chord_moment(alpha_rad: f64, camber: f64) -> f64 {
    let (weight, regime) = separated_weight(alpha_rad);
    let attached = -core::f64::consts::PI * camber;
    if regime == StripRegime::Attached {
        return attached;
    }
    let normal = fs_airfoil::FLAT_PLATE_CD90 * det::sin(alpha_rad);
    let cp_offset = 0.25 * (1.0 - det::cos(alpha_rad));
    let separated = -normal * cp_offset;
    if regime == StripRegime::Separated {
        separated
    } else {
        attached * (1.0 - weight) + separated * weight
    }
}
