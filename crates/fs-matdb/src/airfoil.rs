//! Canonical L1 property names and coherent-SI dimensions for cited airfoil
//! section polar cards (bead `frankensim-rc-1109-root-3gc12.11.20.1`).
//!
//! Data-only schema descriptors: no thin-airfoil evaluator, separated-flow
//! blending, or aerodynamic solver lives in `fs-matdb`. Coherent-SI dimension
//! order is `[m, kg, s, K, A, mol]`; plane angles are normalized to radians
//! (`Dims::NONE`).

#![deny(unsafe_code)]

use fs_qty::{Dims, QuantitySpec};

use crate::PropertyKey;

/// Dimension specification for one canonical airfoil section property.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirfoilPropertySpec {
    /// Canonical `PropertyKey` name stored in `.fsmcdpk` packs.
    pub name: &'static str,
    /// Required coherent-SI dimension exponents `[m, kg, s, K, A, mol]`.
    pub dims: Dims,
    /// Concise physical definition and unit note.
    pub description: &'static str,
}

/// Complete canonical schema of airfoil section geometry and polar properties
/// recognized by `fs-matdb` (`.11.20.1`).
pub const AIRFOIL_PROPERTY_SCHEMA: &[AirfoilPropertySpec] = &[
    AirfoilPropertySpec {
        name: "airfoil_max_camber_ratio",
        dims: Dims::NONE,
        description: "Maximum mean-line camber ratio m = f/c [1]",
    },
    AirfoilPropertySpec {
        name: "airfoil_max_camber_position",
        dims: Dims::NONE,
        description: "Chordwise location p = x_f/c of maximum camber (0 for symmetric) [1]",
    },
    AirfoilPropertySpec {
        name: "airfoil_thickness_ratio",
        dims: Dims::NONE,
        description: "Maximum thickness-to-chord ratio t/c [1]",
    },
    AirfoilPropertySpec {
        name: "airfoil_is_symmetric",
        dims: Dims::NONE,
        description: "Exact upper/lower profile symmetry flag (1 = odd cl/cm and even cd in alpha, 0 = cambered) [1]",
    },
    AirfoilPropertySpec {
        name: "section_lift_coefficient",
        dims: Dims::NONE,
        description: "Wind-axis 2-D section lift coefficient c_l(alpha; Re) [1]",
    },
    AirfoilPropertySpec {
        name: "section_profile_drag_coefficient",
        dims: Dims::NONE,
        description: "Wind-axis 2-D section profile drag coefficient c_d(alpha; Re) [1]",
    },
    AirfoilPropertySpec {
        name: "section_moment_coefficient_quarter_chord",
        dims: Dims::NONE,
        description: "Quarter-chord pitching moment coefficient c_{m,c/4}(alpha; Re), positive nose-up [1]",
    },
    AirfoilPropertySpec {
        name: "section_stall_angle_positive",
        dims: Dims::NONE,
        description: "Positive attached-regime upper limit (stall onset) alpha_stall_pos(Re) [rad]",
    },
    AirfoilPropertySpec {
        name: "section_stall_angle_negative",
        dims: Dims::NONE,
        description: "Negative attached-regime lower limit (stall onset) alpha_stall_neg(Re) [rad]",
    },
    AirfoilPropertySpec {
        name: "section_separated_angle_positive",
        dims: Dims::NONE,
        description: "Positive full-separation angle alpha_sep_pos(Re) [rad]",
    },
    AirfoilPropertySpec {
        name: "section_separated_angle_negative",
        dims: Dims::NONE,
        description: "Negative full-separation angle alpha_sep_neg(Re) [rad]",
    },
    AirfoilPropertySpec {
        name: "section_aerodynamic_center_x_over_c",
        dims: Dims::NONE,
        description: "Experimental aerodynamic-center chordwise coordinate x_{ac}/c(Re) [1]",
    },
];

/// Look up a canonical airfoil property specification by exact name.
#[must_use]
pub fn lookup_airfoil_property(name: &str) -> Option<&'static AirfoilPropertySpec> {
    AIRFOIL_PROPERTY_SCHEMA
        .iter()
        .find(|spec| spec.name == name)
}

/// Construct the canonical [`PropertyKey`] for a registered airfoil property name.
#[must_use]
pub fn airfoil_property_key(name: &str) -> Option<PropertyKey> {
    let spec = lookup_airfoil_property(name)?;
    Some(PropertyKey::with_quantity(
        spec.name,
        QuantitySpec::dimensional(spec.dims),
    ))
}

/// Validate that a [`PropertyKey`] matching a canonical airfoil property name
/// carries the exact required coherent-SI dimensions (and dimension-only form).
///
/// # Errors
/// Returns a static diagnostic if the property name is unregistered or carries
/// mismatched dimensions or an unexpected semantic descriptor.
pub fn validate_airfoil_property_key(key: &PropertyKey) -> Result<(), &'static str> {
    let Some(spec) = lookup_airfoil_property(key.name()) else {
        return Err("unregistered airfoil property name");
    };
    if key.dims() != spec.dims {
        return Err("airfoil property dimensions do not match fs-matdb schema");
    }
    if key.quantity().semantic_type().is_some() {
        return Err("airfoil property must use dimension-only coherent-SI quantity spec");
    }
    if key.hardness_test().is_some()
        || key.elastic_component().is_some()
        || key.strain_component().is_some()
        || key.stress_component().is_some()
    {
        return Err("airfoil property must not carry hardness or tensor component context");
    }
    Ok(())
}
