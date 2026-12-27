//! Bending modes of a standing column that carries its own weight, in SI units.
//!
//! The column is an Euler-Bernoulli cantilever clamped at its foot, with any
//! bending stiffness and any mass per length along it: a tree stem with its
//! crown, a mast, a stack. Gravity on the mass above each section softens the
//! column, so a column too tall for its stiffness has no first mode and is
//! refused. Cubic Hermite elements with three Gauss points assemble the pencil
//! that [`crate::eigh_gen_dense`] solves.

use crate::eigh_gen_dense;
use core::fmt;

/// Most elements one column is split into.
pub const MAX_COLUMN_ELEMENTS: usize = 64;

/// A column standing on a clamped foot. Heights run from the foot, in metres.
pub struct StandingColumn<'a> {
    /// Height of the free tip above the foot [m].
    pub length_m: f64,
    /// Bending stiffness `E I` at a height [N m^2].
    pub bending_stiffness_n_m2: &'a dyn Fn(f64) -> f64,
    /// Everything that moves with the column, per metre of height [kg/m].
    pub mass_per_length_kg_m: &'a dyn Fn(f64) -> f64,
    /// Downward acceleration that the column's mass weighs under [m/s^2].
    /// Zero leaves the softening by self-weight out.
    pub gravity_m_s2: f64,
}

/// One way the column bends, scaled so that its tip moves by one.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnMode {
    /// Natural angular frequency [rad/s].
    pub angular_frequency_rad_s: f64,
    /// Mass that has the mode's kinetic energy when it moves with the tip [kg].
    pub tip_mass_kg: f64,
    /// Displacement and element-scaled slope at each node, foot first.
    nodes: Vec<[f64; 2]>,
}

impl ColumnMode {
    /// Displacement at a share of the height, `0` at the foot and `1` at the
    /// tip, from the element's own cubic.
    #[must_use]
    pub fn displacement(&self, share: f64) -> f64 {
        let parts = self.nodes.len() - 1;
        let at = share.clamp(0.0, 1.0) * parts as f64;
        let e = (at as usize).min(parts - 1);
        let [a, b, c, d] = shape(at - e as f64);
        let ([y0, s0], [y1, s1]) = (self.nodes[e], self.nodes[e + 1]);
        a * y0 + b * s0 + c * y1 + d * s1
    }
}

/// Why a column has no modes to give.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandingColumnError {
    /// Length, element count, mode count or gravity is out of range.
    InvalidShape(&'static str),
    /// Stiffness or mass is not positive and finite somewhere along the column.
    InvalidSection(&'static str),
    /// The column buckles under its own weight.
    Buckles,
    /// The eigen-solver refused the assembled pencil.
    Unsolved,
}

impl fmt::Display for StandingColumnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape(what) | Self::InvalidSection(what) => {
                write!(f, "standing column refused: {what}")
            }
            Self::Buckles => f.write_str("the column buckles under its own weight"),
            Self::Unsolved => f.write_str("the column's bending modes could not be solved"),
        }
    }
}

impl std::error::Error for StandingColumnError {}

fn shape(s: f64) -> [f64; 4] {
    let (s2, s3) = (s * s, s * s * s);
    [
        1.0 - 3.0 * s2 + 2.0 * s3,
        s - 2.0 * s2 + s3,
        3.0 * s2 - 2.0 * s3,
        s3 - s2,
    ]
}

/// The first derivative of `shape` along an element of length `l`.
fn shape_slope(s: f64, l: f64) -> [f64; 4] {
    [
        (-6.0 * s + 6.0 * s * s) / l,
        (1.0 - 4.0 * s + 3.0 * s * s) / l,
        (6.0 * s - 6.0 * s * s) / l,
        (3.0 * s * s - 2.0 * s) / l,
    ]
}

/// The second derivative of `shape` along an element of length `l`.
fn shape_bend(s: f64, l: f64) -> [f64; 4] {
    let l2 = l * l;
    [
        (-6.0 + 12.0 * s) / l2,
        (-4.0 + 6.0 * s) / l2,
        (6.0 - 12.0 * s) / l2,
        (6.0 * s - 2.0) / l2,
    ]
}

/// The first `count` bending modes, slowest first, from `elements` cubic elements.
///
/// # Errors
/// [`StandingColumnError`] for an inadmissible column, or one that cannot
/// stand up under its own weight.
pub fn standing_column_modes(
    column: &StandingColumn<'_>,
    elements: usize,
    count: usize,
) -> Result<Vec<ColumnMode>, StandingColumnError> {
    use StandingColumnError::{Buckles, InvalidSection, InvalidShape, Unsolved};
    if !column.length_m.is_finite() || column.length_m <= 0.0 {
        return Err(InvalidShape("its length must be positive"));
    }
    if elements == 0 || elements > MAX_COLUMN_ELEMENTS {
        return Err(InvalidShape("it takes between 1 and 64 elements"));
    }
    if count == 0 || count > 2 * elements {
        return Err(InvalidShape("each element carries two modes"));
    }
    if !column.gravity_m_s2.is_finite() || column.gravity_m_s2 < 0.0 {
        return Err(InvalidShape("gravity must be non-negative"));
    }
    let n = 2 * elements;
    let l = column.length_m / elements as f64;
    let root = (0.6f64).sqrt();
    let gauss = [
        (0.5 * (1.0 - root), 5.0 / 18.0),
        (0.5, 8.0 / 18.0),
        (0.5 * (1.0 + root), 5.0 / 18.0),
    ];
    let mass_at = |z: f64| {
        let mass = (column.mass_per_length_kg_m)(z);
        if mass.is_finite() && mass > 0.0 {
            Ok(mass)
        } else {
            Err(InvalidSection("mass per length must be positive"))
        }
    };
    // Mass standing above the top of each element.
    let mut above = vec![0.0; elements + 1];
    for e in (0..elements).rev() {
        let mut own = 0.0;
        for (s, w) in gauss {
            own += w * l * mass_at((e as f64 + s) * l)?;
        }
        above[e] = above[e + 1] + own;
    }
    let (mut k, mut m) = (vec![0.0; n * n], vec![0.0; n * n]);
    for e in 0..elements {
        for (s, w) in gauss {
            let z = (e as f64 + s) * l;
            let bend = (column.bending_stiffness_n_m2)(z);
            if !bend.is_finite() || bend <= 0.0 {
                return Err(InvalidSection("bending stiffness must be positive"));
            }
            let mass = mass_at(z)?;
            // What is left of this element above the point, by its own Gauss rule.
            let mut rest = 0.0;
            for (t, v) in gauss {
                rest += v * (1.0 - s) * l * mass_at(z + t * (1.0 - s) * l)?;
            }
            let push = column.gravity_m_s2 * (above[e + 1] + rest);
            // Slopes are carried times the element length, so every unknown is a length.
            let (y, dy, ddy) = (shape(s), shape_slope(s, l), shape_bend(s, l));
            for i in 0..4 {
                for j in 0..4 {
                    // The foot neither moves nor turns, so its two unknowns drop out.
                    let (Some(r), Some(c)) =
                        ((2 * e + i).checked_sub(2), (2 * e + j).checked_sub(2))
                    else {
                        continue;
                    };
                    k[r * n + c] += w * l * (bend * ddy[i] * ddy[j] - push * dy[i] * dy[j]);
                    m[r * n + c] += w * l * mass * y[i] * y[j];
                }
            }
        }
    }
    // Assembly order leaves the two halves of the pencil a rounding apart.
    for r in 0..n {
        for c in 0..r {
            for a in [&mut k, &mut m] {
                let mean = 0.5 * (a[r * n + c] + a[c * n + r]);
                a[r * n + c] = mean;
                a[c * n + r] = mean;
            }
        }
    }
    let pairs = eigh_gen_dense(&k, &m, n).map_err(|_| Unsolved)?;
    let mut modes = Vec::with_capacity(count);
    for pair in pairs.iter().take(count) {
        if !(pair.lambda > 0.0) {
            return Err(Buckles);
        }
        let tip = pair.phi[n - 2];
        if !tip.is_finite() || tip == 0.0 {
            return Err(Unsolved);
        }
        let mut nodes = Vec::with_capacity(elements + 1);
        nodes.push([0.0, 0.0]);
        for e in 0..elements {
            nodes.push([pair.phi[2 * e] / tip, pair.phi[2 * e + 1] / tip]);
        }
        modes.push(ColumnMode {
            angular_frequency_rad_s: pair.lambda.sqrt(),
            tip_mass_kg: 1.0 / (tip * tip),
            nodes,
        });
    }
    Ok(modes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(length_m: f64, gravity_m_s2: f64) -> Result<Vec<ColumnMode>, StandingColumnError> {
        standing_column_modes(
            &StandingColumn {
                length_m,
                bending_stiffness_n_m2: &|_| 2.0e6,
                mass_per_length_kg_m: &|_| 30.0,
                gravity_m_s2,
            },
            8,
            2,
        )
    }

    /// A uniform cantilever has the textbook roots 1.8751 and 4.6941, and a
    /// quarter of its mass moves with the tip in the first mode.
    #[test]
    fn a_uniform_cantilever_has_its_textbook_modes() {
        let modes = uniform(12.0, 0.0).unwrap();
        for (mode, root) in modes.iter().zip([1.875_104_068_7_f64, 4.694_091_133]) {
            let exact = root * root * (2.0e6f64 / 30.0).sqrt() / 144.0;
            assert!((mode.angular_frequency_rad_s / exact - 1.0).abs() < 2.0e-4);
        }
        assert!((modes[0].tip_mass_kg / (30.0 * 12.0) - 0.25).abs() < 1.0e-4);
        assert!((modes[0].displacement(1.0) - 1.0).abs() < 1.0e-12);
        assert!((modes[0].displacement(0.5) - 0.339_5).abs() < 5.0e-4);
    }

    /// Kirchhoff's cone clamped at its base: `omega L^2 sqrt(m0 / EI0) = 8.719`.
    #[test]
    fn a_cone_has_kirchhoffs_frequency() {
        let length = 9.0;
        let radius = |z: f64| 1.0 - z / length;
        let modes = standing_column_modes(
            &StandingColumn {
                length_m: length,
                bending_stiffness_n_m2: &|z| 5.0e5 * radius(z).powi(4),
                mass_per_length_kg_m: &|z| 40.0 * radius(z).powi(2),
                gravity_m_s2: 0.0,
            },
            24,
            1,
        )
        .unwrap();
        let scaled = modes[0].angular_frequency_rad_s * length * length * (40.0f64 / 5.0e5).sqrt();
        println!("cone: {scaled:.4} against 8.719");
        assert!((scaled / 8.719 - 1.0).abs() < 2.0e-3);
    }

    /// Greenhill's tallest uniform column, `L^3 = 7.8373 EI / (m g)`: just
    /// below it the column stands and barely swings, just above it is refused.
    #[test]
    fn a_column_stops_standing_at_greenhills_height() {
        let tallest = (7.837_347_f64 * 2.0e6 / (30.0 * 9.81)).cbrt();
        let free = uniform(0.998 * tallest, 0.0).unwrap()[0].angular_frequency_rad_s;
        let slow = uniform(0.998 * tallest, 9.81).unwrap()[0].angular_frequency_rad_s;
        println!(
            "{:.2} m: {slow:.4} rad/s, {free:.4} without its weight",
            0.998 * tallest
        );
        assert!(slow < 0.1 * free);
        assert_eq!(
            uniform(1.002 * tallest, 9.81),
            Err(StandingColumnError::Buckles)
        );
    }

    #[test]
    fn columns_that_are_not_columns_are_refused() {
        assert!(uniform(0.0, 9.81).is_err());
        let hollow = StandingColumn {
            length_m: 5.0,
            bending_stiffness_n_m2: &|z| 4.0 - z,
            mass_per_length_kg_m: &|_| 1.0,
            gravity_m_s2: 0.0,
        };
        assert!(matches!(
            standing_column_modes(&hollow, 6, 1),
            Err(StandingColumnError::InvalidSection(_))
        ));
        assert!(standing_column_modes(&hollow, 0, 1).is_err());
    }
}
