//! How the conductivity of a one-cell slab follows the temperatures of its two faces.
//!
//! In one dimension and at rest the heat through a slab is exactly `A / L` times the integral of
//! `k(T)` from the colder to the warmer face, which is `(A / L) * mean k * (T_a - T_b)`. A card
//! over the local temperature (`temperature` or `T`) gives that mean. A card over the mean
//! temperature of the two faces it was measured between (`mean-temperature`) already holds means;
//! it is read at the mean of the two faces and never integrated.
//!
//! The line itself, and what is held where a card has none, is [`super::card_line`]'s.

use std::sync::Arc;

use super::card_line::{self, CardLine, LOCAL_TEMPERATURE};
use super::{LoweringError, PartLoweringContext, ProvenanceRecorder, THERMAL_CONDUCTIVITY_DIMS};
use crate::elements::{ConductanceLaw, ConductanceMatrix, ElementError, InterfacePoint};

/// Which temperature a card files its conductivity under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reading {
    /// The temperature where the heat passes.
    Local,
    /// The mean of the two faces between which it was measured.
    OfTheMean,
}

const AXES: [&str; 4] = [
    LOCAL_TEMPERATURE[0],
    LOCAL_TEMPERATURE[1],
    "mean-temperature",
    "mean_temperature",
];

/// The conductivity of a slab between two temperatures, from one claim of one card.
#[derive(Debug)]
pub(super) struct CardSlab {
    reading: Reading,
    /// Conductivity [W/(m K)] over temperature.
    line: CardLine,
}

impl CardSlab {
    /// The temperature the card was asked at, inside the range it covers [K].
    pub(super) fn reference_kelvin(&self) -> f64 {
        self.line.reference.0
    }

    /// The slab whose conductance is `reference_w_k` where the card has its reference value.
    pub(super) fn element(self, reference_w_k: f64) -> Result<ConductanceMatrix, ElementError> {
        let face = [(0, 1.0), (0, 0.0), (0, 0.0)];
        let slab = InterfacePoint {
            a: face,
            b: face,
            conductance_w_k: reference_w_k,
        };
        Ok(ConductanceMatrix::new(1, 1, vec![slab])?.following(Arc::new(self)))
    }

    /// Conductivity and its slope at a temperature the card covers: to the right of a point of
    /// the card, and to the left of its last.
    fn at(&self, kelvin: f64) -> (f64, f64) {
        let knots = &self.line.knots;
        let upper = knots.partition_point(|&(t, _)| t <= kelvin);
        self.on_line(upper.clamp(1, knots.len() - 1), kelvin)
    }

    /// Evaluate from the nearer end so a steep drop preserves both knots.
    fn on_line(&self, upper: usize, kelvin: f64) -> (f64, f64) {
        let ((t0, k0), (t1, k1)) = (self.line.knots[upper - 1], self.line.knots[upper]);
        let slope = (k1 - k0) / (t1 - t0);
        let (t, k) = if kelvin - t0 <= t1 - kelvin {
            (t0, k0)
        } else {
            (t1, k1)
        };
        (k + slope * (kelvin - t), slope)
    }

    /// Mean of `k` from face `b` to face `a`, and its partials with respect to `T_a` and `T_b`.
    ///
    /// With `T(s) = T_b + s (T_a - T_b)` the mean is the integral of `k(T(s))` over `s` from 0 to
    /// 1, and the partials are those of `k' s` and `k' (1 - s)`. No difference of two integrals
    /// is divided by `T_a - T_b`, so nearly equal faces lose nothing.
    fn mean(&self, a: f64, b: f64) -> (f64, [f64; 2]) {
        let across = a - b;
        if across == 0.0 {
            let (value, slope) = self.at(a);
            return (value, [0.5 * slope; 2]);
        }
        let (low, high) = (a.min(b), a.max(b));
        let knots = &self.line.knots;
        let last = knots.len() - 1;
        let first_line = knots.partition_point(|&(t, _)| t <= low);
        let last_line = knots.partition_point(|&(t, _)| t < high);
        let (mut mean, mut by) = (0.0, [0.0; 2]);
        for upper in first_line.clamp(1, last)..=last_line.clamp(1, last) {
            let start = knots[upper - 1].0.max(low);
            let end = knots[upper].0.min(high);
            let (left, slope) = self.on_line(upper, start);
            let (right, _) = self.on_line(upper, end);
            let width = (end - start) / across.abs();
            let share =
                |face: f64| (start - face).abs().midpoint((end - face).abs()) / across.abs();
            mean += width * left.midpoint(right);
            by[0] += width * slope * share(b);
            by[1] += width * slope * share(a);
        }
        (mean, by)
    }

    /// Both faces, or their mean, stay inside the temperatures the card covers.
    fn admits(&self, a: f64, b: f64) -> Result<(), String> {
        let (first, last) = self.line.covers();
        let inside = |t: f64| (first..=last).contains(&t);
        match self.reading {
            Reading::Local if !(inside(a) && inside(b)) => Err(format!(
                "the card has the conductivity from {first} K to {last} K, and the faces of the slab are at {a} K and {b} K"
            )),
            Reading::OfTheMean if !inside(0.5 * a + 0.5 * b) => Err(format!(
                "the card has the conductivity for mean temperatures from {first} K to {last} K, and the mean of the faces at {a} K and {b} K is {} K",
                0.5 * a + 0.5 * b
            )),
            _ => Ok(()),
        }
    }
}

impl ConductanceLaw for CardSlab {
    fn factor(&self, a: f64, b: f64) -> Result<(f64, [f64; 2]), String> {
        self.admits(a, b)?;
        let (value, by) = match self.reading {
            Reading::Local => self.mean(a, b),
            Reading::OfTheMean => {
                let (value, slope) = self.at(0.5 * a + 0.5 * b);
                (value, [0.5 * slope; 2])
            }
        };
        let reference = self.line.reference.1;
        Ok((value / reference, by.map(|partial| partial / reference)))
    }

    fn rate_partials(&self, a: f64, b: f64) -> Option<[f64; 2]> {
        // An integral changes with its limit by the value there.
        let reference = self.line.reference.1;
        (self.reading == Reading::Local)
            .then(|| [self.at(a).0 / reference, -self.at(b).0 / reference])
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            u64::from_le_bytes(*b"slabcrv1"),
            u64::from(self.reading == Reading::OfTheMean),
        ]);
        for hash in [self.line.card, self.line.receipt] {
            for word in hash.as_bytes().as_chunks::<8>().0 {
                words.push(u64::from_le_bytes(*word));
            }
        }
    }
}

/// The conductivity [W/(m K)] the slab's card has at the declared query point, recorded in `rec`,
/// and how it follows the faces. `None` where the card says nothing about other temperatures.
pub(super) fn conductivity(
    ctx: &PartLoweringContext<'_>,
    rec: &mut ProvenanceRecorder,
    property: &str,
) -> Result<(f64, Option<CardSlab>, fs_matdb::ClaimId), LoweringError> {
    let read = card_line::read(ctx, property, THERMAL_CONDUCTIVITY_DIMS, &AXES)?;
    let parameter = if read.line.is_some() {
        "thermal_conductivity.reference"
    } else {
        "thermal_conductivity"
    };
    rec.record_matdb_claim(parameter, &read.sample, read.card, &read.receipt);
    let law = read.line.map(|line| CardSlab {
        reading: if LOCAL_TEMPERATURE.contains(&line.axis) {
            Reading::Local
        } else {
            Reading::OfTheMean
        },
        line,
    });
    Ok((read.sample.value, law, read.receipt.selected))
}

#[cfg(test)]
mod tests {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_blake3::ContentHash;
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::component::conformance::{Case, check_port_tangent};

    use super::*;

    /// Not a material: 150 W/(m K) falls to 50 and rises again, with a bend at 400 and at 700 K.
    fn slab(reading: Reading) -> CardSlab {
        CardSlab {
            reading,
            line: CardLine {
                card: ContentHash([1; 32]),
                receipt: ContentHash([2; 32]),
                axis: "T",
                knots: vec![(200.0, 150.0), (400.0, 90.0), (700.0, 50.0), (900.0, 70.0)],
                reference: (300.0, 120.0),
            },
        }
    }

    fn close(actual: f64, expected: f64, share: f64) {
        assert!(
            (actual - expected).abs() <= share * expected.abs(),
            "{actual:e} is not {expected:e}"
        );
    }

    /// Area under the straight lines from 200 K to `t`, by hand.
    fn area(t: f64) -> f64 {
        let piece = |from: f64, at: f64, slope: f64, to: f64| {
            let across = (t.min(to) - from).max(0.0);
            across * (at + 0.5 * slope * across)
        };
        piece(200.0, 150.0, -0.3, 400.0)
            + piece(400.0, 90.0, -40.0 / 300.0, 700.0)
            + piece(700.0, 50.0, 0.1, 900.0)
    }

    #[test]
    fn heat_is_the_area_under_the_card_s_lines_in_both_directions() {
        let law = slab(Reading::Local);
        for (a, b) in [
            (900.0, 200.0),
            (650.0, 250.0),
            (420.0, 405.0),
            (310.0, 300.0),
            (400.0, 700.0),
        ] {
            for (a, b) in [(a, b), (b, a)] {
                let (factor, _) = law.factor(a, b).unwrap();
                close(factor * 120.0 * (a - b), area(a) - area(b), 1.0e-13);
            }
        }
        let mut steep = slab(Reading::Local);
        steep.line.knots = vec![(300.0, 1e18), (301.0, 1.0)];
        assert_eq!(steep.at(301.0).0, 1.0);
        assert_eq!(steep.mean(301.0, 301.0).0, 1.0);
        // One conductivity, the one at the declared 300 K, would give 84 kW/m where 57 kW/m pass.
        close(area(900.0) - area(200.0), 57.0e3, 1.0e-12);
    }

    #[test]
    fn nearly_equal_faces_have_the_value_and_half_the_slope_there() {
        let law = slab(Reading::Local);
        for apart in [0.0, 1.0e-12, 1.0e-6] {
            let (factor, by) = law.factor(500.0 + apart, 500.0).unwrap();
            let slope = -40.0 / 300.0;
            close(factor * 120.0, 90.0 + 100.0 * slope, 1.0e-7);
            for partial in by {
                close(partial * 120.0, 0.5 * slope, 1.0e-12);
            }
        }
    }

    #[test]
    fn a_card_of_mean_temperatures_is_read_at_the_mean_and_not_integrated() {
        let law = slab(Reading::OfTheMean);
        let (factor, _) = law.factor(600.0, 400.0).unwrap();
        close(factor * 120.0, 90.0 - 100.0 * 40.0 / 300.0, 1.0e-14);
        // The faces may lie outside when their mean does not.
        assert!(law.factor(1000.0, 780.0).is_ok());
        let refused = law.factor(1000.0, 850.0).unwrap_err();
        assert!(
            refused.contains("from 200 K to 900 K")
                && refused.contains("1000 K and 850 K is 925 K"),
            "{refused}"
        );
    }

    #[test]
    fn a_face_beyond_the_card_is_refused_with_the_range() {
        let law = slab(Reading::Local);
        for (a, b) in [(900.5, 300.0), (300.0, 199.0), (900.5, 900.5)] {
            let refused = law.factor(a, b).unwrap_err();
            assert!(
                refused.contains("from 200 K to 900 K") && refused.contains(&format!("{a} K")),
                "{refused}"
            );
        }
        assert!(law.factor(900.0, 200.0).is_ok());
    }

    #[test]
    fn the_tangent_agrees_with_differences() {
        let gate = CancelGate::new_clock_free();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let key = StreamKey {
                seed: 7,
                kernel_id: 53,
                tile: 0,
                iteration: 0,
            };
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            for reading in [Reading::Local, Reading::OfTheMean] {
                let element = slab(reading).element(1.2).unwrap();
                for faces in [[850.0, 250.0], [250.0, 850.0], [520.0, 519.0]] {
                    let case = Case {
                        state: &(),
                        stale: &(),
                        dt_s: 0.1,
                        inputs: &faces,
                    };
                    check_port_tangent(&element, &case, 1.0e-6, 1.0e-6, &cx).unwrap();
                }
            }
        });
    }
}
