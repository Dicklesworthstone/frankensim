//! A conductivity that varies with temperature, made constant by the Kirchhoff
//! transform.
//!
//! Isotropic k(T) > 0 in the whole body, an anchor temperature A, k* = k(A) and
//!   K(T) = A + (1/k*) int_A^T k(s) ds,    d(T) = K(T) - T,    theta = K(T).
//! Then k* grad theta = k(T) grad T: theta conducts with the constant k*, takes
//! in the same heat, and where a film h cools the surface towards r,
//!   -k* dtheta/dn = h (T - r) = h (theta - r - d(T)).
//! So theta solves a LINEAR problem in which only the surroundings, r + d(T),
//! are not known exactly. Let theta0 solve it with r itself. That problem is
//! monotone in r, and raising every r by s > 0 raises theta0 by at most s. With
//! D- <= 0 <= D+ enclosing d over the temperatures of the cooled faces,
//!   theta0 + D- <= theta <= theta0 + D+.
//! A prescribed temperature is taken as A, and K(A) = A keeps its value.
//!
//! Those faces are nowhere colder than the coldest surroundings c, and must be
//! shown to stay below some M. Let U be the upper limit of theta0, D+ the
//! greatest d on [c, M] and F = K^-1(U + D+). If F <= M, then T <= F: hold d
//! constant below c and above M. theta - d(theta) still increases, so that
//! problem has one solution. By the same argument it lies between K(c) and
//! K(F) <= K(M), where d was not touched; it is the solution as posed.
use super::*;
use crate::{ConductivityTable, ScalarField, ThermalBc};
use fs_verify::interval::{Iv, down, up};

const LEAVES: &str = "the proven temperature range leaves the material data";

/// How the transform entered a range for a conductivity that varies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VaryingConductivity {
    /// Temperature whose conductivity the linear problem has, K.
    pub anchor: f64,
    /// That conductivity, W/(m K).
    pub conductivity: f64,
    /// Encloses `K(T) - T` over every temperature the body can have, K.
    pub shift: [f64; 2],
}

/// The one law of the whole body if its conductivity varies with temperature.
/// `None`: every conductivity is constant.
pub(super) fn shared_law<'a>(
    cx: &Cx<'_>,
    problem: &ConductionProblem<'a>,
) -> Result<Option<&'a ConductivityTable>> {
    let mut models = BTreeMap::<MaterialId, &ConductivityModel>::new();
    match problem.element_materials {
        None => {
            models.insert(MaterialId(0), problem.material);
        }
        Some(assigned) => {
            assigned.validate_for(problem.mesh)?;
            for (e, &id) in assigned.of_element().iter().enumerate() {
                poll(cx)?;
                if let std::collections::btree_map::Entry::Vacant(entry) = models.entry(id) {
                    entry.insert(assigned.model_for(e)?);
                }
            }
        }
    }
    if !models.values().any(|m| m.is_temperature_dependent()) {
        return Ok(None);
    }
    let mut law: Option<&ConductivityTable> = None;
    for model in models.values() {
        let table = model.isotropic_table().ok_or_else(|| {
            unsupported("a direction-dependent conductivity that varies with temperature")
        })?;
        if law.is_some_and(|first| first.knots() != table.knots()) {
            return Err(unsupported(
                "a conductivity that varies with temperature beside another material",
            ));
        }
        law = law.or(Some(table));
    }
    Ok(law)
}

/// The range for a body of one material with a varying conductivity.
pub(super) fn bound(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    table: &ConductivityTable,
    temperature: &[f64],
    config: PeakConfig,
) -> std::result::Result<PeakTemperature, PeakError<ConductionBoundError>> {
    let span = table.span();
    let TemperatureSpan::Sampled { low, high } = span else {
        return Err(TetError::Invalid("a varying conductivity without a temperature range").into());
    };
    let anchor = anchor(&problem, temperature).map_err(refuse)?;
    let law = Transform::new(table, anchor).ok_or(TetError::Unsupported(LEAVES))?;
    let material =
        ConductivityModel::isotropic_declared(law.conductivity).map_err(|e| refuse(e.into()))?;
    let linear = ConductionProblem {
        material: &material,
        element_materials: None,
        ..problem
    };
    // Any field with the prescribed temperatures will do; this one is close.
    let candidate: Vec<f64> = temperature
        .iter()
        .map(|&t| {
            let shift = law.shift(t);
            t + 0.5 * (shift.lo + shift.hi)
        })
        .collect();
    let mut limit = linear_limit(cx, linear, &[], &candidate, config)?;
    let coldest = down(limit.coldest + config.surroundings_error[0]);
    if coldest < low {
        return Err(TetError::Unsupported(LEAVES).into());
    }
    let linear = [
        down(limit.lower + config.surroundings_error[0]),
        up(limit.upper + config.surroundings_error[1]),
    ];
    let (shift, [lower, upper]) = law
        .settle(linear, coldest, high)
        .map_err(TetError::Unsupported)?;
    (limit.lower, limit.upper, limit.coldest) = (lower, upper, coldest);
    limit.candidate_max = temperature
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(PeakTemperature {
        limit,
        material_temperature_span: span,
        varying: Some(VaryingConductivity {
            anchor,
            conductivity: law.conductivity,
            shift,
        }),
    })
}

/// A prescribed temperature must keep its value. Otherwise the middle between
/// the coldest surroundings and the hottest node keeps the shift small.
fn anchor(problem: &ConductionProblem<'_>, temperature: &[f64]) -> Result<f64> {
    let mut prescribed = None;
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for condition in problem.boundary.conditions() {
        match condition {
            ThermalBc::Dirichlet {
                temperature: ScalarField::Uniform(t),
            } if prescribed.is_none_or(|first| first == *t) => prescribed = Some(*t),
            ThermalBc::Dirichlet { .. } => {
                return Err(unsupported(
                    "different prescribed temperatures with a conductivity that varies with temperature",
                ));
            }
            ThermalBc::Robin {
                t_ref: ScalarField::Uniform(t),
                ..
            } => low = low.min(*t),
            _ => {}
        }
    }
    for &t in temperature {
        (low, high) = (low.min(t), high.max(t));
    }
    Ok(prescribed.unwrap_or(0.5 * low + 0.5 * high))
}

/// `K` of a piecewise-linear law, with outward rounding.
struct Transform<'a> {
    knots: &'a [(f64, f64)],
    anchor: f64,
    conductivity: f64,
}

impl<'a> Transform<'a> {
    fn new(table: &'a ConductivityTable, anchor: f64) -> Option<Self> {
        Some(Self {
            knots: table.knots(),
            anchor,
            conductivity: table.eval(anchor).ok()?,
        })
    }

    /// `k(t)` on the piece between two neighboring knots.
    fn value([(x0, y0), (x1, y1)]: [(f64, f64); 2], t: f64) -> Iv {
        if t == x0 {
            return Iv::point(y0);
        }
        let share = Iv::point(t)
            .sub(Iv::point(x0))
            .div_pos(Iv::point(x1).sub(Iv::point(x0)));
        Iv::point(y0).add(share.mul(Iv::point(y1).sub(Iv::point(y0))))
    }

    /// `d(t) = K(t) - t`; exactly zero at the anchor.
    fn shift(&self, t: f64) -> Iv {
        let (from, to) = (t.min(self.anchor), t.max(self.anchor));
        let k = Iv::point(self.conductivity);
        let mut sum = Iv::zero();
        for piece in self.knots.windows(2) {
            let piece = [piece[0], piece[1]];
            let (a, b) = (from.max(piece[0].0), to.min(piece[1].0));
            if a < b {
                let mean = Self::value(piece, a)
                    .add(Self::value(piece, b))
                    .scale_pos(0.5);
                sum = sum.add(Iv::point(b).sub(Iv::point(a)).mul(mean.sub(k)));
            }
        }
        if t == self.anchor {
            Iv::zero()
        } else if t < self.anchor {
            Iv::zero().sub(sum).div_pos(k)
        } else {
            sum.div_pos(k)
        }
    }

    /// `D- <= 0 <= D+` enclosing `d` on `[low, high]`. On one piece d is a
    /// parabola, which leaves its chord by at most |d''| gap^2 / 8.
    fn shifts(&self, low: f64, high: f64) -> [f64; 2] {
        let parts = (256 / self.knots.len()).max(1);
        let (mut least, mut most) = (0.0_f64, 0.0_f64);
        for piece in self.knots.windows(2) {
            let ((x0, y0), (x1, y1)) = (piece[0], piece[1]);
            let (a, b) = (low.max(x0), high.min(x1));
            if a > b {
                continue;
            }
            let bend = Iv::point((y1 - y0).abs())
                .scale_pos(1.0 + 1e-12)
                .div_pos(Iv::point(x1).sub(Iv::point(x0)))
                .div_pos(Iv::point(self.conductivity));
            let mut last = (a, self.shift(a));
            for i in 1..=parts {
                let t = if i == parts {
                    b
                } else {
                    (a + (b - a) * (i as f64 / parts as f64)).clamp(last.0, b)
                };
                let gap = Iv::point(t).sub(Iv::point(last.0));
                let rest = up(bend.mul(gap.sq()).hi / 8.0);
                let shift = self.shift(t);
                least = least.min(down(shift.lo.min(last.1.lo) - rest));
                most = most.max(up(shift.hi.max(last.1.hi) + rest));
                last = (t, shift);
            }
        }
        [least, most]
    }

    /// A temperature in `[low, high]` that is certainly not below `K^-1(theta)`.
    fn at_least(&self, theta: f64, low: f64, high: f64) -> Option<f64> {
        let reached = |t: f64| Iv::point(t).add(self.shift(t)).lo >= theta;
        if !reached(high) {
            return None;
        }
        let (mut below, mut above) = (low, high);
        for _ in 0..80 {
            let middle = 0.5 * below + 0.5 * above;
            if reached(middle) {
                above = middle;
            } else {
                below = middle;
            }
        }
        Some(above)
    }

    /// A temperature in `[low, high]` that is certainly not above `K^-1(theta)`,
    /// or `low`, which the body is known to exceed.
    fn at_most(&self, theta: f64, low: f64, high: f64) -> f64 {
        let (mut below, mut above) = (low, high);
        for _ in 0..80 {
            let middle = 0.5 * below + 0.5 * above;
            if Iv::point(middle).add(self.shift(middle)).hi <= theta {
                below = middle;
            } else {
                above = middle;
            }
        }
        below
    }

    /// `D-, D+` and the range of the hottest temperature, from the range
    /// `linear` of the hottest theta0. `top` plays the part of M above.
    fn settle(
        &self,
        linear: [f64; 2],
        coldest: f64,
        high: f64,
    ) -> std::result::Result<([f64; 2], [f64; 2]), &'static str> {
        let mut top = self.at_least(linear[1], coldest, high).ok_or(LEAVES)?;
        for _ in 0..40 {
            let shift = self.shifts(coldest, top);
            let upper = self
                .at_least(up(linear[1] + shift[1]), coldest, high)
                .ok_or(LEAVES)?;
            if upper <= top {
                let lower = self.at_most(down(linear[0] + shift[0]), coldest, high);
                return Ok((shift, [lower, upper]));
            }
            // A little more than was needed, so that the next round settles.
            top = (upper + 0.01 * (upper - coldest)).min(high);
        }
        Err("a conductivity that varies too strongly with temperature")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slab heated over one whole side and cooled over the other: the surface
    /// is at r + g/h, and the integral of k across the slab is g times its depth.
    #[test]
    fn g1_the_hot_side_of_a_slab_lies_in_the_range_and_would_not_without_the_shift() {
        let (air, film, flux) = (300.0, 500.0, 2e4);
        // The last number: how much of the rise the range may take, at most.
        for (depth, curve, share) in [
            (0.006, vec![(250.0, 10.0), (500.0, 25.0)], 0.03),
            (0.006, vec![(250.0, 25.0), (500.0, 10.0)], 0.03),
            (
                0.02,
                vec![(250.0, 12.0), (330.0, 20.0), (360.0, 14.0), (500.0, 30.0)],
                0.16,
            ),
        ] {
            let table = ConductivityTable::declared_curve(curve).unwrap();
            let surface = air + flux / film;
            // The hot side by small steps in depth, k at the middle of each.
            let steps = 200_000;
            let step = flux * depth / f64::from(steps);
            let hot = (0..steps).fold(surface, |t, _| {
                let middle = t + 0.5 * step / table.eval(t).unwrap();
                t + step / table.eval(middle).unwrap()
            });
            let law = Transform::new(&table, 0.5 * (air + hot)).unwrap();
            let linear = surface + flux * depth / law.conductivity;
            let (shift, [lower, upper]) = law.settle([linear, linear], air, 500.0).unwrap();
            assert!(shift[0] <= 0.0 && shift[1] >= 0.0, "{shift:?}");
            assert!(
                lower <= hot + 1e-6 && hot <= upper + 1e-6,
                "{lower} {hot} {upper}"
            );
            assert!(upper - lower < share * (hot - air), "{lower} {hot} {upper}");
            // The linear answer carried back alone misses the hot side.
            let alone = law.at_least(linear, air, 500.0).unwrap();
            assert!((alone - hot).abs() > 0.1, "{alone} {hot}");
        }
    }

    #[test]
    fn g0_the_transform_encloses_its_law_and_refuses_what_it_cannot_hold() {
        let table =
            ConductivityTable::declared_curve(vec![(280.0, 150.0), (320.0, 170.0), (400.0, 160.0)])
                .unwrap();
        let law = Transform::new(&table, 310.0).unwrap();
        assert_eq!(law.conductivity, 165.0);
        assert_eq!(law.shift(310.0), Iv::zero());
        // By hand: int_310^350 k = 10 * 167.5 + 30 * 168.125.
        let by_hand = (10.0 * 167.5 + 30.0 * 168.125) / 165.0 - 40.0;
        let shift = law.shift(350.0);
        assert!(
            shift.lo <= by_hand && by_hand <= shift.hi,
            "{shift:?} {by_hand}"
        );
        assert!(shift.hi - shift.lo < 1e-9);
        let [least, most] = law.shifts(290.0, 390.0);
        for i in 0..=1000 {
            let shift = law.shift(290.0 + 0.1 * f64::from(i));
            assert!(least <= shift.lo && shift.hi <= most);
        }
        let theta = 350.0 + by_hand;
        assert!((law.at_least(theta, 290.0, 400.0).unwrap() - 350.0).abs() < 1e-9);
        assert!((law.at_most(theta, 290.0, 400.0) - 350.0).abs() < 1e-9);
        // Beyond the data there is no answer, above or at the anchor.
        assert_eq!(law.settle([390.0, 410.0], 290.0, 400.0), Err(LEAVES));
        assert!(Transform::new(&table, 279.0).is_none());
        assert!(Transform::new(&table, f64::NAN).is_none());
    }
}
