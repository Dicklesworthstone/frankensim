//! Bounds on the smallest achievable maximum deviation under a rigid alignment.
//!
//! [`register3`](crate::rigid3::register3) makes the sum of the squares small. Whether a part lies inside its tolerance
//! asks for something else: is there any alignment that leaves every point within it? For positive weights `w` and every
//! rigid alignment `A`
//!
//! ```text
//! max_i |q_i - A p_i|  >=  sqrt(sum_i w_i |q_i - A p_i|^2 / sum_i w_i)  >=  sqrt(sum_i w_i |q_i - A_w p_i|^2 / sum_i w_i)
//! ```
//!
//! where `A_w` is the best weighted fit, which the closed form of [`crate::rigid3`] gives as a global optimum. The right
//! side therefore limits the largest deviation of ALL alignments from below, and the largest deviation of `A_w` limits the
//! best one from above. C. L. Lawson's iteration (1961), which multiplies every weight by the deviation of its point,
//! searches for a tight bracket. Outward interval evaluation of the retained candidates
//! accounts for possible improvement over the computed rotation.

use crate::rigid3::{
    Fiducial3, Rigid3Error, Rigid3Registration, checkpoint, mat3_transpose, mat3_vec, norm3,
    register3_weighted, sub3,
};

use fs_ivl::Interval as I;

type Box3 = [I; 3];

fn dot(a: Box3, b: Box3) -> I {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Box3, b: Box3) -> Box3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(v: Box3) -> Box3 {
    let norm = dot(v, v).sqrt();
    v.map(|x| x / norm)
}

/// Bound the gain of any rotation around the weighted centroid. For axis u
/// and angle a, the change in squared error is
///   2 (1 - cos a) u' M u - 2 sin(a) u' v.
/// Since 2 (1 - cos a) >= sin²(a), completing the square bounds the gain
/// by |v|² / lambda_min(M). Sylvester's criterion establishes positivity and
/// the other two eigenvalues have product <= trace(M)² / 4.
fn gain(c: [Box3; 3], v: Box3) -> Option<I> {
    let diag = |i: usize, j: usize| c[i][i] + c[j][j];
    let off = |i: usize, j: usize| I::point(-0.5) * (c[i][j] + c[j][i]);
    let (a, b, d) = (diag(1, 2), diag(0, 2), diag(0, 1));
    let (x, y, z) = (off(0, 1), off(0, 2), off(1, 2));
    let minor = a * b - x * x;
    let det = minor * d + I::point(2.0) * x * y * z - a * z * z - b * y * y;
    if a.lo() <= 0.0 || minor.lo() <= 0.0 || det.lo() <= 0.0 {
        return None;
    }
    let trace = a + b + d;
    Some(dot(v, v) * trace * trace / (I::point(4.0) * det))
}

type Vec3 = [f64; 3];

/// Most weighted fits of one search.
pub const MAX_MINIMAX_STEPS: usize = 4096;
/// Visits to a point after which a search ends: a scan of a million points does not get 4096 passes.
const MOST_VISITS: usize = 5_000_000;
/// No weight falls below this share of an equal one, so that every point keeps a hold on the alignment. Where two points
/// decide, the others would otherwise leave the turn about their line undetermined.
const LEAST_WEIGHT: f64 = 1e-6;
/// Stop refining at the scale of numerical noise. Only the final enclosure decides fit.
const SEARCH_FLOOR: f64 = 1e-12;

/// What [`register3_minimax`] found. Lengths are in the unit of the points.
#[derive(Debug, Clone, PartialEq)]
pub struct Minimax3Registration {
    registration: Rigid3Registration,
    deviations: Vec<Vec3>,
    least_squares_largest: f64,
    at_least: f64,
    at_most: f64,
    steps: usize,
}

impl Minimax3Registration {
    /// The alignment, design to measured. Its `residual_rms` is the plain one, without weights.
    #[must_use]
    pub const fn registration(&self) -> &Rigid3Registration {
        &self.registration
    }

    /// Measured minus aligned design for every point, along the DESIGN's axes.
    #[must_use]
    pub fn deviations(&self) -> &[Vec3] {
        &self.deviations
    }

    /// The largest deviation that [`register3`](crate::rigid3::register3) leaves.
    #[must_use]
    pub const fn least_squares_largest(&self) -> f64 {
        self.least_squares_largest
    }

    /// No rigid alignment has a largest deviation below this.
    #[must_use]
    pub const fn at_least(&self) -> f64 {
        self.at_least
    }

    /// The largest deviation of [`Self::registration`], rounding included.
    #[must_use]
    pub const fn at_most(&self) -> f64 {
        self.at_most
    }

    /// Weighted fits made.
    #[must_use]
    pub const fn steps(&self) -> usize {
        self.steps
    }
}

/// Find the rigid alignment whose largest deviation is the smallest.
///
/// The search targets a relative gap and resolves finite thresholds in `decide`
/// when it can, subject to [`MAX_MINIMAX_STEPS`] and a point visit budget. The
/// verified interval can be wider than the search estimate. Use its endpoints
/// for the decision even if the search stops early.
///
/// # Errors
/// Refuses invalid coordinates, degenerate fits, nonfinite thresholds, an
/// invalid gap, arithmetic or allocation failure, and cancellation.
pub fn register3_minimax(
    fiducials: &[Fiducial3],
    relative_gap: f64,
    decide: &[f64],
    cx: &fs_exec::Cx<'_>,
) -> Result<Minimax3Registration, Rigid3Error> {
    if !relative_gap.is_finite() || relative_gap <= 0.0 {
        return Err(Rigid3Error::InvalidScalar {
            field: "relative_gap",
            requirement: "finite and positive",
        });
    }
    if decide.iter().any(|value| !value.is_finite()) {
        return Err(Rigid3Error::InvalidScalar {
            field: "decide",
            requirement: "finite decision thresholds",
        });
    }
    let count = fiducials.len();
    if count > crate::MAX_AS_BUILT_POINTS {
        return Err(Rigid3Error::TooManyPoints {
            have: count,
            max: crate::MAX_AS_BUILT_POINTS,
        });
    }
    checkpoint(cx, 0, "minimax.start")?;
    let mut weights: Vec<f64> = reserved(count)?;
    weights.resize(count, 1.0);
    let mut sizes: Vec<f64> = reserved(count)?;
    let mut witness: Vec<f64> = reserved(count)?;
    let most_steps = (MOST_VISITS / count.max(1)).clamp(16, MAX_MINIMAX_STEPS);

    let mut best: Option<(f64, Rigid3Registration)> = None;
    let (mut at_least, mut least_squares_largest, mut steps) = (0.0f64, 0.0, 0);
    while steps < most_steps {
        let fit = match register3_weighted(fiducials, &weights, cx) {
            Ok(fit) => fit,
            // Weights that the closed form cannot take end the search; the limits found so far stand.
            Err(error) if best.is_none() || matches!(error, Rigid3Error::Cancelled { .. }) => {
                return Err(error);
            }
            Err(_) => break,
        };
        steps += 1;
        let shift = norm3(fit.translation());
        let (mut squares, mut total, mut largest, mut reach) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        sizes.clear();
        for (index, fiducial) in fiducials.iter().enumerate() {
            checkpoint(cx, index, "minimax.deviations")?;
            let (design, measured) = (fiducial.design(), fiducial.measured().coords());
            let size = norm3(sub3(measured, fit.apply(design)?.coords()));
            squares = (weights[index] * size).mul_add(size, squares);
            total += weights[index];
            largest = largest.max(size);
            reach = reach.max(norm3(design.coords()) + norm3(measured) + shift);
            sizes.push(size);
        }
        let rounding = SEARCH_FLOOR * reach;
        let estimate = (squares / total).sqrt() - rounding;
        if steps == 1 || estimate > at_least {
            witness.clear();
            witness.extend_from_slice(&weights);
            at_least = estimate.max(0.0);
        }
        let mut at_most = largest + rounding;
        if !at_most.is_finite() || !at_least.is_finite() {
            return Err(Rigid3Error::ArithmeticOverflow {
                field: "largest deviation",
            });
        }
        if steps == 1 {
            least_squares_largest = largest;
        }
        match best {
            Some((held, _)) if held <= at_most => at_most = held,
            _ => best = Some((at_most, fit)),
        }

        let open = decide
            .iter()
            .any(|&limit| at_least <= limit && limit < at_most);
        let close = at_most - at_least <= relative_gap * at_most;
        // A part without any deviation has nothing left to tell apart but rounding.
        if (close && !open) || at_most <= 4.0 * rounding {
            break;
        }
        let mut sum = 0.0;
        for (index, (weight, size)) in weights.iter_mut().zip(&sizes).enumerate() {
            checkpoint(cx, index, "minimax.reweight")?;
            *weight *= size / largest;
            sum += *weight;
        }
        for (index, weight) in weights.iter_mut().enumerate() {
            checkpoint(cx, index, "minimax.normalize")?;
            *weight = (*weight / sum).max(LEAST_WEIGHT / count as f64);
        }
    }
    // The first fit either stands here or has returned its error.
    let (_, registration) = best.ok_or(Rigid3Error::UnobservableRotation)?;
    let (at_least, mut at_most) = bounds(fiducials, &witness, &registration, cx)?;

    let back = mat3_transpose(registration.rotation());
    let mut deviations: Vec<Vec3> = reserved(count)?;
    for (index, fiducial) in fiducials.iter().enumerate() {
        checkpoint(cx, index, "minimax.publish")?;
        let place = registration.apply(fiducial.design())?.coords();
        let deviation = mat3_vec(&back, sub3(fiducial.measured().coords(), place));
        at_most = at_most.max(norm3(deviation));
        deviations.push(deviation);
    }
    if !at_most.is_finite() || at_least > at_most {
        return Err(Rigid3Error::ArithmeticOverflow {
            field: "minimax bounds",
        });
    }
    checkpoint(cx, 0, "minimax.finish")?;
    Ok(Minimax3Registration {
        registration,
        deviations,
        least_squares_largest,
        at_least,
        at_most,
        steps,
    })
}

/// Validate the retained search result once. The upper end comes from an
/// actual rotation, and the lower end also covers a nonoptimal weighted fit.
fn bounds(
    fiducials: &[Fiducial3],
    weights: &[f64],
    fit: &Rigid3Registration,
    cx: &fs_exec::Cx<'_>,
) -> Result<(f64, f64), Rigid3Error> {
    // Rows of an exactly orthonormal, right-handed frame enclosed using
    // outward rounding. The stored f64 rotation need only approximate it.
    let r = fit.rotation();
    let a = unit(r[0].map(I::point));
    let c = unit(cross(a, r[1].map(I::point)));
    let rotation = [a, cross(c, a), c];
    let shift = fit.translation().map(I::point);
    let x0 = fiducials[0].design().coords().map(I::point);
    let y0 = fiducials[0].measured().coords().map(I::point);
    let zero = I::point(0.0);
    let (mut total, mut squares) = (zero, zero);
    let (mut sx, mut sy, mut se, mut v) = ([zero; 3], [zero; 3], [zero; 3], [zero; 3]);
    let mut cov = [[zero; 3]; 3];
    let mut upper = 0.0_f64;
    for (index, (point, weight)) in fiducials.iter().zip(weights).enumerate() {
        checkpoint(cx, index, "minimax.bounds")?;
        let p = point.design().coords().map(I::point);
        let q = point.measured().coords().map(I::point);
        let delta = std::array::from_fn(|i| p[i] - x0[i]);
        let x = rotation.map(|axis| dot(axis, delta));
        let y: Box3 = std::array::from_fn(|i| q[i] - y0[i]);
        let e: Box3 = std::array::from_fn(|i| q[i] - (dot(rotation[i], p) + shift[i]));
        let size2 = dot(e, e);
        upper = upper.max(size2.sqrt().hi());
        let w = I::point(*weight);
        total = total + w;
        squares = squares + w * size2;
        let torque = cross(x, e);
        for i in 0..3 {
            sx[i] = sx[i] + w * x[i];
            sy[i] = sy[i] + w * y[i];
            se[i] = se[i] + w * e[i];
            v[i] = v[i] + w * torque[i];
            for (entry, y) in cov[i].iter_mut().zip(y) {
                *entry = *entry + w * x[i] * y;
            }
        }
    }
    if !upper.is_finite() {
        return Err(Rigid3Error::ArithmeticOverflow {
            field: "largest deviation",
        });
    }
    // Eliminate translation exactly by centring the weighted moments.
    let correction = cross(sx, se);
    for i in 0..3 {
        v[i] = v[i] - correction[i] / total;
        for (entry, y) in cov[i].iter_mut().zip(sy) {
            *entry = *entry - sx[i] * y / total;
        }
    }
    let centered = squares - dot(se, se) / total;
    let lower = gain(cov, v).map_or(0.0, |improvement| {
        let rms2 = (centered - improvement) / total;
        if rms2.lo() > 0.0 {
            rms2.sqrt().lo()
        } else {
            0.0
        }
    });
    Ok((lower, upper))
}

fn reserved<T>(count: usize) -> Result<Vec<T>, Rigid3Error> {
    let mut room = Vec::new();
    room.try_reserve_exact(count)
        .map_err(|_| Rigid3Error::AllocationFailed)?;
    Ok(room)
}
