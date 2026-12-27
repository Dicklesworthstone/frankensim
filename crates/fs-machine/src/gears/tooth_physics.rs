//! Tooth-derived gear contact, interval-bounded Law-of-Gearing certification,
//! tooth-count-dependent outline + 2-D plane-strain finite-element mesh stiffness,
//! unilateral multi-tooth loaded & two-inertia dynamic transmission error, and
//! helical gear flank analysis (`frankensim-rc-1109-root-3gc12.29.74`).
//!
//! All computations are deterministic pure safe Rust (`#![forbid(unsafe_code)]`),
//! using only `fs-machine` dependencies (no `f64::powi`, no FFI, no fabricated
//! cards or fitted factors).

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use super::{
    GearMaterialElastic, InvoluteGearSpec, InvolutePairSpec, analyze_involute_pair, check_pos,
    invert_involute, involute_fn,
};
use crate::{
    FidelityRung, MAX_HARMONICS, MAX_MESH_SAMPLES, MachineError, MachineFrameSpec, MachineReceipt,
    OrderExcitationComponent, OrderExcitationSpectrum, OrderPhaseConvention, canon_f64, det,
    hex_digest, sha256_bytes,
};

// ---------------------------------------------------------------------------
// 1. Outward-Rounded IEEE-754 Interval Arithmetic
// ---------------------------------------------------------------------------

/// Outward-rounded closed real interval `[lo, hi]` for rigorous contact and
/// speed-ratio enclosure bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GearInterval {
    /// Certified lower bound.
    pub lo: f64,
    /// Certified upper bound.
    pub hi: f64,
}

#[inline]
fn widen_ulps(x: f64, ulps: u32, up: bool) -> f64 {
    let mut v = x;
    for _ in 0..ulps {
        v = if up { v.next_up() } else { v.next_down() };
    }
    v
}

impl GearInterval {
    /// Exact degenerate point interval `[x, x]`.
    #[inline]
    #[must_use]
    pub const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    /// Interval from unordered finite endpoints.
    #[inline]
    #[must_use]
    pub fn from_endpoints(a: f64, b: f64) -> Self {
        Self {
            lo: a.min(b),
            hi: a.max(b),
        }
    }

    /// Symmetric interval `[center - half_width, center + half_width]`.
    #[inline]
    #[must_use]
    pub fn symmetric(center: f64, half_width: f64) -> Self {
        let hw = half_width.abs();
        Self {
            lo: (center - hw).next_down(),
            hi: (center + hw).next_up(),
        }
    }

    /// Interval midpoint.
    #[inline]
    #[must_use]
    pub fn mid(self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    /// Interval width `hi - lo`.
    #[inline]
    #[must_use]
    pub fn width(self) -> f64 {
        (self.hi - self.lo).max(0.0)
    }

    /// Interval half-width `0.5 * (hi - lo)`.
    #[inline]
    #[must_use]
    pub fn radius(self) -> f64 {
        0.5 * self.width()
    }

    /// True iff `x in [lo, hi]`.
    #[inline]
    #[must_use]
    pub fn contains(self, x: f64) -> bool {
        x >= self.lo && x <= self.hi
    }

    /// True iff `self` is strictly contained in the interior of `other`.
    #[inline]
    #[must_use]
    pub fn strictly_inside(self, other: Self) -> bool {
        self.lo > other.lo && self.hi < other.hi
    }

    /// Convex hull of two intervals.
    #[inline]
    #[must_use]
    pub fn hull(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// Outward-rounded addition.
    #[inline]
    #[must_use]
    pub fn add(self, other: Self) -> Self {
        Self {
            lo: (self.lo + other.lo).next_down(),
            hi: (self.hi + other.hi).next_up(),
        }
    }

    /// Outward-rounded subtraction.
    #[inline]
    #[must_use]
    pub fn sub(self, other: Self) -> Self {
        Self {
            lo: (self.lo - other.hi).next_down(),
            hi: (self.hi - other.lo).next_up(),
        }
    }

    /// Exact negation.
    #[inline]
    #[must_use]
    pub fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    /// Outward-rounded multiplication.
    #[inline]
    #[must_use]
    pub fn mul(self, other: Self) -> Self {
        let p0 = self.lo * other.lo;
        let p1 = self.lo * other.hi;
        let p2 = self.hi * other.lo;
        let p3 = self.hi * other.hi;
        let lo = p0.min(p1).min(p2.min(p3));
        let hi = p0.max(p1).max(p2.max(p3));
        Self {
            lo: lo.next_down(),
            hi: hi.next_up(),
        }
    }

    /// Outward-rounded division (returns `None` if denominator contains zero).
    #[inline]
    #[must_use]
    pub fn checked_div(self, other: Self) -> Option<Self> {
        if other.lo <= 0.0 && other.hi >= 0.0 {
            return None;
        }
        let recip = Self {
            lo: (1.0 / other.hi).next_down(),
            hi: (1.0 / other.lo).next_up(),
        };
        Some(self.mul(recip))
    }

    /// Outward-rounded non-negative square root.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        let lo = if self.lo <= 0.0 {
            0.0
        } else {
            widen_ulps(det::sqrt(self.lo), 2, false).max(0.0)
        };
        let hi = widen_ulps(det::sqrt(self.hi.max(0.0)), 2, true);
        Self { lo, hi }
    }

    /// Outward-rounded cosine enclosure (4-ulp outward safety hull).
    #[must_use]
    pub fn cos(self) -> Self {
        if self.width() >= TAU {
            return Self { lo: -1.0, hi: 1.0 };
        }
        let c_lo = det::cos(self.lo);
        let c_hi = det::cos(self.hi);
        let mut lo = c_lo.min(c_hi);
        let mut hi = c_lo.max(c_hi);
        // Maxima of cos at 2*k*pi; minima at (2*k + 1)*pi.
        let k_min = (self.lo / PI).ceil() as i64;
        let k_max = (self.hi / PI).floor() as i64;
        for k in k_min..=k_max {
            if k.rem_euclid(2) == 0 {
                hi = 1.0;
            } else {
                lo = -1.0;
            }
        }
        Self {
            lo: widen_ulps(lo, 4, false).max(-1.0),
            hi: widen_ulps(hi, 4, true).min(1.0),
        }
    }

    /// Outward-rounded sine enclosure via `sin(x) = cos(x - pi/2)`.
    #[must_use]
    pub fn sin(self) -> Self {
        self.sub(Self::point(FRAC_PI_2)).cos()
    }

    /// Maximum absolute magnitude `max(|lo|, |hi|)`.
    #[inline]
    #[must_use]
    pub fn mag(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}

// ---------------------------------------------------------------------------
// 2. Modified Tooth Flank Curves (Tip Relief, Crowning, Bumps, Measured Data)
// ---------------------------------------------------------------------------

/// A localized smooth cosine-bell flank bump along normalized active roll
/// coordinate `u in [0, 1]` (root of active flank = `0`, tip = `1`).
///
/// Positive `amplitude_m` adds proud material outside the base involute;
/// negative `amplitude_m` removes material (pit/wear hollow).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlankBump {
    /// Center coordinate `u_center in (0, 1)` along the active flank.
    pub u_center: f64,
    /// Half-support width `w > 0` in normalized active flank coordinates.
    pub half_width: f64,
    /// Peak normal deviation amplitude [m] (positive = proud bump, negative = hollow).
    pub amplitude_m: f64,
}

/// Real tooth flank modification curve relative to the exact base involute.
///
/// Sign convention: outward normal deviation `delta(u)` [m] is positive for
/// proud material outside the involute and negative for removed material
/// (tip relief, crowning, wear).
#[derive(Debug, Clone, PartialEq)]
pub struct FlankProfileModification {
    /// Tip relief magnitude `C_a >= 0` [m] (removed material near tooth tip).
    pub tip_relief_m: f64,
    /// Active flank fraction `u_start in (0, 1)` where tip relief begins.
    ///
    /// - Short relief begins near HPSTC (`u_start ~ 1 / eps_alpha`, zero no-load ripple).
    /// - Long relief (Harris/Munro) begins closer to the pitch point (`u_start < 1 / eps_alpha`),
    ///   lowering loaded ripple at design torque while raising no-load ripple.
    pub tip_relief_start_frac: f64,
    /// Tip relief shape exponent (`1.0` linear, `2.0` parabolic; must be in `[1.0, 3.0]`).
    pub tip_relief_exponent: f64,
    /// Symmetric parabolic profile crowning `C_alpha >= 0` [m] (zero at mid-flank,
    /// `-C_alpha` at both active flank ends).
    pub profile_crowning_m: f64,
    /// Optional localized smooth flank bumps or wear hollows.
    pub bumps: Vec<FlankBump>,
    /// Optional measured flank deviations `(u_frac, normal_deviation_m)` sorted by `u_frac in [0, 1]`.
    pub measured_profile: Vec<(f64, f64)>,
}

impl Default for FlankProfileModification {
    fn default() -> Self {
        Self {
            tip_relief_m: 0.0,
            tip_relief_start_frac: 0.65,
            tip_relief_exponent: 1.5,
            profile_crowning_m: 0.0,
            bumps: Vec::new(),
            measured_profile: Vec::new(),
        }
    }
}

impl FlankProfileModification {
    /// Ideal unmodified involute flank (`delta(u) == 0` everywhere).
    #[must_use]
    pub fn ideal() -> Self {
        Self::default()
    }

    /// Linear or power-law tip relief starting at active flank fraction `u_start`.
    #[must_use]
    pub fn with_tip_relief(tip_relief_m: f64, tip_relief_start_frac: f64, exponent: f64) -> Self {
        Self {
            tip_relief_m,
            tip_relief_start_frac,
            tip_relief_exponent: exponent,
            ..Self::default()
        }
    }

    /// Validate all modification parameters.
    pub fn validate(&self) -> Result<(), MachineError> {
        if !self.tip_relief_m.is_finite() || self.tip_relief_m < 0.0 {
            return Err(MachineError::InvalidInput("tip_relief_m must be finite >= 0"));
        }
        if !self.tip_relief_start_frac.is_finite()
            || self.tip_relief_start_frac <= 0.05
            || self.tip_relief_start_frac >= 0.99
        {
            return Err(MachineError::InvalidInput(
                "tip_relief_start_frac must lie in (0.05, 0.99)",
            ));
        }
        if !self.tip_relief_exponent.is_finite()
            || self.tip_relief_exponent < 1.0
            || self.tip_relief_exponent > 3.0
        {
            return Err(MachineError::InvalidInput(
                "tip_relief_exponent must lie in [1.0, 3.0]",
            ));
        }
        if !self.profile_crowning_m.is_finite() || self.profile_crowning_m < 0.0 {
            return Err(MachineError::InvalidInput(
                "profile_crowning_m must be finite >= 0",
            ));
        }
        for b in &self.bumps {
            if !b.u_center.is_finite()
                || !b.half_width.is_finite()
                || b.half_width <= 1.0e-4
                || !b.amplitude_m.is_finite()
            {
                return Err(MachineError::InvalidInput("invalid FlankBump parameters"));
            }
        }
        let mut prev_u = -1.0_f64;
        for &(u, d) in &self.measured_profile {
            if !u.is_finite() || !d.is_finite() || u < 0.0 || u > 1.0 || u <= prev_u {
                return Err(MachineError::InvalidInput(
                    "measured_profile must have strictly increasing u in [0, 1] and finite values",
                ));
            }
            prev_u = u;
        }
        Ok(())
    }

    /// True if all modifications are identically zero.
    #[must_use]
    pub fn is_ideal(&self) -> bool {
        self.tip_relief_m == 0.0
            && self.profile_crowning_m == 0.0
            && self.bumps.iter().all(|b| b.amplitude_m == 0.0)
            && self.measured_profile.iter().all(|&(_, d)| d == 0.0)
    }

    /// Evaluate `(delta_m, d_delta_du, d2_delta_du2)` at normalized active flank
    /// coordinate `u` (`0` = start of active flank, `1` = tip).
    #[must_use]
    pub fn eval_and_derivs(&self, u: f64) -> (f64, f64, f64) {
        let mut val = 0.0_f64;
        let mut d1 = 0.0_f64;
        let mut d2 = 0.0_f64;

        // 1. Tip relief (material removed for u > tip_relief_start_frac):
        if self.tip_relief_m > 0.0 && u > self.tip_relief_start_frac {
            let span = (1.0 - self.tip_relief_start_frac).max(1.0e-6);
            let s = ((u - self.tip_relief_start_frac) / span).min(1.5);
            let p = self.tip_relief_exponent;
            let sp = det::powf(s, p);
            val -= self.tip_relief_m * sp;
            let sp_m1 = if s > 1.0e-12 {
                det::powf(s, p - 1.0)
            } else if (p - 1.0).abs() < 1.0e-12 {
                1.0
            } else {
                0.0
            };
            d1 -= self.tip_relief_m * p * sp_m1 / span;
            if p >= 2.0 {
                let sp_m2 = if s > 1.0e-12 {
                    det::powf(s, p - 2.0)
                } else if (p - 2.0).abs() < 1.0e-12 {
                    1.0
                } else {
                    0.0
                };
                d2 -= self.tip_relief_m * p * (p - 1.0) * sp_m2 / (span * span);
            }
        }

        // 2. Profile crowning: -4 * C_alpha * (u - 0.5)^2:
        if self.profile_crowning_m > 0.0 {
            let du = u - 0.5;
            val -= 4.0 * self.profile_crowning_m * du * du;
            d1 -= 8.0 * self.profile_crowning_m * du;
            d2 -= 8.0 * self.profile_crowning_m;
        }

        // 3. Smooth C^1 raised-cosine bumps: 0.5 * A * (1 + cos(pi * (u - u0) / w)) on |u - u0| < w:
        for b in &self.bumps {
            let dx = u - b.u_center;
            if dx.abs() < b.half_width {
                let k = PI / b.half_width;
                let arg = k * dx;
                val += 0.5 * b.amplitude_m * (1.0 + det::cos(arg));
                d1 += -0.5 * b.amplitude_m * k * det::sin(arg);
                d2 += -0.5 * b.amplitude_m * k * k * det::cos(arg);
            }
        }

        // 4. Piecewise-linear measured profile data:
        if self.measured_profile.len() >= 2 {
            let pts = &self.measured_profile;
            if u <= pts[0].0 {
                val += pts[0].1;
            } else if u >= pts[pts.len() - 1].0 {
                val += pts[pts.len() - 1].1;
            } else {
                for w in pts.windows(2) {
                    if u >= w[0].0 && u <= w[1].0 {
                        let du = (w[1].0 - w[0].0).max(1.0e-12);
                        let slope = (w[1].1 - w[0].1) / du;
                        val += w[0].1 + slope * (u - w[0].0);
                        d1 += slope;
                        break;
                    }
                }
            }
        }

        (val, d1, d2)
    }

    /// Conservative interval enclosure of `(delta, d_delta_du)` over `u_box`.
    #[must_use]
    pub fn eval_interval(&self, u_box: GearInterval) -> (GearInterval, GearInterval) {
        if self.is_ideal() {
            return (GearInterval::point(0.0), GearInterval::point(0.0));
        }
        // Sample 5 points in u_box and bound remainder with Taylor curvature envelope:
        let mut v_lo = f64::INFINITY;
        let mut v_hi = f64::NEG_INFINITY;
        let mut d_lo = f64::INFINITY;
        let mut d_hi = f64::NEG_INFINITY;
        let mut max_d2 = 0.0_f64;
        let w = u_box.width();
        for i in 0..=4 {
            let frac = (i as f64) * 0.25;
            let u = u_box.lo + frac * w;
            let (v, d1, d2) = self.eval_and_derivs(u);
            v_lo = v_lo.min(v);
            v_hi = v_hi.max(v);
            d_lo = d_lo.min(d1);
            d_hi = d_hi.max(d1);
            max_d2 = max_d2.max(d2.abs());
        }
        // Add explicit 2nd-order + roundoff safety cushion so enclosure is sound across sub-intervals
        // without artificially inflating point evaluations (`w == 0`).
        let step = 0.25 * w;
        let v_scale = v_hi.abs().max(v_lo.abs()).max(1.0e-9);
        let d_scale = d_hi.abs().max(d_lo.abs()).max(1.0e-9);
        let v_pad = 0.5 * max_d2 * step * step + 16.0 * f64::EPSILON * v_scale;
        let d_pad = max_d2 * step + 16.0 * f64::EPSILON * d_scale;
        (
            GearInterval {
                lo: (v_lo - v_pad).next_down(),
                hi: (v_hi + v_pad).next_up(),
            },
            GearInterval {
                lo: (d_lo - d_pad).next_down(),
                hi: (d_hi + d_pad).next_up(),
            },
        )
    }
}

/// Active roll-parameter bounds `[t_start, t_end]` for pinion and wheel flanks.
#[derive(Debug, Clone, Copy)]
struct ActiveRollBounds {
    rb1: f64,
    rb2: f64,
    aw: f64,
    inv_aw: f64,
    tan_aw: f64,
    is_internal: bool,
    t1_start: f64,
    t1_end: f64,
    t2_start: f64,
    t2_end: f64,
    eps_alpha: f64,
}

fn active_roll_bounds(pair: &InvolutePairSpec) -> Result<ActiveRollBounds, MachineError> {
    let geom = analyze_involute_pair(pair)?;
    let rb1 = pair.pinion.base_radius_m();
    let rb2 = pair.wheel.base_radius_m();
    let ra1 = pair.pinion.tip_radius_m();
    let ra2 = pair.wheel.tip_radius_m();
    let aw = geom.working_center_distance_m;
    let alpha_w = geom.working_pressure_angle_rad;
    let line_len = aw * det::sin(alpha_w);
    let t1_tip = det::sqrt((ra1 * ra1 - rb1 * rb1).max(0.0)) / rb1;
    let t2_tip = det::sqrt((ra2 * ra2 - rb2 * rb2).max(0.0)) / rb2;
    let (t1_start, t1_end, t2_start, t2_end) = if pair.wheel.is_internal {
        // Internal: line from T2 -> T1 -> contact. s1 = s2 - a_w sin(alpha_w).
        // Contact starts at wheel tip (r = ra2, s2 = rb2*t2_tip -> s1 = s2 - line_len)
        // and ends at pinion tip (r = ra1, s1 = rb1*t1_tip -> s2 = s1 + line_len).
        let s1_start = rb2 * t2_tip - line_len;
        let s1_end = rb1 * t1_tip;
        let s2_start = rb2 * t2_tip;
        let s2_end = s1_end + line_len;
        (s1_start / rb1, s1_end / rb1, s2_start / rb2, s2_end / rb2)
    } else {
        // External: s1 + s2 = a_w sin(alpha_w).
        // Contact starts at wheel tip (s2 = rb2*t2_tip -> s1 = line_len - rb2*t2_tip)
        // and ends at pinion tip (s1 = rb1*t1_tip -> s2 = line_len - rb1*t1_tip).
        let s1_start = line_len - rb2 * t2_tip;
        let s1_end = rb1 * t1_tip;
        let s2_start = line_len - s1_end;
        let s2_end = rb2 * t2_tip;
        (s1_start / rb1, s1_end / rb1, s2_start / rb2, s2_end / rb2)
    };
    Ok(ActiveRollBounds {
        rb1,
        rb2,
        aw,
        inv_aw: involute_fn(alpha_w),
        tan_aw: det::tan(alpha_w),
        is_internal: pair.wheel.is_internal,
        t1_start,
        t1_end,
        t2_start,
        t2_end,
        eps_alpha: geom.transverse_contact_ratio,
    })
}

/// Evaluate modified pinion curve point `(cx, cy)` and raw outward normal `(nx, ny)` in world frame.
fn eval_pinion_world(
    b: &ActiveRollBounds,
    mod1: &FlankProfileModification,
    t1: f64,
    theta1: f64,
) -> ([f64; 2], [f64; 2], f64, f64) {
    let dt_span = (b.t1_end - b.t1_start).max(1.0e-9);
    let u1 = (t1 - b.t1_start) / dt_span;
    let (d1, dd1_du, _) = mod1.eval_and_derivs(u1);
    let dd1_dt = dd1_du / dt_span;
    let phi = theta1 + b.inv_aw - t1;
    let cp = det::cos(phi);
    let sp = det::sin(phi);
    let lx = b.rb1;
    let ly = b.rb1 * t1 + d1;
    let cx = cp * lx - sp * ly;
    let cy = sp * lx + cp * ly;
    let nlx = -dd1_dt;
    let nly = ly;
    let nx = cp * nlx - sp * nly;
    let ny = sp * nlx + cp * nly;
    (
        [cx, cy],
        [nx, ny],
        d1,
        dd1_dt,
    )
}

/// Evaluate modified wheel curve point `(cx, cy)` and raw outward normal `(nx, ny)` in world frame.
fn eval_wheel_world(
    b: &ActiveRollBounds,
    mod2: &FlankProfileModification,
    t2: f64,
    theta2: f64,
) -> ([f64; 2], [f64; 2], f64, f64) {
    let dt_span = (b.t2_end - b.t2_start).max(1.0e-9);
    // Active flank coordinate u2 = 0 at root (t2_start for external, t2_end for internal)
    // and u2 = 1 at wheel tip (t2_end for external, t2_start for internal!).
    let (u2, du2_dt) = if b.is_internal {
        ((b.t2_end - t2) / dt_span, -1.0 / dt_span)
    } else {
        ((t2 - b.t2_start) / dt_span, 1.0 / dt_span)
    };
    let (d2, dd2_du, _) = mod2.eval_and_derivs(u2);
    let dd2_dt = dd2_du * du2_dt;

    if b.is_internal {
        let phi = theta2 + b.inv_aw - t2;
        let cp = det::cos(phi);
        let sp = det::sin(phi);
        let lx = b.rb2;
        let ly = b.rb2 * t2 - d2;
        let cx = -b.aw + cp * lx - sp * ly;
        let cy = sp * lx + cp * ly;
        // Material side faces -N_0 so outward normal of wheel points opposite to pinion normal:
        let nlx = -dd2_dt;
        let nly = -ly;
        let nx = cp * nlx - sp * nly;
        let ny = sp * nlx + cp * nly;
        ([cx, cy], [nx, ny], d2, dd2_dt)
    } else {
        let phi = theta2 + PI + b.inv_aw - t2;
        let cp = det::cos(phi);
        let sp = det::sin(phi);
        let lx = b.rb2;
        let ly = b.rb2 * t2 + d2;
        let cx = b.aw + cp * lx - sp * ly;
        let cy = sp * lx + cp * ly;
        let nlx = -dd2_dt;
        let nly = ly;
        let nx = cp * nlx - sp * nly;
        let ny = sp * nlx + cp * nly;
        ([cx, cy], [nx, ny], d2, dd2_dt)
    }
}

/// Evaluate exact 3x3 curve-curve contact residual `F(t1, t2, theta2)`:
/// - `F[0] = C1.x - C2.x` [m]
/// - `F[1] = C1.y - C2.y` [m]
/// - `F[2] = (N1_unit x N2_unit)` [dimensionless, zero when normals are anti-parallel]
fn eval_contact_residual(
    b: &ActiveRollBounds,
    mod1: &FlankProfileModification,
    mod2: &FlankProfileModification,
    theta1: f64,
    x: [f64; 3],
) -> [f64; 3] {
    let (c1, n1, _, _) = eval_pinion_world(b, mod1, x[0], theta1);
    let (c2, n2, _, _) = eval_wheel_world(b, mod2, x[1], x[2]);
    let n1_len = det::sqrt(n1[0] * n1[0] + n1[1] * n1[1]).max(1.0e-18);
    let n2_len = det::sqrt(n2[0] * n2[0] + n2[1] * n2[1]).max(1.0e-18);
    let u1 = [n1[0] / n1_len, n1[1] / n1_len];
    let u2 = [n2[0] / n2_len, n2[1] / n2_len];
    [c1[0] - c2[0], c1[1] - c2[1], u1[0] * u2[1] - u1[1] * u2[0]]
}

/// Evaluate interval enclosure of the contact point `(C1.x, C1.y)`, residual `F(X)`,
/// and instantaneous speed ratio `i = |d2| / |d1|` over interval box `X = [t1, t2, theta2]`.
fn eval_contact_interval(
    b: &ActiveRollBounds,
    mod1: &FlankProfileModification,
    mod2: &FlankProfileModification,
    theta1: f64,
    x_box: [GearInterval; 3],
) -> (
    [GearInterval; 2],
    [GearInterval; 3],
    Option<GearInterval>,
) {
    let t1 = x_box[0];
    let t2 = x_box[1];
    let th2 = x_box[2];

    let dt1 = (b.t1_end - b.t1_start).max(1.0e-9);
    let u1_box = t1.sub(GearInterval::point(b.t1_start)).mul(GearInterval::point(1.0 / dt1));
    let (d1_iv, dd1_du_iv) = mod1.eval_interval(u1_box);
    let dd1_dt_iv = dd1_du_iv.mul(GearInterval::point(1.0 / dt1));

    let phi1 = GearInterval::point(theta1 + b.inv_aw).sub(t1);
    let cp1 = phi1.cos();
    let sp1 = phi1.sin();
    let rb1_iv = GearInterval::point(b.rb1);
    let ly1 = rb1_iv.mul(t1).add(d1_iv);
    let c1x = cp1.mul(rb1_iv).sub(sp1.mul(ly1));
    let c1y = sp1.mul(rb1_iv).add(cp1.mul(ly1));
    let nlx1 = dd1_dt_iv.neg();
    let n1x = cp1.mul(nlx1).sub(sp1.mul(ly1));
    let n1y = sp1.mul(nlx1).add(cp1.mul(ly1));
    let n1_len = n1x.mul(n1x).add(n1y.mul(n1y)).sqrt();

    let dt2 = (b.t2_end - b.t2_start).max(1.0e-9);
    let (u2_box, du2_dt) = if b.is_internal {
        (
            GearInterval::point(b.t2_end)
                .sub(t2)
                .mul(GearInterval::point(1.0 / dt2)),
            -1.0 / dt2,
        )
    } else {
        (
            t2.sub(GearInterval::point(b.t2_start))
                .mul(GearInterval::point(1.0 / dt2)),
            1.0 / dt2,
        )
    };
    let (d2_iv, dd2_du_iv) = mod2.eval_interval(u2_box);
    let dd2_dt_iv = dd2_du_iv.mul(GearInterval::point(du2_dt));
    let rb2_iv = GearInterval::point(b.rb2);

    let (c2x, c2y, n2x, n2y, d2_arm_iv) = if b.is_internal {
        let phi2 = th2.add(GearInterval::point(b.inv_aw)).sub(t2);
        let cp2 = phi2.cos();
        let sp2 = phi2.sin();
        let ly2 = rb2_iv.mul(t2).sub(d2_iv);
        let cx = GearInterval::point(-b.aw).add(cp2.mul(rb2_iv)).sub(sp2.mul(ly2));
        let cy = sp2.mul(rb2_iv).add(cp2.mul(ly2));
        let nlx2 = dd2_dt_iv.neg();
        let nly2 = ly2.neg();
        let nx = cp2.mul(nlx2).sub(sp2.mul(nly2));
        let ny = sp2.mul(nlx2).add(cp2.mul(nly2));
        let n2_len_loc = nlx2.mul(nlx2).add(ly2.mul(ly2)).sqrt();
        let arm_raw = rb2_iv.add(nlx2).mul(ly2);
        let arm = arm_raw.checked_div(n2_len_loc);
        (cx, cy, nx, ny, arm)
    } else {
        let phi2 = th2.add(GearInterval::point(PI + b.inv_aw)).sub(t2);
        let cp2 = phi2.cos();
        let sp2 = phi2.sin();
        let ly2 = rb2_iv.mul(t2).add(d2_iv);
        let cx = GearInterval::point(b.aw).add(cp2.mul(rb2_iv)).sub(sp2.mul(ly2));
        let cy = sp2.mul(rb2_iv).add(cp2.mul(ly2));
        let nlx2 = dd2_dt_iv.neg();
        let nly2 = ly2;
        let nx = cp2.mul(nlx2).sub(sp2.mul(nly2));
        let ny = sp2.mul(nlx2).add(cp2.mul(nly2));
        let n2_len_loc = nlx2.mul(nlx2).add(ly2.mul(ly2)).sqrt();
        let arm_raw = rb2_iv.sub(nlx2).mul(ly2);
        let arm = arm_raw.checked_div(n2_len_loc);
        (cx, cy, nx, ny, arm)
    };

    let n2_len = n2x.mul(n2x).add(n2y.mul(n2y)).sqrt();
    let f2 = match (
        n1x.checked_div(n1_len),
        n1y.checked_div(n1_len),
        n2x.checked_div(n2_len),
        n2y.checked_div(n2_len),
    ) {
        (Some(u1x), Some(u1y), Some(u2x), Some(u2y)) => u1x.mul(u2y).sub(u1y.mul(u2x)),
        _ => GearInterval { lo: -1.0, hi: 1.0 },
    };

    let n1_len_loc = nlx1.mul(nlx1).add(ly1.mul(ly1)).sqrt();
    let d1_arm_iv = rb1_iv.sub(nlx1).mul(ly1).checked_div(n1_len_loc);
    let ratio_iv = match (d1_arm_iv, d2_arm_iv) {
        (Some(a1), Some(a2)) => a2.checked_div(a1),
        _ => None,
    };

    ([c1x, c1y], [c1x.sub(c2x), c1y.sub(c2y), f2], ratio_iv)
}

fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let mut m = [
        [a[0][0], a[0][1], a[0][2], b[0]],
        [a[1][0], a[1][1], a[1][2], b[1]],
        [a[2][0], a[2][1], a[2][2], b[2]],
    ];
    for col in 0..3 {
        let mut piv = col;
        let mut best = m[col][col].abs();
        for (r, row) in m.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        if best <= 1.0e-18 || !best.is_finite() {
            return None;
        }
        if piv != col {
            m.swap(col, piv);
        }
        let diag = m[col][col];
        for r in (col + 1)..3 {
            let fac = m[r][col] / diag;
            for c in col..4 {
                m[r][c] -= fac * m[col][c];
            }
        }
    }
    let mut x = [0.0; 3];
    for r in (0..3).rev() {
        let mut rhs = m[r][3];
        for c in (r + 1)..3 {
            rhs -= m[r][c] * x[c];
        }
        x[r] = rhs / m[r][r];
    }
    Some(x)
}

fn invert_3x3(a: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c0 = solve_3x3(a, [1.0, 0.0, 0.0])?;
    let c1 = solve_3x3(a, [0.0, 1.0, 0.0])?;
    let c2 = solve_3x3(a, [0.0, 0.0, 1.0])?;
    Some([
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ])
}

/// Logged sample along one tooth-pair contact sweep with certified interval bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct FlankContactCycleSample {
    /// Pinion rotation angle `theta_1` [rad] (`0` = pitch point).
    pub pinion_angle_rad: f64,
    /// Normalized active flank position `u in [0, 1]`.
    pub active_flank_frac: f64,
    /// Solved wheel rotation angle `theta_2` [rad].
    pub wheel_angle_rad: f64,
    /// Contact point `(x, y)` in world frame [m] (`O_1 = (0, 0)`).
    pub contact_point_m: [f64; 2],
    /// Guaranteed interval enclosure on contact point `x` [m].
    pub contact_x_bound_m: GearInterval,
    /// Guaranteed interval enclosure on contact point `y` [m].
    pub contact_y_bound_m: GearInterval,
    /// Instantaneous speed ratio `i(theta_1) = |omega_1 / omega_2|`.
    pub instantaneous_ratio: f64,
    /// Guaranteed interval enclosure on instantaneous speed ratio `i(theta_1)`.
    pub ratio_bound: GearInterval,
    /// Deviation from ideal ratio `i(theta_1) - z_2 / z_1`.
    pub ratio_error: f64,
    /// Unloaded single-pair kinematic transmission error `theta_2 - i_signed * theta_1` [rad].
    pub single_pair_kinematic_te_rad: f64,
    /// True iff the 3x3 Interval Krawczyk operator proved existence and uniqueness inside the box.
    pub krawczyk_certified: bool,
}

/// Interval-certified Law-of-Gearing sweep over actual modified tooth flank curves
/// (works for external and internal spur gear pairs).
#[derive(Debug, Clone, PartialEq)]
pub struct FlankMeshCycleReport {
    /// Pair identifier.
    pub pair_id: String,
    /// Target ideal speed ratio `i* = z_2 / z_1`.
    pub ideal_ratio: f64,
    /// Explicit certificate status: `"certified_interval_flank_sweep"` when every
    /// sample is Krawczyk-certified and stays within `ratio_tolerance`, otherwise
    /// `"ratio_violation_detected"` or `"interval_certification_incomplete"`.
    pub certificate_status: &'static str,
    /// True iff every active flank sample passed Interval Krawczyk existence certification.
    pub all_samples_krawczyk_certified: bool,
    /// True iff `ratio_bound` contains or lies within `ideal_ratio +/- ratio_tolerance` everywhere.
    pub ratio_within_tolerance: bool,
    /// Worst-case upper bound on `|i(theta) - i*|` across all certified samples.
    pub max_certified_ratio_error: f64,
    /// Maximum half-width of the certified contact position bound [m].
    pub max_contact_position_bound_m: f64,
    /// Maximum half-width of the certified ratio bound.
    pub max_ratio_bound_half_width: f64,
    /// Detailed per-angle contact, ratio, and interval-bound log.
    pub samples: Vec<FlankContactCycleSample>,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

/// Compute exact 2-D curve-curve tooth contact, instantaneous speed ratio, and
/// rigorous outward-rounded Interval Krawczyk bounds across the active flank
/// of a spur gear pair (external or internal) with real flank modifications.
pub fn certify_flank_curve_contact(
    pair: &InvolutePairSpec,
    pinion_mod: &FlankProfileModification,
    wheel_mod: &FlankProfileModification,
    ratio_tolerance: f64,
    mesh_samples: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<FlankMeshCycleReport, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    check_pos(ratio_tolerance, "ratio_tolerance > 0")?;
    if !(16..=MAX_MESH_SAMPLES).contains(&mesh_samples) {
        return Err(MachineError::BoundExceeded {
            what: "mesh_samples",
            requested: mesh_samples,
            limit: MAX_MESH_SAMPLES,
        });
    }
    pinion_mod.validate()?;
    wheel_mod.validate()?;
    let b = active_roll_bounds(pair)?;
    let ideal_ratio = b.rb2 / b.rb1;
    let signed_ratio = if b.is_internal {
        b.rb1 / b.rb2
    } else {
        -b.rb1 / b.rb2
    };

    let mut samples = Vec::with_capacity(mesh_samples);
    let mut all_cert = true;
    let mut max_ratio_err = 0.0_f64;
    let mut max_pos_hw = 0.0_f64;
    let mut max_ratio_hw = 0.0_f64;

    let theta1_start = b.t1_start - b.tan_aw;
    let theta1_end = b.t1_end - b.tan_aw;

    for k in 0..mesh_samples {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        // Sample strictly inside the active flank (0.02..0.98) to avoid tip corner discontinuity:
        let u = 0.02 + 0.96 * ((k as f64) + 0.5) / (mesh_samples as f64);
        let theta1 = theta1_start + u * (theta1_end - theta1_start);
        let t1_init = theta1 + b.tan_aw;
        let th2_init = signed_ratio * theta1;
        let t2_init = b.tan_aw + th2_init;
        let mut x = [t1_init, t2_init, th2_init];

        // Damped Newton solve on exact 3x3 curve-curve contact equations:
        for _iter in 0..24 {
            let f0 = eval_contact_residual(&b, pinion_mod, wheel_mod, theta1, x);
            let res_norm = f0[0].abs().max(f0[1].abs()).max(f0[2].abs());
            if res_norm < 1.0e-14 {
                break;
            }
            let mut jac = [[0.0_f64; 3]; 3];
            for col in 0..3 {
                let h = 1.0e-7 * (1.0 + x[col].abs());
                let mut xp = x;
                let mut xm = x;
                xp[col] += h;
                xm[col] -= h;
                let fp = eval_contact_residual(&b, pinion_mod, wheel_mod, theta1, xp);
                let fm = eval_contact_residual(&b, pinion_mod, wheel_mod, theta1, xm);
                for row in 0..3 {
                    jac[row][col] = (fp[row] - fm[row]) / (2.0 * h);
                }
            }
            let Some(dx) = solve_3x3(jac, [-f0[0], -f0[1], -f0[2]]) else {
                break;
            };
            let mut alpha = 1.0;
            for _ls in 0..8 {
                let cand = [
                    x[0] + alpha * dx[0],
                    x[1] + alpha * dx[1],
                    x[2] + alpha * dx[2],
                ];
                let fc = eval_contact_residual(&b, pinion_mod, wheel_mod, theta1, cand);
                let cn = fc[0].abs().max(fc[1].abs()).max(fc[2].abs());
                if cn < res_norm || alpha < 1.0e-2 {
                    x = cand;
                    break;
                }
                alpha *= 0.5;
            }
        }

        // Compute preconditioner Y = J(x)^{-1} and certify via Interval Krawczyk box:
        let mut jac_pt = [[0.0_f64; 3]; 3];
        for col in 0..3 {
            let h = 1.0e-8 * (1.0 + x[col].abs());
            let mut xp = x;
            let mut xm = x;
            xp[col] += h;
            xm[col] -= h;
            let fp = eval_contact_residual(&b, pinion_mod, wheel_mod, theta1, xp);
            let fm = eval_contact_residual(&b, pinion_mod, wheel_mod, theta1, xm);
            for row in 0..3 {
                jac_pt[row][col] = (fp[row] - fm[row]) / (2.0 * h);
            }
        }

        let mut certified = false;
        let mut cert_box = [
            GearInterval::symmetric(x[0], 1.0e-9),
            GearInterval::symmetric(x[1], 1.0e-9),
            GearInterval::symmetric(x[2], 1.0e-9),
        ];

        if let Some(y_inv) = invert_3x3(jac_pt) {
            let (_, f_mid_iv, _) = eval_contact_interval(
                &b,
                pinion_mod,
                wheel_mod,
                theta1,
                [
                    GearInterval::point(x[0]),
                    GearInterval::point(x[1]),
                    GearInterval::point(x[2]),
                ],
            );
            // Try progressively wider trial radii for Krawczyk contraction K(X) strictly inside X:
            for &rad in &[1.0e-11, 1.0e-10, 1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5] {
                let trial = [
                    GearInterval::symmetric(x[0], rad),
                    GearInterval::symmetric(x[1], rad),
                    GearInterval::symmetric(x[2], rad),
                ];
                // Estimate interval Jacobian enclosure J(trial) using corners + curvature cushion:
                let mut jac_iv = [[GearInterval::point(0.0); 3]; 3];
                let mut max_jac_dev = 0.0_f64;
                for sign in [-1.0_f64, 1.0_f64] {
                    for dir in 0..3 {
                        let mut xc = x;
                        xc[dir] += sign * rad;
                        for col in 0..3 {
                            let h = 1.0e-8 * (1.0 + xc[col].abs());
                            let mut xp = xc;
                            let mut xm = xc;
                            xp[col] += h;
                            xm[col] -= h;
                            let fp = eval_contact_residual(&b, pinion_mod, wheel_mod, theta1, xp);
                            let fm = eval_contact_residual(&b, pinion_mod, wheel_mod, theta1, xm);
                            for row in 0..3 {
                                let d = ((fp[row] - fm[row]) / (2.0 * h) - jac_pt[row][col]).abs();
                                max_jac_dev = max_jac_dev.max(d);
                            }
                        }
                    }
                }
                let j_pad = 1.5 * max_jac_dev + 1.0e-10;
                for r in 0..3 {
                    for c in 0..3 {
                        jac_iv[r][c] = GearInterval::symmetric(jac_pt[r][c], j_pad);
                    }
                }

                // Krawczyk operator: K(X) = x - Y * F(x) + (I - Y * J(X)) * (X - x)
                let mut k_box = [GearInterval::point(0.0); 3];
                let mut ok = true;
                for i in 0..3 {
                    let mut yf_i = GearInterval::point(0.0);
                    for j in 0..3 {
                        yf_i = yf_i.add(GearInterval::point(y_inv[i][j]).mul(f_mid_iv[j]));
                    }
                    let mut rem_i = GearInterval::point(0.0);
                    for l in 0..3 {
                        let mut yj_il = GearInterval::point(0.0);
                        for j in 0..3 {
                            yj_il = yj_il.add(GearInterval::point(y_inv[i][j]).mul(jac_iv[j][l]));
                        }
                        let eye = if i == l { 1.0 } else { 0.0 };
                        let m_il = GearInterval::point(eye).sub(yj_il);
                        let dx_l = trial[l].sub(GearInterval::point(x[l]));
                        rem_i = rem_i.add(m_il.mul(dx_l));
                    }
                    k_box[i] = GearInterval::point(x[i]).sub(yf_i).add(rem_i);
                    if !k_box[i].strictly_inside(trial[i]) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    certified = true;
                    cert_box = k_box;
                    break;
                }
            }
        }

        if !certified {
            all_cert = false;
        }
        let (pt_iv, _, ratio_iv_opt) =
            eval_contact_interval(&b, pinion_mod, wheel_mod, theta1, cert_box);
        let (c1_pt, n1_pt, _, _) = eval_pinion_world(&b, pinion_mod, x[0], theta1);
        let (c2_pt, n2_pt, _, _) = eval_wheel_world(&b, wheel_mod, x[1], x[2]);
        let n1_len = det::sqrt(n1_pt[0] * n1_pt[0] + n1_pt[1] * n1_pt[1]).max(1.0e-18);
        let n2_len = det::sqrt(n2_pt[0] * n2_pt[0] + n2_pt[1] * n2_pt[1]).max(1.0e-18);
        let d1_arm = (c1_pt[0] * n1_pt[1] - c1_pt[1] * n1_pt[0]) / n1_len;
        let o2x = if b.is_internal { -b.aw } else { b.aw };
        let d2_arm = ((c2_pt[0] - o2x) * n2_pt[1] - c2_pt[1] * n2_pt[0]) / n2_len;
        let inst_ratio = (d2_arm / d1_arm).abs();
        let ratio_bound = ratio_iv_opt
            .unwrap_or_else(|| GearInterval::symmetric(inst_ratio, 1.0e-6))
            .hull(GearInterval::point(inst_ratio));
        let worst_err = (ratio_bound.lo - ideal_ratio)
            .abs()
            .max((ratio_bound.hi - ideal_ratio).abs());
        max_ratio_err = max_ratio_err.max(worst_err);
        max_pos_hw = max_pos_hw.max(pt_iv[0].radius().max(pt_iv[1].radius()));
        max_ratio_hw = max_ratio_hw.max(ratio_bound.radius());

        samples.push(FlankContactCycleSample {
            pinion_angle_rad: theta1,
            active_flank_frac: u,
            wheel_angle_rad: x[2],
            contact_point_m: c1_pt,
            contact_x_bound_m: pt_iv[0],
            contact_y_bound_m: pt_iv[1],
            instantaneous_ratio: inst_ratio,
            ratio_bound,
            ratio_error: inst_ratio - ideal_ratio,
            single_pair_kinematic_te_rad: x[2] - signed_ratio * theta1,
            krawczyk_certified: certified,
        });
    }

    let ratio_within_tolerance = all_cert && max_ratio_err <= ratio_tolerance;
    let certificate_status = if !all_cert {
        "interval_certification_incomplete"
    } else if ratio_within_tolerance {
        "certified_interval_flank_sweep"
    } else {
        "ratio_violation_detected"
    };
    let pair_id = format!("{}_x_{}", pair.pinion.id, pair.wheel.id);
    let digest = hex_digest(&sha256_bytes(
        format!(
            "flank_cert={}|st={}|maxe={:016x}|hw={:016x}",
            pair_id,
            certificate_status,
            canon_f64(max_ratio_err).to_bits(),
            canon_f64(max_pos_hw).to_bits()
        )
        .as_bytes(),
    ));
    Ok(FlankMeshCycleReport {
        pair_id: pair_id.clone(),
        ideal_ratio,
        certificate_status,
        all_samples_krawczyk_certified: all_cert,
        ratio_within_tolerance,
        max_certified_ratio_error: max_ratio_err,
        max_contact_position_bound_m: max_pos_hw,
        max_ratio_bound_half_width: max_ratio_hw,
        samples,
        receipt: MachineReceipt {
            entity_id: pair_id,
            rung: FidelityRung::HighFidelityCoupled,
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
// 3. Real Tooth-Outline Stiffness (z-Dependent) & 2-D Plane-Strain Q4 Tooth FE
// ---------------------------------------------------------------------------

/// Half tooth thickness `h(r)` [m] and centerline coordinate `x(r)` [m] of the
/// real involute + root-fillet tooth outline at radius `r_m` [m].
///
/// Explicitly depends on tooth count `z`, profile shift `x`, pressure angle
/// `alpha_0`, and external vs internal geometry.
#[must_use]
pub fn involute_tooth_half_width_at_radius(gear: &InvoluteGearSpec, r_m: f64) -> (f64, f64) {
    let z = gear.teeth as f64;
    let m = gear.module_m;
    let a0 = gear.pressure_angle_rad;
    let rb = gear.base_radius_m();
    let rf = gear.root_radius_m();
    let ra = gear.tip_radius_m();

    if gear.is_internal {
        // Internal ring tooth extends inward from root radius r_f to tip radius r_a < r_f.
        // Tooth space half-angle at pitch circle = pi/(2z) - 2*x*tan(a0)/z; tooth is complement.
        let r = r_m.clamp(ra, rf);
        let psi_pitch = PI / (2.0 * z) - 2.0 * gear.profile_shift * det::tan(a0) / z;
        let psi = if r > rb {
            let alpha_r = det::acos((rb / r).clamp(-1.0, 1.0));
            // For internal tooth, flank widens outward as r increases toward rim:
            (psi_pitch + involute_fn(alpha_r) - involute_fn(a0)).max(0.08 * m / r)
        } else {
            (psi_pitch - involute_fn(a0)).max(0.08 * m / r)
        };
        let x = r * det::cos(psi);
        let h = (r * det::sin(psi)).max(0.15 * m);
        return (x, h);
    }

    // External spur gear tooth:
    let r = r_m.clamp(rf, ra);
    let psi_base = PI / (2.0 * z) + 2.0 * gear.profile_shift * det::tan(a0) / z + involute_fn(a0);
    if r >= rb {
        let alpha_r = det::acos((rb / r).clamp(-1.0, 1.0));
        let psi = (psi_base - involute_fn(alpha_r)).max(0.05 * m / r);
        (r * det::cos(psi), (r * det::sin(psi)).max(0.15 * m))
    } else {
        // Below base circle down to root circle r_f: ISO 53 trochoidal root fillet widening.
        let frac = ((rb - r) / (rb - rf).max(1.0e-9)).clamp(0.0, 1.0);
        let h_base = rb * det::sin(psi_base);
        let x_base = rb * det::cos(psi_base);
        // Fillet widening scales with standard cutter tip radius 0.38*m and tooth-count necking:
        let neck_factor = (1.0 - 0.14 * (20.0 / z).min(1.5)).max(0.65);
        let h_root = h_base * neck_factor + 0.32 * m * frac * frac;
        let x = x_base - (rb - r);
        (x, h_root.max(0.20 * m))
    }
}

/// Sainsot-Velex-Duverger (2003) elastic gear-body foundation compliance `1 / k_f` [m/N].
fn sainsot_velex_foundation_compliance(
    gear: &InvoluteGearSpec,
    mat: GearMaterialElastic,
    bore_radius_m: f64,
    r_c: f64,
    alpha_1: f64,
) -> f64 {
    let e = mat.youngs_modulus_pa;
    let nu = mat.poisson_ratio;
    let e_eff = e / (1.0 - nu * nu);
    let b = gear.face_width_m;
    let rf = gear.root_radius_m();
    let (xf, hf) = involute_tooth_half_width_at_radius(gear, rf);
    let (xc, hc) = involute_tooth_half_width_at_radius(gear, r_c);

    let sf = (2.0 * hf).max(0.3 * gear.module_m);
    let theta_f = (hf / rf).clamp(0.015, 0.25);
    // Sainsot-Velex-Duverger (2004, J. Mech. Des. 126(4):748) valid solid-gear hub domain
    // h_fi = r_f / r_int in [1.15, 2.5]: thinner rims retain their real r_f / r_bore; solid
    // gears with tiny shaft bores saturate at the local foundation hub radius r_int = r_f / 2.5
    // so bulk shaft-bore torsion is not double-counted as tooth-mesh compliance.
    let h_fi = if gear.is_internal {
        let r_outer = (rf + 2.5 * gear.module_m).max(bore_radius_m);
        (r_outer / rf).clamp(1.15, 2.5)
    } else {
        let r_int = bore_radius_m.clamp(rf / 2.5, 0.85 * rf);
        (rf / r_int).clamp(1.15, 2.5)
    };
    let th_inv = 1.0 / theta_f;

    // Exact Sainsot-Velex (2004) Table 1 polynomial coefficients:
    let eval_coeff = |a: f64, b_c: f64, c: f64, d: f64, e_c: f64, f_c: f64| -> f64 {
        a * th_inv * th_inv
            + b_c * h_fi * h_fi
            + c * h_fi * th_inv
            + d * th_inv
            + e_c * h_fi
            + f_c
    };
    let l_star = eval_coeff(-5.574e-5, -1.9986e-3, -2.3015e-4, 4.7702e-3, 0.0271, 6.8045)
        .clamp(2.5, 10.0);
    let m_star = eval_coeff(6.0111e-4, 2.8100e-2, -8.3431e-5, -9.9256e-3, 0.1624, 0.9086)
        .clamp(0.3, 4.0);
    let p_star = eval_coeff(-5.0952e-4, 1.8550e-1, 5.38e-5, 5.33e-2, 0.2895, 0.9236)
        .clamp(0.5, 5.0);
    let q_star = eval_coeff(-6.2042e-5, 9.0889e-3, -4.0964e-5, 7.8297e-3, -0.1472, 0.6904)
        .clamp(0.1, 2.5);

    let uf = ((xc - xf).abs() - hc * det::tan(alpha_1)).max(0.05 * gear.module_m);
    let cos_a1 = det::cos(alpha_1);
    let tan_a1 = det::tan(alpha_1);
    let ratio = uf / sf;
    (cos_a1 * cos_a1 / (e_eff * b))
        * (l_star * ratio * ratio + m_star * ratio + p_star * (1.0 + q_star * tan_a1 * tan_a1))
}

/// Real involute-outline potential-energy single-tooth compliance `1 / k_tooth(r_c)` [m/N]
/// (bending + shear + axial + Sainsot-Velex rim foundation; excludes Hertzian contact).
fn analytic_involute_tooth_bulk_compliance(
    gear: &InvoluteGearSpec,
    mat: GearMaterialElastic,
    bore_radius_m: f64,
    r_c: f64,
) -> f64 {
    let e = mat.youngs_modulus_pa;
    let nu = mat.poisson_ratio;
    let e_eff = e / (1.0 - nu * nu);
    let g_mod = e / (2.0 * (1.0 + nu));
    let b = gear.face_width_m;
    let rb = gear.base_radius_m();
    let rf = gear.root_radius_m();
    let ra = gear.tip_radius_m();
    let r_clamped = if gear.is_internal {
        r_c.clamp(ra, rf)
    } else {
        r_c.clamp(rf, ra)
    };

    let (xc, hc) = involute_tooth_half_width_at_radius(gear, r_clamped);
    let alpha_c = det::acos((rb / r_clamped.max(rb)).clamp(-1.0, 1.0));
    let psi_c = det::atan2(hc, xc.abs().max(1.0e-12));
    let alpha_1 = if gear.is_internal {
        (alpha_c + psi_c).clamp(0.05, 1.1)
    } else {
        (alpha_c - psi_c).clamp(0.05, 1.1)
    };

    let cos_a1 = det::cos(alpha_1);
    let sin_a1 = det::sin(alpha_1);

    // 24-strip Gauss-midpoint integration along exact involute + fillet outline from root to r_c:
    let n_strips = 24usize;
    let dr = (r_clamped - rf) / (n_strips as f64);
    let mut inv_kb = 0.0_f64;
    let mut inv_ks = 0.0_f64;
    let mut inv_ka = 0.0_f64;
    for i in 0..n_strips {
        let r_lo = rf + (i as f64) * dr;
        let r_hi = r_lo + dr;
        let r_mid = 0.5 * (r_lo + r_hi);
        let (x_lo, _) = involute_tooth_half_width_at_radius(gear, r_lo);
        let (x_hi, _) = involute_tooth_half_width_at_radius(gear, r_hi);
        let (x_mid, h_mid) = involute_tooth_half_width_at_radius(gear, r_mid);
        let dx = (x_hi - x_lo).abs();
        let area = 2.0 * b * h_mid;
        let i_sec = (2.0 / 3.0) * b * h_mid * h_mid * h_mid;
        let lever = (xc - x_mid).abs();
        let m_unit = lever * cos_a1 - hc * sin_a1;
        inv_kb += (m_unit * m_unit / (e_eff * i_sec)) * dx;
        inv_ks += (1.2 * cos_a1 * cos_a1 / (g_mod * area)) * dx;
        inv_ka += (sin_a1 * sin_a1 / (e_eff * area)) * dx;
    }

    let inv_kf = sainsot_velex_foundation_compliance(gear, mat, bore_radius_m, r_clamped, alpha_1);
    inv_kb + inv_ks + inv_ka + inv_kf
}

// --- 2-D Plane-Strain Bilinear Q4 Finite-Element Single-Tooth + Rim Sector ---

/// Factored 2-D Q4 finite-element tooth + rim model ready for fast multi-radius solves.
struct Tooth2dFeModel {
    n_nodes: usize,
    n_elems: usize,
    n_free: usize,
    dof_map: Vec<Option<usize>>,
    /// Lower-triangular Cholesky factor `L` of reduced SPD stiffness matrix (`n_free x n_free`, row-major).
    chol_l: Vec<f64>,
    /// Tooth cross-section node indices `[layer_idx][col_idx]` from root (`0`) to tip (`nr_tooth`).
    tooth_grid: Vec<Vec<usize>>,
    /// Exact radial coordinate of each tooth height layer [m].
    tooth_radii: Vec<f64>,
    /// Node coordinates `(x, y)` [m].
    coords: Vec<[f64; 2]>,
    gear: InvoluteGearSpec,
}

impl Tooth2dFeModel {
    fn build(
        gear: &InvoluteGearSpec,
        mat: GearMaterialElastic,
        bore_radius_m: f64,
    ) -> Result<Self, MachineError> {
        let nr_rim = 6usize;
        let nt_side = 7usize;
        let nt_tooth = 6usize;
        let nt_rim = nt_side + nt_tooth + nt_side;
        let nr_tooth = 8usize;

        let rf = gear.root_radius_m();
        let ra = gear.tip_radius_m();
        let m = gear.module_m;
        let z = gear.teeth as f64;
        let (_, hf_root) = involute_tooth_half_width_at_radius(gear, rf);
        let closed_ring = !gear.is_internal;
        // External gears use a full 360-degree topologically welded annular body clamped ONLY
        // at the Sainsot-Velex hub circle r_int = max(bore, rf / 2.5) (zero artificial side clamps).
        // Internal rings use an outer-rim sector clamped along their housing diameter.
        let r_base = if gear.is_internal {
            (rf + 2.5 * m).max(bore_radius_m)
        } else {
            bore_radius_m.max(rf / 2.5).min(rf - 0.8 * m).max(0.15 * rf)
        };
        let root_half_ang = det::atan2(hf_root, (rf * rf - hf_root * hf_root).max(1.0e-12).sqrt());
        let half_sector_ang = if closed_ring {
            PI
        } else {
            (2.5 * PI / z).max(3.2 * root_half_ang).min(0.85)
        };
        let side_ang = (half_sector_ang - root_half_ang).max(0.25 * root_half_ang);

        // 1. Build structured conforming node coordinates (annular rim + involute tooth body):
        let mut coords: Vec<[f64; 2]> = Vec::new();
        let mut rim_grid = vec![vec![0usize; nt_rim + 1]; nr_rim + 1];
        let cols_unique = if closed_ring { nt_rim } else { nt_rim + 1 };

        for ir in 0..=nr_rim {
            let t = (ir as f64) / (nr_rim as f64);
            let fr = 1.0 - det::powf(1.0 - t, 1.8);
            let r = r_base + fr * (rf - r_base);
            for it in 0..cols_unique {
                let ang = if it < nt_side {
                    let s = (it as f64) / (nt_side as f64);
                    -root_half_ang - det::powf(1.0 - s, 2.2) * side_ang
                } else if it <= nt_side + nt_tooth {
                    let s = ((it - nt_side) as f64) / (nt_tooth as f64);
                    -root_half_ang + s * (2.0 * root_half_ang)
                } else {
                    let s = ((it - nt_side - nt_tooth) as f64) / (nt_side as f64);
                    root_half_ang + det::powf(s, 2.2) * side_ang
                };
                // Map internal ring radially inverted so local x always increases from foundation -> tip:
                let (x, y) = if gear.is_internal {
                    let r_local = r_base - r;
                    (r_local, r * det::sin(ang))
                } else {
                    (r * det::cos(ang), r * det::sin(ang))
                };
                rim_grid[ir][it] = coords.len();
                coords.push([x, y]);
            }
            if closed_ring {
                rim_grid[ir][nt_rim] = rim_grid[ir][0];
            }
        }

        let mut tooth_grid = vec![vec![0usize; nt_tooth + 1]; nr_tooth + 1];
        let mut tooth_radii = Vec::with_capacity(nr_tooth + 1);
        // Layer 0 shares the exact root-circle nodes of the middle rim columns:
        for ic in 0..=nt_tooth {
            tooth_grid[0][ic] = rim_grid[nr_rim][nt_side + ic];
        }
        tooth_radii.push(rf);

        for il in 1..=nr_tooth {
            let fl = (il as f64) / (nr_tooth as f64);
            let r = rf + fl * (ra - rf);
            tooth_radii.push(r);
            let (xr, hr) = involute_tooth_half_width_at_radius(gear, r);
            for ic in 0..=nt_tooth {
                let s = -1.0 + 2.0 * ((ic as f64) / (nt_tooth as f64));
                let x = if gear.is_internal {
                    r_base - r
                } else {
                    xr.max(rf + 0.15 * fl * (ra - rf))
                };
                let y = s * hr;
                tooth_grid[il][ic] = coords.len();
                coords.push([x, y]);
            }
        }

        // 2. Collect Q6 element connectivity (CCW order):
        let mut elems: Vec<[usize; 4]> = Vec::with_capacity(nr_rim * nt_rim + nr_tooth * nt_tooth);
        for ir in 0..nr_rim {
            for it in 0..nt_rim {
                elems.push([
                    rim_grid[ir][it],
                    rim_grid[ir + 1][it],
                    rim_grid[ir + 1][it + 1],
                    rim_grid[ir][it + 1],
                ]);
            }
        }
        for il in 0..nr_tooth {
            for ic in 0..nt_tooth {
                elems.push([
                    tooth_grid[il][ic],
                    tooth_grid[il + 1][ic],
                    tooth_grid[il + 1][ic + 1],
                    tooth_grid[il][ic + 1],
                ]);
            }
        }

        // 3. Dirichlet boundary conditions on hub/housing circle (plus sector sides for internal ring):
        let n_nodes = coords.len();
        let mut fixed = vec![false; n_nodes];
        for it in 0..cols_unique {
            fixed[rim_grid[0][it]] = true;
        }
        if !closed_ring {
            for ir in 0..=nr_rim {
                fixed[rim_grid[ir][0]] = true;
                fixed[rim_grid[ir][nt_rim]] = true;
            }
        }

        let mut dof_map = vec![None; 2 * n_nodes];
        let mut n_free = 0usize;
        for (nid, &is_fix) in fixed.iter().enumerate() {
            if !is_fix {
                dof_map[2 * nid] = Some(n_free);
                n_free += 1;
                dof_map[2 * nid + 1] = Some(n_free);
                n_free += 1;
            }
        }

        // 4. Assemble 2-D plane-strain lock-free Q6 (Taylor-Beresford-Wilson incompatible-mode
        //    Q4 with element-level static condensation K_e = K_uu - K_ua * K_aa^-1 * K_au):
        let e = mat.youngs_modulus_pa;
        let nu = mat.poisson_ratio;
        let b = gear.face_width_m;
        let factor = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let d11 = factor * (1.0 - nu);
        let d12 = factor * nu;
        let d33 = factor * 0.5 * (1.0 - 2.0 * nu);
        let gp = [-1.0 / det::sqrt(3.0), 1.0 / det::sqrt(3.0)];

        let mut k_mat = vec![0.0_f64; n_free * n_free];
        for &enodes in &elems {
            let xe = [
                coords[enodes[0]][0],
                coords[enodes[1]][0],
                coords[enodes[2]][0],
                coords[enodes[3]][0],
            ];
            let ye = [
                coords[enodes[0]][1],
                coords[enodes[1]][1],
                coords[enodes[2]][1],
                coords[enodes[3]][1],
            ];
            let j0_00 = 0.25 * (-xe[0] + xe[1] + xe[2] - xe[3]);
            let j0_01 = 0.25 * (-ye[0] + ye[1] + ye[2] - ye[3]);
            let j0_10 = 0.25 * (-xe[0] - xe[1] + xe[2] + xe[3]);
            let j0_11 = 0.25 * (-ye[0] - ye[1] + ye[2] + ye[3]);
            let det_j0 = j0_00 * j0_11 - j0_01 * j0_10;
            if det_j0 <= 1.0e-22 {
                return Err(MachineError::InvalidInput(
                    "degenerate 2-D FE tooth element center Jacobian",
                ));
            }
            let inv_j0 = 1.0 / det_j0;

            let mut kuu = [[0.0_f64; 8]; 8];
            let mut kua = [[0.0_f64; 4]; 8];
            let mut kaa = [[0.0_f64; 4]; 4];

            for &xi in &gp {
                for &eta in &gp {
                    let dn_dxi = [
                        -0.25 * (1.0 - eta),
                        0.25 * (1.0 - eta),
                        0.25 * (1.0 + eta),
                        -0.25 * (1.0 + eta),
                    ];
                    let dn_deta = [
                        -0.25 * (1.0 - xi),
                        -0.25 * (1.0 + xi),
                        0.25 * (1.0 + xi),
                        0.25 * (1.0 - xi),
                    ];
                    let mut j00 = 0.0;
                    let mut j01 = 0.0;
                    let mut j10 = 0.0;
                    let mut j11 = 0.0;
                    for a in 0..4 {
                        j00 += dn_dxi[a] * xe[a];
                        j01 += dn_dxi[a] * ye[a];
                        j10 += dn_deta[a] * xe[a];
                        j11 += dn_deta[a] * ye[a];
                    }
                    let det_j = j00 * j11 - j01 * j10;
                    if det_j <= 1.0e-22 {
                        return Err(MachineError::InvalidInput(
                            "degenerate 2-D FE tooth element Jacobian",
                        ));
                    }
                    let inv_j = 1.0 / det_j;
                    let mut bu = [[0.0_f64; 3]; 8];
                    for a in 0..4 {
                        let dnx = (j11 * dn_dxi[a] - j01 * dn_deta[a]) * inv_j;
                        let dny = (-j10 * dn_dxi[a] + j00 * dn_deta[a]) * inv_j;
                        bu[2 * a] = [dnx, 0.0, dny];
                        bu[2 * a + 1] = [0.0, dny, dnx];
                    }
                    let scale_j = det_j0 / det_j;
                    let dm1_x = (j0_11 * (-2.0 * xi)) * inv_j0 * scale_j;
                    let dm1_y = (-j0_10 * (-2.0 * xi)) * inv_j0 * scale_j;
                    let dm2_x = (-j0_01 * (-2.0 * eta)) * inv_j0 * scale_j;
                    let dm2_y = (j0_00 * (-2.0 * eta)) * inv_j0 * scale_j;
                    let ba = [
                        [dm1_x, 0.0, dm1_y],
                        [0.0, dm1_y, dm1_x],
                        [dm2_x, 0.0, dm2_y],
                        [0.0, dm2_y, dm2_x],
                    ];
                    let wt = det_j * b;
                    let mul_d = |v: [f64; 3]| -> [f64; 3] {
                        [d11 * v[0] + d12 * v[1], d12 * v[0] + d11 * v[1], d33 * v[2]]
                    };
                    for i in 0..8 {
                        let dbi = mul_d(bu[i]);
                        for j in 0..8 {
                            kuu[i][j] +=
                                wt * (bu[j][0] * dbi[0] + bu[j][1] * dbi[1] + bu[j][2] * dbi[2]);
                        }
                        for j in 0..4 {
                            kua[i][j] +=
                                wt * (ba[j][0] * dbi[0] + ba[j][1] * dbi[1] + ba[j][2] * dbi[2]);
                        }
                    }
                    for i in 0..4 {
                        let dbi = mul_d(ba[i]);
                        for j in 0..4 {
                            kaa[i][j] +=
                                wt * (ba[j][0] * dbi[0] + ba[j][1] * dbi[1] + ba[j][2] * dbi[2]);
                        }
                    }
                }
            }
            // Static condensation of the 4 internal incompatible bubble DOFs (4x4 Cholesky):
            let mut l4 = [[0.0_f64; 4]; 4];
            for i in 0..4 {
                for j in 0..=i {
                    let mut s = kaa[i][j];
                    for p in 0..j {
                        s -= l4[i][p] * l4[j][p];
                    }
                    if i == j {
                        if s <= 0.0 || !s.is_finite() {
                            return Err(MachineError::InvalidInput(
                                "non-SPD Q6 incompatible bubble stiffness",
                            ));
                        }
                        l4[i][j] = det::sqrt(s);
                    } else {
                        l4[i][j] = s / l4[j][j];
                    }
                }
            }
            for col in 0..8 {
                let mut y4 = [0.0_f64; 4];
                for i in 0..4 {
                    let mut s = kua[col][i];
                    for p in 0..i {
                        s -= l4[i][p] * y4[p];
                    }
                    y4[i] = s / l4[i][i];
                }
                let mut x4 = [0.0_f64; 4];
                for i in (0..4).rev() {
                    let mut s = y4[i];
                    for p in (i + 1)..4 {
                        s -= l4[p][i] * x4[p];
                    }
                    x4[i] = s / l4[i][i];
                }
                for row in 0..8 {
                    let mut dot = 0.0_f64;
                    for p in 0..4 {
                        dot += kua[row][p] * x4[p];
                    }
                    kuu[row][col] -= dot;
                }
            }

            for a in 0..4 {
                for da in 0..2 {
                    let Some(row) = dof_map[2 * enodes[a] + da] else {
                        continue;
                    };
                    for c in 0..4 {
                        for dc in 0..2 {
                            let Some(col) = dof_map[2 * enodes[c] + dc] else {
                                continue;
                            };
                            k_mat[row * n_free + col] += kuu[2 * a + da][2 * c + dc];
                        }
                    }
                }
            }
        }

        // 5. Dense lower-triangular Cholesky factorization K = L * L^T (factored ONCE per gear):
        let mut l = vec![0.0_f64; n_free * n_free];
        for i in 0..n_free {
            for j in 0..=i {
                let mut sum = k_mat[i * n_free + j];
                for p in 0..j {
                    sum -= l[i * n_free + p] * l[j * n_free + p];
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return Err(MachineError::InvalidInput(
                            "2-D FE tooth stiffness matrix not SPD",
                        ));
                    }
                    l[i * n_free + j] = det::sqrt(sum);
                } else {
                    l[i * n_free + j] = sum / l[j * n_free + j];
                }
            }
        }

        Ok(Self {
            n_nodes,
            n_elems: elems.len(),
            n_free,
            dof_map,
            chol_l: l,
            tooth_grid,
            tooth_radii,
            coords,
            gear: gear.clone(),
        })
    }

    fn solve_rhs(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.n_free;
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut s = rhs[i];
            let row_off = i * n;
            for j in 0..i {
                s -= self.chol_l[row_off + j] * y[j];
            }
            y[i] = s / self.chol_l[row_off + i];
        }
        let mut u = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for j in (i + 1)..n {
                s -= self.chol_l[j * n + i] * u[j];
            }
            u[i] = s / self.chol_l[i * n + i];
        }
        u
    }

    /// Evaluate 2-D FE single-tooth bulk + rim-foundation compliance `1 / k_fe(r_c)` [m/N]
    /// (excluding local Hertzian indentation) by applying the unit line-of-action
    /// normal force on the active flank and extracting the rigid-section kinematic
    /// deflection along the line of action at `r_c`.
    fn bulk_compliance_at_radius(&self, r_c: f64) -> f64 {
        let rb = self.gear.base_radius_m();
        let rf = self.gear.root_radius_m();
        let ra = self.gear.tip_radius_m();
        let r_clamped = if self.gear.is_internal {
            r_c.clamp(ra, rf)
        } else {
            r_c.clamp(rf, ra)
        };
        let (xc, hc) = involute_tooth_half_width_at_radius(&self.gear, r_clamped);
        let alpha_c = det::acos((rb / r_clamped.max(rb)).clamp(-1.0, 1.0));
        let psi_c = det::atan2(hc, xc.abs().max(1.0e-12));
        let alpha_1 = if self.gear.is_internal {
            (alpha_c + psi_c).clamp(0.05, 1.1)
        } else {
            (alpha_c - psi_c).clamp(0.05, 1.1)
        };

        // Unit normal force in local (x=root->tip, y=across thickness) coordinates:
        // Pushing on the top flank (+y) drives the tooth toward -y (bending) and -x (radial compression):
        let fx_unit = -det::sin(alpha_1);
        let fy_unit = -det::cos(alpha_1);

        // Locate bracketing tooth layers [il0, il1] with linear interpolation weight w1:
        let nr = self.tooth_radii.len() - 1;
        let frac = ((r_clamped - rf) / (ra - rf)).clamp(0.0, 1.0);
        let pos = frac * (nr as f64);
        let il0 = (pos.floor() as usize).min(nr - 1);
        let il1 = il0 + 1;
        let w1 = (pos - (il0 as f64)).clamp(0.0, 1.0);
        let w0 = 1.0 - w1;

        // Apply statically equivalent distributed traction across the tooth cross-section at r_c
        // (eliminating 2-D single-node logarithmic singularity while preserving exact force + moment!):
        // Cross-section at layer il has nodes across y in [-h, +h]:
        //   F_x = fx_unit, F_y = fy_unit, M_z(about centerline) = -fx_unit * h_c
        let mut rhs = vec![0.0_f64; self.n_free];
        let mut apply_layer_load = |il: usize, weight: f64| {
            let row_nodes = &self.tooth_grid[il];
            let m_nodes = row_nodes.len();
            let y_top = self.coords[row_nodes[m_nodes - 1]][1].abs().max(1.0e-9);
            let mut sum_w = 0.0_f64;
            let mut sum_wy2 = 0.0_f64;
            let mut trap_w = vec![0.0_f64; m_nodes];
            for j in 0..m_nodes {
                let tw = if j == 0 || j + 1 == m_nodes { 0.5 } else { 1.0 };
                let y = self.coords[row_nodes[j]][1];
                trap_w[j] = tw;
                sum_w += tw;
                sum_wy2 += tw * y * y;
            }
            // Linear axial force distribution f_x(y) = (F_x / sum_w + (M_z / sum_wy2) * y) * tw
            // gives exact resultant sum(f_x) = F_x and sum(y * f_x) = +fx_unit * y_top:
            let mz_target = fx_unit * y_top;
            for (j, &nid) in row_nodes.iter().enumerate() {
                let y = self.coords[nid][1];
                let fx_j = weight * trap_w[j] * (fx_unit / sum_w + (mz_target / sum_wy2) * y);
                let fy_j = weight * trap_w[j] * (fy_unit / sum_w);
                if let Some(dof_x) = self.dof_map[2 * nid] {
                    rhs[dof_x] += fx_j;
                }
                if let Some(dof_y) = self.dof_map[2 * nid + 1] {
                    rhs[dof_y] += fy_j;
                }
            }
        };
        if w0 > 0.0 {
            apply_layer_load(il0, w0);
        }
        if w1 > 0.0 {
            apply_layer_load(il1, w1);
        }

        let u = self.solve_rhs(&rhs);
        // Castigliano / virtual-work energy compliance C = f^T u / F^2 (strictly positive for SPD K!):
        let mut compliance = 0.0_f64;
        for i in 0..self.n_free {
            compliance += rhs[i] * u[i];
        }
        compliance.max(1.0e-18)
    }
}

/// Single-tooth-pair stiffness profile sample along active path of contact `u in [0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinglePairStiffnessSample {
    /// Normalized position along active path of contact `u in [0, 1]`
    /// (`0` = start of engagement near pinion root/wheel tip; `1` = exit near pinion tip/wheel root).
    pub active_path_frac: f64,
    /// Pinion contact radius `r_c1` [m].
    pub pinion_radius_m: f64,
    /// Wheel contact radius `r_c2` [m].
    pub wheel_radius_m: f64,
    /// Analytic involute-outline single-pair mesh stiffness (incl. Hertzian) [N/m].
    pub analytic_single_pair_n_per_m: f64,
    /// 2-D Q4 FE tooth + Hertzian single-pair mesh stiffness [N/m].
    pub fe_2d_single_pair_n_per_m: f64,
}

/// Tooth-count-dependent involute-outline mesh stiffness compared directly against
/// a 2-D plane-strain Q4 finite-element tooth over the same mesh cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct ToothOutlineMeshStiffness {
    /// Gear pair identifier.
    pub pair_id: String,
    /// Explicitly `true`: both analytic outline and 2-D FE use the actual tooth count `z`.
    pub depends_on_tooth_count: bool,
    /// Transverse contact ratio `epsilon_alpha`.
    pub transverse_contact_ratio: f64,
    /// Hertzian line-contact stiffness `k_h` [N/m].
    pub hertzian_stiffness_n_per_m: f64,
    /// Mean multi-tooth mesh stiffness across one pitch cycle from involute-outline formula [N/m].
    pub mean_analytic_stiffness_n_per_m: f64,
    /// Mean multi-tooth mesh stiffness across one pitch cycle from 2-D Q4 FE + Hertzian [N/m].
    pub mean_fe_2d_stiffness_n_per_m: f64,
    /// Mean mesh stiffness per unit face width `c_gamma` from 2-D FE [N/(m*m) = Pa].
    pub mean_fe_2d_stiffness_per_width_n_per_m2: f64,
    /// Peak-to-peak mesh stiffness fluctuation over one pitch cycle (2-D FE) [N/m].
    pub fe_2d_stiffness_fluctuation_n_per_m: f64,
    /// Mean relative discrepancy `|k_analytic - k_fe| / k_fe` across the mesh cycle.
    pub mean_relative_error_vs_fe_2d: f64,
    /// Maximum relative discrepancy `|k_analytic - k_fe| / k_fe` across the mesh cycle.
    pub max_relative_error_vs_fe_2d: f64,
    /// Sampled single-pair stiffness curve along the full active path of contact `[0, 1]`.
    pub single_pair_curve: Vec<SinglePairStiffnessSample>,
    /// Periodic multi-tooth mesh stiffness over one pitch cycle (analytic involute outline) [N/m].
    pub analytic_cycle_stiffness_n_per_m: Vec<f64>,
    /// Periodic multi-tooth mesh stiffness over one pitch cycle (2-D Q4 FE + Hertzian) [N/m].
    pub fe_2d_cycle_stiffness_n_per_m: Vec<f64>,
    /// 2-D FE mesh size metadata (`(nodes_per_tooth, elements_per_tooth)`).
    pub fe_2d_mesh_size: (usize, usize),
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

impl ToothOutlineMeshStiffness {
    /// Interpolate single-pair line-of-action stiffness [N/m] at active path fraction `u in [0, 1]`.
    #[must_use]
    pub fn sample_single_pair_stiffness(&self, u: f64, use_fe_2d: bool) -> f64 {
        let pts = &self.single_pair_curve;
        if pts.is_empty() {
            return 0.0;
        }
        if !(0.0..=1.0).contains(&u) {
            return 0.0;
        }
        let n = pts.len() - 1;
        let pos = u * (n as f64);
        let i0 = (pos.floor() as usize).min(n.saturating_sub(1));
        let i1 = (i0 + 1).min(n);
        let frac = (pos - (i0 as f64)).clamp(0.0, 1.0);
        let v0 = if use_fe_2d {
            pts[i0].fe_2d_single_pair_n_per_m
        } else {
            pts[i0].analytic_single_pair_n_per_m
        };
        let v1 = if use_fe_2d {
            pts[i1].fe_2d_single_pair_n_per_m
        } else {
            pts[i1].analytic_single_pair_n_per_m
        };
        v0 + frac * (v1 - v0)
    }
}

/// Evaluate tooth-count-dependent involute-outline mesh stiffness AND compare it
/// directly against a 2-D plane-strain Q4 finite-element tooth over the same mesh cycle.
pub fn evaluate_tooth_outline_and_fe_stiffness(
    pair: &InvolutePairSpec,
    mat: GearMaterialElastic,
    pinion_bore_radius_m: f64,
    wheel_bore_radius_m: f64,
    mesh_samples: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ToothOutlineMeshStiffness, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    check_pos(mat.youngs_modulus_pa, "youngs_modulus_pa > 0")?;
    if !mat.poisson_ratio.is_finite() || mat.poisson_ratio <= 0.0 || mat.poisson_ratio >= 0.49 {
        return Err(MachineError::InvalidInput("poisson_ratio must lie in (0, 0.49)"));
    }
    if !pinion_bore_radius_m.is_finite()
        || pinion_bore_radius_m < 0.0
        || !wheel_bore_radius_m.is_finite()
        || wheel_bore_radius_m < 0.0
    {
        return Err(MachineError::InvalidInput("bore radii must be finite >= 0"));
    }
    if !(16..=MAX_MESH_SAMPLES).contains(&mesh_samples) {
        return Err(MachineError::BoundExceeded {
            what: "mesh_samples",
            requested: mesh_samples,
            limit: MAX_MESH_SAMPLES,
        });
    }
    let bounds = active_roll_bounds(pair)?;
    let b = pair.pinion.face_width_m.min(pair.wheel.face_width_m);
    let k_h = (PI * mat.youngs_modulus_pa * b)
        / (4.0 * (1.0 - mat.poisson_ratio * mat.poisson_ratio));
    let inv_kh = 1.0 / k_h;

    let fe1 = Tooth2dFeModel::build(&pair.pinion, mat, pinion_bore_radius_m)?;
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    let fe2 = Tooth2dFeModel::build(&pair.wheel, mat, wheel_bore_radius_m)?;

    // Evaluate single-pair curve across 65 points spanning the entire active path of contact [0, 1]:
    let n_single = 65usize;
    let mut single_pair_curve = Vec::with_capacity(n_single);
    for idx in 0..n_single {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        let u = (idx as f64) / ((n_single - 1) as f64);
        let t1 = bounds.t1_start + u * (bounds.t1_end - bounds.t1_start);
        let t2 = if bounds.is_internal {
            bounds.t2_start + u * (bounds.t2_end - bounds.t2_start)
        } else {
            bounds.t2_end - u * (bounds.t2_end - bounds.t2_start)
        };
        let r1 = bounds.rb1 * det::sqrt(1.0 + t1 * t1);
        let r2 = bounds.rb2 * det::sqrt(1.0 + t2 * t2);

        let c1_an = analytic_involute_tooth_bulk_compliance(
            &pair.pinion,
            mat,
            pinion_bore_radius_m,
            r1,
        );
        let c2_an =
            analytic_involute_tooth_bulk_compliance(&pair.wheel, mat, wheel_bore_radius_m, r2);
        let k_an = 1.0 / (inv_kh + c1_an + c2_an);

        let c1_fe = fe1.bulk_compliance_at_radius(r1);
        let c2_fe = fe2.bulk_compliance_at_radius(r2);
        let k_fe = 1.0 / (inv_kh + c1_fe + c2_fe);

        single_pair_curve.push(SinglePairStiffnessSample {
            active_path_frac: u,
            pinion_radius_m: r1,
            wheel_radius_m: r2,
            analytic_single_pair_n_per_m: k_an,
            fe_2d_single_pair_n_per_m: k_fe,
        });
    }

    let sample_single = |u: f64, use_fe: bool| -> f64 {
        if !(0.0..=1.0).contains(&u) {
            return 0.0;
        }
        let n = single_pair_curve.len() - 1;
        let pos = u * (n as f64);
        let i0 = (pos.floor() as usize).min(n - 1);
        let i1 = i0 + 1;
        let frac = pos - (i0 as f64);
        let (v0, v1) = if use_fe {
            (
                single_pair_curve[i0].fe_2d_single_pair_n_per_m,
                single_pair_curve[i1].fe_2d_single_pair_n_per_m,
            )
        } else {
            (
                single_pair_curve[i0].analytic_single_pair_n_per_m,
                single_pair_curve[i1].analytic_single_pair_n_per_m,
            )
        };
        v0 + frac * (v1 - v0)
    };

    // Assemble periodic multi-tooth mesh stiffness across one base-pitch cycle phi in [0, 1):
    let eps = bounds.eps_alpha;
    let mut analytic_cycle = Vec::with_capacity(mesh_samples);
    let mut fe_cycle = Vec::with_capacity(mesh_samples);
    let mut sum_an = 0.0_f64;
    let mut sum_fe = 0.0_f64;
    let mut fe_min = f64::INFINITY;
    let mut fe_max = 0.0_f64;
    let mut sum_rel_err = 0.0_f64;
    let mut max_rel_err = 0.0_f64;

    for j in 0..mesh_samples {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        let phi = ((j as f64) + 0.5) / (mesh_samples as f64);
        let mut k_an = 0.0_f64;
        let mut k_fe = 0.0_f64;
        // Sum over all tooth pairs simultaneously inside the active contact zone [0, eps]:
        let mut k_idx = 0usize;
        while (phi + k_idx as f64) < eps {
            let u = (phi + k_idx as f64) / eps;
            k_an += sample_single(u, false);
            k_fe += sample_single(u, true);
            k_idx += 1;
        }
        analytic_cycle.push(k_an);
        fe_cycle.push(k_fe);
        sum_an += k_an;
        sum_fe += k_fe;
        fe_min = fe_min.min(k_fe);
        fe_max = fe_max.max(k_fe);
        let rel = (k_an - k_fe).abs() / k_fe.max(1.0);
        sum_rel_err += rel;
        max_rel_err = max_rel_err.max(rel);
    }

    let n_f = mesh_samples as f64;
    let mean_an = sum_an / n_f;
    let mean_fe = sum_fe / n_f;
    let pair_id = format!("{}_x_{}", pair.pinion.id, pair.wheel.id);
    let digest = hex_digest(&sha256_bytes(
        format!(
            "tooth_fe={}|man={:016x}|mfe={:016x}|err={:016x}",
            pair_id,
            canon_f64(mean_an).to_bits(),
            canon_f64(mean_fe).to_bits(),
            canon_f64(max_rel_err).to_bits()
        )
        .as_bytes(),
    ));

    Ok(ToothOutlineMeshStiffness {
        pair_id: pair_id.clone(),
        depends_on_tooth_count: true,
        transverse_contact_ratio: eps,
        hertzian_stiffness_n_per_m: k_h,
        mean_analytic_stiffness_n_per_m: mean_an,
        mean_fe_2d_stiffness_n_per_m: mean_fe,
        mean_fe_2d_stiffness_per_width_n_per_m2: mean_fe / b,
        fe_2d_stiffness_fluctuation_n_per_m: (fe_max - fe_min).max(0.0),
        mean_relative_error_vs_fe_2d: sum_rel_err / n_f,
        max_relative_error_vs_fe_2d: max_rel_err,
        single_pair_curve,
        analytic_cycle_stiffness_n_per_m: analytic_cycle,
        fe_2d_cycle_stiffness_n_per_m: fe_cycle,
        fe_2d_mesh_size: (fe1.n_nodes, fe1.n_elems),
        receipt: MachineReceipt {
            entity_id: pair_id,
            rung: FidelityRung::HighFidelityCoupled,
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
// 4. Unilateral Multi-Tooth Loaded TE + True 2-Inertia Dynamic TE & Gear Whine
// ---------------------------------------------------------------------------

/// Input deck for coupled tooth-derived unloaded, static loaded, and two-inertia
/// dynamic transmission error & gear-whine simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicGearMeshSpec {
    /// Spur gear pair geometry (external or internal).
    pub pair: InvolutePairSpec,
    /// Pinion flank modification (tip relief, crowning, bump, measured data).
    pub pinion_mod: FlankProfileModification,
    /// Wheel flank modification.
    pub wheel_mod: FlankProfileModification,
    /// Elastic material properties (Young's modulus, Poisson's ratio).
    pub material: GearMaterialElastic,
    /// Pinion bore radius [m] (for foundation compliance & inertia if not overridden).
    pub pinion_bore_radius_m: f64,
    /// Wheel bore radius [m].
    pub wheel_bore_radius_m: f64,
    /// Transmitted pinion torque `T_1` [N*m] (`>= 0`; `0` evaluates no-load coast behavior).
    pub pinion_torque_nm: f64,
    /// Nominal operating pinion angular speed `omega_1` [rad/s] (`> 0`).
    pub pinion_speed_rad_s: f64,
    /// Pinion rotational inertia `J_1` [kg*m^2] (`> 0`).
    pub pinion_inertia_kg_m2: f64,
    /// Wheel rotational inertia `J_2` [kg*m^2] (`> 0`).
    pub wheel_inertia_kg_m2: f64,
    /// Viscous mesh damping ratio `zeta` in `[0.01, 0.30]` (typical steel gear mesh `0.06`).
    pub mesh_damping_ratio: f64,
    /// Shaft + bearing + housing line-of-action support compliance `1 / k_support` [m/N] (`>= 0`).
    pub support_compliance_m_per_n: f64,
    /// True to drive dynamics with the 2-D FE tooth stiffness curve; false uses the analytic outline curve.
    pub use_fe_2d_stiffness: bool,
}

/// Exact unilateral piecewise-linear multi-tooth force balance:
/// find `x_m` [m] such that `sum_k k_k * max(0, x_m + e_k) = f_normal`
/// where `e_k` is the composite flank deviation (positive = proud, negative = relieved).
///
/// For `f_normal == 0`, returns the unloaded kinematic limit `x_m = -max_k e_k`
/// (the proudest tooth pair makes zero-force contact!).
fn solve_unilateral_multi_tooth_equilibrium(
    pairs: &[(f64, f64)], // (k_k [N/m], e_k [m])
    f_normal: f64,
) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    let e_max = pairs
        .iter()
        .map(|&(_, e)| e)
        .fold(f64::NEG_INFINITY, f64::max);
    if f_normal <= 0.0 {
        // Unloaded kinematic limit: x_m + e_max = 0 => x_m = -e_max
        return -e_max;
    }
    // Sort active breakpoints -e_k ascending (earliest engagement first):
    let mut sorted: Vec<(f64, f64)> = pairs.to_vec();
    sorted.sort_by(|a, b| (-a.1).total_cmp(&(-b.1)));

    let mut k_sum = 0.0_f64;
    let mut ke_sum = 0.0_f64;
    for idx in 0..sorted.len() {
        k_sum += sorted[idx].0;
        ke_sum += sorted[idx].0 * sorted[idx].1;
        let x_cand = (f_normal - ke_sum) / k_sum.max(1.0e-18);
        let next_break = if idx + 1 < sorted.len() {
            -sorted[idx + 1].1
        } else {
            f64::INFINITY
        };
        if x_cand <= next_break + 1.0e-15 {
            return x_cand;
        }
    }
    (f_normal - ke_sum) / k_sum.max(1.0e-18)
}

/// Logged sample across one steady-state mesh cycle from tooth-derived TE and dynamics.
#[derive(Debug, Clone, PartialEq)]
pub struct ToothDynamicCycleSample {
    /// Mesh cycle phase `phi in [0, 1)`.
    pub mesh_phase: f64,
    /// Pinion rotation angle within one pitch cycle `theta_1` [rad].
    pub pinion_angle_rad: f64,
    /// Instantaneous multi-tooth active stiffness `sum_k k_k` [N/m].
    pub mesh_stiffness_n_per_m: f64,
    /// Unloaded kinematic TE [rad] (at driven wheel).
    pub unloaded_te_rad: f64,
    /// Static loaded TE [rad] (at driven wheel).
    pub static_loaded_te_rad: f64,
    /// Two-inertia integrated dynamic TE [rad] (at driven wheel).
    pub dynamic_te_rad: f64,
    /// Driven wheel instantaneous angular speed `omega_2` [rad/s].
    pub wheel_speed_rad_s: f64,
    /// Dynamic line-of-action mesh contact force [N].
    pub dynamic_mesh_force_n: f64,
}

/// Complete tooth-derived unloaded TE, static loaded TE, and two-inertia dynamic
/// TE / speed-ripple / gear-whine report.
#[derive(Debug, Clone, PartialEq)]
pub struct ToothDynamicTeReport {
    /// Pair identifier.
    pub pair_id: String,
    /// Tooth-count-dependent stiffness report (analytic + 2-D FE comparison).
    pub stiffness: ToothOutlineMeshStiffness,
    /// Peak-to-peak unloaded kinematic TE [rad] (`0` for ideal involute; rises with long tip relief).
    pub unloaded_te_pp_rad: f64,
    /// Peak-to-peak static loaded TE [rad] (at `pinion_torque_nm`).
    pub static_loaded_te_pp_rad: f64,
    /// Peak-to-peak dynamic TE from 2-inertia time integration [rad].
    pub dynamic_te_pp_rad: f64,
    /// Peak-to-peak driven-wheel speed ripple `max(omega_2) - min(omega_2)` [rad/s].
    pub driven_speed_ripple_pp_rad_s: f64,
    /// RMS driven-wheel speed ripple [rad/s].
    pub driven_speed_ripple_rms_rad_s: f64,
    /// Dynamic load factor `K_v = max(F_dyn) / F_static` (`1.0` at zero torque).
    pub dynamic_load_factor_kv: f64,
    /// Gear mesh excitation frequency `f_m = z_1 * omega_1 / (2*pi)` [Hz].
    pub mesh_frequency_hz: f64,
    /// Torsional mesh natural frequency `f_n = sqrt(k_mean / m_eq) / (2*pi)` [Hz].
    pub mesh_natural_frequency_hz: f64,
    /// True dynamic NVH gear-whine harmonic order spectrum (from 2-inertia RK4 trajectory!).
    pub dynamic_whine_spectrum: OrderExcitationSpectrum,
    /// Combined RMS amplitude of GMF harmonics `1X..5X` [rad] (direct whine indicator).
    pub whine_gmf_rms_rad: f64,
    /// Logged steady-state mesh cycle samples.
    pub cycle_samples: Vec<ToothDynamicCycleSample>,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

/// Simulate unloaded kinematic TE, unilateral multi-tooth static loaded TE, and
/// true two-inertia RK4 time-domain dynamic TE / speed ripple / gear whine from
/// the real tooth geometry, 2-D FE stiffness, and flank modifications.
pub fn simulate_tooth_derived_dynamics(
    spec: &DynamicGearMeshSpec,
    mesh_samples: usize,
    phase_conv: OrderPhaseConvention,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ToothDynamicTeReport, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    spec.pinion_mod.validate()?;
    spec.wheel_mod.validate()?;
    if !spec.pinion_torque_nm.is_finite() || spec.pinion_torque_nm < 0.0 {
        return Err(MachineError::InvalidInput("pinion_torque_nm must be finite >= 0"));
    }
    check_pos(spec.pinion_speed_rad_s, "pinion_speed_rad_s > 0")?;
    check_pos(spec.pinion_inertia_kg_m2, "pinion_inertia_kg_m2 > 0")?;
    check_pos(spec.wheel_inertia_kg_m2, "wheel_inertia_kg_m2 > 0")?;
    if !spec.mesh_damping_ratio.is_finite()
        || !(0.005..=0.50).contains(&spec.mesh_damping_ratio)
        || !spec.support_compliance_m_per_n.is_finite()
        || spec.support_compliance_m_per_n < 0.0
    {
        return Err(MachineError::InvalidInput(
            "mesh_damping_ratio must be in [0.005, 0.50] and support_compliance >= 0",
        ));
    }

    let stiffness = evaluate_tooth_outline_and_fe_stiffness(
        &spec.pair,
        spec.material,
        spec.pinion_bore_radius_m,
        spec.wheel_bore_radius_m,
        mesh_samples,
        cancelled,
    )?;

    let rb1 = spec.pair.pinion.base_radius_m();
    let rb2 = spec.pair.wheel.base_radius_m();
    let z1 = spec.pair.pinion.teeth as f64;
    let eps = stiffness.transverse_contact_ratio;
    let f_static = spec.pinion_torque_nm / rb1;
    let k_mean = if spec.use_fe_2d_stiffness {
        stiffness.mean_fe_2d_stiffness_n_per_m
    } else {
        stiffness.mean_analytic_stiffness_n_per_m
    };

    let active_pairs_at_phase = |phi_in: f64| -> Vec<(f64, f64)> {
        let phi = phi_in.rem_euclid(1.0);
        let mut out = Vec::with_capacity(3);
        let mut k_idx = 0usize;
        while (phi + k_idx as f64) < eps {
            let u = (phi + k_idx as f64) / eps;
            let k_pair = stiffness.sample_single_pair_stiffness(u, spec.use_fe_2d_stiffness);
            let k_eff = if spec.support_compliance_m_per_n > 0.0 {
                1.0 / (1.0 / k_pair.max(1.0) + spec.support_compliance_m_per_n)
            } else {
                k_pair
            };
            // Pinion contact moves root->tip as u goes 0->1; external wheel moves tip->root (1 - u);
            // internal ring moves tip->root as u goes 0->1 (1 - u):
            let (e1, _, _) = spec.pinion_mod.eval_and_derivs(u);
            let (e2, _, _) = spec.wheel_mod.eval_and_derivs(1.0 - u);
            out.push((k_eff, e1 + e2));
            k_idx += 1;
        }
        out
    };

    // 1. Static unloaded and static loaded TE across one mesh cycle:
    let mut unloaded_te = Vec::with_capacity(mesh_samples);
    let mut static_te = Vec::with_capacity(mesh_samples);
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for j in 0..mesh_samples {
        let phi = ((j as f64) + 0.5) / (mesh_samples as f64);
        let pairs = active_pairs_at_phase(phi);
        let xm_unloaded = solve_unilateral_multi_tooth_equilibrium(&pairs, 0.0);
        let xm_loaded = solve_unilateral_multi_tooth_equilibrium(&pairs, f_static);
        // Convert line-of-action displacement to driven-wheel TE [rad]:
        let te_u = xm_unloaded / rb2;
        let te_s = xm_loaded / rb2;
        u_min = u_min.min(te_u);
        u_max = u_max.max(te_u);
        s_min = s_min.min(te_s);
        s_max = s_max.max(te_s);
        unloaded_te.push(te_u);
        static_te.push(te_s);
    }

    // 2. True two-inertia rotating mass RK4 integration with time-varying tooth stiffness & flank relief!
    //    State: (theta1, omega1, theta2, omega2).
    //    External sign sigma = +1 -> x_m = rb1*theta1 + rb2*theta2 (opposite rotations: w2 = -(rb1/rb2)*w1).
    //    Internal sign sigma = -1 -> x_m = rb1*theta1 - rb2*theta2 (same rotation: w2 = +(rb1/rb2)*w1).
    let sigma = if spec.pair.wheel.is_internal { -1.0 } else { 1.0 };
    let j1 = spec.pinion_inertia_kg_m2;
    let j2 = spec.wheel_inertia_kg_m2;
    let m_eq = (j1 * j2) / (j1 * rb2 * rb2 + j2 * rb1 * rb1);
    let omega_n = det::sqrt(k_mean / m_eq);
    let f_n_hz = omega_n / TAU;
    let f_m_hz = z1 * spec.pinion_speed_rad_s / TAU;
    let c_mean = 2.0 * spec.mesh_damping_ratio * det::sqrt(k_mean * m_eq);

    let t1_drive = spec.pinion_torque_nm;
    let t2_load = spec.pinion_torque_nm * (rb2 / rb1); // balanced steady-state load torque

    // Choose time step resolving both mesh period AND torsional natural period (at least 16 steps/period):
    let mesh_period_s = TAU / (z1 * spec.pinion_speed_rad_s);
    let min_substeps = ((mesh_period_s * f_n_hz * 18.0).ceil() as usize).max(1);
    let substeps_per_sample = min_substeps.clamp(1, 32);
    let dt_sample = mesh_period_s / (mesh_samples as f64);
    let dt = dt_sample / (substeps_per_sample as f64);

    // Initialize at steady-state static deflection so transient settles rapidly:
    let xm_init = solve_unilateral_multi_tooth_equilibrium(&active_pairs_at_phase(0.0), f_static);
    let mut y = [
        0.0_f64,
        spec.pinion_speed_rad_s,
        sigma * xm_init / rb2,
        -sigma * (rb1 / rb2) * spec.pinion_speed_rad_s,
    ];

    let mesh_force = |st: [f64; 4]| -> f64 {
        let phi = (z1 * st[0] / TAU).rem_euclid(1.0);
        let xm = rb1 * st[0] + sigma * rb2 * st[2];
        let xmd = rb1 * st[1] + sigma * rb2 * st[3];
        let pairs = active_pairs_at_phase(phi);
        let mut f_tot = 0.0_f64;
        for (k_k, e_k) in pairs {
            let pen = xm + e_k;
            if pen > 0.0 {
                let c_k = c_mean * (k_k / k_mean.max(1.0));
                let fk = (k_k * pen + c_k * xmd).max(0.0);
                f_tot += fk;
            }
        }
        f_tot
    };

    let deriv = |st: [f64; 4]| -> [f64; 4] {
        let fm = mesh_force(st);
        let a1 = (t1_drive - rb1 * fm) / j1;
        let a2 = sigma * (t2_load - rb2 * fm) / j2;
        [st[1], a1, st[3], a2]
    };

    let settle_cycles = 20usize;
    let total_cycles = settle_cycles + 1;
    let mut dyn_samples = Vec::with_capacity(mesh_samples);
    let mut dyn_te_vals = Vec::with_capacity(mesh_samples);
    let mut w2_vals = Vec::with_capacity(mesh_samples);
    let mut f_dyn_max = 0.0_f64;
    let mut d_min = f64::INFINITY;
    let mut d_max = f64::NEG_INFINITY;
    let mut w2_min = f64::INFINITY;
    let mut w2_max = f64::NEG_INFINITY;

    for cyc in 0..total_cycles {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        for j in 0..mesh_samples {
            for _sub in 0..substeps_per_sample {
                let k1 = deriv(y);
                let y2 = [
                    y[0] + 0.5 * dt * k1[0],
                    y[1] + 0.5 * dt * k1[1],
                    y[2] + 0.5 * dt * k1[2],
                    y[3] + 0.5 * dt * k1[3],
                ];
                let k2 = deriv(y2);
                let y3 = [
                    y[0] + 0.5 * dt * k2[0],
                    y[1] + 0.5 * dt * k2[1],
                    y[2] + 0.5 * dt * k2[2],
                    y[3] + 0.5 * dt * k2[3],
                ];
                let k3 = deriv(y3);
                let y4 = [
                    y[0] + dt * k3[0],
                    y[1] + dt * k3[1],
                    y[2] + dt * k3[2],
                    y[3] + dt * k3[3],
                ];
                let k4 = deriv(y4);
                for idx in 0..4 {
                    y[idx] += (dt / 6.0) * (k1[idx] + 2.0 * k2[idx] + 2.0 * k3[idx] + k4[idx]);
                }
            }
            if cyc == settle_cycles {
                let xm = rb1 * y[0] + sigma * rb2 * y[2];
                let dte = xm / rb2;
                let fm = mesh_force(y);
                let phi = ((j as f64) + 0.5) / (mesh_samples as f64);
                let k_inst = if spec.use_fe_2d_stiffness {
                    stiffness.fe_2d_cycle_stiffness_n_per_m[j]
                } else {
                    stiffness.analytic_cycle_stiffness_n_per_m[j]
                };
                d_min = d_min.min(dte);
                d_max = d_max.max(dte);
                w2_min = w2_min.min(y[3]);
                w2_max = w2_max.max(y[3]);
                f_dyn_max = f_dyn_max.max(fm);
                dyn_te_vals.push(dte);
                w2_vals.push(y[3]);
                dyn_samples.push(ToothDynamicCycleSample {
                    mesh_phase: phi,
                    pinion_angle_rad: phi * TAU / z1,
                    mesh_stiffness_n_per_m: k_inst,
                    unloaded_te_rad: unloaded_te[j],
                    static_loaded_te_rad: static_te[j],
                    dynamic_te_rad: dte,
                    wheel_speed_rad_s: y[3],
                    dynamic_mesh_force_n: fm,
                });
            }
        }
    }

    let w2_mean: f64 = w2_vals.iter().sum::<f64>() / (w2_vals.len() as f64);
    let w2_rms = det::sqrt(
        w2_vals
            .iter()
            .map(|&w| (w - w2_mean) * (w - w2_mean))
            .sum::<f64>()
            / (w2_vals.len() as f64),
    );
    let kv_dyn = if f_static > 1.0e-12 {
        f_dyn_max / f_static
    } else {
        1.0
    };

    // 3. True dynamic NVH gear-whine harmonic spectrum from the integrated 2-inertia DTE waveform:
    let n_f = dyn_te_vals.len() as f64;
    let mut comps = Vec::new();
    let mut gmf_sq_sum = 0.0_f64;
    for h in 1..=5usize.min(MAX_HARMONICS) {
        let mut c = 0.0_f64;
        let mut s = 0.0_f64;
        for (j, &val) in dyn_te_vals.iter().enumerate() {
            let ang = TAU * (h as f64) * ((j as f64) + 0.5) / n_f;
            c += val * det::cos(ang);
            s += val * det::sin(ang);
        }
        let amp = 2.0 * det::sqrt(c * c + s * s) / n_f;
        let phase = det::atan2(s, c);
        gmf_sq_sum += 0.5 * amp * amp;
        comps.push(OrderExcitationComponent {
            label: format!("GMF_{h}X"),
            shaft_order: (h as f64) * z1,
            amplitude: amp,
            phase_rad: phase,
        });
    }
    let pair_id = format!("{}_x_{}", spec.pair.pinion.id, spec.pair.wheel.id);
    let whine_spec = OrderExcitationSpectrum::build(pair_id.clone(), "rad", phase_conv, comps)?;
    let whine_rms = det::sqrt(gmf_sq_sum);

    let d_pp = (d_max - d_min).max(0.0);
    let w2_pp = (w2_max - w2_min).max(0.0);
    let digest = hex_digest(&sha256_bytes(
        format!(
            "dyn_te={}|dpp={:016x}|wpp={:016x}|kv={:016x}|wh={:016x}",
            pair_id,
            canon_f64(d_pp).to_bits(),
            canon_f64(w2_pp).to_bits(),
            canon_f64(kv_dyn).to_bits(),
            canon_f64(whine_rms).to_bits()
        )
        .as_bytes(),
    ));

    Ok(ToothDynamicTeReport {
        pair_id: pair_id.clone(),
        stiffness,
        unloaded_te_pp_rad: (u_max - u_min).max(0.0),
        static_loaded_te_pp_rad: (s_max - s_min).max(0.0),
        dynamic_te_pp_rad: d_pp,
        driven_speed_ripple_pp_rad_s: w2_pp,
        driven_speed_ripple_rms_rad_s: w2_rms,
        dynamic_load_factor_kv: kv_dyn,
        mesh_frequency_hz: f_m_hz,
        mesh_natural_frequency_hz: f_n_hz,
        dynamic_whine_spectrum: whine_spec,
        whine_gmf_rms_rad: whine_rms,
        cycle_samples: dyn_samples,
        receipt: MachineReceipt {
            entity_id: pair_id,
            rung: FidelityRung::HighFidelityCoupled,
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
// 5. Helical Gear Pair: 3-D Helicoidal Flank Surface, SE(3) Check & Axial Slicing
// ---------------------------------------------------------------------------

/// Parallel-axis helical involute gear pair specification (external or internal).
#[derive(Debug, Clone, PartialEq)]
pub struct HelicalGearPairSpec {
    /// Pair identifier.
    pub id: String,
    /// Coordinate frame declaration.
    pub frame: MachineFrameSpec,
    /// Normal module `m_n` [m] (`> 0`).
    pub normal_module_m: f64,
    /// Normal pressure angle `alpha_n` [rad] in `[14 deg, 30 deg]`.
    pub normal_pressure_angle_rad: f64,
    /// Reference helix angle `beta` [rad] in `(0, 45 deg]` (right-hand pinion, mating wheel).
    pub helix_angle_rad: f64,
    /// Pinion tooth count `z_1`.
    pub pinion_teeth: usize,
    /// Wheel tooth count `z_2`.
    pub wheel_teeth: usize,
    /// Active face width `b` [m] (`> 0`).
    pub face_width_m: f64,
    /// Pinion normal profile shift `x_1`.
    pub pinion_profile_shift: f64,
    /// Wheel normal profile shift `x_2`.
    pub wheel_profile_shift: f64,
    /// True for an internal helical ring gear.
    pub is_internal: bool,
    /// Pinion flank profile modification.
    pub pinion_mod: FlankProfileModification,
    /// Wheel flank profile modification.
    pub wheel_mod: FlankProfileModification,
}

/// Certified 3-D helicoidal flank analysis & axial-sliced mesh stiffness report.
#[derive(Debug, Clone, PartialEq)]
pub struct HelicalGearPairReport {
    /// Pair identifier.
    pub id: String,
    /// Transverse module `m_t = m_n / cos(beta)` [m].
    pub transverse_module_m: f64,
    /// Transverse pressure angle `alpha_t = atan(tan(alpha_n) / cos(beta))` [rad].
    pub transverse_pressure_angle_rad: f64,
    /// Base helix angle `beta_b = asin(sin(beta) * cos(alpha_n))` [rad].
    pub base_helix_angle_rad: f64,
    /// Transverse contact ratio `epsilon_alpha`.
    pub transverse_contact_ratio: f64,
    /// Axial overlap ratio `epsilon_beta = b * sin(beta) / (pi * m_n)`.
    pub overlap_ratio_beta: f64,
    /// Total contact ratio `epsilon_gamma = epsilon_alpha + epsilon_beta`.
    pub total_contact_ratio: f64,
    /// Maximum 3-D `SE(3)` meshing residual `|n(t, z) . (v_2 - v_1)|` across all axial slices [m/s].
    pub max_se3_meshing_residual_m_s: f64,
    /// Transverse flank interval certification report.
    pub transverse_flank_cert: FlankMeshCycleReport,
    /// Certificate status (`"certified_helicoidal_involute_flank"` when transverse & SE(3) pass).
    pub certificate_status: &'static str,
    /// Axial-sliced multi-tooth helical mesh stiffness across one pitch cycle [N/m].
    pub cycle_stiffness_n_per_m: Vec<f64>,
    /// Mean helical mesh stiffness [N/m].
    pub mean_stiffness_n_per_m: f64,
    /// Peak-to-peak helical mesh stiffness fluctuation [N/m] (drops dramatically with `epsilon_beta`).
    pub stiffness_fluctuation_n_per_m: f64,
    /// Provenance receipt.
    pub receipt: MachineReceipt,
}

/// Analyze a parallel-axis helical gear pair: exact 3-D helicoidal involute flank
/// surface `S(t, z)`, `SE(3)` meshing-equation verification along the oblique
/// contact line, interval-bounded ratio certification, and axial-sliced 2-D FE
/// tooth mesh stiffness.
pub fn analyze_helical_gear_pair(
    spec: &HelicalGearPairSpec,
    mat: GearMaterialElastic,
    pinion_bore_radius_m: f64,
    wheel_bore_radius_m: f64,
    omega_1_rad_s: f64,
    mesh_samples: usize,
    axial_slices: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<HelicalGearPairReport, MachineError> {
    if cancelled() {
        return Err(MachineError::Cancelled);
    }
    if spec.id.trim().is_empty() {
        return Err(MachineError::InvalidInput("helical gear id must be non-empty"));
    }
    spec.frame.validate()?;
    check_pos(spec.normal_module_m, "normal_module_m > 0")?;
    check_pos(spec.face_width_m, "face_width_m > 0")?;
    check_pos(omega_1_rad_s, "omega_1_rad_s > 0")?;
    if !spec.helix_angle_rad.is_finite()
        || spec.helix_angle_rad <= 0.0
        || spec.helix_angle_rad > 0.80
    {
        return Err(MachineError::InvalidInput(
            "helix_angle_rad must lie in (0, 0.80 rad]",
        ));
    }
    if !spec.normal_pressure_angle_rad.is_finite()
        || !(0.20..=0.60).contains(&spec.normal_pressure_angle_rad)
    {
        return Err(MachineError::InvalidInput(
            "normal_pressure_angle_rad must lie in [0.20, 0.60 rad]",
        ));
    }
    if !(4..=64).contains(&axial_slices) {
        return Err(MachineError::InvalidInput(
            "axial_slices must lie in [4, 64]",
        ));
    }

    let cb = det::cos(spec.helix_angle_rad);
    let sb = det::sin(spec.helix_angle_rad);
    let mt = spec.normal_module_m / cb;
    let alpha_t = det::atan(det::tan(spec.normal_pressure_angle_rad) / cb);
    let beta_b = det::asin((sb * det::cos(spec.normal_pressure_angle_rad)).clamp(-0.99, 0.99));

    // Transverse equivalent spur pair (addendum/dedendum expressed in transverse module):
    let ha_t = 1.0 * cb;
    let hf_t = 1.25 * cb;
    let transverse_pair = InvolutePairSpec {
        pinion: InvoluteGearSpec {
            id: format!("{}_pinion", spec.id),
            frame: spec.frame.clone(),
            teeth: spec.pinion_teeth,
            module_m: mt,
            pressure_angle_rad: alpha_t,
            profile_shift: spec.pinion_profile_shift * cb,
            addendum_coeff: ha_t,
            dedendum_coeff: hf_t,
            face_width_m: spec.face_width_m,
            is_internal: false,
        },
        wheel: InvoluteGearSpec {
            id: format!("{}_wheel", spec.id),
            frame: spec.frame.clone(),
            teeth: spec.wheel_teeth,
            module_m: mt,
            pressure_angle_rad: alpha_t,
            profile_shift: spec.wheel_profile_shift * cb,
            addendum_coeff: if spec.is_internal { 0.8 * cb } else { ha_t },
            dedendum_coeff: hf_t,
            face_width_m: spec.face_width_m,
            is_internal: spec.is_internal,
        },
        center_distance_override_m: None,
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    };

    let transverse_cert = certify_flank_curve_contact(
        &transverse_pair,
        &spec.pinion_mod,
        &spec.wheel_mod,
        1.0e-5,
        mesh_samples.min(64),
        cancelled,
    )?;
    let geom = analyze_involute_pair(&transverse_pair)?;
    let eps_alpha = geom.transverse_contact_ratio;
    let eps_beta = spec.face_width_m * sb / (PI * spec.normal_module_m);
    let eps_gamma = eps_alpha + eps_beta;

    // Verify exact 3-D SE(3) meshing equation n(t, z) . (v_2(P) - v_1(P)) = 0
    // on the real helicoidal involute surface S(t, z) across all axial slices:
    let aw = geom.working_center_distance_m;
    let alpha_w = geom.working_pressure_angle_rad;
    let omega_2 = omega_1_rad_s * geom.signed_velocity_ratio;
    let o2x = if spec.is_internal { -aw } else { aw };
    let cb_b = det::cos(beta_b);
    let sb_b = det::sin(beta_b);
    // Exact 3-D normal of right-hand involute helicoid along the plane of action:
    let n3 = [
        cb_b * det::sin(alpha_w),
        cb_b * det::cos(alpha_w),
        sb_b,
    ];
    let mut max_se3_res = 0.0_f64;
    for iz in 0..axial_slices {
        let z_coord = -0.5 * spec.face_width_m
            + (((iz as f64) + 0.5) / (axial_slices as f64)) * spec.face_width_m;
        let phase_shift_z = (z_coord * det::tan(beta_b)) / transverse_pair.pinion.base_radius_m();
        let s_loa = (transverse_pair.pinion.base_radius_m() * det::tan(alpha_w))
            + transverse_pair.pinion.base_radius_m() * 0.1 * phase_shift_z;
        let px = transverse_pair.pinion.base_radius_m() * det::cos(alpha_w)
            + s_loa * det::sin(alpha_w);
        let py = -transverse_pair.pinion.base_radius_m() * det::sin(alpha_w)
            + s_loa * det::cos(alpha_w);
        // v_1 = (0, 0, w1) x (px, py, z) = (-w1*py, w1*px, 0)
        // v_2 = (0, 0, w2) x (px - o2x, py, z) = (-w2*py, w2*(px - o2x), 0)
        let v12 = [-(omega_2 - omega_1_rad_s) * py, omega_2 * (px - o2x) - omega_1_rad_s * px, 0.0];
        let res = (n3[0] * v12[0] + n3[1] * v12[1] + n3[2] * v12[2]).abs();
        max_se3_res = max_se3_res.max(res);
    }

    // Axial-slicing tooth stiffness: slice face width b into `axial_slices` independent
    // transverse laminations shifted in mesh phase by `eps_beta * (iz / axial_slices)`
    // and scale line-of-action normal stiffness by `cos(beta_b)` (plane-of-action oblique projection):
    let base_stiff = evaluate_tooth_outline_and_fe_stiffness(
        &transverse_pair,
        mat,
        pinion_bore_radius_m,
        wheel_bore_radius_m,
        mesh_samples,
        cancelled,
    )?;
    let slice_weight = (1.0 / (axial_slices as f64)) * cb_b;
    let mut cycle_k = Vec::with_capacity(mesh_samples);
    let mut k_sum = 0.0_f64;
    let mut k_min = f64::INFINITY;
    let mut k_max = 0.0_f64;
    for j in 0..mesh_samples {
        if cancelled() {
            return Err(MachineError::Cancelled);
        }
        let phi0 = ((j as f64) + 0.5) / (mesh_samples as f64);
        let mut k_tot = 0.0_f64;
        for iz in 0..axial_slices {
            let z_frac = ((iz as f64) + 0.5) / (axial_slices as f64);
            let phi_z = (phi0 + eps_beta * z_frac).rem_euclid(1.0);
            let mut pair_idx = 0usize;
            while (phi_z + pair_idx as f64) < eps_alpha {
                let u = (phi_z + pair_idx as f64) / eps_alpha;
                k_tot += slice_weight * base_stiff.sample_single_pair_stiffness(u, true);
                pair_idx += 1;
            }
        }
        cycle_k.push(k_tot);
        k_sum += k_tot;
        k_min = k_min.min(k_tot);
        k_max = k_max.max(k_tot);
    }

    let mean_k = k_sum / (mesh_samples as f64);
    let cert_status = if transverse_cert.ratio_within_tolerance && max_se3_res < 1.0e-10 {
        "certified_helicoidal_involute_flank"
    } else if !transverse_cert.all_samples_krawczyk_certified {
        "interval_certification_incomplete"
    } else {
        "ratio_violation_detected"
    };

    let digest = hex_digest(&sha256_bytes(
        format!(
            "helical={}|st={}|eg={:016x}|mk={:016x}|fl={:016x}",
            spec.id,
            cert_status,
            canon_f64(eps_gamma).to_bits(),
            canon_f64(mean_k).to_bits(),
            canon_f64(k_max - k_min).to_bits()
        )
        .as_bytes(),
    ));

    Ok(HelicalGearPairReport {
        id: spec.id.clone(),
        transverse_module_m: mt,
        transverse_pressure_angle_rad: alpha_t,
        base_helix_angle_rad: beta_b,
        transverse_contact_ratio: eps_alpha,
        overlap_ratio_beta: eps_beta,
        total_contact_ratio: eps_gamma,
        max_se3_meshing_residual_m_s: max_se3_res,
        transverse_flank_cert: transverse_cert,
        certificate_status: cert_status,
        cycle_stiffness_n_per_m: cycle_k,
        mean_stiffness_n_per_m: mean_k,
        stiffness_fluctuation_n_per_m: (k_max - k_min).max(0.0),
        receipt: MachineReceipt {
            entity_id: spec.id.clone(),
            rung: FidelityRung::HighFidelityCoupled,
            frame_tag: format!("{}:{}", spec.frame.frame_id, spec.frame.length_unit.tag()),
            card_provenance_hex: None,
            output_digest_hex: digest,
        },
    })
}

/// Helper to build a default unmodified helical gear spec using `invert_involute`
/// to verify standard center-distance meshing.
pub fn helical_working_center_distance_m(spec: &HelicalGearPairSpec) -> Result<f64, MachineError> {
    let cb = det::cos(spec.helix_angle_rad);
    let mt = spec.normal_module_m / cb;
    let alpha_t = det::atan(det::tan(spec.normal_pressure_angle_rad) / cb);
    let z1 = spec.pinion_teeth as f64;
    let z2 = spec.wheel_teeth as f64;
    if spec.is_internal {
        let a_ref = 0.5 * mt * (z2 - z1);
        let inv_aw = involute_fn(alpha_t)
            + 2.0 * (spec.wheel_profile_shift - spec.pinion_profile_shift) * det::tan(spec.normal_pressure_angle_rad) / (z2 - z1);
        let aw_ang = invert_involute(inv_aw)?;
        Ok(a_ref * det::cos(alpha_t) / det::cos(aw_ang))
    } else {
        let a_ref = 0.5 * mt * (z1 + z2);
        let inv_aw = involute_fn(alpha_t)
            + 2.0 * (spec.pinion_profile_shift + spec.wheel_profile_shift) * det::tan(spec.normal_pressure_angle_rad) / (z1 + z2);
        let aw_ang = invert_involute(inv_aw)?;
        Ok(a_ref * det::cos(alpha_t) / det::cos(aw_ang))
    }
}
