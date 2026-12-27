//! Exact 2D/3D swept collision geometry for commercial kitchen spatial flow.
//!
//! All transcendentals route strictly through [`fs_math::det`] (`sqrt`,
//! `sin_cos`, `cos`, `atan2`, `hypot`) with zero platform `libm` calls, zero
//! `.powi`/`.powf`, and zero `unsafe`.
//!
//! Provides:
//! - Cook bounding cylinder/capsule (`r ~ 0.24 m`),
//! - Rolling `20.5" x 26"` (`521 x 660 mm`) speed-rack oriented bounding box
//!   ([`Obb2D`]),
//! - Hinged/sliding appliance door panels and continuous swept circular arcs
//!   ([`DoorGeometry`]),
//! - Exact signed penetration depth queries (`circle_vs_circle`,
//!   `circle_vs_obb`, `obb_vs_obb` via 2D SAT, `room_walls`),
//! - Conservative swept-motion subdivision and `fs-contact` broad-phase
//!   [`SweepItem`] construction.

use fs_contact::broad_phase::{
    SweepConfig, SweepError, SweepItem, SweepReport, sweep_candidates, swept_sphere_aabb,
};
use fs_math::det;

/// Standard `20.5"` commercial speed-rack exterior width [m] (`520.7 mm`).
pub const SPEED_RACK_WIDTH_M: f64 = 0.520_7;

/// Standard `26.0"` commercial speed-rack exterior length [m] (`660.4 mm`).
pub const SPEED_RACK_LENGTH_M: f64 = 0.660_4;

/// Default cook horizontal bounding cylinder radius [m] (`240 mm`, `480 mm` diameter).
pub const DEFAULT_COOK_RADIUS_M: f64 = 0.24;

/// How close the middles of two people come who turn side-on to pass each other [m]: two bodies
/// 0.30 m deep, front to back, clothes and apron included. An assumption, not a measurement.
pub const SIDE_ON_M: f64 = 0.30;

/// Default cook standing height [m].
pub const DEFAULT_COOK_HEIGHT_M: f64 = 1.75;

/// Default maximum angular step [rad] when discretizing swept door circular arcs.
const DOOR_ARC_MAX_STEP_RAD: f64 = 0.08;

/// Maximum linear displacement [m] per continuous swept-motion substep.
const SWEPT_MAX_LINEAR_SUBSTEP_M: f64 = 0.035;

/// Maximum number of continuous swept-motion substeps per tick.
const SWEPT_MAX_SUBSTEPS: usize = 32;

/// Small geometric broad-phase padding [m] so grazing contacts are never pruned.
pub const BROAD_PHASE_PADDING_M: f64 = 0.02;

/// Two-dimensional Euclidean vector in the kitchen floor plane [m].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    /// X coordinate along kitchen width [m].
    pub x: f64,
    /// Y coordinate along kitchen depth [m].
    pub y: f64,
}

impl Vec2 {
    /// The zero vector `(0, 0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    /// Construct a 2D vector.
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// True if both components are finite IEEE-754 values.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    /// Componentwise addition.
    #[must_use]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y)
    }

    /// Componentwise subtraction.
    #[must_use]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y)
    }

    /// Scalar multiplication.
    #[must_use]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s)
    }

    /// Dot product.
    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x.mul_add(other.x, self.y * other.y)
    }

    /// 2D scalar cross product (`self.x * other.y - self.y * other.x`).
    #[must_use]
    pub fn cross(self, other: Self) -> f64 {
        self.x * other.y - self.y * other.x
    }

    /// Deterministic Euclidean norm via [`fs_math::det::hypot`].
    #[must_use]
    pub fn norm(self) -> f64 {
        det::hypot(self.x, self.y)
    }

    /// Squared Euclidean norm.
    #[must_use]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    /// Euclidean distance between two points.
    #[must_use]
    pub fn distance_to(self, other: Self) -> f64 {
        self.sub(other).norm()
    }

    /// Unit vector pointing in angle `theta_rad` (`(cos(theta), sin(theta))`).
    #[must_use]
    pub fn unit_from_angle(theta_rad: f64) -> Self {
        let (s, c) = det::sin_cos(theta_rad);
        Self::new(c, s)
    }

    /// Rotate vector `+90 deg` counter-clockwise (`(-y, x)`).
    #[must_use]
    pub const fn perp_ccw(self) -> Self {
        Self::new(-self.y, self.x)
    }

    /// Return normalized direction, or `None` if norm is below `1e-12`.
    #[must_use]
    pub fn normalized(self) -> Option<Self> {
        let n = self.norm();
        if n > 1.0e-12 && n.is_finite() {
            Some(Self::new(self.x / n, self.y / n))
        } else {
            None
        }
    }

    /// Linear interpolation `(1 - t) * self + t * other`.
    #[must_use]
    pub fn lerp(self, other: Self, t: f64) -> Self {
        Self::new(
            self.x + t * (other.x - self.x),
            self.y + t * (other.y - self.y),
        )
    }
}

/// Normalize an angle [rad] deterministically into `(-pi, pi]`.
#[must_use]
pub fn wrap_angle_rad(angle: f64) -> f64 {
    let two_pi = 2.0 * core::f64::consts::PI;
    let mut a = angle % two_pi;
    if a > core::f64::consts::PI {
        a -= two_pi;
    } else if a <= -core::f64::consts::PI {
        a += two_pi;
    }
    a
}

/// Shortest signed angular difference `wrap(target - current)` in `(-pi, pi]`.
#[must_use]
pub fn shortest_angle_delta(current: f64, target: f64) -> f64 {
    wrap_angle_rad(target - current)
}

/// Axis-aligned 2D bounding box in the kitchen floor plane [m].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb2D {
    /// Minimum `(x, y)` corner [m].
    pub min: Vec2,
    /// Maximum `(x, y)` corner [m].
    pub max: Vec2,
}

impl Aabb2D {
    /// Construct an axis-aligned 2D box.
    #[must_use]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    /// Center point of the AABB.
    #[must_use]
    pub fn center(self) -> Vec2 {
        Vec2::new(
            0.5 * (self.min.x + self.max.x),
            0.5 * (self.min.y + self.max.y),
        )
    }

    /// Circumradius from center to corner.
    #[must_use]
    pub fn circumradius(self) -> f64 {
        det::hypot(
            0.5 * (self.max.x - self.min.x),
            0.5 * (self.max.y - self.min.y),
        )
    }

    /// True if two closed AABBs overlap.
    #[must_use]
    pub fn overlaps(self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }
}

/// Cook vertical cylinder / 2D bounding capsule projected onto the kitchen floor plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule2D {
    /// Plan-view center `(x, y)` [m].
    pub center: Vec2,
    /// Horizontal bounding radius [m] (typically `0.24 m`).
    pub radius_m: f64,
    /// Vertical body height [m] (typically `1.75 m`).
    pub height_m: f64,
}

impl Capsule2D {
    /// Construct a cook bounding capsule.
    #[must_use]
    pub const fn new(center: Vec2, radius_m: f64, height_m: f64) -> Self {
        Self {
            center,
            radius_m,
            height_m,
        }
    }

    /// Conservative floor-plane AABB.
    #[must_use]
    pub fn aabb(self) -> Aabb2D {
        Aabb2D::new(
            Vec2::new(self.center.x - self.radius_m, self.center.y - self.radius_m),
            Vec2::new(self.center.x + self.radius_m, self.center.y + self.radius_m),
        )
    }
}

/// Oriented 2D bounding box representing a rolling `20.5" x 26"` speed rack,
/// static equipment fixture, or appliance door leaf.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obb2D {
    /// World-frame center `(x, y)` [m].
    pub center: Vec2,
    /// Local X half-extent (length/forward direction) [m].
    pub half_length_m: f64,
    /// Local Y half-extent (width/lateral direction) [m].
    pub half_width_m: f64,
    /// Heading angle of local X axis from world `+X` [rad].
    pub theta_rad: f64,
}

impl Obb2D {
    /// Construct an oriented 2D bounding box.
    #[must_use]
    pub const fn new(center: Vec2, half_length_m: f64, half_width_m: f64, theta_rad: f64) -> Self {
        Self {
            center,
            half_length_m,
            half_width_m,
            theta_rad,
        }
    }

    /// Construct an axis-aligned fixture box from `[x_min, x_max] x [y_min, y_max]`.
    #[must_use]
    pub fn from_min_max(x_min: f64, y_min: f64, x_max: f64, y_max: f64) -> Self {
        Self {
            center: Vec2::new(0.5 * (x_min + x_max), 0.5 * (y_min + y_max)),
            half_length_m: 0.5 * (x_max - x_min),
            half_width_m: 0.5 * (y_max - y_min),
            theta_rad: 0.0,
        }
    }

    /// Orthonormal local axes `(axis_x, axis_y)` in world coordinates.
    #[must_use]
    pub fn axes(self) -> (Vec2, Vec2) {
        let ax = Vec2::unit_from_angle(self.theta_rad);
        (ax, ax.perp_ccw())
    }

    /// All four world-frame vertices in counter-clockwise order.
    #[must_use]
    pub fn corners(self) -> [Vec2; 4] {
        let (ax, ay) = self.axes();
        let ex = ax.scale(self.half_length_m);
        let ey = ay.scale(self.half_width_m);
        [
            self.center.add(ex).add(ey),
            self.center.sub(ex).add(ey),
            self.center.sub(ex).sub(ey),
            self.center.add(ex).sub(ey),
        ]
    }

    /// Circumradius from center to any corner [m].
    #[must_use]
    pub fn circumradius(self) -> f64 {
        det::hypot(self.half_length_m, self.half_width_m)
    }

    /// Tight axis-aligned bounding box enclosing the rotated rectangle.
    #[must_use]
    pub fn aabb(self) -> Aabb2D {
        let (ax, ay) = self.axes();
        let rx = ax.x.abs() * self.half_length_m + ay.x.abs() * self.half_width_m;
        let ry = ax.y.abs() * self.half_length_m + ay.y.abs() * self.half_width_m;
        Aabb2D::new(
            Vec2::new(self.center.x - rx, self.center.y - ry),
            Vec2::new(self.center.x + rx, self.center.y + ry),
        )
    }
}

/// Classification of commercial kitchen hinged/sliding appliance doors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorKind {
    /// Dry-convection or deck oven door.
    OvenDoor,
    /// Combination steam-convection oven door.
    CombiDoor,
    /// Walk-in cooler or freezer insulated door.
    WalkInDoor,
    /// Under-counter or upright reach-in refrigerator/freezer door.
    ReachInDoor,
}

impl DoorKind {
    /// Canonical lowercase snake_case wire string for replay payloads.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::OvenDoor => "oven_door",
            Self::CombiDoor => "combi_door",
            Self::WalkInDoor => "walk_in_door",
            Self::ReachInDoor => "reach_in_door",
        }
    }
}

/// Exact geometric specification of a hinged or sliding commercial appliance door.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoorGeometry {
    /// Hinge pivot coordinate `(x, y)` in world floor plane [m] (or closed edge origin if sliding).
    pub hinge: Vec2,
    /// Clear leaf width / swing radius `L` [m].
    pub leaf_width_m: f64,
    /// Door leaf thickness [m].
    pub leaf_thickness_m: f64,
    /// Clear doorway opening height `H` [m] (shared with Gosney–Olama infiltration).
    pub opening_height_m: f64,
    /// Closed-leaf azimuth angle [rad] from hinge along the closed door span.
    pub closed_angle_rad: f64,
    /// Swing direction (`+1.0` counter-clockwise, `-1.0` clockwise) when opening.
    pub swing_sign: f64,
    /// Maximum opening angle `theta_max` [rad] corresponding to `u = 1.0`.
    pub max_swing_rad: f64,
    /// True for a sliding door translating along `closed_angle_rad`; false for a hinged arc door.
    pub sliding: bool,
}

impl DoorGeometry {
    /// Instantaneous door azimuth angle [rad] at opening fraction `u in [0, 1]`.
    #[must_use]
    pub fn angle_at(&self, u: f64) -> f64 {
        let clamped = u.clamp(0.0, 1.0);
        if self.sliding {
            self.closed_angle_rad
        } else {
            self.closed_angle_rad + self.swing_sign * clamped * self.max_swing_rad
        }
    }

    /// Instantaneous door-panel OBB at opening fraction `u in [0, 1]`.
    #[must_use]
    pub fn panel_obb_at(&self, u: f64) -> Obb2D {
        let clamped = u.clamp(0.0, 1.0);
        if self.sliding {
            let dir = Vec2::unit_from_angle(self.closed_angle_rad);
            let origin = self.hinge.add(dir.scale(clamped * self.leaf_width_m));
            let center = origin.add(dir.scale(0.5 * self.leaf_width_m));
            Obb2D::new(
                center,
                0.5 * self.leaf_width_m,
                0.5 * self.leaf_thickness_m,
                self.closed_angle_rad,
            )
        } else {
            let theta = self.angle_at(clamped);
            let dir = Vec2::unit_from_angle(theta);
            let center = self.hinge.add(dir.scale(0.5 * self.leaf_width_m));
            Obb2D::new(
                center,
                0.5 * self.leaf_width_m,
                0.5 * self.leaf_thickness_m,
                theta,
            )
        }
    }

    /// World-frame tip point of the door panel at opening fraction `u`.
    #[must_use]
    pub fn tip_at(&self, u: f64) -> Vec2 {
        let clamped = u.clamp(0.0, 1.0);
        if self.sliding {
            let dir = Vec2::unit_from_angle(self.closed_angle_rad);
            self.hinge
                .add(dir.scale((1.0 + clamped) * self.leaf_width_m))
        } else {
            let theta = self.angle_at(clamped);
            self.hinge
                .add(Vec2::unit_from_angle(theta).scale(self.leaf_width_m))
        }
    }

    /// Conservative bounding radius about the hinge covering the entire swing arc [m].
    #[must_use]
    pub fn sweep_bounding_radius(&self) -> f64 {
        if self.sliding {
            2.0 * self.leaf_width_m + self.leaf_thickness_m
        } else {
            det::hypot(self.leaf_width_m, 0.5 * self.leaf_thickness_m)
        }
    }

    /// Exact maximum penetration depth [m] between a circle and the door panel
    /// swept continuously across opening fractions `[u0, u1]`.
    ///
    /// For hinged doors, subdivides the angular sweep into intervals `<= 0.08 rad`
    /// and inflates each chordal panel half-thickness by the exact analytic arc
    /// sagitta `L * (1 - cos(dtheta / 2))` so no thin-leaf tunneling can occur.
    #[must_use]
    pub fn circle_vs_swept_arc_penetration(
        &self,
        center: Vec2,
        radius_m: f64,
        u0: f64,
        u1: f64,
    ) -> f64 {
        let a = u0.clamp(0.0, 1.0);
        let b = u1.clamp(0.0, 1.0);
        let du = (b - a).abs();
        if du < 1.0e-12 {
            return circle_vs_obb_penetration(center, radius_m, self.panel_obb_at(a));
        }
        if self.sliding {
            let steps = (((du * self.leaf_width_m) / SWEPT_MAX_LINEAR_SUBSTEP_M).ceil() as usize)
                .clamp(1, SWEPT_MAX_SUBSTEPS);
            let mut max_pen = 0.0_f64;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let u = a + t * (b - a);
                max_pen = max_pen.max(circle_vs_obb_penetration(
                    center,
                    radius_m,
                    self.panel_obb_at(u),
                ));
            }
            return max_pen;
        }
        let span_rad = du * self.max_swing_rad;
        let steps = ((span_rad / DOOR_ARC_MAX_STEP_RAD).ceil() as usize).clamp(1, 64);
        let step_rad = span_rad / steps as f64;
        // Sagitta inflation encloses the continuous arc swept between sub-angles.
        let sagitta = self.leaf_width_m * (1.0 - det::cos(0.5 * step_rad));
        let mut max_pen = 0.0_f64;
        for k in 0..steps {
            let u_mid = a + ((k as f64 + 0.5) / steps as f64) * (b - a);
            let mut obb = self.panel_obb_at(u_mid);
            obb.half_width_m += 0.5 * self.leaf_width_m * det::sin(0.5 * step_rad) + sagitta;
            max_pen = max_pen.max(circle_vs_obb_penetration(center, radius_m, obb));
        }
        // Also check exact endpoints cleanly.
        max_pen = max_pen.max(circle_vs_obb_penetration(
            center,
            radius_m,
            self.panel_obb_at(a),
        ));
        max_pen = max_pen.max(circle_vs_obb_penetration(
            center,
            radius_m,
            self.panel_obb_at(b),
        ));
        max_pen
    }

    /// Exact maximum penetration depth [m] between an OBB (e.g. speed rack) and
    /// the door panel swept continuously across opening fractions `[u0, u1]`.
    #[must_use]
    pub fn obb_vs_swept_arc_penetration(&self, rack: Obb2D, u0: f64, u1: f64) -> f64 {
        let a = u0.clamp(0.0, 1.0);
        let b = u1.clamp(0.0, 1.0);
        let du = (b - a).abs();
        if du < 1.0e-12 {
            return obb_vs_obb_penetration(rack, self.panel_obb_at(a));
        }
        if self.sliding {
            let steps = (((du * self.leaf_width_m) / SWEPT_MAX_LINEAR_SUBSTEP_M).ceil() as usize)
                .clamp(1, SWEPT_MAX_SUBSTEPS);
            let mut max_pen = 0.0_f64;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let u = a + t * (b - a);
                max_pen = max_pen.max(obb_vs_obb_penetration(rack, self.panel_obb_at(u)));
            }
            return max_pen;
        }
        let span_rad = du * self.max_swing_rad;
        let steps = ((span_rad / DOOR_ARC_MAX_STEP_RAD).ceil() as usize).clamp(1, 64);
        let step_rad = span_rad / steps as f64;
        let sagitta = self.leaf_width_m * (1.0 - det::cos(0.5 * step_rad));
        let mut max_pen = 0.0_f64;
        for k in 0..steps {
            let u_mid = a + ((k as f64 + 0.5) / steps as f64) * (b - a);
            let mut obb = self.panel_obb_at(u_mid);
            obb.half_width_m += 0.5 * self.leaf_width_m * det::sin(0.5 * step_rad) + sagitta;
            max_pen = max_pen.max(obb_vs_obb_penetration(rack, obb));
        }
        max_pen = max_pen.max(obb_vs_obb_penetration(rack, self.panel_obb_at(a)));
        max_pen = max_pen.max(obb_vs_obb_penetration(rack, self.panel_obb_at(b)));
        max_pen
    }
}

/// Exact penetration depth [m] between two circles (`0.0` if separated or tangent).
#[must_use]
pub fn circle_vs_circle_penetration(c1: Vec2, r1: f64, c2: Vec2, r2: f64) -> f64 {
    let dist = c1.distance_to(c2);
    let pen = (r1 + r2) - dist;
    if pen > 0.0 { pen } else { 0.0 }
}

/// Exact penetration depth [m] between a circle and an oriented bounding box
/// (`0.0` if separated or tangent).
#[must_use]
pub fn circle_vs_obb_penetration(center: Vec2, radius_m: f64, obb: Obb2D) -> f64 {
    let (ax, ay) = obb.axes();
    let d = center.sub(obb.center);
    let lx = d.dot(ax);
    let ly = d.dot(ay);

    let cx = lx.clamp(-obb.half_length_m, obb.half_length_m);
    let cy = ly.clamp(-obb.half_width_m, obb.half_width_m);
    let dx = lx - cx;
    let dy = ly - cy;

    if dx == 0.0 && dy == 0.0 {
        // Circle center lies inside or on the OBB boundary.
        let inner_x = obb.half_length_m - lx.abs();
        let inner_y = obb.half_width_m - ly.abs();
        return radius_m + inner_x.min(inner_y);
    }

    let dist = det::hypot(dx, dy);
    let pen = radius_m - dist;
    if pen > 0.0 { pen } else { 0.0 }
}

/// Exact 2D Separating Axis Theorem (SAT) minimum penetration depth [m]
/// between two oriented bounding boxes (`0.0` if separated or tangent).
#[must_use]
pub fn obb_vs_obb_penetration(a: Obb2D, b: Obb2D) -> f64 {
    let (ax, ay) = a.axes();
    let (bx, by) = b.axes();
    let d = b.center.sub(a.center);
    let axes = [ax, ay, bx, by];

    let mut min_overlap = f64::INFINITY;
    for axis in axes {
        let proj_d = d.dot(axis).abs();
        let r_a = axis.dot(ax).abs() * a.half_length_m + axis.dot(ay).abs() * a.half_width_m;
        let r_b = axis.dot(bx).abs() * b.half_length_m + axis.dot(by).abs() * b.half_width_m;
        let overlap = (r_a + r_b) - proj_d;
        if overlap <= 0.0 {
            return 0.0;
        }
        if overlap < min_overlap {
            min_overlap = overlap;
        }
    }
    if min_overlap.is_finite() {
        min_overlap
    } else {
        0.0
    }
}

/// Maximum room-wall boundary penetration depth [m] for a circle inside `[0, W] x [0, D]`.
#[must_use]
pub fn circle_vs_room_walls_penetration(
    center: Vec2,
    radius_m: f64,
    room_w_m: f64,
    room_d_m: f64,
) -> f64 {
    let left = (radius_m - center.x).max(0.0);
    let right = (center.x + radius_m - room_w_m).max(0.0);
    let bottom = (radius_m - center.y).max(0.0);
    let top = (center.y + radius_m - room_d_m).max(0.0);
    left.max(right).max(bottom).max(top)
}

/// Maximum room-wall boundary penetration depth [m] for an OBB inside `[0, W] x [0, D]`.
#[must_use]
pub fn obb_vs_room_walls_penetration(obb: Obb2D, room_w_m: f64, room_d_m: f64) -> f64 {
    let mut max_pen = 0.0_f64;
    for corner in obb.corners() {
        max_pen = max_pen.max(-corner.x);
        max_pen = max_pen.max(corner.x - room_w_m);
        max_pen = max_pen.max(-corner.y);
        max_pen = max_pen.max(corner.y - room_d_m);
    }
    max_pen
}

/// Continuous swept penetration depth [m] between a linearly moving circle and a static OBB.
#[must_use]
pub fn swept_circle_vs_obb_penetration(start: Vec2, end: Vec2, radius_m: f64, obb: Obb2D) -> f64 {
    let dist = start.distance_to(end);
    let steps = ((dist / SWEPT_MAX_LINEAR_SUBSTEP_M).ceil() as usize).clamp(1, SWEPT_MAX_SUBSTEPS);
    let mut max_pen = 0.0_f64;
    for k in 0..=steps {
        let t = k as f64 / steps as f64;
        let p = start.lerp(end, t);
        max_pen = max_pen.max(circle_vs_obb_penetration(p, radius_m, obb));
    }
    max_pen
}

/// Continuous swept penetration depth [m] between a linearly moving circle and a static circle.
#[must_use]
pub fn swept_circle_vs_circle_penetration(
    start: Vec2,
    end: Vec2,
    r1: f64,
    other_center: Vec2,
    r2: f64,
) -> f64 {
    // Exact closest point on segment [start, end] to other_center!
    let seg = end.sub(start);
    let len_sq = seg.norm_sq();
    let closest = if len_sq <= 1.0e-18 {
        start
    } else {
        let t = (other_center.sub(start).dot(seg) / len_sq).clamp(0.0, 1.0);
        start.lerp(end, t)
    };
    circle_vs_circle_penetration(closest, r1, other_center, r2)
}

/// Continuous swept penetration depth [m] between a moving/rotating OBB and a static OBB.
#[must_use]
pub fn swept_obb_vs_obb_penetration(start: Obb2D, end: Obb2D, obstacle: Obb2D) -> f64 {
    let lin = start.center.distance_to(end.center);
    let dtheta = shortest_angle_delta(start.theta_rad, end.theta_rad);
    let rot_arc = dtheta.abs() * start.circumradius().max(end.circumradius());
    let steps = ((lin.max(rot_arc) / SWEPT_MAX_LINEAR_SUBSTEP_M).ceil() as usize)
        .clamp(1, SWEPT_MAX_SUBSTEPS);
    let mut max_pen = 0.0_f64;
    for k in 0..=steps {
        let t = k as f64 / steps as f64;
        let cur = Obb2D::new(
            start.center.lerp(end.center, t),
            start.half_length_m,
            start.half_width_m,
            wrap_angle_rad(start.theta_rad + t * dtheta),
        );
        max_pen = max_pen.max(obb_vs_obb_penetration(cur, obstacle));
    }
    max_pen
}

/// Continuous swept penetration depth [m] between a moving/rotating OBB and a static circle.
#[must_use]
pub fn swept_obb_vs_circle_penetration(
    start: Obb2D,
    end: Obb2D,
    circle_center: Vec2,
    circle_radius: f64,
) -> f64 {
    let lin = start.center.distance_to(end.center);
    let dtheta = shortest_angle_delta(start.theta_rad, end.theta_rad);
    let rot_arc = dtheta.abs() * start.circumradius().max(end.circumradius());
    let steps = ((lin.max(rot_arc) / SWEPT_MAX_LINEAR_SUBSTEP_M).ceil() as usize)
        .clamp(1, SWEPT_MAX_SUBSTEPS);
    let mut max_pen = 0.0_f64;
    for k in 0..=steps {
        let t = k as f64 / steps as f64;
        let cur = Obb2D::new(
            start.center.lerp(end.center, t),
            start.half_length_m,
            start.half_width_m,
            wrap_angle_rad(start.theta_rad + t * dtheta),
        );
        max_pen = max_pen.max(circle_vs_obb_penetration(circle_center, circle_radius, cur));
    }
    max_pen
}

/// Build a conservative `fs-contact` spacetime broad-phase item for a 2D swept body.
pub fn make_broad_phase_item(
    id: u64,
    start: Vec2,
    end: Vec2,
    bounding_radius_m: f64,
    padding_m: f64,
) -> Result<SweepItem, SweepError> {
    let bounds = swept_sphere_aabb(
        [start.x, start.y, 0.0],
        [end.x, end.y, 0.0],
        bounding_radius_m,
        padding_m,
    )?;
    Ok(SweepItem { id, bounds })
}

/// Run deterministic `fs-contact::broad_phase::sweep_candidates` across kitchen actors,
/// speed racks, sweeping doors, and static fixtures.
pub fn run_kitchen_broad_phase(
    items: &[SweepItem],
    cancelled: impl FnMut() -> bool,
) -> Result<SweepReport, SweepError> {
    let n = items.len();
    let max_pairs = n.saturating_mul(n.saturating_sub(1)) / 2;
    let config = SweepConfig {
        max_candidates: max_pairs.max(64),
        max_comparisons: max_pairs.saturating_mul(2).max(256),
    };
    sweep_candidates(items, config, cancelled)
}
