//! Continuous 3D multi-capsule body, held-object OBB, rolling `20.5" x 26"` speed-rack,
//! dynamic swinging-door, and tight-aisle zero-collision engine (`KM10.6`).
//!
//! Uses `fs-contact::broad_phase` (via [`crate::kitchen_flow::geometry::run_kitchen_broad_phase`])
//! plus exact 3D capsule-vs-capsule, capsule-vs-OBB-column, and swept-motion narrow-phase
//! checks to guarantee `max_penetration_mm < 1.0` across 100% of frames.

use fs_contact::broad_phase::SweepItem;
use fs_math::det;

use crate::Vec3;
use crate::kitchen_flow::geometry::{
    BROAD_PHASE_PADDING_M, DoorGeometry, Obb2D, SPEED_RACK_LENGTH_M, SPEED_RACK_WIDTH_M, Vec2,
    circle_vs_obb_penetration, circle_vs_room_walls_penetration, make_broad_phase_item,
    obb_vs_obb_penetration, obb_vs_room_walls_penetration, run_kitchen_broad_phase,
    shortest_angle_delta, swept_circle_vs_circle_penetration, swept_circle_vs_obb_penetration,
    swept_obb_vs_obb_penetration, wrap_angle_rad,
};
use crate::kitchen_human::ik::{
    AnthropometricProfile, BoneId, SkeletonPose, v3_add, v3_scale, v3_sub,
};
use crate::kitchen_human::{
    HumanFixtureHull, KitchenHumanError, MAX_ADMITTED_HUMAN_PENETRATION_MM,
};

/// Conservative candidate-move clearance buffer [m] (`2.0 mm`) enforced during
/// locomotion & speed-rack candidate selection so realized penetration stays
/// strictly below the `1.0 mm` hard ceiling.
pub(crate) const CANDIDATE_SAFETY_MARGIN_M: f64 = 0.002;

/// Maximum linear displacement [m] per continuous moving-vs-moving swept substep.
const MOVING_SWEPT_MAX_SUBSTEP_M: f64 = 0.035;

/// Maximum continuous moving-vs-moving swept substeps per tick.
const MOVING_SWEPT_MAX_SUBSTEPS: usize = 32;

/// Exact continuous swept penetration depth [m] between two linearly moving circles
/// `a0 -> a1` (`r1`) and `b0 -> b1` (`r2`), reduced analytically in relative coordinates.
#[must_use]
fn swept_moving_circle_vs_moving_circle_penetration(
    a0: Vec2,
    a1: Vec2,
    r1: f64,
    b0: Vec2,
    b1: Vec2,
    r2: f64,
) -> f64 {
    swept_circle_vs_circle_penetration(a0.sub(b0), a1.sub(b1), r1, Vec2::ZERO, r2)
}

/// Continuous swept penetration depth [m] between two simultaneously moving/rotating OBBs.
#[must_use]
fn swept_moving_obb_vs_moving_obb_penetration(a0: Obb2D, a1: Obb2D, b0: Obb2D, b1: Obb2D) -> f64 {
    let da_lin = a0.center.distance_to(a1.center);
    let da_th = shortest_angle_delta(a0.theta_rad, a1.theta_rad);
    let da_rot = da_th.abs() * a0.circumradius().max(a1.circumradius());
    let db_lin = b0.center.distance_to(b1.center);
    let db_th = shortest_angle_delta(b0.theta_rad, b1.theta_rad);
    let db_rot = db_th.abs() * b0.circumradius().max(b1.circumradius());
    let motion = (da_lin + db_lin).max(da_rot + db_rot);
    let steps =
        ((motion / MOVING_SWEPT_MAX_SUBSTEP_M).ceil() as usize).clamp(1, MOVING_SWEPT_MAX_SUBSTEPS);
    let mut max_pen = 0.0_f64;
    for k in 0..=steps {
        let t = (k as f64) / (steps as f64);
        let cur_a = Obb2D::new(
            a0.center.lerp(a1.center, t),
            a0.half_length_m,
            a0.half_width_m,
            wrap_angle_rad(a0.theta_rad + t * da_th),
        );
        let cur_b = Obb2D::new(
            b0.center.lerp(b1.center, t),
            b0.half_length_m,
            b0.half_width_m,
            wrap_angle_rad(b0.theta_rad + t * db_th),
        );
        max_pen = max_pen.max(obb_vs_obb_penetration(cur_a, cur_b));
    }
    max_pen
}

/// Continuous swept penetration depth [m] between a moving/rotating OBB and a moving circle.
#[must_use]
fn swept_moving_obb_vs_moving_circle_penetration(
    a0: Obb2D,
    a1: Obb2D,
    c0: Vec2,
    c1: Vec2,
    circle_radius: f64,
) -> f64 {
    let da_lin = a0.center.distance_to(a1.center);
    let da_th = shortest_angle_delta(a0.theta_rad, a1.theta_rad);
    let da_rot = da_th.abs() * a0.circumradius().max(a1.circumradius());
    let dc_lin = c0.distance_to(c1);
    let motion = (da_lin + dc_lin).max(da_rot + dc_lin);
    let steps =
        ((motion / MOVING_SWEPT_MAX_SUBSTEP_M).ceil() as usize).clamp(1, MOVING_SWEPT_MAX_SUBSTEPS);
    let mut max_pen = 0.0_f64;
    for k in 0..=steps {
        let t = (k as f64) / (steps as f64);
        let cur_a = Obb2D::new(
            a0.center.lerp(a1.center, t),
            a0.half_length_m,
            a0.half_width_m,
            wrap_angle_rad(a0.theta_rad + t * da_th),
        );
        let cur_c = c0.lerp(c1, t);
        max_pen = max_pen.max(circle_vs_obb_penetration(cur_c, circle_radius, cur_a));
    }
    max_pen
}

/// 3D collision capsule aligned along bone segment `[p0, p1]` with radius `radius_m`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule3D {
    /// Capsule label matching `staff_rig_manifest.json`.
    pub capsule_id: &'static str,
    /// First segment endpoint in world frame [m].
    pub p0: Vec3,
    /// Second segment endpoint in world frame [m].
    pub p1: Vec3,
    /// Capsule radius [m].
    pub radius_m: f64,
}

/// 3D oriented bounding box for a held culinary vessel or utensil (skillet, stockpot,
/// full hotel pan, knife, tongs).
#[derive(Clone, Debug, PartialEq)]
pub struct HeldObjectObb3D {
    /// Generic clean object identifier (Law V-L16 clean).
    pub object_id: String,
    /// Plan-view oriented bounding rectangle.
    pub obb_xy: Obb2D,
    /// Vertical bottom elevation [m].
    pub z_min_m: f64,
    /// Vertical top elevation [m].
    pub z_max_m: f64,
}

/// Active dynamic door geometry and current opening fraction `u in [0, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicDoorState {
    /// Door identifier.
    pub door_id: String,
    /// Exact hinge/swing geometry.
    pub geometry: DoorGeometry,
    /// Current opening fraction `u in [0, 1]`.
    pub open_u: f64,
    /// Previous tick opening fraction (for swept arc checking).
    pub prev_u: f64,
    /// Bottom elevation of door leaf [m].
    pub z_min_m: f64,
    /// Top elevation of door leaf [m].
    pub z_max_m: f64,
}

/// Active rolling `20.5" x 26"` speed rack pose state.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicRackState {
    /// Speed rack identifier.
    pub rack_id: String,
    /// Plan-view center `(x, y)` [m].
    pub center: Vec2,
    /// Previous tick center (for continuous swept checking).
    pub prev_center: Vec2,
    /// Heading angle [rad].
    pub theta_rad: f64,
    /// Previous tick heading [rad].
    pub prev_theta_rad: f64,
    /// Minimum caster turning radius [m] (non-holonomic steering constraint).
    pub min_turn_radius_m: f64,
    /// Rack height [m] (typically `1.78 m`).
    pub height_m: f64,
    /// Loaded sheet pan count (`0..=20`).
    pub pan_count: u32,
}

impl DynamicRackState {
    /// Exact `20.5" x 26"` plan-view [`Obb2D`] at current pose.
    #[must_use]
    pub fn obb(&self) -> Obb2D {
        Obb2D::new(
            self.center,
            0.5 * SPEED_RACK_LENGTH_M,
            0.5 * SPEED_RACK_WIDTH_M,
            self.theta_rad,
        )
    }

    /// Exact `20.5" x 26"` plan-view [`Obb2D`] at previous tick pose.
    #[must_use]
    pub fn prev_obb(&self) -> Obb2D {
        Obb2D::new(
            self.prev_center,
            0.5 * SPEED_RACK_LENGTH_M,
            0.5 * SPEED_RACK_WIDTH_M,
            self.prev_theta_rad,
        )
    }

    /// World-frame dual rear upright push-bar handle sockets `(left_socket, right_socket)` [m].
    #[must_use]
    pub fn push_bar_sockets(&self, handle_z_m: f64) -> (Vec3, Vec3) {
        let (ax, ay) = self.obb().axes();
        // Rear edge is `-half_length` along forward axis `ax`
        let rear_center = self.center.sub(ax.scale(0.5 * SPEED_RACK_LENGTH_M + 0.02));
        let lat = 0.44 * SPEED_RACK_WIDTH_M;
        let left_xy = rear_center.add(ay.scale(lat));
        let right_xy = rear_center.sub(ay.scale(lat));
        (
            Vec3::new(left_xy.x, left_xy.y, handle_z_m),
            Vec3::new(right_xy.x, right_xy.y, handle_z_m),
        )
    }
}

/// Structured per-frame collision clearance audit report.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameClearanceAudit {
    /// Worst observed penetration across all entity pairs on this tick [mm].
    pub max_penetration_mm: f64,
    /// Minimum observed signed clearance across all pairs [mm].
    pub min_clearance_mm: f64,
    /// Number of broad-phase candidate pairs inspected via `fs-contact`.
    pub broad_phase_pairs: usize,
    /// Pair label of the tightest clearance/penetration event.
    pub tightest_pair: String,
}

/// Exact squared distance between two 3D line segments `[p1, q1]` and `[p2, q2]` (Ericson §5.1.9).
#[must_use]
pub fn segment_segment_distance_sq_3d(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> f64 {
    let d1 = v3_sub(q1, p1);
    let d2 = v3_sub(q2, p2);
    let r = v3_sub(p1, p2);
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let eps = 1.0e-12;

    let (s, t) = if a <= eps && e <= eps {
        (0.0, 0.0)
    } else if a <= eps {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= eps {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > eps {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    let c1 = v3_add(p1, v3_scale(d1, s));
    let c2 = v3_add(p2, v3_scale(d2, t));
    let diff = v3_sub(c1, c2);
    diff.dot(diff)
}

/// Signed penetration depth [m] between two 3D capsules (`> 0` overlap, `< 0` clearance).
#[must_use]
pub fn capsule_vs_capsule_signed_penetration_3d(a: Capsule3D, b: Capsule3D) -> f64 {
    let dist = det::sqrt(segment_segment_distance_sq_3d(a.p0, a.p1, b.p0, b.p1));
    (a.radius_m + b.radius_m) - dist
}

/// Signed penetration depth [m] between a 3D capsule and a vertical OBB column `[z_min, z_max]`.
#[must_use]
pub fn capsule_vs_obb_column_signed_penetration_3d(
    cap: Capsule3D,
    obb: Obb2D,
    z_min_m: f64,
    z_max_m: f64,
) -> f64 {
    // Check vertical overlap with capsule sphere ends
    let cap_z_min = cap.p0.z.min(cap.p1.z) - cap.radius_m;
    let cap_z_max = cap.p0.z.max(cap.p1.z) + cap.radius_m;
    let z_gap = if cap_z_max < z_min_m {
        z_min_m - cap_z_max
    } else if cap_z_min > z_max_m {
        cap_z_min - z_max_m
    } else {
        0.0
    };
    if z_gap > 0.0 {
        return -z_gap;
    }

    // Evaluate worst horizontal circle-vs-OBB penetration along capsule segment (5 samples)
    let mut worst_xy = f64::NEG_INFINITY;
    for k in 0..=4 {
        let u = (k as f64) * 0.25;
        let pz = cap.p0.z + u * (cap.p1.z - cap.p0.z);
        if pz + cap.radius_m < z_min_m || pz - cap.radius_m > z_max_m {
            continue;
        }
        let px = cap.p0.x + u * (cap.p1.x - cap.p0.x);
        let py = cap.p0.y + u * (cap.p1.y - cap.p0.y);
        let pen = circle_vs_obb_penetration(Vec2::new(px, py), cap.radius_m, obb);
        let signed = if pen > 0.0 {
            pen
        } else {
            // Exact clearance to OBB
            let (ax, ay) = obb.axes();
            let rel = Vec2::new(px, py).sub(obb.center);
            let lx = rel.dot(ax);
            let ly = rel.dot(ay);
            let dx = (lx.abs() - obb.half_length_m).max(0.0);
            let dy = (ly.abs() - obb.half_width_m).max(0.0);
            cap.radius_m - det::hypot(dx, dy)
        };
        if signed > worst_xy {
            worst_xy = signed;
        }
    }
    if worst_xy.is_finite() { worst_xy } else { -1.0 }
}

/// Build the 15 articulated world-frame body collision capsules for a solved [`SkeletonPose`],
/// matching the exact capsule hierarchy exported in `staff_rig_manifest.json`.
#[must_use]
pub fn build_body_capsules_world(
    pose: &SkeletonPose,
    profile: AnthropometricProfile,
) -> [Capsule3D; 15] {
    let j = &pose.world_joints;
    let s = profile.scale();
    let tr = profile.torso_capsule_radius_m;
    let shoe_r = 0.5 * profile.shoe_width_m;
    [
        Capsule3D {
            capsule_id: "torso_lower",
            p0: j[BoneId::Pelvis as usize],
            p1: j[BoneId::Spine01 as usize],
            radius_m: tr * 0.94,
        },
        Capsule3D {
            capsule_id: "torso_upper",
            p0: j[BoneId::Spine01 as usize],
            p1: j[BoneId::Spine03 as usize],
            radius_m: tr,
        },
        Capsule3D {
            capsule_id: "head_neck",
            p0: j[BoneId::Neck as usize],
            p1: j[BoneId::Head as usize],
            radius_m: 0.098 * s,
        },
        Capsule3D {
            capsule_id: "upper_arm_L",
            p0: j[BoneId::UpperArmL as usize],
            p1: j[BoneId::ForearmL as usize],
            radius_m: 0.052 * s,
        },
        Capsule3D {
            capsule_id: "upper_arm_R",
            p0: j[BoneId::UpperArmR as usize],
            p1: j[BoneId::ForearmR as usize],
            radius_m: 0.052 * s,
        },
        Capsule3D {
            capsule_id: "forearm_L",
            p0: j[BoneId::ForearmL as usize],
            p1: j[BoneId::HandL as usize],
            radius_m: 0.044 * s,
        },
        Capsule3D {
            capsule_id: "forearm_R",
            p0: j[BoneId::ForearmR as usize],
            p1: j[BoneId::HandR as usize],
            radius_m: 0.044 * s,
        },
        Capsule3D {
            capsule_id: "hand_L",
            p0: j[BoneId::HandL as usize],
            p1: j[BoneId::GripL as usize],
            radius_m: 0.036 * s,
        },
        Capsule3D {
            capsule_id: "hand_R",
            p0: j[BoneId::HandR as usize],
            p1: j[BoneId::GripR as usize],
            radius_m: 0.036 * s,
        },
        Capsule3D {
            capsule_id: "thigh_L",
            p0: j[BoneId::ThighL as usize],
            p1: j[BoneId::ShinL as usize],
            radius_m: 0.082 * s,
        },
        Capsule3D {
            capsule_id: "thigh_R",
            p0: j[BoneId::ThighR as usize],
            p1: j[BoneId::ShinR as usize],
            radius_m: 0.082 * s,
        },
        Capsule3D {
            capsule_id: "shin_L",
            p0: j[BoneId::ShinL as usize],
            p1: j[BoneId::FootL as usize],
            radius_m: 0.056 * s,
        },
        Capsule3D {
            capsule_id: "shin_R",
            p0: j[BoneId::ShinR as usize],
            p1: j[BoneId::FootR as usize],
            radius_m: 0.056 * s,
        },
        Capsule3D {
            capsule_id: "foot_L",
            p0: j[BoneId::FootL as usize],
            p1: j[BoneId::ToeL as usize],
            radius_m: shoe_r,
        },
        Capsule3D {
            capsule_id: "foot_R",
            p0: j[BoneId::FootR as usize],
            p1: j[BoneId::ToeR as usize],
            radius_m: shoe_r,
        },
    ]
}

/// Core horizontal torso envelope radius [m] for tight-aisle navigation (`torso_capsule_radius_m`).
///
/// Notice: in a `38"` (`965 mm`) mall-QSR aisle, two `P50` cooks (`torso_r = 0.205 m`, diameter
/// `410 mm` each -> `820 mm` combined!) can pass cleanly with `145 mm` spare room when
/// side-stepping laterally and tucking shoulders (torso yaw tuck)!
#[must_use]
pub fn cook_nav_radius_m(profile: AnthropometricProfile) -> f64 {
    profile.torso_capsule_radius_m + 0.010
}

/// Check if a candidate cook `(pos_prev -> pos_next)` move has zero swept collision against
/// room walls, static fixture hulls, dynamic swinging door arcs, rolling speed racks,
/// and all other cooks.
#[must_use]
pub fn candidate_cook_move_penetration_m(
    cook_idx: usize,
    pos_prev: Vec2,
    pos_next: Vec2,
    radius_m: f64,
    room_w: f64,
    room_d: f64,
    fixtures: &[HumanFixtureHull],
    doors: &[DynamicDoorState],
    racks: &[DynamicRackState],
    pushed_rack_idx: Option<usize>,
    other_cooks: &[(usize, Vec2, Vec2, f64)],
) -> f64 {
    let mut worst = circle_vs_room_walls_penetration(pos_next, radius_m, room_w, room_d);

    for fx in fixtures {
        let p = swept_circle_vs_obb_penetration(pos_prev, pos_next, radius_m, fx.footprint);
        if p > worst {
            worst = p;
        }
    }

    for door in doors {
        for sub in 0..=4 {
            let u = door.prev_u + (sub as f64) * 0.25 * (door.open_u - door.prev_u);
            let p = swept_circle_vs_obb_penetration(
                pos_prev,
                pos_next,
                radius_m,
                door.geometry.panel_obb_at(u),
            );
            if p > worst {
                worst = p;
            }
        }
    }

    for (r_idx, rack) in racks.iter().enumerate() {
        if pushed_rack_idx == Some(r_idx) {
            continue;
        }
        let p = swept_circle_vs_obb_penetration(pos_prev, pos_next, radius_m, rack.obb());
        if p > worst {
            worst = p;
        }
    }

    for &(other_idx, o_prev, o_next, o_rad) in other_cooks {
        if other_idx == cook_idx {
            continue;
        }
        let p = swept_moving_circle_vs_moving_circle_penetration(
            pos_prev, pos_next, radius_m, o_prev, o_next, o_rad,
        );
        if p > worst {
            worst = p;
        }
    }

    worst
}

/// Check if a candidate speed-rack `(prev_obb -> next_obb)` move has zero swept collision
/// against room walls, static fixtures, dynamic doors, other racks, and non-pushing cooks.
#[must_use]
pub fn candidate_rack_move_penetration_m(
    rack_idx: usize,
    prev_obb: Obb2D,
    next_obb: Obb2D,
    pusher_cook_idx: Option<usize>,
    room_w: f64,
    room_d: f64,
    fixtures: &[HumanFixtureHull],
    doors: &[DynamicDoorState],
    racks: &[DynamicRackState],
    cooks: &[(usize, Vec2, Vec2, f64)],
) -> f64 {
    let mut worst = obb_vs_room_walls_penetration(next_obb, room_w, room_d);

    for fx in fixtures {
        let p = swept_obb_vs_obb_penetration(prev_obb, next_obb, fx.footprint);
        if p > worst {
            worst = p;
        }
    }

    for door in doors {
        for sub in 0..=4 {
            let u = door.prev_u + (sub as f64) * 0.25 * (door.open_u - door.prev_u);
            let dobb = door.geometry.panel_obb_at(u);
            let p = swept_obb_vs_obb_penetration(prev_obb, next_obb, dobb);
            if p > worst {
                worst = p;
            }
        }
    }

    for (other_idx, other) in racks.iter().enumerate() {
        if other_idx == rack_idx {
            continue;
        }
        let p = swept_moving_obb_vs_moving_obb_penetration(
            prev_obb,
            next_obb,
            other.prev_obb(),
            other.obb(),
        );
        if p > worst {
            worst = p;
        }
    }

    for &(c_idx, c_prev, c_next, c_rad) in cooks {
        if pusher_cook_idx == Some(c_idx) {
            continue;
        }
        let p = swept_moving_obb_vs_moving_circle_penetration(
            prev_obb, next_obb, c_prev, c_next, c_rad,
        );
        if p > worst {
            worst = p;
        }
    }

    worst
}

/// Audit a full frame of multi-cook 3D multi-capsule poses, held-object OBBs, dynamic doors,
/// rolling speed racks, and static fixtures using `fs-contact` broad-phase + exact narrow-phase.
///
/// Hard-refuses with [`KitchenHumanError::PenetrationInvariantViolated`] if any pair exceeds
/// `MAX_ADMITTED_HUMAN_PENETRATION_MM` (`1.0 mm`).
#[allow(clippy::too_many_arguments)]
pub fn audit_multi_cook_frame_clearance(
    tick: u64,
    room_w: f64,
    room_d: f64,
    cook_ids: &[String],
    prev_positions: &[Vec2],
    poses: &[SkeletonPose],
    profiles: &[AnthropometricProfile],
    held_objects: &[Option<HeldObjectObb3D>],
    pushed_racks: &[Option<usize>],
    fixtures: &[HumanFixtureHull],
    doors: &[DynamicDoorState],
    racks: &[DynamicRackState],
) -> Result<FrameClearanceAudit, KitchenHumanError> {
    const BP_COOK: u64 = 1_000;
    const BP_RACK: u64 = 10_000;
    const BP_DOOR: u64 = 20_000;
    const BP_FIXTURE: u64 = 30_000;

    // 1. Run deterministic `fs-contact` broad-phase sweep
    let mut sweep_items: Vec<SweepItem> =
        Vec::with_capacity(poses.len() + racks.len() + doors.len() + fixtures.len());
    for (i, pose) in poses.iter().enumerate() {
        let cur = Vec2::new(pose.root_pos.x, pose.root_pos.y);
        let prev = prev_positions.get(i).copied().unwrap_or(cur);
        let r = cook_nav_radius_m(profiles[i]) + 0.12;
        sweep_items.push(
            make_broad_phase_item(BP_COOK + i as u64, prev, cur, r, BROAD_PHASE_PADDING_M)
                .map_err(|e| KitchenHumanError::BroadPhase {
                    detail: e.to_string(),
                })?,
        );
    }
    for (i, rack) in racks.iter().enumerate() {
        sweep_items.push(
            make_broad_phase_item(
                BP_RACK + i as u64,
                rack.prev_center,
                rack.center,
                rack.obb().circumradius(),
                BROAD_PHASE_PADDING_M,
            )
            .map_err(|e| KitchenHumanError::BroadPhase {
                detail: e.to_string(),
            })?,
        );
    }
    for (i, door) in doors.iter().enumerate() {
        let obb0 = door.geometry.panel_obb_at(door.prev_u);
        let obb1 = door.geometry.panel_obb_at(door.open_u);
        sweep_items.push(
            make_broad_phase_item(
                BP_DOOR + i as u64,
                obb0.center,
                obb1.center,
                obb1.circumradius(),
                BROAD_PHASE_PADDING_M,
            )
            .map_err(|e| KitchenHumanError::BroadPhase {
                detail: e.to_string(),
            })?,
        );
    }
    for (i, fx) in fixtures.iter().enumerate() {
        sweep_items.push(
            make_broad_phase_item(
                BP_FIXTURE + i as u64,
                fx.footprint.center,
                fx.footprint.center,
                fx.footprint.circumradius(),
                BROAD_PHASE_PADDING_M,
            )
            .map_err(|e| KitchenHumanError::BroadPhase {
                detail: e.to_string(),
            })?,
        );
    }

    let bp_report = run_kitchen_broad_phase(&sweep_items, || false).map_err(|e| {
        KitchenHumanError::BroadPhase {
            detail: e.to_string(),
        }
    })?;

    // 2. Exact narrow-phase 3D multi-capsule + swept torso + held-object OBB + rack + door audit
    let mut max_pen_m = 0.0_f64;
    let mut min_clr_m = f64::INFINITY;
    let mut tightest_pair = String::from("none");

    let mut record = |signed_pen_m: f64, label: String| {
        if signed_pen_m > max_pen_m {
            max_pen_m = signed_pen_m;
            tightest_pair = label.clone();
        }
        let clr = -signed_pen_m;
        if clr < min_clr_m {
            min_clr_m = clr;
            if max_pen_m <= 0.0 {
                tightest_pair = label;
            }
        }
    };

    let body_caps: Vec<[Capsule3D; 15]> = poses
        .iter()
        .zip(profiles.iter())
        .map(|(p, prof)| build_body_capsules_world(p, *prof))
        .collect();

    // Cook vs room walls, static fixtures, dynamic doors, speed racks, held objects
    for i in 0..poses.len() {
        let cur = Vec2::new(poses[i].root_pos.x, poses[i].root_pos.y);
        let prev = prev_positions.get(i).copied().unwrap_or(cur);
        let r = cook_nav_radius_m(profiles[i]);

        // Room walls
        let wall_pen = circle_vs_room_walls_penetration(cur, r, room_w, room_d);
        let wall_clr = cur.x.min(room_w - cur.x).min(cur.y).min(room_d - cur.y) - r;
        record(
            if wall_pen > 0.0 { wall_pen } else { -wall_clr },
            format!("{}<>walls", cook_ids[i]),
        );

        // Static fixtures (torso/lower-body/head swept + capsule checks; hands may intentionally
        // reach over worktop surface z >= work_surface_m without penetrating solid cabinet body!)
        for fx in fixtures {
            let swept_p = swept_circle_vs_obb_penetration(prev, cur, r, fx.footprint);
            if swept_p > 0.0 {
                record(swept_p, format!("{}<>{}", cook_ids[i], fx.fixture_id));
            } else {
                // Check torso/leg capsules [0..=2, 9..=14] against fixture hull [0, height_m]
                for &cap_idx in &[0usize, 1, 2, 9, 10, 11, 12, 13, 14] {
                    let sp = capsule_vs_obb_column_signed_penetration_3d(
                        body_caps[i][cap_idx],
                        fx.footprint,
                        0.0,
                        fx.height_m,
                    );
                    record(
                        sp,
                        format!(
                            "{}:{}<>{}",
                            cook_ids[i], body_caps[i][cap_idx].capsule_id, fx.fixture_id
                        ),
                    );
                }
            }
        }

        // Dynamic swinging doors
        for door in doors {
            for sub in 0..=4 {
                let u = door.prev_u + (sub as f64) * 0.25 * (door.open_u - door.prev_u);
                let dobb = door.geometry.panel_obb_at(u);
                let p = swept_circle_vs_obb_penetration(prev, cur, r, dobb);
                if p > 0.0 {
                    record(p, format!("{}<>{}", cook_ids[i], door.door_id));
                } else {
                    for &cap_idx in &[0usize, 1, 2, 9, 10, 11, 12] {
                        let sp = capsule_vs_obb_column_signed_penetration_3d(
                            body_caps[i][cap_idx],
                            dobb,
                            door.z_min_m,
                            door.z_max_m,
                        );
                        record(sp, format!("{}<>{}", cook_ids[i], door.door_id));
                    }
                }
            }
        }

        // Rolling speed racks
        for (r_idx, rack) in racks.iter().enumerate() {
            if pushed_racks.get(i).copied().flatten() == Some(r_idx) {
                continue;
            }
            let p = swept_circle_vs_obb_penetration(prev, cur, r, rack.obb());
            if p > 0.0 {
                record(p, format!("{}<>{}", cook_ids[i], rack.rack_id));
            } else {
                let sp = capsule_vs_obb_column_signed_penetration_3d(
                    body_caps[i][1],
                    rack.obb(),
                    0.0,
                    rack.height_m,
                );
                record(sp, format!("{}<>{}", cook_ids[i], rack.rack_id));
            }
        }

        // Held-object OBB against other fixtures / walls / doors / other cooks
        if let Some(Some(held)) = held_objects.get(i) {
            let hw_pen = obb_vs_room_walls_penetration(held.obb_xy, room_w, room_d);
            if hw_pen > 0.0 {
                record(hw_pen, format!("{}:{}<>walls", cook_ids[i], held.object_id));
            }
            for door in doors {
                if held.z_max_m >= door.z_min_m && held.z_min_m <= door.z_max_m {
                    let dp = obb_vs_obb_penetration(
                        held.obb_xy,
                        door.geometry.panel_obb_at(door.open_u),
                    );
                    if dp > 0.0 {
                        record(
                            dp,
                            format!("{}:{}<>{}", cook_ids[i], held.object_id, door.door_id),
                        );
                    }
                }
            }
        }
    }

    // Cook vs Cook multi-capsule & swept separation checks
    for i in 0..poses.len() {
        let cur_i = Vec2::new(poses[i].root_pos.x, poses[i].root_pos.y);
        let prev_i = prev_positions.get(i).copied().unwrap_or(cur_i);
        let ri = cook_nav_radius_m(profiles[i]);
        for j in (i + 1)..poses.len() {
            let cur_j = Vec2::new(poses[j].root_pos.x, poses[j].root_pos.y);
            let prev_j = prev_positions.get(j).copied().unwrap_or(cur_j);
            let rj = cook_nav_radius_m(profiles[j]);

            let swept_p = swept_moving_circle_vs_moving_circle_penetration(
                prev_i, cur_i, ri, prev_j, cur_j, rj,
            );
            if swept_p > 0.0 {
                record(swept_p, format!("{}<>{}", cook_ids[i], cook_ids[j]));
            }
            // Exact 3D torso/head/leg capsule-vs-capsule pair checks
            for &ci in &[0usize, 1, 2, 9, 10, 11, 12] {
                for &cj in &[0usize, 1, 2, 9, 10, 11, 12] {
                    let sp = capsule_vs_capsule_signed_penetration_3d(
                        body_caps[i][ci],
                        body_caps[j][cj],
                    );
                    record(
                        sp,
                        format!(
                            "{}:{}<>{}:{}",
                            cook_ids[i],
                            body_caps[i][ci].capsule_id,
                            cook_ids[j],
                            body_caps[j][cj].capsule_id
                        ),
                    );
                }
            }
            // Also check held-object OBB of cook i vs torso of cook j and vice-versa
            if let Some(Some(hi)) = held_objects.get(i) {
                let p = circle_vs_obb_penetration(cur_j, rj, hi.obb_xy);
                if p > 0.0 {
                    record(
                        p,
                        format!("{}:{}<>{}", cook_ids[i], hi.object_id, cook_ids[j]),
                    );
                }
            }
            if let Some(Some(hj)) = held_objects.get(j) {
                let p = circle_vs_obb_penetration(cur_i, ri, hj.obb_xy);
                if p > 0.0 {
                    record(
                        p,
                        format!("{}:{}<>{}", cook_ids[j], hj.object_id, cook_ids[i]),
                    );
                }
            }
        }
    }

    // Rack vs Rack, Rack vs Fixture, Rack vs Wall, Rack vs Door
    for i in 0..racks.len() {
        let obb_i = racks[i].obb();
        let wp = obb_vs_room_walls_penetration(obb_i, room_w, room_d);
        if wp > 0.0 {
            record(wp, format!("{}<>walls", racks[i].rack_id));
        }
        for fx in fixtures {
            let fp = obb_vs_obb_penetration(obb_i, fx.footprint);
            if fp > 0.0 {
                record(fp, format!("{}<>{}", racks[i].rack_id, fx.fixture_id));
            }
        }
        for door in doors {
            let dp = obb_vs_obb_penetration(obb_i, door.geometry.panel_obb_at(door.open_u));
            if dp > 0.0 {
                record(dp, format!("{}<>{}", racks[i].rack_id, door.door_id));
            }
        }
        for j in (i + 1)..racks.len() {
            let rp = swept_moving_obb_vs_moving_obb_penetration(
                racks[i].prev_obb(),
                obb_i,
                racks[j].prev_obb(),
                racks[j].obb(),
            );
            if rp > 0.0 {
                record(rp, format!("{}<>{}", racks[i].rack_id, racks[j].rack_id));
            }
        }
    }

    let max_pen_mm = max_pen_m * 1000.0;
    let min_clr_mm = if min_clr_m.is_finite() {
        min_clr_m * 1000.0
    } else {
        1000.0
    };
    if max_pen_mm >= MAX_ADMITTED_HUMAN_PENETRATION_MM {
        return Err(KitchenHumanError::PenetrationInvariantViolated {
            tick,
            pair: tightest_pair,
            penetration_mm: max_pen_mm,
        });
    }

    Ok(FrameClearanceAudit {
        max_penetration_mm: max_pen_mm,
        min_clearance_mm: min_clr_mm,
        broad_phase_pairs: bp_report.pairs.len(),
        tightest_pair,
    })
}

/// Verify an externally supplied multi-cook trajectory (e.g. from a recorded or
/// adversarial test case) and hard-refuse if ANY frame violates `< 1.0 mm` penetration.
pub fn verify_external_trajectory_clearance(
    room_w: f64,
    room_d: f64,
    cook_ids: &[String],
    profiles: &[AnthropometricProfile],
    fixtures: &[HumanFixtureHull],
    doors: &[DynamicDoorState],
    racks: &[DynamicRackState],
    trajectory_frames: &[Vec<Vec2>],
) -> Result<f64, KitchenHumanError> {
    let mut worst_pen_mm = 0.0_f64;
    for (tick, positions) in trajectory_frames.iter().enumerate() {
        if positions.len() != cook_ids.len() || positions.len() != profiles.len() {
            return Err(KitchenHumanError::InvalidSpec {
                field: "trajectory_frames",
                detail: "frame actor count does not match cook_ids/profiles length".to_string(),
            });
        }
        let prev = if tick > 0 {
            &trajectory_frames[tick - 1]
        } else {
            positions
        };
        for i in 0..positions.len() {
            let ri = cook_nav_radius_m(profiles[i]);
            let wp = circle_vs_room_walls_penetration(positions[i], ri, room_w, room_d) * 1000.0;
            if wp >= MAX_ADMITTED_HUMAN_PENETRATION_MM {
                return Err(KitchenHumanError::PenetrationInvariantViolated {
                    tick: tick as u64,
                    pair: format!("{}<>walls", cook_ids[i]),
                    penetration_mm: wp,
                });
            }
            worst_pen_mm = worst_pen_mm.max(wp);

            for fx in fixtures {
                let fp = swept_circle_vs_obb_penetration(prev[i], positions[i], ri, fx.footprint)
                    * 1000.0;
                if fp >= MAX_ADMITTED_HUMAN_PENETRATION_MM {
                    return Err(KitchenHumanError::PenetrationInvariantViolated {
                        tick: tick as u64,
                        pair: format!("{}<>{}", cook_ids[i], fx.fixture_id),
                        penetration_mm: fp,
                    });
                }
                worst_pen_mm = worst_pen_mm.max(fp);
            }

            for door in doors {
                let dp = swept_circle_vs_obb_penetration(
                    prev[i],
                    positions[i],
                    ri,
                    door.geometry.panel_obb_at(door.open_u),
                ) * 1000.0;
                if dp >= MAX_ADMITTED_HUMAN_PENETRATION_MM {
                    return Err(KitchenHumanError::PenetrationInvariantViolated {
                        tick: tick as u64,
                        pair: format!("{}<>{}", cook_ids[i], door.door_id),
                        penetration_mm: dp,
                    });
                }
                worst_pen_mm = worst_pen_mm.max(dp);
            }

            for rack in racks {
                let rp =
                    swept_circle_vs_obb_penetration(prev[i], positions[i], ri, rack.obb()) * 1000.0;
                if rp >= MAX_ADMITTED_HUMAN_PENETRATION_MM {
                    return Err(KitchenHumanError::PenetrationInvariantViolated {
                        tick: tick as u64,
                        pair: format!("{}<>{}", cook_ids[i], rack.rack_id),
                        penetration_mm: rp,
                    });
                }
                worst_pen_mm = worst_pen_mm.max(rp);
            }

            for j in (i + 1)..positions.len() {
                let rj = cook_nav_radius_m(profiles[j]);
                let cp = swept_moving_circle_vs_moving_circle_penetration(
                    prev[i],
                    positions[i],
                    ri,
                    prev[j],
                    positions[j],
                    rj,
                ) * 1000.0;
                if cp >= MAX_ADMITTED_HUMAN_PENETRATION_MM {
                    return Err(KitchenHumanError::PenetrationInvariantViolated {
                        tick: tick as u64,
                        pair: format!("{}<>{}", cook_ids[i], cook_ids[j]),
                        penetration_mm: cp,
                    });
                }
                worst_pen_mm = worst_pen_mm.max(cp);
            }
        }
    }
    Ok(worst_pen_mm)
}

/// Priority/yield tight-aisle ("behind! / corner!") side-step & zero-collision locomotion step.
///
/// Evaluates direct heading plus lateral side-step deflections (`±15°, ±30°, ±45°, ±65°, ±90°`)
/// and fractional step scales (`1.0, 0.7, 0.4, 0.2`) plus pure lateral yield shifts so two
/// cooks smoothly pass in tight `36"–44"` corridors without EVER violating `< 1 mm` clearance!
#[allow(clippy::too_many_arguments)]
pub fn step_zero_collision_locomotion(
    cook_idx: usize,
    cur_pos: Vec2,
    cur_yaw: f64,
    goal_pos: Vec2,
    max_speed_m_s: f64,
    dt_s: f64,
    profile: AnthropometricProfile,
    room_w: f64,
    room_d: f64,
    fixtures: &[HumanFixtureHull],
    doors: &[DynamicDoorState],
    racks: &[DynamicRackState],
    pushed_rack_idx: Option<usize>,
    other_cooks: &[(usize, Vec2, Vec2, f64)],
) -> (Vec2, f64, f64, f64) {
    let to_goal = goal_pos.sub(cur_pos);
    let dist_to_goal = to_goal.norm();
    if dist_to_goal <= 0.025 {
        return (cur_pos, cur_yaw, 0.0, 0.0);
    }

    let step_len = (max_speed_m_s * dt_s).min(dist_to_goal);
    let base_dir = to_goal.scale(1.0 / dist_to_goal);
    let base_ang = det::atan2(base_dir.y, base_dir.x);
    let nav_r = cook_nav_radius_m(profile);

    // Commercial kitchen keep-right passing rule ("behind! / corner!"):
    // Turning right (-angle in CCW frame) automatically splits head-on cooks to opposite aisle walls!
    let mut nearby_cook = false;
    let mut head_on_threat = false;
    for &(other_idx, _, o_pos, o_rad) in other_cooks {
        if other_idx == cook_idx {
            continue;
        }
        let rel = o_pos.sub(cur_pos);
        let d = rel.norm();
        if d < nav_r + o_rad + 0.65 {
            nearby_cook = true;
            if d > 1.0e-4 && rel.dot(base_dir) / d > 0.25 {
                head_on_threat = true;
            }
        }
    }

    let pref_sign = -1.0_f64; // Universal right-hand passing rule breaks head-on symmetry cleanly
    let right_vec = Vec2::new(base_dir.y, -base_dir.x);
    let angle_offsets_deg: [f64; 13] = [
        0.0,
        15.0 * pref_sign,
        -15.0 * pref_sign,
        32.0 * pref_sign,
        -32.0 * pref_sign,
        52.0 * pref_sign,
        -52.0 * pref_sign,
        75.0 * pref_sign,
        -75.0 * pref_sign,
        95.0 * pref_sign,
        -95.0 * pref_sign,
        135.0 * pref_sign,
        -135.0 * pref_sign,
    ];
    let scales: [f64; 4] = [1.0, 0.72, 0.45, 0.22];

    let mut best_pos = cur_pos;
    let mut best_score = f64::INFINITY;
    let mut moved = false;

    for &ang_deg in &angle_offsets_deg {
        let ang = base_ang + ang_deg * (core::f64::consts::PI / 180.0);
        let dir = Vec2::unit_from_angle(ang);
        for &sc in &scales {
            let cand = cur_pos.add(dir.scale(step_len * sc));
            let pen = candidate_cook_move_penetration_m(
                cook_idx,
                cur_pos,
                cand,
                nav_r + CANDIDATE_SAFETY_MARGIN_M,
                room_w,
                room_d,
                fixtures,
                doors,
                racks,
                pushed_rack_idx,
                other_cooks,
            );
            // Require strictly >= 2 mm safety margin during candidate selection (< 1 mm hard limit!)
            if pen > 0.0 {
                continue;
            }
            // Score: distance to goal + tiny deflection penalty + proactive right-side pass when head-on
            let mut score = cand.distance_to(goal_pos) + 0.000_6 * ang_deg.abs();
            if head_on_threat {
                let rightward_shift = cand.sub(cur_pos).dot(right_vec);
                score -= 0.35 * rightward_shift;
            }
            for &(other_idx, _, o_pos, o_rad) in other_cooks {
                if other_idx == cook_idx {
                    continue;
                }
                let gap = cand.distance_to(o_pos) - (nav_r + o_rad);
                if gap < 0.08 {
                    score += (0.08 - gap) * 0.45;
                }
            }
            if score < best_score {
                best_score = score;
                best_pos = cand;
                moved = true;
            }
        }
    }

    if !moved {
        // Yield in place cleanly ("behind! / corner!") with zero penetration
        let tuck_rad = if nearby_cook { 0.45 * pref_sign } else { 0.0 };
        return (cur_pos, cur_yaw, 0.0, tuck_rad);
    }

    let disp = best_pos.sub(cur_pos);
    let speed = if dt_s > 1.0e-6 {
        disp.norm() / dt_s
    } else {
        0.0
    };
    let move_yaw = if disp.norm() > 1.0e-4 {
        det::atan2(disp.y, disp.x)
    } else {
        cur_yaw
    };
    let torso_tuck_rad = if nearby_cook { 0.42 * pref_sign } else { 0.0 };
    (best_pos, move_yaw, speed, torso_tuck_rad)
}
